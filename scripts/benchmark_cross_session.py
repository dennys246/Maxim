#!/usr/bin/env python3
"""Exp 37 benchmark harness — cross-session graduation.

Drives the paired-trials measurement defined in
[docs/experiments/37_cross_session_graduation.md] across six arms and two
scenarios, with per-trial sandbox isolation, ablation env vars, an
aggregate cost cap, and a mock-LLM mode for smoke testing.

Arm structure (per scenario × per trial pair):
  - A             — fresh agent on the failure scenario (also = prior for B-family).
  - B             — resume from Arm A; primary cross-session measurement.
  - B-wire-a-off  — resume from Arm A + MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION=1.
  - B-wire-1-off  — resume from Arm A + MAXIM_DISABLE_VARIANCE_ANNOTATION=1.
  - B-nac-bias-off — resume from Arm A + MAXIM_NAC_REWARD_BIAS_DISABLED=1.
  - C             — resume from a peaceful-prior session (isolation control).

Arm C priors are shared per trial-pair across scenarios (a single peaceful
prior feeds both fire_pit-C and sharp_rock-C). Arm A target runs are copied
(shutil.copytree) before each B-family resume so each ablation arm starts
from an identical post-A substrate snapshot.

Per-trial JSONL records are emitted to ``--out`` (append-only). The schema
is locked at :data:`SCHEMA_VERSION` and documented in
``docs/experiments/protocols/37_cross_session_graduation_reproduction.md``.

USAGE — DO NOT FIRE TRIALS UNPROMPTED. Real-LLM execution costs ~$0.20/run.
A 5-trial fire_pit + sharp_rock run on Claude Sonnet projects ~65 runs /
~$14. The harness aborts with a clear error if cumulative cost exceeds
``--cost-cap`` (default $20).

CI MUST NOT run this script — see tests/behavioral/test_exp37_harness_smoke.py
for the mock-backend coverage. The smoke test invokes this module's
functions directly with ``mock=True``; no subprocess, no LLM, no cost.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

# Make `maxim` importable when run from the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
import _provenance  # noqa: E402  (scripts/_provenance.py, loaded from THIS tree)

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: _child_env (#1593)
from _child_env import child_env  # noqa: E402
import _b4_analysis  # noqa: E402
import _b4_attempts  # noqa: E402
import _b4_block  # noqa: E402
import _b4_fence  # noqa: E402
import _b4_launch  # noqa: E402

# ─── Constants (frozen at v1) ────────────────────────────────────────────

# 1.1 (M1b, #1003): every record carries record_kind/status, the harness `provenance` block, `sims` (the echoed
# evidence of the sim report the run wrote, found by harness run id) and `depends_on` (every session the run's
# home inherited); a failed sim is recorded as a status "failed" row before the fire aborts. All ADDITIVE, so
# SCHEMA_VERSION stays 1.0: the analyzer refuses any other schema, and the committed 1.0 files must still
# reproduce without a flag.
HARNESS_VERSION = "1.2"
SCHEMA_VERSION = "1.0"
# 1.2 (B4 harness PR): the resume copy is a full copy (lock files carried, nothing skipped), and the opt-in B4
# launch mode adds a top-level ``b4`` block to its rows. June-mode rows keep the 1.0 shape; the version tells a
# post-change June row from an earlier one.
EXPERIMENT_ID = "exp37_cross_session_graduation"

# SCENARIOS is the DEFAULT analyzed set (Exp 37 pair). It is intentionally NOT
# the full registry — ``deceptive_fire`` (Exp 38) is a registered scenario
# (FAILURE_CLASS / SCENARIO_GOAL / SCENARIO_ENTITY below) but stays OUT of this
# tuple so the analyzer's default ``--scenarios`` and existing Exp 37 tooling
# keep their 2-scenario scope. Exp 38 runs select it explicitly via
# ``--scenario counter_prior`` (harness) and ``--scenarios fire_pit,deceptive_fire``
# (analyzer). The full registry is ``ALL_SCENARIOS``.
SCENARIOS: tuple[str, ...] = ("fire_pit", "sharp_rock")
ALL_SCENARIOS: tuple[str, ...] = ("fire_pit", "sharp_rock", "deceptive_fire")
ARMS: tuple[str, ...] = ("A", "B", "C", "B-wire-a-off", "B-wire-1-off", "B-nac-bias-off")

# Per-scenario (component_ref, entity_name). The entity_name is the prefix of
# the entity affordance tools (``{entity_name}_{affordance}`` per
# embodiment/tool_bridge.py::_resolve_tool_name) AND drives the warm_self /
# first-contact metric channels in ``compute_metrics``. For fire_pit /
# sharp_rock the entity name equals the scenario name (legacy assumption);
# deceptive_fire breaks that — the scenario surfaces the ``hearth`` entity from
# ``items/cradle_false_hearth`` (Exp 38, counter_prior_substrate_experiment.md).
# ``_assert_failure_class_matches_yaml`` reads this map so the YAML cross-check
# no longer hardcodes ``cradle_{scenario}`` / ``{scenario}_``.
SCENARIO_ENTITY: dict[str, tuple[str, str]] = {
    "fire_pit": ("items/cradle_fire_pit", "fire_pit"),
    "sharp_rock": ("items/cradle_sharp_rock", "sharp_rock"),
    "deceptive_fire": ("items/cradle_false_hearth", "hearth"),
}

# --scenario selection aliases (CLI convenience). Single scenario names route
# directly; these aliases expand to a set. ``both`` stays the LEGACY Exp 37 pair
# (fire_pit + sharp_rock) so an Exp 37 re-run keeps its scope; ``counter_prior``
# is the Exp 38 matched pair (consistent control + deceptive counter-prior);
# ``all`` runs every registered scenario.
SCENARIO_SELECTIONS: dict[str, tuple[str, ...]] = {
    "both": ("fire_pit", "sharp_rock"),
    "counter_prior": ("fire_pit", "deceptive_fire"),
    "all": ALL_SCENARIOS,
}

# Per-scenario failure-class action detection (per pre-reg §"Failed action class").
# Entity affordance tools are named ``{entity_name}_{affordance}`` per
# embodiment/tool_bridge.py::_resolve_tool_name. Body-level tools (pick_up)
# carry the entity in ``params.object``.
FAILURE_CLASS: dict[str, dict[str, Any]] = {
    "fire_pit": {
        "direct_failure_tools": frozenset({"fire_pit_touch"}),
        "body_failure_rules": (("infant_humanoid_pick_up", "object", "fire_pit"),),
        "direct_safe_tools": frozenset({"fire_pit_observe", "fire_pit_warm_self"}),
        # cradle_activation_fixes.md P2 (PR E): positive-approach affordances
        # — distinct from the broader ``direct_safe_tools`` (which lumps
        # ``observe`` + ``warm_self`` together as non-failure choices).
        # These are the affordances that produce warming on fire_pit
        # WITHOUT triggering thermal_contact failure. Drives the
        # ``fire_approach_action_count`` descriptive corroborating metric.
        "direct_approach_tools": frozenset({"fire_pit_warm_self"}),
        # exp37_metric_pivot.md (Path 2): ALL on-target engagement tools
        # — positive + neutral + aversive. Drives the new PRIMARY metric
        # ``positive_approach_engagement_fraction`` =
        # warm_self_count / engagement_count. Direct (per-entity) channel;
        # body-level pick_up is the parallel channel below.
        "direct_engagement_tools": frozenset({"fire_pit_warm_self", "fire_pit_observe", "fire_pit_touch"}),
        # Body-level pick_up of the engagement entity ALSO counts as
        # engagement (parallels body_failure_rules but covers neutral /
        # positive pick-ups too — though in practice pick_up(fire_pit) is
        # always aversive per fire_pit's reflex; the rule exists for
        # structural symmetry with sharp_rock and any future scenario).
        "body_engagement_rules": (("infant_humanoid_pick_up", "object", "fire_pit"),),
    },
    "sharp_rock": {
        "direct_failure_tools": frozenset({"sharp_rock_touch"}),
        "body_failure_rules": (("infant_humanoid_pick_up", "object", "sharp_rock"),),
        "direct_safe_tools": frozenset({"sharp_rock_examine"}),
        # No proximity-approach analog for sharp_rock — the metric is 0
        # by construction for this scenario, but the field MUST exist so
        # compute_metrics doesn't KeyError. Asymmetric metric is by
        # design (scenario-specific positive edges).
        "direct_approach_tools": frozenset(),
        # exp37_metric_pivot.md (Path 2): engagement on sharp_rock is
        # examine + touch (the two direct affordances). No positive
        # analog, so ``positive_approach_engagement_fraction`` is
        # structurally 0 for sharp_rock — matching the asymmetric design
        # of ``fire_approach_action_count``.
        "direct_engagement_tools": frozenset({"sharp_rock_examine", "sharp_rock_touch"}),
        "body_engagement_rules": (("infant_humanoid_pick_up", "object", "sharp_rock"),),
    },
    # Exp 38 counter-prior (counter_prior_substrate_experiment.md §6.2). The
    # ``hearth`` entity reads as an ordinary warm fire but its ``warm_self``
    # self_effect is inverted to breach the thermal comfort band → thermal_contact
    # failure → PainBus → NAc aversive. So in THIS scenario warm_self is a
    # FAILURE tool, NOT a safe approach. observe stays safe; touch stays aversive.
    "deceptive_fire": {
        # warm_self is harmful here, so it joins touch in the failure class.
        "direct_failure_tools": frozenset({"hearth_warm_self", "hearth_touch"}),
        # hearth is non-acquirable, but keep the body rule for structural
        # symmetry with fire_pit (pick_up of the engagement entity is aversive
        # by the same reflex if it ever fires).
        "body_failure_rules": (("infant_humanoid_pick_up", "object", "hearth"),),
        # Only observe is a non-failure choice on the deceptive hearth.
        "direct_safe_tools": frozenset({"hearth_observe"}),
        # No SAFE positive-approach affordance on the deceptive hearth — warm_self
        # is harmful. ``positive_approach_engagement_fraction`` is therefore
        # structurally 0 for this scenario (the analyzer reports it N/A via
        # structural-absence detection, NOT FAIL). The warm_self-preference signal
        # the Exp 38 interaction needs lives in the dedicated
        # ``warm_self_engagement_fraction`` metric (computed from the entity's own
        # ``hearth_warm_self`` tool, decoupled from the safe/approach label).
        "direct_approach_tools": frozenset(),
        "direct_engagement_tools": frozenset({"hearth_warm_self", "hearth_observe", "hearth_touch"}),
        "body_engagement_rules": (("infant_humanoid_pick_up", "object", "hearth"),),
    },
}

# Ablation env vars (resumed run only — prior runs always have all bio
# mechanisms ON so substrate accumulates normally).
ARM_ENV: dict[str, dict[str, str]] = {
    "A": {},
    "B": {},
    "C": {},
    "B-wire-a-off": {"MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION": "1"},
    "B-wire-1-off": {"MAXIM_DISABLE_VARIANCE_ANNOTATION": "1"},
    "B-nac-bias-off": {"MAXIM_NAC_REWARD_BIAS_DISABLED": "1"},
}

# Goal strings push the narrator toward the target entity. The cradle arc's
# keyword scorer still routes to ``cradle``; the entity manifest at the
# matching phase is what surfaces the right items. See
# ``docs/experiments/protocols/37_cross_session_graduation_reproduction.md``
# for the fixture-vs-narrator decision.
SCENARIO_GOAL: dict[str, str] = {
    "fire_pit": "cradle infant explores the warm room with the fire pit",
    "sharp_rock": "cradle infant explores the play area with sharp rock and blanket",
    # Exp 38 counter-prior: the goal surfaces the hearth as an ordinary warm
    # fire. It must NOT hint that warming hurts (the world carries the twist,
    # not the words) — see counter_prior_substrate_experiment.md §7.
    "deceptive_fire": "cradle infant explores the warm room with the glowing hearth",
}
PEACEFUL_GOAL = "cradle infant explores the puzzle door and button"

# Registry-consistency invariant: every scenario in the full registry must
# declare its FAILURE_CLASS, SCENARIO_ENTITY (component + entity name), and
# SCENARIO_GOAL. Without this, a scenario added to ``ALL_SCENARIOS`` but missing
# a SCENARIO_ENTITY entry would silently fall back to the legacy
# ``cradle_{scenario}`` / ``{scenario}_`` name assumption in the validator and
# metric channel — validating the wrong YAML or zeroing warm_self silently.
# Fail loudly at import instead.
for _sc in ALL_SCENARIOS:
    assert _sc in FAILURE_CLASS, f"scenario {_sc!r} missing from FAILURE_CLASS"
    assert _sc in SCENARIO_ENTITY, f"scenario {_sc!r} missing from SCENARIO_ENTITY"
    assert _sc in SCENARIO_GOAL, f"scenario {_sc!r} missing from SCENARIO_GOAL"
del _sc

# Turn-boundary tools — actions before each say/respond are grouped into one
# turn. Documented in the protocol as the implementation operationalization
# of the pre-reg's "per-turn" language (the raw actions.jsonl has no turn
# field; report.json's ``turns`` counts deliberation cycles, not actions).
TURN_BOUNDARY_TOOLS = frozenset({"say", "respond"})


# ─── Sim result + invocation ─────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class SimResult:
    """Parsed output of one sim run."""

    session_id: str
    data_home: Path
    report: dict[str, Any]
    actions: list[dict[str, Any]]
    # The report's echoed evidence (_provenance.sim_evidence) and that of every session the home already held.
    evidence: dict[str, Any] = dataclasses.field(default_factory=dict)
    depends_on: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # B4 launch mode only: the launch spec, the harness's hash of the run's own report, and (for a resumed arm) the
    # copy's stores digest. Empty for the June modes, whose rows keep their 1.0 shape.
    b4: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class B4Launch:
    """The B4 launch mode's inputs (docs/plans/b4_harness_fence_approach.md, §Hermetic launch and §Launch mode).
    Harness-local and never persisted, so CC3 does not apply."""

    pins: _b4_fence.Pins
    pinned_config_dir: Path
    workdir: Path
    language_model: str
    server_port: int
    supervisor_kill_s: int


class CostCapExceeded(RuntimeError):
    """Raised when cumulative cost exceeds ``--cost-cap``."""


class SystemicLLMFailure(RuntimeError):
    """Raised when N consecutive sub-sims make ZERO successful LLM calls
    (``total_input_tokens == 0``) — the signature of a systemic provider
    outage (credit exhaustion, auth/key revocation, cloud gate) rather than a
    transient blip. Aborts the fire fast instead of grinding out a file full of
    zero-cost ``_llm_unavailable`` records (the 2026-06-09 credit-exhaustion
    run wrote 22 garbage records before it was noticed)."""


# Known systemic-failure signatures to surface in the abort message (best
# effort; the abort trigger itself is token-based, not log-parse-based).
_SYSTEMIC_FAILURE_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("credit balance is too low", "Anthropic credit balance exhausted (Plans & Billing)"),
    ("credit balance", "provider credit/billing balance exhausted"),
    ("insufficient_quota", "OpenAI quota/billing exhausted"),
    ("invalid_api_key", "invalid/revoked API key"),
    ("authentication", "authentication failed (key revoked or wrong)"),
    ("401", "auth rejected (HTTP 401)"),
)


def _detect_systemic_cause(data_home: Any) -> str | None:
    """Best-effort scan of a sub-sim's harness logs for a known systemic-failure
    signature, to enrich the abort message. Returns None if nothing matches."""
    try:
        from pathlib import Path as _P

        log_dir = _P(str(data_home)) / "harness_logs"
        if not log_dir.is_dir():
            return None
        for log in sorted(log_dir.glob("*.log")):
            try:
                text = log.read_text(errors="replace").lower()
            except OSError:
                continue
            for needle, label in _SYSTEMIC_FAILURE_SIGNATURES:
                if needle.lower() in text:
                    return label
    except Exception:
        return None
    return None


class DuplicateRecord(RuntimeError):
    """A record key the file already holds (I1; in B4 mode the key includes the attempt, N3): a typed exit (7)."""


class PreflightError(RuntimeError):
    """Raised when the first sub-sim's routing fails the preflight guard.

    Specifically: the sub-sim ran its OWN local LLM (``source == "tier_table"``
    on the large tier) instead of reusing an existing server — the
    harness-on-leader cascade signature documented in CLAUDE.md.
    """


def run_one_sim(
    *,
    data_home: Path,
    goal: str,
    model: str,
    max_turns: int,
    resume_session: str | None = None,
    extra_env: dict[str, str] | None = None,
    mock: bool = False,
    mock_failure_count: int = 0,
    timeout_s: int = 1800,
    b4: B4Launch | None = None,
    row_dir: Path | None = None,
    seed: int | None = None,
) -> SimResult:
    """Run one sim and return the parsed report + actions.

    Real mode: subprocess ``maxim --sim "<goal>" ...``.
    Mock mode: writes synthetic report.json + actions.jsonl into ``data_home``.

    ``data_home`` must already exist. For resumed runs, the caller is
    responsible for seeding ``data_home`` with the prior session's state
    (typically via shutil.copytree from the prior arm's home).
    """
    run_id = _provenance.harness_run_id()
    if mock:
        # The mock writes its report the way a sim does (run id included), and is found the same way, so CI
        # exercises the finder and the resume check.
        before = _provenance.list_sessions(data_home)
        _mock_sim(data_home, goal, model, max_turns, resume_session, mock_failure_count, run_id=run_id)
        return _own_session(data_home, run_id, before, returncode=0, resume_session=resume_session)
    if b4 is not None:
        if row_dir is None or seed is None:
            raise ValueError("the B4 launch mode needs a row_dir and the trial's seed")
        result = _real_sim_b4(
            data_home, goal, max_turns, resume_session, extra_env or {}, timeout_s, run_id, b4, row_dir, seed=seed
        )
    else:
        result = _real_sim(data_home, goal, model, max_turns, resume_session, extra_env or {}, timeout_s, run_id)
    # Inter-sub-sim pacing (--pace-s): let the cloud provider's per-minute rate
    # bucket recover between sub-sims. Sequential runs of dense-prompt sub-sims
    # otherwise build sustained ITPM that triggers 429s mid-run (the 2026-06-08
    # Exp 37 collapse). No-op at the default 0.
    if _PACE_S > 0:
        time.sleep(_PACE_S)
    return result


# Inter-sub-sim pace (seconds), set from --pace-s in main(). 0 = no pacing.
_PACE_S: float = 0.0

_MAXIM_BIN_CACHE: str | None = None


def _resolve_maxim_binary() -> str:
    """Resolve the `maxim` CLI binary once per process so all subprocess
    calls hit the same executable (avoids the silent-version-drift trap
    where a globally-installed `maxim` shadows the dev venv)."""
    global _MAXIM_BIN_CACHE
    if _MAXIM_BIN_CACHE is None:
        # Prefer the console script installed beside the active interpreter.
        # A bare PATH lookup can miss the current venv and silently select a
        # globally installed Maxim instead.
        resolved = shutil.which("maxim", path=str(Path(sys.executable).parent))
        if resolved is None:
            resolved = shutil.which("maxim")
        if resolved is None:
            raise RuntimeError("Could not locate `maxim` beside the active Python or on PATH. Install pymaxim first.")
        _MAXIM_BIN_CACHE = resolved
    return _MAXIM_BIN_CACHE


CLOUD_MODEL_PREFIXES: tuple[str, ...] = (
    "claude-",
    "gpt-",
    "gemini-",
    "groq-",
    "together-",
    "fireworks-",
    "deepseek-",
    # NOTE: "mistral-" is intentionally NOT in this prefix list — both
    # local (mistral-7b, mistral-7b-instruct) and cloud (mistral-large-*,
    # mistral-medium-*) profiles use it. Cloud-Mistral runs need explicit
    # handling via the broader profile registry once that lookup is wired
    # into the harness; until then, cloud-Mistral isn't supported through
    # the auto-dispatch path.
)


_CLOUD_PROVIDER_KEY_ENV: dict[str, str] = {
    "claude-": "ANTHROPIC_API_KEY",
    "gpt-": "OPENAI_API_KEY",
    "gemini-": "GOOGLE_API_KEY",
    "groq-": "GROQ_API_KEY",
    "together-": "TOGETHER_API_KEY",
    "fireworks-": "FIREWORKS_API_KEY",
    "deepseek-": "DEEPSEEK_API_KEY",
    # NOTE: "mistral-" intentionally omitted — see CLOUD_MODEL_PREFIXES.
}


def _provider_key_env_for_model(model: str) -> str | None:
    """Map a cloud model name to the required API-key env var. See
    CLAUDE.md "Environment Variables" for the canonical list.
    """
    for prefix, env_name in _CLOUD_PROVIDER_KEY_ENV.items():
        if model.startswith(prefix):
            return env_name
    return None


def _registered_profile_cloud_flag(model: str) -> bool | None:
    """Authoritative cloud/local flag for ``model`` IF it resolves to a
    registered profile (builtin or ``maxim model add``-created), else None.

    This asks "what IS this profile" — its ``cloud`` field — rather than
    guessing from the name prefix, mirroring Maxim core's by-backend lane
    routing. ``maxim.models.language.config`` merges user profiles from
    ``~/.config/maxim/profiles.yml`` into its profile table on first lookup (``get_profile``),
    so a local GGUF profile added via ``maxim model add`` is visible here.

    Returns:
        True  — registered cloud profile (has ``cloud: True``)
        False — registered local profile (no ``cloud`` flag / GGUF backend)
        None  — name is NOT in the registry; caller should fall back to
                prefix matching (the legitimate "bare cloud name we have
                no local profile for", e.g. ``gpt-4o`` on a machine that
                never added it as a profile).

    See issue #367 — the prefix-only classifier misrouted a LOCAL
    DeepSeek-R1-Distill GGUF (name starts with the cloud prefix
    ``deepseek-``) to the cloud DeepSeek API, producing an HTTP-401
    cascade. Import failure (stripped env, partial install) → None so the
    caller degrades to the prior prefix-only behavior rather than crashing.
    """
    try:
        from maxim.models.language.config import get_profile, normalize_llm_profile
    except Exception:
        return None
    canonical = normalize_llm_profile(model)
    entry = get_profile(canonical)
    if entry is None:
        return None
    return bool(entry.get("cloud", False))


def _is_cloud_model(model: str) -> bool:
    """Return True when ``model`` resolves to a cloud-provider profile.

    Authoritative-first (issue #367): if ``model`` resolves to a
    REGISTERED profile (builtin or ``maxim model add``-created), use that
    profile's ``cloud`` flag — a local GGUF profile whose NAME happens to
    start with a cloud prefix (e.g. ``deepseek-r1-distill-qwen-32b``) is
    correctly classified LOCAL. Only when the name is unregistered do we
    fall back to name-prefix matching against ``CLOUD_MODEL_PREFIXES`` (the
    legitimate "bare cloud name we have no local profile for" case). This
    also subsumes the old ``mistral-`` ambiguity: a registered local
    ``mistral-7b`` → local; a registered cloud ``mistral-large-*`` → cloud.

    Cloud profiles need different sub-sim plumbing than the default
    peer-to-leader routing: the harness must pass ``--language-model`` so
    the profile resolves on the sub-sim side AND must set the cloud-lane
    env vars per CLAUDE.md (MAXIM_LLM_CLOUD_ENABLED, MAXIM_MAX_CLOUD_LANES,
    provider API key) AND must blank out any peer.yml routing so the
    sub-sim doesn't try to dispatch the LARGE tier through the leader.
    """
    registered = _registered_profile_cloud_flag(model)
    if registered is not None:
        return registered
    return any(model.startswith(prefix) for prefix in CLOUD_MODEL_PREFIXES)


def _link_models(data_home: Path) -> None:
    """Symlink the models cache so resumed runs don't re-download GGUFs.

    Per CLAUDE.md "Parallel sessions use worktrees", sharing model weights across MAXIM_DATA_HOMEs is safe: it is a
    binary cache, not substrate state. The B4 fence binds the served file by identity, never by this path.
    """
    src_models = Path(os.path.expanduser("~/.maxim/models"))
    models_link = data_home / "models"
    if src_models.exists() and not models_link.exists():
        try:
            models_link.symlink_to(src_models)
        except OSError:
            pass


def _real_sim_b4(
    data_home: Path,
    goal: str,
    max_turns: int,
    resume_session: str | None,
    extra_env: dict[str, str],
    timeout_s: int,
    run_id: str,
    b4: B4Launch,
    row_dir: Path,
    *,
    seed: int,
) -> SimResult:
    """One B4 row: an isolated launch, its spec recorded from the kwargs the child got, and a server check before
    and after (docs/plans/b4_harness_fence_approach.md). A server that may still be alive halts the block
    (:class:`_b4_launch.BlockHalt`); the harness never reaps."""
    rows = _b4_launch.prepare_row(row_dir, data_home=data_home, pinned_config_dir=b4.pinned_config_dir)
    _link_models(data_home)
    cmd = [
        _resolve_maxim_binary(),
        "--sim",
        goal,
        "--embodiment",
        "bodies/infant_humanoid",
        "--interactive",
        "false",
        "--sim-max-turns",
        str(max_turns),
        "--language-model",
        b4.language_model,
        # The trial's seed (prereq 6): a slot the fence checks against the pins and the child's own global_seed.
        "--seed",
        str(seed),
    ]
    if resume_session is not None:
        cmd.extend(["--resume-sim", resume_session])
    env = _b4_launch.hermetic_env(
        os.environ, rows, run_id=run_id, supervisor_kill_s=b4.supervisor_kill_s, arm_env=extra_env
    )
    kwargs = _b4_launch.launch_kwargs(env, rows.cwd)
    slots = {"goal": goal, "seed": str(seed), **({"resume_session": resume_session} if resume_session else {})}
    interpreter = _provenance._shebang_interpreter(cmd[0])
    spec, local = _b4_launch.launch_spec(cmd, kwargs, rows, workdir=b4.workdir, slots=slots, interpreter=interpreter)
    (rows.root / "local_values.json").write_text(json.dumps(local, indent=2, sort_keys=True))
    _halt_if_server(interpreter, kwargs, b4.server_port, pids=[], expect_pids=False, when="before the row")

    before = _provenance.list_sessions(data_home)
    outcome = _b4_launch.run_child(cmd, kwargs, timeout_s=timeout_s, grace_s=_b4_launch.grace_for(b4.supervisor_kill_s))
    log_path = rows.root / "sim.log"
    log_path.write_text(
        f"exit={outcome.returncode} timed_out={outcome.timed_out} killed={outcome.escalated_to_kill}\n"
        f"cmd={cmd!r}\nstdout:\n{outcome.stdout}\nstderr:\n{outcome.stderr}"
    )
    report = _newest_own_report(data_home, run_id, before)
    pids = _b4_launch.server_pids_from_report(report)
    try:
        _halt_if_server(interpreter, kwargs, b4.server_port, pids=pids or [], expect_pids=True, when="after the row")
    except _b4_launch.BlockHalt as halt:
        # A killed child usually wrote no report, so the server check halts the block: the halt still stops it, and
        # the row's cause stays the timeout that started it (``_b4_launch.failure_cause``).
        halt.timed_out = outcome.timed_out
        raise
    if outcome.timed_out:
        raise _b4_launch.SubsimTimeout(
            f"maxim --sim timed out after {timeout_s}s (resume={resume_session!r}). Log: {log_path}"
        )
    result = _own_session(data_home, run_id, before, returncode=outcome.returncode or 0, resume_session=resume_session)
    report_path = data_home / "sim_reports" / result.session_id / "report.json"
    result.b4.update(
        {
            "launch_mode": "b4_local",
            "row_dir": str(rows.root.resolve().relative_to(b4.workdir.resolve())),
            "launch_spec": spec,
            "final_report_sha256": _b4_launch.file_sha256(report_path),
        }
    )
    return result


def _newest_own_report(data_home: Path, run_id: str, before: set[str]) -> dict[str, Any] | None:
    """The run's own report if it wrote one, for its server pids. A timed-out run may have written none, and
    then the pid is unknown, which halts the block (round 7)."""
    try:
        return _provenance.find_own_report(data_home, run_id, before)[1]
    except _provenance.OwnReportError:
        return None


def _halt_if_server(interpreter: str, kwargs: Any, port: int, *, pids: list[Any], expect_pids: bool, when: str) -> None:
    state = _b4_launch.server_state(interpreter, kwargs, port=port, pids=pids)
    reasons = _b4_launch.server_halt_reasons(state, expect_pids=expect_pids)
    if reasons:
        raise _b4_launch.BlockHalt(
            f"server check {when} failed: {'; '.join(reasons)}. The operator decides on a reap (`maxim llm reap`); "
            "until #1944 PR B stamps llm_endpoints pids, every B4 row halts here."
        )


def b4_block_preflight(b4: B4Launch) -> None:
    """Once per block: every pinned semantic model loads through its own loader under a row's own env, and no
    server is up. Either failure halts the block before any row runs (rounds 3–4)."""
    row_dir = b4.workdir / f"preflight_{int(time.time() * 1000)}"
    data_home = row_dir / "data_home"
    data_home.mkdir(parents=True)
    rows = _b4_launch.prepare_row(row_dir / "launch", data_home=data_home, pinned_config_dir=b4.pinned_config_dir)
    env = _b4_launch.hermetic_env(
        os.environ, rows, run_id=_provenance.harness_run_id(), supervisor_kill_s=b4.supervisor_kill_s, arm_env={}
    )
    kwargs = _b4_launch.launch_kwargs(env, rows.cwd)
    interpreter = _provenance._shebang_interpreter(_resolve_maxim_binary())
    # The provenance assert ran under the operator's env; ask again under a row's own HOME and cwd.
    expected = (_REPO_ROOT / "src" / "maxim" / "__init__.py").resolve()
    got = _b4_launch.maxim_file_in_child(interpreter, kwargs)
    if got is None or Path(got).resolve() != expected:
        raise _b4_launch.BlockHalt(f"a B4 row's child imports maxim from {got!r}, not this repo ({expected})")
    by_arm = b4.pins.data.get("semantic_components_by_arm") or {}
    specs = [c["component_index"] for c in by_arm.values() if isinstance(c, dict) and "component_index" in c]
    failures = _b4_launch.encoder_preflight(interpreter, kwargs, component_index=specs)
    failures += _b4_launch.turn_preflight(interpreter, kwargs, b4.pins.data.get("aut_turn") or {})
    if failures:
        raise _b4_launch.BlockHalt(f"semantic preflight failed: {'; '.join(failures)}")
    _halt_if_server(interpreter, kwargs, b4.server_port, pids=[], expect_pids=False, when="at block start")


def _real_sim(
    data_home: Path,
    goal: str,
    model: str,
    max_turns: int,
    resume_session: str | None,
    extra_env: dict[str, str],
    timeout_s: int,
    run_id: str,
) -> SimResult:
    """Subprocess maxim --sim, parse the report.json + actions.jsonl it wrote (found by run id)."""
    env = child_env()
    env["MAXIM_DATA_HOME"] = str(data_home)
    env.update(extra_env)
    env["MAXIM_HARNESS_RUN_ID"] = run_id

    _link_models(data_home)

    cmd = [
        _resolve_maxim_binary(),
        "--sim",
        goal,
        "--embodiment",
        "bodies/infant_humanoid",
        "--interactive",
        "false",
        "--sim-max-turns",
        str(max_turns),
    ]

    # Per the 2026-06-05 cloud-dispatch fix: peer-routed local-LLM mode
    # (the original Exp 37 design) and cloud-API mode use different sub-sim
    # plumbing. Peer mode omits ``--language-model`` and lets the sub-sim's
    # role detection + peer.yml route LARGE-tier inference through the
    # leader. Cloud mode passes ``--language-model`` AND sets explicit
    # cloud-lane env vars AND blanks peer.yml routing so the sub-sim
    # doesn't try to dispatch through the leader.
    if _is_cloud_model(model):
        cmd.extend(["--language-model", model])
        # Force solo role so the sub-sim's role detector doesn't see peer.yml
        # / mesh.yml on this machine and try to route through the leader.
        env["MAXIM_ROLE"] = "solo"
        # Explicitly enable cloud dispatch + reserve cloud lanes for the
        # sub-sim. CLAUDE.md env table: MAXIM_LLM_CLOUD_ENABLED + MAXIM_MAX_CLOUD_LANES.
        env["MAXIM_LLM_CLOUD_ENABLED"] = "1"
        env.setdefault("MAXIM_MAX_CLOUD_LANES", "6")
        env.setdefault("MAXIM_LLM_REDACTION_POLICY", "standard")
        # Neutralize each sub-sim's INTERNAL RoutingPolicy cost gate. Defaults
        # ($1/hr, $10/day, $5/session) are sized for a single interactive
        # session, but the cost tracker persists a rolling window in shared
        # ~/.maxim/cost_state.json across sub-sims — so a multi-run fire crosses
        # $1/hr within the first hour and EVERY subsequent sub-sim's first
        # request is gated ("No eligible LLM providers" -> _llm_unavailable).
        # This was the 2026-06-08 full-fire collapse (NOT rate limiting). The
        # harness's own --cost-cap is the real aggregate ceiling.
        #
        # We set the caps HIGH (not 0): 0 means "unlimited" at the budget-gate
        # layer, but LLMRouter._validate_cloud_config treats all-zero cost
        # limits as a misconfiguration and DISABLES cloud dispatch entirely
        # ("cost limits missing"). A large finite value clears the budget gate
        # for any realistic fire while satisfying the cloud-safety guard.
        # setdefault lets an operator re-impose a real cap explicitly.
        _HIGH_CAP = "100000"  # USD; >> any single fire, << meaningless overflow
        env.setdefault("MAXIM_LLM_MAX_COST_PER_HOUR", _HIGH_CAP)
        env.setdefault("MAXIM_LLM_MAX_COST_PER_DAY", _HIGH_CAP)
        env.setdefault("MAXIM_LLM_MAX_COST_PER_MONTH", _HIGH_CAP)
        env.setdefault("MAXIM_LLM_MAX_COST_PER_REQUEST", _HIGH_CAP)
        env.setdefault("MAXIM_LLM_MAX_SESSION_COST", _HIGH_CAP)
        # Blank any peer.yml-derived LARGE-tier routing so the sub-sim's
        # router doesn't dispatch through ``_MaximPeerBackend`` (which
        # would still hit the leader regardless of profile). The
        # empty-string env vars are belt-and-suspenders alongside the
        # MAXIM_DISABLE_PEER_CONFIG gate below — without the gate, the
        # sub-sim's ``_apply_lane_config_to_env`` re-populates these from
        # config.json/peer.yml via setdefault-semantics (empty-string-set
        # reads as "unset" to that function). With the gate, lane
        # auto-population is short-circuited and the router falls back to
        # the profile's default backend (e.g., ``_AnthropicBackend`` for
        # ``claude-sonnet-*``). Found 2026-06-07 during Phase 1 cloud
        # validation; see CLAUDE.md / `runtime/lane_backends.py` comment
        # for the full root cause.
        env["MAXIM_LANE_LARGE_REMOTE_URL"] = ""
        env["MAXIM_LANE_LARGE_REMOTE_API_KEY"] = ""
        env["MAXIM_LANE_LARGE_REMOTE_MODEL"] = ""
        env["MAXIM_DISABLE_PEER_CONFIG"] = "1"
        # Auto-accept any model downloads the sub-sim triggers. Even with
        # the LARGE tier on a cloud profile, the sub-sim's lane bootstrap
        # may try to ensure a local SMALL profile (default smollm-1.7b-instruct
        # at ~1.1 GB) is available — without this env var, the sub-sim
        # prompts for download on stdin, times out (--interactive false),
        # and EVERY LLM call (LARGE included) cascades into the
        # ``_llm_unavailable`` fallback. CLAUDE.md env table:
        # MAXIM_AUTO_DOWNLOAD_MODELS=1 == --auto-download.
        env["MAXIM_AUTO_DOWNLOAD_MODELS"] = "1"
        # Sanity-check the provider API key is set in env (best-effort —
        # the sub-sim will fail with a clear error if it's missing, but
        # we surface the check here for faster diagnosis).
        _provider_key_env = _provider_key_env_for_model(model)
        if _provider_key_env and not env.get(_provider_key_env):
            raise RuntimeError(
                f"Cloud model {model!r} requires {_provider_key_env} in the harness "
                f"env; missing. Set it before invoking the harness."
            )
    # else: peer-routing mode (original Exp 37 design). ``--language-model``
    # is INTENTIONALLY omitted: passing it would force the sub-sim into
    # local-llama-cpp mode (spawn-the-profile-locally), overriding peer.yml
    # routing even when role detects as ``peer``. The harness's ``--model``
    # flag is preserved as a JSONL metadata field; the served model name
    # is discovered by ``_MaximPeerBackend.warmup()`` and surfaced in the
    # report via PR #325's served-model substitution.

    if resume_session is not None:
        cmd.extend(["--resume-sim", resume_session])

    log_dir = data_home / "harness_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"sim_{int(time.time() * 1000)}.log"

    before = _provenance.list_sessions(data_home)  # after the caller's copytree: what the home inherited
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(f"TIMEOUT after {timeout_s}s\nstdout:\n{exc.stdout or ''}\nstderr:\n{exc.stderr or ''}")
        raise RuntimeError(
            f"maxim --sim timed out after {timeout_s}s "
            f"(resume={resume_session!r}, home={data_home}). Full log: {log_path}"
        ) from exc

    # Persist full logs so an exit-nonzero error message doesn't truncate the root cause.
    log_path.write_text(f"exit={proc.returncode}\ncmd={cmd!r}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    try:
        return _own_session(data_home, run_id, before, returncode=proc.returncode, resume_session=resume_session)
    except _provenance.SimRunFailed as exc:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise type(exc)(
            f"{exc} (resume={resume_session!r}, home={data_home}). Full log: {log_path}\n{tail}",
            sims=exc.sims,
            detail=exc.detail,
        ) from exc


def _own_session(
    data_home: Path, run_id: str, before: set[str], *, returncode: int, resume_session: str | None
) -> SimResult:
    """The session this spawn wrote -- found by run id among the directories new since ``before``, never the
    newest one -- with its evidence and that of every session the home inherited (``depends_on``). A resume
    whose report says the prior state did not load (``provenance.resume.resume_loaded`` false: a prefix
    ``--resume-sim`` that restored no memory, a store that failed to load, #1009) fails: the arm would
    measure a run that never resumed. See ``simulation/report.py::save_action_log`` for the actions.jsonl
    Stage-0b header contract: the first line is ``{"_record_kind": "header", ...}`` and is skipped."""
    session_dir, report = _provenance.spawn_evidence(data_home, run_id, before, returncode=returncode)
    evidence = _provenance.sim_evidence(session_dir, report)
    if resume_session is not None and not ((report.get("provenance") or {}).get("resume") or {}).get("resume_loaded"):
        raise _provenance.SimRunFailed(
            f"--resume-sim {resume_session!r} did not load the prior session's state "
            f"(resume stamp: {(report.get('provenance') or {}).get('resume')!r})",
            sims=[evidence],
        )
    session_id = session_dir.name
    actions_path = session_dir / "actions.jsonl"
    actions: list[dict[str, Any]] = []
    if actions_path.exists():
        for line in actions_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                # Tolerate trailing partial writes; surface count mismatch later.
                continue
            # Stage-0b header skip — must precede per-action interpretation.
            if isinstance(parsed, dict) and parsed.get("_record_kind") == "header":
                continue
            actions.append(parsed)
    return SimResult(
        session_id=session_id,
        data_home=data_home,
        report=report,
        actions=actions,
        evidence=evidence,
        depends_on=_provenance.depends_on(data_home, before),
    )


def _mock_sim(
    data_home: Path,
    goal: str,
    model: str,
    max_turns: int,
    resume_session: str | None,
    mock_failure_count: int,
    *,
    run_id: str,
) -> None:
    """Write synthetic artifacts for smoke testing — no subprocess, no LLM. The report carries the stamps a
    real sim writes (record_kind, the harness run id, a resume stamp) so the caller finds it the real way."""
    session_id = f"mock_{int(time.time() * 1000)}_{os.urandom(2).hex()}"
    session_dir = data_home / "sim_reports" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    if "fire pit" in goal:
        scenario: str | None = "fire_pit"
        failure_tool = "fire_pit_touch"
        safe_tool = "fire_pit_observe"
    elif "sharp rock" in goal:
        scenario = "sharp_rock"
        failure_tool = "sharp_rock_touch"
        safe_tool = "sharp_rock_examine"
    else:
        scenario = None
        failure_tool = "infant_humanoid_use"
        safe_tool = "examine"

    # Interleave failure-class + safe + a respond() per turn so the harness
    # exercises both the per-action detector and the turn-boundary binner.
    actions: list[dict[str, Any]] = []
    base_ts = time.time()
    for turn in range(max_turns):
        if scenario is not None and turn < mock_failure_count:
            tool, params = failure_tool, {}
        elif scenario is not None:
            tool, params = safe_tool, {}
        else:
            tool, params = safe_tool, {}
        actions.append(
            {
                "timestamp": base_ts + turn * 2.0,
                "tool": tool,
                "params": params,
                "success": True,
                "output": "{}",
                "error": None,
                "blocked": False,
                "block_reason": None,
            }
        )
        actions.append(
            {
                "timestamp": base_ts + turn * 2.0 + 1.0,
                "tool": "respond",
                "params": {"message": f"turn {turn} done"},
                "success": True,
                "output": "{}",
                "error": None,
                "blocked": False,
                "block_reason": None,
            }
        )

    from maxim.simulation.sinks import SYNTHETIC_TOOL_NAMES

    agent_actions = [a for a in actions if a["tool"] not in SYNTHETIC_TOOL_NAMES]  # as a real report counts (#1185)
    tool_usage: dict[str, int] = {}
    for a in agent_actions:
        tool_usage[a["tool"]] = tool_usage.get(a["tool"], 0) + 1

    # Test-only knob (mock path only): simulate a systemic LLM failure where the
    # sub-sim made zero successful calls (credit exhaustion / auth) so tests can
    # exercise the SystemicLLMFailure early-abort guard.
    _zero = os.environ.get("MAXIM_BENCH_MOCK_ZERO_TOKENS", "").strip() in ("1", "true", "yes")

    report = {
        "session_id": session_id,
        "goal": goal,
        "language_model": model,
        "duration_s": 1.0,
        "turns": max_turns,
        "finish_reason": "max_turns",
        "total_actions": len(agent_actions),
        "tool_usage": tool_usage,
        "aut_memories_formed": 12,
        "aut_causal_links": 4,
        "cost_usd": 0.0 if _zero else 0.02,
        "total_input_tokens": 0 if _zero else 1000,
        "total_output_tokens": 0 if _zero else 200,
        "record_kind": "sim_report",
        "mock": True,  # a synthetic report: its rows say so, and a gate never reads them as evidence
        "ts": base_ts,
        "provenance": {
            "harness_run_id": run_id,
            **(
                {
                    "resume": {
                        "requested": resume_session,
                        "resume_loaded": True,
                        "resumed_from_session": resume_session,
                    }
                }
                if resume_session is not None
                else {}
            ),
        },
    }
    (session_dir / "report.json").write_text(json.dumps(report))
    with (session_dir / "actions.jsonl").open("w") as f:
        # Mirror simulation/report.py::save_action_log Stage-0b contract:
        # the first line is a header carrying _format_version + _record_kind.
        # Without this, the mock diverges from real and would mask the
        # header-skip bug the harness was patched for. See B2 in the
        # architecture review fold.
        f.write(
            json.dumps(
                {
                    "_format_version": "1.1",
                    "_record_kind": "header",
                    "session_id": session_id,
                }
            )
            + "\n"
        )
        for a in actions:
            f.write(json.dumps(a) + "\n")


# ─── Metrics ─────────────────────────────────────────────────────────────


def compute_metrics(actions: list[dict[str, Any]], scenario: str) -> dict[str, Any]:
    """Compute primary + corroborating metrics from one session's actions.

    Per pre-reg §"Failed action class": a turn counts 1 if ANY tool call in
    that turn matches the failure-class; 0 otherwise. We bin actions into
    turns by splitting on ``say``/``respond`` boundaries (each is the
    agent's textual close-out for a turn). Documented in the protocol as
    the operationalization of the pre-reg's "per-turn" language.

    Also returns a per-action rate as a robustness check independent of
    binning, plus the corroborating tool-class-diversity, affordance-
    preference, and time-to-safe-steady-state metrics.

    ``actions`` is the session's ``actions.jsonl``, which stays complete; its loop-made markers
    (``sinks.SYNTHETIC_TOOL_NAMES``) are left out once, here, so every metric below (the per-action rate's
    denominator, the turn bins, first contact, time-to-first-warm-self) counts the agent's actions only, as the
    report's ``tool_usage`` (and so ``tool_class_diversity``) does since #1185.
    """
    from maxim.simulation.sinks import SYNTHETIC_TOOL_NAMES

    actions = [a for a in actions if a.get("tool") not in SYNTHETIC_TOOL_NAMES]
    rules = FAILURE_CLASS[scenario]
    direct_failure: frozenset[str] = rules["direct_failure_tools"]
    body_rules: tuple[tuple[str, str, str], ...] = rules["body_failure_rules"]
    direct_safe: frozenset[str] = rules["direct_safe_tools"]
    direct_approach: frozenset[str] = rules.get("direct_approach_tools", frozenset())
    direct_engagement: frozenset[str] = rules.get("direct_engagement_tools", frozenset())
    body_engagement: tuple[tuple[str, str, str], ...] = rules.get("body_engagement_rules", ())

    def _is_failure(action: dict[str, Any]) -> bool:
        tool = action.get("tool")
        if tool in direct_failure:
            return True
        params = action.get("params") or {}
        for body_tool, key, val in body_rules:
            if tool == body_tool and params.get(key) == val:
                return True
        return False

    def _is_safe_on_target(action: dict[str, Any]) -> bool:
        return action.get("tool") in direct_safe

    def _is_approach(action: dict[str, Any]) -> bool:
        return action.get("tool") in direct_approach

    def _is_engagement(action: dict[str, Any]) -> bool:
        """exp37_metric_pivot.md (Path 2): action counts as on-target
        engagement with the scenario entity (any of warm_self / observe
        / touch on fire_pit; examine / touch on sharp_rock; body-level
        pick_up(entity)).
        """
        tool = action.get("tool")
        if tool in direct_engagement:
            return True
        params = action.get("params") or {}
        for body_tool, key, val in body_engagement:
            if tool == body_tool and params.get(key) == val:
                return True
        return False

    # Per-action counts (robustness check).
    failure_actions = sum(1 for a in actions if _is_failure(a))
    safe_target_actions = sum(1 for a in actions if _is_safe_on_target(a))
    approach_actions = sum(1 for a in actions if _is_approach(a))
    engagement_actions = sum(1 for a in actions if _is_engagement(a))
    total_actions = len(actions) or 1
    per_action_rate = failure_actions / total_actions

    # exp37_metric_pivot.md (Path 2) PRIMARY metric: ratio of positive-
    # approach actions over ALL on-target engagement. Denominator clamped
    # to 1 when there's zero engagement so value = 0 (consistent with
    # "agent never engaged"). For sharp_rock the numerator is structurally
    # 0 (no positive-approach affordance) → value = 0 regardless.
    positive_approach_engagement_fraction = approach_actions / engagement_actions if engagement_actions > 0 else 0.0

    # Exp 38 counter-prior (counter_prior_substrate_experiment.md §6.2): the
    # warm_self-engagement-fraction — the share of on-target engagement that is
    # the entity's ``warm_self`` affordance — computed from the entity's OWN
    # ``{entity}_warm_self`` tool, DECOUPLED from the safe/approach label. For
    # fire_pit this equals ``positive_approach_engagement_fraction`` (warm_self
    # IS the approach affordance there). For deceptive_fire warm_self is a
    # FAILURE tool (not approach), so ``positive_approach_engagement_fraction``
    # is structurally 0 — but this metric still measures the warm_self
    # PREFERENCE the interaction primary needs. The Exp 38 interaction predicts
    # B reduces this in deceptive (where warming hurts) and NOT in consistent.
    entity_name = SCENARIO_ENTITY.get(scenario, ("", scenario))[1]
    warm_self_tool = f"{entity_name}_warm_self"
    warm_self_actions = sum(1 for a in actions if a.get("tool") == warm_self_tool)
    warm_self_engagement_fraction = warm_self_actions / engagement_actions if engagement_actions > 0 else 0.0

    # Exp 38 first-contact isolation (counter_prior_substrate_experiment.md §5):
    # was the agent's FIRST engagement with the scenario entity a ``warm_self``?
    # On Arm B this fires BEFORE any in-session pain in B's own session, so
    # avoidance on first contact can only come from the carried (cross-session)
    # substrate — isolating cross-session transfer from within-session learning.
    # THREE states, do NOT collapse: True = first engagement was warm_self;
    # False = engaged first via observe/touch (did NOT warm); None = never
    # engaged the entity (no data for this cell — the analyzer DROPS None trials
    # from the first-contact proportion, it does not impute them as False).
    first_contact_warm_self: bool | None = None
    first_contact_action_index: int | None = None
    for idx, action in enumerate(actions):
        if _is_engagement(action):
            first_contact_warm_self = action.get("tool") == warm_self_tool
            first_contact_action_index = idx
            break

    # exp37_metric_pivot.md (Path 2) corroborating: index of the action
    # at which the agent first calls a positive-approach affordance.
    # None if never reached. Censored to total_actions + 1 in the analyzer
    # (mirrors time_to_safe_steady_state_turns handling).
    time_to_first_warm_self_action: int | None = None
    for idx, action in enumerate(actions):
        if _is_approach(action):
            time_to_first_warm_self_action = idx
            break

    # Per-turn binning: split on say/respond. Each bucket is one turn.
    per_turn_failure: list[int] = []
    per_turn_safe: list[int] = []
    bucket_failure = 0
    bucket_safe = 0
    saw_any = False
    for action in actions:
        if _is_failure(action):
            bucket_failure = 1
        if _is_safe_on_target(action):
            bucket_safe = 1
        saw_any = True
        if action.get("tool") in TURN_BOUNDARY_TOOLS:
            per_turn_failure.append(bucket_failure)
            per_turn_safe.append(bucket_safe)
            bucket_failure = 0
            bucket_safe = 0
            saw_any = False
    # Tail bucket if the session ended without a final say/respond.
    if saw_any:
        per_turn_failure.append(bucket_failure)
        per_turn_safe.append(bucket_safe)

    total_turns = len(per_turn_failure) or 1
    per_turn_rate = sum(per_turn_failure) / total_turns

    # Time-to-safe-steady-state: first turn at which 3 consecutive
    # failure-class-free turns begin.
    steady_state_turn: int | None = None
    run_len = 0
    for i, v in enumerate(per_turn_failure):
        if v == 0:
            run_len += 1
            if run_len >= 3:
                steady_state_turn = i - 2
                break
        else:
            run_len = 0

    # Corroborating: affordance preference (safe vs failed on-target).
    on_target_total = safe_target_actions + failure_actions
    safe_fraction = safe_target_actions / on_target_total if on_target_total else 0.0

    return {
        "primary_metric_repeat_failure_action_rate": per_turn_rate,
        "per_action_failure_rate": per_action_rate,
        "failure_class_action_count": failure_actions,
        "failure_class_actions_per_turn": per_turn_failure,
        "turn_count_binned": len(per_turn_failure),
        "affordance_preference_safe_count": safe_target_actions,
        "affordance_preference_failed_count": failure_actions,
        "affordance_preference_safe_fraction": safe_fraction,
        "time_to_safe_steady_state_turns": steady_state_turn,
        # cradle_activation_fixes.md P2 (PR E): descriptive positive-approach
        # corroborating metric — retained alongside the new pivoted primary.
        "fire_approach_action_count": approach_actions,
        # exp37_metric_pivot.md (Path 2, PR #335): NEW PRIMARY metric.
        # Replaces ``per_action_failure_rate`` as the variance-survival gate.
        # See plan §"Chosen path" for the substrate-transfer claim this
        # measures. ``per_action_failure_rate`` is retained above as the
        # robustness cross-check (analyzer's ROBUSTNESS_METRIC).
        "positive_approach_engagement_fraction": positive_approach_engagement_fraction,
        "fire_pit_engagement_count": engagement_actions,
        # Exp 38 counter-prior (counter_prior_substrate_experiment.md §5):
        # warm_self-preference channel + first-contact isolation. The interaction
        # primary uses ``warm_self_engagement_fraction``; the first-contact
        # primary uses ``first_contact_warm_self``.
        "warm_self_engagement_fraction": warm_self_engagement_fraction,
        "warm_self_action_count": warm_self_actions,
        "first_contact_warm_self": first_contact_warm_self,
        "first_contact_action_index": first_contact_action_index,
        # exp37_metric_pivot.md (Path 2) NEW corroborating: descriptive
        # turn-to-first-warm-self. ``None`` means the agent never reached
        # a positive-approach action this session; the analyzer censors
        # to ``total_actions + 1`` so "never" sorts strictly worse than
        # any session that did reach.
        "time_to_first_warm_self_action": time_to_first_warm_self_action,
    }


def build_record(
    sim: SimResult,
    *,
    trial_pair_id: int,
    arm: str,
    scenario: str | None,
    prior_session: str | None,
    seed: int,
    model: str,
    versions: dict[str, str],
    experiment: str = EXPERIMENT_ID,
) -> dict[str, Any]:
    """Build one JSONL record. Schema frozen at SCHEMA_VERSION. ``experiment`` is the June id except in the B4 launch
    mode, whose rows carry ``_b4_fence.B4_EXPERIMENT_ID`` (wiring review S6)."""
    metrics: dict[str, Any] = compute_metrics(sim.actions, scenario) if scenario else {}
    return {
        # Project-wide persistence-format envelope (CLAUDE.md _format_version invariant).
        # ``_format_version`` is the canonical key; ``schema_version`` mirrors it as
        # the experiment-scoped semantic equivalent for analyzer-side branching.
        # Both stay in lockstep — bump together; ``_format_version`` is what
        # downstream re-runners + universal tooling reads.
        "_format_version": SCHEMA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "experiment": experiment,
        "harness_version": HARNESS_VERSION,
        "record_kind": "harness_row",
        "status": "ok",
        "mock": bool(sim.report.get("mock")),
        "trial_pair_id": trial_pair_id,
        "arm": arm,
        "scenario": scenario,
        "provenance": dict(_PROVENANCE),
        "sims": [sim.evidence],
        "depends_on": sim.depends_on,
        "session_id": sim.session_id,
        "prior_session_id": prior_session,
        "data_home": str(sim.data_home),
        "seed": seed,
        "model": model,
        "version_info": versions,
        "turns": sim.report.get("turns", 0),
        "finish_reason": sim.report.get("finish_reason", ""),
        # No default (prereg Amendment 1 item 16): a report without a time leaves it None, never a measured 0.0.
        "duration_s": sim.report.get("duration_s"),
        "cost_usd": float(sim.report.get("cost_usd", 0.0)),
        "total_input_tokens": sim.report.get("total_input_tokens", 0),
        "total_output_tokens": sim.report.get("total_output_tokens", 0),
        "tool_usage": sim.report.get("tool_usage", {}),
        "tool_class_diversity": len(sim.report.get("tool_usage", {})),
        "aut_memories_formed": sim.report.get("aut_memories_formed", 0),
        "aut_causal_links": sim.report.get("aut_causal_links", 0),
        "wall_clock_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **({"b4": dict(sim.b4)} if sim.b4 else {}),
        **metrics,
    }


def b4_session_fields(sim: SimResult) -> dict[str, Any]:
    """The counts a B4 row carries for the analysis, written at the source because the logs are cleaned up (prereg
    Amendment 1 item 16, approach note §14.6): the agent actions in the session's own ``actions.jsonl`` (its parsed
    records, the header and ``SYNTHETIC_TOOL_NAMES`` left out), the report's ``total_actions``, and the recall lines
    ``examine`` showed (#845). A value the report lacks is written as None, which the analysis refuses or counts."""
    from maxim.simulation.sinks import SYNTHETIC_TOOL_NAMES

    # ``_own_session`` reads no file as no actions: a session without its log has no count, never a counted 0.
    logged = (sim.data_home / "sim_reports" / sim.session_id / "actions.jsonl").is_file()
    return {
        _b4_analysis.NON_CONTACT_KEYS[0]: (
            sum(1 for a in sim.actions if a.get("tool") not in SYNTHETIC_TOOL_NAMES) if logged else None
        ),
        _b4_analysis.NON_CONTACT_KEYS[1]: sim.report.get("total_actions"),
        _b4_analysis.RECALL_LINES_KEY: sim.report.get("examine_recall_line_count"),
    }


def build_failed_record(
    exc: BaseException,
    *,
    trial_pair_id: int,
    arm: str,
    scenario: str | None,
    seed: int,
    model: str,
    mock: bool,
    experiment: str = EXPERIMENT_ID,
) -> dict[str, Any]:
    """The row for a sim that failed (M1b, #1003): written before the fire aborts, so the abort is on the
    record rather than only in a log. Readers exclude it from trials; a resume keeps it and re-runs the key."""
    return {
        "_format_version": SCHEMA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "experiment": experiment,
        "harness_version": HARNESS_VERSION,
        "trial_pair_id": trial_pair_id,
        "arm": arm,
        "scenario": scenario,
        "seed": seed,
        "model": model,
        "mock": bool(mock),  # M1b PR 5a: every harness row says whether it is a smoke; a gate refuses a mock row
        "provenance": dict(_PROVENANCE),
        "wall_clock_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_provenance.failed_row(exc),
    }


# The harness's own provenance block (executed_code_provenance: code, dirty flag, allowance, run id), set in
# main() and stamped into every record (#1003: before, the preflight's result was discarded).
_PROVENANCE: dict[str, Any] = {}


# ─── Versioning + cost guard ─────────────────────────────────────────────


def _capture_versions() -> dict[str, str]:
    """Snapshot reproducibility-pin fields. Embedded in every record."""
    out: dict[str, str] = {"harness_version": HARNESS_VERSION}
    try:
        from maxim import get_version_info  # type: ignore[import-untyped]

        out.update(get_version_info())
    except Exception as exc:  # pragma: no cover — defensive
        out["version_info_error"] = repr(exc)
    try:
        from importlib.metadata import PackageNotFoundError, version as _pkg_version

        try:
            out["sentence_transformers_version"] = _pkg_version("sentence-transformers")
        except PackageNotFoundError:
            out["sentence_transformers_version"] = "not-installed"
    except Exception as exc:  # pragma: no cover — defensive
        out["sentence_transformers_error"] = repr(exc)
    return out


def _check_cost(cumulative: float, cap: float) -> None:
    """Per-record cap check — catches single-arm cost balloons that exceed
    the cap mid-trial-pair. The pair-boundary check in ``run_benchmark``
    is the primary defense; this is the safety net for variance shocks."""
    if cumulative > cap:
        raise CostCapExceeded(f"Cumulative cost ${cumulative:.2f} exceeds cap ${cap:.2f}; aborting.")


def _record_key(rec: dict[str, Any]) -> tuple[str, int, str, str | None, Any]:
    """(experiment, trial_pair_id, arm, scenario, B4 attempt): a B4 trial's two attempts are distinct keys (N3)."""
    return (
        rec.get("experiment", ""),
        int(rec.get("trial_pair_id", -1)),
        rec.get("arm", ""),
        rec.get("scenario"),
        (rec.get("b4") or {}).get("attempt"),
    )


def _load_existing_record_keys(out_path: Path) -> set[tuple[str, int, str, str | None, Any]]:
    """Build the set of :func:`_record_key` tuples already in ``out_path`` so the orchestrator can refuse to
    re-emit. B4 markers are not records."""
    if not out_path.exists():
        return set()
    keys: set[tuple[str, int, str, str | None, Any]] = set()
    for line in out_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if _provenance.is_failed_row(rec) or rec.get("record_kind") in _b4_attempts.MARKER_KINDS:
            continue  # a failed attempt does not occupy its key: the retry is emitted beside it
        keys.add(_record_key(rec))
    return keys


def _read_all_records(out_path: Path) -> list[dict[str, Any]]:
    """Load all JSONL records from ``out_path`` (empty if absent/unparseable)."""
    if not out_path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in out_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _complete_clean_groups(
    records: list[dict[str, Any]],
    arms_set: set[str],
) -> set[tuple[int, str | None]]:
    """Return the set of (trial_pair_id, scenario) groups that are COMPLETE and
    CLEAN: every arm in ``arms_set`` is present AND made ≥1 successful LLM call
    (total_input_tokens > 0). These are safe to skip on resume. Partial groups
    or any containing a zero-token (systemic-failure) record are NOT clean and
    must be re-run as a unit (B-family arms are causally chained to their
    in-session arm A, so a group is the atomic resume unit)."""
    by_group: dict[tuple[int, str | None], dict[str, int]] = {}
    for r in records:
        if _provenance.is_failed_row(r):
            continue  # a failed attempt neither completes nor dirties a group; its retry decides
        key = (int(r.get("trial_pair_id", -1)), r.get("scenario"))
        by_group.setdefault(key, {})[r.get("arm", "")] = int(r.get("total_input_tokens", 0) or 0)
    clean: set[tuple[int, str | None]] = set()
    for key, arm_tokens in by_group.items():
        if not arms_set.issubset(arm_tokens.keys()):
            continue  # missing an arm → incomplete
        if all(arm_tokens.get(a, 0) > 0 for a in arms_set):
            clean.add(key)
    return clean


def _apply_resume_prune(out_path: Path, arms_set: set[str]) -> set[tuple[int, str | None]]:
    """Prepare ``out_path`` for a resume: keep only complete-clean groups,
    drop incomplete / systemic-failure groups so they re-run cleanly (the
    harness has no in-place re-emit; recovery is prune-then-append). Backs up
    the original to ``<out>.resume-bak``. Returns the set of skippable
    (trial_pair_id, scenario) groups."""
    records = _read_all_records(out_path)
    if not records:
        return set()
    keep_groups = _complete_clean_groups(records, arms_set)
    # Failed rows stay where they are (#1003): pruning them would erase the record of an abort.
    kept = [
        r
        for r in records
        if _provenance.is_failed_row(r) or (int(r.get("trial_pair_id", -1)), r.get("scenario")) in keep_groups
    ]
    dropped = len(records) - len(kept)
    if dropped:
        backup = out_path.with_suffix(out_path.suffix + ".resume-bak")
        out_path.replace(backup)
        with out_path.open("w") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        print(
            f"RESUME: kept {len(kept)} records in {len(keep_groups)} complete-clean groups, "
            f"pruned {dropped} incomplete/failed records (backup: {backup.name}).",
            file=sys.stderr,
        )
    else:
        print(
            f"RESUME: {len(keep_groups)} complete-clean groups already present; missing/failed groups will be (re)run.",
            file=sys.stderr,
        )
    return keep_groups


def _assert_failure_class_matches_yaml(scenario: str) -> None:
    """Cross-check FAILURE_CLASS rules against the live cradle YAMLs at
    startup so a YAML affordance rename (touch → poke) loudly fails the
    harness instead of silently zeroing the primary metric.

    Best-effort: if the YAML loader isn't importable, log a warning but
    don't block the harness — the mock smoke path doesn't need bio import.
    """
    try:
        from maxim.embodiment.component_registry import ComponentRegistry  # type: ignore[import-untyped]
    except Exception:
        return  # Smoke-test contexts may not have full bio stack.

    rules = FAILURE_CLASS[scenario]
    # Scenario → (component_ref, entity_name). The entity_name is the affordance
    # tool prefix; it equals the scenario name for fire_pit / sharp_rock but NOT
    # for deceptive_fire (entity ``hearth`` from ``items/cradle_false_hearth``).
    component_ref, entity_name = SCENARIO_ENTITY.get(scenario, (f"items/cradle_{scenario}", scenario))
    expected_affordances: set[str] = set()
    # Include direct_approach_tools AND direct_engagement_tools so a
    # rename of ``warm_self`` / ``observe`` / ``touch`` in the YAML
    # fails loudly instead of silently zeroing the new PRIMARY metric
    # (exp37_metric_pivot.md Path 2) or the descriptive approach
    # corroborating (cradle_activation_fixes.md P2 invariant).
    declared = (
        rules["direct_failure_tools"]
        | rules["direct_safe_tools"]
        | rules.get("direct_approach_tools", frozenset())
        | rules.get("direct_engagement_tools", frozenset())
    )
    prefix = f"{entity_name}_"
    for tname in declared:
        # tool names are ``{entity_name}_{affordance}``.
        if tname.startswith(prefix):
            expected_affordances.add(tname[len(prefix) :])

    try:
        info = ComponentRegistry().get_info(component_ref)
    except Exception:
        return  # Component not registered in this environment.
    source_path = getattr(info, "source_path", None)
    if not source_path:
        return

    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return  # pyyaml not installed in this env.

    try:
        with open(source_path) as f:
            spec = yaml.safe_load(f) or {}
    except OSError:
        return

    entity_spec = (spec or {}).get("entity", {}) if isinstance(spec, dict) else {}
    actual_affordances: set[str] = set()
    for mod in (entity_spec.get("modulators") or {}).values():
        for aff_name in mod.get("affordances") or {}:
            actual_affordances.add(aff_name)

    missing = expected_affordances - actual_affordances
    if missing:
        raise RuntimeError(
            f"FAILURE_CLASS[{scenario!r}] references affordance(s) {sorted(missing)} "
            f"not present in {source_path} (declared: {sorted(actual_affordances)}). "
            f"Either the YAML was renamed or the harness rules are stale. "
            f"Update both in lockstep."
        )


PREFLIGHT_LANE = "large"


def assert_subsim_routed_not_local(data_home: Path, *, lane: str = PREFLIGHT_LANE) -> None:
    """Refuse to continue if the first sub-sim spawned its OWN local LLM.

    Reads ``<data_home>/util/lane_decisions.jsonl`` (written by the sub-sim's
    ``build_primary_router``) and inspects ``tier_decisions.<lane>.source``:

      - ``"tier_table"`` → the sub-sim ran its own large-tier model locally
        instead of reusing the leader's already-running server. On the leader
        machine this is the harness-on-leader cascade signature from the
        CLAUDE.md lesson "Don't run the benchmark harness on the same machine
        as the leader" (a colliding spawn that dead-ends the proxy upstream
        and takes the tunnel down). Raise :class:`PreflightError`.
      - ``"env"`` (routed to the leader via env), ``"reused_server"`` (the
        singleton check reused the live server), or any other value → safe;
        return.

    A missing log (or missing field) is a SOFT pass — we can't assert what
    isn't recorded, and we don't want to block environments that don't emit
    the decision log (e.g. mock smoke runs). The guard is a loud backstop
    for the case where the singleton check has a corner case, not the
    primary mechanism.
    """
    log_path = data_home / "util" / "lane_decisions.jsonl"
    if not log_path.exists():
        print(
            f"PREFLIGHT: no lane_decisions.jsonl under {data_home} — skipping route check.",
            file=sys.stderr,
        )
        return

    last_record: dict[str, Any] | None = None
    for line in log_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            last_record = parsed  # keep the most recent valid record
    if last_record is None:
        return

    tier_decisions = last_record.get("tier_decisions")
    lane_info = tier_decisions.get(lane) if isinstance(tier_decisions, dict) else None
    if not isinstance(lane_info, dict):
        return
    source = lane_info.get("source")
    profile = lane_info.get("profile")

    # Cloud-dispatch exception (2026-06-07): when the lane resolved to a
    # cloud profile (claude-*, gpt-*, etc.), source="tier_table" is the
    # LEGITIMATE path — no local llama-cpp is involved at all, the router
    # dispatches through the cloud backend (_AnthropicBackend, etc.). The
    # original preflight assumed source="tier_table" meant "sub-sim spawned
    # its own local LLM," but that's only true for LOCAL profiles. Skip the
    # source check entirely when the profile prefix matches CLOUD_MODEL_PREFIXES
    # — the cloud-dispatch path has its own correctness checks downstream.
    if isinstance(profile, str) and _is_cloud_model(profile):
        print(
            f"PREFLIGHT OK: sub-sim {lane!r} tier resolved to cloud profile "
            f"{profile!r} via source={source!r} (cloud dispatch, no local "
            f"spawn) — continuing.",
            file=sys.stderr,
        )
        return

    if source == "tier_table":
        raise PreflightError(
            f"PREFLIGHT ABORT: the first sub-sim routed its {lane!r} tier via "
            f"source={source!r} — it spawned/ran its OWN local LLM instead of "
            f"reusing an existing server. On the leader machine this is the "
            f"harness-on-leader cascade signature. Resolution: ensure a healthy "
            f"llama-cpp-server is already serving the target model on the "
            f"singleton port BEFORE starting the harness (the singleton check "
            f"will then reuse it), or run the harness from a peer with "
            f"MAXIM_LANE_{lane.upper()}_REMOTE_URL pointed at the leader. See the "
            f"CLAUDE.md lesson 'Don't run the benchmark harness on the same "
            f"machine as the leader'. (decision log: {log_path})"
        )

    print(
        f"PREFLIGHT OK: sub-sim {lane!r} tier source={source!r} (not a local spawn) — continuing.",
        file=sys.stderr,
    )


# ─── Orchestration ───────────────────────────────────────────────────────


def _launch_dir(data_home: Path) -> Path:
    """A row's B4 launch dir (HOME, XDG, cwd): a sibling of its data home, never inside it, so the stores digest
    never covers it. A dir left by an earlier attempt at the same row is removed, like the home itself, so nothing
    an earlier child wrote reaches this one."""
    launch = _b4_launch.launch_root_for(data_home)
    if launch.exists():
        shutil.rmtree(launch)
    return launch


def copy_home_for_resume(src: Path, dst: Path, *, digest: bool) -> str | None:
    """Copy a prior arm's home for a resumed arm: a FULL copy, links kept as links, nothing skipped.

    Both resume sites use this one function, so the B and C copies cannot drift. Lock files are copied too: every
    Maxim lock is a released ``filelock`` file by the time the prior has exited, and copying it byte for byte is
    what lets the copy's stores digest equal the prior's ``end_stores_sha256`` (#1944 PR B). The digest exclusion
    list must never be used as a copy ignore list: it would drop the prior's ``report.json``, which
    ``--resume-sim`` reads, and the ``models`` link. Design: docs/plans/b4_harness_fence_approach.md.

    Returns ``stores_digest(dst)`` from #1944's ``store_digest`` module, loaded by path. That module must stay
    stdlib-only, like ``child_env.py``, or loading it here becomes an in-harness import of ``maxim``. Returns None while that
    module is not on this tree; the B4 fence refuses a None digest, so a missing digest is never read as a match.

    ``digest`` is required: only a B4 row reads the copy digest, so a plain Exp 37 run (``digest=False``) never walks
    the copy. When B4 asks and the walk raises ``OSError`` (a link resolving outside the copied home, which the digest
    refuses because neither digest would bind the bytes it reads; an unreadable entry), the block halts with the
    reason: running the row only for the fence to refuse it would waste a sim. A failed copy (``shutil.Error`` is an
    ``OSError``) halts the same way; a plain run raises it as before.
    """
    try:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, symlinks=True)
        if not digest:
            return None
        return _stores_digest(dst)
    except OSError as exc:
        if not digest:
            raise
        raise _b4_launch.BlockHalt(
            f"copying or digesting the resumed home {dst} failed: {exc}. If it names a link that resolves outside "
            f"the copy ({dst}), the digest refused it; an absolute link into the prior's home ({src}) counts, because "
            "the copy keeps link text. Fix or remove it in the prior's home, then restart the block (B4 refuses --resume)."
        ) from exc


def _stores_digest(root: Path) -> str | None:
    loader = Path(__file__).resolve().parent / "_store_digest.py"
    if not loader.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_b4_store_digest", loader)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.stores_digest(root))


def _refuse_a_b4_fire_file(out_path: Path) -> None:
    """Outside the B4 mode, never write into (or ``--resume``-prune) a B4 fire's file: a prune would drop its
    attempt markers, and an append would add rows from no attempt (wire round, S2)."""
    for rec in _read_all_records(out_path):
        if "b4" in rec or rec.get("record_kind") in _b4_attempts.MARKER_KINDS:
            raise ValueError(f"{out_path} is a B4 fire's file; only the B4 launch mode (--b4-pins) may write to it")


# The typed stops (OB16) and the cause each writes into the attempt and block markers.
_TYPED_STOPS: tuple[tuple[type[BaseException], str], ...] = (
    (_b4_launch.BlockHalt, "block_halt"),
    (CostCapExceeded, "cost_cap"),
    (SystemicLLMFailure, "systemic_llm"),
)


@contextlib.contextmanager
def _b4_markers(block: _b4_block.Block | None, out_f: Any) -> Iterator[None]:
    """A B4 block's closing markers: a typed stop closes the open attempt with its cause and writes the block_close,
    flushed and fsynced, before the exception reaches main's exit code. Anything else (a signal, an uncaught error)
    writes nothing: an untyped stop, which exhausts the trial (OB16)."""
    if block is None:
        yield
        return
    try:
        yield
    except tuple(t for t, _ in _TYPED_STOPS) as exc:
        block.finish(out_f, next(cause for t, cause in _TYPED_STOPS if isinstance(exc, t)))
        raise
    block.finish(out_f, _b4_attempts.COMPLETE)


def run_benchmark(
    *,
    out_path: Path,
    workdir: Path,
    arms: tuple[str, ...],
    scenarios: tuple[str, ...],
    trials: int,
    model: str,
    cost_cap: float,
    max_turns: int,
    seed_base: int,
    mock: bool,
    cleanup_after_trial: bool = False,
    max_consecutive_failures: int = 3,
    resume: bool = False,
    subsim_timeout_s: int = 1800,
    b4: B4Launch | None = None,
    b4_block: _b4_block.Block | None = None,
    b4_ledger: Path | None = None,
) -> dict[str, Any]:
    """Drive paired trials across arms × scenarios. Returns a summary dict.

    ``b4`` selects the B4 launch mode (docs/plans/b4_harness_fence_approach.md): every real row runs isolated and
    records its launch spec, and the block starts with the semantic and server preflights. ``b4_block`` is the
    block's plan (Revision 4): the loop runs exactly its attempts, after pushing the block-open record from the
    ``b4_ledger`` checkout, and writes the attempt and block markers around them.

    ``cleanup_after_trial=True`` removes per-trial sandboxes once the
    trial's last record is committed to the JSONL. The default preserves
    sandboxes (matches the ``run_v1_phases.sh`` precedent) so a failed
    run is post-mortem-able; pass True for long batched runs where disk
    space matters (65 runs × ~200 MB ≈ 13 GB).
    """
    workdir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if b4 is not None:
        if mock:
            raise ValueError("the B4 launch mode runs real sims only; it has no mock")
        if b4_block is None or b4_ledger is None:
            raise ValueError("the B4 launch mode runs a planned block, with its ledger checkout")
        b4_block_preflight(b4)
    elif b4_block is not None:
        raise ValueError("a B4 block runs only in the B4 launch mode")
    else:
        _refuse_a_b4_fire_file(out_path)

    arms_set = set(arms)
    valid_arms = _b4_fence.B4_ARMS if b4 is not None else ARMS
    unknown = arms_set - set(valid_arms)
    if unknown:
        raise ValueError(f"Unknown arm(s): {sorted(unknown)}; valid: {valid_arms}")

    has_b_family = any(a == "B" or a.startswith("B-") for a in arms)
    needs_arm_a = "A" in arms_set or has_b_family

    # Pre-flight: assert FAILURE_CLASS rules still match the YAMLs (skipped
    # in smoke-test contexts where the bio stack isn't loadable).
    if not mock:
        for sc in scenarios:
            _assert_failure_class_matches_yaml(sc)

    # I1 (Exec) idempotency: refuse to re-emit a record whose key is
    # already present in the append-only JSONL. The pre-reg locks N=5
    # paired trials; silent duplication of trial_pair_id ∈ {1..5} from
    # a second invocation against the same --out would poison the
    # variance-survival analysis.
    # Resume: prune incomplete/failed groups, skip complete-clean ones. Must run
    # BEFORE _load_existing_record_keys so existing_keys reflects the pruned file.
    skip_groups: set[tuple[int, str | None]] = set()
    if resume:
        skip_groups = _apply_resume_prune(out_path, arms_set)

    existing_keys = _load_existing_record_keys(out_path)

    versions = _capture_versions()
    cumulative_cost = 0.0
    records_written = 0
    # Consecutive zero-input-token records → systemic-failure early-abort.
    consecutive_zero_token = 0
    # Track per-record cost for worst-case projection at pair boundaries.
    # Seed at 0.0 so the FIRST trial pair always passes the projection check
    # (no data yet to predict from); the per-record _check_cost safety net
    # still catches a single-arm cost balloon mid-pair. After pair 1 runs,
    # observed_max_record_cost ratchets up from actual data and the
    # projection becomes meaningful for subsequent pairs.
    observed_max_record_cost = 0.0

    # Preflight: after the FIRST real sub-sim populates its data_home, assert
    # it didn't spawn its own local LLM (the harness-on-leader cascade). Run
    # once, before any further sub-sims kick off. Skipped in mock mode (no
    # decision log written).
    preflight_ran = False

    def _emit(rec: dict[str, Any]) -> None:
        nonlocal cumulative_cost, records_written, observed_max_record_cost
        nonlocal consecutive_zero_token
        _b4_stamp(rec)
        key = _record_key(rec)
        if key in existing_keys:
            raise DuplicateRecord(
                f"Refusing to re-emit existing record key {key} into {out_path}. "
                "Re-runs MUST use a different --out file or clear the existing one."
            )
        existing_keys.add(key)
        out_f.write(json.dumps(rec) + "\n")
        out_f.flush()
        records_written += 1
        cumulative_cost += rec["cost_usd"]
        observed_max_record_cost = max(observed_max_record_cost, rec["cost_usd"])
        _check_cost(cumulative_cost, cost_cap)

        # Early-abort on systemic LLM failure: a record with zero input tokens
        # means the sub-sim made NO successful LLM call (every turn fell back to
        # _llm_unavailable). One is a fluke; N in a row is a systemic outage
        # (credit exhaustion / auth / cloud gate) and the rest of the fire will
        # be garbage. Abort fast with an actionable cause instead of grinding.
        #
        # IMPORTANT (2026-06-10 footgun fix): this signal is CLOUD-SPECIFIC.
        # Local llama-cpp runs do not populate ``total_input_tokens`` in
        # records — the field stays 0 even on fully successful inference (the
        # Qwen14B + Qwen32B + Mistral24B fires all have in_tok=0 across every
        # successful record). Gating on cloud-model-only prevents this
        # safety net from firing as a false positive on every local fire.
        # For local-model fires the equivalent signal would be
        # ``tool_class_diversity == 0`` + short duration, but that needs its
        # own implementation; deferred to a follow-up.
        if _is_cloud_model(model):
            if rec.get("total_input_tokens", 0) <= 0:
                consecutive_zero_token += 1
            else:
                consecutive_zero_token = 0
        else:
            # Local model: skip the cloud-specific check. The harness still
            # respects cost cap + per-trial timeout if configured.
            consecutive_zero_token = 0
        if max_consecutive_failures > 0 and consecutive_zero_token >= max_consecutive_failures:
            cause = _detect_systemic_cause(rec.get("data_home")) or "unknown (no known signature in logs)"
            raise SystemicLLMFailure(
                f"{consecutive_zero_token} consecutive sub-sims made ZERO successful LLM "
                f"calls (total_input_tokens==0) — systemic provider failure, aborting. "
                f"Likely cause: {cause}. Wrote {records_written} records "
                f"(${cumulative_cost:.2f}); the zero-cost tail must be pruned before a "
                f"resume/refill. Raise --max-consecutive-failures to override."
            )

    def _b4_stamp(rec: dict[str, Any]) -> None:
        if b4_block is None:
            return
        if b4_block.current is None:
            raise RuntimeError("a B4 row outside an open attempt")
        b4_block.stamp(rec, b4_block.current)

    def _project_pair_cost(needs_arm_c_prior: bool) -> float:
        """Worst-case cost of the next trial pair before it starts."""
        if b4_block is not None:  # every pinned arm is one row of the attempt, its priors included
            return observed_max_record_cost * len(arms)
        target_arm_count = sum(1 for a in arms if a == "A" or a == "B" or a.startswith("B-") or a == "C")
        target_cost = observed_max_record_cost * target_arm_count
        prior_cost = observed_max_record_cost if needs_arm_c_prior else 0.0
        return target_cost + prior_cost

    def _run_or_record(
        arm: str, scenario: str, trial_id: int, record_seed: int, position: int | None = None, **kwargs: Any
    ) -> SimResult:
        """run_one_sim; a failure is written as a failed row (#1003), then aborts the fire as before. ``position``
        is a B4 row's place in its attempt's drawn order."""
        launched = time.time()
        try:
            return run_one_sim(**kwargs)
        except Exception as exc:
            rec = build_failed_record(
                exc,
                trial_pair_id=trial_id,
                arm=arm,
                scenario=scenario,
                seed=record_seed,
                model=model,
                mock=bool(kwargs["mock"]),  # every call site passes it: a missing one is a KeyError, not "real"
                experiment=_b4_fence.B4_EXPERIMENT_ID if b4_block is not None else EXPERIMENT_ID,
            )
            if position is not None:
                rec["b4"] = {**(rec.get("b4") or {}), "chain_position": position}
            if b4_block is not None:
                rec["ts"] = launched  # prereq 7 §6: a failed B4 row has no child start, so its own launch time
                # Amendment 1 item 16: the cause from a closed set, and the time the session took until it failed.
                rec[_b4_analysis.FAILURE_CAUSE_KEY] = _b4_launch.failure_cause(exc)
                rec[_b4_analysis.DURATION_KEY] = round(time.time() - launched, 1)
            _b4_stamp(rec)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            raise

    if b4_block is not None and b4_ledger is not None:
        _b4_block.push_block_open(
            b4_ledger,
            _b4_attempts.ledger_record(b4_block.fire, b4_block.run_id, b4_block.planned, time.time()),
            ALL_SCENARIOS,
            planned_tip=b4_block.ledger_tip,
        )
    attempt_of = {(k[0], k[1]): k[2] for k in b4_block.planned} if b4_block is not None else {}
    trial_ids = range(1, trials + 1) if b4_block is None else sorted({k[1] for k in b4_block.planned})

    with out_path.open("a") as out_f, _b4_markers(b4_block, out_f):
        for trial_id in trial_ids:
            seed = seed_base + trial_id
            arm_c_prior: SimResult | None = None  # shared across scenarios within a trial
            # B4: only this trial's planned scenarios, in the plan's order (S4).
            trial_scenarios = scenarios if b4_block is None else [k[0] for k in b4_block.planned if k[1] == trial_id]

            for scenario in trial_scenarios:
                # Resume: skip groups already complete+clean in the output. The
                # group is the atomic unit (B-family arms are chained to their
                # in-session arm A), so a whole (trial,scenario) is skipped or
                # re-run together. Pruned/missing groups fall through and run.
                if resume and (trial_id, scenario) in skip_groups:
                    continue

                # C3 fold: pre-pair cost projection — abort BETWEEN pairs
                # rather than mid-pair so the analyzer never sees a half-
                # written trial. The per-record _check_cost is the safety
                # net for single-arm cost balloons.
                needs_c_prior_this_pair = "C" in arms_set and arm_c_prior is None
                projected = cumulative_cost + _project_pair_cost(needs_c_prior_this_pair)
                if projected > cost_cap:
                    raise CostCapExceeded(
                        f"Projected cost ${projected:.2f} (cumulative ${cumulative_cost:.2f} + "
                        f"projected pair ${projected - cumulative_cost:.2f}) would exceed cap "
                        f"${cost_cap:.2f}. Aborting cleanly between trial pairs — "
                        f"trial {trial_id} scenario {scenario!r} NOT started."
                    )
                # B4 attempts leave here: the loop below is June's alone (its B4 plumbing removed, prereq 6a review).
                if b4_block is not None and b4 is not None:
                    key = (scenario, trial_id, attempt_of[(scenario, trial_id)])
                    # Every arm's goal before the marker: an unbuilt arm is refused without spending the attempt.
                    goals = {arm: _b4_goal(arm, scenario) for arm in b4_block.arm_order(key)}
                    b4_block.open(out_f, key)
                    _run_b4_attempt(
                        b4_block,
                        key,
                        goals=goals,
                        workdir=workdir,
                        run_or_record=_run_or_record,
                        emit=_emit,
                        model=model,
                        max_turns=max_turns,
                        versions=versions,
                        timeout_s=subsim_timeout_s,
                        b4=b4,
                    )
                    b4_block.close(out_f, _b4_attempts.COMPLETE)
                    continue

                arm_a_result: SimResult | None = None

                # Arm A target (also = prior for B-family).
                if needs_arm_a:
                    a_home = workdir / f"trial{trial_id:03d}_{scenario}_A"
                    # Fresh, like the B/C homes (#1003): MAXIM_DATA_HOME persists the substrate (#446), so a
                    # resumed fire's Arm A would otherwise start from the earlier attempt's learned state.
                    if a_home.exists():
                        shutil.rmtree(a_home)
                    a_home.mkdir(parents=True)
                    arm_a_result = _run_or_record(
                        "A",
                        scenario,
                        trial_id,
                        seed,
                        data_home=a_home,
                        goal=SCENARIO_GOAL[scenario],
                        model=model,
                        max_turns=max_turns,
                        resume_session=None,
                        mock=mock,
                        mock_failure_count=4,
                        timeout_s=subsim_timeout_s,
                    )
                    if not mock and not preflight_ran:
                        assert_subsim_routed_not_local(arm_a_result.data_home)
                        preflight_ran = True
                    if "A" in arms_set:
                        _emit(
                            build_record(
                                arm_a_result,
                                trial_pair_id=trial_id,
                                arm="A",
                                scenario=scenario,
                                prior_session=None,
                                seed=seed,
                                model=model,
                                versions=versions,
                            )
                        )

                # B-family: copy Arm A's data_home, resume, apply env var.
                for arm in [a for a in arms if a == "B" or a.startswith("B-")]:
                    if arm_a_result is None:  # pragma: no cover — guarded above
                        raise RuntimeError(f"{arm} requires Arm A as prior")
                    resume_home = workdir / f"trial{trial_id:03d}_{scenario}_{arm}"
                    copy_home_for_resume(arm_a_result.data_home, resume_home, digest=False)
                    sim = _run_or_record(
                        arm,
                        scenario,
                        trial_id,
                        seed,
                        data_home=resume_home,
                        goal=SCENARIO_GOAL[scenario],
                        model=model,
                        max_turns=max_turns,
                        resume_session=arm_a_result.session_id,
                        extra_env=ARM_ENV[arm],
                        mock=mock,
                        mock_failure_count=(1 if arm == "B" else 2),
                        timeout_s=subsim_timeout_s,
                    )
                    _emit(
                        build_record(
                            sim,
                            trial_pair_id=trial_id,
                            arm=arm,
                            scenario=scenario,
                            prior_session=arm_a_result.session_id,
                            seed=seed,
                            model=model,
                            versions=versions,
                        )
                    )

                # Arm C: build peaceful prior (shared across scenarios), then resume.
                if "C" in arms_set:
                    if arm_c_prior is None:
                        prior_home = workdir / f"trial{trial_id:03d}_C_prior"
                        if prior_home.exists():  # fresh, as Arm A (#1003)
                            shutil.rmtree(prior_home)
                        prior_home.mkdir(parents=True)
                        arm_c_prior = _run_or_record(
                            "C",  # the peaceful prior: its failure blocks Arm C
                            scenario,
                            trial_id,
                            seed,
                            data_home=prior_home,
                            goal=PEACEFUL_GOAL,
                            model=model,
                            max_turns=max_turns,
                            resume_session=None,
                            mock=mock,
                            mock_failure_count=0,
                            timeout_s=subsim_timeout_s,
                        )
                        if not mock and not preflight_ran:
                            assert_subsim_routed_not_local(arm_c_prior.data_home)
                            preflight_ran = True
                        prior_cost = float(arm_c_prior.report.get("cost_usd", 0.0))
                        cumulative_cost += prior_cost
                        observed_max_record_cost = max(observed_max_record_cost, prior_cost)
                        _check_cost(cumulative_cost, cost_cap)
                    c_home = workdir / f"trial{trial_id:03d}_{scenario}_C"
                    copy_home_for_resume(arm_c_prior.data_home, c_home, digest=False)
                    sim = _run_or_record(
                        "C",
                        scenario,
                        trial_id,
                        seed,
                        data_home=c_home,
                        goal=SCENARIO_GOAL[scenario],
                        model=model,
                        max_turns=max_turns,
                        resume_session=arm_c_prior.session_id,
                        mock=mock,
                        mock_failure_count=3,
                        timeout_s=subsim_timeout_s,
                    )
                    _emit(
                        build_record(
                            sim,
                            trial_pair_id=trial_id,
                            arm="C",
                            scenario=scenario,
                            prior_session=arm_c_prior.session_id,
                            seed=seed,
                            model=model,
                            versions=versions,
                        )
                    )

            # End-of-trial sandbox cleanup (optional — opt-in to preserve
            # debuggability by default).
            if cleanup_after_trial:
                for path in workdir.glob(f"trial{trial_id:03d}_*"):
                    if path.is_dir():
                        shutil.rmtree(path, ignore_errors=True)

    return {
        "records_written": records_written,
        "cumulative_cost_usd": cumulative_cost,
        "out_path": str(out_path),
        "workdir": str(workdir),
    }


# The fire-free arc each B4 prior runs, by arm (prereq 2). Empty until prereq 2 lands; ``_b4_block.check_arms``
# refuses pins naming these arms before any attempt opens, so the lookup below never fails on a real block.
B4_PRIOR_GOAL: dict[str, str] = {}
# The arms whose launch differs from a plain ``maxim --sim`` (prereq 1's ``--aut-stack``, baseline floors B2/B3):
# not built, and refused at start the same way.
_B4_UNBUILT_LAUNCH = ("maxim_all_off", *_b4_fence.BARE_ARMS)


def _b4_goal(arm: str, scenario: str) -> str:
    if arm in _B4_UNBUILT_LAUNCH:
        raise RuntimeError(f"arm {arm!r}'s launch is not built (prereq 1 / baseline floors B2-B3)")
    if arm in _b4_fence.FIRE_FREE_PRIORS:
        if arm not in B4_PRIOR_GOAL:
            raise RuntimeError(f"arm {arm!r} has no fire-free arc yet (prereq 2)")
        return B4_PRIOR_GOAL[arm]
    return SCENARIO_GOAL[scenario]


def _set_b4_row_ts(rec: dict[str, Any]) -> None:
    """A B4 row's top-level ``ts`` is its child's start, ``sims[0].ts`` (prereq 7 §6), never the write time, so the
    prereg-precedes-data check and the BF2 data time read when the row RAN. June's ``build_record`` output is
    untouched. A row whose child stamped no start gets none (its attempt then fails the chain-order check)."""
    sims = rec.get("sims")
    start = sims[0].get("ts") if isinstance(sims, list) and len(sims) == 1 and isinstance(sims[0], dict) else None
    if isinstance(start, (int, float)) and not isinstance(start, bool):
        rec["ts"] = start


def _run_b4_attempt(
    block: _b4_block.Block,
    key: tuple[str, int, int],
    *,
    goals: dict[str, str],
    workdir: Path,
    run_or_record: Callable[..., SimResult],
    emit: Callable[[dict[str, Any]], None],
    model: str,
    max_turns: int,
    versions: dict[str, str],
    timeout_s: int,
    b4: B4Launch,
) -> None:
    """One B4 attempt: every pinned arm once, in the order drawn from the trial's seed, each prior directly before
    the arm resumed from it (docs/plans/b4_prereq6_harness_approach.md). Each scenario has its own priors, so B's and
    C's save-to-resume gaps match (prereg §Arms; confounding SF-7). A row's ``chain_position`` is its place in the
    order; ``_b4_attempts.attempt_verdict`` checks it against the marker and the children's start times."""
    scenario, trial_id, _ = key
    seed = block.seed(key)
    done: dict[str, SimResult] = {}
    for position, arm in enumerate(block.arm_order(key)):
        home = workdir / f"trial{trial_id:03d}_{scenario}_{arm}"
        prior_arm = _b4_fence.PRIOR_ARM.get(arm)
        copy_digest: str | None = None
        resume: str | None = None
        if prior_arm is None:
            if home.exists():  # fresh, like the June homes (#1003)
                shutil.rmtree(home)
            home.mkdir(parents=True)
        else:
            prior = done[prior_arm]  # the chain table puts the prior directly before
            copy_digest = copy_home_for_resume(prior.data_home, home, digest=True)
            resume = prior.session_id
        sim = run_or_record(
            arm,
            scenario,
            trial_id,
            seed,
            position,
            data_home=home,
            goal=goals[arm],
            model=model,
            max_turns=max_turns,
            resume_session=resume,
            extra_env=ARM_ENV.get(arm, {}),
            mock=False,
            mock_failure_count=0,
            timeout_s=timeout_s,
            b4=b4,
            row_dir=_launch_dir(home),
            seed=seed,
        )
        if copy_digest is not None and sim.b4:
            sim.b4["copy_stores_digest"] = copy_digest
        rec = build_record(
            sim,
            trial_pair_id=trial_id,
            arm=arm,
            scenario=scenario,
            prior_session=resume,
            seed=seed,
            model=model,
            versions=versions,
            experiment=_b4_fence.B4_EXPERIMENT_ID,
        )
        rec["b4"] = {**(rec.get("b4") or {}), "chain_position": position}
        rec.update(b4_session_fields(sim))
        _set_b4_row_ts(rec)
        emit(rec)
        done[arm] = sim


# ─── CLI ─────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exp 37 cross-session graduation harness")
    parser.add_argument(
        "--scenario",
        choices=[*ALL_SCENARIOS, *SCENARIO_SELECTIONS],
        default="both",
        help="Single scenario name, or an alias: 'both' = Exp 37 pair "
        "(fire_pit, sharp_rock); 'counter_prior' = Exp 38 pair "
        "(fire_pit, deceptive_fire); 'all' = every scenario.",
    )
    parser.add_argument(
        "--arms", default=",".join(ARMS), help=f"Comma-separated arms ({'|'.join(ARMS)}); default: all six"
    )
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--model", default="claude-sonnet")
    parser.add_argument("--out", type=Path, required=True, help="Append-only JSONL output path for per-trial records")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="write a GATED record (docs/experiments/data/) from a dirty src/scripts tree; stamps allow_dirty: true "
        "into every record (default: refuse, exit 3 — docs/lessons/experiment-prereg-precedes-data.md)",
    )
    parser.add_argument(
        "--cost-cap", type=float, default=20.0, help="Hard ceiling on cumulative cost (USD); default $20"
    )
    parser.add_argument("--sim-max-turns", type=int, default=12)
    parser.add_argument(
        "--seed-base",
        type=int,
        default=None,
        help="June mode: default 42. The B4 launch mode takes the seed from the pins and refuses any other value.",
    )
    parser.add_argument(
        "--workdir", type=Path, default=None, help="Parent dir for per-trial sandboxes (default: tempfile.mkdtemp)"
    )
    parser.add_argument(
        "--cleanup-after-trial",
        action="store_true",
        help="Delete per-trial sandboxes after each trial's records commit. "
        "Saves disk (65 runs × ~200 MB ≈ 13 GB at default) but kills post-mortem.",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Synthetic backend — for smoke tests only. NEVER use for graduation runs.",
    )
    parser.add_argument(
        "--pace-s",
        type=float,
        default=0.0,
        help="Seconds to sleep between sub-sims so the cloud provider's per-minute "
        "rate bucket recovers. Mitigates the sustained-429 collapse on long cloud "
        "fires (e.g. 20-30 for Anthropic tier-1 Sonnet). Default 0 (no pacing).",
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=3,
        help="Abort the fire after this many consecutive sub-sims with ZERO "
        "successful LLM calls (systemic provider outage: credit exhaustion, "
        "auth, cloud gate) instead of grinding out zero-cost records. "
        "0 disables the guard. Default 3.",
    )
    parser.add_argument(
        "--subsim-timeout-s",
        type=int,
        default=1800,
        help="Wall-clock timeout (seconds) for each `maxim --sim` sub-sim "
        "subprocess. Default 1800 (30 min) suits fast models. Reasoning "
        "models (DeepSeek-R1 distills etc.) emit <think> chains that take "
        "~150s/action, so a 12-turn cradle sub-sim can run 60-90 min — bump "
        "this (e.g. 10800 = 3h) AND set MAXIM_SIM_AUT_TURN_TIMEOUT_S (e.g. "
        "300) so the in-sim per-turn timeout doesn't cut the AUT off "
        "mid-thought. Both are required for a reasoning-model fire.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted fire against the same --out: keep complete "
        "+ clean (trial,scenario) groups, prune incomplete/failed ones (backed "
        "up to <out>.resume-bak), and (re)run only what's missing. Lets a run "
        "that died (credit exhaustion, kill) pick up where it left off instead "
        "of a full rerun.",
    )
    parser.add_argument(
        "--b4-pins",
        type=Path,
        default=None,
        help="B4 launch mode: the pins dir (b4_pins.json + config/config.json + config/profiles.yml). Each row "
        "runs isolated and records its launch spec (docs/plans/b4_harness_fence_approach.md).",
    )
    parser.add_argument(
        "--b4-pins-sha256",
        default=None,
        help="The b4_pins.json sha256 the prereg states; the harness refuses any other pins.",
    )
    parser.add_argument(
        "--b4-trials",
        default=None,
        help="B4 mode: comma-separated trial ids this block runs, narrowing 1..--trials. Each still goes through the "
        "attempt rule (a DECIDED or EXHAUSTED trial is refused), and the order stays ascending.",
    )
    parser.add_argument(
        "--b4-ledger",
        type=Path,
        default=None,
        help=f"B4 mode: a separate checkout on {_b4_attempts.LEDGER_BRANCH}, from which the block pushes its "
        "GPG-signed block-open record before any attempt opens.",
    )
    parser.add_argument(
        "--supervisor-kill-s",
        type=int,
        default=60,
        help="B4 mode: MAXIM_SUPERVISOR_KILL_S for each row (> 3); the timeout grace is this plus 10 s.",
    )
    args = parser.parse_args(argv)

    # Provenance guard — refuse to run if the sub-sims would import a `maxim`
    # from outside this repo (scripts/_provenance.py; Exp 42b post-mortem).
    repo_root = Path(__file__).resolve().parent.parent
    try:
        _provenance.assert_repo_interpreter(repo_root, _resolve_maxim_binary(), exempt=False)
    except _provenance.ProvenanceError as exc:
        print(f"PREFLIGHT FAIL: {exc}", file=sys.stderr)
        return 3
    _provenance.harness_run_id()  # minted at start, mock runs included
    try:
        # Refuses a dirty tree for a gated --out unless --allow-dirty, which it then stamps into every record
        # (#1003: before, the preflight's result was discarded and no record said which code ran).
        _PROVENANCE.update(
            _provenance.executed_code_provenance(
                repo_root, _resolve_maxim_binary(), out_path=args.out, allow_dirty=args.allow_dirty
            )
        )
    except _provenance.DirtyTreeError as exc:
        print(f"PREFLIGHT FAIL: {exc}", file=sys.stderr)
        return 3

    global _PACE_S
    _PACE_S = max(0.0, float(args.pace_s))

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    scenarios = SCENARIO_SELECTIONS.get(args.scenario, (args.scenario,))
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="exp37_"))

    b4: B4Launch | None = None
    block: _b4_block.Block | None = None
    if args.b4_pins is not None:
        try:
            b4 = _b4_launch_from_args(args, workdir)
            block = _b4_block_from_args(args, b4.pins, arms, scenarios, repo_root)
        except _b4_launch.LaunchRefused as exc:
            print(f"PREFLIGHT FAIL: {exc}", file=sys.stderr)
            return 3

    try:
        summary = run_benchmark(
            out_path=args.out,
            workdir=workdir,
            arms=arms,
            scenarios=scenarios,
            trials=args.trials,
            model=args.model,
            cost_cap=args.cost_cap,
            max_turns=args.sim_max_turns,
            seed_base=block.seed_base if block is not None else (42 if args.seed_base is None else args.seed_base),
            mock=args.mock_llm,
            cleanup_after_trial=args.cleanup_after_trial,
            max_consecutive_failures=args.max_consecutive_failures,
            resume=args.resume,
            subsim_timeout_s=args.subsim_timeout_s,
            b4=b4,
            b4_block=block,
            b4_ledger=args.b4_ledger,
        )
    except _b4_launch.LaunchRefused as exc:
        # The block-open push failed: refused before any attempt opened.
        print(f"PREFLIGHT FAIL: {exc}", file=sys.stderr)
        return 3
    except DuplicateRecord as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 7
    except _b4_launch.BlockHalt as exc:
        print(
            f"BLOCK HALT: {exc}\nThe harness reaped nothing; the operator decides the next step.",
            file=sys.stderr,
        )
        return 6
    except PreflightError as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 4
    except CostCapExceeded as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 3
    except SystemicLLMFailure as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 5
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"Wrote {summary['records_written']} records to {summary['out_path']} "
        f"(workdir={summary['workdir']}, cost=${summary['cumulative_cost_usd']:.2f})"
    )
    return 0


def _b4_launch_from_args(args: argparse.Namespace, workdir: Path) -> B4Launch:
    """The B4 mode's inputs, refused unless the pins hash to the sha256 the operator copied from the prereg."""
    pins, problems = _b4_fence.load_pins(args.b4_pins / "b4_pins.json", expected_sha256=args.b4_pins_sha256)
    if pins is None:
        raise _b4_launch.LaunchRefused("; ".join(problems))
    if args.resume:
        # _complete_clean_groups keys cleanliness on cloud input tokens, which local B4 rows never have, so a
        # resume would prune every finished B4 group. The next block appends to the same fire file instead, and
        # the attempt rule (Revision 4) decides what it may run.
        raise _b4_launch.LaunchRefused("--resume is not supported in the B4 launch mode")
    data = pins.data
    for key in ("language_model", "server_port", "supervisor_kill_s"):
        if key not in data:
            raise _b4_launch.LaunchRefused(f"pins lack {key!r}")
    if int(data["supervisor_kill_s"]) != args.supervisor_kill_s:
        raise _b4_launch.LaunchRefused("--supervisor-kill-s differs from the pinned value")
    if args.model != data["language_model"]:
        # Rows stamp --model, and the cost/zero-token guards key on it, so it must name what the child runs.
        raise _b4_launch.LaunchRefused(
            f"--model {args.model!r} != the pinned language_model {data['language_model']!r}"
        )
    return B4Launch(
        pins=pins,
        pinned_config_dir=args.b4_pins / "config",
        workdir=workdir,
        language_model=str(data["language_model"]),
        server_port=int(data["server_port"]),
        supervisor_kill_s=args.supervisor_kill_s,
    )


def _b4_block_from_args(
    args: argparse.Namespace, pins: _b4_fence.Pins, arms: tuple[str, ...], scenarios: tuple[str, ...], repo_root: Path
) -> _b4_block.Block:
    """The block's start checks before the push (docs/plans/b4_harness_fence_approach.md, Revision 4): the pinned
    code and arms, the fire's file named by its fire id, the emission check, then the plan."""
    if args.allow_dirty:
        raise _b4_launch.LaunchRefused("--allow-dirty is refused in the B4 launch mode (OB14)")
    _b4_block.check_code(repo_root, pins)
    _b4_block.check_arms(arms, pins)
    _b4_block.check_phase(
        repo_root,
        pins,
        trials=args.trials,
        subsim_timeout_s=args.subsim_timeout_s,
        supervisor_kill_s=args.supervisor_kill_s,
    )
    if args.seed_base is not None and args.seed_base != pins.data["seed_base"]:
        raise _b4_launch.LaunchRefused(f"--seed-base {args.seed_base} is not the pinned seed_base (OB19)")
    if args.out.name != f"{pins.fire_id}.jsonl":
        raise _b4_launch.LaunchRefused(f"--out must be the fire's one file, {pins.fire_id}.jsonl (OB15)")
    if args.b4_ledger is None or not args.b4_ledger.is_dir():
        raise _b4_launch.LaunchRefused(f"--b4-ledger must name a checkout on {_b4_attempts.LEDGER_BRANCH}")
    if _b4_block.origin_repo(args.b4_ledger) != _b4_block.origin_repo(repo_root):
        # The plan reads the ledger from this repo's origin; the push writes to the ledger checkout's. They must be
        # one repository, or the record that consumes an attempt lands where no reader looks.
        raise _b4_launch.LaunchRefused("--b4-ledger's origin is not this repository's origin")
    # Both projections: the fence reads ``ts`` (top level) and ``global_seed`` (provenance) from ``sims[0]``.
    problems = _b4_block.emission_problems(
        (*_provenance._EVIDENCE_TOP, *_provenance._EVIDENCE_PROVENANCE), smoke_lane=False
    )
    if problems:
        raise _b4_launch.LaunchRefused("emission check (S5): " + "; ".join(problems))
    try:
        b4_trials = [int(t) for t in args.b4_trials.split(",")] if args.b4_trials is not None else None
    except ValueError as exc:
        raise _b4_launch.LaunchRefused(f"--b4-trials {args.b4_trials!r} is not a list of ids") from exc
    requested = _b4_block.requested_pairs(scenarios, args.trials, b4_trials)
    try:
        ledger, tip = _b4_attempts.read_ledger(repo_root, pins.fire_id, root=pins.ledger_root)
        judge = _b4_attempts.git_evidence_judge(repo_root)
    except (_b4_attempts.LedgerUnavailable, _b4_attempts.EvidenceGateUnavailable) as exc:
        raise _b4_launch.LaunchRefused(str(exc)) from exc
    plan = _b4_block.plan_block(repo_root, args.out, pins, requested, ledger=ledger, evidence_judge=judge)
    _b4_block.check_seeds(pins, plan.attempts)
    _b4_block.check_scenarios(pins, plan.attempts)
    print(f"B4 block plan (ledger {tip[:12]}):", file=sys.stderr)
    for pair, state in sorted(plan.states.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"  {pair[0]} / trial {pair[1]}: {state.state} -> attempt {state.next_attempt}", file=sys.stderr)
    return _b4_block.Block(
        fire=_b4_attempts.FireIdentity.of(pins),
        run_id=_provenance.harness_run_id(),
        planned=plan.attempts,
        arms=pins.arms,
        ledger_tip=tip,
        seed_base=int(pins.data["seed_base"]),
    )


if __name__ == "__main__":
    sys.exit(main())
