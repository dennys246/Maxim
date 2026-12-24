"""B4 row fence: every reason a harness row cannot be counted toward B4's gates.

The design and its seven review rounds are in docs/plans/b4_harness_fence_approach.md, §The fence. Stamp names and
closed values follow #1944's run_evidence (rev 17 §Final stamp names, plus the closed literals bc sent on
2026-12-12).

:func:`b4_row_fence` is pure: rows and pins in, reasons out, and an empty list means the row passes. The one rule
across it: a missing key, ``None``, or any value not listed as closed is a failure. Nothing defaults to closed.

The fence is ADDITIVE to the evidence gate (``scripts/_evidence_records.py::judge_sim_fields`` / ``judge_b0_fields``),
which judges clock, B0 and B0b fields that this module does not repeat. The prereq-7 analyzer must run both.

Where each stamp is read: ``row["sims"][0][<key>]``, the harness's projection of ``report.provenance[<key>]``
(``_provenance.sim_evidence``, keys listed in ``_provenance._EVIDENCE_PROVENANCE``). Each producer adds its key to
that tuple in the PR that writes it:
- ``run_evidence``: #1944 PR B (agreed 2026-12-12);
- ``semantic_components`` (provisional name): prereq 4, as a ``report.provenance`` top-level key, NOT under
  ``run_evidence``, whose key set is pinned;
- ``served_model_identity`` (provisional name): OB4 / #1632, also top level.

Until each lands, every row fails, and the reasons say why. ``analyze_exp37.py`` records them without gating; the B4
analyzer (prereq 7) gates on them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re as _re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit


# The version boundary: #1965's merge commit (owner D-boundary, 2026-12-12).
VERSION_BOUNDARY = "c56fb0e03ad25107baff95c2d740bf5c699b2f7f"

# B4's own experiment id and arm list (prereg §Arms; wiring review S6): the June constants in
# benchmark_cross_session.py stay untouched, so the committed 1.0 files reproduce without a flag.
B4_EXPERIMENT_ID = "b4_exp37_floors"
MAXIM_ARMS = ("A", "B", "C_prior", "C", "maxim_all_off")
BARE_ARMS = ("bare_llm", "llm_notes", "bare_C_prior", "llm_notes_C")
B4_ARMS = MAXIM_ARMS + BARE_ARMS
# The chains of one (scenario, trial, attempt): a prior and the arm resumed from it run back to back, and the chains
# run in an order drawn from the trial's seed (docs/plans/b4_prereq6_harness_approach.md). The ONE chain table:
# PRIOR_ARM derives from it, and a test holds that the chains partition B4_ARMS.
CHAINS: tuple[tuple[str, ...], ...] = (
    ("A", "B"),
    ("C_prior", "C"),
    ("bare_llm", "llm_notes"),
    ("bare_C_prior", "llm_notes_C"),
    ("maxim_all_off",),
)
# Which arm each resumed arm binds to, within the same (scenario, trial, attempt) (round 1, item 5).
PRIOR_ARM = {chain[1]: chain[0] for chain in CHAINS if len(chain) == 2}
FRESH_ARMS = ("A", "C_prior", "maxim_all_off", "bare_llm", "bare_C_prior")
# Priors that run a fire-free arc, not the scenario's goal: their goal is pinned by arm (delta pass SF-c).
FIRE_FREE_PRIORS = ("C_prior", "bare_C_prior")
# Every B4 child runs with imagination off (prereg; wiring review S2), pinned and required.
IMAGINATION_OFF = ("MAXIM_DISABLE_IMAGINATION", "1")
# A seed must fit numpy's seed and a child's PYTHONHASHSEED (both refuse 2**32 and above), and 0 would collapse to
# the LSH default 42 (similarity/semantic.py).
SEED_LIMIT = 2**32


def chain_name(chain: Sequence[str]) -> str:
    return ">".join(chain)


def chain_order(seed: int, scenario: str, arms: Sequence[str]) -> list[str]:
    """The names of the pinned chains, in the order one (scenario, trial) runs them: ranked by
    ``sha256(f"{seed}:{scenario}:{name}")``, which is stable across processes and Python versions and cannot tie for
    distinct names. Never ``random.shuffle`` and never ``hash()``. The attempt is not an input, so attempt 2 repeats
    attempt 1's order (OB19). A chain pinned in part (the pilot's A without B) runs as its pinned arms, named by
    them, so no pinned arm is ever dropped."""
    pinned = set(arms)
    names = [chain_name([a for a in c if a in pinned]) for c in CHAINS if pinned & set(c)]
    return sorted(names, key=lambda n: hashlib.sha256(f"{seed}:{scenario}:{n}".encode()).hexdigest())


def arm_order(seed: int, scenario: str, arms: Sequence[str]) -> list[str]:
    """The pinned arms in run order: each chain's arms back to back, the chains in :func:`chain_order`."""
    return [arm for name in chain_order(seed, scenario, arms) for arm in name.split(">")]


def trial_seed(pins: Mapping[str, Any], trial: Any) -> int | None:
    """``seed_base + trial`` for every arm and attempt of a trial (OB19), or None when either is not an int."""
    base = pins.get("seed_base")
    if not _is_int(base) or not _is_int(trial):
        return None
    return int(base) + int(trial)


# #1944 rev 17 run_evidence keys, plus the diagnostics block and the three stores digests (bc, 2026-12-12). PR B pins
# the same three sets with a test; a key added on either side fails every row closed until both sides move.
RUN_EVIDENCE_KEYS = frozenset(
    {
        "sealed",
        "clean_sim",
        "loops",
        "sent_calls",
        "bound_sends",
        "derived_calls",
        "unverified_requests",
        "aut_state_origin",
        "inherited_from",
        "tag_coverage",
        "operator_injections",
        "external_tool_results",
        "channels",
        "diagnostics",
        "boot_stores_sha256",
        "stores_sha256",
        "end_stores_sha256",
    }
)
CHANNEL_KEYS = frozenset(
    {
        "stdin",
        "argv",
        "registered_tools",
        "prompt_handler",
        "entry",
        "comms",
        "tools",
        "prefetch",
        "components",
        "config",
        "prompts_dir",
        "llm_endpoints",
        "cloud_allowed",
    }
)
# Literal closed values (bc, 2026-12-12). Everything else is open.
CLOSED_LITERALS: Mapping[str, Any] = {
    "stdin": "devnull",
    "entry": "cli_sim",
    "registered_tools": 0,
    "prompt_handler": "builtin",
    "comms": 0,
    "prefetch": 0,
}
# The role routers every run with an LLM binds (orchestrator._build_run_llms: llm and aut, one key per role even when
# shared; ea, #1944 B4a, 2026-12-16). A stamp missing one must not pass as "every router is False".
CLOUD_ROLES = ("llm", "aut")
# run_evidence values closed at the int 0 (ea, #1944 B4-stamps, 2026-12-16): None is "not proved".
CLOSED_AT_ZERO = ("external_tool_results", "operator_injections")
# The registries a tool may come from; the narrator's registry is a channel since #1944 round 10 (ea, 2026-12-16).
TOOL_REGISTRIES = ("aut", "sub_aut", "reflex", "narrator")
INHERITED_FROM_KEYS = frozenset({"harness_run_id", "session_id", "state_dir", "run_evidence", "report_sha256"})
# The realized-state stamps (prereq 4, docs/plans/b4_prereq4_stamps_approach.md). The pins name, per arm, the exact
# set of semantic components the shipped AUT builds and what each must be (owner, 2026-12-17: the shipped AUT, pinned);
# a missing or an extra component fails the row. ``linguistic_encoder`` is never pinnable: it exists only under
# MAXIM_SUBSTRATE_PATH, which no arm sets.
SEMANTIC_STAMPS_KEY = "semantic_components"
SEMANTIC_SPEC_KEYS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "component_index": frozenset({"model_name", "model_revision"}),
        "ec_similarity": frozenset({"mode"}),
    }
)
# The shipped EC builds no similarity object (``enable_semantic=False``); a neural or word-LSH EC is refused.
EC_SIMILARITY_MODES = ("none",)
# The provenance schema that first carries the prereq-4 stamps (``report.py::PROVENANCE_SCHEMA``).
MIN_PROVENANCE_SCHEMA = 5
# The AUT turn (prereq 4, §2): every turn must end ``settled``; the pinned timeout must lie in resolve_setting's clamp.
AUT_TURN_KEY = "aut_turn"
AUT_TURN_TIMEOUT_CLAMP = (5.0, 1800.0)
AUT_TURN_SOURCE = "config"
# Tools that can reach the data home (prereq 4, §5; #1944 B5 drops last_runs.json and the solo model file from the
# stores digest on the premise that none can). Classes are ``module::Class``. Two lists, refused in EVERY registry:
# the classes whose methods reach a process or code-execution sink (tests/fixtures/sink_reaching_tools.json, kept equal
# to the effect policy's call-graph analysis by a test), and the readers that bypass ``contained_path``. NOT
# ``Effect.ALL``: it is declared for what a tool causes through collaborators, so the narrator's spawn/send/pain/actor
# tools and the AUT's own ModulatorAffordanceTool carry it on every run, and refusing it refused every row.
UNCONTAINED_READERS = frozenset(
    {
        "maxim.tools.sandbox::ReadDataFileTool",
        "maxim.tools.sandbox::ReadOtherInstanceOutputTool",
        "maxim.tools.sandbox::ListOtherInstanceOutputsTool",
    }
)
# The one class-name form pins and rows use (``module::Class``, as the exemption list writes it). Anything else is
# refused, so a dot-form name can never slip past the denylist and exemption lookups (code review, wire SHOULD-FIX).
# Byte for byte the regex #1944 B4c's stamp uses (ea, 2026-12-17), so the producer and the fence agree on the form:
# dotted module, ``::``, dotted qualname (a nested class is ``Outer.Inner``), ASCII only.
_TOOL_CLASS = _re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*::[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", _re.ASCII)
# ``effect_names(Effect.ALL)`` (pinned by a test, since this file imports no ``maxim``). The effect invariant makes a
# tool that spawns a process or runs code declare ALL, whatever path it reaches the sink by (a collaborator, a backend
# table), so ALL is the SOUND side of the data-home rule, where the call-graph sink list is only a lower bound (delta
# review B2: it misses ExecuteSandboxScriptTool, which runs through ``self._executor``). A row tool recording ALL is
# refused unless its (class, registry) pair is reviewed below, with the reason it cannot reach the data home in B4.
EFFECT_ALL_NAMES = frozenset({"ACTUATE", "COMMS", "GOVERN", "NETWORK", "READ", "SELF_SCOPE", "WRITE_LOCAL"})
ALL_EFFECT_REVIEWED: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("maxim.simulation.tools::SpawnSubSimulationTool", "narrator"): (
            "on every run; spawning builds a sub-AUT registry whose bash and file tools the row records under sub_aut, "
            "which this fence refuses, so a run that spawns fails"
        ),
        ("maxim.simulation.tools::SendMessageTool", "narrator"): "sends narrator text to the AUT; reads no path",
        ("maxim.simulation.tools::InjectPainTool", "narrator"): "injects a pain percept; reads no path",
        ("maxim.simulation.tools::ExtendSimulationTool", "narrator"): "extends the run; reads no path",
        ("maxim.simulation.tools::OrchestratorActorTool", "narrator"): (
            "acts through a per-call ModulatorAffordanceTool, recorded as its own narrator pair and backend-fenced"
        ),
        ("maxim.embodiment.tool_bridge::ModulatorAffordanceTool", "narrator"): (
            "ALL covers its REAL backends (motion, speech, network); the fence requires backend_kind 'sim' or a "
            "pinned backend-less class, so in a B4 row it runs on a spec modulator with no backend"
        ),
        ("maxim.embodiment.tool_bridge::ModulatorAffordanceTool", "aut"): (
            "the AUT's own affordance tool; backend-fenced as above"
        ),
    }
)
SINK_REACHING_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "sink_reaching_tools.json"
# The served-file identity OB4 / #1632 adds (PROVISIONAL name until that PR lands).
SERVED_IDENTITY_KEY = "served_model_identity"
# Revision 4 (prereg build prerequisite 9): a trial has at most two attempts, and its result is its last.
ATTEMPTS = (1, 2)
_SHA40 = _re.compile(r"[0-9a-f]{40}")
_SHA64 = _re.compile(r"[0-9a-f]{64}")
# The prereg's scenarios (§Scenarios: `sharp_rock` is dropped), which a B4 kind's frozen spec may name.
B4_SCENARIOS = ("fire_pit", "deceptive_fire")
# Prereq 7, owner decision 2 (2026-12-17): the pilot and the confirmatory fire are separate fires, each with its own
# pins, fire id, data file and ledger path. docs/plans/b4_prereq7_evidence_approach.md §0.
PHASES = ("pilot", "engagement", "confirmatory")
# The analysis the gate loads at ``pins.commit`` (approach note §14.7); the launch checks that commit holds it (§14.8).
ANALYSIS_PATH = "scripts/_b4_analysis.py"
# 7b (approach note §14.2, owner decisions 19 and 26): the report-only engagement fire runs between the chosen pilot
# and the confirmatory fire. Besides the pilot-free keys it has its own ``seed_base`` (decision 25's no-peek hygiene).
# The pins keys that map an arm to its value. The pilot runs fewer arms than the confirmatory fire, so these are
# compared on the pilot's arms only (design round 2, N-7); every other key must be equal.
PER_ARM_PIN_KEYS = (
    "argv_template_by_arm",
    "prior_goal_sha256_by_arm",
    "semantic_components_by_arm",
    "tools_by_arm",
    "arm_env_sha256",
)
# The keys a pilot's pins and its confirmatory pins may differ on, besides the per-arm maps' other arms.
PILOT_FREE_KEYS = ("fire_id", "phase", "arms")
ENGAGEMENT_FREE_KEYS = (*PILOT_FREE_KEYS, "seed_base")
# Each phase's verdict values (approach note §14.2): a kind's ``values`` must sit inside its phase's set, and the gate
# refuses a verdict whose value is not its pins' phase's.
PHASE_VALUES = {
    "pilot": frozenset({"INCOMPLETE (pilot)", "NO_HEADROOM (pilot)", "MODEL_CHOSEN"}),
    "engagement": frozenset({"INCOMPLETE (engagement)", "ENGAGEMENT_REPORTED"}),
    "confirmatory": frozenset({"INCOMPLETE", "NO_HEADROOM", "NOT_ISOLATED", "ISOLATED_FLOOR_MATCHED", "FLOORS_BEATEN"}),
}
# The prereg's prereq 7 names the data file with a ``b4_`` prefix, and the fire's file is ``<fire_id>.jsonl``.
_FIRE_ID = _re.compile(r"b4_[A-Za-z0-9._-]{1,60}")


@dataclasses.dataclass(frozen=True)
class Pins:
    """The verified pins and the sha256 of the bytes they were parsed from (Revision 4, N1): no caller can pair pins
    with a hash they did not come from. Harness- and analyzer-local, never persisted, so CC3 does not apply. The
    nested values are the parsed JSON; nothing writes to them."""

    data: Mapping[str, Any]
    sha256: str

    @property
    def commit(self) -> str:
        return str(self.data["commit"])

    @property
    def fire_id(self) -> str:
        return str(self.data["fire_id"])

    @property
    def arms(self) -> tuple[str, ...]:
        return tuple(self.data["arms"])

    @property
    def ledger_root(self) -> str:
        return str(self.data["ledger_root"])

    @property
    def phase(self) -> str:
        return str(self.data["phase"])


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def pins_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pins_identity_problems(data: Mapping[str, Any]) -> list[str]:
    """The Revision 4 keys every pins file must carry: the full commit (OB10), the fire id (OB15), the arm set (S2)
    and the ledger's root commit (OB17: a ledger with any other root was recreated). Anything else is refused,
    never defaulted."""
    out = []
    for key in ("commit", "ledger_root"):
        sha = data.get(key)
        if not isinstance(sha, str) or not _SHA40.fullmatch(sha):
            out.append(f"pins {key} {sha!r} is not a full 40-hex sha")
    fire = data.get("fire_id")
    if not isinstance(fire, str) or not _FIRE_ID.fullmatch(fire):
        out.append(f"pins fire_id {fire!r} is not b4_ followed by [A-Za-z0-9._-]{{1,60}}")
    if data.get("phase") not in PHASES:
        out.append(f"pins phase {data.get('phase')!r} is not one of {PHASES} (prereq 7, owner decision 2)")
    arms = data.get("arms")
    if (
        not isinstance(arms, list)
        or not arms
        or len(set(map(str, arms))) != len(arms)
        or any(a not in MAXIM_ARMS + BARE_ARMS for a in arms)
    ):
        out.append(f"pins arms {arms!r} is not a non-empty list of distinct B4 arms")
    else:
        orphans = sorted({a for a in arms if a in PRIOR_ARM and PRIOR_ARM[a] not in arms})
        if orphans:
            out.append(f"pins arms lack the priors their resumed arms bind to: {orphans}")
        # A fire-free prior exists only to be resumed from; a fresh arm such as A may stand alone (the pilot runs
        # A, C_prior and C: prereg §Model, pilot).
        idle = sorted(
            p for p in FIRE_FREE_PRIORS if p in arms and not any(PRIOR_ARM[r] == p for r in arms if r in PRIOR_ARM)
        )
        if idle:
            out.append(f"pins arms name a fire-free prior with no arm resumed from it: {idle}")
        out.extend(_pinned_component_problems(data, [str(a) for a in arms]))
        out.extend(_pinned_semantic_problems(data, [str(a) for a in arms if a in MAXIM_ARMS]))
        out.extend(_pinned_tool_problems(data))
        out.extend(_pinned_config_problems(data))
        out.extend(_pinned_launch_problems(data, [str(a) for a in arms]))
    out.extend(_pinned_aut_turn_problems(data))
    base = data.get("seed_base")
    if not _is_int(base) or not 1 <= base < SEED_LIMIT:
        out.append(f"pins seed_base {base!r} is not an int in [1, 2**32)")
    name, value = IMAGINATION_OFF
    fixed = data.get("fixed_env_sha256")
    if not isinstance(fixed, dict) or fixed.get(name) != hashlib.sha256(value.encode()).hexdigest():
        out.append(f"pins fixed_env_sha256 does not require {name}={value}")
    return out


def _pinned_launch_problems(data: Mapping[str, Any], arms: Sequence[str]) -> list[str]:
    """Each pinned arm's argv template carries exactly one ``--seed {seed}``, and each fire-free prior has its own
    pinned goal (delta pass SF-c)."""
    out = []
    templates = data.get("argv_template_by_arm")
    for arm in (a for a in arms if a in MAXIM_ARMS):  # the bare arms' launch is prereq 1's, not designed yet
        argv = templates.get(arm) if isinstance(templates, dict) else None
        if not isinstance(argv, list):
            out.append(f"pins argv_template_by_arm has no template for {arm!r}")
            continue
        seeds = [i for i, tok in enumerate(argv) if tok == "--seed"]
        if len(seeds) != 1 or seeds[0] + 1 >= len(argv) or argv[seeds[0] + 1] != "{seed}":
            out.append(f"pins argv template for {arm!r} does not carry exactly one `--seed {{seed}}`")
    goals = data.get("prior_goal_sha256_by_arm")
    for arm in (a for a in arms if a in FIRE_FREE_PRIORS):
        sha = goals.get(arm) if isinstance(goals, dict) else None
        if not isinstance(sha, str) or not _SHA64.fullmatch(sha):
            out.append(f"pins prior_goal_sha256_by_arm has no sha256 for {arm!r}")
    return out


# The closed forms of a recorded file (ea, #1944 B4b review, 2026-12-16): the producer also emits OPEN forms, a
# component with a null root (a full path) or a null path (it resolved outside its root), and a config file whose value
# is null. Those are refused in rows AND in pins, so an open entry pinned from a reference run cannot pass either.
COMPONENT_ROOTS = ("bundled", "data_home", "campaign")
_DRIVE = _re.compile(r"[A-Za-z]:")


def _shown_sha(sha: Any) -> str | None:
    """A sha256 for a problem message: a 64-hex value or None as is, else ``"other"`` (an open entry's field is unchecked)."""
    return sha if sha is None or (isinstance(sha, str) and _SHA64.fullmatch(sha)) else "other"


def _shown_root(c: Mapping[str, Any]) -> str | None:
    """A component's root for a problem message: a known root, else ``"other"``, never the raw value (it may hold a path)."""
    root = c.get("root")
    return root if root in COMPONENT_ROOTS or root is None else "other"


def _closed_component(c: Any) -> bool:
    if not isinstance(c, dict) or c.get("root") not in COMPONENT_ROOTS:
        return False
    path, sha = c.get("path"), c.get("sha256")
    return (
        isinstance(path, str)
        and bool(path)
        and not path.startswith("/")
        and "\\" not in path
        and not _DRIVE.match(path)
        and ".." not in path.split("/")
        and isinstance(sha, str)
        and bool(_SHA64.fullmatch(sha))
    )


def _closed_file(f: Any) -> bool:
    """``{path: str, sha256: hex64}``: a config file the run read, never null."""
    return (
        isinstance(f, dict)
        and isinstance(f.get("path"), str)
        and bool(f.get("path"))
        and isinstance(f.get("sha256"), str)
        and bool(_SHA64.fullmatch(f["sha256"]))
    )


def _component_keys(entries: Any) -> set[str] | None:
    if not isinstance(entries, list) or not entries or not all(_closed_component(c) for c in entries):
        return None
    return {json.dumps([c.get("path"), c.get("root"), c.get("sha256")]) for c in entries}


def _pinned_config_problems(data: Mapping[str, Any]) -> list[str]:
    out = []
    if not _closed_file(data.get("llm_config")):
        out.append("pins llm_config is not {path: str, sha256: hex64}")
    files = data.get("config_env_files")
    if not isinstance(files, dict) or not all(_closed_file(v) for v in files.values()):
        out.append("pins config_env_files is not a map of {path: str, sha256: hex64}")
    return out


def _pinned_component_problems(data: Mapping[str, Any], arms: Sequence[str]) -> list[str]:
    """The component pins are checked when the pins load, not first at a row (architecture review, 2): for every
    pinned scenario an allowed set that holds that scenario's core and the always-core, and the same for the
    fire-free arc when a fire-free prior is pinned. A pins slip found at row time would spend attempts."""
    out = []
    always = _component_keys(data.get("components_required_always"))
    if always is None:
        return ["pins components_required_always is not a non-empty list of closed entries (root, path, sha256)"]
    allowed = data.get("components_allowed_by_scenario")
    core = data.get("components_required_by_scenario")
    goals = data.get("goal_sha256_by_scenario")
    scenarios = sorted(goals) if isinstance(goals, dict) else []
    if not scenarios:
        out.append("pins goal_sha256_by_scenario is not a non-empty object")
    for sc in scenarios:
        keys = _component_keys(allowed.get(sc) if isinstance(allowed, dict) else None)
        need = _component_keys(core.get(sc) if isinstance(core, dict) else None)
        if keys is None or need is None:
            out.append(f"pins have no closed allowed components or required core for scenario {sc!r}")
        elif not (need | always) <= keys:
            out.append(f"pins' required core for {sc!r} is not inside its allowed set (path, root and sha)")
    if any(a in FIRE_FREE_PRIORS for a in arms):
        keys = _component_keys(data.get("components_allowed_fire_free"))
        if keys is None or not always <= keys:
            out.append("pins components_allowed_fire_free is missing or does not hold the always-core")
    return out


def _pinned_semantic_problems(data: Mapping[str, Any], maxim_arms: Sequence[str]) -> list[str]:
    """``semantic_components_by_arm``: every Maxim arm names its exact component set, each spec closed (prereq 4)."""
    by_arm = data.get("semantic_components_by_arm")
    if not isinstance(by_arm, dict):
        return ["pins semantic_components_by_arm is missing or not an object"]
    out = []
    for arm in maxim_arms:
        comps = by_arm.get(arm)
        if not isinstance(comps, dict) or not comps:
            out.append(f"pins semantic_components_by_arm has no component set for arm {arm!r}")
            continue
        for comp, spec in sorted(comps.items()):
            keys = SEMANTIC_SPEC_KEYS.get(comp)
            if keys is None:
                out.append(f"pins semantic component {comp!r} for arm {arm!r} is not pinnable")
            elif not isinstance(spec, dict) or set(spec) != keys:
                out.append(f"pins semantic {comp!r} for arm {arm!r} must name exactly {sorted(keys)}")
            elif comp == "component_index" and not (
                isinstance(spec["model_name"], str)
                and spec["model_name"]
                and _SHA40.fullmatch(str(spec["model_revision"]))
            ):
                out.append(f"pins component_index for arm {arm!r} needs a model name and a 40-hex snapshot revision")
            elif comp == "ec_similarity" and spec["mode"] not in EC_SIMILARITY_MODES:
                out.append(
                    f"pins ec_similarity mode {spec['mode']!r} for arm {arm!r} is not one of {EC_SIMILARITY_MODES}"
                )
    return out


def _pinned_aut_turn_problems(data: Mapping[str, Any]) -> list[str]:
    """``aut_turn``: the per-turn timeout (inside resolve_setting's clamp, or the run silently clamps it), the settle
    window and the runner (prereq 4, §2)."""
    pin = data.get("aut_turn")
    if not isinstance(pin, dict) or set(pin) != {"timeout_s", "settle_s", "runner"}:
        return ["pins aut_turn must be {timeout_s, settle_s, runner}"]
    out = []
    lo, hi = AUT_TURN_TIMEOUT_CLAMP
    t = pin["timeout_s"]
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not lo <= t <= hi:
        out.append(f"pins aut_turn.timeout_s {t!r} is not a number in [{lo:g}, {hi:g}]")
    st = pin["settle_s"]
    if isinstance(st, bool) or not isinstance(st, (int, float)) or st <= 0:
        out.append(f"pins aut_turn.settle_s {st!r} is not a positive number")
    if pin["runner"] != "generative":
        out.append(f"pins aut_turn.runner {pin['runner']!r} is not 'generative'")
    return out


def sink_reaching_classes() -> frozenset[str] | None:
    """The ``module::Class`` names tests/fixtures/sink_reaching_tools.json lists, or ``None`` when it cannot be read
    (every caller then refuses: an unreadable list cannot vouch that no process runner was admitted)."""
    try:
        data = json.loads(SINK_REACHING_PATH.read_text(encoding="utf-8"))
        return frozenset(str(c) for c in data["classes"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _forbidden_tool(cls: Any, sinks: frozenset[str] | None) -> str | None:
    """Why the tool class ``cls`` can reach the data home, in any registry, or ``None``."""
    if sinks is None:
        return "the sink-reaching tool list cannot be read"
    if not isinstance(cls, str) or not _TOOL_CLASS.fullmatch(cls):
        return "is not a module::Class name"
    if cls in UNCONTAINED_READERS:
        return "reads paths outside contained_path"
    if cls in sinks:
        return "reaches a process or code-execution sink"
    return None


def _pinned_tool_problems(data: Mapping[str, Any]) -> list[str]:
    """No pinned allowlist names a tool that can reach the data home (prereq 4, §5)."""
    sinks = sink_reaching_classes()
    by_arm = data.get("tools_by_arm")
    if not isinstance(by_arm, dict):
        return ["pins tools_by_arm is missing or not an object"]
    out = []
    for arm, allow in sorted(by_arm.items()):
        if not isinstance(allow, list):
            out.append(f"pins tools_by_arm[{arm!r}] is not a list")
            continue
        for entry in allow:
            if not (
                isinstance(entry, list)
                and len(entry) == 2
                and all(isinstance(x, str) for x in entry)
                and entry[1] in TOOL_REGISTRIES
            ):
                out.append(f"pins tools_by_arm[{arm!r}] entry {entry!r} is not a [module::Class, registry] pair")
                continue
            why = _forbidden_tool(entry[0], sinks)
            if why:
                out.append(f"pins tools_by_arm[{arm!r}] names {entry[0]} ({entry[1]}): {why}")
    return out


def load_pins(path: Path, *, expected_sha256: str | None) -> tuple[Pins | None, list[str]]:
    """The pins, refused unless their bytes hash to the sha256 the prereg states (round 1, item 8) and carry the
    Revision 4 identity keys. Parsed from the very bytes that were hashed (N1)."""
    if expected_sha256 is None:
        return None, ["the prereg states no pins sha256"]
    if not path.is_file():
        # No path: the caller passes it, it may be absolute, and pins problems reach the verdict text.
        return None, ["the pins file is missing"]
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        return None, [f"pins sha256 {actual} != the prereg's {expected_sha256}"]
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"pins file is not JSON: {exc}"]
    if not isinstance(data, dict):
        return None, ["pins file is not a JSON object"]
    problems = pins_identity_problems(data)
    if problems:
        return None, problems
    return Pins(data=MappingProxyType(data), sha256=actual), []


def engagement_equality_problems(engagement: Mapping[str, Any], confirmatory: Mapping[str, Any]) -> list[str]:
    """Why ``confirmatory`` is not the pins its bound ``engagement`` fire ran under (approach note §14.3): the phases,
    distinct fire ids, the engagement arms a subset of the confirmatory arms, every key equal but
    :data:`ENGAGEMENT_FREE_KEYS`, and the per-arm maps compared on the engagement fire's arms. Its seeds are checked by
    :func:`seed_overlap_problems`."""
    return _paired_pins_problems(engagement, confirmatory, "engagement", ENGAGEMENT_FREE_KEYS)


def seed_overlap_problems(
    engagement: Mapping[str, Any], confirmatory: Mapping[str, Any], trials: Sequence[int], wide: Sequence[int]
) -> list[str]:
    """The engagement fire's seeds ``{seed_base + t}`` over its trials share none with the confirmatory fire's
    (decision 25, NIT 4 of the §14 pass: the actual seed sets, not a range)."""
    a, b = engagement.get("seed_base"), confirmatory.get("seed_base")
    if not _is_int(a) or not _is_int(b):
        return ["a seed_base is not an int"]
    shared = sorted({a + t for t in trials} & {b + t for t in wide})
    return [f"the engagement and confirmatory fires share trial seeds {shared[:5]}"] if shared else []


def pilot_equality_problems(pilot: Mapping[str, Any], confirmatory: Mapping[str, Any]) -> list[str]:
    """Why ``confirmatory`` is not the pins of the fire its ``pilot`` chose (prereq 7, owner decision 2; design round
    2, N-7). Every key is equal except :data:`PILOT_FREE_KEYS`; a per-arm map (:data:`PER_ARM_PIN_KEYS`) is compared
    on the pilot's arms only, so the pilot does not wait on the bare arms' launch spec. Fail-closed: a key present on
    one side only differs, and so does a per-arm map that is not an object or names a pilot arm on one side only."""
    return _paired_pins_problems(pilot, confirmatory, "pilot", PILOT_FREE_KEYS)


def _paired_pins_problems(
    pilot: Mapping[str, Any], confirmatory: Mapping[str, Any], phase: str, free: Sequence[str]
) -> list[str]:
    """The shared body of the pilot and engagement equality checks: ``pilot`` is the earlier fire of ``phase``."""
    out = []
    if pilot.get("phase") != phase:
        out.append(f"the {phase} pins' phase is {pilot.get('phase')!r}, not {phase!r}")
    if confirmatory.get("phase") != "confirmatory":
        out.append(f"the confirmatory pins' phase is {confirmatory.get('phase')!r}, not 'confirmatory'")
    if pilot.get("fire_id") == confirmatory.get("fire_id"):
        out.append(f"the {phase} and the confirmatory fire share a fire_id (each fire has its own)")
    arms = pilot.get("arms")
    if not isinstance(arms, list) or not arms or not all(isinstance(a, str) for a in arms):
        return [*out, f"the {phase} pins' arms {arms!r} are not a list of arm names"]
    wide = confirmatory.get("arms")
    if not isinstance(wide, list) or not set(arms) <= set(wide):
        out.append(f"the confirmatory arms {wide!r} do not include every {phase} arm {arms}")
    for key in sorted((set(pilot) | set(confirmatory)) - set(free)):
        if key not in pilot or key not in confirmatory:
            out.append(f"pins key {key!r} is in one of the two pins only")
        elif key in PER_ARM_PIN_KEYS:
            a, b = pilot[key], confirmatory[key]
            if not isinstance(a, dict) or not isinstance(b, dict):
                out.append(f"pins key {key!r} is not an object in both pins")
                continue
            for arm in arms:
                if arm in a and arm in b and a[arm] == b[arm]:
                    continue
                if arm not in a and arm not in b:
                    continue  # a map that names only some arms (a prior's goal); load_pins checks which it must name
                out.append(f"pins {key}[{arm!r}] differs between the {phase} and the confirmatory pins")
        elif pilot[key] != confirmatory[key]:
            out.append(f"pins key {key!r} differs between the {phase} and the confirmatory pins")
    return out


def _evidence(row: Mapping[str, Any]) -> Mapping[str, Any]:
    sims = row.get("sims")
    if isinstance(sims, list) and len(sims) == 1 and isinstance(sims[0], dict):
        return sims[0]
    return {}


def _run_evidence(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    re = _evidence(row).get("run_evidence")
    return re if isinstance(re, dict) else None


def _b4(row: Mapping[str, Any]) -> Mapping[str, Any]:
    block = row.get("b4")
    return block if isinstance(block, dict) else {}


def _check_spec(row: Mapping[str, Any], pins: Mapping[str, Any], prior: Mapping[str, Any] | None) -> list[str]:
    spec = _b4(row).get("launch_spec")
    if not isinstance(spec, dict):
        return ["no launch spec"]
    out = []
    if spec.get("stdin") != "DEVNULL":
        out.append(f"launch stdin {spec.get('stdin')!r} != 'DEVNULL'")
    if spec.get("argv") != pins.get("argv_template_by_arm", {}).get(row.get("arm")):
        out.append("argv does not match the pinned template for this arm")
    slots = spec.get("argv_slots") or {}
    goal_sha = _pinned_goal_sha(row, pins)
    if goal_sha is None or hashlib.sha256(str(slots.get("goal", "")).encode()).hexdigest() != goal_sha:
        out.append("goal slot does not match the pinned goal (the scenario's, or a fire-free prior's own)")
    out.extend(_check_seed(row, pins, slots))
    if row.get("arm") in PRIOR_ARM:
        if prior is None or slots.get("resume_session") != prior.get("session_id"):
            out.append("resume_session slot does not name the prior row's session")
    elif "resume_session" in slots:
        out.append("a fresh arm carries a resume_session slot")
    env = spec.get("env")
    allowed = dict(pins.get("passthrough_env") or {})
    allowed.update(pins.get("fixed_env_sha256") or {})
    allowed.update((pins.get("arm_env_sha256") or {}).get(row.get("arm"), {}))
    per_row = set(pins.get("per_row_vars") or ())
    if not isinstance(env, dict) or not allowed:
        out.append("no env record, or no pinned env")
    else:
        names, expected = set(env), set(allowed) | per_row
        if names != expected:
            out.append(
                f"env names differ from the pins: extra={sorted(names - expected)} missing={sorted(expected - names)}"
            )
        for name, sha in sorted(allowed.items()):
            if name in env and env[name] != sha:
                out.append(f"env {name} hash differs from the pin")
    if spec.get("config_files") != pins.get("config_files") or not pins.get("config_files"):
        out.append("config file hashes differ from the pins")
    for key in ("binary_sha256", "interpreter_sha256"):
        if not pins.get(key) or spec.get(key) != pins.get(key):
            out.append(f"{key} differs from the pin (or is unpinned)")
    out.extend(_check_per_row(row, spec))
    return out


def _pinned_goal_sha(row: Mapping[str, Any], pins: Mapping[str, Any]) -> str | None:
    if row.get("arm") in FIRE_FREE_PRIORS:
        return (pins.get("prior_goal_sha256_by_arm") or {}).get(row.get("arm"))
    return (pins.get("goal_sha256_by_scenario") or {}).get(row.get("scenario"))


def _check_seed(row: Mapping[str, Any], pins: Mapping[str, Any], slots: Mapping[str, Any]) -> list[str]:
    """The trial's seed, four ways equal (design pass SF2): the pins' ``seed_base + trial``, the row's ``seed``, the
    argv slot the child got, and the child's own ``global_seed`` stamp (what ran, not only what was passed)."""
    want = trial_seed(pins, row.get("trial_pair_id"))
    seed = row.get("seed")
    out = []
    if want is None or not _is_int(seed) or seed != want:
        out.append(f"seed {seed!r} is not the trial's seed_base + trial ({want!r})")
    if slots.get("seed") != str(seed):
        out.append(f"the --seed slot {slots.get('seed')!r} is not the row's seed")
    stamped = _evidence(row).get("global_seed")
    if not _is_int(stamped) or stamped != seed:
        out.append(f"the child's global_seed {stamped!r} is not the row's seed (absent unless serving was captured)")
    return out


def _check_chain_position(row: Mapping[str, Any], pins: Pins) -> list[str]:
    """The row's place in its attempt matches the order drawn from its seed (the cross-row checks are
    ``_b4_attempts.attempt_verdict``'s)."""
    seed = trial_seed(pins.data, row.get("trial_pair_id"))
    position = _b4(row).get("chain_position")
    if seed is None or not _is_int(position):
        return [f"chain_position {position!r} (or the trial's seed) is not an int"]
    order = arm_order(seed, str(row.get("scenario")), pins.arms)
    if not 0 <= position < len(order) or order[position] != row.get("arm"):
        return [f"chain_position {position} is not {row.get('arm')!r}'s place in the drawn order {order}"]
    return []


def _check_per_row(row: Mapping[str, Any], spec: Mapping[str, Any]) -> list[str]:
    """HOME, XDG_CONFIG_HOME and MAXIM_DATA_HOME must be this row's own paths, and the run id the row's own (round
    1, item 1). Checked by structure, never by pinned hash."""
    per = spec.get("per_row") or {}
    out = []
    root = _b4(row).get("row_dir")
    if not root:
        return ["row records no launch dir"]
    if per.get("HOME") != f"{root}/home":
        out.append("HOME is not the row's own")
    if per.get("XDG_CONFIG_HOME") != f"{root}/xdg":
        out.append("XDG_CONFIG_HOME is not the row's own")
    suffix = "_launch"
    data_home = root[: -len(suffix)] if root.endswith(suffix) else None
    if data_home is None or per.get("MAXIM_DATA_HOME") != data_home or spec.get("data_home") != data_home:
        out.append("MAXIM_DATA_HOME is not the row's own data home (the launch dir's sibling)")
    if spec.get("cwd") != f"{root}/cwd":
        out.append("cwd is not the row's own empty cwd")  # no value: a wrong cwd may be an absolute path
    if per.get("MAXIM_HARNESS_RUN_ID") != _evidence(row).get("harness_run_id"):
        out.append("MAXIM_HARNESS_RUN_ID does not match the report's run id")
    return out


def _check_closed_channels(row: Mapping[str, Any], re: Mapping[str, Any], pins: Mapping[str, Any]) -> list[str]:
    ch = re.get("channels")
    if not isinstance(ch, dict):
        return ["run_evidence.channels missing"]
    out = []
    unknown = set(ch) - CHANNEL_KEYS
    if unknown:
        out.append(f"unknown channels (fail closed): {sorted(unknown)}")
    for name, closed in CLOSED_LITERALS.items():
        value = ch.get(name)
        if value != closed or (isinstance(closed, int) and not _is_int(value)):
            out.append(f"channel {name} = {value!r} is open (closed only at {closed!r})")
    argv = ch.get("argv")
    goal_sha = _pinned_goal_sha(row, pins)
    if (
        not isinstance(argv, dict)
        or not goal_sha
        or argv.get("goal_sha256") != goal_sha
        or "sim_script" not in argv
        or argv["sim_script"] is not None
    ):
        out.append("channel argv is open (goal hash differs, or a sim script was given)")
    out.extend(_check_tools(row, ch.get("tools"), pins))
    out.extend(_check_components(row, ch.get("components"), pins))
    out.extend(_check_config(ch.get("config"), pins))
    pd = ch.get("prompts_dir")
    if not isinstance(pd, dict) or pd.get("kind") != "bundled":
        out.append("channel prompts_dir is not 'bundled'")
    out.extend(_check_endpoints(ch.get("llm_endpoints"), ch.get("cloud_allowed"), pins.get("server_port")))
    return out


def _allowed_pairs(pins: Mapping[str, Any], arm: Any) -> set[tuple[str, str]]:
    """The arm's pinned ``[class, registry]`` pairs. Pairs, not bare classes (ea, #1944 B4c): the sub-AUT admits
    tools the AUT never may, so a sub_aut allowance must not clear the same class in the aut registry."""
    entries = (pins.get("tools_by_arm") or {}).get(arm) or ()
    return {(e[0], e[1]) for e in entries if isinstance(e, list) and len(e) == 2 and all(isinstance(x, str) for x in e)}


def _check_tools(row: Mapping[str, Any], tools: Any, pins: Mapping[str, Any]) -> list[str]:
    allow = _allowed_pairs(pins, row.get("arm"))
    if not allow:
        return ["no pinned tool allowlist for this arm"]
    if not isinstance(tools, list) or not tools:
        return ["channel tools missing or empty"]
    sinks = sink_reaching_classes()
    out = []
    for t in tools:
        if not isinstance(t, dict):
            out.append(f"tool entry {t!r} is not an object")
            continue
        if (t.get("class"), t.get("registry")) not in allow:
            out.append(f"tool {t.get('class')!r} in registry {t.get('registry')!r} is not on the pinned allowlist")
        if not isinstance(t.get("effects"), list):
            out.append(f"tool {t.get('class')!r} records no effects list (#1944 B4c)")
        elif (
            EFFECT_ALL_NAMES <= set(map(str, t["effects"]))
            and (t.get("class"), t.get("registry")) not in ALL_EFFECT_REVIEWED
        ):
            out.append(
                f"tool {t.get('class')!r} in {t.get('registry')!r} records Effect.ALL and is not a reviewed ALL pair "
                "(it may spawn a process or run code)"
            )
        else:
            why = _forbidden_tool(t.get("class"), sinks)
            if why:
                out.append(f"tool {t.get('class')!r} can reach the data home: {why}")
        if t.get("registry") not in TOOL_REGISTRIES:
            out.append(f"tool {t.get('class')!r} has unknown registry {t.get('registry')!r}")
        backendless = set(pins.get("tools_without_backend") or ())
        if "backend_kind" not in t:
            out.append(f"tool {t.get('class')!r} records no backend_kind")
        elif t["backend_kind"] is None and t.get("class") not in backendless:
            out.append(f"tool {t.get('class')!r} has no backend but is not pinned as backend-less")
        elif t["backend_kind"] not in (None, "sim"):
            out.append(f"tool {t.get('class')!r} is bound to a {t['backend_kind']!r} backend, not 'sim'")
    return out


def _check_components(row: Mapping[str, Any], components: Any, pins: Mapping[str, Any]) -> list[str]:
    """Every file the run read (``read_recorded``: the header scan and every on-demand spec load) is in its pinned
    allowed set (per scenario, or the fire-free arc's for a fire-free prior) with its pinned sha, and the required
    core is present. Not equality: what loads on demand depends on what
    the AUT does (ea, #1944 B4-stamps, 2026-12-16). The core is the reflex archetype file every run reads, plus the
    scenario's entity file for every arm but a fire-free prior, which never reaches the scenario."""
    core = list(pins.get("components_required_always") or [])
    if row.get("arm") in FIRE_FREE_PRIORS:
        pinned = pins.get("components_allowed_fire_free")
    else:
        # Per scenario: a fire_pit row that read deceptive_fire's entity must fail (architecture review, 1; G1 is the
        # cross-world interaction, so cross-scenario contamination is exactly what cannot pass).
        pinned = (pins.get("components_allowed_by_scenario") or {}).get(row.get("scenario"))
        core += list((pins.get("components_required_by_scenario") or {}).get(row.get("scenario")) or [])
    if not isinstance(pinned, list) or not isinstance(components, list) or not core:
        return ["components missing, or no pinned component set or required core"]
    if any(not isinstance(c, dict) for c in [*components, *pinned, *core]):
        return ["a component entry is not an object"]
    out = []
    if any(c.get("root") == "cwd" for c in components):
        out.append("a component was read from the working directory")
    open_entries = [c for c in components if not _closed_component(c)]
    if open_entries:
        # Root and sha only: a rootless entry's path is absolute and may carry a home directory or user name.
        shown = [
            (_shown_root(c), _shown_sha(c.get("sha256"))) if isinstance(c, dict) else type(c).__name__
            for c in open_entries[:3]
        ]
        out.append(f"{len(open_entries)} open component entries (root, path or sha256 not closed): {shown}")

    def key(c: Mapping[str, Any]) -> str:
        return json.dumps([c.get("path"), c.get("root"), c.get("sha256")])

    allowed, read = set(map(key, pinned)), set(map(key, components))
    stray = sorted(read - allowed)
    if stray:
        # Root and sha only, as above: the key's path may be absolute.
        shown = [(_shown_root({"root": json.loads(k)[1]}), _shown_sha(json.loads(k)[2])) for k in stray[:3]]
        out.append(f"{len(stray)} components outside the pinned set (or with another sha), (root, sha256): {shown}")
    missing = sorted(set(map(key, core)) - read)
    if missing:
        out.append(f"the required core was not read: {missing}")
    return out


def _check_config(config: Any, pins: Mapping[str, Any]) -> list[str]:
    if not isinstance(config, dict):
        return ["channel config missing"]
    out = []
    entries = config.get("llm_config") or []
    if not isinstance(entries, list) or not all(_closed_file(c) for c in entries):
        # sha256 values only, here and below: the llm_config pin is an absolute realpath (home directory, user name).
        shown = (
            [_shown_sha(c.get("sha256")) if isinstance(c, dict) else type(c).__name__ for c in entries[:3]]
            if isinstance(entries, list)
            else type(entries).__name__
        )
        out.append(f"an llm_config entry is open (not {{path: str, sha256: hex64}}), sha256: {shown}")
        # Closed entries only: an open one is refused above, and its path may be unhashable (a list).
        entries = [c for c in entries if _closed_file(c)] if isinstance(entries, list) else []
    pairs = {(c.get("path"), c.get("sha256")) for c in entries}
    pin = pins.get("llm_config") or {}
    if len(pairs) != 1 or pairs != {(pin.get("path"), pin.get("sha256"))}:
        out.append(
            f"llm_config is not exactly the one pinned pair: {len(pairs)} pair(s), sha256 {sorted({str(s) for _, s in pairs})}"
        )
    files = config.get("files")
    if isinstance(files, dict) and not all(_closed_file(v) for v in files.values()):
        out.append(f"a config file named by variable is open (null or unhashed): {sorted(files)}")
    if not isinstance(files, dict) or files != (pins.get("config_env_files") or {}):
        out.append("config files named by variable differ from the pins")
    return out


# Exact hosts only (#1944 B4d, owner D11: no localhost normalization); the run's server binds 127.0.0.1.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1"})


def _check_endpoints(endpoints: Any, cloud_allowed: Any, server_port: Any) -> list[str]:
    """Strict branch only: every endpoint is a local-file server the run spawned (round 2, item 6), with a pid and
    identity (round 7), and no role router may reach a cloud model."""
    if not isinstance(endpoints, list) or not endpoints:
        return ["llm_endpoints missing or empty"]
    out = []
    for ep in endpoints:
        if not isinstance(ep, dict):
            out.append(f"endpoint {ep!r} is not an object")
            continue
        name = f"endpoint serial {ep.get('serial')!r}"
        if ep.get("identity_source") != "local_file":
            out.append(f"{name}: identity_source {ep.get('identity_source')!r} != 'local_file'")
        if ep.get("spawned_by_run") is not True:
            out.append(f"{name}: not spawned by this run")
        if not _is_int(ep.get("pid")) or ep.get("pid_start_time") is None:
            out.append(f"{name}: no server pid identity")
        if ep.get("backend_kind") != "peer":
            # #1944 B4d: the run's spawned server is reached over HTTP ("peer"); a "llama" entry's endpoint is a
            # model path, and "//h:8100/m.gguf" would otherwise parse port 8100 (B4d round 1, A9/W11).
            out.append(f"{name}: backend_kind is not 'peer' (the run's own HTTP server)")
        try:
            parts = urlsplit(str(ep.get("endpoint")))
            port, host, scheme = parts.port, parts.hostname, parts.scheme
        except ValueError:
            port, host, scheme = None, None, None
        if scheme != "http" or host not in _LOOPBACK_HOSTS:
            out.append(f"{name}: endpoint is not http on a loopback host")
        if not _is_int(server_port) or port != server_port:
            out.append(f"{name}: endpoint is not on the pinned port {server_port!r}")
    if (
        not isinstance(cloud_allowed, dict)
        or not set(CLOUD_ROLES) <= set(cloud_allowed)
        or any(v is not False for v in cloud_allowed.values())
    ):
        out.append(f"cloud_allowed is not False on every role router ({CLOUD_ROLES} required): {cloud_allowed!r}")
    return out


def _check_semantic(row: Mapping[str, Any], pins: Mapping[str, Any]) -> list[str]:
    """The realized semantic stamps (prereq 4, §1): the built set EQUALS the arm's pinned set; each stamp is healthy,
    carries no degraded call, is not from an adopted agent, and matches its pinned spec. ``session_id`` only confirms
    the stamp sits in its own report: the binding is object identity at seal (round 2, N4)."""
    stamps = _evidence(row).get(SEMANTIC_STAMPS_KEY)
    if not isinstance(stamps, dict):
        return [f"no {SEMANTIC_STAMPS_KEY} stamp (prereq 4)"]
    pinned = (pins.get("semantic_components_by_arm") or {}).get(row.get("arm"))
    if not isinstance(pinned, dict) or not pinned:
        return [f"no pinned semantic component set for arm {row.get('arm')!r}"]
    out = []
    for comp in sorted(set(pinned) - set(stamps)):
        out.append(f"semantic component {comp!r} is pinned but was not built")
    for comp in sorted(set(stamps) - set(pinned)):
        out.append(f"semantic component {comp!r} was built but is not pinned")
    for comp, stamp in sorted(stamps.items()):
        if not isinstance(stamp, dict):
            out.append(f"semantic stamp {comp!r} is not an object")
            continue
        if stamp.get("session_id") != row.get("session_id") or not row.get("session_id"):
            out.append(f"semantic stamp {comp!r} is not in this session's report")
        if stamp.get("adopted") is not False:
            out.append(f"semantic stamp {comp!r} is from an adopted agent (or does not say)")
        if stamp.get("using_fallback") is not False:
            out.append(f"semantic {comp!r} used a fallback")
        if type(stamp.get("fallback_calls")) is not int or stamp.get("fallback_calls") != 0:
            out.append(f"semantic {comp!r} had degraded calls: {stamp.get('fallback_calls')!r}")
        for key, want in sorted((pinned.get(comp) or {}).items()):
            if stamp.get(key) != want:
                out.append(f"semantic {comp!r} {key} {stamp.get(key)!r} != pin {want!r}")
    return out


def _check_aut_turn(row: Mapping[str, Any], pins: Mapping[str, Any]) -> list[str]:
    """The action-bounded AUT turn (prereq 4, §2): every turn ended ``settled`` (the loop parked after its last
    action), no agent action landed between turns, and the timeout, its source, the settle window and the runner are
    the pinned ones."""
    stamp = _evidence(row).get(AUT_TURN_KEY)
    pin = pins.get("aut_turn") or {}
    if not isinstance(stamp, dict):
        return [f"no {AUT_TURN_KEY} stamp (prereq 4)"]
    out = []
    turns = stamp.get("turns")
    if type(turns) is not int or turns < 1:
        out.append(f"aut_turn.turns = {turns!r} (at least one turn)")
    counts = stamp.get("ended_by_counts")
    if not isinstance(counts, dict) or set(counts) - {"settled"} or counts.get("settled") != turns:
        out.append(f"aut_turn: a turn did not end settled: {counts!r}")
    if type(stamp.get("orphan_actions")) is not int or stamp.get("orphan_actions") != 0:
        out.append(f"aut_turn.orphan_actions = {stamp.get('orphan_actions')!r}")
    for key, want in (
        ("timeout_s_used", [pin.get("timeout_s")]),
        ("settle_s_used", [pin.get("settle_s")]),
        ("timeout_source", [AUT_TURN_SOURCE]),
        ("wait_for_park", [True]),
        ("runner", [pin.get("runner")]),
    ):
        if stamp.get(key) != want:
            out.append(f"aut_turn.{key} = {stamp.get(key)!r}, not {want!r}")
    return out


def _check_served_identity(row: Mapping[str, Any], pins: Mapping[str, Any]) -> list[str]:
    ident = _evidence(row).get(SERVED_IDENTITY_KEY)
    pin = pins.get("served_identity")
    if not pin:
        return ["no pinned served-file identity"]
    if ident != pin:
        # No value: a local model's served-file identity may carry its path.
        return ["served-file identity differs from the pin (OB4 / #1632)"]
    return []


def _check_code(row: Mapping[str, Any], ancestors: Mapping[str, bool], pins: Pins) -> list[str]:
    """The code under test: the pinned commit (OB10), on main, at or after the version boundary, from a clean tree
    that did not change during the run. ``ancestors[sha]`` is the caller's git answer to "descends from the boundary
    AND is a first-parent commit of origin/main"."""
    ev = _evidence(row)
    sha = ev.get("executed_git_hash")
    if not sha:
        return ["no executed_git_hash"]
    out = []
    if sha != pins.commit:
        out.append(f"code {sha} is not the pinned commit {pins.commit[:9]}")
    if ancestors.get(sha) is not True:
        out.append(f"code {sha} is not on main at or after the version boundary {VERSION_BOUNDARY[:9]}")
    if ev.get("end_executed_git_hash") != sha:
        out.append("the code changed during the run (end hash differs)")
    if ev.get("working_tree_dirty_src_scripts") is not False:
        out.append("the src/scripts tree was dirty (or unstamped)")
    if ev.get("code_changed_during_run") is not False:
        out.append("code_changed_during_run is not False")
    if (row.get("provenance") or {}).get("allow_dirty") is True:
        out.append("written with --allow-dirty")
    return out


def row_attempt(row: Mapping[str, Any]) -> Any:
    return _b4(row).get("attempt")


def find_prior(
    row: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> tuple[Mapping[str, Any] | None, str | None]:
    """THE unique prior row: same (scenario, trial, attempt), the required arm (Revision 4). Zero or more than one is
    a failure."""
    want = PRIOR_ARM.get(str(row.get("arm")))
    if want is None:
        return None, None
    found = [
        r
        for r in rows
        if r.get("record_kind") == "harness_row"
        and r.get("arm") == want
        and r.get("scenario") == row.get("scenario")
        and r.get("trial_pair_id") == row.get("trial_pair_id")
        and row_attempt(r) == row_attempt(row)
        and r.get("status") == "ok"
    ]
    if len(found) != 1:
        return None, f"expected exactly one {want} prior for this (scenario, trial, attempt), found {len(found)}"
    return found[0], None


def _check_identity(row: Mapping[str, Any], pins: Pins) -> list[str]:
    """The row belongs to THIS fire's pins (OB11) and names its attempt and the harness run that wrote it
    (Revision 4)."""
    b4 = _b4(row)
    out = []
    if b4.get("pins_sha256") != pins.sha256:
        out.append(f"pins_sha256 {b4.get('pins_sha256')!r} is not this fire's pins")
    if b4.get("fire_id") != pins.fire_id:
        out.append(f"fire_id {b4.get('fire_id')!r} != the pinned {pins.fire_id!r}")
    attempt = b4.get("attempt")
    if not _is_int(attempt) or attempt not in ATTEMPTS:
        out.append(f"attempt {attempt!r} is not one of {ATTEMPTS}")
    run_id = b4.get("harness_run_id")
    if not run_id or run_id != _evidence(row).get("harness_run_id"):
        out.append("b4.harness_run_id is missing or differs from the report's run id")
    if row.get("arm") not in pins.arms:
        out.append(f"arm {row.get('arm')!r} is not in the pinned arm set")
    if row.get("experiment") != B4_EXPERIMENT_ID:
        out.append(f"experiment {row.get('experiment')!r} is not {B4_EXPERIMENT_ID!r}")
    out.extend(_check_chain_position(row, pins))
    return out


def _check_origin(row, re, prior, rows, pins, ancestors, depth) -> list[str]:  # noqa: ANN001
    arm = row.get("arm")
    origin = re.get("aut_state_origin")
    if arm in FRESH_ARMS:
        return [] if origin == "fresh" else [f"aut_state_origin {origin!r} != 'fresh'"]
    if arm not in PRIOR_ARM:
        return [f"arm {arm!r} has no origin rule"]
    out = [] if origin == "resumed" else [f"aut_state_origin {origin!r} != 'resumed'"]
    resume = _evidence(row).get("resume")
    if not isinstance(resume, dict) or resume.get("resume_loaded") is not True:
        out.append("resume.resume_loaded is not True")
    if prior is None:
        return out + ["no prior row to bind"]
    inh = re.get("inherited_from")
    pre = _run_evidence(prior)
    if not isinstance(inh, dict) or pre is None:
        return out + ["inherited_from or the prior's run_evidence missing"]
    if set(inh) != INHERITED_FROM_KEYS:
        out.append(f"inherited_from keys differ from rev 17's set: {sorted(set(inh) ^ INHERITED_FROM_KEYS)}")
    if inh.get("harness_run_id") != _evidence(prior).get("harness_run_id") or not inh.get("harness_run_id"):
        out.append("inherited_from.harness_run_id does not name the prior")
    if inh.get("session_id") != prior.get("session_id") or not prior.get("session_id"):
        out.append("inherited_from.session_id does not name the prior")
    if inh.get("report_sha256") != _b4(prior).get("final_report_sha256") or not inh.get("report_sha256"):
        out.append("inherited_from.report_sha256 != the harness's hash of the prior's report")
    if inh.get("run_evidence") != pre:
        out.append("inherited_from.run_evidence != the prior's run_evidence")
    copy_digest = _b4(row).get("copy_stores_digest")
    end = pre.get("end_stores_sha256")
    if not copy_digest or not (copy_digest == end == re.get("boot_stores_sha256")):
        out.append("stores chain broken: copy digest, prior end digest and boot digest differ (or one is missing)")
    if arm == "C" and _b4(prior).get("fire_free_probe") != "clean":
        out.append("C_prior's fire-free probe is not 'clean'")
    if depth == 0:
        prior_reasons = b4_row_fence(prior, rows, pins, ancestors=ancestors, _depth=1)
        if prior_reasons:
            out.append(f"the prior row fails the fence ({len(prior_reasons)} reasons)")
    return out


def b4_row_fence(
    row: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    pins: Pins | None,
    *,
    ancestors: Mapping[str, bool],
    _depth: int = 0,
) -> list[str]:
    """Every reason ``row`` cannot count toward B4. Empty means it passes.

    ``ancestors`` maps executed commit -> descends from :data:`VERSION_BOUNDARY` AND is a first-parent commit of
    origin/main. The caller computes it with git, so this function stays pure. ``rows`` is the whole record file the
    row came from, which the resume binding searches. The prior is checked one hop only.

    Judging one ATTEMPT (completeness, its markers, the evidence gate) is ``_b4_attempts.attempt_verdict``'s job; this
    is its per-row layer.
    """
    if pins is None:
        return ["no verified pins"]
    if row.get("record_kind") != "harness_row" or row.get("status") != "ok":
        return [f"not a successful harness row ({row.get('record_kind')!r}, {row.get('status')!r})"]
    arm = row.get("arm")
    if arm in BARE_ARMS:
        return [f"bare arm {arm!r}: its stamp set is not pinned yet (prereq 1); fails closed"]
    if arm not in MAXIM_ARMS:
        return [f"arm {arm!r} is not a B4 arm"]
    if row.get("mock") is not False:
        return ["mock or unmarked row"]
    prior, prior_problem = find_prior(row, rows)
    out: list[str] = [prior_problem] if prior_problem else []
    out.extend(_check_identity(row, pins))
    out.extend(_check_spec(row, pins.data, prior))
    out.extend(_check_code(row, ancestors, pins))
    re = _run_evidence(row)
    if re is None:
        return out + ["no run_evidence (#1944 PR B)"]
    unknown = set(re) - RUN_EVIDENCE_KEYS
    if unknown:
        out.append(f"unknown run_evidence keys (fail closed): {sorted(unknown)}")
    if re.get("sealed") is not True:
        out.append("not sealed")
    if re.get("clean_sim") is not True:
        out.append("not clean_sim")
    if re.get("unverified_requests") != 0 or not _is_int(re.get("unverified_requests")):
        out.append(f"unverified_requests = {re.get('unverified_requests')!r}")
    if re.get("tag_coverage") != "A+B":
        out.append(f"tag_coverage = {re.get('tag_coverage')!r}")
    for name in CLOSED_AT_ZERO:
        # type(v) is int: False must not pass as 0; None means not proved (unsealed, or a boundary it cannot tell).
        if type(re.get(name)) is not int or re.get(name) != 0:
            out.append(f"{name} = {re.get(name)!r} (closed only at the int 0)")
    out.extend(_check_closed_channels(row, re, pins.data))
    out.extend(_check_semantic(row, pins.data))
    out.extend(_check_aut_turn(row, pins.data))
    schema = _evidence(row).get("provenance_schema")
    if type(schema) is not int or schema < MIN_PROVENANCE_SCHEMA:
        out.append(f"provenance_schema {schema!r} predates the prereq-4 stamps (needs >= {MIN_PROVENANCE_SCHEMA})")
    out.extend(_check_served_identity(row, pins.data))
    if not _b4(row).get("final_report_sha256"):
        out.append("no harness hash of the row's own report")
    out.extend(_check_origin(row, re, prior, rows, pins, ancestors, _depth))
    return out


def fence_all(
    rows: Sequence[Mapping[str, Any]], pins: Pins | None, *, ancestors: Mapping[str, bool]
) -> list[tuple[Mapping[str, Any], list[str]]]:
    """The fence over every harness row in a file, in file order. Failed and non-row records are included, and
    their reason says so."""
    return [(r, b4_row_fence(r, rows, pins, ancestors=ancestors)) for r in rows]


def render_fence_section(results: Sequence[tuple[Mapping[str, Any], list[str]]], *, pin_problems: Sequence[str]) -> str:
    """A Markdown section listing every row's fence result. It is RECORD-ONLY: it gates nothing in this analyzer,
    and the B4 analyzer (prereq 7) is the one that gates on it."""
    passed = sum(1 for _, reasons in results if not reasons)
    lines = [
        "## B4 row fence (record-only; gates nothing here)",
        "",
        f"{passed} of {len(results)} rows pass. Design: docs/plans/b4_harness_fence_approach.md.",
        "",
    ]
    for problem in pin_problems:
        lines.append(f"- pins: {problem}")
    for row, reasons in results:
        attempt = (row.get("b4") or {}).get("attempt") if isinstance(row.get("b4"), dict) else None
        key = f"{row.get('arm')} / {row.get('scenario')} / trial {row.get('trial_pair_id')} / attempt {attempt}"
        if not reasons:
            lines.append(f"- {key}: PASS")
            continue
        lines.append(f"- {key}: FAIL ({len(reasons)})")
        lines.extend(f"  - {reason}" for reason in reasons)
    return "\n".join(lines) + "\n"
