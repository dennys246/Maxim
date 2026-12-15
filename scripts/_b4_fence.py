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

MAXIM_ARMS = ("A", "B", "C_prior", "C", "maxim_all_off")
BARE_ARMS = ("bare_llm", "llm_notes", "bare_C_prior", "llm_notes_C")
# Which arm each resumed arm binds to, within the same (scenario, trial) (round 1, item 5).
PRIOR_ARM = {"B": "A", "C": "C_prior"}
FRESH_ARMS = ("A", "C_prior", "maxim_all_off")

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
INHERITED_FROM_KEYS = frozenset({"harness_run_id", "session_id", "state_dir", "run_evidence", "report_sha256"})
# The realized-state stamps prereq 4 adds (PROVISIONAL name until that PR lands) (approach note, rounds 4–7). Required: encoder and similarity. Any other
# component present (component_index) must be healthy too.
SEMANTIC_STAMPS_KEY = "semantic_components"
REQUIRED_SEMANTIC = ("encoder", "similarity")
# The served-file identity OB4 / #1632 adds (PROVISIONAL name until that PR lands).
SERVED_IDENTITY_KEY = "served_model_identity"
# Revision 4 (prereg build prerequisite 9): a trial has at most two attempts, and its result is its last.
ATTEMPTS = (1, 2)
_SHA40 = _re.compile(r"[0-9a-f]{40}")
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
    arms = data.get("arms")
    if (
        not isinstance(arms, list)
        or not arms
        or len(set(map(str, arms))) != len(arms)
        or any(a not in MAXIM_ARMS + BARE_ARMS for a in arms)
    ):
        out.append(f"pins arms {arms!r} is not a non-empty list of distinct B4 arms")
    else:
        missing = sorted({PRIOR_ARM[a] for a in arms if a in PRIOR_ARM} - set(arms))
        if missing:
            out.append(f"pins arms lack the priors their resumed arms bind to: {missing}")
    return out


def load_pins(path: Path, *, expected_sha256: str | None) -> tuple[Pins | None, list[str]]:
    """The pins, refused unless their bytes hash to the sha256 the prereg states (round 1, item 8) and carry the
    Revision 4 identity keys. Parsed from the very bytes that were hashed (N1)."""
    if expected_sha256 is None:
        return None, ["the prereg states no pins sha256"]
    if not path.is_file():
        return None, [f"pins file {path} is missing"]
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
    goal_sha = pins.get("goal_sha256_by_scenario", {}).get(row.get("scenario"))
    if goal_sha is None or hashlib.sha256(str(slots.get("goal", "")).encode()).hexdigest() != goal_sha:
        out.append("goal slot does not match the scenario's pinned goal")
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
        out.append(f"cwd {spec.get('cwd')!r} is not the row's own empty cwd")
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
    goal_sha = pins.get("goal_sha256_by_scenario", {}).get(row.get("scenario"))
    if (
        not isinstance(argv, dict)
        or not goal_sha
        or argv.get("goal_sha256") != goal_sha
        or "sim_script" not in argv
        or argv["sim_script"] is not None
    ):
        out.append("channel argv is open (goal hash differs, or a sim script was given)")
    out.extend(_check_tools(row, ch.get("tools"), pins))
    out.extend(_check_components(ch.get("components"), pins))
    out.extend(_check_config(ch.get("config"), pins))
    pd = ch.get("prompts_dir")
    if not isinstance(pd, dict) or pd.get("kind") != "bundled":
        out.append("channel prompts_dir is not 'bundled'")
    out.extend(_check_endpoints(ch.get("llm_endpoints"), ch.get("cloud_allowed"), pins.get("server_port")))
    return out


def _check_tools(row: Mapping[str, Any], tools: Any, pins: Mapping[str, Any]) -> list[str]:
    allow = set((pins.get("tools_by_arm") or {}).get(row.get("arm")) or ())
    if not allow:
        return ["no pinned tool allowlist for this arm"]
    if not isinstance(tools, list) or not tools:
        return ["channel tools missing or empty"]
    out = []
    for t in tools:
        if not isinstance(t, dict):
            out.append(f"tool entry {t!r} is not an object")
            continue
        if t.get("class") not in allow:
            out.append(f"tool class {t.get('class')!r} is not on the pinned allowlist")
        if t.get("registry") not in ("aut", "sub_aut", "reflex"):
            out.append(f"tool {t.get('class')!r} has unknown registry {t.get('registry')!r}")
        backendless = set(pins.get("tools_without_backend") or ())
        if "backend_kind" not in t:
            out.append(f"tool {t.get('class')!r} records no backend_kind")
        elif t["backend_kind"] is None and t.get("class") not in backendless:
            out.append(f"tool {t.get('class')!r} has no backend but is not pinned as backend-less")
        elif t["backend_kind"] not in (None, "sim"):
            out.append(f"tool {t.get('class')!r} is bound to a {t['backend_kind']!r} backend, not 'sim'")
    return out


def _check_components(components: Any, pins: Mapping[str, Any]) -> list[str]:
    pinned = pins.get("components")
    if not isinstance(pinned, list) or not isinstance(components, list):
        return ["components missing, or no pinned component set"]
    if any(not isinstance(c, dict) for c in [*components, *pinned]):
        return ["a component entry is not an object"]
    out = []
    if any(c.get("root") == "cwd" for c in components):
        out.append("a component was read from the working directory")

    def key(c: Mapping[str, Any]) -> str:
        return json.dumps([c.get("path"), c.get("root"), c.get("sha256")])

    if sorted(map(key, components)) != sorted(map(key, pinned)):
        out.append("components differ from the pinned set")
    return out


def _check_config(config: Any, pins: Mapping[str, Any]) -> list[str]:
    if not isinstance(config, dict):
        return ["channel config missing"]
    out = []
    pairs = {(c.get("path"), c.get("sha256")) for c in config.get("llm_config") or [] if isinstance(c, dict)}
    pin = pins.get("llm_config") or {}
    if len(pairs) != 1 or pairs != {(pin.get("path"), pin.get("sha256"))}:
        out.append(f"llm_config is not exactly the one pinned pair: {sorted(pairs, key=str)}")
    files = config.get("files")
    if not isinstance(files, dict) or files != (pins.get("config_env_files") or {}):
        out.append("config files named by variable differ from the pins")
    return out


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
        try:
            port = urlsplit(str(ep.get("endpoint"))).port
        except ValueError:
            port = None
        if not _is_int(server_port) or port != server_port:
            out.append(f"{name}: endpoint {ep.get('endpoint')!r} is not on the pinned port {server_port!r}")
    if not isinstance(cloud_allowed, dict) or not cloud_allowed or any(v is not False for v in cloud_allowed.values()):
        out.append(f"cloud_allowed is not False on every role router: {cloud_allowed!r}")
    return out


def _check_semantic(row: Mapping[str, Any], pins: Mapping[str, Any]) -> list[str]:
    """The realized-state stamps from prereq 4: per process, bound to THIS session, healthy, with no degraded
    call (rounds 4–7)."""
    stamps = _evidence(row).get(SEMANTIC_STAMPS_KEY)
    if not isinstance(stamps, dict):
        return [f"no {SEMANTIC_STAMPS_KEY} stamp (prereq 4)"]
    out = []
    pinned = pins.get("semantic_models") or {}
    for comp in REQUIRED_SEMANTIC:
        if comp not in stamps:
            out.append(f"semantic stamp {comp!r} missing")
        if not pinned.get(comp):
            out.append(f"no pinned {comp!r} model")
    for comp, stamp in sorted(stamps.items()):
        if not isinstance(stamp, dict):
            out.append(f"semantic stamp {comp!r} is not an object")
            continue
        if stamp.get("session_id") != row.get("session_id") or not row.get("session_id"):
            out.append(f"semantic stamp {comp!r} is not bound to this session")
        if stamp.get("using_fallback") is not False:
            out.append(f"semantic {comp!r} used a fallback")
        if stamp.get("fallback_calls") != 0 or not _is_int(stamp.get("fallback_calls")):
            out.append(f"semantic {comp!r} had degraded calls: {stamp.get('fallback_calls')!r}")
        if comp in pinned and stamp.get("model_name") != pinned[comp]:
            out.append(f"semantic {comp!r} model {stamp.get('model_name')!r} != pin {pinned[comp]!r}")
    return out


def _check_served_identity(row: Mapping[str, Any], pins: Mapping[str, Any]) -> list[str]:
    ident = _evidence(row).get(SERVED_IDENTITY_KEY)
    pin = pins.get("served_identity")
    if not pin:
        return ["no pinned served-file identity"]
    if ident != pin:
        return [f"served-file identity {ident!r} != pin (OB4 / #1632)"]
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
    out.extend(_check_closed_channels(row, re, pins.data))
    out.extend(_check_semantic(row, pins.data))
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
