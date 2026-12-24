"""B4 launch half: an isolated per-row launch, its recorded spec, and a timeout that leaves no orphan server.

The design and its seven review rounds are in docs/plans/b4_harness_fence_approach.md. This module covers that
note's §Hermetic launch, §What this PR builds item 1, and the §Timeout without an orphan sequence.

It never imports ``maxim``. Which ``maxim`` the sub-sims import is the question
``_provenance.assert_repo_interpreter`` answers. So anything that must run Maxim code, such as the spawn-record
read or the encoder preflight, runs in a child process launched with the row's own frozen kwargs (:func:`probe_in_child`).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: _child_env (#1593)
from _child_env import child_env  # noqa: E402

# Operator variables a row may inherit. Names are matched by pattern, never looked up one by one, so a missing
# LC_* never raises (round 2, item 8). The pins' (name, sha256) equality catches any drift.
PASSTHROUGH_EXACT = ("PATH", "LANG", "HF_HOME")
PASSTHROUGH_PREFIXES = ("LC_", "PYTHON")
# Values that name a user or a machine path. They go to the uncommitted local file only; the row keeps their
# hashes (round 2, item 7).
LOCAL_VALUE_EXACT = ("PATH", "HF_HOME")
LOCAL_VALUE_PREFIXES = ("PYTHON",)
# Fixed overrides every B4 row gets (§Hermetic launch; round 1, item 3; round 2, item 1). NOT
# MAXIM_DISABLE_PEER_CONFIG: lane_backends._apply_lane_config_to_env returns early under it, before it copies
# llm.profile / llm.n_ctx from the pinned config.json, so the server would spawn at the tier's n_ctx while the row
# claimed the pinned config (code review, wire lens, BLOCKING). The hermetic XDG dir holds no peer.yml, and
# MAXIM_ROLE=solo outranks every other role signal, so the variable is not needed.
# MAXIM_DISABLE_IMAGINATION: every B4 arm runs with imagination off (prereg; wiring review S2). The fence requires the
# pins to name it (``_b4_fence.IMAGINATION_OFF``), so the per-row env hash check enforces it.
PINNED_OVERRIDES = MappingProxyType({"MAXIM_ROLE": "solo", "HF_HUB_OFFLINE": "1", "MAXIM_DISABLE_IMAGINATION": "1"})
# Per-row variables: checked structurally against the row's own paths and run id, never pinned by hash (round 1,
# item 1).
PER_ROW_VARS = ("HOME", "XDG_CONFIG_HOME", "MAXIM_DATA_HOME", "MAXIM_HARNESS_RUN_ID")
SUPERVISOR_KILL_VAR = "MAXIM_SUPERVISOR_KILL_S"
# cli_signals ignores K <= 3 (LIBRARY_RESERVE_S), so a grace sized from it would not cover the watchdog (round 5).
MIN_SUPERVISOR_KILL_S = 4
# Grace beyond K: the watchdog fires about 1 s after the cooperative budget (round 4, F1).
GRACE_MARGIN_S = 10
# How long to wait for the pipes to close after SIGKILL before halting the block.
KILL_DRAIN_S = 30
# The only files the per-row config dir holds (§Hermetic launch).
CONFIG_FILES = ("config.json", "profiles.yml")


class LaunchRefused(RuntimeError):
    """The harness will not start a row: an input it needs is missing or unsafe."""


class BlockHalt(RuntimeError):
    """The block must stop. The operator decides what to do next (for example `maxim llm reap`); the harness never
    reaps (§Timeout without an orphan). ``timed_out`` is set when the halting row's child had timed out first."""

    timed_out: bool = False


class SubsimTimeout(RuntimeError):
    """A B4 row's child ran past the sub-sim timeout (B4 prerequisite 7b-2): its own class, so the row's
    ``failure_cause`` tells a timeout from any other failure."""


# A failed B4 row's ``failure_cause`` (prereg Amendment 1 item 16, approach note §14.4): the exception's class name,
# from this closed set; any other class is ``UNCLASSIFIED_CAUSE`` (a harness bug to read in the log, never a new value).
UNCLASSIFIED_CAUSE = "Unclassified"
FAILURE_CAUSES = ("SubsimTimeout", "SimRunFailed", "OwnReportError", "BlockHalt", "LaunchRefused", UNCLASSIFIED_CAUSE)


def failure_cause(exc: BaseException) -> str:
    """``exc``'s class name when it is in :data:`FAILURE_CAUSES`, else :data:`UNCLASSIFIED_CAUSE`. A halt raised after
    the row's child timed out is the timeout's: the timeout ended the session, and the halt only stops the block."""
    if isinstance(exc, BlockHalt) and exc.timed_out:
        return "SubsimTimeout"
    name = type(exc).__name__
    return name if name in FAILURE_CAUSES else UNCLASSIFIED_CAUSE


# The 28-day limit (prereg Amendment 1 item 10, owner decision 17): a fire must finish and be analyzed within 28 days
# of its first ledger push, and each launch refuses a plan whose estimate exceeds it. Not ``_evidence_b4.WINDOW_MAX_S``
# (the activity read's window, §14.6 step 3), which happens to be 28 days too: two rules, two constants.
FIRE_LIMIT_S = 28 * 86_400
# The pilot measures nothing before itself, so its per-session time is this stated upper bound (item 10), and the
# pilot launch refuses a session that could run past it: the sub-sim timeout plus the kill grace (``grace_for``).
PILOT_SESSION_BOUND_S = 7_200


def fire_estimate_s(per_session_s: float, sessions: int) -> float:
    """Item 10's estimate: ``max(per-session sim time) × sessions × 2 + 2 days``."""
    return per_session_s * sessions * 2 + 2 * 86_400


def _passthrough(name: str) -> bool:
    return name in PASSTHROUGH_EXACT or name.startswith(PASSTHROUGH_PREFIXES)


def _local_value(name: str) -> bool:
    return name in LOCAL_VALUE_EXACT or name.startswith(LOCAL_VALUE_PREFIXES)


LAUNCH_SUFFIX = "_launch"


def launch_root_for(data_home: Path) -> Path:
    """A row's launch dir is its data home's sibling, ``<data_home>_launch``. The fence checks the same layout."""
    return data_home.with_name(data_home.name + LAUNCH_SUFFIX)


@dataclass(frozen=True)
class RowDirs:
    """One row's isolated directories: ``home``, ``xdg`` and ``cwd`` sit inside ``root``; ``data_home`` is
    ``root``'s sibling (``launch_root_for``), so the stores digest never covers the launch dirs.

    Not persisted and never crosses a wire: it is a harness-local value, so CC3 does not apply."""

    root: Path
    home: Path
    xdg: Path
    config_dir: Path
    cwd: Path
    data_home: Path


def prepare_row(root: Path, *, data_home: Path, pinned_config_dir: Path) -> RowDirs:
    """Make one row's HOME, XDG config dir and empty cwd, and copy in the pinned config files.

    The dirs are per ROW, not per block, so nothing a child writes into its HOME or config dir reaches a later row
    (round 2, item 2). ``root`` must not exist yet: a re-used row dir could carry a previous child's writes.
    """
    if root.exists():
        raise LaunchRefused(f"row dir {root} already exists; a row's launch dirs are never re-used")
    rows = RowDirs(
        root=root,
        home=root / "home",
        xdg=root / "xdg",
        config_dir=root / "xdg" / "maxim",
        cwd=root / "cwd",
        data_home=data_home,
    )
    for d in (rows.home, rows.config_dir, rows.cwd):
        d.mkdir(parents=True)
    for name in CONFIG_FILES:
        src = pinned_config_dir / name
        if not src.is_file():
            raise LaunchRefused(f"pinned config file {src} is missing")
        shutil.copyfile(src, rows.config_dir / name)
    return rows


def hermetic_env(
    environ: Mapping[str, str],
    rows: RowDirs,
    *,
    run_id: str,
    supervisor_kill_s: int,
    arm_env: Mapping[str, str],
) -> dict[str, str]:
    """The child's env, built from an allowlist instead of the operator's whole environment (round 1, item 1).

    Only PASSTHROUGH names come from ``environ``. Everything else is set here. ``HF_HOME`` is required, because a
    hermetic HOME would otherwise move the HF cache and the encoder would fall back silently (round 2, item 1).
    """
    if not environ.get("HF_HOME"):
        raise LaunchRefused("HF_HOME is not set: a B4 row reads its encoder weights from the operator's pinned cache")
    if supervisor_kill_s < MIN_SUPERVISOR_KILL_S:
        raise LaunchRefused(
            f"{SUPERVISOR_KILL_VAR}={supervisor_kill_s} is ignored by cli_signals below {MIN_SUPERVISOR_KILL_S}"
        )
    clash = sorted(set(arm_env) & (set(PER_ROW_VARS) | set(PINNED_OVERRIDES) | {SUPERVISOR_KILL_VAR}))
    if clash:
        raise LaunchRefused(f"arm env may not set harness-owned variables: {clash}")
    subset = {k: v for k, v in environ.items() if _passthrough(k)}
    overrides = {
        **PINNED_OVERRIDES,
        "HOME": str(rows.home),
        "XDG_CONFIG_HOME": str(rows.xdg),
        "MAXIM_DATA_HOME": str(rows.data_home),
        "MAXIM_HARNESS_RUN_ID": run_id,
        SUPERVISOR_KILL_VAR: str(supervisor_kill_s),
        **arm_env,
    }
    return child_env(subset, **overrides)


def launch_kwargs(env: Mapping[str, str], cwd: Path) -> Mapping[str, Any]:
    """The ONE kwargs object a row's child is launched with. The spec is read from it, so it cannot claim a stdin
    or env the child did not get (round 1, item 8)."""
    return MappingProxyType({"env": dict(env), "cwd": str(cwd), "stdin": subprocess.DEVNULL})


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str | None:
    """sha256 of a file's bytes, or None when it is absent (absence is recorded, never guessed)."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _rel(path: str | Path, workdir: Path) -> str:
    """``path`` relative to ``workdir``. A path outside it is recorded as ``outside:<sha256>``, never as the
    absolute path, so no machine path reaches a row; the fence never accepts that form for a row path."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(workdir.resolve()))
    except ValueError:
        return "outside:" + _sha256_text(str(p.resolve()))


def launch_spec(
    cmd: Sequence[str],
    kwargs: Mapping[str, Any],
    rows: RowDirs,
    *,
    workdir: Path,
    slots: Mapping[str, str],
    interpreter: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(spec, local)``. ``spec`` goes into the row; ``local`` goes to the uncommitted local file.

    - argv: a template in which each slot value (goal, resume session, seed) is replaced by ``{name}``, plus the
      slot values;
    - paths: relative to ``workdir`` (round 1, item 10);
    - env: every name mapped to sha256(value), with the values that name a user or machine path in ``local`` only.
    """
    argv_template = [Path(cmd[0]).name, *cmd[1:]]
    for flag, slot in (("--sim", "goal"), ("--resume-sim", "resume_session"), ("--seed", "seed")):
        # By position, after its flag, so a slot value that equals another token never templates that token.
        if slot in slots and flag in argv_template[:-1]:
            i = argv_template.index(flag) + 1
            if argv_template[i] != slots[slot]:
                raise ValueError(f"slot {slot!r} is not the value after {flag}")
            argv_template[i] = "{" + slot + "}"
    env = kwargs["env"]
    binary = Path(cmd[0])
    spec = {
        "argv": argv_template,
        "argv_slots": dict(slots),
        "binary_sha256": file_sha256(binary) if binary.is_absolute() else None,
        "interpreter_sha256": file_sha256(Path(interpreter)) if interpreter else None,
        "cwd": _rel(kwargs["cwd"], workdir),
        "stdin": "DEVNULL" if kwargs.get("stdin") is subprocess.DEVNULL else repr(kwargs.get("stdin")),
        "env": {name: _sha256_text(env[name]) for name in sorted(env)},
        "per_row": {
            name: _rel(env[name], workdir) if name != "MAXIM_HARNESS_RUN_ID" else env[name]
            for name in PER_ROW_VARS
            if name in env
        },
        "config_files": {name: file_sha256(rows.config_dir / name) for name in CONFIG_FILES},
        "config_dir": _rel(rows.config_dir, workdir),
        "data_home": _rel(rows.data_home, workdir),
    }
    local = {
        "workdir": str(workdir.resolve()),
        "binary": cmd[0],
        "interpreter": interpreter,
        "env_values": {name: env[name] for name in sorted(env) if _local_value(name)},
    }
    return spec, local


@dataclass(frozen=True)
class ChildOutcome:
    """How one child ended. Harness-local; never persisted as a dataclass (CC3 does not apply)."""

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    escalated_to_kill: bool


def run_child(cmd: Sequence[str], kwargs: Mapping[str, Any], *, timeout_s: float, grace_s: float) -> ChildOutcome:
    """Run the child, and on timeout stop it the way its own supervisor contract expects.

    ``subprocess.run(timeout=)`` SIGKILLs the CLI, so ``atexit`` never runs and a server it spawned in its own
    session survives. Instead (round 3, round 4 F1):

    1. send SIGINT, so ``cli_signals`` starts its cooperative stop and the server is reaped by teardown or
       ``atexit`` (or the watchdog's group kill);
    2. wait ``grace_s``, sized above ``MAXIM_SUPERVISOR_KILL_S``;
    3. only then SIGKILL.
    """
    proc = subprocess.Popen(
        list(cmd),
        env=child_env(kwargs["env"]),  # idempotent on the hermetic env, so the child gets exactly the recorded env
        cwd=kwargs.get("cwd"),
        stdin=kwargs.get("stdin"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return ChildOutcome(proc.returncode, out, err, timed_out=False, escalated_to_kill=False)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
    try:
        out, err = proc.communicate(timeout=grace_s)
        return ChildOutcome(proc.returncode, out, err, timed_out=True, escalated_to_kill=False)
    except subprocess.TimeoutExpired:
        proc.kill()
    try:
        out, err = proc.communicate(timeout=KILL_DRAIN_S)
    except subprocess.TimeoutExpired as exc:
        # A grandchild still holds the pipes: halting beats hanging the harness. Only a timed-out child gets here,
        # so the halt carries ``timed_out`` and the row's cause stays ``SubsimTimeout``.
        halt = BlockHalt(
            f"the row's child (pid {proc.pid}) was killed after its grace, but its output pipes stayed open "
            f"{KILL_DRAIN_S}s: a grandchild (a sim or a server it spawned) still holds them. It was reparented "
            "away from the child, so find it by `lsof` on the pipes, and decide whether to stop it (a server: `maxim llm reap`)."
        )
        halt.timed_out = True
        raise halt from exc
    return ChildOutcome(proc.returncode, out, err, timed_out=True, escalated_to_kill=True)


def grace_for(supervisor_kill_s: int) -> int:
    return supervisor_kill_s + GRACE_MARGIN_S


def probe_in_child(interpreter: str, kwargs: Mapping[str, Any], code: str, *, timeout_s: float = 300) -> dict[str, Any]:
    """Run ``code`` under the row's interpreter with the row's own frozen kwargs, and parse the JSON object it
    prints on its last stdout line. The harness's own HOME and HF vars must not decide the answer (round 3, NIT 2).
    A probe that fails to answer raises :class:`BlockHalt`: an unanswered safety question halts the block."""
    try:
        proc = subprocess.run(
            [interpreter, "-c", code],
            env=child_env(kwargs["env"]),
            cwd=kwargs.get("cwd"),
            stdin=kwargs.get("stdin"),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BlockHalt(f"probe timed out after {timeout_s}s") from exc
    lines = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not lines:
        raise BlockHalt(f"probe exited {proc.returncode}: {proc.stderr.strip()[-800:]}")
    try:
        answer = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise BlockHalt(f"probe printed no JSON answer: {lines[-1][:200]!r}") from exc
    if not isinstance(answer, dict):
        raise BlockHalt(f"probe answer is not an object: {answer!r}")
    return answer


# Read-only questions about the server port, asked in the child's interpreter. It never calls kill_recorded: that
# has one sanctioned caller, the TTY-gated CLI, and agents never reap.
_SERVER_STATE_PROBE = r"""
import json, socket
from maxim.runtime import llm_spawn_record as r
from maxim.utils import paths
port = int({port!r})
pids = {pids!r}
out = {{"record_dir": None, "alive": None, "mismatched": None, "untrusted": None, "port_bound": None, "pids": {{}}}}
d = paths.llm_spawn_record_dir()
out["record_dir"] = None if d is None else str(d)
try:
    alive, mismatched, _stale = r.classify_records(r.read_records(port), port)
    out["alive"] = len(alive)
    out["mismatched"] = len(mismatched)
    out["untrusted"] = False
except r.RecordsNotTrusted:
    out["untrusted"] = True
s = socket.socket()
s.settimeout(2)
try:
    out["port_bound"] = s.connect_ex(("127.0.0.1", port)) == 0
finally:
    s.close()
for pid, start, boot in pids:
    try:
        ident = r.process_identity(int(pid))
    except OSError:
        out["pids"][str(pid)] = "unknown"
        continue
    if ident is None:
        out["pids"][str(pid)] = "gone"
    elif str(ident.start_time) == str(start) and (boot is None or ident.boot_id == boot):
        out["pids"][str(pid)] = "alive"
    else:
        out["pids"][str(pid)] = "gone"
print(json.dumps(out))
"""


def server_halt_reasons(state: Mapping[str, Any], *, expect_pids: bool) -> list[str]:
    """Why the block must halt, from one server-state probe answer (rounds 4–7). Empty means it may continue.

    ``expect_pids`` is True after a row ran: then a missing pid is itself a halt (the run wrote no report, or the
    report named no pid; round 7)."""
    reasons = []
    if state.get("record_dir") is None:
        reasons.append("no spawn-record dir: a spawned server would leave no record")
    if state.get("untrusted") is not False:
        reasons.append("spawn records not trusted or unread")
    if state.get("alive") or state.get("mismatched"):
        reasons.append(f"spawn records not dead: alive={state.get('alive')} mismatched={state.get('mismatched')}")
    if state.get("port_bound") is not False:
        reasons.append("server port still bound (or unreadable)")
    pids = state.get("pids") or {}
    if expect_pids and not pids:
        reasons.append("the row named no server pid (no report, or no pid in llm_endpoints)")
    for pid, verdict in sorted(pids.items()):
        if verdict != "gone":
            reasons.append(f"server pid {pid} is {verdict}")
    return reasons


def server_pids_from_report(report: Mapping[str, Any] | None) -> list[tuple[Any, Any, Any]] | None:
    """``(pid, pid_start_time, pid_boot_id)`` for each endpoint the run spawned, from its report. None when the
    report or its pids are missing, or when any spawned endpoint lacks a pid or identity (each one is a halt)."""
    if not report:
        return None
    channels = ((report.get("provenance") or {}).get("run_evidence") or {}).get("channels") or {}
    endpoints = channels.get("llm_endpoints")
    if not isinstance(endpoints, list):
        return None
    out = []
    for ep in endpoints:
        if not isinstance(ep, dict) or ep.get("spawned_by_run") is not True:
            continue
        pid, start, boot = ep.get("pid"), ep.get("pid_start_time"), ep.get("pid_boot_id")
        if not isinstance(pid, int) or isinstance(pid, bool) or start is None:
            return None
        if boot is None and sys.platform.startswith("linux"):
            return None  # on Linux the start time is ticks since boot, so the boot id is part of the identity
        out.append((pid, start, boot))
    return out or None


def server_state(
    interpreter: str, kwargs: Mapping[str, Any], *, port: int, pids: list[tuple[Any, Any, Any]]
) -> dict[str, Any]:
    return probe_in_child(interpreter, kwargs, _SERVER_STATE_PROBE.format(port=port, pids=list(pids)))


_MAXIM_FILE_PROBE = "import json, maxim; print(json.dumps({'file': maxim.__file__}))"


def maxim_file_in_child(interpreter: str, kwargs: Mapping[str, Any]) -> str | None:
    """``maxim.__file__`` as the row's own child resolves it, with the row's HOME and cwd. The harness's
    ``assert_repo_interpreter`` answers this for the operator's env, which a hermetic row does not use (code review:
    architecture 4, wire 3)."""
    value = probe_in_child(interpreter, kwargs, _MAXIM_FILE_PROBE).get("file")
    return value if isinstance(value, str) else None


_ENCODER_PROBE = r"""
import json
from maxim.similarity.encoder import _get_encoder, loaded_model_identity, require_semantic_encoder
out = {{}}
for name in {models!r}:
    try:
        require_semantic_encoder(name, context="b4 preflight")
        loaded, revision = loaded_model_identity(_get_encoder(name))
        out[name] = {{"ok": True, "model_name": loaded, "model_revision": revision}}
    except Exception as exc:  # the answer IS the failure: reported, never swallowed
        out[name] = {{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}
print(json.dumps(out))
"""


_TURN_PROBE = r"""
import inspect, json
from maxim.runtime.config_loader import resolve_setting
from maxim.simulation.bridge import SimulationBridge
value, source = resolve_setting("sim.aut_turn_timeout_s")
wait, wait_source = resolve_setting("sim.aut_turn_wait_for_park")
settle = inspect.signature(SimulationBridge.__init__).parameters["settle_s"].default
print(json.dumps({"timeout_s": value, "source": source, "settle_s": settle, "wait_for_park": [wait, wait_source]}))
"""


def turn_preflight(interpreter: str, kwargs: Mapping[str, Any], pin: Mapping[str, Any]) -> list[str]:
    """Ask a child with a row's own env what the AUT turn will use: the resolved ``sim.aut_turn_timeout_s`` and its
    source (the pinned config.json copied into the row's XDG dir), and the bridge's settle window (B4 prereq 4, §2).
    A mismatch would surface only at the row fence after the attempts were spent, so it halts the block here (code
    review, wire SHOULD-FIX). The resolver clamps to [5, 1800], so the pins loader refuses a pin outside it."""
    got = probe_in_child(interpreter, kwargs, _TURN_PROBE)
    out = []
    if got.get("source") != "config" or got.get("timeout_s") != pin.get("timeout_s"):
        out.append(
            f"aut turn timeout resolves to {got.get('timeout_s')!r} from {got.get('source')!r}, "
            f"not the pinned {pin.get('timeout_s')!r} from 'config'"
        )
    if got.get("wait_for_park") != [True, "config"]:
        out.append(f"sim.aut_turn_wait_for_park resolves to {got.get('wait_for_park')!r}, not [True, 'config']")
    if got.get("settle_s") != pin.get("settle_s"):
        out.append(f"the bridge's settle window is {got.get('settle_s')!r}, not the pinned {pin.get('settle_s')!r}")
    return out


def encoder_preflight(
    interpreter: str, kwargs: Mapping[str, Any], *, component_index: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Load each pinned ``component_index`` model, in a child with the row's kwargs, through the loader
    ``ComponentIndex`` itself uses (``similarity/encoder.py::_get_encoder``, via ``require_semantic_encoder``), and
    check the snapshot that loaded against the pin (B4 prereq 4, §1). Returns the failures; any failure halts the
    block, because the run's fallback would be silent.

    Semantic similarity (``similarity/semantic.py``) is never probed: the shipped AUT builds none, the pins refuse a
    neural EC, and its loader is a singleton that ignores the name after the first load, so a probe of a second name
    would pass against whatever loaded first (prereq 4 fixed that hole by removing the probe, not by trusting it).
    """
    if not component_index:
        return ["no pinned component_index model to preflight"]
    names = sorted({str(spec["model_name"]) for spec in component_index})
    answer = probe_in_child(interpreter, kwargs, _ENCODER_PROBE.format(models=names))
    failures = []
    for spec in component_index:
        name = str(spec["model_name"])
        got = answer.get(name)
        if not isinstance(got, dict):
            failures.append(f"component_index {name}: not answered")
        elif got.get("ok") is not True:
            failures.append(f"component_index {name}: {got.get('error')}")
        elif got.get("model_name") != name:
            # The stamp's name is the loaded object's (``sentence-transformers/<model>``), so a pin in another form
            # would pass this probe and then fail every row (code review, wire SHOULD-FIX).
            failures.append(f"component_index {name}: loaded {got.get('model_name')!r}, not the pinned name")
        elif got.get("model_revision") != spec["model_revision"]:
            failures.append(
                f"component_index {name}: loaded snapshot {got.get('model_revision')!r} != pin {spec['model_revision']!r}"
            )
    return failures
