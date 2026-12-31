#!/usr/bin/env python3
"""The O19 re-run harness: ONE attempt of an Exp 10 (T1-1), Exp 09 (T3-9), Exp 63 or Exp 63b (T1-16) campaign per
invocation.

Pre-registrations (this harness runs them and nothing else; the protocol constants and the campaign table live in
``o19_verdict.py`` so the verdict binds what was run as well as how it was judged). ``--exp`` names a CAMPAIGN:
  docs/experiments/protocols/exp10_rerun_2026-10-02_preregistration.md   (--exp 10c2; campaign "10" is closed)
  docs/experiments/protocols/exp09_rerun_2026-09-30_preregistration.md   (--exp 09)
  docs/experiments/exp63_carried_recall_prereg.md                        (--exp 63)
  docs/experiments/exp63b_carried_recall_prereg.md                       (--exp 63b)
  docs/experiments/exp09b_narrative_reflexes_prereg.md                   (--exp 09b)

    python scripts/o19_rerun.py preflight --exp 10c2    # every refusal below + a dry-run marker push; spawns nothing
    python scripts/o19_rerun.py --exp 10c2 --write-experiment-results     # one attempt (`run` is the default)
    python scripts/o19_rerun.py run --exp 10 --mock     # offline end to end: fabricated sims, a temp rows file
    python scripts/o19_rerun.py smoke --exp 63b         # Exp 63b's instrument check (M26): real sims, no marker

An attempt, in order:
  1. Refusals, none of which is an attempt: the interpreter's ``maxim`` is not this repo's (3); the tree is dirty
     (3); HEAD is not on ``origin/main``'s history (2); the rows file is not ``origin/main``'s, or main's history of
     it is not append-only (2); it would mix code trees — keep the rig at the first attempt's commit (2); it already
     holds a complete attempt, or 3 attempts are declared (2); the campaign is closed, or a successor's predecessor
     has no pinned ABORT closure verdict on main before now (2); a campaign key outside ``PRE_1079_KEYS`` whose
     earlier attempt leaked a FAILED gate into its committed phases, or left a start marker with no rows (2, #1079:
     ``check_within_campaign``); the model config does not resolve to the prereg's
     (2); something already listens on the sim's port (2); another harness holds the lock (2); a git step fails (2);
     Exp 63 and 63b: ``memory.strategy`` does not resolve to ``access_based`` in the attempt's fresh data home (2; the
     value read is stamped as ``memory_strategy`` in every row, C4'); the host identity the attempt would record
     (the row stamp, the heartbeat's network record) is not reduced to a short name and a private address (2, #1166).
  2. The start marker: an annotated tag ``refs/tags/o19/<campaign>/attempt-<k>-<run_id>`` on HEAD, pushed to ``origin``.
     A failed push is a refusal, not an attempt. From here on the attempt counts, whatever happens: every phase
     that starts writes a row, an interrupted one too.
  3. Each phase from ONE fresh ``MAXIM_DATA_HOME`` (models symlinked, no ``active_llm_model`` state, so the
     configured profile decides). The sim's environment is the operator's minus every ``MAXIM_*`` key, plus the
     harness's and the protocol's own (recorded exactly). While the sim runs, the harness reads the served model
     from the sim's port (``/v1/models``, with the key the sim itself uses) every 30 s, the first read once the port
     accepts a connection (#1616). The sim's own report is
     found by run id (``spawn_evidence``); the session directory and its run log are copied into the data dir,
     the files hashed (uncompressed) into the row; the row says ``failed`` when the complete-attempt condition
     (C1–C4, ``o19_verdict.complete_problems``) does not hold, and later phases do not run. A source file that
     carries the host's full hostname is copied NOT AT ALL (#1166): the row is ``failed`` with that reason and no
     ``files``, so committed bytes are always the rig's. The row's ``hostname`` is the machine's short name.
  4. Phase 1 is copied the moment it ends and re-hashed before phase 3 resumes it.
The operator then commits the rows and copies to ``main`` (a merge-committed data PR) before any next attempt, and
leaves the rig at this attempt's commit.

Exits: 0 the attempt is complete; 1 the attempt aborted (recorded); 2 refused; 3 provenance/dirty tree.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import ipaddress
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
REPO_ROOT = SCRIPTS_DIR.parent

import _provenance  # noqa: E402
import o19_verdict as v  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: _child_env (#1593)
from _child_env import child_env  # noqa: E402

HARNESS = "o19_rerun"
POLL_S = 5.0
SERVED_EVERY_S = 30.0
TERM_GRACE_S = 120.0
EXCEPTIONS = "docs/experiments/evidence_exceptions.json"  # lint_evidence_gate.EXCEPTIONS; a test pins the two equal


class Refused(Exception):
    """A refusal before the start marker: not an attempt (exit 2)."""


# ── the sim's environment ────────────────────────────────────────────────────────────────────────────────


def base_env() -> tuple[dict[str, str], list[str]]:
    """The operator's environment minus every ``MAXIM_*`` key, and the keys dropped (recorded in the row)."""
    dropped = sorted(k for k in os.environ if k.startswith("MAXIM_"))
    return child_env({k: val for k, val in os.environ.items() if not k.startswith("MAXIM_")}), dropped


# Per-run values the harness itself sets: present on every sim, recorded by presence (their values are run-local).
RUN_LOCAL_KEYS = ("MAXIM_DATA_HOME", "MAXIM_HARNESS_RUN_ID", "MAXIM_LOG_FILE")


def recorded_env(env: dict[str, str]) -> dict[str, str]:
    """The ``MAXIM_*`` environment actually handed to the sim, as C4 reads it: every key but the run-local three,
    which must all be present (a missing one is recorded as such, so C4 sees it)."""
    out = {k: val for k, val in env.items() if k.startswith("MAXIM_") and k not in RUN_LOCAL_KEYS}
    missing = [k for k in RUN_LOCAL_KEYS if not env.get(k)]
    if missing:
        out["_missing_run_local"] = ",".join(missing)
    return out


def sim_environment(exp: str, index: int, *, home: Path, run_id: str, run_log: Path) -> dict[str, str]:
    env, _dropped = base_env()
    env["MAXIM_DATA_HOME"] = str(home)
    env["MAXIM_HARNESS_RUN_ID"] = run_id
    env["MAXIM_LOG_FILE"] = str(run_log)
    env.update(v.expected_env(exp, index))
    return env


# ── refusals before the marker ───────────────────────────────────────────────────────────────────────────


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def attempt_complete(exp: str, rows: list[dict]) -> bool:
    """The harness's own reading: every phase row ``ok`` (the verdict re-decides from the committed bytes)."""
    oks = [r for r in rows if r.get("record_kind") == "harness_row" and r.get("status") == "ok"]
    return len(oks) == len(v.PROTOCOL[exp]["phases"])


def check_on_main(rows_file: Path) -> None:
    """HEAD is on ``origin/main``'s history, and the rows file on disk is ``origin/main``'s, reached append-only."""
    # The refspec is explicit: a clone whose config does not map main (a single-branch clone of another branch) would
    # fetch it into FETCH_HEAD only, and every read of origin/main below and in check_campaign would be stale (#1173).
    v._git("fetch", "--quiet", "origin", "+refs/heads/main:refs/remotes/origin/main")
    head = v._git("rev-parse", "HEAD").strip()
    if not v._is_ancestor(head, "origin/main"):
        raise Refused(f"HEAD {head} is not on origin/main: run from merged code (the rig stays on a main commit)")
    rel = rows_file.resolve().relative_to(REPO_ROOT).as_posix()
    history = v.rows_history(rel)
    on_disk = rows_file.read_bytes() if rows_file.is_file() else None
    if on_disk is None and not history:
        return
    problems = v.history_problems([data for _s, _w, data in history], on_disk or b"")
    if problems:
        raise Refused(
            f"{rel}: " + "; ".join(problems) + " — commit the last attempt to main (a data PR) first; if it is on "
            f"main but not here (the rig stays at its commit), restore it: git show origin/main:{rel} > {rel}"
        )


def _probe_environment(exp: str, *, home: Path, run_id: str) -> dict[str, str]:
    """The environment the FIRST phase's sim gets (``sim_environment``), so a probe resolves exactly what the sim will
    (#1031): the harness keys, the phase keys, the run id and a log file under the attempt's home."""
    return sim_environment(exp, 0, home=home, run_id=run_id, run_log=home / "probe.log")


def run_probe(probe: str, env: dict[str, str], label: str) -> dict:
    """Run a preflight probe under ``env``; its last stdout line is a JSON object. Every way it can fail (a non-zero
    exit, a timeout, no output, not JSON, not an object) is a refusal, never a crash (E2)."""
    try:
        out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise Refused(f"{label} probe timed out after {exc.timeout}s") from exc
    if out.returncode != 0:
        raise Refused(f"{label} probe failed: {out.stderr.strip()[-400:]}")
    lines = (out.stdout or "").strip().splitlines()
    try:
        got = json.loads(lines[-1]) if lines else None
    except ValueError:
        got = None
    if not isinstance(got, dict):
        raise Refused(f"{label} probe printed no JSON object: {(out.stdout or '')[-200:]!r}")
    return got


def check_model_config(home: Path, exp: str, *, run_id: str = "probe") -> dict:
    """The profile and context the sims will resolve, read by THIS repo's maxim under the sims' environment."""
    # The sim's own startup order (cli.main): role detection, then the C7a cloud auto-detect, which may switch a
    # solo run with a cloud key to a cloud profile through the environment — only then the setting resolution.
    probe = (
        "import json, logging\n"
        "from maxim.runtime.role import detect_and_apply_role\n"
        "detect_and_apply_role(json.loads(%r))\n"
        "from maxim.cli_utils import configure_cloud_solo_auto_detect\n"
        "configure_cloud_solo_auto_detect(logging.getLogger('o19'))\n"
        "from maxim.runtime.config_loader import resolve_setting\n"
        "from maxim.models.language.config import load_llm_config\n"
        "p, ps = resolve_setting('llm.profile')\n"
        "n, ns = resolve_setting('llm.n_ctx')\n"
        "cfg = load_llm_config(profile_override=p) if p else None\n"
        "print(json.dumps({'profile': p, 'profile_source': ps, 'n_ctx': n, 'n_ctx_source': ns,"
        " 'stamped_profile': getattr(cfg, 'profile', None), 'model_path': getattr(cfg, 'model_path', None)}))\n"
    ) % json.dumps(v.phase_argv(exp, 0, None))
    env = _probe_environment(exp, home=home, run_id=run_id)
    got = run_probe(probe, env, "model config")
    problems = []
    if got.get("profile") != v.MODEL_PROFILE or got.get("profile_source") != "config":
        problems.append(f"llm.profile resolves to {got.get('profile')!r} from {got.get('profile_source')!r}")
    if got.get("stamped_profile") != v.MODEL_PROFILE_STAMPED:
        problems.append(f"the profile normalizes to {got.get('stamped_profile')!r}")
    if got.get("n_ctx") != v.N_CTX or got.get("n_ctx_source") != "config":
        problems.append(f"llm.n_ctx resolves to {got.get('n_ctx')!r} from {got.get('n_ctx_source')!r}")
    path = got.get("model_path") or ""
    if Path(path).name != v.MODEL_GGUF or not Path(path).is_file():
        problems.append(f"the profile's GGUF is {path!r}")
    if problems:
        raise Refused(
            "the model is not the prereg's (`maxim config set llm.profile mistral-7b`, "
            "`maxim config set llm.n_ctx 8192`): " + "; ".join(problems)
        )
    return got


def check_memory_strategy(home: Path, exp: str, *, run_id: str = "probe") -> str:
    """Exp 63's C4': the retention model the sims will run, read by THIS repo's maxim through its own resolver
    (``config_loader.resolve_memory_strategy``) in the attempt's fresh data home, under the sims' environment (every
    operator ``MAXIM_*`` key dropped). Run before the marker: a failed import or read is a refusal, not an attempt."""
    probe = (
        "import json\n"
        "from maxim.runtime.config_loader import resolve_memory_strategy\n"
        "print(json.dumps({'memory_strategy': resolve_memory_strategy()}))\n"
    )
    env = _probe_environment(exp, home=home, run_id=run_id)
    strategy = run_probe(probe, env, "memory strategy").get("memory_strategy")
    if strategy != v.EXP63_MEMORY_STRATEGY:
        raise Refused(f"memory.strategy resolves to {strategy!r}, not {v.EXP63_MEMORY_STRATEGY!r} (C4')")
    return strategy


def check_port_free(port: int) -> None:
    """The sim must start its own server at the configured n_ctx: one already answering would be reused, with a
    context the run cannot know (a quiet box)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise Refused(f"something already listens on 127.0.0.1:{port}: stop it (the box must be quiet)")


def remote_markers(exp: str) -> dict[str, dict]:
    out = v._git("ls-remote", "--tags", "origin", f"{v.MARKER_NAMESPACE}/{exp}/*")
    try:
        return v.parse_markers(exp, out)
    except v.Refusal as exc:
        raise Refused(f"the start markers on origin are not well formed: {exc}") from exc


def marker_ref(exp: str, k: int, run_id: str) -> str:
    return f"{v.MARKER_NAMESPACE}/{exp}/attempt-{k}-{run_id}"


def _marker_landed(ref: str) -> bool | None:
    """Whether ``ref`` is on origin: True / False, or None when origin cannot be asked."""
    out = subprocess.run(["git", "ls-remote", "--tags", "origin", ref], cwd=REPO_ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        return None
    return bool(out.stdout.strip())


def push_marker(exp: str, k: int, run_id: str, *, dry_run: bool) -> str:
    """The start marker: an annotated (unsigned) tag on HEAD, pushed. ``dry_run`` pushes a scratch name with
    ``--dry-run`` (credentials and remote reachable; a dry run does not exercise the ruleset)."""
    if dry_run:
        ref = f"{v.MARKER_NAMESPACE}/preflight/{run_id}"
        out = subprocess.run(
            ["git", "push", "--dry-run", "origin", f"HEAD:{ref}"], cwd=REPO_ROOT, capture_output=True, text=True
        )
        if out.returncode != 0:
            raise Refused(f"dry-run marker push failed: {out.stderr.strip()[-400:]}")
        return ref
    ref = marker_ref(exp, k, run_id)
    name = ref[len("refs/tags/") :]
    tag = subprocess.run(
        ["git", "-c", "tag.gpgSign=false", "tag", "-a", name, "-m", f"O19 Exp {exp} attempt {k} ({run_id})", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if tag.returncode != 0:
        raise Refused(f"could not create the marker tag (not an attempt): {tag.stderr.strip()[-400:]}")
    out = subprocess.run(["git", "push", "origin", ref], cwd=REPO_ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        # A push can land and still report a failure (a connection lost after the remote took it), so ask origin: a
        # marker there declares the attempt, and calling it "not an attempt" would leave a rowless marker behind.
        landed = _marker_landed(ref)
        if landed is None:
            raise MarkerUnknown(
                f"marker push failed and origin could not be asked whether {ref} landed (check: git ls-remote --tags "
                f"origin {ref}): {out.stderr.strip()[-400:]}"
            )
        if not landed:
            subprocess.run(["git", "tag", "-d", name], cwd=REPO_ROOT, capture_output=True)
            raise Refused(f"marker push failed (not an attempt): {out.stderr.strip()[-400:]}")
        say(f"the marker push reported a failure, but {ref} is on origin: the attempt runs", sys.stderr)
    return ref


def take_lock(exp: str):
    """One harness per experiment on this box: two would race for the same k."""
    handle = (Path(tempfile.gettempdir()) / f"o19-exp{exp}.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise Refused(f"another o19 harness for Exp {exp} is running") from exc
    return handle


# ── one phase ────────────────────────────────────────────────────────────────────────────────────────────


# llama_cpp.server answers /v1/models under the same model lock as a completion, so a read made mid-generation
# waits for it. Campaigns 1-2 read with the backend's 4 s discovery budget and 26 of 36 reads came back null; their
# completions took up to 24 s, and the narrator and the AUT share the server, so a read may wait for two.
SERVED_READ_TIMEOUT = {"connect_s": 2.0, "read_s": 60.0, "pool_s": 60.0}


def check_argv_parses(exp: str) -> None:
    """Every phase's argv parses on this build, BEFORE the marker: a flag the build lacks (e.g. a protocol merged
    ahead of the code it needs) would otherwise end every phase at argparse and cost an attempt."""
    from maxim.cli_parser import _build_parser  # noqa: PLC0415

    for index, phase in enumerate(v.PROTOCOL[exp]["phases"]):
        argv = v.phase_argv(exp, index, "preflight" if phase[3] else None)
        try:
            _build_parser().parse_args(argv)
        except SystemExit as exc:
            raise Refused(
                f"phase {index}'s argv does not parse on this build (argparse's error above): {argv}"
            ) from exc


def check_scripts(exp: str) -> None:
    """Exp 63c, BEFORE the marker: each phase's ``--sim-script`` loads from the repo, hashes to its pinned content
    (``scenario_content_sha256`` over ``load_campaign_turns``' dicts, as the sim's provenance computes it), and its
    texts are ``PROTOCOL``'s literals; and the CLI's own check (``cli.resolve_sim_script``) accepts the phase's argv.
    A missing or edited script then costs no attempt. A no-op for every other experiment."""
    if v.experiment_of(exp) != "63c":
        return
    from maxim.cli import resolve_sim_script  # noqa: PLC0415
    from maxim.cli_parser import _build_parser  # noqa: PLC0415
    from maxim.cli_utils import normalize_args  # noqa: PLC0415
    from maxim.simulation.experiment import load_campaign_turns  # noqa: PLC0415
    from maxim.simulation.serving_provenance import _content_sha256  # noqa: PLC0415

    for index, phase in enumerate(v.PROTOCOL[exp]["phases"]):
        path = REPO_ROOT / v.EXP63C_SCRIPTS[index]
        try:
            turns = load_campaign_turns(str(path), strict=True)
        except (OSError, ValueError) as exc:
            raise Refused(f"phase {index}'s script {v.EXP63C_SCRIPTS[index]} cannot be loaded: {exc}") from exc
        if _content_sha256([turns]) != v.EXP63C_CONTENT_PINS[index]:
            raise Refused(f"phase {index}'s script {v.EXP63C_SCRIPTS[index]} is not the pinned content")
        if tuple(t["text"] for t in turns) != v.EXP63C_LINES[index]:
            raise Refused(f"phase {index}'s script lines are not PROTOCOL's literals")
        argv = v.phase_argv(exp, index, "preflight" if phase[3] else None)
        args = _build_parser().parse_args([str(path) if a == v.EXP63C_SCRIPTS[index] else a for a in argv])
        normalize_args(args)  # writes nothing for this argv (tests/unit/test_cli_sim_script.py pins it)
        _turns, reason = resolve_sim_script(args)
        if reason is not None:
            raise Refused(f"phase {index}'s argv is refused by --sim-script: {reason}")


def check_gguf_identity(exp: str, model_path: str) -> None:
    """Exp 63c and 09b, BEFORE the marker: the configured GGUF's SHA-256 is the campaign's ``gguf_sha256`` (OD-c4:
    pinned and re-read on the rig), so a same-named file with other bytes costs no attempt (S2' would make every one
    incomplete). A no-op for a campaign that pins none."""
    want = v.PROTOCOL[exp].get("gguf_sha256")
    if want is None:
        return
    try:
        sha = hashlib.sha256()
        with open(model_path, "rb") as fh:  # chunked: a 4 GB GGUF, and file_digest needs Python 3.11 (>= 3.10 here)
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                sha.update(chunk)
        digest = sha.hexdigest()
    except OSError as exc:
        raise Refused(f"the configured GGUF {model_path!r} cannot be read: {exc}") from exc
    if digest != want:
        raise Refused(f"the configured GGUF's SHA-256 is {digest}, not the pinned {want}")


def check_chat_format(home: Path, exp: str, model_path: str, *, run_id: str = "probe") -> None:
    """Exp 09b, BEFORE the marker: the sim's server will prompt the model in the format its own file carries, resolved by
    THIS repo's maxim with the profile the sims use, so a setup error costs no attempt. A no-op for every other
    experiment."""
    if v.experiment_of(exp) != "09b":
        return
    probe = (
        "import json\n"
        "from maxim.models.language.config import load_llm_config\n"
        "from maxim.runtime.server_chat_format import resolve_server_chat_format\n"
        "cfg = load_llm_config(profile_override=%r)\n"
        "got = resolve_server_chat_format(%r, cfg.prompt_style)\n"
        "print(json.dumps({'source': got.source, 'name': got.name}))\n"
    ) % (v.MODEL_PROFILE, model_path)
    got = run_probe(probe, _probe_environment(exp, home=home, run_id=run_id), "chat format")
    if got.get("source") not in v.CHAT_FORMAT_FILE_SOURCES:
        raise Refused(f"the server's chat format comes from {got.get('source')!r}, not from the model file")


def check_keying(exp: str) -> None:
    """BEFORE the marker: the judge's port of the content keys equals the keying this interpreter (the sim's, asserted
    above) executes, on the script's lines and words that exercise every convergence step, so a keying drift is caught
    before rig time is spent. A no-op for an experiment whose port is not the shipped keying (Exp 63b's is e841abca's)."""
    if v.experiment_of(exp) != "63c":
        return
    from maxim.memory.text import key_tokens  # noqa: PLC0415

    port = v.keying_of(exp)
    words = [*(line for lines in v.EXP63C_LINES for line in lines), v.EXP10_GOAL_DUNGEON, *KEYING_PROBE_WORDS.split()]
    bad = [w for w in words if port(w) != key_tokens(w)]
    if bad:
        raise Refused(f"the judge's keying port disagrees with this build's key_tokens on {bad[:5]!r}")


# Words whose keys every convergence step decides (#1620): the harness's pre-marker keying probe.
KEYING_PROBE_WORDS = (
    "move moved moving moves stopped stopping pulling pull close closed closing whose issue asking placed taking used "
    "agreed freed passing accessing hidden hid slept hung plan plane hope hop done don't fast-suite 1000 hmmmmmmmmmmmm "
    "settings carried batteries guard's sleeping"
)


# The pre-marker check's rule for a recorded hostname (#1166 S1b). It is deliberately NOT the reducer's rule
# (``system_metrics._ip_encoded``) and is stricter: a name passes only when it is one label of letters, digits,
# ``-`` and ``_``, holds at most two digits in all, and has no 8+ hex digits once separators are dropped. Every
# common reverse-DNS address encoding needs more than two digits (three decimal groups, or a hex run that holds digits) or a long hex
# run (``deadbeef``), so a reducer that regressed to the identity, or to a weaker rule, still cannot pass; the cost is
# that an ordinary name with three or more digits (``mac-mini-2024``) is refused too, before any marker exists, and
# the operator renames the host. ``ip-encoded``, ``unknown`` and names like ``big-mac-mini`` pass.
_RECORDABLE_NAME = re.compile(r"[A-Za-z0-9_-]{1,63}")
_HEX_RUN = re.compile(r"[0-9a-fA-F]{8,}")


def unreduced_hostname(value: object) -> bool:
    """Whether a recorded hostname may still name a network (the rule above :data:`_RECORDABLE_NAME`): a dot, an
    address literal, three or more digits, or a long hex run. Stated here, NOT read from the reducer it checks."""
    if not isinstance(value, str) or not _RECORDABLE_NAME.fullmatch(value):
        return True
    return sum(c.isdigit() for c in value) > 2 or bool(_HEX_RUN.search(re.sub(r"[-_]", "", value)))


# Kept verbatim in a recorded ``network.local_ip``, restated here rather than read from ``recordable_ip`` (the
# producer this checks): RFC 1918, IPv6 ULA, loopback, link-local.
_PRIVATE_NETS = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


def recorded_ip_is_private(value: object) -> bool:
    """Whether a recorded ``network.local_ip`` discloses no public address: a private, loopback or link-local address,
    or one of the reducer's tokens (``unknown``, ``non-private``)."""
    if not isinstance(value, str):
        return False
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return value in ("unknown", "non-private")
    return ip.is_loopback or ip.is_link_local or any(ip in net for net in _PRIVATE_NETS)


def check_host_identity() -> None:
    """#1166 S2(b): the host identity this attempt would record is reduced, checked before the marker so a regressed
    reducer is a refusal, not an aborted attempt. Both producers' values, read through this interpreter's ``maxim``
    (the sims run the same one): the row stamp and the heartbeat's ``network.hostname`` pass
    :func:`unreduced_hostname`, and ``network.local_ip`` passes :func:`recorded_ip_is_private`. Both rules are stated
    here, not borrowed from the producers. Values are never echoed."""
    from maxim.runtime.system_metrics import collect_network_interfaces, short_hostname  # noqa: PLC0415

    net = collect_network_interfaces() or {}
    bad = [label for label, value in (("the row stamp", short_hostname()),
                                      ("the heartbeat's network.hostname", net.get("hostname", "unknown")))
           if unreduced_hostname(value)]  # fmt: skip
    if not recorded_ip_is_private(net.get("local_ip", "unknown")):
        bad.append("the heartbeat's network.local_ip")
    if bad:
        raise Refused(
            f"the host identity would be recorded unreduced (#1166): {', '.join(bad)}. The rule (stricter than the "
            "recorder's, on purpose): the recorded hostname is one label of letters, digits, '-' or '_' with at most "
            "2 digits and no 8+ hex-digit run, and the local address is private. Rename the host (e.g. "
            "`scutil --set LocalHostName` on macOS) or run from a machine that meets it; no attempt was started."
        )


def port_accepts(port: int) -> bool:
    """Whether something accepts a TCP connection on 127.0.0.1:``port`` (#1616). A bare connect, never an HTTP
    read: it logs nothing, so the harness waits out the sim's server start without recording a refused read or
    ``utils/http.py``'s ``http_request_failed`` WARNING (a transport failure; a 503 logs below WARNING). Accepting is
    not serving, and nothing here says WHICH process accepted: the reads that follow are the evidence. The harness
    labels no read; a judge works out which reads it judges from the reads themselves (63c's S2′ judge must compute
    its own first-OK to last-OK window)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def served_reader():
    """The served-model reader, imported BEFORE the marker (a failed import must not cost an attempt). It reads
    ``GET /v1/models`` the way the peer backend's discovery does (the first ``data[].id``), with a budget that
    outlasts the completions it queues behind, and records why a read failed."""
    from maxim.runtime.llm_server import _served_model_matches  # noqa: PLC0415
    from maxim.tunnel.keys import candidate_server_keys  # noqa: PLC0415
    from maxim.utils import http as _http  # noqa: PLC0415

    def _models(port: int):
        # Every spawned server holds a key (#1314): a leader's the mesh key, any other role's the local server key.
        # The harness may resolve a different role from the sim it spawned, so it tries each key this host holds.
        keys = list(candidate_server_keys().values()) or [None]
        for i, key in enumerate(keys):
            try:
                return _http.fetch_url(
                    f"http://127.0.0.1:{port}/v1/models",
                    headers={"Authorization": f"Bearer {key}"} if key else None,
                    timeout=_http.TimeoutPolicy(**SERVED_READ_TIMEOUT),
                )
            except _http.HTTPAuthError:
                if i == len(keys) - 1:
                    raise

    def read(port: int, gguf_path: str) -> dict:
        served, error = None, None
        try:
            resp = _models(port)
            data = json.loads(resp.content or b"{}").get("data")
            first = data[0] if isinstance(data, list) and data else None
            served = (first.get("id") or None) if isinstance(first, dict) and isinstance(first.get("id"), str) else None
            error = None if served else f"no data[].id in the response (HTTP {resp.status})"
        except Exception as exc:  # noqa: BLE001 -- a failed read is recorded, and C4 judges the reads
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
        row = {"served": served, "match": _served_model_matches(served, gguf_path, v.MODEL_PROFILE), "at": time.time()}
        if error:
            row["error"] = error
        return row

    return read


# Search domains a copied file may name without disclosing a network (mDNS and the private-use suffixes): a full
# hostname under one of them is never byte-searched (#1166 S3).
PRIVATE_SUFFIXES = (".local", ".localdomain", ".lan", ".home.arpa", ".internal")
HOST_IN_COPY = "a copied file carries the host's full hostname (#1166)"


def host_needles(names) -> list[bytes]:
    """The bytes of each full hostname in ``names`` that a copied file must not carry (#1166 S3): trailing dot
    stripped, lowercased (the search is case-insensitive). A DNS name is ASCII (an IDN is punycode), so its JSON
    form is the same bytes. A bare name (no dot), a name whose suffix is one label, or one under
    :data:`PRIVATE_SUFFIXES` yields nothing: never a bare suffix."""
    out: set[bytes] = set()
    for raw in names:
        name = (raw or "").strip().rstrip(".").lower()
        suffix = name.partition(".")[2]
        if "." not in suffix or name.endswith(PRIVATE_SUFFIXES):
            continue
        out.add(name.encode())
    return sorted(out)


def heartbeat_hostname_dotted(data: bytes) -> bool:
    """Whether a parsed heartbeat line (``e == "heartbeat"``) records a ``network.hostname`` holding a dot: the
    structured half of the copy-time check, which needs no known value. An unparseable line is the judge's business
    (``o19_verdict.log_lines``), not this check's."""
    for line in data.splitlines():
        if b"heartbeat" not in line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:  # not a heartbeat record this check can read; the strict log parse judges it
            continue
        if not isinstance(obj, dict) or obj.get("e") != "heartbeat":
            continue
        data_obj = obj.get("data")
        net = (
            obj.get("network")
            if "network" in obj
            else (data_obj.get("network") if isinstance(data_obj, dict) else None)
        )
        if isinstance(net, dict) and "." in str(net.get("hostname") or ""):
            return True
    return False


def host_problem(name: str, data: bytes, needles: list[bytes]) -> str | None:
    """Why ``data`` (one copied file, uncompressed) must not be committed, or None. Names the file and the check,
    never the value it found. It covers the HOSTNAME only: a regression that records the SSID or a public
    ``local_ip`` again is guarded by the producer's unit tests (``tests/unit/test_heartbeat.py``), not here."""
    if needles:
        lowered = data.lower()
        if any(n in lowered for n in needles):
            return f"{HOST_IN_COPY}: {name} (known value)"
    if name.endswith(".jsonl") and heartbeat_hostname_dotted(data):
        return f"{HOST_IN_COPY}: {name} (heartbeat network.hostname)"
    return None


def copy_session(
    session_dir: Path, run_log: Path | None, console: Path | None, dest: Path, *, hostnames=()
) -> tuple[dict[str, str] | None, str | None]:
    """Copy the session directory (``*.jsonl`` and the run log gzipped) into ``dest``. Returns ``(digests, None)``:
    each file's name (uncompressed) -> SHA-256 of its uncompressed bytes; or ``(None, problem)`` when a source carries
    a full hostname (``hostnames``: the harness's samples, :func:`host_problem`). Every source is scanned BEFORE
    anything is written, so a refusal writes nothing (#1166 S2): the bytes committed are the rig's or none."""
    sources = sorted(p for p in session_dir.iterdir() if p.is_file())
    extra = [(run_log, v.RUN_LOG), (console, "console.out")]
    files = [(p, p.name) for p in sources] + [(s, n) for s, n in extra if s is not None and s.is_file()]
    needles = host_needles(hostnames)
    blobs = []
    for src, name in files:
        data = src.read_bytes()
        if problem := host_problem(name, data, needles):
            return None, problem
        blobs.append((name, data))
    dest.mkdir(parents=True, exist_ok=False)
    digests: dict[str, str] = {}
    for name, data in blobs:
        digests[name] = v.sha256_bytes(data)
        if name.endswith(".jsonl") or name == "console.out":
            (dest / f"{name}.gz").write_bytes(gzip.compress(data, mtime=0))
        else:
            (dest / name).write_bytes(data)
    return digests, None


def stop_sim(proc) -> None:
    """SIGTERM first (the sim's handler stops the server it spawned), then SIGKILL after a grace period.

    Re-entrant (#1031): a second signal to the harness while it waits out the grace escalates to SIGKILL at once and
    then propagates, so the sim never lingers to block the next attempt's port check."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=TERM_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    except HarnessSignal:
        proc.kill()
        proc.wait()
        raise


class MarkerUnknown(Refused):
    """The marker push failed and origin could not be asked whether the marker landed: an attempt may be declared."""


class HarnessSignal(BaseException):
    """The operator stopped the harness (a ``kill``, or Ctrl-C twice): raised so the running phase still writes its row
    and stops its sim."""


STOP_GAP_S = 2.0  # longer than a held key waits before it repeats
STOP_CONFIRM_S = 10.0


@contextlib.contextmanager
def operator_signals():
    """A run is hard to stop by accident (owner, 2026-12-30: a run stopped by hand can end its campaign).

    - ``kill`` (SIGTERM) stops it.
    - Ctrl-C or Ctrl-\\ stops it on a second press, :data:`STOP_GAP_S` to :data:`STOP_CONFIRM_S` after the last one. The
      first only warns, and a key held down is one press. Once it is stopping, one press more counts (``stop_sim``
      escalates to SIGKILL).
    - Ctrl-Z does nothing: a suspended harness would run into its own time limit.
    - A closed terminal or a lost connection (SIGHUP) stops nothing: ``/dev/null`` replaces the terminal it can no
      longer write to.

    The sim has its own session (:func:`spawn_phase`), so the terminal's signals never reach it."""
    import signal  # noqa: PLC0415

    last, stopping = float("-inf"), False

    def stop(signum, _frame):
        nonlocal stopping
        if _deferred(signum):
            return
        stopping = True
        raise HarnessSignal(f"signal {signum}")

    def confirm(signum, _frame):
        nonlocal last, stopping
        if _deferred(signum):
            return
        now = time.monotonic()
        gap, last = now - last, now
        if gap < STOP_GAP_S:
            return
        if stopping or gap <= STOP_CONFIRM_S:
            stopping = True
            raise HarnessSignal(f"signal {signum}, twice")
        with contextlib.suppress(OSError):  # never print(): it is not re-entrant, and the terminal may be gone
            os.write(
                2,
                b"\nStill running. Wait 2 s, then press again within 10 s to stop the run, which can end its campaign.\n",
            )

    def detach(_signum, _frame):
        _drop_output(1, 2)

    def stay(_signum, _frame):
        """Not SIG_IGN, which the sim would inherit. A ``git push`` child shares the terminal and did stop: resume it."""
        os.kill(0, signal.SIGCONT)

    handlers = {
        signal.SIGTERM: stop,
        signal.SIGINT: confirm,
        signal.SIGQUIT: confirm,
        signal.SIGHUP: detach,
        signal.SIGTSTP: stay,
    }
    saved = {sig: signal.signal(sig, handler) for sig, handler in handlers.items()}
    try:
        yield
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)  # a test process must get its own back


_held: list[int] | None = None  # the stops waiting for operator_signals_held to end; None when none need to


def _deferred(signum: int) -> bool:
    if _held is None:
        return False
    _held.append(signum)
    return True


@contextlib.contextmanager
def operator_signals_held():
    """A stop waits until this ends, then arrives, so a row is never lost or torn (#1031). Held by the handlers of
    :func:`operator_signals`, not by ``pthread_sigmask``: that blocks one thread, and a signal any other thread takes
    still runs its Python handler in this one. One assignment turns it on, so no signal falls between two steps."""
    import signal  # noqa: PLC0415

    global _held
    if _held is not None:  # nested: the outer one delivers
        yield
        return
    _held = []
    try:
        yield
    finally:
        waiting, _held = _held, None
        for sig in dict.fromkeys(waiting):
            signal.raise_signal(sig)


def _drop_output(*fds: int) -> None:
    """``/dev/null`` in place of a terminal or pipe that may be gone; a regular file (``nohup``, ``>``) is kept."""
    for fd in fds:
        with contextlib.suppress(OSError):  # a closed fd has nothing to replace
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                null = os.open(os.devnull, os.O_WRONLY)
                os.dup2(null, fd)
                os.close(null)


def say(text: str, stream=None) -> None:
    """Print a line of a declared attempt. A reader that is gone (a closed pipe) must not end the attempt."""
    try:
        print(text, file=stream or sys.stdout, flush=True)
    except OSError:
        _drop_output(
            2 if stream is sys.stderr else 1
        )  # the other may still be read, and the interpreter's last flush has somewhere to go


def tree_digests(session_dir: Path) -> dict[str, str]:
    return {p.name: v.sha256_bytes(p.read_bytes()) for p in sorted(session_dir.iterdir()) if p.is_file()}


def spawn_phase(
    exp: str,
    index: int,
    *,
    home: Path,
    run_id: str,
    resume: str | None,
    gguf: str,
    timeout_s: float,
    read_served,
    live: dict | None = None,
    **_kw,
):
    """Run one phase's sim. Returns ``(session_dir | None, report | None, row_fields, run_log, console, error)``.
    ``live["started"]`` is set when the sim starts, for a caller that a signal or an error reaches before this returns."""
    from maxim.runtime.system_metrics import short_hostname  # noqa: PLC0415 -- the interpreter is asserted first

    argv = v.phase_argv(exp, index, resume)
    logs = Path(tempfile.mkdtemp(prefix="o19-log-"))
    run_log, console = logs / v.RUN_LOG, logs / "console.out"
    env = sim_environment(exp, index, home=home, run_id=run_id, run_log=run_log)
    cmd = [sys.executable, "-m", "maxim", *argv]
    before = _provenance.list_sessions(home)
    fields: dict = {
        "sim_argv": argv,
        "sim_env": recorded_env(env),
        "dropped_operator_env": base_env()[1],
        "hostname": short_hostname(),  # the machine's name, never its network (#1166)
        "ts": time.time(),
    }
    url = f"http://127.0.0.1:{v.SIM_PORT}/v1"
    reads: list[dict] = []
    # listening_at: when the port first accepted (a timestamp, not evidence of whose server it was).
    fields["served_model"] = served = {"url": url, "reads": reads, "listening_at": None}
    timed_out = False
    last_read = 0.0
    with console.open("wb") as out:
        cwd = REPO_ROOT if v.experiment_of(exp) == "63c" else None  # 63c's --sim-script path is repo-relative
        proc = None
        try:
            with operator_signals_held():  # a stop during the spawn arrives here, where the finally ends the sim
                proc = subprocess.Popen(
                    cmd, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd,
                    start_new_session=True,  # the terminal's signals are the harness's to judge
                )  # fmt: skip
                if live is not None:
                    live["started"] = True
            deadline = time.monotonic() + timeout_s
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    timed_out = True
                    break
                if served["listening_at"] is None and port_accepts(v.SIM_PORT):
                    served["listening_at"] = time.time()  # #1616: no read before the port accepts
                if served["listening_at"] is not None and time.monotonic() - last_read >= SERVED_EVERY_S:
                    reads.append(read_served(v.SIM_PORT, gguf))
                    # after the read: a read that waited out a completion keeps the spacing
                    last_read = time.monotonic()
                time.sleep(POLL_S)
        finally:
            if proc is not None:
                stop_sim(proc)  # a timeout or an interrupted harness must not leave the sim (and its server) running
    fields["end_ts"] = time.time()
    fields["returncode"] = proc.returncode
    fields["depends_on"] = _provenance.depends_on(home, before)
    if timed_out:
        return None, None, fields, run_log, console, f"timed out after {timeout_s:.0f}s"
    if Path(f"{run_log}.1").exists():
        return None, None, fields, run_log, console, "the run log rotated (MAXIM_LOG_FILE_MAX_BYTES ignored)"
    try:
        session_dir, report = _provenance.spawn_evidence(home, run_id, before, returncode=proc.returncode)
    except _provenance.SimRunFailed as exc:
        fields.update({k: val for k, val in _provenance.failed_row(exc).items() if k != "record_kind"})
        sims = exc.sims or []
        found = home / "sim_reports" / sims[0]["session_id"] if len(sims) == 1 else None
        return found if found and found.is_dir() else None, None, fields, run_log, console, fields["reason"]
    fields["sims"] = [_provenance.sim_evidence(session_dir, report)]
    return session_dir, report, fields, run_log, console, None


# ── mock (offline end to end) ────────────────────────────────────────────────────────────────────────────


def mock_phase(
    exp: str, index: int, *, home: Path, run_id: str, resume: str | None, provenance: dict, live: dict, **_kw
):
    """A fabricated phase that satisfies the protocol, written where a sim would write it, so the copy, hash,
    complete-attempt and verdict paths run end to end without an LLM. Rows from it are stamped mock."""
    name, goal, cap, resumes, _extra, _env = v.PROTOCOL[exp]["phases"][index]
    live["started"] = True
    session = f"mock_{run_id[:8]}_{index}"
    sdir = home / "sim_reports" / session
    sdir.mkdir(parents=True)
    tree = provenance["code_tree_sha256"]
    prov = {
        "harness_run_id": run_id,
        "working_tree_dirty_src_scripts": False,
        "code_changed_during_run": False,
        "code_tree_sha256": tree,
        "end_code_tree_sha256": tree,
        "configured_n_ctx": v.N_CTX,
        "configured_n_ctx_source": "config",
        "language_profile": v.MODEL_PROFILE_STAMPED,
        "aut_profile": v.MODEL_PROFILE_STAMPED,
        "language_router_n_ctx": v.N_CTX,
        "aut_router_n_ctx": v.N_CTX,
    }
    if resumes:
        prov["resume"] = {
            "resume_loaded": True,
            "resumed_from_session": resume,
            "stores": {s: "loaded" for s in v.RESUME_STORES},
        }
    endpoint = f"http://127.0.0.1:{v.SIM_PORT}"  # the form a sim report records (#997)
    report = {
        "finish_reason": "completed" if v.experiment_of(exp) == "63c" else "max_turns",
        "turns": cap,
        "goal": goal,
        "language_endpoint": endpoint,
        "total_actions": cap,
        "provenance": prov,
    }
    (sdir / "report.json").write_text(json.dumps(report))
    if v.experiment_of(exp) in ("63b", "63c"):
        prov.update(_mock_b0_fields(index, cap), executed_git_hash=provenance.get("executed_git_hash"))
        if v.experiment_of(exp) == "63c":
            prov.update(_mock_63c_fields(index, cap))
        report.update(record_kind="sim_report", ts=time.time())
        (sdir / "report.json").write_text(json.dumps(report))
        script = v.EXP63C_LINES[index] if v.experiment_of(exp) == "63c" else None
        lines = mock63b_session(home, session, index, goal, cap, resume, script=script)
    elif v.experiment_of(exp) == "63":
        lines = mock63_session(home, session, index, goal, cap, resume)
    elif v.experiment_of(exp) == "09b":
        prov.update(_mock_09b_fields(index, cap), executed_git_hash=provenance.get("executed_git_hash"))
        report.update(record_kind="sim_report", ts=time.time())
        (sdir / "report.json").write_text(json.dumps(report))
        lines = _mock_stores_and_lines(exp, sdir, home, session, name, goal, cap, resumes, resume)
    else:
        lines = _mock_stores_and_lines(exp, sdir, home, session, name, goal, cap, resumes, resume)
    log = Path(tempfile.mkdtemp(prefix="o19-mocklog-")) / v.RUN_LOG
    log.write_text("".join(json.dumps(x) + "\n" for x in lines))
    now = time.time()
    fields = {
        "sim_argv": v.phase_argv(exp, index, resume),
        "sim_env": recorded_env(
            sim_environment(exp, index, home=home, run_id=run_id, run_log=Path(tempfile.gettempdir()) / "mock.log")
        ),
        "dropped_operator_env": [],
        "hostname": "mock",
        "ts": now,
        "end_ts": now,
        "returncode": 0,
        "served_model": {
            "url": endpoint,
            "reads": [{"served": v.MODEL_GGUF, "match": True, "at": now}],
            "listening_at": now,
        },
        "depends_on": [],
        "sims": [_provenance.sim_evidence(sdir, report)],
    }
    return sdir, report, fields, log, None, None


def _mock_stores_and_lines(exp, sdir, home, session, name, goal, cap, resumes, resume) -> list[dict]:
    """Exp 10's and Exp 09's mock stores (written) and run-log lines (returned)."""
    prior = []
    if resumes:
        prior = json.loads((home / "sim_reports" / resume / "aut_hippocampus.json").read_text())["memories"]
    memories = prior + [{"id": f"{session}-m{i}", "text": f"{name} memory {i}"} for i in range(4)]
    for store in v.RESUME_STORES:
        payload = {"memories": memories} if store == "hippocampus" else {}
        (sdir / f"aut_{store}.json").write_text(json.dumps(payload))
    lines = []
    t = 1000.0
    for turn in range(1, cap + 1):
        lines.append({"t": t, "e": "sim_exec", "message": f"Bridge.send_and_wait ENTER turn={turn} text_len=9"})
        lines.append(
            {"t": t + 0.1, "e": "enrichment_trace", "goal": goal, "memories": 3, "hippocampus_size": len(prior)}
        )
        if v.experiment_of(exp) == "09b":
            lines[-1].update(agent_id="sim_aut", cue_text="It strikes.", predictions=0, reflexes_evaluated=True)
        if v.experiment_of(exp) in ("09", "09b"):
            for reflex, inten in (("attack_flinch", 0.15 - 0.01 * turn), ("impact_brace", 0.2)):
                lines.append(
                    {
                        "t": t + 0.2,
                        "e": "sim_reflex",
                        "reflex": reflex,
                        "intensity": round(inten, 3),
                        "raw_intensity": 0.1,
                    }
                )
            for comp in ("torso", "legs"):
                lines.append(
                    {
                        "t": t + 0.3,
                        "e": "sim_sem_damage",
                        "agent_id": "sim_aut",
                        "message": f"component damage: {comp}.integrity → 0.8 (source=reflex_attack, amount=0.1)",
                    }
                )
            lines.append({"t": t + 0.4, "e": "sim_enrichment", "system": "reflex", "agent_id": "sim_aut"})
        t += 10.0
    return lines


# Which Exp 63 mock the harness fabricates (tests set it): "pass" -- carried memories outrank the new ones, every
# turn decisive; "not_shown" -- three new, better-ranked memories land per turn, so after turn 1 no turn is decisive;
# "unrendered" -- a C5(c) instrument fault (one rendered id's enrichment activation was never counted).
MOCK63_VARIANT = "pass"


def _mock63_memory(mid: str, seq: int, ts: float, goal: str, tool: str, objects: list[str], text: str) -> dict:
    """One record as the real store saves it (``EpisodicMemory.to_dict``)."""
    from maxim.memory.types import Action, Context, EpisodicMemory, Perception  # noqa: PLC0415

    memory = EpisodicMemory(
        id=mid,
        timestamp=ts,
        run_id="mock",
        created_at=ts,
        accessed_at=ts,
        perception=Perception(observations={"text": text}, detected_objects=objects),
        context=Context(active_goal=goal),
        action=Action(tool_name=tool),
        capture_seq=seq,
    )
    return memory.to_dict()


def mock63_session(home: Path, session: str, index: int, goal: str, cap: int, resume: str | None) -> list[dict]:
    """An Exp 63 phase as the instrumented sim writes it: ``aut_*.json`` stores (the Hippocampus with
    ``capture_seq``s, shared timestamps and enrichment activations that match the renders) and a run log of turn
    markers, the AUT's deliberation and traces (ids chosen by the judge's frozen ranker over what each trace could
    see), plus a narrator trace the gates must ignore."""
    sdir = home / "sim_reports" / session
    records: dict[str, dict] = {}
    if resume is not None:
        prior = json.loads((home / "sim_reports" / resume / "aut_hippocampus.json").read_text())["memories"]
        records = {m["id"]: m for m in prior}
    loaded = set(records)
    seq = max((m["capture_seq"] for m in records.values()), default=-1) + 1
    t0 = 1_790_000_000.0 + 1000.0 * index
    variant = MOCK63_VARIANT if index == 1 else "pass"
    per_turn = 3 if variant == "not_shown" else 1
    lines: list[dict] = []
    rendered: list[str] = []
    for turn in range(1, cap + 1):
        t = t0 + 10.0 * turn
        lines.append({"t": t, "e": "sim_exec", "message": f"Bridge.send_and_wait ENTER turn={turn} text_len=9",
                      "agent_id": "sim_orchestrator"})  # fmt: skip
        lines.append({"t": t, "e": "sim_deliberation", "message": "deliberation cycle 1/3", "agent_id": "sim_aut"})
        horizon = max((m["capture_seq"] for m in records.values()), default=-1)
        ranked = v.rank_by_relevance(list(records.values()), goal, v.EXP63_GOAL_LIMIT)[: v.EXP63_TOP]
        ids = [m["id"] for m in ranked]
        rendered += ids
        lines.append(
            {"t": t, "e": "enrichment_trace", "agent_id": "sim_aut", "query_text": "where is the guard",
             "goal": goal, "memories": len(ids), "memory_ids": ids, "memory_paths": ["goal"] * len(ids),
             "goal_path_horizon": horizon, "goal_path_holes": [], "hippocampus_size": len(records)}
        )  # fmt: skip
        lines.append({"t": t, "e": "enrichment_trace", "agent_id": "sim_orchestrator", "goal": "",
                      "memories": 1, "memory_ids": ["narrator-1"], "memory_paths": ["substring"]})  # fmt: skip
        # Captures land after the trace: phase 1's share a timestamp per pair; carried ones rank on the goal.
        for k in range(per_turn):
            outranks = index == 0 or variant == "not_shown"
            mid = f"{session}-m{seq}"
            records[mid] = _mock63_memory(
                mid,
                seq,
                t0 + 10.0 * (turn - turn % 2) + 1.0 + (k if index else 0),
                goal if outranks else "look around the cell",
                "examine" if outranks else "look",
                ["door"] if turn % 3 == 0 else [],
                "the guard sleeps by the door" if outranks else "a damp stone cell",
            )
            seq += 1
    for mid in rendered:  # _activate_rendered: one enrichment activation per id rendered in memory_ids[:3]
        rec = records[mid]
        rec["activation_sources"]["enrichment"] = rec["activation_sources"].get("enrichment", 0) + 1
        rec["activation_count"] += 1
        rec["access_count"] += 1  # recall touches what it returns (mutable bookkeeping P3 ignores)
        rec["accessed_at"] = t0 + 99.0
    if variant == "unrendered" and rendered:
        rec = records[rendered[0]]
        rec["activation_sources"]["enrichment"] -= 1
    store = {"_format_version": "1.0", "saved_at": t0 + 100.0, "memories": list(records.values())}
    (sdir / "aut_hippocampus.json").write_text(json.dumps(store))
    for name in v.RESUME_STORES:
        if name != "hippocampus":
            (sdir / f"aut_{name}.json").write_text(json.dumps({}))
    assert loaded <= set(records)
    return lines


# Which Exp 63b mock the harness fabricates (tests set it). Every variant runs the real memory seams (below); only the
# narrator's lines differ, or one mechanism is deleted. "pass": phase 2 asks about what phase 1 heard; "not_shown": phase 2 asks about
# nothing phase 1 heard; "repeat": phase 2 repeats its first line every turn (the copies collapse); "no_collapse": that
# script with the collapse deleted (R3' must FAIL); "no_exclusion":
# recall ignores the turn's own records (#1573 deleted: R3' must FAIL); "scrambled": the store phase 2 restores is not
# the bytes phase 1 saved (R2' must FAIL).
MOCK63B_VARIANT = "pass"
MOCK63B_PHASE1 = (
    "The guard sleeps beside the iron door.",
    "A rusty key hangs on the iron hook.",
    "The iron door has a rusty lock.",
    "Straw covers the cold floor.",
    "Water drips from the ceiling.",
    "Is the guard snoring loudly?",
    "A torch flickers on the far wall.",
    "What else do you notice?",
)
MOCK63B_PHASE2 = {
    "pass": (
        "Where is the rusty key?",
        "Does the door have a lock?",
        "Tell me about the iron door and the lock.",
        "Is there a door nearby?",
        "Which door is iron?",
        "What hangs on the hook?",
        "Look at the lock again.",
        "Where does the door lead?",
    ),
    "not_shown": (
        "Do you hear birds outside?",
        "Is it raining in the courtyard?",
        "Count the stones in the courtyard.",
        "Do you hear birds again?",
        "Is the courtyard empty?",
        "Is it still raining?",
        "Count the birds.",
        "What is the weather?",
    ),
}
_MOCK63B_REPLY = "I listen and keep still."


def _mock_run_evidence() -> dict:
    """The run-evidence stamp with nothing proved, in the shape ``_evidence_records`` checks."""
    from _evidence_records import RUN_EVIDENCE_CHANNEL_KEYS, RUN_EVIDENCE_KEYS

    stamp: dict = dict.fromkeys(sorted(RUN_EVIDENCE_KEYS))
    stamp["channels"] = dict.fromkeys(sorted(RUN_EVIDENCE_CHANNEL_KEYS))
    stamp["diagnostics"] = {}
    return stamp


# What a server that applies the model file's own template stamps on every call (#2096).
_MOCK_CHAT_FORMAT = {"chat_format": "chat_template.default", "chat_format_source": "model_file"}


def _mock_b0_fields(index: int, cap: int) -> dict:
    """The B0 serving fields a sim report stamps (C4''), for one router that served every turn, at the schema the writer
    stamps (6, #2096: each call names its chat format): its per-identity counts, the window total, a verdict the gate
    can reproduce (one router serves both roles, so ``shared_router``; a resumed phase is ``prior_state`` too), and the
    run-evidence stamp with nothing proved (every value None, the shape the gate checks)."""
    counts = {"started": cap, "success": cap, "exhausted": 0, "budget_reject": 0, "raised": 0}
    return {
        "provenance_schema": 6,
        "run_evidence": _mock_run_evidence(),
        "serving_captured": True,
        "concurrent_sims": False,
        "sampling_complete": True,
        "model_changed_during_run": False,
        "aut_model_attribution": "not_established",
        "aut_model_attribution_reasons": ["shared_router", *(["prior_state"] if index else [])],
        "aut_agent_id": "sim_aut",
        "scenario_sha256": "0" * 64,
        "session_index": index,
        "language_router_serial": 1,
        "aut_router_serial": 1,
        "window_started_total": cap,
        "llm_calls": {
            "1": {
                "counts": counts,
                "entries": [
                    {
                        "n": cap,
                        "identity_source": "local_file",
                        "identity": "a" * 64,
                        "seed_honoured": False,
                        **_MOCK_CHAT_FORMAT,
                    }
                ],  # fmt: skip
                "identities": [{"role": "aut", "agent_id": "sim_aut", "counts": dict(counts)}],
            }
        },
    }


def _mock_09b_fields(index: int, cap: int) -> dict:
    """What a 09b phase's report stamps: the B0 fields, the pinned file's serving fields, and a served call for each of
    narrator and agent on the one router."""
    fields = _mock_b0_fields(index, cap)
    router = _mock_63c_fields(0, cap)["llm_calls"]["1"]
    half = {**dict.fromkeys(router["counts"], 0), "started": 1, "success": 1}
    rest = {k: n - half[k] for k, n in router["counts"].items()}
    router["identities"] = [
        {"role": "narrator", "agent_id": "sim_orchestrator", "counts": half},
        {"role": "aut", "agent_id": "sim_aut", "counts": rest},
    ]
    # one router serves both roles: what the record itself shows (the gate recomputes it)
    fields["aut_model_attribution_reasons"] = ["non_aut_role_on_aut_router", "shared_router"]
    return {**fields, "llm_calls": {"1": router}}


def _mock_63c_fields(index: int, cap: int) -> dict:
    """What a 63c phase's report adds: the script's content pin and S2''s serving fields on the one router."""
    served = f"/tmp/o19-home-mock/models/LLM/{v.MODEL_GGUF}"
    entry = {"n": cap, "identity_source": "local_file", "identity": v.EXP63C_GGUF_SHA256, "seed_honoured": False,
             "backend_kind": "peer", "served_id": served, **_MOCK_CHAT_FORMAT}  # fmt: skip
    calls = {"1": {**_mock_b0_fields(index, cap)["llm_calls"]["1"], "entries": [entry]}}
    return {"scenario_content_sha256": v.EXP63C_CONTENT_PINS[index], "llm_calls": calls}


class _LineCollector(logging.Handler):
    """The run log as the sim's JSONL handler writes it (``StructuredFormatter``), read back as dicts in order."""

    def __init__(self, out: list[dict]) -> None:
        from maxim.utils.structured_logging import StructuredFormatter  # noqa: PLC0415

        super().__init__(logging.DEBUG)
        self.setFormatter(StructuredFormatter())
        self._out = out

    def emit(self, record: logging.LogRecord) -> None:
        self._out.append(json.loads(self.format(record)))


def mock63b_session(
    home: Path, session: str, index: int, goal: str, cap: int, resume: str | None, *, script=None
) -> list[dict]:
    """An Exp 63b phase through the real MEMORY seams: the shipped Hippocampus (capture, the turn's own records
    excluded, the ranker and collapse, ``save`` and ``load`` with I1's digest lines), the enrichment pipeline (its
    trace and render) and the JSONL formatter. Nothing the judge computes chooses an id, unlike Exp 63's mock. Written
    by hand, not the sim's: the arrival capture (MemoryAgent's fields, its capture id passed straight in), the
    ``Bridge.send_and_wait ENTER`` line, the reply record, the resume (``load`` called directly, not through
    ``sim_aut_build._restore_aut_from_session``) and the one save per phase (report.py's). The sim's own shape of
    those (how many save lines, exactly one restore line) is first seen by ``smoke --exp 63b``."""
    from maxim.integration.bio_enrichment import BioEnrichmentPipeline, EnrichmentContext  # noqa: PLC0415
    from maxim.memory.encoding import EncodingSignals  # noqa: PLC0415
    from maxim.memory.hippocampus import Hippocampus, HippocampusConfig  # noqa: PLC0415
    from maxim.memory.types import Action, Context, Outcome, Perception  # noqa: PLC0415

    sdir = home / "sim_reports" / session
    variant = MOCK63B_VARIANT if index == 1 else "pass"
    if script is None:  # Exp 63c hands in its own lines (PROTOCOL's literals)
        script = MOCK63B_PHASE1 if index == 0 else MOCK63B_PHASE2.get(variant, MOCK63B_PHASE2["pass"])
    if index == 1 and variant in ("repeat", "no_collapse"):
        script = (MOCK63B_PHASE2["pass"][0],) * cap
    lines: list[dict] = []
    collector = _LineCollector(lines)
    watched = [
        logging.getLogger(n) for n in ("maxim.integration.bio_enrichment", "maxim.memory.hippocampus_persistence")
    ]
    levels = [lg.level for lg in watched]
    for lg in watched:
        lg.addHandler(collector)
        lg.setLevel(logging.INFO)
    encoding = EncodingSignals.unmeasured("memory_agent")
    try:
        hippocampus = Hippocampus(HippocampusConfig(auto_save_after_sleep=False))
        if resume is not None:
            saved = home / "sim_reports" / resume / v.EXP63B_STORE_FILE
            if variant == "scrambled":  # the restored bytes are not phase 1's: two carried records swap their words
                store = json.loads(saved.read_text())
                a, b = store["memories"][0]["perception"], store["memories"][1]["perception"]
                a["cli_input"], b["cli_input"] = b["cli_input"], a["cli_input"]
                saved = home / "scrambled" / v.EXP63B_STORE_FILE  # in the attempt's home: removed with it
                saved.parent.mkdir(exist_ok=True)
                saved.write_text(json.dumps(store))
            hippocampus.load(str(saved))
        if variant == "no_collapse" and index == 1:  # copies each take a place again (#1573's collapse deleted)
            recall = hippocampus.recall
            hippocampus.recall = lambda *a, **kw: recall(*a, **{**kw, "collapse_copies": False})  # type: ignore[method-assign]
        if variant == "no_exclusion" and index == 1:
            recall, search = hippocampus.recall, hippocampus.search_by_content
            hippocampus.recall = lambda *a, **kw: recall(*a, **{**kw, "exclude_ids": ()})  # type: ignore[method-assign]
            hippocampus.search_by_content = lambda *a, **kw: search(*a, **{**kw, "exclude_ids": ()})  # type: ignore[method-assign]
        pipeline = BioEnrichmentPipeline(hippocampus=hippocampus, trace_agent_id=v.SIM_AUT_AGENT_ID)
        t0 = 1_790_000_000.0 + 1000.0 * index
        for turn, text in enumerate(script[:cap], 1):
            t = t0 + 10.0 * turn
            lines.append({"t": t, "e": "sim_exec", "agent_id": "sim_orchestrator",
                          "message": f"Bridge.send_and_wait ENTER turn={turn} text_len={len(text)}"})  # fmt: skip
            lines.append({"t": t, "e": "sim_deliberation", "message": "deliberation cycle 1/3", "agent_id": "sim_aut"})
            own = hippocampus.capture(
                perception=Perception(cli_input=text, observations={"source": "cli"}),
                context=Context(active_goal=goal, active_mode="observe"),
                encoding=encoding,
            )
            context = EnrichmentContext(active_goal=goal, user_input=text, own_capture_id=own)
            result = pipeline.enrich(text, context=context, bypass_gate=True)
            if result is not None:
                pipeline.format_thought_response(result)  # renders, and so activates what surfaced (C5(c))
            lines.append({"t": t, "e": "enrichment_trace", "agent_id": "sim_orchestrator", "goal": "",
                          "memories": 1, "memory_ids": ["narrator-1"], "memory_paths": ["substring"]})  # fmt: skip
            hippocampus.capture(  # the AUT's reply, an action record that heard nothing (no one's copy)
                context=Context(active_goal=goal, active_mode="act"),
                action=Action(tool_name="say"),
                outcome=Outcome(success=True, result={"output": _MOCK63B_REPLY}),
                encoding=EncodingSignals.unmeasured("loop"),
            )
        hippocampus.save(str(sdir / v.EXP63B_STORE_FILE))
    finally:
        for lg, level in zip(watched, levels):
            lg.removeHandler(collector)
            lg.setLevel(level)
    for name in v.RESUME_STORES:
        if name != "hippocampus":
            (sdir / f"aut_{name}.json").write_text(json.dumps({}))
    return lines


# ── the attempt ──────────────────────────────────────────────────────────────────────────────────────────


def exp63_attempt_problems(exp: str, data_root: Path, sessions: list, *, smoke: bool = False) -> list[str]:
    """Exp 63's C5 and R3a observability, read from the COPIED phases once the last one is in: the harness's own
    reading of completeness then matches the verdict's (an attempt C5 makes incomplete is an aborted attempt, and
    the next one may start)."""
    try:
        phases = []
        for session in sessions:
            sdir = data_root / str(session)
            phases.append(
                {
                    "report": json.loads(v.read_copied(sdir, "report.json")),
                    "store": json.loads(v.read_copied(sdir, "aut_hippocampus.json")),
                    "lines": v.log_lines(v.read_copied(sdir, v.RUN_LOG), strict=True),
                }
            )
        goal = v.PROTOCOL[exp]["phases"][-1][1]
        if v.experiment_of(exp) == "63c":  # the smoke never reads R3a (its view included): build order step 4
            return v.exp63c_c5_problems(
                phases, goal=goal, key=v.keying_of(exp), r3a_view=not smoke, verdict_time=not smoke
            )
        if v.experiment_of(exp) == "63b":
            return v.exp63b_c5_problems(phases, goal=goal, key=v.keying_of(exp), r3a_view=not smoke)
        return v.exp63_c5_problems(phases, goal=goal)
    except (OSError, ValueError, v.Refusal) as exc:
        return [f"C5 the copied phases could not be read: {type(exc).__name__}: {exc}"]


def append_row(rows_file: Path, row: dict) -> None:
    """Append one row, with the operator's signals held for the write (#1031): a signal mid-write used to lose the row
    or leave a torn JSON line, which a later attempt's within-campaign check cannot read. A signal that arrives
    meanwhile is delivered right after, so the harness still unwinds through its normal path."""
    rows_file.parent.mkdir(parents=True, exist_ok=True)
    with operator_signals_held(), rows_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def check_not_settled(exp: str) -> None:
    """No attempt on a campaign whose data can no longer count (#1173): one with its verdict on ``origin/main``, or one
    a redaction record there retires, itself or through a predecessor. Read from ``origin/main`` only (fetched by
    :func:`check_on_main`), never the working tree. A preflight that saves rig time; the evidence gate is the
    authority. What cannot be read refuses: a retirement cannot be ruled out."""
    import _evidence_records as R  # noqa: PLC0415

    verdict = f"{v.data_dir(exp)}/verdict.json"
    if v._git("ls-tree", "--name-only", "origin/main", "--", verdict).strip():
        raise Refused(f"campaign {exp} already has its verdict on origin/main ({verdict})")
    raw = v._git_bytes("show", f"origin/main:{EXCEPTIONS}")
    try:
        entries = json.loads(raw) if raw is not None else None
    except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
        raise Refused(f"origin/main:{EXCEPTIONS} is not JSON ({exc}): a retirement cannot be ruled out") from exc
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise Refused(f"origin/main:{EXCEPTIONS} is not a readable list of records: a retirement cannot be ruled out")
    repo, records = R.Repo(REPO_ROOT), R.redaction_records(entries)
    try:
        nowhere = [e.get("id") for e in records if not R.retired_dirs(repo, "origin/main", [e])]
        retired = R.retired_dirs(repo, "origin/main", records)
    except (R.GateError, R._lint_git.GitUnavailable) as exc:
        raise Refused(f"origin/main's judge cannot be read ({exc}): a retirement cannot be ruled out") from exc
    if nowhere:
        raise Refused(
            f"redaction records {nowhere} on origin/main name no data directory: a retirement cannot be ruled out"
        )
    for key in (exp, *v.predecessors(exp)):
        if hit := R.retired_by(retired, v.data_dir(key)):
            raise Refused(f"campaign {key}'s data directory {hit[0]} is retired by redaction record {hit[1]}")


def check_campaign(exp: str) -> None:
    """The campaign may start an attempt: the table is sound, the campaign is not closed, and a successor's
    predecessor closed with a pinned ABORT verdict that, with this campaign's prereg, is already on ``origin/main``
    (owner decisions 2026-10-02), no predecessor leaked a FAILED gate and the subject is unchanged (#1059). Real
    attempts only: a mock attempt writes nothing."""
    if problems := v.protocol_problems():
        raise Refused(f"the campaign table is unsound: {problems}")
    if exp in (closed := v.closed_keys()):
        raise Refused(f"campaign {exp} is closed (superseded by {closed[exp]}): run --exp {closed[exp]}")
    check_not_settled(exp)
    sup = v.PROTOCOL[exp].get("supersedes")
    if sup is not None:
        # #1059 S7: the preflight half of the strict successor gate (the evidence gate stays the authority): no FAILED
        # gate leaked into a predecessor's committed phases, and the subject this attempt runs on is byte-identical
        # to every predecessor's executed commits.
        with tempfile.TemporaryDirectory() as tmp:
            problems = v.successor_problems(
                exp,
                v._git_bytes("show", f"origin/main:{sup['verdict']}"),
                v.landed_on_main(sup["verdict"], sup["verdict_sha256"]),
                v.landed_on_main(v.PROTOCOL[exp]["prereg"]),
                time.time(),
                data_root=v.materialize("origin/main", v.predecessors(exp), Path(tmp)),
            )
        problems += v.subject_problems(exp, v._git("rev-parse", "HEAD").strip())
        if problems:
            raise Refused("; ".join(problems))


def check_within_campaign(exp: str, markers: dict[str, dict]) -> None:
    """#1079 D2 (owner decision 2026-10-08): the preflight half of the within-campaign bar (the evidence gate stays
    the authority). For a campaign key outside ``PRE_1079_KEYS``, no earlier attempt of THIS campaign leaked a FAILED
    gate into its committed phases, and no earlier start marker is rowless (D1): once one has, no later attempt of the
    campaign can supply support, so it must not burn rig time. ``markers`` are origin's (``ls-remote``, N4), so an
    attempt whose rows never landed is still seen; rows and session files are read as ``origin/main`` holds them."""
    if exp in v.PRE_1079_KEYS:
        return
    with tempfile.TemporaryDirectory() as tmp:
        data_root = v.materialize("origin/main", [exp], Path(tmp)) / v.PROTOCOL[exp]["scope"]
        try:
            rows = read_rows(data_root / "rows.jsonl")
        except ValueError as exc:  # a malformed line on main: the bar cannot be ruled out, so refuse (exit 2)
            raise Refused(f"campaign {exp}'s rows on origin/main cannot be read ({exc}) (#1079)") from exc
        attempts = v.attempts_from_rows(rows)
        ordered = [
            {"run_id": rid, "k": m["k"], "rows": attempts.get(rid, [])}
            for rid, m in sorted(markers.items(), key=lambda kv: kv[1]["k"])
        ]
        _structured, notes = v.within_campaign_leaks(exp, ordered, None, data_root)
    if notes:
        raise Refused(
            f"an earlier attempt of campaign {exp} leaked a FAILED gate or cannot be judged (#1079): no later attempt "
            f"of this campaign can supply support; close it with its verdict: {notes[:3]}"
        )


def fresh_home() -> Path:
    """A fresh ``MAXIM_DATA_HOME`` with the operator's models symlinked (no state, so the configured profile decides)."""
    home = Path(tempfile.mkdtemp(prefix="o19-home-"))
    models = Path(os.environ.get("MAXIM_DATA_HOME") or Path.home() / ".maxim") / "models"
    if models.is_dir():
        (home / "models").symlink_to(models)
    return home


def prepare(args: argparse.Namespace, exp: str, mock: bool):
    """Everything before the marker. Returns ``(rows_file, provenance, run_id, k, home, gguf, read_served,
    lock, stamps)`` (``stamps``: what every row of the attempt carries beyond its phase, Exp 63's
    ``memory_strategy``); raises :class:`Refused`, or ``_provenance.ProvenanceError`` (exit 3)."""
    if mock:
        rows_file = _provenance.evidence_out_path(REPO_ROOT, v.rows_path(exp), write_experiment_results=False)
    else:
        rows_file = (REPO_ROOT / v.rows_path(exp)).resolve()
    _provenance.assert_repo_interpreter(REPO_ROOT, sys.executable, exempt=mock)
    provenance = _provenance.executed_code_provenance(REPO_ROOT, sys.executable, out_path=rows_file)
    run_id = _provenance.harness_run_id()
    lock = None if mock else take_lock(exp)
    refusal = _provenance.append_refusal(rows_file, provenance)
    if refusal:
        raise Refused(refusal + " (keep the rig at the first attempt's commit)")
    try:
        check_argv_parses(exp)
        check_scripts(exp)
        check_keying(exp)
        check_host_identity()
        if not mock:
            check_on_main(rows_file)
            check_campaign(exp)
        attempts = v.attempts_from_rows(read_rows(rows_file))
        if any(attempt_complete(exp, rs) for rs in attempts.values()):
            raise Refused("the rows file already holds a complete attempt: the first complete attempt decides")
        if mock:
            markers = {rid: {"k": i + 1} for i, rid in enumerate(attempts)}
        else:
            markers = remote_markers(exp)
            if set(attempts) - set(markers):
                raise Refused(f"rows name attempts with no start marker: {sorted(set(attempts) - set(markers))}")
            check_within_campaign(exp, markers)
    except (subprocess.CalledProcessError, v.Refusal) as exc:
        raise Refused(f"{type(exc).__name__}: {exc}") from exc
    k = len(markers) + 1
    if k > v.MAX_ATTEMPTS:
        raise Refused(f"{len(markers)} attempts are already declared: at most {v.MAX_ATTEMPTS}")
    home = fresh_home()
    gguf, read_served = "", None
    stamps: dict = {}
    try:
        if v.experiment_of(exp) in ("63", "63b", "63c"):  # mock or not: the mock reads in its own fresh home
            stamps["memory_strategy"] = check_memory_strategy(home, exp, run_id=run_id)
        if not mock:
            gguf = check_model_config(home, exp, run_id=run_id)["model_path"]
            check_gguf_identity(exp, gguf)
            check_chat_format(home, exp, gguf, run_id=run_id)
            check_port_free(v.SIM_PORT)
            read_served = served_reader()
    except BaseException:  # any refusal or failure before the marker: the fresh home goes too (E2)
        shutil.rmtree(home, ignore_errors=True)
        raise
    return rows_file, provenance, run_id, k, home, gguf, read_served, lock, stamps


def run(args: argparse.Namespace) -> int:
    exp = args.exp
    mock = bool(args.mock)
    if mock and args.write_experiment_results:
        print("REFUSED: a mock attempt never writes committed evidence", file=sys.stderr)
        return 2
    if args.command == "run" and not mock and not args.write_experiment_results:
        print("REFUSED: a real attempt writes committed evidence: pass --write-experiment-results", file=sys.stderr)
        return 2
    try:
        rows_file, provenance, run_id, k, home, gguf, read_served, lock, stamps = prepare(args, exp, mock)
    except _provenance.ProvenanceError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 3
    except (Refused, OSError, ImportError, ValueError, subprocess.SubprocessError) as exc:
        # Nothing is pushed yet: any failure here is a refusal (2), never "attempt aborted" (1).
        print(f"REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    # Installed BEFORE the marker push (#1031): a signal between the push returning and the attempt starting used to
    # kill the harness outright (no cleanup, the temp home left behind). It now unwinds through the finally below.
    try:
        with operator_signals():
            try:
                if args.command == "preflight":
                    if not mock:
                        push_marker(exp, k, run_id, dry_run=True)
                    print(f"preflight ok: attempt {k} of Exp {exp} may start (nothing spawned, no marker pushed)")
                    return 0
                marker = None if mock else push_marker(exp, k, run_id, dry_run=False)
            except MarkerUnknown as exc:
                print(
                    f"ABORTED before the first phase: {exc}. If it landed, attempt {k} reads as aborted",
                    file=sys.stderr,
                )
                return 1
            except Refused as exc:
                print(f"REFUSED: {exc}", file=sys.stderr)
                return 2
            except HarnessSignal as exc:
                return _interrupted_at_the_marker(args, exp, k, run_id, mock, exc)
            return run_attempt(
                args, exp, mock, rows_file, provenance, run_id, k, home, gguf, read_served, marker, stamps
            )
    finally:
        shutil.rmtree(home, ignore_errors=True)  # every exit path, not only a refusal (#1031's temp-home leak)
        if lock is not None:
            lock.close()


def _interrupted_at_the_marker(args, exp: str, k: int, run_id: str, mock: bool, exc: BaseException) -> int:
    """A signal during the marker step: no phase ran. Exit 1 (an attempt, aborted) only when the marker reached origin;
    otherwise exit 2, nothing declared, and the local tag is deleted so a later ``git push --tags`` cannot publish it."""
    if args.command == "preflight" or mock:
        print(f"INTERRUPTED ({exc}): no attempt was declared", file=sys.stderr)
        return 2
    ref = marker_ref(exp, k, run_id)
    landed = _marker_landed(ref)
    if landed is False:
        subprocess.run(["git", "tag", "-d", ref[len("refs/tags/") :]], cwd=REPO_ROOT, capture_output=True)
        print(f"INTERRUPTED ({exc}) before the marker reached origin: no attempt was declared", file=sys.stderr)
        return 2
    state = "is on origin" if landed else "may be on origin (origin could not be asked: check it)"
    print(
        f"INTERRUPTED ({exc}) before the first phase: the marker {ref} {state}, so attempt {k} reads as aborted "
        "(on a post-#1079 campaign a rowless marker bars the campaign's later attempts)",
        file=sys.stderr,
    )
    return 1


def run_attempt(
    args, exp, mock, rows_file, provenance, run_id, k, home, gguf, read_served, marker, stamps=None, *, smoke=False
) -> int:
    with operator_signals():
        return _run_phases(
            args,
            exp,
            mock,
            rows_file,
            provenance,
            run_id,
            k,
            home,
            gguf,
            read_served,
            marker,
            stamps or {},
            smoke=smoke,
        )


def _run_phases(
    args, exp, mock, rows_file, provenance, run_id, k, home, gguf, read_served, marker, stamps, *, smoke=False
) -> int:
    data_root = rows_file.parent
    say(f"attempt {k} of Exp {exp}: run {run_id}, marker {marker}, rows {rows_file}")
    phase1_session: str | None = None
    phase1_source: dict[str, str] = {}
    phase1_stores: set[str] = set()
    for index in range(len(v.PROTOCOL[exp]["phases"])):
        resume = phase1_session if v.PROTOCOL[exp]["phases"][index][3] else None
        base = {"harness": HARNESS, "exp": exp, "attempt_k": k, "phase_index": index, "marker": marker}
        row: dict = {**base, **stamps, "ts": time.time(), "provenance": provenance}
        problems: list[str] = []
        live: dict = {}
        recorded = False
        try:
            if index == 2 and phase1_session and tree_digests(home / "sim_reports" / phase1_session) != phase1_source:
                problems.append("phase 1's session changed before phase 3")
            else:
                phase = mock_phase if mock else spawn_phase
                start_host = socket.gethostname()  # a needle for the copy check, never recorded (#1166 S3)
                sdir, report, fields, run_log, console, error = phase(
                    exp, index, home=home, run_id=run_id, resume=resume, provenance=provenance,
                    gguf=gguf, timeout_s=args.timeout_s, read_served=read_served, live=live,
                )  # fmt: skip
                row.update(fields)
                if sdir is not None:
                    row["session_id"] = sdir.name
                    files, host = copy_session(
                        sdir, run_log, console, data_root / sdir.name, hostnames=(start_host, socket.gethostname())
                    )
                    if host:  # nothing was written: a failed row with a typed reason and no files (#1166 S2)
                        problems.append(host)
                    else:
                        row["files"] = files
                    if host is None and index == 0:
                        phase1_session = sdir.name
                        phase1_source = tree_digests(sdir)
                        phase1_stores = {s for s in v.RESUME_STORES if f"aut_{s}.json" in row["files"]}
                if error:
                    problems.append(error)
                if report is not None:
                    problems += v.complete_problems(exp, index, row, report, phase1_session, phase1_stores)
                elif not error:
                    problems.append("no report")
                last = index == len(v.PROTOCOL[exp]["phases"]) - 1
                if not problems and last and v.experiment_of(exp) in ("63", "63b", "63c") and sdir is not None:
                    problems += exp63_attempt_problems(exp, data_root, [phase1_session, sdir.name], smoke=smoke)
            with operator_signals_held():  # inside the try, so no stop falls between the phase and its row
                row["sim_started"] = bool(live)  # Exp 09b: a started attempt without its report bars every later one
                if problems:
                    row["status"] = "failed"
                    row["reason"] = row.get("reason") or problems[0]
                    row["complete_problems"] = problems
                _provenance.stamp_harness_row(row, mock=mock)
                assert row["record_kind"] == "harness_row"
                recorded = True  # before the write: one that fails half way is not tried again
                append_row(rows_file, row)
        except BaseException as exc:
            if recorded:
                raise
            # The attempt counts once its marker is pushed: an interrupted or crashed phase still writes its row.
            with operator_signals_held():  # from here on, not only for the write: one more press must not lose the row
                reason = f"harness interrupted: {type(exc).__name__}: {exc}"[:500]
                problems.append(reason)
                if live and isinstance(exc, (HarnessSignal, KeyboardInterrupt)):
                    row["stopped_by_hand"] = True
                row.update(
                    {"sim_started": bool(live), "status": "failed", "reason": reason, "complete_problems": problems}
                )
                append_row(rows_file, _provenance.stamp_harness_row(row, mock=mock))
            raise
        name = v.PROTOCOL[exp]["phases"][index][0]
        say(f"  phase {index} ({name}): {row['status']}" + (f" — {problems}" if problems else ""))
        if problems:
            return 1
    if not mock and not smoke:
        say(
            "Next: commit the rows file and the copied sessions to main (a merge-committed data PR); keep the rig here."
        )
    return 0


# ── the smoke (Exp 63b's build-order step 4, mechanization backlog M26) ──────────────────────────────────────


def _copied_phase(data_root: Path, session: str) -> dict:
    sdir = data_root / session
    return {
        "report": json.loads(v.read_copied(sdir, "report.json")),
        "store": json.loads(v.read_copied(sdir, v.EXP63B_STORE_FILE)),
        "lines": v.log_lines(v.read_copied(sdir, v.RUN_LOG), strict=True),
    }


def _smoke_sim_reasons(rows: list[dict]) -> list[str]:
    """The evidence gate's own sim-record checks (``judge_sim_fields``) over each row's sim, at this commit: a
    candidate commit is not on main yet, so "on main" reads as "this commit's history"."""
    import _evidence_records as R  # noqa: PLC0415

    head = v._git("rev-parse", "HEAD").strip()
    ctx = R.Ctx(repo=R.Repo(REPO_ROOT), base=head, ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    j = R.Judgement(path="smoke")
    for i, row in enumerate(rows):
        for s, sim in enumerate(row.get("sims") or []):
            R.judge_sim_fields(sim, j, ctx, f"row {i} sim {s}", (row.get("provenance") or {}).get("code_tree_sha256"))
    return j.reasons


def _smoke_leak_locations(exp: str, data_root: Path) -> list[str]:
    """``lint_secrets``' scan, with HEAD's patterns and allowlist, over every output as the data PR would add it: each
    finding's location and pattern name only. The smoke prints these, so never the match's preview or hash (CodeQL
    py/clear-text-logging-sensitive-data, alert #108); ``lint_secrets`` over the outputs shows the rest."""
    import lint_secrets as S  # noqa: PLC0415

    patterns = S.patterns_at(REPO_ROOT, None)
    entries = S.parse_allowlist(S._lint_git.show(REPO_ROOT, "HEAD", S.ALLOWLIST_REL), "HEAD", patterns)
    scan = S.Scan(patterns, {(e["path"], e["match_sha256"]) for e in entries}, S.DECOMPRESS_CAP)
    for f in sorted(p for p in data_root.rglob("*") if p.is_file()):
        scan.blob(f"{v.data_dir(exp)}/{f.relative_to(data_root).as_posix()}", f.read_bytes(), "100644")
    return [f"{f.where}  [{f.pattern}]" for f in scan.findings] + list(scan.problems)


def smoke_checks(
    exp: str, data_root: Path, rows: list[dict], arc: object
) -> tuple[list[tuple[str, bool, str]], list[str]]:
    """The checks the prereg's build order asks of the smoke before any marker, as ``(label, ok, detail)``: C1-C4'',
    C5 and R3' as instrument checks, and what the protocol must look like; and the lines it only reports. Never R3a
    or R3d, R3a's view included (``r3a_view=False``, ``decide=False``)."""
    checks: list[tuple[str, bool, str]] = []
    reported: list[str] = []  # what the PR reports, never a STOP: the prereg names no bound for these

    def check(label: str, ok: object, detail: str = "") -> None:
        checks.append((label, bool(ok), detail[:500]))

    problems = [p for r in rows for p in r.get("complete_problems") or []]
    complete = len(rows) == len(v.PROTOCOL[exp]["phases"]) and all(r.get("status") == "ok" for r in rows)
    check("C1-C4'' hold on every phase (complete_problems)", complete, "; ".join(problems))
    if not complete:
        return checks, reported
    if v.experiment_of(exp) == "09b":
        smoke_checks_09b(_copied_phase(data_root, rows[0]["session_id"])["lines"], check)
        smoke_checks_outputs(exp, data_root, rows, check)
        return checks, reported
    base, gate = (_copied_phase(data_root, r["session_id"]) for r in rows)
    goal = v.PROTOCOL[exp]["phases"][1][1]
    if v.experiment_of(exp) == "63c":
        c5 = v.exp63c_c5_problems([base, gate], goal=goal, key=v.keying_of(exp), r3a_view=False, verdict_time=False)
        reported.append(v.EXP63C_VERDICT_TIME_ONLY)  # ruling S1: their absence here is not a pass
    else:
        c5 = v.exp63b_c5_problems([base, gate], goal=goal, key=v.keying_of(exp), r3a_view=False)
    check("C5 holds (the instrument reads true)", not c5, "; ".join(c5))
    base_records, records = v.store_records(base["store"]), v.store_records(gate["store"])
    n1, seq_c = len(base_records), v._seq_c(base_records)
    first = v._aut_traces(gate["lines"])[:1]
    tr0 = first[0][1] if first else {}
    check(
        "phase 2's first trace reads hippocampus_size N1 + 1 and horizon seq_C + 1",
        tr0.get("hippocampus_size") == n1 + 1 and tr0.get("goal_path_horizon") == seq_c + 1,
        f"N1 {n1}, seq_C {seq_c}: size {tr0.get('hippocampus_size')!r}, horizon {tr0.get('goal_path_horizon')!r}",
    )
    per_turn = v.turn_traces_63b(gate["lines"])
    check(
        "every turn has a trace with I1's fields",
        all(
            h is not None and all(k in h[1] for k in ("cue_text", "recall_failed", "own_ids"))
            for h in per_turn.values()
        ),
        f"turns with a trace: {sorted(t for t, h in per_turn.items() if h)}",
    )
    carried = set(base_records)
    conform = {
        t: h is not None and v.exp63b_turn(h[1], records, carried, goal, key=v.keying_of(exp), decide=False)["conforms"]
        for t, h in per_turn.items()
    }
    check(
        f"R3' conforms on all {v.EXP63_TURNS} turns",
        all(conform.values()),
        f"not: {[t for t, c in conform.items() if not c]}",
    )
    per_input = (len(records) - n1) / v.EXP63_TURNS
    reported.append(f"new records per narrator input: {per_input:.2f} (report it in the PR; far from one is a finding)")
    check("select_arc_for_goal(goal) is None", arc is None, repr(arc))
    stores = ((gate["report"].get("provenance") or {}).get("resume") or {}).get("stores") or {}
    check("phase 2's resume.stores.hippocampus reads loaded", stores.get("hippocampus") == "loaded", repr(stores))
    smoke_checks_outputs(exp, data_root, rows, check)
    if v.experiment_of(exp) == "63c":
        smoke_checks_63c([base, gate], check, reported)
    return checks, reported


def smoke_checks_outputs(exp: str, data_root: Path, rows: list[dict], check) -> None:
    """The checks every smoke ends with: the evidence gate's own, and the secret scan over what would be committed."""
    reasons = _smoke_sim_reasons(rows)
    check("every row's sim passes the evidence gate's judge_sim_fields", not reasons, "; ".join(reasons))
    leaks = _smoke_leak_locations(exp, data_root)
    check("lint_secrets finds nothing in the outputs", not leaks, "; ".join(leaks))


def smoke_checks_09b(lines: list[dict], check) -> None:
    """Exp 09b's smoke: the log carries what the FAIL reading and the reported values read. Never a gate, a firing count
    or an intensity: a smoke must not show a result before the first marker."""
    traces = [r for _i, r in v._aut_traces(lines)]
    fields = ("cue_text", "reflexes_evaluated", "predictions", "t")
    bad = [i for i, r in enumerate(traces) if any(k not in r for k in fields)]
    check("every agent trace carries the fields the FAIL reading reads", traces and not bad, f"traces without: {bad}")


_NARRATOR_SUBMIT = ("LLM submit", "LLM proposes")  # the narrator's own sim_exec lines (63b's run log)


def _enter_times(lines: list[dict]) -> dict[int, float]:
    """``turn -> `` the time of its first ``Bridge.send_and_wait ENTER`` line."""
    out: dict[int, float] = {}
    for r in lines:
        m = v._TURN_ENTER.search(str(r.get("message", ""))) if r.get("e") == "sim_exec" else None
        if m and int(m.group(1)) not in out and isinstance(r.get("t"), (int, float)):
            out[int(m.group(1))] = float(r["t"])
    return out


def _by_turn(lines: list[dict], enters: dict[int, float], pick) -> dict[int, int]:
    """How many lines ``pick`` selects in each turn's window (from its ENTER to the next one's)."""
    bounds = sorted(enters.items())
    counts = {t: 0 for t, _ in bounds}
    for r in lines:
        at = r.get("t")
        if not (isinstance(at, (int, float)) and pick(r)):
            continue
        turn = next((t for t, start in reversed(bounds) if at >= start), None)
        if turn is not None:
            counts[turn] += 1
    return counts


def smoke_checks_63c(phases: list[dict], check, reported: list[str]) -> None:
    """Exp 63c's smoke additions (prereg §Smoke): never R3a or R3d. Checks: eight ENTER lines per phase, zero
    narrator submits, no AUT call in flight at any ENTER, the peak prompt under n_ctx. Reported: per-turn timing, AUT
    actions, imagination events, hippocampus size, and the echo channels that can show a fact before its cue."""
    for label, phase in zip(("phase 1", "phase 2"), phases):
        lines = phase["lines"]
        enters = _enter_times(lines)
        check(
            f"{label}: eight ENTER lines, one per script line",
            sorted(enters) == list(range(1, 9)),
            repr(sorted(enters)),
        )
        submits = [r for r in lines if r.get("e") == "sim_exec" and r.get("agent_id") == "sim_orchestrator"
                   and str(r.get("message", "")).startswith(_NARRATOR_SUBMIT)]  # fmt: skip
        check(f"{label}: zero narrator submits", not submits, f"{len(submits)} narrator LLM lines")
        calls = [r for r in lines if r.get("e") == "peer_backend_call" and isinstance(r.get("t"), (int, float))]
        in_flight = sorted(
            t for t, at in enters.items()
            for r in calls if r["t"] - float(r.get("latency_ms") or 0) / 1000.0 < at < r["t"]
        )  # fmt: skip
        check(f"{label}: no LLM call in flight at any ENTER", not in_flight, f"turns {sorted(set(in_flight))}")
        peak = max((r.get("input_tokens") or 0 for r in calls), default=0)
        check(f"{label}: the peak prompt is under n_ctx", peak < v.N_CTX, f"peak {peak} of {v.N_CTX} tokens")
        times = sorted(enters.items())
        reported.append(f"{label} turn seconds: {[round(b[1] - a[1], 1) for a, b in zip(times, times[1:])]}")
        aut = _by_turn(lines, enters, lambda r: r.get("e") == "sim_exec" and r.get("agent_id") == v.SIM_AUT_AGENT_ID)
        reported.append(f"{label} AUT sim_exec lines by turn (#1634: a turn with none still reads completed): {aut}")
        imagination = _by_turn(lines, enters, lambda r: r.get("e") == "sim_imagination")
        reported.append(f"{label} imagination and designer events by turn: {imagination}")
        echo = _by_turn(lines, enters, lambda r: r.get("e") == "sim_enrichment" and r.get("system") in ("nac", "atl"))
        reported.append(f"{label} NAc/ATL enrichment lines by turn (echo channels): {echo}")
        key, goal = v.keying_of("63c"), v.PROTOCOL["63c"]["phases"][1][1]
        watched = {k for t in (*v.EXP63C_CONTROL_TURNS, *v.EXP63C_CUE_TURNS) for k in v._exp63c_nongoal(
            v.EXP63C_LINES[1][t - 1], goal, key=key)} | {k for keys in v.EXP63C_ANSWER_KEYS.values() for k in keys}  # fmt: skip
        touched = sorted({k for r in lines if r.get("e") == "sim_imagination"
                          for k in set(key(json.dumps(r, default=str))) & watched})  # fmt: skip
        reported.append(
            f"{label} imagination/designer lines holding a control or planted key (never C5): {touched or 'none'}"
        )
    base, gate = phases  # 63c: phase 1 holds the planted facts
    base_records = v.store_records(base["store"])
    facts = {
        f: {m for m, rec in base_records.items()
            if v.p_same_words(v.p_input_text(rec)) == v.p_same_words(v.EXP63C_LINES[0][line - 1])}
        for f, line in v.EXP63C_FACT_LINES.items()
    }  # fmt: skip
    per_turn = v.turn_traces_63b(gate["lines"])
    for t in (1, 2, 6):  # the cue path's main way to show a fact before its cue
        hit = per_turn.get(t)
        ids = list(zip(v._list(hit[1].get("memory_ids")), v._list(hit[1].get("memory_paths")))) if hit else []
        shown = sorted(f for f, members in facts.items() for m, _p in ids if m in members)
        reported.append(f"phase 2 turn {t}: facts surfaced before their cue: {shown or 'none'} (paths {ids})")
    sizes = {t: hit[1].get("hippocampus_size") for t, hit in per_turn.items() if hit}
    reported.append(f"phase 2 hippocampus_size by turn (the arrival plus the AUT's records): {sizes}")


def _smoke_arc(exp: str, home: Path, run_id: str) -> str | None:
    """The scripted arc the sim would pick for the goal (its repr), or None."""
    probe = (
        "import json\nfrom maxim.simulation.arcs import select_arc_for_goal\n"
        f"print(json.dumps({{'arc': repr(select_arc_for_goal({v.PROTOCOL[exp]['phases'][1][1]!r}))}}))\n"
    )
    arc = run_probe(probe, _probe_environment(exp, home=home, run_id=run_id), "arc").get("arc")
    return None if arc == "None" else arc


def smoke(args: argparse.Namespace) -> int:
    """``smoke --exp 63b`` (or 63c, 09b): the protocol's argv at 8 turns from a throwaway home, rows and copies in a temp directory,
    no marker and nothing under ``docs/experiments/data/``: one per candidate commit, never an attempt. Exit 0 only
    when every check holds; then ``preflight`` at the merged commit."""
    exp, mock = args.exp, bool(args.mock)
    if v.experiment_of(exp) not in ("09b", "63b", "63c"):
        print("REFUSED: the smoke is Exp 09b's, 63b's and 63c's pre-marker instrument check", file=sys.stderr)
        return 2
    if args.write_experiment_results:
        print("REFUSED: a smoke writes no committed evidence", file=sys.stderr)
        return 2
    out = Path(tempfile.mkdtemp(prefix="o19-smoke-"))
    rows_file = out / "rows.jsonl"
    home = fresh_home()
    try:
        try:
            _provenance.assert_repo_interpreter(REPO_ROOT, sys.executable, exempt=mock)
            provenance = _provenance.executed_code_provenance(REPO_ROOT, sys.executable, out_path=rows_file)
            run_id = _provenance.harness_run_id()
            check_argv_parses(exp)
            check_scripts(exp)
            check_keying(exp)
            check_host_identity()
            stamps, arc = {}, None
            if v.experiment_of(exp) != "09b":  # Exp 63's C4' and its arc check
                stamps = {"memory_strategy": check_memory_strategy(home, exp, run_id=run_id)}
                arc = _smoke_arc(exp, home, run_id)
            gguf, read_served = "", None
            if not mock:
                gguf = check_model_config(home, exp, run_id=run_id)["model_path"]
                check_gguf_identity(exp, gguf)
                check_chat_format(home, exp, gguf, run_id=run_id)
                check_port_free(v.SIM_PORT)
                read_served = served_reader()
        except _provenance.ProvenanceError as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 3
        except (Refused, OSError, ImportError, ValueError, subprocess.SubprocessError) as exc:
            print(f"REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        code = run_attempt(
            args, exp, mock, rows_file, provenance, run_id, 0, home, gguf, read_served, None, stamps, smoke=True
        )
    finally:
        shutil.rmtree(home, ignore_errors=True)
    checks, reported = smoke_checks(exp, out, read_rows(rows_file), arc)
    for label, ok, detail in checks:
        print(f"  [{'ok' if ok else 'STOP'}] {label}" + (f": {detail}" if detail else ""))
    for line in reported:
        print(f"  [report] {line}")
    print(f"smoke outputs (never committed): {out}")
    return 0 if code == 0 and checks and all(ok for _l, ok, _d in checks) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "preflight", "smoke"])
    ap.add_argument("--exp", required=True, choices=sorted(v.PROTOCOL))
    ap.add_argument("--write-experiment-results", action="store_true")
    ap.add_argument("--mock", action="store_true", help="offline end to end: fabricated sims, a temp rows file")
    ap.add_argument("--timeout-s", type=float, default=3 * 3600.0, help="per phase")
    args = ap.parse_args(argv)
    return smoke(args) if args.command == "smoke" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
