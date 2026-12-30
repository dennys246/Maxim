#!/usr/bin/env python3
"""One shared waiter for the development box's test slots: start a full suite or a prepr/mypy run when it fits.

    python3 scripts/box_quiet.py status
    python3 scripts/box_quiet.py wait [--critical] [--kind suite|check] [--weight N] -- <command...>

The box rule (docs/agents/ci-testing.md §4, owner 2026-10-27): at most TWO full suites at once, and no prepr or mypy
beside any other counted suite or check. So a SUITE fits when fewer than two suites and no check are running, and a
CHECK (prepr, mypy) fits only when nothing counted is running. ``wait`` blocks until its command fits, starts it, and
exits with its status (128+N if a signal N killed it). The box is the only machine counted; the rig's own cap is
not.

Priority (owner 2026-11-03): use the box EFFICIENTLY for the next release. A waiter starts the moment its command
fits; nothing running is ever stopped. ``--critical`` marks work the next release waits on. Two owner rulings bound
"never idle a slot":
- while a critical CHECK waits, no new suite starts: the box drains for it (a new suite would add a whole ~40 min
  run to the critical check's wait, and a prepr takes minutes);
- a check that has waited ``DRAIN_AFTER_S`` (10 min) also drains the box, so prepr is never starved by steady suite
  traffic. It holds back only non-critical suites that queued after it; a critical suite still goes.
The whole order is ONE rank: critical checks, then critical suites, then everything else in queue order. A later
waiter may use a slot that an earlier one cannot, unless the earlier one is critical or has waited 10 minutes: then
the box drains for it. That covers a suite too heavy for the room left (#1645) as well as a check. So the top-ranked
waiter starts the moment it fits, and nothing non-critical that queued later passes one that has waited 10 minutes.
Critical work can still hold non-critical work back for as long as it keeps coming.

Queue order among the non-critical is the owner's ruling of 2026-12-29, which narrows the one of 2026-11-03. Before, a
check that had waited 10 minutes passed every non-critical suite, however long the suite had waited, and a steady
check stream held suites back for over an hour. Now such a check waits for the suites that queued before it.

Every waiter must rank by the same rules, or two can wait for each other on an empty box: under the old rules an
older suite yields to an aged check, under these the check yields to the older suite. The queue is shared by every
worktree and each may run its own copy of this file, so a ticket records its rules (``RANK_RULES``), and while any
live ticket has older ones, everyone uses the older order. Sessions on the box should therefore all call one updated
copy, ``<main checkout>/.worktrees/readiness-main/scripts/box_quiet.py``. An older copy also ignores a claim's weight
and pytest's ``-n``, so it can still start a suite beside a run that fills the box.

Why a script of its own: the state is shared by every session and worktree on the box, and today's callers launch
``suite_at_commit.sh`` and ``prepr.sh`` directly, so neither script can see the other sessions' waiters. Backlog M85
moves the call inside them. Four hand-written ``pgrep -f`` waiters matched their own command line or each other's
(2026-11-02/03, one mutual deadlock of about 4 h), and several "wait for an idle box" waiters could see idle in the
same poll and all start.

Inputs and how each could lie:

- ``ps`` argv: a waiter's own argv CONTAINS the command it will run (``... wait -- bash scripts/suite_at_commit.sh``).
  Only a process's own program classifies it (argv[0], or the script/module after one interpreter, ``env NAME=value``
  words and interpreter flags), never a later word. Interpreter names are case-folded: macOS framework Pythons show
  as ``.../MacOS/Python``. ``prepr.sh`` execs ``python3 .../prepr.py``, so a running prepr is matched by
  ``prepr.py``.
- One run, many processes: a suite is ``suite_at_commit.sh`` plus its pytest child, and prepr runs mypy. A classified
  process with a classified (or claimed) ancestor is counted once, under the top-most.
- A sharded suite (#1645): ``scripts/run_fast_suite.py --shards N`` runs N pytest processes, so it WEIGHS N against
  ``MAX_SUITES``, not 1 (its top-most process) and not N + 1 (the runner plus its children). The weight is the
  largest ``--shards N`` in the counted process's own argv or any descendant's (``suite_at_commit.sh --shards N``
  passes it down), else 1; a queued waiter's weight is read from the command it will run. A suite heavier than the
  cap starts only on a box with nothing else counted.
- An xdist suite: ``pytest -n N`` runs N workers and weighs N; ``-n auto`` and ``-n logical`` weigh the core count,
  read when the decision is made. Not seen: ``-n`` from ``PYTEST_ADDOPTS`` or an ini file, ``-n`` inside combined
  short flags, ``--tx N*popen``, ``--maxprocesses`` and ``PYTEST_XDIST_AUTO_NUM_WORKERS``.
- A wrapper script hides its pytest's ``-n`` until that pytest starts. ``prepush.sh`` (Maxim-Overdrive's gate, which
  runs ``-n auto`` last) weighs the core count by name; for any other, pass ``wait --weight N``. The ticket and the
  claim carry it, and it can only raise the weight read from argv.
- What a full suite is: pytest whose positional arguments include a path whose last part is ``tests`` (or ``.``), or
  none at all (``testpaths``). Values of pytest's value-taking flags (``-k tests``) are not positional, and since
  ``ps`` drops quoting, a bare word (``slow`` from ``-m "not slow"``) is not a path either; a path must contain ``/``
  or ``::``, end in ``.py``, or be ``tests`` or ``.``. (``pytest src`` therefore counts as a suite: it errs toward
  waiting.) A narrow
  ``pytest tests/unit/x.py`` is not counted, and neither is a standalone mypy (an editor's), unless it carries
  ``run_mypy_public.sh``'s flags (that script execs mypy, so its own name never stays in ``ps``) or runs under a
  counted run.
- Two waiters deciding at once: the decision and the launch happen under an exclusive ``flock`` (the kernel drops it
  when its holder dies, so there is no stale-lock takeover to race), and the launched child is written as a CLAIM
  before the lock is released, so the next waiter counts it before ``ps`` shows its argv.
- Pid reuse: tickets and claims record their process's START TIME from ``ps``; one whose pid is gone, or now has a
  different start time, is dropped. An exec in the child (``prepr.sh`` -> ``prepr.py``) keeps the pid and start time,
  so the claim survives it.
- Half-written state: files are written to a ``.tmp`` name and ``os.replace``d, and readers see only ``*.json``.
  Tickets are written and stale files removed under the lock; ``status`` takes the lock and never removes anything.
- Signals: SIGTERM/SIGHUP to the waiter are forwarded to its child, and the waiter waits for the child before it
  removes the claim, so a stopped waiter neither orphans a running suite nor uncounts one still shutting down.
- Waiters that do not use this script are still counted while running (by argv); they just do not queue.
- Truncated argv: Linux procps cuts ``args`` to a terminal width when it finds one (a waiter's inherited stderr), which
  hid a claimed child's argv and let two checks start together on Linux; ``ps -ww`` (procps and BSD) never truncates.
- The waiter's own process tree: it and its ancestors are never counted (``running(own_pid=)``), or a waiter run
  from inside a full suite (its tests in CI) counts that suite and waits for itself forever.
- A repeated waiter (#1760): a harness that kills the shell around a waiter leaves the waiter itself alive, orphaned
  and still queued, so a caller who re-queues after the "failed" shell adds a second waiter for the same run (two
  4 h suites for one commit). Tickets and claims record the command's argv and the waiter's real cwd, and ``wait``
  refuses (exit ``DUPLICATE_EXIT``), under the lock that writes its ticket, while a live ticket or claim has the same
  argv and cwd; ``--allow-duplicate`` is the deliberate repeat. A file written before #1760 has no argv and never
  matches. ``status`` prints each entry's cwd and command. The identity is the argv as typed (owner, #1760), so a
  command that resolves HEAD when it STARTS (a bare ``suite_at_commit.sh``, ``prepr.sh``) repeats an earlier run from
  that directory even after a new commit: pass ``suite_at_commit.sh`` an explicit SHA. 75 is the waiter's refusal,
  never the child's status (no child it runs today exits 75); the stderr line starts ``box_quiet: refused``.

State lives in ``~/.cache/maxim-box-quiet`` (shared by every worktree and session of this user), or ``--state-dir``.
These files are not persisted data (throwaway coordination state; CC3 and ``_format_version`` do not apply).
Standard library only.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: _child_env (#1593)
from _child_env import child_env  # noqa: E402

MAX_SUITES = 2
DRAIN_AFTER_S = 600.0
SUITE, CHECK = "suite", "check"
RANK_RULES = 2  # which order a waiter follows (module docstring); a ticket without one was written by rules 1
DUPLICATE_EXIT = 75  # EX_TEMPFAIL: the same run is already queued or running (#1760)
DEFAULT_STATE = Path.home() / ".cache" / "maxim-box-quiet"
SELF = "box_quiet.py"
_INTERPRETER = re.compile(r"^(python[0-9.]*|bash|sh|zsh|dash)$")
_PY_FLAGS_WITH_VALUE = {"-X", "-W", "-Q"}
_SHELL_FLAGS_WITH_VALUE = {"-o", "-O"}
_ENV_FLAGS_WITH_VALUE = {"-u", "-C"}
_PYTEST_FLAGS_WITH_VALUE = {
    "-k", "-m", "-p", "-c", "-o", "-W", "-n", "--numprocesses", "--rootdir", "--confcutdir", "--basetemp", "--ignore", "--ignore-glob",
    "--deselect", "--junitxml", "--cov", "--cov-report", "--cov-config", "--maxfail", "--durations", "--timeout",
    "--log-level", "--log-file", "--tb", "-r", "--capture", "--import-mode", "--override-ini",
}  # fmt: skip


@dataclass(frozen=True)
class Proc:
    """One ``ps`` row; not persisted (CC3 n/a)."""

    pid: int
    ppid: int
    started: str
    argv: tuple[str, ...]


# Wrapper scripts whose last step is ``pytest -n auto``, which their own argv does not show.
_ALL_CORES_WRAPPERS = frozenset({"prepush.sh"})

# The flags scripts/run_mypy_public.sh's ``exec mypy`` passes (test_box_quiet reads them from the script).
_MYPY_PUBLIC_SIGNATURE = frozenset({"--follow-imports=silent", "--warn-unused-ignores"})


def _program(argv: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """The program a process runs and its own arguments: past ``env NAME=value`` and one interpreter with its flags."""
    rest = list(argv)
    if rest and os.path.basename(rest[0]) == "env":
        rest = rest[1:]
        while rest and ("=" in rest[0] or rest[0].startswith("-")):
            flag = rest.pop(0)
            if flag in _ENV_FLAGS_WITH_VALUE and rest:
                rest.pop(0)
    if not rest:
        return "", ()
    head = os.path.basename(rest[0])
    if not _INTERPRETER.match(head.lower()):
        return head, tuple(rest[1:])
    rest = rest[1:]
    with_value = _PY_FLAGS_WITH_VALUE if head.lower().startswith("python") else _SHELL_FLAGS_WITH_VALUE
    while rest and rest[0].startswith("-"):
        flag = rest.pop(0)
        if flag == "-m" and rest:
            return rest[0], tuple(rest[1:])
        if flag == "-c":
            return "", ()  # inline code: nothing we classify
        if flag in with_value and rest:
            rest.pop(0)
    if rest:
        return os.path.basename(rest[0]), tuple(rest[1:])
    return head, ()


def _pytest_positionals(args: tuple[str, ...]) -> list[str]:
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a.startswith("-"):
            skip = a in _PYTEST_FLAGS_WITH_VALUE
        else:
            out.append(a)
    return out


def _looks_like_path(word: str) -> bool:
    """``ps`` drops quoting, so ``-m "not slow"`` arrives as ``-m not slow``: a bare word is an expression's, not a path."""
    return "/" in word or "::" in word or word.endswith(".py") or word in ("tests", ".")


def classify(argv: tuple[str, ...]) -> str | None:
    """SUITE, CHECK or None for one process, from its own program only (never a later word of a waiter's argv)."""
    prog, args = _program(argv)
    if prog == "suite_at_commit.sh":
        return SUITE
    if prog == "run_fast_suite.py":
        return None if "--check-map" in args else SUITE  # --check-map is a lint (the lint job's), not a suite
    if prog in ("pytest", "py.test"):
        pos = [a for a in _pytest_positionals(args) if _looks_like_path(a)]
        if not pos or any(os.path.basename(os.path.normpath(a)) in ("tests", ".") for a in pos):
            return SUITE
        return None
    if prog in ("prepr.py", "prepr.sh", "run_mypy_public.sh"):
        return CHECK
    if prog == "mypy" and _MYPY_PUBLIC_SIGNATURE <= set(args):
        return CHECK  # run_mypy_public.sh execs mypy, so the wrapper's own name is gone within milliseconds
    return None


def _whole(value: object) -> int:
    """A process count from argv or a state file: 1 to 999999 (a larger one is 999999, so it still needs an idle box),
    and 1 for anything else. It never raises, because one odd process or file on the box would otherwise stop every
    waiter."""
    digits = str(value)
    if not re.fullmatch(r"[0-9]+", digits):
        return 1
    return max(1, int(digits)) if len(digits) <= 6 else 999_999


def _kind(value: object) -> str:
    """A ticket's or claim's kind; ValueError for any other, so the file reads as unreadable instead of raising later."""
    if value not in (SUITE, CHECK):
        raise ValueError(f"unknown kind {value!r}")
    return str(value)


def _xdist_workers(args: tuple[str, ...]) -> int:
    """pytest-xdist's worker count from ``-n N``, ``-nN``, ``-n=N`` or ``--numprocesses[=]N``; the last one wins."""
    value = ""
    for i, a in enumerate(args):
        if a in ("-n", "--numprocesses"):
            value = args[i + 1] if i + 1 < len(args) else ""
        elif a.startswith("--numprocesses="):
            value = a.split("=", 1)[1]
        elif re.fullmatch(r"-n=?(\d+|auto|logical)", a):
            value = a[2:].lstrip("=")
    if value in ("auto", "logical"):
        return os.cpu_count() or 1
    return _whole(value)


def weight(argv: tuple[str, ...]) -> int:
    """How many pytest processes one process's own run is: ``--shards N`` for the sharded runner or the suite script
    that passes it down, xdist's ``-n`` for pytest, else 1. A malformed value weighs 1 (its program refuses it)."""
    prog, args = _program(argv)
    if prog in ("pytest", "py.test"):
        return _xdist_workers(args)
    if prog in _ALL_CORES_WRAPPERS:
        return os.cpu_count() or 1
    if prog not in ("suite_at_commit.sh", "run_fast_suite.py"):
        return 1
    for i, a in enumerate(args):
        if a == "--shards" and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith("--shards="):
            value = a.split("=", 1)[1]
        else:
            continue
        return _whole(value)
    return 1


def read_ps() -> list[Proc]:
    """Every process with its start time. ``lstart`` is five words (``Mon Nov  3 16:00:00 2026``)."""
    out = subprocess.run(
        ["ps", "-ww", "-axo", "pid=,ppid=,lstart=,args="],  # -ww: Linux procps cuts args to a width otherwise
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "LC_ALL": "C"},
    ).stdout
    procs = []
    for line in out.splitlines():
        parts = line.split(None, 7)
        if len(parts) < 8:
            continue
        procs.append(Proc(int(parts[0]), int(parts[1]), " ".join(parts[2:7]), tuple(parts[7].split())))
    return procs


def scoped(procs: list[Proc], only: str | None) -> list[Proc]:
    """Tests run inside a full suite on a shared box: ``--only-matching`` counts only their own processes."""
    if only is None:
        return procs
    me = os.getpid()
    return [p for p in procs if p.pid == me or only in " ".join(p.argv)]


def running(
    procs: list[Proc], claims: dict[int, str], *, own_pid: int, claimed_weights: dict[int, int] | None = None
) -> dict[str, dict[int, int]]:
    """The runs in progress by kind, each counted once (``{pid: weight}``): claims first, then argv-classified top-most
    processes. A run's weight is the largest :func:`weight` in its own process or any descendant (a sharded suite), or
    its claim's own (``claimed_weights``) if that is larger.

    ``own_pid`` (the caller, required so no call site can forget it) and its ancestors are never counted: a waiter
    started inside a run (a test of this script inside a full suite) cannot wait for that run to end."""
    by_pid = {p.pid: p for p in procs}
    children: dict[int, list[int]] = {}
    for p in procs:
        if p.ppid != p.pid:
            children.setdefault(p.ppid, []).append(p.pid)

    def run_weight(pid: int) -> int:
        best, todo, seen = 1, [pid], set()
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in by_pid:
                best = max(best, weight(by_pid[cur].argv))
            todo += children.get(cur, [])
        return best

    def ancestors(pid: int):
        seen = set()
        cur = by_pid.get(pid)
        while cur is not None and cur.ppid not in seen and cur.ppid != cur.pid:
            seen.add(cur.ppid)
            yield cur.ppid
            cur = by_pid.get(cur.ppid)

    mine = {own_pid, *ancestors(own_pid)}
    kinds = {p.pid: (None if p.pid in mine else classify(p.argv)) for p in procs}
    claims = {pid: kind for pid, kind in claims.items() if pid not in mine}  # a waiter nested in a claimed run
    out: dict[str, dict[int, int]] = {SUITE: {}, CHECK: {}}
    for pid, kind in claims.items():
        out[kind][pid] = max(run_weight(pid), (claimed_weights or {}).get(pid, 1))
    for p in procs:
        kind = kinds[p.pid]
        if kind is None or p.pid in claims:
            continue
        if any(a in claims or kinds.get(a) is not None for a in ancestors(p.pid)):
            continue
        out[kind][p.pid] = run_weight(p.pid)
    return out


def suite_load(now: dict[str, dict[int, int]]) -> int:
    """The running suites' total weight (a ``--shards N`` suite counts N)."""
    return sum(now[SUITE].values())


def fits(kind: str, now: dict[str, dict[int, int]], need: int = 1) -> bool:
    """The box rule in weights: a suite of weight ``need`` fits while the load stays within MAX_SUITES (one heavier
    than the cap only on an otherwise empty box) and no check runs; a check fits only on an empty box."""
    load, checks = suite_load(now), len(now[CHECK])
    if kind == SUITE:
        return checks == 0 and (load + need <= MAX_SUITES or load == 0)
    return load == 0 and checks == 0


@dataclass(frozen=True)
class Ticket:
    """A queued waiter; a throwaway coordination file, not persisted data (CC3 n/a)."""

    critical: bool
    queued_ns: int
    pid: int
    kind: str
    started: str = ""
    weight: int = 1  # the command's own weight (``--shards N``, ``-n N``, ``--weight N``); 1 in one before #1645
    cmd: tuple[str, ...] = ()  # what it will run, and the waiter's real cwd; empty before #1760, so it never matches
    cwd: str = ""
    rules: int = RANK_RULES

    @property
    def order(self) -> tuple[int, int, int]:
        return (0 if self.critical else 1, self.queued_ns, self.pid)

    @property
    def name(self) -> str:
        return f"{self.order[0]}-{self.queued_ns:020d}-{self.pid}.json"


def _aged(t: Ticket, now_ns: int) -> bool:
    """It has waited ``DRAIN_AFTER_S``: the box drains for it."""
    return now_ns - t.queued_ns >= DRAIN_AFTER_S * 1e9


def _rank(t: Ticket, now_ns: int, rules: int = RANK_RULES) -> tuple[int, int, int]:
    """The single precedence order (module docstring): critical checks, critical suites, then queue order. Under
    ``rules`` 1 an aged check also passes every non-critical suite; delete that branch once no rules-1 copy is left."""
    if t.critical:
        tier = 0 if t.kind == CHECK else 1
    else:
        tier = 2 if rules < 2 and t.kind == CHECK and _aged(t, now_ns) else 3
    return (tier, t.queued_ns, t.pid)


def may_start(me: Ticket, queue: list[Ticket], now: dict[str, dict[int, int]], now_ns: int | None = None) -> bool:
    """Whether ``me`` starts now: it fits, and no waiter ranked ahead of it could start instead or has the box
    draining for it (it is critical or has aged)."""
    if not fits(me.kind, now, me.weight):
        return False
    now_ns = time.time_ns() if now_ns is None else now_ns
    rules = min([me.rules, *(t.rules for t in queue)])  # one order for everyone, or two waiters can hold each other
    mine = _rank(me, now_ns, rules)
    ahead = [t for t in queue if t.pid != me.pid and _rank(t, now_ns, rules) < mine]
    return not any(t.critical or _aged(t, now_ns) or fits(t.kind, now, t.weight) for t in ahead)


class Lock:
    """An exclusive ``flock`` on ``<state>/lock``: held for one decide-and-launch step; the kernel frees it on death."""

    def __init__(self, state: Path):
        self.path = state / "lock"
        self.fd = -1

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


def _write_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


def _started(procs: list[Proc]) -> dict[int, str]:
    return {p.pid: p.started for p in procs}


def _load_queue(state: Path, procs: list[Proc], prune: bool) -> list[Ticket]:
    """Live tickets: the pid still runs with the recorded start time. ``prune`` (under the lock) removes the rest."""
    started = _started(procs)
    out = []
    for f in sorted((state / "queue").glob("*.json")):
        try:
            d = json.loads(f.read_text())
            t = Ticket(bool(d["critical"]), int(d["queued_ns"]), int(d["pid"]), _kind(d["kind"]), str(d["started"]),
                       _whole(d.get("weight", 1)), tuple(map(str, d.get("cmd", ()))), str(d.get("cwd", "")),
                       _whole(d.get("rules", 1)))  # fmt: skip
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as e:
            print(f"box_quiet: unreadable ticket {f.name}: {e}", file=sys.stderr)
            if prune:
                f.unlink(missing_ok=True)
            continue
        if started.get(t.pid) == t.started:
            out.append(t)
        elif prune:
            f.unlink(missing_ok=True)
    return out


def _claim_records(state: Path, procs: list[Proc], prune: bool) -> list[dict]:
    """Live claims as ``{pid, kind, cmd, cwd, weight}`` (``cmd`` empty for one written before #1760; ``weight`` 1 for
    one that has none)."""
    started = _started(procs)
    out = []
    for f in (state / "claims").glob("*.json"):
        try:
            d = json.loads(f.read_text())
            rec = {"pid": int(d["pid"]), "kind": _kind(d["kind"]), "cmd": tuple(map(str, d.get("cmd", ()))),
                   "cwd": str(d.get("cwd", "")), "weight": _whole(d.get("weight", 1))}  # fmt: skip
            when = str(d["started"])
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as e:
            print(f"box_quiet: unreadable claim {f.name}: {e}", file=sys.stderr)
            if prune:
                f.unlink(missing_ok=True)
            continue
        if started.get(rec["pid"]) == when:
            out.append(rec)
        elif prune:
            f.unlink(missing_ok=True)
    return out


def _count(procs: list[Proc], claims: list[dict]) -> dict[str, dict[int, int]]:
    """:func:`running` for this process, from claim records."""
    return running(procs, {r["pid"]: r["kind"] for r in claims}, own_pid=os.getpid(),
                   claimed_weights={r["pid"]: r["weight"] for r in claims})  # fmt: skip


def duplicate_of(state: Path, procs: list[Proc], cmd: tuple[str, ...], cwd: str, now_ns: int) -> str | None:
    """Why a waiter for ``cmd`` from ``cwd`` would repeat a live one (a queued ticket or a running claim), or None."""
    if not cmd:
        return None
    for t in _load_queue(state, procs, prune=True):
        if (t.cmd, t.cwd) == (cmd, cwd):
            return f"already queued by waiter pid {t.pid} ({(now_ns - t.queued_ns) / 1e9:.0f}s ago)"
    for r in _claim_records(state, procs, prune=True):
        if (r["cmd"], r["cwd"]) == (cmd, cwd):
            return f"already running as pid {r['pid']}"
    return None


def infer_kind(cmd: list[str]) -> str | None:
    return classify(tuple(cmd))


def cmd_status(state: Path, only: str | None = None) -> int:
    for sub in ("queue", "claims"):
        (state / sub).mkdir(parents=True, exist_ok=True)
    with Lock(state):
        procs = scoped(read_ps(), only)
        claims = _claim_records(state, procs, prune=False)
        now = _count(procs, claims)
        queue = _load_queue(state, procs, prune=False)
    print(
        f"suites running: load {suite_load(now)}/{MAX_SUITES} {now[SUITE]} (pid: weight)   "
        f"checks running: {len(now[CHECK])} {list(now[CHECK])}"
    )
    now_ns = time.time_ns()
    if any(t.rules < RANK_RULES for t in queue):
        print("  an older copy of this script has a waiter queued: the older order applies until it starts")
    for t in sorted(queue, key=lambda t: t.order):
        waited = (now_ns - t.queued_ns) / 1e9
        flags = ("  CRITICAL" if t.critical else "") + ("  AGED" if _aged(t, now_ns) else "")
        print(f"  queued: {t.kind:5} pid {t.pid}  weight {t.weight}  waited {waited:.0f}s{flags}")
        print(f"          {_where(t.cwd, t.cmd)}")
    for r in sorted(claims, key=lambda r: r["pid"]):
        print(f"  claimed: {r['kind']:5} pid {r['pid']}  {_where(r['cwd'], r['cmd'])}")
    print(f"a suite fits now: {fits(SUITE, now)}   a check fits now: {fits(CHECK, now)}")
    return 0


def _where(cwd: str, cmd: tuple[str, ...]) -> str:
    return f"in {cwd or '?'}: {' '.join(cmd) or '? (written before #1760)'}"


def _run_child(child: subprocess.Popen) -> int:
    """Wait for the child, forwarding SIGTERM/SIGHUP to it; a Ctrl-C (which the child also gets) keeps waiting."""

    def forward(signum, _frame):
        child.send_signal(signum)

    old = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        while True:
            try:
                rc = child.wait()
                break
            except KeyboardInterrupt:
                continue
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    return 128 - rc if rc < 0 else rc


def cmd_wait(state: Path, kind: str, critical: bool, cmd: list[str], poll_s: float, only: str | None = None,
             allow_duplicate: bool = False, min_weight: int = 1) -> int:  # fmt: skip
    for sub in ("queue", "claims"):
        (state / sub).mkdir(parents=True, exist_ok=True)
    child = None
    cwd = os.path.realpath(os.getcwd())
    with Lock(state):
        procs = read_ps()
        me = Ticket(critical, time.time_ns(), os.getpid(), kind, _started(procs).get(os.getpid(), ""),
                    max(weight(tuple(cmd)), min_weight), tuple(cmd), cwd)  # fmt: skip
        dup = None if allow_duplicate else duplicate_of(state, procs, me.cmd, cwd, me.queued_ns)
        if dup is not None:
            print(f"box_quiet: refused, the same command from {cwd} is {dup}: {' '.join(cmd)}\n"
                  "  (a killed parent shell leaves its waiter alive; see `box_quiet.py status`, kill that pid to "
                  "replace it, or pass --allow-duplicate to run it twice)", file=sys.stderr, flush=True)  # fmt: skip
            return DUPLICATE_EXIT
        ticket = state / "queue" / me.name
        _write_atomic(ticket, {"critical": critical, "queued_ns": me.queued_ns, "pid": me.pid, "kind": kind,
                               "started": me.started, "weight": me.weight, "cmd": cmd, "cwd": cwd,
                               "rules": me.rules})  # fmt: skip
    announced = False
    try:
        while child is None:
            with Lock(state):
                procs = scoped(read_ps(), only)
                now = _count(procs, _claim_records(state, procs, prune=True))
                if may_start(me, _load_queue(state, procs, prune=True), now):
                    child = subprocess.Popen(cmd, env=child_env())  # no .pth-rewritten PYTHONPATH (#1593)
                    when = ""
                    for _ in range(50):  # ps lists the new pid within milliseconds; bounded, never a hang
                        when = _started(read_ps()).get(child.pid, "")
                        if when:
                            break
                        time.sleep(0.02)
                    claim = state / "claims" / f"{child.pid}.json"
                    _write_atomic(claim, {"pid": child.pid, "kind": kind, "started": when, "cmd": cmd, "cwd": cwd,
                                          "weight": me.weight})  # fmt: skip
                    ticket.unlink(missing_ok=True)
                    break
            if not announced:
                print(f"box_quiet: waiting to start a {kind}{' (critical)' if critical else ''}: {' '.join(cmd)}",
                      file=sys.stderr, flush=True)  # fmt: skip
                announced = True
            time.sleep(poll_s)
    finally:
        ticket.unlink(missing_ok=True)
    print(f"box_quiet: started {kind} pid {child.pid}", file=sys.stderr, flush=True)
    try:
        return _run_child(child)
    finally:
        claim.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state-dir", type=Path, default=DEFAULT_STATE)
    sub = ap.add_subparsers(dest="verb", required=True)
    sub.add_parser("status", help="what is running and queued, and what fits now")
    w = sub.add_parser("wait", help="start <command> when it fits; exit with its status")
    w.add_argument("--critical", action="store_true", help="work the next release waits on")
    w.add_argument("--kind", choices=(SUITE, CHECK), help="default: inferred from the command")
    w.add_argument("--weight", type=int, default=1, metavar="N",
                   help="pytest processes a wrapper script starts, when its own argv does not say (-n auto inside)")  # fmt: skip
    w.add_argument("--poll-s", type=float, default=20.0)
    w.add_argument("--allow-duplicate", action="store_true",
                   help="queue even while the same command from the same directory is queued or running")  # fmt: skip
    w.add_argument("cmd", nargs=argparse.REMAINDER)
    ap.add_argument("--only-matching", default=None, help=argparse.SUPPRESS)  # tests: count only their processes
    args = ap.parse_args(argv)
    if args.only_matching is not None and args.state_dir == DEFAULT_STATE:
        ap.error("--only-matching blinds the waiter to the box; it is for tests with their own --state-dir")
    if args.verb == "status":
        return cmd_status(args.state_dir, args.only_matching)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("wait needs a command after --")
    kind = args.kind or infer_kind(cmd)
    if kind is None:
        ap.error(f"cannot tell whether {cmd[0]!r} is a suite or a check: pass --kind")
    if args.weight < 1 or (kind == CHECK and args.weight != 1):
        ap.error("--weight is a suite's process count, 1 or more; a check always needs the box to itself")
    return cmd_wait(args.state_dir, kind, args.critical, cmd, args.poll_s, args.only_matching, args.allow_duplicate,
                    args.weight)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
