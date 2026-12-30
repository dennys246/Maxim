"""scripts/box_quiet.py: the shared box-slot waiter (two suites at most, no prepr/mypy beside any other run).

Each "how could this input lie" line in the module docstring has a test here: a waiter never counts itself, one run
is counted once, a narrow pytest is not a suite, the owner's priority rulings (critical tie-break, drain for a
critical or long-waiting check), pid reuse, and the lock/claim pair that stops two waiters starting into one slot.
"""

from __future__ import annotations

import itertools
import json
import os
import select
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import box_quiet as B

pytestmark = pytest.mark.timeout(60)  # a waiter that never fits hangs: fail it, never let it eat the CI job

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "box_quiet.py"
FRAMEWORK_PY = "/opt/homebrew/Cellar/python@3.14/3.14.6/Frameworks/Python.framework/Versions/3.14/Resources/Python.app/Contents/MacOS/Python"


def P(pid: int, ppid: int, cmd: str, started: str = "t0") -> B.Proc:
    return B.Proc(pid, ppid, started, tuple(cmd.split()))


@pytest.mark.parametrize(
    "cmd,kind",
    [
        ("bash scripts/suite_at_commit.sh 0df45262", B.SUITE),
        ("/bin/bash /Users/x/Maxim/scripts/suite_at_commit.sh --no-cov abc", B.SUITE),
        ("python -m pytest tests/ -q -m not slow --ignore=tests/integration/test_memory_hub.py", B.SUITE),
        ("/usr/bin/python3.12 -m pytest tests -q", B.SUITE),
        ("python -m pytest /Users/x/Maxim/.worktrees/a/tests/ -q", B.SUITE),
        ("python -m pytest ./tests", B.SUITE),
        ("python -X dev -W error -m pytest tests/", B.SUITE),
        ("env PYTHONPATH=/x/src python -m pytest tests/", B.SUITE),
        ("pytest -q", B.SUITE),  # testpaths = tests
        # ps drops quoting: -m "not slow" arrives as three words, and "slow" is not a path.
        ("python -m pytest -q -m not slow", B.SUITE),
        ("python -m pytest -k not slow and not integration tests/", B.SUITE),
        ("python -m pytest .", B.SUITE),
        ("bash -o pipefail scripts/suite_at_commit.sh abc", B.SUITE),
        ("env -u MAXIM_LOG_FILE PYTHONPATH=/x/src python -m pytest tests/", B.SUITE),
        (f"{FRAMEWORK_PY} -m pytest tests/", B.SUITE),
        ("python3 /Users/x/Maxim/scripts/prepr.py --no-pr", B.CHECK),
        (f"{FRAMEWORK_PY} /Users/x/Maxim/scripts/prepr.py", B.CHECK),
        ("bash scripts/prepr.sh", B.CHECK),
        ("bash scripts/run_mypy_public.sh", B.CHECK),
        # Not a full suite: a narrow pytest (even with -k tests), an editor's mypy, inline code, unrelated programs.
        ("python -m pytest tests/unit/test_box_quiet.py -q", None),
        ("python -m pytest -m not slow tests/unit/test_x.py", None),
        ("python -m pytest tests/unit/test_x.py::test_y", None),
        ("python -m pytest -k tests tests/unit/test_x.py", None),
        ("/x/.venv/bin/mypy src/maxim/foo.py", None),
        ("/x/.venv/bin/mypy src/maxim/foo.py --warn-unused-ignores", None),
        ("python3 -c import pytest", None),
        ("grep suite_at_commit.sh log.txt", None),
        ("shellcheck scripts/prepr.sh", None),
        ("", None),
    ],
)
def test_a_process_is_classified_by_its_own_program(cmd, kind):
    assert B.classify(tuple(cmd.split())) == kind


@pytest.mark.parametrize(
    "cmd",
    [
        # The self-matching waiter bug class (2026-11-02/03): the command it WILL run is in its argv.
        "python3 scripts/box_quiet.py wait --critical -- bash scripts/suite_at_commit.sh abc",
        f"{FRAMEWORK_PY} scripts/box_quiet.py wait -- python -m pytest tests/",
        "bash -c while pgrep -f ^(python[0-9.]* -m pytest |bash scripts/suite_at_commit\\.sh ) ; do sleep 60; done",
        "zsh -c sleep 60; bash scripts/prepr.sh",
    ],
)
def test_a_waiter_whose_argv_names_a_runner_is_not_counted(cmd):
    assert B.classify(tuple(cmd.split())) is None


def test_one_run_is_counted_once_under_its_top_most_process():
    procs = [
        P(100, 1, "bash scripts/suite_at_commit.sh abc"),
        P(101, 100, "python -m pytest tests/ -q"),
        P(200, 1, "python3 scripts/prepr.py"),
        P(201, 200, "bash scripts/run_mypy_public.sh"),
        P(300, 1, "python -m pytest tests/ -q"),  # a bare full suite, no wrapper
    ]
    now = B.running(procs, claims={}, own_pid=0)
    assert sorted(now[B.SUITE]) == [100, 300]
    assert list(now[B.CHECK]) == [200]


def test_a_waiter_never_counts_itself_or_the_run_it_was_started_inside():
    """CI hang (PR #1595, 2026-11-04): the in-process tests ran inside ``pytest tests/``, counted it, waited forever."""
    procs = [
        P(100, 1, "python -m pytest tests/ -x -q"),  # the suite the waiter runs inside
        P(101, 100, "python -m pytest tests/ -x -q"),  # the waiter itself (an in-process B.main)
        P(102, 101, "python -c import time"),  # its claimed child
        P(300, 1, "python -m pytest tests/ -q"),  # somebody else's suite still counts
    ]
    now = B.running(procs, claims={102: B.CHECK}, own_pid=101)
    assert list(now[B.SUITE]) == [300] and list(now[B.CHECK]) == [102]


def test_a_waiter_nested_in_a_claimed_run_does_not_wait_for_its_parent():
    """M85 moves the call inside prepr.sh: a waiter in a claimed prepr must not count that claim and wait forever."""
    procs = [
        P(10, 1, "bash"),
        P(11, 10, "python3 scripts/box_quiet.py wait -- bash scripts/prepr.sh"),
        P(12, 11, "bash scripts/prepr.sh"),  # the outer waiter's claimed child
        P(13, 12, "python3 scripts/box_quiet.py wait -- bash scripts/run_mypy_public.sh"),
        P(20, 1, "python3 scripts/prepr.py"),  # another session's check still counts
    ]
    now = B.running(procs, claims={12: B.CHECK}, own_pid=13)
    assert list(now[B.CHECK]) == [20]
    assert list(B.running(procs, claims={12: B.CHECK}, own_pid=99)[B.CHECK]) == [
        12,
        20,
    ]  # everyone else counts the claim


def test_ps_is_asked_for_untruncated_args(monkeypatch):
    """Linux procps cuts args to a width without -ww, which hid a claimed child and let two checks start together."""
    seen = []

    def fake_run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(B.subprocess, "run", fake_run)
    B.read_ps()
    assert "-ww" in seen[0]


def test_a_claimed_child_counts_before_ps_shows_it_and_its_descendants_are_not_recounted():
    procs = [P(500, 1, "bash"), P(501, 500, "python -m pytest tests/ -q")]
    now = B.running(procs, claims={500: B.SUITE, 777: B.CHECK}, own_pid=0)
    assert now[B.SUITE] == {500: 1}
    assert now[B.CHECK] == {777: 1}


@pytest.mark.parametrize(
    "suites,checks,suite_fits,check_fits",
    [(0, 0, True, True), (1, 0, True, False), (2, 0, False, False), (0, 1, False, False)],
)
def test_the_box_rule(suites, checks, suite_fits, check_fits):
    now = {B.SUITE: dict.fromkeys(range(suites), 1), B.CHECK: dict.fromkeys(range(checks), 1)}
    assert B.fits(B.SUITE, now) is suite_fits
    assert B.fits(B.CHECK, now) is check_fits


NOW = 10_000 * 10**9


def _claims(state, procs, prune):
    return {r["pid"]: r["kind"] for r in B._claim_records(state, procs, prune)}


def T(critical: bool, waited_s: float, pid: int, kind: str) -> B.Ticket:
    return B.Ticket(critical, NOW - int(waited_s * 1e9), pid, kind, "t0")


def _now(suites=0, checks=0, weights=()):
    """``suites`` running suites of weight 1, then one more per entry of ``weights`` (a sharded suite)."""
    running = dict.fromkeys(range(suites), 1) | {100 + i: w for i, w in enumerate(weights)}
    return {B.SUITE: running, B.CHECK: dict.fromkeys(range(checks), 1)}


def test_a_fitting_suite_goes_past_a_young_check_that_cannot_fit():
    # Efficiency: a non-critical check that has waited under 10 min does not idle the free suite slot.
    me, young = T(False, 1, 1, B.SUITE), T(False, 60, 2, B.CHECK)
    assert B.may_start(me, [me, young], _now(suites=1), NOW)


def test_a_check_waiting_ten_minutes_drains_the_box_of_new_non_critical_suites():
    me, old = T(False, 1, 1, B.SUITE), T(False, 601, 2, B.CHECK)
    assert not B.may_start(me, [me, old], _now(suites=1), NOW)
    # ... but a critical suite still goes past a non-critical draining check.
    crit = T(True, 1, 3, B.SUITE)
    assert B.may_start(crit, [crit, old], _now(suites=1), NOW)


def test_a_waiting_critical_check_drains_the_box_of_every_new_suite():
    crit_check = T(True, 1, 2, B.CHECK)
    for me in (T(False, 900, 1, B.SUITE), T(True, 900, 3, B.SUITE)):
        assert not B.may_start(me, [me, crit_check], _now(suites=1), NOW)


def test_an_older_suite_and_a_draining_check_never_hold_each_other_on_an_empty_box():
    """The hang the delta review found: an older suite waited for a draining check, which waited for the older suite."""
    old_suite, aged_check = T(False, 1200, 1, B.SUITE), T(False, 660, 2, B.CHECK)
    crit_suite, crit_check = T(True, 60, 3, B.SUITE), T(True, 30, 4, B.CHECK)
    cases = [
        (old_suite, aged_check),  # both have aged: queue order, so the suite
        (T(False, 660, 5, B.CHECK), T(False, 650, 6, B.SUITE)),  # the same with the check older
        (crit_check, crit_suite),  # a critical check goes first even if queued later
    ]
    for first, second in cases:
        queue = [first, second]
        assert B.may_start(first, queue, _now(), NOW) and not B.may_start(second, queue, _now(), NOW)


def _simulate(waiting, arrivals, minutes_by_kind, until_s):
    """Drive ``may_start`` as the waiters do, one decision at a time. ``waiting``: tickets there at t=0; ``arrivals``:
    ``{second: ticket}``. Returns ``[(second, pid)]`` in start order."""
    queue, running, started = list(waiting), {}, []
    for t in range(0, until_s, 20):
        queue += [k for s, k in arrivals.items() if t - 20 < s <= t]
        running = {pid: v for pid, v in running.items() if v[0] > t}
        for me in sorted(queue, key=lambda k: -k.pid):  # newest polls first: the order least kind to the oldest
            now = {k: {p: 1 for p, v in running.items() if v[1] == k} for k in (B.SUITE, B.CHECK)}
            if B.may_start(me, queue, now, NOW + int(t * 1e9)):
                queue.remove(me)
                running[me.pid] = (t + minutes_by_kind[me.kind] * 60, me.kind)
                started.append((t, me.pid))
    return started


def test_a_steady_check_stream_cannot_hold_a_waiting_suite_past_one_drain_cycle():
    """2026-12-29: a new check every 5 minutes, each running 11, held waiting suites for over an hour: every check that
    aged passed every suite. The suite now goes before any check that queued after it."""
    suite = T(False, 0, 1, B.SUITE)
    checks = {s: B.Ticket(False, NOW + int(s * 1e9), 100 + i, B.CHECK, "t0") for i, s in enumerate(range(0, 7200, 300))}
    busy = [T(False, 30, 50 + i, B.CHECK) for i in range(2)]  # two checks already queued ahead of it
    started = _simulate([suite, *busy], checks, {B.SUITE: 40, B.CHECK: 11}, 7200)
    at = {pid: t for t, pid in started}
    assert at[1] <= B.DRAIN_AFTER_S + 2 * 11 * 60 + 40  # it ages, and at most what queued before it goes first
    assert not [pid for t, pid in started if pid >= 100 and t < at[1]], "no check that queued later went first"


def test_a_steady_suite_stream_cannot_hold_a_waiting_check_past_one_drain_cycle():
    """The mirror case, the owner's 2026-11-03 ruling: suites arriving every 5 minutes, two running."""
    check = T(False, 0, 1, B.CHECK)
    busy = [T(False, 30, 50 + i, B.SUITE) for i in range(2)]
    suites = {s: B.Ticket(False, NOW + int(s * 1e9), 100 + i, B.SUITE, "t0") for i, s in enumerate(range(0, 7200, 300))}
    started = _simulate([check, *busy], suites, {B.SUITE: 40, B.CHECK: 11}, 9000)
    at = {pid: t for t, pid in started}
    assert at[1] <= 2 * 40 * 60 + 40


def test_an_aged_waiter_is_never_passed_by_a_later_non_critical_one():
    """An aged waiter and a later one, over kinds, weights and box states: the later one never starts."""
    for aged_kind in (B.SUITE, B.CHECK):
        for later_kind in (B.SUITE, B.CHECK):
            for waited, w1, w2 in itertools.product((1, 650), (1, 2, 8), (1, 2, 8)):
                aged = replace(T(False, 900, 1, aged_kind), weight=w1)
                later = replace(T(False, waited, 2, later_kind), weight=w2)
                for now in (_now(), _now(suites=1), _now(suites=2), _now(checks=1), _now(weights=(8,))):
                    assert not B.may_start(later, [aged, later], now, NOW), (aged, later, now)


def test_an_aged_suite_never_passes_critical_work():
    aged = T(False, 7200, 1, B.SUITE)
    for kind in (B.SUITE, B.CHECK):
        crit = T(True, 1, 2, kind)
        assert B.may_start(crit, [aged, crit], _now(), NOW) and not B.may_start(aged, [aged, crit], _now(), NOW)


def test_some_waiter_always_starts_on_an_empty_box():
    """Liveness over every mix of two or three waiters: the box is never idle while something waits."""
    kinds = [(c, w, k, 1) for c in (False, True) for w in (5, 700) for k in (B.SUITE, B.CHECK)]
    kinds += [(c, w, B.SUITE, 8) for c in (False, True) for w in (5, 700)]
    for n in (1, 2, 3):
        for combo in itertools.permutations(kinds, n):
            queue = [replace(T(c, w + i, 10 + i, k), weight=h) for i, (c, w, k, h) in enumerate(combo)]
            assert any(B.may_start(t, queue, _now(), NOW) for t in queue), combo


def _rules_1_may_start(me, queue, now):
    """The decision as every copy before RANK_RULES 2 makes it (frozen from 36880281e; it ignores ``rules``)."""

    def draining(t):
        return t.kind == B.CHECK and (t.critical or B._aged(t, NOW))

    def rank(t):
        return (0 if t.critical and draining(t) else 1 if t.critical else 2 if draining(t) else 3, t.queued_ns, t.pid)

    if not B.fits(me.kind, now, me.weight):
        return False
    for t in queue:
        if t.pid == me.pid or rank(t) >= rank(me):
            continue
        heavier = me.kind == t.kind == B.SUITE and t.weight > me.weight and (t.critical or B._aged(t, NOW))
        if B.fits(t.kind, now, t.weight) or (me.kind == B.SUITE and draining(t)) or heavier:
            return False
    return True


def test_old_and_new_copies_in_one_queue_never_hang_an_empty_box():
    """The queue is shared by worktrees that run different copies. An older old-copy suite yields to an aged check; the
    new rules alone make the check yield to the suite, and neither would start."""
    kinds = [(c, w, k, r) for c in (False, True) for w in (5, 700) for k in (B.SUITE, B.CHECK) for r in (1, 2)]
    for n in (2, 3):
        for combo in itertools.product(kinds, repeat=n):
            queue = [replace(T(c, w - i, 10 + i, k), rules=r) for i, (c, w, k, r) in enumerate(combo)]
            go = [t for t in queue if (_rules_1_may_start(t, queue, _now()) if t.rules == 1
                                       else B.may_start(t, queue, _now(), NOW))]  # fmt: skip
            assert len(go) == 1, combo


def test_a_ticket_without_rules_reads_as_the_old_ones(tmp_path):
    s = _state(tmp_path)
    base = {"critical": False, "kind": "suite", "started": "t0"}
    (s / "queue" / "a.json").write_text(json.dumps({**base, "queued_ns": 1, "pid": 1}))
    (s / "queue" / "b.json").write_text(json.dumps({**base, "queued_ns": 2, "pid": 2, "rules": 2}))
    assert [t.rules for t in B._load_queue(s, [P(1, 0, "x"), P(2, 0, "y")], prune=False)] == [1, 2]


def test_ctrl_c_to_the_waiter_keeps_waiting_for_its_child():
    class Child:
        calls = 0

        def wait(self):
            Child.calls += 1
            if Child.calls == 1:
                raise KeyboardInterrupt  # the terminal sent Ctrl-C to the process group: the child gets it too
            return 3

        def send_signal(self, _signum):
            pass

    assert B._run_child(Child()) == 3 and Child.calls == 2


def test_an_earlier_waiter_that_fits_goes_first_and_an_unfit_one_never_holds_a_slot():
    first, second = T(False, 50, 1, B.SUITE), T(False, 10, 2, B.SUITE)
    assert not B.may_start(second, [first, second], _now(), NOW)
    assert B.may_start(first, [first, second], _now(), NOW)
    crit_suite, normal_check = T(True, 1, 3, B.SUITE), T(False, 50, 4, B.CHECK)
    assert not B.may_start(normal_check, [normal_check, crit_suite], _now(), NOW)  # critical first on an empty box
    assert B.may_start(crit_suite, [normal_check, crit_suite], _now(), NOW)


def test_nothing_starts_past_the_cap():
    me = T(True, 1, 1, B.SUITE)
    assert not B.may_start(me, [me], _now(suites=2), NOW)


def _state(tmp_path: Path) -> Path:
    for sub in ("queue", "claims"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return tmp_path


def test_a_ticket_or_claim_whose_pid_was_reused_is_dropped(tmp_path):
    s = _state(tmp_path)
    t = B.Ticket(False, 1, 4242, B.SUITE, "Mon Nov  3 10:00:00 2026")
    (s / "queue" / t.name).write_text(json.dumps({"critical": False, "queued_ns": 1, "pid": 4242, "kind": "suite",
                                                  "started": t.started}))  # fmt: skip
    (s / "claims" / "4242.json").write_text(json.dumps({"pid": 4242, "kind": "suite", "started": t.started}))
    reused = [P(4242, 1, "python3 scripts/box_quiet.py wait -- x", started="Mon Nov  3 17:00:00 2026")]
    # Reading without pruning (status) removes nothing; the pruning read (under the waiter's lock) does.
    assert B._load_queue(s, reused, prune=False) == [] and _claims(s, reused, prune=False) == {}
    assert len(list((s / "queue").iterdir())) == 1 and len(list((s / "claims").iterdir())) == 1
    assert B._load_queue(s, reused, prune=True) == [] and _claims(s, reused, prune=True) == {}
    assert list((s / "queue").iterdir()) == [] and list((s / "claims").iterdir()) == []


def test_a_live_claim_survives_an_exec_in_its_child(tmp_path):
    s = _state(tmp_path)
    (s / "claims" / "77.json").write_text(json.dumps({"pid": 77, "kind": "check", "started": "t0"}))
    after_exec = [P(77, 1, "python3 scripts/prepr.py")]  # was `bash scripts/prepr.sh`; same pid, same start
    assert _claims(s, after_exec, prune=True) == {77: B.CHECK}


def test_a_half_written_file_is_never_read(tmp_path):
    s = _state(tmp_path)
    (s / "queue" / "1-00000000000000000001-9.json.tmp").write_text('{"crit')
    assert B._load_queue(s, [], prune=True) == []
    assert (s / "queue" / "1-00000000000000000001-9.json.tmp").exists()


def test_the_lock_is_exclusive_and_freed_when_its_holder_dies(tmp_path):
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import fcntl,os,sys,time;fd=os.open(sys.argv[1],os.O_RDWR|os.O_CREAT);fcntl.flock(fd,fcntl.LOCK_EX);"
         "print('held',flush=True);time.sleep(30)", str(tmp_path / "lock")],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline().strip() == "held"
        got = threading.Event()

        def take():
            with B.Lock(tmp_path):
                got.set()

        th = threading.Thread(target=take, daemon=True)
        th.start()
        assert not got.wait(0.5)  # blocked while the holder lives
        holder.kill()
        assert got.wait(5)  # the kernel freed it: no stale-lock takeover to race
    finally:
        holder.kill()
        holder.wait()


def test_wait_runs_the_command_and_returns_its_status(tmp_path):
    rc = B.main(["--state-dir", str(tmp_path), "--only-matching", "SystemExit(7)", "wait", "--kind", "check", "--",
                 sys.executable, "-c", "raise SystemExit(7)"])  # fmt: skip
    assert rc == 7
    assert list((tmp_path / "queue").glob("*.json")) == [] and list((tmp_path / "claims").glob("*.json")) == []


def test_a_child_killed_by_a_signal_returns_128_plus_the_signal(tmp_path):
    rc = B.main(["--state-dir", str(tmp_path), "--only-matching", "signal.SIGTERM", "wait", "--kind", "check", "--",
                 sys.executable, "-c", "import os,signal; os.kill(os.getpid(), signal.SIGTERM)"])  # fmt: skip
    assert rc == 128 + 15


def test_two_waiters_for_one_slot_never_start_together(tmp_path):
    """The race the hand-written idle waiters had: both see a free slot in the same poll. The lock + claim serialise it.

    Two real waiter processes; each child marks itself present FIRST, then looks for another mark, so two children
    running at once always see each other (a deletion probe of the claim write fails this every time)."""
    marks = tmp_path / "marks"
    marks.mkdir()
    prog = (
        "import os,sys,time,pathlib;d=pathlib.Path(sys.argv[1]);(d/str(os.getpid())).write_text('x');time.sleep(0.8);"
        "n=len(list(d.iterdir()))-1;(d/str(os.getpid())).unlink();sys.exit(n)"
    )
    cmd = [sys.executable, str(SCRIPT), "--state-dir", str(tmp_path / "s"), "--only-matching", str(marks), "wait",
           "--kind", "check", "--poll-s", "0.05", "--allow-duplicate", "--", sys.executable, "-c", prog, str(marks)]  # fmt: skip
    # --allow-duplicate: the two waiters are identical on purpose (#1760 would refuse the second)
    waiters = [subprocess.Popen(cmd, stderr=subprocess.DEVNULL) for _ in range(2)]
    assert [w.wait(timeout=30) for w in waiters] == [0, 0]  # neither child ever saw the other running beside it


def test_wait_refuses_a_command_it_cannot_classify(tmp_path):
    with pytest.raises(SystemExit) as e:
        B.main(["--state-dir", str(tmp_path), "wait", "--", "echo", "hi"])
    assert e.value.code == 2


def test_a_real_waiter_process_is_not_counted_but_its_child_is(tmp_path):
    """End to end on the real ps: the waiter's argv names a check, yet only its claimed child counts."""
    waiter = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--state-dir", str(tmp_path), "--only-matching", "box-quiet-e2e", "wait", "--kind",
         "check", "--", sys.executable, "-c", "import time; time.sleep(4)", "box-quiet-e2e"],
        stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        line = waiter.stderr.readline()
        assert "started check pid" in line, line
        child_pid = int(line.rsplit(" ", 1)[1])
        procs = B.read_ps()
        rows = {p.pid: p for p in procs}
        assert B.classify(rows[waiter.pid].argv) is None
        claims = _claims(tmp_path, procs, prune=False)
        assert claims == {child_pid: B.CHECK}
    finally:
        waiter.terminate()  # forwarded to the child; the waiter then exits with its status
        assert waiter.wait(timeout=10) == 128 + 15
    assert list((tmp_path / "claims").glob("*.json")) == []


def test_status_prints_and_removes_nothing(tmp_path, capsys):
    s = _state(tmp_path)
    (s / "claims" / "1.json").write_text("{not json")
    assert B.main(["--state-dir", str(s), "--only-matching", "nothing-here", "status"]) == 0
    assert "suites running" in capsys.readouterr().out
    assert (s / "claims" / "1.json").exists()


def test_cli_status_runs(tmp_path):
    out = subprocess.run([sys.executable, str(SCRIPT), "--state-dir", str(tmp_path), "status"],
                         capture_output=True, text=True, timeout=30)  # fmt: skip
    assert out.returncode == 0 and "a suite fits now" in out.stdout


def test_run_mypy_public_is_counted_after_it_execs_mypy():
    # The wrapper execs mypy, so ps shows only mypy's argv: classify the exact line the script runs.
    script = (Path(__file__).resolve().parents[2] / "scripts" / "run_mypy_public.sh").read_text()
    line = next(x for x in script.splitlines() if x.startswith("exec mypy "))
    argv = ("/x/.venv/bin/python3", "/x/.venv/bin/mypy", "src/maxim/api.py", *line.split()[3:])
    assert B.classify(argv) == B.CHECK


def test_only_matching_is_refused_on_the_shared_state_dir():
    with pytest.raises(SystemExit):
        B.main(["--only-matching", "x", "status"])


# ── #1645: a sharded suite weighs its shard count ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "cmd,kind,weight",
    [
        ("python scripts/run_fast_suite.py --shards 4 -- tests/ -x -q", B.SUITE, 4),
        ("/usr/bin/python3 /x/scripts/run_fast_suite.py --shards=2 -- tests/", B.SUITE, 2),
        ("python3 scripts/run_fast_suite.py --check-map", None, 1),  # the lint job's map check is not a suite
        ("bash scripts/suite_at_commit.sh --shards 4 abc", B.SUITE, 4),
        ("bash scripts/suite_at_commit.sh --no-cov abc", B.SUITE, 1),
        ("bash scripts/suite_at_commit.sh --shards bogus abc", B.SUITE, 1),  # refused by the script before pytest
        ("python -m pytest tests/ --shard=0/4", B.SUITE, 1),  # one shard is one pytest
        ("python3 scripts/box_quiet.py wait -- bash scripts/suite_at_commit.sh --shards 4", None, 1),
    ],
)
def test_a_sharded_suite_is_a_suite_of_its_shard_count(cmd, kind, weight):
    argv = tuple(cmd.split())
    assert B.classify(argv) == kind and B.weight(argv) == weight


def test_a_sharded_run_counts_once_at_its_shard_count_not_one_and_not_n_plus_one():
    """S10: the runner plus its N pytest children is ONE suite of weight N, under whichever process is top-most."""
    shards = [P(110 + k, 101, f"python -m pytest tests/ -x -q -p tests._shard_plugin --shard={k}/4") for k in range(4)]
    procs = [
        P(100, 1, "bash scripts/suite_at_commit.sh --shards 4 abc"),
        P(101, 100, "python scripts/run_fast_suite.py --shards 4 -- tests/ -q"),
        *shards,
        P(200, 1, "python scripts/run_fast_suite.py --shards 4 -- tests/ -q"),  # a bare runner
        *[P(210 + k, 200, f"python -m pytest tests/ -q --shard={k}/4") for k in range(4)],
    ]
    now = B.running(procs, claims={}, own_pid=0)
    assert now[B.SUITE] == {100: 4, 200: 4} and B.suite_load(now) == 8
    # a claimed wrapper weighs what it runs, even when its own argv says nothing
    wrapped = [P(500, 1, "bash"), P(501, 500, "python scripts/run_fast_suite.py --shards 3 -- tests/"),
               *[P(510 + k, 501, f"python -m pytest tests/ --shard={k}/3") for k in range(3)]]  # fmt: skip
    assert B.running(wrapped, claims={500: B.SUITE}, own_pid=0)[B.SUITE] == {500: 3}


@pytest.mark.parametrize(
    "running,need,fits",
    [
        ((), 4, True),  # heavier than the cap: only on an otherwise empty box
        ((1,), 4, False),
        ((4,), 1, False),  # nothing joins a run that already fills the box past the cap
        ((), 2, True),
        ((1,), 2, False),
        ((1,), 1, True),
        ((2,), 1, False),
    ],
)
def test_the_box_rule_in_weights(running, need, fits):
    assert B.fits(B.SUITE, _now(weights=running), need) is fits
    assert B.fits(B.CHECK, _now(weights=running)) is (not running)


def test_a_waiters_weight_comes_from_its_command_and_survives_the_ticket_file(tmp_path):
    s = _state(tmp_path)
    me = B.Ticket(False, 1, 4242, B.SUITE, "t0", 4)
    (s / "queue" / me.name).write_text(json.dumps({"critical": False, "queued_ns": 1, "pid": 4242, "kind": "suite",
                                                   "started": "t0", "weight": 4}))  # fmt: skip
    old = B.Ticket(False, 2, 4343, B.SUITE, "t0")
    (s / "queue" / old.name).write_text(
        json.dumps({"critical": False, "queued_ns": 2, "pid": 4343, "kind": "suite", "started": "t0"})
    )  # fmt: skip  (written before #1645)
    procs = [P(4242, 1, "x"), P(4343, 1, "y")]
    assert [t.weight for t in B._load_queue(s, procs, prune=False)] == [4, 1]
    assert not B.may_start(me, [me], _now(suites=1), NOW)  # 1 + 4 > the cap and the box is not empty
    assert B.may_start(me, [me], _now(), NOW)


def test_a_heavy_suite_that_outranks_a_light_one_drains_the_box_for_itself():
    """#1645 review (Executor): a suite heavier than the cap waits for an empty box, and fresh weight-1 suites used to
    overtake it forever (only checks drained). Once a heavier waiter outranks a lighter suite and is critical or has
    waited DRAIN_AFTER_S, the lighter suite holds back, as it does for a draining check."""
    heavy = B.Ticket(True, NOW - 3600 * 10**9, 100, B.SUITE, "t0", 4)  # critical --shards 4, waited 1 h
    light = B.Ticket(False, NOW, 200, B.SUITE, "t0", 1)
    one_running = _now(suites=1)
    assert not B.may_start(heavy, [heavy, light], one_running, NOW)  # it needs an empty box
    assert not B.may_start(light, [heavy, light], one_running, NOW)  # and the light suite no longer overtakes it
    assert B.may_start(heavy, [heavy, light], _now(), NOW)  # the box empties: the heavy suite goes


def test_a_fresh_non_critical_heavy_waiter_does_not_idle_the_box():
    """Efficiency (owner, 2026-11-03): a heavy suite that is neither critical nor long-waiting holds nobody back."""
    heavy = B.Ticket(False, NOW - 10 * 10**9, 100, B.SUITE, "t0", 4)
    light = B.Ticket(False, NOW, 200, B.SUITE, "t0", 1)
    assert B.may_start(light, [heavy, light], _now(suites=1), NOW)
    old = B.Ticket(False, NOW - int(B.DRAIN_AFTER_S * 1e9) - 1, 100, B.SUITE, "t0", 4)
    assert not B.may_start(light, [old, light], _now(suites=1), NOW)


@pytest.mark.parametrize(
    "cmd,weight",
    [
        ("python -m pytest -q -n auto --dist loadgroup --cov", 8),
        ("python -m pytest -n logical tests/", 8),
        ("python -m pytest -nauto tests/", 8),
        ("python -m pytest -n 3 tests/", 3),
        ("python -m pytest -n3 tests/", 3),
        ("python -m pytest -n 32 tests/", 32),
        ("python -m pytest -n=3 tests/", 3),
        ("python -m pytest --numprocesses 3 tests/", 3),
        ("python -m pytest --numprocesses=auto tests/", 8),
        ("python -m pytest -n auto -n 0 tests/", 1),  # the last one wins, and 0 is no workers
        ("python -m pytest -n bogus tests/", 1),
        ("python -m pytest tests/ -n", 1),
        ("python -m pytest --no-header tests/", 1),
    ],
)
def test_an_xdist_suite_weighs_its_workers(cmd, weight, monkeypatch):
    monkeypatch.setattr(B.os, "cpu_count", lambda: 8)
    argv = tuple(cmd.split())
    assert B.classify(argv) == B.SUITE and B.weight(argv) == weight


def test_a_wrappers_declared_weight_counts_until_its_pytest_shows_and_can_only_raise(tmp_path):
    s = _state(tmp_path)
    (s / "claims" / "77.json").write_text(json.dumps({"pid": 77, "kind": "suite", "started": "t0", "weight": 4}))
    (s / "claims" / "78.json").write_text(json.dumps({"pid": 78, "kind": "suite", "started": "t0"}))  # an older claim
    procs = [P(77, 1, "bash scripts/gate.sh"), P(78, 1, "bash scripts/other.sh")]
    records = B._claim_records(s, procs, prune=False)
    assert B._count(procs, records)[B.SUITE] == {77: 4, 78: 1}
    grown = [*procs, P(79, 77, "python -m pytest -n 6 tests/")]
    assert B._count(grown, records)[B.SUITE] == {77: 6, 78: 1}


def test_wait_weight_reaches_the_claim(tmp_path):
    child = (
        "import json,pathlib,sys,time; d=pathlib.Path(sys.argv[1])\n"
        "while not list(d.glob('*.json')): time.sleep(0.05)\n"  # the claim is written after the child starts
        "print(json.loads(next(d.glob('*.json')).read_text())['weight'])"
    )
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--state-dir", str(tmp_path), "--only-matching", str(tmp_path), "wait", "--kind",
         "suite", "--weight", "5", "--poll-s", "0.05", "--", sys.executable, "-c", child, str(tmp_path / "claims")],
        capture_output=True, text=True, timeout=50,
    )  # fmt: skip
    assert r.returncode == 0 and r.stdout.strip() == "5", r.stderr
    bad = subprocess.run([sys.executable, str(SCRIPT), "--state-dir", str(tmp_path), "wait", "--kind", "suite",
                          "--weight", "0", "--", "true"], capture_output=True, text=True, timeout=50)  # fmt: skip
    assert bad.returncode == 2 and "--weight" in bad.stderr
    check = subprocess.run([sys.executable, str(SCRIPT), "--state-dir", str(tmp_path), "wait", "--kind", "check",
                            "--weight", "4", "--", "true"], capture_output=True, text=True, timeout=50)  # fmt: skip
    assert check.returncode == 2 and "--weight" in check.stderr


def test_a_queued_waiter_records_its_weight_and_rules_and_waits_beside_a_declared_heavy_run(tmp_path, capsys):
    """End to end: a claim's declared weight is what keeps the next suite out, in ``wait`` and in ``status``; and the
    ticket carries the weight read from argv, raised by nothing, and the rank rules (without them it reads as old)."""
    s = _state(tmp_path)
    heavy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(50)", str(tmp_path)])
    waiter = None
    try:
        started = B._started(B.read_ps())[heavy.pid]
        (s / "claims" / f"{heavy.pid}.json").write_text(
            json.dumps({"pid": heavy.pid, "kind": "suite", "started": started, "weight": 4})
        )
        marker = tmp_path / "ran"
        waiter = subprocess.Popen(
            [sys.executable, str(SCRIPT), "--state-dir", str(tmp_path), "--only-matching", str(tmp_path), "wait",
             "--poll-s", "0.05", "--", "pytest", "-n", "3", f"--junitxml={marker}"],
            stderr=subprocess.PIPE, text=True,
        )  # fmt: skip
        assert "waiting to start a suite" in waiter.stderr.readline()
        ticket = json.loads(next((s / "queue").glob("*.json")).read_text())
        assert (ticket["weight"], ticket["rules"]) == (3, B.RANK_RULES)
        assert B.cmd_status(s, str(tmp_path)) == 0
        out = capsys.readouterr().out
        assert "load 4/2" in out and "a suite fits now: False" in out
    finally:
        for p in (waiter, heavy):
            if p is not None:
                p.kill()
                p.wait()


def test_a_light_suite_does_not_start_beside_a_declared_heavy_wrapper(tmp_path):
    s = _state(tmp_path)
    heavy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(50)", str(tmp_path)])
    try:
        started = B._started(B.read_ps())[heavy.pid]
        (s / "claims" / f"{heavy.pid}.json").write_text(
            json.dumps({"pid": heavy.pid, "kind": "suite", "started": started, "weight": 4})
        )
        ran = tmp_path / "ran"
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run([sys.executable, str(SCRIPT), "--state-dir", str(tmp_path), "--only-matching",
                            str(tmp_path), "wait", "--kind", "suite", "--poll-s", "0.05", "--", "touch", str(ran)],
                           timeout=2, capture_output=True)  # fmt: skip
        assert not ran.exists()
    finally:
        heavy.kill()
        heavy.wait()


def test_an_odd_count_in_argv_or_a_state_file_weighs_1_and_never_raises(tmp_path):
    for odd in ("²", "-3", "1e999", ""):
        assert B.weight(("pytest", "-n", odd)) == 1 and B.weight(("run_fast_suite.py", "--shards", odd)) == 1
    s = _state(tmp_path)
    for i, odd in enumerate(("1e999", "null", '"x"', "NaN", "[1]", "{}", "-4")):
        text = (
            f'{{"pid": {i + 1}, "kind": "suite", "started": "t0", "critical": false, "queued_ns": 1, "weight": {odd}}}'
        )
        (s / "claims" / f"{i}.json").write_text(text)
        (s / "queue" / f"{i}.json").write_text(text)
    procs = [P(i + 1, 0, "x") for i in range(7)]
    assert [r["weight"] for r in B._claim_records(s, procs, prune=True)] == [1] * 7
    assert [k.weight for k in B._load_queue(s, procs, prune=True)] == [1] * 7


def test_a_count_too_large_to_be_real_still_needs_an_idle_box():
    for huge in ("1000000", "9" * 5000):
        assert B._whole(huge) == B.weight(("pytest", "-n", huge)) == 999_999
    assert B._whole(1_000_000) == 999_999  # ``wait --weight``, read back from the ticket and the claim


@pytest.mark.parametrize("bad", ['"kind": "foo"', '"pid": 1e999', '"queued_ns": 1e999', '"kind": ["suite"]'])
def test_one_corrupt_state_file_does_not_stop_the_waiters(tmp_path, capsys, bad):
    s = _state(tmp_path)
    good = '"pid": 1, "kind": "suite", "started": "t0", "critical": false, "queued_ns": 1'
    for sub in ("queue", "claims"):
        (s / sub / "good.json").write_text("{" + good + "}")
        (s / sub / "bad.json").write_text("{" + good.replace('"pid": 1', '"pid": 2') + ", " + bad + "}")
    procs = [P(1, 0, "x"), P(2, 0, "y")]
    assert [t.pid for t in B._load_queue(s, procs, prune=False)] == [1]
    assert "unreadable ticket bad.json" in capsys.readouterr().err
    if "queued_ns" not in bad:  # a claim has no queue time
        claims = B._claim_records(s, procs, prune=False)
        assert [r["pid"] for r in claims] == [1] and B._count(procs, claims)[B.SUITE] == {1: 1}


def test_status_marks_an_aged_waiter_and_says_when_the_older_order_applies(tmp_path, capsys):
    s = _state(tmp_path)
    started = B._started(B.read_ps())[os.getpid()]
    argv = ["--state-dir", str(s), "--only-matching", "nothing-here", "status"]
    _ticket_file(s, os.getpid(), RUN, "/w/a", started=started)  # queued in 1970, no rules: an older copy's
    assert B.main(argv) == 0
    out = capsys.readouterr().out
    assert "AGED" in out and "the older order applies" in out
    _ticket_file(s, os.getpid(), RUN, "/w/a", started=started, rules=B.RANK_RULES, queued_ns=B.time.time_ns())
    assert B.main(argv) == 0
    out = capsys.readouterr().out
    assert "queued: suite" in out and "AGED" not in out and "older order" not in out


def test_a_known_all_cores_wrapper_weighs_the_core_count(monkeypatch):
    monkeypatch.setattr(B.os, "cpu_count", lambda: 8)
    assert B.weight(("env", "ALLOW_DIRTY=1", "bash", "scripts/prepush.sh")) == 8
    assert B.weight(("scripts/prepush.sh",)) == 8


# --- #1760: a repeated waiter (the shell around a waiter killed, the waiter alive and queued, the caller re-queues)


def _ticket_file(s: Path, pid: int, cmd: list[str], cwd: str, **extra) -> None:
    t = B.Ticket(False, 1, pid, B.SUITE, "t0")
    (s / "queue" / t.name).write_text(json.dumps({"critical": False, "queued_ns": 1, "pid": pid, "kind": "suite",
                                                  "started": "t0", "cmd": cmd, "cwd": cwd, **extra}))  # fmt: skip


RUN = ["bash", "scripts/suite_at_commit.sh", "80cf841f"]


def test_a_live_ticket_or_claim_for_the_same_argv_and_cwd_is_a_duplicate(tmp_path):
    s = _state(tmp_path)
    _ticket_file(s, 4242, RUN, "/w/a")
    (s / "claims" / "77.json").write_text(json.dumps({"pid": 77, "kind": "check", "started": "t0",
                                                      "cmd": ["bash", "scripts/prepr.sh"], "cwd": "/w/a"}))  # fmt: skip
    procs = [P(4242, 1, "python3 scripts/box_quiet.py wait -- x"), P(77, 1, "python3 scripts/prepr.py")]
    assert "queued by waiter pid 4242" in B.duplicate_of(s, procs, tuple(RUN), "/w/a", 10**9)
    assert "running as pid 77" in B.duplicate_of(s, procs, ("bash", "scripts/prepr.sh"), "/w/a", 0)
    assert B.duplicate_of(s, procs, tuple(RUN), "/w/b", 0) is None  # another worktree
    assert B.duplicate_of(s, procs, ("bash", "scripts/suite_at_commit.sh", "deadbeef"), "/w/a", 0) is None
    assert B.duplicate_of(s, procs, (), "/w/a", 0) is None


def test_a_dead_waiter_or_one_written_before_1760_is_never_a_duplicate(tmp_path):
    s = _state(tmp_path)
    _ticket_file(s, 4242, RUN, "/w/a")  # its pid is gone
    t = B.Ticket(False, 2, 4343, B.SUITE, "t0")
    (s / "queue" / t.name).write_text(
        json.dumps({"critical": False, "queued_ns": 2, "pid": 4343, "kind": "suite", "started": "t0"})
    )  # fmt: skip  (no cmd, no cwd)
    (s / "claims" / "77.json").write_text(json.dumps({"pid": 77, "kind": "suite", "started": "t0"}))
    procs = [P(4343, 1, "x"), P(77, 1, "y")]
    assert B.duplicate_of(s, procs, tuple(RUN), "/w/a", 0) is None
    assert B.duplicate_of(s, procs, tuple(RUN), "", 0) is None
    assert [t.pid for t in B._load_queue(s, procs, prune=False)] == [4343]  # the dead one was pruned


def test_a_ticket_with_a_malformed_cmd_is_unreadable_not_a_crash(tmp_path):
    s = _state(tmp_path)
    _ticket_file(s, 4242, RUN, "/w/a")
    bad = B.Ticket(False, 3, 4444, B.SUITE, "t0")
    (s / "queue" / bad.name).write_text(json.dumps({"critical": False, "queued_ns": 3, "pid": 4444, "kind": "suite",
                                                    "started": "t0", "cmd": 5}))  # fmt: skip
    procs = [P(4242, 1, "x"), P(4444, 1, "y")]
    assert [t.pid for t in B._load_queue(s, procs, prune=False)] == [4242]
    (s / "claims" / "4444.json").write_text(json.dumps({"pid": 4444, "kind": "suite", "started": "t0", "cmd": 5}))
    assert _claims(s, procs, prune=False) == {}  # unreadable, reported, not a crash


def _line(proc: subprocess.Popen, timeout: float = 15.0) -> str:
    """One stderr line, or a failure (never a hang) if the waiter wedges before printing it."""
    ready, _, _ = select.select([proc.stderr], [], [], timeout)
    assert ready, "the waiter printed nothing"
    return proc.stderr.readline()


def _orphan_waiter(state: Path, marker: str, cwd: Path) -> subprocess.Popen:
    """A real waiter that stays queued: ``--only-matching`` counts a fake running check, so its own check never fits."""
    return subprocess.Popen(
        [sys.executable, str(SCRIPT), "--state-dir", str(state), "--only-matching", marker, "wait", "--kind", "check",
         "--poll-s", "0.05", "--", sys.executable, "-c", "pass", marker],
        cwd=cwd, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip


def test_a_repeated_waiter_is_refused_until_the_first_is_gone_and_allow_duplicate_overrides(tmp_path, monkeypatch):
    """End to end on the real ps: the first waiter is held queued by a counted check (a sleeping ``prepr.py``-named
    process the marker scopes in); the repeat from the same cwd is refused with DUPLICATE_EXIT and writes nothing."""
    marker = f"box-quiet-1760-{tmp_path.name}"
    blocker_py = tmp_path / "prepr.py"  # classified as a check by its own program name
    blocker_py.write_text("import time; time.sleep(30)\n")
    blocker = subprocess.Popen([sys.executable, str(blocker_py), marker])
    s = tmp_path / "s"
    first = _orphan_waiter(s, marker, tmp_path)
    try:
        assert "waiting to start a check" in _line(first)
        monkeypatch.chdir(tmp_path)
        argv = ["--state-dir", str(s), "--only-matching", marker, "wait", "--kind", "check", "--poll-s", "0.05", "--",
                sys.executable, "-c", "pass", marker]  # fmt: skip
        before = sorted(p.name for p in (s / "queue").iterdir())
        assert B.main(argv) == B.DUPLICATE_EXIT
        assert sorted(p.name for p in (s / "queue").iterdir()) == before  # the refusal queued nothing
        sub = tmp_path / "other"
        sub.mkdir()
        monkeypatch.chdir(sub)  # the same command from another directory is not a repeat
        assert B.duplicate_of(s, B.read_ps(), tuple(argv[argv.index("--") + 1 :]), os.path.realpath(sub), 0) is None
        monkeypatch.chdir(tmp_path)
        blocker.kill()
        blocker.wait()
        assert B.main(argv[:4] + ["wait", "--allow-duplicate"] + argv[5:]) == 0  # deliberate repeat runs
    finally:
        blocker.kill()
        first.terminate()
        first.wait(timeout=10)
    assert B.main(argv) == 0  # the first waiter is gone: no longer a duplicate


def test_status_names_each_entrys_directory_and_command(tmp_path, capsys):
    s = _state(tmp_path)
    _ticket_file(s, os.getpid(), RUN, "/w/a")
    started = B._started(B.read_ps()).get(os.getpid(), "")
    f = next((s / "queue").iterdir())
    d = json.loads(f.read_text())
    f.write_text(json.dumps({**d, "started": started}))
    assert B.main(["--state-dir", str(s), "--only-matching", "nothing-here", "status"]) == 0
    assert "in /w/a: bash scripts/suite_at_commit.sh 80cf841f" in capsys.readouterr().out


def test_a_waiter_whose_child_already_runs_refuses_a_repeat_from_a_symlink_to_its_directory(tmp_path, monkeypatch):
    """The other #1760 half: the orphan already started its child, so the match is the CLAIM. The first waiter runs
    from a symlink to the directory the repeat runs from, and they are one directory (``getcwd`` is already physical on
    POSIX; ``realpath`` keeps that true wherever it is not)."""
    marker = f"box-quiet-1760-run-{tmp_path.name}"
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    s = tmp_path / "s"
    cmd = [sys.executable, "-c", "import time; time.sleep(30)", marker]
    first = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--state-dir", str(s), "--only-matching", marker, "wait", "--kind", "check",
         "--poll-s", "0.05", "--", *cmd],
        cwd=link, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert "started check pid" in _line(first)
        assert list((s / "queue").glob("*.json")) == []  # it is a claim now, not a ticket
        monkeypatch.chdir(real)
        argv = ["--state-dir", str(s), "--only-matching", marker, "wait", "--kind", "check", "--", *cmd]
        assert B.main(argv) == B.DUPLICATE_EXIT
    finally:
        first.terminate()
        first.wait(timeout=10)
