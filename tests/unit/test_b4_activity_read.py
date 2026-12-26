"""scripts/check_repo_settings.py::b4_activity_read — the B4 analyzer's live activity read (B4 prereq 7b, approach
note §14.6 step 3). Every test drives a fake gh; no network, no real git."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts import check_repo_settings as S

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _evidence_b4 as E  # noqa: E402

REPO = "o/r"
LEDGER = "refs/heads/b4-fire-ledger"
BRANCH_KEY = f"repos/{REPO}/branches/b4-fire-ledger"
NEWEST_KEY = f"repos/{REPO}/activity?ref={LEDGER}&per_page=1"
ALL_KEY = f"repos/{REPO}/activity?ref={LEDGER}&per_page=100"
BYPASS_KEY = (
    f"repos/{REPO}/rulesets/rule-suites?ref={LEDGER}&rule_suite_result=bypass&time_period=month&per_page=100&page=1"
)

# A linear ledger history: c0 (old) -> c1 (the fire's first commit) -> c2 -> c3 (head).
C0, C1, C2, C3 = ("0a" * 20, "1a" * 20, "2a" * 20, "3a" * 20)
ORDER = [C0, C1, C2, C3]
FIRST = C1


def _ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


READ_AT = _ts("2026-12-21T12:00:00+00:00")
BLOCK = _ts("2026-12-20T09:00:00+00:00")
DATE_HEADER = "Mon, 21 Dec 2026 12:00:00 GMT"


def is_ancestor(a: str, b: str) -> bool:
    return ORDER.index(a) <= ORDER.index(b)


def _e(i: int, kind: str, before: str, after: str, at: str) -> dict:
    return {
        "id": i,
        "activity_type": kind,
        "ref": LEDGER,
        "before": before,
        "after": after,
        "timestamp": at,
        "actor": {"login": "someone"},
    }


def _activity() -> list[dict]:
    return [
        _e(4, "push", C2, C3, "2026-12-21T08:00:00Z"),
        _e(3, "push", C1, C2, "2026-12-20T11:00:00Z"),
        _e(2, "push", C0, C1, "2026-12-20T10:00:00Z"),
        _e(1, "branch_creation", S.ZERO_SHA, C0, "2026-12-01T00:00:00Z"),
    ]


class Fake:
    def __init__(self, activity=None, bypasses=None, head=C3, read_at=READ_AT, branch_missing=False):
        self.activity = _activity() if activity is None else activity
        self.bypasses = bypasses or []
        self.head, self.read_at, self.branch_missing = head, read_at, branch_missing
        self.calls: list[str] = []

    def api(self, path):
        self.calls.append(path)
        if path == BRANCH_KEY:
            if self.branch_missing:
                raise S.NotFound(path)
            return {"commit": {"sha": self.head}}
        if path == NEWEST_KEY:
            return sorted(self.activity, key=lambda e: -e["id"])[:1]
        if path == BYPASS_KEY:
            return self.bypasses
        raise AssertionError(f"unexpected api path {path}")

    def pages(self, path):
        self.calls.append(path)
        assert path == ALL_KEY, path
        return list(self.activity)

    def dated(self, path):
        self.calls.append(f"dated:{path}")
        assert path == BRANCH_KEY
        return {"commit": {"sha": self.head}}, self.read_at


def _read(fake: Fake, first=FIRST, block=BLOCK, anc=is_ancestor) -> dict:
    return S.b4_activity_read(
        repo=REPO,
        first_ledger_commit=first,
        earliest_block_utc=block,
        is_ancestor=anc,
        api=fake.api,
        pages=fake.pages,
        dated=fake.dated,
    )


def test_a_clean_read_has_the_documented_shape():
    out = _read(Fake())
    assert set(out) == {"window", "activity_head", "read_at", "non_push", "bypasses", "problems"}
    assert out["problems"] == []
    assert out["activity_head"] == C3
    assert out["read_at"] == "2026-12-21T12:00:00.000+00:00"
    # Start = min(the control push at 10:00, the earliest block at 09:00); end = the Date header.
    assert out["window"] == {"start": "2026-12-20T09:00:00.000+00:00", "end": "2026-12-21T12:00:00.000+00:00"}
    assert E.window({"ledger_window": out["window"]}) is not None  # the gate reads the stamp back
    assert out["non_push"] == [] and out["bypasses"] == []


def test_the_start_is_the_push_time_when_it_precedes_the_earliest_block():
    out = _read(Fake(), block=_ts("2026-12-20T10:30:00+00:00"))
    assert out["window"]["start"] == "2026-12-20T10:00:00.000+00:00"


def test_the_activity_read_is_unfiltered_and_has_no_time_period():
    fake = Fake()
    _read(fake)
    reads = [c for c in fake.calls if "/activity?" in c]
    assert ALL_KEY in reads
    assert not any("time_period" in c or "activity_type" in c for c in reads)


# ─── positive control ─────────────────────────────────────────────────────────────────────────────────────────


def test_the_control_is_missing_when_no_push_carries_the_first_commit():
    activity = [e for e in _activity() if e["id"] != 2]
    out = _read(Fake(activity=activity))
    assert out["window"] is None
    assert any("no push activity entry" in p for p in out["problems"])


def test_a_push_whose_range_does_not_hold_the_first_commit_is_not_the_control():
    # The fire's first commit is C1, but the only push into it is absent; the pushes C1..C2 and C2..C3 do not hold it.
    activity = [e for e in _activity() if e["id"] != 2]
    out = _read(Fake(activity=activity), first=C1)
    assert out["window"] is None and out["problems"]
    # And a first commit that IS in a later range picks that range, not an earlier one.
    out = _read(Fake(), first=C2)
    assert out["problems"] == []
    assert out["window"]["start"] == "2026-12-20T09:00:00.000+00:00"
    out = _read(Fake(), first=C2, block=_ts("2026-12-20T12:00:00+00:00"))
    assert out["window"]["start"] == "2026-12-20T11:00:00.000+00:00"  # push 3 (C1..C2), not push 2


def test_a_non_push_entry_carrying_the_commit_is_not_the_control():
    activity = [e for e in _activity() if e["id"] != 2] + [_e(2, "force_push", C0, C1, "2026-12-20T10:00:00Z")]
    out = _read(Fake(activity=activity))
    assert any("no push activity entry" in p for p in out["problems"])


def test_a_push_from_the_zero_sha_holds_the_commit():
    activity = [e for e in _activity() if e["id"] != 2] + [_e(2, "push", S.ZERO_SHA, C1, "2026-12-20T10:00:00Z")]
    out = _read(Fake(activity=activity))
    assert out["problems"] == []


def test_two_pushes_holding_the_commit_are_a_problem():
    activity = _activity() + [_e(5, "push", C0, C3, "2026-12-21T09:00:00Z")]
    out = _read(Fake(activity=activity))
    assert any("2 push activity entries" in p for p in out["problems"])


# ─── collection ───────────────────────────────────────────────────────────────────────────────────────────────


def test_non_push_entries_at_or_after_the_start_are_collected_not_judged():
    activity = _activity() + [
        _e(5, "force_push", C3, C2, "2026-12-21T09:00:00Z"),
        _e(6, "branch_deletion", C2, S.ZERO_SHA, "2026-12-20T09:00:00Z"),  # exactly the start
        _e(7, "pr_merge", C2, C3, "2026-12-19T09:00:00Z"),  # before the start
    ]
    out = _read(Fake(activity=activity))
    assert [e["id"] for e in out["non_push"]] == [5, 6]
    assert out["non_push"][0]["type"] == "force_push"
    assert out["non_push"][0]["at"] == "2026-12-21T09:00:00.000+00:00"
    # Returned, not judged: the read itself has no problem with them.
    assert out["problems"] == []


def test_bypasses_in_the_window_are_collected():
    bypasses = [
        {"id": 9, "actor_name": "admin", "pushed_at": "2026-12-21T10:00:00+00:00", "after_sha": C3},
        {"id": 8, "actor_name": "admin", "pushed_at": "2026-12-01T10:00:00+00:00", "after_sha": C0},
    ]
    out = _read(Fake(bypasses=bypasses))
    assert out["bypasses"] == [{"id": 9, "actor": "admin", "at": "2026-12-21T10:00:00.000+00:00", "sha": C3}]
    assert out["problems"] == []


def test_an_undatable_bypass_raises():
    bypasses = [{"id": 9, "actor_name": "admin", "pushed_at": None, "after_sha": C3}]
    with pytest.raises(S.CannotVerify, match="unreadable timestamp"):
        _read(Fake(bypasses=bypasses))


def test_a_naive_activity_time_raises():
    activity = _activity() + [_e(5, "push", C3, C3, "2026-12-21T09:00:00")]
    with pytest.raises(S.CannotVerify, match="without an offset"):
        _read(Fake(activity=activity))


def test_an_entry_for_another_ref_raises():
    activity = _activity() + [{**_e(0, "push", C3, C3, "2026-12-21T09:00:00Z"), "ref": "refs/heads/main"}]
    with pytest.raises(S.CannotVerify, match="another ref"):
        _read(Fake(activity=activity))


# ─── the window end and the cap ──────────────────────────────────────────────────────────────────────────────


def test_the_end_is_the_date_header_not_the_local_clock(monkeypatch):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2030, 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(time, "time", lambda: _ts("2030-01-01T00:00:00+00:00"))
    monkeypatch.setattr(S, "datetime", Frozen)
    out = _read(Fake())
    assert out["window"]["end"] == out["read_at"] == "2026-12-21T12:00:00.000+00:00"
    other = _read(Fake(read_at=_ts("2026-12-22T00:00:00+00:00")))
    assert other["window"]["end"] == "2026-12-22T00:00:00.000+00:00"


def test_a_window_longer_than_28_days_is_a_problem():
    over = BLOCK + S.B4_WINDOW_MAX_S + 1
    out = _read(Fake(read_at=over))
    assert any("longer than 28 days" in p for p in out["problems"])
    assert E.window({"ledger_window": out["window"]}) is None  # the gate would refuse the same stamp
    exact = _read(Fake(read_at=BLOCK + S.B4_WINDOW_MAX_S))
    assert exact["problems"] == []
    assert E.window({"ledger_window": exact["window"]}) is not None


def test_the_cap_matches_the_evidence_module():
    assert S.B4_WINDOW_MAX_S == E.WINDOW_MAX_S


def test_a_window_ending_before_it_starts_is_a_problem():
    out = _read(Fake(read_at=BLOCK - 60))
    assert any("before it starts" in p for p in out["problems"])


# ─── the head ────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_missing_ledger_branch_is_a_problem_with_no_stamp():
    out = _read(Fake(branch_missing=True))
    assert out["problems"] and "MISSING" in out["problems"][0]
    assert out["activity_head"] is None and out["read_at"] is None and out["window"] is None


def test_an_activity_read_that_never_reaches_the_head_is_a_problem():
    activity = [e for e in _activity() if e["id"] != 4]
    fake = Fake(activity=activity, head=C2)
    fake_head = {"commit": {"sha": C3}}
    fake.dated = lambda path: (fake_head, READ_AT)  # the stamped head moved past the read
    out = _read(fake)
    assert out["activity_head"] == C3
    assert any("no entry ending at the ledger head" in p for p in out["problems"])


def test_a_blind_activity_read_raises():
    fake = Fake()
    fake.api = lambda path: [] if path == NEWEST_KEY else {"commit": {"sha": C3}}
    with pytest.raises(S.CannotVerify, match="blind"):
        _read(fake)


# ─── gh failures and the seam ────────────────────────────────────────────────────────────────────────────────


def test_a_gh_failure_raises_and_returns_nothing(monkeypatch):
    def fail(cmd, *a, **k):
        return subprocess.CompletedProcess(cmd, 4, "", "gh: To get started with GitHub CLI, please run: gh auth login")

    monkeypatch.setattr(S.subprocess, "run", fail)
    with pytest.raises(S.CannotVerify, match="gh auth login"):
        S.b4_activity_read(repo=REPO, first_ledger_commit=FIRST, earliest_block_utc=BLOCK, is_ancestor=is_ancestor)


def test_the_defaults_read_every_page_and_the_date_header_through_gh(monkeypatch):
    """The real seams: ``--paginate --slurp`` pages are all read, and ``-i`` gives the Date header."""
    pages = [[_activity()[0], _activity()[1]], [_activity()[2]], [_activity()[3]]]
    cmds = []

    def run(cmd, *a, **k):
        cmds.append(cmd)
        path = cmd[-1]
        if path == BRANCH_KEY and "-i" in cmd:
            body = json.dumps({"commit": {"sha": C3}})
            return subprocess.CompletedProcess(cmd, 0, f"HTTP/2.0 200 OK\r\nDate: {DATE_HEADER}\r\n\r\n{body}", "")
        if path == BRANCH_KEY:
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"commit": {"sha": C3}}), "")
        if path == NEWEST_KEY:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(_activity()[:1]), "")
        if path == ALL_KEY:
            assert "--paginate" in cmd and "--slurp" in cmd
            return subprocess.CompletedProcess(cmd, 0, json.dumps(pages), "")
        if path == BYPASS_KEY:
            return subprocess.CompletedProcess(cmd, 0, "[]", "")
        raise AssertionError(cmd)

    monkeypatch.setattr(S.subprocess, "run", run)
    out = S.b4_activity_read(repo=REPO, first_ledger_commit=FIRST, earliest_block_utc=BLOCK, is_ancestor=is_ancestor)
    assert out["problems"] == []  # the control (page 2) and the head (page 1) were both found
    assert out["read_at"] == "2026-12-21T12:00:00.000+00:00"
    assert all(c[:4] == ["gh", "api", "--hostname", "github.com"] for c in cmds)


def test_the_control_on_the_last_page_is_found():
    """Pagination through the seam: the control push only on the last page still counts."""
    activity = _activity()
    fake = Fake(activity=activity)
    fake.pages = lambda path: [activity[0], activity[1], activity[3], activity[2]]
    assert _read(fake)["problems"] == []


@pytest.mark.parametrize(
    "raw",
    [
        '{"commit": {}}',  # no headers at all
        "HTTP/2.0 200 OK\nServer: GitHub.com\n\n{}",  # no Date
        "HTTP/2.0 200 OK\nDate: not a date\n\n{}",
        "HTTP/2.0 200 OK\nDate: Mon, 21 Dec 2026 12:00:00 GMT\n\nnot json",
    ],
)
def test_the_dated_seam_refuses_an_unreadable_response(monkeypatch, raw):
    monkeypatch.setattr(S.subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, raw, ""))
    with pytest.raises(S.CannotVerify):
        S.gh_api_dated(BRANCH_KEY)


def test_the_dated_seam_reads_the_date_header(monkeypatch):
    raw = f"HTTP/2.0 200 OK\ncontent-type: application/json\ndate: {DATE_HEADER}\n\n" + '{"a": 1}'
    monkeypatch.setattr(S.subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, raw, ""))
    assert S.gh_api_dated(BRANCH_KEY) == ({"a": 1}, READ_AT)


@pytest.mark.parametrize("bad", [True, "2026-12-20", float("nan"), float("inf")])
def test_a_bad_earliest_block_raises(bad):
    with pytest.raises((TypeError, ValueError)):
        _read(Fake(), block=bad)
