"""B4 attempts (docs/plans/b4_harness_fence_approach.md, Revision 4; prereg build prerequisite 9).

A passing attempt of the fence tests' synthetic (A, B) pair, then one probe per rule: each must change the trial's
state or make the fire incomplete. The git-backed inputs (first-parent ancestry, the ledger read) run against
throwaway local repos, never the network.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests._child_env import isolation_env
from tests.unit.test_b4_harness_fence import ANC, COMMIT, PIN, PINS, _p, _pair

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_attempts as A  # noqa: E402
import _b4_fence as F  # noqa: E402

FIRE = A.FireIdentity(fire_id="b4_fire-1", pins_sha256=PIN.sha256, commit=COMMIT)
UTC = 1_765_756_800.0  # an epoch: the markers carry ts and derive their ISO stamp from it
PAIR = ("fire_pit", 1)


def _no_reasons(rows: Any) -> list[str]:
    return []


def _attempt(attempt: int = 1, run_id: str = "run-1", *, cause: str | None = A.COMPLETE) -> list[dict[str, Any]]:
    rows = _pair()
    for row in rows:
        row["b4"]["attempt"] = attempt
        row["b4"]["harness_run_id"] = run_id
        row["sims"][0]["harness_run_id"] = run_id
        row["b4"]["launch_spec"]["per_row"]["MAXIM_HARNESS_RUN_ID"] = run_id
    rows[1]["sims"][0]["run_evidence"]["inherited_from"]["harness_run_id"] = run_id
    key = (*PAIR, attempt)
    out = [A.attempt_open_record(FIRE, run_id, key, PINS["arms"], UTC), *rows]
    if cause is not None:
        out.append(A.attempt_close_record(FIRE, run_id, key, cause, UTC))
    return out


def _ledger(run_id: str = "run-1", *planned: tuple[str, int, int]) -> dict[str, Any]:
    return A.ledger_record(FIRE, run_id, planned or [(*PAIR, 1)], UTC)


def _state(records: list[dict[str, Any]], ledger: list[dict[str, Any]], judge: Any = _no_reasons) -> A.TrialState:
    return A.trial_state(PAIR, records, ledger, PIN, ancestors=ANC, evidence_judge=judge)


# ─── trial states ────────────────────────────────────────────────────────


def test_a_passing_attempt_1_decides_the_trial() -> None:
    records, ledger = _attempt(), [_ledger()]
    assert A.fire_problems(records, ledger, FIRE) == []
    assert A.attempt_verdict((*PAIR, 1), records, PIN, ancestors=ANC, evidence_judge=_no_reasons) == []
    state = _state(records, ledger)
    assert (state.state, state.next_attempt, state.result) == (A.DECIDED, None, "pass")
    runnable, _ = A.eligible([PAIR], records, ledger, PIN, ancestors=ANC, evidence_judge=_no_reasons)
    assert runnable == []


def test_a_trial_never_run_is_new_at_attempt_1() -> None:
    state = _state([], [])
    assert (state.state, state.next_attempt, state.result) == (A.NEW, 1, "incomplete")


def test_a_failing_attempt_1_buys_exactly_one_attempt_2() -> None:
    records = _attempt()
    records[1]["sims"][0]["run_evidence"]["sealed"] = False
    state = _state(records, [_ledger()])
    assert (state.state, state.next_attempt, state.result) == (A.RETRY, 2, "incomplete")
    assert any("not sealed" in r for r in state.reasons), state.reasons


@pytest.mark.parametrize("attempt_2_passes", [True, False])
def test_attempt_2_exhausts_the_trial_and_its_result_counts(attempt_2_passes: bool) -> None:
    first = _attempt()
    first[1]["sims"][0]["run_evidence"]["sealed"] = False
    second = _attempt(2, "run-2")
    if not attempt_2_passes:
        second[2]["sims"][0]["run_evidence"]["clean_sim"] = False
    records = first + second
    ledger = [_ledger(), _ledger("run-2", (*PAIR, 2))]
    assert A.fire_problems(records, ledger, FIRE) == []
    state = _state(records, ledger)
    assert (state.state, state.next_attempt) == (A.EXHAUSTED, None)
    assert state.result == ("pass" if attempt_2_passes else "fail")


def test_attempt_2_over_a_passing_attempt_1_fails() -> None:
    records = _attempt() + _attempt(2, "run-2")
    reasons = A.attempt_verdict((*PAIR, 2), records, PIN, ancestors=ANC, evidence_judge=_no_reasons)
    assert "attempt 2 over a passing attempt 1" in reasons


def test_an_opened_attempt_with_no_close_is_an_untyped_stop() -> None:
    """OB16: an operator signal or a kill writes no close, and the trial is EXHAUSTED, whatever rows it left."""
    state = _state(_attempt(cause=None), [_ledger()])
    assert (state.state, state.result) == (A.EXHAUSTED, "fail")
    assert "untyped stop" in state.reasons[0]


def test_a_typed_close_fails_the_attempt_but_leaves_its_re_run() -> None:
    records = _attempt(cause="block_halt")
    records.append(A.block_close_record(FIRE, "run-1", "block_halt", [], UTC))
    state = _state(records, [_ledger()])
    assert (state.state, state.next_attempt) == (A.RETRY, 2)
    assert any("closed on 'block_halt'" in r for r in state.reasons)


def test_a_planned_attempt_without_a_block_close_is_consumed() -> None:
    """A block pushed its plan, then died before opening the attempt, with no typed handler: EXHAUSTED."""
    state = _state([], [_ledger()])
    assert (state.state, state.result) == (A.EXHAUSTED, "fail")


def test_a_block_close_returns_its_unopened_attempts() -> None:
    """Round 3: a typed stop lists what it never opened, and the next block opens the same attempt number."""
    records = [A.block_close_record(FIRE, "run-1", "cost_cap", [(*PAIR, 1)], UTC)]
    assert A.fire_problems(records, [_ledger()], FIRE) == []
    state = _state(records, [_ledger()])
    assert (state.state, state.next_attempt) == (A.NEW, 1)


def test_deleting_the_file_consumes_every_planned_attempt() -> None:
    """A scratch-file preview: the pushed plan survives the file, and with no block_close it is consumed."""
    assert _state([], [_ledger()]).state == A.EXHAUSTED


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r: r.pop(1), "arm 'A' has 0 ok rows"),
        (lambda r: r.insert(2, copy.deepcopy(r[1])), "arm 'A' has 2 ok rows"),
        (lambda r: r[1].update(status="failed"), "a failed row"),
        (lambda r: r[2]["b4"].update(harness_run_id="run-9"), "another harness run"),
        (lambda r: r[0]["b4"].update(arms=["A"]), "arm list is not the pinned"),
        (lambda r: r[1].update(arm="maxim_all_off"), "unpinned arm"),
    ],
)
def test_an_incomplete_or_mixed_attempt_fails(mutate: Any, fragment: str) -> None:
    records = _attempt()
    mutate(records)
    reasons = A.attempt_verdict((*PAIR, 1), records, PIN, ancestors=ANC, evidence_judge=_no_reasons)
    assert any(fragment in r for r in reasons), reasons


def test_the_evidence_gate_is_part_of_the_verdict() -> None:
    state = _state(_attempt(), [_ledger()], judge=lambda rows: ["finish_reason is not citable"])
    assert state.state == A.RETRY
    assert "evidence gate: finish_reason is not citable" in state.reasons


def test_eligible_runs_in_ascending_trial_then_scenario_order() -> None:
    requested = [("sharp_rock", 2), ("fire_pit", 2), ("sharp_rock", 1), ("fire_pit", 1)]
    runnable, states = A.eligible(requested, [], [], PIN, ancestors=ANC, evidence_judge=_no_reasons)
    assert runnable == [("fire_pit", 1, 1), ("sharp_rock", 1, 1), ("fire_pit", 2, 1), ("sharp_rock", 2, 1)]
    assert set(states) == set(requested)


# ─── fire-level problems ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda r, led: r[1]["b4"].update(pins_sha256="0" * 64), "is not this fire's"),
        (lambda r, led: r[1]["sims"][0].update(executed_git_hash="d" * 40), "executed commit"),
        (lambda r, led: r.append({"record_kind": "harness_header"}), "is not a B4 record"),
        (lambda r, led: led.clear(), "pushed no block-open record"),
        (lambda r, led: led[0].update(planned=[["sharp_rock", 1, 1]]), "was not in run"),
        (lambda r, led: r.insert(1, copy.deepcopy(r[0])), "opened twice"),
        (lambda r, led: r.append(copy.deepcopy(r[-1])), "closed twice"),
        (
            lambda r, led: r.append(A.block_close_record(FIRE, "run-1", "complete", [(*PAIR, 1)], UTC)),
            "not_started lists",
        ),
        (
            lambda r, led: r.insert(3, A.block_close_record(FIRE, "run-1", "complete", [], UTC)),
            "after run run-1's block_close",
        ),
        (
            lambda r, led: r.extend([A.block_close_record(FIRE, "run-1", "complete", [], UTC)] * 2),
            "a second block_close",
        ),
    ],
)
def test_fire_problems(mutate: Any, fragment: str) -> None:
    records, ledger = _attempt(), [_ledger()]
    mutate(records, ledger)
    problems = A.fire_problems(records, ledger, FIRE)
    assert any(fragment in p for p in problems), problems


def test_markers_refuse_an_untyped_cause() -> None:
    with pytest.raises(ValueError, match="not typed"):
        A.attempt_close_record(FIRE, "run-1", (*PAIR, 1), "sigterm", UTC)
    with pytest.raises(ValueError, match="not typed"):
        A.block_close_record(FIRE, "run-1", "killed", [], UTC)


def test_the_ledger_record_carries_only_the_named_keys() -> None:
    assert (
        set(_ledger())
        == A.LEDGER_KEYS
        == {
            "_format_version",
            "fire_id",
            "pins_sha256",
            "commit",
            "harness_run_id",
            "planned",
            "utc",
        }
    )


# ─── pins and the per-row identity ───────────────────────────────────────


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"commit": "abc"}, "not a full 40-hex sha"),
        ({"commit": "C" * 40}, "not a full 40-hex sha"),
        ({"fire_id": "../x"}, "fire_id"),
        ({"arms": []}, "non-empty list"),
        ({"arms": ["A", "A"]}, "distinct"),
        ({"arms": ["A", "Z"]}, "distinct B4 arms"),
        ({"arms": ["B"]}, "lack the priors"),
    ],
)
def test_pins_need_the_revision_4_identity(tmp_path: Path, change: dict[str, Any], fragment: str) -> None:
    path = tmp_path / "b4_pins.json"
    path.write_text(json.dumps({**PINS, **change}))
    pins, problems = F.load_pins(path, expected_sha256=F.pins_sha256(path))
    assert pins is None and any(fragment in p for p in problems), problems


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        ("pins_sha256", "0" * 64, "not this fire's pins"),
        ("fire_id", "fire-2", "fire_id"),
        ("attempt", 3, "attempt 3"),
        ("attempt", True, "attempt True"),
        ("harness_run_id", "run-9", "b4.harness_run_id"),
    ],
)
def test_the_fence_binds_each_row_to_its_fire_and_attempt(path: str, value: Any, fragment: str) -> None:
    rows = _pair()
    rows[1]["b4"][path] = value
    reasons = F.b4_row_fence(rows[1], rows, PIN, ancestors=ANC)
    assert any(fragment in r for r in reasons), reasons


def test_the_fence_requires_the_pinned_commit() -> None:
    rows = _pair()
    other = "d" * 40
    for row in rows:
        row["sims"][0]["executed_git_hash"] = row["sims"][0]["end_executed_git_hash"] = other
    reasons = F.b4_row_fence(rows[0], rows, PIN, ancestors={other: True})
    assert any("is not the pinned commit" in r for r in reasons), reasons


def test_the_prior_must_be_from_the_same_attempt() -> None:
    rows = _pair()
    rows[0]["b4"]["attempt"] = 2
    reasons = F.b4_row_fence(rows[1], rows, PIN, ancestors=ANC)
    assert any("found 0" in r for r in reasons), reasons


def test_a_pins_change_ends_the_fire() -> None:
    """OB11: rows under other pins fail, and the fire is incomplete rather than re-run."""
    other = _p({**PINS, "server_port": 8101})
    rows = _pair()
    assert F.b4_row_fence(rows[0], rows, other, ancestors=ANC)
    assert A.fire_problems(_attempt(), [_ledger()], A.FireIdentity.of(other))


# ─── git-backed inputs, on throwaway repos ───────────────────────────────


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, **isolation_env(), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    out = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "root")
    return repo


def test_ancestry_is_first_parent_of_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    root = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "side")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "side")
    side = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "side")
    merge = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", merge)
    monkeypatch.setattr(F, "VERSION_BOUNDARY", root)
    got = A.ancestors_for(repo, [root, merge, side, "e" * 40])
    assert got == {root: True, merge: True, side: False, "e" * 40: False}


def test_the_ledger_is_read_from_the_fetched_branch_and_refuses_a_failed_fetch(tmp_path: Path) -> None:
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    repo = _repo(tmp_path)
    _git(repo, "remote", "add", "origin", str(origin))
    with pytest.raises(A.LedgerUnavailable, match="fetching"):
        A.read_ledger(repo, "b4_fire-1")
    entry = _ledger()
    path = repo / A.ledger_path("b4_fire-1", "run-1")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(entry))
    _git(repo, "checkout", "-q", "--orphan", A.LEDGER_BRANCH)
    _git(repo, "add", "fires")
    _git(repo, "commit", "-q", "-m", "block open")
    _git(repo, "push", "-q", "origin", A.LEDGER_BRANCH)
    tip = _git(repo, "rev-parse", "HEAD")
    assert A.read_ledger(repo, "b4_fire-1") == ([entry], tip)
    path.write_text(json.dumps({**entry, "harness_run_id": "run-2"}))
    _git(repo, "commit", "-q", "-am", "misnamed")
    _git(repo, "push", "-q", "origin", A.LEDGER_BRANCH)
    with pytest.raises(A.LedgerUnavailable, match="misnamed"):
        A.read_ledger(repo, "b4_fire-1")


# ─── guards the executor round found untested ────────────────────────────


def test_a_lone_attempt_2_is_exhausted_and_failed() -> None:
    records = _attempt(2, "run-2")
    state = _state(records, [_ledger("run-2", (*PAIR, 2))])
    assert (state.state, state.result) == (A.EXHAUSTED, "fail")
    assert state.reasons == ("attempt 2 with no attempt 1",)


def test_an_attempt_number_outside_1_and_2_exhausts() -> None:
    records = _attempt(3, "run-3")
    state = _state(records, [_ledger("run-3", (*PAIR, 3))])
    assert (state.state, state.result) == (A.EXHAUSTED, "fail")
    assert "outside" in state.reasons[0]


def test_two_block_open_records_for_one_run_are_a_fire_problem() -> None:
    problems = A.fire_problems(_attempt(), [_ledger(), _ledger()], FIRE)
    assert any("two block-open records" in p for p in problems), problems


@pytest.mark.parametrize("listed", [[], [(*PAIR, 1), ("fire_pit", 2, 1)]])
def test_not_started_must_be_exactly_the_planned_but_unopened(listed: list[Any]) -> None:
    """Round 4 hardening, both directions: an omitted attempt would escape consumption, an extra one is returned."""
    ledger = [_ledger("run-1", (*PAIR, 1), ("fire_pit", 2, 1))]
    records = [A.block_close_record(FIRE, "run-1", "cost_cap", listed, UTC)]
    problems = A.fire_problems(records, ledger, FIRE)
    if listed == [(*PAIR, 1), ("fire_pit", 2, 1)]:
        assert problems == []
    else:
        assert any("planned-but-unopened" in p for p in problems), problems


def test_a_ledger_record_without_its_envelope_is_a_fire_problem() -> None:
    entry = _ledger()
    del entry["_format_version"]
    problems = A.fire_problems(_attempt(), [entry], FIRE)
    assert any("format version" in p for p in problems), problems


def test_markers_carry_the_envelope_the_gate_reads() -> None:
    for rec in (
        A.attempt_open_record(FIRE, "run-1", (*PAIR, 1), ["A"], UTC),
        A.attempt_close_record(FIRE, "run-1", (*PAIR, 1), A.COMPLETE, UTC),
        A.block_close_record(FIRE, "run-1", A.COMPLETE, [], UTC),
    ):
        assert rec["_format_version"] == "1.0" and rec["mock"] is False and rec["ts"] == UTC
        assert rec["wall_clock_iso"] == "2025-12-15T00:00:00Z"


def test_the_evidence_judge_refuses_when_the_gate_context_reports_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    import _lint_git
    import lint_evidence_gate as G

    monkeypatch.setattr(_lint_git, "base_ref", lambda root: "base")
    monkeypatch.setattr(G, "build_ctx", lambda repo, base: (object(), ["prereg lint: x"]))
    with pytest.raises(A.EvidenceGateUnavailable, match="prereg lint"):
        A.git_evidence_judge(_SCRIPTS.parent)
