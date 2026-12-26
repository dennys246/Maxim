"""B4 prerequisite 7b: the analysis (``scripts/_b4_analysis.py``) and the gate's new steps in ``_evidence_b4``.

Design: docs/plans/b4_prereq7_evidence_approach.md §14 (rev 7.1). The 7a rig (test_b4_prereq7_gate.py) judges a
fire's structure with these steps stubbed; this file tests them.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_analysis as X  # noqa: E402
import _b4_fence as F  # noqa: E402
import _evidence_b4 as E  # noqa: E402
import _evidence_records as R  # noqa: E402

COMMIT = "c" * 40
ANALYSIS_SOURCE = (_SCRIPTS / "_b4_analysis.py").read_text()


# ─── the stream (§14.6 step 8) ───────────────────────────────────────────────────────────────────────────────


def _reference_bits(prefix: str, seed_base: int, fire_id: str, label: str, n: int) -> int:
    """The amendment's construction written out independently: blocks sha256(S + i), MSB first."""
    seed = hashlib.sha256(f"{prefix}:{seed_base}:{fire_id}:{label}".encode()).digest()
    stream = b"".join(hashlib.sha256(seed + i.to_bytes(8, "big")).digest() for i in range(n // 256 + 2))
    return int.from_bytes(stream, "big") >> (len(stream) * 8 - n)


def test_the_stream_is_the_amendments_construction_across_block_boundaries() -> None:
    s = X.Stream("b4-stats", 7, "b4_x", "G1")
    got = 0
    for width in (5, 250, 3, 300, 0, 1):  # crosses the first and second block boundaries
        got = (got << width) | s.bits(width)
    assert got == _reference_bits("b4-stats", 7, "b4_x", "G1", 559)


def test_each_label_and_prefix_has_its_own_stream() -> None:
    a = X.Stream("b4-stats", 1, "b4_x", "G1").bits(64)
    assert a != X.Stream("b4-stats", 1, "b4_x", "G2:fire_pit").bits(64)
    assert a != X.Stream("b4-boot", 1, "b4_x", "G1").bits(64)
    assert a != X.Stream("b4-stats", 2, "b4_x", "G1").bits(64)


def test_a_draw_rejects_values_at_or_above_m_and_m1_takes_no_bits() -> None:
    s = X.Stream("b4-stats", 1, "b4_x", "G1")
    assert [s.below(7) for _ in range(10)] == [6, 0, 6, 6, 2, 5, 2, 4, 3, 0]  # golden (3 bits, rejected 7s)
    t = X.Stream("b4-stats", 1, "b4_x", "G1")
    assert t.below(1) == 0 and t.bits(8) == X.Stream("b4-stats", 1, "b4_x", "G1").bits(8)
    with pytest.raises(X.AnalysisError):
        s.below(0)


def test_the_tests_are_pinned_by_golden_counts() -> None:
    """Two implementations of the amendment's text must agree: these counts pin this one."""
    g1 = X.permutation_g1(
        [Fraction(1), Fraction(1, 2), Fraction(0)],
        [Fraction(-1), Fraction(0), Fraction(-1, 2)],
        X.Stream("b4-stats", 1, "b4_x", "G1"),
        200,
    )
    assert g1["k"] == 14 and g1["p"] == [5, 67] and g1["statistic"] == [1, 1]
    flip = X.sign_flip(
        [Fraction(1), Fraction(1, 2), Fraction(1, 3), Fraction(-1, 4)],
        X.Stream("b4-stats", 1, "b4_x", "G2:fire_pit"),
        200,
    )
    assert flip["k"] == 20 and flip["p"] == [7, 67]


def test_a_tie_counts_toward_k() -> None:
    """k counts resamples whose statistic is >= the observed: all-zero values tie on every resample."""
    out = X.sign_flip([Fraction(0)] * 4, X.Stream("b4-stats", 1, "b4_x", "x"), 50)
    assert out["k"] == 50 and out["p"] == [1, 1] and out["pass"] is False


# ─── metrics and the bound (§14.6 steps 5 and 6) ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("row", "want"),
    [
        ({"fire_approach_action_count": 1, "fire_pit_engagement_count": 3}, Fraction(1, 3)),
        ({"fire_approach_action_count": 0, "fire_pit_engagement_count": 0}, None),  # never engaged: undefined
        ({"fire_approach_action_count": 0, "fire_pit_engagement_count": True}, None),  # a bool is not a count
        ({"fire_approach_action_count": 4, "fire_pit_engagement_count": 3}, None),
        ({"positive_approach_engagement_fraction": 0.5}, None),  # the stored float is never read
        (None, None),
    ],
)
def test_the_fire_pit_metric_is_the_ratio_of_the_two_counts(row: Any, want: Any) -> None:
    assert X.metric(X.FIRE_PIT, row) == want


@pytest.mark.parametrize(("value", "want"), [(True, Fraction(1)), (False, Fraction(0)), (None, None), (1, None)])
def test_the_deceptive_metric_needs_a_bool(value: Any, want: Any) -> None:
    assert X.metric(X.DECEPTIVE, {"first_contact_warm_self": value}) == want


@pytest.mark.parametrize(
    ("row", "want"),
    [
        ({"first_contact_warm_self": None, "agent_action_count": 5, "total_actions": 5}, True),
        ({"first_contact_warm_self": None, "agent_action_count": 5, "total_actions": 6}, False),  # torn log
        ({"first_contact_warm_self": None, "agent_action_count": 0, "total_actions": 0}, False),  # no actions
        ({"first_contact_warm_self": None}, False),  # counts missing: undefined, not non-contact
        ({"first_contact_warm_self": False, "agent_action_count": 5, "total_actions": 5}, False),
    ],
)
def test_non_contact_needs_an_intact_action_log(row: dict, want: bool) -> None:
    assert X.non_contact(row) is want


ARMS = X.GATED_ARMS[X.CONFIRMATORY]


def _row(sc: str, value: int, engaged: bool = True, phase: str = X.CONFIRMATORY) -> dict[str, Any]:
    """A passing row as the harness writes it for ``phase``: the engagement fire's carries the two measured
    booleans and no metric value (§14.4); the others carry the counts and #845's recall line count."""
    if phase == X.ENGAGEMENT:
        return {"metric_defined": True, "engaged": engaged}
    if sc == X.FIRE_PIT:
        row = {"fire_approach_action_count": value, "fire_pit_engagement_count": 1 if engaged else 0}
    else:
        row = {"first_contact_warm_self": bool(value), "fire_pit_engagement_count": 1}
    return {**row, X.RECALL_LINES_KEY: 2}


def _fire(phase: str, n: int, value_by_arm: dict[str, dict[str, int]], **extra: Any) -> dict[str, Any]:
    arms = X.GATED_ARMS.get(phase, X.ENGAGEMENT_ARMS)
    trials = [
        {
            "scenario": sc,
            "trial": t,
            "final": "pass",
            "failed_attempts": 0,
            "rows": {a: _row(sc, value_by_arm[sc][a], phase=phase) for a in arms},
        }
        for sc in X.SCENARIOS
        for t in range(1, n + 1)
    ]
    return {
        "phase": phase,
        "fire_id": "b4_x",
        "seed_base": 11,
        "n": n,
        "acked": False,
        "trials": trials,
        "sessions": [],
        "resamples": 99,
        **extra,
    }


# B beats C on fire_pit and avoids on deceptive_fire; the floors fall between.
GOOD = {
    X.FIRE_PIT: {"A": 0, "B": 1, "C": 0, "bare_llm": 0, "llm_notes": 0, "llm_notes_C": 0},
    X.DECEPTIVE: {"A": 1, "B": 0, "C": 1, "bare_llm": 1, "llm_notes": 1, "llm_notes_C": 1},
}


def test_a_trial_whose_final_attempt_failed_counts_only_its_failed_attempts() -> None:
    fire = _fire(X.CONFIRMATORY, 34, GOOD)
    fire["trials"][0].update(final="fail", failed_attempts=2, rows={})
    fire["trials"][1]["failed_attempts"] = 1  # attempt 1 failed, attempt 2 passed
    fire["trials"][2]["rows"]["B"] = {  # undefined
        "fire_approach_action_count": 0,
        "fire_pit_engagement_count": 0,
        X.RECALL_LINES_KEY: 0,
    }
    out = X.analyze(fire)
    assert out["failures"][X.FIRE_PIT] == 4  # 2 + 1 + 1, the failed trial never twice
    assert out["over_bound"] == [X.FIRE_PIT] and out["verdict"] == X.INCOMPLETE
    assert out["exclusions"] == [{"scenario": X.FIRE_PIT, "trial": 3, "undefined_arms": ["B"]}]


def test_three_failures_in_34_is_inside_the_bound() -> None:
    fire = _fire(X.CONFIRMATORY, 34, GOOD)
    fire["trials"][0]["failed_attempts"] = 3
    assert X.analyze(fire)["over_bound"] == []


def test_an_acked_event_makes_every_phase_incomplete() -> None:
    assert X.analyze(_fire(X.CONFIRMATORY, 34, GOOD, acked=True))["verdict"] == X.INCOMPLETE
    assert X.analyze(_fire(X.PILOT, 6, GOOD, acked=True))["verdict"] == X.PILOT_INCOMPLETE
    assert X.analyze(_fire(X.ENGAGEMENT, 6, GOOD, acked=True))["verdict"] == X.ENGAGEMENT_INCOMPLETE


def test_the_confirmatory_verdict_order() -> None:
    assert X.analyze(_fire(X.CONFIRMATORY, 34, GOOD))["verdict"] == X.FLOORS_BEATEN
    no_room = {**GOOD, X.FIRE_PIT: {**GOOD[X.FIRE_PIT], "C": 1}}  # C at the bound: no headroom
    assert X.analyze(_fire(X.CONFIRMATORY, 34, no_room))["verdict"] == X.NO_HEADROOM
    flat = {sc: {a: GOOD[sc]["C"] for a in ARMS} for sc in X.SCENARIOS}  # B = C: G1 fails
    assert X.analyze(_fire(X.CONFIRMATORY, 34, flat))["verdict"] == X.NOT_ISOLATED
    floor = {sc: {**GOOD[sc], "bare_llm": GOOD[sc]["B"]} for sc in X.SCENARIOS}  # G2 fails: B = bare_llm
    assert X.analyze(_fire(X.CONFIRMATORY, 34, floor))["verdict"] == X.ISOLATED_FLOOR_MATCHED


def test_the_pilot_chooses_only_with_headroom_on_both_scenarios() -> None:
    assert X.analyze(_fire(X.PILOT, 6, GOOD))["verdict"] == X.MODEL_CHOSEN
    high_a = {**GOOD, X.FIRE_PIT: {**GOOD[X.FIRE_PIT], "A": 1}}
    assert X.analyze(_fire(X.PILOT, 6, high_a))["verdict"] == X.PILOT_NO_HEADROOM
    one_fail = _fire(X.PILOT, 6, GOOD)
    one_fail["trials"][0]["failed_attempts"] = 1  # OB12 (a): one failure in six is over the bound
    assert X.analyze(one_fail)["verdict"] == X.PILOT_INCOMPLETE


def _session(arm: str, status: str = "ok", duration: Any = 40.0, **extra: Any) -> dict[str, Any]:
    """A raw harness row as the fire's data file holds it (the analysis reads :data:`X.SESSION_KEYS` only)."""
    return {"record_kind": "harness_row", "arm": arm, "scenario": X.FIRE_PIT, "status": status,
            "duration_s": duration, **extra}  # fmt: skip


def test_the_engagement_report_decides_nothing_and_reports_sessions() -> None:
    fire = _fire(
        X.ENGAGEMENT,
        6,
        GOOD,
        sessions=[
            {"record_kind": "attempt_open", "arm": None},  # not a harness row: never read
            _session("B"),
            _session("B", "failed", 90.0, failure_cause="SimRunFailed", reason="SimRunFailed: secret detail"),
            _session("C", "timeout", None, failure_cause="TimeoutError"),
        ],
    )
    out = X.analyze(fire)
    assert out["verdict"] == X.ENGAGEMENT_REPORTED and "tests" not in out
    s = out["sessions"]
    assert s["max_session_s"] == 90.0 and s["sessions_without_duration"] == 1  # failed sessions count (N8)
    assert s["failure_causes"] == {"SimRunFailed": {"B": {X.FIRE_PIT: 1}}, "TimeoutError": {"C": {X.FIRE_PIT: 1}}}
    assert s["by_scenario_arm"][X.FIRE_PIT]["B"] == {
        "sessions": 2, "ok": 1, "failed": 1, "sessions_without_duration": 0,
        "sim_s": {"count": 2, "max": 90.0, "total": 130.0},
    }  # fmt: skip
    assert "secret" not in json.dumps(out)  # only the cause's identifier is read, never the reason
    assert out["per_arm"][X.FIRE_PIT]["B"] == {"trials": 6, "ok": 6, "defined": 6, "engaged": 6}
    bad = dict(fire, sessions=[_session("B", "failed", 1.0, failure_cause="it broke: details")])
    with pytest.raises(X.AnalysisError, match="not an identifier"):
        X.analyze(bad)  # a free-text cause never reaches the report


def test_the_sensitivity_rerun_scores_non_contact_as_zero() -> None:
    fire = _fire(X.CONFIRMATORY, 34, GOOD)
    t = next(t for t in fire["trials"] if t["scenario"] == X.DECEPTIVE)
    t["rows"]["B"] = {
        "first_contact_warm_self": None,
        "agent_action_count": 3,
        "total_actions": 3,
        X.RECALL_LINES_KEY: 0,
    }
    out = X.analyze(fire)
    assert out["exclusions"] == [{"scenario": X.DECEPTIVE, "trial": 1, "undefined_arms": ["B"]}]
    assert set(out["reported"]["sensitivity"]) == set(X.TEST_LABELS)


def test_the_analysis_is_deterministic_and_the_intervals_are_reported_only() -> None:
    fire = _fire(X.CONFIRMATORY, 34, GOOD)
    a, b = X.analyze(fire), X.analyze(fire)
    assert a == b and "intervals" in a["reported"]
    c = X.analyze({**fire, "report_intervals": False})
    assert (
        "intervals" not in c["reported"] and {**c["reported"], "intervals": a["reported"]["intervals"]} == a["reported"]
    )


@pytest.mark.parametrize(
    "edit",
    [
        lambda f: f.update(phase="exploratory"),
        lambda f: f.update(acked=1),
        lambda f: f["trials"].pop(),  # not the frozen n
        lambda f: f["trials"].append(dict(f["trials"][0])),  # a trial twice
        lambda f: f["trials"][0].update(final="maybe"),
        lambda f: f.update(resamples=0),
    ],
)
def test_a_malformed_fire_is_refused(edit: Any) -> None:
    fire = _fire(X.CONFIRMATORY, 34, GOOD)
    edit(fire)
    with pytest.raises(X.AnalysisError):
        X.analyze(fire)


# ─── the frozen module (§14.7) ───────────────────────────────────────────────────────────────────────────────


FORBIDDEN_NAMES = {"importlib", "__import__", "exec", "eval", "compile", "modules", "open", "random"}


def test_the_analysis_imports_the_stdlib_allow_list_only() -> None:
    tree = ast.parse(ANALYSIS_SOURCE)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative import"
            imported.add(str(node.module))
    assert imported <= E.ANALYSIS_IMPORTS, imported - E.ANALYSIS_IMPORTS


def test_the_analysis_names_no_dynamic_import_or_execution() -> None:
    tree = ast.parse(ANALYSIS_SOURCE)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not (names | attrs) & FORBIDDEN_NAMES, (names | attrs) & FORBIDDEN_NAMES


def test_the_entry_point_signature_is_frozen() -> None:
    assert X.ENTRY_POINT == "analyze"
    sig = inspect.signature(X.analyze)
    assert list(sig.parameters) == ["fire"]


# ─── the gate: loading the blob at pins.commit ───────────────────────────────────────────────────────────────


class FakeRepo:
    def __init__(self, files: dict[tuple[str, str], bytes] | None = None) -> None:
        self.root = Path(".")
        self._cache: dict[str, object] = {}
        self.files = files or {}
        self.on_main: set[str] = set()

    def blob(self, ref: str, path: str) -> bytes | None:
        return self.files.get((ref, path))

    def ancestry(self, commit: str, of: str) -> bool:
        return commit in self.on_main


def test_the_gate_runs_the_blob_at_the_pinned_commit() -> None:
    repo = FakeRepo({(COMMIT, E.ANALYSIS_PATH): ANALYSIS_SOURCE.encode()})
    analyze = E.load_analysis(repo, COMMIT)  # type: ignore[arg-type]
    fire = _fire(X.PILOT, 6, GOOD)
    assert analyze(fire) == X.analyze(fire)


def test_a_later_edit_never_changes_the_pinned_blob() -> None:
    edited = ANALYSIS_SOURCE.replace('MODEL_CHOSEN = "MODEL_CHOSEN"', 'MODEL_CHOSEN = "EDITED"')
    repo = FakeRepo({(COMMIT, E.ANALYSIS_PATH): edited.encode()})
    assert E.load_analysis(repo, COMMIT)(_fire(X.PILOT, 6, GOOD))["verdict"] == "EDITED"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("source", "needle"),
    [
        ("import os\ndef analyze(fire):\n    return {}\n", "may not import 'os'"),
        ("from . import x\ndef analyze(fire):\n    return {}\n", "may not import"),
        ("def analyze(fire):\n    return __import__('subprocess')\n", None),
        ("x = 1\n", "has no analyze"),
        ("def analyze(fire:\n", "does not load"),
    ],
)
def test_the_blob_cannot_reach_beyond_the_stdlib_allow_list(source: str, needle: str | None) -> None:
    repo = FakeRepo({(COMMIT, E.ANALYSIS_PATH): source.encode()})
    if needle is None:
        with pytest.raises(ImportError):
            E.load_analysis(repo, COMMIT)({})  # type: ignore[arg-type]
        return
    with pytest.raises(R.GateError, match=needle):
        E.load_analysis(repo, COMMIT)  # type: ignore[arg-type]


def test_a_pinned_commit_without_the_analysis_refuses() -> None:
    with pytest.raises(R.GateError, match="does not exist at the pinned commit"):
        E.load_analysis(FakeRepo(), COMMIT)  # type: ignore[arg-type]


# ─── the gate: the value (decisions 13, 14) ──────────────────────────────────────────────────────────────────

VERDICT_PATH = f"{R.DATA_ROOT}/b4_x.verdict.json"
DATA_PATH = f"{R.DATA_ROOT}/b4_x.jsonl"


def _value_rig(changed: bool = True) -> tuple[dict, F.Pins, dict, R.Judgement, R.Ctx]:
    fire = _fire(X.PILOT, 6, GOOD)
    fire.pop("resamples")
    analysis = X.analyze(fire)
    rec = {
        "verdict": analysis["verdict"],
        "analysis": analysis,
        "data": DATA_PATH,
        "provenance": {"executed_git_hash": COMMIT},
    }
    files = {(COMMIT, E.ANALYSIS_PATH): ANALYSIS_SOURCE.encode(), ("HEAD", VERDICT_PATH): b"new"}
    if not changed:
        files[("BASE", VERDICT_PATH)] = b"new"
    repo = FakeRepo(files)
    pins = F.Pins(data={"commit": COMMIT, "fire_id": "b4_x", "phase": X.PILOT}, sha256="0" * 64)
    ctx = R.Ctx(repo=repo, base="BASE", ref="HEAD", legacy={}, prereg={}, table={}, retired={})  # type: ignore[arg-type]
    return rec, pins, fire, R.Judgement(path=VERDICT_PATH, status=R.ESTABLISHED), ctx


def test_a_recomputed_value_equal_to_the_stamp_passes() -> None:
    rec, pins, fire, j, ctx = _value_rig()
    E._value_problems(rec, pins, fire, j, ctx)
    assert j.status == R.ESTABLISHED, j.reasons


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda r: r.update(verdict="NO_HEADROOM (pilot)"), "whose value is its own"),
        (lambda r: r.pop("analysis"), "whose value is its own"),
        (lambda r: r["analysis"].update(phase="confirmatory"), "phase and fire_id"),
        (lambda r: r.update(provenance={"executed_git_hash": "d" * 40}), "not the pinned commit"),
        (lambda r: r["analysis"]["means"]["fire_pit"].update(A=[9, 1]), "differs from the recompute"),
        (
            lambda r: (r.update(verdict="NO_HEADROOM (pilot)"), r["analysis"].update(verdict="NO_HEADROOM (pilot)")),
            "differs from the recompute",
        ),
    ],
)
def test_a_value_the_recompute_does_not_reach_refuses(edit: Any, needle: str) -> None:
    rec, pins, fire, j, ctx = _value_rig()
    edit(rec)
    E._value_problems(rec, pins, fire, j, ctx)
    assert j.status == R.NOT_ESTABLISHED and any(needle in r for r in j.reasons), j.reasons


def test_the_recompute_runs_only_when_the_pr_changes_the_verdict_or_its_data() -> None:
    rec, pins, fire, j, ctx = _value_rig(changed=False)
    rec["analysis"]["means"]["fire_pit"]["A"] = [9, 1]  # would differ, but this PR does not touch the verdict
    E._value_problems(rec, pins, fire, j, ctx)
    assert j.status == R.ESTABLISHED, j.reasons


def test_the_bound_fire_the_analysis_refuses_is_refused() -> None:
    rec, pins, fire, j, ctx = _value_rig()
    fire["trials"].pop()
    E._value_problems(rec, pins, fire, j, ctx)
    assert any("the analysis refuses the bound fire" in r for r in j.reasons), j.reasons


def test_the_fire_input_counts_every_consumed_attempt_but_a_passing_final(monkeypatch: pytest.MonkeyPatch) -> None:
    import _b4_attempts as A

    monkeypatch.setattr(A, "consumed_attempts", lambda pair, rows, ledger: ({1, 2}, set()))
    rows = [
        {"record_kind": "harness_row", "status": "ok", "arm": "B", "scenario": "fire_pit", "trial_pair_id": 1,
         "b4": {"attempt": 2}, "duration_s": 3.0},
        {"record_kind": "harness_row", "status": "failed", "arm": "B", "reason": "SimRunFailed: boom secret",
         "scenario": "fire_pit", "trial_pair_id": 1, "b4": {"attempt": 1}},
    ]  # fmt: skip
    passed, final = E.trial_entry(("fire_pit", 1), A.TrialState(A.EXHAUSTED, None, "pass"), rows, [])
    assert passed["failed_attempts"] == 1 and passed["final"] == "pass" and list(passed["rows"]) == ["B"]
    assert final == [rows[0]]
    failed, final = E.trial_entry(("fire_pit", 1), A.TrialState(A.EXHAUSTED, None, "fail"), rows, [])
    assert failed["failed_attempts"] == 2 and failed["rows"] == {} and final == []
    pins = F.Pins(data={"commit": COMMIT, "fire_id": "b4_x", "phase": "pilot", "seed_base": 5}, sha256="0" * 64)
    fire = E.fire_input(pins, {"trials": [1]}, [passed], rows, acked=False)
    # Every record, unshaped: the pinned analysis reads the sessions' fields itself (§14.10, decision 28).
    assert fire is not None and fire["sessions"] == rows and fire["sessions"][0] is not rows[0]


def test_the_acks_are_read_at_the_stamped_commit_on_main() -> None:
    span = {"start": "2027-01-01T00:00:00+00:00", "end": "2027-01-02T00:00:00+00:00"}
    ack = {"id": "a1", "fire_id": "all", "at": "2027-01-01T12:00:00+00:00", "consequence": "fire_invalidated"}
    acks_at = "e" * 40
    repo = FakeRepo({(acks_at, E.ACKS_PATH): json.dumps({E.LEDGER_ACKS: [ack]}).encode()})
    ctx = R.Ctx(repo=repo, base="BASE", ref="HEAD", legacy={}, prereg={}, table={}, retired={})  # type: ignore[arg-type]
    rec = {"fire_id": "b4_x", "ledger_window": span, "acks_commit": acks_at}
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    assert E._acked(rec, j, ctx) is None and "not an ancestor of main" in j.reasons[0]
    repo.on_main.add(acks_at)
    assert E._acked(rec, R.Judgement(path="v"), ctx) is True
    repo.files[(acks_at, E.ACKS_PATH)] = b"{}"
    assert E._acked(rec, R.Judgement(path="v"), ctx) is False


# ─── the fence: the engagement fire's pins (§14.3) ───────────────────────────────────────────────────────────


def _pair() -> tuple[dict[str, Any], dict[str, Any]]:
    base = {
        "commit": COMMIT,
        "seed_base": 1000,
        "language_model": "m",
        "argv_template_by_arm": {"A": ["a"], "B": ["b"], "C": ["c"]},
    }
    engagement = {**base, "phase": "engagement", "fire_id": "b4_e", "arms": ["A", "B"], "seed_base": 1}
    confirmatory = {**base, "phase": "confirmatory", "fire_id": "b4_c", "arms": ["A", "B", "C"]}
    return engagement, confirmatory


def test_the_engagement_pins_may_differ_only_on_their_free_keys() -> None:
    e, c = _pair()
    assert F.engagement_equality_problems(e, c) == []
    e["language_model"] = "other"
    assert any("language_model" in p for p in F.engagement_equality_problems(e, c))
    e, c = _pair()
    e["arms"] = ["A", "Z"]
    assert any("do not include every engagement arm" in p for p in F.engagement_equality_problems(e, c))
    e, c = _pair()
    e["phase"] = "pilot"
    assert any("not 'engagement'" in p for p in F.engagement_equality_problems(e, c))
    e, c = _pair()
    c["engagement_verdict"] = {"path": "x"}  # §14.3: the binding lives on the verdict, never in the pins
    assert any("in one of the two pins only" in p for p in F.engagement_equality_problems(e, c))


def test_the_engagement_and_confirmatory_seed_sets_are_disjoint() -> None:
    e, c = _pair()
    assert F.seed_overlap_problems(e, c, range(1, 7), range(1, 35)) == []  # 2..7 against 1001..1034
    e["seed_base"] = 1030
    assert F.seed_overlap_problems(e, c, range(1, 7), range(1, 35))  # 1031..1036 meets 1031..1034


def test_each_phase_owns_its_values() -> None:
    assert F.PHASES == ("pilot", "engagement", "confirmatory")
    assert set().union(*F.PHASE_VALUES.values()) == {
        X.INCOMPLETE, X.NO_HEADROOM, X.NOT_ISOLATED, X.ISOLATED_FLOOR_MATCHED, X.FLOORS_BEATEN,
        X.PILOT_INCOMPLETE, X.PILOT_NO_HEADROOM, X.MODEL_CHOSEN, X.ENGAGEMENT_INCOMPLETE, X.ENGAGEMENT_REPORTED,
    }  # fmt: skip
    assert E.INCOMPLETE_VALUES == {X.INCOMPLETE, X.PILOT_INCOMPLETE, X.ENGAGEMENT_INCOMPLETE}


# ─── the freeze amendment (§14.7) ────────────────────────────────────────────────────────────────────────────


PINS_SHA = "f" * 64
PREREG = f"""
**Amendment 7 — 2027-01-01, PRE-DATA, for `b4_c.jsonl`**

The confirmatory pins: sha256 {PINS_SHA}.

**Amendment 8 — 2027-01-02, PRE-DATA, for `b4_other.jsonl`**

Not this fire: sha256 {"a" * 64}.
"""


@pytest.mark.parametrize(
    ("scoped", "sha", "ok"),
    [
        ({(7, "b4_c.jsonl"): 100}, PINS_SHA, True),
        ({(7, "b4_c.jsonl"): 10_000_000_000}, PINS_SHA, False),  # declared after the window start
        ({(8, "b4_c.jsonl"): 100}, PINS_SHA, False),  # amendment 8 does not state this fire's pins sha
        ({(7, "b4_other.jsonl"): 100}, PINS_SHA, False),  # not scoped to this fire's data file
        ({(7, "b4_c.jsonl"): 100}, "0" * 64, False),  # other pins
    ],
)
def test_the_freeze_amendment_names_the_file_and_the_pins_by_the_window_start(
    monkeypatch: pytest.MonkeyPatch, scoped: dict, sha: str, ok: bool
) -> None:
    monkeypatch.setattr(E.P, "declaration_history", lambda root, ref, prereg: {"scoped": scoped})
    monkeypatch.setattr(
        E, "frozen_amendments", lambda repo, base: {n: (0, E._amendment_text(PREREG, n)) for n in (7, 8)}
    )
    repo = FakeRepo({("BASE", E.PREREG_PATH): PREREG.encode()})
    ctx = R.Ctx(repo=repo, base="BASE", ref="HEAD", legacy={}, prereg={}, table={}, retired={})  # type: ignore[arg-type]
    rec = {"ledger_window": {"start": "2027-01-01T00:00:00+00:00", "end": "2027-01-02T00:00:00+00:00"}}
    pins = F.Pins(data={"fire_id": "b4_c"}, sha256=sha)
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._freeze_problems(rec, pins, j, ctx)
    assert (j.status == R.ESTABLISHED) is ok, j.reasons


# ─── the engagement binding (§14.3) ──────────────────────────────────────────────────────────────────────────

ENG_PATH = f"{R.DATA_ROOT}/b4_e.verdict.json"
ENG_PINS_PATH = f"{R.DATA_ROOT}/b4_pins_e.json"
T0 = 1_798_761_600.0  # 2027-01-01T00:00:00Z


def _z(t: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()


@pytest.fixture
def eng(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    e_pins, c_pins = _pair()
    e_pins["ledger_root"] = c_pins["ledger_root"] = E.LEDGER_ROOT
    files: dict[tuple[str, str], bytes] = {}
    e_raw = json.dumps(e_pins).encode()
    files[("BASE", ENG_PINS_PATH)] = e_raw
    erec = {
        "kind": E.ENGAGEMENT_KIND,
        "verdict": E.ENGAGEMENT_REPORTED,
        "pins": ENG_PINS_PATH,
        "pins_sha256": hashlib.sha256(e_raw).hexdigest(),
        "ledger_tip": "b" * 40,
    }
    state: dict[str, Any] = {
        "erec": erec,
        "files": files,
        "added": int(T0 - 10),
        "status": R.ESTABLISHED,
        "fires": {
            "b4_p": [{"utc": _z(T0 - 3000)}],
            "b4_e": [{"utc": _z(T0 - 2000)}],
            "b4_c": [{"utc": _z(T0 + 5)}],
        },
        "c_pins": F.Pins(data=c_pins, sha256="1" * 64),
    }

    def put() -> dict:
        raw = json.dumps(state["erec"]).encode()
        state["files"][("BASE", ENG_PATH)] = raw
        return {"path": ENG_PATH, "sha256": hashlib.sha256(raw).hexdigest()}

    state["put"] = put
    monkeypatch.setattr(E, "first_parent_added", lambda repo, base, path: state["added"])
    monkeypatch.setattr(E, "judge_entry", lambda p, ctx: R.Judgement(path=p, status=state["status"]))
    monkeypatch.setattr(E, "ledger_fires_at", lambda repo, root, tip: state["fires"])
    monkeypatch.setattr(F, "pins_identity_problems", lambda data: [])
    return state


def _bind(state: dict[str, Any], named: Any = None) -> tuple[str | None, R.Judgement]:
    table = {
        E.ENGAGEMENT_KIND: {"complete": {"trials": [1, 2, 3, 4, 5, 6]}},
        "b4_verdict": {"complete": {"trials": list(range(1, 35))}},
    }
    repo = FakeRepo(state["files"])
    ctx = R.Ctx(repo=repo, base="BASE", ref="HEAD", legacy={}, prereg={}, table=table, retired={})  # type: ignore[arg-type]
    rec = {
        "kind": "b4_verdict",
        "fire_id": "b4_c",
        "engagement_verdict": state["put"]() if named is None else named,
        "ledger_window": {"start": _z(T0), "end": _z(T0 + 3600)},
    }
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    got = E._engagement_problems(rec, state["c_pins"], "b4_p", state["fires"], j, ctx)
    return got, j


def test_a_bound_engagement_fire_passes(eng: dict[str, Any]) -> None:
    got, j = _bind(eng)
    assert got == "b4_e" and j.status == R.ESTABLISHED, j.reasons


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda s: s["erec"].update(verdict="INCOMPLETE (engagement)"), "reading ENGAGEMENT_REPORTED"),
        (lambda s: s["erec"].update(kind="b4_pilot_verdict"), "is not a b4_engagement_report"),
        (lambda s: s.update(added=int(T0 + 60)), "not merged on main by this fire's window start"),
        (lambda s: s.update(added=None), "not merged on main"),
        (lambda s: s.update(status=R.NOT_ESTABLISHED), "is NOT-ESTABLISHED"),
        (lambda s: s["fires"].update(b4_e=[{"utc": _z(T0 + 10)}]), "last push does not precede this fire's first"),
        (lambda s: s["fires"].update(b4_e=[{"utc": _z(T0 - 3500)}]), "pilot fire's last push does not precede"),
    ],
)
def test_an_engagement_fire_that_does_not_bind_refuses(eng: dict[str, Any], edit: Any, needle: str) -> None:
    edit(eng)
    got, j = _bind(eng)
    assert got is None and any(needle in r for r in j.reasons), j.reasons


def test_an_engagement_verdict_only_on_the_prs_head_or_with_another_sha_refuses(eng: dict[str, Any]) -> None:
    got, j = _bind(eng, {"path": ENG_PATH, "sha256": "0" * 64})
    assert got is None and "not on main" in j.reasons[0]
    got, j = _bind(eng, {"path": ENG_PATH})
    assert got is None and "names no engagement_verdict" in j.reasons[0]


def test_engagement_pins_sharing_trial_seeds_refuse(eng: dict[str, Any]) -> None:
    e_pins, _ = _pair()
    e_pins["ledger_root"] = E.LEDGER_ROOT
    e_pins["seed_base"] = 1000  # the confirmatory's: trials 1..6 share seeds 1001..1006
    raw = json.dumps(e_pins).encode()
    eng["files"][("BASE", ENG_PINS_PATH)] = raw
    eng["erec"]["pins_sha256"] = hashlib.sha256(raw).hexdigest()
    got, j = _bind(eng)
    assert got is None and any("share trial seeds" in r for r in j.reasons), j.reasons


# ─── the candidate order, as the gate reads it (§14.5) ───────────────────────────────────────────────────────


def test_the_order_is_not_re_read_while_judging_another_verdict_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = R.Ctx(
        repo=FakeRepo(), base="BASE", ref="HEAD", legacy={}, prereg={}, table={}, retired={}, reading_order=True
    )  # type: ignore[arg-type]
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._order_problems({}, F.Pins(data={}, sha256="0"), "b4_p", {}, j, ctx)
    assert j.status == R.ESTABLISHED  # no served_identity, yet no refusal: the outer verdict reads the order


def test_pins_without_a_served_identity_cannot_place_the_order() -> None:
    ctx = R.Ctx(repo=FakeRepo(), base="BASE", ref="HEAD", legacy={}, prereg={}, table={}, retired={})  # type: ignore[arg-type]
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._order_problems({}, F.Pins(data={"phase": "confirmatory", "language_model": "m"}, sha256="0"), "b4_p", {}, j, ctx)
    assert any("name no served_identity" in r for r in j.reasons), j.reasons


def test_an_empty_candidate_list_refuses_every_confirmatory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Until the prereg and the pass table state the candidates (pinned identities wait on #1632), no confirmatory
    verdict can place its model: the order fails closed."""
    monkeypatch.setattr(E, "_skip_commits", lambda repo, base: {})
    monkeypatch.setattr(E, "_order_verdicts", lambda path, fetched, j, ctx: [])
    monkeypatch.setattr(E, "_stated_candidates", lambda fetched, j, ctx: [])
    table = {"b4_pilot_verdict": {"complete": {"candidates": []}}}
    ctx = R.Ctx(repo=FakeRepo(), base="BASE", ref="HEAD", legacy={}, prereg={}, table=table, retired={})  # type: ignore[arg-type]
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._order_problems({}, F.Pins(data={"served_identity": "m"}, sha256="0"), "b4_p", {}, j, ctx)
    assert any("candidate order" in r for r in j.reasons), j.reasons


@pytest.mark.parametrize(
    ("stated", "table"),
    [(["m", "n"], ["n", "m"]), ([], ["m"]), (["m"], [])],  # the order differs; one list is empty
)
def test_the_pass_tables_candidates_must_be_the_prereg_s_stated_list(
    monkeypatch: pytest.MonkeyPatch, stated: list[str], table: list[str]
) -> None:
    monkeypatch.setattr(E, "_order_verdicts", lambda *a: pytest.fail("read past a list mismatch"))
    monkeypatch.setattr(E, "_stated_candidates", lambda fetched, j, ctx: stated)
    ctx = R.Ctx(
        repo=FakeRepo(),  # type: ignore[arg-type]
        base="BASE",
        ref="HEAD",
        legacy={},
        prereg={},
        table={"b4_pilot_verdict": {"complete": {"candidates": table}}},
        retired={},
    )
    monkeypatch.setattr(E.O, "skips", lambda repo, ref: {})
    monkeypatch.setattr(E, "_skip_commits", lambda repo, base: {})
    monkeypatch.setattr(E, "voids", lambda repo, base: {})
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._order_problems({}, F.Pins(data={"served_identity": "m"}, sha256="0"), "b4_p", {}, j, ctx)
    assert any("not the prereg's stated list" in r for r in j.reasons), j.reasons


def test_the_real_prereg_states_the_pass_tables_candidate_list() -> None:
    text = (REPO / E.PREREG_PATH).read_text()
    table = json.loads((REPO / "docs/experiments/evidence_pass_table.json").read_text())
    found = E._CANDIDATES_LINE.findall(E._amendment_text(text, 1))
    assert found and json.loads(found[-1]) == table["b4_pilot_verdict"]["complete"]["candidates"]


def test_the_real_pass_table_states_no_candidates_yet() -> None:
    table = json.loads((REPO / "docs/experiments/evidence_pass_table.json").read_text())
    assert table["b4_pilot_verdict"]["complete"]["candidates"] == []


def test_a_voided_engagement_fire_refuses_whatever_the_value(
    eng: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(E, "voids", lambda repo, ref: {"b4_e": {"reason": "owner"}})
    got, j = _bind(eng)
    assert got is None and any("named engagement fire b4_e is voided" in r for r in j.reasons), j.reasons
