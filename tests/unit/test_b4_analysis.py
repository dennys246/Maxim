"""B4 prerequisite 7b: ``scripts/_b4_analysis.py``'s input contract, its reported-only lines, and the checks a
deletion probe showed no other test catches (approach note §14.4, §14.6; prereg Amendment 1).

The statistics themselves are pinned by golden counts in test_b4_prereq7b_gate.py.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_analysis as X  # noqa: E402

FP, DEC = X.FIRE_PIT, X.DECEPTIVE
CONF_ARMS = (*X.GATED_ARMS[X.CONFIRMATORY], "A", "maxim_all_off")

# B beats C on fire_pit and avoids on deceptive_fire; the floors fall between.
GOOD = {
    FP: {"A": 0, "B": 1, "C": 0, "bare_llm": 0, "llm_notes": 0, "llm_notes_C": 0, "maxim_all_off": 0},
    DEC: {"A": 1, "B": 0, "C": 1, "bare_llm": 1, "llm_notes": 1, "llm_notes_C": 1, "maxim_all_off": 1},
}


def _row(sc: str, value: int | Fraction, *, engaged: bool = True, lines: int = 2) -> dict[str, Any]:
    """A confirmatory/pilot row: ``value`` is the fire_pit ratio (as k/4) or the deceptive bool."""
    if sc == FP:
        v = Fraction(value)
        row = {"fire_approach_action_count": int(v * 4), "fire_pit_engagement_count": 4 if engaged else 0}
    else:
        row = {"first_contact_warm_self": bool(value), "fire_pit_engagement_count": 1 if engaged else 0}
    return {**row, X.RECALL_LINES_KEY: lines}


def _fire(phase: str, n: int, values: Any, *, arms: tuple[str, ...] = CONF_ARMS, **extra: Any) -> dict[str, Any]:
    """``values(sc, arm, t)`` or a ``{sc: {arm: v}}`` map gives each row's value."""

    def value(sc: str, arm: str, t: int) -> Any:
        return values(sc, arm, t) if callable(values) else values[sc][arm]

    trials = [
        {
            "scenario": sc,
            "trial": t,
            "final": "pass",
            "failed_attempts": 0,
            "rows": {a: _row(sc, value(sc, a, t)) for a in arms},
        }
        for sc in X.SCENARIOS
        for t in range(1, n + 1)
    ]
    base = {"phase": phase, "fire_id": "b4_x", "seed_base": 11, "n": n, "acked": False, "trials": trials}
    return {**base, "sessions": [], "resamples": 99, **extra}


def _engagement_fire(n: int = 6, **extra: Any) -> dict[str, Any]:
    trials = [
        {
            "scenario": sc,
            "trial": t,
            "final": "pass",
            "failed_attempts": 0,
            "rows": {a: {"metric_defined": True, "engaged": t % 2 == 0} for a in X.ENGAGEMENT_ARMS},
        }
        for sc in X.SCENARIOS
        for t in range(1, n + 1)
    ]
    base = {"phase": X.ENGAGEMENT, "fire_id": "b4_e", "seed_base": 1, "n": n, "acked": False, "trials": trials}
    return {**base, "sessions": [], **extra}


def _session(arm: str, sc: str = FP, status: str = "ok", duration: Any = 10, **extra: Any) -> dict[str, Any]:
    return {"record_kind": "harness_row", "arm": arm, "scenario": sc, "status": status, "duration_s": duration, **extra}


def _trial(fire: dict[str, Any], sc: str, t: int) -> dict[str, Any]:
    return next(x for x in fire["trials"] if x["scenario"] == sc and x["trial"] == t)


# ─── the constants are the one definition the harness and the gate import ───────────────────────────────────


def test_the_contract_constants() -> None:
    assert X.FAILURE_CAUSE_KEY == "failure_cause" and X.FAILURE_CAUSE_KEY in X.SESSION_KEYS
    assert set(X.SESSION_KEYS) == {"record_kind", "arm", "scenario", "status", "duration_s", "failure_cause"}
    assert X.ENGAGEMENT_MEASURE_KEYS == ("metric_defined", "engaged")
    assert X.NON_CONTACT_KEYS == ("agent_action_count", "total_actions")
    assert X.RECALL_LINES_KEY == "examine_recall_line_count"


# ─── _check: the fire's scalars (each validation on its own) ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        ({"seed_base": "11"}, "seed_base"),
        ({"seed_base": True}, "seed_base"),
        ({"fire_id": ""}, "fire_id"),
        ({"fire_id": 7}, "fire_id"),
        ({"n": 0}, "n 0"),
        ({"n": -1}, "n -1"),
        ({"n": True}, "n True"),
    ],
)
def test_each_scalar_of_a_pilot_fire_is_checked(edit: dict, needle: str) -> None:
    """A pilot reads neither seed_base nor fire_id, and an empty n = 0 fire meets the count: only _check refuses."""
    fire = _fire(X.PILOT, 6, GOOD, arms=X.GATED_ARMS[X.PILOT])
    if "n" in edit:
        fire["trials"] = []
    fire.update(edit)
    with pytest.raises(X.AnalysisError, match=needle):
        X.analyze(fire)


def test_a_duplicate_trial_is_refused_even_when_the_count_is_met() -> None:
    fire = _fire(X.PILOT, 6, GOOD, arms=X.GATED_ARMS[X.PILOT])
    _trial(fire, FP, 2)["trial"] = 1  # still six fire_pit trials
    with pytest.raises(X.AnalysisError, match="appears twice"):
        X.analyze(fire)


def test_a_failed_final_attempt_counts_at_least_one_failed_attempt() -> None:
    fire = _fire(X.PILOT, 6, GOOD, arms=X.GATED_ARMS[X.PILOT])
    _trial(fire, FP, 1).update(final="fail", failed_attempts=0, rows={})
    with pytest.raises(X.AnalysisError, match="counts no failed attempt"):
        X.analyze(fire)
    _trial(fire, FP, 1)["failed_attempts"] = 1
    assert X.analyze(fire)["failures"][FP] == 1


@pytest.mark.parametrize("phase", [X.PILOT, X.CONFIRMATORY, X.ENGAGEMENT])
def test_a_passing_trial_missing_a_read_arms_row_is_refused(phase: str) -> None:
    """A passing attempt has every pinned arm's ok row: a missing one is a malformed fire, never an undefined
    metric."""
    fire = _engagement_fire() if phase == X.ENGAGEMENT else _fire(phase, 6, GOOD)
    del _trial(fire, DEC, 3)["rows"]["C"]
    with pytest.raises(X.AnalysisError, match=r"no row for \['C'\]"):
        X.analyze(fire)


def test_a_passing_trial_without_rows_by_arm_is_refused() -> None:
    fire = _fire(X.PILOT, 6, GOOD, arms=X.GATED_ARMS[X.PILOT])
    _trial(fire, FP, 1)["rows"] = [1]
    with pytest.raises(X.AnalysisError, match="no rows by arm"):
        X.analyze(fire)


def test_a_non_string_arm_key_is_refused_not_a_traceback() -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    _trial(fire, FP, 1)["rows"][7] = _row(FP, 0)  # sorting it beside the str arms would raise TypeError
    with pytest.raises(X.AnalysisError, match="no rows by arm"):
        X.analyze(fire)


def test_an_extra_arm_row_that_is_not_a_mapping_is_refused() -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    _trial(fire, DEC, 2)["rows"]["zz_unpinned"] = "not a row"
    with pytest.raises(X.AnalysisError, match="the row is not a mapping"):
        X.analyze(fire)


# ─── sessions: the raw records (every phase) ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("phase", [X.PILOT, X.CONFIRMATORY, X.ENGAGEMENT])
def test_every_phase_reports_its_sessions(phase: str) -> None:
    records = [
        {"record_kind": "attempt_open", "b4": {}},
        _session("C", FP, "ok", 10),
        _session("C", FP, "ok", 15),
        _session("C", DEC, "failed", 2.5, failure_cause="SimRunFailed"),
        _session("C", DEC, "timeout", None, failure_cause="TimeoutError"),
        _session("A", DEC, "failed", None, failure_cause="SimRunFailed"),
    ]
    fire = _engagement_fire() if phase == X.ENGAGEMENT else _fire(phase, 6, GOOD)
    out = X.analyze({**fire, "sessions": records})["sessions"]
    assert out["by_scenario_arm"] == {
        FP: {
            "C": {
                "sessions": 2, "ok": 2, "failed": 0, "sessions_without_duration": 0,
                "sim_s": {"count": 2, "max": 15, "total": 25},
            }
        },
        DEC: {
            "A": {
                "sessions": 1, "ok": 0, "failed": 1, "sessions_without_duration": 1,
                "sim_s": {"count": 0, "max": None, "total": None},
            },
            "C": {
                "sessions": 2, "ok": 0, "failed": 2, "sessions_without_duration": 1,
                "sim_s": {"count": 1, "max": 2.5, "total": 2.5},
            },
        },
    }  # fmt: skip
    assert out["failure_causes"] == {"SimRunFailed": {"A": {DEC: 1}, "C": {DEC: 1}}, "TimeoutError": {"C": {DEC: 1}}}
    assert out["max_session_s"] == 15 and out["sessions_without_duration"] == 2
    assert isinstance(out["by_scenario_arm"][FP]["C"]["sim_s"]["total"], int)  # exact where the inputs are ints


def test_the_sim_times_do_not_depend_on_the_records_order() -> None:
    times = [2.0**53, 1e-300, 1.0, 0.5, 3.0, 0.5]  # builtin sum() gives 2**53 + 4, the exact sum rounds to + 6
    fire = _fire(X.PILOT, 6, GOOD, arms=X.GATED_ARMS[X.PILOT])
    got = [
        X.analyze({**fire, "sessions": [_session("C", FP, "ok", t) for t in order]})["sessions"]
        for order in (times, list(reversed(times)))
    ]
    assert got[0] == got[1]
    assert got[0]["by_scenario_arm"][FP]["C"]["sim_s"]["total"] == float(sum(Fraction(t) for t in times))


@pytest.mark.parametrize("duration", ["10", True, -1, float("nan"), float("inf"), [1]])
def test_a_malformed_duration_is_refused(duration: Any) -> None:
    fire = _fire(X.PILOT, 6, GOOD, arms=X.GATED_ARMS[X.PILOT])
    with pytest.raises(X.AnalysisError, match="duration_s"):
        X.analyze({**fire, "sessions": [_session("C", duration=duration)]})


@pytest.mark.parametrize(
    ("record", "needle"),
    [
        (_session("C", status="failed"), "not an identifier"),  # the cause is missing
        (_session("C", status="failed", failure_cause="boom: detail"), "not an identifier"),
        (_session("C", status="failed", failure_cause=3), "not an identifier"),
        (_session("", status="ok"), "no arm"),
        (_session("C", sc="lava"), "B4 scenario"),
        ("not a record", "not a mapping"),
    ],
)
def test_a_malformed_harness_row_is_refused(record: Any, needle: str) -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    with pytest.raises(X.AnalysisError, match=needle):
        X.analyze({**fire, "sessions": [record]})


def test_sessions_must_be_a_list() -> None:
    with pytest.raises(X.AnalysisError, match="sessions is not a list"):
        X.analyze({**_fire(X.PILOT, 6, GOOD, arms=X.GATED_ARMS[X.PILOT]), "sessions": None})


# ─── the engagement fire's rows (§14.4) ──────────────────────────────────────────────────────────────────────


def test_the_engagement_report_reads_the_measured_booleans() -> None:
    fire = _engagement_fire()
    _trial(fire, FP, 2)["rows"]["B"]["metric_defined"] = False
    out = X.analyze(fire)
    assert out["per_arm"][FP]["B"] == {"trials": 6, "ok": 6, "defined": 5, "engaged": 3}


@pytest.mark.parametrize(("key", "value"), [("metric_defined", None), ("engaged", 1), ("engaged", "yes")])
def test_an_engagement_row_without_its_measured_booleans_is_refused(key: str, value: Any) -> None:
    fire = _engagement_fire()
    row = _trial(fire, DEC, 4)["rows"]["llm_notes_C"]
    row.pop(key) if value is None else row.update({key: value})
    with pytest.raises(X.AnalysisError, match=key):
        X.analyze(fire)


# ─── the confirmatory rows' producer contract ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("arm", ["B", "maxim_all_off"])
@pytest.mark.parametrize("lines", [None, -1, True, 1.0])
def test_a_passing_row_without_its_recall_line_count_is_refused(arm: str, lines: Any) -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    row = _trial(fire, FP, 2)["rows"][arm]
    row.pop(X.RECALL_LINES_KEY) if lines is None else row.update({X.RECALL_LINES_KEY: lines})
    with pytest.raises(X.AnalysisError, match=X.RECALL_LINES_KEY):
        X.analyze(fire)


@pytest.mark.parametrize("bad", ["absent", None, -1, True, "3"])
@pytest.mark.parametrize("missing", X.NON_CONTACT_KEYS)
def test_a_gated_no_contact_row_without_the_non_contact_counts_is_refused(missing: str, bad: Any) -> None:
    """Absent, None or not a count all refuse (prereg item 16): never read as "not non-contact" (delta review 3)."""
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    row = {"first_contact_warm_self": None, "agent_action_count": 3, "total_actions": 3, X.RECALL_LINES_KEY: 0}
    if bad == "absent":
        del row[missing]
    else:
        row[missing] = bad
    _trial(fire, DEC, 1)["rows"]["llm_notes"] = row
    with pytest.raises(X.AnalysisError, match=missing):
        X.analyze(fire)


def test_non_contact_counts_present_but_failing_the_rule_are_undefined_not_refused() -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    _trial(fire, DEC, 1)["rows"]["B"] = {
        "first_contact_warm_self": None,
        "agent_action_count": 3,
        "total_actions": 4,
        X.RECALL_LINES_KEY: 0,
    }
    out = X.analyze(fire)
    assert out["exclusions"] == [{"scenario": DEC, "trial": 1, "undefined_arms": ["B"]}]


def test_an_ungated_arms_no_contact_row_needs_no_counts() -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    _trial(fire, DEC, 1)["rows"]["A"] = {"first_contact_warm_self": None, X.RECALL_LINES_KEY: 0}
    assert X.analyze(fire)["exclusions"] == []


# ─── reported-only lines ─────────────────────────────────────────────────────────────────────────────────────


def test_the_reported_contrasts_and_levels_are_exact_and_skip_only_their_own_undefined_trials() -> None:
    def value(sc: str, arm: str, t: int) -> Any:
        if sc == FP:
            return {"A": Fraction(1, 4), "B": Fraction(3, 4), "maxim_all_off": Fraction(1, 2)}.get(arm, 0)
        return {"A": t % 2, "B": 0, "maxim_all_off": 1, "llm_notes": t % 3 == 0}.get(arm, 1)

    fire = _fire(X.CONFIRMATORY, 6, value)
    _trial(fire, FP, 6)["rows"]["A"]["fire_pit_engagement_count"] = 0  # A undefined: not a gated arm
    out = X.analyze(fire)
    assert out["exclusions"] == []  # an ungated arm never excludes a trial
    c, lv = out["reported"]["contrasts"], out["reported"]["levels"]
    assert c[FP]["B-A"] == {"mean": [1, 2], "n": 5, "note": "anti-correlated with A"}
    assert c[FP]["A-maxim_all_off"] == {"mean": [-1, 4], "n": 5, "note": None}
    assert c[FP]["maxim_all_off-bare_llm"] == {"mean": [1, 2], "n": 6, "note": None}
    assert c[FP]["llm_notes-bare_llm"] == {"mean": [0, 1], "n": 6, "note": None}
    assert c[DEC]["B-A"]["mean"] == [-1, 2] and c[DEC]["llm_notes-bare_llm"]["mean"] == [-2, 3]
    assert lv[FP]["B"] == {"mean": [3, 4], "n": 6} and lv[DEC]["llm_notes"] == {"mean": [1, 3], "n": 6}


def test_the_reported_lines_are_reported_even_when_the_fire_is_incomplete() -> None:
    out = X.analyze(_fire(X.CONFIRMATORY, 6, GOOD, acked=True))
    assert out["verdict"] == X.INCOMPLETE
    assert {"contrasts", "levels", "recall_lines", "engaged_difference"} <= set(out["reported"])


def test_the_b_minus_c_engagement_difference_carries_its_direction() -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    for t in (1, 2, 3):
        _trial(fire, FP, t)["rows"]["C"]["fire_pit_engagement_count"] = 0  # C did not engage (and is undefined)
    _trial(fire, DEC, 1)["rows"]["B"]["fire_pit_engagement_count"] = 0
    d = X.analyze(fire)["reported"]["engaged_difference"]
    assert d == {FP: {"B_minus_C": [1, 2], "direction": 1}, DEC: {"B_minus_C": [-1, 6], "direction": -1}}


def test_the_recall_line_counts_are_tabulated_per_arm_and_scenario() -> None:
    fire = _fire(X.CONFIRMATORY, 6, GOOD)
    _trial(fire, FP, 1)["rows"]["B"][X.RECALL_LINES_KEY] = 7
    _trial(fire, FP, 2).update(final="fail", failed_attempts=1, rows={})  # a failed trial is never read
    lines = X.analyze(fire)["reported"]["recall_lines"]
    assert lines[FP]["B"] == {"sum": 2 * 4 + 7, "rows": 5}
    assert lines[DEC]["maxim_all_off"] == {"sum": 12, "rows": 6}
    assert set(lines[DEC]) == set(CONF_ARMS)


def test_the_engagement_caveat_fires_above_020_only() -> None:
    fire = _fire(X.CONFIRMATORY, 5, GOOD)
    out = X.analyze(fire)
    assert out["reported"]["engagement_caveats"] == []
    _trial(fire, DEC, 1)["rows"]["C"]["fire_pit_engagement_count"] = 0  # 1 − 4/5 = 0.20: not above
    assert X.analyze(fire)["reported"]["engagement_caveats"] == []
    _trial(fire, DEC, 2)["rows"]["C"]["fire_pit_engagement_count"] = 0  # 0.40
    assert X.analyze(fire)["reported"]["engagement_caveats"] == [
        f"{DEC}: P(engaged) differs between B and C by more than 0.20"
    ]


def test_every_reported_line_but_the_intervals_survives_the_gates_json_compare() -> None:
    """The gate compares the recompute with the stamp after a JSON round trip, intervals dropped
    (_evidence_b4._without_intervals): every other line must be deterministic and JSON-exact."""
    fire = _fire(X.CONFIRMATORY, 6, GOOD, sessions=[_session("C", duration=0.1), _session("B", duration=3)])
    stamped = json.loads(json.dumps(X.analyze(fire)))
    recomputed = json.loads(json.dumps(X.analyze({**fire, "report_intervals": False})))
    stamped["reported"].pop("intervals")
    assert stamped == recomputed


# ─── the gates: checks no golden count reaches ───────────────────────────────────────────────────────────────


def test_headroom_is_inclusive_at_the_bound() -> None:
    assert X.no_headroom(Fraction(7, 10), FP) and not X.no_headroom(Fraction(69, 100), FP)
    assert X.no_headroom(Fraction(3, 10), DEC) and not X.no_headroom(Fraction(31, 100), DEC)
    assert X.no_headroom(None, FP)


def test_a_comparator_mean_exactly_at_the_bound_has_no_headroom() -> None:
    def value(sc: str, arm: str, t: int) -> Any:
        if arm == "C":
            return Fraction(3, 4) if (sc == FP and t <= 4) else (Fraction(1, 2) if sc == FP else int(t > 7))
        return GOOD[sc][arm]

    fire = _fire(X.CONFIRMATORY, 10, value)  # fire_pit C mean (4·3/4 + 6·1/2)/10 = 0.6; deceptive C exactly 0.3
    out = X.analyze(fire)
    assert out["comparator_means"] == {FP: [3, 5], DEC: [3, 10]} and out["verdict"] == X.NO_HEADROOM


def test_g3_subtracts_the_llm_notes_contrast() -> None:
    """llm_notes ≠ llm_notes_C: G3's statistic is dir·[(B − C) − (llm_notes − llm_notes_C)] = 0 on each scenario."""
    vals = {
        FP: {**GOOD[FP], "llm_notes": 1, "llm_notes_C": 0},
        DEC: {**GOOD[DEC], "llm_notes": 0, "llm_notes_C": 1},
    }
    tests = X.analyze(_fire(X.CONFIRMATORY, 6, vals))["tests"]
    assert tests[f"G3:{FP}"]["statistic"] == [0, 1] and tests[f"G3:{DEC}"]["statistic"] == [0, 1]


def _varied(sc: str, arm: str, t: int) -> Any:
    """Per-trial values with spread, so a different stream gives a different k."""
    if sc == FP:
        return Fraction((t * 7 + len(arm)) % 5, 4) if arm != "C" else Fraction(t % 2, 4)
    return int((t * 5 + len(arm)) % 3 == 0) if arm != "C" else int(t % 3 != 0)


def test_the_sensitivity_run_has_its_own_streams() -> None:
    fire = _fire(X.CONFIRMATORY, 8, _varied, resamples=300)
    out = X.analyze(fire)
    assert "tests" in out
    counted, _f, _e = X._score(fire["trials"], X.GATED_ARMS[X.CONFIRMATORY], sensitivity=True)
    want = X._gates(counted, 11, "b4_x", ":sens", 300)
    plain = X._gates(counted, 11, "b4_x", "", 300)
    assert out["reported"]["sensitivity"] == want
    assert want != plain  # the label suffix is what separates them on this data


def test_the_sensitivity_run_scores_non_contact_on_deceptive_fire_only() -> None:
    fire = _fire(X.CONFIRMATORY, 10, GOOD)  # one exclusion in ten: inside the bound
    _trial(fire, FP, 1)["rows"]["B"] = {
        "fire_approach_action_count": 0,
        "fire_pit_engagement_count": 0,  # undefined on fire_pit
        "first_contact_warm_self": None,
        "agent_action_count": 3,
        "total_actions": 3,
        X.RECALL_LINES_KEY: 0,
    }
    out = X.analyze(fire)
    assert out["exclusions"] == [{"scenario": FP, "trial": 1, "undefined_arms": ["B"]}]
    # Sensitivity keeps the trial excluded on fire_pit: the remaining nine give B − bare_llm = 1 each.
    assert out["reported"]["sensitivity"][f"G2:{FP}"]["statistic"] == [1, 1]
