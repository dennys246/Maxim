"""B4 prerequisite 7a: the evidence gate's side (docs/plans/b4_prereq7_evidence_approach.md, rev 3).

The pins' ``phase`` and the pilot-equality check (``_b4_fence``); the pass table's three B4 kinds, their ``values``,
the ``b4_fire`` spec and the cross-kind obligation (``lint_evidence_gate``); the ``b4_fire`` rule
(``_evidence_b4``, its git- and network-backed seams replaced); the T1-2 obligation over both B4 kinds and the B4
append-only rule (``lint_bf2_obligation``); a B4 row's top-level ``ts`` (``benchmark_cross_session``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_b4_harness_fence import COMMIT, PINS

REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_attempts as A  # noqa: E402
import _b4_fence as F  # noqa: E402
import _evidence_b4 as E  # noqa: E402
import _evidence_records as R  # noqa: E402
import benchmark_cross_session as H  # noqa: E402
import lint_bf2_obligation as B  # noqa: E402
import lint_evidence_gate as G  # noqa: E402

TABLE = json.loads((REPO / G.PASS_TABLE).read_text())
FIRE_ID = "b4_fire-1"
DATA = f"{R.DATA_ROOT}/{FIRE_ID}.jsonl"
PINS_PATH = f"{R.DATA_ROOT}/b4_pins_fire-1.json"
VERDICT_PATH = f"{R.DATA_ROOT}/{FIRE_ID}_verdict.json"
PILOT_PATH = f"{R.DATA_ROOT}/b4_pilot-1_verdict.json"
PILOT_PINS_PATH = f"{R.DATA_ROOT}/b4_pins_pilot-1.json"
TIP = "a" * 40
T0 = 1_800_000_000.0


# ─── the pins: phase and pilot equality ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("phase", [None, "", "Pilot", "exploratory", 1])
def test_the_pins_name_their_phase(phase: Any) -> None:
    assert any("phase" in p for p in F.pins_identity_problems({**PINS, "phase": phase}))
    assert not any("phase" in p for p in F.pins_identity_problems(PINS))


def _pilot_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    confirmatory = copy.deepcopy(PINS)
    pilot = copy.deepcopy(PINS)
    pilot.update(phase="pilot", fire_id="b4_pilot-1", arms=["A"])
    return pilot, confirmatory


def test_a_confirmatory_fire_equal_to_its_pilot_but_the_free_keys_passes() -> None:
    pilot, confirmatory = _pilot_pair()
    # A per-arm map differs on an arm the pilot does not run (N-7): still equal.
    confirmatory["tools_by_arm"]["B"] = [["maxim.tools.speech::Say", "aut"]]
    assert F.pilot_equality_problems(pilot, confirmatory) == []


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda p, c: c.update(seed_base=c["seed_base"] + 1), "'seed_base' differs"),
        (lambda p, c: c.update(language_model="other"), "in one of the two pins only"),
        (lambda p, c: c["tools_by_arm"].update(A=[]), "tools_by_arm['A'] differs"),
        (lambda p, c: c["argv_template_by_arm"].pop("A"), "argv_template_by_arm['A'] differs"),
        (lambda p, c: c.update(arms=["B"]), "do not include every pilot arm"),
        (lambda p, c: c.update(fire_id=p["fire_id"]), "share a fire_id"),
        (lambda p, c: c.update(phase="pilot"), "not 'confirmatory'"),
        (lambda p, c: p.update(phase="confirmatory"), "not 'pilot'"),
        (lambda p, c: c.update(tools_by_arm=[]), "not an object in both"),
    ],
)
def test_the_pilot_equality_check_fails_closed(edit: Any, needle: str) -> None:
    pilot, confirmatory = _pilot_pair()
    edit(pilot, confirmatory)
    assert any(needle in p for p in F.pilot_equality_problems(pilot, confirmatory)), F.pilot_equality_problems(
        pilot, confirmatory
    )


def test_every_per_arm_pin_key_is_compared_per_arm() -> None:
    """A per-arm map the check does not know is compared whole (fail closed); this keeps the list current."""
    per_arm = {k for k in PINS if k.endswith("_by_arm")} | {"arm_env_sha256"}
    assert per_arm <= set(F.PER_ARM_PIN_KEYS)


# ─── the pass table ──────────────────────────────────────────────────────────────────────────────────────────


def test_the_pass_table_carries_the_four_b4_kinds_with_their_values_and_specs() -> None:
    assert G.pass_table_problems(TABLE, "HEAD") == []
    assert set(R.B4_KINDS) == {"b4_verdict", "b4_narrow_verdict", "b4_pilot_verdict", "b4_engagement_report"}
    engagement = TABLE["b4_engagement_report"]
    assert engagement["targets"] == {} and "obliges" not in engagement  # it decides nothing (decision 26)
    assert engagement["complete"]["phase"] == "engagement" and set(engagement["complete"]["arms"]) <= set(F.B4_ARMS)
    conf, narrow, pilot = (TABLE[k] for k in ("b4_verdict", "b4_narrow_verdict", "b4_pilot_verdict"))
    assert conf["complete"]["phase"] == narrow["complete"]["phase"] == "confirmatory"
    assert sorted(conf["complete"]["arms"]) == sorted(F.B4_ARMS) == sorted(narrow["complete"]["arms"])
    assert conf["complete"]["trials"] == list(range(1, 35)) and pilot["complete"]["trials"] == list(range(1, 7))
    assert pilot["complete"] == {**pilot["complete"], "phase": "pilot", "arms": ["A", "C_prior", "C"]}
    assert pilot["targets"] == {}  # the pilot verdict moves no row
    assert narrow["scopes"] == ["narrow"] and conf["scopes"] == [None]
    # §1: no value is in two kinds, so the value picks the kind.
    seen = [v for k in R.B4_KINDS for v in TABLE[k]["values"]]
    assert len(seen) == len(set(seen))


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda e: e.pop("values"), "needs `values`"),
        (lambda e: e.update(values=[]), "non-empty list"),
        (lambda e: e.update(values=["FLOORS_BEATEN", "FLOORS_BEATEN"]), "unique"),
        (lambda e: e.update(values=["NOT_ISOLATED"]), "outside `values`"),
        (lambda e: e["complete"].update(phase="exploratory"), "phase one of"),
        (lambda e: e["complete"].update(arms=["A", "A"]), "distinct B4 arms"),
        (lambda e: e["complete"].update(arms=["Z"]), "distinct B4 arms"),
        (lambda e: e["complete"].update(trials=[0, 1]), "positive integers"),
        (lambda e: e["complete"].update(extra=1), "exactly {rule, phase"),
        (lambda e: e["obliges"]["status"].update(NOT_ISOLATED="EARNED"), "cross-kind"),
        (lambda e: e["obliges"].update(kinds=["b4_verdict", "nope"]), "not in the table"),
        (lambda e: e["obliges"].update(clears=["FLOORS_BEATEN", "MODEL_CHOSEN"]), "do not list"),
    ],
)
def test_a_malformed_b4_entry_is_refused(edit: Any, needle: str) -> None:
    table = copy.deepcopy(TABLE)
    edit(table["b4_verdict"])
    problems = G.pass_table_problems(table, "HEAD")
    assert any(needle in p for p in problems), problems


def test_the_cross_kind_obligation_only_tightens() -> None:
    base = TABLE
    for edit, needle in [
        (lambda o: o.update(kinds=["b4_verdict"]), "may not drop ['b4_narrow_verdict']"),
        (lambda o: o["status"].update(NOT_ISOLATED="narrow"), "may not loosen from 'DROPPED'"),
    ]:
        head = copy.deepcopy(TABLE)
        edit(head["b4_verdict"]["obliges"])
        assert any(needle in p for p in G.obliges_change_problems(base, head))
    tighter = copy.deepcopy(TABLE)
    tighter["b4_verdict"]["obliges"]["status"]["ISOLATED_FLOOR_MATCHED"] = "DROPPED"
    assert G.obliges_change_problems(base, tighter) == []


# ─── acks and the window ─────────────────────────────────────────────────────────────────────────────────────


def _iso(t: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(t, tz=dt.timezone.utc).isoformat()


SPAN = (T0, T0 + 86400)


def _z(t: float) -> str:
    """A ledger record's ``utc`` (``_b4_attempts.utc_iso``'s form)."""
    return _iso(t).replace("+00:00", "Z")


@pytest.mark.parametrize(
    ("ack", "refuses"),
    [
        ({"id": 1, "fire_id": FIRE_ID, "at": _iso(T0 + 10), "consequence": "owner_exception"}, True),
        ({"id": 1, "fire_id": "all", "at": _iso(T0 + 10), "consequence": "fire_invalidated"}, True),
        # #1982 fold delta round: the named fire is not checkable, so any ack dated in the window refuses it.
        ({"id": 1, "fire_id": "b4_other", "at": _iso(T0 + 10)}, True),
        ({"id": 1, "fire_id": "b4_other", "at": _iso(T0 - 10)}, False),
        ({"id": 1, "fire_id": FIRE_ID, "at": _iso(T0 - 10)}, False),  # before the window: another fire's
        ({"id": 1, "fire_id": "all", "at": _iso(T0 + 2 * 86400)}, False),  # a stale `all` refuses no later fire
        ({"id": 1, "fire_id": FIRE_ID, "at": "2027-01-01T00:00:00"}, True),  # undatable (naive): fail closed
        ({"id": 1, "fire_id": FIRE_ID}, True),
    ],
)
def test_a_ledger_activity_ack_refuses_the_fire_it_dates_into(ack: dict, refuses: bool) -> None:
    assert bool(E.refusing_acks(FIRE_ID, SPAN, [ack], [])) is refuses


def test_both_times_of_a_corrected_ack_refuse() -> None:
    original = {"id": 7, "fire_id": FIRE_ID, "at": _iso(T0 - 50), "consequence": "fire_invalidated"}
    correction = {**original, "at": _iso(T0 + 50), "supersedes": 7}
    assert E.refusing_acks(FIRE_ID, SPAN, [original, correction], [])
    assert E.refusing_acks(FIRE_ID, (T0 - 100, T0 - 1), [original, correction], [])


def test_only_a_ledger_bypass_ack_refuses() -> None:
    on_main = {"id": 1, "ref": "refs/heads/main", "at": _iso(T0 + 10)}
    on_ledger = {"id": 2, "ref": E.LEDGER_REF, "at": _iso(T0 + 10)}
    assert E.refusing_acks(FIRE_ID, SPAN, [], [on_main]) == []
    assert E.refusing_acks(FIRE_ID, SPAN, [], [on_ledger])


@pytest.mark.parametrize(
    "w",
    [
        None,
        {"start": _iso(T0)},
        {"start": _iso(T0 + 10), "end": _iso(T0)},
        {"start": _iso(T0), "end": _iso(T0 + 29 * 86400)},
        {"start": "2027-01-01T00:00:00", "end": _iso(T0)},
        {"start": _iso(T0), "end": _iso(T0 + 1), "extra": 1},
    ],
)
def test_a_window_that_cannot_be_shown_clean_is_refused(w: Any) -> None:
    assert E.window({"ledger_window": w}) is None
    assert E.window({"ledger_window": {"start": _iso(T0), "end": _iso(T0 + 28 * 86400)}}) is not None


# ─── the b4_fire rule, its seams replaced ────────────────────────────────────────────────────────────────────


class FakeRepo:
    """A repo seam: files by (ref, path); main's first-parent line is ``main_line`` at BASE."""

    def __init__(self, files: dict[tuple[str, str], bytes], main_line: set[str]):
        self.root = Path(".")
        self._cache: dict[str, object] = {}
        self.files = files
        self.main_line = main_line

    def blob(self, ref: str, path: str) -> bytes | None:
        return self.files.get((ref, path))

    def tree(self, ref: str) -> dict[str, tuple[str, str]]:
        return {p: ("100644", "x") for (r, p) in self.files if r == ref}

    def first_parents(self, ref: str) -> frozenset[str]:
        return frozenset(self.main_line if ref == "BASE" else {ref})

    boundary_ok = True  # every commit is at or after the version boundary unless a test says otherwise

    def ancestry(self, commit: str, of: str) -> bool:
        return self.boundary_ok

    def commit_time(self, ref: str) -> int:
        return int(T0 + 100)


def _row(scenario: str, trial: int, attempt: int, arm: str, ts: float, status: str = "ok") -> dict[str, Any]:
    return {
        "record_kind": "harness_row",
        "status": status,
        "mock": False,
        "scenario": scenario,
        "trial_pair_id": trial,
        "arm": arm,
        "ts": ts,
        "sims": [{"executed_git_hash": COMMIT, "ts": ts}],
        "b4": {"attempt": attempt},
    }


def _put(files: dict, path: str, obj: Any, refs: tuple[str, ...] = ("BASE", "HEAD")) -> bytes:
    raw = json.dumps(obj).encode()
    for ref in refs:
        files[(ref, path)] = raw
    return raw


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    pins = {**copy.deepcopy(PINS), "ledger_root": E.LEDGER_ROOT}
    files: dict[tuple[str, str], bytes] = {}
    pins_raw = _put(files, PINS_PATH, pins)
    rows = [_row("fire_pit", 1, 1, "A", T0 + 10), _row("fire_pit", 1, 1, "B", T0 + 20)]
    rec = {
        "record_kind": "verdict",
        "kind": "b4_verdict",
        "verdict": "FLOORS_BEATEN",
        "data": DATA,
        "scope": {"all_rows": True},
        "mock": False,
        "fire_id": FIRE_ID,
        "pins": PINS_PATH,
        "pins_sha256": hashlib.sha256(pins_raw).hexdigest(),
        "ledger_tip": TIP,
        "ledger_window": {"start": _iso(T0), "end": _iso(T0 + 3600)},
    }
    pilot_pins = {**copy.deepcopy(pins), "phase": "pilot", "fire_id": "b4_pilot-1", "arms": ["A"]}
    pilot_rec = {
        "record_kind": "verdict",
        "kind": "b4_pilot_verdict",
        "verdict": "MODEL_CHOSEN",
        "fire_id": "b4_pilot-1",
        "pins": PILOT_PINS_PATH,
        "pins_sha256": hashlib.sha256(_put(files, PILOT_PINS_PATH, pilot_pins)).hexdigest(),
        "ledger_window": {"start": _iso(T0 - 7200), "end": _iso(T0 - 3600)},
        "ledger_tip": "b" * 40,
    }
    rec["pilot_verdict"] = {
        "path": PILOT_PATH,
        "sha256": hashlib.sha256(_put(files, PILOT_PATH, pilot_rec)).hexdigest(),
    }
    _put(files, VERDICT_PATH, rec, ("HEAD",))
    files[("BASE", E.CHECKER_PATH)] = "\n".join(E.CHECKER_MARKERS).encode()
    judged = {"status": R.ESTABLISHED}
    monkeypatch.setattr(E, "judge_entry", lambda p, ctx: R.Judgement(path=p, status=judged["status"]))
    table = copy.deepcopy(TABLE)
    spec = {"rule": "b4_fire", "phase": "confirmatory", "arms": ["A", "B"], "scenarios": ["fire_pit"], "trials": [1]}
    table["b4_verdict"]["complete"] = spec
    seen: dict[str, Any] = {}
    ledger = [{"utc": _z(T0 + 5)}]
    fires = {FIRE_ID: ledger, "b4_pilot-1": [{"utc": _z(T0 - 7000)}]}

    def ledger_fires_at(repo: Any, root: str, tip: str) -> dict[str, list[dict]]:
        seen.setdefault("tips", []).append(tip)
        seen.setdefault("ledger_tip", tip)  # the first read is the verdict's own stamped tip
        return fires

    monkeypatch.setattr(E, "ledger_fires_at", ledger_fires_at)
    monkeypatch.setattr(A, "fire_problems", lambda records, ledger, fire: [])
    states = {"state": A.TrialState(A.DECIDED, None, "pass")}
    monkeypatch.setattr(A, "trial_state", lambda pair, *a, **k: states["state"])
    monkeypatch.setattr(A, "consumed_attempts", lambda pair, records, ledger: ({1}, set()))

    def judge_rows(rows_: list[dict], j: R.Judgement, ctx: R.Ctx, **_: Any) -> None:
        seen.setdefault("judged", []).append((len(rows_), ctx.base))

    monkeypatch.setattr(E, "judge_row_file", judge_rows)
    # 7b's steps (the recompute, the engagement binding, the freeze amendment, the candidate order) have their own
    # rig in test_b4_prereq7b_gate.py; this 7a rig judges the fire's structure with them passing.
    monkeypatch.setattr(E, "_acked", lambda rec, j, ctx: False)
    monkeypatch.setattr(E, "_value_problems", lambda rec, pins, fire, j, ctx: seen.setdefault("fire_input", fire))
    monkeypatch.setattr(E, "_engagement_problems", lambda rec, pins, pilot, fetched, j, ctx: "b4_engagement-1")
    monkeypatch.setattr(E, "_freeze_problems", lambda rec, pins, j, ctx: None)
    monkeypatch.setattr(E, "_order_problems", lambda rec, pins, pilot, fetched, j, ctx: None)
    return {
        "rec": rec,
        "rows": rows,
        "files": files,
        "table": table,
        "spec": spec,
        "seen": seen,
        "judged": judged,
        "pilot_rec": pilot_rec,
        "pilot_pins": pilot_pins,
        "ledger": ledger,
        "fires": fires,
        "states": states,
        "main_line": {COMMIT},
    }


def _repin_pilot(rig: dict[str, Any]) -> None:
    """Re-write the pilot's pins and verdict after an edit, keeping every sha binding true."""
    raw = _put(rig["files"], PILOT_PINS_PATH, rig["pilot_pins"])
    rig["pilot_rec"]["pins_sha256"] = hashlib.sha256(raw).hexdigest()
    raw = _put(rig["files"], PILOT_PATH, rig["pilot_rec"])
    rig["rec"]["pilot_verdict"]["sha256"] = hashlib.sha256(raw).hexdigest()


def _judge(rig: dict[str, Any]) -> R.Judgement:
    repo = FakeRepo(rig["files"], rig["main_line"])
    ctx = R.Ctx(repo=repo, base="BASE", ref="HEAD", legacy={}, prereg={}, table=rig["table"], retired={})  # type: ignore[arg-type]
    j = R.Judgement(path=VERDICT_PATH, status=R.ESTABLISHED)
    E.b4_fire(rig["rec"], rig["rows"], rig["rows"], set(), rig["spec"], j, ctx)
    return j


def test_a_whole_fire_is_established_and_judged_against_its_pinned_commit(rig: dict[str, Any]) -> None:
    j = _judge(rig)
    assert j.status == R.ESTABLISHED, j.reasons
    assert j.time == T0 + 10
    assert rig["seen"]["ledger_tip"] == TIP  # N-5: the stamped tip
    assert rig["seen"]["judged"] == [(2, COMMIT)]  # the counted rows, against pins.commit (N-5)


def _fails(rig: dict[str, Any], needle: str) -> None:
    j = _judge(rig)
    assert j.status == R.NOT_ESTABLISHED and any(needle in r for r in j.reasons), j.reasons


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda r: r["rec"].pop("ledger_tip"), "does not stamp"),
        (lambda r: r["rec"].update(fire_id="fire-1"), "not a b4_ fire id"),
        (lambda r: r["rec"].update(data=f"{R.DATA_ROOT}/other.jsonl"), "is not"),
        (lambda r: r["rec"].update(scope={"run_ids": ["x"]}), "whole fire"),
        (lambda r: r["table"]["b4_verdict"].pop("values"), "gives b4_verdict no `values`"),
        (lambda r: r["rec"].update(ledger_tip="abc"), "is not a full sha"),
        (lambda r: r["rec"].update(pins_sha256="0" * 64), "is not on main"),
        (lambda r: r["spec"].update(phase="pilot"), "phase"),
        (lambda r: r["spec"].update(arms=["A"]), "arms"),
        (lambda r: r["rows"].append({**r["rows"][0], "record_kind": "harness_header"}), "other kinds"),
        (lambda r: r["rec"].update(ledger_window={"start": _iso(T0 + 400), "end": _iso(T0 + 3600)}), "does not cover"),
        (lambda r: r["rec"].update(ledger_window={"start": _iso(T0), "end": _iso(T0 + 40 * 86400)}), "28 days"),
    ],
)
def test_the_rule_refuses_a_verdict_it_cannot_bind(rig: dict[str, Any], edit: Any, needle: str) -> None:
    edit(rig)
    _fails(rig, needle)


def test_an_unfinished_fire_refuses_the_verdict(rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(A, "trial_state", lambda pair, *a, **k: A.TrialState(A.RETRY, 2, "incomplete"))
    _fails(rig, "not finished")


def test_a_trial_outside_the_frozen_set_refuses(rig: dict[str, Any]) -> None:
    rig["rows"].append(_row("fire_pit", 2, 1, "A", T0 + 30))
    _fails(rig, "outside the frozen set")


def test_a_fire_that_is_not_whole_refuses(rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(A, "fire_problems", lambda records, ledger, fire: ["record 3: no harness_run_id"])
    _fails(rig, "not whole")


def test_an_unreadable_ledger_refuses(rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(*_: Any) -> list:
        raise A.LedgerUnavailable("the stamped ledger tip is not on the fetched ledger")

    monkeypatch.setattr(E, "ledger_fires_at", gone)
    _fails(rig, "cannot be read")


def test_only_a_passing_final_attempts_rows_are_counted(rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """S4: an excluded trial's rows are judged only for identity and markers, so one bad row no longer sinks the
    fire; attempt 1's rows of a trial whose attempt 2 passed are not counted either."""
    rig["rows"][:0] = [_row("fire_pit", 1, 1, "A", T0 + 1, status="failed")]
    for r in rig["rows"][1:]:
        r["b4"]["attempt"] = 2
    rig["rows"].insert(1, _row("fire_pit", 1, 1, "B", T0 + 2))
    monkeypatch.setattr(A, "consumed_attempts", lambda pair, records, ledger: ({1, 2}, set()))
    j = _judge(rig)
    assert j.status == R.ESTABLISHED, j.reasons
    assert j.time == T0 + 10 and rig["seen"]["judged"] == [(2, COMMIT)]


def test_a_second_verdict_on_the_same_fire_refuses_both(rig: dict[str, Any]) -> None:
    other = {**rig["rec"], "kind": "b4_pilot_verdict", "verdict": "INCOMPLETE (pilot)"}
    rig["files"][("HEAD", f"{R.DATA_ROOT}/{FIRE_ID}_again.json")] = json.dumps(other).encode()
    _fails(rig, "one per fire")


def test_an_ack_in_the_window_leaves_only_incomplete(rig: dict[str, Any]) -> None:
    ack = {"id": 3, "fire_id": "all", "at": _iso(T0 + 100), "consequence": "owner_exception"}
    rig["files"][("BASE", E.ACKS_PATH)] = json.dumps({E.LEDGER_ACKS: [ack]}).encode()
    _fails(rig, "can only be INCOMPLETE")
    rig["rec"]["verdict"] = "INCOMPLETE"
    assert not any("INCOMPLETE" in r for r in _judge(rig).reasons)


def test_an_ack_added_at_head_after_the_verdict_demotes_it(rig: dict[str, Any]) -> None:
    """§2.3: the gate re-reads the acks at lint time, the union of the base's and HEAD's (N-3)."""
    ack = {"id": 4, "ref": E.LEDGER_REF, "at": _iso(T0 + 100)}
    rig["files"][("HEAD", E.ACKS_PATH)] = json.dumps({E.BYPASS_ACKS: [ack]}).encode()
    _fails(rig, "can only be INCOMPLETE")


def test_a_confirmatory_verdict_must_name_its_chosen_pilot(rig: dict[str, Any]) -> None:
    """Owner decision 2 and N-7: the confirmatory fire names its pilot's MODEL_CHOSEN verdict, judged established,
    and its pins equal the pilot's but for the free keys; the pilot's own pins are bound by sha, on main."""
    rig["judged"]["status"] = R.NOT_ESTABLISHED
    _fails(rig, "the pilot verdict")
    rig["judged"]["status"] = R.ESTABLISHED
    rig["pilot_pins"]["seed_base"] += 1
    rig["files"][("BASE", PILOT_PINS_PATH)] = json.dumps(rig["pilot_pins"]).encode()
    _fails(rig, "is not on main")
    rig["rec"].pop("pilot_verdict")
    _fails(rig, "names no pilot_verdict")


def test_a_confirmatory_fire_unequal_to_its_pilot_refuses(rig: dict[str, Any]) -> None:
    rig["pilot_pins"]["seed_base"] += 1
    _repin_pilot(rig)
    _fails(rig, "not the chosen pilot's")


def test_a_pilot_verdict_that_chose_no_model_cannot_anchor_a_confirmatory_fire(rig: dict[str, Any]) -> None:
    rig["pilot_rec"]["verdict"] = "NO_HEADROOM (pilot)"
    _repin_pilot(rig)
    _fails(rig, "reading MODEL_CHOSEN")


def test_a_pilot_fired_after_the_confirmatory_fire_cannot_anchor_it(rig: dict[str, Any]) -> None:
    """Executor review 5: a model chosen after the confirmatory data was seen."""
    rig["pilot_rec"]["ledger_window"] = {"start": _iso(T0 + 7200), "end": _iso(T0 + 9000)}
    _repin_pilot(rig)
    _fails(rig, "does not end before")


def test_pins_or_a_pilot_only_on_the_prs_head_support_nothing(rig: dict[str, Any]) -> None:
    """Architecture review S2: what the verdict is judged by is on main before the verdict's PR."""
    del rig["files"][("BASE", PINS_PATH)]
    _fails(rig, "is not on main")


def test_a_fire_on_a_commit_off_main_refuses(rig: dict[str, Any]) -> None:
    """Both reviews' DO-NOT-MERGE: the pinned commit must be on main's first-parent line, not only its own."""
    rig["main_line"] = {"f" * 40}
    _fails(rig, "not a first-parent commit of main")


def test_pins_naming_another_ledger_root_refuse(rig: dict[str, Any]) -> None:
    pins = json.loads(rig["files"][("BASE", PINS_PATH)])
    pins["ledger_root"] = "d" * 40
    rig["rec"]["pins_sha256"] = hashlib.sha256(_put(rig["files"], PINS_PATH, pins)).hexdigest()
    _fails(rig, "is not OB17's")


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda r: r["ledger"][0].update(utc=_iso(T0 - 4000)), "starts after the fire's first block-open push"),
        (lambda r: r["ledger"][0].update(utc="yesterday"), "utc cannot be read"),
        (lambda r: r["rec"].update(ledger_window={"start": _iso(T0 + 400), "end": _iso(T0 + 3600)}), "does not cover"),
        (lambda r: r["rows"].append(_row("fire_pit", 1, 1, "C", float("nan"))), "not a finite number"),
    ],
)
def test_the_window_is_bound_to_the_ledger_and_the_rows(rig: dict[str, Any], edit: Any, needle: str) -> None:
    """Executor review 4 and architecture review S1: an ack dated after a plan push, before the first row, is in the
    window; the window ends no earlier than the stamped tip's commit."""
    edit(rig)
    _fails(rig, needle)


def test_the_window_must_reach_the_stamped_tip(rig: dict[str, Any]) -> None:
    rig["rows"] = [_row("fire_pit", 1, 1, "A", T0 + 10), _row("fire_pit", 1, 1, "B", T0 + 20)]
    rig["rec"]["ledger_window"] = {"start": _iso(T0), "end": _iso(T0 + 60)}  # the tip commit is at T0 + 100
    _fails(rig, "ends before the stamped ledger tip")


def test_an_exhausted_trial_is_excluded_and_its_rows_never_judged(rig: dict[str, Any]) -> None:
    """Executor review 7 (S2/S4): a trial whose final attempt failed is not data, and its rows are not judged."""
    rig["spec"]["trials"] = [1, 2]
    rig["rows"].append(_row("fire_pit", 2, 1, "A", T0 + 30, status="failed"))
    outcome = {1: A.TrialState(A.DECIDED, None, "pass"), 2: A.TrialState(A.EXHAUSTED, None, "fail")}
    import _evidence_b4

    real = A.trial_state

    try:
        A.trial_state = lambda pair, *a, **k: outcome[pair[1]]  # type: ignore[assignment]
        j = _judge(rig)
    finally:
        A.trial_state = real  # type: ignore[assignment]
    assert _evidence_b4 is E and j.status == R.ESTABLISHED, j.reasons
    assert rig["seen"]["judged"] == [(2, COMMIT)]


def test_an_incomplete_pilot_survives_an_ack_in_its_window(rig: dict[str, Any]) -> None:
    """Executor review 2: each kind's incomplete value is the one an ack leaves standing."""
    ack = {"id": 3, "fire_id": "all", "at": _iso(T0 + 100), "consequence": "fire_invalidated"}
    rig["files"][("BASE", E.ACKS_PATH)] = json.dumps({E.LEDGER_ACKS: [ack]}).encode()
    rig["rec"].update(kind="b4_pilot_verdict", verdict="INCOMPLETE (pilot)")
    assert not any("can only be INCOMPLETE" in r for r in _judge(rig).reasons)


@pytest.mark.parametrize(
    "ack",
    [
        {"id": 5, "fire_id": "b4 fire 1", "at": _iso(T0 + 10)},
        {"id": 5, "at": _iso(T0 + 10)},
        "not-an-object",
    ],
)
def test_an_ack_the_reader_cannot_place_refuses(rig: dict[str, Any], ack: Any) -> None:
    """Architecture review S5: a malformed fire id may have meant this fire."""
    rig["files"][("BASE", E.ACKS_PATH)] = json.dumps({E.LEDGER_ACKS: [ack]}).encode()
    _fails(rig, "can only be INCOMPLETE")
    rig["files"][("BASE", E.ACKS_PATH)] = json.dumps({E.BYPASS_ACKS: [{"id": 6, "at": _iso(T0 + 10)}]}).encode()
    _fails(rig, "no recognised ref")


def test_no_verdict_counts_before_main_holds_1982s_ack_rules(rig: dict[str, Any]) -> None:
    del rig["files"][("BASE", E.CHECKER_PATH)]
    _fails(rig, "does not hold #1982's ack rules")


def test_judge_verdict_routes_b4_kinds_to_the_rule_and_checks_values(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(R, "judge_complete", lambda rec, rows, scoped, counted, j, ctx: calls.append(rec["kind"]))
    monkeypatch.setattr(R, "judge_provenance", lambda *a, **k: None)
    marker = {"record_kind": A.OPEN, "mock": False, "b4": {}}
    data = (json.dumps(_row("fire_pit", 1, 1, "A", T0)) + "\n" + json.dumps(marker) + "\n").encode()
    rec = {"kind": "b4_verdict", "verdict": "NOPE", "data": DATA, "scope": {"all_rows": True}, "mock": False}
    rec["data_sha256"] = hashlib.sha256(data).hexdigest()
    repo = FakeRepo({("HEAD", DATA): data}, {COMMIT})
    ctx = R.Ctx(repo=repo, base="BASE", ref="HEAD", legacy={}, prereg={DATA: "PASS"}, table=TABLE, retired={})  # type: ignore[arg-type]
    j = R.Judgement(path=VERDICT_PATH, status=R.ESTABLISHED)
    R.judge_verdict(rec, j, ctx)
    assert calls == ["b4_verdict"]  # the marker lines never reach the generic rows-file judge
    assert any("is not a value its kind lists" in r for r in j.reasons)


# ─── the T1-2 obligation over both B4 kinds (strictest unvoided, §12) ───────────────────────────────────────


class _Row:
    def __init__(self, token: str, qualifier: str | None = None, date: str | None = None):
        self.token, self.qualifier, self.date, self.qualifier_unparsed = token, qualifier, date, False
        self.evidence: list[Any] = []


def _ordering(monkeypatch: pytest.MonkeyPatch, verdicts: list[tuple], row: _Row, base_row: Any = None) -> list[str]:
    """verdicts: (kind, value, data time[, voided by the owner on the merge-base])."""
    head = {
        f"v{i}.json": {"kind": v[0], "verdict": v[1], "data_sha256": f"{i:064d}", "fire_id": f"b4_f{i}"}
        for i, v in enumerate(verdicts)
    }
    times = {f"{i:064d}": v[2] for i, v in enumerate(verdicts)}
    voided = {f"b4_f{i}": {} for i, v in enumerate(verdicts) if len(v) > 3 and v[3]}
    monkeypatch.setattr(
        B, "verdicts_at", lambda repo, ref, kinds: {p: r for p, r in head.items() if r["kind"] in kinds}
    )
    monkeypatch.setattr(B, "data_time", lambda rec, repo, ref, retired: (times[rec["data_sha256"]], None))
    monkeypatch.setattr(E, "voids", lambda repo, ref: voided if ref == "BASE" else {})
    monkeypatch.setattr(B, "base_row", lambda repo, base, row_id: base_row)
    ob = B.obligations(TABLE)["b4_verdict"]
    ctx = type("C", (), {"retired": {}, "base": "BASE"})()
    return B._one_obligation("b4_verdict", ob, None, "BASE", ctx, {"T1-2": row})  # type: ignore[arg-type]


DAY = 86400.0
NARROW = ("b4_narrow_verdict", "ISOLATED_FLOOR_MATCHED")
DROP = ("b4_verdict", "NOT_ISOLATED")
BEATEN = ("b4_verdict", "FLOORS_BEATEN")


@pytest.mark.parametrize(
    ("verdicts", "row", "ok"),
    [
        ([(*NARROW, T0)], _Row("EARNED", None, "2027-01-20"), False),
        ([(*NARROW, T0)], _Row("PARTIAL", "narrow: floor matched", "2027-01-20"), True),
        ([(*NARROW, T0)], _Row("STALE"), True),
        ([(*DROP, T0)], _Row("STALE"), False),  # exactly DROPPED, not "below PARTIAL"
        ([(*DROP, T0)], _Row("DROPPED"), True),
        ([(*BEATEN, T0)], _Row("EARNED"), True),  # a clearing value obliges nothing
        # §12: the strictest obligation of every verdict whose fire is not voided decides, in either order, so a
        # committed later verdict can only tighten (the gate refuses it; the row waits: fail closed).
        ([(*DROP, T0), (*NARROW, T0 + DAY)], _Row("STALE"), False),
        ([(*NARROW, T0), (*DROP, T0 + DAY)], _Row("STALE"), False),
        ([(*NARROW, T0), (*DROP, T0 + DAY)], _Row("DROPPED"), True),
        ([(*BEATEN, T0), (*DROP, T0 + DAY)], _Row("EARNED"), False),
        ([(*DROP, T0), (*BEATEN, T0 + DAY)], _Row("EARNED"), False),
        # Two narrow verdicts: the latest data time sets the due date.
        ([(*NARROW, T0), (*NARROW, T0 + DAY)], _Row("PARTIAL", "narrow: floor matched", "2027-01-15"), False),
        ([(*NARROW, T0), (*NARROW, T0 + DAY)], _Row("PARTIAL", "narrow: floor matched", "2027-01-16"), True),
        # A fire the owner voided obliges nothing (§12).
        ([(*DROP, T0, True), (*BEATEN, T0 + DAY)], _Row("EARNED"), True),
        ([(*NARROW, T0, True)], _Row("EARNED"), True),
        # N-2: INCOMPLETE and NO_HEADROOM oblige nothing; the pilot kind is not in the obligation.
        ([(*DROP, T0), ("b4_verdict", "INCOMPLETE", T0 + DAY)], _Row("STALE"), False),
        ([("b4_verdict", "NO_HEADROOM", T0)], _Row("EARNED"), True),
        ([(*DROP, T0), ("b4_pilot_verdict", "MODEL_CHOSEN", T0 + DAY)], _Row("STALE"), False),
    ],
)
def test_the_strictest_unvoided_b4_verdict_obliges(
    monkeypatch: pytest.MonkeyPatch, verdicts: list, row: _Row, ok: bool
) -> None:
    problems = _ordering(monkeypatch, verdicts, row)
    assert (problems == []) is ok, problems


def test_b4_verdicts_are_append_only_by_fire_and_value(monkeypatch: pytest.MonkeyPatch) -> None:
    at = {
        "BASE": {"a.json": {"kind": "b4_pilot_verdict", "verdict": "INCOMPLETE (pilot)", "fire_id": "b4_p"}},
        "HEAD": {},
    }
    monkeypatch.setattr(B, "verdicts_at", lambda repo, ref, kinds: at[ref])
    assert any("append-only by (fire_id, value)" in p for p in B.b4_append_only_problems(None, "BASE"))  # type: ignore[arg-type]
    at["HEAD"] = {"moved.json": dict(at["BASE"]["a.json"])}
    assert B.b4_append_only_problems(None, "BASE") == []  # type: ignore[arg-type]


# ─── a B4 row's ts (§6) ──────────────────────────────────────────────────────────────────────────────────────


def test_a_b4_row_is_dated_by_its_childs_start_and_june_rows_are_untouched() -> None:
    rec = {"sims": [{"ts": 123.5}], "wall_clock_iso": "later"}
    H._set_b4_row_ts(rec)
    assert rec["ts"] == 123.5
    for no_start in ({"sims": [{}]}, {"sims": []}, {"sims": [{"ts": True}]}):
        H._set_b4_row_ts(no_start)
        assert "ts" not in no_start
    import inspect

    assert '"ts"' not in inspect.getsource(H.build_record)  # June's rows keep their 1.0 shape, byte for byte


def test_the_attempt_runner_dates_each_row_by_its_childs_start(tmp_path: Path) -> None:
    """The caller of ``_set_b4_row_ts`` (a fix ships with a caller): an ok row the runner emits carries its child's
    start as ``ts``."""

    class Block:
        def seed(self, key: Any) -> int:
            return 42

        def arm_order(self, key: Any) -> list[str]:
            return ["A"]

    emitted: list[dict[str, Any]] = []

    def run_or_record(*_: Any, **kwargs: Any) -> Any:
        return H.SimResult(session_id="s1", data_home=kwargs["data_home"], report={}, actions=[], evidence={"ts": 55.0})

    H._run_b4_attempt(
        Block(),  # type: ignore[arg-type]
        ("fire_pit", 1, 1),
        goals={"A": "g"},
        workdir=tmp_path,
        run_or_record=run_or_record,
        emit=emitted.append,
        model="m",
        max_turns=1,
        versions={},
        timeout_s=1,
        b4=None,  # type: ignore[arg-type]
    )
    assert [r["ts"] for r in emitted] == [55.0]


def test_a_failed_b4_row_is_dated_by_its_launch() -> None:
    """The failed-row site lives in run_benchmark's closure; its launch time is taken before the child runs and set
    only in the B4 mode (June's failed rows keep their shape)."""
    source = (_SCRIPTS / "benchmark_cross_session.py").read_text()
    body = source.split("def _run_or_record(")[1].split("\n    if b4_block is not None and b4_ledger")[0]
    assert body.index("launched = time.time()") < body.index("return run_one_sim(**kwargs)")
    assert 'if b4_block is not None:\n                rec["ts"] = launched' in body


def test_the_append_only_rule_runs_in_the_obligation_lint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(B, "b4_append_only_problems", lambda repo, base: ["sentinel"])
    monkeypatch.setattr(B, "obligations", lambda table: {})

    monkeypatch.setattr(B, "b4_voids_problems", lambda repo, base: ["voids sentinel"])
    monkeypatch.setattr(B, "b4_skips_problems", lambda repo, base: ["skips sentinel"])

    class Repo:
        def blob(self, ref: str, path: str) -> bytes:
            return b""

    ctx = type("C", (), {"table": {}})()
    assert B.obligation_problems(Repo(), "BASE", ctx=ctx) == ["sentinel", "voids sentinel", "skips sentinel"]  # type: ignore[arg-type]


def test_a_block_without_kinds_cannot_be_retargeted_at_other_kinds() -> None:
    """Executor review 3: a B1-shaped block is its own kind's ordering, so a later `kinds` must keep that kind."""
    head = copy.deepcopy(TABLE)
    head["b1b_verdict"] = {**copy.deepcopy(TABLE["b1_verdict"]), "obliges": None}
    head["b1b_verdict"].pop("obliges")
    ob = head["b1_verdict"]["obliges"]
    ob.update(kinds=["b1b_verdict"], status={v: "narrow" for v in ob["values"]})
    assert any("may not drop ['b1_verdict']" in p for p in G.obliges_change_problems(TABLE, head))
    assert "must include its own kind" in (G.obliges_problem(head["b1_verdict"], head, kind="b1_verdict") or "")


def test_a_b4_spec_names_only_b4_scenarios() -> None:
    table = copy.deepcopy(TABLE)
    table["b4_verdict"]["complete"]["scenarios"] = ["fire_pit", "sharp_rock"]
    assert any("B4 scenarios" in p for p in G.pass_table_problems(table, "HEAD"))


# ─── the owner's voids (approach note §12, §12.1) ─────────────────────────────────────────────────────────────


def _void(rig: dict[str, Any], *entries: dict, ref: str = "BASE") -> None:
    reg = {"_format_version": "1.0", "voids": list(entries)}
    rig["files"][(ref, E.VOIDS_PATH)] = json.dumps(reg).encode()


def _entry(fire: str) -> dict[str, str]:
    return {"fire_id": fire, "reason": "crashed before its first row", "decided": "2027-01-10"}


def test_every_other_fire_on_the_ledger_must_be_voided(rig: dict[str, Any]) -> None:
    rig["fires"]["b4_fire-0"] = [{"utc": _z(T0 - 3000)}]
    _fails(rig, "neither a fire this verdict names nor voided")
    _void(rig, _entry("b4_fire-0"))
    assert _judge(rig).status == R.ESTABLISHED, _judge(rig).reasons


def test_a_void_in_the_prs_own_head_supports_nothing(rig: dict[str, Any]) -> None:
    rig["fires"]["b4_fire-0"] = [{"utc": _z(T0 - 3000)}]
    _void(rig, _entry("b4_fire-0"), ref="HEAD")
    _fails(rig, "neither a fire this verdict names nor voided")


@pytest.mark.parametrize("fire", [FIRE_ID, "b4_pilot-1"])
def test_a_void_of_this_fire_or_its_pilot_refuses(rig: dict[str, Any], fire: str) -> None:
    _void(rig, _entry(fire))
    _fails(rig, "is voided on main")


def test_an_incomplete_confirmatory_verdict_needs_no_voids(rig: dict[str, Any]) -> None:
    rig["fires"]["b4_fire-0"] = [{"utc": _z(T0 - 3000)}]
    rig["rec"]["verdict"] = "INCOMPLETE"
    assert _judge(rig).status == R.ESTABLISHED, _judge(rig).reasons


def test_the_fetched_ledger_is_read_for_other_fires(rig: dict[str, Any]) -> None:
    _judge(rig)
    assert None in rig["seen"]["tips"] and "b" * 40 in rig["seen"]["tips"]  # fetched tip, and the pilot's stamped one


@pytest.mark.parametrize(
    "registry",
    [
        b"not json",
        json.dumps({"voids": []}).encode(),
        json.dumps({"_format_version": "1.0", "voids": [{"fire_id": "b4_x", "reason": "r"}]}).encode(),
        json.dumps({"_format_version": "1.0", "voids": [{**_entry("b4_x"), "override": True}]}).encode(),
        json.dumps({"_format_version": "1.0", "voids": [{**_entry("b4_x"), "reason": " "}]}).encode(),
        json.dumps({"_format_version": "1.0", "voids": [{**_entry("b4_x"), "decided": "2027-1-10"}]}).encode(),
        json.dumps({"_format_version": "1.0", "voids": [_entry("fire-x")]}).encode(),
        json.dumps({"_format_version": "1.0", "voids": [_entry("b4_x"), _entry("b4_x")]}).encode(),
    ],
)
def test_a_malformed_registry_refuses_every_verdict(rig: dict[str, Any], registry: bytes) -> None:
    rig["files"][("BASE", E.VOIDS_PATH)] = registry
    _fails(rig, E.VOIDS_PATH)


def test_blocks_pushed_after_a_stamped_tip_refuse(rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """§12.1 S3: the fetched ledger must hold no record of this fire (or its pilot) that its verdict did not read."""
    stamped = copy.deepcopy(rig["fires"])
    later = copy.deepcopy(rig["fires"])
    later[FIRE_ID].append({"utc": _z(T0 + 50)})
    monkeypatch.setattr(E, "ledger_fires_at", lambda repo, root, tip: later if tip is None else stamped)
    _fails(rig, "pushed blocks after its stamped ledger tip")
    later = copy.deepcopy(stamped)
    later["b4_pilot-1"].append({"utc": _z(T0 - 6000)})
    _fails(rig, "pilot fire b4_pilot-1 pushed blocks")


def test_the_pilot_must_precede_this_fire_on_the_ledger(rig: dict[str, Any]) -> None:
    rig["fires"]["b4_pilot-1"] = [{"utc": _z(T0 + 10)}]  # its stamped window still claims it ended before
    _fails(rig, "does not precede this fire's first")


def test_the_registry_is_append_only_and_lands_alone() -> None:
    class Repo:
        def __init__(self, base: dict, head: dict, changed: set[str]):
            self.files = {"BASE": base, "HEAD": head}
            self._changed = changed

        def blob(self, ref: str, path: str) -> bytes | None:
            reg = self.files[ref]
            return None if reg is None else json.dumps(reg).encode()

        def changed(self, base: str) -> set[str]:
            return self._changed

    one = {"_format_version": "1.0", "voids": [_entry("b4_a")]}
    two = {"_format_version": "1.0", "voids": [_entry("b4_a"), _entry("b4_b")]}
    alone = {E.VOIDS_PATH}
    assert B.b4_voids_problems(Repo(one, two, alone), "BASE") == []  # type: ignore[arg-type]
    assert B.b4_voids_problems(Repo(one, one, {"x.py"}), "BASE") == []  # type: ignore[arg-type]
    gone = B.b4_voids_problems(Repo(two, one, alone), "BASE")  # type: ignore[arg-type]
    assert any("is gone or changed" in p for p in gone)
    edited = {"_format_version": "1.0", "voids": [{**_entry("b4_a"), "reason": "other"}]}
    assert any("is gone or changed" in p for p in B.b4_voids_problems(Repo(one, edited, alone), "BASE"))  # type: ignore[arg-type]
    mixed = B.b4_voids_problems(Repo(one, two, {*alone, "scripts/x.py"}), "BASE")  # type: ignore[arg-type]
    assert any("a void lands in a PR of its own" in p for p in mixed)
    bad = B.b4_voids_problems(Repo(one, {"voids": []}, alone), "BASE")  # type: ignore[arg-type]
    assert any(E.VOIDS_PATH in p for p in bad)


# ─── round-2 deletion-probe survivors (executor): each check below had no test that failed without it ────────


def test_a_pinned_commit_before_the_version_boundary_refuses(
    rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeRepo, "boundary_ok", False)
    _fails(rig, "at or after the version boundary")


def test_a_pilot_verdict_only_on_the_prs_head_supports_nothing(rig: dict[str, Any]) -> None:
    del rig["files"][("BASE", PILOT_PATH)]
    _fails(rig, "pilot verdict")


def test_one_undatable_ledger_record_beside_a_good_one_refuses(rig: dict[str, Any]) -> None:
    rig["ledger"].append({"utc": "not a time"})
    _fails(rig, "utc cannot be read")


def test_a_non_finite_row_ts_has_no_data_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(B, "verdict_data_path_problem", lambda rec, retired: None)
    monkeypatch.setattr(B, "verdict_data_bytes", lambda rec, repo, ref: (b"", None))
    monkeypatch.setattr(B, "decompressed", lambda name, data: data)
    monkeypatch.setattr(B, "json_lines", lambda data: [{"record_kind": "harness_row", "ts": float("nan")}])
    when, problem = B.data_time({"data": "x.jsonl"}, None, "HEAD", {})  # type: ignore[arg-type]
    assert when is None and "not finite" in str(problem)


def test_an_unhashable_b4_stamp_is_reported_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    at = {"BASE": {"a.json": {"kind": "b4_verdict", "verdict": ["NOT_ISOLATED"], "fire_id": {"x": 1}}}, "HEAD": {}}
    monkeypatch.setattr(B, "verdicts_at", lambda repo, ref, kinds: at[ref])
    assert B.b4_append_only_problems(None, "BASE")  # type: ignore[arg-type]


def test_a_pilot_verdict_without_a_full_ledger_tip_refuses(rig: dict[str, Any]) -> None:
    rig["pilot_rec"]["ledger_tip"] = "abc"
    _repin_pilot(rig)
    _fails(rig, "pilot verdict's ledger_tip")


def test_on_a_push_each_merged_pr_lands_its_void_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 4 (architecture SF1, wire SF1): on a push the range from the last green push can hold several PRs; a void
    PR followed by an unrelated one is fine, a void PR that also changed another file is not."""
    one = {"_format_version": "1.0", "voids": [_entry("b4_a")]}
    two = {"_format_version": "1.0", "voids": [_entry("b4_a"), _entry("b4_b")]}
    diffs = {"v" * 40: f"{E.VOIDS_PATH}\0", "u" * 40: "scripts/x.py\0"}

    class Repo:
        root = Path(".")

        def blob(self, ref: str, path: str) -> bytes:
            return json.dumps(one if ref == "BASE" else two).encode()

        def changed(self, base: str) -> set[str]:
            return {E.VOIDS_PATH, "scripts/x.py"}  # the whole range: judged whole, this would fail

        def git(self, *args: str) -> str:
            if args[0] == "log":
                assert "--full-history" in args  # round 7: a merge's side branch that touched the registry counts
            if args[0] == "log" and untouched:
                return ""
            if args[0] == "log":
                return "a-commit-touching-the-registry\n"
            assert args[-2] == f"{args[-1]}^1" or args[-2].endswith("^1")  # each unit diffs against its own parent
            calls.append((args[-2], args[-1]))
            order = ["v" * 40, "u" * 40]  # the range first^1..last holds every commit in between
            return "".join(diffs[c] for c in order[order.index(args[-2][:-2]) : order.index(args[-1]) + 1])

    calls: list[tuple[str, str]] = []
    untouched = False
    units = [_push_unit("v" * 40, {"number": 1}), _push_unit("u" * 40, {"number": 2})]
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setattr(B._lint_git, "push_units", lambda root, base: units)
    assert B.b4_voids_problems(Repo(), "BASE") == []  # type: ignore[arg-type]
    assert calls == [("v" * 40 + "^1", "v" * 40), ("u" * 40 + "^1", "u" * 40)]
    # Round 5 SF1: a rebase-merged PR (two first-parent commits, one PR) is one unit, diffed first^1..last.
    units[1] = _push_unit("u" * 40, {"number": 1})
    calls.clear()
    problems = B.b4_voids_problems(Repo(), "BASE")  # type: ignore[arg-type]
    assert calls == [("v" * 40 + "^1", "u" * 40)] and any("PR #1" in p for p in problems), (calls, problems)
    units[1] = _push_unit("u" * 40, {"number": 2})
    diffs["v" * 40] = f"{E.VOIDS_PATH}\0scripts/y.py\0"
    problems = B.b4_voids_problems(Repo(), "BASE")  # type: ignore[arg-type]
    assert any("PR #1, which also changes ['scripts/y.py']" in p for p in problems), problems
    # Round 6 N2: a push range whose commits never touch the registry is skipped (no per-PR lookups at all).
    untouched = True
    calls.clear()
    monkeypatch.setattr(B._lint_git, "push_units", lambda root, base: pytest.fail("looked up PRs"))
    assert B.b4_voids_problems(Repo(), "BASE") == [] and calls == []  # type: ignore[arg-type]
    untouched = False
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    assert any("this PR" in p for p in B.b4_voids_problems(Repo(), "BASE"))  # type: ignore[arg-type]


def _push_unit(sha: str, pr: dict | None) -> Any:
    import _lint_git

    return _lint_git.PushUnit(sha, pr, (sha,), 0)


# ─── round 4 (executor): checks with no failing test before ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "registry",
    [
        {"_format_version": "2.0", "voids": []},
        {"_format_version": "1.0", "voids": [{**_entry("b4_x"), "fire_id": 7}]},
        {"_format_version": "1.0", "voids": [{**_entry("b4_x"), "reason": 7}]},
        {"_format_version": "1.0", "voids": [{**_entry("b4_x"), "decided": "20270110"}]},
    ],
)
def test_more_malformed_registries_refuse_without_escaping(rig: dict[str, Any], registry: dict) -> None:
    rig["files"][("BASE", E.VOIDS_PATH)] = json.dumps(registry).encode()
    _fails(rig, E.VOIDS_PATH)


@pytest.mark.parametrize("verdict", ["INCOMPLETE", "NO_HEADROOM"])
def test_a_malformed_registry_refuses_a_non_judged_verdict_too(rig: dict[str, Any], verdict: str) -> None:
    rig["rec"]["verdict"] = verdict
    rig["files"][("BASE", E.VOIDS_PATH)] = b"not json"
    _fails(rig, E.VOIDS_PATH)


@pytest.mark.parametrize(("failing", "needle"), [(None, "fetched ledger"), ("b" * 40, "pilot's stamped ledger")])
def test_each_ledger_read_failing_alone_refuses(
    rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch, failing: Any, needle: str
) -> None:
    fires = rig["fires"]

    def reader(repo: Any, root: str, tip: Any) -> dict:
        if tip == failing:
            raise A.LedgerUnavailable("gone")
        return fires

    monkeypatch.setattr(E, "ledger_fires_at", reader)
    _fails(rig, needle)


def test_the_ledger_cache_keeps_the_stamped_and_fetched_reads_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    def read(root_dir: Any, *, root: str, at: Any) -> tuple[dict, str]:
        calls.append(at)
        return {"tip": at}, "t"

    monkeypatch.setattr(A, "read_ledger_fires", read)
    repo = FakeRepo({}, set())
    assert E.ledger_fires_at(repo, "r", TIP) == {"tip": TIP}  # type: ignore[arg-type]
    assert E.ledger_fires_at(repo, "r", None) == {"tip": None}  # type: ignore[arg-type]
    assert E.ledger_fires_at(repo, "r", TIP) == {"tip": TIP}  # type: ignore[arg-type]
    assert calls == [TIP, None]  # one read per tip, cached


@pytest.mark.parametrize(("token", "ok"), [("EARNED", False), ("PARTIAL", False), ("STALE", True)])
def test_a_row_citing_a_voided_fires_verdict_must_sit_below_partial(
    monkeypatch: pytest.MonkeyPatch, token: str, ok: bool
) -> None:
    """Owner, 2026-12-18 (§12.2, "Demote it"): a row never stands on evidence the owner set aside."""
    row = _Row(token, "narrow: floor matched" if token == "PARTIAL" else None, "2027-01-20")
    row.evidence = [type("Entry", (), {"path": "v0.json"})()]
    problems = _ordering(monkeypatch, [(*BEATEN, T0, True)], row)
    assert (problems == []) is ok, problems
    if not ok:
        assert any("whose fire the owner voided" in p for p in problems)


def test_a_row_citing_an_unvoided_verdict_is_not_demoted(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _Row("EARNED")
    row.evidence = [type("Entry", (), {"path": "v0.json"})()]
    assert _ordering(monkeypatch, [(*BEATEN, T0)], row) == []


def test_dropping_a_voided_citation_without_re_dating_keeps_the_demotion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 5 SF2: the merge-base row's citations count, so removing the voided verdict from Evidence while keeping
    the token and date does not keep EARNED; a re-dated row is exempt (the gate then demands new support)."""
    entry = type("Entry", (), {"path": "v0.json"})()
    on_main = _Row("EARNED", None, "2027-01-20")
    on_main.evidence = [entry]
    now = _Row("EARNED", None, "2027-01-20")  # citation dropped, same date
    problems = _ordering(monkeypatch, [(*BEATEN, T0, True)], now, base_row=on_main)
    assert any("whose fire the owner voided" in p for p in problems), problems
    redated = _Row("EARNED", None, "2027-02-01")
    assert _ordering(monkeypatch, [(*BEATEN, T0, True)], redated, base_row=on_main) == []
    # Round 6 SF1 / round 7: RE-VALIDATED-BY-TESTS is named, not checked, and LEGACY is never judged, so re-dating
    # into (or within) either does not shed the merge-base citation.
    for token in ("RE-VALIDATED-BY-TESTS", "LEGACY"):
        unchecked = _Row(token, None, "2027-02-01")
        problems = _ordering(monkeypatch, [(*BEATEN, T0, True)], unchecked, base_row=on_main)
        assert any("whose fire the owner voided" in p for p in problems), (token, problems)


def test_base_row_reads_the_row_on_the_merge_base() -> None:
    """Round 6 N3: the real reader, not the patched one: no ledger and a new row give None."""
    import _ledger as L

    class Repo:
        def __init__(self, text: str | None):
            self.text = text

        def blob(self, ref: str, path: str) -> bytes | None:
            assert (ref, path) == ("BASE", L.LEDGER_PATH)
            return None if self.text is None else self.text.encode()

    assert B.base_row(Repo(None), "BASE", "T1-2") is None  # type: ignore[arg-type]
    text = (REPO / L.LEDGER_PATH).read_text()
    row = B.base_row(Repo(text), "BASE", "T1-2")  # type: ignore[arg-type]
    assert row is not None and row.id == "T1-2"
    assert B.base_row(Repo(text), "BASE", "T9-99") is None  # type: ignore[arg-type]


def test_an_incomplete_confirmatory_with_a_voided_pilot_refuses(rig: dict[str, Any]) -> None:
    """A named fire must not be voided whatever the value (§14.3; 7b-1 review round 1, executor S6)."""
    _void(rig, _entry("b4_pilot-1"))
    rig["rec"]["verdict"] = "INCOMPLETE"
    _fails(rig, "named pilot fire b4_pilot-1 is voided")
