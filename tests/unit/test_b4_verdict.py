"""B4 prerequisite 7b: the analyzer's verdict path (``scripts/_b4_verdict.py``; approach note §14.6).

The git-, gh- and ledger-backed reads are replaced; the analysis and the gate's recompute run for real.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_analysis as X  # noqa: E402
import _b4_fence as F  # noqa: E402
import _b4_verdict as V  # noqa: E402
import _evidence_b4 as E  # noqa: E402
import _evidence_records as R  # noqa: E402
import _provenance  # noqa: E402

COMMIT = "c" * 40
TABLE = json.loads((REPO / "docs/experiments/evidence_pass_table.json").read_text())
FIRE = "b4_pilot-1"
WINDOW = {"start": "2027-01-01T00:00:00.000+00:00", "end": "2027-01-02T00:00:00.000+00:00"}
GOOD = {
    X.FIRE_PIT: {"A": 0, "C": 0},
    X.DECEPTIVE: {"A": 1, "C": 1},
}


def _fire(phase: str = X.PILOT) -> dict[str, Any]:
    rows = {
        X.FIRE_PIT: {"fire_approach_action_count": 0, "fire_pit_engagement_count": 1},
        X.DECEPTIVE: {"first_contact_warm_self": True, "fire_pit_engagement_count": 1},
    }
    trials = [
        {"scenario": sc, "trial": t, "final": "pass", "failed_attempts": 0, "rows": {"A": rows[sc], "C": rows[sc]}}
        for sc in X.SCENARIOS
        for t in range(1, 7)
    ]
    return {"phase": phase, "fire_id": FIRE, "seed_base": 3, "n": 6, "acked": False, "trials": trials, "sessions": []}


def _prep(tmp_path: Path, phase: str = X.PILOT) -> dict[str, Any]:
    data = tmp_path / R.DATA_ROOT / f"{FIRE}.jsonl"
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text('{"record_kind": "harness_row", "status": "ok", "mock": false}\n')
    return {
        "pins": F.Pins(data={"commit": COMMIT, "fire_id": FIRE, "phase": phase, "seed_base": 3}, sha256="9" * 64),
        "pins_rel": f"{R.DATA_ROOT}/b4_pins_pilot-1.json",
        "data_path": data,
        "data_bytes": data.read_bytes(),
        "records": [{"record_kind": "harness_row", "status": "ok", "mock": False}],
        "main": "m" * 40,
        "tip": "t" * 40,
        "read": {"window": WINDOW, "activity_head": "h" * 40, "read_at": WINDOW["end"], "non_push": [], "bypasses": []},
        "fire": _fire(phase),
        "trials": _fire(phase)["trials"],
        "table": TABLE,
    }


@pytest.fixture
def written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(V, "REPO_ROOT", tmp_path)
    prep = _prep(tmp_path)
    state: dict[str, Any] = {"prep": prep, "executed": COMMIT}
    monkeypatch.setattr(V, "prepare", lambda pins, sha, data: state["prep"])
    monkeypatch.setattr(
        _provenance,
        "in_process_code_provenance",
        lambda root, f, out_path=None: {"executed_git_hash": state["executed"]},
    )
    state["target"] = tmp_path / R.DATA_ROOT / f"{FIRE}.verdict.json"
    return state


def _run(pilot: str | None = None, engagement: str | None = None) -> int:
    return V.run(Path("p"), "9" * 64, Path("d"), pilot=pilot, engagement=engagement)


def test_the_verdict_is_written_once_with_its_stamps(written: dict[str, Any]) -> None:
    assert _run() == 0
    rec = json.loads(written["target"].read_text())
    assert rec["kind"] == "b4_pilot_verdict" and rec["verdict"] == X.MODEL_CHOSEN == rec["analysis"]["verdict"]
    assert rec["scope"] == {"all_rows": True} and rec["data"] == f"{R.DATA_ROOT}/{FIRE}.jsonl"
    assert rec["ledger_window"] == WINDOW and rec["acks_commit"] == "m" * 40 and rec["ledger_tip"] == "t" * 40
    # The repo read, the head id and the read time only (N1): a record, never a gate input.
    assert rec["activity"] == {"repo": V.S.CANONICAL_REPO, "head": "h" * 40, "read_at": WINDOW["end"]}
    assert {k for k in E.STAMP_KEYS} <= set(rec)
    assert _run() == 2  # never overwritten


def test_the_analyzer_must_run_at_the_pinned_commit(written: dict[str, Any]) -> None:
    written["executed"] = "d" * 40
    assert _run() == 3 and not written["target"].exists()


def test_a_confirmatory_verdict_needs_its_pilot_and_engagement_verdicts(
    written: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    written["prep"] = _prep(tmp_path, X.CONFIRMATORY)
    assert _run(pilot="docs/p.json") == 2 and not written["target"].exists()
    monkeypatch.setattr(V, "_blob", lambda ref, path: b"{}" if path in ("docs/p.json", "docs/e.json") else None)
    real = X.analyze
    monkeypatch.setattr(V.X, "analyze", lambda fire: {**real(_fire()), "verdict": X.INCOMPLETE})
    assert _run(pilot="docs/p.json", engagement="docs/e.json") == 0
    rec = json.loads(written["target"].read_text())
    assert rec["kind"] == "b4_verdict"
    assert rec["pilot_verdict"] == {"path": "docs/p.json", "sha256": R.sha256(b"{}")}
    assert rec["engagement_verdict"] == {"path": "docs/e.json", "sha256": R.sha256(b"{}")}


def test_the_written_analysis_passes_the_gates_recompute(written: dict[str, Any]) -> None:
    """The analyzer and the gate build and read the same analysis: the record it writes is the gate's recompute."""
    assert _run() == 0
    rec = json.loads(written["target"].read_text())
    prep = written["prep"]

    class Repo:
        root = Path(".")
        _cache: dict[str, object] = {}

        def blob(self, ref: str, path: str) -> bytes | None:
            if (ref, path) == (COMMIT, E.ANALYSIS_PATH):
                return (_SCRIPTS / "_b4_analysis.py").read_bytes()
            return b"new" if ref == "HEAD" else None

    ctx = R.Ctx(repo=Repo(), base="BASE", ref="HEAD", legacy={}, prereg={}, table={}, retired={})  # type: ignore[arg-type]
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._value_problems(rec, prep["pins"], prep["fire"], j, ctx)
    assert j.status == R.ESTABLISHED, j.reasons


def test_the_kind_follows_the_value_by_the_pass_tables_values() -> None:
    assert V.kind_of(TABLE, X.ISOLATED_FLOOR_MATCHED) == "b4_narrow_verdict"
    assert V.kind_of(TABLE, X.FLOORS_BEATEN) == V.kind_of(TABLE, X.INCOMPLETE) == "b4_verdict"
    assert V.kind_of(TABLE, X.ENGAGEMENT_REPORTED) == "b4_engagement_report"
    assert {v: V.kind_of(TABLE, v) for v in set().union(*F.PHASE_VALUES.values())}  # every value has one kind
    twice = {
        **TABLE,
        "b4_narrow_verdict": {**TABLE["b4_narrow_verdict"], "values": ["ISOLATED_FLOOR_MATCHED", "INCOMPLETE"]},
    }
    with pytest.raises(V.Refusal, match="not exactly one"):
        V.kind_of(twice, X.INCOMPLETE)


def test_the_phase_spec_must_be_one_spec() -> None:
    assert V._spec(TABLE, "confirmatory") == TABLE["b4_verdict"]["complete"]
    split = {**TABLE, "b4_narrow_verdict": {**TABLE["b4_narrow_verdict"]}}
    split["b4_narrow_verdict"]["complete"] = {**TABLE["b4_verdict"]["complete"], "trials": [1, 2]}
    with pytest.raises(V.Refusal, match="different complete specs"):
        V._spec(split, "confirmatory")
    with pytest.raises(V.Refusal, match="no B4 kind"):
        V._spec({}, "pilot")


def test_a_data_line_that_is_not_an_object_refuses() -> None:
    assert V._records(b'{"a": 1}\n\n') == [{"a": 1}]
    for bad in (b"[1]\n", b"nope\n", b"\xff\n"):
        with pytest.raises(V.Refusal):
            V._records(bad)


def test_a_non_confirmatory_fire_names_no_pilot_or_engagement_verdict(written: dict[str, Any]) -> None:
    assert _run(pilot="docs/p.json") == 2 and not written["target"].exists()


# ─── the live read and the acks (§14.6 steps 2 and 3) ────────────────────────────────────────────────────────


def _activity_rig(monkeypatch: pytest.MonkeyPatch, read: dict, ledger_acks: list, bypass_acks: list) -> None:
    monkeypatch.setattr(
        V, "_git", lambda *a, check=True: subprocess.CompletedProcess(list(a), 0, stdout="f1\nf2\n", stderr="")
    )
    monkeypatch.setattr(V.S, "b4_activity_read", lambda **k: read)
    monkeypatch.setattr(V.E, "acks", lambda repo, refs: (ledger_acks, bypass_acks))


PINS = F.Pins(data={"fire_id": FIRE, "ledger_root": "r" * 40}, sha256="0" * 64)
LEDGER = [{"utc": "2027-01-01T00:00:10Z"}]


def _read(**extra: Any) -> dict[str, Any]:
    return {"window": WINDOW, "problems": [], "non_push": [], "bypasses": [], **extra}


def test_a_clean_read_is_not_acked(monkeypatch: pytest.MonkeyPatch) -> None:
    _activity_rig(monkeypatch, _read(), [], [])
    assert V._activity(PINS, LEDGER, "m" * 40)[1] is False


def test_an_unacked_non_push_or_bypass_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _activity_rig(monkeypatch, _read(non_push=[{"id": 7}]), [], [])
    with pytest.raises(V.Refusal, match="un-acked"):
        V._activity(PINS, LEDGER, "m" * 40)
    _activity_rig(monkeypatch, _read(bypasses=[{"id": 8, "at": AT}]), [ACK], [])
    with pytest.raises(V.Refusal, match="un-acked"):
        V._activity(PINS, LEDGER, "m" * 40)


AT = "2027-01-01T06:00:00+00:00"
ACK = {"id": 7, "fire_id": "all", "at": AT, "consequence": "fire_invalidated"}
BYPASS_ACK = {"id": 7, "ref": V.S.LEDGER_REF, "at": AT}


def test_an_acked_entry_in_the_window_makes_the_fire_acked(monkeypatch: pytest.MonkeyPatch) -> None:
    _activity_rig(monkeypatch, _read(non_push=[{"id": 7, "at": AT}]), [ACK], [])
    assert V._activity(PINS, LEDGER, "m" * 40)[1] is True
    _activity_rig(monkeypatch, _read(bypasses=[{"id": 7, "at": AT}]), [], [BYPASS_ACK])
    assert V._activity(PINS, LEDGER, "m" * 40)[1] is True


@pytest.mark.parametrize(
    ("read", "ledger_acks", "bypass_acks"),
    [
        # An ack dated a month before the window clears nothing: its at must be the entry's own time (review B1).
        (_read(non_push=[{"id": 7, "at": AT}]), [{**ACK, "at": "2026-12-01T00:00:00+00:00"}], []),
        # A ledger ack never covers a bypass with the same id, nor a bypass ack an activity entry (review B1).
        (_read(bypasses=[{"id": 7, "at": AT}]), [ACK], []),
        (_read(non_push=[{"id": 7, "at": AT}]), [], [BYPASS_ACK]),
        # A bypass ack for main does not cover a ledger bypass.
        (_read(bypasses=[{"id": 7, "at": AT}]), [], [{**BYPASS_ACK, "ref": "refs/heads/main"}]),
        # A correction that supersedes the ack with a malformed one leaves the entry un-acked.
        (
            _read(non_push=[{"id": 7, "at": AT}]),
            [ACK, {**ACK, "supersedes": 7, "consequence": "never_mind"}],
            [],
        ),
        # An owner exception whose file is not committed at the acks commit.
        (
            _read(non_push=[{"id": 7, "at": AT}]),
            [{**ACK, "consequence": "owner_exception", "exception": "docs/ex.json"}],
            [],
        ),
    ],
)
def test_an_ack_the_nightly_would_refuse_covers_nothing(
    monkeypatch: pytest.MonkeyPatch, read: dict, ledger_acks: list, bypass_acks: list
) -> None:
    _activity_rig(monkeypatch, read, ledger_acks, bypass_acks)
    monkeypatch.setattr(V, "_blob", lambda ref, path: None)
    with pytest.raises(V.Refusal, match="un-acked"):
        V._activity(PINS, LEDGER, "m" * 40)


def test_an_owner_exception_is_read_at_the_acks_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    ack = {**ACK, "consequence": "owner_exception", "exception": "docs/ex.json"}
    _activity_rig(monkeypatch, _read(non_push=[{"id": 7, "at": AT}]), [ack], [])
    seen: list[tuple[str, str]] = []
    body = json.dumps({"activity_id": 7, "fire_id": "all"}).encode()
    monkeypatch.setattr(V, "_blob", lambda ref, path: seen.append((ref, path)) or body)
    assert V._activity(PINS, LEDGER, "m" * 40)[1] is True and seen == [("m" * 40, "docs/ex.json")]


def test_the_live_read_is_of_the_canonical_repo_whatever_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _activity_rig(monkeypatch, _read(), [], [])
    asked: list[str] = []
    monkeypatch.setattr(V.S, "b4_activity_read", lambda **k: asked.append(k["repo"]) or _read())
    monkeypatch.setenv("GITHUB_REPOSITORY", "someone/fork")
    V._activity(PINS, LEDGER, "m" * 40)
    assert asked == [V.S.CANONICAL_REPO]


def test_a_live_read_that_cannot_run_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _activity_rig(monkeypatch, _read(), [], [])

    def no_gh(**k: Any) -> dict:
        raise FileNotFoundError("gh")

    monkeypatch.setattr(V.S, "b4_activity_read", no_gh)
    with pytest.raises(V.Refusal, match="cannot verify"):
        V._activity(PINS, LEDGER, "m" * 40)


def test_a_problem_in_the_live_read_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _activity_rig(monkeypatch, _read(problems=["no positive control"]), [], [])
    with pytest.raises(V.Refusal, match="no positive control"):
        V._activity(PINS, LEDGER, "m" * 40)


def test_a_window_over_28_days_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    long = {"start": "2027-01-01T00:00:00+00:00", "end": "2027-02-01T00:00:00+00:00"}
    _activity_rig(monkeypatch, _read(window=long), [], [])
    with pytest.raises(V.Refusal, match="28 days"):
        V._activity(PINS, LEDGER, "m" * 40)


def test_without_write_verdict_the_b4_path_prints_no_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import analyze_exp37

    data = tmp_path / "b4.jsonl"
    data.write_text(json.dumps({"record_kind": "harness_row", "b4": {"attempt": 1}}) + "\n")
    monkeypatch.setattr(analyze_exp37, "_b4_fence_section", lambda *a: "## sections only\n")
    called: list[Any] = []
    monkeypatch.setattr(V, "run", lambda *a, **k: called.append(a) or 0)
    out = tmp_path / "out.md"
    rc = analyze_exp37.main(
        ["--in", str(data), "--b4-fence-pins", "p", "--b4-fence-pins-sha256", "x", "--out", str(out)]
    )
    assert rc == 0 and called == [] and out.read_text() == "## sections only\n"
    assert analyze_exp37.main(["--in", str(data), "--b4-fence-pins", "p", "--write-verdict"]) == 2  # needs the sha
    assert (
        analyze_exp37.main(
            ["--in", str(data), "--b4-fence-pins", "p", "--b4-fence-pins-sha256", "x", "--write-verdict"]
        )
        == 0
        and len(called) == 1
    )


# ─── prepare and _trials: the analyzer's own path to the input (review round 1, Executor S4) ─────────────────

import _b4_attempts as A  # noqa: E402


@pytest.fixture
def prep_rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Every seam ``prepare`` reads, passing; each test breaks one."""
    monkeypatch.setattr(V, "REPO_ROOT", tmp_path)
    pins = F.Pins(
        data={"commit": COMMIT, "fire_id": FIRE, "phase": "pilot", "seed_base": 3, "ledger_root": "r" * 40},
        sha256="9" * 64,
    )
    pins_path = tmp_path / R.DATA_ROOT / "b4_pins.json"
    data = tmp_path / R.DATA_ROOT / f"{FIRE}.jsonl"
    data.parent.mkdir(parents=True)
    pins_path.write_text("{}")
    data.write_text('{"record_kind": "harness_row", "status": "ok"}\n')
    state: dict[str, Any] = {"pins": pins, "pins_problems": [], "pinned": [], "table": TABLE, "ledger": [{"utc": "x"}]}
    monkeypatch.setattr(F, "load_pins", lambda p, expected_sha256: (state["pins"], state["pins_problems"]))
    monkeypatch.setattr(A, "pinned_checkout_problems", lambda root, p: state["pinned"])
    monkeypatch.setattr(
        V, "_git", lambda *a, check=True: subprocess.CompletedProcess(list(a), 0, stdout="m" * 40 + "\n", stderr="")
    )
    monkeypatch.setattr(V, "_blob", lambda ref, path: json.dumps(state["table"]).encode())
    monkeypatch.setattr(
        A,
        "read_ledger_fires",
        lambda repo_root, *, root, at: ({FIRE: state["ledger"]} if state["ledger"] else {}, "t" * 40),
    )
    monkeypatch.setattr(V, "_trials", lambda pins, spec, records, ledger: [])
    monkeypatch.setattr(V, "_activity", lambda pins, ledger, main: (_read(activity_head="h", read_at="z"), False))
    state.update(pins_path=pins_path, data=data)
    return state


def _prepare(rig: dict[str, Any], data: Path | None = None) -> dict[str, Any]:
    return V.prepare(rig["pins_path"], "9" * 64, data or rig["data"])


def test_prepare_builds_the_fire_input_from_the_shared_builder(
    prep_rig: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    real = E.fire_input
    monkeypatch.setattr(E, "fire_input", lambda *a, **k: seen.append(a) or real(*a, **k))
    prep = _prepare(prep_rig)
    assert seen and prep["fire"]["sessions"] == [{"record_kind": "harness_row", "status": "ok"}]
    assert prep["table"] == TABLE and prep["main"] == "m" * 40 and prep["tip"] == "t" * 40


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda s: s.update(pins_problems=["sha differs"]), "the pins"),
        (lambda s: s.update(pins=None), "the pins"),
        (lambda s: s.update(pinned=["dirty tree"]), "OB14"),
        (lambda s: s.update(table={}), "no B4 kind"),
        (lambda s: s.update(table=[]), "not an object"),
        (lambda s: s.update(ledger=[]), "no ledger record"),
    ],
)
def test_prepare_refuses(prep_rig: dict[str, Any], edit: Any, needle: str) -> None:
    edit(prep_rig)
    with pytest.raises(V.Refusal, match=needle):
        _prepare(prep_rig)


def test_prepare_refuses_a_data_file_not_named_for_the_fire(prep_rig: dict[str, Any], tmp_path: Path) -> None:
    other = tmp_path / R.DATA_ROOT / "b4_other.jsonl"
    other.write_text("")
    with pytest.raises(V.Refusal, match="data file is not"):
        _prepare(prep_rig, other)
    with pytest.raises(V.Refusal, match="cannot be read"):
        prep_rig["data"].unlink()
        _prepare(prep_rig)


def test_prepare_refuses_pins_outside_the_checkout(prep_rig: dict[str, Any], tmp_path: Path) -> None:
    outside = tmp_path.parent / "pins-elsewhere.json"
    with pytest.raises(V.Refusal, match="not in this checkout"):
        V.prepare(outside, "9" * 64, prep_rig["data"])


@pytest.fixture
def trials_rig(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"problems": [], "pairs": [], "states": {}}
    monkeypatch.setattr(A, "fire_problems", lambda records, ledger, ident: state["problems"])
    monkeypatch.setattr(A, "all_pairs", lambda records, ledger: state["pairs"])
    monkeypatch.setattr(A, "ancestors_for", lambda root, shas: {})
    monkeypatch.setattr(A, "git_evidence_judge", lambda root: None)
    monkeypatch.setattr(A.FireIdentity, "of", staticmethod(lambda pins: None))
    monkeypatch.setattr(
        A,
        "trial_state",
        lambda pair, records, ledger, pins, **k: state["states"].get(pair, A.TrialState(A.DECIDED, None, "pass")),
    )
    monkeypatch.setattr(E, "trial_entry", lambda pair, st, records, ledger: ({"pair": pair}, []))
    return state


SPEC = {"scenarios": ["fire_pit"], "trials": [1, 2]}
TPINS = F.Pins(data={**PINS.data, "commit": COMMIT}, sha256="0" * 64)


def test_trials_are_every_frozen_trial_finished(trials_rig: dict[str, Any]) -> None:
    assert V._trials(TPINS, SPEC, [], []) == [{"pair": ("fire_pit", 1)}, {"pair": ("fire_pit", 2)}]


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda s: s.update(problems=["a row of another fire"]), "not whole"),
        (lambda s: s.update(pairs=[("fire_pit", 3)]), "outside the frozen set"),
        (lambda s: s["states"].update({("fire_pit", 2): A.TrialState(A.RETRY, 2, "incomplete")}), "not finished"),
        (lambda s: s["states"].update({("fire_pit", 1): A.TrialState(A.NEW, 1, "incomplete")}), "not finished"),
    ],
)
def test_trials_refuse(trials_rig: dict[str, Any], edit: Any, needle: str) -> None:
    edit(trials_rig)
    with pytest.raises(V.Refusal, match=needle):
        V._trials(TPINS, SPEC, [], [])


def test_the_verdict_flags_are_never_silently_ignored(tmp_path: Path) -> None:
    import analyze_exp37

    june = tmp_path / "june.jsonl"
    june.write_text(json.dumps({"record_kind": "harness_row"}) + "\n")
    b4 = tmp_path / "b4.jsonl"
    b4.write_text(json.dumps({"record_kind": "harness_row", "b4": {"attempt": 1}}) + "\n")
    for argv in (
        ["--in", str(june), "--write-verdict"],
        ["--in", str(june), "--b4-fence-pins", "p", "--write-verdict"],  # no B4 rows: the June path would ignore it
        ["--in", str(b4), "--b4-fence-pins", "p", "--b4-fence-pins-sha256", "x", "--pilot-verdict", "v"],
    ):
        assert analyze_exp37.main(argv) == 2, argv


def test_a_ledger_ack_shaped_like_a_bypass_ack_still_covers_no_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two namespaces stay apart even for an ack carrying both shapes' fields (review round 1, B1)."""
    both = {**ACK, **BYPASS_ACK}
    _activity_rig(monkeypatch, _read(bypasses=[{"id": 7, "at": AT}]), [both], [])
    with pytest.raises(V.Refusal, match="un-acked"):
        V._activity(PINS, LEDGER, "m" * 40)
    _activity_rig(monkeypatch, _read(bypasses=[{"id": 7, "at": AT}]), [], [both])
    assert V._activity(PINS, LEDGER, "m" * 40)[1] is True


def test_a_bypass_ack_at_another_time_covers_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    stale = {**BYPASS_ACK, "at": "2026-12-01T00:00:00+00:00"}
    _activity_rig(monkeypatch, _read(bypasses=[{"id": 7, "at": AT}]), [], [stale])
    with pytest.raises(V.Refusal, match="un-acked"):
        V._activity(PINS, LEDGER, "m" * 40)


def test_an_ack_the_checker_cannot_read_is_a_refusal_not_a_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    _activity_rig(monkeypatch, _read(non_push=[{"id": 7, "at": AT}]), [ACK], [])

    def unreadable(*a: Any, **k: Any) -> list:
        raise V.S.CannotVerify("an unreadable at")

    monkeypatch.setattr(V, "unacked_entries", unreadable)
    with pytest.raises(V.Refusal, match="cannot be read"):
        V._activity(PINS, LEDGER, "m" * 40)


@pytest.mark.parametrize("rel", ["../outside.json", "/abs.json", "docs/../../x.json"])
def test_an_exception_path_outside_the_repo_is_never_read(monkeypatch: pytest.MonkeyPatch, rel: str) -> None:
    ack = {**ACK, "consequence": "owner_exception", "exception": rel}
    _activity_rig(monkeypatch, _read(non_push=[{"id": 7, "at": AT}]), [ack], [])
    monkeypatch.setattr(V, "_blob", lambda ref, path: pytest.fail(f"read {path}"))
    with pytest.raises(V.Refusal, match="un-acked"):
        V._activity(PINS, LEDGER, "m" * 40)


def test_a_blob_git_cannot_read_is_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    def a_tree(ref: str, path: str) -> bytes:
        raise R.GateError("a tree, not a file")

    monkeypatch.setattr(V._REPO, "blob", a_tree)
    with pytest.raises(V.Refusal, match="cannot be read"):
        V._blob("m" * 40, "docs")


def test_a_phase_spec_without_scenario_and_trial_lists_refuses() -> None:
    bare = {"b4_pilot_verdict": {"complete": {"phase": "pilot", "scenarios": "fire_pit", "trials": [1]}}}
    with pytest.raises(V.Refusal, match="no scenarios or trials"):
        V._spec(bare, "pilot")
