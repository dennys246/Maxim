"""The run-evidence stamp's contract (#1944 PR B): ``src/maxim/simulation/run_evidence.py``.

The B4 fence refuses any key it does not know, so the three key sets are pinned here literally, and the evidence
gate's restatement is pinned equal to them. A value the build cannot prove is ``None``
(docs/plans/run_evidence_stamps_approach.md §Final stamp names).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from maxim.simulation import run_evidence as rev

REPO = Path(__file__).resolve().parents[2]

PINNED_RUN_EVIDENCE_KEYS = (
    "sealed",
    "clean_sim",
    "loops",
    "sent_calls",
    "bound_sends",
    "derived_calls",
    "unverified_requests",
    "aut_state_origin",
    "inherited_from",
    "tag_coverage",
    "operator_injections",
    "external_tool_results",
    "channels",
    "diagnostics",
    "boot_stores_sha256",
    "stores_sha256",
    "end_stores_sha256",
)
PINNED_CHANNEL_KEYS = (
    "stdin",
    "argv",
    "registered_tools",
    "prompt_handler",
    "entry",
    "comms",
    "tools",
    "prefetch",
    "components",
    "config",
    "prompts_dir",
    "llm_endpoints",
    "cloud_allowed",
)
PINNED_INHERITED_KEYS = ("harness_run_id", "session_id", "state_dir", "run_evidence", "report_sha256")


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    from maxim.utils import paths

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("MAXIM_DATA_HOME", str(home))
    paths._reset_caches()
    yield home
    paths._reset_caches()


def test_the_key_sets_are_pinned() -> None:
    assert rev.RUN_EVIDENCE_KEYS == PINNED_RUN_EVIDENCE_KEYS
    assert rev.CHANNEL_KEYS == PINNED_CHANNEL_KEYS
    assert rev.INHERITED_FROM_KEYS == PINNED_INHERITED_KEYS


def test_the_evidence_gate_restates_the_same_key_sets() -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import _evidence_records as R
    finally:
        sys.path.remove(str(REPO / "scripts"))
    assert R.RUN_EVIDENCE_KEYS == frozenset(rev.RUN_EVIDENCE_KEYS)
    assert R.RUN_EVIDENCE_CHANNEL_KEYS == frozenset(rev.CHANNEL_KEYS)
    assert R.RUN_EVIDENCE_INHERITED_KEYS == frozenset(rev.INHERITED_FROM_KEYS)


def test_nothing_proved_is_none_everywhere() -> None:
    stamp = rev.empty_stamp()
    assert set(stamp) == set(PINNED_RUN_EVIDENCE_KEYS)  # the canonical trace sorts keys
    assert tuple(stamp["channels"]) == PINNED_CHANNEL_KEYS
    assert all(v is None for v in stamp["channels"].values())
    assert stamp["diagnostics"] == {}
    assert all(stamp[k] is None for k in PINNED_RUN_EVIDENCE_KEYS if k not in ("channels", "diagnostics"))
    json.dumps(stamp)


def test_a_run_stamps_its_boot_digest(data_home: Path) -> None:
    from maxim.utils.store_digest import stores_digest

    (data_home / "components").mkdir()
    (data_home / "components" / "spec.yaml").write_text("name: x\n")
    want = stores_digest(data_home)
    token = rev.begin(harness_run=True)
    try:
        (data_home / "components" / "later.yaml").write_text("name: y\n")  # written after the boot snapshot
        stamp = rev.stamp_for(token)
        assert stamp["boot_stores_sha256"] == want
        assert set(stamp) == set(PINNED_RUN_EVIDENCE_KEYS)
    finally:
        rev.release(token)


def test_an_unreadable_home_stamps_none(data_home: Path, monkeypatch) -> None:
    import maxim.utils.store_digest as sd

    def boom(root):
        raise PermissionError("denied")

    monkeypatch.setattr(sd, "stores_entries", boom)  # the boot read walks the home once (#1944 PR B5)
    token = rev.begin(harness_run=True)
    try:
        assert rev.stamp_for(token)["boot_stores_sha256"] is None
    finally:
        rev.release(token)


def test_a_run_no_harness_spawned_takes_no_boot_digest(data_home: Path, monkeypatch) -> None:
    import maxim.utils.store_digest as sd

    def walked(root):
        raise AssertionError("the data home was walked")

    monkeypatch.setattr(sd, "stores_digest", walked)
    monkeypatch.setattr(sd, "stores_entries", walked)  # the boot read's walk (#1944 PR B5)
    token = rev.begin(harness_run=False)
    try:
        assert rev.stamp_for(token)["boot_stores_sha256"] is None
    finally:
        rev.release(token)


def test_a_failed_start_capture_releases_its_record(data_home: Path, monkeypatch) -> None:
    import maxim.simulation.serving_provenance as sp
    from maxim.simulation import report

    def boom(**kwargs):
        raise RuntimeError("capture failed")

    before = set(rev._RECORDS)
    monkeypatch.setattr(sp, "capture_serving_start", boom)
    with pytest.raises(RuntimeError, match="capture failed"):
        report.capture_start_provenance()
    assert set(rev._RECORDS) == before


@pytest.mark.parametrize("token", [None, "1", 1.0, True, 10**9])
def test_a_lost_record_fails_closed(token) -> None:
    assert rev.lookup(token) is None
    assert rev.stamp_for(token) == rev.empty_stamp()


def test_a_released_record_stamps_nothing_proved(data_home: Path) -> None:
    token = rev.begin(harness_run=True)
    rev.release(token)
    assert rev.stamp_for(token) == rev.empty_stamp()
    rev.release(token)  # twice is harmless


def test_the_report_carries_the_stamp_and_drops_the_token(data_home: Path, monkeypatch) -> None:
    from maxim.simulation.report import (
        RUN_EVIDENCE_TOKEN_KEY,
        capture_start_provenance,
        release_start_provenance,
        run_provenance,
    )

    monkeypatch.setenv("MAXIM_HARNESS_RUN_ID", "run-1944")
    start = capture_start_provenance()
    token = start[RUN_EVIDENCE_TOKEN_KEY]
    try:
        kwargs = dict(llm_worker=None, aut_worker=None, llm_router=None, aut_router=None)
        prov = run_provenance(start, **kwargs, finish_reason="completed", resume=None, adopted=False, goal="")
        assert RUN_EVIDENCE_TOKEN_KEY not in prov
        assert tuple(prov["run_evidence"]) == PINNED_RUN_EVIDENCE_KEYS
        assert isinstance(prov["run_evidence"]["boot_stores_sha256"], str)
        assert rev.lookup(token) is not None  # a report build does not release it: a later save reads it again
    finally:
        release_start_provenance(start)
    assert rev.lookup(token) is None


def test_the_harness_row_copies_the_stamp() -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import _provenance
    finally:
        sys.path.remove(str(REPO / "scripts"))
    stamp = rev.empty_stamp()
    row = _provenance.sim_evidence("/tmp/s1", {"provenance": {"run_evidence": stamp}})
    assert row["run_evidence"] == stamp


def _judge(evidence):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import _evidence_records as R
    finally:
        sys.path.remove(str(REPO / "scripts"))
    failures: list[str] = []

    class J:
        def fail(self, msg: str) -> None:
            failures.append(msg)

    R.judge_run_evidence_shape(evidence, J(), "sim")
    return failures


def test_the_gate_accepts_the_stamps_shape() -> None:
    assert _judge(rev.empty_stamp()) == []
    resumed = rev.empty_stamp()
    resumed["inherited_from"] = dict.fromkeys(PINNED_INHERITED_KEYS)
    assert _judge(resumed) == []


def test_the_gate_refuses_a_missing_stamp() -> None:
    assert _judge(None)
    assert _judge([])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("sealed"),
        lambda s: s.__setitem__("extra", 1),
        lambda s: s["channels"].pop("stdin"),
        lambda s: s["channels"].__setitem__("extra", 0),
        lambda s: s.__setitem__("channels", None),
        lambda s: s.__setitem__("diagnostics", None),
        lambda s: s.__setitem__("inherited_from", {"harness_run_id": "x"}),
        lambda s: s.__setitem__("inherited_from", "x"),
    ],
)
def test_the_gate_refuses_any_other_shape(mutate) -> None:
    stamp = rev.empty_stamp()
    mutate(stamp)
    assert _judge(stamp)


def test_a_composed_harness_run_saves_its_boot_digest_and_releases_its_record(tmp_path: Path) -> None:
    """The real ``start_simulation_mode`` → ``end_run`` path (``tests/unit/_orch_harness.py``, scripted models): a harness
    run's saved report carries the digest of the home it booted in, seeded so it is not the empty-home digest, and the
    run's record is released after its last save (the ``end_run`` finally)."""
    from maxim.utils.store_digest import digest_entries, stores_digest
    from tests.unit._orch_harness import run_arm

    work = tmp_path / "work"
    (work / "data" / "probe").mkdir(parents=True)
    (work / "data" / "probe" / "seed.txt").write_text("seeded before boot")
    want = stores_digest(work / "data")
    assert want != digest_entries([])
    before = set(rev._RECORDS)
    trace = run_arm("narrator", work, spec_overrides={"env": {"MAXIM_HARNESS_RUN_ID": "run-1944"}})
    stamp = trace["report"]["provenance"]["run_evidence"]
    assert stamp["boot_stores_sha256"] == want
    assert set(stamp) == set(PINNED_RUN_EVIDENCE_KEYS)  # the canonical trace sorts keys
    assert set(rev._RECORDS) == before


def test_every_save_re_stamps_the_record_first(data_home: Path) -> None:
    """Design item 6: a stopped run computes its provenance once for two saves, and the roundup re-saves a built
    report, so each save in ``sim_teardown`` re-stamps ``run_evidence`` just before it writes."""
    import ast
    from types import SimpleNamespace

    from maxim.simulation import sim_teardown
    from maxim.simulation.report import RUN_EVIDENCE_TOKEN_KEY

    token = rev.begin(harness_run=True)
    try:
        report = SimpleNamespace(provenance={"run_evidence": rev.empty_stamp()})
        tail = SimpleNamespace(
            start_provenance={RUN_EVIDENCE_TOKEN_KEY: token},
            aut_memory_hub=None,
            aut_imagination_trigger=None,
            bridge=None,
            adopted=None,
            session_id="s1",
        )
        sim_teardown.refresh_report_stamp(tail, report)
        assert isinstance(report.provenance["run_evidence"]["boot_stores_sha256"], str)
    finally:
        rev.release(token)

    tree = ast.parse((REPO / "src" / "maxim" / "simulation" / "sim_teardown.py").read_text())
    for name in ("save_run_report", "run_roundup", "seal_run"):  # seal_run: #1944 PR B2
        (fn,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
        calls = sorted(
            ((n.lineno, n.col_offset, ast.unparse(n.func)) for n in ast.walk(fn) if isinstance(n, ast.Call)),
        )  # source order (ast.walk is breadth-first)
        saves = [i for i, (_, _, c) in enumerate(calls) if c == "save_report"]
        assert saves, name
        for i in saves:
            before = [c for _, _, c in calls[:i]]
            assert "refresh_report_stamp" in before, f"{name}: a save_report not preceded by refresh_report_stamp"
