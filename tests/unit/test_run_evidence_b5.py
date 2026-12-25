"""#1944 PR B5, state origin: ``aut_state_origin``, ``inherited_from``, ``end_stores_sha256`` and the resume binding.

How the AUT's state began is decided once, from what the run did (``RunEvidence.record_origin``, called by
``orchestrator._inject_opening``): a persistent agent is ``"adopted"``, ``/new``'s carry is ``"carried"``, a resume
that loaded and names its prior is ``"resumed"`` (with ``inherited_from`` bound by content), and otherwise the boot
digest decides ``"fresh"`` (no store) or ``"imported"``. The end digest is taken inside the sealed save, after the
session directory's last write other than ``report.json`` (docs/plans/run_evidence_stamps_approach.md §B5 build
audit).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.models.language import call_accounting
from maxim.simulation import run_evidence as rev
from maxim.simulation.sim_types import ResumeReport, read_resume_report_at
from maxim.utils.input_source import InputSource
from maxim.utils.store_digest import stores_digest

pytestmark = pytest.mark.timeout(60)

CLEAN_PRIOR = {"sealed": True, "clean_sim": True, "unverified_requests": 0, "end_stores_sha256": "e" * 64}


@pytest.fixture
def data_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "data"
    home.mkdir()
    monkeypatch.setenv("MAXIM_DATA_HOME", str(home))
    return home


@pytest.fixture
def harness_record(data_home: Path) -> Any:
    token = rev.begin(harness_run=True)
    yield rev.lookup(token)
    rev.release(token)


class _SealableRouter:
    """A router the record can bind and seal (``test_run_evidence_b2.py``'s twin)."""

    def __init__(self) -> None:
        self.call_serial = call_accounting.register_router()

    def seal(self, timeout: float) -> bool:
        return True


def _prior(tmp_path: Path, *, provenance: Any = None, session_id: Any = "S_prior") -> ResumeReport:
    prov = {"harness_run_id": "run-prior", "run_evidence": dict(CLEAN_PRIOR)} if provenance is None else provenance
    data = {"session_id": session_id, "provenance": prov, "turns": 3}
    raw = json.dumps(data).encode()
    return ResumeReport(data, tmp_path, hashlib.sha256(raw).hexdigest())


def _loaded_resume(state_dir: Path) -> dict[str, Any]:
    """A resume record whose prompt context loaded from the same directory the stores were read from."""
    state_dir.mkdir(parents=True, exist_ok=True)
    return {
        "requested": state_dir.name,
        "state_dir": str(state_dir),
        "context_dir": str(state_dir),
        "context_loaded": True,
        "stores": dict.fromkeys(("hippocampus", "nac", "ec", "atl"), "loaded"),
    }


# ── the boot census ──────────────────────────────────────────────────────────────────────────────────────────────


def test_an_empty_home_is_fresh(harness_record: Any) -> None:
    harness_record.record_origin(adopted=False, carried=False, resume=None, prior=None)
    stamp = harness_record.stamp()
    assert stamp["aut_state_origin"] == "fresh" and stamp["inherited_from"] is None


def test_empty_directories_an_accessor_made_stay_fresh(data_home: Path) -> None:
    (data_home / "prompts").mkdir()
    (data_home / "memory" / "nested").mkdir(parents=True)
    token = rev.begin(harness_run=True)
    try:
        record = rev.lookup(token)
        record.record_origin(adopted=False, carried=False, resume=None, prior=None)
        assert record.stamp()["aut_state_origin"] == "fresh"
    finally:
        rev.release(token)


@pytest.mark.parametrize("store", ["components/spec.yaml", "util/fear_learning.json", "skills/x.md"])
def test_any_store_at_boot_is_imported(data_home: Path, store: str) -> None:
    (data_home / store).parent.mkdir(parents=True, exist_ok=True)
    (data_home / store).write_text("x")
    token = rev.begin(harness_run=True)
    try:
        record = rev.lookup(token)
        record.record_origin(adopted=False, carried=False, resume=None, prior=None)
        assert record.stamp()["aut_state_origin"] == "imported"
    finally:
        rev.release(token)


def test_a_symlinked_store_is_imported_never_digested_as_empty(data_home: Path) -> None:
    (data_home / "elsewhere").mkdir()
    os.symlink(data_home / "elsewhere", data_home / "components")
    token = rev.begin(harness_run=True)
    try:
        record = rev.lookup(token)
        record.record_origin(adopted=False, carried=False, resume=None, prior=None)
        assert record.stamp()["aut_state_origin"] == "imported"
    finally:
        rev.release(token)


def test_a_run_no_harness_spawned_proves_no_origin(data_home: Path) -> None:
    token = rev.begin(harness_run=False)
    try:
        record = rev.lookup(token)
        record.record_origin(adopted=False, carried=False, resume=None, prior=None)
        assert record.stamp()["aut_state_origin"] is None
    finally:
        rev.release(token)


def test_an_unreadable_home_proves_no_origin(data_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import maxim.utils.store_digest as sd

    def boom(root: Any) -> Any:
        raise PermissionError("denied")

    monkeypatch.setattr(sd, "stores_entries", boom)
    token = rev.begin(harness_run=True)
    try:
        record = rev.lookup(token)
        record.record_origin(adopted=False, carried=False, resume=None, prior=None)
        assert record.stamp()["aut_state_origin"] is None
    finally:
        rev.release(token)


# ── precedence ───────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_persistent_agent_is_adopted_even_with_a_resume(harness_record: Any, tmp_path: Path) -> None:
    harness_record.record_origin(
        adopted=True, carried=False, resume=_loaded_resume(tmp_path / "s"), prior=_prior(tmp_path)
    )
    assert harness_record.stamp()["aut_state_origin"] == "adopted"
    assert harness_record.stamp()["inherited_from"] is None


def test_new_s_carry_is_carried(harness_record: Any, tmp_path: Path) -> None:
    harness_record.record_origin(adopted=False, carried=True, resume={"via": "/new", "stores": {}}, prior=None)
    assert harness_record.stamp()["aut_state_origin"] == "carried"


def test_a_loaded_resume_is_resumed_and_binds_its_prior_by_content(harness_record: Any, tmp_path: Path) -> None:
    prior = _prior(tmp_path)
    resume = _loaded_resume(tmp_path / "s")
    harness_record.record_origin(adopted=False, carried=False, resume=resume, prior=prior)
    stamp = harness_record.stamp()
    assert stamp["aut_state_origin"] == "resumed"
    assert tuple(stamp["inherited_from"]) == rev.INHERITED_FROM_KEYS
    assert stamp["inherited_from"] == {
        "harness_run_id": "run-prior",
        "session_id": "S_prior",
        "state_dir": resume["state_dir"],
        "run_evidence": CLEAN_PRIOR,
        "report_sha256": prior.sha256,
    }


def test_the_stamp_is_a_copy_of_the_prior_never_the_record(harness_record: Any, tmp_path: Path) -> None:
    harness_record.record_origin(
        adopted=False, carried=False, resume=_loaded_resume(tmp_path / "s"), prior=_prior(tmp_path)
    )
    harness_record.stamp()["inherited_from"]["run_evidence"]["sealed"] = False
    assert harness_record.stamp()["inherited_from"]["run_evidence"]["sealed"] is True


@pytest.mark.parametrize(
    "why",
    ["not_loaded", "prefix_matched", "no_harness_run_id", "no_session_id", "no_prior_stamp", "no_report", "not_a_read"],
)
def test_a_resume_nothing_binds_proves_no_origin(harness_record: Any, tmp_path: Path, why: str) -> None:
    resume = _loaded_resume(tmp_path / "s")
    prior: Any = _prior(tmp_path)
    if why == "not_loaded":
        resume["stores"]["nac"] = "failed:OSError"
    elif why == "prefix_matched":  # the prompt resolved another directory than the stores (#1009)
        resume["context_dir"] = str(tmp_path / "s_newer")
    elif why == "no_harness_run_id":
        prior = _prior(tmp_path, provenance={"run_evidence": dict(CLEAN_PRIOR)})
    elif why == "no_session_id":
        prior = _prior(tmp_path, session_id=None)
    elif why == "no_prior_stamp":  # a report written before #1944 PR B
        prior = _prior(tmp_path, provenance={"harness_run_id": "run-prior"})
    elif why == "no_report":
        prior = None
    elif why == "not_a_read":  # anything but the read's own result is refused
        prior = SimpleNamespace(**vars(_prior(tmp_path)))
    harness_record.record_origin(adopted=False, carried=False, resume=resume, prior=prior)
    stamp = harness_record.stamp()
    assert stamp["aut_state_origin"] is None and stamp["inherited_from"] is None


def test_the_origin_is_recorded_once(harness_record: Any, tmp_path: Path) -> None:
    harness_record.record_origin(adopted=False, carried=False, resume=None, prior=None)
    harness_record.record_origin(adopted=True, carried=False, resume=None, prior=None)
    assert harness_record.stamp()["aut_state_origin"] == "fresh"


# ── the resume prompt's binding ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("prior_evidence", "clean"),
    [
        (CLEAN_PRIOR, True),
        ({**CLEAN_PRIOR, "sealed": False}, False),
        ({**CLEAN_PRIOR, "sealed": None}, False),
        ({**CLEAN_PRIOR, "clean_sim": None}, False),
        ({**CLEAN_PRIOR, "unverified_requests": 1}, False),
        ({**CLEAN_PRIOR, "unverified_requests": None}, False),
        ({**CLEAN_PRIOR, "unverified_requests": False}, False),  # a bool is not a count
    ],
)
def test_the_resume_reads_clean_only_from_a_clean_prior(
    harness_record: Any, tmp_path: Path, prior_evidence: dict[str, Any], clean: bool
) -> None:
    prior = _prior(tmp_path, provenance={"harness_run_id": "run-prior", "run_evidence": prior_evidence})
    harness_record.record_origin(adopted=False, carried=False, resume=_loaded_resume(tmp_path / "s"), prior=prior)
    assert harness_record.resume_reads_clean() is clean


def test_a_resume_that_did_not_resume_never_reads_clean(harness_record: Any, tmp_path: Path) -> None:
    harness_record.record_origin(
        adopted=True, carried=False, resume=_loaded_resume(tmp_path / "s"), prior=_prior(tmp_path)
    )
    assert harness_record.resume_reads_clean() is False


class _Source:
    def __init__(self) -> None:
        self.injected: list[tuple[str, Any]] = []

    def inject_cli(self, text: str, salience: float = 0.8, novelty: float = 0.7, *, origin: Any = None) -> None:
        self.injected.append((text, origin))


def _inject_opening(
    monkeypatch: pytest.MonkeyPatch, token: int, *, prior: Any, resume: Any, read: list[str] | None = None
) -> _Source:
    from maxim.simulation import orchestrator as orch
    from maxim.simulation.report import RUN_EVIDENCE_TOKEN_KEY

    def _read(session: str) -> Any:
        if read is not None:
            read.append(session)
        return prior

    monkeypatch.setattr(orch, "_read_resume_report_at", _read)
    monkeypatch.setattr(orch, "_narrator_tools_block", lambda registry: "")
    source = _Source()
    orch._inject_opening(
        resume_record=resume,
        start_provenance={RUN_EVIDENCE_TOKEN_KEY: token},
        adopted=False,
        orchestrator_source=source,
        orch_registry=None,
        goal="escape",
        mode="narrator",
        observe_only=False,
    )
    return source


def test_a_clean_priors_resume_prompt_binds_the_sources_own(
    monkeypatch: pytest.MonkeyPatch, data_home: Path, tmp_path: Path
) -> None:
    token = rev.begin(harness_run=True)
    try:
        state = tmp_path / "s"
        prior = _prior(state)
        source = _inject_opening(monkeypatch, token, prior=prior, resume=_loaded_resume(state))
        ((text, origin),) = source.injected
        assert origin is None  # the source's own: SIM in a clean sim, UNKNOWN otherwise (it never raises the binding)
        assert rev.stamp_for(token)["aut_state_origin"] == "resumed"
    finally:
        rev.release(token)


def test_any_other_resume_prompt_binds_unknown(
    monkeypatch: pytest.MonkeyPatch, data_home: Path, tmp_path: Path
) -> None:
    token = rev.begin(harness_run=True)
    try:
        state = tmp_path / "s"
        prior = _prior(
            state, provenance={"harness_run_id": "run-prior", "run_evidence": {**CLEAN_PRIOR, "sealed": False}}
        )
        source = _inject_opening(monkeypatch, token, prior=prior, resume=_loaded_resume(state))
        ((_, origin),) = source.injected
        assert origin is InputSource.UNKNOWN
    finally:
        rev.release(token)


def test_a_resume_reads_the_directory_its_stores_came_from(
    monkeypatch: pytest.MonkeyPatch, data_home: Path, tmp_path: Path
) -> None:
    """The opening reads the prior report from the restore's stamp (``state_dir``), the directory the stores came
    from, never by resolving the name again (#932; ``requested`` once fed a second lookup, #1009)."""
    token = rev.begin(harness_run=True)
    try:
        state = tmp_path / "S_named"
        read: list[str] = []
        _inject_opening(monkeypatch, token, prior=_prior(state), resume=_loaded_resume(state), read=read)
        assert read == [str(state)]
    finally:
        rev.release(token)


def test_a_carry_gets_the_kickoff_reads_no_prior_and_records_carried(
    monkeypatch: pytest.MonkeyPatch, data_home: Path, tmp_path: Path
) -> None:
    """``/new``'s carry (``via: "/new"`` on the restore's stamp) is not a resume: no prior read, the kickoff, and
    its stamp untouched (no ``context_*`` keys), as before B5 took ``carried`` from the stamp."""
    token = rev.begin(harness_run=True)
    try:
        carry = {**_loaded_resume(tmp_path / "s"), "via": "/new"}
        del carry["context_dir"], carry["context_loaded"]
        read: list[str] = []
        source = _inject_opening(monkeypatch, token, prior=_prior(tmp_path / "s"), resume=carry, read=read)
        assert read == []
        ((text, origin),) = source.injected
        assert origin is None and "context_dir" not in carry and "context_loaded" not in carry
        assert rev.stamp_for(token)["aut_state_origin"] == "carried"
    finally:
        rev.release(token)


def test_a_fresh_start_gets_the_kickoff_and_records_fresh(monkeypatch: pytest.MonkeyPatch, data_home: Path) -> None:
    token = rev.begin(harness_run=True)
    try:
        source = _inject_opening(monkeypatch, token, prior=None, resume=None)
        ((_, origin),) = source.injected
        assert origin is None
        assert rev.stamp_for(token)["aut_state_origin"] == "fresh"
    finally:
        rev.release(token)


def test_a_resume_whose_session_is_missing_records_no_context(
    monkeypatch: pytest.MonkeyPatch, data_home: Path, tmp_path: Path
) -> None:
    token = rev.begin(harness_run=True)
    try:
        resume = _loaded_resume(tmp_path / "s")
        _inject_opening(monkeypatch, token, prior=None, resume=resume)
        assert resume["context_loaded"] is False and resume["context_dir"] is None
        assert rev.stamp_for(token)["aut_state_origin"] is None
    finally:
        rev.release(token)


# ── the resume read hashes the bytes it parsed ───────────────────────────────────────────────────────────────────


def test_the_resume_read_hashes_the_exact_bytes_it_parsed(data_home: Path) -> None:
    session = data_home / "sim_reports" / "S_prior"
    session.mkdir(parents=True)
    raw = b'{"_format_version": "1.0", "session_id": "S_prior",   "llm_summary": "x"}'
    (session / "report.json").write_bytes(raw)
    report = read_resume_report_at(session)
    assert report is not None
    assert report.sha256 == hashlib.sha256(raw).hexdigest() and report.data["session_id"] == "S_prior"
    assert report.directory == session.resolve()


def test_a_one_byte_change_to_the_summary_changes_the_hash(data_home: Path) -> None:
    session = data_home / "sim_reports" / "S_prior"
    session.mkdir(parents=True)
    (session / "report.json").write_text('{"session_id": "S_prior", "llm_summary": "calm"}')
    before = read_resume_report_at(session)
    (session / "report.json").write_text('{"session_id": "S_prior", "llm_summary": "Calm"}')
    after = read_resume_report_at(session)
    assert before is not None and after is not None and before.sha256 != after.sha256


def test_a_report_that_is_not_an_object_loads_nothing(data_home: Path) -> None:
    session = data_home / "sim_reports" / "S_prior"
    session.mkdir(parents=True)
    (session / "report.json").write_text("[1, 2]")
    assert read_resume_report_at(session) is None


# ── the end digest ───────────────────────────────────────────────────────────────────────────────────────────────


def _sealed(record: Any, *, state_owed: bool = False) -> dict[str, Any]:
    record.bind_routers(llm=_SealableRouter())
    record.seal(finish_reason="completed", writers_alive=False, state_owed=state_owed, timeout_s=1.0)
    stamp: dict[str, Any] = record.stamp()
    return stamp


def test_owed_aut_state_unseals_the_run(harness_record: Any) -> None:
    stamp = _sealed(harness_record, state_owed=True)
    assert stamp["sealed"] is False
    assert any("aut_state_owed.json" in p for p in stamp["diagnostics"]["seal_problems"])


def test_the_end_digest_is_stamped_only_when_sealed(harness_record: Any, data_home: Path) -> None:
    harness_record.capture_end()
    assert harness_record.stamp()["end_stores_sha256"] is None  # not sealed yet
    assert _sealed(harness_record)["end_stores_sha256"] == stores_digest(data_home)


def test_an_unsealed_run_stamps_no_end_digest(harness_record: Any) -> None:
    harness_record.capture_end()
    assert _sealed(harness_record, state_owed=True)["end_stores_sha256"] is None


def test_no_end_digest_without_a_boot_digest(data_home: Path) -> None:
    token = rev.begin(harness_run=False)
    try:
        record = rev.lookup(token)
        record.capture_end()
        assert _sealed(record)["end_stores_sha256"] is None
    finally:
        rev.release(token)


def _seal_run_for_real(monkeypatch: pytest.MonkeyPatch, data_home: Path, token: int, record: Any) -> Path:
    """``sim_teardown.seal_run`` with the real ``save_report`` into the data home's ``sim_reports``; the telemetry
    writer is replaced by one that writes a file, so the end digest's position between the two writes shows."""
    from maxim.simulation import bio_telemetry, sim_teardown
    from maxim.simulation.report import RUN_EVIDENCE_TOKEN_KEY, SimulationReport

    class _Telemetry:
        def save(self, session_dir: Path) -> Path:
            path = Path(session_dir) / "bio_telemetry.jsonl"
            path.write_text('{"event": "last"}\n')
            return path

    monkeypatch.setattr(bio_telemetry, "BioTelemetryCollector", _Telemetry)
    monkeypatch.setattr(sim_teardown, "current_stop", lambda: None)
    record.bind_routers(llm=_SealableRouter())
    tail = SimpleNamespace(
        stop=None,
        start_provenance={RUN_EVIDENCE_TOKEN_KEY: token},
        writers=None,
        aut_thread=None,
        dm_thread=None,
        # B4 prereq 4 (#2009): the fields the semantic_components and aut_turn stamps read
        session_id="S_end",
        adopted=None,
        aut_memory_hub=None,
        aut_imagination_trigger=None,
        bridge=None,
    )
    report = SimulationReport(session_id="S_end", goal="g", mode="narrator")
    reports = data_home / "sim_reports"
    sim_teardown.seal_run(tail, report, str(reports), "completed")
    return reports / "S_end"


def test_seal_run_takes_the_end_digest_after_the_telemetry_and_before_the_report(
    monkeypatch: pytest.MonkeyPatch, data_home: Path
) -> None:
    token = rev.begin(harness_run=True)
    try:
        session = _seal_run_for_real(monkeypatch, data_home, token, rev.lookup(token))
        written = json.loads((session / "report.json").read_text())["provenance"]["run_evidence"]
        assert written["sealed"] is True
        # The home as the process leaves it (report.json excluded) is what the end digest bound: the telemetry is in.
        assert written["end_stores_sha256"] == stores_digest(data_home)
        assert (session / "bio_telemetry.jsonl").exists()
    finally:
        rev.release(token)


def test_seal_run_sees_the_owed_marker(monkeypatch: pytest.MonkeyPatch, data_home: Path) -> None:
    (data_home / "sim_reports" / "S_end").mkdir(parents=True)
    (data_home / "sim_reports" / "S_end" / "aut_state_owed.json").write_text("{}")
    token = rev.begin(harness_run=True)
    try:
        session = _seal_run_for_real(monkeypatch, data_home, token, rev.lookup(token))
        written = json.loads((session / "report.json").read_text())["provenance"]["run_evidence"]
        assert written["sealed"] is False and written["end_stores_sha256"] is None
    finally:
        rev.release(token)


# ── the two-run test: a sealed run's end digest is its copy's boot digest, after atexit ──────────────────────────

REPO = Path(__file__).resolve().parents[2]
_E2B_DRIVER = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from tests.unit._orch_harness import ARMS, run_arm
arm = sys.argv[3]
env = {**ARMS[arm].get("env", {}), "MAXIM_HARNESS_RUN_ID": "e2b-prior"}
run_arm(arm, Path(sys.argv[1]), real_routers=True, spec_overrides={"env": env})
"""


def _load_copy_home_for_resume() -> Any:
    """The B4 harness's own copy function, loaded by path the way ``tests/behavioral/test_exp37_harness_smoke.py``
    loads it, never a copy of it: a divergence between the two is what this test is for."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("b5_e2b_harness", REPO / "scripts" / "benchmark_cross_session.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["b5_e2b_harness"] = module
    spec.loader.exec_module(module)
    return module.copy_home_for_resume


# The narrator arm, and the generative arm a B4 row runs (its campaign runner and its own report directory).
@pytest.fixture(scope="module", params=["narrator", "generative"])
def sealed_prior(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, Any]]:
    """One composed run (a golden harness arm on real routers over a scripted backend) in its own process, so every
    ``atexit`` hook has run when it returns: its data home and its sealed stamp."""
    import subprocess
    import sys

    from tests._child_env import without_maxim_overrides

    work = tmp_path_factory.mktemp("e2b") / "work"
    work.mkdir()
    env = {
        **without_maxim_overrides(),  # the suite's isolation kept, every operator MAXIM_* override dropped
        "HOME": str(work.parent / "home"),
        "MAXIM_DATA_HOME": str(work / "data"),  # the restored env's home too, so the atexit writes land in it
        "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)]),
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _E2B_DRIVER, str(work), str(REPO), request.param],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        cwd=str(work),
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    (report,) = list((work / "data" / "sim_reports").glob("*/report.json"))
    stamp = json.loads(report.read_text())["provenance"]["run_evidence"]
    return work / "data", stamp


@pytest.mark.timeout(360)
def test_a_sealed_runs_end_digest_is_its_copys_boot_digest_after_atexit(
    sealed_prior: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    home, stamp = sealed_prior
    assert stamp["sealed"] is True, stamp["diagnostics"].get("seal_problems")
    assert stamp["aut_state_origin"] == "fresh"
    assert stamp["end_stores_sha256"] is not None
    # Nothing wrote into the home after the end digest, the process's atexit hooks included.
    assert stores_digest(home) == stamp["end_stores_sha256"]
    copy_digest = _load_copy_home_for_resume()(home, tmp_path / "c_home", digest=True)
    assert copy_digest == stamp["end_stores_sha256"]  # what C's boot digest reads, before C writes anything


@pytest.mark.timeout(360)
def test_a_one_byte_change_in_the_copied_session_breaks_the_chain(
    sealed_prior: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    home, stamp = sealed_prior
    c_home = tmp_path / "c_home"
    _load_copy_home_for_resume()(home, c_home, digest=True)
    (session,) = [p.parent for p in (c_home / "sim_reports").glob("*/report.json")]
    actions = session / "actions.jsonl"
    data = bytearray(actions.read_bytes())
    data[-2] ^= 1
    actions.write_bytes(bytes(data))
    assert stores_digest(c_home) != stamp["end_stores_sha256"]


@pytest.mark.timeout(360)
def test_a_change_to_the_copied_report_changes_the_resume_hash_not_the_digest(
    sealed_prior: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, stamp = sealed_prior
    c_home = tmp_path / "c_home"
    _load_copy_home_for_resume()(home, c_home, digest=True)
    (report,) = list((c_home / "sim_reports").glob("*/report.json"))
    monkeypatch.setenv("MAXIM_DATA_HOME", str(c_home))
    before = read_resume_report_at(report.parent)
    body = json.loads(report.read_text())
    body["llm_summary"] = (body.get("llm_summary") or "") + "!"
    report.write_text(json.dumps(body))
    after = read_resume_report_at(report.parent)
    assert before is not None and after is not None and before.sha256 != after.sha256
    assert stores_digest(c_home) == stamp["end_stores_sha256"]  # report.json is bound by its hash, not the digest


# ── the dry boot: the B4 row's argv through the real CLI into an empty home ─────────────────────────────────────

_DRY_BOOT_DRIVER = """
import json, os, sys
import maxim.simulation.run_evidence as rev
from maxim.utils.paths import data_home
from maxim.utils.store_digest import stores_entries


class _Stop(BaseException):
    pass


def _capture(self):
    root = data_home()
    files = sorted(
        os.path.relpath(os.path.join(d, f), root)
        for d, dirs, names in os.walk(root)
        for f in names + [x for x in dirs if os.path.islink(os.path.join(d, x))]
    )
    model_file = os.path.join(root, "util", "active_llm_model.solo.txt")
    model = open(model_file).read() if os.path.exists(model_file) else None
    print(
        "DRYBOOT " + json.dumps({"entries": [e[1] for e in stores_entries(root)], "files": files, "model": model}),
        flush=True,
    )
    raise _Stop


rev.RunEvidence.capture_boot = _capture
from maxim import cli

try:
    cli.main(sys.argv[1:])
except _Stop:
    sys.exit(0)
sys.exit("the run never reached its boot digest")
"""
# The B4 row's argv (scripts/benchmark_cross_session.py::_run_b4_row), with a model the registry knows.
_B4_ARGV = (
    "--sim",
    "escape a dungeon with a sleeping guard",
    "--embodiment",
    "bodies/infant_humanoid",
    "--interactive",
    "false",
    "--sim-max-turns",
    "3",
    "--language-model",
    "qwen2-7b-instruct",
)
# What the CLI writes into the data home before the boot digest, from the launch's own argv. Pinned, so a new
# pre-boot write shows here first.
CLI_PRE_BOOT_WRITES = ["last_runs.json", "util/active_llm_model.solo.txt"]


def _dry_boot(tmp_path: Path, data: Path, *extra: str) -> dict[str, Any]:
    import subprocess
    import sys

    from tests._child_env import isolation_env

    env = {
        **isolation_env(),
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "MAXIM_DATA_HOME": str(data),
        "MAXIM_HARNESS_RUN_ID": "dry-boot",
        "MAXIM_ROLE": "solo",  # the B4 launch's pinned overrides (scripts/_b4_launch.py::PINNED_OVERRIDES)
        "HF_HUB_OFFLINE": "1",
        "MAXIM_OFFLINE": "1",
        "HF_HOME": str(tmp_path / "hf"),
        "PYTHONPATH": str(REPO / "src"),
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _DRY_BOOT_DRIVER, *_B4_ARGV, *extra],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        cwd=str(tmp_path),
        stdin=subprocess.DEVNULL,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("DRYBOOT ")]
    assert proc.returncode == 0 and lines, (proc.stdout[-2000:], proc.stderr[-4000:])
    out: dict[str, Any] = json.loads(lines[-1].removeprefix("DRYBOOT "))
    return out


@pytest.mark.timeout(400)
def test_the_dry_boot_finds_only_the_clis_own_writes_and_reads_fresh(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    first = _dry_boot(tmp_path, data)
    assert first["files"] == CLI_PRE_BOOT_WRITES
    assert first["entries"] == []  # both are excluded by exact path, so an A row's home reads "fresh"
    # The model file the run reads is the argv's --language-model, written by the CLI (shown, not asserted: the
    # exclusion's reason is that the launch spec's pinned argv slot binds it).
    assert first["model"].strip() == _B4_ARGV[_B4_ARGV.index("--language-model") + 1]
    # A resumed row (C) rewrites both from its own argv before its boot digest: still nothing outside the exclusions.
    # Its prior session exists, as a real row C's home holds it: --resume-sim refuses an unknown session (#932).
    prior = data / "sim_reports" / "S_prior"
    prior.mkdir(parents=True)
    (prior / "report.json").write_text('{"_format_version": "1.0", "session_id": "S_prior"}')
    resumed = _dry_boot(tmp_path, data, "--resume-sim", "S_prior")
    # The prior's report is in the home, digest-excluded (store_digest: read into a prompt, bound by its own hash).
    assert resumed["files"] == sorted([*CLI_PRE_BOOT_WRITES, "sim_reports/S_prior/report.json"])
    assert resumed["entries"] == []


def test_no_aut_file_tool_reaches_the_data_homes_root(data_home: Path, tmp_path: Path) -> None:
    """``last_runs.json``'s exclusion holds only if no AUT file tool can read it: their containment is the sandbox and
    the run's ``sim_sandbox/<run>`` directory (``orchestrator`` passes both as ``allowed_dirs_override``), or the cwd
    without a sandbox; never the data home's root. (The code-execution tools are the tool channel the fence closes.)"""
    from maxim.simulation.orchestrator import _prepare_sim_workspace
    from maxim.tools.base import contained_path
    from maxim.utils.filesystem_policy import get_mode_filesystem_config

    (data_home / "last_runs.json").write_text("{}")
    _, sim_tmpdir, _ = _prepare_sim_workspace()
    assert str(sim_tmpdir).startswith(str(data_home))  # the run's own directory IS under the data home
    sandbox_root = tmp_path / "sandbox"
    sandbox_root.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    for allowed in (
        [str(sandbox_root), str(sim_tmpdir)],
        get_mode_filesystem_config("active", str(cwd)).allowed_dirs,
    ):
        for path in (data_home / "last_runs.json", Path(sim_tmpdir) / ".." / ".." / "last_runs.json"):
            assert contained_path(str(path), allowed) is None, (path, allowed)


def test_an_empty_report_keeps_its_directory_stamp_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch, data_home: Path, tmp_path: Path
) -> None:
    """#1003's stamp, as before B5: an empty report resolved its directory, but nothing loaded."""
    token = rev.begin(harness_run=True)
    try:
        resume = _loaded_resume(tmp_path / "s")
        empty = ResumeReport({}, tmp_path / "s", hashlib.sha256(b"{}").hexdigest())
        source = _inject_opening(monkeypatch, token, prior=empty, resume=resume)
        assert resume["context_dir"] == str(tmp_path / "s") and resume["context_loaded"] is False
        ((_, origin),) = source.injected  # the kickoff, as a fresh start
        assert origin is None
        assert rev.stamp_for(token)["aut_state_origin"] is None
    finally:
        rev.release(token)


def test_an_end_digest_that_raises_leaves_it_none_and_the_report_is_written(
    monkeypatch: pytest.MonkeyPatch, data_home: Path
) -> None:
    token = rev.begin(harness_run=True)
    try:
        record = rev.lookup(token)

        def boom() -> None:
            raise ValueError("not a path this platform can compare")

        monkeypatch.setattr(record, "capture_end", boom)
        session = _seal_run_for_real(monkeypatch, data_home, token, record)
        written = json.loads((session / "report.json").read_text())["provenance"]["run_evidence"]
        assert written["sealed"] is True and written["end_stores_sha256"] is None
    finally:
        rev.release(token)
