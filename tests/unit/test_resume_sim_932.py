"""#932 (release gate 1.4.0, item ``932.resume-sim``): ``--resume-sim`` finds its session through
``utils/paths.py::resolve_run_dir``, an unknown session is an error, and the lookup creates no directory.

Owner decisions (2026-12-23): a prefix that matches exactly one session is still accepted (the rule
``maxim.load.session`` already follows; several matches is an error that lists them), and an unknown session is
refused at the run's entry for every caller, before any model is built (the CLI prints it and exits 1).

Before #932 the AUT's store restore and the narrator's resume prompt each resolved the name on their own: the
restore by the exact name, the prompt by the exact name then the newest prefix match. An unknown session logged a
warning and the run started fresh, and both lookups created ``<data home>/sim_reports/`` as a side effect.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class _Store:
    def __init__(self) -> None:
        self.loaded: list[str] = []

    def load(self, path: str, **_kw: Any) -> None:  # the NAc restore passes apply_decay=False
        self.loaded.append(path)

    def __len__(self) -> int:  # the restore's log line counts the hippocampus's memories
        return len(self.loaded)

    _links: dict[str, list[Any]] = {}  # the restore's log line counts the NAc's links


def _session(home: Path, name: str, *stores: str) -> Path:
    d = home / "sim_reports" / name
    d.mkdir(parents=True)
    (d / "report.json").write_text(json.dumps({"_format_version": "1.0", "turns": 3, "total_actions": 2}))
    for store in stores:
        (d / f"aut_{store}.json").write_text("{}")
    return d


def _restore(session: str) -> dict[str, Any] | None:
    from maxim.simulation.sim_aut_build import _restore_aut_from_session

    return _restore_aut_from_session(
        session, persistent_agent=None, aut_hippocampus=_Store(), aut_nac=_Store(), aut_memory_hub=None
    )


def test_the_restore_and_the_prompt_read_one_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A unique prefix names one session for both readers: the stores and the prompt come from the same directory,
    so the resume stamp can load (before, the restore looked for the exact name and found nothing)."""
    from maxim.simulation.report import resume_stamp
    from maxim.simulation.sim_types import read_resume_report_at

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    full = _session(tmp_path, "20260929_120000_full", "hippocampus", "nac")
    record = _restore("20260929_120000")
    assert record is not None
    report = read_resume_report_at(record["state_dir"])  # the prompt reads the restore's directory
    assert report is not None
    assert record["state_dir"] == str(full.resolve()) == str(report.directory)
    record.update(context_dir=str(report.directory), context_loaded=bool(report.data))
    assert record["stores"]["hippocampus"] == "loaded"
    assert resume_stamp(record)["resume_loaded"] is True


def test_a_prefix_of_several_sessions_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Several sessions share the prefix: the lookup refuses and lists them (before, the newest won silently)."""
    from maxim.exceptions import RunDirAmbiguous

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    _session(tmp_path, "20260929_120000")
    _session(tmp_path, "20260929_120001")
    raised: BaseException | None = None
    try:
        _restore("2026092")
    except RunDirAmbiguous as exc:
        raised = exc
    assert raised is not None, "a prefix of two sessions resolved to one of them"
    assert "20260929_120000" in str(raised) and "20260929_120001" in str(raised)


def test_the_lookup_creates_no_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolving a session that is not there leaves the data home as it was: no ``sim_reports/``."""
    from maxim.exceptions import RunDirNotFound

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    try:
        _restore("no_such_session_932")
    except RunDirNotFound:
        pass
    assert not (tmp_path / "sim_reports").exists(), "looking a session up created sim_reports/"


def test_load_session_creates_no_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``maxim.load.session`` shares the lookup, so an unknown ID leaves the data home as it was too (before, its prefix
    search went through the creating accessor ``sim_reports()``)."""
    from maxim.session import Session

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    try:
        Session.from_disk("no_such_session_932")
    except FileNotFoundError:
        pass
    assert not (tmp_path / "sim_reports").exists(), "maxim.load.session created sim_reports/"


def test_a_folder_that_is_not_a_session_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A same-named folder in the working directory (``--resume-sim src`` from a checkout) holds no session: refused,
    never resumed as an empty session that starts fresh in silence."""
    from maxim.exceptions import RunDirNotFound

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    (tmp_path / "src").mkdir()
    monkeypatch.chdir(tmp_path)
    raised: BaseException | None = None
    try:
        _restore("src")
    except RunDirNotFound as exc:
        raised = exc
    assert raised is not None, "a folder that is not a session was resumed"


def test_the_lookup_creates_no_data_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Before anything made the data home, looking a session up leaves it unmade."""
    from maxim.exceptions import RunDirNotFound
    from maxim.utils import paths

    home = tmp_path / "not_made_yet"
    monkeypatch.setenv("MAXIM_DATA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    paths._reset_caches()
    try:
        _restore("no_such_session_932")
    except RunDirNotFound:
        pass
    finally:
        paths._reset_caches()
    assert not home.exists(), "looking a session up created the data home"


def test_a_prefix_skips_a_folder_that_is_not_a_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A prefix matches only sessions: an empty folder under ``sim_reports/`` sharing it neither wins nor makes the
    prefix ambiguous."""
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sim_reports" / "20260929_000000_empty").mkdir(parents=True)
    real = _session(tmp_path, "20260929_120000", "hippocampus")
    record = _restore("20260929")
    assert record is not None and record["state_dir"] == str(real.resolve())


def test_the_restore_refuses_an_unknown_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A direct caller of the restore gets the error too, naming what was searched (before: every store ``absent``,
    which a resume stamp reads as never written)."""
    from maxim.exceptions import RunDirNotFound

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    raised: BaseException | None = None
    try:
        _restore("no_such_session_932")
    except RunDirNotFound as exc:
        raised = exc
    assert raised is not None, "the restore stamped an unknown session instead of refusing it"
    assert "no_such_session_932" in str(raised)


def test_the_cli_refuses_an_unknown_resume_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``maxim --sim agent --resume-sim <unknown>`` exits 1 with the error before any sim path runs."""
    from maxim.cli import _validate_sim_only_flags

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    args = SimpleNamespace(sim="agent", resume_sim="no_such_session_932")
    code: object = None
    try:
        _validate_sim_only_flags(args)
    except SystemExit as exc:
        code = exc.code
    assert code == 1, "the CLI let an unknown --resume-sim through"
    out = capsys.readouterr().out
    assert "--resume-sim" in out and "no_such_session_932" in out


@pytest.mark.parametrize("sim", ["heist_v1.yaml", "benchmark", "interactive"])
def test_the_cli_refuses_resume_sim_on_a_sim_that_drops_it(
    sim: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A scenario YAML, ``benchmark`` and ``interactive`` never pass ``--resume-sim`` to a run: before, the flag was
    dropped in silence and the sim started fresh. The session exists, so only the dropped flag is refused."""
    from maxim.cli import _validate_sim_only_flags

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _session(tmp_path, "S_real")
    code: object = None
    try:
        _validate_sim_only_flags(SimpleNamespace(sim=sim, resume_sim="S_real"))
    except SystemExit as exc:
        code = exc.code
    assert code == 1, f"--sim {sim} dropped --resume-sim in silence"
    assert "--resume-sim is not used by" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "handler"),
    [
        (["--list-models"], "maxim.cli._handle_list_models"),
        (["--foundry", "fantasy weapons"], "maxim.cli._handle_foundry"),
        (["--generate-simulation", "a heist"], "maxim.cli._handle_generate_simulation"),
        (["--benchmark", "tier1", "--models", "m"], "maxim.simulation.benchmark.BenchmarkRunner"),
    ],
)
def test_an_early_dispatch_refuses_resume_sim(
    argv: list[str], handler: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The commands ``_main_impl`` dispatches before the sim path took ``--resume-sim`` and dropped it in silence: now
    the sim-only flags are refused before every dispatch. Through the real ``_main_guarded``, the handler stubbed to
    fail if it is reached."""
    from maxim import cli

    def reached(*_a: Any, **_k: Any) -> Any:
        raise AssertionError(f"{argv[0]} ran and dropped --resume-sim")

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _session(tmp_path, "S_real")
    monkeypatch.setattr(handler, reached)
    code: object = None
    try:
        code = cli._main_guarded([*argv, "--resume-sim", "S_real"])
    except SystemExit as exc:
        code = exc.code
    assert code == 1, f"{argv[0]} with --resume-sim exited {code!r}"
    assert "--resume-sim requires --sim" in capsys.readouterr().out


def test_an_early_dispatch_refuses_goal_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The move covers every sim-only flag, not only ``--resume-sim``: ``--foundry`` with ``--goal`` is refused too."""
    from maxim import cli

    def reached(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("--foundry ran and dropped --goal")

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("maxim.cli._handle_foundry", reached)
    code: object = None
    try:
        code = cli._main_guarded(["--foundry", "fantasy weapons", "--goal", "g"])
    except SystemExit as exc:
        code = exc.code
    assert code == 1, f"--foundry with --goal exited {code!r}"
    assert "--goal / --sim-goal requires" in capsys.readouterr().out


@pytest.mark.parametrize("sim", ["continue the task", "agent"])
def test_the_goal_paths_still_take_resume_sim(
    sim: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The two paths that pass ``--resume-sim`` to the orchestrator accept a session that resolves."""
    from maxim.cli import _validate_sim_only_flags

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    _session(tmp_path, "S_real")
    code: object = None
    try:
        _validate_sim_only_flags(SimpleNamespace(sim=sim, resume_sim="S_real"))
    except SystemExit as exc:
        code = exc.code
    assert code is None, f"--sim {sim} refused a session that resolves (exit {code!r})"
    assert "Error" not in capsys.readouterr().out


@pytest.mark.timeout(300)
def test_an_unknown_session_is_refused_before_any_model_is_built(tmp_path: Path) -> None:
    """The run's entry refuses an unknown session for every caller (the API, curriculum stages, Roy's
    ``from_priming`` arm), before ``_build_run_llms``: before, it warned and started fresh."""
    from maxim.exceptions import RunDirNotFound
    from maxim.simulation import orchestrator as orch
    from tests.unit._orch_harness import run_arm

    def built(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the run built its models for a resume session that does not exist")

    with pytest.raises(RunDirNotFound, match="no_such_session_932"):
        run_arm(
            "narrator",
            tmp_path,
            spec_overrides={"kwargs": {"resume_session": "no_such_session_932"}},
            extra_patches=((orch, "_build_run_llms", built),),
        )


class _StubReport:
    def __init__(self, code: int) -> None:
        self.code = code

    def summary_table(self) -> str:
        return "stub table"

    def exit_code(self) -> int:
        return self.code


def _stub_runner(seen: dict[str, Any], code: int) -> type:
    class _Runner:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

        def run(self) -> _StubReport:
            return _StubReport(code)

        def save_report(self, report: _StubReport) -> str:
            seen["saved"] = report
            return "stub_dir"

    return _Runner


def _exit_code(argv: list[str]) -> object:
    from maxim import cli

    try:
        return cli._main_guarded(argv)
    except SystemExit as exc:
        return exc.code


@pytest.mark.parametrize(
    ("tier", "suite"),
    [
        ("tier2", "scenarios/benchmarks/biosystem_suite.yaml"),
        ("no_such_tier", "scenarios/benchmarks/cognitive_suite.yaml"),
    ],
)
def test_the_moved_benchmark_run_still_runs(
    tier: str, suite: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``cli._run_top_level_benchmark`` (the ``--benchmark`` block moved verbatim out of ``_main_impl``) still splits
    ``--models``, picks the tier's default suite, saves the report, writes the paper on ``--write-paper`` and exits
    with the report's own code. Through the real ``_main_guarded``, the runner stubbed."""
    seen: dict[str, Any] = {}
    papers: list[str] = []
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("maxim.simulation.benchmark.BenchmarkRunner", _stub_runner(seen, 2))
    monkeypatch.setattr("maxim.cli._write_benchmark_paper", lambda _r, _rep, d: papers.append(d))
    code = _exit_code(["--benchmark", tier, "--models", "m1, ,m2", "--write-paper"])
    assert code == 2, f"--benchmark exited {code!r}, not the report's own code"
    assert seen["models"] == ["m1", "m2"]
    assert seen["suite_path"] == suite
    assert papers == ["stub_dir"]
    assert "Report saved: stub_dir" in capsys.readouterr().out


def test_the_moved_benchmark_run_needs_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without ``--models`` the moved ``--benchmark`` run refuses with exit 1 before any runner is built."""

    def built(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a runner was built without --models")

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("maxim.simulation.benchmark.BenchmarkRunner", built)
    assert _exit_code(["--benchmark", "tier1"]) == 1
    assert "--models is required for --benchmark" in capsys.readouterr().out


def test_a_session_with_no_report_gives_no_resume_report(tmp_path: Path) -> None:
    """``read_resume_report_at`` reads only the directory it is handed: one with no ``report.json`` gives ``None``."""
    from maxim.simulation.sim_types import read_resume_report_at

    assert read_resume_report_at(tmp_path) is None
