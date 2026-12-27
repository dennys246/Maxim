"""``--dm`` runs only where a DM campaign runs, and ``--sim`` with a command that runs instead of it is refused.

Silent drops in ``cli._main_impl``, found during #932 and its review round:

* the goal-string path ran first, ignored ``--dm`` and exited, so the branch that handled ``--dm`` with a goal
  string was never reached and ``maxim --sim "<goal>" --dm`` ran a plain sim. ``--dm`` was ignored on every other
  ``--sim`` too, and a goal that selects no builtin arc would have fallen back to the ``memory_recall`` arc;
* the commands that run instead of the sim (``--list-models``, ``--delete-model``, ``--clear-memory``,
  ``--foundry``, ``--generate-simulation``, ``--benchmark``, ``--audit-architecture``, and the saved-run flags
  ``--show-last``/``--clear-last``/``--last``) ran, and a ``--sim`` given with one never did.

Driven through the real ``cli.main`` with the orchestrator and each command's handler stubbed.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from typing import Any

import pytest

from maxim import cli

ARC_GOAL = "memory recall"  # selects the builtin memory_recall arc
NO_ARC_GOAL = "walk the quiet corridor and note what changes"  # selects no builtin arc
REPO = Path(__file__).resolve().parents[2]


class _Started(Exception):
    pass


def _exit_code(argv: list[str]) -> object:
    try:
        return cli.main(argv)
    except SystemExit as exc:
        return exc.code


@pytest.fixture
def started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The orchestrator's entry stubbed to record its kwargs and stop; the data home kept in this test's tmp."""
    import maxim.simulation.orchestrator as orch

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    seen: dict[str, Any] = {}

    def fake_start(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Started

    monkeypatch.setattr(orch, "start_simulation_mode", fake_start)
    return seen


# ── --dm ───────────────────────────────────────────────────────────────────────


def test_dm_with_a_goal_runs_the_generative_dm_campaign(started: dict[str, Any]) -> None:
    """``--dm`` with a goal that selects a builtin arc reaches the orchestrator as ``mode="dm"`` with the campaign
    runner on."""
    with pytest.raises(_Started):
        cli.main(["--sim", ARC_GOAL, "--dm", "--interactive", "false", "--sandbox", "tmpdir"])
    assert started["goal"] == ARC_GOAL
    assert started["mode"] == "dm", f"--dm ran mode={started['mode']!r}"
    assert started["generative"] is True


def test_dm_with_a_goal_keeps_the_goal_paths_options(tmp_path: Path, started: dict[str, Any]) -> None:
    """The DM run is the goal sim's own call, so the options that call takes still arrive: here ``--resume-sim``
    and the turn cap, which the old, unreachable ``--dm`` branch never passed."""
    session = tmp_path / "data" / "sim_reports" / "S1"
    session.mkdir(parents=True)
    (session / "report.json").write_text("{}")
    with pytest.raises(_Started):
        cli.main(
            [
                *("--sim", ARC_GOAL, "--dm", "--resume-sim", "S1", "--sim-max-turns", "7"),
                *("--interactive", "false", "--sandbox", "tmpdir"),
            ]
        )
    assert (started["mode"], started["resume_session"], started["max_turns"]) == ("dm", "S1", 7)


def test_a_goal_without_dm_is_unchanged(started: dict[str, Any]) -> None:
    """Without ``--dm`` the goal sim keeps its default mode, and a goal that selects no arc runs without the
    campaign runner."""
    with pytest.raises(_Started):
        cli.main(["--sim", NO_ARC_GOAL, "--interactive", "false", "--sandbox", "tmpdir"])
    assert started["mode"] == "generative"
    assert started["generative"] is False


def test_dm_with_a_goal_that_selects_no_arc_is_refused(
    started: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """A goal that selects no builtin arc would run the ``memory_recall`` arc labelled ``dm``: refused, naming the
    arcs (owner decision)."""
    assert _exit_code(["--sim", NO_ARC_GOAL, "--dm", "--interactive", "false"]) == 1
    out = capsys.readouterr().out
    assert "selects no builtin arc" in out and "memory_recall" in out
    assert started == {}


@pytest.mark.parametrize(
    "sim_argv",
    [["--sim", "agent"], ["--sim", "interactive"], ["--sim", "benchmark"], []],
    ids=["agent", "interactive", "benchmark", "no-sim"],
)
def test_dm_where_no_dm_campaign_runs_is_refused(
    sim_argv: list[str], started: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """``--dm`` on a sim that never reads it, or with no sim at all, was ignored in silence: now exit 1."""
    assert _exit_code([*sim_argv, "--dm", "--interactive", "false"]) == 1
    assert "--dm" in capsys.readouterr().out
    assert started == {}


def test_dm_with_a_yaml_that_is_not_a_campaign_is_refused(
    tmp_path: Path, started: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    scenario = tmp_path / "plain.yaml"
    scenario.write_text("name: plain\nturns: []\n")
    assert _exit_code(["--sim", str(scenario), "--dm", "--interactive", "false"]) == 1
    assert "is not a DM campaign" in capsys.readouterr().out
    assert started == {}


def test_dm_with_a_dm_campaign_yaml_is_accepted(tmp_path: Path) -> None:
    """``--dm`` is redundant with a DM-campaign YAML (auto-detected) and stays accepted."""
    campaign = tmp_path / "tiny_campaign.yaml"
    campaign.write_text("campaign:\n  name: tiny\nencounters: []\n")
    cli._refuse_dropped_dm(cli._build_parser().parse_args(["--sim", str(campaign), "--dm"]))


def test_dm_with_a_missing_yaml_is_left_to_the_sim_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A YAML path that does not exist fails on the sim path, as it does without ``--dm``: not refused here."""
    cli._refuse_dropped_dm(cli._build_parser().parse_args(["--sim", str(tmp_path / "missing.yaml"), "--dm"]))
    assert "is not a DM campaign" not in capsys.readouterr().out


def test_dm_with_research_is_refused_with_exit_2(started: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """The research protocol (llm-primary) runs its own sim call and would drop ``--dm``: refused with its other
    dropped options (``CliOptionsRefused``, exit 2), and nothing starts."""
    warned: list[str] = []
    monkeypatch.setattr("maxim.utils.logging.user_warn", lambda msg, **_k: warned.append(msg))
    assert _exit_code(["--sim", ARC_GOAL, "--research", "--dm", "--interactive", "false"]) == 2
    assert any("CliOptionsRefused" in w and "--dm" in w for w in warned), warned
    assert started == {}


# ── --sim with a command that runs instead of it ──────────────────────────────────


@pytest.mark.parametrize(
    ("argv", "handler"),
    [
        (["--list-models"], "maxim.cli._handle_list_models"),
        (["--delete-model", "some-model"], "maxim.cli._handle_delete_model"),
        (["--clear-memory"], "maxim.cli._handle_clear_memory"),
        (["--clear-memory", ""], "maxim.cli._handle_clear_memory"),
        (["--foundry", "fantasy weapons"], "maxim.cli._handle_foundry"),
        (["--generate-simulation", "a heist"], "maxim.cli._handle_generate_simulation"),
        (["--generate-simulation", ""], "maxim.cli._handle_generate_simulation"),
        (["--benchmark", "tier1", "--models", "m"], "maxim.cli._run_top_level_benchmark"),
        (["--benchmark", "", "--models", "m"], "maxim.cli._run_top_level_benchmark"),
        (["--audit-architecture"], "maxim.utils.audit.audit_architecture"),
    ],
)
def test_sim_with_an_early_command_is_refused(
    argv: list[str],
    handler: str,
    started: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each command used to run and drop the ``--sim`` given with it (an empty value too, where its dispatch reads
    ``is not None``): now the CLI exits 1 before either runs."""

    def reached(*_a: Any, **_k: Any) -> Any:
        raise AssertionError(f"{argv[0]} ran and dropped --sim")

    monkeypatch.setattr(handler, reached)
    code = _exit_code([*argv, "--sim", ARC_GOAL, "--interactive", "false"])
    assert code == 1, f"{argv[0]} with --sim exited {code!r}"
    assert f"--sim cannot be combined with {argv[0]}" in capsys.readouterr().out
    assert started == {}


@pytest.mark.parametrize("flag", ["--show-last", "--clear-last", "--last"])
def test_sim_with_a_saved_run_flag_is_refused(
    flag: str, started: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The saved-run flags are read from the raw argv before parsing and return (or replace the argv) at once."""
    for name in ("format_all_runs", "clear_last_run", "load_last_run"):
        monkeypatch.setattr(
            f"maxim.utils.last_run.{name}", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError(name))
        )
    assert _exit_code([flag, "--sim", ARC_GOAL]) == 1
    assert f"--sim cannot be combined with {flag}" in capsys.readouterr().out
    assert started == {}


def test_a_sim_option_is_not_mistaken_for_sim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only ``--sim`` itself (or ``--sim=...``) counts: ``--sim-max-turns`` next to ``--show-last`` is not refused."""
    monkeypatch.setattr("maxim.utils.last_run.format_all_runs", lambda: "no runs")
    assert _exit_code(["--show-last", "--sim-max-turns", "3"]) == 0


def test_the_refusal_and_the_dispatch_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    """For every value an early command can take, the refusal fires exactly when ``_dispatch_early_commands`` would
    run the command: they read one test (``_early_command_given``)."""
    ran: list[str] = []
    for name in (
        "_handle_list_models",
        "_handle_delete_model",
        "_handle_clear_memory",
        "_handle_foundry",
        "_handle_generate_simulation",
        "_run_top_level_benchmark",
    ):
        monkeypatch.setattr(f"maxim.cli.{name}", lambda *_a, _n=name, **_k: ran.append(_n) or 0)
    monkeypatch.setattr("maxim.cli._handle_clear_cache", lambda _args: None)
    monkeypatch.setattr("maxim.cli._require_valid_model_config", lambda: None)
    monkeypatch.setattr("maxim.cli._apply_sim_report_flags", lambda _args: None)
    monkeypatch.setattr("maxim.models.download.arm_download_decline_memory", lambda: None)
    cases = [
        [],
        ["--list-models"],
        ["--delete-model", ""],
        ["--delete-model", "m"],
        ["--clear-memory"],
        ["--clear-memory", ""],
        ["--foundry", ""],
        ["--foundry", "t"],
        ["--generate-simulation", ""],
        ["--generate-simulation", "x"],
        ["--benchmark"],
        ["--benchmark", ""],
    ]
    parser = cli._build_parser()
    for argv in cases:
        ran.clear()
        cli._dispatch_early_commands(parser.parse_args(argv), argv)
        args = parser.parse_args([*argv, "--sim", ARC_GOAL])
        refused = False
        try:
            cli._refuse_sim_with_early_command(args)
        except SystemExit:
            refused = True
        assert refused == bool(ran), f"{argv}: dispatch ran {ran}, refusal {'fired' if refused else 'did not fire'}"


def test_every_dispatched_command_is_in_the_table() -> None:
    """Every branch of ``_dispatch_early_commands`` tests its command with ``_early_command_given`` (no raw
    ``getattr``/``args.<dest>`` test, which would slip past the refusal), every dest it tests is in
    ``_EARLY_COMMANDS``, and every row names a real parser option. Not covered: an early return added to
    ``_main_impl`` outside the helper."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(cli._dispatch_early_commands)))
    dispatched = {
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "_early_command_given"
        and isinstance(node.args[1], ast.Constant)
    }
    table = {dest for dest, _flag, _given in cli._EARLY_COMMANDS}
    assert dispatched == table - {"audit_architecture"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        for inner in ast.walk(node.test):
            raw_getattr = isinstance(inner, ast.Call) and getattr(inner.func, "id", None) == "getattr"
            raw_attr = isinstance(inner, ast.Attribute) and getattr(inner.value, "id", None) == "args"
            assert not (raw_getattr or raw_attr), f"a dispatch branch tests args itself: {ast.unparse(node.test)}"
    flags = {a.dest: a.option_strings for a in cli._build_parser()._actions if a.option_strings}
    for dest, flag, _given in cli._EARLY_COMMANDS:
        assert flag in flags.get(dest, []), f"{flag} is not the flag of dest {dest!r}"


@pytest.mark.parametrize(
    "extra",
    [["--generate-simulation", ""], ["--clear-memory", ""], ["--benchmark", ""], ["--sim", ""]],
    ids=["generate-simulation", "clear-memory", "benchmark", "sim"],
)
def test_a_launch_grant_is_refused_with_an_empty_command_value(extra: list[str]) -> None:
    """The launch-grant refusals read the dispatch's own test (``_given_run_flags``): an empty value the dispatch
    runs is not one they miss."""
    argv = ["--mode", "agentic", "--operational-mode", "active", *extra]
    assert cli._validate_operational_grant(cli._build_parser().parse_args(argv), argv) == 2


def test_an_early_command_alone_still_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``--sim`` an early command runs as before."""
    calls: list[str] = []
    monkeypatch.setattr("maxim.cli._handle_list_models", lambda: calls.append("listed") or 0)
    assert _exit_code(["--list-models"]) == 0
    assert calls == ["listed"]


# ── the arc refusal, at every path that turns the generative runner on ─────────────


def test_require_arc_for_goal() -> None:
    from maxim.exceptions import NoArcForGoal
    from maxim.simulation.arcs import BUILTIN_ARCS, require_arc_for_goal

    assert require_arc_for_goal(ARC_GOAL) is BUILTIN_ARCS["memory_recall"]
    with pytest.raises(NoArcForGoal) as info:
        require_arc_for_goal(NO_ARC_GOAL)
    assert info.value.goal == NO_ARC_GOAL and "memory_recall" in info.value.arcs
    assert "memory_recall" in info.value.fix_hint


def test_every_way_the_hint_names_selects_an_arc() -> None:
    """The hint must not send anyone to a different arc: each arc it lists, as the whole goal, selects THAT arc, and
    each keyword it lists selects some arc. (It used to say "name an arc in the goal", and an arc name inside a
    sentence keyword-matches another arc: "a story about cradle_pref_hearth" selects ``cradle_deceptive``.)"""
    from maxim.exceptions import NoArcForGoal
    from maxim.simulation.arcs import BUILTIN_ARCS, require_arc_for_goal, select_arc_for_goal

    with pytest.raises(NoArcForGoal) as info:
        require_arc_for_goal(NO_ARC_GOAL)
    refusal = info.value
    assert refusal.arcs and refusal.keywords
    assert "whole goal" in refusal.fix_hint and "name an arc in the goal" not in refusal.fix_hint.lower()
    for name in refusal.arcs:
        assert name in refusal.fix_hint
        assert select_arc_for_goal(name) is BUILTIN_ARCS[name]
    for keyword in refusal.keywords:
        assert keyword in refusal.fix_hint
        assert select_arc_for_goal(keyword) is not None, keyword


@pytest.mark.parametrize("how", ["pickle", "copy", "deepcopy"])
def test_no_arc_for_goal_round_trips(how: str) -> None:
    import copy
    import pickle

    from maxim.exceptions import NoArcForGoal

    error = NoArcForGoal(goal="g", arcs=("a", "b"), keywords=("k",))
    again = {"pickle": lambda e: pickle.loads(pickle.dumps(e)), "copy": copy.copy, "deepcopy": copy.deepcopy}[how](
        error
    )
    assert type(again) is NoArcForGoal and str(again) == str(error) and again.__dict__ == error.__dict__
    assert again.fix_hint == error.fix_hint and again.keywords == ("k",)


def test_the_runner_refuses_a_goal_with_no_arc_instead_of_running_memory_recall() -> None:
    """The root cause: ``run_generative_campaign`` with no arc, no arc YAML and no planner used to fall back to the
    ``memory_recall`` arc in silence. It now raises before the narrator is built."""
    from maxim.exceptions import NoArcForGoal
    from maxim.simulation.generative_runner import run_generative_campaign

    class _Untouched:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"the runner touched {name} before refusing")

    with pytest.raises(NoArcForGoal):
        run_generative_campaign(NO_ARC_GOAL, _Untouched(), _Untouched())


@pytest.fixture
def new_goal_seams(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``orchestrator._run_new_goal``'s neighbours stubbed: the prompt answers ``seams["goal"]``, the re-entry records
    its kwargs."""
    from maxim.simulation import orchestrator as orch

    seams: dict[str, Any] = {"goal": "", "started": None, "status": []}
    monkeypatch.setattr(orch, "_prompt_unless_stopped", lambda _tail: True)
    monkeypatch.setattr(orch, "_read_new_goal", lambda _report, _dir: seams["goal"])
    monkeypatch.setattr(orch, "_save_for_new", lambda *_a: "carried")
    monkeypatch.setattr(orch, "start_simulation_mode", lambda **kw: seams.__setitem__("started", kw) or "next run")
    return seams


class _StoppedPanel:
    """The live display ``_read_new_goal`` stopped for the prompt but left registered: a line routed here is lost."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.stops = 0

    def stop(self) -> None:
        self.stops += 1

    def log(self, *args: Any, **kwargs: Any) -> None:
        self.lines.append(" ".join(map(str, args)))


def test_new_after_a_dm_run_refuses_a_goal_with_no_arc(
    new_goal_seams: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """A ``--dm`` run carries generative to ``/new`` whatever the new goal says: a goal with no arc is refused with a
    message naming the arcs, and the run finishes instead of running ``memory_recall``. The message reaches the
    terminal at the default display tier, with the stopped panel still registered (the case a stubbed status seam
    passed over: the line went into the stopped panel)."""
    from maxim.simulation import orchestrator as orch
    from maxim.simulation.sim_logger import get_active_display, set_active_display

    panel = _StoppedPanel()
    set_active_display(panel)
    try:
        new_goal_seams["goal"] = "write me a poem"
        assert orch._run_new_goal(object(), object(), "dir", {}, True, "dm", None) is None
        assert get_active_display() is None, "the stopped panel is detached so the refusal prints"
    finally:
        set_active_display(None)
    assert new_goal_seams["started"] is None
    out = capsys.readouterr().out
    assert "/new refused" in out and "memory_recall" in out and "This run ends here" in out
    assert panel.lines == []


def test_new_after_a_dm_run_runs_a_goal_with_an_arc(new_goal_seams: dict[str, Any]) -> None:
    from maxim.simulation import orchestrator as orch

    new_goal_seams["goal"] = ARC_GOAL
    assert orch._run_new_goal(object(), object(), "dir", {"mode": "dm"}, True, "dm", None) == "next run"
    started = new_goal_seams["started"]
    assert (started["goal"], started["generative"], started["carry_aut_from"]) == (ARC_GOAL, True, "carried")


def test_new_after_a_plain_run_is_unchanged(new_goal_seams: dict[str, Any]) -> None:
    """Outside dm mode the new goal derives its own flag: a goal with no arc runs, not generative."""
    from maxim.simulation import orchestrator as orch

    new_goal_seams["goal"] = NO_ARC_GOAL
    assert orch._run_new_goal(object(), object(), "dir", {}, False, "generative", None) == "next run"
    assert new_goal_seams["started"]["generative"] is False


# ── the run's entry: every caller of start_simulation_mode, before any model is built ──────────────


def test_the_run_entry_refuses_a_generative_goal_with_no_arc(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The Python API used to build the whole agent and run ``memory_recall``. The entry check raises first: nothing
    after it runs, and the setup-abort summary is a typed refusal's WARNING, not a fault's ERROR."""
    import logging

    from maxim.exceptions import NoArcForGoal
    from maxim.simulation import orchestrator as orch

    def _after_entry(**_kw: Any) -> Any:
        raise AssertionError("the run went past its entry")

    monkeypatch.setattr(orch, "_adopt_early", _after_entry)
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"), pytest.raises(NoArcForGoal):
        orch.start_simulation_mode(goal=NO_ARC_GOAL, generative=True, max_turns=1)
    summaries = [r for r in caplog.records if "Simulation setup aborted" in r.getMessage()]
    assert summaries and all(r.levelno == logging.WARNING for r in summaries)
    assert not [r for r in caplog.records if r.name == "maxim.simulation.sim_abort" and r.levelno >= logging.ERROR]


@pytest.mark.parametrize(
    ("goal", "generative", "arc_yaml"),
    [(ARC_GOAL, True, None), (NO_ARC_GOAL, False, None), (NO_ARC_GOAL, True, "custom_arc.yaml")],
)
def test_the_entry_check_passes_what_the_runner_can_play(goal: str, generative: bool, arc_yaml: str | None) -> None:
    from maxim.simulation.sim_teardown import refuse_goal_without_arc

    refuse_goal_without_arc(goal, generative=generative, arc_yaml=arc_yaml)


def test_the_entry_check_is_the_first_thing_the_run_does_after_its_resume_check() -> None:
    """Pinned in the source: ``_refuse_at_entry`` runs both refusals, and ``start_simulation_mode`` calls it before
    it adopts an agent or builds a model."""
    from tests.unit._orchestrator_source import part_def, start_simulation_mode_def

    entry = [
        ast.unparse(n.func)
        for n in ast.walk(part_def("orchestrator.py", "_refuse_at_entry"))
        if isinstance(n, ast.Call)
    ]
    assert entry == ["_refuse_unknown_resume", "refuse_goal_without_arc"]
    calls = sorted(
        (n.lineno, ast.unparse(n.func)) for n in ast.walk(start_simulation_mode_def()) if isinstance(n, ast.Call)
    )
    names = [name for _line, name in calls]
    assert names.index("_refuse_at_entry") < names.index("_adopt_early")


# ── curriculum arc stages: checked when the spec loads ───────────────────────────────────────


@pytest.mark.parametrize("arc", ["cradle_prelingustic", "a heist", "memory"])
def test_a_curriculum_arc_stage_must_name_a_builtin_arc(tmp_path: Path, arc: str) -> None:
    """A misspelled ``arc:`` used to keyword-match another arc (``cradle_prelingustic`` -> ``cradle``) or run
    ``memory_recall`` after the agent was built; it now fails when the spec loads."""
    from maxim.simulation.curriculum_runner import _parse_spec

    spec = tmp_path / "c.yaml"
    spec.write_text(f"name: c\nstages:\n  - name: s1\n    arc: {arc}\n    turns: 2\n")
    with pytest.raises(ValueError, match="not a builtin arc"):
        _parse_spec(spec)


def test_a_curriculum_arc_stage_with_a_builtin_name_loads(tmp_path: Path) -> None:
    from maxim.simulation.curriculum_runner import _parse_spec

    spec = tmp_path / "c.yaml"
    spec.write_text("name: c\nstages:\n  - name: s1\n    arc: Cradle_Prelinguistic\n    turns: 2\n")
    assert _parse_spec(spec).stages[0].source_value == "Cradle_Prelinguistic"
