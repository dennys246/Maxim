"""The post-sim ``/new`` slice: #1453 (run settings carry), #1454 (the learning carries), #1457 (``--report-json``
describes the returned run). Owner decisions 2026-10-26, on each issue; one slice, Session A (1.3.5).

Driven through the real ``start_simulation_mode`` by the orchestrator harness's ``new_goal`` arm, except the settings
classification, which reads the signature and the re-entry call: every parameter says whether it carries, so a new one
cannot be dropped by forgetting it.
"""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.simulation import orchestrator, sim_aut_build, sim_teardown, tty_stdin
from maxim.simulation.report import RESUME_STORES, SimulationReport, resume_stamp
from tests.unit._orch_harness import GOAL, NEW_GOAL, assert_this_checkout, canonical_json, run_arm
from tests.unit._orchestrator_source import orchestrator_source


def _new_goal_trace(workdir: Path) -> dict[str, Any]:
    assert_this_checkout()  # a worktree without PYTHONPATH would otherwise test main's code
    return json.loads(canonical_json(run_arm("new_goal", workdir)))


def test_every_parameter_is_classified_1453() -> None:
    params = set(inspect.signature(orchestrator.start_simulation_mode).parameters) - {"goal"}
    carried, dropped = orchestrator.NEW_RUN_CARRIES, orchestrator.NEW_RUN_DROPS
    assert carried | dropped == params  # a new parameter fails here until it says which it is
    assert not carried & dropped


def test_the_re_entry_takes_its_settings_from_the_classification_1453() -> None:
    """The one re-entry passes the carried settings as ``**``, so the set alone decides what the new run gets."""
    calls = [
        node
        for node in ast.walk(ast.parse(orchestrator_source()))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "start_simulation_mode"
    ]
    assert len(calls) == 1
    kept = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
    assert kept.pop(None) == "settings"  # orchestrator._run_new_goal's parameter, handed _new_run_settings below
    assert set(kept) == {"goal", "generative", "carry_aut_from"}
    handed = [
        node
        for node in ast.walk(ast.parse(orchestrator_source()))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_run_new_goal"
    ]
    assert len(handed) == 1
    bound = inspect.signature(orchestrator._run_new_goal).bind(
        *map(ast.unparse, handed[0].args), **{kw.arg: ast.unparse(kw.value) for kw in handed[0].keywords}
    )
    assert bound.arguments["settings"] == "_new_run_settings"
    every = dict.fromkeys(inspect.signature(orchestrator.start_simulation_mode).parameters, "value")
    assert set(orchestrator._carried_settings(every)) == orchestrator.NEW_RUN_CARRIES


def test_no_carried_setting_is_reassigned_after_it_is_taken_1453() -> None:
    fn = next(
        node
        for node in ast.walk(ast.parse(Path(orchestrator.__file__).read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "start_simulation_mode"
    )
    taken = next(
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_new_run_settings"
    )
    stores = {
        node.id
        for node in ast.walk(fn)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.lineno > taken
    }
    assert not stores & orchestrator.NEW_RUN_CARRIES


def test_campaign_scoped_inputs_do_not_carry_and_run_settings_do_1453() -> None:
    assert {"pre_campaign_turns", "fixture_path", "dm_campaign", "resume_session", "experiment_log"} <= (
        orchestrator.NEW_RUN_DROPS
    )
    assert {
        "sandbox_backend",
        "sandbox_image",
        "sandbox_network",
        "aut_model",
        "aut_mode",
        "persistent_agent",  # dropping it would rebuild a throwaway AUT for the follow-up goal
        "prompt_handler",  # the caller's handler outlives /new too (D40)
    } <= orchestrator.NEW_RUN_CARRIES


@pytest.mark.parametrize(
    ("goal", "generative", "mode", "arc_yaml", "expected"),
    [
        ("write me a poem", True, "generative", None, False),  # derived from the first goal: this one matches no arc
        ("cradle", False, "generative", None, True),  # and the reverse: this one does
        ("write me a poem", True, "generative", "arc.yaml", True),  # a named arc is the operator's choice
        ("cradle", False, "generative", "arc.yaml", False),
        ("write me a poem", True, "dm", None, True),  # so is --dm, whatever the goal says
        ("cradle", False, "dm", None, False),  # and a YAML DM campaign, which is not generative
    ],
)
def test_generative_is_decided_for_the_new_goal_unless_an_arc_was_named(
    goal: str, generative: bool, mode: str, arc_yaml: str | None, expected: bool
) -> None:
    assert sim_teardown.generative_for_new_goal(goal, generative=generative, mode=mode, arc_yaml=arc_yaml) is expected


def test_the_new_goal_arm_stays_on_the_narrator_path() -> None:
    from maxim.simulation.arcs import select_arc_for_goal

    assert select_arc_for_goal(NEW_GOAL) is None  # an arc goal would turn the arm into a generative campaign


@pytest.mark.timeout(240)
def test_the_re_entered_aut_starts_from_the_first_runs_learning_1454(tmp_path: Path) -> None:
    trace = _new_goal_trace(tmp_path)
    # The saved NAc of the returned run holds the FIRST run's goal: only the carried state can have put it there.
    assert set(trace["aut_nac"]["goal_reward_bias"]) == {GOAL, NEW_GOAL}
    carried = trace["report"]["provenance"]["resume"]
    assert carried["via"] == "/new" and carried["resume_loaded"] is True
    assert carried["stores"] == dict.fromkeys(("hippocampus", "nac", "ec", "atl"), "loaded")
    assert carried["context_loaded"] is False  # a carry, not a resume: the narrator got the kickoff prompt


@pytest.mark.timeout(240)
def test_report_json_describes_the_returned_run_1457(tmp_path: Path) -> None:
    trace = _new_goal_trace(tmp_path)
    assert trace["result"]["goal"] == NEW_GOAL
    assert json.loads((tmp_path / "report_json.json").read_text())["goal"] == NEW_GOAL


def _tail(*, persistent_agent: Any = None) -> SimpleNamespace:
    return SimpleNamespace(aut_memory_hub=None, aut_hippocampus=None, aut_nac=None, persistent_agent=persistent_agent)


def test_new_waits_for_the_session_end_then_saves_1454(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(orchestrator, "_await_aut_session_end_before_new", lambda _hub: events.append("wait"))
    monkeypatch.setattr(orchestrator, "save_session_aut_state", lambda *_a: events.append("save") or True)
    assert orchestrator._save_for_new(_tail(), SimulationReport(session_id="s1"), "reports") == "s1"
    assert events == ["wait", "save"]


def test_an_adopted_agent_has_nothing_to_carry_and_no_snapshot_1454(monkeypatch: pytest.MonkeyPatch) -> None:
    saves: list[Any] = []
    monkeypatch.setattr(orchestrator, "_await_aut_session_end_before_new", lambda _hub: None)
    monkeypatch.setattr(orchestrator, "save_session_aut_state", lambda *a: saves.append(a))
    tail = _tail(persistent_agent=object())
    assert orchestrator._save_for_new(tail, SimulationReport(session_id="s1"), "reports") is None
    assert saves == []


def _stamp(**stores: str) -> dict[str, Any]:
    return resume_stamp({"requested": "s1", "state_dir": ".", "via": "/new", "stores": stores})


def test_a_carry_loads_only_when_a_store_loaded_1454() -> None:
    assert _stamp(hippocampus="loaded", nac="absent", ec="absent", atl="absent")["resume_loaded"] is True
    nothing = _stamp(hippocampus="absent", nac="absent", ec="absent", atl="absent")
    assert nothing["resume_loaded"] is False and "resumed_from_session" not in nothing


def test_a_store_this_run_has_and_the_session_lacks_is_missing_and_warns_1454(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))  # the carry reads its own session under the data home
    session = tmp_path / "sim_reports" / "s1"
    session.mkdir(parents=True)
    with caplog.at_level(logging.WARNING, logger="maxim.simulation.orchestrator"):
        record = sim_aut_build._restore_aut_from_session(
            None,
            persistent_agent=None,
            aut_hippocampus=SimpleNamespace(),
            aut_nac=None,
            aut_memory_hub=None,
            carry_from="s1",
        )
    assert record["state_dir"] == str(session.resolve())
    assert record["stores"]["hippocampus"] == "missing" and record["stores"]["nac"] == "absent"
    assert resume_stamp(record)["resume_loaded"] is False
    assert "did not carry" in caplog.text


def test_a_resume_cannot_also_carry_1454() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        sim_aut_build._restore_aut_from_session(
            "s1", persistent_agent=None, aut_hippocampus=None, aut_nac=None, aut_memory_hub=None, carry_from="s2"
        )


def test_a_resume_keeps_absent_and_its_context_rule_1454() -> None:
    stamp = resume_stamp({"requested": "s1", "state_dir": ".", "stores": dict.fromkeys(RESUME_STORES, "loaded")})
    assert stamp["resume_loaded"] is False  # no via: a resume still needs its context
    assert "via" not in stamp


class _Display:
    log_count = 0

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.calls: list[str] = []

    def scroll(self, _n: int) -> None:
        pass

    def set_prompt(self, prompt: str) -> None:
        self.prompts.append(prompt)

    def set_urgent(self, urgent: bool) -> None:
        self.calls.append(f"urgent={urgent}")

    def stop(self) -> None:
        self.calls.append("stop")


def test_the_panel_shows_the_one_prompt_and_the_block_closes_it_1454(monkeypatch: pytest.MonkeyPatch) -> None:
    display = _Display()
    monkeypatch.setattr("maxim.simulation.sim_logger.get_active_display", lambda: display)
    monkeypatch.setattr("maxim.simulation.report.print_report", lambda *_a, **_k: None)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(orchestrator, "read_post_sim_goal_raw", lambda **_kw: "/CANCEL")
    goal = orchestrator._read_new_goal(SimulationReport(session_id="s1"), "reports")
    assert goal == ""  # /cancel finishes, in any case
    assert display.prompts == [orchestrator.POST_SIM_PROMPT]
    assert display.calls == ["urgent=True", "urgent=False", "stop"]


def test_ctrl_c_at_the_prompt_finishes_and_closes_the_display_1457(monkeypatch: pytest.MonkeyPatch) -> None:
    def _interrupted(**_kw: Any) -> str:
        raise KeyboardInterrupt

    display = _Display()
    monkeypatch.setattr("maxim.simulation.sim_logger.get_active_display", lambda: display)
    monkeypatch.setattr("maxim.simulation.report.print_report", lambda *_a, **_k: None)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(orchestrator, "read_post_sim_goal_raw", _interrupted)
    assert orchestrator._read_new_goal(SimulationReport(session_id="s1"), "reports") == ""
    assert display.calls[-1] == "stop"


def test_a_failed_print_cannot_cost_the_machine_readable_report_1457(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[Any] = []

    def _broken_pipe(*_a: Any) -> None:
        raise BrokenPipeError

    monkeypatch.setattr(sim_teardown, "emit_requested_report", emitted.append)
    monkeypatch.setattr(sim_teardown, "print_run_report", _broken_pipe)
    with pytest.raises(BrokenPipeError):
        sim_teardown.finish_run(object(), "report", "reports", 1.0, "completed", show_report=True)
    assert emitted == ["report"]


def test_the_raw_reader_shows_the_prompt_it_is_given_1454() -> None:
    """The raw reader is uncovered (a TTY loop), so its one prompt line is pinned by its text."""
    tree = ast.parse(Path(tty_stdin.__file__).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "read_post_sim_goal_raw")
    args = [
        ast.unparse(node.args[0])
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "set_prompt"
    ]
    assert args == ["f'{prompt}{typed}'"]


def test_report_json_is_written_once_and_its_request_is_consumed_1457(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    written: list[str] = []
    monkeypatch.setattr("maxim.simulation.report.emit_report_json", lambda _r, path: written.append(path))
    monkeypatch.setenv("MAXIM_REPORT_JSON", str(tmp_path / "r.json"))
    sim_teardown.emit_requested_report(object())
    sim_teardown.emit_requested_report(object())  # a back-to-back sim: its report must not land on the first's file
    assert written == [str(tmp_path / "r.json")]
    assert "MAXIM_REPORT_JSON" not in os.environ
