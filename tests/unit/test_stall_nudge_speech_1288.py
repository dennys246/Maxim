"""The stall nudge reads what the agent SAID, not a list of speech-tool names (#1288, release gate item
``1288.orch-stall-nudge``; M54).

When the orchestrator stalls, ``StallDetector._poll`` builds a nudge whose example depends on the AUT's last action
(``simulation/stall_detector.py::_build_stall_nudge_example``). Its "You have spoken" text was chosen by a name list
(``base_humanoid_speak``, ``say``, ``respond``), which misses ``speak`` and any other body's speech affordance, and
counts a speech call that failed and delivered nothing. The words an action delivered are ``ActionRecord.utterance``
(#1261, filled by ``InstrumentedExecutor`` from the tool's declared ``Tool.speech_params`` when the call succeeded), and
``bridge.get_agent_actions()`` already drops the loop's synthetic records (a gating prompt carries an utterance too).

Each test drives the shipped path: a real ``StallDetector`` polled past its idle threshold on an injected clock, over
a bridge whose last action is the record under test, and reads the nudge the orchestrator was sent.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.runtime import llm_call_registry as reg
from maxim.runtime.stall_threshold import DEFAULT_STALL_FLOOR_S
from maxim.simulation.bridge import PauseGate, SimulationBridge
from maxim.simulation.sinks import GATING_PROMPT, ActionRecord, RecordingSink
from maxim.simulation.stall_detector import StallDetector

_SPOKEN = "You have spoken."


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in (
        "MAXIM_STALL_FLOOR_S",
        "MAXIM_SIM_STALL_THRESHOLD_S",
        "MAXIM_STALL_MARGIN_S",
        "MAXIM_LANE_LARGE_TIMEOUT_S",
        "MAXIM_SIM_PING_PONG_BUDGET",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAXIM_SIM_HARD_ABORT", "0")  # never arm the forced-exit backstop
    reg._reset_for_tests()
    yield
    reg._reset_for_tests()


def _nudge_after(monkeypatch: pytest.MonkeyPatch, *records: ActionRecord) -> str:
    """The one nudge a stalled orchestrator is sent after ``records``, recorded in a real ``RecordingSink`` and read
    through the real ``SimulationBridge.get_agent_actions`` (its synthetic-record filter included)."""
    sink = RecordingSink()
    for record in records:
        sink.record(record)
    history = SimpleNamespace(action_sink=sink)
    offset = [0.0]
    monkeypatch.setattr(StallDetector, "CLOCK", staticmethod(lambda: time.time() + offset[0]))
    injected: list[str] = []
    spinner = SimpleNamespace(planning_window=False, update_if_planning=lambda _t: False, update=lambda _t: None)
    bridge = SimpleNamespace(
        turn_count=1,
        turn_in_progress=False,
        get_all_actions=lambda: sink.actions,
        get_agent_actions=lambda: SimulationBridge.get_agent_actions(history),
        _spinner=spinner,
        finish_context={},
        finish=lambda: None,
    )
    detector = StallDetector(
        stop_event=threading.Event(),
        bridge=bridge,
        orchestrator_source=SimpleNamespace(inject_cli=lambda text, **_k: injected.append(text)),
        orch_executor=SimpleNamespace(_tools_attempted=[]),
        goal="Find the key. Then open the door.",
        max_turns=0,
        is_interactive=False,
        is_observe_only=False,
        pause_gate=PauseGate(),
        sim_prompt_handler=None,
        display_status=lambda _m: None,
        emit=lambda *_a, **_k: None,
        get_active_display=lambda: None,
    )
    detector._configure()
    detector._poll()  # turn 1 advances: the idle clock starts now
    offset[0] = DEFAULT_STALL_FLOOR_S + 1
    detector._poll()
    assert len(injected) == 1, injected
    return injected[0]


def _act(tool: str, *, success: bool = True, utterance: str | None = None) -> ActionRecord:
    return ActionRecord(timestamp=time.time(), tool_name=tool, result_success=success, utterance=utterance)


@pytest.mark.xfail(strict=True, reason="1288: the nudge's 'spoken' branch is a name list that misses speak")
def test_a_delivered_speak_gets_the_spoken_nudge_1288(monkeypatch: pytest.MonkeyPatch) -> None:
    nudge = _nudge_after(monkeypatch, _act("speak", utterance="I see a key on the table."))
    assert f"{_SPOKEN} Now take a physical action to progress toward: Find the key" in nudge


@pytest.mark.xfail(strict=True, reason="1288: a failed say with no words is counted as spoken, by its name")
def test_a_say_that_delivered_nothing_is_not_counted_as_spoken_1288(monkeypatch: pytest.MonkeyPatch) -> None:
    nudge = _nudge_after(monkeypatch, _act("say", success=False))
    assert _SPOKEN not in nudge
    assert "What is your next step toward: Find the key?" in nudge


def test_a_gating_prompt_after_the_last_action_is_not_the_agent_speaking(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gating prompt the loop put on the sim's channel carries an ``utterance`` too (``SimulationAdapter.emit_prompt``),
    but it is the loop's synthetic record, not the AUT speaking: the bridge's agent history drops it, so the nudge
    reads the AUT's own last action (here a move)."""
    nudge = _nudge_after(
        monkeypatch,
        _act("base_humanoid_move"),
        _act(GATING_PROMPT, utterance="Approve this plan? (yes/no)"),
    )
    assert _SPOKEN not in nudge
    assert "You have moved." in nudge


def test_a_body_speech_affordance_gets_the_spoken_nudge(monkeypatch: pytest.MonkeyPatch) -> None:
    """``base_humanoid.yaml`` declares ``speech_param: message`` on its speak affordance, so the words it delivered
    are its record's ``utterance``: still "spoken" once the name list is gone."""
    nudge = _nudge_after(monkeypatch, _act("base_humanoid_speak", utterance="Hello there."))
    assert f"{_SPOKEN} Now take a physical action" in nudge
