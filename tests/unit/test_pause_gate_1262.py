"""#1262: an operator ``/pause`` is a state the dispatch path enforces, not a percept the narrator is asked to obey.

Before the fix, ``/pause`` set a closure cell in ``start_simulation_mode`` and queued "STOP all probing" for the
narrator; nothing on the dispatch path read the cell, so the narrator's next ``send_message`` (usually the follow-up
to the last one) still reached the agent under test. The gate lives on :class:`SimulationBridge`, where every
dispatch to the AUT passes: the narrator's tools, the DM and campaign runners and the fixture orchestrator.
"""

from __future__ import annotations

import threading
import time

import pytest

from maxim.simulation.run_evidence import NoRunEvidence
from maxim.simulation.bridge import SimulationBridge

_HELD_S = 0.4  # long enough that a send the gate failed to hold would have injected


def _send_in_thread(bridge: SimulationBridge, text: str, out: list) -> threading.Thread:
    t = threading.Thread(target=lambda: out.append(bridge.send_and_wait(text, timeout=0.3, settle_s=0.05)), daemon=True)
    t.start()
    return t


def _injected(bridge: SimulationBridge) -> list[str]:
    """What reached the AUT's percept source: the bridge's inject is the only writer in these tests."""
    return bridge._injected  # type: ignore[attr-defined]


@pytest.fixture
def bridge(monkeypatch: pytest.MonkeyPatch, owned) -> SimulationBridge:
    # #1263: finished at teardown (a send leaves its spinner running)
    b = owned(
        SimulationBridge(
            approval_exempt=True,
            response_timeout=0.3,
            settle_s=0.05,
            stop_event=threading.Event(),
            loop_slot=NoRunEvidence("test: no run report"),
        )
    )
    b._injected = []  # type: ignore[attr-defined]
    monkeypatch.setattr(b.percept_source, "inject_cli", lambda text, **_k: b._injected.append(text))
    monkeypatch.setattr(b.percept_source, "inject_pain", lambda **k: b._injected.append(f"pain:{k['pain_type']}"))
    return b


def test_a_send_while_paused_is_held_until_resume(bridge: SimulationBridge) -> None:
    """The red gate (#1262): the narrator's probe must not reach the AUT between /pause and /resume."""
    assert bridge.pause_gate.pause() is True
    out: list = []
    t = _send_in_thread(bridge, "the narrator's next probe", out)
    time.sleep(_HELD_S)
    assert _injected(bridge) == [], "a paused run dispatched the narrator's probe"
    assert t.is_alive() and bridge.turn_count == 0
    assert bridge.pause_gate.resume() is True
    t.join(timeout=5)
    assert _injected(bridge) == ["the narrator's next probe"]
    assert out and out[0]["turn"] == 1 and "not_sent" not in out[0]


def test_a_run_that_stops_during_the_pause_sends_nothing(bridge: SimulationBridge) -> None:
    bridge.pause_gate.pause()
    out: list = []
    t = _send_in_thread(bridge, "never sent", out)
    time.sleep(0.15)
    bridge._stop_event.set()
    t.join(timeout=5)
    assert not t.is_alive()
    assert _injected(bridge) == [] and bridge.turn_count == 0
    assert out[0]["not_sent"] == "paused" and out[0]["actions"] == [] and out[0]["timed_out"] is False


def test_finish_during_the_pause_releases_the_held_send_without_sending(bridge: SimulationBridge) -> None:
    bridge.pause_gate.pause()
    out: list = []
    t = _send_in_thread(bridge, "never sent", out)
    time.sleep(0.15)
    bridge.finish()
    t.join(timeout=5)
    assert not t.is_alive() and _injected(bridge) == [] and out[0]["not_sent"] == "paused"


def test_a_pain_injection_is_held_too_and_dropped_when_the_run_ends(bridge: SimulationBridge) -> None:
    bridge.pause_gate.pause()
    result: list = []
    t = threading.Thread(target=lambda: result.append(bridge.inject_pain(pain_type="probe")), daemon=True)
    t.start()
    time.sleep(_HELD_S)
    assert _injected(bridge) == [] and t.is_alive()
    bridge._stop_event.set()
    t.join(timeout=5)
    assert result == [False] and _injected(bridge) == [] and bridge.turn_count == 0


def test_an_unpaused_bridge_dispatches_at_once(bridge: SimulationBridge) -> None:
    assert bridge.paused is False
    assert bridge.inject_pain(pain_type="probe") is True
    assert _injected(bridge) == ["pain:probe"] and bridge.turn_count == 1


def test_pause_and_resume_report_whether_the_state_changed(bridge: SimulationBridge) -> None:
    gate = bridge.pause_gate
    assert gate.resume() is False, "resume while running changes nothing"
    assert gate.pause() is True and gate.pause() is False and bridge.paused is True
    assert gate.resume() is True and bridge.paused is False


def test_a_sub_simulation_bridge_sharing_the_gate_is_paused_by_the_same_pause() -> None:
    parent = SimulationBridge(
        approval_exempt=True, stop_event=threading.Event(), loop_slot=NoRunEvidence("test: no run report")
    )
    sub = SimulationBridge(
        approval_exempt=True,
        stop_event=threading.Event(),
        pause_gate=parent.pause_gate,
        loop_slot=NoRunEvidence("test: no run report"),
    )
    parent.pause_gate.pause()
    assert sub.paused is True
    parent.pause_gate.resume()
    assert sub.paused is False


def test_the_sub_simulation_tool_hands_its_parents_gate_to_the_sub_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """The spawn site builds the sub-bridge on the parent's gate. The constructor is captured, then refused, so no
    sub-AUT is built."""
    from maxim.simulation import bridge as bridge_mod
    from maxim.simulation.tools import SpawnSubSimulationTool

    seen: dict = {}

    class _Captured(Exception):
        pass

    def _capture(*_a, **kwargs):
        seen.update(kwargs)
        raise _Captured

    parent = SimulationBridge(
        approval_exempt=True, stop_event=threading.Event(), loop_slot=NoRunEvidence("test: no run report")
    )
    monkeypatch.setattr(bridge_mod, "SimulationBridge", _capture)
    from maxim.utils.call_identity import CallRole

    tool = SpawnSubSimulationTool(
        llm_router=None, stop_event=threading.Event(), parent_bridge=parent, sim_tmpdir="/x", role=CallRole.AUT
    )
    with pytest.raises(_Captured):
        tool._run_sub_simulation("goal", policy=None)
    assert seen["pause_gate"] is parent.pause_gate


def test_what_the_aut_does_while_paused_is_not_the_held_turns(bridge: SimulationBridge) -> None:
    """The review's silent-wrong case: the operator talks to the AUT while paused, and the AUT replies. The held probe,
    once resumed, must not take that reply as its own response, nor count the pause in its duration."""
    from maxim.simulation.sinks import ActionRecord

    bridge.pause_gate.pause()
    out: list = []
    t = _send_in_thread(bridge, "the narrator's probe", out)
    time.sleep(0.15)
    assert bridge.turn_in_progress is False, "a held send is not a turn in progress"
    bridge.action_sink.record(
        ActionRecord(
            timestamp=time.time(),
            tool_name="respond",
            tool_args={"message": "reply to the operator"},
            result_success=True,
        )
    )
    time.sleep(2 * _HELD_S)  # the pause lasts about 0.95 s; the resumed turn itself waits out its 0.3 s timeout
    bridge.pause_gate.resume()
    t.join(timeout=5)
    result = out[0]
    assert all(a.tool_args.get("message") != "reply to the operator" for a in result["actions"])
    assert result["response"] != "reply to the operator"
    assert result["duration_ms"] < 2 * _HELD_S * 1000, "the pause is not part of the turn's duration"


def test_send_message_reports_a_probe_the_pause_never_sent(bridge: SimulationBridge) -> None:
    from maxim.simulation.tools import SendMessageTool

    bridge.pause_gate.pause()
    bridge._stop_event.set()
    out = SendMessageTool(bridge=bridge).execute(text="probe")
    assert out.success is False and "paused" in (out.error or "")
    assert _injected(bridge) == []


def test_an_embodiment_tool_waits_out_the_pause_and_refuses_when_the_run_ends(bridge: SimulationBridge) -> None:
    from maxim.simulation.tools import DamageComponentTool

    tool = DamageComponentTool(embodiment=object(), entity_map=None, hold_dispatch=bridge.hold_dispatch)
    bridge.pause_gate.pause()
    result: list = []
    t = threading.Thread(target=lambda: result.append(tool.execute(component="torso", amount=0.1)), daemon=True)
    t.start()
    time.sleep(_HELD_S)
    assert t.is_alive() and result == [], "damage reached the AUT while paused"
    bridge._stop_event.set()
    t.join(timeout=5)
    assert result[0].success is False and "paused" in (result[0].error or "")


def test_a_fixture_run_that_ends_during_the_pause_sends_and_records_nothing(bridge: SimulationBridge, tmp_path) -> None:
    """The fixture orchestrator runs on the sim's own bridge: it holds at the top of each percept, and a run that ended
    during the pause records no turns (the review's delta-1 fold)."""
    import yaml

    from maxim.simulation.fixture_orchestrator import FixtureDrivenOrchestrator

    fixture = tmp_path / "fx.yaml"
    fixture.write_text(
        yaml.safe_dump(
            {
                "name": "paused",
                "percepts": [
                    {"at": 0, "source": "cli", "cli_input": "hi"},
                    {"at": 1, "source": "cli", "cli_input": "x"},
                ],
                "expectations": [],
            }
        )
    )
    bridge.pause_gate.pause()
    bridge._stop_event.set()
    result = FixtureDrivenOrchestrator(fixture, turn_timeout=0.3, settle_s=0.05).run(bridge)
    assert result.turn_records == [] and _injected(bridge) == []


def test_a_generative_campaign_that_ends_during_the_pause_yields(bridge: SimulationBridge) -> None:
    """A stop during the pause is a yield, not a completed campaign (the review's delta-1 fold): the narrator plans a
    scene, the turn-top hold finds the run ended, and nothing reaches the AUT."""
    from unittest.mock import MagicMock

    from maxim.simulation.generative_runner import run_generative_campaign

    llm = MagicMock()
    llm.generate_json = MagicMock(return_value={"phase": "seed", "scene_type": "intro", "notes": "", "done": False})
    llm.generate_text = MagicMock(return_value="The story begins.")
    bridge.pause_gate.pause()
    bridge._stop_event.set()
    result = run_generative_campaign(goal="test memory recall", bridge=bridge, llm=llm, max_turns=3)
    assert result.finish_reason == "yielded"
    assert _injected(bridge) == []


@pytest.mark.parametrize(
    ("env", "want"),
    [
        ({}, {"guide_strength": 0.4, "feed_amount": 0.5, "stimulus_order": "cycle"}),
        ({"MAXIM_CRADLE_MOTHER_DISABLE_CARE": "1"}, {"guide_strength": 0.0, "feed_amount": 0.0}),
        ({"MAXIM_CRADLE_MOTHER_STIMULUS_ORDER": " Shuffled "}, {"stimulus_order": "shuffled"}),
    ],
    ids=["unchanged", "no-care-ablation", "shuffled-order"],
)
def test_the_moved_mother_scaffold_toggles_still_apply(monkeypatch: pytest.MonkeyPatch, env: dict, want: dict) -> None:
    """``generative_runner._mother_scaffold_for`` (moved verbatim out of ``run_generative_campaign`` to pay rule T for
    the pause hold): the harness's ablation and stimulus-order toggles still reach the phase's scaffold."""
    from types import SimpleNamespace

    from maxim.simulation.cradle_mother import MotherScaffold
    from maxim.simulation.generative_runner import _mother_scaffold_for

    for name in ("MAXIM_CRADLE_MOTHER_DISABLE_CARE", "MAXIM_CRADLE_MOTHER_STIMULUS_ORDER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    scaffold = _mother_scaffold_for(SimpleNamespace(mother_scaffold=MotherScaffold(guide_strength=0.4)))
    for field_name, value in want.items():
        assert getattr(scaffold, field_name) == value, field_name
