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
def bridge(monkeypatch: pytest.MonkeyPatch) -> SimulationBridge:
    b = SimulationBridge(response_timeout=0.3, settle_s=0.05, stop_event=threading.Event())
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
    parent = SimulationBridge(stop_event=threading.Event())
    sub = SimulationBridge(stop_event=threading.Event(), pause_gate=parent.pause_gate)
    parent.pause_gate.pause()
    assert sub.paused is True
    parent.pause_gate.resume()
    assert sub.paused is False


def test_the_sub_simulation_tool_hands_its_parents_gate_to_the_sub_bridge() -> None:
    """The spawn site passes the parent's gate (read from source: building a real sub-simulation needs a full AUT)."""
    import inspect

    from maxim.simulation.tools import SpawnSubSimulationTool

    src = inspect.getsource(SpawnSubSimulationTool._run_sub_simulation)
    assert "pause_gate=self._parent_bridge.pause_gate if self._parent_bridge else None" in src
