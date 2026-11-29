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


@pytest.mark.xfail(strict=True, reason="#1262: /pause is a queued percept; nothing on the dispatch path holds a send")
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
