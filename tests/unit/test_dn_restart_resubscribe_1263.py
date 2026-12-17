"""#1263 part 3 (1.4.0 gate item 1263.dn-restart-resubscribe): a restarted DefaultNetwork hears the bus again.

``DefaultNetwork.stop()`` unsubscribes ``on_percept`` from the agent bus, but ``start()`` never subscribed it back, so a
network stopped and started again (``DefaultNetworkController.configure_for_mode`` toggles it per mode) ran its tick
loop deaf to every ``Percept``. These tests count the real ``AgentBus``'s ``Percept`` handlers across the lifecycle.

Nothing here commands motion: every DefaultNetwork is built with ``maxim=None`` (headless).
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import MagicMock

import pytest

from maxim.agents.bus import AgentBus, Percept
from maxim.proprioception.pain_bus import build_pain_bus
from maxim.runtime.bootstrap import build_default_network


def _dn(bus: AgentBus) -> Any:
    from maxim.default_network import DefaultNetworkConfig

    config = DefaultNetworkConfig(enabled=True, publish_actions=False, fear_gate_enabled=False)
    dn = build_default_network(
        nac=MagicMock(),
        maxim=None,
        bus=bus,
        pain_bus=build_pain_bus(hippocampus=None, nac=None),
        config=config,
        closed_by="session",
    )
    assert dn is not None
    return dn


def _percept_handlers(bus: AgentBus) -> int:
    with bus._lock:
        return len(bus._subscribers[Percept])


@pytest.fixture
def bus() -> AgentBus:
    return AgentBus()


def test_a_restarted_default_network_hears_percepts_again(bus: AgentBus) -> None:
    dn = _dn(bus)
    try:
        assert dn.start()
        assert _percept_handlers(bus) == 1
        dn.stop()
        assert _percept_handlers(bus) == 0
        assert dn.start()
        assert _percept_handlers(bus) == 1
        received = dn.get_stats()["percepts_received"]
        bus.publish(Percept(timestamp=time.time(), source="vision"))
        assert dn.get_stats()["percepts_received"] == received + 1  # the restarted network heard it
    finally:
        dn.close()
    assert _percept_handlers(bus) == 0


def test_starting_twice_or_after_construction_subscribes_once(bus: AgentBus) -> None:
    dn = _dn(bus)
    try:
        assert _percept_handlers(bus) == 1  # the constructor subscribes
        assert dn.start()
        assert dn.start()  # already running: a no-op
        assert _percept_handlers(bus) == 1
    finally:
        dn.close()


def test_a_restart_never_acts_on_input_from_before_the_stop(bus: AgentBus) -> None:
    """Review finding: the last percept and detections survived stop(), so a restarted network's first ticks
    arbitrated (and could aim a gaze) on targets from before the stop."""
    dn = _dn(bus)
    try:
        assert dn.start()
        bus.publish(Percept(timestamp=time.time(), source="vision", detections=[{"class_id": 0, "bbox": [0, 0, 1, 1]}]))
        dn.stop()
        assert dn._latest_percept is None and dn._latest_detections == []
    finally:
        dn.close()


def test_a_percept_landing_after_the_stop_is_cleared_at_the_next_start(bus: AgentBus) -> None:
    """Delta review: a publish that copied its handler list before stop()'s unsubscribe can write a percept back after
    the clear. The next start() clears it, also when stop() ran before any start()."""
    dn = _dn(bus)
    try:
        dn.stop()  # a session end on a network that never started
        dn.on_percept(Percept(timestamp=time.time(), source="vision", detections=[{"class_id": 0}]))  # in flight
        assert dn.start()
        assert dn._latest_percept is None and dn._latest_detections == []
    finally:
        dn.close()


def test_a_closed_network_stays_unsubscribed(bus: AgentBus) -> None:
    dn = _dn(bus)
    dn.close()
    assert not dn.start()  # close() is terminal (#1866)
    assert _percept_handlers(bus) == 0


def test_a_failed_unsubscribe_is_logged_and_the_stop_completes(bus: AgentBus, caplog, monkeypatch) -> None:
    """stop()'s unsubscribe handler logs the failure, keeps ``_subscribed_to_bus`` true (so the next start() does not
    subscribe a second handler) and still clears the stale input."""
    dn = _dn(bus)
    try:
        assert dn.start()

        def broken(*_a: object, **_k: object) -> None:
            raise RuntimeError("bus is gone")

        monkeypatch.setattr(bus, "unsubscribe", broken)
        with caplog.at_level("WARNING", logger="maxim.default_network.network"):
            dn.stop()
        assert "unsubscribing from the bus failed: bus is gone" in caplog.text
        assert dn._subscribed_to_bus is True
        assert dn._latest_percept is None and dn._latest_detections == []
        monkeypatch.undo()
        assert dn.start()
        assert _percept_handlers(bus) == 1  # still the one handler, never two
    finally:
        dn.close()
