"""#1866 PR 3, S1: an abandon stops the hub's workers itself, with no flush, while still ENDING.

docs/plans/lease_restore_live_aut_approach.md §6 (owner decision Q4 (a), §12) and the S1 tests in §11:
- ``MemoryHub._abandon_ending`` runs ``begin_end``, then (only if that succeeded) ``_stop_workers_unflushed``, then
  ``finish_end(run_after_steps=False)``; a stale ticket stops nothing;
- the stop runs before CLOSED and ``end_done``, so a claimer waiting on ``end_done`` opens after it and keeps the
  extractor its own open restarted;
- the open-failure abandon in ``on_session_start`` takes the same path, stopping an extractor the restore restarted;
- the extractor's queue outlives the stop (its length logged at WARNING); the capture workers keep running and the
  semantic embedder is not drained;
- the grounder/completer are NOT shut down: a normal session end leaves them, ``shutdown()`` alone does, and no open
  restarts them on the hub that lives on; the abandon drops the generation's handed-over after-steps.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pytest

from maxim.memory.types import Action, Context, Decision, EpisodicMemory, Outcome, Perception


def _wait_for(predicate: Any, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _episode(memory_id: str, *objects: str) -> EpisodicMemory:
    return EpisodicMemory(
        id=memory_id,
        timestamp=time.time(),
        perception=Perception(detected_objects=list(objects), detected_people=[], observations={}),
        context=Context(active_goal=None),
        decision=Decision(intent={}),
        action=Action(tool_name=""),
        outcome=Outcome(),
    )


@pytest.fixture
def hub() -> Any:
    from maxim.decisions.nac import NAc
    from maxim.integration import MemoryHub
    from maxim.memory.atl import ATL, ATLConfig
    from maxim.memory.hippocampus import Hippocampus, HippocampusConfig
    from maxim.similarity.ec import EntorhinalCortex
    from maxim.time.scn import SCN

    h = MemoryHub(
        hippocampus=Hippocampus(HippocampusConfig(auto_save_after_sleep=False)),
        scn=SCN(),
        nac=NAc(),
        ec=EntorhinalCortex(),
        atl=ATL(ATLConfig(persistence_path=None)),
        load_persisted=False,
        _allow_raw=True,
    )
    h.connect()
    assert h._concept_extractor is not None
    yield h
    h._concept_extractor.shutdown(timeout=2.0)
    h.hippocampus.stop_capture_workers(2.0)


def test_a_stale_ticket_abandon_stops_no_workers(hub: Any) -> None:
    ext = hub._concept_extractor
    first = hub.on_session_start(owner=object())
    hub.abandon_session(first)
    assert not ext.is_running(), "the current ticket's abandon stops the extractor"
    second = hub.on_session_start(owner=object())
    assert ext.is_running(), "the next open restarts it"
    hub.abandon_session(first)  # stale: begin_end refuses it
    assert ext.is_running(), "a stale ticket's abandon stopped the next generation's extractor"
    assert hub.holds_session(second)


def test_an_abandon_stops_the_extractor_unflushed_while_ending(hub: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A claimer waiting on ``end_done`` (the persistent agent's talk loop) opens after the stop, so the extractor its
    open restarts is still running afterwards."""
    ext = hub._concept_extractor
    ticket = hub.on_session_start(owner=object(), live=True)
    seen: dict[str, Any] = {}
    claimer_done = threading.Event()
    claimed: list[Any] = []
    original_shutdown = ext.shutdown
    original_flush = ext.flush

    def claimer() -> None:
        claimed.append(hub.on_session_start(owner=object(), live=True, deadline_s=10.0))
        claimer_done.set()

    def flush_spy(*args: Any, **kwargs: Any) -> bool:
        seen["flushed"] = True
        return original_flush(*args, **kwargs)

    def shutdown_spy(*args: Any, **kwargs: Any) -> None:
        if "state" not in seen:
            seen["state"] = hub._ownership.state
            threading.Thread(target=claimer, daemon=True).start()
            claimer_done.wait(0.3)  # an abandon that already closed lets the claimer open right here
            seen["claimer_opened_before_stop"] = claimer_done.is_set()
        original_shutdown(*args, **kwargs)

    monkeypatch.setattr(ext, "flush", flush_spy)
    monkeypatch.setattr(ext, "shutdown", shutdown_spy)
    hub.abandon_session(ticket)

    assert seen.get("state") == "ENDING", f"the abandon did not stop the extractor while ENDING: {seen}"
    assert "flushed" not in seen, "an abandon must not flush"
    assert claimer_done.wait(10.0)
    assert seen["claimer_opened_before_stop"] is False
    assert hub.holds_session(claimed[0])
    assert ext.is_running(), "the abandon stopped the extractor the claimer's own open restarted"


def test_the_open_failure_abandon_stops_the_restarted_extractor(hub: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ext = hub._concept_extractor
    ext.shutdown(timeout=2.0)  # as after a previous session end: the next open restarts it

    def boom(results: dict[str, Any]) -> None:
        raise RuntimeError("restore failed after the extractor restart")

    monkeypatch.setattr(hub, "_restore_plan", boom)
    with pytest.raises(RuntimeError, match="restore failed"):
        hub.on_session_start(owner=object())
    assert hub._ownership.state == "CLOSED"
    assert not ext.is_running(), "the open-failure abandon left the restarted extractor draining into live stores"


def test_an_abandon_keeps_the_extractor_queue_and_logs_its_length(
    hub: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ext = hub._concept_extractor
    ticket = hub.on_session_start(owner=object())
    gate = threading.Event()
    monkeypatch.setattr(ext, "_process_capture", lambda memory_id, record: gate.wait(5.0))
    for i in range(3):
        ext.on_memory_captured(f"m{i}", _episode(f"m{i}", "mug"))
    assert _wait_for(lambda: ext._queue.qsize() == 2), "the worker should hold one item, leaving two queued"
    worker = ext._worker

    with caplog.at_level(logging.WARNING, logger="maxim.integration.memory_hub"):
        hub.abandon_session(ticket)
    gate.set()
    assert _wait_for(lambda: not worker.is_alive()), "the stopped worker should exit after its held item"

    assert ext._queue.qsize() == 2, "an abandon must not drop or drain the extractor's queue"
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("ConceptExtractor stopped unflushed, 2 queued" in m for m in messages), messages


def test_an_abandon_leaves_the_capture_workers_running(hub: Any) -> None:
    """S1 is the extractor stop of an end minus its flush, not an end minus the flush: the capture workers belong to
    ``bio_session``, and the embedder is not drained (bio S-2)."""
    ext = hub._concept_extractor
    drained: list[Any] = []
    capture = hub.hippocampus.start_capture_worker()
    ticket = hub.on_session_start(owner=object())
    # Installed after the open: the restore reads ``semantic_enabled`` through the embedder.
    hub.ec._neural_embedder = type("Embedder", (), {"drain": lambda self, *a, **k: drained.append(a) or True})()
    hub.abandon_session(ticket)
    assert not ext.is_running(), "the abandon stops the extractor"
    assert capture.thread.is_alive() and not capture.stop.is_set(), "the abandon stopped a capture worker"
    assert drained == [], "the abandon drained the semantic embedder"


class _Component:
    def __init__(self) -> None:
        self.shutdowns = 0

    def shutdown(self) -> None:
        self.shutdowns += 1


def test_an_abandon_does_not_shut_the_grounder_or_completer_down(hub: Any) -> None:
    """The hub lives on after an abandon and no open restarts these, so a terminal shutdown here would leave the next
    session without them; the normal session end does not stop them either. ``shutdown()`` still does."""
    ticket = hub.on_session_start(owner=object(), live=True)
    grounder, completer = _Component(), _Component()  # installed after the open, whose restore resets the completer
    hub._concept_grounder, hub._pattern_completer = grounder, completer
    ran: list[str] = []
    hub._ownership.defer_until_ended("hub-workers", lambda: ran.append("hub-workers"))
    hub.abandon_session(ticket)
    assert hub._ownership.state == "CLOSED" and ticket.after_steps_dropped and ran == []
    assert (grounder.shutdowns, completer.shutdowns) == (0, 0), "the abandon shut the grounder/completer down"
    hub.shutdown()
    assert (grounder.shutdowns, completer.shutdowns) == (1, 1), "shutdown() keeps the grounder/completer stop"
