"""#1866 PR 1b: one consumer per ConceptExtractor, an atomic ATL find-or-create, and a hand-over that learns its outcome.

docs/plans/lease_restore_live_aut_approach.md §6:
- B1: each worker thread has its own stop Event, so a restart after a ``shutdown(timeout=0)`` starts a new worker
  instead of reviving (and then losing) the old one;
- X6: ``is_running()`` is False for a worker told to stop, even while it is still alive;
- X3: a consumer lock keeps at most one ``_process_capture`` in progress, and ``paused()`` holds it across the hub's
  ATL reload, so a stale worker's item lands once, in the reloaded store;
- bio S-1: the hub restarts the extractor AFTER the reverse-index rebuild and the prune, inside the pause;
- Y4: ``ATL.find_or_create`` and ``ATL.find_or_define_relationship`` are one write section each;
- S2: a shutdown that hands its after-steps to a loop's session end waits on THAT generation and learns whether the
  steps ran.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.memory.atl import ATL, ATLConfig
from maxim.memory.concept_extractor import ConceptExtractor
from maxim.memory.cross_layer import CrossLayerGraph
from maxim.memory.types import Action, Context, Decision, EpisodicMemory, Outcome, Perception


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


def _wait_for(predicate: Any, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture
def atl() -> ATL:
    return ATL(ATLConfig(persistence_path=None))


@pytest.fixture
def extractor(atl: ATL) -> Any:
    ext = ConceptExtractor(atl=atl, cross_layer=CrossLayerGraph(layers={"atl": atl}), scn=None)
    yield ext
    ext.shutdown(timeout=2.0)


# ── B1 and X6: the per-thread stop Event ─────────────────────────────────────────────────────────────────────────────


def test_a_zero_timeout_stop_then_reopen_leaves_the_worker_running(extractor: Any) -> None:
    """The old shared flag: the restart saw the old thread alive and started none, then the old one exited on the flag
    it never saw cleared, so a persistent agent's next session had no extraction at all."""
    stale = extractor._worker
    extractor.shutdown(timeout=0)
    extractor.restart_worker()
    time.sleep(1.0)  # past the old worker's 0.5 s get() timeout
    assert extractor.is_running()
    assert extractor._worker.is_alive()
    # The stale worker exits on ITS OWN Event: a restart that cleared a shared flag would revive it beside the new one.
    assert extractor._worker is not stale
    assert not stale.is_alive()


def test_is_running_is_false_for_a_worker_told_to_stop(extractor: Any) -> None:
    extractor.shutdown(timeout=0)
    assert extractor._worker.is_alive()  # still in its get() timeout
    assert extractor.is_running() is False


# ── X3: one consumer ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_at_most_one_process_capture_is_active(extractor: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale worker mid-item and a fresh one: the consumer lock keeps them to one item at a time."""
    active, peak, release = [0], [0], threading.Event()
    guard = threading.Lock()

    def slow(memory_id: str, record: Any) -> None:
        with guard:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        release.wait(2.0)
        with guard:
            active[0] -= 1

    monkeypatch.setattr(extractor, "_process_capture", slow)
    extractor.on_memory_captured("m1", _episode("m1", "cup"))
    assert _wait_for(lambda: active[0] == 1)
    extractor.shutdown(timeout=0)  # the first worker is now stale, mid-item
    assert extractor.restart_worker() is True
    extractor.on_memory_captured("m2", _episode("m2", "plate"))
    time.sleep(0.6)  # the new worker has taken m2
    assert peak[0] == 1
    release.set()
    assert extractor.flush(timeout=3.0)
    assert peak[0] == 1


def test_a_stale_workers_item_lands_once_in_the_reloaded_atl(extractor: Any, atl: ATL) -> None:
    """The item a worker holds while the store is cleared and reloaded lands after the reload, once: never in the
    store being cleared (where the reload would lose it), never re-queued behind newer captures."""
    with extractor.paused():
        extractor.on_memory_captured("m1", _episode("m1", "kettle"))
        assert _wait_for(lambda: extractor._queue.empty())  # the worker has taken it, and waits on the lock
        extractor.shutdown(timeout=0)  # stale now, still holding m1
        atl.load_state(ATL(ATLConfig(persistence_path=None)).dump())  # the reload: clear, then restore (empty)
        extractor.restart_worker()
    assert extractor.flush(timeout=3.0)
    assert [c.name for c in atl.recall(limit=10, name="kettle")] == ["kettle"]


def test_paused_holds_the_non_reentrant_consumer_lock(extractor: Any) -> None:
    """``paused()`` holds a plain Lock, so a re-entry would deadlock. That the hub's reload calls nothing that takes it
    is pinned by ``_run_reload``'s deadlock assert in the two hub tests below."""
    with extractor.paused():
        assert extractor._consume_lock.locked()
        assert extractor._consume_lock.acquire(timeout=0.05) is False


def test_a_pool_relationship_job_waits_out_the_pause(atl: ATL) -> None:
    """The relationship half of an item, run on the worker pool, takes the consumer lock: it neither lands in the
    store being reloaded nor defines edges between concepts the reloaded store no longer holds (bio review)."""
    jobs: list[Any] = []
    pool = SimpleNamespace(submit=lambda **kw: jobs.append(kw["fn"]))
    ext = ConceptExtractor(atl=atl, cross_layer=CrossLayerGraph(layers={"atl": atl}), worker_pool=pool)
    try:
        ext.on_memory_captured("m1", _episode("m1", "cup", "plate"))
        assert ext.flush(timeout=3.0) and len(jobs) == 1
        ran = threading.Event()
        with ext.paused():
            threading.Thread(target=lambda: (jobs[0](), ran.set()), daemon=True).start()
            assert not ran.wait(0.3)  # blocked behind the pause
        assert ran.wait(3.0)
    finally:
        ext.shutdown(timeout=2.0)


def test_concurrent_substrate_activation_makes_one_concept(atl: ATL, monkeypatch: pytest.MonkeyPatch) -> None:
    """``activate_substrate_node`` from two percept threads on one new node: one store, one capture callback."""
    import maxim.memory.atl as atl_module

    barrier = threading.Barrier(2, timeout=0.5)
    real_concept = atl_module.Concept

    def concept_after_both_missed(*args: Any, **kwargs: Any) -> Any:
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return real_concept(*args, **kwargs)

    monkeypatch.setattr(atl_module, "Concept", concept_after_both_missed)
    stored: list[str] = []
    atl.register_capture_callback(lambda cid, _rec: stored.append(cid))
    threads = [
        threading.Thread(target=atl.activate_substrate_node, args=("node-1", "a red cup", "vision")) for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
    assert stored == ["node-1"]
    assert atl.stats()["concepts_stored"] == 1


# ── The hub's reload (X3 and bio S-1) ────────────────────────────────────────────────────────────────────────────────


def _agent(home: Path) -> Any:
    from maxim.runtime.agent_factory import AgentConfig, AgentFactory
    from maxim.tools.registry import ToolRegistry

    config = AgentConfig(
        agent_id="consumer_agent",
        role="pc",
        persistence_dir=str(home / "consumer_agent"),
        with_bio_stack=True,
        with_executor=False,
        policy=None,
        with_pain_bridge=False,
        with_fear_gate=False,
    )
    return AgentFactory(base_data_dir=home).create_full_agent(config, tool_registry=ToolRegistry(), auto_load=True)


def _record_reload(hub: Any, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """Each reload step's name and whether the consumer lock was held when it ran."""
    ext = hub._concept_extractor
    calls: list[tuple[str, bool]] = []

    def spy(name: str, original: Any) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls.append((name, ext._consume_lock.locked()))
            return original(*args, **kwargs)

        return wrapped

    # The reloads themselves (architecture review): the ATL's load_safe runs here, since the fixture's ATL was not
    # restored at construction.
    monkeypatch.setattr(hub.atl, "load_safe", spy("atl", hub.atl.load_safe))
    monkeypatch.setattr(hub.angular_gyrus, "load", spy("ag", hub.angular_gyrus.load))
    monkeypatch.setattr(hub._cross_layer, "load", spy("cross_layer", hub._cross_layer.load))
    monkeypatch.setattr(ext, "rebuild_reverse_index", spy("rebuild", ext.rebuild_reverse_index))
    monkeypatch.setattr(hub, "_prune_dangling_refs", spy("prune", hub._prune_dangling_refs))
    monkeypatch.setattr(hub, "start_background_workers", spy("restart", hub.start_background_workers))
    return calls


def _run_reload(hub: Any) -> None:
    done = threading.Event()

    def body() -> None:
        hub._reload_concept_stores({})
        done.set()

    threading.Thread(target=body, daemon=True).start()
    assert done.wait(10.0), "the reload deadlocked: something inside paused() took the consumer lock"


def test_no_item_is_processed_during_the_atl_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inst = _agent(tmp_path)
    try:
        hub = inst.memory_hub
        calls = _record_reload(hub, monkeypatch)
        _run_reload(hub)
        assert [name for name, _locked in calls][:3] == ["atl", "ag", "cross_layer"], calls
        assert all(locked for _name, locked in calls), calls
        assert not hub._concept_extractor._consume_lock.locked()
    finally:
        inst.shutdown()


def test_the_extractor_restarts_after_the_reverse_index_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inst = _agent(tmp_path)
    try:
        hub = inst.memory_hub
        calls = _record_reload(hub, monkeypatch)
        _run_reload(hub)
        assert [name for name, _locked in calls][3:] == ["rebuild", "prune", "restart"]
    finally:
        inst.shutdown()


def test_the_tracer_counts_find_or_creates_lookup(atl: ATL) -> None:
    """find_or_create looks up inside its own write section, not through the wrapped recall (#1866 PR 1b)."""
    from maxim.memory.atl_tracer import ATLTracer

    tracer = ATLTracer(atl)
    atl.find_or_create(name="spoon", category="object")  # a miss: one lookup, one store
    atl.find_or_create(name="spoon", category="object")  # a hit: one lookup
    assert tracer._recall_count == 2
    assert tracer._store_count == 1


def test_an_existing_edge_past_the_twentieth_of_its_type_is_reinforced_not_duplicated(atl: ATL) -> None:
    source, _ = atl.find_or_create(name="kitchen", category="location")
    targets = [atl.find_or_create(name=f"thing{i}", category="object")[0] for i in range(25)]
    for target in targets:
        assert atl.find_or_define_relationship(source, target, "RELATED_TO") is True
    assert atl.find_or_define_relationship(source, targets[-1], "RELATED_TO") is False
    edges = [o for o, _r in atl.find_by_relationship(source, rel_type="RELATED_TO", limit=100) if o == targets[-1]]
    assert edges == [targets[-1]]


# ── Y4: atomic find-or-create and edge create ────────────────────────────────────────────────────────────────────────


def test_concurrent_find_or_create_makes_one_concept(atl: ATL, monkeypatch: pytest.MonkeyPatch) -> None:
    """The barrier sits right after the lookup: a lookup outside the write section (a recall, then a store) lets both
    threads miss before either stores, and both create. Under one write section the second waits for the lock, the
    barrier breaks, and it then finds the first's concept."""
    barrier = threading.Barrier(2, timeout=0.5)
    real_lookup = atl._recall_locked

    def lookup_then_wait(*args: Any, **kwargs: Any) -> Any:
        found = real_lookup(*args, **kwargs)
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return found

    monkeypatch.setattr(atl, "_recall_locked", lookup_then_wait)
    results: list[tuple[str, bool]] = []
    threads = [
        threading.Thread(target=lambda: results.append(atl.find_or_create(name="mug", category="object")))
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
    assert len(atl.recall(limit=10, name="mug", category="object")) == 1
    assert sorted(created for _cid, created in results) == [False, True]
    assert len({cid for cid, _created in results}) == 1


def test_concurrent_edge_creation_makes_one_edge(extractor: Any, atl: ATL, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two episodes naming the same goal and action, on two pool threads: one edge, the second reinforces it."""
    goal_id, _ = atl.find_or_create(name="brew", category="goal")
    action_id, _ = atl.find_or_create(name="pour", category="action")
    barrier = threading.Barrier(2, timeout=0.5)
    real_define = atl.semantics.define

    def define_after_both_looked(*args: Any, **kwargs: Any) -> bool:
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return real_define(*args, **kwargs)

    monkeypatch.setattr(atl.semantics, "define", define_after_both_looked)
    pair = [(goal_id, "brew", "goal"), (action_id, "pour", "action")]
    threads = [threading.Thread(target=extractor._form_inline_relationships, args=(list(pair),)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
    edges = [other for other, _rel in atl.find_by_relationship(goal_id, rel_type="HAS_PART") if other == action_id]
    assert edges == [action_id]


# ── S2: the hand-over learns its generation's outcome ────────────────────────────────────────────────────────────────


class _HandOverHub:
    """A hub whose loop-held session ends (or is abandoned) while the shutdown hands its after-steps over."""

    def __init__(self, *, abandon: bool) -> None:
        from maxim.integration.session_ownership import SessionOwnership

        self.ownership = SessionOwnership()
        self.loop_ticket = self.ownership.claim(owner="loop-1", live=True)
        self._abandon = abandon

    def holds_session(self, ticket: Any) -> bool:
        return False

    def _hand_over(self, name: str, step: Any) -> Any:
        defer = getattr(self.ownership, "defer_until_ended_ticket", None)
        if defer is not None:
            handed_to = defer(name, step)
        else:  # the pre-S2 ledger, so the red run exercises main's real wait path
            handed_to = self.ownership.current if self.ownership.defer_until_ended(name, step) else None
        if self._abandon:
            assert self.ownership.begin_end(self.loop_ticket)  # the ledger half of ``MemoryHub._abandon_ending``
            self.ownership.finish_end(self.loop_ticket, run_after_steps=False)
        else:
            assert self.ownership.begin_end(self.loop_ticket)
            self.ownership.finish_end(self.loop_ticket)
            self.ownership.claim(owner="loop-2", live=True)  # the next run opens before the closer looks
        return handed_to

    def run_after_session_end_ticket(self, name: str, step: Any) -> Any:
        return self._hand_over(name, step)

    def run_after_session_end(self, name: str, step: Any) -> bool:  # the pre-S2 seam, for the red run
        return self._hand_over(name, step) is not None

    def wait_session_ended(self, *, deadline_s: float | None = None) -> bool:
        return self.ownership.wait_ended(deadline_s=deadline_s)


def _closer() -> Any:
    from maxim.runtime.agent_factory import AgentInstance

    ns = SimpleNamespace(agent_id="closer", _session_ticket=None, after_steps_ran=[])
    ns._after_session_end = lambda hub: ns.after_steps_ran.append(hub)
    ns._await_handed_over_end = lambda handed_to, wait_s: AgentInstance._await_handed_over_end(ns, handed_to, wait_s)
    return ns, AgentInstance._end_or_hand_over


def test_the_waiter_waits_for_the_generation_it_handed_to() -> None:
    """The steps ran at generation 1's end. A wait on whatever is current found generation 2 (OPEN, live), timed out,
    and reported the end as not reached."""
    from maxim.utils.deadline import Deadline

    hub = _HandOverHub(abandon=False)
    ns, end_or_hand_over = _closer()
    assert end_or_hand_over(ns, hub, "full", None, Deadline.after(0.3)) is True
    assert ns.after_steps_ran == [hub]  # run once, by generation 1's end


def test_an_abandoned_generation_reports_its_dropped_after_steps_to_the_waiter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An abandon drops the after-steps; the closer used to see "no session" and report success."""
    from maxim.utils.deadline import Deadline

    hub = _HandOverHub(abandon=True)
    ns, end_or_hand_over = _closer()
    with caplog.at_level(logging.WARNING):
        assert end_or_hand_over(ns, hub, "full", None, Deadline.after(0.3)) is False
    assert ns.after_steps_ran == []
    assert "session_after_steps_dropped" in caplog.text


def test_finish_end_marks_dropped_steps_only_for_an_abandon() -> None:
    from maxim.integration.session_ownership import SessionOwnership

    own = SessionOwnership()
    ended = own.claim(owner="a", live=True)
    assert own.begin_end(ended)
    own.finish_end(ended)
    assert ended.after_steps_dropped is False
    abandoned = own.claim(owner="b", live=True)
    assert own.begin_end(abandoned)
    own.finish_end(abandoned, run_after_steps=False)
    assert abandoned.after_steps_dropped is True
    stale = own.claim(owner="c", live=True)
    own.finish_end(stale, run_after_steps=False)  # never began its end: nothing changes (bio N1)
    assert stale.after_steps_dropped is False
