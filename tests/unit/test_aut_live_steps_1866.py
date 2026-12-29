"""#1866 PR 3: a run's AUT-live steps run exactly once, never while a registry writer of that run is alive, and are
never dropped (docs/plans/lease_restore_live_aut_approach.md §5, §8, §9, §11).

The invariant's mechanism is ``sim_teardown.RunWriters``: the run's writer threads start through it, and the steps
that act on the AUT's live state (the lease restore, the DN pain-bridge backstop, imagination's tag/decay) are deferred
to the last writer's exit (X) when one is alive at the release. The gate (``AdventureStillEnding``) refuses an
adoption, a talk turn and a rest while that walk is owed or a step of it failed; the console answers 409; the handle
only reports (H, X8), and ``MaximHandle.stop()`` returns False while the walk is owed.
"""

from __future__ import annotations

import ast
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import maxim.simulation.sim_teardown as td
from maxim.exceptions import RUN_REFUSALS, AdventureStillEnding
from maxim.simulation import sim_abort

_SRC = Path(td.__file__).resolve().parents[2]


class _Registry:
    """A stand-in for a ToolRegistry: hashable by identity and weak-referenceable, as the real one is."""


def _gated_writer(writers: td.RunWriters, name: str = "sim.aut") -> tuple[threading.Event, threading.Thread]:
    gate = threading.Event()
    return gate, writers.start_writer(writers.writer_thread(name, gate.wait))


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every AUT-live step function replaced by a recorder (thread-safe append)."""
    calls: list[str] = []
    for step in td.AUT_LIVE_STEPS:
        monkeypatch.setitem(td.STEP_FUNCTIONS, step, lambda *a, _s=step, **k: calls.append(_s))
    return calls


def _items() -> list[tuple[str, tuple[Any, ...]]]:
    return [(step, ()) for step in td.AUT_LIVE_STEPS]


# ── X: the deferred walk at the last writer's exit ─────────────────────────────────────────────────────────────────


def test_a_stopped_run_whose_join_expired_runs_the_walk_at_the_aut_exit(recorded: list[str]) -> None:
    """Row 4: deferred while the AUT runs, then run once, in table order, by its exit."""
    writers = td.RunWriters()
    gate, aut = _gated_writer(writers)
    assert writers.defer(_items()) is True
    assert recorded == [] and writers.pending()
    gate.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0)
    assert recorded == list(td.AUT_LIVE_STEPS) and not writers.pending()


def test_an_abandoned_loop_end_still_runs_the_walk(recorded: list[str]) -> None:
    """Row 5: the writer's target raises (an abandoned loop end re-raised out of ``_aut_worker``); the wrapper's
    ``finally`` still records the exit and runs the walk."""
    writers = td.RunWriters()
    started = threading.Event()
    release = threading.Event()

    def abandoned() -> None:
        started.set()
        release.wait(5.0)
        raise RuntimeError("the loop's end was abandoned")

    aut = writers.start_writer(writers.writer_thread("sim.aut", abandoned))
    started.wait(5.0)
    writers.defer(_items())
    release.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0)
    assert recorded == list(td.AUT_LIVE_STEPS)


def test_the_aut_live_walk_runs_exactly_once(recorded: list[str]) -> None:
    """A barrier stress: two writers exit while two walkers defer; every step runs exactly once, in order."""
    for _ in range(30):
        recorded.clear()
        writers = td.RunWriters()
        g1, w1 = _gated_writer(writers, "sim.aut")
        g2, w2 = _gated_writer(writers, "sim.dm")
        barrier = threading.Barrier(4)

        def exit_(gate: threading.Event) -> None:
            barrier.wait()
            gate.set()

        def walk(steps: tuple[str, ...]) -> None:
            barrier.wait()
            td.walk_steps(steps, lambda _s: [()], bound=None, writers=writers)

        threads = [
            threading.Thread(target=exit_, args=(g1,)),
            threading.Thread(target=exit_, args=(g2,)),
            threading.Thread(target=walk, args=(td.AUT_LIVE_STEPS,)),
            threading.Thread(target=walk, args=(td.AUT_LIVE_STEPS,)),
        ]
        for t in threads:
            t.start()
        for t in (*threads, w1, w2):
            t.join(5.0)
        assert writers.wait_settled(5.0)
        assert recorded == list(td.AUT_LIVE_STEPS), recorded


def test_a_late_defer_runs_once_on_the_caller(recorded: list[str]) -> None:
    """Executor NIT: a defer after the last writer exited runs at once, on the caller's thread."""
    writers = td.RunWriters()
    gate, aut = _gated_writer(writers)
    gate.set()
    aut.join(5.0)
    on: list[str] = []
    real = td.STEP_FUNCTIONS[td.RESTORE_ADOPTED_LEASE]
    td.STEP_FUNCTIONS[td.RESTORE_ADOPTED_LEASE] = lambda *a, **k: (on.append(threading.current_thread().name), real())
    try:
        assert writers.defer(_items()) is False
    finally:
        td.STEP_FUNCTIONS[td.RESTORE_ADOPTED_LEASE] = real
    assert on == [threading.current_thread().name]
    assert recorded.count(td.UNSUBSCRIBE_DN_PAIN_BRIDGE) == 1 and not writers.pending()


def test_a_writer_that_never_started_never_counts_as_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Input 1: a writer is recorded before the real ``start()``; one whose ``start()`` raised is recorded as exited."""
    writers = td.RunWriters()
    thread = writers.writer_thread("sim.aut", lambda: None)

    def cannot_start(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", cannot_start)
    with pytest.raises(RuntimeError):
        writers.start_writer(thread)
    monkeypatch.undo()
    assert not writers.any_alive()


def test_a_failed_step_is_recorded_and_keeps_the_gate_shut(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lease restore that raises is logged by the walker and recorded: the adoption gate stays shut and names it."""

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("restore broke")

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.RESTORE_ADOPTED_LEASE, boom)
    registry = _Registry()
    writers = td.RunWriters()
    td.register_run_writers(registry, writers)
    td.walk_steps((td.RESTORE_ADOPTED_LEASE,), lambda _s: [("adopted", registry, "agent")], bound=None, writers=writers)
    assert td.aut_live_failed(registry) == td.RESTORE_ADOPTED_LEASE
    with pytest.raises(AdventureStillEnding, match="restore_adopted_lease step failed") as e:
        td.refuse_while_adventure_ending("agent", registry)
    assert e.value.failed_step == td.RESTORE_ADOPTED_LEASE


def test_the_imagination_slot_keeps_golden_order(recorded: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Wire SF-5: with no writer alive, imagination keeps its slot after ``CLEANUP_SANDBOX`` on the run thread."""
    order: list[str] = []
    for step in td._RELEASE_STEPS:
        if step not in td.AUT_LIVE_STEPS:
            monkeypatch.setitem(td.STEP_FUNCTIONS, step, lambda *a, _s=step, **k: order.append(_s))
    for step in td.AUT_LIVE_STEPS:
        monkeypatch.setitem(td.STEP_FUNCTIONS, step, lambda *a, _s=step, **k: order.append(_s))
    td.walk_steps(td._RELEASE_STEPS, lambda _s: [()], bound=None, writers=td.RunWriters())
    assert order == list(td._RELEASE_STEPS)


# ── The registry map, the adoption and the gate ────────────────────────────────────────────────────────────────────


def test_adoption_registers_under_the_tool_registry() -> None:
    """X2: ``AgentInstance`` is an ``eq=True`` dataclass, so it is unhashable and cannot key the weak map; the
    adoption registers the run's writers under its tool registry instead."""
    from maxim.runtime.agent_factory import AgentInstance
    from maxim.simulation.orchestrator import _adopt_persistent_agent

    assert AgentInstance.__hash__ is None, "AgentInstance became hashable: the map key could move back to it"
    registry = _Registry()
    instance = SimpleNamespace(
        agent_id="console_agent",
        executor=object(),
        tool_registry=registry,
        memory_hub=SimpleNamespace(agent_id="console_agent"),
        hippocampus=object(),
        nac=object(),
        pain_bus=object(),
    )
    writers = td.RunWriters()
    import maxim.simulation.orchestrator as orch

    orig = orch._CampaignToolLease.snapshot
    orch._CampaignToolLease.snapshot = classmethod(lambda cls, reg: None)  # type: ignore[method-assign]
    try:
        _adopt_persistent_agent(instance, writers)
    finally:
        orch._CampaignToolLease.snapshot = orig  # type: ignore[method-assign]
    assert td.run_writers_for(registry) is writers


def _persistent(registry: Any) -> Any:
    return SimpleNamespace(
        agent_id="console_agent",
        executor=object(),
        tool_registry=registry,
        memory_hub=SimpleNamespace(agent_id="console_agent"),
        hippocampus=object(),
        nac=object(),
        pain_bus=object(),
    )


def test_adoption_refuses_while_a_walk_is_pending() -> None:
    """Row 10/7 (wire SF-1): while the previous run's walk is owed, the adoption refuses before it snapshots."""
    from maxim.simulation.orchestrator import _adopt_persistent_agent

    registry = _Registry()
    previous = td.RunWriters()
    td.register_run_writers(registry, previous)
    gate, aut = _gated_writer(previous)
    previous.defer([(td.RESTORE_ADOPTED_LEASE, (None, registry, "agent"))])  # a no-op restore, owed
    try:
        with pytest.raises(AdventureStillEnding, match="still ending"):
            _adopt_persistent_agent(_persistent(registry), td.RunWriters())
        assert td.run_writers_for(registry) is previous, "a refused adoption registers nothing"
    finally:
        gate.set()
        aut.join(5.0)


def test_new_never_readopts_a_campaign_shaped_registry() -> None:
    """A failed lease step leaves the registry in campaign shape: ``/new`` (a re-adoption) refuses, naming it."""
    from maxim.simulation.orchestrator import _adopt_persistent_agent

    registry = _Registry()
    previous = td.RunWriters()
    previous.record_failure(td.RESTORE_ADOPTED_LEASE)
    td.register_run_writers(registry, previous)
    with pytest.raises(AdventureStillEnding) as e:
        _adopt_persistent_agent(_persistent(registry), td.RunWriters())
    assert e.value.failed_step == td.RESTORE_ADOPTED_LEASE


def test_adventure_still_ending_is_expected_not_a_run_refusal() -> None:
    from maxim.exceptions import EXPECTED_RUN_STOPS, MaximRuntimeError

    assert issubclass(AdventureStillEnding, MaximRuntimeError)
    assert AdventureStillEnding in EXPECTED_RUN_STOPS and AdventureStillEnding not in RUN_REFUSALS


def test_adventure_still_ending_logs_no_error_in_the_ledger_summary() -> None:
    """Y3: the ledger's summary is WARNING for every expected run stop, this one included."""
    assert sim_abort.summary_level(AdventureStillEnding("console_agent")) == logging.WARNING


def test_a_setup_raise_under_a_stop_restores_with_the_instances_own_session_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1, through the ledger: a setup raise with no writer alive restores the lease at once, whatever the stop and
    the session say (H, which skipped under a stop with the instance's session open, no longer restores)."""
    from maxim.utils.cancellation import clear_stop_request, request_stop
    from maxim.utils.deadline import Deadline

    lease = MagicMock()
    lease.restore.return_value = ([], [])
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.RESTORE_ADOPTED_LEASE, SimpleNamespace(lease=lease), "registry", "console_agent")
    request_stop("test", Deadline.after(5.0))
    try:
        ledger.abort(RuntimeError("setup broke"))
    finally:
        clear_stop_request()
    lease.restore.assert_called_once_with("registry")


# ── H reports, never restores ──────────────────────────────────────────────────────────────────────────────────────


def test_h_reports_and_never_restores(caplog: pytest.LogCaptureFixture) -> None:
    """X8: a run that returned without running or deferring its lease restore is an ERROR naming the miss; a pending
    walk is INFO; H itself restores nothing and reads no session."""
    from maxim.console.handle import _report_aut_live

    registry = _Registry()
    instance = MagicMock(tool_registry=registry, agent_id="console_agent")
    missed = td.RunWriters()
    td.register_run_writers(registry, missed)
    with caplog.at_level(logging.INFO, logger="maxim.console.handle"):
        _report_aut_live(instance, None)
    assert "aut_live_lease_missed" in caplog.text
    assert td.aut_live_failed(registry) == td.RESTORE_ADOPTED_LEASE, "a missed restore fails closed"
    caplog.clear()
    owed = td.RunWriters()
    gate, aut = _gated_writer(owed)
    td.register_run_writers(registry, owed)
    td.walk_steps((td.RESTORE_ADOPTED_LEASE,), lambda _s: [(None, registry, "console_agent")], bound=None, writers=owed)
    try:
        with caplog.at_level(logging.INFO, logger="maxim.console.handle"):
            _report_aut_live(instance, missed)
        assert "owed to the AUT loop's exit" in caplog.text and "aut_live_lease_missed" not in caplog.text
    finally:
        gate.set()
        aut.join(5.0)
    assert not instance.memory_hub.mock_calls, "H reads no session"


def test_h_reads_the_current_runs_entry(caplog: pytest.LogCaptureFixture) -> None:
    """Wire: an entry that did not change across the call means this run never adopted; H says nothing."""
    from maxim.console.handle import _report_aut_live

    registry = _Registry()
    earlier = td.RunWriters()  # an earlier run's entry, which never claimed the lease step
    td.register_run_writers(registry, earlier)
    with caplog.at_level(logging.INFO, logger="maxim.console.handle"):
        _report_aut_live(MagicMock(tool_registry=registry), earlier)
    assert caplog.text == ""


def test_every_lease_restore_goes_through_the_walk() -> None:
    """The ``src/``-only census: ``.lease.restore(`` is called in ONE place, the walk's step function."""
    sites = []
    for path in sorted((_SRC / "maxim").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "restore"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "lease"
            ):
                sites.append(path.relative_to(_SRC).as_posix())
    assert sites == ["maxim/simulation/sim_teardown.py"], sites


# ── The handle and the console ─────────────────────────────────────────────────────────────────────────────────────


def _handle_over(registry: Any) -> Any:
    from maxim.console.handle import MaximHandle

    handle = MaximHandle.__new__(MaximHandle)
    handle.agent_id = "console_agent"
    handle.instance = SimpleNamespace(tool_registry=registry)
    handle._stopped = False
    handle._campaign_lock = threading.Lock()
    return handle


def test_talk_and_rest_refuse_while_the_adventure_still_ends() -> None:
    registry = _Registry()
    writers = td.RunWriters()
    gate, aut = _gated_writer(writers)
    td.register_run_writers(registry, writers)
    writers.defer([(td.END_IMAGINATION_SESSION, (None, None, None))])
    handle = _handle_over(registry)
    try:
        assert handle.adventure_still_ending()
        with pytest.raises(AdventureStillEnding):
            handle.talk("hello")
        with pytest.raises(AdventureStillEnding):
            handle.rest()
    finally:
        gate.set()
        aut.join(5.0)
    assert writers.wait_settled(5.0)
    assert not handle.adventure_still_ending(), "the gate opens at the writer's exit"


def test_stop_returns_false_while_the_walk_is_owed_or_failed() -> None:
    """SF-5: ``stop()`` waits for the owed walk within ``deadline.cap(0.5)`` and returns False if it is still owed
    or a step failed."""
    registry = _Registry()
    handle = _handle_over(registry)
    writers = td.RunWriters()
    td.register_run_writers(registry, writers)
    assert handle._wait_for_adventure_walk(None) is True
    gate, aut = _gated_writer(writers)
    writers.defer([(td.END_IMAGINATION_SESSION, (None, None, None))])
    try:
        assert handle._wait_for_adventure_walk(None) is False
    finally:
        gate.set()
        aut.join(5.0)
    assert handle._wait_for_adventure_walk(None) is True
    writers.record_failure(td.RESTORE_ADOPTED_LEASE)
    assert handle._wait_for_adventure_walk(None) is False


class TestConsole409:
    """Q3 (a): talk and rest map ``AdventureStillEnding`` to 409, and the adventure POST checks before it spawns its
    thread, so a run is never "started", then "failed" (wire SF-2, A-S1)."""

    @staticmethod
    def _client() -> Any:
        from fastapi.testclient import TestClient

        from maxim.console.server import build_app

        token = "mxc_" + "t" * 43
        return TestClient(build_app(None, auth_token=token), headers={"Authorization": f"Bearer {token}"})

    def test_talk_maps_to_409(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from maxim.console import server as srv

        class Ending:
            agent_id = "console_agent"

            def talk(self, text: str, **kw: Any) -> Any:
                raise AdventureStillEnding("console_agent")

        monkeypatch.setattr(srv, "_get_handle", lambda: Ending())
        with self._client() as c:
            r = c.post("/api/run", json={"mode": "talk", "input": "hello"})
        assert r.status_code == 409 and "still ending" in r.json()["detail"]
        assert not srv._talk_lock.locked()

    def test_rest_maps_to_409_and_names_a_failed_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from maxim.console import server as srv

        class Failed:
            agent_id = "console_agent"

            def rest(self, **kw: Any) -> Any:
                raise AdventureStillEnding("console_agent", failed_step=td.RESTORE_ADOPTED_LEASE)

        monkeypatch.setattr(srv, "_get_handle", lambda: Failed())
        with self._client() as c:
            r = c.post("/api/run", json={"mode": "rest"})
        assert r.status_code == 409 and "restore_adopted_lease step failed" in r.json()["detail"]

    def test_the_adventure_post_checks_before_it_starts_a_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from maxim.console import server as srv

        registry = _Registry()

        class Ending:
            agent_id = "console_agent"
            instance = SimpleNamespace(tool_registry=registry)

            def raise_if_adventure_still_ending(self) -> None:
                raise AdventureStillEnding("console_agent")

            def play_premise(self, premise: str, **kw: Any) -> Any:  # pragma: no cover
                raise AssertionError("no run starts while the previous one still ends")

        monkeypatch.setattr(srv, "_get_handle", lambda: Ending())
        before = srv._active_run["thread"]
        with self._client() as c:
            r = c.post(
                "/api/run", json={"mode": "adventure", "input": "a heist where the crew must remember the vault code"}
            )
        assert r.status_code == 409 and "a new adventure is unavailable" in r.json()["detail"]
        assert srv._active_run["thread"] is before, "a thread was started"

    def test_a_premise_with_no_arc_is_refused_422_before_the_ending_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from maxim.console import server as srv

        registry = _Registry()

        class Ending:
            agent_id = "console_agent"
            instance = SimpleNamespace(tool_registry=registry)

            def raise_if_adventure_still_ending(self) -> None:
                raise AdventureStillEnding("console_agent")

            def play_premise(self, premise: str, **kw: Any) -> Any:  # pragma: no cover
                raise AssertionError("no run starts while the previous one still ends")

        monkeypatch.setattr(srv, "_get_handle", lambda: Ending())
        before = srv._active_run["thread"]
        with self._client() as c:
            r = c.post("/api/run", json={"mode": "adventure", "input": "a heist"})
        # The request is checked before state: a premise that selects no arc is a 422 even while an adventure ends.
        assert r.status_code == 422 and "selects no builtin narrative arc" in r.json()["detail"]
        assert srv._active_run["thread"] is before, "a thread was started"


# ── #1867 (owner decision 2026-12-07, strict): the session snapshot carries the decay on every path ──────────────


def _snapshot_tail(
    writers: td.RunWriters,
    order: list[str],
    monkeypatch: pytest.MonkeyPatch,
    not_written: tuple[tuple[str, ...]] = ((),),
) -> Any:
    import maxim.simulation.report as report_mod

    monkeypatch.setattr(report_mod, "save_aut_state", lambda **k: order.append("snapshot") or not_written[0])
    nac = MagicMock()
    nac.tag_imagined_links.side_effect = lambda refs: order.append("tag") or 1
    nac.decay_imagined_links.side_effect = lambda f: order.append("decay") or 1
    nac._links = {}
    trigger = MagicMock(imagined_refs=["ghost"])
    trigger.stats.return_value = {}
    fields: dict[str, Any] = {name: None for name in td.SimTail.__dataclass_fields__}
    fields.update(dm_error=[], writers=writers, aut_imagination_trigger=trigger, aut_nac=nac)
    return td.SimTail(**fields)


def test_a_snapshot_skipped_beside_a_live_aut_is_taken_at_its_exit_after_the_decay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopped run whose join expired: imagination's decay is deferred to the AUT's exit, and the session snapshot
    (what --resume-sim and /new read) is taken there, after the decay, never before it."""
    import maxim.simulation.sim_logger as sim_logger

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    writers = td.RunWriters()
    order: list[str] = []
    tail = _snapshot_tail(writers, order, monkeypatch)
    gate, aut = _gated_writer(writers)
    td.walk_steps((td.END_IMAGINATION_SESSION,), lambda s: td._TAIL_RESOURCES[s](tail), bound=None, writers=writers)
    assert td.save_session_aut_state(tail, "s1", str(tmp_path)) is False
    assert order == [], "nothing ran beside the live AUT"
    gate.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0)
    assert order == ["tag", "decay", "snapshot"]


def test_with_no_writer_alive_the_snapshot_follows_the_decay_in_the_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import maxim.simulation.sim_logger as sim_logger

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    writers = td.RunWriters()
    order: list[str] = []
    tail = _snapshot_tail(writers, order, monkeypatch)
    td.walk_steps((td.END_IMAGINATION_SESSION,), lambda s: td._TAIL_RESOURCES[s](tail), bound=None, writers=writers)
    assert td.save_session_aut_state(tail, "s1", str(tmp_path)) is True
    assert order == ["tag", "decay", "snapshot"]


def test_an_owed_walk_counts_as_a_live_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor S3: X runs on the AUT thread after it recorded its exit; the tail's liveness read still says alive
    while the walk drains, so no snapshot or analysis reads stores mid-decay."""
    writers = td.RunWriters()
    inside = threading.Event()
    release = threading.Event()
    monkeypatch.setitem(td.STEP_FUNCTIONS, td.END_IMAGINATION_SESSION, lambda *a, **k: (inside.set(), release.wait(5)))
    tail = SimpleNamespace(writers=writers, aut_thread=None, dm_thread=None)
    gate, aut = _gated_writer(writers)
    writers.defer([(td.END_IMAGINATION_SESSION, ())])
    gate.set()
    assert inside.wait(5.0)
    assert not writers.any_alive() and td._writers_alive(tail), "a draining walk reads as alive"
    release.set()
    aut.join(5.0)
    assert not td._writers_alive(tail)


def test_the_imagination_step_never_saves_the_nac_itself() -> None:
    """The unreachable persistent-agent save is gone: an adopted run never builds a trigger (entity_ref is refused),
    and a throwaway's per-run nac.json is not what resume reads."""
    nac = MagicMock()
    nac.config.persistence_path = "/somewhere/nac.json"
    nac.tag_imagined_links.return_value = 2
    nac.decay_imagined_links.return_value = 2
    trigger = MagicMock(imagined_refs=["ghost"])
    trigger.stats.return_value = {}
    td.end_imagination_session(trigger, nac, None, bound=None)
    nac.save.assert_not_called()


def test_an_adopted_run_never_builds_an_imagination_trigger() -> None:
    """The premise of the line above, pinned by behaviour: a run refuses ``entity_ref`` with ``persistent_agent``
    before it builds anything, and the trigger needs the component registry only ``entity_ref`` creates."""
    from maxim.simulation.orchestrator import start_simulation_mode

    with pytest.raises(ValueError, match="entity_ref is incompatible with persistent_agent"):
        start_simulation_mode(goal="g", persistent_agent=object(), entity_ref="bodies/x")


# ── Interrupts never leave a claimed step unrun, nor a drain stuck ───────────────────────────────────────────────


def test_an_interrupt_mid_walk_still_hands_over_what_it_collected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor S1: the lease restore is collected (a writer is alive), then Ctrl+C lands in CLEANUP_SANDBOX; the
    collected restore is still deferred and runs at the AUT's exit, never claimed-but-dropped."""
    ran: list[str] = []
    monkeypatch.setitem(td.STEP_FUNCTIONS, td.RESTORE_ADOPTED_LEASE, lambda *a, **k: ran.append("restore"))

    def ctrl_c(*a: Any, **k: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.CLEANUP_SANDBOX, ctrl_c)
    writers = td.RunWriters()
    gate, aut = _gated_writer(writers)
    with pytest.raises(KeyboardInterrupt):
        td.walk_steps((td.RESTORE_ADOPTED_LEASE, td.CLEANUP_SANDBOX), lambda _s: [()], bound=None, writers=writers)
    assert writers.pending()
    gate.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0) and ran == ["restore"] and writers.failed() is None


def test_an_interrupt_inside_a_drain_records_the_lease_and_settles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor S2 / wire S1: a Ctrl+C in a late-defer drain on the caller's thread ends the drain: the cut lease
    restore is recorded as failed (the gate stays shut, naming it), and the walk is no longer owed."""

    def ctrl_c(*a: Any, **k: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.RESTORE_ADOPTED_LEASE, ctrl_c)
    writers = td.RunWriters()
    with pytest.raises(KeyboardInterrupt):
        writers.defer(_items())
    assert not writers.pending() and writers.wait_settled(0.1)
    assert writers.failed() == td.RESTORE_ADOPTED_LEASE


def test_only_a_failed_lease_restore_shuts_the_gate(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Architecture S3: a failing DN close or imagination step is an ERROR, not a shut gate with a false reason."""

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("bridge broke")

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.UNSUBSCRIBE_DN_PAIN_BRIDGE, boom)
    registry = _Registry()
    writers = td.RunWriters()
    td.register_run_writers(registry, writers)
    with caplog.at_level(logging.ERROR, logger="maxim.simulation.sim_teardown"):
        td.walk_steps((td.UNSUBSCRIBE_DN_PAIN_BRIDGE,), lambda _s: [("a", "dn")], bound=None, writers=writers)
    assert td.aut_live_failed(registry) is None
    td.refuse_while_adventure_ending("agent", registry)  # does not raise
    assert "unsubscribe_dn_pain_bridge failed" in caplog.text


def test_walking_an_aut_live_step_without_writers_is_a_wrong_arm() -> None:
    """Architecture S1: the routing cannot be skipped by omission."""
    with pytest.raises(td.TeardownArmError, match="no RunWriters"):
        td.walk_steps((td.RESTORE_ADOPTED_LEASE,), lambda _s: [(None, None, None)], bound=None, writers=None)


def test_a_writer_thread_records_itself_however_it_is_started() -> None:
    """Architecture S2: ``writer_thread(...).start()`` records the thread before it starts, so the order rule is in
    the type; a foreign thread is refused by ``start_writer``."""
    writers = td.RunWriters()
    gate = threading.Event()
    thread = writers.writer_thread("sim.aut", gate.wait)
    thread.start()  # not through start_writer
    try:
        assert writers.any_alive()
    finally:
        gate.set()
        thread.join(5.0)
    assert not writers.any_alive()
    with pytest.raises(td.TeardownArmError):
        writers.start_writer(threading.Thread(target=lambda: None))


# ── The orchestrator's DN owner: the backstop step returns the persistent bus to its baseline ──────────────────────


@pytest.mark.parametrize("loop_closed_it", [False, True])
def test_the_dn_backstop_returns_the_persistent_bus_to_its_baseline(loop_closed_it: bool) -> None:
    """Q5 (a): an adopted agent's sim DN whose loop never handed ``bio_session`` its terminal close (a refused
    ``run_loop_stack``, a held session, a raise in setup) leaves its bridge on the PERSISTENT bus; the backstop step
    closes it. After the loop's own close it is a no-op (one unsubscribe in all)."""
    from maxim.default_network import DefaultNetworkConfig
    from maxim.proprioception.pain_bus import PainBus
    from maxim.runtime.bootstrap import build_default_network

    bus = PainBus(_allow_raw=True)
    baseline = len(bus._pain_signal_subs)
    dn = build_default_network(
        nac=MagicMock(),
        maxim=None,
        pain_bus=bus,
        config=DefaultNetworkConfig(enabled=True, publish_actions=False, fear_gate_enabled=False),
        closed_by="session",
    )
    if dn is None or dn.pain_bridge is None:  # pragma: no cover
        pytest.skip("DefaultNetwork unavailable in this environment")
    assert len(bus._pain_signal_subs) > baseline
    if loop_closed_it:
        dn.close()
    td.unsubscribe_dn_pain_bridge(SimpleNamespace(), dn, bound=None)
    assert len(bus._pain_signal_subs) == baseline
    td.unsubscribe_dn_pain_bridge(SimpleNamespace(), dn, bound=None)  # idempotent
    assert len(bus._pain_signal_subs) == baseline


def test_a_defer_during_a_drain_joins_it_and_never_runs_beside_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A defer that arrives while X is draining (no writer alive, a walk running) joins that walk, on X's thread,
    after the step X is running: two AUT-live steps never run at once."""
    writers = td.RunWriters()
    in_step = threading.Event()
    release = threading.Event()
    ran: list[tuple[str, str]] = []
    running: list[int] = []

    def slow(*a: Any, **k: Any) -> None:
        running.append(1)
        assert len(running) == 1, "two AUT-live steps ran at once"
        ran.append((td.RESTORE_ADOPTED_LEASE, threading.current_thread().name))
        in_step.set()
        release.wait(5.0)
        running.pop()

    def quick(*a: Any, **k: Any) -> None:
        assert not running, "the joining step ran beside the draining one"
        ran.append((td.END_IMAGINATION_SESSION, threading.current_thread().name))

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.RESTORE_ADOPTED_LEASE, slow)
    monkeypatch.setitem(td.STEP_FUNCTIONS, td.END_IMAGINATION_SESSION, quick)
    gate, aut = _gated_writer(writers)
    writers.defer([(td.RESTORE_ADOPTED_LEASE, ())])
    gate.set()  # X starts draining on sim.aut and blocks inside the first step
    assert in_step.wait(5.0)
    assert writers.defer([(td.END_IMAGINATION_SESSION, ())]) is True, "a defer during a drain is owed to it"
    assert [s for s, _ in ran] == [td.RESTORE_ADOPTED_LEASE]
    release.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0)
    assert ran == [(td.RESTORE_ADOPTED_LEASE, "sim.aut"), (td.END_IMAGINATION_SESSION, "sim.aut")]


def test_handoff_hands_the_ledgers_writers_to_the_tail() -> None:
    """The tail's release routes by the SAME RunWriters the run's writer threads started through: ``handoff(tail)``
    passes the ledger's, and the run calls it with its SimTail (``setup_abort.handoff(_tail)``)."""
    ledger = sim_abort.SetupAbort()
    tail = SimpleNamespace(writers=None)
    ledger.handoff(tail)
    assert tail.writers is ledger.writers
    import inspect

    import maxim.simulation.orchestrator as orch

    assert "setup_abort.handoff(_tail)" in inspect.getsource(orch.start_simulation_mode)


# ── Delta round: a missed restore fails closed; an owed snapshot is marked ─────────────────────────────────────────


def test_a_missed_lease_restore_fails_closed(caplog: pytest.LogCaptureFixture) -> None:
    """An interrupt between handoff(tail) and the release leaves the restore neither run nor deferred: H records it as
    failed, so the gate shuts and names it, and the next adoption never snapshots a campaign-shaped registry."""
    from maxim.console.handle import _report_aut_live

    registry = _Registry()
    td.register_run_writers(registry, td.RunWriters())  # adopted, never claimed the lease step
    with caplog.at_level(logging.ERROR, logger="maxim.console.handle"):
        _report_aut_live(MagicMock(tool_registry=registry, agent_id="console_agent"), None)
    assert "aut_live_lease_missed" in caplog.text
    with pytest.raises(AdventureStillEnding) as e:
        td.refuse_while_adventure_ending("console_agent", registry)
    assert e.value.failed_step == td.RESTORE_ADOPTED_LEASE


def test_a_deferred_snapshot_is_marked_owed_until_the_late_save_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import maxim.simulation.sim_logger as sim_logger

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    writers = td.RunWriters()
    order: list[str] = []
    tail = _snapshot_tail(writers, order, monkeypatch)
    gate, aut = _gated_writer(writers)
    marker = tmp_path / "s1" / td.AUT_STATE_OWED_FILE
    assert td.save_session_aut_state(tail, "s1", str(tmp_path)) is False
    assert td.save_session_aut_state(tail, "s1", str(tmp_path)) is False  # /new asks again: stored once
    assert marker.exists(), "an owed snapshot leaves its marker"
    gate.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0)
    assert order.count("snapshot") == 1 and not marker.exists()


def test_a_resume_of_an_owed_session_loads_nothing_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The process exited before the AUT did: the marker stays, and --resume-sim stamps every store ``owed``, loads
    none (a partial set is never read as "never written"), and its stamp says the resume did not load."""
    import maxim.utils.paths as paths
    from maxim.simulation.sim_aut_build import _restore_aut_from_session
    from maxim.simulation.report import resume_stamp

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))  # the resume resolves under the data home (#932)
    session = tmp_path / paths.RUN_DIR_KINDS["sim"] / "s1"
    session.mkdir(parents=True)
    (session / td.AUT_STATE_OWED_FILE).write_text("{}")  # unreadable as a store list: every store owed
    (session / "aut_hippocampus.json").write_text("{}")  # a torn set: the exit cut the late save mid-way
    hippo = MagicMock()
    with caplog.at_level(logging.WARNING):
        record = _restore_aut_from_session(
            "s1", persistent_agent=None, aut_hippocampus=hippo, aut_nac=MagicMock(), aut_memory_hub=None
        )
    assert record is not None and set(record["stores"].values()) == {"owed"}
    hippo.load.assert_not_called()
    assert "still owes" in caplog.text
    assert (
        resume_stamp({**record, "context_loaded": True, "context_dir": record["state_dir"]})["resume_loaded"] is False
    )


def test_a_partial_late_save_keeps_the_owed_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A store that fails to save makes the late save incomplete: the marker stays, so the resume reports the state
    as owed rather than reading a missing store as "never written"."""
    import maxim.simulation.sim_logger as sim_logger

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    writers = td.RunWriters()
    order: list[str] = []
    tail = _snapshot_tail(writers, order, monkeypatch, not_written=(("ec",),))
    gate, aut = _gated_writer(writers)
    marker = tmp_path / "s1" / td.AUT_STATE_OWED_FILE
    assert td.save_session_aut_state(tail, "s1", str(tmp_path)) is False
    gate.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0)
    assert order == ["snapshot"] and marker.exists()
    assert json.loads(marker.read_text())["owed"] == ["ec"], "the marker names only the store still owed"


def test_save_aut_state_reports_a_store_it_could_not_write(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from maxim.simulation.report import save_aut_state

    good, bad = MagicMock(), MagicMock()
    bad.save.side_effect = OSError("disk full")
    with caplog.at_level(logging.WARNING):
        assert save_aut_state(hippocampus=None, nac=good, ec=bad, base_dir=str(tmp_path), session_id="s") == ("ec",)
    good.save.assert_called_once()
    assert "AUT EC not saved" in caplog.text
    assert save_aut_state(hippocampus=None, nac=good, base_dir=str(tmp_path), session_id="s") == ()


def test_a_partial_save_still_carries_what_landed_to_new(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Delta round 3: a store that fails to save makes the snapshot incomplete but still TAKEN, so /new carries the
    stores that landed (its restore stamps the failed one missing and warns), rather than starting blank in silence."""
    import maxim.simulation.sim_logger as sim_logger
    from maxim.simulation.orchestrator import _save_for_new

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    order: list[str] = []
    tail = _snapshot_tail(td.RunWriters(), order, monkeypatch, not_written=(("ec",),))
    tail.persistent_agent = None
    tail.aut_memory_hub = None
    from maxim.simulation.report import SimulationReport

    report = SimulationReport(session_id="s1")
    assert _save_for_new(tail, report, str(tmp_path)) == "s1"
    assert order == ["snapshot"]


def test_a_resume_loads_the_stores_a_partial_save_wrote_and_owes_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delta round 4, one rule: the marker names exactly the stores still owed. /new and --resume-sim load the stores
    that landed and stamp the named one owed (the carry-shortfall warning fires), never all-or-nothing."""
    import maxim.utils.paths as paths
    from maxim.simulation.sim_aut_build import _restore_aut_from_session

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))  # the resume resolves under the data home (#932)
    session = tmp_path / paths.RUN_DIR_KINDS["sim"] / "s1"
    session.mkdir(parents=True)
    td._write_aut_state_owed(session / td.AUT_STATE_OWED_FILE, ("ec",))
    (session / "aut_hippocampus.json").write_text("{}")
    (session / "aut_nac.json").write_text("{}")
    hippo, nac = MagicMock(), MagicMock()
    nac._links = {}
    hippo.__len__ = lambda self: 0
    hub = SimpleNamespace(ec=MagicMock(), atl=None)
    record = _restore_aut_from_session(
        None, persistent_agent=None, aut_hippocampus=hippo, aut_nac=nac, aut_memory_hub=hub, carry_from="s1"
    )
    assert record is not None
    assert record["stores"]["hippocampus"] == "loaded" and record["stores"]["nac"] == "loaded"
    assert record["stores"]["ec"] == "owed"
    hub.ec.load.assert_not_called()


def test_the_inline_race_and_a_partial_save_end_with_a_marker_owing_only_what_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delta round 4, scenario A: the writers exit between the liveness check and after_walk, so the late save runs
    inline; a partial save leaves a marker naming only the failed store, never one owing everything."""
    import maxim.simulation.sim_logger as sim_logger

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    writers = td.RunWriters()
    order: list[str] = []
    tail = _snapshot_tail(writers, order, monkeypatch, not_written=(("ec",),))
    checks = iter([True])  # alive at the first check only; after_walk then finds none alive and runs it inline
    monkeypatch.setattr(td, "_writers_alive", lambda t: next(checks, False))
    assert td.save_session_aut_state(tail, "s1", str(tmp_path)) is True
    marker = tmp_path / "s1" / td.AUT_STATE_OWED_FILE
    assert json.loads(marker.read_text())["owed"] == ["ec"]


@pytest.mark.parametrize("branch", ["persistent_agent", "no_aut_stores"])
def test_owed_stores_are_owed_on_every_restore_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, branch: str
) -> None:
    """Delta round 5: the two early branches (an adopted agent; a run with no AUT hippocampus or NAc) stamp an owed
    store ``owed`` too, never ``absent``, which the resume stamp would read as loaded."""
    import maxim.utils.paths as paths
    from maxim.simulation.sim_aut_build import _restore_aut_from_session
    from maxim.simulation.report import resume_stamp

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))  # the resume resolves under the data home (#932)
    session = tmp_path / paths.RUN_DIR_KINDS["sim"] / "s1"
    session.mkdir(parents=True)
    td._write_aut_state_owed(session / td.AUT_STATE_OWED_FILE, td.AUT_STATE_STORES)
    kwargs: dict[str, Any] = {
        "persistent_agent": None,
        "aut_hippocampus": None,
        "aut_nac": None,
        "aut_memory_hub": None,
    }
    if branch == "persistent_agent":
        kwargs.update(persistent_agent=object(), aut_hippocampus=MagicMock(), aut_nac=MagicMock())
    record = _restore_aut_from_session("s1", **kwargs)
    assert record is not None and set(record["stores"].values()) == {"owed"}
    assert (
        resume_stamp({**record, "context_loaded": True, "context_dir": record["state_dir"]})["resume_loaded"] is False
    )


@pytest.mark.parametrize("owed", ['"nac"', '["nac", "bogus"]', "null"])
def test_a_malformed_marker_owes_every_store(tmp_path: Path, owed: str) -> None:
    """Delta round 5: a string, an unknown store name or a null fails closed (every store owed), never open."""
    (tmp_path / td.AUT_STATE_OWED_FILE).write_text('{"_format_version": "1.0", "owed": ' + owed + "}")
    assert td.read_aut_state_owed(tmp_path) == frozenset(td.AUT_STATE_STORES)


# ── the remaining branches of RunWriters, the outcome read and the owed marker ─────────────────────────────────────


def test_an_empty_defer_stores_nothing() -> None:
    """``defer`` with no items stores no walk: nothing is owed and the gate stays open."""
    writers = td.RunWriters()
    gate, aut = _gated_writer(writers)
    try:
        assert writers.defer([]) is False
        assert not writers.pending()
    finally:
        gate.set()
        aut.join(5.0)


def test_an_interrupt_before_the_lease_restore_records_the_dropped_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Ctrl+C in an earlier step of the drain drops the lease restore queued behind it: the drop is recorded as a
    failed restore, so the gate stays shut and names it, never reads as nothing owed."""
    ran: list[str] = []

    def ctrl_c(*a: Any, **k: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.UNSUBSCRIBE_DN_PAIN_BRIDGE, ctrl_c)
    monkeypatch.setitem(td.STEP_FUNCTIONS, td.RESTORE_ADOPTED_LEASE, lambda *a, **k: ran.append("lease"))
    writers = td.RunWriters()
    with pytest.raises(KeyboardInterrupt):
        writers.defer([(td.UNSUBSCRIBE_DN_PAIN_BRIDGE, ()), (td.RESTORE_ADOPTED_LEASE, ())])
    assert ran == [], "the lease restore never ran"
    assert writers.failed() == td.RESTORE_ADOPTED_LEASE
    assert not writers.pending() and writers.wait_settled(0.1)


def test_a_failing_after_walk_callback_is_logged_and_never_raises(caplog: pytest.LogCaptureFixture) -> None:
    """A callback after the walk (the late session snapshot) that raises is logged at its site; the caller's thread
    (or the AUT thread's exit) does not raise out of it."""

    def boom() -> None:
        raise RuntimeError("snapshot broke")

    writers = td.RunWriters()
    with caplog.at_level(logging.DEBUG):
        assert writers.after_walk(boom) is False  # nothing alive: runs now, on the caller
    assert "RunWriters.after_walk" in caplog.text


def test_a_wrong_arm_inside_a_step_is_raised_not_recorded_as_a_failed_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``TeardownArmError`` from a step is a programming error: it propagates as itself, and is not recorded as a
    failed lease restore (that would shut the agent's gate with a false reason)."""

    def wrong_arm(*a: Any, **k: Any) -> None:
        raise td.TeardownArmError("armed wrong")

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.RESTORE_ADOPTED_LEASE, wrong_arm)
    writers = td.RunWriters()
    with pytest.raises(td.TeardownArmError, match="armed wrong"):
        td.walk_steps((td.RESTORE_ADOPTED_LEASE,), lambda _s: [(None, None, None)], bound=None, writers=writers)
    assert writers.failed() is None


def test_the_outcome_reads_failed_when_the_claimed_restore_failed() -> None:
    """H's outcome for a run that claimed its lease restore and failed it is ``"failed"`` (the gate is shut), not
    ``"owed"`` or ``"done"``."""
    registry = _Registry()
    writers = td.RunWriters()
    td.register_run_writers(registry, writers)
    assert writers.claim(td.RESTORE_ADOPTED_LEASE)
    writers.record_failure(td.RESTORE_ADOPTED_LEASE)
    assert td.aut_live_outcome(registry, None) == "failed"


def test_h_logs_an_error_for_a_failed_restore(caplog: pytest.LogCaptureFixture) -> None:
    """H reports a failed lease restore as an ERROR naming the refusal; it restores nothing itself."""
    from maxim.console.handle import _report_aut_live

    registry = _Registry()
    writers = td.RunWriters()
    td.register_run_writers(registry, writers)
    writers.claim(td.RESTORE_ADOPTED_LEASE)
    writers.record_failure(td.RESTORE_ADOPTED_LEASE)
    with caplog.at_level(logging.INFO, logger="maxim.console.handle"):
        _report_aut_live(MagicMock(tool_registry=registry, agent_id="console_agent"), None)
    [rec] = [r for r in caplog.records if "failed its tool-lease restore" in r.getMessage()]
    assert rec.levelno == logging.ERROR
    assert td.aut_live_failed(registry) == td.RESTORE_ADOPTED_LEASE


def test_a_tail_without_writers_reads_liveness_from_its_threads() -> None:
    """A tail with no ``RunWriters`` (a path that never armed one) falls back to its AUT/DM threads' liveness."""
    gate = threading.Event()
    aut = threading.Thread(target=gate.wait, daemon=True)
    aut.start()
    try:
        assert td._writers_alive(SimpleNamespace(writers=None, aut_thread=aut, dm_thread=None))
    finally:
        gate.set()
        aut.join(5.0)
    assert not td._writers_alive(SimpleNamespace(writers=None, aut_thread=aut, dm_thread=None))


def test_a_snapshot_beside_a_live_thread_without_writers_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With no ``RunWriters`` to defer to, a snapshot beside a live AUT thread is skipped with a WARNING (it would read
    the stores mid-write), returns False and leaves no owed marker."""
    import maxim.simulation.report as report_mod

    saved: list[str] = []
    monkeypatch.setattr(report_mod, "save_aut_state", lambda **k: saved.append("snapshot") or ())
    gate = threading.Event()
    aut = threading.Thread(target=gate.wait, daemon=True)
    aut.start()
    fields: dict[str, Any] = {name: None for name in td.SimTail.__dataclass_fields__}
    fields.update(dm_error=[], writers=None, aut_thread=aut)
    try:
        with caplog.at_level(logging.WARNING, logger="maxim.simulation.sim_teardown"):
            assert td.save_session_aut_state(td.SimTail(**fields), "s1", str(tmp_path)) is False
    finally:
        gate.set()
        aut.join(5.0)
    assert saved == []
    assert "AUT state snapshot skipped" in caplog.text
    assert not (tmp_path / "s1" / td.AUT_STATE_OWED_FILE).exists()


def test_an_unwritable_owed_marker_is_a_warning_not_a_raise(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The marker's directory cannot be made (a file sits where it goes): the writer WARNs and returns, so the late
    save or the deferral that called it carries on."""
    blocker = tmp_path / "session"
    blocker.write_text("not a directory")
    with caplog.at_level(logging.WARNING, logger="maxim.simulation.sim_teardown"):
        td._write_aut_state_owed(blocker / td.AUT_STATE_OWED_FILE, td.AUT_STATE_STORES)
    assert "Could not write the owed-snapshot marker" in caplog.text
