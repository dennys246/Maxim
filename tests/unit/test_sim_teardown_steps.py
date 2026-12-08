"""The run's teardown as one step table (#1839 PR A; docs/plans/orchestrator_simrun_approach.md §8.2–§8.5).

``sim_teardown.TEARDOWN_STEPS`` is what a run releases at its end, in order. ``_wait_for_run`` and
``release_run_resources`` walk it, and the setup-abort ledger (PR B) will walk it too, so the order lives in one
place. PR A also adds two behaviours, each tested here:

- the plan writers stop (#1263): every ``MaximAgent`` starts a ``plan-logger`` and a ``plan-dashboard`` thread with
  no stop API, and a sim builds two agents per run, so every run in one process left four threads alive;
- the roundup clears the LLM cancellation on every path: today only a run with a router under its cost ceiling
  clears it, so any other run left the process-wide flag set and the next LLM call raised ``BackendDown``.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from maxim.agents.bus import AgentBus, PhaseStarted, PlanCreated
from maxim.planning.plan_dashboard import PlanDashboard
from maxim.planning.plan_logger import PlanLogger
from maxim.utils.cancellation import request_stop
from maxim.utils.deadline import Deadline

# ── The table ──────────────────────────────────────────────────────────────────────────────────────────────────────


def test_every_step_has_one_function_and_tail_resources_and_the_two_walks_split_the_table() -> None:
    import inspect

    import maxim.simulation.sim_teardown as teardown

    from maxim.simulation.sim_abort import ABORT_ONLY_STEPS

    # The tail's steps, plus the abort-only steps only the setup-abort ledger walks (#1839 PR B, test_sim_abort.py).
    abort_only = {step for step, _, _ in ABORT_ONLY_STEPS}
    assert set(teardown.STEP_FUNCTIONS) == set(teardown.TEARDOWN_STEPS) | abort_only
    assert set(teardown.TEARDOWN_STEPS) == set(teardown._TAIL_RESOURCES)
    assert len(set(teardown.TEARDOWN_STEPS)) == len(teardown.TEARDOWN_STEPS), "a step is listed twice"
    assert teardown._WAIT_STEPS + teardown._RELEASE_STEPS == teardown.TEARDOWN_STEPS
    assert teardown._WAIT_STEPS[0] == teardown.JOIN_STDIN_READER, "the stdin reader is joined first (#1541)"
    assert teardown._WAIT_STEPS[-1] == teardown.STOP_PLAN_THREADS
    assert teardown.TEARDOWN_STEPS[-1] == teardown.STOP_SIM_LOGGING, "every step before it logs into the run's file"
    # ONE shape for every step (PR B's ledger calls the same functions over the resources it armed)
    for step, fn in teardown.STEP_FUNCTIONS.items():
        assert fn.__name__ == step, step
        params = inspect.signature(fn).parameters
        assert "bound" in params and params["bound"].kind is inspect.Parameter.KEYWORD_ONLY, step
        # #1866 PR 3: the walker routes the AUT-live steps (RunWriters), so no step takes or reads a liveness flag
        assert "aut_running" not in params, step


def _recording_tail(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[tuple[str, tuple, dict]]]:
    import maxim.simulation.sim_logger as sim_logger
    import maxim.simulation.sim_teardown as teardown

    calls: list[tuple[str, tuple, dict]] = []
    monkeypatch.setattr(sim_logger, "display_status", lambda msg, *a, **k: calls.append(("status", (msg,), {})))
    for step in teardown.TEARDOWN_STEPS:
        monkeypatch.setitem(teardown.STEP_FUNCTIONS, step, lambda *a, _step=step, **k: calls.append((_step, a, k)))
    fields: dict[str, Any] = {name: None for name in teardown.SimTail.__dataclass_fields__}
    fields.update(
        aut_llm_worker="aut-worker",
        orch_llm_worker="orch-worker",
        aut_agent="aut-agent",
        orch_agent="orch-agent",
        spawn_tool="spawn-tool",
        dm_error=[],
        writers=teardown.RunWriters(),  # the ledger's, handed over at handoff (#1866 PR 3)
    )
    return teardown.SimTail(**fields), calls


def _live_writer(writers: Any) -> tuple[threading.Event, threading.Thread]:
    """A registry writer of the run that runs until its event is set."""
    gate = threading.Event()
    return gate, writers.start_writer(writers.writer_thread("sim.dm", gate.wait))


@pytest.mark.parametrize("stopped", [False, True])
def test_the_run_end_performs_exactly_the_table_in_order(monkeypatch: pytest.MonkeyPatch, stopped: bool) -> None:
    """The drift test's order half: ``_wait_for_run`` then ``release_run_resources`` perform the steps of
    ``TEARDOWN_STEPS`` and nothing else, in its order, on both the normal and the stopped tail, with each step's status
    line where the run printed it before the table. On the stopped tail a writer is still alive, so the AUT-live
    steps are deferred (#1866 PR 3) and run at its exit, in their order: the run's steps are still the table's."""
    import maxim.simulation.sim_teardown as teardown

    tail, calls = _recording_tail(monkeypatch)
    bound = Deadline.after(5.0) if stopped else None
    tail.writers = teardown.RunWriters()
    gate = None
    if stopped:
        gate, writer = _live_writer(tail.writers)
    teardown._wait_for_run(tail, bound=bound)
    teardown.release_run_resources(tail)
    if stopped:
        released = [c[0] for c in calls if c[0] != "status"]
        assert not set(released) & set(teardown.AUT_LIVE_STEPS), "an AUT-live step ran beside a live writer"
        assert tail.writers.pending()
        assert gate is not None
        gate.set()
        writer.join(5.0)
        assert not tail.writers.pending()
    steps = [c for c in calls if c[0] != "status"]
    performed = [step for i, (step, _, _) in enumerate(steps) if i == 0 or steps[i - 1][0] != step]
    expected = list(teardown.TEARDOWN_STEPS)
    if stopped:  # the deferred walk runs after the run thread's own steps, in table order
        expected = [s for s in expected if s not in teardown.AUT_LIVE_STEPS] + list(teardown.AUT_LIVE_STEPS)
    assert performed == expected
    names = [c[0] if c[0] != "status" else c[1][0] for c in calls]
    assert names.index("Waiting for AUT to finish...") == names.index(teardown.JOIN_AUT_THREAD) - 1
    assert names.index("Stopping LLM workers...") == names.index(teardown.STOP_LLM_WORKER) - 1
    # A step may hold several resources, released in the order they were started: the AUT's first.
    workers = [a[0] for step, a, _ in steps if step == teardown.STOP_LLM_WORKER]
    agents = [a[0] for step, a, _ in steps if step == teardown.STOP_PLAN_THREADS]
    assert workers == ["aut-worker", "orch-worker"] and agents == ["aut-agent", "orch-agent"]
    assert [a for step, a, _ in steps if step == teardown.TEAR_DOWN_SUB_SIMULATION] == [("spawn-tool",)]
    wait = set(teardown._WAIT_STEPS)
    for step, _, kwargs in steps:
        assert kwargs == {"bound": bound if step in wait else None}, step


def test_a_live_dm_writer_defers_the_aut_live_releases_to_its_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The DM thread writes the AUT's registry too (#1866 F4): while it runs, the steps that act on live state are
    neither run nor skipped but deferred, and run once, at its exit (#1866 PR 3)."""
    import maxim.simulation.sim_teardown as teardown

    tail, calls = _recording_tail(monkeypatch)
    tail.writers = teardown.RunWriters()
    gate, writer = _live_writer(tail.writers)
    teardown.release_run_resources(tail)
    assert [c[0] for c in calls if c[0] in teardown.AUT_LIVE_STEPS] == []
    gate.set()
    writer.join(5.0)
    assert [c[0] for c in calls if c[0] in teardown.AUT_LIVE_STEPS] == list(teardown.AUT_LIVE_STEPS)
    calls.clear()
    teardown.release_run_resources(tail)  # a second walk of the same run: each step already ran
    assert [c[0] for c in calls if c[0] in teardown.AUT_LIVE_STEPS] == []


def test_a_failing_step_is_logged_and_every_later_step_still_runs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One raising release never skips the ones after it (#1839's root cause): sim logging still stops and the LLM
    cancellation is still reset."""
    import maxim.simulation.sim_teardown as teardown

    tail, calls = _recording_tail(monkeypatch)

    def _raises(*a: Any, **k: Any) -> None:
        raise RuntimeError("cleanup broke")

    monkeypatch.setitem(teardown.STEP_FUNCTIONS, teardown.CLEANUP_SANDBOX, _raises)
    with caplog.at_level("WARNING"):
        teardown.release_run_resources(tail)
    performed = [c[0] for c in calls if c[0] != "status"]
    assert performed[-3:] == [
        teardown.END_IMAGINATION_SESSION,
        teardown.RESET_LLM_CANCELLATION,
        teardown.STOP_SIM_LOGGING,
    ]
    assert "walk_steps:cleanup_sandbox" in caplog.text


def test_the_plan_writers_join_is_capped_per_join_at_the_deadline() -> None:
    """``MaximAgent.stop_plan_threads(deadline=)`` caps EACH join when it starts, so the pair never outlasts it."""
    from maxim.agents.maxim_agent import MaximAgent

    class _Writer:
        def __init__(self) -> None:
            self.timeouts: list[float | None] = []

        def stop(self, *, timeout: float | None) -> bool:
            self.timeouts.append(timeout)
            time.sleep(0.2)
            return True

    holder = SimpleNamespace(_plan_dashboard=_Writer(), _plan_logger=_Writer(), PLAN_THREADS_JOIN_S=5.0)
    assert MaximAgent.stop_plan_threads(holder, deadline=Deadline.after(0.5)) is True  # type: ignore[arg-type]
    first, second = holder._plan_dashboard.timeouts[0], holder._plan_logger.timeouts[0]
    assert first is not None and second is not None and second < first <= 0.5
    MaximAgent.stop_plan_threads(holder)  # type: ignore[arg-type]
    assert holder._plan_dashboard.timeouts[-1] == holder._plan_logger.timeouts[-1] == 5.0


def test_the_plan_threads_step_hands_the_bound_to_the_agent() -> None:
    import maxim.simulation.sim_teardown as teardown

    agent = MagicMock()
    bound = Deadline.after(0.5)
    teardown.stop_plan_threads(agent, bound=bound)
    assert agent.stop_plan_threads.call_args.kwargs == {"deadline": bound}
    teardown.stop_plan_threads(None, bound=None)  # a run that built no agent


def test_a_failing_plan_thread_stop_is_logged_and_the_tail_goes_on(caplog: pytest.LogCaptureFixture) -> None:
    import maxim.simulation.sim_teardown as teardown

    agent = MagicMock()
    agent.stop_plan_threads.side_effect = RuntimeError("boom")
    with caplog.at_level("WARNING", logger="maxim.simulation.sim_teardown"):
        teardown.stop_plan_threads(agent, bound=None)
    assert "Error stopping the plan writers during shutdown" in caplog.text


def test_the_tail_ends_the_last_sub_simulation_and_its_agents_plan_writers(tmp_path: Any) -> None:
    """A run that ends without ``finish_simulation`` (a stop, its turn cap) left its last sub-run alive: the tail's
    TEAR_DOWN_SUB_SIMULATION step ends it, the sub-AUT's plan writers included (#1263)."""
    import maxim.simulation.sim_teardown as teardown
    from maxim.simulation.tools import SpawnSubSimulationTool

    tool = SpawnSubSimulationTool.__new__(SpawnSubSimulationTool)
    sub_agent, sub_worker, sub_bridge = MagicMock(), MagicMock(), MagicMock()
    tool.active_sub_bridge, tool._sub_worker, tool._sub_thread, tool._sub_agent = (
        sub_bridge,
        sub_worker,
        None,
        sub_agent,
    )
    tool._sub_error = []
    bound = Deadline.after(2.0)
    teardown.tear_down_sub_simulation(tool, bound=bound)
    sub_bridge.finish.assert_called_once()
    sub_worker.stop.assert_called_once()
    assert sub_agent.stop_plan_threads.call_args.kwargs == {"deadline": bound}
    assert tool._sub_agent is None and tool.active_sub_bridge is None
    teardown.tear_down_sub_simulation(None, bound=None)  # a run with no spawn tool


# ── The plan writers stop (#1263) ──────────────────────────────────────────────────────────────────────────────────


def _subscriber_count(bus: AgentBus) -> int:
    return sum(len(handlers) for handlers in bus._subscribers.values())


def _created(objective: str = "find the key") -> PlanCreated:
    return PlanCreated(plan_id="plan-0001-abcd", objective=objective, phase_count=2, timestamp=time.time())


def test_the_plan_logger_stop_flushes_unsubscribes_and_ends_its_thread(tmp_path: Any) -> None:
    bus = AgentBus()
    before = _subscriber_count(bus)
    plan_logger = PlanLogger(str(tmp_path), bus)
    assert _subscriber_count(bus) == before + 6
    for i in range(20):
        bus.publish(_created(f"objective {i}"))
    assert plan_logger.stop(timeout=5.0) is True
    assert not plan_logger._writer_thread.is_alive()
    assert _subscriber_count(bus) == before, "a bus that outlives the logger still calls it"
    history = (tmp_path / "plans" / PlanLogger.FILENAME).read_text()
    assert all(f'"objective {i}"' in history for i in range(20)), "a queued entry was dropped, not flushed"
    assert plan_logger.stop(timeout=1.0) is True, "a second stop is harmless"


def test_nothing_lands_behind_the_plan_loggers_stop(tmp_path: Any) -> None:
    """A handler the bus called before ``stop()`` unsubscribed it, finishing after, must not queue behind the
    sentinel: its entry is dropped (logged), and the writer still ends."""
    bus = AgentBus()
    plan_logger = PlanLogger(str(tmp_path), bus)
    assert plan_logger.stop(timeout=5.0) is True
    plan_logger._on_plan_created(_created("late"))
    assert plan_logger._queue.empty()
    assert not (tmp_path / "plans" / PlanLogger.FILENAME).exists()


def test_the_plan_dashboard_stop_writes_the_last_state_unsubscribes_and_ends(tmp_path: Any) -> None:
    bus = AgentBus()
    before = _subscriber_count(bus)
    dashboard = PlanDashboard(str(tmp_path), bus)
    bus.publish(_created())
    bus.publish(
        PhaseStarted(
            plan_id="plan-0001-abcd", phase_id="p1", phase_index=0, description="walk north", timestamp=time.time()
        )
    )
    assert dashboard.stop(timeout=5.0) is True
    assert not dashboard._writer_thread.is_alive()
    assert _subscriber_count(bus) == before
    text = (tmp_path / "plans" / PlanDashboard.FILENAME).read_text()
    assert "find the key" in text and "walk north" in text, "the last state before stop() was not written"
    assert dashboard.stop(timeout=1.0) is True, "a second stop is harmless"


def test_a_dashboard_with_no_plan_writes_nothing_on_stop(tmp_path: Any) -> None:
    dashboard = PlanDashboard(str(tmp_path), AgentBus())
    assert dashboard.stop(timeout=5.0) is True
    assert not (tmp_path / "plans").exists(), "stop() created a dashboard for a run that never planned"


def test_the_agents_stop_ends_both_plan_writers(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """``MaximAgent.stop_plan_threads`` on a stand-in holding the two real writers, so no MaximAgent is built."""
    from maxim.agents.maxim_agent import MaximAgent

    bus = AgentBus()
    holder = SimpleNamespace(
        _plan_dashboard=PlanDashboard(str(tmp_path), bus),
        _plan_logger=PlanLogger(str(tmp_path), bus),
        PLAN_THREADS_JOIN_S=5.0,
    )
    assert MaximAgent.stop_plan_threads(holder) is True  # type: ignore[arg-type]
    assert not holder._plan_dashboard._writer_thread.is_alive()
    assert not holder._plan_logger._writer_thread.is_alive()
    assert _subscriber_count(bus) == 0


# ── The run's end clears the LLM cancellation on every path ────────────────────────────────────────────────────────


@pytest.fixture
def _cancelled(monkeypatch: pytest.MonkeyPatch) -> Any:
    import maxim.simulation.sim_logger as sim_logger
    import maxim.simulation.sim_teardown as teardown
    from maxim.models.language import cancellation

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    monkeypatch.setattr(sim_logger, "disable_sim_logging", lambda: None)
    cancellation.request_shutdown()  # what the run's _signal_shutdown did
    fields: dict[str, Any] = {name: None for name in teardown.SimTail.__dataclass_fields__}
    fields.update(dm_error=[], writers=teardown.RunWriters())  # the ledger's, handed over at handoff (#1866 PR 3)
    yield SimpleNamespace(teardown=teardown, cancellation=cancellation, tail=teardown.SimTail(**fields))
    cancellation.reset_shutdown()


@pytest.mark.parametrize(
    "router",
    [None, SimpleNamespace(session_cost_exceeded=True), SimpleNamespace(session_cost_exceeded=False)],
    ids=["no-router", "cost-ceiling", "roundup"],
)
def test_the_release_clears_the_llm_cancellation_whatever_the_router(_cancelled: Any, router: Any) -> None:
    _cancelled.tail.llm_router = router
    _cancelled.teardown.release_run_resources(_cancelled.tail)
    assert not _cancelled.cancellation.is_shutdown_requested(), "the next LLM call in this process raises BackendDown"


def test_a_failing_report_save_still_leaves_the_cancellation_cleared(
    _cancelled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reset is a release, before the report save: a save that raises out of ``end_run`` no longer leaves the
    process-wide flag set (it lived in the roundup, after the save)."""
    monkeypatch.setattr(
        _cancelled.teardown, "shut_down_run", lambda tail: _cancelled.teardown._RunWait(None, adopted=False)
    )

    def _save_fails(tail: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(_cancelled.teardown, "save_run_report", _save_fails)
    with pytest.raises(OSError):
        _cancelled.teardown.end_run(_cancelled.tail)
    assert not _cancelled.cancellation.is_shutdown_requested()


def test_the_release_keeps_a_pending_stops_cancellation(_cancelled: Any) -> None:
    request_stop("test", Deadline.after(5.0))
    _cancelled.teardown.release_run_resources(_cancelled.tail)
    assert _cancelled.cancellation.is_shutdown_requested(), "the reset re-armed the backends under a process stop"


# ── The other per-run agents' plan writers (#1263: the same leak at every site that builds a MaximAgent per run) ──


def test_maxim_run_teardown_stops_its_agents_plan_writers(monkeypatch: pytest.MonkeyPatch) -> None:
    import maxim.api as api

    agent = MagicMock()
    lock_acquired = api._RUN_LOCK.acquire(blocking=False)
    assert lock_acquired
    api._tear_down_run(
        stop_event=threading.Event(),
        llm_worker=None,
        agent=agent,
        instance=None,
        robot_lease=None,
        saved_env=None,
        active_error=None,
    )
    agent.stop_plan_threads.assert_called_once()


def test_no_thread_is_left_by_a_stopped_writer_pair(tmp_path: Any) -> None:
    """The four writers one sim run starts (two agents) are gone after their stops: the leak #1263 named."""
    bus = AgentBus()
    writers: list[Any] = [PlanDashboard(str(tmp_path), bus), PlanLogger(str(tmp_path), bus)]
    writers += [PlanDashboard(str(tmp_path / "b"), bus), PlanLogger(str(tmp_path / "b"), bus)]
    names = {w._writer_thread.name for w in writers}
    assert names == {"plan-dashboard", "plan-logger"}
    for w in writers:
        w.stop(timeout=5.0)
    alive = [t for t in threading.enumerate() if t in {w._writer_thread for w in writers}]
    assert alive == []


# ── Review folds: the dashboard's last write, the writers' timeouts, the moved /help text ─────────────────────────


def test_a_plan_completed_and_a_new_one_created_together_show_the_new_one(tmp_path: Any) -> None:
    """Both in one coalescing window: the pass used to clear the file and drop the new plan until the next event; a
    stop has no next event, so the run ended with no dashboard for a live plan."""
    from maxim.agents.bus import PlanCompleted

    bus = AgentBus()
    dashboard = PlanDashboard(str(tmp_path), bus)
    bus.publish(_created("the old plan"))
    time.sleep(0.4)  # the first plan is written
    bus.publish(
        PlanCompleted(plan_id="plan-0001-abcd", success=True, phases_completed=2, phases_total=2, timestamp=time.time())
    )
    bus.publish(PlanCreated(plan_id="plan-0002-efgh", objective="the new plan", phase_count=1, timestamp=time.time()))
    assert dashboard.stop(timeout=5.0) is True
    assert "the new plan" in (tmp_path / "plans" / PlanDashboard.FILENAME).read_text()


def test_a_dashboard_stop_with_nothing_pending_does_not_rewrite_the_file(tmp_path: Any) -> None:
    """Both of a sim's agents share the workspace's ACTIVE_PLAN.md: a stop with nothing changed since the last write
    must not overwrite it with this dashboard's older state."""
    bus = AgentBus()
    dashboard = PlanDashboard(str(tmp_path), bus)
    bus.publish(_created("this dashboard's plan"))
    time.sleep(0.4)
    path = tmp_path / "plans" / PlanDashboard.FILENAME
    path.write_text("the other agent's dashboard")
    assert dashboard.stop(timeout=5.0) is True
    assert path.read_text() == "the other agent's dashboard"


@pytest.mark.parametrize("writer_cls", [PlanLogger, PlanDashboard])
def test_a_writer_that_does_not_end_in_time_is_reported(
    writer_cls: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The writer blocked in its file write (outside its lock): stop() returns False and says so, and a later stop
    ends it once the write returns."""
    import os

    import maxim.planning.plan_dashboard as plan_dashboard

    release = threading.Event()
    bus = AgentBus()
    writer = writer_cls(str(tmp_path), bus)
    if writer_cls is PlanLogger:
        monkeypatch.setattr(writer, "_maybe_roll", lambda *a, **k: release.wait(5.0))
    else:

        def _blocked_makedirs(*a: Any, **k: Any) -> None:
            release.wait(5.0)
            os.makedirs(*a, **k)

        stub_os = SimpleNamespace(path=os.path, makedirs=_blocked_makedirs, remove=os.remove, replace=os.replace)
        monkeypatch.setattr(plan_dashboard, "os", stub_os)
    bus.publish(_created())
    time.sleep(0.3)  # the writer is inside the blocked call
    with caplog.at_level("WARNING"):
        assert writer.stop(timeout=0.2) is False
    assert "did not end within" in caplog.text
    release.set()
    assert writer.stop(timeout=5.0) is True


@pytest.mark.parametrize(
    ("platform", "term", "unreliable"),
    [("darwin", "Apple_Terminal", True), ("darwin", "iTerm.app", False), ("linux", None, False)],
)
def test_the_help_text_names_focus_where_shift_arrows_fail(
    monkeypatch: pytest.MonkeyPatch, platform: str, term: str | None, unreliable: bool
) -> None:
    """``_emit_help`` (the /help text, moved verbatim out of ``start_simulation_mode`` for rule T)."""
    import sys

    from maxim.simulation.operator_input import _emit_help

    monkeypatch.setattr(sys, "platform", platform)
    if term is None:
        monkeypatch.delenv("TERM_PROGRAM", raising=False)
    else:
        monkeypatch.setenv("TERM_PROGRAM", term)
    lines: list[tuple[str, str]] = []
    _emit_help(lambda text, tier: lines.append((text, tier)))
    texts = [t for t, _ in lines]
    assert texts[0] == "--- Keybindings ---" and texts[-1] == "  /help           Show this help"
    assert {tier for _, tier in lines} == {"info"}
    assert any("NOT reliable in macOS Terminal.app" in t for t in texts) is unreliable


def test_an_event_applied_before_the_stop_is_written_even_if_its_wake_comes_after(tmp_path: Any) -> None:
    """Executor delta review: the dirty mark is set in the handler's own locked section, so a stop that lands between
    a handler's state change and its wake-up still writes that change (the mark used to be a second section)."""
    bus = AgentBus()
    dashboard = PlanDashboard(str(tmp_path), bus)
    bus.publish(_created())
    time.sleep(0.4)
    wake, gate, entered = dashboard._request_write, threading.Event(), threading.Event()

    def _late_wake() -> None:
        entered.set()
        gate.wait(5.0)
        wake()

    dashboard._request_write = _late_wake  # type: ignore[method-assign]
    event = PhaseStarted(
        plan_id="plan-0001-abcd", phase_id="p1", phase_index=0, description="walk north", timestamp=time.time()
    )
    handler = threading.Thread(target=dashboard._on_phase_started, args=(event,))
    handler.start()
    assert entered.wait(5.0)
    assert dashboard.stop(timeout=5.0) is True
    gate.set()
    handler.join(5.0)
    assert "walk north" in (tmp_path / "plans" / PlanDashboard.FILENAME).read_text()


def test_the_plan_writers_share_one_event_table_and_one_stop(caplog: pytest.LogCaptureFixture) -> None:
    """``planning/plan_events.py``: both writers subscribe and unsubscribe through one table, a repeated unsubscribe
    is harmless, and a writer thread that outlives its join is reported."""
    from maxim.planning import plan_events

    bus = AgentBus()
    holder = SimpleNamespace(**{name: (lambda event: None) for _type, name in plan_events.PLAN_EVENT_HANDLERS})
    plan_events.subscribe_plan_events(holder, bus)
    assert _subscriber_count(bus) == len(plan_events.PLAN_EVENT_HANDLERS)
    plan_events.unsubscribe_plan_events(holder, bus)
    plan_events.unsubscribe_plan_events(holder, bus)  # already gone: skipped
    assert _subscriber_count(bus) == 0
    release = threading.Event()
    thread = threading.Thread(target=release.wait, daemon=True)
    thread.start()
    with caplog.at_level("WARNING", logger="maxim.planning.plan_events"):
        assert plan_events.join_writer(thread, 0.05, "writer did not end within %ss") is False
    assert "writer did not end within 0.05s" in caplog.text
    release.set()
    assert plan_events.join_writer(thread, 5.0, "unused %s") is True
