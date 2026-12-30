"""#1866 PR 1a: a run's tail joins its AUT and DM threads until they exit (docs/plans/lease_restore_live_aut_approach.md).

The normal path used to join the AUT thread for 5 s (300 s for an adopted agent), ignore the result, and release the
run's resources with ``aut_running=False`` whatever ``is_alive()`` said. So an adopted agent's tool lease was restored,
and a throwaway run's imagination decayed, under a loop still dispatching (§2). PR 1a joins to exit, in 1 s slices:

- a stop seen before a wait step, or in a join slice, fixes ONE bound for every remaining wait and assigns
  ``tail.stop`` (X1); the run then releases with real liveness and saves once, with no roundup;
- ``end_run`` re-reads the stop before the roundup and before the ``/new`` prompt;
- an unattended caller wraps its run in ``sim_teardown.unattended_run()``, whose ceiling ends a join that never ends
  as the typed abort ``aut_join_ceiling`` (exit 4); an adopted run ignores it until PR 3;
- a KeyboardInterrupt in a join slice ends THIS run as ``cancel``, run-local: never ``request_stop()``;
- the CLI's campaign branch re-raises every expected run stop (``EXPECTED_RUN_STOPS``).

Every red gate below is ``xfail(strict=True)`` in the commit before the fix, which removes the markers.
"""

from __future__ import annotations

import ast
import io
import logging
import math
import re
import threading
import time
import tokenize
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock

import pytest

from maxim.utils.cancellation import current_stop, request_stop, yield_requested
from maxim.utils.deadline import Deadline

_SRC = Path(__file__).resolve().parents[2] / "src" / "maxim"


class _FakeThread:
    """A thread whose life is counted in requested join time, so a test of a long join needs no real waiting: it is
    alive until the timeouts it was joined with add up to ``life`` seconds. ``on_join(n)`` runs at the n-th join,
    before the join counts."""

    name = "sim.aut"

    def __init__(self, life: float = math.inf, on_join: Callable[[int], None] | None = None) -> None:
        self.life, self.on_join = life, on_join
        self.waited = 0.0
        self.joins: list[float | None] = []

    def join(self, timeout: float | None = None) -> None:
        self.joins.append(timeout)
        if self.on_join is not None:
            self.on_join(len(self.joins))
        self.waited += math.inf if timeout is None else timeout

    def is_alive(self) -> bool:
        return self.waited < self.life


def _stand_in_writers(*threads: Any) -> Any:
    """The run's ``RunWriters`` (#1866 PR 3) whose liveness is the stand-in threads': a stand-in has no target for
    ``writer_thread`` to wrap, so its exit never runs the deferred walk (the tests here read what ran at the release)."""
    import maxim.simulation.sim_teardown as teardown

    class _StandInWriters(teardown.RunWriters):
        def _alive_locked(self) -> list[str]:
            return [t.name for t in threads if t is not None and t.is_alive()]

    return _StandInWriters()


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """SimTails over stand-ins, every report writer recorded into one ordered event log (as test_bounded_stop_sim_1438's
    ``_tail_run``). ``alive_at_release`` records the AUT thread's liveness when imagination's release step runs."""
    import maxim.simulation.report as report_mod
    import maxim.simulation.sim_logger as sim_logger
    import maxim.simulation.sim_teardown as teardown
    import maxim.utils.paths as paths
    from maxim.models.language.cancellation import reset_shutdown

    ns = SimpleNamespace(
        events=[], alive_at_release=[], unbounded_shutdown_s=0.0, sleeps_to_deadline=False, teardown=teardown
    )
    events = ns.events
    from maxim.simulation.report import SimulationReport

    report = SimulationReport(session_id="t1866")  # the real report: a new field cannot break the fake (#1944)
    monkeypatch.setattr(report_mod, "build_report", lambda **k: events.append(("build_report", k)) or report)
    monkeypatch.setattr(report_mod, "save_report", lambda *a, **k: events.append(("save_report", None)))
    monkeypatch.setattr(report_mod, "save_action_log", lambda *a, **k: events.append(("save_action_log", None)))
    monkeypatch.setattr(report_mod, "save_aut_state", lambda **k: events.append(("save_aut_state", None)))
    monkeypatch.setattr(report_mod, "analyze_simulation", lambda *a, **k: events.append(("analyze_simulation", None)))
    monkeypatch.setattr(teardown, "run_provenance", lambda *a, **k: events.append(("provenance", k)) or {"s": 1})
    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    monkeypatch.setattr(sim_logger, "disable_sim_logging", lambda: None)
    monkeypatch.setattr(paths, "sim_reports", lambda: tmp_path)
    monkeypatch.delenv("MAXIM_REPORT_JSON", raising=False)

    def _shutdown(**k: Any) -> None:
        events.append(("orch_shutdown", k))
        deadline = k.get("deadline")
        if deadline is None:
            time.sleep(ns.unbounded_shutdown_s)
        elif ns.sleeps_to_deadline:  # a shutdown that uses its whole bound
            time.sleep(deadline.remaining())

    def make(*, aut_thread: Any, adopted: bool = True, finish_context: dict | None = None) -> Any:
        orch_instance = MagicMock()
        orch_instance.shutdown.side_effect = _shutdown
        bridge = MagicMock()
        bridge.finish_context = finish_context
        bridge.get_all_actions.return_value = []
        lease_holder = MagicMock()
        lease_holder.lease.restore.side_effect = lambda registry: (
            events.append(("lease_restore", aut_thread.is_alive())) or ([], [])
        )
        trigger = MagicMock(imagined_refs=[])
        trigger.stats.side_effect = lambda: ns.alive_at_release.append(aut_thread.is_alive()) or {}
        fields = {name: None for name in teardown.SimTail.__dataclass_fields__}
        fields.update(
            is_interactive=False,
            stop_event=threading.Event(),
            bridge=bridge,
            orchestrator_source=MagicMock(),
            aut_thread=aut_thread,
            adopted=lease_holder if adopted else None,
            dm_error=[],
            writers=_stand_in_writers(aut_thread),
            orch_instance=orch_instance,
            aut_imagination_trigger=trigger,
            aut_introspector=MagicMock(),
            start_time=time.time(),
            operator_stop=threading.Event(),
            goal="join to exit",
            mode="test",
            llm_router=MagicMock(session_cost_exceeded=False),
            start_provenance={},
        )
        return teardown.SimTail(**fields)

    ns.make = make
    ns.end_run = teardown.end_run
    level = logging.getLogger("maxim").level
    yield ns
    logging.getLogger("maxim").setLevel(level)
    reset_shutdown()


def _names(events: list[tuple[str, Any]]) -> list[str]:
    return [name for name, _ in events]


def _stages(events: list[tuple[str, Any]]) -> list[Any]:
    return [k["provenance"].get("stop_stage") for name, k in events if name == "build_report"]


def _finish_reasons(events: list[tuple[str, Any]]) -> list[str]:
    return [k["finish_reason"] for name, k in events if name == "build_report"]


def _stop_at_join(n: int, budget: float, seen: dict[str, float]) -> Callable[[int], None]:
    def on_join(i: int) -> None:
        if i == n:
            seen["at"] = time.monotonic()
            request_stop("test 1866", Deadline.after(budget))

    return on_join


class _LiveThread:
    """A real thread that runs until ``release()``: the ceiling's joins are real time."""

    def __init__(self) -> None:
        self._go = threading.Event()
        self.thread = threading.Thread(target=self._go.wait, name="sim.aut", daemon=True)
        self.thread.start()

    def release(self) -> None:
        self._go.set()
        self.thread.join(timeout=5.0)


@pytest.fixture
def live() -> Any:
    live = _LiveThread()
    yield live
    live.release()


@pytest.fixture
def live_aut(live: Any) -> Any:
    return live.thread


# ── Row 1: an unstopped run joins until its AUT exits ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("adopted", [False, True], ids=["throwaway", "adopted"])
def test_an_unstopped_run_joins_its_aut_until_exit(run: Any, adopted: bool) -> None:
    """Longer than either old bound (5 s throwaway, 300 s adopted): the release steps run only after the exit."""
    aut = _FakeThread(life=400.0)
    tail = run.make(aut_thread=aut, adopted=adopted)
    run.end_run(tail)
    assert aut.waited >= 400.0 and not aut.is_alive()
    assert run.alive_at_release == [False], "imagination's release ran beside a live AUT"
    if adopted:
        assert [a for name, a in run.events if name == "lease_restore"] == [False]
    assert all(t is not None and t <= 1.0 for t in aut.joins), f"a join was not a 1 s slice: {set(aut.joins)}"
    assert tail.stop is None and "analyze_simulation" in _names(run.events)


def test_a_long_join_warns_every_interval(
    run: Any, live: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import maxim.simulation.sim_teardown as teardown

    monkeypatch.setattr(teardown, "_JOIN_WARN_EVERY_S", 0.2)
    monkeypatch.setattr(teardown, "_JOIN_SLICE_S", 0.05)
    tail = run.make(aut_thread=live.thread)
    timer = threading.Timer(0.7, live._go.set)
    timer.start()
    with caplog.at_level(logging.WARNING, logger="maxim.simulation.sim_teardown"):
        run.end_run(tail)
    timer.join()
    warnings = [r for r in caplog.records if "joining to exit" in r.getMessage()]
    assert len(warnings) >= 2, [r.getMessage() for r in caplog.records]
    assert not live.thread.is_alive()


def test_a_loop_blocked_at_a_tick_leaves_the_join_once_stop_event_is_set(run: Any) -> None:
    """§3 (ii), measured: the AUT loop waits on nothing the run thread releases after the join. A loop blocked at a
    tick checks its stop event, which ``_signal_shutdown`` sets before any wait, so join-to-exit returns."""
    stop_event = threading.Event()
    loop = threading.Thread(target=lambda: [None for _ in iter(lambda: stop_event.wait(0.05), True)], daemon=True)
    loop.start()
    tail = run.make(aut_thread=loop)
    tail.stop_event = stop_event
    started = time.monotonic()
    run.end_run(tail)
    assert not loop.is_alive() and time.monotonic() - started < 3.0


# ── Row 2 (X1): a stop that arrives mid-join bounds every remaining wait, once ───────────────────────────────────────


def test_a_mid_join_stop_bounds_shut_down_orch_instance(run: Any) -> None:
    seen: dict[str, float] = {}
    tail = run.make(aut_thread=_FakeThread(on_join=_stop_at_join(3, 4.0, seen)))
    run.end_run(tail)
    [kwargs] = [k for name, k in run.events if name == "orch_shutdown"]
    assert kwargs.get("deadline") is not None and kwargs.get("loop_wait") is kwargs["deadline"], kwargs
    assert kwargs["deadline"].at <= seen["at"] + 0.35 * 4.0 + 0.05


def test_a_mid_join_stop_walks_each_wait_once(run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import maxim.simulation.sim_teardown as teardown

    calls: list[str] = []
    for step in teardown._WAIT_STEPS:
        fn = teardown.STEP_FUNCTIONS[step]
        monkeypatch.setitem(
            teardown.STEP_FUNCTIONS, step, lambda *a, _s=step, _f=fn, **k: calls.append(_s) or _f(*a, **k)
        )
    signals: list[Any] = []
    real_signal = teardown._signal_shutdown
    monkeypatch.setattr(teardown, "_signal_shutdown", lambda t: signals.append(t) or real_signal(t))
    seen: dict[str, float] = {}
    tail = run.make(aut_thread=_FakeThread(on_join=_stop_at_join(3, 4.0, seen)))
    run.end_run(tail)
    assert tail.stop is not None, "the stop never reached the tail"
    per_step = {step: len(teardown._TAIL_RESOURCES[step](tail)) for step in teardown._WAIT_STEPS}
    assert {s: calls.count(s) for s in teardown._WAIT_STEPS} == per_step, calls
    assert len(signals) == 1, "a second _signal_shutdown"
    assert _names(run.events).count("orch_shutdown") == 1, "a second orchestrator shutdown would redo its saves"
    assert _stages(run.events) == ["late"], "one save, the late one, and no early save after the waits"
    assert "analyze_simulation" not in _names(run.events)


def test_a_mid_join_stop_ends_the_tail_within_one_share_from_the_step_it_is_seen(run: Any) -> None:
    run.unbounded_shutdown_s = 3.0  # an unbounded orchestrator shutdown would outlast the share
    run.sleeps_to_deadline = True
    seen: dict[str, float] = {}
    tail = run.make(aut_thread=_FakeThread(on_join=_stop_at_join(3, 2.0, seen)))
    run.end_run(tail)
    assert time.monotonic() - seen["at"] <= 0.35 * 2.0 + 0.5


def test_a_mid_join_stop_sets_tail_stop(run: Any) -> None:
    seen: dict[str, float] = {}
    tail = run.make(aut_thread=_FakeThread(on_join=_stop_at_join(3, 4.0, seen)))
    run.end_run(tail)
    assert tail.stop is not None and tail.stop is current_stop()
    assert _names(run.events).count("lease_restore") == 0, "the lease was restored beside the live AUT"


@pytest.mark.parametrize("arrives_in", ["save_report", "analyze_simulation"])
def test_a_stop_after_the_waits_skips_the_roundup_and_the_new_prompt(
    run: Any, monkeypatch: pytest.MonkeyPatch, arrives_in: str
) -> None:
    """A stop during the report save skips the roundup; one during the roundup still reaches ``tail.stop``, which the
    orchestrator's ``/new`` guard reads (test_bounded_stop_sim_1438's G10 pins that guard)."""
    import maxim.simulation.report as report_mod

    def _arrives(*a: Any, **k: Any) -> None:
        run.events.append((arrives_in, None))
        if current_stop() is None:
            request_stop("test 1866", Deadline.after(5.0))

    monkeypatch.setattr(report_mod, arrives_in, _arrives)
    tail = run.make(aut_thread=_FakeThread(life=1.0))
    run.end_run(tail)
    assert tail.stop is not None, "the /new prompt would read no stop"
    if arrives_in == "save_report":
        assert "analyze_simulation" not in _names(run.events), "the roundup made an LLM call under the stop"


def test_the_late_save_runs_with_a_spent_bound(run: Any) -> None:
    seen: dict[str, float] = {}
    tail = run.make(aut_thread=_FakeThread(on_join=_stop_at_join(3, 0.0, seen)))
    run.end_run(tail)
    assert _stages(run.events) == ["late"], "no early report exists, so the late save runs even with no time left"
    [provenance] = [k for name, k in run.events if name == "provenance"]
    assert provenance.get("deadline") is not None, "the late save's provenance is unbounded"


def test_the_late_save_records_the_runs_loop_composition(run: Any) -> None:
    """#1858 R4 on #1866's late save: ``_end_late_stopped_run`` passes the run's ``aut_state``, so a late or
    interrupted report says which world components the AUT's loop lacked (a dropped ``aut_state=`` reads ``null``)."""
    tail = run.make(aut_thread=_FakeThread(on_join=_stop_at_join(3, 0.0, {})))
    tail.aut_state = SimpleNamespace(
        data={
            "maxim_runtime": {
                "loop_components_absent": ["default_network"],
                "loop_components_omitted": ["imagination_trigger"],
            }
        }
    )
    run.end_run(tail)
    [report_kwargs] = [k for name, k in run.events if name == "build_report"]
    provenance = report_kwargs["provenance"]
    assert provenance["stop_stage"] == "late"
    assert provenance["loop_components_absent"] == ["default_network"]
    assert provenance["loop_components_omitted"] == ["imagination_trigger"]


# ── The unattended ceiling (Y1, Y2) ──────────────────────────────────────────────────────────────────────────────


def test_a_ceiling_hit_ends_aut_join_ceiling_with_exit_4(run: Any, live_aut: Any) -> None:
    import maxim.simulation.sim_teardown as teardown
    from maxim.simulation.sim_types import is_simulation_run_failure, simulation_exit_code

    tail = run.make(aut_thread=live_aut, adopted=False)
    started = time.monotonic()
    with teardown.unattended_run(ceiling_s=0.3):
        _report, _dir, _duration, finish_reason = run.end_run(tail)
    assert time.monotonic() - started < 3.0
    assert tail.join_ceiling_hit and live_aut.is_alive()
    assert finish_reason == "aut_join_ceiling" and _finish_reasons(run.events) == ["aut_join_ceiling"]
    assert simulation_exit_code(finish_reason) == 4 and is_simulation_run_failure(finish_reason)
    assert run.alive_at_release == [], "the release acted on the live AUT's state (it skips and logs in PR 1a)"
    assert tail.stop is None and current_stop() is None, "a ceiling is no process stop"
    assert "analyze_simulation" not in _names(run.events), "a typed abort made a roundup LLM call"
    [kwargs] = [k for name, k in run.events if name == "orch_shutdown"]
    assert kwargs.get("deadline") is not None, "the orchestrator shutdown after a ceiling hit ran unbounded"


def test_a_ceiling_hit_outranks_finish_context(run: Any, live_aut: Any) -> None:
    import maxim.simulation.sim_teardown as teardown

    tail = run.make(aut_thread=live_aut, adopted=False, finish_context={"status": "completed", "reason": "done"})
    with teardown.unattended_run(ceiling_s=0.2):
        *_, finish_reason = run.end_run(tail)
    assert finish_reason == "aut_join_ceiling", "a narrator's finish_simulation turned a ceiling hit into data"
    resolve = teardown._resolve_finish_reason
    done, stopped = {"status": "completed"}, threading.Event()
    assert resolve(None, done, stopped, join_ceiling_hit=True) == "aut_join_ceiling"
    assert resolve(None, done, stopped, join_interrupted=True) == "cancel"
    assert resolve(RuntimeError("x"), done, stopped, join_ceiling_hit=True) == "error"
    assert resolve(None, done, stopped) == "completed"


def test_a_ceiling_hit_reads_no_live_aut_state(run: Any, live_aut: Any) -> None:
    import maxim.simulation.sim_teardown as teardown

    tail = run.make(aut_thread=live_aut, adopted=False)
    with teardown.unattended_run(ceiling_s=0.2):
        report, report_dir, duration, finish_reason = run.end_run(tail)
    assert "save_aut_state" not in _names(run.events), "the AUT-state snapshot read a live AUT"
    from maxim.simulation.report import SimulationReport

    report = SimulationReport(session_id="s")
    result = teardown.build_simulation_result(tail, report, "/tmp", duration, finish_reason)
    tail.aut_introspector.benchmark_snapshot.assert_not_called()
    tail.aut_introspector.full_analysis.assert_not_called()
    assert result.subsystem_snapshot == {} and result.campaign_analysis == {}


def test_unattended_run_bounds_an_adopted_agents_join_and_defers_its_walk(run: Any) -> None:
    """PR 3 lifts PR 1a's exemption: the ceiling bounds an adopted agent's join too, and its hit leaves the AUT
    running, so the lease restore is deferred to the AUT's exit (a real writer here), never run beside it nor
    dropped. The run ends as the typed abort ``aut_join_ceiling``."""
    import maxim.simulation.sim_teardown as teardown

    writers = teardown.RunWriters()
    gate = threading.Event()
    aut = writers.start_writer(writers.writer_thread("sim.aut", gate.wait))
    tail = run.make(aut_thread=aut, adopted=True)
    tail.writers = writers
    try:
        with teardown.unattended_run(ceiling_s=0.1):
            *_, finish_reason = run.end_run(tail)
        assert tail.join_ceiling_hit and finish_reason == "aut_join_ceiling"
        assert [a for name, a in run.events if name == "lease_restore"] == [], "restored beside the live AUT"
    finally:
        gate.set()
    aut.join(5.0)
    assert writers.wait_settled(5.0)
    # X runs in the writer's own finally (its target has returned), so the thread object still reads alive there.
    assert len([a for name, a in run.events if name == "lease_restore"]) == 1, "the walk ran once, after the exit"


# ── A KeyboardInterrupt in a join slice is run-local ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("finish_context", [None, {"status": "completed", "reason": "done"}], ids=["bare", "narrated"])
def test_a_keyboard_interrupt_in_a_join_slice_is_run_local(run: Any, finish_context: dict | None) -> None:
    """The notebook case (``api.imagine`` with no ``cli_signals``): the run ends as ``cancel`` whatever the narrator
    said, its release and save still run, the interrupt is re-raised after them, and no process stop is made, so the
    next run in the kernel starts unstopped."""
    from maxim.models.language.cancellation import is_shutdown_requested
    from maxim.runtime.bio_integration import ABNORMAL_EXIT_CAP_S

    def _interrupt(i: int) -> None:
        if i == 2:
            raise KeyboardInterrupt

    aut = _FakeThread(life=5.0, on_join=_interrupt)
    tail = run.make(aut_thread=aut, finish_context=finish_context)
    with pytest.raises(KeyboardInterrupt):
        run.end_run(tail)
    assert current_stop() is None and not yield_requested(), "the interrupt made a process-wide stop"
    assert tail.join_interrupted and tail.operator_stop.is_set() and tail.stop_event.is_set()
    assert _finish_reasons(run.events) == ["cancel"], "an interrupted run was saved as data"
    assert [a for name, a in run.events if name == "lease_restore"] == [False], "the release did not run"
    [kwargs] = [k for name, k in run.events if name == "orch_shutdown"]
    assert kwargs["deadline"].remaining() <= ABNORMAL_EXIT_CAP_S, "the rest of the walk was not bounded"
    assert "analyze_simulation" not in _names(run.events)
    assert not is_shutdown_requested(), "the LLM cancellation was left set for the next run"
    # The next run in the same kernel starts unstopped: the normal path, with its roundup.
    run.events.clear()
    second = run.make(aut_thread=_FakeThread(life=1.0))
    *_, finish_reason = run.end_run(second)
    assert finish_reason == "completed" and "analyze_simulation" in _names(run.events)


# ── The census: every sim call site is attended or wrapped (H-2) ────────────────────────────────────────────────────

_CENSUS = re.compile(r"start_simulation_mode\(|start_research_mode\(|= start_simulation_mode\b|sim_runner\(")
_CALLEES = {"start_simulation_mode", "start_research_mode", "sim_runner"}

# (file under src/maxim, enclosing function) -> why a human can stop it, or what wraps it.
_ATTENDED = {
    ("cli.py", "_run_menu_sim"): "the menu sets interactive ON (_setup_interactive_display), so _main_guarded's "
    "scope reads it as attended; cli_signals gives the human's Ctrl+C",
    ("console/handle.py", "MaximHandle._run_sim"): "a console stop; it enters attended_run(), so no inherited scope "
    "reaches it",
    ("simulation/orchestrator.py", "start_simulation_mode"): "the /new recursion runs inside its parent's scope",
}
# The CLI's other sim sites: attended with interactive ON, unattended with it OFF (a harness's
# `maxim --sim --interactive false` under a subprocess timeout), through _main_guarded's whole-process scope
# (``unattended_run(only_if=_cli_run_is_unattended)``, pinned by test_the_cli_scope_applies_only_with_interactive_off).
# Owner decision 2026-11-30 (round 1, wire S3): a CLI run with interactive OFF is unattended. The note's §4 census
# listed every CLI site as attended (cli_signals); that classification holds only with interactive ON.
_CLI_SCOPED = {
    ("cli.py", "_maybe_run_dm_campaign"),
    ("cli.py", "_run_goal_sim"),
    ("cli.py", "_main_impl"),
    ("cli.py", "_run_cli_interactive_sim"),  # the --sim interactive branch, moved out of _main_impl (#1263)
}
_WRAPPED = {
    ("api.py", "imagine"),
    ("api.py", "campaign"),
    ("simulation/research_orchestrator.py", "_run_research_sim"),
    ("simulation/experiment.py", "run_campaign"),
    ("simulation/curriculum_runner.py", "run_curriculum"),
    ("simulation/roy_runner.py", "_run_arm"),
}
# Calls of start_research_mode, whose own sim call is wrapped (``_run_research_sim``).
_COVERED = {
    ("api.py", "research"): "start_research_mode wraps its sim",
    ("cli.py", "_run_research_from_cli"): "start_research_mode wraps its sim (and cli_signals)",
}
# ``sim_runner = start_simulation_mode``: the default of an injectable runner, called at a wrapped site.
_ALIASES = {
    ("simulation/curriculum_runner.py", "run_curriculum"),
    ("simulation/roy_runner.py", "run_roy_iteration"),
}
_DEFINITIONS = {
    ("simulation/orchestrator.py", "start_simulation_mode"),
    ("simulation/research_orchestrator.py", "start_research_mode"),
}


def _enclosing(tree: ast.Module) -> Callable[[int], str]:
    spans: list[tuple[int, int, str]] = []

    def visit(node: ast.AST, stack: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = ".".join([*stack, child.name])
                spans.append((child.lineno, child.end_lineno or child.lineno, name))
                visit(child, [*stack, child.name])
            else:
                visit(child, stack)

    visit(tree, [])

    def at(line: int) -> str:
        inside = [s for s in spans if s[0] <= line <= s[1]]
        return max(inside, key=lambda s: s[0])[2] if inside else "<module>"

    return at


def _callee(call: ast.Call) -> str:
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""


def _inside_unattended_run(call: ast.Call, tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(i.context_expr, ast.Call) and _callee(i.context_expr) == "unattended_run" for i in node.items
        ):
            if any(call is n for stmt in node.body for n in ast.walk(stmt)):
                return True
    return False


def _text_lines(source: str) -> set[int]:
    """Lines a string or a comment token covers: a census match there is text, not a call."""
    lines: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in (tokenize.STRING, tokenize.COMMENT):
            lines.update(range(tok.start[0], tok.end[0] + 1))
    return lines


def test_every_sim_call_site_is_attended_or_wrapped() -> None:
    """The static half, derived from a grep of ``src/``: every ``start_simulation_mode(``, ``start_research_mode(``,
    ``= start_simulation_mode`` and ``sim_runner(`` is a classified site, and a wrapped one is lexically inside
    ``with unattended_run(...)``. A new site fails here until it is classified (an alias cannot hide one: the
    runners' ``sim_runner(**kwargs)`` calls are sites of their own)."""
    unclassified: list[str] = []
    unwrapped: list[str] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted(_SRC.rglob("*.py")):
        source = path.read_text()
        if not _CENSUS.search(source):
            continue
        rel = path.relative_to(_SRC).as_posix()
        tree = ast.parse(source)
        at = _enclosing(tree)
        code_lines: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _callee(node) in _CALLEES:
                key = (rel, at(node.lineno))
                code_lines.add(node.func.end_lineno or node.lineno)
                seen.add(key)
                if key in _WRAPPED:
                    if not _inside_unattended_run(node, tree):
                        unwrapped.append(f"{rel}:{node.lineno} {key[1]}")
                elif key not in _ATTENDED and key not in _COVERED and key not in _CLI_SCOPED:
                    unclassified.append(f"{rel}:{node.lineno} {key[1]} (call)")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Name):
                if node.value.id == "start_simulation_mode":
                    key = (rel, at(node.lineno))
                    code_lines.add(node.lineno)
                    seen.add(key)
                    if key not in _ALIASES:
                        unclassified.append(f"{rel}:{node.lineno} {key[1]} (alias)")
            elif isinstance(node, ast.ImportFrom) and any(
                a.name in _CALLEES and a.asname not in (None, a.name) for a in node.names
            ):
                # ``from ... import start_simulation_mode as run``: an alias the grep cannot follow (N5)
                unclassified.append(f"{rel}:{node.lineno} {at(node.lineno)} (an import alias)")
            elif isinstance(node, ast.FunctionDef) and node.name in _CALLEES - {"sim_runner"}:
                code_lines.add(node.lineno)
                if (rel, node.name) not in _DEFINITIONS:
                    unclassified.append(f"{rel}:{node.lineno} def {node.name}")
        text = _text_lines(source)
        for i, line in enumerate(source.splitlines(), 1):
            if _CENSUS.search(line) and i not in code_lines and i not in text:
                unclassified.append(f"{rel}:{i} a match the census cannot place: {line.strip()[:80]}")
    assert not unclassified, "classify each new sim call site as attended or wrapped (#1866):\n" + "\n".join(
        unclassified
    )
    assert not unwrapped, "a wrapped site is not inside `with unattended_run()`:\n" + "\n".join(unwrapped)
    stale = (set(_ATTENDED) | _WRAPPED | set(_COVERED) | _ALIASES | _CLI_SCOPED) - seen
    assert not stale, f"a census entry no longer names a site: {sorted(stale)}"


class _Reached(BaseException):
    """Ends an entry point at the sim call: a BaseException, so no entry point's ``except Exception`` takes it."""


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """``start_simulation_mode`` replaced by a spy that records the unattended ceiling in force when it is reached."""
    import maxim.simulation.orchestrator as orchestrator

    seen: list[Any] = []

    def _spy(**_kwargs: Any) -> Any:
        import maxim.simulation.sim_teardown as teardown

        seen.append(teardown.unattended_ceiling())
        raise _Reached

    monkeypatch.setattr(orchestrator, "start_simulation_mode", _spy)
    monkeypatch.setattr("maxim.api._resolve_model", lambda model: model)
    monkeypatch.setattr("maxim.api._validate_model", lambda model: None)
    monkeypatch.setattr("maxim.simulation.research_orchestrator._build_research_llm", lambda *a, **k: None)
    seen_ref = seen
    return seen_ref


def _campaign_yaml(tmp_path: Path) -> str:
    path = tmp_path / "c.yaml"
    path.write_text(
        "campaign:\n  name: c1866\n  goal: test\n  seed: 1\n"
        "acts:\n  - name: act1\n    encounters: [enc1]\n"
        'encounters:\n  enc1:\n    scene: "Test."\n    choices: [go]\n    branches: { go: __END__ }\n'
    )
    return str(path)


def _scenario_yaml(tmp_path: Path) -> Path:
    path = tmp_path / "s.yaml"
    path.write_text(
        "name: s1866\ntiming: step_based\npercepts:\n"
        "  - at: 0\n    source: cli\n    cli_input: hello\n    salience: 0.5\n    novelty: 0.5\n"
    )
    return path


def _drive_imagine(tmp_path: Path, spy: list[Any]) -> None:
    from maxim.api import imagine

    imagine("g", model="m1866")


def _drive_campaign(tmp_path: Path, spy: list[Any]) -> None:
    from maxim.api import campaign

    campaign(_campaign_yaml(tmp_path), model="m1866")


def _drive_research(tmp_path: Path, spy: list[Any]) -> None:
    from maxim.api import research

    research("g", model="m1866")


def _drive_run_campaign(tmp_path: Path, spy: list[Any]) -> None:
    from maxim.simulation.experiment import run_campaign

    run_campaign(str(_scenario_yaml(tmp_path)), aut_model="m1866")


def _drive_curriculum(tmp_path: Path, spy: list[Any]) -> None:
    import maxim.simulation.orchestrator as orchestrator
    from maxim.simulation.curriculum_runner import run_curriculum

    fixture = _scenario_yaml(tmp_path)
    spec = tmp_path / "curriculum.yaml"
    spec.write_text(f"name: c1866\nstages:\n  - name: one\n    fixture: {fixture.name}\n    turns: 1\n")
    run_curriculum(spec, sim_runner=orchestrator.start_simulation_mode)


def _drive_roy(tmp_path: Path, spy: list[Any]) -> None:
    import maxim.simulation.orchestrator as orchestrator
    from maxim.simulation.roy_runner import _ArmSpec, _run_arm

    _run_arm(_ArmSpec(name="a", substrate="blank", system_prompt=""), {}, orchestrator.start_simulation_mode)


def _drive_benchmark(tmp_path: Path, spy: list[Any]) -> None:
    from maxim.simulation.benchmark import BenchmarkRunner

    BenchmarkRunner(models=["m1866"], suite_path="scenarios/benchmarks/quick_check.yaml").run()


@pytest.mark.parametrize(
    "drive",
    [
        _drive_imagine,
        _drive_campaign,
        _drive_research,
        _drive_run_campaign,
        _drive_curriculum,
        _drive_roy,
        _drive_benchmark,
    ],
    ids=["imagine", "campaign", "research", "run_campaign", "curriculum", "roy", "benchmark"],
)
def test_every_unattended_entry_point_runs_inside_the_scope(
    drive: Callable[[Path, list[Any]], None], spy: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runtime half: each unattended entry point reaches the sim inside ``unattended_run()``."""
    import maxim.simulation.sim_teardown as teardown

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "home"))
    with pytest.raises(_Reached):
        drive(tmp_path, spy)
    assert spy == [teardown.UNATTENDED_JOIN_CEILING_S], f"the run was reached outside the scope: {spy}"
    assert teardown.unattended_ceiling() is None, "the scope outlived the entry point"


# ── The CLI's campaign branch re-raises every expected run stop (Y3, G-1) ──────────────────────────────────────────


def _expected_run_stop_members() -> list[type[BaseException]]:
    from maxim.exceptions import EXPECTED_RUN_STOPS

    return list(EXPECTED_RUN_STOPS)  # every member, AdventureStillEnding included (#1866 PR 3, Y3)


def test_expected_run_stops_is_run_refusals_stop_still_pending_and_adventure_still_ending() -> None:
    """``AdventureStillEnding`` joins it in PR 3, which creates the type (§5, §11); ``RUN_REFUSALS`` is unchanged (X7).
    ``ResumeStoreUnloadable`` joins it in #2066: a resumed run whose saved memory did not load is an expected stop."""
    from maxim.exceptions import (
        EXPECTED_RUN_STOPS,
        RUN_REFUSALS,
        AdventureStillEnding,
        ResumeStoreUnloadable,
        StopStillPending,
    )

    assert set(EXPECTED_RUN_STOPS) == {*RUN_REFUSALS, StopStillPending, AdventureStillEnding, ResumeStoreUnloadable}
    assert StopStillPending not in RUN_REFUSALS, "RUN_REFUSALS is unchanged: SECURITY ∪ CONFIG"
    assert AdventureStillEnding not in RUN_REFUSALS, "an adventure still ending is expected, not an operator refusal"
    assert ResumeStoreUnloadable not in RUN_REFUSALS, "broad LLM-build handlers re-raise RUN_REFUSALS; not this"


@pytest.mark.parametrize("stop", _expected_run_stop_members(), ids=lambda c: c.__name__)
def test_the_campaign_branch_reraises_expected_run_stops(
    stop: type[BaseException],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import maxim.exceptions as exceptions
    from maxim import cli, cli_signals
    from maxim.embodiment import component_registry
    from maxim.simulation import dm_schema, orchestrator

    assert stop in getattr(exceptions, "EXPECTED_RUN_STOPS", ())
    error = stop.__new__(stop)

    def _raises(**_k: object) -> None:
        raise error

    monkeypatch.setattr(cli_signals, "entered_sim_mode", lambda: None)
    monkeypatch.setattr(cli, "_setup_interactive_display", lambda: None)
    monkeypatch.setattr(component_registry, "ComponentRegistry", lambda **_k: object())
    monkeypatch.setattr(dm_schema, "load_campaign", lambda *_a, **_k: SimpleNamespace(name="c"))
    monkeypatch.setattr(dm_schema, "validate_campaign", lambda _c: [])
    monkeypatch.setattr(orchestrator, "start_simulation_mode", _raises)
    with pytest.raises(stop) as raised:
        cli._run_menu_sim(f"campaign:{tmp_path / 'c.yaml'}")
    assert raised.value is error
    assert "Failed to load campaign" not in capsys.readouterr().out


# ── No tail snapshots a live AUT (round 1, architecture D1) ─────────────────────────────────────────────────────────


def test_an_interrupt_with_a_wedged_aut_takes_no_aut_state_snapshot(run: Any) -> None:
    """A throwaway AUT that never exits: the interrupted run's one save reads none of its stores."""

    def _interrupt(i: int) -> None:
        if i == 2:
            raise KeyboardInterrupt

    aut = _FakeThread(life=math.inf, on_join=_interrupt)
    tail = run.make(aut_thread=aut, adopted=False)
    with pytest.raises(KeyboardInterrupt):
        run.end_run(tail)
    assert aut.is_alive() and _stages(run.events) == ["interrupted"]
    assert "save_aut_state" not in _names(run.events), "the snapshot read a live AUT's stores"


def test_a_late_stop_with_a_wedged_aut_takes_no_aut_state_snapshot(run: Any) -> None:
    seen: dict[str, float] = {}
    aut = _FakeThread(on_join=_stop_at_join(2, 0.5, seen))
    tail = run.make(aut_thread=aut, adopted=False)
    run.end_run(tail)
    assert aut.is_alive() and _stages(run.events) == ["late"]
    assert "save_aut_state" not in _names(run.events), "the snapshot read a live AUT's stores"


def test_a_stopped_runs_late_save_takes_no_aut_state_snapshot_of_a_live_aut(run: Any) -> None:
    """The stop path's same hole (main's): its late save snapshotted an AUT whose bounded join had expired."""
    request_stop("test 1866", Deadline.after(5.0))
    tail = run.make(aut_thread=_FakeThread(), adopted=False)
    run.end_run(tail)
    assert _stages(run.events) == ["early", "late"]
    assert "save_aut_state" not in _names(run.events)


def test_a_live_dm_thread_counts_as_a_live_writer(run: Any) -> None:
    """The DM thread is a registry writer too (#1866 F4): started through the run's RunWriters, it keeps the run's
    writers alive until it exits (#1866 PR 3)."""
    import maxim.simulation.sim_teardown as teardown

    tail = run.make(aut_thread=_FakeThread(life=0.0))
    tail.writers = teardown.RunWriters()
    assert not teardown._writers_alive(tail)
    gate = threading.Event()
    dm = tail.writers.start_writer(tail.writers.writer_thread("sim.dm", gate.wait))
    assert teardown._writers_alive(tail)
    gate.set()
    dm.join(5.0)
    assert not teardown._writers_alive(tail)


# ── A stop during the release (executor SF-2) ───────────────────────────────────────────────────────────────────────


def test_a_stop_during_the_release_bounds_the_save(run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import maxim.simulation.sim_teardown as teardown

    real = teardown.STEP_FUNCTIONS[teardown.CLEANUP_SANDBOX]

    def _cleanup(*a: Any, **k: Any) -> None:
        request_stop("test 1866", Deadline.after(5.0))
        real(*a, **k)

    monkeypatch.setitem(teardown.STEP_FUNCTIONS, teardown.CLEANUP_SANDBOX, _cleanup)
    tail = run.make(aut_thread=_FakeThread(life=1.0))
    run.end_run(tail)
    assert tail.stop is not None and _stages(run.events) == ["late"]
    [provenance] = [k for name, k in run.events if name == "provenance"]
    assert provenance.get("deadline") is not None, "the save's provenance ran unbounded under the stop"
    assert "analyze_simulation" not in _names(run.events)


# ── §3 (ii)'s second half: a loop inside a blocking router call (executor SF-4) ─────────────────────────────────────


def test_a_loop_inside_a_blocking_router_call_leaves_the_join_at_its_timeout(run: Any) -> None:
    """The AUT thread is inside a synchronous ``router.complete`` when the run ends: ``request_shutdown()`` does not
    abandon an HTTP call in flight, so the loop leaves at the call's own timeout, then at its stop check, and the
    join to exit returns with it (no wait cycle)."""
    timeout_s = 0.5
    stop_event = threading.Event()

    def _complete(*, timeout: float) -> str:
        time.sleep(timeout)  # a call that runs to its HTTP timeout
        return ""

    def _loop() -> None:
        while not stop_event.is_set():
            _complete(timeout=timeout_s)

    aut = threading.Thread(target=_loop, name="sim.aut", daemon=True)
    aut.start()
    tail = run.make(aut_thread=aut)
    tail.stop_event = stop_event
    started = time.monotonic()
    run.end_run(tail)
    assert not aut.is_alive() and time.monotonic() - started < timeout_s + 2.0


# ── The bound channel and the scope's guards (round 1, S1/S2/N6) ────────────────────────────────────────────────────


def test_a_join_step_refuses_a_wrong_bound_channel() -> None:
    import maxim.simulation.sim_teardown as teardown

    for wrong in (object(), None):  # None: a throwaway would swallow an interrupt and hide a ceiling hit
        with pytest.raises(teardown.TeardownArmError):
            teardown._checked_run_wait(wrong, None)
    wait = teardown._RunWait(Deadline.after(5.0), adopted=False)
    with pytest.raises(teardown.TeardownArmError):
        teardown._checked_run_wait(wait, Deadline.after(5.0))
    assert teardown._checked_run_wait(wait, wait.bound) is wait and teardown._checked_run_wait(wait, None) is wait


@pytest.mark.parametrize("step", ["join_aut_thread", "join_dm_thread"])
def test_a_join_step_armed_without_its_run_wait_escapes_the_walk(step: str) -> None:
    """A wrong arm is a programming error: walk_steps lets it escape instead of logging it as a release fault."""
    import maxim.simulation.sim_teardown as teardown

    resource = (_FakeThread(life=0.0), None) if step == "join_aut_thread" else (_FakeThread(), [], None)
    with pytest.raises(teardown.TeardownArmError):
        teardown.walk_steps((step,), lambda _s: [resource], bound=None, writers=teardown.RunWriters())


def test_a_console_run_is_attended_inside_an_inherited_unattended_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """``MaximHandle._run_sim`` enters ``attended_run()``: the CLI's scope (interactive OFF, which the handle forces)
    never reaches a console run through an inherited context."""
    import maxim.simulation.orchestrator as orchestrator
    import maxim.simulation.sim_teardown as teardown
    from maxim.console.handle import MaximHandle

    seen: list[Any] = []

    def _spy(**_k: Any) -> Any:
        seen.append(teardown.unattended_ceiling())
        raise _Reached

    monkeypatch.setattr(orchestrator, "start_simulation_mode", _spy)
    monkeypatch.setattr("maxim.console.handle._report_aut_live", lambda *a, **k: None)
    monkeypatch.setattr(orchestrator._CampaignToolLease, "snapshot", classmethod(lambda cls, reg: None))
    handle = MaximHandle.__new__(MaximHandle)
    handle._campaign_lock = threading.Lock()
    handle._stopped = False
    handle._stop_talk_loop = lambda **_k: None  # type: ignore[method-assign]
    handle.instance = SimpleNamespace(tool_registry=type("Registry", (), {})())
    with teardown.unattended_run(only_if=lambda: True), pytest.raises(_Reached):
        handle._run_sim()
    assert seen == [None]


def test_a_tail_less_walker_records_an_interrupt_and_finishes_its_join() -> None:
    """#1839 PR B's ledger walks the steps with no SimTail: an interrupt is recorded and bounded, never propagated."""
    import maxim.simulation.sim_teardown as teardown

    def _interrupt(i: int) -> None:
        if i == 1:
            raise KeyboardInterrupt

    aut = _FakeThread(life=5.0, on_join=_interrupt)
    wait = teardown._RunWait(None, adopted=False)
    teardown.join_aut_thread(aut, wait, bound=None)
    assert wait.interrupted and wait.bound is not None and not aut.is_alive()
    assert current_stop() is None


@pytest.mark.parametrize("ceiling_s", [0, -1.0, math.inf, math.nan])
def test_unattended_run_refuses_a_ceiling_that_bounds_nothing(ceiling_s: float) -> None:
    import maxim.simulation.sim_teardown as teardown

    with pytest.raises(ValueError):
        with teardown.unattended_run(ceiling_s=ceiling_s):
            pass


def test_the_ceiling_is_read_with_or_without_a_tail() -> None:
    import maxim.simulation.sim_teardown as teardown

    with teardown.unattended_run(ceiling_s=7.0):
        assert teardown._RunWait(None, adopted=False)._ceiling_s == 7.0
        assert teardown._RunWait(None, adopted=True)._ceiling_s == 7.0, "#1866 PR 3: an adopted join is bounded too"


@pytest.mark.parametrize("mode, expected", [("off", 300.0), ("on", None)])
def test_the_cli_scope_applies_only_with_interactive_off(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: float | None
) -> None:
    """A CLI sim with interactive OFF (a harness's ``--interactive false``) is unattended; ON is attended."""
    import maxim.simulation.sim_teardown as teardown
    from maxim import cli
    from maxim.simulation.sim_logger import get_interactive_mode, set_interactive_mode

    seen: list[Any] = []
    before = get_interactive_mode()

    def _main_impl(argv: Any) -> int:
        set_interactive_mode(mode)  # what _main_impl resolves from --interactive
        seen.append(teardown.unattended_ceiling())
        return 0

    monkeypatch.setattr(cli, "_main_impl", _main_impl)
    try:
        assert cli._main_guarded([]) == 0
    finally:
        set_interactive_mode(before)
    assert seen == [expected]
    assert teardown.unattended_ceiling() is None


def test_no_new_prompt_after_a_ceiling_hit_and_nothing_to_carry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The post-sim ``/new`` prompt is for an interactive run with no stop and no ceiling hit, and ``/new`` carries
    no session whose AUT state was not saved."""
    import maxim.simulation.orchestrator as orchestrator
    import maxim.simulation.sim_teardown as teardown

    wait = teardown._RunWait(None, adopted=False)
    tail = SimpleNamespace(is_interactive=True, stop=None, run_wait=wait, join_ceiling_hit=False)
    assert orchestrator._prompt_unless_stopped(tail)  # type: ignore[arg-type]
    tail.join_ceiling_hit = True
    assert not orchestrator._prompt_unless_stopped(tail)  # type: ignore[arg-type]
    monkeypatch.setattr(orchestrator, "_await_aut_session_end_before_new", lambda _hub: None)
    monkeypatch.setattr(orchestrator, "save_session_aut_state", lambda *_a, **_k: False)
    carried = SimpleNamespace(aut_memory_hub=None, persistent_agent=None)
    from maxim.simulation.report import SimulationReport

    assert orchestrator._save_for_new(carried, SimulationReport(session_id="s1"), "reports") is None


def test_a_stop_with_no_deadline_leaves_the_ceiling_in_force(
    run: Any, live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop whose deadline is ``Deadline.none()`` is no bound (NIT-1): the join keeps its slices, so the
    unattended ceiling still ends it. Short slices, so the stop is read inside the join, before the ceiling."""
    import maxim.simulation.sim_teardown as teardown

    monkeypatch.setattr(teardown, "_JOIN_SLICE_S", 0.05)

    tail = run.make(aut_thread=live.thread, adopted=False)
    timer = threading.Timer(0.1, lambda: request_stop("test 1866", Deadline.none()))
    timer.start()
    started = time.monotonic()
    with teardown.unattended_run(ceiling_s=0.5):
        run.end_run(tail)
    timer.join()
    assert time.monotonic() - started < 5.0 and tail.stop is not None
    assert tail.join_ceiling_hit, "the ceiling stopped bounding the join once an unbounded stop was seen"


def test_after_a_ceiling_hit_the_dm_thread_is_not_joined_again(run: Any, live: Any) -> None:
    import maxim.simulation.sim_teardown as teardown

    tail = run.make(aut_thread=live.thread, adopted=False)
    dm = _FakeThread()
    tail.dm_thread = dm
    with teardown.unattended_run(ceiling_s=0.2):
        run.end_run(tail)
    assert tail.join_ceiling_hit and dm.joins == [], "the DM join waited (and warned) again after the ceiling"


def test_a_stopped_adopted_run_does_not_warn_about_the_ceiling(run: Any, caplog: pytest.LogCaptureFixture) -> None:
    import maxim.simulation.sim_teardown as teardown

    request_stop("test 1866", Deadline.after(5.0))
    tail = run.make(aut_thread=_FakeThread(life=1.0), adopted=True)
    with caplog.at_level(logging.WARNING, logger="maxim.simulation.sim_teardown"):
        with teardown.unattended_run(ceiling_s=0.2):
            run.end_run(tail)
    assert "unattended_run() ignored" not in caplog.text, "a stopped tail is bounded anyway: no warning"


def test_a_failed_save_after_an_interrupt_still_raises_the_interrupt(run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """NIT-3: the interrupted run's save raising must not turn the KeyboardInterrupt into an OSError."""
    import maxim.simulation.report as report_mod

    def _interrupt(i: int) -> None:
        if i == 2:
            raise KeyboardInterrupt

    def _save_fails(*a: Any, **k: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(report_mod, "save_report", _save_fails)
    tail = run.make(aut_thread=_FakeThread(life=5.0, on_join=_interrupt))
    with pytest.raises(KeyboardInterrupt) as raised:
        run.end_run(tail)
    assert isinstance(raised.value.__cause__, OSError)


def test_a_stopped_tail_whose_stop_has_no_deadline_keeps_the_ceiling(run: Any, live: Any) -> None:
    """The stop path's bound is the stop's share; ``Deadline.none()``'s is infinite, which is no bound (NIT-1): the
    join keeps its slices and the unattended ceiling ends it, never a ``join(TIMEOUT_MAX)``."""
    import maxim.simulation.sim_teardown as teardown

    request_stop("test 1866", Deadline.none())
    tail = run.make(aut_thread=live.thread, adopted=False)
    started = time.monotonic()
    with teardown.unattended_run(ceiling_s=0.3):
        run.end_run(tail)
    assert time.monotonic() - started < 5.0 and tail.join_ceiling_hit


def test_an_interrupt_in_a_bounded_join_joins_again_within_the_bound(run: Any) -> None:
    """Under a stop's bound, a KeyboardInterrupt cuts the join; the join resumes for what is left of the bound, so an
    AUT that ends inside it is released (not skipped) before the interrupt is re-raised."""
    request_stop("test 1866", Deadline.after(5.0))

    def _interrupt(i: int) -> None:
        if i == 1:
            raise KeyboardInterrupt

    aut = _FakeThread(life=1.0, on_join=_interrupt)
    tail = run.make(aut_thread=aut)
    with pytest.raises(KeyboardInterrupt):
        run.end_run(tail)
    assert not aut.is_alive() and [a for name, a in run.events if name == "lease_restore"] == [False]


def test_a_mid_join_stop_cleared_before_the_release_still_reaches_tail_stop(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop the waits saw is handed to ``tail.stop`` even if its owner clears the request before the tail reads
    it again: the run's waits were bounded by it, so it takes the late save, not a normal one."""
    import maxim.simulation.sim_teardown as teardown
    from maxim.utils.cancellation import clear_stop_request

    real = teardown.STEP_FUNCTIONS[teardown.CLEANUP_SANDBOX]

    def _cleanup(*a: Any, **k: Any) -> None:
        clear_stop_request()
        real(*a, **k)

    monkeypatch.setitem(teardown.STEP_FUNCTIONS, teardown.CLEANUP_SANDBOX, _cleanup)
    seen: dict[str, float] = {}
    tail = run.make(aut_thread=_FakeThread(on_join=_stop_at_join(3, 4.0, seen)))
    run.end_run(tail)
    assert tail.stop is not None and current_stop() is None
    assert _stages(run.events) == ["late"]


def test_a_stop_after_the_joins_still_bounds_the_orchestrator_shutdown(run: Any) -> None:
    """The stop is re-read before EACH wait step, not only in the join slices: one that lands while the LLM workers
    stop (after the joins) still bounds ``SHUT_DOWN_ORCH_INSTANCE``."""
    tail = run.make(aut_thread=_FakeThread(life=1.0))
    worker = MagicMock()
    worker.stop.side_effect = lambda: request_stop("test 1866", Deadline.after(4.0))
    tail.aut_llm_worker = worker
    run.end_run(tail)
    [kwargs] = [k for name, k in run.events if name == "orch_shutdown"]
    assert kwargs.get("deadline") is not None, "the orchestrator shutdown after a stop ran unbounded"
    assert tail.stop is not None and _stages(run.events) == ["late"]


def test_every_join_logs_how_long_the_tail_waited(caplog: pytest.LogCaptureFixture) -> None:
    """The §3 (iv) instrument: each join logs one parseable ``join_wait`` INFO line with the wait and its outcome, so
    the added wait's p50/p95 over CLI throwaway runs can be read from the run's JSONL."""
    import re
    import threading

    import maxim.simulation.sim_teardown as teardown

    release = threading.Event()
    thread = threading.Thread(target=lambda: release.wait(5.0), name="sim.aut", daemon=True)
    thread.start()
    threading.Timer(0.3, release.set).start()
    wait = teardown._RunWait(None, adopted=False)
    with caplog.at_level("INFO", logger="maxim.simulation.sim_teardown"):
        wait.join(thread, "AUT thread", key="aut")
    records = [r for r in caplog.records if getattr(r, "event", None) == "join_wait"]
    assert len(records) == 1, [r.getMessage() for r in caplog.records]
    data = records[0].data  # type: ignore[attr-defined]  # what the MAXIM_LOG_FILE JSONL keeps
    assert data["what"] == "aut" and data["alive"] is False and 0.2 <= data["seconds"] < 5.0
    assert data["adopted"] is False and data["cut_by"] == "none"
    lines = [records[0].getMessage()]
    m = re.fullmatch(r"join_wait what=aut seconds=(\d+\.\d{3}) alive=False adopted=False cut_by=none", lines[0])
    assert m is not None, lines[0]
    assert 0.2 <= float(m.group(1)) < 5.0


# ── B0b: the provenance's finish reason is the report's, at every tail ──────


def test_b0b_an_interrupted_tail_keys_the_aut_verdict_on_cancel_not_the_narrators_status(run: Any) -> None:
    """A Ctrl+C in a join slice after the narrator finished ``max_turns``: the report says ``cancel`` (D22), so the
    AUT-model verdict must too; it once got ``max_turns`` (citable), which could stamp ``established`` on an abort."""
    from maxim.simulation.serving_provenance import aut_attribution

    def _interrupt(i: int) -> None:
        if i == 2:
            raise KeyboardInterrupt

    tail = run.make(aut_thread=_FakeThread(life=5.0, on_join=_interrupt), finish_context={"status": "max_turns"})
    with pytest.raises(KeyboardInterrupt):
        run.end_run(tail)
    [prov] = [k for name, k in run.events if name == "provenance"]
    assert prov["finish_reason"] == "cancel" and _finish_reasons(run.events) == ["cancel"]
    assert "not_citable_finish" in aut_attribution({}, finish_reason=prov["finish_reason"], worker_router_match=True)[1]


def test_b0b_a_normal_tail_hands_the_provenance_the_reports_finish_reason(run: Any) -> None:
    tail = run.make(aut_thread=_FakeThread(life=0.0), finish_context={"status": "max_turns"})
    run.end_run(tail)
    [prov] = [k for name, k in run.events if name == "provenance"]
    assert prov["finish_reason"] == "max_turns" and _finish_reasons(run.events) == ["max_turns"]


def test_b0b_a_stop_during_the_provenance_cannot_split_the_reports_reason_from_it(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B0b delta review (all three lenses): an interrupted tail resolves ``cancel`` and computes its provenance; a stop
    arriving inside that computation once made the report's own re-resolution ``yielded``, so report.json and the
    provenance judged on it disagreed. The stopped tail now hands the report the reason it judged."""

    def _provenance_then_stop(*a: Any, **k: Any) -> dict[str, int]:
        run.events.append(("provenance", k))
        if current_stop() is None:
            request_stop("test b0b", Deadline.after(5.0))
        return {"s": 1}

    monkeypatch.setattr(run.teardown, "run_provenance", _provenance_then_stop)

    def _interrupt(i: int) -> None:
        if i == 2:
            raise KeyboardInterrupt

    tail = run.make(aut_thread=_FakeThread(life=5.0, on_join=_interrupt), finish_context={"status": "max_turns"})
    with pytest.raises(KeyboardInterrupt):
        run.end_run(tail)
    assert yield_requested(), "the probe's stop never arrived, so this test would pass vacuously"
    [prov] = [k for name, k in run.events if name == "provenance"]
    assert prov["finish_reason"] == "cancel" and _finish_reasons(run.events) == ["cancel"]


def test_b0b_save_run_report_refuses_a_provenance_without_its_finish_reason(run: Any) -> None:
    tail = run.make(aut_thread=_FakeThread(life=0.0))
    with pytest.raises(TypeError, match="together"):
        run.teardown.save_run_report(tail, provenance={"s": 1})
    with pytest.raises(TypeError, match="together"):
        run.teardown.save_run_report(tail, finish_reason="max_turns")


def test_b0b_every_tail_resolves_its_finish_reason_through_one_helper() -> None:
    """Static pin over sim_teardown: every function that hands ``_sim_provenance`` a finish reason, and the one that
    hands ``build_report`` one, binds it from ``_tail_finish_reason(tail)`` (which passes both join flags), and
    nothing outside that helper calls ``_resolve_finish_reason``."""
    import ast
    import inspect

    import maxim.simulation.sim_teardown as teardown

    tree = ast.parse(inspect.getsource(teardown))
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    resolvers = [
        f.name
        for f in fns
        for c in ast.walk(f)
        if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "_resolve_finish_reason"
    ]
    assert resolvers == ["_tail_finish_reason"]
    users = [
        f
        for f in fns
        if any(
            isinstance(c, ast.Call) and getattr(c.func, "id", None) in ("_sim_provenance", "build_report")
            for c in ast.walk(f)
        )
    ]
    assert {f.name for f in users} >= {"save_run_report", "_end_stopped_run", "_end_late_stopped_run"}
    for f in users:
        binds = [
            ast.unparse(a.value)
            for a in ast.walk(f)
            if isinstance(a, ast.Assign) and [ast.unparse(t) for t in a.targets] == ["finish_reason"]
        ]
        assert binds == ["_tail_finish_reason(tail)"], (f.name, binds)
    # A stopped tail's report states the reason its provenance was judged on: every save_run_report call that hands
    # it a provenance hands it the bound finish_reason too (B0b delta review).
    saves = [
        c
        for f in fns
        for c in ast.walk(f)
        if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "save_run_report"
    ]
    # ...and every _sim_provenance call is handed that same bound reason, never a literal or another expression.
    provenance_calls = [
        c
        for f in fns
        for c in ast.walk(f)
        if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "_sim_provenance"
    ]
    assert provenance_calls, "_sim_provenance has no callers in sim_teardown"
    for c in provenance_calls:
        assert len(c.args) >= 2 and ast.unparse(c.args[1]) == "finish_reason", ast.unparse(c)
    assert saves, "save_run_report has no callers in sim_teardown"
    for c in saves:
        kw = {k.arg: ast.unparse(k.value) for k in c.keywords}
        if "provenance" in kw:
            assert kw.get("finish_reason") == "finish_reason", ast.unparse(c)
