"""The end of a simulation run: shut its loops down, release what it held, save its report and build its result.

Moved out of ``orchestrator.py::start_simulation_mode`` (its tail, everything after the orchestrator loop returns) by
the decomposition's tail slice (roadmap_1_3_x.md §"The decomposition"; #1438 PR 1c, owner decision D5), behaviour
unchanged: each phase below is the tail's code verbatim, in the tail's order, reading the run's state from one
:class:`SimTail`. ``start_simulation_mode`` keeps the interactive post-sim prompt (it re-enters
``start_simulation_mode`` for a new goal, and the characterization harness patches its reader through
``orchestrator``) and calls the phases around it:

    end_run (shut_down_run -> release_run_resources -> save_run_report -> run_roundup)
    -> (the post-sim prompt in orchestrator.py, when the run is interactive)
    -> finish_run (emit_requested_report -> print_run_report, without the prompt -> build_simulation_result)

``_resolve_finish_reason`` and ``_sim_provenance`` moved with the code: the tail was their only caller.

Under a process stop request (#1438 PR 1c, owner decisions D2 and D4), :func:`end_run` reorders and bounds the same
phases instead: it signals the loops, saves an EARLY, partial report before any wait, waits within the tail's share of
the stop's deadline, releases what the run held, saves the LATE report only if time is left, and skips the LLM
roundup. With no stop request every step and order is the one above.

With no stop request the AUT and DM threads are joined until they exit (#1866 PR 1a;
docs/plans/lease_restore_live_aut_approach.md §4), not for a fixed 5 s or 300 s, so nothing is released under a live
loop. What still bounds that join: a stop request seen before a wait step or in a join slice (one bound for every
remaining wait, :class:`_RunWait`), the caller's :func:`unattended_run` ceiling (the typed abort
``aut_join_ceiling``), and a KeyboardInterrupt in a join slice (``cancel``, this run only).

Two entry-side checks live here too, beside the gate they share a home with (:func:`refuse_while_adventure_ending`):
:func:`refuse_goal_without_arc`, the run's entry arc check, and :func:`new_goal_refused`, its ``/new`` form, next to
:func:`generative_for_new_goal`, which already reads the arcs.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from maxim.simulation.report import run_provenance
from maxim.simulation.sim_types import SimulationResult, build_basic_analysis as _build_basic_analysis
from maxim.simulation.stdin_lines import STOP_JOIN_S, stop_reader
from maxim.utils.cancellation import StopRequest, current_stop, yield_requested
from maxim.utils.deadline import Deadline
from maxim.utils.logging import log_swallowed_exception, quiet_console_handlers

logger = logging.getLogger(__name__)

# The tail's share of what is left of a stop's deadline when the tail starts. The console's drain
# (console/server.py::_drain_and_stop_handle) joins the run thread for share(0.4) of ITS bound, so a tail started at
# t0 into a budget B ends at t0 + 0.35 * (B - t0), inside that join while t0 < 0.077 B. A tail started later is caught
# by MaximHandle.stop's campaign-lock wait (share(0.3), ending near 0.58 B) while t0 < ~0.35 B; later still, the tail
# ends by B but after the drain judged the run thread, which reports an overrun and leaves the request set (fail
# closed). The tail shares the REQUEST's deadline; the drain waits on the tighter of it and its own. Not capped by the
# bound: each LLM worker's stop (its own joins, up to ~6 s) and the late save's AUT-state write, which the early
# save's time does not estimate. The rest of the deadline stays for the SimulationResult, the handle's lease safety net
# and the drain's own agent shutdown.
_SIM_TAIL_SHARE = 0.35
# The late report save starts only with more than this left (or more than the early save took, if longer).
_LATE_SAVE_FLOOR_S = 0.5

# Join-to-exit (#1866 PR 1a): an unbounded join waits in slices this long, so a stop request or a KeyboardInterrupt
# is seen within one, and logs a WARNING each time this much more has passed with the thread still running.
_JOIN_SLICE_S = 1.0
_JOIN_WARN_EVERY_S = 300.0
# The unattended ceiling's default: the adopted agent's old fixed join, long enough for a real session end.
UNATTENDED_JOIN_CEILING_S = 300.0
# (ceiling_s, only_if): only_if None, or a predicate read when a run reads the ceiling (the CLI's: interactive OFF).
_UNATTENDED_CEILING: ContextVar[tuple[float, Callable[[], bool] | None] | None] = ContextVar(
    "maxim_sim_unattended_join_ceiling", default=None
)


@contextmanager
def unattended_run(
    ceiling_s: float = UNATTENDED_JOIN_CEILING_S, *, only_if: Callable[[], bool] | None = None
) -> Iterator[None]:
    """Run a simulation with no human to stop it (#1866 PR 1a, owner decision Q1 (a), 2026-11-30).

    A run's tail joins its AUT and DM threads until they exit; a human stops a wedged one (Ctrl+C, a console stop).
    A library or batch caller has no human, so it wraps its run in this scope: a join still running after
    ``ceiling_s`` stops, the run releases what it can with the AUT still live (the stop path's skip-and-log), skips
    its roundup and ends as the typed abort ``aut_join_ceiling`` (exit 4). Read once per run on the run thread, so it
    scopes the run the caller starts, nested ``/new`` runs included, and nothing in another thread. ``only_if``: the
    scope applies only to a run that reads it while this returns True (the CLI's whole-process scope: interactive mode
    OFF, a harness's ``maxim --sim --interactive false``). An adopted agent's run ignores it until #1866 PR 3 (its
    lease would be left in campaign shape). Every sim call site is attended or wrapped:
    ``tests/unit/test_join_to_exit_1866.py``'s census."""
    if not (isinstance(ceiling_s, (int, float)) and math.isfinite(ceiling_s) and ceiling_s > 0):
        raise ValueError(f"unattended_run(ceiling_s=) must be a positive, finite number of seconds, not {ceiling_s!r}")
    token = _UNATTENDED_CEILING.set((float(ceiling_s), only_if))
    try:
        yield
    finally:
        _UNATTENDED_CEILING.reset(token)


@contextmanager
def attended_run() -> Iterator[None]:
    """Run a simulation a human can stop, whatever scope the caller inherited (#1866 PR 1a, delta round 1): no
    unattended ceiling. ``MaximHandle._run_sim`` enters it, so the CLI's whole-process ``unattended_run(only_if=...)``
    cannot reach a console run through an inherited context (``asyncio.to_thread`` copies it, and free-threaded
    Python's threads inherit it); the handle forces interactive OFF, which that predicate would read as unattended."""
    token = _UNATTENDED_CEILING.set(None)
    try:
        yield
    finally:
        _UNATTENDED_CEILING.reset(token)


def unattended_ceiling() -> float | None:
    """The :func:`unattended_run` ceiling in force in this context, in seconds (None: an attended run)."""
    scope = _UNATTENDED_CEILING.get()
    if scope is None:
        return None
    ceiling_s, only_if = scope
    return ceiling_s if only_if is None or only_if() else None


def _stop_by_operator(stop_event: threading.Event, operator_stop: threading.Event) -> None:
    """A human ended the run (``/cancel``, Ctrl+C, an interrupted reader), so it reports ``cancel``.

    ``stop_event`` is also set when a runner simply finishes and again at shutdown, so it cannot tell a
    finished run from a cancelled one; only this helper sets ``operator_stop`` (#1002). Lives here, below the
    orchestrator (which imports it), so the tail's join slice can call it without importing the orchestrator
    (#1866 PR 1a)."""
    operator_stop.set()
    stop_event.set()


@dataclass
class SimTail:
    """The run state the tail reads, handed over once by ``start_simulation_mode``. In-process only, never persisted:
    every field is the run's own object (a thread, a bridge, a memory hub), named after the local it was."""

    is_interactive: Any
    stop_event: Any
    bridge: Any
    orchestrator_source: Any
    aut_thread: Any
    adopted: Any
    dm_thread: Any
    dm_error: Any
    aut_llm_worker: Any
    orch_llm_worker: Any
    orch_instance: Any
    aut_registry: Any
    aut_agent_id: Any
    # The AUT's RuntimeState: run_loop_stack's R4 record (``loop_components_absent``, #1858) is read from it into the
    # report's provenance. None: no AUT state, so the provenance says null ("unknown").
    aut_state: Any
    aut_default_network: Any
    aut_pain_bus: Any
    sim_sandbox: Any
    aut_imagination_trigger: Any
    aut_nac: Any
    aut_component_registry: Any
    start_time: Any
    # The process-wide JSON-parse counters at the run's start: the result reports their delta over the run (#1265).
    json_stats_at_start: Any
    orch_error: Any
    operator_stop: Any
    goal: Any
    mode: Any
    aut_hippocampus: Any
    aut_memory_hub: Any
    llm_router: Any
    session_id: Any
    start_provenance: Any
    resume_record: Any
    aut_router: Any
    fixture_result: Any
    persistent_agent: Any
    experiment_log: Any
    sim_tmpdir: Any
    aut_executor: Any
    aut_introspector: Any
    pre_campaign_turns: Any
    campaign_analysis: Any
    dm_rollup: Any
    # The run's ``sim.stdin`` reader (#1541): joined by _wait_for_run, so none of this run's readers is left when
    # end_run returns and the post-sim prompt reads stdin. None: no reader to join.
    stdin_thread: Any = None
    # The run's two ``MaximAgent``s (the AUT's and the narrator's), whose plan writers the tail stops (#1263). None:
    # that agent was never built.
    aut_agent: Any = None
    orch_agent: Any = None
    # The narrator's SpawnSubSimulationTool, whose last sub-run the tail ends (None: the run built none).
    spawn_tool: Any = None
    # The process stop request the tail ran under (None: no stop). end_run reads it at its entry, the wait steps
    # before each step and in each join slice, and end_run again after the release, before the roundup and before
    # returning (#1866 PR 1a, X1); the first one seen stays. The orchestrator's post-sim prompt and
    # build_simulation_result read this, never the live request.
    stop: StopRequest | None = None
    # The run's wait-step bound (_RunWait), set by _wait_for_run; the join steps take it as a resource. It holds what
    # cut the joins short: join_ceiling_hit and join_interrupted below read it.
    run_wait: _RunWait | None = None
    # The run's registry writers and the AUT-live walk owed to their exit (#1866 PR 3), set by the setup-abort
    # ledger's handoff(). None (a tail built without a ledger, in tests): liveness is read from the threads.
    writers: RunWriters | None = None

    @property
    def join_ceiling_hit(self) -> bool:
        """The unattended_run() ceiling ended a join with its thread still alive: the run ends as aut_join_ceiling."""
        return self.run_wait is not None and self.run_wait.ceiling_hit

    @property
    def join_interrupted(self) -> bool:
        """A KeyboardInterrupt in a join slice ended this run (cancel); end_run re-raises it after the release and
        save."""
        return self.run_wait is not None and self.run_wait.interrupted


def _sim_provenance(tail: SimTail, finish_reason: str, deadline: Deadline | None = None) -> dict[str, Any]:
    """The report's provenance (M1 + baseline floors B0 + B0b): extracted so ``start_simulation_mode`` does not grow.
    The AUT's and the narrator's serials come from the tail's ROUTERS (the objects every slot was handed, #1228),
    and ``finish_reason`` keys the AUT-model verdict (AT5).
    ``deadline``: a stopped sim's tail bound (``run_provenance`` skips the end code stamp and caps its waits).
    The tail's ``aut_state`` (the AUT's run state) supplies its ``run_loop_stack`` R4 record as
    ``loop_components_absent`` (#1858): the world components the AUT's loop ran without, or null when unknown (no
    state, or the loop never wrote it); and ``loop_components_omitted``, the components its call stated never wired
    (owner decision 2026-12-05), null the same way."""
    provenance = run_provenance(
        tail.start_provenance,
        llm_worker=tail.orch_llm_worker,
        aut_worker=tail.aut_llm_worker,
        llm_router=tail.llm_router,
        aut_router=tail.aut_router,
        finish_reason=finish_reason,
        resume=tail.resume_record,
        adopted=tail.adopted is not None,
        goal=tail.goal,
        deadline=deadline,
    )
    from maxim.runtime.bootstrap import loop_components_absent, loop_components_omitted

    aut_state = tail.aut_state
    provenance["loop_components_absent"] = loop_components_absent(aut_state) if aut_state is not None else None
    provenance["loop_components_omitted"] = loop_components_omitted(aut_state) if aut_state is not None else None
    return provenance


def _tail_finish_reason(tail: SimTail) -> str:
    """How the tail's run ended: ONE resolution for every place that needs it (the report's ``finish_reason``, and the
    finish reason the AUT-model verdict is keyed on, B0b AT5), so a join interrupt or the join ceiling can never give
    the provenance a citable reason while the report says ``cancel`` (B0b review, cross-confirmed)."""
    return _resolve_finish_reason(
        tail.orch_error,
        tail.bridge.finish_context or None,
        tail.operator_stop,
        join_ceiling_hit=tail.join_ceiling_hit,
        join_interrupted=tail.join_interrupted,
    )


def _resolve_finish_reason(
    orch_error: Any,
    finish_context: dict | None,
    operator_stop: threading.Event,
    *,
    join_ceiling_hit: bool = False,
    join_interrupted: bool = False,
) -> str:
    """How the run ended, in priority order:

    0. the process was asked to stop (``yield_requested()``, #1438 PR 1b) -> ``yielded``, a typed abort that outranks
       the statuses the stop itself causes (an ``llm_wedged`` or an ``error`` from abandoned calls; owner decision
       2026-10-30);
    1. the orchestrator raised -> ``error``;
    2. the tail's join was cut short (#1866 PR 1a): the :func:`unattended_run` ceiling -> ``aut_join_ceiling``, a
       KeyboardInterrupt in a join slice -> ``cancel``. Above ``finish_context``, so a narrator that already called
       ``finish_simulation`` cannot turn either into data (D22);
    3. a ``finish_context`` status (the LLM's ``finish_simulation``, or a guard -- max turns, a stall, the
       AUT dying, planning liveness -- distinguished by ``initiated_by``);
    4. a human stopped it (``operator_stop``: ``/cancel``, Ctrl+C) -> ``cancel``;
    5. otherwise a runner finished or the loops exited -> ``completed``.

    ``stop_event`` is deliberately not an input: a finished runner and the shutdown both set it, so it
    read every finished run as ``cancel`` (#1002).
    """
    if yield_requested():
        return "yielded"
    if orch_error:
        return "error"
    if join_ceiling_hit:
        return "aut_join_ceiling"
    if join_interrupted:
        return "cancel"
    if finish_context and finish_context.get("status"):
        return finish_context["status"]
    if operator_stop.is_set():
        return "cancel"
    return "completed"


def shut_down_run(tail: SimTail) -> _RunWait:
    """Signal every loop to stop, then wait for the AUT and DM threads, stop the LLM workers and shut the
    orchestrator instance down (persisting its memory). Returns the run's :class:`_RunWait`: whether a stop, a
    KeyboardInterrupt or the unattended ceiling cut the waits short, and the bound they fixed."""
    _signal_shutdown(tail)
    return _wait_for_run(tail, bound=None)


def _signal_shutdown(tail: SimTail) -> None:
    """Tell every loop, LLM call and runner to stop. Never waits."""
    from maxim.simulation.sim_logger import display_status, get_active_display

    _is_interactive = tail.is_interactive
    stop_event = tail.stop_event
    bridge = tail.bridge
    orchestrator_source = tail.orchestrator_source

    # ── Interactive: update scene header for post-sim phase ──────────────
    if _is_interactive:
        display = get_active_display()
        if display is not None:
            display.set_scene(title="Simulation Complete")
            display.set_prompt("> Generating report...")

    # ── Suppress noisy log output during shutdown ─────────────────────
    # LLM responses may still be in-flight from background threads: the console handlers go to WARNING to hide
    # [INFO] LLM tool_response lines. Never the logger's level, which would cut the JSONL run log too (#1476).
    quiet_console_handlers(logging.WARNING)

    # ── Shutdown everything (safe even after KeyboardInterrupt) ────────
    display_status("Shutting down agent loops...")
    signal_run_stop(stop_event, bridge, orchestrator_source)


def signal_run_stop(stop_event: Any, bridge: Any, orchestrator_source: Any) -> None:
    """Stop the run's LLM calls and loops: the process-wide LLM cancellation, the run's ``stop_event``, the bridge and
    the narrator's percept source. Never waits. The tail's :func:`_signal_shutdown` calls it, and so does the
    setup-abort ledger's stop stage (``sim_abort.py``, #1839 PR B), for a run that raises before its tail."""
    # Signal the process-wide LLM cancellation primitive FIRST so any
    # in-flight retry loops in anthropic/openai backends abandon pending
    # retries immediately. Without this, a user Ctrl+C during a rate-limit
    # backoff would keep burning cloud credits for up to ~50s while the
    # retry chain completes. See models/language/cancellation.py.
    try:
        from maxim.models.language.cancellation import request_shutdown

        request_shutdown()
    except Exception as e:
        logger.debug("Failed to signal LLM cancellation: %s", e)
    try:
        stop_event.set()
        bridge.finish()
        orchestrator_source.finish()
    except Exception as e:
        logger.warning("Error while signalling shutdown: %s", e, exc_info=True)


# ── The teardown steps (#1839 PR A; docs/plans/orchestrator_simrun_approach.md §8.2–§8.3) ─────────────────────────
# What a run releases at its end, in order. ``_wait_for_run`` walks the steps up to STOP_PLAN_THREADS and
# ``release_run_resources`` walks the rest, both through :func:`walk_steps`; the setup-abort ledger (PR B) walks the
# same table over the resources it armed, through the same function. Every step is ONE function with ONE shape,
# ``fn(*resource, bound=)`` (STEP_FUNCTIONS), so a walker only supplies each step's resources. A step
# added here is added to STEP_FUNCTIONS and _TAIL_RESOURCES too (test_sim_teardown_steps.py asserts all three); an
# abort-only step is added to STEP_FUNCTIONS and ``sim_abort.ABORT_ONLY_STEPS`` (test_sim_abort.py).
JOIN_STDIN_READER = "join_stdin_reader"
TEAR_DOWN_SUB_SIMULATION = "tear_down_sub_simulation"
JOIN_AUT_THREAD = "join_aut_thread"
JOIN_DM_THREAD = "join_dm_thread"
STOP_LLM_WORKER = "stop_llm_worker"
SHUT_DOWN_ORCH_INSTANCE = "shut_down_orch_instance"
STOP_PLAN_THREADS = "stop_plan_threads"
RESTORE_ADOPTED_LEASE = "restore_adopted_lease"
UNSUBSCRIBE_DN_PAIN_BRIDGE = "unsubscribe_dn_pain_bridge"
CLEANUP_SANDBOX = "cleanup_sandbox"
END_IMAGINATION_SESSION = "end_imagination_session"
STOP_SIM_LOGGING = "stop_sim_logging"
RESET_LLM_CANCELLATION = "reset_llm_cancellation"
# The abort-only steps (#1839 PR B): a run that raises before its tail releases these too, and the normal path releases
# them elsewhere (``sim_abort.ABORT_ONLY_STEPS`` names where, and places each in the abort's order). Not in
# TEARDOWN_STEPS or _TAIL_RESOURCES: ``end_run`` never walks them.
STOP_SPINNER = "stop_spinner"
SHUT_DOWN_AUT_INSTANCE = "shut_down_aut_instance"
RELEASE_START_PROVENANCE = "release_start_provenance"
RELEASE_SESSION_SINK = "release_session_sink"

TEARDOWN_STEPS: tuple[str, ...] = (
    JOIN_STDIN_READER,
    JOIN_AUT_THREAD,
    JOIN_DM_THREAD,
    TEAR_DOWN_SUB_SIMULATION,  # after every thread that could still spawn one has been joined
    STOP_LLM_WORKER,
    SHUT_DOWN_ORCH_INSTANCE,
    STOP_PLAN_THREADS,
    RESTORE_ADOPTED_LEASE,
    UNSUBSCRIBE_DN_PAIN_BRIDGE,
    CLEANUP_SANDBOX,
    END_IMAGINATION_SESSION,
    RESET_LLM_CANCELLATION,
    STOP_SIM_LOGGING,
)
# The waits (bounded under a stop), then the releases (the AUT-live ones skipped while the AUT may still run).
_WAIT_STEPS = TEARDOWN_STEPS[: TEARDOWN_STEPS.index(STOP_PLAN_THREADS) + 1]
_RELEASE_STEPS = TEARDOWN_STEPS[len(_WAIT_STEPS) :]
# The release steps that act on the AUT's live state, in table order: never run while a registry writer of the run
# is alive. walk_steps defers them to the last writer's exit (#1866 PR 3, RunWriters;
# docs/plans/lease_restore_live_aut_approach.md §5), on the tail's walk and the setup-abort ledger's alike.
AUT_LIVE_STEPS: tuple[str, ...] = tuple(
    s for s in TEARDOWN_STEPS if s in {RESTORE_ADOPTED_LEASE, UNSUBSCRIBE_DN_PAIN_BRIDGE, END_IMAGINATION_SESSION}
)


def join_stdin_reader(stdin_thread: Any, *, bound: Deadline | None) -> None:
    """The run's stop is set: its stdin reader ends at its next poll. Joined FIRST, before the post-sim prompt reads
    stdin, so no reader of this run is left to take the next line typed (#1541). None: no reader to join."""
    if stdin_thread is not None:
        stop_reader(stdin_thread, timeout_s=STOP_JOIN_S if bound is None else bound.cap(STOP_JOIN_S))


class _RunWait:
    """The wait steps' bound for one run's tail (#1866 PR 1a; docs/plans/lease_restore_live_aut_approach.md §4, X1).

    The ONE bound channel of the waits: a walker passes ``bound=run_wait.bound`` to each step, and a join step that
    gets both reads this, not ``bound``, since a stop seen inside its join changes it. ``bound`` starts as the
    stopped tail's deadline share, or None. With none, :meth:`current` re-reads ``current_stop()`` before each wait
    step and in each join slice: the first stop seen is kept (``stop``, which ``_wait_for_run`` hands to
    ``tail.stop``) and fixes ONE bound, ``stop.deadline.share(_SIM_TAIL_SHARE)``, for every remaining wait (none, for
    a stop with no deadline). A KeyboardInterrupt in a join slice fixes ``Deadline.after(ABNORMAL_EXIT_CAP_S)``
    instead and never makes a process stop (``request_stop()`` is process-wide, and nothing would clear it for the
    kernel's next run). The unattended ceiling, once hit, bounds the remaining waits by what is left of it. What it
    does not cut: a stop that arrives INSIDE a step already running unbounded (the orchestrator instance's
    ``shutdown()``); the bound applies from the next step. Not part of :func:`walk_steps`, which stays stop-agnostic.

    Holds no SimTail. A walker with none (the setup-abort ledger, #1839 PR B) builds ONE for its walk, as
    ``_wait_for_run`` does, and reads ``interrupted``/``ceiling_hit`` from it afterwards: without the run's events, an
    interrupt is recorded and the walk goes on bounded, never propagated; the walker re-raises it after its walk."""

    def __init__(
        self,
        bound: Deadline | None,
        *,
        adopted: bool,
        stop_event: threading.Event | None = None,
        operator_stop: threading.Event | None = None,
    ) -> None:
        self.bound = None if bound is not None and math.isinf(bound.at) else bound
        self.stop: StopRequest | None = None
        self.ceiling_hit = False
        self.interrupted = False
        self._adopted = adopted  # recorded by each join_wait record (an adopted join is a full consolidation)
        self._stop_event = stop_event
        self._operator_stop = operator_stop
        # The unattended ceiling, read once, on the run thread (where the caller's unattended_run() scope is). It bounds
        # an adopted agent's join too since #1866 PR 3: a hit leaves its AUT running, so its AUT-live steps are
        # deferred to that AUT's exit (RunWriters), never run beside it nor dropped.
        self._ceiling_s = unattended_ceiling()
        self._ceiling: Deadline | None = None

    def current(self) -> Deadline | None:
        """The bound for the next wait: fixed by the first stop (or interrupt, or ceiling hit) seen, None until then."""
        if self.bound is None and self.stop is None:
            stop = current_stop()
            if stop is not None:
                self.adopt_stop(stop)
        return self.bound

    def adopt_stop(self, stop: StopRequest) -> None:
        """Keep ``stop`` and, if no bound is fixed yet, fix the tail's share of its deadline: the one place that share
        is computed. An infinite deadline is no bound (NIT-1)."""
        self.stop = stop
        if self.bound is None:
            share = stop.deadline.share(_SIM_TAIL_SHARE)
            self.bound = None if math.isinf(share.at) else share

    def join(self, thread: Any, what: str, *, key: str) -> None:
        """Join ``thread`` until it exits (:meth:`_join`), then log how long the tail waited for it: one INFO record,
        event ``join_wait`` with data ``{what, seconds, alive, adopted, cut_by, ceiling_hit, interrupted}`` (``what``
        is the stable ``key``, ``aut`` or ``dm``; ``cut_by`` is how THIS join ended) (in the MAXIM_LOG_FILE
        JSONL), the instrument the #1866 approach note's §3 (iv) pass line reads (the p50/p95 of the added wait over
        CLI throwaway runs)."""
        started = time.monotonic()
        bounded_before = self.bound is not None
        interrupted_before = self.interrupted
        try:
            self._join(thread, what)
        finally:
            # How THIS join ended, not the run's flags: an earlier ceiling hit skips a later join ("ceiling", ~0 s).
            if self.interrupted and not interrupted_before:
                cut_by = "interrupt"
            elif self.ceiling_hit:
                cut_by = "ceiling"
            elif bounded_before or self.bound is not None:
                cut_by = "stop"
            else:
                cut_by = "none"
            fields = {
                "what": key,
                "seconds": round(time.monotonic() - started, 3),
                "alive": bool(getattr(thread, "is_alive", lambda: False)()),
                "adopted": self._adopted,
                "cut_by": cut_by,
                "ceiling_hit": self.ceiling_hit,
                "interrupted": self.interrupted,
            }
            # The MAXIM_LOG_FILE JSONL keeps only ``event`` and ``data`` (utils/structured_logging.py), so the fields
            # ride there; the message repeats them for the console.
            logger.info(
                "join_wait what=%(what)s seconds=%(seconds).3f alive=%(alive)s adopted=%(adopted)s cut_by=%(cut_by)s",
                fields,
                extra={"event": "join_wait", "data": fields},
            )

    def _join(self, thread: Any, what: str) -> None:
        """Join ``thread`` until it exits: under a bound, once, up to it; otherwise in ``_JOIN_SLICE_S`` slices up to
        the ceiling, re-reading the stop in each, with a WARNING every ``_JOIN_WARN_EVERY_S``. After a ceiling hit, a
        later join (the DM thread's) does not wait again."""
        if self.ceiling_hit:
            return
        started = time.monotonic()
        warned = 0
        while True:
            bound = self.current()
            if bound is not None:
                if self._join_once(thread, bound.cap(threading.TIMEOUT_MAX)):
                    continue  # interrupted: join again, within the same bound
                return
            if self._ceiling_s is not None and self._ceiling is None:
                self._ceiling = Deadline.after(self._ceiling_s)
            ceiling = self._ceiling
            if self._join_once(thread, _JOIN_SLICE_S if ceiling is None else ceiling.cap(_JOIN_SLICE_S)):
                continue
            if not thread.is_alive():
                return
            if ceiling is not None and ceiling.expired():
                self._hit_ceiling(thread, what, ceiling)
                return
            elapsed = time.monotonic() - started
            if elapsed >= (warned + 1) * _JOIN_WARN_EVERY_S:
                warned = int(elapsed // _JOIN_WARN_EVERY_S)
                logger.warning(
                    "%s %r still running after %d s; joining to exit (a stop request bounds it)",
                    what,
                    getattr(thread, "name", thread),
                    elapsed,
                )

    def _join_once(self, thread: Any, timeout: float) -> bool:
        """One join; True when a KeyboardInterrupt cut it, which ends THIS run as ``cancel`` (a notebook's
        ``api.imagine`` has no ``cli_signals``) and bounds the rest of its walk."""
        try:
            thread.join(timeout=timeout)
        except KeyboardInterrupt:
            from maxim.runtime.bio_integration import ABNORMAL_EXIT_CAP_S

            if self._stop_event is not None and self._operator_stop is not None:
                _stop_by_operator(self._stop_event, self._operator_stop)
            self.interrupted = True
            if self.bound is None:
                self.bound = Deadline.after(ABNORMAL_EXIT_CAP_S)
            logger.warning(
                "Interrupted while joining the run's threads: this run ends as cancel within %.0f s, after its release "
                "and report save; no process stop is requested",
                self.bound.remaining(),
            )
            return True
        return False

    def _hit_ceiling(self, thread: Any, what: str, ceiling: Deadline) -> None:
        self.ceiling_hit = True
        if self.bound is None:
            self.bound = ceiling  # what is left of the unattended bound bounds every wait after this one (S5)
        logger.warning(
            "%s %r still running at the unattended join ceiling (%.0f s): the run ends as aut_join_ceiling, and the "
            "releases that act on the live AUT are skipped",
            what,
            getattr(thread, "name", thread),
            self._ceiling_s,
        )


def run_wait_for_abort(*, adopted: bool) -> _RunWait:
    """The ONE :class:`_RunWait` a walker with no SimTail builds for its walk (the setup-abort ledger, #1839 PR B;
    #1866 PR 3's deferred walk): no starting bound (each wait step reads ``current()``, which takes the share of a
    pending stop) and no run events (an interrupt in a join slice is recorded on it, never propagated, and the walker
    reads ``interrupted``/``ceiling_hit`` afterwards). ``adopted``: the run adopted a persistent agent (recorded by
    each ``join_wait`` record)."""
    return _RunWait(None, adopted=adopted)


class TeardownArmError(TypeError):
    """A teardown step was armed wrong (a programming error, #1866 PR 1a): :func:`walk_steps` lets it escape instead
    of logging it as a release fault."""


def _checked_run_wait(run_wait: Any, bound: Deadline | None) -> _RunWait:
    """A join step's bound channel (S2): the walker's :class:`_RunWait`, required, whose ``bound`` wins. None (a
    throwaway would swallow an interrupt, apply a ceiling to an adopted agent and hide its hit), anything that is not
    a ``_RunWait``, or a ``bound`` that disagrees with it is a wrong arm: :class:`TeardownArmError`."""
    if not isinstance(run_wait, _RunWait):
        raise TeardownArmError(f"a join step's run_wait must be the walk's _RunWait, not {type(run_wait).__name__}")
    if bound is not None and bound != run_wait.bound:
        raise TeardownArmError("a join step got a bound that is not its run_wait's: run_wait.bound is the one channel")
    return run_wait


def join_aut_thread(aut_thread: Any, run_wait: _RunWait, *, bound: Deadline | None) -> None:
    """Join the AUT thread until it exits (#1866 PR 1a): the stop path's bound, a stop seen mid-join, the unattended
    ceiling or a KeyboardInterrupt cut it short, all through ``run_wait`` (the walk's :class:`_RunWait`, required: a
    walker with no SimTail builds one for its walk). Its status line ("Waiting for AUT to finish...") is the step's,
    printed by :func:`walk_steps`."""
    from maxim.simulation.sim_logger import display_status

    wait = _checked_run_wait(run_wait, bound)
    try:
        # The old fixed join (5 s, 300 s for an adopted agent) returned under a live loop, and the release then
        # restored the lease and decayed imagination beside it (#1866 §2).
        wait.join(aut_thread, "AUT thread", key="aut")
        if aut_thread.is_alive():
            display_status("AUT thread did not stop in time (continuing anyway)")
    except Exception as e:
        logger.warning("Error joining AUT thread during shutdown: %s", e, exc_info=True)


def join_dm_thread(dm_thread: Any, dm_error: Any, run_wait: _RunWait, *, bound: Deadline | None) -> None:
    """Join the DM campaign thread, if it was started, until it exits (a registry writer too, #1866 F4; cut short as
    :func:`join_aut_thread`'s join is, and not waited on again after a ceiling hit), then log its failure if it had
    one."""
    _dm_thread = dm_thread
    _dm_error = dm_error
    wait = _checked_run_wait(run_wait, bound)
    # Wait for DM campaign thread if it was started
    if _dm_thread is not None and _dm_thread.is_alive():
        try:
            wait.join(_dm_thread, "DM campaign thread", key="dm")
        except Exception as e:
            logger.debug("Failed to join the DM campaign thread: %s", e)
    if _dm_error:
        logger.error("DM campaign thread failed: %s", _dm_error[0])


def stop_llm_worker(worker: Any, *, bound: Deadline | None) -> None:
    """Stop one LLM worker (None: the run built none). ``bound`` is not passed on: ``LLMWorker.stop`` takes no timeout
    (its pool's own joins bound it, ~6 s), so a stopped tail may overrun by that, as before."""
    if worker:
        try:
            worker.stop()
        except Exception as e:
            logger.warning("Error stopping LLM worker during shutdown: %s", e, exc_info=True)


def shut_down_orch_instance(orch_instance: Any, *, bound: Deadline | None) -> None:
    """Persist orchestrator memory (Phase 3: cross-session learning)."""
    _orch_instance = orch_instance
    # shutdown() ends the session it owns (or waits for the loop that took it over) + saves hippocampus/cerebellum.
    try:
        if bound is None:
            _orch_instance.shutdown()
        else:
            # Its own session end and its wait for a loop holding the session both end at the tail's deadline.
            _orch_instance.shutdown(deadline=bound, loop_wait=bound)
    except Exception as e:
        logger.debug("Failed to shutdown orchestrator instance: %s", e)


def stop_plan_threads(agent: Any, *, bound: Deadline | None) -> None:
    """Stop a run's ``MaximAgent``'s plan writers, flushing what they hold (#1263). None: the run built no agent.

    Safe while the AUT may still run (a join that expired): the writers unsubscribe first, and nothing reads a run's
    plan threads afterwards, because the sim builds a fresh agent per run. The cost: plan events that AUT publishes
    after this step are not written to ``history.md`` (dropped, debug-logged)."""
    if agent is None:
        return
    try:
        agent.stop_plan_threads(deadline=bound)  # each join capped at the bound when it starts
    except Exception as e:
        logger.warning("Error stopping the plan writers during shutdown: %s", e, exc_info=True)


def restore_adopted_lease(adopted: Any, aut_registry: Any, aut_agent_id: Any, *, bound: Deadline | None) -> None:
    """HANDLE seam (a), branch 4: restore the persistent agent's registry to its pre-campaign state. None: a
    throwaway AUT, nothing leased. Never called while a registry writer of the run is alive: the walker defers it
    to the last writer's exit (#1866 PR 3)."""
    _adopted = adopted
    _aut_agent_id = aut_agent_id
    # HANDLE seam (a), branch 4: restore the persistent agent's registry to
    # its pre-campaign state (drop leased sim/DM tools, re-register the
    # persistent tools the noise-reduction loop removed). Runs AFTER the AUT
    # loop has fully stopped so no dispatch races a half-restored registry.
    # A raise reaches walk_steps, which logs it and records the failed step on the run's RunWriters, keeping the
    # handle's adoption gate shut (#1866 PR 3): a registry left in campaign shape is never re-adopted silently.
    if _adopted is not None:
        _dropped, _restored = _adopted.lease.restore(aut_registry)
        logger.info(
            "Campaign tool lease restored on %r: dropped %d campaign tools, re-registered %d persistent tools",
            _aut_agent_id,
            len(_dropped),
            len(_restored),
        )


def unsubscribe_dn_pain_bridge(adopted: Any, aut_default_network: Any, *, bound: Deadline | None) -> None:
    """Close the sim-scoped DefaultNetwork's PainCircuitBridge on an adopted agent's PERSISTENT pain bus: the
    backstop for a DN whose loop never handed ``bio_session`` its terminal close (it never started, the config
    disabled it, or the loop never reached setup; #1866 PR 3, Q5 (a)). ``close()`` is idempotent, so after the loop's
    own close this is a no-op. Never called while a registry writer of the run is alive (the walker defers it)."""
    if adopted is None or aut_default_network is None:
        return
    # In the throwaway path the bus dies with the sim; here it lives on: without this, every campaign whose DN never
    # reached its terminal close accumulates a dead DN subscriber on the agent's bus (a latent duplicate NAc pain
    # learner). (Review fold: Executor #3 / bio-fidelity F2.)
    _dn_bridge = getattr(aut_default_network, "pain_bridge", None)
    if _dn_bridge is not None:
        _dn_bridge.close()
        logger.info("DefaultNetwork pain bridge closed on the persistent bus")


def cleanup_sandbox(sim_sandbox: Any, *, bound: Deadline | None) -> None:
    """Clean up the run's sandbox, reporting the pain signals it fired."""
    from maxim.simulation.sim_logger import display_status

    # Clean up sandbox
    if sim_sandbox:
        pain_count = len(sim_sandbox.pain_events)
        if pain_count > 0:
            display_status(f"Pain signals fired: {pain_count}")
        try:
            sim_sandbox.cleanup()
        except Exception as e:
            logger.warning("Sandbox cleanup failed: %s", e, exc_info=True)


def end_imagination_session(
    aut_imagination_trigger: Any,
    aut_nac: Any,
    aut_component_registry: Any,
    *,
    bound: Deadline | None,
) -> None:
    """Imagination's session end: tag and decay the causal links of imagined entities, clear the ephemeral registry
    entries. Never called while a registry writer of the run is alive (the walker defers it).

    Where the decay lands (#1867, owner decision 2026-12-07, strict): a throwaway AUT's session snapshot
    (``save_session_aut_state``, which ``--resume-sim`` and ``/new`` read) is taken after this step on every path:
    in the tail when no writer was alive, else at the last writer's exit, after the deferred walk. An adopted
    persistent agent never reaches this step with a trigger: the trigger needs ``entity_ref``, which adoption refuses,
    so no imagined link forms on a persistent agent's NAc through a sim (the HONESTY NOTE below)."""
    from maxim.simulation.sim_logger import display_status

    # Imagination session-end cleanup:
    # 1. Retroactively tag causal links involving imagined entities
    # 2. Decay tagged links by 50%
    # 3. Clear ephemeral registry entries
    # HANDLE seam (a), branch 6: aut_nac derives from the adopted persistent
    # instance, so WHEN this block runs, tag/decay land on the PERSISTENT
    # agent's NAc. HONESTY NOTE (three-lens review, cross-confirmed): on the
    # injected DM path this block is structurally INERT today — the
    # imagination trigger requires entity_ref, which injection forbids, so
    # campaign-DECLARED fiction (the DM's ghost merchant) persists as real
    # learning. Episodes-as-real is the design's stated intent; fiction
    # provenance for campaign-declared entities is a tracked follow-up in
    # docs/plans/archive/console_handle_campaign_injection.md (needs a session-scoped
    # tag set — decay_imagined_links decays ALL imagined links per call,
    # which compounds across a persistent agent's repeated campaigns).
    if aut_imagination_trigger is None:
        return
    try:
        stats = aut_imagination_trigger.stats()
        if stats.get("designs_succeeded", 0) > 0:
            display_status(
                f"Imagination: {stats['designs_succeeded']} entities imagined, "
                f"{stats['phrases_extracted']} phrases extracted"
            )
        # Tag + decay causal links from imagined entities
        if aut_nac is not None:
            imagined_refs = aut_imagination_trigger.imagined_refs
            if imagined_refs:
                tagged = aut_nac.tag_imagined_links(imagined_refs)
                if tagged > 0:
                    logger.info("Tagged %d causal links as imagined", tagged)
            decayed = aut_nac.decay_imagined_links(0.5)
            if decayed > 0:
                logger.info("Decayed %d imagined causal links (factor=0.5)", decayed)
        # Clear ephemeral registry entries (session-scoped)
        if aut_component_registry is not None:
            cleared = aut_component_registry.clear_ephemeral()
            if cleared:
                logger.info("Cleared %d ephemeral entities from registry", len(cleared))
    except Exception as e:
        logger.debug("Imagination cleanup failed: %s", e)


def stop_sim_logging(*, bound: Deadline | None) -> None:
    """Disable sim logging (the run's JSONL file handler). Last: every step before it logs into the run's file."""
    # Disable sim logging
    try:
        from maxim.simulation.sim_logger import disable_sim_logging

        disable_sim_logging()
    except Exception as e:
        logger.debug("disable_sim_logging failed: %s", e)


def tear_down_sub_simulation(spawn_tool: Any, *, bound: Deadline | None) -> None:
    """End the narrator's last sub-simulation, if one is still running: its bridge, LLM worker, thread and agent's plan
    writers (#1263). ``SpawnSubSimulationTool`` tears a sub-run down at the next spawn or on ``finish_simulation``
    only, so a run that ended any other way (a stop, its turn cap, a campaign's end) left the last one alive. None:
    the run built no spawn tool."""
    if spawn_tool is not None:
        spawn_tool.tear_down_sub(bound=bound)


def reset_llm_cancellation(*, bound: Deadline | None) -> None:
    """Clear the process-wide LLM cancellation the stop stage set, so the next LLM call in this process (the roundup,
    the console's talk loop) is not refused with ``BackendDown``. Refused under a process stop
    (``reset_unless_stopped``), which keeps a stop's cancellation set. A release step, not part of the roundup, so it
    runs on every path through the tail: no router, past the cost ceiling, a failing report save (#1839 PR A)."""
    from maxim.models.language.cancellation import reset_shutdown

    reset_shutdown()
    logger.debug("LLM shutdown signal cleared at the sim's end")


def stop_spinner(spinner: Any, *, bound: Deadline | None) -> None:
    """Abort-only: stop the bridge's spinner thread, started at the narrator loop's head. On the normal path the main
    ``try``'s ``finally`` stops it."""
    spinner.stop()


def shut_down_aut_instance(aut_instance: Any, *, bound: Deadline | None) -> None:
    """Abort-only: shut the throwaway AUT instance down (its hub session, its concept extractor), lightweight. Armed
    only for a throwaway AUT, never an adopted agent (its owner shuts it down). On the normal path the AUT loop's own
    session end does this. After ``JOIN_AUT_THREAD``: the instance ends the session it still holds, or hands the
    after-steps to the loop that took it over without waiting for it (a zero ``loop_wait`` when unbounded), or runs
    them itself once that loop has ended (``AgentInstance._end_or_hand_over``)."""
    aut_instance.shutdown(consolidation="lightweight", deadline=bound, loop_wait=bound or Deadline.after(0.0))


def release_start_provenance(start_provenance: Any, *, bound: Deadline | None) -> None:
    """Abort-only: release the serving registration ``capture_start_provenance`` made, so a later sim is not stamped
    ``concurrent_sims``, and the run's evidence record. On the normal path the report stamp consumes the first
    (``save_run_report`` -> ``run_provenance`` -> ``serving_provenance._release_sim``) and ``end_run`` releases the
    second."""
    from maxim.simulation import report

    report.release_start_provenance(start_provenance)


def release_session_sink(session_id: Any, *, bound: Deadline | None) -> None:  # noqa: ARG001 (the step signature)
    """Abort-only: close the session's lane-metrics sink ``_begin_session`` opened (#1265). On the normal path
    ``end_run``'s ``finally`` closes it, after the run's last report save."""
    from maxim.models.language.lane_metrics import close_session_sink

    close_session_sink(session_id)


# Every step's function, by step: the one place a walker finds it. It binds the function objects at import, so a
# test that replaces a step patches this dict (monkeypatch.setitem), not the module-level name.
STEP_FUNCTIONS: dict[str, Callable[..., None]] = {
    JOIN_STDIN_READER: join_stdin_reader,
    TEAR_DOWN_SUB_SIMULATION: tear_down_sub_simulation,
    JOIN_AUT_THREAD: join_aut_thread,
    JOIN_DM_THREAD: join_dm_thread,
    STOP_LLM_WORKER: stop_llm_worker,
    SHUT_DOWN_ORCH_INSTANCE: shut_down_orch_instance,
    STOP_PLAN_THREADS: stop_plan_threads,
    RESTORE_ADOPTED_LEASE: restore_adopted_lease,
    UNSUBSCRIBE_DN_PAIN_BRIDGE: unsubscribe_dn_pain_bridge,
    CLEANUP_SANDBOX: cleanup_sandbox,
    END_IMAGINATION_SESSION: end_imagination_session,
    STOP_SIM_LOGGING: stop_sim_logging,
    RESET_LLM_CANCELLATION: reset_llm_cancellation,
    STOP_SPINNER: stop_spinner,
    SHUT_DOWN_AUT_INSTANCE: shut_down_aut_instance,
    RELEASE_START_PROVENANCE: release_start_provenance,
    RELEASE_SESSION_SINK: release_session_sink,
}

# A step's status line, printed once before its resources (the order and text the run printed before the table).
_STEP_STATUS: dict[str, str] = {
    JOIN_AUT_THREAD: "Waiting for AUT to finish...",
    STOP_LLM_WORKER: "Stopping LLM workers...",
}

# Each step's resources in a run's SimTail, as argument tuples, in the order they were started (the AUT's first).
_TAIL_RESOURCES: dict[str, Callable[[SimTail], list[tuple[Any, ...]]]] = {
    JOIN_STDIN_READER: lambda t: [(t.stdin_thread,)],
    TEAR_DOWN_SUB_SIMULATION: lambda t: [(t.spawn_tool,)],
    JOIN_AUT_THREAD: lambda t: [(t.aut_thread, t.run_wait)],
    JOIN_DM_THREAD: lambda t: [(t.dm_thread, t.dm_error, t.run_wait)],
    STOP_LLM_WORKER: lambda t: [(t.aut_llm_worker,), (t.orch_llm_worker,)],
    SHUT_DOWN_ORCH_INSTANCE: lambda t: [(t.orch_instance,)],
    STOP_PLAN_THREADS: lambda t: [(t.aut_agent,), (t.orch_agent,)],
    RESTORE_ADOPTED_LEASE: lambda t: [(t.adopted, t.aut_registry, t.aut_agent_id)],
    UNSUBSCRIBE_DN_PAIN_BRIDGE: lambda t: [(t.adopted, t.aut_default_network)],
    CLEANUP_SANDBOX: lambda t: [(t.sim_sandbox,)],
    END_IMAGINATION_SESSION: lambda t: [(t.aut_imagination_trigger, t.aut_nac, t.aut_component_registry)],
    STOP_SIM_LOGGING: lambda t: [()],
    RESET_LLM_CANCELLATION: lambda t: [()],
}


class _WriterThread(threading.Thread):
    """A registry writer of one run (#1866 PR 3): built only by :meth:`RunWriters.writer_thread`. Its ``start()``
    records it on its RunWriters BEFORE the thread starts, and its ``run()`` records the exit in its outermost
    ``finally``, so the order rule is in the type: there is no way to start one unrecorded (architecture S2)."""

    def __init__(self, writers: RunWriters, name: str, target: Callable[..., Any], args: tuple[Any, ...]) -> None:
        super().__init__(name=name, daemon=True)
        self._writers = writers
        self._writer_target = target
        self._writer_args = args

    def start(self) -> None:
        self._writers._record(self)
        try:
            super().start()
        except BaseException:
            self._writers._writer_exited(self)  # it will never run its finally
            raise

    def run(self) -> None:
        try:
            self._writer_target(*self._writer_args)
        finally:
            self._writers._writer_exited(self)


class RunWriters:
    """A run's registry writers (its AUT thread, its DM thread; #1866 F4) and the AUT-live steps owed to their exit
    (#1866 PR 3; docs/plans/lease_restore_live_aut_approach.md §5). In-process only, never persisted or sent.

    Every run gets one, from its setup-abort ledger (``sim_abort.SetupAbort.writers``). A writer is a thread built by
    :meth:`writer_thread`, whose ``start()`` records it BEFORE it starts, so ``any_alive()`` can neither miss a thread
    about to start nor count one that never will; its outermost ``finally`` records the exit. When the last recorded
    writer exits it runs whatever :meth:`defer` stored, after releasing the lock: X, the deferred walk, then the
    callbacks :meth:`after_walk` stored (the session snapshot a live AUT made the tail skip). A ``defer`` with no
    writer alive (none started, or all exited) runs at once on the caller's thread, and one arriving while a walk
    drains joins that walk, so the AUT-live steps run exactly once, in table order, and never while a writer of the run
    is alive. A step already run or deferred is claimed (:meth:`claim`) and skipped by any later walk.

    A writer that never exits (wedged, row 9) keeps its walk pending: the handle's adoption gate stays shut and
    ``MaximHandle.stop()`` returns False. A failed lease restore is recorded (:meth:`failed`) and keeps the gate shut
    too: the registry may still be in campaign shape. Another step's failure is logged at ERROR and shuts nothing.
    An interrupt (any ``BaseException``) inside a drain ends that drain cleanly: the lease step it cut or never reached
    is recorded as failed, and the walk is no longer owed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._exited: set[threading.Thread] = set()
        self._pending: list[tuple[str, tuple[Any, ...]]] = []
        self._after: list[tuple[str | None, Callable[[], None]]] = []
        self._draining = False
        self._claimed: set[str] = set()
        self._failed: str | None = None
        self._settled = threading.Condition(self._lock)

    def writer_thread(self, name: str, target: Callable[..., Any], *args: Any) -> threading.Thread:
        """Build (never start) a daemon writer thread of this run; its ``start()`` records it here first."""
        return _WriterThread(self, name, target, args)

    def start_writer(self, thread: threading.Thread) -> threading.Thread:
        """Start ``thread``, a writer built by :meth:`writer_thread` on this object (a foreign thread is refused)."""
        if not isinstance(thread, _WriterThread) or thread._writers is not self:
            raise TeardownArmError(f"{thread.name!r} was not built by this run's RunWriters.writer_thread()")
        thread.start()
        return thread

    def _record(self, thread: threading.Thread) -> None:
        with self._lock:
            self._threads.append(thread)

    def _writer_exited(self, thread: threading.Thread) -> None:
        with self._lock:
            self._exited.add(thread)
            run = not self._alive_locked() and bool(self._pending or self._after) and not self._draining
            if run:
                self._draining = True
        if run:
            self._drain("aut-exit")

    def _alive_locked(self) -> list[str]:
        return [t.name for t in self._threads if t not in self._exited]

    def any_alive(self) -> bool:
        """Whether a recorded writer has not exited yet (one recorded and about to start counts as alive)."""
        with self._lock:
            return bool(self._alive_locked())

    def pending(self) -> bool:
        """Whether an AUT-live walk is stored or running: the adoption gate's read."""
        with self._lock:
            return bool(self._pending) or self._draining

    def wait_settled(self, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` for the owed walk to finish; True when none is owed (``MaximHandle.stop``)."""
        with self._settled:
            return self._settled.wait_for(lambda: not (self._pending or self._draining), timeout=max(0.0, timeout_s))

    def failed(self) -> str | None:
        """The AUT-live step whose failure keeps the gate shut (the lease restore), or None."""
        with self._lock:
            return self._failed

    def claimed(self, step: str) -> bool:
        """Whether ``step`` already ran or was deferred in this run."""
        with self._lock:
            return step in self._claimed

    def claim(self, step: str) -> bool:
        """Mark ``step`` as run or deferred; False when a walk already did, so the caller skips it."""
        with self._lock:
            if step in self._claimed:
                return False
            self._claimed.add(step)
            return True

    def record_failure(self, step: str) -> None:
        with self._lock:
            if self._failed is None:
                self._failed = step

    def defer(self, items: list[tuple[str, tuple[Any, ...]]]) -> bool:
        """Run ``items`` (step, resource) once no writer of the run is alive; True when they were stored for X."""
        if not items:
            return False
        with self._lock:
            self._pending.extend(items)
            alive = self._alive_locked()
            deferred = bool(alive) or self._draining
            if not deferred:
                self._draining = True
        if deferred:
            logger.warning(
                "aut_live_steps_deferred: %s wait for the run's writer thread(s) %s to exit",
                ", ".join(step for step, _ in items),
                ", ".join(alive) or "(a walk already draining)",
            )
        else:
            self._drain("late-defer")
        return deferred

    def after_walk(self, callback: Callable[[], None], *, key: str | None = None) -> bool:
        """Run ``callback`` once no writer of the run is alive and no walk is owed: now, on the caller's thread, or
        at the last writer's exit, after X's walk. True when it was stored for later; a ``key`` already stored is not
        stored twice (the same session snapshot asked for by the late save and by ``/new``)."""
        with self._lock:
            later = bool(self._alive_locked()) or bool(self._pending) or self._draining
            if later and not (key is not None and any(k == key for k, _ in self._after)):
                self._after.append((key, callback))
        if not later:
            _run_after_walk(callback)
        return later

    def _drain(self, by: str) -> None:
        current: str | None = None
        items: list[tuple[str, tuple[Any, ...]]] = []
        try:
            while True:
                with self._lock:
                    if not self._pending:
                        after, self._after = self._after, []
                        self._draining = False
                        self._settled.notify_all()
                        break
                    items, self._pending = self._pending, []
                while items:
                    current, resource = items[0]
                    _run_aut_live_step(self, current, resource, bound=None, by=by)
                    items.pop(0)
                current = None
        except BaseException:
            self._abort_drain(current, items)
            raise
        for _key, callback in after:
            _run_after_walk(callback)

    def _abort_drain(self, current: str | None, unrun: list[tuple[str, tuple[Any, ...]]]) -> None:
        """An interrupt cut the drain: what it cut or never reached is dropped, a dropped lease restore is recorded as
        failed (the gate stays shut and names it), and the walk is no longer owed (``stop()`` stops waiting)."""
        with self._lock:
            dropped = [step for step, _ in unrun] + [step for step, _ in self._pending]
            if (current == RESTORE_ADOPTED_LEASE or RESTORE_ADOPTED_LEASE in dropped) and self._failed is None:
                self._failed = RESTORE_ADOPTED_LEASE
            callbacks = [key or "a callback" for key, _ in self._after]
            self._pending = []
            self._after = []
            self._draining = False
            self._settled.notify_all()
        logger.error(
            "aut_live_walk_interrupted: an interrupt cut the deferred walk; not run: %s; dropped after it: %s",
            ", ".join(dropped) or "nothing",
            ", ".join(callbacks) or "nothing",
        )


def _run_after_walk(callback: Callable[[], None]) -> None:
    try:
        callback()
    except Exception:
        log_swallowed_exception(site="sim_teardown.py:RunWriters.after_walk")


def _run_aut_live_step(writers: RunWriters, step: str, resource: tuple[Any, ...], *, bound: Any, by: str) -> None:
    """Run one AUT-live step. A fault is logged (Stage-1); a failed lease restore is recorded on ``writers``, which
    keeps the gate shut (the registry may be in campaign shape); another step's failure is an ERROR and shuts nothing.
    An interrupt in the lease restore is recorded too, then re-raised."""
    try:
        STEP_FUNCTIONS[step](*resource, bound=bound)
    except TeardownArmError:
        raise
    except Exception:
        log_swallowed_exception(site=f"sim_teardown.py:walk_steps:{step}")
        if step == RESTORE_ADOPTED_LEASE:
            writers.record_failure(step)
        else:
            logger.error("AUT-live step %s failed (by=%s); it does not keep the agent's gate shut", step, by)
    except BaseException:
        if step == RESTORE_ADOPTED_LEASE:
            writers.record_failure(step)
        raise
    else:
        logger.debug("AUT-live step %s ran (by=%s)", step, by)


# The latest run's RunWriters per adopted agent, keyed by its ToolRegistry (#1866 PR 3, X2): ``AgentInstance`` is an
# ``eq=True`` dataclass, so it is unhashable and cannot key a weak map; its registry hashes by identity and is what the
# lease snapshots. Read only through the accessors below (the console and the handle never touch a RunWriters).
_RUN_WRITERS: weakref.WeakKeyDictionary[Any, RunWriters] = weakref.WeakKeyDictionary()
_RUN_WRITERS_LOCK = threading.Lock()


def register_run_writers(registry: Any, writers: RunWriters) -> None:
    """Record ``writers`` as the latest run of the agent whose registry is ``registry`` (at adoption)."""
    with _RUN_WRITERS_LOCK:
        _RUN_WRITERS[registry] = writers


def run_writers_for(registry: Any) -> RunWriters | None:
    """The latest run's :class:`RunWriters` for ``registry``, or None (no run adopted it). Its identity is the run
    token the handle compares across a call (:func:`aut_live_outcome`)."""
    with _RUN_WRITERS_LOCK:
        return _RUN_WRITERS.get(registry)


def aut_live_pending(registry: Any) -> bool:
    """Whether the latest run on ``registry`` still owes its AUT-live walk (stored or running)."""
    writers = run_writers_for(registry)
    return writers is not None and writers.pending()


def aut_live_failed(registry: Any) -> str | None:
    """The AUT-live step whose failure keeps the gate shut for the latest run on ``registry`` (the lease restore), or
    None."""
    writers = run_writers_for(registry)
    return None if writers is None else writers.failed()


def aut_live_settle(registry: Any, timeout_s: float) -> bool:
    """Wait up to ``timeout_s`` for the latest run's owed walk; True when none is owed and no step failed."""
    writers = run_writers_for(registry)
    if writers is None:
        return True
    return writers.wait_settled(timeout_s) and writers.failed() is None


def aut_live_outcome(registry: Any, before: Any) -> str:
    """What the run that adopted ``registry`` since ``before`` (:func:`run_writers_for` before the call) owes:
    ``"none"`` (this run never adopted it, so nothing was leased), ``"missed"`` (it returned without running or
    deferring its lease restore), ``"failed"`` (the restore failed: the gate is shut), ``"owed"`` (the restore waits
    for its AUT's exit) or ``"done"``."""
    writers = run_writers_for(registry)
    if writers is None or writers is before:
        return "none"
    if not writers.claimed(RESTORE_ADOPTED_LEASE):
        return "missed"
    if writers.failed() is not None:
        return "failed"
    return "owed" if writers.pending() else "done"


def aut_live_record_missed(registry: Any) -> None:
    """Fail closed on a lease restore the latest run on ``registry`` never ran nor deferred (an interrupt or a fault
    between ``handoff(tail)`` and the release, the window the ledger does not cover): record it as failed, so the gate stays
    shut and names it, rather than let the next adoption snapshot a campaign-shaped registry as its baseline."""
    writers = run_writers_for(registry)
    if writers is not None and writers.claim(RESTORE_ADOPTED_LEASE):
        writers.record_failure(RESTORE_ADOPTED_LEASE)


def refuse_while_adventure_ending(agent_id: str, registry: Any) -> None:
    """The gate (#1866 PR 3, Q3 (a)): raise ``AdventureStillEnding`` while the latest run on ``registry`` still owes
    its AUT-live walk, or its lease restore failed. Read by the adoption and by the handle (``talk()``, ``rest()``
    and the console's adventure pre-check)."""
    from maxim.exceptions import AdventureStillEnding

    failed = aut_live_failed(registry)
    if failed is not None or aut_live_pending(registry):
        raise AdventureStillEnding(agent_id, failed_step=failed)


def walk_steps(
    steps: tuple[str, ...],
    resources: Callable[[str], list[tuple[Any, ...]]],
    *,
    bound: Deadline | None,
    writers: RunWriters | None,
) -> tuple[str, ...]:
    """Perform ``steps`` in order over ``resources(step)`` (argument tuples, released in order). A step's fault is
    logged and the walk goes on, so one failing release never skips the ones after it (#1839's root cause: a release
    skipped on a raising path). ``bound`` caps every wait.
    The fault log is Stage-1 (``log_swallowed_exception(site=)``): WARNING the first time a step fails in this process,
    DEBUG after, so in a menu loop a release that fails again in a later run is at DEBUG.

    The AUT-live steps are routed by ``writers`` (#1866 PR 3), read once before the first of them: while a writer of
    the run is alive (or a walk is still owed), each is neither run nor skipped but collected, in order, and handed to
    ``writers.defer`` when the walk ends, however it ends (an interrupt mid-walk still hands over what it collected);
    otherwise each runs in its table slot. A step a walk already ran or deferred is skipped. Walking an AUT-live step
    with no ``writers`` is a wrong arm (:class:`TeardownArmError`): the routing cannot be skipped by omission. Returns
    the steps deferred."""
    from maxim.simulation.sim_logger import display_status

    live: bool | None = None
    owed: list[tuple[str, tuple[Any, ...]]] = []
    deferred = False
    try:
        for step in steps:
            status = _STEP_STATUS.get(step)
            if status is not None:
                display_status(status)
            aut_live = step in AUT_LIVE_STEPS
            if aut_live:
                if writers is None:
                    raise TeardownArmError(f"{step} walked with no RunWriters: its routing would be skipped")
                if not writers.claim(step):
                    continue
                if live is None:
                    live = writers.any_alive() or writers.pending()
            for resource in resources(step):
                if aut_live and live:
                    owed.append((step, resource))
                elif aut_live and writers is not None:
                    _run_aut_live_step(writers, step, resource, bound=bound, by="tail")
                else:
                    try:
                        STEP_FUNCTIONS[step](*resource, bound=bound)
                    except TeardownArmError:
                        raise  # a programming error, not a release fault: never logged and walked past
                    except Exception:
                        log_swallowed_exception(site=f"sim_teardown.py:walk_steps:{step}")
    finally:
        if owed and writers is not None:
            deferred = writers.defer(owed)
    return tuple(dict.fromkeys(step for step, _ in owed)) if deferred else ()


def _wait_for_run(tail: SimTail, *, bound: Deadline | None) -> _RunWait:
    """Wait for the stdin reader, the AUT and DM threads, stop the LLM workers, shut the orchestrator instance down and
    stop both agents' plan writers: the wait steps of :data:`TEARDOWN_STEPS`, in order. ``bound`` (a stopped sim's
    tail deadline) caps every wait; None: the threads are joined to exit, and the stop is re-read before each step
    (#1866 PR 1a, X1), so one seen fixes the bound for every step after it. Returns the run's :class:`_RunWait`, whose
    ``bound`` is the one the waits ended under, and which hands a stop it saw to ``tail.stop``."""
    tail.run_wait = wait = _RunWait(
        bound, adopted=tail.adopted is not None, stop_event=tail.stop_event, operator_stop=tail.operator_stop
    )
    for step in _WAIT_STEPS:
        walk_steps((step,), lambda s: _TAIL_RESOURCES[s](tail), bound=wait.current(), writers=tail.writers)
    if tail.stop is None:
        tail.stop = wait.stop
    return wait


def _writers_alive(tail: SimTail) -> bool:
    """Whether a registry writer of the run (its AUT thread, its DM thread, #1866 F4) is still running: the ONE
    liveness read of the tail (the AUT-state snapshot, the result's snapshot and analysis), from the run's
    :class:`RunWriters` (#1866 PR 3), else from the threads. A walk still owed counts as alive: X runs it on the AUT
    thread after that thread recorded its exit, and reading the stores then would race its tag/decay (executor S3)."""
    if tail.writers is not None:
        return tail.writers.any_alive() or tail.writers.pending()
    return any(t is not None and t.is_alive() for t in (tail.aut_thread, tail.dm_thread))


def release_run_resources(tail: SimTail) -> None:
    """Restore an adopted agent's tools and pain bus, clean the sandbox up, end imagination's session and stop sim
    logging: the release steps of :data:`TEARDOWN_STEPS`, in order.

    The AUT loop may still run (#1438 PR 1c, owner decision 2026-10-30; #1866 PR 1a): a stopped tail whose bounded
    join expired, a stop seen mid-join, the unattended ceiling. Then the steps that act on its live state -- the
    lease restore, the DN pain-bridge backstop and imagination's tag/decay/clear -- are deferred to the last writer's
    exit (#1866 PR 3, ``RunWriters``), in their order; the sandbox cleanup and sim logging still run now."""
    walk_steps(_RELEASE_STEPS, lambda step: _TAIL_RESOURCES[step](tail), bound=None, writers=tail.writers)


def save_run_report(
    tail: SimTail,
    *,
    provenance: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    partial: bool = False,
) -> tuple[Any, str, float, str]:
    """Build the run's report and save it, its action log, the AUT's state and the experiment log; returns
    ``(report, report_dir, duration, finish_reason)``.

    A stopped tail passes ``provenance`` (computed once, for both its saves; None: computed here) together with the
    ``finish_reason`` it computed that provenance from, so the report states the reason its provenance was judged on
    (B0b delta review, all three lenses: a stop landing between the two resolutions gave the provenance ``cancel`` and
    the report ``yielded``); one without the other is a TypeError. ``partial`` marks its early save, which writes
    report.json and the action log only."""
    if (provenance is None) != (finish_reason is None):
        raise TypeError("save_run_report: pass provenance and the finish_reason it was computed from together")
    from maxim.simulation.sim_logger import display_status

    bridge = tail.bridge
    _adopted = tail.adopted
    aut_nac = tail.aut_nac
    start_time = tail.start_time
    goal = tail.goal
    mode = tail.mode
    aut_hippocampus = tail.aut_hippocampus
    aut_memory_hub = tail.aut_memory_hub
    llm_router = tail.llm_router
    session_id = tail.session_id
    aut_router = tail.aut_router
    fixture_result = tail.fixture_result
    persistent_agent = tail.persistent_agent
    experiment_log = tail.experiment_log
    sim_tmpdir = tail.sim_tmpdir
    # ── Build comprehensive report ──────────────────────────────────────
    from maxim.simulation.report import (
        build_report,
        save_report,
        save_action_log,
    )

    duration = time.time() - start_time
    llm_finish = bridge.finish_context if bridge.finish_context else None
    if finish_reason is None:
        finish_reason = _tail_finish_reason(tail)

    if llm_finish:
        logger.info(
            "LLM-initiated finish: status=%s reason=%s",
            llm_finish.get("status"),
            llm_finish.get("reason"),
        )

    display_status("Building simulation report...")
    report = build_report(
        goal=goal,
        mode=mode,
        bridge=bridge,
        duration_s=duration,
        finish_reason=finish_reason,
        aut_hippocampus=aut_hippocampus,
        aut_nac=aut_nac,
        aut_memory_hub=aut_memory_hub,
        llm_router=llm_router,
        aut_router=aut_router,  # its own calls' cost enters the totals in a two-model run (#1228)
        language_model=(
            # Prefer AUT router's model name when dual-LLM mode is active,
            # otherwise fall back to the shared router.
            getattr(aut_router, "last_used_model", "")
            or getattr(aut_router, "model_name", "")
            or getattr(aut_router, "active_model", "")
            or getattr(llm_router, "last_used_model", "")
            or getattr(llm_router, "model_name", "")
            or getattr(llm_router, "active_model", "")
        )
        if llm_router
        else "",
        # Routing-path diagnostics: provider key + backend class + endpoint URL.
        # Without these, the report cannot distinguish e.g. claude-sonnet-4-6
        # via Anthropic direct from claude-sonnet-4-6 via a leader proxy.
        # Falls through aut_router → llm_router (single-router sims read llm_router).
        language_provider=(
            getattr(aut_router, "last_used_provider", "") or getattr(llm_router, "last_used_provider", "")
        )
        if llm_router
        else "",
        language_backend_class=(
            getattr(aut_router, "last_used_backend_class", "") or getattr(llm_router, "last_used_backend_class", "")
        )
        if llm_router
        else "",
        language_endpoint=(
            getattr(aut_router, "last_used_endpoint", "") or getattr(llm_router, "last_used_endpoint", "")
        )
        if llm_router
        else "",
        # AUT-specific routing when dual-LLM mode is active. Empty when
        # single-router (orchestrator + AUT share one router).
        aut_model=(
            getattr(aut_router, "last_used_model", "")
            or getattr(aut_router, "model_name", "")
            or getattr(aut_router, "active_model", "")
        )
        if aut_router and aut_router is not llm_router
        else "",
        aut_provider=getattr(aut_router, "last_used_provider", "")
        if aut_router and aut_router is not llm_router
        else "",
        aut_backend_class=getattr(aut_router, "last_used_backend_class", "")
        if aut_router and aut_router is not llm_router
        else "",
        aut_endpoint=getattr(aut_router, "last_used_endpoint", "")
        if aut_router and aut_router is not llm_router
        else "",
        llm_finish_context=llm_finish,
        # Plan 4 follow-up (2026-04-14): forward the session_id we
        # generated at sim entry so the report's session_id matches the
        # same value every LLMWorker threaded into its request_context
        # dict. Without this, the report would regenerate its own
        # timestamp and diverge from the JSONL log's session_id field.
        session_id=session_id,
        started_at=start_time,
        provenance=provenance if provenance is not None else _sim_provenance(tail, finish_reason),
    )

    # Attach fixture/substrate metrics if present
    if fixture_result:
        report.substrate_metrics = fixture_result.get("substrate_metrics", {})
        report.substrate_metrics["fixture"] = {k: v for k, v in fixture_result.items() if k != "substrate_metrics"}

    # Persist everything to session directory
    from maxim.utils.paths import sim_reports as _sim_reports_dir

    report_dir = str(_sim_reports_dir())
    display_status(f"Saving report to {report_dir}/{report.session_id}/...")
    refresh_report_stamp(tail, report)
    save_report(report, base_dir=report_dir)

    action_count = len(bridge.get_all_actions())
    display_status(f"Saving action log ({action_count} records)...")
    save_action_log(bridge, base_dir=report_dir, session_id=report.session_id)
    if partial:
        return report, report_dir, duration, finish_reason

    if persistent_agent is not None:
        # HANDLE seam (a), branch 3: the persistent agent's state lives in
        # its OWN home (saved by the loop's full session-end + the handle's
        # shutdown). Do NOT also snapshot it into the session dir — that
        # duplicates the whole memory per campaign and creates a stale
        # second source a later --resume-session load would clobber from.
        display_status("Persistent agent — state saved to its own home (no session AUT snapshot)")
    else:
        save_session_aut_state(tail, report.session_id, report_dir, announce=True)

    # Copy experiment log to report directory (if any experiments were recorded)
    if experiment_log is not None and len(experiment_log) > 0:
        import shutil

        exp_src = sim_tmpdir / "experiments.jsonl"
        exp_dst = Path(report_dir) / report.session_id / "experiments.jsonl"
        if exp_src.exists():
            exp_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(exp_src), str(exp_dst))
            display_status(f"Saving experiment log ({len(experiment_log)} experiments)...")
    return report, report_dir, duration, finish_reason


def save_session_aut_state(tail: SimTail, session_id: str, report_dir: str, *, announce: bool = False) -> bool:
    """Snapshot the AUT's stores into the session directory, for ``--resume-sim`` and ``/new`` to read back; returns
    whether it was taken (even if a store failed: the owed marker then names it). Never while a writer of the run still
    runs (#1866 PR 1a: the stopped tail's late save, a stop or an interrupt seen mid-join, the unattended ceiling),
    which reads its stores mid-write: then it is taken at the last writer's exit, after the deferred AUT-live walk
    (#1866 PR 3, #1867), and this call returns False. ``announce``: the report save's status line with the stores'
    sizes."""
    from maxim.simulation.report import save_aut_state
    from maxim.simulation.sim_logger import display_status

    if _writers_alive(tail):
        if tail.writers is None:
            logger.warning("AUT state snapshot skipped: the AUT (or DM) thread is still running")
            return False
        # #1867 (owner decision 2026-12-07, strict): the snapshot is taken at the AUT's exit, after the deferred walk,
        # so --resume-sim and /new read stores that carry imagination's decay, never a pre-decay copy. A durable
        # marker says it is owed until the late save completes: a process that exits first leaves it, and the
        # resume reports the state as owed instead of reading a missing or partial set as "never written".
        taken: list[bool] = []
        owed = Path(report_dir) / session_id / AUT_STATE_OWED_FILE

        def _late() -> None:  # the late save rewrites the marker to what is still owed (save_session_aut_state)
            taken.append(save_session_aut_state(tail, session_id, report_dir))

        _write_aut_state_owed(owed, AUT_STATE_STORES)
        if tail.writers.after_walk(_late, key=f"session snapshot {session_id}"):
            logger.warning(
                "AUT state snapshot deferred: the AUT (or DM) thread is still running; taken at its exit if this "
                "process outlives it (until then %s marks it owed)",
                owed,
            )
            return False
        return bool(taken and taken[-1])  # the writers exited meanwhile: after_walk just ran it, on this thread
    if announce and (tail.aut_hippocampus is not None or tail.aut_nac is not None):
        aut_mem = len(tail.aut_hippocampus) if tail.aut_hippocampus else 0
        aut_links = sum(len(v) for v in tail.aut_nac._links.values()) if tail.aut_nac else 0
        display_status(f"Saving AUT state ({aut_mem} memories, {aut_links} causal links)...")
    hub = tail.aut_memory_hub
    with _session_save_lock(report_dir, session_id):  # a late save and /new's never interleave their marker updates
        return _save_and_mark(tail, session_id, report_dir, hub, save_aut_state)


def _save_and_mark(tail: SimTail, session_id: str, report_dir: str, hub: Any, save_aut_state: Any) -> bool:
    not_written = save_aut_state(
        hippocampus=tail.aut_hippocampus,
        nac=tail.aut_nac,
        base_dir=report_dir,
        session_id=session_id,
        ec=hub.ec if hub is not None else None,
        atl=hub.atl if hub is not None else None,
        scn=hub.scn if hub is not None else None,
    )
    # One rule for the owed marker (#1867, delta round 4): it names exactly the stores still owed. A complete save
    # removes it; a partial one rewrites it with the stores that did not land, so a resume or /new loads the rest and
    # stamps those owed. The save is taken either way.
    marker = Path(report_dir) / session_id / AUT_STATE_OWED_FILE
    if not_written:
        _write_aut_state_owed(marker, not_written)
    else:
        marker.unlink(missing_ok=True)
    return True


_SESSION_SAVE_LOCKS: dict[str, threading.Lock] = {}
_SESSION_SAVE_LOCKS_GUARD = threading.Lock()


def _session_save_lock(report_dir: str, session_id: str) -> threading.Lock:
    """One lock per session directory: a save and its owed-marker update run as one, so a late save at the AUT's exit
    and ``/new``'s save never leave a marker naming a store that landed (delta round 5)."""
    key = str(Path(report_dir) / session_id)
    with _SESSION_SAVE_LOCKS_GUARD:
        return _SESSION_SAVE_LOCKS.setdefault(key, threading.Lock())


# The marker a session snapshot leaves in its session directory while stores are owed (#1867): written naming every
# store when the snapshot is deferred to the AUT's exit, rewritten naming the stores a partial save did not write,
# removed by a complete save. ``sim_aut_build._restore_aut_from_session`` stamps the named stores ``owed`` (never read
# as "never written") and loads the rest.
AUT_STATE_OWED_FILE = "aut_state_owed.json"
AUT_STATE_STORES: tuple[str, ...] = ("hippocampus", "nac", "ec", "atl", "scn")


def _write_aut_state_owed(path: Path, stores: tuple[str, ...]) -> None:
    from maxim.utils.atomic_io import atomic_write_json
    from maxim.utils.format_version import with_format_version

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(str(path), with_format_version({"owed": list(stores), "since": time.time(), "issue": 1867}))
    except OSError as e:
        logger.warning("Could not write the owed-snapshot marker %s: %s", path, e)


def read_aut_state_owed(session_dir: Path) -> frozenset[str]:
    """The stores a session's AUT snapshot still owes, named by its ``aut_state_owed.json`` marker (#1867). A marker
    that cannot be read owes every store (fail closed). Empty: none owed (no marker)."""
    import json

    from maxim.utils.format_version import check_format_version

    path = Path(session_dir) / AUT_STATE_OWED_FILE
    if not path.exists():
        return frozenset()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        check_format_version(data, "aut_state_owed", log=logger)
        owed = data["owed"]
        if not isinstance(owed, list) or not set(owed) <= set(AUT_STATE_STORES):
            raise TypeError(f"'owed' must list store names from {AUT_STATE_STORES}, not {owed!r}")
        return frozenset(owed)
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning("The owed-state marker %s is unreadable (%s): every store is treated as owed", path, e)
        return frozenset(AUT_STATE_STORES)


def refresh_report_stamp(tail: SimTail, report: Any) -> None:
    """Re-stamp ``report.provenance["run_evidence"]`` from the run's record as it stands now, before a save (#1944 PR B,
    design item 6): a stopped run's provenance is computed once for both its saves, and the roundup re-saves a report
    built before it, so the stamp is read here, at the save, never only when the provenance was built."""
    from maxim.simulation import run_evidence
    from maxim.simulation.report import RUN_EVIDENCE_TOKEN_KEY

    report.provenance["run_evidence"] = run_evidence.stamp_for(
        (tail.start_provenance or {}).get(RUN_EVIDENCE_TOKEN_KEY)
    )
    # B4 prereq 4 (docs/plans/b4_prereq4_stamps_approach.md): the realized stamps, top level, never under run_evidence.
    report.provenance["semantic_components"] = semantic_components_stamp(tail)
    report.provenance["aut_turn"] = aut_turn_stamp(tail)


def semantic_components_stamp(tail: SimTail) -> dict[str, Any]:
    """Each semantic component THIS run's AUT built, read from live fields of the run's own objects (§1).

    Bound by object identity: the AUT hub's EC and the AUT trigger's ``ComponentIndex`` held on the tail, never a
    throwaway reset EC, the narrator's hub or a sub-AUT's. Nothing here is persisted or carried from a prior run. A
    component that was not built is absent, and the B4 fence then refuses the row if its pins name it. ``session_id`` is
    the tail's own, so the fence's session check only confirms the stamp sits in its own report (round 2, N4).
    """
    out: dict[str, Any] = {}
    hub = tail.aut_memory_hub
    ec = getattr(hub, "ec", None) if hub is not None else None
    if ec is not None and hasattr(ec, "similarity_stamp"):
        out["ec_similarity"] = ec.similarity_stamp()
    encoder = getattr(hub, "linguistic_encoder", None) if hub is not None else None
    if encoder is not None:
        # Built only under MAXIM_SUBSTRATE_PATH; stamped so the B4 fence can refuse it as unpinned.
        out["linguistic_encoder"] = {
            "model_name": getattr(getattr(encoder, "config", None), "model_name", None),
            "using_fallback": getattr(encoder, "using_fallback", None),
            "fallback_calls": None,
        }
    trigger = tail.aut_imagination_trigger
    index = getattr(trigger, "component_index", None) if trigger is not None else None
    if index is not None and hasattr(index, "semantic_stamp"):
        out["component_index"] = index.semantic_stamp()
    for stamp in out.values():
        stamp["session_id"] = tail.session_id
        stamp["adopted"] = tail.adopted is not None  # an adopted agent's hub predates the run; the fence refuses it
    return out


def aut_turn_stamp(tail: SimTail) -> dict[str, Any] | None:
    """The AUT turns' end causes and timeouts, as the run's one bridge recorded them (§2); ``None`` without one."""
    bridge = tail.bridge
    stamp = getattr(bridge, "turn_stamp", None) if bridge is not None else None
    return stamp() if callable(stamp) else None


def seal_run(tail: SimTail, report: Any, report_dir: str, finish_reason: str) -> None:
    """Seal the run's evidence and save the sealed report (#1944 PR B2, the B2 build audit item 7): after the roundup
    (run or skipped), the run's last model call, on the normal end path only. Closes the run's routers (nothing can be
    sent after the sealed report is written), stamps the record, and re-saves ``report.json``.

    A stop seen at any point before this step (the stopped paths never reach it; a stop that lands after the report
    save is re-read here) skips the seal, so the stamp keeps ``sealed`` ``None``; a stop that lands once the seal has
    started does not unseal it (the run's work had already finished); a typed abort reaches it and stamps
    ``sealed`` ``False``. A seal that raises is logged and leaves ``sealed`` ``None``: the run's report is already
    saved and its result still returns. The re-save is not guarded: like the first save, a failure raises, since the
    report object would otherwise carry a sealed stamp the file on disk does not."""
    from maxim.simulation import run_evidence
    from maxim.simulation.report import save_report
    from maxim.simulation.serving_provenance import ROUTER_IDLE_TIMEOUT_S

    if (stop := _reread_stop(tail)) is not None:
        logger.warning("run evidence: not sealed, a process stop is requested (%s)", stop.reason)
        return
    record = run_evidence.for_start(tail.start_provenance)
    if record is None:
        logger.warning("run evidence: no record to seal; the report keeps the empty stamp")
        return
    try:
        record.seal(
            finish_reason=finish_reason,
            writers_alive=_writers_alive(tail),
            state_owed=os.path.lexists(Path(report_dir) / report.session_id / AUT_STATE_OWED_FILE),
            timeout_s=ROUTER_IDLE_TIMEOUT_S,
        )
    except Exception:
        log_swallowed_exception(site="sim_teardown.py:seal_run")
        return

    def _end_digest_then_stamp() -> None:
        # After the bio telemetry, the session directory's last write other than report.json, and before that write
        # (#1944 PR B5, §Round-3 folds item 4): the end digest binds every store a resume of this session reads. A
        # digest that raises leaves it None (fails closed) and the save goes on: the report is still written.
        try:
            record.capture_end()
        except Exception:
            log_swallowed_exception(site="sim_teardown.py:seal_run.end_digest")
        refresh_report_stamp(tail, report)

    save_report(report, base_dir=report_dir, before_write=_end_digest_then_stamp)


def run_roundup(tail: SimTail, report: Any, report_dir: str) -> None:
    """Run the LLM roundup into the saved report."""
    from maxim.simulation.report import analyze_simulation, save_report
    from maxim.simulation.sim_logger import display_status

    llm_router = tail.llm_router
    # request_shutdown() was called above to cancel in-flight agent retries; release_run_resources' last step
    # (RESET_LLM_CANCELLATION, #1839 PR A) cleared it, so the roundup LLM call can proceed: without that,
    # _MaximPeerBackend.complete_with_usage() sees is_shutdown_requested()==True and raises BackendDown immediately
    # (0.1ms dispatch_exhausted on every sim end).
    # LLM-powered roundup (log noise suppressed by WARNING level above)
    if llm_router is not None and not getattr(llm_router, "session_cost_exceeded", False):
        try:
            display_status("Running LLM analysis roundup...")
            from maxim.utils.http import context_scope, new_request_context

            # The roundup is the world's, on the orchestrator's id (#1227): it runs after every other scope closed.
            # Bound to the session (#1265): the roundup runs after the report, but its call is the run's, not unattributed.
            with context_scope(new_request_context(agent_id="sim_orchestrator", session_id=tail.session_id)):
                analyze_simulation(report, llm_router=llm_router)
            refresh_report_stamp(tail, report)
            save_report(report, base_dir=report_dir)
        except Exception:
            display_status("LLM roundup skipped (model unavailable after shutdown)")
    elif llm_router is not None:
        display_status("Skipping LLM roundup (session cost ceiling reached)")


def generative_for_new_goal(goal: str, *, generative: bool, mode: str, arc_yaml: str | None) -> bool:
    """Whether the ``/new`` run is generative (owner decision 2026-11-02, amending #1453's list for this one setting).

    An operator's choice carries: a named arc, or the ``dm`` mode, where the CLI chose the flag (``--dm <goal>`` asks
    for a generative campaign; a YAML DM campaign is not generative). A carried generative flag whose new goal
    selects no builtin arc is refused by the ``/new`` re-entry (:func:`new_goal_refused`), not run as the
    ``memory_recall`` arc. On plain ``--sim`` the
    flag was derived from the first goal, so the new goal derives its own, as a fresh ``--sim`` would: a carried flag
    would run the typed goal inside an unrelated arc."""
    from maxim.simulation.arcs import select_arc_for_goal

    return generative if arc_yaml or mode == "dm" else select_arc_for_goal(goal) is not None


def refuse_goal_without_arc(goal: str, *, generative: bool, arc_yaml: str | None) -> None:
    """The run's entry check (owner decision 2026-12-24, "in the runner, every path"), called by
    ``orchestrator._refuse_at_entry`` before any model is built: a generative run with no arc YAML plays the builtin
    arc its goal selects, so a goal that selects none raises :class:`~maxim.exceptions.NoArcForGoal` here, for every
    caller of ``start_simulation_mode`` (the CLI, ``/new``, the console, curriculum stages, the Python API), instead of
    running the ``memory_recall`` arc. The orchestrator passes the runner no planner, so ``arc_yaml`` is the only
    other source of an arc. ``generative_runner.run_generative_campaign`` keeps the same check for its own direct
    callers (one of which may pass a planner)."""
    if generative and not arc_yaml:
        from maxim.simulation.arcs import require_arc_for_goal

        require_arc_for_goal(goal)


def new_goal_refused(goal: str, *, generative: bool, arc_yaml: str | None) -> bool:
    """Whether the ``/new`` goal is refused by :func:`refuse_goal_without_arc`. The refusal is a plain ``print``,
    shown at every display tier (``sim_logger.display_status`` shows only at DEBUG); the display the prompt stopped is
    also unregistered (as :func:`print_run_report` does), so the WARNING-and-above logs after it reach the terminal
    rather than the stopped panel. A refused goal ends the run; it does not ask again."""
    from maxim.exceptions import NoArcForGoal

    try:
        refuse_goal_without_arc(goal, generative=generative, arc_yaml=arc_yaml)
    except NoArcForGoal as refusal:
        _detach_live_display()
        logger.info("/new refused: %s", refusal)
        print(f"/new refused: {refusal}. {refusal.fix_hint}. This run ends here.", flush=True)
        return True
    return False


def _detach_live_display() -> None:
    """Stop the live display and unregister it, so later output routed through ``sim_logger`` (and the WARNING-and-
    above logs its handler intercepts) reaches the terminal instead of the stopped panel."""
    from maxim.simulation.sim_logger import get_active_display, set_active_display

    display = get_active_display()
    if display is not None:
        display.stop()
        set_active_display(None)  # else the line is routed into the stopped panel and never printed


def emit_requested_report(report: Any) -> None:
    """The machine-readable report, written by the run the caller gets (#1457, owner decision 2026-11-02): a run that
    re-enters on ``/new`` never reaches this call, so report and result always match."""
    # Emit machine-readable report when --report-json was requested via
    # MAXIM_REPORT_JSON.  Set by cli.py from args.report_json so the env
    # var is the contract — orchestrator does NOT import argparse.  Pop
    # (not just read) so that two back-to-back sims in the menu loop do
    # not silently overwrite the first sim's report file when only the
    # first invocation passed --report-json.
    from maxim.simulation.report import emit_report_json

    _report_json_path = os.environ.pop("MAXIM_REPORT_JSON", "").strip()
    if _report_json_path:
        try:
            emit_report_json(report, _report_json_path)
        except Exception as e:
            logger.warning("Failed to emit report JSON to %r: %s", _report_json_path, e)


def end_run(tail: SimTail) -> tuple[Any, str, float, str]:
    """The run's end, before the post-sim prompt: shut down, release, save the report, then the roundup. Returns
    ``(report, report_dir, duration, finish_reason)``. Under a process stop request: :func:`_end_stopped_run`; a stop
    or a KeyboardInterrupt seen during the waits: :func:`_end_late_stopped_run`. A phase added here is added there
    too, or the stop path's omission is stated in its docstring.

    A KeyboardInterrupt caught in a join slice (#1866 PR 1a) is re-raised here, after the release and the save, so the
    run is ended and recorded (``cancel``) before the interrupt reaches the caller. The run's evidence record
    (``simulation/run_evidence.py``) is released after its last save, whichever way the end went."""
    try:
        ended = _end_run(tail)
    except Exception as exc:
        if tail.join_interrupted:  # a failed save must not lose the interrupt (NIT-3)
            raise KeyboardInterrupt from exc
        raise
    finally:
        from maxim.models.language.lane_metrics import close_session_sink
        from maxim.simulation import run_evidence
        from maxim.simulation.report import RUN_EVIDENCE_TOKEN_KEY

        run_evidence.release((tail.start_provenance or {}).get(RUN_EVIDENCE_TOKEN_KEY))
        close_session_sink(tail.session_id)  # after the run's last report save, whichever way it ended (#1265)
    if tail.join_interrupted:
        raise KeyboardInterrupt
    return ended


def _end_run(tail: SimTail) -> tuple[Any, str, float, str]:
    tail.stop = current_stop()
    if tail.stop is not None:
        return _end_stopped_run(tail, tail.stop)
    wait = shut_down_run(tail)
    release_run_resources(tail)
    # A stop that arrived during the release still bounds the save's provenance (SF-2).
    late = _reread_stop(tail)
    if late is not None and wait.stop is None:
        wait.adopt_stop(late)
    if tail.stop is not None or wait.interrupted:
        return _end_late_stopped_run(tail, wait.bound if wait.bound is not None else Deadline.none())
    report, report_dir, duration, finish_reason = save_run_report(tail)
    # Re-read before the roundup's LLM call and again before the post-sim /new prompt, which reads tail.stop (X1).
    if tail.join_ceiling_hit:
        logger.warning("LLM roundup skipped: the unattended join ceiling ended the run (aut_join_ceiling)")
    elif (stop := _reread_stop(tail)) is None:
        run_roundup(tail, report, report_dir)
    else:
        logger.warning("LLM roundup skipped: a process stop is requested (%s)", stop.reason)
    seal_run(tail, report, report_dir, finish_reason)
    _reread_stop(tail)
    return report, report_dir, duration, finish_reason


def _reread_stop(tail: SimTail) -> StopRequest | None:
    """``tail.stop``, from the live request if none was seen yet (#1866 PR 1a, X1)."""
    if tail.stop is None:
        tail.stop = current_stop()
    return tail.stop


def _end_late_stopped_run(tail: SimTail, bound: Deadline) -> tuple[Any, str, float, str]:
    """The stopped tail after its waits (#1866 PR 1a, X1): a stop seen before a wait step or in a join slice, or a
    KeyboardInterrupt in a join slice, fixed ``bound`` for the waits after it. The release already ran with real
    liveness; this is the ONE report save, ``stop_stage: "late"`` (``"interrupted"`` for an interrupt with no stop),
    with provenance bounded by ``bound``. It runs even when the bound is spent: no early report exists, as in
    :func:`_end_stopped_run` when its early save failed. No roundup, no second ``_signal_shutdown`` and no second walk
    of the waits (a second orchestrator ``shutdown()`` would redo its saves)."""
    finish_reason = _tail_finish_reason(tail)
    provenance = _sim_provenance(tail, finish_reason, deadline=bound)
    stage = "late" if tail.stop is not None else "interrupted"
    saved = save_run_report(tail, provenance={**provenance, "stop_stage": stage}, finish_reason=finish_reason)
    if tail.stop is not None:
        logger.warning("LLM roundup skipped: a process stop is requested (%s)", tail.stop.reason)
    else:
        logger.warning("LLM roundup skipped: the run was interrupted while joining its threads")
    return saved


def _end_stopped_run(tail: SimTail, stop: StopRequest) -> tuple[Any, str, float, str]:
    """The run's end under a stop request, within ``_SIM_TAIL_SHARE`` of its deadline (#1438 PR 1c, D2 + D4).

    The early report (report.json and the action log, ``stop_stage: "early"`` in its provenance) is saved before any
    wait, so a stop that expires in a wait still leaves one; it reads live state while the AUT may still be ending, so
    it is partial by name. The provenance is computed once, bounded, for both saves. The late, full save runs only if
    more than the early save took (at least ``_LATE_SAVE_FLOOR_S``) is left, and may overshoot by its own duration.
    No LLM roundup: a stopped run makes no new LLM call. A yielded run is a typed abort either way, so neither report
    is evidence. A failed early save never costs the waits or the release (the late save is then tried whatever the
    time); a failed late save keeps the early report; only both failing raises, after the release."""
    bound = stop.deadline.share(_SIM_TAIL_SHARE)
    _signal_shutdown(tail)
    finish_reason = _tail_finish_reason(tail)
    provenance = _sim_provenance(tail, finish_reason, deadline=bound)
    started = time.monotonic()
    saved: tuple[Any, str, float, str] | None = None
    try:
        saved = save_run_report(
            tail, provenance={**provenance, "stop_stage": "early"}, finish_reason=finish_reason, partial=True
        )
    except Exception as e:
        logger.error("Stopped sim: the early report save failed; continuing to the waits and the release: %s", e)
    early_s = time.monotonic() - started
    _wait_for_run(tail, bound=bound)
    release_run_resources(tail)
    if saved is None or bound.remaining() > max(_LATE_SAVE_FLOOR_S, early_s):
        try:
            saved = save_run_report(tail, provenance={**provenance, "stop_stage": "late"}, finish_reason=finish_reason)
        except Exception as e:
            if saved is None:
                raise
            logger.error(
                "Stopped sim: the late report save failed part-way (report.json on disk may already be the late one); "
                "returning and emitting the early report: %s",
                e,
            )
    else:
        logger.warning(
            "Stopped sim %s: late report save skipped (%.1fs left of the tail's bound, the early save took %.1fs); "
            "report.json is the early, partial one, and the AUT state and experiment log were not saved",
            saved[0].session_id,
            bound.remaining(),
            early_s,
        )
    report, report_dir, duration, finish_reason = saved
    logger.warning("LLM roundup skipped: a process stop is requested (%s)", stop.reason)
    return report, report_dir, duration, finish_reason


def print_run_report(tail: SimTail, report: Any, report_dir: str) -> None:
    """Print the report where there is no post-sim prompt: a non-interactive run, or an interactive one under a stop
    (the prompt waits on a human and starts a new sim; neither belongs inside a stop), whose live display closes
    first so the report prints to the terminal."""
    from maxim.simulation.report import print_report

    if tail.is_interactive:
        _detach_live_display()
    print_report(report, session_dir=Path(report_dir) / report.session_id)


def finish_run(
    tail: SimTail, report: Any, report_dir: str, duration: float, finish_reason: str, *, show_report: bool
) -> SimulationResult:
    """The returned run's last steps. The machine-readable report goes first, so a failed print cannot cost it."""
    emit_requested_report(report)
    if show_report:
        print_run_report(tail, report, report_dir)
    return build_simulation_result(tail, report, report_dir, duration, finish_reason)


def _json_stats_since(now: dict[str, Any], start: Any) -> dict[str, Any]:
    """The JSON-parse counters' delta since ``start`` (``json_parse_stats()`` at the session's start; ``None``: the
    whole process, as before #1265), with the compliance rate recomputed from the delta."""
    base = start if isinstance(start, dict) else {}
    out = {k: now.get(k, 0) - base.get(k, 0) for k in ("json_first_try", "json_total", "json_repaired")}
    out["json_compliance_rate"] = out["json_first_try"] / out["json_total"] if out["json_total"] > 0 else 1.0
    return out


def build_simulation_result(
    tail: SimTail, report: Any, report_dir: str, duration: float, finish_reason: str
) -> SimulationResult:
    """The run's :class:`SimulationResult`, with the detailed data captured for programmatic access."""
    bridge = tail.bridge
    goal = tail.goal
    mode = tail.mode
    aut_executor = tail.aut_executor
    aut_introspector = tail.aut_introspector
    pre_campaign_turns = tail.pre_campaign_turns
    campaign_analysis = tail.campaign_analysis
    dm_rollup = tail.dm_rollup
    # ── Capture detailed data for programmatic access ──────────────────
    # Tool usage stats from the inner executor (before wrappers)
    _tool_stats: dict[str, Any] = {}
    try:
        # Unwrap FearGated/Pain wrappers to reach the inner Executor
        _inner = aut_executor
        for _attr in ("_executor", "_executor"):
            if hasattr(_inner, _attr):
                _inner = getattr(_inner, _attr)
        if hasattr(_inner, "tool_usage_stats"):
            _tool_stats = _inner.tool_usage_stats()
    except Exception as e:
        logger.warning("Failed to collect tool_usage_stats for SimulationResult: %s", e, exc_info=True)

    # Serialized action history
    _actions: list[dict[str, Any]] = []
    try:
        for a in bridge.get_all_actions():
            _actions.append(
                {
                    "timestamp": a.timestamp,
                    "tool_name": a.tool_name,
                    "tool_args": getattr(a, "tool_args", {}),
                    "result_success": a.result_success,
                    "result_output": str(a.result_output)[:200] if a.result_output else None,
                    "blocked": a.blocked,
                    "block_reason": a.block_reason,
                    "utterance": a.utterance,
                }
            )
    except Exception as e:
        logger.warning("Failed to serialize action history for SimulationResult: %s", e, exc_info=True)

    # Subsystem snapshot
    _snapshot: dict[str, Any] = {}
    # A tail whose AUT (or DM) thread is still running reads none of its live state (the snapshot, the basic analysis):
    # a stopped tail whose bounded join expired, a stop or interrupt seen mid-join, the unattended ceiling (#1866 PR 1a).
    aut_running = _writers_alive(tail)
    if aut_running:
        logger.warning("Subsystem snapshot and analysis skipped: the AUT (or DM) thread outlived the tail's joins")
    elif aut_introspector is not None:
        try:
            _snapshot = aut_introspector.benchmark_snapshot()
        except Exception as e:
            logger.warning("Failed to collect subsystem snapshot for SimulationResult: %s", e, exc_info=True)

    # JSON parse compliance: this session's parses, the process-wide counters' delta since its start (#1265)
    _router_stats: dict[str, Any] = {}
    try:
        from maxim.models.language.json_parser import json_parse_stats

        _router_stats = _json_stats_since(json_parse_stats(), tail.json_stats_at_start)
    except Exception as e:
        logger.debug("json_parse_stats unavailable: %s", e)

    _session_dir = str(Path(report_dir) / report.session_id)

    result = SimulationResult(
        goal=goal,
        mode=mode,
        turns=report.turns,
        total_actions=report.total_actions,
        blocked_actions=report.blocked_actions,
        duration_s=duration,
        finish_reason=finish_reason,
        summary=report.llm_summary,
        session_id=report.session_id,
        session_dir=_session_dir,
        campaign_analysis=campaign_analysis
        if pre_campaign_turns
        else (dm_rollup or ({} if aut_running else _build_basic_analysis(aut_introspector))),
        introspector=aut_introspector,
        tool_stats=_tool_stats,
        actions=_actions,
        subsystem_snapshot=_snapshot,
        router_stats=_router_stats,
    )

    return result
