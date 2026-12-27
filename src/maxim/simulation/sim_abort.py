"""The setup-abort ledger: a simulation that raises during setup releases what its setup had started (#1839 PR B).

``start_simulation_mode`` starts threads, workers, a serving registration, sim logging and a sandbox long before its
main ``try`` (``docs/plans/orchestrator_simrun_approach.md`` §8). Only ``end_run`` released them, and a raise before
the run reached it skipped that, so each failed setup in a long-lived process (the menu loop, ``maxim.campaign()``,
the console) left them behind. :func:`setup_abort_guarded` runs the function under a ledger bound to a ContextVar,
which the run reads once (:func:`current_setup_abort`):

- each resource is armed where it comes to exist (``setup_abort.arm(STEP, *resource)``): a worker before its
  ``start()`` (``LLMWorker.stop`` is safe on an unstarted worker), a thread after its ``start()`` (a join on an
  unstarted thread raises);
- ``setup_abort.handoff(tail)``, on the line before ``end_run``, hands every resource, and the run's
  ``RunWriters``, to the run's tail;
- a raise before that walks :data:`ABORT_ORDER` over what was armed, through the tail's own step functions
  (``sim_teardown.walk_steps``, which isolates each step's fault), then re-raises the original exception with a bare
  ``raise``, so its ``__cause__`` and ``__context__`` survive.

The abort first runs the stop stage (``sim_teardown.signal_run_stop``) once its parts exist, and never waits there.
Its joins share ONE ``sim_teardown._RunWait`` (``run_wait_for_abort``) (#1866 PR 1a), which re-reads ``current_stop()`` per wait step: under a
pending process stop every wait gets the tail's share of the stop's deadline, computed in that one place. It does
what the normal path does while a registry writer (the AUT or DM thread) may still run: the steps that act on the
AUT's live state are deferred to the last writer's exit (#1866 PR 3), through the run's ``sim_teardown.RunWriters``,
which the ledger owns from the run's first line: every run's writer threads start through it
(:meth:`SetupAbort.start_aut_thread`, :meth:`SetupAbort.start_dm_thread`), and ``handoff`` passes it to the tail. A second Ctrl+C during the abort (in a join, recorded on the ``_RunWait``;
anywhere else, caught) cuts the remaining waits; the releases that do not wait still run. One summary line names the
original exception and what ran, was skipped, was cut or failed, just before sim logging stops so it lands in the
run's JSONL: WARNING for a typed setup refusal (:func:`setup_refusals`), a Ctrl+C or a clean ``SystemExit``, ERROR
otherwise.

Everything here is in-process only, never persisted or sent.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from maxim.simulation import sim_teardown as td
from maxim.utils.logging import log_swallowed_exception

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


@functools.cache
def setup_refusals() -> tuple[type[BaseException], ...]:
    """The typed refusals a run's setup raises, summarised at WARNING (round-1 SHOULD-FIX 2): the run stops a caller
    expects (``EXPECTED_RUN_STOPS``: the security and config refusals, a pending stop) and the two model-build refusals
    ``_build_run_llms`` raises, and the run's entry refusals (``orchestrator._refuse_at_entry``: an unknown or
    ambiguous ``--resume-sim`` session, #932, and a generative goal that selects no builtin arc), raised after
    ``_begin_session`` armed the ledger. The ONE setup-refusal set: ``orchestrator._build_run_llms`` releases on
    exactly these.
    Not ``EXPECTED_RUN_STOPS`` widened: the CLI's campaign branch reads that one. Built on first use (delta round 1,
    D1): importing ``maxim.models.language.types`` runs that package's ``__init__``, which loads the LLM router, and
    ``import maxim.simulation.orchestrator`` must not."""
    from maxim.exceptions import EXPECTED_RUN_STOPS, NoArcForGoal, RunDirAmbiguous, RunDirNotFound
    from maxim.models.language.types import AutRouterUnavailable, LocalModelUnavailable

    return (
        *EXPECTED_RUN_STOPS,
        LocalModelUnavailable,
        AutRouterUnavailable,
        RunDirNotFound,
        RunDirAmbiguous,
        NoArcForGoal,
    )


# The steps only an abort walks, each as (step, the step it runs after (None: first), its normal-path counterpart: what
# releases it when the run reaches its tail). Order as data (D2-A-N1); test_sim_abort.py asserts each counterpart.
ABORT_ONLY_STEPS: tuple[tuple[str, str | None, str], ...] = (
    (td.STOP_SPINNER, None, "the main try's finally (bridge._spinner.stop())"),
    (td.SHUT_DOWN_AUT_INSTANCE, td.SHUT_DOWN_ORCH_INSTANCE, "the AUT loop's own session end"),
    (
        td.RELEASE_START_PROVENANCE,
        td.STOP_SIM_LOGGING,
        "save_run_report -> report.run_provenance -> serving_provenance.serving_provenance (_release_sim); "
        "end_run's finally -> run_evidence.release",
    ),
    (td.RELEASE_SESSION_SINK, td.STOP_SIM_LOGGING, "end_run's finally -> lane_metrics.close_session_sink"),
)


def _merge(steps: tuple[str, ...], extra: tuple[tuple[str, str | None, str], ...]) -> tuple[str, ...]:
    order = list(steps)
    for step, after, _counterpart in extra:
        order.insert(0 if after is None else order.index(after) + 1, step)
    return tuple(order)


# The abort's order: the tail's table with each abort-only step placed after the step it names. Built once.
ABORT_ORDER: tuple[str, ...] = _merge(td.TEARDOWN_STEPS, ABORT_ONLY_STEPS)

# The steps that wait (the joins, the worker stops, the plan writers' drain, the instance shutdowns): a second
# interrupt cuts them, never the rest. Named here, not read from the tail's own split: the ledger depends only on
# walk_steps, STEP_FUNCTIONS and _RunWait (test_sim_abort.py checks this set against the step table).
_WAIT_STEPS = frozenset(
    {
        td.JOIN_STDIN_READER,
        td.JOIN_AUT_THREAD,
        td.JOIN_DM_THREAD,
        td.TEAR_DOWN_SUB_SIMULATION,
        td.STOP_LLM_WORKER,
        td.SHUT_DOWN_ORCH_INSTANCE,
        td.SHUT_DOWN_AUT_INSTANCE,
        td.STOP_PLAN_THREADS,
    }
)
# The two thread joins, which take the walk's ``_RunWait`` (#1866 PR 1a): armed with this placeholder in its place,
# filled in by :meth:`SetupAbort.abort` with the ONE ``_RunWait`` it builds for its walk.
_JOIN_STEPS = frozenset({td.JOIN_AUT_THREAD, td.JOIN_DM_THREAD})


class _RunWaitSlot:
    """The placeholder a join tuple is armed with; never passed to a step."""

    def __repr__(self) -> str:
        return "<the abort's _RunWait>"


_RUN_WAIT = _RunWaitSlot()

_CURRENT: contextvars.ContextVar[SetupAbort | None] = contextvars.ContextVar("maxim_setup_abort", default=None)


class SetupAbortNotHandedOff(RuntimeError):
    """``start_simulation_mode`` returned with its ledger still armed: a ``return`` before ``setup_abort.handoff()``.
    The ledger released everything first. A code defect, never a refusal: it is not in ``RUN_REFUSALS``."""


@dataclass
class _Walk:
    """What one abort's walk did, for its summary line. In-process only."""

    ran: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)  # an AUT-live step, owed to the last writer's exit (#1866 PR 3)
    cut: list[str] = field(default_factory=list)  # a wait not run after an interrupt
    interrupted_in: list[str] = field(default_factory=list)  # where an interrupt arrived
    faults: list[str] = field(default_factory=list)  # a wrong arm, or a fault outside a step
    ceiling_at: list[str] = field(default_factory=list)  # a join the unattended ceiling ended (AUT-live; not a cut)
    interrupted: bool = False


class SetupAbort:
    """The ledger of one run's setup, built by :func:`setup_abort_guarded`. In-process only."""

    def __init__(self) -> None:
        self._armed: dict[str, list[tuple[Any, ...]]] = {}
        self._stop_parts: tuple[Any, Any, Any] | None = None
        self._adopted = False
        self._handed_off = False
        self.writers = td.RunWriters()  # the run's registry writers and the AUT-live walk owed to them (#1866 PR 3)

    @property
    def handed_off(self) -> bool:
        return self._handed_off

    def _refuse_after_handoff(self, what: str) -> None:
        if self._handed_off:
            raise RuntimeError(f"setup_abort.{what} after handoff(): the run's tail owns its resources now")

    def arm(self, step: str, *resource: Any) -> None:
        """Record ``resource`` (the step function's positional arguments, bound now) for ``step``. A step may hold
        several resources, released in the order they were armed. The arity is checked here (a wrong-length tuple
        would otherwise raise a plain ``TypeError`` in the walk, which ``walk_steps`` logs as a release fault and walks
        past): :class:`~maxim.simulation.sim_teardown.TeardownArmError`. The joins go through :meth:`start_aut_thread`
        and :meth:`start_dm_thread`."""
        self._refuse_after_handoff(f"arm({step!r})")
        if step not in ABORT_ORDER:
            raise ValueError(f"unknown teardown step {step!r}")
        if step in _JOIN_STEPS and (not resource or resource[-1] is not _RUN_WAIT):
            raise td.TeardownArmError(
                f"{step} is armed through start_aut_thread/start_dm_thread, which carry the run wait"
            )
        try:
            inspect.signature(td.STEP_FUNCTIONS[step]).bind(*resource, bound=None)
        except TypeError as e:
            raise td.TeardownArmError(f"setup_abort.arm({step!r}) with {len(resource)} resource(s): {e}") from e
        self._armed.setdefault(step, []).append(resource)

    # The two writer threads: started through the run's RunWriters (#1866 PR 3, so their exit runs the deferred walk),
    # and their joins' resource tuples built in ONE place: their shape is the tail's (#1866 PR 1a), and the
    # ``_RunWait`` they take exists only once an abort walks them.
    def start_aut_thread(self, target: Callable[[], None], adopted: Any) -> Any:
        """Start the AUT thread as a registry writer and arm ``JOIN_AUT_THREAD`` for it; ``adopted`` (the run's
        adopted agent, or None) decides whether the abort's ``_RunWait`` may apply the unattended ceiling."""
        self._refuse_after_handoff("start_aut_thread()")
        aut_thread = self.writers.start_writer(self.writers.writer_thread("sim.aut", target))
        self._adopted = adopted is not None
        self.arm(td.JOIN_AUT_THREAD, aut_thread, _RUN_WAIT)
        return aut_thread

    def start_dm_thread(self, dm_thread: Any, dm_error: Any) -> None:
        """Start the DM thread (built by ``writers.writer_thread``) as a registry writer and arm ``JOIN_DM_THREAD``."""
        self._refuse_after_handoff("start_dm_thread()")
        self.writers.start_writer(dm_thread)
        self.arm(td.JOIN_DM_THREAD, dm_thread, dm_error, _RUN_WAIT)

    def arm_stop(self, stop_event: Any, bridge: Any, orchestrator_source: Any) -> None:
        """Arm the stop stage: once these exist, an abort signals them before any step."""
        self._refuse_after_handoff("arm_stop()")
        self._stop_parts = (stop_event, bridge, orchestrator_source)

    def handoff(self, tail: Any) -> None:
        """The run reached its tail: ``end_run`` owns every resource from here, and ``tail`` (its SimTail) the run's
        writers."""
        if self._handed_off:
            raise RuntimeError("setup_abort.handoff() called twice")
        self._handed_off = True
        tail.writers = self.writers

    def abort(self, original: BaseException | None) -> None:
        """Release what was armed, in :data:`ABORT_ORDER`. NEVER raises (round-1 SHOULD-FIX 1): every stage of the
        walk (the run wait, the stop stage, each step, the summary) is guarded on its own. A ``KeyboardInterrupt``
        marks the walk interrupted (the remaining waits are cut; the releases that do not wait still run), a wrong arm
        (``TeardownArmError``, which ``walk_steps`` re-raises) is logged at ERROR naming the step, and any other fault
        is logged; the walk goes on either way.

        The joins share ONE ``_RunWait`` (#1866 PR 1a), built here with no events: an interrupt in a join slice is
        recorded on it (``interrupted``) and the join goes on within its abnormal-exit bound, never propagated; so is
        the unattended ceiling (``ceiling_hit``). The ledger reads both after each join: an interrupt makes the walk
        interrupted, and counts as an AUT that may still run. It passes ``bound=wait.current()`` to each wait step
        (the tail's share of a stop, re-read per step, exactly as the tail's own wait walk does) and no bound to a release.
        The decorator re-raises the original exception after this returns."""
        walk = _Walk()
        wait: Any = None
        try:
            wait = td.run_wait_for_abort(adopted=self._adopted)
        except BaseException as e:
            self._fault(walk, "the run wait", e)
        parts = self._stop_parts
        if parts is not None:
            self._guarded(walk, "the stop stage", lambda: td.signal_run_stop(*parts))
        for step in ABORT_ORDER:
            resources = self._armed.get(step)
            if not resources:
                continue
            if step == td.STOP_SIM_LOGGING:
                self._guarded(walk, "the summary", lambda: self._summary(original, walk))
            self._guarded(walk, step, lambda: self._release(step, resources, wait, walk))
        if td.STOP_SIM_LOGGING not in self._armed:
            self._guarded(walk, "the summary", lambda: self._summary(original, walk))

    def _release(self, step: str, resources: list[tuple[Any, ...]], wait: Any, walk: _Walk) -> None:
        if walk.interrupted and step in _WAIT_STEPS:
            walk.cut.append(step)
            return
        filled = [tuple(wait if r is _RUN_WAIT else r for r in resource) for resource in resources]
        bound = wait.current() if wait is not None and step in _WAIT_STEPS else None
        deferred = td.walk_steps((step,), _armed_as(filled), bound=bound, writers=self.writers)
        if _has_work(resources):
            (walk.deferred if deferred else walk.ran).append(step)
        if step in _JOIN_STEPS and wait is not None:
            # A ceiling hit is not an interrupt (delta round 1): like the tail's own wait walk, the ledger runs the
            # remaining waits under wait.current() (the ceiling's remainder); the ceiling only marks the AUT as live.
            if wait.ceiling_hit and step not in walk.ceiling_at:
                walk.ceiling_at.append(step)
            if wait.interrupted and not walk.interrupted:
                walk.interrupted = True
                walk.interrupted_in.append(step)
                self._interrupted(step)

    def _guarded(self, walk: _Walk, where: str, stage: Callable[[], None]) -> None:
        try:
            stage()
        except KeyboardInterrupt:
            walk.interrupted = True
            walk.interrupted_in.append(where)
            self._interrupted(where)
        except BaseException as e:
            self._fault(walk, where, e)

    @staticmethod
    def _fault(walk: _Walk, where: str, e: BaseException) -> None:
        walk.faults.append(where)
        if isinstance(e, td.TeardownArmError):
            logger.error("Simulation setup abort: %s was armed wrong, so it was not released: %s", where, e)
        else:
            logger.error("Simulation setup abort: %s failed (%s); the walk goes on", where, _describe(e), exc_info=e)

    @staticmethod
    def _interrupted(where: str) -> None:
        logger.warning(
            "Simulation setup abort: an interrupt arrived during %s; the remaining waits are cut, and the releases "
            "that do not wait still run",
            where,
        )

    @staticmethod
    def _summary(original: BaseException | None, walk: _Walk) -> None:
        logger.log(
            summary_level(original),
            "Simulation setup aborted (%s): released %s; deferred to the AUT's exit: %s; waits cut by an "
            "interrupt: %s; interrupted during: %s; the unattended join ceiling hit at: %s; not released (a fault or a "
            "wrong arm): %s",
            _describe(original) if original is not None else "returned before handoff()",
            ", ".join(walk.ran) or "nothing",
            ", ".join(walk.deferred) or "none",
            ", ".join(walk.cut) or "none",
            ", ".join(walk.interrupted_in) or "none",
            ", ".join(walk.ceiling_at) or "none",
            ", ".join(walk.faults) or "none",
        )


def summary_level(original: BaseException | None) -> int:
    """The summary's level: WARNING for a typed setup refusal (:func:`setup_refusals`), a Ctrl+C or a clean
    ``SystemExit`` (round-1 SHOULD-FIX 6); ERROR for any other fault, a non-zero ``SystemExit`` and a return before
    ``handoff()``."""
    if isinstance(original, setup_refusals()):
        return logging.WARNING
    if isinstance(original, SystemExit):
        return logging.ERROR if original.code not in (None, 0) else logging.WARNING
    if original is not None and not isinstance(original, Exception):
        return logging.WARNING
    return logging.ERROR


def _describe(e: BaseException) -> str:
    """``Type: message``, never raising (a ``__str__`` that raises names only the type)."""
    try:
        return f"{type(e).__name__}: {e}"
    except Exception:
        log_swallowed_exception(site="sim_abort.py:_describe")
        return f"{type(e).__name__} (its message could not be rendered)"


def _has_work(resources: list[tuple[Any, ...]]) -> bool:
    """Whether a step had anything to release: a no-resource step, or one whose first resource is not None (the
    adopted-agent steps on a throwaway AUT hold None, and are not listed as released)."""
    return any(resource == () or resource[0] is not None for resource in resources)


def _armed_as(resources: list[tuple[Any, ...]]) -> Callable[[str], list[tuple[Any, ...]]]:
    """``walk_steps``' resource lookup for one step: the tuples the ledger armed for it."""
    return lambda _step: list(resources)


def current_setup_abort() -> SetupAbort:
    """The ledger of the run on this thread. Raises when none is bound, never a no-op ledger: a registration made off
    the run's thread or from an undecorated stand-in fails loudly."""
    ledger = _CURRENT.get()
    if ledger is None:
        raise RuntimeError("current_setup_abort() outside a @setup_abort_guarded call, or on another thread")
    return ledger


def setup_abort_guarded(fn: F) -> F:
    """Run ``fn`` under its own :class:`SetupAbort`. A raise before ``handoff()`` (``BaseException`` included: a
    Ctrl+C or a ``SystemExit`` during setup tears down too) releases what was armed and re-raises the original
    unchanged; a normal return before ``handoff()`` releases, then raises :class:`SetupAbortNotHandedOff`."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ledger = SetupAbort()
        token = _CURRENT.set(ledger)
        try:
            try:
                result = fn(*args, **kwargs)
            except BaseException as original:
                if not ledger.handed_off:
                    ledger.abort(original)
                raise
            if not ledger.handed_off:
                ledger.abort(None)
                raise SetupAbortNotHandedOff(f"{fn.__qualname__} returned before setup_abort.handoff()")
            return result
        finally:
            _CURRENT.reset(token)

    return cast(F, wrapper)
