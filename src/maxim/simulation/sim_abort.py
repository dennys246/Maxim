"""The setup-abort ledger: a simulation that raises during setup releases what its setup had started (#1839 PR B).

``start_simulation_mode`` starts threads, workers, a serving registration, sim logging and a sandbox long before its
main ``try`` (``docs/plans/orchestrator_simrun_approach.md`` §8). Only ``end_run`` released them, and a raise before
the run reached it skipped that, so each failed setup in a long-lived process (the menu loop, ``maxim.campaign()``,
the console) left them behind. :func:`setup_abort_guarded` runs the function under a ledger bound to a ContextVar,
which the run reads once (:func:`current_setup_abort`):

- each resource is armed where it comes to exist (``setup_abort.arm(STEP, *resource)``): a worker before its
  ``start()`` (``LLMWorker.stop`` is safe on an unstarted worker), a thread after its ``start()`` (a join on an
  unstarted thread raises);
- ``setup_abort.handoff()``, on the line before ``end_run``, hands every resource to the run's tail;
- a raise before that walks :data:`ABORT_ORDER` over what was armed, through the tail's own step functions
  (``sim_teardown.walk_steps``, which isolates each step's fault), then re-raises the original exception with a bare
  ``raise``, so its ``__cause__`` and ``__context__`` survive.

The abort first runs the stop stage (``sim_teardown.signal_run_stop``) once its parts exist, and never waits there. It
reads ``current_stop()`` once: under a pending process stop every wait gets the tail's share of the stop's deadline.
It does what the normal path does while the AUT may still run (its bounded join expired, or an interrupt cut it): the
steps that act on the AUT's live state skip and log themselves. A second Ctrl+C during the abort cuts the remaining
waits; the releases that do not wait still run. One summary line names the original exception and what ran, was
skipped or was cut, just before sim logging stops so it lands in the run's JSONL: WARNING for a typed refusal
(``RUN_REFUSALS``, ``StopStillPending``), ERROR for anything else.

Everything here is in-process only, never persisted or sent.
"""

from __future__ import annotations

import contextvars
import functools
import logging
from collections.abc import Callable
from typing import Any, TypeVar, cast

from maxim.simulation import sim_teardown as td
from maxim.utils.cancellation import current_stop
from maxim.utils.deadline import Deadline
from maxim.utils.logging import log_swallowed_exception

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# The steps only an abort walks, each as (step, the step it runs after (None: first), its normal-path counterpart: what
# releases it when the run reaches its tail). Order as data (D2-A-N1); test_sim_abort.py asserts each counterpart.
ABORT_ONLY_STEPS: tuple[tuple[str, str | None, str], ...] = (
    (td.STOP_SPINNER, None, "the main try's finally (bridge._spinner.stop())"),
    (td.SHUT_DOWN_AUT_INSTANCE, td.SHUT_DOWN_ORCH_INSTANCE, "the AUT loop's own session end"),
    (
        td.RELEASE_START_PROVENANCE,
        td.STOP_SIM_LOGGING,
        "save_run_report -> report.run_provenance -> serving_provenance.serving_provenance (_release_sim)",
    ),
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
# walk_steps and STEP_FUNCTIONS (test_sim_abort.py checks this set against the step table).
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
# The steps that act on the AUT's live state: they skip themselves (and log it) while the AUT may still run.
_AUT_LIVE_STEPS = frozenset({td.RESTORE_ADOPTED_LEASE, td.UNSUBSCRIBE_DN_PAIN_BRIDGE, td.END_IMAGINATION_SESSION})

_CURRENT: contextvars.ContextVar[SetupAbort | None] = contextvars.ContextVar("maxim_setup_abort", default=None)


class SetupAbortNotHandedOff(RuntimeError):
    """``start_simulation_mode`` returned with its ledger still armed: a ``return`` before ``setup_abort.handoff()``.
    The ledger released everything first. A code defect, never a refusal: it is not in ``RUN_REFUSALS``."""


class SetupAbort:
    """The ledger of one run's setup, built by :func:`setup_abort_guarded`. In-process only."""

    def __init__(self) -> None:
        self._armed: dict[str, list[tuple[Any, ...]]] = {}
        self._stop_parts: tuple[Any, Any, Any] | None = None
        self._handed_off = False

    @property
    def handed_off(self) -> bool:
        return self._handed_off

    def _refuse_after_handoff(self, what: str) -> None:
        if self._handed_off:
            raise RuntimeError(f"setup_abort.{what} after handoff(): the run's tail owns its resources now")

    def arm(self, step: str, *resource: Any) -> None:
        """Record ``resource`` (the step function's positional arguments, bound now) for ``step``. A step may hold
        several resources, released in the order they were armed."""
        self._refuse_after_handoff(f"arm({step!r})")
        if step not in ABORT_ORDER:
            raise ValueError(f"unknown teardown step {step!r}")
        self._armed.setdefault(step, []).append(resource)

    # The two thread joins' resource tuples, built in ONE place: the tail's join steps take more than the thread, and
    # their shape is the tail's to change (#1866 PR 1a re-shapes both), so an arm site names only what it holds.
    def arm_aut_thread(self, aut_thread: Any, adopted: Any) -> None:
        """Arm ``JOIN_AUT_THREAD`` for the started AUT thread (``join_aut_thread(aut_thread, adopted)``)."""
        self.arm(td.JOIN_AUT_THREAD, aut_thread, adopted)

    def arm_dm_thread(self, dm_thread: Any, dm_error: Any) -> None:
        """Arm ``JOIN_DM_THREAD`` for the started DM thread (``join_dm_thread(dm_thread, dm_error)``)."""
        self.arm(td.JOIN_DM_THREAD, dm_thread, dm_error)

    def arm_stop(self, stop_event: Any, bridge: Any, orchestrator_source: Any) -> None:
        """Arm the stop stage: once these exist, an abort signals them before any step."""
        self._refuse_after_handoff("arm_stop()")
        self._stop_parts = (stop_event, bridge, orchestrator_source)

    def handoff(self) -> None:
        """The run reached its tail: ``end_run`` owns every resource from here."""
        if self._handed_off:
            raise RuntimeError("setup_abort.handoff() called twice")
        self._handed_off = True

    def abort(self, original: BaseException | None) -> None:
        """Release what was armed, in :data:`ABORT_ORDER`. Never raises: a step's fault is logged by the walk, and a
        ``KeyboardInterrupt`` cuts the remaining waits (logged) while the releases that do not wait still run."""
        stop = current_stop()
        bound: Deadline | None = stop.deadline.share(td._SIM_TAIL_SHARE) if stop is not None else None
        ran: list[str] = []
        skipped: list[str] = []
        cut: list[str] = []
        interrupted = False
        if self._stop_parts is not None:
            try:
                td.signal_run_stop(*self._stop_parts)
            except KeyboardInterrupt:
                interrupted = self._interrupted("the stop stage")
            except Exception:
                log_swallowed_exception(site="sim_abort.py:SetupAbort.abort:stop_stage")
        aut_running = False
        for step in ABORT_ORDER:
            resources = self._armed.get(step)
            if not resources:
                continue
            if step == td.STOP_SIM_LOGGING:
                self._summary(original, ran, skipped, cut, interrupted)
            try:
                if interrupted and step in _WAIT_STEPS:
                    cut.append(step)
                elif aut_running and step in _AUT_LIVE_STEPS:
                    td.walk_steps((step,), _armed_as(resources), bound=bound, aut_running=True)
                    skipped.append(step)
                else:
                    td.walk_steps((step,), _armed_as(resources), bound=bound, aut_running=False)
                    ran.append(step)
            except KeyboardInterrupt:
                interrupted = self._interrupted(step)
                cut.append(step)
            if step == td.JOIN_AUT_THREAD:
                # The AUT may still run: its bounded join expired, or an interrupt cut the join (D1-E3).
                aut_running = step in cut or any(t is not None and t.is_alive() for t, *_ in resources)
        if td.STOP_SIM_LOGGING not in self._armed:
            self._summary(original, ran, skipped, cut, interrupted)

    @staticmethod
    def _interrupted(where: str) -> bool:
        logger.warning(
            "Simulation setup abort: an interrupt arrived during %s; the remaining waits are cut, and the releases "
            "that do not wait still run",
            where,
        )
        return True

    @staticmethod
    def _summary(
        original: BaseException | None, ran: list[str], skipped: list[str], cut: list[str], interrupted: bool
    ) -> None:
        from maxim.exceptions import RUN_REFUSALS, StopStillPending

        refusal = isinstance(original, (*RUN_REFUSALS, StopStillPending))
        logger.log(
            logging.WARNING if refusal else logging.ERROR,
            "Simulation setup aborted (%s): released %s; skipped while the AUT may still run: %s; cut by an "
            "interrupt: %s%s",
            f"{type(original).__name__}: {original}" if original is not None else "returned before handoff()",
            ", ".join(ran) or "nothing",
            ", ".join(skipped) or "none",
            ", ".join(cut) or "none",
            " (a second interrupt arrived)" if interrupted else "",
        )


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
