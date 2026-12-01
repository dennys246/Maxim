"""The plan events both plan writers follow, and the stop they share (#1263).

``PlanLogger`` and ``PlanDashboard`` subscribe to the same six plan events and stop the same way: unsubscribe first,
so a bus that outlives the writer stops calling it, then end the writer thread within a bound. Both go through this
one table and these helpers, so the two cannot drift apart.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from maxim.agents.bus import (
    AgentBus,
    PhaseCompleted,
    PhaseStarted,
    PlanCompleted,
    PlanCreated,
    PlanReplanRequested,
    PlanRestored,
)

logger = logging.getLogger(__name__)

# Each plan event, with the name of the writer method that handles it.
PLAN_EVENT_HANDLERS: tuple[tuple[type, str], ...] = (
    (PlanCreated, "_on_plan_created"),
    (PhaseStarted, "_on_phase_started"),
    (PhaseCompleted, "_on_phase_completed"),
    (PlanCompleted, "_on_plan_completed"),
    (PlanReplanRequested, "_on_replan"),
    (PlanRestored, "_on_plan_restored"),
)


def plan_event_subscriptions(writer: Any) -> tuple[tuple[type, Any], ...]:
    """``writer``'s (event type, bound handler) pairs, from :data:`PLAN_EVENT_HANDLERS`."""
    return tuple((event_type, getattr(writer, name)) for event_type, name in PLAN_EVENT_HANDLERS)


def subscribe_plan_events(writer: Any, bus: AgentBus) -> None:
    """Subscribe each of ``writer``'s plan-event handlers on ``bus``."""
    for event_type, handler in plan_event_subscriptions(writer):
        bus.subscribe(event_type, handler)


def unsubscribe_plan_events(writer: Any, bus: AgentBus) -> None:
    """Unsubscribe each of ``writer``'s plan-event handlers from ``bus`` (a handler already gone is skipped)."""
    for event_type, handler in plan_event_subscriptions(writer):
        bus.unsubscribe(event_type, handler)


def join_writer(thread: threading.Thread, timeout: float | None, not_ended: str) -> bool:
    """Join a plan writer's thread for up to ``timeout`` seconds (None: no bound). Whether it ended; one that has not
    is logged at WARNING as ``not_ended`` (formatted with the timeout)."""
    thread.join(timeout=timeout)
    if thread.is_alive():
        logger.warning(not_ended, timeout)
        return False
    return True
