"""Shared cancellation primitive for in-flight LLM requests.

Retry loops in backend modules (anthropic, openai, etc.) can spend tens of
seconds in backoff sleeps after a transient failure. If the user interrupts
the process mid-retry, a plain ``time.sleep(backoff)`` is not interruptible
and the loop will complete its full retry chain before returning — burning
cloud credits and holding up shutdown.

This module provides a process-wide ``threading.Event`` that any LLM code path
can consult. When the orchestrator (or a SIGINT handler) calls
``request_shutdown()``, retry loops observe it via ``is_shutdown_requested()``
and exit immediately. ``shutdown_wait(seconds)`` is a drop-in replacement for
``time.sleep`` that returns early when shutdown is signalled.

The event is global by design: the LLM call stack crosses many module
boundaries (worker pool → router → backend → HTTP client → retry loop), and
threading a cancellation token through every signature would be invasive and
brittle. A single well-documented global is cleaner than partial propagation.

Call sites:
  - Orchestrator shutdown → ``request_shutdown()``
  - SIGINT handler (safety net) → ``request_shutdown()``
  - Backend retry loops → ``wait_unless_abandoned(backoff)`` instead of ``time.sleep``, floored at the server's
    ``retry_after_seconds(err)`` on a rate limit
  - Backend retry loops → at the top of each iteration, ``if is_cancelled():`` (the call's own cancel,
    ``utils/cancellation.py``) ``note_abandoned(...)`` and return, then ``if is_shutdown_requested():`` stop; the
    same ``note_abandoned`` exit at every other point the call's own cancel is seen (an error, a backoff)

The event is ``clear()``-able via ``reset_shutdown()`` for test isolation;
production code should never reset it.
"""

from __future__ import annotations

import logging
import math
import threading
import time

from maxim.utils.cancellation import is_cancelled, register_stop_hook, reset_unless_stopped

_SHUTDOWN_EVENT = threading.Event()


def request_shutdown() -> None:
    """Signal that in-flight LLM work should abort at the next checkpoint.

    Safe to call from any thread. Idempotent — multiple calls are harmless.
    """
    _SHUTDOWN_EVENT.set()


def is_shutdown_requested() -> bool:
    """Return True if shutdown has been requested.

    Backend retry loops check this at the top of each iteration so they can
    abandon remaining retries immediately.
    """
    return _SHUTDOWN_EVENT.is_set()


def shutdown_wait(seconds: float) -> bool:
    """Sleep up to ``seconds``, returning early if shutdown is requested.

    Drop-in replacement for ``time.sleep(seconds)`` in retry backoffs. The
    event is process-wide, so any caller (orchestrator, signal handler,
    worker) can wake all waiting retry loops at once.

    Returns:
        True if shutdown was requested during the wait, False if the full
        duration elapsed normally. Callers can use the return value to break
        out of retry loops explicitly, though ``is_shutdown_requested()`` at
        the next iteration top is usually sufficient.
    """
    return _SHUTDOWN_EVENT.wait(seconds)


def wait_unless_abandoned(seconds: float) -> bool:
    """Sleep ``seconds`` between retries; True when cut short by a process shutdown OR the call's own cancel (its
    caller abandoned it: a timeout, a worker stop). ``shutdown_wait`` alone woke only on the shutdown, so an abandoned
    call slept out a gateway backoff of up to 20 s under the router's lock (#1902 delta review). Every SDK backend's
    retry loop waits through this one (#2016)."""
    end = time.monotonic() + seconds
    while True:
        if is_cancelled():
            return True
        left = end - time.monotonic()
        if left <= 0:
            return False
        if shutdown_wait(min(0.25, left)):
            return True


def retry_after_seconds(err: BaseException) -> float | None:
    """The server's own backoff from an SDK error's response: ``retry-after-ms`` (milliseconds, which OpenAI-style
    servers send), else ``retry-after`` in seconds. None when absent, not a finite non-negative number, or an
    HTTP-date. Both backends floor their rate-limit backoff at it: their SDK clients retry nothing themselves (#2016),
    so for an SDK error nothing else reads it."""
    headers = getattr(getattr(err, "response", None), "headers", None)
    get = getattr(headers, "get", None)
    if not callable(get):
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        raw = get(name)
        if not raw:
            continue
        try:
            value = float(raw) * scale
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0:
            return value
    return None


def note_abandoned(
    log: logging.Logger, backend: str, where: str, last_err: BaseException | None, req: str = ""
) -> None:
    """Log a call its caller abandoned (its timeout, a worker stop) at INFO: an abandon is not a failure, so it books no
    failed call, no WARNING and no error trace (#2016). A real error seen before it is named by type only (its text can
    carry a URL), so it stays visible without reading as the call's outcome."""
    after = f" after {type(last_err).__name__}" if last_err is not None else ""
    log.info("%s call abandoned by its caller %s%s%s", backend, where, after, f" [req={req}]" if req else "")


def reset_shutdown() -> None:
    """Clear the shutdown event for a fresh sim/session.

    Safe to call at sim boundaries — ``start_simulation_mode`` resets the
    event on entry so successive sims in the same process (REPL, continuous
    runs, test suites) start with a clean slate. Do NOT call this from
    inside an active sim; it would unmask a Ctrl+C mid-run.

    Refused while a process stop is requested (#1438 PR 1c): the request set
    this event, and a reset under it would re-arm backend retries mid-stop.
    """
    reset_unless_stopped(_clear_shutdown_event)


def _clear_shutdown_event() -> None:
    _SHUTDOWN_EVENT.clear()


def _on_stop_requested() -> None:
    request_shutdown()


def _on_stop_cleared() -> None:
    # Runs under the hook lock (clear_stop_request), so it clears the event directly: the public reset_shutdown()
    # takes that lock again and would deadlock.
    _clear_shutdown_event()


# The process stop request (``utils/cancellation.request_stop``, #1438 PR 1b) aborts in-flight backend work through
# this event, and a cleared request re-arms it; ``utils`` never imports ``models``, so the backend registers itself.
# Wrappers, not the functions: they resolve the module globals at call time.
register_stop_hook(_on_stop_requested, _on_stop_cleared)
