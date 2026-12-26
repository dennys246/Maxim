"""The LLM call timeout and its retry, moved out of ``agents/llm_worker.py``, ``runtime/tool_dispatch.py``,
``runtime/loop_intake.py`` and ``runtime/loop_controller.py`` (B2 #1352) so both loops run the router call under the
same timeout and answer a timed-out call the same way (wire W2). Shared here, as values and pure functions over the
caller's state:

- the agent-level call timeout (``DEFAULT_LLM_CALL_TIMEOUT_S``, ``MAXIM_LLM_CALL_TIMEOUT_S`` clamped by
  ``read_llm_call_timeout_env``);
- the timed-out turn's prompt and the action that carries it (``timeout_retry_message``, ``timeout_retry_action``,
  reasoning ``TIMEOUT_REASONING``);
- the machine's own answer to that prompt when nobody else can answer: "yes" ``MACHINE_TIMEOUT_RETRIES`` times in a
  row, then "no" with the exhausted detail handed to an injected ``report_exhausted`` (``machine_answer``), and the
  rule that resets its count (``after_llm_turn``);
- what an answer to the prompt decides (``timeout_retry_decision``: decline, retry with ``new_time_limit``, or ask
  again with ``TIMEOUT_RETRY_REASK``);
- the timed router call itself (``TimedCaller.call_with_timeout``, out of ``LLMWorker._call_llm_with_timeout``): the
  call on a daemon thread of its own (``start_call_thread``, #1902), the cancel Event bound before the context copy
  and set before ``future.cancel()`` (Plan 3.5 R4), the copy under the caller's role (#1227), the 0.5 s stop poll,
  the ``allowed_s`` stamp the stall detector reads, and ``TIMED_OUT``.

Not shared: where the count is kept (the AUT's ``state.data["machine_timeout_retries"]``), the logging, the status
line and the sim's unavailable marker (``tool_dispatch._machine_timeout_answer``), the yes/no classification of a
person's reply (``runtime.approval.classify_yes_no``, which the caller passes in), and the resubmit
(``LLMWorker.retry_with_timeout``, worker plumbing). Of the timed call, the caller keeps its stop gate (the AUT's
``_calls_open``), its in-flight registry (``track_cancel`` / ``untrack_cancel``; ``LLMWorker.stop`` sets every
registered Event), the logging of a failed or timed-out call, and the reply it makes of ``TIMED_OUT`` (the AUT's
``{"_timeout": True, "_timeout_s": <the timeout the call ran under>}``, a retry's override included, D9). The loop glue around the timeout retry (the AUT's
``LoopController.handle_timeout_retry``: stash the pending retry, decide, re-ask or resubmit) is loop control each
loop writes; it calls the functions here. The old names stay importable where they were.

The env warnings LOG on the ``maxim.agents.llm_worker`` logger, the name their records have always had.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import itertools
import logging
import math
import os
import threading
from collections.abc import Callable
from typing import Any, Final

from maxim.turn.fallback import LOST_REPLY_REASONING
from maxim.utils.call_identity import CallRole, role_scope
from maxim.utils.cancellation import (
    mark_abandons_on_stop,
    reset_abandons_on_stop,
    reset_cancel_event,
    set_cancel_event,
    stop_event_registered,
)

logger = logging.getLogger("maxim.agents.llm_worker")

# Plan 3.5 R2 — agent-level LLM call timeout
#
# The agent-level timeout is a STRICT safety net above the HTTP-layer
# timeout in ``utils/http.py`` / ``runtime/leader_proxy.py`` (300s via
# ``_INFERENCE_PROXY_TIMEOUT_S``). Under normal operation the HTTP layer
# fires first with a typed ``HTTPTimeout`` → ``BackendTimeout`` → router
# records the attempt and releases ``_inference_lock`` cleanly. The
# agent-level timeout only fires if the HTTP layer is wedged (deadlock,
# stuck thread, genuine bug) — when it fires, it's a LOUD bug signal.
#
# The pre-Plan-3.5 default was 60s, a mesh-era value that was smaller
# than the HTTP layer's read timeout. That inverted ordering meant the
# agent-level timeout fired routinely on normal 14B inference (63-64s
# observed with Qwen-14B through Cloudflare), abandoning the in-flight
# call via ``future.cancel()`` which only sets a flag and does NOT stop
# the running thread. The orphan kept ``_inference_lock`` held until
# the underlying HTTP call eventually errored, blocking every
# subsequent request and stacking 60s timeouts back-to-back.
#
# The new default (300s) is strictly larger than the HTTP layer's
# timeout so the HTTP layer always errors first. Override via
# ``MAXIM_LLM_CALL_TIMEOUT_S`` for edge cases (clamped 10s-1800s).

DEFAULT_LLM_CALL_TIMEOUT_S: float = 300.0

# Plan 3.5 R6 review (architecture lens 2a): the agent-level safety net
# is meaningful ONLY if it is strictly larger than the HTTP layer's
# inference timeout. The HTTP layer's authoritative timeout is
# ``runtime.leader_proxy._INFERENCE_PROXY_TIMEOUT_S`` (300s). If an
# operator overrides the agent-level value below this floor, the
# agent-level timeout fires first and we re-introduce the orphan-thread
# behavior Plan 3.5 was designed to eliminate. The clamp floor is set
# to match _INFERENCE_PROXY_TIMEOUT_S so the contract cannot be
# violated silently — and we log a loud WARN if a parsed value is
# clamped up so operators see why their override didn't take effect.
_HTTP_LAYER_TIMEOUT_FLOOR_S: float = 300.0
_LLM_CALL_TIMEOUT_MAX_S: float = 1800.0


def read_llm_call_timeout_env(fallback: float = DEFAULT_LLM_CALL_TIMEOUT_S) -> float:
    """Read ``MAXIM_LLM_CALL_TIMEOUT_S`` with clamping to a sane range.

    Uses ``fallback`` if the env var is unset, blank or unparseable (``nan`` included). Clamps the result, the
    fallback too, to ``[300.0, 1800.0]`` — the floor matches
    the HTTP layer's ``_INFERENCE_PROXY_TIMEOUT_S`` so the agent-level
    safety net cannot be configured below the HTTP layer (which would
    re-introduce the Plan 3.5 stacked-timeout cascade). Operators who
    want a tighter cap should adjust the HTTP layer instead.

    D9 (B2 #1352): ``nan`` used to pass the parse and come out of the clamp as 300 under a "clamped" warning, and a
    blank or bad value returned the caller's fallback unclamped, so a fallback below the floor broke the contract.
    """
    raw = os.environ.get("MAXIM_LLM_CALL_TIMEOUT_S", "").strip()
    value, source = fallback, "fallback"
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = math.nan
        if math.isnan(parsed):
            logger.warning(
                "MAXIM_LLM_CALL_TIMEOUT_S=%r is not a valid float; using fallback %.1fs",
                raw,
                fallback,
            )
        else:
            value, source = parsed, "MAXIM_LLM_CALL_TIMEOUT_S"
    clamped = max(_HTTP_LAYER_TIMEOUT_FLOOR_S, min(value, _LLM_CALL_TIMEOUT_MAX_S))
    if clamped != value:
        if value < _HTTP_LAYER_TIMEOUT_FLOOR_S:
            # Loud warning: operator tried to put the agent-level timeout
            # below the HTTP layer, which would violate the Plan 3.5
            # 'HTTP fires first' contract. Tell them why we ignored it.
            logger.warning(
                "%s=%.1f is below the HTTP layer floor "
                "(%.1fs = _INFERENCE_PROXY_TIMEOUT_S). Clamped to %.1fs to "
                "preserve the 'HTTP fires first' contract from Plan 3.5. To "
                "use a tighter timeout, lower _INFERENCE_PROXY_TIMEOUT_S in "
                "runtime/leader_proxy.py first.",
                source,
                value,
                _HTTP_LAYER_TIMEOUT_FLOOR_S,
                clamped,
            )
        else:
            logger.warning(
                "%s=%.1f clamped to %.1f (range %.1f-%.1f)",
                source,
                value,
                clamped,
                _HTTP_LAYER_TIMEOUT_FLOOR_S,
                _LLM_CALL_TIMEOUT_MAX_S,
            )
    return clamped


# How many times in a row the loop answers its own timeout-retry prompt "yes" before it answers "no" (owner decision
# 2026-11-21). The count is the caller's (the AUT keeps it in ``state.data["machine_timeout_retries"]``); any LLM turn
# that is not a failed one resets it (``after_llm_turn``). Read by ``machine_answer``.
MACHINE_TIMEOUT_RETRIES = 2

#: The reasoning of the proposal a timed-out call becomes (the timeout-retry prompt).
TIMEOUT_REASONING = "llm_timeout"

#: The reasonings of a failed LLM turn: a timeout, or a reply nobody could use (the fallback text's).
FAILED_TURN_REASONINGS: tuple[str, ...] = (TIMEOUT_REASONING, LOST_REPLY_REASONING)

#: The re-ask when an answer to the timeout-retry prompt is none of yes, no or 1-10 minutes.
TIMEOUT_RETRY_REASK = (
    "Try again with more time? Type 'yes' to double the time limit, a number of minutes (1-10), or 'no'."
)

#: ``timeout_retry_decision``'s verdicts.
DECLINE = "decline"
RETRY = "retry"
REASK = "reask"


def timeout_retry_message(triggering_input: str | None, timeout_s: float) -> str:
    """The timeout-retry prompt (moved out of ``LLMWorker._process_request``, rule T for #1185). It offers only the
    answers ``timeout_retry_decision`` reads (owner decision C): yes, minutes 1-10, or no."""
    question = (triggering_input or "your request")[:50]
    return (
        f"I ran out of time processing '{question}' "
        f"(took longer than {int(timeout_s)}s). "
        f"Would you like me to try again with more time? "
        f"Type 'yes' to double my time limit, a number of minutes "
        f"from 1 to 10 (e.g. '2'), or 'no'."
    )


def timeout_retry_action(triggering_input: str | None, timeout_s: float, original_request: Any) -> dict[str, Any]:
    """The action a timed-out call becomes: ``respond`` with the timeout-retry prompt, marked ``_timeout_retry`` and
    carrying the request to resubmit and the limit it ran under (the proposal's reasoning is ``TIMEOUT_REASONING``)."""
    return {
        "tool_name": "respond",
        "params": {"message": timeout_retry_message(triggering_input, timeout_s)},
        "_timeout_retry": True,
        "_original_request": original_request,
        "_timeout_s": timeout_s,
    }


def machine_answer(retries: int, *, report_exhausted: Callable[[str], Any]) -> tuple[str, int]:
    """The loop's own answer to a timeout-retry prompt nobody else can answer, and the machine-retry count after it:
    ``("yes", retries + 1)`` while fewer than ``MACHINE_TIMEOUT_RETRIES`` machine retries have run in a row, else
    ``("no", retries)`` after handing ``report_exhausted`` the detail (the turn fails visibly). The "no" does not reset
    the count: the LLM is taken as still wedged, so the next request's first timeout is declined at once, until a turn
    the LLM answers resets it (``after_llm_turn``)."""
    if retries < MACHINE_TIMEOUT_RETRIES:
        return "yes", retries + 1
    report_exhausted(
        f"the LLM timed out {retries + 1} times in a row; the loop stopped retrying (it answered its own prompt)"
    )
    return "no", retries


def after_llm_turn(reasoning: str, consecutive_failures: int) -> tuple[int, bool]:
    """One LLM turn's effect on the consecutive-LLM-failure count (the stall detector's liveness signal) and on the
    machine's timeout-retry count (#1185, owner decision 2026-11-21): ``(failures, reset_machine_retries)``. A timeout
    or a lost reply (``FAILED_TURN_REASONINGS``) is a failed turn: it counts, and the machine count stands. Any other
    turn is the LLM answering: both counts reset."""
    if reasoning in FAILED_TURN_REASONINGS:
        return consecutive_failures + 1, False
    return 0, True


def new_time_limit(answer: str | None, response: str, timeout_s: float) -> float | None:
    """The time limit an answer to the timeout-retry prompt sets (#1185, owner decision C): ``answer`` is the
    yes/no classification of the reply (``approval.classify_yes_no``), ``response`` the reply lowered and stripped.
    "yes" doubles ``timeout_s``, capped at ``_LLM_CALL_TIMEOUT_MAX_S`` (owner decision 2026-12-24, D9: once a retry
    reports the limit it ran under, repeated "yes" would otherwise grow it without bound); a whole number of
    minutes 1-10 sets it; anything else (a "no" included; the caller handles "no" before this) is no limit, None."""
    new_timeout_s = None
    if answer == "yes":
        new_timeout_s = min(timeout_s * 2, _LLM_CALL_TIMEOUT_MAX_S)
    else:
        try:
            minutes = int(response)
            if 1 <= minutes <= 10:
                new_timeout_s = minutes * 60
        except ValueError:
            pass
    return new_timeout_s


def timeout_retry_decision(answer: str | None, response: str, timeout_s: float) -> tuple[str, float | None]:
    """What an answer to the timeout-retry prompt decides (#1185, owner decision C): ``(DECLINE, None)`` for "no",
    ``(RETRY, new_limit)`` when it sets a limit (``new_time_limit``), else ``(REASK, None)``: not an answer, the
    retry stays pending and ``TIMEOUT_RETRY_REASK`` is asked."""
    if answer == "no":
        return DECLINE, None
    new_timeout_s = new_time_limit(answer, response, timeout_s)
    if new_timeout_s is None:
        return REASK, None
    return RETRY, new_timeout_s


# ── The timed router call (moved out of ``LLMWorker._call_llm_with_timeout`` / ``llm_worker._start_call_thread``) ──

_call_thread_ids = itertools.count()


def start_call_thread(fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
    """Run ``fn(*args, **kwargs)`` on a thread of its own and return its Future.

    A daemon thread, never a ``ThreadPoolExecutor`` worker: ``concurrent.futures`` joins every executor worker at
    interpreter exit, daemon or not, so a call this worker had already abandoned (a stop, its own timeout) and whose
    backend was still blocked held the process until the backend returned: a robot killed at its 20 s grace (#1902).
    An abandoned call still unwinds through its cancel event (``utils/http.py`` ends its read); a backend that never
    checks one (an in-process model) no longer keeps the process alive past its stop. Same shape as the router's
    abandonable helper (``LLMRouter._complete_text_abandonable``)."""
    future: concurrent.futures.Future[Any] = concurrent.futures.Future()

    def _run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            result = fn(*args, **kwargs)
        except BaseException as e:  # re-raised to the waiter by future.result(), as the executor did
            future.set_exception(e)
        else:
            future.set_result(result)

    threading.Thread(target=_run, name=f"LLMCall_{next(_call_thread_ids)}", daemon=True).start()
    return future


class _TimedOut:
    """The type of ``TIMED_OUT``: what ``call_with_timeout`` returns when the call outlived its allowance."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "TIMED_OUT"


#: ``TimedCaller.call_with_timeout``'s answer when the call outlived ``timeout_s`` (a stop returns None instead). The caller
#: turns it into its own timed-out reply (the AUT's ``{"_timeout": True, "_timeout_s": ...}``, which becomes the
#: timeout-retry prompt, ``timeout_retry_action``).
TIMED_OUT: Final = _TimedOut()

_POLL_INTERVAL_S = 0.5


class TimedCaller:
    """Runs a router call under the agent-level timeout, for one caller (the AUT's ``LLMWorker``; the bare-LLM floor
    arm's loop in PR 2). A class rather than a function because the call's identity copy must be taken under
    ``role_scope(self._role)`` and ``.run`` once in the same def (``scripts/lint_request_identity.py``, #1227): the
    role is fixed and type-checked at construction, never passed per call.

    ``stop_event``: the caller's stop; a set event abandons the call at the next 0.5 s poll. The Event OBJECT is bound
    at construction: replacing the caller's attribute later is not seen. Each call registers it with the process stop
    for its lifetime (``utils/cancellation.py::stop_event_registered``; ref-counted, so a caller that registered it
    already, as ``LLMWorker.start`` does, is unaffected), because the call is marked as abandoning on that stop itself:
    an unregistered event would leave a process stop waiting out ``timeout_s``. ``track_cancel`` /
    ``untrack_cancel`` register each call's cancel Event with the caller for the call's lifetime, so the caller's own
    stop can abandon every call in flight at once (``LLMWorker.stop``, #1902).

    Runtime-ephemeral (never persisted or sent over a wire).
    """

    __slots__ = ("_role", "_stop_event", "_track_cancel", "_untrack_cancel")

    def __init__(
        self,
        *,
        role: CallRole,
        stop_event: threading.Event,
        track_cancel: Callable[[threading.Event], Any],
        untrack_cancel: Callable[[threading.Event], Any],
    ) -> None:
        if not isinstance(role, CallRole):
            raise TypeError(f"TimedCaller: role= must be a CallRole, got {role!r} (#1227)")
        self._role = role
        self._stop_event = stop_event
        self._track_cancel = track_cancel
        self._untrack_cancel = untrack_cancel

    def call_with_timeout(
        self,
        fn: Callable[..., Any],
        *args: Any,
        timeout_s: float,
        request_context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run ``fn`` as :meth:`_timed_call` does, with the stop event registered with the process stop for the call
        (an already-requested stop sets it now, and no request is sent). A cleared process stop leaves the event set
        (``clear_stop_request`` never clears events): a caller with no ``start()`` of its own clears it itself."""
        with stop_event_registered(self._stop_event):
            if self._stop_event.is_set():  # a stop already requested: no request is sent (delta round 3)
                return None
            return self._timed_call(fn, *args, timeout_s=timeout_s, request_context=request_context, **kwargs)

    def _timed_call(
        self,
        fn: Callable[..., Any],
        *args: Any,
        timeout_s: float,
        request_context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run the router call ``fn(*args, request_context=..., **kwargs)`` on its own daemon thread (#1902) and wait
        at most ``timeout_s`` for it, polling the stop event every 0.5 s. Returns the call's result, ``TIMED_OUT``,
        or None after a stop or a cancelled future. Exceptions the call raises reach the caller (after the cleanup
        below).

        Plan 3.5 R4: a cancellation Event is bound in the current context BEFORE the context is copied for the call
        thread, so the call's next checkpoint sees it; on a stop or the timeout the Event is set BEFORE
        ``future.cancel()`` (which only sets a flag), so the orphan raises ``BackendDown`` and unwinds
        ``router._inference_lock`` cleanly instead of holding it until its HTTP call errors (the 125 s
        stacked-timeout cascade trace2 exposed).

        #1227: the call's identity is the BOUND one; the copy is taken under ``role_scope(self._role)``, so the one
        dispatch it carries claims the caller's role. The call is marked as abandoning on the process stop itself
        (``mark_abandons_on_stop``, #1438 PR 1b), so the router runs it inline rather than abandoning it again.

        ``timeout_s`` is stamped on a dict ``request_context`` as ``allowed_s``, so the in-flight registry, and the
        simulation stall detector reading it, judge a non-streaming call by the time IT was given (a timeout-retry's
        doubled allowance included)."""
        # Plan 3.5 R4: bind a cancellation Event in the current context
        # BEFORE capturing the context for the worker thread. The Event
        # is shared by reference — mutations in this thread are visible
        # in the worker thread on its next checkpoint check.
        cancel_event = threading.Event()
        cancel_token = set_cancel_event(cancel_event)
        self._track_cancel(cancel_event)
        try:
            # This caller abandons its own call when the process stop is requested (its stop event is registered
            # with it for the call, ``call_with_timeout``; #1438 PR 1b), so the router runs the call inline rather than abandoning it a second time. Set
            # inside the try, so the finally always resets it: a leaked marker would exempt this thread's later
            # direct router calls from the stop's abandon.
            abandons_token = mark_abandons_on_stop()
            # copy_context() snapshots the current context (including the
            # cancellation binding we just set). ctx.run(worker_fn, *args)
            # executes worker_fn inside that captured context in the
            # worker thread. Without this wrapper, ContextVars don't
            # propagate across ThreadPoolExecutor boundaries — see the
            # regression test in tests/unit/test_cancellation.py.
            with role_scope(self._role):  # the ONE dispatch this copy carries claims the caller's role (#1227)
                ctx = contextvars.copy_context()
            # The time this call is allowed, stamped for the in-flight registry so the simulation stall detector
            # judges a non-streaming call by the time IT was given (a timeout-retry's doubled allowance included).
            if isinstance(request_context, dict):
                request_context = {**request_context, "allowed_s": timeout_s}
            future = start_call_thread(ctx.run, fn, *args, request_context=request_context, **kwargs)
            # Wait with timeout, checking stop_event periodically
            timeout_remaining = timeout_s
            while timeout_remaining > 0:
                if self._stop_event.is_set():
                    # Signal the orphan to unwind, then drop the future.
                    cancel_event.set()
                    future.cancel()
                    return None
                try:
                    return future.result(timeout=min(_POLL_INTERVAL_S, timeout_remaining))
                except concurrent.futures.TimeoutError:
                    timeout_remaining -= _POLL_INTERVAL_S
                    continue
            # Plan 3.5 R4: set the cancellation Event BEFORE future.cancel().
            # The orphan thread's next checkpoint check (inside the backend)
            # will see is_cancelled() → True and raise BackendDown, which
            # unwinds router._inference_lock cleanly via the with-block.
            cancel_event.set()
            future.cancel()
            # Each call has its own thread (#1902), so an orphan wedged before its next checkpoint never queues the
            # next call behind it; the cancellation Event is what unwinds it.
            return TIMED_OUT
        except concurrent.futures.CancelledError:
            return None
        finally:
            # Always restore the prior cancellation binding to avoid
            # leaking this request's Event into any later context.
            reset_cancel_event(cancel_token)
            self._untrack_cancel(cancel_event)
            reset_abandons_on_stop(abandons_token)
