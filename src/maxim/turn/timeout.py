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
  again with ``TIMEOUT_RETRY_REASK``).

Not shared: where the count is kept (the AUT's ``state.data["machine_timeout_retries"]``), the logging, the status
line and the sim's unavailable marker (``tool_dispatch._machine_timeout_answer``), the yes/no classification of a
person's reply (``runtime.approval.classify_yes_no``, which the caller passes in), and the resubmit
(``LLMWorker.retry_with_timeout``, worker plumbing). The old names stay importable where they were.

The env warnings LOG on the ``maxim.agents.llm_worker`` logger, the name their records have always had.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from maxim.turn.fallback import LOST_REPLY_REASONING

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

    Returns ``fallback`` if the env var is unset or unparseable.
    Clamps the parsed value to ``[300.0, 1800.0]`` — the floor matches
    the HTTP layer's ``_INFERENCE_PROXY_TIMEOUT_S`` so the agent-level
    safety net cannot be configured below the HTTP layer (which would
    re-introduce the Plan 3.5 stacked-timeout cascade). Operators who
    want a tighter cap should adjust the HTTP layer instead.
    """
    raw = os.environ.get("MAXIM_LLM_CALL_TIMEOUT_S", "").strip()
    if not raw:
        return fallback
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "MAXIM_LLM_CALL_TIMEOUT_S=%r is not a valid float; using fallback %.1fs",
            raw,
            fallback,
        )
        return fallback
    clamped = max(_HTTP_LAYER_TIMEOUT_FLOOR_S, min(value, _LLM_CALL_TIMEOUT_MAX_S))
    if clamped != value:
        if value < _HTTP_LAYER_TIMEOUT_FLOOR_S:
            # Loud warning: operator tried to put the agent-level timeout
            # below the HTTP layer, which would violate the Plan 3.5
            # 'HTTP fires first' contract. Tell them why we ignored it.
            logger.warning(
                "MAXIM_LLM_CALL_TIMEOUT_S=%.1f is below the HTTP layer floor "
                "(%.1fs = _INFERENCE_PROXY_TIMEOUT_S). Clamped to %.1fs to "
                "preserve the 'HTTP fires first' contract from Plan 3.5. To "
                "use a tighter timeout, lower _INFERENCE_PROXY_TIMEOUT_S in "
                "runtime/leader_proxy.py first.",
                value,
                _HTTP_LAYER_TIMEOUT_FLOOR_S,
                clamped,
            )
        else:
            logger.warning(
                "MAXIM_LLM_CALL_TIMEOUT_S=%.1f clamped to %.1f (range %.1f-%.1f)",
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
    "yes" doubles ``timeout_s``; a whole number of minutes 1-10 sets it; anything else (a "no" included; the caller
    handles "no" before this) is no limit, None."""
    new_timeout_s = None
    if answer == "yes":
        new_timeout_s = timeout_s * 2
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
