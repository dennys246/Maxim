"""The LLM call timeout and its retry, moved out of ``agents/llm_worker.py``, ``runtime/tool_dispatch.py`` and
``runtime/loop_controller.py`` (B2 #1352) so both loops run the router call under the same timeout and retry
(wire W2): the agent-level call timeout (``DEFAULT_LLM_CALL_TIMEOUT_S``, ``MAXIM_LLM_CALL_TIMEOUT_S`` clamped by
``read_llm_call_timeout_env``), how many times in a row the loop answers its own timeout-retry prompt "yes"
(``MACHINE_TIMEOUT_RETRIES``), and the new time limit an answer to that prompt sets (``new_time_limit``). The old
names stay importable where they were.

The env warnings LOG on the ``maxim.agents.llm_worker`` logger, the name their records have always had.
"""

from __future__ import annotations

import logging
import os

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
# 2026-11-21). The count is ``state.data["machine_timeout_retries"]``; any LLM turn that is not a timeout resets it
# (``loop_intake.note_llm_turn``). Read by ``tool_dispatch._machine_timeout_answer``.
MACHINE_TIMEOUT_RETRIES = 2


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
