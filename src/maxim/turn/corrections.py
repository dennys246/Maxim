"""The corrections a retry carries after the model's own mistake, moved out of ``agents/prompt_builder.py`` (B2 #1352,
owner decision D8) so every loop that requeues a planning turn renders the same text.

- ``PLANNING_CORRECTIONS``: the reasons that carry a correction, and its text (``build_planning_correction``);
- ``build_followup_retry_correction``: the "=== Correction ===" section of a follow-up retry, with #935's echo of the
  rejected tool names (``_echoes_rejected_names``, ``_recent_failed_tool_names``);
- ``build_failed_tools_section``: the "=== Tools You've Hallucinated ===" section of a full prompt.

Who reads them today: only a loop that opts into planning liveness records a correction or a rejected name
(``LLMWorker.requeue_request``), and only the sim narrator opts in (pinned by
``test_narrator_agent_tools_1592.py::test_only_the_sim_narrator_opts_into_planning_liveness``); the opt-in
``MAXIM_TOOL_FAILURE_HINTS`` list reaches every request. The AUT gets no planning correction, so the
``unregistered_tool_proposed`` text still speaks to the narrator ("the agent under test's actions").

Recording a reason on a request stays worker plumbing (``LLMWorker._add_planning_correction`` /
``_add_failed_tool_feedback``: append if new, gated on ``PLANNING_CORRECTIONS``). The old names stay importable from
``agents/prompt_builder.py``.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Protocol


class CorrectionRequest(Protocol):
    """What the corrections read on a request (``agents.llm_types.LLMRequest`` satisfies it)."""

    available_tools: Collection[str]
    failed_tools: list[str]
    planning_corrections: list[str]


def build_failed_tools_section(request: CorrectionRequest) -> str:
    """EXPERIMENTAL — pretrained-LLM hallucination mitigation.

    Surfaces tool names the agent has previously tried to call that don't
    exist in its registry. Phrased as an observation (not a command) to
    reduce negative-instruction backfire on smaller models.

    Returns "" when ``request.failed_tools`` is empty so the budgeter sees
    no section; this function does no gating of its own — empty list IS the
    off switch. The list has two producers (see ``LLMRequest.failed_tools``):
    D13's retry (the narrator only) and the opt-in ``MAXIM_TOOL_FAILURE_HINTS``.

    NOTE: this is a crutch for pretrained LLM training-prior hallucination.
    Disable for grounded-language acquisition experiments — see
    docs/plans/grounded_language_acquisition.md (Phase 0/1 must
    NOT use this hint; the substrate should learn tool availability from
    outcomes, not be told).
    """
    names = ", ".join(repr(n) for n in _recent_failed_tool_names(request))
    if not names or not _echoes_rejected_names(request):
        return ""
    return (
        "=== Tools You've Hallucinated ===\n"
        f"Note: you previously called {names} and they don't exist for you. "
        "Use only the tools listed under '=== Available Tools ===' above." + _sense_tools_hint(request)
    )


_MAX_ECHOED_TOOL_NAME = 64

# The correction a retry carries after the model's OWN mistake (narrator reliability, 2026-10-02): D13 retries were
# byte-identical, and a weak model at a fixed temperature repeated the same wrong answer (0 recoveries in the
# data). Reasons that are not the model's fault (a stale or failed job, a transport error) get none. `{own}` is
# the agent's own tools.
PLANNING_CORRECTIONS = {
    "proposal_without_action": "Your last answer called no tool. Every answer must call exactly one of your tools: {own}.",
    "proposal_not_ready_to_act": (
        "Your last answer set ready_to_act to false. You cannot keep thinking here: act now with one of your "
        "tools: {own}."
    ),
    "proposal_completed_without_action": (
        "Your last answer said the goal is achieved but called no tool. Every answer calls one of your tools: {own}."
    ),
    "fallback_proposal_dropped": (
        "Your last answer could not be read. Reply with ONLY one JSON object in the response format above, naming "
        "one of your tools: {own}."
    ),
    # #1592: the narrator proposed a tool it lacks, in the Exp 63b smoke the AUT's, read from its checkpoint. Only a
    # planning-liveness loop records a correction, and only the sim narrator opts in (pinned by
    # test_narrator_agent_tools_1592.py), so "the agent under test" is always its reader's agent. The claim is
    # conditional ("not in your list"): the narrator's own tools appear in its results and checkpoints too. It names
    # no rejected tool, which a retry for this reason no longer echoes either (``_echoes_rejected_names``).
    "unregistered_tool_proposed": (
        "Your last answer called a tool that is not in your list. A tool you read about that is not in your list, "
        "such as one in the agent under test's actions, is the agent's, and you cannot call it. Call one of your "
        "tools: {own}."
    ),
}


def _echoes_rejected_names(request: CorrectionRequest) -> bool:
    """Whether a retry repeats the rejected tool names (#935's echo). Not after the narrator proposed a tool it lacks
    (#1592, owner decision 2026-11-05): even labelled, a name primed mistral-7b, and that retry's correction says what
    went wrong without one. The opt-in ``MAXIM_TOOL_FAILURE_HINTS`` list keeps the echo for every other request."""
    return "unregistered_tool_proposed" not in request.planning_corrections


def build_planning_correction(request: CorrectionRequest) -> str:
    """The latest planning correction for this retry, or "" (see ``PLANNING_CORRECTIONS``)."""
    reasons = [r for r in request.planning_corrections if r in PLANNING_CORRECTIONS]
    if not reasons:
        return ""
    own = ", ".join(repr(n) for n in sorted(request.available_tools)) or "the tools listed above"
    return PLANNING_CORRECTIONS[reasons[-1]].format(own=own)


def _recent_failed_tool_names(request: CorrectionRequest) -> list[str]:
    """The 5 most recent distinct rejected tool names, oldest first.

    A rejected name is model output (possibly induced by framed tool output, #823) echoed into a trusted
    section, so each is cut to 64 characters.
    """
    seen: set[str] = set()
    uniq: list[str] = []
    for name in reversed(request.failed_tools):
        if name in seen:
            continue
        seen.add(name)
        uniq.append(name[:_MAX_ECHOED_TOOL_NAME])
        if len(uniq) >= 5:
            break
    uniq.reverse()
    return uniq


def _sense_tools_hint(request: CorrectionRequest) -> str:
    """Point at 'sense_tools' only for an agent that has it (#935: the narrator does not)."""
    if "sense_tools" not in request.available_tools:
        return ""
    return " If you need a capability not listed, call 'sense_tools' to discover what's actually available."


def build_followup_retry_correction(request: CorrectionRequest) -> str:
    """The correction a follow-up RETRY carries after its tool was rejected (#935, D13's retry rule).

    A weak model echoes a tool name from the result it just read (the narrator called the AUT's 'sense_tools')
    and, without this, every retry was byte-identical until the planning-liveness budget aborted the run. The
    correction is retry-only (owner decision 2026-09-30): "" when nothing was rejected. (Since #1042 a "choose
    your next tool" follow-up lists the agent's own tools on its first attempt too; see
    ``build_own_tools_section``.) Retry-only holds
    with ``MAXIM_TOOL_FAILURE_HINTS`` off (the default); with it on, the session-long list reaches every
    new request, so a first follow-up attempt carries the correction too — that knob's stated purpose.
    """
    names = ", ".join(repr(n) for n in _recent_failed_tool_names(request)) if _echoes_rejected_names(request) else ""
    planning = build_planning_correction(request)
    if not names and not planning:
        return ""
    lines = ["=== Correction ==="]
    if names:
        own = ", ".join(repr(n) for n in sorted(request.available_tools))
        # A planning correction ends with the agent's own tools (every ``PLANNING_CORRECTIONS`` value has ``{own}``),
        # so they are listed once, and last: the last tool names the model reads are its own (#1592).
        choose = f" Your tools are: {own}. Choose one of these." if own and not planning else ""
        lines.append(f"You called {names}, which you do not have." + choose + _sense_tools_hint(request))
    if planning:
        lines.append(planning)
    return "\n".join(lines)
