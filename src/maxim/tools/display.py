"""Display and interaction tools — agent-driven output/input switching.

These tools let the agent adjust what the user sees and request
user input at runtime, within the constraints set by the user's
``--display`` and ``--interactive`` flags.
"""

from __future__ import annotations

import logging
from typing import Any

from maxim.tools.base import Effect, Tool, ToolOutput

logger = logging.getLogger(__name__)


class DisplayModeTool(Tool):
    """Adjust the display verbosity tier at runtime.

    The agent can escalate display (clean → bio → debug) to surface
    important information, but cannot suppress below the user's
    ``--display`` floor.  Escalations are TEMPORARY: the agent loop's
    ``_maybe_auto_revert_display`` tick drops back to the floor after
    ``sim_logger._ESCALATION_HOLD_S`` seconds (time, not turns — a loop
    iteration runs at 2-30Hz, so no turn count exists at the tick point).
    Both the escalate and the revert emit a ``DISPLAY`` record, which the
    console's EVENT seam carries to the web UI as ``kind="display"``.
    """

    name = "display_mode"
    effect = Effect.READ | Effect.ACTUATE
    description = (
        "Adjust what the user sees. Use 'bio' to surface memory and "
        "learning activity when something important is happening. Use "
        "'clean' to return to narrative-only output. Use 'debug' only "
        "when diagnosing issues."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "level": {
                "type": "string",
                "enum": ["clean", "bio", "debug"],
                "description": "Display tier to switch to",
            },
            "reason": {
                "type": "string",
                "description": "Why the display change is needed",
            },
        },
        "required": ["level"],
    }

    def execute(self, level: str = "bio", reason: str = "", **kwargs: Any) -> ToolOutput:
        from maxim.simulation.sim_logger import (
            DisplayTier,
            agent_escalate_display,
            get_display_tier,
        )

        try:
            target = DisplayTier[level.upper()]
        except KeyError:
            return ToolOutput(
                success=False,
                error=f"Invalid display level '{level}'. Use: clean, bio, debug",
            )

        current = get_display_tier()
        applied = agent_escalate_display(target, reason=reason)

        if applied:
            msg = f"Display changed to {level}"
            if reason:
                msg += f" ({reason})"
            logger.info("Agent adjusted display: %s → %s (%s)", current.name, level, reason or "no reason")
            return ToolOutput(success=True, output=msg)
        else:
            return ToolOutput(
                success=False,
                error=f"Cannot set display below user's floor ({current.name.lower()})",
            )


class RequestInteractionTool(Tool):
    """Request user input for an important decision.

    The agent calls this when it encounters a situation where human
    judgment would be valuable.  Fires when ``--interactive true`` or
    when the context is critical (plan approval, safety escalation).

    Set ``critical=true`` for decisions that should prompt even when
    ``--interactive false`` (e.g., plan approval before implementation).

    Nobody to answer (#1944, owner decisions D4/D4b 2026-12-11): with interactive mode OFF the run's handler is a
    ``NonInteractiveHandler`` (or there is none), so no person can answer. A critical request then REFUSES, unless
    the run is approval-exempt (``approval_exempt``, a required constructor keyword: the orchestrator's throwaway sim
    AUT or a sub-simulation, whose bridge source is stamped exempt and has no hardware), where the handler's default
    is used as before. Whenever the answer
    is a default nobody gave, the result says "No one answered; the default was used: ...", never "User responded".
    """

    name = "request_interaction"
    effect = Effect.READ | Effect.ACTUATE | Effect.COMMS
    description = (
        "Request user input for an important decision. Only use when "
        "the decision has significant consequences and the agent is "
        "not confident about the right choice. Set critical=true for "
        "plan approvals or safety-critical decisions."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to ask the user",
            },
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of choices",
            },
            "reason": {
                "type": "string",
                "description": "Why user input is needed",
            },
            "critical": {
                "type": "boolean",
                "description": "If true, prompt even when interactive mode is off (plan approvals, safety decisions)",
            },
        },
        "required": ["question"],
    }

    def __init__(self, prompt_handler: Any = None, *, approval_exempt: bool) -> None:
        # ``approval_exempt`` is required with no default (#1944 D4b): forgetting it is a TypeError, never a silent
        # exemption. Only ``True`` itself counts.
        self._handler = prompt_handler
        self._approval_exempt = approval_exempt is True

    def withdraw_approval_exemption(self) -> None:
        """The loop's own reading wins (#1944): ``loop_setup._build_sim_adapter`` calls this when the run is not
        approval-exempt (its source is not stamped clean and exempt, or hardware stands behind its executor), so a
        registry built ``approval_exempt=True`` cannot keep the exemption the loop withheld. Tightens only: there is
        no way back."""
        self._approval_exempt = False

    def execute(
        self,
        question: str = "",
        options: list[str] | None = None,
        reason: str = "",
        critical: bool = False,
        **kwargs: Any,
    ) -> ToolOutput:
        from maxim.interactive.prompts import PromptRequest, PromptType, answers_nothing, refuses_unanswered
        from maxim.simulation.sim_logger import should_prompt

        context = "plan_approval" if critical else "agent_request"
        if not should_prompt(context):
            return ToolOutput(
                success=True,
                output=(
                    "Interaction disabled — make your best judgment. "
                    "You are operating autonomously; no user was consulted."
                ),
                metadata={"was_prompted": False, "reason": "interactive_mode_off"},
            )
        # The ONE predicate for every exit where no answer came (#1944, owner decisions D4b/A): a critical request
        # with no person to ask, outside an approval-exempt sim, is refused, never answered by a default.
        refuse = refuses_unanswered(critical=critical, approval_exempt=self._approval_exempt)

        prompt_type = PromptType.SINGLE_CHOICE if options else PromptType.FREEFORM
        request = PromptRequest(
            prompt_type=prompt_type,
            question=question,
            options=tuple(options) if options else None,
        )
        if self._handler is not None:
            try:
                response = self._handler.prompt(request)
            except Exception as e:
                logger.warning("Prompt handler failed: %s — falling back to default", e)
            else:
                _count_answer(self, response)
                # Nothing read (end of input, a default) is no answer (round-1 review, Executor 4: a Plain read at
                # end of input used to answer a critical request with "User responded: ").
                if answers_nothing(self._handler) or response.timed_out or _nothing_read(response):
                    return _refused_no_person(question) if refuse else _default_used(response.value, reason="no_answer")
                return ToolOutput(
                    success=True,
                    output=f"User responded: {response.value}",
                    metadata={"was_prompted": True},
                )
        if refuse:  # no handler, or it raised: no answer came (the one refusal exit before any prompt, #1944)
            return _refused_no_person(question)

        # No handler (or it failed): show the question, but nobody can answer it here.
        from maxim.interactive.prompts import NonInteractiveHandler
        from maxim.simulation.sim_logger import display_scene

        display_scene(f"\n  Agent asks: {question}")
        if options:
            for i, opt in enumerate(options, 1):
                display_scene(f"    [{i}] {opt}")
        return _default_used(NonInteractiveHandler().prompt(request).value, reason="no_handler")


def _nothing_read(response: Any) -> bool:
    """Whether the handler read nothing for ``response`` (its ``answer_source`` is DEFAULT, #1944 PR B3)."""
    from maxim.interactive.prompts import AnswerSource

    return getattr(response, "answer_source", None) is AnswerSource.DEFAULT


def _count_answer(tool: RequestInteractionTool, response: Any) -> None:
    """Count ``response`` on the run's evidence when ``tool`` is the run's own ``request_interaction`` (#1944 PR B3;
    ``run_evidence.for_interaction_tool``, by identity). A tool outside a run, or one a caller built or registered,
    counts nothing here; the tool results it returns are the channel stamps' to count."""
    from maxim.simulation.run_evidence import for_interaction_tool

    record = for_interaction_tool(tool)
    if record is not None:
        record.record_answer(tool._handler, response)


def withdraw_approval_exemption(registry: Any) -> None:
    """Withdraw the approval exemption from ``registry``'s ``request_interaction`` tool, if it has one (#1944): the
    loop calls this when its own reading says the run is not approval-exempt. Tightens only."""
    find = getattr(registry, "find", None)
    tool = find("request_interaction") if callable(find) else None
    if isinstance(tool, RequestInteractionTool):
        tool.withdraw_approval_exemption()


def _default_used(value: Any, *, reason: str) -> ToolOutput:
    """A default nobody gave (#1944): worded as such, never "User responded"."""
    shown = value if value not in (None, "", []) else "(none)"
    return ToolOutput(
        success=True,
        output=f"No one answered; the default was used: {shown}",
        metadata={"was_prompted": False, "reason": reason, "was_default": True},
    )


def _refused_no_person(question: str) -> ToolOutput:
    """A critical request nobody can answer, outside a clean sim (#1944 D4b): refused, not answered by default.

    ``success=True`` on purpose, with ``metadata["refused"]`` and the outcome NEUTRAL (``side_effects``'s
    ``outcome_valence``, D53): the tool did its job, which was to say that no one could answer. A ``success=False``
    would book tool pain and a NEGATIVE NAc link for the agent asking a question at the right moment (the executor's
    ``_fail_ran``), and only the executor's own gates may claim a gate refusal kind; a plain success would book a
    POSITIVE link. The text tells the agent not to proceed."""
    logger.warning("request_interaction refused: critical request with no one to answer (%s)", question[:80])
    return ToolOutput(
        success=True,
        output=(
            "Refused: this critical request needs a person's answer, and no one was available to answer it "
            "(interactive mode is off). Do NOT proceed with the action it was asking about."
        ),
        metadata={"was_prompted": False, "refused": True, "reason": "refused_no_person"},
        side_effects={"outcome_valence": "neutral"},
    )


class SetSceneTool(Tool):
    """Set the scene header in the interactive display.

    The agent calls this to describe the current situation — location,
    objective, atmosphere. The header appears between the status bar
    and the agent log, giving the user narrative context at a glance.

    Update the scene whenever the situation changes meaningfully:
    new location, new objective, shift in tone, new encounter.
    """

    name = "set_scene"
    effect = Effect.ACTUATE
    description = (
        "Set the scene header to describe the current situation. Update when location, objective, or context changes."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short scene title (location, encounter name, etc.)",
            },
            "description": {
                "type": "string",
                "description": "One-line description of the current situation or objective",
            },
        },
        "required": ["title"],
    }

    def execute(self, title: str = "", description: str = "", **kwargs: Any) -> ToolOutput:
        from maxim.simulation.sim_logger import get_active_display

        display = get_active_display()
        if display is not None:
            display.set_scene(title=title, description=description)
            return ToolOutput(success=True, output=f"Scene set: {title}")

        return ToolOutput(success=True, output="Scene set (no display active)")
