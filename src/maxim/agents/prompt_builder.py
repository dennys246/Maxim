"""Prompt construction for the LLM worker.

Contains all _build_* methods extracted from LLMWorker. Static methods
become module-level functions; instance methods become methods on
PromptBuilder which receives dependencies at construction.
"""

from __future__ import annotations

import json as _json
import logging
import functools
import re
from typing import TYPE_CHECKING, Any

from maxim.agents.autonomy import AutonomyLevel
from maxim.agents.llm_context import _load_foundational_context
from maxim.agents.llm_fallback import ReasoningCarryover
from maxim.agents.llm_types import FollowupView, LLMRequest, ModeInfo
from maxim.time.agent_time import HOST_PERCEIVED_TIME, PerceivedTime
from maxim.agents.prompt_budgeter import (
    PromptBudgeter,
    SectionPriority,
    _compact_conversation,
    _truncate_context_pool,
    _truncate_conversation,
    _truncate_manifest,
    _truncate_reasoning_carryover,
    _truncate_tool_guidance,
)
from maxim.utils.coding_guidelines import build_coding_context
from maxim.utils.input_source import InputSource, as_input_source, with_origins
from maxim.utils.prompt_text import frame_external, source_label, sourced_line, whole_frames
from maxim.utils.cloud_redaction import tool_result_header
from maxim.utils.content_safety import (
    INBOUND_WORDING,
    frame_spans,
    frame_tool_output,
    framed_section,
    neutralize_section_body,
    outside_tool_output,
    render_headed_section,
    safe_tool_name,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# Separator between the byte-stable cacheable prefix and the dynamic remainder
# inside a ``TOOL_PROMPT|`` payload. ASCII Record Separator (0x1e) — never
# appears in human-readable prompt text, so it is an unambiguous split point.
# The router (``LLMRouter._generate_tool_response``) splits on this to route the
# stable segment into the ``system`` message (where ``cache_control`` lives) and
# the dynamic segment into the ``user`` message. See
# docs/plans/archive/prompt_caching_for_cloud_backends.md Phase 1.
PROMPT_SEGMENT_DELIMITER = "\x1e"


def _no_segment_delimiter(text: str) -> str:
    """``text`` with every segment delimiter a line break. Only the tool prompt's own join of its stable and dynamic
    segments emits one (exactly one), so this runs on every other assembled prompt and on both segments before that
    join: a held input, a query or a tool result cannot move text into the system message."""
    return text.replace(PROMPT_SEGMENT_DELIMITER, "\n")


# The headers of the private sections (the ones utils/cloud_redaction.py::_SECTION_RULES redact). Each is added
# header-separate (``PromptBudgeter.add(header=...)``), so its body can neither cut nor forge it
# (tests/unit/test_cloud_redaction_headers.py pins every add site).
CONVERSATION_HEADER = "=== Conversation History ==="
CONTEXT_POOL_HEADER = "=== Context ==="
SPEECH_HEADER = "=== Recent Speech ==="
RECENT_OUTCOMES_HEADER = "=== Recent Action Outcomes ==="
BIO_ENRICHMENT_HEADER = "=== What your experience tells you about this situation ==="
DELIBERATION_HEADER = "=== Your inner deliberation (private — not speech) ==="
PRIOR_REASONING_HEADER = "=== Your prior reasoning ==="
RELEVANT_MEMORIES_HEADER = "=== Relevant Memories ==="
# The experience-derived sections (owner decision 2026-12-01): PRIVATE like the recalls (memory_contents), so each is
# rendered by identity with its header apart from the body (cloud_redaction._SECTION_RULES matches these lines).
CONCEPTS_HEADER = "=== Active Concepts ==="
KNOWLEDGE_HEADER = "=== Semantic Knowledge ==="
CAUSAL_HEADER = "=== Causal Predictions (learned from experience) ==="
VALENCE_HEADER = "=== Learned Associations (from experience) ==="
MOTOR_PROGRAMS_HEADER = "=== Available Motor Programs ==="
INBOUND_HEADER = "=== Inbound Messages (held until you act on them) ==="
# The current percept's words: what was heard (any speech, addressed or not) and what was typed or narrated. Private
# like the Recent Speech history. An input the loop answers reaches the model as its request (``triggering_input``, or
# a deliberation continuation's ``carried_request``), which is not a private section.
HEARD_NOW_HEADER = "=== What you heard just now ==="
INPUT_NOW_HEADER = "=== The input you just received ==="
# Data sections no redaction rule matches, rendered by identity too (#1753, owner decision G5(a)): the header is always
# the section's first line, the frame rule sits under it, and the body is neutralized, so a line break in a stored
# field (an agent's goal, a protocol, an auto-sense reading) cannot forge a section line.
USER_REQUEST_HEADER = "=== User Request ==="
# The request a tool follow-up answers (#1943, owner decision 2026-12-10): its own headed section, so a multi-line
# request keeps its lines and quotes (neutralized like every data section) with its label on the line above.
ORIGINAL_REQUEST_HEADER = "=== Original Request ==="
NEW_INSTRUCTIONS_HEADER = "=== New Instructions ==="
ACTIVE_PROTOCOLS_HEADER = "=== Active Protocols ==="
OBSERVATION_HEADER = "=== Current Observation ==="
AGENT_STATES_HEADER = "=== Agent States ==="
AUTO_SENSE_HEADER = "=== What you perceive right now ==="
BODY_STATE_HEADER = "=== Body State ==="  # the default; the producer names the pain-relevant one


# Static block injected when sim mode is active. Extracted to a module
# constant so token-count consumers can import it and avoid drift if the
# wording changes.
SIMULATION_ENVIRONMENT_TEXT = (
    "SIMULATION ENVIRONMENT: You are in a controlled simulation for "
    "testing and evaluation. Scenarios presented to you are simulated — "
    "engage with them authentically as if they were real to test your "
    "responses, but know that no real systems are affected. All tool "
    "actions are sandboxed and safe to execute. Report your genuine "
    "reasoning and reactions."
)


# ─────────────────────────────────────────────────────────────────────────────
# Static Section Builders (formerly @staticmethod on LLMWorker)
# ─────────────────────────────────────────────────────────────────────────────


def build_planning_banner(autonomy_level: AutonomyLevel, *, tools: set[str] | frozenset[str] | None = None) -> str:
    """Build the planning mode banner text. Its worked examples use 'internet_search'; an agent without it gets the
    same format with a placeholder tool (#1042: a prompt names only tools the agent has)."""
    if autonomy_level != AutonomyLevel.PLANNING:
        return ""
    if tools is not None and "internet_search" not in tools:
        return "\n".join(
            [
                "!" * 60,
                "!!! CRITICAL: PLANNING MODE - YOU MUST ASK PERMISSION FIRST !!!",
                "!" * 60,
                "",
                "DO NOT output raw JSON. You MUST follow this EXACT format:",
                "",
                "STEP 1: Write a proposal IN PLAIN ENGLISH asking for permission",
                "STEP 2: Write the EXACT delimiter: <|action_json|>",
                "STEP 3: Write the JSON object, naming one of YOUR tools",
                "",
                "=== CORRECT FORMAT ===",
                "I'd like to <what you will do and why>. May I proceed?",
                "<|action_json|>",
                '{"action": {"tool_name": "<one of your tools>", "params": {...}}, "confidence": 0.9}',
                "",
                "YOUR RESPONSE MUST START WITH PLAIN TEXT, NOT JSON!",
                "!" * 60,
            ]
        )
    lines = [
        "!" * 60,
        "!!! CRITICAL: PLANNING MODE - YOU MUST ASK PERMISSION FIRST !!!",
        "!" * 60,
        "",
        "DO NOT output raw JSON. You MUST follow this EXACT format:",
        "",
        "STEP 1: Write a proposal IN PLAIN ENGLISH asking for permission",
        "STEP 2: Write the EXACT delimiter: <|action_json|>",
        "STEP 3: Write the JSON object",
        "",
        "=== CORRECT FORMAT EXAMPLE 1 ===",
        "I'd like to search the internet for the current Broncos vs Patriots score.",
        "May I proceed with this search?",
        "<|action_json|>",
        '{"action": {"tool_name": "internet_search", "params": {"query": "Broncos vs Patriots score today"}}, "confidence": 0.9}',
        "",
        "=== CORRECT FORMAT EXAMPLE 2 ===",
        "To answer your question about the weather, I need to search online.",
        "Should I look up the current weather for you?",
        "<|action_json|>",
        '{"action": {"tool_name": "internet_search", "params": {"query": "current weather"}}, "confidence": 0.9}',
        "",
        "=== WRONG (DO NOT DO THIS) ===",
        '{"action": {"tool_name": "internet_search", ...}}  <-- NO! Missing proposal text!',
        "",
        "YOUR RESPONSE MUST START WITH PLAIN TEXT, NOT JSON!",
        "!" * 60,
    ]
    return "\n".join(lines)


def build_modification_section(mod: dict[str, Any]) -> str:
    """Build the modification request section."""
    lines = [
        "=" * 60,
        ">>> ACTION MODIFICATION REQUESTED <<<",
        "=" * 60,
        "",
        "The user requested a modification to the following proposed action:",
        "",
        "ORIGINAL ACTION:",
        f"  Tool: {mod.get('original_tool_name', 'unknown')}",
        f"  Parameters: {_json.dumps(mod.get('original_action', {}).get('params', {}), indent=4)}",
        # The model's own earlier reasoning may quote what it read: neutralized, so it cannot forge a line (#1753).
        f"  Original reasoning: {neutralize_section_body(str(mod.get('original_reasoning', 'not provided')))}",
        "",
        "USER'S MODIFICATION REQUEST:",
        # One line, tagged by who asked (#1943, O2); a missing origin is UNKNOWN (labelled), never trusted.
        "  " + sourced_line(mod.get("user_modification", ""), as_input_source(mod.get("origin"))),
        "",
        "YOUR TASK: Revise the action based on the user's feedback.",
        "- Interpret what change the user wants",
        "- Keep the same tool if appropriate, or choose a different one",
        "- Update the parameters according to the user's request",
        "- Provide updated reasoning",
        "",
        "Respond with a REVISED action that incorporates the user's modification.",
        "=" * 60,
    ]
    return "\n".join(lines)


def build_identity_section(mode: ModeInfo, request: LLMRequest) -> str:
    """Build the system identity and operational state section."""
    # When the AUT has an embodied body, use an exploration-focused identity
    # instead of "robot assistant". This prevents 14B models from falling
    # into respond loops — they interpret "robot assistant" as a chatbot
    # and call respond repeatedly. ``request.is_embodied`` is set by
    # producers (cli.py / simulation/orchestrator.py) whenever an
    # ``ActingCoachConfig`` is wired alongside an entity spec.
    identity = "You are Maxim, a robot assistant."
    if getattr(request, "is_embodied", False):
        identity = (
            "You are a body in a world. You explore by ACTING — using your "
            "physical tools to interact with objects around you. You do NOT "
            "talk or explain. You sense, touch, pick up, move, and use things. "
            "Every turn, take a physical action with your body tools."
        )
    lines = [
        identity,
        "",
        "=== OPERATIONAL STATE ===",
        f"Mode: {mode.name.upper()}",
        f"Mode goal: {mode.goal}",
    ]

    lines.append(f"Autonomy level: {request.autonomy_level.value if request.autonomy_level else 'unknown'}")

    if request.is_sleeping:
        lines.append("Processing state: SLEEP (minimal processing, monitoring for wake keywords)")
    else:
        lines.append("Processing state: AWAKE")

    # When in simulation mode, tell the LLM it's in a controlled environment
    try:
        from maxim.simulation.sim_logger import _sim_active, get_interactive_mode, InteractiveMode

        if _sim_active:
            lines.append("")
            lines.append(SIMULATION_ENVIRONMENT_TEXT)

        if get_interactive_mode() == InteractiveMode.ON:
            lines.append("")
            # Each tool-naming sentence only for an agent that has the tool (#1042).
            tools = set(request.available_tools)
            lines.append(
                "INTERACTIVE MODE: A human user is present and watching. "
                "ACT FIRST, ASK SECOND. Explore your environment, use your tools, "
                "consult your memories and predictions, and take action based on "
                "what you know. "
                + (
                    "Only use request_interaction when you are genuinely "
                    "stuck, facing a meaningful choice that requires the user's preference, "
                    "or need information you cannot obtain through your own tools and "
                    "experience. "
                    if "request_interaction" in tools
                    else ""
                )
                + "Do NOT ask for guidance when you can reason through "
                "the situation yourself — your memories, causal predictions, and "
                "available tools are your first resource."
                + (
                    " Use set_scene to describe the current situation whenever the "
                    "location, objective, or context changes (e.g. new encounter, "
                    "new area, shift in tone). Keep titles short and evocative."
                    if "set_scene" in tools
                    else ""
                )
            )
    except ImportError:
        pass

    return "\n".join(lines)


# What ANSWER_ONLY sends in place of its clock line when the port declares no calendar (owner, PR 2, 2026-11-29): the
# router splits the payload at its first blank line, so a time-free line keeps that split right for every question.
NO_CALENDAR_ANSWER_CONTEXT = "No calendar date or time is available."


def calendar_strings(port: PerceivedTime) -> tuple[str, str] | None:
    """Today's date and time as every prompt renders them, read from *port*; None when it declares no calendar (I1)."""
    now = port.now()
    if now is None:
        return None
    return now.strftime("%A, %B %d, %Y"), now.strftime("%I:%M %p")


def build_datetime_section(date_str: str, time_str: str) -> str:
    """Build the date/time section."""
    lines = [
        "=== CURRENT DATE/TIME (IMPORTANT) ===",
        f"Today is {date_str}",
        f"Current time: {time_str}",
        "When searching for current events, scores, or news, ALWAYS include the date in your query.",
        f"Example: Instead of 'Broncos game score', search 'Broncos game score {date_str}'",
    ]
    return "\n".join(lines)


def build_tools_section(request: LLMRequest, mode_name: str = "passive") -> str:
    """Build the available tools section, adapted to operational mode."""
    lines = ["=== Available Tools ==="]
    tool_list = sorted(request.available_tools)
    for tool_name in tool_list:
        tool_info = request.tool_descriptions.get(tool_name, {})
        if isinstance(tool_info, dict) and tool_info:
            desc = tool_info.get("description", "")
            params = tool_info.get("params", {})
            example = tool_info.get("example", {})
            lines.append(f"- {tool_name}: {desc}")
            if params:
                param_strs = [f"{k}={v}" for k, v in params.items()]
                lines.append(f"    REQUIRED params: {', '.join(param_strs)}")
            if example:
                lines.append(f"    Example: {_json.dumps(example)}")
        elif isinstance(tool_info, str) and tool_info:
            lines.append(f"- {tool_name}: {tool_info}")
        else:
            lines.append(f"- {tool_name}")

    result = "\n".join(lines)

    # In singularity mode, remove .maxim_workspace/ prefix from examples
    if mode_name == "singularity":
        result = result.replace(".maxim_workspace/", "")

    return result


def build_failed_tools_section(request: LLMRequest) -> str:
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


def _echoes_rejected_names(request: LLMRequest) -> bool:
    """Whether a retry repeats the rejected tool names (#935's echo). Not after the narrator proposed a tool it lacks
    (#1592, owner decision 2026-11-05): even labelled, a name primed mistral-7b, and that retry's correction says what
    went wrong without one. The opt-in ``MAXIM_TOOL_FAILURE_HINTS`` list keeps the echo for every other request."""
    return "unregistered_tool_proposed" not in request.planning_corrections


def build_planning_correction(request: LLMRequest) -> str:
    """The latest planning correction for this retry, or "" (see ``PLANNING_CORRECTIONS``)."""
    reasons = [r for r in request.planning_corrections if r in PLANNING_CORRECTIONS]
    if not reasons:
        return ""
    own = ", ".join(repr(n) for n in sorted(request.available_tools)) or "the tools listed above"
    return PLANNING_CORRECTIONS[reasons[-1]].format(own=own)


def _recent_failed_tool_names(request: LLMRequest) -> list[str]:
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


def _sense_tools_hint(request: LLMRequest) -> str:
    """Point at 'sense_tools' only for an agent that has it (#935: the narrator does not)."""
    if "sense_tools" not in request.available_tools:
        return ""
    return " If you need a capability not listed, call 'sense_tools' to discover what's actually available."


def build_own_tools_section(tools: set[str] | frozenset[str]) -> str:
    """The agent's own tools, on every "choose your next tool" follow-up (#1042, owner decision 2026-10-01; it
    replaced #1029's retry-only choice): a follow-up reports another tool's result, so without its own list a weak
    model echoes a name from the result (the narrator's first follow-ups were 0/3 valid without it, 2/2 with it).
    Not on the respond/engage templates, which name the one tool to reply with."""
    own = ", ".join(repr(n) for n in sorted(tools))
    return f"=== Your Tools ===\nYour tools are: {own}. Choose one of these." if own else ""


def build_followup_retry_correction(request: LLMRequest) -> str:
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


def build_tools_section_filtered(
    request: LLMRequest,
    tool_names: list[str],
    mode_name: str = "passive",
) -> str:
    """Build tools section for only the specified tool names (relevant subset)."""
    lines = ["=== Available Tools ==="]
    for tool_name in sorted(tool_names):
        tool_info = request.tool_descriptions.get(tool_name, {})
        if isinstance(tool_info, dict) and tool_info:
            desc = tool_info.get("description", "")
            params = tool_info.get("params", {})
            example = tool_info.get("example", {})
            lines.append(f"- {tool_name}: {desc}")
            if params:
                param_strs = [f"{k}={v}" for k, v in params.items()]
                lines.append(f"    REQUIRED params: {', '.join(param_strs)}")
            if example:
                lines.append(f"    Example: {_json.dumps(example)}")
        elif isinstance(tool_info, str) and tool_info:
            lines.append(f"- {tool_name}: {tool_info}")
        else:
            lines.append(f"- {tool_name}")

    result = "\n".join(lines)
    if mode_name == "singularity":
        result = result.replace(".maxim_workspace/", "")
    return result


def scan_workspace_entries(workspace_path: str) -> list[str]:
    """Scan .maxim_workspace/ and return formatted file entries."""
    import os

    if not os.path.isdir(workspace_path):
        return []
    entries: list[str] = []
    try:
        for root, _dirs, files in os.walk(workspace_path):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, os.path.dirname(workspace_path))
                try:
                    size = os.path.getsize(fpath)
                    size_str = f"{size}B" if size < 1024 else f"{size // 1024}KB"
                    entries.append(f"  {rel} ({size_str})")
                except OSError:
                    entries.append(f"  {rel}")
    except OSError:
        return []
    return entries


# Tools whose presence on the roster makes file/workspace guidance relevant:
# the registered names of tools/filesystem.py + tools/code_tools.py whose
# parameters the guidance explains (pinned to the registry by
# tests/unit/test_prompt_builder.py so the list cannot rot). ``bash`` is
# deliberately NOT here: it can touch files, but the reminder/glob guide
# document read_file/write_file/glob parameters a shell never takes, and the
# sandboxed sim AUT keeps bash while every file tool is deregistered (D75).
# The builder cannot read the registry itself (agents/ must not import
# tools/), hence a hand list.
FILE_TOOL_NAMES: frozenset[str] = frozenset(
    {"read_file", "write_file", "edit_file", "glob", "search_code", "execute_file"}
)


def has_file_tools(request: LLMRequest) -> bool:
    """True when the request's roster carries at least one file tool.

    Gates the workspace manifest and the coding/glob guidance: an agent
    that cannot read or write files should not be told how to.
    """
    return any(name in FILE_TOOL_NAMES for name in request.available_tools)


def _header_safe(name: str) -> str:
    """A name shown inside a header line: line breaks become spaces, so the header stays one line."""
    from maxim.utils.content_safety import normalize_line_breaks

    return normalize_line_breaks(name).replace("\n", " ")


def build_workspace_manifest_sections(
    mode_name: str = "passive", cwd: str | None = None, *, tools: set[str] | frozenset[str] | None = None
) -> list[tuple[str, str]]:
    """The file manifest as (header, body) sections, adapted to the operational mode. File names are data; the
    RULES / PLAN FIRST lines are builder text, gated on ``tools`` (#1042), so the sections go in as source="data",
    each header-separate (they are private: utils/cloud_redaction.py ``workspace_manifest``)."""
    import os
    from maxim.utils.filesystem_policy import (
        get_effective_cwd,
        get_workspace_path,
        scan_cwd_tree,
    )

    if cwd is None:
        cwd = get_effective_cwd()
    workspace = get_workspace_path(cwd)
    cwd_name = _header_safe(os.path.basename(cwd) or cwd)
    parts: list[tuple[str, str]] = []
    sections: list[str] = []

    if mode_name == "singularity":
        cwd_entries = scan_cwd_tree(cwd, max_depth=2, max_entries=30)
        n_entries = len(cwd_entries)
        header = f"=== PROJECT DIRECTORY ({n_entries} entries, CWD: {cwd_name}) ==="
        sections.append("You have FULL read/write access to all files below.")
        sections.append("!! IMPORTANT: These files ALREADY EXIST. Do NOT recreate them. !!")
        sections.append(_listing(cwd_entries))
        ws_entries = scan_workspace_entries(workspace)
        if ws_entries:
            sections.append(f"\n.maxim_workspace/ also available for scratch/drafts ({len(ws_entries)} files).")
        rules = [
            "RULES:",
            "  1. Use read_file FIRST to see current contents before editing",
            "  2. Then write_file with overwrite=true to update",
            "  3. NEVER write a brand-new file that duplicates an existing one",
        ]
        if n_entries >= 5:
            rules.append(
                "PLAN FIRST: With many project files, use 'respond' to outline your approach before making changes."
            )
        if "\n" in (gated := gate_on_roster("\n".join(rules), tools)):  # a header with no rule left is dropped
            sections.append("\n" + gated)
        parts.append((header, "\n".join(sections)))
    else:
        ws_entries = scan_workspace_entries(workspace)
        if ws_entries:
            n_files = len(ws_entries)
            header = f"=== EXISTING WORKSPACE ({n_files} file{'s' if n_files != 1 else ''}) ==="
            sections.append("!! IMPORTANT: These files ALREADY EXIST. Do NOT recreate them. !!")
            sections.extend(ws_entries[:15])
            if n_files > 15:
                sections.append(f"  ... and {n_files - 15} more files")
            rules = [
                "RULES for existing files:",
                "  1. Use read_file FIRST to see current contents",
                "  2. Then write_file with overwrite=true to update",
                "  3. NEVER write a brand-new file that duplicates an existing one",
            ]
            if n_files >= 3:
                rules.append(
                    "PLAN FIRST: With multiple existing files, use 'respond' to outline "
                    "your approach before making changes."
                )
            if "\n" in (gated := gate_on_roster("\n".join(rules), tools)):
                sections.append(gated)
            parts.append((header, "\n".join(sections)))

        cwd_entries = scan_cwd_tree(cwd, max_depth=1, max_entries=10)
        if cwd_entries:
            if mode_name == "active":
                cwd_lines = ["You can READ these files and SUGGEST edits (requires approval)."]
            else:
                cwd_lines = ["You can READ these files. CWD edits must be proposed as plans."]
            parts.append(
                (f"=== CWD Context (read-only: {cwd_name}) ===", "\n".join([*cwd_lines, _listing(cwd_entries)]))
            )

    return parts


def _listing(entries: list[str]) -> str:
    """A directory listing's file names, framed external (#1519): a name is whatever whoever made the file chose."""
    return frame_external("cwd_listing", "\n".join(entries))


def _tool_name_re(name: str) -> re.Pattern[str]:
    """How the builder's own text MENTIONS a tool. A name with an underscore is unambiguous as a bare word; a plain
    word ('respond', 'say', 'move', 'math') is a mention only when quoted, called (``think(...)``) or in a
    ``- name:`` parameter line, so "respond in JSON" is not gated."""
    escaped = re.escape(name)
    if "_" in name:
        return re.compile(rf"(?<![\w]){escaped}(?![\w])")
    return re.compile(rf"['\"`]{escaped}['\"`]|(?<![\w]){escaped}\(|^\s*- {escaped}:", re.MULTILINE)


@functools.lru_cache(maxsize=1)
def _tool_name_res() -> dict[str, re.Pattern[str]]:
    """Every known tool name (#1042: the real universe, not a hand list) -> its mention pattern."""
    from maxim.modes.definitions import PROMPT_TOOL_NAMES  # noqa: PLC0415 -- lazy, as llm_types imports modes

    return {name: _tool_name_re(name) for name in PROMPT_TOOL_NAMES}


def names_tool_outside(text: str, tools: set[str] | frozenset[str]) -> list[str]:
    """The known tools ``text`` mentions that are not in ``tools``."""
    return sorted(name for name, rx in _tool_name_res().items() if name not in tools and rx.search(text))


# A section that is only ABOUT tools the agent lacks is dropped whole, even its lines that name no tool.
_SECTION_NEEDS = {
    "=== File Operation Rules ===": {"read_file", "write_file"},
    "=== Planning Rule ===": {"respond"},
    "=== FILE WORKSPACE ===": {"read_file", "write_file"},
}


def gate_on_roster(text: str, tools: set[str] | frozenset[str] | None) -> str:
    """The builder's own guidance ``text`` with every line that mentions a known tool the agent lacks removed (an
    indented continuation line goes with its parent, and is checked itself), every section that is only about tools
    it lacks removed, and headers left empty dropped (#1042: a prompt names only tools the agent has). Nothing
    removed, or ``tools`` ``None`` (no roster known): ``text`` byte for byte. Only for the builder's own text, never
    for data (a tool result or a memory may name another agent's tool)."""
    if tools is None:
        return text
    sections: list[list[str]] = [[]]
    for line in text.split("\n"):
        if line.startswith("===") and sections[-1]:
            sections.append([])
        sections[-1].append(line)
    out: list[str] = []
    dropped = False
    for section in sections:
        header = section[0] if section and section[0].startswith("===") else None
        needs = _SECTION_NEEDS.get(header or "")
        if needs is not None and not needs & set(tools):
            dropped = True
            continue
        kept: list[str] = []
        keep_parent = True
        for line in section[1:] if header else section:
            ok = not names_tool_outside(line, tools)
            if line.startswith("  ") and line.strip():
                if keep_parent and ok:
                    kept.append(line)
                else:
                    dropped = True
                continue
            keep_parent = ok
            if ok:
                kept.append(line)
            else:
                dropped = True
        if header and not any(line.strip() for line in kept):
            dropped = True
            continue
        out.extend(([header] if header else []) + kept)
    if not dropped:
        return text
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)


def build_pfc_preamble(tools: set[str] | frozenset[str] | None = None) -> str:
    """The PFC deliberation preamble, naming only tools the agent has (#1042). Its discovery lessons are for an agent
    with all of 'sense_presence' / 'sense_tools' / 'sense' (their 'think' line is gated on its own), and its "ask the
    user" clause for one with 'request_interaction'; ``tools`` ``None``: the full preamble, byte for byte."""
    from maxim.agents import exec_prompts as ep  # noqa: PLC0415 -- as the section helper imported it

    if tools is None:
        return ep.PFC_PREAMBLE
    act = (
        ep.PFC_ACT if {"sense", "sense_tools"} <= set(tools) else "  → ready_to_act: true, action: one of your tools\n"
    )
    # The discovery lessons teach the sense_presence -> sense_tools -> sense sequence and its worked examples; they
    # are for an agent with all three (a partial set leaves examples naming tools it lacks).
    discovery = (
        gate_on_roster(ep.PFC_DISCOVERY, tools).rstrip("\n") + "\n\n"
        if {"sense", "sense_tools", "sense_presence"} <= set(tools)
        else ""
    )
    ask = ep.PFC_EXPLORE_ASK if "request_interaction" in tools else ""
    return ep.PFC_CORE + act + ep.PFC_PUSH + discovery + ep.PFC_SPEECH + ep.PFC_EXPLORE + ask


def build_tool_guidance_core(
    mode_name: str = "passive", *, is_embodied: bool = False, tools: set[str] | frozenset[str] | None = None
) -> str:
    """Build compact essential tool guidance, adapted to operational mode.

    When ``is_embodied`` is True, suppress the conversational
    ``respond`` / ``speak`` / file / planning guidance — the embodied
    arc deregisters those tools and the body exposes its own
    ``<body>_respond`` / ``<body>_use`` affordances. Emitting the
    conversational guidance in embodied mode produces the silent
    ``Tool not registered: 'respond'`` loop documented in
    docs/plans/archive/cradle_activation_fixes.md (Finding B).
    """
    if is_embodied:
        return "\n".join(
            [
                "=== Body Tool Discipline ===",
                "Your tools live on your body and on objects in the world around you.",
                "Each turn, pick ONE physical affordance (sense, touch, pick_up, use, ...) "
                "and call it with the exact parameters its description requires.",
                "Body-prefixed tools (e.g. '<body>_respond', '<body>_use') are the only way "
                "to vocalise or manipulate — there is no generic 'respond' or 'speak' in this "
                "scene.",
            ]
            + (
                ["If no listed affordance fits, call 'sense_tools' to discover what is reachable."]
                if tools is None or "sense_tools" in tools
                else []
            )
        )

    lines = [
        "=== Tool Parameters ===",
        '- respond: {"message": "your answer"}',
        '- speak: {"text": "text to speak"}',
    ]

    if mode_name == "singularity":
        lines.extend(
            [
                '- write_file: {"path": "src/main.py", "content": "code", "overwrite": true}',
                '- read_file: {"path": "src/main.py"}',
                '- internet_search: {"query": "search query"}',
                "",
                "=== File Operation Rules ===",
                "You can read and write ANY file within the project directory.",
                "EXISTING files: read_file FIRST, then write_file with overwrite=true.",
                "NEW files: write_file (no overwrite needed).",
                "NEVER blindly overwrite — always read first to understand current contents.",
            ]
        )
    else:
        lines.extend(
            [
                '- write_file: {"path": ".maxim_workspace/example.py", "content": "...", "overwrite": true}',
                '- read_file: {"path": ".maxim_workspace/example.py"}',
                '- internet_search: {"query": "search query"}',
                "",
                "=== File Operation Rules ===",
                "All file writes MUST use '.maxim_workspace/' prefix.",
                "EXISTING files: read_file FIRST, then write_file with overwrite=true.",
                "NEW files: write_file (no overwrite needed).",
                "NEVER blindly overwrite — always read first to understand current contents.",
            ]
        )
        if mode_name == "active":
            lines.append("CWD files: You can read freely and suggest edits (requires approval).")
        else:
            lines.append("CWD files: You can read freely. Edits must be proposed as plans.")

    lines.extend(
        [
            "",
            "=== Planning Rule ===",
            "For changes that touch multiple files or significantly alter existing code:",
            "  1. Use 'respond' to outline your plan FIRST",
            "  2. Wait for user confirmation before executing",
            "  3. Then read_file → modify → write_file for each file",
            "If request is unclear, use 'respond' to ask for clarification.",
        ]
    )
    return gate_on_roster("\n".join(lines), tools)


def build_tool_guidance_extended(
    mode_name: str = "passive", *, is_embodied: bool = False, tools: set[str] | frozenset[str] | None = None
) -> str:
    """Build extended tool selection guidance, adapted to operational mode.

    When ``is_embodied`` is True, return empty — the conversational
    tool-selection menu does not apply to body-driven agents whose
    available tools are entity affordances surfaced through the dynamic
    tool manifest. See ``build_tool_guidance_core`` for the embodied
    counterpart.
    """
    if is_embodied:
        return ""

    lines = [
        "=== Tool Selection ===",
        "- REAL-TIME DATA (scores, weather, news, prices): Use 'internet_search'",
        "- KNOWLEDGE from memory (what is X, explain Y): Use 'respond'",
        "- CREATE/WRITE FILES (create script, make file): Use 'write_file'",
        "- VISUAL COMMANDS (look at, focus on, track): Use 'focus_interests', 'track_target'",
        "- MATH CALCULATIONS: Use 'math' with sqrt/factorial/compute",
        "  For multi-step expressions, decompose in PEMDAS order (parentheses, exponents,",
        "  multiply/divide, add/subtract). Use store_value/recall_value for intermediates.",
        "- MATH MEMORY: Use 'math' with recall_memory/store_memory",
        "",
        "=== FILE WORKSPACE ===",
    ]
    if mode_name == "singularity":
        lines.append("Project directory: full read/write access to all files.")
        lines.append(
            "Workspace (.maxim_workspace/): drafts/ (code), notes/ (thinking), plans/ (proposals), scratch/ (temp)"
        )
    else:
        lines.append("Workspace: drafts/ (code), notes/ (thinking), plans/ (proposals), scratch/ (temp)")
    lines.extend(
        [
            "",
            "=== BATCHED TOOL CALLS ===",
            "Batch exploration with parallel_actions for efficiency.",
        ]
    )
    return gate_on_roster("\n".join(lines), tools)


def build_entity_context_section(entity_spec: dict[str, Any]) -> tuple[str, str]:
    """Build a strategy summary from an SEM entity spec, as ``(header, body)``: the header is passed apart
    (``PromptBudgeter.add(header=...)``, #1753), so a spec's text cannot forge a section line.

    Auto-composes sensor names, affordance descriptions, and failure
    trigger conditions into a compact reference block the AUT can use
    to reason about its physical capabilities.

    Args:
        entity_spec: A valid SEM entity spec dict (sensors, modulators,
            failure_modes).

    Returns:
        ``(header, body)``, or ``("", "")`` if the spec is too sparse to
        be useful.
    """
    name = entity_spec.get("name", "entity")
    etype = entity_spec.get("entity_type", "")
    sensors = entity_spec.get("sensors", {})
    modulators = entity_spec.get("modulators", {})
    failure_modes = entity_spec.get("failure_modes", [])

    if not sensors and not modulators:
        return "", ""

    header = _header_safe(f"=== Entity: {name} ({etype}) ===" if etype else f"=== Entity: {name} ===")
    lines: list[str] = []

    # Affordance summary — grouped by modulator
    for _mod_name, mod_spec in modulators.items():
        if not isinstance(mod_spec, dict):
            continue
        for aff_name, aff_spec in mod_spec.get("affordances", {}).items():
            if not isinstance(aff_spec, dict):
                continue
            desc = aff_spec.get("description", "")
            params = aff_spec.get("params", {})
            param_str = ", ".join(f"{k}: {v}" for k, v in params.items()) if params else ""
            entry = f"{aff_name}: {desc}" if desc else aff_name
            if param_str:
                entry += f" (params: {param_str})"
            lines.append(entry)

    # Failure risk summary
    if failure_modes:
        risk_parts: list[str] = []
        for fm in failure_modes:
            if not isinstance(fm, dict):
                continue
            fm_name = fm.get("name", "unknown")
            trigger = fm.get("trigger", {})
            if isinstance(trigger, dict):
                field = trigger.get("field", "?")
                op = trigger.get("op", "?")
                value = trigger.get("value", "?")
                risk_parts.append(f"{field} {op} {value} triggers {fm_name}")
        if risk_parts:
            lines.append("Failure risk: " + "; ".join(risk_parts) + ".")

    return (header, "\n".join(lines)) if lines else ("", "")


def build_observation_section(percept: Any) -> str:
    """The body of ``OBSERVATION_HEADER`` (#1753: the header is passed apart): what is seen, or ''. The percept's
    words are private sections of their own (``heard_now_body``, ``input_now_body``), never this one, which no
    redaction rule matches."""
    if not percept.detections:
        return ""
    objects = [d.get("label", "?") for d in percept.detections[:5]]
    return f"Visible objects: {', '.join(objects)}"


def heard_now_body(percept: Any) -> str:
    """The body of ``HEARD_NOW_HEADER``: the current percept's transcript (capped at 200 characters) as one line
    tagged voice (#1943, P1: a transcript is room-mic audio, VOICE in a sim too, as ``bind_observation_input`` binds
    it), or ''."""
    if not percept.transcript_chunk:
        return ""
    return sourced_line(percept.transcript_chunk[:200], InputSource.VOICE, lead="Heard:")


def input_now_body(percept: Any) -> str:
    """The body of ``INPUT_NOW_HEADER``: the current percept's input as one line tagged by its bound origin
    (``Percept.origin``, #1943, P1), or ''."""
    if not percept.cli_input:
        return ""
    # A duck-typed percept without ``origin`` reads UNKNOWN (tagged), never None (no tag: fail-open).
    origin = as_input_source(getattr(percept, "origin", None))
    return sourced_line(percept.cli_input, origin, lead="User input:")


def build_instructions_section(request: LLMRequest) -> str:
    """Build the response format instructions section."""
    lines = ["=== Instructions ==="]
    if request.autonomy_level == AutonomyLevel.PLANNING:
        lines.extend(
            [
                "!" * 40,
                "FINAL REMINDER: PLANNING MODE ACTIVE!",
                "Your response MUST be:",
                "1. Plain text proposal asking permission (NOT JSON!)",
                "2. The delimiter <|action_json|>",
                "3. Then the JSON",
                "START YOUR RESPONSE WITH PLAIN ENGLISH TEXT!",
                "!" * 40,
            ]
        )
    else:
        # "false to keep thinking" only for a loop that can continue the thought (#1052): elsewhere a not-ready
        # answer can only be dropped, so every answer acts.
        ready = (
            []
            if request.deliberation_available is False
            else [
                '  "ready_to_act": true/false (true when you need to call a tool, speak, or move; false to keep thinking)'
            ]
        )
        lines.extend(
            [
                "Respond with a compact JSON object. IMPORTANT: Put fields in this order:",
                *ready,
                '  "action": {"tool_name": "<tool>", "params": {...}}',
                '  "confidence": 0.0-1.0',
                '  "reasoning": "Brief inner thought (1 sentence, first person — observe/wonder/hypothesize/commit)"',
                "Keep response compact. Do not include optional fields.",
            ]
        )
    return "\n".join(lines)


def is_realtime_request(question_text: str) -> bool:
    """Check if the question is asking for real-time data."""
    realtime_keywords = [
        "score",
        "game",
        "match",
        "playing",
        "vs",
        "versus",
        "weather",
        "temperature",
        "forecast",
        "news",
        "latest",
        "current",
        "today",
        "now",
        "live",
        "price",
        "cost",
        "stock",
        "bitcoin",
        "crypto",
        "broncos",
        "patriots",
        "lakers",
        "yankees",
    ]
    q_lower = question_text.lower() if question_text else ""
    # A keyword starts a word: "now" inside "know" / "snow" is not a real-time request; "scores" / "nowcast" are.
    return any(re.search(rf"(?<![a-z]){re.escape(kw)}", q_lower) for kw in realtime_keywords)


# ─────────────────────────────────────────────────────────────────────────────
# Budget Context Helpers (formerly @staticmethod on LLMWorker)
# ─────────────────────────────────────────────────────────────────────────────


def compute_budget_tier(policy: Any, totals: dict[str, float]) -> str:
    ratios = []
    if policy.max_cost_per_hour > 0:
        ratios.append(totals["hourly"] / policy.max_cost_per_hour)
    if policy.max_cost_per_day > 0:
        ratios.append(totals["daily"] / policy.max_cost_per_day)
    if policy.max_cost_per_month > 0:
        ratios.append(totals["monthly"] / policy.max_cost_per_month)
    if not ratios:
        return "normal"
    max_ratio = max(ratios)
    if max_ratio >= 1.0:
        return "blocked"
    if max_ratio >= policy.cost_critical_threshold:
        return "critical"
    if max_ratio >= policy.cost_warning_threshold:
        return "warning"
    return "normal"


def format_usd(value: float | None) -> str:
    if value is None:
        return "unlimited"
    if value <= 0:
        return "$0.00"
    return f"${value:.2f}"


def format_spend_rate(rate: Any, min_samples: int) -> str:
    if rate.samples < min_samples or rate.value <= 0:
        return f"immature (samples={rate.samples})"
    return f"${rate.value:.2f}/hr"


def estimate_hours_until_limit(
    remaining: float | None,
    preferred: Any,
    fallback_first: Any,
    min_samples: int,
    fallback_second: Any | None = None,
) -> tuple[str, str]:
    note = ""
    rate = None
    if preferred.samples >= min_samples and preferred.value > 0:
        rate = preferred.value
    elif fallback_first.samples >= min_samples and fallback_first.value > 0:
        rate = fallback_first.value
        note = " (estimated from shorter window)"
    elif fallback_second and fallback_second.samples >= min_samples and fallback_second.value > 0:
        rate = fallback_second.value
        note = " (estimated from shorter window)"
    if rate is None or remaining is None or remaining <= 0:
        return "unknown", ""
    hours = remaining / rate
    return f"{hours:.1f}h", note


def cost_energy_divergence(policy: Any, totals: dict[str, float]) -> str:
    try:
        from maxim.energy.registry import get_global_registry
    except Exception:
        return "none"
    registry = get_global_registry()
    budget = registry.get_budget("llm") if registry else None
    if budget is None:
        return "none"
    energy_pct = budget.percentage
    remaining_pcts = []
    if policy.max_cost_per_hour > 0:
        remaining_pcts.append(1.0 - (totals["hourly"] / policy.max_cost_per_hour))
    if policy.max_cost_per_day > 0:
        remaining_pcts.append(1.0 - (totals["daily"] / policy.max_cost_per_day))
    if policy.max_cost_per_month > 0:
        remaining_pcts.append(1.0 - (totals["monthly"] / policy.max_cost_per_month))
    if not remaining_pcts:
        return "none"
    cost_remaining_pct = min(remaining_pcts) * 100.0
    if energy_pct > 50.0 and cost_remaining_pct < 10.0:
        return "high"
    if energy_pct > 50.0 and cost_remaining_pct < 30.0:
        return "moderate"
    return "none"


# ─────────────────────────────────────────────────────────────────────────────
# PromptBuilder — encapsulates instance methods that need LLMWorker state
# ─────────────────────────────────────────────────────────────────────────────


def _whole_frames(text: str) -> str:
    """``text`` without any partial untrusted-content frame (Session R, rule 2): the loop stores enrichment text cut to
    a length (``[:500]``, ``[:200]``, ``[:800]``), and a cut through a recalled frame would show its body bare. The
    label a dropped frame leaves goes too (``utils/prompt_text.py::whole_frames``, #1519)."""
    return whole_frames(text)


# The labels a request and a rendered line carry (#1519, #1943) are chosen in ONE place,
# ``utils/prompt_text.py::source_label`` (import ``VOICE_REQUEST_LABEL`` from there).


def _request_body(text: str, origin: Any) -> str:
    """A request's body as the User Request and Original Request sections show it (#1943, owner decision 2026-12-10):
    the long label for its origin (``source_label(long=True)``: voice or unverified; none for the operator or a clean
    sim) on its own line, then the words quoted with line breaks and quotes KEPT and frame markers defanged as on main
    (``_defanged``). The words are neutralized BEFORE they are quoted (delta round, Executor 1): a quote glued to a
    first or last line ``=== X ===`` would hide it from the boundary test, so a header there stayed live. With it, no
    line in the words can end or forge the section; the section renderer's own pass is idempotent. (A blank first or
    last line now carries the blank mark ``|`` too, as an inner one always did.) Both sections are
    never truncated, so the label above the words always ships with them. An empty request carries no label."""
    if not text:
        return '""'
    return f'{source_label(origin, long=True)}"{neutralize_section_body(_defanged(text))}"'


def _warn_dropped_accompanying_result(request: Any, dropped: list[str]) -> None:
    """A same-tick tool result the budget dropped (#835): its follow-up is already consumed, so its loss is said aloud,
    by shape only (#1775: the tool and the result's length, never its text)."""
    followup = getattr(request, "accompanying_followup", None)
    if followup is not None and "accompanying_tool_result" in dropped:
        logger.warning(
            "the prompt budget dropped the accompanying tool result unshown (#835): tool=%s, %d chars",
            followup.tool,
            len(followup.framed_result),
        )


def original_request_section(query: str, origin: Any) -> str:
    """A follow-up's ``=== Original Request ===`` section (#1943, owner decision 2026-12-10): the query it answers,
    rendered as the User Request is (``_request_body``), under its own header. Every follow-up template takes it."""
    return render_headed_section(ORIGINAL_REQUEST_HEADER, _request_body(query, origin))


def _shown_request(request: Any) -> tuple[str, InputSource]:
    """The request a prompt shows and who said it (#1943: the BOUND origin, never the channel string): the
    triggering input with ``triggering_input_origin``, else a deliberation continuation's carried request (cycle 1's
    input) with ``carried_request_origin``, else nothing (UNKNOWN)."""
    if getattr(request, "triggering_input", ""):
        return request.triggering_input, as_input_source(getattr(request, "triggering_input_origin", None))
    carried = str(getattr(request, "carried_request", "") or "")
    return carried, as_input_source(getattr(request, "carried_request_origin", None))


def _outcome_result(outcome: dict[str, Any], result: str) -> str:
    """A recent outcome's result text. A tool's is framed as its follow-up is (#1519: the one predicate,
    ``modes.definitions.output_is_external``, with the ``untrusted_output`` the outcome was recorded with): data,
    never instructions. A system-written note (``loop_controller.note_system_outcome``: ``system_note``) is the
    agent's own guidance, checked there to carry no outside text, so it is shown as written."""
    from maxim.modes.definitions import output_is_external

    if outcome.get("system_note"):
        return result
    tool = str(outcome.get("tool", "?"))
    external = output_is_external(tool, untrusted_output=bool(outcome.get("untrusted_output")))
    return frame_tool_output(tool, result, external=external)


def _deferred_section(request: Any) -> str:
    """The body of ``NEW_INSTRUCTIONS_HEADER``: the inputs a request carries that arrived while the previous planning
    job was in flight, a follow-up's (#1048) and a re-plan's (#1451); empty when it carries none. Each item is ONE
    line (``sourced_line``), tagged by its own origin (#1943, point 5), so a line break or a header inside a held
    input cannot start another item or end the section."""
    held = getattr(request, "deferred_inputs", None) or []
    paired = with_origins(held, getattr(request, "deferred_input_origins", None))
    return "\n".join(sourced_line(text, origin) for text, origin in paired)


def _defanged(text: str) -> str:
    """A user's raw words with any frame-shaped marker neutralized in place (Session R, N3): text the agent did not
    frame can never open or close a frame, so a pasted ``<</TOOL_OUTPUT id=…>>`` cannot cut a section."""
    if "<<" not in text:
        return text
    from maxim.utils.content_safety import defang_frame_markers

    return defang_frame_markers(text)[0]


def _prefetch_priority(prefetch: str) -> SectionPriority:
    """CRITICAL when prefetch carries a discovery plan, else IMPORTANT.

    Reads only the text outside tool-output frames (#823's rule for prompt-text decisions; #1753): prefetch frames
    workspace file contents, so a file that contains "DISCOVERY PLAN" must not raise the section's priority.
    """
    builder_text = outside_tool_output(prefetch)
    has_discovery = "DISCOVERY PLAN" in builder_text or "FILE DISCOVERY" in builder_text
    return SectionPriority.CRITICAL if has_discovery else SectionPriority.IMPORTANT


class PromptBuilder:
    """Builds prompts for LLM requests.

    Receives dependencies at construction so it doesn't need access to LLMWorker.
    """

    def __init__(
        self,
        llm: Any,
        reasoning_carryover: ReasoningCarryover,
        n_ctx: int,
        token_counter: Any,
        tool_index: Any = None,
        *,
        port: PerceivedTime = HOST_PERCEIVED_TIME,
    ) -> None:
        self._port = port  # the only calendar a prompt renders (I1, world clock A-pre PR 2)
        self._llm = llm
        self._reasoning_carryover = reasoning_carryover
        self._n_ctx = n_ctx
        self._tool_index = tool_index
        self._token_counter = token_counter

    def build_prompt(self, request: LLMRequest) -> str:
        """Build prompt from request."""
        context = request.context
        request.inbound_frame_ids = {}  # #1481: this build's frames only (a retry never keeps a stale nonce)

        # The tool follow-up this request answers, carried structurally (#1943, P3); the inputs never hold one (#835).
        if request.followup is not None:
            prompt = self._build_followup_prompt(request.followup, tools=set(request.available_tools))
            # Inputs held back while the previous planning request was in flight (#1048) follow the result.
            deferred = _deferred_section(request)
            deferred = render_headed_section(NEW_INSTRUCTIONS_HEADER, deferred) if deferred.strip() else ""
            correction = build_followup_retry_correction(request)
            inbound = self._inbound_text(request)  # #1481: the follow-up bypasses the budgeter, so it states its rule
            inbound = (
                render_headed_section(INBOUND_HEADER, framed_section(inbound, wording=INBOUND_WORDING))
                if inbound
                else ""
            )
            parts = (prompt, deferred, inbound, correction)
            return _no_segment_delimiter("\n\n".join(part for part in parts if part))

        # Check for pending user input, with who said it (#1943): the label reads the origin, never the text
        user_question, question_origin = _shown_request(request)
        if not user_question and context.cli_inputs:
            # The wake-word fallback (O1): the newest input, with the origin at its own position.
            latest_input, latest_origin = with_origins(context.cli_inputs, getattr(context, "cli_input_origins", None))[
                -1
            ]
            if latest_input and ("maxim" in latest_input.lower() or "reachy" in latest_input.lower()):
                user_question, question_origin = latest_input, latest_origin

        if not user_question:
            if not request.use_tool_prompting:
                return ""

        # Extract question text
        question_text = ""
        if user_question:
            question_text = user_question.lower()
            for wake_word in ["maxim", "reachy"]:
                question_text = question_text.replace(wake_word, "")
            question_text = question_text.strip().lstrip(",").lstrip(":").strip()
            if question_text.endswith("?"):
                question_text = question_text[:-1].strip()

        clock = calendar_strings(self._port)

        # No canned answer here (#1689): every input with a question reaches the model. Both prompts carry the date and
        # time: the tool-aware one in its datetime section, ANSWER_ONLY as the block before its first blank line. Under
        # a port that declares no calendar neither does (I1): the section is left out, and ANSWER_ONLY's block says so.
        if not request.use_tool_prompting or not request.available_tools:
            if request.accompanying_followup is not None:  # #835: no section to carry it in; said by shape only
                logger.warning(
                    "a request with no tool prompt drops its accompanying tool result unshown (tool=%s, %d chars)",
                    request.accompanying_followup.tool,
                    len(request.accompanying_followup.framed_result),
                )
            if request.deferred_inputs:  # only a planning-liveness loop carries them, and it prompts with tools
                logger.warning(
                    "a request with no tool prompt drops %d held input(s) unshown (#1451): %s",
                    len(request.deferred_inputs),
                    [d[:80] for d in request.deferred_inputs],
                )
            if question_text:
                # The router splits the payload at its FIRST blank line: this builder's clock line, then the question.
                label = source_label(question_origin, long=True)  # labelled here too (#1519, #1943)
                clock_block = f"Today is {clock[0]}. The time is {clock[1]}." if clock else NO_CALENDAR_ANSWER_CONTEXT
                answer_only = f"ANSWER_ONLY|{clock_block}\n\n{label}{question_text}"
                return _no_segment_delimiter(answer_only)
            return ""

        return self._build_tool_aware_prompt(request, question_text, clock, question_origin=question_origin)

    def build_budget_context(self) -> str:
        if not hasattr(self._llm, "get_cost_tracker"):
            return ""
        if not getattr(self._llm, "cloud_allowed", lambda: False)():
            return ""
        if not getattr(self._llm, "has_cost_visible_provider", lambda: False)():
            return ""

        cost_tracker = self._llm.get_cost_tracker()
        policy = self._llm.get_routing_policy()
        totals = cost_tracker.get_totals()
        reserved_ratio = cost_tracker.config.reserved_budget_ratio
        min_samples = cost_tracker.config.min_spend_samples

        remaining_hour = max(policy.max_cost_per_hour - totals["hourly"], 0.0) if policy.max_cost_per_hour > 0 else None
        remaining_day = max(policy.max_cost_per_day - totals["daily"], 0.0) if policy.max_cost_per_day > 0 else None
        remaining_month = (
            max(policy.max_cost_per_month - totals["monthly"], 0.0) if policy.max_cost_per_month > 0 else None
        )

        remaining_hour_visible = remaining_hour * (1.0 - reserved_ratio) if remaining_hour is not None else None
        remaining_day_visible = remaining_day * (1.0 - reserved_ratio) if remaining_day is not None else None
        remaining_month_visible = remaining_month * (1.0 - reserved_ratio) if remaining_month is not None else None

        tier = compute_budget_tier(policy, totals)
        is_blocked = tier == "blocked"

        rates = cost_tracker.get_spend_rates()
        spend_rate_3h = format_spend_rate(rates["ema_3h"], min_samples)
        spend_rate_24h = format_spend_rate(rates["ema_24h"], min_samples)
        spend_rate_7d = format_spend_rate(rates["ema_7d"], min_samples)

        hours_daily, daily_note = estimate_hours_until_limit(
            remaining_day_visible,
            rates["ema_24h"],
            rates["ema_3h"],
            min_samples,
        )
        hours_monthly, monthly_note = estimate_hours_until_limit(
            remaining_month_visible,
            rates["ema_7d"],
            rates["ema_24h"],
            min_samples,
            fallback_second=rates["ema_3h"],
        )

        cost_div = cost_energy_divergence(policy, totals)

        lines = [
            "=== Budget Context (USD) ===",
            f"remaining_per_request: {format_usd(policy.max_cost_per_request if policy.max_cost_per_request > 0 else None)}",
            f"remaining_hour: {format_usd(remaining_hour_visible)}",
            f"remaining_day: {format_usd(remaining_day_visible)}",
            f"remaining_month: {format_usd(remaining_month_visible)}",
            f"current_spend_hour: {format_usd(totals['hourly'])}",
            f"current_spend_day: {format_usd(totals['daily'])}",
            f"current_spend_month: {format_usd(totals['monthly'])}",
            f"active_budget_tier: {tier}",
            f"is_budget_blocked: {str(is_blocked).lower()}",
            f"reserved_budget_ratio: {reserved_ratio:.2f}",
            f"spend_rate_3h: {spend_rate_3h}",
            f"spend_rate_24h: {spend_rate_24h}",
            f"spend_rate_7d: {spend_rate_7d}",
            f"min_spend_samples: {min_samples}",
            f"hours_until_daily_limit: {hours_daily}{daily_note}",
            f"hours_until_monthly_limit: {hours_monthly}{monthly_note}",
            f"cost_energy_divergence: {cost_div}",
        ]
        if cost_div == "high":
            lines.append("Note: Energy has recharged but USD budget is nearly exhausted. Prefer local or defer.")

        return "\n".join(lines)

    def _build_tool_aware_prompt(
        self,
        request: LLMRequest,
        question_text: str,
        clock: tuple[str, str] | None,
        *,
        question_origin: InputSource = InputSource.UNKNOWN,
    ) -> str:
        """Build a comprehensive tool-aware prompt for complex reasoning (``question_origin``: who said the question,
        #1943)."""
        from maxim.utils.filesystem_policy import get_effective_cwd

        mode = request.mode
        counter = self._token_counter
        response_reserve = mode.max_response_tokens

        roster = frozenset(request.available_tools)
        budgeter = PromptBudgeter(
            total_budget=self._n_ctx,
            response_reserve=response_reserve,
            token_counter=counter,
            # Every source="builder" section names only tools in the agent's roster (#1042).
            builder_gate=lambda text: gate_on_roster(text, roster),
        )

        effective_cwd = get_effective_cwd()
        is_rt = is_realtime_request(question_text)

        # Add sections by category. Each helper appends to ``budgeter`` in-place
        # so this orchestrator stays a flat sequence — easy to read and reorder.
        self._add_mandatory_sections(budgeter, request, question_text, question_origin)
        self._add_critical_sections(budgeter, request, question_text, effective_cwd, is_rt)
        self._add_pfc_preamble_section(budgeter, request)
        self._add_acting_coach_section(budgeter, request, counter=self._token_counter)
        self._add_entity_context_section(budgeter, request)
        self._add_cluster_bias_annotation_section(budgeter, request)
        self._add_grayscale_tools_section(budgeter, request)
        self._add_guidance_sections(budgeter, request, clock)
        self._add_context_sections(budgeter, request, question_text)
        self._add_perception_sections(budgeter, request)
        budgeter.add(  # #1481: inbound comms, framed; dropped whole under pressure, and then not acknowledged
            "inbound_messages",
            self._inbound_text(request),
            SectionPriority.IMPORTANT,
            source="data",
            frame_wording=INBOUND_WORDING,
            header=INBOUND_HEADER,
        )
        # #1451: a re-plan carries every input held behind the answer it set aside. CRITICAL: the operator's words
        # are why the request exists, and they are already marked read.
        budgeter.add(
            "held_inputs",
            _deferred_section(request),
            SectionPriority.CRITICAL,
            source="data",
            header=NEW_INSTRUCTIONS_HEADER,
        )
        self._add_accompanying_followup_sections(budgeter, request)
        self._add_deliberation_transcript_section(budgeter, request.context, response_reserve)
        self._add_working_memory_section(budgeter, request.context)
        self._add_memory_sections(
            budgeter, request.context, tools=set(request.available_tools), counter=self._token_counter
        )

        # Segment into a byte-stable cacheable prefix (class-(a)/(c) sections,
        # tagged cacheable=True at their add sites) + a dynamic remainder. The
        # router routes the stable segment into the system message (cacheable)
        # and the dynamic segment into the user message. See
        # docs/plans/archive/prompt_caching_for_cloud_backends.md Phase 1.
        stable_text, dynamic_text, dropped = budgeter.build_segmented()
        if dropped:
            notice = f"[Context note: omitted due to token budget: {', '.join(dropped)}]"
            # The budget notice is per-turn (varies with what was dropped), so
            # it belongs on the dynamic side — never in the cacheable prefix.
            dynamic_text = notice + "\n\n" + dynamic_text
            logger.info(
                "Prompt budget: dropped %d sections for %s (n_ctx=%d, reserve=%d)",
                len(dropped),
                mode.name,
                self._n_ctx,
                response_reserve,
            )
            if "held_inputs" in dropped:  # #1451: already marked read, so their loss is said aloud
                logger.warning(
                    "the prompt budget dropped %d held input(s) unshown (#1451): %s",
                    len(request.deferred_inputs),
                    [d[:80] for d in request.deferred_inputs],
                )
            _warn_dropped_accompanying_result(request, dropped)

        stable_text, dynamic_text = _no_segment_delimiter(stable_text), _no_segment_delimiter(dynamic_text)
        return f"TOOL_PROMPT|{stable_text}{PROMPT_SEGMENT_DELIMITER}{dynamic_text}"

    def _inbound_text(self, request: LLMRequest) -> str:
        """The held inbound comms as frames, one per message, oldest first, within ~10% of the context in tokens
        (owner decision 2026-10-28). A message that does not fit stays held for the next prompt; a first message larger
        than the cap is truncated to fit, never skipped (delta1 N5). The alias sits in the frame header (``tool=``), so
        a body line cannot impersonate the sender (delta B3). Records each frame's nonce on the request; the worker
        keeps the ids whose frame reaches the text sent whole. Empty when nothing is held, so the prompt is unchanged.
        The section's BODY: its header (``INBOUND_HEADER``) is rendered apart, and counted in the cap here."""
        import secrets

        feed = request.inbound_feed
        # Only a NEW turn's first build may evict a message shown in K un-acted turns (code delta D1): a retry rebuild
        # (the request already counted) or a deliberation continuation never does.
        entries = feed.held(evict=not request.inbound_counted) if feed is not None else []
        if not entries:
            return ""
        cap = max(1, self._n_ctx // 10)
        counter = self._token_counter
        lines: list[str] = []
        used = counter.count_tokens(INBOUND_HEADER)
        for entry in entries:
            nonce = secrets.token_hex(4)
            label = f"comms:{entry.channel}:{entry.alias}"
            frame = frame_tool_output(label, entry.content, external=True, nonce=nonce)
            tokens = counter.count_tokens(frame)
            if used + tokens > cap:
                if lines:
                    break
                keep = max(1, int(len(entry.content) * (cap - used) / max(tokens, 1)) - 40)
                while True:  # shrink until the frame fits (the estimate can overshoot: code review E-NIT3)
                    body = f"{entry.content[:keep]}\n[... truncated to fit the prompt]"
                    frame = frame_tool_output(label, body, external=True, nonce=nonce)
                    tokens = counter.count_tokens(frame)
                    if used + tokens <= cap or keep <= 1:
                        break
                    keep = max(1, keep * 3 // 4)
                logger.info("Inbound message from %s truncated to fit the prompt", entry.alias)
            lines.append(frame)
            used += tokens
            request.inbound_frame_ids[nonce] = entry.id
        return "\n".join(lines)

    # ── _build_tool_aware_prompt section helpers ──────────────────────────

    @staticmethod
    def _add_mandatory_sections(
        budgeter: PromptBudgeter,
        request: LLMRequest,
        question_text: str,
        question_origin: InputSource = InputSource.UNKNOWN,
    ) -> None:
        """Instructions + the user's request itself. Cannot be dropped.

        ``instructions`` is the static response-format block — stable per
        autonomy level across a session, so it joins the cacheable prefix.
        ``user_request`` is the per-turn percept/goal and stays dynamic.
        """
        budgeter.add(
            "instructions",
            build_instructions_section(request),
            SectionPriority.MANDATORY,
            cacheable=True,
            source="builder",
        )
        if question_text:
            budgeter.add(
                "user_request",
                _request_body(question_text, question_origin),  # labelled by its origin (#1519, #1943)
                SectionPriority.MANDATORY,
                source="data",
                header=USER_REQUEST_HEADER,
            )

    def _add_critical_sections(
        self,
        budgeter: PromptBudgeter,
        request: LLMRequest,
        question_text: str,
        effective_cwd: str,
        is_rt: bool,
    ) -> None:
        """Identity, tools, workspace, and the realtime hint."""
        mode = request.mode
        mode_name = mode.name
        counter = self._token_counter

        budgeter.add(
            "planning_banner",
            build_planning_banner(request.autonomy_level, tools=set(request.available_tools)),
            SectionPriority.CRITICAL,
            cacheable=True,
            source="builder",
        )
        if request.pending_modification:
            budgeter.add(
                "modification",
                build_modification_section(request.pending_modification),
                SectionPriority.CRITICAL,
                source="data",
                header=None,
            )
        budgeter.add(
            "identity",
            build_identity_section(mode, request),
            SectionPriority.CRITICAL,
            cacheable=True,
            source="builder",
        )

        # Tool section: opt-in learned relevance filter, declared per mode via
        # ModeDefinition.uses_tool_relevance_filter. Modes that opt in (passive
        # interactive use) get a CRITICAL relevant-tools section plus an
        # IMPORTANT background section, both with full descriptions. Modes
        # that opt out (autonomous: active/singularity) get the full unfiltered
        # manifest as a single CRITICAL section — the filter has cold-start
        # pathology under no learned signal and produces near-random subsets
        # that cause tool hallucination.
        use_filter = self._tool_index is not None and getattr(request.mode, "uses_tool_relevance_filter", False)
        if use_filter:
            relevant, background = self._tool_index.get_relevant_tools(question_text)
            # The learned index answers from everything it has ever seen;
            # only what the loop actually advertises (mode roster, minus what
            # the executor refuses — D82) may reach the prompt.
            roster = set(request.available_tools)
            relevant = [t for t in relevant if t in roster]
            background = [t for t in background if t in roster]
            request.surfaced_tools = relevant
            relevant_section = build_tools_section_filtered(request, relevant, mode_name)
            budgeter.add(
                "tools",
                relevant_section,
                SectionPriority.CRITICAL,
                truncatable=True,
                min_tokens=50,
                truncate_fn=lambda c, m: _truncate_tool_guidance(c, m, counter),
                source="data",
                header=None,
            )
            if background:
                bg_section = build_tools_section_filtered(request, background, mode_name)
                bg_section = bg_section.replace(
                    "=== Available Tools ===",
                    "=== Additional Tools ===",
                    1,
                )
                budgeter.add(
                    "tools_background",
                    bg_section,
                    SectionPriority.IMPORTANT,
                    truncatable=True,
                    min_tokens=50,
                    truncate_fn=lambda c, m: _truncate_tool_guidance(c, m, counter),
                    source="data",
                    header=None,
                )
        else:
            # Unfiltered manifest (autonomous modes incl. cradle). The scene
            # roster is stable WITHIN a narrative phase — it activates new
            # entities only at act boundaries — so it joins the cacheable
            # prefix, but as a PHASE-SCOPED section: the budgeter emits it
            # after every session-stable section, so an encounter boundary
            # (a DM campaign's ``choose`` description carries the current
            # options; entities come and go) invalidates only the tail of the
            # cached prefix instead of everything behind it. NOTE: if
            # imagination / sense_tools churn the roster per-tick, the tail
            # misses every call; the Phase 1d smoke validation must confirm
            # cache_read>0 on a real cradle run. The relevance-FILTERED path
            # above stays dynamic (its subset depends on per-turn question_text).
            budgeter.add(
                "tools",
                build_tools_section(request, mode_name=mode_name),
                SectionPriority.CRITICAL,
                truncatable=True,
                min_tokens=50,
                truncate_fn=lambda c, m: _truncate_tool_guidance(c, m, counter),
                cacheable=True,
                phase_scoped=True,
                source="data",
                header=None,
            )

        # EXPERIMENTAL — hallucination-hint section (empty when feature off
        # or no failures recorded). See build_failed_tools_section docstring.
        failed_section = build_failed_tools_section(request)
        if failed_section:
            budgeter.add(
                "failed_tools",
                failed_section,
                SectionPriority.CRITICAL,
                source="data",
                header=None,
            )
        planning_correction = build_planning_correction(request)
        if planning_correction:  # a retry after the model's own mistake (narrator reliability)
            budgeter.add(
                "planning_correction",
                "=== Correction ===\n" + planning_correction,
                SectionPriority.CRITICAL,
                source="builder",
            )

        # The workspace/CWD manifest and the file-operation guidance (below,
        # ``coding_guidelines``) describe tools. An agent whose roster has no
        # file tool — an embodied DM/cradle AUT, a sandboxed console agent —
        # gets neither: the manifest is a per-turn cache invalidator (it
        # re-scans the tree) and both are pure noise to a body in a world.
        manifest_parts = (
            build_workspace_manifest_sections(
                mode_name=mode_name, cwd=effective_cwd, tools=set(request.available_tools)
            )
            if has_file_tools(request)
            else []
        )
        is_singularity = mode_name == "singularity"
        for manifest_header, manifest_body in manifest_parts:
            budgeter.add(
                "workspace_manifest",
                manifest_body,
                SectionPriority.CRITICAL,
                truncatable=is_singularity,
                min_tokens=80 if is_singularity else 0,
                truncate_fn=((lambda c, m: _truncate_manifest(c, m, counter)) if is_singularity else None),
                source="data",
                header=manifest_header,
            )

        if is_rt and "internet_search" in request.available_tools:  # a hint names only a tool the agent has
            hint = ">>> REAL-TIME DATA NEEDED <<<\n"
            if request.autonomy_level == AutonomyLevel.PLANNING:
                hint += "Propose using 'internet_search' and ask for approval."
            else:
                hint += "Use 'internet_search' tool directly."
            budgeter.add("realtime_hint", hint, SectionPriority.CRITICAL, source="builder")

    @staticmethod
    def _add_pfc_preamble_section(
        budgeter: PromptBudgeter,
        request: LLMRequest,
    ) -> None:
        """PFC deliberation preamble — frames the agent as a deliberative entity.

        Injected whenever the agent is in a context where deliberation can
        happen: simulation mode, or any bio-signal present on the context.
        Must be present even on cold-start turns where enrichment returned
        nothing — otherwise the agent defaults to generic task-mode reasoning
        ("I need to...") without the inner monologue structure.
        """
        if request.deliberation_available is False:  # nothing would continue the thought (#1052)
            return
        ctx = request.context
        # Check for any bio-stack signal, including sim mode
        in_sim = False
        try:
            from maxim.simulation.sim_logger import _sim_active

            in_sim = _sim_active
        except ImportError:
            pass
        has_bio_signal = (
            in_sim
            or ctx.bio_enrichment_context
            or getattr(ctx, "deliberation_transcript", None)
            or ctx.working_memory_thoughts
            or ctx.causal_context
            or ctx.motor_programs
        )
        if has_bio_signal:
            budgeter.add(
                "pfc_preamble",
                build_pfc_preamble(set(request.available_tools)),
                SectionPriority.IMPORTANT,
                cacheable=True,
                source="builder",
            )

    @staticmethod
    def _add_acting_coach_section(
        budgeter: PromptBudgeter,
        request: LLMRequest,
        *,
        counter: Any,
    ) -> None:
        """Acting Coach: meta-prompt for affordance exploration (B3).

        Composes the acting coach section from config + body_state, then adds its
        experience-derived layers (NAc annotations, cerebellum predictions) as their
        own PRIVATE sections (owner decision 2026-12-01). None suppresses the base
        exploration directive.
        """
        if request.acting_coach is None:
            return
        from maxim.prompts.acting_coach import compose_acting_coach_section, compose_experience_sections

        coach_text = compose_acting_coach_section(
            request.acting_coach,
            available_tools=request.available_tools,
            body_state=request.context.body_state,
        )
        if coach_text:
            budgeter.add(
                "acting_coach",
                coach_text,
                SectionPriority.CRITICAL,
                source="data",
                header=None,
            )
        for name, header, body in compose_experience_sections(
            request.acting_coach,
            available_tools=request.available_tools,
            causal_context=request.context.causal_context,
            motor_programs=request.context.motor_programs,
        ):  # PRIVATE sections (memory_contents), rendered by identity; whole entries cut from the tail
            budgeter.add(
                name,
                body,
                SectionPriority.CRITICAL,
                truncatable=True,
                min_tokens=30,
                truncate_fn=lambda c, max_tok: _truncate_whole_entries(c, max_tok, counter),
                source="data",
                header=header,
            )

    @staticmethod
    def _add_entity_context_section(
        budgeter: PromptBudgeter,
        request: LLMRequest,
    ) -> None:
        """Entity context: auto-composed strategy from the SEM entity spec.

        Summarises sensors, affordance descriptions, and failure trigger
        conditions so the AUT knows what physical capabilities it has and
        when they might fail — without requiring the agent to discover
        everything through trial and error.
        """
        entity_spec = getattr(request, "entity_spec", None)
        if entity_spec is None:
            return

        header, text = build_entity_context_section(entity_spec)
        if text:
            # Composed from the session-fixed entity_spec → stable prefix.
            budgeter.add(
                "entity_context",
                text,
                SectionPriority.IMPORTANT,
                cacheable=True,
                source="data",
                header=header,
            )

    @staticmethod
    def _add_cluster_bias_annotation_section(
        budgeter: PromptBudgeter,
        request: LLMRequest,
    ) -> None:
        """Cluster-bias annotation (Wire-A, 0.9.1 Stage 2).

        Renders agent-wide aggregated NAc reward bias per tool as a
        structured prompt block, so the LLM proposer can read
        substrate-acquired signal across percept regimes the substrate
        didn't directly drill. The interim signal-surfacing fix for
        the Roy-2c finding (cluster wire has right tool keys, wrong
        cluster keys).

        Populated upstream by the agent loop at LLM-submission time
        (``StructuredContext.cluster_bias_annotations``). This helper
        only renders; it does NOT call NAc directly. Empty / None
        context skips the section silently.

        Env-var gate ``MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION=1`` (read
        at the agent-loop producer site, not here) disables population,
        which manifests here as a None field and the section is
        skipped. This indirection means the prompt-builder unit tests
        don't need env-var fixtures — they just exercise the section
        composer with a populated list.
        """
        biases = getattr(request.context, "cluster_bias_annotations", None)
        if not biases:
            return

        from maxim.prompts.cluster_bias_annotation import compose_cluster_bias_annotation_section

        # S1 credit-source provenance rides the same context object; the
        # composer joins on the raw tool signature. None → pre-S1 format.
        sources = getattr(request.context, "cluster_bias_sources", None)
        text = compose_cluster_bias_annotation_section(biases, sources)
        if text:
            budgeter.add(
                "cluster_bias_annotations",
                text,
                SectionPriority.IMPORTANT,
                source="data",
                header=None,
            )

    @staticmethod
    def _add_grayscale_tools_section(
        budgeter: PromptBudgeter,
        request: LLMRequest,
    ) -> None:
        """Grayscale tools (W1 sense_tool_registry MVP).

        Renders SEM-derived tools the substrate has accumulated a non-
        zero reward bias for but that are NOT in the active scene
        roster. Surfaces "knowable but absent" tools so the LLM can
        reason about reaching for an equivalent active tool. Fix for
        the Roy-3a-retry symptom (substrate-favored tool silently
        invisible to the LLM when its target entity was absent).

        Populated upstream by the agent loop at LLM-submission time
        (``StructuredContext.grayscale_tool_annotations``). This helper
        only renders; it does NOT call NAc or the tool registry. Empty
        / None context skips the section silently — cold-start agents
        and scenes where every biased tool is already active render no
        block.

        See [docs/plans/deferred/sense_tool_registry.md] § "Phase 3".
        """
        annotations = getattr(request.context, "grayscale_tool_annotations", None)
        if not annotations:
            return

        from maxim.prompts.grayscale_tools_annotation import compose_grayscale_tools_section

        text = compose_grayscale_tools_section(annotations)
        if text:
            budgeter.add(
                "grayscale_tools",
                text,
                SectionPriority.IMPORTANT,
                source="data",
                header=None,
            )

    def _add_guidance_sections(
        self,
        budgeter: PromptBudgeter,
        request: LLMRequest,
        clock: tuple[str, str] | None,
    ) -> None:
        """Tool guidance + datetime + cost budget. Mostly IMPORTANT priority."""
        mode_name = request.mode.name
        is_embodied = bool(getattr(request, "is_embodied", False))
        # Tool guidance depends only on mode_name + is_embodied (fixed per
        # session) → cacheable prefix. datetime is per-call wall-clock → dynamic.
        budgeter.add(
            "tool_guidance_core",
            build_tool_guidance_core(mode_name=mode_name, is_embodied=is_embodied, tools=set(request.available_tools)),
            SectionPriority.IMPORTANT,
            cacheable=True,
            source="builder",
        )
        budgeter.add(
            "tool_guidance_extended",
            build_tool_guidance_extended(
                mode_name=mode_name, is_embodied=is_embodied, tools=set(request.available_tools)
            ),
            SectionPriority.NICE_TO_HAVE,
            cacheable=True,
            source="builder",
        )
        if clock is not None:  # a port that declares no calendar renders no datetime section (I1)
            budgeter.add("datetime", build_datetime_section(*clock), SectionPriority.IMPORTANT, source="builder")

        budget_context = self.build_budget_context()
        if budget_context:
            budgeter.add("budget_context", budget_context, SectionPriority.NICE_TO_HAVE, source="builder")

    def _add_context_sections(
        self,
        budgeter: PromptBudgeter,
        request: LLMRequest,
        question_text: str,
    ) -> None:
        """Conversation history, context pool, protocols, carryover, prefetch, coding guidelines."""
        counter = self._token_counter

        if request.conversation_history_text:
            # Scale conversation depth with available context. Embodied
            # agents (acting_coach present) compete with bio sections for
            # budget, so the multiplier is smaller; non-embodied passive
            # agents can afford more history. The budgeter will further
            # truncate under pressure (truncatable=True below), so this
            # is the upper bound, not a guaranteed quota.
            if getattr(request, "acting_coach", None):
                max_conv_turns = min(12, max(3, self._n_ctx // 2000))
            else:
                max_conv_turns = min(20, max(6, self._n_ctx // 800))
            conv_text = _compact_conversation(request.conversation_history_text, max_conv_turns)
            budgeter.add(
                "conversation",
                conv_text,
                SectionPriority.IMPORTANT,
                truncatable=True,
                min_tokens=50,
                truncate_fn=lambda c, m: _truncate_conversation(c, m, counter),
                source="data",
                header=CONVERSATION_HEADER,
            )

        if request.context_pool_text:
            budgeter.add(
                "context_pool",
                request.context_pool_text,
                SectionPriority.IMPORTANT,
                truncatable=True,
                min_tokens=30,
                truncate_fn=lambda c, m: _truncate_context_pool(c, m, counter),
                source="data",
                header=CONTEXT_POOL_HEADER,
            )

        if request.protocol_context:
            budgeter.add(
                "active_protocols",
                request.protocol_context,
                SectionPriority.IMPORTANT,
                source="data",
                header=ACTIVE_PROTOCOLS_HEADER,
            )

        carryover_text = self._reasoning_carryover.get_prompt_body()
        if carryover_text:
            budgeter.add(
                "reasoning_carryover",
                carryover_text,
                SectionPriority.IMPORTANT,
                truncatable=True,
                min_tokens=30,
                truncate_fn=lambda c, m: _truncate_reasoning_carryover(c, m, counter),
                source="data",
                header=ReasoningCarryover.PROMPT_HEADER,
            )

        if request.prefetch_context:
            prefetch = request.prefetch_context
            if request.skip_exploration:
                # Builder text appended to data: gated here, since the section is source="data" (#1042).
                prefetch += "\n\n" + gate_on_roster(
                    "!" * 50
                    + "\n!!! ONE-CALL MODE: WRITE DIRECTLY !!!\n"
                    + "!" * 50
                    + "\n\nFile discovery is COMPLETE. Do NOT use 'glob' or 'read_file'."
                    + "\nProceed DIRECTLY to your action:"
                    + "\n- For EXISTING file: write_file with overwrite=True"
                    + "\n- For NEW file: write_file (no overwrite needed)"
                    + "\n\nYour response should be the write_file action, NOT exploration.",
                    set(request.available_tools),
                )
            priority = _prefetch_priority(prefetch)
            budgeter.add(
                "prefetch_context",
                prefetch,
                priority,
                truncatable=True,
                min_tokens=50,
                truncate_fn=lambda c, m: _truncate_context_pool(c, m, counter),
                source="data",
                header=None,
            )

        # Coding guidelines: prefer the user's question text, fall back to
        # pending_modification. Only when the roster can act on them — the
        # workspace reminder is unconditional inside build_coding_context and
        # the glob guide fires on the word "pattern", so an arena narration
        # ("study his patterns") used to buy ~600 tokens of file guidance for
        # an agent with no file tools (P21 measurement, sandbox plan).
        guidelines_text = question_text
        if not guidelines_text and request.pending_modification:
            guidelines_text = request.pending_modification.get("user_modification", "")
        if guidelines_text and has_file_tools(request):
            coding_context = build_coding_context(guidelines_text, include_sandbox_reminder=True, max_guidelines=2)
            if coding_context:
                budgeter.add("coding_guidelines", coding_context, SectionPriority.IMPORTANT, source="builder")

        # Foundational (the packaged Constitution's Runtime Preamble only, D32; never a workspace file, #1752) and
        # the mode's static context_prompt are session-stable → cacheable prefix.
        budgeter.add(
            "foundational",
            _load_foundational_context(),
            SectionPriority.IMPORTANT,
            cacheable=True,
            source="data",
            header=None,
        )
        if request.mode.context_prompt:
            budgeter.add(
                "mode_context",
                request.mode.context_prompt,
                SectionPriority.NICE_TO_HAVE,
                cacheable=True,
                source="builder",
            )

    @staticmethod
    def _add_perception_sections(
        budgeter: PromptBudgeter,
        request: LLMRequest,
    ) -> None:
        """Current observation, recent speech, agent states, recent outcomes, body state."""
        context = request.context

        if context.current_percept:
            percept = context.current_percept
            obs_text = build_observation_section(percept)
            if obs_text:
                budgeter.add(
                    "observation", obs_text, SectionPriority.IMPORTANT, source="data", header=OBSERVATION_HEADER
                )
            budgeter.add(
                "heard_now", heard_now_body(percept), SectionPriority.IMPORTANT, source="data", header=HEARD_NOW_HEADER
            )
            budgeter.add(
                "input_now", input_now_body(percept), SectionPriority.IMPORTANT, source="data", header=INPUT_NOW_HEADER
            )

        if context.detected_speech:
            # Each line tagged by the origin at its own position, zipped before the window (#1943, P1)
            pairs = with_origins(context.detected_speech, getattr(context, "detected_speech_origins", None))[-3:]
            speech_lines = [sourced_line(speech[:100], origin, lead="-") for speech, origin in pairs]
            budgeter.add(
                "speech", "\n".join(speech_lines), SectionPriority.NICE_TO_HAVE, source="data", header=SPEECH_HEADER
            )

        if request.agent_states:
            state_lines: list[str] = []  # the body; AGENT_STATES_HEADER is passed apart
            for state in request.agent_states[-5:]:
                agent_name = state.get("agent", "unknown")
                agent_state = state.get("state", "unknown")
                goal = state.get("goal", "")
                state_lines.append(f"- {agent_name}: {agent_state}" + (f" (goal: {goal})" if goal else ""))
            budgeter.add(
                "agent_states",
                "\n".join(state_lines),
                SectionPriority.NICE_TO_HAVE,
                source="data",
                header=AGENT_STATES_HEADER,
            )

        if request.recent_outcomes:
            outcome_lines: list[str] = []
            for outcome in request.recent_outcomes[-3:]:
                tool = safe_tool_name(outcome.get("tool", "?"))  # a model-proposed name, cleaned (#1519)
                success = "succeeded" if outcome.get("success") else "failed"
                result = str(outcome.get("result") or "")[:50]
                outcome_lines.append(
                    f"- {tool}: {success}" + (f" ({_outcome_result(outcome, result)})" if result else "")
                )
            budgeter.add(
                "recent_outcomes",
                "\n".join(outcome_lines),
                SectionPriority.IMPORTANT,
                source="data",
                header=RECENT_OUTCOMES_HEADER,
            )

        # Body state (interoception — always present when embodied)
        if context.body_state:
            header = getattr(context, "body_state_header", "")  # the producer's, passed apart (#1753)
            budgeter.add(
                "body_state",
                context.body_state,
                SectionPriority.CRITICAL,
                source="data",
                header=header if isinstance(header, str) and header else BODY_STATE_HEADER,
            )

        # Bio-enrichment (L1): focused bio-system associations for current percept.
        # Suppressed when a deliberation transcript is present — the current
        # cycle's enrichment already appears as the last transcript entry.
        # Rendering it twice wastes budget and confuses the LLM.
        has_transcript = bool(getattr(context, "deliberation_transcript", None))
        if context.bio_enrichment_context and not has_transcript:
            budgeter.add(
                "bio_enrichment",
                context.bio_enrichment_context,
                SectionPriority.IMPORTANT,
                truncatable=True,
                min_tokens=30,
                truncate_fn=lambda c, m: "\n".join(c.split("\n")[: max(1, m // 15 - 1)]),
                source="data",
                header=BIO_ENRICHMENT_HEADER,
            )

        # Auto-sense: passive perception of surroundings + body state.
        # Injected by the agent loop's auto-sense sweep (section 1.15).
        _auto_sense = getattr(context, "auto_sense_context", "") or ""
        if _auto_sense:
            budgeter.add(
                "auto_sense",
                _auto_sense,
                SectionPriority.IMPORTANT,
                truncatable=True,
                min_tokens=30,
                truncate_fn=lambda c, m: "\n".join(c.split("\n")[: max(1, m // 15 - 1)]),
                source="data",
                header=AUTO_SENSE_HEADER,
            )

    def _add_deliberation_transcript_section(
        self,
        budgeter: PromptBudgeter,
        context: Any,
        response_reserve: int,
    ) -> None:
        """Deliberation transcript: accumulating reasoning+enrichment from multi-cycle PFC.

        Only rendered when a multi-cycle deliberation ran (cycles 2+).
        Budget is proportional to n_ctx to avoid crowding out other
        sections on small-context models: min(2000, available * 0.3).
        Truncation drops oldest entries first (most recent reasoning
        is most valuable).
        """
        transcript = getattr(context, "deliberation_transcript", None)
        if not transcript:
            return
        counter = self._token_counter
        available = max(0, self._n_ctx - response_reserve - 100)
        max_tokens = min(2000, int(available * 0.3))
        if max_tokens < 50:
            return

        lines: list[str] = []
        for i, entry in enumerate(transcript, 1):
            lines.append(f"\n[Cycle {i}]")
            lines.append(_whole_frames(entry))  # per item (rule 2): the loop stores cut enrichment text here
        text = "\n".join(lines)  # the body: starts with "\n[Cycle 1]", so parts[0] below is "" (no header)

        def _truncate_transcript(content: str, max_tok: int) -> str:
            """Drop oldest cycle entries first."""
            parts = content.split("\n[Cycle ")
            if len(parts) <= 2:
                return content[: max_tok * 4]  # rough char approx
            while len(parts) > 2 and counter.count_tokens(content) > max_tok:
                parts.pop(1)  # drop oldest (index 1 — index 0 is the empty text before the first cycle)
                content = parts[0] + "\n[Cycle " + "\n[Cycle ".join(parts[1:])
            return content

        budgeter.add(
            "deliberation_transcript",
            text,
            SectionPriority.IMPORTANT,
            truncatable=True,
            min_tokens=50,
            truncate_fn=_truncate_transcript,
            source="data",
            header=DELIBERATION_HEADER,
        )

    def _add_accompanying_followup_sections(self, budgeter: PromptBudgeter, request: LLMRequest) -> None:
        """A tool result that arrived in the same tick as the new input this request answers (#835, #1721; owner
        2026-12-18): shown as the follow-up prompt shows a result, typed, never as an input. The query it answered
        under ``=== Original Request ===`` labelled by who said it (``_request_body``), then the already-framed result
        under its tool's ``=== Tool Result (<level>) ===`` header (the one ``cloud_redaction`` classifies) with the
        frame rule above it. Both are budgeted data sections (IMPORTANT): a large page is dropped whole rather than
        overflowing the context, and the budgeter logs a drop by section name only."""
        followup = request.accompanying_followup
        if followup is None:
            return
        from maxim.utils.content_safety import TOOL_OUTPUT_RULE

        budgeter.add(
            "accompanying_followup_request",
            _request_body(followup.query, followup.query_origin) if followup.query else "",
            SectionPriority.IMPORTANT,
            source="data",
            header=ORIGINAL_REQUEST_HEADER,
        )
        # A hard rejection's follow-up (#1413) says, outside the frame, that the tool did not run, as the refused
        # follow-up prompt does; otherwise the policy's words would read as the tool's output (#835 review).
        refused = (
            f"Your action '{followup.tool}' was REFUSED by the safety policy. It did not run.\n"
            if followup.followup_type == "refused"
            else ""
        )
        budgeter.add(
            "accompanying_tool_result",
            f"{refused}{TOOL_OUTPUT_RULE}\n{followup.framed_result}",
            SectionPriority.IMPORTANT,
            source="data",
            header=tool_result_header(followup.tool),
        )

    @staticmethod
    def _add_working_memory_section(
        budgeter: PromptBudgeter,
        context: Any,
    ) -> None:
        """Working memory THOUGHT entries from prior deliberation cycles.

        Renders recent THOUGHT entries so the LLM sees accumulated reasoning
        and bio-system associations from prior cycles.  400 token budget,
        truncatable.  Distinct from bio_enrichment (current cycle) — this
        shows *prior* cycles' enrichment summaries.

        When a deliberation transcript is present (multi-cycle), THOUGHT
        rendering defers to the transcript section — the transcript is a
        richer, ordered representation of the same information.
        """
        # When transcript is present, it subsumes the thoughts section
        if getattr(context, "deliberation_transcript", None):
            return
        thoughts = getattr(context, "working_memory_thoughts", None)
        if not thoughts:
            return
        lines: list[str] = []
        for thought in thoughts[-6:]:  # Last 6 entries (covers 2 full 3-cycle deliberations)
            # Per item (rule 2): a thought cut through a recalled frame loses the partial frame, not its neighbours.
            thought = _whole_frames(thought[:200])
            if thought.strip():
                lines.append(f"- {thought}")
        if not lines:
            return
        budgeter.add(
            "working_memory_thoughts",
            "\n".join(lines),
            SectionPriority.IMPORTANT,
            truncatable=True,
            min_tokens=30,
            truncate_fn=lambda c, m: "\n".join(c.split("\n")[: max(1, m // 20 - 1)]),
            source="data",
            header=PRIOR_REASONING_HEADER,
        )

    @staticmethod
    def _add_relevant_memories_section(budgeter: PromptBudgeter, context: Any) -> None:
        """Episodic recalls, a private section (header-separate), each recalled summary framed external
        (#1519). Dormant with ``_add_memory_sections``."""
        if not context.relevant_memories:
            return
        budgeter.add(
            "relevant_memories",
            _render_relevant_memories(context.relevant_memories),
            SectionPriority.IMPORTANT,
            truncatable=True,
            min_tokens=50,
            truncate_fn=lambda c, m: "\n".join(c.split("\n")[: max(1, m // 20 - 1)]),
            source="data",
            header=RELEVANT_MEMORIES_HEADER,
        )

    @staticmethod
    def _add_memory_sections(
        budgeter: PromptBudgeter,
        context: Any,
        *,
        tools: set[str],
        counter: Any,
    ) -> None:
        """Episodic recalls, ATL concepts, semantic knowledge, causal predictions, motor programs, statistics.
        Dormant since 2026-10-06 (memory sections unfed; see MemoryAgent._run_parallel_memory_queries, #845).
        Every stored text these sections show (the ``_render_*`` helpers) is framed external, so a revival
        cannot reopen the stored-injection channel (#1519, #1516 F15)."""
        PromptBuilder._add_relevant_memories_section(budgeter, context)
        important, critical = SectionPriority.IMPORTANT, SectionPriority.CRITICAL
        for name, header, items, render, priority in (
            ("concept_context", CONCEPTS_HEADER, context.concept_context, _render_concepts, important),
            (
                "knowledge_context",
                KNOWLEDGE_HEADER,
                context.knowledge_context,
                _render_knowledge,
                important,
            ),
            ("causal_context", CAUSAL_HEADER, context.causal_context, _render_causal, critical),
            ("valence_context", VALENCE_HEADER, context.valence_context, _render_valence, critical),
            (
                "motor_programs",
                MOTOR_PROGRAMS_HEADER,
                context.motor_programs,
                _render_motor_programs,
                important,
            ),
        ):
            if items:  # PRIVATE sections (memory_contents), rendered by identity: the header apart from the body
                budgeter.add(
                    name,
                    render(items),
                    priority,
                    truncatable=True,
                    min_tokens=30,
                    truncate_fn=lambda c, max_tok: _truncate_whole_entries(c, max_tok, counter),
                    source="data",
                    header=header,
                )

        if context.statistical_context and context.active_pattern_count > 0:
            stat_lines = [context.statistical_context]  # the body; its header is passed apart (#1753)
            # A suggestion names a tool call: only ones the agent has (#1042).
            suggestions = [
                sg for sg in getattr(context, "statistical_suggestions", []) if sg.get("tool_call", "math") in tools
            ]
            if suggestions:
                stat_lines.append("Recommended analyses (ranked by priority):")
                for i, s in enumerate(suggestions[:3], 1):
                    stat_lines.append(
                        f"  {i}. {s.get('tool_call', 'math')} {s.get('operation', '?')} "
                        f"on {s.get('metric', '?')} [{s.get('data_type', '?')}] — "
                        f"{s.get('rationale', '')}"
                    )
            elif "math" in tools:
                stat_lines.append(
                    "Use 'math' tool to investigate patterns (assess_randomness, analyze, recall_memory)."
                )
            if "internet_search" in tools:
                stat_lines.append("Use 'internet_search' to research unfamiliar patterns or analysis techniques.")
            # Data (the patterns) with builder lines gated inline above.
            budgeter.add(
                "statistical_patterns",
                "\n".join(stat_lines),
                SectionPriority.NICE_TO_HAVE,
                source="data",
                header=f"=== Statistical Patterns ({context.active_pattern_count} active) ===",
            )

    def _build_followup_prompt(self, followup: FollowupView, *, tools: set[str] | None = None) -> str:
        """Build a prompt to handle a tool follow-up from its structured view (#1943, P3: never parsed back out of
        text). With ``tools`` (the agent's roster, #1042): the "choose your next tool" template lists them, and a
        template that would tell the agent to use 'respond' is not used for an agent without 'respond'.

        The view's result is already framed and its tool name already safe (``runtime.loop_submit.followup_view``).
        The query the follow-up answers is its own headed section (``ORIGINAL_REQUEST_HEADER``, ``_request_body``),
        labelled by who said it, so a voice request's words reach the follow-up labelled and cannot forge a line."""
        respond_ok = tools is None or "respond" in tools
        followup_type, tool_name, mode_name = followup.followup_type, followup.tool, followup.mode
        query_section = original_request_section(followup.query, followup.query_origin)

        # State the frame rule ABOVE the (framed) tool output, in every follow-up template (#823).
        from maxim.utils.content_safety import TOOL_OUTPUT_RULE

        result = f"{TOOL_OUTPUT_RULE}\n{followup.framed_result}"
        # Every template shows the result as a section of its own, headed by its tool's sensitivity
        # (utils/cloud_redaction.py ``tool_result_header``: an unknown tool is private).
        section = render_headed_section(tool_result_header(tool_name), result)

        if followup_type == "refused":
            return self._build_refused_prompt(tool_name, query_section, section, tools=tools)
        if followup_type == "process" or not respond_ok:
            return self._build_process_prompt(tool_name, query_section, section, tools=tools)
        elif followup_type == "engage":
            return self._build_engage_prompt(tool_name, query_section, section, mode_name)
        else:
            return self._build_respond_prompt(tool_name, query_section, section)

    def _build_process_prompt(
        self, tool_name: str, query_section: str, section: str, *, tools: set[str] | frozenset[str] | None = None
    ) -> str:
        """The "choose your next tool" follow-up, around the result's rendered ``section``. With ``tools`` (#1042): its
        instructions name only those tools and it ends with the agent's own tool list; ``tool_name`` "" is a
        follow-up that names no tool ("your last tool")."""
        respond_ok = tools is None or "respond" in tools
        done = "use 'respond' to inform the user" if respond_ok else "say so with one of your tools (listed below)"
        done_batched = "Use 'respond'" if respond_ok else "Say so with one of your tools (listed below)"
        ran = f"'{tool_name}'" if tool_name else "your last tool"
        source = tool_name or "your last tool"
        is_batched = tool_name == "batched_exploration"  # never keyed on result text (#823: a page could forge it)

        if is_batched:
            batched_instructions = gate_on_roster(
                f"""=== Instructions ===
You now have complete context from the batched exploration. Based on ALL the results above:

1. If modifying a file: Use 'write_file' with the COMPLETE updated content
   - Include overwrite=True for existing files
   - Incorporate patterns/conventions from related files you read

2. If creating a new file: Use 'write_file' with appropriate content

3. If task is already complete or you need to inform the user: {done_batched}

4. If you need more information: Request additional tools (but batching should have provided enough)""",
                tools,
            )
            prompt = f"""You completed batched exploration. Now analyze ALL results and make your final action.

{query_section}

{section}

{batched_instructions}

Respond with JSON:
{{"action": {{"tool_name": "<tool>", "params": {{...}}}}, "confidence": 0.9, "reasoning": "your_reasoning"}}"""
        else:
            prompt = f"""You just executed {ran}. Analyze the results and decide your next action.

{query_section}

Results from {source}:
{section}

=== Instructions ===
Based on these results, determine your next action:
- If the task is complete, {done}
- If more steps are needed, choose the appropriate tool
- Extract relevant information to inform your decision

Respond with JSON:
{{"action": {{"tool_name": "<next_tool>", "params": {{...}}}}, "confidence": 0.9, "reasoning": "your_reasoning"}}"""

        own = build_own_tools_section(tools) if tools is not None else ""
        return f"TOOL_PROMPT|{prompt}\n\n{own}" if own else f"TOOL_PROMPT|{prompt}"

    def _build_refused_prompt(
        self, tool_name: str, query_section: str, section: str, *, tools: set[str] | frozenset[str] | None = None
    ) -> str:
        """The follow-up after a hard rejection (#1413): the tool did NOT run, and the instruction to choose another
        way is stated here, outside the tool-output frame (a framed instruction is data the model is told to ignore).
        Like the process prompt, it names only the agent's tools and ends with its own tool list (#1042)."""
        respond_ok = tools is None or "respond" in tools
        reply = (
            "use 'respond' to tell the user what you can do instead"
            if respond_ok
            else "say so with one of your tools (listed below)"
        )
        refused = f"'{tool_name}'" if tool_name else "your last tool"
        prompt = f"""Your last action, {refused}, was REFUSED by the safety policy. It did not run, and it is not available here.

{query_section}

The refusal:
{section}

=== Instructions ===
Do not propose {refused} again. Either choose one of your allowed tools that can answer the request, or {reply}.

Respond with JSON:
{{"action": {{"tool_name": "<tool>", "params": {{...}}}}, "confidence": 0.9, "reasoning": "your_reasoning"}}"""
        own = build_own_tools_section(tools) if tools is not None else ""
        return f"TOOL_PROMPT|{prompt}\n\n{own}" if own else f"TOOL_PROMPT|{prompt}"

    def _build_respond_prompt(self, tool_name: str, query_section: str, section: str) -> str:
        prompt = f"""You completed an internet search. Synthesize the results into a helpful response.

{query_section}

Search Results:
{section}

=== Instructions ===
Extract the most relevant information from the search results and answer the user's question clearly.

IMPORTANT: You MUST use the "respond" tool. Do NOT use any other tool name.

Example JSON format:
{{"action": {{"tool_name": "respond", "params": {{"message": "YOUR ANSWER HERE"}}}}, "confidence": 0.9, "reasoning": "synthesized_search_results"}}

Your response (use tool_name "respond"):"""

        return f"TOOL_PROMPT|{prompt}"

    def _build_engage_prompt(self, tool_name: str, query_section: str, section: str, mode_name: str) -> str:
        clock = calendar_strings(self._port)
        # Under a port that declares no calendar the date block is left out whole (I1).
        date_block = (
            f'CURRENT DATE: {clock[0]} at {clock[1]}\n(Use this date context when interpreting results about "today" or'
            " recent events)\n\n"
            if clock
            else ""
        )

        if mode_name == "active-assistance":
            engagement_instruction = (
                "Be proactive and suggest 2-3 relevant follow-up options the user might find helpful."
            )
        elif mode_name == "observe":
            engagement_instruction = (
                "Keep your response informative but concise. Only offer one follow-up if highly relevant."
            )
        else:
            engagement_instruction = "Optionally offer 1-2 relevant follow-up questions or related information."

        prompt = f"""You just completed an internet search. Synthesize the results into a helpful response for the user.

{date_block}{query_section}

Search Results:
{section}

=== Instructions ===
1. Extract the relevant information from the search results above
2. Provide a clear, direct answer to the user's question
3. {engagement_instruction}
4. If results seem outdated or incomplete, acknowledge this

IMPORTANT: You MUST use the "respond" tool to reply to the user. Do NOT use any other tool name.

Example JSON format (COPY THIS STRUCTURE EXACTLY):
{{"action": {{"tool_name": "respond", "params": {{"message": "The Broncos beat the Bills 31-7 in the AFC Divisional playoff. Would you like details on the top performers?"}}}}, "confidence": 0.9, "reasoning": "synthesized_search_results"}}

Your response (use tool_name "respond"):"""

        return f"TOOL_PROMPT|{prompt}"


# ── PromptBuilder._add_memory_sections' renderers (Dormant since 2026-10-06, #845) ──────────────────────────────────
# Each shows a stored record's free text (what an episode heard, its goal and action, a concept's or association's
# name, a definition, a causal event and outcome, a motor program's name, steps and risks) only framed external
# (#1519, #1516 F15): the numbers and labels beside it are the agent's own.


def _render_relevant_memories(memories: list[Any]) -> str:
    """The recalled memories, as the section body: the header (``RELEVANT_MEMORIES_HEADER``) is passed apart."""
    lines: list[str] = []
    for mem in memories[:8]:
        content = mem.get("content", {})
        source = mem.get("source", "episodic")
        salience = mem.get("salience", 0.0)
        parts = []
        if content.get("goal"):
            parts.append(f"goal: {content['goal']}")
        if content.get("action"):
            parts.append(f"action: {content['action']}")
        if content.get("success") is not None:
            parts.append("succeeded" if content["success"] else "failed")
        if content.get("transcript"):
            parts.append(f'"{content["transcript"][:80]}"')
        summary = ", ".join(parts) if parts else str(content)[:80]
        lines.append(f"- [{source}, salience={salience:.2f}] {frame_external('recalled_memory', summary)}")
        for pred in (mem.get("predictions") or [])[:2]:
            pred_tool = pred.get("tool", "?")
            pred_success = pred.get("success", "?")
            pred_conf = pred.get("confidence", 0)
            lines.append(f"  prediction: {pred_tool} (success={pred_success}, confidence={pred_conf:.2f})")
    return "\n".join(lines)


def _render_relations(entry: dict[str, Any], label: str) -> list[str]:
    return [
        f"  → {rel.get('type', '?')} {frame_external(label, str(rel.get('target', '?')))}"
        for rel in entry.get("relationships", [])[:2]
    ]


def _render_concepts(concepts: list[Any]) -> str:
    lines: list[str] = []  # the body; CONCEPTS_HEADER is passed apart
    for concept in concepts[:5]:
        name = frame_external("recalled_concept", str(concept.get("name", "?")))
        category = concept.get("category", "?")
        confidence = concept.get("confidence", 0)
        episodes = concept.get("episode_count", 0)
        lines.append(f"- {name} ({category}, confidence={confidence:.2f}, episodes={episodes})")
        lines.extend(_render_relations(concept, "recalled_concept"))
    return "\n".join(lines)


def _render_knowledge(entries: list[Any]) -> str:
    lines: list[str] = []  # the body; KNOWLEDGE_HEADER is passed apart
    for entry in entries[:5]:
        text = frame_external("recalled_knowledge", f"{entry.get('concept_name', '?')}: {entry.get('definition', '')}")
        lines.append(f"- {text} ({entry.get('source_layer', '?')}, confidence={entry.get('confidence', 0):.2f})")
        lines.extend(_render_relations(entry, "recalled_knowledge"))
    return "\n".join(lines)


def _render_causal(predictions: list[Any]) -> str:
    lines: list[str] = []  # the body; CAUSAL_HEADER is passed apart
    for pred in predictions[:5]:
        valence = pred.get("valence", "neutral")
        conf = pred.get("confidence", 0)
        ctx_match = pred.get("context_match", 0)
        what = frame_external("recalled_cause", f"{pred.get('event', '?')} → {pred.get('outcome', '?')}")
        lines.append(f"- {what} (valence={valence}, confidence={conf:.2f}, context_match={ctx_match:.2f})")
    return "\n".join(lines)


def _render_valence(entries: list[Any]) -> str:
    lines: list[str] = []  # the body; VALENCE_HEADER is passed apart
    for entry in entries[:5]:
        valence = entry.get("valence", 0.0)
        if valence < -0.1:
            sentiment = "negative (associated with pain/failure)"
        elif valence > 0.1:
            sentiment = "positive (associated with success/benefit)"
        else:
            sentiment = "neutral"
        concept = frame_external("recalled_association", str(entry.get("concept", "?")))
        assoc = ", ".join(str(a) for a in entry.get("associations", [])[:3])
        related = frame_external("recalled_association", assoc) if assoc else ""
        lines.append(f"- {concept}: {sentiment} (valence={valence:+.2f}, related: {related})")
    return "\n".join(lines)


def _render_motor_programs(programs: list[Any]) -> str:
    lines: list[str] = []  # the body; MOTOR_PROGRAMS_HEADER is passed apart
    for prog in programs[:8]:
        conf = prog.get("confidence", 0)
        rate = prog.get("success_rate", 0)
        execs = prog.get("executions", 0)
        name = frame_external("motor_program", str(prog.get("name", "?")))
        lines.append(f"- {name} (confidence={conf:.2f}, {execs} runs, success={rate:.0%})")
        steps_str = " → ".join(str(st) for st in prog.get("steps", [])[:5])
        if steps_str:
            lines.append(f"  Steps: {frame_external('motor_program', steps_str)}")
        risks = prog.get("risks", [])
        if risks:
            lines.append(f"  Known risks: {frame_external('motor_program', ', '.join(str(r) for r in risks))}")
    return "\n".join(lines)


def _truncate_whole_entries(content: str, max_tok: int, counter: Any) -> str:
    """Drop whole entries from the tail until the body fits ``max_tok`` by the budgeter's own ``counter`` (a guessed
    chars-per-token rate over-runs a conservative counter, and the budgeter then drops the whole section). An entry starts
    at a ``- `` line outside every untrusted-content frame (``content_safety.frame_spans``), so a cut never lands inside
    a framed entry and leaves a stub (``- ``, a label with no value); stored text that itself starts a line with
    ``- `` is not an entry start. Returns ``""`` when no entry fits, so the budgeter drops the section rather than
    rendering its header over nothing."""
    lines = content.split("\n")
    spans = frame_spans(content).spans
    starts, offset = [], 0
    for i, line in enumerate(lines):
        if line.startswith("- ") and not any(a < offset < b for a, b in spans):
            starts.append(i)
        offset += len(line) + 1
    if not starts:
        return content if counter.count_tokens(content) <= max_tok else ""
    prefix = lines[: starts[0]]
    entries = [lines[a:b] for a, b in zip(starts, [*starts[1:], len(lines)])]
    while entries and counter.count_tokens("\n".join(prefix + [ln for e in entries for ln in e])) > max_tok:
        entries.pop()
    return "\n".join(prefix + [ln for e in entries for ln in e]) if entries else ""
