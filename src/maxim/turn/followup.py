"""A tool follow-up, from the dispatch that schedules it to the prompt that shows its result, moved out of
``runtime/loop_types.py``, ``runtime/loop_submit.py``, ``agents/llm_types.py`` and ``agents/prompt_builder.py``
(B2 #1352) so both loops render a follow-up with the same text.

- ``ActionFollowup``: the pending follow-up a dispatch (or the refusal cap, ``turn.refusal``) schedules.
- ``followup_view`` / ``framed_followup``: THE framing step, to the ``FollowupView`` a prompt renders.
- ``build_followup_prompt`` and its four templates (``process_prompt``, ``refused_prompt``, ``respond_prompt``,
  ``engage_prompt``), ``original_request_section`` and the request body it labels (``request_body``), and the
  calendar line (``calendar_strings``) the engage template reads from the caller's port.

The old names stay importable where they were (``PromptBuilder._build_followup_prompt`` delegates here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from maxim.time.agent_time import HOST_PERCEIVED_TIME, PerceivedTime
from maxim.turn.roster import build_own_tools_section, gate_on_roster
from maxim.utils.cloud_redaction import COMMAND_TEXT, tool_result_header
from maxim.utils.content_safety import (
    neutralize_section_body,
    render_headed_section,
    section_mark_note,
    split_classed_frames,
)
from maxim.utils.input_source import InputSource, as_input_source
from maxim.utils.prompt_text import source_label

# The request a tool follow-up answers (#1943, owner decision 2026-12-10): its own headed section, so a multi-line
# request keeps its lines and quotes (neutralized like every data section) with its label on the line above.
ORIGINAL_REQUEST_HEADER = "=== Original Request ==="

# The tools whose result the respond and engage templates may call "search results" (D9, B2 #1352): every other
# tool that reaches them (an agent's own overlay entry declaring ``respond``/``engage``, or an unknown follow-up
# type) is named as itself, so the model is never told it searched the internet when it did not.
SEARCH_TOOLS = frozenset({"internet_search", "web_search"})


@dataclass
class ActionFollowup:
    """Pending follow-up after a tool with followup_type completes."""

    tool: str
    result: str | None
    original_query: str
    followup_type: str  # "process" | "respond" | "engage"
    mode: str
    timestamp: float
    # The EXECUTED tool declares its output untrusted (``Tool.untrusted_output``: it carries recalled or stored text
    # from outside the agent), stamped at dispatch after alias resolution, so the result is framed as external.
    untrusted_output: bool = False
    # Where the action it follows came from (#1729, O4): the parent proposal's origin, copied at construction; the
    # follow-up request inherits it. UNKNOWN (gated like voice) by default.
    origin: InputSource = InputSource.UNKNOWN
    # Who ``original_query``'s words came from (#1943, P3): the SHOWN query's own origin, read from the same request
    # as the text (``turn.refusal.parent_of``), so the follow-up prompt's ``=== Original Request ===`` section is
    # labelled.
    # Not ``origin`` above, which is the least-trusted composite the voice gate reads. Required and keyword-only: a
    # construction site that forgets it is a ``TypeError``, never an unlabelled line.
    query_origin: InputSource = field(kw_only=True)
    # The tools that RAN (an alias's target; a batch's members, less those refused or switched off). The result's
    # header takes the strictest class of ``tool`` and these, so a batch holding a command's output is withheld from a
    # cloud lane as that output is (#2057).
    ran: tuple[str, ...] = ()


@dataclass(frozen=True)
class FollowupView:
    """A tool follow-up as a prompt renders it (#1943, P3): built ONCE by ``followup_view``, the only producer
    (``runtime.loop_submit`` re-exports it), through the one framing step (``framed_followup``; #835 deleted the
    synthetic ``[ACTION_FOLLOWUP`` input line, so the result never travels as an input). It carries the
    ALREADY-FRAMED result and the SAFE tool name (``content_safety.safe_tool_name``), never the raw result or the raw
    tool name, plus the query the follow-up answers and that query's bound origin, so the follow-up prompt's
    ``=== Original Request ===`` section is labelled by who said it.

    Runtime-ephemeral: built and consumed within one submit (and its deliberation continuations), never persisted
    and never sent on a wire, so the CC3 forward-compat rule for frozen dataclasses does not apply."""

    followup_type: str  # "process" | "respond" | "engage" | "refused"
    tool: str  # safe_tool_name(...) of the tool that ran
    mode: str
    framed_result: str  # frame_tool_output(...) of the result
    query: str
    query_origin: InputSource
    ran: tuple[str, ...] = ()  # ``ActionFollowup.ran``: which tools' sensitivity the result's header takes


def framed_followup(followup: Any) -> tuple[str, str]:
    """THE framing step for a follow-up's result (#823, #1549), used only by ``followup_view`` (#1943; #835 deleted the
    synthetic ``[ACTION_FOLLOWUP`` input line), so no producer can bypass the frame: the safe tool name, and the
    result framed as data (external for ``batched_exploration`` and a tool that declares ``untrusted_output``: either
    may carry fetched pages, recalled or stored text). The safe tool name is ``safe_tool_name``'s (#1549 review): a
    refused follow-up names the tool the MODEL chose, which may carry a line break or a header.

    Unless the whole result is a command's, each part of it marked with a class follows in a frame of its own: one
    frame around it all would take that class, and a cloud model would lose the present scene with the memory."""
    from maxim.modes.definitions import output_is_external
    from maxim.utils.content_safety import frame_tool_output, safe_tool_name

    tool = followup.tool
    external = output_is_external(tool, untrusted_output=followup.untrusted_output)
    # The frame says what the section's header says, so the class survives if the frame is ever shown elsewhere.
    secret = tool_result_header(tool, tuple(followup.ran)) == tool_result_header(COMMAND_TEXT)
    text = followup.result or ""
    parts: list[tuple[str, str, bool]] = []
    if not secret:
        text, parts = split_classed_frames(text)
    frames = [frame_tool_output(tool, text, external=external, secret=secret)]
    frames += [
        f"Part {i} of that result:\n{frame_tool_output(label, body, external=True, secret=hidden, private=True)}"
        for i, (label, body, hidden) in enumerate(parts, 1)
    ]
    return safe_tool_name(tool), "\n".join(frames)


def followup_view(followup: Any) -> FollowupView:
    """The follow-up as the prompt renders it (#1943, P3): its framed result and safe tool name (``framed_followup``)
    with the query it answers and that query's bound origin (``ActionFollowup.query_origin``), carried on the request
    so the prompt never re-finds the follow-up by a text prefix."""
    tool, framed = framed_followup(followup)
    return FollowupView(
        followup_type=str(followup.followup_type),
        tool=tool,
        mode=str(followup.mode),
        framed_result=framed,
        query=str(followup.original_query or ""),
        query_origin=as_input_source(followup.query_origin),
        ran=tuple(followup.ran),
    )


def calendar_strings(port: PerceivedTime) -> tuple[str, str] | None:
    """Today's date and time as every prompt renders them, read from *port*; None when it declares no calendar (I1)."""
    now = port.now()
    if now is None:
        return None
    return now.strftime("%A, %B %d, %Y"), now.strftime("%I:%M %p")


def defanged(text: str) -> str:
    """A user's raw words with any frame-shaped marker neutralized in place (Session R, N3): text the agent did not
    frame can never open or close a frame, so a pasted ``<</TOOL_OUTPUT id=…>>`` cannot cut a section."""
    if "<<" not in text:
        return text
    from maxim.utils.content_safety import defang_frame_markers

    return defang_frame_markers(text)[0]


def request_body(text: str, origin: Any) -> str:
    """A request's body as the User Request and Original Request sections show it (#1943, owner decision 2026-12-10):
    the long label for its origin (``source_label(long=True)``: voice or unverified; none for the operator or a clean
    sim) on its own line, then the words quoted with line breaks and quotes KEPT and frame markers defanged as on main
    (``defanged``). The words are neutralized BEFORE they are quoted (delta round, Executor 1): a quote glued to a
    first or last line ``=== X ===`` would hide it from the boundary test, so a header there stayed live. With it, no
    line in the words can end or forge the section; the section renderer's own pass is idempotent. (A blank first or
    last line now carries the blank mark ``|`` too, as an inner one always did.) Both sections are
    never truncated, so the label above the words always ships with them. An empty request carries no label."""
    if not text:
        return '""'
    return f'{source_label(origin, long=True)}"{neutralize_section_body(defanged(text))}"'


def original_request_section(query: str, origin: Any) -> str:
    """A follow-up's ``=== Original Request ===`` section (#1943, owner decision 2026-12-10): the query it answers,
    rendered as the User Request is (``request_body``), under its own header. Every follow-up template takes it."""
    return render_headed_section(ORIGINAL_REQUEST_HEADER, request_body(query, origin))


def shown_result(followup: FollowupView) -> str:
    """The body of a follow-up's result section: the frame rule ABOVE the framed output (#823), and, below a file the
    model may rewrite, the note on the display marks its lines carry in a section."""
    from maxim.utils.content_safety import TOOL_OUTPUT_RULE

    shown = f"{TOOL_OUTPUT_RULE}\n{followup.framed_result}"
    if "read_file" not in (followup.tool, *followup.ran):
        return shown
    note = section_mark_note(followup.framed_result)
    return f"{shown}\n{note}" if note else shown


def build_followup_prompt(
    followup: FollowupView, *, tools: set[str] | None = None, port: PerceivedTime = HOST_PERCEIVED_TIME
) -> str:
    """Build a prompt to handle a tool follow-up from its structured view (#1943, P3: never parsed back out of
    text). With ``tools`` (the agent's roster, #1042): the "choose your next tool" template lists them, and a
    template that would tell the agent to use 'respond' is not used for an agent without 'respond'.

    The view's result is already framed and its tool name already safe (``followup_view``). ``port`` is the
    calendar the engage template's date line reads (``PromptBuilder``'s own, I1).
    The query the follow-up answers is its own headed section (``ORIGINAL_REQUEST_HEADER``, ``request_body``),
    labelled by who said it, so a voice request's words reach the follow-up labelled and cannot forge a line."""
    respond_ok = tools is None or "respond" in tools
    followup_type, tool_name, mode_name = followup.followup_type, followup.tool, followup.mode
    query_section = original_request_section(followup.query, followup.query_origin)

    result = shown_result(followup)
    # Every template shows the result as a section of its own, headed by its tool's sensitivity
    # (utils/cloud_redaction.py ``tool_result_header``: an unknown tool is private).
    section = render_headed_section(tool_result_header(tool_name, followup.ran), result)

    if followup_type == "refused":
        return refused_prompt(tool_name, query_section, section, tools=tools)
    if followup_type == "process" or not respond_ok:
        return process_prompt(tool_name, query_section, section, tools=tools)
    elif followup_type == "engage":
        return engage_prompt(tool_name, query_section, section, mode_name, port=port)
    else:
        return respond_prompt(tool_name, query_section, section)


def process_prompt(
    tool_name: str, query_section: str, section: str, *, tools: set[str] | frozenset[str] | None = None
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


def refused_prompt(
    tool_name: str, query_section: str, section: str, *, tools: set[str] | frozenset[str] | None = None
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


def _result_framing(tool_name: str, search_opening: str) -> tuple[str, str, str, str]:
    """The respond and engage templates' words for what ran: a search tool (``SEARCH_TOOLS``) keeps its search text
    byte for byte; any other tool gets ``process_prompt``'s phrasing ("You just executed '<tool>'.", "Results from
    <tool>:"), the one phrasing the roster guard and the forged-follow-up check read (D9, B2 #1352). Returns the
    opening, the result label, the noun for the results and the example's reasoning tag."""
    if tool_name in SEARCH_TOOLS:
        return search_opening, "Search Results:", "search results", "synthesized_search_results"
    ran = f"'{tool_name}'" if tool_name else "your last tool"
    return (
        f"You just executed {ran}.",
        f"Results from {tool_name or 'your last tool'}:",
        "results",
        "synthesized_results",
    )


def respond_prompt(tool_name: str, query_section: str, section: str) -> str:
    """The "answer the user from this result" follow-up. A search tool (``SEARCH_TOOLS``) is described as the
    search it was; any other tool is named as itself (D9: the template used to say "internet search" for all)."""
    opening, label, results, reasoning = _result_framing(tool_name, "You completed an internet search.")
    prompt = f"""{opening} Synthesize the results into a helpful response.

{query_section}

{label}
{section}

=== Instructions ===
Extract the most relevant information from the {results} and answer the user's question clearly.

IMPORTANT: You MUST use the "respond" tool. Do NOT use any other tool name.

Example JSON format:
{{"action": {{"tool_name": "respond", "params": {{"message": "YOUR ANSWER HERE"}}}}, "confidence": 0.9, "reasoning": "{reasoning}"}}

Your response (use tool_name "respond"):"""

    return f"TOOL_PROMPT|{prompt}"


def engage_prompt(
    tool_name: str, query_section: str, section: str, mode_name: str, *, port: PerceivedTime = HOST_PERCEIVED_TIME
) -> str:
    """The internet-search follow-up that offers the user more, its date line read from ``port`` (I1)."""
    clock = calendar_strings(port)
    # Under a port that declares no calendar the date block is left out whole (I1).
    date_block = (
        f'CURRENT DATE: {clock[0]} at {clock[1]}\n(Use this date context when interpreting results about "today" or'
        " recent events)\n\n"
        if clock
        else ""
    )

    if mode_name == "active-assistance":
        engagement_instruction = "Be proactive and suggest 2-3 relevant follow-up options the user might find helpful."
    elif mode_name == "observe":
        engagement_instruction = (
            "Keep your response informative but concise. Only offer one follow-up if highly relevant."
        )
    else:
        engagement_instruction = "Optionally offer 1-2 relevant follow-up questions or related information."

    opening, label, results, reasoning = _result_framing(tool_name, "You just completed an internet search.")

    prompt = f"""{opening} Synthesize the results into a helpful response for the user.

{date_block}{query_section}

{label}
{section}

=== Instructions ===
1. Extract the relevant information from the {results} above
2. Provide a clear, direct answer to the user's question
3. {engagement_instruction}
4. If results seem outdated or incomplete, acknowledge this

IMPORTANT: You MUST use the "respond" tool to reply to the user. Do NOT use any other tool name.

Example JSON format (COPY THIS STRUCTURE EXACTLY):
{{"action": {{"tool_name": "respond", "params": {{"message": "The Broncos beat the Bills 31-7 in the AFC Divisional playoff. Would you like details on the top performers?"}}}}, "confidence": 0.9, "reasoning": "{reasoning}"}}

Your response (use tool_name "respond"):"""

    return f"TOOL_PROMPT|{prompt}"
