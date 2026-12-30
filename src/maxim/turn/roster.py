"""The prompt names only the agent's own tools (#1042), moved out of ``agents/prompt_builder.py`` (B2 #1352).

``gate_on_roster`` drops every line of the builder's own guidance that mentions a known tool the agent lacks;
``build_own_tools_section`` is the "Your Tools" list every "choose your next tool" follow-up ends with. Both loops'
follow-up rendering (``turn.followup``) uses them; ``prompt_builder`` re-exports them under their old names.
"""

from __future__ import annotations

import functools
import re


def build_own_tools_section(tools: set[str] | frozenset[str]) -> str:
    """The agent's own tools, on every "choose your next tool" follow-up (#1042, owner decision 2026-10-01; it
    replaced #1029's retry-only choice): a follow-up reports another tool's result, so without its own list a weak
    model echoes a name from the result (the narrator's first follow-ups were 0/3 valid without it, 2/2 with it).
    Not on the respond/engage templates, which name the one tool to reply with."""
    own = ", ".join(repr(n) for n in sorted(tools))
    return f"=== Your Tools ===\nYour tools are: {own}. Choose one of these." if own else ""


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
