"""What the model is shown of a repository tool's result (#2057): the evidence the tool produced, or a notice of what
was cut.

``search_code``, ``bash``, ``run_tests`` and ``read_file`` results used to reach the prompt as ``str(output)[:limit]``:
a search showed its count and no match, a long stdout hid the exit code and stderr, a cut file looked whole.

This text is for the PROMPT ONLY. It is never a ``result_summary``: ``record_outcome`` keys NAc's outcome signature on
that summary's first characters, and the carryover and the recent outcomes keep it, so the old raw text stays there
(``runtime.tool_dispatch._followup_result_text``). It is also unframed: ``turn.followup.framed_followup`` frames it.

It reports what the tool returned and never says which action is responsible for it. Standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# How much of a cut text is its beginning; the rest is its end, where a test run prints its summary.
_HEAD_SHARE = 0.4
# The longest matched line shown in a search's one-line form.
_MATCH_LINE_MAX = 160


def tool_evidence(tool_name: str, result: Any, limit: int) -> str | None:
    """*result* as the prompt shows it, at most *limit* characters, or None when this module does not render it: any
    other tool, a result with no output (its ``error`` is the whole story), or an output of another shape. The caller
    then keeps its own text. ``tool_name`` is the tool that RAN (an alias already resolved)."""
    render = _RENDERERS.get(tool_name)
    if render is None or getattr(result, "output", None) is None:
        return None
    return render(result, limit)


def ran_nothing(result: Any) -> bool:
    """Whether the tool itself says it ran nothing (``tools/base.py::NOT_RUN``). Never read off its error text, which a
    command can write; a tool that does not say so, or that returned an output, counts as having run."""
    return getattr(result, "output", None) is None and _extra(result).get("not_run") is True


def clip(text: str, limit: int) -> str:
    """*text* whole, or its beginning and end around a notice of how many characters are missing, within *limit*."""
    if len(text) <= limit:
        return text
    room = limit - len(_omitted(len(text)))  # the longest the notice can be
    if room <= 0:
        return _omitted(len(text))[: max(limit, 0)]
    head = int(room * _HEAD_SHARE)
    tail = room - head
    return f"{text[:head]}{_omitted(len(text) - room)}{text[-tail:]}"


def _omitted(count: int) -> str:
    return f"\n[... {count} characters omitted ...]\n"


def _exit_line(what: str, returncode: Any, on_failure: str) -> str:
    if isinstance(returncode, int) and returncode < 0:
        return f"{what} was ended by signal {-returncode}."
    meaning = "success" if returncode == 0 else on_failure
    return f"{what} finished. Exit code: {returncode} ({meaning})."


def _streams(first_line: str, stdout: Any, stderr: Any, limit: int) -> str:
    """The exit line, then each stream that holds text. A stream that fits its half leaves the rest to the other."""
    parts = [("stdout", str(stdout or "")), ("stderr", str(stderr or ""))]
    shown = [(name, text) for name, text in parts if text.strip()]
    if not shown:
        return f"{first_line}\nIt printed no visible text."[:limit]
    room = limit - len(first_line) - sum(len(f"\n{name}:\n") for name, _ in shown)
    budgets: dict[str, int] = {}
    for left, (name, text) in zip(range(len(shown), 0, -1), sorted(shown, key=lambda part: len(part[1]))):
        budgets[name] = min(len(text), max(room, 0) // left)
        room -= budgets[name]
    return first_line + "".join(f"\n{name}:\n{clip(text, budgets[name])}" for name, text in shown)


def _bash(result: Any, limit: int) -> str | None:
    output = result.output
    if not isinstance(output, Mapping) or "returncode" not in output:
        return None
    line = _exit_line("The command", output["returncode"], "non-zero")  # not "failed": grep's 1 is "no match"
    return _streams(line, output.get("stdout"), output.get("stderr"), limit)


def _run_tests(result: Any, limit: int) -> str | None:
    streams = _extra(result)
    if "returncode" not in streams:
        return None
    # Exit code 1 is also what a missing pytest module gives, so the line does not claim that a test failed.
    line = _exit_line(
        "The test command", streams["returncode"], "not success: tests failed, or the command could not run them"
    )
    return _streams(line, streams.get("stdout"), streams.get("stderr"), limit)


def _read_file(result: Any, limit: int) -> str | None:
    text = result.output
    if not isinstance(text, str):
        return None
    if not text:
        return "[No text: the file, or the part that was asked for, is empty.]"
    if len(text) <= limit:
        return text
    notice = f"[Too long to show whole: {len(text)} characters. The middle is omitted below.]\n"
    return notice + clip(text, limit - len(notice))


def _extra(result: Any) -> Mapping[str, Any]:
    extra = getattr(result, "prompt_evidence", None)
    return extra if isinstance(extra, Mapping) else {}


def _search_code(result: Any, limit: int) -> str | None:
    """Every match with its context when they fit; else one line each (file, line, text), with its context where there
    is room, and how many have none; else as many lines as fit, and how many are missing."""
    metadata = getattr(result, "metadata", None)
    matches = metadata.get("results") if isinstance(metadata, Mapping) else None
    if not isinstance(matches, list) or not all(_is_match(match) for match in matches):
        return None
    extra = _extra(result)
    head = f"{result.output}."
    if not matches:
        return head[:limit]
    if extra.get("stopped_at_max"):
        head += " The search stopped at max_results, so there may be more."
    root = str(extra.get("root") or "")
    if root and len(root) <= limit // 4:
        head += f" Paths are relative to {root}"
    elif root and not extra.get("only_file"):  # a very long root would leave no room for the matches
        head += " Paths are relative to the search path"
    places = [f"{extra.get('only_file') or match['file']}:{match['line']}" for match in matches]
    whole = [f"{place}\n{match['context']}" for place, match in zip(places, matches)]
    if len("\n".join([head, *whole])) <= limit:
        return "\n".join([head, *whole])
    entries = [f"{place}: {_cut_line(match['match'])}" for place, match in zip(places, matches)]
    notice = "[Context omitted for {} matches: no room.]"
    room = limit - len("\n".join([head, *entries, notice.format(len(entries))]))
    if room < 0:
        return _matches_that_fit(head, entries, limit)
    without = 0
    for i, entry in enumerate(whole):
        grown = len(entry) - len(entries[i])
        if grown > room:  # one huge neighbour line does not cost the later matches their context
            without += 1
            continue
        room -= max(grown, 0)
        entries[i] = entry
    return "\n".join([head, *entries, notice.format(without)])


def _is_match(match: Any) -> bool:
    return isinstance(match, Mapping) and {"file", "line", "match", "context"} <= match.keys()


def _cut_line(text: Any) -> str:
    text = str(text)
    return f"{text[:_MATCH_LINE_MAX]} [line cut]" if len(text) > _MATCH_LINE_MAX else text


def _matches_that_fit(head: str, entries: list[str], limit: int) -> str:
    notice = "[Context omitted. {} more matches not shown: narrow the pattern, path or file_pattern.]"
    room = limit - len(head) - len(notice.format(len(entries))) - 1
    kept: list[str] = []
    for entry in entries:
        room -= len(entry) + 1
        if room < 0:
            break
        kept.append(entry)
    return "\n".join([head, *kept, notice.format(len(entries) - len(kept))])[:limit]


_RENDERERS = {"bash": _bash, "read_file": _read_file, "run_tests": _run_tests, "search_code": _search_code}

#: The tools rendered here. Each declares ``untrusted_output``, so a prompt frames its text as external.
EVIDENCE_TOOLS = frozenset(_RENDERERS)
