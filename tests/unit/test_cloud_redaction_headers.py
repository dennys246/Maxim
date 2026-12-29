"""Cloud redaction ↔ PromptBuilder header pins (2026-08-12 privacy audit).

The audit found ``_SECTION_RULES`` had silently drifted from the live
prompt format: the ``memory_contents`` rule matched the legacy
``RELEVANT MEMORIES:`` marker while PromptBuilder emits
``=== Relevant Memories ===``, and the ``workspace_manifest`` rule
matched a header no producer emits — so hippocampus recalls and
workspace file listings shipped to cloud verbatim under every policy
including ``strict``, with zero test coverage. These tests close both
directions of that drift:

1. Structural: the exact header literals the rules depend on must
   exist in the PromptBuilder source, so a header rename fails here
   and forces a rule update; every private section is added
   header-separate (its body cannot cut or forge its header); and every
   header a producer emits is a known boundary, so a redacted section
   ends at the next real section and nowhere else.
2. Behavioral: a prompt carrying the live sensitive sections must come
   back redacted under strict/standard and intact under relaxed.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import maxim.agents.prompt_builder as prompt_builder_mod
from maxim.utils.cloud_redaction import (
    _KNOWN_HEADER_LITERALS,
    _KNOWN_HEADER_PATTERNS,
    _SECTION_RULES,
    CloudRedactionFilter,
    DataSensitivity,
    _ends_section,
    _rule_for,
)
from maxim.utils.content_safety import PLAIN_BOUNDARY_LINES, is_prompt_boundary_line

_SRC = Path(prompt_builder_mod.__file__).resolve().parents[1]


def _rules_match(header: str) -> bool:
    return _rule_for(header) is not None


def _make_filter(policy: str) -> CloudRedactionFilter:
    return CloudRedactionFilter.from_config(global_cfg={"policy": policy})


# Live sensitive headers, with representative parameterized instances.
_LIVE_SENSITIVE_HEADERS = [
    "=== Relevant Memories ===",
    "=== What your experience tells you about this situation ===",
    "=== Conversation History ===",
    "=== Recent Action Outcomes ===",
    "=== Recent Speech ===",
    "=== Context ===",
    "=== Files Read For This Request ===",
    "=== Proposed Action To Revise ===",
    "=== PROJECT DIRECTORY (12 entries, CWD: Maxim) ===",
    "=== EXISTING WORKSPACE (1 file) ===",
    "=== EXISTING WORKSPACE (7 files) ===",
    "=== CWD Context (read-only: Maxim) ===",
    "=== Your inner deliberation (private — not speech) ===",
    "=== Your prior reasoning ===",
    "=== Recent Decisions (Working Memory) ===",
    "=== Inbound Messages (held until you act on them) ===",
    "=== Tool Result (private) ===",
    "=== Tool Result (secret) ===",
    # The experience-derived sections (owner decision 2026-12-01), PromptBuilder's and the Acting Coach's.
    "=== Active Concepts ===",
    "=== Semantic Knowledge ===",
    "=== Causal Predictions (learned from experience) ===",
    "=== Learned Associations (from experience) ===",
    "=== Available Motor Programs ===",
    "=== Learned Experience (from your past actions) ===",
    "=== Predicted Outcomes (from forward models) ===",
]

# Source substrings the rules are pinned against (quote-agnostic so a
# formatter pass over prompt_builder.py can't break the pin without an
# actual header change). If PromptBuilder renames one of these, this
# test fails — update BOTH the producer and the matching rule in
# cloud_redaction._SECTION_RULES in the same commit.
_PINNED_SOURCE_LITERALS = [
    "=== Relevant Memories ===",
    "=== What your experience tells you about this situation ===",
    "=== Conversation History ===",
    "=== Recent Action Outcomes ===",
    "=== Recent Speech ===",
    "=== Context ===",
    "=== Files Read For This Request ===",
    "=== Proposed Action To Revise ===",
    "=== PROJECT DIRECTORY ({n_entries} entries, CWD: {cwd_name}) ===",
    "=== EXISTING WORKSPACE ({n_files} file{'s' if n_files != 1 else ''}) ===",
    "=== CWD Context (read-only: {cwd_name}) ===",
    "=== Your inner deliberation (private — not speech) ===",
    "=== Your prior reasoning ===",
    "=== Inbound Messages (held until you act on them) ===",
    "=== What you heard just now ===",
    "=== The input you just received ===",
    "=== Current Observation ===",
    "=== Active Concepts ===",
    "=== Semantic Knowledge ===",
    "=== Causal Predictions (learned from experience) ===",
    "=== Learned Associations (from experience) ===",
    "=== Available Motor Programs ===",
]

# budgeter.add section names for every rule-matched section. Each must be added header-separate
# (``header=``, ``source="data"``) and dynamic: the redaction filter only sees the USER segment, and a section tagged
# cacheable=True moves into the byte-stable prefix → the system message → the rule silently no-ops.
_SENSITIVE_SECTION_NAMES = frozenset(
    {
        "conversation",
        "context_pool",
        "prefetch_context",
        "proposed_action",
        "speech",
        "recent_outcomes",
        "workspace_manifest",
        "relevant_memories",
        "bio_enrichment",
        "deliberation_transcript",
        "working_memory_thoughts",
        "reasoning_carryover",
        "inbound_messages",
        "heard_now",
        "input_now",
        "observation",
    }
)

# Modules whose text reaches a prompt the filter sees (the tool prompt's sections, the follow-up prompt, the
# standalone exec prompt). Every header line they hold must be a known boundary.
_PRODUCER_MODULES = [
    "agents/prompt_builder.py",
    "agents/llm_fallback.py",
    "agents/context_pool.py",
    "agents/exec_agent.py",
    "embodiment/body.py",
    "embodiment/naming_events.py",
    "prompts/acting_coach.py",
    "prompts/cluster_bias_annotation.py",
    "prompts/grayscale_tools_annotation.py",
    "runtime/prefetch.py",
    "runtime/tool_dispatch.py",
    "simulation/dm_runtime.py",
    "utils/coding_guidelines.py",
]


def _add_calls(tree: ast.AST):
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add"):
            continue
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            yield node.args[0].value, {kw.arg: kw.value for kw in node.keywords}


def _constant_header(node: ast.expr | None) -> str | None:
    """The value of a ``header=`` argument that names a constant (``CONVERSATION_HEADER``,
    ``ReasoningCarryover.PROMPT_HEADER``), or None for anything else."""
    if isinstance(node, ast.Name) and node.id.isupper():
        return getattr(prompt_builder_mod, node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return getattr(getattr(prompt_builder_mod, node.value.id), node.attr)
    return None


def _fstring_value(node: ast.expr | None) -> str | None:
    """A ``header=`` f-string's value with each field as ``1`` (``=== Statistical Patterns (1 active) ===``), so a
    parameterized header is checked against the boundary patterns; None for anything else."""
    if not isinstance(node, ast.JoinedStr):
        return None
    return "".join(str(v.value) if isinstance(v, ast.Constant) else "1" for v in node.values)


def _string_lines(source: str) -> set[str]:
    """Every line of every string literal in ``source``. An f-string's value fields become ``1`` and a conditional
    one (a plural ``s``) becomes empty."""

    def _field(v: ast.expr) -> str:
        if isinstance(v, ast.Constant):
            return str(v.value)
        assert isinstance(v, ast.FormattedValue)
        return "" if isinstance(v.value, ast.IfExp) else "1"

    lines: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        elif isinstance(node, ast.JoinedStr):
            text = "".join(_field(v) for v in node.values)
        else:
            continue
        lines.update(line.strip() for line in text.split("\n"))
    return lines


# Every ``source="data"`` section of prompt_builder.py that redaction cannot withhold: no header, or one no rule
# matches. Each entry says why its text may go to a cloud model. A new section fails the test below until someone
# decides that.
_UNRULED_DATA_SECTIONS = {
    "accompanying_followup_request": "the user's own request, sent as the user_request section is",
    "accompanying_tool_result": "its header is computed from the tool's class (tool_result_header), and every class has a rule",
    "workspace_manifest": "its header is computed (build_workspace_manifest_sections), and each one it returns has a rule",
    "user_request": "what the user asked, typed or transcribed from speech: the request itself",
    "held_inputs": "requests that arrived while a plan was being made, each labelled with who sent it; sent as user_request is",
    "modification": "the user's requested change; the action itself is proposed_action, which is private",
    "prefetch_not_found": "fixed wording and names from the line the user typed",
    "active_protocols": "the operator's own protocol text",
    "foundational": "the packaged constitution",
    "tools": "the agent's own tool roster",
    "tools_background": "the agent's own tool roster",
    "failed_tools": "tool names the model made up",
    "entity_context": "the body's own specification",
    "body_state": "the body's own readings",
    "agent_states": "agent names, states and goals (INTERNAL)",
    "acting_coach": "builder guidance; what it learned is in private sections of its own",
    "cluster_bias_annotations": "tool names and learned bands (INTERNAL)",
    "grayscale_tools": "tool names and learned bands (INTERNAL)",
    "statistical_patterns": "metric names and pattern statistics (INTERNAL)",
}


_COMPUTED_NAME_ADDERS = ["_add_acting_coach_section", "_add_memory_sections"]


def _unruled_data_sections() -> set[str]:
    found = set()
    tree = ast.parse(Path(prompt_builder_mod.__file__).read_text())
    for name, kwargs in _add_calls(tree):
        source = kwargs.get("source")
        if not (isinstance(source, ast.Constant) and source.value == "data"):
            continue
        header = _constant_header(kwargs.get("header")) or _fstring_value(kwargs.get("header"))
        if header is None or not _rules_match(header):
            found.add(name)
    return found


def test_every_data_section_without_a_header_is_listed_with_a_reason() -> None:
    """The prefetched files and the action to revise both reached a cloud model this way: added as data with no
    header, so no redaction rule could match them, and nothing failed."""
    assert _unruled_data_sections() == set(_UNRULED_DATA_SECTIONS)
    assert all(_UNRULED_DATA_SECTIONS.values())


def test_a_data_section_with_a_computed_name_is_added_by_a_known_loop() -> None:
    """The guard above reads literal names only, so the loops that compute one are pinned: a new one is a reviewed
    diff. Both pass every section's private header apart."""
    tree = ast.parse(Path(prompt_builder_mod.__file__).read_text())
    found = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add"):
                continue
            kwargs = {kw.arg: kw.value for kw in node.keywords}
            if "source" in kwargs and not (node.args and isinstance(node.args[0], ast.Constant)):
                assert "header" in kwargs, ast.unparse(node)
                found.append(fn.name)
    assert sorted(found) == _COMPUTED_NAME_ADDERS


class TestSectionRulesPinnedToPromptBuilder:
    def test_every_live_sensitive_header_matches_a_rule(self) -> None:
        for header in _LIVE_SENSITIVE_HEADERS:
            assert _rules_match(header), f"no _SECTION_RULES pattern matches live header {header!r}"

    def test_pinned_literals_exist_in_prompt_builder_source(self) -> None:
        # The percept's-words headers live with the observation text in ``turn/observation.py`` since B2 #1352
        # (prompt_builder imports them); the pin reads both files.
        source = Path(prompt_builder_mod.__file__).read_text(encoding="utf-8") + (
            _SRC / "turn" / "observation.py"
        ).read_text(encoding="utf-8")
        for literal in _PINNED_SOURCE_LITERALS:
            assert literal in source, (
                f"pinned header literal {literal} no longer in prompt_builder.py — "
                f"update _SECTION_RULES in cloud_redaction.py and this pin together"
            )

    def test_the_acting_coach_experience_headers_are_rules(self) -> None:
        from maxim.prompts import acting_coach

        for header in (acting_coach.LEARNED_EXPERIENCE_HEADER, acting_coach.PREDICTED_OUTCOMES_HEADER):
            assert _rules_match(header), header

    def test_predict_outcome_is_private_like_its_siblings(self) -> None:
        from maxim.utils.cloud_redaction import TOOL_SENSITIVITY, DataSensitivity

        for tool in ("predict_outcome", "causal_links", "concept_query"):
            assert TOOL_SENSITIVITY[tool] == DataSensitivity.PRIVATE, tool

    def test_reasoning_carryover_header_pinned_in_llm_fallback(self) -> None:
        """The ReasoningCarryover header lives in llm_fallback.py, not
        PromptBuilder — pin it separately so a rename there also forces
        a rule update (this header was missed by the original audit for
        exactly this reason)."""
        from maxim.agents.llm_fallback import ReasoningCarryover

        assert ReasoningCarryover.PROMPT_HEADER == "=== Recent Decisions (Working Memory) ==="
        assert _rules_match(ReasoningCarryover.PROMPT_HEADER)

    def test_every_private_section_is_added_header_separate_and_dynamic(self) -> None:
        """Every rule-matched section passes its header apart (``header=``) as ``source="data"``, so no rewrite of
        its body (truncation, frame cleanup) can cut, move or delete the header, and the body cannot forge one. And
        it is never cacheable (the system message is not redacted). Private implies header-separate, not the
        reverse (#1753 G5): a public data section rendered by identity names a header the filter knows as a
        boundary, so it ends a private section before it."""
        tree = ast.parse(Path(prompt_builder_mod.__file__).read_text(encoding="utf-8"))
        seen: set[str] = set()
        for name, kws in _add_calls(tree):
            header = kws.get("header")
            given = header is not None and not (isinstance(header, ast.Constant) and header.value is None)
            value = _constant_header(header) if given else None
            shown = value if value is not None else _fstring_value(header)
            if shown is not None:
                assert _ends_section(shown), f"{name!r}: its header {shown!r} is no known boundary"
            if name not in _SENSITIVE_SECTION_NAMES:
                continue
            seen.add(name)
            assert given, f"private section {name!r} is added without header= (its header is in its body)"
            src = kws.get("source")
            assert isinstance(src, ast.Constant) and src.value == "data", f"{name!r} must be source='data'"
            cacheable = kws.get("cacheable")
            assert not (isinstance(cacheable, ast.Constant) and cacheable.value is True), (
                f"section {name!r} is redaction-matched but tagged cacheable=True — "
                f"it would move into the system message where _redact_sections never runs"
            )
            if value is not None:  # a loop variable (the manifest) is pinned by its own test below
                assert _rules_match(value), f"{name!r}: its header {value!r} matches no rule"
        assert seen == set(_SENSITIVE_SECTION_NAMES), (
            f"budgeter.add sites not found for: {set(_SENSITIVE_SECTION_NAMES) - seen} — "
            f"section renamed? update _SENSITIVE_SECTION_NAMES and _SECTION_RULES together"
        )

    def test_every_workspace_manifest_header_matches_a_rule(self, tmp_path, monkeypatch) -> None:
        from maxim.agents.prompt_builder import build_workspace_manifest_sections

        (tmp_path / "notes.txt").write_text("x")
        ws = tmp_path / ".maxim_workspace"
        ws.mkdir()
        (ws / "draft.md").write_text("x")
        for mode in ("passive", "active", "singularity"):
            parts = build_workspace_manifest_sections(mode_name=mode, cwd=str(tmp_path))
            assert parts, mode
            for header, _body in parts:
                assert _rules_match(header), f"{mode}: manifest header {header!r} matches no rule"

    def test_every_producer_header_is_a_known_boundary(self) -> None:
        """A redacted section ends only at a known boundary, so every header that can follow a private section
        must be one, or the following section is redacted too (and a renamed one silently over-redacts)."""
        missing: list[str] = []
        for rel in _PRODUCER_MODULES:
            for line in _string_lines((_SRC / rel).read_text(encoding="utf-8")):
                if re.match(r"^=== .* ===$", line) and not _ends_section(line):
                    missing.append(f"{rel}: {line}")
        assert not missing, "headers no cloud_redaction boundary knows:\n" + "\n".join(sorted(missing))

    def test_the_router_trailers_are_known_boundaries(self) -> None:
        """The router's closing instructions end a private section (the last section may be private)."""
        source = (_SRC / "models/language/router.py").read_text(encoding="utf-8")
        for trailer in (
            "Respond with ONLY a valid JSON object. No text before or after the JSON.",
            "IMPORTANT: Follow the PLANNING MODE format exactly as shown above.",
        ):
            assert trailer in source, f"router trailer {trailer!r} changed: update PLAIN_BOUNDARY_LINES"
            assert trailer in PLAIN_BOUNDARY_LINES and _ends_section(trailer)

    def test_every_boundary_is_neutralized_inside_a_body(self) -> None:
        """The renderer prefixes every line ``is_prompt_boundary_line`` accepts; every boundary the filter knows
        must be one of those, or a body could carry it."""
        samples = [*_KNOWN_HEADER_LITERALS, *PLAIN_BOUNDARY_LINES, *_LIVE_SENSITIVE_HEADERS]
        for pattern in (*_KNOWN_HEADER_PATTERNS, *(rule[0] for rule in _SECTION_RULES)):
            header_shaped = pattern.pattern.startswith("^=== ") and pattern.pattern.endswith(" ===$")
            # a plain marker's rule must MATCH a plain boundary line (its source may escape parentheses, #1752)
            assert header_shaped or any(pattern.match(line) for line in PLAIN_BOUNDARY_LINES), pattern.pattern
        for line in samples:
            assert is_prompt_boundary_line(line), line


class TestToolSensitivity:
    def test_every_registered_tool_is_classified(self) -> None:
        """A new tool must be classified on purpose: unlisted names are private (fail closed), which would silently
        redact a tool that should ship, or ship nothing a reviewer chose."""
        from maxim.modes.definitions import REGISTERED_TOOL_NAMES
        from maxim.utils.cloud_redaction import TOOL_SENSITIVITY

        missing = sorted(set(REGISTERED_TOOL_NAMES) - set(TOOL_SENSITIVITY))
        assert not missing, f"tools with no TOOL_SENSITIVITY entry: {missing}"
        for name in ("batched_exploration", "web_search"):
            assert name in TOOL_SENSITIVITY

    def test_an_unlisted_tool_is_private(self) -> None:
        from maxim.utils.cloud_redaction import tool_result_header

        assert tool_result_header("sense_left_gripper") == "=== Tool Result (private) ==="
        assert tool_result_header("") == "=== Tool Result (private) ==="
        assert tool_result_header("internet_search") == "=== Tool Result (public) ==="


class TestRedactionBehaviorOnLiveFormat:
    """The audit's empirical repro, kept as a regression guard."""

    _USER_PROMPT = "\n".join(
        [
            "=== Relevant Memories ===",
            "- [episodic, salience=0.91] user said their password hint is SENTINEL_MEMORY",
            "",
            "=== What your experience tells you about this situation ===",
            "You remember SENTINEL_ENRICHMENT from a prior encounter",
            "=== EXISTING WORKSPACE (2 files) ===",
            "notes_on_denny.txt",
            "SENTINEL_FILENAME.txt",
            "=== Your inner deliberation (private — not speech) ===",
            "SENTINEL_DELIBERATION plan to persuade the user",
            "=== Recent Decisions (Working Memory) ===",
            "- search_desk: SENTINEL_CARRYOVER the user mentioned a key [OK: found envelope]",
            "=== Inbound Messages (held until you act on them) ===",
            "SENTINEL_INBOUND the gate code is 1234",
            "=== Instructions ===",
            "Do the thing.",
        ]
    )

    def test_strict_redacts_memories_workspace_deliberation(self) -> None:
        result = _make_filter("strict").redact("system prompt", self._USER_PROMPT)
        assert "SENTINEL_MEMORY" not in result.user
        assert "SENTINEL_ENRICHMENT" not in result.user
        assert "SENTINEL_FILENAME" not in result.user
        assert "SENTINEL_DELIBERATION" not in result.user
        assert "SENTINEL_CARRYOVER" not in result.user
        assert "SENTINEL_INBOUND" not in result.user
        assert "[REDACTED: memory_contents]" in result.user
        assert "[REDACTED: workspace_manifest]" in result.user
        assert "[REDACTED: inner_deliberation]" in result.user
        assert "[REDACTED: inbound_messages]" in result.user
        # Non-sensitive sections survive.
        assert "Do the thing." in result.user

    def test_standard_matches_strict_but_reports_its_own_name(self) -> None:
        result = _make_filter("standard").redact("system prompt", self._USER_PROMPT)
        assert "SENTINEL_MEMORY" not in result.user
        assert result.policy == "standard"

    def test_relaxed_passes_private_sections_through(self) -> None:
        result = _make_filter("relaxed").redact("system prompt", self._USER_PROMPT)
        assert "SENTINEL_MEMORY" in result.user
        assert "SENTINEL_DELIBERATION" in result.user


# ── #1752: the owner's three classification decisions (2026-11-30) ──────────────────────────────────────────────────


def test_maxim_command_is_classified_as_its_strictest_command() -> None:
    """``MAXIM_COMMAND_SENSITIVITY`` is read: a follow-up and the log sites know only the tool's name, so the tool is
    its strictest command's class, PRIVATE (owner 2026-12-01), never the INTERNAL it was while the table sat unread."""
    from maxim.utils.cloud_redaction import (
        MAXIM_COMMAND_SENSITIVITY,
        TOOL_SENSITIVITY,
        _strictest,
        tool_result_header,
        tool_text_is_loggable,
    )

    assert (
        TOOL_SENSITIVITY["maxim_command"] == _strictest(MAXIM_COMMAND_SENSITIVITY.values()) == DataSensitivity.PRIVATE
    )
    assert tool_result_header("maxim_command") == "=== Tool Result (private) ==="
    assert not tool_text_is_loggable("maxim_command")
    assert _strictest([]) == DataSensitivity.PRIVATE
    assert _strictest([DataSensitivity.INTERNAL, DataSensitivity.PUBLIC]) == DataSensitivity.INTERNAL


def test_maxim_command_result_is_redacted_under_strict() -> None:
    from maxim.utils.cloud_redaction import CloudRedactionFilter, tool_result_header

    text = f"{tool_result_header('maxim_command')}\nshutdown requested by operator at desk 4\n\nRespond with ONLY a valid JSON object. No text before or after the JSON."
    sent = CloudRedactionFilter.from_config().redact("", text).user
    assert "desk 4" not in sent, sent
    # PRIVATE, not SECRET: a relaxed cloud lane still sees the result (a motion refusal, #1499 5.6).
    relaxed = CloudRedactionFilter.from_config(global_cfg={"policy": "relaxed"}).redact("", text).user
    assert "desk 4" in relaxed, relaxed


@pytest.mark.parametrize("name", ["sense_alice", "sense_goblin_7", "sense_"])
def test_a_tool_generated_per_entity_is_private_by_intent(name: str) -> None:
    """Run-time ``sense_<entity>`` tools stay PRIVATE (owner decision 2026-11-30): unlisted, so they fail closed."""
    from maxim.utils.cloud_redaction import TOOL_SENSITIVITY, tool_result_header

    assert name not in TOOL_SENSITIVITY
    assert tool_result_header(name) == "=== Tool Result (private) ==="


def test_the_foundational_section_holds_only_the_packaged_preamble(tmp_path, monkeypatch) -> None:
    """A WORKSPACE AGENTS.md or CONSTITUTION is classified private (owner decision 2026-11-30); the foundational
    section is cacheable and unredacted, so it must never carry one. It reads only the packaged preamble (D32): a
    workspace file with a sentinel never reaches it. A change that starts reading workspace files must classify
    them first, and this goes red."""
    import maxim.agents.llm_context as llm_context
    from maxim.agents.llm_context import _load_foundational_context

    for name in ("AGENTS.md", "CONSTITUTION.md", "CONSTITUTION"):
        (tmp_path / name).write_text("WORKSPACE_FOUNDATIONAL_SENTINEL\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(llm_context, "_foundational_context_cache", None)
    text = _load_foundational_context()
    assert text and "WORKSPACE_FOUNDATIONAL_SENTINEL" not in text
    # Not only the working directory: the section is exactly the packaged preamble, so no other source was added.
    from importlib import resources

    from maxim.agents.llm_context import extract_runtime_preamble

    packaged = resources.files("maxim").joinpath("_data").joinpath("CONSTITUTION.md").read_text(encoding="utf-8")
    assert text == extract_runtime_preamble(packaged)


def test_every_maxim_command_is_classified() -> None:
    """One entry per command the tool admits, so a new command is classified on purpose (the table is not a stale
    copy whose only effect is its maximum)."""
    from maxim.tools.reachy import MaximCommandTool
    from maxim.tools.reachy_stubs import NoOpMaximCommandTool
    from maxim.utils.cloud_redaction import MAXIM_COMMAND_SENSITIVITY

    assert set(MAXIM_COMMAND_SENSITIVITY) == set(MaximCommandTool._ALLOWED)
    assert set(MAXIM_COMMAND_SENSITIVITY) == set(NoOpMaximCommandTool._ALLOWED)  # the stub's own copy (delta round)


def test_inspect_aut_is_its_strictest_query_and_every_query_is_classified() -> None:
    """Wire review: the orchestrator's narrator reads the AUT's memories, causal links, concepts and predicted outcomes
    through ``inspect_aut``, which was INTERNAL, so strict shipped what the same-named tools redact."""
    from maxim.simulation.introspection import Observer
    from maxim.utils.cloud_redaction import INSPECT_AUT_SENSITIVITY, TOOL_SENSITIVITY, _strictest

    assert set(INSPECT_AUT_SENSITIVITY) == set(Observer.ALLOWED_QUERIES)
    for query, level in INSPECT_AUT_SENSITIVITY.items():
        assert level == TOOL_SENSITIVITY[query], query  # each query as its same-named tool
    assert TOOL_SENSITIVITY["inspect_aut"] == _strictest(INSPECT_AUT_SENSITIVITY.values()) == DataSensitivity.PRIVATE
