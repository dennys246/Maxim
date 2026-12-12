"""Talk's speech tools are the registry's speech tools, not a name list (#1288, 1.4.0 gate item console-talk-tools).

The rule (owner, 2026-10-14; M54): every reader of what an agent said reads ``Tool.speech_params`` or
``ActionRecord.utterance``, never a list of speech-tool names. ``console/handle.py::TALK_CONVERSATIONAL_TOOLS`` named
``respond`` and ``speak`` in a literal, so ``say`` and a body's speech affordance (``speech_param:`` in its YAML) were
derived-forbidden in Talk while every other reader counted them as speech.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any


from maxim.tools.base import Tool, ToolResult
from maxim.utils.input_source import InputSource

ROOT = Path(__file__).resolve().parents[2]


class _Announce(Tool):
    """A core tool that declares speech and is named by no list: a speech tool added later is speech too."""

    name = "announce"
    description = "Announce something aloud."
    input_schema = {"message": str}
    speech_params = ("message",)

    def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output={"said": kwargs.get("message")})


class _NotSpeech(Tool):
    """A registered tool that declares no speech: Talk must keep forbidding it (deny-by-default)."""

    name = "base_humanoid_wave"
    description = "Wave."
    input_schema: dict[str, Any] = {}

    def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output={})


def _talk_registry(tmp_path: Path) -> Any:
    """Talk's own registry (console/handle.py builds it this way), plus ``say`` and a core speech tool no list names."""
    from maxim.runtime.bootstrap import build_tool_registry
    from maxim.tools.narrative import SayTool
    from maxim.utils.response_output import ResponseOutput

    registry = build_tool_registry(
        internet_launch_enabled=False,
        operational_mode="active",
        response_output=ResponseOutput(sandbox_path=str(tmp_path)),
        allowed_dirs_override=[str(tmp_path)],
        approval_exempt=False,  # Talk is a person's channel, never exempt (#1944)
    )
    for tool in (SayTool(), _Announce(), _NotSpeech()):
        if registry.find(tool.name) is None:
            registry.register(tool)
    return registry


def _allowed(autonomy: Any, tool: str) -> bool:
    return autonomy.can_execute_action({"tool_name": tool}, origin=InputSource.OPERATOR)[0]


def test_talk_allows_every_registered_speech_tool_and_nothing_else_new(tmp_path: Path) -> None:
    from maxim.console.handle import talk_autonomy

    registry = _talk_registry(tmp_path)
    autonomy = talk_autonomy(registry)
    for tool in ("respond", "speak", "say", "announce"):
        assert registry.find(tool) is not None and registry.find(tool).speech_params, tool
        assert _allowed(autonomy, tool), f"{tool} declares speech but Talk forbids it"
    for tool in ("read_file", "glob"):
        assert _allowed(autonomy, tool), tool
    for tool in ("base_humanoid_wave", "bash", "write_file", "edit_file"):
        assert registry.find(tool) is not None, tool
        assert not _allowed(autonomy, tool), f"{tool} declares no speech and is not a read tool, yet Talk allows it"


def _speech_tool_names() -> set[str]:
    """Every built-in tool class that declares speech: the names a speech-tool list would spell."""
    from maxim.tools.narrative import SayTool
    from maxim.tools.response import RespondTool, SpeakTool

    return {cls.name for cls in (RespondTool, SpeakTool, SayTool) if cls.speech_params}


def _literal_strings(node: ast.AST) -> set[str]:
    elts = node.elts if isinstance(node, (ast.Set, ast.List, ast.Tuple)) else []
    return {e.value for e in elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}


def test_the_console_handle_names_no_speech_tool_in_a_literal() -> None:
    """The structural half: no set/list/tuple literal in console/handle.py spells a speech tool's name, so a new
    speech tool cannot be missed by a copied list again. Scoped to the gate item's file and to collection literals; the
    repo-wide lint (with `==` comparisons and a gate allowlist) is M54's own row, not this test."""
    speech = _speech_tool_names()
    assert {"respond", "speak", "say"} <= speech
    tree = ast.parse((ROOT / "src/maxim/console/handle.py").read_text())
    offenders = [
        (node.lineno, sorted(_literal_strings(node) & speech))
        for node in ast.walk(tree)
        if _literal_strings(node) & speech
    ]
    assert not offenders, offenders


def test_talk_with_no_registry_allows_only_the_read_tools() -> None:
    """No registry, no speech tool to derive: the allowlist is the read tools alone."""
    from maxim.console.handle import TALK_READ_TOOLS, talk_conversational_tools

    assert talk_conversational_tools(None) == TALK_READ_TOOLS


def test_a_body_speech_affordance_stays_forbidden_in_talk(tmp_path: Path) -> None:
    """Talk is disembodied (#1841): a body's speech affordance, generated the real way from a body YAML that declares
    ``speech_param``, is not a Talk tool. Declaring speech is a permission grant, and an affordance's modulator may
    also move or reach the network (#1288 review)."""
    from maxim.console.handle import talk_autonomy, talk_conversational_tools
    from maxim.embodiment.component_registry import ComponentRegistry
    from maxim.embodiment.tool_bridge import generate_tools_for_entity

    registry = _talk_registry(tmp_path)
    generated = generate_tools_for_entity(ComponentRegistry().instantiate("bodies/base_humanoid"), registry)
    body_speech = [t.name for t in generated if t.speech_params]
    assert body_speech, "base_humanoid declares a speech affordance (communication.speak, speech_param: message)"
    assert not set(body_speech) & talk_conversational_tools(registry)
    autonomy = talk_autonomy(registry)
    for name in body_speech:
        assert not _allowed(autonomy, name), name
    assert _allowed(autonomy, "respond") and _allowed(autonomy, "announce")
