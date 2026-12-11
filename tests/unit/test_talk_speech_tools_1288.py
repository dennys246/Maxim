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

import pytest

from maxim.tools.base import Tool, ToolResult
from maxim.utils.input_source import InputSource

ROOT = Path(__file__).resolve().parents[2]


class _BodySpeak(Tool):
    """A body's speech affordance as the tool bridge builds one: speech declared by ``speech_params``, named by no
    list (``embodiment/tool_bridge.py`` copies the YAML's ``speech_param`` onto the generated tool)."""

    name = "base_humanoid_speak"
    description = "Speak aloud through the body."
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
    """Talk's own registry (console/handle.py builds it this way), plus ``say`` and a body's speech affordance."""
    from maxim.runtime.bootstrap import build_tool_registry
    from maxim.tools.narrative import SayTool
    from maxim.utils.response_output import ResponseOutput

    registry = build_tool_registry(
        internet_launch_enabled=False,
        operational_mode="active",
        response_output=ResponseOutput(sandbox_path=str(tmp_path)),
        allowed_dirs_override=[str(tmp_path)],
    )
    for tool in (SayTool(), _BodySpeak(), _NotSpeech()):
        if registry.find(tool.name) is None:
            registry.register(tool)
    return registry


def _allowed(autonomy: Any, tool: str) -> bool:
    return autonomy.can_execute_action({"tool_name": tool}, origin=InputSource.OPERATOR)[0]


@pytest.mark.xfail(
    strict=True, reason="#1288 console-talk-tools: TALK_CONVERSATIONAL_TOOLS still names the speech tools"
)
def test_talk_allows_every_registered_speech_tool_and_nothing_else_new(tmp_path: Path) -> None:
    from maxim.console.handle import talk_autonomy

    registry = _talk_registry(tmp_path)
    autonomy = talk_autonomy(registry)
    for tool in ("respond", "speak", "say", "base_humanoid_speak"):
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


@pytest.mark.xfail(
    strict=True, reason="#1288 console-talk-tools: TALK_CONVERSATIONAL_TOOLS still names the speech tools"
)
def test_the_console_handle_names_no_speech_tool_in_a_literal() -> None:
    """The structural half: no set/list/tuple literal in console/handle.py spells a speech tool's name, so a new
    speech tool (or a body's) cannot be missed by a copied list again."""
    speech = _speech_tool_names()
    assert {"respond", "speak", "say"} <= speech
    tree = ast.parse((ROOT / "src/maxim/console/handle.py").read_text())
    offenders = [
        (node.lineno, sorted(_literal_strings(node) & speech))
        for node in ast.walk(tree)
        if _literal_strings(node) & speech
    ]
    assert not offenders, offenders
