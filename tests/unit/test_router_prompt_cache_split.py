"""Router system/user split for prompt caching (prompt_caching_for_cloud_backends.md Phase 1).

``LLMRouter._generate_tool_response`` splits a ``TOOL_PROMPT`` payload on
``PROMPT_SEGMENT_DELIMITER`` and routes the byte-stable prefix into the system
message (where cloud cache_control lives) and the dynamic remainder into the
user message. Payloads without the delimiter (followup prompts, legacy callers)
keep everything in the user message.
"""

from __future__ import annotations

import dataclasses
from unittest.mock import MagicMock, patch

import pytest

from maxim.agents.prompt_builder import PROMPT_SEGMENT_DELIMITER
from maxim.models.language.config import LLMConfig
from maxim.models.language.cloud_dispatch import SYSTEM_TOOL_RESPONSE
from maxim.models.language.router import LLMRouter


def _make_router() -> LLMRouter:
    cfg = dataclasses.replace(
        LLMConfig(),
        enabled=True,
        providers={
            "fake-peer": {
                "type": "maxim_peer",
                "base_url": "http://127.0.0.1:9999/v1",
                "api_key_env": "FAKE_KEY",
                "model": "fake-model",
                "allow_local_endpoints": True,
                "pricing_required": False,
            }
        },
    )
    return LLMRouter(cfg)


def _capture_complete_text(router: LLMRouter, tool_prompt: str) -> dict[str, str]:
    captured: dict[str, str] = {}

    def fake(system, user, **kw):  # noqa: ANN001
        captured["system"] = system
        captured["user"] = user
        return '{"action":{"tool_name":"respond","params":{}},"confidence":0.9,"reasoning":"x"}', None

    with patch.object(router, "_complete_text", side_effect=fake):
        router._generate_tool_response(MagicMock(), tool_prompt, 0.0, 64)
    return captured


def test_stable_prefix_routed_to_system():
    router = _make_router()
    cap = _capture_complete_text(router, f"STABLE-PREFIX-XYZ{PROMPT_SEGMENT_DELIMITER}DYNAMIC-BODY-ABC")
    assert "STABLE-PREFIX-XYZ" in cap["system"]
    assert "STABLE-PREFIX-XYZ" not in cap["user"]
    assert "DYNAMIC-BODY-ABC" in cap["user"]
    assert "DYNAMIC-BODY-ABC" not in cap["system"]
    # Base JSON-only constant precedes the appended prefix → whole system block
    # is byte-stable and ends at the cache breakpoint.
    assert cap["system"].startswith(SYSTEM_TOOL_RESPONSE)


def test_no_delimiter_keeps_everything_in_user():
    """Followup prompts / legacy callers (no delimiter) behave exactly as
    before: system is the bare constant, all content stays in user."""
    router = _make_router()
    cap = _capture_complete_text(router, "PLAIN-FOLLOWUP-PROMPT-NO-DELIMITER")
    assert cap["system"] == SYSTEM_TOOL_RESPONSE
    assert "PLAIN-FOLLOWUP-PROMPT-NO-DELIMITER" in cap["user"]


def test_empty_stable_prefix_leaves_system_constant():
    """An empty stable segment (delimiter present, prefix blank) must not append
    a trailing separator to the system constant."""
    router = _make_router()
    cap = _capture_complete_text(router, f"{PROMPT_SEGMENT_DELIMITER}ONLY-DYNAMIC")
    assert cap["system"] == SYSTEM_TOOL_RESPONSE
    assert "ONLY-DYNAMIC" in cap["user"]


def test_planning_mode_detected_across_segments():
    """PLANNING-mode detection runs on the full payload before the split — the
    banner lives in the stable prefix, so detecting on the dynamic remainder
    alone would miss it."""
    router = _make_router()
    prefix = "PLANNING MODE - YOU MUST ASK PERMISSION ... APPROVAL"
    cap = _capture_complete_text(router, f"{prefix}{PROMPT_SEGMENT_DELIMITER}the dynamic turn body")
    # Planning system prompt mentions PLANNING; the stable prefix is appended.
    assert "PLANNING" in cap["system"]
    assert prefix in cap["system"]
    assert "the dynamic turn body" in cap["user"]


# ── B2 #1352: the caller's own system prompt (the bare-LLM floor arm) ─────────


_PLANNING_PROMPT = "PLANNING MODE banner. Ask for APPROVAL before acting."


def _capture_with_system(router: LLMRouter, tool_prompt: str, system: str | None) -> dict[str, str]:
    captured: dict[str, str] = {}

    def fake(system, user, **kw):  # noqa: ANN001
        captured["system"] = system
        captured["user"] = user
        return '{"action":{"tool_name":"respond","params":{}},"confidence":0.9,"reasoning":"x"}', None

    with patch.object(router, "_complete_text", side_effect=fake):
        router._generate_tool_response(MagicMock(), tool_prompt, 0.0, 64, system=system)
    return captured


def test_a_caller_system_prompt_replaces_the_maxim_constant_and_keeps_the_split():
    router = _make_router()
    cap = _capture_with_system(router, f"STABLE{PROMPT_SEGMENT_DELIMITER}DYNAMIC", "BARE-SYSTEM")
    assert cap["system"] == "BARE-SYSTEM\n\nSTABLE"
    assert SYSTEM_TOOL_RESPONSE not in cap["system"]
    assert cap["user"] == "DYNAMIC\n\nRespond with ONLY a valid JSON object. No text before or after the JSON."


def test_a_caller_system_prompt_turns_the_planning_swap_off():
    router = _make_router()
    cap = _capture_with_system(router, _PLANNING_PROMPT, "BARE-SYSTEM")
    assert cap["system"] == "BARE-SYSTEM"
    assert "PLANNING mode" not in cap["system"]
    assert cap["user"].endswith("Respond with ONLY a valid JSON object. No text before or after the JSON.")


def test_no_caller_system_prompt_keeps_the_planning_swap():
    """``system=None`` (every Maxim caller) is today's path, the planning branch included."""
    router = _make_router()
    cap = _capture_with_system(router, _PLANNING_PROMPT, None)
    assert "PLANNING mode" in cap["system"]
    assert "<|action_json|>" in cap["user"]


def test_generate_json_threads_tool_system_to_the_tool_path_only():
    router = _make_router()
    with (
        patch.object(router, "enabled", return_value=True),
        patch.object(router, "_get_backend", return_value=MagicMock()),
        patch.object(router, "_generate_tool_response", return_value={"ok": 1}) as tool_path,
    ):
        router.generate_json("TOOL_PROMPT|body", tool_system="BARE-SYSTEM")
        router.generate_json("TOOL_PROMPT|body")
    assert [c.kwargs["system"] for c in tool_path.call_args_list] == ["BARE-SYSTEM", None]


@pytest.mark.parametrize("prompt", ["ANSWER_ONLY|what time is it", "plain prompt", "tool_prompt|lowercase"])
def test_tool_system_on_any_other_prompt_raises(prompt):
    """The bare-LLM arm depends on this: a caller system prompt the router would silently drop is a loud error,
    raised before the router even checks it is enabled."""
    router = _make_router()
    with (
        patch.object(router, "enabled", return_value=False),
        patch.object(router, "_generate_tool_response") as tool_path,
        pytest.raises(ValueError, match="TOOL_PROMPT"),
    ):
        router.generate_json(prompt, tool_system="BARE-SYSTEM")
    tool_path.assert_not_called()


def test_a_tool_call_loads_no_agents_module_and_no_bio_module(tmp_path):
    """The router's first ``TOOL_PROMPT`` call used to import ``agents.prompt_builder`` and ``agents.llm_worker`` (and
    through it the SCN) lazily; both names now live in ``models/language`` (B2 #1352). A fresh interpreter, a scratch
    HOME, the canonical bio list."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from maxim.utils.audit import BIO_LAYERS

    repo = Path(__file__).resolve().parents[2]
    code = f"""
import dataclasses, json, sys
from unittest.mock import MagicMock, patch

import pytest
from maxim.models.language.config import LLMConfig
from maxim.models.language.router import LLMRouter
from maxim.models.language.prompt_formats import PROMPT_SEGMENT_DELIMITER
cfg = dataclasses.replace(LLMConfig(), enabled=True, providers={{"p": {{"type": "maxim_peer",
    "base_url": "http://127.0.0.1:9999/v1", "api_key_env": "FAKE_KEY", "model": "m",
    "allow_local_endpoints": True, "pricing_required": False}}}})
router = LLMRouter(cfg)
reply = '{{"action":{{"tool_name":"respond","params":{{"message":"hi"}}}},"confidence":0.9,"reasoning":"x"}}'
with patch.object(router, "_complete_text", return_value=(reply, None)), \\
        patch.object(router, "_get_backend", return_value=MagicMock()):
    out = router.generate_json("TOOL_PROMPT|S" + PROMPT_SEGMENT_DELIMITER + "D", tool_system="BARE")
assert out["action"]["tool_name"] == "respond", out
bio = tuple("maxim." + e for e in {list(BIO_LAYERS)!r}) + ("maxim.agents",)
print(json.dumps(sorted(m for m in sys.modules if any(m == b or m.startswith(b + ".") for b in bio))))
"""
    env = dict(os.environ, PYTHONPATH=str(repo / "src"), HOME=str(tmp_path))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
