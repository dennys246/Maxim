"""The replan prompt's prior-attempts section renders from real episodes (#845 item 1, 1.4.0 gate item 845.item1).

``runtime/loop_state.py::_extract_episode_actions`` read ``episode.content`` (``EpisodicMemory`` has none) and
``metadata["plan_actions"]`` (nothing in ``src/`` writes it), so on a real Hippocampus the "Prior Plan Attempts — ALL
FAILED" section never rendered. The replanner tests passed only because their ``FakeEpisode`` carried a ``.content``
dict. These tests store real ``EpisodicMemory`` records in a real ``Hippocampus`` and read back what the prompt gets.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from uuid import uuid4

import pytest

from maxim.memory.encoding import EncodingSignals
from maxim.memory.hippocampus import Hippocampus, HippocampusConfig
from maxim.memory.types import Action, CompressedMemory, Context, Decision, EpisodicMemory, Outcome, Perception


@dataclass
class _FailedResult:
    success: bool = False
    error: str = "the cup slipped"
    error_kind: str = "tool_error"
    output: str = ""


@pytest.fixture
def hippo() -> Hippocampus:
    return Hippocampus(HippocampusConfig(persistence_path=None))


def _episode(hippo: Hippocampus, tool: str, params: dict, *, success: bool | None, goal: str = "get water") -> str:
    ep = EpisodicMemory(
        id=str(uuid4()),
        timestamp=time.time(),
        perception=Perception(detected_objects=["mug"]),
        context=Context(active_goal=goal),
        decision=Decision(intent={"goal": goal}),
        action=Action(tool_name=tool, tool_params=params),
        outcome=Outcome(success=success, error=None if success else "it failed"),
    )
    hippo.capture(record=ep, encoding=EncodingSignals.unmeasured("api"))
    return ep.id


@pytest.mark.xfail(strict=True, reason="#845 item 1: _extract_episode_actions reads fields real episodes lack")
def test_the_replan_prompt_lists_the_failed_attempts_a_real_hippocampus_recalls(hippo: Hippocampus) -> None:
    from maxim.runtime.loop_state import _build_replan_context

    _episode(hippo, "grasp", {"obj": "cup"}, success=False)
    _episode(hippo, "reach", {"target": "tap"}, success=False)
    _episode(hippo, "look", {}, success=True)  # a success is not a failed attempt
    ctx = _build_replan_context({"goal": "get water"}, {"tool_name": "grasp"}, _FailedResult(), None, hippocampus=hippo)

    attempts = sorted(ctx.prior_attempt_actions, key=lambda a: a[0]["tool_name"])
    assert attempts == [
        [{"tool_name": "grasp", "params": {"obj": "cup"}}],
        [{"tool_name": "reach", "params": {"target": "tap"}}],
    ]
    section = ctx.to_llm_prompt_section()
    assert "Prior Plan Attempts (2 total — ALL FAILED)" in section
    assert "- grasp" in section and "- reach" in section and "- look" not in section


@pytest.mark.xfail(strict=True, reason="#845 item 1: _extract_episode_actions reads fields real episodes lack")
def test_a_compressed_failed_record_is_an_attempt_without_params() -> None:
    from maxim.runtime.loop_state import _extract_episode_actions

    record = CompressedMemory(id="c1", timestamp=time.time(), goal="get water", tool_name="grasp", success=False)
    assert _extract_episode_actions(record) == [{"tool_name": "grasp", "params": {}}]
