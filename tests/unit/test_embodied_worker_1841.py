"""#1841 (owner decision 2026-11-29, after review): talk with a body and ``maxim.run(robot=...)`` stay DISEMBODIED.

``is_embodied=True`` selects the prompt builder's body-only-scene prompt: the identity says "You do NOT talk or
explain", the tool guidance says "there is no generic 'respond' or 'speak' in this scene", and the Acting Coach adds
an "act, don't ask" block. Talk's policy (``talk_autonomy``) allows only the conversational tools and hides every
body tool, so embodying talk would forbid the one tool that answers. ``maxim.run(robot=)`` matches the CLI's
``--robot``, which never embodies (only ``--embodiment``, a SEM scene with body-prefixed tools, does).

These pin the decision: an entry point that starts embodying here has to change a test, not slip in.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.unit.test_api_core import _RunTestWorker, mocked_run_runtime  # noqa: F401  (fixture)
from tests.unit.test_bounded_stop_handle_1536 import _handle


def _spy_run_loop_stack(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record what ``run_loop_stack`` is handed, then run the REAL one (its checks compare both against the worker)."""
    from maxim.runtime import bootstrap

    real, seen = bootstrap.run_loop_stack, []

    def spy(**kw: Any) -> Any:
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(bootstrap, "run_loop_stack", spy)
    return seen


def test_a_talk_handle_with_a_body_starts_a_disembodied_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Through the real ``_ensure_talk_loop`` (the one place talk builds its worker), with a body wired."""
    import maxim.agents.llm_worker as llm_worker_mod
    import maxim.console.handle as handle_mod

    router = SimpleNamespace(n_ctx=4096, get_token_counter=lambda: None)
    monkeypatch.setattr(handle_mod, "_build_talk_router", lambda: router)

    class _Worker:
        def __init__(self, **kw: Any) -> None:
            self.acting_coach, self.is_embodied, self.entity_spec = None, False, None  # LLMWorker's defaults

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setattr(llm_worker_mod, "LLMWorker", _Worker)
    h = _handle()
    h.instance.embodiment = object()  # the executor HAS a body (AgentConfig.embodiment_ref)
    h._talk_generation = None
    h._workspace = tmp_path / "ws"
    launched: list[Any] = []
    h._launch_talk_loop = lambda worker, workspace: launched.append(worker) or SimpleNamespace()
    h._ensure_talk_loop()
    (worker,) = launched
    assert worker.is_embodied is False and worker.acting_coach is None and worker.entity_spec is None


def test_the_talk_loop_is_handed_no_coach_and_no_embodiment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from maxim.runtime import agent_loop
    from tests.unit.test_loop_stack_talk_equivalence import _fake_worker, _instance

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(agent_loop, "run_agentic_loop", lambda *a, **kw: calls.append(kw))
    seen = _spy_run_loop_stack(monkeypatch)
    h = _handle()
    h.instance = _instance()
    with h._talk_lock:
        h._launch_talk_loop(_fake_worker(), tmp_path / "ws")
    h._talk_thread.join(timeout=10)
    assert len(calls) == 1, "the real run_loop_stack refused talk's call"
    (kw,) = seen
    assert kw["acting_coach"] is None and kw["is_embodied"] is False


@pytest.mark.parametrize("robot", ["simulated", None])
def test_maxim_run_stays_disembodied_with_or_without_a_robot(
    mocked_run_runtime: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    robot: str | None,
) -> None:
    rt = mocked_run_runtime
    if robot is not None:
        controller = SimpleNamespace(robot_id="api-robot", disconnect=lambda: None)
        lease = rt.api._RunRobotLease(
            controller=controller, registration_key=robot, owns_connection=True, woke_for_run=True
        )
        monkeypatch.setattr(rt.api, "_connect_robot_for_run", lambda robot_type: lease)
        monkeypatch.setattr(rt.api, "_release_run_robot", lambda lease: None)
    seen = _spy_run_loop_stack(monkeypatch)
    rt.api.run(model="test-profile", robot=robot, headless=False, home_dir=str(tmp_path), learning=False)
    assert len(rt.loop_calls) == 1, "the real run_loop_stack refused api.run's call"
    (worker,) = _RunTestWorker.instances
    (kw,) = seen
    assert worker.is_embodied is False and worker.acting_coach is None
    assert kw["acting_coach"] is None and kw["is_embodied"] is False


def test_the_reason_the_embodied_prompt_forbids_generic_respond(tmp_path) -> None:
    """Why the decision holds: with is_embodied the tool guidance denies the generic respond talk depends on. If this
    stops being true (the prompt is gated on the roster instead), #1841's decision can be revisited."""
    from maxim.agents.prompt_builder import build_identity_section, build_tool_guidance_core
    from maxim.console.handle import talk_conversational_tools
    from maxim.runtime.bootstrap import build_tool_registry
    from maxim.utils.response_output import ResponseOutput

    registry = build_tool_registry(  # built the way console/handle.py builds Talk's
        internet_launch_enabled=False,
        operational_mode="active",
        response_output=ResponseOutput(sandbox_path=str(tmp_path)),
        allowed_dirs_override=[str(tmp_path)],
        approval_exempt=False,  # Talk is a person's channel, never exempt (#1944)
    )
    tools = set(talk_conversational_tools(registry))  # talk's real roster
    assert "respond" in tools
    assert "no generic 'respond'" in build_tool_guidance_core("active", is_embodied=True, tools=tools)
    assert "no generic 'respond'" not in build_tool_guidance_core("active", is_embodied=False, tools=tools)

    from tests.unit.test_narrator_deliberation_1052 import _request  # a real LLMRequest

    def identity(embodied: bool) -> str:
        req = _request(is_embodied=embodied)
        return build_identity_section(req.mode, req)

    assert "You do NOT talk" in identity(True) and "You do NOT talk" not in identity(False)
