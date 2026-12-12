"""#1840 build_loop_stack: the sub-simulation AUT (``simulation/tools.py::SpawnSubSimulationTool``) migrated onto
``bootstrap.run_loop_stack`` with its component set unchanged (owner Q1, 2026-11-27).

The keywords it passed before the migration are pinned to their values; every other loop argument must be the
loop's own default, so a subsystem the migration stated as ``None`` cannot have changed what the loop receives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.unit.test_loop_stack_api_cli_equivalence import _assert_rest_is_default, _recorder

# The keywords the sub-AUT's call passed before the migration (tools.py, the pre-#1840 call).
_SUBSIM_STATES = {
    "agent",
    "environment",
    "state",
    "memory",
    "decision_engine",
    "executor",
    "autonomy_controller",
    "llm_worker",
    "max_steps",
    "stop_event",
    "target_hz",
    "percept_source",
    "response_policy",
    "action_sink",
    "state_home",
}


@pytest.mark.parametrize("with_router", [False, True])
def test_the_sub_aut_states_its_old_arguments_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_router: bool
) -> None:
    import maxim.agents.llm_worker as LW
    import maxim.simulation.bridge as bridge_mod
    from maxim.runtime import agent_loop
    from maxim.runtime.bootstrap import build_executor
    from maxim.simulation.tools import SpawnSubSimulationTool
    from maxim.tools.registry import ToolRegistry
    from tests.policy_helpers import TEST_POLICY
    from tests.unit.test_agent_router_slots_1228 import _Router

    monkeypatch.chdir(tmp_path)
    calls, record = _recorder()
    bound: list[Any] = []

    def loop(*args: Any, **kwargs: Any) -> None:  # also records the identity the loop thread runs under (#1227)
        from maxim.utils.http import current_context

        bound.append(current_context())
        record(*args, **kwargs)

    monkeypatch.setattr(agent_loop, "run_agentic_loop", loop)
    monkeypatch.setattr(
        "maxim.agents.maxim_agent.MaximAgent", lambda *a, **kw: MagicMock(name="sub_agent", memory_hub=None)
    )

    class _Worker:
        acting_coach, is_embodied = None, False

        def __init__(self, **kw: Any) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self, *a: Any, **k: Any) -> None:
            pass

    monkeypatch.setattr(LW, "LLMWorker", _Worker)
    monkeypatch.setattr(
        bridge_mod.SimulationBridge,
        "send_and_wait",
        lambda self, goal: {"turn": 0, "response": None, "actions": [], "blocked": [], "timed_out": False},
    )
    router = _Router("aut") if with_router else None
    from maxim.utils.call_identity import CallRole

    tool = SpawnSubSimulationTool(
        llm_router=router, sim_tmpdir=str(tmp_path), sandbox_dirs=[str(tmp_path)], role=CallRole.AUT
    )
    executor = build_executor(ToolRegistry([tool]), pain_bus=None, policy=TEST_POLICY)
    from maxim.utils.http import context_scope, new_request_context

    with context_scope(new_request_context(agent_id="sim_aut", session_id="parent-session")):  # the parent AUT's
        out = executor.execute({"tool_name": "spawn_sub_simulation", "params": {"goal": "hello"}})
    if tool._sub_thread is not None:
        tool._sub_thread.join(timeout=10)
    assert out.success, out
    assert not tool._sub_error, tool._sub_error  # run_loop_stack's checks passed
    (merged,) = calls
    from maxim.simulation.tools import SUB_SIM_AUT_AGENT_ID

    assert bound[0] is not None and bound[0].agent_id == SUB_SIM_AUT_AGENT_ID, bound  # #1227: identity=, bound
    assert bound[0].session_id == "parent-session", bound  # carried onto the thread by context_scope(sub_ctx)
    assert _SUBSIM_STATES <= set(merged), sorted(_SUBSIM_STATES - set(merged))
    assert (merged["llm_worker"] is not None) is with_router
    assert merged["max_steps"] == 0 and merged["target_hz"] == 2.0
    assert merged["state_home"] == str(tmp_path)
    bridge = tool.active_sub_bridge
    assert merged["percept_source"] is bridge.percept_source
    assert merged["action_sink"] is bridge.action_sink
    assert merged["response_policy"] is bridge.response_policy
    assert merged["autonomy_controller"] is not None
    _assert_rest_is_default(merged, _SUBSIM_STATES)
