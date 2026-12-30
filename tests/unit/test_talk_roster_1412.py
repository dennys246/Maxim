"""#1412: the prompt roster never advertises a tool the autonomy controller forbids.

Found by maxim-pulse on the 1.3.3 candidate: Console Talk forbids every non-conversational tool through
``SafetyConstraints.forbidden_tools`` (``console/handle.py::_launch_talk_loop``), but the agent loop filtered the
prompt's roster only through ``executor.permits`` (the mode and ``AgentPermissions``, bugs ledger D82). The model was
shown ``bash``, chose it to fetch news, and was refused. D82's rule ("advertise only what will be let through") now
covers autonomy forbids too: the static ``SafetyConstraints.forbidden_tools``, never the moment's pause or rate.
"""

from __future__ import annotations

from maxim.runtime.tool_policy import UNBOUND_TOOL_RESOLVER

import inspect
from types import SimpleNamespace

from tests.policy_helpers import TEST_POLICY


def _controller(forbidden: set[str]):
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel, SafetyConstraints

    return AutonomyController(
        tool_resolver=UNBOUND_TOOL_RESOLVER,
        initial_level=AutonomyLevel.AUTONOMOUS,
        safety_constraints=SafetyConstraints(forbidden_tools=frozenset(forbidden)),
        voice_max_actions_per_minute=6,
    )


def test_an_autonomy_forbidden_tool_is_not_advertised() -> None:
    from maxim.runtime import loop_state

    executor = SimpleNamespace(permits=lambda _t: True)
    tools = ["respond", "bash", "read_file", "write_file"]
    shown = loop_state._advertisable_tools(tools, executor, _controller({"bash", "write_file"}))
    assert shown == ["respond", "read_file"]


def test_the_forbid_check_is_static_not_the_moment() -> None:
    """A pause blocks execution for now; it must not reshape the roster (the tool comes back when unpaused)."""
    ctrl = _controller({"bash"})
    ctrl.emergency_halt("test")  # pauses execution
    assert ctrl.forbids_tool("bash") is True
    assert ctrl.forbids_tool("respond") is False


def test_both_roster_sites_in_the_loop_use_the_one_filter() -> None:
    """The prompt roster and the loop-cap message's "available tools" list: both advertise tools to the model."""
    from maxim.runtime import loop_request
    from maxim.turn import caps

    # The loop-cap message moved with §4 (slice 8, ``_same_tool_cap``), its policy into ``turn.caps.same_tool_cap``
    # (B2 #1352: the filter there is ``turn.mode.advertisable_tools``, which ``loop_state._advertisable_tools`` names);
    # the prompt roster moved with §6 (slice 7b).
    src = inspect.getsource(caps.same_tool_cap) + inspect.getsource(loop_request._surface_tools)
    assert src.count("advertisable_tools(") == 2
    assert "executor.permits(t)" not in src


# ── review-round folds: one gate (the executor), the real Talk controller ──────────────────────────────


def _talk_executor():
    from maxim.console.handle import talk_autonomy
    from maxim.runtime.executor import Executor
    from maxim.runtime.loop_setup import _prepare_executor
    from maxim.runtime.state import RuntimeState
    from maxim.tools.registry import ToolRegistry
    from maxim.tools.filesystem import BashTool, ReadFileTool

    registry = ToolRegistry()
    registry.register(BashTool())
    registry.register(ReadFileTool())
    autonomy = talk_autonomy(registry)
    state = RuntimeState()
    state.data["mode"] = "active"  # Talk's own run mode (console/handle.py): the mode alone lets bash run
    executor = _prepare_executor(Executor(registry, policy=TEST_POLICY), None, state, autonomy_controller=autonomy)
    return executor, autonomy, registry


def test_the_real_talk_controller_hides_bash_from_the_roster_and_the_executor() -> None:
    """The composition pulse hit: console/handle.py's Talk controller, wired by the loop's own setup."""
    from maxim.runtime import loop_state

    executor, autonomy, registry = _talk_executor()
    assert "bash" in registry.list_all()  # the tool exists; Talk must still never be shown it
    from maxim.runtime.executor import Executor
    from maxim.runtime.loop_setup import _prepare_executor
    from maxim.runtime.state import RuntimeState

    control_state = RuntimeState()
    control_state.data["mode"] = "active"
    assert _prepare_executor(Executor(registry, policy=TEST_POLICY), None, control_state).permits(
        "bash"
    )  # control: no forbid wired
    assert not executor.permits("bash")
    shown = loop_state._advertisable_tools(registry.list_all(), executor, autonomy)
    assert "bash" not in shown and "read_file" in shown


def test_no_executor_error_suggests_a_forbidden_tool() -> None:
    """The second channel both review lenses found: an unknown tool's 'Did you mean' and 'Available tools' lists."""
    executor, _autonomy, _registry = _talk_executor()
    assert "bash" not in executor._runnable_tools()
    assert all(
        not executor.permits(t) or t in {"respond", "speak", "read_file", "glob", "sense_tools"}
        for t in executor._runnable_tools()
    )


def test_an_executor_that_cannot_take_the_forbid_list_fails_at_setup() -> None:
    """76af40ee: the forbid source is wired unconditionally, like the mode source, so an executor without
    ``set_forbid_source`` fails loudly at setup instead of silently advertising tools the loop forbids."""
    import pytest

    from maxim.runtime.loop_setup import _prepare_executor
    from maxim.runtime.state import RuntimeState

    no_forbid = SimpleNamespace(set_mode_source=lambda _src: None)
    with pytest.raises(AttributeError, match="set_forbid_source"):
        _prepare_executor(no_forbid, None, RuntimeState(), autonomy_controller=_controller({"bash"}))
    with pytest.raises(AttributeError, match="set_forbid_source"):  # even with no controller to wire
        _prepare_executor(no_forbid, None, RuntimeState())
