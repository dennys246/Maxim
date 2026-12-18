"""#1083 — an APPROVED planning proposal is credited to the situation it was proposed in.

``run_agentic_loop`` step 4 (``AutonomyLevel.PLANNING``) queues the proposal as an autonomy
``Proposal``; step 5 executes approved ones and records their outcome with
the proposal's situation. Before the fix it read ``proposal.cluster_id`` / ``proposal.clusters``,
which ``Proposal`` never had, so the outcome record raised ``AttributeError`` AFTER the tool ran: a
false "Approved action failed" ERROR, then the ``except`` handler's own record raised again and
ended the run. Owner decision (2026-10-04): the situation is keyed to PROPOSAL time, so the queued
``Proposal`` references its ``LLMProposal`` (``source``) and the approved path credits the same
situation key as the autonomous path. Deleting the ``source=`` assignment fails test (a).

Driven through the real loop: substrate-primary (so no LLM worker is needed) with the substrate
proposer replaced by one that returns a proposal carrying clusters, and a PLANNING controller
whose queue is approved the moment the loop submits to it — standing in for the human (or
embedder) who calls ``proposal_queue.approve``, with ``interactive`` on, as an embedder that approves plans itself
runs. In OFF mode the loop's own auto-approve would approve instead, a MACHINE approval (#1185) that lifts only the
PLANNING gate, so it cannot stand in for a person here.
"""

from __future__ import annotations

from maxim.utils.input_source import InputSource

from maxim.runtime.tool_policy import UNBOUND_TOOL_RESOLVER

import logging
from typing import Any

import pytest

from tests.policy_helpers import TEST_POLICY

_CLUSTERS = {"interoception": "c_intero_7", "world": "c_world_3"}
_TOOL = "probe_1083"


def _run_loop_once(monkeypatch: pytest.MonkeyPatch, tmp_path) -> tuple[list[dict[str, Any]], list[str]]:
    """Run the loop until the approved proposal's outcome is recorded; return (outcome kwargs, executed)."""
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel
    from maxim.agents.llm_types import LLMProposal
    from maxim.agents.maxim_agent import MaximAgent
    from maxim.utils.call_identity import CallRole
    from maxim.environment.filesystem_env import FileSystemEnv
    from maxim.runtime import agent_loop as AL
    from maxim.runtime import substrate_proposal, tool_dispatch
    from maxim.runtime.bootstrap import build_decision_engine, build_executor, build_memory
    from maxim.runtime.state import RuntimeState
    from maxim.tools.base import Tool, ToolOutput
    from maxim.tools.registry import ToolRegistry

    executed: list[str] = []

    class _Probe(Tool):
        name = _TOOL
        description = "stub"
        input_schema: dict = {}

        def execute(self, **kwargs):
            executed.append(_TOOL)
            return ToolOutput(success=True, output="done")

    registry = ToolRegistry()
    registry.register(_Probe())
    executor = build_executor(registry, pain_bus=None, policy=TEST_POLICY)

    proposed: list[int] = []

    def _propose(**_kw):
        if proposed:
            return None
        proposed.append(1)
        return LLMProposal(
            origin=InputSource.OPERATOR,  # a typed turn's proposal (#1729)
            request_id="p-1083",
            action={"tool_name": _TOOL, "params": {}},
            reasoning="probe",
            strategy_used="substrate-primary",
            confidence=0.9,
            mode_goal_achieved=False,
            triggering_input="",
            cluster_id=_CLUSTERS["interoception"],
            clusters=dict(_CLUSTERS),
        )

    outcomes: list[dict[str, Any]] = []
    real_record = tool_dispatch.record_outcome

    def _spy_record(**kw):
        if kw.get("tool_name") == _TOOL:
            outcomes.append(kw)
        return real_record(**kw)

    monkeypatch.setattr(substrate_proposal, "propose_via_substrate", _propose)
    monkeypatch.setattr(tool_dispatch, "record_outcome", _spy_record)

    controller = AutonomyController(tool_resolver=UNBOUND_TOOL_RESOLVER, voice_max_actions_per_minute=6)
    assert controller.current_level == AutonomyLevel.PLANNING
    queue = controller.proposal_queue
    from maxim.simulation import sim_logger

    # The operator approves plans itself, so it runs with interactive on (OFF mode is the machine's approval, #1185).
    monkeypatch.setattr(sim_logger, "_interactive_mode", sim_logger.InteractiveMode.ON)
    real_submit = queue.submit

    def _submit_and_approve(proposal):
        real_submit(proposal)
        assert queue.approve(proposal.id, approved_by="test:operator")

    monkeypatch.setattr(queue, "submit", _submit_and_approve)
    state = RuntimeState()
    state.data["mode"] = "active"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    agent = MaximAgent(shared_router=None, role=CallRole.AUT)
    try:
        AL.run_agentic_loop(
            agent,
            FileSystemEnv(str(workspace)),
            state,
            build_memory(),
            build_decision_engine(),
            executor,
            autonomy_controller=controller,
            aut_mode="substrate-primary",
            max_steps=6,
            target_hz=200.0,
            idle_sleep_s=0.0,
        )
    finally:
        agent.stop_plan_threads()  # #1263: the run's end stops the agent's plan writers
    return outcomes, executed


@pytest.mark.timeout(60)
def test_approved_proposal_is_credited_to_its_proposal_time_situation(monkeypatch, tmp_path):
    """(a) The approved outcome reaches the recorder with the proposal's clusters, and the run ends normally."""
    outcomes, executed = _run_loop_once(monkeypatch, tmp_path)
    assert executed == [_TOOL], "the approved proposal never reached its tool"
    assert len(outcomes) == 1, outcomes
    assert outcomes[0]["success"] is True
    assert outcomes[0]["cluster_id"] == _CLUSTERS["interoception"]
    assert outcomes[0]["clusters"] == _CLUSTERS


@pytest.mark.timeout(60)
def test_a_successful_approved_action_logs_no_failure(monkeypatch, tmp_path, caplog):
    """(b) A tool that succeeded is reported as no failure: no ERROR on the loop's logger, no ``plan_refused`` and
    no ``goal_failed`` event. (Re-pointed by #1085: the old "Approved action failed" string no longer exists.)"""
    from maxim.utils import structured_logging

    events: list[str] = []
    buffer = structured_logging.get_abstraction_buffer()
    real_append = buffer.append

    def _append(record):
        if getattr(record, "source", None) == "agent_loop":
            events.append(record.event)
        return real_append(record)

    monkeypatch.setattr(buffer, "append", _append)
    with caplog.at_level(logging.ERROR, logger="maxim.runtime.agent_loop"):
        _, executed = _run_loop_once(monkeypatch, tmp_path)
    assert executed == [_TOOL]
    assert "tool_called" in events  # the observation itself is live
    assert "plan_refused" not in events and "goal_failed" not in events
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
