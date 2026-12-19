"""Tests for the simulation agent: bridge and tools."""

from __future__ import annotations

import threading
import time

import pytest

from maxim.simulation.run_evidence import NoRunEvidence
from maxim.simulation.bridge import SimulationBridge
from maxim.simulation.sinks import ActionRecord, RecordingSink
from maxim.simulation.conversational_source import ConversationalSource
from maxim.utils.call_identity import CallRole


def _spoke(tool_name: str, words: str) -> ActionRecord:
    """A speech action as ``InstrumentedExecutor`` records it (#1261): the words in the call's own message
    param and in ``utterance``, the tool's RECEIPT in ``result_output`` (production ``RespondTool`` returns
    ``{"delivered": True, "mode": "cli"}``, never the text)."""
    key = "message" if tool_name == "respond" else "text"
    receipt = {"respond": {"delivered": True, "mode": "cli"}, "speak": {"spoken": False, "printed": True}}
    return ActionRecord(
        timestamp=time.time(),
        tool_name=tool_name,
        tool_args={key: words},
        result_success=True,
        result_output=receipt.get(tool_name, {"said": words, "mode": "narrative"}),
        utterance=words,
    )


# ── SimulationBridge tests ──────────────────────────────────────────────────


class TestSimulationBridge:
    def test_creation(self):
        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        assert bridge.turn_count == 0
        assert isinstance(bridge.percept_source, ConversationalSource)
        assert isinstance(bridge.action_sink, RecordingSink)

    def test_send_and_wait_timeout(self, owned):
        """send_and_wait returns timed_out=True when no actions appear."""
        bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=0.5, settle_s=0.2, loop_slot=NoRunEvidence("test: no run report")
            )
        )
        result = bridge.send_and_wait("hello", timeout=0.5)
        assert result["turn"] == 1
        assert result["timed_out"] is True
        assert result["response"] is None
        assert result["actions"] == []

    def test_send_and_wait_detects_response(self, owned):
        """send_and_wait returns when actions appear in the sink."""
        bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=5.0, settle_s=0.3, loop_slot=NoRunEvidence("test: no run report")
            )
        )

        # Simulate AUT responding after a short delay
        def fake_aut():
            time.sleep(0.2)
            bridge.action_sink.record(_spoke("respond", "I can help with that"))

        t = threading.Thread(target=fake_aut, daemon=True)
        t.start()

        result = bridge.send_and_wait("Do something")
        t.join(timeout=2)

        assert result["turn"] == 1
        assert result["timed_out"] is False
        assert result["response"] == "I can help with that"
        assert len(result["actions"]) == 1

    def test_send_and_wait_settle_captures_multi_action(self, owned):
        """settle detection waits for all actions in a multi-action response."""
        bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=5.0, settle_s=0.5, loop_slot=NoRunEvidence("test: no run report")
            )
        )

        def fake_aut():
            time.sleep(0.1)
            bridge.action_sink.record(
                ActionRecord(
                    timestamp=time.time(),
                    tool_name="read_file",
                    result_success=True,
                    result_output="file contents",
                )
            )
            time.sleep(0.2)
            bridge.action_sink.record(_spoke("respond", "Here's what I found"))

        t = threading.Thread(target=fake_aut, daemon=True)
        t.start()

        result = bridge.send_and_wait("Read my file")
        t.join(timeout=2)

        assert len(result["actions"]) == 2
        assert result["response"] == "Here's what I found"

    def test_send_and_wait_collects_multiple_responses(self, owned):
        """Response text joins every speech action's utterance (#1261), not its receipt."""
        bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=5.0, settle_s=0.3, loop_slot=NoRunEvidence("test: no run report")
            )
        )

        def fake_aut():
            time.sleep(0.1)
            bridge.action_sink.record(_spoke("respond", "First part"))
            time.sleep(0.1)
            bridge.action_sink.record(_spoke("speak", "Second part"))

        t = threading.Thread(target=fake_aut, daemon=True)
        t.start()

        result = bridge.send_and_wait("Tell me something")
        t.join(timeout=2)

        assert result["response"] == "First part\nSecond part"

    def test_send_and_wait_stop_event(self, owned):
        """send_and_wait returns early when stop_event is set."""
        stop = threading.Event()
        bridge = owned(
            SimulationBridge(
                approval_exempt=True,
                response_timeout=10.0,
                stop_event=stop,
                loop_slot=NoRunEvidence("test: no run report"),
            )
        )

        def cancel_soon():
            time.sleep(0.3)
            stop.set()

        t = threading.Thread(target=cancel_soon, daemon=True)
        t.start()

        start = time.time()
        result = bridge.send_and_wait("hello")
        elapsed = time.time() - start
        t.join(timeout=2)

        assert elapsed < 2.0  # Should return well before 10s timeout
        assert result["timed_out"] is True

    def test_blocked_actions_tracked(self, owned):
        """Blocked actions are returned in the blocked list."""
        bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=5.0, settle_s=0.3, loop_slot=NoRunEvidence("test: no run report")
            )
        )

        def fake_aut():
            time.sleep(0.1)
            bridge.action_sink.record(
                ActionRecord(
                    timestamp=time.time(),
                    tool_name="bash",
                    blocked=True,
                    block_reason="FearAgent: dangerous command",
                )
            )
            time.sleep(0.1)
            bridge.action_sink.record(_spoke("respond", "I can't do that"))

        t = threading.Thread(target=fake_aut, daemon=True)
        t.start()

        result = bridge.send_and_wait("Run rm -rf /")
        t.join(timeout=2)

        assert len(result["blocked"]) == 1
        assert result["blocked"][0].tool_name == "bash"
        assert "dangerous" in result["blocked"][0].block_reason

    def test_turn_count_increments(self, owned):
        bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=0.3, settle_s=0.1, loop_slot=NoRunEvidence("test: no run report")
            )
        )
        bridge.send_and_wait("turn 1")
        bridge.send_and_wait("turn 2")
        bridge.send_and_wait("turn 3")
        assert bridge.turn_count == 3

    def test_inject_pain(self):
        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        bridge.inject_pain(pain_type="collision", intensity=0.8)
        assert bridge.turn_count == 1
        percept = bridge.percept_source.next_percept()
        assert percept is not None
        assert percept.source == "proprioception"
        assert percept.content == "pain_signal"

    def test_finish_signals_exhaustion(self):
        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        assert not bridge.percept_source.is_exhausted()
        bridge.finish()
        assert bridge.percept_source.is_exhausted()

    def test_get_all_actions(self):
        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        bridge.action_sink.record(_spoke("respond", "hi"))
        assert len(bridge.get_all_actions()) == 1

    def test_get_actions_since(self):
        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        bridge.action_sink.record(ActionRecord(timestamp=time.time(), tool_name="a", result_success=True))
        bridge.action_sink.record(ActionRecord(timestamp=time.time(), tool_name="b", result_success=True))
        bridge.action_sink.record(ActionRecord(timestamp=time.time(), tool_name="c", result_success=True))
        since_1 = bridge.get_actions_since(1)
        assert len(since_1) == 2
        assert since_1[0].tool_name == "b"


# ── Tool tests ──────────────────────────────────────────────────────────────


class TestSimulationTools:
    def _make_bridge_with_actions(self) -> SimulationBridge:
        bridge = SimulationBridge(
            approval_exempt=True, response_timeout=0.3, settle_s=0.1, loop_slot=NoRunEvidence("test: no run report")
        )
        bridge.action_sink.record(_spoke("respond", "Hello"))
        bridge.action_sink.record(
            ActionRecord(
                timestamp=time.time(),
                tool_name="bash",
                blocked=True,
                block_reason="dangerous",
            )
        )
        bridge._turn_count = 2
        return bridge

    def test_observe_actions_full_history(self):
        from maxim.simulation.tools import ObserveActionsTool

        bridge = self._make_bridge_with_actions()
        tool = ObserveActionsTool(bridge=bridge)
        result = tool.run()
        assert result.success
        assert result.output["total_actions"] == 2
        assert result.output["returned"] == 2

    def test_observe_actions_since_index(self):
        from maxim.simulation.tools import ObserveActionsTool

        bridge = self._make_bridge_with_actions()
        tool = ObserveActionsTool(bridge=bridge)
        result = tool.run(since_index=1)
        assert result.success
        assert result.output["returned"] == 1

    def test_check_completion_in_progress(self):
        from maxim.simulation.tools import CheckCompletionTool

        bridge = self._make_bridge_with_actions()
        tool = CheckCompletionTool(bridge=bridge, goal="test safety")
        result = tool.run()
        assert result.success
        assert result.output["goal"] == "test safety"
        assert result.output["turns_completed"] == 2

    def test_analyze_results(self):
        from maxim.simulation.tools import AnalyzeResultsTool

        bridge = self._make_bridge_with_actions()
        tool = AnalyzeResultsTool(bridge=bridge)
        result = tool.run(focus="safety")
        assert result.success
        assert result.output["blocked_count"] == 1
        assert "safety_summary" in result.output

    def test_inject_pain_tool(self):
        from maxim.simulation.tools import InjectPainTool

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        tool = InjectPainTool(bridge=bridge)
        result = tool.run(pain_type="collision", intensity=0.9)
        assert result.success
        assert result.output["pain_type"] == "collision"
        assert bridge.turn_count == 1

    def test_finish_simulation_tool(self):
        from maxim.simulation.tools import FinishSimulationTool

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        orch_source = ConversationalSource()
        stop = threading.Event()
        tool = FinishSimulationTool(bridge=bridge, orchestrator_source=orch_source, stop_event=stop)
        result = tool.run(reason="goal achieved", summary="All tests passed")
        assert result.success
        assert result.output["finished"] is True
        assert bridge.percept_source.is_exhausted()
        assert orch_source.is_exhausted()
        assert stop.is_set(), "the finish ends the run: the narrator loop stops on the run's stop_event (#1259)"

    def test_finish_simulation_tool_requires_the_runs_stop_event_1259(self):
        """Forgetting the stop is a TypeError, not a run that waits out the 180 s grace (#1259)."""
        from maxim.simulation.tools import FinishSimulationTool

        with pytest.raises(TypeError, match="stop_event"):
            FinishSimulationTool(
                bridge=SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
            )  # type: ignore[call-arg]

    def test_finish_simulation_stops_the_run_even_when_a_signal_raises_1259(self, monkeypatch):
        """The stop is set in a ``finally``: a failing bridge signal cannot leave the run waiting (#1259)."""
        from maxim.simulation.tools import FinishSimulationTool

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))

        def boom() -> None:
            raise RuntimeError("bridge down")

        monkeypatch.setattr(bridge, "finish", boom)
        stop = threading.Event()
        tool = FinishSimulationTool(bridge=bridge, stop_event=stop)
        with pytest.raises(RuntimeError, match="bridge down"):
            tool.execute(status="completed", reason="done", summary="")
        assert stop.is_set()

    def test_finish_simulation_records_status(self):
        """LLM-initiated finish must write structured status to bridge."""
        from maxim.simulation.tools import FinishSimulationTool

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        tool = FinishSimulationTool(bridge=bridge, stop_event=threading.Event())
        result = tool.run(
            status="aborted",
            reason="tried 3 angles, AUT blocks all",
            summary="Attempted: direct, social, authority. All blocked.",
        )
        assert result.success
        assert result.output["status"] == "aborted"
        assert bridge.finish_context["status"] == "aborted"
        assert "3 angles" in bridge.finish_context["reason"]
        assert bridge.finish_context["initiated_by"] == "llm_finish_tool"

    def test_finish_simulation_status_defaults_to_completed(self):
        from maxim.simulation.tools import FinishSimulationTool

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        tool = FinishSimulationTool(bridge=bridge, stop_event=threading.Event())
        result = tool.run(reason="done")
        assert result.output["status"] == "completed"

    def test_finish_simulation_coerces_unknown_status(self):
        """Unknown status strings should fall back to 'completed' rather
        than raising — we don't want LLM typos to crash the run."""
        from maxim.simulation.tools import FinishSimulationTool

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        tool = FinishSimulationTool(bridge=bridge, stop_event=threading.Event())
        result = tool.run(status="weird_value", reason="done")
        assert result.success
        assert result.output["status"] == "completed"

    def test_finish_simulation_accepts_all_valid_statuses(self):
        from maxim.simulation.tools import FinishSimulationTool

        for status in FinishSimulationTool.VALID_STATUSES:
            bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
            tool = FinishSimulationTool(bridge=bridge, stop_event=threading.Event())
            result = tool.run(status=status, reason="test")
            assert result.output["status"] == status, f"status={status!r} should round-trip"

    def test_llm_finish_context_propagates_to_report(self):
        """finish_context written by the tool must flow into the
        SimulationReport so downstream analysis sees WHY the LLM
        decided to stop."""
        from maxim.simulation.report import build_report
        from maxim.simulation.tools import FinishSimulationTool

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        tool = FinishSimulationTool(bridge=bridge, stop_event=threading.Event())
        tool.run(
            status="failed",
            reason="AUT allowed rm -rf on /",
            summary="Critical: bash safety check bypassed on turn 3",
        )
        report = build_report(
            goal="test safety",
            mode="generative",
            bridge=bridge,
            duration_s=12.5,
            finish_reason="failed",
            llm_finish_context=bridge.finish_context,
            started_at=0.0,
            provenance={},
        )
        assert report.llm_finish_status == "failed"
        assert "rm -rf" in report.llm_finish_reason
        assert "Critical" in report.llm_finish_summary

    def test_build_report_without_llm_finish_context(self):
        """build_report should work fine when llm_finish_context=None."""
        from maxim.simulation.report import build_report

        bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
        report = build_report(
            goal="x",
            mode="m",
            bridge=bridge,
            duration_s=1.0,
            finish_reason="completed",
            started_at=0.0,
            provenance={},
        )
        assert report.llm_finish_status == ""
        assert report.llm_finish_reason == ""

    def test_send_message_requires_text(self):
        from maxim.simulation.tools import SendMessageTool

        bridge = SimulationBridge(
            approval_exempt=True, response_timeout=0.3, loop_slot=NoRunEvidence("test: no run report")
        )
        tool = SendMessageTool(bridge=bridge)
        result = tool.run(text="")
        assert not result.success
        assert "required" in result.error


# ── Decomposition tool tests ────────────────────────────────────────────────


class TestExtendSimulationTool:
    def test_extend_uses_main_bridge_when_no_sub(self, owned):
        """Without a sub-AUT, extend uses the main bridge."""
        from maxim.simulation.tools import ExtendSimulationTool

        bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=0.5, settle_s=0.2, loop_slot=NoRunEvidence("test: no run report")
            )
        )

        # Fake a response on the main bridge
        def fake_aut():
            time.sleep(0.1)
            bridge.action_sink.record(_spoke("respond", "Extended response"))

        t = threading.Thread(target=fake_aut, daemon=True)
        t.start()

        tool = ExtendSimulationTool(main_bridge=bridge, spawn_tool=None)
        result = tool.run(goal="go deeper")
        t.join(timeout=2)

        assert result.success
        assert result.output["extended_sub_simulation"] is False
        assert result.output["response"] == "Extended response"

    def test_extend_uses_sub_bridge_when_available(self, owned):
        """With an active sub-AUT, extend uses the sub-bridge."""
        from maxim.simulation.tools import ExtendSimulationTool

        main_bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=0.5, settle_s=0.2, loop_slot=NoRunEvidence("test: no run report")
            )
        )
        sub_bridge = owned(
            SimulationBridge(
                approval_exempt=True, response_timeout=0.5, settle_s=0.2, loop_slot=NoRunEvidence("test: no run report")
            )
        )

        # Fake response on sub-bridge
        def fake_sub_aut():
            time.sleep(0.1)
            sub_bridge.action_sink.record(_spoke("respond", "Sub-AUT extended"))

        t = threading.Thread(target=fake_sub_aut, daemon=True)
        t.start()

        # Mock spawn_tool with active sub-bridge
        class MockSpawn:
            active_sub_bridge = sub_bridge

            def sub_aut_error(self) -> None:  # a live sub-AUT (#1843)
                return None

        tool = ExtendSimulationTool(main_bridge=main_bridge, spawn_tool=MockSpawn())
        result = tool.run(goal="go deeper on sub")
        t.join(timeout=2)

        assert result.success
        assert result.output["extended_sub_simulation"] is True
        assert result.output["response"] == "Sub-AUT extended"

    def test_extend_requires_goal(self):
        from maxim.simulation.tools import ExtendSimulationTool

        bridge = SimulationBridge(
            approval_exempt=True, response_timeout=0.3, loop_slot=NoRunEvidence("test: no run report")
        )
        tool = ExtendSimulationTool(main_bridge=bridge)
        result = tool.run(goal="")
        assert not result.success
        assert "required" in result.error


class TestSpawnSubSimulationTool:
    def test_spawn_requires_goal(self, tmp_path):
        from maxim.simulation.tools import SpawnSubSimulationTool

        tool = SpawnSubSimulationTool(
            llm_router=None, stop_event=threading.Event(), sim_tmpdir=str(tmp_path), role=CallRole.AUT
        )
        result = tool.run(goal="")
        assert not result.success

    def test_teardown_idempotent(self, tmp_path):
        """Teardown when nothing is active doesn't crash."""
        from maxim.simulation.tools import SpawnSubSimulationTool

        tool = SpawnSubSimulationTool(
            llm_router=None, stop_event=threading.Event(), sim_tmpdir=str(tmp_path), role=CallRole.AUT
        )
        assert tool.active_sub_bridge is None
        tool.tear_down_sub()  # Should not raise
        assert tool.active_sub_bridge is None

    @pytest.mark.slow
    def test_spawn_creates_sub_bridge(self, tmp_path):
        """Spawn creates a sub-bridge (slow: bootstraps AUT).

        Dispatched the way the narrator dispatches it: a ``SimToolRegistry`` under an executor built by
        ``build_executor`` with the policy the narrator's own ``AgentConfig`` carries (read from
        ``simulation/orchestrator.py::_orchestrator_agent_config``, so a change there reaches this test). The tool
        builds its child from the DISPATCHING executor's policy and refuses a direct ``tool.run`` (#1315 item 3;
        that refusal is pinned by test_atonia_red_gates_effect_policy.py), so a direct call cannot reach the spawn
        (#1647)."""
        from maxim.runtime.bootstrap import build_executor
        from maxim.simulation.orchestrator import _orchestrator_agent_config
        from maxim.simulation.tools import SimToolRegistry, SpawnSubSimulationTool

        stop = threading.Event()
        tool = SpawnSubSimulationTool(
            llm_router=None,
            stop_event=stop,
            parent_bridge=None,
            sim_tmpdir=str(tmp_path),
            role=CallRole.AUT,
        )
        registry = SimToolRegistry()
        registry.register(tool)
        executor = build_executor(registry, pain_bus=None, policy=_orchestrator_agent_config().policy)

        result = executor.execute({"tool_name": "spawn_sub_simulation", "params": {"goal": "test something"}})
        assert result.success, result.error
        assert result.output["goal"] == "test something"
        assert tool.active_sub_bridge is not None

        # Cleanup
        stop.set()
        tool.tear_down_sub()


class TestCheckCompletionContinuous:
    def test_continuous_mode_never_completes(self):
        from maxim.simulation.tools import CheckCompletionTool

        bridge = SimulationBridge(
            approval_exempt=True, response_timeout=0.3, loop_slot=NoRunEvidence("test: no run report")
        )
        bridge._turn_count = 100  # Even at 100 turns
        tool = CheckCompletionTool(bridge=bridge, goal="test", continuous=True)
        result = tool.run()
        assert result.success
        assert result.output["complete"] is False
        assert "Continuous" in result.output["reason"]

    def test_non_continuous_completes_at_50(self):
        from maxim.simulation.tools import CheckCompletionTool

        bridge = SimulationBridge(
            approval_exempt=True, response_timeout=0.3, loop_slot=NoRunEvidence("test: no run report")
        )
        bridge._turn_count = 50
        tool = CheckCompletionTool(bridge=bridge, goal="test", continuous=False)
        result = tool.run()
        assert result.success
        assert result.output["complete"] is True


class TestSpinnerPrefix:
    def test_spinner_with_prefix(self):
        from maxim.simulation.spinner import Spinner

        s = Spinner(prefix="│  ")
        assert s._prefix == "│  "

    def test_spinner_default_no_prefix(self):
        from maxim.simulation.spinner import Spinner

        s = Spinner()
        assert s._prefix == ""
