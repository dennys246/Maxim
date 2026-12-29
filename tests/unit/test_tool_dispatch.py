"""Tests for runtime/tool_dispatch.py — extracted from agent_loop.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from maxim.decisions.causal_link import Valence
from maxim.runtime.loop_state import safe_agent_name
from maxim.runtime.tool_dispatch import record_outcome


class TestSafeAgentName:
    """Test safe_agent_name extraction and sanitization."""

    def test_uses_state_name(self):
        agent = MagicMock()
        agent.state_name = "my_agent"
        assert safe_agent_name(agent) == "my_agent"

    def test_uses_agent_name_fallback(self):
        agent = MagicMock(spec=[])
        agent.agent_name = "bot-1"
        assert safe_agent_name(agent) == "bot-1"

    def test_uses_name_fallback(self):
        agent = MagicMock(spec=[])
        agent.name = "helper"
        assert safe_agent_name(agent) == "helper"

    def test_uses_class_name_if_no_attrs(self):
        class CustomAgent:
            pass

        agent = CustomAgent()
        assert safe_agent_name(agent) == "CustomAgent"

    def test_sanitizes_special_characters(self):
        agent = MagicMock()
        agent.state_name = "my agent (v2) [test]"
        result = safe_agent_name(agent)
        assert "agent" in result
        # Special chars replaced with underscore(s)
        assert "(" not in result and "[" not in result

    def test_strips_leading_trailing_separators(self):
        agent = MagicMock()
        agent.state_name = "..._agent_..."
        assert safe_agent_name(agent) == "agent"

    def test_empty_name_returns_agent(self):
        agent = MagicMock()
        agent.state_name = ""
        agent.agent_name = ""
        agent.name = ""
        result = safe_agent_name(agent)
        # Falls through to type(agent).__name__ which is MagicMock
        assert result  # Not empty

    def test_a_name_attribute_that_raises_falls_back_to_the_class_name(self):
        """A ``TypeError`` from reading a name attribute (``getattr``'s default only covers ``AttributeError``) is
        reported and swallowed: the name falls back to the agent's class name (characterization before the move to a
        bio-free leaf, B2 prerequisite 1)."""

        class Broken:
            @property
            def state_name(self):
                raise TypeError("unreadable name")

        with patch("maxim.runtime.loop_state.log_swallowed_exception") as report:
            assert safe_agent_name(Broken()) == "Broken"
        [call] = report.call_args_list  # the swallow is reported, once, under its operation name
        assert isinstance(call.args[0], TypeError) and call.kwargs == {"operation": "get_agent_name"}

    def test_none_attrs_uses_class(self):
        agent = MagicMock()
        agent.state_name = None
        agent.agent_name = None
        agent.name = None
        result = safe_agent_name(agent)
        assert result  # Not empty


class TestRecordOutcome:
    """Test record_outcome dispatches to all sinks correctly."""

    def _make_context_pool(self):
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        return pool

    def test_appends_to_recent_outcomes(self):
        outcomes: list = []
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="look",
            success=True,
            result_summary="saw a cup",
            error=None,
            reasoning="exploring",
            recent_outcomes=outcomes,
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
        )
        assert len(outcomes) == 1
        assert outcomes[0]["tool"] == "look"
        assert outcomes[0]["success"] is True

    def test_caps_recent_outcomes(self):
        outcomes: list = [{"tool": f"t{i}"} for i in range(5)]
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="new_tool",
            success=True,
            result_summary=None,
            error=None,
            reasoning="",
            recent_outcomes=outcomes,
            max_recent=5,
            llm_worker=None,
            context_pool=pool,
        )
        assert len(outcomes) == 5
        assert outcomes[-1]["tool"] == "new_tool"

    def test_records_to_llm_worker(self):
        worker = MagicMock()
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="say",
            success=True,
            result_summary="hello",
            error=None,
            reasoning="greeting",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=worker,
            context_pool=pool,
        )
        worker.record_outcome.assert_called_once()
        call_kwargs = worker.record_outcome.call_args[1]
        assert call_kwargs["tool_name"] == "say"
        assert call_kwargs["success"] is True

    def test_records_to_context_pool(self):
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="examine",
            success=False,
            result_summary=None,
            error="not found",
            reasoning="looking",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
        )
        pool.add_outcome.assert_called_once_with(
            tool_name="examine",
            success=False,
            result_summary=None,
            error="not found",
            untrusted_output=False,
        )

    def test_nac_observation_on_success(self):
        nac = MagicMock()
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="move",
            success=True,
            result_summary="moved forward",
            error=None,
            reasoning="navigate",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            elapsed_s=0.5,
        )
        # Should call nac.observe at least once (tool result)
        assert nac.observe.called

    def test_nac_energy_observation_for_slow_tools(self):
        nac = MagicMock()
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="heavy_compute",
            success=True,
            result_summary="done",
            error=None,
            reasoning="computing",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            elapsed_s=5.0,  # >2s = expensive
        )
        # Should call nac.observe twice: tool result + energy cost
        assert nac.observe.call_count >= 2

    def test_nac_none_skips_observation(self):
        pool = self._make_context_pool()
        # Should not raise even with nac=None
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="look",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=None,
        )

    def test_nac_exception_does_not_propagate(self):
        nac = MagicMock()
        nac.observe.side_effect = RuntimeError("NAc broken")
        pool = self._make_context_pool()
        # Should not raise — NAc errors are logged, not propagated
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="test",
            tool_name="look",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="test",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
        )


class TestClusterRewardMotorCredit:
    """GAP 1c: record_outcome prefers side_effects drive_potential_diff as the
    cluster-reward magnitude over the ±1 tool-success signal.

    This is the consumer half of the orient motor-credit: the state-conditioned
    relief signal (turn toward the sound -> +, away -> -) must reach
    NAc.update_cluster_reward instead of the direction-blind ±1.
    """

    def _cluster_reward(self, **overrides):
        """Run record_outcome with a mock NAc + cluster_id; return the reward
        passed to update_cluster_reward (or None if it wasn't called)."""
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        nac = MagicMock()
        kwargs = dict(
            agent_id="a",
            tool_name="turn_left",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            cluster_id="cluster-xyz",
        )
        kwargs.update(overrides)
        record_outcome(bridge_booked=None, refused=None, untrusted_output=False, **kwargs)
        if not nac.update_cluster_reward.called:
            return None
        return nac.update_cluster_reward.call_args.kwargs["reward"]

    def test_positive_progress_books_plus_one(self):
        # Progress toward comfort -> +1 (SIGN, not magnitude): a small +0.09 would
        # otherwise lose the argmax to the flat +1 non-drive actions get (#405 floor).
        assert self._cluster_reward(drive_potential_diff=0.09) == 1.0
        assert self._cluster_reward(drive_potential_diff=0.3) == 1.0

    def test_negative_progress_books_minus_one(self):
        # Moved away from comfort -> -1, even though the tool "succeeded".
        assert self._cluster_reward(success=True, drive_potential_diff=-0.09) == -1.0

    def test_absent_falls_back_to_success_plus_one(self):
        assert self._cluster_reward(drive_potential_diff=None) == 1.0

    def test_absent_failure_falls_back_to_minus_one(self):
        assert self._cluster_reward(success=False, drive_potential_diff=None) == -1.0

    def test_zero_progress_books_nothing(self):
        # INVERTED 2026-08-31 (D53). This test previously pinned the
        # opposite: exactly-0 net progress fell through to the tool-success
        # floor and booked +1. A drive spec that RAN and measured no change
        # is information, and it is precisely neutral — minting +1 for it is
        # the direction-blind floor the #405 signing rule exists to avoid.
        #
        # Two things in-tree already contradicted the old behaviour: the
        # MEASURED path in tool_bridge sets drive_credit_withheld for this
        # same event ("an honest 'no change'"), and cradle_mother's
        # reactive_mother_tick — which Exp 52's satiated control arm depends
        # on — mints nothing when abs(relief) <= 1e-9. The modeled path was
        # the odd one out.
        assert self._cluster_reward(drive_potential_diff=0.0) is None
        # A mechanical FAILURE still books -1: the drive said nothing, but
        # the tool itself failed, and that is a real negative outcome.
        assert self._cluster_reward(success=False, drive_potential_diff=0.0) == -1.0

    def test_float_residue_progress_books_nothing_not_mis_credited(self):
        # drive_comfort_progress is a difference of floats: a genuine
        # zero-progress move (e.g. a mirror move across a nonzero set_point)
        # can leave a ~1e-17 residue. The epsilon guard must treat that as
        # no-progress, NOT as a spurious +1. Post-D53 "no progress" means no
        # cluster write at all rather than the tool-success floor — the
        # epsilon guard itself is unchanged and still load-bearing.
        assert self._cluster_reward(drive_potential_diff=1.4e-17) is None
        assert self._cluster_reward(success=False, drive_potential_diff=-1.4e-17) == -1.0

    # ── Phase 1 (substrate_learns_from_experience.md): drive_relief_only guardrail ──
    def test_drive_relief_only_suppresses_tool_success_floor(self):
        # llm-primary: a driveless always-succeed action (no drive_potential_diff)
        # must NOT book cluster reward — else the LLM's broad say/sense/examine
        # stream floods the interoception cluster with "this tool ran".
        assert self._cluster_reward(drive_relief_only=True, success=True, drive_potential_diff=None) is None
        assert self._cluster_reward(drive_relief_only=True, success=False, drive_potential_diff=None) is None

    def test_drive_relief_only_still_credits_real_drive_signal(self):
        # The body's real drive relief/pain STILL reinforces — only the tool-success
        # floor is suppressed. This is the whole point: learn from the body, not the tool.
        assert self._cluster_reward(drive_relief_only=True, drive_potential_diff=0.3) == 1.0
        assert self._cluster_reward(drive_relief_only=True, success=True, drive_potential_diff=-0.3) == -1.0

    def test_default_keeps_tool_success_floor(self):
        # substrate-primary (drive_relief_only defaults False) keeps the floor —
        # contained there by the action whitelist. Guardrail is opt-in per caller.
        assert self._cluster_reward(success=True, drive_potential_diff=None) == 1.0
        assert self._cluster_reward(drive_potential_diff=1e-6) == 1.0  # real progress -> +1
        assert self._cluster_reward(drive_potential_diff=-1e-6) == -1.0

    def test_harm_gate_lives_in_the_producer_not_here(self):
        # The harm-dominates decision is made in tool_bridge (which sees the
        # failure sensors), NOT here: on COLLATERAL harm the producer emits None,
        # so the consumer sees None + embodiment_failed and books -1. A gate here
        # (`not embodiment_failed`) would be WRONG — it would also discard the
        # positive progress of a correct orient turn, which trips embodiment_failed
        # via same-sensor azimuth discomfort. So a PRESENT positive progress is
        # honored (+1) even under embodiment_failed.
        assert self._cluster_reward(success=True, embodiment_failed=True, drive_potential_diff=0.09) == 1.0
        # producer already nulled it (collateral harm) -> fallback -> -1
        assert self._cluster_reward(success=True, embodiment_failed=True, drive_potential_diff=None) == -1.0

    def test_no_cluster_id_no_cluster_reward(self):
        assert self._cluster_reward(cluster_id=None, drive_potential_diff=0.09) is None


class TestOperantOnlyCreditMode:
    """cradle_mother: with MAXIM_OPERANT_ONLY_CREDIT set, a driveless action gets
    NO tool-success cluster reward (the floor drowns the caregiver's operant
    signal — probe 3 tool_floor arm) but IS remembered for the mother's later
    ``credit_operant_reward``. A real drive signal still books its sign."""

    def _run(self, monkeypatch, **overrides):
        monkeypatch.setenv("MAXIM_OPERANT_ONLY_CREDIT", "1")
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        nac = MagicMock()
        kwargs = dict(
            agent_id="infant",
            tool_name="turn_left",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            cluster_id="cluster-xyz",
        )
        kwargs.update(overrides)
        record_outcome(bridge_booked=None, refused=None, untrusted_output=False, **kwargs)
        return nac

    def test_driveless_action_books_no_tool_success_floor(self, monkeypatch):
        nac = self._run(monkeypatch, drive_potential_diff=None)
        assert not nac.update_cluster_reward.called  # no floor
        # ... but the action is remembered for the mother's operant credit
        assert nac.set_pending_operant_action.called
        assert nac.set_pending_operant_action.call_args.kwargs["tool_signature"] == "tool:turn_left"

    def test_zero_progress_also_books_no_floor(self, monkeypatch):
        nac = self._run(monkeypatch, drive_potential_diff=0.0)
        assert not nac.update_cluster_reward.called
        assert nac.set_pending_operant_action.called

    def test_real_drive_signal_still_books_its_sign(self, monkeypatch):
        nac = self._run(monkeypatch, drive_potential_diff=0.3)
        assert nac.update_cluster_reward.called
        assert nac.update_cluster_reward.call_args.kwargs["reward"] == 1.0
        nac2 = self._run(monkeypatch, drive_potential_diff=-0.3)
        assert nac2.update_cluster_reward.call_args.kwargs["reward"] == -1.0

    def test_off_by_default_keeps_the_floor(self, monkeypatch):
        # Without the env var, a driveless action still books the tool-success +1.
        monkeypatch.delenv("MAXIM_OPERANT_ONLY_CREDIT", raising=False)
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        nac = MagicMock()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="a",
            tool_name="turn_left",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            cluster_id="cluster-xyz",
            drive_potential_diff=None,
        )
        assert nac.update_cluster_reward.call_args.kwargs["reward"] == 1.0
        assert not nac.set_pending_operant_action.called


class TestExecuteParallelActions:
    """Test parallel action batch execution."""

    def _make_context_pool(self):
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        return pool

    def _make_autonomy(self, allow=True):
        # The batch asks the typed check (``action_verdict``, #1185/#1729), so the mock answers it with a real verdict:
        # a bare MagicMock verdict is truthy and would run a rejected action.
        from maxim.agents.autonomy import VERDICT_ALLOW, VERDICT_REFUSE, ActionVerdict

        ac = MagicMock()
        ac.can_execute_action.return_value = (allow, "" if allow else "rejected")
        ac.action_verdict.return_value = (
            ActionVerdict(VERDICT_ALLOW) if allow else ActionVerdict(VERDICT_REFUSE, "rejected")
        )
        return ac

    def _make_executor(self, success=True):
        ex = MagicMock()
        result = MagicMock()
        result.success = success
        result.output = "ok" if success else None
        result.error = None if success else "failed"
        ex.execute.return_value = result
        return ex

    def test_executes_all_actions(self):
        from maxim.runtime.tool_dispatch import execute_parallel_actions

        actions = [
            {"tool_name": "look", "params": {"target": "room"}},
            {"tool_name": "examine", "params": {"target": "door"}},
        ]
        results, combined = execute_parallel_actions(
            agent_id="test",
            actions=actions,
            executor=self._make_executor(),
            autonomy_controller=self._make_autonomy(),
            confidence=0.9,
            reasoning="exploring",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=self._make_context_pool(),
        )
        assert len(results) == 2
        assert all(r["success"] for r in results)
        assert "BATCHED EXPLORATION RESULTS" in combined

    def test_rejected_action_recorded(self):
        from maxim.runtime.tool_dispatch import execute_parallel_actions

        actions = [{"tool_name": "delete", "params": {}}]
        results, _ = execute_parallel_actions(
            agent_id="test",
            actions=actions,
            executor=self._make_executor(),
            autonomy_controller=self._make_autonomy(allow=False),
            confidence=0.5,
            reasoning="cleanup",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=self._make_context_pool(),
        )
        assert len(results) == 1
        assert results[0]["success"] is False
        assert "Rejected" in results[0]["error"]

    def test_execution_failure_captured(self):
        from maxim.runtime.tool_dispatch import execute_parallel_actions

        ex = MagicMock()
        ex.execute.side_effect = RuntimeError("crash")
        actions = [{"tool_name": "boom", "params": {}}]
        results, combined = execute_parallel_actions(
            agent_id="test",
            actions=actions,
            executor=ex,
            autonomy_controller=self._make_autonomy(),
            confidence=0.9,
            reasoning="test",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=self._make_context_pool(),
        )
        assert len(results) == 1
        assert results[0]["success"] is False
        assert "FAILED" in combined

    def test_records_outcomes_for_each_action(self):
        from maxim.runtime.tool_dispatch import execute_parallel_actions

        outcomes: list = []
        actions = [
            {"tool_name": "a", "params": {}},
            {"tool_name": "b", "params": {}},
        ]
        execute_parallel_actions(
            agent_id="test",
            actions=actions,
            executor=self._make_executor(),
            autonomy_controller=self._make_autonomy(),
            confidence=0.9,
            reasoning="test",
            recent_outcomes=outcomes,
            max_recent=10,
            llm_worker=None,
            context_pool=self._make_context_pool(),
        )
        assert len(outcomes) == 2

    def test_a_batched_action_credits_its_drive_side_effects(self, monkeypatch):
        """#1133 (D6): the batch reads the three drive fields the single-action path always read, through
        the same parser, and the returned dicts keep their documented shape."""
        from maxim.runtime import tool_dispatch
        from maxim.tools.base import ToolOutput

        seen: list[dict] = []
        monkeypatch.setattr(tool_dispatch, "record_outcome", lambda **kw: seen.append(kw))
        ex = MagicMock()
        ex.execute.return_value = ToolOutput(
            success=True,
            output="ok",
            side_effects={"drive_potential_diff": 0.3, "drive_credit_withheld": True, "drive_relief_channel": "audio"},
        )
        results, _ = tool_dispatch.execute_parallel_actions(
            agent_id="test",
            actions=[{"tool_name": "turn_left", "params": {}}],
            executor=ex,
            autonomy_controller=self._make_autonomy(),
            confidence=0.9,
            reasoning="orient",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=self._make_context_pool(),
        )
        assert [
            (kw["drive_potential_diff"], kw["drive_credit_withheld"], kw["drive_relief_channel"]) for kw in seen
        ] == [(0.3, True, "audio")]
        documented = {"tool", "params", "success", "result", "error", "refused", "ran", "quoted"}  # #1549, #2057
        assert set(results[0]) == documented


class TestAgentIdAttribution:
    """P4: agent_id is required + tagged on every NAc observation."""

    def _make_context_pool(self):
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        return pool

    def test_record_outcome_requires_agent_id(self):
        pool = self._make_context_pool()
        import pytest

        with pytest.raises(TypeError, match="agent_id"):
            record_outcome(  # type: ignore[call-arg]
                bridge_booked=None,
                untrusted_output=False,
                refused=None,
                tool_name="look",
                success=True,
                result_summary="ok",
                error=None,
                reasoning="",
                recent_outcomes=[],
                max_recent=10,
                llm_worker=None,
                context_pool=pool,
            )

    def test_nac_observation_tagged_with_agent_id(self):
        nac = MagicMock()
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="alpha",
            tool_name="move",
            success=True,
            result_summary="moved",
            error=None,
            reasoning="navigate",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            elapsed_s=0.5,
        )
        # First call is the tool result NAc.observe
        first_kwargs = nac.observe.call_args_list[0].kwargs
        assert first_kwargs["context"]["agent_id"] == "alpha"

    def test_two_agents_isolated_in_nac_context(self):
        nac = MagicMock()
        pool = self._make_context_pool()
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="alpha",
            tool_name="t",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
        )
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            agent_id="bravo",
            tool_name="t",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
        )
        agent_ids = [c.kwargs["context"]["agent_id"] for c in nac.observe.call_args_list]
        assert "alpha" in agent_ids
        assert "bravo" in agent_ids


class TestExecuteParallelActiveGoal:
    """Pre-existing-bug regression: active_goal must reach record_outcome."""

    def _make_context_pool(self):
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        return pool

    def _make_autonomy(self, allow=True):
        # The batch asks the typed check (``action_verdict``, #1185/#1729), so the mock answers it with a real verdict:
        # a bare MagicMock verdict is truthy and would run a rejected action.
        from maxim.agents.autonomy import VERDICT_ALLOW, VERDICT_REFUSE, ActionVerdict

        ac = MagicMock()
        ac.can_execute_action.return_value = (allow, "" if allow else "rejected")
        ac.action_verdict.return_value = (
            ActionVerdict(VERDICT_ALLOW) if allow else ActionVerdict(VERDICT_REFUSE, "rejected")
        )
        return ac

    def _make_executor(self, success=True):
        ex = MagicMock()
        result = MagicMock()
        result.success = success
        result.output = "ok"
        result.error = None
        ex.execute.return_value = result
        return ex

    def test_active_goal_propagates_to_per_action_credit(self):
        # Pre-fix: passing active_goal= to execute_parallel_actions raised
        # TypeError because the parameter was missing from the signature.
        from maxim.runtime.tool_dispatch import execute_parallel_actions

        nac = MagicMock()
        execute_parallel_actions(
            agent_id="test",
            actions=[{"tool_name": "look", "params": {}}],
            executor=self._make_executor(success=True),
            autonomy_controller=self._make_autonomy(),
            confidence=0.9,
            reasoning="r",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=self._make_context_pool(),
            nac=nac,
            active_goal="explore_room",
        )
        # credit_goal is what active_goal triggers inside record_outcome.
        nac.credit_goal.assert_called_with("explore_room", 1.0)

    def test_drive_relief_only_reaches_the_batch_path(self):
        # Phase 1 two-lens-review finding: the hook populates proposal.clusters,
        # so the parallel path now carries a cluster. Without threading
        # drive_relief_only, an always-succeed batched action (no
        # drive_potential_diff) falls to the tool-success floor and floods the
        # interoception cluster. With it, the floor is suppressed → no write.
        from maxim.runtime.tool_dispatch import execute_parallel_actions

        def _run(drive_relief_only):
            nac = MagicMock()
            execute_parallel_actions(
                agent_id="test",
                actions=[{"tool_name": "look", "params": {}}],
                executor=self._make_executor(success=True),
                autonomy_controller=self._make_autonomy(),
                confidence=0.9,
                reasoning="r",
                recent_outcomes=[],
                max_recent=10,
                llm_worker=None,
                context_pool=self._make_context_pool(),
                nac=nac,
                cluster_id="cluster-xyz",  # hook-populated in llm-primary
                clusters={"interoception": "cluster-xyz"},
                drive_relief_only=drive_relief_only,
            )
            return nac.update_cluster_reward.called

        assert _run(drive_relief_only=True) is False  # floor suppressed on the batch path
        assert _run(drive_relief_only=False) is True  # default keeps the floor (baseline)


class TestImportPaths:
    """Verify internal import paths work."""

    def test_import_safe_agent_name_from_agent_loop(self):
        from maxim.runtime.agent_loop import _safe_agent_name

        assert callable(_safe_agent_name)

    def test_loop_controller_import_still_works(self):
        from maxim.runtime.loop_controller import LoopController

        assert LoopController is not None


class TestNeutralOutcomeTier:
    """D53: ``record_outcome`` must express the THIRD tier, not a boolean.

    ``Valence`` is a live ternary and ``_VALENCE_TO_REWARD`` maps it
    canonically (POSITIVE 1.0 / NEGATIVE 0.0 / NEUTRAL 0.5, the neutral
    value being the Rescorla-Wagner prior midpoint). An action that RAN
    but accomplished nothing attributable — a motion clamped at a joint
    limit, a turn whose readback cannot confirm it reached its target —
    is neither a success nor a harm.

    Until 2026-08-31 ``record_outcome`` collapsed the ternary into a
    boolean in three places, so a refused motion booked a full POSITIVE
    causal link plus +1.0 goal credit and +1.0 cluster credit. The
    causal one is the load-bearing collapse: ``get_positive_outcomes``
    and ``get_negative_outcomes`` both filter on EXACT valence, so a
    POSITIVE link contributes its confidence — 0.50 on creation, 0.64+
    once re-observed — to ``recommend_action``'s causal component, above
    the 0.3 ``min_confidence`` gate from the very first observation. NO
    credit-withholding flag suppresses it, because they all gate the
    cluster term only.

    Every test here fails against the pre-fix collapse.
    """

    def _run(self, **overrides):
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        nac = MagicMock()
        kwargs = dict(
            agent_id="a",
            tool_name="focus_on_sound",
            success=True,
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            cluster_id="cluster-xyz",
            active_goal="find_the_sound",
        )
        kwargs.update(overrides)
        record_outcome(bridge_booked=None, refused=None, untrusted_output=False, **kwargs)
        return nac

    # ── the causal surface: the collapse no flag could suppress ──

    def test_ineffective_books_neutral_valence(self):
        nac = self._run(outcome_valence=Valence.NEUTRAL)
        assert nac.observe.call_args.kwargs["outcome_valence"] is Valence.NEUTRAL

    def test_effective_still_books_positive(self):
        nac = self._run(outcome_valence=None)
        assert nac.observe.call_args.kwargs["outcome_valence"] is Valence.POSITIVE

    def test_harm_still_books_negative_even_when_ineffective(self):
        """embodiment_failed dominates: harm is not neutralised by ineffectiveness."""
        nac = self._run(outcome_valence=Valence.NEUTRAL, embodiment_failed=True)
        assert nac.observe.call_args.kwargs["outcome_valence"] is Valence.NEGATIVE

    def test_mechanical_failure_still_books_negative(self):
        nac = self._run(outcome_valence=Valence.NEUTRAL, success=False)
        assert nac.observe.call_args.kwargs["outcome_valence"] is Valence.NEGATIVE

    def test_neutral_link_identity_differs_from_success(self):
        """Link ids hash outcome_signature — a neutral outcome must not merge
        into the successful link and re-book the positive this fix removes."""
        sig_pos = self._run(outcome_valence=None).observe.call_args.kwargs["outcome_signature"]
        sig_neu = self._run(outcome_valence=Valence.NEUTRAL).observe.call_args.kwargs["outcome_signature"]
        sig_neg = self._run(success=False).observe.call_args.kwargs["outcome_signature"]
        assert sig_pos.startswith("success:")
        assert sig_neu.startswith("ineffective:")
        assert sig_neg.startswith("failure:")
        assert len({sig_pos, sig_neu, sig_neg}) == 3

    # ── the two float sinks ──

    def test_ineffective_mints_no_goal_credit(self):
        assert self._run(outcome_valence=Valence.NEUTRAL).credit_goal.called is False
        assert self._run(outcome_valence=None).credit_goal.called is True

    def test_ineffective_mints_no_cluster_credit(self):
        assert self._run(outcome_valence=Valence.NEUTRAL).update_cluster_reward.called is False
        assert self._run(outcome_valence=None).update_cluster_reward.called is True

    # ── the tier reaches action selection, which is the point ──

    def test_neutral_link_is_invisible_to_recommend_action(self):
        """End-to-end against a REAL NAc: an ineffective tool must contribute
        nothing to the causal component, while an effective one contributes
        its confidence. This is the behaviour the collapse defeated."""
        from maxim.decisions.nac import NAc, NACConfig
        from maxim.runtime.tool_dispatch import build_tool_signature

        pool = MagicMock()
        pool.add_outcome = MagicMock()
        common = dict(
            agent_id="a",
            result_summary="ok",
            error=None,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
        )

        nac = NAc(NACConfig())
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            nac=nac,
            tool_name="clamped_turn",
            success=True,
            outcome_valence=Valence.NEUTRAL,
            **common,
        )
        record_outcome(
            bridge_booked=None,
            untrusted_output=False,
            refused=None,
            nac=nac,
            tool_name="real_turn",
            success=True,
            outcome_valence=None,
            **common,
        )

        clamped_sig = build_tool_signature("clamped_turn", None)
        real_sig = build_tool_signature("real_turn", None)

        # The ineffective tool is in NEITHER bucket — it asserts nothing.
        assert nac.get_positive_outcomes(clamped_sig) == []
        assert nac.get_negative_outcomes(clamped_sig) == []
        # The effective one still earns its positive link.
        assert len(nac.get_positive_outcomes(real_sig)) == 1


class TestReadLearningSideEffects:
    """The shared registry parser for ``ToolOutput.side_effects``.

    Homed in ``tool_dispatch`` (not ``agent_loop``, which imports FROM it)
    so all three dispatch paths — the serial loop, ``execute_parallel_actions``
    and ``runtime/executor.py`` — read the registry through ONE parser. The
    pre-merge round found the earlier placement forced two of those three to
    hand-roll their own read, and the parallel path had simply been missed.

    The important property is the DEFAULT: a tool that reports nothing must
    yield "mechanical success means POSITIVE", because that is what every
    existing tool relies on — D53 narrows the positive, it does not withdraw
    it.
    """

    def _out(self, side_effects):
        from maxim.tools.base import ToolOutput

        return ToolOutput(success=True, output={}, side_effects=side_effects)

    def test_absent_side_effects_are_all_default(self):
        from maxim.runtime.tool_dispatch import LearningSideEffects, read_learning_side_effects

        assert read_learning_side_effects(self._out(None)) == LearningSideEffects()
        assert read_learning_side_effects(self._out({})) == LearningSideEffects()
        assert read_learning_side_effects(object()) == LearningSideEffects()
        assert LearningSideEffects().outcome_valence is None

    def test_reads_every_documented_key(self):
        from maxim.runtime.tool_dispatch import read_learning_side_effects

        got = read_learning_side_effects(
            self._out(
                {
                    "embodiment_failures": [{"name": "shatter"}],
                    "drive_potential_diff": -0.3,
                    "drive_credit_withheld": True,
                    "drive_relief_channel": "exteroceptive",
                    "outcome_valence": "neutral",
                }
            )
        )
        assert got.embodiment_failed is True
        assert got.drive_potential_diff == -0.3
        assert got.drive_credit_withheld is True
        assert got.drive_relief_channel == "exteroceptive"
        assert got.outcome_valence is Valence.NEUTRAL

    def test_all_three_tiers_round_trip(self):
        """The key is THREE-valued. A boolean could not express a confirmed
        shortfall — negative but not harm — which is why the pre-merge round
        found D53's headline case still live under the first shape."""
        from maxim.runtime.tool_dispatch import read_learning_side_effects

        for name, tier in (
            ("positive", Valence.POSITIVE),
            ("neutral", Valence.NEUTRAL),
            ("negative", Valence.NEGATIVE),
        ):
            assert read_learning_side_effects(self._out({"outcome_valence": name})).outcome_valence is tier

    def test_unrecognised_value_is_ignored_not_guessed(self):
        from maxim.runtime.tool_dispatch import read_learning_side_effects

        for bad in ("bogus", "", True, 1, None):
            assert read_learning_side_effects(self._out({"outcome_valence": bad})).outcome_valence is None

    def test_empty_failure_list_is_not_a_failure(self):
        """`bool([])` is False — an empty list must not book NEGATIVE."""
        from maxim.runtime.tool_dispatch import read_learning_side_effects

        assert read_learning_side_effects(self._out({"embodiment_failures": []})).embodiment_failed is False

    def test_zero_drive_diff_survives_as_zero_not_none(self):
        """Measured-zero is distinct from no-drive-sensor: the former books
        nothing, the latter takes the tool-success floor."""
        from maxim.runtime.tool_dispatch import read_learning_side_effects

        assert read_learning_side_effects(self._out({"drive_potential_diff": 0.0})).drive_potential_diff == 0.0
        assert read_learning_side_effects(self._out({})).drive_potential_diff is None


class TestParallelPathCarriesTheTier:
    """``execute_parallel_actions`` is a SECOND live record_outcome dispatcher.

    Found by the architecture lens in the pre-merge round: the batch path
    collected only success/output/error from ``executor.execute`` and
    discarded ``side_effects`` entirely, so the tier could not reach
    ``record_outcome`` and a clamped motion dispatched in an LLM-primary
    parallel batch still booked POSITIVE — the exact case D53 says the bug
    bites. The pre-existing coverage note argued that ``drive_relief_only``
    covers this path; it does not, because ``learn_valence`` is computed
    independently of the cluster block that flag gates.
    """

    def _run(self, side_effects):
        from maxim.tools.base import ToolOutput
        from maxim.runtime.tool_dispatch import execute_parallel_actions

        executor = MagicMock()
        executor.execute = MagicMock(return_value=ToolOutput(success=True, output={"ok": 1}, side_effects=side_effects))
        autonomy = MagicMock()
        autonomy.can_execute_action = MagicMock(return_value=(True, ""))
        pool = MagicMock()
        pool.add_outcome = MagicMock()
        nac = MagicMock()

        results, _text = execute_parallel_actions(
            actions=[{"tool_name": "reachy_turn_left", "params": {}}],
            agent_id="a",
            executor=executor,
            autonomy_controller=autonomy,
            confidence=1.0,
            reasoning="",
            recent_outcomes=[],
            max_recent=10,
            llm_worker=None,
            context_pool=pool,
            nac=nac,
            active_goal="find_sound",
        )
        return nac, results

    def test_neutral_tier_reaches_the_batch_credit_path(self):
        from maxim.decisions.causal_link import Valence

        nac, _ = self._run({"outcome_valence": "neutral"})
        assert nac.observe.call_args.kwargs["outcome_valence"] is Valence.NEUTRAL
        assert nac.credit_goal.called is False

    def test_effective_batch_action_still_books_positive(self):
        from maxim.decisions.causal_link import Valence

        nac, _ = self._run(None)
        assert nac.observe.call_args.kwargs["outcome_valence"] is Valence.POSITIVE
        nac.credit_goal.assert_called_with("find_sound", 1.0)

    def test_returned_dicts_keep_their_documented_shape(self):
        """The tier fields are internal to the credit loop; callers and the
        LLM-facing history rely on the documented key set."""
        _, results = self._run({"outcome_valence": "neutral"})
        documented = {"tool", "params", "success", "result", "error", "refused", "ran", "quoted"}  # #1549, #2057
        assert set(results[0]) == documented
