"""#850 (1.4.0 gate item): the surprise a goal's long-term staging reads belongs to that goal.

``ExecAgent._evaluate_staging`` read ``NAc.last_rpe``: the |RPE| of whatever NAc update came last. On the shipped path
that was the contemplation observation ``_on_goal_completed`` makes just before staging, a link new to every goal (its
outcome signature carries the goal id), so every non-refused goal staged with that link's first surprise: a constant
0.5. Off it (a refused goal, a racing thread) it was some other event's. Owner decision 2026-12-21: staging reads the
MAXIMUM |RPE| over the goal's OWN tool invocations (the executor stamps ``ToolOutput.rpe`` per invocation, #847), reset
when the goal is accepted; a goal with no NAc update of its own reads 0.0.

The red gate runs the shipped composition: the agent-fallback close (``agent_loop._close_fallback_call``) → the real
``MaximAgent.close_tool_call`` → the real ``AgenticGoalAgent`` → the ``GoalCompleted`` it publishes → the real
``ExecAgent._on_goal_completed`` with a real NAc → ``_evaluate_staging``. The rest call ``_evaluate_staging`` with a
stranger's surprise left on NAc, so a stale read cannot pass by coincidence. The first-time-link half of the item: a
new link's surprise reaches staging through the real bridge's per-invocation stamp
(``test_a_first_time_links_surprise_is_the_one_staged``).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from maxim.agents.maxim_agent import MaximAgent
from maxim.utils.input_source import InputSource

_STRANGER = 0.31  # an unrelated surprise left on NAc by some other update


class _LoopSurface:
    """What the loop's §3 reaches: ``MaximAgent``'s real close/refuse methods over a goal agent."""

    close_tool_call = MaximAgent.close_tool_call
    refuse_tool_call = MaximAgent.refuse_tool_call

    def __init__(self, goal: Any) -> None:
        self.goal = goal


class _Publisher:
    """An embedder's publishing surface: ``MaximAgent``'s real ``report_tool_result`` → ``publish_tool_result``."""

    publish_tool_result = MaximAgent.publish_tool_result
    report_tool_result = MaximAgent.report_tool_result

    def __init__(self, bus: Any) -> None:
        self._bus = bus


def _goal_agent(*, sub_goals: int = 0, bus: Any = None) -> Any:
    from maxim.agents.agentic_goal_agent import AgenticGoalAgent
    from maxim.agents.bus import AgentBus, FailureStrategy, GoalCompleted, GoalPriority, ProposedGoal, SubGoal

    agent = AgenticGoalAgent(bus or AgentBus())
    agent.completed = []  # type: ignore[attr-defined]
    agent._bus.subscribe(GoalCompleted, agent.completed.append)  # type: ignore[attr-defined]
    agent.propose = lambda gid, priority=GoalPriority.HIGH: agent._bus.publish(  # type: ignore[attr-defined]
        ProposedGoal(
            id=gid,
            description=f"goal {gid}",
            priority=priority,
            tool_name=None if sub_goals else "read_file",
            sub_goals=[
                SubGoal(
                    id=f"{gid}-s{i}", description=f"step {i}", tool_name="read_file", on_failure=FailureStrategy.SKIP
                )
                for i in range(sub_goals)
            ],
            origin=InputSource.OPERATOR,
        )
    )
    return agent


def _run_call(agent: Any, rpe: Any) -> None:
    """The fallback path runs the goal's pending call and closes it with the executor-stamped output."""
    from maxim.runtime import agent_loop

    intent = agent.propose_intent(state=None, memory=None)
    output = SimpleNamespace(success=True, output="ok", error=None, rpe=rpe)
    agent_loop._close_fallback_call(_LoopSurface(agent), intent, {"tool_name": "read_file"}, output)


def _staged_surprise(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, completed: Any) -> float:
    """The ``rpe_raw`` ``ExecAgent._evaluate_staging`` builds its cycle context from for ``completed``."""
    from maxim.agents import exec_agent

    seen: list[float] = []

    class _Stop(Exception):
        pass

    def _capture(**kw: Any) -> Any:
        seen.append(kw["rpe_raw"])
        raise _Stop

    monkeypatch.setattr(exec_agent, "CycleContext", _capture)
    me = SimpleNamespace(
        _weight_learner=MagicMock(), _staging_dir=str(tmp_path), _nac=SimpleNamespace(last_rpe=_STRANGER)
    )
    with pytest.raises(_Stop):
        exec_agent.ExecAgent._evaluate_staging(me, completed)
    [value] = seen
    return value


def _staging_exec(bus: Any, tmp_path: Any, *, rpe_weight: float) -> Any:
    """A real ``ExecAgent`` with staging wired and its significance weights set by hand: only surprise counts. Fresh
    weights are drawn at random, and a random draw decides whether a goal's score passes the 0.5 threshold, and with it
    whether the sidecar code runs at all."""
    from maxim.agents import exec_agent
    from maxim.agents.memory_agent import MemoryAgent
    from maxim.utils.call_identity import CallRole

    execs = exec_agent.ExecAgent(bus, MemoryAgent(bus), shared_router=None, role=CallRole.AGENT)
    scn = MagicMock()
    scn.temporal_anomaly_score.return_value = 0.25
    execs.wire_staging(str(tmp_path / "short_term_memory"), MagicMock(), scn, weights_path=str(tmp_path / "w.json"))
    for name, learned in execs._weight_learner.weights.items():
        learned.weight = rpe_weight if name == "rpe_magnitude" else 0.0
    return execs


def test_a_finished_goal_stages_its_own_calls_surprise(monkeypatch, tmp_path):
    """The red gate, on the shipped path: the real ExecAgent and NAc. Goal a's call was surprising (0.8); goal b's
    call was attributed nothing. Before #850 both staged with their contemplation link's first surprise (0.5)."""
    from maxim.agents import exec_agent
    from maxim.agents.bus import AgentBus
    from maxim.decisions.nac import NAc

    bus = AgentBus()
    execs = _staging_exec(bus, tmp_path, rpe_weight=0.75)
    execs.wire_nac(NAc())
    staged: list[float] = []
    real_context = exec_agent.CycleContext

    def _capture(**kw: Any) -> Any:
        staged.append(kw["rpe_raw"])
        return real_context(**kw)

    monkeypatch.setattr(exec_agent, "CycleContext", _capture)

    agent = _goal_agent(bus=bus)
    for gid, rpe in (("a", 0.8), ("b", None)):
        execs._record_contemplation_meta(gid, contemplated=True, refined=False)
        agent.propose(gid)
        _run_call(agent, rpe=rpe)
    assert [c.goal_id for c in agent.completed] == ["a", "b"]
    assert staged == [pytest.approx(0.8), 0.0]


@pytest.mark.parametrize("rpe_weight, staged", [(0.75, True), (0.7, False)], ids=["just-above", "just-below"])
def test_a_goal_is_staged_only_above_the_threshold(tmp_path, rpe_weight, staged):
    """A surprising goal is written to short-term memory with its own surprise; one that scores just
    under the threshold is not (0.8 scores 0.517 and 0.483 under these weights)."""
    import json

    from maxim.agents.bus import AgentBus

    bus = AgentBus()
    execs = _staging_exec(bus, tmp_path, rpe_weight=rpe_weight)

    agent = _goal_agent(bus=bus)
    execs._record_contemplation_meta("a", contemplated=True, refined=False)
    agent.propose("a")
    _run_call(agent, rpe=0.8)

    sidecars = [json.loads(path.read_text()) for path in (tmp_path / "short_term_memory").glob("*.json")]
    assert len(sidecars) == staged
    if staged:
        [sidecar] = sidecars
        assert sidecar["rpe"]["raw"] == pytest.approx(0.8)
        assert sidecar["significance_score"] > 0.5
        assert sidecar["active_goal"] == "a"
        assert sidecar["outcome"] == {"success": True, "valence": 1.0}
        assert sidecar["temporal"]["anomaly_score"] == 0.25


def test_a_goals_staging_reads_its_own_calls_surprise(monkeypatch, tmp_path):
    """A goal whose call was surprising stages with THAT surprise, not the stranger's on NAc."""
    agent = _goal_agent()
    agent.propose("a")
    _run_call(agent, rpe=0.8)
    [done] = agent.completed
    assert _staged_surprise(monkeypatch, tmp_path, done) == pytest.approx(0.8)


def test_a_goal_with_no_update_of_its_own_reads_no_surprise(monkeypatch, tmp_path):
    """Goal A was surprising; goal B made no NAc update (no causal link attributed its call). B never inherits A's
    surprise, nor the stranger's: it reads 0.0."""
    agent = _goal_agent()
    agent.propose("a")
    _run_call(agent, rpe=0.8)
    agent.propose("b")
    _run_call(agent, rpe=None)
    first, second = agent.completed
    assert (first.goal_id, second.goal_id) == ("a", "b")
    assert _staged_surprise(monkeypatch, tmp_path, second) == 0.0


@pytest.mark.parametrize(
    "rpes", [(0.2, 0.9, 0.4), (0.9, 0.2, None), (-0.9, 0.2)], ids=["peak-in-middle", "peak-first", "signed"]
)
def test_a_goal_reads_the_peak_surprise_of_its_calls(monkeypatch, tmp_path, rpes):
    """The goal's surprise is the MAXIMUM |RPE| over its own calls, wherever the peak falls (a signed stamp counts by
    its magnitude)."""
    agent = _goal_agent(sub_goals=len(rpes))
    agent.propose("a")
    for rpe in rpes:
        _run_call(agent, rpe=rpe)
    [done] = agent.completed
    assert _staged_surprise(monkeypatch, tmp_path, done) == pytest.approx(0.9)


def test_a_preempted_goals_surprise_never_reaches_the_next_goal(monkeypatch, tmp_path):
    """The reset is at acceptance: goal A's surprising call ran, then goal B preempted A before A completed. A's
    (preempted) completion keeps A's surprise; B, with no update of its own, reads 0.0."""
    agent = _goal_agent(sub_goals=2)
    agent.propose("a")
    _run_call(agent, rpe=0.7)
    from maxim.agents.bus import GoalPriority

    agent.propose("b", GoalPriority.CRITICAL)  # preempts a: a completes as failed, b is accepted
    _run_call(agent, rpe=None)
    _run_call(agent, rpe=None)
    preempted, second = agent.completed
    assert preempted.goal_id == "a" and not preempted.success
    assert _staged_surprise(monkeypatch, tmp_path, preempted) == pytest.approx(0.7)
    assert _staged_surprise(monkeypatch, tmp_path, second) == 0.0


def test_a_first_time_links_surprise_is_the_one_staged(monkeypatch, tmp_path):
    """A goal's first call of a tool writes a NEW causal link. Its surprise (the real NAc's Rescorla-Wagner |R - V| on
    that first update, stamped per invocation by the real tool-pain bridge) is what the goal stages with."""
    from maxim.bridges.tool_pain_bridge import ToolPainBridge
    from maxim.decisions.nac import NAc
    from maxim.proprioception.pain import PainDetector

    bridge = ToolPainBridge(nac=NAc(), pain_detector=PainDetector())
    bridge.record_tool_start("read_file", "inv-1")
    bridge.record_tool_complete("read_file", "inv-1", success=True)
    first_link_rpe = bridge.pop_invocation_rpe("inv-1")
    assert first_link_rpe is not None and first_link_rpe > 0.0

    agent = _goal_agent()
    agent.propose("a")
    _run_call(agent, rpe=first_link_rpe)
    [done] = agent.completed
    assert _staged_surprise(monkeypatch, tmp_path, done) == pytest.approx(first_link_rpe)


def test_a_refused_goal_keeps_the_surprise_of_the_calls_that_ran(monkeypatch, tmp_path):
    """A SKIP goal whose first call ran (0.8) and whose second autonomy refused ends ``refused``; its own surprise is
    the call that ran. The refused call adds none."""
    agent = _goal_agent(sub_goals=2)
    agent.propose("a")
    _run_call(agent, rpe=0.8)
    intent = agent.propose_intent(state=None, memory=None)
    assert _LoopSurface(agent).refuse_tool_call(intent["tool_call_id"], "forbidden") is True
    [done] = agent.completed
    assert done.refused
    assert _staged_surprise(monkeypatch, tmp_path, done) == pytest.approx(0.8)


@pytest.mark.parametrize("rpe, expected", [(None, 0.0), (0.3, 0.3)], ids=["read", "write"])
def test_a_surprise_kept_under_another_goals_id_is_never_read(monkeypatch, tmp_path, rpe, expected):
    """The peak is keyed by goal id: a close that raced a preemption (ExecAgent's worker accepts goals unlocked) books
    its surprise under ITS goal, never the goal that replaced it, whether b then reads it or adds its own to it."""
    agent = _goal_agent()
    agent.propose("b")
    agent._goal_surprise = ("a", 0.77)  # a's late close landed after b was accepted
    _run_call(agent, rpe=rpe)
    [done] = agent.completed
    assert done.goal_id == "b"
    assert _staged_surprise(monkeypatch, tmp_path, done) == pytest.approx(expected)


@pytest.mark.parametrize("rpe", ["abc", float("nan"), float("inf")], ids=["text", "nan", "inf"])
def test_an_unreadable_stamp_adds_no_surprise_and_still_closes_the_call(caplog, rpe):
    """Only an embedder's output could carry one. It is reported, and the goal still ends (it must not strand)."""
    agent = _goal_agent()
    agent.propose("a")
    with caplog.at_level(logging.WARNING):
        _run_call(agent, rpe=rpe)
    [done] = agent.completed
    assert done.surprise == 0.0
    assert "unreadable rpe" in caplog.text


def test_a_close_without_rpe_is_warned_once_per_type(monkeypatch, caplog):
    """An embedder whose ``close_tool_call`` takes no ``rpe=`` still gets its call closed; the lost surprise is said
    once per agent type, and only when there was one to lose."""
    from maxim.runtime import agent_loop

    monkeypatch.setattr(agent_loop, "_NO_RPE_CLOSE_WARNED", set())
    closed: list[str] = []

    class _OldEmbedder:
        def close_tool_call(self, tool_call_id, success, result=None, error=None):
            closed.append(tool_call_id)
            return True

    def _close(rpe: Any, call_id: str) -> None:
        intent = {"tool_call_id": call_id, "tool_name": "read_file"}
        output = SimpleNamespace(success=True, output="ok", error=None, rpe=rpe)
        agent_loop._close_fallback_call(_OldEmbedder(), intent, {"tool_name": "read_file"}, output)

    with caplog.at_level(logging.WARNING):
        _close(None, "c0")
        assert "takes no rpe=" not in caplog.text
        _close(0.5, "c1")
        _close(0.6, "c2")
    assert closed == ["c0", "c1", "c2"]
    assert caplog.text.count("takes no rpe=") == 1 and "_OldEmbedder" in caplog.text


@pytest.mark.parametrize("publisher", ["wire", "goal_agent", "maxim_agent"])
def test_a_tool_result_on_the_bus_carries_its_surprise(publisher):
    """The bus close (no loop producer yet, #1727; embedders publish through ``report_tool_result`` /
    ``publish_tool_result``) carries the stamp too, so a published result does not silently stage its goal at 0.0."""
    from maxim.agents.bus import ToolResult

    agent = _goal_agent()
    agent.propose("a")
    call_id = agent.propose_intent(state=None, memory=None)["tool_call_id"]
    if publisher == "wire":
        wire = ToolResult(tool_call_id=call_id, tool_name="read_file", success=True, rpe=0.6).to_dict()
        agent._bus.publish(ToolResult.from_dict(wire))
    elif publisher == "goal_agent":
        agent.report_tool_result(call_id, "read_file", True, rpe=0.6)
    else:
        _Publisher(agent._bus).report_tool_result(call_id, "read_file", True, rpe=0.6)
    [done] = agent.completed
    assert done.surprise == pytest.approx(0.6)


def test_rpe_stats_saved_under_the_old_meaning_are_not_loaded(tmp_path):
    """Before #850 staging fed the stats NAc's last surprise, a constant 0.5 on the shipped path: a window with no
    spread, which would saturate every real surprise. Stats saved without the goal-surprise stamp start afresh."""
    import json

    from maxim.decisions.significance import SignificanceWeightLearner

    path = tmp_path / "significance_weights.json"
    learner = SignificanceWeightLearner(str(path), MagicMock())
    for value in (0.2, 0.6, 0.9):
        learner.update_rpe_stats(value)
    learner.save()
    assert list(SignificanceWeightLearner(str(path), MagicMock()).rpe_window) == [0.2, 0.6, 0.9]

    old = json.loads(path.read_text())
    del old["rpe_source"]
    old.update(rpe_window=[0.5] * 100, rpe_running_mean=0.5, rpe_running_std=1e-6)
    path.write_text(json.dumps(old))
    reloaded = SignificanceWeightLearner(str(path), MagicMock())
    assert list(reloaded.rpe_window) == []
    assert (reloaded.rpe_running_mean, reloaded.rpe_running_std) == (0.0, 1.0)
