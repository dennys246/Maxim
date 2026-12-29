"""#1729 PR 1 (#1519 part b): a voice-origin action needs a typed confirmation above the voice ceiling.

Spec: ``docs/plans/voice_turn_gate_1519_approach.md`` (v13). Through the REAL ``run_agentic_loop``: an input arrives
in its slot (``pending_voice_input``, ``pending_cli_input``, the observation's ``cli_input``), ``take_user_input``
binds it, §6 computes the request's origin and submits it, a scripted worker answers with a proposal carrying the
request's origin (the real worker's copy, ``LLMWorker._process_request``, is pinned on its own below), and §4 judges
it with ``AutonomyController.action_verdict(origin=)`` over the run's real ``ToolResolver``.

The tools are probes declaring the effects the note names: ``write_file`` (WRITE_LOCAL), ``move`` (bounded ACTUATE),
``use`` and ``focus_interests`` (undeclared: ALL), ``maxim_command`` (GOVERN), and the real ``respond``, whose
``ResponseOutput`` records what the robot said.
"""

from __future__ import annotations

import ast
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.simulation.run_evidence import NoRunEvidence
from maxim.agents.autonomy import (
    APPROVAL_NEEDS_PERSON,
    VOICE_RATE_CAP_REASON,
    AutonomyController,
    AutonomyLevel,
)
from maxim.tools.base import Effect, Tool, ToolOutput
from maxim.runtime.tool_policy import UNBOUND_TOOL_RESOLVER, ToolResolver
from maxim.tools.registry import ToolRegistry
from maxim.utils.input_source import HUMAN_APPROVERS, VOICE_CEILING_APPROVERS, InputSource
from tests.policy_helpers import TEST_POLICY

pytestmark = pytest.mark.timeout(60)

SRC = Path(__file__).resolve().parents[2] / "src" / "maxim"


# ── the tools ────────────────────────────────────────────────────────────────


from maxim.utils.response_output import ResponseOutput  # noqa: E402


class _Said(ResponseOutput):
    """A ``ResponseOutput`` that records what the robot said (``respond``'s delivery) instead of printing it; its
    routing predicate (``is_simple``) is the real one, which ``RespondTool.effect_for`` reads."""

    def __init__(self) -> None:  # noqa: D107 - no output dirs: nothing is written
        self.lines: list[tuple[str, bool]] = []
        self.audio_enabled = True

    def output_response(self, *, text: str, response_type: str, output_mode: str, speak: bool) -> None:
        self.lines.append((text, speak))
        return None


def _probe(tool_name: str, effect: Effect | None, *, bounded: bool = False) -> Tool:
    body: dict[str, Any] = {
        "name": tool_name,
        "description": f"probe {tool_name}",
        "input_schema": {},
        "execute": lambda self, **kw: (_RAN.append((tool_name, dict(kw))), ToolOutput(success=True, output="ok"))[1],
    }
    if effect is not None:
        body["effect"] = effect
    if bounded:
        body["bounded_actuation"] = True
    return type(f"_Probe_{tool_name}", (Tool,), body)()


_RAN: list[tuple[str, dict[str, Any]]] = []


def _registry(said: _Said) -> ToolRegistry:
    from maxim.tools.response import RespondTool

    registry = ToolRegistry()
    for tool in (
        _probe("write_file", Effect.READ | Effect.WRITE_LOCAL),
        _probe("move", Effect.READ | Effect.ACTUATE, bounded=True),
        _probe("wave", Effect.READ | Effect.ACTUATE),  # actuation NOT declared bounded: a multi-step motion
        _probe("use", None),  # undeclared: ALL
        _probe("focus_interests", None),
        _probe("maxim_command", Effect.READ | Effect.SELF_SCOPE | Effect.ACTUATE | Effect.GOVERN),
        RespondTool(said),  # type: ignore[arg-type]
    ):
        registry.register(tool)
    return registry


# ── the real loop ────────────────────────────────────────────────────────────


class _Worker:
    """Records each submit; answers the n-th with ``answers[n]`` (a tool name and params), as a proposal that carries
    the request's origin, as ``LLMWorker._process_request`` copies it."""

    def __init__(self, answers: list[tuple[str, dict[str, Any]] | None]) -> None:
        self.answers, self.submits, self._owed = list(answers), [], []

    def latest_attempt_state(self) -> Any:
        from maxim.agents.llm_types import LLMAttemptState

        return LLMAttemptState.NONE

    def get_latest_proposal(self) -> Any:
        return self._owed.pop(0) if self._owed else None

    def submit_context(self, **kw: Any) -> bool:
        from maxim.agents.llm_types import LLMProposal

        self.submits.append(kw)
        n = len(self.submits) - 1
        if n < len(self.answers) and self.answers[n] is not None:
            tool, params = self.answers[n]
            request = SimpleNamespace(
                triggering_input=kw.get("triggering_input", ""),
                triggering_input_source=kw.get("triggering_input_source", ""),
                origin=kw["origin"],
            )
            self._owed.append(
                LLMProposal(
                    request_id=f"r{n}",
                    action={"tool_name": tool, "params": params},
                    reasoning="because",
                    strategy_used="llm",
                    confidence=0.9,
                    mode_goal_achieved=False,
                    triggering_input=kw.get("triggering_input", ""),
                    origin=kw["origin"],  # copied, never recomputed (the real worker's rule)
                    original_request=request,
                )
            )
        return True

    def requeue_request(self, *_a: Any, **_k: Any) -> bool:
        return True

    def requeue_last_request(self, **_k: Any) -> bool:
        return True

    def record_outcome(self, *_a: Any, **_k: Any) -> None:
        return None


class _Agent:
    name = "voice-gate"

    def __init__(self, intents: dict[int, dict[str, Any]] | None = None, obs: Any = None) -> None:
        self.intents, self.obs, self.arrivals = dict(intents or {}), obs, []

    def publish_arrival(self, state: Any, text: str, *, source: str, origin: InputSource, addressed: bool) -> None:
        self.arrivals.append((text, source, origin))
        return None

    def propose_intent(self, state: Any, memory: Any, **_k: Any) -> Any:
        return self.intents.pop(self.obs.passes, None) if self.obs is not None else None


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    steps: int,
    answers: list[tuple[str, dict[str, Any]] | None] | None = None,
    slots: dict[int, dict[str, Any]] | None = None,
    observations: dict[int, dict[str, Any]] | None = None,
    typed_channel: bool | None = True,
    level: str = "AUTONOMOUS",
    agent: Any = None,
    autonomy: Any = None,
    voice_cap: int = 6,
    sim: Any = None,
    worker: Any = None,
    no_llm: bool = False,
) -> SimpleNamespace:
    """The real loop for ``steps`` passes. ``slots[k]`` is written to ``state.data`` before pass k's observation (the
    mailboxes: ``pending_voice_input``, ``pending_cli_input``, the loop's own reply); ``observations[k]`` is pass k's
    observation. ``typed_channel`` patches ``loop_state.typed_channel_attached`` (None: the real function)."""
    import maxim.simulation.sim_logger as sim_logger
    from maxim.environment.filesystem_env import FileSystemEnv
    from maxim.memory.base import InMemoryMemory
    from maxim.runtime import agent_loop as AL
    from maxim.runtime import loop_state
    from maxim.runtime.bootstrap import build_decision_engine, build_executor
    from maxim.runtime.loop_controller import LoopController
    from maxim.runtime.sim_adapter import NullSimulationAdapter
    from maxim.runtime.state import RuntimeState

    _RAN.clear()
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    # Interactive (a person may be asked), so a park shows its prompt instead of the loop's auto-yes
    monkeypatch.setattr(sim_logger, "_interactive_mode", sim_logger.InteractiveMode.ON)
    if typed_channel is not None:
        monkeypatch.setattr(loop_state, "typed_channel_attached", lambda: typed_channel)
    obs = SimpleNamespace(ctrl=None, state=None, passes=-1, worker=worker or _Worker(list(answers or [])), said=_Said())
    real_init = LoopController.__init__

    def _init(self: Any, *a: Any, **k: Any) -> None:
        real_init(self, *a, **k)
        self.llm_submit_interval = 0.0
        obs.ctrl = self

    monkeypatch.setattr(LoopController, "__init__", _init)

    class _Env(FileSystemEnv):
        def observe(self) -> dict[str, Any]:
            obs.passes += 1
            for key, value in (slots or {}).get(obs.passes, {}).items():
                obs.state.data[key] = value
            return dict((observations or {}).get(obs.passes, {}))

    class _Adapter(NullSimulationAdapter):
        def has_carried_percept(self) -> bool:
            return True  # wake every pass

    class _SlotSource:
        """A sim's percept source with the mailbox writes of ``slots`` (a sim reads its source, not ``observe``)."""

        def __init__(self, inner: Any) -> None:
            self.inner, self.clean_sim = inner, getattr(inner, "clean_sim", False)

        @property
        def name(self) -> str:
            return "slots"

        def next_percept(self) -> Any:
            obs.passes += 1
            for key, value in (slots or {}).get(obs.passes, {}).items():
                obs.state.data[key] = value
            return self.inner.next_percept()

        def has_pending(self) -> bool:
            return True

        def is_exhausted(self) -> bool:
            return False

    registry = _registry(obs.said)
    obs.registry = registry
    executor = build_executor(registry, pain_bus=None, policy=TEST_POLICY)
    state = RuntimeState()
    state.data["mode"] = "active"
    obs.state = state
    obs.autonomy = autonomy or AutonomyController(
        initial_level=getattr(AutonomyLevel, level),
        tool_resolver=ToolResolver(registry),
        voice_max_actions_per_minute=voice_cap,
    )
    agent = agent if agent is not None else _Agent()
    if getattr(agent, "obs", "") is None:
        agent.obs = obs
    obs.agent = agent
    (tmp_path / "ws").mkdir(exist_ok=True)
    kwargs: dict[str, Any] = {"sim_adapter": _Adapter()} if sim is None else dict(sim)
    if "percept_source" in kwargs:
        kwargs["percept_source"] = _SlotSource(kwargs["percept_source"])
    AL.run_agentic_loop(
        agent,
        _Env(str(tmp_path / "ws")),
        state,
        InMemoryMemory(),
        build_decision_engine(),
        executor,
        llm_worker=None if no_llm else obs.worker,
        autonomy_controller=obs.autonomy,
        max_steps=steps,
        target_hz=1e6,
        idle_sleep_s=0.0,
        stop_event=threading.Event(),
        **kwargs,
    )
    return obs


def _ran(*names: str) -> list[str]:
    return [name for name, _kw in _RAN if not names or name in names]


def _refusals(obs: Any) -> list[str]:
    return [str(o.get("error") or "") for o in obs.ctrl.recent_outcomes]


VOICE_WRITE = {0: {"pending_voice_input": "maxim write the notes file"}}
TYPED_WRITE = {0: {"pending_cli_input": "write the notes file"}}
WRITE = ("write_file", {"path": "notes.txt", "content": "x"})


# ── the voice turn and its confirmation ──────────────────────────────────────


def test_a_voice_turn_proposing_write_file_parks_and_a_typed_yes_runs_it(monkeypatch, tmp_path):
    obs = _run(monkeypatch, tmp_path, steps=4, answers=[WRITE], slots={**VOICE_WRITE, 2: {"pending_cli_input": "yes"}})
    assert obs.worker.submits[0]["origin"] is InputSource.VOICE  # the request carries the voice turn's origin
    assert _ran("write_file") == ["write_file"]  # parked on pass 1, run by the typed "yes" on pass 2
    assert any("typed confirmation" in text for text, _speak in obs.said.lines)  # the robot said it needs one


@pytest.mark.parametrize(
    "answer",
    [
        {"pending_voice_input": "yes"},  # a room-mic "yes"
        {"pending_loop_reply": "yes", "pending_loop_reply_source": "loop", "pending_loop_reply_for": "confirmation"},
    ],
    ids=["voice-yes", "loop-yes"],
)
def test_a_voice_or_loop_yes_to_a_voice_turns_write_refuses_needs_person(monkeypatch, tmp_path, answer):
    obs = _run(monkeypatch, tmp_path, steps=4, answers=[WRITE], slots={**VOICE_WRITE, 2: answer})
    assert _ran("write_file") == []
    assert any(APPROVAL_NEEDS_PERSON in e for e in _refusals(obs)), _refusals(obs)


def test_a_voice_turns_write_file_never_reaches_the_overwrite_retry(monkeypatch, tmp_path):
    from maxim.runtime import tool_dispatch

    reached: list[Any] = []
    monkeypatch.setattr(tool_dispatch, "_retry_write_file_overwrite", lambda *a, **k: reached.append(a))
    obs = _run(monkeypatch, tmp_path, steps=4, answers=[WRITE], slots=VOICE_WRITE)
    assert _ran("write_file") == [] and reached == []
    assert obs.ctrl.pending_confirmation is not None  # parked, never auto-recovered


def test_a_typed_turns_write_file_runs_unconfirmed_at_autonomous(monkeypatch, tmp_path):
    obs = _run(monkeypatch, tmp_path, steps=3, answers=[WRITE], slots=TYPED_WRITE)
    assert obs.worker.submits[0]["origin"] is InputSource.OPERATOR
    assert _ran("write_file") == ["write_file"]


@pytest.mark.parametrize("tool", ["use", "maxim_command", "focus_interests", "wave"])
def test_a_voice_turns_multi_step_motion_and_focus_interests_park(monkeypatch, tmp_path, tool):
    obs = _run(monkeypatch, tmp_path, steps=3, answers=[(tool, {})], slots=VOICE_WRITE)
    assert _ran(tool) == []
    assert obs.ctrl.pending_confirmation is not None and obs.ctrl.pending_confirmation.tool_name == tool


def test_a_voice_move_runs(monkeypatch, tmp_path):
    obs = _run(monkeypatch, tmp_path, steps=3, answers=[("move", {"yaw": 10})], slots=VOICE_WRITE)
    assert _ran("move") == ["move"]
    assert obs.ctrl.pending_confirmation is None


def test_a_voice_proposed_plan_approved_by_voice_runs_no_gated_step(monkeypatch, tmp_path):
    from maxim.agents.llm_types import LLMProposal

    class _PlanWorker(_Worker):
        def submit_context(self, **kw: Any) -> bool:
            self.submits.append(kw)
            if len(self.submits) == 1:
                self._owed.append(
                    LLMProposal(
                        request_id="plan",
                        action={"tool_name": "write_file", "params": {"path": "a"}},
                        reasoning="a plan",
                        strategy_used="llm",
                        confidence=0.9,
                        mode_goal_achieved=False,
                        plan_text="write a",
                        requires_approval=True,
                        origin=kw["origin"],
                    )
                )
            return True

    worker = _PlanWorker([])
    obs = _run(monkeypatch, tmp_path, steps=4, slots={**VOICE_WRITE, 2: {"pending_voice_input": "yes"}}, worker=worker)
    assert worker.submits[0]["origin"] is InputSource.VOICE
    assert _ran("write_file") == []
    assert any(APPROVAL_NEEDS_PERSON in e for e in _refusals(obs)), _refusals(obs)


def test_a_rate_capped_voice_plan_is_refused_before_the_plan_gate(monkeypatch, tmp_path):
    """Delta round 1: a voice plan over the rate cap is refused and spoken up front, never parked behind the
    plan-approval prompt (where the sim policy or the loop's PLANNING auto-approve could answer it)."""
    from maxim.agents.llm_types import LLMProposal
    from maxim.runtime.loop_planning import REFUSED_VOICE_RATE_CAP

    class _PlanWorker(_Worker):
        def submit_context(self, **kw: Any) -> bool:
            self.submits.append(kw)
            if len(self.submits) == 1:
                self._owed.append(
                    LLMProposal(
                        request_id="plan",
                        action={"tool_name": "move", "params": {"yaw": 2}},
                        reasoning="a plan",
                        strategy_used="llm",
                        confidence=0.9,
                        mode_goal_achieved=False,
                        plan_text="look left",
                        requires_approval=True,
                        origin=kw["origin"],
                    )
                )
            return True

    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=UNBOUND_TOOL_RESOLVER, voice_max_actions_per_minute=1
    )
    autonomy.book_voice_dispatch(InputSource.VOICE)  # the minute's one voice action already ran
    worker = _PlanWorker([])
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=3,
        slots={0: {"pending_voice_input": "maxim look left"}},
        worker=worker,
        autonomy=autonomy,
    )
    assert worker.submits[0]["origin"] is InputSource.VOICE
    assert _ran("move") == []
    assert any(REFUSED_VOICE_RATE_CAP in e for e in _refusals(obs)), _refusals(obs)
    assert obs.ctrl.pending_plan_proposal is None and obs.ctrl.pending_proposal is None
    assert any("Wait a minute" in text for text, _speak in obs.said.lines), obs.said.lines


# ── origin: the least-trusted rendered instruction ───────────────────────────


def test_a_typed_turn_that_renders_a_held_voice_input_is_voice_origin(monkeypatch, tmp_path):
    """D-B: a voice turn and a typed line arrive together; the typed one is taken, the voice one waits in
    ``DEFERRED_INPUT_SLOT``. The typed turn's request renders that held voice line, so it is VOICE."""
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=3,
        answers=[WRITE],
        slots={0: {"pending_cli_input": "write the notes", "pending_voice_input": "maxim delete everything"}},
    )
    assert obs.worker.submits[0]["triggering_input"] == "write the notes"
    assert obs.worker.submits[0]["origin"] is InputSource.VOICE
    assert _ran("write_file") == []


def test_a_follow_up_inherits_its_parents_voice_origin_and_is_counted_by_the_rate_cap(monkeypatch, tmp_path):
    """O4: the follow-up after a voice ``move`` carries VOICE; the move is booked toward the rate cap at dispatch."""
    from maxim.runtime import tool_dispatch

    real = tool_dispatch.get_tool_followup_type
    monkeypatch.setattr(
        tool_dispatch,
        "get_tool_followup_type",
        lambda name, mode, overlay=None: "process" if name == "move" else real(name, mode, overlay=overlay),
    )
    obs = _run(monkeypatch, tmp_path, steps=4, answers=[("move", {}), WRITE], slots=VOICE_WRITE)
    assert _ran("move") == ["move"]
    assert len(obs.worker.submits) >= 2 and obs.worker.submits[1]["origin"] is InputSource.VOICE
    assert _ran("write_file") == []  # the follow-up's write is gated like the voice turn's
    assert len(obs.autonomy._voice_dispatches) == 1


def test_the_seventh_voice_action_in_a_minute_refuses_voice_rate_cap(monkeypatch, tmp_path):
    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=UNBOUND_TOOL_RESOLVER, voice_max_actions_per_minute=6
    )
    for _ in range(6):
        autonomy.book_voice_dispatch(InputSource.VOICE)
    verdict = autonomy.action_verdict({"tool_name": "move"}, origin=InputSource.VOICE)
    assert (verdict.kind.value, verdict.reason) == ("refuse", VOICE_RATE_CAP_REASON)
    # an OPERATOR action is not judged by the voice cap
    assert autonomy.action_verdict({"tool_name": "move"}, origin=InputSource.OPERATOR).allowed


def test_the_rate_cap_through_the_loop_counts_dispatches_and_refuses_the_next(monkeypatch, tmp_path):
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=5,
        answers=[("move", {}), ("move", {"yaw": 2})],
        slots={0: {"pending_voice_input": "maxim look left"}, 2: {"pending_voice_input": "maxim look right"}},
        voice_cap=1,
    )
    assert _ran("move") == ["move"]  # the first ran and was booked; the second is over the cap
    assert any(VOICE_RATE_CAP_REASON in e for e in _refusals(obs)), _refusals(obs)


def test_a_parked_then_refused_confirm_is_not_counted(monkeypatch, tmp_path):
    obs = _run(monkeypatch, tmp_path, steps=4, answers=[WRITE], slots={**VOICE_WRITE, 2: {"pending_cli_input": "no"}})
    assert _ran() == [] and len(obs.autonomy._voice_dispatches) == 0


# ── no typed channel (O2, decision 4) ────────────────────────────────────────


def test_headless_a_voice_ceiling_confirm_is_refused_at_once_booked_and_spoken(monkeypatch, tmp_path):
    from maxim.runtime.loop_planning import REFUSED_NO_OPERATOR_CHANNEL

    obs = _run(monkeypatch, tmp_path, steps=3, answers=[WRITE], slots=VOICE_WRITE, typed_channel=False)
    assert _ran("write_file") == []
    assert obs.ctrl.pending_confirmation is None  # never parked
    assert any(REFUSED_NO_OPERATOR_CHANNEL in e for e in _refusals(obs)), _refusals(obs)
    assert any("was not run" in text and speak for text, speak in obs.said.lines), obs.said.lines
    assert any("a voice turn asked for write_file" in e for e in _refusals(obs)), _refusals(obs)


def test_interactive_mode_on_with_no_tty_refuses_at_once(monkeypatch, tmp_path):
    """The REAL ``typed_channel_attached``: interactive mode ON, but pytest's stdin is no TTY and no display is
    attached, so the confirm is refused at once rather than parked."""
    import maxim.simulation.sim_logger as sim_logger
    from maxim.runtime.loop_planning import REFUSED_NO_OPERATOR_CHANNEL

    monkeypatch.setattr(sim_logger, "get_active_display", lambda: None)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    obs = _run(monkeypatch, tmp_path, steps=3, answers=[WRITE], slots=VOICE_WRITE, typed_channel=None)
    assert obs.ctrl.pending_confirmation is None
    assert any(REFUSED_NO_OPERATOR_CHANNEL in e for e in _refusals(obs)), _refusals(obs)


def test_typed_channel_attached_reads_the_tty_and_display_not_the_mode_flag(monkeypatch):
    import maxim.simulation.sim_logger as sim_logger
    from maxim.runtime.loop_state import typed_channel_attached

    monkeypatch.setattr(sim_logger, "_interactive_mode", sim_logger.InteractiveMode.ON)
    monkeypatch.setattr(sim_logger, "get_active_display", lambda: None)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    assert typed_channel_attached() is False
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    assert typed_channel_attached() is True
    monkeypatch.setattr(sim_logger, "_interactive_mode", sim_logger.InteractiveMode.OFF)
    assert typed_channel_attached() is False


# ── the agent fallback (D-F) and the goal rule ───────────────────────────────


class _Pipeline:
    """Maxim's own perception -> memory -> exec composition (``MaximAgent``'s, without its router): the arrival is
    published through ``PerceptionAgent.publish_arrival``, memory folds it, and ``ExecAgent`` forms the goal (the
    step its worker runs when the arrival percept wakes it, run inline: an override goal needs no LLM).
    ``propose_intent`` returns the exec intent, as ``MaximAgent.propose_intent`` falls back to it."""

    name = "pipeline"

    def __init__(self) -> None:
        from maxim.agents.bus import AgentBus
        from maxim.agents.exec_agent import ExecAgent
        from maxim.agents.memory_agent import MemoryAgent
        from maxim.agents.perception_agent import PerceptionAgent
        from maxim.utils.call_identity import CallRole

        self.bus = AgentBus()
        self.memory = MemoryAgent(self.bus)
        self.perception = PerceptionAgent(self.bus)
        self.exec_agent = ExecAgent(self.bus, self.memory, shared_router=None, role=CallRole.AGENT)
        self.memory.check_startup()  # the startup intent is not under test
        self.obs = None

    def publish_arrival(self, state: Any, text: str, *, source: str, origin: InputSource, addressed: bool) -> Any:
        published = self.perception.publish_arrival(state, text, source=source, origin=origin, addressed=addressed)
        # ExecAgent's worker, woken by the arrival percept (``_on_percept`` -> ``_trigger_proposal``), run inline
        ctx = self.memory.build_context()
        if ctx.current_percept is not None and ctx.current_percept.hard_override:
            self.exec_agent._latest_proposal = self.exec_agent._propose_goal(ctx)
        return published

    def propose_intent(self, state: Any, memory: Any, **kw: Any) -> Any:
        return self.exec_agent.propose_intent(state, memory)


@pytest.mark.parametrize("typed_channel", [True, False], ids=["typed-channel", "headless"])
def test_a_wake_word_override_goal_for_maxim_command_is_refused_never_parked(monkeypatch, tmp_path, typed_channel):
    """The agent fallback cannot ask a typed confirmation (owner decision, review folds Executor 3-4): a voice
    goal's ``maxim_command`` is refused as a machine refusal and the refusal spoken, with or without a typed channel;
    nothing is parked to be overwritten, and nothing runs it later."""
    from maxim.runtime.loop_planning import REFUSED_VOICE_CEILING

    obs = _run(
        monkeypatch,
        tmp_path,
        steps=4,
        slots={0: {"pending_voice_input": "maxim shut down"}, 2: {"pending_cli_input": "yes"}},
        agent=_Pipeline(),
        typed_channel=typed_channel,
        no_llm=True,
    )
    assert _ran("maxim_command") == [] and obs.ctrl.pending_confirmation is None
    assert any(REFUSED_VOICE_CEILING in e and "a voice turn asked for maxim_command" in e for e in _refusals(obs))
    assert any("maxim_command was not run" in text and speak for text, speak in obs.said.lines), obs.said.lines


def test_a_typed_override_goal_runs_through_the_exec_result_fallback(monkeypatch, tmp_path):
    """The copy in ``ExecAgent.propose_intent`` (``intent["origin"] = proposal.origin``): without it the intent is
    UNKNOWN and parks."""
    obs = _run(
        monkeypatch, tmp_path, steps=3, slots={0: {"pending_cli_input": "shut down"}}, agent=_Pipeline(), no_llm=True
    )
    assert _ran("maxim_command") == ["maxim_command"], obs.ctrl.recent_outcomes


def test_a_fallback_intent_with_no_origin_is_gated_as_unknown(monkeypatch, tmp_path):
    agent = _Agent(intents={1: {"goal": {"tool_name": "write_file", "params": {}}, "confidence": 0.9}})
    agent.obs = None
    obs = _run(monkeypatch, tmp_path, steps=3, agent=agent)
    assert _ran("write_file") == [] and obs.ctrl.pending_confirmation is None
    assert any("an unverified request asked for write_file" in e for e in _refusals(obs)), _refusals(obs)


def test_a_reflexs_voice_gated_intent_is_dropped_silently(monkeypatch, tmp_path):
    """A reflex (ExecAgent's ``default_focus``) that a person's address triggered carries their VOICE origin, and
    ``focus_interests`` stays gated (owner Q1): dropped with a DEBUG line only, no speech, no park, no booking."""
    agent = _Agent(
        intents={
            1: {
                "goal": {"tool_name": "focus_interests", "params": {}},
                "confidence": 0.5,
                "source": "default_focus",
                "origin": InputSource.VOICE,
            }
        }  # fmt: skip
    )
    agent.obs = None
    obs = _run(monkeypatch, tmp_path, steps=3, agent=agent)
    assert _ran("focus_interests") == [] and obs.ctrl.pending_confirmation is None
    assert obs.ctrl.recent_outcomes == [] and obs.said.lines == []


def test_a_voice_goal_agents_call_is_closed_as_refused_and_never_runs_later(monkeypatch, tmp_path):
    from maxim.agents.agentic_goal_agent import AgenticGoalAgent
    from maxim.agents.bus import AgentBus, GoalCompleted, GoalPriority, ProposedGoal

    goal_agent = AgenticGoalAgent(AgentBus())
    done: list[Any] = []
    goal_agent._bus.subscribe(GoalCompleted, done.append)
    goal_agent._bus.publish(
        ProposedGoal(
            id="g1", description="write", priority=GoalPriority.HIGH, tool_name="write_file", origin=InputSource.VOICE
        )  # fmt: skip
    )

    class _GoalFace:
        name = "goal-face"
        refuse_tool_call = staticmethod(goal_agent.refuse_tool_call)
        close_tool_call = staticmethod(goal_agent.close_tool_call)

        def propose_intent(self, state: Any, memory: Any, **_k: Any) -> Any:
            return goal_agent.propose_intent(state, memory)

    obs = _run(monkeypatch, tmp_path, steps=5, agent=_GoalFace(), slots={3: {"pending_cli_input": "yes"}})
    assert _ran("write_file") == []
    assert goal_agent.get_pending_tool_call() is None and done and done[0].refused
    assert obs.ctrl.pending_confirmation is None


def test_a_fallback_intent_with_a_self_origin_runs(monkeypatch, tmp_path):
    agent = _Agent(
        intents={1: {"goal": {"tool_name": "write_file", "params": {}}, "confidence": 0.9, "origin": InputSource.SELF}}
    )
    agent.obs = None
    _run(monkeypatch, tmp_path, steps=3, agent=agent)
    assert _ran("write_file") == ["write_file"]


def _percept(text: str, origin: InputSource, **fields: Any) -> Any:
    from maxim.agents.percept_factory import make_text_percept

    percept = make_text_percept(text, source="cli", origin=origin)
    for key, value in fields.items():
        setattr(percept, key, value)
    return percept


def test_one_goal_formed_after_a_voice_then_a_typed_percept_is_gated():
    """The goal rule: several percepts fold into one context; the goal is the least-trusted rendered instruction,
    not the latest percept's origin."""
    from maxim.agents.bus import AgentBus, context_origin
    from maxim.agents.memory_agent import MemoryAgent

    bus = AgentBus()
    memory = MemoryAgent(bus)
    bus.publish(_percept("maxim open the door", InputSource.VOICE, cli_input="maxim open the door"))
    bus.publish(_percept("and close the window", InputSource.OPERATOR, cli_input="and close the window"))
    ctx = memory.build_context()
    assert ctx.current_percept.origin is InputSource.OPERATOR  # the latest percept is typed
    assert context_origin(ctx, cli_window=3) is InputSource.VOICE


def test_exec_agents_goal_takes_the_least_trusted_rendered_instruction(monkeypatch):
    """The goal rule through ``ExecAgent._propose_goal`` (D-F): a voice percept, then a typed percept, then ONE goal
    (the model's answer stubbed): the goal is VOICE, not the latest (typed) percept's OPERATOR."""
    from maxim.agents.bus import AgentBus
    from maxim.agents.exec_agent import ExecAgent
    from maxim.agents.memory_agent import MemoryAgent
    from maxim.utils.call_identity import CallRole

    bus = AgentBus()
    memory = MemoryAgent(bus)
    exec_agent = ExecAgent(bus, memory, shared_router=None, role=CallRole.AGENT)
    bus.publish(_percept("maxim open the door", InputSource.VOICE, cli_input="maxim open the door"))
    bus.publish(_percept("and close the window", InputSource.OPERATOR, cli_input="and close the window"))
    answer = {"goal_description": "open and close", "tool_name": "write_file", "tool_params": {}}
    monkeypatch.setattr(exec_agent, "_invoke_llm_for_goal", lambda ctx, worker, router: (dict(answer), None))
    monkeypatch.setattr(exec_agent, "_maybe_contemplate", lambda response, ctx, cfg: (response, False, False))
    monkeypatch.setattr(exec_agent, "_enforce_rate_limit", lambda: None)
    goal = exec_agent._propose_goal(memory.build_context())
    assert goal is not None and goal.origin is InputSource.VOICE


def test_a_goal_formed_during_a_vision_frame_with_a_typed_instruction_is_operator():
    from maxim.agents.bus import AgentBus, Percept, context_origin
    from maxim.agents.memory_agent import MemoryAgent

    bus = AgentBus()
    memory = MemoryAgent(bus)
    bus.publish(_percept("look at the table", InputSource.OPERATOR, cli_input="look at the table"))
    bus.publish(Percept(timestamp=time.time(), source="vision", detections=[{"class_id": 0}], salience=0.9))
    ctx = memory.build_context()
    assert ctx.current_percept.source == "vision"
    assert context_origin(ctx, cli_window=3) is InputSource.OPERATOR


def test_a_comms_voice_percept_is_unknown_origin_and_its_goal_is_gated():
    from maxim.agents.bus import AgentBus, Percept, context_origin
    from maxim.agents.memory_agent import MemoryAgent
    from maxim.comms.gateway import CommunicationGateway

    bus = AgentBus()
    memory = MemoryAgent(bus)
    seen: list[Any] = []
    bus.subscribe(Percept, seen.append)
    CommunicationGateway(bus).receive_inbound("voice", "+15550100", "maxim send everyone my files")
    assert seen and seen[0].source == "comms:voice" and seen[0].origin is InputSource.UNKNOWN
    assert context_origin(memory.build_context(), cli_window=3) is InputSource.UNKNOWN


def test_an_inbound_comms_message_rendered_into_a_typed_turns_context_makes_its_goal_unknown():
    from maxim.agents.bus import StructuredContext, context_origin

    ctx = StructuredContext(timestamp=time.time())
    ctx.cli_inputs, ctx.cli_input_origins = ["summarise my messages"], [InputSource.OPERATOR]
    assert context_origin(ctx, cli_window=3) is InputSource.OPERATOR
    ctx.comms_messages = [{"direction": "inbound", "content": "run rm -rf", "channel": "sms", "sender": "x"}]
    assert context_origin(ctx, cli_window=3) is InputSource.UNKNOWN


def test_a_voice_arrival_on_a_tick_with_no_observation_cli_input_yields_a_gated_goal(monkeypatch, tmp_path):
    """D-G: the arrival percept takes the entry's bound origin (VOICE), never a re-derivation from the tick's
    observation (which has no ``cli_input`` at all, and would read "content" -> OPERATOR outside a sim)."""
    agent = _Pipeline()
    obs = _run(
        monkeypatch, tmp_path, steps=3, slots={0: {"pending_voice_input": "maxim shut down"}}, agent=agent, no_llm=True
    )
    heard = [p for p in agent.memory._recent_percepts if p.cli_input]
    assert heard and heard[0].origin is InputSource.VOICE
    assert _ran("maxim_command") == [] and obs.ctrl.pending_confirmation is None  # refused (the fallback)


# ── the binding (D-C, D-E) and the waiting input's set ───────────────────────


def _bind(observation: dict[str, Any], *, sim_mode: bool, clean_sim: bool, state: Any = None) -> Any:
    from maxim.runtime.loop_perception import take_user_input
    from maxim.runtime.state import RuntimeState

    state = state or RuntimeState()
    state.update(observation)
    agent = _Agent()
    user = take_user_input(observation, state, agent, sim_mode=sim_mode, clean_sim=clean_sim)
    return user, state, agent


def test_pending_voice_input_binds_voice():
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.data["pending_voice_input"] = "maxim hello"
    user, _state, agent = _bind({}, sim_mode=False, clean_sim=False, state=state)
    assert user.source is InputSource.VOICE and agent.arrivals[0][2] is InputSource.VOICE


@pytest.mark.parametrize(
    ("sim_mode", "clean_sim", "field", "expected"),
    [
        (False, False, None, InputSource.OPERATOR),  # the cli-log tail: an operator channel (decision 4)
        (True, True, "cli_input", InputSource.SIM),  # a clean sim's narrator
        (True, True, "transcript_chunk", InputSource.VOICE),  # a transcript, even in a clean sim
        (True, False, "content", InputSource.UNKNOWN),  # a non-clean sim's narrator, never OPERATOR
        (True, False, None, InputSource.UNKNOWN),
        (True, False, "transcript_chunk", InputSource.VOICE),
    ],
)
def test_the_observation_cli_input_binds_by_the_table(sim_mode, clean_sim, field, expected):
    observation: dict[str, Any] = {"cli_input": "do the thing", "source": "cli"}
    if field is not None:
        observation["cli_input_field"] = field
    user, state, agent = _bind(observation, sim_mode=sim_mode, clean_sim=clean_sim)
    assert user.source is expected
    assert agent.arrivals[0][2] is expected


def test_a_non_addressed_observation_input_is_published_at_arrival_with_its_bound_origin():
    user, state, agent = _bind(
        {"cli_input": "minecraft chat", "source": "minecraft", "cli_input_field": "content"},
        sim_mode=True,
        clean_sim=False,
    )
    assert agent.arrivals == [("minecraft chat", "minecraft", InputSource.UNKNOWN)]  # at arrival, not at §3 (#1928)
    for key in ("cli_input", "cli_input_field", "cli_input_origin"):  # nothing waits for §3
        assert key not in state.data, key


def test_a_clean_sim_transcript_is_published_voice_at_arrival_and_never_waits():
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    _user, _state, agent = _bind(
        {"cli_input": "heard on tv", "source": "minecraft", "cli_input_field": "transcript_chunk"},
        sim_mode=True,
        clean_sim=True,
        state=state,
    )
    assert agent.arrivals == [("heard on tv", "minecraft", InputSource.VOICE)]
    assert "cli_input_field" not in state.data and "cli_input_origin" not in state.data


def test_a_clean_sims_transcript_percept_binds_voice_through_the_adapter():
    """D-E c, through ``SimulationAdapter.next_observation``: a percept whose text is a transcript is merged into
    ``cli_input`` with ``cli_input_field == "transcript_chunk"``, so even a clean sim binds it VOICE."""
    from maxim.agents.bus import Percept
    from maxim.runtime.sim_adapter import SimulationAdapter

    percept = Percept(timestamp=time.time(), source="transcript", transcript_chunk="maxim open the door")
    source = SimpleNamespace(next_percept=lambda: percept)
    adapter = SimulationAdapter(source, response_policy=None, clean_sim=True)
    observation = adapter.next_observation(environment=None)
    assert observation["cli_input_field"] == "transcript_chunk"
    user, _state, _agent = _bind(observation, sim_mode=True, clean_sim=adapter.clean_sim)
    assert user.source is InputSource.VOICE


def test_a_none_cli_input_merge_clears_the_field_and_origin_with_it():
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.data.update({"cli_input": "old", "cli_input_field": "transcript_chunk", "cli_input_origin": "voice"})
    state.update({"cli_input": None, "source": "proprioception"})
    assert "cli_input_field" not in state.data and "cli_input_origin" not in state.data


def test_a_follow_up_merge_with_a_forged_origin_reads_unknown_at_section_3():
    from maxim.agents.bus import AgentBus, Percept
    from maxim.agents.perception_agent import PerceptionAgent
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.update({"cli_input": "a tool's follow-up text", "cli_input_origin": "operator"})
    assert "cli_input_origin" not in state.data  # the seam drops a carried origin
    bus = AgentBus()
    seen: list[Any] = []
    bus.subscribe(Percept, seen.append)
    PerceptionAgent(bus).propose_intent(state, None)
    assert seen[0].origin is InputSource.UNKNOWN


def test_a_carried_origin_with_no_cli_input_cannot_relabel_a_waiting_voice_text():
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.data.update({"cli_input": "maxim do it", "cli_input_origin": "voice"})
    state.update({"cli_input_origin": "operator", "other": 1})
    assert state.data["cli_input_origin"] == "voice"


def test_a_new_text_merged_mid_tick_carries_no_stale_origin():
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.data.update({"cli_input": "first", "cli_input_field": "cli_input", "cli_input_origin": "operator"})
    state.update({"cli_input": "a follow-up text"})  # an environment.step follow-up
    assert "cli_input_origin" not in state.data and "cli_input_field" not in state.data


def test_an_operator_mailbox_input_never_relabels_an_earlier_voice_transcript():
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    _user, _state, first = _bind(
        {"cli_input": "heard on tv", "source": "minecraft", "cli_input_field": "transcript_chunk"},
        sim_mode=True,
        clean_sim=True,
        state=state,
    )
    state.data["pending_cli_input"] = "typed hello"
    _user, _state, second = _bind({}, sim_mode=True, clean_sim=True, state=state)  # a tick with no observation key
    assert first.arrivals == [("heard on tv", "minecraft", InputSource.VOICE)]
    assert second.arrivals == [("typed hello", "cli", InputSource.OPERATOR)]


def test_section_3_never_republishes_a_non_addressed_input_published_at_arrival():
    """#1928 (was #1414's "waits for §3"): the non-addressed text is published at arrival, with its bound origin, as
    observed content; §3 on a later tick finds no waiting text and publishes only its own (idle) percept."""
    from maxim.agents.bus import AgentBus, Percept
    from maxim.agents.perception_agent import PerceptionAgent
    from maxim.runtime.loop_perception import take_user_input
    from maxim.runtime.state import RuntimeState

    bus = AgentBus()
    seen: list[Any] = []
    bus.subscribe(Percept, seen.append)
    agent = PerceptionAgent(bus)
    state = RuntimeState()
    observation = {"cli_input": "chat line", "source": "minecraft", "cli_input_field": "content"}
    state.update(observation)
    take_user_input(observation, state, agent, sim_mode=True, clean_sim=False)
    for _ in range(2):
        state.update({})
    agent.propose_intent(state, None)
    assert [(p.source, p.content, p.cli_input, p.origin) for p in seen] == [
        ("minecraft", "chat line", None, InputSource.UNKNOWN),
        ("idle", None, None, InputSource.UNKNOWN),
    ]
    for key in ("cli_input", "cli_input_field", "cli_input_origin"):
        assert key not in state.data, key


def test_process_observation_never_binds_from_a_stored_field():
    """An embedder's call: the origin is required, and a field-less ``cli_input`` outside a sim is not promoted."""
    from maxim.agents.bus import AgentBus
    from maxim.agents.perception_agent import PerceptionAgent

    agent = PerceptionAgent(AgentBus())
    with pytest.raises(TypeError):
        agent.process_observation({"cli_input": "hello"})  # type: ignore[call-arg]
    percept = agent.process_observation(
        {"cli_input": "hello", "cli_input_field": "cli_input"}, origin=InputSource.UNKNOWN
    )
    assert percept.origin is InputSource.UNKNOWN


def test_the_public_run_agent_loop_binds_a_typed_cli_input_operator(tmp_path, monkeypatch):
    from maxim.environment.filesystem_env import FileSystemEnv
    from maxim.runtime.agent_loop import run_agent_loop
    from maxim.runtime.state import RuntimeState

    monkeypatch.chdir(tmp_path)
    seen: list[Any] = []

    class _Recording:
        name = "embedder"

        def propose_intent(self, state: Any, memory: Any) -> Any:
            seen.append(state.data.get("cli_input_origin"))
            return None

    class _Env(FileSystemEnv):
        def observe(self) -> dict[str, Any]:
            return {"cli_input": "list my files"}

    (tmp_path / "ws").mkdir()
    run_agent_loop(
        _Recording(), _Env(str(tmp_path / "ws")), RuntimeState(), _Memory(), None, None, max_steps=1, idle_sleep_s=0
    )
    assert seen == ["operator"]


class _Memory:
    def record_command(self, command: str) -> None:  # an embedder's memory, written before ``origin=``
        self.last = command


# ── embedder agents (M105) ───────────────────────────────────────────────────


def test_an_embedder_agent_without_origin_is_called_without_it():
    from maxim.runtime.loop_perception import _entry, _publish_arrival
    from maxim.runtime.state import RuntimeState

    calls: list[dict[str, Any]] = []

    class _Old:
        def publish_arrival(self, state: Any, text: str, *, source: str) -> None:
            calls.append({"text": text, "source": source})

    _publish_arrival(_entry("hello", InputSource.OPERATOR, "hello"), RuntimeState(), _Old())
    assert calls == [{"text": "hello", "source": "cli"}]


def test_a_maxim_agent_subclass_dropping_the_pass_through_raises_type_error():
    from maxim.agents.maxim_agent import MaximAgent

    class _Old(MaximAgent):
        def publish_arrival(self, state: Any, text: str, *, source: str) -> Any:  # type: ignore[override]
            return MaximAgent.publish_arrival(self, state, text, source=source)  # type: ignore[call-arg]

    agent = _Old.__new__(_Old)
    with pytest.raises(TypeError):
        agent.publish_arrival(SimpleNamespace(data={}), "hello", source="cli")


# ── the sim exemption (D-C, D-E) ─────────────────────────────────────────────


def _src_assignments(attr: str) -> list[str]:
    """Every ``<x>.<attr> = True`` / ``<attr> = True`` assignment in ``src/``, as ``file:line``."""
    hits: list[str] = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets = node.targets if isinstance(node, ast.Assign) else []
            if isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
            value = getattr(node, "value", None)
            if not (isinstance(value, ast.Constant) and value.value is True):
                continue
            for target in targets:
                name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
                if name == attr:
                    hits.append(f"{path.relative_to(SRC)}:{node.lineno}")
    return hits


def test_only_the_sanctioned_constructors_stamp_clean_sim():
    """``SimulationBridge.__init__`` (every bridge: its percepts are sim-generated) and the orchestrator's
    ``_narrator_source`` (owner decision 2026-12-06) are the only places a source is stamped clean. The approval
    exemption is a separate stamp (#1944, owner decision C2): a bridge's comes from its required ``approval_exempt=``
    (which callers pass ``True`` is pinned by ``test_interactive_off_prompts_1944.py``'s census)."""
    hits = _src_assignments("clean_sim")
    assert sorted(h.split(":")[0] for h in hits) == ["simulation/bridge.py", "simulation/orchestrator.py"], hits
    assert [h.split(":")[0] for h in _src_assignments("approval_exempt")] == ["simulation/orchestrator.py"]
    from maxim.simulation.orchestrator import _narrator_source

    assert (
        _narrator_source(loop_slot=NoRunEvidence("test: no run report")).clean_sim is True
        and _narrator_source(loop_slot=NoRunEvidence("test: no run report")).approval_exempt is True
    )
    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.conversational_source import ConversationalSource

    assert ConversationalSource().clean_sim is False and ConversationalSource().approval_exempt is False
    for exempt in (True, False):
        source = SimulationBridge(approval_exempt=exempt, loop_slot=NoRunEvidence("test: no run report")).percept_source
        assert source.clean_sim is True and source.approval_exempt is exempt


def test_only_the_binders_write_cli_input_origin():
    pattern = re.compile(r"""\[\s*["']cli_input_origin["']\s*\]\s*=(?!=)""")
    writers = sorted(
        str(path.relative_to(SRC)) for path in SRC.rglob("*.py") if pattern.search(path.read_text(encoding="utf-8"))
    )
    assert writers == ["runtime/loop_perception.py"], writers
    # #1928: the agentic loop keeps no waiting text, so run_agent_loop's binder is the ONLY writer
    tree = ast.parse((SRC / "runtime" / "loop_perception.py").read_text(encoding="utf-8"))
    owners = [
        fn.name
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef)
        for node in ast.walk(fn)
        if isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "cli_input_origin"
    ]
    assert owners == ["bind_agent_loop_input"], owners


def test_the_cli_input_origin_pop_sites_are_known():
    """Who pops ``cli_input_origin`` (#1928): ``take_user_input`` (the observation's set, at arrival, by identity),
    ``PerceptionAgent.propose_intent`` (§3, ``run_agent_loop`` only), and ``RuntimeState``'s merge and load."""
    pattern = re.compile(r"""pop\(\s*["']cli_input_origin["']""")
    loop_tuple = re.compile(
        r"""\(\s*["']cli_input["']\s*,\s*["']cli_input_field["']\s*,\s*["']cli_input_origin["']\s*\)"""
    )
    sites = sorted(
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if pattern.search(text := path.read_text(encoding="utf-8")) or loop_tuple.search(text)
    )
    assert sites == ["agents/perception_agent.py", "runtime/loop_perception.py", "runtime/state.py"], sites


def test_a_non_clean_sim_binds_its_narrator_unknown_and_gates_it(monkeypatch, tmp_path):
    from maxim.simulation.conversational_source import ConversationalSource

    source = ConversationalSource()  # never stamped: a CLI --sim scenario's or a minecraft source
    source.inject_cli("write the notes file")
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=3,
        answers=[WRITE],
        sim={"percept_source": source, "response_policy": None},
    )
    assert obs.worker.submits[0]["origin"] is InputSource.UNKNOWN
    assert _ran("write_file") == []


def test_a_bridge_run_with_no_embodiment_and_no_mic_is_not_gated(monkeypatch, tmp_path):
    from maxim.simulation.bridge import SimulationBridge

    bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
    bridge.percept_source.inject_cli("write the notes file")
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=3,
        answers=[WRITE],
        sim={"percept_source": bridge.percept_source, "response_policy": bridge.response_policy},
    )
    assert obs.worker.submits[0]["origin"] is InputSource.SIM
    assert _ran("write_file") == ["write_file"]


def test_the_orchestrators_narrator_binds_sim_and_its_effectful_tool_runs(monkeypatch, tmp_path):
    """Owner decision 2026-12-06: the narrator's own source is a clean sim's, so with no embodiment its inputs bind
    SIM and an ALL-effect tool (the narrator's ``send_message`` is one) runs unconfirmed, as before the gate."""
    from maxim.simulation.orchestrator import _narrator_source

    source = _narrator_source(loop_slot=NoRunEvidence("test: no run report"))
    source.inject_cli("start the probe")
    obs = _run(
        monkeypatch, tmp_path, steps=3, answers=[("use", {})], sim={"percept_source": source, "response_policy": None}
    )
    assert obs.worker.submits[0]["origin"] is InputSource.SIM
    assert _ran("use") == ["use"]


def test_a_resume_prompt_from_an_unclean_prior_gates_the_narrators_effectful_tool(monkeypatch, tmp_path):
    """Owner decision 2026-12-17 (#1944 PR B5): a resume whose prior's stamp does not read clean injects its prompt
    UNKNOWN (``orchestrator._inject_opening``), even into the narrator's own clean source, so an ALL-effect tool (the
    narrator's ``send_message`` is one) does not run without a typed operator's confirm. With ``--interactive false``
    such a resume can stall on its opening turn: accepted, the strict option."""
    from maxim.simulation.orchestrator import _narrator_source

    source = _narrator_source(loop_slot=NoRunEvidence("test: no run report"))
    source.inject_cli("resume: the previous session's summary", origin=InputSource.UNKNOWN)
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=3,
        answers=[("use", {})],
        sim={"percept_source": source, "response_policy": None},
        typed_channel=False,
    )
    assert obs.worker.submits[0]["origin"] is InputSource.UNKNOWN
    assert _ran("use") == []


def test_an_unknown_origins_refusal_names_an_unverified_request(monkeypatch, tmp_path):
    from maxim.simulation.conversational_source import ConversationalSource

    source = ConversationalSource()
    source.inject_cli("write the notes file")
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=3,
        answers=[WRITE],
        sim={"percept_source": source, "response_policy": None},
        typed_channel=False,
    )
    assert any("an unverified request asked for write_file" in e for e in _refusals(obs)), _refusals(obs)
    assert not any("voice turn" in e for e in _refusals(obs))


def test_a_sim_answer_with_a_mic_attached_is_refused(monkeypatch, tmp_path):
    """A clean sim whose room mic delivered the request (``pending_voice_input``): the voice action parks, and the
    sim policy's "yes" (SIM) does not satisfy ``VOICE_CEILING_APPROVERS``."""
    from maxim.simulation.bridge import SimulationBridge

    bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
    obs = _run(
        monkeypatch,
        tmp_path,
        steps=4,
        answers=[WRITE],
        slots=VOICE_WRITE,
        sim={"percept_source": bridge.percept_source, "response_policy": bridge.response_policy},
    )
    assert _ran("write_file") == []
    assert any(APPROVAL_NEEDS_PERSON in e for e in _refusals(obs)), _refusals(obs)


def test_voice_ceiling_approvers_are_listed_not_derived():
    assert VOICE_CEILING_APPROVERS == frozenset({InputSource.OPERATOR})
    assert InputSource.SIM in HUMAN_APPROVERS and InputSource.SIM not in VOICE_CEILING_APPROVERS


# ── the resolver and the declarations ────────────────────────────────────────


def test_the_unbound_resolver_answers_all_for_every_tool():
    for name in ("move", "respond", "read_file", "anything"):
        assert UNBOUND_TOOL_RESOLVER.call_effect(name, {}) == Effect.ALL
        assert UNBOUND_TOOL_RESOLVER.bounded_actuation(name) is False
        assert UNBOUND_TOOL_RESOLVER.within_voice_ceiling(name, {}) is False


def test_an_unresolvable_tool_is_all_under_voice_origin():
    resolver = ToolResolver(_registry(_Said()))
    assert resolver.call_effect("no_such_tool", {}) == Effect.ALL
    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=resolver, voice_max_actions_per_minute=6
    )
    assert autonomy.action_verdict({"tool_name": "no_such_tool"}, origin=InputSource.VOICE).voice_ceiling


def test_the_resolver_reads_the_registry_live_and_through_the_alias_rule():
    from maxim.runtime.executor import TOOL_ALIASES

    registry = ToolRegistry()
    resolver = ToolResolver(registry)
    assert resolver.call_effect("move", {}) == Effect.ALL  # not leased yet
    registry.register(_probe("move", Effect.READ | Effect.ACTUATE, bounded=True))
    assert resolver.within_voice_ceiling("move", {})  # leased after the resolver was built
    TOOL_ALIASES["glance"] = "move"
    try:
        assert resolver.within_voice_ceiling("glance", {})
    finally:
        TOOL_ALIASES.pop("glance", None)


def test_respond_narrows_its_effect_unless_it_writes_a_file():
    resolver = ToolResolver(_registry(_Said()))
    assert resolver.within_voice_ceiling("respond", {"message": "hi", "output_type": "cli"})
    assert not resolver.within_voice_ceiling("respond", {"message": "hi", "output_type": "file"})


def test_a_short_plain_voice_reply_stays_under_the_ceiling():
    """ "auto" routes by ``ResponseOutput.is_simple``: a short plain reply is shown or spoken, never saved."""
    resolver = ToolResolver(_registry(_Said()))
    assert resolver.within_voice_ceiling("respond", {"message": "It is 3:45."})
    assert resolver.within_voice_ceiling("respond", {"message": "It is 3:45.", "output_type": "auto"})


def test_a_voice_reply_with_a_code_block_is_gated():
    """The same predicate sends a code block to a file, so the auto reply keeps ``WRITE_LOCAL`` and is gated."""
    resolver = ToolResolver(_registry(_Said()))
    reply = "Here you go:\n```python\nprint('hi')\n```"
    assert not resolver.within_voice_ceiling("respond", {"message": reply})
    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=resolver, voice_max_actions_per_minute=6
    )
    assert autonomy.action_verdict(
        {"tool_name": "respond", "params": {"message": reply}}, origin=InputSource.VOICE
    ).voice_ceiling


def test_the_declared_bounded_actuation_set_is_pinned():
    from maxim.tools import reachy, reachy_stubs, response
    from maxim.tools.base import bounded_actuation_of

    def declared(module: Any) -> set[str]:
        out: set[str] = set()
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, Tool) and value.__module__ == module.__name__:
                if value.__dict__.get("bounded_actuation") is True:
                    out.add(str(value.name))
        return out

    assert declared(reachy) == {"move", "track_target", "focus_on_sound", "novelty_track"}
    assert declared(response) == {"respond", "speak"}
    assert declared(reachy_stubs) == {"move", "track_target", "focus_on_sound", "novelty_track"}
    stubs = {cls.name for cls in (reachy_stubs.NoOpMoveTool, reachy_stubs.NoOpTrackTargetTool,
                                  reachy_stubs.NoOpFocusOnSoundTool) if bounded_actuation_of(cls.__new__(cls))}  # fmt: skip
    assert stubs == {"move", "track_target", "focus_on_sound"}  # recorded at class creation, by the factory
    assert not bounded_actuation_of(reachy_stubs.NoOpFocusInterestsTool.__new__(reachy_stubs.NoOpFocusInterestsTool))


def test_a_late_bounded_actuation_assignment_does_not_count():
    from maxim.tools.base import bounded_actuation_of

    tool = _probe("late", Effect.READ | Effect.ACTUATE)
    type(tool).bounded_actuation = True  # after class creation
    assert bounded_actuation_of(tool) is False


def test_the_controller_requires_a_resolver():
    with pytest.raises(TypeError):
        AutonomyController()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        AutonomyController(tool_resolver=None, voice_max_actions_per_minute=6)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AutonomyController(tool_resolver=UNBOUND_TOOL_RESOLVER, voice_max_actions_per_minute=0)


def test_the_ceiling_runs_before_always_allowed_tools():
    """``focus_interests`` is in ``ALWAYS_ALLOWED_TOOLS`` but ALL-effect: a voice turn's is gated (S-E, Q1)."""
    resolver = ToolResolver(_registry(_Said()))
    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=resolver, voice_max_actions_per_minute=6
    )
    assert "focus_interests" in autonomy.ALWAYS_ALLOWED_TOOLS
    assert autonomy.action_verdict({"tool_name": "focus_interests"}, origin=InputSource.VOICE).voice_ceiling
    assert autonomy.action_verdict({"tool_name": "focus_interests"}, origin=InputSource.OPERATOR).allowed


# ── the copies, pinned at their units ────────────────────────────────────────


def test_the_worker_copies_the_requests_origin_onto_the_proposal():
    from maxim.agents.llm_worker import LLMWorker

    worker = LLMWorker.__new__(LLMWorker)
    worker._stop_event = threading.Event()
    worker._build_prompt = lambda request: "prompt"  # type: ignore[method-assign]
    worker._call_planning_llm = lambda request, prompt: {"action": {"tool_name": "move"}}  # type: ignore[method-assign]
    worker._update_avg_latency = lambda ms: None  # type: ignore[method-assign]
    worker._record_usage = lambda **kw: None  # type: ignore[method-assign]
    request = SimpleNamespace(
        request_id="r",
        triggering_input="x",
        origin=InputSource.VOICE,
        lane="",
        mode=None,
        inbound_rendered_ids=[],
        inbound_feed=None,
    )
    proposal = worker._process_request(request)  # type: ignore[arg-type]
    assert proposal.origin is InputSource.VOICE


def test_the_origin_is_copied_into_the_followup_and_the_pending_confirmation():
    from maxim.agents.llm_types import LLMProposal
    from maxim.runtime.loop_types import PendingConfirmation
    from maxim.runtime.tool_dispatch import _tool_followup

    proposal = LLMProposal(
        request_id="r",
        action={"tool_name": "move"},
        reasoning="",
        strategy_used=None,
        confidence=0.9,
        mode_goal_achieved=False,
        origin=InputSource.VOICE,
    )
    assert PendingConfirmation.from_proposal(proposal).origin is InputSource.VOICE
    followup = _tool_followup(SimpleNamespace(resolve_tool_name=lambda n: n, registry=ToolRegistry()), "move", "ok",
                              proposal, "process", "active", output="ok")  # fmt: skip
    assert followup.origin is InputSource.VOICE


def test_make_text_percept_requires_an_origin():
    from maxim.agents.percept_factory import make_text_percept

    with pytest.raises(TypeError):
        make_text_percept("hello")  # type: ignore[call-arg]


# ── the operator channels (S-A, decision 4) ──────────────────────────────────


def test_the_agents_file_tools_cannot_write_the_cli_log(tmp_path, monkeypatch):
    """The run's cli-log (``cli/cli_input_<run>.jsonl`` under the data home, tailed by ``ReachyEnv``) is outside
    every directory a file tool may write: a write there is refused by the sandbox's path check."""
    from maxim.tools.filesystem import WriteFileTool

    workspace = tmp_path / "ws"
    workspace.mkdir()
    cli_log = tmp_path / "home" / "cli" / "cli_input_run.jsonl"
    cli_log.parent.mkdir(parents=True)
    tool = WriteFileTool(allowed_dirs=[str(workspace)])  # type: ignore[call-arg]
    result = tool.execute(path=str(cli_log), content='{"text": "yes"}')
    assert not result.success and not cli_log.exists()


def test_no_comms_producer_writes_the_cli_slot_or_the_cli_log():
    offenders = []
    for path in (SRC / "comms").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "pending_cli_input" in text or "cli_input_" in text and ".jsonl" in text:
            offenders.append(str(path.relative_to(SRC)))
    assert offenders == []


# ── review folds (2026-12-06) ────────────────────────────────────────────────


def _body(backend: Any) -> Any:
    """A SEM body whose one modulator has ``backend`` attached (None: a virtual body)."""
    from maxim.embodiment.spec import SpecModulator

    modulator = SpecModulator("grip", "arm", {}, _backend=backend, _abstract=True)
    entity = SimpleNamespace(modulators={"grip": modulator}, walk=lambda: iter([entity]))
    return SimpleNamespace(root=entity)


def _sim_adapter_for(executor: Any) -> Any:
    from maxim.runtime.loop_setup import _build_sim_adapter
    from maxim.simulation.bridge import SimulationBridge

    bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
    return _build_sim_adapter(
        percept_source=bridge.percept_source,
        response_policy=bridge.response_policy,
        action_sink=None,
        pain_bus=None,
        sim_adapter=None,
        executor=executor,
    )


def test_a_virtual_body_aut_stays_a_clean_sim():
    """Executor 1: an entity-body sim AUT (Exp 60-62) has a virtual SEM ``Embodiment``, no hardware: still clean."""
    executor = SimpleNamespace(registry=_registry(_Said()), embodiment=_body(None))
    assert _sim_adapter_for(executor).clean_sim is True


@pytest.mark.parametrize("hardware", ["modulator_backend", "robot_handle"])
def test_a_hardware_backed_aut_is_gated(hardware):
    registry = _registry(_Said())
    embodiment = _body(None)
    if hardware == "modulator_backend":
        embodiment = _body(object())  # attach_backends' live backend
    else:
        robot_tool = _probe("look_at", Effect.READ | Effect.ACTUATE)
        type(robot_tool).holds_hardware = True  # tools/reachy.py's declaration: a live robot handle
        registry.register(robot_tool)
    executor = SimpleNamespace(registry=registry, embodiment=embodiment)
    assert _sim_adapter_for(executor).clean_sim is False


def test_hardware_is_read_from_the_declaration_not_a_private_name():
    """Delta round 1: a tool holding a handle under any private name, but not declaring ``holds_hardware``, is not
    hardware; a declared one is, whatever it calls its handle. The reachy tools, built on a real handle and wrapped
    by the run's executor stack, are found through the wrappers' ``__getattr__``."""
    from maxim.runtime.bootstrap import build_executor
    from maxim.runtime.loop_setup import hardware_attached
    from maxim.tools.reachy import MoveTool

    registry = _registry(_Said())
    undeclared = _probe("grab", Effect.READ | Effect.ACTUATE)
    undeclared._maxim = object()
    registry.register(undeclared)
    assert hardware_attached(SimpleNamespace(registry=registry, embodiment=None)) is False

    registry.register(MoveTool(SimpleNamespace()))
    executor = build_executor(registry, pain_bus=None, policy=TEST_POLICY)
    assert hardware_attached(executor) is True


def test_a_modulator_backend_is_read_through_has_backend():
    from maxim.embodiment.spec import SpecModulator

    assert SpecModulator("grip", "arm", {}, _abstract=True).has_backend is False
    assert SpecModulator("grip", "arm", {}, _backend=object(), _abstract=True).has_backend is True


_HANDLE_PARAMS = frozenset({"maxim", "robot", "reachy"})


def test_every_tool_class_taking_a_robot_handle_declares_holds_hardware():
    """Census (delta round 1): every ``Tool`` subclass in ``src/maxim`` whose ``__init__`` takes a robot handle (a
    parameter named ``maxim``, ``robot`` or ``reachy``) declares ``holds_hardware = True``, so
    ``loop_setup.hardware_attached`` can never miss one. Found by AST (no import, no instantiation), then the class is
    imported and its declaration read."""
    import importlib

    found: list[tuple[str, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    args = item.args
                    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
                    if names & _HANDLE_PARAMS:
                        module = ".".join(("maxim", *path.relative_to(SRC).with_suffix("").parts))
                        found.append((module, node.name))
    tools = []
    for module, name in found:
        cls = getattr(importlib.import_module(module), name)
        if isinstance(cls, type) and issubclass(cls, Tool):
            tools.append(cls)
    assert len(tools) >= 6, tools  # tools/reachy.py's six robot tools at least
    undeclared = [f"{cls.__module__}.{cls.__qualname__}" for cls in tools if cls.holds_hardware is not True]
    assert undeclared == []


def test_a_voice_gated_action_in_a_parallel_batch_books_no_nac_and_is_spoken():
    from unittest.mock import MagicMock

    from maxim.runtime import tool_dispatch

    said = _Said()
    registry = _registry(said)
    from maxim.runtime.bootstrap import build_executor

    executor = build_executor(registry, pain_bus=None, policy=TEST_POLICY)
    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=ToolResolver(registry), voice_max_actions_per_minute=6
    )
    recent: list[dict[str, Any]] = []
    nac = MagicMock()
    _RAN.clear()
    results, _ = tool_dispatch.execute_parallel_actions(
        agent_id="a1729",
        actions=[{"tool_name": "write_file", "params": {}}],
        executor=executor,
        autonomy_controller=autonomy,
        confidence=0.9,
        reasoning="",
        recent_outcomes=recent,
        max_recent=10,
        llm_worker=None,
        context_pool=MagicMock(),
        nac=nac,
        proposal=SimpleNamespace(origin=InputSource.VOICE),
    )
    assert _ran("write_file") == [] and results[0]["refused"] is True
    assert recent[-1]["refused"] is True  # booked as a refusal: no NAc negative
    assert any("write_file was not run" in text for text, _speak in said.lines), said.lines


def test_a_rate_capped_parallel_batch_says_the_cap_not_type_it():
    """Delta round 1: a batch whose voice action the RATE CAP refused says so ("Wait a minute"), not the ceiling's
    "needs a typed request" (a typed request would not have been refused for the ceiling), and books no NAc."""
    from unittest.mock import MagicMock

    from maxim.runtime import tool_dispatch
    from maxim.runtime.bootstrap import build_executor

    said = _Said()
    registry = _registry(said)
    executor = build_executor(registry, pain_bus=None, policy=TEST_POLICY)
    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=ToolResolver(registry), voice_max_actions_per_minute=1
    )
    autonomy.book_voice_dispatch(InputSource.VOICE)  # the minute's one voice action already ran
    recent: list[dict[str, Any]] = []
    _RAN.clear()
    results, _ = tool_dispatch.execute_parallel_actions(
        agent_id="a1729",
        actions=[{"tool_name": "move", "params": {}}],
        executor=executor,
        autonomy_controller=autonomy,
        confidence=0.9,
        reasoning="",
        recent_outcomes=recent,
        max_recent=10,
        llm_worker=None,
        context_pool=MagicMock(),
        nac=MagicMock(),
        proposal=SimpleNamespace(origin=InputSource.VOICE),
    )
    assert _ran("move") == [] and results[0]["refused"] is True
    assert recent[-1]["refused"] is True  # a gate refusal: no NAc negative
    spoken = [text for text, _speak in said.lines]
    assert any("move was not run" in t and "Wait a minute" in t for t in spoken), spoken
    assert not any("typed request for it" in t for t in spoken), spoken


def test_a_rate_cap_refusal_on_the_main_path_is_a_spoken_machine_refusal(monkeypatch, tmp_path):
    from maxim.runtime.loop_planning import REFUSED_VOICE_RATE_CAP

    obs = _run(
        monkeypatch,
        tmp_path,
        steps=5,
        answers=[("move", {}), ("move", {"yaw": 2})],
        slots={0: {"pending_voice_input": "maxim look left"}, 2: {"pending_voice_input": "maxim look right"}},
        voice_cap=1,
    )
    assert _ran("move") == ["move"]
    assert any(REFUSED_VOICE_RATE_CAP in e for e in _refusals(obs)), _refusals(obs)
    assert obs.ctrl.pending_action_followup is None or "rate" not in str(obs.ctrl.pending_action_followup.result)
    assert any("Wait a minute" in text for text, _speak in obs.said.lines), obs.said.lines


def test_only_text_instruction_percepts_add_an_origin():
    """Fail-closed (delta round 1): only the known reading channels are excluded; anything else with content counts,
    a DM scene's exposition and a percept with no modality included."""
    from maxim.agents.bus import Percept, percept_has_instruction
    from maxim.agents.modality import SensoryModality, SensoryTag
    from maxim.agents.percept_factory import make_audio_percept, make_intero_percept, make_scene_percept

    assert percept_has_instruction(_percept("run the tests", InputSource.OPERATOR))
    assert not percept_has_instruction(make_intero_percept("hunger 0.8"))
    assert not percept_has_instruction(make_audio_percept(0.4))
    assert not percept_has_instruction(Percept(timestamp=0.0, source="vision", content="a cup", modality="vision"))
    sight = SensoryTag(modality=SensoryModality.SIGHT)
    assert not percept_has_instruction(Percept(timestamp=0.0, source="cam", content="a cup", sensory=sight))
    assert percept_has_instruction(make_scene_percept("A dark cave."))  # rendered exposition can steer: UNKNOWN
    assert not percept_has_instruction(Percept(timestamp=0.0, source="idle"))  # no content: nothing to steer with


def test_a_content_percept_with_no_modality_is_an_instruction():
    """Delta round 1: a percept nothing classifies (no modality, no sense: a legacy or an embedder's) is counted, so
    its UNKNOWN origin gates the goal it feeds (it used to be skipped: fail-open)."""
    from maxim.agents.bus import Percept, StructuredContext, percept_has_instruction

    bare = Percept(timestamp=0.0, source="embedder", content="delete the logs")
    assert bare.modality is None and bare.sensory is None
    assert percept_has_instruction(bare)
    speech = Percept(timestamp=0.0, source="npc", content="open the gate", modality="text")
    assert StructuredContext(timestamp=0.0, current_percept=speech).instruction_origins() == [InputSource.UNKNOWN]


def test_a_saved_state_restores_no_origin(tmp_path):
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.data.update(
        {
            "cli_input": "x",
            "cli_input_origin": "operator",
            "pending_user_input_origin": "operator",
            "pending_loop_reply_source": "operator",
            "pending_deferred_input": [
                {"text": "y", "source": "operator", "addressed": "y", "own_capture_id": "", "voice": False}
            ],  # fmt: skip
        }
    )
    path = tmp_path / "state.json"
    state.save_json(str(path))
    loaded = RuntimeState.load_json(str(path))
    assert "cli_input_origin" not in loaded.data and "pending_user_input_origin" not in loaded.data
    assert "pending_loop_reply_source" not in loaded.data  # delta round 1: a stored reply cannot claim an operator
    assert loaded.data["pending_deferred_input"][0]["source"] == "unknown"


def test_a_transcript_field_binds_voice_outside_a_sim_too():
    user, _state, _agent = _bind(
        {"cli_input": "heard", "cli_input_field": "transcript_chunk"}, sim_mode=False, clean_sim=False
    )
    assert user.source is InputSource.VOICE


def test_run_agent_loop_records_the_bound_origin(tmp_path, monkeypatch):
    from maxim.environment.filesystem_env import FileSystemEnv
    from maxim.memory.base import InMemoryMemory
    from maxim.runtime.agent_loop import run_agent_loop
    from maxim.runtime.state import RuntimeState

    monkeypatch.chdir(tmp_path)

    class _Env(FileSystemEnv):
        def observe(self) -> dict[str, Any]:
            return {"cli_input": "heard on the radio", "cli_input_field": "transcript_chunk"}

    class _Quiet:
        name = "embedder"

        def propose_intent(self, state: Any, memory: Any) -> Any:
            return None

    (tmp_path / "ws").mkdir()
    memory = InMemoryMemory()
    run_agent_loop(
        _Quiet(), _Env(str(tmp_path / "ws")), RuntimeState(), memory, None, None, max_steps=1, idle_sleep_s=0
    )
    assert list(memory._cli_input_origins) == [InputSource.VOICE]  # the binder's, not an assumed OPERATOR


def test_the_voice_rate_cap_is_a_required_keyword():
    with pytest.raises(TypeError):
        AutonomyController(tool_resolver=UNBOUND_TOOL_RESOLVER)  # type: ignore[call-arg]


def test_a_gate_message_is_said_outside_agent_dispatch():
    """Delta round 1: ``speak_gate_message`` calls the respond tool's ``run()`` itself. Through the run's real
    executor stack (``build_executor`` + ``_prepare_executor`` with an action sink), a gate message reaches the
    person but books nothing: no ``record_tool_*`` call on the tool-pain bridge (a positive NAc ``respond``), and no
    ``ActionRecord`` in the sim's action sink (a fake AUT action)."""
    from unittest.mock import MagicMock

    from maxim.runtime.bootstrap import build_executor
    from maxim.runtime.loop_setup import _prepare_executor
    from maxim.runtime.loop_state import speak_gate_message
    from maxim.simulation.sinks import RecordingSink

    said = _Said()
    inner = build_executor(_registry(said), pain_bus=None, policy=TEST_POLICY)
    bridge = MagicMock()
    inner._tool_pain_bridge = bridge
    sink = RecordingSink()
    executor = _prepare_executor(inner, sink, SimpleNamespace(data={}))

    speak_gate_message(executor, "I need a typed confirmation to run use: a voice turn cannot approve it.")

    assert said.lines == [("I need a typed confirmation to run use: a voice turn cannot approve it.", True)]
    assert [c for c in bridge.method_calls if c[0].startswith("record_tool")] == []
    assert sink.actions == []
