"""#1944 PR A: ``--interactive false`` never reads stdin for a prompt, a critical prompt nobody can answer refuses
outside a clean sim, and text a person types into a running sim (or console talk) binds OPERATOR.

Owner decisions 2026-12-11:

- D4: ``InteractiveMode.OFF`` gets ``NonInteractiveHandler`` (``sim_aut_build._select_aut_prompt_handler``,
  ``prompts.handler_for_interactive_mode``), never a handler that reads stdin.
- D4b: a critical prompt (``sim_logger._CRITICAL_CONTEXTS``) nobody can answer REFUSES unless the run is a clean sim:
  ``RequestInteractionTool(approval_exempt=)`` (required) and ``LoopController.gate_plan_approval``'s no-person path.
- Wording: a default nobody gave is "No one answered; the default was used: ...", never "User responded".
- Operator binding: ``operator_input``'s injections and console talk's chat bind OPERATOR on the loop's own path
  (``SimulationAdapter.next_observation`` -> ``loop_perception.take_user_input``).
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.simulation.run_evidence import NoRunEvidence
from maxim.interactive.prompts import (
    CallbackPromptHandler,
    NonInteractiveHandler,
    SimPromptHandler,
    handler_for_interactive_mode,
)
from maxim.simulation import sim_logger
from maxim.simulation.sim_logger import InteractiveMode
from maxim.tools.display import RequestInteractionTool
from maxim.utils.input_source import InputSource
from tests.unit._execute_learn_driver import run_once


@pytest.fixture(autouse=True)
def _restore_interactive_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sim_logger, "_interactive_mode", sim_logger.get_interactive_mode())


class _StdinThatMustNotBeRead:
    """A stdin whose every read fails the test (D4: OFF never reads stdin for a prompt)."""

    def __getattr__(self, name: str) -> Any:
        if name in ("isatty",):
            return lambda: True  # claims a TTY, so a handler that would read it is not steered away by a non-TTY
        raise AssertionError(f"stdin.{name} was touched under --interactive false")

    def __iter__(self) -> Any:
        raise AssertionError("stdin was iterated under --interactive false")


@pytest.fixture()
def no_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import sys

    monkeypatch.setattr(sys, "stdin", _StdinThatMustNotBeRead())

    def _no_input(*_a: Any, **_k: Any) -> str:
        raise AssertionError("input() was called under --interactive false")

    monkeypatch.setattr(builtins, "input", _no_input)


# ── D4: OFF selects NonInteractiveHandler and never reads stdin ─────────────────────────────────────


def test_off_selects_the_non_interactive_handler_and_never_reads_stdin(no_stdin: None) -> None:
    from maxim.simulation.sim_aut_build import _select_aut_prompt_handler

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    handler, sim_handler = _select_aut_prompt_handler(None, threading.Event())
    assert isinstance(handler, NonInteractiveHandler)
    assert sim_handler is None
    # The critical prompt is asked, of the non-interactive handler, in a clean sim: no stdin read, a default.
    out = RequestInteractionTool(prompt_handler=handler, approval_exempt=True).execute(
        question="Approve the plan?", options=["yes", "no"], critical=True
    )
    assert out.success is True
    assert out.output.startswith("No one answered; the default was used:")


def test_on_and_a_callers_handler_are_unchanged() -> None:
    from maxim.simulation.sim_aut_build import _select_aut_prompt_handler

    sim_logger.set_interactive_mode(InteractiveMode.ON)
    handler, sim_handler = _select_aut_prompt_handler(None, threading.Event())
    assert isinstance(handler, SimPromptHandler) and sim_handler is handler
    mine = CallbackPromptHandler(lambda request: "yes")
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    assert _select_aut_prompt_handler(mine, threading.Event()) == (mine, None)  # a caller's handler still wins


def test_auto_keeps_the_auto_handler() -> None:
    sim_logger.set_interactive_mode(InteractiveMode.AUTO)
    assert not isinstance(handler_for_interactive_mode(), NonInteractiveHandler)


def test_the_cli_handler_follows_the_same_rule(no_stdin: None) -> None:
    from maxim.cli import _cli_prompt_handler

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    assert isinstance(_cli_prompt_handler(), NonInteractiveHandler)


# ── D4b: a critical request nobody can answer refuses outside a clean sim ───────────────────────────


@pytest.mark.parametrize("handler", [NonInteractiveHandler(), None], ids=["non_interactive", "no_handler"])
@pytest.mark.parametrize(
    "extra",
    [{}, {"options": ["yes", "no"]}, {"options": ["no", "yes"], "default": "yes"}, {"default": "proceed"}],
    ids=["bare", "options", "default_yes", "freeform_default"],
)
def test_a_critical_request_refuses_outside_a_clean_sim(no_stdin: None, handler: Any, extra: dict) -> None:
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    out = RequestInteractionTool(prompt_handler=handler, approval_exempt=False).execute(
        question="Delete the backups?", critical=True, **extra
    )
    _assert_refused(out)


@pytest.mark.parametrize("handler", [NonInteractiveHandler(), None], ids=["non_interactive", "no_handler"])
def test_a_clean_sim_keeps_the_default_worded_as_nobodys(no_stdin: None, handler: Any) -> None:
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    out = RequestInteractionTool(prompt_handler=handler, approval_exempt=True).execute(
        question="Approve?", options=["yes", "no"], critical=True
    )
    assert out.success is True
    assert out.output == "No one answered; the default was used: (none)"  # NonInteractiveHandler's value: none
    assert "User responded" not in out.output
    assert out.metadata["was_prompted"] is False and out.metadata["was_default"] is True


def test_a_persons_handler_still_answers_under_off() -> None:
    """A caller-supplied handler (a person's UI) is someone to answer: it is asked, and its answer is the user's."""
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    asked: list[Any] = []
    handler = CallbackPromptHandler(lambda request: asked.append(request) or "approved")
    out = RequestInteractionTool(prompt_handler=handler, approval_exempt=False).execute(
        question="Approve?", critical=True
    )
    assert out.success is True and out.output == "User responded: approved"
    assert len(asked) == 1


def test_a_non_critical_request_under_off_is_still_disabled() -> None:
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    out = RequestInteractionTool(prompt_handler=None, approval_exempt=False).execute(question="Any thoughts?")
    assert out.success is True and out.metadata["reason"] == "interactive_mode_off"


def test_approval_exempt_is_a_required_keyword() -> None:
    from maxim.runtime.bootstrap import build_tool_registry

    with pytest.raises(TypeError):
        RequestInteractionTool()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        RequestInteractionTool(None, True)  # type: ignore[misc]  # keyword-only
    with pytest.raises(TypeError):
        build_tool_registry(internet_launch_enabled=False)  # type: ignore[call-arg]


def test_the_registry_threads_approval_exempt_to_the_tool() -> None:
    from maxim.runtime.bootstrap import build_tool_registry

    for clean in (True, False):
        tool = build_tool_registry(internet_launch_enabled=False, approval_exempt=clean).get("request_interaction")
        assert tool._approval_exempt is clean


# ── D4b: the plan gate's no-person path ─────────────────────────────────────────────────────────────

PLAN = "1. run the probe"


def _events(obs: Any, name: str) -> list[dict]:
    return [data for event, data in obs.events if event == name]


def test_a_plan_nobody_can_answer_is_refused_outside_a_clean_sim(monkeypatch, tmp_path) -> None:
    shown: list[str] = []
    monkeypatch.setattr(sim_logger, "display_status", lambda text: shown.append(str(text)))
    obs = run_once(monkeypatch, tmp_path, plan_text=PLAN, max_steps=10, level="planning", interactive=False)
    assert obs.executed == []
    [refused] = _events(obs, "plan_refused")
    assert refused["reason"] == "refused_no_person"
    assert any("no one was available to answer" in t for t in shown), shown
    assert obs.nac_observations == []  # a machine refusal books no NAc
    assert [a for a in obs.autonomy.get_audit_log() if a.action_type == "executed"] == []


def test_a_clean_sim_still_machine_approves_a_plan_nobody_answers(monkeypatch, tmp_path) -> None:
    obs = run_once(
        monkeypatch, tmp_path, plan_text=PLAN, max_steps=10, level="planning", interactive=False, approval_exempt=True
    )
    assert len(obs.executed) == 1
    assert _events(obs, "plan_refused") == []


def test_a_clean_sims_response_policy_still_approves(monkeypatch, tmp_path) -> None:
    """In a clean sim the policy answers first (``sim:response_policy``), before the no-person path."""
    obs = run_once(
        monkeypatch,
        tmp_path,
        plan_text=PLAN,
        sim_plan_answer="Yes.",
        max_steps=10,
        level="planning",
        interactive=False,
        approval_exempt=True,
    )
    assert len(obs.executed) == 1
    assert _events(obs, "plan_refused") == []


@pytest.mark.parametrize("interactive", [False, True], ids=["off", "on"])
def test_a_response_policy_answers_a_non_clean_plan_only_when_someone_could(monkeypatch, tmp_path, interactive) -> None:
    """Owner decision A (2026-12-11), under ``--interactive false``: a non-clean run's plan is refused even when a
    response policy would say yes. With interactive mode on, the policy answers as before the change."""
    obs = run_once(
        monkeypatch,
        tmp_path,
        plan_text=PLAN,
        sim_plan_answer="Yes.",
        max_steps=10,
        level="planning",
        interactive=interactive,
    )
    if interactive:
        assert len(obs.executed) == 1 and _events(obs, "plan_refused") == []
        return
    assert obs.executed == []
    assert [d["reason"] for d in _events(obs, "plan_refused")] == ["refused_no_person"]
    assert obs.nac_observations == []


# ── operator binding, on the loop's own path ────────────────────────────────────────────────────────


class _Agent:
    def __init__(self) -> None:
        self.published: list[tuple[str, InputSource]] = []

    def publish_arrival(self, state: Any, text: str, *, source: str, origin: InputSource, addressed: bool) -> str:
        self.published.append((text, origin))
        return ""


def _bind_next(source: Any, *, clean: bool = True) -> tuple[Any, _Agent]:
    """The loop's §1 -> §1.2 over ``source``: the real adapter builder, ``take_observation``, ``take_user_input``."""
    from maxim.runtime.loop_perception import take_observation, take_user_input
    from maxim.runtime.loop_setup import _build_sim_adapter
    from maxim.runtime.state import RuntimeState

    sim = _build_sim_adapter(
        percept_source=source, response_policy=None, action_sink=None, pain_bus=None, sim_adapter=None, executor=None
    )
    assert sim.clean_sim is clean  # True: a clean source with nothing behind it, the case that binds SIM
    state = RuntimeState()
    agent = _Agent()
    observation = take_observation(sim=sim, ctrl=SimpleNamespace(environment=None, default_network=None, state=state))
    # never merged into the state (RuntimeState.update drops both)
    assert "cli_input_origin" not in state.data and "cli_input_typed_by" not in state.data
    user_input = take_user_input(observation, state, agent, sim_mode=sim.is_sim_mode, clean_sim=sim.clean_sim)
    return user_input, agent


def _start_operator_input(monkeypatch: pytest.MonkeyPatch, bridge: Any, narrator: Any) -> Any:
    """``start_operator_input`` with its line reader faked to hand back the run's ``_process_line``."""
    from maxim.simulation import operator_input as seam

    captured: dict[str, Any] = {}

    def fake_reader(**kwargs: Any) -> None:
        captured["process_line"] = kwargs["process_line"]

    monkeypatch.setattr(seam, "read_operator_lines", fake_reader)
    stop = threading.Event()
    result = seam.start_operator_input(
        setup_abort=SimpleNamespace(arm=lambda *a: None, start_dm_thread=lambda *a: None),
        _dm_error=[],
        _dm_thread=None,
        _emit=lambda *a, **k: None,
        _sim_prompt_handler=None,
        _stop_by_operator=lambda *a: None,
        bridge=bridge,
        display_status=lambda *a: None,
        display_summary=lambda *a: None,
        get_active_display=lambda: None,
        operator_stop=threading.Event(),
        orchestrator_source=narrator,
        stop_event=stop,
        count_operator_injection=None,  # no run record here (#1944 PR B3)
    )
    result.stdin_thread.join(timeout=5)
    return captured["process_line"]


def test_the_operators_lines_bind_operator_end_to_end(monkeypatch) -> None:
    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.orchestrator import _narrator_source

    import sys

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    monkeypatch.setattr(sys, "stdin", _Tty())  # the line reader with a person at a terminal: a typed channel
    bridge = SimulationBridge(
        approval_exempt=True, response_timeout=0.1, spinner_prefix="", loop_slot=NoRunEvidence("test: no run report")
    )
    narrator = _narrator_source(loop_slot=NoRunEvidence("test: no run report"))
    process_line = _start_operator_input(monkeypatch, bridge, narrator)

    assert process_line("ask it about lanterns") is False  # running: the narrator's USER GUIDANCE
    guidance, agent = _bind_next(narrator)
    assert guidance.cli_input == "USER GUIDANCE: ask it about lanterns"
    assert guidance.source is InputSource.OPERATOR
    assert agent.published == [(guidance.cli_input, InputSource.OPERATOR)]

    assert bridge.pause_gate.pause()
    assert process_line("hello there") is False  # paused: straight to the AUT
    typed, agent = _bind_next(bridge.percept_source)
    assert (typed.cli_input, typed.source) == ("hello there", InputSource.OPERATOR)

    # The control: the narrator's own words into the same clean source still bind SIM.
    bridge.percept_source.inject_cli("You wake in a quiet room.")
    narrated, _ = _bind_next(bridge.percept_source)
    assert narrated.source is InputSource.SIM


def test_console_talk_chat_binds_operator(monkeypatch, owned) -> None:
    from maxim.console.handle import MaximHandle
    from maxim.simulation.bridge import SimulationBridge

    # talk's own bridge, as talk builds it: a person's channel, not a clean sim (#1944, owner decision A)
    bridge = owned(
        SimulationBridge(
            approval_exempt=False,
            response_timeout=0.1,
            settle_s=0.0,
            spinner_prefix="",
            loop_slot=NoRunEvidence("test: no run report"),
        )
    )
    handle = MaximHandle.__new__(MaximHandle)
    handle.agent_id = "test_agent_1944"
    handle._stopped = False
    handle._campaign_lock = threading.Lock()
    handle.instance = type("I", (), {"tool_registry": type("Registry", (), {})()})()
    monkeypatch.setattr(MaximHandle, "_ensure_talk_loop", lambda self: bridge)

    handle.talk("what do you remember?", timeout=0.1)  # the turn times out: no loop runs here
    # sim-generated (binds SIM), never approval-exempt (#1944, C2); the person's chat itself binds OPERATOR
    assert bridge.percept_source.approval_exempt is False
    chat, agent = _bind_next(bridge.percept_source)
    assert chat.cli_input == "what do you remember?"
    assert chat.source is InputSource.OPERATOR
    assert agent.published == [("what do you remember?", InputSource.OPERATOR)]


def test_only_operator_is_carried_from_a_percept() -> None:
    """The adapter carries OPERATOR alone: a SIM or UNKNOWN percept adds no ``cli_input_origin``."""
    from maxim.simulation.conversational_source import ConversationalSource

    source = ConversationalSource()
    source.clean_sim = True
    source.inject_cli("plain narration", origin=InputSource.SIM)
    narrated, _ = _bind_next(source)
    assert narrated.source is InputSource.SIM
    with pytest.raises(TypeError):
        source.inject_cli("typed", origin="operator")  # type: ignore[arg-type]


# ── review folds (2026-12-11, owner decisions A/B/C) ────────────────────────────────────────────────


class _Tty:
    """A stdin a person types into: a TTY whose reads the tests never make."""

    def isatty(self) -> bool:
        return True


def _assert_refused(out: Any) -> None:
    """The refusal's shape: a success that says no one answered and not to proceed, NEUTRAL for learning."""
    assert out.success is True and not out.error
    assert out.output.startswith("Refused:") and "no one was available to answer" in out.output
    assert "Do NOT proceed" in out.output
    assert out.metadata["refused"] is True and out.metadata["reason"] == "refused_no_person"
    assert out.side_effects == {"outcome_valence": "neutral"}


class _RaisingHandler(NonInteractiveHandler.__mro__[1]):  # a PromptHandler that is not the non-interactive one
    def prompt(self, request: Any) -> Any:
        raise RuntimeError("the UI went away")


class _TimingOutHandler(NonInteractiveHandler.__mro__[1]):
    def prompt(self, request: Any) -> Any:
        from maxim.interactive.prompts import PromptResponse

        return PromptResponse(value="yes", timed_out=True)


@pytest.mark.parametrize("handler", [_RaisingHandler(), _TimingOutHandler()], ids=["raises", "times_out"])
def test_every_no_answer_exit_refuses_outside_a_clean_sim(no_stdin: None, handler: Any) -> None:
    """Fold 5a: one predicate (``prompts.refuses_unanswered``) at every exit where no answer came."""
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    _assert_refused(
        RequestInteractionTool(prompt_handler=handler, approval_exempt=False).execute(question="Go?", critical=True)
    )
    clean = RequestInteractionTool(prompt_handler=handler, approval_exempt=True).execute(question="Go?", critical=True)
    assert clean.success is True and clean.output.startswith("No one answered; the default was used:")
    assert "refused" not in clean.metadata


def test_the_nobody_can_answer_rule_has_one_copy() -> None:
    """Fold 5c: ``loop_state.no_person_to_ask`` and ``handler_for_interactive_mode`` read ``prompts``' one copy."""
    from maxim.interactive import prompts
    from maxim.runtime import loop_state

    for mode, expect in ((InteractiveMode.OFF, True), (InteractiveMode.ON, False), (InteractiveMode.AUTO, False)):
        sim_logger.set_interactive_mode(mode)
        assert prompts.no_person_to_ask() is expect and loop_state.no_person_to_ask() is expect
        assert prompts.refuses_unanswered(critical=True, approval_exempt=False) is expect
        assert prompts.refuses_unanswered(critical=True, approval_exempt=True) is False
        assert prompts.refuses_unanswered(critical=False, approval_exempt=False) is False


# ── fold 5b: the refusal books no pain and no negative NAc, through the real executor and dispatch ───


def test_a_refusal_books_no_pain_and_no_negative_nac(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.bridges.tool_pain_bridge import ToolPainBridge
    from maxim.decisions.causal_link import Valence
    from tests.unit.test_tool_failure_credit_1200 import _execute_and_learn, _executor, _links

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    failures: list[str] = []
    real_failure = ToolPainBridge.record_tool_failure
    monkeypatch.setattr(
        ToolPainBridge,
        "record_tool_failure",
        lambda self, name, inv, *a, **k: failures.append(name) or real_failure(self, name, inv, *a, **k),
    )
    executor, nac = _executor(RequestInteractionTool(prompt_handler=NonInteractiveHandler(), approval_exempt=False))
    assert executor._tool_pain_bridge is not None  # the production bridge is wired: the path that books pain
    reported: list[str] = []
    monkeypatch.setattr(executor, "_report_failure", lambda name, *a, **k: reported.append(name))
    action = {"tool_name": "request_interaction", "params": {"question": "Delete the backups?", "critical": True}}
    outcome = _execute_and_learn(executor, nac, action)
    _assert_refused(outcome.result if hasattr(outcome, "result") else outcome)
    assert failures == [] and reported == []  # no tool pain, no failure reported to the pain detector
    signature = "tool:request_interaction"
    assert _links(nac, signature, Valence.NEGATIVE) == []
    assert _links(nac, signature, Valence.POSITIVE) == []  # and no positive: a refusal is not a success to repeat
    assert _links(nac, signature, Valence.NEUTRAL), "the outcome is booked NEUTRAL (D53's 'ran, achieved nothing')"


# ── fold 2: the loop's clean reading is authoritative, and only tightens ─────────────────────────────


class _HardwareTool:
    """Any tool class declaring a live robot handle (``Tool.holds_hardware``)."""

    from maxim.tools.base import Tool as _Base

    class Tool(_Base):
        name = "robot_arm_1944"
        description = "stub"
        input_schema: dict = {}
        holds_hardware = True

        def execute(self, **kwargs: Any) -> Any:
            raise AssertionError("never run")


def _adapter_over(source: Any, registry: Any) -> Any:
    from maxim.runtime.loop_setup import _build_sim_adapter

    return _build_sim_adapter(
        percept_source=source,
        response_policy=None,
        action_sink=None,
        pain_bus=None,
        sim_adapter=None,
        executor=SimpleNamespace(registry=registry),
    )


def _clean_registry() -> Any:
    from maxim.runtime.bootstrap import build_tool_registry

    return build_tool_registry(internet_launch_enabled=False, approval_exempt=True)


def test_hardware_behind_the_loop_withdraws_the_registrys_exemption() -> None:
    from maxim.simulation.conversational_source import ConversationalSource

    registry = _clean_registry()
    registry.register(_HardwareTool.Tool())
    source = ConversationalSource()
    source.clean_sim = True
    source.approval_exempt = True  # a throwaway AUT's source: hardware still loses both readings
    sim = _adapter_over(source, registry)
    assert sim.clean_sim is False and sim.approval_exempt is False
    assert registry.get("request_interaction")._approval_exempt is False


def test_an_unstamped_source_withdraws_the_registrys_exemption() -> None:
    """A composite over an unstamped child carries no stamp: the loop reads it neither clean nor exempt."""
    from maxim.simulation.composite_source import CompositePerceptSource
    from maxim.simulation.conversational_source import ConversationalSource

    registry = _clean_registry()
    sim = _adapter_over(CompositePerceptSource([ConversationalSource()]), registry)
    assert sim.clean_sim is False
    assert registry.get("request_interaction")._approval_exempt is False


def test_a_clean_but_not_exempt_source_withdraws_the_registrys_exemption() -> None:
    """C2: an adopted campaign's or talk's source is sim-generated (``clean_sim``) but not exempt. The loop binds it
    SIM, and the registry's ``request_interaction`` loses its exemption (the withdraw keys on ``approval_exempt``)."""
    from maxim.simulation.conversational_source import ConversationalSource

    registry = _clean_registry()
    source = ConversationalSource()
    source.clean_sim = True
    source.approval_exempt = False
    sim = _adapter_over(source, registry)
    assert sim.clean_sim is True and sim.approval_exempt is False
    assert registry.get("request_interaction")._approval_exempt is False


@pytest.mark.parametrize("exempt", [True, False])
def test_an_audio_orient_composite_binds_sim_but_is_never_exempt(exempt: bool) -> None:
    """The audio-orient composite (``audio_orient_wiring.build_audio_composite``: the bridge's source plus an ambient
    DoA channel), through the real adapter builder: it binds SIM as its bridge's source does (#1729's recorded
    residual, fixed here), but is never approval-exempt, even over an exempt bridge (owner rule 2026-12-11: a run
    with ``MAXIM_SIM_AUDIO_ORIENT`` on is not clean), so its registry's exemption is withdrawn."""
    from maxim.simulation.audio_orient_wiring import build_audio_composite
    from maxim.simulation.bridge import SimulationBridge

    bridge = SimulationBridge(approval_exempt=exempt, loop_slot=NoRunEvidence("test: no run report"))
    composite = build_audio_composite(bridge.percept_source, lambda: None, agent_id="aut-1944")
    registry = _clean_registry()
    sim = _adapter_over(composite, registry)
    assert sim.clean_sim is True and sim.approval_exempt is False
    assert registry.get("request_interaction")._approval_exempt is False
    with pytest.raises(AttributeError):
        composite.approval_exempt = True  # read-only: derived from the children, never set


def test_a_composite_with_no_ambient_child_is_exempt_when_every_child_is() -> None:
    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.composite_source import CompositePerceptSource

    composite = CompositePerceptSource(
        [SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report")).percept_source]
    )
    registry = _clean_registry()
    sim = _adapter_over(composite, registry)
    assert sim.clean_sim is True and sim.approval_exempt is True
    assert registry.get("request_interaction")._approval_exempt is True


def test_a_composite_with_no_stamped_child_is_neither() -> None:
    from maxim.simulation.composite_source import CompositePerceptSource
    from maxim.simulation.conversational_source import ConversationalSource

    stamped = ConversationalSource()
    stamped.clean_sim = stamped.approval_exempt = True
    mixed = CompositePerceptSource([stamped, SimpleNamespace(name="unstamped")])
    assert mixed.clean_sim is False and mixed.approval_exempt is False  # every non-ambient child must carry it
    only_ambient = CompositePerceptSource([stamped], ambient=[stamped])
    assert only_ambient.clean_sim is False and only_ambient.approval_exempt is False


def test_a_non_sim_loop_withdraws_it_too_and_a_clean_loop_never_loosens() -> None:
    from maxim.runtime.bootstrap import build_tool_registry
    from maxim.simulation.conversational_source import ConversationalSource

    registry = _clean_registry()
    _adapter_over(None, registry)  # no percept source: a NullSimulationAdapter, never clean
    assert registry.get("request_interaction")._approval_exempt is False

    dirty = build_tool_registry(internet_launch_enabled=False, approval_exempt=False)
    source = ConversationalSource()
    source.clean_sim = True
    source.approval_exempt = True
    assert _adapter_over(source, dirty).clean_sim is True  # the loop reads clean ...
    assert dirty.get("request_interaction")._approval_exempt is False  # ... and the registry stays non-clean

    still_clean = _clean_registry()
    assert _adapter_over(source, still_clean).clean_sim is True
    assert still_clean.get("request_interaction")._approval_exempt is True  # agreement: untouched


# ── fold 1 + 10: who constructs a clean bridge and a clean registry (per-caller census) ──────────────


def _calls_in_src(callee: str) -> dict[str, str]:
    """``{"<file>::<enclosing function>": <approval_exempt= source>}`` for every ``callee(...)`` call in ``src/maxim``."""
    import ast
    from pathlib import Path

    import maxim

    root = Path(maxim.__file__).parent
    found: dict[str, str] = {}
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if f"{callee}(" not in text:
            continue
        tree = ast.parse(text)

        def visit(node: ast.AST, scope: str) -> None:
            for child in ast.iter_child_nodes(node):
                inner = scope
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    inner = f"{scope}.{child.name}" if scope else child.name
                if isinstance(child, ast.Call):
                    func = child.func
                    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                    if name == callee:
                        kw = {k.arg: ast.unparse(k.value) for k in child.keywords}
                        found[f"{path.relative_to(root)}::{scope}"] = kw.get("approval_exempt", "<missing>")
                visit(child, inner)

        visit(tree, "")
    return found


def test_every_simulation_bridge_states_approval_exempt_by_caller() -> None:
    assert _calls_in_src("SimulationBridge") == {
        # throwaway AUT only: the run's sources moved into _build_run_sources (#1944 PR B2), handed the adopted flag
        "simulation/orchestrator.py::_build_run_sources": "not adopted",
        "simulation/tools.py::SpawnSubSimulationTool._run_sub_simulation": "True",  # a sub-simulation
        "console/handle.py::MaximHandle._launch_talk_loop": "False",  # talk: a person's channel
    }


def test_the_run_hands_its_sources_the_adopted_flag() -> None:
    """The one ``_build_run_sources`` call (#1944 PR B2) passes whether the run adopted a person's agent, so the bridge's
    ``approval_exempt`` stays ``_adopted is None`` as before the move."""
    import ast
    import inspect

    from maxim.simulation import orchestrator

    tree = ast.parse(inspect.getsource(orchestrator.start_simulation_mode).lstrip())
    calls = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_build_run_sources"
    ]
    assert len(calls) == 1
    assert {k.arg: ast.unparse(k.value) for k in calls[0].keywords}["adopted"] == "_adopted is not None"


def test_every_registry_derives_approval_exempt_from_its_caller() -> None:
    calls = _calls_in_src("build_tool_registry")
    derived = {
        # the run's AUT (start_simulation_mode's P1, moved to sim_aut_build.py by the build_aut slice)
        "simulation/sim_aut_build.py::_aut_registry": "approval_exempt",
        "simulation/tools.py::SpawnSubSimulationTool._run_sub_simulation": (
            "sub_bridge.percept_source.approval_exempt is True"
        ),
    }
    assert {k: calls.get(k) for k in derived} == derived
    assert calls["console/handle.py::MaximHandle.__init__"] == "False"  # talk's and an adopted campaign's registry
    others = {k: v for k, v in calls.items() if k not in derived}  # exact keys: a new caller in either file is held too
    assert others and all(v == "False" for v in others.values()), others  # no other caller builds a clean registry


def test_the_aut_registry_per_caller() -> None:
    """The orchestrator's throwaway AUT (its bridge stamped clean) vs an adopted console campaign (the handle's own
    registry, built non-clean): read off the registry's ``request_interaction``."""
    from maxim.runtime.bootstrap import build_tool_registry
    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.sim_aut_build import _aut_registry

    for adopted_agent, expect in ((None, True), ("adopted", False)):
        bridge = SimulationBridge(
            approval_exempt=adopted_agent is None, loop_slot=NoRunEvidence("test: no run report")
        )  # as start_simulation_mode builds it
        adopted = (
            SimpleNamespace(registry=build_tool_registry(internet_launch_enabled=False, approval_exempt=False))
            if adopted_agent
            else None
        )
        registry = _aut_registry(
            adopted=adopted,
            aut_response_output=None,
            sandbox_dirs=None,
            prompt_handler=None,
            approval_exempt=bridge.percept_source.approval_exempt is True,
        )
        assert registry.get("request_interaction")._approval_exempt is expect, adopted_agent
    with pytest.raises(TypeError):
        _aut_registry(None, aut_response_output=None, sandbox_dirs=None, prompt_handler=None, approval_exempt=True)  # type: ignore[misc]
    with pytest.raises(TypeError):
        SimulationBridge(loop_slot=NoRunEvidence("test: no run report"))  # type: ignore[call-arg]  # approval_exempt= is required


# ── decision A: talk and an adopted campaign refuse at plan approval, despite auto_approve ──────────


def _plan_gate(source: Any, policy: Any) -> tuple[bool, list[Any], Any, list[str]]:
    """The real adapter builder and the real ``LoopController.gate_plan_approval`` over ``source`` / ``policy``."""
    from unittest.mock import MagicMock

    from maxim.runtime.loop_setup import _build_sim_adapter
    from tests.unit.test_approval_intent_1185 import _controller, _proposal

    sim = _build_sim_adapter(
        percept_source=source,
        response_policy=policy,
        action_sink=None,
        pain_bus=None,
        sim_adapter=None,
        executor=None,
    )
    ctrl = _controller()
    ctrl.pending_proposal = _proposal()
    ran = MagicMock(return_value=MagicMock(followup=None))
    book = MagicMock()
    shown: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sim_logger, "display_status", lambda text: shown.append(str(text)))
        handled = ctrl.gate_plan_approval(execute_and_learn=ran, book_machine_refusal=book, observation={}, sim=sim)
    return handled, ran.call_args_list, book, shown


def test_console_talk_refuses_a_plan_despite_its_auto_approve_when_off(monkeypatch, tmp_path) -> None:
    """Talk's shipped launch (``_launch_talk_loop``, the loop recorded) hands the loop a non-clean source and the
    bridge's ``auto_approve`` policy; under ``--interactive false`` the real gate then refuses the plan typed, with
    no NAc, and under ON it behaves as before the change."""
    from tests.unit.test_loop_stack_talk_equivalence import _instance, _launch, _recorder

    calls, loop = _recorder()
    _launch(monkeypatch, tmp_path, _instance(), loop)
    [call] = calls
    kw = call["kwargs"]
    # binds SIM (sim-generated), never approval-exempt (#1944, C2)
    assert kw["percept_source"].clean_sim is True and kw["percept_source"].approval_exempt is False
    assert kw["response_policy"] is not None
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    handled, ran, book, shown = _plan_gate(kw["percept_source"], kw["response_policy"])
    assert handled is True and ran == []  # never run
    assert book.call_count == 1 and "refused_no_person" in book.call_args.kwargs["error"]
    assert any("no one was available to answer" in t for t in shown), shown
    # Interactive mode on: talk's plan gate is as before the change, its policy's "yes" runs the plan once
    sim_logger.set_interactive_mode(InteractiveMode.ON)
    handled, ran, book, _ = _plan_gate(kw["percept_source"], kw["response_policy"])
    assert handled is True and len(ran) == 1 and book.call_count == 0


def test_an_adopted_campaigns_bridge_refuses_and_a_clean_sims_approves() -> None:
    from maxim.simulation.bridge import SimulationBridge

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    adopted = SimulationBridge(
        approval_exempt=False, loop_slot=NoRunEvidence("test: no run report")
    )  # an adopted console campaign's bridge (default auto_approve)
    handled, ran, book, _ = _plan_gate(adopted.percept_source, adopted.response_policy)
    assert handled is True and ran == [] and book.call_count == 1
    clean = SimulationBridge(
        approval_exempt=True, loop_slot=NoRunEvidence("test: no run report")
    )  # the throwaway AUT's
    handled, ran, book, _ = _plan_gate(clean.percept_source, clean.response_policy)
    assert handled is True and len(ran) == 1 and book.call_count == 0  # the policy's "yes" runs it once


def test_an_adopted_campaigns_dm_line_binds_sim_but_its_plan_is_still_refused_when_off(owned) -> None:
    """Owner decision C2 (2026-12-11): the bridge stamp's two meanings are split. An adopted console campaign's
    percepts are sim-generated, so its DM's line binds SIM (not UNKNOWN, so not judged by the voice ceiling), while
    its plan approval under ``--interactive false`` is still refused (not approval-exempt)."""
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel
    from maxim.runtime.tool_policy import UNBOUND_TOOL_RESOLVER
    from maxim.simulation.bridge import SimulationBridge

    adopted = owned(
        SimulationBridge(
            approval_exempt=False,
            response_timeout=0.1,
            settle_s=0.0,
            spinner_prefix="",
            loop_slot=NoRunEvidence("test: no run report"),
        )
    )
    adopted.send_and_wait("The innkeeper asks you to fix the sign.", timeout=0.1)  # as dm_runtime sends a DM line
    line, _agent = _bind_next(adopted.percept_source)  # the loop's reading: clean (binds SIM) ...
    assert (line.cli_input, line.source) == ("The innkeeper asks you to fix the sign.", InputSource.SIM)
    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS, tool_resolver=UNBOUND_TOOL_RESOLVER, voice_max_actions_per_minute=6
    )
    write = {"tool_name": "write_file", "params": {"path": "sign.txt", "content": "x"}}
    assert autonomy.action_verdict(write, origin=line.source).allowed  # no voice ceiling for a SIM line
    assert not autonomy.action_verdict(write, origin=InputSource.UNKNOWN).allowed  # (what UNKNOWN would have met)
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    handled, ran, book, _ = _plan_gate(adopted.percept_source, adopted.response_policy)  # ... but not exempt
    assert handled is True and ran == [] and book.call_count == 1


# ── decision C1: a SUPERVISED confirmation follows the plan's rule ─────────────────────────────────────


def _confirm_through(source: Any, policy: Any) -> tuple[str, Any, Any]:
    """The real adapter builder, ``park_confirmation``, ``take_user_input`` and ``handle_confirmation`` at
    SUPERVISED: who answered, the action runner and the machine-refusal booker."""
    from unittest.mock import MagicMock, patch

    from maxim.agents.autonomy import AutonomyController, AutonomyLevel, SupervisionPolicy
    from maxim.runtime.loop_perception import take_user_input
    from maxim.runtime.loop_setup import _build_sim_adapter
    from maxim.runtime.tool_policy import UNBOUND_TOOL_RESOLVER
    from tests.unit.test_approval_intent_1185 import _controller, _proposal

    sim = _build_sim_adapter(
        percept_source=source, response_policy=policy, action_sink=None, pain_bus=None, sim_adapter=None, executor=None
    )
    ctrl = _controller()
    ctrl.autonomy_controller = AutonomyController(
        tool_resolver=UNBOUND_TOOL_RESOLVER,
        initial_level=AutonomyLevel.SUPERVISED,
        supervision_policy=SupervisionPolicy(requires_confirmation={"bash"}, min_confidence_autonomous=0.0),
        voice_max_actions_per_minute=6,
    )
    ctrl.pending_proposal = _proposal()
    ctrl.park_confirmation(ctrl.pending_proposal.action, sim=sim)
    answered_by = ctrl.state.data["pending_loop_reply_source"]
    taken = take_user_input({}, ctrl.state, MagicMock(), sim_mode=True)
    run = MagicMock(return_value=MagicMock(followup=None))
    book = MagicMock()
    with patch("maxim.simulation.sim_logger.display_status"), patch("maxim.simulation.sim_logger.display_action"):
        assert ctrl.handle_confirmation(
            taken.cli_input,
            execute_and_learn=run,
            book_refusal=MagicMock(),
            book_machine_refusal=book,
            observation={},
            sim=sim,
            answer_source=taken.source,
        )
    return answered_by, run, book


def _talk_source_and_policy(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> tuple[Any, Any]:
    from tests.unit.test_loop_stack_talk_equivalence import _instance, _launch, _recorder

    calls, loop = _recorder()
    _launch(monkeypatch, tmp_path, _instance(), loop)
    [call] = calls
    return call["kwargs"]["percept_source"], call["kwargs"]["response_policy"]


def test_console_talk_refuses_a_confirmation_when_off(monkeypatch, tmp_path) -> None:
    """Talk's ``auto_approve`` would answer ``resolve_confirmation`` as SIM, a ``HUMAN_APPROVERS`` member; under
    ``--interactive false`` it is ignored, the loop's own "yes" answers, and that is refused ``needs_person``."""
    source, policy = _talk_source_and_policy(monkeypatch, tmp_path)
    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    answered_by, run, book = _confirm_through(source, policy)
    assert answered_by == InputSource.LOOP.value
    run.assert_not_called()
    assert book.call_count == 1 and "needs_person" in str(book.call_args)


def test_console_talk_confirmation_under_on_is_unchanged(monkeypatch, tmp_path) -> None:
    source, policy = _talk_source_and_policy(monkeypatch, tmp_path)
    sim_logger.set_interactive_mode(InteractiveMode.ON)
    answered_by, run, book = _confirm_through(source, policy)
    assert answered_by == InputSource.SIM.value
    run.assert_called_once()
    book.assert_not_called()


def test_a_refused_prompt_never_asks_the_policy() -> None:
    """Round 3: the rule is read BEFORE the policy, so a refused prompt logs no auto-resolve and waits on no policy
    delay (``ResponsePolicy.delayed``)."""
    from unittest.mock import MagicMock

    from tests.unit.test_approval_intent_1185 import _controller, _proposal

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    sim = MagicMock(approval_exempt=False)
    ctrl = _controller()
    ctrl.pending_proposal = _proposal()
    ctrl.park_confirmation(ctrl.pending_proposal.action, sim=sim)
    ctrl.pending_proposal = _proposal()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sim_logger, "display_status", lambda text: None)
        assert ctrl.gate_plan_approval(
            execute_and_learn=MagicMock(), book_machine_refusal=MagicMock(), observation={}, sim=sim
        )
    sim.resolve_confirmation.assert_not_called()
    sim.resolve_plan_approval.assert_not_called()


def test_a_clean_sims_confirmation_under_off_is_unchanged() -> None:
    from maxim.simulation.bridge import SimulationBridge

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    clean = SimulationBridge(
        approval_exempt=True, loop_slot=NoRunEvidence("test: no run report")
    )  # the throwaway AUT's
    answered_by, run, book = _confirm_through(clean.percept_source, clean.response_policy)
    assert answered_by == InputSource.SIM.value
    run.assert_called_once()
    book.assert_not_called()


# ── decision B: queue_for_approval under OFF ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("clean", [True, False], ids=["clean_sim", "not_clean"])
def test_queue_for_approval_with_no_person(clean: bool, monkeypatch) -> None:
    from unittest.mock import MagicMock

    from maxim.agents.autonomy import AutonomyController, AutonomyLevel
    from maxim.runtime.tool_policy import UNBOUND_TOOL_RESOLVER
    from tests.unit.test_approval_intent_1185 import _controller, _proposal

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    monkeypatch.setattr(sim_logger, "display_status", lambda text: None)
    ctrl = _controller()
    ctrl.autonomy_controller = AutonomyController(
        tool_resolver=UNBOUND_TOOL_RESOLVER, initial_level=AutonomyLevel.PLANNING, voice_max_actions_per_minute=6
    )
    ctrl.pending_proposal = _proposal()
    book = MagicMock()
    sim = MagicMock(approval_exempt=clean)
    ctrl.queue_for_approval(ctrl.pending_proposal.action, confidence=0.9, sim=sim, book_machine_refusal=book)
    queued = list(ctrl.autonomy_controller.proposal_queue._pending)
    assert ctrl.pending_proposal is None
    if clean:
        [entry] = queued
        assert entry.status == "approved" and entry.approver is InputSource.LOOP
        book.assert_not_called()
    else:
        assert queued == []  # never queued, so the drain can never run it
        assert book.call_count == 1 and "refused_no_person" in book.call_args.kwargs["error"]


def test_queue_for_approval_requires_the_refusal_booker() -> None:
    from unittest.mock import MagicMock

    from tests.unit.test_approval_intent_1185 import _controller, _proposal

    ctrl = _controller()
    ctrl.pending_proposal = _proposal()
    with pytest.raises(TypeError):
        ctrl.queue_for_approval(ctrl.pending_proposal.action, confidence=0.9, sim=MagicMock())  # type: ignore[call-arg]


# ── fold 6: only a typed channel stamps OPERATOR; Maxim's own SYSTEM lines never do ──────────────────


def test_maxims_own_command_lines_bind_as_the_source_does(monkeypatch) -> None:
    import sys

    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.orchestrator import _narrator_source

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    monkeypatch.setattr(sys, "stdin", _Tty())  # even with a person at the terminal
    bridge = SimulationBridge(
        approval_exempt=True, response_timeout=0.1, spinner_prefix="", loop_slot=NoRunEvidence("test: no run report")
    )
    narrator = _narrator_source(loop_slot=NoRunEvidence("test: no run report"))
    process_line = _start_operator_input(monkeypatch, bridge, narrator)
    for command in ("/pause", "/resume", "/report"):
        assert process_line(command) is False
        line, _ = _bind_next(narrator)
        assert line.cli_input.startswith(("SYSTEM:", "Generate an interim report")), line.cli_input
        assert line.source is InputSource.SIM, command  # Maxim wrote it, not the operator
    assert process_line("/new probe the lanterns") is False
    goal, _ = _bind_next(narrator)
    assert goal.cli_input.startswith("NEW SIMULATION GOAL: probe the lanterns")
    assert goal.source is InputSource.OPERATOR  # the operator's own goal, typed


def test_lines_with_no_typed_channel_are_not_stamped_operator(monkeypatch) -> None:
    """A scripted run's piped stdin (the line reader, no TTY) is no typed channel: its lines bind UNKNOWN, neither the
    clean sim's SIM nor a person's OPERATOR (owner decision 2026-12-15, #1944 PR B3; composed through the binder)."""
    import io
    import sys

    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.orchestrator import _narrator_source

    sim_logger.set_interactive_mode(InteractiveMode.OFF)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    bridge = SimulationBridge(
        approval_exempt=True, response_timeout=0.1, spinner_prefix="", loop_slot=NoRunEvidence("test: no run report")
    )
    narrator = _narrator_source(loop_slot=NoRunEvidence("test: no run report"))
    process_line = _start_operator_input(monkeypatch, bridge, narrator)
    assert process_line("ask it about lanterns") is False
    guidance, _ = _bind_next(narrator)
    assert guidance.source is InputSource.UNKNOWN
    assert process_line("/new probe the lanterns") is False
    goal, _ = _bind_next(narrator)
    assert goal.source is InputSource.UNKNOWN


@pytest.mark.parametrize(("stdin", "expect"), [("tty", True), ("pipe", False), ("closed", False)])
def test_typed_at_terminal(monkeypatch, stdin: Any, expect: bool) -> None:
    """The one "a person typed this" predicate: a TTY on stdin (interactive mode alone is not: the raw reader falls
    back to the line reader on a pipe)."""
    import io
    import sys

    from maxim.simulation.operator_input import typed_at_terminal

    class _Closed:
        def isatty(self) -> bool:
            raise ValueError("I/O operation on closed file")

    fake = {"tty": _Tty(), "pipe": io.StringIO(""), "closed": _Closed()}[stdin]
    monkeypatch.setattr(sys, "stdin", fake)
    for mode in (InteractiveMode.ON, InteractiveMode.OFF):
        sim_logger.set_interactive_mode(mode)
        assert typed_at_terminal() is expect


# ── fold 8: the adapter's typed-by note never reaches the state ──────────────────────────────────────


def test_runtime_state_drops_the_typed_by_note() -> None:
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.update({"cli_input": "hi", "cli_input_typed_by": "operator", "cli_input_origin": "operator", "x": 1})
    assert state.data == {"cli_input": "hi", "x": 1}
