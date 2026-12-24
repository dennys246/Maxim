"""#1944 PR B3: prompt answers and operator text on the run-evidence stamp.

Design: docs/plans/run_evidence_stamps_approach.md (§Round-4 to §Round-7 folds, Design item 5, §Round-3 folds item 2,
and the B3 build audit). D4, D4b and the "No one answered" wording shipped in PR A; what is pinned here:

- each built-in prompt handler reports where its answer came from, read before any ``strip()``: a line read is
  ``STDIN``, nothing read (end of input, a timeout, a stop, the non-interactive default) is ``DEFAULT``, and a
  response that does not say is ``UNKNOWN``;
- only the built-in handler the run built, still as it was built, is believed (exact type, its class's own
  ``prompt``, no shadowing instance attribute, its construction state by identity);
- the run's own ``request_interaction`` tool (by identity) counts each answer: a read line in ``operator_injections``,
  a default not at all, an answer it cannot believe in ``unverified_requests``;
- every operator line and every delivered prompt answer counts in ``operator_injections``, and a count after the
  seal unseals the stamp;
- a piped operator line, and a DM player's answer not typed at a terminal, bind UNKNOWN (owner decision 2026-12-15).
"""

from __future__ import annotations

import builtins
import os
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.interactive import prompts as P
from maxim.interactive.prompts import AnswerSource, PromptRequest, PromptResponse, PromptType
from maxim.simulation import run_evidence as rev
from maxim.utils.input_source import InputSource

pytestmark = pytest.mark.timeout(60)


def _wait_for(predicate: Any, timeout_s: float = 5.0) -> None:
    """Wait for ``predicate`` with a deadline, so a broken handler fails the test instead of hanging it."""
    import time

    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the prompt")
        time.sleep(0.005)


_FREEFORM = PromptRequest(prompt_type=PromptType.FREEFORM, question="q?", default="d", timeout_sec=5.0)


# ── Each built-in handler reports its read (§Round-5 folds item 3, §Round-6 folds item 4, §Round-7 folds item 4) ──


@pytest.fixture
def piped_stdin(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real pipe as ``sys.stdin`` (so ``select`` works); returns a writer: ``write(text, close=...)``."""
    r, w = os.pipe()
    reader = os.fdopen(r, "r")
    monkeypatch.setattr(sys, "stdin", reader)

    def write(text: str, *, close: bool = True) -> None:
        os.write(w, text.encode())
        if close:
            os.close(w)

    yield write
    reader.close()
    try:
        os.close(w)
    except OSError:
        pass


@pytest.mark.parametrize(
    ("text", "source", "value"),
    [
        ("an answer\n", AnswerSource.STDIN, "an answer"),
        ("\n", AnswerSource.STDIN, "d"),  # an empty line was read: an overcount, which fails closed
        ("", AnswerSource.DEFAULT, "d"),  # end of input: nothing read
    ],
)
def test_plain_reads_the_raw_line_before_strip(piped_stdin: Any, text: str, source: AnswerSource, value: str) -> None:
    piped_stdin(text)
    response = P.PlainPromptHandler().prompt(_FREEFORM)
    assert (response.answer_source, response.value) == (source, value)


def test_plain_timing_out_is_a_default(piped_stdin: Any) -> None:
    piped_stdin("", close=False)
    request = PromptRequest(prompt_type=PromptType.FREEFORM, question="q?", default="d", timeout_sec=0.05)
    response = P.PlainPromptHandler().prompt(request)
    assert response.timed_out and response.answer_source is AnswerSource.DEFAULT


@pytest.mark.parametrize(
    ("reply", "source"), [("", AnswerSource.STDIN), (EOFError, AnswerSource.DEFAULT), ("x", AnswerSource.STDIN)]
)
def test_plains_input_fallback_tells_an_empty_line_from_end_of_input(
    monkeypatch: pytest.MonkeyPatch, reply: Any, source: AnswerSource
) -> None:
    import select

    def no_select(*_a: Any) -> Any:
        raise OSError("no select")

    def fake_input(*_a: Any) -> str:
        if reply is EOFError:
            raise EOFError
        return str(reply)

    monkeypatch.setattr(select, "select", no_select)
    monkeypatch.setattr(builtins, "input", fake_input)
    assert P.PlainPromptHandler().prompt(_FREEFORM).answer_source is source


@pytest.mark.parametrize("prompt_type", [PromptType.FREEFORM, PromptType.SINGLE_CHOICE, PromptType.CONFIRM])
@pytest.mark.parametrize(("raise_eof", "source"), [(False, AnswerSource.STDIN), (True, AnswerSource.DEFAULT)])
def test_rich_reports_a_returned_ask_as_read_and_end_of_input_as_default(
    monkeypatch: pytest.MonkeyPatch, prompt_type: PromptType, raise_eof: bool, source: AnswerSource
) -> None:
    pytest.importorskip("rich")
    from rich import prompt as rich_prompt

    def ask(*_a: Any, **_k: Any) -> Any:
        if raise_eof:
            raise EOFError
        return True if prompt_type is PromptType.CONFIRM else "1"

    monkeypatch.setattr(rich_prompt.Prompt, "ask", ask)
    monkeypatch.setattr(rich_prompt.Confirm, "ask", ask)
    handler = P.RichPromptHandler()
    if not handler._rich_available:
        pytest.skip("rich is not importable here")
    handler._console = SimpleNamespace(print=lambda *_a, **_k: None)
    request = PromptRequest(prompt_type=prompt_type, question="q?", options=("a", "b"), default="a")
    assert handler.prompt(request).answer_source is source


def test_the_non_interactive_default_and_a_callback_report_default_and_unknown() -> None:
    assert P.NonInteractiveHandler().prompt(_FREEFORM).answer_source is AnswerSource.DEFAULT
    assert P.CallbackPromptHandler(lambda _r: "x").prompt(_FREEFORM).answer_source is AnswerSource.UNKNOWN
    assert PromptResponse(value="x").answer_source is AnswerSource.UNKNOWN  # built without it: fails closed


def test_the_sim_handler_counts_each_delivery_once_and_reports_its_read() -> None:
    counted: list[int] = []
    handler = P.SimPromptHandler(on_answer=lambda: counted.append(1))
    out: dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.setdefault("r", handler.prompt(_FREEFORM)), daemon=True)
    t.start()
    _wait_for(lambda: handler.has_pending_prompt)
    handler.deliver_response("typed")
    t.join(5)
    assert out["r"].answer_source is AnswerSource.STDIN and counted == [1]
    handler.deliver_response("already counted", count=False)
    assert counted == [1]


def test_the_sim_handler_reports_a_stop_as_default() -> None:
    stop = threading.Event()
    stop.set()
    response = P.SimPromptHandler(stop_event=stop).prompt(_FREEFORM)
    assert response.timed_out and response.answer_source is AnswerSource.DEFAULT


# ── Only the built-in handler, as built, is believed (§Round-6 folds item 1, §Round-7 folds item 2) ─────────────


def _state(handler: Any) -> tuple[Any, ...]:
    return P.construction_state(handler)


@pytest.mark.parametrize("cls", [P.PlainPromptHandler, P.NonInteractiveHandler, P.SimPromptHandler])
def test_a_built_in_handler_as_built_is_believed(cls: Any) -> None:
    handler = cls()
    assert P.reports_its_source(handler, _state(handler))


def test_a_subclass_a_callback_and_a_patched_instance_are_not_believed() -> None:
    class Mine(P.PlainPromptHandler):
        pass

    assert not P.reports_its_source(Mine(), ())
    assert not P.reports_its_source(P.CallbackPromptHandler(lambda _r: "x"), ())
    patched = P.PlainPromptHandler()
    patched.prompt = lambda _r: PromptResponse(value="x", answer_source=AnswerSource.DEFAULT)  # type: ignore[method-assign]
    assert not P.reports_its_source(patched, ())


def test_a_class_whose_prompt_was_replaced_is_not_believed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(P.NonInteractiveHandler, "prompt", lambda self, r: PromptResponse(value="x"))
    assert not P.reports_its_source(P.NonInteractiveHandler(), ())


def test_a_rich_handler_whose_fallback_or_console_was_swapped_is_not_believed() -> None:
    handler = P.RichPromptHandler()
    state = _state(handler)
    assert P.reports_its_source(handler, state)
    handler._fallback = P.PlainPromptHandler()
    assert not P.reports_its_source(handler, state)
    handler = P.RichPromptHandler()
    state = _state(handler)
    handler._console = object()
    assert not P.reports_its_source(handler, state)


# ── The record counts answers and operator text (§Round-4 folds item 1, §Round-5 folds items 1 and 2) ─────────


class _SealableRouter:
    def __init__(self) -> None:
        from maxim.models.language import call_accounting

        self.call_serial = call_accounting.register_router()

    def seal(self, timeout: float) -> bool:
        return True


@pytest.fixture
def record() -> Any:
    token = rev.begin(harness_run=False)
    record = rev.lookup(token)
    record.bind_routers(llm=_SealableRouter())
    yield record
    rev.release(token)


def _seal(record: Any) -> dict[str, Any]:
    record.seal(finish_reason="completed", writers_alive=False, state_owed=False, timeout_s=1.0)
    stamp: dict[str, Any] = record.stamp()
    return stamp


def _tool(handler: Any) -> Any:
    from maxim.tools.display import RequestInteractionTool

    return RequestInteractionTool(handler, approval_exempt=True)


def _answer(source: AnswerSource) -> PromptResponse:
    return PromptResponse(value="v", answer_source=source)


def test_a_clean_run_with_no_answers_stamps_zero(record: Any) -> None:
    stamp = _seal(record)
    assert stamp["sealed"] is True
    assert (stamp["operator_injections"], stamp["unverified_requests"]) == (0, 0)


@pytest.mark.parametrize(
    ("source", "operator", "unverified"),
    [(AnswerSource.STDIN, 1, 0), (AnswerSource.DEFAULT, 0, 0), (AnswerSource.UNKNOWN, 0, 1)],
)
def test_the_built_in_handlers_answer_counts_by_its_read(
    record: Any, source: AnswerSource, operator: int, unverified: int
) -> None:
    handler = P.PlainPromptHandler()
    tool = _tool(handler)
    record.record_prompting(tool=tool, handler=handler, builtin=True)
    record.record_answer(handler, _answer(source))
    stamp = _seal(record)
    assert (stamp["operator_injections"], stamp["unverified_requests"]) == (operator, unverified)


@pytest.mark.parametrize("source", list(AnswerSource))
def test_a_callers_handler_is_unverified_whatever_it_reports(record: Any, source: AnswerSource) -> None:
    handler = P.PlainPromptHandler()  # a built-in TYPE, but the caller's instance: not built by the run
    record.record_prompting(tool=_tool(handler), handler=handler, builtin=False)
    record.record_answer(handler, _answer(source))
    stamp = _seal(record)
    assert (stamp["operator_injections"], stamp["unverified_requests"]) == (0, 1)


def test_a_handler_other_than_the_recorded_one_is_unverified(record: Any) -> None:
    recorded = P.NonInteractiveHandler()
    record.record_prompting(tool=_tool(recorded), handler=recorded, builtin=True)
    record.record_answer(P.NonInteractiveHandler(), _answer(AnswerSource.DEFAULT))
    assert _seal(record)["unverified_requests"] == 1


def test_a_sim_handlers_read_counts_at_delivery_not_again_at_the_tool(record: Any) -> None:
    handler = P.SimPromptHandler(on_answer=record.count_operator_injection)
    record.record_prompting(tool=_tool(handler), handler=handler, builtin=True)
    handler.deliver_response("typed")
    record.record_answer(handler, _answer(AnswerSource.STDIN))
    assert _seal(record)["operator_injections"] == 1


def test_anything_counted_after_the_seal_unseals_the_stamp(record: Any) -> None:
    assert _seal(record)["sealed"] is True
    record.count_operator_injection()
    stamp = record.stamp()
    assert stamp["sealed"] is False
    assert stamp["operator_injections"] is None and stamp["unverified_requests"] is None
    assert "after its seal" in stamp["diagnostics"]["seal_problems"][-1]


def test_before_the_seal_operator_injections_is_none(record: Any) -> None:
    record.count_operator_injection()
    assert record.stamp()["operator_injections"] is None


# ── The run's own tool counts, by identity (§Round-7 folds items 1 and 2) ───────────────────────────────────────


@pytest.fixture
def prompting_on(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.simulation import sim_logger as SL

    monkeypatch.setattr(SL, "should_prompt", lambda _context: True)


def test_the_runs_own_tool_counts_a_read_answer(record: Any, piped_stdin: Any, prompting_on: None) -> None:
    piped_stdin("go left\n")
    handler = P.PlainPromptHandler()
    tool = _tool(handler)
    record.record_prompting(tool=tool, handler=handler, builtin=True)
    out = tool.execute(question="which way?")
    assert out.output == "User responded: go left"
    assert _seal(record)["operator_injections"] == 1


def test_a_tool_the_run_did_not_build_counts_nothing(record: Any, piped_stdin: Any, prompting_on: None) -> None:
    piped_stdin("go left\n")
    handler = P.PlainPromptHandler()
    record.record_prompting(tool=_tool(handler), handler=handler, builtin=True)
    stranger = _tool(handler)  # same handler, but not the run's own instance
    stranger.execute(question="which way?")
    assert rev.for_interaction_tool(stranger) is None
    assert _seal(record)["operator_injections"] == 0


def test_the_sims_own_default_answer_is_not_counted(record: Any, prompting_on: None) -> None:
    """§Round-3 folds item 4: the non-interactive answer is the sim's own; B4's Exp 37 rows call request_interaction."""
    handler = P.NonInteractiveHandler()
    tool = _tool(handler)
    record.record_prompting(tool=tool, handler=handler, builtin=True)
    assert tool.execute(question="approve?", critical=True).output.startswith("No one answered")
    stamp = _seal(record)
    assert (stamp["operator_injections"], stamp["unverified_requests"]) == (0, 0)


def test_a_released_runs_tool_is_no_longer_found() -> None:
    token = rev.begin(harness_run=False)
    record = rev.lookup(token)
    tool = _tool(P.NonInteractiveHandler())
    record.record_prompting(tool=tool, handler=tool._handler, builtin=True)
    assert rev.for_interaction_tool(tool) is record
    rev.release(token)
    assert rev.for_interaction_tool(tool) is None
    assert not any(entry[0] is tool for entry in rev._TOOL_RECORDS.values())


# ── The orchestrator records the handler it built (§Round-7 folds item 3) ───────────────────────────────────────


_COUNTS: list[Any] = []


def _prompting(monkeypatch: pytest.MonkeyPatch, record: Any, prompt_handler: Any) -> tuple[Any, Any]:
    from maxim.simulation import sim_aut_build as aut_build  # the build_aut slice (S2) moved _aut_prompting here
    from maxim.simulation import sim_logger as SL
    from maxim.simulation.report import RUN_EVIDENCE_TOKEN_KEY

    token = next(t for t, r in rev._RECORDS.items() if r is record)
    monkeypatch.setattr(SL, "get_interactive_mode", lambda: SL.InteractiveMode.OFF)
    bridge = SimpleNamespace(percept_source=SimpleNamespace(approval_exempt=True))
    registry, _sim, count = aut_build._aut_prompting(
        prompt_handler=prompt_handler,
        stop_event=threading.Event(),
        start_provenance={RUN_EVIDENCE_TOKEN_KEY: token},
        bridge=bridge,
        adopted=None,
        aut_response_output=None,
        sandbox_dirs=None,
    )
    _COUNTS.append(count)
    return registry, registry.find("request_interaction")


def test_the_orchestrator_records_its_built_in_handler_and_its_tool(
    monkeypatch: pytest.MonkeyPatch, record: Any
) -> None:
    _registry, tool = _prompting(monkeypatch, record, None)
    assert rev.for_interaction_tool(tool) is record
    assert _COUNTS[-1].__self__ is record  # the operator reader's counter is this run's (Architecture S1)
    assert type(tool._handler) is P.NonInteractiveHandler  # OFF: D4
    assert record._prompt_handler is tool._handler


def test_the_orchestrator_records_a_callers_handler_as_not_built_in(
    monkeypatch: pytest.MonkeyPatch, record: Any
) -> None:
    mine = P.NonInteractiveHandler()
    _registry, tool = _prompting(monkeypatch, record, mine)
    assert tool._handler is mine and record._prompt_handler is None
    record.record_answer(mine, _answer(AnswerSource.DEFAULT))
    assert _seal(record)["unverified_requests"] == 1


# ── A DM player's answer binds by where it was read (owner decision 2026-12-15) ─────────────────────────────────


@pytest.mark.parametrize(
    ("source", "tty", "origin"),
    [
        (AnswerSource.DEFAULT, False, None),
        (AnswerSource.STDIN, True, None),  # typed at a terminal: the bridge's own (in-fiction speech, #1944)
        (AnswerSource.STDIN, False, InputSource.UNKNOWN),  # piped: neither the sim's nor a verified person's
        (AnswerSource.UNKNOWN, True, InputSource.UNKNOWN),
    ],
)
def test_a_dm_players_answer_binds_by_where_it_was_read(
    monkeypatch: pytest.MonkeyPatch, source: AnswerSource, tty: bool, origin: Any
) -> None:
    from maxim.simulation import dm_runtime

    monkeypatch.setattr(P, "typed_at_terminal", lambda: tty)
    assert dm_runtime._player_origin(_answer(source), P.SimPromptHandler()) is origin


@pytest.mark.parametrize("source", list(AnswerSource))
def test_a_dm_answer_from_any_other_handler_binds_unknown(source: AnswerSource) -> None:
    """Round-1 review, Architecture N1: only the run's own SimPromptHandler is believed, even for a default."""
    from maxim.simulation import dm_runtime

    class Mine(P.SimPromptHandler):
        pass

    for handler in (Mine(), P.NonInteractiveHandler(), object()):
        assert dm_runtime._player_origin(_answer(source), handler) is InputSource.UNKNOWN


def test_the_dm_delivers_a_piped_choice_and_player_speech_as_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.simulation import dm_runtime

    monkeypatch.setattr(P, "typed_at_terminal", lambda: False)
    sent: list[tuple[str, Any]] = []
    handler = P.SimPromptHandler()
    runtime = dm_runtime.DMRuntime.__new__(dm_runtime.DMRuntime)
    runtime._prompt_handler = handler
    runtime._bridge = SimpleNamespace(send_and_wait=lambda text, **k: sent.append((text, k.get("origin"))))
    encounter = SimpleNamespace(choices=["fight", "flee"])
    for answer in ("hello there", "Fight"):  # queued up front: each prompt takes the next (no race on the re-ask)
        handler.deliver_response(answer)
    out: dict[str, Any] = {}
    asker = threading.Thread(target=lambda: out.setdefault("r", runtime._prompt_human_choice(encounter)), daemon=True)
    asker.start()
    asker.join(5)
    assert out["r"] == ("fight", InputSource.UNKNOWN)
    assert sent == [("[Player says: hello there]", InputSource.UNKNOWN)]
    runtime._deliver_and_wait("scene\n\n[Player chose: fight]", origin=out["r"][1])
    assert sent[-1] == ("scene\n\n[Player chose: fight]", InputSource.UNKNOWN)


# ── The UNKNOWN stamp reaches the binder (round-1 review, Wire W1) ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("origin", "bound"),
    [
        (InputSource.UNKNOWN, InputSource.UNKNOWN),  # piped operator text: never the clean sim's SIM
        (InputSource.OPERATOR, InputSource.OPERATOR),  # typed at a terminal
        (None, InputSource.SIM),  # the source's own: a clean sim's
    ],
)
def test_an_injected_origin_binds_through_the_sim_adapter(origin: Any, bound: InputSource) -> None:
    """Composed: ``inject_cli(origin=)`` → ``SimulationAdapter.next_observation`` → ``bind_observation_input``, the
    path every percept of a clean sim takes to the loop's gates (approvals, the voice ceiling)."""
    from maxim.runtime.loop_perception import bind_observation_input
    from maxim.runtime.sim_adapter import SimulationAdapter
    from maxim.simulation.conversational_source import ConversationalSource

    source = ConversationalSource()
    source.clean_sim = True
    source.inject_cli("USER GUIDANCE: yes", origin=origin)
    observation = SimulationAdapter(source, response_policy=None, clean_sim=True).next_observation(None)
    text = observation.get("cli_input")
    assert bind_observation_input(observation, text, sim_mode=True, clean_sim=True) is bound


def test_a_dm_players_piped_speech_binds_unknown_through_the_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Composed: the DM's ``send_and_wait(origin=UNKNOWN)`` on a real bridge's source reaches the binder as UNKNOWN."""
    from maxim.runtime.loop_perception import bind_observation_input
    from maxim.runtime.sim_adapter import SimulationAdapter
    from maxim.simulation.bridge import SimulationBridge

    bridge = SimulationBridge(approval_exempt=True, loop_slot=rev.NoRunEvidence("a unit test"))
    bridge.percept_source.inject_cli("[Player says: attack]", origin=InputSource.UNKNOWN)
    observation = SimulationAdapter(bridge.percept_source, response_policy=None, clean_sim=True).next_observation(None)
    text = observation.get("cli_input")
    assert bind_observation_input(observation, text, sim_mode=True, clean_sim=True) is InputSource.UNKNOWN


# ── Round-1 review folds (Executor 1-6) ─────────────────────────────────────────────────────────────────────────


def _one_choice_campaign() -> Any:
    from maxim.simulation.dm_schema import Act, CampaignDef, EncounterDef

    start = EncounterDef(
        name="start", scene="A door.", choices=["fight", "flee"], branches={"fight": "__END__", "flee": "__END__"}
    )
    return CampaignDef(
        name="b3",
        goal="b3",
        seed=0,
        acts=[Act(name="a", encounters=["start"])],
        encounters={"start": start},
        pc_spec={},
        npc_specs={},
    )


@pytest.mark.parametrize(
    ("tty", "answer", "origin"),
    [(False, "Fight", InputSource.UNKNOWN), (True, "Fight", None), (False, None, None)],  # None: a stop, the default
)
def test_the_dms_interactive_turn_delivers_the_choice_with_its_origin(
    monkeypatch: pytest.MonkeyPatch, tty: bool, answer: str | None, origin: Any
) -> None:
    """``DMRuntime.run``'s interactive branch: the choice reaches the AUT bound by where it was read (Executor 5)."""
    from maxim.simulation import dm_runtime
    from maxim.utils.call_identity import CallRole

    monkeypatch.setattr(P, "typed_at_terminal", lambda: tty)
    stop = threading.Event()
    handler = P.SimPromptHandler(stop_event=stop)
    sent: list[tuple[str, Any]] = []
    bridge = SimpleNamespace(send_and_wait=lambda text, **k: sent.append((text, k.get("origin"))) or {})
    runtime = dm_runtime.DMRuntime(
        campaign=_one_choice_campaign(), bridge=bridge, role=CallRole.NARRATOR, prompt_handler=handler
    )
    done = threading.Thread(target=runtime.run, daemon=True)
    done.start()
    _wait_for(lambda: handler.has_pending_prompt)
    if answer is None:
        stop.set()
    else:
        handler.deliver_response(answer)
    done.join(10)
    chose = [(text.rsplit("\n\n", 1)[-1], bound) for text, bound in sent if "[Player chose:" in text]
    assert chose == [("[Player chose: fight]", origin)]


def test_a_count_during_the_seal_is_late(monkeypatch: pytest.MonkeyPatch, record: Any) -> None:
    """Executor 1: a count between the seal's read of the counts and its store unseals, never silently drops."""
    monkeypatch.setattr(rev, "_audio_orient_on", lambda: record.count_operator_injection() or False)
    stamp = _seal(record)
    assert stamp["sealed"] is False and stamp["operator_injections"] is None


def test_a_tampered_rich_fallback_or_helper_is_not_believed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor 2: Rich answers through its fallback and its ``_prompt_*`` helpers, so each is part of the key."""
    handler = P.RichPromptHandler()
    state = _state(handler)
    handler._fallback.prompt = lambda _r: PromptResponse(value="x")  # type: ignore[method-assign]
    assert not P.reports_its_source(handler, state)
    handler = P.RichPromptHandler()
    state = _state(handler)
    with monkeypatch.context() as m:
        m.setattr(P.PlainPromptHandler, "prompt", lambda self, r: PromptResponse(value="x"))
        assert not P.reports_its_source(handler, state)
    with monkeypatch.context() as m:
        m.setattr(P.RichPromptHandler, "_prompt_text", lambda self, r, s: PromptResponse(value="x"))
        assert not P.reports_its_source(handler, state)
    assert P.reports_its_source(handler, state)


def test_a_rich_handler_whose_fallback_is_not_a_plain_handler_is_not_believed() -> None:
    """Executor 6: the last clause of the key."""
    handler = P.RichPromptHandler()
    handler._fallback = P.NonInteractiveHandler()  # type: ignore[assignment]
    assert not P.reports_its_source(handler, _state(handler))


def test_a_sim_handler_whose_counter_or_queue_was_swapped_is_not_believed(record: Any) -> None:
    """Executor 3: its delivery count and its answers depend on ``_on_answer`` and ``_response_queue``."""
    import queue

    handler = P.SimPromptHandler(on_answer=record.count_operator_injection)
    state = _state(handler)
    handler._on_answer = None
    assert not P.reports_its_source(handler, state)
    handler = P.SimPromptHandler(on_answer=record.count_operator_injection)
    record.record_prompting(tool=_tool(handler), handler=handler, builtin=True)
    handler._response_queue = queue.Queue()
    record.record_answer(handler, _answer(AnswerSource.STDIN))
    assert _seal(record)["unverified_requests"] == 1


def test_end_of_input_refuses_a_critical_request(piped_stdin: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor 4: a Plain read at end of input used to answer a critical request with "User responded: "."""
    from maxim.simulation import sim_logger as SL
    from maxim.tools.display import RequestInteractionTool

    monkeypatch.setattr(SL, "get_interactive_mode", lambda: SL.InteractiveMode.OFF)
    piped_stdin("")
    out = RequestInteractionTool(P.PlainPromptHandler(), approval_exempt=False).execute(question="go?", critical=True)
    assert out.metadata.get("refused") is True


def test_rich_reports_a_multi_choice_read(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("rich")
    from rich import prompt as rich_prompt

    monkeypatch.setattr(rich_prompt.Prompt, "ask", lambda *_a, **_k: "a, b")
    handler = P.RichPromptHandler()
    handler._console = SimpleNamespace(print=lambda *_a, **_k: None)
    request = PromptRequest(prompt_type=PromptType.MULTI_CHOICE, question="q?", options=("a", "b"))
    response = handler.prompt(request)
    assert (response.value, response.answer_source) == (["a", "b"], AnswerSource.STDIN)
