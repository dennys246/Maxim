"""#835 (1.4.0 gate item): a tool follow-up travels as the typed view on its own request field, never as synthetic text
in ``context.cli_inputs``, which holds only what arrived on an input channel.

Through the public ``run_agentic_loop`` on the LLM-primary path (the slice-7a harness of
``test_loop_submit_gate_characterization``), plus the units whose prefix tests the change removes. Approach note:
``docs/plans/followup_channel_835_approach.md`` (rev 2; owner decisions 2026-12-18: a same-tick result rides the new
input's request as a typed section, closing #1721; preemption stays; #1943's O7 wording rule is dropped).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from maxim.utils.input_source import InputSource
from tests.unit.test_loop_submit_gate_characterization import _ctx_add, _run, _set_followup


def test_a_follow_up_rides_the_request_typed_never_as_an_input(monkeypatch, tmp_path):
    """The red gate: the request that answers a follow-up carries it as ``followup`` and its inputs hold no tool
    output, so the exec percept, the fallback and sleep wake-word scans and the prompt's input window never see it."""
    obs = _run(monkeypatch, tmp_path, hooks={0: _set_followup()}, steps=2)
    [sub] = obs.worker.submits
    assert not any("the result" in line for line in sub["cli_inputs"]), sub["cli_inputs"]
    followup = sub["kw"]["followup"]
    assert followup is not None and "the result" in followup.framed_result
    assert sub["triggering_input"] == "what was asked"


def test_a_same_tick_result_rides_the_new_inputs_request(monkeypatch, tmp_path):
    """#1721's scan path (no planning liveness): the context scan finds a new input while a follow-up is pending. The
    request answers the input and carries the result as ``accompanying_followup`` (before: narrowed away, never
    shown)."""
    obs = _run(monkeypatch, tmp_path, hooks={0: _set_followup()}, amend=_ctx_add(cli_inputs=["held words"]), steps=2)
    [sub] = obs.worker.submits
    assert sub["triggering_input"] == "held words" and sub["cli_inputs"] == ["held words"]
    assert sub["kw"].get("followup") is None
    riding = sub["kw"].get("accompanying_followup")
    assert riding is not None and "the result" in riding.framed_result


def test_a_line_shaped_like_a_follow_up_is_an_input_like_any_other():
    """The reverse defect: a person's line starting ``[ACTION_FOLLOWUP`` was read as a tool result (never unread)."""
    from maxim.runtime.loop_controller import is_unread_input

    assert is_unread_input("[ACTION_FOLLOWUP type=process]: hi", [], waiting=frozenset())


def test_an_observation_binds_by_its_slot_never_its_wording():
    """#1943's O7 rule is dropped (owner 2026-12-18): outside a sim an observation's text is OPERATOR, whatever it
    starts with."""
    from maxim.runtime.loop_perception import bind_observation_input

    origin = bind_observation_input(
        {"cli_input_field": "content"}, "[ACTION_FOLLOWUP x]", sim_mode=False, clean_sim=False
    )
    assert origin is InputSource.OPERATOR


def test_a_continuation_carries_the_accompanying_result():
    """A deliberation continuation of a same-tick request renders the same result (cycle 1's request's view)."""
    from maxim.runtime.loop_request import _carried

    view = object()
    request = SimpleNamespace(triggering_input="q", accompanying_followup=view, followup=None)
    assert _carried(SimpleNamespace(original_request=request)).get("accompanying_followup") is view


# ── the contract around the gate (regression tests, not red gates) ──────────────────────────────────────────────


def _view(result: str = "the result", tool: str = "probe_submit") -> object:
    import time

    from maxim.runtime.loop_submit import followup_view
    from maxim.runtime.loop_types import ActionFollowup

    return followup_view(
        ActionFollowup(
            tool=tool,
            result=result,
            original_query="what was asked",
            followup_type="process",
            mode="active",
            timestamp=time.time(),
            query_origin=InputSource.OPERATOR,
        )
    )


def test_a_follow_up_turn_counts_its_parents_origin(monkeypatch, tmp_path):
    """Design pass DO-NOT-BUILD 1: the parent's composite origin once rode in on the appended line. Carried now, a
    voice turn's follow-up still submits VOICE, never SELF (the voice ceiling and rate cap read it)."""
    obs = _run(monkeypatch, tmp_path, hooks={0: _set_followup(origin=InputSource.VOICE)}, steps=2)
    [sub] = obs.worker.submits
    assert sub["kw"]["origin"] is InputSource.VOICE


def test_the_request_origin_counts_a_riding_follow_ups_parent():
    """``request_origin`` takes the parent's origin whenever a follow-up rides the request (answered or accompanying):
    with nothing else rendered the request would be SELF; with the follow-up's VOICE parent it is VOICE."""
    from maxim.agents.bus import StructuredContext
    from maxim.runtime.loop_request import request_origin

    state = SimpleNamespace(data={})
    ctx = StructuredContext(timestamp=0.0)
    assert request_origin(ctx, state, None, None, []) is InputSource.SELF
    assert request_origin(ctx, state, None, None, [], followup_origin=InputSource.VOICE) is InputSource.VOICE


def test_a_follow_up_turn_keeps_no_input_line():
    """Design pass finding 3: the line a follow-up turn kept was the synthetic one; the newest unprocessed line now
    can be an input still waiting in DEFERRED_INPUT_SLOT (#1928), so the turn keeps none."""
    from maxim.runtime.loop_request import _keep_newest_cli_input

    ctx = SimpleNamespace(cli_inputs=["waiting words"], cli_input_origins=[InputSource.OPERATOR])
    state = SimpleNamespace(data={})
    _keep_newest_cli_input(ctx, [], None, state, gate=SimpleNamespace(followup=object()))
    assert ctx.cli_inputs == [] and ctx.cli_input_origins == []
    ctx = SimpleNamespace(cli_inputs=["newest words"], cli_input_origins=[InputSource.OPERATOR])
    _keep_newest_cli_input(ctx, [], None, state, gate=SimpleNamespace(followup=None))
    assert ctx.cli_inputs == ["newest words"]  # no follow-up: unchanged


def test_a_turn_with_no_new_input_never_keeps_a_waiting_line():
    """#835 review (wire S1): with neither a new input nor a follow-up, the newest line kept is the newest UNREAD one
    by ``is_unread_input``, never a line still waiting in DEFERRED_INPUT_SLOT (#1928)."""
    from maxim.runtime.loop_request import _keep_newest_cli_input

    ctx = SimpleNamespace(
        cli_inputs=["older words", "waiting words"], cli_input_origins=[InputSource.OPERATOR, InputSource.VOICE]
    )
    state = SimpleNamespace(data={"pending_deferred_input": [{"addressed": "waiting words"}]})
    _keep_newest_cli_input(ctx, [], None, state, gate=SimpleNamespace(followup=None))
    assert ctx.cli_inputs == ["older words"] and ctx.cli_input_origins == [InputSource.OPERATOR]


def _prompt(accompanying: object, *, tools: bool = True) -> str:
    """The prompt a real worker builds for a new input with a same-tick tool result riding it."""
    import time

    from maxim.agents.autonomy import AutonomyLevel
    from maxim.agents.bus import StructuredContext
    from maxim.agents.llm_worker import LLMWorker
    from maxim.utils.call_identity import CallRole
    from tests.unit.test_planning_liveness import NoneLLM, _make_mode_info, _wait_for_proposal

    llm = NoneLLM()
    worker = LLMWorker(llm=llm, stale_threshold_s=10.0, role=CallRole.AUT)
    worker.start()
    try:
        ctx = StructuredContext(timestamp=time.time())
        ctx.cli_inputs = ["what next"]
        assert worker.submit_context(
            context=ctx,
            mode=_make_mode_info(),
            autonomy_level=AutonomyLevel.AUTONOMOUS,
            internet_access=False,
            internet_policy_summary="",
            use_tool_prompting=tools,
            available_tools={"send_message", "finish_simulation"} if tools else set(),
            deliberation_available=False,
            triggering_input="what next",
            deferred_inputs=[],
            accompanying_followup=accompanying,
        )
        _wait_for_proposal(worker)
        return llm.prompts[0] if llm.prompts else ""
    finally:
        worker.stop()


def test_the_same_tick_result_is_a_typed_tool_result_section():
    """#1721 through a real worker: the result reaches the prompt under its tool's ``=== Tool Result`` header with the
    frame rule above it, and the query it answered under ``=== Original Request ===``, never as an input line."""
    from maxim.utils.content_safety import TOOL_OUTPUT_RULE

    prompt = _prompt(_view("the page said hello"))
    assert "=== Tool Result (" in prompt and "the page said hello" in prompt
    assert TOOL_OUTPUT_RULE.splitlines()[0] in prompt
    assert "=== Original Request ===" in prompt and "what was asked" in prompt
    assert prompt.index("=== Tool Result (") < prompt.index("the page said hello")


def test_a_same_tick_result_the_budget_drops_is_warned_by_shape(caplog):
    """A page larger than the budget is dropped whole, and its loss is said by tool and length, never its text."""
    import logging

    huge = "secretword " * 60_000
    with caplog.at_level(logging.WARNING, logger="maxim.agents.prompt_builder"):
        prompt = _prompt(_view(huge))
    assert "secretword secretword" not in prompt
    [warning] = [r.getMessage() for r in caplog.records if "accompanying tool result" in r.getMessage()]
    assert "tool=probe_submit" in warning and "secretword" not in warning


def test_a_request_with_no_tool_prompt_warns_it_drops_the_result(caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="maxim.agents.prompt_builder"):
        prompt = _prompt(_view("hidden result"), tools=False)
    assert "hidden result" not in prompt
    assert any("drops its accompanying tool result unshown" in r.getMessage() for r in caplog.records)


def test_a_sleeping_tick_says_the_tool_result_it_drops(monkeypatch, tmp_path, caplog):
    """#835 review (wire N5): asleep, a pending follow-up is taken by the scan and the context dropped (a tool's result
    never wakes the agent; before #835 its text could, if it held a wake word). The drop is said by shape, never its
    words."""
    import logging

    secret = "SENTINEL_SLEPT_8812"
    with caplog.at_level(logging.DEBUG):
        obs = _run(
            monkeypatch,
            tmp_path,
            hooks={0: _set_followup(result=secret)},
            state_data={"processing_state": "sleep"},
            steps=2,
        )
    assert obs.worker.submits == []
    [warning] = [r for r in caplog.records if "dropped unshown" in r.getMessage()]
    assert warning.levelno == logging.WARNING and "tool=probe_submit" in warning.getMessage()
    assert not any(secret in r.getMessage() for r in caplog.records)  # never its words, at any level


def test_a_result_made_in_the_same_pass_as_a_new_input_rides_its_request(monkeypatch, tmp_path):
    """#1721's main path (#835 review, architecture SF1), composed through the public loop: an input arrives on the
    tick's own channel while an approved action waits. Preemption finds no follow-up yet, so nothing is dropped; §4
    runs the action and queues its follow-up in the SAME pass; the gate then meets the new input and the follow-up
    together. The input's request wins and the result rides it as ``accompanying_followup`` (before #835 the
    narrowing kept only the input line and the result was never shown)."""
    from maxim.runtime import tool_dispatch
    from tests.unit.test_loop_execute_characterization import _proposal
    from tests.unit.test_loop_submit_gate_characterization import PROBE

    real = tool_dispatch.get_tool_followup_type
    monkeypatch.setattr(
        tool_dispatch,
        "get_tool_followup_type",
        lambda name, mode, overlay=None: "process" if name == PROBE else real(name, mode, overlay=overlay),
    )

    def _approved(obs):
        obs.ctrl.pending_proposal = _proposal(PROBE)

    obs = _run(monkeypatch, tmp_path, hooks={0: _approved}, inputs={0: "new words"}, steps=2)
    [sub] = obs.worker.submits
    assert sub["triggering_input"] == "new words" and sub["kw"].get("followup") is None
    riding = sub["kw"].get("accompanying_followup")
    assert riding is not None and riding.tool == PROBE, sub["kw"]
    assert obs.ctrl.pending_action_followup is None


def test_a_gate_never_both_answers_and_carries_a_follow_up():
    """#835 review (NIT): ``followup`` and ``accompanying_followup`` are exclusive by construction."""
    from maxim.runtime.loop_submit import SubmitGate

    view = _view()
    with pytest.raises(ValueError, match="never both"):
        SubmitGate(
            context=None,
            new_cli_input="x",
            is_sleeping=False,
            deferred_inputs=[],
            followup=view,
            accompanying_followup=view,
        )


def test_a_same_tick_turn_counts_the_riding_results_parent(monkeypatch, tmp_path, caplog):
    """#835 review (executor SF1, NIT1; the sim log after the logged sim), through the gate's wiring: an OPERATOR's stored input is found by the context
    scan in the same tick as the follow-up of a VOICE turn's action. The request answers the input and still submits
    VOICE (the voice ceiling and rate cap read it), and the same-tick submit says so in its own log line."""
    import logging

    from maxim.runtime.sim_adapter import NullSimulationAdapter

    sim_lines: list[tuple[str, str]] = []
    monkeypatch.setattr(
        NullSimulationAdapter, "log", lambda self, category, msg, data=None: sim_lines.append((category, msg))
    )
    stored = {"pending_user_input": "held words", "pending_user_input_origin": InputSource.OPERATOR.value}
    with caplog.at_level(logging.INFO, logger="maxim.runtime.agent_loop"):
        obs = _run(
            monkeypatch,
            tmp_path,
            hooks={0: _set_followup(origin=InputSource.VOICE)},
            amend=_ctx_add(cli_inputs=["held words"], cli_input_origins=[InputSource.OPERATOR]),
            state_data=stored,
            steps=2,
        )
    [sub] = obs.worker.submits
    assert sub["triggering_input"] == "held words" and sub["kw"]["accompanying_followup"] is not None
    assert sub["kw"]["origin"] is InputSource.VOICE
    assert "Submitted input with accompanying followup (tool=probe_submit)" in [r.getMessage() for r in caplog.records]
    # ...and the sim logs, whose text MAXIM_LOG_FILE keeps (logger lines it keeps by shape only), name it too
    assert ("EXEC", "LLM submit: held words (with tool result: probe_submit)") in sim_lines


def test_an_answer_to_a_new_input_with_a_riding_result_is_fresh():
    """#835 review (executor SF2): the sim bridge's turn settles on the answer to a fresh input; a result riding that
    request leaves it fresh. Only a request that ANSWERS a follow-up is not."""
    from maxim.runtime.loop_intake import answers_a_fresh_input

    def _answer(**request: object) -> object:
        return SimpleNamespace(original_request=SimpleNamespace(triggering_input="new words", **request))

    assert answers_a_fresh_input(_answer(followup=None, accompanying_followup=_view()))
    assert not answers_a_fresh_input(_answer(followup=_view(), accompanying_followup=None))


def test_a_minimal_context_keeps_its_new_input():
    """#835 review (executor NIT2): with no built context the loop submits a minimal one, whose input list is empty;
    a new input of that tick is seeded into it with its stored origin, so the exec agent's input window sees it."""
    from maxim.agents.bus import StructuredContext
    from maxim.runtime.loop_request import _keep_newest_cli_input

    ctx = StructuredContext(timestamp=0.0)
    _keep_newest_cli_input(ctx, [], "new words", SimpleNamespace(data={}), gate=SimpleNamespace(followup=None))
    assert ctx.cli_inputs == ["new words"] and len(ctx.cli_input_origins) == 1


def test_a_refused_riding_result_says_the_tool_did_not_run():
    """#835 review (wire N3): a hard rejection's follow-up riding a new input's request is labelled outside the frame,
    so the policy's words never read as the tool's output."""
    import dataclasses

    refused = dataclasses.replace(_view("not allowed here"), followup_type="refused")
    prompt = _prompt(refused)
    assert "Your action 'probe_submit' was REFUSED by the safety policy. It did not run." in prompt
    assert "REFUSED" not in _prompt(_view("fine"))
