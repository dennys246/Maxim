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

_GATE = pytest.mark.xfail(strict=True, raises=AssertionError, reason="#835: flips when the follow-up leaves cli_inputs")


@_GATE
def test_a_follow_up_rides_the_request_typed_never_as_an_input(monkeypatch, tmp_path):
    """The red gate: the request that answers a follow-up carries it as ``followup`` and its inputs hold no tool
    output, so the exec percept, the fallback and sleep wake-word scans and the prompt's input window never see it."""
    obs = _run(monkeypatch, tmp_path, hooks={0: _set_followup()}, steps=2)
    [sub] = obs.worker.submits
    assert not any("the result" in line for line in sub["cli_inputs"]), sub["cli_inputs"]
    followup = sub["kw"]["followup"]
    assert followup is not None and "the result" in followup.framed_result
    assert sub["triggering_input"] == "what was asked"


@_GATE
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


@_GATE
def test_a_line_shaped_like_a_follow_up_is_an_input_like_any_other():
    """The reverse defect: a person's line starting ``[ACTION_FOLLOWUP`` was read as a tool result (never unread)."""
    from maxim.runtime.loop_controller import is_unread_input

    assert is_unread_input("[ACTION_FOLLOWUP type=process]: hi", [], waiting=frozenset())


@_GATE
def test_an_observation_binds_by_its_slot_never_its_wording():
    """#1943's O7 rule is dropped (owner 2026-12-18): outside a sim an observation's text is OPERATOR, whatever it
    starts with."""
    from maxim.runtime.loop_perception import bind_observation_input

    origin = bind_observation_input({"cli_input_field": "content"}, "[ACTION_FOLLOWUP x]", sim_mode=False, clean_sim=False)
    assert origin is InputSource.OPERATOR


@_GATE
def test_a_continuation_carries_the_accompanying_result():
    """A deliberation continuation of a same-tick request renders the same result (cycle 1's request's view)."""
    from maxim.runtime.loop_request import _carried

    view = object()
    request = SimpleNamespace(triggering_input="q", accompanying_followup=view, followup=None)
    assert _carried(SimpleNamespace(original_request=request)).get("accompanying_followup") is view


@_GATE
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
