"""A batched autonomy rejection books as §4's hard rejection does (#1550), and a dispatch gate's refusal shares §4's
refusal follow-up cap (#1549).

Owner decisions 2026-11-27:
- #1550: a parallel-batch action the autonomy controller rejects is booked like §4's hard rejection: an autonomy
  audit entry (``action_type="rejected"``), the "Rejected by autonomy:" label, and its NAc negative (#1185 keeps it).
- #1549: after N consecutive gate refusals the turn ends, reusing §4's cap (#1413, ``MAX_REJECTION_FOLLOWUPS``),
  not a new mechanism. Before, a ``process`` tool's follow-up fired on every gate refusal, so a model that kept
  naming a refused tool was re-asked without end; the ``max_consecutive_failures`` violation stopped nothing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.unit.test_loop_execute_characterization import OTHER, PROBE, _proposal, _run

GONE = OTHER  # a registered probe the executor's REAL mode gate refuses (ToolErrorKind.MODE; patched below)


# ── #1550: the parallel batch ────────────────────────────────────────────────


class _Refusing:
    """An autonomy controller that refuses every action and records what is logged."""

    def __init__(self) -> None:
        self.logged: list[dict[str, Any]] = []

    def can_execute_action(self, action: dict[str, Any], confidence: float | None = None) -> tuple[bool, str]:
        return False, "forbidden here"

    def log_action(self, **kw: Any) -> None:
        self.logged.append(kw)


def test_a_batched_autonomy_rejection_is_audited_labelled_and_books_nac() -> None:
    from maxim.runtime import tool_dispatch

    autonomy, executor, recent, nac = _Refusing(), MagicMock(), [], MagicMock()
    executor.effective_operational_mode.return_value = "active"  # what the audit's mode reads (#963)
    action = {"tool_name": PROBE, "params": {"n": 1}}
    results, _ = tool_dispatch.execute_parallel_actions(
        agent_id="a1550",
        actions=[action],
        executor=executor,
        autonomy_controller=autonomy,
        confidence=0.9,
        reasoning="because",
        recent_outcomes=recent,
        max_recent=10,
        llm_worker=None,
        context_pool=MagicMock(),
        nac=nac,
    )
    executor.execute.assert_not_called()  # refused: the tool never ran
    assert [(kw["action_type"], kw["action"]) for kw in autonomy.logged] == [("rejected", action)]
    assert results[0]["error"] == "Rejected by autonomy: forbidden here"
    assert recent[-1]["error"] == "Rejected by autonomy: forbidden here" and recent[-1]["refused"] is False
    assert nac.method_calls, "the batched rejection books its NAc negative, as §4's hard rejection does (#1185)"


# ── #1549: the cap, through the REAL loop ────────────────────────────────────


def _gate_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, script: dict[int, Any], steps: int) -> Any:
    """The REAL loop (the §4 characterization driver). The executor's mode gate refuses GONE (an unregistered name
    never reaches §4: the intake drops it), and GONE asks for a ``process`` follow-up, the type that fired on every
    refusal before #1549. Returns (obs, what the cap returned per call)."""
    from maxim.runtime import loop_execute, tool_dispatch
    from maxim.runtime.executor import Executor

    real_denial = Executor._mode_denial
    monkeypatch.setattr(
        Executor,
        "_mode_denial",
        lambda self, name: f"{name} is not allowed in this mode" if name == GONE else real_denial(self, name),
    )

    real_type = tool_dispatch.get_tool_followup_type
    monkeypatch.setattr(
        tool_dispatch,
        "get_tool_followup_type",
        lambda name, mode, overlay=None: "process" if name == GONE else real_type(name, mode, overlay=overlay),
    )
    capped: list[Any] = []
    real_cap = loop_execute.cap_gate_refusal

    def _spy(*a: Any, **k: Any) -> Any:
        capped.append(real_cap(*a, **k))
        return capped[-1]

    monkeypatch.setattr(loop_execute, "cap_gate_refusal", _spy)
    obs = _run(monkeypatch, tmp_path, script, steps=steps)
    assert obs.error is None
    return obs, capped


def test_a_model_that_keeps_naming_a_refused_tool_gets_two_re_plans_then_the_turn_ends(monkeypatch, tmp_path):
    from maxim.runtime.tool_dispatch import MAX_REJECTION_FOLLOWUPS

    obs, capped = _gate_loop(monkeypatch, tmp_path, {k: _proposal(GONE, rid=f"g{k}") for k in range(4)}, steps=5)
    assert obs.executed == []
    assert [f is not None for f in capped] == [True] * MAX_REJECTION_FOLLOWUPS + [False, False]
    for followup in capped[:MAX_REJECTION_FOLLOWUPS]:
        assert followup.followup_type == "refused" and followup.tool == GONE
        assert "did not run" in followup.result and followup.original_query == "hello"
    assert [o["refused"] for o in obs.ctrl.recent_outcomes] == [True] * 4  # booked as gate refusals, no NAc
    assert "not allowed in this mode" in capped[0].result  # the gate's own words reach the model


def test_an_action_that_runs_breaks_the_chain(monkeypatch, tmp_path):
    script = {0: _proposal(GONE), 1: _proposal(GONE), 2: _proposal(PROBE), 3: _proposal(GONE)}
    obs, capped = _gate_loop(monkeypatch, tmp_path, script, steps=5)
    assert obs.executed == [(PROBE, {"n": 1})]
    assert [f is not None for f in capped] == [True, True, True]  # the run in between restarts the count


# ── #1549: one chain for both refusal kinds (the shared cap, directly) ───────


def _ctrl(outcomes: list[dict[str, Any]], followups: int) -> Any:
    executor = MagicMock()
    executor.effective_operational_mode.return_value = "active"
    return SimpleNamespace(
        recent_outcomes=outcomes,
        rejection_followups=followups,
        rejection_turn="hello",
        executor=executor,
        state=SimpleNamespace(data={"mode": "active"}),
    )


def test_a_gate_refusal_after_capped_hard_rejections_ends_the_turn_with_no_second_record() -> None:
    from maxim.runtime.tool_dispatch import MAX_REJECTION_FOLLOWUPS, cap_gate_refusal

    hard = {"tool": PROBE, "success": False, "error": "Rejected by autonomy: x", "refused": False}
    gate = {"tool": GONE, "success": False, "error": "not registered", "refused": True}
    ctrl = _ctrl([hard, gate], MAX_REJECTION_FOLLOWUPS)
    action = {"tool_name": GONE, "params": {}}
    assert cap_gate_refusal(ctrl, aut_mode="llm-primary", proposal=None, action=action, error="x") is None
    ctrl.executor.record_block.assert_not_called()  # the executor already recorded the refused call


def test_a_gate_refusal_after_an_action_that_ran_starts_a_new_chain() -> None:
    from maxim.runtime.tool_dispatch import MAX_REJECTION_FOLLOWUPS, cap_gate_refusal

    ran = {"tool": PROBE, "success": True, "error": None, "refused": False}
    gate = {"tool": GONE, "success": False, "error": "not registered", "refused": True}
    ctrl = _ctrl([ran, gate], MAX_REJECTION_FOLLOWUPS)
    followup = cap_gate_refusal(
        ctrl, aut_mode="llm-primary", proposal=None, action={"tool_name": GONE}, error="see https://x.test/a?k=1"
    )
    assert followup is not None and ctrl.rejection_followups == 1
    assert "x.test/a?k=1" not in followup.result  # the gate's text is redacted, as every outcome sink is (#1801)


def test_in_substrate_primary_a_gate_refusal_leaves_no_follow_up() -> None:
    from maxim.runtime.tool_dispatch import cap_gate_refusal

    ctrl = _ctrl([{"refused": True}], 0)
    assert cap_gate_refusal(ctrl, aut_mode="substrate-primary", proposal=None, action={}, error="x") is None
    assert ctrl.rejection_followups == 0


def test_a_hard_rejection_at_the_cap_still_writes_its_blocked_record_when_the_action_has_no_params() -> None:
    """The shared cap's ``block_params=None`` means "no record", so §4 must pass ``{}`` for an action with no
    ``params``: before the extraction it always recorded the block (#1413), which settles a Talk turn."""
    from maxim.runtime.tool_dispatch import MAX_REJECTION_FOLLOWUPS, book_hard_rejection

    hard = {"tool": PROBE, "success": False, "error": "Rejected by autonomy: x", "refused": False}
    ctrl = _ctrl([hard], MAX_REJECTION_FOLLOWUPS)
    ctrl.max_recent_outcomes, ctrl.llm_worker, ctrl.context_pool = 10, None, None
    proposal = SimpleNamespace(reasoning="", cluster_id=None, clusters=None, triggering_input="hello")
    followup = book_hard_rejection(
        ctrl=ctrl,
        autonomy_controller=_Refusing(),
        rec_outcome=lambda **_k: None,
        agent_id="a1549",
        nac=None,
        aut_mode="llm-primary",
        proposal=proposal,
        action={"tool_name": PROBE},
        reason="forbidden here",
        confidence=0.9,
        active_goal=None,
    )
    assert followup is None
    ctrl.executor.record_block.assert_called_once_with(PROBE, "Rejected by autonomy: forbidden here", {})
