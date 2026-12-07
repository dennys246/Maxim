"""Guard for the 2026-08-04 live crash: typed input while a confirmation
was pending killed the agentic loop with UnboundLocalError.

``handle_confirmation`` imported ``display_status`` INSIDE the approve
branch's try-block — a Python scoping trap: any import anywhere in a
function makes the name local to the WHOLE function, so the cancel and
modification branches (which run when the user types "no" or free text)
raised ``UnboundLocalError: cannot access local variable 'display_status'``
before the import ever executed. Live session 2026-08-04 16:57-17:02: an
LLM-hallucinated ``adjust_yaw`` parked an approval prompt; the user typed
"Maxim can you focus on sounds"; the modification branch crashed the loop.

These tests drive the cancel and modification branches directly on a
minimally-constructed LoopController — they fail with UnboundLocalError
on the pre-fix code (verified)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock


from maxim.agents.llm_types import LLMProposal
from maxim.runtime.loop_controller import LoopController
from maxim.runtime.loop_types import PendingConfirmation
from maxim.utils.input_source import InputSource


def _controller():
    from maxim.runtime.executor import Executor

    state = MagicMock()
    state.data = {}
    # spec=Executor, and its operational mode said (#963: loop_state.operational_mode refuses a non-str answer).
    executor = MagicMock(spec=Executor)
    executor.effective_operational_mode.return_value = None
    ctrl = LoopController(
        agent=MagicMock(),
        environment=MagicMock(),
        state=state,
        memory=MagicMock(),
        decision_engine=MagicMock(),
        executor=executor,
        autonomy_controller=MagicMock(**{"approved_action_denial.return_value": None}),
    )
    # record_outcome sinks wired later in production bootstrap:
    ctrl.context_pool = MagicMock()
    ctrl.recent_outcomes = []
    ctrl.pending_confirmation = PendingConfirmation.from_proposal(
        LLMProposal(
            origin=InputSource.OPERATOR,  # a typed turn's proposal (#1729)
            request_id="r-scope",
            action={"tool_name": "adjust_yaw", "params": {}},
            reasoning="test",
            strategy_used=None,
            confidence=0.9,
            mode_goal_achieved=False,
        )
    )
    return ctrl


def _run() -> SimpleNamespace:
    """The run's two callables the handler takes (#1133); the cancel branch books through ``book_refusal``."""
    return SimpleNamespace(execute_and_learn=MagicMock(), book_refusal=MagicMock())


class TestConfirmationBranchScope:
    def test_modification_branch_does_not_crash(self):
        """Free text while a confirmation is pending = modification request.
        Pre-fix: UnboundLocalError on display_status → loop death."""
        ctrl = _controller()
        run = _run()
        assert (
            ctrl.handle_confirmation(
                "Maxim can you focus on sounds",
                execute_and_learn=run.execute_and_learn,
                book_refusal=run.book_refusal,
                observation={},
                sim=MagicMock(),
                book_machine_refusal=MagicMock(),
                answer_source=InputSource.OPERATOR,
            )
            is True
        )
        assert ctrl.pending_confirmation is None
        assert "pending_modification" in ctrl.state.data

    def test_cancel_branch_does_not_crash(self):
        ctrl = _controller()
        run = _run()
        assert (
            ctrl.handle_confirmation(
                "no",
                execute_and_learn=run.execute_and_learn,
                book_refusal=run.book_refusal,
                observation={},
                sim=MagicMock(),
                book_machine_refusal=MagicMock(),
                answer_source=InputSource.OPERATOR,
            )
            is True
        )
        assert run.book_refusal.call_args.kwargs["error"] == "User rejected this action"
        run.execute_and_learn.assert_not_called()
        assert ctrl.pending_confirmation is None
