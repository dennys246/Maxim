"""Direct tests of the ``maxim.turn`` functions the bare-LLM arm calls with its own state (B2 #1352).

``test_turn_policy_characterization.py`` pins the AUT's behaviour through the OLD names (the wrappers in ``runtime`` and
``agents``); this file calls the shared functions themselves, with plain values, the way a second loop does.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from maxim.turn import fallback, planning, timeout

# ── turn.timeout ─────────────────────────────────────────────────────────────


class TestMachineAnswer:
    def test_yes_while_under_the_cap_then_no_with_the_detail(self) -> None:
        reported: list[str] = []
        retries, answers = 0, []
        for _ in range(4):
            answer, retries = timeout.machine_answer(retries, report_exhausted=reported.append)
            answers.append(answer)
        assert answers == ["yes", "yes", "no", "no"]
        assert retries == timeout.MACHINE_TIMEOUT_RETRIES == 2  # the "no" leaves the count standing
        assert (
            reported
            == ["the LLM timed out 3 times in a row; the loop stopped retrying (it answered its own prompt)"] * 2
        )

    def test_a_yes_reports_nothing(self) -> None:
        def _fail(detail: str) -> None:
            raise AssertionError(detail)

        assert timeout.machine_answer(1, report_exhausted=_fail) == ("yes", 2)


class TestAfterLlmTurn:
    @pytest.mark.parametrize("reasoning", ["llm_timeout", "llm_fallback"])
    def test_a_failed_turn_counts_and_keeps_the_machine_count(self, reasoning: str) -> None:
        assert timeout.after_llm_turn(reasoning, 3) == (4, False)

    @pytest.mark.parametrize("reasoning", ["", "picked a tool", "multi_step_continuation"])
    def test_an_answered_turn_resets_both(self, reasoning: str) -> None:
        assert timeout.after_llm_turn(reasoning, 3) == (0, True)


class TestTimeoutRetryDecision:
    @pytest.mark.parametrize(
        "answer, response, expected",
        [
            ("no", "no", (timeout.DECLINE, None)),
            ("no", "5", (timeout.DECLINE, None)),  # a "no" wins over a number
            ("yes", "yes", (timeout.RETRY, 600.0)),
            (None, "2", (timeout.RETRY, 120)),
            (None, "11", (timeout.REASK, None)),
            (None, "later", (timeout.REASK, None)),
        ],
    )
    def test_the_verdicts(self, answer: str | None, response: str, expected: tuple[str, float | None]) -> None:
        assert timeout.timeout_retry_decision(answer, response, 300.0) == expected

    def test_the_reask_names_every_answer_it_reads(self) -> None:
        assert "'yes'" in timeout.TIMEOUT_RETRY_REASK and "(1-10)" in timeout.TIMEOUT_RETRY_REASK
        assert "'no'" in timeout.TIMEOUT_RETRY_REASK


class TestTimeoutRetryAction:
    def test_the_action_carries_the_prompt_the_request_and_the_limit(self) -> None:
        request = object()
        action = timeout.timeout_retry_action(
            "what is the weather like on the far side of the moon today", 300.0, request
        )
        assert action == {
            "tool_name": "respond",
            "params": {
                "message": "I ran out of time processing 'what is the weather like on the far side of the mo' "
                "(took longer than 300s). Would you like me to try again with more time? Type 'yes' to double my "
                "time limit, a number of minutes from 1 to 10 (e.g. '2'), or 'no'."
            },
            "_timeout_retry": True,
            "_original_request": request,
            "_timeout_s": 300.0,
        }

    def test_no_input_reads_your_request(self) -> None:
        assert "processing 'your request'" in timeout.timeout_retry_message(None, 60.0)


# ── turn.fallback ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "response, lost",
    [(None, True), ({}, True), ("", True), ("{}", True), (["x"], True), ({"action": {}}, False)],
)
def test_reply_is_lost(response: object, lost: bool) -> None:
    assert fallback.reply_is_lost(response) is lost


# ── turn.planning: dropped proposals ─────────────────────────────────────────


def _proposal(reasoning: str = "", tool: str | None = "respond") -> SimpleNamespace:
    return SimpleNamespace(reasoning=reasoning, action={"tool_name": tool} if tool is not None else None)


class TestProposalIsDropped:
    def test_a_lost_reply_is_dropped_whatever_the_roster(self) -> None:
        assert planning.proposal_is_dropped(_proposal("llm_fallback"), None)
        assert planning.proposal_is_dropped(_proposal("llm_fallback"), {"respond"})

    def test_an_unregistered_tool_is_dropped(self) -> None:
        assert planning.proposal_is_dropped(_proposal(tool="fly"), {"respond"})
        assert not planning.proposal_is_dropped(_proposal(tool="respond"), {"respond"})

    def test_the_unavailable_marker_an_empty_name_and_no_roster_are_kept(self) -> None:
        from maxim.simulation.sinks import LLM_UNAVAILABLE

        assert not planning.proposal_is_dropped(_proposal(tool=LLM_UNAVAILABLE), {"respond"})
        assert not planning.proposal_is_dropped(_proposal(tool=""), {"respond"})
        assert not planning.proposal_is_dropped(_proposal(tool=None), {"respond"})
        assert not planning.proposal_is_dropped(_proposal(tool="fly"), None)


class TestClassifyDropped:
    def test_a_lost_reply_is_a_wedged_turn_with_no_tool(self) -> None:
        assert planning.classify_dropped(_proposal("llm_fallback")) == planning.DropVerdict(
            reason="fallback_proposal_dropped", exhausted_status="llm_wedged", failed_tool=None, is_parse_failure=True
        )

    def test_an_unregistered_tool_is_a_planning_failure_naming_it(self) -> None:
        assert planning.classify_dropped(_proposal(tool="fly")) == planning.DropVerdict(
            reason="unregistered_tool_proposed",
            exhausted_status="planning_failed",
            failed_tool="fly",
            is_parse_failure=False,
        )

    def test_an_action_that_is_not_a_dict_names_no_tool(self) -> None:
        verdict = planning.classify_dropped(SimpleNamespace(reasoning="", action="respond"))
        assert verdict.failed_tool == "" and verdict.reason == "unregistered_tool_proposed"


# ── turn.caps: the same-tool cap over its own state ──────────────────────────


class TestSameToolCap:
    def _call(self, counters, action, outcomes):
        from maxim.turn.caps import same_tool_cap

        executor = SimpleNamespace(permits=lambda _t: True)
        autonomy = SimpleNamespace(forbids_tool=lambda _t: False)
        sim = SimpleNamespace(log=lambda *_a: None)
        return same_tool_cap(
            counters,
            action=action,
            executor=executor,
            autonomy_controller=autonomy,
            sim=sim,
            recent_outcomes=outcomes,
            max_recent_outcomes=10,
            get_all_tools=lambda: {"probe", "other"},
        )

    def test_the_counters_are_the_state_and_the_sixth_identical_call_is_capped(self) -> None:
        from maxim.turn.caps import MAX_CONSECUTIVE_SAME_TOOL, SameToolCounters

        counters, outcomes = SameToolCounters(), []
        action = {"tool_name": "probe", "params": {"n": 1}}
        results = [self._call(counters, action, outcomes) for _ in range(MAX_CONSECUTIVE_SAME_TOOL + 1)]
        assert results == [False] * MAX_CONSECUTIVE_SAME_TOOL + [True]
        assert (counters.tool, counters.count, counters.content_hash) == ("", 0, 0)  # reset at the cap
        assert outcomes[-1]["error"] == "consecutive_tool_cap" and "Available tools: other" in outcomes[-1]["result"]

    def test_different_params_restart_the_count(self) -> None:
        from maxim.turn.caps import SameToolCounters

        counters = SameToolCounters()
        self._call(counters, {"tool_name": "probe", "params": {"n": 1}}, [])
        self._call(counters, {"tool_name": "probe", "params": {"n": 1}}, [])
        assert (counters.tool, counters.count) == ("probe", 2)
        self._call(counters, {"tool_name": "probe", "params": {"n": 2}}, [])
        assert (counters.tool, counters.count) == ("probe", 1)

    def test_the_state_has_slots_only(self) -> None:
        from maxim.turn.caps import SameToolCounters

        with pytest.raises(AttributeError):
            SameToolCounters().extra = 1  # type: ignore[attr-defined]


class TestCorrections:
    """D8 (owner 2026-12-23): the retry corrections live in ``turn/corrections.py``; ``prompt_builder`` re-exports the
    same objects, so the worker's gate and both prompt paths read one table."""

    def test_prompt_builder_re_exports_the_moved_objects(self) -> None:
        from maxim.agents import prompt_builder
        from maxim.turn import corrections

        for name in (
            "PLANNING_CORRECTIONS",
            "build_planning_correction",
            "build_followup_retry_correction",
            "build_failed_tools_section",
            "_echoes_rejected_names",
        ):
            assert getattr(prompt_builder, name) is getattr(corrections, name), name

    def test_the_worker_gates_on_the_moved_table(self) -> None:
        from maxim.agents import llm_worker
        from maxim.turn.corrections import PLANNING_CORRECTIONS

        assert llm_worker.PLANNING_CORRECTIONS is PLANNING_CORRECTIONS

    def test_a_duck_request_renders_the_latest_correction(self) -> None:
        from types import SimpleNamespace

        from maxim.turn.corrections import build_followup_retry_correction

        request = SimpleNamespace(
            available_tools={"say", "look"},
            failed_tools=[],
            planning_corrections=["proposal_not_ready_to_act", "proposal_without_action"],
        )
        assert build_followup_retry_correction(request) == (
            "=== Correction ===\nYour last answer called no tool. Every answer must call exactly one of your tools: "
            "'look', 'say'."
        )
