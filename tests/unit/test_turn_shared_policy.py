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


class TestTimedCaller:
    """The timed router call (``turn/timeout.py::TimedCaller``, out of ``LLMWorker._call_llm_with_timeout``): the
    bare arm's loop calls it with its own role, stop event and in-flight registry."""

    @staticmethod
    def _caller(stop_event=None, role=None):
        import threading

        from maxim.utils.call_identity import CallRole

        tracked: list = []
        untracked: list = []
        caller = timeout.TimedCaller(
            role=role or CallRole.AGENT,
            stop_event=stop_event or threading.Event(),
            track_cancel=tracked.append,
            untrack_cancel=untracked.append,
        )
        return caller, tracked, untracked

    def test_the_call_runs_in_a_copy_carrying_the_role_the_cancel_event_and_the_allowance(self) -> None:
        from maxim.utils.call_identity import CallRole, claim_call_role
        from maxim.utils.cancellation import abandons_on_stop, current_cancel_event

        seen: dict = {}

        def fn(prompt, *, request_context=None, extra=None):
            import threading

            seen.update(
                prompt=prompt,
                role=claim_call_role(),
                cancel=current_cancel_event(),
                abandons=abandons_on_stop(),
                context=request_context,
                extra=extra,
                thread=threading.current_thread(),
            )
            return {"ok": True}

        caller, tracked, untracked = self._caller(role=CallRole.NARRATOR)
        result = caller.call_with_timeout(fn, "p", timeout_s=5.0, request_context={"lane": "large"}, extra=1)
        assert result == {"ok": True}
        assert seen["prompt"] == "p" and seen["extra"] == 1
        assert seen["role"] is CallRole.NARRATOR
        assert seen["context"] == {"lane": "large", "allowed_s": 5.0}
        assert seen["abandons"] is True
        assert tracked == untracked == [seen["cancel"]] and not seen["cancel"].is_set()
        assert seen["thread"].daemon and seen["thread"].name.startswith("LLMCall_")  # its own daemon thread (#1902)
        assert current_cancel_event() is None and abandons_on_stop() is False  # the bindings are reset

    def test_a_timeout_sets_the_cancel_event_and_answers_timed_out(self) -> None:
        import threading

        from maxim.utils.cancellation import current_cancel_event

        release = threading.Event()
        events: list = []

        def fn(*, request_context=None):
            events.append(current_cancel_event())
            release.wait(5.0)

        caller, tracked, untracked = self._caller()
        try:
            assert caller.call_with_timeout(fn, timeout_s=0.5) is timeout.TIMED_OUT
            assert events and events[0].is_set(), "the orphan's cancel event must be set before it is dropped"
            assert tracked == untracked == events
        finally:
            release.set()

    def test_a_stop_abandons_the_call_and_answers_none(self) -> None:
        import threading

        stop = threading.Event()
        release = threading.Event()
        events: list = []

        def fn(*, request_context=None):
            from maxim.utils.cancellation import current_cancel_event

            events.append(current_cancel_event())
            stop.set()
            release.wait(5.0)

        caller, _tracked, untracked = self._caller(stop_event=stop)
        try:
            assert caller.call_with_timeout(fn, timeout_s=30.0) is None
            assert events[0].is_set() and untracked == events
        finally:
            release.set()

    def test_a_process_stop_abandons_a_call_whose_event_the_caller_never_registered(self) -> None:
        """Delta round 2: the call is marked as abandoning on the process stop itself (the router runs it inline), so
        ``call_with_timeout`` registers the caller's stop event for the call; an unregistered event would leave the
        stop waiting out ``timeout_s``. Afterwards the registration is dropped again."""
        import threading
        import time as _time

        from maxim.utils.cancellation import clear_stop_request, request_stop
        from maxim.utils.deadline import Deadline

        stop = threading.Event()
        release = threading.Event()

        def fn(*, request_context=None):
            request_stop("test", Deadline.after(5))
            release.wait(10.0)

        caller, _tracked, _untracked = self._caller(stop_event=stop)
        started = _time.monotonic()
        try:
            assert caller.call_with_timeout(fn, timeout_s=30.0) is None
            assert _time.monotonic() - started < 5.0 and stop.is_set()
        finally:
            release.set()
            clear_stop_request()
        later = threading.Event()
        caller, _tracked, _untracked = self._caller(stop_event=later)
        assert caller.call_with_timeout(lambda *, request_context=None: "ok", timeout_s=5.0) == "ok"
        request_stop("test", Deadline.after(5))
        try:
            assert not later.is_set(), "the event stays registered only for the call"
        finally:
            clear_stop_request()

    def test_a_call_made_under_a_requested_stop_sends_nothing(self) -> None:
        """Delta round 3: an already-requested process stop sets the event at registration, and the call returns None
        without starting the router call (the AUT's worker gates the same way before calling)."""
        import threading

        from maxim.utils.cancellation import clear_stop_request, request_stop
        from maxim.utils.deadline import Deadline

        calls: list = []
        stop = threading.Event()
        caller, tracked, _untracked = self._caller(stop_event=stop)
        request_stop("test", Deadline.after(5))
        try:
            assert caller.call_with_timeout(lambda **kw: calls.append(kw), timeout_s=5.0) is None
        finally:
            clear_stop_request()
        assert calls == [] and tracked == [] and stop.is_set()

    def test_an_error_reaches_the_caller_after_the_cleanup(self) -> None:
        def fn(*, request_context=None):
            raise RuntimeError("backend down")

        caller, tracked, untracked = self._caller()
        with pytest.raises(RuntimeError, match="backend down"):
            caller.call_with_timeout(fn, timeout_s=5.0)
        assert tracked == untracked and len(tracked) == 1

    def test_the_role_is_type_checked_at_construction(self) -> None:
        import threading

        with pytest.raises(TypeError, match="CallRole"):
            timeout.TimedCaller(role="aut", stop_event=threading.Event(), track_cancel=print, untrack_cancel=print)  # type: ignore[arg-type]


class TestCapCtrl:
    """``turn.refusal.CapCtrl`` names exactly what ``capped_execute_and_learn`` reads on its ``ctrl`` (delta round
    Arch S2): a duck with ONLY those attributes (``__slots__``, so any other read raises) runs the cap to its end."""

    @staticmethod
    def _duck_type():
        import typing

        from maxim.turn.refusal import CapCtrl

        names = sorted(
            n for n in dir(CapCtrl) if not n.startswith("_") and isinstance(getattr(CapCtrl, n, None), property)
        ) + sorted(typing.get_type_hints(CapCtrl))
        return type("Duck", (), {"__slots__": tuple(names)}), names

    def test_the_protocol_lists_the_seven_attributes(self) -> None:
        _duck, names = self._duck_type()
        assert sorted(names) == [
            "autonomy_controller",
            "executor",
            "recent_outcomes",
            "rejection_followups",
            "rejection_turn",
            "rejection_turn_origin",
            "state",
        ]

    def test_a_duck_with_only_those_attributes_runs_the_cap_to_the_end(self) -> None:
        from maxim.runtime.tool_dispatch import ExecutionOutcome, capped_execute_and_learn
        from maxim.tools.base import ToolErrorKind, ToolOutput
        from maxim.utils.input_source import InputSource

        duck_type, _names = self._duck_type()
        booked: list = []
        blocks: list = []
        ctrl = duck_type()
        ctrl.recent_outcomes = [{"refused": True}]
        ctrl.autonomy_controller = SimpleNamespace(book_voice_dispatch=booked.append)
        ctrl.executor = SimpleNamespace(
            effective_operational_mode=lambda: "active", record_block=lambda *a, **k: blocks.append(a)
        )
        ctrl.state = SimpleNamespace(data={"mode": "observe"})
        ctrl.rejection_followups = 0
        ctrl.rejection_turn = "hi"
        ctrl.rejection_turn_origin = InputSource.OPERATOR
        refusal = ToolOutput(success=False, error="no", error_kind=ToolErrorKind.MODE)

        def learn(**_kw):
            return ExecutionOutcome(
                success=False, raised=False, result=refusal, output=None, error="no", result_str=None, followup=None
            )

        followups = []
        for _ in range(3):
            out = capped_execute_and_learn(learn, ctrl=ctrl, aut_mode="llm-primary", action={"tool_name": "bash"})
            followups.append(out.followup is not None)
        assert followups == [True, True, False] and ctrl.rejection_followups == 2
        assert booked == [InputSource.UNKNOWN] * 3


class TestFollowupNamesTheToolThatRan:
    """D9 (B2 #1352): the respond and engage follow-ups said "You completed an internet search" for every tool.
    A search tool keeps that text byte for byte (its goldens: test_turn_policy_characterization.py); any other
    tool, and a follow-up naming no tool, is described as itself."""

    @staticmethod
    def _prompt(kind: str, tool: str) -> str:
        from maxim.time.agent_time import NO_CALENDAR
        from maxim.turn.followup import FollowupView, build_followup_prompt
        from maxim.utils.input_source import InputSource

        view = FollowupView(
            followup_type=kind,
            tool=tool,
            mode="active",
            framed_result="<<FRAMED>>",
            query="find the file",
            query_origin=InputSource.OPERATOR,
        )
        return build_followup_prompt(view, port=NO_CALENDAR)

    @pytest.mark.parametrize("kind", ["respond", "engage", "mystery"])
    def test_a_non_search_tool_is_never_called_an_internet_search(self, kind: str) -> None:
        prompt = self._prompt(kind, "read_file")
        assert "internet search" not in prompt
        assert "search" not in prompt.lower()
        assert "You just executed 'read_file'." in prompt  # process_prompt's phrasing, which the roster guard reads
        assert "Results from read_file:" in prompt

    @pytest.mark.parametrize("kind", ["respond", "engage"])
    def test_a_follow_up_naming_no_tool_says_your_last_tool(self, kind: str) -> None:
        prompt = self._prompt(kind, "")
        assert "internet search" not in prompt
        assert "You just executed your last tool." in prompt
        assert "Results from your last tool:" in prompt

    @pytest.mark.parametrize("tool", ["internet_search", "web_search"])
    @pytest.mark.parametrize("kind", ["respond", "engage"])
    def test_a_search_tool_keeps_its_search_wording(self, kind: str, tool: str) -> None:
        prompt = self._prompt(kind, tool)
        assert "completed an internet search." in prompt
        assert "\nSearch Results:\n" in prompt


class TestRetryLimitCap:
    """D9 (owner decision 2026-12-24): a "yes" doubles the limit the timed-out call ran under, capped at the
    LLM-call timeout's maximum, so repeated retries cannot grow it without bound."""

    def test_yes_doubles_up_to_the_maximum(self) -> None:
        assert timeout.new_time_limit("yes", "yes", 300.0) == 600.0
        assert timeout.new_time_limit("yes", "yes", 1200.0) == 1800.0
        assert timeout.new_time_limit("yes", "yes", 1800.0) == 1800.0

    def test_a_minutes_answer_is_unchanged(self) -> None:
        assert timeout.new_time_limit(None, "10", 1800.0) == 600.0


class TestFallbackQuestionTypeMatch:
    """D9: question words match at a word boundary; a configured type ending in a non-word character keeps its
    prefix match (its own end is the boundary)."""

    @pytest.mark.parametrize(
        "q_types, text, expected",
        [
            ({"can you ": "CAN {question}"}, "can you help", "CAN can you help"),
            ({"what": "WHAT {question}"}, "whatever you like", None),
            ({"what": "WHAT {question}"}, "what's up", "WHAT what's up"),
        ],
        ids=["trailing-space-key", "not-a-prefix", "contraction"],
    )
    def test_configured_types(self, monkeypatch: pytest.MonkeyPatch, q_types: dict, text: str, expected: str) -> None:
        monkeypatch.setattr(fallback, "get_fallback_responses", lambda: {"question_types": q_types, "generic": "GEN"})
        out = fallback.generate_llm_fallback(
            SimpleNamespace(triggering_input=text, context=SimpleNamespace(cli_inputs=[]))
        )
        assert out["params"]["message"] == (expected if expected is not None else "GEN")
