"""Characterization of ``start_simulation_mode``'s stdin phase (P6, §10) before it moves (#1839 PR B).

``docs/plans/orchestrator_simrun_approach.md`` §6: characterization tests for the moved code land in their own
commit first, and take the moved block to 80% line coverage. The golden's ``stdin`` arm
(``test_orchestrator_characterization_golden.py``) already pins ``/status``, ``/pause``, paused free text, ``/resume``,
running free text and ``/cancel`` through the line reader; this file pins every other operator command and branch.

HOW. The REAL ``start_simulation_mode`` runs offline (the golden harness's pieces: ``FakeRouter``, ``_GlobalState``),
a one-turn pre-campaign run that the runner ends. The run's two readers are replaced at the import site the phase
reads them from (``_SEAM``) by recording fakes, which capture the run's OWN ``_process_line`` closure (and its
``_stdin_reader_line``) and return at the run's stop. The tests then drive that shipped closure line by line, after
the run has ended, over the run's own bridge, narrator source and prompt handler (read from the closure's cells).
Nothing here copies the command parser.

Two runs, module-scoped: non-interactive (``InteractiveMode.OFF``, the line reader) and interactive (``ON``, the raw
reader, a recording display, and an interactive DM campaign whose runner is faked, so ``_dm_thread`` exists and its
start can be ordered against the reader's).

Changed after the move (#1839 PR B, its own commit): ``/new`` and ``/display`` with no argument used to miss the
``"/new "``/``"/display "`` prefixes (the line is stripped before the match) and go out to the narrator as free text
(``USER GUIDANCE: /new``). They now reach their own branches, and each shows its usage.
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from maxim.simulation import operator_input as _seam  # noqa: E402  (the module P6 reads its readers from)
from maxim.utils.input_source import InputSource  # noqa: E402

_ONE_TURN = [{"text": "You wake in a quiet room.", "phase": "intro"}]


class _Display:
    """An active display that records every call; ``log_count``/``page_height`` are real ints for the post-sim block."""

    log_count = 0
    page_height = 10

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)

        def record(*a: Any, **k: Any) -> None:
            self.calls.append((name, a, k))

        return record


class _FocusDisplay:
    """The display's focus API as ``interactive/display.py::MaximDisplay`` has it (roster, focused agent, cycling)."""

    def __init__(self, roster: list[str], focused: str | None = None) -> None:
        self.agent_roster = roster
        self.focused_agent = focused
        self.calls: list[tuple[str, Any]] = []

    def focus_next(self) -> None:
        self.calls.append(("focus_next", None))
        self.focused_agent = self.agent_roster[0]

    def focus_prev(self) -> None:
        self.calls.append(("focus_prev", None))
        self.focused_agent = self.agent_roster[-1]

    def focus_agent(self, name: str) -> bool:
        self.calls.append(("focus_agent", name))
        if name.lower() == "all":
            self.focused_agent = None
            return True
        if name in self.agent_roster:
            self.focused_agent = name
            return True
        return False


class _NoFocusDisplay:
    """A display without ``focus_agent`` (the ``/focus`` usage fallback)."""

    agent_roster: list[str] = []
    focused_agent = None


def _run(work: Path, *, interactive: bool) -> dict[str, Any]:
    """One real run with the stdin phase's readers faked; every global it touches is restored before it returns."""
    from tests._child_env import drop_maxim_overrides
    from tests.unit._orch_harness import FakeRouter, _GlobalState, assert_this_checkout

    assert_this_checkout()
    import maxim.runtime.lane_backends as LB
    from maxim.models.language.cancellation import reset_shutdown
    from maxim.simulation import campaign_runner
    from maxim.simulation import orchestrator as orch
    from maxim.simulation import sim_logger as SL
    from maxim.utils.paths import _reset_caches

    rec: dict[str, Any] = {"line_reader": [], "raw_reader": [], "starts": [], "emits": [], "statuses": []}
    rec["summaries"] = []
    display = _Display() if interactive else None
    orig_status, orig_summary = SL.display_status, SL.display_summary
    orig_start = threading.Thread.start

    def fake_line_reader(**kwargs: Any) -> None:
        rec["line_reader"].append({"kwargs": kwargs, "thread": threading.current_thread().name})
        kwargs["stop_event"].wait(timeout=120)

    def fake_raw_reader(**kwargs: Any) -> None:
        rec["raw_reader"].append({"kwargs": kwargs, "thread": threading.current_thread().name})
        kwargs["stop_event"].wait(timeout=120)

    def fake_dm(**kwargs: Any) -> dict[str, Any]:
        rec["dm"] = {"thread": threading.current_thread().name, "prompt_handler": kwargs["prompt_handler"]}
        return {"campaign": {"finish_reason": "all_encounters_complete"}}  # DMRuntime.get_rollup()'s completed shape

    def emit(text: str, color_key: str | None = None) -> None:
        rec["emits"].append((text, color_key))  # recorded only: a fake display has no ``log``

    def status(message: str) -> None:
        rec["statuses"].append(message)
        orig_status(message)

    def summary(lines: list[str]) -> None:
        rec["summaries"].append(list(lines))
        orig_summary(lines)

    def start(self: threading.Thread) -> None:
        rec["starts"].append(self.name)
        orig_start(self)

    patches = [
        (_seam, "read_operator_lines", fake_line_reader),
        (_seam, "stdin_reader_raw", fake_raw_reader),
        # the interactive run is the interactive chat at a terminal; the plain run's stdin is a pipe (#1944)
        (_seam, "typed_at_terminal", lambda: interactive),
        (orch, "read_post_sim_goal_raw", lambda **_k: ""),
        (campaign_runner, "run_dm_campaign", fake_dm),
        (SL, "_emit", emit),
        (SL, "display_status", status),
        (SL, "display_summary", summary),
        (threading.Thread, "start", start),
        (LB, "build_primary_router", lambda *a, **k: (FakeRouter("precampaign"), None)),
    ]
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    state = _GlobalState()
    prev_display = SL.get_active_display()
    kwargs: dict[str, Any] = {}
    if interactive:  # an interactive DM campaign: its thread is built, and started after the reader (§9, §10)
        kwargs["dm_campaign"] = SimpleNamespace(name="p6", goal="p6", encounters=[], seed=0)
    try:
        drop_maxim_overrides(os.environ)
        os.environ.update(MAXIM_SIM_HARD_ABORT="0", MAXIM_DATA_HOME=str(work / "data"))
        os.environ.pop("TERM_PROGRAM", None)
        _reset_caches()
        os.chdir(work)
        sys.stdin = io.StringIO("")  # never a TTY: the post-sim block never reads a goal
        SL.reset_sim_display_state()
        SL.set_interactive_mode(SL.InteractiveMode.ON if interactive else SL.InteractiveMode.OFF)
        if display is not None:
            SL.set_active_display(display)
        reset_shutdown()
        for obj, name, replacement in patches:
            setattr(obj, name, replacement)
        rec["result"] = orch.start_simulation_mode(
            goal="check one short turn", max_turns=3, sandbox_backend="tmpdir", pre_campaign_turns=_ONE_TURN, **kwargs
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(t.name == "sim.stdin" for t in threading.enumerate()):
            time.sleep(0.05)
    finally:
        for obj, name, orig in saved:
            setattr(obj, name, orig)
        SL.set_active_display(prev_display)
        state.restore()
    rec["display"] = display
    reader = (rec["raw_reader"] if interactive else rec["line_reader"])[0]["kwargs"]
    rec["process_line"] = reader["_process_line" if interactive else "process_line"]
    fn = rec["process_line"]
    rec["cells"] = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__ or ())))
    rec["reader_kwargs"] = reader
    return rec


@pytest.fixture(scope="module")
def plain_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _run(tmp_path_factory.mktemp("p6_plain"), interactive=False)


@pytest.fixture(scope="module")
def interactive_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _run(tmp_path_factory.mktemp("p6_interactive"), interactive=True)


class _Drive:
    """Drives the run's own ``_process_line`` after the run, recording what each line reaches."""

    def __init__(self, rec: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        from maxim.simulation import conversational_source as conv_mod
        from maxim.simulation import sim_logger as SL

        self.rec = rec
        self.cells = rec["cells"]
        self.bridge = self.cells["bridge"]
        self.narrator = self.cells["orchestrator_source"]
        self.injects: list[tuple[str, str, dict[str, Any]]] = []
        self.tiers: list[str] = []
        rec["emits"].clear()
        rec["statuses"].clear()
        rec["summaries"].clear()

        def inject(source: Any, text: str, *a: Any, **k: Any) -> None:
            who = "aut" if source is self.bridge.percept_source else "narrator" if source is self.narrator else "?"
            self.injects.append((who, text, k))

        def inject_typed_line(source: Any, text: str, *a: Any, **k: Any) -> None:
            inject(source, text, *a, **{**k, "typed_line": True})  # OPERATOR + the prefetch mark (#1342 item 2)

        monkeypatch.setattr(conv_mod.ConversationalSource, "inject_cli", inject)
        monkeypatch.setattr(conv_mod.ConversationalSource, "inject_typed_line", inject_typed_line)
        monkeypatch.setattr(SL, "set_display_tier", lambda tier: self.tiers.append(tier))
        self.SL = SL

    def __call__(self, line: str) -> bool:
        return self.rec["process_line"](line)

    @property
    def emits(self) -> list[tuple[str, str | None]]:
        return self.rec["emits"]

    def with_display(self, display: Any) -> None:
        self.SL.set_active_display(display)


@pytest.fixture
def plain(plain_run: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:
    drive = _Drive(plain_run, monkeypatch)
    stop, operator_stop = plain_run["reader_kwargs"]["stop_event"], plain_run["reader_kwargs"]["operator_stop"]
    yield drive
    drive.with_display(None)
    if drive.bridge.paused:
        drive.bridge.pause_gate.resume()
    stop.set()
    operator_stop.clear()


@pytest.fixture
def interactive(interactive_run: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:
    drive = _Drive(interactive_run, monkeypatch)
    yield drive
    drive.with_display(None)


# ── the reader the phase starts, and when ─────────────────────────────────────────────────────────


@pytest.mark.timeout(180)
def test_a_non_interactive_run_reads_operator_lines_on_its_own_thread(plain_run: dict[str, Any]) -> None:
    from maxim.simulation import orchestrator as orch
    from maxim.simulation.stdin_lines import OperatorLines

    assert plain_run["raw_reader"] == []
    (call,) = plain_run["line_reader"]
    assert call["thread"] == "sim.stdin"
    kwargs = call["kwargs"]
    assert set(kwargs) == {
        "lines",
        "stop_event",
        "operator_stop",
        "sim_prompt_handler",
        "process_line",
        "stop_by_operator",
    }
    assert isinstance(kwargs["lines"], OperatorLines)
    assert kwargs["stop_by_operator"] is orch._stop_by_operator
    assert kwargs["sim_prompt_handler"] is None  # interactive OFF: no SimPromptHandler
    assert kwargs["process_line"].__name__ == "_process_line"
    assert plain_run["cells"]["_is_interactive"] is False
    assert "sim.stdin" in plain_run["starts"] and "sim.dm" not in plain_run["starts"]
    assert not any(text.startswith("Interactive mode:") for text, _ in plain_run["emits"])


@pytest.mark.timeout(180)
def test_an_interactive_run_starts_the_raw_reader_then_the_dm_thread(interactive_run: dict[str, Any]) -> None:
    from maxim.simulation import orchestrator as orch

    assert interactive_run["line_reader"] == []
    (call,) = interactive_run["raw_reader"]
    assert call["thread"] == "sim.stdin"
    kwargs = call["kwargs"]
    assert kwargs["_stop_by_operator"] is orch._stop_by_operator
    assert kwargs["_sim_prompt_handler"] is not None
    assert interactive_run["cells"]["_is_interactive"] is True
    starts = interactive_run["starts"]
    assert "sim.stdin" in starts and "sim.dm" in starts
    assert starts.index("sim.stdin") < starts.index("sim.dm"), starts
    assert interactive_run["dm"]["thread"] == "sim.dm"
    assert interactive_run["dm"]["prompt_handler"] is kwargs["_sim_prompt_handler"]


@pytest.mark.timeout(180)
def test_the_raw_readers_fallback_is_the_line_reader_over_the_same_closure(
    interactive_run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from maxim.simulation.stdin_lines import OperatorLines

    kwargs = interactive_run["raw_reader"][0]["kwargs"]
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(_seam, "read_operator_lines", lambda **k: seen.append(k))
    kwargs["_stdin_reader_line"]()
    (call,) = seen
    assert isinstance(call["lines"], OperatorLines)
    assert call["process_line"] is kwargs["_process_line"]
    assert call["sim_prompt_handler"] is kwargs["_sim_prompt_handler"]
    assert call["stop_event"] is kwargs["stop_event"] and call["operator_stop"] is kwargs["operator_stop"]


@pytest.mark.timeout(180)
def test_an_interactive_run_shows_the_input_hint(interactive_run: dict[str, Any]) -> None:
    display = interactive_run["display"]
    assert ("set_prompt", ("Type to talk to the agent (Enter to send) | /cancel to stop",), {}) in display.calls
    hints = [text for text, key in interactive_run["emits"] if text.startswith("Interactive mode:")]
    assert len(hints) == 1 and "/help for more" in hints[0]


# ── the operator commands ─────────────────────────────────────────────────────────────────────────


@pytest.mark.timeout(180)
def test_an_empty_line_does_nothing(plain: Any) -> None:
    assert plain("") is False
    assert plain("   ") is False
    assert plain.injects == [] and plain.emits == [] and plain.rec["statuses"] == []


@pytest.mark.timeout(180)
@pytest.mark.parametrize("command", ["/stop", "/quit", "/CANCEL"])
def test_stop_and_quit_stop_the_run_as_cancel_does(plain: Any, command: str) -> None:
    kwargs = plain.rec["reader_kwargs"]
    kwargs["stop_event"].clear()
    kwargs["operator_stop"].clear()
    assert plain(command) is True
    assert plain.rec["summaries"] == [["Simulation cancelled by user."]]
    assert kwargs["stop_event"].is_set() and kwargs["operator_stop"].is_set()
    assert plain.injects == []


@pytest.mark.timeout(180)
def test_new_with_a_goal_hands_the_narrator_the_new_goal(plain: Any) -> None:
    assert plain("/new  ask about the weather ") is False
    assert plain.injects == [
        (
            "narrator",
            "NEW SIMULATION GOAL: ask about the weather\nSwitch to testing this new objective. "
            "Previous findings are still in your context.",
            # #1944: the line reader with no TTY behind it is no typed channel, so the goal is not stamped OPERATOR;
            # it binds UNKNOWN, neither the sim's nor a verified person's (owner decision 2026-12-15, #1944 PR B3)
            {"salience": 1.0, "novelty": 1.0, "origin": InputSource.UNKNOWN},
        )
    ]
    assert plain.rec["statuses"] == ["New goal: ask about the weather"]


@pytest.mark.timeout(180)
@pytest.mark.parametrize("line", ["/new", "/new   ", "/NEW"])
def test_new_without_a_goal_shows_the_usage(plain: Any, line: str) -> None:
    """Before #1839 PR B's fix this went out as ``USER GUIDANCE: /new`` (the stripped line missed ``"/new "``)."""
    assert plain(line) is False
    assert plain.injects == []
    assert plain.rec["statuses"] == []
    assert plain.emits == [("Usage: /new <goal>", "turn")]


@pytest.mark.timeout(180)
def test_report_asks_the_narrator_for_an_interim_report(plain: Any) -> None:
    assert plain("/report") is False
    assert plain.injects == [
        (
            "narrator",
            "Generate an interim report of your findings so far using analyze_results, then present it with respond.",
            {"salience": 0.9, "novelty": 0.5},  # Maxim's own words, never stamped OPERATOR (#1944)
        )
    ]
    assert plain.rec["statuses"] == ["Report requested..."]


@pytest.mark.timeout(180)
@pytest.mark.parametrize("tier", ["clean", "BIO", "debug"])
def test_display_with_a_valid_tier_switches_it(plain: Any, tier: str) -> None:
    assert plain(f"/display {tier}") is False
    assert plain.tiers == [tier.lower()]
    assert plain.emits == [(f"Display switched to: {tier.lower()}", "turn")]


@pytest.mark.timeout(180)
def test_display_with_an_invalid_tier_shows_the_usage(plain: Any) -> None:
    assert plain("/display loud") is False
    assert plain.tiers == []
    assert plain.emits == [("Usage: /display clean|bio|debug", "turn")]


@pytest.mark.timeout(180)
@pytest.mark.parametrize("line", ["/display", "/display   "])
def test_display_without_a_tier_shows_the_usage(plain: Any, line: str) -> None:
    """Before #1839 PR B's fix this went out as ``USER GUIDANCE: /display``."""
    assert plain(line) is False
    assert plain.tiers == [] and plain.injects == []
    assert plain.emits == [("Usage: /display clean|bio|debug", "turn")]


@pytest.mark.timeout(180)
def test_focus_without_a_display_says_it_needs_one(plain: Any) -> None:
    plain.with_display(None)
    assert plain("/focus next") is False
    assert plain.emits == [("/focus requires interactive display", "turn")]


@pytest.mark.timeout(180)
def test_focus_without_an_argument_shows_the_roster(plain: Any) -> None:
    plain.with_display(_FocusDisplay(["AUT", "ORCH"], focused="AUT"))
    assert plain("/focus") is False
    assert plain.emits == [("Focused: AUT", "turn"), ("Agents: ALL, AUT, ORCH", "turn")]


@pytest.mark.timeout(180)
def test_focus_without_an_argument_or_a_roster_says_none_registered(plain: Any) -> None:
    plain.with_display(_FocusDisplay([]))
    assert plain("/focus") is False
    assert plain.emits == [("Focused: ALL", "turn"), ("No agents registered yet", "turn")]


@pytest.mark.timeout(180)
def test_focus_next_and_prev_cycle_through_the_display(plain: Any) -> None:
    display = _FocusDisplay(["AUT", "ORCH"])
    plain.with_display(display)
    assert plain("/focus NEXT") is False
    assert plain("/focus prev") is False
    assert display.calls == [("focus_next", None), ("focus_prev", None)]
    assert plain.emits == [("Focused: AUT", "turn"), ("Focused: ORCH", "turn")]


@pytest.mark.timeout(180)
def test_focus_on_a_name_or_all_goes_through_focus_agent(plain: Any) -> None:
    display = _FocusDisplay(["AUT", "ORCH"], focused="AUT")
    plain.with_display(display)
    assert plain("/focus ORCH") is False
    assert plain("/focus ALL") is False
    assert display.calls == [("focus_agent", "ORCH"), ("focus_agent", "ALL")]
    assert plain.emits == [("Focused: ORCH", "turn"), ("Focused: ALL", "turn")]


@pytest.mark.timeout(180)
def test_focus_on_an_unknown_agent_names_the_known_ones(plain: Any) -> None:
    display = _FocusDisplay(["AUT", "ORCH"])
    plain.with_display(display)
    assert plain("/focus nobody") is False
    assert display.calls == [("focus_agent", "nobody")]
    assert plain.emits == [("Unknown agent 'nobody'. Known: ALL, AUT, ORCH", "turn")]


@pytest.mark.timeout(180)
def test_focus_on_a_display_without_focus_agent_shows_the_usage(plain: Any) -> None:
    plain.with_display(_NoFocusDisplay())
    assert plain("/focus AUT") is False
    assert plain.emits == [("Usage: /focus [<name>|all|next|prev]", "turn")]


@pytest.mark.timeout(180)
def test_help_prints_the_keybindings_and_commands(plain: Any) -> None:
    assert plain("/HELP") is False
    texts = [text for text, _ in plain.emits]
    assert texts[0] == "--- Keybindings ---"
    assert any(t.startswith("  /display <tier>") for t in texts)
    assert any("/focus" in t for t in texts)
    assert {key for _, key in plain.emits} == {"info"}
    assert plain.injects == []


# ── free text ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.timeout(180)
def test_free_text_while_running_is_the_narrators_guidance(plain: Any) -> None:
    assert plain("ask it about lanterns") is False
    assert plain.injects == [
        (
            "narrator",
            "USER GUIDANCE: ask it about lanterns",
            {"salience": 0.7, "novelty": 0.6, "origin": InputSource.UNKNOWN},  # no TTY: UNKNOWN (#1944 PR B3)
        )
    ]
    assert plain.emits == []


@pytest.mark.timeout(180)
def test_free_text_while_paused_goes_to_the_aut(plain: Any) -> None:
    assert plain.bridge.pause_gate.pause()
    assert plain("hello there") is False
    # no TTY: UNKNOWN (#1944 PR B3)
    assert plain.injects == [("aut", "hello there", {"salience": 0.9, "novelty": 0.8, "origin": InputSource.UNKNOWN})]
    assert plain.emits == [("You: hello there", "user")]


@pytest.mark.timeout(180)
def test_free_text_in_an_interactive_run_goes_to_the_aut(interactive: Any) -> None:
    """The interactive chat at a terminal: a typed line (``inject_typed_line``: OPERATOR, marked for prefetch, #1944
    and #1342 item 2). The same run with a piped stdin is pinned in ``test_prefetch_origin_gate.py``
    (``test_a_line_without_a_typed_terminal_does_not_prefetch``) and ``test_interactive_off_prompts_1944.py``."""
    assert not interactive.bridge.paused
    assert interactive("hello there") is False
    assert interactive.injects == [("aut", "hello there", {"salience": 0.9, "novelty": 0.8, "typed_line": True})]
    assert interactive.emits == [("You: hello there", "user")]


@pytest.mark.timeout(180)
def test_free_text_answers_a_pending_prompt(interactive: Any) -> None:
    from maxim.interactive.prompts import PromptRequest, PromptType

    handler = interactive.cells["_sim_prompt_handler"]
    stop = interactive.rec["reader_kwargs"]["stop_event"]
    answers: list[Any] = []
    stop.clear()  # the run has ended; a set stop would make the prompt return at once
    try:
        asker = threading.Thread(
            target=lambda: answers.append(
                handler.prompt(
                    PromptRequest(
                        prompt_type=PromptType.SINGLE_CHOICE,
                        question="Your name?",
                        options=("Ada", "Bob"),
                        timeout_sec=30,
                    )
                )
            ),
            name="p6-asker",
            daemon=True,
        )
        asker.start()
        deadline = time.monotonic() + 10
        while not handler.has_pending_prompt and time.monotonic() < deadline:
            time.sleep(0.01)
        assert handler.has_pending_prompt
        interactive.emits.clear()
        evidence = interactive.cells["count_operator_injection"].__self__
        before = evidence._operator_injections
        assert interactive("Ada") is False
        asker.join(timeout=10)
    finally:
        stop.set()
    assert [a.value for a in answers] == ["Ada"]
    assert evidence._operator_injections == before + 1  # counted once, by the reader, not again at delivery (B3)
    assert interactive.injects == []  # the answer goes to the prompt, not to a source
    assert interactive.emits == [("You: Ada", "user")]


@pytest.mark.timeout(180)
def test_every_line_the_reader_takes_counts_on_the_runs_evidence(plain: Any) -> None:
    """#1944 PR B3: the reader counts each line it takes in the run's ``operator_injections``, a command that injects
    nothing included (an overcount, which fails closed); an empty line is not taken."""
    from maxim.simulation.run_evidence import RunEvidence

    counted = plain.cells["count_operator_injection"]
    assert isinstance(counted.__self__, RunEvidence) and counted.__func__ is RunEvidence.count_operator_injection
    before = counted.__self__._operator_injections
    for line in ("ask it about lanterns", "/status", "   "):
        plain(line)
    assert counted.__self__._operator_injections == before + 2


@pytest.mark.timeout(180)
def test_the_runs_sim_prompt_handler_counts_on_the_runs_evidence(interactive_run: dict[str, Any]) -> None:
    """#1944 PR B3: the SimPromptHandler the run built counts each delivered answer on the run's own record (the one
    the operator's reader counts on), through the orchestrator's ``_aut_prompting``."""
    cells = interactive_run["cells"]
    on_answer = cells["_sim_prompt_handler"]._on_answer
    assert on_answer is not None and on_answer.__self__ is cells["count_operator_injection"].__self__


@pytest.mark.timeout(180)
def test_both_runs_ended_without_an_error(plain_run: dict[str, Any], interactive_run: dict[str, Any]) -> None:
    for rec in (plain_run, interactive_run):
        assert rec["result"].finish_reason != "error", rec["result"].finish_reason
