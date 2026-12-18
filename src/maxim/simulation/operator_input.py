"""The operator's input for a simulation run: the stdin reader thread, its command parser and the interactive hint.

Moved verbatim out of ``orchestrator.py::start_simulation_mode`` by the decomposition's §10 stdin slice (#1839 PR B,
``docs/plans/orchestrator_simrun_approach.md``, its P6): :func:`start_operator_input` is that phase's text at its
original indentation. It takes each local the text reads as a keyword-only parameter under the local's own name
(strict rule (d)), so the moved text reads exactly the names it read in the run, and it returns the two locals the run
reads afterwards, which ``start_simulation_mode`` unpacks into their original names. ``_display_status_counts`` and
``_emit_help`` moved with it: the phase was their only caller.

The readers it starts live in ``stdin_lines.py`` (the line reader) and ``tty_stdin.py`` (the TTY raw-mode reader);
this module binds them at import time, so a test that fakes a reader patches it HERE.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable

from maxim.interactive.prompts import stdin_origin, typed_at_terminal
from maxim.simulation.sim_abort import SetupAbort
from maxim.simulation.sim_teardown import JOIN_STDIN_READER
from maxim.simulation.stdin_lines import OperatorLines, read_operator_lines
from maxim.simulation.tty_stdin import stdin_reader_raw
from maxim.utils.input_source import InputSource


@dataclass(frozen=True)
class OperatorInput:
    """The stdin phase's results that ``start_simulation_mode`` reads later (the stall detector's and the tail's).

    In-process only, never persisted or sent, like ``SimTail``: one field is a live thread. So the CC3 forward-compat
    rule for frozen dataclasses (docs/agents/persistence-config.md §3) does not apply: there is no stored or wire shape
    to evolve. Frozen so the run's handles cannot be swapped after the phase returns."""

    is_interactive: bool
    stdin_thread: threading.Thread


def start_operator_input(
    *,
    setup_abort: SetupAbort,
    _dm_error: list[Exception],
    _dm_thread: threading.Thread | None,
    _emit: Any,
    _sim_prompt_handler: Any,
    _stop_by_operator: Any,
    bridge: Any,
    display_status: Any,
    display_summary: Any,
    get_active_display: Any,
    operator_stop: threading.Event,
    orchestrator_source: Any,
    stop_event: threading.Event,
    count_operator_injection: Callable[[], None] | None,
) -> OperatorInput:
    """Start the run's stdin reader (the raw reader when interactive, else the line reader) and then the interactive
    DM campaign's thread, and show the interactive hint. ``start_simulation_mode``'s P6, verbatim, plus the run's
    ``setup_abort`` ledger, on which each thread is armed once started, with ``_dm_error`` for the DM thread's join
    (#1839 PR B). The operator's own text (``/new``'s goal, a free line) is stamped ``origin=OPERATOR`` only when a
    person can type it (``_typed_by``: ``typed_at_terminal``, #1944), else UNKNOWN (owner, 2026-12-15, #1944 PR B3:
    piped text is neither the sim's nor a person's); the ``SYSTEM: ...`` lines Maxim writes for
    ``/pause``, ``/resume`` and ``/report`` are never stamped. Each line taken counts on the run's evidence
    (``count_operator_injection``, required: the record's counter, or None for a run without one; #1944 PR B3). A free line handed to the agent in the interactive chat
    (interactive AND typed) goes through ``inject_typed_line``, marked for speculative prefetch (#1342 item 2)."""
    # ── Start stdin reader thread ────────────────────────────────────────
    from maxim.simulation.sim_logger import get_interactive_mode, InteractiveMode

    _is_interactive = get_interactive_mode() == InteractiveMode.ON
    _typed_by = stdin_origin(typed_at_terminal(), typed=InputSource.OPERATOR)

    def _process_line(line: str) -> bool:
        """Process a completed line of user input. Returns True to break the loop."""
        line = line.strip()
        if not line:
            return False
        if count_operator_injection is not None:  # every line, commands included: an overcount fails closed
            count_operator_injection()

        # Slash commands always take priority, even during a pending prompt.
        if line.lower() in ("/cancel", "/stop", "/quit"):
            display_summary(["Simulation cancelled by user."])
            _stop_by_operator(stop_event, operator_stop)
            return True
        elif line.lower() == "/pause":
            if bridge.pause_gate.pause():  # every dispatch to the AUT is held until /resume (#1262)
                orchestrator_source.inject_cli(
                    "SYSTEM: User paused the simulation. STOP all probing. "
                    "Do NOT call send_message or any other tool. "
                    "Wait silently until the user resumes.",
                    salience=1.0,
                    novelty=1.0,
                )
                display = get_active_display()
                if display is not None:
                    display.set_status(status="PAUSED")
                _emit("Simulation paused — type to talk to the agent, /resume to continue", "turn")
        elif line.lower() == "/resume":
            if bridge.pause_gate.resume():
                orchestrator_source.inject_cli(
                    "SYSTEM: User resumed the simulation. Continue probing.",
                    salience=1.0,
                    novelty=0.8,
                )
                display = get_active_display()
                if display is not None:
                    display.set_status(status="")
                _emit("Simulation resumed", "turn")
        elif line.lower() == "/new" or line.lower().startswith("/new "):
            new_goal = line[5:].strip()
            if new_goal:
                orchestrator_source.inject_cli(
                    f"NEW SIMULATION GOAL: {new_goal}\n"
                    f"Switch to testing this new objective. "
                    f"Previous findings are still in your context.",
                    salience=1.0,
                    novelty=1.0,
                    origin=_typed_by,
                )
                display_status(f"New goal: {new_goal}")
            else:
                _emit("Usage: /new <goal>", "turn")
        elif line.lower() == "/status":
            _display_status_counts(bridge, display_status)
        elif line.lower() == "/report":
            orchestrator_source.inject_cli(
                "Generate an interim report of your findings so far "
                "using analyze_results, then present it with respond.",
                salience=0.9,
                novelty=0.5,
            )
            display_status("Report requested...")
        elif line.lower() == "/display" or line.lower().startswith("/display "):
            tier_name = line[9:].strip().lower()
            if tier_name in ("clean", "bio", "debug"):
                from maxim.simulation.sim_logger import set_display_tier

                set_display_tier(tier_name)
                _emit(f"Display switched to: {tier_name}", "turn")
            else:
                _emit("Usage: /display clean|bio|debug", "turn")
        elif line.lower().startswith("/focus"):
            # Portable agent-focus command — Shift+arrows are stripped on
            # macOS Terminal.app and several other terminals, so a slash
            # command guarantees focus switching always works.  Accepts
            # an explicit nickname, ``all`` to clear, ``next``/``prev``
            # to cycle, or no argument to show the roster.
            arg = line[len("/focus") :].strip()
            display_obj = get_active_display()
            if display_obj is None:
                _emit("/focus requires interactive display", "turn")
            elif not arg:
                roster = getattr(display_obj, "agent_roster", []) or []
                cur = getattr(display_obj, "focused_agent", None)
                _emit(f"Focused: {cur or 'ALL'}", "turn")
                if roster:
                    _emit("Agents: ALL, " + ", ".join(roster), "turn")
                else:
                    _emit("No agents registered yet", "turn")
            elif arg.lower() == "next":
                display_obj.focus_next()
                _emit(f"Focused: {getattr(display_obj, 'focused_agent', None) or 'ALL'}", "turn")
            elif arg.lower() == "prev":
                display_obj.focus_prev()
                _emit(f"Focused: {getattr(display_obj, 'focused_agent', None) or 'ALL'}", "turn")
            elif hasattr(display_obj, "focus_agent"):
                ok = display_obj.focus_agent(arg)
                if ok:
                    _emit(f"Focused: {arg if arg.lower() != 'all' else 'ALL'}", "turn")
                else:
                    roster = getattr(display_obj, "agent_roster", []) or []
                    _emit(f"Unknown agent {arg!r}. Known: ALL, {', '.join(roster)}", "turn")
            else:
                _emit("Usage: /focus [<name>|all|next|prev]", "turn")
        elif line.lower() == "/help":
            _emit_help(_emit)
        else:
            # If the agent is waiting for user input via request_interaction,
            # forward non-command text to the prompt handler.
            if _sim_prompt_handler is not None and _sim_prompt_handler.has_pending_prompt:
                _sim_prompt_handler.deliver_response(line, count=False)  # counted above
                _emit(f"You: {line}", "user")
            # When interactive or paused, free text goes directly
            # to the AUT as a user percept (conversational input).
            elif _is_interactive and _typed_by is InputSource.OPERATOR:
                # the interactive chat's typed line: OPERATOR, the one sim line prefetch may run for (#1342 item 2)
                bridge.percept_source.inject_typed_line(line, salience=0.9, novelty=0.8)
                _emit(f"You: {line}", "user")
            elif _is_interactive or bridge.paused:
                bridge.percept_source.inject_cli(line, salience=0.9, novelty=0.8, origin=_typed_by)
                _emit(f"You: {line}", "user")
            else:
                orchestrator_source.inject_cli(
                    f"USER GUIDANCE: {line}",
                    salience=0.7,
                    novelty=0.6,
                    origin=_typed_by,
                )
        return False

    def _stdin_reader_line() -> None:
        """Fallback line-based stdin reader for non-TTY environments; the run's stop ends it (#1541)."""
        read_operator_lines(
            lines=OperatorLines(sys.stdin, stop_event),
            stop_event=stop_event,
            operator_stop=operator_stop,
            sim_prompt_handler=_sim_prompt_handler,
            process_line=_process_line,
            stop_by_operator=_stop_by_operator,
        )

    _stdin_target = (
        functools.partial(
            stdin_reader_raw,
            stop_event=stop_event,
            operator_stop=operator_stop,
            _sim_prompt_handler=_sim_prompt_handler,
            _process_line=_process_line,
            _stdin_reader_line=_stdin_reader_line,
            _stop_by_operator=_stop_by_operator,
            get_active_display=get_active_display,
        )
        if _is_interactive
        else _stdin_reader_line
    )
    stdin_thread = threading.Thread(target=_stdin_target, name="sim.stdin", daemon=True)
    stdin_thread.start()
    setup_abort.arm(JOIN_STDIN_READER, stdin_thread)

    # Start the DM campaign thread AFTER the stdin reader is running
    # so SimPromptHandler.prompt() can receive deliver_response() calls.
    if _dm_thread is not None:
        setup_abort.start_dm_thread(_dm_thread, _dm_error)

    if _is_interactive:
        _show_interactive_hint(get_active_display, _emit)
    return OperatorInput(is_interactive=_is_interactive, stdin_thread=stdin_thread)


def _show_interactive_hint(get_active_display: Any, _emit: Any) -> None:
    """The interactive input hint (moved verbatim out of :func:`start_operator_input`, rule T for #1944 PR B3, paying
    for its ``operator_injections`` count)."""
    # Show input hint when interactive mode is on
    display = get_active_display()
    if display is not None:
        display.set_prompt("Type to talk to the agent (Enter to send) | /cancel to stop")
    _emit(
        "Interactive mode: type to talk to the agent | arrows scroll | Shift+arrows switch agent | Option+/-  resize | /help for more",
        "turn",
    )


def _emit_help(_emit: Any) -> None:
    """The ``/help`` command's text (moved verbatim out of ``start_simulation_mode``, rule T for #1839 PR A, paying
    for the tail's new ``SimTail`` keywords: the two agents and the spawn tool)."""
    # macOS Terminal.app strips Shift+arrow modifiers before
    # delivery, so the Shift+Left/Right keybinding silently
    # doesn't fire there.  Detect the platform and render a
    # platform-correct hint, but always advertise /focus as the
    # portable fallback.
    import sys as _sys

    _shift_arrows_unreliable = _sys.platform == "darwin" and os.environ.get("TERM_PROGRAM") in (
        "Apple_Terminal",
        None,
    )
    _emit("--- Keybindings ---", "info")
    _emit("  Up/Down         Scroll log (or thinking panel when expanded)", "info")
    _emit("  Left            Page up in log", "info")
    _emit("  Right           Jump to bottom / collapse thinking panel", "info")
    if _shift_arrows_unreliable:
        _emit(
            "  Shift+Left/Right  Cycle agent focus — NOT reliable in macOS Terminal.app; use /focus instead",
            "info",
        )
    else:
        _emit("  Shift+Left/Right  Cycle agent focus (or use /focus)", "info")
    _emit("  Option+=        Expand thinking panel (arrows switch to it)", "info")
    _emit("  Option+-        Shrink thinking panel (arrows revert to log)", "info")
    _emit("--- Commands ---", "info")
    _emit("  /cancel         End simulation", "info")
    _emit("  /new <goal>     Start new scenario", "info")
    _emit("  /pause /resume  Pause/resume orchestrator", "info")
    _emit("  /status         Show pipeline state", "info")
    _emit("  /report         Request interim analysis", "info")
    _emit("  /display <tier> Switch display (clean|bio|debug)", "info")
    _emit("  /focus [name]   Focus agent log filter (portable; works on macOS)", "info")
    _emit("  /help           Show this help", "info")


def _display_status_counts(bridge: Any, display_status: Any) -> None:
    """The ``/status`` command's counts (moved out of ``start_simulation_mode``, rule T for #1185): turns, the
    agent's actions and how many were blocked, synthetic markers left out (``ActionRecord.is_synthetic``)."""
    display_status(f"Turns: {bridge.turn_count}")
    actions = bridge.get_agent_actions()
    display_status(f"Actions: {len(actions)}")
    display_status(f"Blocked: {len([a for a in actions if a.blocked])}")
