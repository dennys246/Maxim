"""The agent loop's source text, wherever in the loop's modules it lives (1.3.2 decomposition, slice 0).

Source pins that assert "the loop's code contains X" read the loop through these helpers rather than
``inspect.getsource(agent_loop.run_agentic_loop)``, so a slice that moves a block from
``runtime/agent_loop.py`` into a ``runtime/loop_<concern>.py`` module (the decomposition's flat layout,
owner decision 2026-10-05) keeps the pin green without editing it -- while deleting the code still
fails it. A pin about ONE function's body (an ordering inside it, an AST of that function) does NOT
use these: a slice that moves that code must update the pin consciously.

Resolved from THIS file's path, never ``maxim.__file__``: an installed editable package can shadow a
worktree, and the text that must be pinned is this checkout's.

The glob takes in EVERY ``runtime/loop_*.py`` and, since B2 #1352 moved the turn policy out of them, every
``turn/*.py``. It already includes three modules that predate the
decomposition: ``loop_controller.py``, ``loop_state.py`` and ``loop_types.py``. A "contains X" pin
therefore also matches X there, and a text pin can also hit X's own ``def`` line or a helper: prefer
a call-site form of the string, or ``loop_call_count`` (an AST count of CALLS) -- the slice-0
deletion probe found five pins that had gone vacuous that way.

Function-specific pins (update consciously, by owning slice). These read one function's body (an
ordering, a region split, an AST of that function) and are NOT routed through this helper. Since
bounded_stop.md §3 step 0 the loop's body is ``_run_agentic_loop_body`` (``run_agentic_loop`` is a thin
wrapper), and every pin below reads the body:

  - ``test_substrate_action_budget.py::TestWiringPins::test_substrate_branch_consults_gate_before_proposing``
    (gate before propose inside §6b): reads ``loop_substrate.substrate_tick`` since slice 3, and pins one
    ``substrate_tick(`` call inside ``_run_agentic_loop_body``'s ``_substrate_tick_due`` branch.
  - ``test_planning_liveness.py::test_idle_gate_uses_exact_worker_state`` and
    ``::test_completed_state_is_active_until_proposal_poll`` (§0.6 idle gate): read
    ``loop_gates.pre_tick_gate`` since slice 2 (the first also pins one ``pre_tick_gate(`` call in the loop).
  - ``test_experience_clock.py::_loop_calls`` / ``_setup_calls`` / ``_gate_calls`` (ASTs of
    ``_run_agentic_loop_body``, ``loop_setup.build_loop_run`` and ``loop_gates.pre_tick_gate``: one
    ``_loop_bio_handles``, in the setup since slice 1; one ``_loop_live_tick`` carrying the setup's driver,
    in the pre-tick gate since slice 2, which the loop calls with ``experience_driver=_loop_xclock``).
  - ``test_planning_liveness.py::TestLoopWiringPins`` ``loop_src`` pins: ``test_single_gate_covers_every_failure_site``
    (the gate definition, read from ``loop_setup._planning_liveness_gate`` since slice 1, the loop's
    use of ``run.planning_liveness_on``); ``test_exhaustion_raises_after_teardown`` (raise after
    ``_end_bio_session``; the teardown and the raise stayed in the loop in slices 1 and 2 -- the gate
    returns ``GateOutcome.EXHAUSTED`` and the loop sets its flag -- so the pin is unchanged);
    ``test_proposal_time_stamped_on_any_proposal`` (the proposal poll stamps it): reads
    ``loop_intake.take_llm_proposal`` since slice 6 (§2, 1.3.6), and pins the stamp after the poll.
  - ``test_planning_liveness.py::test_bad_tool_name_is_recorded_for_correction`` (§2 region): reads
    ``loop_intake._drop_skipped_fallback`` (the sim fallback drop) since slice 6.
  - ``test_console_tool_allowlist.py::TestRosterAdvertisesOnlyPermittedTools::test_agent_loop_filters_the_advertised_roster_through_permits``,
    its ordering half (SEM union, then Wire 3, then the permits filter, before ``last_surfaced_tools`` and the
    descriptions): reads ``loop_request._surface_tools`` and ``loop_request.submit_tick`` since slice 7b.
  - ``test_talk_roster_1412.py::test_both_roster_sites_in_the_loop_use_the_one_filter`` (two ``_advertisable_tools(``
    calls, no inline ``executor.permits(t)``): reads ``loop_execute._same_tool_cap`` (§4's loop-cap message) since
    slice 8, plus ``loop_request._surface_tools`` (§6's roster) since slice 7b.
  - ``test_wm_percept_framing_1519.py::test_a_model_proposed_tool_name_is_cleaned_before_any_system_note`` (every
    name in the cap note's f-string goes through ``safe_tool_name``) and
    ``::test_safe_tool_name_is_capped_and_the_cap_lists_only_real_names`` (the cap lists only real names): read the
    whole ``loop_execute`` module since slice 8, where the cap's note now lives.
  - ``test_tool_output_framing.py`` and ``test_planning_liveness.py``: ``inspect.getsource`` of the
    module-level helpers ``_framed_followup`` / ``followup_view`` (read from ``loop_submit`` since slice 7a; #835 deleted
    ``_followup_synthetic_input``), ``_drop_stale_proposal``
    and ``_proposal_without_action_reason`` (read from ``loop_intake`` since slice 6; no re-export).

Slice 8 (§4's pending-action execution -> ``loop_execute.execute_pending_tick``, 1.3.6) re-pointed the roster pin's
loop-cap half and the two #1519 cap-note pins (whole-module ``inspect.getsource``); its characterization, ``test_loop_execute_characterization.py``, is behavioural through the public entry.

Slice 7b (§6's request assembly and deliberation -> ``loop_request.submit_tick``, 1.3.6) re-pointed the two roster
pins above; its characterization, ``test_loop_submit_request_characterization.py``, is behavioural through the public
entry.

Slice 6 (§2 -> ``loop_intake.take_llm_proposal``, 1.3.6) re-pointed the two §2 pins above and added none: its
characterization, ``test_loop_intake_characterization.py``, is behavioural through the public entry.

Slice 5 (§1.1-§1.16 -> ``loop_perception.perceive``) added no function-specific pin: its characterization,
``test_loop_perception_characterization.py``, is behavioural through the public entry, and the §1.16 text
pin in ``test_audio_orientation.py`` reads ``loop_source()``, which takes in ``loop_perception.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path

MAXIM = Path(__file__).resolve().parents[2] / "src" / "maxim"
RUNTIME = MAXIM / "runtime"
TURN = MAXIM / "turn"


def loop_source_paths() -> list[Path]:
    """``runtime/agent_loop.py`` first, then every ``runtime/loop_*.py``, then every ``turn/*.py`` (the turn policy the
    loop calls, moved out of the loop's modules by B2 #1352), each group sorted by name."""
    paths = [RUNTIME / "agent_loop.py", *sorted(RUNTIME.glob("loop_*.py")), *sorted(TURN.glob("*.py"))]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"loop source missing: {missing}")
    return paths


def loop_source_relpaths() -> set[str]:
    """The loop's modules as ``runtime/<name>.py`` / ``turn/<name>.py`` (relative to the ``maxim`` package)."""
    return {p.relative_to(MAXIM).as_posix() for p in loop_source_paths()}


def loop_source() -> str:
    """The concatenated text of every loop module (a file separator between them)."""
    return "\n".join(f"# ---- {p.name} ----\n{p.read_text()}" for p in loop_source_paths())


def loop_source_trees() -> list[ast.Module]:
    """One parsed module per loop file (the concatenation is not one valid module: each file may
    carry its own ``from __future__`` import)."""
    return [ast.parse(p.read_text(), filename=str(p)) for p in loop_source_paths()]


def loop_call_count(name: str) -> int:
    """How many CALLS to ``name`` (``name(...)`` or ``x.name(...)``) the loop's modules make -- for a
    "the loop calls X" pin, where a text match would also hit X's own ``def`` line."""
    return sum(
        1
        for tree in loop_source_trees()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and (getattr(node.func, "id", None) or getattr(node.func, "attr", None)) == name
    )
