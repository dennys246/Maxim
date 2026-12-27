"""``start_simulation_mode``'s source, wherever its code lives (1.3.2 orchestrator decomposition, slice 0).

The orchestrator's counterpart of ``tests/unit/_loop_source.py``. Source and AST pins on
``simulation/orchestrator.py::start_simulation_mode`` read the function through these helpers, never
``inspect.getsource(orchestrator.start_simulation_mode)`` or a hand-rolled ``ast.parse``. An extraction
slice moves a block of the function into its own function, possibly in a new module under
``simulation/``. The slice that does so appends that function to ``PARTS`` (in the same commit as the
move), and every "the function contains X" pin follows the code there UNCHANGED. Deleting the code
still fails the pin.

Resolved from THIS file's path, never ``maxim.__file__``: an installed editable package can shadow a
worktree, and the text that must be pinned is this checkout's. (``test_finish_reason_1002.py`` used to
read ``maxim.__file__``.)

``PARTS`` lists FUNCTIONS, not whole modules, unlike ``loop_source()``. The orchestrator and its extraction modules
also hold helpers (``_finish_runner``, ``sim_aut_build._restore_aut_from_session``,
``sim_teardown._resolve_finish_reason``...) whose bodies repeat strings the pins look for at the CALL sites. A
whole-module text would make those pins vacuous: the slice-0 loop lesson, where five pins went vacuous that way.

Three views:

  - ``orchestrator_source()``: the concatenated text of every part, for "contains X" pins.
  - ``orchestrator_tree()``: an ``ast.Module`` holding every part's ``FunctionDef``, for ``ast.walk``
    pins (call counts, call arguments).
  - ``start_simulation_mode_def()``: the ONE function's ``FunctionDef``, for function-specific pins.

FUNCTION-SPECIFIC PINS. These read an ordering inside the one function (``lineno`` comparisons, an
``index()`` ordering, a ``split()`` region). They read ``start_simulation_mode_def()``, or an ordering of
``orchestrator_source()`` that only holds while both ends stay in one part. The slice that moves either
end updates them consciously:

  - ``test_report_provenance_m1.py``, ``_start_simulation_mode`` (the start stamp's ``lineno`` before
    the ``_build_run_llms`` call, which builds the shared and the AUT router; §0-§1).
  - ``test_config_sparse_1_2.py::test_the_report_stamps_provenance_before_the_router_is_built`` (the start stamp's
    ``lineno`` before ``_build_run_llms``, the shared and the AUT's router builds, #1538, #1586, #1396 bullet 2).
  - ``test_finish_reason_1002.py``, ``_start_simulation_mode``. The operator-stop pin separates the
    run's own top-level ``KeyboardInterrupt`` handler (§12) from the nested readers' (§10) with
    ``n is not fn``. Its other pins (the ``_resolve_finish_reason`` arguments in §14, each runner's
    ``_finish_runner`` in §9) are walk-only, and move to ``orchestrator_tree()`` when a slice splits
    the function.
  - ``test_narrator_reliability.py::test_only_the_run_full_turns_flag_sets_the_finish_floor_and_an_observer_is_exempt``
    (``_is_observe_only = `` before ``FinishSimulationTool(``; §5; since #1259 the tool is built in
    ``_register_narrator_sim_tools``, a later part, so the order holds as long as that part follows the function).
  - ``test_planning_liveness.py::TestDeadAutIsSurfaced::test_aut_worker_terminates_the_sim_on_loop_failure``
    (a ``split()`` region of the ``sim.aut`` worker §8). It holds as long as the region moves whole. (Its §11
    neighbour, ``test_519_abort_clock_is_nudge_proof``, became an AST check on ``StallDetector`` in the §11 slice.)
  - ``test_planning_liveness.py::...::test_orchestrator_opts_in_and_aut_does_not`` (the region after the
    narrator loop call's ``percept_source=orchestrator_source``; §12).
  - ``tests/integration/test_persistent_agent_campaign.py::TestNonePathUnchanged::test_injection_branch_gates_are_wired``
    (two multi-line pins that carry the function body's indentation; §2-§3).
  - ``test_stdin_reader_stops_1541.py::test_the_run_hands_its_reader_to_the_tail_and_ends_before_the_post_sim_prompt``
    (the ``SimTail(..., stdin_thread=stdin_thread)`` keyword, and ``end_run(`` before
    ``_show_report_and_post_sim_prompt(``; §13). The join itself is ``sim_teardown.py::_wait_for_run``'s first step (``join_stdin_reader``, #1839 PR A),
    driven by its neighbour. A slice that moves the post-sim prompt keeps that order in its new home and re-points
    the pin there.

NOT ROUTED HERE (whole-MODULE readers, ``inspect.getsource(orchestrator)``). These follow the module, not
the function. A slice that moves the code they pin into a new module updates them:
``test_console_tool_allowlist.py``, ``test_config_sparse_1_2.py``, ``test_prompt_names_own_tools.py``
and ``test_stall_detector_with_registry.py``.
"""

from __future__ import annotations

import ast
from pathlib import Path

SIMULATION = Path(__file__).resolve().parents[2] / "src" / "maxim" / "simulation"

# (module file under src/maxim/simulation/, function name). The first entry is the function itself;
# each extraction slice appends the functions it moved out of it.
PARTS: tuple[tuple[str, str], ...] = (
    ("orchestrator.py", "start_simulation_mode"),
    # slice 0 (owner decision SF-4, 2026-10-13): the TTY read loops, moved verbatim to the coverage-excluded
    # tty_stdin.py (the nested _stdin_reader_raw and the post-sim raw prompt loop)
    ("tty_stdin.py", "stdin_reader_raw"),
    ("tty_stdin.py", "read_post_sim_goal_raw"),
    # #1454's interim prompt fix (2026-10-26, rule T): the interactive post-sim report view + new-goal prompt
    ("orchestrator.py", "_show_report_and_post_sim_prompt"),
    # the /new slice (#1453, #1454, #1457): the interactive post-sim block as one unit, and the save that /new carries
    ("orchestrator.py", "_read_new_goal"),
    ("orchestrator.py", "_save_for_new"),
    ("sim_teardown.py", "save_session_aut_state"),
    ("sim_teardown.py", "generative_for_new_goal"),
    ("sim_teardown.py", "_detach_live_display"),  # print_run_report's display detach, shared with new_goal_refused
    ("sim_teardown.py", "finish_run"),
    # #1538 (rule T): the dual-LLM AUT router build, handed its profile (build_primary_router(profile=))
    ("orchestrator.py", "_build_aut_router"),
    # #1586 (rule T): the shared router build, handed the run's model (start_simulation_mode(llm_profile=))
    ("orchestrator.py", "_build_shared_router"),
    # #1396 bullet 2 review round (rule T): both router builds before either warms or the sandbox is up, and the AUT
    # router's warmup, split from its build
    ("orchestrator.py", "_build_run_llms"),
    ("orchestrator.py", "_build_run_sources"),  # #1944 PR B2: the bridge and narrator-source construction, moved out
    ("sim_aut_build.py", "_aut_prompting"),  # #1944 PR B3: the AUT prompt handler choice and registry build; moved with
    # P1 by the build_aut slice (rule (a): only P1 calls it)
    ("orchestrator.py", "_inject_opening"),  # #1944 PR B5: the narrator's opening inject (resume or kickoff), moved out
    ("sim_aut_build.py", "_warm_aut_router"),  # moved with P1 by the build_aut slice; the orchestrator imports it back
    # #1840 (rule T): the sim AUT thread's body, its loop started through run_loop_stack
    ("orchestrator.py", "_run_sim_aut"),
    # #1858 PR A (rule T): the sim AUT's DefaultNetwork build; #1866 PR 3 (rule T) moved its UNSUBSCRIBE_DN_PAIN_BRIDGE
    # arm in with it, so it is a builder the run hands its ledger to (setup_abort=setup_abort)
    ("orchestrator.py", "_build_aut_default_network"),
    # the §11 slice (2026-10-30): the stall detector, from a nested closure to stall_detector.py::StallDetector (its
    # methods, by BARE name: ``_function`` requires exactly one def of that name in the file, so a second ``run`` or
    # ``__init__`` there fails loudly, never silently picks one) and the nudge-example builder nested beside it
    ("stall_detector.py", "_build_stall_nudge_example"),
    # #1592 (2026-11-05): the narrator's checkpoint and nudge texts, out of _on_turn_progress and _nudge
    ("stall_detector.py", "diversity_checkpoint_text"),
    ("stall_detector.py", "stall_nudge_text"),
    ("stall_detector.py", "__init__"),
    ("stall_detector.py", "_now"),
    ("stall_detector.py", "run"),
    ("stall_detector.py", "_configure"),
    ("stall_detector.py", "_current_threshold"),
    ("stall_detector.py", "_orch_action_count"),
    ("stall_detector.py", "_poll"),
    ("stall_detector.py", "_check_max_turns"),
    ("stall_detector.py", "_on_turn_progress"),
    ("stall_detector.py", "_suppressed"),
    ("stall_detector.py", "_spinner_truth"),
    ("stall_detector.py", "_hard_abort"),
    ("stall_detector.py", "_nudge"),
    # the tail slice (#1438 PR 1c, owner decision D5, 2026-10-30): everything after the orchestrator loop returns,
    # in its order, over one SimTail (the interactive post-sim prompt stays in orchestrator.py)
    ("sim_teardown.py", "shut_down_run"),
    ("sim_teardown.py", "release_run_resources"),
    ("sim_teardown.py", "save_run_report"),
    # B0b review fold: the ONE finish-reason resolution for the report and the AUT-model verdict (both join flags),
    # called by save_run_report and both stopped tails; the finish-reason pins follow it here.
    ("sim_teardown.py", "_tail_finish_reason"),
    ("sim_teardown.py", "run_roundup"),
    ("sim_teardown.py", "end_run"),
    ("sim_teardown.py", "build_simulation_result"),
    # The stop behaviour on the tail slice (#1438 PR 1c): split out of the moved phases, plus the stop branch.
    ("sim_teardown.py", "_signal_shutdown"),
    ("sim_teardown.py", "_wait_for_run"),
    # #1839 PR A (2026-11-29): the teardown's steps, one function per resource over TEARDOWN_STEPS, which
    # _wait_for_run and release_run_resources now walk (their text moved verbatim into these)
    ("sim_teardown.py", "join_stdin_reader"),
    ("sim_teardown.py", "join_aut_thread"),
    ("sim_teardown.py", "join_dm_thread"),
    ("sim_teardown.py", "stop_llm_worker"),
    ("sim_teardown.py", "shut_down_orch_instance"),
    ("sim_teardown.py", "stop_plan_threads"),
    ("sim_teardown.py", "restore_adopted_lease"),
    ("sim_teardown.py", "unsubscribe_dn_pain_bridge"),
    ("sim_teardown.py", "cleanup_sandbox"),
    ("sim_teardown.py", "end_imagination_session"),
    ("sim_teardown.py", "stop_sim_logging"),
    ("sim_teardown.py", "tear_down_sub_simulation"),
    ("sim_teardown.py", "reset_llm_cancellation"),
    ("sim_teardown.py", "walk_steps"),
    ("sim_teardown.py", "emit_requested_report"),
    ("sim_teardown.py", "_end_stopped_run"),
    ("sim_teardown.py", "print_run_report"),
    # #1866 PR 1a (2026-11-30): join to exit. The unattended ceiling's scope, the wait steps' bound provider (its join
    # slice catches the run-local KeyboardInterrupt, which sets the operator stop through _stop_by_operator), the
    # writers' liveness the release reads, and end_run's split: the late-stop branch and the stop re-read.
    ("sim_teardown.py", "unattended_run"),
    ("sim_teardown.py", "unattended_ceiling"),
    ("sim_teardown.py", "attended_run"),  # delta round 1: the handle's run is attended whatever it inherited
    ("sim_teardown.py", "_join_once"),
    ("sim_teardown.py", "_writers_alive"),
    ("sim_teardown.py", "_checked_run_wait"),
    # #1866 PR 1a round 1 (rule T): pre-campaign turn delivery, moved verbatim to pay for the post-sim prompt's guard,
    # which moved with it into _prompt_unless_stopped (no prompt after a stop or an unattended-ceiling hit)
    ("orchestrator.py", "_run_pre_campaign"),
    ("orchestrator.py", "_prompt_unless_stopped"),
    ("sim_teardown.py", "_end_run"),
    ("sim_teardown.py", "_reread_stop"),
    ("sim_teardown.py", "_end_late_stopped_run"),
    # #1259 (2026-10-30, rule T): the narrator's simulation-tool registrations, the finish tool's stop_event with them
    ("orchestrator.py", "_register_narrator_sim_tools"),
    # #1541 in #1259 (2026-10-30, rule T): the line reader's loop, from the nested _stdin_reader_line to
    # stdin_lines.py::read_operator_lines over OperatorLines (its methods by bare name, as above), which the run's stop
    # ends, and the teardown's bounded join of the reader
    ("stdin_lines.py", "_selectable_fd"),
    ("stdin_lines.py", "__init__"),
    ("stdin_lines.py", "interruptible"),
    ("stdin_lines.py", "next_line"),
    ("stdin_lines.py", "_blocking_line"),
    ("stdin_lines.py", "read_operator_lines"),
    ("stdin_lines.py", "stop_reader"),
    # #1185 (2026-11-21, rule T): the AUT percept source, and the narrator's liveness abort (its /status counts moved
    # with the stdin phase, #1839 PR B: a MOVED_MODULE_HELPERS entry)
    ("orchestrator.py", "_aut_percept_source_for"),
    ("orchestrator.py", "_record_liveness_abort"),
    # #863 step 2 (#1838, rule T): the SEM discovery trace and the unwrapped SEM_TRACE emit (P1 and P2b; both move
    # with build_aut / wire_aut_late to sim_aut_build.py, docs/plans/orchestrator_simrun_approach.md §5)
    ("sim_aut_build.py", "_trace_sem_tools"),
    ("sim_aut_build.py", "_sem_trace"),  # P2b's scene-manifest emits still call it: the orchestrator imports it back
    # #1227 (rule T): the scene manifest pre-trigger and the generative campaign, moved verbatim, each under the main
    # thread's own agent_id="sim_orchestrator" scope (maxim-e6's option 1a)
    ("orchestrator.py", "_scene_manifest_pre_trigger"),
    ("orchestrator.py", "_generative_campaign"),
    # #1839 PR B (2026-11-30, the §10 stdin slice, P6): the stdin phase, moved verbatim to operator_input.py (the
    # operator command parser and the line reader stay nested in it)
    ("operator_input.py", "start_operator_input"),
    ("operator_input.py", "_show_interactive_hint"),  # #1944 PR B3: the interactive hint, moved out of it (rule T)
    # #1839 PR B (2026-11-30): the setup-abort ledger's stop stage, factored out of _signal_shutdown (which calls it),
    # and the three abort-only release steps (new code: the ledger walks them, end_run never does)
    ("sim_teardown.py", "signal_run_stop"),
    ("sim_teardown.py", "stop_spinner"),
    ("sim_teardown.py", "shut_down_aut_instance"),
    ("sim_teardown.py", "release_start_provenance"),
    # #1265: the abort-only close of the session's lane-metrics sink
    ("sim_teardown.py", "release_session_sink"),
    # #1265 (rule T): the session start (refuse-a-stop, start time, session id, its lane-metrics sink, start provenance)
    ("orchestrator.py", "_begin_session"),
    # #1265: the result's JSON-parse stats as this session's delta since _begin_session's baseline
    ("sim_teardown.py", "_json_stats_since"),
    # the build_aut slice (docs/plans/orchestrator_simrun_approach.md, P1): the AUT's build, moved verbatim to
    # sim_aut_build.py in four pieces of 200 lines or fewer (owner decision 3), in source order
    ("sim_aut_build.py", "build_aut"),
    ("sim_aut_build.py", "_build_aut_agent"),
    ("sim_aut_build.py", "_wire_aut_tools"),
    ("sim_aut_build.py", "_build_aut_llm"),
    ("orchestrator.py", "_refuse_unknown_resume"),  # #932: --resume-sim must resolve, at the run's entry
    ("orchestrator.py", "_refuse_at_entry"),  # the entry refusals: resume, then a generative goal with no arc
    ("orchestrator.py", "_adopt_early"),  # #932 (rule T): the early persistent-agent adoption, moved verbatim
    ("orchestrator.py", "_run_new_goal"),  # the /new re-entry, moved out with its arc check (rule T)
)

# Every module a slice moved ``start_simulation_mode`` code into, as a dotted name. The slice that creates one
# appends it here in the same commit as the move, and appends its functions to ``PARTS``.
# ``test_orchestrator_source.py`` holds the registry complete (its docstring lists the checks and their limits).
EXTRACTION_MODULES: tuple[str, ...] = (
    "maxim.simulation.tty_stdin",
    "maxim.simulation.stall_detector",
    "maxim.simulation.sim_teardown",
    "maxim.simulation.stdin_lines",
    "maxim.simulation.operator_input",
    "maxim.simulation.sim_abort",
    "maxim.simulation.sim_aut_build",
)

# Top-level functions of an extraction module that are NOT the run's code, with the reason: module-level
# helpers of ``orchestrator.py`` that moved with the code they serve. They are not in ``PARTS``, so a pin on
# the run cannot be satisfied by their text.
MOVED_MODULE_HELPERS: dict[tuple[str, str], str] = {
    ("tty_stdin.py", "_restore_terminal"): "module level in orchestrator.py at 17710609 (the atexit/SIGTERM "
    "terminal restore), moved with the raw reader that arms it",
    ("sim_teardown.py", "_resolve_finish_reason"): "module level in orchestrator.py (the run's finish-reason "
    "priority, #1002), moved with the tail, its only caller",
    ("sim_teardown.py", "_sim_provenance"): "module level in orchestrator.py (the report's M1 provenance), moved with "
    "the tail, its only caller",
    ("operator_input.py", "_display_status_counts"): "module level in orchestrator.py (the /status counts, #1185), "
    "moved with the stdin phase, its only caller (#1839 PR B)",
    ("operator_input.py", "_emit_help"): "module level in orchestrator.py (the /help text, #1839 PR A), moved with the "
    "stdin phase, its only caller (#1839 PR B)",
    ("sim_teardown.py", "_stop_by_operator"): "module level in orchestrator.py (the only setter of operator_stop, "
    "#1002), moved below it for the tail's join slice (#1866 PR 1a); the orchestrator imports it back",
    # the build_aut slice: module-level helpers of orchestrator.py whose only caller was P1, moved with it (rule (a))
    ("sim_aut_build.py", "_arm_sandboxed_aut_subprocess_tools"): "module level in orchestrator.py (the throwaway "
    "AUT's subprocess-tool arming), moved with P1, its only caller",
    ("sim_aut_build.py", "_restore_aut_from_session"): "module level in orchestrator.py (the AUT's resume/carry "
    "restore, #1003), moved with P1, its only caller",
    (
        "sim_aut_build.py",
        "_aut_state_owed",
    ): "module level in orchestrator.py (the owed-marker read, #1867), moved with "
    "_restore_aut_from_session, its only caller",
    ("sim_aut_build.py", "_select_aut_prompt_handler"): "module level in orchestrator.py (the AUT's prompt handler, "
    "#1944), moved with P1, its only caller",
    ("sim_aut_build.py", "_aut_registry"): "module level in orchestrator.py (the AUT's tool registry), moved with P1, "
    "its only caller",
    ("sim_aut_build.py", "_aut_autonomy"): "module level in orchestrator.py (the AUT's AutonomyController, #1729), "
    "moved with P1, its only caller",
    ("sim_aut_build.py", "_aut_maxim_agent"): "module level in orchestrator.py (the AUT's MaximAgent, #1227), moved "
    "with P1, its only caller",
    ("sim_aut_build.py", "_aut_agent_config"): "module level in orchestrator.py (the AUT's AgentConfig, #1315 item 3), "
    "moved with P1, its only caller",
}

# Top-level functions of an extraction module that are NEW support for the run, neither its moved code nor a moved
# helper, with the reason. Like MOVED_MODULE_HELPERS they stay out of ``PARTS`` (so out of ``orchestrator_source()``):
# a string pin on the run must not be satisfied by their text (round-1 review of #1839 PR B, architecture N1).
NEW_RUN_SUPPORT: dict[tuple[str, str], str] = {
    ("sim_teardown.py", "refuse_goal_without_arc"): "cli --dm (owner 2026-12-24): the run's entry check, a "
    "generative goal that selects no builtin arc (called by orchestrator._refuse_at_entry)",
    ("sim_teardown.py", "new_goal_refused"): "cli --dm (owner 2026-12-24): the /new arc refusal, printed",
    ("sim_abort.py", "_merge"): "#1839 PR B: builds ABORT_ORDER from the tail's table and the abort-only steps",
    ("sim_abort.py", "setup_refusals"): "#1839 PR B: the one setup-refusal set, built on first use",
    ("sim_teardown.py", "run_wait_for_abort"): "#1839 PR B delta 1: the public factory of a SimTail-less walker's "
    "_RunWait (the setup-abort ledger; #1866 PR 3's deferred walk)",
    ("sim_abort.py", "summary_level"): "#1839 PR B: the setup-abort summary's log level",
    ("sim_abort.py", "_describe"): "#1839 PR B: renders the original exception for the summary, never raising",
    ("sim_abort.py", "_has_work"): "#1839 PR B: whether an aborted step had anything to release",
    ("sim_abort.py", "_armed_as"): "#1839 PR B: walk_steps' resource lookup over the ledger's arms",
    ("sim_abort.py", "current_setup_abort"): "#1839 PR B: the run's one read of its ledger (a ContextVar)",
    ("sim_abort.py", "setup_abort_guarded"): "#1839 PR B: the decorator that runs start_simulation_mode under a ledger",
    ("sim_teardown.py", "_run_aut_live_step"): "#1866 PR 3: runs one AUT-live step, recording a fault on RunWriters",
    ("sim_teardown.py", "register_run_writers"): "#1866 PR 3: the adoption records the run's RunWriters by registry",
    ("sim_teardown.py", "run_writers_for"): "#1866 PR 3: the latest run's RunWriters for an agent's registry",
    ("sim_teardown.py", "aut_live_pending"): "#1866 PR 3: whether an agent's AUT-live walk is still owed (the gate)",
    ("sim_teardown.py", "aut_live_failed"): "#1866 PR 3: the AUT-live step that failed for an agent (the gate)",
    (
        "sim_teardown.py",
        "seal_run",
    ): "#1944 PR B2: seals the run's evidence (closes its routers, stamps the record) and "
    "re-saves the sealed report, after the roundup on the normal end path",
    ("sim_teardown.py", "refresh_report_stamp"): '#1944 PR B1: re-stamps report.provenance["run_evidence"] from the '
    "run's record before every report save",
    ("sim_teardown.py", "refuse_while_adventure_ending"): "#1866 PR 3: the gate the adoption, talk and rest read",
    ("sim_teardown.py", "_run_after_walk"): "#1866 PR 3: runs a callback RunWriters.after_walk stored, logging a fault",
    ("sim_teardown.py", "aut_live_outcome"): "#1866 PR 3: what the run that adopted a registry owes (the handle's H)",
    ("sim_teardown.py", "aut_live_settle"): "#1866 PR 3: waits for an agent's owed walk (MaximHandle.stop)",
    ("sim_teardown.py", "aut_live_record_missed"): "#1866 PR 3: fails closed on a lease restore a run missed (H)",
    ("sim_teardown.py", "_write_aut_state_owed"): "#1867: the marker a deferred session snapshot leaves until it lands",
    ("sim_teardown.py", "read_aut_state_owed"): "#1867: the stores a session's owed marker names (the resume reads it)",
    ("sim_teardown.py", "_session_save_lock"): "#1867: one lock per session dir, so a save and its marker run as one",
    ("sim_teardown.py", "semantic_components_stamp"): "B4 prereq 4 (#2009): the semantic_components stamp, read "
    "from this run's AUT hub and trigger; refresh_report_stamp's helper",
    ("sim_teardown.py", "aut_turn_stamp"): "B4 prereq 4 (#2009): the aut_turn stamp from the run's bridge; "
    "refresh_report_stamp's helper",
    ("sim_teardown.py", "_save_and_mark"): "#1867: the session snapshot's save and its owed-marker update",
}

# What ``orchestrator.py`` looked like at main 17710609, before any extraction slice, frozen: every ``maxim``
# module it imported (``maxim_imports``, resolved as ``maxim_imports()`` resolves them) and the top-level
# function names of each ``maxim.simulation`` module among them. Generated once from ``git show 17710609:...``;
# never regenerated.
PRE_SLICE_SNAPSHOT = Path(__file__).resolve().parents[1] / "fixtures" / "orchestrator_pre_slice_snapshot.json"

# A ``maxim`` module ``orchestrator.py`` imports that it did not at 17710609, and that is NOT an extraction
# module (a fix needing a new dependency), with the reason. Empty at slice 0.
# A NEW ``maxim.simulation`` module the orchestrator imports that is NOT an extraction module (no run code moved into
# it), with the reason. Its functions are not the run's code, so they stay out of ``PARTS``.
NEW_SIMULATION_IMPORTS: dict[str, str] = {
    "maxim.simulation.run_evidence": "#1944 PR B2: the run-evidence record the run's routers are bound to and its "
    "sources' loop slots are declared on; new evidence support, not code moved out of the run",
}

NEW_ORCHESTRATOR_IMPORTS: dict[str, str] = {
    "maxim.models.language.lane_metrics": "#1265: _begin_session opens the session's lane-metrics sink (the report's "
    "lane_breakdown is this session's router dispatches); a new dependency, not run code moved out",
    "maxim.exceptions": "#1438 PR 1c: a simulation started under a process stop request refuses with "
    "StopStillPending (at entry, and again if the stop lands during the model load)",
    "maxim.utils.cancellation": "#1438 PR 1c: a simulation started under a process stop request refuses "
    "(current_stop() at entry; PR 1b's yield_requested() read moved to sim_teardown with _resolve_finish_reason)",
    "maxim.runtime.tool_policy": "#1315 item 3: the AUT's and the narrator's AgentConfig carry a required ToolPolicy "
    "(aut_tool_policy, orchestrator_tool_policy); a new dependency, not run code moved out",
    "maxim.models.language.types": "#1396 bullet 2: _build_aut_router lets LocalModelUnavailable (a declined "
    "--aut-model) past its broad except, so the run refuses instead of measuring the shared model; a new "
    "dependency, not run code moved out",
    "maxim.utils.input_source": "#1944 PR B5: _inject_opening binds the resume prompt InputSource.UNKNOWN unless the "
    "run resumed a prior whose stamp reads clean; a new dependency, not run code moved out",
    "maxim.models.language.call_accounting": "#1227: _stamp_aut_agent_id reserves the stamped AUT id "
    "(call_accounting.reserve_agent_id) so the per-identity counts B0b reads always keep its own key; a new "
    "dependency, not run code moved out",
    "maxim.utils.call_identity": "#1227: the components the orchestrator builds bind their required CallRole (the AUT's and the narrator's, "
    "CallRole.AUT / NARRATOR) from the dependency-free identity primitives; a new dependency, not run "
    "code moved out",
    "maxim.runtime.config_loader": "#1729: the AUT's and the narrator's AutonomyController take the configured voice "
    "rate cap (resolve_voice_max_actions_per_minute); a new dependency, not run code moved out",
}

# A new top-level function in a pre-slice ``maxim.simulation`` module that is NOT code moved out of the run
# (ordinary new code in, e.g., ``report.py``), as (file, name) with the reason. Empty at slice 0; the #1261 fix,
# which is not a slice, added the first entries.
NEW_PRE_SLICE_MODULE_FUNCTIONS: dict[tuple[str, str], str] = {
    ("report.py", "_lane_breakdown"): (
        "#1265 (rule T): build_report's lane / latency breakdown, read from the session's lane-metrics sink; report "
        "assembly, not orchestrator run code"
    ),
    ("bridge.py", "_resolve_wait_for_park"): (
        "B4 prereq 4 (#2009): resolves sim.aut_turn_wait_for_park for the bridge's turn pacing; config read, not "
        "orchestrator run code"
    ),
    ("sim_types.py", "read_resume_report_at"): (
        "#1944 PR B5: the resume read with the SHA-256 of the bytes it parsed (inherited_from's report_sha256); it "
        "replaced load_resume_context_at. Evidence support, not orchestrator run code"
    ),
    ("tools.py", "_sub_loop_slot"): (
        "#1944 PR B2: a sub-simulation's run-evidence loop slot, found through its router; evidence support, not "
        "orchestrator run code"
    ),
    ("report.py", "_save_aut_store"): (
        "#1867 (#1866 PR 3): save_aut_state's per-store save, which reports whether each store was written; "
        "report persistence, not orchestrator run code"
    ),
    ("sim_logger.py", "current_agent_id"): (
        "#1227 (owner decision I4): the sim log's agent_id read from the raw bound RequestContext, one carrier; "
        "log identity, not orchestrator run code"
    ),
    ("sim_logger.py", "_identity_tag"): (
        "#1227 (owner decision I4): sim_log's [AUT]/[ORCH] tag derived from the raw bound RequestContext, not the "
        "thread name; log identity, not orchestrator run code"
    ),
    ("sim_logger.py", "_bridge_to_log_file"): (
        "#1775: sim_log's MAXIM_LOG_FILE mirror moved out so a reply subsystem's text is logged by shape only; "
        "log redaction, not orchestrator run code"
    ),
    ("tools.py", "_action_summary"): (
        "#1261: the narrator-facing per-action summary, factored out of SendMessageTool, ExtendSimulationTool and "
        "SpawnSubSimulationTool (three identical copies) to add the utterance; not orchestrator run code"
    ),
    ("tools.py", "_aut_error_text"): (
        "#1843 (#863's fail-loud loop): a dead sub-AUT's exception, reduced and cut for the narrator, shared by "
        "SpawnSubSimulationTool's sub-report and ExtendSimulationTool's output; tool output, not orchestrator run code"
    ),
    ("report.py", "_prompt_guards"): (
        "#1749: the run's fail-closed counts (refused prompt-cache splits, stray frame markers, untyped backend "
        "errors) summed over its routers for _run_costs; report assembly, not orchestrator run code"
    ),
    ("report.py", "_offline_stamp"): (
        "#1315 item 10b (owner decision V27): an offline run's provenance lists its refusals and degraded "
        "fallbacks; report assembly, not orchestrator run code"
    ),
    ("sim_logger.py", "_sink_record"): (
        "#1801 (owner, 2026-11-25): the record sim_log's sinks get, the conversation (RESPONSE, USER) whole and "
        "everything else URL-reduced; log routing, not orchestrator run code"
    ),
    ("report.py", "_provider_failures"): (
        "#997: build_report's provider-failure attribution block moved out verbatim (rule T, after the URL scrub "
        "touched it); report assembly, not orchestrator run code"
    ),
    ("report.py", "release_start_provenance"): (
        "#1438 PR 1c: the release paired with capture_start_provenance, for a sim refused after its start was "
        "captured (the orchestrator imports report, never serving_provenance); not orchestrator run code"
    ),
    ("report.py", "_record_dict"): (
        "#997: the one serialization point both report writers share, reducing endpoint URLs; not orchestrator run code"
    ),
    ("report.py", "_router_cost"): (
        "#1228: build_report's per-router cost read moved out (rule T) so the report can split narrator_* from aut_*"
        " cost; report assembly, not orchestrator run code"
    ),
    ("report.py", "_run_costs"): (
        "#1228 owner decision C: the report's cost fields, narrator and AUT routers counted once each and summed;"
        " report assembly, not orchestrator run code"
    ),
    ("report.py", "_tool_usage"): (
        "#1185: build_report's tool usage breakdown moved out verbatim (rule T, after the synthetic-marker filter "
        "touched it); report assembly, not orchestrator run code"
    ),
    ("tools.py", "_freeze_entry"): (
        "#1123: freezes a tool's body-built prompt_entry() read-only, like NARRATOR_TOOL_DESCRIPTIONS; tool "
        "descriptions, not orchestrator run code"
    ),
    ("tools.py", "_damageable_parts"): (
        "#1123: the AUT body's damageable part names, shared by damage_component's error and its guide; tool "
        "input guidance, not orchestrator run code"
    ),
    ("tools.py", "_settable_sensor_names"): (
        "#1123: the AUT body's settable sensor names for set_entity_sensor's error; tool input guidance, not "
        "orchestrator run code"
    ),
    ("tools.py", "_settable_sensors"): (
        "#1123: the AUT body's settable sensors with their declared ranges for set_entity_sensor's guide; tool "
        "input guidance, not orchestrator run code"
    ),
    ("tools.py", "_sensor_listing"): (
        "#1123: the 'it has: ...' sensor list a refused set_entity_sensor call shows; tool input guidance, not "
        "orchestrator run code"
    ),
}


def maxim_imports(text: str, package: str = "maxim.simulation") -> set[str]:
    """Every ``maxim`` module a source text imports, at any depth of the file, in every static form:
    ``import maxim.x``, ``from maxim.x import y``, ``from maxim.pkg import mod`` (``maxim.pkg.mod`` when
    ``maxim/pkg`` is a package) and relative imports, resolved against ``package`` (the file's own)."""
    src = SIMULATION.parents[1]
    out: set[str] = set()
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names if a.name == "maxim" or a.name.startswith("maxim.")}
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = package.split(".")
                base = base[: len(base) - (n.level - 1)]
                module = ".".join(base + ([n.module] if n.module else []))
            else:
                module = n.module or ""
            if module != "maxim" and not module.startswith("maxim."):
                continue
            if (src / module.replace(".", "/") / "__init__.py").is_file():  # a package: its names may be modules
                out |= {f"{module}.{a.name}" for a in n.names}
            else:
                out.add(module)
    return out


def _function(path: Path, name: str) -> tuple[ast.FunctionDef, str]:
    if not path.is_file():
        raise FileNotFoundError(f"orchestrator source missing: {path}")
    text = path.read_text()
    tree = ast.parse(text, filename=str(path))
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise LookupError(f"expected one def {name!r} in {path.name}, found {len(found)}")
    return found[0], text


def _part_source(node: ast.FunctionDef, text: str) -> str:
    """The def's full lines, as ``inspect.getsource`` returns them."""
    lines = text.splitlines(keepends=True)
    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    return "".join(lines[first - 1 : node.end_lineno])


def start_simulation_mode_def() -> ast.FunctionDef:
    """THE function's AST: for pins about an ordering inside it (module docstring)."""
    file, name = PARTS[0]
    return _function(SIMULATION / file, name)[0]


def part_def(file: str, name: str) -> ast.FunctionDef:
    """One part's AST (``file`` under ``simulation/``), for a pin about a function moved out of the run."""
    return _function(SIMULATION / file, name)[0]


def orchestrator_source() -> str:
    """The concatenated text of every part (a separator line names each part)."""
    chunks = []
    for file, name in PARTS:
        node, text = _function(SIMULATION / file, name)
        chunks.append(f"# ---- {file}::{name} ----\n{_part_source(node, text)}")
    return "\n".join(chunks)


def orchestrator_tree() -> ast.Module:
    """One module node whose body is every part's ``FunctionDef`` (``ast.walk`` covers all of them)."""
    return ast.Module(body=[_function(SIMULATION / f, n)[0] for f, n in PARTS], type_ignores=[])
