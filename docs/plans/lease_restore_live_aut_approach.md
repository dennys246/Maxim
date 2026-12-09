# #1866: an adopted agent's tool lease is restored once, after its last writer exits (approach note)

> Gate-adjacent approach note (CLAUDE.md "Faster without lowering the bar" (1)): it decides when shared in-memory
> state may be changed under a running loop, so §10 lists every input it reads and how each could lie.
>
> - **Issue:** #1866 (`silent-wrong`, filed 2026-11-29; past 2026-12-06 it needs a committed owner exception).
> - **Origin:** `orchestrator_simrun_approach.md` §8.6 Q4 (owner decision 2026-11-29: start from the wire lens's
>   design; cover `AgentInstance.shutdown`'s hand-over).
> - **Since v6:**
>   - PR 1a merged 2026-12-06 (#1883, fb416b63).
>   - The owner's CLI-OFF decision (2026-11-30) is recorded in §4's census and §12 (docs, 2026-12-07).
>   - PR 1b merged 2026-12-07 (#1938, ebca1d7b).
>   - PR 3 built 2026-12-07 (branch `fix/1866-pr3-aut-routing`, stacked on #1839 PR B, #1885), with #1867, S1, the DN
>     terminal close (Q5 (a)), and the lift of "an adopted run ignores `unattended_run()`" (§4). Its review round
>     (executor, architecture, wire integrity, bio-memory, embodiment) is folded. As built, departing from §5 and §7:
>     - The ledger owns the run's `RunWriters` (`SetupAbort.writers`), starts both writer threads through it
>       (`start_aut_thread`, `start_dm_thread`), and `handoff(tail)` hands it to the tail. A writer is a
>       `writer_thread` thread whose own `start()` records it (the order rule in the type); walking an AUT-live step
>       with no `RunWriters` is a `TeardownArmError`.
>     - Only a failed lease restore keeps the gate shut; another step's failure is an ERROR. An interrupt mid-walk still
>       hands over what it collected; one inside a drain records a cut lease restore as failed and ends the drain.
>     - The handle and the console read only `sim_teardown`'s accessors, never a `RunWriters`; the handle's
>       `_safety_lease` and `_restore_campaign_lease` are deleted. H is not report-only in one case: a lease restore
>       the run never ran nor deferred (an interrupt between `handoff(tail)` and the release, a window the ledger does
>       not cover) is recorded as failed, so the gate fails closed (`aut_live_record_missed`, delta round).
>     - #1867, decided 2026-12-07 (owner, strict, "fix every path"): the review found option 1's NAc save unreachable
>       (an adopted run never builds an imagination trigger: it needs `entity_ref`, which adoption refuses) and the
>       real exposure in a throwaway's session snapshot. A snapshot skipped beside a live AUT is now taken at the last
>       writer's exit, after the deferred walk (`RunWriters.after_walk`), if the process outlives the AUT.
>       `aut_state_owed.json` in the session directory names exactly the stores still owed (all while deferred; the
>       ones a partial save did not write; removed by a complete save), and `--resume-sim` and `/new` stamp those
>       `owed` and load the rest (one rule, after delta rounds 2-4 found all-or-nothing edges). The tail's liveness
>       read counts an owed walk as alive. No NAc save in the imagination step.
>     - The robot's DN, decided 2026-12-07 (owner, "close at runtime teardown"), amending Q5 (a): the robot's body uses
>       its DN's pain bridge for the whole runtime, so its loop session ends with `stop()` and the terminal close stays
>       in `_stop_agentic_runtime`; each DN owner declares which close its session gets (`closed_by=`).
>     - S1's abandon stops the extractor only (the grounder/completer keep running, as at a normal end), and
>       `SessionOwnership.abandon` is removed.
>     - The §11 straggler test is moot (H reads no session); the backstop test is
>       `test_the_dn_backstop_returns_the_persistent_bus_to_its_baseline`; the NAc dump and the decay share
>       `NAc._lock` (§7's question, measured by the bio lens).
> - **Status:** v6, 2026-11-29. No code yet. The final check's H-1 (graph lock) and H-2 (census aliases) are folded
>   (§13). Delta round 3 (v5): architecture and bio CONVERGED. Executor's and wire's one
>   SHOULD-FIX each are folded, with the NITs, in §13's delta-3 table.
>   - **Delta round 2 on v3** (all four lenses) returned no DO-NOT-BUILD. It upheld X1, X2, X3 (bio retracted its
>     earlier view), X4's terminal-close design, X5, X6 and X8. It returned five SHOULD-FIX (Y1–Y5) and NITs, all folded:
>     - Y1's mechanism is chosen: one run-scoped scope, with its cost stated in Q1;
>     - Y4 is folded into PR 1b;
>     - Y5 is split out to #1871;
>     - PR 1 is split into 1a and 1b.
>   - §13 maps every ID. A delta round 3 is owed, scoped to the Y-fold text.
>   - **Delta round 1 on v2** (all four lenses) returned no DO-NOT-BUILD. The pivot holds on every lens, and the
>     author's four disagreements were accepted. It returned nine SHOULD-FIX (X1–X9) and NITs.
>     - X1–X8 are folded.
>     - X9 is an owner question, in Q1.
>     - X3's factual conflict is resolved in §6.
>     - §13 maps every ID.
>   - **Two folds bring new classes:** X1's second walk of the waits, and X4's mode-cycle unsubscribe. A delta round 2 is owed on X1–X8 only.
>   - **Round 1** (Executor, Architecture, Wire integrity, bio-memory) returned three DO-NOT-BUILD findings
>     (A-DNB1, A-DNB2, B1), about 15 SHOULD-FIX and about 25 NITs. Every one is folded or answered; §13 maps each.
>   - **A-DNB1 is the pivot.** It is a NEW class (the normal path's join is the defect, not the restore's timing), so
>     a delta round on v2 is owed before the owner sees the plan.
>   - **This is the third design in a row for this race** (v2 flag, v3 deferral, this note's v1 settlement), so §2
>     records the bird's-eye audit the divergence rule asks for.
> - **Measured on** origin/main `4b56b557` and PR A's branch (`refactor/1839-teardown-table-pr-a`, #1865, open).
>   Symbols are cited, not line numbers. Step names are PR A's `TEARDOWN_STEPS`.
> - **The short version.** Most of the race goes away once the normal path stops lying about its join:
>   - **The normal path joins its writers until they exit (§3, §4).** It changes `sim_teardown.py` only.
>   - **What is left is the stop path:** a bounded join by design (owner decision 2026-10-30), plus F1. It gets a
>     deferred walk of PR A's own AUT-live steps, which runs when the run's last writer thread exits (§5).
>   - **No new session after-step kind is added**, so the wire lens's design is not the mechanism. Q1 and Q2 say
>     plainly that this departs from the 2026-11-29 scope.
> 
> ## 1. The defect, and what the code shows beyond the issue
> 
> Two code paths restore the registry, and each is a `_CampaignToolLease.restore` snapshot-diff:
> - **T, the tail.** This is `restore_adopted_lease`, called from `release_run_resources` on the run thread.
>   - The normal path calls it with `aut_running=False`, even after `join_aut_thread`'s 300 s join has expired.
>   - The stopped path calls it with `aut_running=aut_thread.is_alive()`, and the step skips while that is true.
> - **H, the handle's safety net** (`console/handle.py::_restore_campaign_lease`, in `_run_sim`'s `finally`). It runs on
>   the run thread, after T. It skips when both `yield_requested()` and `not hub.wait_session_ended(deadline_s=0.0)`
>   hold.
> 
> The facts round 1 confirmed, with its corrections:
> 
> - **F1. H already has v3's defect, gated by the stop.**
>   - `wait_ended` returns False at once for an OPEN session that no loop holds. A fresh handle's instance holds exactly
>     that session, through `_adopt_bio_stack`'s `start_session`.
>   - So under a process stop, a raise skips H with no loop running.
>   - Only a raise in P1–P2 after the respond/speak registration harms anything (executor NIT). That registration is
>     the registry's first write, after `_await_llm_ready_or_refuse`.
>   - `test_the_handle_lease_safety_net_skips_only_under_a_stop_with_a_loop_still_holding_the_session` mocks the
>     probe, so its name hides this.
> - **F2. The stopped path's harm has almost no consumer on the console.**
>   - Every console process stop ends in `handle.stop()`, and `talk()` refuses once `_stopped` is set.
>   - One window remains: `stop()` first waits on `_campaign_lock` (`share(0.3)`, or 60 s). A `talk()` in that window
>     starts a loop, which the pending request makes born-stopped (executor NIT).
>   - The real consumer is an embedder that clears a stop without stopping its handle.
>   - `MaximHandle.stop(deadline=)` makes no process stop request (2026-10-30).
> - **F3. The normal path returns while its writers live.**
>   - Past the 300 s join, `_run_sim` releases `_campaign_lock` and the console's run thread ends. So the console's
>     409 checks read a dead `_active_run` thread, and `rest()` can run `hippocampus.sleep()` beside the loop's own
>     consolidation.
>   - `/new` re-adopts under the live loop (wire SF-1, executor SF-2), and a direct `start_simulation_mode` caller can
>     too.
>   - The loop's dispatch itself ends when `_run_agentic_loop_body` returns.
> - **F4. Not every writer is the AUT loop.**
>   - The DM runtime and the generative runner write `aut_registry` too. On the handle path they run on the run thread
>     and have returned before the tail.
>   - `_dm_thread` exists only for a direct caller with interactive mode ON; the handle forces it OFF (executor NIT).
>     The census found no other writer (wire N-7).
> - **F5. `AgentInstance.shutdown` reports success after an abandon dropped its handed-over steps.**
>   - `abandon` sets `end_done` as an end does, so the shutdown returns True.
>   - `wait_ended` also waits on whatever generation is current, not the one it handed its steps to.
> 
> ## 2. Bird's-eye audit (the divergence rule: a third design in a row)
> 
> The rule's question is "did the action I commanded actually happen?". Here the command is the join, and it did not
> happen.
> 
> 1. **Why does an unstopped run return while its writers live?**
>    - `_wait_for_run` bounds every join, at 5 s, or 300 s for an adopted agent, and then ignores the result.
>      `release_run_resources(tail)` passes `aut_running=False` whatever `is_alive()` says.
>    - The 300 s comes from a review fold (`archive/console_handle_campaign_injection.md`, Exec-S5). Its stated intent
>      was "so full consolidation completes before restore/return": a join to completion, approximated by a constant.
>      No owner decision set it.
>    - Only the stop path was meant to be bounded (2026-10-30). The same lie also lets the throwaway path's
>      `save_session_aut_state` read a live AUT, which `/new` patches over with a 30 s session wait (#1577).
> 2. **What is left once the join is honest?**
>    - On unstopped runs, every row becomes row 1. The gate, the `/new` hole, the console 409/500 split and the
>      decay-before-save order on throwaway runs all go away on that path.
>    - What remains is the stop path, whose bounded join is deliberate (rows 4, 5 and 9), plus F1 and a setup abort
>      after P3 (PR B's ledger).
> 3. **Is session state the cause, or the messenger?** The messenger.
>    - v2, v3 and this note's v1 all looked for a stand-in for "the loop is done": a flag, the session generation, a
>      settlement.
>    - The signal itself was the thread the code already joins.
>    - v1 moved to thread exits, but took the bounded join as given.
> 
> ## 3. The front-gate question: join to exit, then a deferral for the stop path only
> 
> **Join-to-exit rides on existing infrastructure: the join the tail already makes.** It holds, under five conditions.
> Each one is checked in §4 or §11:
> - **(i) A stop that arrives mid-join must bound every remaining wait, once** (X1, §4).
> - **(ii) There must be no wait cycle.** The AUT loop must not be waiting on anything the run thread releases only
>   after the join. The executor's delta round confirmed there is none. What the loop could wait on:
>   - its stop event, set by `_signal_shutdown` and checked at each tick;
>   - its LLM worker: `request_shutdown()` abandons retry backoffs only, not an HTTP call in flight. That call ends at
>     its HTTP timeout, and `STOP_LLM_WORKER` comes later;
>   - synchronous router calls on the AUT thread: the imagination designer and the think tool, bounded only by their
>     HTTP timeouts;
>   - its percept source: `bridge.finish()`;
>   - the prompt handler: the auto handler, or `SimPromptHandler(stop_event=)`;
>   - its own session end: bounded only by consolidation.
> 
>   Neither the DM thread nor the stdin reader is something the loop waits on. Red gate: a loop blocked at a tick
>   leaves the join once `stop_event` is set. A loop inside a blocked synchronous router call leaves at that call's
>   HTTP timeout. Both are measured, not assumed.
> - **(iii) A wedged loop must stay visible and stoppable.** It holds the run thread, so the console shows an
>   adventure running and returns 409. A process stop then bounds the join (i), and the run takes the stop path (row
>   9). That is no worse than main's row 8, and the handle is never left half-restored.
> - **(iv) The cost of the longer wait.** A run's return now waits for its AUT to exit.
>   - The CLI's throwaway run waits for a lightweight session end, not 5 s. Ctrl+C bounds it through (i): `cli_signals`
>     → `request_stop`.
>   - `play_campaign` waits for the persistent agent's full consolidation.
>   - A per-handle `stop(deadline=)` makes no process stop, so it does not shorten that join (bio NIT-4). That goes in
>     the handle docstring.
>   - Both waits are measured at build. **Pass line:** the throwaway's added wait at the median and p95 over the CLI
>     smoke runs is reported in the PR, and any p95 above 30 s goes back to the owner before merge.
>   - Unattended throwaway callers have no human to stop them, so they lose their liveness bound. That is X9, put to
>     the owner in Q1.
> - **(v) The DM thread is joined to exit too.** It is a registry writer (F4).
> 
> **Why the stop path cannot do the same:** its join is bounded on purpose. A stop must end inside its budget, so a
> loop still ending at the bound outlives the tail. Something must run the AUT-live steps after the loop's exit, and
> §5 is that one thing.
> 
> **Why it is not a session after-step:**
> - The session generation starts after the AUT thread does and ends before that thread exits. It can be a talk
>   straggler's generation (W-2, which is late and nearly unreachable, but the straggler hazard is real).
> - It never sees the run thread's writers.
> - A deferral would need thread liveness on top of session state, so it would read both.
> 
> ## 4. PR 1a, the normal path: join the writers until they exit (`sim_teardown.py` only, about 20 lines plus the ceiling)
> 
> - **`join_aut_thread` and `join_dm_thread`, with no stop:**
>   - They join until the thread exits, in 1 s slices.
>   - They log a WARNING every 300 s: "AUT thread on %r still running after %d s; joining to exit (a stop request
>     bounds it)".
>   - The 5 s and 300 s constants go.
> - **A stop seen before a wait step starts bounds every wait after it (X1, narrowed by the executor).**
>   - `_wait_for_run`'s bound provider re-reads `current_stop()` before each step and on each 1 s join slice. It is not
>     the generic `walk_steps`, so the walker stays stop-agnostic (architecture NIT).
>   - On the first non-None read, it assigns `tail.stop` (wire D-3) and fixes
>     `bound = stop.deadline.share(_SIM_TAIL_SHARE)` once. Every remaining wait step uses that bound:
>     `TEAR_DOWN_SUB_SIMULATION`, `STOP_LLM_WORKER`, `SHUT_DOWN_ORCH_INSTANCE`
>     (`shutdown(deadline=bound, loop_wait=bound)`) and `STOP_PLAN_THREADS`.
>   - **What it does not cut:** a stop that arrives INSIDE an already-running `SHUT_DOWN_ORCH_INSTANCE`. That is an
>     unbounded `shutdown()` with no stop, whose own loop wait has the 60 s cap. The bound applies from the next step.
>     The claim is "one share from the step where the stop is seen", not "one share of the whole tail".
>   - **Later readers also re-read the stop.** `end_run` reads `current_stop()` again before `run_roundup` and before
>     the interactive `/new` prompt, and assigns `tail.stop` when it is set. So a stop after the waits still skips the
>     roundup's LLM call and the prompt.
>   - The `tail.stop` readers are the `/new` guard (`_is_interactive and _tail.stop is None`),
>     `build_simulation_result`'s `aut_running`, and `show_report`.
> - **The late-stop branch is "the stopped tail after its waits".** It is not a second `_end_stopped_run`.
>   - It releases with real liveness, then makes one save, with `stop_stage: "late"` provenance computed as
>     `_sim_provenance(..., deadline=bound)`.
>   - **That save runs even when the bound is spent,** because no early report exists. This is what `_end_stopped_run`
>     does when `saved is None` (executor, architecture NIT).
>   - There is no roundup, no second `_signal_shutdown`, no second wait walk, and so no second orchestrator
>     `shutdown()`, whose after-steps would redo its saves (bio N3).
>   - Pinned by four red gates (§11).
> - **`release_run_resources`** computes `aut_running` as `aut_thread.is_alive()` on both paths in PR 1a. In PR 3 the
>   walker derives it from `RunWriters` instead (§5). On the normal path it is False unless a stop arrived mid-join,
>   so the lie goes.
> - **The unattended ceiling (Q1 (a); Y1, Y2).**
>   - **The mechanism: a run-scoped ContextVar, not config.** `config.json` is per machine and cannot tell a human CLI
>     run from a batch, so a config key either bounds the human run too or bounds nobody (Y1).
>     - `sim_teardown.unattended_run(ceiling_s=UNATTENDED_JOIN_CEILING_S)` is a context manager the caller wraps its run
>       in. The default is 300 s, today's adopted bound.
>     - `join_aut_thread` and `join_dm_thread` read it once, on the run thread, the way the setup-abort ledger reads its
>       ContextVar.
>     - It adds no `start_simulation_mode` parameter (`NEW_RUN_CARRIES` parity holds) and no config field: no
>       `CONFIG_FORMAT_VERSION` bump, no schema fixtures, no env alias, and so no conftest scrub.
>   - **Who sets it: a census of the `start_simulation_mode(` and `start_research_mode(` call sites in `src/`** (executor,
>     wire NITs). The census is derived from a grep, not from a hand list. Each site is classified as either attended
>     or wrapped.
>     - **Attended:**
>       - the `cli.py` sites **with interactive mode ON**, where `cli_signals` gives a human Ctrl+C. This includes the
>         menu (`_run_menu_sim`), which sets interactive ON;
>       - `console/handle.py::_run_sim`, a console stop. It enters `sim_teardown.attended_run()`, so no inherited scope
>         reaches it;
>       - the new-goal recursion in `orchestrator.py`, which runs inside its parent's scope.
>     - **CLI-OFF, decided by the owner 2026-11-30 (round 1, wire S3), which reverses v6's census:** a CLI sim run
>       with interactive mode OFF is unattended and gets the ceiling.
>       - The case: a harness runs `maxim --sim --interactive false` under a subprocess timeout. That timeout
>         SIGKILLs, so nobody is there to stop a wedged AUT, and v6's "the `cli.py` sites are attended" held only with
>         interactive ON.
>       - **As built in PR 1a (#1883):** `cli.py::_main_guarded` wraps the whole process in
>         `unattended_run(only_if=_cli_run_is_unattended)`.
>         - `only_if` is read when each run's tail starts, after `_main_impl` has resolved the mode.
>         - OFF gets the ceiling. ON and AUTO (only a non-sim command leaves AUTO unresolved) stay attended.
>       - **That scope covers the CLI's other sim sites:** `_maybe_run_dm_campaign`, `_run_goal_sim` and
>         `_main_impl`.
>       - **Why the console needs `attended_run()`.** The handle forces interactive OFF, which this predicate would read
>         as unattended. A console run is still attended, so the handle overrides the scope it would otherwise inherit
>         through `asyncio.to_thread` or a free-threaded Python thread.
>       - **Pinned by** `test_the_cli_scope_applies_only_with_interactive_off`, and by the census's `_CLI_SCOPED` set
>         in `tests/unit/test_join_to_exit_1866.py`.
>     - **Wrapped:**
>       - `api.imagine`;
>       - `api.campaign`;
>       - `api.research`, through `start_research_mode` → `research_orchestrator.py`'s call;
>       - `simulation/experiment.py::run_campaign`;
>       - `simulation/curriculum_runner.py::run_curriculum`'s `sim_runner(**kwargs)` call (H-2);
>       - `simulation/roy_runner.py`'s `sim_runner(**kwargs)` call (H-2).
>     - **The two runners are wrapped at their own call** (H-2). They alias the function (`sim_runner =
>       start_simulation_mode`, or a `sim_runner` parameter that defaults to it) and call `sim_runner(**kwargs)`
>       directly. They never go through `experiment.run_campaign`, and a `start_simulation_mode(` grep cannot see them.
>       v5's "they reach the sim through the wrapped sites" was false for these two.
>     - **Confirmed covered with no wrap of their own:**
>       - `benchmark.py` → `experiment.run_campaign`;
>       - research → `start_research_mode` → `research_orchestrator.py`.
>     - **`api.run` is not a site:** it never calls `start_simulation_mode`.
>     - **CLI-launched curriculum and research runs get the ceiling too, on purpose** (wire NIT). They reach the wrapped
>       `run_curriculum` and `start_research_mode` calls. A ceiling hit there aborts the rest of a curriculum at that
>       step (`aborted_at`), as any typed abort does.
>     - **The census has two halves, so an alias cannot hide a site** (H-2).
>       - **The static half.** `test_every_sim_call_site_is_attended_or_wrapped` greps `src/` for
>         `start_simulation_mode(`, `start_research_mode(`, `= start_simulation_mode` and `sim_runner(`. It fails on any
>         site it does not classify.
>       - **The runtime half.** `test_every_unattended_entry_point_runs_inside_the_scope` patches `start_simulation_mode`
>         with a spy that records whether the `unattended_run()` ContextVar is set. It then drives each listed
>         unattended entry point with a fake run:
>         - `api.imagine`, `api.campaign`, `api.research`;
>         - `run_campaign`, `run_curriculum`, the roy runner;
>         - `benchmark.py`'s path.
> 
>         Each must reach the spy inside the scope.
>       - A new site must be classified before it merges. A missing wrap is caught by one half or the other, and is
>         never silent: an unwrapped run joins to exit and logs the 300 s WARNING.
>   - **An adopted run ignores `unattended_run()` until PR 3** (architecture NIT).
>     - Before PR 3, a ceiling hit's release is the stop path's skip-and-log, which would leave the persistent
>       registry in campaign shape with no X to run the walk.
>     - So until PR 3, an adopted run joins to exit whatever the scope says. It logs one WARNING,
>       "unattended_run() ignored for an adopted agent until the deferred walk lands".
>     - PR 3 lifts this. Pinned by `test_unattended_run_is_ignored_for_an_adopted_agent_before_pr3`.
>   - **A ceiling hit:**
>     - the join stops;
>     - `tail.join_ceiling_hit = True`;
>     - the release runs with real liveness (`aut_running=True`). In PR 1a that is the stop path's skip-and-log; in PR 3
>       it is the deferral to X;
>     - `build_simulation_result`'s `aut_running` and `save_session_aut_state` are keyed on
>       `tail.stop is not None or tail.join_ceiling_hit` (executor NIT). The result and the AUT-state snapshot then read
>       no live AUT state, as on the stopped path;
>     - the run ends with the typed outcome `aut_join_ceiling`.
>   - **`aut_join_ceiling` is a typed abort, never data (Y2, D22).**
>     - It joins `sim_types.SIMULATION_ABORT_FINISH_REASONS`, so `simulation_exit_code` returns 4 and
>       `is_simulation_run_failure` is True for the console run event, `benchmark.py` and the three runners.
>       `test_sim_types.py`'s pin is updated.
>     - `_resolve_finish_reason` gains a tier for it after `yielded` and `error`, above the `finish_context` status. So a
>       narrator that already called `finish_simulation` cannot turn a ceiling hit into `completed`.
>     - The reason lists in `docs/agents/runtime-tools.md` and `docs/agents/simulation-experiments.md` name it.
>   - **A KeyboardInterrupt in a join slice ends the run as `cancel`, run-local** (Y1, executor delta-3).
>     - This is the notebook case: `api.imagine` with no `cli_signals`.
>     - The handler first calls `orchestrator._stop_by_operator(tail.stop_event, tail.operator_stop)`, which sets
>       `operator_stop`. It also sets `tail.join_interrupted = True`.
>     - **`operator_stop` alone is not enough, which the delta-3 fix missed.** `_resolve_finish_reason` ranks the
>       `finish_context` status ABOVE `cancel`. A run whose narrator had already called `finish_simulation` would
>       still save that narrator's status.
>     - So the ceiling's tier covers both cut-short joins, after `yielded` and `error`, above `finish_context`:
>       - `join_ceiling_hit` gives `aut_join_ceiling`;
>       - `join_interrupted` gives `cancel`.
>     - An interrupted run is never persisted as data (D22).
>     - The join then switches THIS walk to the stop path, through the same bound provider, with its own deadline:
>       `Deadline.after(bio_integration.ABNORMAL_EXIT_CAP_S)`. That is the existing 30 s cap for an abnormal exit
>       with no stop, the source of `stop_budget` here, since no console budget exists.
>     - The release and the save still run, and the interrupt is re-raised after `end_run`.
>     - It is NOT `request_stop()`. That request is process-wide, and with nothing to clear it, every later run in the
>       kernel would start already stopped (Y1).
>     - `test_a_keyboard_interrupt_in_a_join_slice_is_run_local` asserts that no process stop is requested, that the
>       release and the save run, that a second run starts unstopped, and that the saved finish reason is `cancel`. It
>       is parametrized with and without a narrator `finish_context`.
> - **No change** to `start_simulation_mode` (fenced), the handle, or `integration/`.
> - **Rewritten pins (wire NIT 2):**
>   - the `join_timeout == 300.0` pin in `test_with_no_stop_the_tail_keeps_todays_order_and_roundup`;
>   - in PR 3, `test_sim_teardown_steps.py`'s step-signature assertion and its order test.
> - **PR 1a alone is what the 2026-12-06 clock is about** (architecture NIT: the 1a/1b split).
>   - The stop path's remainder (rows 4, 5 and 9, and F1) needs a committed owner exception until PR 3 lands (Q7).
>   - F2 is that exception's reason: the console has almost no consumer for it.
> 
> ## 5. PR 3, the stop path: a deferred walk of PR A's AUT-live steps, at the last writer's exit
> 
> **The table (A-DNB2).**
> ```python
> AUT_LIVE_STEPS = (RESTORE_ADOPTED_LEASE, UNSUBSCRIBE_DN_PAIN_BRIDGE, END_IMAGINATION_SESSION)
> ```
> It is derived from `TEARDOWN_STEPS` in table order. PR A's drift test asserts it is a subset.
> 
> The settlement is no longer a second teardown path. `RunWriters`, in `sim_teardown.py`, holds:
> - the run's writer threads;
> - at most one pending deferred walk: `walk_steps(AUT_LIVE_STEPS, resources, bound=None, aut_running=False)`.
> 
> The resource tuples come from the SimTail (`_TAIL_RESOURCES`) or from PR B's ledger, bound when the walk is
> deferred (A8-N4). The settlement has no arm sites of its own.
> 
> **`aut_running` becomes the walker's routing selector (A-S4).** The walker derives it from
> `writers.any_alive()` before the first AUT-live step, so no caller can pass a wrong value (architecture NIT). When it
> is True, for each step in `AUT_LIVE_STEPS`:
> - `walk_steps` neither calls the step nor skips it;
> - it collects `(step, resource)` into one sealed walk, which it hands to `writers.defer(walk)` after the last
>   AUT-live step.
> 
> So the walk on the run thread keeps the golden order: imagination keeps its slot after `CLEANUP_SANDBOX` (wire SF-5).
> The three step functions drop their internal skip, and `aut_running` leaves the step signature.
> 
> **`start_writer` puts the order into the type (A-S3).**
> - `writers.start_writer(name, target) -> Thread` builds the thread, wraps its target, records it and starts it, in
>   that order.
> - The wrapper's outermost `finally` records the exit through `threading.current_thread()`.
> - There is no separate `hand_to` to forget. PR B's census treats `start_writer` as the arm for a thread.
> 
> **The rule** (check-and-set under one lock, which the executor found race-free):
> - `defer` runs the walk at once if every recorded writer has exited, or never started.
> - Otherwise it stores the walk.
> - The last writer's `finally` takes the stored walk under the lock and runs it after releasing the lock.
> - The walk runs exactly once.
> - **A late `defer`** (executor NIT) arrives after the last writer has already exited. It runs at once on the caller's
>   thread. That is safe, because no writer is alive. PR B's ledger defers before T can, so its walk and T's are never
>   both pending: a step already run or deferred is marked on `RunWriters` and skipped by the next walk.
> 
> **Where it lives and who can see it (A-S2, X2, architecture NIT).**
> - **One place, measured.** `RunWriters` is created at P0 for every run; a throwaway run gets one too.
> - **It is registered at adoption.** The registry key is `instance.tool_registry`, because `AgentInstance` is a
>   `@dataclass` with `eq=True`. That sets `__hash__ = None`, so a `WeakKeyDictionary` keyed by the instance raises
>   `TypeError` at every adoption. The probe confirmed this.
>   - `ToolRegistry` hashes by identity, and it is what the lease snapshots, so it is the natural key.
>   - The map is `sim_teardown._RUN_WRITERS: WeakKeyDictionary[ToolRegistry, RunWriters]`, and holds the latest run's
>     entry.
> - **The public accessors** are `sim_teardown.aut_live_pending(registry) -> bool` and
>   `sim_teardown.aut_live_failed(registry) -> str | None` (it names the failed step). The handle and the console use
>   only these, never the dict.
> - **There is no new `start_simulation_mode` parameter**, so wire N-1 and `NEW_RUN_CARRIES` parity do not apply.
> - **The handle's second snapshot (`_safety_lease`) is deleted.** The adoption's lease is the only one, and H holds
>   no lease of its own (executor NIT).
> 
> **H only reports (X8).**
> - Under PR 3, after PR B, a raise between adoption and T is the case the ledger arms and walks. A third restore path
>   in H would duplicate it.
> - `_restore_campaign_lease` reads the current run's entry. It reads the map before calling `start_simulation_mode` and
>   again after, and an entry that did not change means this run never adopted (wire). Then:
>   - a pending walk → INFO "owed to the AUT exit";
>   - a lease step neither run nor deferred → ERROR `aut_live_lease_missed`, which names the ledger's miss;
>   - no new entry → nothing was leased in this run.
> - It never restores, and reads neither the stop request nor the session. That closes F1, together with the ledger.
> - **What H's report covers.** H runs only in `MaximHandle._run_sim`. A non-decorated caller of the adoption path does
>   not exist: `start_simulation_mode` is the only caller, and PR B decorates it. So H reports misses, and has no
>   window of its own. `test_h_reports_and_never_restores` pins this.
> - **The interim, before PR B and PR 3, is main's H, unchanged.**
> 
> **The gate (narrow now: stop path only).** While `aut_live_pending(registry)` is True:
> - `_adopt_persistent_agent` raises `AdventureStillEnding`. That covers `/new`, direct callers and `play_*`.
>   - The type is a `MaximRuntimeError` subclass in `maxim.exceptions` (X7). It is not in `RUN_REFUSALS`, which is pinned
>     as `SECURITY ∪ CONFIG` (`test_run_refusals_is_both_halves`) and means "the operator must act".
>   - The adoption runs after `capture_start_provenance`, so the refusal relies on PR B's `RELEASE_START_PROVENANCE` to
>     release the serving registration (executor NIT).
>   - **The expected-refusal set (Y3)** is `maxim.exceptions.EXPECTED_RUN_STOPS = RUN_REFUSALS ∪ {StopStillPending,
>     AdventureStillEnding}`. `RUN_REFUSALS` itself is unchanged. Two consumers read the set:
>     - **`cli.py`'s campaign branch changes its line from `except RUN_REFUSALS: raise` to
>       `except EXPECTED_RUN_STOPS: raise`** (wire G-1). It re-raises; it does not print.
>       - `main()` already turns `StopStillPending` into the stop's yield with exit 4, and `_main_guarded` handles
>         exit 2.
>       - The branch is a menu action that returns, so v4's "exits 1" had no mechanism and is withdrawn.
>       - `AdventureStillEnding` cannot reach the CLI: no CLI site passes `persistent_agent=`. Re-raising keeps the set
>         whole rather than special-casing it.
>     - PR B's ledger summary logs WARNING, not ERROR, for anything in the set.
> 
>     Pins:
>     - `test_adventure_still_ending_logs_no_error_in_the_ledger_summary`;
>     - `test_the_campaign_branch_reraises_expected_run_stops`, which asserts a re-raise and never "Failed to load
>       campaign", for each member of the set.
> - The handle's `talk()` and `rest()` raise it too.
> - **The server.**
>   - Its talk and rest routes catch `AdventureStillEnding` before their `except Exception` → 500, and map it to 409,
>     beside "An adventure is running".
>   - The adventure POST calls `handle.adventure_still_ending()` before it spawns its thread, so a run is never
>     "started", then "failed" (wire SF-2, A-S1).
> - **Recovery:** the gate opens at the writer's exit.
> - A failed step keeps it shut, and the message names the step. The way out is `handle.stop()`, which returns False,
>   or a new handle.
> - **Docs.** `MaximHandle`'s docstring and `docs/user/console-api` document `handle.adventure_still_ending()`, the
>   409, and the recovery (Q3, architecture NIT).
> 
> **Gate details (executor SF-5):**
> - the walk is deferred before `_run_sim` releases `_campaign_lock`, and the previous run's walk is checked under
>   that lock before adoption snapshots;
> - `stop()` waits for the pending walk within `deadline.cap(0.5)` after its `shutdown()` wait;
> - `stop()` returns False if the walk is still pending or a step failed. `_stop_result` caches that False (NIT).
> 
> **Faults:** `walk_steps` already isolates each step (`log_swallowed_exception(site=)`). A failed lease step is also
> recorded on `RunWriters`, which keeps the gate shut.
> 
> ## 6. `AgentInstance.shutdown`'s hand-over
> 
> An abandon happens only on an abnormal loop exit with its bound spent, or an `on_session_start` whose restore failed.
> A clean stop passes `abandon_if_expired=False` (executor NIT).
> 
> - **S2, the waiter learns its generation's outcome** (Q4 (a) or (a′)).
>   - A sibling method, `MemoryHub.run_after_session_end_ticket(name, step) -> SessionTicket | None`, keeps the bool
>     method's four `test_session_ledger_after_steps_1438.py` asserts intact (NIT). Callers test the result with
>     `is not None` (bio N2).
>   - `finish_end(run_after_steps=False)` sets `after_steps_dropped` under the ledger lock. It never does so when
>     `begin_end` refused (bio N1).
>   - `_end_or_hand_over` waits on that ticket's `end_done`, capped at `ENDING_WAIT_CAP_S` when no bound is given (wire
>     N-4). If the steps were dropped, it logs `session_after_steps_dropped` and returns False.
>   - That fixes both halves of F5.
>   - `_await_aut_session_end_before_new` keeps `wait_session_ended`: it hands over no step, and a dummy step would
>     log a false ERROR on an abandon (executor NIT, wire NIT 4). Under PR 1 its wait is moot, since `/new` runs only
>     after the writers exit.
>   - The fake hub in `test_persistent_agent_campaign.py` gains `run_after_session_end_ticket` (wire NIT 5). Otherwise
>     `_end_or_hand_over`'s broad `except` would run the steps itself and return True, silently.
>   - A talk loop whose `EndBound` ends in an abandon now makes the per-handle `stop(deadline=)` return False with no
>     process stop. That is consistent, and gets one line in the handle docstring.
> - **S1, the abandon stops the hub's workers itself, with no flush, while still ENDING** (Q4 (a) only; X5).
>   - `MemoryHub.abandon_session` runs `begin_end(ticket)`, then, only if that succeeded, `_stop_workers_unflushed()`,
>     then `finish_end(ticket, run_after_steps=False)`.
>   - The stop happens before CLOSED and `end_done`, so no claimer waiting on `end_done` (the persistent agent's talk
>     loop) can open, restart a fresh extractor, and have it stopped by this abandon.
>   - The "only if `begin_end` succeeded" guard keeps the stale-ticket guard (executor SF-3).
>   - **The open-failure abandon in `on_session_start` gets S1 too** (wire NIT 6, named this time). Its
>     `_restore_on_open` may already have restarted the extractor before the failure. It takes the same
>     `begin_end` → stop → `finish_end` order through one helper, `_abandon_ending(ticket)`, which both sites call.
>   - Today an abandoned hub's extractor keeps draining into live stores, so this changes an outcome (A-S5).
>   - It loses nothing on disk. Neither queue is dropped:
>     - the extractor's queue outlives the stop;
>     - the shared `Hippocampus._capture_queue` stays with `bio_session`, which owns the capture stop.
>   - It does not stop the capture workers, and does not drain the semantic embedder. So it is "the extractor and
>     grounder/completer stop of an end, minus its flush", not "an end minus the flush" (bio S-2).
>   - It logs the extractor's held queue length at WARNING.
> - **B1, one consumer per extractor, folded regardless of S1** (same root cause: a bounded end's
>   `extractor.shutdown(timeout=share)` has the same race today).
>   - **Each worker thread gets its own `threading.Event`**, as `CaptureWorker` did (#1438 PR 0).
>   - **`restart_worker()` starts a new thread unless the current one is alive and not told to stop** (bio NIT-1). The
>     never-started branch stays, for `start_worker=False` (bio_stack's deferred start).
>   - **The X3 conflict, resolved by reading the code.** Both lenses are right, at different grains, and two workers
>     at once are NOT safe.
>     - Bio is right that every ATL call `_process_capture` makes takes the ATL `RWLock`: `find_or_create` → `recall`
>       (read), `store` (write), `add_memory_ref` (write).
>     - Executor is right that the extractor relies on a single consumer:
>       - `ATL.find_or_create` is check-then-act across two lock sections, a `recall` and then a `store`. Two workers
>         on items naming the same concept can each miss it and each create one, which duplicates a concept.
>       - `ConceptExtractor._reverse_index`, a `defaultdict(set)`, is mutated with no lock at all.
>       - So is `_warned_unlinked_situation`.
>     - So per-call locking does not make two consumers safe.
>   - **The fix keeps one consumer:**
>     - **A consumer lock** (`_consume_lock`, a leaf under nothing, taken before the ATL lock) is held around each
>       `_process_capture`. So at most one item is in progress, whichever thread holds it.
>     - **No re-queue (v3's re-check after `get()` is dropped).** Its `put_nowait` could raise `queue.Full` on the
>       bounded queue (`maxsize=200`). It would also move the item behind newer captures, reordering
>       `source_episode_ids`. With the consumer lock it is redundant: a stale worker that took an item processes it
>       under the lock, then sees its own Event and exits. During `paused()` it blocks, then lands its item in the
>       reloaded ATL (bio, executor, wire NITs).
>     - **`_restore_on_open` holds the consumer lock** (through a `ConceptExtractor.paused()` context) across the ATL,
>       AG and cross-layer loads and `rebuild_reverse_index`, so no item is mid-flight during the reload (X3's second
>       half). Lock order: consumer → ATL. Neither `_remove_refs_for` (the Hippocampus deletion callback) nor anything
>       the ATL calls takes the consumer lock.
>       - **Inside `paused()`, nothing takes the consumer lock** (bio NIT). The loads, `rebuild_reverse_index` and
>         `_prune_dangling_refs` never call back into the extractor's consume path, and the moved restart only starts a
>         thread. The lock stays a plain `Lock`, and `test_paused_section_never_reenters_the_consumer_lock` pins it, so
>         a future re-entry fails loudly instead of deadlocking.
>       - **Named (wire NIT):** a concurrent `MemoryHub.shutdown()` flush during the paused reload waits up to its
>         5 s. The flushers are a factory rollback and the after-steps. That cost is accepted: the reload is short,
>         and the flush's timeout bounds it.
>     - **`_remove_refs_for`, a deliberate residual (bio, executor NITs).** The Hippocampus deletion callback pops
>       `_reverse_index[memory_id]` outside the consumer lock, on the deleting thread.
>       - **It is lock-free by choice, for latency** (bio's delta-3 result). Bio audited the consume path: no consumer
>         path reaches the Hippocampus lock, so a Hippocampus → consumer edge would not deadlock.
>       - It still does not take the consumer lock. That lock is held across whole items and across the paused reload,
>         so a deletion (under the Hippocampus write lock) would stall behind an extraction or a reload.
>       - A pop racing an add for the same memory id is lost-or-present, never torn. A lost add leaves one stale ref in
>         the index, which `_prune_dangling_refs` removes at the next hub's first open. (Corrected in PR 1b's bio
>         review: the prune runs once per hub, so a persistent agent's next session on the same hub does not remove it,
>         and the lost case also leaves the ATL's `memory_refs` entry.)
>       - Stated as accepted. No index lock is added.
>   - **Y4, `ATL.find_or_create` made atomic, folded (about 10 lines, same pattern).**
>     - The duplicate-concept race lives in `find_or_create` itself. Its other callers run outside the consumer lock:
>       - `_form_inline_relationships`' alias path, on the worker pool;
>       - `semantic_promoter.py`;
>       - `create.py`.
>     - So the consumer lock alone cannot close it.
>     - `find_or_create` becomes one ATL write section (executor, bio, wire NITs).
>       - It looks the concept up through a lock-free inner `_recall_locked` and stores through a lock-free inner
>         `_store_locked`. The `RWLock` is not re-entrant, so `recall` and `store` themselves cannot be called inside it.
>       - `_evict_one` stays inside the same section.
>       - The `_on_concept_captured` callbacks fire after the section is released, as `store` fires them today, so no
>         callback runs under the ATL write lock.
>     - **The cost, named (architecture NIT).** The write section now covers `recall`'s similarity scan, so a
>       `find_or_create` holds out every ATL reader for the length of that scan.
>       - PR 1b measures it: the p95 `find_or_create` hold time and the reader wait, on a store of the persistent agent's
>         size, reported in the PR.
>       - If the scan dominates, the exact-name lookup moves to a name index, and the similarity scan stays outside the
>         write section.
>     - **`atl_tracer` will undercount (wire NIT).** It wraps `recall` and `store`, so lookups and stores through the
>       inner methods would not be counted. The tracer also wraps `find_or_create` and counts its lookup and store, which
>       is pinned.
>     - **The edge check-then-create** (`find_by_relationship` → `define_relationship`) becomes
>       `ATL.find_or_define_relationship`, and `_form_inline_relationships` calls it.
>       - **It is serialised by the ATL write section only, v4's shape** (H-1, executor and wire).
>         - `agents/bus.py::DependencyGraph._lock` is a plain `threading.Lock`, not an `RLock` as v5 said, following
>           bio. `Semantics.find` takes it, and `define` → `add_node`/`add_edge` takes it again.
>         - Holding it across the find and the define would self-deadlock on the first edge.
>       - The graph lock stays a leaf, taken only inside `find` and `add_edge`. Lock order: ATL → graph. Nothing under
>         the graph lock takes the ATL lock.
>       - Making `DependencyGraph`'s lock an `RLock` is out of scope. It is a shared class, and it also tracks sub-goal
>         dependencies.
>       - **Residual, named:** a direct `atl.semantics` caller that does its own find-then-define outside the ATL write
>         section keeps the duplicate-edge race. Only `_form_inline_relationships` goes through
>         `find_or_define_relationship`. A direct caller found later moves onto it, or is filed.
>     - `reinforce_concept` on the found path moves inside the same section, so the write lock is never taken twice.
>     - The consumer lock stays, for `_reverse_index` and the reload pause.
>     - Red gates: `test_concurrent_find_or_create_makes_one_concept` and
>       `test_concurrent_edge_creation_makes_one_edge`, both barrier probes across two threads.
>   - **X6.** `is_running()` returns False for a worker told to stop, even while it is still alive. `MemoryHub.shutdown`
>     then never waits out the full 5 s flush on a stale worker inside a stop budget. Same root cause, one line, with
>     its own pin.
>   - **Red gates:**
>     - `shutdown(timeout=0)`, then an immediate re-open: the worker is running after 1 s;
>     - at most one `_process_capture` is active (a barrier probe);
>     - `is_running()` is False right after `shutdown(timeout=0)`;
>     - a stale worker's item lands once, in the reloaded ATL.
> - **Bio S-1, folded (under 10 lines).** `_restore_on_open` restarts the extractor before `atl.load_safe()` clears and
>   reloads the ATL, so backlog concepts race the reload. The restart moves AFTER `rebuild_reverse_index` and
>   `_prune_dangling_refs` (bio NIT-2), and inside the paused section.
> - **Residual, named (bio N3):** a second `shutdown()` after an abandon redoes the dropped saves.
> 
> S1 and S2 also change `docs/wiring/session-end-seams-per-runtime.md` (wire N-3), and the bio-memory brief's
> session-ownership invariant names their tests.
> 
> ## 7. The DN pain bridge and imagination
> 
> - **DN (bio S-3, X4, Y5).** `DefaultNetwork.stop()` is not terminal: `configure_for_mode` runs every tick from
>   `loop_gates`, calls `stop()` for a mode that has the DN disabled, and calls `start()` later.
>   - Moving the pain unsubscribe into `stop()`, as v2 did, would therefore kill DN pain learning silently after a
>     mode cycle, because `start()` re-subscribes nothing.
>   - **The Percept re-subscribe is split out: #1871 (filed separately, embodiment lens; Y5).**
>     - `stop()` unsubscribes the Percept handler, and `start()` never re-subscribes it. Today a DN restarted after a
>       mode cycle has no Percept intake.
>     - On the robot, the DN holds motor control (`build_default_network(maxim=self if has_robot ...)`). Re-subscribing
>       would resume percept-driven reflexes after every cycle. That commands Reachy motion, so it needs
>       `docs/agents/embodiment.md`'s hardware-safety section and its own lens.
>     - Pain does not need it: the bridge subscribes itself in `PainCircuitBridge.__init__` and stays subscribed across
>       a cycle. v3's fold is withdrawn, and this note changes nothing about Percept intake.
>   - **Recommended (Q5 (a)): a terminal close.**
>     - **`DefaultNetwork.close()`** runs `stop()`, then `pain_bridge.close()`, and marks the DN closed.
>       - `start()` after `close()` refuses: it logs a WARNING and starts nothing.
>       - `close()` is idempotent.
>       - Pinned by `test_start_after_close_refuses` (bio, wire NITs).
>     - **The new `PainCircuitBridge.close()`** undoes whichever subscription its constructor made: whoever subscribed
>       unsubscribes.
>       - `pain_bus.unsubscribe(self._on_pain)` on the bus branch;
>       - `self._detector.remove_pain_callback(self._on_pain)` on the legacy no-bus branch (executor, wire NITs).
>     - **`_start_default_network`** hands `session.stop_default_network` the controller's terminal close, not
>       `dn_ctrl.stop`. So `bio_session` runs it once, on every exit path, abandon included, on the loop's thread.
>       Mode cycles still call `stop()` and `start()` and keep the pain subscription.
>   - **The production owners it fixes (wire NIT).** There are three `build_default_network` sites:
>     - the orchestrator's AUT (the adopted agent's persistent bus);
>     - `bio_stack.py`;
>     - `embodied_runtime/agentic_runtime.py`'s per-wake DN on `bio.pain_bus`, which today leaves one dead bridge
>       subscribed per wake.
> 
>     Each one's subscriber count is asserted to return to its baseline after its loop ends. Whether each site's loop
>     reaches `bio_session`'s close is measured at build. A site whose loop does not reach it calls `close()` from its
>     own teardown.
>   - **`UNSUBSCRIBE_DN_PAIN_BRIDGE` stays in the table as a backstop.** It is no longer a no-op. It must run whenever
>     `session.stop_default_network` stayed None (executor): when the DN never started, the config disabled it, or the
>     loop never reached setup. It calls the same idempotent `pain_bridge.close()`.
>   - The executor's delta round measured that the loop's `dn_ctrl` wraps the same DN that `build_default_network`
>     built.
>   - **Not a DN behaviour change, now that Percept is split out** (architecture NIT).
>     - Mode cycles keep pain delivery as today, and the terminal close only removes a dead subscriber.
>     - `behavioral_graduation_candidates.md` was still walked for DN and loop-gate rows. The finding: no row depends on
>       a stale bridge's pain learning. That is to be confirmed in the PR description.
>   - **Red gates:**
>     - a stop→start mode cycle, then pain is still delivered to the bridge;
>     - `close()` leaves each owner's subscriber count at its baseline, on both bridge branches;
>     - `start()` after `close()` refuses.
>   - Until PR 3 lands, a `body=` handle can deliver SEM pain to a stale bridge (architecture N1, wire N-7).
> - **Imagination (wire SF-4, executor SF-1).** It is inert for adopted agents, since injection forbids `entity_ref`
>   (HONESTY NOTE). So it acts on throwaway runs only.
>   - Under PR 1, an unstopped throwaway run decays before `save_run_report` → `save_session_aut_state`, as main does
>     when the join returns.
>   - Under a stop with an expired join, main skips the decay entirely. The deferred walk decays later, in memory, and
>     after the save, so `--resume-sim` and `carry_aut_from` read the same undecayed links as on main. That is no
>     regression, so the AUT-state save does not wait for the walk.
>   - **Named (executor NIT):** on the stop path, X's decay can run while the late `save_session_aut_state` is still
>     serializing the NAc, so that snapshot can carry a mix of decayed and undecayed links. Whether the NAc's dump and
>     the decay share a lock is measured at build. If they do not, the decay takes the dump's lock. A mix across links
>     is accepted either way: on main the decay never runs at all.
> - **On the persistent-agent path, imagination's decay never reaches disk (bio S-4): #1867** (`Deferred because:
>   owner-decision`, filed separately).
>   - `nac.json` is saved in phase b, before the decay, and `AgentInstance.shutdown` saves only the hippocampus and the
>     cerebellum.
>   - So for an adopted agent, every row below decays in memory only.
>   - A throwaway run's AUT-state snapshot does carry the decay on an unstopped run, per #1867 (wire NIT 1).
> 
> ## 8. Every case: who runs the AUT-live steps, when, the registry's end state, what is logged
> 
> X is the `start_writer` `finally` on the last writer thread. "Deferred" is one WARNING, `aut_live_steps_deferred`,
> that names each step and the thread it waits for. Each run logs the existing INFO line ("Campaign tool lease
> restored on %r ..."), with `by=`. As §7 says, every decay is in memory only (#1867).
> 
> | Case | Who, when | Registry after | Logged |
> |---|---|---|---|
> | 1. Normal run (PR 1 makes every unstopped run this one) | T, after the writers exit | baseline before the report save | INFO by=tail; a WARNING every 300 s while joining |
> | 2. Normal run, a stop arrives mid-join | the rest of the walk is bounded once, then T, or a deferral as in 4 or 5 (X1) | as 3, 4 or 5 | as 3, 4 or 5; `tail.stop` set |
> | 3. Stopped run, join returned | T | baseline | INFO by=tail |
> | 4. Stopped, join expired, loop ends in bound | T defers; X runs it | campaign shape until X (the gate is shut), then baseline | WARNING deferred; INFO by=aut-exit |
> | 5. Stopped, join expired, loop's end abandoned (loop body raised under an expired bound) | T defers; X runs it after `_aut_worker` catches the re-raise | baseline; the extractor stopped (S1) | ERROR per dropped after-step; INFO by=aut-exit; `shutdown()` False (S2) |
> | 6. Raise in setup P0–P2 | PR B's ledger (no writer exists, so it runs at once); before PR B, main's H, unchanged | baseline | WARNING by=setup-abort; H: ERROR `aut_live_lease_missed` only if the ledger missed it |
> | 7. Raise in P3–P7 | PR B's ledger defers if the AUT thread is alive; H only reports | as 4 | as 4 |
> | 8. Throwaway run | imagination only; as 1, 3 or 4. On the stop path, X's decay can overlap the late AUT-state save (§7) | no lease | as 1, 3 or 4 |
> | 9. A writer never exits (wedged) | normal path: the join holds the run thread until a stop bounds it, then as 4 with no X | campaign shape: correct while the loop dispatches | the gate refuses with 409; `stop()` False. For unattended throwaway callers, see X9 and Q1 |
> | 10. `/new` | only when `tail.stop` is None, which X1 now keeps true; so after 1, once the writers have exited | baseline before re-adoption | — |
> | 11. The agent's own session, or a talk straggler | never read; at most the AUT's claim fails (`SessionHeld`), the thread dies, then as 1 or 3 | baseline | — |
> 
> **The interim (executor SF-4).** Between PR 1 and PR 3, rows 4, 5 and F1 behave as on main: skipped, logged, never
> run. Row 7 without PR B is main's live-loop restore, which H does unless a stop is requested. PR 1 makes neither one
> worse.
> 
> ## 9. The invariant
> 
> **[engineering]** A run's AUT-live steps run exactly once, never while a registry writer of that run is alive, and
> are never dropped. The one exception is a writer that never exits (row 9): that case is reported, and the gate
> stays shut.
> - **"Exactly once"** is the spy count of step calls. On main, H's second call is a no-op diff (architecture N3).
> - **For an adopted agent, the steps are in-memory only;** persisting them is #1867.
> - **A companion invariant (B1/X3):** a `ConceptExtractor` has at most one item in `_process_capture` at a time, and
>   none during the open's ATL reload.
> - **Regression guard:** `tests/unit/test_aut_live_steps_1866.py` + `tests/unit/test_concept_extractor_one_consumer.py`.
> 
> ## 10. Inputs and how each could lie
> 
> | # | Input | How it could lie | Answer |
> |---|---|---|---|
> | 1 | `thread.is_alive()` | False before `start()`; True while X unwinds | `start_writer` records the thread before `start()`; X's exit flag is read under the lock |
> | 2 | `current_stop()` | read once at `end_run`'s entry; a stop can arrive mid-walk | read before each wait step and on each join slice; the first read fixes the bound and assigns `tail.stop` (X1) |
> | 3 | The join's result | ignored today (§2.1) | the release reads `RunWriters`, else `is_alive()` |
> | 4 | Session state and the ticket | OPEN with no loop vs a live loop; a straggler's generation; `end_done` set on an abandon; the current generation vs the handed one | never read for the AUT-live steps; S2's waiter holds its own ticket |
> | 5 | `_campaign_lock` and `_active_run` | released or dead while a loop lives | under PR 1 this happens only under a stop; the gate reads `aut_live_pending` |
> | 6 | `aut_running` | hard False on the normal path; a caller can pass anything | derived by the walker from `RunWriters`; only a routing selector |
> | 7 | The lease snapshot | two today; the second can be taken of a campaign-shaped registry | one, at adoption; adoption refuses while a walk is pending |
> | 8 | The map entry H reads | the latest run's, not this one's (wire) | H compares the entry before and after its call; keyed by `tool_registry`, because `AgentInstance` is unhashable (X2) |
> | 9 | "One extractor worker" | a stale worker alive after its stop, holding an item (X3) | per-thread Event and the consumer lock (no re-queue); `is_running()` excludes a stopped worker (X6); `find_or_create` and the edge create are atomic, for callers outside the lock (Y4) |
> | 10 | `DefaultNetwork.stop()` as "the end" | it is also a mode toggle, called every tick (X4) | the terminal `close()` owns the pain unsubscribe, and `start()` after it refuses; Percept intake is #1871 |
> | 11 | The run-side signal | a raise before T on a non-handle path (executor NIT) | the decorated `start_simulation_mode` is the only adoption caller, and PR B's ledger covers it; X still runs a deferred walk |
> | 12 | Process exit | daemon threads die without their `finally` | the registry is in-memory only |
> | 13 | "Unattended" | config cannot tell a batch from a human run (Y1) | a run-scoped `unattended_run()` scope set by each unattended entry point, pinned by a census |
> | 14 | The finish reason | `finish_context` outranks every later reason, so a ceiling hit could read as `completed` (Y2) | `aut_join_ceiling` gets its own tier above `finish_context`, inside `SIMULATION_ABORT_FINISH_REASONS` |
> 
> ## 11. Tests, and where each change lands
> 
> **Red gates (`xfail(strict=True)` on main):**
> - **Rows 1 and 2:**
>   - `test_an_unstopped_run_joins_its_aut_until_exit` (row 1, which used to be row 2);
>   - X1's four: `test_a_mid_join_stop_bounds_shut_down_orch_instance`, `test_a_mid_join_stop_walks_each_wait_once`,
>     `test_a_mid_join_stop_ends_the_tail_within_one_share_from_the_step_it_is_seen` and
>     `test_a_mid_join_stop_sets_tail_stop` (row 2);
>   - `test_a_stop_after_the_waits_skips_the_roundup_and_the_new_prompt` and
>     `test_the_late_save_runs_with_a_spent_bound` (executor NITs);
>   - **The ceiling (Y1, Y2):**
>     - `test_a_ceiling_hit_ends_aut_join_ceiling_with_exit_4`;
>     - `test_a_ceiling_hit_outranks_finish_context`;
>     - `test_every_sim_call_site_is_attended_or_wrapped` (the grep-derived census);
>     - `test_unattended_run_is_ignored_for_an_adopted_agent_before_pr3`;
>     - `test_a_ceiling_hit_reads_no_live_aut_state` (`build_simulation_result` and `save_session_aut_state`);
>     - `test_a_keyboard_interrupt_in_a_join_slice_is_run_local`, in which no process stop is requested, the release
>       and the save run, and a second run starts unstopped.
> - **§3 (ii):** `test_a_loop_blocked_at_a_tick_leaves_the_join_once_stop_event_is_set`.
> - **The stop path:**
>   - `test_a_stopped_run_whose_join_expired_runs_the_walk_at_the_aut_exit` (row 4);
>   - `test_an_abandoned_loop_end_still_runs_the_walk` (row 5);
>   - `test_a_setup_raise_under_a_stop_restores_with_the_instances_own_session_open` (F1, through the ledger);
>   - `test_h_reports_and_never_restores` (X8);
>   - `test_h_reads_the_current_runs_entry` (X2, wire);
>   - `test_adoption_registers_under_the_tool_registry` (X2; this is the `TypeError` probe).
> - **Exactly once, and the gate:**
>   - `test_the_aut_live_walk_runs_exactly_once` (spy count, a barrier stress), and
>     `test_a_late_defer_runs_once_on_the_caller` (executor NIT);
>   - `test_adoption_refuses_while_a_walk_is_pending` and `test_new_never_readopts_a_campaign_shaped_registry` (rows 10
>     and 7, wire SF-1);
>   - `test_adventure_still_ending_maps_to_409` (talk, rest, and the adventure pre-check), and
>     `test_adventure_still_ending_is_not_a_run_refusal` (X7: `RUN_REFUSALS` is unchanged);
>   - `test_adventure_still_ending_logs_no_error_in_the_ledger_summary` and
>     `test_the_campaign_branch_reraises_expected_run_stops` (Y3, G-1).
> - **Reclassified from pins** (executor NIT, wire N-6): main's H reads the straggler, and main calls `.restore` in T and H.
>   - `test_a_talk_stragglers_live_claim_is_never_read_as_the_campaign_loop`;
>   - the `src/`-only census `test_every_lease_restore_goes_through_the_walk`.
> - **Order:** `test_the_imagination_slot_keeps_golden_order` (wire SF-5).
> - **S2:** `test_an_abandoned_generation_reports_its_dropped_after_steps_to_the_waiter` and
>   `test_the_waiter_waits_for_the_generation_it_handed_to`.
> - **S1 (X5):**
>   - `test_a_stale_ticket_abandon_stops_no_workers`;
>   - `test_an_abandon_stops_the_extractor_unflushed_while_ending`, in which a claimer waiting on `end_done` finds a
>     running extractor after its open;
>   - `test_the_open_failure_abandon_stops_the_restarted_extractor`.
> - **B1, X3, X6 and S-1:**
>   - `test_a_zero_timeout_stop_then_reopen_leaves_the_worker_running`;
>   - `test_at_most_one_process_capture_is_active`;
>   - `test_a_stale_workers_item_lands_once_in_the_reloaded_atl`;
>   - `test_concurrent_find_or_create_makes_one_concept` and `test_concurrent_edge_creation_makes_one_edge` (Y4);
>   - `test_is_running_is_false_for_a_worker_told_to_stop`;
>   - `test_no_item_is_processed_during_the_atl_reload`;
>   - `test_the_extractor_restarts_after_the_reverse_index_rebuild`.
> - **DN (X4, Y5):**
>   - `test_a_mode_cycle_keeps_pain_delivery`;
>   - `test_dn_close_unsubscribes_its_pain_bridge_on_both_branches`;
>   - `test_each_dn_owner_returns_to_its_subscriber_baseline` (the orchestrator, `bio_stack` and `agentic_runtime`);
>   - `test_start_after_close_refuses`;
>   - `test_the_backstop_step_runs_when_the_dn_never_started`.
> 
>   The Percept mode-cycle test belongs to #1871.
> 
> Rows 4 and 5 are parametrized only over steps the fixture builds. An adopted agent has no imagination trigger, so
> row 8 covers imagination (NIT).
> 
> **Rewritten:**
> - `test_the_handle_lease_safety_net_skips_only_...` and
>   `test_under_a_stop_a_live_aut_skips_the_releases_that_act_on_its_state`, now "deferred, then run at exit";
> - PR 1: `test_with_no_stop_the_tail_keeps_todays_order_and_roundup`'s `join_timeout == 300.0` pin;
> - PR 3: `test_sim_teardown_steps.py`'s signature assertion and order test (wire NIT 2);
> - `test_persistent_agent_campaign.py`'s fake hub gains `run_after_session_end_ticket` (wire NIT 5).
> 
> **Deletion probes:** removing each of these fails its tests:
> - the per-step stop re-read and the `tail.stop` assignment;
> - X;
> - the walker's routing;
> - the gate;
> - the ticket flag;
> - the per-thread event;
> - the consumer lock;
> - the atomic `find_or_create`;
> - the atomic edge create;
> - the ceiling's tier;
> - the census;
> - the `is_running()` change;
> - the moved restart;
> - S1's ENDING order;
> - `close()`'s pain unsubscribe, on either branch;
> - `start()`'s refusal after `close()`.
> 
> **Landing (A-S6, D7):**
> - **PR 1a, before PR B: what the 2026-12-06 clock is about** (architecture NIT).
>   - It covers join-to-exit with X1, the run-local KeyboardInterrupt, the `unattended_run()` ceiling with
>     `aut_join_ceiling` (Y1, Y2), and the entry points' wraps.
>   - The `sim_teardown.py` part is about 20 lines; the ceiling, the finish reason and the wraps add about 40 more.
>   - It touches no fenced text and needs no consumer-lock design.
> - **PR 1b, under the bio lens:** B1, X3, X6, S-1 and Y4 (`memory/concept_extractor.py`, `memory/atl.py`,
>   `integration/memory_hub.py`), plus S2 (`integration/`, `agent_factory.py`). It can land before or after PR B.
> - **PR 2 is #1839 PR B, unchanged.**
> - **PR 3, after PR B.**
>   - `AUT_LIVE_STEPS`, the walker routing, `RunWriters`, H, the gate and the 409 mapping;
>   - S1, and the DN terminal `close()` (X4), if taken. The Percept re-subscribe is #1871, not here.
>   - The `start_writer` lines land inside PR B's extracted P6 helper and SimRun's P3 slice, coordinated with
>     maxim-e6 (the P3 fence). Each move gets its own commit.
> - **Docs, changelog, reviews.** Each PR has its own fragment and its own three-lens review, and PR 1b adds the
>   bio-memory lens. S1, S2 and B1 also edit `docs/wiring/session-end-seams-per-runtime.md` and the bio-memory
>   brief's session-ownership invariant (wire N-3). PR 1b also adds the new lock-order edges to the bio-memory brief:
>   consumer → ATL, ATL → graph, and `_recall_locked` and `_store_locked` as lock-free inner methods (architecture NIT).
> 
> ## 12. Owner decisions (asked together; the strict option first)
> 
> **DECIDED 2026-11-30 (owner), every recommendation taken:**
> 1. **Q1 (a):** join-to-exit, plus the `unattended_run()` 300 s ceiling at the census sites. A ceiling hit ends as
>    `aut_join_ceiling` (exit 4). This overrides the 2026-11-29 scope.
> 2. **Q2 (a):** the deferred walk at the last writer's exit (PR 3, after #1839 PR B). This overrides the 2026-11-29
>    scope.
> 3. **Q3 (a):** the typed `AdventureStillEnding` (in `EXPECTED_RUN_STOPS`, not in `RUN_REFUSALS`), at adoption and
>    in `talk`/`rest`, mapped to 409, with the POST pre-check.
> 4. **Q4 (a):** S1 (while ENDING, at both abandon sites) plus S2.
> 5. **Q5 (a):** a terminal `DefaultNetwork.close()`, the bridge's two-branch close, and the backstop step. Percept
>    goes to #1871.
> 6. **Q6 (a):** Y4 folds into PR 1b.
> 7. **Q7 (a):** PR 1a (stacked on PR A #1865) lands before #1839 PR B, inside the 2026-12-06 clock. PR 1b follows
>    when its bio round converges, then PR 3 after PR B. The committed exception is `repaid_by` PR 3 and expires at
>    PR 3's merge or the 1.3.5 cut. It also covers the normal path if PR A slips.
>
> **Also decided 2026-11-30 (owner, PR 1a round 1, wire S3), which reverses Q1's census:**
> - A CLI sim run with interactive mode OFF is unattended and gets the ceiling.
> - Console runs stay attended.
> - Built in PR 1a (#1883) as `cli.py::_main_guarded`'s `unattended_run(only_if=_cli_run_is_unattended)`, plus
>   the handle's `attended_run()` (§4).
> - The cost list under Q1 (a) below reads with that change.
> 
> 1. **The normal path.**
>    - **(a) Strict, recommended:** join-to-exit for every unstopped run, throwaway included. Unattended entry points
>      wrap the run in `unattended_run()`, which sets a 300 s ceiling that ends in the typed abort `aut_join_ceiling`
>      (§4). **This overrides the 2026-11-29 scope**, which started from the wire lens's after-step design.
>      - **The mechanism, one choice (Y1):** a run-scoped ContextVar set by the caller. It is not a config key: config
>        is per machine and cannot tell a batch from a human run. It adds no `start_simulation_mode` parameter and no
>        config format bump.
>      - **Its cost, stated plainly:**
>        - **An opt-in that has to be maintained.** Every library sim call site must be wrapped: `api.imagine`,
>          `api.campaign`, `api.research`, `experiment.run_campaign`, and the curriculum and roy runners'
>          `sim_runner(**kwargs)` calls. `benchmark.py` and research reach the sim through those.
>          - The census is derived from a grep of the call sites, so a new site fails it until it is classified.
>          - A new caller of an attended site gets no ceiling, and hangs loudly (the 300 s WARNING) until something
>            stops it. Since the CLI-OFF decision above, that means a CLI path with interactive ON. A CLI path with it
>            OFF is inside `_main_guarded`'s scope.
>          - CLI-launched curricula get the ceiling, and a hit aborts the rest of the curriculum.
>        - **A wedged throwaway AUT costs an unattended caller 300 s, not 5 s.** That is the price of the ceiling being
>          long enough for a real session end.
>        - **Each ceiling hit is a typed abort (exit 4)** that the benchmark and runners record as a failure, where on
>          main the same run was reported `completed` beside a live thread.
>        - **A KeyboardInterrupt in a join slice ends the run locally,** not process-wide, and the interrupt is
>          re-raised after the release and the save.
>        - **Harnesses bounded only by a subprocess timeout** keep whatever bound that timeout gives them. A timeout
>          shorter than the ceiling still kills the run mid-tail, as it can today.
>    - (a′) The same, but without the ceiling. Unattended hangs are accepted and recorded, and only the run-local
>      KeyboardInterrupt is kept.
>    - (b) Join-to-exit for adopted runs only. The throwaway run keeps its 5 s join, and with it the lie in its
>      imagination and AUT-state save, which would be filed.
>    - (c) The 2026-11-29 scope as given: the wire lens's after-step design, plus thread liveness (v1 §2's holes).
> 2. **The stop path.**
>    - **(a) Strict, recommended:** the deferred walk at the last writer's exit (§5), after PR B. It adds no session
>      after-step kind, which **overrides the 2026-11-29 scope** in the same way.
>    - (b) The wire lens's abandon-surviving after-step kind.
>    - (c) Keep main's skip and commit an owner exception for the stop path on F2's grounds, with no consumer on the
>      console.
> 3. **The gate's location and the refusal.**
>    - **(a) Strict, recommended:** at adoption (covering every run entry) and in the handle's `talk`/`rest`.
>      - It raises the typed `AdventureStillEnding`, a `MaximRuntimeError` outside `RUN_REFUSALS` (X7). The server maps
>        it to 409, and the adventure POST pre-checks it.
>      - Documented with `handle.adventure_still_ending()`.
>      - A failed step keeps the gate shut until `stop()` or a new handle.
>    - (b) On the handle only: `/new` and direct callers bypass it.
>    - (c) No gate: rely on `_stopped`, and document the embedder residual.
> 4. **`AgentInstance.shutdown`'s hand-over.**
>    - **(a) Strict, recommended:** S1, done while ENDING and at both abandon sites, plus S2. B1, X3, X6 and S-1 land
>      either way.
>    - (a′) S2 only. An abandoned hub's extractor keeps draining, as today.
>    - (b) An abandon-surviving after-step kind that carries the worker stop.
>    - (c) Leave it as the residual from §8.4 of `orchestrator_simrun_approach.md`.
> 5. **The DN pain bridge (X4, Y5).**
>    - **(a) Strict, recommended:**
>      - a terminal `DefaultNetwork.close()` that `bio_session` calls, and that a later `start()` refuses;
>      - a `PainCircuitBridge.close()` that undoes both subscription branches;
>      - the table step kept as a real backstop.
> 
>      The Percept re-subscribe is split out to #1871, with an embodiment lens, because on the robot it resumes
>      motion reflexes.
>    - (b) The same, with the Percept re-subscribe folded back in. This needs an embodiment-lens round, a
>      hardware-safety check of the resumed reflexes through `goto_target`'s clamp, and a walk of
>      `behavioral_graduation_candidates.md`, all inside this PR.
>    - (c) Keep it as a deferred AUT-live step only.
> 6. **The ATL atomicity (Y4).**
>    - **(a) Strict, recommended:** fold it into PR 1b. `find_or_create` becomes one write section, and so does the edge
>      check-then-create; about 10 lines, the same pattern.
>    - (b) Leave the ATL untouched here. The consumer lock covers only the extractor's own calls. The pool alias path
>      and `semantic_promoter` keep the duplicate-concept race, filed with `Deferred because: owner-decision`.
> 7. **Order, and the clock.**
>    - **(a) Recommended:**
>      - PR 1a before PR B, inside the 2026-12-06 clock for the normal path. PR 1a stacks on PR A (#1865), whose
>        step table it edits. If PR A slips past the clock, the committed exception covers the normal path too, until
>        PR 1a merges (architecture NIT);
>      - PR 1b, under the bio lens, when its round converges;
>      - PR 3 after PR B.
> 
>      The stop path's remainder (rows 4, 5 and 9, and F1) needs a committed owner exception, filed `repaid_by` PR 3.
>      It expires when PR 3 merges, and in any case at the 1.3.5 release cut. If PR 3 has not merged by then, the
>      exception comes back to the owner.
>    - (b) Everything after PR B, with one exception for the whole issue.
> 
> ## 13. Folds
> 
> **Round 1 (v1 → v2):**
> 
> | Finding | Disposition |
> |---|---|
> | A-DNB1 | **Taken: the pivot.** Join-to-exit is §3–§4 and Q1; the audit is §2. The settlement shrinks to the stop path (§5) |
> | A-DNB2 | Taken: `AUT_LIVE_STEPS` from `TEARDOWN_STEPS`, a deferred `walk_steps`, no arm sites of its own, golden order kept (§5) |
> | B1 | Taken: a stop Event per worker, folded regardless of S1; widened by X3 and X6 (§6) |
> | wire SF-1, exec SF-2 (`/new`) | Gone under PR 1 (row 10); the adoption gate covers the rest; red gate kept |
> | wire SF-4, exec SF-1 | Answered, and the lens withdrew SF-4: PR 1 keeps decay-before-save when unstopped; the stop path is no worse than main's skip; row 8 (§7) |
> | wire SF-2, A-S1 (500s) | Mostly gone (unstopped runs keep the lock); stop path: typed refusal → 409, POST pre-check, docs, recovery (§5, Q3) |
> | A-S2 | Taken: created at P0, registered at adoption; no new parameter; the second snapshot is deleted (§5). Keyed per X2 |
> | A-S3 | Taken: `start_writer` (§5) |
> | A-S4 | Taken (the lens accepted the selector form): `aut_running` is the walker's selector, derived from `RunWriters` |
> | A-S5, bio S-1, S-2 | Taken: Q4 split; held queue logged; S-1 folded (after the rebuild, per NIT-2); S1's losses and what it keeps stated (§6) |
> | bio S-3 | Weighed, then corrected by X4 (§7, Q5) |
> | bio S-4 | Separate: #1867, cited in §7 and §9 |
> | exec SF-3 | Taken; it is now "only if `begin_end` succeeded" (§6) |
> | exec SF-4 | Stated as the interim (§8) |
> | exec SF-5 | Taken (§5, gate details) |
> | A-S6 | Taken: the PR 1/2/3 split, the maxim-e6 fence, D7 (§11) |
> | A-S7 | Taken: §12 states each override; join-to-exit, the gate's location, the typed refusal and S2-only are all asked |
> | round-1 NITs (exec, wire N-1–N-7, bio N1–N3, arch N1, N3, N4) | Folded, as listed in v2 (§5–§11); wire N-1 is moot (no new parameter) |
> 
> **Delta round 1 (v2 → v3):**
> 
> | Finding | Disposition |
> |---|---|
> | X1 (A2-S1, exec SF-2, wire D-3) | Taken: one stop read per step, a bound fixed once, `tail.stop` assigned, the late-stop branch with no second signal or walk; 4 red gates (§4) |
> | X2 (A2-S2, exec SF-1, wire D-1) | Taken: keyed by `instance.tool_registry` (the architecture preference); public accessors; H reads the current run's entry (§5) |
> | X3 (exec SF-3, wire NIT 3) | Taken. **Conflict resolved by reading the code:** ATL calls are locked one by one, but `find_or_create` is check-then-act, and `_reverse_index` and `_warned_unlinked_situation` take no lock, so two consumers are unsafe. Fix: consumer lock, re-check after `get()` with re-queue (the re-queue was dropped in v4), reload under `paused()` (§6) |
> | X4 (exec SF-4, wire D-4) | Taken: terminal `close()` and `PainCircuitBridge.close()`; `start()` re-subscribes Percept (latent bug folded); the backstop runs when the DN never started (§7, Q5) |
> | X5 (bio D-SF1) | Taken: the stop runs while ENDING, through `begin_end` → stop → `finish_end`; the open-failure site is named and covered (§6) |
> | X6 (bio D-SF2) | Taken: `is_running()` excludes a worker told to stop (§6) |
> | X7 (wire D-2, arch NIT) | Taken: a `MaximRuntimeError` in `maxim.exceptions`, outside `RUN_REFUSALS`, caught before the routes' 500 (§5, Q3) |
> | X8 (A2-S3) | Taken: H only reports; no window outside the ledger, since the decorated function is the only adoption caller; what H holds is stated (§5) |
> | X9 (wire D-5) | Owner question: Q1 (a1)/(a2)/(b), with the callers named |
> | arch NITs | One place for `RunWriters`; `aut_running` derived; Q6's (now Q7's) exception names `repaid_by` and an expiry; the §3 (iv) pass line; `adventure_still_ending()` in Q3's docs: all folded |
> | exec NITs | §3 (ii) re-pointed at `stop_event`, the synchronous router calls named; a late `defer`; the provenance dependency; the `/new` waiter keeps `wait_session_ended`; row 8's overlap with the save: all folded |
> | wire NITs 1, 2, 4, 5, 6 | Folded: #1867's scope (§7), rewritten pins (§4, §11), no dummy step (§6), the fake hub (§6, §11), the open-failure abandon (§6) |
> | bio NIT-1–4 | Folded: restart wording, restart after the rebuild, NIT-3 moot for Percept, the per-handle stop docstring; `play_campaign`'s return time measured (§3 (iv)) |
> 
> **Delta round 2 (v3 → v4):**
> 
> | Finding | Disposition |
> |---|---|
> | Y1 (A3-S1, wire E-1) | Taken. One mechanism: a run-scoped `unattended_run()` ContextVar set by each unattended entry point, with a 300 s default and a census, so there is no config field and no format bump. It lands in PR 1a with the stop path's skip-and-log, and PR 3 defers instead. The KeyboardInterrupt is run-local, never `request_stop()`. Q1 states the cost (§4, Q1) |
> | Y2 (wire E-2) | Taken: `aut_join_ceiling` is in `SIMULATION_ABORT_FINISH_REASONS` (exit 4); it has its own tier above `finish_context`; both briefs' reason lists name it (§4) |
> | Y3 (A3-S2) | Taken: `EXPECTED_RUN_STOPS`; `cli.py`'s campaign branch re-raises it (corrected by G-1) and PR B's ledger summary logs it at WARNING; two pins (§5) |
> | Y4 (bio R2-SF1) | Taken, as recommended: an atomic `find_or_create` and an atomic edge create, folded into PR 1b; the consumer lock stays. The ATL-untouched alternative is Q6 (b) (§6) |
> | Y5 (executor) | Taken, as recommended: the Percept re-subscribe is split out to #1871 (embodiment lens); v3's fold is withdrawn; Q5 (b) is the fold-back with its safety cost (§7) |
> | re-queue NIT (bio, exec, wire) | Taken: re-queue dropped; the stale worker processes its item under the lock (§6) |
> | `close()` NITs (bio, exec, wire) | Taken: terminal, with `start()` refusing after it; both bridge branches; `agentic_runtime` named; per-owner subscriber counts (§7) |
> | `_remove_refs_for` NIT (bio, exec) | Stated as a deliberate residual: lost-or-present, never torn; pruned at the next hub's first open (corrected in PR 1b); no new lock edge (§6) |
> | X1 "one share" NIT (exec) | Narrowed to "from the step where the stop is seen"; the stop is re-read before the roundup and the `/new` prompt (§4) |
> | late-stop NITs (exec, arch) | Taken: the save runs with a spent bound; provenance gets `deadline=bound` (§4) |
> | `tail.stop` NIT (arch) | Taken: assigned in `_wait_for_run`'s bound provider, not in `walk_steps` (§4) |
> | PR split NIT (arch) | Taken: PR 1a (the clock) and PR 1b (bio lens) (§11, Q7) |
> | X4 behaviour-change NIT (arch) | Moot for Percept (#1871); the graduation walk is recorded (§7) |
> | `paused()` flush NIT (wire) | Stated: a concurrent flush waits up to its 5 s (§6) |
> 
> **Delta round 3 (v4 → v5): architecture and bio CONVERGED; executor and wire each owed one SHOULD-FIX.**
> 
> | Finding | Disposition |
> |---|---|
> | executor SF (KeyboardInterrupt saves `completed`) | Taken: `_stop_by_operator` plus `tail.join_interrupted`. The executor's fix alone was not enough: `finish_context` outranks `cancel`, so the interrupt shares the ceiling's tier above it. `stop_budget`'s source is named (`ABNORMAL_EXIT_CAP_S`). The test asserts `cancel`, with and without a narrator `finish_context` (§4) |
> | wire G-1 | Taken: `except EXPECTED_RUN_STOPS: raise`; v4's "exits 1" is withdrawn; the pin asserts a re-raise (§5) |
> | `find_or_create` inner methods NIT | Taken: `_recall_locked` and `_store_locked`; `_evict_one` in the section; callbacks after the release (§6) |
> | edge-lock NIT (bio, wire) | Taken in v5, then corrected by H-1 in v6 (see below) |
> | ceiling `aut_running` NIT (exec) | Taken: keyed on `tail.join_ceiling_hit` too (§4) |
> | adopted + `unattended_run()` NIT (arch) | Taken: ignored, with a WARNING, until PR 3; pinned (§4) |
> | census NIT (exec, wire) | Taken: grep-derived, every site attended or wrapped; `api.run` dropped; `api.research` and `experiment.run_campaign` added (§4) |
> | CLI curriculum/research NIT (wire) | Stated: they get the ceiling on purpose, and a hit aborts the rest of the curriculum (`aborted_at`) (§4) |
> | Q7 stacking NIT (arch) | Taken: PR 1a stacks on PR A; a slip extends the exception to the normal path (Q7) |
> | Y4 contention NIT (arch) | Taken: measured in PR 1b, with a name-index fallback (§6) |
> | lock-order brief NIT (arch) | Taken: PR 1b adds the edges to the bio brief (§11) |
> | `_remove_refs_for` NIT | Taken: bio's result replaces "not audited"; lock-free by choice, for latency (§6) |
> | `paused()` re-entry NIT (bio) | Taken: nothing re-enters; a plain `Lock`, pinned (§6) |
> | `atl_tracer` NIT (wire) | Taken: named, and the tracer wraps `find_or_create` (§6) |
> 
> **Final check (v5 → v6):**
> 
> | Finding | Disposition |
> |---|---|
> | H-1 (executor and wire, cross-confirmed) | Taken. `DependencyGraph._lock` is a plain `Lock`, so v5's hold across find and define would self-deadlock. `find_or_define_relationship` is serialised under the ATL write section only; the graph lock stays a leaf; the order is ATL → graph; the `RLock` change is out of scope; a direct `atl.semantics` caller's duplicate-edge race is named as a residual (§6) |
> | H-2 (wire) | Taken. `run_curriculum` and the roy runner alias `start_simulation_mode` and are wrapped at their own `sim_runner(**kwargs)` calls. The census greps aliases too, and a runtime spy asserts the scope for each listed entry point. `benchmark.py` and research are confirmed covered (§4, Q1) |
> 
> **Owed:** nothing further by the stop rule. H-1 and H-2 are corrections in already-covered classes (lock order, census
> completeness). The owner sees the plan with §12's seven questions.
> 