# SimRun: run state for the `start_simulation_mode` slices (approach note)

> **Status:** v3 2026-11-27 (orchestrator session, maxim-e6; 1.3.5 D9, line 4). No code yet.
> - **Round 2** (delta, a fresh reader across all three lenses) returned 0 DO-NOT-BUILD, 5 SHOULD-FIX and 3 NITs.
>   All are folded and tagged D-S1 to D-S5 and D-N1 to D-N3.
>   - **NEW class:** cross-phase function-local imports (D-S1) and module-attribute spies (D-S2). The orchestrator
>     re-measured the import table (§3a).
>   - D-S5 flipped decision 3's recommendation to the strict option.
>   - Not converged, because a new class appeared. A delta round 3 is owed on D-S1 to D-S5 only.
> - **Round 3** (delta, a fresh reader) returned 0 DO-NOT-BUILD, 3 SHOULD-FIX and 1 NIT, folded as R3-S1 to R3-S3
>   and R3-N.
>   - The one new class, R3-S1, came from the D-S4 fold. A pre-move mypy edit would break the free swallow credit.
>     Its fix deletes that plan.
>   - R3-S2 and R3-S3 are completeness fixes in already-covered classes.
>   - The reviewer judged that a docs-only check of R3-S1's deletion closes the round. No further full round is
>     owed. Design CONVERGED.
> - **Round 1** (three lenses: Executor, Architecture, Wire integrity) returned 2 DO-NOT-BUILD, 15 SHOULD-FIX and
>   10 NITs. All are folded and tagged below:
>   - E (Executor): DNB, S1–S6, N1–N4;
>   - A (Architecture): DNB1–2, S3–S6, N;
>   - W (Wire integrity): S1–S6, N1–N5.
> - **Cross-confirmed folds:**
>   - unpack into the original local names (E-DNB, A-DNB2, W-N1);
>   - the executor before the fear gate is a bypass (E-S1, A-S3, W-S2);
>   - the provenance-order pins (E-S5, A-S5, W-S5);
>   - `new_run_settings` stays out of `SimRun` (E-S2, A-S5, W-N4).
> - **A-DNB1 reversed v1's recommendation:** strict rule (d) costs about 55 lines, not the budget, so it is now the
>   recommendation.
> - A delta round on v2 is owed before the owner sees the plan.
> - The owner decisions are in §7 and are asked together (development-flow rule 3).

## 1. The problem, measured

Measured on origin/main at `70f0fa88` with an AST pass over the function. The pass reads every `Name` store and
load in the body, and counts a nested def's free names as reads at the def's phase.

- `start_simulation_mode` spans **1,816** lines (the baseline pin) and has 27 parameters and 6 nested defs.
  **816 lines** must go for `1323.functions-1000`.
- **147 assigned locals**, plus 92 function-local import names and 1 `except ... as` name. The kickoff's 155
  counted them differently.
- **68 of the 147 cross a phase boundary**: one phase writes them and a later phase reads them. That is why the
  slices so far have been small.

The phases, in source order, with line numbers at `70f0fa88`. "Reads in" counts the names each phase reads from
earlier phases or from parameters (imports excluded; A-DNB1).

| # | Phase | Lines | Span | Reads in |
|---|---|---|---|---|
| P0- | prologue: the prompt-handler refusal, the `sim_debug` merge, `_carried_settings(locals())`, the function-local imports. **Stays in the function** (E-S2) | 1083–1105 | 23 | — |
| P0 | setup: the stop-reset, start stamp, adopted agent, session id, stop event, routers, bridge, percept source, sandbox and pain bus | 1106–1204 | 99 | params |
| P1 | build the AUT | 1205–1718 | 514 | 17 |
| P2a | build the narrator: memory, registry, research tools, LLM worker | 1719–1812 | 94 | 19 |
| P2b | late AUT wiring: PainDetector, DefaultNetwork, the narrator's executor and instance, the pain layers, the fear gate, the imagination trigger, the scene manifest | 1813–2158 | 346 | ~18 |
| P3 | banner, telemetry, `_aut_worker`, the AUT thread. **Since #1881:** `_aut_worker` is a 29-line closure that calls the module-level `_run_sim_aut` (161 lines, its body as it was); P3 is 71 lines at `3bcea18e` (see below) | 2159–2307 | 149 | |
| P4 | §9 campaign dispatch | 2308–2440 | 133 | |
| P5 | goal or resume injection | 2441–2464 | 24 | |
| P6 | §10 stdin | 2465–2671 | 207 | |
| P7 | §11 stall detector and the orchestrator loop | 2672–2758 | 87 | |
| P8–9 | the `SimTail` hand-off and the post-sim prompt | 2759–2816 | 58 | |

**P2b is its own phase.** The roadmap's "`build_orchestrator`" slice is mostly not the narrator. P2b writes the
AUT's pain detector, its DefaultNetwork, the pain- and fear-wrapped `aut_executor`, and the imagination trigger.
The narrator's executor is built between the AUT's DefaultNetwork and the pain-layer `try` (lines 1859–1866;
E-N2). Pulling it forward into P2a would reorder side effects. Order alone would also allow one builder for P2a and
P2b together (E-N2). This note keeps them apart because P2a and P2b read different inputs and own different
things.

**Arithmetic.** P0 + P1 + P2a + P2b is 1,053 lines. Under strict rule (d), D-N2 re-measured each call site with its
kwargs in and its unpack out:
- P0: about 31 lines;
- P1: about 40;
- P2a: about 33;
- P2b: about 27.

That is about 130 lines, which puts the function at about 895 lines. Every extracted piece must also be ≤1,000 lines (`split_from`).

**Re-measured at `3bcea18e` (2026-12-07, after #1881, #1865, #1883 and #1926).** The table above stays at
`70f0fa88`, and its line numbers are from then.
- **The pin.** `start_simulation_mode` is **1,568** lines (`function_length_baseline.json`), down from 1,816, so
  **568 lines** must go for `1323.functions-1000`, not 816.
- **#1885 (#1839 PR B, the §10 slice).** On its merge with main it measured 1,459 lines: the P6 stdin move, minus
  the ledger's arm lines. Its pin is re-measured on the merge that lands it.
- **P3 is 71 lines:** the banner, the substrate telemetry, the `aut_error` list, the `_aut_worker` closure and
  `aut_thread.start()`.
  - #1881 moved the AUT thread's body into the module-level `_run_sim_aut` under strict rule (d). Every keyword
    keeps its local name.
  - **The closure is 29 of P3's 71 lines.** It passes 26 keywords, all read from earlier phases. When the
    `build_aut` and `wire_aut_late` slices land, it unpacks from `SimAut` and `SimAutLate` instead.
- **The four builders' "about 895 lines" estimate is from `70f0fa88`.** Their phases have moved since. Each builder
  re-measures its own span and call site on the merge it lands on, and does not cite this estimate.

## 2. The front-gate question: why not grow `SimTail`, or reuse `LoopRun`?

`SimTail` (`simulation/sim_teardown.py`) cannot carry this, for three reasons:
1. **It is assembled last.** Its 42 fields include results that exist only after the loop (`orch_error`,
   `fixture_result`, `dm_rollup`). Built at P0, half of them would be `None` for 1,700 lines and assigned along the
   way, the shared mutable state this decomposition removes.
2. **It is mutable by contract.** `end_run` writes `tail.stop` once.
3. **It is the tail's contract.** Growing it widens what the tail can reach for no reader's benefit.

`LoopRun` has the right shape (frozen, built once by one builder) and the wrong content. **So: new frozen
dataclasses shaped like `LoopRun`. `SimTail` and `sim_teardown.py` stay unchanged.** The 42-line `SimTail(...)` call
moves into a helper whose every parameter is **required and keyword-only**, the run-time results included (W-S6).
`SimTail.stdin_thread` defaults to `None`, so a helper with defaults would let a forgotten `stdin_thread` drop
#1541's join silently.

## 3. The shape: staged frozen bundles, unpacked into the original names

**Each builder returns a frozen bundle, and the caller unpacks it into the locals' existing names**, as loop slice
1 did with `LoopRun` (the baseline's history: "unpacked into the loop's existing local names").

```python
run = build_sim_run(debug=debug, ...)          # P0, ~99 lines leave
session_id, stop_event, bridge = run.session_id, run.stop_event, run.bridge   # ...one line per field
```

The unpack is what keeps each move verbatim (E-DNB, A-DNB2, W-N1):
- the moved text reads the same names, so its AST is unchanged;
- the golden and the text pins in `_orchestrator_source.py`, `test_persistent_agent_campaign.py` and the rest keep
  their strings;
- `lint_no_silent_swallows` credits the moves for free, because each enclosing `try` dumps identically. Without
  the unpack, rewriting `aut_component_registry` to `aut.component_registry` changes the key of the swallow at
  line 2005 and needs a `swallow_moves.json` record (W-table);
- rule T is met. Rewriting about 110 later reads as `run.x` would charge about 115 touched lines against about 118
  of shrink, a margin one ruff re-wrap could overturn (A-DNB2, E-DNB). The unpack touches about 17 lines;
- the diff stays inside the moved phase, which keeps rebases onto D7's behaviour branches cheap.

Under strict rule (d), a builder's keyword parameters carry the original local names, so the moved text needs no
prologue (D-N1).

**The one exception to "unpack into the original name"** (D-S3): the fear-gated executor and the cold router. If the
pattern were applied mechanically, it would write `aut_executor = aut.aut_executor_unwrapped` and reopen the
bypass. So:
- `aut_executor_unwrapped` is never unpacked. It is passed straight into the `wire_aut_late` call, whose parameter
  is named `aut_executor`, because the moved P2b text reads and re-binds that name.
- `aut_router_cold` is treated the same way for `build_aut`.

`test_sim_run.py::test_ungated_handles_flow_only_into_their_builder` checks this in `start_simulation_mode`'s AST:
- `Attribute(attr="aut_executor_unwrapped")` occurs exactly once, as the `aut_executor=` keyword value of the
  `wire_aut_late` call;
- `aut_router_cold` occurs exactly once, as the `aut_router=` keyword of the `build_aut` call;
- no `Name` store of `aut_executor` comes before the unpack of `wire_aut_late`'s result.

No field name appears in two bundles. The same test asserts that over the four dataclasses.

### 3a. Function-local imports (D-S1, measured)

The body has 92 function-local import names. These 24 are bound in one phase and read in a later one:

| Bound in | Name | Read in |
|---|---|---|
| P0- | `AutonomyController`, `AutonomyLevel`, `SupervisionPolicy`, `LLMWorker`, `build_memory`, `build_decision_engine` | P1, P2a |
| P0- | `build_tool_registry` | P1 |
| P0- | `MaximAgent`, `Observer`, `InspectAUTTool`, `SpawnSubSimulationTool` | P2a |
| P0- | `DamageComponentTool`, `SetEntitySensorTool` | P2b |
| P0- | `SimulationBridge`, `ConversationalSource` | P0 |
| P0- | `run_agentic_loop` | P3, P7 (stays) |
| P0 | `sim_agent_context` | P3, P7 |
| P1 | `FileSystemEnv`, `RuntimeState` | P2a |
| P1 | `AgentFactory` | P2b |
| P3 | `display_status`, `display_summary`, `get_active_display`, `_emit` | P5, P6, P7 (P3 onward; not moved by these steps) |

The rules:
- **Each builder re-imports lazily, inside its own body, every name it reads.** It never imports at module level.
- **The function keeps only what its remaining code reads.** Of the P0- imports, that is `run_agentic_loop`.
  `sim_agent_context` is bound in P0, so the function needs its own import of it once P0 moves.
- **Each step removes the P0- imports that its move leaves unused.** Removed lines shrink the function, and the
  added `sim_agent_context` line counts as touched for rule T.

**Spies on module attributes** (D-S2, which generalises E-S6): **a builder imports lazily every name that a test
patches on that name's source module.** Today that covers:
- `bridge.SimulationBridge`: `test_bounded_stop_sim_1438` patches `bridge_mod.SimulationBridge`, and a module-level
  import in `sim_run.py` would leave that guard passing dead;
- `bootstrap.build_tool_registry`: `test_api_expansion` patches the string `"maxim.runtime.bootstrap.build_tool_registry"`
  and drives the real function to P1's registry build. A module-level import in `sim_aut_build.py` would leave that
  patch dead (R3-S3).
- the display and report-writer spies in `_orch_harness.py`.

Each step's PR searches `tests/` for every patch form on the source module of each import it moves:
- `setattr(<alias>, "<Name>", …)` and `patch.object(<alias>, "<Name>")`;
- the `(alias, "<Name>")` tuple lists that `_orch_harness.py` and `test_tty_stdin.py` loop over;
- the dotted strings `"pkg.mod.Name"` in `patch(...)` and `monkeypatch.setattr(...)` (R3-S3).

| Bundle | Built by | Fields (the cross-phase locals it writes) |
|---|---|---|
| `SimRun` | `build_sim_run(*, debug, ...)` (P0) | `session_id`, `stop_event`, `operator_stop`, `bridge`, `orchestrator_source`, `llm_router`, `aut_router_cold`, `aut_pain_bus_early`, `sim_tmpdir`, `sim_sandbox`, `sim_workspace`, `sandbox_root`, `start_time`, `start_provenance`, `adopted`, `aut_agent_id` |
| `SimAut` | `build_aut(...)` (P1) | the AUT's agent, state, env, memory, memory hub, hippocampus, NAc, registry, LLM worker, autonomy, decision engine, energy registry, component registry, entity map, thought gate, bio-enrichment pipeline, instance, `_sim_prompt_handler` (read in P4, P6 and P7; E-S4), `resume_record`, `sandbox_dirs`, `aut_router`, `aut_pain_bus` (the stack's own bus, #1858; §9 item 7), and **`aut_executor_unwrapped`** |
| `SimOrch` | `build_orchestrator(...)` (P2a) | the narrator's agent, state, env, memory, registry, LLM worker, autonomy, decision engine, `is_observe_only`, `experiment_log`, `aut_introspector`, `_aut_embodiment` (read in P2b; E-S4) |
| `SimAutLate` | `wire_aut_late(...)` (P2b) | `aut_default_network`, **`aut_executor`** (pain- and fear-wrapped), `aut_imagination_trigger`, `orch_executor`, `orch_instance` |

Notes on the table:
- **No field name appears in two bundles** (A-S3). The fear-gate bypass three lenses found is closed by naming
  (E-S1, A-S3, W-S2). The executor before the pain layers and the fear gate is `SimAut.aut_executor_unwrapped`,
  and only `wire_aut_late` may read it. The gated one is `SimAutLate.aut_executor`, which §9 (line 2379),
  `_aut_worker` (2240; since #1881 its closure passes it to `_run_sim_aut`) and the `SimTail` helper (2796) read. `aut_router` re-binds through `_warm_aut_router`,
  which returns its argument, so the object is the same (E-verified). It still gets distinct names:
  `SimRun.aut_router_cold` is readable only by `build_aut`, and `SimAut.aut_router` by everything after.
- **Re-bound parameters** are returned by the builder that re-binds them and unpacked in the caller under the same
  name: `debug` (P0-, before any builder; E-N1) and `experiment_log` (P2a).
- **Stays out of every bundle:**
  - `new_run_settings`. The function keeps `_carried_settings(locals())` in P0-, and no builder calls `locals()`
    (E-S2, A-S5, W-N4).
  - The function-local imports that later phases use (`LLMWorker`, `AutonomyController`, `run_agentic_loop`, …).
    They stay in P0-.
  - The run-time results: `aut_thread`, `stdin_thread`, `_dm_thread`, `_dm_error`, `dm_rollup` (the `nonlocal`
    in `_dm_worker`; the §9 slice must return it and `_dm_error` explicitly, E-N4), `orch_error` and the campaign
    results.
  - The 79 phase-local names.
- **Frozen** like `LoopRun`. The objects they hold stay mutable, and a handle cannot be re-bound.
- **CC3 does not apply**: never persisted, never on a wire. The docstrings say so, as `SimTail`'s does.
- **Modules** (A-N):
  - `simulation/sim_run.py` holds the four dataclasses, `build_sim_run` and the `SimTail` assembly helper;
  - `simulation/sim_aut_build.py` holds `build_aut` and `wire_aut_late`;
  - `simulation/sim_orch_build.py` holds `build_orchestrator`. `narrator.py` already means narrative generation,
    so the name follows the `orch_*` locals.
- **Logger:** the new modules keep `logging.getLogger("maxim.simulation.orchestrator")`, as `stall_detector.py`
  does (W-N2). Three tests set caplog levels on that name. No production consumer matches on it.
- **Lazy imports stay lazy** (E-S6). `_orch_harness.py` spies on `display_status`, `display_summary` and the
  report writers as module attributes, so a builder must not hoist those imports to module level.

## 4. Rule (d)

Rule (d) (roadmap_1_3_x.md §The decomposition) is: "Extracted functions take individual fields (or `ctrl`) as
explicit keyword arguments, never the whole `LoopRun`." It lets **a reader of the call site see what a function
depends on.**

v1 claimed `wire_aut_late` would need about 30 kwargs. Measured, it needs about 18–20. P1 needs 17 and P2a 19.
Strict rule (d) costs about 55 more call-site lines than (d′) across the three builders (A-DNB1). The total
call-site cost of all four steps, with kwargs in and unpacks out, is about 130 lines, which leaves the function at
about 895 lines (D-N2). **Recommended: rule (d) binds the orchestrator builders, as written.**
- Builders take individual fields as keyword-only arguments and return a bundle, which the caller unpacks.
- The bundles are return types only. No function takes one as a parameter, except the `SimTail` assembly helper,
  which takes fields too.

**The alternative (d′), not recommended:** builders take the earlier bundles whole and declare a per-builder
`READS` (keyed by builder, not by module, A-DNB1). It saves about 55 lines. It loses half of what rule (d) protects,
because the call site no longer shows the dependencies. If it were chosen, the check would fail on:
- any load of a bundle parameter that is not the `.value` of an `Attribute`;
- any store to a bundle parameter;
- any bundle passed as a call argument (W-N1);
- any declared field that is never read.

It would walk nested defs and lambdas, and would come to about 60 lines (A-DNB1).

## 5. Import direction, patch seams and pins

- **No re-exports, and no extracted module imports `orchestrator.py`, transitively** (A-S6). The test walks the
  import closure like `test_loop_setup.py::loop_import_closure`, because `curriculum_runner.py` lazily imports
  `orchestrator` and a direct-only check would miss it.
- **Helpers move with their only caller** (rule (a)). Eighteen module-level helpers are called only from P0–P2b,
  for example `_build_run_llms`, `_setup_sim_sandbox`, `_restore_aut_from_session`, `_fear_gate_aut_executor`,
  `_aut_agent_config` and `_register_research_tools`. Two of the eighteen came with #1838 (the #863 fixes, §6):
  `_trace_sem_tools` (P1) and `_sem_trace` (P1 and P2b). Both go to `sim_aut_build.py`. (The scene-manifest
  SEM_TRACE lines are P2b too, so they move to `wire_aut_late` and can use `_sem_trace` there. If an emit that stays
  in `orchestrator.py` is ever routed through it, the helper still lives in `sim_aut_build.py`, and `orchestrator.py`
  imports it from there, which is the allowed direction.)
- **v1's "tests that patch `orchestrator.<x>` keep working" was false** (W-S1, E-S3). With no re-export, a patch
  fails loudly. With one, it silently stops intercepting. For example, `test_bounded_stop_sim_1438`'s guard
  "no provenance capture under a stop" would pass dead. **Each step's PR re-points the patch targets of the
  helpers it moves.** The inventory at step 1 is:
  - `test_bounded_stop_sim_1438` (`capture_start_provenance`);
  - `test_agent_router_slots_1228` and `test_offline_startup_10a` (`_build_shared_router`, `_build_aut_router`,
    `_build_run_llms`; drop 10a's existing no-op `build_primary_router` patch, W-N5);
  - `test_offline_call_sites_10b`;
  - `test_harness_identity_1003` and `test_new_slice_1453` import `_restore_aut_from_session` (step 2);
  - `test_tty_stdin` and `_orch_harness.py` patch `_select_aut_prompt_handler` through `(orch, "<name>")` tuples. Its
    only caller is in P1, so it moves at step 2 (R3-S2);
  - `scripts/o19_rerun.py` cites it.

  A new test, `test_sim_run.py::test_orchestrator_patch_targets_are_read`, checks that every
  `setattr(orchestrator, "<n>")` or `"maxim.simulation.orchestrator.<n>"` target in `tests/` is **read** in
  `orchestrator.py`: an `ast.Name` load outside its own import, not just a definition. It resolves the module's aliases
  (`orch`, `orch_mod`, `orchestrator`) from each test's import statements. It matches `setattr` and `patch.object`
  calls, `(alias, "<str>")` pairs and dotted-string targets (R3-S2). Otherwise a kept import of
  the module-level `capture_start_provenance` would leave the patch dead (D-N3).
- **The `_orchestrator_source.py` registry** (W-S5):
  - run code goes in `PARTS`;
  - moved helpers go in `MOVED_MODULE_HELPERS`, never `PARTS`, because a helper whose body repeats call-site
    strings would make the string pins vacuous;
  - every new module joins `EXTRACTION_MODULES`;
  - the `PARTS` entries already filed under `orchestrator.py` (`_build_run_llms`, `_warm_aut_router`,
    `_build_*_router`, `_register_narrator_sim_tools`, and #1838's `_trace_sem_tools` and `_sem_trace`) are
    re-pointed.
- **Pins that move with P0 at step 1, and are re-pointed on purpose:**
  - the provenance order, `capture_start_provenance` before `_build_run_llms` (`test_report_provenance_m1.py`,
    `test_config_sparse_1_2.py`). Both calls go into `build_sim_run`, and the pin follows them there.
  - the other function-specific pins in `test_narrator_reliability` and `test_persistent_agent_campaign`. Each
    PR lists which of them it touches.
- **The `locals()` trap:** P0- keeps `_carried_settings(locals())` ahead of any binding. The golden's `new_goal`
  arm pins what it carries.
- **Pre-check done:** the stall arm's re-homing on the §11 clock landed (#1259 closed 2026-11-01).
  `_orch_harness.py` drives `StallDetector.CLOCK`.

## 6. The gates, per PR

- **Golden:** `test_orchestrator_characterization_golden.py` stays byte-identical, and the test file stays
  unchanged.
- **Characterization first:** characterization tests for the moved code land in their own commit first.
- **Function length:**
  - Lower `start_simulation_mode`'s pin.
  - `build_aut` (514) and `wire_aut_late` (346) are new pins over 200 lines. Each needs a `split_from` exception
    **and an `accepted_new_debt` record** under `lint_release_gates` rule 4 (A-S4, W-S4). That record class is
    self-approved, so it is an owner decision (§7.3).
  - From then on, rule T charges every edit to them.
- **Coverage:**
  - Each new module with 25 or more statements gets its own new floor in the same PR, under the split rule
    (`lint_coverage.py`). The SUM rule has no tolerance.
  - `orchestrator.py`'s floor (76.8%, 241 missing) is re-pinned from CI's run.
  - The 80% changed-line gate counts every moved line, so the characterization commit must take each moved block
    to 80% (A-S4).
- **mypy:**
  - The new modules start at zero errors on the ratchet.
  - Three of `orchestrator.py`'s seven current errors come from `_spec`: P1 binds it as a `ModuleSpec` at line 1691,
    and P2b uses it as a dict at lines 2006–2007. **No edit fixes them.** Step 2 puts P1 and P2b's `_spec` in
    different functions, and the errors go away by scope. Step 2 re-pins `orchestrator.py`'s mypy ratchet count
    from 7 to 4.
  - An edit at lines 2006–2007 would sit inside the swallow-keyed `try` at line 2005. That would end the move's
    free credit, so v3's pre-move fix is withdrawn (R3-S1).
  - Joining `run_mypy_public.sh` requires zero errors, so the new modules join it if they reach zero.
- **The #863 sites** (W-S3): `release_gates.json`'s three DROP-class sites are at lines 1638 (P1), 2063 and 2071
  (P2b), under the immutable `site` `orchestrator.py::start_simulation_mode`. Nothing checks that they still
  resolve. **Recommended: land the three #863 step-2 fixes before the builder moves.** They are behaviour-class,
  which fits D7 and "filing is not fixing".
  - They are not all small (D-S4). Sites 2063 and 2071 are 6-line drops.
  - Site 1638's `try` wraps the joins and an entity and modulator loop (lines 1638–1658). Dropping it re-indents
    about 20 lines, and rule T charges re-indented lines.
  - Every PR inside the pinned function must shrink it by the lines it touches. So **each #863 fix extracts its
    SEM_TRACE block into a module-level helper in the same edit**, and pays for itself. A `touch_exemptions`
    record is not used.
  - **Landed in #1838** (2026-11-27). The tool listing is `_trace_sem_tools`, and every emit goes through
    `_sem_trace`. The ACTIVE line sits in the construction `try`'s `else:`, so a fault there raises and is not
    reported as a construction failure. The same PR drops the six other such wraps in `simulation/` and holds the
    package at zero (`tests/unit/test_sim_trace_unwrapped_863.py`). The step-2 move still records where each site
    went, since the gate's `site` stays `orchestrator.py::start_simulation_mode`.
- **Setup-abort teardown** (#1839; owner decision 2026-11-27: built into the slices). A raise anywhere between the
  workspace opening (P0) and the main `try` (about line 2709) leaks what setup has started. That means the open sim
  log and both `LLMWorker`s' lanes, plan loggers and concept extractors (10 threads, measured after a P2b raise).
  Later in setup it also means the AUT thread (P3), the DM thread (P4), the stdin reader (P6) and the stall thread
  (P7 head). Nothing tears them down, because `end_run` is reached only from the main `try`. This predates the
  slices. **Its design is owed as its own approach-note section, adversarially reviewed, before the §10 slice** (the
  first slice that moves a thread start). It must meet the constraints #1838's review rounds found:
  - It covers the whole window, including a builder or slice function that raises partway, after it has started
    a worker but before it returns its bundle.
  - It runs a subset of `end_run`, never `end_run` itself. `end_run` needs a full `SimTail` (W-S6) and makes the
    `run_roundup` LLM call. The subset includes every resource step of `release_run_resources`, including the
    DefaultNetwork's pain-bus unsubscribe from an adopted agent's persistent bus (or a duplicate pain learner
    accumulates per campaign) and the imagination session end. Best done by factoring those steps into
    per-resource callables that both paths call, so the two teardown lists cannot drift.
  - It names the PR that first introduces it, and how the §10, §9 and builder PRs take part under strict rule (d).
  - Its registration lines are not verbatim move text. They go in a commit after each verbatim-move commit (D7), and
    any that land in still-inline code (P0's tail, P3, P5, the P7 head) are rule-T touches with a stated cost.
  - It states how much setup text a wrapping `try` re-indents at the landing point (P3, P5 and the P7 head stay
    inline after `wire_aut_late`, and so does P0 until `SimRun` merges), or it picks a shape that re-indents
    nothing.
  - It tests a raise at each phase boundary (P1, P2a, P2b, P3, P4, P6, P7) and asserts that no new thread is alive
    and sim logging is off.
- **World-clock census** (W-N3): `world_clock_census.py` fences `simulation/orchestrator.py`. The new modules get
  the same `_FENCED` rule in the PR that creates them, and the line-2 lane hears about it, since M72 is "absolute
  from birth".
- **Not applicable:** the layer lint, because `simulation` is not in `audit.LAYER_RULES`. The orphan lint passes,
  since `orchestrator.py` imports the new modules (A-N).
- **Review:** three lenses before each PR opens, and a delta round after any `src/` fold. D7 puts verbatim moves
  last.

## 7. Owner decisions (asked together; the strict option first)

> **DECIDED 2026-11-27 (owner), every recommendation taken:**
> 1. strict rule (d);
> 2. staged frozen bundles, unpacked into the original names;
> 3. split `build_aut` and `wire_aut_late` into sub-builders of 200 lines or fewer, in the same PR, with no
>    `accepted_new_debt`;
> 4. re-scope the last slice into `build_orchestrator` + `wire_aut_late`;
> 5. roadmap order, the #863 fixes first, and `SimRun` merging last under D7.
>
> **ADDED 2026-11-27 (owner, the #1838 review):** 6. the setup-abort teardown (§6, #1839) is built into the slices,
> not as a separate fix before them. Its design is owed before the §10 slice.
>
> The text below is the question as it was asked.

1. **Rule (d) for the orchestrator builders.** **(a) Strict rule (d), recommended:** builders take explicit
   keyword arguments. The call sites cost about 130 lines in total, about 55 more than (d′), and the function ends near
   895 lines. (b) Rule (d′) (§4): bundles whole,
   with an AST-enforced `READS`.
2. **Bundle shape.** **(a) Staged frozen bundles, each unpacked into the original names (§3), recommended.**
   (b) One mutable `SimRun` filled phase by phase, which is `SimTail`'s shape.
3. **How the two new large functions are paid for.** **(a) Strict, recommended (D-S5):** split `build_aut` (514) into
   three or four sub-builders and `wire_aut_late` (346) into three, each 200 lines or fewer. R3-N measured the
   longest top-level statements: an `if` of 100 lines in P1 and one of 150 lines in P2b. P2b cannot be cut into two
   pieces of 200 or fewer, and the nested defs have no late-bound free names. The sub-builders land
   in the same PR as their parent, so there are no extra PRs.
   - The cost is call-site and unpack lines inside the parent builders, roughly 90 to 120 more lines (R3-N). None of them is
     in `start_simulation_mode`.
   - What it buys: no `accepted_new_debt` record (a self-approved exception class), and rule T never follows the
     new code.

   (b) Accept two `accepted_new_debt` records (owner-approved, `split_from` `start_simulation_mode`) and sub-split
   later, when a fix touches them. Both functions are within the 1,000-line gate. (v2 recommended (b) on a claim
   that (a) doubles the PR count. That claim was wrong, and it is withdrawn.)
4. **Re-scope the last slice** into `build_orchestrator` (P2a, 94) and `wire_aut_late` (P2b, 346), in source order.
   **Recommended: yes.** The roadmap and release_1_3_5 text change in the PR that lands this note.
5. **Order and D7.** **Recommended:**
   - **Order:** keep the roadmap order for §10 and §9, with their riders: #1262/#1451, and the §9 ordering arm.
     The three #863 fixes land before the builder moves (§6).
   - **Step 1 under D7:** `SimRun` (step 1) is a verbatim move, so under D7 it merges after any 1.3.5 behaviour fix
     that touches `orchestrator.py`. It is built and reviewed now, then rebased. The unpack keeps that rebase
     cheap. Accept that rather than an exception to D7.

## 8. Setup-abort teardown (#1839; owner decision 6), the design pass owed before the §10 slice

Measured on origin/main at `6d7ab71b`, and line numbers are at that commit. This is v4, converged after three delta rounds. It folds the round-1 review
(executor E8, architecture A8, wire W8) and delta rounds 1 and 2 (D1-*, D2-*). §8.7 lists what each finding
changed.

### 8.1 The window and what leaks

**The window opens at `capture_start_provenance` (line 1134), not at P0** (E8-DNB2, A8-DNB1, W8-S2). That call
registers the run in `serving_provenance._ACTIVE`, and so does every later raise up to the main `try`. A
registration that stays held stamps a later sim on another thread `concurrent_sims`, which is silent-wrong
provenance. Today only the two refusal paths release it by hand (`_build_run_llms`'s `except` and
`_await_llm_ready_or_refuse`), and the report build releases it on the normal path. The window closes at
`setup_abort.handoff()`, the line before `end_run(_tail)` (line 2797).

| Resource | Started | Phase | Normal-path release | Abort step |
|---|---|---|---|---|
| serving registration | `capture_start_provenance` (1134) | P0- | `save_run_report` | `release_start_provenance` |
| adopted agent's tool lease | `_adopt_persistent_agent` (1147) | P0 | `release_run_resources` | `restore_adopted_lease` (AUT stopped only) |
| sim logging + its JSONL file | `_open_sim_workspace` (1214) | P0 | `release_run_resources` (last) | `stop_sim_logging` |
| sandbox | `_setup_sim_sandbox` (1219) | P0 | `release_run_resources` | `cleanup_sandbox` |
| throwaway AUT instance (hub session, concept extractor) | `create_full_agent` (1400) | P1 | the AUT loop's own session end (`integration/session_end.py`), once the AUT thread runs (D1-E2) | `shut_down_aut_instance`, abort-only, always after `JOIN_AUT_THREAD` (D2-E1); never for an adopted agent |
| AUT `MaximAgent`'s `plan-logger` and `plan-dashboard` threads | `_aut_maxim_agent` (always a fresh agent, line 1304) | P1 | **none today**: no stop API (#1263, E8-DNB1) | `stop_plan_threads`, on both paths from PR A |
| AUT `LLMWorker` (`Lane-large-dispatch`, `WorkerPool-GC`) | constructed at 1676, started at 1682 | P1 | `_wait_for_run` | `stop_llm_worker` |
| narrator `MaximAgent`'s plan threads | `MaximAgent(...)` (1737) | P2a | **none today** (#1263) | `stop_plan_threads`, on both paths from PR A |
| narrator `LLMWorker` | constructed at 1810, started at 1816 | P2a | `_wait_for_run` | `stop_llm_worker` |
| DefaultNetwork's pain-bus subscriber (adopted agent) | `build_default_network` (1842) | P2b | `release_run_resources` | `unsubscribe_dn_pain_bridge` (AUT stopped only) |
| narrator instance's session | `create_full_agent` (1867) | P2b | `_wait_for_run` | `shut_down_orch_instance` |
| imagination session | `ImaginationTrigger(...)` (1953) | P2b | `release_run_resources` | `end_imagination_session` (AUT stopped only) |
| AUT thread | `aut_thread.start()` (2301) | P3 | `_wait_for_run` (5 s, or 300 s adopted) | `join_aut_thread` |
| stdin reader | `stdin_thread.start()` (2650) | P6 | `_wait_for_run` (`stop_reader`, first; #1541) | `join_stdin_reader` |
| DM thread | `_dm_thread.start()` (2655) | P6 (built in P4) | `_wait_for_run` (5 s) | `join_dm_thread` |
| stall thread | `stall_thread.start()` (2686) | P7 head | none: daemon, ends on `stop_event` | the stop stage only |
| bridge spinner thread | `bridge._spinner.start(...)` (2694) | P7 head | the main `try`'s `finally` | `stop_spinner`, abort-only (W8-N9, E8-S7) |
| process-wide LLM cancellation | `request_shutdown()` in the stop stage | — | `run_roundup`'s `reset_shutdown()`, but only with a router and under the cost ceiling (D1-W2: a defect, fixed in PR A) | `reset_llm_cancellation`, abort-only (as built: a `TEARDOWN_STEPS` step, §8.8) |

**The plan threads leak on the normal path too** (issue #1263, open). Two are built per run: `PlanLogger` and
`PlanDashboard`, both created in `MaximAgent.__init__` (`agents/maxim_agent.py`). Each runs a thread with no stop
API. That shares #1839's root cause, so under "filing is not fixing" it is fixed here, in PR A (§8.4). Both classes
get a `stop()` that:
- unsubscribes its bus handlers first (D1-A3; D1-W4 would leave them, but the bus outlives the agent for any caller
  that shares it), then puts a sentinel on the queue and joins the thread. The queued `history.md` and
  `ACTIVE_PLAN.md` writes flush instead of dropping, and no event can land behind the sentinel (D2-W3);
- is idempotent.

Only the two sim sites call it (the AUT agent and the narrator). The `MaximAgent`s built by `cli.py` and `api.py` are
untouched. (As built, PR A's review widened this to every per-run `MaximAgent`; §8.8.)

**Out of scope, named on purpose.** The normal path never undoes these either, so they are process state, not run
resources (E8-N9):
- `_arm_sandboxed_aut_subprocess_tools` (the `MAXIM_ALLOW_BASH` setdefault);
- `register_agent_nickname`;
- the `HippocampusTracer`/`NacTracer` attaching to an adopted agent's stores under `--debug`;
- the exp44 `install_capture`.

### 8.2 The shape: a shared step table, abort-only steps, and a decorator-owned ledger

```python
# sim_teardown.py
TEARDOWN_STEPS = (          # walked by end_run AND the abort, in today's end_run order (D1-E1, D1-A1, D1-W1)
    JOIN_STDIN_READER, JOIN_AUT_THREAD, JOIN_DM_THREAD, STOP_LLM_WORKER, SHUT_DOWN_ORCH_INSTANCE,
    STOP_PLAN_THREADS,      # new in PR A (#1263)
    RESTORE_ADOPTED_LEASE, UNSUBSCRIBE_DN_PAIN_BRIDGE, CLEANUP_SANDBOX, END_IMAGINATION_SESSION, STOP_SIM_LOGGING,
)
ABORT_ONLY_STEPS = (        # (step, runs after, normal-path counterpart); end_run never walks them (D2-A-N1: order as data)
    (STOP_SPINNER, None, "the main try's finally"),                               # first
    (SHUT_DOWN_AUT_INSTANCE, SHUT_DOWN_ORCH_INSTANCE, "the AUT loop's session end"),
    (RELEASE_START_PROVENANCE, STOP_SIM_LOGGING,
     "save_run_report -> run_provenance -> serving_provenance (_release_sim)"),   # D2-A-N2
    (RESET_LLM_CANCELLATION, RELEASE_START_PROVENANCE, "run_roundup"),            # last (as built: in TEARDOWN_STEPS, §8.8)
)
ABORT_ORDER = merge(TEARDOWN_STEPS, ABORT_ONLY_STEPS)  # built once; the drift test asserts it

@setup_abort_guarded                       # sim_abort.py; functools.wraps keeps the signature (W8-N6)
def start_simulation_mode(goal, ...):
    setup_abort = current_setup_abort()    # P0-, on the line after _carried_settings(locals())
    start_provenance = capture_start_provenance(...)
    setup_abort.arm(RELEASE_START_PROVENANCE, start_provenance)
    ...
    aut_llm_worker = LLMWorker(...)
    setup_abort.arm(STOP_LLM_WORKER, aut_llm_worker)        # after construction, BEFORE start() (E8-S4)
    aut_llm_worker.start()
    ...
    setup_abort.handoff()
    report, report_dir, duration, finish_reason = end_run(_tail)
```

- **Two tables, because the two paths do not release the same things in one order.**
  - `TEARDOWN_STEPS` is exactly what `_wait_for_run` and `release_run_resources` run today, in today's order. Both
    become walks over it, so `save_run_report` and `run_roundup` keep their places after it:
    - `_wait_for_run` walks `JOIN_STDIN_READER` through `STOP_PLAN_THREADS`, its last step and bounded like the
      others;
    - `release_run_resources` walks the rest.

    On the stopped path `STOP_PLAN_THREADS` can run while the AUT is still live. That is safe: the step drains its
    queue and unsubscribes first, and nothing reads a run's plan threads afterwards, because
    `_aut_maxim_agent` builds a fresh agent per run (D2-E3).
  - The four abort-only steps have a normal-path counterpart that is not a release step:
    - the provenance token is consumed by `run_provenance` inside the report stamp, and releasing it first would
      stamp every normal report `concurrent_sims`;
    - the cancellation reset is part of `run_roundup`;
    - the spinner is stopped by the `try`'s `finally`;
    - the AUT instance's session is ended by its own loop.

    The abort walks `ABORT_ORDER`, built from both tables.
  - `arm()` only fills a slot. A step may hold several resources (two `LLMWorker`s, two plan-thread pairs), released
    in the order they were armed, which keeps `aut_llm_worker` before `orch_llm_worker`.
  - Two text pins hold: `JOIN_STDIN_READER` comes first (`test_stdin_reader_stops_1541`), and
    `quiet_console_handlers` stays in `_signal_shutdown`'s own body (`test_logging_helpers`).
- **`SHUT_DOWN_AUT_INSTANCE` always runs on abort, after `JOIN_AUT_THREAD`, and never for an adopted agent** (D2-E1,
  replacing v3's "only if the AUT thread never started"). That gate leaked in two cases: the throwaway instance opens
  its own session at construction (`agent_factory.py::_adopt_bio_stack`), and `_aut_worker` can die before
  `run_agentic_loop` takes the session over, or the loop exits at once on the already-set `stop_event`.
  - It runs `shutdown(consolidation="lightweight", deadline=bound, loop_wait=<bound, or a zero Deadline>)`.
  - `_end_or_hand_over` covers every case:
    - the instance still holds the session: it ends it;
    - a loop took the session over: the after-steps are handed to that loop's end, and the zero `loop_wait` means
      nothing waits (this removes the 60 s cap D1-E2 raised);
    - the loop has already ended: it runs the after-steps itself.
- **The stop stage** runs before any step and never waits:
  - it calls `signal_run_stop`, factored out of `_signal_shutdown` and called by it: `request_shutdown()`,
    `stop_event.set()`, `bridge.finish()`, `orchestrator_source.finish()`;
  - it arms once `stop_event`, `bridge` and `orchestrator_source` exist (line 1210);
  - before then, only the steps run.
- **It is stop-aware** (A8-S2, W8-S3, E8-S5). The ledger reads `current_stop()` once. If a stop is pending, every
  wait gets `bound = stop.deadline.share(_SIM_TAIL_SHARE)`, as `_end_stopped_run` passes it: the joins,
  `STOP_LLM_WORKER` (its `WorkerPool.stop` joins for up to about 6 s), `STOP_PLAN_THREADS` (its drain-join has a
  timeout; D2-E2), and both instance shutdowns
  (`deadline=bound, loop_wait=bound`). `RESET_LLM_CANCELLATION` goes through `reset_unless_stopped`, so a pending
  process stop keeps its cancellation set.
- **The AUT-live skip.** `RESTORE_ADOPTED_LEASE`, `UNSUBSCRIBE_DN_PAIN_BRIDGE` and `END_IMAGINATION_SESSION` are
  skipped, and logged by name, when the AUT may still be running. That covers two cases:
  - `JOIN_AUT_THREAD`'s bounded join expired (the `release_run_resources(aut_running=True)` rule);
  - the join was cut short by an interrupt (D1-E3).

  §8.6 Q4 says who restores the lease afterwards.
- **Faults and interrupts** (E8-S6, W8-S3, D1-E3, D1-E6):
  - A step that raises `Exception` is logged at WARNING through `log_swallowed_exception(site=...)`, and the rest
    still run.
  - A `KeyboardInterrupt`, inside a step or between steps in the ledger's own loop, cancels the remaining waits
    only. The waits are the joins, `STOP_LLM_WORKER`, `STOP_PLAN_THREADS` and the instance shutdowns. The non-waiting steps still run:
    sandbox, logging off, provenance release and cancellation reset. The AUT-live steps are skipped.
  - The original exception is then re-raised with a **bare `raise`** in the decorator's `except BaseException:`,
    so its `__cause__` and `__context__` survive (D1-A2). The steps' own faults are caught inside, so they cannot
    chain onto it. The second interrupt is logged.
- **One summary line** is emitted just before `STOP_SIM_LOGGING`, so it lands in the run's JSONL (D3-A-N2). It names
  the original exception and every step that ran, was skipped or was cut short; the two steps after it log to the
  process log only. It is at
  ERROR for a fault, and at WARNING for a typed refusal (`RUN_REFUSALS`, `StopStillPending`) now that the two
  ad-hoc refusal releases go through the ledger (D1-A-N3). The build checks the tests that assert no ERROR on a
  refusal.
- **`BaseException` counts.** A Ctrl+C or a `SystemExit` during setup tears down (E8-N11, with its own test).
- **Guards against misuse:**
  - `current_setup_abort()` raises when no ledger is bound. It never returns a no-op ledger, so a registration
    made off-thread or from an undecorated stand-in fails loudly.
  - `arm()` after `handoff()` raises.
  - `handoff()` twice raises.
- **Forgetting `handoff()` is caught statically first** (A8-S3). `test_handoff_precedes_every_return` walks
  `start_simulation_mode`'s AST and checks two things: `setup_abort.handoff()` occurs exactly once, and no
  top-level `Return` precedes it. Today the only returns are at lines 2804 and 2811, both after `end_run`.
- **The runtime backstop.** A normal return with the ledger still armed runs the steps first, then raises
  `SetupAbortNotHandedOff(RuntimeError)`. That class is never in `RUN_REFUSALS`, and `cli.py`'s campaign branch
  would print it as "Failed to load campaign" (W8-N8).
- **Forgetting a registration is caught by a census** (A8-S4, D1-A-N2, D1-W7).
  - `test_every_start_is_armed` matches `<name>.start()` by receiver name in `start_simulation_mode` and every
    builder. It checks that each one is armed under that name in the same block: a worker before its `start()`, a
    `Thread` after it, since `join` on an unstarted thread raises.
  - It allowlists `stall_thread` (stop stage only) and `bridge._spinner` (armed by name).
  - It cannot check types, and its "no armed name is re-bound later" check is per function. A caller's later unpack
    under the same name is not flagged, which the bundles' unpack rule (§3) keeps harmless.
  - Threads started inside `create_full_agent` (the concept extractor) and `MaximAgent` (the plan threads) are out
    of its reach. They are covered by the instance and plan-thread steps.
  - Arming a worker before `start()` is safe: `LLMWorker.stop` works on an unstarted worker. The E8-S4 test pins
    it (D1-W6).
- **The lease is armed on the line after `_adopt_persistent_agent` returns** (D2-A-S1). A raise inside adoption, before
  the arm, is covered by the handle's safety net, which §8.6 Q4 leaves unchanged.
- **`arm()` binds its arguments when it is called** (A8-N4). A resource is armed after its final binding: for
  example `aut_router` after `_warm_aut_router`, and never an `aut_executor` that P2b re-binds.
- **The ledger uses no `ExitStack`.** The two tables replace it, and the plain ledger in `sim_abort.py` is about 60
  lines. It is its own module: `sim_teardown.py` is 810 lines, and the decorator and ContextVar are a separate
  concern (A8-N2).
- **Why a ContextVar and not a parameter** (A8-N3):
  - A parameter would appear in `_carried_settings(locals())`, and would break `inspect.signature` parity with
    `NEW_RUN_CARRIES` (`test_new_slice_1453_1454_1457`).
  - The ContextVar is read once, on the line after `_carried_settings`, and is a plain local from there on.
  - Builders take it under strict rule (d) as an explicit `setup_abort=setup_abort` keyword. Their call sites show
    the dependency, which is rule (d)'s intent.
- **The new-goal recursion** (line 2804) re-enters through the module global, which is the decorated function, so
  it opens its own ledger. The outer one has already handed off. Threads do not inherit the ContextVar.

**Alternatives rejected:**
- a `try` around setup re-indents about 1,660 lines (1134–2797), the text the slices move verbatim, and it ends
  their swallow and move credit;
- renaming the body behind a thin wrapper renames the function that `release_gates.json`'s immutable `site` keys,
  the function-length pin, `_orchestrator_source.py` and the tests' patches all name;
- `atexit` or finalizers never fire in a long-lived process, which is the case #1839 is about;
- a typed handle returned only by registering would also catch a forgotten registration, but it rewrites each start
  line, so it is not verbatim move text. The census catches the same mistake.

### 8.3 Shared per-resource callables

`sim_teardown.py` gains one function per step in both tables, and both paths call them. In `release_run_resources`
and `_wait_for_run`, the inline blocks become walks over `TEARDOWN_STEPS`. Order, logging and messages stay the
same, and each `except` whose key changes takes a `swallow_moves.json` record. Each new function is 200 lines or
fewer. The existing callers keep their signatures, so `test_bounded_stop_sim_1438` and
`test_stdin_reader_stops_1541` keep passing unchanged.

`test_sim_abort.py::test_teardown_steps_cannot_drift` asserts three things:
- `_wait_for_run` followed by `release_run_resources` performs exactly the `TEARDOWN_STEPS` releases, in that
  order;
- each abort-only step's named counterpart still exists and still does that release: the token pop, followed
  across modules along `save_run_report` → `report.py::run_provenance` → `serving_provenance.py::serving_provenance`
  → `_release_sim`; `reset_shutdown` in `run_roundup`; `_spinner.stop` in the main `try`'s `finally`. It also
  asserts `ABORT_ORDER`;
- every step is armed at least once in `start_simulation_mode` and the builders, each resource under its own key
  (W8-N7: `STOP_LLM_WORKER` is armed twice).

### 8.4 Where it lands, and its cost

**Two PRs** (A8-N1):
1. **PR A, a behaviour PR before §10** (D1-E4, D1-A3, D1-W4). It contains:
   - the `TEARDOWN_STEPS` table and the shared callables (behaviour-neutral on their own: the same releases in the
     same order);
   - **two behaviour changes, each with its own test and fragment:**
     - `PlanLogger.stop()` and `PlanDashboard.stop()` (`planning/`, a second subsystem in the review), with
       `STOP_PLAN_THREADS` on the normal path, `Refs #1263`. The `memctx_*` pool part of #1263 stayed open (fixed since by its own PR: the pool is call-scoped).
     - `run_roundup` resets the LLM cancellation on every path through `reset_unless_stopped`, including the
       no-router and cost-ceiling branches. Today those leave the flag set, and the console's talk loop then raises
       `BackendDown` (D1-W2: same pattern, so it is fixed here).

   The golden changes in `threads_left_alive` for all 8 arms. The direct assertion `"plan-logger" in
   t["threads_left_alive"]["added"]` in `test_orchestrator_characterization_golden.py` is inverted, and its #1263
   paragraph rewritten. The fixture is regenerated in its own commit, naming `threads_left_alive` as the only key
   that changed. Rule T does not apply: none of these functions is pinned. (Wrong: it does; §8.8.)
2. **PR B, the §10 slice.** Its commits:
   1. characterization;
   2. the verbatim P6 move;
   3. `sim_abort.py` (its own coverage floor; a `_FENCED` entry, because it reads `Deadline`; entries in
      `EXTRACTION_MODULES` and the §5 import-closure test);
   4. the arm lines, in the moved stdin code and in the still-inline code.

   The ledger is behaviour, merged in the same PR as a verbatim move. D7 still holds per commit: no arm line is in a
   move commit. Whether owner decision 6 covers that is asked in §8.6 Q5 (D1-A-N4).

**Rule T, measured over the PR against its merge-base, as net shrink** (A8-S5, D1-A-N1). Lines added at the call
site count both as touched and as span, so the condition is `207 − added ≥ touched`.
- **Touched:**
  - the P6 call site and its unpack lines under strict rule (d);
  - the decorator, the ContextVar read and `handoff()`: 3 lines;
  - about 18 arm lines, including those that ruff wraps or that sit under `if _adopted is not None:`.
- With `added ≈ touched`, the bound is about 104 touched lines, which leaves the call site about 78 lines or fewer.
  It is measured when the move is built. If it is larger, the PR is re-planned before it opens, not given an
  exemption.

**The residual leak, accepted** (D3-E-N1). Two cases can let the throwaway hub's concept extractor outlive an
abort:
- a second Ctrl+C cuts the instance shutdowns, which are waits;
- a stop bound expires while the after-steps are deferred to the AUT loop, and `SessionOwnership.abandon` drops them.

This is the interrupt policy's intent, and the same as the normal stopped path. The Q4 note's abandon work covers
the second case.

**A second residual, accepted in PR B's review (#1885, 2026-12-06): a second Ctrl+C during an abort leaves threads
alive.**
- After the second interrupt, PR B's ledger cuts every remaining wait step (`sim_abort._WAIT_STEPS`, which lands with
  #1885):
  - `STOP_LLM_WORKER`;
  - `STOP_PLAN_THREADS`;
  - the instance shutdowns;
  - `TEAR_DOWN_SUB_SIMULATION`;
  - the remaining joins.
- So the LLM-worker threads and the plan-writer threads (`PlanLogger`, `PlanDashboard`) can outlive the abort.
- **This is by the interrupt policy (§8.2).** A second Ctrl+C means "stop waiting", so the waits are cut. The
  releases that do not wait still run, and the ledger's summary names each cut step.
- **The cost is bounded by the process.** Those threads live until the process ends, unless something else stops
  them. A CLI run's process ends. A library or console caller whose process lives on keeps them.

**No re-indent.** The later slices move arm lines as move text, unchanged, together with the resource they arm.

### 8.5 Tests

**PR A:**
- the drift test's order and counterpart assertions;
- the plan threads' `stop()`: the queue drains, the handlers are unsubscribed, and a second call is harmless;
- the cancellation reset on the no-router and cost-ceiling paths, and its refusal under a pending stop;
- the inverted golden assertion.

**PR B (commit 4):**
- **A raise at each boundary**: before P0 (in `_build_run_llms`), P0, P1, P2a, P2b, P3, P4, P6 and the P7 head.
  - Each runs through `_orch_harness.py`, on both a throwaway AUT and an adopted agent.
  - Each asserts that the original exception propagates **with its `__cause__`**, and that the serving
    registration is released.
  - Each asserts that no thread the run started is alive after a bounded wait. With PR A in, a normal run leaves
    none of its own threads.
  - Each asserts that sim logging is off and that the LLM cancellation is reset.
  - On the adopted agent, each also asserts that the persistent pain bus's subscriber count is back to its
    baseline and that the lease is restored.
  - **These assertions run inside the arm, before `_GlobalState.restore()`** (W8-S5). Otherwise its sim-logging
    restore (added by #1838 for this case) hides a missing step. `restore` then fails if a run left sim logging on,
    and its #1839 comment is rewritten.
- **A stop during setup**: a raise under `request_stop(deadline)`. Every wait is bounded, and the abort finishes
  within the tail's share.
- **A second Ctrl+C**, both inside the AUT join and between two steps: the remaining waits are cut, the AUT-live
  steps are skipped, and the non-waiting steps and the original exception survive.
- **A builder raising partway**: the moved stdin code raises after `stdin_thread.start()`, and the reader is still
  joined. Likewise a worker whose `start()` raises halfway.
- **The AUT dying before its loop takes the session**: a raise in `_aut_worker` before `run_agentic_loop` leaves no
  `concept-extractor-worker` thread (D2-E1).
- **A refusal through the ledger** logs WARNING, not ERROR.
- **The two static tests** (`test_handoff_precedes_every_return`, `test_every_start_is_armed`), the runtime
  backstop, and the arms half of the drift test.
- **Deletion probes**: delete each arm line, and confirm that its boundary test or the census fails.

### 8.6 Open questions

> **DECIDED 2026-11-29 (owner), every recommendation taken:**
> 1. yes, the narrator instance's shutdown runs on abort;
> 2. yes, `request_shutdown()` is in the abort's `stop` stage;
> 3. #1262 lands as its own behaviour PR before the §10 verbatim move.
>
> v2 adds `RESET_LLM_CANCELLATION` to decision 2. Without it, the abort, which has no roundup, would leave the
> process-wide cancellation set, and every later LLM call in a long-lived process would raise `BackendDown`. The
> normal path's `run_roundup` resets it (and, after PR A, on every branch).

> **DECIDED 2026-11-29 (owner), both recommendations taken:** Q4, the ledger matches the normal path, and the race
> gets its own approach note, filed `silent-wrong`; Q5 (b), the ledger rides in PR B.

4. **Who restores an adopted agent's lease when the AUT may still be running.** v4 takes it **out of PR B** (D2-W1,
   D2-W2; the divergence rule).
   - Two attempts have each failed review in a new way:
     - v2's `aut_still_running` attribute would strip the registry for good if both sides skipped;
     - v3's `run_after_session_end` deferral is dropped by `SessionOwnership.abandon` exactly when the stop bound
       expires. Its ungated handle probe reads the persistent agent's own open talk session as a live loop, and
       so disables the handle's safety net for a raise in P0–P2.
   - Each fix moves further into `integration/` (session ownership, a new after-step kind that survives abandon),
     which is the bio-memory brief's area and needs its own lens.
   - The race is not the ledger's. It is the normal path's since the 300 s join (`release_run_resources(aut_running=True)`,
     then `console/handle.py::_restore_campaign_lease`), and the ledger only inherits it.
   - **Recommended:**
     - the ledger does exactly what the normal path does: it skips under a live AUT, logged by name, and leaves the
       handle's safety net unchanged;
     - the race gets its own approach note, with the wire lens's design as its starting point: an abandon-surviving
       after-step kind for in-memory steps, and the handle deferring its own restore through
       `run_after_session_end`;
     - it is filed `silent-wrong`, with `Deferred because: design-pass:<that note>`, and the note is written next
       in this line, before PR B opens. A `silent-wrong` issue past 7 days needs a committed owner exception, so the
       clock starts at filing (D3-W-N1).
     - The note's scope also covers `AgentInstance.shutdown`'s own hand-over to a live loop, which the same
       `SessionOwnership.abandon` drop affects (D3-A-N1).
   - **Alternative:** build that design into PR B, which widens it into `integration/`.
5. **D7 and PR B** (D1-A-N4, D2-A-N4). PR B merges the ledger, a behaviour change, in the same PR as the P6 verbatim
   move. The two options trade one rule against another:
   - **(a) Strict under D7: the ledger lands as its own PR after PR B.** Its arm lines in still-inline code then
     touch `start_simulation_mode` with no move to pay for them, so they need a self-approved `touch_exemptions`
     record or a further extraction.
   - **(b) Strict under rule T: the ledger rides in PR B. Recommended.** The P6 move's shrink pays for the arm lines,
     so no exemption is needed, and owner decision 6 says the teardown is built "into the slices". D7 still holds per
     commit: no arm line is in a move commit.

   Confirm (b), or choose (a).

### 8.7 Folds

**Round 1 (v1 → v2):**

| Finding | Change |
|---|---|
| E8-DNB2, A8-DNB1, W8-S2 | the window opens at 1134; `RELEASE_START_PROVENANCE`; the two ad-hoc releases folded in |
| E8-DNB3, A8-S1, W8-S1 | one ordered step table replaces the two-ExitStack LIFO (corrected in v3) |
| E8-DNB1 | AUT instance row; plan threads get `stop()`; the thread test diffs against the normal path |
| A8-S2, W8-S3, E8-S5 | a stop-aware bound on every wait |
| E8-S6, W8-S3 | a second-interrupt policy |
| E8-S4 | workers armed before `start()`, threads after |
| E8-S7, W8-N9 | spinner step |
| A8-S3, E8-N10, W8-N8 | static `handoff` test first; the backstop runs the steps, then raises; unbound or late use raises |
| A8-S4, A8-N4 | start/arm census; arm after the final binding |
| A8-S5 | rule-T inequality |
| A8-N1 | PR A / PR B split |
| A8-N2, A8-N3, W8-N6 | module placement, `_FENCED`, closure test, `functools.wraps`, the ContextVar's justification |
| W8-S5 | assert inside the arm, before `_GlobalState.restore` |
| W8-N7 | each step armed, each resource key distinct |
| E8 Q2 | `RESET_LLM_CANCELLATION` |
| E8-N9 | out-of-scope process state named |

**Delta round 1 (v2 → v3):**

| Finding | Change |
|---|---|
| D1-E1 (DNB), D1-A1, D1-W1 | `TEARDOWN_STEPS` becomes the shared slice in today's order; four `ABORT_ONLY_STEPS` with named counterparts; the drift test checks the counterparts |
| D1-E2, D1-W3 | `SHUT_DOWN_AUT_INSTANCE` is abort-only, runs only if the AUT thread never started, and runs lightweight and bounded |
| D1-E3, D1-E6 | a cut join counts as AUT-live; `STOP_LLM_WORKER` counts as a wait; an interrupt between steps is treated the same |
| D1-A2 | a bare `raise` keeps `__cause__` |
| D1-E4, D1-A3, D1-W4 | PR A is a behaviour PR: plan-thread `stop()` (drains, unsubscribes, idempotent), `Refs #1263`, the inverted golden assertion |
| D1-W2 | the normal path's missing cancellation reset is fixed in PR A |
| D1-W5, D1-E5 | Q4 changes to the hub's `run_after_session_end` deferral, plus the handle's ungated session probe |
| D1-A-N1 | rule T stated as net shrink: call site about 78 lines or fewer |
| D1-A-N2, D1-W6, D1-W7 | the census's real scope and allowlist |
| D1-A-N3 | refusals log WARNING |
| D1-A-N4 | Q5 asks the D7 reading |

**Delta round 2 (v3 → v4):**

| Finding | Change |
|---|---|
| D2-E1 | `SHUT_DOWN_AUT_INSTANCE` always runs on abort (lightweight, zero `loop_wait`), routed by `_end_or_hand_over`; plus a test for an AUT worker that dies early |
| D2-E2, D2-E3 | `STOP_PLAN_THREADS` is a bounded wait at the end of `_wait_for_run`, and is safe on the stopped path |
| D2-W1, D2-W2 | Q4 leaves PR B: the ledger matches the normal path, and the pre-existing race gets its own design note (divergence rule) |
| D2-W3 | plan-thread `stop()`: unsubscribe, then the sentinel, then the join |
| D2-A-S1 | covered by Q4 leaving PR B (the handle is unchanged); the lease is armed right after adoption |
| D2-A-N1, D2-A-N2 | `ABORT_ORDER` as data, asserted; the provenance counterpart's call chain named |
| D2-A-N3 | `STOP_PLAN_THREADS` is the last step of `_wait_for_run`, under the stop bound (with D2-E3) |
| D2-A-N4 | Q5 shows both options, the strict-under-D7 one first |

**Delta round 3: converged on all three lenses.** Its NITs are folded: the summary line goes out before logging stops
(D3-A-N2), the Q4 note's scope and its 7-day clock (D3-A-N1, D3-W-N1), and the residual leak is stated (D3-E-N1).

### 8.8 As built in PR A (2026-11-29), and what changes for PR B

PR A's three-lens review (round 1 plus two delta rounds, converged) changed five things this design states. Each
earlier passage carries a one-line pointer here; PR B builds on this section where the two differ.

1. **One step shape, one walker.** Every step is `fn(*resource, bound=, aut_running=)`, listed in
   `sim_teardown.STEP_FUNCTIONS`, and `walk_steps(steps, resources, *, bound, aut_running)` is the only dispatcher:
   the tail feeds it each step's resource tuples from the `SimTail` (`_TAIL_RESOURCES`), and PR B's ledger feeds it
   the tuples it armed. A step's status line (`_STEP_STATUS`) is printed by the walker. **`walk_steps` already
   isolates faults per step** (`log_swallowed_exception(site=...)`), on the normal path too, so §8.2's "a step that
   raises is logged, and the rest still run" is PR A's, not the ledger's; PR B adds only the interrupt policy.
2. **`RESET_LLM_CANCELLATION` is a `TEARDOWN_STEPS` step, not abort-only.** It is the release walk's second-to-last
   step, before `STOP_SIM_LOGGING` (still last), so it runs before the report save on the normal path, and a save that
   raises out of `end_run` no longer leaves the flag set. `run_roundup` no longer resets. `ABORT_ONLY_STEPS` is now
   three entries (`STOP_SPINNER`, `SHUT_DOWN_AUT_INSTANCE`, `RELEASE_START_PROVENANCE`), and the drift test's
   counterpart for the reset is gone. `ABORT_ONLY_STEPS` and the counterpart half of the drift test land in PR B with
   the ledger that reads them; PR A adds no table without a consumer.
3. **A new step, `TEAR_DOWN_SUB_SIMULATION`**, after `JOIN_DM_THREAD`: `SpawnSubSimulationTool.tear_down_sub(bound=)`
   ends the narrator's last sub-run (its bridge, worker, thread and agent's plan writers). Before, only the next spawn
   or `finish_simulation` did, so a stopped or capped run left it alive; §8.1's table had no row for it. Its resources
   are started at run time, not setup, so PR B's census does not see them; the step covers them on both paths. The
   tool holds each sub-run resource from the moment it exists, so a sub-run that raises is still torn down.
4. **#1263's plan writers are stopped at every per-run `MaximAgent`**, not only the sim's two (same root cause, so
   folded under "filing is not fixing"): the sub-simulation's agent, the console talk loop (its worker's `finally`),
   `maxim.run()` (`_tear_down_run(agent=)`) and the Minecraft harness. `cli.py` stays out: one agent per process.
   `MaximAgent.stop_plan_threads(*, deadline=)` caps each join when it starts.
5. **Rule T applies to PR A.** `start_simulation_mode` builds the `SimTail`, so its three new keywords (`aut_agent`,
   `orch_agent`, `spawn_tool`) touch it; the `/help` text moved out to `_emit_help` pays for them (1786 → 1757).

**§8.1's out-of-scope list gains one entry:** `call_accounting.reserve_agent_id` (#1227), which `_stamp_aut_agent_id`
calls at P0-. Its set is process-wide, never released and exempt from the identity cap, one id per adopted agent: a
bounded cost, and process state like `register_agent_nickname`, so the ledger does not undo it.

**Owed to PR B from PR A's review:** split the combined AUT-live skip warning (lease restore plus DN unsubscribe) into
one line per step, since the ledger can arm the lease without the DN bridge (architecture NIT 3).

## 9. As built: the `build_aut` slice (re-cut 2026-12-21 on main `5565b71e2`, caught up to `a951f6d5c`)

The first cut (#1990, 2026-12-16 on `dbbb75fd`) was closed unmerged: #1944 PR B3 then landed inside P1 (the prompt
handler choice became `_aut_prompting`, which also returns the operator counter), so the slice was re-cut from main
(owner decision 2026-12-20) to stay a verbatim move. P1 measured 432 lines (1789–2220 on `a951f6d5c`) on main, not
§1's 514. `start_simulation_mode` falls from 1,304 to 924 lines (#1265's #1996 moved the session start out first,
outside P1); the call site passes 19 keywords and unpacks 25 `SimAut` fields, one line each. At 924 every gated
function, its `split_from` closure and every def in the three gated files is under 1,000 lines, so this slice
satisfies the 1.4.0 gate item `1323.functions-1000`: its strict red gate (6043c62b2) is lifted and the item records
its evidence.

1. **Four pieces, each 200 lines or fewer (owner decision 3).** `build_aut` (166) keeps P1's core text inline
   (environment, state, memory, registry, decision engine, agent, autonomy, energy) and calls, in source order,
   `_build_aut_agent` (110: the AgentFactory instance, its bio-system handles, the session restore),
   `_wire_aut_tools` (156: the tracers, the introspection and narrative tools, the sim-irrelevant tool drop; it
   returns nothing) and `_build_aut_llm` (168: SEM discovery, the router's warmup, the worker). The two that return
   locals return private frozen bundles (`_AutAgentParts`, `_AutLlmParts`) that `build_aut` unpacks into the
   original names. No `accepted_new_debt` and no `split_from` record: nothing is over 200.
2. **The interim unwrapped-executor unpack.** §3 assumes `wire_aut_late` exists, so the unwrapped executor is never
   unpacked. Until that slice lands, the run does unpack it, once: `aut_executor = aut.aut_executor_unwrapped`, which
   is exactly what P1 bound before, and P2b still wraps it (pain interceptor, anticipatory pain, then the fear gate).
   `tests/unit/test_sim_aut_build.py::test_the_unwrapped_executor_reaches_only_the_pain_and_fear_wraps` holds the
   interim invariant: one read of the field, one unpack, no earlier binding, and every read of `aut_executor` up to
   the fear gate's re-bind is a wrap's first argument. Inside `sim_aut_build` the executor is only repacked
   (`test_the_unwrapped_executor_only_passes_through_sim_aut_build`: one load in `_build_aut_agent`'s parts bundle,
   one in `build_aut`'s `SimAut`). The `wire_aut_late` slice replaces both tests with §3's.
3. **Helpers (rule (a)).** Twelve move with P1: the first cut's eleven and #1944 PR B3's `_aut_prompting`, which only
   P1 calls. Two have callers that stay in `orchestrator.py` (`_warm_aut_router`
   from `_build_aut_router`, `_sem_trace` from P2b's scene manifest), so `orchestrator.py` imports them back from
   `sim_aut_build`; the allowed direction. `_restore_aut_from_session` moved verbatim apart from two annotations (next
   item); its strict #1361 xfail stays, its reason naming the new home. **S3a is unowned** (maxim-69, 2026-12-16): it
   must land before any 1.5 cut, and is carried in the 1.3.7 plan.
4. **mypy.** An extracted module starts the ratchet at zero, so the moved code must land clean. Three errors moved
   with `_restore_aut_from_session`: lambdas that close over `aut_ec` / `aut_atl` (`Any | None`), which run only after
   `_restore`'s `store is None` check. Both locals are now annotated `Any`, the type of the hub's stores. With P1 and
   P2b's `_spec` now in different functions (§6), `orchestrator.py` and `sim_aut_build.py` both measure zero, and
   `sim_aut_build.py` joins `run_mypy_public.sh`.
5. **The patch-target and import-direction tests live in `tests/unit/test_sim_aut_build.py`,** not `test_sim_run.py`
   (step 1 has not landed). The patch-target test checks the class D-N3 names: a name a test patches on
   `orchestrator` that the orchestrator only imports must still be read there. A top-level def a test patches still
   intercepts its external callers, so it is not checked. A name the orchestrator imports back from a module that
   also calls it (`_warm_aut_router`, `_sem_trace`) is checked too: a patch on `orchestrator` would intercept only
   the orchestrator's callers. The one such patch today, `save_session_aut_state` (sim_teardown), is by design
   (`HALF_BY_DESIGN`: its tests unit-test `orchestrator._save_for_new`). The import-direction walk fails closed on a
   module it cannot resolve.
6. **Gates that followed the code.** B0b's closed site table (G8) scans `sim_aut_build.py` too; without that, the
   moved router hand-offs would have left the gate. The #1944 approval-exemption census now names exact keys instead
   of exempting `orchestrator.py` and `tools.py` by prefix, so a new caller in either file is held too.
   `lint_request_identity`'s `ROLE_CTOR_SITES`, the tool-policy census, the world-clock census (`_FENCED`, empty
   today) and the `_orchestrator_source.py` registry are re-keyed.
7. **The bundles' field names.** Public fields drop the locals' leading underscore (`aut_bio_stack`,
   `aut_entity_map`, `aut_instance`, `aut_thought_gate`, `count_operator_injection`, `sim_prompt_handler`; §3's table
   wrote `_sim_prompt_handler`); the unpack restores the original local names. `count_operator_injection` is #1944 PR
   B3's operator counter, which `start_operator_input` reads after P1, and `build_aut` takes `start_provenance` for it. `SimAut` also carries **`aut_pain_bus`**,
   which §3's table predates: P1 re-binds it to the stack's own bus (`_aut_instance.pain_bus`, #1858), a different
   object from P0's early sandbox bus. So `SimRun`'s field will be **`aut_pain_bus_early`** (the `aut_router_cold`
   pattern; §3's table now says so), read only by `build_aut`, and §3's "no field name in two bundles" holds. All fields are `Any`, so
   `test_every_bundle_field_is_packed_and_unpacked_under_its_own_name` reads every pack and unpack off the source:
   each keeps its own name (the one rename is `aut_executor_unwrapped`), and every field is unpacked once. The
   entity map, the one unpack no test noticed losing (Executor review), is pinned by
   `test_build_aut_characterization.py::test_an_embodied_auts_entity_map_reaches_its_imagination_trigger`.
