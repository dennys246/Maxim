# Approach note: the world-integration gate (#1858 part iii)

Status: v4, 2026-12-05, design pass COMPLETE. Round 1 (v1: 4 fail-open findings), round 2 (v2: 3 fail-open
SHOULD-FIX, 3 NITs) and round 3 (v3 delta: 2 SHOULD-FIX, 3 NITs, all fail-closed or in a covered class; the reviewer
ruled no further round owed once folded) are folded below. The build PR's `src/` code gets its own three-lens round. Owner decision (2026-12-01, on #1858): wire the Minecraft harness loop with the
components its stack builds, record the lesson in a living brief (`docs/agents/world-integration.md`), and add a
check that refuses a loop entry point silently dropping a component. This note covers only the check (a gate, so
CLAUDE.md "Faster without lowering the bar" (1) applies). The brief and the #1858 fix follow it.

## 1. Facts on `origin/main` (bafb8e46) that shape it

- **F1. No caller builds the default network through the bio stack.** `build_bio_stack(with_default_network=...)`
  defaults to `False`, and no caller passes `True` (only its stale docstring examples do). The orchestrator AUT and
  the robot build their DN separately (`bootstrap.build_default_network`). So `aut.bio.default_network` is `None` in
  the Minecraft harness: #1858's premise holds for the enrichment pipeline and the thought gate, not the DN.
- **F2. Real drops happen at run time, behind swallowed build failures, not at literal `None`s.** The orchestrator's
  `build_default_network` sits in `except Exception: logger.debug(...)`, and its imagination trigger is `None`
  whenever its component registry is. The robot's whole `build_bio_stack` sits in `except Exception: warn(...)`.
  (cli/console/api build with `with_bio_stack=True`, whose failure propagates, so their pipeline and gate are never
  `None`.)
- **F3. Only the hub is identity-checked today** (`agent.memory_hub is memory_hub`). A site could pass a fresh
  `build_pain_bus()` with no subscribers, or a second `ThoughtGate()`, and nothing would notice.

## 2. Proposal: name the stack, check identity, and state every absence at the call

**`WORLD_COMPONENTS`**, a literal tuple beside `LOOP_PARAMETERS`: `hippocampus`, `memory_hub`, `pain_bus`,
`bio_enrichment_pipeline`, `thought_gate`, `default_network`, `imagination_trigger`. A test pins it as a subset of the
stack keys and pins the deliberate exclusions (`consolidation`, where `None` means the loop's default session-end;
`evaluators`, `protocol_registry`, `sim_adapter` and the substrate hooks, which are per-world instruments with no
stack to source them).

**Three new required keywords on `run_loop_stack`** (no defaults; none forwarded to the loop):
- `bio: BioStack | None`, the stack the site built, or `None` when it has none.
- `omitted: Mapping[str, str]`, component to reason, for a component the site **never wires** (a literal `None`).
- `optional: Mapping[str, str]`, component to reason, for a component the site wires from an expression that can be
  `None` at run time (F2).

**Runtime half (in `run_loop_stack`, beside the hub check; `ValueError` on a breach):**
- R1 (identity, F3). With `bio` given, each non-`None` component must BE the stack's: `pain_bus is bio.pain_bus`,
  `thought_gate is bio.thought_gate`, `bio_enrichment_pipeline is bio.bio_enrichment_pipeline`,
  `memory_hub is bio.memory_hub`, `default_network is bio.default_network` when the stack built one, and
  `hippocampus is memory_hub.hippocampus` whenever both are set.
- R2 (a drop). A component that arrives `None` while `bio` holds it raises unless the key is in `omitted` or
  `optional`. This is the owner's literal rule, and it needs no static literal.
  R1 also ties the two components built outside the stack to it (round 2, SW-3): with `default_network` and `bio`
  both set, `dn.pain_bus is None or dn.pain_bus is bio.pain_bus` (a `DefaultNetwork` given no bus builds its own
  learner-less `PainBus`; one with pain detection off has none), and `imagination_trigger.default_network is
  default_network` when both are set. Both read public read-only properties: `DefaultNetwork.pain_bus` exists; the
  build PR adds `ImaginationTrigger.default_network`, so bootstrap reads no private attribute.
- R3 (an unstated absence). A component that arrives `None` and is in neither mapping raises, except that a
  NON-literal `bio` that evaluates to `None` (api's `instance.bio_stack` with `learning=False`) needs no entry for the
  five stack-sourced components: R6 states them absent and R4 records them. A LITERAL `bio=None` must key all five in
  `omitted` (S2), so a site cannot drop a stack it has behind a written `None` (round 3).
- R4 (a sometimes-absent component, recorded). A key of `optional` whose component arrives `None` neither raises nor
  warns: `run_loop_stack` writes the sorted absent list, R6's included, with
  `state.data.setdefault("maxim_runtime", {})["loop_components_absent"] = sorted(...)` (a plain assignment would wipe
  the robot's `mode` and `interests`) before the loop starts, and logs one INFO structured event. Every site's run
  state file then carries it (`start_run_state` snapshots `state.data` after this write). **The consumers:** the sim
  report: `SimTail` gains `aut_state`, and both `_sim_provenance` call sites (`save_run_report` and `end_run`'s stop
  path) copy `aut_state.data`'s list into the provenance as `loop_components_absent`; Minecraft: `run_minecraft_aut`
  stores the list on its `MinecraftAut` and `smoke_verdict` reports it. In both readers a missing key is `null`
  ("unknown": R1/R2 raised or the AUT died before the write), never `[]`; only a present key yields a list. A test
  pins each. api, cli and console keep it in the state file with no reader, by design: every absence there is a
  static `omitted` literal or api's `learning=False`. A run that lacked its DN then reports differently from one
  that had it, so a ledger claim can be checked against it. **The warning belongs at the failure, not here** (round 2,
  SW-1: no-entity sims and learning-off runs are absent by design every run, and a WARNING on each would bury a real
  failure): the orchestrator's `build_default_network` catch rises from `logger.debug` to a WARNING in the same PR,
  and the robot's `warn("Failed to create BioStack")` already is one.
  **Owner decision 2026-12-05 (PR A review): `loop_components_omitted` rides beside it.** `run_loop_stack` also
  writes the sorted keys of the call's `omitted=` to `state.data["maxim_runtime"]["loop_components_omitted"]`, and
  the same two readers carry it: both `_sim_provenance` sites (missing key → `null`) and `MinecraftAut` /
  `smoke_verdict`. A report then shows what the run lacked by design as well as what it lacked at run time.
- R5. Every key is in `WORLD_COMPONENTS`, the two mappings are disjoint, and every reason is non-blank.

R4 is the answer to F2: on the robot, a raise would land in `_run_embodied_agentic_loop`'s own catch-all and the
loop would silently never run, and a permanent `omitted` entry would hide the failure on every run.

**Static half (extends `scripts/lint_loop_stack.py`)**, per `run_loop_stack` call:
- S1. `omitted=` and `optional=` are each a dict display, or a Name bound once at module level in the same file to a
  dict display (resolved from the AST, so the sub-sim's reasons can share one table). Keys are string literals in
  `WORLD_COMPONENTS` (read from bootstrap's AST, as `stack_names` reads `LOOP_PARAMETERS`); values are string literals
  containing an issue ref (`_lint_allowance.REF_RE.search`, not `ref_ok`'s `fullmatch`). Named residual: "n/a #1"
  passes; review is the guard.
- S2. A component keyword whose value is the literal `None` must be keyed in `omitted`; a key in `omitted` must have a
  literal `None` value (so a sometimes-`None` component cannot be parked there). A key in `optional` must have a
  non-literal value.
- S3. A call missing `bio=`, `omitted=` or `optional=` is a finding statically, not only when a test reaches it.
- S4. `bio`, `omitted` and `optional` join `_STATEMENTS`, so the existing defaulted-parameter rule covers them.

**Front-gate scope check.** It rides on the lint, its AST reader and `run_loop_stack`'s check block: no new module,
ledger or CI step. A JSON ledger was rejected because the builder's rule is that a reviewer sees every `None` at the
call.

## 3. Inputs the gate consults, and how each could lie

| Input | How it could lie | Answer |
|---|---|---|
| `WORLD_COMPONENTS` | shrunk in the PR that drops a component | the set and its exclusions are pinned in a test; the lint's named residual (review) |
| The keyword values | a run-time `None` (F2); a look-alike object (F3) | R2/R3/R4 and R1, at run time |
| `bio=` | a different stack, or `None` while one exists | R1 ties every passed component to it, and the hub check ties the agent to it. R6: with `bio=None`, the five stack-sourced components (all but `default_network` and `imagination_trigger`) must arrive `None`, so a site cannot hide a hand-built bus or gate behind `bio=None`. The robot, whose `bio` is `None` only when its build failed, lists `hippocampus` and `memory_hub` in `optional` and so reports the failure (R4); in PR A its `pain_bus`, `bio_enrichment_pipeline` and `thought_gate` are literal `None`s keyed in `omitted` (S2), until #1858 PR B wires them |
| A wrapper one call up | a literal `None` passed into `_run_minecraft_loop`/`_run_embodied_agentic_loop`, invisible to S2 | R2/R3 at run time; named as a blind spot in the lint docstring, beside the existing ones |
| A local bound to `None` | `dn = None; run_loop_stack(default_network=dn)` parked in `optional` forever | recorded every run by R4, so the report shows it; named in the lint docstring with the existing local-reassignment blind spot |
| The reasons | vacuous ("n/a") | S1 requires an issue ref |
| Which tests reach each site | a site no test drives skips R1–R5 | all seven sites' equivalence pins patch `agent_loop.run_agentic_loop`, below the builder (checked per site in the pass); `test_embodied_worker_1841` spies the builder itself, so the embodied equivalence pin must stay. The brief's checklist makes a reaching test a requirement for a new site |
| DN and imagination built outside the stack (F1) | a DN on a learner-less bus; a trigger on another DN | R1's two sub-identities (bus, DN); the #1858 fix builds Minecraft's DN through `build_bio_stack(with_default_network=True)`; the orchestrator's and the robot's DN and the trigger go in `optional`, with R4 recording a failed build; moving those builds into the stack is a mechanization-backlog row added in the same commit |
| The base ref | none: every rule reads HEAD | unchanged |

## 4. What it surfaces on `main` (each gets a wiring or a stated reason in the PR that lands the gate)

- api, cli, console: `default_network` and `imagination_trigger` are never wired: `omitted`, citing #1844.
- orchestrator AUT: `default_network` and `imagination_trigger` are run-time values: `optional` (the trigger is
  `None` on every sim without an entity, by design). Its early `build_pain_bus` failure (caught at DEBUG) would make
  `pain_bus=None` beside `bio.pain_bus`: R2 raises, which surfaces as `aut_died` (fail-closed, accepted).
- sub-sim AUT: no stack (`bio=None`): every component in one module-level `omitted` table.
- embodied runtime: `pain_bus`, `bio_enrichment_pipeline` and `thought_gate` are `None` although its stack builds
  them (#1851 was closed with no fix commit), and its hub and hippocampus are `None` when the stack's build fails.
  **Owner decision 2026-12-05: wire the three** in the #1858 PR (the same root cause; the robot is broken, so the
  embodied equivalence pin is the only evidence, and the PR says so).
- Minecraft: wired by the #1858 PR.

Build-plan churn (fail-closed, listed so nothing surprises review): `test_run_loop_stack.py::_EXTRA`, `_stack_kwargs`
and its signature-shape test; `test_lint_loop_stack.py` fixtures gain "missing statement" findings; the stale
`build_bio_stack` docstring examples get fixed. `bio=` is threaded, with no default (so S4 keeps meaning), through
`cli._run_cli_agentic_loop` (it takes the components but not `_cli_bio`), the robot's bootstrap into
`_run_embodied_agentic_loop` (its `bio` is a bootstrap local today; `test_embodied_worker_1841` calls through it), and
api, whose local `bio` is a `_RunBioParts`, not a `BioStack`, so it passes `instance.bio_stack` and the local is
renamed to stop the clash.

## 5. Decisions

1. Literal reasons, plus a same-file module-level table (design pass Q1). Taken.
2. Every reason cites an issue (Q2, the strict default). Taken.
3. The robot's three components: **wire them** (owner, 2026-12-05), in the #1858 PR, under the embodiment lens.
4. The #1858 fix changes the composition Exp 58/60/61/62 were measured on. No ablation keyword (a flag that restores
   the old composition is the band-aid pattern). A re-run checks out the pre-merge commit; those ledger rows stay
   claims about the pre-#1858 composition, and the PR says so. **Confirmed** (owner, 2026-12-05).
5. Record the stated omissions too: `loop_components_omitted` (the sorted `omitted=` keys) is written beside
   `loop_components_absent` and carried by the sim report's provenance and the Minecraft verdict, `null` when
   unknown (owner, 2026-12-05, PR A review). Neither key bumps `provenance_schema` (additive, absence = unknown).
