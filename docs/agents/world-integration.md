# World integration — working brief

> Part of the CLAUDE.md satellite layer. Read this whole file before wiring Maxim into a game, a simulator, a robot
> runtime or any external system: before touching `simulation/minecraft_harness.py`, an Overdrive bridge, any new world
> or game adapter, or any `bootstrap.run_loop_stack(...)` call site. It is a LIVING brief (owner, 2026-12-01, #1858):
> every new integration, and every gap found in an old one, adds a line to §6 and, when it teaches something general,
> to §7.

## 1. Mental model — one loop, one stated stack

Every agent loop in Maxim runs through ONE function, `runtime/bootstrap.py::run_loop_stack`. It takes every stack
component as a required keyword, so an entry point that forgets one gets a `TypeError`, and `scripts/lint_loop_stack.py`
refuses any other way into the loop. A world integration is therefore three things:

1. **Build the stack** with the canonical builders: `build_bio_stack` (hippocampus, NAc, SCN, EC, ATL, memory hub,
   pain bus, thought gate, enrichment pipeline, cerebellum, temporal credit), `build_executor` (with the stack's
   `pain_bus`, `nac`, `hippocampus`, `scn`, `cerebellum`, `distributor`, the body's `entity_ref` and the world's
   modulator factory), `build_default_network` (reactive behaviours; note that `build_bio_stack` does NOT build it
   unless asked, `with_default_network=True`).
2. **Hand the loop the world's seams**: `percept_source` (what the world shows the agent), `action_sink` and the
   executor's embodiment (what the agent can do to it), `response_policy` (who answers its prompts, if anyone),
   `sim_adapter`, `aut_mode` (`"substrate-primary"` when no LLM is in the action path), `state_home` (the run's own
   state directory, never the operator's data home), `consolidation` (`"full"` for a benchmark session, so what is
   measured persists).
3. **State every component the loop does not get, and why** (the #1858 gate, below). A world that silently runs
   without its enrichment pipeline, thought gate or default network measures a smaller agent than it claims.

Hand-composing a stack in a harness script is the D43 composition lesson re-armed: the assembly lives in ONE builder
per world (`minecraft_harness.build_minecraft_aut` is the model), and the tests drive that builder's loop call, not a
copy of it.

## 2. The component checklist (every `run_loop_stack` call)

`bootstrap.WORLD_COMPONENTS` are the capability components: `hippocampus`, `memory_hub`, `pain_bus`,
`bio_enrichment_pipeline`, `thought_gate`, `default_network`, `imagination_trigger`. For each one the call does one of:

- **wires it from the stack** it names with `bio=` (`run_loop_stack` checks identity: `pain_bus is bio.pain_bus`, the
  DN on the stack's bus, the imagination trigger on the passed DN, the hippocampus the stack's and the hub's);
- **states it never wired**: the keyword is a literal `None` and `omitted=` gives a reason with an issue ref;
- **states it may be absent at run time**: the keyword is an expression and `optional=` gives a reason.

Every run records its composition in `state.data["maxim_runtime"]`: `loop_components_omitted` (the call's `omitted=`
keys) and `loop_components_absent` (the components that arrived `None` beyond those: `optional` ones, and the five
stack-sourced ones when a non-literal `bio` is `None`, as api with `learning=False`). The sim report's provenance and
the Minecraft smoke verdict carry both. A missing record reads `null` ("unknown": the check raised or the loop never
started); only a present record is a list. Read the two together: `[]` absent with four omitted is not a full stack.

Also check, per integration:
- a test reaches the REAL `run_loop_stack` on this path (patch `agent_loop.run_agentic_loop` below it, never the
  builder), so the runtime rules run in CI;
- the build failures of every component are logged at WARNING at the failure site (a DEBUG-level catch is how a
  default network disappeared from sims unnoticed);
- the body's `agent_id` reaches the embodiment (an agent_id-unaware body publishes pain signals the reward distributor
  silently skips);
- the autonomy level lets body affordances execute (the loop's default PLANNING level executes none; the Exp 60 lesson
  in `minecraft_harness._harness_autonomy_controller`).

## 3. Key files

| What | Where |
|---|---|
| The one loop entry and its checks | `runtime/bootstrap.py::run_loop_stack`, `::WORLD_COMPONENTS`, `::STACK_SOURCED`, `::check_world_components` |
| The static half | `scripts/lint_loop_stack.py` (S1–S4) + `tests/unit/test_lint_loop_stack.py` |
| The record's readers | `simulation/sim_teardown.py::_sim_provenance`, `simulation/minecraft_harness.py::smoke_verdict` |
| The model world builder | `simulation/minecraft_harness.py::build_minecraft_aut`, `::_run_minecraft_loop` |

Env vars owned: none.

## 4. Identity and teardown

- **Identity** (#1227): `run_loop_stack(identity=...)` is the run's `agent_id` (the agent's own id; a sub-AUT uses
  `SUB_SIM_AUT_AGENT_ID`); components take their own `role=` (`CallRole`). Every call the loop makes, and every job its
  worker enqueues, carries the id.
- **Teardown**: the world's builder owns closing what it opened (client, pump, bridge). A sim run ends through
  `simulation/sim_teardown.py` (the run's end is one step table, #1839); the AUT thread is joined until it exits, with
  a ceiling for unattended runs (#1866). A new world names its teardown steps in its builder's docstring.

## 5. Invariants

- **[engineering] Every `run_loop_stack` call states its stack: `bio=`, `omitted=` and `optional=` are required, every
  capability component is wired from the named stack or stated absent with an issue-referenced reason, and the run
  records what it lacked (`loop_components_omitted` + `loop_components_absent`).** Design and its three adversarial rounds: [docs/plans/world_integration_gate_approach.md](../plans/world_integration_gate_approach.md). Regression guard: [scripts/lint_loop_stack.py](../../scripts/lint_loop_stack.py) (S1–S4) + [tests/unit/test_run_loop_stack.py](../../tests/unit/test_run_loop_stack.py) (R1–R6).

## 6. Known gaps, per world

| World | Entry point | State (2026-12-10) |
|---|---|---|
| Minecraft (survival world, Exp 58/60/61/62) | `simulation/minecraft_harness.py::_run_minecraft_loop` | the enrichment pipeline and thought gate since #1858 PR B. No DefaultNetwork and no imagination trigger, both `omitted` (#1949, owner 2026-12-10: a headless DN has no input here, no bus, behaviours or motor; it would add only a thread). `run_minecraft_aut` ends EVERY run with `BioStack.on_session_end`, and scripts run several on one AUT, so a stack-built DN would be closed after run 1 (`run_loop_stack` refuses a closed DN). Exp 58/60/61/62 were measured before PR B: those rows stay claims about the old composition, and a re-run of them checks out the commit before it |
| Robot (Reachy, `embodied_runtime`) | `agentic_runtime.py::_run_embodied_agentic_loop` | pain bus, enrichment pipeline and thought gate wired from the stack since #1858 PR B (the #1851 gap), `optional` because a failed stack build leaves them `None`; none dispatches motion itself (no reflex registry in the stack's pipeline; the loop's pain bus reaches only a sim adapter, never built here), but the gate and pipeline change the LLM's context and when it deliberates. Evidence is the unit pins only: the robot is out of service. No imagination trigger (`omitted`) |
| Orchestrator sim AUT | `orchestrator.py::_run_sim_aut` | DN and imagination trigger built outside the bio stack and absent when their build fails or no entity is set (`optional`); moving those builds into the stack is mechanization-backlog row M104. The DN is present but inert (no bus, no behaviours, no motor): give it an input or keep it out is #1949 |
| Sub-sim AUT | the nested `_sub_aut` in `simulation/tools.py::SpawnSubSimulationTool._run_sub_simulation` | no stack by design (a throwaway sandboxed AUT) |
| api / cli / console | `api.py`, `cli.py`, `console/handle.py` | headless: no default network, no imagination (#1844) |
| Overdrive | the Overdrive repo's bridge into Maxim | not yet audited against this checklist; the Overdrive line adds its row |

## 7. Lessons log (add one line per integration lesson; newest last)

- 2026-11-27 (#1840 PR 5): migrating a harness onto `run_loop_stack` states its exact component set; it does not
  change it. The gaps that surfaced were filed, then decided (#1858).
- 2026-12-05 (#1858 design pass): "a component its bio stack built" is the wrong trigger on its own: the default
  network is never built by the bio stack, so the check keys on capability components and ties each to its source.
- 2026-12-05 (#1858 design pass): real drops hide behind swallowed build failures, not literal `None`s. A
  sometimes-absent component is recorded per run, and its failure warns where it happens.
- 2026-12-05 (#1858 review): a record of what a run lacked must include what the call left out by design, or a run
  missing four components reads as complete. Record the composition, not only the surprises.
- 2026-12-10 (#1858 PR B): before wiring a component into an embodied loop, trace what it can actuate, directly and
  through the LLM. The robot's three opened no new motion path (no reflex registry; a pain bus read only by a sim
  adapter); they change the LLM's context and deliberation, whose motion still goes through the fear gate and
  `goto_target`. That is what made the wiring safe to land with the robot out of service.
- 2026-12-10 (#1858 PR B review): "wired" is not "working". Check that a component the loop now gets has an input
  and something to act on in this world, and that a per-run teardown does not close a per-stack component.
