# B2: the bare-LLM floor loop, approach note

Issue [#1352](https://github.com/dennys246/Maxim/issues/1352). Spec: [baseline_floors.md](baseline_floors.md) §Arms,
§Matching controls, §Guards, §Stages B2. Owner for the line: fc (release_1_3_7.md Q6). Status: v3, D0–D9 decided (D7–D9 on
2026-12-23; D8 superseded by D8'), design pass closed (2026-12-22; architecture + wire integrity, their findings folded below and listed in §Design pass). PR 1 built
(2026-12-23, `plan/b2-bare-llm`; its three-lens code review folded, §PR 1 as built); PR 2 (`baselines/bare_llm`) not
started.

## What B2 is

`bare_llm` is the floor every new LLM-path claim must beat under BF2. It plays the same world as the agent under
test (AUT), with the same model, tools, observation text, tool-call parser, invalid-action handling and retry
policy, and it carries nothing across sessions and runs no bio stack. B2 builds the loop and its guards. B4 selects it
as an arm (its `--aut-stack` seam, B4 prerequisite 1); B3 adds notes on top.

**Front-gate question.** One new mechanism is unavoidable: a loop. The AUT's loop
(`runtime/agent_loop.py::_run_agentic_loop_body` + `agents/llm_worker.py::LLMWorker`) is where the bio stack enters
(`loop_perception.perceive` calls `imagine`, `auto_sense`, `orient_to_audio`; `LLMWorker` carries Maxim's working
memory, `ReasoningCarryover`). Everything the arms must share rides on existing code.

## Prerequisites (main f935ec00a)

| Prerequisite (owner decision 2026-10-17) | State |
|---|---|
| `_llm_unavailable` fallback in a module with no bio imports | Bio-free (`runtime/loop_intake.py::_drop_skipped_fallback`), but in `runtime`, so not reachable from `baselines` under Q5 (see §The fork) |
| `execute_and_learn` importable without bio modules, callable with learners `None` | #1150: PR A (#2030) queued, PR B local. PR B's `tool_dispatch` + `executor` import no bio package |
| Lazy `runtime` / `agents` package `__init__`s | Met |

## What the design pass changed

1. **The bare loop enters the router's own tool-response path; nothing is re-extracted.** The AUT's tool-call
   reading (the `"message"` salvage, the `fallback_parse` respond, tool-name normalisation, planning-mode detection)
   runs inside `models/language/router.py::LLMRouter._generate_tool_response`, reached only through a
   `TOOL_PROMPT|` prompt, and `generate_json` discards the raw text it needs. A bare loop calling `generate_json` and
   then "the shared reading" would be a second copy. So the bare loop sends a `TOOL_PROMPT|` prompt like the AUT, and
   `_generate_tool_response` gains one parameter: the system prompt (today hard-coded to
   `cloud_dispatch.py::SYSTEM_TOOL_RESPONSE`, "You are Maxim, ..."). The AUT passes today's constant; the bare loop
   passes D4's prompt. The golden pins what the model actually receives, appended instruction included.
2. **`<think>` stripping leaves the plan.** The spec row asks the arms to share it; through one router path they share
   whatever the router does. The "a think block is spoken" premise is unverified (Exp 37's R1 fire recorded clean
   parses), and changing `json_parser._preprocess` would change every `generate_json` caller, the narrator (the
   world) included. B2 adds a parity test that a `<think>`-prefixed response reads identically in both arms. If a
   recorded raw response ever shows harm, that is its own issue against the router, for both arms at once.
3. **PR 1 moves what §Guards names.** `PROMPT_SEGMENT_DELIMITER` (`agents/prompt_builder.py`) and
   `_normalize_request_context` (`agents/llm_worker.py`) move into `models/language/`. Today the router imports them
   lazily from `agents`, so the first `generate_json("TOOL_PROMPT|...")` loads `agents.llm_worker` and, through it,
   `maxim.time.scn`. The old names re-export.
4. **One canonical bio list.** §Guards, `tests/unit/test_loop_intake_bio_free.py::BIO` and PR B's
   `BIO_PACKAGES` disagree (`similarity`, `hivemind`, `time`, `math/angular_gyrus.py`). PR 1 makes one list
   (`LAYER_RULES["baselines"]`'s bio part), and all three guards derive from it. The `sys.modules` check names that
   bio list, not `runtime`/`agents` (the `tool_dispatch` closure loads non-bio `runtime` modules by construction).
5. **The layer exception has to be wired at the right point.** In `utils/audit.py::_check_file`, an `ImportFrom`'s
   module is checked first and a violation `continue`s, so `from maxim.runtime import tool_dispatch` is flagged
   before the name is seen, and `from maxim.runtime.tool_dispatch import x` yields the candidate
   `maxim.runtime.tool_dispatch.x`. `may_import` matches a dotted prefix on a module boundary and defers the
   module-level check to the names; its test covers both forms and the near misses. `EXPECTED_LAYERS` gains
   `baselines`; the rule's test uses a fixture tree because `audit_architecture` skips a missing layer.
6. **"Nothing written to disk" was false.** The router's `CostTracker` flushes, `llm_call_registry` registers calls,
   tools write their sandbox files and the session's action sink records actions; with null learners
   `execute_and_learn` writes no learned state (the wire pass traced it). The claim becomes: **no learned state
   carried across sessions**, asserted by a test, with each arm in its own process (`json_parse_stats` and the
   abstraction buffer are process-global).
7. **Observation text: share the binder and headers, drop `percept_text`.** `percept_text` is not prompt text (its
   callers are `imagine` and the deliberation gate). The renderers (`input_now_body`, `heard_now_body`,
   `build_observation_section`) move with their headers and with `loop_perception.bind_observation_input`, which
   decides the input tag. Tool-result follow-ups (`frame_external`, `tool_result_header`) are prompt text too and
   are shared, never hand-written (untrusted tool output must stay framed). `auto_sense` output is world information:
   decided in D3.
8. **The spec rows the note omitted** are now named: `FearGatedExecutor` parity and `instrumented_executor`
   (`actions.jsonl`) — the executor is passed in by the caller, its wrapper chain recorded; cost reaching
   `report.json` `cost_usd` (the router's `CostTracker`, read by B4's seam); turns close on `say`/`respond`; the seed
   per paired trial reaches the router; matched max turns and wall-clock cap. The `_llm_unavailable` record keeps its
   exact shape (`ActionRecord(tool_name=sinks.LLM_UNAVAILABLE)`), because `sim_adapter.report_llm_unavailable`, the
   bridge settle loop, `simulation/validation.py` and `scripts/benchmark_cross_session.py` read it.

## The fork: where the shared turn policy lives

The policy the arms must share is code, not constants: `LoopController.record_planning_failure` (streak, latch,
exhausted status), `loop_execute._same_tool_cap`, `capped_execute_and_learn`'s refusal cap (it wants a `ctrl` with
`recent_outcomes`, `rejection_followups`, `autonomy_controller`, `executor`, `state`), the follow-up cycle
(`ExecutionOutcome.followup`, an `ActionFollowup`), the stall surfacing (`_drop_skipped_fallback`,
`_LLM_STALL_THRESHOLD = 1`) and `agents/llm_fallback.py::generate_llm_fallback`. All of it sits in `runtime` and
`agents`, outside Q5's two modules. Three ways through (owner decision D0):

- **A. A shared turn-policy package (recommended).** PR 1 moves the policy functions and a small policy-state object
  out of `loop_controller`, `loop_execute`, `loop_intake` and `tool_dispatch`'s cap into one bio-free top-level
  package (`src/maxim/turn/`), with the observation text and the fallback, and both loops call it. The AUT keeps its
  behaviour (characterization tests before the move, verbatim where possible). Q5's exception stays two modules (D6 later widened it by `agents.autonomy` only).
  Cost: PR 1 grows to a real refactor of pinned functions (the touch rule helps: every move shrinks them). Estimate:
  600–900 moved lines.
- **B. Widen Q5 to the scaffolding** (`runtime.loop_controller`, `runtime.state`, `runtime.loop_execute`,
  `runtime.loop_types`, `agents.autonomy`, `agents.llm_fallback`, ...). Least code. But the floor then runs Maxim's
  controller, and `record_outcome` writes `ReasoningCarryover` into the next prompt: Maxim's working memory, which
  is `maxim_all_off`'s gap to measure, not the floor's. The two arms would blur.
- **C. A declared minimal copy** of the policy in `baselines/`, pinned to the AUT's by a parity test. The spec says
  "shared code, not a copy"; this needs the spec amended.

## Option A, made concrete (v3, after the delta round)

The delta round found that "verbatim moves" into `turn/` would not make the policy callable without the AUT's
scaffolding: every piece takes or reaches into `ctrl`, `state`, `llm_worker` or `autonomy_controller`. So A is a
**signature change with the AUT's behaviour held**, not a verbatim move:

- **Policy state lives in `turn/`.** `turn.PlanningBudget` (streak, latch, exhausted status, retry limit; today
  `LoopController.planning_failure_streak`, `planning_exhausted*`, `planning_retry_limit`), the rejection counters
  (`rejection_followups`, `rejection_turn`, `rejection_turn_origin`) and the same-tool counters. `LoopController`
  composes them; `LoopController.record_planning_failure` stays as the call path (a test stubs it on a duck-typed
  ctrl) and delegates. `planning_retry_limit` stays settable per instance.
- **Policy functions take that state, never `ctrl`.** `runtime/loop_state.py::_advertisable_tools`
  (`executor.permits` + `autonomy_controller.forbids_tool`), `operational_mode` and its helper `run_mode` move into
  `turn/` too (re-exported from `loop_state`): they are short and pure, need only the executor, the
  `AutonomyController` and `modes.definitions`, and are exactly what the parity rows cover (the roster the model is
  shown, the follow-up's mode text), so both arms call the same function rather than injecting their own. The bare
  loop's state object carries the `run_mode` field `run_mode(state)` reads. `_same_tool_cap` takes the counters and
  the executor; `cap_gate_refusal` / `_refusal_followup` take the rejection counters, the executor and the state.
  The one injected callable is the stall surfacing's `report_unavailable`: the world's action sink, which comes from
  the caller. The
  `ActionRecord(tool_name=sinks.LLM_UNAVAILABLE)` record is built in `turn/` so its shape is shared.
- **The timeout retry moves too** (wire W2): the call-timeout read (`llm_worker._read_llm_call_timeout_env`, the
  `MAXIM_LLM_CALL_TIMEOUT_S` clamp), `MACHINE_TIMEOUT_RETRIES` and the doubling in `retry_with_timeout` become
  `turn/` policy; the bare loop runs its router call under the same timeout and retry. No excluded difference.
- **The follow-up rendering moves as functions:** `runtime/loop_submit.py::followup_view` and `_framed_followup`,
  `agents/llm_types.py::FollowupView` (its module imports `agents.autonomy`; the view itself does not need it) and
  `PromptBuilder._build_followup_prompt` with its four templates, which become module functions in `turn/` that
  `PromptBuilder` calls. `ActionFollowup` (`runtime/loop_types.py`) moves with them.
- **The calendar line loads the SCN today:** `_build_engage_prompt` calls `calendar_strings(self._port)` with a
  `PerceivedTime`, and `maxim/time/__init__` imports `scn`, `oscillator` and `temporal_signature` eagerly. Root fix,
  the same one §Guards made for `runtime` and `agents`: `maxim/time/__init__` becomes lazy (PEP 562), after an audit
  for import-time side effects. The bare loop receives the world's calendar port from its caller.
- **`auto_sense` and its rendering move** (D3 kept it): `runtime/loop_perception.py::auto_sense` and the
  `context.auto_sense_context` rendering in `prompt_builder`.
- **The planning branch:** `_generate_tool_response` replaces the system prompt with the "PLANNING mode" text when
  the prompt carries "PLANNING MODE" and "APPROVAL", and narrator text counts toward that detection. The new
  system-prompt parameter governs that branch too: a caller that passes a system prompt gets no planning-mode
  swap. The bare arm has no planning mode, recorded on the run. The AUT passes nothing and stays byte-identical.
- **`turn/` gets its own layer rule:** `LAYER_RULES["turn"]` denies the canonical bio list plus `runtime` and
  `agents`, with no `may_import`; `EXPECTED_LAYERS` gains it. Without it, `turn/` could quietly re-import
  `loop_state`, which the `sys.modules` check would miss (non-bio, and already in `tool_dispatch`'s closure).
- **Every `DispatchHandles` field has a named source** (PR 2): `executor`, `environment`, `sim` and the tool registry
  from the caller (the world); `memory`, `hippocampus`, `memory_hub`, `nac` = `None`; `llm_worker` and
  `context_pool` = `None` (working-memory scaffolding; `_note_outcome` guards `llm_worker`); `state` = the bare
  loop's own session state object; `result_cache` = a fresh per-session cache; `rec_outcome` = `record_outcome`
  bound to the null pools; `agent` = a minimal holder for `_execution_tracker`; `autonomy_controller` = the real
  `AutonomyController` per D6. PR 2 calls the refusal cap through `turn/`, not through `capped_execute_and_learn`'s
  `ctrl` (v2 contradicted itself there).
- **Tests to re-point** when functions move (a moved function looks names up in its new module, so a patch at the
  old module goes silent): `test_autonomy_refusals_1550_1549.py::_gate_loop` (patches
  `tool_dispatch.cap_gate_refusal`); the four that patch `tool_dispatch.get_tool_followup_type`
  (`test_autonomy_refusals_1550_1549.py`, `test_followup_channel_835.py`, `test_loop_execute_characterization.py`,
  `test_voice_turn_gate_1729.py`); the `getsource` pins in `test_planning_liveness.py`, `test_talk_roster_1412.py`
  and `test_wm_percept_framing_1519.py` (whose negative assertion would pass vacuously after the move);
  `test_llm_fallback.py` and `test_no_pre_model_shortcut_1689.py` (patch `agents.llm_fallback`). Each is re-pointed in
  the commit that moves its target, and a deletion probe proves it still fails against the unpatched behaviour.

## The plan under A: two PRs

**PR 1, shared pieces (off main; does not wait for #1150).** Commit order keeps the verbatim moves separate from the
one behaviour-bearing change:
1. Characterization tests for each piece before it moves (planning failure budget, same-tool cap, stall surfacing,
   fallback text, observation and follow-up rendering).
2. Verbatim moves into `src/maxim/turn/` and `models/language/` (finding 3), re-exports at the old names, constants
   bound by `from turn import NAME` so a patch at the old name still works. `generate_llm_fallback` moves with a fix
   to the two tests that patch `maxim.agents.llm_fallback.get_fallback_responses` (they would silently stop
   patching); `ReasoningCarryover` stays where `prompt_builder` imports it. `LoopController.planning_retry_limit`
   stays a per-instance attribute (tests overwrite it), initialised from the moved constant.
3. The router's system-prompt parameter (finding 1), the AUT passing today's constant (byte-identical).
4. The canonical bio list and `LAYER_RULES["baselines"]` with `may_import` (findings 4, 5), ARCHITECTURE.md's row, the
   three spec texts amended to Q5 (§Guards, §Stages B2, `loop_intake`'s docstring), a changelog fragment.

**PR 2, the loop (stacked on #1150 PR B, unlinked).** `src/maxim/baselines/bare_llm.py`, a synchronous loop: the
world's observation → the shared observation text → the bare prompt (D4) as a `TOOL_PROMPT|` → the router →
`turn` policy → `capped_execute_and_learn` with `nac`, `hippocampus`, `memory`, `memory_hub` = `None` → the shared
follow-up rendering into the next prompt, this session only. The caller injects the world, the executor (wrapper
chain recorded) and the tool registry; the bare loop never builds them. One function in `baselines/` builds its
`DispatchHandles`, and the run records which handles are real and which are null. Guards: the layer rule, the
subprocess `sys.modules` check against the canonical bio list, the prompt golden, the arm-parity test (observation
text, tool list per D3, parser path, retry settings, a `<think>`-prefixed response), the recorded-response smoke lane
and the no-learned-state-across-sessions test. Until B4 wires it, B2 is a capability with test callers only (CLAUDE.md's
caller rule): B4 prerequisite 1 makes it a fix. Three-lens code review; `run_mypy_public.sh` gains `baselines/` and
`turn/`.

## Owner decisions (asked together)

**Decided 2026-12-22 (owner, all as recommended):** D0 = A (a shared `src/maxim/turn/` package); D2 = the
`may_import` list; D3 = drop the bio-backed tools, keep `auto_sense` through the shared code; D4 = a published ReAct
format verbatim. D5 proceeds as recommended (the `--aut-stack` wiring stays B4 prerequisite 1). The options as asked:


- **D0. The fork** above: A (recommended), B or C.
- **D2. The exception mechanism:** a `may_import` dotted-module list honoured before the first-segment match
  (recommended), or the advisor precedent (no rule entry; an import-closure test only).
- **D3. "Same tools" and "same information".** The AUT gets bio-backed tools (`memory_recall`, `predict_outcome`,
  `causal_links`, `concept_query`, `think`, `examine`, `energy_status`) that need a Hippocampus, NAc or MemoryHub.
  Recommended: the bare arm's tool list is the AUT's minus those, recorded on the run, the parity test comparing the
  world-facing tools, and #845's `examine` recall ruling folded in (held equal = absent in both, or ablated). And
  `auto_sense` (the `auto_fire` sensing tools on each new percept): recommended **kept** in the bare arm, through the
  shared code, because it is world information and a starved baseline is the fastest way to lose a reviewer.
- **D4. The bare prompt** (B4's open decision, needed now for the golden): a published ReAct format verbatim
  (recommended), or a prompt written by a different reader and frozen in the B4 prereg. Either way it enters through
  finding 1's parameter, so no "You are Maxim" line sits above it.
- **D5. Scope with B4:** B2 delivers the loop, its world protocol and the guards; the `--aut-stack bare_llm` wiring
  (and reading the cost into `report.json`) stays B4 prerequisite 1, keeping B2 out of `orchestrator.py`
  (recommended).

- **D6. `autonomy_controller` (asked after the delta round). Decided 2026-12-22 (owner): widen Q5 by `maxim.agents.autonomy`;
  the exception is now exactly `maxim.runtime.tool_dispatch`, `maxim.runtime.executor` and `maxim.agents.autonomy`.** It cannot be null: `capped_execute_and_learn`,
  `tool_dispatch._report_dispatch` and the tool roster call it unguarded (the audit fails closed by design). Recommended:
  widen Q5 by one module, `maxim.agents.autonomy` (its import closure is `utils.input_source` only, checked
  2026-12-22), so the bare arm runs the real voice cap, forbid list and audit log. Alternative: move the
  controller's gate logic into `turn/` (about 1,100 lines, a larger PR 1).

D1 (`<think>` stripping in the AUT) is withdrawn by finding 2.

**Decided 2026-12-23 (owner, after PR 1's delta review round):**

- **D7. Keep `maxim.time`'s public API.** `maxim/time/__init__` re-exports `SCN`, `TemporalSignature`,
  `circular_distance`, `OscillatorNetwork` and `OscillatorConfig` lazily (PEP 562), so `from maxim.time import SCN`
  works as `docs/time.md` teaches. The audit closes the bypass generally: for an `ImportFrom` of a package whose
  `__init__` holds a module-level `_LAZY` dict literal, each imported name in that table is judged by the leaf module
  it resolves to (read statically, never imported), so `from maxim.time import SCN` in `turn/` or `baselines/` is
  flagged as `time.scn`, and `from maxim.time import agent_time` stays allowed.
- **D8 (2026-12-23), superseded the same day by D8'.** D8 moved `PLANNING_CORRECTIONS` into `turn/` with arm-neutral
  wording, on the premise that the AUT's retry prompt carries it. It does not: only a planning-liveness loop records a
  correction, and only the sim narrator opts in (`test_narrator_agent_tools_1592.py::test_only_the_sim_narrator_opts_into_planning_liveness`),
  so neither arm ever sees the corrections; they are the world's text, tuned against mistral-7b in #1592. **D8': the
  table and its builders stay in `agents/prompt_builder.py`, wording unchanged** (the move was reverted); `turn/`
  holds only what the two arms share.
- **D9 (2026-12-23). Pinned defects go to one follow-up PR, after PR 1 and before PR 2.** PR 1 holds the AUT byte for
  byte, so the defects its characterization pinned are fixed in one behaviour-fix PR, one commit each: the "respond"
  follow-up that always says "You completed an internet search" (first: the model is told something false); the
  timeout retry that reports and doubles the BASE timeout, so a second retry still says 300 s and never passes 2x;
  `operational_mode` returning `""`; fallback question words matched by prefix; a `nan` timeout becoming 300; a blank
  or unparseable timeout skipping the clamp. Landing before PR 2 means both arms get the fixed behaviour.
  Built 2026-12-24 (`fix/b2-d9-pinned-defects`). Owner decision in its review: once a retry reports the limit it ran
  under, "yes" doubles it capped at 1800 s (`turn/timeout.py::new_time_limit`). The review also folded the same
  `nan` defect at three more bounded float readers (`router._inference_lock_timeout_s`,
  `lane_backends._safe_float_env`, `leader_proxy._resolve_keepalive_interval_s`), and its delta round three more
  (`cloud_dispatch._routing_cost_cap`, which #2048 then fixed on main for #2043, `audio_orient_wiring.sim_audio_salience_novelty`, the NAc temporal-credit
  weight, now `nac._with_temporal_credit_weight_env`), and on the owner's word (2026-12-26) the last five bounded ones
  (`drain_routing._cache_ttl` / `_probe_interval`, `stall_threshold._read_clamped_env`, `capabilities._mps_effective_vram_gb`,
  `StallDetector._configure`); the shared reader and the unclamped readers are filed separately.

## Risks

- **Under A, PR 1 touches the AUT's hottest functions.** Characterization first, verbatim moves, the golden and the
  digest tests (`test_orchestrator_characterization_golden.py`, `test_execute_and_learn_digest_1150.py`) unchanged.
- **PR 2 is pinned to PR B's `DispatchHandles`:** any PR B fold re-opens PR 2's handle set.
- **Scope creep.** The layer rule, the `sys.modules` check and the prompt golden are the brake.
- **#1150 slips.** PR 2 waits on it; PR 1 does not, so B2 is in review at the 2027-01-15 cut (1.3.8 since the 2026-12-22 renumbering, release_1_3_7.md) either way.

## Design pass (2026-12-22)

Architecture and wire-integrity readers on v1. DO-NOT-BUILD: the tool-call reading cannot run after
`generate_json` (→ finding 1); the handles plan drags in scaffolding or copies it (→ §The fork); a router call
loads `agents` and the SCN (→ finding 3); the retry policy is code, not constants (→ §The fork). SHOULD-FIX: the
layer-rule mechanics (5), the `sys.modules` target (4), D1's blast radius and unverified premise (2), the observation
surface (7), the three bio lists (4), patches that a move would silence (PR 1 step 2), the disk claim (6), the omitted
spec rows (8), D4 through the router (1).
Delta round on v2 (after D0–D5): the policy pieces take `ctrl`, so A became a signature change with policy state in
`turn/`; `autonomy_controller` cannot be null (→ D6); the follow-up rendering, the timeout retry and `auto_sense`
were unlisted; the follow-up's calendar line loads the SCN (→ a lazy `maxim/time/__init__`); `turn/` had no layer
rule; the tests a move would silence; the planning branch overrode the new parameter. All folded into v3.

Final delta round on v3: wire integrity, no further findings (it checked the lazy `maxim/time/__init__` has no
import-time side effects and no package-level importers, and `agents.autonomy`'s closure, in a scratch home);
architecture, one DO-NOT-BUILD (two injected callables meant a copy in `baselines/`), folded as it prescribed by moving
`_advertisable_tools`, `operational_mode` and `run_mode` into `turn/`. The design pass is closed.

## PR 1 as built (2026-12-23)

The code review round (executor, architecture, wire integrity) changed the plan above in these places:

- **`maxim/time/__init__` is lazy (D7).** The review round first made it docstring-only (no re-exports, so the
  package could not reach a denied leaf); D7 restored the lazy re-exports for pymaxim users and closed the bypass in
  the audit instead: a name in a package's `_LAZY` table is judged by the leaf it loads. The golden selection harness
  pre-imports `maxim.time.scn` and `maxim.time.oscillator`, whose first import is the loop building the SCN.
- **The bio list grew** (`utils/audit.py::BIO_LAYERS`): `math` whole (its `__init__` loads `math.angular_gyrus`),
  `spatial`, `attention`, `bridges`, `retrieval`, `planning`; `energy` stays out (it records spend and learns nothing).
- **More of the turn moved into `turn/`**, as functions over the caller's state, so PR 2 copies no policy: the
  machine's timeout-retry answer and its reset rule, the timeout-retry decision and prompt (`turn/timeout.py`), the
  drop rule and the drop classification (`turn/planning.py::proposal_is_dropped` / `classify_dropped`), the lost-reply
  rule (`turn/fallback.py::reply_is_lost`), and the same-tool cap's state (`turn/caps.py::SameToolCounters`). The
  delta round added the timed router call (`turn/timeout.py::TimedCaller`, out of `LLMWorker._call_llm_with_timeout`:
  its own daemon thread, the cancel Event, the role-scoped copy, the `allowed_s` stamp; a class because the
  request-identity lint pins the role-scoped copy to a literal role or `self._role`). It also moved the planning-retry
  corrections into `turn/` (D8); that move was reverted per D8', and they stay in `agents/prompt_builder.py`.
- **What PR 2 writes itself is loop control, not a copy of policy:** its loop body; its glue around the timeout
  retry (the AUT's is `LoopController.handle_timeout_retry`: stash the pending retry, call `timeout_retry_decision`,
  re-ask with `TIMEOUT_RETRY_REASK` or resubmit with the new limit, `LLMWorker.retry_with_timeout`) and around a
  dropped proposal; its stop gate and in-flight registry for `TimedCaller`; and the object it passes as
  `capped_execute_and_learn`'s `ctrl`, which must carry exactly `turn.refusal.CapCtrl`'s seven attributes (a
  Protocol, so a missing one is a type error, not a silent no-op). This supersedes v3's "PR 2 calls the refusal
  cap through `turn/`, not through `capped_execute_and_learn`'s `ctrl`": the cap entry also books the voice
  dispatch (#1729), so PR 2 calls `capped_execute_and_learn` itself, with that object.
- **A stale release-gate site.** `scripts/release_gates.json`'s `863.loop.auto_sense` still names
  `src/maxim/runtime/loop_perception.py::auto_sense`; the sweep is `turn/auto_sense.py::auto_sense` now. Gate items are
  immutable, so the site text stays; its evidence test
  (`test_loop_perception_characterization.py::test_a_fault_at_the_auto_sense_trace_ends_the_run_863`) was re-pointed
  to the moved module, so the gate still checks the moved code.
