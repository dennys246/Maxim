# #1729 (#1519 part b): a voice-origin action needs typed confirmation above the voice ceiling (approach note)

> Gate approach note, written before any code (CLAUDE.md "Faster without lowering the bar" (1)).
>
> - **Status: design pass complete (stop rule met on v13); build next.** Not built. Round history: "Design rounds" at
>   the end.
>   - v1's pass: D1–D3 and S1–S7, folded into v2. The delta pass on v2 against main 650a4bc1 (after #1185) found
>     D-A, D-B, D-C and S-A–S-F, folded into v3. The delta pass on v3 (cc162208) found two fail-open holes, the SIM
>     binding (D-E) and the agent fallback's origin (D-F), plus SHOULD-FIXes on the tool resolver, the overwrite
>     retry, the probes, the rate cap and the stubs, folded into v4. The delta pass on v4 (92e4f68f) found the goal
>     origin rule (no percept triggers a goal) and the resolver's construction order, folded into v5. The delta pass on
>     v5 (1440ad68) found no DO-NOT-BUILD; its SHOULD-FIXes and checklist are folded into v6. The delta pass on v6
>     (303f3eb1) found the arrival percept's origin (D-G) and the missing `cli_input` clear, folded into v7. The delta
>     pass on v7 (be9d4680) found that a blanket pop regresses #1414, and embedder compatibility, folded into v8. The
>     delta pass on v8 (a4a3c56a) found the public `process_observation` re-derivation and the sim's None `cli_input`,
>     folded into v9. The delta pass on v9 (8c88292a) found that §3 cannot compute the binding (no `sim` handle) and
>     two stale table rows, folded into v10. The delta pass on v10 (a7e0a816) found the overwrite pop at one of five
>     `state.update` sites, live mode's None `cli_input`, and `run_agent_loop` never binding, folded into v11. The
>     delta pass on v11 (4ca3642c) found that v11's falsy-key drop regressed the robot path and `run_agent_loop`
>     embedders: the second fold in a row to create new failures, so v12 scoped the #1414 side fix out (#1928). The
>     delta pass on v12 (80bf91a0) found that the seam accepted a carried `cli_input_origin`, folded below.
>   - Where v2 assumed an API that #1185 did not ship, its text is gone or marked **superseded by #1185**.
> - **Scope:** this note is **PR 1, the gate**. **PR 2, the five unlabelled voice renders** (#1729's delta-3 list:
>   held inputs, deliberation re-prompts, follow-up prompts, `=== New Instructions ===` deferred inputs, conversation
>   history), follows separately, with a note of its own.
> - **Shipped with #1519:** (a) a live voice request is labelled in its first prompt (`prompt_builder.VOICE_REQUEST_LABEL`).

## The defect, on main today

- `embodied_runtime/input_handlers.py::InputHandlerMixin._handle_transcript_record` forwards any room-mic Whisper line
  that names the wake word as `pending_voice_input`. The wake word is matched as a substring, so "maximum",
  "maximize" or a TV can open a turn.
- `runtime/loop_perception.py::take_user_input` binds that slot to **`InputSource.OPERATOR`** (with `voice=True`).
  So a room-mic "yes" satisfies every `satisfied_by` set that holds OPERATOR, exactly as a typed one does.
- `agents/autonomy.py::AutonomyController._level_verdict` returns allow for any tool in `ALWAYS_ALLOWED_TOOLS`, and
  for every action at AUTONOMOUS, before `satisfied_by` is ever read. `approved_action_denial` reads `satisfied_by`
  only when the level verdict is a confirm. So a voice-proposed plan approved by voice runs every step at AUTONOMOUS.
- Nothing knows where an ACTION came from: `action_verdict(action, confidence)` and
  `approved_action_denial(action, *, confidence, approver)` take no origin.

## Owner decisions

**2026-11-21 (O1–O5, unchanged):**
- **O1, motion.** Voice may run single bounded motions and speech (`move`, `track_target`, `focus_*`, a spoken reply).
  Multi-step motion (SEM programs through `use`, `maxim_command`) and anything above needs typed confirmation. Voice
  actions are rate-capped.
- **O2, no typed channel.** A gated voice action is refused with a typed reason, booked as a machine refusal and the
  refusal spoken. It is never auto-approved and never left waiting.
- **O3, sims.** Exempt only under a `SimulationBridge`; a sim with a live mic or a robot gets the full gate.
- **O4, per action.** Confirmation is per action; follow-ups inherit the voice origin.
- **O5.** Build after #1185, in its own PR. (#1185 has merged.)

**2026-12-05, Q1: CLOSED.** `focus_interests` stays gated on voice (fail-closed). Its `Effect.ALL` is not narrowed, and
it does not declare `bounded_actuation`. The other `focus_*` tools stay voice-runnable.

**2026-12-06 (posted on #1729):**
1. **Two PRs.** PR 1 is the gate (D-A/D-B/D-C, the rate cap, and the spoken refusal when there is no typed channel),
   aimed at the 1.3.6 cut; if it misses, the security exception is renewed. PR 2 is the five unlabelled renders. This
   amends the single-PR framing above.
2. **Origin** is the least-trusted human input rendered as an instruction in the request: VOICE beats OPERATOR, and
   UNKNOWN counts as VOICE. It is carried request → proposal → follow-up → pending confirmation → PLANNING proposal.
   Conversation history stays labelled and does not taint later turns (a recorded residual).
3. **Confirmers:** the voice reason uses its own approver set, `{OPERATOR}`, never `HUMAN_APPROVERS`. A sim is exempt
   only under a `SimulationBridge` with no embodiment and no audio input. A sim with a live mic or a robot gets the
   full gate, and there a SIM answer does not confirm.
4. **Typed channel** means an attached interactive stdin or display, not just interactive mode not being off. The
   run's cli-log file (tailed by `environment/reachy_env.py`) stays an operator channel, pinned by tests that the
   agent's file tools can't reach it and that comms never write it.

**2026-12-06, the rate cap against a typed "yes": REFUSE.** Once a minute's voice rate cap is spent, a voice
action stays refused even when an operator types "yes" to it: `approved_action_denial` applies the cap to a confirmed
voice action as well (the strict option, kept as built).

**2026-12-06, the narrator (decided during the build).** The build found that the sim orchestrator's own narrator
loop runs on a plain `ConversationalSource` (`simulation/orchestrator.py`), so under v13 its inputs bound UNKNOWN and
every narrator tool above the ceiling (`send_message`, `inject_pain`, `extend_simulation`, `spawn_sub_simulation`,
`actor`, all `Effect.ALL`) was refused headless and needed a typed "yes" interactively: the orchestrator could not run.
Owner decision: the narrator's source is stamped clean under the same predicate as `SimulationBridge`'s (no
embodiment, no live mic feeding it), by `simulation/orchestrator.py::_narrator_source`, so its inputs bind SIM as
before the gate. A narrator with a robot (an embodiment on its executor) or a mic (`pending_voice_input`) stays
gated. The risk this accepts is the existing "narrator reads AUT output" residual (Residuals).

**Defaults** (open to objection): the rate cap is 6 voice-origin actions per minute, follow-ups included. It lives per
controller on a monotonic clock and resets on restart. It sits on top of `SafetyConstraints.max_actions_per_minute`.
- **Config:** key `voice.max_actions_per_minute`, env `MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE`, resolved through
  `load_config` like every absorbed field: a new `VoiceConfigSection`, a `_FIELD_TO_ENV` row, a coercer, and
  `_range_check_int` with `min_val=1`. There is no "0 = unlimited": a voice turn is always capped. The conftest scrub
  ships in the same commit.
- **Booking site:** one action is booked when it DISPATCHES (`loop_execute`'s execute, the confirmed path in
  `handle_confirmation`, `execute_approved_plan`, the fallback), never at verdict time. A confirm that parks and is
  later refused never dispatched, so it is never counted; a confirm that runs is counted once, at its dispatch.

## Binding the source (D-C, D-E, S-A, S-D)

**Superseded by #1185:** v2's `Source` enum in `memory/text.py` and binding from `provenance_of(observation.source)`.
Main has `utils/input_source.py::InputSource` (OPERATOR, VOICE, SIM, LOOP, SELF, UNKNOWN) and binds by slot in
`take_user_input`.

**The clean-sim signal (D-E a).** The loop never holds the `simulation/bridge.py::SimulationBridge`: per
`runtime/sim_adapter.py`'s docstring it gets the bridge's `percept_source`, a
`simulation/conversational_source.py::ConversationalSource`, so an `isinstance(..., SimulationBridge)` check never
matches in production (v3's check is withdrawn).
- `ConversationalSource` (and every percept source) gains a typed `clean_sim: bool`, default **False**.
  `SimulationBridge.__init__` stamps `True` on the source it builds, and so does the orchestrator's
  `_narrator_source` on the narrator's own source (owner decision 2026-12-06, above); nowhere else. Other sources
  (`simulation/minecraft.py::MinecraftPerceptSource`, a console run's source) stay False.
- Setup reads it once: `clean_sim = getattr(percept_source, "clean_sim", False) is True and embodiment is None`. It
  rides the `SimulationAdapter` as `sim.clean_sim`. There is no audio term: `run_agentic_loop` takes no audio
  argument, and a live microphone reaches the loop only through `pending_voice_input` (written by
  `embodied_runtime/input_handlers.py`), which binds VOICE whatever `clean_sim` says. So a sim with a mic is gated by
  the slot binding itself.

**Field provenance (D-E c).** `SimulationAdapter.next_observation` merges `cli_input`, else `transcript_chunk`, else
`content` into the observation's `cli_input`. It adds `cli_input_field: "cli_input" | "transcript_chunk" | "content"`
to the observation, so "VOICE when it came from a transcript" is computed, not guessed. `RuntimeState.update`
absorbs observation keys into `state.data`, and an idle tick's `{}` updates nothing, so a value left there would go
stale. Its only binding readers (`take_user_input`, and `run_agent_loop`'s binding) read it from the CURRENT tick's
observation only; `PerceptionAgent.process_observation` never reads it (it binds only from its required `origin=`). There is no per-tick `cli_input` clear today: `state.data["cli_input"]` is popped only inside
`loop_perception._publish_arrival`, and only when the addressed text matches, so a non-addressed `cli_input` stays.
That is deliberate (#1414): a non-addressed `cli_input` (source not in `loop_perception.ADDRESSED_SOURCES`) waits in
`state.data` until §3's `PerceptionAgent.propose_intent` publishes and pops it, and §3 is skipped while a proposal is
pending (`_run_agentic_loop_body`), so a blanket per-tick clear would drop it before memory hears it. PR 1 keeps the
pair bound instead, with no blanket clear:
- **One seam, `runtime/state.py::RuntimeState.update`: the coherence rule only.** A text reaches `state.data` through
  five merges: `loop_perception.take_observation`, the `environment.step` follow-ups in `_run_agentic_loop_body` and
  in `tool_dispatch.execute_and_learn`, and `run_agent_loop`'s observation and follow-up merges. Inside
  `RuntimeState.update`, when the incoming dict has a `cli_input` key with **any** value, None included, the stored
  `cli_input_field` is replaced by the incoming one or popped, and the stored `cli_input_origin` is popped, together
  with it. The seam **always drops any incoming `cli_input_origin`**: live `next_observation` and the
  `environment.step` follow-up merges are unfiltered, and follow-ups never pass `take_user_input`, so a carried
  `{"cli_input": ..., "cli_input_origin": "operator"}` would otherwise put OPERATOR into §3. Only the binders
  (`take_user_input`, `run_agent_loop`) write `cli_input_origin`, directly into `state.data`, after the merge.
  (`cli_input_field` may still arrive from the adapter: it only decides the binding inside `take_user_input`.) So a None
  `cli_input` (the sim adapter's non-text percepts, live `ReachyEnv.observe`) clears all three, exactly today's
  clearing behaviour with the set kept coherent, and a new text never inherits an old field or origin. No key is
  dropped, and nothing else about `update` changes. The call-site pop is dropped (the seam covers it); there is no
  adapter filter. (`console/run_store.py`'s `state.update(carried)` merges a plain `dict`, not a `RuntimeState`.)
- That None clears a waiting #1414 input is a pre-existing, separate root cause, not the voice gate: **scoped out**
  (Residuals).
- `cli_input_field` (and `cli_input_origin`, below) is popped **alongside `cli_input`** at the two existing consume
  sites:
  `loop_perception._publish_arrival` (the addressed-text match) and `PerceptionAgent.propose_intent` (the §3 publish).
A field stored in `state.data` therefore has no binding reader at all: both binders read the current observation only,
so a stale `cli_input` can never re-read its field as "content" (in a clean sim, that would turn a transcript's VOICE
into SIM). A missing field reads as `"content"` (not a transcript, so not VOICE; in a sim it then
binds SIM only if clean, else UNKNOWN).

**The bindings in `take_user_input`:**

| Slot | Today | PR 1 |
|---|---|---|
| `pending_voice_input` | OPERATOR, `voice=True` | **VOICE** (its first producer) |
| observation `cli_input`, sim mode, `sim.clean_sim` | SIM | SIM, unless `cli_input_field == "transcript_chunk"` (then VOICE) |
| observation `cli_input`, sim mode, not clean (D-E b) | SIM | **UNKNOWN**: the CLI `--sim` scenario, minecraft player chat (`MinecraftPerceptSource`); `transcript_chunk` → VOICE. Never OPERATOR. (The sim orchestrator's own narrator is clean, SIM, under the 2026-12-06 decision.) |
| observation `cli_input`, not sim | OPERATOR | unchanged: the cli-log tail (`environment/reachy_env.py`, the run's `cli/cli_input_<run>.jsonl` written by `embodied_runtime/media_loop.py`) is an operator channel (decision 4) |
| `pending_cli_input` | OPERATOR | unchanged (the stdin reader `input_handlers._handle_cli_text`, the `api.py` run goal, the robot mailbox) |
| loop reply, tool follow-up | LOOP, SELF | unchanged |

- **The sim exemption is granted in ONE place, this binding.** `_voice_ceiling_verdict` sees only the origin; it never
  re-reads `clean_sim`.
- A wake-word miss means no turn at all, which is safe. The same text arriving on another channel is never promoted:
  only the slot (and, for a sim, the field) decides, never the wording.
- **S-A, operator producers.** Every OPERATOR producer is listed above. Tests pin that the agent's file tools cannot
  write the cli-log path, and that no comms producer writes `pending_cli_input` or that file (#1481).

**Percept origin (stamped where percepts are built).**
- `agents/perception_agent.py::PerceptionAgent.process_observation` builds percepts from the observation's
  `cli_input` and `latest_transcript_record`, and sets `has_maxim = True` for any `cli_input`. It takes `origin` as a
  **required keyword**, never re-deriving it (the D-G hole, reachable by any embedder calling this public method). Its
  two callers pass one: `publish_arrival` the entry's bound origin, and §3's `PerceptionAgent.propose_intent` the
  origin stored with the waiting text. Leaving it out is a `TypeError`, the same pattern as `make_text_percept`.
- **`run_agent_loop` binds too.** The public `agent_loop.py::run_agent_loop` (exported from `maxim.runtime`) calls
  `propose_intent` without `take_user_input`. It binds the observation's `cli_input` by the same table and writes
  `cli_input_origin` after `state.update(observation)` and before §3: with no sim, a field-less typed `cli_input` is OPERATOR (with a sim passed, the
  table's sim rows apply). It writes the origin only when the observation's `cli_input` is truthy. Without it, every
  embedder using `run_agent_loop` would regress to UNKNOWN.
- **Follow-up merges carry no origin.** The `environment.step` follow-up merges in both loops write a `cli_input`
  without a `cli_input_origin` (the coherence rule pops the old one), so a follow-up text reads UNKNOWN at §3
  (fail-closed).
- **§3 never binds (the sim exemption stays in ONE place).** `PerceptionAgent.propose_intent` has no handle on `sim`:
  its caller in `_run_agentic_loop_body` passes `(state, memory)`, and `MaximAgent.propose_intent` forwards only
  `**kwargs`. So `take_user_input`, which already binds the observation's `cli_input` by the table above, writes that
  origin into `state.data["cli_input_origin"]` (as `source.value`) **only as the binding of this tick's truthy
  observation `cli_input`**, never from another slot it took (`pending_cli_input`, `pending_voice_input`, the
  deferred slot): those reach memory through `publish_arrival(origin=)`, never through `cli_input_origin`. `propose_intent` reads it; a missing value is
  UNKNOWN. `cli_input_origin` travels as one set with `cli_input` and `cli_input_field`: popped together when an
  observation's `cli_input` key overwrites them (inside `RuntimeState.update`), and together at both consume sites. A vision or idle percept at §3
  passes UNKNOWN and, having no instruction text, adds nothing to `instruction_origins`.
- **The arrival percept (D-G).** The chain `loop_perception.take_user_input` → `_publish_arrival(entry, ...)` →
  `agents/maxim_agent.py::MaximAgent.publish_arrival` → `PerceptionAgent.publish_arrival(state, text, *, source)`
  copies `state.data`, sets `obs["cli_input"] = text` and calls `process_observation(obs)`. Re-deriving there is wrong:
  `cli_input_field` belongs to the tick's observation, not to the slot taken (`pending_voice_input`,
  `pending_cli_input`, the deferred slot), so a voice arrival on a tick with no observation `cli_input` read as
  "content" and bound OPERATOR, and that OPERATOR percept is the voice turn's memory record feeding `_cli_inputs`. So
  `publish_arrival` takes an `origin=` keyword (the entry's bound `InputSource`): **required** on Maxim's own
  `maxim_agent.py::MaximAgent.publish_arrival` (which passes it through to `self.perception.publish_arrival`) and
  `perception_agent.py::PerceptionAgent.publish_arrival` (which passes it to `process_observation(obs, origin=...)`),
  so a forgotten pass-through is a `TypeError`; optional on the `agents/base.py` default. The entry's origin survives
  a tick's wait: `loop_perception._entry` already stores `source.value` in the JSON deferred slot, so a voice entry
  taken a tick later still passes VOICE.
- **Embedder agents (applied by maxim-bc, flagged for objection).** `_publish_arrival` duck-types `publish_arrival` on
  `maxim.api` embedder agents, and a third-party agent written as `(state, text, *, source)` would raise on `origin=`.
  So `_publish_arrival` passes `origin=` only when the agent's `publish_arrival` accepts it: an `inspect.signature`
  check cached on the function object (`publish.__func__`, not `type(agent)`, so an instance-level override is not
  misread). `inspect.signature` raising `ValueError` or `TypeError` means it does not accept `origin`; only those two
  are caught, and logged (the swallow lint). An embedder agent that does not accept it carries no origins into `instruction_origins`,
  so what it contributes counts as UNKNOWN (fail-closed). The changelog fragment names the new optional `origin`
  keyword for embedders, and that a `MaximAgent` subclass overriding `publish_arrival` with the old signature and
  calling `super()` without `origin` now raises `TypeError`. Tests pin both paths.
- `agents/percept_factory.py::make_text_percept` takes `origin` as a **required keyword, with no default**. Its
  callers, each named:
  - `comms/gateway.py` and `comms/conversation.py` (both calls): **UNKNOWN**. Comms percepts (`comms:*`, including
    `comms:voice`) drive `ExecAgent` goals, and comms is never an operator (#1481).
  - `simulation/conversational_source.py::ConversationalSource` (both calls, in `inject_cli` and the transcript
    replay): SIM when the source is `clean_sim`, else UNKNOWN.
  - `simulation/minecraft.py::MinecraftPerceptSource.next_percept` (player chat): UNKNOWN.
  - `runtime/agent_loop.py` (the observation percept in `_run_agentic_loop_body`): the bound source of the input it
    wraps.
  - `runtime/agent_pool.py` (`npc_turn`): UNKNOWN (another agent's narrative).
  - `scripts/e4_text_widening_drift.py` (an experiment script, encoder drift only): passes `origin=InputSource.UNKNOWN`
    (the required keyword makes a missing one a `TypeError`).
- Test fakes, callers and assertions that change: `tests/unit/test_recall_memory_seams_1444.py` (its two fake agents
  accept `origin`; its direct `PerceptionAgent(bus).publish_arrival(...)` call passes one);
  `tests/unit/test_compressed_recall_1137.py` (its `process_observation({})` passes `origin=InputSource.UNKNOWN`);
  `tests/unit/test_sim_adapter_unflatten.py`: its assertions stay as they are, except the exact-key-set test adds
  `cli_input_field`.
- **Direct `Percept(` construction that bypasses the factory** gets `origin` too, defaulting to UNKNOWN on the
  dataclass: `simulation/scenario_source.py::_percept_from_dict` (which takes `hard_override` and `has_maxim_keyword`
  straight from YAML) → UNKNOWN; in `perception_agent.py`, `process_observation`'s own `Percept(` (text and
  transcript) takes the bound origin from the binding table above, and the vision builders `_on_captured_frame` and
  `process_captured_frame` carry no instruction text, so their origin never enters `instruction_origins` (below).

## Origin on the action (D-B)

- `LLMRequest` gains `origin: InputSource`: the **least-trusted** human input rendered as an instruction in the
  request: the triggering input, every held input (`loop_perception.DEFERRED_INPUT_SLOT` entries carry a source since
  #1185), and every `=== New Instructions ===` deferred input (`loop_submit._take_deferred_inputs`). Order:
  VOICE = UNKNOWN < SIM < OPERATOR. Inputs with no source today (the #1048 deferred `list[str]`) count as UNKNOWN
  until PR 2 carries theirs, so PR 1 fails closed there.
- Copied, never recomputed: `LLMRequest.origin` → `LLMProposal.origin` → `runtime/loop_types.py::ActionFollowup.origin`
  and `PendingConfirmation.origin` → the PLANNING `agents/autonomy.py::Proposal.origin`. A follow-up inherits its
  parent's (O4). SELF-only producers (substrate, drives, exploration) stamp SELF. Every field defaults to UNKNOWN.

**The agent fallback has no request (D-F).** It runs only when `ctrl.pending_proposal is None and not
has_pending_llm_input` (`agent_loop.py::_run_agentic_loop_body`), on `agent.propose_intent(state, memory)`.
- **No percept triggers a goal.** `agents/exec_agent.py::ExecAgent._on_percept` only calls `_trigger_proposal` (an
  event, on `Percept.has_maxim_keyword` or salience). A worker later runs `_propose_goal(ctx)` on a
  `agents/bus.py::StructuredContext`, into which several percepts may have folded.
- **Rule: `ProposedGoal.origin` is the least-trusted origin of everything `_build_llm_context` renders as an
  instruction**: `ctx.current_percept`, `ctx.detected_speech`, `ctx.cli_inputs[-3:]`, and the inbound
  `COMMS MESSAGES` (`exec_agent._comms_body(ctx.comms_messages)`, from `MemoryAgent._comms_messages`), which count as
  UNKNOWN. `StructuredContext` gains `instruction_origins`, filled where those fields are filled.
- **Counted vs framed (applied by maxim-bc under owner decision 2, flagged for the owner to object to).** Comms is
  rendered as an instruction and is never a turn (#1481), so it COUNTS. Framed history is labelled, not tainting:
  memories, outcomes, `ctx.working_notes`, `ctx.bio_enrichment_context` and the DN context (`dn_context`). This is a
  recorded residual, and `working_notes` is the sharp one: the agent writes it with `write_file`, so text a voice turn
  steered can persist into a later typed goal.
- **Origin storage, per entry.** `MemoryAgent._cli_inputs` is a `deque[str]`; it gains a parallel origin deque appended
  from `percept.origin` beside each `cli_input`. `detected_speech` (`MemoryAgent._extract_speech`, which also picks up
  cli text through `raw_transcript_text`) takes its origins per percept, not per field. `MaximAgent.record_cli_input`
  → `MemoryAgent.add_cli_input` has no callers in `src/` or `scripts/`; it gains the origin parameter anyway
  (UNKNOWN default) so a future caller cannot launder.
- **A percept with no instruction text** (vision, interoception, audio localization, idle) adds nothing to
  `instruction_origins`; otherwise every goal formed during a vision frame would gate.
  Chosen over "every percept since the last proposal" because it is the same rule as `LLMRequest.origin` (what the
  model was shown is what can steer it), and a percept folded in but not rendered cannot steer the goal.
- The hard-override goal (`ExecAgent._build_override_goal`, from `ctx.current_percept.hard_override`) takes
  `ctx.current_percept.origin`.
- **The intent copy** is in every agent whose intent the fallback reads:
  - `agents/goal_agent.py::GoalAgent.propose_intent`;
  - `agents/agentic_goal_agent.py::AgenticGoalAgent.propose_intent`, for each pending tool call including every
    follow-on call after `report_tool_result` (each tool call carries its goal's origin);
  - `agents/exec_agent.py::ExecAgent.propose_intent`: its executed intent (`{"proposed_goal": proposal, "goal": ...,
    "source": "exec_agent"}`) copies `intent["origin"] = proposal.origin`; its `startup` and `file_change` intents are
    SELF.
  - `agents/maxim_agent.py::MaximAgent.propose_intent` returns the goal agent's intent, and **falls back to
    `exec_result`** (`ExecAgent.propose_intent`'s) when the goal agent returns None. It forwards whichever it returns
    unchanged, so it is not itself a copy site.
- An intent with no `origin` counts as **UNKNOWN** (fail-closed), so an unported producer gates like voice.

## The verdict (D-A, S-B, S-E)

**Superseded by #1185:** v2's `verdict(action, *, confidence, source)`, `Allowed`/`Refused`/`NeedsConfirmation`, and
"`execute_and_learn(..., verdict: Allowed)` required". Main has one `ActionVerdict(kind, reason, satisfied_by, cause)`.

PR 1 adds a **required keyword `origin: InputSource`** to:
- `AutonomyController.action_verdict(action, confidence=None, *, origin)`;
- `AutonomyController.can_execute_action(action, confidence=None, *, origin)`;
- `AutonomyController.approved_action_denial(action, *, confidence, approver, origin)`.

Forgetting it is a `TypeError` at every caller. The new first step, `_voice_ceiling_verdict(action, origin)`, runs
right after `approval_blocker` and **before** `ALWAYS_ALLOWED_TOOLS` and the level:
- origin not VOICE/UNKNOWN: no opinion, and the existing checks run as today (a clean sim's input is already SIM);
- over the rate cap: `ActionVerdict(refuse, "voice rate cap")`;
- call effect within the ceiling (below): no opinion;
- otherwise: `ActionVerdict(confirm, "voice turn: <tool> above the voice ceiling", VOICE_CEILING_APPROVERS,
  cause=...)`, with `VOICE_CEILING_APPROVERS = frozenset({InputSource.OPERATOR})` defined member by member in
  `utils/input_source.py`, never derived from `HUMAN_APPROVERS` (S-B).

In `approved_action_denial`, the ceiling's confirm is checked against `approver` like the level's. A VOICE "yes"
refuses `needs_person`. `focus_interests` is no longer bypassed for voice origins by `ALWAYS_ALLOWED_TOOLS` (S-E).

**The call sites that take `origin`** (every dispatch path):

| Path | Call | Origin passed |
|---|---|---|
| Main | `runtime/loop_execute.py` (`autonomy_controller.action_verdict`) | `ctrl.pending_proposal.origin` |
| Parallel batch | `runtime/tool_dispatch.py::execute_parallel_actions` (`can_execute_action`) | the batch proposal's origin |
| Agent fallback (#1147) | `runtime/loop_execute.py::fallback_action_verdict` (`action_verdict`) | `intent["origin"]`, UNKNOWN when absent (D-F). A voice-gated verdict here is REFUSED, never parked (the fallback cannot ask a typed confirmation): a machine refusal, spoken, the goal agent's call closed as refused; a reflex's (ExecAgent's `default_focus` / `default_track` / startup / file-change intents) silently, a DEBUG line only (owner decisions on the 2026-12-06 review) |
| Confirmation | `runtime/loop_controller.py::LoopController.handle_confirmation` (`approved_action_denial`) | `PendingConfirmation.origin` |
| Plan approval | `LoopController._run_approved_plan` → `runtime/loop_planning.py::execute_approved_plan` | the plan proposal's origin |
| PLANNING drain | `loop_planning.drain_approved` → `execute_approved_plan` | `Proposal.origin` |

**The overwrite retry is unreachable under voice origin.** `tool_dispatch._retry_write_file_overwrite` holds no
controller and runs only when `not human_involved` (`execute_and_learn`'s auto-recover). A voice-origin `write_file`
is above the ceiling, so it always parks first, and its typed confirmation makes `human_involved` true. So no row, no
keyword, and `execute_and_learn` stays untouched; a test pins that a voice-origin `write_file` never reaches the retry.

**Out of scope, with the reason:**
- `runtime/prefetch.py::_execute_cached`: read-only tools only, never an effect above READ.
- `advisor/_session.py::AdvisorSession` (the atonia observer's dispatch): a sealed executor that can run only the pinned
  `ProposeActionTool` under an `Effect.READ` ceiling, with no autonomy controller and no voice input.
- `loop_perception.auto_sense` (`Executor.check`): sensor reads only.

S-F: the parallel batch keeps main's per-action rejection (it refuses the gated action and runs the rest); v2's
whole-batch pre-check is dropped as new behaviour nobody asked for.

## The voice ceiling and the motion subset (O1)

- The rule: `exceeds(call_effect, VOICE_CEILING)` with `VOICE_CEILING = READ | SELF_SCOPE | ACTUATE`, where an
  `ACTUATE` call passes only if its tool declares `bounded_actuation: ClassVar[bool] = True`, recorded at class
  creation like `effect` (`tools/base.py::_EFFECT_RECORD`). An undeclared tool is `ALL`.
- **The tool resolver.** `AutonomyController` holds no tool registry today. PR 1 adds a **required** constructor
  argument `tool_resolver: ToolResolver`, built from the run's `tools/registry.py::ToolRegistry`, never from an
  executor (several controllers are built before their executor). `Executor.resolve_tool_name`'s alias logic moves
  into one shared helper in `tools/registry.py` that both the executor and the resolver call, so there is no second
  copy of `TOOL_ALIASES` handling. The resolver answers `call_effect(tool_name, params)` (alias, then `effect_for(params)`
  once `respond` defines it, else `effect_of`) and `bounded_actuation(tool_name)`. Unresolved: `Effect.ALL`, False.
  It types against `find()` (None for an unknown name), never `get()`: `simulation/tools.py::SimToolRegistry.get`
  returns the `_FallbackRedirectTool` decoy for an unknown name. It reads the registry live at each verdict, because
  sim tools are leased onto the registry after the controller is built.
- Where no registry exists at construction, the argument is still required and is the explicit
  `UNBOUND_TOOL_RESOLVER` sentinel, which answers `Effect.ALL` / False for every tool (fail-closed, pinned by a test).
  There is no later setter: a forgotten setter would skip the check.

| Site | Registry at construction | Resolver |
|---|---|---|
| `api.py` (`autonomy = AutonomyController(`) | yes: `tool_registry` (`build_tool_registry`) | from it |
| `cli.py` (agentic setup) | yes: `registry` (`build_tool_registry`, earlier in the same block) | from it |
| `console/handle.py::talk_autonomy(registry)` | its argument, which may be None (it tolerates `registry=None`) | from it; `UNBOUND_TOOL_RESOLVER` when None |
| `embodied_runtime/agentic_runtime.py` | yes: `registry` (in scope; `always_active_sem_tools(registry)`) | from it |
| `runtime/loop_setup.py` (default controller) | the passed `executor.registry` when an executor is passed (only `_prepare_executor`'s wrap comes after; #1412 order kept); `executor` may be None | from it; `UNBOUND_TOOL_RESOLVER` when None |
| `simulation/minecraft_harness.py::_harness_autonomy_controller()` | no argument today; its caller holds `aut.executor` | gains a `registry` parameter, passed `aut.executor.registry` |
| `simulation/orchestrator.py` (`aut_autonomy`) | yes: `aut_registry` built above it; the executor comes after | from `aut_registry` |
| `simulation/orchestrator.py` (`orch_autonomy`) | yes: `orch_registry` | from it |
| `simulation/tools.py` (`sub_autonomy`) | yes: `sub_registry` built above it; `sub_executor` comes after | from `sub_registry` |

The sentinel is used by `talk_autonomy(None)`, the `loop_setup` default with no executor, embedders and tests.
- Declares `bounded_actuation`: `MoveTool`, `TrackTargetTool`, `FocusOnSoundTool`, `NoveltyTrackTool` in
  `tools/reachy.py`, and speech. `tools/reachy_stubs.py::create_stub_tool` builds its stub classes in a factory, so it
  gains a `bounded_actuation: bool = False` parameter set in the class body; the stub registry passes True for the
  same four (and `NoOpNoveltyTrackTool` declares it). `respond` gains `effect_for(params)` returning `READ | ACTUATE`
  when the reply would not be saved to a file: `output_type == "cli"`, or `"auto"` when `ResponseOutput.is_simple`
  (the predicate `output_response` routes by) says it is simple (review folds). Not declared: `FocusInterestsTool` (Q1), `use`, `MaximCommandTool`.
- Motion stays clamped by `ReachyMiniController.goto_target` either way.

## No typed channel (O2, decision 4)

- `loop_state.no_person_to_ask()` means only "interactive mode is off". PR 1 adds `typed_channel_attached()`: an
  attached interactive stdin (a TTY) or display. Under the gate, a ceiling confirm with no typed channel is refused at
  once with `book_refusal(..., outcome="refused_no_operator_channel")` and the refusal is spoken through the same
  speech path a reply uses. It is never parked and never answered by the loop's auto-yes.
- With a typed channel, the action parks, the robot says it needs a typed confirmation, and only an OPERATOR answer
  (`handle_confirmation(answer_source=...)`, already required by #1185) satisfies it.

## Every input the gate consults, and how each could lie

| Input | How it could lie | Answer |
|---|---|---|
| The slot an input arrived in | A voice line in the operator slot (today's bug) | VOICE binding in `take_user_input`; a test per slot |
| The wake word | Substring match, a TV | A miss means no turn; a hit is VOICE, never more |
| A held or deferred input | Voice text riding an operator's turn (D-B) | Origin is the least-trusted rendered instruction; sourceless counts as UNKNOWN |
| `LLMProposal.origin` / follow-up / pending / `Proposal` | Not copied, or recomputed from a stale slot | Copied at construction; required keyword at each verdict; the dataclasses default to UNKNOWN |
| The confirmer (`answer_source`, `approver`) | A room-mic "yes", the loop's yes (D1) | `VOICE_CEILING_APPROVERS = {OPERATOR}`; LOOP and VOICE are in no approver set for it |
| The sim exemption | `sim_mode` set with a live mic or robot (D-C); an `isinstance` that never matches (D-E) | `clean_sim` stamped only by `SimulationBridge.__init__` and the orchestrator's `_narrator_source` on their sources, AND no embodiment, read once at setup; a mic binds VOICE by slot; granted only in the binding |
| `cli_input_field` / `cli_input_origin` | Stale after an idle tick; a mid-tick follow-up text inheriting an old origin | One set with `cli_input`, kept coherent in `RuntimeState.update` for all five merges (a `cli_input` key of any value replaces or pops the pair); popped again at both consume sites; never a blanket per-tick clear (#1414); a follow-up text is origin-less → UNKNOWN |
| A percept's origin | `make_text_percept` defaulting to trusted; `comms:voice` driving a goal; §3 re-binding without `sim` | Required keyword, no default; comms → UNKNOWN; `process_observation` takes a required origin and never binds; §3 reads `cli_input_origin` (missing → UNKNOWN) |
| A sim observation's field | A transcript merged into `cli_input` (D-E c) | `cli_input_field` carried from `next_observation`; `transcript_chunk` → VOICE |
| A non-clean sim's `cli_input` | Narrator, `--sim` scenario or game chat read as SIM or OPERATOR (D-E b) | UNKNOWN |
| The fallback intent's origin | No request on that path; several percepts fold into one context (D-F) | Least-trusted rendered instruction in `StructuredContext`; override → `current_percept.origin`; absent → UNKNOWN |
| The tool resolver | Absent; built before the executor; a forgotten setter | Required, from the `ToolRegistry`; `UNBOUND_TOOL_RESOLVER` answers ALL; no setter |
| The typed channel | Interactive mode left on, headless | An attached TTY or display, not the mode flag |
| The cli-log file | Anyone who can write it is the operator | Accepted (decision 4); pinned against the agent's file tools and comms |
| The call's effect | Under-declaration; `respond` writing a file | The atonia gate's declaration; `effect_for` only narrows |
| `bounded_actuation` | A multi-step tool declares it | Recorded at class creation; a test pins the declared set |
| The tool name | An alias | Resolved through the executor's alias resolver first |
| The rate cap's state | A clock jump; follow-ups not counted; a refused confirm counted; `0` as unlimited; a restart | Monotonic clock; booked at dispatch only, follow-ups included; `min_val=1`; reset on restart is a recorded residual |
| The level / `ALWAYS_ALLOWED_TOOLS` | Allow before the source is read (D-A) | The ceiling runs first |

## Touch-rule plan (pinned functions)

- `agent_loop.py::_run_agentic_loop_body` (pinned 902 lines): the agent fallback's intent → action → `can_execute_action`
  block moves out into `loop_execute.fallback_action_verdict(intent, *, autonomy_controller)`, which reads
  `intent.get("origin", UNKNOWN)` and carries the new keyword. The `source_type = "voice" if ...` line stays a label.
  Net: the body shrinks by more than the lines touched.
- `tool_dispatch.py::execute_and_learn` (pinned 304): **not touched** (the overwrite retry is unreachable under voice
  origin, above).
- `execute_parallel_actions` (186 lines, unpinned): a keyword only.

## Tests (owed with the build)

Real-loop tests:
- a voice turn proposing `write_file` parks; a typed "yes" runs it; a voice "yes" and the loop's yes refuse
  `needs_person`; it never reaches `_retry_write_file_overwrite`;
- a voice-proposed plan approved by voice runs no gated step at AUTONOMOUS;
- a typed turn that renders a held voice input is VOICE-origin (D-B);
- a voice `move` runs; `use`, `maxim_command` and `focus_interests` park;
- a wake-word percept's `ExecAgent` goal for `maxim_command` (via `_build_override_goal`) parks, or refuses when no
  typed channel is attached (D-F);
- a `comms:voice` percept's goal is UNKNOWN-origin and gated; an inbound comms message rendered into a typed turn's
  context makes its goal UNKNOWN;
- a typed OPERATOR hard-override goal from `ExecAgent` RUNS through `MaximAgent`'s `exec_result` fallback (so the
  copy's deletion probe fails: without the copy it is UNKNOWN and parks);
- a goal formed during a vision frame with a typed instruction is OPERATOR, not UNKNOWN;
- a voice arrival on a tick with no observation `cli_input` yields a goal that parks (D-G);
- in a clean sim, a transcript `cli_input` that waits (a proposal pending) keeps `cli_input_field ==
  "transcript_chunk"` across idle ticks, so it never re-reads as SIM;
- a non-addressed `cli_input` on a tick with a pending proposal is still published at §3 on a later tick (#1414; idle
  ticks only, no observation key in between);
- a None `cli_input` merge clears `cli_input_field` and `cli_input_origin` with it;
- a follow-up merge carrying a forged `cli_input_origin: "operator"` reads UNKNOWN at §3;
- a follow-up `{"cli_input_origin": "operator"}` with NO `cli_input` key, while a VOICE text waits, leaves the waiting
  text's origin VOICE (the seam drops the key even without a `cli_input`);
- only `take_user_input` and `run_agent_loop` write `cli_input_origin` (a grep-backed test over `src/`);
- an OPERATOR `pending_cli_input` taken on a tick with no observation key, while a VOICE transcript waits in
  `state.data`, leaves §3 reading the transcript's origin (or UNKNOWN), never OPERATOR;
- a follow-up text merged mid-tick by `environment.step` carries no stale `cli_input_origin`;
- `run_agent_loop` with a typed `cli_input` and no sim binds OPERATOR, and its goal runs;
- an embedder agent with `publish_arrival(state, text, *, source)` is called without `origin=` and its contribution
  counts as UNKNOWN; `MaximAgent` without the pass-through raises `TypeError`;
- only `SimulationBridge.__init__` and the orchestrator's `_narrator_source` set `clean_sim` (a grep-backed test over
  `src/`); the narrator binds SIM and its effectful tool runs, and fails with the stamp removed;
- `UNBOUND_TOOL_RESOLVER` answers `Effect.ALL` for every tool;
- the 7th voice action in a minute refuses "voice rate cap", follow-ups counted; a parked-then-refused confirm is not
  counted;
- headless: refused at once, booked `refused_no_operator_channel`, and spoken;
- interactive mode on with no TTY refuses at once (not parked);
- a sim whose source is not `clean_sim` binds its narrator to UNKNOWN and is gated; a `SimulationBridge` run with no
  embodiment and no mic is not; a SIM answer in a sim with a mic attached is refused;
- an unresolvable tool name is `Effect.ALL` under voice origin;
- the agent's file tools cannot write the cli-log path; no comms producer writes the CLI slot.

Deletion probes (each must fail a test above):
- the VOICE binding in `take_user_input`; the UNKNOWN binding for a non-clean sim; `cli_input_field`;
- `_voice_ceiling_verdict`, and its placement before `ALWAYS_ALLOWED_TOOLS`;
- `VOICE_CEILING_APPROVERS` (swap in `HUMAN_APPROVERS`: the SIM-answer-with-a-mic test fails);
- the least-trusted origin (use the trigger only);
- the origin copy into `ActionFollowup` and into `PendingConfirmation`;
- the agent-fallback origin (drop `intent["origin"]` → must still gate, as UNKNOWN; drop the UNKNOWN default → fails);
- the goal rule: a voice percept, then a typed percept, then ONE goal → gated (fails if the goal takes only the
  latest percept's origin);
- `make_text_percept`'s required origin (give it a trusted default → the comms test fails);
- the arrival origin (drop `origin=` from `publish_arrival`, re-deriving it → the voice-arrival test fails);
- `cli_input_origin` (have §3 re-derive instead of reading it → a waiting voice-transcript input in a non-clean sim
  binds SIM/OPERATOR and its goal runs: the test that it parks fails);
- `process_observation`'s required origin (restore an `origin=None` re-derivation → an embedder-call test with a
  fieldless `cli_input` outside a sim binds OPERATOR and fails);
- the coherence rule for a None `cli_input` (pop only on a truthy one → the None-clears-all-three test fails);
- the seam's drop of an incoming `cli_input_origin` (accept it → the forged-origin follow-up test fails; accept it when
  no `cli_input` key comes with it → the waiting-VOICE relabel test fails);
- `process_observation` reading `obs["cli_input_field"]` (`publish_arrival` copies `state.data`, stored field included,
  into `obs`; make `process_observation` bind from that field → the voice-arrival test fails);
- `take_user_input` writing `cli_input_origin` only for the observation's text (write the taken slot's origin → the
  waiting-transcript test reads OPERATOR and fails);
- `RuntimeState.update`'s pop on a new `cli_input` (remove it → a follow-up text merged mid-tick by
  `environment.step` inherits the old `cli_input_origin`, and its test fails);
- the field pop when an observation's `cli_input` overwrites (remove it → a new text inherits the old field, and the
  waiting-transcript test fails); the field pop at the two consume sites (remove it → a later text inherits it);
- the `ExecAgent.propose_intent` copy (remove it → the typed override test parks);
- comms in `instruction_origins` (drop it → the comms-in-context test fails);
- `clean_sim` (stamp it on every source); the narrator's stamp (remove it: the narrator tests refuse);
- `typed_channel_attached` (use `no_person_to_ask`: the no-TTY test fails);
- the resolver's ALL fallback; `bounded_actuation`; the rate cap.

## Residuals (recorded, not fixed by PR 1)

- **A None `cli_input` erases an input waiting under #1414** (the sim adapter's non-text percepts and live
  `ReachyEnv.observe` both send `cli_input: None`): a pre-existing, separate root cause, filed separately as #1928. Two
  attempted side fixes here (a falsy-key drop) regressed the robot path's memory and `run_agent_loop` embedders.
- Conversation history does not taint origin (decision 2).
- The rate cap resets on restart.
- The cli-log file is trusted as the operator (decision 4).
- A voice "yes" to the timeout-retry prompt retries: harmless (a retry of an already-allowed action).
- Framed history does not taint: memories, outcomes, `working_notes` (agent-writable through `write_file`, so a
  voice-steered note persists into later typed goals), `bio_enrichment_context`, the DN context.
- `simulation/composite_source.py::CompositePerceptSource` does not forward `clean_sim`, so a `MAXIM_SIM_AUDIO_ORIENT`
  run, or an orchestrator worker with an `entity_ref` body, is gated like voice (fail-closed). *(Binding fixed in #1944 PR A:
  the composite reports `clean_sim` when every non-ambient child carries it, so its words bind SIM. It is never
  approval-exempt, by owner rule 2026-12-11: a run with `MAXIM_SIM_AUDIO_ORIENT` on is not clean.)*
- A clean sim's narrator is an LLM reading the AUT's output, so content the AUT injects can reach SIM trust
  (pre-existing; SIM confirms nothing above the voice ceiling only when a mic is attached). Since the 2026-12-06
  decision this covers the sim orchestrator's own narrator loop too: its SIM inputs include the AUT's replies it
  reads, so AUT-injected text can steer a narrator tool above the voice ceiling without a typed confirmation.
- A non-clean sim (the CLI `--sim` scenario, minecraft) gates its narrator's effectful actions like voice; a sim
  author who needs them runs under a `SimulationBridge` or confirms by typing.
- Sourceless deferred inputs read as UNKNOWN until PR 2 carries their source, so a typed `=== New Instructions ===`
  input gates like voice until then (fail-closed).
- Phrase-spec actions (`embodied_runtime/input_handlers.py::_handle_phrase_text` → `_run_action_spec`): a spoken
  phrase that matches an operator-configured spec runs its action with no autonomy check at all. Operator-configured,
  it predates this PR and is out of its scope.
- Not in scope: speaker verification; the wake-word forwarding itself; comms text (never a turn, #1481).

Ledger: none (no experiment row reads confirmation).

## Design rounds

- **v1 → v2:** D1 (the loop's yes is not a confirmation), D2 (plan and drain paths), D3 (a typed verdict with
  `satisfied_by`), S1–S7.
- **v2 → v3 (after #1185 merged):** v2's API did not exist; voice bound to OPERATOR; always-allowed and AUTONOMOUS
  bypass `satisfied_by` (D-A); multi-input laundering (D-B); `sim_mode` grants SIM (D-C); S-A–S-F.
- **v3 → v4:** the `SimulationBridge` `isinstance` never matches and non-clean sim input bound OPERATOR (D-E); the agent
  fallback has no request (D-F); no resolver in the controller; the overwrite retry is unreachable; rate-cap config.
- **v4 → v5:** no percept triggers a goal, so goal origin is the least-trusted rendered instruction (D-F); the resolver
  is built from the registry, not the executor, with a fail-closed sentinel; percept stamping in `process_observation`
  and `make_text_percept`; stale `cli_input_field`; `audio_attached` dropped.
- **v5 → v6:** no DO-NOT-BUILD; `ExecAgent.propose_intent` is a copy site (`MaximAgent` falls back to it), with a
  typed-override-runs probe; comms counts as UNKNOWN while framed history does not (maxim-bc under decision 2);
  checklist: every percept builder, per-entry origin storage, the field's update ordering (now inside the
  `RuntimeState.update` seam, v11/v12), `find()` on
  `SimToolRegistry`, and the sentinel sites.
- **v6 → v7:** the arrival percept re-derived its origin from the tick's observation, binding a voice arrival
  OPERATOR (D-G): `publish_arrival(origin=)` required; no per-tick `cli_input` clear existed, so `cli_input` and
  `cli_input_field` are popped together; `e4_text_widening_drift.py` added to the caller list.
- **v7 → v8:** a blanket per-tick `cli_input` pop would regress #1414, so `cli_input_field` is popped only when an
  observation's `cli_input` overwrites it and at the two consume sites; `publish_arrival(origin=)` is required on
  Maxim's agents and passed to embedders only when their signature accepts it (else UNKNOWN); test fakes listed.
- **v8 → v9:** `process_observation` takes a required origin (the public method re-derived, the D-G hole); the sim
  adapter's None `cli_input` erased a #1414-waiting input (falsy keys dropped: **superseded by v12**, scoped out to
  #1928); key-presence field pop,
  `__func__`-cached signature check, the subclass `TypeError` in the fragment, a stale probe line removed.
- **v9 → v10:** §3 had no `sim` handle to bind with, so `take_user_input` stores the bound origin as
  `cli_input_origin`, travelling with `cli_input`/`cli_input_field` (missing → UNKNOWN); two stale table rows fixed;
  three test files' fakes and assertions listed.
- **v10 → v11:** the overwrite pop sat at one of five `state.update` merges and live mode still erased a waiting input,
  so both rules move into `RuntimeState.update` (the adapter filter is dropped); the public `run_agent_loop` binds and
  writes `cli_input_origin` itself.
- **v11 → v12:** divergence: the falsy drop (a #1414 side fix) produced new regressions twice; scoped out to its own issue,
  #1928. `RuntimeState.update` keeps only the coherence rule (a `cli_input` key of any value moves the field and origin
  with it); `run_agent_loop` binds only a truthy `cli_input`; follow-up texts are origin-less → UNKNOWN.
- **v12 → v13:** the seam accepted a carried `cli_input_origin` from unfiltered merges (fails open): it now always drops
  it, and only the binders write it after the merge; `take_user_input` writes it only for the tick's observation text;
  NITs (`run_agent_loop` no longer listed out of scope, superseded v8 → v9 entry, wording).
- **v13:** stop rule met.
- **Build amendment (2026-12-06):** the orchestrator's narrator source is stamped clean (owner decision, above); the
  gate's refusal wording names the real origin ("a voice turn" for VOICE, "an unverified request" for UNKNOWN).
- **Review folds (2026-12-06, three-lens review of d0686ee7..f986c558):** the clean-sim predicate tests HARDWARE
  (`loop_setup.hardware_attached`: a live robot handle in the tools, or a modulator backend on the body), not any
  embodiment, so a virtual SEM body stays clean (Executor 1, the blocker); `respond` narrows exactly as
  `ResponseOutput.output_response` routes (`"cli"`, or `"auto"` with a simple reply by its own `is_simple`; E2); the agent fallback refuses a voice-gated action instead of parking it, and a reflex's
  silently (E3-E5, owner decisions); the rate cap's and the parallel batch's voice refusals are machine refusals,
  spoken, with no NAc negative (E7); `run_agent_loop` records the bound origin (E8); `percept_has_instruction` counts
  `content` only for text instruction percepts (E6); the resolver and `VOICE_CEILING` move to `runtime/tool_policy.py`
  (A1); `voice_max_actions_per_minute` is a required keyword (A5); `RuntimeState.load_json` restores no origin (W3);
  a transcript field binds VOICE before the non-sim branch (W4); docs, DECISIONS, the changelog and the briefs
  follow. Architecture 7 (the parallel origin lists) is kept: they fail closed.
- **Delta round 1 (2026-12-06, the delta review of the review folds):** `loop_setup.hardware_attached` reads declared
  surfaces, never private names (a naming miss failed open): `Tool.holds_hardware` (True on every `tools/reachy.py`
  tool; a census test pins every tool class taking a `maxim`/`robot`/`reachy` handle) and
  `SpecModulator.has_backend`. `loop_state.speak_gate_message` calls the `respond` tool's own `run()`, not
  `executor.execute`, so a gate message books no positive NAc `respond` outcome and no sim `ActionRecord`
  (silent-wrong measurement). A parallel batch speaks the rate cap's own refusal (`refusal_message(...,
  refused_voice_rate_cap, ...)`) apart from the ceiling's; the cap still rides `ToolErrorKind.POLICY_CEILING` (no
  gate kind of its own exists; it is in `GATE_REFUSAL_KINDS`, so no NAc). §4 refuses a rate-capped voice action
  BEFORE the plan gate (`loop_execute.refuse_voice_up_front`), so a voice plan over the cap is never parked or
  auto-approved. `RuntimeState.load_json` also drops `pending_loop_reply_source`. `percept_has_instruction` is
  fail-closed: only the known reading channels are excluded, so a percept with no modality, and a DM scene's
  exposition, count (as UNKNOWN). The orch/AUT equivalence test picks the AUT's call by its `sim.aut` thread, not by
  arguments the narrator's call shares. `ResponseOutput.is_simple` is public. `approved_action_denial` applies the
  rate cap to an operator-CONFIRMED voice action too (owner decision 2026-12-06, the rate cap, above).
