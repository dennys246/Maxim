# #1729 (#1519 part b): a voice-origin action needs typed confirmation above the voice ceiling (approach note)

> Gate approach note, written before any code (CLAUDE.md "Faster without lowering the bar" (1)).
>
> - **Status: v4 (2026-12-06). Not built. A delta design pass on v4 is owed before code.**
>   - v1's pass: D1–D3 and S1–S7, folded into v2. The delta pass on v2 against main 650a4bc1 (after #1185) found
>     D-A, D-B, D-C and S-A–S-F, folded into v3. The delta pass on v3 (cc162208) found two fail-open holes, the SIM
>     binding (D-E) and the agent fallback's origin (D-F), plus SHOULD-FIXes on the tool resolver, the overwrite
>     retry, the probes, the rate cap and the stubs. They are folded below.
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
  `SimulationBridge.__init__` stamps `True` on the source it builds, and only there. Other sources
  (`simulation/minecraft.py::MinecraftPerceptSource`, a console run's source) stay False.
- Setup reads it once: `clean_sim = getattr(percept_source, "clean_sim", False) is True and embodiment is None and
  not audio_attached`, where `audio_attached` is the concrete fact that a microphone thread feeds
  `pending_voice_input` / transcript records into the loop (the embodied runtime's audio input running), not a mode
  string. It rides the `SimulationAdapter` as `sim.clean_sim`.

**Field provenance (D-E c).** `SimulationAdapter.next_observation` merges `cli_input`, else `transcript_chunk`, else
`content` into the observation's `cli_input`. It adds `cli_input_field: "cli_input" | "transcript_chunk" | "content"`
to the observation, so "VOICE when it came from a transcript" is computed, not guessed.

**The bindings in `take_user_input`:**

| Slot | Today | PR 1 |
|---|---|---|
| `pending_voice_input` | OPERATOR, `voice=True` | **VOICE** (its first producer) |
| observation `cli_input`, sim mode, `sim.clean_sim` | SIM | SIM, unless `cli_input_field == "transcript_chunk"` (then VOICE) |
| observation `cli_input`, sim mode, not clean (D-E b) | SIM | **UNKNOWN**: the narrator, the CLI `--sim` scenario, minecraft player chat (`MinecraftPerceptSource`); `transcript_chunk` → VOICE. Never OPERATOR |
| observation `cli_input`, not sim | OPERATOR | unchanged: the cli-log tail (`environment/reachy_env.py`, the run's `cli/cli_input_<run>.jsonl` written by `embodied_runtime/media_loop.py`) is an operator channel (decision 4) |
| `pending_cli_input` | OPERATOR | unchanged (the stdin reader `input_handlers._handle_cli_text`, the `api.py` run goal, the robot mailbox) |
| loop reply, tool follow-up | LOOP, SELF | unchanged |

- **The sim exemption is granted in ONE place, this binding.** `_voice_ceiling_verdict` sees only the origin; it never
  re-reads `clean_sim`.
- A wake-word miss means no turn at all, which is safe. The same text arriving on another channel is never promoted:
  only the slot (and, for a sim, the field) decides, never the wording.
- **S-A, operator producers.** Every OPERATOR producer is listed above. Tests pin that the agent's file tools cannot
  write the cli-log path, and that no comms producer writes `pending_cli_input` or that file (#1481).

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
has_pending_llm_input` (`agent_loop.py::_run_agentic_loop_body`), on `agent.propose_intent(state, memory)`. Its intents
come from `agents/agentic_goal_agent.py::AgenticGoalAgent` and `agents/exec_agent.py::ExecAgent` goals.
`ExecAgent._on_percept` fires a proposal on `Percept.has_maxim_keyword` (the wake word), and
`ExecAgent._build_override_goal` builds a `maxim_command` goal from `Percept.hard_override`.
- Origin is carried **Percept → `ProposedGoal` → its tool call → the intent dict**: `Percept` gains `origin`
  (stamped where the percept is built from a slot, by the same table above), `agents/bus.py::ProposedGoal` gains
  `origin` copied from the percept that triggered it, and `propose_intent` copies it into `intent["origin"]`.
- An intent with no stamp counts as **UNKNOWN** (fail-closed), so an unported goal producer gates like voice.
- Conversation history is labelled (PR 2), not tainting: a voice turn last minute does not gate this typed turn.
  That is a recorded residual (decision 2).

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
| Agent fallback (#1147) | `runtime/agent_loop.py::_run_agentic_loop_body` (`can_execute_action`) | `intent["origin"]`, UNKNOWN when absent (D-F) |
| Confirmation | `runtime/loop_controller.py::LoopController.handle_confirmation` (`approved_action_denial`) | `PendingConfirmation.origin` |
| Plan approval | `LoopController._run_approved_plan` → `runtime/loop_planning.py::execute_approved_plan` | the plan proposal's origin |
| PLANNING drain | `loop_planning.drain_approved` → `execute_approved_plan` | `Proposal.origin` |

**The overwrite retry is unreachable under voice origin.** `tool_dispatch._retry_write_file_overwrite` holds no
controller and runs only when `not human_involved` (`execute_and_learn`'s auto-recover). A voice-origin `write_file`
is above the ceiling, so it always parks first, and its typed confirmation makes `human_involved` true. So no row, no
keyword, and `execute_and_learn` stays untouched; a test pins that a voice-origin `write_file` never reaches the retry.

**Out of scope, with the reason:**
- `agent_loop.py::run_agent_loop` (the non-agentic loop): it takes no voice input and no wake-word percept.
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
- **The tool resolver.** `AutonomyController` holds no tool registry today (none of its nine constructors passes one:
  `api.py`, `cli.py`, `console/handle.py`, `embodied_runtime/agentic_runtime.py`, `runtime/loop_setup.py`,
  `simulation/minecraft_harness.py`, `simulation/orchestrator.py` twice, `simulation/tools.py`). PR 1 adds a
  **required** constructor argument `tool_resolver: ToolResolver`, a small protocol with `call_effect(tool_name,
  params) -> Effect` (via `Executor.resolve_tool_name`, then `effect_for(params)` when the tool defines it, else
  `effect_of`) and `bounded_actuation(tool_name) -> bool`. A resolver that cannot find the tool returns `Effect.ALL`
  and False: the gate never skips. Every constructor passes one built from its executor.
- Declares `bounded_actuation`: `MoveTool`, `TrackTargetTool`, `FocusOnSoundTool`, `NoveltyTrackTool` in
  `tools/reachy.py`, and speech. `tools/reachy_stubs.py::create_stub_tool` builds its stub classes in a factory, so it
  gains a `bounded_actuation: bool = False` parameter set in the class body; the stub registry passes True for the
  same four (and `NoOpNoveltyTrackTool` declares it). `respond` gains `effect_for(params)` returning `READ | ACTUATE`
  unless `output_type="file"`. Not declared: `FocusInterestsTool` (Q1), `use`, `MaximCommandTool`.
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
| The sim exemption | `sim_mode` set with a live mic or robot (D-C); an `isinstance` that never matches (D-E) | `clean_sim` stamped only by `SimulationBridge.__init__` on its source, AND no embodiment, AND no audio input, read once at setup; granted only in the binding |
| A sim observation's field | A transcript merged into `cli_input` (D-E c) | `cli_input_field` carried from `next_observation`; `transcript_chunk` → VOICE |
| A non-clean sim's `cli_input` | Narrator, `--sim` scenario or game chat read as SIM or OPERATOR (D-E b) | UNKNOWN |
| The fallback intent's origin | No request on that path (D-F) | Percept → `ProposedGoal` → intent; absent → UNKNOWN |
| The tool resolver | Absent, or a name it cannot resolve | A required constructor argument; unresolved → `Effect.ALL`, not bounded |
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
- `clean_sim` (stamp it on every source);
- `typed_channel_attached` (use `no_person_to_ask`: the no-TTY test fails);
- the resolver's ALL fallback; `bounded_actuation`; the rate cap.

## Residuals (recorded, not fixed by PR 1)

- Conversation history does not taint origin (decision 2).
- The rate cap resets on restart.
- The cli-log file is trusted as the operator (decision 4).
- A voice "yes" to the timeout-retry prompt retries: harmless (a retry of an already-allowed action).
- A non-clean sim (the CLI `--sim` scenario, minecraft) gates its narrator's effectful actions like voice; a sim
  author who needs them runs under a `SimulationBridge` or confirms by typing.
- Sourceless deferred inputs read as UNKNOWN until PR 2 carries their source, so a typed `=== New Instructions ===`
  input gates like voice until then (fail-closed).
- Phrase-spec actions (`input_handlers._run_action_spec`) are operator-configured and out of scope.
- Not in scope: speaker verification; the wake-word forwarding itself; comms text (never a turn, #1481).

Ledger: none (no experiment row reads confirmation).
