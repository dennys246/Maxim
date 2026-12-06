# #1729 (#1519 part b): a voice-origin action needs typed confirmation above the voice ceiling (approach note)

> Gate approach note, written before any code (CLAUDE.md "Faster without lowering the bar" (1)).
>
> - **Status: v3 (2026-12-06). Not built. A short delta design pass on v3 is owed before code.**
>   - v1's pass: D1–D3 and S1–S7, folded into v2. The delta pass on v2 against main 650a4bc1 (after #1185) found
>     three new DO-NOT-BUILDs (D-A, D-B, D-C) and six SHOULD-FIXes (S-A–S-F). They are folded below.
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
controller on a monotonic clock, is booked at dispatch, and resets on restart. Config key `voice.max_actions_per_minute`
(env `MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE`, following `proxy.rate_limit_rpm`'s pattern in
`runtime/config_loader.py::SETTABLE_FIELDS`), with its conftest scrub. It sits on top of
`SafetyConstraints.max_actions_per_minute`.

## Binding the source (D-C, S-A, S-D)

**Superseded by #1185:** v2's `Source` enum in `memory/text.py` and binding from `provenance_of(observation.source)`.
Main has `utils/input_source.py::InputSource` (OPERATOR, VOICE, SIM, LOOP, SELF, UNKNOWN) and binds by slot in
`take_user_input`. PR 1 keeps slot binding and changes three bindings there:

| Slot | Today | PR 1 |
|---|---|---|
| `pending_voice_input` | OPERATOR, `voice=True` | **VOICE** (its first producer) |
| observation `cli_input`, sim mode | SIM (granted by the adapter's `sim_mode` flag) | SIM **only** when the run's bridge is a `simulation/bridge.py::SimulationBridge` with no embodiment and no audio input (computed once at setup from what is attached, never from a mode string); otherwise VOICE when it came from a transcript, else OPERATOR |
| observation `cli_input`, not sim | OPERATOR | unchanged: the cli-log tail (`environment/reachy_env.py`, the run's `cli/cli_input_<run>.jsonl` written by `embodied_runtime/media_loop.py`) is an operator channel (decision 4) |
| `pending_cli_input` | OPERATOR | unchanged (the stdin reader `input_handlers._handle_cli_text`, the `api.py` run goal, the robot mailbox) |
| loop reply, tool follow-up | LOOP, SELF | unchanged |

- A wake-word miss means no turn at all, which is safe. The same text arriving on another channel is never promoted:
  only the slot it arrived in decides, never its wording.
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
  parent's (O4). SELF-only producers (substrate, drives, exploration) stamp SELF.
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
- origin not VOICE/UNKNOWN, or a clean-bridge sim: no opinion, and the existing checks run as today;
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
| Agent fallback (#1147) | `runtime/agent_loop.py::_run_agentic_loop_body` (`can_execute_action`) | the request's origin |
| Confirmation | `runtime/loop_controller.py::LoopController.handle_confirmation` (`approved_action_denial`) | `PendingConfirmation.origin` |
| Plan approval | `LoopController._run_approved_plan` → `runtime/loop_planning.py::execute_approved_plan` | the plan proposal's origin |
| PLANNING drain | `loop_planning.drain_approved` → `execute_approved_plan` | `Proposal.origin` |
| Overwrite retry (N1) | `tool_dispatch._retry_write_file_overwrite` | the original action's origin; a new verdict, never covered by the earlier "yes" |

S-F: the parallel batch keeps main's per-action rejection (it refuses the gated action and runs the rest); v2's
whole-batch pre-check is dropped as new behaviour nobody asked for.

## The voice ceiling and the motion subset (O1)

- The rule: `exceeds(call_effect, VOICE_CEILING)` with `VOICE_CEILING = READ | SELF_SCOPE | ACTUATE`, where an
  `ACTUATE` call passes only if its tool declares `bounded_actuation: ClassVar[bool] = True`, recorded at class
  creation like `effect` (`tools/base.py::_EFFECT_RECORD`). An undeclared tool is `ALL`.
- Declares it: `MoveTool`, `TrackTargetTool`, `FocusOnSoundTool`, `NoveltyTrackTool` in `tools/reachy.py`, the same
  stubs in `tools/reachy_stubs.py`, and speech. `respond` gains `effect_for(params)` returning `READ | ACTUATE` unless
  `output_type="file"`. Not declared: `FocusInterestsTool` (Q1), `use`, `MaximCommandTool`.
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
| The sim exemption | `sim_mode` set with a live mic or robot (D-C) | Computed from the attached bridge, embodiment and audio at setup |
| The typed channel | Interactive mode left on, headless | An attached TTY or display, not the mode flag |
| The cli-log file | Anyone who can write it is the operator | Accepted (decision 4); pinned against the agent's file tools and comms |
| The call's effect | Under-declaration; `respond` writing a file | The atonia gate's declaration; `effect_for` only narrows |
| `bounded_actuation` | A multi-step tool declares it | Recorded at class creation; a test pins the declared set |
| The tool name | An alias | Resolved through the executor's alias resolver first |
| The rate cap's state | A clock jump; follow-ups not counted; a restart | Monotonic clock; booked at dispatch, follow-ups included; reset on restart is a recorded residual |
| The level / `ALWAYS_ALLOWED_TOOLS` | Allow before the source is read (D-A) | The ceiling runs first |

## Touch-rule plan (pinned functions)

- `agent_loop.py::_run_agentic_loop_body` (pinned 902 lines): the agent fallback's intent → action → `can_execute_action`
  block moves out into `loop_execute.fallback_action_verdict(intent, *, autonomy_controller, origin)`, which carries the
  new keyword. The `source_type = "voice" if ...` line stays a label; the origin comes from the request. Net: the body
  shrinks by more than the lines touched.
- `tool_dispatch.py::execute_and_learn` (pinned 304): **not touched.** The overwrite retry already lives in
  `_retry_write_file_overwrite`, which takes the origin.
- `execute_parallel_actions` (186 lines, unpinned): a keyword only.

## Tests (owed with the build)

Real-loop tests:
- a voice turn proposing `write_file` parks; a typed "yes" runs it; a voice "yes" and the loop's yes refuse `needs_person`;
- a voice-proposed plan approved by voice runs no gated step at AUTONOMOUS;
- a typed turn that renders a held voice input is VOICE-origin (D-B);
- a voice `move` runs; `use`, `maxim_command` and `focus_interests` park;
- the 7th voice action in a minute refuses "voice rate cap", follow-ups counted;
- headless: refused at once, booked `refused_no_operator_channel`, and spoken;
- a sim with a microphone attached is gated; a clean `SimulationBridge` run is not;
- the agent's file tools cannot write the cli-log path; no comms producer writes the CLI slot.

Deletion probes (each must fail a test):
- the VOICE binding in `take_user_input`;
- `_voice_ceiling_verdict`, and its placement before `ALWAYS_ALLOWED_TOOLS`;
- `VOICE_CEILING_APPROVERS` (swap in `HUMAN_APPROVERS`);
- the least-trusted origin (use the trigger only);
- the attached-device sim check (use `sim_mode`);
- `typed_channel_attached` (use `no_person_to_ask`);
- `bounded_actuation`;
- the rate cap.

## Residuals (recorded, not fixed by PR 1)

- Conversation history does not taint origin (decision 2).
- The rate cap resets on restart.
- The cli-log file is trusted as the operator (decision 4).
- A voice "yes" to the timeout-retry prompt retries: harmless (a retry of an already-allowed action).
- Sourceless deferred inputs read as UNKNOWN until PR 2 carries their source, so a typed `=== New Instructions ===`
  input gates like voice until then (fail-closed).
- Phrase-spec actions (`input_handlers._run_action_spec`) are operator-configured and out of scope.
- Not in scope: speaker verification; the wake-word forwarding itself; comms text (never a turn, #1481).

Ledger: none (no experiment row reads confirmation).
