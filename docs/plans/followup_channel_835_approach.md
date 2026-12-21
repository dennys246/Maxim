# #835 — a tool follow-up leaves the human-input channel (approach note, rev 2)

Gate item `835` (1.4.0): *"A follow-up's tool result travels as the typed ActionFollowup on its own field, not as synthetic text in cli_inputs; cli_inputs holds only human input."*

Rev 2 folds the adversarial design pass of 2026-12-18. That pass gave one DO-NOT-BUILD (origin, §3.1), six SHOULD-FIX findings and NITs, with the verdict "build with folds".

Owner decisions (2026-12-18). The decisions were re-asked after the design pass corrected rev 1's premise. Rev 1 said the same-tick result reached the model as the synthetic string; it is in fact dropped today (#1721).
- **Same tick (#1721): show the result.** The human's request carries it as a typed, framed `Tool Result` section. This PR closes #1721. Its main path is §4 (`loop_execute`) queuing the follow-up in the same pass as a new tick input, after preemption has found nothing to cancel; the non-liveness context scan is a second path. Both are tested through the loop; the pinned preemption test (`…_drops_the_result`) does NOT flip, because preemption stays (owner) and its docstring now says so (review SF1).
- **Preemption stays.** A human input arriving through the tick's input channel cancels a follow-up pending from an EARLIER tick (`LoopController.take_tick_input`, the bash→follow-up→bash guard). This change does not touch it.
- **The O7 guard is dropped.** `bind_observation_input` no longer binds a lookalike line UNKNOWN by its wording. Origin is bound by slot.
- **Verification:** one short logged sim before READY.
- **Process:** note, then design pass, then build.

## 1. What is left of the defect on main

#1943 (P3) built the follow-up prompt from the structural `FollowupView` on `LLMRequest.followup` and deleted the prompt's text parser. What remains is one append, in `runtime/loop_submit.py::_scan_context_inputs`. It adds `_followup_synthetic_input(...)` to `context.cli_inputs` with the follow-up's origin. This is the only producer; the design pass confirmed `MemoryAgent.add_cli_input` has no `src/` caller.

That one line now carries three jobs without saying so:
1. It is how the request's trust origin counts the follow-up's parent (§3.1).
2. It is the line `_keep_newest_cli_input` keeps on a follow-up turn (§3.2).
3. It is what about eight `is_tool_followup` prefix tests filter back out.

Those tests also misread a person whose line starts `[ACTION_FOLLOWUP`: it is not a turn, it cannot answer a prompt, and it does not reach memory. And every `cli_inputs` reader in the tick sees tool output as input:
- the exec percept fallback;
- `llm_fallback`'s wake-word scan;
- `gate_submission`'s sleep wake-keyword scan, where a fetched page containing "maxim wake" can wake a sleeping agent;
- the prompt's wake fallback.

## 2. Change

1. **Remove the append.** `context.cli_inputs` and `cli_input_origins` hold only what arrived on an input channel.
2. **The follow-up rides the request, typed.**
   - **Follow-up turn** (no new input this tick, or a fold of held inputs): `LLMRequest.followup` is unchanged. It means "this request answers the follow-up", and `answers_a_fresh_input`, `_parent_of` and the prompt-path switch all rely on that meaning.
   - **Same-tick turn** (the context scan found a fresh input, R6): this is new. `LLMRequest.accompanying_followup: FollowupView | None` carries the view. It is set only when `followup` is None, so the two fields are never set together.
   - `SubmitGate` / `_ContextScan` carry both views plus `followup_origin` (§3.1), and pass them through `gate` / `_triggering(...)`, which are already passed. This keeps `submit_tick` (195 lines) under 200.
3. **Rendering the same-tick section** (`prompt_builder._build_tool_aware_prompt`):
   - **Header and body:** `render_headed_section(tool_result_header(tool), f"{TOOL_OUTPUT_RULE}\n{framed_result}")`, exactly as `_build_followup_prompt` does. That `=== Tool Result (<level>) ===` header is the one `cloud_redaction` classifies (`tool_outputs`), so strict redaction covers it.
   - **Budget:** the section goes through `PromptBudgeter.add` at a stated priority, so `drop_unbalanced_frames` applies and a large page cannot overflow n_ctx (the HTTP 500 class). A dropped section is logged by shape only (#1775: tool, length, digest).
   - **Original query:** rendered with `original_request_section(query, query_origin)`, so it is labelled with who said it.
   - **Known duplication:** the raw, truncated `result_summary` preview of the same result can also appear under "Recent Action Outcomes". That is the raw-preview gap, out of scope (§6).
4. **No text record of the result.** Nothing logs the synthetic string today. The design pass found that the "ACTION_FOLLOWUP entries" a logged session is checked for are content-free lines:
   - the INFO line `Injected action followup into context: type, tool, result_len`;
   - `Submitted followup to LLM for processing`;
   - `log_agentic(..., "llm_submit", {"input": "followup"})`;
   - the sim log's `LLM submit: followup`.

   So `_followup_synthetic_input` is **deleted**, and its framing stays in `_framed_followup`. The submit log reads `gate.followup` instead of grepping `cli_inputs`, and the same-tick case gets its own content-free line (`Submitted input with accompanying followup …`). The CLAUDE.md guardrail and `simulation-experiments.md` §4 are updated to name the real entries.
5. **Dead field:** `SubmitGate.followup_original_query` has no reader outside `loop_submit`, so it is deleted (filing is not fixing; ≤50 lines).
6. **The prefix tests, site by site** (all dropped, per the owner):

| Site | After the change | Change |
|---|---|---|
| `loop_controller.is_unread_input` | memory's / the context's inputs, human only | drop the prefix test |
| `loop_request` submit log (`is_followup`) | — | `gate.followup is not None` |
| `loop_intake.answers_a_fresh_input` | — | `request.followup is None` (ignores `accompanying_followup`: the same-tick turn is fresh, as today) |
| `LoopController.take_tick_input` | `take_user_input`'s text: it never carried the synthetic line | drop (a lookalike line is a turn like any text) |
| `LoopController` answer handler | same | drop (authority comes from `answer_source`, never the text) |
| `loop_perception._publish_arrival` | an arrival's words | drop |
| `loop_perception._typed_observation` | an observation's `cli_input` | drop |
| `loop_perception.bind_observation_input` (O7) | an observation's `cli_input` | drop (owner) |

   `is_tool_followup` is deleted when no caller remains.

## 3. The inputs each consumer consults, and how each could lie

1. **The request's trust origin** (`loop_request.request_origin` → `bus.context_origin`, the least-trusted origin over `cli_input_origins`). This was the **DO-NOT-BUILD**: the appended line carried `ActionFollowup.origin`, the parent's composite. Without it, `least_trusted([])` is SELF, so a voice or unknown action's follow-up would be submitted as SELF and its next proposal would skip the voice ceiling and rate cap. The probe confirmed it: `test_voice_turn_gate_1729::test_a_follow_up_inherits_its_parents_voice_origin…` fails.

   **Fold:** `followup_origin` (the composite `ActionFollowup.origin`) is carried on the gate and passed into `request_origin` as an extra origin whenever a follow-up rides the request, either as `followup` or as `accompanying_followup`. It is not `query_origin`, which is only the shown query's label, and it is not on `FollowupView`, which is render-only. The 1729 test stays unmodified and green. New tests cover the follow-up turn and the same-tick turn.

2. **The line kept on a follow-up turn** (`loop_request._keep_newest_cli_input`). With `new_cli_input` None it keeps `new_pairs[-1:]`. That is the synthetic line today; afterwards it would be the newest unprocessed line, which can be an input still waiting in `DEFERRED_INPUT_SLOT` (#1928). That input would be submitted before it is taken: it would count in the origin and reach `llm_fallback` and the exec percept.

   **Fold:** on a follow-up turn, keep no line. The held inputs the turn folds travel as `_deferred_inputs` and are already rendered as their own section. `test_loop_submit_request_characterization::test_with_no_new_input_the_newest_unprocessed_line_rides` is re-pointed deliberately.

3. **`ctrl.pending_action_followup`** (producers: the loop's result paths, batched exploration, the confirmed-action path, `loop_planning`, `loop_execute`). It is the only source of a follow-up; every producer converges on `_framed_followup`, and the new field adds no producer. External text shaped like a follow-up can no longer reach either view.

4. **Deliberation continuations** (`loop_request._carried`) copy `request.followup` today. **Fold:** also copy `accompanying_followup`. The continuation's `origin` is already carried, and it is correct once §3.1 is fixed.

5. **Retries and conversation history** are unchanged. `build_followup_retry_correction` reads `request.followup`, and history uses `_parent_of(proposal)` → `triggering_input`.

6. **When the same-tick case actually happens.** Under planning liveness the fresh input is already in memory's inputs (published at arrival, #1928), so `_take_deferred_inputs` folds it and the turn is a follow-up turn. R6 is the non-liveness scan path; both get tests.

## 4. Tests

The red gate comes first: `xfail(strict=True)`, `raises=AssertionError`.

1. **(red gate)** A submit with a pending follow-up leaves `context.cli_inputs` free of the result, and the request carries the view.
2. Same tick (#1721), on both paths (§4's same-pass follow-up and the context scan):
   - the request answers the new input;
   - `accompanying_followup` is set;
   - the prompt renders the framed result under the `Tool Result` header and the rule, never in the input window;
   - an oversized result is dropped by the budgeter and logged by shape.
3. Origin:
   - a voice-origin follow-up submits VOICE on a follow-up turn and on a same-tick turn;
   - the 1729 test passes unmodified.
4. A follow-up turn keeps no waiting (#1928) input in `cli_inputs`.
5. A person's line starting `[ACTION_FOLLOWUP` is an ordinary input:
   - it is a turn;
   - it reaches memory;
   - an OPERATOR's such line can answer a confirmation;
   - an observation's such line binds by slot.
6. The exec percept, the `llm_fallback` scan and the sleep wake-keyword scan never see tool output.
7. A deliberation continuation carries the result, on a follow-up turn and on a same-tick turn.

**Old-behaviour pins re-pointed on purpose** (listed for the review round; none is a red gate):
- `test_loop_submit_gate_characterization::test_a_follow_up_with_a_fresh_input_submits_the_input_and_drops_the_result` (docstring only: the drop is preemption, which stays);
- `…::test_a_follow_up_with_no_built_context_gets_a_minimal_one`;
- `test_loop_submit_request_characterization::test_with_no_new_input_the_newest_unprocessed_line_rides`;
- `test_approval_intent_1185` (2);
- `test_voice_render_labels_1943::test_an_observation_shaped_like_a_follow_up_binds_unknown`;
- `test_waiting_input_consume_1928` (the scan skipping a follow-up line);
- `test_held_finish_replans_1451` (2);
- `test_prefetch_origin_gate` (lookalike);
- `test_recall_memory_seams_1444` (1);
- `test_talk_rejection_1413_1414` (2);
- `test_narrator_reliability` (held input rides the follow-up).

Test helpers that build the synthetic shape migrate to the views: `test_prompt_names_own_tools`, `test_cloud_redaction_sections`, `test_recall_frame_boundary_1444`, and the 1743 tests.

**Guard replaced:** `test_tool_output_framing.py` pins `_followup_synthetic_input(...)` in the source. It becomes a guard that nothing in `loop_submit` appends to `cli_inputs` and that `followup_view` is the only producer of a `FollowupView`. The runtime-tools.md invariant's text, including its "Known gaps … rides `cli_inputs`" clause, is updated in the same PR. So are `bio-memory.md`'s line on the synthetic `[ACTION_FOLLOWUP`, and the docstrings of `LLMRequest.origin`, `request_origin` and `is_unread_input`.

## 5. Verification sim

One short `--interactive false` sim, run after checking that no other sim is running (`~/.maxim` is shared). It uses `MAXIM_LOG_FILE` and a narrow goal that fires a process-type tool. Then grep the logs for the content-free follow-up lines in §2.4, and confirm that `[ACTION_FOLLOWUP` appears nowhere.

## 6. Not in scope

- Short outcome previews staying raw: the other half of the runtime-tools.md gap line, which also causes the same-tick duplicate in §2.3.
- `result_summary` staying raw, which is deliberate (#823).
