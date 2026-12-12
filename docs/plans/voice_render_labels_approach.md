# #1943 approach: every render of voice-origin text carries the voice label

> Status: **v5, design pass complete** (stop rule met in all three lenses, 2026-12-09; point 10 split to #1944).
> PR A merged as #1952 (2026-12-11, points 1–4, 7–9). PR B (points 5, 6) built 2026-12-11; see the folds log.
> Issue #1943 (security; #1729 PR 2, owner decision 2026-12-09). Main at 2ff56531. Builds on #1936 (the voice-turn
> gate) and #1939 (#1928, publish at arrival). Owner decisions Q1–Q4 and Q2b answered 2026-12-09 (all the recommended, strict options; Q2b re-decided after
> delta round 1).

## Defect

#1519 labels a live room-mic request in **one** place: the `=== User Request ===` section (and the ANSWER_ONLY
question), through `prompt_builder._request_source_label`. That label reads the **channel string**
`triggering_input_source` (`"voice"` / `"CLI"`), and the channel is the wrong axis. `agent_loop._run_agentic_loop_body`
sets `"voice"` only for `pending_voice_input`. An observation's `cli_input` is stored as `"CLI"` even when
`loop_perception.bind_observation_input` bound it VOICE (a sim transcript chunk) or UNKNOWN (a non-clean `--sim`
scenario, game chat). So the #1519 label already misses voice and unknown text, and these paths render voice-origin
words with no label at all, where they read like typed operator text:

| # | Path | Render site | Where the source is lost |
|---|---|---|---|
| P1 | Current percept, Recent Speech | `prompt_builder.input_now_body`, `heard_now_body`, Recent Speech in `_add_perception_sections` | `percept.origin`, `detected_speech_origins` exist and are not read |
| P2 | Deliberation re-prompts | `loop_request._deliberate` → `agent_loop._run_deliberation_cycles` (same context; a follow-up's continuation re-renders the follow-up template) | `_carried` copies only the channel; a follow-up's source is never carried |
| P3 | Follow-up prompts | `_build_followup_prompt` → `_build_process/refused/respond/engage_prompt` (`Original request: "…"`) | `ActionFollowup` has no source; `_followup_synthetic_input` flattens it; `build_prompt` re-finds the follow-up by text prefix in `cli_inputs` |
| P4 | `=== New Instructions ===` deferred inputs | `prompt_builder._deferred_section` | `loop_submit._take_deferred_inputs` and `loop_controller.take_replan_inputs` read texts without their parallel origins |
| P5 | Conversation history | `ContextPool.get_conversation_text` (`User: …`) under `CONVERSATION_HEADER`; also `ConversationTurn.to_context_entry` into `=== Context ===` | `tool_dispatch._record_turn_after_effects`; `ConversationTurn` has no source |

Other sites of the same pattern, fixed here too (Filing is not fixing):

| # | Site | Source available |
|---|---|---|
| O1 | Wake-word fallback request (`build_prompt`: `cli_inputs[-1]` with "maxim"/"reachy") | `cli_input_origins[-1]` |
| O2 | Plan modification (`build_modification_section`; `_triggering`) | `pending_modification["origin"]` |
| O3 | ExecAgent's goal prompt (`exec_agent._build_llm_context`; dormant with `_invoke_llm_for_goal`, tested directly) | parallel origins |
| O4 | Context pool "Recent Observations" (`ContextPool.add_percept`) | stamped by `context_pool_percept`, dropped by `add_percept` |
| O5 | Working memory: `prompt_text.provenance_of` keys on the channel (`"cli"`), so voice/unknown text stamped `"cli"` renders as OPERATOR, unframed | `percept.origin` |
| O6 | The legacy `[SEARCH RESULT` follow-up reader (no producer in `src/`): an outside line with that prefix renders as an unframed `engage` follow-up | n/a: removed |
| O7 | `bind_observation_input` returns SELF for any observation text starting `[ACTION_FOLLOWUP` | n/a: such observation text becomes UNKNOWN |

## Design

1. **Trust comes from the bound origin (`InputSource`), never from the channel string.**
   - `LLMRequest` gains `triggering_input_origin` and `carried_request_origin` (`InputSource`, default UNKNOWN), set in
     `loop_request._triggering`:
     - from `_stored_origin(state, text)`, the origin `store_user_input` wrote;
     - for a scanned input that is not the stored one, from the scan's own zip position over `cli_inputs` /
       `cli_input_origins`, never from a text lookup;
     - when both exist and disagree, from `least_trusted(...)` of the two;
     - for a modification, from `pending_modification["origin"]`;
     - for a follow-up, from the follow-up (point 4).
   - `triggering_input_source` / `carried_request_source` stay channel strings for logs and history, and nothing
     reads them for trust. There is no `from_channel`.
   - The `"CLI"` defaults read by `loop_submit` / `agent_loop` (`state.data.get("pending_user_input_source", "CLI")`)
     no longer feed any label. Point 9 makes sure restored data never reaches them.
2. **One renderer for every line under a boundary token: `sourced_line(text, origin=None, *, lead="")`.**
   - Every line rendered under a boundary token goes through it, tagged or not: `User:`, `Maxim:`, `Original
     request:`, a context-pool `[HH:MM:SS]` entry, a `New Instructions` item, a Recent Speech line, the modification
     request, the P1 bodies (`input_now_body` / `heard_now_body`: `User input:`, `Heard:`) and ExecAgent's list lines
     and CURRENT PERCEPT TEXT (joined with `"\n  "` today). The model's own `Maxim:` reply is included, so a newline it was talked into emitting cannot forge a
     `User:` turn.
   - What it does to the text:
     - It runs the same normalisation as `frame_tool_output` (NFKC, `escape_format_characters`, the control-character
       strip), then `normalize_line_breaks`, then collapses every line break to a space, then defangs frame markers
       (`_defanged` / `defang_frame_markers`) **after** NFKC, so a fullwidth `＜＜/TOOL_OUTPUT …＞＞` cannot become a
       real-looking marker.
     - After NFKC (so a fullwidth `＂` cannot slip through) it replaces `"` with `”`, the typographic quote (the `'` →
       `’` precedent in `_followup_synthetic_input`), never a `\"` escape.
     - It is applied to the text before any tool-output framing, never across a `<<TOOL_OUTPUT` frame, so framed data
       is not rewritten. No stored context-pool content is ever trusted or split. Every entry's stored `content` is defanged
       **whole** before it renders. Builder frames exist only at read time:
       - A live `add_outcome` keeps its raw result (or, in the error branch, its raw error text) in a non-persisted
         field.
       - At read time, that raw text is cut to 100 characters, then collapsed, then framed on **one physical line**
         with `frame_tool_output(tool, text, external=output_is_external(tool, untrusted_output=…))`, whose two line
         breaks (`opener\nbody\nclose`) are then replaced with spaces. That mints a fresh
         nonce and defangs any marker forged in the tool's output or error. The existing
         `drop_unbalanced_frames` pass on outcome content is dropped.
       - A one-line frame cannot be orphaned by the line truncators. Today an outcome renders the raw result
         unframed; this closes that too (B7).
       - The non-persisted field is never written by `to_dict` and is empty after `from_dict` / `_load`. So a
         restored entry, whatever `entry_type` the file claims (`outcome` included), renders its stored content
         defanged whole through `sourced_line(…, restored=True)`. Live percept, conversation and `add_raw` entries are
         also defanged whole before `sourced_line`.
       - `_fallback_summarize` (the only summary path; `set_summarizer` has no caller) builds from that raw text,
         not from framed content. A summary is defanged whole and tagged.
     - Tests:
       - a live outcome whose raw result, or whose error text, holds a forged ASCII frame with an inner newline and
         `User:` renders as one line inside one builder frame;
       - the line truncators never leave a frame body without its opener;
       - a restored file whose entry claims type `outcome` and holds a forged frame renders as one tagged line;
       - so does a restored pre-change percept entry.
     - It puts the inline tag right after the boundary token: `User: [voice, unverified] "…"`.
     - Callers apply length cuts (`[:100]`, `[:200]`) to the text before rendering, never to the rendered line.
   - A builder's `startswith("User:")` / item boundaries still hold. A truncator that keeps a line keeps its tag.
   - The tag, from `source_label(origin, *, restored=False)`, is the only place a label is chosen:
     - VOICE → `[voice, unverified]`
     - UNKNOWN → `[source unverified]` (Q1)
     - restored → `[restored, unverified]` (Q2b)
     - OPERATOR / SIM / LOOP / SELF → none. SIM / LOOP / SELF keep their existing framing.
     - `None` (untagged lines, e.g. the model's reply) → none, but still collapsed.
   - The User Request section keeps `VOICE_REQUEST_LABEL` as its long form and gains an UNKNOWN long form. Both move
     to `utils/prompt_text.py` beside the short tags and are chosen by `source_label`, so one module chooses every
     label and `bare_llm` gets the same User Request wording.
   - No source is ever parsed back out of rendered text, so the item's words cannot remove or forge a tag.
   - The renderer is pure. Counting happens on the sent prompt (point 10), not inside the renderer.
3. **Where it lives (layering).**
   - `source_label`, `sourced_line` and the tag strings live in `utils/prompt_text.py`, beside
     `provenance_of`. That is a runtime-free and agents-free module, so the baselines layer (whose `LAYER_RULES` deny
     `runtime` and `agents`) can import the same renderer: B2's `bare_llm` arm parity, recorded on #1352.
   - `InputSource` and the `(text, origin)` resolver stay in `utils/input_source.py`.
   - The follow-up view (point 4) lives in `agents/llm_types.py` beside `LLMRequest`. Runtime types never enter
     `prompt_builder`.
4. **Follow-ups are carried structurally (P3, P2, O6).**
   - `ActionFollowup` gains `query_origin: InputSource` (keyword-only, **required**: a missed construction site is a
     `TypeError`).
     - It is filled by one helper, `_parent_of(proposal) -> (query, query_origin, origin)`, at the three constructors
       (`tool_dispatch._refusal_followup`, `batch_followup`, `_tool_followup`).
     - The helper takes text and origin from ONE read of the proposal's request. A proposal with no `original_request`
       falls back to `proposal.triggering_input` with UNKNOWN.
     - For a continuation, the resolver returns the carried text where `original_query` used to be `""`. That is an
       improvement; it is recorded.
   - `_refusal_followup`'s fallback to `ctrl.rejection_turn` uses the origin `note_user_input` now records with it
     (`UserInput.source`), else UNKNOWN.
   - `ActionFollowup.origin` stays the least-trusted composite the gate reads (#1729 O4). It is not the shown query's
     origin, which is why a separate field exists.
   - **One builder for both forms.** `followup_view(followup)` sits beside `_followup_synthetic_input`, and both call
     the same framing step: `frame_tool_output(tool, result, external=output_is_external(tool,
     untrusted_output=followup.untrusted_output))` and `safe_tool_name(tool)`.
     - The view carries the **already-framed** result and the **safe** tool name, never the raw result or raw tool,
       plus type, mode, query and query origin.
     - The existing #823 / #1549 framing tests are pointed at the structural path, and a new test runs an
       `untrusted_output` tool through the composition.
   - **Route.** The scan passes the view through `_ContextScan` → `SubmitGate` → `loop_request.submit_tick` (the
     gate/scan object is passed whole, net-zero lines) → `_submit_request` → `submit_tick_context` →
     `llm_worker.submit_context`, into a new `LLMRequest.followup`.
     - The view is a frozen dataclass. Its CC3 docstring says it is runtime-ephemeral, never persisted, never on a
       wire.
   - **Which wins in one tick.** `LLMRequest.followup` is set only when the follow-up is what the request answers
     (`new_cli_input` is None after the fold). When a new input and a follow-up land in the same tick, the new input
     is the request and the follow-up is not rendered, as on main today. The loss of that follow-up result is existing
     behaviour, recorded as R6, not widened.
   - **Rendering.** `build_prompt` renders the follow-up branch from `request.followup` and no longer scans
     `cli_inputs` for a prefix.
     - The `[SEARCH RESULT` branch, the regex parse and `llm_worker._build_followup_prompt(str)` are deleted.
     - The synthetic string stays for memory and logs only.
   - `_carried(_first)` copies `followup`, so a deliberation continuation of a follow-up renders the same labelled
     follow-up. The fold's `_triggering` sets `triggering_input_origin = followup.query_origin`.
5. **Deferred inputs (P4): text and origin travel as one pair until the request is built.**
   - The producers return `list[tuple[str, InputSource]]`: `_take_deferred_inputs` (zipping `cli_inputs` with
     `cli_input_origins`), `take_replan_inputs`, and a new `memory.recent_cli_input_entries()` on both `memory/base.py`
     and `agents/memory_agent.py`. A memory without it falls back to `recent_cli_inputs()` with UNKNOWN.
   - The pairs travel as one value through the scan object and `_submit_request`'s `_deferred or take_replan_inputs(...)`,
     so texts and origins can never come from different sources. They are split into `deferred_inputs: list[str]` and
     a new `deferred_input_origins: list[InputSource]` before `llm_worker.submit_context` (embedder API: its
     `deferred_inputs: list[str]` is kept and `deferred_input_origins` added, default UNKNOWN per item), and in
     `request_origin`.
   - Every string-identity site keeps receiving plain strings: `processed_cli_inputs` (annotated `deque[str]`),
     `_release_unsent_deferred_inputs`, `is_unread_input` and `waiting`.
   - `loop_request.request_origin` counts each deferred input's real origin instead of the UNKNOWN placeholder (B3).
6. **Conversation history and the context pool (P5, O4): tags are rendered at read time, and origins are never
   restored from disk.**
   - A live `add_raw` entry (embedder-only) renders as `[source unverified]`; "restored" is set only by `_load`.
   - `ConversationTurn` gains `user_origin: InputSource = UNKNOWN` and a non-persisted `restored: bool = False`.
     - `_record_turn_after_effects` sets `user_origin` from the same resolver.
     - `to_dict` writes neither. `from_dict` yields UNKNOWN with `restored=True`.
   - `add_percept` keeps the raw text and origin in `metadata`, and so does `to_context_entry`. `get_conversation_text`
     / `get_context_text` render each line through `sourced_line` at read time.
   - **Restored lines carry the inline `[restored, unverified]` tag on every line** (Q2b, re-decided 2026-12-09: a
     header line above them is dropped by `_compact_conversation` / `_truncate_conversation` / `_truncate_context_pool`).
     Live VOICE/UNKNOWN turns get their own tag.
   - `ContextPool._load` (after `check_format_version`) scrubs every entry's metadata origin and marks it restored.
   - **Entries saved before this change** (a percept or conversation entry without raw-text metadata, and any
     `add_raw` entry) render their stored `content` through `sourced_line(content, UNKNOWN, restored=True)`. They are
     never shown verbatim.
   - `get_context_text(max_tokens=…)` cuts on a line boundary, not mid-line.
   - **Summaries (Q3).**
     - The summarizer's input carries each entry's tag.
     - Each summary line, both the `_summaries` copy under "Historical Context" and the `summary_entry` ("[Previous
       context summary] …") prepended to the entries, renders at read time with an inline `[summary, may include
       unverified speech]` tag rather than a separate note line, so it survives the truncators.
     - `_fallback_summarize`'s text goes through the same collapse.
7. **Working memory (O5).** `provenance_of(source, *, origin)` takes the origin as a **required** keyword (a missed
   caller is a `TypeError`). So does `stored_percept_text`.
   - It returns OPERATOR only when the channel is operator AND the origin is OPERATOR or SIM (the clean-sim narrator,
     D5), else EXTERNAL.
   - The callers pass `percept.origin`: the two `memory_agent` working-memory adds and the three `exec_agent`
     `stored_percept_text` sites (the comms one is EXTERNAL either way).
8. **O7.** In `bind_observation_input`, an observation text starting `[ACTION_FOLLOWUP` binds UNKNOWN, with a DEBUG
   line. No path binds a follow-up SELF: the synthetic input carries its parent request's origin
   (`ActionFollowup.origin`), and the prompt reads the query's own (`query_origin`). SELF stays for the agent's own
   choices (a substrate pick, a reflex).
9. **Restored runtime state cannot claim trust** (the #1729 Wire 3 rule; `RuntimeState.load_json` is embedder API
   only, with no `src/` caller).
   - `_forget_origins` drops `pending_modification["origin"]`.
   - It drops a restored `pending_user_input` together with its time and its channel `pending_user_input_source`, so
     the `"CLI"` default (and with it the skipped wake-word filter) is never reached for restored data.
   - It drops a restored `pending_cli_input` (which would bind OPERATOR by slot) and `pending_loop_reply` with its
     `pending_loop_reply_for` (which would bind LOOP, a planning-gate approver).
   - This lands in **PR A**, because PR A starts trusting `pending_modification["origin"]`.
10. **Run evidence moved to #1944** (owner decision 2026-12-09). The `report.json` stamps the gates line asked for
    (`clean_sim`, the unverified counts, `tag_coverage`) are a gate in their own right. Three delta rounds here kept
    finding ways a row could read clean when it was not, so they get their own approach note and design pass. #1944
    lists every finding from rounds 2–3 as its starting point. This issue keeps one obligation toward it: the renderer
    stays pure and importable from `utils/prompt_text.py`, so #1944 can count tags on the sent prompt.

## How each input could lie (adversarial pass)

| Input | How it could lie | Answer |
|---|---|---|
| Channel string | "CLI" covers OPERATOR, SIM, LOOP, SELF and UNKNOWN | never read for trust (point 1) |
| A missed origin | a path leaves it unset | defaults UNKNOWN → tagged; `ActionFollowup.query_origin` is required, so a miss is a `TypeError` |
| Parallel lists | drift out of alignment or pair across sources | deferred inputs travel as (text, origin) pairs; context lists zipped by position before any `[-3:]` slice; a short list leaves the tail UNKNOWN |
| Rendered text | newlines, `"`, a fake `User:` / `Original request:` / header / tag, or a model reply talked into emitting one | every boundary line, tagged or not, is one physical line; `"` becomes `”`; tag outside the quote; no source parsed from text |
| Follow-up prefix | an outside line starting `[ACTION_FOLLOWUP` / `[SEARCH RESULT` | the follow-up is structural; `[SEARCH RESULT` deleted; prefix-claimed SELF becomes UNKNOWN |
| Text vs origin | taken from different reads | one resolver returns the pair |
| Persisted files | the context pool, a turn, `state.data` claim OPERATOR; an old file has pre-rendered content | origins not written for turns; scrubbed and marked restored on load; pre-change content rendered as restored UNKNOWN; `_forget_origins` widened and the restored input dropped |
| Truncation | drops a header or label line, or cuts mid-line | every tag is inline, restored and summary lines included; no trust rides on a header line; `get_context_text` cuts on lines |
| Cloud redaction (strict) | strips the tag | User Request / New Instructions bodies keep it; Conversation is PRIVATE; a test pins both |
| Identical texts | a typed and a voice line with the same words | the newest wins in `_keep_newest_cli_input` / `_triggering` (recorded; same as main) |

## Behaviour changes the owner can object to

- B1: voice text is tagged on every render, and UNKNOWN-origin text gets the unverified tag (Q1).
- B2: restored conversation and context-pool entries are UNKNOWN (Q2), each line tagged `[restored, unverified]`
  (Q2b); summaries are tagged inline (Q3).
- B3: a deferred input's real origin replaces the UNKNOWN placeholder in `request_origin`, so typed-only deferred
  inputs no longer make a request voice-gated.
- B4: embedder API:
  - `LLMRequest.triggering_input_origin`, `carried_request_origin`, `followup` and `deferred_input_origins`
  - `ActionFollowup.query_origin` (required)
  - `ConversationTurn.user_origin`
  - `memory.recent_cli_input_entries()`
  - `provenance_of(source, *, origin)` and `stored_percept_text` (origin required)
  - the `[SEARCH RESULT` reader and `llm_worker._build_followup_prompt(str)` removed
- B7: context-pool outcome entries render the tool result inside a builder frame (they rendered it raw), so tool
  output there is framed as data like every other tool result (PR B). The nonce is fresh on every read, so the
  context-pool section is never part of a byte-stable cacheable prefix (as on main); a later prompt-caching change must
  not cache it.
- B6: multi-line `Maxim:` replies (code, lists) render as one line in conversation history, and NFKC rewrites
  ligatures, superscripts and fullwidth characters in rendered history. This changes what the agent sees of its own
  past replies (PR B).
- **B5 (Q4, answered: accepted):** every non-clean `--sim` scenario line and game-chat line is UNKNOWN, so it carries the
  unverified tag in every prompt. Working memory frames it as external, and an UNKNOWN narrator in a non-clean sim
  becomes EXTERNAL. This changes prompts under the experiment baselines (BF2). A clean sim binds SIM and is
  unchanged. A changelog line and a note in `docs/agents/simulation-experiments.md` go with it, and the gates lane is
  told.

## Owner decisions

- Q1 (answered): UNKNOWN gets the unverified tag.
- Q2 (answered): restored sources are UNKNOWN.
- Q3 (answered): summaries are marked; v3 puts the mark inline on each summary line.
- Q2b (re-decided 2026-12-09): a short inline `[restored, unverified]` tag on each restored line. The header line
  first chosen does not survive the truncators (delta round 1).
- Q4 (answered): B5 accepted; non-clean sim / game chat is tagged unverified and framed external.

## Function length

No edit lands inside a function pinned over 200 lines (`agent_loop::_run_agentic_loop_body`,
`tool_dispatch::execute_and_learn`, `::record_outcome`). Functions near the line are planned as extractions:
- `loop_request::submit_tick` (195): one scan-result object carries the follow-up and deferred origins.
- `exec_agent::_build_llm_context` (192): an O3 label helper.
- `agent_loop::_run_deliberation_cycles`, `tool_dispatch::execute_parallel_actions`, `llm_worker::_process_request`:
  untouched, or the edit is extracted.

## Tests (red first, `xfail(strict=True)` until the fix, each deletion-probed)

Through the shipped composition (the `_orch_harness` / `test_loop_submit_request_characterization` style, with an
`llm_worker` that captures the submitted `LLMRequest` and its built prompt), not hand-built requests:

- **Golden (PR A):** one prompt-snapshot test pins a tagged render, so a wording change shows up in review as a
  prompt change.
- **Idempotence (PR A):** `sourced_line` on its own output changes nothing (no double defang or quote swap); a
  history line can pass through twice (the summarizer's input, then "Historical Context").

- **Composition paths:**
  - a VOICE proposal → its follow-up → `gate_submission` + `submit_tick` → the prompt carries the tag;
  - the same through `_deliberate` cycle 2;
  - a typed one carries no tag;
  - P4 fold and re-plan;
  - P5 record → render under budget truncation → restore from a file claiming OPERATOR.
- **Origins:**
  - a transcript-merged observation input (VOICE) is tagged;
  - a non-clean-sim input (UNKNOWN) is tagged;
  - a clean-sim one is not.
- **Forgery:** a multi-line voice item with a fake `User:`, `Original request:`, header and tag renders as exactly one
  tagged line.
- **Prefixes:** an observation starting `[ACTION_FOLLOWUP` is UNKNOWN, and `[SEARCH RESULT` no longer renders as a
  follow-up.
- **Other paths:** O1, O2, O3 (direct), O4, O5.
- **Invariants:**
  - strict cloud redaction keeps the tag;
  - a held input is submitted once (#1928);
  - a refused submit is re-submitted once (`_release_unsent_deferred_inputs`);
  - `request_origin` counts deferred origins (B3).

## Size and split

Two PRs, split at the persistence boundary:
- **PR A:** points 1–4, 7, 8, 9, plus O1–O3: the origin axis, the single renderer, structural follow-ups, working
  memory, and the restored-state rule. PR A collapses and tags
  the P1 bodies, Recent Speech, follow-ups, the modification and User Request; the `User:` / `Maxim:` / context-pool
  lines stay as on main until PR B. On its own it leaves deferred inputs and history unlabelled
  as on main, and `request_origin` still counts deferred inputs UNKNOWN, so it opens no fail-open window.
- **PR B:** points 5, 6: deferred origins and B3, then the conversation / context pool with its load scrub.

Each PR gets its own three-lens review.

## Residuals

- R1: the deliberation transcript can quote voice words in the model's own reasoning (model output, not an input
  render).
- R3: recalled memories and bio-enrichment text of past voice percepts render as memories, without the tag.
- `llm_agent.generate_with_history` (the operator API's own `User:` history) is out of scope: operator-supplied.
- R4: text-prefix readers of `[ACTION_FOLLOWUP` that remain (`is_tool_followup` in `loop_controller.is_unread_input`,
  `take_tick_input`, `answer_pending_prompt`, `loop_intake.answers_a_fresh_input`, `_publish_arrival`, the submit log)
  only ignore or refuse such text; none renders it, and O7 binds outside text with that prefix UNKNOWN.
- R5: restored `_summaries` strings keep whatever words the summarizer wrote; they render with the inline
  `[restored, unverified]` tag (PR B Wire review: Q2 covers them; the summary tag is for live summaries).
- R7: `llm_worker._timeout_retry_message` puts `triggering_input[:50]` into a `respond` message recorded as a `Maxim:`
  turn: collapsed, untagged (model-side text, like R1).
- R8: the model-written notes file (`.maxim_workspace/notes/context.md`) is persisted and rendered in every prompt and
  can hold copied voice words (like R1/R3).
- R6: when a new input and a follow-up land in one tick, the follow-up result is not rendered (as on main; point 4).
- B2 arm parity (#1352): `bare_llm` must import the point-3 renderer and carry an UNKNOWN-origin case; recorded on
  #1352 because B2 is unbuilt.

## Folds log

- v1 (2026-12-09): first draft from the path map at 2ff56531.
- v2 (2026-12-09): design pass round 1, all three lenses DO-NOT-BUILD; owner Q1–Q3 answered (strict). Folds:
  - **Executor D1, Architecture A1, Wire DNB-1 (cross-confirmed):** trust from the bound origin, not the channel;
    `from_channel` dropped (point 1).
  - **Executor D2/S1, Wire DNB-2 (cross-confirmed):** one inline single-line renderer; `_defanged` does not strip
    headers, the v1 claim is withdrawn (point 2).
  - **Executor S2/S3, Wire S1/S6, Architecture A2:** structural follow-up through `LLMRequest.followup`;
    `[SEARCH RESULT` deleted; `followup_query_source` dropped (point 4).
  - **Executor S4, Wire S3:** one resolver for the text/origin pair; `rejection_turn` origin (point 4).
  - **Architecture A5, Executor S5, Wire N1:** parallel `deferred_input_origins` instead of `SourcedText`; identity
    sites untouched (point 5).
  - **Architecture A4, Wire S4:** read-time tags, load scrub, `to_context_entry` covered (point 6).
  - **Architecture A7:** Q2b.
  - **Architecture A3, Wire S8:** working memory provenance from the origin (O5, point 7).
  - **Wire S2:** prefix-claimed SELF (O7).
  - **Wire S5:** `_forget_origins` widened (point 9).
  - **Architecture A6:** `query_origin` required.
  - **Executor S6, Architecture N1:** function-length plan.
  - **Executor S7:** composition tests.
  - **Executor S8, Architecture A1, Wire S7:** B5 / Q4.
  - **Architecture sizing:** two PRs.
  - **NITs:** three constructors (not six); short tag; zip before slicing; R3; `generate_with_history` out of scope;
    identical-text row.
- v3 (2026-12-09): delta round 1 on v2. All three lenses: stop rule not met; findings narrower, converging.
  Folds:
  - **Wire D1, Executor N-DNB1 (cross-confirmed):** header lines are dropped by the truncators. Q2b re-asked; owner
    chose the inline `[restored, unverified]` tag. Summaries are tagged inline too (point 6).
  - **Architecture D1, Executor N-SF1 (cross-confirmed):** the follow-up view carries the framed result and the safe
    tool name, built by one function shared with the synthetic string (point 4).
  - **Executor N-SF2:** `followup` is set only when the follow-up is what the request answers (point 4, R6).
  - **Executor N-SF3:** deferred inputs travel as pairs (point 5).
  - **Architecture D2:** `provenance_of` / `stored_percept_text` take the origin as required (point 7).
  - **Architecture D3:** point 9 moves to PR A.
  - **Wire S1:** every boundary line is collapsed, the model's reply included (point 2).
  - **Wire S2:** summary entry and fallback summary (point 6).
  - **Wire S3:** content saved before the change renders as restored UNKNOWN (point 6).
  - **Wire S4:** the restored input is dropped with its channel (point 9).
  - **gates line (maxim-84):** `report.json` stamps, golden test, B2 arm parity on #1352 (point 10), with the renderer
    moved to the runtime-free, agents-free `utils/prompt_text.py` (point 3).
  - **NITs:**
    - `”` for `"`, and length cuts before rendering;
    - scanned origin by zip position;
    - `least_trusted` when the origins disagree;
    - resolver fallback;
    - CC3 note on the view;
    - `restored` marker (Architecture N3);
    - follow-up view in `llm_types` (Architecture N2);
    - stale `SourcedText` text removed (Architecture N1);
    - prefix readers recorded as R4;
    - O7 DEBUG line;
    - test migration (9 `ActionFollowup(` sites, about 24 string-parse references);
    - restored summaries recorded as R5.
- v4 (2026-12-09): delta round 2 on v3. All three lenses: stop rule not met, every blocking finding in point 10 (the
  new run stamps); points 4–7 and 9 confirmed on the shipped path. Folds:
  - **Architecture E1, Executor SF-1, Wire G2(a) (cross-confirmed):** no module or ContextVar counter; one run-owned
    `RunEvidence` passed to every loop, counting on the sent prompt (point 10).
  - **Executor SF-2, Wire G1 (cross-confirmed):** `clean_sim` is the AND over the session's loops' computed values,
    recorded at setup, never `percept_source.clean_sim` alone.
  - **Architecture E2, Wire G2(b):** the renderer-independent `unverified_inputs` stamp joins the fence; `tag_coverage`
    names PR A vs A+B.
  - **Wire G2(c), Executor NIT 1:** restored and summary tags counted separately; a summary is tagged only when it
    summarized non-OPERATOR/SIM entries.
  - **Wire S1:** P1 bodies and ExecAgent lists through `sourced_line`.
  - **Wire S2:** `_forget_origins` drops `pending_cli_input` and `pending_loop_reply`.
  - **NITs:**
    - normalisation as `frame_tool_output`, `”` after NFKC, never across a frame (Wire N1/N2);
    - long forms move to `utils` (Architecture N1);
    - live `add_raw` is `[source unverified]` (Executor NIT 3);
    - `submit_context` keeps `list[str]` (Executor NIT 4);
    - B6 (Executor NIT 5);
    - PR A's collapse scope (Architecture N3);
    - stamps in the brief (Architecture N4);
    - R7, R8 (Wire N3/N4);
    - the clean-sim composition test (Executor NIT 2);
    - the gates line's fence also requires `tag_coverage == "A+B"` (maxim-84).
- v5 (2026-12-09): delta round 3 on v4. Points 1–9 confirmed in all three lenses; every blocking finding was in
  point 10 (Architecture F1; Executor SF-1/2/3; Wire W1/W2), whose findings kept widening. **Owner decision: point 10
  splits into #1944** with its own approach note and design pass; its findings are listed there. Folds for points 1–9:
  - defang after NFKC (Wire N4);
  - a frame-aware split for context-pool lines (Wire N5);
  - `pending_loop_reply_for` dropped with its slot (Executor NIT 4);
  - NFKC added to B6 (Executor NIT 5).
- v5 final round: Architecture and Executor STOP RULE MET (NITs folded: stale counter wording, golden test back in PR A,
  `sourced_line` idempotence test). Wire F1 (the `frame_spans` split trusted any well-formed frame in stored content):
  only builder-minted `add_outcome` frames are split; every other stored entry is defanged whole first (point 2).
- v5 F1 check: Wire F1b (`add_outcome` stores the raw tool result, not a builder frame) and F1c (a restored entry can
  claim `entry_type: outcome`). `add_outcome` frames its result itself; a non-persisted `builder_framed` flag, set only
  live, gates the split; restored entries are defanged whole (point 2). B7 added.
- v5 F1b/F1c check: Wire F1d (the error branch, and a per-entry flag over a multi-frame entry) and F1e (three-line
  frames orphaned by the line truncators). The frame-split rule is replaced, not patched: stored content is never
  split or trusted. Live outcomes are framed at read time from non-persisted raw text, on one line (cut → collapse →
  frame; the error branch too). Restored entries are defanged whole. `_fallback_summarize` reads the raw text (N2);
  the order is stated (N1).
- v5 replaced-rule check: Wire STOP RULE MET. NITs folded: the one-line join after `frame_tool_output`; the per-read
  nonce keeps the section out of any cacheable prefix (B7). **Design pass complete**; build PR A next.
- PR A build (2026-12-10). Decisions the build made, for the code-review round:
  - `Heard:` (the current transcript) is always tagged VOICE, not by `percept.origin`: a transcript is room-mic audio,
    which `bind_observation_input` binds VOICE in a sim too. A percept can hold a typed input and a transcript at once.
  - The renderer's text step is `content_safety.one_line_text`: the same NFKC, control strip and marker defang as
    `frame_tool_output`, but format characters are shown with a display-only escape that leaves a literal `<U+` as
    written. `escape_format_characters` escapes a literal `<U+` again on every pass (it is one-to-one so `edit_file`
    can invert it), which would break the idempotence test. Prompt lines are never inverted.
  - `_parent_of(proposal)` returns `(query, query_origin)`; the composite `origin` stays `_origin_of(proposal)`.
  - The position zip is `utils/input_source.with_origins`, not a `bus.py` helper, so `prompt_builder` does not
    import the bus.
  - The ANSWER_ONLY question is `label + question`, raw and unquoted as on main (superseded by the multi-line
    decision below; it was `one_line_text(question)` in the reviewed build).
  - `_triggering` and `_submit_request` take the `SubmitGate` whole (`gate=`), so `submit_tick` stays net-zero.
  - `New Instructions` (deferred inputs) render as on main until PR B, as the split says.
- PR A review round 1 (2026-12-10; Executor, Architecture, Wire integrity) and the owner decision it raised.
  - **Owner decision, "keep it multi-line" (2026-12-10).** The reviewed build rendered the User Request body as one
    line, which joined a multi-line request and changed every request's shape. The owner chose: the User Request body
    renders as on main (line breaks and quotes kept, frame markers defanged, neutralized by the section renderer), with
    the long label above it on its own line; a follow-up's query moves out of the loose `Original request: "…"` line
    into its own `=== Original Request ===` section with the same treatment (`prompt_builder._request_body`, header
    added to `cloud_redaction._KNOWN_HEADER_LITERALS`); the one-line renderer stays for list-like lines (current
    input, Heard, Recent Speech, the requested change, ExecAgent's lists).
  - Folds: `one_line_text` defangs before and after the join (a marker split by a line break, a record separator or a
    zero-width character was rebuilt by the join); `_triggering` / `_submit_request` read the typed `SubmitGate`; one
    positional zip (`with_origins`) for the bus, the scan and `_cli_origins`; the embedder API in a `.breaking.md`
    fragment; claims scoped to PR A's renders; stale parser / SELF / channel comments and briefs corrected.
  - **Residual (N1), accepted:** a deliberation continuation that answers a follow-up with `respond` now records a
    conversation turn with the carried request's text, since the follow-up is carried on the continuation
    (`_carried`). On main the continuation lost the follow-up and answered the bare percept.
  - **Residual (Executor N5), fail-closed, not reproduced:** a fresh typed input that repeats an already-processed
    text, in the tick where `loop_intake` pops `pending_user_input` after an errored proposal, matches neither the
    stored slot nor the scan, so the operator's request reads UNKNOWN and takes the long unverified label. Closing it
    means carrying the tick's own input origin through the gate instead of matching text; filed after merge as
    `needs-repro: the error-pop path in the same tick`.
  - **Delta round 2 (2026-12-10; Executor, Wire integrity + Architecture) on the multi-line fold.** Folded: the
    request body is neutralized BEFORE it is quoted (`_request_body`), since a quote glued to a first or last line
    `=== X ===` hid it from the boundary test (main's User Request had the same gap; closed with it); guards for both
    `one_line_text` defang passes, the fail-closed origin read and a clean sim's transcript; the wake-word fallback
    moved to the long-label bullet of the changelog; comment fixes. Wire found no reader of the old `Original
    request:` line outside the delta, and confirmed the section ships under strict redaction with its label.
  - **Behaviour noted (Executor S2):** a clean sim's `transcript` percept binds VOICE, so its lines and the request it
    triggers gain the voice tag or label (on main the channel was "CLI" and the request was unlabelled).
- **PR B build (2026-12-11), points 5 and 6.** Built as designed, with one change of mechanism and two notes:
  - **Point 6 holds live render data OFF disk, rather than in `metadata` scrubbed on load.** `ContextEntry` gains
    `live` (the raw words, their origin, an outcome's raw result) and `restored`, neither written by `to_dict`;
    `from_dict` always yields a restored entry, and `ConversationTurn.from_dict` a restored turn. So nothing in a file
    can claim an origin or a frame even before `_load` runs (any `from_dict` caller is covered), and there is no scrub
    to forget. Every restored entry, whatever type it claims, renders its stored content as ONE
    `[restored, unverified]` line (`context_pool.render_entry`).
  - `record_outcome` (pinned over 200 lines) takes the pool's new `untrusted_output` keyword by extraction
    (`tool_dispatch._note_outcome`, 376 → 363), per touch-it-shrink-it.
  - `_record_turn_after_effects` reads the turn's words and origin from `_parent_of` (one read), so a deliberation
    continuation's reply is now recorded against its carried request (it was skipped, the proposal's own
    `triggering_input` being empty).
- **PR B review round 1 (2026-12-11; Executor, Architecture, Wire integrity): no DO-NOT-MERGE.** Folded:
  - Architecture S1: `render_entry` is fail-closed. An entry of no known `kind` renders `[source unverified]`; agent
    states and abstractions carry `kind` "builder" (the agent's own text, defanged, untagged).
  - Wire S1: summaries read back from disk render `[restored, unverified]` (Q2), and R5 is corrected to match; only a
    summary made in this process carries the summary tag.
  - Executor S1: a test drives an untrusted outcome through `record_outcome` into a real pool (B7 on the shipped
    path).
  - The dead `_cached_context_text` state is removed; `add_percept` builds its notes directly; the changelog records
    the continuation turn and the fail-closed entry rule; `get_context_text`'s docstring states what its line cut can
    drop.
  - Not folded (notes): `estimated_tokens` counts stored content, not the rendered line, so summarization triggers a
    little late (commented; the prompt is cut on the render); `ContextEntry.live` stays a dict (not persisted; a typed
    union is optional); the memories' parallel `_cli_inputs` / `_cli_input_origins` deques stay (paired by position,
    fail-closed, appended together under one lock).
- **PR B delta round (2026-12-11; Executor + Wire integrity, delta only): STOP RULE MET.** Each fold's test fails
  with its fold deleted; no reader of the removed cache remains; the restored-summary count holds as summaries only
  grow. NITs only (a restored summary leaving the last-three window is untested; a malformed `summaries` value is
  coerced and tagged restored).
