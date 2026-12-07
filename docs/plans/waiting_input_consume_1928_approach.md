# #1928 approach: no observation text waits in a slot a later tick can overwrite

Status: v5, design pass COMPLETE: delta round 4 met the stop rule in both lenses (Executor, Wire integrity). Its NITs are build instructions, listed in the folds log. v1 (a declared `consumes_waiting_input` consumer, plus a merge that kept a falsy `cli_input`) went through two review lenses: Executor (DO-NOT-BUILD) and Wire integrity (SHOULD-FIX ×4). Both named the same root cause and the same fix; see the folds log. It is now based on main (#1729 merged as #1936). Label `silent-wrong`.

## Defect (corrected in v2)

#1414 leaves a typed or observed text that does not address the agent in `state.data["cli_input"]`. A text does not address the agent when the observation's source is not in `loop_perception.ADDRESSED_SOURCES`: for example `minecraft`, `vision` or a scenario source. The text waits there, with its `cli_input_field` and `cli_input_origin`, until §3's `PerceptionAgent.propose_intent` publishes it and pops the set. The agentic loop skips §3 while a proposal or an LLM answer is pending, and every merge replaces the set. **Any** later merge that carries a `cli_input` key therefore loses the waiting text before memory hears it. That covers:

- a falsy key: `ReachyEnv.observe`/`step` when the cli log has no new line (its observations carry no `source`, so its cli-log text is addressed operator input; it sends None only when there is no new line);
- a **truthy** key, which is the common case: `SimulationAdapter.next_observation` turns every vision or scenario percept with content into a non-addressed `cli_input`; minecraft chat bursts; and a content percept followed by the narrator's line.

The None erasure is the falsy subset of a one-slot design whose consumer the loop skips (Executor 1, Wire 2).

The slot also produces two more defects that the same fix removes:

- **Double turn.** The text is already TAKEN as the tick's `UserInput` at §1.2 (`take_user_input`). When it survives to §3, `process_observation` stamps the percept `source="cli"`, and `ExecAgent._on_percept` fires `_trigger_proposal(urgent=True)` for words already handled. Only the `processed_cli_inputs` deque (20 entries) stops a second submission (Executor 3, Wire 4).
- **An unbound follow-up text.** `ReachyEnv.step` returns `observe()`, which advances the cli-log tail. An operator line typed during a tool run lands in the slot through the follow-up merge. It skips `take_user_input` (no arrival publish, no deferred FIFO, not read as a prompt answer) and reads UNKNOWN. Today the next tick's None erases it, so the line is lost (Wire 1).

## Design

**Publish every observation text when it arrives, and keep no waiting slot.** `take_user_input` already holds each tick's observation text as an entry in `arrivals`, with its bound `source` (`loop_perception._entry`); the entry stays the origin's only home. v2:

1. **`_publish_arrival` publishes non-addressed text too, as observed content, never as `cli_input`** (v3: Wire delta 1, Executor delta 1).
   - `PerceptionAgent.publish_arrival` gains a required keyword `addressed: bool`. For an addressed arrival nothing changes (`obs["cli_input"] = text`). For a non-addressed one, the percept is built by `process_observation` over a MINIMAL obs (only `maxim_runtime`; never `latest_transcript_record` or `latest_vision_event`, and no `cli_input`), and its words go in `percept.content`. So a stale transcript can never be encoded in place of the words, raise `has_maxim`, or advance `_last_chunk_index` (which would cost §3's real voice percept its wake word), and no unrelated detections attach (v4: Executor delta-2 1, Wire delta-2 NIT). So it gets no `has_maxim_keyword`, no salience boost to 0.9, no `_detect_hard_override` (a game chat line "time to sleep" can never become `request_sleep`), and no `cli_input`, which means `MemoryAgent._on_percept` never appends it to `_cli_inputs`. Its publish therefore never adds it to `_cli_inputs`: the publish alone puts nothing in `loop_submit`'s held-input fold or new-CLI scan and evicts no operator line from the 20-entry deque. Once TAKEN, it is the tick's input exactly as before (`store_user_input` → `record_command`), unchanged by this design (build fold, code review round 1, Executor 2). Memory still hears it through the hippocampus capture and the substrate: `MemoryAgent._on_percept` encodes `content["transcript"] = raw_transcript_text or content` and `has_content` passes the capture floor; `memory_hub.on_percept_received` reads `transcript_chunk or content`. Staged episodic formation (`_begin_memory_formation`) still needs salience or `has_maxim_keyword`, which a world line usually lacks, as for any other world percept: owner-visible change 6. When it does run, the words go in `Perception.observations["text"]` (v5), never in `cli_input` or `transcript`, which every consolidation reader counts as user input (`memory/strategies.py`, `hippocampus_consolidation.py`, `types.py`'s `had_user_input`). `EpisodicMemory.input_text` and `text_fields` already read `observations["text"]`, so recall and search find the words. No persisted shape changes.
   - **An override that predates `addressed=` is fail-closed** (v4, Wire delta-2 SHOULD-FIX). `_publish_arrival` passes `addressed` only when `accepts_keyword(publish, "addressed")`; an override that does not accept it is called for ADDRESSED arrivals as today and is NOT called for non-addressed ones (never handed world text as plain `text`, which it would build as `cli_input`). `Agent.publish_arrival` and `MaximAgent.publish_arrival` (forwarding to `self.perception`) take it as a required keyword. A test pins an `_Old`-style fake.
   - The entry's `own_capture_id` is set from the publish for non-addressed entries too, so `bio_enrichment`'s own-capture exclusion still works when a non-addressed taken input enriches (Wire delta-2 NIT).
   - The entry keeps two separate fields: `addressed` (the addressing words, as today, which drive `UserInput.addressed` and D5's always-enrich) and a new `published` (the words to publish). Non-addressed text sets only `published`, so D5 is never turned on for it (Executor NIT).
   - `_entry` gains a `channel` field: `"cli"` / `"voice"` for addressed input; for non-addressed, the observation's `source` (`minecraft`, `vision`, …).
   - `PerceptionAgent.publish_arrival(..., source=channel, origin=...)` stamps `percept.source = channel`. That is unchanged code: it already takes `source`.
   - A non-addressed percept is therefore not `"cli"`, and `ExecAgent._on_percept`'s urgent trigger does not fire for words the loop has already taken. The `"comms:"` prefix trigger is unaffected, because no observation source starts with `comms:`, and a test pins that.
   - Salience is unchanged (D5: being addressed is decided by source). Addressed text keeps `"cli"` / `"voice"` exactly as today.
2. **The observation's `cli_input` set is popped at arrival, by identity and not by content.** `take_user_input` pops `cli_input` / `cli_input_field` / `cli_input_origin` from `state.data` whenever this tick's observation carried a truthy `cli_input`. It does that unconditionally, for addressed and non-addressed text alike, because the entry now owns the text. That replaces `_publish_arrival`'s content-equality pop, which could pop a different tick's copy (Executor 4).
   - `take_user_input` stops writing `state.data["cli_input_origin"]`. Nothing at §3 reads a waiting text any more, so the sibling key, the #1729 gate's widest risk surface, is gone from the agentic loop.
3. **§3 no longer sees a typed text.** `PerceptionAgent.propose_intent` still publishes its per-call percept (vision, transcript file, idle), unchanged. In the agentic loop `state.data` never holds a `cli_input` when §3 runs, so its `cli_input` branch (the #1414 pop) only runs under `run_agent_loop`, which runs §3 every tick and is not changed (its embedders keep "the next text or None replaces it").
4. **The agentic loop's follow-up merges strip `cli_input` / `cli_input_field`** before `state.update` (`_run_agentic_loop_body` and `tool_dispatch.execute_and_learn`, through one helper `loop_perception.followup_without_input`).
   - A follow-up is a tool's world result, not an input channel. When the strip drops a TRUTHY text (an embedder `Environment.step` returning one), it logs ONE deduped WARNING per environment type (keyed on `type(environment).__qualname__`) naming the dropped key, never silently (Executor delta 2). A follow-up `[ACTION_FOLLOWUP` already travels through `ctrl.pending_action_followup`, never through the slot.
   - Stripping alone would still lose the operator's line (Wire 1), because `ReachyEnv.step` has already advanced the tail. So `ReachyEnv.step` reads the world without consuming the cli-log tail: it returns `observe(consume_input=False)`, which omits the `cli_input` key and neither reads nor peeks at the tail (a peek would hand `run_agent_loop` the line twice; Wire delta NIT). This also fixes `run_agent_loop`, where a line consumed by `step` was erased by the next observe. The next tick's `observe()` then delivers that line through `take_user_input` as OPERATOR, where it can answer a prompt.
5. **`RuntimeState.update` is unchanged**: the #1729 coherence rule and the origin drop stay. Its docstring's "#1928, scoped out" line now points to this design.

## How each input could lie (adversarial pass)

| Input | Lie | Answer |
|---|---|---|
| Observation `source` used as the percept channel | A sim source spelled `cli`, `voice`, or `comms:x` | `cli` and `voice` are in `ADDRESSED_SOURCES`, so that text is addressed: today's behaviour. A `comms:` source would trigger an urgent proposal; non-addressed channels starting `comms:` are rewritten to `observed:<source>`, and a test pins it. |
| The entry's `source` (origin) | — | Unchanged #1729 binding, carried in the entry; no state key. |
| A restored `save_json` state holding `cli_input` | An old text published as new | Nothing in the agentic loop reads `state.data["cli_input"]` any more, so it is inert. `RuntimeState.load_json` pops the set together with `_forget_origins` (Executor 5). |
| `process_observation` raising inside `publish_arrival` | A poison pill; a raise escaping `take_user_input` after it popped the loop-reply, pending-cli and voice slots loses them | The set is popped before publishing (item 2), so a raise cannot re-fire. v3: `_publish_arrival` had NO exception handling (v2 was wrong); the call is guarded with the Stage-1 `log_swallowed_exception(..., site=...)` form so the arrival still enters `arrivals` and the deferred FIFO, unpublished but logged. This was pre-existing for addressed text and is now widened, so it is fixed here (Wire delta NIT). |
| The robot (`CaptureManager`) | — | Published at arrival like everywhere else. The robot's non-addressed text used to be dropped unpublished; now memory hears it. That is the #1414 intent, and it is listed for the owner. |
| An embedder agent with no `publish_arrival` | — | Unchanged capability probe: nothing published, set still popped. Same as today's addressed path. |

## Behaviour changes the owner can object to

1. Non-addressed observation text, such as a sim's vision content, game chat or scenario lines, is now published to memory when it arrives, under its own source. It used to be published only if it survived until §3, and then stamped `"cli"`.
2. A non-addressed text no longer triggers ExecAgent's urgent proposal: neither `_on_percept`'s `"cli"` branch, nor its `has_maxim_keyword` branch, nor `propose_intent`'s `current_percept.source == "cli"` trigger. The salience and novelty triggers still apply. The double turn is gone, and a world line can no longer raise a hard override.
4. Provenance: `utils/prompt_text.py::provenance_of` treats `OPERATOR_SOURCES = {"cli"}`, so sim text that §3 used to stamp `"cli"` now renders as EXTERNAL. That is stricter.
5. World text's arrival publish no longer puts it in `loop_submit`'s held-input fold (before, it rode the fold only when it survived to §3). Once taken, it is the tick's input as before.
6. Non-addressed text no longer counts as `had_user_input` in consolidation (`memory/strategies.py`), and gets staged episodic formation only when salient, like any world percept.

**Also fixed here (known cause, small): the addressed `DEFERRED_INPUT_SLOT` double submit.** The skip lives in the ONE shared predicate, `loop_controller.is_unread_input(line, processed_cli_inputs, waiting=...)`, used by all three readers of the deque: `loop_submit._scan_context_inputs`, the #1048 follow-up fold `loop_submit._take_deferred_inputs`, and the #1451 re-plan `loop_controller._unread_inputs`. `waiting` is the set of `str(entry["addressed"]).strip()` over `state.data["pending_deferred_input"]` (the published form that reaches `context.cli_inputs`, not the raw `entry["text"]`), built by one helper `loop_perception.waiting_input_texts(state)` and threaded to the two callers that lack `state` today. A waiting arrival is then submitted once, when it is taken (v5: both lenses' delta-3 SHOULD-FIX 2).
3. `ReachyEnv.step` no longer consumes the cli-log tail; the next tick reads it. In `run_agent_loop`, the episode snapshot after a step keeps the tick's `cli_input` (step no longer returns `cli_input: None`).
7. The context scan moved onto the shared `is_unread_input`, so it now also skips `[ACTION_FOLLOWUP` lines (pinned by a test). `waiting` matches by the stripped words, so an identical text heard again is held until the waiting entry is taken (dedup by text is pre-existing).
8. `_publish_arrival`'s guard logs a raising publish (Stage-1) instead of raising, on the addressed path too.
9. Only an arrival percept (`Percept.observed_arrival`, set by `publish_arrival(addressed=False)`, never on the wire or restored) gets `observations["text"]` at formation; comms, telemetry and interoception percepts form as before. Its `sensory.submodality` is `"observed"` (no reader keys on `"transcript"`).

## Tests (red first, each deletion-probed)

- **The composed red test** (Executor's minimal test), written `xfail(strict=True)` on today's code. A sim `{"source":"minecraft","cli_input":"zombie spotted"}` arrives, then `store_user_input`, so §3 is skipped. A second tick follows, in two variants: (a) `cli_input: None`; (b) a vision `{"cli_input":"a tree"}`. Assert that memory received a Percept "zombie spotted" with origin SIM and source `minecraft`.
- No urgent `ExecAgent` proposal fires for a non-addressed arrival; the addressed `"cli"` arrival still triggers it.
- A non-addressed arrival "time to sleep" produces no `has_maxim_keyword`, no `hard_override` and no `MemoryAgent._cli_inputs` entry, yet memory encodes its content.
- Twenty non-addressed arrivals during a pending plan do not evict an addressed line from `_cli_inputs`. A line waiting in `DEFERRED_INPUT_SLOT` is not submitted twice.
- A truthy follow-up `cli_input` from an embedder environment is stripped with one WARNING.
- `publish_arrival` raising: the arrival still enters the deferred FIFO, and the other slots are not lost.
- A state carrying `latest_transcript_record` "maxim stop" with a new chunk index: a non-addressed arrival leaves `_last_chunk_index` unchanged, sets no `has_maxim_keyword`, and encodes its own words.
- An `_Old` override without `addressed`: called for an addressed arrival, not called for a non-addressed one.
- Non-addressed `own_capture_id` is set.
- The deduped strip WARNING fires once across two drops from one environment type.
- None of the three readers (scan, follow-up fold, re-plan) submits a text waiting in `DEFERRED_INPUT_SLOT`; it is submitted exactly once, when taken.
- A salient non-addressed line forms an episode whose `input_text` is its words and whose consolidation `had_user_input` is False.
- The same text arrives through `pending_cli_input` while a non-addressed text is in the same tick: both are published, nothing is popped by content.
- A restored state containing `cli_input` publishes nothing.
- A follow-up merge leaves `state.data` without `cli_input`; `ReachyEnv.step` leaves the tail for the next `observe()`.
- `run_agent_loop`: existing tests unchanged.
- Update the #1729 grep test that pins the writers of `cli_input_origin`: the writers are now `bind_agent_loop_input` only.

## Residuals

- `ReachyEnv`'s tail reads only the last line, so two lines typed between observes lose the first. This is pre-existing and recorded, not widened (Wire delta NIT).
- On the robot, a typed line is written both to `pending_cli_input` and to the cli log that `ReachyEnv` tails (`input_handlers.py::_handle_cli_text`), so it is double-delivered when the `CaptureManager` build failed. This is pre-existing and unchanged by v2: the tail read now happens on the next tick instead of being lost.

## Folds log

- **v1 → v2:** Executor 1 + Wire 2 (same root cause: the one slot, truthy overwrite) → publish at arrival, no slot. Executor 2 (silent declaration) → no declaration. Executor 3 + Wire 4 (double turn) → channel, not `"cli"`. Executor 4 (content pop) → identity pop. Executor 5 (restored text) → inert + pop on load. Wire 1 (follow-up leak) → strip + non-consuming `step`. Wire 3 (poison pill) → pop before publish. NITs: docstring, defect text, residual line.
- **Delta round 4 (stop rule met), NITs carried into the build:** `waiting` is a REQUIRED keyword-only parameter of `is_unread_input` (a forgotten thread fails loudly), and the tests that use the old signatures are updated (`test_held_finish_replans_1451.py`, `test_narrator_reliability.py`, including its source-text pin of the `_take_deferred_inputs` call); `waiting_input_texts` skips entries whose `addressed` is empty; the `EpisodicMemory.text_fields` docstring stops saying that no capture writes `observations["text"]`.
- **v4 → v5:** both lenses (cross-confirmed): formation text goes in `observations["text"]`, not a user-input field; the deferred-slot skip moves into the shared `is_unread_input`, comparing the stripped `addressed` text.
- **v3 → v4:** Executor delta-2 1 + Wire NIT (stale transcript) → minimal obs. Wire delta-2 SHOULD-FIX (`addressed=` and old overrides) → fail-closed skip. Executor delta-2 2 (formation) → owner change 6 + `content` fallback in formation's `Perception`; symbol cite fixed. NITs: own_capture_id, deferred double submit fixed here, Stage-1 guard, qualname dedup.
- **v2 → v3:** Wire delta 1 + Executor delta 1 (non-addressed text built as `cli_input`: has_maxim, hard override, `_cli_inputs` flood) → `addressed=` on `publish_arrival`, words in `content`. Executor delta 2 (silent strip) → deduped WARNING. NITs: `addressed`/`published` split, ReachyEnv defect wording, wider trigger list, `consume_input=False` omits the key, `_publish_arrival` guard, last-line residual, provenance change listed.
