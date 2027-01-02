# Wiring lens — design review of `docs/experiments/recall_floors_prereg.md` (skeleton v0), 2027-01-02

Charter: [../../DESIGN_REVIEW.md](../../DESIGN_REVIEW.md), wiring lens (real consumers and the real path, right
seams, no hand-composed shortcut that passes while the shipped loop differs). Everything below was read from the
code on this tree (main at `c8662d704` plus the plan commit), not from the design's own statements. No simulation,
LLM call or test suite was run.

**Verdict: four DO-NOT-BUILD, nine SHOULD-FIX, five NIT.** The design is sound in intent and folded most of the
plan-level review. What blocks the build is that it names seams which do not exist yet or are not the seams it
thinks they are: three of the four arms, the runner it plans to build on, the twin's definition, and one instrument
check that cannot be computed.

## DO-NOT-BUILD

### D1. Three of the four arms do not exist, and Stage 2's build list leaves them out

- **What is wrong.** Stage 2 lists "the twin arm, the answer scorer, the stimulus generator". On this tree:
  - `bare_llm`: absent. Only the shared turn policy is merged (`src/maxim/turn/`, B2 PR 1). There is no
    `src/maxim/baselines/`; `scripts/_b4_block.py::RUNNABLE_ARMS` is `("A", "B")`; `scripts/_b4_fence.py::BARE_ARMS`
    names the arms only to refuse them. The loop is B2 PR 2 (#1352), which waits on the `start_simulation_mode`
    decomposition (#1150).
  - `llm_notes`: absent (#1353, B3).
  - An arm selector: absent. `--aut-stack` is B4 build prerequisite 1 (`docs/experiments/b4_exp37_floors_prereg.md`
    §Build prerequisites, #1354).
  - The scripted path refuses it anyway: `src/maxim/cli.py::_SIM_SCRIPT_ALLOWED` is a whitelist, and any option
    outside it (an arm selector, and `--seed`) makes `--sim-script` refuse.
- **Why it matters.** The experiment's stimulus path is `--sim-script` + `--resume-sim` through
  `simulation/campaign_runner.py::run_precampaign_turns`. B4 needs the arms on the cradle's narrated path. Nothing
  on this tree says the arm selector will be accepted on the scripted path, or what `--resume-sim` means for an arm
  with no stores. If that is discovered at build time the arms get hand-wired in the harness, which is the
  shipped-the-pieces shape.
- **Change to the prereg.** Add a §Build prerequisites section naming, with issue numbers: #1150, #1352 PR 2, #1353,
  the arm selector (B4 prerequisite 1), and two items that belong to THIS experiment: (a) the arm selector and
  `--seed` on `_SIM_SCRIPT_ALLOWED`, (b) a stated rule for session 2 of each arm (`full`: `--resume-sim`; notes: how
  the notes file is found and loaded, outside `RESUME_STORES`, since adding a store there fires T1-16's trigger;
  `bare_llm`: a fresh run or a resume that loads nothing, and which). State that the build does not start until
  these are on main.

### D2. "On the existing Exp 63c runner" hides a rebuild

- **What is wrong.** `scripts/o19_rerun.py` runs ONE attempt of ONE campaign per invocation. A campaign is a fixed
  list of phases in `scripts/o19_verdict.py::PROTOCOL` (for 63c: two phases, two script files, the sixteen lines
  also held as literals). Each attempt pushes a git tag marker (`push_marker`), and `MAX_ATTEMPTS` is 3. Its
  completeness checks (`complete_problems`, `exp63_attempt_problems`, `RESUME_STORES`) assume a Maxim AUT with four
  stores. The judge is retrieval-only and reads `enrichment_trace`.
- **Why it matters.** This design is arms × loads × overlap × blocks: many two-session pairs, each with a generated
  script, three of them with no stores. None of that fits "a campaign is one fixed phase list, three attempts, one
  tag each". Built "on" the runner, the result is either a fork of a 1,947-line harness and a 3,857-line judge, or a
  matrix bolted onto an attempt model that refuses it. The plan-level review's F8 ("extend `o19_rerun.py` rather
  than add a new harness") was written without reading the launch code (its own §5 says so); this finding replaces it.
- **Change to the prereg.** Say what is reused and what is new:
  - Reused as is: `scripts/_provenance.py` (`assert_repo_interpreter`, `executed_code_provenance(out_path=)`,
    `harness_run_id`, `spawn_evidence`, `sim_evidence`, `stamp_harness_row`), and from `o19_rerun.py` the fresh data
    home, `check_model_config`, `check_gguf_identity`, `check_chat_format`, the served-model reads, `copy_session`
    with its hostname check, and the turn join (`_enter_times`, `_by_turn`).
  - New: a block/cell matrix with per-cell rows and an attempt rule, generated scripts pinned by a committed
    manifest of content hashes (not literals), per-arm completeness rules, the answer judge. The nearer precedent is
    B4's harness (`scripts/_b4_block.py`, `_b4_launch.py`, `_b4_fence.py`, `_b4_attempts.py`), which already has
    arms, blocks and a row fence.
  - Rough size: harness 800 to 1,500 lines plus tests; judge 600 to 1,000 lines plus tests. This is the largest
    build item and it belongs to this experiment.

### D3. The keyword-log twin has no fixed meaning yet, and the layer rule blocks building it without a copy

- **What is wrong.** "A plain log of what it saw, searched by the same stem-overlap rule Maxim uses" leaves open
  every choice that decides `full` − twin:
  - What is logged. In `full` the store holds one arrival record per script line AND the AUT's own action records,
    which compete on the cue (63c's echo and starvation). A twin that logs only the script lines has no competitor.
  - Which rule. The shipped recall is not the ranker alone.
    `integration/bio_enrichment.py::_query_hippocampus_traced` runs four paths: graph (inert), cue
    (`_rank_by_relevance`), goal, substring. The goal and substring paths fill the three slots when the cue path
    returns fewer. It also excludes the turn's own records and collapses copies (`distinct_copies`).
  - What is rendered. Three records at most, each through `_summarize_episode`: heard text cut at 240 characters
    (`utils/prompt_text.py::RECALLED_WORDS_MAX_CHARS`), inside an untrusted-content frame, with tool, goal and
    outcome parts.
  - What else `full` carries that a log twin does not: ATL ("Related concepts") and NAc ("Predictions from past
    actions") are restored on resume and rendered in the same block.
- **The import problem.** `utils/audit.py::LAYER_RULES["baselines"]` forbids every `BIO_LAYERS` import, and `memory`
  is the first entry. So a twin in `baselines/` cannot call `maxim.memory.text::key_tokens` or `_rank_by_relevance`.
  The way round is a copy of the keying (as the 63c judge does with `o19_verdict.py::c_key_tokens`), and a copy
  drifts unless a pre-run probe pins it (`o19_rerun.py::check_keying`).
- **Why it matters.** A twin that is easier than `full` (no competitors, no cut) turns "what the memory stack adds
  over a searchable log" into a negative number for reasons of the twin's construction. A twin keyed by a copied
  function can silently stop matching Maxim's keying.
- **Change to the prereg.** Define the twin in a table: log contents (recommend: the same lines AND its own action
  text, so the competition matches), search = the shipped `key_tokens` and `_rank_by_relevance` called, not copied,
  with own-turn exclusion and a stated limit and character bound; which of the goal and substring fills it has
  (recommend none, and say the difference is then part of `full` − twin). Decide where it lives: outside
  `baselines/` with a named layer exception, or inside with a port plus a pre-run keying probe. Add a fidelity check
  before freeze: on one committed store, the twin's top-3 for each cue equals `full`'s cue-path ids from
  `enrichment_trace`.

### D4. "Prompts are identical across arms once the memory or notes section is removed" cannot be computed, and is false for `full`

- **What is wrong.**
  - No prompt text is captured anywhere. `models/language/maxim_peer_backend.py::_log_success` logs token counts,
    model, agent and role per call (`peer_backend_call`), never the prompt or a hash of it.
  - `full` has no single "memory section". Recall reaches the prompt through the percept enrichment in
    `runtime/agent_loop.py`, the think tool (`tools/narrative.py`), `agents/exec_agent.py`, and `examine`'s
    "You recall:" lines. The enrichment block (`format_thought_response`) mixes carried content (experience,
    predictions, concepts) with non-memory content (available actions, recent actions).
  - `full` differs outside memory by design: the scene manifest and imagination are steered by carried NAc biases,
    and the AUT runs behind the fear and pain executors (`docs/wiring/cradle-sim-arms-and-resume.md`).
- **Why it matters.** The skeleton makes this an instrument check whose failure voids the block. A check that cannot
  be run either never fires or is satisfied by assertion. Read literally, `full` fails it on every block.
- **Change to the prereg.** Split it in three:
  1. Observable today, every arm: each turn's delivered text equals the script line (the `sim_exec` ENTER line's
     `text_len` and the trace's `cue_text`, as 63c's smoke checks), and the tool roster is the same.
  2. `bare_llm`, `llm_notes` and the twin share one loop, so their prompts should be identical outside the carried
     section. That needs a new capture: a per-call prompt hash with and without the carried section, at the point
     the bare loop builds its prompt. Small (about 50 to 100 lines), part of #1352/#1353's surface.
  3. `full` is declared different by design ("as installed"). Report its prompt tokens per probe turn
     (`peer_backend_call.input_tokens`, filtered by agent) beside the other arms'. Do not gate on identity.

## SHOULD-FIX

### S1. "The per-turn answer from the action log" needs a join the log does not carry

- **What is wrong.** `simulation/report.py::save_action_log` writes timestamp, tool, params, output and credit per
  action. There is no turn index. `ActionRecord.utterance` is deliberately not written; the words sit in `params`
  under whichever key the tool declares as its speech parameter. So a per-turn answer needs a timestamp join to the
  run log's ENTER lines (today only in the smoke: `o19_rerun.py::_enter_times`, `_by_turn`) plus the speech-parameter
  name per tool.
- **A second source already exists.** `simulation/bridge.py::send_and_wait` returns each turn's `response` (the
  turn's utterances) and `timed_out`, and `run_precampaign_turns` saves them as
  `campaign_analysis_<timestamp>.json` at the data home's `sim_reports/` root. That file is outside the session
  directory, is named by wall clock, is not copied by `copy_session`, and its save failure is only logged.
- **Why it matters.** An answer that lands after the turn window (the AUT turn is a 30 s window,
  `sim.aut_turn_timeout_s`) is attributed to the next probe. A turn with two speech actions, or an answer given
  only inside a `think`, has no defined score. A bare arm emits either source only if it runs behind the same
  bridge and executor.
- **Change.** Name one source and the rule: which actions count as the answer, what a turn with none or several
  scores, and that a turn flagged `timed_out`, or an action outside its own turn window, voids the pair (63c's
  smoke rule promoted to a gate) or depends on B4 prerequisite 4 (the action-bounded turn and its `aut_turn`
  stamp). Do not use `report.response_texts` (ten items of 500 characters).

### S2. "Memory tokens rendered per probe turn per arm" is not observable today

- **What is wrong.** `enrichment_trace` records ids, paths and counts, not the rendered text. The text is built by
  the private `_summarize_episode` and `format_thought_response`. `peer_backend_call.input_tokens` is the whole
  prompt.
- **Why it matters.** It is the column that lets a reader compare `full` against a 256-token cap. Recomputed
  offline through a port of the renderer, it is a hand-composed number.
- **Change.** Define it (which of the five sections count; which tokenizer) and pick the source: a new trace field
  holding the rendered block's character and token count, or an offline re-render that imports the shipped
  formatter and is checked against one captured prompt. Note that T1-16's `Re-run on:` names
  `_query_hippocampus_traced` by letter, so a new field goes in `enrich`'s trace or the formatter, not in that
  function, and the trigger walk is written down either way. About 30 lines of `src/`, its own review round.

### S3. "Whether the record was retrieved" is observable, but it is not "the answer was in the prompt"

- **What exists.** `enrichment_trace` gives `memory_ids`, `memory_paths`, `own_ids` and `cue_text` per enrichment.
- **What is missing.**
  - Several enrichments can fire in one turn (percept, think tool, exec agent). The prereg must say which count.
  - A retrieved record can have its answer cut: heard text is bounded at 240 characters, three records render.
  - The answer can reach the prompt with the record not retrieved on the cue path: the goal path fill, ATL concept
    names, NAc predictions, `examine` recall. 63c's smoke lists these as echo channels.
- **Change.** Define "retrieved" as the planted record's id in any trace of the probe turn, and report its path.
  Constrain generated fact lines to fit the 240-character bound with the answer inside it. Either add "an answer
  key appeared in a carried channel other than the record" as a descriptive column, or state it is not measured.
  Add an instrument check that every probe turn has a trace (the novelty gate did not drop the cue).

### S4. The key function is importable; cue overlap defined on cue and fact alone is not what the pipeline ranks on

- **What exists.** `maxim.memory.text::key_tokens` is public (in `__all__`), pure and already imported by 63c's
  replay (`rationale/exp63c-scripted-recall/replay/simcore.py`) together with `_rank_by_relevance` and
  `distinct_copies`. A stimulus generator can call it. No copy is needed.
- **What is wrong.** Overlap "between cue and fact" ignores the rest of the competition:
  - The score is the fraction of the cue's keys a record holds, ties broken by recency. A distractor that "shares
    cue words with the target" ties the target whenever it holds the same cue keys, and the newer record wins. So
    planting order decides the outcome unless it is counterbalanced.
  - Goal words. Arrival records hold no goal; the AUT's records do. 63c needed "every fact line carries a goal
    word" and "each cue's goal keys are a subset of its fact's" to stop echoes winning on recency.
  - Vocabulary. 63c computed a 669-key blacklist (tool outputs, manifest entities, templates) so no planted word
    collided. Generated facts need the same check against a recomputed list.
  - Keying quirks. `normalize_tokens` drops tokens under three characters and mangles some words; answers must
    survive keying, and answer keys are stored as `key_tokens`.
- **Change.** Define each overlap level as a count of shared non-goal keys, computed by the shipped function over
  the cue against EVERY planted line, with generator constraints (goal-word rule, blacklist, distractor tie rule
  with counterbalanced order, keying survival) checked mechanically and by a harness test. About 300 to 500 lines
  with tests; belongs to this experiment.

### S5. The zero-overlap forecast is stated for the ranker, but the pipeline has two more paths

- **What is wrong.** "The ranker returns no record for a cue sharing no stemmed word with it" is true of
  `_rank_by_relevance`. The pipeline then runs the goal path (`recall(query=goal)`) and the substring path until
  three slots are full. A planted line that carries a goal word can surface there, by goal-word overlap and recency.
  And a zero-overlap cue that itself carries a goal word ties every goal-bearing record on the cue path.
- **Why it matters.** The forecast for those cells is "near zero, rising at low load", not "zero". A non-zero
  result there would otherwise be read as recall by meaning.
- **Change.** Forecast every cell through the whole shipped recall (the method of
  `rationale/exp63c-scripted-recall/replay/fidelity.py`: a real Hippocampus and the shipped pipeline), not the
  ranker alone. Say what the replay can forecast: whether the record is rendered for `full` and the twin, which is
  a ceiling on their accuracy. It cannot forecast answers, `bare_llm` or `llm_notes`. The replay's model of AUT
  records used 63b's real records as templates and reads them through an absolute path; for a new script and load
  it needs templates from the shakedown, and the prereg should say the shakedown feeds the replay and nothing else.

### S6. Sampler settings and seeds are neither controllable nor stamped on this path

- **What is wrong.** Temperature is the literal 0.3 in `agents/llm_worker.py` for the AUT; the bare loop's value is
  not yet written. A seed is honoured only by the in-process llama backend
  (`models/language/router.py::_served_call_for`); the owned server is spawned without one. `--seed` is not on the
  `--sim-script` whitelist. The report stamps `global_seed` and no sampler value.
- **Why it matters.** "The same sampler settings" is an assertion nothing checks. The plan-level F4 was not folded
  into the skeleton. B4's committed prereg says the served model's sampling stays unseeded (prerequisite 6a), so no
  open line on main delivers a per-request seed.
- **Change.** Either name the issue that adds a per-call temperature and seed stamp for both loops and make it a
  prerequisite, or write "unseeded; temperature as stamped per arm" into §Arms and §Known limits, and require at
  least a per-arm temperature stamp (small, with #1352).

### S7. The harness's provenance obligations, and what stays attested, are not in the skeleton

- **What the lint requires** (`scripts/lint_harness_provenance.py`, family 1, a spawner of `--sim`):
  `assert_repo_interpreter`; `executed_code_provenance(..., out_path=...)`; the `"record_kind"` literal;
  `env["MAXIM_HARNESS_RUN_ID"]` and `harness_run_id(`; the report found by `find_own_report` or `spawn_evidence`,
  never the newest directory; `sim_evidence(`; no `in_process_code_provenance`; no hand-written `"harness_family"`.
- **What "weak evidence never gates" adds.** Per row, machine-stamped: code under test, model file hash, `n_ctx`
  (set through `maxim config`, checked as `o19_rerun.py::check_model_config` does), chat format. 63c left
  `aut_model_attribution: not_established` and covered it with the S2′ check (every call entry names the pinned
  model). Three things are new here and have no stamp today:
  - The arm. Without B4 prerequisite 1's `arm_effective` stamp the arm label is the harness's word.
  - The carry. `resume_loaded` does not prove it (`docs/wiring/cradle-sim-arms-and-resume.md`). `full` needs store
    digests at save and at load; notes needs the file's hash at write and at load; `bare_llm` needs a check that
    nothing was loaded.
  - Typed aborts. A pair whose session ends on an abort reason is a failed row, never a wrong answer.
- **Change.** Add a §Provenance section listing these, and say which evidence is machine-stamped and which is
  attested, as 63c's OD-c4/c5 does.

### S8. The prereg lint will be satisfied by this skeleton's landing, not by the freeze

- **What the lint does** (`scripts/lint_prereg_precedes_data.py`):
  - `token_of("recall_floors_prereg.md")` is `recall`. No other prereg or data entry has that token today. Data is
    governed only if its entry under `docs/experiments/data/` starts `recall_`.
  - It times when the prereg FILE first reached main on the first-parent chain. This skeleton will reach main long
    before the freeze. In-place edits after that are only a NOTE. So the lint passes for any data written after the
    skeleton merges, frozen or not.
  - Entries named `dry_run`, `dryrun` or `nonfrozen` are skipped; a `.jsonl` with no numeric `ts` fails; a record
    with `working_tree_dirty_src_scripts: true` and no `allow_dirty` fails.
- **Change.** State the data directory name (`recall_floors/`), the shakedown's name (containing `dry_run`), and
  that the freeze is bound by hash: the harness and judge pin the prereg's blob, as 63c does
  (`o19_verdict.py::bound_blobs`). List the evidence-gate entries owed before the first row: a verdict kind in
  `docs/experiments/evidence_pass_table.json`, its entry in `scripts/_evidence_records.py` (the verdict-kind set and
  `COMPLETE_RULES`), numeric `ts` on every row.

### S9. The notes arm's write and read seams are undefined for this path

- **What is wrong.** "Writes once at session end" needs a session-end model call in a loop that does not exist. The
  skeleton does not say what the writer sees (the whole session's lines, or whatever the loop's context still holds
  at the end; at the high loads an 8,192-token window may have dropped early facts), how the 256-token cap is
  enforced (which tokenizer; cut or refuse), or where the notes enter session 2's prompt.
- **Why it matters.** If the writer sees a truncated context, the notes arm is capped by the window, not by the
  cap, and the load curve measures the wrong limit. `docs/wiring/session-end-seams-per-runtime.md` is the standing
  warning: a session-end behaviour must name its runtime and instance and be proved through that runtime's real
  teardown.
- **Change.** Cite #1353's design for the three points or define them here, and add an instrument check that the
  writer's input contained every planted line. The seam belongs to #1353; the recall-specific notes prompt belongs
  to this experiment.

### S10. Several probes in one session interact in `full` and the twin only

- **What is wrong.** Each probe's answer becomes a new record in `full` (and in a twin that logs its own text).
  Later probes then compete against those records, and a restated fact wins ties on recency. `bare_llm` and a
  read-only notes arm have no such interaction. 63c handled it with "each fact is cued once, before any later cue
  reuses its words" and by moving the first cue behind a control so the new pool was not empty.
- **Also.** `--sim-script` requires the script length to equal `--sim-max-turns`, and the record unit is one script
  line, so load sets session length: a 40-fact load is a 40-turn session 1 at one AUT turn per line.
- **Change.** State the session shape per load (lines per fact, turns per session, probes per session) and the
  probe-order rule (disjoint keys across probes, order counterbalanced, first probe not on turn 1 or 2), and include
  it in the replay. Give the expected wall time per pair.

## NIT

- **N1. "The same report builder"** is `simulation/report.py::build_report`, built by the orchestrator. It holds
  for the bare arms only if they enter at the AUT seam. Name it and the condition.
- **N2. "`full` as installed by default"** should read "the rig's resolved configuration, stamped": 63c checks
  `memory.strategy` resolves to `access_based`, imagination and the scene manifest stay on, and the committed local
  runs used the hash-embedding fallback.
- **N3. Plan-level folds.** F1, F2, F5, F6 and F7 are folded. F3 is partly folded (own notes tuning: yes; "recall
  results never feed B4's stages": missing). F4 is not folded (S6). F8 is replaced by D2.
- **N4. The goal string.** `--sim-script` refuses a goal that selects an arc, and the goal's keys are in every AUT
  record. Pin the goal and list its keys in the prereg.
- **N5. A `docs/wiring/` entry is owed** after the fold: what crosses the session boundary in each arm, and the
  four recall paths behind "the ranker".

## Where a hand-composed path would pass while the shipped loop differs

| Shortcut | What it would hide |
|---|---|
| A twin keyed by a copied stem function | Keying drift against `memory/text.py` |
| A twin that logs only script lines | The competition from the AUT's own records that `full` faces |
| A forecast from `_rank_by_relevance` alone | The goal and substring fills, the own-record exclusion, the novelty gate |
| Offline replay with `bypass_gate=True` (as 63c's fidelity check) | A probe the novelty gate drops in the live loop |
| Arms wired in the harness, not at the AUT seam | A different bridge, executor chain, report and action log per arm |
| Scoring from `report.response_texts` | Answers past the tenth, or past 500 characters |
| Memory tokens from an offline port of the renderer | The frame, the cut and the other four sections of the block |
| `o19_rerun.py`'s `mock_phase` as the dry run | It fabricates sessions; it proves the judge, not the loop |

## Exists / partly / absent

| Item | Status | Where |
|---|---|---|
| `bare_llm` arm | Absent (policy only) | `src/maxim/turn/`; no `src/maxim/baselines/`; `scripts/_b4_block.py::RUNNABLE_ARMS`; #1352 PR 2 |
| `llm_notes` arm | Absent | #1353 |
| Keyword-log twin | Absent | this experiment |
| Arm selector on a sim | Absent | B4 prerequisite 1; `cli.py::_SIM_SCRIPT_ALLOWED` would refuse it |
| Same report builder for every arm | Partly: exists for `full` | `simulation/report.py::build_report`, `run_provenance` |
| Scripted sessions, no narrator call | Exists | `cli.py::_sim_script_turns`; `campaign_runner.py::run_precampaign_turns` |
| Resume across sessions (`full`) | Exists | `--resume-sim`; `o19_verdict.py::phase_argv`; hippocampus, NAc, EC, ATL restored |
| Runner for a factorial block design | Absent | `o19_rerun.py` is one fixed campaign per attempt (D2) |
| Write at session end (`full`) | Exists | `runtime/bio_integration.py::end_bio_session` → hub lightweight end; `report.py::save_aut_state` |
| Ranker | Exists | `memory/hippocampus_retrieval.py::_rank_by_relevance`, `distinct_copies` |
| Key function, importable | Exists, public | `memory/text.py::key_tokens`, `content_tokens` |
| Render into the prompt and its cap | Exists | `bio_enrichment.py::_summarize_episode`, `format_thought_response`; three records; 240 characters |
| Per-turn answer text | Partly | `actions.jsonl` params (no turn index); `bridge.py::send_and_wait` response, saved outside the session directory |
| Memory tokens rendered per turn | Absent | trace has ids and counts only |
| Whether the record was retrieved | Exists (`full`) | `enrichment_trace`: `memory_ids`, `memory_paths`, `own_ids` |
| Prompt capture or diff seam | Absent | `peer_backend_call` has token counts only |
| How notes enter the prompt | Absent | #1353 |
| Sampler control and stamp | Absent | literal 0.3 in `agents/llm_worker.py`; no stamp |
| Seed reaching the model | Absent on the served path | `router.py::_served_call_for`; `--seed` not whitelisted for `--sim-script` |
| Harness provenance helpers | Exist | `scripts/_provenance.py`; lint family 1 |
| Model, `n_ctx`, code stamps | Exist | `report.py::run_provenance`; `aut_model_attribution` stays `not_established` |
| Arm stamp, carry proof | Absent | B4 prerequisites 1 and 5 |
| Prereg lint coverage | Partly | token `recall`; times the file's landing, not the freeze (S8) |
| Offline forecast method | Partly | `rationale/exp63c-scripted-recall/replay/`; retrieval only, 63b templates, absolute path |

## What I verified

Read on this tree:
- The design, the parent plan, the plan-level wiring review, the charter, the five named `docs/wiring/` entries.
- The 63c prereg and its replay README; `scripts/o19_rerun.py` (docstring, `spawn_phase`, `_run_phases`,
  `check_keying`, the function outline); `scripts/o19_verdict.py` (`PROTOCOL["63c"]`, `phase_argv`, `MAX_ATTEMPTS`,
  `RESUME_STORES`, `c_key_tokens`, `bound_blobs`).
- `memory/hippocampus_retrieval.py::_rank_by_relevance`, `distinct_copies`; `memory/text.py::key_tokens`,
  `content_tokens`, `settle_key`.
- `integration/bio_enrichment.py`: the gate in `enrich`, the trace, `_query_hippocampus_traced`,
  `format_thought_response`, `_activate_rendered`, `_summarize_episode`; its callers by grep.
- `simulation/report.py::save_action_log`; `simulation/sinks.py` (the action record);
  `simulation/campaign_runner.py::run_precampaign_turns`; `simulation/bridge.py::send_and_wait` (signature and the
  response line).
- `models/language/maxim_peer_backend.py::_log_success`; temperature literals in `agents/llm_worker.py`.
- `cli.py::_SIM_SCRIPT_ALLOWED`; `utils/audit.py` (`BIO_LAYERS`, the `baselines` and `turn` rules).
- Both lints' rule text and `token_of`/`parent_token`; the prereg and data listings for a token collision.
- Greps over `src/` and `scripts/` for `bare_llm`, `llm_notes`, `aut-stack`, prompt capture and sampler stamps.

Not verified:
- Whether importing `maxim.memory.text` alone loads the wider bio packages (it decides D3's options).
- The full text of T1-16's `Re-run on:` list beyond the lines grep returned.
- Whether `_url_scrubbed` shortens long `params`.
- That the novelty gate passes every scripted line (63c's prereg says the addressed path does; I did not trace it).
- B4's v7 draft, which is not on this tree; I used the committed B4 prereg.
- Anything at run time: nothing was executed.

## Decisions I interpreted

- I rated D2 DO-NOT-BUILD "as worded" because the stage text sets the build's scope; the owner may prefer to treat
  it as a scope correction.
- I took "the existing Exp 63c runner" to mean `scripts/o19_rerun.py` with `scripts/o19_verdict.py`.
- I took "the shipped key function" to mean `maxim.memory.text::key_tokens`, and "stemmed non-goal key" to mean a
  cue key not in `key_tokens(goal)`, as 63c's tables do.
- I assumed the bare arms are meant to run inside `start_simulation_mode` behind the same bridge (the plan's AUT
  seam), not as a separate script loop.
- I recommended that the twin log its own action text and take no goal or substring fill. Both are design choices
  for the owner and the confounding lens, not wiring facts.
- I treated a new trace field and a prompt-hash capture as acceptable `src/` changes for this experiment. Whether
  either fires T1-16's re-run trigger is an owner call after the trigger walk.
- Size estimates are mine, from the sizes of the 63c and B4 harness files, and are rough.
