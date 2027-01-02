# Recall against floors: BIO-FAITHFUL lens (design review of `docs/experiments/recall_floors_prereg.md`, skeleton v0, 2027-01-02)

Charter: [DESIGN_REVIEW.md](../../DESIGN_REVIEW.md). The question for this lens: does the design test the mechanism's
real job and not a caricature, does the manipulation respect how the memory systems work, and does the metric measure
the mechanism's purpose.

Read: the skeleton, its parent plan ([evaluation_1_4.md](../../../plans/evaluation_1_4.md)), the plan-level
bio-faithful report ([rationale/evaluation-1-4/bio-faithful.md](../../../plans/rationale/evaluation-1-4/bio-faithful.md)),
[Exp 63c](../../exp63c_scripted_recall_prereg.md) and its bio-faithful lens, `docs/agents/bio-memory.md` (sections 1
to 3 in part and section 5; see "What I verified"), and the code listed there. I ran no probe, no simulation and no
test. Every statement about behaviour below comes from reading code.

**Verdict: DO NOT BUILD from v0. Three findings block; each has a paper-only fold.** The paradigm itself is sound.
Planting a stated fact and asking for it later is the job the shipped cue path was built for (#1444: "a fact the user
stated" must reach a later prompt), so it is not a caricature of the shipped path. It is a narrow exercise of
"episodic memory" as a whole, and the skeleton must say which part it exercises. The three blockers are: the `full`
arm is described as the default install but the named runner does not run the default install's session end; the
overlap and load factors are defined against the fact alone while the shipped path ranks over the whole carried store
for three places through four retrieval routes; and nothing proves each fact was stored, so an encoding or render
failure would be scored as a recall loss and move a ledger row.

## Did the skeleton fold the plan-level review?

| Plan-level finding | In skeleton v0 |
|---|---|
| D1 cue tiers by stem overlap with the shipped key function, zero-key forecast | Folded. The forecast's content is wrong as written (DO-NOT-BUILD 2) |
| S1 load swept across the cap, memory tokens per arm | Folded |
| S2 keyword-log twin | Folded as an arm, not specified (SHOULD-FIX 1) |
| S3 retention interval, and the open question "does the sim path end full or lightweight" | Deferred to 1.4.x under Known limits. The open question was not answered. I answered it: lightweight (DO-NOT-BUILD 1) |
| S4 tier column | Not in the skeleton (SHOULD-FIX 7) |
| S5 mechanism wording, `full` defined, rank-level retrieval beside the answer | Partly. "Whether the record was retrieved" is there. `full` is defined only in the parent plan |

## DO-NOT-BUILD

### D1. `full` is "Maxim as installed by default", but the named runner runs a different composition, and the recall routes that count are not named

**What is wrong.**

1. Stage 2 builds "on the existing Exp 63c runner". That runner is the goal-string sim path with `--resume-sim`. On
   that path the loop's session ends **lightweight**: `runtime/bio_integration.py::BioSession.resolved_consolidation`
   returns `"lightweight"` when the run is a sim and the caller passed no override, and the docstring says only the
   Minecraft harness and a persistent handle pass `"full"`. A lightweight end saves the stores and runs no sleep, no
   promotion and no ATL or Angular Gyrus consolidation (`integration/session_end.py::end_session`, phase c is "full
   only", per the brief). A user's default install (console, chat, `maxim.create.agent`) ends full. So the arm the
   skeleton names and the arm the runner runs differ exactly at consolidation.
2. The resume restores four AUT stores by plain `load()`: hippocampus, NAc, EC and ATL
   (`simulation/sim_aut_build.py::_restore_aut_from_session`, the `paths` dict). The SCN is saved
   (`simulation/report.py::save_aut_state`) and I found no SCN restore in that function. I did not trace whether
   another site restores it; treat "the SCN's state does not cross the session boundary on this path" as likely and
   to be confirmed by the wiring lens.
3. "All arms: the same model, tools" is undefined for the tools that read Maxim's stores. `memory_recall`
   (`tools/introspection.py::MemoryRecallTool`) calls `Hippocampus.recall(query=..., collapse_copies=True)` with a
   query **the model words** and a limit up to 20. `think` (`tools/narrative.py`) runs the enrichment pipeline on the
   model's own text. Either the bare and notes arms carry tools with nothing behind them, or `full` runs without its
   own deliberate-recall tools. Neither is stated. This matters most in the zero-overlap cells: a model that restates
   the question in other words through `memory_recall` can turn a zero-overlap cue into an overlapping query, so the
   forecast "a loss for `full`" holds only for the automatic cue path.

**Why it matters.** The table's mechanism column must state code fact. "As installed by default" would print
consolidation as on the path when it did not run, and the first-read conclusion ("Maxim's memory, with sleep and
semantic consolidation, did X") would be false. The tool question changes what the zero-overlap and never-planted
cells measure.

**Change to the prereg.**

- Replace the `full` row with a path definition: "the default memory configuration (no `[semantic]` extra,
  `memory.strategy=access_based`, `MAXIM_SUBSTRATE_PATH` unset) on the scripted sim path with a resume; the session
  ends lightweight, so no sleep, promotion or ATL/AG consolidation runs between the sessions". State the restore set.
- Owner decision, before freeze, recommended option first: (a) keep the lightweight end and state it (no engine
  change, the recall row claims nothing about consolidation); (b) pass the full end on this path. Under (b) sleep
  runs but I forecast it changes nothing on the measured path at this retention interval (SHOULD-FIX 6), so (b) buys
  an honest "ran, inert" line and costs an engine change. I recommend (a).
- Name the recall routes per arm. Recommended: the automatic cue path is the measured route in every `full` cell;
  `memory_recall` and `think` are either removed from every arm's tool list, or kept in `full` only and every call
  is logged and reported per probe turn, with the zero-overlap forecast split into "automatic route" and "any
  route". Which of the two is an owner decision; the first gives the cleaner forecast.

### D2. Overlap and load are defined against the target fact; the shipped path ranks the whole carried store for three places through four routes, so the cells do not mean what the forecast says

**What is wrong.** The skeleton defines cue overlap as shared stemmed non-goal keys "between cue and fact", and
forecasts that in zero-overlap cells "the ranker returns no record". The path that puts text into the prompt is not
the ranker alone. It is `integration/bio_enrichment.py::BioEnrichmentPipeline._query_hippocampus_traced`:

1. **Graph route**: inert in production (its own docstring; `apply_hebbian_on_close` is Dormant).
2. **Cue route**: `recall(query=<the whole cue text>, limit=5, collapse_copies=True)`, so
   `memory/hippocampus_retrieval.py::_rank_by_relevance` scores every carried and new record by the fraction of the
   cue's keys it holds, drops zero scores, breaks ties by recency, and the first three fill the result.
3. **Goal route**: if fewer than three surfaced, `recall(query=<active goal>)` fills the rest with records holding
   any goal key.
4. **Substring route**: if still fewer than three, `search_by_content(<cue text>)`.

The result is cut to three, and `format_thought_response` renders three. Consequences the skeleton does not state:

- **Any cue key counts, not only the keys shared with its own fact.** A template word that is not a stop word
  ("code", "colour", "told", "earlier", "remember") and that appears in other session-1 lines, in the model's own
  session-1 replies, or in earlier session-2 probes gives those records a non-zero score. A "zero-overlap" cue built
  from a shared template then surfaces the three most recent records holding the template word.
- **So overlap interacts with load through the three places.** With a shared template word and three or fewer
  carried facts, a zero-overlap cue can render its target by recency fill. Above three it loses by serial position.
  That is neither "the ranker returns no record" nor a property of meaning-level recall.
- **The goal route fills empty places.** A percept arrival is captured with `state={"source": ...}` and no active
  goal (`agents/memory_agent.py::MemoryAgent._capture_to_hippocampus`), so by my reading a planted line holds goal
  keys only if its own words share them; loop-action records carry the active goal (`EpisodicMemory.content_tokens`
  adds `context.active_goal`). A fact or cue that shares a word with the session goal changes which records fill.
- **The carried store is not the script.** It holds the model's own session-1 replies and tool records. A session-1
  restatement of a fact ("Noted, the vault code is ...") is a second record holding the answer, with different words
  and therefore no copy collapse (`EpisodicMemory.copy_key` compares the same words, tool and outcome). Exp 63c's
  lens made the same point about controls (its S1).
- **Maxim's load variable is not the number of facts.** The store cap is 10,000 records
  (`memory/hippocampus.py::HippocampusConfig.max_nodes`); no planned load approaches it, and no eviction runs. What
  limits `full` is the count of records that tie or beat the target on the cue's keys, against three places. Facts
  with unique discriminating keys leave `full` flat across the whole load sweep at full overlap; facts whose
  distractors "share cue words with the target" (Stimuli) tie it, and then recency alone decides.

**Why it matters.** Each cell's forecast is the design's protection against reading the ranker's specification as a
finding. A forecast computed on the wrong function will be wrong in both directions, and the result will be argued
after the data. The "curve over load" is also, for `full`, a curve over a variable the mechanism does not respond
to; the shape will come from the notes arm and from tie structure the stimulus generator chose.

**Change to the prereg.**

- Define overlap over the pair (cue, carried store), not (cue, fact): for each probe, pre-compute with
  `memory/text.py::key_tokens` the target's score and the number of carried records scoring at or above it. Name the
  levels by that: e.g. "target alone at the top", "target tied with k competitors", "target holds no cue key".
- Add a second, Maxim-native load factor or covariate: **competitor count** (records scoring at or above the target
  on the cue). Recommendation: cross it deliberately at two levels (under three, over three) inside at least one
  fact-load level, so the three-place cap is a tested cell and not an accident of the generator.
- Compute the forecast by replaying the stimuli through `_query_hippocampus_traced` (all four routes, own-record
  exclusion, copy collapse, the cut to three), not through `_rank_by_relevance` alone. The script lines are known
  before the run; the model's own records are not, so state the forecast for the script-only store and report the
  live store's deviation per probe (Exp 63c's `control_unarmed` pattern).
- Stimulus constraints, checked by the generator with the shipped keyer and listed in the prereg: every
  discriminating key and every answer word is at least three characters (`normalize_tokens` drops shorter tokens,
  so a two-digit number is never a key), is not a stop word, and stays unique after `settle_key` and convergence
  (words differing by a final "e" share a key: "plan"/"plane"); no fact or cue word keys to a goal key; cue template
  words are stop words or are declared and counted as shared keys.
- Replace the forecast sentence with: "zero-key cells: the cue route returns no carried record that holds the
  target; what renders is whatever the goal and substring routes and newer records supply".

### D3. No per-fact storage or render check, so an encoding or rendering failure is scored as a recall loss, and a loss moves T1-16

**What is wrong.** The instrument checks cover the bare arm, the notes arm and prompt identity. None proves that each
planted fact became a retrievable record in `full`, or that a retrieved record reached the prompt whole. The chain
has independent failure points I read in code:

- **Encoding.** A scripted line is captured on arrival (`runtime/loop_perception.py::take_user_input`,
  `publish_arrival`); a percept with content has a capture floor of 0.0 (`MemoryAgent`, the `min_capture_salience`
  branch), so no salience threshold should drop it. But capture can ride a worker that is flushed at session end
  "best effort and logged" (brief, session-end invariant), and the resume records a store as `owed` when the prior
  session's save did not land (`_restore_aut_from_session` docstring).
- **Bounding.** What a record "heard" is rendered through `utils/prompt_text.py::bounded_words` at
  `RECALLED_WORDS_MAX_CHARS` = 240 characters (`BioEnrichmentPipeline._summarize_episode`), and a compressed record
  keeps only that much. A session line that packs several facts, or one fact past 240 characters, loses the answer
  at render although the record ranks first.
- **Rendering.** Activation is counted at `format_thought_response`, before the prompt budgeter's cuts and the
  partial-frame drop (brief, known gap F6). "Surfaced" in the trace is not "in the prompt the model read".
- **Reading.** The words arrive inside an untrusted-content frame labelled "earlier input", under a rule that tells
  the model framed text is data. A model may decline to rely on it. That is shipped behaviour and a fair part of the
  result, but it is the reader, not the store.

**Why it matters.** The Ledger section moves T1-16 to `PARTIAL (narrow: floor matched)` on a loss in the
full-overlap cells. T1-16's claim is about the ranker and the carried store. A loss caused by a missed capture, a cut
frame or a cautious reader is not evidence about that claim. The design could silently measure encoding failure.

**Change to the prereg.**

- Add an instrument check for `full` (and the twin), failing the block, never a result: after session 1 ends and
  before session 2 starts, read the saved AUT hippocampus file and confirm that for every planted fact exactly one
  arrival record exists whose `input_text` equals the script line (`memory/text.py::same_words`), and that the
  answer word lies inside the first 240 characters. Also require the resume's restore record to read `loaded` for
  the hippocampus.
- One fact per script line, each line under the render bound. State it under Stimuli.
- Report the chain per probe for `full`, pre-registered and descriptive: stored, surfaced (trace `memory_ids` and
  `memory_paths`), rendered in the final prompt text as sent (not the activation count), answered. The ledger rule
  then reads: only a block in which stored and rendered hold for the full-overlap probes can move T1-16, and the
  verdict names which stage lost.

## SHOULD-FIX

### S1. The keyword-log twin is unspecified, and `full` minus twin is forecast near zero by construction

**What is wrong.** The twin is "a plain log of what it saw, searched by the same stem-overlap rule". For `full` minus
twin to mean anything, the prereg must say what the twin copies and what it leaves out. On the measured path the
Hippocampus store, for this task, **is** a log searched by that rule. If the twin copies the rule faithfully, the
forecast for `full` minus twin is zero in every cell, and any difference comes from the listed non-copies. The
parent plan's table calls this contrast "what the memory stack adds over a plain searchable log"; on this path that
wording claims more than the contrast can show.

**Change to the prereg.** A "Twin specification" table, fixed before the pilot. Recommended contents:

| Element | Twin copies it? (recommendation) |
|---|---|
| `key_tokens` keying on both sides, zero scores dropped, fraction-of-cue-keys score, recency tiebreak | Yes, by importing the shipped functions, not by re-implementing them |
| The whole cue text as the query; limit 5 then three places | Yes |
| What is logged: each arriving line; the model's own replies and tool outcomes | Yes, the same record population, or the difference is a stated confound |
| Own-turn exclusion and copy collapse (`distinct_copies`) | Yes (they are part of "the rule") |
| Goal route and substring route | Owner decision. Copying them makes the twin the whole cue path; leaving them out makes the contrast "ranker only versus four routes" |
| The 240-character bound, the "earlier input" frame, the three-line "Your experience suggests" block | Yes, same rendered text for the same record, or the reader confound returns |
| ATL "Related concepts", NAc "Predictions", working-memory recap in the enrichment text | No: these are what the stack adds on this path. Report whether they rendered at all |
| The rest of Maxim's loop prompt (agents, scaffolding) | No. This is the largest uncopied difference and is not memory. State it: `full` minus twin is "the Maxim loop with its store, minus the bare loop with a keyed log" |

Add the forecast "`full` minus twin: zero in every cell" and the sentence: "a non-zero difference is attributed to
the uncopied rows above, not to a named bio-system". Propose the matching edit to the parent plan's system-benefit
table: "Recall: `full` minus twin: the Maxim loop's differences from a bare loop with the same keyed log (forecast
zero)".

### S2. The claim and the table must name what ran; proposed exact wording

**Systems on the path** are listed in the section below. Only the Hippocampus store and the keyed cue route can move
the answer. So the result must not read "Maxim's memory".

**Change to the prereg.** Row label and mechanism column, verbatim proposal:

> **Row label:** Stated-fact recall across one resume.
> **Mechanism (`full`):** Hippocampus episodic store, default configuration; automatic cue route: stemmed-keyword
> overlap with a recency tiebreak, three records rendered per turn. Not on this path: meaning-level or embedding
> retrieval (off by default), the associative graph (dormant), sleep and consolidation (not run: lightweight session
> end), salience- or valence-weighted retention (every fact arrives at one constant salience), SCN time, NAc
> (holds no stated fact), ATL semantic memory (holds no stated fact).

Claim sentence: "... the rate at which each arm answers correctly. For `full` this measures the default
keyword cue route of the Hippocampus store and the model's use of what it renders; it is not a measure of the
memory architecture as a whole."

### S3. Serial position, probe order and the model's own records decide ties; none is controlled

**What is wrong.** Recency is the only tiebreak. (a) Among tied facts the last-planted wins, so a fact's position in
session 1 decides partial-overlap and distractor cells. (b) In session 2 each probe and each reply becomes a new
record; later probes meet newer records that share template words, so accuracy can fall with probe index for a
reason unrelated to load. (c) A session-1 restatement by the model is a newer second copy of the answer and helps
`full` in proportion to how talkative the model was.

**Change to the prereg.** Counterbalance plant position against overlap level and against target versus distractor
(state whether distractors come before or after the target; recommendation: both, as a factor, because "a newer
similar record wins" is the specified interference behaviour and is worth one honest cell). Counterbalance or
randomise probe order per block with the order pinned before the pilot, and report accuracy by probe index.
Report, per probe, whether the rendered record was the script's line or the model's own restatement.

### S4. The load sweep means different things per arm; say so and report the Maxim-native quantity

**What is wrong.** For `llm_notes`, load crosses a 256-token cap. For the twin and `full`, the store is unbounded at
these sizes and the per-turn view is three records of at most 240 characters each. The curve's shape for `full` is
forecast flat at full overlap (D2). "The result is the curve" is then a description of the notes cap, which the
plan-level review warned about for a single load and which the sweep only partly cures.

**Change to the prereg.** Under Factors: "Load stresses the notes arm's cap. It does not stress the Hippocampus
store (cap 10,000 records, no eviction at these sizes); `full` and the twin are limited by three rendered records
per turn, tested by the competitor-count factor." Keep "memory tokens rendered per probe turn per arm" and add
"records rendered" and "records tying the target".

### S5. Arbitrary generated facts are a fair test of the cue route and a thin test of episodic memory; state the stripped properties

**Assessment.** Arbitrary, counterbalanced facts are the right control against prior knowledge and the standard
paired-associate form; I would keep them. A scripted line reaches the same arrival capture a person's line does
(Exp 63c N2). What the stimulus removes is everything that differentiates records in this architecture: every line
arrives with the runner's one constant salience and novelty (Exp 63c apparatus: 0.8 and 0.7), so nothing is
promoted at birth (`immediate_promotion_salience` is 0.95) and no fact is more memorable than another; no fact has
an outcome, a tool, a situation or a valence; `EncodingSignals` is write-only under the default strategy (brief).
The ATL holds none of the facts: by default `memory/concept_extractor.py::ConceptExtractor._process_capture` names
concepts from detections, structured goals and tool names, not from what was heard, so the "Related concepts" line
cannot carry an answer.

**Change to the prereg.** Add to "Not claimed": salience- or valence-weighted retention; consolidation or sleep
benefit; semantic (ATL) memory of the fact; time-of-day or SCN effects; associative or pattern-completion recall
through the graph; recall under an unscripted conversation (Exp 63b read NOT SHOWN); that an original beats its own
restatement. Add one cheap descriptive measure from Exp 63c's S4, which is the closest this design gets to the
hippocampal job: **completion**, whether the rendered record supplied an answer word the cue did not contain. With
arbitrary facts this is true by construction when the right record renders, so report it as "right record
rendered", distinct from "a record rendered".

### S6. The retention interval is wall-clock minutes; what goes untested is more than "two sessions only"

**What is wrong.** Known limits says "two sessions only" and defers filler sessions. Under the default strategy,
forgetting is keyed to wall-clock seconds since last access (`memory/strategies.py::AccessBasedStrategy`: one week
to zero recency, compression eligibility after one day). Two sessions minutes apart leave every record at a
retention score near 0.54 by my arithmetic from that function (recency about 1.0 times 0.5, plus one access in five
times 0.2), above the 0.3 removal threshold and too young to compress. So even a full session end would remove and
compress nothing, and filler sessions run back to back would add interference but no decay. NAc has no offline
forgetting by default (brief). The deferred 1.4.x design inherits this: without a controlled clock it cannot test
decay either.

**Change to the prereg.** Known limits, replace the first bullet with: "One retention interval of minutes of wall
time, nothing between the sessions, lightweight session end. Untested and unexercised: decay and removal (keyed to
wall-clock age; nothing ages here), compression of what was heard, promotion to long-term, sleep, SCN state across
the boundary, and interference from intervening sessions. A later filler-session design tests interference only,
unless record age is controlled."

### S7. No tier statement; the recall row has no learned component

**Change to the prereg.** One line for the table's tier column: "invariant (own-turn exclusion) and innate prior
(three places, recency tiebreak, copy collapse); nothing on this path is learned." It keeps the row from reading as
"the agent learned the facts".

### S8. For the long-term system-benefit line: what exists in code and what must wait (short)

The parent plan leaves open "whether the stack builder can switch single systems on and off today (not checked)".
Checked by reading:

| Subtraction | State in code |
|---|---|
| Per-system switches on the stack builder | **Do not exist.** `runtime/bio_stack.py::build_bio_stack` takes `persistence_dir`, `pain_bus`, Default Network arguments, `agent_id` and `load_persisted`; no flag removes one system |
| Prompt-channel subtraction per system | **Structurally possible, not exposed.** `BioEnrichmentPipeline.__init__` takes `hippocampus`, `nac`, `atl`, `ec`, `encoder` as optional and each query returns empty on `None`; `bio_stack.py::_build_pfc_pair` always passes all. A switch would be a small build and needs its own design pass (front-gate: it can ride on the existing optional parameters) |
| Retention model replaced | **Exists:** `memory.strategy` (`access_based`, `importance_based`, `composite`, `strength`). Inert on this experiment: nothing ages and no sleep runs |
| Consolidation on or off | **Exists as a caller override** (`bio_session(consolidation=...)`); the sim path does not expose it. Inert here for the same reason |
| NAc reward bias, cluster-bias annotation, variance annotation off | **Exist** (`MAXIM_NAC_REWARD_BIAS_DISABLED`, `MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION`, `MAXIM_DISABLE_VARIANCE_ANNOTATION`). Not on the stated-fact path |
| Word-world substrate (encoder, EC text, ATL dual-write) on | **Exists:** `MAXIM_SUBSTRATE_PATH=1`. An addition, not a subtraction; changes `full`'s definition |
| Copy collapse, own-turn exclusion off | Per-call arguments of `Hippocampus.recall`; an **offline replay** can toggle them with no engine change |
| Offline tier | **Exists as a method:** replay saved AUT stores through the retrieval functions (Exp 63c's power replay). It answers "did a change alter which record renders" with no model call. This is the cheap tier the plan asks about, for the retrieval half only |

What this design gives the line cheaply: the per-probe chain of D3 (stored, surfaced, rendered, answered) is a
reusable instrument, and the offline replay of the saved stores can run route-level subtractions (cue route only,
no goal route, no collapse) on the same data with no extra model time. Recommendation: pre-register those replays
as descriptive. What must wait: any per-system live ablation (needs the switch and a task where that system is
live), and anything about decay or consolidation (needs controlled record age).

## NIT

- **N1. Never-planted probes.** `full` still renders up to three records that share the cue's template words, so a
  never-planted probe shows the model three near-miss facts. A higher false-recall rate than `bare_llm` would be a
  real property of always-on recall. Report the rendered records on those probes and say so in advance.
- **N2. Zero-overlap cells: keep them.** They are a foregone loss on the automatic route and the skeleton is right
  to forecast and disclose that. They are the honest statement of the limit, and cheap. Label them "specification
  check" in the table, per the skeleton's own rule.
- **N3. "Computed with the shipped key function" is faithful**, and is the only faithful choice: `key_tokens` is the
  one standard on both sides (brief, D3). Pin the commit; `_converge` changed keys as recently as #1620.
- **N4. Enrichment's other sections.** Report per probe which sections rendered (episodes, predictions, related
  concepts, recent context). "Recent actions and outcomes" is session-local working memory and may carry an answer
  the model itself said earlier in session 2; that is not cross-session recall.
- **N5. The twin has no code name** in the Arms table; the other arms do.
- **N6.** The README sentence on `[semantic]` and recall (plan-level NIT) is still an adjacent overclaim; not this
  file's to fix.

## Which systems are on the measured path (arm `full`, as the named runner would run it)

| System | On the path? | Can it change the answer? | Basis |
|---|---|---|---|
| Hippocampus store (arrival capture, save, plain-load restore) | Yes | Yes: the only carrier of the fact | `_capture_to_hippocampus`, `save_aut_state`, `_restore_aut_from_session` |
| Hippocampus cue route (keyword ranker, recency, copy collapse, own-turn exclusion) | Yes | Yes | `_query_hippocampus_traced`, `_rank_by_relevance`, `distinct_copies` |
| Goal and substring routes | Yes, as fill | Yes, when fewer than three surface | same function |
| Associative graph route, Hebbian edges, pattern completion | Wired, inert | No | `_query_hippocampus_traced` docstring |
| EC | Shared store loaded; embedding route needs an encoder and is inert | No | same; `ECConfig` semantic flag off per plan-level review (not re-read) |
| ATL | Queried by name token each turn; restored | No: holds no stated fact by default | `_query_atl`, `ConceptExtractor._process_capture` |
| NAc | Queried by keyword scan each turn; restored | No: links key on tool and event signatures | `_query_nac` |
| Sleep, promotion, compression, ATL/AG consolidation | Not run | No | `resolved_consolidation`, `end_session` |
| Retention strategy, encoding signals, salience, valence | Written, not read on this path | No | `AccessBasedStrategy`, brief |
| SCN | Registers captures; no restore found on resume | No | `_restore_aut_from_session` (four stores) |
| The LLM reader and Maxim's loop prompt | Yes | Yes | answer-level scoring |

## What I verified (code read, by file::symbol)

- `src/maxim/memory/hippocampus_retrieval.py::_rank_by_relevance`, `::distinct_copies`, `::RetrievalMixin.recall`
  (candidate scan, `exclude_ids`, touch on return).
- `src/maxim/integration/bio_enrichment.py::BioEnrichmentPipeline.enrich`, `::_query_hippocampus_traced` (four routes,
  limits, cut to three), `::format_thought_response` and `::_activate_rendered` (three episodes, five concepts),
  `::_summarize_episode` (the 240-character bound, frames), `::_query_atl`, `::_query_nac`, `::_extract_keywords`.
- `src/maxim/runtime/agent_loop.py`: the percept-path `enrich` call passes `bypass_gate=True`, so the novelty gate
  does not block an addressed cue.
- `src/maxim/memory/text.py::normalize_tokens` (stop words, the three-character floor), `::key_tokens`,
  `::content_tokens`, `::same_words`. I did not hand-key any stimulus.
- `src/maxim/memory/types.py::EpisodicMemory.content_tokens`, `::input_text`, `::copy_key`;
  `::CompressedMemory.content_tokens`, `::copy_key`.
- `src/maxim/agents/memory_agent.py`: the capture floor (`min_capture_salience`), `::_capture_to_hippocampus`
  (`state={"source": ...}`, no goal).
- `src/maxim/memory/hippocampus.py::HippocampusConfig` (cap, thresholds, default strategy, promotion at 0.95),
  `::_insert_and_index_locked`, `::_evict_one`.
- `src/maxim/memory/hippocampus_consolidation.py::sleep`, `::_sleep`, `::_execute_disposals` (first half).
- `src/maxim/memory/strategies.py::AccessBasedStrategy.score_for_retention`, `::should_compress` (age gate).
- `src/maxim/runtime/bio_integration.py::BioSession.resolved_consolidation` and the `end_bio_session` docstring.
- `src/maxim/simulation/sim_aut_build.py::_restore_aut_from_session` (docstring and the four-store `paths` dict, by
  grep and partial read); `src/maxim/simulation/report.py::save_aut_state` (by grep).
- `src/maxim/runtime/bio_stack.py::build_bio_stack` signature, `::_build_pfc_pair`.
- `src/maxim/memory/concept_extractor.py::ConceptExtractor._process_capture` (sources of concept names, by grep and
  partial read).
- `src/maxim/tools/introspection.py::MemoryRecallTool` (query, limit, collapse).
- `src/maxim/utils/prompt_text.py::RECALLED_WORDS_MAX_CHARS`.
- `docs/agents/bio-memory.md`: section 1, the invariants through line 127 of the file, and section 5 (env vars). I
  did not read the remaining invariants (roughly the second half of section 3 and section 4).

**Not verified:** whether the SCN is restored elsewhere on a sim resume; whether the hub's encoder is `None` by
default (the graph route is inert either way); whether text percepts ever populate `detected_objects` in a sim (if
they do, the ATL could hold a fact's nouns); what the prompt budgeter cuts from the enrichment block at the planned
context size; how a 7B reader treats framed "earlier input"; the retention arithmetic was done by hand from the
function, not run; `integration/session_end.py` was taken from the brief, not read.

## Decisions I interpreted

- I took "the existing Exp 63c runner" to mean the goal-string sim path with `--resume-sim` and scripted
  pre-campaign turns, as Exp 63c's Apparatus describes, and judged `full` against that path.
- I rated the missing storage check as DO-NOT-BUILD, not SHOULD-FIX, because the Ledger section lets a loss move
  T1-16. Without the ledger consequence it would be a SHOULD-FIX.
- I treated the automatic cue route as the mechanism under test and the model-called tools as a second route to be
  decided, not as part of `full` by default.
- I recommended keeping the lightweight end and the zero-overlap cells. Both are owner decisions.
- I recommended what the twin copies. The goal-route and substring-route rows are owner decisions, and the whole
  table is a recommendation, not a settled specification.
- Competitor count as a crossed factor at "under three, over three" is a recommendation; the levels are a
  scientific parameter for the owner.
- I did not propose any change to the ranker, the key function or the record shape; the skeleton's rule that such a
  change fires T1-16's re-run trigger stands.
