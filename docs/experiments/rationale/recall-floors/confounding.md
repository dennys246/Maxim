# Recall against floors: confounding lens (design review of `docs/experiments/recall_floors_prereg.md`, SKELETON v0; 2027-01-02)

Reviewer: confounding lens ([DESIGN_REVIEW.md](../../DESIGN_REVIEW.md)). Question asked of every line: could a
positive or a null arise for a reason other than the claim?

## Verdict

**DO-NOT-BUILD as drafted, on five counts.** The skeleton folded most of the plan-level review
([confounding-statistics.md](../../../plans/rationale/evaluation-1-4/confounding-statistics.md)): overlap is a
factor, load is swept, facts are generated, distractors share cue words, never-planted probes exist, "tie" needs a
margin. What it has not yet done is say what is measured once those folds are in. Read closely, almost every cell
of the primary contrast is fixed by a designer constant, the shared endpoint (an answer) did not exist in the only
run on the runner it reuses, and the ledger rule for T1-16 is not a rule yet. Each count has a paper fold.

What the plan-level review asked for and the skeleton did not carry: a definition of the block (S10 there), a
stated error-rate family (S8), the notes arm's tuning protocol (S5), the #845 recall channel and the unverified
`--sim-script` support in the bare loop (S6), and the `maxim_notes` arm (its NIT; the plan now limits it to B4).

## DO-NOT-BUILD

### D1. The shared endpoint, "the answer the agent gives", did not occur in the predecessor run on this runner

**What is wrong.** §Endpoint scores "the per-turn answer from the action log". §Stages builds "on the existing
Exp 63c runner". In Exp 63c's committed phase 2 (`docs/experiments/data/63c_scripted_recall/20261113_013310/actions.jsonl.gz`)
the agent made 8 tool calls over 8 turns: six `sense_tools`, one `sense`, one `base_humanoid_listen`. None is a
reply. Asked "Where does the brass ladle hang by the guard?", it called `sense_tools` with the query "find the
brass ladle". The T1-16 ledger row says the same of Exp 63 ("made no `respond`/`speak`/`say` call").

**Why it matters.**
- With no reply there is nothing to grade, so `full` scores by its no-answer rate. That measures which tool a 7B
  model picks from a 30-tool registry under Maxim's prompt, not memory.
- The bare loop will have a different prompt and, very likely, a different reply rate. The primary difference is
  then a tool-choice difference. It can produce a loss for `full` with perfect retrieval, or a win for reasons
  unrelated to the store.
- `docs/wiring/cradle-sim-arms-and-resume.md` records that the agent's turn is a 30 s wall-clock window, so a
  longer prompt gets fewer actions. `full` has the longest prompt. A reply that never arrives in the window is a
  latency result.
- Making the script say "answer in one sentence" changes the stimulus for every arm. That is acceptable only if it
  is one frozen line, identical in every arm, and not a recall instruction that only helps one arm.

**Change to the prereg.**
1. Define the answer: which action types count as a reply, which one is taken when a turn holds several (first or
   last, fixed), and that a turn with no reply is scored incorrect in the primary (unconditional accuracy), with
   accuracy conditional on a reply reported beside it.
2. Add an instrument gate, judged on the shakedown and again at run level, never per block: the reply rate on
   probe turns for each arm, with a floor (owner value, see below) and a bound on the difference between arms. A
   run that misses it is `INSTRUMENT_FAIL`, not a loss.
3. Fix the elicitation wording in the stimulus templates and state that it is identical in every arm.
4. Report actions per probe turn and turn wall time per arm.

### D2. Almost every primary cell is decided by a designer constant, and the skeleton does not say what is left

**What is wrong.** The primary is `full` − `llm_notes` per overlap level over load. Walk the cells:

| Cell | What decides it |
|---|---|
| Zero overlap, any load | The ranker's scoring rule (`full` cannot retrieve by the cue) and how easy the template's paraphrase is for an LLM reading the note |
| Any overlap, load above the cap | The 256-token constant: the note cannot hold the facts, so its accuracy falls roughly as capacity ÷ load |
| Full overlap, load at or below the cap | The note holds every fact in context; expected ceiling for notes. `full` is bounded by three rendered records and by whether it replies (D1) |
| Partial overlap | The number of competitors the designer gives the target (D3) |

§Forecast says "a result equal to the forecast is reported as the ranker's specification, not as a finding". That
is the honest rule, but it is stated only for the zero-overlap cells and only for `full`. Applied evenly, the
above-cap cells are the cap's specification and the below-cap cells are a ceiling. Then the run's planned outcome
is "no finding", and the only findings are departures from forecast, which have no pre-declared size.

This is the fault `e1_conflict_prereg.md` names for E1 v1 ("argmax is a function of designer constants") and the
one `baseline_floors.md` assigns to this lens: a floor chosen so that it loses is a strawman in our favour. The
zero-overlap cells are the same thing in the other direction.

**Why it matters.** The 1.4.0 table will print a label per row. Without a stated estimand, a reader takes
"`full` beats notes above the cap" as a memory result when it is arithmetic on 256.

**Change to the prereg.**
1. State the estimand as the things the design can actually learn. I count four:
   - **conversion:** given that the fact's text is in the prompt (a rendered record, or the note), how often each
     arm answers correctly. This is new; Exp 63c never measured it;
   - **the notes writer's effective capacity:** facts kept per 256 tokens, and which it drops;
   - **interference:** how `full` and the twin degrade as records sharing the cue's keys increase;
   - **`full` − twin:** see S5 for what that isolates.
2. Give every cell a forecast for **each arm** and for the contrast, from the offline replay for `full` and the
   twin and from the capacity measurement for notes.
3. Fix, before freeze, the tolerance inside which a cell "equals its forecast".
4. Mark each cell **forecast-determined** or **open** in the prereg. Only open cells can carry a win, tie or loss
   label. A forecast-determined cell prints "as specified" with its estimate.
5. Name the confirmatory family (S1) from the open cells only.

### D3. The overlap level does not decide whether the fact reaches the prompt, and the zero-overlap forecast misstates the shipped path

**What is wrong.** The factor is "full, partial, or no shared stemmed non-goal key between cue and fact". Whether
the fact is rendered depends on its rank among all records, which the factor does not control. Read in the code:

- `hippocampus_retrieval.py::_rank_by_relevance` scores a record by the share of the **query's** keys it holds
  (goal words and template words included), breaks ties by recency, and returns nothing only when the query has no
  key.
- `bio_enrichment.py::_query_hippocampus_traced` takes the cue path's top five, keeps three, and **when fewer than
  three surfaced it fills from the goal path** (`recall(query=goal)`), then from a substring search. So for a
  zero-overlap cue the pipeline does not "return no record": it shows up to three records that share the goal's
  words, newest first. Exp 63c gave every fact line a goal word on purpose. A planted fact can therefore reach the
  prompt in a zero-overlap cell by recency alone, with a chance that falls as load and session-2 records grow.
- The pool holds more than the planted lines: every earlier probe in session 2 is stored as a new record, and so
  is every agent record. They are newer than every fact, so they win every tie.
- Question words are mostly stop-listed, but not all template words are. Run on the shipped function:
  "Which colour is the vase that Mara keeps?" keys to `which, colour, vas, mara, keep`, and "Do you remember where
  it was?" to `remember`. A template word that survives keying is shared by every earlier cue of that template, so
  earlier cues outrank a fact that shares one key.
- Only three records render, each bounded to 240 characters of what was heard
  (`utils/prompt_text.py::RECALLED_WORDS_MAX_CHARS`). With "distractors share cue words with the target", once
  three or more records tie the target's score, plant order decides.

**Why it matters.** Two cells with the same overlap label can differ from "target always rendered" to "target
never rendered" by distractor count, plant position and template wording. The curve over overlap is then a curve
over those choices. The forecast sentence as written would be wrong on the first run.

**Change to the prereg.**
1. Keep the key-overlap count as a descriptor, and define the **factor** by the replayed outcome of the whole
   shipped pipeline (`_query_hippocampus_traced`, not the ranker alone): the target's forecast rank and whether it
   is among the three rendered, per probe, with the store as it will stand at that turn.
2. Make the number of key-sharing competitors a stated design quantity per cell, fixed by the generator.
3. Constrain templates mechanically: the keys of every cue template's fixed words are either empty or identical
   across all cues, and that is checked by a test.
4. Rewrite the zero-overlap forecast as the probability the target is rendered through the goal or substring
   path, per load, from the replay. State that "zero overlap" is relative to the key function (an irregular form
   such as "hid"/"hidden" is zero overlap and trivial for a reader), so the cell says nothing about paraphrase in
   general.
5. Log, per probe in `full`, the path that surfaced each rendered record (the trace already has it).

### D4. The T1-16 ledger rule is not yet a rule, and as written it can be satisfied or failed by construction

**What is wrong.** §Ledger: "The full-overlap cells are T1-16's owed notes floor. A loss there moves T1-16 to
`PARTIAL`." Open points, each of which changes the row's fate:

- **Which cells.** Full overlap spans every load. Above the cap, notes lose by the cap. At or below it, notes sit
  at ceiling and `full` is capped by conversion and the three-record render. Choosing the loads chooses the result.
- **Which floor.** `baseline_floors.md` §Arms defines `llm_notes` as "episodic log retrieval or Reflexion-style
  notes". The keyword-log twin is episodic log retrieval. It is the floor that cannot lose to the cap, and here it
  is descriptive only.
- **Tie and inconclusive.** Nothing says what either does to the row. For a ceiling tie a t interval has zero
  width.
- **What "loss" is.** An interval below zero, or below a margin?
- **A different stimulus from the claim's.** Exp 63c forbade any cue sharing a key with another phase-1 line. This
  design requires distractors that share cue words. The floor is measured on harder ground than the claim was
  earned on.
- **A different endpoint from the claim's.** T1-16's gate read the ranker. A loss here can come from conversion
  (the record was rendered and the model did not answer from it), which T1-16 never claimed. As a BF2 floor that is
  still legitimate, because the floor asks whether a simpler agent gives the same visible result, but the row's
  wording must then say which step failed.

**Why it matters.** This is the one part of the run that moves an EARNED ledger row. "Weak evidence never gates"
and BF2 both need the mapping fixed before data.

**Change to the prereg.** Add a frozen mapping (strict option first, all values are recommendations for the owner):
1. The T1-16 floor read uses full-overlap probes at loads **at or below the measured note capacity** only, where
   no arm is limited by a designer constant. Above-cap cells are reported and labelled "cap-limited by design";
   they never support "floor beaten".
2. Two floor contrasts, both read: `full` − `llm_notes` and `full` − twin. The row keeps EARNED only if `full` is
   not below either by the pre-declared rule.
3. Add a sub-condition with no key-sharing distractor, matching Exp 63c's stimulus rule, and say which
   sub-condition is the floor read. I recommend reading both and taking the worse.
4. State the row's outcome for each of: loss, tie under the margin, inconclusive, no headroom (both arms at
   ceiling), instrument fail. Recommended: inconclusive, no headroom and instrument fail leave `floor: not
   measured`; they do not discharge the floor.
5. For `full`, split every miss into "not rendered" and "rendered, not answered", and carry that split into the
   ledger wording.

### D5. The prompt-identity check cannot pass for `full`, and the primary contrast mixes the store with Maxim's prompt scaffold

**What is wrong.** §Instrument checks: "Prompts are identical across arms once the memory or notes section is
removed." `bare_llm`, `llm_notes` and the twin share the bare loop, so the check is meaningful there. `full` runs
Maxim's own prompt (`baseline_floors.md` counts about a dozen stacked sections), a 30-tool registry, the fear-gated
executor's review call, imagination and the scene manifest. Its prompt minus memory is not the bare prompt. As
written the check voids every block, or it gets quietly re-scoped after data.

The same fact is a confound in the primary: `full` − `llm_notes` is store plus scaffold against notes plus bare
prompt. `full` − twin has the same two differences. The plan-level review's `maxim_notes` arm (Maxim's scaffold,
store replaced by the note) is what separates them, and the skeleton leaves it out.

**Why it matters.** A 7B model under a long prompt may answer worse whatever the store holds. That reads as a
memory loss. The system-benefit table in the parent plan says `full` − twin isolates "what the memory stack adds
over a plain searchable log"; it does not.

**Change to the prereg.**
1. Scope the identity check to the three bare-loop arms, byte for byte, by a test.
2. For `full`, replace it with a recorded difference: prompt tokens outside the memory sections, tools offered,
   model calls per turn.
3. Either add `maxim_notes` to this run (recommended; it is built for B4 anyway), or state in §Claim and in the
   table's sentence that the contrast is "Maxim as installed against a notes agent", a system comparison with no
   attribution to the store, and correct the parent plan's "what it isolates" row.
4. `examine`'s "You recall:" lines (#845) are a second memory channel in `full`; record their count per probe
   turn, as B4 does.

## SHOULD-FIX

### S1. Unit of analysis, statistic and multiplicity are not defined

- **Block.** Not defined in the skeleton. "Factors (within block)" lists load, but a session pair has one load.
  Define: a block is one generated fact pool and cue set, run by every arm at every load, so one block is
  arms × loads session pairs. Say so, with the cost.
- **Probes per block.** Fix the number of probes per session 2 whatever the load (for example two per overlap
  level plus never-planted ones). If probes scale with load, session-2 length, store growth and context use all
  scale with it and are confounded with load.
- **Independence.** Probes in one session share a note, a store and a context; they are not independent. The
  block-mean paired difference is the right unit. Do not analyse per probe.
- **Statistic.** A block mean of two binary probes takes three values, and ceiling or floor cells have zero
  variance. Use a sign-flip permutation test or a bootstrap over blocks, not a t interval, and give a rule for
  degenerate cells (no headroom, never "tie").
- **Multiplicity.** Three overlap levels by four loads is twelve primary intervals with no family rule. Name one
  confirmatory family from the open cells (D2), with Holm across it or a single pre-declared summary. Everything
  else is descriptive and says so.
- **Precision, for sizing.** My arithmetic, assumed SDs, t quantiles: with a paired block-difference SD of 0.5
  (two binary probes per cell), the 95% half-width is about ±0.21 at 24 blocks, ±0.15 at 48, ±0.10 at 96; with SD
  0.35 about ±0.15, ±0.10, ±0.07. A per-cell curve at 24 blocks will be mostly inconclusive outside the
  forecast-determined cells.

### S2. False recall is descriptive only, so "an arm cannot win by always answering" is not enforced

- The primary is accuracy on planted probes. An arm that always answers pays nothing there. An arm that abstains
  often looks clean on false recall.
- Never-planted probes must be matched on overlap: they share cue keys with planted facts at the same rates as
  planted probes do. Otherwise `full` retrieves nothing for them and abstains for free, while the notes arm reads
  a full note.
- Change: pre-declare the joint rule. Recommended: the label "win" needs the planted-probe criterion **and**
  false recall not worse than the other arm by a margin (owner value). Fix the share of never-planted probes and
  their positions.

### S3. Voiding blocks on an instrument check is a selection on the outcome

- "`bare_llm` answers at about chance ... a failed check voids the block." That check reads an arm's DV inside the
  run. Blocks where the bare arm guessed right are the guessable ones; dropping them moves every other arm's mean.
  `docs/wiring/instrument-band-statistic-matches-window.md` is this failure: a refusal rule correlated with the DV.
- Change: validate the stimulus generator against `bare_llm` **before freeze**, on a separate draw. In the run, the
  bare check is a run-level gate on the aggregate with its interval; a miss is `INSTRUMENT_FAIL` for the run.
- Missing data: a session that aborts or times out drops its block for every arm. Report the count per arm, load
  and cell, set a cap on missing blocks (owner value), draw replacements only from a pre-generated ordered reserve,
  and report the all-blocks analysis beside it. `full` is the arm most likely to fail at high load, so one-sided
  dropping would favour it.
- The notes held-out check and the prompt-identity check are pre-run and static; say they are not per block.

### S4. Scoring is open to hedged answers and to an unblinded human sample

- **Hedging.** `full` is shown three records, often the target and two distractors. A reply listing all three
  holds the right word. Rule: a reply holding any other in-block answer token is "hedged" and scored incorrect in
  the primary.
- **Answer keys.** Keep Exp 63c's rule that no answer key appears in its cue or in the elicitation line, and add:
  not in any other probe's cue in that session.
- **Abstention.** Detecting "I don't know" by a word list depends on phrasing, which differs by arm. Give the
  abstention list, and put abstentions in the human sample.
- **Blinding.** Replies carry arm marks (tool-call shape, "my notes say", framed recalled text). The human grader
  sees only the extracted reply string and the key, in random order, stratified by arm and cell.
- **Agreement.** Report it per arm. Fix beforehand what low agreement does: recommended `INSTRUMENT_FAIL`, never a
  re-score with the human labels.

### S5. The twin is underspecified; each open choice makes it a strawman or a steelman

Fix in the prereg, and freeze:
- **Render parity:** the same three-record limit, the same 240-character bound per record, the same exclusion of
  the turn's own line, the same collapse of copies. A twin that shows ten unbounded hits is a different arm.
- **Injection:** automatic on every input, as Maxim's enrichment is. A search tool the model must choose to call
  measures tool use.
- **Log content:** input lines only, or the agent's own outputs too. Maxim stores both, and its own records are the
  competitors that win ties. Recommended: both, and say so.
- **Fill paths:** whether the twin has the goal and substring fills (D3). Either choice is defensible; it must be
  stated, since it decides the zero-overlap cells.
- **What `full` − twin then means.** If the twin matches on all of the above, the retrieval halves are close to
  identical by construction, and the contrast is the scaffold, NAc and ATL lines, and record shape. Forecast it as
  near zero on retrieval and say what a non-zero result would be attributed to.

### S6. The notes arm: context overflow at high load, capacity, and tuning asymmetry

- **Overflow.** The writer runs once at session end. At high load session 1 may exceed `n_ctx` before the note is
  written, and the arm then measures the context window. Gate: every plant line is present in the writer's input,
  checked per session; a load that fails it is outside the design, not a notes loss.
- **Capacity.** "What 256 tokens holds" must be measured with the frozen writer on development facts before the
  load levels are fixed. Say which tokenizer counts the 256.
- **Fact length.** Capacity in facts is 256 ÷ tokens per fact, so the generator's fact length sets the knee. Pin
  it.
- **Tuning asymmetry.** The notes prompt is tuned on a fact-keeping check; `full` runs untuned. That favours the
  floor, which is the safe direction, but state it, give the tuning budget, and give the pass bar of the held-out
  check (B4 used 27 of 32).
- **What the writer is told.** Whether it knows a quiz is coming. Fix it, and keep the session-1 script free of any
  "remember this" line that one arm can use and another cannot.

### S7. Order, recency and position

- The ranker breaks ties by recency, so a fact planted late beats one planted early at equal score. Notes writers
  have their own primacy and recency. Assign fact to plant position, and cell to fact, by a seeded Latin square per
  block, the same in every arm.
- `full`'s competitors grow through session 2, so early probes are easier for it. Balance cells over probe
  positions, and report accuracy by probe position per arm.
- Each fact is probed once. A second probe of a fact meets its own earlier answer as a newer record (Exp 63c's
  echo).
- State the gap between sessions and that it is equal across arms.

### S8. Generated vocabulary must be checked against tool templates and the manifest

Exp 63c's review found a control word ("above") inside a fixed tool-output template, which made carried tool
records match a cue. A generator that emits many facts will hit this by chance unless it is enforced. Carry Exp
63c's blacklist into the generator as a hard constraint on fact, cue, distractor and answer keys, recomputed at
freeze on the shipped tokenizer, with a test. Keep the per-run check that the LLM-made scene manifest holds no
planted key, and decide beforehand what a hit does (recommended: that probe is flagged and kept, with a
sensitivity analysis without it).

### S9. No gate shows that session 2 sees session-1 text only through the arm's declared channel

- `docs/wiring/cradle-sim-arms-and-resume.md`: on the non-generative path the orchestrator consumes the resume
  prompt with the prior session's tool usage, and the path choice is not stamped. The scripted path makes no
  narrator call, but that was verified for Exp 63c's `full`, not for the bare loop.
- In `full`, session-1 text can also arrive as NAc prediction lines and ATL concept names. That is Maxim as
  installed and is allowed, but it means a correct answer need not have come through the ranker.
- Change: every answer token is a unique string, and a gate scans every session-2 prompt. `bare_llm`: no answer
  token before its probe's reply, ever. `llm_notes` and twin: only inside the notes or log section. `full`: record
  the section each occurrence sits in. A hit outside the declared channel is an instrument fault for the run.

### S10. Sampling parity is still open, and it decides what a block replicates

- `docs/wiring/cradle-sim-arms-and-resume.md`: the seed does not reach LLM sampling on the peer path. "Same
  sampler settings" is then temperature only.
- `full` makes calls the other arms do not (the executor's review, imagination, the manifest), possibly at other
  temperatures; the manifest's output enters the world text, so "the same observation text" needs a per-turn
  equality check, not an assertion.
- Change: fix one temperature for every call in every arm, the notes-writing call included (recommended 0), stamp
  it per call, and state that blocks sample stimuli, not sampling noise. If temperature is above 0 without a
  honoured seed, add replicate runs per block or say the sampling variance is unestimated.

## NIT

- "About chance" has no meaning until the answer space is fixed. With open-vocabulary generated answers chance is
  near zero; with a small closed set it is 1 ÷ size and wrong-record retrieval yields in-set errors. Say which.
- "Partial" overlap needs a number (keys shared out of keys in the cue).
- "Memory tokens rendered per probe turn": name the tokenizer and count the framing text consistently across arms.
- Stamp the served chat format per run; Exp 63c ran Mistral-7B under ChatML (#2071), and reply quality is the DV
  here.
- The file has no experiment number or verdict kind yet; the evidence table needs one before freeze.
- §Known limits should add: the result is for one fact length and one template family.

## What I verified

**By reading code (this worktree):**
- `src/maxim/memory/hippocampus_retrieval.py::_rank_by_relevance`: score is the share of query keys held; zero
  scores are dropped; ties by timestamp, newest first; `distinct_copies` before the limit.
- `src/maxim/integration/bio_enrichment.py::_query_hippocampus_traced`: path order graph, cue (top five, keep
  three), goal fill when fewer than three, substring fill; the turn's own records excluded.
- `bio_enrichment.py::format_thought_response` and `_activate_rendered`: three episodes and five concepts rendered.
- `bio_enrichment.py::_summarize_episode` with `utils/prompt_text.py::RECALLED_WORDS_MAX_CHARS` = 240.
- `src/maxim/memory/text.py::key_tokens`, `settle_key`, `_converge`; `memory/types.py` `content_tokens` on both
  record kinds (an episode's keys include its active goal and tool name).

**By running a pure function offline (no model, scratch home):** `key_tokens` on seven sample sentences. "Where",
"does", "what", "did", "you" are dropped; "which", "colour", "keep", "remember" survive; "hid" and "hidden" key
apart.

**By reading committed data:** Exp 63c phase 2's `actions.jsonl.gz`: 8 tool calls, none a reply. I did not read
phase 1's.

**By reading documents:** the skeleton, the parent plan, the plan-level confounding review, the Exp 63c prereg and
its confounding review (first part), `baseline_floors.md` (to §Stages B0), the T1-16 row, `docs/wiring/README.md`,
and the three wiring entries named in the findings.

**Inferred, not verified:**
- That the bare loop's reply rate will differ from `full`'s (no bare loop exists).
- That `full`'s prompt has about a dozen sections (from `baseline_floors.md`, not from the prompt builder).
- That session 1 overflows `n_ctx` at high load (depends on load levels and turn sizes not yet set).
- Whether enrichment text reaches the prompt on every probe turn or only on some paths; I read the formatter, not
  its callers. That belongs to the wiring lens.
- The half-widths in S1 are arithmetic on assumed SDs.

## Recommendations on [OWNER] values

None of these is settled; each is a recommendation with its reason.

| Value | What needs deciding | Recommendation |
|---|---|---|
| Load levels | Levels, and how capacity is measured | Measure capacity C (facts the frozen writer keeps in 256 tokens) on development facts first. Then three levels, about 0.5 C, 1 C and 2 C. A fourth level at 4 C adds a cell that is cap-determined and risks context overflow (S6); drop it unless the overflow gate passes there. Fewer levels buys blocks. |
| `bare_llm` ceiling | The value, and whether it voids blocks | A run-level gate, not per block (S3). With unique generated answers, recommend an upper interval bound at or below 0.05 on planted probes; set the number after the answer space is fixed. |
| Equivalence margin | The margin, and where "tie" is allowed | Only on open cells (D2). It must exceed the planned half-width: at 48 blocks and two probes per cell that is about ±0.15, so a margin under about 0.15 can never return "tie". B4 uses 0.15; matching it keeps the table's rows comparable. If the owner wants a tighter margin, the block count rises with it. |
| Planned size | Blocks | Set from the confirmatory family after D2 and S1, by the half-width the owner wants. For ±0.10 on a two-probe cell, about 96 blocks at SD 0.5 or 48 at SD 0.35; take the SD from the shakedown, which is never pooled. Four probes per confirmatory cell halves the variance more cheaply than doubling blocks. |
| Machine and model | Which, and sampling | One model, stamped by file hash as Exp 63c did. The model must pass the reply-rate gate (D1) in the shakedown; Exp 63c's model gave no replies on this runner, so that is a real constraint on the choice. Not on the leader's machine. |

Values the skeleton does not mark but that are owner decisions: the reply-rate floor and arm-difference bound (D1);
the forecast tolerance (D2); the T1-16 mapping, including tie, inconclusive and no headroom (D4); whether
`maxim_notes` joins the run (D5); the false-recall margin (S2); the cap on missing blocks (S3); the agreement bar
(S4); the twin's fill paths and log content (S5); the temperature (S10).

## Decisions I interpreted

- I read "the existing Exp 63c runner" as the `--sim-script` goal-string path with a live agent and no narrator
  call, on the same dungeon goal unless changed.
- I read "keyword-log twin" as a bare-loop arm, per the parent plan, with its search rule not yet specified beyond
  "the same stem-overlap rule".
- I read "a loss there moves T1-16" as silent on ties and inconclusive results, and treated that as open.
- I took owner decision 4 (cap fixed at 256, with the load sweep) as taken, and reviewed its consequences, not the
  decision.
- I assumed two sessions per arm per load and one resume, as §Known limits says.
- I treated the 30 s turn window and the unseeded peer path as still current because the wiring entries say so; I
  did not re-read that code.
