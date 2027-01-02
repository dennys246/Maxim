# Recall against floors (SKELETON v1, 2027-01-02) — on facts stated in one session and asked for in the next, how often does each agent answer correctly, and which step loses when it does not?

> **STATUS: SKELETON v1, paper only. Not a prereg yet, not frozen; no harness exists and none may be built from
> this file.** v0 (2027-01-01) went through the four-lens design review ([DESIGN_REVIEW.md](DESIGN_REVIEW.md)) on
> 2027-01-02. All four lenses returned DO-NOT-BUILD on v0. This version folds their findings on paper; the reports
> are kept whole in [rationale/recall-floors/](rationale/recall-floors/) and §Review record lists what changed.
> The owner took the decisions in §Owner decisions on 2027-01-02. Building waits on the prerequisites in §Build
> prerequisites and on a delta review of this version by the confounding and bio-faithful lenses.
> Parent plan: [../plans/evaluation_1_4.md](../plans/evaluation_1_4.md). Every value marked **[OWNER]** is still open; the rest were decided on 2027-01-02 (§Owner decisions).

## Why a new experiment

[Exp 63c](exp63c_scripted_recall_prereg.md) showed that a cue sharing words with a stored record brings that record
into the prompt. Its gate reads the retrieval trace, and it lists retrieval from a paraphrased cue under "Not
claimed". A bare LLM and a notes agent have no retrieval trace, so the only measure every arm shares is **the
answer the agent gives**. That is a different claim, with its own prereg and verdict.

## What the design can learn (the estimand)

The review showed that most cells of v0's primary contrast are fixed by a constant the designer chose: the
ranker's rule, the 256-token cap, or a ceiling. A cell like that reports a specification, not a finding. Four
quantities are left that the run can actually measure:

1. **Conversion.** Given that the fact's text is in the prompt (a rendered record, a log line, or the note), how
   often each arm answers correctly. Exp 63c never measured this.
2. **The notes writer's capacity.** Facts kept per 256 tokens, and which it drops.
3. **Interference.** How `full` and the twin degrade as more stored records tie or beat the target on the cue's
   keys, against the three places the prompt has for recalled records.
4. **`full` − twin.** Forecast zero (see §Twin specification). A non-zero difference is attributed to the rows the
   twin does not copy, never to a named bio-system.

Every cell is marked **forecast-determined** or **open** before freeze (§Forecast). Only open cells can carry a
win, tie or loss label. A forecast-determined cell prints "as specified" with its estimate.

## Claim, and what is not claimed

- **Claim (to be worded at freeze):** on generated facts stated in one session and asked for after one resume, the
  rate at which each arm answers correctly, by fact load, by competitor count and by cue overlap. For `full` this
  measures the default keyword cue route of the Hippocampus store and the model's use of what it renders. It is
  not a measure of the memory architecture as a whole.
- **Row label for the 1.4.0 table:** "Stated-fact recall across one resume".
- **Mechanism column for `full`:** Hippocampus episodic store, default configuration; automatic cue route
  (stemmed-keyword overlap with a recency tiebreak, three records rendered per turn, each cut at 240 characters).
- **Not on the measured path, and so not claimed:** meaning-level or embedding retrieval (off by default); the
  associative graph (dormant); sleep, promotion and ATL or Angular Gyrus consolidation (the scripted sim path ends
  a session lightweight, so none runs between the sessions); salience- or valence-weighted retention (every fact
  arrives at one constant salience); SCN time (nothing ages between sessions that are minutes apart); NAc and ATL
  (neither holds a stated fact by default).
- **Also not claimed:** recall by meaning as a capability; anything about coding or Minecraft; more than one
  model; unscripted conversation; forgetting over many sessions; decay.
- **Tier:** the recall path here is an invariant plus an innate prior (the ranking rule). Nothing on it is learned.

## Arms

| Arm | Loop | Carries across the resume |
|---|---|---|
| `bare_llm` | bare loop (#1352) | Nothing |
| `llm_notes` | bare loop (#1353) | One plain-text note, written once at session end, capped at 256 tokens |
| keyword-log twin | bare loop | A log searched by the shipped keying and ranking rule (§Twin specification) |
| `maxim_notes` (descriptive) | Maxim's loop | The same note, with Maxim's stores not carried |
| `full` | Maxim's loop | Hippocampus, NAc, EC and ATL stores, as the scripted sim path restores them |

**`full` is a path, not "Maxim as installed".** It is the default memory configuration (no `[semantic]` extra,
default memory strategy, no substrate path) on the scripted sim path with one resume. The session ends
lightweight (`runtime/bio_integration.py::BioSession.resolved_consolidation`), which differs from a console or
chat install exactly at consolidation. Whether the SCN's state crosses the resume on this path is unverified and
is checked before freeze.

**The primary contrast is a system comparison.** `full` − `llm_notes` is store plus Maxim's loop against note
plus bare loop. It says nothing about the store alone. `maxim_notes` (Maxim's loop, store replaced by the note)
is the only arm that separates the two, which is why it runs here.

**Recall routes in `full`.** The automatic cue path is the measured route. The model-worded routes (the
`memory_recall` tool, `think`, and `examine`'s "You recall:" lines) stay available; every call is logged and counted per probe turn, and every forecast is stated twice, for the
automatic route and for any route.

**What is identical.** The model file, the scripted lines, the answer tool and the elicitation wording are the
same in every arm. The three bare-loop arms have byte-identical prompts outside the carried section, checked by a
per-call prompt hash. `full` and `maxim_notes` differ from them by design; their prompt tokens outside the memory
sections, tools offered and model calls per turn are recorded, not gated.

## Twin specification (fixed before the shakedown)

On the measured path, the Hippocampus store is, for this task, a log searched by a keying rule. A faithful twin
therefore forecasts `full` − twin at zero.

| Element | Twin copies it? |
|---|---|
| Keying on both sides, zero scores dropped, share-of-cue-keys score, recency tiebreak | Yes |
| The whole cue text as the query; five candidates, three places | Yes |
| Log contents: each arriving line, and the arm's own replies and tool outcomes | Yes, the same record population |
| The turn's own records excluded; repeated copies take one place | Yes |
| The 240-character cut, and the same framed rendering of a recalled line | Yes |
| The goal and substring fills that top up the three places | No; the difference is stated as part of `full` − twin |
| ATL "Related concepts", NAc "Predictions", working-memory recap | No. Reported: whether they rendered at all |
| The rest of Maxim's loop prompt | No. The largest uncopied difference, and not memory |

**Where the keying comes from.** The layer rules forbid a baseline from importing the memory package
(`utils/audit.py::LAYER_RULES`). Decided: a port of the keying inside the baseline, pinned by a pre-run probe
against `memory/text.py::key_tokens`, as Exp 63c's judge already does, and no layer exception. **Fidelity check before freeze:** on one committed store, the twin's top three for each cue equal
`full`'s cue-path record ids from the retrieval trace.

## Notes arm specification

- **Input of the writing call:** the full list of session-1 scripted lines plus the arm's own utterances, handed
  over by the harness, with the token count stamped and checked against the context size before the call. The
  ordinary prompt shows only the last few turns, so a note written through it would measure that window.
- **One extra model call** at the run's fixed temperature, counted in cost.
- **The cap:** counted by the served model's tokenizer if the harness can reach it; otherwise by the repository's
  character estimate, written as "768 characters". The count is stamped in every notes record.
- **Over-length notes:** the prompt states the limit; the harness cuts at the last whole line that fits, stamps
  `notes_truncated` and the dropped line count, and reports the rate. No retry.
- **Tuning:** on held-out development facts, under a fixed budget, frozen before the shakedown. The asymmetry is
  stated: the notes prompt is tuned and `full` is not.
- **Capacity C** (facts the frozen writer keeps in 256 tokens) is measured on development facts. Load levels are
  set from C, never from an estimate.

## Stimuli

- **One fact per scripted line**, under 60 characters. Shape: "The `<adjective>` `<noun>` is kept in the
  `<answer>`."
- **Subjects** come from a pinned adjective × noun grid of common words. Two subjects sharing a word are
  competitors by construction.
- **Answers** are single words from a closed list of 32 to 64 common nouns **[OWNER: size]**, each keying to
  exactly one key, none shared with a subject, the goal, the abstention word or the tool vocabulary. The mapping
  from subject to answer is drawn per block from the block seed.
- **Cues:** full overlap repeats both subject words; partial replaces one with its pinned synonym; zero replaces
  both and the relation word. No digits, codes or invented names: they have no synonym, so a zero-overlap cue
  could not address them.
- **Generator checks, run with the shipped key function; a block that fails is refused:** every key-bearing word
  has at least three characters and is unique after stemming; no fact or cue word keys to a goal key; the fixed
  words of every cue template key to nothing; Exp 63c's vocabulary blacklist holds.
- **Scene and goal:** one fixed scene for every arm and session, not generated per session. The goal string makes
  a spoken reply the natural act. Exp 63c's dungeon-escape goal is not carried over.
- **Pinning:** generated scripts are bound by a committed manifest of content hashes before any shakedown.

## Factors (within block)

- **Fact load:** about 0.5 C, 1 C and 2 C, fixed once C is measured. Fact load stresses the notes cap only; `full`'s store holds
  10,000 records and does not respond to it.
- **Competitor count:** the number of stored records that tie or beat the target on the cue's keys, set by the
  generator at two levels, under three and over three, inside at least one load level. This is the load variable
  the shipped path responds to.
- **Cue overlap:** full, partial, zero, as a descriptor. Each probe's level for analysis is the replayed outcome
  of the whole shipped pipeline against the store as it stands at that turn: the target's forecast rank, and
  whether it is among the three rendered.
- **Probe type:** planted, or never planted and overlap-matched to a planted probe.
- **Order:** a fact's position in session 1 and the probe order in session 2 are counterbalanced across blocks and
  reported, because recency breaks every tie and each earlier probe is stored as a newer record.

## The answer

- **Channel:** the successful speech-tool calls inside the probe turn, concatenated. A turn with none is
  `no_answer`.
- **Elicitation:** one frozen line, identical in every arm.
- **Abstention:** one sentinel word. `no_answer` is never a correct abstention on a never-planted probe.
- **Scoring:** case-folded whole-word match of the answer word, with a fixed table for hedged replies, several
  answers and abstention. A human sample, blind to arm, checks the word list; agreement is reported against a bar
  set beforehand **[OWNER]**.

## Endpoint and statistics

- **Block:** one seed, one subject-to-answer mapping, every arm and every cell once.
- **Primary:** block-mean unconditional accuracy on planted probes (no answer counts as wrong), paired
  `full` − `llm_notes`, on the open cells only. Those cells are the single confirmatory family, with one stated
  multiplicity correction. Test: paired permutation or bootstrap over blocks.
- **Joint rule for false recall:** an arm's accuracy label stands only if its false-answer rate on never-planted
  probes is within a margin **[OWNER]** of the comparison arm's.
- **Descriptive, pre-registered:** accuracy conditional on a reply; `full` − twin; twin − `llm_notes`;
  `full` − `maxim_notes` if run; notes capacity and what was dropped; and for `full` the chain per probe: stored,
  surfaced (with the route that surfaced it), rendered in the prompt as sent, answered. Every `full` miss is
  split into "not rendered" and "rendered, not answered".
- **Cost columns:** memory tokens rendered per probe turn, model calls and wall time per arm.

## Instrument checks

Run-level gates, judged on the shakedown and again on the run. A miss is `INSTRUMENT_FAIL` and sends the design
back to review; it is never a loss:

- **Reply rate** on probe turns per arm at or above a floor, and the arms' rates within a bound **[OWNER: both]**.
  On Exp 63c's runner, goal and model the agent made no spoken reply in 16 turns, so this gate decides the model
  and the goal wording.
- **`bare_llm` near chance** on planted probes: an upper bound a stated margin above one in the answer-list size
  **[OWNER]**.
- **Leak gate:** no unique session-1 token reaches a session-2 prompt except through the arm's declared channel.
- **Prompt identity** for the three bare-loop arms (above).
- **Notes writer** passes the held-out check, including a maximum truncation rate.

Per-block checks read instrument fields only, never the outcome. A failed block is removed in every arm and
replaced by a fresh seed, with the count reported against a cap **[OWNER]**:

- **Storage (`full`, twin):** after session 1, the saved store holds exactly one arrival record per planted line,
  with the answer word inside the first 240 characters, and the resume's restore record reads `loaded`.
- **Section whole:** the memory, log or notes section was not cut by the prompt budgeter on a probe turn.
- **Delivery:** each turn's delivered text equals the script line.
- **No typed abort** in either session.

## Forecast (computed before freeze)

The stimuli are replayed offline through the whole shipped pipeline
(`integration/bio_enrichment.py::BioEnrichmentPipeline._query_hippocampus_traced`: cue, goal and substring
routes, own-record exclusion, copy collapse, the cut to three), not through the ranker alone.

- Every cell gets a forecast for each arm and for each contrast: from the replay for `full` and the twin, from
  the measured capacity for notes.
- The forecast is for the script-only store. The live store also holds the model's own records, and the deviation
  is reported per probe.
- **Zero-overlap cells:** the cue route returns no stored record holding the target. What renders is whatever the
  goal and substring routes and newer records supply, so the forecast is a probability per load, not "nothing".
  Zero overlap is relative to the key function and says nothing about paraphrase in general.
- A tolerance **[OWNER]** fixes when a cell "equals its forecast".

## Verdicts

Defined at freeze, with a mapping to the table's display label. "Tie" exists only on open cells and only with an
equivalence margin fixed beforehand (0.15, matching B4); the margin must exceed the planned half-width or "tie" can never
be returned. An interval spanning zero without a margin is "inconclusive". `NO_HEADROOM` (both arms at ceiling)
and `INSTRUMENT_FAIL` are their own labels.

## Ledger: the T1-16 floor read

v0 said only "a loss in the full-overlap cells moves T1-16". The review found that rule could be met or failed by
the choice of loads. The mapping, adopted by the owner on 2027-01-02 (the strict option):

1. The floor read uses full-overlap planted probes at loads at or below C only, where no arm is limited by a
   designer constant. Above-cap cells are labelled "cap-limited by design" and never support "floor beaten".
2. Two contrasts are read: `full` − `llm_notes` and `full` − twin. T1-16 keeps EARNED only if `full` is not below
   either.
3. Two sub-conditions are read and the worse one taken: with key-sharing competitors, and without any (Exp 63c's
   own stimulus rule).
4. Loss moves T1-16 to `PARTIAL (narrow: floor matched)`. A tie under the margin is floor matched. Inconclusive,
   no headroom and instrument fail leave "floor: not measured"; they do not discharge the floor.
5. Only a block where storage and rendering held for the probe can move the row, and the row's wording names the
   step that lost: not rendered, or rendered and not answered.

`full` runs as shipped. A change to the ranker, the key function, the resume path or the record shape to help any
cell fires T1-16's re-run trigger and is out of scope.

## Build prerequisites (nothing starts before these are on main)

- The `start_simulation_mode` decomposition (#1150), the bare loop (#1352 PR 2), the notes arm (#1353), and the
  arm selector (B4 build prerequisite 1, #1354). None exists on main today.
- Owned by this experiment:
  - the arm selector and a seed option accepted on the scripted path (`cli.py::_SIM_SCRIPT_ALLOWED` refuses both
    today);
  - a stated session-2 rule per arm: `full` resumes; the notes file is loaded outside the resume's store set,
    since adding a store there fires T1-16's trigger; `bare_llm` runs fresh;
  - a per-call prompt hash in the bare loop;
  - the memory tokens rendered per turn, which are not logged today;
  - an answer record that can be joined to its turn (the action log has no turn index).
- **Harness.** "On the existing Exp 63c runner" was wrong: that runner is one fixed two-phase campaign with three
  attempts and a retrieval-only judge. Reused as they are: the provenance helpers (`scripts/_provenance.py`) and
  the runner's fresh data home, model, file-identity and chat-format checks. New: a block and cell matrix with an
  attempt rule, per-arm completeness rules and the answer judge, modelled on B4's block harness. Reviewer's
  estimate: 800 to 1,500 lines of harness and 600 to 1,000 of judge, plus tests.
- **Provenance.** Each row stamps the arm, the model file hash, the context size and its source, the temperature,
  and proof that the sub-sim imported this repository. Temperature is a literal 0.3 today and no seed reaches the
  served model; until B4's sampler prerequisite lands, every row says so and a block is a replicate of stimuli,
  not of sampling.
- **Freeze binding.** The prereg-before-data lint would be satisfied by this skeleton's landing. The frozen
  version is bound by content hash in the run's records, so the freeze is what precedes the data.

## Cost (extrapolated from Exp 63c's two eight-turn sessions; every number moves with the model and machine)

About 70 s per session plus 15 s per turn. With four arms, one fact per turn and 12 probes per second session:

| Load levels | Per block | 24 blocks | 48 blocks | 96 blocks |
|---|---|---|---|---|
| 8, 16, 32 | 2.0 h | 2.0 days | 4.0 days | 8.0 days |
| 8, 16, 32, 64 | 3.4 h | 3.4 days | 6.8 days | 13.7 days |

A fifth arm adds about a quarter. The run is strictly serial (one sim at a time, one consumer per server) and
occupies its machine throughout. More probes per session buy precision more cheaply than more blocks. Raw data is
estimated at several hundred megabytes; what is committed is decided before the run **[OWNER]**.

## Stages

1. Done: four-lens design review of v0, folded here.
2. Owner decisions (taken 2027-01-02); next, a delta review of this version (confounding and bio-faithful
   lenses).
3. Build (parked; see prerequisites), with its own code review.
4. Notes tuning and capacity on development facts. Shakedown, never pooled. Forecast computed. Freeze.
5. One run at the planned size **[OWNER]**.

## Owner decisions (taken 2027-01-02: each recommendation adopted)

Item 11's values stay **[OWNER]** until the shakedown, by the decision itself.

| # | Decision | Decided |
|---|---|---|
| 1 | Include `maxim_notes`? | Yes, descriptive. It is the only contrast that attributes anything to the store, and B4 builds it anyway. Costs about a quarter more machine time |
| 2 | Model-worded recall tools in `full` | Keep them, log every call, state forecasts for both routes: the row is about Maxim's default path. The bio-faithful reviewer preferred removing them from every arm for a cleaner forecast |
| 3 | Session end on this path | Keep lightweight and state it; no engine change, and the row claims nothing about consolidation |
| 4 | Twin: copy the goal and substring fills? | No; state the difference |
| 5 | Twin keying: port with a probe, or a layer exception | Port with a pre-run probe; no architecture rule changes |
| 6 | The T1-16 mapping (§Ledger) | As written, strict. This refines decision 1 of the parent plan (2027-01-01), which said only "a loss moves T1-16" |
| 7 | Machine and model | Choose by the reply-rate gate in a shakedown, not by continuity with Exp 63c, whose model never replied on this path |
| 8 | Load levels | 0.5 C, 1 C, 2 C after C is measured |
| 9 | Equivalence margin and size | Margin 0.15 (B4's); blocks set from the shakedown's spread for a stated half-width, about 48 |
| 10 | Sampling parity | Wait for B4's sampler prerequisite if it lands first; otherwise label every row |
| 11 | Reply-rate floor and bound, bare-arm ceiling, false-recall margin, forecast tolerance, void cap, agreement bar, answer-list size | Set after the shakedown shows the instrument's spread, before freeze |

## Known limits, stated in the result

- Two sessions, minutes apart. Nothing ages, so decay, compression and sleep are unexercised. Filler sessions
  alone would not test decay.
- One model, one temperature, no seed unless decision 10 changes that.
- A 256-token cap is one point; a reader with a larger notes file is not answered.
- Arbitrary one-line facts are a fair test of the cue route and a thin test of episodic memory.
- The notes prompt is tuned; `full` is not.

## Review record (v0 → v1, 2027-01-02)

Reports: [confounding](rationale/recall-floors/confounding.md), [bio-faithful](rationale/recall-floors/bio-faithful.md),
[wiring](rationale/recall-floors/wiring.md), [environment](rationale/recall-floors/environment.md).

| v0 said | Finding (lens) | v1 |
|---|---|---|
| Score "the per-turn answer" | The agent never replied in words on this runner (confounding D1, environment D1) | §The answer; reply-rate gate |
| Primary per overlap level over load | Almost every cell is fixed by a designer constant (confounding D2) | §What the design can learn; open and forecast-determined cells |
| Overlap between cue and fact; zero overlap "returns no record" | Three places are filled by cue, goal and substring routes over the whole store (confounding D3, bio-faithful D2, wiring S5) | Competitor-count factor; replay of the whole pipeline; forecast rewritten |
| "A loss there moves T1-16" | Not yet a rule (confounding D4) | §Ledger mapping |
| "Prompts identical once memory is removed" | Not computable and false for `full` (confounding D5, wiring D4) | Identity for the bare-loop arms by hash; recorded difference for `full`; `maxim_notes` offered |
| `full` is "Maxim as installed by default" | The scripted path ends lightweight; recall tools unnamed (bio-faithful D1) | `full` defined as a path; routes named |
| No storage check | An encoding or render failure would score as a recall loss (bio-faithful D3) | Storage and section-whole checks; the per-probe chain |
| Build "on the existing Exp 63c runner" | Hides a rebuild; three of four arms absent (wiring D1, D2) | §Build prerequisites |
| Twin: "the same stem-overlap rule" | Undefined, and blocked by the layer rule (wiring D3, bio-faithful S1, confounding S5) | §Twin specification |
| Notes: "capped at 256 tokens" | No writer input, counter or over-length rule (environment D2, D3) | §Notes arm specification |
| "Arbitrary generated facts" | Cannot carry zero-overlap cues (environment D4) | Fact format with a synonym table |
| Failed check voids the block | Voiding on the bare arm's score selects on the outcome (confounding S3, environment S7) | Run-level gates; per-block checks read instrument fields only |

Not folded, with reasons: a full session end on this path (an engine change for a result forecast inert); a
longer retention interval (already a stated limit, 1.4.x); per-system switches in the stack builder (belongs to
the system-benefit line's own design pass, not this run).
