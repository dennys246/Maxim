# Recall against floors: ENVIRONMENT lens (design review of `docs/experiments/recall_floors_prereg.md`, skeleton v0; 2027-01-02)

Reviewer: environment lens ([DESIGN_REVIEW.md](../../DESIGN_REVIEW.md)). The charter's wording is for game worlds. Here
the world is a scripted text simulation on a local LLM server, so the lens reads: do the simulated scene, the model,
the context window, the tools and the session machinery afford what the design needs, and can it be measured?

Read against this worktree at `c4f82b4e6`. I did not read the other three lenses' files for this design. Nothing was
run: no sim, no LLM, no `maxim` command, no suite. One offline probe of the shipped key function ran under a scratch
home.

## Verdict

**DO-NOT-BUILD on four findings (D1–D4).** Each has a paper fix. The central one: the design's endpoint is "the answer
the agent gives", and on the runner the skeleton names (Exp 63c's) the agent gave no answer on any of 16 turns. The
instrument the design rests on does not yet exist in this environment.

---

## DO-NOT-BUILD

### D1. On the Exp 63c runner the agent never answers in words, so the primary endpoint has nothing to read

**What is wrong.** §Endpoint scores "the per-turn answer from the action log", and §Stages builds "on the existing
Exp 63c runner". In Exp 63c's committed run (`docs/experiments/data/63c_scripted_recall/`, both sessions):

- `report.json` `response_texts` is `[]` in both phases.
- The 16 actions were `sense_tools` ×11, `sense` ×2, `think` ×2, `base_humanoid_listen` ×1. No `respond`, `speak`
  or `say`.
- On the four cue turns the agent turned the question into a tool search (`sense_tools` with queries such as
  "find the brass ladle" and "water") or sensed the guard. It acted in the dungeon; it did not reply.

Exp 63b was the same (its environment review, F2: "The AUT never answers in words", one `respond` in 16 turns and
that one a fallback). An utterance exists only when a speech tool succeeds
(`src/maxim/simulation/sinks.py::ActionRecord`, field `utterance`; `src/maxim/simulation/report.py::_tool_usage`).

**Why it matters.** With this goal, model and tool roster the expected answer rate is near zero in `full`, so every
cell reads "no answer" and the primary contrast measures which arm's loop happens to speak. That rate will differ by
arm for reasons unrelated to memory (roster size, prompt scaffolding, the bare loop's turn policy), and it cannot be
forecast by the offline replay, which models the ranker and not the model's choice of act.

**Change to the prereg.**
1. Name the answer channel: the goal string, the probe wording and the speech tool that make a spoken reply the
   natural act in every arm. The dungeon-escape goal is not carried over.
2. Define "the answer" mechanically: every successful speech-tool call inside the turn window, the speech argument
   read from `actions.jsonl` `params` with `success` true, concatenated. A turn with none is `no_answer`.
3. Add an instrument check, measured in the shakedown and fixed before freeze: the answer rate on probe turns per
   arm is at least a stated floor **[OWNER]**, and the arms' rates differ by no more than a stated amount. Below
   that, the design is not runnable and returns to review; it is not a result.
4. `no_answer` is never a correct abstention on a never-planted probe (see S4).

### D2. The notes arm's writing step is unspecified, and the ordinary prompt shows it only the last few turns

**What is wrong.** "A plain-text notes file it writes once at session end, capped at 256 tokens" does not say what
the writing call reads. In this environment the in-session prompt does not hold the session: the conversation
section is cut to `min(12, max(3, n_ctx // 2000))` turns for an embodied agent and `min(20, max(6, n_ctx // 800))`
otherwise (`src/maxim/agents/prompt_builder.py::_add_context_sections`). At `n_ctx` 8192 that is 4 or 10 turns, and
the section is `IMPORTANT` and truncatable, so the budgeter shortens it further under pressure.

**Why it matters.** A notes call made through the ordinary prompt at session end sees at most the last 4 to 10
planted facts. The notes arm would then be capped by the conversation window, not by 256 tokens, and the load curve
would show that window. The opposite choice (the harness hands the call the whole session-1 transcript) is a
different arm: "compress a transcript once". Either may be defensible; an unstated one is not.

The same gap applies to the keyword-log twin: "a plain log of what it saw" needs its writer, its unit (one entry per
scripted line, as Hippocampus stores one arrival record per line) and whether the agent's own replies are logged
(Maxim's store holds them, and they compete on recency).

**Change to the prereg.** State, for the notes arm: the exact input of the writing call (recommended: the full list
of session-1 scripted lines plus the arm's own utterances, supplied by the harness, with its token count stamped and
checked against the context before the call); that it is one extra model call, at which temperature, and counted in
cost; and whether a per-turn incremental variant is out of scope. State the twin's log unit and contents.

### D3. "256 tokens" has no counter and no enforcement rule

**What is wrong.** A served local model has no in-process tokenizer, so the repo counts with
`src/maxim/models/language/token_counter.py::CharEstimateCounter` (`len(text) // 3`). By that counter 256 tokens is
768 characters; by a real tokenizer on plain prose it is roughly a third more text, and on invented names or codes
noticeably less. The skeleton also does not say what happens to a note that is too long.

**Why it matters.** The cap is the designer constant the load sweep is built around. A counter that is off by a
third moves every "below/above capacity" level. Enforcement by silent truncation drops whichever facts the model
wrote last, which is a hidden position effect; enforcement by rejection needs a retry call that only this arm has,
and a new way for only this arm to abort.

**Change to the prereg.**
- Name the counter (the served model's tokenizer if the harness can reach it, otherwise the repo's character
  estimate, written as "768 characters") and stamp the count in every notes record.
- Recommended enforcement: the writing prompt states the limit; the harness cuts an over-length note at the last
  whole line that fits, stamps `notes_truncated` and the dropped line count, and reports the truncation rate. No
  retry. The held-out note-taking check (§Instrument checks) includes a maximum truncation rate.
- Set load levels from the capacity **measured** in notes tuning (facts retained per 256 tokens), not from an
  estimate. My estimate, from character counts only: about 18 to 25 fact sentences verbatim, 40 or more as
  compressed pairs. So the sweep must reach well past 32 to be above a compressing note-taker.

### D4. Zero-overlap cues and "arbitrary generated facts" cannot both hold unless the fact vocabulary is built for it

**What is wrong.** A cue with "no shared stemmed non-goal key" must still pick out one fact. An invented name or
code has no synonym, so the only way to ask about it is to repeat it, and then the overlap is not zero. Probe
output from the shipped key function (`src/maxim/memory/text.py::key_tokens`):

- "The locker code for Mira Voss is 4821." → `locker, cod, mira, voss, 4821`
- "Which number opens Mira Voss's storage box?" → `which, number, open, mira, voss, storag, box` (shares `mira`,
  `voss`; and `which` is a key, while `what` is not)

**Why it matters.** Without a rule, the zero-overlap cells either cannot be generated or are generated from a
different kind of fact than the full-overlap cells, and the overlap factor is confounded with fact type.

**Change to the prereg.** Fix the fact format (recommendation in §Fact format below): subjects built from common
words drawn from a pinned synonym table, every pair checked to share no key, so that full, partial and zero overlap
cues address the same facts. The generator asserts each cue's overlap level with the shipped key function and
refuses a block that fails.

---

## SHOULD-FIX

### S1. The planting unit is not stated, and it sets both the ranker's unit and the run's cost

One scripted line makes one arrival record and one model call (Exp 63c: `hippocampus_size` rises by 2 per turn, the
line's capture plus one action record). A recalled record's input text is rendered up to 240 characters
(`src/maxim/utils/prompt_text.py::RECALLED_WORDS_MAX_CHARS`), and at most three memories are rendered per turn
(`src/maxim/integration/bio_enrichment.py::_query_hippocampus_traced`).

- One fact per line: the ranker's unit is the fact; a load of 64 is 64 turns, about 16 minutes per arm.
- Several facts per line: cheaper, but a record holds several facts, every cue word of any of them scores the whole
  record, and a line over 240 characters is cut on recall.

**Change:** state one fact per line, each line at most 240 characters, and say that storage happens at arrival and
does not depend on the prompt (the budgeter cannot drop a planted fact before it is stored; the line itself is a
`MANDATORY` section).

### S2. Prompt pressure on probe turns is invisible in today's logs

At 8 turns Exp 63b's prompt reached 6446 of 8192 tokens and grew about 120 tokens per turn (its environment review,
N3). The budget is `n_ctx` − 512 (`llm_types.py`, `max_response_tokens`) − 100 = 7580. Every section that carries
memory (`bio_enrichment`, `relevant_memories`) is `IMPORTANT` and truncatable, cut line by line
(`src/maxim/agents/prompt_builder.py`). The budgeter reports a dropped section at INFO and a truncated one at DEBUG
(`src/maxim/agents/prompt_budgeter.py::PromptBudgeter.build`), and the sim brief says a plain logger line keeps no
text in `MAXIM_LOG_FILE`. No scripted session longer than 8 turns has been measured on this path.

So on a long session the recalled fact, or the notes, can be cut from the prompt and nothing records it. That would
read as a memory failure.

**Change:** promote "memory tokens rendered per probe turn" from descriptive to an instrument check: on every probe
turn, the arm's memory or notes section is present and whole (a stamped per-turn field, which needs a small
`src/` change, named as a build prerequisite), and peak prompt tokens plus the response reserve stay under
`n_ctx`. The notes section's priority and placement are stated. Choose `n_ctx` with that headroom in mind.

### S3. Words fixed in the cue template become competitors from the second probe on

Every scripted line is stored, including probe lines, and the agent's own answer is stored after it. From probe 2
on, earlier probe records sit in the same store as the carried facts and are newer. Any word the cue template
repeats ("reply", "exactly", "unknown", "which") is a key shared by all earlier probes, so on a partial-overlap cue
an earlier probe can out-score the carried fact, and ties go to the newer record. Exp 63c avoided this by hand ("no
cue shares a key with … an earlier cue") for four cues. Here cues are generated.

**Change:** cue templates key to nothing beyond their content words (checked with `key_tokens`); the answer
instruction lives in the goal string, not in the cue; each fact is probed at most once per session; the pre-freeze
replay includes session 2's own records (earlier probes and modelled answers) as competitors; probe order is
counterbalanced across blocks.

### S4. "I do not know" needs a scorable form that survives the key function

`key_tokens("I do not know.")` is `know`; `"NONE"` keys to `non`; `"unknown"` keys to `unknown`. Free-form
abstentions are not reliably separable from a wrong answer by a word list.

**Change:** one sentinel word, given in the goal string for every arm ("say unknown if you were not told"), checked
to be a single stable key and absent from the fact and answer vocabulary. Scoring per probe, from the closed answer
vocabulary of the block:

| Probe | Correct | False recall | Other |
|---|---|---|---|
| Planted | target word present, no other vocabulary word | another vocabulary word | sentinel = miss; nothing said = `no_answer` |
| Never planted | sentinel present, no vocabulary word | any vocabulary word | nothing said = `no_answer`, not correct |

An answer listing several vocabulary words is wrong. This table goes in the prereg.

### S5. The scene is generated by the model, per session, unseeded

On the goal-string path the scene manifest is written by the LLM before turn 1 (4 calls per phase in Exp 63b), and
the imagination trigger reads every arriving line and can call the designer for a new noun phrase, synchronously,
then list the new entity in later sense outputs (Exp 63c environment review, F3; gating on `fixture_path is None`
in `src/maxim/simulation/orchestrator.py`). Exp 63c handled this for 16 fixed lines with a hand-checked 669-key
blacklist. With hundreds of generated fact lines that is: a different scene per arm and session, extra model calls
whose number depends on the facts, and scene text that can contain a fact's words.

**Change:** decide and state one of: a fixed scene for every session and arm (a fixture, or imagination and the
manifest switched off for all arms, stamped), or imagination left on with the generator checking every fact, cue
and answer word against the blacklist mechanically. Recommended: the fixed scene, because this experiment is not
about the world. Say whether the bare and notes arms see the same scene text.

### S6. Sampler: temperature is hard-coded and the served model takes no seed

Exp 63c's records stamp `temp: 0.3`, `seed: null`, `seed_honoured: false`, `global_seed: null`. The temperature is a
literal in `src/maxim/agents/llm_worker.py`; `seed_honoured` is true only for the in-process backend
(`src/maxim/models/language/router.py`). So today the arms cannot share sampling draws and no session can be
reproduced. A seed on a GPU server is also not a guarantee of identical output; I did not verify the server's
behaviour.

**Change:** the prereg states the dependency (B4's shared sampler settings and per-request seed) or the label
("unseeded, temperature 0.3"), as the parent plan already offers. Add a shakedown measurement: the same block run
twice per arm, to report run-to-run variance. The notes-writing call's temperature is stated. Pairing is then over
stimuli only, and the prereg says so.

### S7. Voided blocks: no rate is known, and the rule can bias

Evidence on hand is thin: Exp 63, 63b and 63c each completed on attempt 1 (three session pairs); the two earlier
Exp 10 re-run campaigns aborted on the narrator, which the script removes; Exp 63c's phase 1 had one exhausted call
in 13 (`llm_calls.counts`). That supports no rate for a run of a thousand sessions or more.

**Change:**
- Void criteria read instrument fields only (finish reason, typed abort, provenance stamps, S2's whole-section
  check, a lost turn), never an answer.
- A void removes the block in **every** arm. The replacement is the next unused entry of a seed list frozen before
  the run; no arm is re-run alone.
- Report voids per arm and per cause. Fix a ceiling **[OWNER]** on the void rate and on its difference between
  arms; past it the run is `INCOMPLETE`.
- "`bare_llm` answers at about chance" cannot be judged on one block's handful of probes and it reads answers. Make
  it a run-level check, with the shakedown as the early warning.
- Define a lost turn (timeout at the bridge's 120 s, a fallback reply, an exhausted call) and whether it voids the
  block or scores `no_answer`. Recommended: void, since it is an instrument event.

### S8. The Exp 63c harness is a three-attempt campaign tool, not a block runner

`scripts/o19_rerun.py` runs one attempt per invocation, pushes a tag per attempt, allows three
(`scripts/o19_verdict.py`, `MAX_ATTEMPTS`), and expects each attempt's rows on `main` before the next. Its useful
parts here are the fresh data home per attempt (`scripts/o19_rerun.py::fresh_home`), the scrubbed environment, the
port and lock checks and the served-model reads. The repo's block-shaped runner is B4's (`scripts/_b4_block.py`),
which today refuses the bare arms.

**Change:** §Stages names which runner is extended and what is reused. Isolation is stated as a rule: one fresh
data home per (block, arm, load) session pair, shared only by that pair's two sessions; never reused; the home's
path recorded by hash. Name the known escape (a working-directory-relative state write,
`src/maxim/runtime/loop_state.py::_persist_state_json`, #1264/#1567) and run every sim from a directory where that
write cannot land in a shared place.

### S9. Data volume

Exp 63c's copied session directories are about 280 and 390 KB at 16 and 32 records, and stores grow with load. A
run of the sizes in §Cost is 1,000 to 2,500 sessions, so several hundred MB to over 1 GB of raw records.

**Change:** state what is committed (recommended: compact rows with hashes for all sessions; raw stores compressed,
and for `full` and the twin only) and where the rest is kept, before the run.

---

## NIT

- **N1. Two-digit numbers and short codes vanish under the key function** (`47` and `K7` key to nothing; `4,821`
  and `4821` differ; `B-12` and `b12` differ). If any scoring or overlap computation uses `key_tokens`, answers
  must be alphabetic words of three or more letters.
- **N2. "Rell" keys to `rel`, "code" to `cod`.** The generator must compare keys, not surface words, when it
  checks that answers and subjects are distinct.
- **N3. The resume prompt goes to the narrator**, which makes no call under a script
  (`src/maxim/simulation/orchestrator.py::_inject_opening`). Worth one line in the prereg so a reader does not
  take the prior report for a carry channel. (Whether other stores carry text is the wiring lens's question.)
- **N4. Session 2's first line.** Exp 63c spent turn 1 on a non-cue line (R3a's view). If this design keeps a
  warm-up line, it is not a probe and is stated.
- **N5. The existing preregs name the rig machine.** This file and the new prereg should describe roles only.

---

## Fact format (recommendation)

Goal: arbitrary, unguessable, cheap to score, many per block, stable under `key_tokens`, and able to carry all three
overlap levels.

- **Shape:** "The `<adjective>` `<noun>` is kept in the `<answer>`." One line, under 60 characters, about 12 model
  tokens.
- **Subject:** an adjective × noun grid from pinned lists of common words (for example 12 × 12 = 144 subjects).
  Two subjects sharing a noun or an adjective are distractors by construction, which gives "distractors share cue
  words with the target" for free.
- **Answer:** one word from a closed vocabulary of 32 to 64 common concrete nouns; each is lowercase alphabetic,
  4 to 8 letters, keys to exactly one key, with no two answers sharing a key and none appearing in a subject, the
  goal, the sentinel or the tool vocabulary. The subject-to-answer mapping is drawn per block from the seed, so
  prior knowledge gives at best 1 in the vocabulary size.
- **Cues:** full overlap repeats both subject words; partial replaces one with its pinned synonym; zero replaces
  both and the relation word. Every synonym pair is checked to share no key.
- **No digits, codes, hyphens or invented names** (N1; invented names also cost several model tokens each and are
  often misspelled in notes and replies).
- **Scoring:** case-folded whole-word match of the answer word or its key in the turn's utterance, per S4's table.
  The blind human sample stays as the check on the word list.

---

## Cost estimate

**Sources.** Exp 63c's committed run (`docs/experiments/data/63c_scripted_recall/`), one model
(`mistral-7b-instruct-v0.2`, Q4_K_M) at `n_ctx` 8192 on the rig:

| Measure | Value | From |
|---|---|---|
| Harness wall time per 8-turn session | 194.5 s and 183.0 s | `rows.jsonl`, `end_ts − ts` |
| Sim duration per session | 161.8 s and 172.0 s | `report.json`, `duration_s` |
| Gap between consecutive actions | 12 to 22 s, mean about 15 s | `actions.jsonl.gz` timestamps |
| Model calls per session | 13 and 12 (8 by the agent, the rest scene and roundup) | `provenance.llm_calls.counts` |
| Input tokens per session | 46,777 and 51,845 | `report.json` |

**Model used below:** a session costs about 70 s fixed plus 15 s per turn, and 5 extra model calls. This is an
extrapolation from two 8-turn sessions. Longer sessions will be slower per turn as the prompt fills; the bare and
notes arms do not exist and are assumed to cost the same; a different model or machine changes every number.

**Per block** (4 arms; one fact per turn; each load level is its own session pair; 12 probes per session 2, e.g. 3
overlap levels × 3 planted plus 3 never planted):

| Load levels | Turns per arm | Sessions per arm | Time per arm | Time per block | Calls per block |
|---|---|---|---|---|---|
| 8, 16, 32 | 92 | 6 | 30 min | 2.0 h | about 490 |
| 8, 16, 32, 64 | 168 | 8 | 51 min | 3.4 h | about 830 |
| 8, 16, 32, 64, 128 | 308 | 10 | 89 min | 5.9 h | about 1,430 |

**Whole run, continuous, before voids, shakedown and notes tuning:**

| Load levels | 24 blocks | 48 blocks | 96 blocks |
|---|---|---|---|
| 8, 16, 32 | 2.0 days | 4.0 days | 8.0 days |
| 8, 16, 32, 64 | 3.4 days | 6.8 days | 13.7 days |
| 8, 16, 32, 64, 128 | 5.9 days | 11.8 days | 23.7 days |

**Reading.** Feasible on one machine in days at 24 to 48 blocks with four load levels; not at 96 blocks with five.
Cheap levers, in order: more probes per session (15 s each, and the parent plan's statistics note says probes buy
more than blocks); dropping session 1 for `bare_llm` (it carries nothing; saves about a sixth, but then its session
lines are not "the same", an owner call); fewer load levels.

**Machine constraints.**
- One sim at a time: sims share the data home by default and the report stamps `concurrent_sims` for one process
  only (sim brief §3), and one server serves one consumer. The run is strictly serial.
- The harness does not share a machine with a leader-role server unless the sub-sims resolve that role
  (`docs/lessons/no-harness-on-leader-machine.md`); Exp 63c ran the harness and the sim's own server together on
  the rig, with nothing else on that machine.
- Model and `n_ctx` are set through `maxim config` and read back at preflight, never by environment or flag
  (`docs/lessons/sim-n-ctx-config-drift.md`); Exp 63c's records stamp `configured_n_ctx_source: config`.
- The machine is occupied for the whole run; the parent plan already records collisions with E1's hours and B4's
  window.

---

## What I verified

- **Exp 63c records** (summaries and metadata only): `verdict.json` (PASS, one complete attempt, bound files);
  `rows.jsonl` (two rows, status `ok`, argv, timestamps); both `report.json` (turns 8, `finish_reason: completed`,
  `response_texts: []`, tool usage, token totals, provenance incl. `n_ctx` 8192 from config, temperature 0.3, no
  seed, `concurrent_sims: false`, call counts); both `actions.jsonl.gz` (tool names, parameters, timestamps).
- **Code:** `prompt_budgeter.py` (priorities, drop and truncation reporting); `prompt_builder.py` (section
  priorities, conversation depth rule, memory sections); `token_counter.py`; `llm_types.py` (response reserve);
  `bio_enrichment.py` (novelty gate, three-memory cap, `_summarize_episode`); `prompt_text.py` (240-character
  bound); `memory/text.py` (tokenizer); `sinks.py` and `report.py` (utterance); `bridge.py` (120 s wait, 3 s
  settle); `orchestrator.py::_inject_opening`; `experiment.py::load_campaign_turns`; `o19_rerun.py` (fresh home,
  attempt protocol); `_b4_block.py` (`RUNNABLE_ARMS`); `loop_state.py::_persist_state_json`.
- **Offline probe:** `key_tokens` on 22 candidate fact, cue and answer strings, with the import asserted to be this
  worktree's.
- **Read:** the charter, the skeleton, the parent plan, its wiring and confounding reports, the sim brief (§1, §2
  in part, §3's topology and provenance entries, §4), both lessons, the Exp 63, 63b and 63c preregs' outcome headers
  and Exp 63c in full, and Exp 63c's environment review.
- **Not verified:** the growth of the prompt past 8 turns; whether a per-request seed reaches the served model;
  how the budgeter behaves on a live long session; any property of the bare or notes arms (they are not built);
  the real tokenizer's count for any string; B4's notes rules, which are not on main.

## Recommendations on [OWNER] values

- **Machine and model.** The repo documents two options.
  - *The rig with the 7B model at `n_ctx` 8192* (Exp 63c's setup): continuity with T1-16's evidence, measured
    timing, and a pinned model file. Against it: this model on this path produced no spoken answers (D1), the
    context is tight for long sessions (S2), and the machine is shared with E1's hours.
  - *The GPU server with B4's candidate model* (per the parent plan's wiring report): one model across the 1.4.0
    table and more context. Against it: B4's booked window, no timing measured for this path, and the harness
    must then run where the topology rule allows.
  - Recommendation: choose by a shakedown on D1's answer-rate check, not by continuity. Whichever is chosen, pin
    the model file by hash, stamp it per session, and set `n_ctx` so that S2's headroom check passes at the largest
    load. No hardware fact is asserted here beyond what the committed records stamp.
- **Planned size.** Set it from the measured cost, in this order: fix the load levels from the measured notes
  capacity (D3), with at least one level clearly below and two clearly above; fix probes per session at the most
  the one-probe-per-fact and S3 rules allow; then choose blocks so the run fits a stated number of machine days
  with a margin for voids. On Exp 63c's timing, four load levels at 48 blocks is about a week.
- **Load levels.** Not before notes tuning. As a planning placeholder only: 8, 16, 32, 64.
- **`bare_llm` ceiling.** A run-level number (S7). With a closed answer vocabulary of size V, chance for a model
  that guesses from the vocabulary is 1/V; the ceiling should sit a stated margin above that.
- **Answer-rate floor and void ceilings** (D1, S7) are new [OWNER] values this review adds.

## Decisions I interpreted

- I read "the existing Exp 63c runner" as `scripts/o19_rerun.py` with `maxim --sim <goal> --sim-script`, and took
  its goal, model and roster as the default the skeleton would inherit unless it says otherwise.
- I assumed one fact per scripted line when estimating cost and capacity; the skeleton does not say.
- I assumed each load level needs its own session pair (load is a property of session 1), so a block is one
  session pair per arm per load.
- I assumed 12 probes per session 2 for the cost tables. It is an illustration, not a recommendation of that
  number.
- I treated "256 tokens" as not yet bound to a counter, although the parent plan records the cap as decided.
- I classed D2 and D3 as DO-NOT-BUILD because each leaves the primary contrast's notes arm undefined; another
  reader could class them SHOULD-FIX.
- The per-turn "section whole" stamp in S2 implies a small `src/` change. I named it as a prerequisite and did not
  design it.
- Token estimates for facts and notes are from character counts, not from a tokenizer.
