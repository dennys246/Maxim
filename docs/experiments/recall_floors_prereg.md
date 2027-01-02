# Recall against floors (SKELETON v0, 2027-01-01) — does Maxim answer from an earlier session better than a bare LLM, the same LLM with notes, or a searchable log?

> **STATUS: SKELETON v0, paper only. Not a prereg yet, not frozen; no harness exists and none may be built from
> this file.** It owes the four-lens design review ([DESIGN_REVIEW.md](DESIGN_REVIEW.md)) because the claim is new.
> Parent plan: [../plans/evaluation_1_4.md](../plans/evaluation_1_4.md). The plan-level review that shaped it:
> [../plans/rationale/evaluation-1-4/](../plans/rationale/evaluation-1-4/). Every value marked **[OWNER]** is an
> open scientific parameter.

## Why a new experiment

[Exp 63c](exp63c_scripted_recall_prereg.md) showed that a cue sharing words with a stored record brings that record
into the prompt. Its gate reads the ranker, and it lists retrieval from a paraphrased cue under "Not claimed". A
bare LLM and a notes agent have no ranker, so the only measure every arm shares is **the answer the agent gives**.
That is a different claim, with its own prereg and verdict.

## Claim, and what is not claimed

- **Claim (to be worded at freeze):** on generated facts planted in one session and asked for in a later one, the
  rate at which each arm answers correctly, by fact load and by how many words the cue shares with the fact.
- **Not claimed:** recall by meaning as a capability of Maxim (the shipped recall path is a stemmed-keyword ranker
  with a recency tiebreak; no embedding route is on); anything about coding or Minecraft; more than one model;
  unscripted conversation; forgetting over many sessions.

## Arms

| Arm | Carries across sessions |
|---|---|
| `bare_llm` | Nothing |
| `llm_notes` | A plain-text notes file it writes once at session end, capped at 256 tokens |
| keyword-log twin | A plain log of what it saw, searched by the same stem-overlap rule Maxim uses |
| `full` | Maxim as installed by default |

All arms: the same model, tools, observation text, sampler settings and scripted session lines, with no narrator
call. Reports come from the same report builder.

## Factors (within block)

- **Load:** the number of planted facts, swept below and above what 256 tokens holds. Levels **[OWNER]**. A single
  load would measure the cap; the result is the curve.
- **Cue overlap:** full, partial, or no shared stemmed non-goal key between cue and fact, computed with the shipped
  key function and fixed per cue before any pilot.
- **Probe type:** planted, or never planted (to measure false recall, so an arm cannot win by always answering).

## Stimuli

- Facts are generated and arbitrary, with each answer counterbalanced across blocks, so the model cannot answer
  from prior knowledge.
- Distractors share cue words with the target.
- Cues and paraphrases come from fixed templates, pinned before the pilot. They are not written by the model under
  test and not after seeing any output.

## Endpoint and scoring

- **Primary:** block-mean answer accuracy, paired `full` − `llm_notes`, per overlap level, as a curve over load.
- **Scoring:** the per-turn answer from the action log, graded the same way in every arm by a word list plus a
  blind human sample with agreement reported.
- **Descriptive:** `full` − twin; twin − `llm_notes`; false-recall rate; no-answer rate; memory tokens rendered per
  probe turn per arm; what the notes contained; for `full` only, whether the record was retrieved.

## Instrument checks (a failed check voids the block; it is never a result)

- `bare_llm` answers at about chance. Ceiling **[OWNER]**.
- The notes arm passes a held-out note-taking check on fresh facts, tuned under a fixed budget and never on the
  test facts.
- Prompts are identical across arms once the memory or notes section is removed.

## Forecast (to be computed before freeze, by Exp 63c's offline replay method)

Each cell (overlap × load) gets a stated forecast. The zero-overlap cells are expected to be a loss for `full`,
because the ranker returns no record for a cue sharing no stemmed word with it. A result equal to the forecast is
reported as the ranker's specification, not as a finding.

## Verdicts

To be defined at freeze, with a mapping from each verdict to the table's display label. "Tie" exists only with an
equivalence margin fixed beforehand **[OWNER]**; an interval spanning zero without one is "inconclusive".

## Ledger

- The full-overlap cells are T1-16's owed notes floor (owner, 2027-01-01). A loss there moves T1-16 to
  `PARTIAL (narrow: floor matched)`.
- `full` runs as shipped. A change to the ranker, the key function, the resume path or the record shape to help
  the paraphrase cells fires T1-16's re-run trigger and is out of scope.

## Stages

1. Four-lens design review of this file; fold; owner reads one plan.
2. Build (parked): the twin arm, the answer scorer, the stimulus generator, on the existing Exp 63c runner.
3. Shakedown, never pooled. Then freeze. Then one run at the planned size **[OWNER]**.

## Known limits, stated in the result

- Two sessions only. A longer retention interval with filler sessions, and facts revised mid-way, are 1.4.x.
- One model. Machine and model **[OWNER]**.
- A 256-token cap is one point; a reader with a larger notes file is not answered.
