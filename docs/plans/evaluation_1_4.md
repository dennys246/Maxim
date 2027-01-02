# The 1.4.0 evaluation: Maxim beside a notes-file agent, run and reported

**Status:** PROPOSED 2027-01-01. Plan only, no code, no harness, no run. Building is parked (owner, 2027-01-01:
planning continues, building waits for the provider transition). This file does not yet change
[roadmap_1_4.md](roadmap_1_4.md) §Release thresholds; the threshold text below is a draft, and §Record edits owed
lists what adopting it touches.

**Review:** six parallel design lenses read the first sketch on 2027-01-01 against `origin/main` at `c8662d704`.
Their reports are kept verbatim in [rationale/evaluation-1-4/](rationale/evaluation-1-4/). Four points of the sketch
were overturned (§What the review changed). The recall experiment had its own four-lens design review on 2027-01-02
([../experiments/DESIGN_REVIEW.md](../experiments/DESIGN_REVIEW.md)): all four lenses returned DO-NOT-BUILD on the
first skeleton, and the fold (v1), with the owner's decisions of 2027-01-02 recorded in it, waits on a delta review.

## The question

When is a cognitive architecture worth having, if you can give a language model a notes file? The answer can differ
by task: notes may win at recalling a stated fact, Maxim may win at something else, and the bare model is cheaper
than both. 1.4.0 reports that comparison as a table. The release bar is that the comparison is **run and reported,
not won**. A tie or a loss to the notes agent ships.

Two things stay as they are:

- **BF2** ([baseline_floors.md](baseline_floors.md)): a claim is EARNED only by beating its floor. A table label
  never overrides a ledger status.
- **T4** ([roadmap_1_4.md](roadmap_1_4.md) §Release thresholds): T1-2 is resolved by B4. A B4 that ends
  `NO_HEADROOM` or `INCOMPLETE` still blocks the release.

## Draft threshold T4b

> **T4b — the comparison is run and reported, not won.** Required dimensions, fixed here: (a) recall, under its own
> prereg; (b) behaviour from carried memory = B4; (c) learning from outcomes = T3's outcome (E1). Each has a
> *recorded outcome* (definition above), judged once at its prereg's planned size. These are not recorded outcomes: a
> typed abort, `INCOMPLETE`, `NO_HEADROOM`, pilot or shakedown rows, a run short of planned n. The README and release
> notes carry one dimension × arm table. Every cell is copied from a committed verdict record and gives the prereg's
> frozen verdict verbatim, the effect with its interval, n, failures and missing rows, model and conditions. Each row
> also gives the ledger status it leaves and one plain sentence. A display label (win / tie / loss / inconclusive) is
> used only where the prereg mapped its verdicts to labels before freeze. An arm that does not exist on a path reads
> "not run by design". Every 1.4 outcome recorded by the cut gets a row. Cost (tokens, wall time, aborts) is a column
> from the same runs, within task, descriptive. No composite score, no minimum comparative result. The required list
> changes only by a dated owner decision in DECISIONS.md made before that dimension's first data timestamp. T4 and
> BF2 are unchanged, and a table label never overrides a ledger status.

T4b cannot cite B4's current design until that design is on main: `baseline_floors.md` still describes the older B4
(see [rationale/evaluation-1-4/claims-ledger-gates.md](rationale/evaluation-1-4/claims-ledger-gates.md), finding 8).

**Enforcement.** No new lint. A release-PR checklist line in `docs/publication_guide.md` and one mechanization
backlog row in [outstanding.md](outstanding.md), added in the same commit that adopts T4b. T4b does not enter
`scripts/release_gates.json`.

## Domains

| Domain | In the 1.4.0 table | Waits for 1.4.x |
|---|---|---|
| Simulations (LLM path) | Recall (new prereg) and B4 | Recall by meaning, a second model, matched-token-budget comparisons |
| Minecraft (no LLM acts) | E1's two gated outcomes, through T3, in a separate block with its own arms | Any LLM arm on the rig, run floors for Exp 61/62, E2/E3, generalization |
| Coding agent | One row: "not measured in 1.4.0", pointing at [coding_agent_learning.md](coding_agent_learning.md) P5 | Every measured row |

- **The two paths are two blocks.** The bare and notes arms cannot exist on the rig, and the tabular and random
  arms do not exist on the LLM path. Cells for a missing arm say so; the table states that the blocks are not
  comparable with each other.
- **Earlier survival results (Exp 60/61/62) sit in their own block** at their ledger status, with dates and no
  outcome label. Exp 60 reads "learned when, innate prior for which; floor matched by a run". Exp 61/62 read "floor
  matched, argued, not run". E1's prereg rules out comparing them with E1.
- **Coding stays fenced.** [roadmap_1_4.md](roadmap_1_4.md) §What is NOT in 1.4 keeps coding claims out, and the
  256-token notes cap does not carry over to coding, where a competent notes arm is a file the agent searches.

## Arms

| Path | Arms |
|---|---|
| LLM | `bare_llm` (#1352), `llm_notes` (#1353), `maxim_notes` (B4 only), `full`, and for recall a keyword-log twin |
| No LLM | `full`, `tabular_q`, `random`, and E1's mechanism twin and anchors as its prereg requires |

- **`full`** is the default install: no `[semantic]` extra, the default memory strategy.
- **The keyword-log twin** is the bare loop with the same stem-overlap search over a plain log of what it saw. It
  answers "what does Maxim's memory add over a searchable log".
- **The notes arm is specified per prereg**, with one shared skeleton, cap placement and tuning protocol, and a task
  slot that may differ. The table says "same protocol, task slot differs".
- **`maxim_all_off` is not run.**

## The recall experiment

Skeleton: [../experiments/recall_floors_prereg.md](../experiments/recall_floors_prereg.md). In short:

- A **new claim** with its own prereg, not an extension of Exp 63c's gate. Exp 63c excludes paraphrase cues and
  scores retrieval inside the ranker, which the bare and notes arms do not have.
- Three factors: fact **load** swept below and above the notes cap, cue **overlap** with the stored fact (full,
  partial, none, measured with the shipped key function), and planted versus never-planted probes.
- `full` is forecast **before freeze** to lose the zero-overlap cells: the shipped ranker returns nothing for a cue
  that shares no stemmed word with the record.
- It runs after the bare and notes arms exist, never as their shakedown, and never feeds B4's notes tuning or
  freeze points.

## Table shape

- One row per outcome; columns per arm within a block.
- Per row: the frozen verdict verbatim, estimate and interval, n, failures and missing rows, model, mode, body,
  the ledger status it leaves, and one plain sentence. Losses are as visible as wins.
- A **mechanism column** states which system the measured path ran through and which named systems were off or
  dormant on it, as code fact. It names no system the path did not exercise.
- A **tier column** on context rows: invariant, innate prior or learned.
- Cost columns come from the same runs and count every model call, including notes writing and safety-review
  calls. They are labelled "cost under the test protocol" and are never summed or ranked across rows.
- On the rig, Maxim is deterministic given its inputs, so its seeds sample rig noise. The table says so.
- Under the table, **what it does not measure**: forgetting and interference over many sessions, contradicted
  facts, valence-weighted retention, time-of-day effects, consolidation benefit, recall by meaning, reflex latency,
  behaviour when the LLM is unavailable, agent-to-agent transfer.

## System-benefit assessment (a long-term line, wider than this release)

Owner direction, 2027-01-01: the project should grow a standing way to say **what each system contributes on a
task, and whether a change to a system made the task better or worse**. The 1.4.0 table is its first use, not its
whole scope. Design is owed; nothing here is built.

What 1.4.0 already gives it:

| Comparison | What it isolates |
|---|---|
| Recall: `full` − keyword-log twin | Maxim's loop with its store against a bare loop with the same keyed log. Forecast zero; a difference belongs to what the twin does not copy, not to a named system (corrected 2027-01-02 by the recall design review) |
| Recall: twin − `llm_notes`, across the load sweep | An unbounded searchable store against a capped file |
| B4: `full` − `maxim_notes` | The stored memory, separate from Maxim's prompt scaffolding |
| Minecraft: the tabular learner keyed on EC clusters − keyed on raw sensors (both ran in B1) | What EC clustering adds |

Working rules for the line, to be tested in its own design pass:

- **Start from what is on the path.** A system that is off or dormant on the measured path contributes zero by
  construction. The mechanism column records that first, so no ablation is spent proving it.
- **Subtraction before ladders.** One system removed or replaced by its plainest equivalent, on a task where it is
  live, says more than switching every system on in turn.
- **Ride on the ledger.** Each Tier-1 row already names the changes that force a re-run (`Re-run on:`), and T4
  walks them. A change to a system re-runs the rows that name it, on the pinned task, and reports before and after.
  That is the regression half of this line and needs no new mechanism.
- **A bio-inspired name is not a measured benefit.** A system's row is `[engineering]` until a comparison earns it.
- **Open:** whether the stack builder can switch single systems on and off today (not checked), which tasks form
  the pinned set, and what a cheap offline tier looks like beside the live one.

## What the review changed

| First sketch | After review |
|---|---|
| Recall runs first and doubles as a shakedown of the new arms | Shakedown data never counts; recall has its own prompt tuning and freeze, after the arms exist |
| Fact loads above the notes capacity | A single load above a chosen cap measures the cap; load is swept across it |
| One win / tie / loss rule for every row | Each cell prints its prereg's verdict; a label needs a mapping fixed before freeze |
| Cost as a fourth dimension | Cost has no prereg, so it is columns from the same runs |
| A coding row where possible | Not measured in 1.4.0, and said so |
| Exp 60/61/62 as the outcome-learning fallback | No fallback: they are a different claim, shown separately |

## Decisions

Taken by the owner on 2027-01-01 ("go with your recommendations"). They are recorded here as proposed text; each
moves to DECISIONS.md when T4b is adopted.

| # | Decision | Taken |
|---|---|---|
| 1 | Is recall's full-overlap result T1-16's owed notes floor? | Yes. A loss moves T1-16 to `PARTIAL (narrow: floor matched)`. Refined 2027-01-02 into the strict mapping in the recall skeleton's §Ledger |
| 2 | E1 has no recorded outcome by the cut | 1.4.0 waits (the strict option) |
| 3 | Recall ends inconclusive at its planned size | Shippable, if the size was frozen beforehand and the instrument checks passed. An abort, a short run or a failed check blocks |
| 4 | Notes cap in recall | Fixed at 256 tokens, with the load sweep; memory tokens rendered per arm are reported |
| 5 | Keyword-log twin | Run it |
| 6 | Coding agent | One "not measured in 1.4.0" row |

Still open:

- **Machine and model for recall.** The rig's machine collides with E1's hours; the GPU machine collides with B4's
  booked window.
- **Sampling parity.** Recall waits for the shared sampler settings and per-request seed that B4 needs, or its rows
  are labelled with the fixed temperature and no seed.
- **The coding line's place.** A 2026-12-27 direction on the coding agent's staging is not recorded on main. If it
  changes the coding fence it needs its own DECISIONS.md entry.
- **Recall's scientific parameters:** load levels, equivalence margin, block count, the chance ceiling for the bare
  arm.

## Order and slots

1. Now, on paper: this plan, the recall prereg draft and its four-lens review.
2. The bare loop and the notes arm (#1352, #1353). The bare loop's entry condition, the `start_simulation_mode`
   decomposition, is unmet today.
3. Recall: a separate shakedown that is never pooled, then freeze, then the run. Not ahead of B4's stages.
4. B4 and E1 at 1.4.0, as the roadmap already has them.

The recall run rides on the arms B4 needs anyway. Its own additions are larger than this plan first said
(corrected 2027-01-02): the design review found that the Exp 63c runner cannot carry it, so it needs its own block
harness and answer judge, and on that runner's goal and model the agent never replied in words. The four-lens
review is done and folded into the skeleton (v1), which lists the owner decisions and build prerequisites:
[recall_floors_prereg.md](../experiments/recall_floors_prereg.md).

## Record edits owed when T4b is adopted

- `docs/plans/roadmap_1_4.md`: §Release thresholds (T4b), a dated note in §What is NOT in 1.4, §Schedule, §Record
  edits; the stale rig-hours line for B4.
- `docs/plans/baseline_floors.md`: §Arms and §Stages B3/B4, once B4's current design is on main.
- `DECISIONS.md`: T4b and decisions 1–6.
- `docs/plans/outstanding.md`: the backlog row. `docs/publication_guide.md`: the checklist line.
- `docs/plans/roadmap_1_3_x.md`: §1.4.0.
- `docs/plans/behavioral_graduation_candidates.md`: T1-16's floor cell; a recall row if the claim gets one.
- `docs/experiments/evidence_pass_table.json`: the recall verdict kind.
- `README.md`: the table at the cut.
