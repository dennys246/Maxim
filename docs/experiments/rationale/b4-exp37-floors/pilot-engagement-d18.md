# B4: `bare_llm` in the pilot (owner decision 18): confounding and bio-faithful lenses

Derivative design review, 2026-12-21. The decision it reviews is in
[b4_prereq7_evidence_approach.md](../../../plans/b4_prereq7_evidence_approach.md) §13.1. Its folds land there and
in the prereg's 7b amendment.

Checked and fine:
- Chain order: each chain has its own sha256 key, so the order of A and `C_prior>C` does not change.
- `pilot_equality_problems` freezes the bare scaffold at the pilot.
- Sequential fresh-home rows add no leader-load confound.
- The pilot gains the first measured bare-sim time, which decision 17 needs.

## Confounding

- **C1, DO-NOT-BUILD as written.**
  - `_b4_attempts` requires an ok row for every pinned arm. A failed `bare_llm` row therefore fails the trial attempt.
  - With n = 6, one failure is over the bound, and OB19 re-runs the same seed. A failure that recurs makes the trial
    EXHAUSTED and the pilot `INCOMPLETE (pilot)`.
  - Under decision 10 that blocks the candidate, so the bare arm's failure rate steers the model choice: the
    OB12 (a′) path that was rejected.
  - Minimal fix: move `bare_llm` to a separate, report-only engagement fire after `MODEL_CHOSEN`. Second best: in the
    pilot, leave `bare_llm` out of the attempt pass/fail decision.
- **C2, SHOULD-FIX.** A free-text skip `reason` plus §12's voids let bare engagement steer the choice. Fix: list the
  allowed OB13 skip reasons; refuse a skip for a candidate that already has a pilot verdict; state that engagement is
  never a reason to void or skip.
- **C3, SHOULD-FIX.** The owner's review of engagement is a forking path, and n = 6 cannot answer it: zero
  non-engagements in 6 still leaves a 95 % upper bound near 0.39. Fix: pre-declare the projection formula, and allow
  exactly two outcomes, recorded before the freeze amendment: fire as pinned, or hold. No design change may follow
  the review.
- **C4, SHOULD-FIX.** Report per arm P(ok row), P(metric defined | ok) and the failure causes, not engagement alone.
- **C5, SHOULD-FIX.** `bare_llm` is not a proxy for the resumed arms: carried memory can cause disengagement. Fix:
  measure every gated chain (`A>B`, `C_prior>C`, `bare_llm>llm_notes`, `bare_C_prior>llm_notes_C`), or label the
  projection a lower bound.
- **C6, NIT.** Name the measure "engaged with the entity", and cite `fire_pit_engagement_count > 0` and
  `first_contact_warm_self` being a bool.

## Bio-faithful

- **B1, SHOULD-FIX.** Excluding a whole trial on engagement selects on a post-treatment outcome.
  - In `deceptive_fire`, consequence-driven avoidance of the hearth is excluded and pushed toward `INCOMPLETE`.
  - In `fire_pit`, dropping trials where a comparator never engaged shrinks B − C toward zero.
  - Fix: report P(engaged) per arm and the B − C engagement difference with a declared direction; add a declared
    sensitivity analysis (`deceptive_fire` non-contact scored 0); add a verdict caveat when engagement differs by
    more than a declared margin.
  - The flaw predates decisions 5, 12 and 15.
- **B2, SHOULD-FIX.** Counting undefined trials toward the 10 % bound treats a behaviour as an infrastructure
  failure. Fix: a separate pre-declared bound, or the B1 sensitivity analysis.
- **B3, NIT.** Engagement is the right construct for whether the bare metric is defined, but not evidence for the
  claim, so it stays out of every gate.

Scheduling: the bare arms are not runnable yet (`_b4_block.py::RUNNABLE_ARMS` = A and B). Any option therefore
waits on B2 and the bare fence spec (prereq 1).
