## Lens: claims, ledger and release gates

Read on `origin/main` at c8662d704 and the two local B4 drafts; nothing was edited or run.

### Proposed T4b text

> **T4b — the comparison is run and reported, not won.** Required dimensions, fixed here: (a) recall, under its own prereg; (b) behaviour from carried memory = B4; (c) learning from outcomes = E1 (T3). Each has a *recorded outcome* (definition above), judged once at its prereg's planned size. These are not recorded outcomes: a typed abort, `INCOMPLETE`, `NO_HEADROOM`, pilot or shakedown rows, a run short of planned n. The README and release notes carry one dimension × arm table. Every cell is copied from a committed verdict record and gives the prereg's frozen verdict verbatim, the effect with its interval, n, failures and missing rows, model and conditions. Each row also gives the ledger status it leaves and one plain sentence. A display label (win / tie / loss / inconclusive) is used only where the prereg mapped its verdicts to labels before freeze. An arm that does not exist on a path reads "not run by design". Every 1.4 outcome recorded by the cut gets a row. Cost (tokens, wall time, aborts) is a column from the same runs, within task, descriptive. No composite score, no minimum comparative result. The required list changes only by a dated owner decision in DECISIONS.md made before that dimension's first data timestamp. T4 and BF2 are unchanged, and a table label never overrides a ledger status.

### Findings

**DO-NOT-BUILD**

1. **The four labels collide with B4 v7's frozen vocabulary.**
   - In v7 §Verdicts, `INCONCLUSIVE` (row 5) means T1-2 is DROPPED, while `NO_HEADROOM` and `INCOMPLETE` mean "1.4.0 waits". A generic "inconclusive" label blurs a shippable result with a blocking one.
   - "Tie within a predeclared equivalence margin" has no source in v7: G4b is "above zero… No size". T1-14's floor match is "analytical… argued, not run" (README).
   - Change: labels are a per-prereg mapping fixed before freeze. Otherwise "B4 v7 unchanged" is false.

2. **The recall dimension is a new claim, not an extension of Exp 63c.**
   - `exp63c_scripted_recall_prereg.md` §Claim lists under "Not claimed": "retrieval from a cue that does not share the plant's words (paraphrase or meaning)". The README's T1-16 row says the same.
   - 63c's gate (R3d, ranker displacement) cannot be produced by `bare_llm` or `llm_notes`, so answer-level scoring needs a new prereg and a new verdict kind. B1 is the precedent: separate campaign file and verdict id, with `exp60_verdict` untouched.
   - It therefore owes the four-lens design review (CLAUDE.md) and BF2's floors.
   - The plan is silent on T1-16. BF2-R1 item 6 says its floor is "owed at B3", and a loss moves it to `PARTIAL (narrow: floor matched)`. Whether this run is that floor is an owner decision (below).

3. **"Runs first and doubles as shakedown" contradicts "pilot data never counts".**
   - A recorded outcome needs a prereg frozen before the first data timestamp. Any arm fix found by the shakedown voids that run.
   - v7 tunes the notes prompt in Stage 1c. Recall running before that uses an untuned notes arm (a weak floor), or its data shapes B4's notes design.
   - Change: a separate, never-pooled shakedown, then freeze, then the run.

**SHOULD-FIX**

4. **Cost/reliability cannot be a "dimension with a recorded outcome".** It has no prereg, so it is satisfied vacuously or judged post hoc. Make it columns, with fields named in each prereg's descriptive report section before freeze. Whether v7 already captures tokens is UNVERIFIED; it captures call count and row time.

5. **"Fact loads above notebook capacity" makes notes lose by construction.** The owner's E1 rule (2026-10-16, e1 prereg §Why) is that a floor can lose "never by construction in either direction". Run loads below and above capacity and report per load.

6. **The new README table falls outside the existing claims check.**
   - `scripts/lint_claims_sync.py` checks only the table under `| Result | What was measured |`. A claim marker in any other table fails its rule R7.
   - So the new table is either unmarked and unlinted, or the lint is extended.
   - Minimal compliant form: a ledger-status column copied at the cut, a release-PR checklist line in `docs/publication_guide.md`, and one mechanization-backlog row (or an extension of M36's text) in the same commit as T4b. That is a docs edit, not a lint.
   - Do not add T4b to `scripts/release_gates.json`. Its items need test evidence plus a strict red gate, its history is shrink-only, and the bump diff may not touch it. An entry there is a new lint in effect.

7. **Selective reporting.** Conditional rungs (T5, T6, T9) recorded by the cut must get rows; the proposed text covers this.

8. **Main still describes the old B4.**
   - `baseline_floors.md` §Stages B4 and §Arms list `maxim_all_off`, n = 34, 9 arms and 612 sims.
   - v7 has 8 rows per cell, 6,144 rows, no `maxim_all_off`, and adds `maxim_notes`, which is in no arm table on main.
   - T4b must not cite v7 until it is on main.

9. **Conditions the table must carry.**
   - B4: "one frozen model, in single-decision mode on one generated scene template, after one scripted contact with each source" (v7 claim text).
   - E1: variant body (roadmap §Bodies), run from a checkout, not the wheel.
   - Context rows: show T1-13/14/15 at ledger status with dates, T1-14 as "argued, not run", and Exp 62 (absent from today's README table) included.
   - The headline still follows §Name and headline rule (E-ladder only); the table is not a headline.

10. **§What is NOT in 1.4 says "A benchmark framework" and bars coding-world and coding-agent claims.** T4b needs a dated note there. No coding-agent dimension may enter without reversing those lines.

**NIT**

11. T4b (c) duplicates T3; write it as "= T3's outcome". T2 is untouched.
12. Trigger walk (T4):
    - T1-2's "prompt construction change" fires (already STALE; B4 is its re-run).
    - T1-16 fires only if the ranker, `_query_hippocampus`, the resume path, the record shape or `memory/text.py` keying is edited. The recall run must use `full` as shipped, with no ranker change for paraphrase.
    - Build plan §5 flags a walk for T1-13 to T1-15 (A7) and "some need edits" for T1-4 (A1/A3/A4).
    - T1-13/14/15's exact trigger text is UNVERIFIED (not read).

### Schedule

- **B2/B3 (#1352/#1353):** gate 1.3.9, mid-February (`release_1_3_7.md`).
- **B4:** the longest chain (`roadmap_1_3_x.md` §Risks 4). v7 needs Stage 1c, Stage 2 (about 27 h), a pilot, then 74–200 GPU hours in a 28-day booked window. The build plan sets a 15 January on-track check.
- **E1:** DRAFT v2 with no harness; its freeze waits on a composed-loop replay and Phase 0 items. It is substrate-path, on the Minecraft rig.
- **Recall:** rides on B2/B3 but adds a four-lens review, a prereg and time on the same GPU box B4 books. Run before B4 as a shakedown, it sits on the critical path.
- **Suggested slots:** recall prereg and review on paper now; recall run after 1.3.9, in the 1.3.10 window, never ahead of B4's stages; B4 and E1 at 1.4.0.

### If E1 slips (options, not chosen)

- **A. T3 stays mandatory.** 1.4.0 waits; T4b adds nothing.
- **B. Owner moves E1 to 1.4.x** by amending T1/T3 and T4b's list. Row (c) reads "not run in 1.4.0" with dated PARTIAL context rows, and the release takes an instrument name.
- **C. B1 (`FLOOR_MATCHED_Q`, 2026-10-14) stands in for (c).** It is a 1.3 result and must be dated as such.
- **D. E1 ends in a typed abort.** That is not an outcome, so T4b blocks.

### Record edits required

- `docs/plans/roadmap_1_4.md`: §Release thresholds, §What is NOT in 1.4, §Schedule, §Record edits.
- `docs/plans/baseline_floors.md`: §Arms (`maxim_notes`, `maxim_all_off` skipped), §Stages B3/B4.
- `DECISIONS.md`: T4b, and T1-16's floor route.
- `docs/plans/outstanding.md`: backlog row.
- `docs/publication_guide.md`: checklist line.
- `docs/plans/roadmap_1_3_x.md`: §1.4.0.
- `docs/plans/behavioral_graduation_candidates.md`: T1-16 cell, and a new row if the recall claim gets one.
- `docs/experiments/evidence_pass_table.json`: new verdict kind.
- `README.md`: T1-16 and T1-2 rows at the cut.

### Owner decisions needed

1. Is the recall run T1-16's owed floor, or a new ledger row with T1-16 left at `floor: not measured`?
2. Is recall "inconclusive at planned n" shippable (as B4's row 5 is) or blocking?
3. Is E1 mandatory, and which option applies if it slips?
4. May `lint_claims_sync.py` be extended to the new table, or is it a backlog row only?
5. Does `maxim_notes` enter BF2's floor set generally, or only B4?
6. Does any coding-agent row enter 1.4.0? That would reverse §What is NOT in 1.4.

### Assumptions

- v7 and the build plan are treated as the intended B4, though neither is on main.
- "Required dimensions" is read as (a) to (c).
- No 1.3.8 or 1.3.9 plan file exists on main, so slots come from `release_1_3_7.md`.
