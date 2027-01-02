## Environment lens (Minecraft / substrate-primary): design review of T4b

Everything below was read from `origin/main` via `git show` / `git grep`, plus the two B4 drafts. Nothing was run or edited.

### 1. What exists today

- **The rig path has no LLM in it.** `src/maxim/simulation/minecraft_harness.py` passes `llm_worker=None` and `aut_mode="substrate-primary"`. `docs/plans/baseline_floors.md` §What the dive changed adds that `MinecraftPerceptSource` renders no text for the 17 sensor channels.
- **Harnesses** live in `scripts/survival_world/`: `exp60_run.py`, `exp61_run.py`, `exp62_run.py`, `r3_run.py`, `b1_floor_run.py`, `floor_policies.py`, `scripted_water.py`.
- **Only B1 has run floors on the rig** (campaign `48ce40118c20`). Its arms were `fear`, `random`, `q_explore`, `q_explore_prior`, `q_explore_raw`, 8 clean seeds each, with no refusals. The verdict was `FLOOR_MATCHED_Q`: first-post surfacing FEAR 8/8, Q_EXPLORE 8/8, RANDOM 2/8; H1 p = 0.0035, H2 p = 1.0.
- **Exp 61 and Exp 62 floors were never run.** Their PARTIAL status is "floor matched, analytical", by owner exception #1294 (`baseline_floors.md` §Why).
- **E1 is paper.** Its prereg header reads "DRAFT v2, paper only. Not frozen; no harness exists." `drive_by_need`, `causal_decisive`, `NAc_CREDIT`, `swim_up` and `minecraft_e1` have zero hits in `src/`, `scripts/` or `tests/`, so Phase 0 items 1a, 1b, 4 and the variant body are unbuilt.

### 2. Findings

**DO-NOT-BUILD 1: the win/tie/loss/inconclusive labels do not map onto rig preregs.**
- E1 gates on one-sided exact permutation tests with an intersection-union rule, and its verdicts are `FLOORS_BEATEN / AVOID_ONLY / RESOLVED_ONLY / FLOOR_MATCHED / INCOMPLETE` (`e1_conflict_prereg.md` §DVs, gates and statistics). There is no equivalence margin.
- B1's "floor matched" is a non-rejection at n = 8 (p = 1.0), not a demonstrated tie.
- `roadmap_1_4.md` §Release thresholds defines a recorded outcome as one whose §Outcome "leads with the frozen status verbatim".
- **Change:** rig cells carry the frozen verdict verbatim, per DV (E1 has two gated DVs, so two rows). A "tie" label appears only if E1's prereg gains an equivalence margin before its freeze. Never relabel B1 after the fact.

**DO-NOT-BUILD 2: Exp 60/61/62 context rows under the E1 dimension contradict E1's own prereg.**
- E1 §Not claimed lists "any comparison with Exp 60/61/62's rows".
- Exp 60 is not outcome learning of the action. The B1 prereg says WHICH act "comes from a designer-specified defensive prior" and "needs no executed training actions".
- **Change:** put those rows in a separate block titled along the lines of "earlier survival results, floor matched". Exp 60 reads "learned WHEN (situation fear) + innate prior for WHICH; floor matched by tabular Q (run)". Exp 61/62 read "floor matched, analytical (no rig run, owner exception)". No outcome label on any of them.

**SHOULD-FIX 3: the plan's LLM-free arm list drops arms the repo obliges.**
- `baseline_floors.md` §Why: "the mechanism twin… is RUN as an explicit arm, so a rung reports its gain over the twin as well".
- E1 also requires the anchors ALWAYS_ESCAPE and EAT_ONCE_THEN_ESCAPE in the claim text if they match MAXIM on a DV.
- **Change:** the rig row shows `full`, `tabular_q` (= Q_EXPLORE), `random` and TWIN, and the takeaway sentence carries the anchor clause.

**SHOULD-FIX 4: the table has a structural hole, and it must be printed as one.**
- `bare_llm` and `llm_notes` cannot exist on the rig. A bare LLM would surface from priors; the 4.3 s window leaves about 2 s for an LLM call; `llm_notes` has nothing to learn from propose-only training. An LLM arm there is stage B5, "Later" (`baseline_floors.md`).
- **Change:** split the table into two blocks by path, each with its own arm columns. Cells for arms that do not exist say "no such arm (no LLM acts in this world)", never blank or "n/a". Add one sentence that the blocks are not comparable across paths.

**SHOULD-FIX 5: T4b's "required dimensions" duplicates T3 for dimension (c) and hides the dependency chain.**
- T3 already requires "E1 has a recorded outcome", and T1 requires items 1a, 2, 4 and nine pilot rows.
- E1's §Freeze prerequisites add: a composed-loop replay, item 1b's `NAc_CREDIT`, a typed arming gate in `src/`, item 5, the hunger setter, and a delta design round. Then a pilot and a campaign of about 8–9 h.
- The prereg allows the replay to send the design back to review, so E1 is far from a harness.
- **Change:** T4b cites T3 for (c) rather than restating it. There is no honest fallback row that satisfies (c): B1 is a different claim. If E1 slips, the release waits or the owner amends T3 on the record.

**SHOULD-FIX 6: "uncertainty" means something different for MAXIM on the rig.**
- E1 §The claim and the hypotheses: "MAXIM is deterministic given its inputs, so its seeds sample rig noise, not a learner's variance (stated beside every MAXIM result)."
- **Change:** carry that sentence into the table footnote.

**SHOULD-FIX 7: the cost row has little to aggregate on the rig.**
- B1 rows record per-call `t`/`t_return`, `first_post_latency_s`, ticks, `rig.tps`, attempts, refusals and `loop_liveness_ticks`.
- They record no tokens, no cost, no per-decision compute time, and no per-arm wall time. `attempt_start` and `row` share a timestamp; I computed only the campaign span, about 1.64 h for 40 arm-seeds.
- `first_post_latency_s` is a behavioural DV, not compute latency.
- **Change:** the rig cost row reports tokens as 0 (no LLM), experience cost (executed episodes or actions to criterion, which B1's prereg already reports), attempts, refusals, and campaign wall time. If per-decision compute is wanted, E1's harness must stamp it; that is a small addition to decide before its freeze.

**SHOULD-FIX 8: parity is on state keys, not on experience.**
- Q_EXPLORE keys on the same EC clusters as the live agent; Q_RAW on raw sensors; floors go through `SubstratePolicy`.
- In B1, FEAR trained propose-only (zero executed actions) while the Q arms had 10 executed episodes. E1 fixes this by arming MAXIM like the floors, with executed training.
- **Change:** a footnote on any B1 row states the experience asymmetry.

**NIT 9: the roadmap's rig hours for B4 are stale.** `roadmap_1_4.md` says B4 is "5–12 days of a held rig"; B4 build plan §Owner's machine plan puts it on the Linux GPU box.

### 3. What this domain can contribute

- **1.4.0:** E1's two-DV row, only if T1 and T3 land. A separate, clearly labelled block for B1 / Exp 60–62 at PARTIAL. A thin cost row (experience, refusals, wall time).
- **1.4.x:** any LLM arm in Minecraft (B5), E2/E3, generalization, and run floors for Exp 61/62.

### 4. Owner decisions needed

- Does E1's prereg gain an equivalence margin before freeze, or do rig cells stay verdict-verbatim? I recommend verbatim.
- If E1 has no recorded outcome by the cut: wait, or amend T3/T4b on the record? Waiting is the strict option.
- Rig booking. B1's prereg rule 11 refuses a campaign unless the leader proxy is idle, and the roadmap's Track C says "one rig, one operator". If the recall experiment uses the mini's LLM, it excludes E1's pilot and campaign hours.
- Should E1 stamp per-decision compute time?

### 5. Interpreted or assumed

- I treated the plan's `full` as E1's MAXIM arm and `tabular_q` as Q_EXPLORE.
- UNVERIFIED: which machine the recall experiment runs on.
- I did not read Exp 61/62 rows in depth, so their record fields are unverified.
- One unrelated note (a privacy observation about older committed data) was removed from this copy and raised with the owner directly.
