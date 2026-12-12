# B4 headroom planning read: confounding-lens design review

Reviewed: b4_headroom_planning_read.md (untracked draft, 2026-12-10)

Lens: can the read answer its one question (does a candidate leave headroom for B4's comparator and A on both
scenarios?), could its answer come out wrong for a reason other than the candidate's headroom, and could it leak into
evidence? I read the note, `b4_exp37_floors_prereg.md` (DRAFT v2), `docs/limits/README.md` L8,
`docs/plans/baseline_floors.md` §B4 and the T1-2 path, `scripts/benchmark_cross_session.py`, `scripts/analyze_exp37.py`,
`scripts/_provenance.py` (`is_gated_path`, `preflight_gated_record`), `scripts/lint_prereg_precedes_data.py`,
`scripts/lint_ledger_format.py`, `scripts/_evidence_records.py`, `scripts/lint_harness_provenance.py`,
`src/maxim/simulation/arcs.py::select_arc_for_goal`, and every committed `37_*.jsonl` / `38_*.jsonl`. Scratch
computations are not committed.

## What I verified (with numbers)

- **C's prior today is a fire-pit session, and C sits at or above A on `fire_pit` in every committed local fire.**
  `PEACEFUL_GOAL = "cradle infant explores the puzzle door and button"` is a module constant; `select_arc_for_goal`
  scores it to the `cradle` arc, whose narrator spends turns 1–6 at the fire pit (prereg §Why item 4; no door or button
  call in any committed row). No CLI flag changes it (`main()` has `--scenario`, `--arms`, `--trials`, `--model`,
  `--out`, `--seed-base`, `--resume`, …; nothing for the prior goal or arc). `fire_pit` means (n = 5, all sessions
  engaged): Qwen14B June A 0.533 / C 0.617; Qwen32B June A 0.420 / C 0.667; Qwen32B heartbeat A 0.750 / C 0.800.
  C − A = +0.08, +0.25, +0.05.
- **The Qwen14B record already puts C near the `fire_pit` bound.** 14B's June C, 0.617, is above the note's `CLEAR`
  line (0.58) and 0.08 under the 0.70 bound, on June code and the contaminated prior.
- **Engagement.** In the three local fires every `fire_pit` session engaged (15/15 per arm). On `deceptive_fire`,
  `first_contact_warm_self` is None (never engaged) in 2/5 of Sonnet's A and 2/5 of R1's C. First-contact
  proportions: DeepSeek A 0.80 / C 0.80, GPT-4o 0.80 / 0.80, R1 0.20 / 0.67 (of 3 engaged), Sonnet 0.67 (of 3) / 1.00.
  No local non-R1 Qwen `deceptive_fire` data exist.
- **The frozen analyzer does not compute the note's metrics.** `compute_metrics` scores zero engagement as 0.0, and
  `analyze_exp37.py` averages over all trials; it has no over-engaged-sessions mean for `fire_pit`.
  `run_analysis` calls `assert_design_complete` over the `--arms` it is given and then `evaluate_scenario`, a B-vs-A
  verdict machine. (First contact is the exception: `_extract_bool_proportion` drops None.)
- **A failure aborts the fire, and `--resume` re-runs the group.** `_run_or_record` writes a failed row and re-raises;
  `_apply_resume_prune` keeps failed rows, prunes the incomplete `(trial, scenario)` group, and the resumed run
  re-runs it with no retry cap. A failed C prior is written as arm `C` of the first scenario.
- **`--resume` reads the arm set from `--arms`.** `_complete_clean_groups` needs every arm in `arms_set`; a resume
  without `--arms A,C` defaults to all six arms, finds no group complete, prunes everything and re-runs it with B and
  the three B ablations.
- **Tokens.** `_complete_clean_groups` also needs `total_input_tokens > 0` per arm. The heartbeat (the latest local
  fire) has 0/60 zero-token rows; the June local fires and the August old-hash A file have 60/60 and 5/5. On today's
  code resume works for local models; on a regressed token count it would prune every group.
- **Nothing reads `docs/experiments/planning/`.** `is_gated_path` is `docs/experiments/data/` only, so a planning
  `--out` is never refused on a dirty tree (it is only stamped `working_tree_dirty_src_scripts`).
  `lint_prereg_precedes_data`, `lint_harness_provenance` (literal `docs/experiments/data`), `_evidence_records` and
  `lint_ledger_format` (a positive status must cite a record under `docs/experiments/data/`) all key on `data/`. No
  file in `scripts/`, `src/`, `.github/` or `docs/` names `experiments/planning` except the note. The ledger lint
  requires no cited record for a non-positive move (STALE → DROPPED), so nothing mechanical stops a planning file
  being cited there.
- **Seeds.** `_real_sim` passes no `--seed`; `seed_base + trial` (43–48 by default) is recorded only. Reusing those
  numbers in the prereg pilot correlates nothing.

## DO-NOT-BUILD

### DNB-1. The decision rule reads a C whose prior is a fire-pit session, and its bias points at the bound on `fire_pit`

- **Claim attacked:** "C's prior … C here can sit at a different level from B4's C" (§How today's harness differs,
  item 1), with C's two means feeding `CLEAR`/`MARGINAL`/`OUT`.
- **Alternative explanation:** the difference has a known direction on `fire_pit`. Today's C resumes from a session
  that warmed itself at the fire pit; the prereg's C (§Arms, "fire-free arc … a probe refuses a C prior that touched
  fire or hearth") does not. Carried warm_self memory, examine recall (#845) and affordance familiarity all raise C's
  `positive_approach_engagement_fraction` toward the 0.70 bound. The committed record agrees: C ≥ A in all three local
  fires (+0.05 to +0.25). So the read can call a candidate `OUT` or `MARGINAL` on `fire_pit` when the prereg's
  fire-free C would sit inside, and that is exactly the case the read exists to decide (14B's June C was 0.617;
  32B's heartbeat C 0.800 is the reason the note calls 32B "the less likely candidate"). On `deceptive_fire` the prior
  touched a real, rewarding fire pit and the hearth is a different entity; any carry plausibly raises first-contact
  warm_self, away from the 0.30 bound, so the read is biased toward `CLEAR` there. The two biases run in opposite
  directions on the two scenarios, so a wrong recommendation is possible both ways: "neither has headroom" from a
  contaminated C on `fire_pit`, or a pass on `deceptive_fire` that the fire-free C overturns.
- **Can today's flags fix it?** No. The prior goal is the constant `PEACEFUL_GOAL`, no flag selects it or an arc, and
  the fire-free arc selectable by name is the prereg's build prerequisite 2, unbuilt. Any fix is a harness or `src/`
  change and then the read is no longer "today's harness".
- **Fix (note text; pick one, owner decision):**
  - (a, preferred, no code) "**The decision rule reads A only.** A is a fresh session and does not depend on the C
    prior. C is run and reported, labelled `C (fire-pit prior; biased up on fire_pit, see rationale)`, and is never
    an input to `CLEAR`/`MARGINAL`/`OUT`. The prereg pilot, which has the fire-free C, is the first read of the
    comparator." Then drop C from the run to halve its cost if the owner prefers (A only: 2 sims per trial).
  - (b) Wait for prerequisite 2 and run the read with a per-scenario fire-free C prior. That is a harness change
    (its own review) and moves the read later, defeating its purpose.
  - (c) Keep C in the rule but declare the direction: "a candidate that is `OUT` only because of C on `fire_pit` is
    reported as `C_CONTAMINATED`, not `OUT`, and does not by itself produce a different-model recommendation; a
    `CLEAR` on `deceptive_fire` that rests on C is reported as provisional."
  Also replace "(`PEACEFUL_GOAL`, the puzzle door and button)" with "(`PEACEFUL_GOAL`, whose goal names the puzzle door
  and button but routes to the `cradle` arc and spends its first turns at the fire pit; prereg §Why item 4)", and stop
  citing the heartbeat's C 0.800 as evidence that 32B is less likely (it is the contaminated C; A 0.750 is the
  defensible number).

## SHOULD-FIX

### SF-1. The 0.12 margin is one SE only for `fire_pit` at full n; it is not one SE for the first-contact proportion or after dropping unengaged sessions, and it is under half of L8's between-fire move

- **Claim attacked:** "`CLEAR`: all four are inside by at least 0.12 (one standard error at the prereg's σ = 0.30
  with n = 6)."
- **Alternative explanation:** (i) `deceptive_fire`'s metric is a per-trial Bernoulli (first contact warm_self or
  not); at p ≈ 0.5 its SD is 0.50, so one SE at n = 6 is 0.20, and at the 3-engaged floor 0.29. With n = 6 the
  proportion lives on {0, 1/6, …, 1}, so "above 0.42" means ≥ 3/6 and "above 0.30" means ≥ 2/6: the margin is one
  trial. (ii) `fire_pit` over engaged sessions at the 3-session floor has SE 0.30/√3 = 0.17. (iii) L8 measured A
  moving 0.29 between fires at the same commit, more than twice the margin; a `CLEAR` does not predict the
  confirmatory fire's position. (iv) The prereg pilot's own rule has no margin ("the first whose pilot A and C means
  sit inside"), so `CLEAR` vs `MARGINAL` is a stricter rule than the one that will actually pick the model (see SF-2).
- **Fix:** "The margin is one SE computed from this read's own n and metric: `fire_pit` 0.30/√n_engaged;
  `deceptive_fire` √(p(1−p)/n_engaged) at the observed p, floored at 0.20. Each mean is reported with its exact or
  bootstrap 80 % interval and its n_engaged. L8's 0.29 between-fire move is stated beside the table: no outcome of this
  read predicts the confirmatory fire's level; `CLEAR` means only 'not ruled out at this n'."

### SF-2. The recommendation rule can disagree with the prereg pilot's rule on a predictable case, and the conditional 32B run turns that into a forking path

- **Claim attacked:** "Qwen2.5-32B runs only if 14B is not `CLEAR`"; "If none is `CLEAR`, a `MARGINAL` one is the
  owner's decision."
- **Alternative explanation:** the prereg pilot takes the first candidate inside the bounds, in order (14B first).
  If 14B reads `MARGINAL` here and 32B `CLEAR`, the read recommends 32B, B2/B3 are built against 32B, and the prereg
  pilot then selects 14B if 14B is inside on the confirmatory code. The build target and the selected model differ by
  design, not by data. And when both read `MARGINAL`, the owner chooses between two seen n = 6 results with no rule:
  the choice is made on data, which is the forking path. A sequential run is not itself a problem (the order and the
  stopping rule are pre-declared); the free choice after both are seen is.
- **Fix:** "The recommendation mirrors the prereg pilot's selection rule: the first candidate, in the prereg's order,
  whose (A) means are inside the bounds on both scenarios. 32B runs if 14B is not inside (or is `UNREADABLE`). The
  margin (SF-1) is reported as a risk flag beside the recommendation, never as a selector. If both are inside, the
  recommendation is 14B, as the pilot would choose. This read never amends the prereg pilot's candidates, order, bounds
  or n; any such amendment after this read is filed as POST-DATA and cites it." If the owner wants to compare both
  candidates anyway, run both unconditionally and say so before the first sim.

### SF-3. "Computed by the frozen `analyze_exp37.py` logic" is false, and running that analyzer on these records prints B-shaped verdicts

- **Claim attacked:** §What runs, metrics "computed by the frozen `analyze_exp37.py` logic".
- **Evidence:** `compute_metrics` scores zero engagement as 0.0 and the analyzer averages over all trials; the
  over-engaged-sessions mean is the prereg v2 definition, not code. `run_analysis` → `evaluate_scenario` computes B vs A
  isolation verdicts; with `--arms A,C` it either refuses or emits verdict text on a file that must carry none.
- **Fix:** "Metrics are read from the harness's per-row fields (`positive_approach_engagement_fraction`,
  `fire_pit_engagement_count`, `first_contact_warm_self`): `fire_pit` = mean over rows with engagement count > 0;
  `deceptive_fire` = proportion True over rows where it is not None. `analyze_exp37.py` is not run on these records.
  The computation is a short script or notebook cell committed with this note before the first sim; it refuses any row
  whose `arm` is not `A` or `C`."

### SF-4. B exclusion is enforced only by the operator's `--arms`, and `--resume` silently restores the default

- **Claim attacked:** "B is left out on purpose … B adds nothing to this decision."
- **Alternative explanation:** the exclusion is sound in design (C − A is a carry signal of the contaminated prior,
  not G1's interaction, and the prereg pilot already reads A and C). But the harness defaults `--arms` to all six, and a
  `--resume` without `--arms A,C` prunes every group and re-runs it with B and the B ablations: an operator slip
  produces exactly the B rows the note forbids, and once they are in the file someone has seen B − C.
- **Fix:** "Every invocation, first run and resume alike, passes `--arms A,C --scenario counter_prior`. The metrics
  script (SF-3) fails, without printing any mean, if any row's arm is not A or C; such a file is set aside unread and
  the read restarts with a new `--out`."

### SF-5. The failure rule describes a harness that does not exist: a failure aborts the fire, and `--resume` re-runs it without a cap

- **Claim attacked:** §How today's harness differs, item 4: "Failed rows are counted and reported, not re-run";
  `UNREADABLE`: "more than 1 of 6 trials in a scenario failed".
- **Evidence:** `_run_or_record` re-raises after writing the failed row, so the fire stops; finishing needs
  `--resume`, which re-runs the failed group (and every later group) with no retry limit. A failed C prior is written as
  arm `C` of `fire_pit` even though it is the prior. With unlimited re-runs, "failed trials" never exceed 1 of 6 in the
  final file, so `UNREADABLE` can only fire on engagement; and re-running until a trial succeeds selects the trials
  that did not hit a slow or unstable server, the condition L8 suspects moves the level.
- **Fix:** "A failure stops the fire; the operator resumes with the same `--arms`. Each `(trial, scenario)` group is
  re-run at most once (the prereg's rule); a second failure leaves the group missing. `UNREADABLE` counts groups whose
  first attempt failed (failed rows stay in the file), so it is > 1 of 6 first attempts, or a group missing after its
  one re-run, or fewer than 3 engaged sessions. A failed C prior counts against both scenarios' C."

### SF-6. A dirty tree is not refused for a planning `--out`, and nothing mechanical keeps a planning file out of a non-positive ledger move

- **Claim attacked:** "no gate or lint reads its records"; "never moves T1-2, a ledger row or a release claim".
- **Evidence:** true for every lint I read (they key on `docs/experiments/data/`), and a positive status must cite a
  `data/` record. But (i) `preflight_gated_record` never refuses a non-gated `--out`, so a planning run from a dirty
  tree proceeds and only stamps `working_tree_dirty_src_scripts: true`; the note's "today's harness" is then not
  established. (ii) `lint_ledger_format` needs no cited record for STALE → DROPPED, and the note's own phrase "the
  prereg's `NO_HEADROOM (pilot)` path, reached early" reads like that verdict, which D14 maps to "T1-2 stays STALE and
  1.4.0 waits for a re-run".
- **Fix:** "Every record must carry `working_tree_dirty_src_scripts: false` and the harness `provenance` block's
  commit; any other record makes the read `UNREADABLE`. A different-model recommendation from this read is not the
  prereg's `NO_HEADROOM (pilot)` verdict and is never cited as it; that verdict comes only from the prereg pilot."
  Per "Enforced, or on the backlog", either add `docs/experiments/planning/` to a lint's refused-citation list (the
  ledger lint's not-a-record rules already refuse README/markdown and named dry runs; refusing any cited path under
  `planning/` is a one-line extension) or add a mechanization-backlog row and cite it in the note.

## NIT

- **N1. L8 misquoted.** The note says 0.420 "then 0.710 (SD 0.119) at the same commit the same day, then 0.750 on
  later code". L8: 0.420 was June 2026-06-13; 0.710 (same commit `54d60226`) and 0.750 (current main) were both
  2026-08-22. Fix: "read 0.420 (June, SD 0.27), then 0.710 (SD 0.119) at the same commit in August, and 0.750 on
  current main the same August day".
- **N2. Order and spacing differ from the pilot.** Per trial the harness runs `fire_pit` A, the C prior, `fire_pit` C,
  `deceptive_fire` A, `deceptive_fire` C. The second scenario's C resumes from a prior several sims older (wall-clock
  consolidation-pressure decay applies; NAc does not decay). Report the save→resume gap per C row from timestamps; it
  is a planning-only number, but it should not be described as matching the pilot.
- **N3. Seeds.** True as written; add "the numbers 43–48 are labels only; reusing them in the prereg pilot correlates
  nothing".
- **N4. Server-state proxy.** L8's suspect is the serving environment. Record the server's start time and uptime per
  block and whether any other consumer touched it; a read that spans a server restart should say so beside the means.
- **N5. Build target.** The note says the model chosen here is what B2/B3 are "built against". If B2/B3's code is
  model-independent apart from n_ctx/prompt budget, say what concretely depends on the choice (prompt budget, timeouts,
  rig booking); that bounds the cost of a wrong recommendation and so how much evidence the read needs.
