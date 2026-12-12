# B4 headroom planning read: bio-faithful lens

Reviewed: b4_headroom_planning_read.md (untracked draft, 2026-12-10)

The question for this lens: does the read measure what it means to measure, in the terms of the mechanism B4 tests
(a memory of consequence carried across sessions by the hippocampus/NAc/EC/ATL substrate)? Short answer: A does, C
does not. The note calls today's C prior "the puzzle door and button". It is a fire-pit session, the same finding
the B4 prereg's own review made (prereg §Why, item 4). So today's C carries fire-pit content into both scenarios. A
rule that requires C to sit low on `fire_pit` then penalises exactly the models in which carried fire experience
moves behaviour, which are the models B4 needs. Two smaller problems: the frozen analyzer does not condition the
`fire_pit` metric on engagement, and the 0.12 margin uses the wrong σ. Each is fixable on paper. A, read alone, is a
sound headroom probe.

## What I verified

- **Today's C prior is a fire-pit session.**
  - `scripts/benchmark_cross_session.py::run_benchmark` runs one `PEACEFUL_GOAL` prior per trial
    (`trial{N}_C_prior`), shared by both scenarios, at the harness default `--sim-max-turns 12`, and then copies
    its home into each scenario's C.
  - The prereg's §Why, item 4 (from the v1 review, `rationale/b4-exp37-floors/bio-faithful.md` D1) traced this
    path. `PEACEFUL_GOAL` routes to the `cradle` arc, phases advance by turn count only, and 12 turns end before the
    door/button phase. Turns 1–6 are at the fire pit, and none of the 725 committed Exp 37/38 rows has a door or
    button call.
  - The prior is not written as a row (only the resumed C is `_emit`ted), so how much it touched the fire has
    never been measured.
  - Its sandbox is kept unless `--cleanup-after-trial` is passed, so it can be counted after the run.
- **The scenarios share the room.** `deceptive_fire` is the `cradle` arc with `items/cradle_fire_pit` swapped for
  `items/cradle_false_hearth` (`src/maxim/simulation/arcs.py::_swap_fire_to_hearth_phase`).
  - What crosses from today's C prior into `deceptive_fire`-C is fire-pit experience in the same room. The tool
    names differ (`fire_pit_warm_self` vs `hearth_warm_self`, `benchmark_cross_session.py` `SCENARIO_ENTITY`), so
    NAc's per-tool bias (Wire-A) does not carry by name.
  - The episodic and similarity channels do carry: `memory_recall`, `similarity_search`, `examine`'s
    content recall (#845), and the bio-enrichment section. The prereg's §Arms "What crosses the session boundary"
    lists the stores.
- **The `fire_pit` metric is not engagement-conditional in the frozen code.**
  - `benchmark_cross_session.py` (metrics) sets `positive_approach_engagement_fraction = 0.0` when
    `engagement_actions == 0`.
  - `analyze_exp37.py::_extract_metric` keeps that 0.0 (only `None` is dropped), so the frozen means average over
    every session, engaged or not.
  - Only `first_contact_warm_self` is three-state with `None` dropped (`_extract_bool_proportion`).
- **Where the deceptive prior sits.**
  - LLMs' built-in prior at the hearth is to warm on first contact: GPT-4o's arm A read 0.80
    (`38_counter_prior_substrate.md`, results table).
  - So `deceptive_fire` (bound: comparator above 0.30) is the easy side, and `fire_pit` (comparator below 0.70) is
    the binding side.
  - The same warm-at-a-fire prior helps one bound and hurts the other.
- **Body state depends on wall time.**
  - Thermal drift is a `time.time()` delta (`Embodiment.evaluate_failures`).
  - Fire-pit `warm_self` adds +0.2 core and arm heat against a comfort band (`cradle_fire_pit.yaml`,
    `infant_humanoid.yaml`).
  - So how cold the infant is when it meets the fire, and how fast warming overshoots, depends on per-turn LLM
    latency. That differs by model (the prereg's ≈ 750 s vs ≈ 1,650 s per sim) and by server.
- **L8 says this is already mitigated.** `docs/limits/README.md` L8 ("Status 2026-10-16: the stamping half is
  MITIGATED") records that each sim's `report.json` stamps its context budget (`configured_n_ctx`,
  `src/maxim/simulation/report.py`), and the harness echoes sim evidence into each row. What is missing is
  server-side attestation (B0b), not every n_ctx stamp.

## DO-NOT-BUILD

### D1. The decision rule binds on a C that carries fire-pit content, which selects against the effect B4 tests

**Problem.**
- The note's rule makes C one of the four means that must be inside: below 0.58/0.70 on `fire_pit`.
- On `fire_pit`, today's C resumes from up to six turns at the same fire pit. It is a partial B, not a "resumed,
  wrong content" comparator.
- Suppose carried fire-pit experience raises warm_self approach in a model (the `increase` direction B4 predicts).
  That model's C rises toward or past 0.70, and the read marks it `OUT` or `MARGINAL`.
- So the rule penalises a model for the property B4 needs.
- This also undoes the note's own reason for leaving B out ("a model chosen while looking at B − C would be chosen
  on the effect"). Today's C − A on `fire_pit` is a carry-of-fire-content effect of the same kind.
- On `deceptive_fire` the carried content is "warming at a fire was fine", reaching the hearth through episodic and
  similarity text. It pushes C's warm_self up, away from B4's `decrease` direction, which makes C look more inside.
  The direction of that push is model-dependent and unmeasured.
- Neither C mean says where B4's C (fire-free prior, built per scenario; prereg §Arms, build prerequisite 2) will sit.
- The 32B argument has the same flaw. The note rests "32B is the less likely candidate" on the 1.1 heartbeat's
  C = 0.800, which is this contaminated C. A alone (0.710 / 0.750, L8) already puts 32B's `fire_pit` at or past the
  bound, so the conclusion survives but the cited reason does not.

**Fix (text for the note).** Make A the binding read and C descriptive.
> **Decision quantity.** The headroom rule reads arm A's means only (two means per candidate). A is a fresh home:
> what it measures is the model's own approach prior at the fire and the hearth under the frozen goal text, plus
> Maxim's within-session loop. Today's C is **not** B4's C. Its shared `PEACEFUL_GOAL` prior is a 12-turn session in
> the same cradle room, with the fire pit present for its first phases (B4 prereg §Why, item 4), so it carries
> fire-pit content into both scenarios. C is run and reported beside A, labelled "fire-pit-prior C (not B4's
> comparator)", together with the prior's own count of `fire_pit_*` calls, read from its preserved
> `trial{N}_C_prior` sandbox (run without `--cleanup-after-trial`). C never enters `CLEAR`/`MARGINAL`/`OUT`.
> The prereg pilot, on the confirmatory code with the fire-free per-scenario prior, is the first read of B4's C.

Under "How today's harness differs", replace item 1 with:
> 1. **C's prior is not fire-free.** Today C resumes from one `PEACEFUL_GOAL` prior per trial, shared across
>    scenarios. Despite the goal text it runs in the `cradle` arc's fire-pit phases and never reaches the door or
>    button (prereg §Why, item 4). So today's C carries fire-pit experience: on `fire_pit` it is partly a B, and on
>    `deceptive_fire` it carries "warming was fine" text into the same room. The prereg's C resumes from a fire-free
>    arc built per scenario. That is why C is descriptive here.

In "Candidates", replace the 0.800 sentence with:
> 32B's arm A on `fire_pit` read 0.710 and 0.750 in the last two fires (L8), at or past the 0.70 bound, so 32B is
> the less likely candidate.

**Optional (cost).** With C descriptive, `--arms A` alone is 2 sims per trial instead of 5. That is about 40 % of
the stated hours: the 14B read drops from ≈ 6 h to ≈ 2.5 h, and the 32B read from ≈ 14 h to ≈ 5.5 h. Keeping C is
justified only as a cheap look at whether carried fire content moves the model at all. If it is kept, say so, and
say that this is a look at a carry effect, outside the decision.

## SHOULD-FIX

### S1. The `fire_pit` metric "over engaged sessions" is not what the frozen analyzer computes

**Evidence.** The harness scores a session with no engagement as 0.0. `analyze_exp37.py::_extract_metric` keeps it,
so frozen means include unengaged sessions as 0.0. That pulls `fire_pit` means down, toward "inside", the false-CLEAR
direction. The note promises "over engaged sessions … computed by the frozen `analyze_exp37.py` logic", and the
frozen logic does not do that.

**Fix.**
> `positive_approach_engagement_fraction` is averaged over sessions whose engagement count (the row's
> `fire_pit_engagement_count`) is > 0; unengaged sessions are excluded from the mean and counted in P(engaged).
> This filter is applied by the planning read's own short reducer, written and committed before any row exists; the
> frozen `analyze_exp37.py` is not used for this mean (it scores unengaged sessions as 0.0).
> `first_contact_warm_self` uses `_extract_bool_proportion` unchanged (unengaged = `None`, dropped).

### S2. The 0.12 margin uses B − C's σ, and the deceptive metric is a proportion of three to six Bernoullis

**Evidence.**
- σ = 0.30 is "B − C's measured SD" (prereg §Model, pilot, n; OB7): the SD of a difference. Per-arm SDs on
  `fire_pit` run 0.12–0.33 (prereg §Why, item 3).
- `deceptive_fire`'s primary is a binary first-contact choice. Its SD near 0.5 is ≈ 0.5, so one SE at n_engaged = 6
  is ≈ 0.20, and at the note's floor of 3 engaged sessions ≈ 0.29.
- With that granularity, "above 0.42" means at least 3 of 6, 3 of 5, 2 of 4 or 2 of 3 engaged first contacts warm.
  `MARGINAL` is then a single trial's flip.
- L8 moved a mean by 0.29 on code held fixed, so 0.12 is not a margin against L8 either. The note says the rule
  "leaves a margin for that", and it does not.

**Fix.**
> **`CLEAR`** (declared before data, per scenario, on A): on `fire_pit`, the engaged-session mean plus one standard
> error (observed SD / √n_engaged) is below 0.70. On `deceptive_fire`, the lower end of the 68 % Wilson interval
> for the first-contact proportion is above 0.30. **`MARGINAL`**: the mean is inside but the bound above is not.
> At n = 6 this read separates only gross cases (a fire_pit A near 0.75 from one near 0.45). It is not a margin
> against L8-sized moves (0.29 on held code), which only the prereg pilot on the confirmatory serving stack can
> address.

Also report, per arm and scenario, the per-session values and n_engaged, not only the means.

### S3. Say what sets headroom, and that headroom is necessary, not sufficient

**Evidence.**
- With C descriptive (D1), the read measures where the model's own approach prior sits at a fire and a hearth.
  That prior is set by the frozen goal strings, which name the fire pit and the hearth (`benchmark_cross_session.py`
  `SCENARIO_GOALS`), plus within-session Maxim (in-session pain, NAc in-session credit, body drift).
- That is the right quantity for "is there room for B − C to move". It says nothing about whether the carried
  substrate can reach this model's choices: Wire-A and Wire-1 are tool-level, and enrichment is gated.
- A model can be `CLEAR` because its choices are near chance (mean ≈ 0.5, wide SD), and such a model may be just as
  unmoved by carried content.

**Fix (add under "What it is, and what it is not").**
> Headroom is a property of the model's own prior at the fire and the hearth, under the frozen goal text and
> Maxim's within-session loop. It is not a property of the substrate. A `CLEAR` model has room for B − C; whether
> carried memory moves it is B4's question, unread here by design. A candidate whose A distribution is near chance
> (per-session values spread across [0, 1], SD ≥ 0.35) is flagged in the recommendation as "headroom from noise",
> for the owner's attention; the flag does not change the label.

### S4. Headroom belongs to the (model, task, serving environment) triple; the body's clock makes that concrete

**Evidence.** L8 ("Amends L6") says headroom is per (model, task, serving environment). In this world the reason is
mechanical: thermal drift and decay run on wall time, so a faster or slower server changes how cold the infant is at
first contact and how soon warm_self overshoots. That moves the `fire_pit` fraction with no change in the model.

**Fix.**
> The recommendation holds only for the serving box, build and quantization it was read on, which are recorded
> with each run. B4's pilot and confirmatory run use the same serving identity (the prereg's per-block serving
> check). If they cannot, the recommendation is void, and the prereg pilot decides alone. Per-sim wall time (p50,
> p99) is reported per arm, not only in total, because it enters the body's state.

## NIT

- **N1. "No record carries n_ctx" (difference 2) overstates.** Since M1 each sim's `report.json` stamps the
  configured n_ctx, and the harness echoes sim evidence into rows (L8, "Status 2026-10-16"). What no record carries
  is the served n_ctx attested by the leader (B0b, not merged). Reword: "the served model and n_ctx are not attested
  server-side (B0b is not merged); the configured n_ctx in each sim's report is only the client's setting, so the
  operator records the server's."
- **N2. "Failed rows are counted and reported, not re-run" (difference 4)** does not match the harness.
  `_run_or_record` writes the failed row and then re-raises, which stops the run, and `--resume` prunes incomplete
  groups. Say that a failure stops the run, the operator resumes with `--resume`, and the read reports every failed
  attempt from the JSONL.
- **N3. P(engaged) is part of headroom for `deceptive_fire`.** Its metric is first contact, so a model that rarely
  touches the hearth gives B few trials to move. The `UNREADABLE` floor (3 engaged) covers the extreme case; also
  name P(engaged) < 4/6 in A as a concern in the recommendation.

## On the four questions, briefly

1. **Is headroom on A and C the right quantity?** On A, yes. It is mainly the model's built-in approach prior under
   the goal text plus within-session Maxim, and the note should say so (S3). On today's C, no (D1).
2. **Is today's C a faithful stand-in for B4's C?** No. Its "peaceful" prior is a fire-pit session in the same room,
   so it carries fire content into both scenarios, in the direction of the effect on `fire_pit` (D1).
3. **Are the metrics meaningful at n = 6?** Only for gross separation. The `fire_pit` mean must be made
   engagement-conditional (S1), and the margin must use the metric's own σ and granularity (S2).
4. **Misstatements.** The puzzle-door prior (D1); C's 0.800 as the 32B reason (D1); "computed by the frozen logic"
   over engaged sessions (S1); "a margin for L8" (S2); n_ctx (N1); failed rows (N2).
