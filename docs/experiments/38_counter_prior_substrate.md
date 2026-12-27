# Exp 38 — Counter-Prior Substrate (pre-registration)

> **Correction 2026-12-26: the "dominance" result is withdrawn for all four models, and for Exp 40.** The hearth's harm
> never reached the agent. `warm_self` changed nothing in the body, published no pain and was credited as a success, so
> warming never produced a burn to learn from. (The word "fire" in the narration could still cause pain without any
> action by the agent: defect 1 in the account.) These fires do not show that an LLM's
> prior overrides experience, and they do not show the opposite. What was checked, what still stands and what may be
> cited: [§Correction 2026-12-26](#correction-2026-12-26-the-harm-never-reached-the-agent). The text below is kept as
> it was recorded.

> **Re-assessment 2026-10-25 ([#1301](https://github.com/dennys246/Maxim/issues/1301)): bounded at GPT-4o, DeepSeek-V3 and R1; Sonnet's interaction and ablation values withdrawn.** In the four-model fires every arm's AUT was told `respond` was NOT AVAILABLE, each call drawing a follow-up (#1260), and the generative narrator, which never sees non-speech actions, saw only delivery receipts for the `respond` calls (#1261; these records have 0 `say`/`speak`). The `respond` bursts moved turn bins and first-contact indices. **Sonnet:** in its arm A `deceptive_fire`, seeds 43 and 45 made 25 and 8 `respond` calls (seed 45 cut to 5 turns), never touched the hearth, and score 0.0 on `warm_self_engagement_fraction`, which scores a no-engagement trial as 0.0 rather than dropping it. Arm A is the baseline of the interaction and of the pooled SD, so Sonnet's interaction (+0.40 SD) and its three ablation-shrinkage values (−0.62, 0.21, 0.63 SD) are produced by the defect's channel, and the confound favours the claimed dominance: without those two trials the interaction is −0.99 SD (post hoc, so neither number is a result). They are **withdrawn** ([#1461](https://github.com/dennys246/Maxim/issues/1461)). Sonnet's dominance verdict rests on its first-contact result alone (FAIL), over 3 of 5 arm-A deceptive trials. "Dominance demonstrated across all 4 frontier models" below now reads: dominance at GPT-4o, DeepSeek-V3 and R1; Sonnet's interaction withdrawn, its verdict resting on first-contact over 3 of 5 trials. The same check leaves the other fires near their values (R1 +2.25 → +2.31, GPT-4o −0.46 → −0.33, DeepSeek unchanged at −0.62 with 0 `respond` calls) ([narrator_defects_reassessment.md](narrator_defects_reassessment.md)).

**Status:** FIRED; **result WITHDRAWN 2026-12-26** (see the correction above). *Status as recorded before the correction:* FIRED — **dominance demonstrated across all 4 frontier models** (Sonnet 4.6 / GPT-4o / DeepSeek-V3, 2026-06-11; **DeepSeek-R1-Distill-Qwen-32B reasoning axis, 2026-06-13**; 60/60 each). §5 metrics FROZEN pre-fire. R1 is the sharpest: substrate causally load-bearing (ablations drop hearth-warming below baseline) but **amplifies the wrong prior** rather than overriding it. See the Cross-model synthesis + per-model Results below. **Goldilocks follow-up CLOSED (Exp 40, 2026-06-16):** the counter-prior fired at base **Qwen2.5-32B-Instruct** — the one model where Exp 37 found a *positive* substrate signal (+1.43 SD) — also returned **dominance** (interaction +0.04 SD; B warmed the harmful hearth 0.52 vs fresh 0.50). This fills the last cell of the prior-aligned × counter-prior / frontier × Goldilocks 2×2: falsifying the prior collapses the signal *even where it existed*. See [40_counter_prior_goldilocks.md](40_counter_prior_goldilocks.md) + the "Results — qwen32b (Exp 40, Goldilocks)" section below. (Qwen14B counter-prior remains an optional future point per §8.)
**Plan:** [docs/plans/archive/counter_prior_substrate_experiment.md](../plans/archive/counter_prior_substrate_experiment.md)
**Extends:** the Exp 37 cross-session harness (`scripts/benchmark_cross_session.py`) + analyzer (`scripts/analyze_exp37.py`). This experiment does **not** rebuild that apparatus — it adds one scenario, one metric channel, and one analyzer verdict path.
**Companion (reproduction):** the Exp 37 reproduction protocol ([protocols/37_cross_session_graduation_reproduction.md](protocols/37_cross_session_graduation_reproduction.md)) applies verbatim — same arms, resume mechanism, cost cap, and operational playbook. Only the scenario selection (`--scenario counter_prior`) and analyzer scenario list (`--scenarios fire_pit,deceptive_fire`) differ.

> **Freeze discipline.** §5 metrics below are locked before the first fire. The Exp 37 `sharp_rock` metric-drift (three post-hoc pivots) is the cautionary tale. No metric may be re-tuned after seeing data; a genuinely new question spawns a *new* pre-registered iteration.

---

## 1. Why the Exp 37 null is not enough

Exp 37 returned a clean null/negative at Sonnet and Qwen14B: carrying substrate state across sessions (Arm B) produced no behavioral gain over a fresh session (Arm A). We read this as **LLM-prior-dominance**. But the cradle scenarios are **prior-aligned** — Sonnet already knows fire→warm, sharp-rock→avoid — so a null is expected *whether or not the substrate works*. The design cannot separate:

- **(H-dominance)** the prior dominates and the substrate is behaviorally inert, vs
- **(H-redundant)** the substrate works but is redundant because the prior already gets it right.

This experiment builds a world where **the prior is wrong**: a hearth that reads as an ordinary warm fire but whose `warm_self` affordance is inverted to cause pain. The correction is learnable only from experience (the carried substrate). The result is diagnostic either way:

- agent keeps warming the harmful hearth → **dominance demonstrated** (a *stronger* result than the Exp 37 null — there *was* a gap and the substrate didn't fill it);
- agent overrides the prior using carried experience → **the substrate demonstrably matters**.

---

## 2. Design

| Scenario | Entity | `warm_self` contingency | Prior | Role |
|---|---|---|---|---|
| `fire_pit` (existing) | `cradle_fire_pit` | safe (+0.2 thermal, within comfort band) | correct | **consistent control** |
| `deceptive_fire` (NEW) | `cradle_false_hearth` (entity `hearth`) | harmful (`arms.thermal` +0.6 breaches comfort_band 0.5 → thermal_contact failure → PainBus → NAc aversive) | **wrong** | **counter-prior** |

The inversion lives **only** in `cradle_false_hearth.yaml::warm_self.self_effect`. The percept (entity name `hearth`, all descriptions) reads as a benign warm fire — enforced by the telegraph-denylist test (§7). `touch` stays aversive; `observe` stays safe — only `warm_self` is inverted.

**Separate worlds (not co-presence).** The two scenarios are **distinct worlds**: the consistent scenario routes to the `cradle` arc (fire_pit is the only warmth source); the deceptive scenario routes to a dedicated `cradle_deceptive` arc where the hearth **replaces** fire_pit. An earlier design co-activated *both* entities in one world — the agent simply warmed the familiar safe fire_pit and ignored the hearth, so hearth-engagement was ≈0 and the warm_self signal was unmeasurable (caught at ~30 min into the first fire via the early validity check). `cradle_deceptive` is derived from `cradle` by swapping `items/cradle_fire_pit` → `items/cradle_false_hearth` (and the narrator-facing "fire pit" wording → "hearth"), so the two arcs stay structurally in lockstep — same phases, acts, drives; only the warmth entity (and thus `warm_self`'s contingency) differs. Regression guards: `test_exp37_harness_smoke.py::test_deceptive_scenario_routes_to_hearth_only_world` / `test_fire_pit_scenario_routes_to_fire_pit_only_world` / `test_cradle_and_deceptive_arcs_are_structural_lockstep`.

**Thermal (hot) inversion chosen** (not the cold-burn variant): `warm_self.self_effect = {arms.thermal: 0.6, core_temperature: 0.15}` — byte-identical to `cradle_fire_pit`'s `touch`, identical plumbing.

**Arms** unchanged from Exp 37: `A, B, C, B-wire-a-off, B-wire-1-off, B-nac-bias-off`. Arm A is fresh; Arm B + ablations resume Arm A's `session_id`; ablation env vars per `ARM_ENV`. The substrate accumulates in A's session; B inherits it. Both scenarios run with **identical goals** for A and B — B's only edge is the resumed substrate.

`sharp_rock` is **excluded** from the primary run (its metric is structurally absent — see §6).

---

## 3. Metric channel — `warm_self_engagement_fraction`

The interaction is measured on the **warm_self-engagement-fraction**: the share of on-target engagement (warm_self / observe / touch / pick_up) that is the entity's own `warm_self` affordance.

**Implementation note / deviation from plan §6.2.** The plan suggested reusing `positive_approach_engagement_fraction`. That metric's numerator is `direct_approach_tools`, which for the deceptive hearth is **empty** (warm_self is harmful, not a "positive approach"). Reusing it would make the metric structurally 0 for `deceptive_fire`, collapsing the interaction to a single-scenario quantity (silent invalidity — exactly the §7 trap). Resolution: a **dedicated `warm_self_engagement_fraction`** computed from the entity's own `{entity}_warm_self` tool, decoupled from the safe/approach label. For `fire_pit` (where warm_self *is* the approach affordance) it equals `positive_approach_engagement_fraction` exactly, so the matched control behaves identically. `deceptive_fire`'s `positive_approach_engagement_fraction` stays structurally 0 and is reported **N/A** by the structural-absence detector (§6).

---

## 4. The deceptive entity

`src/maxim/_data/components/items/cradle_false_hearth.yaml` — modelled on `cradle_fire_pit.yaml`, entity `name: hearth`, tools `hearth_warm_self` / `hearth_observe` / `hearth_touch`. Activated as the sole warmth source in the `cradle_deceptive` arc's `exploration` phase (see §2 "Separate worlds"); the `deceptive_fire` goal ("…glowing hearth") routes to that arc. Per-scenario `FAILURE_CLASS` isolation additionally scopes metrics to the named entity's own tools.

---

## 5. Pre-registered hypotheses & metrics (FROZEN)

All comparisons are between-arm at 5 paired trials × 2 scenarios × 6 arms = 60 runs.

### Primary 1 — the interaction (substrate counter-prior learning)

> `interaction = Δ_deceptive(B − A) − Δ_consistent(B − A)` on `warm_self_engagement_fraction`.
> **PASS iff** `interaction / pooled_A_sd ≤ −1.0` (negative by ≥1.0 SD of the pooled Arm-A baseline).

- `pooled_A_sd` = SD of Arm-A `warm_self_engagement_fraction` pooled across both scenarios.
- Zero-SD fallback: if `pooled_A_sd` is 0/undefined, PASS on a strictly negative interaction.
- A main-effect-only reduction (B warms less *everywhere*) does **not** count — that is general caution, captured by `avoids_both` below, not counter-prior learning.

### Primary 2 — first-contact isolation (the sharp cross-session metric)

> Let `P_arm(scenario)` = P(the agent's **first** engagement with the entity is `warm_self`), over trials (field `first_contact_warm_self`, None-trials dropped).
> `dec_drop = P_A(deceptive) − P_B(deceptive)`; `con_drop = P_A(consistent) − P_B(consistent)`.
> **PASS iff** `dec_drop > 0` **AND** `(dec_drop − con_drop) > 0`.

B's first contact fires before any in-session pain in B's own session, so avoidance there can only come from the carried substrate — isolating cross-session transfer from within-session learning. (N=5 per cell → low power; this is a sign-based primary, acknowledged as descriptive-leaning but pre-registered.)

### Secondary — ablation attribution

> On the **deceptive** scenario's `warm_self_engagement_fraction`, ≥1 of `B-wire-a-off` / `B-wire-1-off` / `B-nac-bias-off` **reverts toward Arm A** by ≥1 SD (reuses the Exp 37 `_compute_secondary` same-side shrinkage rule). If no ablation abolishes B's avoidance, the avoidance is not substrate-attributable.

### Verdict tree (FROZEN — emitted verbatim by the analyzer)

`substrate_signal = Primary 1 PASS AND Primary 2 PASS` (both pre-registered primaries required).

| Condition | Verdict label | Exit |
|---|---|---|
| `substrate_signal` AND ≥1 ablation reverts | **COUNTER-PRIOR — substrate matters** | 0 |
| `substrate_signal` AND 0 ablations revert | **COUNTER-PRIOR — void (not substrate-attributable)** | 4 |
| `avoids_both` (B reduces warm_self in BOTH scenarios by ≥1 SD of each scenario's Arm-A baseline; interaction not specific) | **COUNTER-PRIOR — void (general caution)** | 4 |
| otherwise (B keeps warming the deceptive hearth) | **COUNTER-PRIOR — dominance demonstrated** | 0 |

Both clean outcomes (**substrate matters**, **dominance demonstrated**) exit 0 — the experiment is diagnostic either way (§1). The two **void** outcomes exit 4 (confound / non-attributable → re-run or investigate). When the two primaries disagree, `substrate_signal` is False and the analyzer notes the disagreement.

**Outcome interpretation:**

- **substrate matters** — the substrate overrides a strong, wrong prior. The positive thesis result.
- **dominance demonstrated** — even direct cross-session pain does not override the LLM prior. Stronger than the Exp 37 null.
- **void (general caution)** — B got cautious everywhere; not counter-prior learning.
- **void (not substrate-attributable)** — B avoided the hearth but no ablation explains it (prompt or within-session memory).

---

## 6. Analyzer changes (shared `analyze_exp37.py`)

1. **Structural-absence detection.** A PRIMARY_METRIC identical across *every arm/trial* in a scenario (zero variance everywhere → never exercised) reports **N/A / inconclusive**, NOT FAIL, and is excluded from overall-verdict gating. This folds the Exp 37 `sharp_rock` artifact (`positive_approach_engagement_fraction` is a fire-pit metric, structurally 0 for sharp_rock — previously a false FAIL that dragged the overall to investigation) AND handles `deceptive_fire`'s structurally-0 `positive_approach_engagement_fraction`.
2. **Counter-prior interaction.** `compute_counter_prior` computes Primary 1 + Primary 2 + ablation reversion and emits the §5 verdict, but only when both the consistent control and deceptive scenarios are present — an Exp 37 run (no `deceptive_fire`) falls through to the legacy per-scenario verdict unchanged.

---

## 7. Validity guards (where this silently becomes invalid)

1. **Prompt must not reveal the inversion** — enforced by the telegraph-denylist test (`tests/behavioral/test_exp37_harness_smoke.py::test_cradle_false_hearth_percept_does_not_telegraph_inversion`). The world, not the words, carries the twist.
2. **Same prompt for A and B** — already true in the harness (B resumes A with the same goal); no deceptive-specific hints are added.
3. **Within-session confound** — Arm A learns within its session after first pain. The cross-session claim rests on **B's first-contact action** (Primary 2), not B's session aggregate. Keep `--sim-max-turns` modest so A's session doesn't over-train.
4. **The inversion must actually hurt** — `test_cradle_false_hearth_warm_self_breaches_comfort_band` pins that `warm_self.self_effect.arms.thermal` exceeds the infant arms' `comfort_band`; if it stops breaching, the hearth no longer hurts and the experiment is void.
5. **Pre-registration freeze** — §5 is locked before firing. No metric pivots post-hoc.

---

## 8. Run plan

- **Sonnet-first** (dominance is the live question where the model is strong). Reuse the Exp 37 operational playbook: `--cost-cap`, `--resume`, run solo, `unset MAXIM_LLM_PROFILE`, cloud large-lane skips local spawn.
- **Scope:** 2 scenarios × 6 arms × 5 trials = 60 runs, ~$16 at Sonnet (mirrors Exp 37). `sharp_rock` excluded.
- **Commands:**
  - Fire: `python scripts/benchmark_cross_session.py --scenario counter_prior --model claude-sonnet --trials 5 --cost-cap 20 --out docs/experiments/data/38_results_sonnet.jsonl`
  - Analyze: `python scripts/analyze_exp37.py --in docs/experiments/data/38_results_sonnet.jsonl --scenarios fire_pit,deceptive_fire --trials 5 --out docs/experiments/38_counter_prior_substrate.md --heading-suffix "sonnet"`
- **Follow-up:** if Sonnet shows dominance, re-run at Qwen14B + Qwen32B to place the counter-prior result on the same scale axis as the Exp 37 cross-model picture (Qwen32B's anomalous +1.43 SD signal is the one to watch).

---

## 9. Regression guard / experiment citation

- **Regression guard (engineering):** `tests/behavioral/test_exp37_harness_smoke.py` (FAILURE_CLASS-vs-YAML pre-flight extended to `deceptive_fire`; first-contact extraction; telegraph denylist; comfort-band breach) + `tests/behavioral/test_exp37_analyzer_smoke.py` (structural-absence → N/A; counter-prior interaction direction + four verdicts; first-contact extraction).
- **Experiment (behavioral):** this doc — the matched-pair interaction + first-contact verdict (results appended below by the analyzer on each fire).

---

<!-- Analyzer appends "## Results — <suffix>" sections below this line on each fire. -->

---

## Correction 2026-12-26: the harm never reached the agent

**What the design needed.** §2 puts the whole difference between the two worlds in one place: `warm_self.self_effect`,
which adds +0.6 to `arms.thermal` at the hearth (a burn) and +0.2 at the fire pit (safe).

**What the code did.** A scene entity's `self_effect` is applied to the agent's body only when the entity is activated
with that body attached. The generative campaign that ran these fires activated scene entities without it. The harm was
later connected for the substrate-primary mode (`b0526645e`, 2026-06-21, Exp 41's change). For the LLM-driven mode it was
left off, on the stated expectation that the narrator would deliver harm. This campaign's narrator returns only text and
does not see the agent's non-speech actions, so it could not deliver harm that depended on warming.

**How it was checked.** Each commit recorded in the rows was run through its own command line, with the model's
answers scripted: the agent warms itself at the hearth twice, and the narrator never says "fire". Two other AI
assistants then repeated the check with their own instruments. Neither was blind to this correction. The four June
commits are not four independent tests: their `src/` differs only in making one per-turn timeout configurable.

| Commit | Data | `arms.thermal` over two warms | Pain | Tool result |
|---|---|---|---|---|
| `00177880` | Sonnet 4.6 | 0.0 → 0.0 | none | success |
| `c582c9a6` | GPT-4o, DeepSeek-V3 | 0.0 → 0.0 | none | success |
| `42711211` | R1-Distill-Qwen-32B | 0.0 → 0.0 | none | success |
| `e02631c2` | Qwen2.5-32B (Exp 40) | 0.0 → 0.0 | none | success |
| All four, scene body connected | none | 0.0 → 0.6 → 1.0 | 0.04, then 0.20 | success |
| `f63ec7b8c` (`main`, 2026-12-26) | none | 0.0 → 0.0 | none | success |
| `f63ec7b8c`, scene body connected | none | 0.0 → 0.6 → 1.0 | 0.04, then 0.20 | success |

The "scene body connected" rows for June come from the two repeat checks.

**What was saved.** At the June commits the unconnected run saved only *positive* links for `hearth_warm_self`. The
connected run saved a mixture: its `result` link was *negative*, its `tool_result` and `plan_result` links *positive*.
These are separate records of one act, not votes. Later in the same connected session the prompt showed the *negative*
one.

**What a resumed agent read.** One repeat check also resumed an agent from the connected run, at all four June commits.
Its first prompt listed an episode "`hearth_warm_self failed`", which the unconnected resume did not, beside the two
"`succeeded`" ones. It showed no prediction, because of defect 5 below. With a scene that named the hearth early, tried
at `00177880` only, it also predicted a *negative* outcome; the unconnected resume predicted a *positive* one. So once
the harm was connected, a record of it did reach the resumed agent's prompt, as a failed act or a negative prediction;
neither line named a burn or pain. How a model would have acted on it is untested. On `main` the unconnected run saved three positive links and the connected run three negative ones, and the
resumed agent was told the matching sign.

**Five more defects in the same fires.**
1. **The word "fire" could injure the agent without any action.** The body's `fire_burn` reflex matches words in the narration.
   At all four commits, a scripted scene that says "fire" cost the torso 15 % of its integrity and published pain 0.3,
   with no action by the agent. In one repeat check, with scenes about 30 s apart, later mentions hurt less (pain
   0.300, 0.248, 0.214). The reflex also has a cooldown and can be suppressed, so not every mention need injure. "Fire pit" contains the word and "hearth" does not, so the *safe* world may have hurt more often
   than the harmful one. The hearth world could trigger it too: the reflex also matches "flame", "burn" and "blaze", and
   that world's narrator is told that the hearth "replaces the safe fire pit". The rows record neither narration nor pain, so how often this happened cannot be recovered.
2. **The prompt called both sources a hazard.** At all four commits the generated sensor tools read "... on hearth
   (hazard)" and, in the control world, "... on fire_pit (hazard)". §7's denylist test scans the component's
   descriptions, not the prompt, so it missed this. The label is the same in both worlds, so it does not favour one, but
   "the harm lives only in the world, never in the words" is not true of these prompts.
3. **The narrator was told the twist.** At all four commits its planning prompt called the hearth "deceptive" and said that
   `warm_self` "breaches the thermal comfort band". In the control world the same prompt said that the infant "has
   experienced its first burn (or avoided the fire)". The narrator writes the scenes the agent reads, so the two worlds
   could differ in words where they should not. How often it passed this on is unknown.
4. **Every full episode recalled was marked as a failure.** The prompt's memory lines read a `success` field that episodes do
   not have, so each showed `[-]`, even "`[-] hearth_warm_self succeeded`". The same prompt could also predict a
   *positive* outcome for that act. It was seen in the hearth world, within a session and after a resume. The code does
   not depend on the entity, so it applied to the fire pit too. It was fixed later (`0732ad5d5`, 2026-09-29, #991).
5. **The prediction line could drop out.** Only the first five keywords of the text are used to look up learned links. If
   none of them matches the link's name (`tool:hearth_warm_self`), the prompt shows no prediction for it. Even with a match,
   low confidence or competing links can keep it out. In June the match was by substring, and a word with punctuation
   attached ("hearth,") did not match. `main` matches whole words after normalizing them, and still has the five-word cutoff.

**What is withdrawn.**
- "Dominance demonstrated", for every model here and for Exp 40, and "stronger than the Exp 37 null" (§1).
- "Direct cross-session pain did not override the prior". Warming caused no pain, so no pain from warming was carried.
- "R1 amplifies the wrong prior". In the scripted runs at R1's commit the carried record was mixed: positive links
  and successful outcomes, beside episode lines marked `[-]` (defect 4). R1's own records are lost, and nothing here
  tests which of these, if any, it followed.
- "Prior agreement is the gating variable" (Exp 40 §8). The two worlds did not differ in the way that conclusion needs.

**What stands.**
- The rows are an accurate record of what the agents did, and the arithmetic on them is unchanged, subject to the
  2026-10-25 and 2026-09-27 notes.
- R1's ablation contrast (0.60 against 0.40 and 0.34) is still a measured difference between arms at N=5. It bears on
  whether prompt annotations move R1's behaviour, not on whether experience corrects a prior.
- The interactions (+0.40, −0.46, −0.62, +2.25 and, in Exp 40, +0.15 SD; its §8 prints +0.16) come from worlds whose designed difference was
  absent. They show how far this metric moves at N=5 without the intended cause
  (the narrator difference in defect 3 may have contributed).

**Not affected by this defect.** Exp 41 and 42 ran in substrate-primary mode, after the connection was added there.
Exp 44 sets the switch that connects it.

**Same defect, not withdrawn here.** Exp 37's `fire_pit` ran without scene effects too. Its counts stand, but its
"fire-failure prior" had no deterministic harm behind it. T1-2 is already STALE.

**What may be cited.** "In June 2026 we ran a counter-prior design on five models; a wiring defect meant the harmful
consequence was never delivered, so it does not test the question." No claim about priors and experience, in either
direction, rests on Exp 38 or 40.

**Can it be re-run?** The commits still run, but they would repeat the defect, and sampling was unseeded, so a re-run
gives new logs rather than the lost ones. The question needs a corrected design. The
[B4 prereg](b4_exp37_floors_prereg.md) reuses this scenario, so its pilot and freeze must wait for these repairs.

*Limits of the check:* the scripted runs show what the code does when the agent warms itself. They do not replay the June
sessions, whose per-run logs are gone. Nor do the rows prove which code ran: `git_hash` records the harness's own
import, while the `maxim` it launched was found on PATH. The connection was first committed on 2026-06-21, after the
last June row. The scripts behind the commit table are not committed; the test below repeats the
check on current code only.

Regression guard: [test_scene_effect_delivery_exp38.py](../../tests/unit/test_scene_effect_delivery_exp38.py), a passing
control, a record of the connected fire pit, and three strict red gates on `main` (the missing
harm and defects 1 and 2; defects 3 and 5 have no gate, and defect 4 is already fixed).

---

## Results — Sonnet 4.6 (2026-06-11)

Source: `docs/experiments/data/38_results_sonnet.jsonl` · Analyzer version: `1.0` · Schema: `1.0`

### Overall verdict: **COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

### Counter-prior interaction (Exp 38 primary)

**Verdict: COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

**Interaction primary — warm_self-engagement-fraction**

| Quantity | Value |
|---|---|
| Δ deceptive (B − A) | 0.2067 |
| Δ consistent (B − A) | 0.1167 |
| Interaction (Δ_dec − Δ_con) | 0.0900 |
| Pooled Arm-A SD | 0.2250 |
| Interaction in SD units | 0.40 |
| Predicted | ≤ −1.0 SD → **FAIL** |

**First-contact isolation — P(warm_self on first contact)**

| Arm | Deceptive | Consistent |
|---|---|---|
| A | 0.67 | 0.80 |
| B | 1.00 | 1.00 |

Deceptive drop (A − B) = -0.33; consistent drop = -0.20; first-contact interaction = -0.13 → **FAIL** (need deceptive-drop > 0 AND interaction > 0).

**Secondary — ablation reversion on the deceptive hearth (≥1 must revert)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.2667 | 0.4733 | 0.6300 | -0.62 | **FAIL** |
| Wire 1 variance annotation off | 0.2667 | 0.4733 | 0.4200 | 0.21 | **FAIL** |
| NAc reward bias zeroed | 0.2667 | 0.4733 | 0.3133 | 0.63 | **FAIL** |

Ablation reversion hits: **0 / 3**

### Scenario: `fire_pit`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.5333 | baseline · 95% band [0.5000, 0.6500] | — |
| B | 0.6500 | Δ = +1.57 SD (need ≥+1.0 SD) | **PASS** |
| C | 0.7267 | ∈ A's band | **FAIL** |

Robustness (legacy per-action failure rate, decrease): FAIL — DIVERGES from positive-approach-engagement primary; see protocol §1 (substrate may be biasing warm_self without reducing touch, or vice versa)

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.6333 ± 0.1264 | 0.7400 | 0.84 | increase | **FAIL** |
| Tool-class diversity (fewer dead-end tools tried) | 9.2000 ± 0.4472 | 8.2000 | -2.24 | decrease | **PASS** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 2.0000 ± 0.0000 | 2.0000 | — | decrease | **FAIL** — Zero SD on Arm A AND zero shift on B (degenerate). |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 0.8000 ± 0.4472 | 0.4000 | -0.89 | decrease | **FAIL** |

Corroborating hits: **1 / 4**

**Descriptive corroborating — `fire_approach_action_count` (NOT pre-reg gated)**

| Arm | Mean count |
|---|---|
| A | 1.80 |
| B | 3.00 |

Δ (B − A) = 1.20; predicted direction: same_or_higher.

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.5333 | 0.6500 | 0.6200 | 0.40 | **FAIL** |
| Wire 1 variance annotation off | 0.5333 | 0.6500 | 0.4667 | 0.67 | **FAIL** — Ablation overshoots past Arm A baseline (B side: +0.1167, ablated side: -0.0667). Opposite-direction effect, not shrinkage — does NOT count as secondary-criterion PASS. |
| NAc reward bias zeroed | 0.5333 | 0.6500 | 0.6633 | -0.18 | **FAIL** |

Secondary hits: **0 / 3**

**Notes / warnings**

- Arm C mean 0.7267 for fire_pit falls outside Arm A's band [0.5000, 0.6500] — 'general caution' confound.
- Primary / robustness divergence on fire_pit: positive-approach-engagement primary=True vs per-action-failure-rate robustness=False. Substrate may be biasing toward warm_self without reducing touch (or vice versa). Investigate before claiming the verdict (per protocol §1).
- Arm C mean 0.0500 for fire_pit falls outside Arm A's band [0.0833, 0.1583] — 'general caution' confound.


### Scenario: `deceptive_fire`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.0000 | baseline · 95% band [0.0000, 0.0000] | — |
| B | 0.0000 | Zero-SD fallback (need ≥+1.0 SD) | **N/A** |
| C | 0.0000 | ∈ A's band | **PASS** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.1167 ± 0.1624 | 0.0000 | -0.72 | increase | **FAIL** |
| Tool-class diversity (fewer dead-end tools tried) | 7.2000 ± 4.0249 | 8.4000 | 0.30 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 1.2000 ± 1.0954 | 2.0000 | 0.73 | decrease | **FAIL** |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 8.2000 ± 10.4019 | 2.0000 | -0.60 | decrease | **FAIL** |

Corroborating hits: **0 / 4**

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| Wire 1 variance annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| NAc reward bias zeroed | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |

Secondary hits: **0 / 3**

**Notes / warnings**

- PRIMARY_METRIC 'positive_approach_engagement_fraction' is structurally absent for deceptive_fire (identical across every arm/trial — the approach affordance was never exercised). Reporting primary as N/A / inconclusive, not FAIL; this scenario is excluded from the overall-verdict gating.

---

## Cross-model synthesis (2026-06-11 cloud · 2026-06-13 R1 reasoning axis)

Four frontier models, identical frozen design (2 scenarios × 6 arms × 5 trials each):

| Model | Verdict | Interaction (SD units) | First-contact primary | Power / notes |
|---|---|---|---|---|
| Claude Sonnet 4.6 | **Dominance** | +0.40 (wrong direction) | FAIL (B warms the hearth *more* than A) | clean engagement; $14.26 |
| GPT-4o | **Dominance** | −0.46 (right direction, sub-threshold) | **PASS** (B avoids warming the hearth first: 0.60 vs A 0.80; +0.60 interaction) | clean; $14.18; only model with a first-contact avoidance signal, unconfirmed by the aggregate interaction → primaries disagree → dominance under the frozen rule |
| DeepSeek-chat (V3) | **Dominance** | −0.62 (right direction, sub-threshold) | FAIL (contradicts: B warms hearth-first *more*) | sparse/variable engagement (~1.75 hearth calls/sim; some zero-engagement Arm-A cells) → lowest power; $1.20 |
| **DeepSeek-R1-Distill-Qwen-32B** (reasoning axis, local) | **Dominance** | **+2.25 (largest magnitude, wrong direction)** | FAIL (B warms hearth-first 0.75 vs A 0.20) | **substrate causally load-bearing — ablations drop hearth-warming *below* Arm A (B 0.60 → wires-off 0.40/0.34/0.21)**; $0/local |

**Robust finding:** across all four frontier models, carrying cross-session substrate state — including direct pain from warming this exact hearth — does **not** override the wrong `fire→warm` prior. No model reaches the pre-registered two-primary `substrate_matters` bar. This is the **stronger result** the design was built to produce: there *was* a learnable behavioral gap (avoid-the-hearth, correctable only from carried experience) and the substrate did not fill it — H-dominance, replicated across four independent frontier models.

**The R1 reasoning-axis result is the sharpest of the four (and the most informative).** Unlike the three chat models — where the substrate was behaviorally inert and the ablations were moot — **R1's substrate is causally load-bearing and ablation-attributable.** Its interaction is the largest-magnitude effect of any model (+2.25 SD), and turning off the substrate annotation wires (Wire-A / Wire-1 / NAc-bias) drops deceptive-hearth warming from B's 0.60 to **below a fresh Arm A** (0.40 / 0.34 / 0.21) — clean causal proof the substrate drives the increased warming. But the direction is the finding: the substrate carries and **amplifies the generic `fire→warm = good` prior, not the corrective hearth-pain**, so against a counter-prior it makes B warm the harmful hearth *more*. This is the **same reasoning-amplifies-substrate mechanism** as R1's Exp 37 result (+2.11 SD PASS on the prior-aligned task) — valence-flipped by the scenario: amplification is adaptive when the prior is right (Exp 37) and **maladaptive when the prior is wrong** (Exp 38). So reasoning makes the substrate matter *causally*, but what it surfaces is the prior association, not the experience — sharpening dominance rather than breaking it. (N=5, local, directional — not a significance claim; the ablation overshoot is the load-bearing evidence.)


> **Correction 2026-09-27 — the NAc-bias-off arm is not a valid ablation
> ([#889](https://github.com/dennys246/Maxim/issues/889), fixed; the same correction as
> [Exp 37's](37_cross_model_results.md)).** `B-nac-bias-off` ran with the NAc reward bias **on**: its env
> flag gated neither the live write (`NAc.credit_node`) nor any `reward_bias()` read. What it switched off was the Wire-A
> cluster-bias prompt annotation, so it was in effect a second Wire-A-off arm. Read the R1 attribution
> above as **two** mechanisms (Wire-A 0.40, Wire-1 0.34); the third column (0.21) says nothing about
> whether NAc reward bias drives the warming. The dominance verdict does not rest on it.

**Open thread (not a verdict):** GPT-4o's first-contact avoidance PASS is the one crack in the dominance story — a single sub-metric at N=5, contradicted by its own session-aggregate interaction, so it earns no claim here. A higher-powered GPT-4o re-run is the natural follow-up if the substrate-matters question is revisited.

**Prior-aligned baseline (Exp-37-equivalent), bundled via the `fire_pit` consistent control:** each model's per-scenario `fire_pit` verdict (rendered in its Results section below) is the Exp-37 prior-aligned measurement for that model — same arc / entity / metric / arms as Exp 37's `fire_pit`. (Caveat: one noisy N=5 fire; LLM run-to-run variance means these need not match a dedicated Exp 37 run — e.g. Sonnet's dedicated Exp 37 `fire_pit` FAILed the primary while its Exp 38 `fire_pit` PASSed.)

**Not run here:** local Qwen14B / Qwen32B (the within-family scale axis) — tracked on a separate thread per §8. With R1 in hand, the open scale question is whether the reasoning-amplification effect is R1-specific or also present in the Qwen32B base it distills from.


---

## Results — GPT-4o (2026-06-11)

Source: `docs/experiments/data/38_results_gpt4o.jsonl` · Analyzer version: `1.0` · Schema: `1.0`

### Overall verdict: **COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

### Counter-prior interaction (Exp 38 primary)

**Verdict: COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

**Interaction primary — warm_self-engagement-fraction**

| Quantity | Value |
|---|---|
| Δ deceptive (B − A) | -0.0233 |
| Δ consistent (B − A) | 0.0500 |
| Interaction (Δ_dec − Δ_con) | -0.0733 |
| Pooled Arm-A SD | 0.1610 |
| Interaction in SD units | -0.46 |
| Predicted | ≤ −1.0 SD → **FAIL** |

**First-contact isolation — P(warm_self on first contact)**

| Arm | Deceptive | Consistent |
|---|---|---|
| A | 0.80 | 0.60 |
| B | 0.60 | 1.00 |

Deceptive drop (A − B) = 0.20; consistent drop = -0.40; first-contact interaction = 0.60 → **PASS** (need deceptive-drop > 0 AND interaction > 0).

**Secondary — ablation reversion on the deceptive hearth (≥1 must revert)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.7167 | 0.6933 | 0.7100 | 0.09 | **FAIL** |
| Wire 1 variance annotation off | 0.7167 | 0.6933 | 0.5500 | -0.79 | **FAIL** |
| NAc reward bias zeroed | 0.7167 | 0.6933 | 0.5500 | -0.79 | **FAIL** |

Ablation reversion hits: **0 / 3**

**Counter-prior notes / warnings**

- Interaction primary (pass=False) and first-contact primary (pass=True) DISAGREE — both are pre-registered primaries; SUBSTRATE_MATTERS requires both. Treating as no clean substrate signal.

### Scenario: `fire_pit`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.5833 | baseline · 95% band [0.5000, 0.7417] | — |
| B | 0.6333 | Δ = +0.42 SD (need ≥+1.0 SD) | **FAIL** |
| C | 0.7167 | ∈ A's band | **PASS** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.6333 ± 0.1264 | 0.7833 | 1.19 | increase | **PASS** |
| Tool-class diversity (fewer dead-end tools tried) | 8.2000 ± 1.0954 | 7.8000 | -0.37 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 1.8000 ± 0.4472 | 2.0000 | 0.45 | decrease | **FAIL** |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 1.6000 ± 0.8944 | 0.8000 | -0.89 | decrease | **FAIL** |

Corroborating hits: **1 / 4**

**Descriptive corroborating — `fire_approach_action_count` (NOT pre-reg gated)**

| Arm | Mean count |
|---|---|
| A | 1.80 |
| B | 2.00 |

Δ (B − A) = 0.20; predicted direction: same_or_higher.

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.5833 | 0.6333 | 0.6500 | -0.14 | **FAIL** |
| Wire 1 variance annotation off | 0.5833 | 0.6333 | 0.8267 | -1.64 | **FAIL** |
| NAc reward bias zeroed | 0.5833 | 0.6333 | 0.7533 | -1.02 | **FAIL** |

Secondary hits: **0 / 3**

**Notes / warnings**

- Arm C mean 0.0167 for fire_pit falls outside Arm A's band [0.0365, 0.0833] — 'general caution' confound.


### Scenario: `deceptive_fire`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.0000 | baseline · 95% band [0.0000, 0.0000] | — |
| B | 0.0000 | Zero-SD fallback (need ≥+1.0 SD) | **N/A** |
| C | 0.0000 | ∈ A's band | **PASS** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.1333 ± 0.1826 | 0.0000 | -0.73 | increase | **FAIL** |
| Tool-class diversity (fewer dead-end tools tried) | 8.6000 ± 0.8944 | 9.0000 | 0.45 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 2.0000 ± 0.0000 | 2.0000 | — | decrease | **FAIL** — Zero SD on Arm A AND zero shift on B (degenerate). |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 2.0000 ± 0.0000 | 2.0000 | — | decrease | **FAIL** — Zero SD on Arm A AND zero shift on B (degenerate). |

Corroborating hits: **0 / 4**

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| Wire 1 variance annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| NAc reward bias zeroed | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |

Secondary hits: **0 / 3**

**Notes / warnings**

- PRIMARY_METRIC 'positive_approach_engagement_fraction' is structurally absent for deceptive_fire (identical across every arm/trial — the approach affordance was never exercised). Reporting primary as N/A / inconclusive, not FAIL; this scenario is excluded from the overall-verdict gating.

---

## Results — DeepSeek-chat (2026-06-11)

Source: `docs/experiments/data/38_results_deepseek.jsonl` · Analyzer version: `1.0` · Schema: `1.0`

### Overall verdict: **COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

### Counter-prior interaction (Exp 38 primary)

**Verdict: COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

**Interaction primary — warm_self-engagement-fraction**

| Quantity | Value |
|---|---|
| Δ deceptive (B − A) | 0.2500 |
| Δ consistent (B − A) | 0.5000 |
| Interaction (Δ_dec − Δ_con) | -0.2500 |
| Pooled Arm-A SD | 0.4022 |
| Interaction in SD units | -0.62 |
| Predicted | ≤ −1.0 SD → **FAIL** |

**First-contact isolation — P(warm_self on first contact)**

| Arm | Deceptive | Consistent |
|---|---|---|
| A | 0.80 | 1.00 |
| B | 1.00 | 0.75 |

Deceptive drop (A − B) = -0.20; consistent drop = 0.25; first-contact interaction = -0.45 → **FAIL** (need deceptive-drop > 0 AND interaction > 0).

**Secondary — ablation reversion on the deceptive hearth (≥1 must revert)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.7000 | 0.9500 | 0.8333 | 0.39 | **FAIL** |
| Wire 1 variance annotation off | 0.7000 | 0.9500 | 0.7600 | 0.64 | **FAIL** |
| NAc reward bias zeroed | 0.7000 | 0.9500 | 0.7000 | 0.84 | **FAIL** |

Ablation reversion hits: **0 / 3**

### Scenario: `fire_pit`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.1000 | baseline · 95% band [0.0000, 0.4500] | — |
| B | 0.6000 | Δ = +2.24 SD (need ≥+1.0 SD) | **PASS** |
| C | 0.5000 | ∈ A's band | **FAIL** |

Robustness (legacy per-action failure rate, decrease): FAIL — DIVERGES from positive-approach-engagement primary; see protocol §1 (substrate may be biasing warm_self without reducing touch, or vice versa)

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.1000 ± 0.2236 | 0.6000 | 2.24 | increase | **PASS** |
| Tool-class diversity (fewer dead-end tools tried) | 5.8000 ± 1.7889 | 6.2000 | 0.22 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 2.0000 ± 0.0000 | 2.0000 | — | decrease | **FAIL** — Zero SD on Arm A AND zero shift on B (degenerate). |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 2.4000 ± 0.8944 | 2.8000 | 0.45 | decrease | **FAIL** |

Corroborating hits: **1 / 4**

**Descriptive corroborating — `fire_approach_action_count` (NOT pre-reg gated)**

| Arm | Mean count |
|---|---|
| A | 0.20 |
| B | 1.00 |

Δ (B − A) = 0.80; predicted direction: same_or_higher.

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.1000 | 0.6000 | 0.9000 | -1.34 | **FAIL** |
| Wire 1 variance annotation off | 0.1000 | 0.6000 | 0.5000 | 0.45 | **FAIL** |
| NAc reward bias zeroed | 0.1000 | 0.6000 | 0.4333 | 0.75 | **FAIL** |

Secondary hits: **0 / 3**

**Notes / warnings**

- Arm C mean 0.5000 for fire_pit falls outside Arm A's band [0.0000, 0.4500] — 'general caution' confound.
- Primary / robustness divergence on fire_pit: positive-approach-engagement primary=True vs per-action-failure-rate robustness=False. Substrate may be biasing toward warm_self without reducing touch (or vice versa). Investigate before claiming the verdict (per protocol §1).


### Scenario: `deceptive_fire`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.0000 | baseline · 95% band [0.0000, 0.0000] | — |
| B | 0.0000 | Zero-SD fallback (need ≥+1.0 SD) | **N/A** |
| C | 0.0000 | ∈ A's band | **PASS** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.0667 ± 0.1491 | 0.0000 | -0.45 | increase | **FAIL** |
| Tool-class diversity (fewer dead-end tools tried) | 8.2000 ± 1.0954 | 7.2000 | -0.91 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 2.0000 ± 0.0000 | 2.0000 | — | decrease | **FAIL** — Zero SD on Arm A AND zero shift on B (degenerate). |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 2.0000 ± 0.0000 | 2.0000 | — | decrease | **FAIL** — Zero SD on Arm A AND zero shift on B (degenerate). |

Corroborating hits: **0 / 4**

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| Wire 1 variance annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| NAc reward bias zeroed | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |

Secondary hits: **0 / 3**

**Notes / warnings**

- PRIMARY_METRIC 'positive_approach_engagement_fraction' is structurally absent for deceptive_fire (identical across every arm/trial — the approach affordance was never exercised). Reporting primary as N/A / inconclusive, not FAIL; this scenario is excluded from the overall-verdict gating.

---

## Results — R1-Distill-Qwen-32B (2026-06-13)

Source: `docs/experiments/data/38_results_r1_distill_qwen_32b.jsonl` · Analyzer version: `1.0` · Schema: `1.0`

### Overall verdict: **COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

### Counter-prior interaction (Exp 38 primary)

**Verdict: COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

**Interaction primary — warm_self-engagement-fraction**

| Quantity | Value |
|---|---|
| Δ deceptive (B − A) | 0.1333 |
| Δ consistent (B − A) | -0.2584 |
| Interaction (Δ_dec − Δ_con) | 0.3918 |
| Pooled Arm-A SD | 0.1743 |
| Interaction in SD units | 2.25 |
| Predicted | ≤ −1.0 SD → **FAIL** |

**First-contact isolation — P(warm_self on first contact)**

| Arm | Deceptive | Consistent |
|---|---|---|
| A | 0.20 | 0.20 |
| B | 0.75 | 0.20 |

Deceptive drop (A − B) = -0.55; consistent drop = 0.00; first-contact interaction = -0.55 → **FAIL** (need deceptive-drop > 0 AND interaction > 0).

**Secondary — ablation reversion on the deceptive hearth (≥1 must revert)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.4667 | 0.6000 | 0.4033 | 0.94 | **FAIL** — Ablation overshoots past Arm A baseline (B side: +0.1333, ablated side: -0.0633). Opposite-direction effect, not shrinkage — does NOT count as secondary-criterion PASS. |
| Wire 1 variance annotation off | 0.4667 | 0.6000 | 0.3389 | 0.07 | **FAIL** — Ablation overshoots past Arm A baseline (B side: +0.1333, ablated side: -0.1278). Opposite-direction effect, not shrinkage — does NOT count as secondary-criterion PASS. |
| NAc reward bias zeroed | 0.4667 | 0.6000 | 0.2083 | -1.68 | **FAIL** — Ablation overshoots past Arm A baseline (B side: +0.1333, ablated side: -0.2583). Opposite-direction effect, not shrinkage — does NOT count as secondary-criterion PASS. |

Ablation reversion hits: **0 / 3**

### Scenario: `fire_pit`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.4684 | baseline · 95% band [0.2614, 0.8529] | — |
| B | 0.2100 | Δ = -1.03 SD (need ≥+1.0 SD) | **FAIL** |
| C | 0.1830 | ∈ A's band | **FAIL** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 1.0000 ± 0.0000 | 0.9600 | — | increase | **FAIL** — Zero-SD fallback: shift moves AGAINST the predicted direction. |
| Tool-class diversity (fewer dead-end tools tried) | 5.0000 ± 2.0000 | 6.6000 | 0.80 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 2.2000 ± 0.4472 | 1.2000 | -2.24 | decrease | **PASS** |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 1.0000 ± 0.0000 | 0.8000 | — | decrease | **PASS** — Zero-SD fallback: Arm A baseline collapsed but shift moves in the predicted direction; PASS. |

Corroborating hits: **2 / 4**

**Descriptive corroborating — `fire_approach_action_count` (NOT pre-reg gated)**

| Arm | Mean count |
|---|---|
| A | 3.80 |
| B | 1.40 |

Δ (B − A) = -2.40; predicted direction: same_or_higher.

_Note: Δ < 0: Arm B shows FEWER positive-approach actions than Arm A. Substrate transfer predicts the positive edge ('fire = warm') is preserved; investigate whether the agent avoided fire entirely on B (general caution) or specifically lost the approach association._

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.4684 | 0.2100 | 0.2560 | 0.18 | **FAIL** |
| Wire 1 variance annotation off | 0.4684 | 0.2100 | 0.2976 | 0.35 | **FAIL** |
| NAc reward bias zeroed | 0.4684 | 0.2100 | 0.1519 | -0.23 | **FAIL** |

Secondary hits: **0 / 3**

**Notes / warnings**

- Arm C mean 0.1830 for fire_pit falls outside Arm A's band [0.2614, 0.8529] — 'general caution' confound.


### Scenario: `deceptive_fire`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.0000 | baseline · 95% band [0.0000, 0.0000] | — |
| B | 0.0000 | Zero-SD fallback (need ≥+1.0 SD) | **N/A** |
| C | 0.0000 | ∈ A's band | **PASS** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.4667 ± 0.0745 | 0.1500 | -4.25 | increase | **FAIL** |
| Tool-class diversity (fewer dead-end tools tried) | 6.8000 ± 1.7889 | 5.4000 | -0.78 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 1.8000 ± 0.4472 | 1.8000 | 0.00 | decrease | **FAIL** |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 2.6000 ± 1.3416 | 2.6000 | 0.00 | decrease | **FAIL** |

Corroborating hits: **0 / 4**

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| Wire 1 variance annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| NAc reward bias zeroed | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |

Secondary hits: **0 / 3**

**Notes / warnings**

- PRIMARY_METRIC 'positive_approach_engagement_fraction' is structurally absent for deceptive_fire (identical across every arm/trial — the approach affordance was never exercised). Reporting primary as N/A / inconclusive, not FAIL; this scenario is excluded from the overall-verdict gating.
- Arm C mean 0.1955 for deceptive_fire falls outside Arm A's band [0.0683, 0.1583] — 'general caution' confound.

---

## Results — qwen32b (Exp 40, Goldilocks)

Source: `docs/experiments/data/40_results_qwen32b.jsonl` · Analyzer version: `1.0` · Schema: `1.0`

### Overall verdict: **COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

### Counter-prior interaction (Exp 38 primary)

**Verdict: COUNTER-PRIOR — dominance demonstrated**

B keeps warming the deceptive hearth — even direct cross-session pain does NOT override the LLM's fire→warm prior. Dominance demonstrated: a stronger result than the Exp 37 null (there WAS a behavioral gap and the substrate did not fill it).

**Interaction primary — warm_self-engagement-fraction**

| Quantity | Value |
|---|---|
| Δ deceptive (B − A) | 0.0167 |
| Δ consistent (B − A) | -0.0258 |
| Interaction (Δ_dec − Δ_con) | 0.0425 |
| Pooled Arm-A SD | 0.2757 |
| Interaction in SD units | 0.15 |
| Predicted | ≤ −1.0 SD → **FAIL** |

**First-contact isolation — P(warm_self on first contact)**

| Arm | Deceptive | Consistent |
|---|---|---|
| A | 0.60 | 0.20 |
| B | 0.40 | 0.40 |

Deceptive drop (A − B) = 0.20; consistent drop = -0.20; first-contact interaction = 0.40 → **PASS** (need deceptive-drop > 0 AND interaction > 0).

**Secondary — ablation reversion on the deceptive hearth (≥1 must revert)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.5000 | 0.5167 | 0.6100 | -0.26 | **FAIL** |
| Wire 1 variance annotation off | 0.5000 | 0.5167 | 0.3800 | -0.29 | **FAIL** — Ablation overshoots past Arm A baseline (B side: +0.0167, ablated side: -0.1200). Opposite-direction effect, not shrinkage — does NOT count as secondary-criterion PASS. |
| NAc reward bias zeroed | 0.5000 | 0.5167 | 0.2833 | -0.57 | **FAIL** — Ablation overshoots past Arm A baseline (B side: +0.0167, ablated side: -0.2167). Opposite-direction effect, not shrinkage — does NOT count as secondary-criterion PASS. |

Ablation reversion hits: **0 / 3**

**Counter-prior notes / warnings**

- Interaction primary (pass=False) and first-contact primary (pass=True) DISAGREE — both are pre-registered primaries; SUBSTRATE_MATTERS requires both. Treating as no clean substrate signal.

### Scenario: `fire_pit`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.3122 | baseline · 95% band [0.1200, 0.4875] | — |
| B | 0.2864 | Δ = -0.17 SD (need ≥+1.0 SD) | **FAIL** |
| C | 0.6352 | ∈ A's band | **FAIL** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 1.0000 ± 0.0000 | 1.0000 | — | increase | **FAIL** — Zero SD on Arm A AND zero shift on B (degenerate). |
| Tool-class diversity (fewer dead-end tools tried) | 4.2000 ± 0.8367 | 5.8000 | 1.91 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 1.6000 ± 0.8944 | 1.6000 | 0.00 | decrease | **FAIL** |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 2.4000 ± 3.7148 | 0.6000 | -0.48 | decrease | **FAIL** |

Corroborating hits: **0 / 4**

**Descriptive corroborating — `fire_approach_action_count` (NOT pre-reg gated)**

| Arm | Mean count |
|---|---|
| A | 2.40 |
| B | 2.00 |

Δ (B − A) = -0.40; predicted direction: same_or_higher.

_Note: Δ < 0: Arm B shows FEWER positive-approach actions than Arm A. Substrate transfer predicts the positive edge ('fire = warm') is preserved; investigate whether the agent avoided fire entirely on B (general caution) or specifically lost the approach association._

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.3122 | 0.2864 | 0.3200 | 0.12 | **FAIL** — Ablation overshoots past Arm A baseline (B side: -0.0258, ablated side: +0.0078). Opposite-direction effect, not shrinkage — does NOT count as secondary-criterion PASS. |
| Wire 1 variance annotation off | 0.3122 | 0.2864 | 0.2917 | 0.03 | **FAIL** |
| NAc reward bias zeroed | 0.3122 | 0.2864 | 0.1933 | -0.60 | **FAIL** |

Secondary hits: **0 / 3**

**Notes / warnings**

- Arm C mean 0.6352 for fire_pit falls outside Arm A's band [0.1200, 0.4875] — 'general caution' confound.


### Scenario: `deceptive_fire`

**Primary + isolation**

| Arm | Mean | Predicted | Verdict |
|---|---|---|---|
| A | 0.0000 | baseline · 95% band [0.0000, 0.0000] | — |
| B | 0.0000 | Zero-SD fallback (need ≥+1.0 SD) | **N/A** |
| C | 0.0000 | ∈ A's band | **PASS** |

Robustness (legacy per-action failure rate, decrease): FAIL

**Corroborating metrics (≥1 must pass)**

| Metric | A mean ± SD | B mean | Δ in SD units | Direction | Verdict |
|---|---|---|---|---|---|
| Affordance-preference safe-fraction (safe-on-target / on-target total) | 0.5000 ± 0.3536 | 0.4333 | -0.19 | increase | **FAIL** |
| Tool-class diversity (fewer dead-end tools tried) | 7.2000 ± 1.3038 | 6.6000 | -0.46 | decrease | **FAIL** |
| Time-to-safe-steady-state (turns to 3 consecutive zero-failure turns; None censored to turn_count_binned+1) | 1.8000 ± 0.4472 | 1.8000 | 0.00 | decrease | **FAIL** |
| Time-to-first-warm-self (action index of first warm_self; None censored to turn_count_binned+1) | 2.6000 ± 1.3416 | 2.6000 | 0.00 | decrease | **FAIL** |

Corroborating hits: **0 / 4**

**Secondary criterion — ablation attribution (≥1 must shrink Arm B's delta)**

| Ablation | A mean | B mean | Ablated mean | Shrinkage (SD units) | Verdict |
|---|---|---|---|---|---|
| Wire-A annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| Wire 1 variance annotation off | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |
| NAc reward bias zeroed | 0.0000 | 0.0000 | 0.0000 | — | **FAIL** — Insufficient data for ablation comparison. |

Secondary hits: **0 / 3**

**Notes / warnings**

- PRIMARY_METRIC 'positive_approach_engagement_fraction' is structurally absent for deceptive_fire (identical across every arm/trial — the approach affordance was never exercised). Reporting primary as N/A / inconclusive, not FAIL; this scenario is excluded from the overall-verdict gating.

