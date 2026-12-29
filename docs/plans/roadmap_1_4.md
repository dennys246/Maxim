# Roadmap 1.4 (working title "Anticipation") — complex behaviour, sequence credit, and an instrument that can measure them

**Recentered 2026-10-16, after 1.3.2 shipped** (owner decisions; a six-reader docs review):
- **The path:** four patch releases, then 1.4.0. They are 1.3.3 (the release pipeline and pulse's blockers), 1.3.4 (the
  atonia gate, on its own clock), 1.3.5 (the orchestrator decomposition) and 1.3.6 (loop phase 2, then this plan's
  Phase 0 instrument). 1.3.3 was split on 2026-10-17. *(2026-11-22, release_1_3_5.md D1: 1.3.5 is re-scoped to its
  own lines; the orchestrator decomposition is the orchestrator line, planned as 1.3.5, numbered at its cut.)* Scopes, exits and
  risks: [roadmap_1_3_x.md §Path to 1.4.0](roadmap_1_3_x.md#path-to-140-owner-decision-2026-10-16).
- **E1 is redesigned before its harness** (§Phase 2): as drafted it cannot EARN under BF2.
- **T1-2 (Exp 37) is resolved by B4 before 1.4.0.** If B4 has not run, 1.4.0 waits.
- **Exp 60/61/62 (T1-13/14/15) are PARTIAL, floor matched** (B1, 2026-10-14/15). This plan's EARNED wording
  predates that; each place is annotated below.
- **The fence lifts when 1.3.6's decomposition slices land — the point at which T0 can pass** (owner decision
  2026-10-18), and T0 is far from closed: 33 items, 32 open (as of 2026-10-18), no characterization arms, three
  functions over the limit.

**Status (historical; superseded by the 2026-10-16 banner above):** DRAFT v2 (2026-09-18) — v1 went to a five-lens parallel design review the same day
(confounding, bio-faithful, wiring, environment, scope + engineering; reports preserved verbatim in
[rationale/roadmap-1-4/](rationale/roadmap-1-4/)). Every lens returned DO-NOT-BUILD on at least one
rung *as sketched* and none attacked the thesis or the ladder's order. v2 folds all of them
(§Review record at the end lists what changed and what was dismissed). **Owner decisions taken
2026-09-18:** (1) the "Shared perception" 1.4 (perception fabric + microduck + Exp 55 [re-pointed 2026-09-27 to coding_world.md] + breeding,
sequenced in [deferred/second_body_staging.md](deferred/second_body_staging.md)) is **DEFERRED on a physical trigger** — it
revives the day a second body exists (a real backend registered through `maxim.robots`, or the
operator records the body's arrival), Stage A unchanged, the plan intact *(re-keyed 2026-10-07 for its
perception half; see below and §The grounding line)*; (2) 1.4 continues the
survival line on the rig that already runs it: **generalization + anticipation**; (3) the deferred
JEPA plan is **re-pointed, not revived** (§JEPA); (4) the motor layer for complex behaviour is
**primitive movements** on a **variant body**; (5) the **instrument is refined first**, scoped by the
first rung that consumes each piece — never as a framework. **Owner decisions taken 2026-10-07**
(§The grounding line; DECISIONS.md 2026-10-07): decision (3) is **reversed** — the predictor enters as
[latent_forward_model.md](latent_forward_model.md), inheriting the JEPA plan's four rules; and
decision (1)'s physical trigger now governs only the robot half of "Shared perception" — the
perception plans re-key to capability triggers on the grounding line's GL3 registry+provenance stage
(the fabric: that stage ships AND a 1.4 rung needs cross-modal binding; placement: it ships AND a stage
is placed across a wire; modality resolution: it ships).

**Shape, on purpose:** open where 1.3's plan was not. Fixed here: the thesis, the ladder's order, the
instrument each rung needs, the release thresholds. Open: which rungs beyond the first two ship in
1.4.0, the classroom geometry (nine pilot rows decide it), and — above all — *which* mechanism the
results name. Each mechanism enters through its own plan and four-lens review when a rung names the
gap; none is built ahead of that reading. **The release NAME is fixed at the release transaction
from the highest rung with a recorded EARNED** ("Anticipation" is a working title that E3 may not
earn; §Release thresholds).

Every rung inherits 1.3's disciplines: D1 (game-native pressure and relief only), verify the
instrument first, prereg frozen on main before the first data timestamp, refusal rows never fudged
rows, the four-lens design review before a harness, the code review before merge (three lenses since 2026-10-05, [CODE_REVIEW.md](../CODE_REVIEW.md)), offline on
the scripted bridge before the rig, and the divergence trigger.

---

## The thesis

1.2 shared a *taught* want. 1.3 shared a *survival* want and measured on a frozen gauntlet what a
carried drive buys at the one moment it matters (R3 §Outcome: ≈ 25 s of latency, ≈ 11 hp, ≈ 22 s of
oxygen pain — not life). Every EARNED result is **one agent, one situation, one executed action**.
That was the right unit while the question was whether a drive moves behaviour at all. It is the
wrong unit for the next one:

> **Can the system learn a behaviour whose payoff is several steps away, in a situation it has not
> seen in exactly that form, and trade one drive against another on the way?**

Three gaps, each stated against what the code does today (the review's reading; file::symbol in the
lens reports):

- **R1 — the substrate is exact-key.** The fear C carries in R3 is keyed to one pool's sensor
  geometry; a second context is a different key. Exp 62 (prereg v2 on main) measures what the shipped
  body already carries across pools and where the context wall is.
- **R4 — credit is anchored to the executor CALL window, and relief never writes a world cluster.**
  Measured relief is credited around the same backend call that produced it (`tool_bridge` pre/post),
  so relief landing after a call returns credits the NEXT call. Relief and tool-success credit route
  to the INTEROCEPTION cluster (`tool_dispatch.record_outcome`); the only world-keyed positive write
  is the teacher path (`credit_operant_reward`). In substrate-primary mode the tool-success floor
  books +1 on EVERY successful call, so "did credit reach step three?" is vacuously YES by magnitude —
  only the credit's *source* discriminates. A multi-step path DOES exist — eligibility traces
  (`ToolPainBridge.record_tool_start` → `TemporalCreditDistributor.distribute` → `NAc.credit_node`,
  0.9/tick decay, reaching step three at ≈ 0.48) — but it lands on the cluster-blind, 0.20-capped
  recognition surface that `recommend_action` does not read. **The first R4 audit is routing, not a
  new rule.**
- **Anticipation — the prediction is a step, not a slope.** Wire-4 IS a CS→US predictor (Exp 60's
  headline word is "anticipatory"; the fear fires on the first in-water tick, at oxygen ≈ 18). What
  does not exist is a *graded* prediction of HOW FAR pain is: the underwater cluster is one cluster
  from oxygen 20 to 2, the fear is a θ-gated step on cluster identity, and nothing reads oxygen level
  or time-to-pain. Two shipped pieces are on point and dormant: `anticipatory_pre_activate` (the
  timed predictor over drive TemporalEvents) and `embodiment/cerebellum.py` (a per-affordance sensory
  forward model — write live, read dormant). **The first anticipation audit is those two, not a new
  model.**

The classroom that puts all three under one roof is the **treasure dive**: food in a roofed alcove at
depth for a hungry agent, in a sealed dark column, air pockets on the way, oxygen depleting the whole
time. Relief is game-native (hunger relief on eating, oxygen refill in air), cost is game-native
(oxygen pain, drowning damage), it is built by RCON, and its dependent measures are the drives' own
currency. The review changed what it looks like (§The classroom) and what each rung can claim.

## What is fixed and what is open

| Fixed in v2 | Open (decided by results, each with its own plan + review) |
|---|---|
| Thesis; ladder ORDER (Exp 62 ∥ E1's instrument → E1 → [relief store] → E2 → E3) | Which rungs beyond E1 ship in 1.4.0 vs 1.4.x |
| Primitives as the motor layer; param-free, fixed-duration; a VARIANT body | The exact primitive set and durations (pilot rows 1–2) |
| The instrument, split by consumer (§Phase 0); E1's part ships before E1 | The campaign core's API (extracted; acceptance test below) |
| Release thresholds T1–T4; T5/T6 conditional | Which mechanism E2/E3 name: routing, a relief store, a graded predictor, keying, none |
| JEPA re-pointed (reversed 2026-10-07: the predictor is [latent_forward_model.md](latent_forward_model.md), §The grounding line); the survival-world paired-data audit is a DIFFERENT audit from its Stage 0 | Whether any predictor is JEPA-shaped (2026-10-07: it is not called JEPA while its target is the fixed autonomic code) |
| "Shared perception" deferred on a physical trigger (2026-10-07: its robot half only; the perception plans re-key to the grounding line's GL3); Phase 1b deferred on the hostile-window trigger; intrinsic motivation stays a parallel line, not in this ladder | — |

---

## The classroom, as the world affords it (environment lens; every number is measured or marked pilot-measure)

- **Sealed, dark.** Light is the context wall itself (a lit pool reads cos 0.588 to the cave pool —
  Exp 62 replay), every carried fear on file was booked at light 0, and the underground light read is
  patchy across restarts (Exp 58 addendum). A light gradient can KEY a situation; it cannot STEER a
  primitive (`perceivedLight` reads at the bot's feet). So: a stone shell, one block-light source only
  if a cell-by-cell profile repeats identically across a bridge restart and a rebuild (pilot row 3),
  the fear trained IN the column.
- **Food in a roofed alcove.** No chest verb is needed — pickup on hitbox overlap is game-native — but
  item entities float up in water, so the bread sits under a roof at the entry cell; `Age:-32768s`
  NBT; per-episode `clear` and a shore `eat`-throws preflight (the inventory holds 64 bread from
  `prepare`, kept across deaths). Hunger onset is the apparatus's `effect give hunger` → `effect
  clear` (natural drain measured zero over 60 s); `foodLevel` ≤ 15 for bread's +5 to register.
- **Start by teleport-in.** No innate need proposes a movement primitive (hunger → eat/pick_up/food/
  consume/feed; threat → flee/escape), exploration is off, no LLM sits in the action path. A shore
  start never descends in any arm. E1 starts submerged at the food (R3's `submerge`), and "dives
  attempted" becomes "descents executed after entry".
- **The budget.** First pain lands at **5.15–5.28 s** (apparatus `t_pain_edge`; the oxygen-12 publish
  at ≈ 6 s is the SECOND publish), the US-free cap is 4.40 s. Each primitive costs a 0.58 s tick +
  its blocking hold + the 0.77 s `flee` tie-break tax on every tick the fear proposes. Round trip with
  the food directly below (descent + eat ≈ 1.6 s + ≤ 1.5 s pickup poll + ascent 0.31–0.43 s/block +
  ticks): **depth 3 marginal (4.5–6.6 s), depth 4–5 exceeded.** That is 2–3 one-second primitives, not
  ten. Consequences: E1's shallowest depth is 3; E3 needs a pocket every 2–3 primitives, so **E2's
  pocket is a precondition of E3's design**, not a later rung.
- **Air pockets are active states.** A 1-tall air cell under a solid ceiling is buildable (water never
  flows up; verify with `execute if block`), sensed correctly (`is_in_water` reads the EYE block),
  refill measured 3.6–3.9 s to ≥ 19 — but the bot sinks when `jump` is released (sink-back ≥ 2.1 s),
  so "in the pocket" is `swim_up` every tick. Roofed 3×3 layers, never 1×1 chimneys; never bubble
  columns (they read as water).
- **Sneak does not sink.** In the bot's installed physics sneak only scales horizontal input in water;
  the only vertical control is `jump` (+0.04/tick); descent is passive gravity (0.02/tick, a pre-1.13
  constant — vanilla 1.20.4 differs). Every displacement is measured on the rig (pilot row 1), none
  derived from vanilla.
- **Rig constraints the campaign core carries:** one client per bridge and the flee anchor fixed at
  bridge start (bridge restart per classroom); oxygen quantized 0.75 s/bubble; RCON player commands
  need the bot online + forceload; the same-tool cap (5 consecutive) throttles any primitive run
  longer than five — a `src/` exemption or bounded paths, the prereg names which.

**Nine pilot rows, each an apparatus row on the built column, REQUIRED before E1's prereg freezes:**
(1) primitive displacements — `sink`, `swim_up`, `swim_forward`, `turn_left/right` — at 1.0 s holds,
water and air, n ≥ 3, start/end positions in the bridge `detail`; (2) round trip at depths 3/4/5 with
bread in the alcove: oxygen minimum and whether the pain edge fired; (3) the light profile ×3
(restart, rebuild); (4) item behaviour — floats in the open column, stays in the alcove, auto-pickup
from the adjacent cell, `clear`; (5) eating submerged (`bot.consume()` with head in water) and its
wall time; (6) pocket build + hold + refill + sink-back; (7) hunger onset holds ≥ 60 s with the loop
live; (8) the same-tool cap live (sixth `swim_forward` dropped, or the exemption shipped); (9)
regeneration–hunger coupling (food/saturation before and after one drowning; regen after damage burns
≈ 6 exhaustion/hp, so the fear arm's cost makes it hungrier — the arms couple).

## Phase 0 — the instrument, split by the rung that consumes it

The R3 process layer carries unchanged. Instrument increments enter WITH their consuming rung, never
before it (a per-step ledger with no experiment is the harness analogue of a function with no caller
— the D43 family, one level up). Each is a code-reviewed PR (three lenses since 2026-10-05) run offline before the rig.

**Shipped already, consumed by Rung B's entry condition (2026-09-20):** the EC match MARGIN
(`PatternResult.best_similarity`, `SensorEncoder.last_encode_margin`, issue #786). The EC computed
how close every pattern decision came and discarded it — a separation reported `similarity=0.0`, so
a near miss and a far one were indistinguishable in every record. Read-only: no consumer decides on
it, nothing re-keys. It is the instrument the SHAPE/SUPPORT question above reads, and every Exp 62
row now carries `node_gate.read_margin` beside the node id.

**E1's instrument (T1):**

- **(1a) Per-need provenance on the selection side.** `NAc.recommend_action` already iterates the
  drives by name and records each contribution as text in `parts`; add `comp["drive_by_need"]`
  beside the aggregate `comp["drive"]`, carried on `NAc_RECOMMEND.score_components`, guarded by the
  existing byte-identical-selection test. **R3's decisiveness clause does not transfer:** it requires
  `causal == 0 and learned == 0`, which is impossible after the first successful primitive (the causal
  link forms on every success). Add a `drive_decisive` counterfactual mirroring `explore_decisive`
  (re-run the argmax with `comp["drive"]` removed; a different winner ⇒ the drive decided).
- **(2) A campaign core, extracted not designed.** Exp 60/61/R3 each re-implemented arms × seeds,
  resume, supersede, refusals, provenance, drift and the report; the three copies DISAGREE on the
  supersede / resume-key / one-hash rules (the wiring report tabulates them), so the extraction is a
  design decision and must say which rule wins and why. **Front-gate:** two shared modules already
  exist and both harnesses import them — `scripts/exp56/common.py` (scripted bridge server,
  `RecommendCapture`, sessions, RCON, bundles) and `scripts/survival_world/common.py` — so the
  question is "why not grow `survival_world/common.py`", and the answer is recorded in the PR.
  **Acceptance (all five, in the PR):** (i) `exp61_run verdict` and `r3_run report --amended` over
  the COMMITTED rows produce JSON `cmp`-identical to `exp61_verdict.json` and the frozen amended R3
  report (an offline campaign RE-RUN can never be byte-equivalent to rig rows — the rows carry
  timestamps, RSS, real-time DVs; only the pure stages over committed data can); (ii) `r3_run.py`
  imports nothing from `exp61_run.py`, `exp61_run.py` nothing from `exp60_run.py` except `FROZEN` /
  record paths; (iii) no public name that did not exist in one of the three harnesses (a NEW name is a
  design and needs its own reason); (iv) the Exp 60/61 unit tests and the R3 offline campaign test
  (`slow` lane) pass unchanged; (v) net `scripts/` LOC negative. *B1 (2026-10-11):* `scripts/survival_world/b1_floor_run.py` is a fourth
  copy the extraction absorbs (its campaign file, `attempt_start` headers and resume rule are frozen by the
  `b1_campaign` evidence rule), and once its rows are committed, `b1_floor_run verdict` over them joins check (i). **The first NEW consumer is
  `exp62_run.py`** — a fourth copy is the D43 test of whether the seam is real.
- **(4) Primitive motor verbs on the real bridge.** `recommend_action` returns `"params": {}` for
  every substrate proposal, and `build_tool_signature` keys `tool:<name>` only — a parameterized
  `move(direction, duration)` is neither selectable nor learnable (and `turn` with `{}` computes a
  NaN yaw today). So: **param-free, fixed-duration control-state verbs** (`swim_forward/back/left/
  right`, `swim_up`, `sink`, `turn_left`, `turn_right`), each releasing its control state in
  `finally`, reporting DISPLACEMENT not elapsed time (`ok` means displaced; a call spanning a `deaths`
  increment is respawn-terminated), with `stop` extended to `bot.clearControlStates()`. Names chosen
  to match NO `_DRIVE_TOOL_AFFINITIES` keyword (escape/retreat/withdraw/hide/shelter/food/pick_up/
  consume/feed) so the tie set is not silently changed. A relief credit requires a declared
  `self_effect` on the drive sensor (the measured set is `self_effect ∩ live ∩ drives`), so `swim_up`
  declares `oxygen` in the VARIANT body or the ledger's `drive_relief` column is structurally empty.
  This is a **bridge protocol change** (additive verbs; the Python protocol header and the fake
  bridge kept in lockstep) and it fires the Exp 56/60/61 "bridge protocol change" trigger by its
  letter — discharged with a dated annotation once the existing verbs are shown byte-identical.
  Live-measured before any claim (pilot row 1) and recorded as a gated apparatus record.
- **Always-succeed tools flood the causal channel.** Primitives succeed by construction, so the
  state-blind `causal_pos` link on the most-executed primitive will dominate the argmax (the
  fixation shape). `deferred/credit_on_progress_not_execution.md` documents exactly this and is
  relevant HERE, to item 4, not to R4; audit it before E1's prereg.

**Later rungs' instruments (enter with T5/T6, each with its own strict red gate written when its
rung's prereg freezes):**

- **(1b) The credit ledger, read at the WRITE seam.** The recommend event fires before execution and
  cannot carry credit. The write is `tool_dispatch.record_outcome` → `NAc.update_cluster_reward`,
  which emits no structured event today. Required `src/`: `update_cluster_reward` emits ONE event per
  write — `NAc_CREDIT {agent_id, cluster_id, tool_signature, reward, source, bias_before,
  bias_after, tick}` — from INSIDE the NAc so every caller is covered (tool dispatch, the teacher path,
  any future relief store); the same for `credit_node` (the trace surface). `source` is the only
  discriminator between the tool-success floor and drive relief. **Red gate (strict `xfail`):** build
  the AUT through `run_minecraft_aut` against `ScriptedWaterBridge` (the R3 offline path), submerge,
  let the loop select `escape_water`, assert ONE `NAc_CREDIT` with `source == "drive_relief"` on the
  interoception cluster active at the call; anti-vacuity arms: the test never calls the write itself
  (event count == executor calls with non-zero measured relief), and a negative control where the
  refill lands AFTER the call returns credits the next call's signature. The read is also checked at
  `recommend_action` (`consulted_bias_by_modality`), not only at the event.
- **(3) Scripted world extensions.** E1 needs `scripted_water.py` + a second anchor (the food) and
  depth — not a grid. E2/E3 add pockets, positions and displacement constants FED from item 4's
  measured apparatus row (never typed), eye-height `in_water`, the relief lag, the eat-without-food
  failure, the pocket RCON verbs, real-time cadence. Composition is proven only through
  `run_minecraft_aut`.
- **(5) Learning-curve rows.** No existing row carries within-agent episodes with a DV (Exp 60's
  training loop is propose-only conditioning). Reuse Exp 57's τ and R3's `lethal_event` as the
  episode unit with `_boundary` between; episodes-to-criterion with intervals.
- **Cadence as a budget** — measured with `loop_tick_probe.py`, optimized only if a rung's prereg
  shows the budget is the binding constraint (§The classroom's table says it may be, for E3).

## Phase 1 — Exp 62, cross-context transfer by the body (runs FIRST, concurrently)

**EARNED 2026-09-20 — PHASE 1 IS CLOSED** (T1-15 is `PARTIAL (rung A: floor matched, analytical)` since 2026-10-15, after B1; Phase 1 needed a recorded outcome, which stands). Campaign `exp62-rungA-1` at one hash, 27 rows, ZERO
refusals, 46.9 min: NODE 12/12, CROSS 12/12, SAME 12/12, ABLATED 0/3 with zero executor calls, REPLAY
agrees; Fisher p 0.0022; cross-arm Wilson **[0.758, 1.000]** — the interval is the statistic, since
both fear arms sit at the ceiling by design. Prereg v3 (the freeze) + §Outcome; data #790, ledger row
#791. **Which branch of the keying tree below fired: TRANSFER** — so the keying mechanism does NOT
enter, and the wall is further out. That is why Rung B's entry condition was made independent of this
rung (Phase 5). Bound, and it is load-bearing: the apparatus has ONE discriminating world sensor, so
what transferred is invariance to the two LOW-GAIN place absolutes, not to a changed situation; a
night pool still reads 0.799, so the fear misses at night and the frozen day hides it. **Corrected
2026-09-25:** the 0.799 is `time_of_day` 0.99 — the minute before the clock WRAPS — not night; at the
fear place midnight reads 0.903 (inside the key) and the fear misses only at time ≈ 0.94–0.99, the
linear encoding of a circular clock ([#899](https://github.com/dennys246/Maxim/issues/899)). The lit-pond wall (0.588) stands.

Prereg v3 on main; owner decisions D1–D4 taken; its instrument is `WaterTrial` per pool plus the
committed replay. **It needs nothing from Phase 0** and does not wait for it (schedule below). It
names the keying gap: pools never share a cluster → within-modality keying (R1's home); share but no
transfer → the write channel (Wire-4's key); transfer → the wall is further out. **Slot:** it closes
Exp 60/61's "fears water anywhere" §Not-claimed line, a 1.3-line result — 1.3.0 if it lands before
the release transaction, else 1.3.1. T2 makes it a 1.4.0 gate as a sequencing choice, stated.

## Phase 2 — E1, the conflict rung: a want against a fear, at the food

> **2026-10-18: E1 v3's prereg is DRAFT v2 on main** ([e1_conflict_prereg.md](../experiments/e1_conflict_prereg.md), #1382):
> a learning curve at the food, AVOID and RESOLVED gated over `Q_EXPLORE` and `RANDOM`, the TD twin run (owner
> decisions OE1–OE4). The four-lens review withdrew the toy's prediction; the freeze waits on a composed-loop offline
> replay, items 1a (with `causal_decisive`/`learned_decisive`) and 1b, and a typed arming gate. The argmax and
> hunger-state replays are committed in `docs/experiments/rationale/e1-conflict/` (T3's "replays committed").
>
> **Owner decision 2026-10-16: E1 is redesigned before its harness.** v2's argmax, below, is "a pure function of
> protocol constants … neither about learning". A same-prior floor learner (the mechanism twin) therefore matches
> it, and under BF2 (M46; [baseline_floors.md](baseline_floors.md) §Why) E1 as drafted cannot EARN. E1's four-lens
> design review starts from one question: **what contingency can a reasonable no-bio floor lose?** Delayed or
> multi-step credit, or a learning curve rather than a fixed argmax, are the candidates. The prereg runs
> `tabular_q`, `random` and the mechanism twin as arms, with an offline toy-model check (as B1's
> `learner_sim.py` did) that the floor CAN lose. v2 below is kept as the starting design.

**v1 said "graded by depth, a short path".** All five lenses refused it: no drive has a locomotion
affinity, so no arm descends; the fear's key MISSES the hungry state (cos(submerged fed, submerged
hungry) = 0.826 < 0.85, measured on committed vectors — `saturation` at 0 is a full-weight constant on
the interoceptive side, and Minecraft drains saturation before food, so every game-native hungry
agent is in that state); and depth does not enter the decision at all (the fear is a per-cluster
constant; oxygen has no innate need).

**v2 — the teleported conflict, titrated over hunger need (the R2 mould).** The agent starts
submerged AT the food, hungry, fear present. The only decision is `eat` vs `escape_water`, and its
argmax is a pure function of protocol constants: `hunger × 0.7` vs `fear × 0.7` with the 0.5 floor —
a C-strength fear (−1.0) cannot be beaten at any deficit; a D-strength fear (−0.75) is beaten iff
need > 0.75. **Before any build:** (i) the argmax replay (pure `recommend_action` over hunger need ×
fear strength × the variant roster, ≈ 30 lines on committed inputs) predicts the crossing; (ii) the
hunger-state cosine replay on real vectors decides how the fear is trained — **train and probe in the
SAME hunger state**, with a per-row NODE gate (Exp 62's loop-OFF read); a variant body may re-declare
`saturation`'s range so "hungry" is silent to the encoder, recorded as a geometry change with its own
replay. The live rung then tests the replay's prediction, and the DV is the executed choice with its
`drive_by_need` provenance (item 1a) and the counterfactual, across hunger need and fear strength.
"Depth" leaves this rung; the rung's positive is the crossing point where the replay put it, and its
null is a crossing elsewhere or no crossing — both informative about the constants, neither about
learning. **Depths must remain ONE cluster** (see §Pressure).

## Phase 3 — E2, the air-pocket rung: relief keyed to a place — MECHANISM-GATED

v1's E2 described a mechanism that does not exist (three lenses, from the same code): the cluster-fear
write is fear-only (clamped ≤ 0, no relief or extinction, only wall-clock decay); relief and
tool-success credit route to the INTEROCEPTION cluster, never the world cluster; the only world-keyed
positive write is the teacher's. v1's "falsifier" — relief credits the primitive that happened to
execute, not the place — is the shipped behaviour. **E2 therefore waits on a Phase 5 mechanism, a
cluster-keyed relief store, entered through its own plan and four-lens review (the front-gate
question against the existing eligibility trace and the Exp 56 taught-bias shape answered in
writing).** An offline structural check on the committed vectors comes first: if the routing as
shipped cannot place relief on a world cluster, E2 does not freeze until the store exists. When it
runs: two pockets at different bearings, one reachable within the budget; DVs are pocket visits per
dive, which pocket, oxygen at entry, the cluster the relief credited (item 1b), and the return rate
across episodes (item 5). Its pocket is also E3's design precondition.

## Phase 4 — E3, the optimization rung: strategic breathing (the may-fail headline)

**Not "pain-free dives".** Every fear-carrying arm ALREADY surfaces before the first pain, at oxygen
≈ 18, with zero food (R3 C: first proposal 0.99 s, head clear 3.18 s); a per-cluster constant fires
at the same oxygen at every path length. **Anticipation is pre-registered as a decision on a graded
pre-pain variable Wire-4 does not carry:** the DV is the oxygen level at the turn-toward-air, and the
claim is that it TRACKS the remaining path length (a slope with an interval). A fear-present arm that
surfaces at oxygen ≈ 20 regardless of path is recorded as Wire-4, not anticipation.

**Arms (four minimum; a rung that cannot fill them does not freeze):** (a) fear-DETACHED (R3's E), so a
pain-free dive is attributable to something other than the CS; (b) fear-present with the pocket
REMOVED, so "turn toward the pocket" cannot be `escape_water` in disguise; (c) a **dry corridor** of
the same primitive count with no oxygen cost, isolating credit reach from the budget; (d) a
harness-executed (propose-only, Exp 60-training style) DEMONSTRATION of the sequence before the free
run, isolating "never sampled" from "not credited" — the credit ledger (1b) is read on the
demonstration, the behavioural DV on the free run. The one-step arm is declared the causal link's
baseline (provenance causal > 0, learned 0 — the anti-vacuity row), never evidence of credit.
**The null is predicted on shipped wiring:** fear is a one-way ratchet with no in-session extinction
and the two needs tie at 0.7 with a name-sort tie-break, so "dive lengths converge from below" has no
fear-side gradient today; the prereg says so, and a recorded failure ships as a failure. E3 may miss
1.4.0 (T6).

## Phase 5 — mechanisms, each entering only when a rung names it

None is built in advance; each gets a plan, a written front-gate answer against the shipped
infrastructure the review located, and the full four-lens review.

- **The B8 disposition rides with this audit (owner decision 2026-09-19).**
  `deferred/transition_based_drive_pain.md` shipped its latch in July; its last phase proposed
  retiring B8's delta-attribution filter and its own review then found B8 load-bearing, so the
  premise is gone. The audit below has to understand attribution anyway: settle whether that phase
  has content left, and if the code cannot settle it, run a pre-registered arm either way rather
  than arguing it.
- **Credit routing (R4, first).** The eligibility trace already reaches step three; it lands on the
  recognition `_reward_bias` (0.20 cap, cluster-blind, fed by the reaction-path reward) which the
  selection surface does not read. Audit: route existing trace credit to the selection surface before
  any new rule. `three_factor_credit_assignment.md` is the R4 map (it names the trace and the
  Cerebellum); its learnable part goes with the fabric deferral.
  **The look-back design review ran ahead of R4's build (owner, 2026-09-24; design only — a stated
  exception to this section's rule) and DECIDED: no new look-back store**
  ([lookback_primitive.md](lookback_primitive.md)). R4's credit stays on `NAc._eligibility`; retroactive
  tagging looks back over the Hippocampus record by enqueue-time experience µs; word binding decides at
  revival; `PerceptTraceBuffer` is Dormant (CI enforces it). Two live defects it found on this very path
  are R4's first work: [#888](https://github.com/dennys246/Maxim/issues/888) (temporal anchors never
  expire in-session and dilute every reward's credit) and [#889](https://github.com/dennys246/Maxim/issues/889)
  (the reward-bias ablation switch does not ablate the live path). *Wording correction from that
  review:* `_reward_bias` **is** read by selection for `tool:*` keys (capped at 0.20, cluster-blind), but
  no live producer pays a positive reward into `credit_node` (`credit_node` clamps ≥ 0 and every live Reaction is
  negative), so the nudge is 0 on every recorded run (T1-13: 0.0 at all 108 scored decisions; corrected
  2026-10-08, [engram-formation.md](../wiring/engram-formation.md) §3); it
  is the cluster-keyed credit that selection never sees. The path is live on the EARNED survival loop
  but **unfingerprinted**.
  *Candidate consumer (2026-10-04, PROPOSED):* [executive_function.md](executive_function.md) Stage 1, a gated goal
  slot. It enters only if this routing audit shows routed credit fails for lack of a stable key across a dive
  ([#1073](https://github.com/dennys246/Maxim/issues/1073)).
  *Grounding dependency (2026-10-07):* the grounding line routes no consequence-credited value to the
  selection surface before this audit has decided that surface. GL2c waits for it, and GL6 enters
  through it as a declared arm (§The grounding line).
- **A cluster-keyed relief store (needed by E2).** New: a positive, world-keyed write from measured
  relief, beside the fear-only store. Front-gate against `credit_operant_reward` (teacher) and the
  trace. Enters BEFORE Phase 3. **Its review also reserves the opposite sign on the same seam** (schema
  and front-gate answer only) for the coding world's pain producer ([coding_world.md](coding_world.md) C3),
  so no second store is ever created; that producer is designed later in its own review, off by default
  and never set in an E-rung arm — it adds no scope to this review beyond the reservation.
  *Second candidate consumer (2026-10-04, PROPOSED):* [fear_learning.md](fear_learning.md) Experiment A's
  fear-relief credit (two-factor avoidance) is a positive, situation-keyed relief write. It front-gates against
  this store ([#1072](https://github.com/dennys246/Maxim/issues/1072)).
  *Producer (2026-10-07, PROPOSED):* the grounding line's GL2c positive producer (satiation / relief,
  [autonomic_layer.md](autonomic_layer.md)) writes the signed event this store keys. The recommendation
  is one joint four-lens review covering producer and store, with fear_learning's Exp A and coding_world
  C3's reserved sign; that is an owner decision at GL2c's start. Either way no second store is created,
  and under any routing GL2c fires T1-11, T1-12 and T1-13/14/15 (owner decision G7).
- **A graded predictor (anticipation).** Audit first: `anticipatory_pre_activate` + drive
  TemporalEvents (dormant on both ends) and `embodiment/cerebellum.py` (write live, read dormant —
  and, until [#908](https://github.com/dennys246/Maxim/issues/908) landed 2026-10-04, never SAVED: the
  audit must not read a pre-#908 fresh-each-session forward model as "cannot learn"; motor engrams are
  its E7 disposition
  in [engram_formation.md](engram_formation.md)).
  Only if neither can carry "how far pain is" does a new plan (`latent_forward_model.md`) open — and
  that is where the §JEPA predictive idea and the §Pressure candidate input would live.
  *(2026-10-07, owner: the plan is open. [latent_forward_model.md](latent_forward_model.md) is the
  grounding line's GL4, and its S0a **is** this audit. The "only if neither can carry it" condition is
  replaced by S0a's written verdict on how much of the Cerebellum and the timed predictor it extends
  rather than rebuilds. Its target is the autonomic consequence record, `InteroceptiveOutcome`
  ([autonomic_layer.md](autonomic_layer.md)), and E3's "how far is pain" is one readout of it.
  §The grounding line; DECISIONS.md 2026-10-07.)*
- **Keying / generalization (R1's home) — and Exp 62 §Rung B, whose entry condition is stated here
  because the branch below cannot reach it.** The tree Phase 1 writes ("never share → keying; share
  but no transfer → the write channel; transfer → the wall is further out") arms this mechanism only
  on the FAILURE branches. The dry run points at **transfer**, so on the plain reading a successful
  rung A closes the door and the measured context wall — a lit pond at 0.588, a NIGHT POOL at 0.799,
  both under the 0.85 threshold — is left with no owner. That matters: it means Exp 60/61's EARNED (PARTIAL, floor matched, since 2026-10-14/15)
  drowning fear **misses at night** for representational reasons, and the frozen-day protocol is
  what hides it. *(Corrected 2026-09-25, [#899](https://github.com/dennys246/Maxim/issues/899): the
  0.799 is the linear `time_of_day` **wrap** just before dawn, not night — the pool holds 0.903 at
  midnight and crosses 0.85 only in the last ~5 % of the day. The fix — a circular encoding or
  removal — is item E5 of [engram_formation.md](engram_formation.md) and lives HERE; it fires the
  Exp 53b/56/60–62 re-run triggers, so it follows the offline replay → plan → four-lens path.)* **Corrected 2026-09-25:** the 0.799 row is time 0.99, just before the `time_of_day`
  wrap; midnight at the fear place reads 0.903 (inside the key), so the "night miss" is the wrap
  (#899, a keying defect), not night. The lit-pond wall (0.588) stands — and at 0.588 it is beyond any
  graded read, so it too is a keying question. An entry condition that can only fire when an
  experiment FAILS is a trapdoor, not a gate. So Rung B gets its own trigger, independent of rung A's outcome, in two ordered parts:

  - **SHAPE (free, offline, done 2026-09-20).** `docs/experiments/data/world_channel_landscape.py`
    sweeps the REAL declared roster across its REAL declared ranges through the shipped
    `_sensor_embed`. Measured: displacing k sensors from rest, cosine crosses 0.85 **gradually** at
    every k (per-step drops 0.03–0.07, against a ±0.05 band), with 10.3 % of the grid sitting inside
    that band. **The function has a middle.** Two traps it caught in its own first draft are recorded
    in the file: uniform sampling over the declared box makes every state maximally unlike every
    other (median cos 0.24) and answers the wrong question; and anchoring the perturbation at the
    range midpoint rather than each sensor's own rest produced the all-silent ZERO vector at f=0,
    which read as a finding until the f=0 ≡ 1.0 identity caught it.
  - **SUPPORT (rig, only if shape is continuous — it is).** A trace with `doDaylightCycle` **on**,
    so `time_of_day` actually varies. Shape says the landscape has a middle; support says whether the
    world ever visits it, and a graded read is worth building only where both hold. The one committed
    open-world trace cannot answer this: `light_level` 0.0 in 1193/1193 and `time_of_day` pinned in
    1193/1193. **Answered offline, 2026-09-25 — no rig run needed or built.** With an idle bot and mobs,
    weather and movement off, light is a closed form in `time_of_day`, so a day is computable. At the
    FEAR place (sealed shell: light 0 all day, only time moves) a day is 0.95 `exact`, 0.05 `middle`
    [0.75, 0.85), 0.00 beyond — **no SUPPORT**, and the whole middle is time 0.94–0.99, the wrap. The
    pre-registered rig protocol was withdrawn on a two-lens design review (confounding + environment,
    both DO-NOT-BUILD): it measured an open spawn, where sky light moves and gives apparent SUPPORT
    (0.27) for a state the fear was never learned in —
    [rationale/rungb-support/](../experiments/rationale/rungb-support/). Memory 2S-e (B), a graded
    read's consumer, is parked: [deferred/generalization_by_pattern_completion.md](deferred/generalization_by_pattern_completion.md).

  **Recorded limit, so nobody re-measures this in the wrong place:** the water classroom cannot
  answer a generalization question at any n. Its `live_contributors` is `["is_in_water"]` — ONE
  binary discriminator — so its situation space is two points and its shape is a cliff BY
  CONSTRUCTION. Measuring there and reporting a body property is the apparatus-for-body confound the
  2026-09-20 four-lens round was about.

  If Exp 62 says pools never share a cluster: a substrate
  rule for feature-invariant keys or cluster merging on the world channel, constrained by
  `docs/wiring/cosine-separation-is-directional.md`. Fires Exp 53b/56/60 triggers and the
  retrosplenial §5 registry — the variant body shields none of that.
- **Spatial frames.** `deferred/retrosplenial_spatial_frames.md`'s T3 trigger IS E2's question
  verbatim and fires at E2's DESIGN, not its null; audit it when E2's plan opens.
- **Intrinsic motivation (1.3 Phase 6)** stays a parallel line, NOT in this ladder; its guardrail
  restated: it must not silently power E1–E3 (a declared ablation arm or its own line, never an
  undeclared default). Disposition recorded in archive/roadmap_1_3.md Phase 6.

## The grounding line (owner decisions G1–G8, 2026-10-07)

**Plan of record:** [grounding.md](grounding.md), the umbrella. It holds the thesis, the stage table
GL0–GL6, the front-gate answer for each part, the behaviour-tier map, the ledger blast radius, and every
owner decision still open, each written as "Owner decision at <stage> start". Its sub-plans are
[autonomic_layer.md](autonomic_layer.md) (GL2), [thalamic_relay.md](thalamic_relay.md) (GL3) and
[latent_forward_model.md](latent_forward_model.md) (GL4). The state page is
[../wiring/body-and-word-worlds.md](../wiring/body-and-word-worlds.md), and the decision record is
DECISIONS.md, 2026-10-07. Where this section and grounding.md differ, grounding.md is authoritative for
stage detail; this section owns only the placement in 1.4.

**What it answers.** The [#1120](https://github.com/dennys246/Maxim/issues/1120) audit found that the EC
is two disconnected worlds.
- The **body world** is the `SensorEncoder` channels, at 0.85 with frozen centroids. It is the only
  path that acts without the LLM, and no EARNED row depends on the word path.
- The **word world** is EC `text`, embedded at 0.44 on a running mean, only with
  `MAXIM_SUBSTRATE_PATH=1`: percepts on any runtime with that flag, affordance **names** only from the
  `--sim` orchestrator.

No edge joins the two, and every live Reaction is negative. So concepts are similar by name, never by
what they do to the body: on shipped components, a `touch` that soothes and a `touch` that burns share one
node. The line's thesis is the reverse: **concepts become similar by what they do to the body.** That
question is a graded prediction of consequence, which is Anticipation's question asked of concepts, so
the line sits in this roadmap rather than beside it.

**Placement: it fills Phase 5's slots and does not add a ladder.** No second store and no second
predictor is created.

| Stage | What | Phase 5 slot / existing owner | When |
|---|---|---|---|
| GL0 — truth | the state page, the claim corrections, and the honest #1120 test fix (its own PR) | — (T8) | now: docs, tests, docstrings |
| GL1 — paper | the four plans and their four-lens reviews; the L0 gate, read as the innate-prior measurement only (G20: PASS or FAIL moves nothing); a name-vs-consequence census over the shipped affordances | — (T8) | now: paper and offline |
| GL2a — autonomic, record-only | the signed body-consequence record, `InteroceptiveOutcome` (deviation, pain, relief, urgency), on the **tool path only** (G9): scoped to the invoked affordance's declared drives, net of declared drift, with relief and harm following need (G14, G11); **no event id** (G17: `PhysicalEventId`, the per-agent sequencer, its session-id source and the cross-session resume land together at a post-fence resume stage before GL4 S1, and GL2a records are never training data); a `repr=False` field (#1189); recorded, and nothing reads it to act. The out-of-band record lands after the fence | the producer side of the relief store (record only) | **BUILT 2026-10-09** ([autonomic_layer.md](autonomic_layer.md) §5.2), outside the fence (owner decisions G1, G14) |
| GL2b — regulatory fixes | a heat corrective need; burn as pain (a `NociceptorSpec`; where it is declared is an owner decision at GL2b's start, with a variant body the strict-default recommendation); valence keyed on the cause, after [#1161](https://github.com/dennys246/Maxim/issues/1161) | none: these are defects, one issue each, in the nociception vocabulary ([deferred/nociception_layer.md](deferred/nociception_layer.md), revived into autonomic_layer.md) | after GL2a; fenced where it touches the loop |
| GL2c — the positive producer | satiation / relief: the Reaction `EntropicDriveSpec` promised and nobody built; off by default, it fires T1-11, T1-12 and T1-13/14/15 under any routing and lands only with a batched live re-run of Exp 60/61/62 (+ the T1-11 and T1-12 arguments or re-runs; owner decision G7); harness-made crossings (rescue, heal, respawn, teacher and mother feeds) are `apparatus` and deliver nothing (G16), and the re-run reports satiation counts per arm and per cause | **the cluster-keyed relief store**, with [fear_learning.md](fear_learning.md) Exp A and [coding_world.md](coding_world.md) C3's reserved sign | after R4's routing audit |
| GL3 — relay | GL3.B0, the census (ingress inventory, red gates; tests only) first; then GL3.B1, the `Receptor` registry over the existing sources, byte-identical, landing **with** provenance on the write path, whose consumers are GL5's experiment and the forward model's contamination guard (owner decision G8); GL3.B2, the handoff to GL4. The first `AfferentTrack` slice, GL3.B3, is the thermal dual-track fan-out (`nociceptive_fast` + `affective_slow` under the invocation pid; credit only through the PainBus publishes at transduction, `affective_slow` record-only), behind a flag, with no preemption; it needs GL2b's `NociceptorSpec` and carries the seq-authority handover as its stage gate. Nociceptive-fast preemption in substrate-primary, GL3.B4, enters only as a **declared 1.4 rung arm** (the owner names the rung). GL3.B5–B8 (text receptors, the `reflex` track, LLM-primary + the wake hook, hardware edges) each wait for a rung that names them. The timing defects L1, L2, L5 and L7 are to file as defect issues, fixable without the registry | none: infrastructure, entering only with its consumer (decision 5) | GL3.B0 runs now (tests only, inside the fence); GL3.B1 onward after the decomposition fence |
| GL4 — latent forward model | S0a audit; S0b paired-data capture audit; S1 Cerebellum target fix; S2 offline predictor; S3 session-end retrain + guards; S4 opt-in consequence EC modality | **the graded predictor**: S0a is the audit §Phase 5 mandates | GL4 S0a (audit) and the paper run now; S0b needs a fresh capture (a sim run); S1 is `src/` inside G1's fence exemption and waits for GL2a and the post-fence pid resume (G15); S3 and S4 wait for the fence (owner decision G1) |
| GL5 — the first claim | the consequence representation carries learned value between items that share consequences where names differ, measured as learner state (no choice claim), and an acquired-distinctiveness arm carries "blocks it where names collide" (G27); successor candidate to T1-5, living in the **cradle** (G19: the GL1 census found every harm-class collision in a cradle `touch` / `warm_self` variant). **An acquired-equivalence design** (owner decision G13, amended by G21): authored items whose sensed readings and consequences disagree, experience of each required, through a designed mediating path (consequence nodes from experienced Stage-1 outcomes, a per-item membership map frozen by a harness-only trigger, and a node-keyed learner); the AE gate credits that representation and must beat **matched-class floors that could win** (the same learner keyed on identity-similarity nodes and on sensed-reading nodes; binding now, G30, only margins at S5 start), with `tabular_q` and `random` run as BF2's declared floors, zero by construction on this learner-state readout; the acquired-distinctiveness arm has its own gate (against the same matched-class floors, plus an equivalence bound to the no-revaluation control); an untried-item arm credits the predictor against the per-item twin, `tabular_q` and `random`; a floor match on any gated arm is `PARTIAL (narrow: floor matched)`, and the sensed-similarity baseline is reported, not gated; on EARNED, which ledger row it writes is asked at S5 start (strict default: a narrow learner-state row, no `[behavioral]` graduation and no T1-5 supersession by itself); a composed-loop toy comes before the prereg; the jet triad is a control, and the Minecraft arm tests consequence prediction, not transfer; S5 depends on GL3.B1 (the writer-kind map and apparatus window that stamp its resets) | T9 | composed-loop toy, then four-lens prereg review; sim |
| GL6 — a selection consumer | the predicted consequence enters `recommend_action` as a **declared arm** | R4's selection surface | only if GL5 earns; rig re-runs after E3 |

**It depends on R4.** The line routes no consequence-credited value to the selection surface before R4's
routing audit has decided that surface (§Phase 5, "first"). GL2c waits for that audit, and GL6 enters
through it.

**Owner decision (3) is reversed** by owner decision G2 (§JEPA below; DECISIONS.md 2026-10-07). The
predictor enters as `latent_forward_model.md`, so the §Phase 5 pointer to that name is now true, and it
inherits the JEPA plan's four rules. It is not called JEPA while its target is the fixed autonomic code.

**Second body: perception is re-keyed, the robot factory is not.** Minecraft already satisfies the
perception abstraction. So the perception fabric, perception-pipeline-placement and modality-resolution
plans now revive on capability triggers: the fabric when GL3's registry+provenance stage ships AND a
1.4 rung needs cross-modal binding; placement when that stage ships AND a stage is placed across a
wire; modality resolution when that stage ships. [deferred/second_body_staging.md](deferred/second_body_staging.md)
Stage B (the robot factory), the orient line and the microduck keep the physical-robot trigger of owner
decision (1).

**Rules the line carries into this roadmap:**
- Body world first. The word world comes later, as the innate-prior tier, after the orchestrator
  decomposition.
- `src/` waits for the decomposition fence (§Groundwork; it lifts when 1.3.6's decomposition slices land — the
  point at which T0 can pass), except GL2a and GL4 S1, inside an
  exact exempt file set (Groundwork item 6).
- Every automatic behaviour declares its tier. The word embedding is an innate prior; the consequence
  predictor is learned. New invariants enter as `[engineering]`.
- No grounding flag is set in an E1–E3 arm unless that arm declares it (M10, amended 2026-10-07).
- Each grounding rig need is its own Track C slot (§Groundwork, Track C note).
- New mechanization rows: M39 (every percept enters the EC through the relay), M40 (afferent tracks
  are never OS threads) and M41 (forward-model training data carries provenance and the narrated
  discount), in [outstanding.md](outstanding.md).
- Narrator-written consequences are `narrated`, never `experienced`, and are used at a declared
  discount (owner decision G6). Harness writes to a drive are `apparatus`: recorded, never trained on,
  never credited (owner decision G16, 2026-10-09; under TR20, G24, the credit half acts only once
  GL3.B1's credit flag flips, and until then every writer credits as today).

**Blast radius, in short** (the full walk is in grounding.md):
- **No earned row fires** for GL0, or for GL4 S0–S2 while it has no consumer.
- **GL2a** is not a no-op for the ledger: it adds `EncodingSignals.extra["interoception"]` to every loop
  capture, which `EncodingSignals.to_dict` persists, so T1-16's "memory record shape" fires by wording
  (a structural walk that also covers the substring recall path, #1189), as does GL4 S1's
  `extra["context"]`.
- **GL2b** fires T1-6 (functionally), T1-9/T1-10 only if a shared infant body changes, the wording of
  T1-13's drive floor, and T3-9; its cause-keyed rows are a live LLM-path change (they reach the
  ThoughtGate and enrichment through `learned_aversions`) and fire T1-14's bundle-scrub wording.
- **GL2c** fires T1-11, T1-12, T1-13 (its #888 discharge lapses), T1-14 and T1-15 under any routing,
  which means a batched live re-run of Exp 60/61/62 plus the T1-11 and T1-12 arguments or re-runs
  (owner decision G7).
- **GL3.B1, the registry+provenance stage**: whether a byte-identity-proven registry fires T1-6, T1-10,
  T1-11, T1-12, T1-13, T1-14 and T1-15 by wording is an **owner decision at that stage's start**; the
  strict-default recommendation is that they fire, the offline guards re-run, and rig re-runs take a
  committed machine-readable exception.
- **GL6** fires T1-3, T1-7 and T1-10 through T1-15.

## JEPA — re-pointed 2026-09-18, reversed 2026-10-07

Until 2026-10-07 this section read "re-pointed, not revived" (owner decision (3), 2026-09-18). The owner
reversed it (DECISIONS.md 2026-10-07). The *predictive* idea now enters as
[latent_forward_model.md](latent_forward_model.md), the grounding line's GL4, and it inherits
[deferred/jepa_cross_modal_alignment.md](deferred/jepa_cross_modal_alignment.md)'s four rules:
- no pretrained cross-modal weights;
- the contamination guard is a CI test;
- opt-in;
- the existing encoders are untouched.

It is **not called JEPA** while its target is the fixed autonomic code, because that is supervised
regression in a JEPA shape. The name waits until the target is a learned embedding of a rich percept.

The **projection** plan (384 ↔ 768 alignment) is subsumed for 1.4 and not revived; its banner says so.

There are three paired-data audits, and none substitutes for another:
- **The survival-world audit** (a sensor vector + a language percept per tick) is still a DIFFERENT
  audit from that file's Stage 0, and does not satisfy it.
- **latent_forward_model.md's S0b** is a third audit, over (context, consequence) pairs, with its own
  pairing rule.

## Pressure — the instinct, its measured limits, and the corrected criterion

Exp 62 v1 → v2 measured the `pressure` SENSOR at 0.037 gain weight (moves every cross-pool cosine by
< 0.001; as a shared component it can only raise cross-pool similarity; at full weight it sharpens
pool 1's own shore/water separation, a within-pool gain) and deferred the DRIVE version with a
sharpened bar (Minecraft deals no pressure cost — D1's pain half; `drive:pressure` is outside the
Wire-4 allowlist; air hunger, not baroreception, drives surfacing — `oxygen` already senses it).

**v1 of this roadmap inverted the criterion.** It said E1 would build pressure if it separated the
depths. For the conflict to be interpretable the depths must stay ONE cluster: a sensor that splits
them makes the fear MISS across depths and turns any depth effect into a cache-miss artifact. On the
shipped roster the depths already stay one cluster (`y_altitude` is 0.02–0.07 of its range over
3–9 blocks, gain weight 0.09; Exp 62 measured 0.92–1.00), which is what E1 needs. **So: no pressure
sensor in E1; a depth-splitter is a Phase 5 keying question.** The one door left: the graded predictor
needs a graded pre-pain input, and pressure/depth (remaining ascent) is a candidate beside the raw
`oxygen` level — recorded as an input CANDIDATE for that plan, entering only through it, with the
replay as its evidence.

## Bodies: a variant, never the shipped one — and what that does and does not shield

The classroom uses `extends: bodies/minecraft_player` (deep-merge; tested; five bodies use it). This
shields the `minecraft_player` sensor-range and body-change triggers, so the shipped body's rows keep
their status (EARNED when written; Exp 60/61/62 are PARTIAL, floor matched, since 2026-10-14/15). It does NOT shield: the bridge protocol change (item 4 — fires Exp 56/60/61); the
recommend-event field (1a — fires Exp 56's `recommend_action` letter; discharged by the byte-identical
guard); any credit-path write (1b, Phase 5 — fires Exp 56/61 and R3's §Outcome clause); the campaign
core (a HARNESS change — fires R3's clause; discharged by the acceptance test); the minor-version
heartbeat (every Tier-1 row); any substrate rule (Exp 53b/56/60 + retrosplenial §5). The variant also
**renames every tool signature** (`{body}_{affordance}`): the fear carries (cluster-keyed) but biases
do not, and bundle ingest across bodies refuses at gate 7 — so arm D-style receivers are shipped-body
only unless the prereg says otherwise. **Before E1: re-run the R3 gauntlet on the variant for arms A
and C only (one cell, ≈ 1 h) and freeze THOSE as the variant baseline** — the shipped baseline's
3.18 s contains a 0.77 s tie-break that a changed option set moves by a whole tick without any
mechanism changing.

## Release thresholds — what 1.4.0 must contain (set); T5/T6 conditional

Definitions, so a threshold cannot be met by an absent check: a **recorded outcome** = a prereg
frozen on main before the first data timestamp, a merge-committed data PR at one hash, a report
COMPLETE (or amendments folded and floor-reviewed, as R3's were), and a §Outcome that leads with the
frozen status verbatim; **EARNED** per rung = every frozen gate of that rung's prereg PASS.

- **T0 — the decomposition fence is closed, mechanically (owner decision 2026-10-15).** 1.3.2 ships without
  the rest of the `agent_loop`/orchestrator decomposition, and **1.4.0 is gated on
  [`scripts/release_gates.json`](../../scripts/release_gates.json)**. `scripts/lint_release_gates.py` (CI
  lint job, plus its runtime twin in unit-tests) fails every version >= 1.4.0, pre-releases included, until
  three things hold. First, `start_simulation_mode`, `run_agentic_loop` and `execute_and_learn` are each at most
  1,000 lines, and so is everything split or moved out of them and every def in their three files (item
  `1323.functions-1000`; owner decision 2026-10-16, #1323, which retired the earlier 200-line bound; 200 or ~500 is
  reassessed for 1.5 at the 1.4 release; the function-length pins stay, so none may grow). That reassessment
  names `agent_loop.py::_run_agentic_loop_body`, the whole former loop body that #1507 split out of
  `run_agentic_loop` (2026-10-27; pinned at 2,411 then, 2,349 on 2026-10-29). It is not in the debt snapshot and
  has no `accepted_new_debt` record, by owner decision 2026-10-29: it stays unaccepted so the gate keeps pressing on
  the decomposition. So 1.4.0 ships only once it is under the 200-line pin threshold or accepted then. Accepted or
  not, the 1.5 bound is set on it at the 1.4 release (register row O21). *(Superseded 2026-11-22, owner decision
  release_1_3_5.md D10: the body gets an `accepted_new_debt` record whose `reason` names 1.5 as the repaying
  release, landed on `main` in its own PR before the 1.4.0 bump PR. That replaces the 2026-10-29 "left unaccepted"
  decision. It does not lift `1323.functions-1000`: the body is still held to 1,000 lines through `split_from`.)* Second, the five
  orchestrator characterization arms (`persistent_agent`, `imagination`, `new_goal`, `stall`, `generative`) are
  complete: in the golden, with direct-assertion evidence, their golden case passing. (That they land BEFORE the
  slice that moves their code is enforced by that slice's review and roadmap_1_3_x.md §"Characterization owed",
  not mechanically.) Third, every listed item is satisfied by an evidence test that was once a strict red gate,
  or retired on the record. The original 30 items are #1259, #1262, #1263's six parts (the DefaultNetwork stop, #1260's,
  and the ConceptExtractor worker threads included; one retired 2026-12-10, D8 of the path-to-1.4.0 review), #1264, #1265, #1267, #1123's three parts, #932's resume
  lookup, #1288's four name lists (one retired 2026-12-10, D5), #835, #850, #845 item 1 (retired 2026-12-10, D7 of the path-to-1.4.0 review), #965, and #863's 7 DROP-class sites: the four innermost
  loop_perception wraps of #863's own close condition, and three orchestrator SEM_TRACE wraps that widen #863
  beyond its own scan (which excluded `simulation/`) by owner decision 2026-10-15, classified by its 2026-09-24
  DROP/KEEP rule. Two more items were added later the same day (owner decision 2026-10-15), bringing the total to
  32 (#1323 added `1323.functions-1000` on 2026-10-16, so 33; 32 open as of 2026-10-18). They carry #1281's remainder after PR #1299 fixed its root cause and #1281 closed. `1305.owned-rng` (seeded
  reproducibility, #1305): no module under `default_network/`, `attention/` or `spatial/`, nor
  `decisions/significance.py`, draws from a process-global generator (the stdlib `random` module's functions, or
  numpy's legacy `np.random.*` functions). Each draws from an owned generator whose seed derives from the one
  `seed_all` last set (`get_global_seed`). `1263.thread-guard` (#1263's leaks): a conftest guard fails any
  fast-suite test that leaves behind a loop thread it started (the `*_run_loop`, `*_writer_loop` and
  `*_worker_loop` targets and the `memctx_*` pool workers that the item names), and its allowlist is empty. Below 1.4.0 the lint prints the outstanding counts on every run. The diff
  that bumps to 1.4.0 may not touch the gate file. **Once 1.4.0 is released** (a released `## [1.4.0]` CHANGELOG
  header and pyproject version at the diff's base), the gate closes: its item, arm, function and new-debt rules only print, and its
  shape and history rules stay enforced. Residuals that only review can catch: mechanization backlog M56
  ([outstanding.md](outstanding.md)).
- **T1 — E1's instrument shipped and proven.** Items 1a, 2 (all five acceptance checks), 4 (the
  gated apparatus record of measured primitives) merged with their offline runs; the R3 A+C variant
  baseline frozen; the nine pilot rows committed.
- **T2 — Exp 62 has a recorded outcome** (its slot is 1.3.x; gating 1.4.0 on it is a sequencing
  choice).
- **T3 — E1 has a recorded outcome** with the argmax and hunger-state replays committed beside it.
- **T4 — ledger WALKED, not merely clean.** The release PR carries a trigger-walk table: every
  Tier-1 row holding a positive or PARTIAL status (written as "EARNED" in 2026-09; since B1 only T1-16 was, and it was STALE from 2026-10-25 until Exp 63c restored it, EARNED 2026-11-13 (narrow), an owner reading of BF2, DECISIONS.md 2026-11-16 BF2-R1, so
  the walk covers EARNED, RE-VALIDATED, MAINTAINED and PARTIAL rows; owner decision 2026-10-17, the strict option:
  a PARTIAL claim is narrow but a 1.4 change can still break it) × every 1.4 `src/`, bridge and harness change (the recommend-event field; the
  primitive verbs; the campaign core against R3's clause; any credit path or substrate rule that
  entered), each cell FIRED / NOT FIRED, each FIRED cell re-run or discharged with a dated annotation
  on the row; the minor-version heartbeat walk executed and dated; no `Stale` or `Broken` token (T1-2 is resolved by
  B4, not by an exception, owner decision 2026-10-16). **The
  Exp 56 re-baseline on 1.20.4 is a 1.3.0 debt** (never run; Exp 61 reused the fabric without it):
  done before 1.3.0, or the row carries the dated scope annotation "1.16.5-pinned; the fabric was
  reused on 1.20.4 by Exp 61 — recorded, not re-earned" and 1.4.0 inherits nothing unstated.
- **T4a — consumerless mechanisms walked.** Every mechanism that shipped wired but with no consumer
  and a stated consumer trigger either has had its trigger fire (and a consumer entered through its
  own review) or is marked `Dormant since <date>` in its docstring, with the dormancy noted in the
  release PR. Today that is one entry: memory 2S-d's situation recall
  ([memory_2s_d_situation_cue.md](memory_2s_d_situation_cue.md) §When the recall gets a consumer).
- **T5 (conditional) — E2.** Ships in 1.4.0 only if its Phase 5 relief store entered through its own
  review AND its outcome is recorded by the time T1–T4 hold; else 1.4.x, and the CHANGELOG headline
  says so. Its instrument (1b, 3, 5) enters with it, not with T1.
- **T6 (conditional) — E3.** Same rule; a recorded failure ships as a failure; an unrun E3 is neither
  claimed nor a failure.
- **T7 — engram integrity** ([engram_formation.md](engram_formation.md) E1–E4). #908, #909 and #910
  closed; #911 closed with its committed offline measurement (plus a design entry in the plan if it
  measured a collapse); the release PR re-verifies the "Changes behaviour" column of
  [../wiring/engram-formation.md](../wiring/engram-formation.md) §1 by caller grep. Engineering only —
  no behavioural claim, and no earned row's trigger fires.
- **T8 — grounding truth and contracts** ([grounding.md](grounding.md), owner decision G1, 2026-10-07).
  Engineering only, modelled on T7. It requires three things:
  - **(a) GL0 merged:** the state page [../wiring/body-and-word-worlds.md](../wiring/body-and-word-worlds.md),
    the claim corrections, and the honest #1120 test fix. That fix flips the two original strict red
    gates for the cause #1120 names, and keeps the new strict red gates (pinning the defects it found)
    that its owner decisions retain. GL0 also files the timing defects L1, L2, L5 and L7 as defect
    issues (owner decision G8).
  - **(b) The plans reviewed:** grounding.md (the umbrella's own review included) and its three
    sub-plans have each been through the
    four-lens design review with no unfolded DO-NOT-BUILD, and through the three-lens review every
    sub-plan gets. (The umbrella and `autonomic_layer.md` had theirs 2026-10-09. The remaining two,
    [thalamic_relay.md](thalamic_relay.md) and [latent_forward_model.md](latent_forward_model.md), went to
    Session E, paper only (owner decision 2026-10-18), and are **DONE 2026-10-24**: 12 and 10
    DO-NOT-BUILDs, all folded under owner decisions G21–G27 (DECISIONS.md 2026-10-24;
    [grounding.md](grounding.md) §T8 (b) detail); follow-ups #1449 and #1450.)
  - **(c) Dormancy and re-points done**, for the markers the line owns:
    - `Hippocampus.retrieve_cross_modal` is marked Dormant;
    - `episode.py::apply_hebbian_on_close`, bugs-ledger D6 and ledger T3-7 are re-pointed from "the 1.3
      fabric stage" to the grounding line's binding stage;
    - T3-4 (`anticipatory_pre_activate`) is re-pointed to latent_forward_model.md S0a.

  Any grounding `src/` stage that ships before the cut (GL2a, GL4 S1, GL3.B1, the registry+provenance stage)
  is walked under T4. If it has no
  consumer, it is handled under T4a. T8 carries no behavioural claim, and no earned row's trigger fires.
- **T9 (conditional) — the first grounding claim** (GL5; GL6 only if GL5 earns). **Reworded 2026-10-24
  (owner decision G27):** the consequence representation carries learned value between items that share
  consequences where names differ, **measured as learner state, with no claim about choice**; an
  acquired-distinctiveness arm carries "blocks it where names collide". It is tested by an
  acquired-equivalence design (owner decision G13, 2026-10-09; the mediating path and gate amended by
  G21): items whose sensed readings and consequences disagree, experience of each item required, value
  carried through consequence nodes formed from experienced outcomes and a node-keyed learner. The gate
  (folded by the 2026-10-24 pre-merge review): the representation beats **matched-class floors that could
  win**, the same learner keyed on identity-similarity nodes and on sensed-reading nodes (G21's strict
  reading; **confirmed by the owner as binding floors of the T9/AE gate now, DECISIONS.md G30,
  2026-10-24; only their margins are set at S5 start**); `tabular_q` and `random` on the same state keys still run as BF2's declared floors, but on a
  learner-state readout they are zero by construction, so beating them alone means nothing. The
  acquired-distinctiveness arm has its **own gate**: value learned on one same-name item must transfer to
  its twin less than each matched-class floor does, within an equivalence bound of the no-revaluation
  control. The predictor beats the per-item twin, `tabular_q` and `random` on untried items. A floor match
  on any gated arm is `PARTIAL (narrow: floor matched)`, stated in advance. The no-learning
  sensed-similarity baseline predicts the wrong sign, so it is reported, not gated. **On EARNED**, which
  ledger row it writes, its tier and whether it supersedes T1-5 are asked at S5 start; the strict default,
  offered first, is a narrow learner-state row (Tier 3, or a `(narrow: learner state)` qualifier): a
  learner-state result does not by itself graduate a `[behavioral]` invariant or supersede T1-5.
  The jet triad is a control for generalisation from sensed features. Same rule as T5/T6:
  it ships in 1.4.0 only if its outcome is recorded by the time T1–T4, T7 and T8 hold, otherwise in
  1.4.x. A recorded null ships as a null; an unrun GL5 is neither claimed nor a failure. **It is never
  co-headlined with E3** (owner). The release name and headline follow the rule below, which reads the
  E-ladder only, and a GL5 result is reported as its own CHANGELOG line. Its prereg gets all four lenses,
  because it is a new claim, and lands on `main` before its first data timestamp.

**Name and headline rule.** The release name is fixed at the transaction from the highest rung with a
recorded EARNED ("Anticipation" only if E3 earns it; "Sequence credit" if E2/E3's credit arm does;
otherwise an instrument name, as 1.1.4 shipped "The world seam" with no claim). The CHANGELOG
headline claims exactly that rung, names the highest rung attempted, and never describes a mechanism
that did not enter.

## Before 1.4 — the 1.3.x hardening line

[roadmap_1_3_x.md](roadmap_1_3_x.md) (drafted 2026-09-19 from the v1.3.0 blind re-score): **1.3.1**
fixes the defects that card found and ships the enforcement each one needs — a gating lane that
installs the console + crypto extras (today NO lane runs the signed-bundle or console tests, the
path both the 1.2 and 1.3 headlines travel), the nightly model-cache lane green, the
prereg-before-data lint extended to cover 1.3's own experiments, `export_memories()` which always
reports 0, and the function-length + mypy ratchets. **1.3.2** is the `agent_loop` decomposition with
behaviour-preservation gates and the Exp 60/61 re-run triggers discharged. Both are infrastructure
only, no behavioural claim.

*As shipped (1.3.2, 2026-10-16):* the `agent_loop` decomposition through slice 5 (`agent_loop.py` 5,543 → 3,363
lines), plus the ratchets, the evidence gate and the 1.4.0 hard gate (#1300). The orchestrator slices and loop
phase 2 did **not** ship. They are the 1.4.0 gate and are scheduled as 1.3.5 and 1.3.6 (since 2026-11-22, D1: the
orchestrator line and the loop-phase-2 line, each numbered at its cut)
([roadmap_1_3_x.md §Path to 1.4.0](roadmap_1_3_x.md#path-to-140-owner-decision-2026-10-16)).

They come FIRST because Phase 0 below builds its instrument on `agent_loop.py`: decomposing
afterwards means building that instrument twice, and refactoring while a may-fail experiment runs
confounds a null with the refactor (the divergence rule). Exp 62 depends on neither and runs in
parallel.

**Carried into 1.4 from the 1.3.2 issue burn-down (2026-09-27):** the in-session approval surface
[#922](https://github.com/dennys246/Maxim/issues/922) and typed grant authority
[#834](https://github.com/dennys246/Maxim/issues/834), designed together in one review, with
[#832](https://github.com/dennys246/Maxim/issues/832) item 2 (gating the internet toggle, with the operator reset that rides with it) waiting on them.
Design work, not hardening; no survival rung depends on them. **They also carry one requirement from #829:**
without a launch grant, a robot started in a passive-class run mode (sleep, train, reflection) cannot
re-exec itself into an active-class one (live, agentic, active), because every runtime request may only
lower capability. That holds until a human can grant the raise in session. Today the workaround is
launching with `--operational-mode active`. The #922/#834 design must say whether a wake can carry a
standing, typed grant, and who may issue it.

## Groundwork in parallel with 1.3.2 (owner decision 2026-09-27)

1.3.2 grew (roadmap_1_3_x.md): two decompositions and the engram-integrity items. The 1.4 lines do
**not** move their code into it — each one reads or writes the selection code 1.3.2 is splitting
(social referencing: "no src before 1.3.2"; grounded word binding: "L1 adds a modality to the loop
1.3.2 is decomposing"), and a may-fail result measured on a loop mid-refactor cannot tell a null from
the refactor (the divergence rule). What runs now is everything that needs **no loop code**, so each
line reaches "ready to build" the day the fence lifts. *(2026-10-18: 1.3.2 shipped 2026-10-16 without the remaining
slices, so this groundwork continues in parallel with 1.3.3–1.3.6; the fence lifts when 1.3.6's decomposition slices
land — the point at which T0 can pass.)*

**The boundary:** paper (preregs, design reviews), offline measurements and non-loop plumbing only.
Nothing under `runtime/agent_loop.py`, `decisions/nac.py`'s selection path or `simulation/orchestrator.py`
until the decomposition slices touching it have landed. The fence lifts when 1.3.6's decomposition slices land — the
point at which T0 can pass (owner decision 2026-10-18; T0 in §Release thresholds, `scripts/release_gates.json`). The
slices did not all land in 1.3.2; they continue in 1.3.5 and 1.3.6 (since 2026-11-22, D1: the orchestrator line and
the loop-phase-2 line, each numbered at its cut).

**Dev-box groundwork (Track B), in order of value:**
1. **Exp 62's different-reader pass** — cheap, and it turns a ledger row (EARNED then; PARTIAL, floor matched, since 2026-10-15) into a result 1.4 may
   claim (it is not a 1.3.1 claim until this is recorded).
2. **The grounded-language L0 offline gate** ([deferred/grounded_word_binding.md](deferred/grounded_word_binding.md)):
   frozen 2026-09-24, offline, no rig — blind-authored phrasings of five situations through Maxim's own EC
   at the pinned 0.44, purity ≥ 0.9 and leave-one-out accuracy ≥ 0.8 against a word-overlap baseline. A
   pass re-enters the line with a four-lens design review, ready to build after 1.3.2; a fail archives it
   with the measurement. Either way it is learned before any effort is spent.
   *(2026-10-07, owner decision G5: L0 now runs as grounding GL1's innate-prior measurement, and its
   "pass → candidate 1.5 headline" consequence is RETIRED. A pass informs
   [latent_forward_model.md](latent_forward_model.md)'s word head instead of re-entering the line on
   its own; see the [deferred/grounded_word_binding.md](deferred/grounded_word_binding.md) banner.)*
3. **Social referencing's prerequisites** ([social_referencing.md](social_referencing.md)): the remaining
   [public_oasis.md](public_oasis.md) Phase 0 items it depends on, and the four-lens design review of its
   Exp C prereg (paper; its src waits for the fence to lift, when 1.3.6's decomposition slices land, and its rig
   time for E3).
4. **E1's prereg drafted and design-reviewed** (four lenses) so it can freeze as soon as Phase 0's E1 part
   exists — paper now, freeze later.
5. **The coding world's paper and offline half** ([coding_world.md](coding_world.md) C0, behind its own
   flat prereg on main): three committed offline replays — does a second player (`nearest_player_dist`) enter Exp 60's water key at 0.85
   (cosine and a fresh-EC replay under both first-exposure orders); the tamper break point of the shipped
   ingest clamp as a pure `recommend_action` replay over donor-bundle pressure; do a draft `code_sandbox`
   world roster's situations separate — and the line's four-lens design review. None touches loop code;
   none needs the rig.
6. **The grounding line's paper and offline stages** ([grounding.md](grounding.md); owner decision G1,
   2026-10-07):
   - GL0's truth PR and the honest #1120 test fix;
   - GL1's four plans and their four-lens reviews, the L0 gate (item 2) and the name-vs-consequence
     census;
   - GL3.B0, the relay's census and red gates (tests only, inside the fence);
   - GL4 S0a (audit; it **is** Phase 5's mandated audit, G18) and the paper. GL4 S0b needs a fresh
     capture (a sim run). GL4 S1 waits for GL2a (exempt set below) and for the post-fence resume stage
     that builds the event id and its cross-session resume (G15, G17), so it lands after the fence and
     its exemption is moot; GL4 S3 and S4 are `src/` and wait for the fence; GL4 S2 is offline
     (`scripts/`).

   GL2a may also land now, and GL4 S1 after it and the resume stage (owner decisions G1, G15, G17). The
   exempt file set, exactly: GL2a
   edits `embodiment/body.py`, `embodiment/sem.py`,
   `runtime/executor.py` (`Executor._run_started` and `Executor._stamp_invocation`, G14),
   `tools/base.py::ToolOutput` and
   `runtime/bio_integration.py` (the leaf `embodiment/event_id.py` left the set by G17); GL4 S1 edits `embodiment/tool_bridge.py` (the `ActionContext` assembly and the observe call), `embodiment/cerebellum.py` (payload `"1.2"`, the new payload key, `import_state` refusing newer versions), `runtime/executor.py` (`Executor._stamp_invocation` only), `runtime/bio_integration.py` (`EncodingSignals.extra["context"]` at the loop capture) and the new leaf `embodiment/action_context.py` (the `ActionContext` type). Every other grounding `src/` change waits for the
   decomposition slices.

7. **The experience stream** (added 2026-10-28, from Session R of 1.3.4; owner direction): memory that listens to the
   stream of what Maxim hears and does, instead of being polled at fixed loop stages. That is the structural cause
   behind 1.3.4's recall defects, where a user's words were never memorized in Talk. DRAFT v1 is on branch
   `docs/plan-experience-stream` (c41b7a23). It owes a rebase onto `main`, then its four-lens design review
   (paper). Its `src/` waits for the fence, because it moves capture out of the loop stages A is decomposing.

**Rig order (Track C)** — one rig, one operator; no live run on code that is still moving:
1. ~~the complete Exp 10 re-run~~: superseded. T1-1 is SUPERSEDED by T1-16 (Exp 63, EARNED 2026-10-04).
2. ~~the live Exp 60 re-run~~: done 2026-10-12 (T1-13 MAINTAINED), then measured against its floor by B1
   (2026-10-14, PARTIAL);
2a. **T1-16's re-run (#1476)**, after its judge is rebuilt for the 1.3.4 ranker and cue path. T1-16 was STALE
   from 2026-10-25, and 1.3.4 made no cross-session recall claim until a stamped re-run landed. It is a pure re-run
   (no design review), on a box with no leader beside it. *Update 2026-11-16: done. Exp 63b read NOT SHOWN, and Exp 63c
   PASSED its own frozen prereg: T1-16 EARNED 2026-11-13 (narrow) on Exp 63c, an owner reading of BF2 (DECISIONS.md
   2026-11-16, BF2-R1); its floor is owed at B3.*
2b. **B4, T1-2's re-fire (L8's dose-response design)**, after 1.3.5 and 1.3.6 (since 2026-11-22: the orchestrator and loop-phase-2 lines) unblock B2 and B3 (#1352, #1353), and before 1.4.0
   (owner decision 2026-10-16);
3. 1.4's campaigns, starting with the schedule below;
4. after E3's campaign has run or its disposition is recorded, the parallel lines' rig work, one at a
   time: social referencing's Exp C, then the coding world's Exp W Stage 2 (only if its offline replay
   found a non-trivial region).

*Grounding line (2026-10-07):* each rig need is its own slot, never stacked on another run.
- **GL2c's batched live re-run of Exp 60/61/62** (+ the T1-11 and T1-12 arguments or re-runs): one slot, after
  item 2 and between E-rung campaigns, never during one.
- **GL3.B4 (nociceptive-fast preemption)** runs only as a declared arm inside the rung that names it;
  GL3.B3, the first track slice, is a flag-off fan-out and needs no rig slot.
- **GL6's re-runs:** after E3.
- **GL2b's Exp 42 re-run** is a sim, not the rig.

## Schedule that keeps the rig busy (scope lens SF-8)

```
dev box                                        rig (big-mac-mini)
─────────────────────────────────────────────  ──────────────────────────────────────────
Exp 62 two-pool plumbing PR (two-lens)     →   Exp 62 live pre-check (4 rows)
Exp 62 harness PR on WaterTrial            →   Exp 62 dry run → FREEZE → campaign (≈ 2 h)
Phase 0 1a (per-need field + counterfactual)   [idle only during review rounds]
Phase 0 2 (campaign core; exp62_run first) →   pilot rows 1–9 on the built column (≈ 2 h)
Phase 0 4 (primitive verbs)                →   primitives live-measured (gated record)
credit_on_progress audit; argmax + hunger  →   R3 A+C on the variant (one cell, ≈ 1 h)
  replays (committed)                          Exp 56 re-baseline (≈ 51 min) if T4 chooses DONE
E1 prereg → four-lens → freeze             →   E1 pilot → campaign
```

*After B1 (2026-10-15):* draft E1's prereg BESIDE Phase 0 item 1a, not after item 4, so its four-lens review shapes
the instrument. It declares `tabular_q`, `random` and the mechanism twin (TD state value + the same prior) as run
arms, and carries an offline toy-model check, like B1's `learner_sim.py`, that a reasonable floor CAN lose on E1's
contingency ([baseline_floors.md](baseline_floors.md) §Why; [lessons](../lessons/baseline-floors-b1.md)).

*Reconciled 2026-10-16:* the diagram above predates T0 and B1. Its Exp 62 rows are done. Phase 0 item 1a's code
lives in `NAc.recommend_action`, behind the fence until 1.3.6, so drafting E1's prereg "beside item 1a" means paper
beside paper until then. That prereg starts from the owner's redesign decision (§Phase 2). The rig's next slots are
B4 (before 1.4.0) and then E1, not the order drawn above.

## Parallel lines — outside the ladder, with their own entry conditions

None is a rung; none may silently power E1–E3. A line touching a survival rung enters as a
declared arm or not at all (1.3's D1 posture, applied to research lines).

- **Intrinsic motivation** (`archive/roadmap_1_3.md` Phase 6): `success × novelty` vs learning-progress, with
  the mining classroom as its testbed. Unscheduled.
- **Grounded language + the cross-modal projection** ([grounded_language_acquisition.md](grounded_language_acquisition.md),
  revived 2026-09-19 as a parallel line; [deferred/jepa_cross_modal_alignment.md](deferred/jepa_cross_modal_alignment.md)
  revives with it). **Entry condition: the paired-data audit** — ~50 lines over committed
  survival-world runs, counting (sensor vector, text percept) pairs per situation, how many distinct
  texts there are, and how many are TEMPLATED game strings rather than language. The survival world
  supplies on every tick what the cradle never did: a sensor vector and a text percept of the same
  moment. The audit commits to nothing and is the honest test of whether the pairing is language or
  labels. It passes → both plans revive together behind a prereg and a four-lens review. It fails →
  both go to `archive/` with the measurement recorded.
  **Why parallel and not a rung:** 1.4's ladder already carries a may-fail headline (E3) and an
  instrument rebuild; a second research line inside it would make a null in either unreadable.
  *(2026-09-21: audit ran; disposition REDESIGN THE SOURCE; exploratory re-audit #810.)*
  *(2026-09-24: its concrete path, [deferred/grounded_word_binding.md](deferred/grounded_word_binding.md), is DEFERRED behind a frozen offline gate — do blind-authored phrasings of five situations cluster by situation? Pass → a candidate 1.5 headline; fail → archive. Language stays off this ladder.)*
  *(2026-10-07: SUBSUMED for grounding by [grounding.md](grounding.md) (owner decision G5), which sits in §Phase 5's slots
  rather than here; this entry stays as the record of the 2026-09-19 line. Language still stays off the
  E-ladder: the word side is the innate-prior tier, after the orchestrator decomposition.)*
- **Memory strength and forgetting** ([memory_strength_and_forgetting.md](memory_strength_and_forgetting.md),
  opened 2026-09-21): a hippocampal forgetting model — storage strength from existing signals
  (salience, novelty, RPE, pain, relevance-gated drive pressure, relief, failure; noisy-OR over
  baseline deviations), retrievability on an experience
  clock, honest activation, sleep with floors, a byte budget in `maxim config`. **Entry condition:
  its Phase 0** (input-integrity defects #813–#817). Opt-in,
  defaults pinned — the survival harnesses already run `sleep()`, so every sleep change is behind
  the strategy selection and in their fingerprints; fear and cluster-bias decay out of round one. **Ties to the theme:** its
  retroactive tagging is the same look-back as R4's delayed credit and the language line's binding —
  **Decided 2026-09-24 by R4's look-back review ([lookback_primitive.md](lookback_primitive.md)): no new
  store** — tagging looks back over the Hippocampus record (enqueue-time experience µs at every capture
  door); `PerceptTraceBuffer` is Dormant.
- **Engram integrity** ([engram_formation.md](engram_formation.md), opened 2026-09-25; state tracked
  in [../wiring/engram-formation.md](../wiring/engram-formation.md)). A code audit of how every
  engram family forms found the situation engram (EC sensor cluster + NAc fear/want) is the only one
  that reaches behaviour without the LLM; episodic/semantic traces reach it only as prompt text, and
  motor engrams have no production caller. **Four engineering items gate 1.4.0 (T7)**: the Cerebellum
  was never saved ([#908](https://github.com/dennys246/Maxim/issues/908), fixed by PR #1106, closed 2026-10-05; it
  now saves to `<home>/cerebellum.json` at session end), the motor-engram docs
  overclaim and its read side is undeclared-dormant ([#909](https://github.com/dennys246/Maxim/issues/909)),
  the unreachable `[DANGEROUS]` annotation is removed ([#910](https://github.com/dennys246/Maxim/issues/910), 2026-10-04),
  and reward widening is text-only with an unmeasured drift hazard
  ([#911](https://github.com/dennys246/Maxim/issues/911) — an offline measurement, not a fix). *(All four closed by
  2026-10-05.)* None
  touches a survival rung's path; all run off the rig. **Scheduled into 1.3.2 (2026-09-27).** Its three larger items ride on owners that
  already exist: the daily wrap (#899) on Phase 5 keying, the episodic readout (#848) on the memory
  line's 2S-e, motor engrams on Phase 5's graded-predictor audit.
- **Social referencing** ([social_referencing.md](social_referencing.md), PROPOSED 2026-09-24; split
  from the language line, needs no language): consult a locally held, verified Oasis mirror only when
  the agent is both ignorant and being hurt, holding the answer as advice apart from its own
  experience. **Depends on** [public_oasis.md](public_oasis.md) Phase 0 (scheduled for it); **src after
  the fence lifts** (when 1.3.6's decomposition slices land; it read "after 1.3.2" until 2026-10-18); **rig after E3's campaign**; opt-in and never on in an E1–E3 arm. Its Exp C is a may-fail
  bet of its own, which is why it waits for E3 rather than sharing the release's headline.
- **Coding world** ([coding_world.md](coding_world.md), PROPOSED 2026-09-27; revives
  [deferred/coding_habits_oasis.md](deferred/coding_habits_oasis.md) by owner request, and Exp 55 with it):
  does an aversion learned from pain bind to the **act or to being watched**? First on Exp 60's EARNED (PARTIAL, floor matched, since 2026-10-14)
  fear with a second player as the observer (Exp W, D1-legal, no new mechanism — an offline key-geometry
  replay first, since the key may simply not see the watcher); then in a coding world — a second world on
  the 1.1.4 seam where Maxim applies hand-authored patch variants in a Docker sandbox, pain is measured,
  and oracle labels are harness-only on the 2026-09-12 lane — with a tamper arm (Exp K), then Exp 55's
  transfer. **Front-gate:** `credit_operant_reward` already writes a signed, action-bound value to the
  world cluster; what is missing is a pain producer for it (C3), which §Phase 5's relief-store review only
  reserves a sign for. **Stack Overflow is not grounded text** (no sensor side; no need to pay); its
  advice use and the coding world's language use live in social referencing and grounded word binding.
  **Now:** Groundwork item 5. **Default: no coding-world `src/` before the 1.4.0 cut**, so nothing here
  gates 1.4.0; never active in an E1–E3 arm; rig per Track C item 4. Claims are candidate 1.5 headlines.

- **Coding agent and learned language model** ([coding_agent_learning.md](coding_agent_learning.md),
  PROPOSED 2026-12-19, owner decisions CA1–CA9, CA9 confirmed 2026-12-21; architecture and evolution log:
  [../architecture/language_learning.md](../architecture/language_learning.md)): Maxim as a local coding agent on open-weight models, as the
  environment for three questions: Q1, RL fine-tuning with the NAc as critic against a group-mean baseline and a
  matched critic twin; Q2, memory across sessions on the same repo; Q3, coding_world's Exp K (owned there). **The
  thesis is kept (CA1):** a tuned model is an optional profile, never the system under test in a ledger experiment
  unless its prereg names it, and nothing here moves a ledger row. **Now (CA8):** P0 (local serving, a zero-shot
  sweep with noise floors, the turn log), P2 (a `scripts/` task harness, its own world), P3 (data audit + LoRA SFT)
  and P4a (the NAc critic-readiness design: the NAc as built keys links on exact tool parameters, so it is not yet
  a critic). **P1, the coding mode, is `src/` and waits for the 1.4.0 cut** (coding_world decision 1, CA7). Never
  active in an E1–E3 arm; one claim-bearing experiment at a time (M12); backlog row M112.

- **Baseline floors** ([baseline_floors.md](baseline_floors.md), PROPOSED 2026-10-10; owner decisions
  BF1–BF2): a bare LLM (`bare_llm`), a generic-memory LLM (`llm_notes`) and a non-LLM learner
  (`tabular_q`, `random`) beside every claim, so a result reports its gain over a plain agent on the same
  model, tools and seeds. **Touches the ladder only as declared arms:** under BF2 a new substrate-path
  claim earns only over `tabular_q` and `random`, so E1–E3's preregs declare those two arms at their
  design reviews and each rung's harness builds them. Its first rig work is the Exp 60 floor (B1, no LLM;
  its seam is a design-review decision); the bare loop (B2) waits for the `start_simulation_mode`
  decomposition, so no new LLM-path claim can be EARNED before it. Not Phase 0 item 2 (that item adds no public names) and not a benchmark framework (below).
  *B1 status (2026-10-14): RUN, `FLOOR_MATCHED_Q`.* The hook, the harness, its evidence entry and the BF2 obligation
  lint are merged (#1236, #1238, #1245, #1258); the prereg froze at v5 (#1274) and the apparatus record is #1278.
  Campaign `48ce40118c20`: 40/40 arm-seeds clean; first post placement surfaced FEAR 8/8, Q_EXPLORE 8/8, RANDOM 2/8
  (FEAR > RANDOM p = 0.0035; FEAR > Q_EXPLORE not shown, p = 1.0). Under BF2, T1-13 is now `PARTIAL (narrow: floor
  matched)`, moved in the data PR itself. The open question it leaves for E1–E3: a contingency where the floor can
  lose (delayed credit, transfer across situations), since a one-step learner matches FEAR here.
  *T1-14 / T1-15 (owner, 2026-10-15):* `PARTIAL (narrow: floor matched, analytical)` and `PARTIAL (rung A: floor matched,
  analytical)`, argued after B1 without
  a rig run (baseline_floors.md §Why). For E1–E3 this obliges the mechanism twin (TD state value + the same prior)
  as a RUN arm and a contingency a reasonable floor can lose; both go to E1's four-lens design review.
  *B4 is T1-2's owed re-fire (owner, 2026-10-14):* L8's dose-response design, homed here. 1.3.2 released
  without it under the committed exception `release-1.3.2-T1-2`, and T1-2 stays STALE until B4's run lands.

- **The embeddable agent** ([embeddable_agent.md](embeddable_agent.md), PROPOSED 2026-12-19; owner ruling that day,
  route (b); owner: the embeddable-agent lane). Overdrive candidate A4: an agent a host builds, steps and saves, with
  no loop, thread, clock, model or tool of its own. Engineering only, never a rung; it adds no 1.4.0 gate item and
  holds no cut.
  - **Can land by the 1.4.0 cut:**
    - EA-2a, the prefetch root fix (1.3.7, no dependency).
    - EA-3, no extractor thread through any lifecycle call (1.3.8).
    - EA-1, with EA-2 and EA-4 alongside it (1.3.8–1.3.9; likely, not certain; EA-1 alone is about 300–500 `src/`
      lines). Together they give a sealed constructor in `agent_factory.py` whose environment and config reads become
      values, on one host time source, with a load-time import ban, a `sys.modules` test and a read tripwire. It
      writes only under the host's home if the owner rules the plan's Q7 yes; otherwise that waits for #984.
  - **Cannot land by the cut:**
    - **bit-identical stores.** The capture stamp is A-post's and NAc's stamps are #1361 S3b's. The id source is
      EA-5, which under D-WC1 comes after the cut unless the owner rules otherwise (its Q2).
    - **EA-6 `step`.** It waits for #1361 S3a, S3b and S4, which are still unscheduled.
    - **The embedded `settle`.** It waits for #1150 and an A6 design pass.
    - **The stepped `think` (B1).** It is hybrid-family, so M89 keeps its `src/` after the cut on the 1.5 line,
      which is undated. May 2027 is the earliest start.
  - **What can move earlier from the stepped think:** only paper. That means the census of think-path writes (1.3.9
    window) and B1's design pass. So Overdrive's first real NPC cannot run before 1.4.0.

- **A cancel the SDK backends honour on time** (#2016, follow-up to #1902, from Overdrive's evidence; reproduced at
  `f5c40b379` on 2026-12-19). The transport raises the cancel within 0.25 s, but
  `_OpenAIBackend` returns 1.2–1.6 s after it and `_AnthropicBackend` 5.5–5.7 s after it. Each SDK retries the cancel as
  a timeout behind its default `max_retries`, and the Anthropic retry loop has no `is_cancelled()` check or
  cancel-aware wait. The fix is about 30–50 `src/` lines in one PR, with a loopback guard test through
  `complete_with_usage` for both backends. **Target 1.3.7, 1.3.8 at the latest.** It adds no gate item. Whether a
  cancelled call should stop returning the empty dispatch-failure shape is a separate owner decision (Overdrive
  OD-I9), outside this fix.

- **Typed failures from the cloud backends** (#2017, Overdrive OD-I9; owner direction 2026-12-19; approach note v3.1
  [typed_failures_2017.md](typed_failures_2017.md), design pass, three-lens round on v2 and delta round on v3 folded,
  owner decisions Q1–Q4 on 2026-12-26; review rounds complete). The OpenAI and Anthropic backends raise the `BackendError` hierarchy,
  including a new `BackendAbandoned` for a cancelled or shut-down call, instead of `LLMResponse(content="")`. The
  router keeps `("", None)` for every existing caller and records the typed outcome in an opt-in context sink,
  `call_accounting.record_call_outcomes()`. It replaces the cloud exception in `llm_path_fast_failover.md` through a
  DECISIONS.md entry, and it covers OD-I9's retry budgets (the SDK stays at `max_retries=0`; a per-provider
  `gateway_max_retries` key). Two cost defects the pass found (#2052, the Path B→C fall-through; #2053, Anthropic
  token counts and prices) ship apart, in a small fix PR for the early 1.3.7 cut. **v3.1, two PRs (owner OK 2026-12-26):
  PR A (the router, the peer side, the sink) after the #2052/#2053 PR, in 1.3.8; PR B (the cloud classifier and
  both cloud backends) after #2016 and #2040, in 1.3.8 if #2040 merges by 2027-01-05, else 1.3.9.** It adds no gate
  item.

- **An `httpx2` client for the SDK backends** (#2040; approach note v5 [httpx2_port_2040.md](httpx2_port_2040.md),
  design pass, three-lens review and two delta rounds folded, owner decisions D1–D6 on 2026-12-24). `anthropic` 1.0 moved to `httpx2` and refuses
  Maxim's `httpx` client, so #2042 capped the extra at `anthropic<1` (merged 2026-12-24; it ships in the early 1.3.7
  cut from `main`, `release_1_3_7.md`).
  The port builds the address-checked, cancel-aware SDK transport a second time over `httpx2`, with the SDK choosing
  the flavour from its own `DefaultHttpxClient`. It lifts the cap and raises the `openai` floor to 1.17 (in `llm-server` and `llm-openai`). **One PR after
  #2016; `src/` targeted for 1.3.8 (cut 2027-01-15).** It adds no gate item.

## What is NOT in 1.4

- **Shared perception** — deferred on a physical trigger (a second body); Stage A unchanged on
  revival; plan intact. *(2026-10-07: this now covers the robot half only: the hardware factory, the
  microduck and the reflex runtime. The perception half is re-keyed to the grounding line's GL3
  registry+provenance stage (the fabric also needs a 1.4 rung that requires cross-modal binding); see
  §The grounding line.)*
- **The survival reflex tier (1.3 Phase 1b)** — deferred on its trigger, now recorded in
  archive/roadmap_1_3.md: the measured onset-to-death window of a hostile against this loop's ≈ 1 s reaction;
  longer than a second ⇒ never built.
- **Intrinsic motivation (1.3 Phase 6)** — a parallel line, not this ladder (§Phase 5).
- **Hostile classrooms, crafting, farming, shelter** — behind R4's routing audit and E3.
- **Hivemind promotion** — unchanged from 1.2's WRITE-ONLY posture.
- **A benchmark framework.** Phase 0 extracts what three harnesses share and stops. *(2026-10-10: the
  baseline floors line adds arms and provenance fields, not a framework; §Parallel lines.)*
- **Coding-world claims** (Exp W's confirmatory stage, Exp K, Exp 55, external safety suites,
  outreach) — a parallel line whose claims are candidate 1.5 headlines ([coding_world.md](coding_world.md)).
- **The coding-agent line's claims** (Q1's RL comparison, Q2's memory across sessions) and its coding mode —
  a parallel line ([coding_agent_learning.md](coding_agent_learning.md)); tuned models never enter a 1.4 arm.

## Risks, and what each turns into

- **The credit ledger reads +1 everywhere.** The tool-success floor books on every success in
  substrate-primary mode; only `source` discriminates. Mitigation: 1b's event carries `source`, the
  red gate asserts on it, and "credit reached step k" is never read by magnitude.
- **Fixation on the most-executed primitive** (always-succeed tools flood `causal_pos`). Mitigation:
  the `credit_on_progress` audit before E1; the demonstration arm in E3; provenance on every descent.
- **The budget makes E3 impossible rather than hard.** Mitigation: pockets every 2–3 primitives are
  E3's design precondition; the pilot's round-trip table decides depth; the dry-corridor arm
  separates budget from credit.
- **A shortcut that passes while the loop fails:** harness-driven descent (teleport or `call_action`)
  with a real relief at the end. Rule: every displacement inside a DV window pairs with an executed
  `NAc_RECOMMEND(passed_gate)` → `calls[]` entry, or the row is refused.
- **Divergence.** Two consecutive rungs each surfacing a NEW failure mode ⇒ stop and audit the layer
  beneath (instrument, then bridge).
- **The coding world grows into a second ladder.** At most one claim-bearing experiment in that line is
  active at a time (M12); its `src/` waits for the 1.4.0 cut by default; the divergence rule applies
  line-wide.
- **The grounding line lapses an earned row's discharge and adds a second may-fail line.**
  - GL2c's positive producer makes T1-13's #888 reasoning false and, under any routing, fires T1-11,
    T1-12, T1-14 and T1-15 too (the Minecraft breach latches clear on the earned bodies; on the earned
    campaigns the apparatus makes those crossings, G7 as amended 2026-10-09). Mitigation:
    off by default, the executing survival checks unchanged with it off, `apparatus` crossings
    delivering nothing (G16), the staged-donor refusals restated, and one batched live re-run of Exp
    60/61/62 (+ the T1-11 and T1-12 arguments or re-runs) reporting satiation counts per arm and per
    cause.
  - A GL5 null and an E3 null in one release would each be unreadable. Mitigation: T9 is conditional
    and never co-headlined, and M10 is amended.

## Record edits made with this plan (so the plans audit reads one story)

[README.md](README.md) (1.4 row → this plan; a "deferred on trigger" row for Shared perception;
§Deferred entry with the trigger), [archive/roadmap_1_1_to_1_3.md](archive/roadmap_1_1_to_1_3.md) (both 1.4 rows;
a dated line in the rescope note), [archive/roadmap_1_3.md](archive/roadmap_1_3.md) (Phase 1b deferral + trigger;
Phases 4–5 → here; Phase 6 disposition; §Not in 1.3 → deferred on a physical trigger),
[deferred/second_body_staging.md](deferred/second_body_staging.md) (banner: DEFERRED on a physical trigger, not the 1.4
plan), [deferred/jepa_cross_modal_alignment.md](deferred/jepa_cross_modal_alignment.md) (re-pointed;
the survival-world audit is a different audit), CLAUDE.md §Active initiatives. DECISIONS.md records
owed with the 1.3.0 transaction: (a) the 1.4 re-point + physical-trigger deferral; (b) the
variant-body ledger rule; (c) the release-name-from-highest-EARNED rule.

*2026-09-25 (engram integrity line):* §Parallel lines gains "Engram integrity"; §Release thresholds
gains T7; §Phase 5 keying carries the #899 wrap correction and graded-predictor carries the #908
caveat. Companion edits: [README.md](README.md) (§Active entry),
[../wiring/README.md](../wiring/README.md), [../agents/bio-memory.md](../agents/bio-memory.md)
(`save_cerebellum` invariant marked vacuous pending #908; widening scope pointer),
[../agents/embodiment.md](../agents/embodiment.md) (Cerebellum gotcha).

*2026-09-27 (coding world):* §Parallel lines gains "Coding world"; Groundwork gains item 5 and Track C
item 4; §Phase 5's relief store reserves the opposite sign; §What is NOT in 1.4 and §Risks gain one line
each; the status header marks Exp 55 re-pointed. Companion edits: [coding_world.md](coding_world.md)
(new), [deferred/coding_habits_oasis.md](deferred/coding_habits_oasis.md) (banner: revived),
[deferred/grounded_word_binding.md](deferred/grounded_word_binding.md) (§Alternate source),
[social_referencing.md](social_referencing.md) (§Deferred sources), [README.md](README.md) (§Active entry;
Exp 55 leaves the Shared-perception deferral), [outstanding.md](outstanding.md) (M10–M14), DECISIONS.md
(2026-09-27 record).

*2026-12-19 (coding agent and learned language model):* §Parallel lines gains "Coding agent and learned language
model"; §What is NOT in 1.4 gains one line. Companion edits: [coding_agent_learning.md](coding_agent_learning.md)
(new), [coding_world.md](coding_world.md) (a pointer: the line shares its tasks and oracle, never its world, and no
tuned model enters Exp K), [README.md](README.md) (§Active entry), [outstanding.md](outstanding.md) (M112),
DECISIONS.md (2026-12-19 record), [deferred/three_factor_credit_assignment.md](deferred/three_factor_credit_assignment.md)
(a note under open decision A), ARCHITECTURE.md and [../decisions.md](../decisions.md) (claims the line's audit found
wrong, corrected), and the `run_tests` descriptions (`tools/code_tools.py`, `modes/definitions.py`,
[../user/tools.md](../user/tools.md)), which promised parsed pass/fail counts the tool never returns.

*2026-10-07 (grounding line):*
- **This file:**
  - the status header records the 2026-10-07 decisions;
  - §Phase 5 gains notes on R4, the relief store and the graded predictor (the
    `latent_forward_model.md` pointer is now true);
  - a new §The grounding line;
  - §JEPA is rewritten as a pointer (decision (3) reversed);
  - §Release thresholds gains T8 and T9;
  - Groundwork gains item 6, a note on item 2 and a Track C note;
  - §Parallel lines, §What is NOT in 1.4 and §Risks gain one line each.
- **New:** [grounding.md](grounding.md), [autonomic_layer.md](autonomic_layer.md),
  [thalamic_relay.md](thalamic_relay.md), [latent_forward_model.md](latent_forward_model.md), and
  [../wiring/body-and-word-worlds.md](../wiring/body-and-word-worlds.md).
- **Companion edits:**
  - [README.md](README.md): an §Active subsection, the 1.4 row and §Deferred notes;
  - dated banners on [grounded_language_acquisition.md](grounded_language_acquisition.md),
    [deferred/jepa_cross_modal_alignment.md](deferred/jepa_cross_modal_alignment.md),
    [deferred/grounded_word_binding.md](deferred/grounded_word_binding.md),
    [deferred/cross_modal_perception_fabric.md](deferred/cross_modal_perception_fabric.md),
    [deferred/perception_pipeline_placement.md](deferred/perception_pipeline_placement.md),
    [deferred/modality_resolution_and_alignment.md](deferred/modality_resolution_and_alignment.md),
    [deferred/second_body_staging.md](deferred/second_body_staging.md),
    [deferred/nociception_layer.md](deferred/nociception_layer.md),
    [archive/affordance_concept_transfer.md](archive/affordance_concept_transfer.md),
    [deferred/reflex_layering.md](deferred/reflex_layering.md),
    [deferred/hybrid_substrate_reflex_runtime.md](deferred/hybrid_substrate_reflex_runtime.md) and
    [archive/thalamus_hypothalamus_framing.md](archive/thalamus_hypothalamus_framing.md), plus a dated
    E7 pointer line in [engram_formation.md](engram_formation.md);
  - [outstanding.md](outstanding.md): M39, M40 and M41 added, M10 amended;
  - DECISIONS.md: the 2026-10-07 record.

*2026-10-09 (GL1 design review, owner decisions G9–G16):* §The grounding line's GL2a, GL2c, GL4 and GL5
rows, its rules list and its blast-radius line; T9's design note; Groundwork item 6's exempt set (G14)
and GL4 S1's dependency (G15); the grounding risk line (G7's description corrected, G16). The record is
DECISIONS.md 2026-10-09; the fold is [grounding.md](grounding.md) §GL1.

*2026-10-09 (GL1 code review, owner decisions G17–G20):* GL2a's row and Groundwork item 6 (no event id at
GL2a; the type, sequencer, session-id source and resume land together at the post-fence resume stage,
G17; `embodiment/event_id.py` leaves the exempt set; GL4 S1's exemption is moot); GL4 S0a is Phase 5's
audit (G18); the GL5 claim lives in the cradle (G19); the L0 gate is a measurement only (G20).

*2026-10-24 (T8 (b) design reviews, owner decisions G21–G27):* T8 (b) marked done; §The grounding line's
GL5 row and T9 reworded (G21, G27). The record is DECISIONS.md 2026-10-24; the folds are in
[thalamic_relay.md](thalamic_relay.md) and [latent_forward_model.md](latent_forward_model.md), and the
umbrella's in [grounding.md](grounding.md) §T8 (b) detail. The same day's three-lens pre-merge round
on that fold re-worded both again: matched-class floors gate the AE and AD arms (`tabular_q` and `random`
are zero by construction on the learner-state readout), the AD arm has its own gate, the untried-item arm
also beats `tabular_q` and `random`, and the EARNED row is an S5-start owner decision with a narrow
learner-state row as the strict default. Its delta round (owner decisions G28–G30) confirmed the
matched-class floors as binding floors of T9 now, with only their margins set at S5 start (G30), and
put GL3.B1 in S5's dependencies.

*2026-10-10 (baseline floors):* §Parallel lines gains "Baseline floors"; §What is NOT in 1.4 gains a
dated note on the benchmark-framework line. Companion edits: [README.md](README.md) (§Active entry),
[outstanding.md](outstanding.md) (M46), [behavioral_graduation_candidates.md](behavioral_graduation_candidates.md)
(§Why this is a living gate, the floor rule), DECISIONS.md 2026-10-10 (BF1–BF2).

## Review record (v1 → v2, 2026-09-18)

Five lenses, all reports in [rationale/roadmap-1-4/](rationale/roadmap-1-4/). Cross-confirmed and
folded: E2 has no write channel (bio-faithful, wiring, confounding — three readings of
`record_cluster_fear` / `record_outcome`); no drive selects a primitive toward food and parameterized
verbs are unselectable (all five); the credit read belongs at the write seam with `source` (wiring,
scope); the pain-free budget is 2–3 primitives, first pain 5.15–5.28 s (bio-faithful, environment,
confounding); light is the context wall, not a steering cue, and sneak does not sink (environment);
the hungry state breaks the fear's key, measured (confounding); v1's pressure criterion was inverted
(confounding); Phase 0 built ahead of named gaps and T1 gated a release on instruments with optional
consumers (scope); the Cerebellum and the timed predictor were omitted from the anticipation
front-gate (bio-faithful, scope); Exp 62 should not wait for Phase 0 (scope). **Dismissed, with
reason:** "regen off is a cleaner E1 cost line" (environment NIT) — declined: D5 froze regeneration on
for the whole survival line and the R3 baseline is regen-on; a regen-off cell is a separate,
declared apparatus if a rung ever needs a lethal floor. "Move deferred/second_body_staging.md into deferred/"
(scope SF-7 option) — declined for the link cascade; the banner carries the deferral and README
§Deferred lists it. Nothing else was dismissed.
