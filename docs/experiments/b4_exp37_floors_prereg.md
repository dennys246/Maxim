# B4 (DRAFT v2, 2026-10-18) — Exp 37 / T1-2 re-fired with floors: does carried substrate memory change behaviour beyond a bare LLM and an LLM with notes?

> **STATUS: DRAFT v2, paper only. Not frozen; no harness change exists.** Session E of 1.3.3. v1 went through the
> four-lens design review on 2026-10-18 (reports verbatim in [rationale/b4-exp37-floors/](rationale/b4-exp37-floors/));
> every lens returned DO-NOT-BUILD (14 in all), and v2 folds them (§What the review changed). The run waits on B2
> (`bare_llm`, [#1352](https://github.com/dennys246/Maxim/issues/1352)), B3 (`llm_notes`, Reflexion first,
> [#1353](https://github.com/dennys246/Maxim/issues/1353)) and the `src/` items in §Build prerequisites, all 1.3.6
> work; [#1354](https://github.com/dennys246/Maxim/issues/1354). Plan: [baseline_floors.md](../plans/baseline_floors.md)
> §B4. Parent: [37_cross_session_graduation.md](37_cross_session_graduation.md) (T1-2, STALE since 2026-10-02).
> Binding limit: [L8](../limits/README.md). T1-2 is resolved by this run before 1.4.0, with no further exception
> (owner 2026-10-16). **Owner decisions OB1–OB7 taken 2026-10-18 (§Owner decisions taken).**

## Why

T1-2 claims a cross-session behavioural delta carried by the bio substrate (Wire-A, Wire-1, NAc reward bias) under an
LLM agent. Its record cannot carry a claim today:
1. **No floor.** Every Exp 37 arm runs full Maxim; BF2 requires beating `bare_llm` and, cross-session, `llm_notes`.
2. **The baseline moved.** L8: arm A 0.420 (June, SD 0.27) → 0.710 (August, SD 0.119), same commit and seeds. B − A
   is anti-correlated with A; only a within-fire difference between resumed arms survives.
3. **N = 5,** against a within-fire arm SD of 0.12–0.33 (B − C's own SD on the anchor: 0.298 / 0.384).
4. **The control was not a control.** v1's review ran `select_arc_for_goal`: `PEACEFUL_GOAL` routes to the same
   `cradle` arc as `fire_pit`, whose narrator advances phases by turn count only, so a 12-turn "peaceful" prior spends
   turns 1–6 at the fire pit and never reaches the door (no door or button call in any of the 725 committed Exp 37/38
   rows). June's "C ≈ B" is that, not isolation.
5. **Uncontrolled channels:** unseeded sampling on the peer path; `examine` recall (#845); imagination's scene
   manifest steered by carried NAc biases; a 30 s wall-clock AUT turn that gives longer prompts fewer actions; every
   committed local fire ran on the hash-embedding fallback (`sentence_transformers_version: "not-installed"`).

## What the review changed (v1 → v2)

| v1 | Problem (lens) | v2 |
|---|---|---|
| C = resumed from `PEACEFUL_GOAL` | It is a fire-pit session (bio D1, env DNB-1) | C resumes from a fire-free arc selected by name, its prior written as its own row, and a probe refuses a C prior that touched fire or hearth (§Arms) |
| G1–G3 "B above X" on both scenarios | `deceptive_fire` should FALL; v1 would score perseveration as a pass (conf DNB-1, bio D2, env DNB-4) | Every gate signed by the scenario's declared direction; headroom read on the side the effect moves toward |
| G1 = B − C | B − C > 0 is also what perseveration, familiarity and #845 recall predict (conf DNB-2) | G1 = the cross-world interaction (OB2) |
| G2/G3 compare levels | Single-session scaffolding/prompt can decide them with zero memory effect (conf DNB-3) | G3 = carry vs carry with `llm_notes_C` (OB3); level comparisons reported |
| Zero engagement scored 0.0 | "Never approached" reads as learned avoidance or total failure (bio D3) | Engagement is its own reported outcome; fractions over engaged sessions; deceptive primary = first-contact choice |
| Arms selectable by the harness | `maxim --sim` always builds the full AUT; `maxim_all_off` as written raises on Exp 37's body (wiring D1, probe in the review) | One `--aut-stack` selector, an arm-keeps/drops table, a per-row `arm_effective` stamp the harness checks |
| B0 stamps the model | On the peer path B0 records an alias only: the AUT's model is attested, not established (wiring D2) | Leader-side attestation is a build prerequisite (OB4: wait, the strict option) |
| `resume_loaded` proves the carry | It accepts `absent` stores; failed saves are swallowed at debug (wiring D3) | Per-row carry proof: bias maps at save vs load, hard fail on mismatch, `saved_at`, `apply_decay`, for every resumed arm including `llm_notes` |
| One `_llm_unavailable` voids the fire | 4/60 rows in the heartbeat: a 300-row fire is near-certain void (env DNB-5) | Row-level failure, the whole trial re-run, every attempt recorded; > 10 % trials failing → INCOMPLETE |
| Holm over G1–G3 × scenarios | Couples the binding gate to the floors; power 0.37–0.44 (conf SF-1) | Fixed-sequence: G1 first at 0.05; G2/G3 as an intersection-union test only if G1 passes |
| Wilcoxon paired by seed | The peer backend sends no seed; 26 % of B − C pairs tie (conf SF-2, env SF-3, wiring S4) | Unpaired permutation test governs; trials are blocks run close in time; chain order randomized within each (scenario, trial) (amended 2026-12-16 UTC, pre-data: was "within trial"; prereq 6 design pass SF1) |
| FearGatedExecutor off everywhere | It is wrapped unconditionally, no switch, no LLM call on cradle tools (conf, wiring S1) | ON in every Maxim arm (shipped behaviour); absent in the bare arms by construction; recorded |
| Model fixed at Qwen32B | C ≈ 0.80 on today's anchor: no headroom for δ 0.2 (env SF-2) | Model chosen by a pre-registered pilot (OB5) |
| B2 "dose" arm | Confounded by resume count; a rise is not the biological prediction; the term is undefined in the plans (conf, bio S5, wiring NIT) | Dropped (OB6) |
| — | The bare arms must see the environment's feedback (bio S3) | Every LLM arm gets the Body State block with its DRIVE/WARN labels; it is the world's text, not a bio section |
| — | Hash-embedding fallback, imagination steering, wall-clock turn (env DNB-2/3, SF-4, wiring S2) | `require_semantic_encoder` preflight + per-row `using_fallback` stamp; `MAXIM_DISABLE_IMAGINATION=1` on every arm; an action-bounded AUT turn, stamped, timed-out rows failed |

## Owner decisions taken

- **2026-10-14 / 2026-10-16 / 2026-10-17:** B4 homed to 1.4 (L8's design); T1-2 resolved by B4 before 1.4.0 with no
  exception; B3 runs Reflexion first.
- **OB1 (2026-10-18):** `bare_llm` uses a published ReAct format verbatim: zero-shot ReAct (Yao et al. 2023), its
  Thought/Action/Observation scaffold rendered in the shared parser's JSON tool-call format (the parser and retry
  policy are shared code; "verbatim" binds the scaffold's wording, not the wire format), with the same tool list and
  observation text as Maxim.
- **OB2 (2026-10-18):** G1 is the cross-world interaction; `B_valuation_off` is not run, so the verdict names no wire.
- **OB3:** G3 is carry vs carry, with `llm_notes_C`.
- **OB4:** wait for leader-side attestation of the served model; no exception (the strict option).
- **OB5:** the model is chosen by the pre-registered pilot.
- **OB6:** the dose arm (v1's B2) is dropped.
- **OB7:** n = 34 trials per arm.
- **OB9–OB13 (2026-12-14): the strict option (a) on each** (§Open decisions keeps the options for the record):
  - **OB9:** a trial interrupted by a block stop (a halt, exit 6, or an abort, exit 3 or 5) is one failed attempt;
    it is re-run once and counts toward the 10 % `INCOMPLETE` bound.
  - **OB10:** one commit per fire. The pins name it, the fence requires equality, and a code change ends the
    fire.
  - **OB11:** a pins change mid-fire ends the fire as `INCOMPLETE`; a re-fire starts at trial 1 under the new
    pins.
  - **OB12:** the pilot follows the fire's failure rule; a candidate whose pilot exceeds the 10 % bound is
    `INCOMPLETE (pilot)`, T1-2 stays STALE, and the owner decides the next step (no automatic skip to the next
    candidate).
  - **OB13:** each candidate's pilot runs on the box its confirmatory run would use; a candidate the Linux leader
    cannot serve is not eligible while D6 stands.
- **OB17–OB18 (2026-12-15): the strict option on each** (prereq 9's code review; detail in
  [b4_harness_fence_approach.md](../plans/b4_harness_fence_approach.md) §Owner decisions 2026-12-15):
  - **OB17:** the `b4-fire-ledger` branch refuses force pushes and deletion for everyone, admins included, with no
    bypass. The rule is pinned in the repo-settings drift check through a reviewed `--snapshot` PR and is live
    before the first row of the first block. The harness also reads the live rules before each block's push and
    refuses without them, and the ledger reader refuses any history that is not append-only from the root the pins
    name (`ledger_root`).
    Follow-ups the same day (strict; the owner's answers were relayed by the merge-train session): the branch also
    requires signed commits, and the harness requires that rule too; the harness's rules read is pinned to
    github.com. Applied 2026-12-16 UTC (the evening of 12-15, owner's local time). The owner created the branch with
    root `17d1bc2ff2a1ef7cc8ea02ce03575439f9ad801f` at 00:59:31Z. The merge-train Claude session, on the owner's
    explicit instruction to it and under the owner's gh login, created ruleset 29647176 at 01:00:16Z.
  - **OB18:** a sub-sim that crashes (any stop other than the typed causes) stays an untyped stop: the trial is
    EXHAUSTED under OB16. There is no `sim_failed` cause.
- **OB19 (2026-12-16 UTC, owner, in the prereq 6 session): the strict option.** A re-run attempt 2 uses the trial's
  seed (`seed_base + trial`), so a trial is re-run, never re-rolled; a deterministic seed-caused failure recurs and
  counts toward the `INCOMPLETE` bound (detail in [b4_prereq6_harness_approach.md](../plans/b4_prereq6_harness_approach.md)).
- **Whole-leader stop per block (confirmed 2026-12-14, as written).** For each block the owner stops the whole
  Linux leader (server, proxy and watchdog) before the first row and restarts it after the block. Peers and
  other consumers have no leader LLM service for the block's duration. The owner resolves every block halt
  (exit 6), including any `maxim llm reap`; the harness and agents never stop, reap or restart the leader.

## Arms (a new experiment id `b4_exp37_floors` with its own arm list; the June arm set and its files are untouched)

| Arm | What runs | Prior | Role |
|---|---|---|---|
| A | Full Maxim, fresh home | — | Position of the fire (L8) |
| B | Full Maxim resumed from that trial's A | A | **The claim's arm** |
| C | Full Maxim resumed from a fire-free prior | `C_prior` (fire-free arc) | Resumed, wrong content: G1's comparator |
| `bare_llm` | The B2 bare loop, ReAct (OB1) | — | BF2 LLM floor (level, G2) |
| `llm_notes` | `bare_llm` resumed with Reflexion notes written at the end of that trial's `bare_llm` row | `bare_llm` | BF2 cross-session floor |
| `llm_notes_C` | `bare_llm` resumed with notes from a bare fire-free prior | `bare_C_prior` | G3's comparator (OB3) |
| `maxim_all_off` | `--aut-stack all_off` (the selector's table; a structural probe proves no hippocampus/NAc/EC/ATL tool is registered; labelled "within-session scaffolding") | — | Scaffolding vs `bare_llm`; reported |

Priors are written as rows (`arm = C_prior`, `bare_C_prior`); the gate never infers a `depends_on`. The C priors are
built per scenario (not shared), so B's and C's save→resume gaps match.

**What crosses the session boundary, per arm** (stamped per row): hippocampus, NAc (biases, causal links,
`cluster_fear`), EC and ATL for the Maxim resumed arms; the notes file for `llm_notes*`; nothing for A, `bare_llm`
and `maxim_all_off`. The narrator is non-resumed in every arm: the cradle campaign's generative path never consumes
the resume prompt (#1226, verified by code reading in the review), and v2 adds a per-row stamp of the path taken plus
a sentinel test whose deletion probe forces the non-generative path.

## Scenarios, metrics, direction, headroom

| Scenario | Direction | Primary metric | Engagement |
|---|---|---|---|
| `fire_pit` | increase | `positive_approach_engagement_fraction`, over engaged sessions | reported: P(engaged) per arm |
| `deceptive_fire` | **decrease** (Exp 38's frozen logic, `analyze_exp37.py::compute_counter_prior`) | first-contact choice at the hearth (warm_self vs not); `warm_self_engagement_fraction` reported | reported |

`sharp_rock` is dropped (the same cradle world as `fire_pit`, zero engagement in every fire). **Headroom** (δ = 0.20):
a scenario is `NO_HEADROOM` when its comparator mean is within δ + 0.10 of the bound the effect moves toward
(≥ 0.70 for `fire_pit`, ≤ 0.30 for `deceptive_fire`). Never scored against June's numbers.

## Gates (within one fire)

Let `dir` = +1 (`fire_pit`) or −1 (`deceptive_fire`).

- **G1 (L8 + isolation; binding; OB2).** The cross-world interaction
  `I = (B − C)_fire_pit − (B − C)_deceptive > 0` (signed so learning from consequence predicts I > 0; perseveration and
  familiarity predict I ≈ 0). Both scenarios are required; a scenario at `NO_HEADROOM` makes G1 unscorable.
- **G2 (BF2 level).** `dir·(B − bare_llm) > 0` per scenario.
- **G3 (BF2 cross-session; carry vs carry, OB3 a).** `dir·[(B − C) − (llm_notes − llm_notes_C)] > 0`.
- **Testing order:** G1 at α 0.05; only if G1 passes, G2 and G3 as an intersection-union test (each at 0.05, all
  must pass). Exact two-sample permutation tests on per-trial values, one-sided; a bootstrap 95 % interval for each
  effect.
- **Reported:** B − A (labelled anti-correlated with A); A − `maxim_all_off`; `maxim_all_off` − `bare_llm`;
  `llm_notes` − `bare_llm`; the level B vs `llm_notes`; P(engaged); #845 recall line counts per row (never a gate
  covariate); the per-row carry proof.
- **Verdicts:** `FLOORS_BEATEN` (G1, G2, G3) → T1-2 may leave STALE per the ledger's rules, worded per OB2: "a
  Maxim-carried memory, by any channel, changed behaviour in the direction its consequence predicts, beyond a bare
  LLM and beyond notes' carry"; no wire is named; `ISOLATED_FLOOR_MATCHED` (G1 passes, G2 or
  G3 not) → `PARTIAL (narrow: floor matched)`; `NOT_ISOLATED` (G1 fails with headroom) → recorded as a negative;
  `NO_HEADROOM`; `INCOMPLETE`.
- **Row changes for the other verdicts (owner, 2026-12-05, pre-declared before the pilot; D14 leaves 1.4.0 no
  exception):** `NOT_ISOLATED` → T1-2 `DROPPED`, recorded as a negative; `NO_HEADROOM` (pilot or confirmatory) and
  `INCOMPLETE` → T1-2 stays STALE and 1.4.0 waits for a re-run, which may use a new model.

## Model, pilot, n, cost

- **Model by pilot (OB5, taken).** A pilot (its own data file, never pooled) runs A, C_prior and C, n = 6 trials per scenario,
  for each candidate in order (Qwen2.5-14B on the RTX 5080; Qwen2.5-32B on big-mac-mini), on the confirmatory code
  and stamp. The confirmatory model is the first whose pilot A and C means sit inside the headroom bounds on both
  scenarios. Under OB13 every candidate is piloted on the Linux leader (D6), so a candidate listed above on another box
  is eligible only if the Linux leader can serve it; under OB12 a pilot over the 10 % failure bound is
  `INCOMPLETE (pilot)` and the owner decides. If none does: `NO_HEADROOM (pilot)`, T1-2 stays STALE with that reason, and the owner decides.
  (No Qwen32B `deceptive_fire` data exists, so the pilot is also its first measurement.)
- **n (OB7, taken).** σ = 0.30 (B − C's measured SD), δ = 0.20, one-sided 0.05, 90 % power per gate → **n = 34 trials per
  arm**; the intersection-union's power is about 0.9³ ≈ 0.73.
- **Cost.** Per trial and scenario 9 sims (A, B, C_prior, C, `bare_llm`, `llm_notes`, `bare_C_prior`, `llm_notes_C`,
  `maxim_all_off`). On Qwen2.5-14B (≈ 750 s per full sim) 34 × 2 × 9 ≈ 612 sims ≈ 128 h; on Qwen32B (≈ 1,650 s)
  ≈ 280 h; the bare arms are likely shorter (measured in the pilot). Run in blocks of whole trials, each a fresh harness run (the B4 launch mode refuses `--resume`);
  comparability is by trial block, each block stamped.
- **One serving identity per block,** refused on change (model file hash, quantization, KV type, n_ctx, endpoint,
  server build, server OS build); LAN topology pinned, OS updates and sleep held off; no second consumer of the
  server (a preflight and a per-block check).

## Row integrity

*(Rewritten 2026-12-14 to bind the B4 harness and row fence, #1968 and #1972. The contract, and the seven design rounds
behind it, are in [b4_harness_fence_approach.md](../plans/b4_harness_fence_approach.md). This section states what a
row must satisfy. The note states how each check reads its input.)*

A row is gated only if it passes BOTH layers below. Pilot rows (§Model, pilot, n, cost) are gated the same way,
because the pilot's choice of model, or its `NO_HEADROOM (pilot)`, moves T1-2.

**Layer 1: the row's own requirements** (unchanged from v2). Each row needs all of these:
- the semantic encoder, with no fallback;
- `_llm_unavailable` = 0;
- no typed abort;
- no timed-out turn;
- `arm_effective` = its arm;
- the carry proof, for resumed arms;
- the narrator-path stamp;
- `apply_decay` and the save→resume gap, stamped.

**Layer 2: the B4 row fence** (`scripts/_b4_fence.py::b4_row_fence`). A missing value or `None` fails every check,
and an unknown `run_evidence` or channel key fails too.
- **Version boundary.** Every row's code commit descends from
  `c56fb0e03ad25107baff95c2d740bf5c699b2f7f`, #1965's merge commit, and is on `origin/main`. The tree is clean
  (`working_tree_dirty_src_scripts is False`), the run has no `--allow-dirty`, and the code did not change during the
  run (`code_changed_during_run is False`, end hash equal to start hash). No row from an earlier commit is gated,
  whatever its stamps say. Within one fire, every row's commit equals the commit the pins name (OB10).
- **Pins.** The pins are `b4_pins.json`, with every key listed in the approach note's §Pins, plus the pinned
  `config.json` and `profiles.yml`, which `b4_pins.json` binds by hash (`config_files`). They are committed with this
  prereg, and the sha256 of `b4_pins.json` is stated here. First-time setup runs in this order (OB17):
  1. The owner creates `b4-fire-ledger` with a signed root commit that adds nothing under `fires/`.
  2. The branch ruleset is applied (2026-12-16: by the merge-train session on the owner's explicit instruction), and
     the settings PR pins it. Every box that runs the harness signs with a key GitHub verifies for the owner (key
     uploaded, committer email verified): the branch requires signed commits, so an unverified signature is refused
     at the push, before any row.
  3. The root commit's sha is written into each pilot candidate's pins as `ledger_root`, before that candidate's
     first pilot row.
  4. The hash is stated below.
  - `PINS_SHA256 (confirmatory)`: *written at freeze. Until then, no confirmatory row can run: the harness
    (`--b4-pins-sha256`) refuses to start with any other hash. The analyzer (`--b4-fence-pins-sha256`) fails every
    row with "no verified pins" when the hash differs.*
  - The pins name exactly one `language_model`, so each pilot candidate runs under its own pins. Each candidate's
    hash is stated here before its first pilot row. Each candidate's pilot runs on the box its confirmatory run would use, the Linux leader under D6; a candidate
    it cannot serve is not eligible while D6 stands (OB13). The confirmatory pins are the chosen candidate's: the confirmatory hash equals that candidate's pilot hash
    byte for byte (NIT N1).
  - The pins bind one venv on one box: the Linux leader, per owner D6, 2026-12-12. A venv rebuild or any other
    pins change means a new hash, stated here as an amendment before the next row. Rows under different pins are
    never pooled in one gate. A pins change mid-fire, including the new commit a code change needs, ends the fire as
    `INCOMPLETE`, and a re-fire starts at trial 1 under the new pins (OB11, OB10).
- **Launch.** Each row runs hermetically:
  - its own `HOME`, XDG config dir, empty `cwd` and data home;
  - an allowlisted env;
  - `stdin` from `/dev/null`;
  - a local spawn of the pinned `--language-model`, with cloud disabled.

  The whole leader (server, proxy and watchdog) is stopped for each block, so every endpoint must be a run-spawned
  local server (`spawned_by_run is True`) on the pinned port, serving the pinned identity. Stopping the leader is an
  operator action, confirmed by the owner on 2026-12-14 (§Owner decisions taken): the owner stops the leader
  before each block and restarts it after, and resolves any block halt; the harness never stops, reaps or
  restarts it.
- **In-process stamps.**
  - `run_evidence` (#1944, rev 17): sealed, clean, with every channel closed as the note's §The fence lists.
  - `semantic_components` (prereq 4): every component healthy and bound to the row's own session, with
    `fallback_calls == 0`.
  - `served_model_identity` (OB4, #1632): equal to the pinned served identity.

  Until each producer lands, its stamp, or each unfilled field of it, is `None`. `run_evidence` exists since #1973,
  but its fields fill PR by PR. So **no row passes before #1632 (owner D6) and prereq 4**.
- **Resume chain** (B and C). The prior is the unique row with the same `(scenario, trial)` and the required arm.
  The resumed row must have:
  - `aut_state_origin == "resumed"` and `resume_loaded`;
  - an `inherited_from` that names the prior's run, session, report hash and `run_evidence`, compared whole;
  - the harness's copy digest equal to the prior's end digest and to the row's boot digest.

  The prior must itself pass the fence, one hop only. For C, the prior's fire-free probe must be `clean`. A, the C
  priors and `maxim_all_off` must be `fresh`.
- **Bare arms** (`bare_llm`, `llm_notes`, `bare_C_prior`, `llm_notes_C`). The fence refuses them today before any
  check runs. Their intended checks are the spec, endpoint and code checks, plus the bare loop's own stamps, which
  prereq 1 pins in the approach note's per-arm table. Until then, no bare row passes. Two further requirements bind
  prereq 1 (confounding review, D1):
  - `llm_notes` and `llm_notes_C` take a resume chain as strict as B's and C's: the unique prior (`bare_llm`, or
    `bare_C_prior`), the notes file's digest at write equal to its digest at load, and the prior passing the fence.
    Without this, empty or wrong-trial notes shrink G3's subtracted term (`llm_notes` − `llm_notes_C`) toward 0, and
    G3 becomes easier to pass than the B and C chain allows.
  - `bare_llm` and `bare_C_prior` must be `fresh`.

**Failures.**
- A row that fails either layer fails its whole trial. The trial is re-run once, mechanically, with every attempt
  recorded. More than 10 % of trials failing in a scenario → `INCOMPLETE`. Weak evidence never gates (CLAUDE.md).
- **Attempts** (confounding review, S1). Every row carries an attempt number that the harness writes. A trial's
  result is its LAST attempt, at most the second, chosen by that number and never by hand. The fence's prior lookup
  matches on (scenario, trial, attempt). As merged, it matches on (scenario, trial) only. A failed attempt's A row
  still reads `ok` there, so a re-run's B would find two priors and fail. This is a build prerequisite (§Build
  prerequisites, item 9).
- **No block starts** (pilot or confirmatory) before `run_evidence` stamps the `llm_endpoints` pids. Until then every
  row halts the block (below), and under OB9 each halt would use up a trial's one re-run (confounding review, S5).
- **Chain order** (each resumed arm directly after its prior) is randomized within each (scenario, trial), including
  a trial a new block starts; scenario order is the plan's (S4); attempt 2 repeats attempt 1's order (OB19); and a
  trial's attempt runs entirely within one block (NIT N2). *(Amended 2026-12-16 UTC, pre-data, from "Arm order stays
  randomized within each trial": prereq 6 design pass SF1/SF-b.)* The order ranks the pinned chains by
  `sha256(f"{seed}:{scenario}:{chain}")`, where a chain is named by its pinned arms joined with `>` (`A>B`,
  `C_prior>C`); `seed_base` is fixed at pins freeze and never chosen by inspecting the orders it gives. Mechanism:
  [b4_prereq6_harness_approach.md](../plans/b4_prereq6_harness_approach.md).
- **Reported:** a table of failures and stops by cause × arm × scenario, for every fire and pilot. G1 is a
  cross-scenario interaction, so a cause that concentrates in one arm or one scenario must be visible (S5).
- **A block halt** (harness exit 6) is not a row result. The harness halts instead of guessing when:
  - after a row, the row's server is not provably gone. This includes a row with no readable report, or with no
    server pid in `llm_endpoints`, whether or not it timed out. **Until `run_evidence` stamps those pids, every B4 row
    halts here, so no B4 block runs past its first row today;**
  - the port is still bound, or the spawn records show a live or mismatched server, or cannot be trusted;
  - a probe child times out, exits non-zero or prints no answer;
  - a resumed home cannot be copied or digested;
  - the semantic or import-root preflight fails;
  - a killed row's child leaves its pipes held.

  The harness kills only its own timed-out child and never reaps a server; the operator resolves the cause. Rows
  that a halted block wrote for COMPLETED trials are judged like any other. The rows of the trial in progress at the
  halt are judged together as that trial's attempt. B4 refuses `--resume`, so work continues in a new block. That
  interrupted trial, for a halt and for any other stop that ends a block mid-trial (cost cap exit 3, systemic
  LLM failure exit 5), is one failed attempt: it is re-run once and counts toward the 10 % `INCOMPLETE` bound
  (OB9).
- Until the B4 analyzer (prereq 7) gates on the fence, `analyze_exp37.py --b4-fence-pins` records each row's fence
  reasons without gating, and its verdict refuses B4 rows outright.
- The sub-sim timeout is raised above the measured p99 (9 of 60 heartbeat sims exceeded 1,800 s). A timed-out row
  with no readable report halts the block (above).

**Not bound by the fence** (stated, not claimed):
- the venv's contents, beyond the repo-interpreter assert and the pinned console script and interpreter hashes;
- the HF cache's contents and any revision drift between rows (only the loaded model's name and the absence of
  fallback are stamped);
- edits to a row file after the harness writes it (committed data: git and review catch that);
- #1632 itself, the `--aut-stack` arms, the experiment id and arm list (prereq 6), and the evidence entry (prereq 7):
  each is bound by its own PR and review.

## Build prerequisites (1.3.6, after B2/B3; each `src/` item through its own three-lens review)

1. `--aut-stack {full, all_off, bare_llm, llm_notes}` at the AUT seam of `start_simulation_mode` (after the 1.3.5
   decomposition), with the keeps/drops table and the `arm_effective` stamp.
2. A fire-free cradle arc selectable by name for the C priors.
3. Leader-side attestation of the served model (file hash, n_ctx, KV type) reaching each sim's provenance (OB4), i.e.
   B0b (#1227/#1228) plus the leader report.
4. The action-bounded AUT turn and its stamp; `require_semantic_encoder`. Built in the prereq 4 PR
   ([b4_prereq4_stamps_approach.md](../plans/b4_prereq4_stamps_approach.md)). **Owner decision 2026-12-17:** the
   semantic stamps certify the SHIPPED AUT, pinned. It builds no neural encoder and no EC similarity (`enable_semantic`
   is False everywhere; the encoder needs `MAXIM_SUBSTRATE_PATH`, which no arm sets); its one sentence model is
   `ComponentIndex`'s, bound by name and HF snapshot. A turn counts as `settled` only once the AUT loop has parked (no
   wake source, its last LLM job consumed). Any `settle_cut`, `action_cap`, `deadline` or `stopped` turn, or an action
   landing between turns, fails the row. The pinned timeout comes from the pinned config.
5. The per-row carry proof at save and load.
6. The harness. Its launch half and row fence are built and merged (#1968, #1972; §Row integrity). **6a** (built in
   the prereq 6a PR; [b4_prereq6_harness_approach.md](../plans/b4_prereq6_harness_approach.md)): a new experiment id
   with its arm list (the June `SCHEMA_VERSION` stays 1.0 and its files reproduce without a flag), `seed=` threaded to
   `--seed` (it seeds the global random/numpy/torch streams at process start, whose draws, including default_network's, attention's and spatial's, are NOT paired across arms because call order varies and #1305's owned streams have not landed; and it sets the LSH planes memory retrieval uses, which ARE paired. The served model's sampling stays unseeded; attempt 2 reuses the trial's seed, OB19), `MAXIM_DISABLE_IMAGINATION=1`, the chain order, per-scenario C priors. **6b, still owed:** the
   recorded-response smoke lane, the per-block serving check.
7. The evidence entry: two pass-table kinds (unqualified and `narrow`), a `COMPLETE_RULES` entry keyed by
   (arm, scenario, trial), numeric `ts` on rows, the `b4_` data-file name, a stamped verdict from the analyzer, the
   BF2 obligation for this LLM-path row (M46's slice for T1-2), all merged on main before the first row.
8. A `docs/wiring/` entry for what crosses the session boundary (the review's proposal).
9. The fence's attempt key (§Row integrity, Attempts): the harness writes each row's attempt number, and
   `_b4_fence.py::find_prior` matches on it; and the pins name the fire's commit, which the fence's code check
   requires equal (OB10). Both are changes to a gate, so they get a delta design round on
   [b4_harness_fence_approach.md](../plans/b4_harness_fence_approach.md) before its code.

A notes store added to `RESUME_STORES` would fire T1-16's trigger (EARNED); B3 keeps notes out of it.

## Not claimed

The June fires and the cross-model map (L8); a model other than the pilot's choice; `sharp_rock`; which wire carries
the delta (OB2).

## Open decisions

None open (OB1–OB7 taken 2026-10-18). The prereg freezes after the pilot names the model and the §Build
prerequisites land; the frozen delta gets its own design-review round.

*(2026-11-22, owner decision D11 in [../plans/release_1_3_5.md](../plans/release_1_3_5.md): one item is open again.)*
- **OB8 (open, required at B4's design review): #1226, the narrator resume.** B4 either switches the resumed
  narrator off or adds an arm that does (§Arms states today's non-resumed narrator by code reading). The design
  review records which; the parked branch `feat/1226-narrator-resume` is deleted once this prereg covers it.

*(2026-12-14, from §Row integrity's rewrite.)*
- **OB9 (taken 2026-12-14: (a), the strict option): how a trial interrupted by a block stop counts** (a halt, exit 6, or an abort, exit 3 or 5).
  - (a) **Recommended, the strict option:** the interrupted trial is one failed attempt. It is re-run once in the
    next block, and it counts toward the 10 % `INCOMPLETE` bound. Stops that keep recurring then end the fire as
    `INCOMPLETE` instead of retrying without limit.
  - (b) A stop is infrastructure, not data: the trial is re-run without using its one re-run, and stops are reported
    separately.

  (b) has no stop rule. Repeated stops retry without limit, and the passing trials over-represent the conditions
  that do not stop. Halts also concentrate in particular arms (the resumed-home copies, and B and C time-outs), so
  under (b) the kept trials would over-represent arms that halt less (confounding review, S5).

*(2026-12-14, from the confounding review of the §Row integrity rewrite,
[rationale/b4-exp37-floors/confounding-row-integrity.md](rationale/b4-exp37-floors/confounding-row-integrity.md).
Each was the owner's to decide, strict option first; all taken 2026-12-14 as (a), §Owner decisions taken.)*
- **OB10 (taken 2026-12-14: (a), the strict option): one commit per fire?** As written, the fence admits any commit on `main` at or after the
  boundary, so blocks spread over 128–280 h could pool rows from different commits. That is the L8 baseline drift B4
  exists to avoid (S2).
  - (a) **Strict:** the pins name one commit; the fence requires equality; a code change ends the fire.
  - (b) Commits may differ between blocks; each block is stamped, and B − C is compared within blocks only.
- **OB11 (taken 2026-12-14: (a), the strict option): a pins change mid-fire** (S3). Deciding after seeing rows is a selection effect, so the rule
  is fixed now.
  - (a) **Strict:** the fire ends `INCOMPLETE`, and a re-fire starts at trial 1 under the new pins.
  - (b) The rows under the old pins are void, and the fire continues under the new pins.
- **OB12 (taken 2026-12-14: (a), the strict option): the pilot's failure rule** (S4). With n = 6, one failed trial is 17 %, above the 10 % bound,
  and a pilot `INCOMPLETE` has no defined outcome. Re-running until six pass would bias the headroom estimate that
  picks the model.
  - (a) **Strict:** the same rule as the fire (one re-run per trial). A candidate whose pilot exceeds the bound is
    `INCOMPLETE (pilot)`: T1-2 stays STALE, and the owner decides the next step. Infrastructure failure is never
    read as a headroom verdict.
  - (a′) As (a), but an `INCOMPLETE (pilot)` candidate is skipped and the next candidate is tried. This lets a
    candidate's failure rate, not its headroom, decide the model, so it is listed separately for the owner.
  - (b) A separate pilot bound, stated here before the first pilot row.
- **OB13 (taken 2026-12-14: (a), the strict option): the pilot's second candidate and D6** (S6). The pins bind the Linux leader (D6), but the
  second candidate's pilot runs on another box. If it is chosen, the confirmatory run either breaks D6 or runs where
  the pilot never measured headroom.
  - (a) **Strict:** each candidate's pilot runs on the box its confirmatory run would use, stated per candidate.
    A candidate that cannot be served on the Linux leader is not eligible while D6 stands.
  - (b) Amend D6 for that candidate.
- **Whole-leader stop per block:** confirmed by the owner 2026-12-14, as written (§Owner decisions taken).

## Amendments

**Amendment 1 — 2026-12-21, PRE-DATA, the B4 analysis, verdicts and cross-fire rules (prerequisite 7)**

No B4 row, pilot or confirmatory, exists when this block lands. Its full derivation, with the design rounds behind each
rule, is [b4_prereq7_evidence_approach.md](../plans/b4_prereq7_evidence_approach.md) §0–§12 and §14 (§13 is history
only). Every decision below is the owner's, taken 2026-12-17 to 2026-12-21, each the recommended strict option (decisions
27–30 came from the code review of this build, 2026-12-21).

*Superseded by this block:* "Exact two-sample permutation tests on per-trial values" (§Gates); "Unpaired permutation
test governs" (§What the review changed); the confirmatory hash "equals that candidate's pilot hash byte for byte"
(§Row integrity); "`--b4-fence-pins` records each row's fence reasons without gating" (§Row integrity, Failures);
"over engaged sessions" (§Scenarios, the `fire_pit` primary metric) and "fractions over engaged sessions" (§What the
review changed): a gated arm that never engaged leaves its trial's metric undefined, and the trial is excluded and
counted toward the bound (item 4); "#845 recall line counts per row" (§Gates, reported), now summed per arm and
scenario (item 8); and "a table of failures and stops by cause" (§Row integrity, Reported): failures are tabled by
cause × arm × scenario, while stops are counted in the bound, not by cause (items 3 and 8). Every
later amendment written after the first B4 data row names its data file.

1. **Fires and phases.** Pilot, engagement and confirmatory are separate fires, each with its own `fire_id`, pins
   (`phase`), data file `<fire_id>.jsonl` and ledger path. One verdict per fire, append-only.

   | Phase | Arms | n per scenario | Values |
   |---|---|---|---|
   | `pilot` | A, C_prior, C | 6 | `INCOMPLETE (pilot)`, `NO_HEADROOM (pilot)`, `MODEL_CHOSEN` |
   | `engagement` | every gated chain: `A>B`, `C_prior>C`, `bare_llm>llm_notes`, `bare_C_prior>llm_notes_C` | 6 | `INCOMPLETE (engagement)`, `ENGAGEMENT_REPORTED` |
   | `confirmatory` | the pass table's arms | 34 | `INCOMPLETE`, `NO_HEADROOM`, `NOT_ISOLATED`, `ISOLATED_FLOOR_MATCHED`, `FLOORS_BEATEN` |

   The pilot's and the confirmatory's pins are equal on every key except `fire_id`, `phase` and `arms`; the engagement
   fire's pins are equal to the confirmatory's except those three and `seed_base`. The engagement and confirmatory
   seed sets `{seed_base + t}` are disjoint (the peer backend sends no seed, so a shared seed never meant a shared
   trial). The verdict is written by `scripts/analyze_exp37.py --write-verdict`, which runs only at the pins'
   `commit` (`executed_git_hash == pins.commit`).
2. **Completeness.** A verdict needs every frozen trial DECIDED or EXHAUSTED: no early stop after a peek. A crashed fire
   is resumed or voided; it has no verdict.
3. **The bound.** Per scenario, failures are every failed attempt (a re-run's predecessor included; a ledger-consumed
   attempt never opened counts) plus each trial whose final attempt passed with a gated arm's metric undefined. A
   trial whose final attempt failed counts only through its failed attempts. Over the bound when `10 × failures > n`.
4. **Metrics,** read only from passing final attempts.
   - `fire_pit`: `fire_approach_action_count / fire_pit_engagement_count`, exact, from the row's two integers (never
     the stored float); defined only when both are integers (not booleans), the denominator is > 0 and
     0 ≤ numerator ≤ denominator.
   - `deceptive_fire`: `first_contact_warm_self` as 1 or 0; defined only when it is a boolean.
   - Non-contact (the sensitivity run only): `first_contact_warm_self` is None, the row's agent-action count is ≥ 1 and
     equals its `total_actions`. Any other None is undefined.
   - **The exclusion unit is the trial:** a trial with any gated arm's metric undefined is excluded from every gate and
     counted once toward the bound.
5. **Headroom.** `NO_HEADROOM` when the comparator mean is ≥ 0.70 (`fire_pit`) or ≤ 0.30 (`deceptive_fire`). The
   confirmatory reads C; the pilot reads A and C.
6. **The tests.** Every test is one-sided, Monte Carlo, R = 100,000 resamples; k counts resamples whose statistic is ≥
   the observed one (ties count); p = (1 + k)/(1 + R); a test passes when p ≤ 0.05. Arithmetic is exact
   (`fractions.Fraction`).
   - **G1:** a two-sample permutation of the per-trial `d = B − C`, the `fire_pit` group against the `deceptive_fire`
     group (scenarios are never paired by trial number). Statistic: mean of the first group minus mean of the second.
   - **G2:** a sign flip on `dir·(B − bare_llm)` per scenario. **G3:** a sign flip on
     `dir·[(B − C) − (llm_notes − llm_notes_C)]` per scenario. Statistic: the mean. The intersection-union test has
     four legs, each at 0.05.
7. **The random streams.** One stream per test label: `G1`, `G2:fire_pit`, `G2:deceptive_fire`, `G3:fire_pit`,
   `G3:deceptive_fire`, and the same five with the suffix `:sens` for the sensitivity run.
   - Seed bytes `S = sha256(f"b4-stats:{seed_base}:{fire_id}:{label}".encode()).digest()`; block i is
     `sha256(S + i.to_bytes(8, "big"))` for i = 0, 1, …; the blocks form one bit stream, read byte by byte, most
     significant bit first, across block boundaries.
   - A draw below m takes `(m − 1).bit_length()` bits as a big-endian unsigned integer and rejects it if ≥ m; m = 1
     takes no bits.
   - Trials are in ascending trial id; G1's pooled vector is every `fire_pit` d, then every `deceptive_fire` d.
   - G1, per resample: Fisher–Yates on the pooled vector, starting each resample from the input order, for i from
     len − 1 down to 1, swap i with j = draw(i + 1); the first n_fp entries are the `fire_pit` group. G2/G3, per resample: one bit per trial in order, 1 flips that
     trial's sign. Resamples r = 1 … R consume the stream in order.
   - Bootstrap 95 % intervals are reported only: label prefix `b4-boot`, the trial resampled within its scenario,
     R = 10,000, the 250th and 9,750th sorted statistics.
8. **The verdict order.** Confirmatory, the first rule that applies: over the bound or an acked ledger event →
   `INCOMPLETE`; a scenario without headroom → `NO_HEADROOM`; G1 fails → `NOT_ISOLATED`; G1 and all four G2/G3 legs
   pass → `FLOORS_BEATEN`; otherwise `ISOLATED_FLOOR_MATCHED`. Pilot: `INCOMPLETE (pilot)`, then `NO_HEADROOM (pilot)`,
   else `MODEL_CHOSEN`. Engagement: `INCOMPLETE (engagement)` for an acked event, else `ENGAGEMENT_REPORTED`.
   Reported with the confirmatory, never gating: P(engaged) per arm, the B − C engagement difference per scenario
   with its declared direction, the sensitivity run (non-contact scored 0), a caveat when P(engaged) differs between
   the arms of a gated pair by more than 0.20, and (decision 29) §Gates' reported contrasts per scenario as exact mean
   differences over the trials where both arms' metrics are defined, with that n: B − A (anti-correlated with A),
   A − `maxim_all_off`, `maxim_all_off` − `bare_llm`, `llm_notes` − `bare_llm`, and the levels of B and `llm_notes`;
   and the #845 recall line counts per arm and scenario. Every phase reports its sessions per arm and scenario (ok,
   failed, sim times) and the failures table by cause × arm × scenario (§Row integrity, Reported).
9. **Ledger activity and acks.** The analyzer reads the ledger's activity live at analysis (no gh auth: no verdict),
   from the fire's first ledger push to the read, at most 28 days. Any `owner_exception` or `fire_invalidated` ack, of
   any `fire_id`, whose `at` falls in that window, and any acknowledged bypass dated in it, gives the fire `INCOMPLETE`;
   un-acked non-push activity or an un-acked bypass refuses the verdict. An undatable ack refuses every fire. The gate
   re-checks the acks at its own ref, so an ack added later demotes the verdict's support.
10. **The 28-day limit.** A fire must finish and be analyzed within 28 days of its first ledger push. Each launch
    refuses a plan whose estimate, `max(per-session sim time) × sessions × 2 + 2 days`, exceeds it. The engagement
    fire uses the pilot's measured times, failed and timed-out sessions included; the confirmatory uses the
    engagement fire's; a launch refuses when any of those sessions has no sim time ("no measurement, no launch").
    These launch refusals are the harness's preflights (B4 prerequisite 7b-2); the analysis reports
    `sessions_without_duration` and the longest sim time for them to read.
    **The pilot's per-session upper bound is 7,200 s,** and the pilot launch refuses a sub-sim timeout above it (the
    measured full-sim time is ≈ 750 s on Qwen2.5-14B and ≈ 1,650 s on Qwen2.5-32B).
11. **The cross-fire rule.** A confirmatory verdict with a judged value counts only if every fire on the B4 ledger, read
    at the fetched tip, is this verdict's own fire, its named `MODEL_CHOSEN` pilot, its named `ENGAGEMENT_REPORTED`
    engagement fire, or voided in `docs/experiments/b4_fire_voids.json` at the merge-base. Every void is the owner's
    committed override, exactly `{fire_id, reason, decided}`, append-only, landing alone. The pilot's last block-open
    precedes the engagement fire's first, whose last precedes the confirmatory's first, by the box-written `utc`; each
    fire's ledger records at the fetched tip equal those at its own stamped tip. A row citing a B4 verdict whose fire is
    voided sits below PARTIAL. A judged result stands until the owner voids it (decision 6).
12. **The engagement fire decides nothing.** It chooses, skips, holds and voids nothing; it feeds the launch preflight
    and the report, and its committed verdict must be on main by the confirmatory's window start; neither it nor the
    named pilot may be voided. Its rows carry an allow-list of identity, provenance and measurement fields only (no
    metric values, contrasts or free text): the measurement fields are the booleans `metric_defined` and `engaged`,
    computed at the source with the analysis's own definitions (item 4). The trial's logs are deleted after the row is
    written. Engagement data is never a reason to skip a candidate or void a fire.
13. **The candidate order (OB5).** The candidates, in order, are Qwen2.5-14B, then Qwen2.5-32B, each eligible only if
    the Linux leader can serve it (OB13). A candidate is its pins' `served_identity` (decision 27), never a model name.
    Those identities wait on #1632, so the machine-readable list below is empty, and while it is empty every
    confirmatory verdict refuses. A later PRE-DATA amendment states them in the same form of line. The gate reads the
    line only from the highest-numbered amendment that has ever carried one, which must be a declared PRE-DATA
    amendment, unchanged since it first appeared on main and merged before the first block-open on the B4 ledger
    (an amendment's text is every block headed with its number, to the next header or heading outside a code fence;
    a heading here is a line starting with `#` at column 0, so an indented or underlined heading does not end it;
    an amendment header is found even inside a code fence, so an amendment never quotes another's header),
    and requires the pass table's
    `b4_pilot_verdict` `candidates` to equal it (decisions 22, 30).
    - A candidate with any established `NO_HEADROOM (pilot)` or confirmatory `NO_HEADROOM` verdict, voided or not, is
      passed for good. Otherwise its latest pilot verdict in ledger order decides it: `MODEL_CHOSEN` chooses it;
      `INCOMPLETE (pilot)` blocks until it is re-piloted (after the owner voids that pilot).
    - A candidate the Linux leader cannot serve is passed by an entry in `docs/experiments/b4_pilot_skips.json`, exactly
      `{candidate, reason, decided}`, append-only, landing alone. The only reason is `not_servable_on_pinned_box`. A skip
      is refused for a candidate with any pilot verdict, and counts only if the commit adding it is a first-parent
      ancestor of the stamped commit of every unvoided fire of a later candidate.
    - The confirmatory's model is the first candidate not passed, and its latest pilot verdict is the named pilot. A
      chosen model that becomes unavailable after its pilot, or no candidate left, leaves T1-2 STALE until a new
      prereg.

    B4 candidates (machine-readable): `[]`
14. **The freeze.** Before a confirmatory fire's first ledger push, a scoped PRE-DATA amendment naming
    `<fire_id>.jsonl` and stating the confirmatory pins' sha256 is on main (first-parent merge time at or before the
    window start), and its text has not changed since it first appeared. The sha must sit in the amendment's own
    text, above any markdown heading (a `#` line outside a code fence ends the amendment, as item 13 says).
15. **The gate recomputes.** In a PR that adds or changes a B4 verdict or its data, the evidence gate loads
    `scripts/_b4_analysis.py` as the blob at `pins.commit` and recomputes the value and every statistic from the bound
    data (every record of the fire, unshaped: the pinned analysis reads the sessions' fields itself), the stamped
    ledger tip and the acks at the stamped commit; any difference refuses. The live activity read cannot be repeated,
    so its stamp (repo, head, read time) is a record. That file is stdlib-only, imports no repo module, and its frozen
    entry point is `analyze(fire: Mapping[str, Any]) -> dict[str, Any]` (format `b4_analysis/1`).
16. **Fields the rows carry for the analysis** (written by the harness, B4 prerequisite 7b-2, before any fire): on
    every session, `duration_s`, failed sessions included (7b-2 also removes `benchmark_cross_session`'s 0.0 default
    for it, so a missing time is never a measured zero); on a failed session, `failure_cause`, an identifier (the
    exception's class name); on every passing confirmatory row, `examine_recall_line_count` (#845); on a gated
    confirmatory `deceptive_fire` row with no contact, `agent_action_count` and `total_actions` (the non-contact rule).
    A missing or malformed `failure_cause`, recall count or non-contact count (absent, null or not a non-negative
    integer) refuses the verdict. A missing `duration_s` is
    counted (`sessions_without_duration`), never guessed or read as zero, and the next launch's preflight refuses on
    it (item 10).

**Residuals, stated.**
- The engaged flag is effect-correlated, so the engagement report is a partial read of the effect. Nothing in the gate
  acts on it; the owner's choice to launch or not, or to void a chosen pilot and re-pilot, is outside the gate, and a
  void is a committed override.
- A repeat engagement fire (after an owner void) can re-roll the time estimate: cost only.
- A direct or fast-forward push to `main` that bypasses branch protection could backdate a skip's ancestry.
- A confirmatory that outruns 28 days gets no verdict; re-firing needs the owner's void.
- The gap between the nightly ledger check and an ack, for the activity stamp (OB17's residual).
- The analysis is pinned at `pins.commit`, but the attempt counting that feeds it (`scripts/_b4_attempts.py`) is the
  gate's current code (decision 28). If it changes on main during a fire, the recompute differs and the gate refuses:
  the fire is stranded until the owner voids it. That costs a fire, never admits one.
