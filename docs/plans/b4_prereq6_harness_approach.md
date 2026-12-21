# B4 build prerequisite 6 (the harness's owed parts): approach note

Status: DRAFT 2026-12-16 UTC. Design pass 1 folded (no DO-NOT-BUILD; SF1–SF7); delta pass returned STOP (SF-a–c and NITs folded). Build next. Prereq 6 of
[b4_exp37_floors_prereg.md](../experiments/b4_exp37_floors_prereg.md) §Build prerequisites. The launch half and the
row fence are merged (#1968, #1972, #1979); see [b4_harness_fence_approach.md](b4_harness_fence_approach.md).

## What prereq 6 still owes, and what each waits on

| Piece | Waits on | Slice |
|---|---|---|
| A new experiment id `b4_exp37_floors` and its arm list; June's `SCHEMA_VERSION`, `EXPERIMENT_ID` and `ARMS` untouched | nothing | **6a (this note)** |
| `seed=` threaded to the child's `--seed` | nothing | **6a** |
| The chain order within a trial, randomized from the seed and recorded (prereg §What the review changed: "chain order randomized within trial") | nothing | **6a** |
| `MAXIM_DISABLE_IMAGINATION=1` on every arm | nothing: `orchestrator.py` already honours it | **6a** |
| The per-block serving check (one serving identity per block, refused on change) | prereq 3, the leader-side attestation (B0b) that a row can carry | 6b |
| The recorded-response smoke lane (one smoke row per pinned arm through the real loop and verdict; `_b4_block.emission_problems(smoke_lane=...)`) | a design of its own; per arm, the arm's build (C needs prereq 2's fire-free arc; the bare arms need baseline-floors B2/B3 and prereq 1's `--aut-stack`) | 6b |

Until 6b lands, the emission check keeps refusing to start a fire (S5), so nothing in 6a can spend an attempt.
Arms whose build is missing stay refused at start as today (pins naming any arm but A and B).

## 6a, as designed (design pass 1 folded: SF1–SF7)

- **The experiment id.** Every record B4 launch mode writes, including `build_failed_record`'s, carries
  `experiment = B4_EXPERIMENT_ID = "b4_exp37_floors"`. Every other mode writes the June id unchanged, so the committed
  1.0 files reproduce without a flag (wiring S6). `B4_ARMS` is the prereg's arm list, and a test holds the fence's
  `MAXIM_ARMS + BARE_ARMS` equal to it. The fence refuses a B4 row whose `experiment` is not the B4 id. Two things
  stay on the June id, on purpose: `scripts/b4_headroom_reduce.py` (its planning rows come from June mode) and the
  analyzer's June path (it branches on `_has_b4_rows` before `load_records`). The `test_b4_block.py` row builder
  moves to `B4_EXPERIMENT_ID`.
- **The seed.**
  - **Source.** A trial's seed is `pins.seed_base + trial`, the same for every arm and every attempt of that trial
    (OB19, taken: the same seed). It comes from the pins only: `--seed-base` defaults to `None`, and B4 mode refuses
    it unless it equals the pins (SF4).
  - **What `pins_identity_problems` requires (SF4).** `seed_base` is an int, not a bool, with `seed_base ≥ 1`. A
    negative seed or one of 2**32 or more raises in the child's `seed_all`, and a seed of 0 collapses to the LSH
    default 42. Each pinned argv template carries exactly one `--seed {seed}`.
  - **The slot.** `launch_spec` gains a `("--seed", "seed")` slot, filled from the same int the row records.
  - **Bounds at plan time.** numpy refuses seeds of 2**32 or more, and a child's PYTHONHASHSEED must lie in
    [0, 2**32−1], so the bound is on each seed, not on `seed_base`: before the ledger push the harness checks
    `1 ≤ seed_base + t < 2**32` for every planned trial t.
  - **June mode is unchanged.** `--seed-base` defaulting to `None` resolves to 42 in June mode, and June's child
    argv gains no `--seed`: passing one would move the LSH planes off 42 and break "the 1.0 files reproduce".
  - **What the per-row fence checks (SF2): all four agree.** `str(row.seed) == argv_slots["seed"]`,
    `row.seed == pins.seed_base + row.trial`, and `sims[0].global_seed == row.seed`. That last value is the child's
    own stamp (`serving_provenance.py` writes `get_global_seed()`, and `_provenance._EVIDENCE_PROVENANCE` projects
    it), so the check proves what ran, not only what was passed.
  - **What the seed reaches (SF3, corrected in delta pass SF-a).** `seed_all` seeds the global random, numpy and
    torch streams at process start (and PYTHONHASHSEED for subprocesses). Draws from those streams, including
    default_network's, attention's and spatial's, are NOT paired across arms: call order varies with the LLM and
    timing, and #1305's owned streams are an open release gate, not landed code. The LSH hyperplanes memory retrieval
    uses (`similarity/semantic.py`, `get_global_seed() or 42`, a local `RandomState`) ARE paired, so a prior and its
    resumed session share them. The seed is a covariate of the Maxim arms only. The served model's
    sampling stays unseeded while the pinned `config.json` leaves the llm `seed` at -1. The pins decide that, and
    `seed_honoured` is stamped. The prereg's prereq 6 line is corrected to say this.
- **The chain order (SF1, SF5, SF6).**
  - **Unit.** Order is set within one (scenario, trial, attempt), the unit that attempts, the ledger plan, the
    markers and `attempt_verdict` key on. Scenario order within a trial stays the plan's (S4). The hash input has no
    attempt in it, so attempt 2 repeats attempt 1's order (OB19). The prereg's §Row integrity and v1→v2 table now say
    this (delta pass SF-b).
  - **Chains.** The chains are `A>B`, `C_prior>C`, `bare_llm>llm_notes`, `bare_C_prior>llm_notes_C` and
    `maxim_all_off`. In B4 mode, C_prior moves into each scenario's chain, as the prereg requires (per scenario, so
    B's and C's save→resume gaps match; confounding SF-7). June mode keeps its shared prior.
  - **Per-scenario prior plumbing (delta pass NIT 6).**
    - Its home is `trial{t:03d}_{scenario}_C_prior`, so a second scenario cannot clear the first's evidence dir or
      share its `row_dir`.
    - A failed prior row is labelled `C_prior`, not `C`.
    - In B4 mode it is emitted through `_emit`, without the manual cost add, so its cost is counted once.
    - The pair-cost projection reads the chain list.
  - **The prior's goal pin (delta pass SF-c).** The fence compares a row's goal to
    `goal_sha256_by_scenario[row.scenario]`, which a fire-free prior labelled with a fire scenario can never match.
    The pins gain `prior_goal_sha256_by_arm` for `C_prior` and `bare_C_prior`, which `_check_spec` and the argv
    channel check use for those arms. The fire-free arc's goal itself is prereq 2's; until it lands, pins naming
    those arms stay refused.
  - **One chain table.** A `CHAINS` constant with the ASCII names above is the single source. The fence's
    `PRIOR_ARM` derives from it; a test holds that the chains partition `B4_ARMS`; `pins_identity_problems` requires
    each chain wholly pinned or wholly absent (today C_prior pinned without C passes).
  - **The order function.** Each pinned chain is ranked by `sha256(f"{seed}:{scenario}:{chain}")` over those ASCII
    names, which is stable across processes and Python versions and cannot tie. It is never `random.shuffle`, and
    never a tuple seed through `hash()`. A golden-value test pins the exact bytes.
  - **Recorded before any row runs.** The order is written into the `attempt_open` marker as a NEW key,
    `b4.chain_order`, before the attempt's first sim. `b4.arms` stays in pinned order, since `attempt_verdict`
    compares it to the pins in order. `attempt_open_record` gains the parameter and `Block.open` computes the order
    itself; no reader closes the marker's `b4` key set. The marker lives in the local fire file, not the ledger, so
    the binding commitment is the pins' `seed_base` plus the pinned commit (OB10); the verdict recomputes the order
    from them, and the marker is a cross-check that the harness wrote what it ran.
  - **Per row.** `chain_position` is the ROW's 0-based index within its attempt. Chains run contiguously: a resumed
    arm sits at its prior's position + 1.
  - **In `_b4_attempts.attempt_verdict`, which sees the attempt's rows.**
    - The positions are exactly 0..n−1, with no duplicates.
    - Seeds compare with an int-type check (`_is_int`) as well as `==`; `global_seed` is stamped only when
      `serving_captured` is True, and its absence fails closed.
    - They match the marker's order, and the marker matches the recomputation.
    - Each resumed arm immediately follows its prior.
    - The child-written start times increase with position (SF6: a loop that ran rows in another order while
      labelling them right fails here). The field is `sims[0].ts`, the report's top-level start time (per process,
      never restored on resume). Each must be an int or float, and a missing `sims` (a failed row's `sims: []`)
      fails closed. The check is `ts[i+1] >= ts[i] + duration_s[i]`, which proves no overlap. The clock is the
      harness box's wall clock; a step backwards larger than one sim would fail and spend the attempt (stated).
  - The per-row fence keeps only the per-row comparison.
  - **Why the order matters here.** Each B4 row spawns and kills its own server, so no KV state carries between rows.
    What remains is OS page cache (the first row of a block loads the model cold and is likelier to time out),
    thermal state, and drift within a block (about 2 h per pair). Today `RUNNABLE_ARMS` is A and B, one chain, so
    the order never permutes until prereqs 1 and 2 land. The loop becomes a data-driven chain list now, tested over
    the full arm list with a monkeypatched `_real_sim_b4`.
- **Imagination off (SF7).**
  - **The env side.** `MAXIM_DISABLE_IMAGINATION=1` joins the harness-owned overrides, so the arm-env clash check
    refuses an override. `pins_identity_problems` requires `fixed_env_sha256` to name it with `sha256("1")`, and the
    existing per-row name and hash check then enforces it.
  - **The effect, which nothing tested until now.** 6a adds a test that the variable builds
    `ImaginationTrigger(enabled=False)` and skips the scene-manifest pre-trigger, with a deletion probe.
  - **Not used as a stamp.** `bio_telemetry`'s `imagination_events` is 0 whether imagination is off or never
    triggered, so the fence does not treat it as proof. Residual: no in-child stamp of the trigger's enabled state.
    Narrator prose stays ungated (documented).

- **Fence changes that the B4-stamps build (#1944, ea) needs, folded into 6a (2026-12-16).**
  - **The `narrator` registry.** The narrator's registry is a channel (round 10). The fence refuses any registry
    other than aut/sub_aut/reflex, so `"narrator"` joins the accepted set, and its tool classes join the pinned
    per-arm allowlist.
  - **Closed forms only (ea's wire review, B4b round 1).** The producer also emits OPEN forms: a component with a
    null root (a full path) or a null path (it resolved outside its search directory), and a config file whose value
    is null (every pre-#1632 row stamps `{"MAXIM_LLM_MODEL_PATH": null}` when that variable is set). The fence refuses
    them in rows AND in pins, so an open entry pinned from a reference run cannot match itself. A component needs a
    root in {bundled, data_home, campaign}, a relative path with no `..` segment, backslash or drive letter, and a hex64
    sha256; a config file or `llm_config` entry needs `{path: str, sha256: hex64}`. `llm_config` is the absolute
    realpath. Problem messages print root and sha only (`llm_config`: sha only; a wrong cwd or pins file: no value), never a path that could carry a home directory.
  - **`channels.cloud_allowed`** must hold both role routers, `llm` and `aut`, each False: every run with an LLM binds
    both (one key per role even when shared; ea, B4a round 1). A stamp missing either no longer passes as "every
    router is False".
  - **`operator_injections` and `external_tool_results`.** These are fence keys, but only their NAMES were pinned
    (`RUN_EVIDENCE_KEYS`). Both are now closed at the int 0 (`type(v) is int and v == 0`), per ea: None means not
    proved (an unsealed run, or a call whose boundary cannot be told), and False or 0.0 must not pass.
  - **`channels.components`.** It lists every file read through `read_recorded`: about 104 headers per install and
    home, plus spec loads on demand, which depend on what the AUT does. So, per ea, the rule is behaviour-tolerant.
    - Every read entry must be in its scenario's `components_allowed_by_scenario` set (or, for a fire-free prior,
      `components_allowed_fire_free`) with its pinned sha. Per scenario, so a fire_pit row that read deceptive_fire's
      entity fails (review, architecture 1). The pins check every set and core when they load (architecture 2).
    - The required core is `components_required_always` (the reflex archetype file every run reads) plus
      `components_required_by_scenario[scenario]` (the entity file), except for a fire-free prior, which never
      reaches the scenario and is held to the "always" core only.
    - ea's B4b ships a test that measures the lists from dry builds; the pins take those (measured 2026-12-16: 105
      entries, all root `bundled`, paths relative to `_data`: `components/...`, `reflexes/humanoid.yaml`). Until a
      producer emits these values on main (#1944 B4-stamps), the narrator literal, the int-0 values and the component
      entry shape have no producer-parity test on this side: `fenced:ea`. The entry SHAPE is closed at the fence
      (next bullet). The core is one list for every arm today; it becomes per arm when the
      bare and `maxim_all_off` launches are designed (they may not read the reflex file).

- **Delta review 2 returned STOP; its nits folded:** a badly shaped `goal_sha256_by_scenario` is a pins problem, not
  a crash; a planned scenario the pins name no goal for is refused before the ledger push; a pilot-shaped attempt is
  tested end to end.
- **Review round 1 (three lenses) folded.** The pilot's arm set (A, C_prior, C) is accepted: a fresh arm may stand
  alone, a resumed arm needs its prior, and a fire-free prior needs an arm resumed from it; a chain pinned in part
  runs as its pinned arms. The June loop's unreachable B4 plumbing is removed. Every arm's goal resolves before the
  attempt opens. The emission check also guards `ts` and `global_seed`. `_real_sim_b4` is tested behaviourally.

## Inputs, and how each could lie

| Input | How it could lie | Answer |
|---|---|---|
| `pins.seed_base` | Missing, a bool, ≤ 0, or large enough to overflow 2**32 | `pins_identity_problems` refuses it (SF4) |
| `--seed-base` on the command line | Differs from the pins, or an omitted flag reads as 42 | Default `None`; B4 mode refuses any value but the pins' |
| The row's `seed` and the argv slot | Disagree, or claim a seed the child did not get | Exact string equality slot↔row, plus the child's own `global_seed` (SF2) |
| The child honouring `--seed` | Ignores it | `sims[0].global_seed` must equal it |
| The chain order | Chosen by hand, reordered on a re-run, or run in another order than labelled | Committed in `attempt_open` before rows; recomputed (stable hash); positions contiguous; start times increase (SF5, SF6) |
| C_prior shared across scenarios | B and C gaps differ; a later block's scenario has no prior | Per-scenario C_prior in B4 mode (SF1) |
| `MAXIM_DISABLE_IMAGINATION` | Pins omit it; an arm env overrides it; a falsy value | Required in the pins with sha256("1"); clash refused; per-row env hash check |
| The child honouring the flag | The flag stops working | A test with a deletion probe (SF7). Residual: no in-child enabled stamp; narrator prose ungated |
| `experiment` on a row | A June-id row in a B4 file, or the reverse | The fence refuses it; the analyzer already refuses mixed files |

## Owner decision

- **OB19 TAKEN 2026-12-16 (owner, in this session): (a), the strict option.** Attempt 2 reuses the trial's seed.

The question as put:

- **OB19: the seed of a re-run attempt.** (a) **Recommended, the strict option:** attempt 2 uses the trial's seed
  (`seed_base + trial`), so the trial is re-run, not re-rolled; a deterministic failure the seed causes recurs (LLM
  sampling stays unseeded) and counts toward the `INCOMPLETE` bound. Consistent with confounding SF-6's fix ("re-run
  once with the same seed"). (b) Attempt 2 draws a new seed: a seed-caused failure would not recur, but the kept
  trials would over-represent seeds that do not fail (the same selection effect OB9 refused), attempt 2 would
  differ from attempt 1 by more than chance, and its seed needs a pre-registered derivation that cannot collide
  with another trial's.

## Order

1. Design pass on this note (adversarial, inputs above); fold.
2. Build 6a with tests and deletion probes; three-lens review; DRAFT PR.
3. 6b gets its own note once prereq 3 lands.
