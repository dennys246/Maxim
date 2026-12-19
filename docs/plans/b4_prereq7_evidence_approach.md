# B4 prerequisite 7: the evidence entry and the stamped verdict (approach note)

Status: **rev 3; 7a built** (2026-12-17, the gate side, §11; 7b, the analyzer, is next). Cleared to build by round 2
("BUILD after the folds"; its N-1…N-9 are folded in §10, which
supersedes earlier text where they conflict). Rev 2 came after design round 1. That round found two DO-NOT-BUILD, nine SHOULD-FIX and five NIT; every one
is folded here, tagged [D1]…[N5]. Four owner decisions were taken at its fold (§0).

This is a gate: the evidence gate, the BF2 obligation lint and a ledger-moving verdict. Parents:
- prereg item 7 in [b4_exp37_floors_prereg.md](../experiments/b4_exp37_floors_prereg.md);
- wiring lens S5, in [rationale/b4-exp37-floors/wiring.md](../experiments/rationale/b4-exp37-floors/wiring.md);
- "Owed elsewhere" in the fence note, [b4_harness_fence_approach.md](b4_harness_fence_approach.md).

The branch is stacked on prereq 4 (local) and 6a (#1986). It also changes #1982, which is cb's own draft (§2).

## 0. Owner decisions (2026-12-17, in cb's session; every one the strict option)

1. **An `owner_exception` ack refuses the fire, the same as `fire_invalidated`.** An exception silences the nightly
   alarm; it never makes the data count.
2. **Pilot and confirmatory are separate fires** [D2]. The pins gain `phase: pilot | confirmatory`. A pilot's pins
   and its confirmatory pins must be equal on every key except `fire_id`, `phase` and `arms`, and a check enforces
   that. Each fire has its own `fire_id`, data file and ledger path. This replaces the prereg's "byte for byte" (N1).
3. **What counts toward the 10% bound:** every failed attempt, including one whose re-run passes. It is counted per
   scenario, over that scenario's 34 frozen trials [S2].
4. **Statistics** [S7], replacing "exact permutation tests", which cannot be enumerated at n = 34:
   - Every test is a one-sided Monte Carlo permutation test with a pinned seed and B = 100,000 resamples, and
     p = (k+1)/(B+1).
   - G1 is a two-sample test of the per-trial (B − C) differences, `fire_pit` against `deceptive_fire`. The scenarios
     are separate runs and are never paired by trial number.
   - G2 and G3 are sign-flip tests within each scenario. The intersection-union test therefore has 4 legs, each at 0.05.
5. **A trial with an undefined metric** (`fire_pit` never engaged) is excluded from the gates and counts as a failure
   toward that scenario's 10% bound.

Later the same day, from the 7a code review (§11.4):

6. **A judged result stands** (kept by §12: a re-fire counts once the owner voids the earlier fire, judged or not). Once a confirmatory fire reaches `FLOORS_BEATEN`, `ISOLATED_FLOOR_MATCHED` or
   `NOT_ISOLATED`, no later confirmatory fire's judged verdict counts. A re-fire counts only after `INCOMPLETE` or
   `NO_HEADROOM`.
(Items 7–9 are superseded by §12, the owner's voids registry; their intent is kept there.)

7. **Fires run one at a time.** A judged confirmatory verdict whose fire overlaps another fire on the ledger is refused.
8. **Every earlier fire on the ledger blocks** until it has a committed verdict that is not judged; an ack in its window
   frees it (it counts as `INCOMPLETE`). A verdict that is wrong for any other reason locks T1-2: fail closed, accepted.
9. **A new pilot is allowed after a non-judged fire.** It keeps the model it replaces, unless that fire was
   `NO_HEADROOM`; then it must choose another.

These go into the prereg as pre-data amendments (7b, §8), with the completeness key (§3) and the cross-kind
obligation (§2).

## 1. Kinds and values [S5, N3, N4]

The pass table gains a per-kind `values` list. `judge_verdict` refuses a value outside its kind, so "the kind follows
from the value" is checked, not only asserted.

| Kind | Scope | `values` | Targets | `complete` |
|---|---|---|---|---|
| `b4_verdict` | null | `FLOORS_BEATEN`, `NOT_ISOLATED`, `NO_HEADROOM`, `INCOMPLETE` | MAINTAINED, EARNED, RE-VALIDATED ← `FLOORS_BEATEN`; DROPPED ← `NOT_ISOLATED` | `b4_fire`, confirmatory |
| `b4_narrow_verdict` | `narrow` | `ISOLATED_FLOOR_MATCHED` | PARTIAL ← `ISOLATED_FLOOR_MATCHED` | `b4_fire`, confirmatory |
| `b4_pilot_verdict` | null | `MODEL_CHOSEN`, `NO_HEADROOM (pilot)`, `INCOMPLETE (pilot)` | none: it moves no row | `b4_fire`, pilot (3 arms, n = 6) |

The analyzer writes exactly one record per fire. The value picks the kind, and the fire's `phase` must match the kind:
a pilot fire can only produce `b4_pilot_verdict`, and a confirmatory fire can never produce it.

## 2. Ledger alarms and acks [D1, N2]

The merge-base is `pins.commit`, which predates the fire, so it can never name an ack for that fire. An alarm nobody
has acked also has to refuse. Four layers handle this:

1. **A positive clean read at analysis.** The analyzer runs `check_repo_settings`' ledger-activity read live (gh,
   `--hostname github.com`). It refuses unless the activity list holds nothing after the fire's first ledger push
   apart from the fire's own pushes. The activity head id and the time of the read are stamped into the verdict.
   Without gh auth there is no verdict, and the fire stays unanalyzed rather than INCOMPLETE.
2. **Acks are read from the fetched `origin/main` tip, not the merge-base.** Any ack, of either consequence and
   whatever fire it names, whose `at` falls in the fire's window (its first ledger push to its verdict), makes the
   verdict `INCOMPLETE`: ledger activity in a fire's window is that fire's problem, and the nightly checks an ack's
   `at` but cannot check that its `fire_id` is the right one (#1982 fold delta round). An undatable ack refuses every
   fire (fail closed; #1982 requires an offset-dated `at`). So does any `acknowledged_bypasses` entry dated in that window: bypass
   acks carry no `fire_id`, so they are read strictly.
3. **The gate re-checks the acks at lint time.** For the B4 kinds, `judge_verdict` reads `repo_settings_expected.json`
   at the gate's ref and refuses any non-`INCOMPLETE` B4 verdict with an ack dated in its window. An
   ack added after the verdict therefore demotes its support.
4. **#1982 tightens its ack format.**
   - Each ack gains a required `at`: the activity's ISO time, copied from the activity entry.
   - `ack_problem` refuses a `fire_id` that is neither `all` nor a `b4_` fire id in the pattern.

   #1982 is cb's own draft, so these changes fold into it before it is marked ready, with a delta review.

## 3. Completeness: the `b4_fire` rule [S1, S3, S4]

An attempt belongs to a trial, `(scenario, trial_pair_id)`, and runs every pinned arm. It is not per arm. A file-only
rule cannot see attempts the ledger consumed, so the rule calls `_b4_attempts` directly:
- **CI fetches the ledger branch.** The rule runs `fire_problems`, `consumed_attempts` and `trial_state`, and stamps
  the ledger tip it read.
- **The frozen spec gets its own `complete` shape**:
  `{rule: "b4_fire", phase, arms: [...], scenarios: ["fire_pit", "deceptive_fire"], trials: [1..34]}`, or 3 arms with
  `trials: [1..6]` for the pilot. `complete_problem` gains a branch for it, and the arms must equal the fire's pins'
  arms.
- **The fire must be finished** [S3]. Every frozen trial must be DECIDED or EXHAUSTED. A NEW or RETRY trial refuses
  the verdict, which shuts off stopping early after a peek.
- **Only a trial whose final attempt fails is excluded** [S2]. That is an EXHAUSTED trial with `result == "fail"`; an
  EXHAUSTED trial whose attempt 2 passed is data. Separately, each failed attempt counts toward the bound (owner §0.3).
- **One counted verdict per `fire_id`** [S3], across all B4 kinds. A second verdict over the same fire, on a prefix or
  a superset, is refused by the gate.
- **The gate judges established-ness on the data the analyzer used** [S4]. `judge_sim_fields` and the rest of the
  row checks run only on the rows of passing final attempts. Rows of failed attempts and excluded trials are judged
  only for identity and markers (`fire_problems`). One bad excluded row no longer sinks the fire, which is the prereg's
  "rows failed one by one" (env DNB-5).
- **Marker kinds are accepted only for the B4 kinds** [S4]. `b4_attempt_open`, `b4_attempt_close` and `b4_block_close`
  are routed to the `b4_fire` rule. `judge_row_file`'s kind set is not widened globally, so no other campaign's file
  can carry unjudged lines.

## 4. The obligations over both kinds [S6] (the rule is §12's)

- **Superseded by §11.4 (owner, 2026-12-17): the STRICTEST obligation of every B4 verdict no ack freed decides**,
  in any order; the original text follows for the record. ~~The newest counted B4 verdict decides~~, across
  `b4_verdict` and `b4_narrow_verdict` together, in order of verdict time:
  - newest is `ISOLATED_FLOOR_MATCHED`: T1-2 is `PARTIAL (narrow: …)` or BELOW (the BF2 rule; §10 N-1);
  - newest is `NOT_ISOLATED`: T1-2 is exactly `DROPPED`;
  - newest is `FLOORS_BEATEN`: no obligation, the pass table supports the raise;
  - `NO_HEADROOM` and `INCOMPLETE` are NOT counted in the ordering: they neither oblige nor clear (§10 N-2).

  ~~A newer floor-matched verdict therefore clears an older `NOT_ISOLATED`, and the reverse holds too.~~
- **The `obliges` block gains `kinds`** (both B4 kinds) and a per-value `status`. Its shape check in `obliges_problem`
  changes to match.
- **The tighten-only rule (`obliges_change_problems`) covers the new keys.** A later PR can't drop the `DROPPED`
  requirement or narrow `kinds` without tripping it.
- **STALE→DROPPED is "not judged: review decides"** in the gate. The obligation lint is therefore its only
  enforcement, and this note says so.

## 5. The analyzer

`analyze_exp37.py --b4-fence-pins <pins> --b4-fence-pins-sha256 <hash>` runs these steps in order and refuses at the
first failure:

1. Load the pins by hash and check the pinned checkout (OB14).
2. Check the pins' `phase`. For a confirmatory fire, also check its pilot [S8]. The confirmatory VERDICT names the
   pilot verdict's path and sha as `pilot_verdict` (never the pins, which the equality check would refuse; wire
   review). That verdict must be `MODEL_CHOSEN` for this `language_model`. Every earlier candidate in OB5's order needs
   its own non-chosen pilot verdict, as must any candidate skipped under OB13. The two pins must be equal on every key
   except `fire_id`, `phase` and `arms`.
3. Read the ledger append-only, run the live activity read, and read the acks (§2).
4. Check completeness (§3), then each trial's final attempt through `attempt_verdict`.
5. Apply the per-scenario 10% bound: failed attempts plus undefined-metric trials, over 34 (6 for the pilot). Over it
   gives `INCOMPLETE`.
6. Apply the headroom rule per scenario, then G1, G2 and G3 as §0.4 sets out. The permutation seed and B come from the
   pins.
7. Write ONE record through `stamp_verdict`. Its kind is set by value and phase. It stamps:
   - the pins sha, the ledger tip, the activity head id with its read time, and the acks ref and sha;
   - the excluded trials with their reasons, and the failure counts per scenario;
   - every statistic, the seed and B;
   - the pilot verdict it relied on, for a confirmatory fire.

## 6. Rows and the data file [N1, S9]

- **B4 rows only get a top-level `ts`**, set to the child's start, `sims[0].ts`, not to the write time. That keeps
  the prereg-precedes-data check strict. A failed row with no child start uses its own launch time. June's
  `build_record` output stays byte-for-byte unchanged, and a test pins that.
- **Data files** are `docs/experiments/data/<fire_id>.jsonl`, with `fire_id` matching `b4_…`. The analyzer refuses
  any other path.
- **Prereg-precedes-data with two phases** [S9]. The pilot runs on the prereg as of its own `pins.commit`. The freeze
  amendment that names the chosen model and the confirmatory pins hash lands after the pilot, so the pilot file can't
  be checked against the prereg's final text. The build reads `lint_prereg_precedes_data` and gives the check a
  per-phase anchor: each data file is checked against the prereg as of its fire's `pins.commit`. If the lint can't
  take that anchor, the freeze amendment is kept separate from the analysis text the pilot relied on. **This is an
  open question for round 2.**

## 7. How each input could lie

| Input | Lie | Answer |
|---|---|---|
| Pins | another fire's, the wrong phase, or not matching its pilot | sha256; `phase` against the kind; the pilot pins must be equal except `fire_id`, `phase` and `arms` [D2, S8] |
| Fire file | trimmed, a prefix, or another fire's | `data_sha256`; `fire_problems`; every frozen trial must be decided; one counted verdict per `fire_id` [S3] |
| Ledger | rewound or rewritten | append-only reader; a live positive activity read after the first push [D1] |
| Acks | absent at the merge-base, edited later, a typo'd id, or a stale `all` | read at the `origin/main` tip; re-checked at gate time; `at` bounds each ack to its window; malformed ids refused [D1, N2] |
| Failed attempts | hidden behind successful re-runs | every failed attempt counts toward the bound (owner) |
| Stats | a seed chosen after seeing the data | Monte Carlo seed and B pinned pre-data in the pins, and stamped |
| Value and kind | a mismatched pair that slips its obligation | per-kind `values`; one ordering over both B4 kinds [S5, S6] |
| Obligation edits | `DROPPED` or `kinds` dropped later | the tighten-only rule covers the new keys [S6] |

## 7a. Corrections to rev 1 [N5]

- Rev 1 said "exact permutation tests (no seed)". That was wrong; see §0.4.
- Rev 1 said "the lint checks the value is in that kind's set". That was not true until §1's `values` list.

## 8. Split and order

- **7a, the gate side**, which needs #1982 (with §2.4 folded) merged first:
  - the kinds and `values`;
  - the `b4_fire` rule, the phase spec and the marker routing;
  - the obligation ordering;
  - the gate-time ack check;
  - row `ts`;
  - the data path;
  - `phase` in the pins and the pilot-equality check, in `_b4_fence`.
- **7b, the analyzer** (§5), with the prereg amendments.

Both merge before the first row.

## 9. Not in scope

- Full M46 (`path`, per-floor-arm comparisons). It waits on B0b and `arm_effective`.
- B0b's `judge_b0_fields` literal.
- The `--aut-model` anchor.

## 10. Round 2 folds (binding)

- **N-1, the direction.** The narrow obligation is "`PARTIAL (narrow)` or BELOW", which is BF2's rank < 2 or PARTIAL
  narrow. "Or better" would have let T1-2 sit at EARNED over a newer floor-matched verdict.
- **N-2, what is ordered.** Only `FLOORS_BEATEN` (when ESTABLISHED), `ISOLATED_FLOOR_MATCHED` and `NOT_ISOLATED` enter
  the ordering. Otherwise a later INCOMPLETE re-fire would release a recorded `NOT_ISOLATED`; DROPPED→STALE is not
  judged by the gate. The ordering is by DATA time, the fire file's latest row `ts` (`lint_bf2_obligation.data_time`),
  never by verdict write time.
- **N-3, nothing B4 can be deleted.**
  - **One B4 verdict per `fire_id`, of ANY value.** INCOMPLETE is included, so an INCOMPLETE can't be swapped for a
    later FLOORS_BEATEN.
  - **B4 verdicts are append-only by `(fire_id, value)`** across all three kinds, extending the lint's per-kind
    `base_pairs - head_pairs` check. Every verdict stamps its `fire_id`, and the gate scans across records for it.
  - **#1982 makes acks append-only** for any entry naming a `b4_` fire or `all`.
  - **The gate-time ack check reads the UNION of the base's and HEAD's acks.** None of this needs network.
- **N-4, the live activity read.**
  - The read is unfiltered and paginated.
  - It has a positive control: it must contain the `push` entry whose `after` equals the fire's first ledger commit,
    and that entry dates the start of the window. If the entry is missing, the log may have aged out, and there is
    no verdict.
  - Any non-`push` entry at or after the window's start refuses the fire. That covers `force_push`,
    `branch_deletion`, and any `branch_creation` other than the pinned root's. Pushes need no attribution, because
    the append-only reader vets every fast-forward's content.
  - A window longer than a month refuses: the bypass check can only look back one month (`time_period=month`).
- **N-5, the gate reads the ledger at the verdict's stamped tip.**
  - That tip must be an ancestor of the fetched tip. A stamped tip that is gone or not an ancestor fails closed, and
    this is also what makes the gate deterministic.
  - The gate's evidence judge is pinned to `pins.commit`, the same base the analyzer uses, never the PR's merge-base.
    `pins.commit` itself must first be a first-parent commit of the merge-base (main), at or after the version
    boundary; judged against itself it would always pass (§11.1).
  - Blast radius, accepted and documented: once a B4 verdict exists, every PR's lint run fetches the ledger branch
    (public repo, `fetch-depth: 0`, so fork PRs work too). A fetch failure fails closed.
- **N-6, ack times are checked, not trusted.**
  - #1982's `compare` requires `ack.at == activity.timestamp`, and the analyzer's live read checks the same.
  - The window ends at the verdict's stamped `activity_read_at`.
  - #1982 gives bypass acks `ref` and `at`. Only acks whose ref is the ledger's count, so a `main` bypass ack never
    refuses a fire.
- **N-7, the pilot-equality check compares the per-arm maps on the pilot's arms only.** The pilot therefore does not
  wait on prereq 1's bare-arm launch spec. Every other key must be equal. This is fail-closed.
- **N-8, the freeze is a scoped PRE-DATA amendment.** It takes the form
  ``**Amendment N — <date>, PRE-DATA, for `<confirmatory data file>`**``, and names the confirmatory pins sha.
  `lint_prereg_precedes_data` already judges scoped amendments only against the named entry, so it needs no code
  change. The analyzer checks that the amendment exists in the prereg at `pins.commit`. The current in-place
  "written at freeze" text is replaced by this rule.
- **N-9, ledger-only attempts.** An attempt the ledger shows as consumed, planned but never opened (an untyped stop),
  counts as a failed attempt toward the bound.

- **Corrected acks (#1982 fold review 2).** A merged ack is append-only, so a mistyped `at` is fixed by ONE appended
  entry with `"supersedes": <id>` that changes only `at`. The nightly reads the correction. The analyzer and the
  gate-time check refuse every fire whose window holds EITHER time, so a correction can only refuse more.

**#1982 changes owed before it is marked ready:**
- `at` on ledger-activity acks, checked equal to the activity's `timestamp`;
- `fire_id` validated (`all` or a `b4_` id);
- acks append-only;
- `ref` and `at` on bypass acks.

All built, unsigned, in `.worktrees/b4-ledger-protection`. Two delta rounds were folded: one correction per ack, an
integer `id`, an `at` with an explicit offset, canonical comparison, and a renamed file refused. 73 tests pass.

## 11. What 7a built (where each rule lives)

- **Kinds and values (§1):** the three B4 entries in `docs/experiments/evidence_pass_table.json`, each with `values`.
  `lint_evidence_gate.py::values_problem` requires `values` on a B4 kind and holds every target inside it;
  `_evidence_records.py::judge_verdict` refuses a value outside its kind's list, for any kind that has one.
- **The `b4_fire` rule (§3):** `scripts/_evidence_b4.py::b4_fire`, routed from `judge_verdict` for the B4 kinds only,
  so the marker lines never reach the generic rows-file judge. Its spec shape is
  `lint_evidence_gate.py::b4_complete_problem`. The ledger is read at the stamped tip through
  `_b4_attempts.py::read_ledger(at=…)` (N-5); the evidence judge and the first-parent check run against
  `pins.commit`. One B4 verdict per `fire_id` of any value is checked here (N-3).
- **Acks at gate time (§2.3; N-3, N-6):** `_evidence_b4.py::refusing_acks` over the union of the base's and HEAD's
  `scripts/repo_settings_expected.json`, both times of a corrected ack, against the stamped `ledger_window`. The window
  must cover the fire's records and be at most 28 days (the shortest month).
- **Pilot (owner decision 2; N-7; §12.1 S3):** `_b4_fence.py::pilot_equality_problems` and the pins' `phase`; a
  confirmatory verdict names its `MODEL_CHOSEN` pilot, which the gate judges, whose pins it binds by sha, and which
  precedes it on the ledger (`_evidence_b4.py::_pilot_problems`, `_pilot_ledger_problems`).
- **Across fires (§12):** `_evidence_b4.py::_void_problems` over every fire on the ledger at the fetched tip
  (`_b4_attempts.py::read_ledger_fires`), against the owner's registry `voids` on the merge-base.
- **Obligations (§4; N-1, N-2):** `lint_bf2_obligation.py::Obligation` reads the cross-kind block (`kinds`,
  `status`); for B4 the strictest obligation of the verdicts whose fire is not voided (`_b4_obligation`, §12), for B1
  the newest; `status: DROPPED` requires exactly DROPPED; `INCOMPLETE` and `NO_HEADROOM` oblige nothing. The tighten-only rule covers `kinds` and `status` (`obliges_change_problems`).
  `lint_bf2_obligation.py::b4_append_only_problems` keeps every B4 verdict by `(fire_id, value)`;
  `b4_voids_problems` keeps the registry well formed, append-only and in PRs of its own.
- **Row `ts` (§6):** `benchmark_cross_session.py::_set_b4_row_ts` (the child's start) and the failed-row launch time;
  `build_record` is unchanged.
- **Tests:** `tests/unit/test_b4_prereq7_gate.py`, plus the stamped-tip reader test in `tests/unit/test_b4_attempts.py`.

### 11.1 Code review round 1 (executor, architecture, wire integrity), folded

- **On main (both DO-NOT-MERGE).** N-5 read as "judge against `pins.commit`" made the first-parent check vacuous:
  `pins.commit` is on its own line. The rule now requires `pins.commit` on the MERGE-BASE's first-parent line, at or
  after the version boundary, before anything else, and only then judges the rows against `pins.commit`. N-5's text
  is corrected to say so.
- **Pins and pilot on main.** The pins, the pilot verdict and the pilot's pins are read at the merge-base, so nothing
  the verdict is judged by can land in its own PR; `pins.ledger_root` must be OB17's root (`_evidence_b4.LEDGER_ROOT`).
- **The window is bound to the ledger,** not only the rows: it starts no later than the first block-open record's
  `utc` (plus 300 s for the push) and ends no earlier than the stamped tip's commit. Row times must be finite.
- **The pilot comes first:** its window ends before the confirmatory window starts. (Round 1 also required exactly one
  `MODEL_CHOSEN` pilot; owner decision 9 replaces that with the pilot sequence, §11.4.)
- **Acks fail closed:** an ack whose `fire_id` is not `all` or a `b4_` id, or a bypass ack with no known `ref`,
  refuses; main's settings checker must hold #1982's ack rules, so no verdict counts before #1982 is merged. Each
  kind's incomplete value (`INCOMPLETE`, `INCOMPLETE (pilot)`) is the one an ack leaves standing.
- **Tighten-only:** a block with no `kinds` is its own kind's ordering, and a cross-kind block must include its own kind.
- **Known and accepted:** an acked `NOT_ISOLATED` still obliges `DROPPED` (under §12 acks free nothing) until the
  owner voids its fire. Also accepted: the `fire_id` pattern and the ISO parser exist in both this branch and #1982's checker; they are
  folded into one when the two branches meet.

### 11.2 Round-3 correction to N-8 (executor review 6)

The pilot-equality check keeps `commit` equal (one commit across both fires, OB10), so the confirmatory pins name a
commit that predates the pilot. The freeze amendment, which names the confirmatory pins' sha and is written after
the pilot, therefore cannot be in the prereg at `pins.commit`, and no commit can contain the sha of pins that name
that same commit. N-8 is corrected: the amendment must be on main before the confirmatory fire's first ledger push
(its commit time at or before the window's start), checked by the 7b analyzer against main, and the confirmatory data
file is judged by `lint_prereg_precedes_data` against that scoped amendment as before.

### 11.3 What 7b must stamp (wire review)

A single-object `.json` under the data root, through `stamp_verdict`: `kind` (by value; the pins' `phase` must match),
`verdict`, `data` = `<data root>/<fire_id>.jsonl`, `data_sha256`, `scope` = `{"all_rows": true}`, `mock: false`,
`provenance` (on main, clean, no `allow_dirty`), `fire_id`, `pins` + `pins_sha256` (on main), `ledger_tip` (40-hex),
`ledger_window` = exactly `{start, end}` with explicit offsets and at most 28 days, where `start` = min(the first push's
activity time, the earliest record `ts`) and `end` = the live activity read's time; the activity head id goes in a
key of its own. A confirmatory verdict adds `pilot_verdict` = `{path, sha256}`.

Not in 7a: the analyzer and the verdict's stamps (`fire_id`, `pins`, `pins_sha256`, `ledger_tip`, `ledger_window`,
`pilot_verdict`, which `_evidence_b4.STAMP_KEYS` names), the live activity read, and the prereg's pre-data
amendments: all 7b (§8).

### 11.4 Owner decisions 6–9 (2026-12-17) and code review round 2, folded (superseded by §12)

Raised by round 1's architecture review (S4: re-firing until success is optional stopping across fires), then
reshaped by round 2, which found that the first build (ordering by each verdict's stamped window, and the lint by
data time) let the two layers name different "first" fires when fires overlapped, let a verdict back-date its own
window, ignored a fire that ran with no committed verdict (fail open), and locked T1-2 for good after any re-fire that
needed a new pilot. The owner's answers (§0, 6–9) are built as:

- **Order by the ledger.** A fire's place is its first block-open push on the append-only ledger, read at the stamped
  tip for every fire (`_b4_attempts.py::read_ledger_fires`, `_evidence_b4.py::fire_span`); no verdict stamp moves it.
- **Overlap refuses** (`_cross_fire_problems`): a judged confirmatory verdict is refused when another fire's span
  (its pushes, extended to its verdict's stamped window end) meets this fire's, with 300 s of slack each way; equal
  starts overlap.
- **Every earlier fire blocks** (`_earlier_fire_problems`) unless it has a committed verdict that is a pilot's, or
  `INCOMPLETE`/`NO_HEADROOM`, or freed by an ack in its stamped window (`freed`; an undatable window frees nothing).
- **Pilot sequence** (`_pilot_sequence_problems`): the named pilot is the latest `MODEL_CHOSEN` pilot to start before
  the fire; each later choosing pilot needs a confirmatory fire since the one before (a judged one there already
  refuses this fire), and keeps its `llm_config` unless the last fire between was `NO_HEADROOM`, when it must change.
  OB5's candidate order itself is the pilot analyzer's (7b), not checked here.
- **The obligation lint takes the strictest** (`lint_bf2_obligation.py::_b4_obligation`): `DROPPED` if any unfreed
  `NOT_ISOLATED`, else narrow (due from the latest such data time) if any unfreed `ISOLATED_FLOOR_MATCHED`. It needs
  no ordering, so it can never be looser than the verdict the gate lets stand; a committed later judged verdict (which
  the gate refuses) only tightens it, and T1-2 waits. B1 keeps newest-decides.
- **Round 2's test gaps:** the version-boundary half of the on-main check, the pilot read at the merge-base, one
  undatable ledger record beside a good one, a non-finite row `ts`, and an unhashable stamp now each have a test that
  fails when the check is deleted.

## 12. Redesign after code review round 3: the owner's voids registry (owner, 2026-12-17)

**Why.** Three review rounds each found new failure classes in the multi-fire rules (§11.4), not fewer bugs in one
place: the CLAUDE.md divergence trigger. The audit's finding: the gate was deciding a stopping rule across fires from
inputs that can lie. Acks were read as *freeing* (a malformed or unrelated ack freed every fire). Verdicts that no row
cites were trusted unjudged. Writer clocks ordered fires. The pilot rules compared the wrong pin and could be
sidestepped. The owner chose (AskUserQuestion, both recommended): **"Owner voids registry"** and **"Late void: allowed
only as override"**. §12 supersedes §0 items 7–9 and §11.4's mechanisms; decision 6's intent is kept.

**The rule.** A confirmatory B4 verdict with a judged value counts only if every fire on the B4 ledger, read at the
FETCHED tip, is one of:
- this verdict's own fire;
- the fire of its named pilot (the `MODEL_CHOSEN` pilot verdict, bound as before: on main by sha, judged established,
  window before this fire, pins equal but for the pilot-free keys);
- voided by an entry in `docs/experiments/b4_fire_voids.json` on the MERGE-BASE.

**The registry** (shape corrected by §12.1: exactly `{fire_id, reason, decided}`, no `override`). ~~`{"_format_version": "1.0", "voids": [{"fire_id", "reason", "decided", "override"?}]}`~~:
- `fire_id` is a b4_ id;
- `reason` is a non-empty string;
- `decided` is an ISO date;
- ~~`override: true` is required when the voided fire has a committed judged confirmatory verdict~~ (§12.1: every
  void is an override);
- no other keys; one entry per fire.

The registry is read at the merge-base only, so a void added in the same PR supports nothing. It is append-only: every
entry at the merge-base is unchanged at HEAD (`lint_bf2_obligation.py`, beside the B4 verdicts' append-only rule). A
void naming this fire or its named pilot refuses the verdict. A malformed registry refuses every B4 verdict and fails
the lint. Its trust is the merged PR's review, like the pass table's.

**What goes.**
- Ordering by clocks, overlap, "earlier/later": any other fire, concurrent or not, must be voided.
- Acks as freeing: acks only REFUSE, never free (`_ack_problems`); since the #1982 fold delta round they refuse the
  fire whose window holds their `at`, whatever fire they name (§2.3 item 2).
- The pilot sequence and its model rule. A re-pilot means voiding the old pilot and the fire between, and §0 item 9's
  model rule ("keep it unless `NO_HEADROOM`") is the owner's check when writing those voids, not code.
- `_cross_fire_problems`, `_earlier_fire_problems`, `freed`, `_pilot_sequence_problems`.

**The lint.** The B4 obligation is the strictest of the obliging verdicts whose fire is not voided at the merge-base
(DROPPED over narrow; narrow's due date from the latest such data time). In the honest flow exactly one confirmatory
fire is unvoided. A committed later verdict tightens until the owner voids it: recoverable, never looser than the
gate.

**Inputs and how each could lie.**
- **The ledger at the fetched tip.** Append-only and root-pinned (OB17). A fire pushed after the analyzer's stamped
  tip is still seen. A fetch failure refuses.
- **The registry.** Read at the merge-base and append-only. A same-PR void, an edited reason, or a dropped entry
  fails. A forged entry needs a merged PR (review).
- **The named pilot.** Bound by sha at the merge-base and judged; unchanged from §11.1.
- ~~**Committed verdicts** decide only whether a void needs `override`.~~ (§12.1: they decide nothing about voids.)

**7b owes.** A verdict for every fire it analyzes. For a fire that will not count (crashed, dry run, unused pilot, a
re-fire's predecessor), it owes nothing in code; the owner adds a void.

### 12.1 Design pass on §12, folded (owner, 2026-12-18)

The adversarial design pass found one DO-NOT-BUILD. Whether a void needed `override` depended on whether a verdict
was committed, which the operator controls: run a fire, see a bad result, never commit its verdict, void it plainly,
re-fire. The owner chose (AskUserQuestion, both recommended) **"Every void is an override"** and **"Whole B4
ledger"**. So:

- **Every entry is an override.** The registry entry is exactly `{fire_id, reason, decided}`, with no `override` key:
  every void is the owner's committed exception, whatever the voided fire's verdict. The late-void answer of §12
  becomes moot. Nothing depends on what was or wasn't committed (D1), and nothing is classified at a point in time
  (S1).
- **The whole ledger, at the fetched tip.** Any later push to `b4-fire-ledger` must be voided before the T1-2 row can
  be edited again. That includes a re-validation fire, so RE-VALIDATED always needs a void of the earlier result:
  decision 6 taken literally, accepted (S2).
- **The pilot by the ledger, not stamps (S3).**
  - The pilot fire's last block-open push must precede this fire's first one (fetched tip).
  - Both fires' records at the fetched tip must equal their records at each one's stamped tip, so no block was pushed
    after either was analyzed.
- **Only the owner signs it, mechanically (N4).** A PR that changes the registry changes nothing else (the lint),
  so every void lands as its own reviewed PR.
- **On a push, each merged PR is judged on its own** (round 4): the lands-alone rule reads `_lint_git.push_units`,
  as the other push-range lints do, so a void PR followed by an unrelated merge does not leave main red.
- **"Push" means the box-written `utc`** of the block-open records, the same trust the rows carry; the pilot order
  compares them (round 4 NIT).
- **The registry's shape is frozen at 1.0.** Append-only plus lands-alone leave no migration path short of a bypass,
  and a malformed registry on main would fail every PR the same way: a shape change is a new file and a code change
  together, by an owner-approved bypass (round 4).
- **Accepted, not built:**
  - **N1.** A void may name a fire that is not on the ledger. It voids nothing, and the lint cannot fetch the ledger.
  - **N2.** A `fire_id` is reused only under one pins identity (`fire_problems`); a void covers every run under it.
  - **N3.** A ledger rewind after the window, read by a fresh runner, stays the OB17 residual.

### 12.2 Code review round 4, folded (owner, 2026-12-18)

No DO-NOT-MERGE; every finding failed closed. Folded: the push-range lands-alone rule (§12.1), every B4 verdict
refused on a malformed registry, the stale §12 text, and tests for the checks no test failed without (the cache key,
each ledger read failing alone, the registry's format version, non-string fields, a compact date). The owner chose
(AskUserQuestion, recommended) **"Demote it"**: a row citing a B4 verdict whose fire is voided on the merge-base must
sit below PARTIAL (`lint_bf2_obligation.py::_voided_support_problems`), due from the PR after the void, so a row
never stands on evidence the owner set aside; re-validation re-earns it.

Round 5 (one delta reader on the round-4 folds) found two fail-opens, folded: on a push, a rebase-merged PR's
commits are one unit (grouped by PR, as `changelog_fragments.py::range_violations` does), and the demotion reads the
merge-base row's citations too, so dropping the voided citation without re-dating keeps the obligation (a re-dated
row is exempt: the gate then demands new support). **Order:** the demotion is due from the PR after the void, and
every PR fails until it lands, so the owner lands the demotion straight after the void (or first).
