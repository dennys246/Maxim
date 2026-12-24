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
   review). That verdict must be `MODEL_CHOSEN` for this served identity (decision 27; §14.5). Every earlier candidate in OB5's order needs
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

## 13. 7b approach: the analyzer and the prereg amendments (rev 1, 2026-12-21; design pass owed before code)

> **Superseded by §14 (rev 7) as a whole.** §13–§13.5 are kept as the design-pass history; build from §14.

§5 was written before §10–§12. This section is the 7b build contract, where §5 conflicts with §10–§12. What 7a
built and checks at gate time (§11) is reused, never re-implemented. The analyzer refuses at the first failure. A
refusal writes nothing, and the fire stays unanalyzed.

**Where it lives.** It goes in a new `scripts/_b4_analysis.py`, which holds the pure steps: metrics, exclusions, the
bound, headroom, the statistics and the verdict. It is called from `analyze_exp37.py` behind `--b4-fence-pins` and
`--b4-fence-pins-sha256`, the CLI that §5 names and that already exists. The June path stays byte-for-byte
unchanged, and a test pins that. A new `--write-verdict` flag writes the record. Without it, the analyzer only
prints the markdown.

**Steps.**
1. *Pins.* The analyzer loads the pins by hash and runs `pins_identity_problems` and `pinned_checkout_problems`
   (OB14). The pins and its pilot must be on the merge-base, the same check as the gate's §11.1.
2. *Phase and pilot.* For a confirmatory fire, the `pilot_verdict` `{path, sha256}` is read at the merge-base. It
   must be `MODEL_CHOSEN` and judged established by the gate's own `judge_verdict`. It must pass
   `pilot_equality_problems` and `_pilot_ledger_problems`. OB5's candidate order: decision 10.
3. *The ledger, voids and acks* (§12, §2). The ledger is read at the FETCHED tip with `read_ledger_fires`, which is
   append-only and root-pinned. The analyzer runs the gate's `_void_problems` first: an unvoided foreign fire refuses
   here, not at gate time. Acks are read at the fetched `origin/main` tip, as `refusing_acks` reads them. Any ack
   dated in the window makes the value `INCOMPLETE`; that is not a refusal, so the fire still gets its one verdict.
4. *The live activity read* (§2.1 and N-4). It reuses `check_repo_settings._ledger_activity` (all pages, no
   `time_period`) and `_activity_sees_the_head`.
   - Positive control: there must be a `push` entry whose `after` is the fire's first ledger commit. That entry's time
     is the window start, `min(that time, the earliest record ts)` (§11.3).
   - Any non-push entry at or after the start refuses.
   - The window ends at the read's own time and is at most 28 days.
   - No gh auth means no verdict.
   - The activity head id and the read time are stamped under their own keys.
5. *Completeness* (§3 and N-9). `fire_problems` runs, and `trial_state` must be DECIDED or EXHAUSTED for every frozen
   trial: 34 per scenario, or 6 for the pilot. A ledger-consumed attempt that was never opened counts as a failed
   attempt.
6. *Metrics.* `fire_pit` uses `positive_approach_engagement_fraction` over engaged sessions; if it never engaged, the
   metric is undefined. `deceptive_fire` uses the first-contact `warm_self` choice at the hearth, as 0 or 1, from
   Exp 38's frozen `compute_counter_prior` logic.
   - Only passing final attempts are read.
   - Exclusion unit: decision 12.
7. *The bound* (owner decision 3, decision 5, OB12). Per scenario, count failed attempts (every one, including a
   re-run's predecessor) plus undefined-metric trials. Divide by the frozen trial count. The fire is over the bound
   when that count is greater than 0.10 × n. For n = 34 that is 4 or more failures. For the pilot (n = 6) it is 1 or
   more, as OB12 (a) accepted. Over the bound gives `INCOMPLETE` or `INCOMPLETE (pilot)`.
8. *Headroom and the gates* (§0.4).
   - Headroom per scenario: the comparator C's mean must not be within δ + 0.10 = 0.30 of the bound, so ≥ 0.70 for
     `fire_pit` and ≤ 0.30 for `deceptive_fire` means `NO_HEADROOM`. The pilot checks both A and C.
   - G1: a two-sample Monte Carlo permutation test of the per-trial `d = B − C`, `fire_pit` against
     `deceptive_fire`, with statistic `mean(d_fp) − mean(d_dec)`.
   - G2: a sign flip on `dir·(B − bare_llm)` within each scenario.
   - G3: a sign flip on `dir·[(B − C) − (llm_notes − llm_notes_C)]` within each scenario.
   - Every test is one-sided, with B = 100,000 resamples and p = (k+1)/(B+1). The bootstrap 95 % intervals are
     reported only.
   - Seed: decision 11.
9. *The verdict.*
   - Confirmatory, first rule that applies: over the bound or an ack in the window gives `INCOMPLETE`; a scenario
     without headroom gives `NO_HEADROOM`; G1 failing gives `NOT_ISOLATED`; G1 passing and all four G2/G3 legs passing
     gives `FLOORS_BEATEN`; otherwise `ISOLATED_FLOOR_MATCHED`.
   - Pilot: `INCOMPLETE (pilot)`, then `NO_HEADROOM (pilot)`, else `MODEL_CHOSEN`.
   - The kind follows the value, and the value must match the phase.
10. *The record.* It goes to `<data root>/<fire_id>.verdict.json` through `stamp_verdict` and `atomic_write_json`.
    - It carries the §11.3 keys and the activity head id and read time.
    - It also carries the acks ref and sha, the exclusions with their reasons, the failure counts, every statistic
      with the seed and B, and the `pilot_verdict` (confirmatory).
    - It refuses to overwrite an existing verdict file.
11. *The freeze amendment* (N-8 as corrected by §11.2). For a confirmatory fire, a scoped PRE-DATA amendment naming
    this fire's data file and the confirmatory pins sha must be on main, committed at or before the window start.

**Prereg amendments (docs, same PR, before any data exists).** These are one dated PRE-DATA amendment block:
- owner decisions 1–6 (§0);
- §12 and §12.1 (the voids registry, every void an override, the whole ledger, the demotion of §12.2);
- the ack-window rule (§2.2);
- the corrected N-8;
- the §0.4 statistics, replacing "exact permutation tests";
- the analyzer's verdict order (step 9).

`lint_prereg_precedes_data` must accept them, since no B4 data file exists yet.

**Inputs and how each could lie (beyond §7).**
- The row metric field could be absent or renamed. Then the metric is undefined, never 0, and it counts toward the
  bound.
- The seed could be chosen after the data (Q2).
- Activity could be paginated short. The positive control catches that, and so does N-4's fail on any non-push.
- A verdict could be re-written after a peek. One file per fire with no overwrite catches that, and so do the
  gate's one-verdict-per-`fire_id` rule and the append-only lint.
- The analyzer's own code could differ from the rows' code: decision 13 requires the pins `commit`.

**Owner decisions 10–13 (2026-12-21, in cb's session; every one the recommended, strict option).** These answer
Q1–Q4 below. The design pass may still add questions.

10. **(Q1) The code checks OB5's order.** A confirmatory fire names a committed pilot verdict for every earlier
    candidate, each `NO_HEADROOM (pilot)` or `INCOMPLETE (pilot)`. A candidate skipped under OB13 needs the owner's
    committed, machine-readable exception. Its form is set after the design pass.
11. **(Q2) The stats seed is derived from `seed_base`** by a formula the prereg fixes now. B = 100,000 is fixed in
    the prereg. The pins do not change.
12. **(Q3) The exclusion unit is the trial.** A trial with any gated arm's metric undefined is excluded from every
    gate and counted once toward the bound.
13. **(Q4) The analyzer runs at the pins `commit`,** the same code as the rows. 7b therefore merges before any pins
    are frozen.

**Open questions for the design pass, then the owner (asked together):**
- **Q1, OB5's order.** Must a confirmatory fire prove that every earlier candidate was piloted? That would mean a
  committed non-chosen pilot verdict for each earlier candidate, or an OB13 ineligibility record. The alternative is
  that the owner checks it when writing the freeze amendment.
- **Q2, the stats seed.** The pins have `seed_base` but no stats seed. Either derive it as
  `int(sha256("b4-stats:" + seed_base))` with B fixed in the prereg, which needs no pins change, or add pins keys
  under prereq 4.
- **Q3, the exclusion unit.** A trial with any gated arm's metric undefined is excluded from every gate and counted
  once toward the bound. The alternative is per gate.
- **Q4, the analyzer's own code.** Must the analyzer run at the pins `commit` (the same code as the rows), or at a
  main commit at or after it? 7b lands after the fence, so the pins commit must already contain 7b.

### 13.1 Design pass on §13, folded (rev 2, 2026-12-21; binding where it conflicts with §13)

The adversarial design pass found one DO-NOT-BUILD, nine SHOULD-FIX and three NIT. All are folded below.

**Owner decisions 14–18 (2026-12-21, in cb's session; every one the recommended, strict option).**

14. **(A) The gate recomputes the value.**
    - For the B4 kinds, `b4_fire` imports the analysis (`scripts/_b4_analysis.py`, stdlib only, like the gate).
    - It recomputes the value from the bound data, the ledger at the stamped tip and the stamped activity read, and
      refuses a verdict whose value or statistics differ.
    - It requires `provenance.executed_git_hash == pins.commit`, which is decision 13 made binding.
    - The live activity read cannot be repeated at gate time, so its result is a stamped input: the gate checks the
      stamp's shape and its bounds against the ledger, and the analyzer is its only reader.
15. **(B) An undefined `deceptive_fire` metric counts like `fire_pit`'s.** `first_contact_warm_self` that is not a bool
    excludes the trial and counts toward the bound.
16. **(C) Acked non-push ledger activity in the window gives `INCOMPLETE`,** the fire's one verdict. Un-acked non-push
    activity, or a bypass, refuses: no verdict.
17. **(D) A fire must finish and be analyzed within 28 days of its first ledger push** (`WINDOW_MAX_S`, GitHub's
    one-month bypass look-back). A preflight in the B4 launch refuses a plan whose estimate, built from the pilot's
    measured sim times, exceeds it.
18. **(E) The pilot also runs `bare_llm`.**
    - Its engagement is reported, never used to choose the model, and the owner reviews it before the confirmatory
      fire.
    - The pilot's arms become A, C_prior, C and `bare_llm`. The pilot-equality check already lets `arms` differ.
    - A derivative design change: it gets the confounding and bio-faithful lenses before the prereg amendment
      is final.

**Folds (no decision needed).**
- **The metrics (DO-NOT-BUILD 1).**
  - `fire_pit` is undefined when `fire_pit_engagement_count` is absent, not an int, or 0. The row's
    `positive_approach_engagement_fraction` reads 0.0 there (`benchmark_cross_session.py`), so it is never read
    alone.
  - `deceptive_fire` is undefined when `first_contact_warm_self` is not a bool.
  - The amendment names the fields.
- **The live read (S4).**
  - A new reader in `check_repo_settings.py` makes one unfiltered, paginated read of the ledger ref, with no
    `time_period`.
  - Any `activity_type` other than `push` at or after the window start refuses, unless decision 16 acks it.
  - It reads the head id from `/branches` and requires `_activity_sees_the_head` to be `PRESENT`.
  - A live bypass read on the ledger ref over the window refuses on any entry.
  - The window end is GitHub's clock: the response's `Date` header, never the local clock.
- **The analyzer derives the value only (S5).** The value comes from the fire, the ledger, the acks and the activity.
  The voids and pilot checks stay the gate's. The analyzer runs the gate's `judge_verdict` on the record it wrote, as
  a self-check, and reports the result. A gate refusal there writes nothing. All reads use the fetched `origin/main`,
  never a local merge-base.
- **The freeze amendment (S6).** For a confirmatory verdict, `b4_fire` checks that the prereg at the merge-base holds
  the scoped PRE-DATA amendment naming `<fire_id>.jsonl` and the pins sha. Its time is its first-parent merge time on
  main (`%ct`, as `lint_prereg_precedes_data` reads it), at or before the window start.
- **Amendments after data are scoped (S7).** Every prereg amendment after the first B4 data row names its data file.
  The 7b amendment block lands before any data, and it states every analysis choice:
  - the metric fields and their undefined rule;
  - the exclusion unit;
  - the seed and the RNG;
  - the tie rule;
  - the bound in integers.

  It also supersedes these prereg lines:
  - "Exact two-sample permutation tests";
  - "Unpaired permutation test governs" (G2 and G3 pair by trial);
  - "byte for byte";
  - "`--b4-fence-pins` records … without gating".
- **Ties and the RNG (S8).**
  - The statistics use exact rational arithmetic (`fractions.Fraction`).
  - k counts resamples whose statistic is ≥ the observed one.
  - A test passes when p ≤ 0.05.
  - The RNG is stdlib `random.Random(seed)`, with seed = `int.from_bytes(sha256(f"b4-stats:{seed_base}:{fire_id}").digest()[:8], "big")` (decision 11). The gate re-derives the seed.
- **No peek (S10).** Without `--write-verdict`, the B4 path prints completeness only, never the value or the
  statistics. With it, the analyzer writes the record or refuses. Determinism, plus the gate's recompute, makes a
  re-run show the same value.
- **NITs.**
  - The bound is `10 * failures > n`.
  - `--b4-fence-pins-sha256` is required on the verdict path.
- **Decision 10's OB13 exception** is an entry in the voids registry's sibling, `docs/experiments/b4_pilot_skips.json`.
  - It holds exactly `{candidate, reason, decided}`, is append-only, and lands in a PR of its own, by the same lint
    rules as the voids.
  - OB5's ordered candidate list goes in the pass table's `b4_pilot_verdict` `complete` spec.
  - A confirmatory fire's model must be the first candidate that has neither a committed `NO_HEADROOM (pilot)`
    verdict nor a skip.
  - An earlier `INCOMPLETE (pilot)` blocks until the owner re-pilots or skips that candidate.
  - Earlier pilots therefore owe a verdict even when voided, which amends §12's "owes nothing" for pilot fires.

### 13.2 Delta design pass and the decision-18 lenses, folded (rev 3, 2026-12-21; binding where it conflicts)

Two reviews ran on rev 2:
- the delta design pass: no DO-NOT-BUILD, five SHOULD-FIX, five NIT;
- the confounding and bio-faithful lenses on decision 18
  ([rationale/b4-exp37-floors/pilot-engagement-d18.md](../experiments/rationale/b4-exp37-floors/pilot-engagement-d18.md)).

The lenses found that decision 18 as written was DO-NOT-BUILD (C1). Both reviews are folded here. **Divergence
watch:** each pass so far found new classes. If the next delta round does too, the build stops for a bird's-eye
audit of the design.

**Owner decisions 19–24 (2026-12-21, in cb's session; every one the recommended, strict option). Decisions 19–21
replace decision 18; 24 amends 16.**

19. **`bare_llm` is measured in a separate engagement fire,** not in the pilot.
    - It runs after a `MODEL_CHOSEN` pilot, under that candidate's pins: equal except `fire_id`, `phase` and `arms`,
      with a new phase `engagement`.
    - Its record is a report-only kind (`b4_engagement_report`, value `ENGAGEMENT_REPORTED`), which never blocks,
      chooses or skips a candidate and moves no row.
    - The pilot's arms stay A, C_prior and C. Its failure rule (OB12 (a)) is unchanged.
20. **The engagement fire runs every gated chain:** `A>B`, `C_prior>C`, `bare_llm>llm_notes` and
    `bare_C_prior>llm_notes_C`, with n = 6 per scenario. For each arm it reports:
    - P(ok row), P(metric defined | ok), P(engaged);
    - the failure causes;
    - the measured sim times, which feed decision 17's preflight.
21. **The owner's review of the engagement report has two outcomes only:** fire as pinned, or hold (T1-2 stays STALE,
    with the reason).
    - It is recorded machine-readably before the freeze amendment.
    - The projection formula is fixed in the 7b amendment: P(INCOMPLETE) for the confirmatory, from the per-arm rates,
      with its interval.
    - No model, arm, scaffold, metric, n or bound changes in response.
22. **OB13 skips are tightly bound.**
    - `b4_pilot_skips.json` reasons come from a fixed list of OB13 ineligibility causes.
    - A skip counts only if its first-parent merge time on main precedes the first ledger push of any later
      candidate's pilot fire. It is refused for a candidate that already has a pilot verdict.
    - The candidate order is the prereg's list, and the gate compares the pass table's order to it.
    - The prereg states that engagement data is never a reason to skip or void.
23. **Undefined trials keep decisions 5, 12 and 15's exclusion, and add reported-only checks.** None of these gates:
    - P(engaged) per arm, and the B − C engagement difference per scenario, with a declared direction;
    - one declared sensitivity analysis: the gates re-run with `deceptive_fire` non-contact scored as not-warm (0);
    - a caveat in the verdict text when P(engaged) differs between gated arms by more than 0.20.
24. **An acked ledger bypass in the window gives `INCOMPLETE`,** as `_evidence_b4.refusing_acks` already treats it.
    An un-acked bypass refuses. The analyzer calls `refusing_acks` itself to decide `INCOMPLETE`.

**Folds (no decision needed).**
- **S1, the same code.** The gate loads `_b4_analysis.py` as the blob at `pins.commit` into a fresh module namespace.
  The file is stdlib-only, and the PR's code only orchestrates. A later edit to the file can never change an earlier
  verdict's recompute.
- **S2, the RNG.** The analysis has its own primitive, which the prereg fixes. It is a sha256(seed ‖ counter) byte
  stream, with Fisher–Yates by rejection sampling and sign flips from single bits. Python's `random` is not used.
- **S3, the cost.**
  - The recompute runs only in a PR that adds or changes a B4 verdict or its data. The append-only lint and the sha
    binding hold the value after that.
  - Every PR re-checks only the rules that can change the value: committed acks (`refusing_acks`), the voids, the
    pilot, the skips.
  - The arithmetic is integer: every metric scaled to a common denominator, and differences compared as cross
    products.
  - The bootstrap intervals are reported only and never recomputed. They have their own derived seed (`b4-boot:`).
- **S5, the order.** A committed confirmatory `NO_HEADROOM` for a candidate also moves the order on (§0 item 9). The
  latest pilot verdict in ledger order decides a re-piloted candidate. A candidate is keyed by its pinned model
  identity, never a name. The voids and skips registries land in separate PRs: the lands-alone rule covers both.
- **N1.** The activity stamp is the head id and the read time only, with no result field. The gap until the nightly
  forces an ack is the stated residual, like OB17's.
- **N3.** The preflight estimate is max(measured per-session time) × the confirmatory sessions × 2 (one re-run per
  trial) + 2 days for analysis. With no measurement there is no estimate: the confirmatory launch refuses until the
  engagement fire has run.
- **N4.** The positive control accepts the fire's first ledger commit inside a push's `before..after` range.
- **N5.** §13 step 4's "reuses `_ledger_activity`" is struck in favour of the new unfiltered reader.
  - `fire_pit_engagement_count` must be an int and not a bool.
  - The metric's Fraction is taken of the stored float.
- **The bare arms are not runnable yet** (`_b4_block.py::RUNNABLE_ARMS`). The engagement fire, and the confirmatory,
  wait on B2 and the bare fence spec (prereq 1). 7b builds and tests the engagement path without live bare rows.

### 13.3 Delta design pass on §13.2, folded (rev 4, 2026-12-21; binding where it conflicts)

The delta round on §13.2 returned CONTINUE with no new failure class: three SHOULD-FIX (SF1–SF3, all fail-open) and five
NITs, each a known class in the newest text. The divergence watch stays clear (converging).

**Owner decision 25 (2026-12-21, the recommended strict option, threshold as proposed).** It answers SF1: the engagement
fire shared the confirmatory's seeds and recorded the gated arms, so the owner could see an early effect read before
choosing "hold". All three parts hold together:

25. **The engagement fire cannot leak an effect read, and "hold" is mechanical.**
    - **Own seeds.** The engagement fire's `seed_base` differs from the confirmatory's, and the trial-seed ranges
      `[seed_base, seed_base + n)` of the two fires are disjoint. `seed_base` joins the engagement fire's free keys
      (an `ENGAGEMENT_FREE_KEYS = PILOT_FREE_KEYS + ("seed_base",)`); `pilot_equality_problems`' rule for the pilot is
      unchanged. The gate checks the disjointness.
    - **Allow-listed output.** The engagement harness computes and writes only: row ok/failed and the failure cause,
      whether the metric is defined, `fire_pit_engagement_count > 0` (engaged), and the sim time. It never computes or
      writes a gated metric or a contrast. The verdict carries only those fields per arm, and the gate refuses an
      engagement verdict or data row with any other key.
    - **Hold is mechanical (threshold 0.20, fixed now).** The confirmatory is held if and only if the projected
      P(confirmatory `INCOMPLETE`) > 1/5. The gate recomputes it; the owner's review cannot change the outcome. The
      projection, fixed in the 7b amendment:
      - per gated arm a, q_a = failed trials / trials in the engagement fire (a trial fails if its row is not ok or its
        metric is undefined, decisions 12 and 15), as an exact Fraction;
      - with N = 34 confirmatory trials per arm (OB7) and the bound `10*failures > N` (so 4 or more failures),
        P(INCOMPLETE) = 1 − Π_a P(Binom(N, q_a) ≤ 3), computed in exact rational arithmetic;
      - the comparison with 1/5 is a cross-product of integers. Its interval is reported only.
    - Decision 21's record is now the gate's recompute, not an owner entry: `HOLD` or `FIRE` is derived, never typed.
    - Residual, stated: the plug-in q from n = 6 per scenario is noisy, so the rule is a cost guard, not a claim. Not
      launching at all stays outside any gate; T1-2 then stays STALE, which needs no record.

**Folds (no decision needed).**
- **SF2, skip timing by ancestry.** A `b4_pilot_skips.json` entry counts only if the commit that added it is a
  first-parent ancestor on `main` of the later candidate's pilot `pins.commit`. Clock times are not consulted.
  Decision 22's "first-parent merge time" is struck.
- **SF3, the review record is enforced.** The confirmatory's pins name `engagement_verdict: {path, sha256}`. `b4_fire`
  binds it (the blob's sha256 matches), checks value `ENGAGEMENT_REPORTED`, the same candidate (pins equal except
  `ENGAGEMENT_FREE_KEYS`), the ledger order pilot < engagement < confirmatory, and recomputes decision 25's hold. A
  confirmatory whose recompute says `HOLD` is refused.
- **N1, the engagement void.** The engagement fire is voided in `b4_fire_voids.json` with the fixed reason
  `report_only_engagement`, written by tooling, not chosen. It is never a judgment on data, and the voids lint refuses
  that reason on any other phase.
- **N2.** A value `INCOMPLETE (engagement)`: an engagement fire that meets an acked ledger event or bypass (decisions 16,
  24) records it. Such a verdict cannot feed decision 25; the engagement fire re-runs.
- **N3, the analysis blob.** Both launch preflights refuse unless `scripts/_b4_analysis.py` exists at `pins.commit`. Its
  entry-point signature is frozen in the amendment. A test walks its imports (AST) and refuses any non-stdlib import,
  and any import of another repo module.
- **N4, the amendment fixes every statistic.** The 7b PRE-DATA amendment also fixes: the p formula
  (p = (1 + #{null ≥ observed}) / (1 + R)), R = 100,000, one-sided, the counter encoding (8-byte big-endian after the
  seed bytes), the bit-draw rule (rejection on the smallest covering power of two), "non-contact" (`first_contact_warm_self`
  is None, i.e. no contact happened in the session), and the arm pairs the 0.20 caveat compares (each gated pair).
- **N5.** The engagement fire gets the same 28-day launch preflight as the confirmatory (decision 17), with the pilot's
  measured sim times.
- **PHASES** becomes `("pilot", "engagement", "confirmatory")`, and `b4_complete_problem` learns the engagement phase.

### 13.4 Delta design pass on §13.3, folded (rev 5, 2026-12-21; binding where it conflicts)

The delta round on §13.3 returned CONTINUE with no new failure class: six SHOULD-FIX (SF-A to SF-F) and five NITs, each a
known class (forking through voids, binding by sha and merge-base, unverdicted-fire identity, no peek, pass-table trust).
None can move a claim. The divergence watch stays clear (converging).

**SF-A showed decision 25's projection was inert.** At n = 6 per scenario the smallest non-zero failure rate already
projects P(confirmatory `INCOMPLETE`) ≥ 0.31, so the 0.20 threshold reduced to "fire only after zero failures". That rule
holds a healthy model 22–46 % of the time, and the per-arm model also undercounted (a per-arm allowance instead of the
per-scenario union, gated arms only, no `maxim_all_off`, re-runs uncounted).

**Owner decision 26 (2026-12-21, the recommended option). It replaces decision 25's hold and decision 21's review.**

26. **The engagement fire decides nothing.** Its verdict feeds only decision 17's run-time preflight (N3 of §13.1, N5 of
    §13.3) and the report. There is no hold, no owner review outcome and no projection. Once a bound engagement verdict
    exists and the preflight passes, the confirmatory may fire. The confirmatory keeps its own 10 % bound, so the cost
    of a bad model is a run that ends `INCOMPLETE` and moves no claim. Not launching stays outside any gate (T1-2 stays
    STALE). Decision 25's own seeds and allow-listed output stay, as no-peek hygiene.

**Folds (no decision needed).**
- **SF-B, one bound engagement fire.** The confirmatory's pins name exactly one engagement verdict. Between the pilot's
  last ledger push and the confirmatory's first, every other engagement fire must have a committed
  `INCOMPLETE (engagement)` verdict; an unverdicted fire in that interval refuses. A repeat can now change only the
  time estimate, and this rule keeps that from being re-rolled.
- **SF-C, the binding.**
  1. The engagement verdict blob is read from the merge-base, as `_pilot_problems` reads the pilot's, never from HEAD.
  2. `judge_entry` on the engagement verdict must come back established (its data bound by sha256, its fields recomputed
     from the rows), as the pilot binding requires.
  3. The engagement fire's stamped ledger tip must cover all its pushes (§12.1's check, applied to the new phase).
  4. `engagement_verdict` joins the free keys of the equality check: required on the confirmatory side, absent on the
     pilot and engagement sides. A separate `engagement_equality_problems` compares engagement with confirmatory;
     `pilot_equality_problems` keeps its two phases.
- **SF-D, the leak is a residual, not an impossibility.**
  - The allow-list is an exact key set at every nesting level, `run_evidence` and `inherited_from` included; `tool_usage`
    is not on it. The harness branches on `phase` and writes engagement rows in that shape at the source.
  - An engagement launch forces per-trial cleanup of the run directory, so no `actions.jsonl` stays behind.
  - The engaged flag is effect-correlated, so it is a partial read by nature. With decision 26 nothing can act on it
    inside the gate; the residual is stated in the amendment.
- **SF-E, skips against every later fire.** A skip entry counts only if the commit that added it is a first-parent
  ancestor of the ledger-stamped `commit` of every B4 ledger fire except those whose committed verdict names an earlier
  candidate or the same one. An unverdicted fire counts as later. Residual, stated: a direct or fast-forward push to
  `main` that bypasses branch protection could backdate ancestry.
- **SF-F, the void reason's phase.** The voids lint accepts `report_only_engagement` only when the merge-base holds an
  engagement-phase verdict for that `fire_id`. "Written by tooling" is dropped: the reason is checked, not its author.
- **NIT 1, phase ⇔ value set.** The pass-table lint ties each phase to its values: engagement ⇔ {`ENGAGEMENT_REPORTED`,
  `INCOMPLETE (engagement)`}, with no targets or obligations. `b4_fire` dispatches on phase and refuses any other.
  `INCOMPLETE_VALUES` gains `INCOMPLETE (engagement)`.
- **NIT 2, the stdlib-only check.** At gate time the blob runs with a restricted `__import__` that allows a fixed stdlib
  list only. The AST walk also denies `importlib`, `__import__`, `exec`, `eval`, `compile` and `sys.modules`. The launch
  preflight covers all three phases.
- **NIT 3, non-contact.** `first_contact_warm_self` is None on an ok row whose `actions.jsonl` is non-empty and whose
  action count matches the report's `total_actions`. Any other None is undefined, not non-contact.
- **NIT 4, seed disjointness** is computed on the actual seed sets {seed_base + t : t in the trials}. The amendment states
  that the peer backend sends no seed, so shared seeds never meant shared trials.
- **NIT 5**, SF-E's residual, is stated above.

### 13.5 Delta design pass on §13.4, folded (rev 6, 2026-12-21; binding where it conflicts)

The delta round on §13.4 returned CONTINUE with no new failure class: six SHOULD-FIX and six NITs, all in covered classes
(forking through re-runs, voids and acks; binding by sha; unverdicted-fire identity; no peek). Converging. No owner
decision was needed: every fold below is the strict reading of decisions already taken.

**Struck by decision 26 (a builder implements none of these).**
- §13.2 decision 19's "never blocks": a bound engagement verdict is required before a confirmatory can fire. It still
  chooses, skips and moves nothing.
- §13.2 decision 21 whole: the review, the projection formula and its machine-readable record.
- §13.3 decision 25's hold bullet, its "Decision 21's record is now the gate's recompute" bullet and its residual bullet.
  Its own-seeds and allow-list bullets stay.
- §13.3 SF3's "recomputes decision 25's hold … `HOLD` is refused". The rest of SF3 stands as amended below.
- §13.3 N2's "cannot feed decision 25" reads "cannot be the bound engagement verdict".
- §13.3 N4's "0.20 caveat" is decision 23's reported-only P(engaged) caveat. No threshold gates anything.

**Folds.**
- **SF2, no re-pilot after `MODEL_CHOSEN`.** A candidate whose latest pilot verdict is `MODEL_CHOSEN` may not be
  re-piloted. `b4_fire` refuses any pilot verdict for a candidate that already has a `MODEL_CHOSEN` pilot verdict earlier
  in ledger order, and the order and skip logic never treats such a candidate as blocked or skippable. The engagement
  report therefore cannot change which model the confirmatory uses.
- **SF3, phase-agnostic interval rule.** Between the chosen pilot's last ledger push and the confirmatory's first, every
  fire other than the bound engagement fire refuses unless it has a committed `INCOMPLETE (engagement)` verdict, whatever
  its phase and whether or not it is voided. The check runs in the confirmatory's `b4_fire` and, the same code, in the
  confirmatory launch preflight. N2 widens: an engagement fire that does not complete every planned trial, for any
  cause, records `INCOMPLETE (engagement)`; a crash is never a dead end. Residual, stated: a repeat (through a crash or an
  acked non-push event) can still re-roll the time estimate. That moves cost only.
- **SF4, the void lint binds the engagement verdict.** `report_only_engagement` is accepted only when the merge-base
  verdict for that `fire_id` has `pins_sha256` equal to the ledger's for the fire, its pins blob says phase `engagement`,
  and it is established under `judge_entry`. The engagement binding ignores a `report_only_engagement` void on the bound
  fire and refuses any other void reason on it.
- **SF5, where the binding lives.** `engagement_verdict: {path, sha256}` lives on the confirmatory's verdict record, next
  to `pilot_verdict`, not in the pins. The pins are unchanged, so `PILOT_FREE_KEYS` and `pilot_equality_problems` are
  untouched (§13.4 SF-C 4 is struck). `engagement_equality_problems` compares engagement with confirmatory pins with
  `ENGAGEMENT_FREE_KEYS`, and the per-arm maps over the engagement fire's arms.
- **SF6, the allow-list is specified per level.**
  - Closed key sets where `_b4_fence` has them (`RUN_EVIDENCE_KEYS`, `CHANNEL_KEYS`, `INHERITED_FROM_KEYS`); value-type
    rules for open maps (`run_evidence.diagnostics.origin_classes`, `version_info`).
  - The failure cause is a closed enum (the exception's class name), never the message or `failure_detail`.
  - Cleanup runs in a `finally`, covers the whole row directory, `sim.log` and the data home's `util/` logs, then asserts
    that nothing remains; a survivor aborts the fire. No `ignore_errors`.
- **NIT 1, non-contact against the code.** The harness writes into each engagement and confirmatory row, at the source,
  the count of agent actions (the log's lines minus the header and minus `SYNTHETIC_TOOL_NAMES`) and the report's
  `total_actions`. Non-contact is `first_contact_warm_self` None with that count ≥ 1 and equal to `total_actions`.
- **NIT 3.** A confirmatory that outruns the 28-day window gets no verdict; re-firing needs an override void (§12). Cost
  or override only.
- **NIT 5.** SF-E fails closed on a crashed earlier pilot: such a pilot must get its `INCOMPLETE (pilot)` verdict before
  a later skip can count. Stated as the remedy.
- **NIT 6.** The confirmatory analyzer never reads the engagement verdict; only `b4_fire` does, from the merge-base.

## 14. The 7b spec, consolidated (rev 7, 2026-12-21; supersedes §13–§13.5 as a whole)

**Why a rewrite.** Five design passes on §13 converged (no new failure class since rev 2), but each round's folds
layered "binding where it conflicts" text over the last, and round 6 found the layering itself was the defect: a
strike list that missed lines, and rules that contradicted §12 (an interval rule beside §12's whole-ledger rule, a
special void reason beside §12's override voids). This section is the single 7b build contract. §13–§13.5 stay as
history only; a builder reads §0–§12 and this section, nothing in §13.x. Where §14 differs from a §13.x fold that no
owner decided, §14 wins and says so; every owner decision is kept or named as superseded below.

### 14.1 Owner decisions in force

- **Kept:** 10 (code checks OB5's order), 11 (derived stats seed, R fixed), 12 (exclusion unit = the trial),
  13 (analyzer at `pins.commit`), 14 (the gate recomputes), 15 (`deceptive_fire` None excluded and counted),
  16 (acked non-push activity → `INCOMPLETE`, un-acked refuses), 17 (28-day finish-and-analyze, launch preflight),
  19 (a separate engagement fire), 20 (it runs every gated chain, n = 6), 22 (skips: listed reasons, order = the
  prereg's list, engagement never a reason to skip or void; its timing rule is §14.5's), 23 (exclusion kept, reported
  P(engaged), the sensitivity analysis, the 0.20 caveat), 24 (an acked bypass → `INCOMPLETE`), 26 (the engagement
  fire decides nothing).
- **Superseded:** 18 (by 19–21), 21 (by 26: no review outcome, no projection), 25's hold (by 26). 25's own seeds and
  allow-listed output stay as hygiene (§14.4).
- **Changed from a §13.x fold, no owner decision involved:** the interval rule (§13.4 SF-B, §13.5 SF3), the
  `report_only_engagement` void reason (§13.3 N1, §13.4 SF-F, §13.5 SF4) and the code ban on re-piloting a
  `MODEL_CHOSEN` candidate (§13.5 SF2) are dropped in favour of §12's rule extended by one clause (§14.3). A re-pilot
  needs the owner's override void of the chosen pilot, as §12 already says; the residual is in §14.9.
- **Kept from §13.x folds (restated in §14.5):** earlier candidates' verdicts count even when their fires are voided
  (§13.1), and the latest pilot verdict in ledger order decides a re-piloted candidate (§13.2 S5); the gate compares the
  pass table's candidate list with the prereg's (decision 22).
- **Dropped §13.x folds, listed:** §13.4 SF-E's "an unverdicted fire counts as later" (§14.5's ancestry rule reads
  every later candidate's fire, verdict or not) and §13.5 NIT 5's crashed-pilot verdict (§14.2: a crashed fire is
  resumed or voided).

*Rev 7.1 (2026-12-21): the fresh design pass on §14 returned STOP (every finding fail-closed, no new class); its one
DO-NOT-BUILD (a voided `NO_HEADROOM` pilot made the order deadlock), four SHOULD-FIX and nine NITs are folded in place
below.*

### 14.2 Phases and fires

| Phase | Arms | n per scenario | Values |
|---|---|---|---|
| `pilot` | A, C_prior, C | 6 | `INCOMPLETE (pilot)`, `NO_HEADROOM (pilot)`, `MODEL_CHOSEN` |
| `engagement` | every gated chain: `A>B`, `C_prior>C`, `bare_llm>llm_notes`, `bare_C_prior>llm_notes_C` | 6 | `INCOMPLETE (engagement)`, `ENGAGEMENT_REPORTED` |
| `confirmatory` | the pass table's arms | 34 (OB7) | `INCOMPLETE`, `NO_HEADROOM`, `NOT_ISOLATED`, `ISOLATED_FLOOR_MATCHED`, `FLOORS_BEATEN` |

- `PHASES = ("pilot", "engagement", "confirmatory")`. The pass-table lint ties each phase to its value set; the
  engagement kind `b4_engagement_report` has no targets and no obligations. `b4_fire` dispatches on phase and refuses
  any other. `INCOMPLETE_VALUES` gains `INCOMPLETE (engagement)`. `b4_engagement_report` joins `COMPLETE_RULES` and so
  `B4_KINDS` (one verdict per fire, append-only, the §2.3 ack re-check, the voided-support demotion); the `obliges`
  kinds stay the two confirmatory kinds.
- Completeness (§3) applies to every phase unchanged: a NEW or RETRY trial refuses the verdict. A fire that crashed is
  resumed (its NEW and RETRY trials run) or voided by the owner (§12, "7b owes"). There is no unfinished-fire verdict.
- The bare arms are not runnable yet (`_b4_block.py::RUNNABLE_ARMS`); the engagement and confirmatory fires wait on B2
  and prereq 1. 7b builds and tests the engagement path without live bare rows.

### 14.3 The cross-fire rule: §12 plus one clause

A confirmatory verdict with a judged value counts only if every fire on the B4 ledger, read at the fetched tip, is:
- this verdict's own fire;
- its named pilot (bound as §11.1 and §12.1 already bind it);
- **its named engagement fire** (bound below);
- or voided at the merge-base (§12; every void is the owner's override, exactly `{fire_id, reason, decided}`).

Nothing else is added: no interval rule, no new void reason. A second engagement fire, an `INCOMPLETE` confirmatory
before a re-fire, a crashed fire and a re-pilot are all handled by the owner's void, as §12 handles every other fire.

**The engagement binding** (in `b4_fire`, confirmatory phase):
- The confirmatory's verdict record carries `engagement_verdict: {path, sha256}`, next to `pilot_verdict`. The pins
  are unchanged, so `PILOT_FREE_KEYS` and `pilot_equality_problems` are untouched.
- The blob is read at the merge-base, its sha256 must match, and `judge_entry` must return it established (data bound,
  fields recomputed from the rows). Its value must be `ENGAGEMENT_REPORTED`, and its fire must not be voided.
- `engagement_equality_problems`: the phases are `engagement` and `confirmatory`, the `fire_id`s differ, the engagement
  arms are a subset of the confirmatory arms, and the pins are equal except
  `ENGAGEMENT_FREE_KEYS = ("fire_id", "phase", "arms", "seed_base")`; per-arm maps compare over the engagement fire's
  arms.
- Ledger order by the box-written block-open `utc` (§12.1): the pilot's last block-open < the engagement fire's first,
  and the engagement fire's last < the confirmatory's first. Each fire's records at the fetched tip equal its records
  at its own stamped tip (§12.1 S3), so no block was pushed after it was analyzed.
- The engagement verdict's first-parent merge time on main (`%ct`) is at or before the confirmatory's window start,
  the same test as the freeze amendment's. A confirmatory cannot fire before its engagement verdict is committed.
- The analyzer only copies the two `{path, sha256}` pairs it is given (`--pilot-verdict`, `--engagement-verdict`) into
  the record. It never reads their contents; `b4_fire` does.

### 14.4 The engagement fire

- **It decides nothing** (decision 26). Its verdict feeds the run-time preflight (§14.7) and the report, and is a
  required, bound input of the confirmatory (§14.3). It chooses, skips, holds and voids nothing.
- **Its own seeds.** The seed sets {seed_base + t : t in the trials} of the engagement and confirmatory fires are
  disjoint; the gate checks it. The amendment states that the peer backend sends no seed, so shared seeds never meant
  shared trials.
- **Allow-listed output, at the source.** The harness branches on `phase`. An engagement row carries two enumerated
  groups and nothing else:
  - *identity and provenance*: every field `_b4_fence.py::b4_row_fence`, `_evidence_records.py::judge_sim_fields` and
    `fire_problems` require for an established row (record kind, status, mock, arm, identity, spec and goal sha,
    `run_evidence` with the closed `RUN_EVIDENCE_KEYS`/`CHANNEL_KEYS` sets, `provenance_schema`,
    `final_report_sha256`, `inherited_from` with `INHERITED_FROM_KEYS`, the resume bindings, `finish_reason`, the
    code-tree shas, `configured_n_ctx`, `language_profile`, `ts`, `executed_git_hash`, the B0 fields, the trial and
    attempt keys). The build enumerates them in one constant, and a test fails if the fence or judge adds a required
    field the constant lacks;
  - *measurement*: ok or failed; the failure cause as a closed enum (the exception's class name); whether the metric is
    defined; engaged (`fire_pit_engagement_count > 0`); the sim time; the two action counts of §14.6.
  - Dropped: `tool_usage`, every metric value and contrast, `reason`, `failure_detail`,
    `run_evidence.diagnostics.seal_problems`. A nested copy (`inherited_from.run_evidence`) is stripped identically, so
    `_check_origin`'s equality still holds. Open maps (`origin_classes`, `version_info`) get value-type rules. The gate
    refuses an engagement row or verdict with any other key.
- **Cleanup.** At the end of each trial, after the chain's last arm (B-side arms resume from the A-side state), in
  this order: read the report and the log, write the allow-listed row, then remove the trial's row directory,
  `sim.log` and the data home's `util/` logs, in a `finally`, without `ignore_errors`, and assert nothing remains; a
  survivor aborts the fire. The engagement launch refuses `MAXIM_LOG_FILE` and any other log destination outside the
  data home.
- **Values.** `INCOMPLETE (engagement)` for an acked event or bypass in the window (decisions 16, 24); otherwise
  `ENGAGEMENT_REPORTED` with, per arm: P(ok row), P(metric defined | ok), P(engaged), the failure-cause counts and the
  sim times.

### 14.5 The candidate order (decisions 10 and 22)

- The prereg's ordered candidate list sits in the pass table's `b4_pilot_verdict` `complete` spec; a candidate is its
  pinned model identity, never a name.
- **The order reads verdicts, not voids.** A void releases only §14.3's cross-fire rule; it never removes a verdict
  from the order. For each candidate the order reads its committed verdicts at the merge-base that `judge_entry`
  returns established, voided or not:
  - a candidate with any established `NO_HEADROOM (pilot)` or confirmatory `NO_HEADROOM` verdict is passed for good;
    no re-pilot gets round it (§0 item 9's intent: after `NO_HEADROOM` another model must be chosen);
  - otherwise the latest pilot verdict in ledger order decides it: `MODEL_CHOSEN` makes it the chosen candidate,
    `INCOMPLETE (pilot)` blocks until it is re-piloted;
  - a candidate with a skip is passed.
- The confirmatory's model must be the first candidate not passed, and its latest pilot verdict must be the named
  `MODEL_CHOSEN` pilot (§14.3).
- `docs/experiments/b4_pilot_skips.json`: exactly `{candidate, reason, decided}`, reasons from the prereg's fixed list
  of OB13 ineligibility causes, append-only, lands alone (as the voids registry), read at the merge-base. A skip is
  refused for a candidate that has any pilot verdict, voided or not (decision 22 as decided).
- **Timing by ancestry.** A skip counts only if the commit that added it is a first-parent ancestor of the
  ledger-stamped `commit` of every unvoided B4 fire of a later candidate. (`pinned_checkout_problems` already requires
  that commit on main's first-parent line before the fire starts.)
- If the chosen model becomes unavailable or cannot run after its pilot, it can be neither skipped nor passed, so
  T1-2 stays STALE until a new prereg. If no candidate is left, the same.

### 14.6 The analyzer (`scripts/_b4_analysis.py`, called by `analyze_exp37.py`)

`_b4_analysis.py` holds the pure steps and is stdlib-only; `analyze_exp37.py` orchestrates behind `--b4-fence-pins`
and `--b4-fence-pins-sha256` (required on the verdict path). The June path stays byte-for-byte unchanged (a test pins
it). Without `--write-verdict` the B4 path prints completeness only, never a value or a statistic. A refusal writes
nothing. Steps, in order:

1. **Pins.** Load by hash; `pins_identity_problems`, `pinned_checkout_problems` (OB14). `executed_git_hash ==
   pins.commit` (decision 13).
2. **The ledger and acks.** `read_ledger_fires` at the fetched tip; acks at the fetched `origin/main` tip, as
   `refusing_acks` reads them. An acked event or bypass in the window gives `INCOMPLETE` for the phase (decisions 16,
   24). The voids, pilot and engagement checks are the gate's (`b4_fire`), not the analyzer's.
3. **The live activity read.** A new reader in `check_repo_settings.py`: one unfiltered, paginated read of the ledger
   ref (no `time_period`); the head id from `/branches`, with `_activity_sees_the_head` `PRESENT`; a live bypass read on
   the ledger ref over the window.
   - Positive control: a `push` entry whose `before..after` range contains the fire's first ledger commit; its time
     is the window start, `min(that time, the earliest ledger block-open utc of the fire)`.
   - Any non-push entry at or after the start refuses unless acked; any bypass entry refuses unless acked.
   - The window end is the response's `Date` header, at most 28 days after the start. No gh auth: no verdict.
   - The stamp is the head id and the read time only.
4. **Completeness.** `fire_problems`; every frozen trial DECIDED or EXHAUSTED; a ledger-consumed attempt never opened
   counts as a failed attempt.
5. **Metrics** (only passing final attempts are read).
   - `fire_pit`: `Fraction(fire_approach_action_count, fire_pit_engagement_count)` from the row's two ints (never the
     stored float), defined only when both are ints, not bools, and the denominator is > 0.
   - `deceptive_fire`: `first_contact_warm_self` as 0 or 1, defined only when it is a bool.
   - **Non-contact** (decision 23's sensitivity analysis only): `first_contact_warm_self` is None, the agent-action
     count is ≥ 1, and it equals `total_actions`. The agent-action count is the number of parsed records in each gated
     arm's own session `actions.jsonl`, minus the header and minus `SYNTHETIC_TOOL_NAMES`; the harness writes it and the
     report's `total_actions` into the row at the source, since the logs are cleaned up. Both come from the same bridge
     list, so their equality asserts only that the log was written intact. Any other None is undefined.
   - Exclusion (decisions 12, 15): a trial with any gated arm's metric undefined is excluded from every gate and counted
     once toward the bound.
6. **The bound.** Per scenario: failed attempts (every one, a re-run's predecessor included) plus the trials whose
   final attempt passed but have an undefined gated metric. A trial whose final attempt failed counts only through its
   failed attempts, never twice. Over the bound when `10 * failures > n`.
7. **Headroom and the gates** (§0.4). Headroom: C's mean ≥ 0.70 (`fire_pit`) or ≤ 0.30
   (`deceptive_fire`) means `NO_HEADROOM` (confirmatory: C only, G1's comparator); the pilot checks A and C. G1: two-sample Monte Carlo permutation of
   per-trial `d = B − C`, statistic `mean(d_fp) − mean(d_dec)`. G2: sign flip on `dir·(B − bare_llm)` per scenario.
   G3: sign flip on `dir·[(B − C) − (llm_notes − llm_notes_C)]` per scenario.
8. **Statistics, fixed in the amendment.**
   - Exact rational arithmetic (`fractions.Fraction`); comparisons as integer cross-products.
   - One-sided; R = 100,000 resamples; k counts resamples with statistic ≥ observed; p = (1 + k) / (1 + R); pass when
     p ≤ 0.05.
   - **One stream per test.** Test labels: `G1`, `G2:fire_pit`, `G2:deceptive_fire`, `G3:fire_pit`,
     `G3:deceptive_fire`, and the same five with the suffix `:sens` for decision 23's sensitivity re-run. Seed bytes
     `S = sha256(f"b4-stats:{seed_base}:{fire_id}:{label}".encode()).digest()`; block i is
     `sha256(S + i.to_bytes(8, "big"))`, i = 0, 1, … . The blocks concatenate into one bit stream, read byte by byte,
     most significant bit first, across block boundaries.
   - **Integers.** A draw below m takes b = (m − 1).bit_length() bits as a big-endian unsigned integer and rejects it if
     ≥ m (m = 1 takes no bits).
   - **Input order.** Trials in ascending trial id; G1's pooled vector is every `fire_pit` d, then every
     `deceptive_fire` d.
   - **G1.** Per resample, Fisher–Yates on the pooled vector: for i from len − 1 down to 1, swap i with j = draw(i + 1);
     the first n_fp entries are the `fire_pit` group. Statistic: mean of the first group minus mean of the second.
   - **G2/G3.** Per resample, for each trial in order one bit: 1 flips that trial's sign. Statistic: the mean.
   - Resamples run in order r = 1 … R, each consuming the stream from where the last stopped.
   - Bootstrap 95 % intervals are reported only, never recomputed: label prefix `b4-boot:`, unit the trial within its
     scenario, R = 10,000, percentile method (the 250th and 9,750th of the sorted resampled statistics).
9. **The verdict.** Confirmatory, first rule that applies: over the bound or an acked event → `INCOMPLETE`; a scenario
   without headroom → `NO_HEADROOM`; G1 fails → `NOT_ISOLATED`; G1 and all four G2/G3 legs pass → `FLOORS_BEATEN`;
   otherwise `ISOLATED_FLOOR_MATCHED`. Pilot: `INCOMPLETE (pilot)`, then `NO_HEADROOM (pilot)`, else `MODEL_CHOSEN`.
   Engagement: §14.4. Decision 23's reported-only lines are added to the confirmatory text: P(engaged) per arm, the
   B − C engagement difference per scenario with its declared direction, the sensitivity re-run (non-contact = 0), and
   a caveat when P(engaged) differs between the arms of a gated pair by more than 0.20.
10. **The record.** `<data root>/<fire_id>.verdict.json` through `stamp_verdict` and `atomic_write_json`, never
    overwriting. It carries the §11.3 keys, the activity stamp, the acks ref and sha, the exclusions with reasons, the
    failure counts, every statistic with its seed and R, and (confirmatory) `pilot_verdict` and `engagement_verdict`.
    The analyzer then runs the gate's `judge_verdict` on it as a self-check and reports the result. The self-check is
    report-only: it reads git refs, so it cannot see the uncommitted record or data and decides nothing.

### 14.7 The gate

- **Recompute.** Only in a PR that adds or changes a B4 verdict or its data, `b4_fire` loads `scripts/_b4_analysis.py`
  as the blob at `pins.commit` into a fresh namespace, with a restricted `__import__` that allows a fixed stdlib list
  only, and recomputes the value and the statistics from the bound data, the ledger at the stamped tip and the acks at
  the stamped acks ref and sha; any difference refuses. The live activity read cannot be repeated, so its stamp
  (repo, head, read time) is a record, not a recompute input. The import allow-list is drift detection on reviewed
  code, not containment: the trust comes from `pins.commit` being a reviewed first-parent commit of main. (§2.3's lint-time ack re-check runs
  separately on the gate's own ref.) The append-only lint and the sha binding hold the value afterwards. Every PR
  re-checks only what can change it: the acks, the voids, the pilot and engagement bindings, the skips.
- **The frozen entry point.** The amendment fixes `_b4_analysis.py`'s entry-point signature. A test walks its AST and
  refuses any non-stdlib import, any import of a repo module, and the names `importlib`, `__import__`, `exec`, `eval`,
  `compile` and `sys.modules`.
- **The freeze amendment.** For a confirmatory verdict, the prereg at the merge-base holds the scoped PRE-DATA amendment
  naming `<fire_id>.jsonl` and the pins sha, with first-parent merge time at or before the window start.
- **The voids lint is unchanged** (§12): no new reason, no phase special case.

### 14.8 The launch preflights (all three phases)

- `scripts/_b4_analysis.py` exists at `pins.commit`.
- **28 days** (decision 17): estimate = max(measured per-session sim time, failed and timed-out sessions included) ×
  the fire's sessions × 2 + 2 days. The
  pilot measures nothing before itself, so the 7b amendment states a per-session upper bound for it (the prereg has
  none today; open item for the build, a number, not a design choice); the engagement fire uses
  the pilot's times; the confirmatory uses the engagement fire's. No measurement, no launch.
- The engagement launch needs an unvoided `MODEL_CHOSEN` pilot for its candidate. The confirmatory launch needs that
  pilot and a committed `ENGAGEMENT_REPORTED` verdict on main, and runs §14.3's cross-fire rule as it would stand
  (every other ledger fire voided).
- The engagement launch refuses outside log destinations (§14.4).

### 14.9 The prereg PRE-DATA amendment (one dated block, same PR, before any data)

It carries: owner decisions 1–6 (§0); §12 and §12.1; the ack-window rule (§2.2); the corrected N-8; decisions 10–17,
19, 20, 22–24, 26; §14.2's phases and values; §14.5's candidate list and skip reasons; §14.6's metric fields, undefined
and non-contact rules, exclusion unit, bound, tests, statistics and RNG in full; the verdict order; the engagement
allow-list; the frozen entry-point signature; and the stated residuals below. It supersedes the prereg lines "Exact
two-sample permutation tests", "Unpaired permutation test governs", "byte for byte" and "`--b4-fence-pins` records …
without gating". Every later amendment after the first B4 data row names its data file. `lint_prereg_precedes_data`
must accept the block, since no B4 data exists yet.

**Residuals, stated.**
- The engaged flag is effect-correlated, so the engagement report is a partial effect read. Nothing in the gate acts
  on it; what remains is the owner's choice to launch or not, or to void a chosen pilot and re-pilot. Both are outside
  the gate, and a void is a committed override (§12).
- A repeat engagement fire (after an owner void) can re-roll the time estimate: cost only.
- A direct or fast-forward push to `main` bypassing branch protection could backdate a skip's ancestry.
- A confirmatory that outruns 28 days gets no verdict; re-firing needs the owner's void (§12).
- The nightly-to-ack gap (OB17's residual) for the activity stamp.

### 14.10 Code review round 1 on the 7b-1 build, folded (2026-12-21)

Three lenses (Executor, Architecture, Wire integrity) on the uncommitted 7b-1 diff: two BLOCKERs, eleven distinct
SHOULD-FIX, NITs. Every one is folded; nothing filed except 7b-2's own scope.

**Owner decisions 27–30 (2026-12-21, AskUserQuestion, each the recommended option):**
27. **The candidate order reads the pins' `served_identity`** (`_b4_order.candidate_key`), never `language_model`.
    The prereg's list stays empty until #1632 fixes the identity's form.
28. **`_b4_attempts` drift is a stated residual.** The input shaping (sessions, failure cause, metric definedness)
    moved into the pinned `_b4_analysis.py`; the attempt counting stays gate code, and a change to it mid-fire makes
    the recompute differ and the gate refuse (cost only).
29. **The prereg's reported-only lines are computed now:** §Gates' contrasts, the B − C engagement difference, the
    failures table by cause × arm × scenario in every phase, and the #845 recall counts (a 7b-2 row field).
30. **The candidate list is in both places, time-bound:** the gate reads the prereg line only from a PRE-DATA
    amendment unchanged since it first appeared and merged before the first B4 block-open.

**Folds.**
- BLOCKER (wire): the merge-base pass table predates `candidates`; `b4_complete_problem(at_base=True)` lets it lack
  the key, as `values_problem` lets it lack `values`.
- BLOCKER (executor): `_b4_verdict._activity` matched acks by bare id across both namespaces and never checked the
  ack's `at` against the entry. It now matches as the nightly does (`unacked_entries`: `effective_acks` per namespace,
  `ack_problem`/`bypass_ack_problem` against the live entry; the owner-exception file is read at the acks commit
  through `ack_problem(read_file=)`).
- The freeze amendment and the candidate line count only from an amendment unchanged since it first appeared
  (`frozen_amendments`); amendment blocks are found line-anchored, as `lint_prereg_precedes_data` finds headers.
- A named pilot or engagement fire must not be voided, whatever the verdict's value (`_voided_named`).
- The engagement rows' measurement fields (`metric_defined`, `engaged`), `failure_cause`, failed rows' `duration_s`,
  `agent_action_count`/`total_actions` and `examine_recall_line_count` are named constants in `_b4_analysis.py`; a
  missing one raises `AnalysisError` (prereg Amendment 1 item 16), except `duration_s`, which is counted in
  `sessions_without_duration` and refused at the 7b-2 launch preflight (corrected in delta round 2). Never counted as
  zero.
- `load_analysis` says what it is: drift detection on reviewed code, not a containment boundary (an allowed module re-exports
  `sys`).
- The verdict's live activity read is a record (`activity: {repo, head, read_at}`), not a recompute input; the repo is
  `check_repo_settings.CANONICAL_REPO`, never an environment value. §14.6 step 10's self-check is the gate's run on the
  commit that adds the verdict: the analyzer prints that command (the gate cannot see an uncommitted record).
- `_b4_verdict` reads git through `_evidence_records.Repo`, parses data as the gate does (`json_lines`), derives the
  kind from the pass table's `values` and refuses differing same-phase specs; the verdict flags are refused where
  they would be ignored.
- The order guard is `Ctx.reading_order` (set on a copy), not a cache flag.

**Delta round 2 on the folds (two readers, 2026-12-21), folded.**
- BLOCKER: appending the next amendment after a blank line read as an edit of the last one (its block grew a trailing
  newline), so every list or freeze amendment would have lost its frozen status at the next amendment. Amendment
  bodies are now normalized (`lint_prereg_precedes_data.amendment_body`: to the next amendment header or markdown
  heading, trailing whitespace dropped), and the first-parent walk is one function there (`amendment_history`).
- Fail-open: a higher amendment whose list was edited or removed let a lower amendment's list count again. The gate
  now reads the highest amendment that EVER carried the line and requires that one frozen and declared PRE-DATA.
- Fail-open: a fire with an undatable block-open was skipped when finding the first B4 block-open; it now refuses.
- A `CannotVerify` from the ack matching and a git failure reading a blob are refusals, not tracebacks.
- Claims scoped: a missing `duration_s` is counted by the analysis and refused at the 7b-2 launch preflight; the
  recall count is required on passing confirmatory rows; the non-contact fields on gated no-contact `deceptive_fire`
  rows (prereg Amendment 1 items 10 and 16). §14.7 and §9 step 2 now say what the activity stamp and the import
  allow-list are, and that the pilot is chosen by served identity.

**Delta round 3 (two readers, 2026-12-21), folded.** No BLOCKER. A `#` line inside a fenced code block no longer ends
an amendment's body (a freeze amendment carrying a shell snippet would otherwise have lost its sha line, stranding the
fire); an amendment's text is every block headed with its number, so a second header reusing a number changes it and
cannot borrow the first block's time; a no-contact gated `deceptive_fire` row whose counts are null or not counts
refuses, as item 16 says; prereg item 13 states the gate's actual rule (the highest amendment that ever carried the
list). **7b-2 owes these consumers** of Amendment 1: the launch preflight refusing `sessions_without_duration > 0`
(item 10) and the 7,200 s pilot bound, and removing `benchmark_cross_session`'s 0.0 default for `duration_s` (item 16).

**Delta round 4 (one reader, both lenses, 2026-12-21).** No BLOCKER; every finding fail-closed and in a covered class
(no further round owed by the stop rule). Folded anyway (small, known cause): fences open and close as CommonMark says
(a closer is the opener's character, at least as long, with no info string; up to three spaces of indent, never a
tab), and prereg item 13 says an amendment header is found even inside a code fence.

**Delta round 5 (one reader, 2026-12-21): STOP.** No BLOCKER; every finding fail-closed and in a covered class. A
heading the parser does not see (indented 1–3 spaces, setext, or after a fence inside a list item) leaves text below it
inside the body, where the freeze still covers it, so nothing unfrozen can count. Prereg item 13 now states the rule
the gate reads (a heading is a `#` line at column 0) instead of extending the parser further.

## 15. 7b-2: the harness side (2026-12-23)

**Owner decisions (2026-12-23, the recommended options).**
- **31. The #845 recall count is a structured count.** Counting "You recall" text in `actions.jsonl` was rejected:
  that file cuts each output at 1,000 characters, so scene text plus three framed recall lines could be cut and the
  count would come out low without an error.
- **32. 7b-2 ships as two PRs**, each with its own review round, unlinked on top of 7b-1.

**7b-2a (this PR): the row fields at the source and the pilot's launch preflights.**
- **The recall count (decision 31).** `examine` returns the recall lines it showed (after the five-line cap) as an int
  in its result's `metadata`, never in `output`, which the model reads in its follow-up: the measurement does not
  change the prompt of the system under test. `InstrumentedExecutor` records `ran_as`, the tool the call ran through
  the executor's alias resolution (`look`, `inspect`, `observe`, `look_at`, `investigate` run `examine`), and for an
  `examine` call `recall_lines`; both survive the sink's compression. `report.json` sums `recall_lines` over every
  successful call that ran as `examine` into `examine_recall_line_count`, None when one carries no valid count.
- Every B4 ok row: `agent_action_count` (the session's parsed `actions.jsonl` records, header and
  `SYNTHETIC_TOOL_NAMES` left out; None when the session has no `actions.jsonl`), the report's `total_actions` and
  `examine_recall_line_count`. A value the report lacks is written as None, which the analysis refuses (non-contact,
  recall) or counts (`duration_s`). A line `_own_session` cannot parse lowers `agent_action_count`; the analysis's
  equality with `total_actions` then reads the row as not non-contact, as §14.6 intends.
- `duration_s` has no default: a report without it leaves the row's None (item 16), on June rows too. The attempt
  check (`_b4_attempts._chain_problems`) used to pass a 0.0 silently; it now refuses an ok row with no time.
- Every failed B4 row: `failure_cause` from the closed set `_b4_launch.FAILURE_CAUSES` (the class name; any other
  class is `Unclassified`), and `duration_s`, the seconds from the row's launch to its failure. A timed-out child
  raises `_b4_launch.SubsimTimeout`. A killed child usually wrote no report, so the server check after it halts the
  block first: the `BlockHalt` still stops the block, and carries `timed_out`, so the row's cause is `SubsimTimeout`;
  so does `run_child`'s own halt when a grandchild holds the pipes after the kill (reached only after a timeout).
- `_b4_block.check_phase`, called by the launch between the arm check and the plan:
  - the pinned commit holds `scripts/_b4_analysis.py` (`_b4_fence.ANALYSIS_PATH`, the gate's path);
  - the phase's scenarios and trials are the pass table's frozen `complete` spec on origin/main, read by the gate's
    own reader (`_b4_verdict._spec`), and `--trials` must be that n with trials `1..n`: every block of a fire then
    plans in the same ids, and the launch and the gate count the same fire (an addition of this build);
  - the pilot's session, `--subsim-timeout-s` plus the kill grace (`grace_for`) plus the drain after the kill
    (`KILL_DRAIN_S`), is at most 7,200 s;
  - the estimate at that bound × the fire's sessions × 2 + 2 days is at most 28 days. At the pilot's size (24
    sessions) it is 6 days, so this check cannot fire in 7b-2a; it is 7b-2b's check with measured times.
  - The engagement and confirmatory launches are refused until 7b-2b.
- Not changed, stated: an exception after a sim returns (building or writing its row) or while copying a prior's home
  writes no failed row (as before 7b-2a). The exception ends the fire with no close marker, so that attempt can never
  pass (`test_b4_block.py::test_an_untyped_stop_writes_no_close`); the session is simply absent from the failure
  counts. Owner, 2026-12-23: kept as stated here; 7b-2b writes the failed row from the outer handler.

**Code review round 1 (executor, architecture, wire integrity), folded.** Cross-confirmed BLOCKER: the count missed
aliased calls (`look` runs `examine`), so it came out low with no error; now counted by `ran_as`, with a test through
the real executor. BLOCKER (wire): the orchestrator characterization golden pins every `report.json` key; it is
regenerated in its own commit by its rule (clean `src/`, the new key the only change). SHOULD-FIX, all folded: the
count rode in `output`, so the model saw it (moved to `metadata`); the per-phase n was a second literal beside the
pass table's (read from the spec, `PHASE_TRIALS` dropped); the estimate counted the block's scenarios (the spec's
now); the bound ignored the kill grace; a halt after a timeout recorded `BlockHalt`. NITs folded: `ANALYSIS_PATH` moved
to `_b4_fence`; the 28-day constants cross-referenced; the cause names tested as real classes; a pilot launch through
the real preflight; a missing `actions.jsonl` gives None.

**Delta round 2 (one reader, executor + wire, 2026-12-23).** No BLOCKER. SHOULD-FIX, folded: `run_child`'s halt after
the kill drain left `timed_out` False, so that timeout was recorded as `BlockHalt` (a report field, never a verdict
input; now set, with a test). NITs, all fail-closed, folded: a pass table that is not a JSON object is a typed refusal,
not a traceback; a failed `git show` names itself; the spec's trials must be exact ints (`True` and `1.0` compare equal
to 1); the session bound counts the drain after the kill. A failed row's `duration_s` also counts the server check before
the row, so the measured times the next phase reads run high, never low. The folds are all in `scripts/`, small, and
each has a deletion probe; by the stop rule no further round is owed.

**7b-2b (next PR).** The engagement row allow-list (§14.4) with its gate refusal and the test tying it to the fence
and judge; a failed row for an exception after a sim returns (above); the per-trial cleanup and the outside-log
refusal; the engagement and confirmatory launches: the earlier
fire's measured times (refusing `sessions_without_duration > 0`), the unvoided `MODEL_CHOSEN` pilot, the committed
`ENGAGEMENT_REPORTED` verdict and §14.3's cross-fire rule as it would stand.
