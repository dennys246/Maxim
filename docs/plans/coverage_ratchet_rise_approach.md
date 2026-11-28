# Approach note: noise tolerance on the coverage band's upper side (#1786 item 3)

Status: DRAFT v4.
- Round 1 of the adversarial design pass ran on v1 and found it DO-NOT-BUILD; that verdict is folded in at §5.
- Round 2 ran on v2 and found it BUILD-WITH-FIXES: the tolerance cap, the NOTE channel, the seven flipping tests
  and the S9 precondition. Those are folded in at §3, §4, §6 and §7.
- A three-lens round (Executor, Architecture, Wire integrity) ran on v3. Its findings are folded here: the
  strict-first D1, the decision's record, the red gate's XPASS, the NOTE caller and the S9 counting. v4.

 This is a GATE change (CLAUDE.md, "Faster without lowering the bar" (1)), and the owner decides
(§6). It was written 2026-11-28 by maxim-37. #1786 items 1, 2 and 4 stay with the gates lane.

**Relation to M60b.** "A rise above the floor never fails" is mechanization-backlog row M60b. It was rejected twice
in adversarial review ([reviews/m60/](reviews/m60/), D1 and D2), and it waits on #1313 (a local Linux measurement)
and #1103 (deterministic coverage). **This note does not reopen M60b.** It proposes a narrower change that M60b's
objections do not reach, and it leaves M60b where it is.

## 1. The problem

`scripts/lint_coverage.py::floor_head_rules` checks every floored scope (overall, a package or a file) against its
floor in `scripts/coverage_floors.json`, in two directions:

- **Below the floor:** it fails only when the measurement is more than **k statements** under the floor.
  - k comes from `missing_slack`: `max(ceil(statements × 0.001), K_MIN = 5)`, and `below_tolerance` converts it to
    points.
  - Owner decisions on 2026-10-04 and 10-05 set it there. The reason was measured CI noise of about ±2 statements
    between runs with no code change.
- **Above the floor:** it fails at `m.percent > f.percent + BAND` with `BAND = 1.0`, and with **no tolerance**.

The noise model is asymmetric. Noise that dips under a floor is forgiven, but the same noise lifting a measurement
over the band is a red PR. The band exists to keep floors tight: a loose floor would let a later PR delete tests and
spend the slack without failing.

**Evidence (2026-11-28, one merge-train morning).** There were five ratchet failures. Every suite was green, and
none of the five lost coverage.

| Run | Scope | Measured | Fails above | k (statements → pt) | Fails above with k | Cause |
|---|---|---|---|---|---|---|
| #1830 (docs only) | `maxim/simulation` | 80.31% (2,175 missing) | 80.3 | 12 → 0.11 | 80.41 | **noise**: main measured 80.30% (2,177) and was clean |
| #1836 (1st) | `maxim/simulation` | 80.31% | 80.3 | 0.11 | 80.41 | noise, the same pair |
| #1836 (2nd) | overall | 76.61%, 76.63% | 76.6 | 106 → 0.10 | 76.70 | the PR's own tests, a few hundredths over |
| #1834 | overall | 76.64% | 76.6 | 0.10 | 76.70 | the PR's own tests, a few hundredths over |
| #1834 (after #1836) | `maxim/hardware` | 88.67% (322 missing) | 88.4 | 5 → 0.18 | 88.58 | **a real 1.27-pt rise** from the PR's tests |

The k column uses statement counts back-solved from each run's printed percent and missing count
(`missing / (1 − percent)`): about 11,046 for simulation, 105,500 for overall and 2,842 for hardware. Re-derive k
from the run's own statement counts at build time.

The "with k" column is uncapped k. §3 caps the upper side at one 0.1-pt tick, which gives 80.40, 76.70 and 88.50;
the outcome is the same in every row.

With that tolerance above the band, four of the five failures would not have happened. The one that remained is the
rise the band exists to catch.

**A correction to v1.** v1 read the `simulation` failure as main "drifting past the band". It was not drift. Main's
own push run measured 80.30% and passed; the PR runs measured 80.31%. That is two statements of noise at the band's
edge.

## 2. The front-gate question

This rides entirely on existing infrastructure: one comparison in `floor_head_rules` and the matching hint in
`--pins-from-run`'s "rose" check, reusing `below_tolerance`. There is no new input, artifact, API call or env var.

## 3. The proposal

Change the upper check from `m.percent > f.percent + BAND` to `m.percent > f.percent + BAND + upper_tolerance(m)`,
where **`upper_tolerance(m) = min(below_tolerance(m), TICK)`**: k in points, capped at one 0.1-pt tick.
- For large scopes this is exactly k: simulation 0.109 → 0.1, overall 0.100.
- For small scopes it does not inherit the `K_MIN` floor's large point value. Without the cap, round 2 found:
  - `simulation/stall_detector.py`, about 253 statements, would get 1.97 pt;
  - a 50-statement file floor would get 10 pt or more.

  Per-file floors exist so that a band cannot pay for a file's deleted tests, so that widening is refused.
- Re-checked against the §1 table with the cap:
  - simulation: 80.31 < 80.40, passes;
  - overall: 76.64 < 76.70, passes;
  - hardware: 88.67 > 88.50, still fails.

Make the change in both places that compute "rose". Round 2 confirmed these are the only two:
- `floor_head_rules`;
- the `rose = …` line used by `--pins-from-run`, so that the pinner and the gate agree.

The nightly, `--merge-floors`, prepr and `_reuse_wiring_rules` compute no "rose".

**The NOTE inside the tolerance needs a channel.** `floor_head_rules` returns failures only, so a NOTE cannot be
appended to its output. Doing that would make it a failure, which fails closed but defeats the change. The build
adds a separate return value (or a sibling `floor_head_notes`), and `main`'s caller prints it as
`coverage: NOTE: <scope> is <x> pt over its floor, inside the noise tolerance (optional: raise it to …)`.
- **The NOTE never points at `--pins-from-run`.** Inside the tolerance, `pins_from_run`'s `rose` is false, so the
  pinner would print "nothing to pin" (Wire-integrity lens). The NOTE names the value; raising it is optional and
  done by hand.
- `floor_head_notes` takes the same `only=` filter as `floor_head_rules`, so `--local` with `only=set()` notes
  nothing it does not gate.
- The module-docstring paragraphs that describe the "raise it to" hint get the tolerance wording too.

It applies on every run: PRs, pushes to main, and the nightly.

Unchanged:
- the below-floor rule;
- every pin rule (NEW, CHANGED, LOWERING, SF-1, SF-2, the sum rules);
- `BAND`, `K_MIN` and `min_package_statements`;
- the "raise it to" hint, which still prints whenever a scope is more than `BAND` over its floor, as a NOTE inside
  the tolerance and a failure beyond it.

## 4. The adversarial pass: what the change weakens, bounded

| Input or attack | Effect | Bound |
|---|---|---|
| A floor left loose by noise | It can now sit up to `BAND + upper_tolerance` above its pin before anyone is forced to raise it | At most +0.1 pt per scope, capped at TICK, so small scopes and file floors gain at most 0.1 pt. **Not cumulative:** the head rule compares the measurement with the committed percent, so the slack is a property of the current state, not a sum of PR deltas. Pins cannot ratchet down: `changed_floor_problems` keeps LOWERING exact, and a raised pin must be at least `round_down(m − k)`. Confirmed in round 2. |
| A rise followed by a fall (M60's D1 attack) | Today a fall can hide inside band + k (the k is the below-floor tolerance). After the change, inside band + k + min(k, TICK). | It is still bounded, unlike M60b's unbounded slack, which is why D1 does not apply. The added escape is one noise tick per scope. |
| A PR that edits `lint_coverage.py` | The PR runs its own copy of the lint | Covered by review of `scripts/`, the same as any ratchet edit. The tests pin the new comparison (§7). |
| The scope's statement count | Uncapped k in points explodes on small scopes (the `K_MIN` = 5 statements floor) | Capped at TICK (§3). A small scope's upper allowance is at most 0.1 pt, the same as a large one's, while its lower side keeps today's k unchanged. |
| M22/#1645's S9 revert trigger | S9 counts "ratchet failures a re-run clears" in the first 20 post-sharding `unit-tests` runs. A tolerance would suppress that signal. | **Precondition for building:** confirm from the run history that S9's 20-run window has closed, and record the count on the PR. If it is still open, the build waits. **Do §1's noise failures count as S9 events?** Not as written: S9 counts a failure that a re-run *of the same commit* clears, and §1's pairs are different heads (a PR merge commit against main's tip). The build PR checks the 20-run window's own record rather than this table. |
| The #1640 reuse path, `--local`, a missing measurement | Unchanged | No new input. |

**The net:**
- The tightness guarantee goes from "floor within band + k of truth" to "within band + k + min(k, TICK)".
- A real fall is still bounded per scope, and nothing becomes unbounded.
- No fail-open path is introduced, only a bounded widening of one noise tick.

## 5. Round 1's verdict on v1, folded

v1 proposed (d): an "attributable band" against main's measurement at the base, a relative-fall rule, and a
floor-pin PR from main. Round 1 found it **DO-NOT-BUILD**. **(d) is withdrawn.**

- Main's measurement is almost never available in a merge train.
  - A PR runs on `refs/pull/N/merge`, whose base is main's tip, and that tip's push run is usually still running.
  - Queued main runs are cancelled by the workflow's concurrency block.
  - So the fallback was the normal path.
- The relative-fall rule would fail ordinary feature PRs. Diff coverage allows 20% of new lines uncovered, so a
  100-statement feature adds about 20 missing statements, against k = 5.
- Its sample choice for the band was the loosest, not the strictest.
- It cut across M60b's requirements without reconciling with them.

Round 1 also named the narrow alternative this note now proposes: k on the band's upper side.

## 6. Owner decisions (recommended first, strict by default)

1. **D1, adopt the capped upper-side tolerance `min(k in points, TICK)`.**
   - **(a) The strict option, listed first by rule: no change.** Today's behaviour stands. A noise swing over the
     band costs a floors-only round, about 5 minutes with #1640's reuse, or about 30 when a main merge rides
     along.
   - **(b) Adopt the capped tolerance. This is what I recommend, which departs from the strict default.**
     - Why depart: this is not a claim resting on weak evidence. The asymmetry (k forgiven below the floor, none
       above) is a property of the code, readable in `floor_head_rules`.
     - The added slack is bounded at 0.1 pt per scope, does not accumulate, and round 2 confirmed it.
     - The morning's five failures illustrate the cost; they are not the proof.
     - If you would rather have more evidence first, take (a). Item 1's harvester (#1786, gates lane) will give
       the rate of noise-only band failures across a month. Re-decide then.
   - It amends the 2026-10-04 owner decision "fails when measured > floor + 1.0". That decision is recorded in
     the `scripts/lint_coverage.py` module docstring ("Owner decisions (2026-10-04)") and is not in DECISIONS.md.
     The build PR therefore edits that docstring paragraph, and adds a DECISIONS.md entry that names both the
     original decision and this amendment.
2. **D2, the size of the tolerance.**
   - **Recommended: `min(k in points, TICK)`.** That is k for large scopes, capped at 0.1 pt, so small scopes and
     file floors gain almost nothing.
   - The looser alternative is uncapped k. Round 2 rejected it, because it gives 10 pt or more on a 50-statement
     file floor.
   - The stricter alternative is `K_MIN` statements only. It would not clear the overall cases (106 statements).
   - The uncapped option, rejected in round 2, is NOT on offer under D1.

## 7. PR slicing (one PR)

0. **Precondition:** S9's window has closed (§4).
1. **Tests first,** in `tests/unit/test_lint_coverage.py`:
   - **The red gate, `xfail(strict=True)`:** a large scope (at least 10,000 statements) at `BAND` plus half a tick
     PASSES. This is the only assertion that is red today.
   - **Plain tests, green before and after (the Executor lens found that a strict xfail would XPASS at once):**
     - a large scope at `BAND` plus two ticks FAILS;
     - a 50-statement file floor at `BAND` plus 0.2 pt FAILS (the cap);
     - the pinner pins nothing for a scope inside the tolerance (`pins_from_measurement`).
2. **Seven existing tests flip** under the change, which round 2 verified in a scratch copy. Their fixture scopes
   are 10 to 100 statements. They are:
   - `test_a_floor_more_than_the_band_below_the_measurement_FAILS`;
   - `test_a_package_under_N_keeps_its_floor_hysteresis`;
   - `test_a_file_floor_more_than_the_band_under_the_measurement_FAILS`;
   - `test_local_mode_only_notes_a_touched_package_rise`;
   - `test_pins_are_the_ci_hint_and_falls_nulls_are_left_alone`;
   - `test_a_pinned_missing_from_the_run_never_rises`;
   - `test_pins_from_run_main_writes_the_file_and_ci_accepts_it`.

   The cap shrinks this set; re-run to see which remain. **Enlarge the fixtures past the tolerance; never loosen an
   assertion.** Each one must still prove a rise past the band fails.
3. **The comparison change** in `floor_head_rules` and the `--pins-from-run` "rose" line, plus:
   - the NOTE channel (§3). **Decided: a sibling `floor_head_notes(...)`, not a second return value**, so the
     three existing call sites of `floor_head_rules` and its tests keep their shape. The `--local` branch of
     `main`, which today prints every non-gating `floor_head_rules` string as a note, prints `floor_head_notes`
     too, as does the CI path;
   - `pins_from_run_main`'s "no scope more than {BAND} pt above" message, reworded to name the tolerance;
   - the docstring's §1 paragraph on "every run".

   The red gate flips.
4. **Docs:**
   - `docs/agents/ci-testing.md`;
   - a DECISIONS.md line;
   - a `changelog.d` fragment if a `src/` file is touched (none is planned; this is `scripts/` only).

The build PR gets a three-lens review. The ratchet is in `scripts/` and imports nothing from `maxim.*`, but
CLAUDE.md puts a gate in scope. The note itself had two adversarial rounds and one three-lens round (v3 → v4).

## 8. Related gaps (recorded, not fixed here)

- **Real own-test rises** (the hardware case) still cost one floors-only round each. That is M60b's territory, and
  it waits on #1313 and #1103.
- **Two PRs pinning one scope** always conflict on the shared line in `coverage_floors.json`. The tolerance makes
  that rarer.
- **prepr's verdict through a pipe.** A session pushed after prepr refused, because `prepr … | tail && git push`
  tested `tail`'s exit code. Candidate fix: prepr writes its verdict and HEAD to a file, and a gated-push script
  checks the verdict is PASS, HEAD matches the tested head, the branch is 0 behind main, and the tree is clean. That
  is mechanization-backlog row M103, added in this commit.

## 9. Out of scope

- M60b (a rise never fails).
- Changing `BAND`, `K_MIN` or `TICK`.
- Branch coverage.
- Per-file floor specifics beyond the shared comparison.
- The nightly roster failures (#1786 item 4).
