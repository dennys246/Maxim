# B4 headroom planning read: how the design review was folded

Reviewed: the first draft of [b4_headroom_planning_read.md](../../b4_headroom_planning_read.md) (2026-12-10), which
read arms A and C. Lenses: confounding and bio-faithful (a derivative of the B4 prereg pilot; DESIGN_REVIEW.md
§When to run). Both reports are in this directory.

| Finding | Fold |
|---|---|
| Confounding DNB-1 + bio-faithful D1 (cross-confirmed): today's C prior is a fire-pit session (`PEACEFUL_GOAL` routes to the `cradle` arc), so a rule binding on C penalises the models B4 needs | The read is arm A only; C is not run. Rationale in the note §Why arm A, and only A |
| Bio S1 + confounding SF-3: the harness scores no engagement as 0.0 and `analyze_exp37.py` averages it in, so "computed by the frozen analyzer" was false | `scripts/b4_headroom_reduce.py`, committed before any data: `fire_pit` over engaged sessions; it refuses non-A, mock and mixed-model rows (tests: `tests/unit/test_b4_headroom_reduce.py`) |
| Bio S2 + confounding SF-1: the 0.12 margin used B − C's σ, not one arm's; the deceptive metric is a proportion | Margin tiers dropped. SE (`fire_pit`) and Wilson 95 % (`deceptive_fire`) are reported as flags; the note says n = 6 separates only gross cases |
| Confounding SF-2: CLEAR/MARGINAL was stricter than the pilot's rule and left a free choice between two MARGINALs | The decision rule is the prereg pilot's (first candidate in order with both values inside), with flags stated |
| Forking path on running 32B only after 14B (confounding, question 5) | A-only costs 12 sims per candidate, so both candidates run unconditionally |
| Confounding SF-4: a `--resume` without `--arms` runs all six arms and adds B | The note requires `--arms A` on every run; the reducer refuses any non-A row |
| Confounding SF-5 + bio NIT: failures abort the run, they are not "counted, not re-run" | Corrected: at most two resumes per candidate, every abort kept as a failed row and counted in the readability rule |
| Confounding SF-6: a planning `--out` is not dirty-tree gated; nothing stops a planning file being cited; "`NO_HEADROOM (pilot)` path, reached early" read like the D14 verdict | Clean checkout of a named commit, recorded; no ledger move in any direction; mechanization-backlog row M108; the verdict wording removed |
| Bio S3: say what sets headroom; headroom is necessary, not sufficient | Note §What sets headroom here, and §What it decides |
| Bio S4: headroom belongs to the serving identity (L8) | Note: the recommendation is void on a different serving identity |
| Confounding NIT: L8 misquoted (dates) | Corrected: 0.420 June at `54d60226`; 0.710 and 0.750 both 2026-08-22 |
| Bio NIT: "no record carries n_ctx" overstated | Corrected: `report.json` stamps the configured n_ctx (M1); the served one is not attested (B0b) |
| Confounding NITs: seeds are labels only; record server restarts; say what depends on the model choice | All three stated in the note |
| Bio NIT: P(engaged) below 4/6 in A | A flag in the decision rule |
| Confounding NIT: C's save→resume gap differs between scenarios | Moot: C is not run |

## Code review of the reducer (executor, architecture, wire integrity; 2026-12-10)

No DO-NOT-MERGE. Folded:

| Finding | Fold |
|---|---|
| Executor SF-1: seven of eight mutations passed the tests | Asymmetric fixtures, pinned Wilson values, flag, SE and 0.70-boundary cases, and one test building rows through the harness's own `compute_metrics`. Re-run of ten mutations (contact flip, Wald, both flags, population SD, `<=`, dirty check, identity check, engaged filter): all ten fail the tests |
| Executor SF-2 + wire NIT: the flags and readability rule were left to the eye; "near chance" was undefined | The reducer emits `flags`, `unreadable` and `has_headroom`; "near chance" is dropped |
| Architecture SF-1: no experiment or schema check | Refuses a row from another experiment or schema |
| Architecture SF-2 + wire SF: "clean tree" and "config" rested on run notes; the model check read the operator's label | Refuses a dirty or unstamped row, and rows whose code commit, code tree, configured n_ctx or per-role profiles differ or changed during the run; the label is printed beside the stamped profiles |
| Architecture SF-3: M108 misstated today's guards | M108 says what is covered (positive ledger rows) and what is not |
| Executor NIT: a missing `mock` was read as real | Refused |
| Executor NIT (verified): on a local model `--resume` prunes every finished group (`total_input_tokens = 0` on all 120 committed local Exp 37 rows) | The note forbids `--resume`; a re-start goes to a new file that the reducer reads with the first. The harness defect is #1946 (it also affects B4's blocks) |
| Wire NIT: the header-row skip is dead tolerance | Removed: a header row has no arm and is refused |
| Wire / architecture NIT: planning JSONL gets a weaker email scan | Records keep `data_home` under a temporary directory; the PR lists the check before commit |
