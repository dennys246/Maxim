# #1295 piece 1: code round 1 (2026-12-21)

There were three parallel lenses (Executor, Architecture, Wire integrity) on the build (uncommitted). Each probed in its own copied tree with a scratch HOME. None made a network call or read the endpoint with credentials.

## Wire integrity

**Producer and consumer map:**
- `run_all_checks(allow_fetch=)`: doctor and `--retry` pass True; `diagnose()` passes False. `/api/diagnose` goes through `diagnose()`.
- `request(max_bytes=)` is unchanged for existing callers.
- Config 1.8 round-trips.
- No CI step runs `maxim doctor`, and the release smoke `diagnose()` never fetches.
- `packaging` is in no constraints file.

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| W1 | DO-NOT-MERGE | `util/advisory_cache.json` was missing from `tools/base.py::_CONTROL_PLANE_DATA_FILES`. An agent's file tools could plant a fresh clean cache and silence the check, and the completeness test failed. | Folding: add it to the deny list and the test. |
| W2 | DO-NOT-MERGE | `test_offline_startup_10a::test_every_doctor_check_is_wrapped` failed on the exempt check. | Folding: the test skips the marked exemptions and pins them. |
| W3 | DO-NOT-MERGE | `lint_cut_before_redact` failed on 6 cuts whose messages reach `/api/diagnose`. | Folding: redact, then cut. |
| W4 | SHOULD-FIX | `_builds_a_run` missed `embody` and counted no-agent actions; the test used a fake flag. | Folding with R1. |
| W5 | SHOULD-FIX | The diagnose/doctor parity test passed only because both were stubbed to FAIL; the two can legitimately differ on this row. | Folding: assert the row separately; fix the docstring. |
| W6 | NIT | The read resolved `data_home()` before parsing (a `SystemExit` escapes) and imported doctor on every start. | Folding with R1. |

## Executor

There were 26 deletion probes; the guards for drafts, future `fetched_at`, `O_NOFOLLOW`, owner, pagination, the size cap, 3xx, the 403 rule, G1, G2, the release segment, the offline exemption, the `OfflineRefusal` catch, the live floor and once-per-process all went red.

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| X1 | SHOULD-FIX | open (stuck) | A list with one unreadable advisory counted as a good check, so the row stayed WARN forever and claimed "found none affecting". | Folding: a good check needs every advisory judged. |
| X2 | SHOULD-FIX | hang | A FIFO at the cache path blocked `os.open`, hanging doctor and a run's start. | Folding: `O_NONBLOCK`, plus a test. |
| X3 | SHOULD-FIX | closed, lies | A read-only `util/` made the write raise before the judgment, giving a generic FAIL that lost the advisory ids. | Folding: judge first; a failed write is a note. |
| X4 | SHOULD-FIX | test gap | Deleting the unclean-verdict branch kept the tests green. | Folding: a test. |
| X5 | SHOULD-FIX | test gap | Deleting `is_good` from the run-start message kept the tests green. | Folding: Windows and future-date run-start tests. |
| X6 | NIT | test gap | The below-floor-but-affected branch was untested. | Folding: a test. |
| X7 | NIT | closed | A huge cached timestamp raised. | Folding: bound it. |
| X8 | NIT | — | The missing-`packaging` hint named the wrong package, twice. | Folding. |
| X9 | NIT | privacy | On Windows `is_good` is always False, so every doctor run fetched: this broke "at most one lookup per 24 h". | Folding: throttle by `fetched_at` alone; a clean cache is still not a good check there. |

The builder's readings:
1. "Unreadable advisory = good check" is not the strict option; it became X1.
2. Missing metadata FAILs correctly, but `__version__` should still be judged so the FAIL names the advisories. Folding.
3. `packaging` stays uncapped, with a rationale comment (the version is year-based, the API used is stable, and a cap on a shared dependency would cause resolver conflicts for embedders).

## Architecture

All repo lints and `--audit-architecture` passed; nothing was over-built; the run-start read costs about 60 ms.

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| R1 | SHOULD-FIX | `_builds_a_run` was a fourth hand-kept argv classifier and had already drifted (`embody` missed; `--audit-architecture` warned). | Folding: the read moves to the parsed seam (`_parsed_launch` + `serve` + `roy run`), skipping `_NO_AGENT_ACTIONS`; the classifier is deleted. |
| R2 | SHOULD-FIX | The WARNING fired before `configure_logging`, so it never reached `MAXIM_LOG_FILE`. | Folding with R1, plus a test. |
| R3 | SHOULD-FIX | The new paragraph broke the cli-reference flag table. | Folding. |
| R4 | NIT | The capped-read logic was duplicated in `request()` and `fetch_url`, untested. | Folding: one helper, plus a test. |
| R5 | NIT | A private cross-import with a circular dependency. | Folding: a public helper. |
| R6 | NIT | An unused parameter and unread labels. | Folding. |
| R7 | NIT | The offline exemption was a detached name set. | Folding: a function attribute. |
| R8 | NIT | The peer-mode section test made 9 DNS attempts. | Folding: stub the probes. |
| R9 | NIT | The docs said `~/.maxim` where the code uses the data home. | Folding. |
| R10 | NIT | `packaging` was uncapped. | Kept uncapped, with a comment (see the builder's reading 3). |

The folds change `src/` (W1, R1, X1–X3, X9), so a delta code round on the fold is owed.

## Delta code round 2 (2026-12-21), on the round-1 fold

One reviewer covered all three lenses on the fold only, probing in a copy. Every round-1 finding is closed: W1–W6, X1–X9, R1–R10, and the builder's reading 2. The R8 leftover, 9 DNS attempts in `test_doctor.py::test_peer_mode_replaces_sections`, predates this branch.

Checks:
- 382 tests in the touched files pass, and 832 more in the neighbouring files.
- Every `lint_*` script, ruff and `run_mypy_public.sh` pass.
- 12 fold guards were deleted one at a time: 10 turned their tests red, and the 2 that stayed green are Y1 and Y2.

The run-start read reaches every run path exactly once: flag runs, the menu, `embody`, `--last`, `serve`, `roy run`. No other path reaches it, it imports no http, and it never raises. `request()` with no cap and no deadline makes the identical call, and `fetch_url`'s deadline and address policy are untouched. The FIFO tests cannot hang (a daemon thread).

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| Y1 | NIT | test gap | Deleting the `last_good_at <= fetched_at` bound stayed green; a planted future value read WARN forever. | Folded: a test; deletion probe red. |
| Y2 | NIT | test gap | Deleting `data_home_path`'s already-resolved branch stayed green. | Folded: two tests in `test_paths.py`; deletion probe red. |
| Y3 | NIT | open (edge) | With metadata missing, a clean verdict on `__version__` alone still recorded a good check. | Folded (`src/`, two lines): a good check also needs a full version read, both in `_judge_live` and `_last_good_at`, plus a test; deletion probe red. |

Y3 is a `src/` fold, so a one-item delta round 3 on it is owed.

## Delta code round 3 (2026-12-21), on the Y3 fold: the code rounds close

One reviewer looked at the Y3 fold only, probing in a copy, and found nothing. Every path that reads or writes `last_good_at` behaves as intended:
- the live fetch;
- the cache read;
- the rate-limit write, which carries the old value through;
- the run-start message, which requires a full version read first;
- the Windows rule, which is unchanged.

Nothing makes a row read ok wrongly or silences the run-start warning. Each fold's deletion probe went red: the guard in `_judge_live` alone, the guard in `_last_good_at` alone, the Y1 bound, and the Y2 branch. 165 tests pass, and the code rounds stop here.
