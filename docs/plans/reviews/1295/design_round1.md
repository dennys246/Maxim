# #1295 piece 1: design round 1 (adversarial, 2026-12-21)

One adversarial reviewer read the approach note (`docs/plans/advisory_check_approach.md`) before any code existed. It also read `utils/http.py`, the doctor checks, CLI and API, config, `probe_cache`, `leader_mode`, `paths`, `_offline`, `pyproject.toml` and the publication guide. It fetched the feed once without a token: HTTP 200, 7 entries all published, `x-ratelimit-limit: 60`, no `Link` header. It confirmed that httpx 0.28 applies no `.netrc` credentials.

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| A1 | DO-NOT-BUILD | leak | The note did not say how the floor is written. The obvious tool authenticates and returns drafts, so a draft id would reach a public repo and wheel. An acknowledged-defect entry that is not yet public would disclose it. | Folded: release tooling fetches without credentials, and a release-workflow lint checks the floor against the unauthenticated feed and requires a public reference per D8 entry (new D9). |
| A2 | SHOULD-FIX | open | Doctor's offline wrapper turns a non-ok row into INFO once a check touches the latch, so an affected cache would exit 0. The note's offline row contradicted its own FAIL rule. | Folded: `is_offline()` first and never touch the latch. Affected-offline is FAIL, pinned by a test. |
| A3 | SHOULD-FIX | open | Under a shared `MAXIM_DATA_HOME`, another user can supply a fresh clean cache. The floor was not applied to cache reads. | Folded: the floor applies on every judgment; a cache not owned by this user is ignored; future timestamps expire it; the rate-limit wait is capped at 1 h. |
| A4 | SHOULD-FIX | open | `1.3.5rc1` and `1.3.5.dev0` are not in `< 1.3.5` even with pre-releases on, and `1.3.4.post1` is not in `<= 1.3.4`. | Folded: judge by the release segment; a test per case. |
| A5 | SHOULD-FIX | open | The floor holds only older advisories, so a replayed old answer passes it. The ok row overclaimed. | Folded: the ok row names the fetch time and never claims completeness; staleness is D5's age rule. The release-timing note is added. |
| A6 | SHOULD-FIX | closed | A withdrawn advisory leaves the published filter but stays in the floor, so the row warns forever. | Folded: withdrawn counts for the floor, never for the verdict. |
| A7 | SHOULD-FIX | leak | A non-published entry would be cached raw. | Folded: any state other than published/withdrawn refuses the whole response; the cache keeps only the needed fields. |
| A8 | SHOULD-FIX | leak | `maxim.diagnose()` would make an undisclosed outside call for embedders; peer-mode doctor skips non-Environment sections. | Folded: the row goes in the always-on section; library callers read the cache only (new D10); disclosure in the API docs. |
| A9 | NIT | closed | Doctor judges its own interpreter; metadata can come from a shadowing distribution. | Folded: "this interpreter's install" wording; reuse `check_maxim_install`'s shadow detection. |
| A10 | NIT | — | `patched_versions` can be empty; `pip install -U` is wrong for pipx, uv and checkouts. | Folded: "no fixed release yet"; the command follows the install type. |
| A11 | NIT | — | No scope-pressure line; the config key bumps `CONFIG_FORMAT_VERSION`; no body-size cap. | Folded: a "Why a new mechanism" section; the bump is D11; a 256 KiB cap. |

Recommendations the reviewer judged not strict, both changed: D3 (a cache-only startup leaves an operator who never runs doctor uninformed) is now a background refresh when the cache is stale. D5 (always WARN) is now WARN for 7 days, then FAIL. New owner decisions: D9, D10, D11.

A1 is a DO-NOT-BUILD and the fold adds new mechanisms (the release lint, the cache-owner check, the release-segment rule), so a design round 2 on the folded note is owed before the decisions go to the owner.

## Design round 2 (2026-12-21), on the round-1 fold

A different reviewer checked each round-1 fold and attacked the mechanisms it added. It made one unauthenticated fetch (HTTP 200, 7 entries, all published, 40.7 KB). Round-1 folds: A3, A5, A6, A7 and A9 closed; A1, A2, A4 and A8 not closed (B1–B5); A10 and A11 closed but opened B2 and B7.

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| B1 | DO-NOT-BUILD | open | The release-segment rule reads `1.3.5rc1` and `1.3.5.dev0` as `1.3.5`, outside `< 1.3.5`: A4's hole again, from the other side. | Folded: clause-by-clause `Version` ordering, with no `SpecifierSet`; affected if the range holds for the raw version OR the release segment. Checked by hand on all six edge cases. |
| B2 | SHOULD-FIX | open | The offline wrapper keys on a refusal booked by the thread. The latch engaging after `is_offline()`, or a subprocess probe for the install type, books one, so an affected FAIL becomes INFO. | Folded: the check is exempt from the wrapper by name, catches `OfflineRefusal` itself and judges the cache; no subprocess; a mid-check-latch test. |
| B3 | SHOULD-FIX | leak | `diagnose()` shares `run_all_checks`, so D10 was a promise. | Folded: a required keyword-only `allow_fetch=`; the D3 hook only in `cli.main`; a `diagnose()` test under the network guard. |
| B4 | SHOULD-FIX | leak | The D9 lint ran in release.yml, after the bump PR is public. | Folded: the lint also runs in `prepr.sh` and test.yml's lint job, fail-closed on a fetch failure, pinned by the workflow-shape test. |
| B5 | SHOULD-FIX | open | A subset lint lets a trimmed or empty floor pass. | Folded: the floor must equal the published-plus-withdrawn set. |
| B6 | SHOULD-FIX | open | A future `fetched_at` gives a negative age, so D5 stays WARN forever. | Folded: a future `fetched_at` is no good check; a good check holds the current floor. |
| B7 | SHOULD-FIX | closed | A 256 KiB cap holds about 44 advisories against `per_page=100`, so growth would make every install FAIL. | Folded: `per_page=30`, a 1 MiB cap per page. |
| B8 | SHOULD-FIX | open | The background refresh had no claim, died with short commands, forgot failures and leaked threads into tests. | Folded, simplified: no thread. One synchronous fetch on the fast timeouts behind an `O_EXCL` attempt marker with a backoff for every outcome; an autouse conftest fixture; lazy imports. |
| B9 | NIT | open | The owner check is TOCTOU, follows symlinks, and has no `getuid` on Windows. | Folded: `O_NOFOLLOW` then `fstat`; Windows is D13. |

New owner decisions: D12 (never checked means FAIL, strict) and D13 (Windows cache owner). B1 is a DO-NOT-BUILD and B8 changed a mechanism, so a delta design round 3 on the round-2 fold is owed. Rounds 1 and 2 converge: round 2's findings sit in the classes round 1 opened, plus the mechanisms round 1 added.

## Design round 3 (2026-12-21), on the round-2 fold

A third reviewer covered only the round-2 folds and D12/D13. Closed: B2, B3 (note: `--retry` must pass `allow_fetch`), B6, B7, B9. Not closed: B1 (C1), B4/B5 (C3), B8 (C4, C5).

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| C1 | SHOULD-FIX | open | `1.3.5rc1` and `1.3.5.dev0` against `<= 1.3.4`, patched `1.3.5`, read clean, but a pre-release of the fix can predate the fix. | Folded after an audit (below): clause (c), a pre or dev release of the first patched version is affected; the test is the full table. |
| C2 | NIT | closed | An unparseable installed version or missing metadata was unspecified. | Folded: "could not check"; the whole check is wrapped so an error is a FAIL row. |
| C3 | SHOULD-FIX | closed | Exact floor equality against the live feed turns main, every PR and every prepr red each time an advisory is published, and shared CI addresses hit the rate limit. | Folded: the floor carries `as_of`; an offline half (parse, public references, the new floor contains the previous one) runs in test.yml and prepr; a networked half (equality with the feed as of `as_of`) runs in prepr and release.yml. |
| C4 | SHOULD-FIX | closed | "5 s total" was not a bound: `fetch_url`'s deadline does not time DNS. | Removed with the startup fetch (audit). |
| C5 | SHOULD-FIX | open/closed | The attempt marker's backoff was uncapped, crash residue was unhandled, a planted far-future marker blocked refresh, a read-only home was unspecified; on Windows a cache from another user gave ok. | Marker removed with the startup fetch (audit). Windows: a clean verdict from the cache is WARN (D13). |

**Audit (the divergence rule).** Round 3 found the third failure of the version rule (A4, B1, C1) and the second round of new holes in the startup fetch (B8, then C4 and C5). Instead of patching again:
- **Version rule:** it is reframed around the real question, "does this install contain the fix?", and pinned by a full case table checked by hand (eleven versions against `<= 1.3.4`, patched `1.3.5`).
- **Startup fetch:** it was the source of B8, C4 and C5, and it is removed. Startup reads the cache only and warns when there has been no good check for 7 days (D3, now recommended). The fetch variant goes to the owner as the alternative, with its costs.

A delta round 4 on these folds is owed.

## Design round 4 (2026-12-21), on the round-3 fold

A fourth reviewer covered only the round-3 folds. It fetched the feed once without a token (7 entries, each with one pymaxim entry and a free-text `patched_versions`) and ran the version rule in scratch. Items 3 (the startup read) and 4 (Windows) held, apart from E7 and E8.

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| E1 | SHOULD-FIX | open | A `patched_versions` shaped as a range or list raised, and read as "no patched version" dropped rule (c). | Folded: anything but one version is "could not check advisory X". |
| E2 | SHOULD-FIX | open | Release segments compared as tuples: `1.4.0rc1` against `P = 1.4` read clean. | Folded: the release-segment comparison is gone (the unified rule). |
| E3 | SHOULD-FIX | open | "Any entry" was unstated; with a gap (`<= 1.3.4`, `P = 1.3.6`), `1.3.5rc1` read clean. | Folded: any entry matches; the unified rule. |
| E4 | SHOULD-FIX | leak | The offline half of the lint cannot tell a draft advisory reference in a D8 entry from a public one. | Removed: D8 moves to piece 2's human-reviewed manifest (owner decision). |
| E5 | SHOULD-FIX | leak | The networked half ran only in prepr, which is followed by attention only, so a hand-edited draft id could merge. | Removed with the packaged id list (audit). |
| E6 | SHOULD-FIX | open | `as_of` had no bound; the previous release's floor had no source in a shallow clone. | Removed with the packaged id list (audit). |
| E7 | NIT | open | On Windows a planted clean cache silenced the startup WARNING. | Folded: an unverified clean cache is never a good check, in doctor or at a run's start. |
| E8 | NIT | closed | Removing the thread also removed the conftest fixture. | Folded: an autouse stub that resets the once-per-process flag. |

**Audit (the divergence rule, second time).** Round 4 found:
- the fourth failure of the version rule (A4, B1, C1, E1–E3);
- the third round of holes in the packaged id list and its lint (A1; B4, B5; C3; E4–E6).

So both were redesigned rather than patched:
- **Version rule:** it is now answered from the patched version wherever one exists: affected if the raw version is below `P` and the range's lower bounds hold, with "could not check" for any patched value that is not one version. It removes the release-segment comparison that E2 broke and covers E3's gap. Fifteen hand-checked cases.
- **Packaged id list:** its only job was catching an empty or cut feed (A5), and a code constant (`MIN_PUBLISHED_ADVISORIES = 7`) does that without ever carrying an id. The release tooling, `as_of`, both lint halves and the floor file are gone.
- **D8:** this release's acknowledged defects move to piece 2's human-reviewed upgrade manifest.

A delta round 5 on the redesign is owed.

## Design round 5 (2026-12-21), on the round-4 redesign

A fifth reviewer covered only the redesign. It fetched the feed once without a token and ran the unified rule in scratch (packaging 25.0). These held: whitespace around `P`, a trailing comma (refused), `""` versus null, an exclusive lower bound against `.post1` and `rc1`, and an epoch on `P`. Nothing in the note still needs packaged advisory text. E8 holds.

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| F1 | SHOULD-FIX | open | When the range's upper bound disagrees with `P` (`<= 1.3.5` with `P = 1.3.5`; `< 1.3.5` with `P = 1.3.4`), the patched-only rule read installs the range lists as vulnerable as clean. | Folded: affected if the range test OR the patched test matches. Being a union, it can only flag more installs. Nine cases checked by hand. |
| F2 | SHOULD-FIX | closed (crash) | A version over 4300 digits raises a plain `ValueError`; a cached one would stop every run's start. | Folded: `ValueError` caught per advisory and at the start-of-run read. |
| F3 | SHOULD-FIX | closed | Support can delete a published advisory, and the feed may omit withdrawn ones, so the count can fall and every install would read "could not check" for good. | Folded: the claim is corrected; the remedy is to lower the constant in a release; the test pins the constant to the recorded live count, not to 7. |
| F4 | NIT | open (theoretical) | "Release segment" must keep the epoch. | Folded: defined as `Version(v.base_version)`. |
| F5 | NIT | closed | On Windows, every run's start logs the no-good-check WARNING. | Folded: stated in the note. |

F1 is the only fail-open finding. It sits in a class already covered, and its fold is a union that can only add affected verdicts. A one-item delta round on F1 is owed, per the reviewer.

## Design round 6 (2026-12-21), on the F1 fold: the design rounds close

A sixth reviewer covered only the version rule after F1, F2 and F4. It ran 22 hand-picked cases and a 4,200-combination fuzz (pre, dev, post, local and epoch versions; exclusive and inclusive bounds and `=`; final, pre, post, dev and missing patched values) with packaging 25.0 and no network. It found **no fail-open case**, and neither half of the union masks the other: a range match returns before `P` is parsed, and a bad `P` gives "could not check", never clean.

| ID | Severity | Fail | Finding | Disposition |
|---|---|---|---|---|
| G1 | SHOULD-FIX | closed (crash) | A non-string range or patched value raises `TypeError`/`AttributeError`, past the per-advisory catch: one FAIL row hides the other advisories, and a cached one stops every run. | Folded: a non-string value is "could not check advisory X" before parsing; the start-of-run read type-checks too. |
| G2 | NIT | closed | `= 1.3.4` with `P = 1.3.5` flags `0.1`. | Folded: `==` counts as a lower bound in the patched test. |

Every round-6 finding is fail-closed and in a class already covered (F2), so per CLAUDE.md "Faster without lowering the bar" (1) no further design round is owed. Rounds 1 to 6 converged after two audits (round 3: the startup fetch was removed; round 4: the version rule was redesigned and the packaged id list replaced by a count). The build's code review starts from this note.
