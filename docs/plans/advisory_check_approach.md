# #1295 piece 1: doctor checks published advisories for the installed version (approach note)

Target: 1.3.8 (the 2027-01-15 cut; `release_1_3_7.md` §Exit item 4, moved by its amendment). This is a gate input
(it decides what an operator is told is safe), so per CLAUDE.md "Faster without lowering the bar" (1) it gets this
note and an adversarial design pass before code. Pieces 2 and 3 (the upgrade manifest, `maxim doctor --upgrade`) are
out of scope here. Design rounds 1 to 6 (2026-12-21) and two audits are folded below; the rounds are closed; their record is
`docs/plans/reviews/1295/design_round1.md`.

## The data source, first (release plan §Line 2)

**The repo's own advisory list, read without credentials:**
`GET https://api.github.com/repos/dennys246/Maxim/security-advisories`. Checked on 2026-12-21, with no token, by
hand and by four reviewers:

- HTTP 200, a JSON list of 7 entries, every one `state: "published"`, each with `published_at`. These are all seven
  published `pymaxim` advisories: 7qh4 (high), 8r36, 7xgg, rm3x, vqv5, 6q46, rjg9 (medium).
- Each entry has one `vulnerabilities[]` item for `pip`/`pymaxim`, with a `vulnerable_version_range` of `<= 1.3.1`,
  `<= 1.3.3` or `<= 1.3.4`, and a free-text `patched_versions` holding one version.
- Headers: `x-ratelimit-limit: 60`, `cache-control: public, max-age=60`, no `Link` header; the body is about 41 KB.

GitHub's global advisory database and OSV list none of the seven (the release plan's trap, confirmed 2026-12-17). A
check built on either would report a vulnerable 1.3.1 as clean, so neither is used.

**Never with credentials.** Read without a token, the endpoint returns published advisories only. Read with a
maintainer's token (including `gh api`, which always authenticates), it also returns drafts. So:

- The endpoint has no `auth_provider`.
- A response containing ANY entry whose `state` is not `published` or `withdrawn` is refused whole, as "could not
  check", and nothing from it is cached.
- The cache keeps only id, state, severity, ranges, patched versions and `published_at`, never the raw response
  (round 1 A7).

**Nothing advisory-specific is packaged** (round 4 audit). Rounds 1 to 4 spent most of their findings (A1, B4, B5,
C3, E4, E5, E6) on a packaged list of advisory ids and the lint that kept it public: every way of writing ids into a
release risks writing a draft one. The list's only job was to catch an empty or truncated feed. Its advisories
predate the release, so it almost never changes a verdict (A5).

A number does that job and cannot leak: `MIN_PUBLISHED_ADVISORIES = 7`, a literal in the code. A feed listing fewer
published-plus-withdrawn advisories is "could not check (feed incomplete)". The count normally only grows, and a
stale constant only weakens the check, never makes it lie. The exception (round 5 F3): GitHub Support can delete a
published repository advisory, and the unauthenticated feed may omit withdrawn ones (unverified: its `state` filter
has no `withdrawn` value). Either drops the count below the constant, and every shipped install then reads "could
not check" (fail-closed). The remedy is to lower the constant in the next release, and the test pins the constant
at or below the live count recorded in its own comment, not at 7 forever.

## Why a new mechanism (front-gate scope pressure)

Two existing mechanisms were considered, and neither fits:

- `runtime/probe_cache.py` is a per-URL cache of probe outcomes, with TTLs of at most 600 s. Its `is_fresh` is
  reused here (it rejects future timestamps); its file and TTL table are not.
- `leader_proxy::_get_latest_pypi_version` asks pip for the newest PyPI version. PyPI knows nothing about advisories.

The new code is one doctor check, one small module (fetch, parse, judge, cache) and one read at a run's start. It
is not a new subsystem, and it adds no release tooling.

## What leaves the machine (privacy; the owner's comment on #1295, 2026-12-17)

- **Nothing about the install.** The endpoint lists every advisory for the repo, and the version comparison is done
  locally, so the request carries no package version. GitHub sees the machine's IP and that something read Maxim's
  advisory list.
- **A fixed, generic `User-Agent`** (GitHub requires one). It carries no version, host or mesh detail.
- **At most one lookup per cache period (24 h) per data home, and only when `maxim doctor` runs.** The throttle reads
  the cache's `fetched_at` alone, so it holds on Windows too, where a clean cache is still not a good check (code
  round 1 X9). A run's start
  reads the cache and never fetches (D3). `maxim.diagnose()` and embedders never fetch (D10).
- **An off switch:** a `maxim config` key, with no new env var. Offline mode means no lookup.
- **Disclosure:** the doctor row, `docs/user/` and the Python API docs say that the check contacts api.github.com,
  and how to turn it off.
- **Peers look up for themselves (D4).** Each machine may run a different version, and asking the leader would add
  a new proxy route for no privacy gain.

## The version rule

The question is "does this install contain the fix?" (round 4 audit). The rule failed four times (A4, B1, C1, and
E1–E3), each time on a boundary between a range and a pre, dev or post release. It is now answered from the patched
version wherever one exists, and the range still counts (round 5 F1):

- The install is affected by an advisory if ANY of its `vulnerabilities[]` entries naming `pip`/`pymaxim` matches.
- **The range:** the entry matches if every clause holds for the install's raw version or for its release segment
  (`Version(v.base_version)`, which keeps the epoch and drops pre, dev, post and local parts; round 5 F4).
- **With a patched version `P`** (one PEP 440 version), the entry ALSO matches if the raw version is below `P` and
  every lower-bound clause (`>`, `>=`, and `==`, which bounds from below too; round 6 G2) holds for the raw version or
  the release segment. Either test is enough, so
  when the range and `P` disagree the install is affected (round 5 F1: `<= 1.3.5` with `P = 1.3.5`, or `< 1.3.5`
  with `P = 1.3.4`). Worked cases:
  - Against `<= 1.3.4` with `P = 1.3.5`: `1.3.4.post1`, `1.3.5rc1` and `1.3.5.dev0` are affected; `1.3.5`,
    `1.3.5.post1` and `1.3.6rc1` are not.
  - `1.4.0rc1` is affected with `P = 1.4`.
  - `1.3.5rc1` is affected with `P = 1.3.6` (round 4 E3's gap case).
- **With no patched version** ("no fix yet"): the range test alone. GitHub's `=` maps to `==`.
- **Could not check advisory X**, never skipped and never read as "no fix yet" (round 4 E1), when:
  - `patched_versions` is not one version (a range like `>= 1.3.5`, a list like `1.2.9, 1.3.5`);
  - the range does not parse;
  - the advisory has no `pip`/`pymaxim` entry.
- Plain `Version` ordering, never `SpecifierSet`, whose pre-release exclusions caused A4. Local labels are dropped.
- `Version()` raises a plain `ValueError` (not `InvalidVersion`) for a number over 4300 digits, so both are caught:
  per advisory as "could not check advisory X", and at a run's start, whose cache read is wrapped the same way, so a
  bad cached value never stops a run (round 5 F2).
- A range or patched value that is not a JSON string (a number, bool, list, object or null where a string is due) is
  "could not check advisory X" before any parsing, so one malformed advisory never hides the others, and the
  start-of-run read type-checks the cached values the same way (round 6 G1).
- **Could not check the install** when its version does not parse, its metadata is missing (round 3 C2), or
  `packaging` is missing (`pip install --no-deps`; D7). With the metadata missing but `maxim.__version__` readable,
  that one version is still judged and any advisory it hits is named in the row, which stays FAIL "could not check
  the install" (code round 1, reading 2). The whole check is wrapped, so an unexpected error is a FAIL
  row, never a crash.
- **The test is a full table**, checked by hand on 2026-12-21 (15 cases):
  - final, pre, dev, post, local and epoch versions, below, at and above each bound;
  - a single, missing, range-shaped and list-shaped patched value;
  - ranges with lower bounds, and advisories with several entries.

## Every input the check consults, and how each could lie

| Input | How it could lie | What the check does |
|---|---|---|
| Feed availability (DNS, connect, timeout, 5xx) | Silence read as "no advisories" | "Could not check", never ok. `maxim doctor` can wait on an untimed DNS lookup, as its other network rows already can. Nothing on a run's start path fetches. |
| Offline mode | Doctor's offline wrapper turns a non-ok row into INFO once the thread books a refusal (A2, B2) | The check is exempt from `_wrap_checks_for_offline` by name. It catches `OfflineRefusal` itself, judges the cache, and runs no subprocess. An affected cache is FAIL. Test: the latch engages mid-check while the cache is affected, and the row stays FAIL. |
| Rate limit (60 per hour per IP without a token) | Arrives as **403** (`HTTPAuthError`), not 429 | A 403 with `x-ratelimit-remaining: 0`, or any 429, is "could not check (rate limited)". Doctor does not refetch before the reset time, capped at 1 h. Any other 403 is also "could not check". |
| Status 301/404 (repo renamed, moved or made private) | Redirects are off in `utils/http`, so an empty answer looks clean | "Could not check", naming the status. |
| Response shape and size | Garbage parsed into an empty list; an unbounded body; a cap too small for a page (B7) | Any shape error makes the whole result "could not check". `per_page=30`, with a 1 MiB cap per page. |
| Draft entries | An authenticated path returns drafts, which would be cached or printed (A7) | Any state other than `published`/`withdrawn` refuses the whole response, and nothing from it is cached. |
| Withdrawn advisories | Dropped from the verdict, but still part of the feed (A6) | Counted toward `MIN_PUBLISHED_ADVISORIES`, never in the verdict. |
| Pagination | A list cut at `per_page` looks complete | `per_page=30`. A `Link: rel="next"`, or a full page, means requesting `page=N` of the same registered endpoint (never a URL the response names), up to 10 pages, then "could not check". |
| **"Zero found" when advisories exist** (wrong repo, truncated or replayed answer) | The core lie the plan names | Fewer than `MIN_PUBLISHED_ADVISORIES` published-plus-withdrawn entries is "could not check (feed incomplete)", on every judgment, cache reads included. A replayed old answer that still meets the minimum can hide a newer advisory; the ok row names its fetch time, and D5's age rule bounds how old it can be. |
| The installed version (A9) | `maxim.__version__` and `importlib.metadata.version("pymaxim")` can disagree. A source checkout carries the last published version. Doctor judges its own interpreter. | Read both; if they differ, the row names both, and the install is affected if either is. `check_maxim_install`'s shadow detection is reused. A source checkout gets a note, and its verdict is unchanged (D6). The row says "this interpreter's install". |
| The cache (`util/advisory_cache.json`, `atomic_write_json`, `_format_version`) (A3) | Stale; from the future; written before an upgrade; written by another user through a shared `MAXIM_DATA_HOME`; hand-edited | It stores the filtered list and its fetch time, never a verdict, so an upgraded install re-judges itself. The minimum applies to cache reads. It is opened with `O_NOFOLLOW`, and its owner read by `fstat` on that descriptor; a cache not owned by this user is ignored (B9). A future `fetched_at` means expired AND no good check (B6). On Windows, which has no `getuid`, the owner cannot be verified: an affected cache is FAIL, and a clean cache counts as no good check, in doctor and at a run's start (D13, round 4 E7). |
| Config | The off switch read wrongly | One `maxim config` key (`doctor.advisory_check`, config-only, default on) through `resolve_setting`. A `ConfigurationError` means on, and the row says the config is unreadable. Off is an explicit INFO row, never ok. The key bumps `CONFIG_FORMAT_VERSION`'s minor version (D11). |
| The caller (A8, B3) | A run's start or the library making an outside call; the row skipped in peer mode | The row sits in doctor's always-on Environment section. `run_all_checks` and the check take a required keyword-only `allow_fetch=`. `maxim doctor` and its `--retry` loop pass True; `maxim.diagnose()` passes False, tested under the network guard with zero attempts. |
| A run's start (round 3 audit) | Rounds 2 and 3 found new holes in a startup fetch (B8, C4, C5) | No fetch (D3). A run-building CLI command's start reads the cache at the parsed launch seam (`cli._parsed_launch`, after `configure_logging`, for every flag run and `embody`, not the one-shot actions; plus the `serve` and `roy run` dispatch; code round 1 R1), never in `build_primary_router`, which the library shares. An affected result logs one WARNING. No good check for 7 days, or ever, logs one WARNING naming `maxim doctor`. A clean, fresh, verified result logs nothing. An autouse conftest fixture stubs the read and resets the once-per-process flag (round 4 E8). |

## The rows

| Situation | Status | Message (shape) |
|---|---|---|
| Affected by one or more advisories (live or cached, online or offline) | FAIL (doctor exits 1) | Each advisory's id, severity and patched version ("no fixed release yet" when there is none), plus the upgrade command for this install type: pip, pipx, uv, or `git pull` for a source checkout (A10) |
| Clean against a list that meets the minimum | ok | "none published as of <fetch time, UTC> affects this interpreter's install (<version>); source: api.github.com" |
| Could not check, last good check under 7 days old | WARN (D5) | The reason, plus the last result and its age |
| Could not check, no good check for 7 days or more, or ever | FAIL (D5, D12) | The reason, and "no successful advisory check since <date>" |
| Disabled by config | INFO | "advisory check off (it contacts api.github.com; `maxim config set doctor.advisory_check true` turns it on)" |

A "good check" is a fetch whose list met the minimum, whose `fetched_at` is not in the future, whose cache this
user owns, and whose verdict was clean: every published advisory judged and none affecting the install (code round 1
X1). A list holding an advisory that cannot be read is therefore "could not check", and reaches D5's FAIL after 7 days;
no row says "found none affecting" unless every advisory was judged. The cache records `last_good_at`, when the install
last had such a check, for D5's clock. A failed cache write is a note on the row, never its verdict (X3). On Windows, only a live fetch in this doctor run counts, so a run's start on Windows logs the no-good-check WARNING
every time (round 5 F5; fail-closed, by D13).

## Owner decisions (asked together; the strict option is first and recommended)

**Decided 2026-12-21 (owner, relayed by the merge train): D1–D13 all as recommended, the strict option in each.**
The alternatives below are kept as the record of what was weighed.

- **D1, the source:** the repo endpoint, never with credentials, with a count floor in the code. Alternative: the
  endpoint alone, with no defence against an empty list.
- **D2, the default:** on, with a `maxim config` off switch. Alternative: off until opted in.
- **D3, a run's start:** reads the cache only and never fetches. An affected result, or no good check for 7 days or
  ever, logs a WARNING naming `maxim doctor`. Alternative (rounds 1 and 2): a startup fetch when the cache is stale.
  That needs an attempt marker with a capped backoff, an abandonable DNS bound and an owner check on the marker, and
  rounds 2 and 3 found new holes in it.
- **D4, peers:** each machine looks up for itself. Alternative: ask the leader through a new proxy route.
- **D5, "could not check":** WARN while the last good check is under 7 days old, then FAIL. Alternatives: always
  WARN, or always FAIL.
- **D6, version reads:** affected if either version read is affected; source checkouts are noted, not excused.
  Alternative: trust `importlib.metadata` only.
- **D7, version parsing:** add `packaging` (the PEP 440 reference) as a core dependency, with the rule above.
  Alternative: a hand-rolled comparator, itself an input that can lie.
- **D8, this release's acknowledged security defects (release plan §Line 2; changed by the round 4 audit):** move
  them to piece 2's upgrade manifest. That is human-written release metadata, reviewed and scanned like the
  changelog, and it keeps piece 1 free of any packaged advisory text. Alternative: a packaged file in piece 1. Round 4
  showed that no offline lint can tell a draft advisory reference from a public one (E4), so it rests on the same
  review anyway.
- **D9, the minimum count:** `MIN_PUBLISHED_ADVISORIES` as a literal in the code, raised by hand when an advisory is
  published (a stale value only weakens the check). Alternative: a packaged id list with a networked lint, in which
  rounds 1 to 4 found leaks and fail-opens (A1, B4, B5, C3, E4, E5, E6).
- **D10, library callers:** `maxim.diagnose()` and embedders read the cache and never fetch, enforced by
  `allow_fetch=`. Alternative: they fetch as doctor does.
- **D11, the config key:** accept the `CONFIG_FORMAT_VERSION` minor bump for `doctor.advisory_check`.
- **D12, never checked:** an install with no good check at all is FAIL from its first doctor run. That includes a
  fresh install whose first run is offline or rate limited. The release smoke job's `diagnose()` runs against a
  seeded cache. Alternative: a 7-day grace from install time, which an old install can game.
- **D13, Windows:** the cache owner cannot be verified, so a clean cache is never a good check there; an affected
  cache is still FAIL. Alternative: ignore the cache on Windows, so the check never works offline.

## Limits, stated up front

- Installs older than the release that ships this can never warn themselves. Per Q9, the README and PyPI
  description flag the oldest affected versions.
- The count floor catches an empty or cut list, not a stale one; D5's age rule bounds staleness.
- Doctor judges the interpreter it runs in. A leader running from another environment is judged when that
  environment runs doctor, and is warned at its own start from its own cache.
- A forged response needs a CA the machine trusts (TLS to api.github.com, and the endpoint uses the `public` address
  policy). Such an attacker can also replace the installed code.
