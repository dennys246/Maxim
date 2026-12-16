# 1.3.6: the owed fixes, the last T1-2 clause, and the lines that carry

**Status:** proposed 2026-12-05, the day 1.3.5 shipped, by the 1.3.6 merge-train session. The owner answered Q1 and
Q6 the same day (relayed by the line 5 session; Q6 re-decided the same day), and Q2, Q3, Q4, Q5 and Q7 directly. All seven are recorded under §Owner decisions. Numbers were read on `origin/main`
bafb8e46 and from `gh` on 2026-12-05. Re-check any number before citing it later.

**Revised 2026-12-07** (after this plan merged as #1915): #1912 and #1913 fixed; #1928 added to the exit; the
2026-12-06 owner decisions and the line 5 measurements recorded (§Later decisions).

> **Released as v1.3.6 "Who said it" (2026-12-17 UTC; cut one day before its target, owner, 2026-12-16;
> [release_1_3_6.md](../announcements/release_1_3_6.md)).** It ships:
> - **The exception rows:** #1866 and #1867 (#1866 PR 3), #1609 (#1888), #1729 (#1936, with #1943 PR A and PR B),
>   #1753 (#1925) and #1806 (PR 1d and PR 2) repaid; #1342, #1632, #1811 and #1825 renewed to 1.3.7 by the owner
>   (2026-12-07 and 2026-12-09). #1912, #1913 and #1928 are fixed.
> - **#1944:** PR A (unanswered critical prompts refused outside a clean sim; prefetch only for a line typed at this
>   machine, #1342 item 2) and the run-evidence stamps B1 and B2.
> - **What had merged of the lines that do not gate:** the orchestrator slices S0 and S1, #1839 PR B and #1858; world
>   clock A-pre PRs 2–4; B0b; #1781; the peer and leader fixes #1898, #1899 and #1902; #1263's worker and thread
>   fixes; #845's and #1288's fixes and dormancy decisions; B4's fence and prereq 9 (scripts and docs only).
>
> **Not in it:** #1806 PR 2b and 3, the #1944 stamps B3 and B4, #1263's thread guard, orchestrator S2, #1762's code PRs and the
> rest of loop phase 2; they carry to the post-cut queue. T1-16 stays EARNED (narrow); T1-2 ships STALE under
> `release-1.3.6-T1-2`, the first clause under the owner's standing rule for patches (2026-12-10), re-checked by hand
> at the bump commit as the only STALE or BROKEN row; no new behavioural claim. No new Python warning (§Release
> notes); the notes name 1.3.5's `CostTracker` `DeprecationWarning` (#1769). `maxim.advisor` is unchanged since
> v1.3.5, so AvServ needed no §18 notice.

**What this plan follows.** [release_1_3_5.md](release_1_3_5.md) D1 still holds: a release is defined by its lines,
and the orchestrator and loop lines take a number when they are ready. [roadmap_1_3_x.md](roadmap_1_3_x.md) §1.3.6
still names 1.3.6 "the loop, phase 2". This plan keeps that as a line (line 3 below) but does not make the cut wait
for it. What 1.3.6 must carry is the work 1.3.5 deferred under committed exceptions.

## Why 1.3.6 is shaped this way

- **Ten committed exceptions fall due at this cut.** 1.3.5 shipped 11 known defects under owner exceptions in
  [silent_wrong_exceptions.json](silent_wrong_exceptions.json). Ten of them are due "by the 1.3.6 cut". The
  eleventh, silent-wrong #1788, rides A-post with B2 (#1150) and is not due here (release_1_3_5.md §Owner decisions
  at the cut). Four of the ten are labelled `security`.
- **1.3.6 is the last patch the T1-2 amendment covers.** The 2026-10-18 amendment (roadmap_1_3_x.md §Path to 1.4.0;
  outstanding.md M25) gives each of 1.3.3, 1.3.4, 1.3.5 and 1.3.6 one committed T1-2 release exception. 1.3.5's D14
  declined to extend it to a 1.3.7. So 1.3.6 may take `release-1.3.6-T1-2`, and it is the last one. After 1.3.6 a
  STALE T1-2 blocks every release unless the owner makes a new decision, and 1.4.0 takes none (B4 resolves T1-2).
  *Superseded 2026-12-10 (§Later decisions):* the owner's standing T1-2 rule for patches lets a 1.3.x patch after
  1.3.6 ship with T1-2 STALE under its conditions; 1.4.0 still takes none.
- **A new `security` issue arrived with the release.** #1912 (two inline-key shapes still pass as references, the
  edge leaks the GHSA-rm3x fix left) was filed 2026-12-05. Under "Filing is not fixing" it needs a fix or a committed
  owner exception by 2026-12-12.
- **A downstream break that nobody named.** 1.3.5 changed CostTracker so a caller's clock that disagrees with the
  seeded month raises a `DeprecationWarning` (#1769, world clock A-pre PR 1a, 87aa0e89). The CHANGELOG listed it as
  one line under `### Fixed`. Overdrive runs its suite with warnings as errors, so its strict xfail OD-I1 went red
  instead of XPASS (Overdrive's O141). That is a release-notes gap, and §Release notes closes it.
- **The robot is down.** The Reachy Mini was dropped on 2026-12-04 and one motor is broken; replacement parts are on
  order. Nothing that needs the robot can be on this exit list.

## Exit

**Target cut: Friday 2026-12-18** (owner decision 2026-12-05, two weeks after 1.3.5). Each session holding an
exception row says by about 2026-12-11 whether its fix makes that date. A row that will not is renewed in a committed
owner exception before the bump PR, on purpose and not on the day.

1.3.6 is ready to cut when all of these hold:

1. **The ten exceptions due at this cut are repaid.** For each row of the table below, either the fix has merged and
   the issue is closed by its own `Closes #N`, or the owner has committed a renewal to `silent_wrong_exceptions.json`
   on `main` before the bump PR, naming the release it moves to. The strict option, and this plan's recommendation,
   is the fix. A renewal is an owner exception, not a default.
2. **#1912 and #1928.** #1912 is fixed (#1916, merged 2026-12-06). #1928 (`silent-wrong`, filed 2026-12-06: a
   non-text tick erases a typed input waiting under #1414) is fixed, or a committed owner exception covers it from
   2026-12-13 (line 1).
3. **`release-1.3.6-T1-2` is on `main` before the bump PR**, in `docs/experiments/evidence_exceptions.json`, in the
   `release-1.3.5-T1-2` form. At the bump commit someone re-checks by hand with `scripts/_ledger.py` that T1-2 is the
   only STALE or BROKEN row (M25 is still unbuilt). The clause's `reason` points at the standing patch rule (§Later decisions (2026-12-10)), not at a last per-patch
   clause. *Cut prep 2026-12-16:* the clause is added by the cut-prep PR, checked by hand on `main` 34eaa0f2d (36
   rows, T1-2 the only STALE, 0 BROKEN; no row's status moved since v1.3.5). The rule's conditions: the README now
   shows T1-2 STALE in its claims table (its displayed status is linted); the site and the 1.3.6 release notes are confirmed at the cut.
4. **T1-2's evidence path is written down** (line 5): which run resolves T1-2 before 1.4.0, under the weak-evidence
   rule, and what the release after 1.3.6 does if B4 has not run by then. This is a plan, not a run; a run on the rig
   needs the owner first. *Cut prep 2026-12-16:* [baseline_floors.md](baseline_floors.md) §Stages (T1-2's evidence
   path to 1.4.0) now carries the standing rule: B4 resolves T1-2, a later 1.3.x patch ships under the same rule if
   B4 has not run, and 1.4.0 waits for B4.
5. **The nightly on the merge commit is green** (`check_nightlies.py --at <sha>`, checked by `release.yml`).
6. **M97:** Overdrive's weekly drift job (`drift.yml`, Mondays 06:17 UTC) has been read, and a red run is named in the
   release check.
7. **The release notes name every new warning** (§Release notes).
8. **AvServ:** if any PR in 1.3.6 touches `maxim.advisor` or the §18 surface, AvServ is told whether §18 changed (the
   owner relays), as for 1.3.5.

**Only some of this is checked by a tool.** `changelog_fragments.py check` covers the fragments and the bump section,
the evidence gate covers the T1-2 clause's shape, and `check_nightlies.py` covers the nightly. Items 1, 2, 4, 6, 7
and 8 are the release session's checklist. Item 7 gets backlog row M105 (§Release notes).

Lines 3 (loop phase 2 and the orchestrator), 4 (world clock A-pre), 6 (Maxim-web) and whatever is unfinished in line 2
do not gate the cut, except where an exception row below depends on them. Whatever has merged ships.

### The ten exceptions due at the 1.3.6 cut

| Exception | Issue | What repays it | Line | Needs first |
|---|---|---|---|---|
| silent-wrong-1866 | #1866 | **Repaid by #1866 PR 3** (the deferred AUT-live walk; `Closes #1866`), after PR 1a (#1883) and PR 1b (#1938); its row left `silent_wrong_exceptions.json` in that PR | 3 (orchestrator) | #1885 merges (PR 3 is stacked on it) |
| silent-wrong-1811 | #1811 | the mode filesystem policy wired into the file tools. **Renewed to 1.3.7** (owner, 2026-12-09; §Later decisions) | 7 (moved from 5, Q2) | its approach note (decided 2026-12-01: wire it) |
| silent-wrong-1867 | #1867 | **Repaid by #1866 PR 3** (option 1: the imagination step saves the NAc it decayed; `Closes #1867`); its row left `silent_wrong_exceptions.json` in that PR | 3 (orchestrator) | #1885 merges (PR 3 is stacked on it) |
| security-1342 | #1342 | 1.3.5 line 5's stray-writes group: `maxim.run()` limited (item 1, open). Item 2 (prefetch reads the working directory) is fixed by #1944 PR A: prefetch runs only for a line typed at the local terminal (owner, 2026-12-11). **Renewed to 1.3.7** (owner, 2026-12-09; §Later decisions) | 7 | none (known cause) |
| security-1609 | #1609 | `--interrupt_requests False` together with the 2026-11-09 probe tolerance (conditions 1–7). **Repaid** by #1888 (merged 2026-12-08; #1609 closed); row removed from the JSON | 5 | done |
| security-1632 | #1632 | the leader's server holds the mesh key (1.3.5 line 6 item 4, with #1633 and #1478 after it). **Renewed to 1.3.7** (owner, 2026-12-07; §Later decisions) | 5, after #1609 | design pass converged 2026-12-07; #1932 and a prerequisite fix first |
| security-1729 | #1729 | the voice-turn gate ([voice_turn_gate_1519_approach.md](voice_turn_gate_1519_approach.md)). **Repaid** by #1936 (#1729 closed 2026-12-09); its PR 2 defect (unlabelled voice renders) is now #1943, `security-1943`, renewed to 1.3.7; **repaid** by #1943 PR A (#1952) and PR B (branch `fix/1943-voice-labels-pr-b`), which removes the row | 1, after #1912 and the polish | done |
| security-1753 | #1753 | one prompt-line grammar, from draft #1886's note v2 (G1–G5). **Repaid** by #1925 (merged 2026-12-09; #1753 closed); row removed from the JSON | 5 | done |
| security-1806 | #1806 | PR 1d and PR 2 of the device-registry ladder (Q3); 2b and 3 follow as features. **Repaid** by #1930 (1d) and PR 2 as #1931 + #1937 (merged 2026-12-09); #1937 removed the row from the JSON; #1806 stays open for 2b and 3 | 2 | done |
| security-1825 | #1825 | response and whisper config move to the data home. **Renewed to 1.3.7** (owner, 2026-12-09; §Later decisions) | 7 | none (the decision it waited on is taken) |

**Owners (owner decision 2026-12-05, Q2).** #1342, #1825 and #1811 form a new line 7, because #1342's fix runs
through the same file-write policy #1811 wires; it also takes #1811 off line 5's load. #1632 goes to line 5 after
#1609, since both edit the leader's server spawner and `leader_proxy.py`; it needs a design pass first and is the row
most likely to need a renewal. #1729 goes to line 1 after #1912 and the redaction polish, ahead of line 1's items that
do not gate the cut. #1867 goes to line 3 with option 1, folded into #1866 PR 3: it was found reviewing #1866's design,
it lives in the same teardown, and option 2 depends on the session-end order #1866 is changing.

**security-1806 is a feature line under a security label.** Its five PRs (1d, 2, 2b, 3, and the robot check after
repair) are about 1,000 `src/` lines. The owner decided (2026-12-05, Q3) that the row closes when PR 2 merges: 1d
and 2 are the parts that decide which device the agent attaches to. PR 2b and PR 3 ride 1.3.6 if ready and do not
gate the cut.

## The lines

Sessions are the ones running on 2026-12-05; the kickoff prompts are in the owner's handoff notes, not in the repo.

### Line 1: redaction and the stop deadline

- **#1912** (security, by 2026-12-12): `is_secret_reference` takes an inline key starting with `/` or `~` as a file
  path, and accepts `keyring:x:y` with a key inside; plus the doctor keyring test whose True branch forces nothing.
  The canary `test_config_cli::test_a_planted_key_reaches_no_surface` gets both shapes.
- **The redaction polish** (known fixes, same PR or the next): the console-token hint through
  `key_file_path(CONSOLE_KEY_NAME)`; the `truncate_key` docstring; the projection-derived
  `MAXIM_LANE_<TIER>_REMOTE_API_KEY` marked derived; one `<redacted>` constant; the `_key`, `password` and
  `credential` suffixes; `repr=False` on `LLMConfig.api_key`/`providers` and `PeerConfig.api_key`.
- **#1729, the voice-turn gate** (an exception row, Q2): after #1912 and the polish, ahead of the items below,
  which do not gate the cut. The owner split it into PR 1 (the gate, aimed at the cut; a security fix, so it keeps
  a local full suite) and PR 2 (the renders, after). The rate cap refuses an operator's typed "yes" once the
  minute's cap is spent (owner, 2026-12-06). The exception row's target stays the 1.3.6 cut; the call at the cut is
  a renewal only if PR 1 has not merged.
- **#1928** (`silent-wrong`, limit 2026-12-13): the cause is known, but dropping falsy `cli_input` keys at merge
  regressed twice in the #1729 design. The fix is a "consumed by" contract with an explicit consumer on every path
  (the robot early return, `run_agent_loop`), about 60–100 `src/` lines after a one-page approach note. If it misses
  2026-12-13, line 1 asks the owner for a committed exception before the limit, not after.
- **#1913** (`OPENAI_BASE_URL` used unvalidated): option (b), an explicit `base_url` (owner decision
  2026-12-05, Q5). The owner extended the same fix to `ANTHROPIC_BASE_URL` the same day. Fixed (#1918, merged
  2026-12-06).
- **The #1902 deadline backend** for the strict "any" `_proxyless_client` and `_proxy_mounts` transports. #1908's
  docs fold into this PR and #1908 is closed (owner, 2026-12-05). PR #1932.
- **The peer.yml-export warning:** its approach note is written; the owner chose option A now and B later. PR #1929,
  which also fixes a peer.yml-only peer's first run hanging.

### Line 2: the device registry (#1806)

#1815 (the approach note, D1–D20) goes ready first. Then PR 1d (the library: read verbs, `open_controller`,
`device_state.json`, the sanitiser, `maxim device list|show|check`, D18, the A3 deny-list guard per D20), PR 2 (the
writer and `maxim connect`), PR 2b (embody) and PR 3 (discovery). The `[reachy]` extra resolves reachy-mini 1.15
while the robot's daemon runs 1.8.3, so a fresh install fails the pinned identity check. The owner decided
(2026-12-05, Q4) to pin `[reachy]` to the daemon's minor version; it is under 50 lines and is fixed in this line.

### Line 3: the orchestrator and loop phase 2

#1883 (#1866 PR 1a; its §3 (iv) measurement passed, p50 and p95 0.000 s, n=10), then #1885 (#1839 PR B) retargeted
to main, then #1866 PR 3 (an exception row). Before them in priority: the world-integration brief and its lint for
#1858 (a gate, so an approach note and an adversarial design pass), then the #1858 fix, then #1856. Loop phase 2
(roadmap_1_3_x.md §1.3.6, B2→B4) continues and ships when ready; it does not gate this cut.

### Line 4: world clock A-pre

The stacked drafts #1872 (PR 2), #1873 (PR 3) and #1874 (PR 4) re-sync with `main` one at a time, each with a
signed merge and prepr PASS before its push. PR 5 waits for #1200. Does not gate.

### Line 5: gates, the proxy and the path to 1.4

- T1-2's evidence path (exit item 4), and the `release-1.3.6-T1-2` clause (exit item 3).
- #1609 with its probe tolerance, then #1632 (its design pass first); #1753 from #1886 (exception rows). #1811 moved
  to line 7 (Q2).
- #1762, the proxy admission note (draft #1911): docs only, so it goes ready after its v10 fold. Owner decisions
  2026-12-05:
  - decision 14 is (a): keep `http.server` and the 1.3.5 rules, plus a bounded RFC 9112 request-parsing checklist as
    a test table. An h11 option was first chosen and then dropped: h11 0.16, tested, accepts absolute-form targets,
    chunked transfer-encoding and TE+CL together, so the option's description was false;
  - decision 6: `max_concurrent: 0` is refused loudly (a format bump, for 0 only), and `max_inflight` is the cap key;
  - PR 1's connection cap, read timeout and n_ctx bound stay under 12(a): a local full suite, and no early public
    draft.
- #1781 (decided) and the filed #1879 and #1880.
- After #1901 merges: re-measure streaming time to first token. **Done 2026-12-06** on the direct port through
  LeaderProxy, not the tunnel (owner's choice): streamed p50 0.150 s, was about 7 s; leader at `b2a880fe`, harness on
  another machine, c=1, 13 requests. The record is #1933. The tunnel path was not measured and is optional; this
  number is not a tunnel-path claim.
- After #1904 merges and deploys: the operator confirms the tunnel auto-spawn starts the tunnel. **Done 2026-12-05:**
  with another tunnel's token-run cloudflared on the leader and the leader's tunnel down (530), the leader spawned
  its own (the process's parent was the leader's `maxim`), and the hostname answered 401 without a key. Recorded on
  #1899. The `MAXIM_LOG_FILE` JSONL cannot show this decision (it keeps a record's `event` and `data`, not plain
  message text); the process tree is the evidence.
- B0b and the T1-16 63d re-run belong to this line (owner, 2026-12-05): B0b is built now, and 63d runs in a rig window
  the owner grants soon after B0b merges. Nothing runs on the rig without the owner. B0b's approach note is #1919;
  the owner made AT1–AT6 all strict (a), 2026-12-06.
- #1609's wedge rule is a progress age of 120 s (owner, 2026-12-06); the full fix is #1888.
- The leader's untracked 63c data: this line writes a verify-then-remove command, and the owner runs it on the leader.

### Line 6: Maxim-web

The grounding-claims correction now; a site PR template line, "engine companion merged: #___" (the merge order slipped
at 1.3.3 and 1.3.5); and the 1.3.6 refresh at the release. The T1-2 evidence line on the site says what exit item 3
says: 1.3.6 ships T1-2 STALE under the standing patch rule (§Later decisions (2026-12-10)).

### Line 7: the working-directory and file-write boundary (new, Q2)

#1342 (`maxim.run()` can write anywhere under the working directory, and prefetch reads it outside the tool registry),
#1825 (response and whisper config read from the launch directory) and #1811 (the mode filesystem policy is never
wired). All three are exception rows and gate the cut. #1811 needs its approach note first (a gate, so an adversarial
design pass); #1342's fix lands on that wiring; #1825 is a known-cause fix that can go first.

### Carried from 1.3.5, without a line yet

| Item | Issues | Note |
|---|---|---|
| Plan approval, embedder surface | #1734 | moved from 1.3.5 line 1 (owner, 2026-12-03) |
| One frame pairing for the prompt budgeter | #1733 | moved from 1.3.5 line 1; shares a cause with #1753, so it may fold there |
| Admission resets a client ~31 s after held clients drop | #1891 | needs a repro; sits under #1762 |
| Relay batching | #1890 | the same defect as #1898; close it citing #1901's merge commit when #1901 lands |
| Push-run lint cost | #1895 | the root cause behind #1896's timeout raise |
| Failure-mode pain has no onset latch | #1802 | 1.3.5 line 5 (D19); Overdrive's heat stage hits it |
| `--sandbox docker` that fails runs unsandboxed | #1596 | 1.3.5 line 5 |
| 1.3.5 line 6 items 5, 8 and 9 | #1763, #1737, #1766, #1627, #1613, #1498 | item 5's note passed review |
| Lift nothing: the opentelemetry exclusion | #1909 | `!=1.46.0` is an exclusion, not a cap; nothing to lift |

### Not in 1.3.6

| Item | Why |
|---|---|
| The #1806 robot check (T0–T5), #1707, #1708 and any motion run | the robot is broken until the motor is replaced |
| silent-wrong-1788 | rides A-post with B2 (#1150), per its exception |
| A T1-2 re-fire | B4's dose-response design (L8); 1.4.0 waits for it, not 1.3.6 |

## Release notes: name every new warning (Overdrive's ask)

A fix that ships as a `DeprecationWarning` (or any new warning) is a break for a downstream that runs with warnings as
errors: its strict xfail goes red instead of XPASS, and its suite fails on an import or call that worked before.
The owner adopted this rule and backlog row M105 on 2026-12-05 (Q7). For 1.3.6 and after:

- A `src/` change that adds a warning (`warnings.warn`, a new `DeprecationWarning`, `FutureWarning` or
  `UserWarning` category at a public surface) carries a `changelog.d/<slug>.deprecated.md` fragment, or a
  `changed`/`fixed` fragment whose body names the warning, its category, what triggers it and what to do instead.
- The release notes get a **"New warnings"** section listing each one by category, trigger and replacement, with a
  one-line note that strict-warning downstreams will see it. If there are none, the section says so.
- For 1.3.6 the release session also lists 1.3.5's CostTracker warning (#1769) there, since 1.3.5's notes did not.

Nothing checks this yet. Backlog row **M105** ([outstanding.md](outstanding.md) §Mechanization backlog) is the
check: `changelog_fragments.py check` fails a diff that adds a warning emission under `src/` without a fragment that
names it.

## Merge order

1. **Behaviour and security fixes first**, ordered by `scripts/pr_overlap.py` and each passing `pr_merge_readiness`.
   PRs that edit the same file merge back to back, so a second rebase is not paid twice.
2. **Docs PRs** (#1815, #1911, line 5's T1-2 evidence path and this plan) whenever they are green; they touch no `src/`.
3. **The stacked lines** (world clock #1872→#1873→#1874; orchestrator #1883→#1885): one at a time, each re-synced
   after the one below it merges.
4. **Shared pins.** When two PRs change the same `function_length_baseline.json` entry or coverage floor, the one
   that lands second merges `main` and re-measures on the merged tree; it never takes either side's number. Today:
   #1901 sets the `_proxy_request` length pin to 242 and #1904 the `maxim/tunnel` coverage floor to 79.7. Both
   merged, and both pins held through every merge to 2026-12-06.
5. **Backlog row numbers.** A PR that adds a row to [outstanding.md](outstanding.md) §Mechanization backlog takes
   the next free number on `main` when it merges, not when it branched. On 2026-12-06 three PRs (#1924, #1926 and
   this plan) each took M104 from their own base. #1926 kept M104, this plan took M105, and #1924 renumbers on its
   catch-up.

## Owner decisions (asked together, all answered 2026-12-05)

- **Q1. T1-2 at 1.3.6. Answered 2026-12-05 ("record as written"):** 1.3.6 takes `release-1.3.6-T1-2`, the last
  clause the 2026-10-18 amendment allows. Line 5 writes T1-2's evidence plan to B4 (B2, B3, B4, stamped under M1),
  so neither a 1.3.7 nor 1.4.0 has an exception route. No T1-2 rig run is planned before 1.3.6. B4's outcomes are
  declared strict in advance: NOT_ISOLATED drops the claim; NO_HEADROOM or INCOMPLETE means 1.4.0 waits for a
  re-run. The path goes in [baseline_floors.md](baseline_floors.md) §Stages (line 5's PR).
- **Q2. Owners for the unowned exception rows. Answered 2026-12-05:** #1342, #1825 and #1811 to a new line 7;
  #1632 to line 5 after #1609; #1729 to line 1 after #1912; #1867 to line 3 with option 1 (§The ten exceptions).
- **Q3. security-1806. Answered 2026-12-05:** the row closes when PR 2 merges.
- **Q4. The reachy-mini extra. Answered 2026-12-05:** pin `[reachy]` to the daemon's minor version.
- **Q5. #1913. Answered 2026-12-05:** option (b), an explicit `base_url`.
- **Q6. #1762 decision 14. Answered 2026-12-05:** (a), keep `http.server` with a bounded RFC 9112 parsing
  checklist as a test table (re-decided the same day; h11 was dropped, line 5 above).
- **Q7. M105. Answered 2026-12-05:** adopted, the warning rule for the release notes and the backlog row.
- Also owed outside this repo: O141 (Overdrive OD-I1) and the pulse v0.4.5 tag.

### Later decisions (2026-12-06)

- **#1729 rate cap:** once a minute's cap is spent, an operator's typed "yes" to a voice action is still refused
  (the strict default; line 1).
- **B0b AT1–AT6:** all strict (a) (line 5; recorded in #1919).
- **#1609 wedge rule:** a progress age of 120 s (line 5; #1888).
- **#1753:** keep `|` on the request's blank lines, and the `SELF_HEADED_SECTIONS` allowlist stands (line 5;
  #1925).
- **Committed data that names the owner's machines:** stays as it is, under the 2026-10-09 #1166 decision (scrubbing
  it would retire the campaigns it belongs to). The host stamp has recorded only the short name since #1166. The
  tunnel hostname in a `router.py` docstring and two test fixtures becomes a placeholder in #1932.

### Later decisions (2026-12-07)

- **security-1632 renewed to 1.3.7.** Its design pass converged on 2026-12-07, but the build order (#1932, then a
  prerequisite fix, then #1632 PR 1 and PR 2) cannot land by the 18 December cut. The committed exception is
  `security-1632` in [silent_wrong_exceptions.json](silent_wrong_exceptions.json) (line 5). The other line-5 rows
  need no renewal if their PRs merge before the cut: security-1609 with #1888, security-1753 with #1925.

### Later decisions (2026-12-09)

- **Line 7's three rows renewed to 1.3.7:** silent-wrong-1811, security-1342 and security-1825. Line 7 had no
  session before the cut. The committed renewals are in [silent_wrong_exceptions.json](silent_wrong_exceptions.json).
- **Repaid:** security-1609 (#1888) and security-1753 (#1925); their rows are removed from the JSON. silent-wrong-1866
  and silent-wrong-1867 were removed by #1940 itself.
- **security-1729 split (owner, option A):** #1936 fixed the defect the row named, so the row is repaid and #1729 is
  closed. Its PR 2 (voice-origin text unlabelled on five render paths) is a different class and is now #1943, with a
  committed exception `security-1943` to the 1.3.7 cut (Deferred because: design-pass). Line 1 writes its approach note.
  **Repaid** by #1943 PR A (#1952) and PR B (branch `fix/1943-voice-labels-pr-b`), which removes the row.

### Later decisions (2026-12-10)

These follow a five-lens review of the path to 1.4.0 (read-only, on `main` e2719bc1c). It found that after this cut
no release could ship until B4 resolves T1-2, and that the decomposition and gate items had no owner.

- **A standing T1-2 rule for patches, in place of per-patch clauses (owner: "the wider rule").** Until 1.4.0, a 1.3.x
  patch that moves no ledger row and makes no new behavioural claim may ship with T1-2 STALE, provided the README,
  the site and the release notes all show T1-2 as STALE. 1.4.0 takes no exception (unchanged: B4 resolves T1-2). The
  rule is committed once to `docs/experiments/evidence_exceptions.json` with the cut prep, and it supersedes D14's
  "1.3.6 takes the last clause". The strict alternative, security and silent-wrong fixes only, was offered first and
  declined. Planned cadence: 1.3.7 mid-January, 1.3.8 mid-February, 1.3.9 mid-March, 1.4.0 April; the 1.3.7 plan,
  written after this cut, sets each one's scope.
  *Implementation note (cut prep, 2026-12-16):* the evidence gate (`scripts/lint_evidence_gate.py::release_exception_problem`)
  holds one row, one status and one release per `kind: "release"` clause, so the rule cannot be "committed once" as
  one clause without a gate change. It is recorded as exit item 3 states it: one clause per patch
  (`release-1.3.6-T1-2` first), each citing this rule, with no per-patch owner decision; each release session checks
  the rule's conditions and commits the clause. This departs from the wording "in place of per-patch clauses"; the
  owner confirmed it on 2026-12-16 ("per-patch is fine"). A single standing clause (a gate change, M25's form) is for the
  1.3.7 plan to weigh.
- **A B4 headroom read now (line 5),** before B2 and B3 are built: planning, not evidence. It is never pooled and
  never moves a row; its only output is the model B4 uses.
- **Owners:** line 3 takes the 1.4.0 release gate and the decomposition (`start_simulation_mode` to at most 1,000
  lines, #1150, the D10 record) after #1858 PR B. Line 7 gets a session after this cut. #1632 and #1762 PRs 1–5 are
  1.4.0 critical path, since B4's rig hold depends on them.
- **Housekeeping done the same day:** milestones `1.3.6`, `1.3.7` and `1.4.0` exist (exception issues on `1.3.7`,
  open gate items on `1.4.0`); the shipped `1.3.5` milestone is closed and its other open issues are unscheduled;
  27 clean, merged worktrees were removed.
- **Merge order item 5, addendum:** #1919 took M107 at its catch-up (M104 to M106 were taken on `main`).

## Housekeeping with the release

- a `1.3.6` milestone on every issue in the exception table and the lines;
- `docs/plans/README.md` and `docs/index.md` point at this plan;
- remove clean, merged worktrees (look at the dirty ones first);
- CLAUDE.md's test count.
