# 1.3.6: the owed fixes, the last T1-2 clause, and the lines that carry

**Status:** proposed 2026-12-05, the day 1.3.5 shipped, by the 1.3.6 merge-train session. The owner answered Q1 and
Q6 the same day (relayed by the line 5 session; Q6 re-decided the same day), and Q3, Q4, Q5 and Q7 directly; the rest are listed together under §Owner decisions owed. Numbers were read on `origin/main`
bafb8e46 and from `gh` on 2026-12-05. Re-check any number before citing it later.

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

1.3.6 is ready to cut when all of these hold:

1. **The ten exceptions due at this cut are repaid.** For each row of the table below, either the fix has merged and
   the issue is closed by its own `Closes #N`, or the owner has committed a renewal to `silent_wrong_exceptions.json`
   on `main` before the bump PR, naming the release it moves to. The strict option, and this plan's recommendation,
   is the fix. A renewal is an owner exception, not a default.
2. **#1912 is fixed**, or a committed owner exception covers it from 2026-12-12.
3. **`release-1.3.6-T1-2` is on `main` before the bump PR**, in `docs/experiments/evidence_exceptions.json`, in the
   `release-1.3.5-T1-2` form. At the bump commit someone re-checks by hand with `scripts/_ledger.py` that T1-2 is the
   only STALE or BROKEN row (M25 is still unbuilt). The clause's `reason` says it is the last per-patch clause.
4. **T1-2's evidence path is written down** (line 5): which run resolves T1-2 before 1.4.0, under the weak-evidence
   rule, and what the release after 1.3.6 does if B4 has not run by then. This is a plan, not a run; a run on the rig
   needs the owner first.
5. **The nightly on the merge commit is green** (`check_nightlies.py --at <sha>`, checked by `release.yml`).
6. **M97:** Overdrive's weekly drift job (`drift.yml`, Mondays 06:17 UTC) has been read, and a red run is named in the
   release check.
7. **The release notes name every new warning** (§Release notes).
8. **AvServ:** if any PR in 1.3.6 touches `maxim.advisor` or the §18 surface, AvServ is told whether §18 changed (the
   owner relays), as for 1.3.5.

**Only some of this is checked by a tool.** `changelog_fragments.py check` covers the fragments and the bump section,
the evidence gate covers the T1-2 clause's shape, and `check_nightlies.py` covers the nightly. Items 1, 2, 4, 6, 7
and 8 are the release session's checklist. Item 7 gets backlog row M104 (§Release notes).

Lines 3 (loop phase 2 and the orchestrator), 4 (world clock A-pre), 6 (Maxim-web) and whatever is unfinished in line 2
do not gate the cut, except where an exception row below depends on them. Whatever has merged ships.

### The ten exceptions due at the 1.3.6 cut

| Exception | Issue | What repays it | Line | Needs first |
|---|---|---|---|---|
| silent-wrong-1866 | #1866 | #1866 PR 3 (lease restore), after PR 1a (#1883) and PR 1b | 3 (orchestrator) | #1883 merges; PR 3 follows [lease_restore_live_aut_approach.md](lease_restore_live_aut_approach.md) |
| silent-wrong-1811 | #1811 | the mode filesystem policy wired into the file tools | 5 | its approach note (decided 2026-12-01: wire it) |
| silent-wrong-1867 | #1867 | the option the owner picks in the issue | unowned | **owner picks the option** |
| security-1342 | #1342 | 1.3.5 line 5's stray-writes group: `maxim.run()` limited, prefetch through the tool registry | unowned | none (known cause) |
| security-1609 | #1609 | `--interrupt_requests False` together with the 2026-11-09 probe tolerance (conditions 1–7); draft #1888 is flag-only and must not merge alone | 5 | the tolerance build |
| security-1632 | #1632 | the leader's server holds the mesh key (1.3.5 line 6 item 4, with #1633 and #1478 after it) | unowned | its design pass |
| security-1729 | #1729 | the voice-turn gate ([voice_turn_gate_1519_approach.md](voice_turn_gate_1519_approach.md)) | unowned | its approach note's review; >80 `src/` lines |
| security-1753 | #1753 | one prompt-line grammar, from draft #1886's note v2 (G1–G5) | 5 | #1886 to the owner |
| security-1806 | #1806 | PR 1d and PR 2 of the device-registry ladder (Q3); 2b and 3 follow as features | 2 | none for 1d; the robot check after repair is not on this path |
| security-1825 | #1825 | response and whisper config move to the data home | unowned | none (the decision it waited on is taken) |

Four rows have no session: #1867, #1342, #1632 and #1729. §Owner decisions owed asks who takes them. #1342 and #1825
are known-cause fixes and could go to line 1 after #1912; #1632 sits next to line 5's proxy work.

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
- **#1908** (docs): the two OpenAI-SDK transports #1902's cancel stream does not cover.
- **The #1902 deadline backend** for the strict "any" `_proxyless_client` and `_proxy_mounts` transports.
- **#1913** (`OPENAI_BASE_URL` used unvalidated): option (b), an explicit `base_url` (owner decision
  2026-12-05, Q5).
- **The peer.yml-export warning:** an approach note first, because `_leader_auth` reads the env var.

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
- #1609 with its probe tolerance; #1753 from #1886; #1811's approach note and wiring (exception rows).
- #1762, the proxy admission note (draft #1911): docs only, so it goes ready after its v10 fold. Owner decisions
  2026-12-05:
  - decision 14 is (a): keep `http.server` and the 1.3.5 rules, plus a bounded RFC 9112 request-parsing checklist as
    a test table. An h11 option was first chosen and then dropped: h11 0.16, tested, accepts absolute-form targets,
    chunked transfer-encoding and TE+CL together, so the option's description was false;
  - decision 6: `max_concurrent: 0` is refused loudly (a format bump, for 0 only), and `max_inflight` is the cap key;
  - PR 1's connection cap, read timeout and n_ctx bound stay under 12(a): a local full suite, and no early public
    draft.
- #1781 (decided) and the filed #1879 and #1880.
- After #1901 merges: re-measure streaming time to first token through the tunnel. Earlier proxied numbers came in
  16 KB bursts and are not comparable.
- After #1904 merges and deploys: the operator runs `maxim peer update && maxim peer restart` on the leader and
  confirms the tunnel auto-spawn starts the tunnel.
- B0b and the T1-16 63d re-run belong to this line (owner, 2026-12-05): B0b is built now, and 63d runs in a rig window
  the owner grants soon after B0b merges. Nothing runs on the rig without the owner.
- The leader's untracked 63c data: this line writes a verify-then-remove command, and the owner runs it on the leader.

### Line 6: Maxim-web

The grounding-claims correction now; a site PR template line, "engine companion merged: #___" (the merge order slipped
at 1.3.3 and 1.3.5); and the 1.3.6 refresh at the release. The T1-2 evidence line on the site says what exit item 3
says: 1.3.6 ships T1-2 STALE under the last per-patch clause.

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
The owner adopted this rule and backlog row M104 on 2026-12-05 (Q7). For 1.3.6 and after:

- A `src/` change that adds a warning (`warnings.warn`, a new `DeprecationWarning`, `FutureWarning` or
  `UserWarning` category at a public surface) carries a `changelog.d/<slug>.deprecated.md` fragment, or a
  `changed`/`fixed` fragment whose body names the warning, its category, what triggers it and what to do instead.
- The release notes get a **"New warnings"** section listing each one by category, trigger and replacement, with a
  one-line note that strict-warning downstreams will see it. If there are none, the section says so.
- For 1.3.6 the release session also lists 1.3.5's CostTracker warning (#1769) there, since 1.3.5's notes did not.

Nothing checks this yet. Backlog row **M104** ([outstanding.md](outstanding.md) §Mechanization backlog) is the
check: `changelog_fragments.py check` fails a diff that adds a warning emission under `src/` without a fragment that
names it.

## Merge order

1. **Behaviour and security fixes first**, ordered by `scripts/pr_overlap.py` and each passing `pr_merge_readiness`.
   PRs that edit the same file merge back to back, so a second rebase is not paid twice.
2. **Docs PRs** (#1815, #1908, #1911 and this plan) whenever they are green; they touch no `src/`.
3. **The stacked lines** (world clock #1872→#1873→#1874; orchestrator #1883→#1885): one at a time, each re-synced
   after the one below it merges.
4. **Shared pins.** When two PRs change the same `function_length_baseline.json` entry or coverage floor, the one
   that lands second merges `main` and re-measures on the merged tree; it never takes either side's number. Today:
   #1901 sets the `_proxy_request` length pin to 242 and #1904 the `maxim/tunnel` coverage floor to 79.7.

## Owner decisions owed (asked together)

- **Q1. T1-2 at 1.3.6. Answered 2026-12-05 ("record as written"):** 1.3.6 takes `release-1.3.6-T1-2`, the last
  clause the 2026-10-18 amendment allows. Line 5 writes T1-2's evidence plan to B4 (B2, B3, B4, stamped under M1),
  so neither a 1.3.7 nor 1.4.0 has an exception route. No T1-2 rig run is planned before 1.3.6. B4's outcomes are
  declared strict in advance: NOT_ISOLATED drops the claim; NO_HEADROOM or INCOMPLETE means 1.4.0 waits for a
  re-run. The path goes in [baseline_floors.md](baseline_floors.md) §Stages (line 5's PR).
- **Q2. Owners for the four unowned exception rows:** #1867 (and its option), #1342, #1632, #1729.
- **Q3. security-1806. Answered 2026-12-05:** the row closes when PR 2 merges.
- **Q4. The reachy-mini extra. Answered 2026-12-05:** pin `[reachy]` to the daemon's minor version.
- **Q5. #1913. Answered 2026-12-05:** option (b), an explicit `base_url`.
- **Q6. #1762 decision 14. Answered 2026-12-05:** (a), keep `http.server` with a bounded RFC 9112 parsing
  checklist as a test table (re-decided the same day; h11 was dropped, line 5 above).
- **Q7. M104. Answered 2026-12-05:** adopted, the warning rule for the release notes and the backlog row.
- Also owed outside this repo: O141 (Overdrive OD-I1) and the pulse v0.4.5 tag.

## Housekeeping with the release

- a `1.3.6` milestone on every issue in the exception table and the lines;
- `docs/plans/README.md` and `docs/index.md` point at this plan;
- remove clean, merged worktrees (look at the dirty ones first);
- CLAUDE.md's test count.
