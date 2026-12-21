# 1.3.7: the four rows due, the advisory check, and the head of the B4 chain

**Status:** proposed 2026-12-17, the day 1.3.6 shipped, by the merge-train session. It is built on five read-only
reviews run in parallel that day: open issues, the 1.4.0 burndown, in-flight work and carryover, process and ledger
hygiene, and an adversarial reader. Numbers were read on `origin/main` 109f07901 and from `gh` on 2026-12-17.
Re-check any number before citing it later. The owner took every recommendation in §Owner decisions the same day
(2026-12-17), adding that the cut may come earlier if the gates are met.

**Revised 2026-12-18** after a different reader fact-checked the draft: Q7's model choice corrected so it does not
override the B4 preregistration; #1596 found already overdue; four hand checks from 1.3.6's cut restored to the exit
list; #1992 merged (fb34a4b0d), so the gate reads 12 of 30.

**What this plan follows.** [release_1_3_6.md](release_1_3_6.md) and its rule that a release is defined by its lines:
work takes a version number when it is ready, and only the exception rows and the items below marked **gates** hold
the cut. The cadence is the owner's (2026-12-10): 1.3.7 mid-January, 1.3.8 mid-February, 1.3.9 mid-March, 1.4.0
April. T1-2 ships STALE under the standing rule for patches (2026-12-10). 1.4.0 takes no such clause, so B4 must run
before April.

## Why 1.3.7 is shaped this way

- **Four committed exceptions fall due at this cut, and each has already been renewed once.**
  [silent_wrong_exceptions.json](silent_wrong_exceptions.json) holds security-1342, security-1632, security-1825 and
  silent-wrong/security-1811, all "by the 1.3.7 cut". #1342 was filed 2026-10-17, so a further renewal would be its
  third deferral. 1811 and 1825 were renewed because line 7 had no session before the 1.3.6 cut, and as of
  2026-12-17 it still has none. This is the most likely way 1.3.7 slips. silent-wrong-1788 (rides A-post with B2,
  #1150) and silent-wrong-1969 (rides D86's wiring, Q8) are not due here.
- **The 1.4.0 chain needs B2 started now.** The burndown reviewer's backward plan from April:
  - The confirmatory run (612 sims; 128 h of held leader on 14B, 280 h on 32B, per the B4 prereg) has to start by
    about 10 March. That date assumes the worst case, 32B: the prereg's own pilot (OB5) picks the confirmatory model.
  - So the pilot runs by late February.
  - So B2 (#1352), B3 (#1353) and the B4 prerequisites merge by about mid-February, which is 1.3.8.
  - **B2 therefore has to be merged or in review at the 1.3.7 cut.** On 2026-12-17 it had no PR, owner or
    milestone; it now has fc as owner, after S2 (Q6), and the 1.3.7 milestone. There is no slack for a NO_HEADROOM
    re-run.
- **#1632 sits on two paths.** Its exception is due here. The B4 run-evidence stamps (#1944) and #1762's rig hold
  (PR 4 and PR 5) wait on it. Without the rig hold, B4's blocks are only operator-attested, and an operator-attested
  record cannot be the sole evidence for a status change.
- **Users are not told about advisories.** Seven GHSAs are published for `pymaxim`, all fixed by 1.3.5 or earlier
  (7qh4 high; 8r36, 7xgg, rm3x, vqv5, 6q46, rjg9 medium). Nothing in Maxim tells an install that it is affected.
  #1295 (owner, 2026-12-17) adds the doctor check. The adversarial reviewer found a trap, confirmed by hand on
  2026-12-17: none of the seven is in GitHub's global advisory database, and OSV returns nothing for `pymaxim`. A
  check built on either feed, as #1295 first proposed, would report a vulnerable 1.3.1 install as clean.
- **The merge train pays a toll on almost every catch-up.** Since 2026-12-01 (counted on `origin/main` 109f07901
  from the merge commits' combined diffs and the commit subjects; 87 PRs merged in that span):
  - 31 catch-up merges needed a hand resolution of the `history` list in `function_length_baseline.json` (#1995).
  - 27 commits existed only to raise a coverage floor from a CI run (#1786).
  - Each is a signed commit, and a `CONFLICTING` PR cannot run CI. At about 0.7 extra signatures per merged PR, this
    is the cheapest throughput win available.
- **The robot is still down.** Nothing that needs the robot or a rig run can be on this exit list.

## Exit

**Target cut: Friday 2027-01-15, or earlier if every gate below is met** (owner, 2026-12-17; Q1). A session holding an exception row says by
**2026-12-31** whether its fix makes that date. A row that will not is renewed in a committed owner exception with a
written reason before the bump PR. "No session" is not a reason (Q2).

The cut gates on:

1. **The four exception rows, each repaid or renewed** with a written reason:
   - security-1825 (#1825): known cause; goes first.
   - silent-wrong/security-1811 (#1811): needs its approach note and an adversarial gate pass first.
   - security-1342 (#1342): item 2 is fixed (#1944 PR A); item 1 lands on #1811's wiring.
   - security-1632 (#1632): the prerequisite fix, then PR 1 and PR 2 (#1932 merged 2026-12-08); #1633 and #1478
     follow and do not gate. Update the row's `fixed_by` when it is repaid or renewed.
2. **#1969** (silent-wrong, filed 2026-12-13): settled by the committed exception silent-wrong-1969 (Q8), which must
   be on `main` before **2026-12-20**, when the issue passes 7 days. Its fix rides D86's wiring, by the 1.4.0 cut.
3. **#1596** (`--sandbox docker` that fails runs the sim with no sandbox; filed 2026-11-04, labelled `security` on
   2026-12-17): fixed. It is a safety check that passes bad input and is already past the 7-day limit with no
   exception, so the committed exception security-1596 goes to `main` with silent-wrong-1969, due by the 1.3.7 cut.
   The reviewer reads it as a known-cause fix (raise in place of the swallow when the backend is `docker`), so it
   should land well before the cut.
4. **#1295 piece 1** (doctor checks published advisories for the installed version), built after its approach note
   and adversarial pass. The note's first line names a data source and shows that it lists all seven GHSAs (see
   §Line 2). Pieces 2 and 3 (the upgrade manifest and `maxim doctor --upgrade`) ride along and do not gate.
5. **`release-1.3.7-T1-2`** committed in `docs/experiments/evidence_exceptions.json` before the bump. T1-2 must be shown
   STALE on README.md (linted), the site and the release notes. No ledger row moves in 1.3.7, and no new behavioural
   claim is made.
6. **Release notes name every new warning and break (M105, by hand).** From the fragments on `main`:
   - "Changed": `launch.mode` must now be an embodied mode, so an existing `robots.yaml` can fail to load.
   - "Breaking" (#1992): three `maxim.default_network` functions now take a required keyword-only `rng=`; a call
     without it raises `TypeError`.
   - "Changed" (#1992): a seeded re-run is not bit-identical to a record made before fb34a4b0d.
7. **The nightly on the merge commit is green** (`scripts/check_nightlies.py --at`).
8. **The ledger check by hand** (`_ledger.py`, until M25 is built): T1-2 is the only STALE or BROKEN row, and no row
   moved. This is the standing rule's condition for the T1-2 clause.
9. **The M97 drift read** (Overdrive's drift run) is read at the cut.
10. **The AvServ §18 notice:** if `maxim.advisor` changed since v1.3.6, AvServ gets its notice; if not, the release
    notes say so.

Not on the exit list, by design: anything needing the robot or a rig window (B4, the 63d re-run, B0b's rig half,
#1707, #1708, the #1806 robot check), B2 and B3 themselves (they gate 1.3.8, not 1.3.7), and #1762's code PRs.
A milestone does not mean a gate: #1633, #1478, #1762 and #1946 sit on the 1.3.7 milestone so they are scheduled,
and they ride.

## The lines

### Line 1: the working-directory and file-write boundary (line 7 of 1.3.6, unstarted)

#1825, #1811 and #1342, in that order. This line needs a **named session in the first week** (by 2026-12-24). That
session writes #1811's approach note and collects its owner decisions by 2026-12-31. #1825 is a known-cause fix and
can merge while the note is reviewed.

### Line 2: telling users about advisories (#1295)

- **The data source.** The approach note must pick a source that actually lists the seven GHSAs. Candidates:
  - the repo's public `security-advisories` endpoint;
  - an advisory index shipped in each wheel and refreshed at every release;
  - both, with the shipped index as the offline fallback.

  "Zero advisories found" is a gate input that can lie. An unreachable source gives an explicit "could not check"
  row, never ok.
- **What doctor also shows.** The release's own committed security exceptions, so a 1.3.7 install does not report
  "clean" while it carries acknowledged security defects.
- **Privacy** (comment on #1295, 2026-12-17):
  - an off switch in `maxim config` that also honours offline mode;
  - only the package name and version leave the machine;
  - lookups happen at most once per cache period;
  - the docs and the doctor row say that it contacts an outside service.
- **Reach, which no code can fix.** Installs older than 1.3.7 can never warn themselves. Per Q9, the README (and
  so the PyPI description from 1.3.7 on) flags at least ≤1.3.1, and the owner requests GitHub review so the GHSAs
  reach the global database.

### Line 3: the head of the B4 chain

1. **#1990 (S2) merges** and records 1323.functions-1000. `start_simulation_mode` goes from 1,340 lines to 947;
   `_run_agentic_loop_body` is 861. This unblocks B2's entry condition and B4 prerequisite 1 (the `--aut-stack` seam).
2. **#1150** (`execute_and_learn` importable without the bio modules; B2 prerequisite 2), then **B2 (#1352)**: a
   named owner and a milestone now (Q6), merged or in review by the cut.
3. **The #1944 stamps:** #1981 (B3), then #1988 (B5), then B4a, B4b and B4c after #1632 (owner D6). B0b PR 1
   (#1947) merged 2026-12-12; B0b's leader report (PR 2) is next.
4. **B4 prerequisite 6a (#1986)** and #1982 (OB17, after its ack-format fold), a plan for 6b, 7, 8 and 9, and
   **#1946** (`--resume` re-runs finished groups) fixed.
5. **The owner's runs of #1948's headroom read** (#1948 merged the docs and reducer; the runs need the leader and a
   peer harness), before the 1.3.7 cut. They are the cheapest early warning of a NO_HEADROOM outcome. Rows recorded
   before fb34a4b0d will not replay bit-identically under the same seed (#1992).

### Line 4: the gate items that ride (land in 1.3.7 if ready, else 1.3.8 or 1.3.9)

The 1.4.0 release gate read 13 of 30 items outstanding at 109f07901 (`lint_release_gates.py`, 2026-12-17), and 12
after #1992 satisfied 1305.owned-rng (fb34a4b0d). The gate refuses a
satisfy in the bump PR itself, so none of these can be left to the last day.

| Item | State |
|---|---|
| 1305.owned-rng | satisfied: #1992 merged (fb34a4b0d) |
| 1265 | fix signed locally, draft to follow |
| 1323.functions-1000 | #1990 |
| 835, 850, 965 | 850 and 965 need owner decisions (Q7) |
| 1123 (health-hint, range-text, value-default) | fc, 1.3.8 (assigned 2026-12-17) |
| 932.resume-sim | fc, 1.3.8 (assigned 2026-12-17) |
| 1288.tool_dispatch-conversation | fc, folded into #1150 |
| 1288.orch-stall-nudge | fc, 1.3.8, or 1.3.9 at the latest |
| 1288.exec_agent-speak_tools, 1288.console-talk-tools | fc, one PR after #1150 converging their shared root cause (M54) |
| 1263.teardown-finally | #1263 reopened (Q10, milestone 1.4.0); the item is neither satisfied nor retired and has no owner yet |

### Line 5: merge-train throughput and process

Ranked by slips prevented per hour of work:

1. **#1995 option A** (freeze `history` and lint its length), shipped with M93's `repaid_by` check in the same lint:
   about 30–40 lines. Needs Q5.
2. **M94**, a check that reads `silent_wrong_exceptions.json` and fails the bump when a row is due and neither repaid
   nor renewed. Today the exception rows above are checked by hand.
3. **M25**, the ledger release gate: STALE or BROKEN rows block a release unless a `release-<ver>-<row>` clause
   exists. It replaces two hand checks at every patch.
4. **#1786 option (c):** a coverage rise warns on the PR and the floor is pinned at merge. This is a gate, so it
   needs an approach note first. Also build the minimal `ci_failure_log.py` before more CI logs expire.
5. **Authenticated Docker pulls** (or a registry mirror) in the CI workflows. The release-day nightly failed its first
   attempt on Docker Hub's anonymous rate limit, and nothing stops a repeat.
6. **M43**, a pre-push secret-scan hook. Today pushes are guarded only by attention.
7. **The advisor fixtures in fresh worktrees:** `prepr.sh`, or the worktree recipe in CLAUDE.md, runs
   `scripts/fetch_advisor_fixtures.py`.

### Carried with no milestone (decide, don't drop)

These are from 1.3.5 and 1.3.6. Each gets a milestone or an explicit "not before 1.4.0" at the 1.3.7 kickoff:

- **Proposed for 1.3.7:** #1733, #1802, #1891 (only if a repro appears while #1762 is built).
- **Proposed for 1.4.0 or later:** #1734, #1895, #1763, #1737, #1766, #1627, #1613, #1498, #1954, #1980.
- **World clock A-pre PR 5:** it was planned for 1.3.6 and slipped without a note. It waits on #1200, which has no
  owner. It needs an owner or an explicit deferral.
- **#1788 / #1150 / A-post:** tied to B2 (Line 3).

### Small fixes (any session, any time)

- #1813 (the rig scripts' urllib probes honour env proxies)
- #1854 (6 order-dependent cloud-redaction tests)
- #1893 (the redaction path rule rewrites the date header)
- #1999 (`semver` ≥7.8.6 in the Minecraft bridge lock file; Dependabot alert #2, a moderate ReDoS; owner, 2026-12-18)
- #2016 (a cancel the SDK backends honour on time; 1.3.8 at the latest, not a gate; owner, 2026-12-19). Its
  typed-failures follow-up #2017 is a design pass first, then 1.3.8 or 1.3.9 (`roadmap_1_4.md`, Parallel lines).

## Owner decisions (asked together; all taken as recommended, 2026-12-17)

The owner took every recommendation below on 2026-12-17, and added to Q1 that the cut may come earlier when every
gate is met. Three answers still leave a choice open: Q3 settles the deadline, not which session; Q7 settles that
#850, #965 and OB8 are decided now, not how; Q10 reopened #1263, and every other gate item without an owner went to
fc (Line 4), but 1263.teardown-finally still has none.

**Q7 corrected 2026-12-18.** The recommendation as first written ("14B for the confirmatory run") would have let an
owner decision pick the confirmatory model before the pilot. The B4 prereg says the pre-registered pilot chooses it
(OB5), so that would have overridden a preregistration. Corrected: 14B is the planning model that B2 and B3 are built
and timed against; the confirmatory model stays OB5's pilot choice; the 10 March start assumes 32B.

| # | Question | Decision |
|---|---|---|
| Q1 | Target cut date | Fri 2027-01-15 at the latest, earlier if every gate is met; rows report by 2026-12-31 |
| Q2 | A second renewal of 1342, 1811, 1825 or 1632 | Allowed only with a written reason; "no session" does not count |
| Q3 | Who runs line 1 (the file-write boundary), and from when | A named session by 2026-12-24 |
| Q4 | #1295 scope for the cut | Piece 1 gates; pieces 2 and 3 ride |
| Q5 | #1995 option A or B | A (freeze `history`) |
| Q6 | Owner for #1150 and B2 (#1352), and milestones for #1352–#1354 and #1226 | fc, after S2 (the decomposition line) |
| Q7 | #850 (binding), #965 (wire or delete), OB8 #1226, and the model to plan against | Decide #850, #965 and OB8 now. Plan against 14B (128 h vs 280 h of held leader); the confirmatory model stays the B4 pilot's choice (OB5) |
| Q8 | #1969: fix or exception by 2026-12-20 | Fix if under 50 `src/` lines, else an exception with a date. Outcome: an exception (silent-wrong-1969, due by the 1.4.0 cut), because the D86 wiring it folds into is held for the Slice-1 merge window by a roadmap decision, so it is not a no-decision small fix |
| Q9 | Yank or flag ≤1.3.1 on PyPI; request GitHub review of the seven GHSAs | Flag in the PyPI description rather than yank; request the review |
| Q10 | Owners for 1123, 932, 1288 and 1263.teardown-finally; reopen #1263 or retire the item | Reopen #1263 |
| Q11 | Set due dates on the 1.3.7 and 1.4.0 milestones | Yes: 2027-01-15 and 2027-04-30 |

## Housekeeping with this plan

- Done 2026-12-17: the empty GitHub milestone 1.3.6 closed; the `security` label removed from #1806 (its row was
  repaid by #1930, #1931 and #1937); #1596 labelled `security`; #1596, #1969 and #1352 put on 1.3.7; #1353, #1354,
  #1226 and the reopened #1263 put on 1.4.0; milestone due dates set.
- `docs/plans/README.md`: replace the accreted "Now" paragraphs with one, and point line 6 at this plan.
- `roadmap_1_4.md`: rewrite the banner (1.3.6 shipped without loop phase 2; 1.3.7–1.3.9 are planned; 12 of 30 gate
  items outstanding after #1992).
- `docs/index.md`: line 23's "Hivemind + Oasis — NEW" overstates a PARTIAL row (T1-12), and line 105's lead-in calls
  Exp 60/61 "the 1.3 headline rows" before saying they are PARTIAL. Fix the wording in the bump PR.
- CLAUDE.md's test count ("15,427 … 2026-10-16") is still stale from 1.3.6's housekeeping list.
