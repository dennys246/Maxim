# Approach note: release-gate rule 7 on a branch's own commits

Status: v7 (final for review). The history of the design:
- **v1 → v4:** design rounds 1 and 2 folded in (§2, §3).
- **v5/v6:** at the owner's direction (2026-12-12), `diff_base` and `_lint_git.base_ref` were bound to main's
  first-parent chain, and rule 8 was made to compare every merge-base.
- **Delta round 3:** in the two-merge-base window that base is not stricter than git's merge-base, only
  incomparable; each base sees one side.
- **The audit:** that window cannot gate a merge. main's required status checks are `strict` (§3d).
- **Owner decision 2026-12-12:** back the base changes out; keep the rule-7 fix, `is_ancestor` failing closed, the
  `accepted_new_debt` duplicate refusal and the message wording. A delta round on exactly the back-out is owed.

- Round 1 of the adversarial design pass ran on v1 and returned BUILD-WITH-FIXES:
  - F1 (DO-NOT-BUILD as written): the "landed" predicate is wrong when there are two merge-bases.
  - F2, F3: SHOULD-FIX.
  - F4, F5: NITs.

  All five are folded in here, at §2, §3 and §4. A delta-scoped round on §2–§4 is owed before the build.
- This is a GATE change (CLAUDE.md, "Faster without lowering the bar" (1)).
- Owner decision 2026-12-12, relayed by maxim-69: take the root fix to `scripts/lint_release_gates.py` rule 7. #1964
  is not pushed past it, and the D8 retirement waits behind it too.
- Written 2026-12-12 by maxim-71 (a4).

## 1. The problem

Rule 7 (`history_problems` → `compare_views`) walks every first-parent commit of HEAD that touched
`scripts/release_gates.json`. For each one, its `retired` and `accepted_new_debt` lists must be an exact prefix of
the working tree's lists (`_lint_allowance.append_only_problem`).

Take two PRs that each append a `retired` record, and suppose one of them takes a catch-up merge after the other
lands. Then no order of the merged list passes every run:

| Who walks | First-parent commits it sees | Order it needs |
|---|---|---|
| Local run / prepr on the branch | the branch's own commit (`[…, mine]`) **and** main's commits up to the old fork point | `[…, mine, theirs]` |
| CI `pull_request` (HEAD = the merge ref, first parent = main) | main's commits, including `[…, theirs]` | `[…, theirs, mine]` |
| main after the merge commit | main's commits only | `[…, theirs, mine]` |

The only order main can accept therefore fails locally for good, and prepr can never PASS. This was observed on
#1964 at e1c194b7b (2026-12-12): prepr failed 35/36, on this rule only. The same failure hits the D8 retirement as
soon as #1964 lands, and every later pair of retirements or accepted debts after that.

## 2. The rule

The invariant: **every version of the gate file that main held on its first-parent chain, and that HEAD contains,
is an exact prefix of HEAD's lists.** Main enforces that its own first-parent versions form a prefix chain, so the
newest such version is the binding one.

**Main's chain.** `M` is the set of commits on the first-parent chain of `origin/main`, unioned with `main`'s, for
whichever refs resolve (`git rev-list --first-parent <ref>`). If neither resolves, it raises `GitUnavailable`, as
today: exit 2 in CI, an INFO skip locally.

**Landed walked commits** are walked commits in `M`. They keep today's check: an **exact prefix**.

**Branch-own walked commits** are every other walked commit. These are the branch's own commits, plus commits of
another merged branch if they sit on HEAD's first-parent chain. For them, every record in the old list must still
be in HEAD's list, **equal as a parsed record**, and in the **same relative order**. The match is greedy and keeps
order, never a set-membership test, so a duplicated record must appear twice (F3).

**The newest landed version HEAD contains (F1 + F2).** For EACH of `origin/main` and `main` that resolves, rule 7
finds its own `V` (never one `V` across the union: "newest" is undefined across two refs, and a stale local `main`
with an unlanded commit would hide a dropped record, delta SF-1) and reads the file there. Each `V` is:
- the newest commit in `M` that touched the gate file (`git log --first-parent --diff-merges=first-parent <ref> --
  <file>`);
- AND is an ancestor of HEAD.

It checks every `V` strictly. This closes both findings:
- **F2.** A catch-up merge's second parent is never walked, so v1 walked as landed only commits up to the old fork
  point. A conflict resolution that dropped or reordered main's newer record passed locally. `V` is that newer
  version, so it fails.
- **F1.** Landed classing no longer depends on a merge-base, so two merge-bases cannot make main's commits read as
  branch-own.

A commit that main holds only through a merged branch, off its first-parent chain, is not a version main
"held", so it is not binding:
- **Example:** B's commit `b1`, whose list `[…, b]` predates main's `Y`, while main merged B after Y. Main then holds
  `[…, Y, b]`.
- **v1's problem:** v1's fold, a strict check at every `merge-base --all`, would have falsely failed on `b1`.
- **Now:** `b1` is never compared strictly. If it is walked at all, it is branch-own: a subsequence, which
  `[…, Y, b, X]` satisfies.

Every other rule-7 field keeps its current check, in both classes: items, arms, functions, `debt_snapshot` and the
immutable gate fields. None of those checks depends on order.

What this protects:
- **Main's records, strictly, in every run.** HEAD's list must start with main's exact list as of `V`, the newest
  version main held that HEAD contains, and every walked commit on main's first-parent chain is checked strictly. A change can therefore never drop, edit or
  reorder a landed record, nor put one of its own records in front of one.
- **The branch's own records** (enforced locally only, as today: CI's merge ref walks main's chain and never sees
  the branch's commits, which sit on its second parent; delta N-3). A record added by an earlier branch commit cannot
  later be dropped, edited or reordered relative to the branch's other records. Main's newer records may come first, and the branch
  may add a new record of its own anywhere after main's (Executor NIT 5); the landed-prefix check pins main's part.
- **CI walks the same commits as today, under a check that is the same or stricter.** In `pull_request` and push
  runs, every walked commit but HEAD is on main's first-parent chain, so it is landed. HEAD
  compared with its own working tree is trivially clean.

## 3. Every input the rule consults, and how each could lie

| Input | How it could lie | Effect | Verdict |
|---|---|---|---|
| `origin/main` (local) | Stale: main has moved, not yet fetched | `V` is the newest version the stale ref knows. A newer main version can still reach HEAD without updating either ref (`git merge <sha>`, `FETCH_HEAD`, a sibling branch that already merged newer main), and then a local run misses it (delta N-1). CI fetches fresh and its merge ref walks it strictly. | Local only advises; CI gates. |
| `origin/main` (local) | Missing | `main`'s first-parent chain is used. With neither ref, `GitUnavailable` as today. | Fail-closed in CI. |
| `origin/main` (local) | Points at a fork or a rewritten main | Local runs only advise. CI fetches the real ref (fetch-depth 0). | Local only; CI gates. |
| `GITHUB_EVENT_NAME` | Any value | v3's rule 7 does not read it (only rule 8's `diff_base` does). | No input. |
| Local `main` ref | A developer's `main` holds unlanded commits | Those commits count as landed and get the strict check, so it never loosens; it can FALSELY fail (e.g. local `main` holds the branch's own X, then the branch merges origin/main into `[…, Y, X]`) (delta N-2). Its own `V` is checked separately (SF-1). | Fail-closed, local only. |
| Merge ref (CI `pull_request`), first parent = main's tip at event time | `origin/main` moved; there can be **two merge-bases** (F1: A contains B, and B lands between the event and the checkout) | v1 used the merge-base and could class main's commits as branch-own. v3 uses no merge-base: the merge ref's walked chain IS main's first-parent chain at event time, which is a prefix of `origin/main`'s, so every walked commit is landed. | Fixed (F1); test 3. |
| Merge-base choice | Criss-cross merges, `--all` returning several | Not consulted by rule 7 in v3. | No input. |
| Catch-up merge, second parent never walked (local) | A conflict resolution drops or reorders main's newer record Y | v1 passed this locally (CI caught it). v3 checks `V`, the newest first-parent version of main that HEAD contains (it holds Y), strictly. | Fixed (F2); test 2. |
| A branch that never merges main | — | Fork-point records are strict. Main's newer records are not on HEAD's chain; the merge ref checks them in CI. | Safe. |
| A merged second branch (A merges unlanded B) | B's commits are second-parent, not walked (as today in CI); A's merge commit is branch-own | A's later commits must keep B's records (subsequence). | Same as today for B. |
| Stacked PR (base = sibling branch S, D63) | The merge ref's first parent is S's tip; S's unlanded commits are now branch-own, where today they are strict | Looser on the stacked PR's run, but that run does not gate main: the required checks on the final PR into main do (D63), and there everything is landed. | NIT (F4); stated. |
| `merge_group` | No such trigger in `test.yml` today | Enabling a merge queue needs a decision on rule 7's base first. | NIT (F5); stated. |
| Rebase-merged push | Several commits land on main's first-parent chain at once | All are in `M`: strict. | Safe. |
| Force-pushed / rewritten main | The merge ref's walked chain is no longer on `origin/main`'s first-parent chain | Those commits would read as branch-own (subsequence, looser). Main's branch protection forbids force pushes and non-merge history rewrites (pinned ruleset + nightly drift check). | Covered by branch protection; stated. |
| Shallow clone | Missing history | Exit 2 in CI, INFO skip locally (`_git_state`), as today. | Unchanged. |
| A git error mid-rule | — | `GitUnavailable` through `_git_rule`, as today. | Unchanged. |
| Duplicate records | A subsequence matches a different copy | `retired`: the shape refuses "retired twice". `accepted_new_debt`: v1 claimed the shape refused duplicates; it does not (F3). v3 adds the same refusal (the live file has none) **and** the greedy match is correct with duplicates anyway. | Fixed (F3); test 5. |

## 3d. The two-merge-base window is closed by strict branch protection (owner decision 2026-12-12)

The two-merge-base shape (F1) arises from a stale CI merge ref: PR A contains PR B, A's merge ref was built while
main's tip was T_old, and B lands afterwards. It never gates a merge into main:
- **PR runs.** main's required status checks are `strict` (verified live, 2026-12-12). A is then not up to date, so
  it cannot merge until it catches up, and the catch-up re-runs CI on a fresh merge ref whose one merge-base is
  main's tip.
- **Pushes to main.** These use `HEAD^1` / `push_base`.

`diff_base` and `_lint_git.base_ref` therefore stay `git merge-base`. A v5/v6 change bound them to main's first-parent
chain, and it was backed out:
- on every run that gates a merge, it was a no-op;
- on stale or local runs, delta round 3 showed it was not stricter than git's merge-base, only incomparable. It
  loosened B's side of the window for an append-only allowlist (`lint_secrets`) and for a count ratchet
  (`lint_atomic_io_ratchet`).

Rule 7's first-parent `landed` predicate stays. It is right independently of this window, and the shape it guards
(`test_rule_7_on_a_merge_ref_with_two_merge_bases_stays_strict`) costs nothing.

**Regression guard for this premise:** `scripts/repo_settings_expected.json`
(`required_status_checks.strict: true`). Drift is caught by `scripts/check_repo_settings.py`'s nightly live
check only; CI runs `--static`, which does not read `strict`, so the guard is detective, with up to a day of lag.
Turning `strict` off, or adding a merge queue (`merge_group`), reopens the window; both need a decision on these bases
first.

## 4. What changes

- **`_lint_allowance.py`:** add `subsequence_problem(*, base, head, what)`, a greedy, ordered, equal-record match.
  No other caller of `append_only_problem` changes. The coverage, function-length and secrets allowlists compare
  only the merge-base with HEAD, where exact prefix is right.
- **`lint_release_gates.py`:**
  - `history_problems` computes `M` once: `rev-list --first-parent` of `origin/main` and of `main`, whichever
    resolve (neither → `GitUnavailable`).
  - It passes `landed=sha in landed_any` to `compare_views`, which picks the check for `retired` and
    `accepted_new_debt`.
  - It also finds, per resolving ref, `V` (the newest commit on that ref's first-parent chain that touched the file
    and is an ancestor of HEAD; `git log --first-parent --diff-merges=first-parent --no-patch`) and compares the file
    there strictly.
  - `_parse_gate` refuses an `accepted_new_debt` record that appears twice.
  - The rule-7 docstring, the module header's rule 7 and "Git and environment", and the stacked-PR and merge-queue
    notes are updated.
- **Tests** in `tests/unit/test_lint_release_gates.py`, in temp git repos with a `main` and a branch. A red-gate
  `xfail(strict=True)` commit of test 1 lands first.
  1. **The #1964 shape passes:**
     - the branch appends X, and main appends Y;
     - the branch merges main and orders the list `[…, Y, X]`.
  2. **Deletion probes:** each of these must still fail on that merged branch, locally:
     - dropping Y;
     - editing Y;
     - X before Y;
     - dropping X;
     - editing X;
     - reordering two branch-own records;
     - SF-1: dropping Y while a stale local `main` carries an unlanded later commit Z (`[a, Z]`). It must fail via
       origin/main's own `V`.
  3. **The F1 shape:**
     - A contains B, and the merge ref is built on main's old tip;
     - B then lands on `origin/main`, so there are two merge-bases;
     - the merge ref puts A's record before main's Y;
     - it must fail.
  4. **Landed stays strict:** with `GITHUB_EVENT_NAME=push`, a main whose history held `[A, B]` fails on `[B, A]`.
  5. **Duplicates:** base `[X, X]` against head `[X]` fails, and a doubled `accepted_new_debt` record is refused.
  6. **`accepted_new_debt`** gets the same pass and probe as test 1 and test 2.
- `test_this_checkout_passes_below_the_gate` does not change.

## 5. Not in scope

- Rule 7's subsequence check in the other append-only lints (coverage, function length, secrets). They compare
only the merge-base with HEAD, where exact prefix is right after a catch-up merge.
- Whether a branch may edit its own record before it lands. It may not, as today; a fold rewrites the record before
  the first commit.
