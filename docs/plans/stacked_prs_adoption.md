# Adopting GitHub stacked pull requests

Status: **in force since 2026-12-23, after the §6 trial.** Owner-approved 2026-12-19; the §5 measurements
(including the classic-protection path, 2026-12-20 and 12-21), the §4 readiness change and the §6 trial are done.
The canonical rules now live in [docs/agents/ci-testing.md](../agents/ci-testing.md) §4 ("Stacked PRs"); this plan
keeps the history and the measurements, and its §3 text is the record of what was adopted.

## 1. Why

`main` requires every branch to be up to date before it merges, so merges are serial: each one costs an
"update branch" and a fresh CI run (about 40 minutes) for the next PR in line. A chain of three dependent PRs pays
that three times. GitHub's native stacked pull requests
([generally available 2026-10-06](https://blog.github.com/changelog/2026-10-06-stacked-pull-requests-generally-available/))
merge a whole chain in one action, so a chain pays it once.

Scope: stacks help only work that is already a chain (one PR built on another's branch). Independent PRs from
different lines still merge one at a time. GitHub's merge queue, which would batch those, is documented (checked
2026-12-19, [docs](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/merging-a-pull-request-with-a-merge-queue))
for public repositories owned by an organization and for organization repositories on Enterprise Cloud; this
repository belongs to a personal account. Moving it to an organization would be an owner decision, out of scope here.

## 2. What was measured (2026-12-19)

Two throwaway repositories, with three-PR stacks, merge commits only, and every commit signed by GitHub unless a
test planted an unsigned one. The first was private and could carry no branch rules; the second was public, with a
ruleset modelled on `main`'s protection here (required check with strict up to date, merge commits only, code
scanning through CodeQL default setup as here, no bypass) plus a signed-commits rule that `main` does not have:
`main` enforces no signatures at GitHub's level, so signing here is a project convention.

| Action | Result |
|---|---|
| Merge the whole stack (merge the top PR) | One atomic action, one signed merge commit per PR. **Every original commit stays an ancestor of `main`**, including merge-from-`main` commits inside the branches. |
| A red required check, an unsigned commit (scratch-only rule), a branch behind `main`, or a code-scanning alert on any one layer | **The whole-stack merge is refused**, atomically, with the rule's own message ("Required status check \"ci\" is failing.", "Commits must have verified signatures.", "Required status check \"ci\" is expected.", "CodeQL has detected 1 security relevant alert…"). `main`'s rules apply to every layer, including PRs whose base is another stack branch, and CodeQL analyses every layer. |
| Merge only the bottom PR of a linked stack | **Allowed, even while an upper layer is red.** GitHub then rebases every PR above it: new signed SHAs, merge commits inside the branches dropped. This happens even on a linear stack with `main` unchanged. |
| Unlink (`gh stack unstack <stack>`, which is `POST /repos/{owner}/{repo}/stacks/{n}/unstack`), then merge the bottom PR | **The upper PRs keep their SHAs.** They are not retargeted: the next PR keeps the merged branch as its base until `gh pr edit <n> --base main`. Deleting the merged branch first **closes** the PR above it. REST update-branch works again once a stack is unlinked. |
| Bring a linked stack up to date | REST "update branch" (`gh pr update-branch`) is refused for a stacked PR. GraphQL `updatePullRequestBranch(updateMethod: MERGE)` works and makes merge commits signed by GitHub (the same signer as today's update-branch, so no local signing window). It does **not** carry up: each layer is updated in turn, bottom to top, and each merges its own base branch. Until every layer is updated the stack merge is refused ("Stack needs to be rebased: PR #… is not a linear descendant of PR #…'s branch"). |
| Up to date | `strict` applies to every layer against `main`. An upper layer's `mergeStateStatus` is not reliable (it briefly read CLEAN while behind); the compare API's `behind_by` is. |
| Merge a linked PR with `gh pr merge` or the REST merge endpoint | Refused; a stacked PR merges through `PUT /repos/{owner}/{repo}/pulls/{n}/merge-async`, whose outcome the gh-stack client reads from `GET …/pulls/{n}/merge-async/{id}` (undocumented). Under classic protection that GET returned 404, and "enqueued" was returned for stacks that then never merged (§5): confirm a merge by ancestry, never by the response. |
| CI | Runs on every PR's own head, and re-runs after an automatic rebase or a merge-update. |

**Classic protection, measured separately:** this repository enforces its required checks, `strict` and admin
enforcement through classic branch protection, not a ruleset, and the tests above used a ruleset. §5 records the
red-upper-layer and behind-`main` cases re-run on the public scratch repository under classic protection.

## 3. The rules

Canonical text since 2026-12-23: [docs/agents/ci-testing.md](../agents/ci-testing.md) §4 ("Stacked PRs"). The rules
below are kept as adopted; if the two differ, ci-testing.md wins.

0. **Chains stay unlinked unless the owner says to link one.** An unlinked chain follows today's flow. A linked
   stack takes one slot in the merge train and is named NEXT as a whole. The coordinator links a stack (with
   `gh stack link <PR numbers>`, bottom first) only when every PR in it is ready to merge together, and unlinks it
   (`gh stack unstack <stack>`) before any PR in it merges alone. After a lone merge, the next PR is retargeted with
   `gh pr edit <n> --base main` before the merged branch is deleted; deleting it first closes that PR.
1. **A linked stack merges whole.** It merges by merging its top PR, and never by merging a lower PR: GitHub merges
   a lower PR of a linked stack on its own even while a layer above is red, and then rewrites every PR above it. For a red gate cited in `scripts/release_gates.json`,
   `scripts/lint_release_gates.py::red_gate_problems` then fails the rewritten PR's own CI, because the cited commit
   is no longer an ancestor of its head, and a red required check on any layer stops the stack merge (§2 under a
   ruleset, §5 under classic protection). Every
   other cited SHA goes stale with no check at
   all: the head a review round read, a provenance `git_hash`, a commit named in a doc or handoff. If a red gate's
   commit is ever rewritten, the gate item is re-earned (a new red run on the new commit), never re-pointed.
2. **Update a stack by merging, never by rebasing.** Catch up with the GraphQL merge-update, one layer at a time from
   the bottom up (it does not carry up by itself), never `gh stack rebase` or `gh stack sync`, which rebase and
   force-push. Signed commits and no force-push stay the rule.
3. **Every PR in a stack is reviewed and checked on its own.** Each gets its own review round and its own
   `prepr: PASS` (M66). Its CI runs on its own head, but the diff-scoped lints and the coverage ratchet judge the
   cumulative diff from `main` (test.yml's D63 comment), so a red result on an upper PR may come from a lower one.
4. **A fold to a lower PR is carried up, bottom to top.** The fold gets its delta-scoped round, then a merge-update
   carries it into every PR above, and each of them gets a fresh green CI on its new head. A stack whose lower PR
   took a fold goes back to draft until §4's verdict for every PR on the new heads has no finding but
   `merge-state-draft`; then its PRs are marked ready. A finished lower PR is never
   held back for the stack: unlink it (rule 0) and merge it alone.
5. **The readiness verdict covers the whole stack.** `scripts/pr_merge_readiness.py` on the top PR prints every PR
   from the bottom up, judges each one, and reports READY only if every one is READY (§4). Before clicking merge on
   a stack, the owner confirms that printed list: one click merges every PR on it.
6. **Private work never joins a stack.** An unpublished security fix or blind-firewalled experiment data stays out
   of stacks (ci-testing.md §1, the M64 exception), and a public stack never sits on top of a private branch.

The private-name scan, signing windows, the review-round rules and "the owner merges every PR" do not change.

## 4. Tooling change (its own reviewed PR, before first use)

A defect found while writing this plan was fixed first, in its own PR (#2015): `_branch_rules` asked for
`repos/{slug}/rules/branch/{base}`, which returns 404 (the endpoint is `rules/branches/{base}`), so it always fell
back to every active ruleset, branch or tag, whatever it targets, and reported, for example, the ledger branch's
signed-commits rule as gating `main`. #2015 also reads the classic branch protection's required contexts.

Then `scripts/pr_merge_readiness.py` learns stacks. The design, its adversarial pass and the three owner decisions
are in [stacked_prs_readiness_approach.md](stacked_prs_readiness_approach.md); in short:
- detect a stack from the PR object's `stack` field, which GitHub omits on an unstacked PR, so "not stacked" also
  needs the open-stacks listing to name no stack holding the PR (that listing is what catches a bottom PR);
- READY only for the TOP open member, judging every open member bottom-up (`stack-not-top` otherwise); a merged,
  closed or fork member, or a stack whose base is not the default branch, is BLOCKING;
- judge each member's checks on its own head, but read the branch rules, the required contexts, the suite-of-record
  pin, the code-scanning rule and `strict` for `main`, the stack's final base, never the member's `baseRefName`
  (for an upper PR that is the lower PR's unprotected branch, whose pin file the lower PR can edit);
- require `main`'s tip to be an ancestor of every head, and each lower head of the head above it (compare API,
  judged on `behind_by`, since `diverged` is the normal behind case; never an upper layer's `mergeStateStatus`):
  behind is BLOCKING `stack-behind` / `stack-not-carried-up`, naming the merge-update layer by layer from the bottom;
  a read that cannot settle it, or a stack that moves during the read, is UNSETTLED;
- refuse READY if a member's head moved since the `Reviewed-head:` line in its body, unless every commit after it is
  a verified two-parent merge whose tree equals git's own clean merge (computed in an isolated repo with no
  attributes, merge drivers or user config); carry-ups pass, hand-written commits need a new round;
- on every PR, stacked or not: a non-default base is BLOCKING (`base-not-default` on an unstacked PR: retarget
  first; `stack-base-not-default` for a stack, judged on the stack's base), and so is any unsigned commit;
- print the stack bottom-up and name `merge-async` on the top PR as the merge path.

Tests in `tests/unit/test_pr_merge_readiness.py` cover each of these, including a stack whose middle PR is red, a
stack missing a check on one head, an upper PR whose base branch has no rules, a stack behind `main`, a lower head
that moved after the upper PR's CI ran, and a PR outside any stack (verdict unchanged apart from the two
every-PR rules above).

`scripts/pr_overlap.py` lists a stacked PR under the bottom PR of its chain as "stacked on #N", and a chain that
reaches no open PR based on `main` as unrooted, with the branch where it broke. It leaves stacked PRs out of its
pairwise landing simulation, because their diff against `main` includes the layers below, so an overlap between a
`main`-based PR and an upper layer is not seen. It reads the open-stacks listing to tell a linked stack from an
unlinked chain: the bottom PR of a linked stack is marked "never merge alone, the stack merges whole via #top", and
its place in the suggested merge order names the top PR; an unlinked chain is marked "merge one PR at a time,
retarget the next". That change is its own small PR, the lower layer of the pair proposed for the §6 trial.

## 5. Measurements

Done 2026-12-19 (§2), with every failure planted on an upper layer in turn. Each blocked the whole-stack merge, and
unlinking keeps the upper PRs' SHAs, so rule 4's escape is available. One finding changes the rules: a lower PR of a
linked stack can be merged on its own even while an upper layer is red, so rule 1 forbids it outright. The repository
settings `scripts/check_repo_settings.py` reads were unchanged after the stack merges.

The classic branch-protection path (§2) was measured on 2026-12-20 and 2026-12-21, on the public scratch repository,
never on this repository's `main`. Setup, both days: the scratch repository's ruleset was disabled, so classic
protection was the only gate on its `main` (the `ci` check required, `strict`, admins included), and a two-PR stack
was linked. The upper PR's own base branch had no protection.
- **A red upper layer was refused (12-20).** With the lower PR green and the upper PR red, `merge-async` on the top
  PR was accepted ("enqueued") but merged nothing, and no readable status came back (a GET on it returns 404). A
  direct merge was refused with "the base branch policy prohibits the merge", which does not name the failing check.
- **The control merged (12-20).** With the upper layer made green, a new `merge-async` call merged both PRs, and both
  heads are ancestors of the scratch `main`.
- **An enqueued request does not wait for green (12-21).** A red stack's `merge-async` again came back "enqueued",
  with `expected_head_sha` pinned to the red head. A fix commit then turned the upper layer green, with no new call;
  eight minutes after its CI passed, nothing had merged. So "enqueued" is not a queued merge that lands later
  unattended: after any fix, the merge is a new call.
- **A stack behind `main` was refused (12-21).** With both layers green and `main` moved on by an unrelated PR,
  `merge-async` came back "enqueued" and merged nothing; a direct merge of the lower PR was refused with "the head
  branch is not up to date with the base branch".
- **The repository was restored afterwards (12-21):** the ruleset is active with the rules, conditions and bypass
  list it had before (compared field by field with a saved copy), the classic protection is removed, and the test
  PRs are closed.

So under classic protection a red required check on an upper layer, and a stack behind `main`, each block the
whole-stack merge; unsigned commits and code-scanning alerts were measured under the ruleset only (§2). Since
GitHub's refusal is silent or unnamed, and "enqueued" is returned either way, `scripts/pr_merge_readiness.py` is the
place to read why a stack is not ready, and after a `merge-async` the coordinator checks that every PR actually
merged.

## 6. First use: a supervised trial

The first stack is a low-stakes pair chosen when the time comes. The selection test:
`git log <bottom base>..<top head> -- scripts/release_gates.json` must print nothing (no red gate cited anywhere in
the stack), and neither PR may be on a release's critical path. #1150 PR A and PR B are therefore not eligible (PR B
fills a release-gate item). The coordinator records the merge, checks that every SHA is an ancestor of `main`, and
then moves the rules from this plan into `docs/agents/ci-testing.md` and CLAUDE.md. That move also updates every
place that assumes the gating run is a PR's own final run into `main` with `strict` re-running it on a fresh merge
ref: `scripts/lint_release_gates.py`'s "Git and environment" docstring (plus a stack-rewrite entry in its Residuals),
`scripts/check_repo_settings.py`'s Residuals sentence that CodeQL default setup analyses PRs to the default branch only
(§2 measured it analysing every layer),
the D63 comment in `.github/workflows/test.yml`, the diff-scoped-lints row and the `push_base` rule in
`docs/agents/ci-testing.md`, and the coordinator's own notes that say "update-branch for catch-ups".

### §6 trial record (2026-12-22/23)

- **The pair.** #2023 (`pr_overlap`: list stacked PRs under their bottom PR) at the bottom, #2024 (stack trial notes)
  on top. The selection test (`git log <bottom base>..<top head> -- scripts/release_gates.json`) printed nothing.
- **Catch-up, then link.** Before linking, each PR was caught up with REST update-branch, bottom first; REST still
  worked because the PRs were not yet linked. The coordinator then linked them on the owner's word on 2026-12-22,
  with `gh stack link 2023 2024`, creating stack #2034.
- **Readiness.** `scripts/pr_merge_readiness.py 2024` first reported `reviewed-head-missing` on both members. The
  coordinator added a `Reviewed-head:` line to each body: d09fafdfc3d573bb2da088c3c34f01dd1f5ce306 (#2023) and
  8337633471250a97c034b0da3a26aca48c5bc59f (#2024). The reviewed commits had been replayed onto a newer `main`
  before signing, and the coordinator named the signed replays after checking by hand that their patches were
  identical to the reviewed ones. That was a one-off coordinator judgment, not a rule, and the owner's decision of
  2026-12-23 now rules it out: a rewritten reviewed commit costs a delta round, the `Reviewed-head:` line then names
  the delta-reviewed commit, and a patch-identical replay does not stand as a reviewed head (ci-testing.md §4, rule
  5). The check then accepted each member's catch-up merge as `carry-up-accepted` and, as the coordinator reported
  it, gave READY for the whole stack.
- **The merge.** On 2026-12-23 (UTC) the owner clicked merge on the top PR, #2024, and one click merged both. Merge
  commits: #2023 f11883436844ec62ee342c17dcc2b1f49b6b4e53, #2024 1363dc6714f49c2981aeb2faaae17ce3277c76d5. The
  coordinator checked that every head and every `Reviewed-head:` commit (d09fafdfc, 833763347, b79200cf4,
  0128ab003) is an ancestor of `main`.
- **Not exercised by the trial.** The GraphQL merge-update on a linked stack (the catch-up was REST, before
  linking), rule 4's fold carry-up, any refusal (a red or behind layer), and `merge-async` called through the API
  (the owner clicked merge in the web UI). For those, the evidence is still the scratch measurements in §2 and §5.
- **A defect found.** The trial's push to `main` (1363dc671) is how the defect in `scripts/_lint_git.py::_merged_pr`
  was found: the upper member keeps its stack-branch base after merging, so its unit read as a direct push. The PR
  that moved these rules fixes it.
- **Lesson.** Write the `Reviewed-head:` line BEFORE asking for readiness.

The rules then moved to `docs/agents/ci-testing.md` §4 and CLAUDE.md, with the comment and docstring updates listed
above.

## 7. Enforcement

Rule 1's red-gate case is enforced by `scripts/lint_release_gates.py` on the rewritten PR's own CI, and a red
required check on any layer blocks the stack merge (§2; the classic-protection path is confirmed in §5). Nothing
stops a lone merge of a lower PR of a linked stack; M110 (b) would detect the rewrite that follows, after the fact. Rule 5's stack
verdict is enforced by §4's readiness check (shipped); whether a `Reviewed-head:` is the commit a round actually read
is self-attested, mechanization backlog M4. Rule 3's `prepr` half is M66. Everything else (rules 0, 2, 4 and 6, and rule 1 beyond red
gates) is a process invariant until a check enforces it: mechanization backlog row M110
([outstanding.md](outstanding.md)).
