# Adopting GitHub stacked pull requests

Status: **plan, owner-approved in principle (2026-12-19); not yet in force.** The rules below take effect when the
measurements in §5, the readiness change in §4 and the trial in §6 are done. Until then, chained PRs keep today's
flow (one PR at a time, each caught up with `main` before it merges), except the single §6 trial stack.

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

A throwaway private repository, with three-PR stacks, merge commits only, and every commit signed by GitHub:

| Action | Result |
|---|---|
| Merge the whole stack (merge the top PR) | One atomic action, one signed merge commit per PR. **Every original commit stays an ancestor of `main`**, including merge-from-`main` commits inside the branches. |
| Merge only the bottom PR | GitHub **rebases every PR above it**: new signed SHAs, merge commits inside the branches dropped. This happens even on a linear stack with `main` unchanged. |
| Bring a linked stack up to date | REST "update branch" (`gh pr update-branch`) is refused for a stacked PR. GraphQL `updatePullRequestBranch(updateMethod: MERGE)` works and makes merge commits signed by GitHub, the same signer as today's update-branch, so it needs no local signing window. |
| Merge a linked PR with `gh pr merge` or the REST merge endpoint | Refused; a stacked PR merges through `PUT /repos/{owner}/{repo}/pulls/{n}/merge-async`. |
| CI | Runs on every PR's own head, and re-runs after an automatic rebase or a merge-update. |

**Not measured** (the test account's plan allows no branch rules on a private repository): how required
signatures, required checks, code scanning and "require branches to be up to date" apply to each PR of a stack;
whether unlinking a stack and then merging its bottom PR keeps the upper PRs' SHAs; and whether a merge-update of
one PR carries up through the stack. §5 measures these before any stack is used here.

## 3. The rules

0. **Chains stay unlinked unless the owner says to link one.** An unlinked chain follows today's flow. A linked
   stack takes one slot in the merge train and is named NEXT as a whole. The coordinator links a stack (with
   `gh stack link <PR numbers>`, bottom first) only when every PR in it is ready to merge together, and unlinks it
   (with the command §5 confirms) before any PR in it merges alone.
1. **A linked stack merges whole.** It merges by merging its top PR. A partial merge of a linked stack makes GitHub
   rewrite every PR above it. For a red gate cited in `scripts/release_gates.json`,
   `scripts/lint_release_gates.py::red_gate_problems` then fails the rewritten PR's own CI, because the cited commit
   is no longer an ancestor of its head; that red check stops the merge once §5 confirms a red required check on
   any layer blocks `merge-async`. Every other cited SHA goes stale with no check at
   all: the head a review round read, a provenance `git_hash`, a commit named in a doc or handoff. If a red gate's
   commit is ever rewritten, the gate item is re-earned (a new red run on the new commit), never re-pointed.
2. **Update a stack by merging, never by rebasing.** Catch up with the GraphQL merge-update, never `gh stack rebase`
   or `gh stack sync`, which rebase and force-push. Signed commits and no force-push stay the rule.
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

`scripts/pr_merge_readiness.py` learns stacks, using the stack fields §5 confirms on the PR object:
- detect that a PR is in a stack, and judge every PR from the bottom of the stack up to the given one;
- judge each PR's checks on its own head, but read the branch rules, the required contexts, the suite-of-record pin,
  the code-scanning rule and the up-to-date state against `main`, the stack's final base. Today these are read from
  the PR's `baseRefName`, which for an upper PR is the lower PR's unprotected branch: the ruleset rules (required
  signatures, code scanning) and `strict` are judged against that branch, the suite-of-record pin is read from a file
  the lower PR can edit, and required checks fall back to name patterns;
- require `main`'s tip to be an ancestor of every head in the stack (compare API, `behind_by == 0`); otherwise the
  verdict is UNSETTLED, because no run covers current `main` plus every layer;
- report code scanning as absent, not clean, for a PR whose base is not `main`, unless §5 shows GitHub analyses it;
- refuse READY if a PR's head moved since the head its last review round read (a rebase or an unreviewed push);
- for a stacked PR, name `merge-async` as the merge path, and make the BEHIND message name the GraphQL merge-update.

Tests in `tests/unit/test_pr_merge_readiness.py` cover: a stack whose middle PR is red; a stack missing a check on
one head; an upper PR whose base branch has no rules; a stack behind `main`; a lower head that moved after the upper
PR's CI ran; and a PR outside any stack (verdict unchanged).

`scripts/pr_overlap.py::parse_prs` keeps only PRs based on `main`, so it lists stacked PRs as "stacked on #N"
under their bottom PR.

## 5. Measurements before first use

On a throwaway **public** repository (a free plan allows branch rules there), loaded with the same protection as
`scripts/repo_settings_expected.json`, with an unsigned commit, a red required check and a behind-`main` branch each
planted on an upper PR in turn:
- does each failure block `merge-async` of the whole stack?
- is `strict` (up to date) applied to each layer against `main`, and is code scanning run on a PR whose base is not
  `main`?
- does unlinking, then merging the bottom PR, keep the upper PRs' SHAs, and which command unlinks?
- does a merge-update of one PR carry up through the stack?
- does a stack merge change anything `scripts/check_repo_settings.py` reads?

If any failure does not block the stack merge, no stack is used on this repository until §4 refuses it. If
unlinking and then merging the bottom PR rewrites the upper PRs, rule 4's escape is unavailable, and a chain that may
need a partial merge is never linked.

## 6. First use: a supervised trial

The first stack is a low-stakes pair chosen when the time comes. The selection test:
`git log <bottom base>..<top head> -- scripts/release_gates.json` must print nothing (no red gate cited anywhere in
the stack), and neither PR may be on a release's critical path. #1150 PR A and PR B are therefore not eligible (PR B
fills a release-gate item). The coordinator records the merge, checks that every SHA is an ancestor of `main`, and
then moves the rules from this plan into `docs/agents/ci-testing.md` and CLAUDE.md. That move also updates every
place that assumes the gating run is a PR's own final run into `main` with `strict` re-running it on a fresh merge
ref: `scripts/lint_release_gates.py`'s "Git and environment" docstring (plus a stack-rewrite entry in its Residuals),
the D63 comment in `.github/workflows/test.yml`, the diff-scoped-lints row and the `push_base` rule in
`docs/agents/ci-testing.md`, and the coordinator's own notes that say "update-branch for catch-ups".

## 7. Enforcement

Rule 1's red-gate case is enforced by `scripts/lint_release_gates.py` on the rewritten PR's own CI, once §5
confirms that a red required check on any layer blocks the stack merge. Rule 5 is
enforced once §4 ships. Rule 3's `prepr` half is M66. Everything else (rules 0, 2, 4 and 6, and rule 1 beyond red
gates) is a process invariant until a check enforces it: mechanization backlog row M110
([outstanding.md](outstanding.md)).
