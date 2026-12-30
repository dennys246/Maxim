# Readiness verdict for a linked stack: approach note

Status: design pass done 2026-12-19 (adversarial reader; 2 DO-NOT-BUILD, 8 SHOULD-FIX, 3 NIT, all folded below);
three owner decisions taken 2026-12-19, all as recommended (end of note). Implements [stacked_prs_adoption.md](stacked_prs_adoption.md) §4 and rule 5 (rule 5 now lives in [ci-testing.md](../agents/ci-testing.md) §4, "Stacked PRs").
Builds on the `_branch_rules` endpoint fix, merged in #2015.

## The gate

`scripts/pr_merge_readiness.py N` prints READY only when merging PR N now is safe. For a PR in a linked stack,
merging the TOP PR merges every PR below it in one click, so "safe" must cover every layer, and merging any other
member is never safe (rule 1). Outside a stack the verdict is unchanged except where an owner decision below says
otherwise (pinned by the existing tests).

## Discovery (REST only: `gh pr view --json` has no `stack` field)

- `pulls/N` → `stack`. GitHub omits the key entirely on an unstacked PR (checked live on #2011, #1986), so a
  missing key reads like `null`; "not stacked" then also needs the open-stacks listing (`stacks?state=open`,
  entries with `open: false` skipped, since the endpoint returns closed stacks too) to name no stack containing N,
  else UNSETTLED. That listing, not the key, catches a linked stack's bottom PR, whose base is `main`.
- Stacked: read `stacks/{stack.number}`. Cross-checks, any mismatch UNSETTLED (`stack-inconsistent`): N is listed;
  each member's own `pulls/M.stack.number` is this stack; each open member's `base.ref` is the head ref of the open
  member below it (the bottom's is `stack.base.ref`); the list's `head.sha` equals the member's own head.
- **N must be the top open member.** Any open member above N → BLOCKING `stack-not-top`, naming the top PR ("merge
  the top PR, or unlink first", rule 0/1). "Top" is computed from open members, never from `size` (it counts closed
  ones).
- `stack.base.ref` must be the repo's default branch, else BLOCKING `stack-base-not-default`.

## Stack-level findings (not per-member `evaluate`, which reads a closed PR as `already-closed` READY)

- A merged member → BLOCKING `stack-partially-merged` (the layers above were rewritten; reviewed SHAs are gone).
- A closed unmerged member anywhere in the list → BLOCKING `stack-member-closed`.
- A member whose `head.repo.id` differs from the base repo → BLOCKING `stack-member-fork`.

## Per member, bottom-up

Each open member is judged on its OWN head for checks, check presence, CodeQL check row (an empty alert list never
stands in for "no analysis", so the `codeql` check stays required on every head), draft state. Branch rules,
required contexts, the suite-of-record pin and `strict` are read for `stack.base.ref`, never for the member's
`baseRefName` (an upper member's base is the lower PR's unprotected branch, whose pin file the lower PR can edit).

## Ancestry, on fixed SHAs, never ref names

`main`'s tip is read fresh (never `stack.base.sha`: a snapshot, null on a closed stack). For each member,
compare `<main tip>...<member head>`; for each adjacent pair, `<lower head>...<upper head>`. Judged on
`behind_by`, because a stale branch with its own commits reads `diverged`, the normal behind case (live: scratch
`main...t2b`, behind_by 14): `behind_by > 0` → BLOCKING `stack-behind` (bottom-most behind member, GraphQL
merge-update named layer by layer from the bottom) or, for a pair, `stack-not-carried-up` (rule 4); a status that
contradicts the counts, missing counts, a truncated commit list or an API error → UNSETTLED.

## Consistency of the whole read

After every member is read: re-read `stacks/{n}` and every member's head once more. Any change in membership,
order or SHA → UNSETTLED `stack-moved-during-read`.

## Output and exit codes (rule 5)

Prints the stack number, then every member bottom-up: number, head SHA, reviewed SHA (below), its findings, with
drafts shown distinctly (rule 4's "only `merge-state-draft` remains" must be readable off it); then "merge-async on
#T merges #a..#T". Stack verdict READY only if every member is READY. Exit code by the single-PR precedence:
tool error, then blocked, then unsettled (not the numeric max: UNSETTLED=2 > BLOCKED=1). `--wait` stops at once on
a fail-fast code in any member and tracks the absence grace per member head. Only a raised read error counts
toward the three-in-a-row give-up; a member's surface that cannot be read is UNSETTLED and is polled until the
timeout. Each member's `evaluate` reads that member's own `mergeStateStatus`, which GitHub computes for an upper
member against its lower branch, so a refusal GitHub applies only at the top (for example a review a `main`
ruleset requires) can still refuse a stack this gate calls READY: safe, never unsafe.

## Owner decisions (2026-12-19, all three as recommended)

1. **Unlinked chain PR on a feature-branch base** (e.g. #2011 today): today it gets an ordinary verdict read from
   the feature branch's rules and pin file. Under rule 0 it is retargeted to `main` before it merges, so READY there
   is never true. Recommended: BLOCKING `base-not-default` ("retarget to main first").
2. **Unsigned commits** (every PR, stacked or not): `main` does not enforce signatures, so today's gate never checks
   them. Recommended: BLOCKING when any commit in `pulls/M/commits` has `verification.verified` false (GitHub-made
   merge commits verify true).
3. **Reviewed head** for stacked members: GitHub has no record of which head a review round read. Recommended: a
   `Reviewed-head: <sha>` line in each stacked PR's body, written by the coordinator after each round; READY only if
   that SHA lies on the current head's first-parent path, walked in a local clone (`git rev-list --first-parent
   <reviewed>..<head>` after fetching the heads by SHA: no API list cap), and every commit after it is a verified
   two-parent merge whose tree equals `git merge-tree --write-tree <parent1> <parent2>`, which must merge clean,
   and whose other parent is an ancestor of `main`'s tip or of the member below's head. The clean merge is computed with
   no attribute files, merge drivers or user config (a throwaway bare repo borrowing the clone's objects, system
   and global config off, an empty attribute source), so tree equality shows the merge adds nothing beyond git's
   own clean merge, and who made it does not matter: a clean owner-signed local carry-up passes,
   and a conflict resolved in GitHub's web editor (verified, made by GitHub) does not. Carry-ups and merge-updates
   need no new round; any hand-written commit does. Each accepted carry-up is printed. A Reviewed-head SHA that
   names no commit → BLOCKING `reviewed-head-invalid`; one that exists but is not an ancestor of the head
   (rewritten history) → BLOCKING `reviewed-head-not-ancestor`; a fetch or git failure → UNSETTLED. Missing line on a
   stacked member → BLOCKING. The line is self-attested, so the gate
   prints it for the owner and M4 covers the rest.

## Not in scope

Linking, unlinking, merging (owner and coordinator, by hand); `scripts/pr_overlap.py` (its own small PR).
