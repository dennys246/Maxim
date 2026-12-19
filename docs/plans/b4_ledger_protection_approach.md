# B4 ledger protection (OB17): approach note

Revision 2 (2026-12-15; its delta design pass returned STOP, five NITs folded). The adversarial design pass on revision 1 returned 1 DO-NOT-BUILD, 4 SHOULD-FIX and 4 NIT.
- **Folded into prereq 9 (#1979, merged 34eaa0f2d)**, because both are about the ledger itself:
  - **The DO-NOT-BUILD.** The reader read only the ledger tip, so a fast-forward commit could erase a record. The
    reader is now append-only.
  - **SHOULD-FIX 2.** A plain `git fetch origin` laundered a rewrite. The reader now keeps its own ref.
- **Folded here: the nightly-side findings (3 to 8).** Each is marked *(pass N)* below.

Owner decision OB17 (2026-12-15, option 1), recorded in
[b4_exp37_floors_prereg.md](../experiments/b4_exp37_floors_prereg.md) §Owner decisions and
[b4_harness_fence_approach.md](b4_harness_fence_approach.md): `b4-fire-ledger` refuses force pushes and deletion,
for everyone, admins included, with no bypass. The rule is pinned in the repo-settings drift check before the first
B4 fire.

## Why it needs its own change

Prereq 9 made the harness push a signed block-open record to `b4-fire-ledger` before any attempt opens. That record
is what makes an opened attempt count even if its rows go missing. Prereq 9 also built two checks:
- **The reader.** It refuses a ledger with a recreated root, a merge, or any in-place deletion or edit.
- **A point-of-use check.** Before each push, the harness asks GitHub whether the rules are active.

Neither stops a force push that rewinds the ledger and keeps its root. A reader on a fresh clone accepts that,
which prereq 9 states as a residual. Only the live branch rule prevents it, and only an audit of the live settings
shows the rule has stayed in place. `scripts/check_repo_settings.py` is the existing place a GitHub setting is
pinned and audited nightly. It reads `main` only, so it is extended here rather than a new checker added.

## The live rule (owner-approved; see §As built for who applied each step)

1. **The branch**, created once by the owner in a fresh temporary clone, with a signed root commit that adds nothing under
   `fires/` (prereg §Pins, setup step 1):

   ```bash
   git switch --orphan b4-fire-ledger
   git commit -S --allow-empty -m "b4-fire-ledger: root"
   git push origin b4-fire-ledger
   git rev-parse HEAD        # this sha becomes the pins' ledger_root
   ```

2. **The ruleset**: `gh api -X POST repos/dennys246/Maxim/rulesets --input ruleset.json`, with:

   ```json
   {"name": "b4-fire-ledger", "target": "branch", "enforcement": "active", "bypass_actors": [],
    "conditions": {"ref_name": {"include": ["refs/heads/b4-fire-ledger"], "exclude": []}},
    "rules": [{"type": "deletion"}, {"type": "non_fast_forward"}]}
   ```

   If the owner also takes `required_signatures` (question 1 below), add `{"type": "required_signatures"}` to
   `rules`. `_b4_block.LEDGER_PROTECTION_RULES` then grows by the same rule, in this PR, so the point-of-use check
   also refuses its removal *(delta pass E)*. GitHub verifies the owner's local GPG signatures, so the signed root
   and the harness's `-S` appends both pass the rule (checked: a recent owner commit shows `verified: true`).
   - There is no `creation` rule, so step 1 can come before or after step 2.
   - There is no `update` rule, so ordinary fast-forward pushes (the harness's appends) still work.

## The checker change

All of these become part of the nightly `observe` / `compare`. Each reads with the existing token and fails closed
(exit 2) on an unreadable answer.

- **The effective rules on the ledger branch.** `observe` also reads `/rules/branches/b4-fire-ledger`. GitHub's
  docs for that endpoint say the branch need not exist, and that rules from `evaluate` and `disabled` rulesets are
  not returned *(pass)*. The checker pins the result as `ledger_effective_rules`, with each rule's `ruleset_id`, so
  a replaced ruleset is drift *(pass 5)*.
- **A structural requirement, on every run, not only at `--snapshot`** *(pass 5)*. The effective rules must contain
  every rule in `_b4_block.LEDGER_PROTECTION_RULES`. A snapshot taken while the rule was weakened would otherwise pin
  the weakness. A test asserts that the checker's copy of the branch name and rule set equals `_b4_attempts`'s and
  `_b4_block`'s *(pass 6)*. The checker stays self-contained and does not import the harness modules.
- **The ruleset's `updated_at`** is pinned as `ledger_ruleset_updated_at` *(pass 3a)*. Then disabling the ruleset,
  force-pushing and re-enabling it shows as drift, even though the id and enforcement end up as before. Whether a
  toggle bumps `updated_at` is checked when the rule is applied: disable, re-enable, read again. If it does not, the
  pin stays but the activity check below is the only cover for that sequence, and the note says so.
- **The activity log** *(pass 3b)*. `GET repos/{repo}/activity?ref=refs/heads/b4-fire-ledger&activity_type=<t>`, for
  `force_push` and `branch_deletion`, every page (the endpoint pages by an `after` cursor, not by page number, so
  `gh api --paginate`), and with no `time_period` (all GitHub keeps; retention is undocumented). Every returned entry's `ref` must equal
  the requested ref, in case the filter is ever ignored *(delta pass A)*. Any entry is drift unless it is in
  `acknowledged_ledger_activity`, in a reviewed PR. An entry there names its id AND its consequence for the fire:
  the fire is invalidated, or a committed owner exception under the weak-evidence rule. A force push may have
  erased records, and an acknowledgement restores none of them *(delta pass B)*. A `branch_creation` after the push
  of the pinned `ledger_root` is drift too, since deletion and re-creation must not pass. Creations from a redone
  setup before that are not counted *(delta pass D)*. This closes, for this ref, the "no audit-log API on a user-owned repo" residual. GitHub does not document
  the endpoint's retention or which token scopes it needs. Both are checked with the real `SETTINGS_READ_TOKEN` before
  the snapshot, from the settings-check job (a read-only run). If that token cannot read it, the job fails with exit
  2, and the owner decides whether to widen the token to Contents: read.
- **Bypass** *(pass 4)*. The read-only token cannot list `bypass_actors`. Two things cover it instead:
  - bypass USE on `refs/heads/b4-fire-ledger` is watched, as on `main` (rule suites with `rule_suite_result=bypass`);
  - if the ruleset object returned to that token carries `current_user_can_bypass`, it is pinned at `never`.

  This is a direct reading for the owner's own token. Deploy keys and Apps remain visible only by use. The checker
  prints which case it is in: pinned `never`, or absent and covered by use only. The PR records which, so an absent
  field is a stated fact, not a silent skip *(delta pass C)*.

`--snapshot` writes the new keys like the existing ones. A deliberate change edits the expected file in a reviewed PR.

## Inputs, and how each could lie

| Input | How it could lie | Answer |
|---|---|---|
| `/rules/branches/b4-fire-ledger` | The branch does not exist yet | Rules resolve by ref name (GitHub docs); verified live after step 2 |
| Ruleset enforcement | `evaluate` mode reports but blocks nothing | Such rules are not returned, so the structural requirement fails |
| A disable, force push, re-enable inside a day | The nightly sees the same state before and after | Activity log (force push) + pinned `updated_at` |
| A second ruleset or an org ruleset | Adds rules or a bypass outside the pin | Effective rules list every ruleset that applies; a new one is drift. After a transfer to an org, an unreadable org ruleset is exit 2 *(pass 8)* |
| `bypass_actors` | Unreadable with the read-only token | Use is watched; `current_user_can_bypass` is pinned if it is present. Residual: a configured but unused deploy-key or App bypass |
| `--snapshot` | Taken while the rule is weakened | The structural requirement fails every run |
| Name drift | The checker watches a branch the harness no longer uses | Equality test against `_b4_attempts.LEDGER_BRANCH` and `_b4_block.LEDGER_PROTECTION_RULES` |
| The expected file | Weakened by a reviewed PR | Same residual as `main`: this catches drift outside a PR, not a reviewed decision |
| The token | Missing or out of scope | Exit 2, never a pass |

## Owner questions to bring with the ruleset approval

1. **Require signed commits on `b4-fire-ledger`?** *(pass 7)* The reader does not verify signatures, so anyone with
   write access could append a forged block-open record. That fails closed: a forged record can only use up attempts
   (more EXHAUSTED trials), never free one. A `required_signatures` rule would refuse it. The harness signs every
   ledger commit already, so the rule costs nothing in normal use. Recommended: yes (the strict option).
2. **Pin the GitHub API host?** Prereq 9 states `GH_HOST` as a residual: the point-of-use check's explicit path
   still goes to whichever host gh is configured for. Recommended: yes. The harness check passes `--hostname
   github.com`. That is a ~5-line change to the shared `_lint_git.gh_api` (an optional `hostname=` argument) plus
   its caller, folded into this PR with its own delta round.
3. **If the activity endpoint needs more than Administration: Read-only:** widen `SETTINGS_READ_TOKEN` to add
   Contents: read (the strict option), or drop the activity check and accept the disable, force-push, re-enable
   residual, with only the `updated_at` pin covering it? This is asked only if the read-only check above shows it
   is needed.

## Owner decisions (2026-12-15, relayed by maxim-69)

- **Question 1: (a), require signed commits.** `required_signatures` goes in the ruleset, and
  `_b4_block.LEDGER_PROTECTION_RULES` requires it too, so the point-of-use check refuses its removal.
- **Question 2: (a), pin the host.** The shared `_lint_git.gh_api` gets `--hostname github.com`, in this PR, with
  its own review.
- The owner creates the orphan branch in a fresh temporary clone, not the main checkout (a `switch --orphan` there
  would empty the working tree).

## As built (2026-12-16 UTC; review round 1 folded)

- **Applied.** The owner created the branch: root `17d1bc2ff2a1ef7cc8ea02ce03575439f9ad801f`, 0 parents, signature
  verified, 00:59:31Z. The merge-train Claude session created ruleset 29647176 at 01:00:16Z, on the owner's explicit
  instruction to it and under the owner's gh login (the activity log cannot tell the two apart). The ruleset is
  active, with no bypass actors, and has deletion + non_fast_forward + required_signatures. This session read both
  back independently. The owner's answers to questions 1 and 2 reached this session relayed by the merge-train
  session.
- **Pinned keys.**
  - `ledger_effective_rules`.
  - `ledger_rulesets`: per ruleset, `enforcement`, `updated_at` as a UTC instant, and `current_user_can_bypass`
    (`ABSENT` when it is not returned). gh sends a `Time-Zone` header from the caller's zone, and GitHub renders
    `updated_at` in it, so the raw string differs between a Mac and the UTC runner (review round 1, executor
    BLOCKER).
  - `ledger_creations`, by equality: a later creation is drift.
- **Positive control for the activity read.** Its newest entry for the ledger ref must end at the branch head. A
  token answered `200 []` is therefore exit 2, not a vacuous pass. Unlike the pinned creation, it ages out only if the
  ledger sees no push for the whole (undocumented) retention window. The head is read again once on a mismatch, so a
  push between the two reads passes. A deleted branch (the head read is a 404) is drift that names the deletion,
  not exit 2. An `owner_exception` file must be a JSON object naming the same `activity_id` and `fire_id`.
- **Acknowledgements.** Force pushes and deletions (`ledger_alarms`) need an `acknowledged_ledger_activity` entry
  naming a `fire_id` (or `all`) and a consequence: `fire_invalidated`, or `owner_exception` whose `exception` is a
  committed JSON file in the checkout. **What is enforced is the record.** Nothing yet makes the analyzer refuse an
  invalidated fire. That is owed with prereq 7's evidence-entry spec, before the first fire, and is moot until a fire
  exists. Ledger bypass use shares `acknowledged_bypasses`.
- **`--snapshot` refuses a weakened ledger** (exit 1), so the every-run requirement also holds at pin time.
- **Host.** Every checker read, and the harness's rules read, passes `--hostname github.com`. Verified live with
  `GH_HOST=example.invalid` under `TZ=UTC`, `America/New_York` and the Mac's own zone: all exit 0.
- **`updated_at` toggle.** The disable/re-enable probe was not run, so whether a toggle bumps `updated_at` is unknown.
  The activity log remains the cover for disable, force push, re-enable.
- **The settings token (review round 1).**
  - Its reads of `rules/branches/...` and `rulesets/{id}` are already proven by the existing nightly on `main`.
  - The repository is public, so the activity log is readable with any token.
  - What is unverified is whether the fine-grained token is returned `current_user_can_bypass`: the owner's login
    gets `never`, an anonymous read gets no field. If it is not returned, the first nightly shows drift to `ABSENT`.
  - A red `Repo settings (nightly)` makes `check_nightlies.py` refuse a release. So this merges **after the 1.3.6 cut
    (2026-12-18)**, or after the owner runs `GH_TOKEN=<the settings token> python3 scripts/check_repo_settings.py`
    from this branch and it exits 0.
- **Not pinned to a host, out of scope.** `scripts/check_release_tag.py` and the `_lint_git.gh_api` callers in
  `lint_coverage.py` / `push_base` run only in Actions, where `GH_HOST` is unset. The owner's decision covered the B4
  harness and this checker.

## Order

1. Delta design pass on this revision; fold.
2. Send maxim-69 the commands above and questions 1 and 2 together. The owner approves steps 1 and 2. No agent
   touches live settings without the owner's explicit instruction (§As built records who applied each).
3. Check the token's reads (rules, ruleset, activity) from the settings-check job; ask question 3 only if needed.
4. Build the checker change and the `gh_api` host pin, with tests. Take `--snapshot` from the live state. Run a
   three-lens review and open a DRAFT PR.
5. Merge before the first B4 fire, which also waits on prereq 6. The pins' `ledger_root` is the sha from step 1.
