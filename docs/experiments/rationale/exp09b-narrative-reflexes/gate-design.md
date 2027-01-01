# Exp 09b: adversarial review of the gate changes (2026-12-30)

A separate reviewer read the drafts at `12f6205e6`. The report is kept as written; what was folded is in the
[prereg](../../exp09b_narrative_reflexes_prereg.md) and the [gate note](../../../plans/t3_9_rerun_gates_approach.md).

**Verdict: BUILD AFTER FIXES.** I found no BLOCKER. G1 works in CI as designed. The main gaps are in G4 and in what G1 leaves uncovered. Nothing in the repo or on GitHub was changed; probes ran in a scratch repo, plus read-only git and gh calls.

### What I confirmed
- **Tags reach the lint job.** A recent successful `pull_request` run (52785263142, PR #2099) fetched `+refs/tags/*:refs/tags/*` alongside `refs/pull/2099/merge`. Its log lists all six `o19/*` tags as new.
- **Fork PRs (reasoned, not run).** `actions/checkout` fetches from the base repo by default, so a fork cannot add or hide tags. `verdict_commit` is checked against the merge-base, so the merge ref does not matter.
- **The six verdicts pass G1.** I recomputed parts 1, 2 and 3 for 10, 10c2, 09, 63, 63b and 63c: markers equal, history clean, ordering clean. The note only claims 1 and 2. Each campaign has exactly one marker and one rows version, so re-judging them exercises no multi-attempt path. Those tests need synthetic campaigns.
- **`--first-parent` simplification is safe.** In a probe, a merge that took the other parent's file was listed and read correctly.
- **`.gz` or alias paths do not evade it.** `_rejudge_with` requires `rec["data"] == mod.rows_path(exp)`, which is always the plain `rows.jsonl`.
- **Half B and `o19_history_problems` are unaffected**, provided new judge rules are scoped to schema >= 6 or key `09b`, and `O19_INTERFACE` is not extended (finding 9). Half B calls `rejudge_o19`, not `judge_o19`, so G1 does not run there.
- **`judge_o19` has three routes:**
  - `judge_verdict` at HEAD
  - `judge_verdict` under the ratchet's `base_ctx` (ref = base)
  - `_closure_problems` with ref = base, so a predecessor's tags are needed too
- **G2's order is right.** `prepare` calls `check_on_main` (which fetches) before `check_campaign`.

### Findings

**1. SHOULD-FIX, fail-open: the within-campaign leak bar is almost vacuous for `09b`.**
- The note says the bar "applies". `_attempt_leak` reads only the leading `ok` rows, and `09b` has one phase.
- An attempt that misses any completeness condition gets `status: failed` in `_run_phases`, so its prefix is empty and it returns None. An `ok` attempt is the deciding one. Only a rowless marker can bar.
- So an operator can read H1–H7 in a failed attempt's committed session and run again. G4's extra conditions add more ways to fail.
- Fix: for `09b`, evaluate the gates on any non-`ok` attempt whose report and log were copied, and bar on a FAILED gate. Otherwise, have the owner accept this and state it in the prereg and the note.

**2. SHOULD-FIX, fail-open: a row edited before landing is not visible.**
- The note says "the marker without rows shows it". That holds only for a dropped attempt.
- Changing `ok` to `failed` before the data PR leaves marker, rows and history all consistent, and removes the leak. `judge_o19` and `judge` both skip file hashes for non-`ok` rows.
- Fix: in the `09b` judge, hash a failed row's files and recompute `complete_problems`. Refuse if the result is empty, unless the row records a harness-only error. State the rest as a residual.

**3. SHOULD-FIX, fail-closed but permanent: the harness itself can create the marker that sinks a finished campaign.**
- The note says a post-verdict tag must be hand-made. That is wrong for ABORT.
- `prepare` refuses only when an attempt is complete, and `check_campaign` only when the campaign is superseded. After an ABORT verdict with fewer than 3 attempts, `run` can still push a marker.
- The tag cannot be deleted: the live ruleset has `deletion` and `update` rules and no bypass. Under G1 it would invalidate that closure and any successor's chain.
- Fix: `check_campaign` refuses when `<data_dir>/verdict.json` exists on `origin/main`. Reword R2.

**4. SHOULD-FIX, fail-closed: G4 can use up all three attempts on a setup error.**
- `check_gguf_identity` returns immediately for anything but `63c`, and nothing checks the chat format before the marker. `smoke` refuses all but `63b` and `63c`.
- A wrong file or a ChatML resolution therefore costs one marker per try.
- Fix: before the marker, check the pinned SHA-256 and that `resolve_server_chat_format` gives `model_file` or `model_file_folded`. Enable `smoke` for `09b`.

**5. SHOULD-FIX, fail-open: G4's conditions can be met falsely as worded.**
- **Vacuous pass:** "every served call" is true when there are no entries. Require at least one entry, and `success == 0` for any router without entries, as `exp63c_serving_problems` does.
- **Late hash:** "by SHA-256" admits `local_file_late`. Require `local_file`.
- **Unbound source:** C4″ and S2' read `row["sims"]`. I found no check that it equals the hash-bound `report.json`. Read the new fields from the report's provenance, or require the two to be equal.
- **Side effect to decide:** reusing `exp63c_serving_problems` whole also imports its rule that a failed `/v1/models` read inside the span fails the attempt.

**6. SHOULD-FIX, fail-open: the schema-6 rule can be avoided by choosing the executed commit.**
- `judge_b0_fields` uses the executed commit's schema, and the floor is only the first anchor's value. The executed commit needs to be an ancestor of main, not on its first-parent line.
- A pre-#2096 commit, or a merged side-branch commit still at schema 5, skips G3. The restated copy, `b0_problems`, reads the schema from the record itself.
- Fix: `09b` requires `provenance_schema >= 6` and the two fields unconditionally. State the general case as a residual.

**7. SHOULD-FIX, fail-open: missing or extra tags can switch off the evidence-removal ratchet.**
- With absent tags or one extra tag, the base record becomes NOT_ESTABLISHED with `code_error` False. `gate` then sees neither an ESTABLISHED nor an unjudged base record, so "Evidence removed" does not fire. The row must still cite some ESTABLISHED, LEGACY or EXCEPTED record, which limits the damage.
- Raising `GateError` does not help, because `judge_entry` sets `code_error` only for `CODE_ERRORS`.
- Fix: mark marker and history failures as "could not be judged", so the existing `could_not` branch keeps the ratchet on. This contradicts R2's reassurance that such a marker only blocks.

**8. SHOULD-FIX, fail-open locally only: a git error inside G1 can skip the whole gate.**
- `Repo.git` raises `GitUnavailable`, which `judge_entry` does not catch. `main` then prints SKIP and exits 0 locally, or 2 on a PR.
- Fix: G1 turns git errors into a failed judgement.

**9. SHOULD-FIX, design wording: where G1 runs and whose code it uses.**
- `bound_judge` returns bytes only. The campaign table, the `kind` match and the `rows_path` equality are established inside `rejudge_o19`. Run G1 after a successful re-judge and take the key and path from there. The key does start as `rec["experiment"]`, then validated, so "never from the record" is only partly right.
- Restate `ordering_problems` and `landing_times` in the gate. Calling the bound judge's versions, or adding them to `O19_INTERFACE`, risks failing `o19_history_problems` for old judges.

**10. NIT, hardening for G1's git reads.**
- Read history up to the merge-base, not `verdict_commit`. It is stricter, and all six still pass.
- Use `git rev-list --first-parent`. In my probe `log.follow=true` changed `git log` output.
- Set `GIT_NO_REPLACE_OBJECTS=1`. A local graft hid three versions in my probe. CI does not fetch `refs/replace`.
- Use the prefix form `refs/tags/o19/<key>/`. The `*` glob missed a nested tag. Require the peeled object to be a commit.
- The suggested fetch command must force and prune that namespace, or a stale local tag keeps failing.

**11. NIT: G2.**
- "A malformed record still retires" is not always true. `retired_dirs` adds nothing when `data_dir` is unusable and the campaign cannot be placed. Refuse if any redaction record resolves to no directory, or if a list entry is not an object.
- Fetch with an explicit refspec to `refs/remotes/origin/main`, since a custom fetch config can leave it stale.

**12. NIT: "an attempt the gate would refuse never decides" is too strong.** C4″ covers the B0 fields only. It does not cover clock skew, or `provenance_schema` matching the executed code. If such an attempt decides, `09b` is closed for good, because only an ABORT can be succeeded.

**13. NIT: the change list is incomplete.** All but the pass-table row fail closed or are caught by an existing test.
- In code: `O19_KINDS`, `EXPERIMENTS`, `LEAK_GATES`, `_gate_passes`, the gate dispatch in `judge`, and the harness mocks.
- The pass-table row must be on main before the verdict is cited.
- Existing rig tests that build campaigns without tags will need them.

**14. NIT: `push_marker` treats any non-zero push as "not an attempt".** If the push actually landed, the campaign gains a rowless marker that bars it. Call `_marker_landed` there too.

### Statements in the note that are wrong or overstated
- A post-verdict marker must be hand-made (3).
- A marker without rows reveals a pre-landing rewrite (2).
- The within-campaign bar applies to `09b` in a meaningful way (1).
- A malformed redaction always retires (11).
- An attempt the gate would refuse never decides (12).
- The key never comes from the record (9).
- The changes are limited to the three places named (13).

R1 is accurate. `check_repo_settings.py` explicitly leaves `o19-markers` outside its nightly pin, so nothing re-checks that ruleset between verdicts.

**Before gate code:** fold 1–9 into the note. Finding 1 needs an owner decision.
