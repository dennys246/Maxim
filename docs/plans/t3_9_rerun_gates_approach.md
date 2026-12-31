# Exp 09b and its three gate changes: approach (draft 2, 2026-12-30)

**Status:** built, with no run. The owner approved building it locally on 2026-12-30. The adversarial
[review of draft 1](../experiments/rationale/exp09b-narrative-reflexes/gate-design.md) found no blocker and is folded
here. The owner approved both rules in G4 on 2026-12-30.

**Why.** T3-9 is STALE because its only usable run was prompted in the wrong chat format (#2071). A re-run is a new O19
campaign, and [reproduction.md](../experiments/reproduction.md) says #1168 and #1173 land before one opens. The report
stamps the chat format since #2096; the gate must read it.

**Can existing code do this?** Yes, all of it: no new module. The changes extend `_evidence_records.py`,
`o19_rerun.py::check_campaign` and the campaign table.

## G1. The gate re-checks a campaign's rows history and markers (#1168)

Today only the verdict's writer checks them, so a forged `apparatus_checked: true` skips both.

In `judge_o19`, after a successful re-judge, the gate checks the three points below. By then the campaign key and the
rows path have been validated against the bound judge's table. The gate restates the order rule itself: it never calls
the bound judge's copy, and `O19_INTERFACE` does not grow, so old judges still load.

1. **Rows history.** The versions of the rows file on the first-parent history up to the merge-base, oldest first
   (`git rev-list --first-parent`, with `GIT_NO_REPLACE_OBJECTS=1`). Each is a byte prefix of the next and the
   last is the judged bytes. No version, a deletion, or an unreadable blob fails.
2. **Markers.** The refs under the prefix `refs/tags/o19/<key>/` (not a glob, which misses nested tags) equal the record's
   `apparatus.markers` exactly: same refs, tag objects, peeled commits and tagger dates; every ref an annotated tag
   on a commit;
   the `k` and run id in each name equal the recorded ones; `k` is 1..n.
3. **Order.** With the dates now read from tag objects and the landing times from history, `ordering_problems` is
   recomputed: an attempt's rows reached `main` before the next attempt's marker.

`<key>` is the record's experiment after `rejudge_o19` has matched it to the bound judge's table. It is never read from
the record's marker refs.

**A failure here means "could not be judged", not "not established".** Otherwise a missing or extra tag would switch off
the check that evidence was not removed. A git error inside G1 is a failed judgement too; it never skips the gate.

| Input | How it could lie | Answer |
|---|---|---|
| `apparatus.markers` | drops a rowless earlier marker, renumbers `k` | compared with the tags; an extra tag fails |
| local tag refs | not fetched (a shallow or tagless clone) | no tags, or fewer than recorded, fails with a fetch command that forces and prunes that namespace. CI's checkout uses `fetch-depth: 0`, which fetches tags |
| local tag refs | a tag created or moved only in this clone | a local pass proves nothing; CI's own fetch decides |
| the tags on origin | moved or deleted | the `o19-markers` ruleset forbids both; its state is checked by the writer only (residual R1) |
| a marker pushed after the verdict | sinks an established row | fails, on purpose. Today the harness itself can push one after an ABORT with attempts left, and the ruleset forbids deleting it. So `check_campaign` now refuses once `verdict.json` is on `origin/main`; after that such a tag is hand-made (residual R2) |
| rows history | a rewrite before landing | a dropped attempt shows as a marker without rows. An edited row does not show here; G4 re-checks failed rows (residual R4) |
| rows history | a merge that takes the other parent's older file | first-parent diffing reads each `main` commit's own bytes |
| shallow clone | history starts late, so an edit is hidden | refused, as `o19_history_problems` does |
| `verdict_commit` | an old commit with a clean history | already bound: it holds the judged rows and is the executed commit |

**Existing verdicts.** Checked read-only on 2026-12-30 at `04a3ee396`: all six committed O19 verdicts (`10`, `10c2`,
`09`, `63`, `63b`, `63c`) pass 1 and 2. A test re-judges them.

## G2. The harness refuses a retired chain (#1173)

`check_campaign` reads the redaction records from `origin/main`'s `evidence_exceptions.json`, resolves them with
`_evidence_records.retired_dirs`, and refuses when this campaign's data directory, or any predecessor's, is retired.

| Input | How it could lie | Answer |
|---|---|---|
| the exceptions file | missing, not JSON, not a list | refuse: a retirement cannot be ruled out |
| a redaction record | malformed | refuse if an entry is not an object or resolves to no directory; `retired_dirs` alone would skip it |
| `origin/main` | stale local ref | `check_on_main` fetches before `check_campaign` runs, with an explicit refspec to `refs/remotes/origin/main`; a test pins the order |
| the judge's table on `origin/main` | cannot load | the record's own `data_dir` still retires |
| the working tree's copy | an uncommitted edit removes the record | never read |

This is a preflight: it saves rig time and proves nothing. The evidence gate stays the authority.

## G3. The gate reads the chat-format stamp (#2096)

Only when the executed code writes `provenance_schema` 6 or later:

1. Every served-call entry has `chat_format_source` in the closed set `profile`, `default`, `model_file`,
   `model_file_folded`, `unknown`; `chat_format` is a non-empty string, or `None` exactly when the source is `unknown`.
2. An entry whose identity is a hashed local file may not be `unknown`: Maxim loaded or started it, so it knew. A
   format from the model file needs that hashed file.
3. `b0b_refusals` counts the two fields in the "one model" set, as the writer does (`multiple_aut_identities`).

The closed set is restated in the gate and a parity test pins it to `call_accounting.CHAT_FORMAT_SOURCES`. The same
three rules go into `o19_verdict.py`'s restated copy. Older records carry neither field and judge as they do today.

## G4. The campaign `09b`

A new experiment id with Exp 09's phases, argv and gates. `63b` is the pattern. It supersedes nothing: `09` closed on
PARTIAL, and only an ABORT may be succeeded.

| Field | Value |
|---|---|
| key, experiment | `09b` |
| scope | `09b_narrative_reflexes` |
| kind | `exp09b_verdict`: row T3-9, scope narrow, `PARTIAL` supports PARTIAL and nothing else |
| prereg | `docs/experiments/exp09b_narrative_reflexes_prereg.md` |
| base prereg | Exp 09's, bound by hash |
| gates | `exp09_gates`, unchanged; H3 stays NOT MEASURED (#1026) |

A complete attempt also needs, beyond Exp 09's conditions, all read from the hash-bound `report.json` and never from the
row's own copy (the two must be equal):

- the evidence gate's own report checks (C4″, as 63b), with `provenance_schema` 6 or later, whatever the executed commit
  writes;
- at least one served call for each of narrator and agent, and no successful call without an entry;
- every served call answered by the pinned Mistral file, by SHA-256, with source `local_file` (`local_file_late` fails);
- every served call's chat format from the model file (`model_file` or `model_file_folded`), and one format only;
- no failed `/v1/models` read inside the phase, as 63c: the server's identity is not vouched for across it.

**Before the start marker**, the harness checks the file's SHA-256 and that `resolve_server_chat_format` answers
`model_file` or `model_file_folded`, so a setup error costs no attempt. `smoke` accepts `09b`.

**Failed rows.** For `09b` the judge hashes a failed row's files and recomputes why it was incomplete. It refuses when it
finds no reason, unless the row records a harness error. It also refuses, for any row, when the run's record, command
or environment in the row is not the report's or the protocol's: the harness writes those itself, so only an edit
explains it. A failed row that names no files needs such an error too.

**The leak bar (OWNER DECISION 1 in the prereg, 2026-12-30: strict).** Today's bar reads only an attempt's leading `ok`
phases. `09b` has one phase, so a failed attempt has none and is never read: the bar would do nothing. For
`09b`, the judge reads the gates of any failed attempt that committed session files. One that did not pass, or cannot be
judged (no report or no log among them), bars every later attempt. So does any
attempt whose sim started and that committed no report, whatever ended it, and any stopped by hand (owner, 2026-12-30):
the harness records `sim_started` and `stopped_by_hand`, a row without `sim_started` counts as started, and a report
that ends `yielded` means the sim itself was stopped. A start marker without a row bars, as in every campaign
since #1079.
`o19_rerun.py::operator_signals` keeps a run from being stopped by accident.

**The FAIL reading (OWNER DECISION 2 in the prereg, 2026-12-30).** The judge computes `mechanism` or `stimulus` beside a FAIL and the
gate compares it. Only `mechanism` supports BROKEN; no check ties the ledger's token to it (outstanding M44).

**Wiring:** `PROTOCOL`, `EXPERIMENTS`, `LEAK_GATES`, `_gate_passes`, `complete_problems`, `required_files` and the gate
dispatch in `judge`; `O19_KINDS` in the gate; the pass table, which must be on `main` before the verdict is cited; the
harness mocks. A test pins the judge's 0.3 to `reflex._HABITUATION_K`.

**`push_marker`** calls any failed push "not an attempt". If the tag did land, the campaign gains a rowless marker. It now
asks `_marker_landed` first.

## Residuals, stated

- **R1.** The gate does not read the tag ruleset: that needs a token with admin read. The writer checks it.
- **R2.** A hand-made marker can block a finished campaign for good. It cannot make one pass.
- **R3.** Tagger dates are the rig's clock, as before.
- **R4.** A row edited before landing can still turn a finished attempt into an abort: by an invented harness error, by an
  edit to a field no other file confirms (`served_model`, the harness's code tree), or by an edit to the names of its
  session or files. While the row still names files, a failed or unreadable gate bars later attempts all the same. With
  all its files struck out, an invented error and `sim_started` set to false
  and no return code, it passes as a plain abort; so does a hand-stopped attempt whose gates pass, with
  `stopped_by_hand` deleted. The edited attempt never supports T3-9.
- **R5.** For other campaigns, an executed commit that writes schema 5 skips G3. `09b` closes this for itself.
- **R6.** C4″ does not cover clock skew, or a schema number that differs from the executed code. If such an attempt
  decides, the gate refuses it and `09b` is closed for good.

## Order

G3 with the #2096 stamp; then G1; then G2; then G4. Each is its own commit, in one stack, with its own tests. Both bound
scripts change before the campaign opens, never after.

## Guards

One failing test per table row above, a deletion probe for each check, the six committed verdicts re-judged, and synthetic
campaigns for the multi-attempt paths: each committed campaign has one marker and one rows version, so none reaches them.
