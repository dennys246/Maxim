# Exp 09b and its three gate changes: approach (draft 1, 2026-12-30)

**Status:** design only. The owner approved building this locally on 2026-12-30, with no run. No gate code is written
until the adversarial review of this note is folded.

**Why.** T3-9 is STALE because its only usable run was prompted in the wrong chat format (#2071). A re-run is a new O19
campaign, and [reproduction.md](../experiments/reproduction.md) says #1168 and #1173 land before one opens. The report
stamps the chat format since #2096; the gate must read it.

**Can existing code do this?** Yes, all of it: no new module. The changes extend `_evidence_records.py`,
`o19_rerun.py::check_campaign` and the campaign table.

## G1. The gate re-checks a campaign's rows history and markers (#1168)

Today only the verdict's writer checks them, so a forged `apparatus_checked: true` skips both.

In `judge_o19`, after the bound judge is established, the gate checks:

1. **Rows history.** The versions of the record's rows file on the first-parent history of `verdict_commit`, oldest
   first (`git log --first-parent -- <data>`). Each is a byte prefix of the next and the last is the judged bytes. No
   version, a deletion, or an unreadable blob fails.
2. **Markers.** The refs under `refs/tags/o19/<key>/`, read with `for-each-ref`, equal the record's
   `apparatus.markers` exactly: same refs, tag objects, peeled commits and tagger dates; every ref an annotated tag;
   the `k` and run id in each name equal the recorded ones; `k` is 1..n.
3. **Order.** With the dates now read from tag objects and the landing times from history, `ordering_problems` is
   recomputed: an attempt's rows reached `main` before the next attempt's marker.

`<key>` comes from the bound judge's table, never from the record's marker refs.

| Input | How it could lie | Answer |
|---|---|---|
| `apparatus.markers` | drops a rowless earlier marker, renumbers `k` | compared with the tags; an extra tag fails |
| local tag refs | not fetched (a shallow or tagless clone) | no tags, or fewer than recorded, fails with the fetch command. CI's checkout uses `fetch-depth: 0`, which fetches tags |
| local tag refs | a tag created or moved only in this clone | a local pass proves nothing; CI's own fetch decides |
| the tags on origin | moved or deleted | the `o19-markers` ruleset forbids both; its state is checked by the writer only (residual R1) |
| a marker pushed after the verdict | sinks an established row | fails, on purpose: the harness refuses a new attempt once one is complete, so such a tag is a hand-made one. An owner decides (residual R2) |
| rows history | a rewrite before landing | invisible to both checks, as today: `main` never held it. The marker without rows shows it |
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
| a redaction record | malformed | still retires (`retired_dirs` fails closed) |
| `origin/main` | stale local ref | `check_on_main` fetches before `check_campaign` runs; a test pins the order |
| the judge's table on `origin/main` | cannot load | the record's own `data_dir` still retires |
| the working tree's copy | an uncommitted edit removes the record | never read |

This is a preflight: it saves rig time and proves nothing. The evidence gate stays the authority.

## G3. The gate reads the chat-format stamp (#2096)

Only when the executed code writes `provenance_schema` 6 or later:

1. Every served-call entry has `chat_format_source` in the closed set `profile`, `default`, `model_file`,
   `model_file_folded`, `unknown`; `chat_format` is a non-empty string, or `None` exactly when the source is `unknown`.
2. An entry whose identity is a hashed local file may not be `unknown`: Maxim loaded or started it, so it knew.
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

A complete attempt also needs, beyond Exp 09's conditions:

- the evidence gate's own report checks (C4″, as 63b), so an attempt the gate would refuse never decides;
- every served call in the phase answered by the pinned Mistral file, by SHA-256;
- **every served call's chat format from the model file** (`model_file` or `model_file_folded`), and one format only.

The within-campaign leak bar applies (`09b` is not in `PRE_1079_KEYS`).

## Residuals, stated

- **R1.** The gate does not read the tag ruleset: that needs a token with admin read. The writer checks it.
- **R2.** A hand-made marker can block a finished campaign for good. It cannot make one pass.
- **R3.** Tagger dates are the rig's clock, as before.

## Order

G3 with the #2096 stamp; then G1; then G2; then G4. Each is its own commit, in one stack, with its own tests. Both bound
scripts change before the campaign opens, never after.

## Guards

One failing test per table row above, a deletion probe for each check, and the six committed verdicts re-judged.
