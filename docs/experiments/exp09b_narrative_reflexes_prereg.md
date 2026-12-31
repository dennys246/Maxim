# Exp 09b: narrative reflexes, in the model's own chat format (pre-registration, DRAFT 2 2026-12-30)

**Status: DRAFT. Not frozen. No run is approved.** The owner approved the two rules marked OWNER DECISION on
2026-12-30, before any data.

- **Campaign key / experiment:** `09b`; campaign table scope `09b_narrative_reflexes`.
- **Ledger row:** T3-9 (narrative percept reflexes), STALE since 2026-12-30 (#2071).
- **Question:** on current code, with a Mistral 7B narrator and agent each prompted in the model's own chat format, does
  the composed path still deliver keyword text to the innate reflexes, and do H1–H7 read as pre-registered?
- **Why a new experiment:** Exp 09's campaign closed on PARTIAL, and only an aborted campaign may be continued. The
  conditions below also change what counts as a complete attempt.
- **Base:** [Exp 09's pre-registration](protocols/exp09_rerun_2026-09-30_preregistration.md), bound by hash. Its goal,
  argv, environment, gates H1–H7 and attempt rules apply unchanged, except as stated here.
- **Ceiling:** PARTIAL (narrow). H3 is NOT MEASURED (#1026), so PASS cannot occur. Two parts of the row's claim have no
  gate at all: that reflexes act below deliberation, and that they shape learned avoidance.
- **Design review:** [confounding](rationale/exp09b-narrative-reflexes/confounding.md),
  [bio-faithful](rationale/exp09b-narrative-reflexes/bio-faithful.md).

## What the gates measure

- `attack_flinch` does not flinch: it damages the torso
  ([reflex_layering.md](../plans/deferred/reflex_layering.md)). The `intensity` that H4 and H5 read is that damage.
- H1 and H4 read `attack_flinch` only. H5 needs one record of any reflex. `startle` and `environment_cold` have no gate.
- H4 compares the last intensity with the first. It cannot tell a smaller response from a more mildly worded attack.
- H5 assumes the coded habituation formula and solves for the damage boost.
- H6 passes by construction: `src/` no longer contains either string. A hit must be traced to its source.
- With constant wording and no pre-emption, H4 follows from the formula at the third firing. A pass shows that the
  composed path is wired and running. It is not a discovered behaviour.
- **No gate tests whether a reflex fires before or without deliberation.**

## What is different from Exp 09

1. **The chat format.** Exp 09's server prompted Mistral in ChatML (inferred from its run log). Since #2071 the server
   uses the template in the model file. This is the reason for the run. No bio system reads the chat format. It acts
   only through text: the narrator's messages and the agent's own thoughts. Either can move H1, H2, H4, H5 and H7.
2. **Other code.** Everything merged since Exp 09's commit `d00ac87a` also changed. The reflex formula, its constants,
   the cooldown and `humanoid.yaml` did not. These did, and can move a gate:

| Change | Effect here |
|---|---|
| #1123, #873: the narrator's damage and sensor guides list this body's real parts | narrator damage can now succeed, which raises H5 without a reflex having caused the injury |
| #1124: how component integrity is stored | feeds the damage boost |
| #1444, #1447: recall and prediction matching by content keys | can change pre-emption, and so H1, H4 and H5 |
| #1444: reflexes are evaluated only when the deliberation gate passed | a cue in the log no longer implies a reflex opportunity |
| #1261: the narrator sees the agent's words | changes the stimulus |
| #1775: percept text reaches the log by shape only | cues are read from `enrichment_trace.cue_text` |

The run is not a comparison of two formats. No difference from Exp 09's numbers may be attributed to the format.

This run fires revive trigger (c) of [reflex_layering.md](../plans/deferred/reflex_layering.md) and is the baseline that
plan asks for. Nothing from the plan is built here.

## Complete attempt: added conditions

- The report passes the evidence gate's own checks (serving, session and model fields) and has `provenance_schema` 6 or
  later.
- Every model call was answered by `mistral-7b-instruct-v0.2.Q4_K_M.gguf`, SHA-256
  `3e0039fd0273fcbebb49228943b17831aadd55cbcbf56f0af00499be2040ccf9`, by the narrator and by the agent. Each has at
  least one recorded call, and the hash was taken before the calls (`local_file`, not `local_file_late`).
- Every model call's recorded chat format came from the model file (`model_file`, or `model_file_folded` when the
  template has no system role), and the run has one format. The source is chosen once, at server start.
- Every call went through the local server (`backend_kind` `peer`). The harness read the served model's name at least once,
  and no read failed or named another model between the first and the last good one.
- The row's copy of the run's record is whole and equals the report. The harness writes that copy, the command and the
  environment itself, so the judge treats a mismatch as an edited row and refuses the campaign.

The model file and the resolved chat format are also checked before the start marker, so a setup error costs no attempt.

**An attempt that misses one is aborted: it cannot decide.** None of these conditions reads a gate. Exp 09's inherited
`max_turns` condition does depend on what the models do.

**OWNER DECISION 1 (2026-12-30: strict).** When an aborted attempt committed its session files, H1, H2 and H4–H7 are still
read, and one that did not pass, or cannot be judged, bars every later attempt from supporting T3-9. Without this rule an operator could see a
bad result in an aborted attempt and simply run again. Session files without the report or the run log cannot be judged,
so they bar too: a run that dies after its files were copied can end the campaign. An attempt can also end with no files
committed although its temporary log can be read. So it always bars when it hit the harness's time limit, was stopped by
hand once the sim had started (the harness or the sim, a machine shutdown included), or split its run log (**owner,
2026-12-30**): one hung or stopped run ends the campaign. A sim killed for want of memory looks the same and bars too. So
that this does not happen by accident, a closed terminal, a lost connection or Ctrl-Z does not stop the run, and Ctrl-C
must be pressed a second time, 1 to 5 seconds after the first. **Not covered:** these abort the attempt and bar nothing
when no session files were committed: a sim that crashes or exits without its report, a harness that fails by itself (a
full disk), and a finished session the harness refuses to copy because it names the machine. An aborted attempt that names no files
must record an error of the harness's own; otherwise the judge refuses the campaign.

## Known before the run

- **Exp 09's result (2026-10-03): PARTIAL.** H1, H2 and H4–H7 passed. `attack_flinch` fired 8 times, 0.150 falling to
  0.073. H5's bound was 1.498. All 41 reflex records follow the formula, with no pre-emption, and the narrator nearly
  repeated the goal text each turn. **A PARTIAL is therefore the expected result, and weak new evidence about the
  reflex arithmetic.**
- The gates were fixed by the 2026-09-30 document, before that result.
- The disclosures in Exp 09's pre-registration still hold: H2 depends on the narrator's wording, H1 and H4 can fire
  from the agent's own reasoning, and H4 depends on how strongly attacks are worded.
- Intensity words match inside other words: "light" also matches "slight" and "flight", and sets an attack to 0.05.

## What the result may say

**OWNER DECISION 2 (2026-12-30: split the FAIL reading).** On working code H4 can fail because of the narrator's wording
alone, so a FAIL does not always show a broken reflex. The gates stay as they are. The judge also computes one reading,
frozen before data. A FAIL is a **mechanism failure** when at least one of these holds:

- (a) at least 3 cues reached the agent with the deliberation gate passed and no prediction present, each containing an
  `attack_flinch` keyword and more than the 1.0 s cooldown after the last one counted, but `attack_flinch`
  fired fewer than 3 times in all;
- (b) H4 is not met with at least 3 `attack_flinch` firings, although the first and last `raw_intensity` are equal and no prediction was
  present at either;
- (c) H5 is not met, although a reflex fired again on a part the log shows as damaged enough for the formula to clear
  H5's rounding margin, with no prediction present;
- (d) H6 is not met, and a hit lies outside model-written text: in a field name, an event or subsystem name, or a reflex
  record. Anywhere else, a log line can carry the narrator's or the agent's words.

Any other FAIL is a **stimulus failure**. The attempt still decides and there is no retry. Cues are read from
`enrichment_trace.cue_text`, never from reflex records.
"The deliberation gate passed" is the trace's own `reflexes_evaluated` field (added for this run). "The log shows as damaged" is read from the firing's own damage line (what was left plus what it removed), because a
narrator can restore a part without logging damage. A cue counts as
"more than 1.0 s" after another only above 1.1 s, because the log's time is rounded and is taken just before the reflex
reads its clock. A cue with a prediction present is not counted,
because Maxim may suppress the reflex on purpose when it already predicts the harm (**owner, 2026-12-30, before any
data**). The judge's copies of
the keywords, the cooldown and the two constants are pinned to the code by a test.

| Verdict | T3-9 | Allowed wording |
|---|---|---|
| PARTIAL | PARTIAL (narrow) | "In one session with Mistral 7B, keyword-matched text triggered the innate body responses. The logged damage of `attack_flinch` was lower at its last firing than at its first. At least one repeated response was consistent with the coded boost on already-damaged parts. Whether reflexes act below deliberation, and whether they shape learned avoidance, was not tested." |
| FAIL, mechanism | BROKEN | names the gate and the reading that failed |
| FAIL, stimulus | stays STALE | "the session did not exercise the reflexes enough to judge them" |
| ABORT (3 attempts) | stays STALE | nothing about reflexes |

STALE and BROKEN both block a release, so the split opens no way around one.

"The damage fell with exposure count (the code's 'habituation')" may be added only if `intensity / raw_intensity` for
`attack_flinch` fell from first to last and no prediction was present at those firings. Otherwise: "the damage fell;
the cause is not separated".

One session of one model supports no rate, no comparison and no statement about learning or avoidance. The PR that
records the result also narrows T3-9's Claim cell: the learned-avoidance clause becomes "not tested", and "below
deliberation" becomes "on percepts that pass the deliberation gate, reflexes run before the model call".

## Reported, never gating

For each firing: whether its text came with the goal (a think-tool thought does not; a turn's input and the agent's
later reasoning in that turn do), `raw_intensity`, `intensity / raw_intensity` and the
number of predictions present. Also the number of damage lines not caused by a reflex before H5's deciding record.
