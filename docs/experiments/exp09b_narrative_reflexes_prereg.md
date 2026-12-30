# Exp 09b: narrative reflexes, in the model's own chat format (pre-registration, DRAFT 2026-12-30)

**Scope:** `09b_narrative_reflexes`

**Status: DRAFT. Not frozen. No run is approved.**

- **Ledger row:** T3-9 (narrative percept reflexes), STALE since 2026-12-30 (#2071).
- **Question:** do the reflexes still fire, habituate and sensitize as Exp 09 recorded when the model is prompted in its
  own chat format?
- **Why a new experiment:** Exp 09's campaign closed on PARTIAL, and only an aborted campaign may be continued. The
  condition below also changes what counts as a complete attempt.
- **Base:** [Exp 09's pre-registration](protocols/exp09_rerun_2026-09-30_preregistration.md), bound by hash. Its goal,
  argv, environment, gates H1–H7, attempt rules and verdict table apply unchanged, except as stated here.
- **Ceiling:** PARTIAL. H3 is NOT MEASURED (#1026), so PASS cannot occur.

## What is different from Exp 09

1. **The chat format.** Exp 09's server prompted Mistral in ChatML. Since #2071 the server uses the template in the
   model file. This is the reason for the run.
2. **Other code.** Everything merged since 2026-10-03 also changed. The run is not a comparison of two formats, and no
   difference from Exp 09's numbers may be attributed to the format.

## Complete attempt: added conditions

- The report passes the evidence gate's own checks (serving, session and model fields).
- Every model call was answered by `mistral-7b-instruct-v0.2.Q4_K_M.gguf`, SHA-256
  `3e0039fd0273fcbebb49228943b17831aadd55cbcbf56f0af00499be2040ccf9`, by the narrator and by the agent.
- Every model call's recorded chat format came from the model file (`model_file` or `model_file_folded`), and there is
  only one format in the run.

An attempt that misses one is aborted, never judged.

## Known before the run

- Exp 09's result (2026-10-03): PARTIAL. The gates are fixed by the 2026-09-30 document, before that result.
- The disclosures in Exp 09's pre-registration still hold: H2 depends on the narrator's wording, H1 and H4 can fire
  from the agent's own reasoning, and H4 depends on how strongly attacks are worded.
- The narrator is the same model, so its format changed too. Its text is the stimulus. A change in what it writes can
  move H1, H2 and H4 without any change in the reflexes.

## What the result may say

| Verdict | T3-9 | Allowed wording |
|---|---|---|
| PARTIAL | PARTIAL (narrow) | "In one session with Mistral 7B, the reflexes fired on keywords, habituated and sensitized." |
| FAIL | BROKEN | names the gate that failed; says nothing about why |
| ABORT (3 attempts) | stays STALE | nothing about reflexes |

One session of one model supports no rate, no comparison and no statement about learning over sessions.
