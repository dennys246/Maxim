# Exp 09b: confounding lens (design review, 2026-12-30)

A separate reviewer read the drafts at `12f6205e6`. The report is kept as written; what was folded is in the
[prereg](../../exp09b_narrative_reflexes_prereg.md) and the [gate note](../../../plans/t3_9_rerun_gates_approach.md).

CONFOUNDING LENS: exp09b_narrative_reflexes_prereg.md (read at 12f6205e6)

**VERDICT: DO-NOT-BUILD as drafted. One blocker (finding 1).** It needs one mapping rule, not a new design. With 1 folded and the wording in 2-7 fixed, I would clear it. The H1-H7 gates can stay unchanged.

I read the committed bytes and ran one probe in scratch HOME: the current `ReflexRegistry` and shipped `humanoid.yaml`, fed to `exp09_gates`, with a stand-in damage tool. No model, sim or test suite was run, and the repo is untouched.

### What I verified
- **Verdict numbers match the log.** `attack_flinch` fired 8 times, 0.150 -> 0.073; H5 bound 1.498333 (`fire_burn`, n=7); 25 SEM_DAMAGE lines (8 attack, 9 fire, 8 impact).
- **All 41 `sim_reflex` records follow the closed formula.** Each equals `raw / (1+0.3n) * (1+0.5(1-integrity))` to 3 dp, with zero pre-emption. The session added only which keywords arrived, and when.
- **The stimulus was nearly the goal text every turn.** From turn 2 the narrator repeated it almost verbatim. All 8 `attack_flinch` firings came from narration; 1 of 41 firings (`fire_burn`, in the enrichment just before the `think` action) came from the agent's own text.
- **The gates predate the result.** The base prereg's blob, 82008f77, matches the one bound in Exp 09's verdict. Its last commit is 2026-10-02 19:57 -0600; the run started about 23:02.

### Findings

**1. DO-NOT-BUILD: FAIL -> BROKEN can fire while the reflexes work correctly.**
H4 compares the last intensity with the first and ignores `raw_intensity`. `_compute_raw_intensity` matches substrings, so "light" (also inside "slight" or "flight") scales an attack to 0.05. Probe results on current reflex code:

| Narration | attack_flinch | Verdict |
|---|---|---|
| "In the dim light the dragon attacks..." on turn 1, then Exp 09's narration x7 | 0.05, 0.121 ... 0.073 | FAIL (H4) |
| Same narration twice, then "devastating blow" | 0.15, 0.133, 0.242 | FAIL (H4) |
| "attacks" on turns 1-2 only, then "breathes fire" x6 | 2 points | FAIL (H4) |
| Exp 09's narration x8 | 0.150 -> 0.073 | PARTIAL |

- With constant raw intensity, no pre-emption and undamaged parts at the start, H4 cannot fail once there are 3 firings (1.5/1.6 < 1). So on working code, an H4 failure mostly reports the narrator's wording.
- The new chat format may well make the narrator vary its wording more, which raises this risk.
- "Says nothing about why" does not repair a BROKEN status.

*Smallest fix:* keep the gates and split only the ledger mapping, computed by the judge and frozen before data. FAIL -> BROKEN only if one of these holds:
- (a) at least 3 agent cues, spaced beyond the cooldown and with the PFC gate passed, contained an `attack_flinch` keyword, but fewer than 3 firings followed;
- (b) H4 is not met although first and last `raw_intensity` are equal;
- (c) H5 is not met although a reflex fired again on an already damaged part, with no pre-emption;
- (d) H6 is not met.

Any other FAIL is "FAIL, stimulus insufficient": the row stays STALE, the attempt still decides, and there is no retry. STALE and BROKEN both block a release, so this opens no escape route. The cue text is available: `enrichment_trace.cue_text` is in 63b's logs. The trace does not say whether the gate passed, so (a) also needs the `sim_pre_deliberation` line.

*Alternative (owner decision):* a scripted narrator via `--sim-script`, as Exp 63c did for the same problem. It removes the confound, but it is a different experiment.

**2. SHOULD-FIX: the question implies a causal path that does not exist.**
`ReflexRegistry.evaluate` takes text, predictions, integrity and the clock. It is independent of the prompt format, but not of the model's output, because the narrator's text is the stimulus. A pass therefore cannot show the reflexes "survive" the right format, and a fail cannot implicate it.
*Fix:* restate the question as: "On current code, with a Mistral narrator and agent in the model's own format, does the composed path still deliver keyword text to the reflexes, and do H1-H7 read as pre-registered?" Add: "The format can reach the gates only through the text the narrator and agent write, and what the agent learns from it."

**3. SHOULD-FIX: the PARTIAL wording claims more than the gates show.**
- H1 and H4 read only `attack_flinch`. H5 needs one record of any reflex. `startle` and `environment_cold` have no gate of their own.
- H4 does not isolate habituation. With habituation set to 0 and a 0.64-confidence negative prediction from turn 4, H4 still passed and the verdict was PARTIAL.
- H5 assumes the habituation formula: it multiplies by (1+0.3n). With habituation at 0, its bound read 4.64.

*Fix:* "In one session with Mistral 7B, `attack_flinch` fired on keywords, its logged intensity was lower at the last firing than at the first, and at least one reflex's logged intensity was consistent with a damage boost, assuming the coded habituation formula."

**4. SHOULD-FIX: PARTIAL (narrow) is justified, but the stated reason is incomplete.**
The draft names only H3. No gate tests two other parts of the row's claim: "fire below deliberation" (the loop's percept path runs reflexes only when `_pfc_gate_passed`) and "shape learned avoidance" (no avoidance measure).
*Fix:* list both as untested in the Ceiling line and the ledger text.

**5. SHOULD-FIX: the disclosure of Exp 09's result is honest but too thin.**
Freezing after the result is acceptable, because the gates predate it and the added conditions read only serving stamps. But the draft says only "PARTIAL".
*Fix:* state that H1, H2 and H4-H7 all passed, the values above, that all 41 records follow the formula, and that the narrator nearly repeated the goal. Then say: "A PARTIAL is therefore the expected result and weak new evidence about the reflex arithmetic."

**6. SHOULD-FIX: "Other code" hides changes that touch this measurement.**
The draft lists two numbered differences, plus the narrator's format further down. The blanket sentence is true (784 non-merge commits touch `src/` since d00ac87a), but the base prereg named its changes. `reflex.py`'s arithmetic and the reflex YAMLs did not change. These did, and should be named:
- **#1123 (0a527c3c4), #873 (ada298a28):** the narrator's damage and sensor guides now list this body's real parts, and a wrong part fails. Exp 09's narrator made no damage call; one now would lower integrity (H5) and add negative links.
- **#1124 (c767c8d9b):** how component integrity is stored and derived, which feeds sensitization.
- **Recall and NAc keyword matching (#1444/#1447, eeb90de7d):** changes which predictions reach pre-emption. Pre-emption was zero in Exp 09; if it now occurs it can suppress firings, lower H4 and pull H5 down.
- **#1261 (d47936e27):** the narrator now sees the agent's words.
- **#1775 (1e2b6baad, 3144d43b9):** percept text reaches the run log by shape only. Stimulus checks must use `cue_text`; Exp 09's method no longer works.

**7. SHOULD-FIX: "aborted, never judged" is not accurate, and the leak bar is missing from the prereg.**
- *Can the added conditions select on the outcome?* I found no direct route: they read serving, session and model stamps, never a gate. The inherited `finish_reason == "max_turns"` condition does depend on model behaviour.
- The real protection is `within_campaign_leaks`, which does run the gates on aborted attempts and bars a later attempt from supporting the row. Only the approach note mentions it.
- `LEAK_GATES`, `_gate_passes` and `judge` are keyed by experiment id. Without `09b` entries, `_gate_passes` and `judge` refuse and `LEAK_GATES` raises a KeyError.

*Fix:* write "aborted: it cannot decide. Its committed gates are still read, and a failed one bars every later attempt from supporting T3-9 (row stays STALE)." List the `09b` entries in G4.

**8. NIT: an inference is stated as fact.** "Exp 09's server prompted Mistral in ChatML" should say "(inferred from its run log)", as `chat_format_2071_affected_results.md` and the ledger do.

**9. NIT: "own chat format" may be the folded variant.** If the server logs `model_file_folded`, the system text was folded by Maxim's wrapper around the file's template. The source is chosen once per server start, so "one format only" should not abort on conversation content. Say which source is expected.

**10. NIT: report these, never gate on them:** per firing, the source (narration or agent text), `raw_intensity`, and any narrator-issued damage.

### Not checked
The full composed path on current code (my probe used a stand-in for the body and damage tool), the rig, and the other three lenses' areas beyond the `09b` table entries.
