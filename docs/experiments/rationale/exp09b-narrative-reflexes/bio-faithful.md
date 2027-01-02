# Exp 09b: bio-faithful lens (design review, 2026-12-30)

A separate reviewer read the drafts at `12f6205e6`. The report is kept as written; what was folded is in the
[prereg](../../exp09b_narrative_reflexes_prereg.md) and the [gate note](../../../plans/t3_9_rerun_gates_approach.md).

## Bio-faithful lens: Exp 09b (T3-9 re-run), HEAD 12f6205e6

**Verdict: no DO-NOT-BUILD, 7 SHOULD-FIX, 4 NIT.** The re-run is sound as a check that the shipped reflex path still works. The gates do not measure "below deliberation" or "learned avoidance". The draft's allowed wording is narrower than the row, but it uses bare biological words for something the code does not do. Fold findings 1–5 before the freeze. Findings 8–10 concern the row, not this run.

**How I checked:** I read the code, diffed it against Exp 09's executed commit (d00ac87a), and re-read the committed Exp 09 run log. No model, sim or test runs, and nothing edited.
**Rule slip:** two stdlib-only, read-only Python snippets over the committed data ran from the worktree with the normal HOME, not a scratch one. They imported no `maxim` code and wrote nothing.

### Findings about THIS re-run

**1. SHOULD-FIX: "the reflexes … habituated and sensitized" names the wrong quantity.**
- `_data/reflexes/humanoid.yaml::attack_flinch` responds with `damage_component` on the torso. The `intensity` that H4 and H5 read is the damage dealt, not a flinch and not felt pain.
- The repo already says so: the `embodiment/reflex.py` docstring ("Known layering debt") and `docs/plans/deferred/reflex_layering.md` ("attack_flinch does not flinch: it damages the torso"; "Row 9's own hypotheses encode the wrong layering"). The draft cites neither.
- **Fix, PARTIAL wording:** "In one session with Mistral 7B, keyword-matched text triggered the innate body responses. The damage each repeated match did fell with exposure count (the code's 'habituation'), and was scaled up on already-damaged parts (its 'sensitization')." Link `reflex_layering.md`.

**2. SHOULD-FIX: H4 does not separate habituation from weaker wording, and the draft only discloses this.**
- `scripts/o19_verdict.py::exp09_gates` compares the last and first `intensity` and never looks at `raw_intensity`.
- **False pass:** with no habituation at all, raw 0.15 → 0.05 passes, even at maximum sensitization.
- **The trigger is easy to hit by accident:** `_compute_raw_intensity` matches substrings, so "flight", "lightning" and "slightly" all count as "light" (0.05).
- **False fail:** with habituation intact, raw 0.15 → 0.25 at the third firing gives 0.156 or more, so H4 is NOT MET.
- Exp 09 itself was clean: raw was 0.15 at all 8 flinches, and all 9 enrichment traces had 0 NAc predictions, so there was no pre-emption.
- **Fix:** the log already holds what is needed. Pre-register a reported, non-gating line: `intensity / raw_intensity` for `attack_flinch`, first against last, plus the `predictions` count at each firing. Allow the habituation wording only if that ratio falls and predictions are 0 at those firings. Otherwise say "damage fell; cause not separated". Sensitization can only push this ratio up, so the check is conservative.

**3. SHOULD-FIX: a stimulus failure would be recorded as a broken mechanism.**
- Under the inherited table, H1, H4 or H5 NOT MET means FAIL, and T3-9 goes to BROKEN. The draft itself says the new format can change the narrator's text.
- If the narrator sends fewer than 3 attack texts, H4 fails although the reflexes were never exercised. "Says nothing about why" does not undo a BROKEN status.
- **Fix (owner decision, before data):** add an exposure condition to "Complete attempt". At least 3 texts reaching the agent under test must contain an `attack_flinch` keyword, each more than the 1.0 s cooldown apart, read from `enrichment_trace.cue_text` and never from reflex records. If missed, the attempt aborts as "not exposed".
- Keep one case as a real FAIL: exposed, but no reflex fired.

**4. SHOULD-FIX: the draft does not say that no gate tests "below deliberation".**
- H1 counts any `attack_flinch` record. It checks neither the source of the text nor the order relative to the LLM.
- Reflexes also run on the agent's own LLM output (`tools/narrative.py`'s think tool and `agent_loop.py`'s deliberation cycles). Those firings come after deliberation.
- In Exp 09, 8 of 9 firing events came from narration. The first preceded the agent's first deliberation record by about 20 s. The ninth (`fire_burn`, 79.6 s) came from the agent's own thought.
- **Fix:** report the count of firings by source (narration or agent's own thought), joined from `enrichment_trace`. State: "No gate tests whether a reflex fires before or without deliberation."

**5. SHOULD-FIX: "Other code … also changed" is too vague. Name what bears on the reflexes.**

Unchanged since d00ac87a:
- the intensity formula, its constants (0.3 and 0.5) and the cooldown and exposure logic in `ReflexRegistry.evaluate`
- `humanoid.yaml`
- `exp09_gates` as far as my filtered diff shows; I did not compare the whole function line by line

Changed, and able to move what a gate means:
- **#1123, the narrator's `damage_component` guide** (`DamageComponentTool.prompt_entry`). It now lists the body's real parts. The old guide suggested `wing`/`leg`/`arm`, which fail on this body. Successful narrator damage is therefore more likely, and it raises H5's factor without any reflex having caused the injury. Report the count of non-reflex `sim_sem_damage` lines before the deciding H5 record.
- **#1444, `enrich(evaluate_reflexes=_pfc_gate_passed)`.** A text can now leave an `enrichment_trace` without its reflexes being evaluated. A trace no longer implies a reflex opportunity, which matters for the fixes in 3 and 4.
- **`bio_enrichment.py::_query_nac`.** Matching moved from substrings to content keys. This can change which predictions feed pre-emption, and so H4.

**6. SHOULD-FIX: the chat-format statement is right but incomplete.**
- I found no reference to chat format or prompt style in `memory/`, `decisions/`, `embodiment/`, `integration/`, `similarity/`, `bridges/`, `salience/` or `proprioception/`. The format reaches bio systems only through the text the models write.
- The draft covers the narrator's text for H1, H2 and H4. It leaves out H5, which needs a firing on an already-damaged part, and it does not say that the agent's own format change reaches the reflexes through its thoughts.
- **Fix:** "No bio system reads the chat format. It acts only through text: the narrator's messages and the agent's own thoughts. Either can move H1, H2, H4, H5 and H7."

**7. SHOULD-FIX: this re-run fires a deferred plan's revive trigger, and the draft is silent.**
- `reflex_layering.md` trigger (c): "a behavioural-graduation row 9 re-run is scheduled for a reason other than the minor-version heartbeat". #2071 is such a reason. The plan calls that re-run the baseline to take before routes 2 or 3.
- **Fix:** one line saying the trigger fired, this run is that baseline, and nothing from the plan is built here.

**NIT A: H5's reconstruction is valid on current code.**
- The formula is still `raw × 1/(1+0.3n) × (1+0.5(1−integrity)) × (1−preemption)`, clamped. Only sensitization can exceed 1. Pre-emption and the clamp bias the estimate low.
- `n` matches the exposure count: both advance only when the reflex responded, `context_key` is never passed, and nothing in `src/` calls `reset_state`.
- Exp 09's 1.498 sits just under the formula's ceiling of 1.5, consistent with torso integrity at 0.
- The verdict script hard-codes 0.3, and I found no test tying it to `_HABITUATION_K`. Add an assertion.

**NIT B: H4 and H5 are close to arithmetic consequences of exposure.**
- With constant wording and no pre-emption, any third or later flinch is at most 0.9375 of the first.
- H5 passes on the first message that contains both attack and fire words. In Exp 09 that was `fire_burn` at 0.161, right after `attack_flinch` hit the torso.
- Say that a pass shows the composed path is wired and running, not a discovered behaviour.

**NIT C: H6 carries no information about reflexes.** `auto_attack` and `auto_damage` appear nowhere in `src/`, now or at d00ac87a. Only model-written text could produce them, and a hit would send the row to BROKEN. The base says the count does not show that all damage comes from reflexes. Add that a pass is expected by construction, and that a hit must be traced to its source.

**NIT D:** "sensitize" in the draft's Question carries the same problem as finding 1. Use the same wording there.

### Findings about the ROW's older claim

**8. SHOULD-FIX (row): "shape learned avoidance over repeated exposure (habituation + sensitization)" is unsupported by any gate.**
- No gate reads an avoidance action or a learned association. Habituation and sensitization are fixed formulas over a counter and body integrity.
- The only learned term is NAc pre-emption. In Exp 09 it had no input at any firing event (0 predictions at all 9).
- **Fix:** strike the clause, or mark it "not tested". The draft's "no statement about learning over sessions" should become "no statement about learning or avoidance", since within-session learning is untested too.

**9. SHOULD-FIX (row): "Reflexes fire below deliberation" is only partly true of the code.**
- On the percept path they run before the LLM call. But they run only if the deliberation gate passes: `agent_loop.py` passes `evaluate_reflexes=_pfc_gate_passed`, set by `ThoughtGate.should_think`. A refractory or low-scoring tick suppresses the reflex along with the thought.
- The `enrich` docstring says reflexes "stay behind the gate until #1178's L5 fix".
- **Fix:** "On percepts that pass the deliberation gate, reflexes run before the LLM call."

**10. SHOULD-FIX (row): PARTIAL restored by this run would sit beside the unchanged claim text.** The Claim cell would still read as earned. Narrow it in the same PR that records the result, using the wording from 1, 8 and 9.

### Direct answers

| Question | Answer |
|---|---|
| Do H1, H4, H5, H6 measure the words? | H1: keyword firing, yes; "below deliberation", no. H4: falling damage. H5: the injury-scaled damage factor, correctly. H6: nothing about reflexes. |
| Does the row go beyond the gates? | Yes, on "below deliberation" and on "learned avoidance". |
| Does the allowed wording stay inside the gates? | Mostly. "Habituated and sensitized" needs finding 1's wording. |
| Is H5's reconstruction valid now? | Yes. |
| Does H4 separate habituation from weaker wording? | No. The logged `raw_intensity` allows it. |
| Does the chat format touch a bio system? | Only through model-written text. The draft is right but omits H5 and the agent's-thought route. |
| Has reflex code changed what a gate means? | The core formula has not. Three neighbouring changes can (finding 5). |

**Overall: go after folding.** Findings 1, 4, 5, 6 and 7 are wording or reporting. Finding 2 adds a reported line and conditions the wording. Finding 3 changes the complete-attempt rule, so it needs the owner before the freeze.
