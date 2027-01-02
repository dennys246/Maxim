## Confounding + statistics lens: recall experiment and the cross-dimension table

Verdict: the recall dimension as written is DO-NOT-BUILD on three counts. Each has a small fix, and the rest of the plan stands with the SHOULD-FIX items.

Sources: everything cited is `origin/main` except the B4 v7 draft in `.handoffs`.

### DO-NOT-BUILD

**D1. The paraphrase half is decided by construction against `full`.**
- Maxim's cue path ranks by stemmed-key overlap, then recency. Exp 63c says so in §Claim and lists "retrieval from a cue that does not share the plant's words (paraphrase or meaning)" under Not claimed; its ledger wording is "content-key overlap, not meaning". `rationale/exp63c-scripted-recall/bio-faithful.md` says the same ("credits a shared word, not a shared…").
- A notes file sits whole in the prompt, so the LLM handles the paraphrase itself. A zero-overlap paraphrase therefore tests "keyword index vs text in context", and the paraphrase writer's overlap level picks the winner.
- Fix: make cue-to-fact key overlap a measured factor, computed with `memory/text.py::key_tokens`, in bins (full / partial / zero non-goal keys). Report the zero bin as a boundary row, forecast in advance as an expected loss.

**D2. "Load above notebook capacity" is decided by construction for `full`.**
- The 256-token cap is a designer constant (B4 v7 §Notes, NA3), and Maxim's store is unbounded. This is the E1 v1 fault (`e1_conflict_prereg.md` §Why: "argmax is a function of designer constants").
- Below the cap both arms hit the ceiling; above it notes must lose. A single load measures the cap.
- Fix: sweep load L across the cap (for example about 0.5×, 1×, 2×, 4× of what 256 tokens holds, measured in Stage 1c). Primary endpoint is the curve; the below-cap point must be reported.
- Add a rendered-budget parity rule. `full` renders at most 3 episodes and 5 concepts per turn (`docs/agents/bio-memory.md`, the activation invariant), so record memory tokens rendered per probe turn per arm. Options for the owner: (a) cap fixed at 256 for all loads; (b) cap matched to `full`'s measured rendered memory tokens; (c) both as two notes arms.

**D3. "Extending Exp 63c" does not give an answer-level comparison, and the plan doesn't say whether this is T1-16's owed floor.**
- 63c's gate (R3d) is a displacement inside the ranker, on one 8-turn resume, n = 1. Its outcome note says the 4 of 4 was "close to guaranteed by design", and completion "uses designer-chosen answer keys and is not a selection claim".
- `bare_llm` and `llm_notes` have no ranker, so the only common endpoint is the answer. That is a new claim, owing all four lenses per 63c §Not claimed and `DESIGN_REVIEW.md`.
- T1-16 carries "floor: not measured, owed at B3 (`bare_llm`, `llm_notes`; a loss moves the row to `PARTIAL`)". The prereg must state, before data, whether this run discharges that. Recommended: yes for the full-overlap bin only, since that is T1-16's claim.

### SHOULD-FIX

**S1. Priors control.** `bare_llm` is necessary but not sufficient. Use generated arbitrary facts (B4 v7's seeded generator pattern), counterbalance each answer across blocks, and require the `bare_llm` rate near chance as an instrument gate. Above that, the block is void, not a win. 63c's dungeon facts are guessable ("knife under a mattress").

**S2. Distractors.** They must share cue keys with the target. 63c forbade that ("no cue shares a key with another phase-1 line"), which is why its result was near-guaranteed. Also add never-planted probes to measure false recall, so an arm can't win by always answering.

**S3. Paraphrase authorship.** Not the model under test, and not written after seeing outputs. Use fixed templates from the generator, pinned before the pilot, with overlap measured rather than asserted.

**S4. Grading.** Reuse B4 v7's word list plus blind human sample with published agreement (NA2). Exact answer keys under-score paraphrased answers, and that bias would differ by arm.

**S5. One notes arm across the table.**
- B4 v7's notes prompt is task-shaped ("what happened with each thing you used, and what you plan to do next time"). It is tuned on development scenes, graded on notes content only, with a held-out bar of 27 of 32. It would sandbag fact recall.
- Recommended: keep the same skeleton, cap, placement, temperature 0, and the same tuning protocol (equal rounds, a held-out check on fresh facts, never the test facts). Allow a pinned task slot, and label the table "same protocol, task slot differs".
- Byte-identical is the alternative; it is an owner decision.

**S6. Leakage.**
- 63c's scripted path makes no narrator call, so use it. Whether the bare loop (#1352) accepts `--sim-script` is UNVERIFIED.
- `baseline_floors.md` requires a non-resumed narrator and "#845 recall held equal or ablated".
- If `full` gets one resume, notes must be written once, at the session-1 end, by a separate call, as in B4.

**S7. One verdict vocabulary.**
- B4 uses `FLOORS_BEATEN` / `ISOLATED_FLOOR_MATCHED` / `NOT_ISOLATED` / `INCONCLUSIVE` / `NO_HEADROOM` / `INCOMPLETE`, with margin 0.15 on G1 and G4a only. E1 uses an intersection-union over two DVs. A second win/tie/loss label will contradict them: a B4 row 6 could read "win" against one notes arm.
- Fix: each cell prints the prereg's frozen verdict verbatim, as T-definitions already require ("§Outcome leads with the frozen status verbatim"), plus estimate and interval. The win/tie/loss gloss is derived by a mapping frozen in each prereg.
- "Tie" is only available where an equivalence margin was pre-declared. Elsewhere a CI spanning zero is "inconclusive", never "tie".

**S8. Multiplicity.** No composite score means no cross-row correction is needed, if the table says each row's error rate is its own. Within recall, declare one primary contrast family (`full` − `llm_notes` per overlap bin across loads); everything else is descriptive.

**S9. Cross-row comparability.** The table needs per-row columns: model, mode, body, n, ledger status.
- B4 is single-decision mode, with the thought gate off, on one generated template.
- E1 is LLM-free on a variant body (OE2).
- Exp 60/61/62 are PARTIAL, two of them analytical with no rig run (`baseline_floors.md`, owner decision 2026-10-15).
- B4's cost is not shipped Maxim's cost. Label it "cost under the test protocol", and never sum or rank across rows.

**S10. Pairing.** Use B4's pattern: a block is one fact set plus cues shared by all arms, with per-request seeds. Identifiable: the arm difference averaged over stimuli and sampling. Not identifiable: generality across models, or per-block sampling variance without replicates.

### NIT

- `maxim_notes` in recall separates store from prompt scaffold (B4's G4a logic). Cheap to add, recommended.
- Report abstain / no-answer per arm, as B4 does with participation.

### Recall skeleton

- **Arms:** `bare_llm`, `llm_notes`, `maxim_notes`, `full`.
- **Factors (within block):** load L (sweep across cap) × cue overlap (full / partial / zero) × probe type (planted / never-planted).
- **Primary endpoint:** block-mean answer accuracy, paired `full` − `llm_notes`, per overlap bin, as a curve over L.
- **Controls:** `bare_llm` near chance; never-planted false-recall rate; rendered memory tokens per arm; notes-content accuracy.

**Owner decisions:** L levels; cap rule (D2 a/b/c); equivalence margin; block count; model(s); notes task slot; whether this discharges T1-16's B3 floor; chance ceiling for `bare_llm`.

### Illustrative 95% half-widths, paired difference

Assumptions: t interval over blocks, all arms on the same blocks, computed offline this session.
- Left columns: one binary probe per block at true difference 0, with discordant fraction 0.2 / 0.4 / 0.6.
- Right columns: block-mean score with SD of the paired block difference 0.15 / 0.25 / 0.35. These SDs are assumed, not measured.

| Blocks | Binary, disc 0.2 | 0.4 | 0.6 | Block-mean, SD 0.15 | 0.25 | 0.35 |
|---|---|---|---|---|---|---|
| 24 | ±0.19 | ±0.27 | ±0.33 | ±0.06 | ±0.11 | ±0.15 |
| 48 | ±0.13 | ±0.18 | ±0.23 | ±0.04 | ±0.07 | ±0.10 |
| 96 | ±0.09 | ±0.13 | ±0.16 | ±0.03 | ±0.05 | ±0.07 |
| 192 | ±0.06 | ±0.09 | ±0.11 | ±0.02 | ±0.04 | ±0.05 |

Several probes per block buy much more than more blocks. An equivalence margin must exceed the half-width to ever yield "tie"; B4 chose 0.15 against about ±0.10 for that reason.

### Interpreted or assumed

- I read "extending Exp 63c" as reusing its scripted-stimulus path, not its gate.
- I assumed the recall run uses one resume and a local model.
- E1 was read at DRAFT v2 and B4 at the v7 draft; neither is frozen.
- I did not read harness code, so claims about what `full` renders rest on the brief's text.
