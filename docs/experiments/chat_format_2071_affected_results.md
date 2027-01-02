# Results produced with the wrong chat format (#2071)

**Written 2026-12-29. The owner's decisions on each result are below. No recorded number changes; one ledger
status does: T3-9 goes to STALE.**

Until #2071 was fixed, every model server Maxim started was told to use ChatML. A model trained on another format got
its prompts in markers it did not know. Qwen models are ChatML, so their results are not affected. A model run inside
Maxim's own process gets its prompt from the profile's declared style, so it is not affected when that style is right.
It is not right for R1-Distill-Qwen: Exp 37's setup declares it as ChatML, so that model got ChatML either way.

"Spawned" below means the run used a server Maxim started, so the model was prompted in ChatML.

| Result | Model | How it was served | Evidence |
|---|---|---|---|
| [Exp 63c](exp63c_scripted_recall_prereg.md) (T1-16) | Mistral-7B v0.2 | **Spawned** | run log: :8100 refused at start; `report.json`: endpoint 127.0.0.1:8100, `identity_source: local_file` |
| [Exp 63b](exp63b_carried_recall_prereg.md) | Mistral-7B v0.2 | **Spawned** | the same stamps |
| [Exp 63](exp63_carried_recall_prereg.md) | Mistral-7B v0.2 | **Spawned** (inferred) | :8100 refused at start, then a peer backend on it; no `llm_calls` stamp |
| Exp 09 re-runs (2026-09-24, O19) | Mistral-7B | **Spawned** (inferred) | the same pattern; 09-24 ended `planning_failed` |
| Exp 10 re-runs (2026-09-27, O19) | Mistral-7B | **Spawned** (inferred) | the same pattern; 09-27, the first O19 run and one of the three later O19 runs ended `planning_failed` |
| 1.1 Sim-Short heartbeat, Exp 09/10 (2026-08-18/19) | Mistral-7B | **Spawned** | the ledger walk names the auto-spawn topology |
| [Exp 37](37_cross_model_results.md) Mistral-Small-24B | Mistral-Small-24B-2501 | Not recorded; spawned is likely | ran on the leader; rows stamp only the model name |
| [Exp 37](37_cross_model_results.md) R1-Distill-Qwen-32B | DeepSeek format | **ChatML either way**, by its documented setup | the setup registers the model with `--chat-format chatml`, which both ways of serving it used |
| Exp 38 R1-Distill-Qwen-32B | DeepSeek format | Not recorded; ChatML is likely | "local"; no serving stamp, and the profile it used is not recorded |
| [Hippocampal recall 2026-04-06](hippocampal_recall_run_notes.md) | Mistral-7B as the agent | Not recorded | "self-hosted, same leader" |
| [Exp 48](48_cradle_mother_seam.md) as published | "mistral-7b" narrator | Not recorded | the harness turned auto-spawn off, but the write-up says the file was not on that machine |
| Exp 48 1.1 heartbeat and bisect runs | Mistral-7B narrator | In process: not affected | `_LlamaCppBackend` in the sampled reports |
| [Exp 52](52_nurture.md) Phase B and [Exp 54](54_nurture_reachy_body.md) Phase A | Mistral-7B narrator | In process: not affected | every `lane_decisions` row: auto-spawn off, no remote URL |
| Exp 52 D53 re-run | Mistral-7B narrator | In process (inferred) | the same harness; no lane record committed |

## What this can and can't have changed

- **Comparisons within one model** (agent with memory against agent without) used one format in every arm, so the format
  does not separate the arms. It may still have changed how well the model followed its prompt.
- **Comparisons across models** are confounded: Qwen got its own format and the others did not. This touches two readings
  of Exp 37: "reasoning amplifies substrate" (R1-Distill against Qwen-32B) and the ceiling at Mistral-Small-24B.
- **T1-16** is judged on which stored memories a fixed script brings back, not on the quality of the model's replies. Its
  records do include the agent's own replies, so the format is not proven irrelevant. The claim stands for the setup as it
  ran; a re-run on current code sends a different prompt.

## Decision (owner, 2026-12-29)

The rows for T3-9 and for one affected model alone were decided on 2026-12-30 (UTC).

| Result | Decision |
|---|---|
| Exp 63, 63b, 63c (T1-16) | **Stands**, with the note above: it holds for the setup as it ran. |
| Exp 37, comparisons between models | **Not cited until re-run.** This covers "reasoning amplifies substrate", the Mistral-24B ceiling and the "Goldilocks" band drawn across models. |
| Exp 37, results within R1-Distill alone or Mistral-24B alone (such as R1's Wire-A ablation) | **Not cited until re-run.** |
| Exp 38, R1-Distill | **Not cited until re-run.** |
| Exp 09/10 re-runs, 1.1 Sim-Short heartbeat, hippocampal recall 2026-04-06, Exp 48 as first published | **Kept as a record, not used as new evidence.** The O19 Exp 09 re-run was the only evidence for T3-9's PARTIAL, so **T3-9 is STALE until re-run** on the fixed format. |
| Exp 48 heartbeat and bisect runs, Exp 52 (its D53 re-run: inferred), Exp 54 Phase A | Not affected. |

Exp 37's Qwen results are not touched by this, Qwen-14B against Qwen-32B included: both got their own format. They keep
[L8](../limits/README.md)'s caveat. No re-run of the results
above is scheduled yet ([outstanding.md](../plans/outstanding.md), O15); B4, the owed Exp 37 re-test, does not cover the comparisons
between models. How 1.3.8 handles T3-9 is an open owner decision (O24).
