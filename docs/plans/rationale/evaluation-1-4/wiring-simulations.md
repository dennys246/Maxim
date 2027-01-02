SIMULATIONS LENS (wiring) — design review of the T4b plan. All reads are origin/main @ c8662d704 unless marked.

## 1. What exists today
- Exp 63c is run by `scripts/o19_rerun.py` and judged by `scripts/o19_verdict.py`: two 8-turn `maxim --sim --sim-script` phases, scripted lines (no narrator calls), live AUT, mistral-7b at n_ctx 8192 on the rig. It scores RETRIEVAL only: R3d reads `enrichment_trace` ids, and "completion" reads the surfaced record's tokens. The agent's answer is never read (`docs/experiments/exp63c_scripted_recall_prereg.md` §Gates, §Report).
- The ranker is pure content-token overlap: `src/maxim/memory/hippocampus_retrieval.py::_rank_by_relevance` drops any record sharing no stemmed key with the query and breaks ties on recency. There is no synonym or embedding step, and the graph path is documented inert (`src/maxim/integration/bio_enrichment.py::_query_hippocampus_traced`).
- Bare and notes arms: only B2 PR 1 (`src/maxim/turn/`) is merged. There is no `src/maxim/baselines/`, no `--aut-stack`, no notes code. `scripts/_b4_block.py::RUNNABLE_ARMS` is `("A", "B")`, and `scripts/benchmark_cross_session.py::_b4_goal` raises for the bare arms.
- `start_simulation_mode` is pinned at 914 lines against the T0 cap of 200 (`src/maxim/utils/function_length_baseline.json`, `scripts/release_gates.json`). B2's entry condition, that decomposition having landed, is unmet (`docs/plans/baseline_floors.md` §Stages B2).
- Every sim `report.json` carries machine provenance (code hash, tree digest, per-role n_ctx, `run_evidence`, serving identity) via `src/maxim/simulation/report.py::run_provenance`. Only `aut_model_attribution` stays `not_established`.

## 2. Findings

**F1 — DO-NOT-BUILD as worded: "extending Exp 63c" is a new claim, and it moves T1-16.**
- 63c's §Not claimed excludes paraphrase cues, and says a right-memory selection claim "is new and owes four lenses". Answer-level scoring across arms is that claim.
- T1-16's floor is "owed at B3 (`bare_llm`, `llm_notes`; a loss moves the row to PARTIAL)" (63c outcome header; `docs/plans/roadmap_1_4.md` L852). Literal-cue recall with those arms is that floor, whether the plan says so or not.
- Change: write it as a new experiment with its own prereg and all four lenses. State in the prereg whether it discharges T1-16's floor.

**F2 — DO-NOT-BUILD the paraphrase cell without a stated forecast: `full` is structurally near zero there.**
- A paraphrased cue with no shared stemmed key scores nothing on the cue path.
- If the cue carries a goal word, every goal-bearing record ties and recency wins, so new records surface, not the carried fact (63c's own echo and starvation analysis).
- Only three memories are ever rendered (`summaries[:3]`; `_activate_rendered`).
- `llm_notes` puts the notes in the prompt and the model reads paraphrase for free. Expect a loss to notes below notebook capacity and a win only above it.
- Change: run 63c's offline power-replay method on the new script before freeze, and forecast each cell (literal/paraphrase × under/over capacity). A `full` loss that equals the ranker's spec should be labelled as such, not reported as a surprise.

**F3 — SHOULD-FIX: "runs first, doubles as shakedown" collides with B4 v7's order.**
- B4 tunes the notes prompt in Stage 1c, after F0, and F0 fixes the number of tuning rounds. Its task slot is B4-specific ("what happened with each thing you used").
- A recall experiment needs a fact-keeping notes prompt. That is a second tuned prompt, or an untuned floor that is "too easy to beat" (B4 §Notes).
- B4 also fixes a per-request seed, a decision temperature above zero, notes at temperature 0, and Qwen2.5-14B on the Linux leader. 63c is mistral-7b on the rig.
- Change: the recall prereg declares its own notes prompt, tuning budget and model. Build the arms once, to B4's prerequisite row, and have recall consume them. Recall results must never feed B4's Stage 1c, F0 or F1.

**F4 — SHOULD-FIX: parity is not wired today.**
- Temperature 0.3 is hard-coded at `src/maxim/agents/llm_worker.py` (both `_call_llm_with_timeout` calls).
- A seed is honoured only by the in-process llama backend; an owned local server is spawned without `--seed` (`src/maxim/models/language/router.py::_served_call_for` docstring).
- Change: the recall run depends on B4's "sampler settings + per-request seed in both loops" prerequisite. Otherwise label its rows "unseeded, temperature 0.3" in the table.

**F5 — SHOULD-FIX: "same context budget" is undefined.**
- `full` renders at most three recalled records per turn from an unbounded store. The notes arm has a 256-token whole-session cap (B4 NA3, sized for two sources).
- In a capacity-load design the cap decides the result.
- Change: report rendered memory tokens per turn beside notes tokens, and pin the cap and fact loads in the prereg as owner decisions.

**F6 — SHOULD-FIX: answer scoring needs a new instrument and arm-neutral inputs.**
- The 63c judge keys on `enrichment_trace`, which bare and notes arms will not emit.
- `report.response_texts` is capped at 10 items of 500 characters (`src/maxim/simulation/report.py::_tool_usage`, `build_report`), so it cannot be the source.
- Change: score the per-turn utterance from `actions.jsonl` against answer keys via `key_tokens`, identically in every arm. Keep the retrieval trace as a `full`-only descriptive column.

**F7 — SHOULD-FIX: the cost/reliability dimension needs one report shape.**
- `cost_usd`, the token triples, `duration_s`, `finish_reason` and typed aborts are built by the orchestrator's `build_report`.
- A bare loop outside it yields the same shape only if it enters at the AUT seam (`docs/plans/b2_bare_llm_approach.md` finding 8; `baseline_floors.md` "What the dive changed").
- Change: T4b's cost row requires every arm's report to come from the same `build_report` path. Rows ending in `SIMULATION_ABORT_FINISH_REASONS` count as failures, never data.
- UNVERIFIED: that local-model token totals are non-zero end to end. The peer backend reads `usage.prompt_tokens`, but I did not trace it into `CostTracker.get_session_tokens`.

**F8 — NIT: topology and harness rules.**
- A new spawner must satisfy `scripts/lint_harness_provenance.py` family 1: `assert_repo_interpreter`, `executed_code_provenance(out_path=)`, `MAXIM_HARNESS_RUN_ID`, `find_own_report`, `sim_evidence`.
- B4's same-box exception is B4-only, so recall runs rig-side as 63c did, with n_ctx set via `maxim config`.
- Change: extend `o19_rerun.py` rather than add a new harness.

## 3. What this domain can contribute
- **1.4.0, honestly:** literal-cue recall across the three LLM arms with answer scoring; a paraphrase cell reported with its forecast, likely a loss or tie for `full`; within-task cost and abort rows. All of it is contingent on B2 PR 2, B3 and the arm selector merging.
- **1.4.x:** any paraphrase "win", retrieval by meaning, multi-model rows, matched-token-budget comparisons.

## 4. Owner decisions needed
1. Is the recall experiment T1-16's B3 floor? If so, a loss moves T1-16 to PARTIAL under BF2-R1.
2. Notes cap and fact loads for recall: keep 256 tokens or set a recall-specific cap.
3. Model and box: mistral-7b on the rig for 63c continuity, or B4's candidate.
4. May recall run before B4's F0, given it needs its own notes-prompt tuning?
5. Does the sampler/seed prerequisite block recall, or is "unseeded, 0.3" acceptable and labelled?

## 5. Interpreted or assumed
- I read the ranker, enrichment path, report builder and B4 scripts. I did not read the `o19_rerun.py` launch code in full or the 63c judge beyond grep hits.
- "Paraphrase" is taken to mean no shared stemmed non-goal key. Partial-overlap paraphrases would score proportionally.
- The B4 v7 material comes from the local draft `<home>/Scripts/.handoffs/Maxim-b4-prereg-v7-draft.md`, not from main.
