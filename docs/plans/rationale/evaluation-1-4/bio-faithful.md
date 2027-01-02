## Bio-faithful lens: verdict

Build, but only after D1 is folded. The recall row as planned is decided by designer choices (paraphrase wording, the notes cap) in both directions. Everything below was read from `origin/main`; no probes were run.

### What `full` exercises per dimension

- **(a) Recall:** a stemmed-keyword index with a recency tiebreak over the Hippocampus store. There is no meaning-level route.
  - `memory/hippocampus_retrieval.py::_rank_by_relevance` scores by the fraction of query stems a record holds; a record holding none is not returned.
  - The associative graph path is "inert in production" (`integration/bio_enrichment.py::_query_hippocampus_traced` docstring; `apply_hebbian_on_close` Dormant, T3-7).
  - The embedding route is off as shipped: `similarity/ec.py` has `enable_semantic: bool = False`, and `runtime/bio_stack.py` and `agent_factory.py` build `ECConfig(persistence_path=...)` only. `find_semantic`'s only caller outside the hub is `runtime/gating.py::_compute_novelty`, not recall.
  - ATL lookup is by name token (`_query_atl`).
  - Exp 63c's own bio-faithful review already said "cannot tell hippocampal recall apart from any keyword index", and the prereg's Not claimed list names paraphrase.
- **(b) B4 v7:** a rule-written stored record shown in the next prompt. Its draft disclaims consolidation ("5% decay and no sleep replay"), and `scripts/_b4_fence.py` refuses a semantic EC. Two sources fit in 256 tokens, so notes has no capacity handicap here.
- **(c) E1 / Exp 60–62:** NAc situation-keyed fear (Wire 4) plus EC clusters, substrate-primary. No Hippocampus or ATL on the action path (UNVERIFIED beyond `baseline_floors.md` §What the dive changed).
- **(d) Cost/reliability:** no bio-system.
- **Dormant or off by default, so not in any row:** `anticipatory_pre_activate`, SCN temporal coupling (demoted 2026-10-10), Hebbian and valence edges, and `memory.strategy=strength` (the default is `access_based`, `hippocampus.py::HippocampusConfig`).

### DO-NOT-BUILD

**D1. "Paraphrase" is undefined against the ranker, so the wording decides the result.**
- A paraphrase sharing no stem scores zero for the plant. Shared goal words then rank new-session records by recency, so `full` is about equal to `bare_llm` by construction.
- One leaked lemma flips it. Meanwhile `llm_notes` resolves paraphrase in-context for anything in its notes.
- Fold:
  - Define cue tiers by stem overlap (literal / partial / zero-shared-key), computed with `memory/text.py::key_tokens` and frozen per cue.
  - Pre-register the zero-key forecast.
  - Label the row "shipped default: stemmed-key ranker, no embedding route".

### SHOULD-FIX

**S1. Above-capacity-only loads are a strawman in Maxim's favour.**
- `docs/lessons/baseline-floors-b1.md` lesson 2 and B4 v7 ("a floor that can't take notes is too easy to beat") both warn against this.
- Make load a factor that spans below and above 256 tokens.
- Report memory-section tokens per arm. Maxim's own per-turn view is capped at 3 rendered episodes (`docs/agents/bio-memory.md`, the activation invariant).
- 256 tokens was B4's NA3 for a two-source task; reusing it here is an owner decision.

**S2. No mechanism twin for recall.**
- A win over a 256-token file shows "a store plus keyword search beats a small file", not the architecture.
- The twin is `bare_llm` plus the same stem-overlap search over a plain log. `baseline_floors.md` §Arms already allows "episodic log retrieval" as `llm_notes`.
- Run it, or have the takeaway say the row cannot separate Maxim from a keyword-indexed log.

**S3. A two-session pair favours notes and hides Maxim's own forgetting.**
- Sleep removes aged, unrecalled records: "the compressed record is removed at a later sleep unless recall used it" (`bio-memory.md`, the sleep invariant).
- Recency breaks ties toward newer distractors.
- Minimal fair factor: retention interval of 1 versus k filler sessions that carry cue-word distractors, with full session ends. This costs notes (lossy rewrites) and Maxim (disposal, echo) alike.
- UNVERIFIED: whether the sim path ends "full" or "lightweight" (`integration/session_end.py`). If lightweight, no consolidation runs and the row must say so.

**S4. Context rows report a prior as learning.**
- Exp 60's "avoidance after 0 training actions" is "WHICH act comes from a designer-specified defensive prior"; only WHEN is learned (T1-13 row; B1 prereg).
- With the same prior, Q_EXPLORE_PRIOR surfaced 8/8.
- Each context row needs a tier column (invariant / innate prior / learned). The recall row has no learned component: `distinct_copies` is declared "an innate prior".

**S5. Naming.**
- Row labels name the task; a mechanism column states the code fact.
- Do not print "hippocampal recall", "semantic/ATL", "consolidation" or "reconsolidation". `Hippocampus.recall` touches a record; it does not mutate content.
- Define `full` as the default install, with no `[semantic]` extra and `access_based` strategy.
- Answer-level scoring credits the LLM reader; report rank-level retrieval (63c's R3d style) beside it.

**S6. Coding agent: do not integrate in 1.4.0.**
- `roadmap_1_4.md` §What is NOT in 1.4 excludes the coding-agent line's claims (Q2) and "a benchmark framework".
- `coding_agent_learning.md` P5 already declares the BF2 floors.
- The table should carry a "not run in 1.4.0" row, not a blank.

### NIT

- README says that without `[semantic]`, "memory recall … fall back to bag-of-words hashing". No `src/` caller enables `enable_semantic`, so the extra does not change recall. This is an adjacent overclaim, noted and not fixed.
- "Tie" needs an equivalence margin per row. B1 reported p = 1.0 with "no equivalence claimed".

### Measured vs unmeasured distinctive claims

| Claim | Status in the table |
|---|---|
| Retrieval beyond a fixed budget | Measured (a), if S1 is folded |
| Carried outcome changes a choice | Measured (b) |
| Learning with no LLM in the loop | Measured (c). Notes cannot enter; the honest comparator is `tabular_q`, which tied in B1 |
| Cost | Measured (d) |
| Forgetting and interference over many sessions | Unmeasured unless S3 is folded |
| Stale or contradicted facts | Unmeasured |
| Salience- or valence-weighted retention | Unmeasured. Builds on `EncodingSignals` and the strength strategy (1.4.x) |
| SCN time-of-day | Unmeasured. T3-4/T3-5, dormant |
| Sleep consolidation benefit | Unmeasured. B4 disclaims it |
| Meaning-level recall | Unmeasured. Needs the `[semantic]` route wired into recall first |
| Reflex latency | Unmeasured. T3-9 |
| Behaviour when the LLM is unavailable | Unmeasured. `docs/substrate_primary.md` |
| Agent-to-agent transfer | Deferred. Exp 61, T1-11 |

Where notes structurally wins: paraphrase within capacity, updates by rewrite, human readability, and zero infrastructure.

### One cheap addition

Fact-update items inside the recall experiment, using the same harness. A fact is revised in a middle session, and the answer is scored current / stale / both. Label it "fact updates" and give no mechanism credit. It depends on S3's extra sessions being adopted; otherwise none.

### Owner decisions needed

1. Notes cap for the recall task, and the load levels (S1).
2. Run the keyword-log twin, or caveat the row (S2).
3. k and the filler design (S3).
4. Equivalence margins.
5. Whether fact-update items enter 1.4.0.
6. Whether README's `[semantic]` sentence is corrected.

### What a sceptic asks that the table cannot answer

- "Why 256 tokens? What about my 4k-token file, or BM25 over a log?"
- "Does it hold on a second model?" Exp 63c was one model, one 8-turn resume.
- "Under unscripted conversation?" Exp 63b read NOT SHOWN.
- "What does the Hippocampus add over grep?"

### Assumed or unverified

- B4 v7 was read by grep, not in full.
- E1 was skimmed.
- The 3-episode render cap comes from the brief, not the code.
- The Minecraft path's bio set was not traced in `src/`.
- I assumed "fact loads above notebook capacity" meant above-only.
