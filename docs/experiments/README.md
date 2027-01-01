# Experiments — Lab Notebook

This directory is the auditable evidence trail for Maxim's substrate research claims. Every experiment that produces data referenced by a plan, a pass/fail decision, or the 1.0 release criteria gets an entry here.

## Why this exists

The 1.0 claim is "cross-session learning without LLM fine-tuning." That claim requires evidence, and evidence requires reproducibility. A result that can't be regenerated from the repo is not evidence — it's an anecdote.

## Structure

```
docs/experiments/
    README.md                           # this file
    protocols/                          # reproduction runbooks (copy-paste commands)
    results/                            # machine-readable JSON (programmatic comparison)
        p0_baseline_sweep.json          # raw numbers from P0 threshold sweep
        ...
    p0_baseline_sweep.md                # methodology, results, decision, repro commands
    ...
```

See [protocols/](protocols/) for per-experiment reproduction runbooks. Every numbered Roy iteration and most substrate experiments have a matching `protocols/<N>_*_reproduction.md`.

## Entry template

Every experiment entry follows this structure:

```markdown
# [Phase] — [Experiment Name]

**Date:** YYYY-MM-DD
**Phase:** P0 / P1 / P2 / ...
**Status:** recorded / superseded / invalidated

## Hypothesis
## Methodology
## Results
## Reproduction
## Raw data
```

## Rules

1. **Every entry must have a Reproduction section** with copy-paste commands. If it can't be reproduced, it doesn't belong here.
2. **Raw data goes in `results/`** as JSON. Markdown entries reference it. Future phases can load prior results programmatically.
3. **Entries are append-only.** Don't edit a recorded entry — if results change, add a new entry and mark the old one as superseded with a link to the replacement.
4. **Tie to git.** Every entry records the git hash it was run against. Results are only valid for that code version unless explicitly re-validated.
5. **Living practice docs link here.** [behavioral_convergence_practice.md](../plans/deferred/behavioral_convergence_practice.md) and [memory_consolidation_practice.md](../plans/archive/memory_consolidation_practice.md) reference entries by filename when citing experimental evidence.
6. **Plan decisions link here.** When a plan phase passes or fails, the decision entry in the plan links to the experiment that produced the evidence.
7. **Re-running an experiment to re-validate a ledger row?** Read [reproduction.md](reproduction.md) first: pre-registration, pinned code, declared attempts, stamped verdicts, and what to do when the instrument itself broke.

---

## Index

> **Status audit (catalog workflow, 2026-09-13, 92 experiments):** ✅ 33 EARNED · ⭕ 17 NULL (a null
> is a result) · 🧪 18 POC · 🔧 8 INFRA · ❔ 8 UNKNOWN · ⏭️ 5 SUPERSEDED · 🟡 2 PARTIAL · 🕸️ 1 STALE.
> The per-experiment status + one-line findings live in the sections below. **Files stay FLAT** — a
> measured reorg found ~870 cross-links with only 18 lint-guarded, so a physical move into subdirs
> would break ~98% silently; the by-line grouping here delivers the navigability at zero link risk.
> The reusable "wire-a-subsystem-into-an-environment" lessons the catalog surfaced are aggregated in
> [../wiring/](../wiring/) (see `experiment-catalog-candidates.md`). **Follow-up RESOLVED 2026-09-13:** the audit
> counted 8 UNKNOWN docs without enumerating them; a re-sweep found 9 candidates lacking a stated
> verdict (the audit's exact cut is not recoverable) and each now carries an evidence-based
> `Status (audit 2026-09-13)` line: STALE — `temporal_credit_validation` (never run; corrected 2026-10-08: it ran, unstamped, with no evidence, see that doc's 2026-10-08 block),
> `09_pfc_deliberation_cycle` (live run never happened); SUPERSEDED —
> `hippocampal_recall_experiment` (plan doc; runs live in the run-notes), `r2_learned_bias_prereg`
> (v1 never took data; line resolved offline); POC — `sem_tool_discovery_s1` (S2 never run);
> PARTIAL — `hippocampal_recall_run_notes` (memory survives, behavioral recall fails),
> `37_cross_model_results` (4 fires done, cloud arm deferred); NULL — `16_roy_1a`, `17_roy_1b`
> (the symmetric structural-vs-behavioral gap). The counts above remain the audit's snapshot.

### Substrate P0–P4: mechanism validation

| Entry | Date | Status | Decision |
|---|---|---|---|
| [p0_baseline_sweep.md](p0_baseline_sweep.md) | 2026-04-12 | recorded | Fixtures well-calibrated (78.5% @ best operating point). Proceed to P1. |
| [p1_recognition_sweep.md](p1_recognition_sweep.md) | 2026-04-12 | recorded | All P1 criteria met (91.7% ± 2.9% collapse, 3.1% ± 1.3% cross-cluster, 100% persistence). Proceed to P2. |
| [p2_reward_modulation_sweep.md](p2_reward_modulation_sweep.md) | 2026-04-14 | recorded | All P2 Stage 3 gates met: `paraphrase-mpnet@0.70` + `reward=2.0` → +56.0 ± 29.0 pp gain, 0.0 distractor drift, 94% monotone, 9/10 seeds. Substrate P2 gate closed. |
| <!-- claim: T1-4 --> [p2_sem_pain_cascade.md](p2_sem_pain_cascade.md) | 2026-04-13 | **RE-VALIDATED-BY-TESTS 2026-09-02** — recorded | End-to-end `rusty_sword` cascade validated; agent prefers `drop_weapon` over `slash` after one pain-learning cycle. Proceed to Stage 3. |
| [p3a_episode_binding_sweep.md](p3a_episode_binding_sweep.md) | 2026-04-14 | recorded | Hebbian multi-hop retrieval clears Stage 2 gate: F1 ≈ 0.9955 ± 0.0055 vs TF-IDF baseline at 0.672 (best single-hop). Multi-hop transitive traversal is the mechanism's load-bearing value. |
| [p4_stage1_mechanism.md](p4_stage1_mechanism.md) | 2026-04-15 | recorded | Cross-modal binding plumbing shipped end-to-end on synthetic embeddings; Stage 2 plug-in with real CLIP deferred. |
| [p4_clip_calibration.md](p4_clip_calibration.md) | 2026-04-16 | recorded | CLIP ViT-B-32 Oxford Flowers-102 calibration; 10-class subset pinned in headroom band [0.50, 0.85]. |
| [p4_mug_test_sweep.md](p4_mug_test_sweep.md) | 2026-04-15 | **WITHDRAWN** | v1 conclusion tautological (no distractors); v2 post-mortem at [p4_stage2_v2_post_mortem.md](p4_stage2_v2_post_mortem.md). |
| [p4_stage2_v2_post_mortem.md](p4_stage2_v2_post_mortem.md) | 2026-04-15 | archived | Post-mortem documenting why two Stage 2 attempts were invalidated; v3 measured Option 2 lift = 0 → DEFER. |
| [p4_option2_measurement.md](p4_option2_measurement.md) | 2026-04-16 | recorded | Option 2 (bridge concepts) lift = 0 across 10 seeds; decision: defer as post-Stage-3 cleanup. |
| [p4_cross_modal_sweep.md](p4_cross_modal_sweep.md) | 2026-04-16 | recorded | PASS: 20-seed three-arm head-to-head at CLIP-text threshold 0.8344; forward/reverse rate and false-binding gates all cleared. |
| [p4_vram_audit.md](p4_vram_audit.md) | 2026-04-16 | recorded | RTX 5080 authoritative VRAM audit: CLIP + paraphrase-mpnet co-residency with Qwen-14B confirmed within headroom. |
| [p4_vram_audit_mac_reference.md](p4_vram_audit_mac_reference.md) | 2026-04-16 | reference only | Mac MPS smoke-test of the audit script; NOT authoritative (see p4_vram_audit.md). |

### Substrate P5–P8: persistence, extinction, replay

| Entry | Date | Status | Decision |
|---|---|---|---|
| [p5_stress_persistence_results.md](p5_stress_persistence_results.md) | 2026-04-21 | recorded | PASS — all gates cleared. SemanticMemory serialization bug found and fixed during run. Final 1.0 gate closed. |
| [p6_extinction_results.md](p6_extinction_results.md) | 2026-04-19 | recorded | PASS — Hebbian edge weights decay correctly without reinforcement; graded decay outperforms LRU eviction. |
| [p8_sleep_replay_results.md](p8_sleep_replay_results.md) | 2026-04-19 | recorded | PASS — offline replay during sleep strengthens rewarded associations; retrieval F1 improves on replayed probes. |

### EC centroid drift (experiments 24–28)

| Entry | Date | Status | Decision |
|---|---|---|---|
| [24_roy_paraphrase_diagnostic.md](24_roy_paraphrase_diagnostic.md) | 2026-05-23 | recorded | Diagnostic confirms `CENTROID_DRIFT_COLLAPSE`: 19/20 paraphrase pairs collapse to one EC node sequentially vs 10/10 isolated. Root cause identified; Phase 1 matrix sweep authorized. |
| [25_ec_centroid_drift_fix_phase_1.md](25_ec_centroid_drift_fix_phase_1.md) | 2026-05-23 | recorded | Phase 1 matrix sweep: threshold 0.40 → 0.44 is the sweet spot; frozen-centroid path rejected for `"text"` modality. PR #261 authorized. |
| [26_ec_drift_phase_2_regression.md](26_ec_drift_phase_2_regression.md) | 2026-05-23 | recorded | Phase 2 P1+P2 regression guard passes at threshold 0.44; NAc parameterization follow-up authorized. |
| [28_ec_drift_phase_3_5_nac_parameterization.md](28_ec_drift_phase_3_5_nac_parameterization.md) | 2026-05-23 | recorded | NAc threshold-override base parameterized to track EC live threshold; SHIP verdict — P2 improved, not regressed. |
| [27_ec_drift_phase_4_behavioral.md](27_ec_drift_phase_4_behavioral.md) | 2026-05-24 | recorded | Roy-2c behavioral re-run post-drift-fix: drift was real (cluster_reward_bias_l2 -79%) but NOT the dominant Roy inertness mechanism. Fix ships as substrate hygiene; behavioral claim deferred. |

### Roy harness iterations (experiments 14–23, 29–36)

Companion reproduction runbooks are in [protocols/](protocols/).

| Entry | Date | Status | Decision |
|---|---|---|---|
| [14_g3_roy_preflight_probe.md](14_g3_roy_preflight_probe.md) | 2026-05-11 | recorded | G3: Roy fail-fast LLM pre-flight probe shipped; peer.yml fallback wired. Prevents 10+ min grind on broken local 14B. |
| [15_g4_cluster_reward_wire.md](15_g4_cluster_reward_wire.md) | 2026-05-11 | recorded | G4: substrate-primary cluster_id reward-feedback wire confirmed live (`cluster_reward_bias_l2 = 2.46`). Roy-0 baseline established. |
| [16_roy_1a.md](16_roy_1a.md) | 2026-05-12 | recorded | Roy-1a (llm-primary test): substrate priming writes readable bio-state (cluster bias preserved) but cluster-wire consumer not invoked by llm-primary proposer; salience divergence (KS=0.879) is the load-bearing positive finding. |
| [17_roy_1b.md](17_roy_1b.md) | 2026-05-12 | recorded | Roy-1b (substrate-primary test): same priming, substrate-primary AUT at test; methodology three-pointer refinement. Roy-2 unblocked. |
| [18_roy_2.md](18_roy_2.md) | 2026-05-12 | recorded | Roy-2: wider priming arc (narrated cradle); partial behavioral divergence observed but prompt-mediated not cluster-bias-mediated. Roy-2b recommended. |
| [19_roy_2pc.md](19_roy_2pc.md) | 2026-05-13 | recorded | Roy-2pc: positive-control on engineered-overlap fixture; A ≈ B ≈ C outcome surfaces sample-asymmetry caveat; `min_confidence` probe authorized. |
| <!-- claim: T1-3 --> [20_roy_2c.md](20_roy_2c.md) | 2026-05-13 | **LEGACY 2026-05-26** — recorded | Roy-2c (`min_confidence=0.0`): H1 confirmed — substrate-primary proposer consumes the cluster wire when cold-start gate is bypassed. Behavioral delta present at `min_confidence=0.0`. |
| [21_roy_4.md](21_roy_4.md) | 2026-05-13 | recorded | Roy-4: FAIL — Hebbian binding cannot close the Roy-2c gap; priming and test EC clusters structurally disjoint; cross-modal binding plan cancelled. Roy-5 disambiguator authorized. |
| [22_roy_5a.md](22_roy_5a.md) | 2026-05-14 | recorded | Roy-5a (cosine localization): H1a confirmed — food concepts land strictly in interoception-modality EC nodes (384-dim), not text-modality (768-dim); cross-modal binding was structurally impossible. Stage 3 cradle redesign authorized. |
| [23_roy_3.md](23_roy_3.md) | 2026-05-23 | recorded | Roy-3 (0.9.1 annotation validation): PRIMARY FAILED — zero `sense_food_source` calls in any arm; wiring bug (empty cluster-bias section rendered as `""`) identified post-run. Wire-A annotation confirmed absent from LLM prompt. |
| [29_roy_3c_bisect.md](29_roy_3c_bisect.md) | 2026-05-24 | recorded | Roy-3c bisect: wire merges did NOT introduce the Roy-3 priming regression; two outside causes (non-code encoder drift + Wire-A intentional decay) explain the observation. |
| [30_wire_a_tau_validation.md](30_wire_a_tau_validation.md) | 2026-05-25 | recorded | Wire-A tau-split validation (Roy-3a-retry): NULL outcome — PRIMARY failed (`sense_food_source` = 0); three structural findings surfaced (Bug A agent_id mismatch, registry gap, imagination blindness). |
| [31_roy_divergence_audit.md](31_roy_divergence_audit.md) | 2026-05-27 | recorded | Convergence/divergence audit of Roy iterations 1a–30 per CLAUDE.md Principle 4; divergence cycle C identified; bird's-eye bisect to encoder replacement authorized. |
| [32_wire_a_post_w1_w2.md](32_wire_a_post_w1_w2.md) | 2026-05-27 | recorded | Post-W1+W2 integration: AMBIGUOUS-WITH-WIRING-BUG; PRIMARY failed but two upstream wiring gaps (Bug A agent_id mismatch + manifest bias gap) identified. Fix A authorized. |
| [33_wire_a_post_fix_a.md](33_wire_a_post_fix_a.md) | 2026-05-27 | recorded | Post-Fix-A: PRIMARY failed (Arm A=0) but Wire-A demonstrably reaches the LLM for the first time; substrate→action conversion gap narrowed to manifest LLM. Fix B authorized. |
| [34_wire_a_post_fix_a_b.md](34_wire_a_post_fix_a_b.md) | 2026-05-28 | recorded | Post-Fix-B: PRIMARY failed (Arm A=0) but failure mode narrowed to substrate→scene-entity semantic mismatch at manifest LLM; pipeline end-to-end validated. |
| [35_roy_5b.md](35_roy_5b.md) | 2026-05-28 | recorded | Roy-5b (naming-event scaffold): Conditional PASS / Ambiguous — literal pre-reg row 1 PASS but (drive, drive) intra-modal edge; EC drift confound unresolved. Confound-isolation re-run authorized. |
| [36_roy_5b_confound_isolation.md](36_roy_5b_confound_isolation.md) | 2026-05-29 | recorded | Roy-5b confound isolation: **Branch A decisive** — EC drift fix (0.40 → 0.44) is the dominant cause of Roy-5b's gap closure; scaffold contribution is zero on the recognition metric. Stage 4a rationale collapses; naming_events.py marked Dormant. |

### Behavioral convergence

| Entry | Date | Status | Decision |
|---|---|---|---|
| [hippocampal_recall_experiment.md](hippocampal_recall_experiment.md) | 2026-04-06 | plan + run notes | Infrastructure validated; protocol defined; early session data at `~/.maxim/sim_reports/20260406_172631/`. |
| [hippocampal_recall_run_notes.md](hippocampal_recall_run_notes.md) | 2026-04-06 | run notes | Direct-injection run (Qwen2.5-14B orch + Mistral-7B AUT); 7/7 turns delivered; AUT behavior recorded. |
| [behavioral_convergence_exp2.md](behavioral_convergence_exp2.md) | 2026-04-17 | recorded | PASS (13/13 hypotheses) — energy-driven consumable learning: bio-pipeline correctly modulates consumable preference based on energy state. Measured `EnergyReactionBridge`, removed in 7d21247a: the result describes fe1124b9 (re-run there 2026-10-25: 13/13), not main; the script was deleted in #1436. |
| [behavioral_convergence_exp3_tier2.md](behavioral_convergence_exp3_tier2.md) | 2026-04-17 | recorded | PASS (12/12) — Tier 2: LLM acts on bio-system learning; experienced agent chose correct vial 10/10 vs random-baseline fresh agent. No fine-tuning. |
| [behavioral_convergence_exp4_tier3.md](behavioral_convergence_exp4_tier3.md) | 2026-04-17 | recorded | PASS (5/5) — Tier 3: organic LLM learning; agent's own interactions alter session-to-session behavior without scripted training. |
| [b4_replanning_results.md](b4_replanning_results.md) | 2026-04-19 | recorded | PASS (4/4 gates) — B4 replanning Stage 3 blind A/B: treatment arm outperforms control on all replanning quality metrics. |

### Cradle sensorimotor + embodiment

| Entry | Date | Status | Decision |
|---|---|---|---|
| [e0_sim_embodiment_poc.md](e0_sim_embodiment_poc.md) | 2026-04-19 | recorded | E0: `--sim` + `--embodiment` integration validated end-to-end; AUT receives SEM affordance tools + pain cascade. |
| [08_component_damage_poc.md](08_component_damage_poc.md) | 2026-04-25 | recorded | H1–H5 all pass: damage cascade, affordance blocking, pain context, scene manifest pre-trigger, DamageComponentTool usage all validated. |
| [09_percept_reflex_poc.md](09_percept_reflex_poc.md) | 2026-04-25 | recorded | H1–H4 all pass: reflexes fire automatically on keywords, body-part targeting correct, pain carries reflex context, habituation reduces intensity. *Ledger row T3-9: **STALE 2026-12-30**, re-run owed ([decision](chat_format_2071_affected_results.md#decision-owner-2026-12-29)), pre-registered as [Exp 09b](exp09b_narrative_reflexes_prereg.md).* |
| [11_cradle_sensorimotor_poc.md](11_cradle_sensorimotor_poc.md) | 2026-04-26 | recorded | Infrastructure validated; narrator generating cradle scenes; developmental arc confirmed structurally sound. |
| [13_phase0_harness_smoke.md](13_phase0_harness_smoke.md) | 2026-05-09 | recorded | Phase 0 harness (cradle_prelinguistic + substrate-primary) clears success criterion; no behavioral validation claim made. |

### SEM PoC + tool discovery

| Entry | Date | Status | Decision |
|---|---|---|---|
| [valence_annotation_poc.md](valence_annotation_poc.md) | 2026-04-17 | recorded | PASS — SEM pain → Hebbian edge valence annotation pipeline validated end-to-end. |
| [sem_learning_loop_poc.md](sem_learning_loop_poc.md) | 2026-04-17 | recorded | PASS — full pain/success → NAc learning → retrieval cycle validated; agent avoids previously-punished affordances in retrieval. |
| [sem_tool_discovery_s1.md](sem_tool_discovery_s1.md) | 2026-04-20 | recorded | S1: Universal sense + discover_tools + hybrid prompt mode PoC; top-k affordance visibility on turn 1 confirmed. *"Affordances from turn 1" withdrawn 2026-10-25 by the [#1301 re-assessment](narrator_defects_reassessment.md).* |
| [concept_decomposition_validation.md](concept_decomposition_validation.md) | 2026-04-17 | recorded | PASS — decomposition yields +63.6 pp improvement in concept-level cross-modal recall (36.4% → 100.0%); Stage 1 validated. |

### Imagination + component index

| Entry | Date | Status | Decision |
|---|---|---|---|
| [07_imagination_wiring.md](07_imagination_wiring.md) | 2026-04-20 | recorded | I1+I2+I3 wiring validated: entity extraction → ComponentIndex lookup → DN arousal gate → EntityDesigner → `register_ephemeral()`; session-end decay confirmed. |
| [e25_component_index_discovery.md](e25_component_index_discovery.md) | 2026-04-19 | recorded | E2.5: two-layer discovery (alias hash O(1) + embedding cosine ≥ 0.65) over 62 components / 543 aliases validated; thread-safe via RLock. |

### Deliberation + PFC cycle

| Entry | Date | Status | Decision |
|---|---|---|---|
| [08_deliberation_system.md](08_deliberation_system.md) | 2026-04-20 | recorded | L1+L2 deliberation: 18 stress tests + 25 unit tests green; BioEnrichmentPipeline enrichment and active deliberation control validated. |
| [09_pfc_deliberation_cycle.md](09_pfc_deliberation_cycle.md) | 2026-04-22 | protocol defined | Stages 1+2 shipped; live LLM run protocol defined but not yet executed. |
| <!-- claim: T1-1 --> [10_cross_session_enrichment.md](10_cross_session_enrichment.md) | 2026-04-25 | **SUPERSEDED 2026-10-04** by T1-16 (Exp 63); its 2026-09-27 re-run ended in typed aborts | Historical (superseded by Exp 63, T1-16): cross-session enrichment validated: `--resume-sim` surfaces prior-session memories in BioEnrichmentPipeline prompt section, producing measurably different behavior from fresh start. |

### 0.9.1 annotation wires

| Entry | Date | Status | Decision |
|---|---|---|---|
| [temporal_credit_validation.md](temporal_credit_validation.md) | TBD | **STATUS: NO EVIDENCE** — corrected 2026-10-08: the runner was executed ~19 times on 2026-04-24/25 while being debugged, unstamped, with no result recorded and no temporal-credit entries in the logs. The `[behavioral]` SCN-coupling tag in `docs/agents/bio-memory.md` is marked evidence PENDING; a redesigned, pre-registered run (four-lens design review first) is owed. See [protocols/temporal_credit_validation.md](protocols/temporal_credit_validation.md) for the reproduction runbook. | Four simulation sets defined; cross-session fire-danger transfer is the headline claim. |

### Exp 37 — 1.0 graduation gate

| Entry | Date | Status | Decision |
|---|---|---|---|
| <!-- claim: T1-2 --> [37_cross_session_graduation.md](37_cross_session_graduation.md) | 2026-05-30 → 2026-06-13 | **STALE 2026-10-02** — fired; mixed/partial | Cross-session memory persists, but behavioral shift is Goldilocks-dependent and does not establish general prior override. See the cross-model row below. *Comparisons between models are not cited until re-run ([decision, 2026-12-29](chat_format_2071_affected_results.md#decision-owner-2026-12-29)).* |

### Post-1.0 substrate, embodiment, and heartbeat experiments (38–63, R1–R3)

This index is generated manually from the experiment records and therefore does
not publish a hard-coded total. Status in the linked record wins if this summary
ever drifts.

| Entry | Date | Status | Decision |
|---|---|---|---|
| [37_cross_model_results.md](37_cross_model_results.md) | 2026-06-13 | PARTIAL (audit 2026-09-13); four local-model fires complete, cloud arm deferred | Substrate visibility is Goldilocks-dependent; the R1 variant produced the first clean Wire-A attribution. Deferred cloud comparisons are not results. *Comparisons between models, and the R1 or Mistral-24B results alone, are not cited until re-run ([decision, 2026-12-29](chat_format_2071_affected_results.md#decision-owner-2026-12-29)).* |
| [38_counter_prior_substrate.md](38_counter_prior_substrate.md) | 2026-06-13 | fired | Across the completed model set, carried substrate did not override a strong wrong prior. *Bounded 2026-10-25 by the [#1301 re-assessment](narrator_defects_reassessment.md); Sonnet's interaction and ablation values withdrawn.* |
| [39_substrate_primary_counter_prior.md](39_substrate_primary_counter_prior.md) | 2026-06-13 | pre-registered predecessor | Frozen counter-prior design; the executable line continued through Exp 41/42. |
| [40_counter_prior_goldilocks.md](40_counter_prior_goldilocks.md) | 2026-06-16 | fired | Counter-prior dominance also held on Qwen2.5-32B, where the prior-aligned task had shown headroom. |
| [41_substrate_primary_exploration.md](41_substrate_primary_exploration.md) | 2026-06-19 | void | Mechanism operated, but the experiment could not isolate exploration and the primary metric floored. |
| <!-- claim: T1-6 --> [42_substrate_primary_preference.md](42_substrate_primary_preference.md) | 2026-06-23 | **RE-VALIDATED 2026-09-01** — graduate; maintained | Substrate-primary safe-vs-harm discrimination passed; scope is discrimination without an LLM, not override of an LLM prior. |
| [42b_drive_pain_fold_revalidation.md](42b_drive_pain_fold_revalidation.md) | 2026-07-29 | fired + verified | Exp 42's graduation held post-fold; the saturated metric detects breakage but not moderate degradation. |
| [43_gaze_operant_substrate.md](43_gaze_operant_substrate.md) | 2026-06-28 | complete feasibility study | EC category generalization beat the lookup baseline in simulation; no production behavior claim. |
| [44_substrate_counterfactual.md](44_substrate_counterfactual.md) | 2026-07-28 | exploratory | Counterbalanced positive at modest N; not EARNED-clean. |
| [44b_pilot.md](44b_pilot.md) | 2026-08-10 | pilot complete; not a result | Apparatus works, but name-mismatched control and non-independent axes must be resolved before confirmatory freeze. |
| <!-- claim: T1-7 --> [45_reachy_orient_live.md](45_reachy_orient_live.md) | 2026-07-15 | **RE-VALIDATED 2026-08-08** — complete | Live substrate-primary direction learning; current graduation scope and healthy-hardware caveats live in the behavioral ledger. |
| [45b_orient_magnitude.md](45b_orient_magnitude.md) | 2026-07-16 | pass on recorded hardware | Magnitude mechanism result; interpret with the later hardware/DoA re-characterization. |
| [45c_flip_bins.md](45c_flip_bins.md) | 2026-07-16 | pass on recorded hardware | Derived bin boundary removed the measured magnitude ceiling. |
| [45d_magnitude_replication.md](45d_magnitude_replication.md) | 2026-07-23 | complete | Replication and cross-session policy transfer recorded. |
| [45e_orient_s4_population_readout.md](45e_orient_s4_population_readout.md) | 2026-07-27 | complete | Population readout resolved the recorded cell-starvation ceiling. |
| [46_operant_orient_creche.md](46_operant_orient_creche.md) | 2026-07-22 | complete | Scripted operant learning and NAc merge/federation, with no LLM in the action path. |
| [47_habituation_novel_in_noise.md](47_habituation_novel_in_noise.md) | 2026-07-22 | complete | Scripted habituation enabled novelty detection under dense noise. |
| <!-- claim: T1-8 --> [48_cradle_mother_seam.md](48_cradle_mother_seam.md) | 2026-08-14 → 2026-08-18 | **SUPERSEDED 2026-08-25** by T1-9 (Exp 52) — partial, apparatus-v2 | Mother effect re-earned; LEARNED-v2 failed and the sweep indicates credit-tipped phase locking, not graded orienting. Retired v1 numbers are not current evidence. Stays as the apparatus case study; its PARTIAL stands for the constant-credit apparatus (`--credit constant`). |
| [49_two_joint_centering.md](49_two_joint_centering.md) | 2026-08-04 | complete | H1 supported; H2 and H3 passed after corrected credit attribution. |
| [50_readaptation_after_plant_change.md](50_readaptation_after_plant_change.md) | 2026-08-07 | pre-registered | No result yet; runs only after its healthy-hardware preconditions. |
| <!-- claim: T1-9 --> [52_nurture.md](52_nurture.md) | 2026-08-25 | **RE-VALIDATED 2026-09-02** — complete; earned 2026-08-25 (graduate) | Caregiver-taught orienting through hunger relief: Phase A scripted taught 0.892 vs satiated/yoked/no_feed 0.496; Phase B embodied (apparatus v3, shuffled order, 12 seeds/arm) taught 0.878 vs satiated 0.441 (fed 35%, credited 0%) vs no_feed 0.413 — gate v3 PASS, L2 apparatus check clean. One session, n = 12/arm; sign-only relief credit. Supersedes Exp 48. |
| <!-- claim: T1-10 --> [53_cross_context_readout.md](53_cross_context_readout.md) | 2026-08-26 · R1 2026-08-28 | **RE-VALIDATED 2026-09-02** — complete: Exp 53 apparatus; Exp 53b earned; R1 replication at `v1.1.0` (clean tree) passed | Cross-context readout on the physical Reachy Mini: the Exp 52 Phase B infants' persisted NAc+EC loaded unchanged (no credit, SHA-verified) into the production substrate-primary path. Gate I: 120/120 live percepts pattern-complete into the nursery's clusters. Exp 53 (δ 0.55 rad): taught chose the right direction 36/36 but delivered directedness 0.75 (every miss the −0.2 target — overshoot) → pre-registered APPARATUS. Exp 53b (δ 0.30 rad, the robot's own step; the one declared change): taught **1.00/1.00/1.00**, satiated 0.00 (no action), no_feed 0.50 (side-blind) → **PASS**. +0.2 turns the wrong way 18/18, as predicted (three-bin representation). One session, n = 3/arm. **R1 (2026-08-28):** same protocol at tag `v1.1.0` from a clean worktree after the 1.1.0 re-score found the originals' provenance unestablishable — taught **1.00/1.00/1.00**, satiated 0.00, no_feed 0.50, sign rule 1.0; the EARNED status now rests on R1. |
| [protocols/exp53_cross_context_readout_preregistration.md](protocols/exp53_cross_context_readout_preregistration.md) | 2026-08-26 | pre-registration (amendments 1–2 pre-data) + [53b](protocols/exp53b_cross_context_readout_delta_preregistration.md) | Cross-context readout: the Exp 52 Phase B infants' persisted NAc+EC loaded unchanged (no credit, SHA-verified) into the production substrate-primary path on the live Reachy Mini (`bodies/infant_operant`, DoAFeed, explicit δ map). Gate I = instrument (live percepts complete into the nursery's audio clusters; frozen probe correct with margin > 0.11) with a pre-registered STOP; Gate T = delivered directedness ≥ 0.70 and ≥ 0.20 above satiated/no_feed controls. Recorded outcome gates the cut, not a PASS. |
| [54_nurture_reachy_body.md](54_nurture_reachy_body.md) | 2026-08-27 → | **Phase A GRADUATE; Phase B/C pending** | Nurture on the robot's own body (`bodies/reachy_mini_infant`, the four Reachy orient affordances, keys `tool:reachy_mini_turn_*`): taught late **0.858** (at ceiling from act 1), satiated 0.472, no_feed 0.514 — MOTHER-TAUGHT +0.34, HUNGER-NECESSARY +0.39, L2/S3 clean, 12 seeds/arm. Magnitude NOT resolved (taught big-fraction ≈ 0.27 in every stimulus bin vs 0.50 controls — a flat normal-step preference). The learned map mirrors Exp 53's (left bias on the far-left bin, right bias on the centre bin; seed 43 the Exp 53 shape). Sweep-declared Phase B targets {−0.6, −0.5, +0.2, +0.3}, exploratory −0.2. |
| [protocols/exp54_nurture_reachy_body_preregistration.md](protocols/exp54_nurture_reachy_body_preregistration.md) | 2026-08-26 | pre-registration (amendment 1 pre-data) — 1.1.x item 15 | Nurture on the robot's own body: `bodies/reachy_mini_infant` (extends `reachy_mini`, entity name `reachy_mini` so learned keys are the robot's, innate azimuth drive nulled, infant hunger/thirst added). Phase A nursery under gate v3 → Phase B readout through the production factory path (no δ map; step size is the agent's choice) → Phase C consulted under plain `bodies/reachy_mini`. The prerequisite for sharing the taught want (Oasis case study). |
| [h2_loudness_bench_2026-08-25.md](h2_loudness_bench_2026-08-25.md) | 2026-08-25 | bench note; not a result | Sound level is one daemon REST read away (`AEC_SPENERGY_VALUES` pre-AGC + `PP_AGCGAIN`); loudness/onset salience is not part of 1.1 — design deferred to 1.1.1 (roadmap item 18). |
| <!-- claim: T1-11 --> [56_four_arm_sharing.md](56_four_arm_sharing.md) | 2026-09-06 | **RE-VALIDATED 2026-09-19** — complete; earned (graduate) 2026-09-06, re-baselined on Paper 1.20.4; the 1.2 "Oasis" headline | Four-arm sharing benchmark: agent A's teacher-taught, world-keyed operant bias, exported as a bundle (unsigned; corrected 2026-09-27) and ingested through the shipped 1.2 path (`maxim substrate ingest` — the V1–V10 adapter + `substrate_merge`, NOT bare `nac_merge`), changes independent agent B's FIRST-contact choice. Live Paper 1.16.5 world (not the mock), n = 50 receivers/arm, substrate-primary, at `main`-reachable `9905d4d8`. Taught raw **0.84** [0.71, 0.92] / bias-decisive **0.80** [0.67, 0.89] vs isolated floor 0.22 raw / 0.00 decisive; merged-satiated (zero-credit donor) 0.12 and dangling-half falsifier 0.12 both at floor. All four gates PASS — TRANSFERRED 0.80 ≥ 0.70, ABOVE-FLOOR 0.62 ≥ 0.20, WANT-NOT-FILE 0.72 ≥ 0.20, BOTH-HALVES −0.10 < 0.10 — plus anti-vacuity `kit_pass: true`. 40 of 50 taught first contacts decided by the situation-keyed learned-bias channel. Scope: one campaign, one world layout, teacher-taught wants — NOT scaling (Exp 57), hardware, aversion, or cross-layout (R1). |
| [protocols/exp56_four_arm_sharing_preregistration.md](protocols/exp56_four_arm_sharing_preregistration.md) | 2026-09-06 | pre-registration (amendments 1–4 all pre-confirmatory-data), merged `3f9ce733` (#639) | The four-arm design frozen before any confirmatory run: isolated / merged-taught / merged-satiated / dangling-half, one seed-paired donor per receiver, ε-greedy probe over a frozen roster, verdict constants and the anti-vacuity no-op kit fixed in advance. Amendment 2 moved the contingency slots far+high after the live shakedown measured the pre-amendment apparatus situation-blind. |
| <!-- claim: T1-12 --> [57_dose_response_ladder.md](57_dose_response_ladder.md) | 2026-09-08 | **PARTIAL 2026-09-08** — complete (pre-registered branch); the 1.2 scaling claim | Dose–response ladder: pooling N independent PARTIAL learners. **MONOTONICITY (primary) PASS in its robust form** — per-agent trials-to-criterion τ **21 / 21 / 15.5 / 10.5** across N = 1/2/4/8, Jonckheere–Terpstra permutation p ≈ 1e-4, surviving the drop-fully-censored guard, with endpoint coverage widening 0.25 → 0.50 → 0.75 → 0.75 (so the win is coverage, not louder wants — the fold is convex). **NOT-JUST-MORE-DATA FAIL** — N × τ = **42 / 62 / 84** vs `single_matched` **41 / 46 / 43**: the pool spends MORE total experience than one agent given all of it, the convex-combination merge cost, named as the 1.3 audit target. Per-participant win, not a total-sample free lunch. NOISE-FLOOR / L2_SEED_VARIANCE / ANTI-VACUITY PASS. Live Minecraft, 4 rungs × 3 conditions × 20 cohorts (9,200 rows), at `main`-reachable `d6f12b1f`. Owner call at the release checkpoint: SHIP as a named PARTIAL. Not a scaling LAW; the failing gate is the strict serial sample-cost comparison, not wall-clock. |
| [protocols/exp57_dose_response_ladder_preregistration.md](protocols/exp57_dose_response_ladder_preregistration.md) | 2026-09-08 | pre-registration (amendment 1 pre-data; 2–3 post-data), merged `d15ca4c0` (#649) | GATE constants — rungs {1,2,4,8}, δ_eff = 0, p < 0.05, ≥ 20 cohorts — frozen at the prereg merge, NOT from Phase-0 data, with MONOTONICITY-passes-while-NOT-JUST-MORE-DATA-fails written in advance as the explicit PARTIAL branch. |
| [r1_cross_layout.md](r1_cross_layout.md) | 2026-09-07 | **CACHE-CONFIRMED (structural null)** | Does Exp 56's shared want carry a generalizable representation or a cached association? A cache: the want is an exact-key cluster entry, so a layout distinct enough to be a genuinely different situation necessarily misses the key — knowable from the substrate mechanism, so a live campaign is the wrong instrument. Bounds the 1.2 headline (transfer demonstrated, generalization not) and scopes the 1.3 readout work. A null ships as a null. |
| [r2_drive_premise_check.md](r2_drive_premise_check.md) | 2026-09-07 | **PREMISE-NULL** | Do the `minecraft_player` world-owned drives (health homeostatic, food entropic, both `drift_rate: 0.0` — the game drains them, not the model) measurably move behaviour toward corrective affordances? They do not; the survival loop has three specific breaks. Per the rung's own stop rule R3/R4 do not run in 1.2, and the three breaks become the 1.3 build list rather than a benchmark back-fitted onto a premise that does not hold. A null ships as a null. |
| <!-- claim: T1-13 --> [exp60_drowning_avoidance_prereg.md](exp60_drowning_avoidance_prereg.md) | 2026-09-16 | **PARTIAL 2026-10-14** (narrow: floor matched) — complete; FEAR v ABLATED re-run at the 1.3.2 code pin, all five gates PASS again (#1251), but [B1](b1_exp60_floor_prereg.md) (`FLOOR_MATCHED_Q`) found a tabular Q-learner surfaces at the first post placement 8/8, as FEAR does (FEAR > Q not shown, p = 1.0; FEAR > RANDOM 8/8 v 2/8, p = 0.0035), after a median 31 executed actions (tabular Q, α = 0.5, γ = 1, Q₀ = −2, ε = 0.2, armed only in water) to FEAR's zero training actions | Learned, anticipatory drowning-avoidance from GAME-NATIVE pain, no LLM in the action path: an agent held underwater until air-hunger pain, then rescued, leaves the water BEFORE the pain on later submersions; its yoked twin (same pain, same episodes, fear subscriber detached) never does. Live Paper 1.20.4 water classroom, 5 seeds/arm, 6 pain-free placements per probe. Run 2 (2026-09-16), the original evidence; the 1.3.2 re-run reproduced every gate. All five frozen gates PASS: FEAR post P(surface) **1.0** vs ABLATED **0.0** on every seed (ABLATED made zero executor calls), exact permutation **p = 1/252** (the floor for 5 v 5), specificity water fear −1.0 vs shore 0.0. Latency to air median 1.72 s inside the 4.34 s pre-pain window. **Caveat recorded:** after a seed's first escape the action carries a positive causal link, so the fear-only read is the FIRST post placement per seed (5/5 surfaced, 2.9–3.3 s). Planned as "dark = danger" — BLOCKED at the instrument (Exp 58), cue swapped to water. |
| <!-- claim: T1-14 --> [exp61_shared_fear_prereg.md](exp61_shared_fear_prereg.md) | 2026-09-17 | **PARTIAL 2026-10-15** (narrow: floor matched, analytical) — complete; the 1.3 "Oasis-2" headline. The floor is argued after [B1](b1_exp60_floor_prereg.md), not run: a floor armed in water with the same prior surfaces on its first submersion with no experience, and the fair passive floor is Wire-4 itself; what it shows is the transport between agents | A learned drowning-fear transfers between independent agents through the shipped bundle path (unsigned; corrected 2026-09-27), discounted ×0.75 at ingest, and drives the receiver out of the water on its FIRST loop-live submersion (the lifecycle first submerges it once with the loop OFF at a representation gate). One campaign, one code hash, 121 rows, zero refusals: **12/12** transferred vs **0/24** isolated, **0/12** cluster-not-fear (cluster and percept valence shipped, fear did not) and **0/24** dangling (fear dropped at ingest for want of its world node); Fisher one-sided **p = 8.0 × 10⁻¹⁰**; six frozen gates PASS; the loop-OFF gate read the discounted fear (−0.75) exactly on every receiver. NOT earned: extinction, scaling past one donor, a received fear's reach to another pool, hive-side promotion. |
| [r3_survival_benchmark_prereg.md](r3_survival_benchmark_prereg.md) | 2026-09-18 | **instrument + frozen baseline — nothing graduated; frozen report INCOMPLETE, amended report COMPLETE** | One unrescued submersion per fresh agent on a depth-calibrated frozen gauntlet, 5 arms × 12, median time to air: A innate reflex **28.0 s**, B learns in situ **8.6 s**, C carries a self-learned fear **3.2 s**, D carries a received fear **3.1 s**, E same exposure as C with the subscriber detached **28.1 s**. Survival is a declared CEILING (12/12 everywhere, regeneration on): the drive buys ≈ 25 s of latency, ≈ 11 hp and ≈ 22 s of oxygen pain — **not life**. E ≡ A (exposure without the subscriber buys nothing); D ≡ C (p 0.84). The frozen report read INCOMPLETE on two INSTRUMENT rules (an unsatisfiable code-hash rule; a tick-period band that measured phase, not cadence, on few-second events); both amended post-data, instrument-only, two-lens reviewed, published BESIDE the frozen report. The frozen band had refused C's fastest rows, so restoring them moved C's median 0.10 s in the claim's direction — the amendment rests on the instrument argument, not the rows. |
| <!-- claim: T1-15 --> [exp62_pressure_interoception_prereg.md](exp62_pressure_interoception_prereg.md) | 2026-09-20 | **PARTIAL 2026-10-15** (rung A: floor matched, analytical) — complete; rung B designed, not built. The floor is argued after [B1](b1_exp60_floor_prereg.md), not run: the cross-pool transfer lives in the EC key the floors share | Cross-context transfer BY THE BODY: the shipped `minecraft_player` body carries a learned drowning-fear from pool 1 to pool 2 (different altitude and spawn distance, same sealed-shell class, same frozen day) — no mechanism change, no new sensor, NO ingest. 27 rows, zero refusals, one code hash: cross **12/12** (Wilson lower bound **0.758** — the interval is the number, not 100 %), same **12/12**, fear-ablated **0/3** (zero executor calls; resolves to the SAME node with fear 0, so the contrast is the fear alone); five frozen gates PASS; Fisher one-sided cross v ablated **p = 0.0022**. **Not a general generalization result:** one discriminating world sensor (`is_in_water`, binary) — a two-point situation space; what carried is invariance to place, not to a changed situation. The context wall was measured: a lit surface pond reads **0.588** against the 0.85 threshold, so the fear **misses at a lit pond** (rung B owns it). The "night pool" 0.799 was the clock's wrap (`time_of_day` 0.99), not night: midnight reads **0.903**, inside the key, and the fear misses only at time ≈ 0.94–0.99 — roughly the last 5 % of each in-game day (correction 2026-09-25, [#899](https://github.com/dennys246/Maxim/issues/899); interpretation only, no gate or verdict changes). The agent's OWN fear — a received fear's reach to another pool is untested. |
| [exp63_carried_recall_prereg.md](exp63_carried_recall_prereg.md) | 2026-10-03 | **STALE 2026-10-25**, re-run by [Exp 63b](exp63b_carried_recall_prereg.md) and [Exp 63c](exp63c_scripted_recall_prereg.md) (T1-16 is now cited by the 63c row) — Session R (1.3.4) replaced the ranker and the record shape; first earned 2026-10-04 (narrow) as storage persistence into recall on the then goal-keyword ranker, one run; supersedes Exp 10 (T1-1) | Historical: on the ranker of 2026-10-03, which no longer ships, all 84 carried memories reloaded unchanged, and on resumed turns 2–8, competing with new memories, the surfaced set matched that run's executed ranker and included carried memories every turn. Not shown: that recall changes behaviour. |
| [grounding_census.md](grounding_census.md) | 2026-10-09 | offline measurement (`diagnosis`); not a result, no ledger row | GL1 name-vs-consequence collision census over every shipped affordance ([grounding.md](../plans/grounding.md)): every primary-walk harm-class collision is a same-name `touch` / `warm_self` variant pair; record in `data/census_name_consequence/`. |
| [b1_exp60_floor_prereg.md](b1_exp60_floor_prereg.md) | 2026-10-14 | **`FLOOR_MATCHED_Q`** — complete (baseline floor B1; prereg frozen v5 #1274, data #1283); demotes T1-13, and T1-14/T1-15 followed analytically | The first no-bio floor for a ledger row (owner rule BF2): non-LLM floors on Exp 60's drowning task, 8 seeds × FEAR, RANDOM, Q_EXPLORE (tabular Q, α = 0.5, γ = 1, Q₀ = −2, ε = 0.2, armed only in water), Q_EXPLORE_PRIOR, Q_EXPLORE_RAW; 40/40 clean. First post placement surfaced FEAR 8/8, Q_EXPLORE 8/8, RANDOM 2/8: FEAR > RANDOM p = 0.0035; FEAR > Q_EXPLORE not shown (p = 1.0; no equivalence claimed). Q_EXPLORE needed a median 31 executed actions (FEAR zero training actions); with the prior it surfaced on its first-ever submersion 8/8. Verdict [b1_exp60_floor_48ce40118c20_verdict.json](data/b1_exp60_floor_48ce40118c20_verdict.json); lessons [baseline-floors-b1.md](../lessons/baseline-floors-b1.md). |
| [exp63b_carried_recall_prereg.md](exp63b_carried_recall_prereg.md) | 2026-11-02 | **NOT SHOWN 2026-11-07** — re-run of Exp 63 on the content-token ranker and cue path (complete; no decisive turn), so T1-16 was not raised (OD2); [Exp 63c](exp63c_scripted_recall_prereg.md) followed | One 8-turn resume, mistral-7b: all 16 carried memories reload unchanged (the restore digest equals phase 1's saved bytes), the first resumed turn surfaces 3 carried memories, and every turn's surfaced set matched the executed ranker's pick (8 of 8). Not shown: a carried memory displacing a new one on the cue's words outside the goal (R3d): the carried memories shown on later turns matched only the goal's words. Verdict [verdict.json](data/63b_carried_recall/verdict.json). |
| <!-- claim: T1-16 --> [exp63c_scripted_recall_prereg.md](exp63c_scripted_recall_prereg.md) | 2026-11-10 | **EARNED 2026-11-13** (narrow: cued by a fixed script whose phase-2 cues reuse words it planted in phase 1; content-key overlap, not meaning; one 8-turn resume, one model) — complete; the experiment PASSED its prereg 2026-11-13 (4 of 4 cue turns decisive, uncontested) and restored T1-16 by an owner reading of BF2, not its letter (owner decision 2026-11-16, DECISIONS.md BF2-R1): the row was stale, not earned, when 63c ran, and BF2 keeps only earned rows; the deciding gate R3d is new in 63b/63c, and 63b met every other gate but read not shown; the raise rests on this prereg's line "PASS → earned, narrow", frozen 2026-11-10 before any data, and the strict reading taken 2026-11-13 was replaced 2026-11-16; floor: not measured, owed at B3, and a loss there moves the row to partial, narrow: floor matched; the sole evidence: its code, n_ctx and served GGUF are machine-stamped, and only the AUT's own slot is not established (`aut_model_attribution: not_established`) | One 8-turn resume, mistral-7b, with a fixed script as narrator: all 16 carried memories reload unchanged, the first resumed turn surfaces 3 carried memories, and every turn's surfaced set matched the executed ranker's pick (8 of 8). On all 4 cue turns the planted fact's own record displaced a new memory on the cue's words outside the goal (3 v 0, 3 v 0, 4 v 0, 3 v 0; none contested; completion on all 4); both controls stayed armed and not decisive. Caveats (descriptive): the 4 of 4 was close to guaranteed by design (each cue reuses its plant's words; the AUT's echo on every cue's non-goal keys was 0); phase-1 AUT restatements of the facts are also decisive on turns 4, 5 (a 4 v 0 tie with the planted fact) and 7; fact B surfaced on turns 1–2 through a phase-1 AUT restatement, not its planted record, and fact D's planted record surfaced on control turn 6, before its cue; completion uses designer-chosen answer keys and is not a selection claim. Not shown: recall from a paraphrase, selection of the right memory, a behavioural effect, a floor. Verdict [verdict.json](data/63c_scripted_recall/verdict.json). |
| [exp09b_narrative_reflexes_prereg.md](exp09b_narrative_reflexes_prereg.md) | 2026-12-30 | **pre-registered; not run** (each run needs the owner's approval) | No result yet. Re-runs Exp 09's narrative reflex session (T3-9, STALE) under the chat format of the model file. |
| [chat_format_2071_affected_results.md](chat_format_2071_affected_results.md) | 2026-12-29 | audit list (`diagnosis`); not a result, no ledger row | Results whose model was, or probably was, prompted in the wrong chat format before #2071, and the owner's decision on each. |

### Pre-registrations, audits and process docs outside the tables

Records that carry no row above (none takes or gates a ledger claim); status in the linked file wins.

- [DESIGN_REVIEW.md](DESIGN_REVIEW.md) — the four-lens experiment-design review charter (run before building a harness).
- [narrator_defects_reassessment.md](narrator_defects_reassessment.md) — the #1301 re-assessment (2026-10-25) of every claim resting on a narrator-driven run recorded before the #1261/#1260 fixes. It gives each claim an outcome: unaffected, bounded or withdrawn. No status moves.
- [exp58_survival_wants_prereg.md](exp58_survival_wants_prereg.md) — Exp 58, frozen 2026-09-14, no live data; the "dark = danger" cue was blocked at the instrument and swapped to water ([Exp 60](exp60_drowning_avoidance_prereg.md)).
- [exp59_layered_cave_prereg.md](exp59_layered_cave_prereg.md) — Exp 59, an idea capture (2026-09-14), not a pre-registration; no harness.
- [r2_learned_bias_prereg.md](r2_learned_bias_prereg.md) — R2 learned-bias v1, superseded without data.
- [r2_learned_bias_v2_prereg.md](r2_learned_bias_v2_prereg.md) — R2 learned-bias v2 draft, superseded at the design-review gate (no harness, no run); the cluster credit was shown offline to be a messenger, not a cause (its §Outcome).
- [paired_data_audit_2026-09-20.md](paired_data_audit_2026-09-20.md) and [paired_data_audit_reaudit_2026-09-21.md](paired_data_audit_reaudit_2026-09-21.md) — the grounded-language line's paired-data audit and its re-audit on a redesigned source; measurements with no pre-registered gate.

### V1 phased attribution

| Entry | Date | Status | Decision |
|---|---|---|---|
| [12_v1_phased_attribution.md](12_v1_phased_attribution.md) | 2026-04-30 | recorded | **Clean pass.** Phase A (substrate-only) recalls token across sessions; all 7 phases recalled. Confound flags scheduled for removal in 1.0. *Bounded 2026-10-25 by the [#1301 re-assessment](narrator_defects_reassessment.md).* |
