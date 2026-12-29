# pymaxim.bio — website handoff (1.0.9 live audit 2026-08-19 · 1.1 audit 2026-08-25 · 1.1.4 refresh 2026-09-05 · 1.3.0 refresh 2026-09-19 · 1.3.1 refresh 2026-09-27 · 1.3.2 corrections 2026-10-15 · 1.3.2 refresh 2026-10-16 · 1.3.3 refresh 2026-10-24 · 1.3.4 refresh 2026-11-22 · #1461 caveats 2026-11-22 · 1.3.5 refresh 2026-12-05 · grounding corrections 2026-12-05 · 1.3.6 refresh 2026-12-17 · 1.3.7 refresh 2026-12-29)

## 1.3.7 refresh — 2026-12-29 ("What stays home"; PyPI `upload_time` 2026-12-29T19:18Z, signed tag `v1.3.7` @ `de7ea4ff`)

**Framing rule.** 1.3.7 is an early security release. It tightens what may be sent to a cloud model, what a link in a
project folder can reach, and which requests may go through a proxy. It also makes Claude work again on a fresh
install, counts Claude spend in full, and shows the model what `search_code`, `bash` and `run_tests` returned. **It
carries no new behavioural claim, and no ledger row changes status.** Security copy links the five published
advisories and describes each with its own title, severity and version range, with no reproduction steps. The upgrade
notes open with the release notes' "Check these first" list, complete and in order, every condition kept. The doctor
advisory check exists from 1.3.7 on, and the site never implies that an older install is warned by it. The device
commands are **experimental**. The Console is maxim-pulse v0.4.4 (`9af8a57`), unchanged. GL0 holds (no cross-modal or
affordance-transfer framing), and nothing implies the bare-LLM floor B2 has run. Release links:
[GitHub Release](https://github.com/dennys246/Maxim/releases/tag/v1.3.7) ·
[PyPI 1.3.7](https://pypi.org/project/pymaxim/1.3.7/) ·
[GHSA-x354-cxr9-mxj4](https://github.com/dennys246/Maxim/security/advisories/GHSA-x354-cxr9-mxj4) ·
[GHSA-jq4q-vjgq-jhx6](https://github.com/dennys246/Maxim/security/advisories/GHSA-jq4q-vjgq-jhx6) ·
[GHSA-3r8x-x4r3-wg3w](https://github.com/dennys246/Maxim/security/advisories/GHSA-3r8x-x4r3-wg3w) ·
[GHSA-h2w5-rc4p-4h5v](https://github.com/dennys246/Maxim/security/advisories/GHSA-h2w5-rc4p-4h5v) ·
[GHSA-pgv2-p7g7-2gpg](https://github.com/dennys246/Maxim/security/advisories/GHSA-pgv2-p7g7-2gpg). Site fix:
**maxim-web `docs/1-3-7` ([#50](https://github.com/dennys246/Maxim-web/pull/50))**. This section is its engine
companion, and **merges first**.

**Engine truth, read from the files at `v1.3.7`, not from memory.** `docs/announcements/release_1_3_7.md`; CHANGELOG
`[1.3.7]`; the ledger `docs/plans/behavioral_graduation_candidates.md` (v1.3.6 → v1.3.7: two trigger walks, no status
change); `docs/experiments/evidence_exceptions.json` (`release-1.3.7-T1-2`); `docs/plans/silent_wrong_exceptions.json`;
the five advisories' published records; `docs/user/cli-reference.md`, `configuration.md`, `safety.md` and `README.md`.
#2056 was an open draft when this was written, so the site says "is being withdrawn".

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | Current release 1.3.6 "Who said it", 2026-12-17 | `release_1_3_7.md` header; PyPI `upload_time`; the advisories | 1.3.7 "What stays home", 2026-12-29 UTC, with the Release, CHANGELOG and PyPI links. A danger box links the five advisories and names the three setups that upgrading alone does not fix. The evidence line follows the notes. 1.3.6 moves to the release history, its evidence line in the past tense; the older advisory boxes stay |
| `/installation/` | "Upgrading to 1.3.6" first; #1825 listed as open | `release_1_3_7.md`, every section; `[1.3.7]` Breaking for the migrations | New **Upgrading to 1.3.7**: Check these first, Breaking changes (#932, #835, #1305), Also changed, Security with the five advisories, Limits to know about, cloud models, what the agent sees, simulation reports, devices, the Console, New warnings, Known open defects (#1788, #1811, #1969, #2055, #2058; #1342, #1632). The older sections' #1825 lines gain "fixed in 1.3.7". Repeated headings shift by one (`#breaking-changes` → `-1`, and so on), and the links follow |
| `/configuration/` | "Read from (pymaxim 1.3.6)"; response files read only from the launch directory; #1825 open; no `cloud.*` or `doctor.*` settings | `[1.3.7]` Security (#1825) and Fixed (#2043, #2053); the wheel | `$MAXIM_…` variable, then `~/.maxim/util/`; never the launch directory; no `.env` in the webhook API server. Adds `doctor.advisory_check`, `cloud.session_budget_usd`, `cloud.redaction_policy`, `cloud.enabled` and the 8192 `llm.n_ctx` limit (#2045) |
| `/guides/networking/` | "To pin Claude on the large lane": `lanes.large.remote_url https://api.anthropic.com/v1` | Notes §Limits; `safety.md`; `README.md` and `cli-reference.md` (`maxim --llm claude-sonnet`) | `maxim --llm claude-sonnet`, plus a caution never to put a cloud vendor's address in a lane's remote URL, with the `config unset` commands for anyone who copied the example. Adds the key scope of `peer test` and `doctor --retry`, `--key`, setting the leader up again after a cloud model, the proxy rule and the LeaderProxy connection limits. Corrects older text: the model server listens on `127.0.0.1` and holds its own key (#1632), and a leader's public hostname is not treated as cloud |
| `/reference/cli/` | No advisory check; no `embody`, `discover`, `relocate`, `--require-media`; Console and `phrase_responses.json` lines at 1.3.6 | Notes §Security, §Devices, §The Console; `[1.3.7]` Breaking (#932); the wheel's `--help` | A **Security-advisory check** section (from 1.3.7 on), the sim-only flag errors, the new device commands as experimental, `--cloud-budget`, `--llm-n-ctx`; the Console is the same v0.4.4 |
| `/guides/simulation/cli/`, `/orchestrator/`, `/sandboxing/` | `--cloud-budget` "alone it does nothing"; `--resume-sim` prefix matching; `auto` falls back to a temp directory | `[1.3.7]` #2043, #932, #1596, #2040 | The budget works alone and caps every router; unknown or ambiguous sessions are errors; a sandbox that cannot be built refuses with exit 2; `anthropic<1` |
| `/guides/simulation/outputs/` | Lane and latency figures "populated by the leader proxy's metrics"; `provenance_schema` 4; an unmatched session "starts fresh" | `[1.3.7]` #1265, #1944 B3/B5, the B4 stamps, #2053, #932; `simulation/report.py` on the wheel; `docs/agents/simulation-experiments.md` | The session's own calls, `lane_metrics_scope` and `lane_metrics_unattributed_calls`; `provenance_schema` 5 with `operator_injections`, `aut_state_origin`, `inherited_from`, `end_stores_sha256`, `semantic_components` and `aut_turn`; Claude token totals are not comparable; the log recipe reads the `sim_exec` submit lines |
| `/systems/fear-circuit/`, `/reference/tools/`, `/concepts/architecture/`, `/concepts/operating-modes/` | A model reviews code "if a language model is available"; `run_tests` returns "structured pass/fail results"; the workspace is always writable | Notes §Security, §What the agent sees; `[1.3.7]` Fixed (`run_tests` description) | The review of code uses self-hosted models only; the tool shows the exit code and the start and end of the output; a linked workspace is refused |
| `/research/evidence/` | T1-2 stale under `release-1.3.6-T1-2`; no 1.3.7 comparability note | `evidence_exceptions.json`; notes §Evidence | Adds `release-1.3.7-T1-2` and a "Comparing runs across 1.3.7" section with the notes' three reasons (#1305, #2057, #2053) |
| `/research/evidence/`, `/research/experiments/roy-harness/`, `/research/experiments/cross-session-learning/`, `/research/experiments/` (index), `/embodiment/sem-protocol/`, `/systems/fear-circuit/`, `/systems/nucleus-accumbens/`, `/systems/anterior-temporal-lobe/`, the homepage, `src/data/experiments.json` (`exp-38`, `exp-40`, the `prior` line) | The Exp 38 and Exp 40 "dominance" result, with no notice | Notes §Evidence (#2056) | A visible notice at each place: being withdrawn, the harm never reached the agent, do not cite. The records and numbers stay, and so does the `null` status until #2056 merges. `sync:experiments` never writes the manifest, so a sync cannot erase the notice |
| `/research/experiments/cross-session-learning/` | "Current as of 2026-12-17 (pymaxim 1.3.6)" | Ledger: no status change | "Current as of 2026-12-29 (pymaxim 1.3.7)" |
| `/reference/components/` | Generated from the 1.3.6 wheel | The 1.3.7 wheel | Regenerated: 97 components, identical content; label and source links now `v1.3.7` |

**Left for the owner.**
- `docs/user/llm-setup.md` at `v1.3.7` still shows `lanes.*.remote_url https://api.anthropic.com/v1` in two places
  ("all three tiers via cloud API" and "Cloud providers"). The notes and `safety.md` forbid it. This record does not
  change that file.
- `--sim-mode generative` (the default value) without a simulation is not refused on the wheel; any other value is. The
  site keeps the notes' sentence.
- #2056's text says Exp 37 had the same missing scene effects. The 1.3.7 notes do not, so the site does not say it yet.
- When #2056 merges, the site's "is being withdrawn" becomes "withdrawn", and the two manifest entries change status.

### Acceptance checks — 1.3.7

- [x] Version line 1.3.7 "What stays home", 2026-12-29 (UTC upload time), in the `live-site-check` line format.
- [x] Five advisories linked, with their published severities and ranges; no reproduction steps.
- [x] No ledger status moved; T1-16 EARNED (narrow); T1-2 STALE under `release-1.3.7-T1-2`; T1-13/14/15 PARTIAL.
- [x] **On the wheel:** clean venv, `pip install 'pymaxim[console]==1.3.7'` from PyPI, scratch HOME: `--resume-sim`,
  `--goal` and `--sim-mode` refusals (exit 1); `--require-media` without an embodied `--mode` (exit 2); `embody`,
  `discover`, `device` and `peer test` help; the doctor advisory row; the config read paths and the ignored-file
  warnings; a cloud setup followed by a mesh setup resolves to the mesh; `rng=` keyword-only; `PROVENANCE_SCHEMA = 5`;
  contract 0.6.0 and bundle v0.4.4 @ `9af8a57`; `anthropic<1` in the metadata; components equal to `list_refs()` (97).
- [x] Site build clean (164 pages); every internal link and fragment in `dist/` resolves.
- [x] Two different readers checked the changed claims against the notes, CHANGELOG, advisories, engine docs and the wheel,
  and reported 13 and 15 points. Folded: the Exp 38/40 notice on six more places (homepage, NAc, ATL, the experiments
  index, the research-line intro, the cross-session page's limits); `fresh` and `imported` as harness-only states;
  where `--require-media` is enforced; the resumed-run stall; and older text 1.3.7 contradicts (the `ACTION_FOLLOWUP`
  log recipe, the model server's bind address and key, `is_cloud`, the unenforced mode limits). Not folded: two
  optional wording points in older text (what the review's model step covers; `run_tests`' default timeout).
- [x] Not run: a live Claude call, a real robot or a real proxy. Those lines rest on the notes and CHANGELOG.
- [ ] **Merge order:** this companion merges first, then the site PR (the owner merges both).
- [ ] **After deploy:** re-crawl the live sitemap; confirm the version line via `live-site-check`; spot-check
  `/installation/#check-these-first`, `/installation/#security`, `/guides/networking/` and `/research/evidence/`.
- [ ] **Human-only (carried):** visual, mobile and keyboard pass in a real browser of the new boxes.

## 1.3.6 refresh — 2026-12-17 ("Who said it"; PyPI `upload_time` 2026-12-17T05:06Z, signed tag `v1.3.6` @ `dbbb75fd`)

**Framing rule.** 1.3.6 is the provenance release: the lines that reach the agent's prompt say who their words came
from, a voice turn cannot run anything above the voice ceiling without a typed "yes", and with interactive mode off a
critical prompt nobody answers is refused outside a clean simulation. Sim reports carry a sealed run-evidence stamp.
**It carries no new behavioural claim, and no ledger row changes status.** There is **no new security advisory**; the
site leads with the notes' Security list (#1729, #1943, #1944, #1609, #1753, #1913, the prefetch half of #1342, #1912).
Seven changes break on purpose: the five under `### Breaking` (#1781, B0b `generate_scenario`, #1944
`approval_exempt=`, #1943 `ActionFollowup`, #1943 part 2 held-input origins), plus #1729's embedder keywords and
#1944's `loop_slot=`. The device registry is described as **experimental** and only with the notes' Devices section.
The Console is maxim-pulse v0.4.4 (`9af8a57`), contract 0.6.0, unchanged since 1.3.4; no newer pulse release is
claimed. The run-evidence stamp is described as shipped; the gate that will read it is not. GL0 holds (no cross-modal
or affordance-transfer framing), and nothing implies the bare-LLM floor B2 has run. Release links:
[GitHub Release](https://github.com/dennys246/Maxim/releases/tag/v1.3.6) ·
[PyPI 1.3.6](https://pypi.org/project/pymaxim/1.3.6/). Site fix: **maxim-web `docs/1-3-6`
([#48](https://github.com/dennys246/Maxim-web/pull/48), draft)**. This section is its engine companion, and **merges
first**.

**Engine truth, read from the files at `v1.3.6`, not from memory.** `docs/announcements/release_1_3_6.md`; CHANGELOG
`[1.3.6]` (the intro, `### Breaking`, `### Security` including "Embedder API changes (M105)", the run-evidence and
B0b entries under Added and Changed, the #1839 Fixed entries); the ledger
`docs/plans/behavioral_graduation_candidates.md` (v1.3.5 → v1.3.6: trigger walks only, no status change);
`docs/experiments/evidence_exceptions.json` (`release-1.3.6-T1-2`, the first clause under the owner's standing T1-2
rule for 1.3.x patches, 2026-12-10); `docs/plans/silent_wrong_exceptions.json`.

**New behaviour the site documents, checked on the wheel.**

- `--cloud-lane small claude-haiku` refuses the run with `CloudLaneUnserved`, exit 2; `--help` says only `large` is
  accepted.
- Every breaking keyword is required keyword-only: `approval_exempt` (`RequestInteractionTool`,
  `build_tool_registry`, `SimulationBridge`), `loop_slot` (`SimulationBridge`), `query_origin` (`ActionFollowup`),
  `origin` (`provenance_of`, `stored_percept_text`, `make_text_percept`, `PerceptionAgent.process_observation`, the
  `AutonomyController` verdict methods), `tool_resolver` and `voice_max_actions_per_minute` (`AutonomyController`
  and `.from_dict`), `role` and `llm` (`generate_scenario`, `GenerateScenarioTool`); `llm_profile=` is gone.
- `report.py` `PROVENANCE_SCHEMA = 4`; the report provenance carries `run_evidence` and `aut_model_attribution` /
  `aut_model_attribution_reasons`.
- `maxim device --help` lists `list | show | check | add | rename | forget | repin`; `maxim connect --help` exists.
- The response and whisper config read paths, `~/.maxim/config/llm.json` and `~/.maxim/robots.yaml` are unchanged
  from 1.3.5 (#1825 open).

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | Current release 1.3.5 "Quiet room", 2026-12-05 | `release_1_3_6.md` header; PyPI `upload_time` | 1.3.6 "Who said it", 2026-12-17 UTC, links to the Release, CHANGELOG and PyPI 1.3.6; "read upgrading to 1.3.6 first: it breaks in seven places". A caution box names the breaks and the two operator steps; the summary leads with the notes' security items; the evidence line follows the notes' Evidence section. 1.3.5 moves to the release history, its advisory box "fixed in 1.3.5 and later" and its evidence line in the past tense |
| `/installation/` | "Upgrading to 1.3.5" first | `release_1_3_6.md` §Upgrading and every section after Security; `[1.3.6]` Breaking and Embedder API changes | New **Upgrading to 1.3.6**: the seven breaks first, each with its CHANGELOG migration; the two operator steps (`base_url` in `llm.json`, #1913; restart a leader's LLM server, #1609); Security (no new advisory, the notes' eight items); a prompt nobody can answer; run evidence; devices (experimental); the loop; peers; the Console; new warnings (none; #1769 restated); known open defects (#1788, #1811; #1342 with its prefetch half fixed, #1632, #1825; all but #1788 due by the 1.3.7 cut). 1.3.5's `#breaking-changes`/`#security` become `-1`, 1.3.4's `-2`, and the links follow |
| `/reference/cli/` | `--cloud-lane TIER MODEL` "(e.g., small claude-haiku)"; "1.3.5 bundles the same v0.4.4"; `phrase_responses.json` "which 1.3.5 reads" | `[1.3.6]` Breaking (#1781); the notes' Devices and Console sections; the wheel | `--cloud-lane large MODEL`, medium or small refuses (exit 2); a short **Device registry (experimental)** section with the notes' commands; 1.3.6 bundles the same v0.4.4; "which 1.3.6 reads" |
| `/guides/simulation/cli/` | `--cloud-lane LANE MODEL` "Assign a cloud model to one lane" | `[1.3.6]` Breaking (#1781) | Only `large`; `medium`, `small` or a stale `MAXIM_CLOUD_LANE_{MEDIUM,SMALL}_MODEL` refuses the run (exit 2) |
| `/concepts/operating-modes/` | No 1.3.6 behaviour | Notes §Security and §A prompt nobody can answer; `[1.3.6]` Security (#1729) | New "Since 1.3.6: who said it": the voice ceiling (with no typed channel, refused at once), origin labels, unanswered prompts refused outside a clean sim |
| `/guides/simulation/interactive/` | No 1.3.6 behaviour; "bare `/new` is not handled" | Notes §A prompt nobody can answer; `[1.3.6]` Fixed (#1839) | A caution box with the notes' rule and the voice ceiling; a bare `/new` or `/display` shows its usage |
| `/guides/simulation/outputs/` | No `provenance` row | Notes §Run evidence; `[1.3.6]` Added (run-evidence sealing and stamp) and Changed (B0b attribution) | A `provenance` row: `run_evidence` sealed at the end of the run (`sealed`, `clean_sim`, the four counts), a failed seal's `null` counts and `diagnostics.seal_problems`, other keys `null` until proven (most still `null` in 1.3.6); `aut_model_attribution` `established` / `not_established`. The fence that reads it is not described |
| `/guides/simulation/scenarios/` | "The local model turns the description into a scenario file" | Notes §Run evidence; `[1.3.6]` Breaking (B0b) | The model comes from the lane config, through the router and its call accounting |
| `/research/evidence/` | T1-2 "1.3.2 … 1.3.5 each shipped with the row stale … (for 1.3.5, `release-1.3.5-T1-2`)" | `evidence_exceptions.json` `release-1.3.6-T1-2`; notes §Evidence | 1.3.6 ships it stale under `release-1.3.6-T1-2`, the first clause under the standing rule (until 1.4.0, a patch that moves no row and makes no new behavioural claim, with README, site and notes all showing T1-2 stale). Plus the notes' re-run note: Exp 60/61/62 (T1-13/14/15) stay partial, runs shift (origin labels; #1858), a re-run checks out the commit before #1858 |
| `/research/experiments/cross-session-learning/` | "Current as of 2026-12-05 (pymaxim 1.3.5)" | Ledger v1.3.5 → v1.3.6: no status change | "Current as of 2026-12-17 (pymaxim 1.3.6)" |
| `/configuration/` | "Read from (pymaxim 1.3.5)" | The 1.3.6 wheel | "Read from (pymaxim 1.3.6)"; the locations are unchanged |
| `/reference/components/` | Generated from the 1.3.5 wheel | The 1.3.6 wheel | Regenerated: 97 components, identical content; label and source links now `v1.3.6` |

### Acceptance checks — 1.3.6

- [x] Version line 1.3.6 "Who said it", 2026-12-17 (UTC upload time), in the `live-site-check` line format; links to
  the Release, CHANGELOG and PyPI 1.3.6.
- [x] No new advisory claimed; security leads, with the notes' items and nothing more.
- [x] Seven breaks lead the upgrade notes, each with its CHANGELOG migration; the two operator steps follow.
- [x] No ledger status moved; T1-16 EARNED (narrow); T1-2 STALE under `release-1.3.6-T1-2`; T1-13/14/15 PARTIAL; the
  #1858 re-run note. No JEPA, no B2 or other baseline result implied, no cross-modal framing.
- [x] Devices experimental; Console v0.4.4, contract 0.6.0.
- [x] **On the wheel:** clean venv, `pip install 'pymaxim[console]==1.3.6'` from PyPI, scratch HOME; the checks above;
  `CONSOLE_CONTRACT_VERSION` = 0.6.0; `maxim-ui.json` `describe` v0.4.4 @ `9af8a57`; components regenerated
  (`--label "pymaxim 1.3.6 (PyPI wheel)"`), 97 entries, content identical.
- [x] `pnpm build` clean (164 pages); every internal href and fragment in `dist/` resolves (13,035 checked, 0 broken).
- [x] A different reader checked about 80 changed claims against the notes, CHANGELOG, ledger, exceptions and the
  wheel. Its fixes are folded: the #1943 part-2 break split out so seven bullets show; #1729's migration and its two
  keywords in the caution box; the run-evidence row (flags vs counts, failed seal, most keys `null` in 1.3.6); the
  refusal tied to "interactive mode off"; the no-typed-channel refusal; the device data home. Not folded: its date
  flag (PyPI shows the upload at 2026-12-17T05:06Z).
- [ ] **Merge order:** this companion merges first, then the site PR (the owner merges both).
- [ ] **After deploy:** re-crawl the live sitemap; confirm the version line via `live-site-check`; spot-check
  `/getting-started/`, `/installation/#upgrading-to-136`, `#breaking-changes`, `#security` and `#breaking-changes-1`.
- [ ] **Human-only (carried):** visual, mobile and keyboard pass in a real browser of the new caution boxes.

## Grounding corrections — 2026-12-05 (not a release refresh; owner decision 2026-10-08, GL0)

**Framing rule.** In this implementation, concepts are similar by **name**, not by what they do to the body. The
EC compares within one modality (text, which today also carries `vision`-tagged percepts, or one of the sensor
channels), and no edge joins the word world to the body world. The site may not say or imply cross-modal binding, a multimodal ATL, or affordance transfer through shared
component nodes. Where it describes the 1.4 grounding line, it says the line is under way but **nothing acts on
it**: GL2a shipped record-only in 1.3.2, the rest is planned, and nothing is claimed until GL5 records an outcome. Never call the forward model "JEPA" (G2). The owner decided on 2026-10-08 to correct
pymaxim.bio in the same window as GL0. It was owed from then until this pass, and it moves no ledger row. Site fix:
**maxim-web `docs/grounding-corrections` (draft, merges after this record)**.

**Engine truth, read from the files on `main` at `bafb8e46`, not from memory.**
- `docs/wiring/body-and-word-worlds.md` §1 (the modality table: text 768-d at 0.44 and the sensor channels 384-d at
  0.85; affordance concepts are the embedding of the NAME), §2 (no cross-modal link is written, keyed, read and
  acting; `Hippocampus.retrieve_cross_modal` has no `src/` caller), §4 break 3 (annotators look concepts up by exact
  name; shared words such as `jet` link unrelated affordances) and §5 (components close to their compound, about
  0.73, never get their own node; T1-5 DROPPED 2026-10-08; its behavioural claim was never measured).
- `src/maxim/memory/atl.py` module docstring: "Here it is not cross-modal: concepts are keyed by name".
- `src/maxim/similarity/ec.py` module docstring: "'Multi-modal' here never means cross-modal: substrate completion
  is **per modality** … there is no cross-modality comparison"; `find_similar` is LSH-structured but a single-bucket
  scan (D51).
- `src/maxim/imagination/trigger.py::_make_aff_encoder`: affordance names are encoded by a `LinguisticEncoder` with
  `ConceptDecomposer(strategy=AffordanceDecompositionStrategy())`, not the spaCy decomposer.
- CHANGELOG `[1.3.2]`: "A body-consequence record for every tool the agent runs on its own body (grounding GL2a;
  record-only, no behaviour change)"; `docs/plans/autonomic_layer.md` header "GL2a BUILT (#1194, record-only)".
- `src/maxim/tools/introspection.py::SimilaritySearchTool`: "multi-modal" there means structural, temporal and
  semantic situation signatures (`EntorhinalCortex.find_similar_by_memory`), not sensory modalities.
- `docs/experiments/concept_decomposition_validation.md`: `pattern_complete_or_separate(threshold=0.70)`, with
  vision "proxy" embeddings that are mpnet encodings of the label text.
- `docs/experiments/README.md` row for `p4_stage1_mechanism.md`: "on synthetic embeddings; Stage 2 plug-in with real
  CLIP deferred".
- `docs/plans/grounding.md` header ("Every mechanism enters as `[engineering]`; nothing here claims behaviour until
  GL5 records an outcome"), its three sub-plans (autonomic layer GL2, thalamic relay GL3, latent forward model
  GL4–GL5), §"Open owner decisions, by stage" GL0 start (the 2026-10-08 decision to correct pymaxim.bio in the same
  window), and DECISIONS.md 2026-10-07 (G1–G8).

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/embodiment/sem-protocol/` (imagination, Register step) | "affordance names are decomposed into concepts (`fire_breath` → *fire*, *breath*)", "what a shared *fire* node across two entities would be built on" | worlds §5 items 4–5; §4 break 3 | Encoded by name. Components close to the compound form no node, so no shared *fire* node exists. Affordances relate only by compound-name similarity (*flame jet* → *fire breath*; `jet` links unrelated affordances). No behavioural transfer was measured; T1-5 dropped 2026-10-08. Link worlds §5. |
| `/systems/concept-decomposition/` strategy table, `AffordanceDecompositionStrategy` | "so affordance names get concept nodes too" | worlds §5 item 4 | It encodes all three strings, but a component close to its compound pattern-completes into the compound's node; compound-name similarity only. |
| `/systems/concept-decomposition/` frontmatter, intro, "The problem it solves", pipeline paragraph | "break cross-session and cross-modal recall"; "from a camera frame of a mug"; "Hebbian edge from *mug* to the vision embedding"; "bind to vision-mug"; a "Cross-modal retrieval" bullet; "cross-modal retrieval … unchanged" | worlds §1–§2; validation record | Remove the cross-modal framing. Add that decomposition works inside the text modality and nothing in the shipped runtime compares a text node with a sensor node. Add a Limitations bullet: +63.6 pp at 0.70 with text labels standing in for vision; the retrieval call has no caller and the episode binding is dormant (D6). |
| `/systems/concept-decomposition/` modality gate | "CLIP embeddings from vision, proprioceptive readings, and SEM affordance labels bypass it" | worlds §1 (`vision` tag = `LinguisticEncoder` over the percept's text); `trigger.py::_make_aff_encoder` | Sensor readings and `vision`-tagged percepts (text today) skip it; affordance names use their own `AffordanceDecompositionStrategy` encoder. (Found by the reviewer: the old line contradicted the corrected strategy row.) |
| `/systems/entorhinal-cortex/` intro | quotes "multi-modal similarity routing with Phase 4 neural embeddings" | worlds §1; `ec.py` docstring | Within each modality: text (and `vision`-tagged percepts) in a language embedding (768-d with sentence-transformers), each sensor channel in its own 384-d space; nothing in the shipped runtime compares a text node with a sensor node. |
| `/systems/entorhinal-cortex/` decomposition paragraph | "a `mug` node from another session or a camera frame" | worlds §1–§2 | Drop "or a camera frame". (Found by the re-grep; same framing as the item above.) |
| `/systems/entorhinal-cortex/` "How it connects" | "EC → ATL (grounding)"; "Without EC, ATL would have to match concepts by string" | worlds §4 break 3; `atl.py` docstring | Rename the bullet "(concept identity)". Say the ATL is keyed by name: annotators look a concept up by exact name, so a paraphrase merged under another node's name is invisible to them. |
| `/systems/anterior-temporal-lobe/` intro | "the brain's semantic hub … Maxim's ATL plays the same role" | `atl.py` docstring | Add: in this implementation it is name-keyed, not a multimodal hub. |
| `/memory/overview/` ATL paragraph | "the brain's semantic hub" with no qualifier for Maxim | `atl.py` docstring | Add "name-keyed rather than a multimodal hub". (Found by the re-grep.) |
| `/reference/tools/` `similarity_search` row | "multi-modal LSH nearest-neighbor" | `SimilaritySearchTool`, `find_similar_by_memory`; `ec.py` docstring | Nearest-neighbour over situation signatures (structural, temporal, semantic features), not across sensory modalities; LSH-structured but a single-bucket scan as shipped (D51). |
| `src/data/experiments.json` `concept-decomposition-validation` | "+63.6 pp improvement in concept-level cross-modal recall" | validation record | "+63.6 pp in concept-level cross-modal retrieval, with label-text embeddings standing in for vision, at EC threshold 0.70. Neither that call nor its episode binding is live in the shipped runtime." (The site caps a finding at 200 characters.) |
| `src/data/experiments.json` `p4-stage1-mechanism` | "Cross-modal binding plumbing is shipped end to end." | experiments README row; worlds §2 | A mechanism PoC on synthetic embeddings; the retrieval call it added has no caller in the shipped runtime; Stage 2 with real vision embeddings was deferred. |
| `/research/evidence/` "Where this is going" | nothing on grounding | `grounding.md` header and sub-plans | One paragraph, "Grounding is under way, but nothing acts on it yet": concepts are similar by name today, and nothing joins the word and body sides. The 1.4 line (autonomic body-consequence code; thalamic relay with receptors and afferent tracks; action-conditioned forward model). Its first piece, GL2a, shipped record-only in 1.3.2 and nothing reads it to act. Each part enters as engineering, and nothing is claimed until GL5 records an outcome. No "JEPA". |

**Left as they are.** `/memory/engrams/` already states the `[DANGEROUS]` removal (#910) correctly. The Angular Gyrus
pages are already correct. `/systems/suprachiasmatic-nucleus/` already says pre-activation has been dormant since
2026-05-26. `/concepts/architecture/`, which §GL0 lists as likely carrying the transfer framing (UNVERIFIED), was
read: it has no shared-node or transfer framing, which closes that item.

Noticed but outside this correction, for the owner to decide:
- `/research/experiments/roy-harness/` says the Roy plan "revives only when cross-modal alignment ships". The
  alignment plan its trigger refers to, `deferred/jepa_cross_modal_alignment.md`, was SUBSUMED on 2026-10-07 (G5).
- `/concepts/architecture/` says "The EC's grid cells create abstract representations…", while `ec.py`'s docstring
  says it does not implement grid cells.
- The site lists `concept-decomposition-validation` as `earned`; `docs/experiments/README.md` says `recorded`.
- Engine side: `docs/experiments/README.md`'s `p4_stage1_mechanism.md` row still says "Cross-modal binding plumbing
  shipped end-to-end", the sentence this pass removes from the site.

**Merge order.** This record merges first, then the site PR. The site PR template now carries "Engine companion
merged: #___", because the order slipped at 1.3.3 (site #39 merged before engine #1434) and at 1.3.5 (recorded
above).

### Acceptance checks — grounding corrections

- A grep of `src/content` and `src/data` finds no "multi-modal" or "cross-modal" that describes Maxim's EC, ATL,
  decomposition or affordances as joining modalities, and no "shared *fire* node". (Roy's revival trigger and the P4
  history pages are left as described above.)
- The forward paragraph says nothing acts on the line yet, names GL2a as record-only and GL5 as the first claim stage, and never says "JEPA".
- `pnpm build` is clean, and internal links and fragments in `dist/` resolve.
- A different reader checked each changed sentence against the sources above.
- After deploy, the live `/research/evidence/`, `/systems/entorhinal-cortex/` and `/systems/concept-decomposition/`
  carry the new text.

## 1.3.5 refresh — 2026-12-05 ("Quiet room"; PyPI `upload_time` 2026-12-05T04:45Z, tag `v1.3.5` @ `36b4fd95`)

**Framing rule.** 1.3.5 makes the agent's gates hold: plan approval, the framing of untrusted text, and an offline
mode the process enforces. Fewer private words reach the logs and the cloud. Every LLM call is attributed to the
agent and role that made it, or recorded as `unattributed`. **It carries no new behavioural claim, so no evidence or
ledger wording on the site moves because of 1.3.5.** Three changes break on purpose (#1225, #1227, #1228, under
`### Breaking`); more break some callers (the CHANGELOG's "Also breaking for some callers" bullet). The upgrade notes
put the breaking changes first, each with its migration as the CHANGELOG states it. Security copy links the four
advisories, all published 2026-12-05 (04:46Z to 04:47Z), and describes each with the release notes' own sentence and
nothing more (no severity, which only the advisories give). The Console is maxim-pulse v0.4.4, contract 0.6.0,
unchanged since 1.3.4; no newer pulse release is claimed. Release links:
[GitHub Release](https://github.com/dennys246/Maxim/releases/tag/v1.3.5) ·
[PyPI 1.3.5](https://pypi.org/project/pymaxim/1.3.5/) ·
[GHSA-vqv5-8452-qvm5](https://github.com/dennys246/Maxim/security/advisories/GHSA-vqv5-8452-qvm5) ·
[GHSA-6q46-55c7-j3qr](https://github.com/dennys246/Maxim/security/advisories/GHSA-6q46-55c7-j3qr) ·
[GHSA-rjg9-f5r9-7x7p](https://github.com/dennys246/Maxim/security/advisories/GHSA-rjg9-f5r9-7x7p) ·
[GHSA-rm3x-grr2-hfff](https://github.com/dennys246/Maxim/security/advisories/GHSA-rm3x-grr2-hfff). Site fix:
**maxim-web `docs/1-3-5` ([#44](https://github.com/dennys246/Maxim-web/pull/44), merged 2026-12-05T05:42Z, ahead of this record by mistake)**. This section is its engine companion.

**Engine truth, read from the files at `v1.3.5`, not from memory.** `docs/announcements/release_1_3_5.md`; CHANGELOG
`[1.3.5]` (the intro bullets, including "Also breaking for some callers", `### Breaking`, `### Security`, and the
Fixed entries for #1185 plan approval, GHSA-6q46 and the `opentelemetry-api` cap); the ledger
`docs/plans/behavioral_graduation_candidates.md` (v1.3.4 → v1.3.5 adds walk notes only; no row changes status); and
the four advisories' published records (all `<= 1.3.4`, patched `1.3.5`).

**New behaviour the site documents, checked on the wheel.**

- `maxim serve` prints the console token only to a terminal: under a pty the banner carries the `#token=` URL; with
  stdout redirected to a file the token does not appear, and the banner says to use `maxim serve --show-token` or
  read `~/.config/maxim/console_token`.
- An explicit llm.json provider entry no longer inherits the active profile's `base_url`, `api_key_env` or
  `api_key` (GHSA-rjg9-f5r9-7x7p). The site has no provider-entry page, so this is stated in the upgrade notes only.
- The `console`, `llm-server` and `comms` extras require `opentelemetry-api!=1.46.0,>=1.44` (wheel metadata). The
  upgrade line is the notes': `pip install -U opentelemetry-api`.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | Current release 1.3.4 "Robot and recall", 2026-11-22 | `release_1_3_5.md` header; PyPI `upload_time` | 1.3.5 "Quiet room", 2026-12-05 UTC, links to the Release, CHANGELOG and PyPI 1.3.5. A caution box names the three breaks; a danger box links the four advisories with the notes' sentences and the rotation steps. The summary and the evidence line follow the notes (T1-16 stays EARNED (narrow); T1-2 STALE under `release-1.3.5-T1-2`; T1-13/14/15 PARTIAL). 1.3.4 moves to the release history, its boxes kept, its evidence line in the past tense |
| `/installation/` | "Upgrading to 1.3.4" first | `[1.3.5]` Breaking, the "Also breaking" bullet, Security, Fixed; `release_1_3_5.md` | New **Upgrading to 1.3.5**: **Breaking first** (#1225, #1227, #1228, each with its CHANGELOG migration), then every "Also breaking for some callers" item, including provider inheritance and the serve token; Security (the four advisories, the rotation steps, the notes' eight items); other changes (the otel line first); the gates; offline; routing and identity; robots; memory; the Console; known open defects (the 11 committed exceptions). 1.3.4's `#breaking-changes` and `#security` become `-1`, and the links to them follow |
| `/reference/cli/` | "At start the server prints a one-time sign-in URL"; "1.3.4 bundles v0.4.4" | `[1.3.5]` Security (lane-key redaction entry); the wheel | The sign-in URL prints only when stdout is a terminal; a redirected stdout gets where to read the token; through 1.3.4 the banner leaked it (GHSA-rm3x), so rotate with `--rotate-token`. 1.3.5 bundles the same v0.4.4 |
| `/configuration/` | `llm.json` listed at `~/.maxim/llm.json`; no `llm.offline`; `MAXIM_ROBOT_NAME` "Robot identifier" | `release_1_3_5.md` Upgrading and Offline; the wheel (`user_config() / "llm.json"`) | `config/llm.json`; a note that the launch directory is no longer read (response and whisper config still are, #1825 open); `maxim config set llm.offline true` (macOS and Linux); `MAXIM_ROBOT_NAME` alone no longer enters the robot runtime |
| `/concepts/operating-modes/` | "a non-interactive run still answers every confirmation 'yes'" | `[1.3.5]` Fixed, #1185 plan approval | A non-interactive "yes" is a machine approval: at SUPERVISED its auto-yes is refused; a headless PLANNING run runs allow-listed tools and refuses anything that needs a person. #922 still open |
| `/guides/simulation/interactive/` | "The engine still ships a module with … a `sim>` prompt" | `[1.3.5]` "Also breaking" (#1840); `src/maxim/simulation/interactive.py` at v1.3.4 holds the `sim>` loop, absent at v1.3.5 | The REPL's module is deleted in 1.3.5 |
| `/reference/components/` | Generated from the 1.3.4 wheel | The 1.3.5 wheel | Regenerated: 97 components, identical content; label and source links now `v1.3.5` |

**Follow-ups, owner decision 2026-12-05.** #44 held two evidence-page lines that `git grep 1.3.4` finds. The owner
chose to update them, in a separate site PR, [maxim-web #45](https://github.com/dennys246/Maxim-web/pull/45):

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/research/evidence/` (T1-2 row) | "1.3.2, 1.3.3 and 1.3.4 each shipped with the row stale … (for 1.3.4, `release-1.3.4-T1-2`)" | `evidence_exceptions.json` at v1.3.5 (`release-1.3.5-T1-2`, STALE, release 1.3.5); `release_1_3_5.md` § Evidence | Adds 1.3.5, names `release-1.3.5-T1-2`. No status moves |
| `/research/experiments/cross-session-learning/` | "Current as of 2026-11-22 (pymaxim 1.3.4)" | Ledger v1.3.4 → v1.3.5: no row changes status | "Current as of 2026-12-05 (pymaxim 1.3.5)" |

The reader's pre-existing configuration finding is fixed on its own, as the owner asked, in
[maxim-web #46](https://github.com/dennys246/Maxim-web/pull/46). `/configuration/` and `/reference/cli/` put the
voice and keyboard response files under `~/.maxim/`. In the 1.3.5 wheel those files are read from an env var, then
`./data/util/`, then `./`, and `whisper.json` from `$MAXIM_WHISPER_CONFIG`, then `~/.maxim/util/whisper.json`, then
`./whisper.json` (#1825, open). The page now says so.

**Not in this refresh (owed).** The grounding-claims correction (the 2026-10-16 audit) is still separate.

### Acceptance checks — 1.3.5

- [x] Version line 1.3.5 "Quiet room", 2026-12-05 (UTC upload time), in the `live-site-check` line format; links to
  the Release, CHANGELOG and PyPI 1.3.5.
- [x] Four advisories linked, each with the notes' sentence; scope `<= 1.3.4`, fixed in 1.3.5; the rotation steps as
  the notes give them (remote lane key; console token where serve output went to a log file or journal; a Reachy
  Mini's journal). No severity stated.
- [x] Breaking changes lead the upgrade notes, each with its CHANGELOG migration; every item of the "Also breaking
  for some callers" bullet is listed.
- [x] No evidence or ledger wording moved; the 1.3.5 evidence line repeats the notes' Evidence section.
- [x] Console v0.4.4, contract 0.6.0; no newer pulse release claimed.
- [x] **On the wheel:** clean venv, `pip install 'pymaxim[console]==1.3.5'` from PyPI, run with a scratch HOME.
  `AgentConfig(with_bio_stack=True, remembers=False)` raises `AgentConfigContradiction` (a `ValueError`);
  `CallRole` has `AGENT`, `AUT`, `NARRATOR`; `MaximAgent`/`ExecAgent` require `shared_router` and `role`;
  `exec_agent.BUILD_OWN` imports; `run_loop_stack` requires `identity`; `WorkingMemorySet.add` requires
  `provenance`; `Provenance` is operator/external/internal; `maxim.runtime.loop_state.safe_agent_name` and
  `maxim.utils.prompt_text.bounded_words` import; `maxim.simulation.interactive` and
  `PolicyType.ASK_ORCHESTRATOR` are gone; `maxim config set llm.offline true` is accepted; `--device` and
  `--unpinned` in `maxim --help`; the serve token check above; the site's robots.yaml example loads under the
  strict `RobotsConfig.from_yaml`; `CONSOLE_CONTRACT_VERSION` = 0.6.0; `maxim-ui.json` `describe` v0.4.4 @
  `9af8a57`, contract 0.6.0. Components regenerated (`--label "pymaxim 1.3.5 (PyPI wheel)"`); the 97 refs equal
  `ComponentRegistry().list_refs()`.
- [x] `pnpm build` clean (164 pages); every internal href and fragment in `dist/` resolves (15,260 checked, 0
  broken).
- [x] A different reader checked about 120 changed claims against the notes, CHANGELOG, ledger, advisories and the
  wheel. Its 5 fixes are folded: #1228's `agent_profiles.exec_agent` bypass and own-router lines; #1685's cost
  (pre-upgrade memories drop out of semantic search); "`--show-token` in a terminal" overstated; typed payloads
  "did not come in 1.3.4 or 1.3.5"; the 1.3.1 limit put in the past tense. Kept by decision: "affect pymaxim 1.3.4
  and earlier" comes from the four advisories' published ranges (the notes give no range). Noted, pre-existing:
  `/configuration/`'s table lists the response and whisper files under `~/.maxim/`, while #1825 says the launch
  directory is in effect where they are read.
- [ ] **Merge order:** this companion merges first, then the site PR (the owner merges both, with a merge commit).
  **Missed:** #44 merged at 05:42Z while this record was open, so the site went live ahead of it. #45 and #46 wait
  for this record.
- [ ] **After deploy:** re-crawl the live sitemap; confirm the version line via `live-site-check`; spot-check
  `/getting-started/`, `/installation/#upgrading-to-135`, `#security`, `#breaking-changes` and
  `/reference/cli/#console-server`.
- [ ] **Human-only (carried):** visual, mobile and keyboard pass in a real browser, especially the new danger box.

## #1461 caveats — 2026-11-22 (the #1301 re-assessment on the site; not a release refresh)

**Framing rule.** [`narrator_defects_reassessment.md`](../experiments/narrator_defects_reassessment.md) (recorded
2026-10-25, #1301) re-assessed every narrator-driven claim recorded before the #1260 and #1261 fixes. **No ledger
row changes status.** The site marks each affected claim where it is stated, with a dated note in the record's own
outcome: **withdrawn** (not supported until re-run on the fixed path, #1461), **bounded** (with the record's
caveat), or left alone when the record says **unaffected**. Nothing is caveated that the record does not cover.
The 1.3.4 refresh (Maxim-web #41) already recorded the re-assessment on `/research/evidence/`; this pass reaches
every other page. Site fix: **maxim-web `docs/1461-caveats`
([#42](https://github.com/dennys246/Maxim-web/pull/42))**. This section is its engine companion.

**Engine truth, read from the files, not from memory.** `narrator_defects_reassessment.md` at `origin/main` (its
three outcome tables and "What is owed"), and CHANGELOG `[1.3.4]` § Changed, the "Evidence re-assessment" entry.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/` (homepage) | "tested across four frontier models and dominated in all of them" | Public surfaces, CHANGELOG 1.0.0 row | Dominance at GPT-4o, DeepSeek-V3 and R1; Sonnet's verdict on first contact alone; links the evidence page's dated entry |
| `/research/experiments/roy-harness/` | Sonnet +0.40 SD in the Exp 38 table; "all five models" with no qualifier; Exp 37, 40, 44 and the Roy nulls uncaveated | T1-2 rows; Exp 40, Exp 44, Exp 18, Roy-1a/3 and Exp 30/33/34 rows | A dated caution box (withdrawn, bounded, unaffected for this page). Sonnet's interaction and three ablation values withdrawn (A 0.67 over 3 of 5 trials, B 1.00). Exp 37 bounded with the post hoc +1.43 → +1.32 and +2.11 → +1.81. Exp 40 bounded (45 `respond` calls). Exp 44 bounded (the 44b planning prompts). Exp 18's `respond` counts withdrawn and its tool shift bounded. Roy-1a, Roy-3 and Exp 30/33/34 bounded, without citing their salience, episode or `respond` counts; Exp 32's `respond` count withdrawn; Exp 29 unaffected. L6 and L8 bounded |
| `/research/experiments/cross-session-learning/` | "memory survival 1.0, behavioural recall 0" as shown directly; Exp 12 "clean pass" with the Acting Coach count only confounded; the August heartbeat counts uncaveated | Hippocampal recall, Exp 12, T1-1 heartbeat and T1-2 rows | Hippocampal recall: memory half stands, behavioural half withdrawn, with the record's counter-evidence (Run #1 / Run #2, direct injection). Exp 12's 7/7 bounded and its Acting Coach count withdrawn. Heartbeat counts bounded (follow-up episodes; all 7 `respond` calls outage fallbacks). Exp 37 bounded |
| `/research/evidence/` | Exp 12 7/7, the heartbeat, the counter-prior null and the hippocampal entry uncaveated in place | As above | Dated notes in place; the summary table names Sonnet's withdrawal |
| `/research/cradle/`, `/research/limits/` | Exp 11 uncaveated; L6 and L8 uncaveated | Exp 11/08/e0 row; L6 and L8 rows | Exp 11: infrastructure stands, behavioural observations ran with the defect. L6 bounded by the prompt line only; L8's drift comparison bounded (6 → 32 `respond` calls) |
| `/systems/anterior-temporal-lobe/`, `/systems/nucleus-accumbens/`, `/embodiment/sem-protocol/` | "across four frontier models" | Public surfaces row | GPT-4o, DeepSeek-V3 and R1, bounded; Sonnet on first contact alone |
| `/research/experiments/<slug>/` (manifest) | No re-assessment on the experiment pages | Each experiment's row | Dated outcomes on Exp 10, 12, 16, 18, 23, 30, 32, 33, 34, 37 (both), 38, 40, 44, 44b, 11, 08 component damage, e0, hippocampal recall and sem_tool_discovery_s1 |

**Left uncaveated on purpose.** The substrate-primary Roy iterations, Exp 29, Exp 41/42/42b, Exp 09 and Exp 63's
gates (the record: unaffected). `08_deliberation_system.md` (the record gives it no outcome). The Roy-2 / Exp 18
test-time valence KS (KS = 0.291, p = 0.023): the record's Exp 18 row does not address it, and the owner ruled
2026-11-22 to leave it uncaveated.

### Acceptance checks — #1461 caveats

- [x] Every claim the record withdraws is marked withdrawn where the site states it, naming #1461.
- [x] Every bounded claim on the site carries the record's caveat, with its numbers.
- [x] Nothing the record marks unaffected, or does not cover, carries a caveat.
- [x] No status changes on the site.
- [x] `pnpm build` clean; experiments manifest valid; every internal href and fragment in `dist/` resolves (0 broken).
- [x] A different reader checked 51 caveats against the record. Its 9 findings are folded: 3 missed citations
  (homepage, Exp 10, the Exp 12 table row) and 6 misstatements ("three frontier models" dropped Sonnet; Exp 29
  swept into the Roy nulls; "every 44b prompt" for planning prompts; Exp 11's counts; an uncovered Exp 08 entry;
  "one value" for four).
- [ ] **After merge/deploy:** spot-check `/`, `/research/experiments/roy-harness/`, `/research/experiments/exp-38/`
  and `/research/experiments/cross-session-learning/` live.
- [ ] **Trigger (from the record):** any new citation of a withdrawn result waits for its #1461 re-run on the fixed path.

## 1.3.4 refresh — 2026-11-22 ("Robot and recall"; PyPI `upload_time` 2026-11-22T19:02Z, signed tag `v1.3.4` @ `b98954f7`)

**Framing rule.** 1.3.4 ships the defects maxim-pulse found on a real Reachy Mini running 1.3.3, Talk's recall across
sessions, and a stop that saves before it is killed. Some changes break on purpose, so the upgrade notes put the
breaking changes first, each with its migration line as the CHANGELOG states it. Robot motion copy says only what
the notes say (refusals before a motor moves, the path check, the fresh pose read) and claims no robot run passed;
the full embodied run is owed (#1708) and the head-yaw oddity (#1707) is stated as the notes state it. Recall is
"shares a word", not meaning (#1516). The site claims no more than `release_1_3_4.md` does. Security copy links the
two advisories, published 2026-11-22 19:07Z, and gives their scope at the level the advisories give it. Release
links: [GitHub Release](https://github.com/dennys246/Maxim/releases/tag/v1.3.4) ·
[PyPI 1.3.4](https://pypi.org/project/pymaxim/1.3.4/) ·
[GHSA-8r36-g3rm-mf85](https://github.com/dennys246/Maxim/security/advisories/GHSA-8r36-g3rm-mf85) ·
[GHSA-7xgg-5cm6-g46f](https://github.com/dennys246/Maxim/security/advisories/GHSA-7xgg-5cm6-g46f). Site fix:
**maxim-web `docs/1-3-4` ([#41](https://github.com/dennys246/Maxim-web/pull/41))**. This section is its engine
companion.

**Engine truth, read from the files at `v1.3.4`, not from memory.** `docs/announcements/release_1_3_4.md`, CHANGELOG
`[1.3.4]` (its `### Breaking` and `### Security` sections, and the two entries marked Breaking under `### Changed`:
#1338 and #1435), ledger rows T1-16, T1-2 and T1-13/14/15, `evidence_exceptions.json` `release-1.3.4-T1-2`, the
notebook index rows for Exp 63, 63b and 63c, `narrator_defects_reassessment.md`, and both advisories' published
text. Where the brief and the files disagreed, the files won: the release is **"Robot and recall"** (the brief
said "The robot and recall fixes"), and the advisories scope both defects to the `strict` *and* `standard`
policies (the brief said strict). GHSA-7xgg-5cm6-g46f's inbound-messages path exists only "since #1481", a 1.3.4
fix, so the site's `<= 1.3.3` sentence names the follow-up tool-results path only. The site does not cite #1739,
which neither the notes nor the CHANGELOG number.

**Corrections owed since 1.3.3.**

- **Typed payloads.** The 1.3.3 refresh said contract 0.7.0 would come in 1.3.4. It did not (owner decision
  2026-11-02); the contract stays 0.6.0, and typed payloads (#1336) wait for a pulse release built for 0.7.0, as
  the 1.3.4 notes say. No new target release is named.
- **T1-16 was never shown stale on the site.** The site said "earned (narrow), 2026-10-04, Exp 63" through the
  whole STALE window (2026-10-25 to 2026-11-13). It now carries the ledger status verbatim, the stale window, Exp
  63b's NOT SHOWN, and the owner reading of BF2 behind the raise.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | Current release 1.3.3 "Release pipeline", 2026-10-24 | `release_1_3_4.md` header; PyPI `upload_time` | 1.3.4 "Robot and recall", 2026-11-22 UTC, links to the Release, CHANGELOG and PyPI. A caution box lists the five breaks; a danger box after it links both advisories with "upgrade to 1.3.4". The release summary, the head-yaw oddity and the evidence line follow the notes. 1.3.3 moves to the release history |
| `/installation/` | "Upgrading to 1.3.3" first; "typed payloads (0.7.0) are planned for 1.3.4" | `[1.3.4]` Breaking, Security, Changed; `release_1_3_4.md` | New **Upgrading to 1.3.4**: **Breaking first** (#1315 `ToolPolicy`, #1342 workspace, #1715 `pool_s`, #1338 `create.pool`/`create.router`, #1435 speakers), each with its migration; Hippocampus `_format_version` 1.2; Security (the advisories, then the notes' three items); the robot; recall; stopping (`maxim llm reap`); the atonia gate; the Console. The 1.3.3 typed-payload line corrected |
| `/reference/cli/` | "1.3.3 bundles v0.4.2 … 0.7.0 planned for 1.3.4" | `[1.3.4]` Changed (v0.4.4 entry); the wheel's `maxim-ui.json` | 1.3.4 bundles v0.4.4 (`9af8a57`), contract 0.6.0; typed payloads did not come in 1.3.4 |
| `/research/evidence/` | Cross-session persistence "earned (narrow), 2026-10-04, by Exp 63"; T1-2 exceptions through 1.3.3 | Ledger T1-16, T1-2; `evidence_exceptions.json`; `narrator_defects_reassessment.md`; `[1.3.4]` Changed (#1301/#1461) | T1-16 "EARNED 2026-11-13 (narrow: …)" copied whole, Exp 63c as evidence, the stale window, 63b NOT SHOWN, the BF2 owner reading, floor not measured, slot not established. T1-2 under `release-1.3.4-T1-2`. Dated entries: 2026-10-25 Exp 63 stale; 2026-10-25 the re-assessment (the six withdrawn results and the bounded list, as the CHANGELOG lists them); 2026-11-07; 2026-11-13/16 |
| `/research/experiments/` (manifest, cross-session walkthrough) | Exp 63 earned and the line's best; no 63b or 63c | Notebook index rows | Exp 63 "stale since 2026-10-25, re-run by Exp 63b and 63c" (a new site status, "stale, re-run"; not "superseded", which no engine file says); 63b (not shown) and 63c (earned, narrow) added, with their own pages; the walkthrough section covers all three |
| `/memory/engrams/` | "Evidence: Exp 63" | Ledger T1-16 | Exp 63c |
| `/reference/components/` | Generated from the 1.3.3 wheel | The 1.3.4 wheel | Regenerated; 97 components, links pinned to `v1.3.4` |

**Not in this refresh (owed).** The re-assessment withdraws or bounds results that site pages still quote in
places outside the files above (Exp 12, Exp 18, Exp 32, Exp 38 Sonnet, the hippocampal-recall "behavioural recall
0", sem_tool_discovery_s1, and the bounded list). The evidence page now records the withdrawal, but the
per-page caveats are a follow-up sweep. Notebook entries still missing from the site manifest:
`b4_exp37_floors_prereg.md`, `e1_conflict_prereg.md`, `grounding_census.md`, `narrator_defects_reassessment.md`,
`reproduction.md`. The 2026-10-16 audit's grounding corrections are untouched.

### Acceptance checks — 1.3.4

- [x] Version line 1.3.4 "Robot and recall", 2026-11-22 (UTC upload time), in the `live-site-check` line format;
  links to the Release, CHANGELOG and PyPI 1.3.4.
- [x] Both advisories linked with "upgrade to 1.3.4", rated medium, `<= 1.3.3`, patched in 1.3.4; scope as the
  advisories give it (cloud routing under `strict` or `standard`; local-only and `relaxed` unaffected; 7xgg's
  inbound path stated as new in 1.3.4). The security copy is two site commits (`b148782`, `353aa1f`), droppable
  together.
- [x] Breaking changes lead the upgrade notes, each with its CHANGELOG migration line.
- [x] Motion copy as the notes give it; no robot run claimed as passed; #1707 and #1708 stated.
- [x] T1-16, T1-2 and T1-13/14/15 copied from the ledger with their scope (T1-13/14/15 as the notes put it, "floor
  matched under BF2"; T1-16's claim keeps "a fixed script's, not a person's").
- [x] Typed payloads: no 1.3.4 promise left (`git grep -n "0\.7\.0"`); no new target release named.
- [x] **On the wheel:** clean venv, `pip install pymaxim==1.3.4` from PyPI. `ToolPolicy.unrestricted/only/deny`
  exist; `Executor(tool_registry, *, policy: ToolPolicy, …)`; `TimeoutPolicy(connect_s, read_s, pool_s)`, no
  `total_s`; `create.pool(*, max_workers, llm_router)`; `maxim.advisor` and `maxim.utils.audio.start_device_player`
  import; `CONSOLE_CONTRACT_VERSION` = 0.6.0; `maxim-ui.json` `describe` v0.4.4 @ `9af8a57`, contract 0.6.0;
  `maxim llm reap` and `maxim --tts` in `--help`. Components regenerated (`--label "pymaxim 1.3.4 (PyPI wheel)"`);
  the 97 refs equal `ComponentRegistry().list_refs()`.
- [x] `pnpm build` clean (159 pages); experiments manifest valid; every internal href and fragment in `dist/`
  resolves, 0 broken (fragments compared percent-decoded).
- [x] A different reader checked about 75 changed claims against the notes, CHANGELOG, ledger, notebook index,
  exceptions file, both advisories and the wheel. Its 6 findings are folded: the 7xgg inbound scope; Breaking
  before Security; Exp 63 "stale, re-run", not "superseded"; the T1-13/14/15 scope; the uncited #1739 dropped; the
  Talk lead and T1-16 claim qualifiers.
- [ ] **After merge/deploy:** re-crawl the live sitemap; confirm the version line via `live-site-check`;
  spot-check `/getting-started/`, `/installation/#upgrading-to-134`, `#security`, `#breaking-changes` and
  `/research/evidence/#cross-session-memory-persistence`.
- [ ] **Human-only (carried):** visual, mobile and keyboard pass in a real browser, especially the new danger box.

## 1.3.3 refresh — 2026-10-24 ("Release pipeline"; PyPI `upload_time` 2026-10-24T00:00Z, signed tag `v1.3.3` @ `c9619217`)

**Framing rule.** 1.3.3 makes **no new behavioural claim**. It ships three things: the fixes maxim-pulse found
in the Console, the Console's live stream from a clean `pymaxim[console]` install, and the first release CI
publishes from a signed tag. The security changes lead. **Every spawned llama-cpp-server now requires a key,
solo included (#1314)**, so the reader must upgrade every maxim on a host together and stop any server an older
maxim started. The site claims no more than `release_1_3_3.md` does. Never write "JEPA". Never imply a benchmark
result nobody ran: the bare-LLM floor B2 has not run. Release links: [GitHub Release](https://github.com/dennys246/Maxim/releases/tag/v1.3.3)
· [PyPI 1.3.3](https://pypi.org/project/pymaxim/1.3.3/). Site fix: **maxim-web `docs/1-3-3`
([#39](https://github.com/dennys246/Maxim-web/pull/39), merged 2026-10-24 after PyPI)**. This section is its engine
companion.

**Engine truth, read from the files, not from memory.** `docs/announcements/release_1_3_3.md`, CHANGELOG
`[1.3.3]`, ledger rows T1-2 and T1-13/14/15, and `evidence_exceptions.json` `release-1.3.3-T1-2`. These were
read on `origin/release/1.3.3`, then re-checked on `origin/main` at `c9619217` (the #1433 merge). All four are
byte-identical between the two refs. Where those files are silent, the release branch's code settled the
point: `models/download.py::_auto_download_enabled` (a set `MAXIM_AUTO_DOWNLOAD_MODELS` decides before config,
so `0` beats a config `true`), `cli_parser.py` (`--clear-memory` help and `--yes`), `doctor/checks.py`
("Loopback lane auth"), `decisions/nac.py` (`decay_interval_hours` dead; `offline_wall_decay` default off) and
`integration/memory_hub.py` (links decay through `decay_all(0.95)` at session end, not per tick).

**Verified against the artifact, not a proxy.**

- **Clean venv** (`python3 -m venv` on 3.14, `pip install 'pymaxim[console]==1.3.3'`). `maxim.__version__` =
  1.3.3. `CONSOLE_CONTRACT_VERSION` = 0.6.0. The vendored `maxim-ui.json` says maxim-pulse v0.4.2 @ `bcd0d1e`,
  contract 0.6.0. `websockets` 17.3 came with the extra, and a live `maxim serve` in a scratch home upgraded
  `/ws` with the bearer token and sent its `identity` frame.
- **Measured in a scratch home:** `maxim --clear-memory nac` with stdin not a terminal listed the agent's
  `nac.json`, refused, and exited 2; with `--yes` it cleared it and exited 0. `NACConfig().offline_wall_decay`
  is False; `InvalidAgentIdError`, `maxim.download_model`, doctor's `check_loopback_lane_auth` and
  `maxim.utils.set_internet_access(..., source="operator")` exist.
- **Flags:** every `--flag` the site PR adds exists in the 1.3.3 `--help` (`--insecure` on `oasis serve`).
- **Components:** regenerated from the wheel (`--label "pymaxim 1.3.3 (PyPI wheel)"`). Only the label changed;
  the 97 refs equal `ComponentRegistry().list_refs()`; links pinned to `v1.3.3`.
- **Live after deploy:** the version line reads 1.3.3 "Release pipeline", 2026-10-24 UTC; 156/156 sitemap routes
  return 200; the new anchors resolve.

**Before the wheel (release branch):**

- `pnpm build` clean, **157** pages. **13,112** internal hrefs and fragments resolve, 0 broken. The checker
  catches a planted missing page and a planted missing fragment.
- No "JEPA" anywhere in the site's `src/`. No PEP 740 claim: the CHANGELOG says attestations were *requested*,
  not verified. No "every extra is tested": only `tts` and `console` have extras-matrix rosters.
- The component YAMLs are unchanged between `v1.3.2` and the release branch. The catalog stays labelled 1.3.2
  until it was regenerated from the 1.3.3 wheel (above).

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | 1.3.2 "Decomposition" version line | announcement; CHANGELOG `[1.3.3]`; PyPI `upload_time` | 1.3.3 "Release pipeline", 2026-10-24 UTC (a `TODO-1.3.3-DATE` placeholder until PyPI), links to the Release, CHANGELOG `v1.3.3` and PyPI, and a "read the upgrade notes first" pointer. A **caution box first** (every server keyed, upgrade every maxim on a host together). Then "no new behavioural claim", explained as no new research claim, with the software's behaviour changing on purpose. Then the three things it ships, the other security and behaviour changes, and the evidence at the cut. 1.3.2 kept as its own section |
| `/installation/` | "Upgrading to 1.3.2" first; "auto-downloads on first run"; the Console extra did not mention `/ws` | Security migration; #1343; #1347 | New **Upgrading to 1.3.3**. **Security first**: the key file (`~/.config/maxim/llm_server_key`, `%APPDATA%\maxim\llm_server_key`), `pip install --upgrade` in every environment, stopping an old server (`pkill -f llama_cpp.server`, the command `llm_server.py`'s own message gives), `MAXIM_LANE_<TIER>_REMOTE_API_KEY` only for a hand-set lane, a writable `~/.config/maxim` in containers. Then #1345 / #957 / #997 / #1311. Then the behaviour changes, each with what to do, **`--clear-memory` first** (#1337), NAc offline decay, #1343, #1310, #1413/#1414, `:` agent ids. Then the Console (#1347, #1332 with the overclaim correction, #1334, #1412, pulse v0.4.2) and **Release integrity**. The model step is now consent-based |
| `/reference/cli/` | "1.3.2 vendors maxim-pulse v0.4.0"; "Since 1.3.2, the voice can be provisioned", read as working; `--clear-memory` "Clear persistent memory" | `[1.3.3]` Changed + Fixed; `cli_parser.py` | v0.4.2 (`bcd0d1e`), contract 0.6.0, 0.7.0 not shipped in 1.3.4 (it waits for a pulse release built for it), the pinned-bundle rule. `/ws` from a clean install. **The 1.3.2 "verified Piper voice provisioning" overclaim corrected in plain words.** `pairing_ready` = non-silent audio synthesized once. `--clear-memory` scope (data home, agent stores in every agent home, `./data` only with `--home-dir`, `sim_reports/` never), `--yes`, exit codes 0/1/2 |
| `/systems/nucleus-accumbens/` | Decay section built on `decay_interval_hours` | `nac.py` (dead config); #1361; #1102; `InvalidAgentIdError` | Links decay at session end; per-tick bias decay; fear has none. Since 1.3.3 no offline decay, fear never fades (imported too), `offline_wall_decay=True` opt-in, `apply_decay=` deprecated (removed 1.5.0; ignore the `--resume-sim` warning), load clamp, `:` ids refused, NaN/inf `ValueError` |
| `/guides/simulation/outputs/`, `/memory/engrams/`, `/research/experiments/world-seam/` | "`NAc.load()` ages every bias by wall clock"; fear "decays by wall clock … when saved state is loaded" | #1361 | No offline decay since 1.3.3, with values still clamped. world-seam keeps the at-the-time fact (the experiments ran under load decay) and adds the 1.3.3 truth |
| `/concepts/operating-modes/` | the 1.3.2 section ended the story; `.git/config` writable by file tools | #1345; #957 | New **Since 1.3.3: the operator owns the internet switch**: the agent can only turn internet off for its own session; the operator turns it on with `maxim.utils.set_internet_access(True)`; #1399's limit. The file tools refuse git config, which narrows the git-filter route but does not close it (`bash`) |
| `/guides/benchmarks/`, `/guides/simulation/cli/` | "A suite with no `scoring` block passes automatically" | #1310 | The strict verdict (≥1 threshold applied, every applied threshold held, every expectation met, no errored run), exit 1 otherwise. Before 1.3.3, expectations were validated against an empty record. `cognitive_suite` cannot pass yet (#1393, #1394; #1391 open), with a "expect FAIL" line by the quick start. No results stated |
| `/configuration/`, `/guides/networking/`, `/embodiment/quickstart/`, `/guides/simulation/cli/` | "download GGUFs on first run", "skip the download prompt" | #1343; `download.py` | Consent on every path; `llm.auto_download` is a grant everywhere; a set env var overrides config; the background server never asks, so grant it ahead on a leader |
| `/research/evidence/` | Exp 37 re-run "planned for 1.4" | T1-2 row; `release-1.3.3-T1-2` | 1.3.2 and 1.3.3 each shipped T1-2 STALE under a per-release owner exception; the re-run is the dose-response B4, before 1.4.0, and 1.4.0 waits for it. Goldilocks map only with L8's caveat |

**Left as is, deliberately.** Every historical "since 1.3.2" fact. The 1.3.2 section and "Upgrading to 1.3.2"
(their anchors are linked). Exp 60/61/62 PARTIAL as 1.3.2 left them. The hippocampus and outputs cautions:
#939 and #950 are closed, and 1.3.2 already rewrote those cautions. The still-owed grounding corrections are
held for their own PR.

**Not carried to the site.** The 1.4.0 release-gate function ceiling (#1323), the prompt-roster internals (D82,
`Executor.set_forbid_source`), the #1311 key-reader internals, and the SCN/NAc credit-path fixes (#1363, #1365)
beyond the NaN `ValueError`. The site reaches them through the CHANGELOG link.

**Two independent reviewers (before the PR).**
1. A **fresh reader** (a 1.3.2 user who never saw the plans) found **13** issues, all folded. The material
   ones:
   - "stop any server an older maxim started" gave no way to find one;
   - `pip install --upgrade` sat above "upgrade every maxim together";
   - "per-machine key" against a home-directory path;
   - `--clear-memory` ranked third despite being the change that can delete data, and with `--yes` it now
     reaches every agent;
   - the NAc opt-in is Python-only (now stated: no CLI or config switch);
   - no operator command to turn internet back on;
   - "lane" and `<TIER>` unexplained;
   - "no new behavioural claim" beside "behaviour changes";
   - the evidence paragraph's jargon;
   - the benchmark rule stated three ways.
2. A **claim check** against the release branch covered about 115 claims: **0 wrong, 0 overclaims**, 6
   imprecise, all folded:
   - links decay at session end;
   - "synthesized non-silent audio", not "spoken audible audio";
   - the full four-part benchmark rule;
   - `scheme://host[:port]`;
   - "no offline decay" in place of "exactly as saved", given the clamp;
   - the `--clear-memory` scope.

### Acceptance checks — 1.3.3

- [x] Version line 1.3.3 "Release pipeline", 2026-10-24 (UTC upload time); links to the Release, CHANGELOG,
  PyPI 1.3.3; `live-site-check` line format kept.
- [x] The security change leads: every llama-cpp-server keyed, upgrade every maxim on a host together, stop old servers, lane key, container home.
- [x] "No new behavioural claim" stated; no result changed status; T1-2 STALE under `release-1.3.3-T1-2` with the Goldilocks caveat; Exp 60/61/62 PARTIAL; B2 not implied.
- [x] Every correction in the brief is on the site (Piper overclaim, v0.4.2, `/ws`, download consent, `--clear-memory`, internet toggle, NAc, benchmarks).
- [x] Release integrity: signed tag, green nightly on the exact commit, exact-wheel smoke test, trusted publishing, pinned newest pulse bundle; extras testing limited to `tts` and `console`; no PEP 740 claim.
- [x] Fresh-reader and claim-check passes folded (13 + 6).
- [x] `pnpm build` clean (157 pages); 13,112 internal links + fragments resolve.
- [x] **On the wheel:** clean venv with `pymaxim[console]==1.3.3`; `--help` shows `--clear-memory` / `--yes` as written; `maxim doctor` has "Loopback lane auth"; `maxim.download_model` exported; `/ws` upgrades on a clean console install; regenerate components (`--label "pymaxim 1.3.3 (PyPI wheel)"`, links `v1.3.3`); sweep the site's flags against `--help`.
- [x] **After merge/deploy:** live sitemap re-crawled (156/156 return 200); version line confirmed live; `/getting-started/`, `/installation/#upgrading-to-133`, `#release-integrity` and the operating-modes 1.3.3 section spot-checked.
- [ ] **Human-only (carried):** a visual, mobile and keyboard pass in a real browser, especially the new caution box.

## 1.3.2 refresh — 2026-10-16 ("Decomposition"; PyPI `upload_time` 2026-10-16T20:47Z, signed tag `v1.3.2` @ `59d35ad3`)

**Framing rule.** The security fix leads. For anyone who runs a leader, 1.3.2 is a security release
([GHSA-7qh4-mp34-88v9](https://github.com/dennys246/Maxim/security/advisories/GHSA-7qh4-mp34-88v9),
published 2026-10-16T20:51Z). The site's first words about the release say who is affected, what changed
(default role `solo`, a leader without a usable key refuses to start, remote admin opt-in, peers on `:8099`),
and the one upgrade rule that matters: **upgrade each leader on its own machine and cold-restart it, never via
`maxim peer update && maxim peer restart`**. After that, the release is what it says it is: **no new
behavioural claim**, the decomposition, breaks that each name their migration, and the evidence at the cut
(T1-13/14/15 PARTIAL, already on the site since the corrections section below; T1-16 EARNED narrow and T1-1
SUPERSEDED; T1-2 STALE under `release-1.3.2-T1-2`). Release links: [GitHub Release](https://github.com/dennys246/Maxim/releases/tag/v1.3.2)
(the release notes; there is no `release_1_3_2.md`) · [PyPI 1.3.2](https://pypi.org/project/pymaxim/1.3.2/).
Site fix: **maxim-web `docs/1-3-2`**; this section is its engine companion.

**Engine truth read on `origin/main` (`59d35ad3`), not from memory:** CHANGELOG `[1.3.2]` (its body is
byte-identical to the `[Unreleased]` the site was prepared from at `56c25d97`, plus the release header and
the Security entry); the GitHub Release body; the published advisory; ledger rows T1-1, T1-16 (and the
T1-2/13/14/15 rows from the corrections pass).

**Verified against the artifact, not a proxy.**

- **Clean venv** (`python3 -m venv` on 3.14, `pip install 'pymaxim[console]==1.3.2'`). `maxim.__version__` =
  1.3.2. `CONSOLE_CONTRACT_VERSION` = 0.6.0; the vendored UI's `maxim-ui.json` says maxim-pulse v0.4.0,
  contract 0.6.0. `ComponentRegistry().list_refs()` = **97** = the regenerated `components.json` count
  (`--label "pymaxim 1.3.2 (PyPI wheel)"`); the only catalog diffs are the label and one description that
  now names `runtime/substrate_proposal` (the `agent_loop` move).
- **Measured in a scratch home** (throwaway `HOME`, `XDG_CONFIG_HOME`, `MAXIM_DATA_HOME`):
  - a fresh `Hippocampus(config)` over an existing file raises `StoreOverwriteRefused` on `save()`;
    `create.hippocampus` over it raises at construction; `overwrite=True` replaces;
  - `~` paths expand, a missing `~` file raises `FileNotFoundError`;
  - `load.session` with a prefix matching two runs raises `RunDirAmbiguous`; an exact id or a unique prefix loads;
  - default role with `MAXIM_ROLE` unset resolves `('solo', 'default')`;
  - `maxim config set proxy.allow_remote_update true` reads back `True [source=config]`; `config unset`,
    `downgrade`, `restore-preserved` exist.
- **CLI flags:** every `--flag` on the site — **149** unique strings — swept against the 1.3.2 wheel's
  `--help` (top-level verbs, the argparse sharing verbs, `model add`, `roy run`, `python -m
  maxim.models.download`). Every `maxim` flag exists; the rest are other tools' flags (pip, docker, nmcli, the
  Reachy daemon, CSS tokens) or flags the site says do not exist (`--resume-session`, `--fixture`,
  `--prompt-profile`, `--explore-weight` on `maxim`). One hazard for the next sweep: **`maxim tunnel setup
  --help` ignores `--help` and runs setup**; sweep only argparse verbs.
- **Python:** **48/48** site snippets compile; the store, reopen-and-save, session and inspect snippets run
  on the wheel.
- **Build:** `pnpm build` clean, **157** pages; **13,078** internal hrefs + fragments resolve, 0 broken; all
  **156** sitemap routes present.

**Engine findings while running the snippets (not filed; owner's call):**
1. `maxim.load.hippocampus(path)` returns a store whose `config.persistence_path` is `None`, so a bare `save()`
   raises `ValueError: No persistence path specified`; `save(path)` works. The site documents `save(path)`.
2. The `[1.3.2]` #829 bullet says "every runtime request … may only lower" capability. Measured: the
   model's `mode_switch` (#924) and the robot runtime's re-exec requests are lower-only, but the robot
   runtime's phrase table ("maxim active", `StateManager.request_mode_active`) still sets the state manager's
   mode passive → active with no capability check, and any audio in the room can say it. Per the wheel's own
   comment in `modes/state_manager.py`, dispatch reads `Executor.effective_operational_mode()` (the launch
   grant, else the run mode), which the phrase does not change, so the gap is in the label, not in what tools
   run. The site states it that way.
3. `maxim config get role` labels the default `solo` as `[source=env]` with `MAXIM_ROLE` unset.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | 1.3.1 "Hardening" version line; nothing on 1.3.2 | PyPI `upload_time`; Release body; advisory; CHANGELOG `[1.3.2]` | 1.3.2 "Decomposition", 2026-10-16 UTC, links to the Release, CHANGELOG, advisory, PyPI; a **danger box first** (who was exposed, what fails closed now, upgrade on the leader + cold restart, never `peer update && peer restart`); then "no new behavioural claim", the decomposition, five what-changes bullets, the evidence at the cut (incl. Exp 63); 1.3.1 kept as its own section |
| `/installation/` | "Upgrading to 1.3.1" only | CHANGELOG Security migration + breaks | New **Upgrading to 1.3.2**: **Leaders first** (doctor; `config set role leader`; `tunnel key rotate` + `peer key set`; `chmod 600`; `proxy.allow_remote_update`; legacy env ignored; `:8099`), then memory stores (#939/#950/#971/#1071, `save(path)` after `load.*`), runs and data (#932), configuration (format 1.3, `unset`, `downgrade`), internet (#832/#966–#968), modes and host tools (#829/#924/#949), moved internals |
| `/guides/networking/` | leader "binds `0.0.0.0`"; default fallback **leader** (rank 7, contradicting "Solo … The default"); debug routes "Bearer-gated or localhost-only"; remote peer management unqualified | Security entry; advisory | Leader row: :8099 the one ingress, refuses to start without a key, llama-cpp-server on `127.0.0.1`; rank 7 → **solo** with the advisory link and `role_default_with_mesh_key`; a fail-closed paragraph (exit 2, loopback never auth, remote admin opt-in, legacy env ignored, peers on :8099); debug routes need the key from localhost too; two troubleshooting rows; "since 1.3.2 opt-in on the leader" |
| `/configuration/` | `role` comment without default; no 1.3.2 commands | Security entry; #974; config format | `role` default solo; `proxy.allow_remote_update`; `config unset` / `downgrade` / `restore-preserved` with what each is for; format 1.3 |
| `/reference/cli/` | console contract 0.5.0; UI bundle story ends at 1.2.1; pairing "no shipped command"; `oasis serve` refuses only non-loopback | `ui_bundle.py` + wheel manifest; #1268 F1; Security entry | 0.6.0 and the five run-history/health routes, stall detection and its limits, opt-in `/ws` kinds; 1.3.2 vendors pulse v0.4.0 (0.6.0); Piper provisioning as capabilities with **no pymaxim caller**; `oasis serve` refuses without a key on any bind, loopback included |
| `/concepts/operating-modes/` | `mode_switch` refuses only code-executing modes; "passive → active is not gated (#924, open)" | #829, #924, #949, #832, #966–#968, #921 | `mode_switch` refuses any raise; new **Since 1.3.2: capability goes down, not up** (lower-only for the model and robot runtime, the human phrase still raises, `--operational-mode`, host-tool env and git opt-ins with #957's limit, internet fail-closed with the proxy limit) |
| `/systems/hippocampus/` | caution box: the constructor silently overwrites; `~` not expanded; #939 open | #939/#950/#971/#1071; wheel runs | Rewritten for `StoreOverwriteRefused`, `create.*` refusing at construction, load-then-`save(path)` (runnable), `overwrite=True`, `~` expanded |
| `/guides/simulation/outputs/`, `/orchestrator/` | research results under `./data/sim_reports/`; `actions.jsonl` 1.1; `load.session` prefix "newest first"; `~` not expanded | #932; `report.py` (`_ACTIONS_JSONL_FORMAT_VERSION` 1.2) | Research under `<data home>/sim_reports/research_<id>/`; 1.2 header and `rpe` / `pain` / `nac_failure_booked`; `RunDirAmbiguous`; `sessions/` note corrected (it held `maxim.run(learning=True)`'s agent through 1.3.1) |
| `/systems/nucleus-accumbens/` | `_record_outcome()` in `runtime/agent_loop.py` | `runtime/tool_dispatch.py::record_outcome` | One dispatch path; a failure booked once by the bridge |
| `/research/evidence/`, `/research/experiments/cross-session-learning/`, `/memory/engrams/`, `experiments.json` | Exp 10 "maintained (narrow), 2026-09-27"; no Exp 63 | T1-1 SUPERSEDED, T1-16 EARNED (narrow) | Persistence row earned (narrow) 2026-10-04 by Exp 63 with its scope and caveats (#1064, #1260, floor not measured); Exp 10's September re-run kept as the record; new `exp-63` entry superseding `exp-10`; the cross-session line's best is Exp 63 |
| `/reference/components/` | label 1.3.1; card links pinned to `v1.1.4` | wheel registry | Label 1.3.2, links pinned to `v1.3.2` |

**Left as is, deliberately.** The 1.3.1 section and "Upgrading to 1.3.1" (history; their anchors are linked).
Every Exp 60/61/62 number and status from the corrections pass. Snippets the wheel runs unchanged.

**Not carried to the site.** The decomposition's internals (slice names, ratchets, coverage floors, mypy set)
beyond one sentence; entity file format 1.1, the provenance and evidence-gate machinery, and the removed
internals, which the upgrade section reaches through the release notes link.

**Different-reader pass (before either PR).** An independent agent re-checked every changed claim against CHANGELOG
`[1.3.2]`, the Release, the advisory, the ledger and the installed wheel, running the store, session, config
and internet-policy cases live in a scratch home. Nine findings, all folded. The material ones: the
"Maxim active" phrase was described as a CLI-loop human path (it is the robot runtime's phrase table, any
audio can say it, and it does not change what dispatch enforces); `load.atl(p).save()` is a silent no-op, not
a `ValueError` like Hippocampus and NAc; the leader-first text under-stated who was exposed (the Python API
reached the leader default on any GPU host, and :8100 listened on every interface with its key in argv);
`nac_failure_booked` is the booked signature, not a boolean; `create.*` refusal is three named functions,
not all of `create`; the bridge books a failure only where it is present; the proxy limit is downloads and
backend URLs, not the agent's fetch; and Exp 10's manifest finding still said "measurably different
behavior". Plus an explicit `pip install --upgrade` step on the leader and the cloud auto-detect note.

### Acceptance checks — 1.3.2

- [x] Version line 1.3.2 "Decomposition", 2026-10-16 (UTC upload time), links to the Release, CHANGELOG, advisory and PyPI 1.3.2; the `live-site-check` line format kept.
- [x] The security fix leads, with the advisory link, the changed defaults (solo, remote admin opt-in, :8099) and the on-the-machine cold-restart rule; `peer update && peer restart` named as what not to do.
- [x] "No new behavioural claim" stated; Exp 60/61/62 never EARNED in the present tense; Exp 63 narrow; Exp 37 stale.
- [x] A different reader checked every changed claim against the CHANGELOG, Release, advisory, ledger and wheel; its 9 findings are folded.
- [x] Every upgrade break that touches a site snippet or guide is reflected (stores, run dirs, `actions.jsonl`, config, internet, modes, host tools, console).
- [x] 149 flags swept; 48/48 snippets compile; store/session/config snippets run on the wheel.
- [x] Counts derived: components 97 from the wheel registry; experiments from `experiments.json`.
- [x] `pnpm build` clean (157 pages); 13,078 internal links + fragments resolve; 156/156 sitemap routes present.
- [ ] **After merge/deploy:** re-crawl the live sitemap; confirm the version line via `live-site-check`; spot-check `/getting-started/`, `/installation/#leaders-first-the-security-fix` and `/guides/networking/`.
- [ ] **Human-only (carried):** visual / mobile / keyboard pass in a real browser, especially the new danger box.


## 1.3.2 corrections — 2026-10-15 (phase 1 of the 1.3.2 refresh; not a release refresh — 1.3.2 is not on PyPI)

**Framing rule.** The project applied its own stricter bar (BF2, `docs/plans/baseline_floors.md`) to
itself and lost that comparison on its three survival-fear rows. The site says so plainly, as a
credibility point, not a retraction: each row still beats its internal ablation; none shows behaviour
beyond a no-bio learner. Exp 60, 61 and 62 are **never** EARNED in the present tense anywhere on the
site. No bare-LLM floor result is implied: B0 shipped provenance only, B1 was the non-LLM floor, and
B2 (`bare_llm`) has not run; the site says B2 is planned and that no new LLM-path claim can be EARNED
until it exists. Nothing on the site describes the 1.3.2 release itself (version line, features,
upgrade breaks) — that is phase 2, after `v1.3.2` is on PyPI and tagged. Site fix: **maxim-web `docs/1-3-2-corrections`**; this
section is its engine companion.

**Engine truth read on `origin/main` (`cfc3a491`), not from memory:** the graduation ledger's T1-1,
T1-2, T1-13, T1-14, T1-15 and T1-16 rows; `docs/plans/baseline_floors.md` (BF2, §Why this plan
exists, Stages B0–B5); `docs/experiments/b1_exp60_floor_prereg.md` (frozen v5);
`docs/experiments/data/b1_exp60_floor_48ce40118c20_verdict.json` (`FLOOR_MATCHED_Q`; `tests.H1`
p 0.0035, `tests.H2` p 1.0; `first_post_rate` fear 1.0 / q_explore 1.0 / random 0.25; `n_clean` 8 per
arm); CHANGELOG `[Unreleased]` "Evidence status at the cut" (T1-2 STALE, exception
`release-1.3.2-T1-2` — **not** carried yet, since it is a release statement); #1283, #1294, #1296;
#1260, #1261, #1289, #1299, #1301; #1300.

**Checks.** `pnpm build` clean, **156** pages (one new: the B1 manifest entry); **12,980** internal
hrefs + fragments resolve in `dist/` (URL-decoding checker), 0 broken; all **155** sitemap routes
present, including `/research/experiments/b1-exp60-floor/`. No snippet, CLI flag or components count
changed, so nothing was re-checked against a wheel; that is phase 2's job, on the 1.3.2 wheel.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/research/evidence/` | Exp 60 / 61 / 62 "earned"; no floor axis; "how a claim is earned" never explained; Exp 37 "partial"; Goldilocks map without "unverifiable, not refuted"; Exp 12 cited with no caveat | T1-13/14/15 rows; `baseline_floors.md` BF2; B1 prereg + verdict; T1-2 row; L8; #1301 | New **How a claim is earned** (one BF2 paragraph: ablation vs floor, the substrate and LLM floors, `partial (narrow: floor matched)`, pre-rule rows "not measured"); summary table gains a **Floor** column beside status (matched-measured / matched-argued / not measured / —) and the three rows move below the earned ones; new **The floors** section (B1 numbers, the tie is "not shown", never "equivalent", the 31-vs-0 efficiency gap, the three analytical reasons for 61/62, what stands / what is gone / what they show instead, B2 not run, B4 in 1.4; absolute links to the prereg, the verdict and `baseline_floors.md`); a Status line on each of the three claims; Exp 37 **stale since 2026-10-02 (was partial)** with L8's caveat; Exp 12 caveat (#1261 receipts, #1260 `respond` unavailable, both fixed, raw scoring files never committed, #1301 open); four dated entries in the corrections list; "Where this is going" gains the E1–E3 obligations (mechanism twin as a run arm; a contingency a reasonable floor can lose) as planned work, plus the two engineering notes (the narrator hears the agent's words; the 1.4.0 decomposition gate, #1300) |
| `/getting-started/` | "earned" / "earned, the headline" on the Exp 60 / 61 bullets; Exp 62 "on the engine's evidence ledger" | T1-13/14/15 rows | Both bullets carry the partial status and date; a new bullet states the stricter bar, the 8/8 tie, what still stands and the 31-vs-0 gap; Exp 62 "partial (floor matched, by argument)". The 1.3.1 version line is untouched (phase 2) |
| landing (`index.astro`) | fear card ends on R3, no floor | same | One sentence on the stricter bar: the floor escaped as well, both results now partial, what they still show; a "The floors →" link |
| `/research/experiments/world-seam/` | "earned" ×3 in the claim summary and the experiments table; no floor | same; B1 verdict | Partial statuses and dates; a **Then the floor** paragraph; "Behaviour beyond a no-bio learner" first under *What it does not show*; a Status line atop each of the three experiment sections; B1 row in the table |
| `/memory/engrams/` | situation engram "EARNED ×7"; "three most recent EARNED rows", each "EARNED <date>"; "the earned drowning fear" | same | "EARNED ×4, PARTIAL ×3"; the three rows "earned <date>; PARTIAL, floor matched, <date>" with a lead paragraph saying the ablation results stand and what is gone |
| `/systems/fear-circuit/`, `/guides/oasis/` | Exp 60 / 61 shown "to drive behavior"; Exp 62 "earned the day after 1.3.0" | same | One sentence each: partial since October 2026, what still stands (transport for Exp 61) |
| `/research/experiments/cross-session-learning/`, `/roy-harness/` | Exp 37 "partial"; Goldilocks map uncaveated; Exp 12 "clean pass" uncaveated | T1-2 row; L8; #1301 | Exp 37 stale since 2026-10-02, re-run with floors in 1.4 (B4); "unverifiable, not refuted" wherever the map appears; Exp 12 caveat paragraph, including that the Acting Coach's "3 respond hits vs 1" is confounded by #1260 |
| `/research/experiments/` (vocabulary) | "Earned — met its gates"; "Partial — some gates failed" | BF2 | Earned also needs the floor since 2026-10-10; partial includes *floor matched* (Exp 60–62) |
| `src/data/experiments.json` | exp-60/61/62 `earned`; exp-12 and exp-37 uncaveated; no B1 | as above | exp-60/61/62 → `partial`, the qualifier in the summary and finding (not `phase`, which renders as "Covers:"), findings rewritten (what stands, the floor, what they show); exp-12 caveat + summary; exp-37 graduation and cross-model stale + L8 wording; new `b1-exp60-floor` entry (`reference`, follows exp-60, walkthrough to `/research/evidence/#the-floors…`) |

**Left as is, deliberately.** Every Exp 60 / 61 / 62 number and scope, byte for byte — only status,
floor and "what it shows" lines were added. Exp 56, 52, 42, 45, 53b, 49 keep EARNED with "floor: not
measured" (BF2: pre-rule rows keep their status until their next re-run). The 1.3.1 version line, the
upgrade guide and the components catalog (phase 2).

**Not carried yet.** Anything about the 1.3.2 release: its version line, the `release-1.3.2-T1-2`
exception wording, the release's features and upgrade breaks (phase 2,
after PyPI + tag). **Exp 63 (T1-16)** and Exp 10's move
to SUPERSEDED (2026-10-04): the site still shows Exp 10 "maintained (narrow), 2026-09-27", which the
ledger no longer says; held for the owner's call on whether it lands in phase 1 or with the 1.3.2
refresh.

**Different-reader pass (before either PR).** An independent agent re-checked every changed claim against the
sources above. Eleven findings, all folded: the Exp 61 status sentence attached "by construction" to a
"transferred" prior (it is the same *defensive* prior; the by-construction point is the state-value
twin); "Maxim lost that comparison" overclaimed a tie and a single measured row (now "did not beat it:
on Exp 60 the floor matched; 61 and 62 followed by argument"); three pages applied Exp 60's measured
8/8 to Exp 61 as if run; "Pavlovian" was unsourced and invites the prediction-error reading the B1
prereg rules out (now "context-conditioned"); Exp 37 was said to carry both narrator defects (#1301
says only #1260); the defects' window is 2026-04-03 to the fixes (#1299 merged 2026-10-16 UTC); the
E1–E3 contingency is conditional on wanting to EARN over the floor, and the twin is the *mechanism*
twin; "measures that contradiction as much as the coach" implied an unmeasured magnitude; #1260 is a
simulator defect, not a narrator one; the status qualifier had been put in the manifest's `phase`
field, which renders as "Covers:" (moved out; Exp 62 keeps "rung A"); and lay glosses for "tabular
Q-learner" and "ablation" on the landing and getting-started pages.

### Acceptance checks — 1.3.2 corrections

- [x] No page says Exp 60, 61 or 62 is EARNED in the present tense; each shows its partial status, date and one line on the floor.
- [x] `/research/evidence/` explains BF2 in one plain paragraph, shows the floor as an axis beside the ablation, and links the B1 prereg, the verdict and `baseline_floors.md` with absolute GitHub links.
- [x] "Not shown" for FEAR > Q, never "equivalent"; the 31-vs-0 efficiency gap stated; what stands / what is gone / what they show instead stated.
- [x] No sentence implies a bare-LLM result; B2 described as planned, and no new LLM-path claim earnable until it exists.
- [x] Exp 37 stale with L8's "unverifiable, not refuted" wherever the Goldilocks map appears; Exp 12 carries the #1301 caveat, including the Acting Coach count.
- [x] E1–E3 obligations described as planned, nothing claimed.
- [x] Nothing describes the 1.3.2 release.
- [x] `pnpm build` clean (156 pages); 12,980 internal links + fragments resolve; 155/155 sitemap routes present.
- [ ] **After merge/deploy:** spot-check `/research/evidence/#the-floors-the-first-comparison-with-a-no-bio-learner`, `/research/experiments/b1-exp60-floor/` and the landing card live.
- [ ] **Phase 2 (after `v1.3.2` is on PyPI):** the 1.3.2 refresh section, in this file's usual shape.


## 1.3.1 refresh — 2026-09-27 ("Hardening"; PyPI `upload_time` 2026-09-27T22:06Z, signed tag `v1.3.1` @ `7e695a58`)

**Framing rule.** 1.3.1 makes **no new behavioural claim**. It is fixes plus the guard that holds
each one. The site says so in its first sentence about the release, then lists what was hardened
(security, sharing, the Python API) and sends API users to the upgrade breaks before anything else.
1.3.0's claims (Exp 60, Exp 61, R3) **stand**; 1.3.1 lists three corrections to 1.3.0 (Exp 61
unsigned, the `invalidate` upgrade step, the void Exp 37/38 NAc-bias-off arm), and the site
carries all three. **Exp 62** stays on
the site as ledger evidence only: earned on the ledger 2026-09-20, **not** a 1.3.1 release claim
until its different-reader pass is recorded — the site says exactly that beside it. "Influenced is
not controlled" and "bio-inspired is not a neuroscience simulation" hold throughout: every security
item names its limit (passive → active is ungated, #924; fencing does not stop a model following
injected text, #823; the sandbox's import hook is defense in depth, not the boundary), and the
memory-strength phases are presented as **recording only**, never as a feature. Release links:
[GitHub Release](https://github.com/dennys246/Maxim/releases/tag/v1.3.1) ·
[PyPI 1.3.1](https://pypi.org/project/pymaxim/1.3.1/). Site fix: **maxim-web
`docs/1-3-1-hardening`**; this section is its engine companion and lands first.

**Engine truth read on `origin/main` (`8d6a2c85`), not from memory:** `release_1_3_1.md`; CHANGELOG
`[1.3.1]` including "Correction to 1.3.0" (`[Unreleased]` is empty on main — the "Correction to
1.2.0" is open as #942, and the Exp 56 fact it records holds regardless: the ledger's Exp 56 row on
main already says the harness exports unsigned, and `scripts/exp56/common.py::export_bundle` has no
`--sign`, checked at `9905d4d8` and today); the graduation ledger's "Trigger walk — 2026-09-27" and
the Exp 10 / 37 / 56 / 60 / 61 / 62 rows; `docs/experiments/data/rerun_exp10_2026-09-27/README.md`;
the Exp 38 write-up's 2026-09-27 correction. The v1.3.1 score card
(`docs/limits/score_cards/2026-09-27-claude.md`) was read but is **not linked**: the site links no
score card anywhere, so it gains none now.

**Verified against the artifact, not a proxy.**

- **Clean venv** (`python3 -m venv` on 3.14, `pip install 'pymaxim[console]==1.3.1'`, later the
  `sign` extra for the signing flow). `maxim.__version__` = 1.3.1, imported from the venv.
  `ComponentRegistry().list_refs()` = **97** = the regenerated `components.json` count
  (`--label "pymaxim 1.3.1 (PyPI wheel)"`); the only catalog diff is the label and one description's
  moved plan path.
- **CLI flags:** every `--flag` in a site bash block or inline `maxim …` span — **93** across **19**
  verb groups — checked against the 1.3.1 wheel's `--help` (argparse and the hand-written helps of
  `doctor`, `roy`, `peer`, `tunnel`, `config`). All exist. A second pass checked the other direction —
  **required** flags each command omits — and found a real, pre-1.3.1 defect: **every
  `maxim substrate ingest` example on the site lacked the required `--trust <contributor-id>`**, so
  none of them ran as written (`the following arguments are required: --trust`).
- **The sharing flow, run end to end on the wheel** (two throwaway sessions built with the engine's
  own test helpers, in a scratch `$HOME`): `keygen` → `export --sign` refused without `--license` →
  `export --sign --license CDLA-Permissive-2.0` = schema 3, `release_sequence` 1, `signature.json`;
  unsigned export = schema 2 → `ingest` of the release refused without `--receiver-agent-id`, then
  verified and dry-ran with it (fear discounted ×0.75) → `oasis publish` refused without
  `--queen-key` and refused the unsigned bundle, published the release with it → `oasis serve` on
  loopback + `hive add` (registry wrote `accept_v1: false`) → `hive pull` refused without
  `--receiver-agent-id`, verified and dry-ran with it using the local leader key (loopback only).
- **Python:** **48/48** site snippets compile. The capture and memory snippets **run** on the wheel:
  the published Hippocampus capture raised `TypeError: … missing 1 required keyword-only argument:
  'encoding'`; the rewritten one runs, as do the load, retrieval, strategy, `/reference/cli/`
  inspect, `/guides/simulation/outputs/` load and `maxim.campaign` argument-error snippets.
- **Build:** `pnpm build` clean, **155** pages; **12,217** internal hrefs + fragments resolve in
  `dist/` (URL-decoding checker), 0 broken; all **154** sitemap routes present; the
  `live-site-check` release-line regex matches `1.3.1 "Hardening"` in source and built HTML.

**Engine defects found while running the snippets (not filed; owner's call):**
1. `HippocampusConfig(persistence_path="~/…")` is used verbatim — `save()` writes a literal `./~/`
   directory under the working directory. Same for `maxim.load.nac("~/…")`
   (`FileNotFoundError`). The site now passes absolute paths and says the path is not expanded.
2. `maxim.load.hippocampus("~/…")` returns an **empty store without raising** (a missing
   absolute path does raise `FileNotFoundError`, as its docstring promises), so a later
   `save()` would overwrite. The site tells readers to check `len(...)` before saving.
3. `Hippocampus(config)` with an existing `persistence_path` starts empty and its next `save()`
   overwrites the file (3 memories → 1, measured). #939 names `create.hippocampus` / `create.atl`;
   this is the constructor underneath it and may want to be in #939's "done when". Note also that
   `Hippocampus.from_config(config)` with the path only on the config reopened **0**, while
   `from_config(config, persistence_path=P)` reopened 3.
4. The docs site's old snippet pointed at `~/.maxim/memory/hippocampus.json` — the running agent's
   own store — so, with (2), copying it could clobber real memory. The site example now uses a
   scratch file and warns.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | 1.3.0 "Oasis-2" version line; Exp 61 "exported through the shipped signed-bundle path"; Exp 56 "exported as a signed bundle"; `diagnose()` unexplained | PyPI `upload_time`; `release_1_3_1.md`; CHANGELOG "Correction to 1.3.0"; Exp 56 ledger row; `common.py::export_bundle`; #942 (open) | 1.3.1 "Hardening", 2026-09-27 UTC, four links; "no new behavioural claim" first, then security / sharing / API in three bullets; 1.3.0 kept as "which 1.3.1 leaves standing"; "through the shipped export and ingest path"; Exp 56 "(unsigned, through the shipped CLI)"; a dated "Corrected in 1.3.1" paragraph (Exp 61 unsigned, `invalidate`, the void ablation arm), with Exp 56 attributed to the ledger and its 1.2.0-notes correction named as pending, not as a 1.3.1 correction; Exp 62 "not a claim of 1.3.1 until a second reader's review is recorded"; `diagnose()` == `maxim doctor`, real network probes on a peer-configured machine |
| `/installation/` | no upgrade guidance; no `sign` extra | `release_1_3_1.md` §Upgrading | New **Upgrading to 1.3.1**: `encoding=` required (with `EncodingSignals.unmeasured("api")` and its import), passive enforced ("maxim active"), `hive pull --receiver-agent-id`, `--api-key` for remote/LAN, `export --sign --license` + one-time `--release-sequence N`, `oasis publish --queen-key` + digest ids, `hive trust --accept-v1`, `--session` lookup, `diagnose()` probes, internet policy / proxy, config downgrade; `sign` row in the extras table |
| `/systems/hippocampus/` | `hippo.capture(perception)` (raises on 1.3.1); `persistence_path="~/.maxim/memory/hippocampus.json"`; `Hippocampus(config, strategy=CompositeStrategy(...))` (no such parameter); staged formation described as live; config listing without the strength keys | wheel signatures; CHANGELOG Phase 2b-i/2c-*/2d-*/2S-*, #817; #939 + the measurements above | Runnable capture with `encoding=` and `save()` on a scratch absolute path; a caution: the constructor does not load and overwrites, #939, reopen with `maxim.load.hippocampus`, `~` not expanded, never point an example at the live store; strategy chosen by `memory_strategy` name (`composite` is a fixed 0.6/0.4 blend; unknown names raise); new **What 1.3.1 records, and does not yet use** — recording only under the default strategy, `strength` an uncalibrated placeholder (~12 s of run experience); staged formation marked "designed, not running" (#817, pool capped at 32); config listing gains `strength_*`, `retro_*`, `dedup_window_s` |
| `/concepts/operating-modes/` | "old names survive only as voice aliases"; passive "edits require approval"; "Maxim singularity" switches to autonomous; `autonomy_level` "requires human approval" via a queue | `modes/definitions.py` (wheel); #821, #826, #827, #828, #922, #924; #800–802, #823, #824, #825 | Both name sets are live and map 1:1; passive's real table (workspace, host-acting tools refused at dispatch, the tool list); "Maxim singularity" refused; more autonomy fails with no approver (#922); new **Enforced since 1.3.1** with every limit stated — passive → active ungated (#924), sandbox import hook is defense in depth and no shipped runtime wires the sandbox tools, fencing cannot stop a model following injected text |
| `/reference/cli/` | `ingest` without `--trust`; `export … [--sign]` with no license; `invalidate` recipe without `--modality`; `oasis publish signed-bundle.zip`; `hive pull` without `--receiver-agent-id` / `--api-key`; voice table "passive / active / singularity" | wheel `--help` + the runs above; CHANGELOG `[1.3.1]` Added/Fixed | Verb list with `--trust`, `--receiver-agent-id`, `--sign --license`, `inspect --entries`, `keygen --key-file`; the runnable `invalidate … --modality world --drop-geometry <stale-tag> --apply` with a dated correction; new bullets: signed export is a v2 release, format 1 frozen, receiver journal refuses equivocation/downgrade; merge keeps the receiver's links (#913), aligned situations fold (#914), allowlist scrub, unsigned export ships only your own learning; keys only where they belong; `--accept-v1`; singularity phrase refused; inspect snippet gains its missing `Path` import and a None guard |
| `/guides/oasis/` | "exports that as a signed bundle"; `export --sign` without `--license`; `ingest` without `--trust`; `oasis publish signed-bundle.zip`; `hive pull` without `--receiver-agent-id` | same | "a bundle, signed or not"; **Signing a release** (v2 contents, `--license`, per-key counter, `--release-sequence N` once, `--key-file`, format freeze with a link to `public_format_freeze.md`); runnable ingest; receiver journal, #913 (607 → 443), #914, allowlist scrub; publish/pull with `--queen-key`, `--receiver-agent-id`, `--api-key`, digest ids; `--accept-v1` default; the flow's wheel run stated; Exp 56 "with an unsigned bundle" |
| `/reference/tools/` | `ModeSwitchTool` "(passive/active/singularity)"; sandbox tool "Run Python in an isolated sandbox"; `maxim.run()` silent on modes | #821, #800–802, #826 | Singularity refused; sandbox row: runs only approved content, fails closed, no shipped runtime wires it; `run()` starts passive and host-acting tools are refused, registered tools keep working |
| `/concepts/prompt-system/` | foundational preamble "a hardcoded paraphrase … a pip-installed agent gets an empty preamble" (D32) | CHANGELOG Fixed "pip installs get the foundational preamble"; wheel `_data/CONSTITUTION.md` + `_load_foundational_context()` output | Read from the Constitution, which ships in the wheel; §1 hard constraints word for word incl. the actuator-speed one; header `=== AGENT BEHAVIOR RULES ===` |
| `/guides/dm-campaigns/` | "`npc_model=` and `prompt_handler=` … raise `NotImplementedError`" | CHANGELOG Fixed; wheel run | `prompt_handler=` works since 1.3.1; `interactive=True` with it raises `ValueError`; `npc_model=` still raises |
| `/guides/simulation/outputs/` | `maxim.load.nac("~/.maxim/…")` | wheel run (`FileNotFoundError`) | `Path.home()` path; "`load.*` take the path as written" |
| `/research/evidence/` | Exp 10 "earned"; Exp 56 "signed bundle"; Exp 61 "shipped signed-bundle path"; Exp 62 unqualified; no #889 entry | ledger Exp 10 row + re-run README; Exp 56/61 rows; Exp 62 row's trigger-walk note; #889 | Exp 10 **MAINTAINED (narrow), 2026-09-27** with the five-part scope (exact reload of 100; new fields round-trip on all 100; 3 per observed resume turn; one turn per phase because every run stopped on D13, #935; link accumulation not re-shown) plus "3 is the enrichment cap" and "too thin for negative transfer"; Exp 56/61 unsigned; Exp 62 "not a claim of the 1.3.1 release"; corrections list gains #889 (Exp 37 then 38), unsigned bundles, the Exp 10 re-run |
| `/research/experiments/cross-session-learning/`, `/roy-harness/` | Exp 37 ablations listed with NAc-bias as valid; Exp 38 "0.40, 0.34 and 0.21" attributed to three wires; Exp 10 "re-validated" only | Exp 37 row; Exp 38 write-up's 2026-09-27 correction; Exp 10 re-run README | NAc-bias-off void (#889) — only Wire-A and Wire-1 attribute; Exp 38's 0.21 arm says nothing about NAc reward bias; Exp 10 September re-run paragraph and bound |
| `/research/experiments/world-seam/`, `/memory/engrams/`, landing | "exported as a signed bundle" / "shipped signed-bundle path" | Exp 56/61 rows; `common.py` | "a bundle", with dated unsigned corrections on both walkthroughs; engrams "signed or not" |
| `src/data/experiments.json` | Exp 10 "clean re-validation" only; Exp 56 / 61 "signed"; Exp 37 cross-model silent on #889 | as above | Exp 10 summary + finding carry the narrow re-run; Exp 56 / 61 unsigned with the date; Exp 37 cross-model names the void arm. 99 rows, none added |
| `src/data/components.json` | "pymaxim 1.3.0 (PyPI wheel)" | the 1.3.1 wheel registry | "pymaxim 1.3.1 (PyPI wheel)", 97, derived |

**Left as is, deliberately.** Exp 60, Exp 61 and R3's numbers and scopes, byte for byte; the
landing's 1.3 card (only its Exp 56 "signed" word moved); every "signed bundle" sentence that is
about the signing feature itself. No score card is linked (the site links none). Exp 62's page and
numbers are unchanged; only its release status is stated.

**Not carried to the site.** The release-integrity items (green-nightly gate, the network-free test
process, the prereg lint over 1.3's own experiments) — true and guarded, but engineering process
rather than something a user can act on; the site's evidence pages already point at the ledger.
The removed internals (`Executor.get_last_rpe`, `SupervisionPolicy.allowed_mode_transitions`) and the
validation refusals, which the site links to via the release notes' Upgrading section.

**Different-reader pass (before either PR).** An independent agent re-checked every changed claim
in both diffs against the sources above and the wheel, re-running the cheap measurements. Fifteen
findings, all folded: the Exp 56 correction was mis-attributed to 1.3.1 (it is #942's); the
`diagnose()` "~12 s" is for an **unreachable** leader and a stalling one takes longer; "three memories
… leave one" misread the clobber (all three are lost; the one is a new capture); an unknown
`memory_strategy` raises at the first `sleep()` in Python, not at construction; `load.hippocampus`'s
silent empty result on a `~` path (now defect 2 above); the preamble carries the **four** §1
constraints from the Constitution's Runtime Preamble section (plus one line that is not in §1);
"no shipped runtime attaches" an approver (#827) rather than "none can be attached"; the receiver
journal's limits (per receiver session, verified admissions only, `--require-signed` only); the Exp 10
commit is operator-attested; the byte cap is #825; "only Wire-A and Wire-1 attribute" read as if both
did (Wire-1 did not) — now "the only valid ablations"; an unreadable internet policy fails closed;
the strength model removes a memory "that is not recalled"; and this section's own framing line.

### Acceptance checks — 1.3.1

- [x] Version line 1.3.1 "Hardening", 2026-09-27 (UTC upload time), links to the release notes, CHANGELOG, GitHub Release and PyPI 1.3.1.
- [x] "No new behavioural claim" stated first; 1.3.0's claims stand with the three corrections; Exp 62 labelled ledger evidence, not a 1.3.1 claim.
- [x] No sentence says Exp 56 or Exp 61 used a signed bundle; every remaining "signed bundle" is about the signing feature.
- [x] Every security item carries its limit (#924, #823, defense-in-depth sandbox); memory strength appears only as recording.
- [x] Exp 10 reads MAINTAINED (narrow), 2026-09-27, with the one-turn / D13 / #935 / no-link-accumulation scope wherever its status appears.
- [x] Exp 37 / 38's NAc-bias-off arm is void on every page that lists the ablations; attribution only to Wire-A and Wire-1.
- [x] Every upgrade break is reflected in the snippets and guides that touch it (`encoding=`, passive, `--receiver-agent-id`, `--api-key`, `--license`, `--release-sequence`, `--queen-key`, `--accept-v1`, `--session`, `diagnose()`); #939 warned where the Hippocampus API is documented.
- [x] A different reader checked every changed claim against the engine sources before the PRs; its 15 findings are folded.
- [x] 93 CLI flags / 19 verb groups checked against the 1.3.1 wheel; the required-flag pass's `--trust` defect fixed; the sharing flow run end to end on the wheel.
- [x] 48/48 Python snippets compile; the capture, load, retrieval, strategy and inspect snippets run on the wheel.
- [x] Counts derived: components 97 from the wheel registry; experiments 99 from `experiments.json`.
- [x] `pnpm build` clean (155 pages); 12,217 internal links + fragments resolve; 154/154 sitemap routes present.
- [ ] **After merge/deploy:** re-crawl the live sitemap, confirm the version line via `live-site-check`, and spot-check `/installation/#upgrading-to-131`, `/concepts/operating-modes/#enforced-since-131` and `/research/evidence/#cross-session-memory-persistence`.
- [ ] **Human-only (carried since 1.0.9):** visual / mobile / keyboard / accessibility pass in a real browser — the longer installation page and the two new cautions on `/systems/hippocampus/`.


## Engram pages — 2026-09-25 (not a release refresh; engine truth = `docs/wiring/engram-formation.md`)

**Framing rule.** An engram is scored on four counts — forms, stays specific, is recalled from a
partial cue, changes behaviour — and the site states each family's score, not its design. The one
family that is an engram on all four counts **without the LLM** is the situation engram (an EC
sensor cluster carrying NAc fear or want; Exp 45/52/53b/56/60/61/62 rung A EARNED). Episodic and
semantic traces change behaviour only as LLM prompt text. Motor engrams are designed and have **no
production caller**. Bio-inspired, never "Maxim has engrams like a brain". Fix plan and issues:
`docs/plans/engram_formation.md` (#908–#911, #899, #848).

### Findings (route → claim before → truth source → fix)

- `/systems/cerebellum/` §Motor programs and engrams → program executor with pain gates + 10 % gate
  tightening; engrams "decay after roughly two days"; "context modulates motor execution" → #909
  (no `ProgramExecutor`/`execute_program` in `src/`; no engram decay code; `form_engram` /
  `query_engrams` / `cerebellum_modulator_factory` have no production caller) → rewrite as "designed,
  not wired": the forward model trains live on real readings; nothing reads its predictions; state
  not persisted until #908 lands. Say "Dormant", link the plan's E7.
- `/systems/cerebellum/` persistence / "live Cerebellum backing every SEM tool" (if present) → #908,
  #909 → remove.
- `/embodiment/sem-protocol/` "engram similarity", "the engram system learn[s]" → #909 → name what
  actually learns (NAc, forward model) and drop the engram clause.
- `/memory/overview/`, `/systems/hippocampus/` "engram co-allocation" → an analogy, keep it as one,
  but link the new page so the analogy is not read as a claim.
- **New page** `/memory/engrams/` → the five families with the four-count table, the situation
  engram's EARNED evidence and its two limits (cosine separates only neutral→extreme swings; the
  `time_of_day` wrap, #899 — the drowning fear misses in the last ~5 % of the day), and the honest
  "prompt text only" for episodic/semantic.

### Acceptance checks — engram pages

No "engram" sentence on the site describes a mechanism without its caller status; every EARNED
number quoted matches its ledger row; `/systems/cerebellum/` contains no program-executor or
two-day-decay claim; `pnpm build` clean; links resolve.

## 1.3.0 refresh — 2026-09-19 ("Oasis-2"; PyPI `upload_time` 2026-09-19T20:24Z, tag `v1.3.0` @ `ad541dd7`)

**Framing rule, applied.** 1.3 moves the LEARNING SIGNAL from a teacher to the world — the game's
own pain — not "the reward" (the reward half, eat-when-hungry, came out prior-driven in R2).
Minecraft is the instrument, never a demo: no page says "Maxim plays Minecraft" or implies general
competence. The honest shape, used verbatim across the site: a substrate-primary agent, no LLM in
the action path, learns a fear keyed to a situation from game-native pain, and that fear transfers
to an agent that never felt it. Every claim carries its scope (one contingency, one pool, one world
layout, substrate-primary) and the four named non-claims (extinction, scaling, another pool,
hive-side promotion). R3 is presented as an instrument and a frozen baseline with **nothing
graduated**, and its "survival is a ceiling — the drive buys cost, not life" reading is stated
wherever its numbers appear. Site fix: **maxim-web PR #25** (`docs/1-3-0-oasis-2`); this section is
its engine companion.

**Correcting the record on 1.2.1.** The site DID cover 1.2.1 (maxim-web #24, merged 2026-09-10) and
inherited its "completes the spoken-code device-pairing loop end to end" headline. That sentence is
gone: `/reference/cli/` now states the correction — the pieces ship (contract 0.5.0 and its pairing
screen, `make_pairing_announcer`, the device speak sink, the audio fix), the composition does not;
**no shipped command constructs the announcer**, so a plain `maxim serve` runs with pairing disabled
and pairing needs an embedder owning both the console and a live robot handle. Verified live on the
wheel, not inferred: `/api/hello` → `{"contract_version":"0.5.0","auth":"bearer","pairing":"none"}`
and `POST /api/pair/request` → **409**. D87's two hardware-owed audio properties are named beside it.

**Verified against the artifact, not a proxy.**

- **Clean venv** (`python3 -m venv` on 3.14, `pip install pymaxim==1.3.0`, then the `console`
  extra). `ComponentRegistry().list_refs()` = **97** = the regenerated `components.json` count
  (`--label "pymaxim 1.3.0 (PyPI wheel)"`); no components added or removed since 1.2.0 — the 1.3
  body work MODIFIED `minecraft_player` (gains the `is_in_water` sensor and the `flee` /
  `escape_water` affordances), which the catalog diff shows and the count does not. **No**
  Mineflayer/bridge JS anywhere in the wheel, so the site keeps saying the live seam needs a
  checkout — now naming Paper **1.20.4**.
- **CLI flags:** every `--flag` in a site bash block (63 across 15 verb groups) checked against the
  1.3.0 wheel's `--help`. **One real defect found and fixed:** the site documented
  `maxim substrate keygen --identity <id>` in two places (`/reference/cli/`, `/guides/oasis/`); the
  flag is **`--signer-id`**. It came from the 1.2.0 refresh misreading the help text's metavar
  (`signer_identity to bind the key to`) as the flag name — a command nobody had run. **48** Python
  snippets compile.
- **The score card's own finding, honoured:** `maxim substrate invalidate --drop-geometry` does not
  run as written in these notes — `--help` on the wheel shows `--drop-geometry` takes the stale tag
  as a VALUE and needs `--session`, plus `--apply` to write anything. The site publishes the
  two-step form instead (census first, then the tag it prints).
- **Engine truth read at the tag**, not from a summary: `release_1_3_0.md`, CHANGELOG `[1.3.0]`,
  `exp60_*` / `exp61_*` / `r3_survival_benchmark_prereg.md` §Outcome, the Exp 56 prereg's
  §Re-baseline runs, the graduation ledger's Tier-1 rows, and
  `docs/limits/score_cards/2026-09-19-claude.md`.
- **Build:** `pnpm build` clean, 54 pages; **3,416** internal hrefs + fragments resolve in `dist/`
  (URL-decoding checker); all 53 sitemap routes present.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | 1.2.1 "Spoken-code loop"; "It completes the spoken-code device-pairing loop end to end" | PyPI `upload_time`; `release_1_3_0.md`; the 1.3.0 §Correction | 1.3.0 "Oasis-2" (2026-09-19 UTC); the learning signal moved from teacher to world; Exp 60 / Exp 61 / R3 in three bullets with R3's "not life"; the four non-claims and the BLOCKED dark=danger stated; the 1.2.1 overclaim removed, not re-worded |
| `/research/evidence/` | 1.2 claims only; seam bullet said claims "landed in 1.2" | `exp60_*`, `exp61_*`, `r3_*` §Outcome | Three new entries: Exp 60 (with the positive-link caveat and the fear-only first placement), Exp 61 (with the three control arms and the loop-OFF gate wording), R3 as an instrument with its two post-data amendments disclosed; seam bullet now names 1.2 AND 1.3 and the 1.20.4 move |
| `/research/evidence/` § where it didn't hold up | no Exp 58 | Exp 58 prereg; Exp 60 §pivot | "Dark means danger" recorded as BLOCKED at the instrument — the sensors cannot separate the situations, so the cue was swapped to water |
| `/research/limits/` | L11 table with A4 0.0566 / 0.9984 as "the re-measure" | `l11_sensor_dilution.md` 2026-09-15 row | The 09-15 re-read of the SAME trace added beside it (A4 0.0881 / 1.0 / 0.6852, same verdict); the 09-04 numbers stand as measured under the old `saturation` range, and the delta is that one sensor |
| `/reference/cli/` | `keygen --identity`; hello without `pairing`; pairing "available" | wheel `--help`; live `maxim serve` probe; 1.3.0 §Correction | `--signer-id`; `"pairing":"none"` in the hello body; the pairing bullet rewritten to the correction (409, no shipped command wires it, embedder needed) with D87 kept; `cluster_fear` transport + the 0.75 discount; the two-step `invalidate` recipe |
| `/guides/oasis/` | `keygen --identity`; bundles carry wants only | CHANGELOG § Wire-4 fear travels in bundles | `--signer-id`; a bundle can carry a learned situation FEAR, clamped + allowlisted on export, bounded and discounted ×0.75 on ingest, dropped if its world node did not survive; pair 1.3 exporters with 1.3 receivers |
| `/guides/simulation/` | seam "is apparatus for 1.2" | 1.2/1.3 outcomes | "carried the 1.2 and 1.3 behavioural claims" |
| landing | 1.2 headline first | `exp60_*`, `exp61_*`, `r3_*` | New first card: the fear learned from the world and transferred, with the control twin, the 12/12-vs-zero shape, and R3's cost-not-life reading |
| `src/data/experiments.json` | 89 rows | the three §Outcome sections | Exp 60 + Exp 61 `recorded`, R3 `reference-only` (an instrument, nothing graduated); Exp 56 row annotated with RB-1 and its disclosed duplicate row |

**Left as is, deliberately.** The 1.2 claims (Exp 56 earned, Exp 57 partial with its total-experience
cost) are untouched — 1.3 did not revisit them, and the Exp 56 re-baseline is a same-seed
reproduction, so the site says exactly that and does not upgrade it to a replication. The nine
simulation pages keep their "at 1.1.3" verification stamps. The components count stays 97 because
nothing was added — the body diff is visible in the catalog instead.

**Not carried to the site.** 1.4's name (decided at release from the highest earned result — the
site presents "generalization and multi-step credit" as a direction, never a promise) and the
perception fabric / microduck, which wait for a second robot body.

### Acceptance checks — 1.3.0

- [x] Version line 1.3.0 "Oasis-2", date 2026-09-19 (UTC upload time), all four release links resolve.
- [x] No page says or implies Maxim plays Minecraft; every mention calls it the instrument.
- [x] Exp 60 and Exp 61 each carry their scope and their named non-claims; Exp 61's "first loop-live submersion" wording preserved (the lifecycle's loop-OFF gate submerges once before the measured run).
- [x] R3 presented as an instrument with nothing graduated; "survival is a ceiling / the drive buys cost, not life" wherever its numbers appear; both amendments disclosed.
- [x] The 1.2.1 overclaim is gone and the correction is stated where pairing is documented, verified live (`pairing":"none"`, 409).
- [x] The 1.2 claims are byte-unchanged; the Exp 56 re-baseline is described as a same-seed reproduction, not a replication.
- [x] Every CLI flag re-checked against the 1.3.0 wheel `--help` (one defect found and fixed: `keygen --signer-id`); 48/48 Python snippets compile; the `invalidate` recipe is the runnable two-step form.
- [x] Counts derived: components 97 from the wheel registry, experiments 92 from `experiments.json`.
- [x] `pnpm build` clean (54 pages); 3,416 internal links + fragments resolve; 53/53 sitemap routes present.
- [ ] **After merge/deploy:** re-crawl the live sitemap, confirm the version line via `live-site-check`, and confirm `/research/evidence/` serves the three new entries and `/reference/cli/` the pairing correction.
- [ ] **Human-only (carried since 1.0.9):** visual / mobile / keyboard / accessibility pass in a real browser — the new R3 table at narrow widths and the longer evidence page's heading rhythm.

---

## 1.1.4 refresh — 2026-09-05 ("The world seam"; PyPI `upload_time` 2026-09-05T02:47Z, tag `v1.1.4` @ `db4410de`)

**Framing rule, applied.** 1.1.4 is infrastructure only — no behavioural claim; Minecraft is
the instrument, not a demo. Every page that names the seam calls it apparatus for 1.2. The
L11 verdict is stated with both halves everywhere it appears: `mitigation-confirmed`, NOT
`retired-eligible` — A0 fully blind at N=16 (separation 0.0), A4 0.0566 vs the 0.70 bar; L11
stays ACTIVE with A4 as partial mitigation, world-only (interoception and audio byte-identical
to 1.1.3, so Exp 53b was not re-staled — the site previously said shipping *would* re-stale it).
Site fix: **maxim-web PR #20** (`docs/1-1-4-refresh`); this section is pymaxim PR #621.

**Verified against the artifact, not a proxy.**

- **Clean venv** (`python3 -m venv` on 3.14, `pip install pymaxim==1.1.4`; then the `console`
  extra). Wheel contains `_data/components/bodies/minecraft_player.yaml` — **16** `modality: world`
  sensors, counted by parsing the shipped YAML — `items/minecraft_bread.yaml`,
  `simulation/minecraft.py`, `simulation/minecraft_harness.py`, `embodiment/backends/minecraft.py`;
  **no** Mineflayer/bridge JS anywhere in the wheel (`find`), so the site says the live seam needs a
  checkout. `ComponentRegistry().list_refs()` = **94** = the regenerated `components.json` count
  (`pnpm build:components -- --source <wheel>/_data/components --label "pymaxim 1.1.4 (PyPI wheel)"`;
  +2 vs the 1.1.2 catalog: `bodies/minecraft_player`, `items/minecraft_bread`).
- **`maxim serve`**, run under an isolated `HOME`: banner prints `http://127.0.0.1:<port>/#token=…`;
  `GET /api/hello` → 200 `{"contract_version":"0.4.0","auth":"bearer"}`; `/api/identity`, `/docs`,
  `/openapi.json`, `/api/diagnose` → **401** without a token and 200 with `Authorization: Bearer`;
  `?token=` in the query → 401; `/api/pair/status` → **404** (A9.1 is post-`db4410de`, correctly
  undocumented); startup `WARNING Console UI contract mismatch … '0.3.0' … '0.4.0'` (the vendored
  `maxim-ui.json` says 0.3.0). `--show-token` prints the bare token. Without the extra the command
  exits with `OptionalDependencyError … pip install 'pymaxim[console]'`. Flags from `maxim serve --help`.
- **CLI flags:** every `--flag` in a site bash block (129 uses) checked against the wheel's
  `--help` for top-level, `doctor`, `peer`, `tunnel`, `config`, `model add`, `substrate`, `roy diff`,
  `serve` — all present (the two `--host` hits belong to `maxim-diagnostics`, a separate entry point
  in the wheel). **48** Python snippets compile.
- **Paths:** `maxim.utils.paths.resolve_user_state("sim_sandbox")` → `<data_home>/sim_sandbox`
  (D69); research reports are still `Path("data")/"sim_reports"/research_<id>` at `v1.1.4`
  (`research_orchestrator.py:119`, unchanged from `v1.1.3`) — the site says both.
- **Engine truth read from the tag**, not main: `release_1_1_4.md`, CHANGELOG `[1.1.4]`, limits
  ledger §L11 (disposition MITIGATED) + the tracking doc's 2026-09-04 row, graduation ledger
  (Exp 42 / 48 / 53b triggers fired and discharged without re-stale), bugs ledger D51 scope /
  D67 / D68 / D76–D79. `docs/experiments/README.md` is unchanged `v1.1.3`→`v1.1.4`, so the
  experiment index keeps its derived 85 rows. The 0.89 ms / ~240-node scan figures come from
  `docs/experiments/data/ec_scan_cost_2026-09-03.json` (the 0.31 ms spot check in the plan is
  marked informal there and is not on the site).
- **Build:** `pnpm build` clean, 53 pages; **4,927** internal hrefs + fragments resolve in `dist/`
  (checker URL-decodes; the crèche fragment resolves); canonical tags only `pymaxim.bio`; all 52
  sitemap routes present in `dist/`. Live, pre-merge: `docs.pymaxim.bio/<path>` → **308**
  path-preserving, `/` → `/getting-started/`; GitHub `releases/latest` → `v1.1.4`.

### Findings (route → claim before → truth source → fix)

| Route | Before | Truth source | Fix |
|---|---|---|---|
| `/getting-started/` | 1.1.3 "Reachability"; release-notes link to the announcements folder | PyPI `upload_time`; `release_1_1_4.md` | 1.1.4 "The world seam" (published 2026-09-05 UTC), links to `release_1_1_4.md`, CHANGELOG, GitHub release; four sentences on what 1.1.4 is — a seam, a world-only encoding change, console auth, **no behavioural claim** |
| `/research/limits/` | "Mitigation — selected, not shipped … not yet re-measured on a real body"; "Shipping the mitigation re-stales Exp 53b" | limits ledger §L11, tracking doc 2026-09-04 row, graduation ledger | Mitigation shipped **world-only** (N=6 stability 0.97→0.62 is why), scan-cost measured first; pre-registered re-measure table (A0 0.0 / A4 0.0566, clusters 1 / 3, stability 1.0 vacuous / 0.9984); verdict both halves; range re-centring finding (0.926 → 0.747); 53b NOT re-staled |
| `/research/evidence/` | no mention of the seam; loudness "1.1.1, 1.1.2 and 1.1.3" | release note; CHANGELOG (no loudness in 1.1.4) | "The Minecraft world seam (1.1.4) is apparatus, not a result" bullet — nothing on the page changed because of it, bridge JS is repo-only; loudness spans 1.1.1–1.1.4 |
| `/memory/overview/`, `/systems/entorhinal-cortex/` | scan "in pure Python"; "no published latency figure at all" | CHANGELOG PR 0/PR 1; `ec_scan_cost_2026-09-03.json` | vectorized since 1.1.4, still exact, decision-equivalent by test, not an index — LSH correction stands; committed cost figures with conditions |
| `/embodiment/sem-protocol/` | sensor table without `modality` | wheel `embodiment/spec.py` (declarable tags `world`/`audio`; interoception refused; sub-sensor refused) | `modality` row + paragraph; range re-centring note |
| `/reference/cli/`, `/installation/` | no `maxim serve` anywhere on the site (so no curl to fix — checked) | `maxim serve --help`; live probe above | New "Console server" section: bearer auth always on, fail-closed, `#token=` URL, `--show-token` / `--rotate-token` / `--dump-openapi`, `/api/hello`, sandbox-mode exception, **UI bundle 0.3.0 vs server 0.4.0 warning** (the bundled UI is not promised as current); `console` extra row |
| `/reference/components/`, `/embodiment/component-library/` | pinned to v1.1.2, 92 components | wheel registry | regenerated from the 1.1.4 wheel, 94 (derived), links pinned to `v1.1.4` |
| `/guides/simulation/{outputs,sandboxing,index}/` | trace "under `data/sim_sandbox/` relative to the working directory" | D69 / `resolve_user_state` | trace under the data home since 1.1.4; research reports still CWD-relative; section stamp notes what 1.1.4 changed and that the seam is not covered |
| `/research/behaviors/audio/` | "none of 1.1.1, 1.1.2 or 1.1.3 shipped it" | CHANGELOG | "none of 1.1.1 through 1.1.4" |
| `docs/plans/sandbox.md` (repo doc, not rendered) | "the engine's own posture (`maxim serve` binds 127.0.0.1, no auth) is kept" | `maxim serve --help` sandbox paragraph | dated note: bearer auth in every mode except sandbox; decisions 2 and 3 stand |

**Left as is, deliberately.** The nine simulation pages keep their "at 1.1.3" verification stamps
(each claim carries the version it was checked at; re-stamping without re-reading would be a proxy).
Landing hero, experiment index and evidence cards: unchanged — no result moved. The Exp 53b card's
"re-validated 2026-09-02" wording stands (1.1.4 discharged its triggers without re-stale).

**Not documented (post-`db4410de`, `[Unreleased]`):** A9.1 spoken-code pairing, `/api/pair/*`,
console contract 0.5.0.

### Acceptance checks — 1.1.4

- [x] Version line 1.1.4 "The world seam", date 2026-09-05 (UTC upload time), release links resolve.
- [x] No page presents the world seam as a capability or a demo; every mention names it apparatus for 1.2.
- [x] L11 stated with both halves wherever dilution / the encoding appears (limits, evidence, SEM, getting-started); nowhere says the limit is fixed; A4 described as world-only.
- [x] EC scan described as exact and vectorized; no approximation language re-introduced.
- [x] `maxim serve` documented with the token (no pre-existing quickstart or curl lacked it — there were none); bundled-UI skew stated, no UI screenshot or promise.
- [x] Nothing post-`db4410de` documented (`/api/pair/*` → 404 on the wheel).
- [x] Counts derived: components 94 from the wheel registry, experiments 85 from `experiments.json`, world sensors parsed from the shipped body.
- [x] Install commands + every CLI flag re-checked against the 1.1.4 wheel `--help`; 48/48 Python snippets compile.
- [x] `pnpm build` clean (53 pages); 4,927 internal links + fragments resolve; sitemap routes present; canonical only `pymaxim.bio`; `docs.pymaxim.bio/<path>` → 308 path-preserving (live).
- [ ] **After merge/deploy:** re-crawl the live sitemap (recipe in the 1.1 section) and confirm the version line via the `live-site-check` workflow, `/reference/cli/` serves the Console section, `/research/limits/` carries "mitigation-confirmed", and no `selected, not shipped` / `re-stales Exp 53b` / `blob/v1.1.2` strings remain live.
- [ ] **Human-only (carried since 1.0.9):** visual / mobile / keyboard / accessibility pass in a real browser — the new limits table and the CLI Console section at narrow widths, focus order on the copy-install button, contrast of the status chips, alt text on the favicon/og image.

---

## 1.1 audit — 2026-08-25 (gated the `1.1.0` final cut — published 2026-08-26; roadmap step 5b / item 16 / D24)

> **Post-audit additions (2026-08-26):** the Exp 53/53b hardware-readout result landed after this table was written and went live via maxim-web #8 (evidence card + cradle/home pointers, caveats incl. the three-bin representation and "demo, not evidence" for the video) and #9 (release-notes link, video link). Engine sources: `docs/experiments/53_cross_context_readout.md`, `docs/experiments/README.md`.

**Scope.** Every route in the live sitemap (39) plus the source of each page in
maxim-web `main` (`ae3dfef`), compared against release truth at `cfe489de` (the local
`1.1.0` cut as first written; rebased to `c579a5c1` on `release/1.1.0-final` with identical
file content, so every check below holds for that commit): `docs/experiments/52_nurture.md`, the graduation ledger, CHANGELOG
`[1.1.0]` + `[1.1.0rc1]`, `docs/bugs/README.md`, `docs/limits/README.md`, and the
**exact 1.1.0 wheel** (`python -I -m build` from `cfe489de` ≡ `c579a5c1`, installed in a clean venv;
every `maxim` flag and subcommand flag used on the site checked against `--help`; all
44 Python snippets compiled; `imagine(persona=)` confirmed to warn). Fixes:
**maxim-web PR #7** (`docs/1-1-website-audit`), `pnpm build` clean (40 pages), 2,137
internal hrefs + fragments resolve in `dist/`. The browser surface was again
unavailable — the human-only list at the end still stands.

**P0 re-verification (2026-08-20 fixes, live today):** Exp 48 v1 numbers gone and
disposition PARTIAL ✓ · index derives its count (82 live) with Exp 49 COMPLETE and 50
PRE-REGISTERED ✓ · architecture page carries the D19 accepted-debt wording with no
hard-coded count ✓ · tools page states fear gating is conditional and `run()` does
not enable it ✓ · EC hot path documented as O(N·d) with the ~10 ms figure withdrawn ✓
· custom-tool examples pass a non-empty `goal` ✓ · `docs.pymaxim.bio/<path>` → **308**
path-preserving to `pymaxim.bio/<path>`, `/` → `/getting-started/`, canonical only
`pymaxim.bio` ✓ (308, not 301 — permanent and method-preserving; acceptable).
**Version truth:** no page says 1.1.0 is out; install snippets are plain
`pip install pymaxim` (resolves to 1.0.9 until the cut, 1.1.0 after — correct both
before and after step 5b; nothing to change). PyPI at audit time: 1.0.9 stable,
1.1.0rc1 pre-release.

### Findings (route → claim on the site → truth source → fix in PR #7)

| Route | Claim on the site (before) | Truth source | Fix |
|---|---|---|---|
| `/` | Evidence cards: Exp 45 / 42 / "where it didn't hold up" (Exp 48 corrected); no Exp 52 | `52_nurture.md`; graduation ledger Earned row; Exp 45 row (`_big` block 2026-08-24) | New first card "Learning to want: orienting taught through hunger relief" (Exp 52, with one-session / n = 12 / sign-only-relief caveats); Exp 45 card: pre-repair magnitude "re-validated on the repaired robot in August 2026 — one session"; Exp 48 sentence now says the fix became Exp 52, link retitled "the apparatus case study" |
| `/getting-started/` | `maxim.imagine(goal=…, persona="adversarial")` | `api.py::imagine` — `persona=` is a 1.1 deprecated alias for `mode=`, dropped in 1.2 (CHANGELOG rc1 upgrade note) | Snippet uses `mode="adversarial"`; Evidence page added to "Where next" |
| `/installation/` | Python 3.10+, extras, `--list-models` / `--llm` / `--auto-download` / `--language-model` / `--mode exploration` | `pyproject.toml`, wheel `--help` | Verified, no change |
| `/reference/tools/` | "`register_tool()` is currently one-shot … open 1.1 decision (D18)"; "under the `adventure_architect` persona"; "`refinement` persona"; `cancel()` "reserved for 1.1+" | D18 FIXED 2026-08-23 (persistent; `unregister_tool`, `clear_registered_tools`, `list_registered_tools`); persona system removed (#482, `tools_dm.py`); `cli_parser.py` `--dm` | Persistent-registration bullet with the three new symbols and the behaviour change; DM/architect flow via `maxim --sim "<goal>" --dm`; "systematic measurement runs"; cancel wording "as of 1.1". Fear-gate section verified correct; `goal` non-empty in both examples ✓ |
| `/concepts/communication/` | outbound `send_message`, "like every side-effecting tool, is reviewed by the fear circuit" | `AgentConfig.with_fear_gate` default False; stable `run()` does not enable it (D24 P0 #4 residual) | "reviewed … *when the gate is active* (CLI on, stable Python API off)" + link to tool safety |
| `/concepts/architecture/` | D19 accepted-debt wording, `maxim --audit-architecture`, burn-down 1.1.x | D19 FIXED 2026-08-24 | Verified, no count hard-coded, no change |
| `/memory/overview/` | EC: LSH index vs O(N·d) centroid scan; ~10 ms withdrawn | D21 | Verified, no change |
| `/research/evidence/` | Graduated: Exp 10 / 42 / 45 / 49; Exp 48 "under investigation … next step randomised order"; Exp 45 "large-step arms remain n=1 per side, multi-rep block queued"; "Architecture layering … 33 open audit findings and no CI gate yet" | Exp 52 EARNED; Exp 48 SUPERSEDED (ledger); Exp 45 row `_big` block n = 8/side 2026-08-24, D30/D31, L9; D19; L8; roadmap item 18 | New graduated card "Caregiver-taught orienting through hunger relief" (both phases, all numbers, all caveats); Exp 48 moved under "Superseded" with the verdict standing for the constant-credit apparatus; Exp 45 caveat rewritten (both halves passed, one session, D30/D31, L9); L8 paragraph under Exp 37; architecture bullet → enforced against a reviewed baseline (no count); new bullet "Loudness / onset salience is not in 1.1" |
| `/research/cradle/` | Exp 48 "Built, embodied, and PARTIAL"; table stops at 48; "sanctioned next step is randomised stimulus order"; `--aut-mode substrate-primary` "slated for v1.1" (×2) | `52_nurture.md`; Exp 48 record ("re-run with `--credit constant`"); `cli-reference.md` (`--aut-mode` shipped, `[experimental]`) | Exp 52 section (mechanism change vs 48, Phase A + Phase B tables, gate v3, weak-seed L1 explanation, scope limits, links); table row 52 EARNED, 48 "superseded by 52"; Design-vs-built split into EARNED (52) / superseded case study (48); status bullets; `--aut-mode substrate-primary` "ships in 1.1 as an experimental opt-in" |
| `/research/experiments/` (+ `src/data/experiments.json`) | 82 entries; Exp 48 "current example" of Partial; 44b pilot only; 37 graduation entry "in-flight" | `docs/experiments/README.md` (+ this PR's rows), 44b §S4 (2026-08-24), L8 | +Exp 52 (recorded), +H2 loudness bench (reference-only, "NOT part of 1.1"); 48 finding notes supersession; 44b finding carries the S4 non-stationarity result (not a result promoting Exp 44); 37 graduation → `partial` with L8; 37 cross-model finding carries L8; count derived → 84 |
| `/research/experiments/cross-session-learning/`, `/research/experiments/substrate-primary-evidence/` | Exp 37 PARTIAL rows without the time-reproducibility limit | L8 (2026-08-22: same commit, same seeds — 0.42 June vs 0.71 August) | L8 added to the Exp 37 row and the PARTIAL bullet on both pages |
| `/guides/simulation/` | "Personas … `Persona` dataclass … `--sim-mode` (preferred) or the deprecated `--persona`"; `/persona` command; "Use `--persona campaign`" | `cli_parser.py` (`--persona`/`--sim-persona` REMOVED in 1.1; `--sim-mode` is a free-form label); `tools.py` `approach` frames | Section rewritten as "Modes (the persona system is gone)": `--sim-mode` is a label, strategy comes from goal text + `approach` frames (adversarial/sweep/cooperative/confused/escalating); `/persona` row and thread diagram entry removed |
| `/guides/reachy-mini/` | extra pins `reachy-mini[gstreamer]>=1.8.3,<2.0`; orient section credited by relief; no loudness claim | `pyproject.toml` `reachy = ["reachy-mini>=1.8.3,<2.0"]` | Pin corrected; rest verified (no loudness / startle / onset-salience claim) |
| `/research/behaviors/audio/` | "not yet buildable", no loudness claim | roadmap item 18 (bench done, design 1.1.1) | Added one status line: nothing in 1.1 reads sound level; loudness / onset salience is not part of the audio path |
| `/research/behaviors/overview/`, `/research/behaviors/vision/` | `StartleResponse` described as startle | roadmap §Bio-fidelity corrections ("Drop 'startle' — this is ORIENTING") | Naming note: the class implements orienting (superior colliculus), not a startle brace; name unchanged in 1.1 |
| `/systems/nucleus-accumbens/` | `--aut-mode substrate-primary` "opt-in and slated for v1.1" | `cli-reference.md` | "ships in 1.1 as an experimental opt-in"; llm-primary stays the default |
| `/reference/cli/`, `/guides/networking/` | `maxim doctor --as/--json/--retry/--last-decision`, `maxim roy diff --json`, `maxim model add --local --chat-format`, `peer`, `tunnel`, `config` | wheel subcommand `--help` | All present in 1.1.0 — verified, no change |
| `docs.pymaxim.bio/*`, `/` | alias + canonical | live crawl | 308 path-preserving, `/` → `/getting-started/`, canonical `pymaxim.bio` — verified |
| all routes | Oasis/Hivemind availability, hosted/sign-up framing, benchmark numbers, "remembers you" without Goldilocks limits | this doc §What NOT to put on the site | None found (Oasis stays "next build, not available"; Hivemind only as merge mechanics; Console local-first) |

**Engine-side changes in the same pass (this repo, `docs/website-1-1-audit`):**
`docs/experiments/README.md` gains the Exp 52 row (complete — EARNED) and the H2
loudness bench row (bench note; not a result), and the Exp 48 row notes its
supersession — the site index is derived from that table, so the engine changed first.

### Acceptance checks — 1.1 (state at PR time; re-run the live half after deploy)

- [x] Every sitemap route returns 200 or an intentional permanent redirect (39 routes, live).
- [x] No live page carries Exp 48's retired disposition or v1 numbers (0.875 / 0.448 only inside the retirement caution).
- [x] Exp 52 present on home, evidence, cradle and the index with its caveats; Exp 48 marked superseded; Exp 44 exploratory only; 44b not promoted; Exp 50 pre-registered.
- [x] No loudness / startle / onset-salience claim for 1.1; "startle" flagged as a naming mislabel.
- [x] Stable-API contract repairs reflected: `register_tool` persistent (+3 symbols), persona removal, `goal` non-empty, fear gate opt-in. (`load.agent()` / `MemoryCorruptionError` are not described on the site — nothing to correct.)
- [x] Experiment count derived (84 after this PR), no hard-coded architecture count.
- [x] Python snippets compile (44/44); CLI commands checked against the **1.1.0 wheel** `--help` (top-level + doctor / roy diff / peer / tunnel / config / model add).
- [x] Canonical tags resolve only to `pymaxim.bio`; `docs.pymaxim.bio/<path>` redirects path-preservingly.
- [x] `pnpm build` clean; 2,137 internal links + fragments resolve in `dist/`.
- [x] **After merge/deploy (done 2026-08-26, #7 merged as `97fc13d4`, Workers Build auto-deployed):** all 39 routes 200, canonical only `pymaxim.bio`, `docs.pymaxim.bio/<path>` → 308, "84 experiments", Exp 52 card live, no stale strings (`currently one-shot`, `33 open audit`, `slated for v1.1`, `--persona`, v1 numbers, `[gstreamer]`). Recipe kept — re-crawl the sitemap (`curl -s https://pymaxim.bio/sitemap-0.xml | grep -o '<loc>[^<]*'`, then fetch each; on a sinkholed network use `curl --resolve pymaxim.bio:443:172.67.172.44`) and confirm "84 experiments", the Exp 52 card, and no `currently one-shot` / `33 open audit` strings.
- [ ] **Human-only:** visual / mobile / keyboard / accessibility pass in a real browser (Starlight sidebar + the new home card at narrow widths; focus order on the copy-install button; contrast of the `reference-only` and `partial` status chips; alt text on the favicon/og image).
- [x] After `1.1.0` is published: `pip install pymaxim` in a fresh venv resolves 1.1.0 and `maxim --help` matches the wheel checked here (the site needs no text change for that). **DONE 2026-08-26** — verified by the web session post-publish (fresh venv → 1.1.0; flag set identical); Maxim-web #9 adds the release-notes pointers.

---

# pymaxim.bio — 1.0.9 website handoff (live audit 2026-08-19)

> **LIVE CONTENT AUDIT COMPLETE (2026-08-19); the P0 website fixes shipped 2026-08-20
> and 1.0.9 was published 2026-08-23 — the remaining items below gate the 1.1
> cut, not 1.0.9.** All 38 routes in the 2026-08-19 sitemap were fetched and compared
> with the release-candidate ledgers. The browser surface was unavailable, so
> responsive layout, visual accessibility, focus order, and copy-button behavior
> still require a human/browser pass. D24 records the verified content and
> canonical-domain defects below.

Spec for the **maxim-web** repo (Astro/Starlight → pymaxim.bio). This is *what to say
and how to frame it*, not the Astro code. Everything here is discovery-only + honest —
the site's credibility is the product's credibility, so under-claim before over-claim.

## Headline status after the August evidence pass

Do **not** promote Exp 44 to the home headline for 1.0.9. The original result is
exploratory, and the Exp 44b pilot is explicitly not a result. The pilot found
that the transplant control is name-mismatched and that the two reported axes
encode the same entity/affordance pair rather than independent effects. The
confirmatory campaign is not frozen.

The defensible 1.0.9 headline is the repository positioning:

> **A bio-inspired LLM harness that carries experience-grounded memory, causal
> links, drives, and valence across sessions without fine-tuning model weights.**

The substrate augments prompt context in the default LLM-primary path. It does
not generally override the LLM's prior. Substrate-primary discrimination is a
separate, narrowly graduated mechanism result.

Exp 44 may appear only as **exploratory evidence** with the original modest-N,
residual-color caveats plus the later Exp 44b name-mismatch and non-independent-axis
findings. See [Exp 44](../experiments/44_substrate_counterfactual.md) and the
[Exp 44b pilot](../experiments/44b_pilot.md).

## Verified P0 corrections for maxim-web

1. **Retire the Exp 48 v1 apparatus claim.** Remove every `PASS`/`GRADUATE`
   disposition and the `0.875 vs 0.448` numbers from `/research/cradle/`,
   `/research/experiments/`, and evidence cards. Current truth is **PARTIAL,
   apparatus-v2**: mother effect re-earned at `0.649 vs 0.167` (`+0.482`), but
   LEARNED-v2 missed by `0.001`; the completed sweep indicates credit-tipped
   phase-locked attractor selection, not graded orienting skill.
2. **Regenerate the experiment index.** The live site stops at Exp 48 and
   hard-codes `76`. Add Exp 49 as COMPLETE (H1 supported; H2/H3 pass), add Exp
   50 as PRE-REGISTERED (not a result), and derive the displayed count from the
   source collection.
3. **State architecture debt.** `/concepts/architecture/` says Maxim enforces
   strict one-way dependencies. The intended boundary currently has 33 audit
   findings and no CI regression gate. Baseline enforcement is a 1.1 gate.
   **Update 2026-08-24 (D19 landed):** the 33 findings are now a reviewed
   accepted-debt baseline and CI fails on additions — the page's "CI enforcement
   gated on 1.1" wording should become "enforced against a reviewed accepted-debt
   baseline shipped in the wheel; run `maxim --audit-architecture` for the current
   count; burn-down is 1.1.x". Do NOT hard-code the count on the site (the 76 lesson):
   it changes with the first burn-down commit.
4. **State conditional safety wiring.** `/reference/tools/` says every
   non-introspection tool call passes the fear circuit. `with_fear_gate` defaults
   false, stable `maxim.run()` does not enable it, and wrapper construction logs
   and continues on failure. Describe behavior only when the wrapper is active.
5. **Correct EC complexity.** `/memory/overview/` claims approximate search is
   `~10ms regardless of memory size`. Indexed signature queries use LSH; the
   substrate hot path performs an exact same-modality centroid scan, `O(Nd)`.
6. **Correct stable API examples.** Custom-tool examples must pass a non-empty
   `goal` to `maxim.run()`. The call remains a blocking service loop until
   interruption/runtime shutdown; goal completion does not stop it and
   `goal=None` installs no terminal reader. D18 still tracks registration lifetime.
7. **Fix the documentation alias.** `docs.pymaxim.bio` currently serves the
   marketing homepage and declares `https://pymaxim.bio/` canonical. Make it a
   path-preserving permanent redirect; `/` should land on
   `https://pymaxim.bio/getting-started/`.

## Suggested page / section changes

1. **Home hero** — use the scoped LLM-harness positioning above. Supporting
   evidence can point to maintained Exp 42 discrimination and real-hardware
   sensorimotor learning; do not elevate Exp 44's exploratory result.

2. **A "Proof" / "Evidence" page** (new or expand existing) — a short, honest gallery of
   the graduated/validated results, each one sentence + a link. Pull from the
   [graduation-candidates](../plans/behavioral_graduation_candidates.md) EARNED/POSITIVE rows:
   - **Real-hardware sensorimotor learning** (Reachy Mini sound-orient policy,
     no LLM in the action path) — Exp 45 series, with the current healthy-hardware
     and sensor-fold caveats from the graduation ledger.
   - **Operant orienting investigation** — Exp 48 is PARTIAL, not a proof card;
     present it as a case study in apparatus correction and falsification.
   - **Substrate-primary safe-vs-harm discrimination** — Exp 42 GRADUATE.
   - **Exploratory substrate-to-LLM influence** — Exp 44 belongs in an
     exploratory/in-flight section with the Exp 44b control findings, not among
     graduated proof cards.
   Each card: the claim, the honest caveat, the link. This page is the credibility spine.

3. **A "Vision → next" note** — the substrate now *learns from lived experience* in
   llm-primary (Phase 1, #437): the agent self-builds its substrate from use, so it stays
   fresh instead of only being pre-loaded. Frame as the direction, not a shipped headline
   claim yet (the behavioral self-build validation is future work).

4. **Local-first framing stays central** (already the position): Console is
   127.0.0.1-only, the tunnel carries the *resource* not the UI, Oasis contribution is a
   *local decision*. The website is discovery, not a service. Don't let the new results
   tempt a "sign up" / hosted framing — that contradicts the whole architecture.

## What NOT to put on the site yet

- Oasis as a live/available feature — it's the *next build*, not shipped. "Coming: peer
  substrate sharing (Oasis)" at most, clearly future.
- Any "the agent has memory of you across sessions that changes its behavior" claim
  without the Goldilocks limits — Exp 37/38 showed the naive version over-claims.
  Exp 44 is exploratory and Exp 44b has unresolved control/interpretation findings.
- Benchmark/leaderboard-style numbers — the results are mechanism demonstrations at
  modest N, not competitive benchmarks. Presenting them as benchmarks invites the wrong
  scrutiny.

## Acceptance checks

- Every sitemap route returns 200 or an intentional permanent redirect.
- No live page contains Exp 48's retired disposition or v1 numbers.
- The experiment count is generated and Exp 49/50 have correct statuses.
- Canonical tags resolve only to `pymaxim.bio`; `docs.pymaxim.bio/<path>` redirects
  to the corresponding canonical path.
- Python snippets compile and CLI commands are checked against 1.0.9 `--help`.
- The home and docs surfaces link to PyPI, GitHub, the defect/limits ledgers, and
  exact experiment sources.
- Complete a visual/mobile/keyboard/accessibility pass in a real browser; this
  could not be attested by the content crawl.

## Cross-repo note

The engine facts these claims rest on live in this repo's `docs/experiments/` +
`docs/plans/behavioral_graduation_candidates.md`. When a claim on the site changes,
update it here first (the experiment docs are the source of truth), then the site — same
direction as the `maxim serve` OpenAPI contract flow.
