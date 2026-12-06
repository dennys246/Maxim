- **A sim report now says whether it establishes the model the agent under test ran on** (baseline floors B0b PR 1,
  `docs/plans/baseline_floors_b0b_approach.md`): `report.json` provenance moves to `provenance_schema: 3`.
  `aut_model_attribution` is `established` or `not_established` (the old spelling, so a pre-B0b reader still reads
  "no claim"), with every refusal listed in the new `aut_model_attribution_reasons` (a closed set: the six
  attribution rules of #1227's decision I7, a citable finish, one hashed local model file on the AUT's router, a fresh
  session). Each `llm_calls` router also carries its per-(role, agent id) counts (`identities`; ids other than the
  AUT's and the reserved ones are hashed with a per-record salt, `identity_hash_nonce`), plus `window_started_total`.
  The AUT's and narrator's router serials are read from the routers the run handed out, not from their workers. The
  evidence gate recomputes the verdict and refuses an `established` it cannot reproduce; schema-2 records judge as
  before. All new keys are additive (`_format_version` unchanged).
- The in-process llama model file is now hashed from when it is loaded, not at report time; a local server's calls
  take its file hash only when the server reports serving that file; and a server hashed only after it began serving
  is stamped `local_file_late` (still valid for B0, refused for the AUT claim).
- `simulation_generator.generate_scenario` and `GenerateScenarioTool` now take the router to use and a required
  `role=` (`generate_scenario(description, llm=router, role=CallRole.AGENT)`), instead of building a private model
  whose calls bypassed the router's accounting; `maxim --generate-simulation` builds that router itself.
