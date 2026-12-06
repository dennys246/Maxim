# Baseline floors B0b: attributing calls to the agent under test (approach note)

> **Approach note v2 FINAL, 2026-12-05 (gates lane). Status: design pass CONVERGED (rounds 1–5); owner decisions
> AT1–AT6 TAKEN 2026-12-05 (all (a), the strict options; §8); ready for PR 1.** For [baseline_floors_b0.md](baseline_floors_b0.md)
> §B0b, after [#1227](https://github.com/dennys246/Maxim/issues/1227) (PR #1878, merged 9735e098) and #1228 (fixed by
> #1777). B0b writes into an evidence gate's inputs, so it gets an adversarial design pass on this note before any
> code (CLAUDE.md "Faster without lowering the bar" (1)). Rounds 1–5 are folded and the pass has converged
> (§Review record). Every code claim was checked against `origin/main` (bafb8e46, re-checked at
> 2f0eeca4). It does not change any #1227 decision: the attribution rule is decision **I7**
> ([request_identity_1227_approach.md](request_identity_1227_approach.md) §3.7), restated in §4, not re-decided. The
> owner decisions here are named **AT1–AT6** so they do not collide with B0's A–D, #1227's I1–I10 or B4's OB1–OB7.

## 1. Problem, and what B0b lets a reader establish

Every sim record stamps `aut_model_attribution: "not_established"`
(`simulation/serving_provenance.py::serving_provenance`, both returns), and the evidence gate requires that literal
(`scripts/_evidence_records.py::judge_b0_fields`; restated in `scripts/o19_verdict.py::b0_problems`). So no
comparison can claim which model the AUT ran on: M46's model parity, B4's arms (OB4) and the T1-16 63d attribution
re-run all wait on it.

#1227 gave every counted dispatch a (role, agent_id) next to its router serial
(`models/language/call_accounting.py::record_start` / `record_outcome`, key `identities`; the primitives live in
`src/maxim/utils/call_identity.py`), and stamps the AUT's id once (`simulation/orchestrator.py::_stamp_aut_agent_id`
→ `provenance.aut_agent_id`). It left three things to B0b (1227 note §7a): the claim verdict, the colliding-id
stamp, and persisting `identities` into `report.json` (today `serving_provenance` copies only `entries` and
`counts`).

**After B0b a record can establish:** inside the sim's window, every dispatch that a component bound to the AUT's
role made through the router was served by the AUT's own router object, and nothing else was, so the served set on
that serial (`llm_calls[<aut serial>].entries`, with B0's joined identity) is the AUT's served set. That the
components bound to the AUT's role are exactly the AUT-cognition components is pinned statically (G8 [R1-SF1]), not
established by the record.

**Still not established:**
- calls that bypass the router (§3, last rows) or never start (refused before `_complete_text_locked`);
- LLM calls a tool makes out of process: a model-run `bash` or `execute_file` command that calls a model, or any
  subprocess, has no serial [R1-SF5];
- what model a `server_reported` or `provider_name` identity really is. The peer path records an alias, which is
  attested, not established (B4 wiring D2). That is OB4's leader report, placed by AT1;
- sampling beyond temperature and seed (B0's list), and whether a sub-sim ran the arm its row claims
  (`arm_effective`, M46 / B4);
- any claim from a run whose `finish_reason` is not citable (a typed abort, D22), or across two sim processes sharing
  one server (B0's `concurrent_sims` covers one process);
- under AT6 (b) only: whether the AUT carried prior state (a resumed or adopted agent, a reused component registry);
- a hand-edited `report.json` or harness row: not defended here, the same class as M1's code-identity stamps [R1-N4].

## 2. Front gate: why existing infrastructure suffices

No new mechanism. The accumulator already counts per (serial, role, agent_id), strongly held, with the same
snapshot/delta/balance machinery B0 uses (`call_accounting.delta` already deltas `identities`, refuses a vanished
or shrinking key and drops zero-delta ones). `serving_provenance` already computes the window and the per-serial
records. B0b adds: (1) the identities in the persisted record, (2) one pure verdict function beside
`serving_provenance`, (3) the gate's independent restatement, (4) one named consumer (§5, PR 1b) [R1-SF4]. What
existing infrastructure cannot do, and B0b does not attempt: see an out-of-process call, and attest a remote model
file (AT1).

## 3. Every input the attribution consults, how it could lie, and the defence

| Input | How it could lie | Defence |
|---|---|---|
| **Call accounting rows** (`snapshot()` at window open, at report) | Calls from an earlier sim, a pre-sim call, a router collected before report, a dispatch in flight across a snapshot | B0's rules, unchanged: start-to-report delta, strong refs, registration at construction, balance in the window and at both snapshots (`window_problems`). An incomplete window refuses the claim (`window_incomplete`) |
| **Which serials are persisted** | The writer drops an active serial (today it keeps role serials and serials with window activity), so an `aut` call on a dropped serial never reaches the gate | A writer guard test: every serial with any activity in the window delta is persisted (G9) [R1-SF7]. Optionally the record also carries the window-wide `started` total over ALL serials, and the gate checks the persisted serials sum to it |
| **The identity counts** (`identities`, per serial) | Fewer identity counts than router counts (a dispatch counted with `identity=None`, a future path that skips it), so a hole hides a call | `router._complete_text_locked` always passes `current_identity()` today; the verdict AND the gate also require, per serial and per outcome, that the identities sum to the serial's `counts` (`identity_counts_unbalanced`) |
| **Role tags** (`utils/call_identity.py::claim_call_role` → `dispatch_role`) | A missed site, a broad scope, a wrapped helper calling twice, a wrong literal, an inherited token | #1227's own guards (one router call per `role_scope`, the by-reference token, `scripts/lint_request_identity.py`, the composed gate). Every miss counts `unattributed`, which refuses on any serial (I7) |
| **A router and role mis-wired together** | A narrator-side component pasted into the AUT path with the narrator's router AND `role=NARRATOR` (or an AUT component with the narrator's router and a narrator literal). Its calls are `narrator` on the narrator's serial; when it runs under `orchestrator._sim_orchestrator_scope` (the designer's pre-trigger does), its `agent_id` is `sim_orchestrator`, so clause 4 never fires and the record stamps `established` [R1-SF1] | G8, a CLOSED SITE TABLE [R2-DSF1], a static AST test over `simulation/orchestrator.py` and `simulation/tools.py` (read-only, no edit to either, so it stays outside the orchestrator line's fence). Which calls the table covers is MECHANICAL, not a hand-kept class list [R3-SF1]: in the two files, every `ast.Call` that passes `llm_router`, `aut_router` or `self._llm_router` as a direct argument (positional or keyword) must be a table row or on a named non-cognition allowlist. Each row is keyed by site (enclosing function, plus the assignment target or the registry call it feeds) and gives the exact router name expected and one of three role values: AUT (`role=CallRole.AUT`, or `role=self._role` in a class whose own site row is AUT), NARRATOR (`role=CallRole.NARRATOR`), or NO ROLE, "LLM held, not called", for a class that stores the router but never dispatches on it (`CheckCompletionTool`, `AnalyzeResultsTool`: neither reads `self._llm`), which is fail-closed because a later unscoped call through it would count `unattributed` [R3-N-f]; G8 asserts NO ROLE mechanically: the class body has no load of `self._llm` other than its own assignment [R4-N2]. The test fails on: a matching call that is neither a row nor allowlisted; a row whose router argument or role differs. The allowlist is an enumerated table in the test, one entry per call site (enclosing function plus callee name), each with a one-line reason. It holds no open-ended class. A callee defined in `orchestrator.py` or `tools.py` may be allowlisted only because G8 also scans its body, so wherever the forwarded router reaches a construction, that construction is a row. A callee defined in any other module is never allowlisted. It is a row, with the role its callee binds pinned (NARRATOR for the campaign runners and `generate_scene_manifest`, owner decision D), and a separate test pins that binding in the callee's module. A new forwarding call fails G8 until it is enumerated under one of these two rules. [R4-SF1] Today's allowlist entries are `_aut_maxim_agent`, `_fear_gate_aut_executor`, `_warm_aut_router` and `_build_aut_router`, all defined in `orchestrator.py`. `SimTail` is defined in `sim_teardown.py`, so under the second rule it is a row, not an allowlist entry, split by field [R5-N2]: `aut_router` is NO ROLE (attribute reads for cost and provenance, plus `run_provenance`); `llm_router` is NARRATOR, through `sim_teardown.run_roundup` → `report.py::analyze_simulation(llm_router=...)`, which dispatches under `role_scope(CallRole.NARRATOR)` with `agent_id` `sim_orchestrator`. A test pins that `role_scope` in `report.py`, and that `end_run` runs the roundup AFTER `save_run_report` takes the end snapshot; the `sim_teardown` test enumerates both `SimTail` router consumers and fails on a third. Any name rebinding OUTSIDE a call's argument list whose value is `llm_router`, `aut_router` or `self._llm_router` (`ast.Assign`, `ast.AnnAssign`, `ast.NamedExpr`, tuple unpacking, `for` targets, `with ... as` targets) also fails G8 unless enumerated; the existing worker/agent attributes are the expected entries [R4-N1, R5-N1]. A call's keyword arguments are already covered by the row/allowlist rule. Attribute reads such as `aut_router.n_ctx` are not arguments. So the consistent narrator swap at the AUT site, `_aut_entity_designer = EntityDesigner(llm_router=llm_router, role=CallRole.NARRATOR)`, fails its row, and a new AUT-cognition class fails until listed. The composed gate's oracle (1227 §3.9) covers the arms it drives |
| **`agent_id`** (`utils/call_identity.py::bound_agent_id`) | A swapped LLMWorker flips role and serial together; an unbound hop | I7's cross-check, which covers only calls **on a thread that binds the AUT's id** [R1-SF1]: there, the AUT's id with any non-`aut` role refuses. Main-thread work (`sim_orchestrator`) and unbound hops are outside it, which is what G8 is for |
| **The `<other>` bucket** (`call_accounting.OTHER_AGENT_ID`, past `MAX_AGENT_IDS_PER_SERIAL`) | Capped ids are merged, so the cross-check cannot see them. The cap is per serial for the router's LIFETIME, not per window [R1-N7] | A sim builds fresh routers (`orchestrator._build_run_llms`), so a sim router starts empty; a reused long-lived router that filled its cap earlier sends new ids to `<other>`, and any `<other>` delta in the window refuses (`capped_agent_ids`; 1227 §7 pass 4/5 NITs), so a full cap fails closed. The AUT id and the reserved ids never cap (`reserve_agent_id`) |
| **The AUT's id** (`provenance.aut_agent_id`) | Missing (a path that never stamps it); colliding with `sim_orchestrator`, `unattributed`, `<other>`, `sim_sub_aut` or an NPC id; a second source | One source (the variable bound at the loop seam, 1227 pass 4 SF-1). Missing → `no_aut_agent_id`; a reserved id → `colliding_aut_agent_id`; an NPC id collision makes NPC calls carry the AUT id with role `npc`, which the cross-check refuses. The non-vacuous key (§4) proves the loop carried this id |
| **The sub-AUT's id** (`simulation/tools.py::SUB_SIM_AUT_AGENT_ID` = `sim_sub_aut`) | A spawned sub-sim's agent runs on `aut_router` (owner decision A) with role `aut` and id `sim_sub_aut`, so (aut, other id) calls on the AUT serial are legitimate, not a lie [R1-N8] | Allowed by I7 (clause 2 needs the role, not the id). B0b reserves `sim_sub_aut` in `call_accounting` beside `sim_orchestrator`, so it never caps and is persisted verbatim, and lists it as a colliding AUT id |
| **The AUT router's identity** (`aut_router_serial`) | Today it is read from `aut_worker.router` (`serving_provenance`), the worker, not the router the AUT's components hold; a swapped worker would name the narrator's serial as the AUT's | B0b reads the serial from `aut_router` itself (`SimTail.aut_router`, the object #1228 hands every AUT slot), passed as a new required keyword to `run_provenance` / `serving_provenance`; `aut_worker.router is not aut_router` refuses (`aut_worker_router_mismatch`, writer-only). A writer guard test pins that the stamped serial is `aut_router.call_serial` by construction (G6) |
| **The narrator router's identity** (`language_router_serial`) | Read from `llm_worker.router` today, the same worker-not-router gap [R1-N1] | Read from `llm_router` itself (`SimTail.llm_router`), passed the same way. The serving probes still run on the workers' routers (`serving_provenance`'s `routers` list); B0b states that, and the worker/router match makes them the same objects on any run that can claim [R1-N2] |
| **Router serials** (`call_serial`) | Two roles on one object; a serial reused | Serials are process-unique (`register_router`), so serial inequality is object inequality. `aut_router_serial == language_router_serial` refuses (`shared_router`; a run without `--aut-model` shares, `orchestrator._build_aut_router`). `aut_router_serial` `None` refuses (`no_aut_router`) |
| **Served-call entries** on the AUT serial | Fallback providers, tier downgrades or placement tails on one router put more than one model there | Every entry is listed with its identity. Distinct models are counted on (identity, identity_source, model, served_id), never on temperature or seed, which split entries without changing the model; more than one is AT2 |
| **Identity strength: `local_file`** | (i) The in-process llama file is hashed at REPORT time (`serving_provenance._join_identity`'s `BackgroundDigest`), so a file swapped after load and before report hashes the new bytes. (ii) The owned-server join matches the URL root only, so a different server on the same host and port takes the spawner's hash. (iii) An owned server's digest can start late: `runtime/llm_server.py::set_active_spawner` starts it at spawn only once the process has asked for digests (`request_spawn_digests`, at its first sim's start); otherwise `active_spawner_digest` starts it on first use, after the server has run unhashed [R1-SF2] | AT1 (a) holds only with all three closed in PR 1: (i) the llama backend records its file's stat and digest at load, keyed per backend instance (two load digests for one path in one process with different results refuse), and the join refuses (`local_file_unhashed`) on a mismatch at report [R2-N-b]; (ii) the owned-server join also requires the entry's `served_id` to match the spawner's model path through `runtime/llm_server.py::_served_model_matches`, joining as `local_file` only on `True` (`None`, unknown, does not join) and with its profile-name/alias branch excluded for the join (it is called with `expected_profile=None`) [R2-N-a]; (iii) **one definition of late** [R2-DSF2]: `set_active_spawner` records a "digest started at spawn" flag with the digest; a digest `active_spawner_digest` starts later carries the flag false, and its entries stamp `local_file_late`. A server spawned by an earlier sim in the same process is hashed from its spawn (digests were already requested), so it is NOT late. `local_file_late` is B0-valid (the gate's `B0_IDENTITY_SOURCES` and `o19_verdict.py::b0_problems` accept it, with the same SHA-256 check), so the record stays citable for B0's claims and only the attribution refuses, with its own reason `aut_identity_late` |
| **Identity strength: attested** (`server_reported`, `provider_name`) | `server_reported` is an operator alias; `provider_name` a model string | The weak-evidence rule: attested identity is never the sole evidence for a status change. AT1 decides how the record says so (under AT1 (a) a cloud AUT, always `provider_name`, can never be `established` [R1-N6]) |
| **Leader-reported data** (`leader_disk_heads`, `/v1/models` served id) | Proxy HEAD, not code identity; an alias | Not consulted by the attribution. The served id feeds only `server_reported` identity, the (ii) join check and `model_changed_during_run` |
| **Env and config** (`MAXIM_LLM_PROFILE`, `llm.json` tiers, `--aut-model`) | The profile name says one model, the server serves another (#1538) | The attribution reads no profile name, env var or config value: serials, roles, ids and served entries only. Tier downgrades show up as entries (AT2). No new env var, so no conftest scrub |
| **Window state** (`concurrent_sims`, `model_changed_during_run`, `serving_captured`) | A shared accumulator; a model swap | Each refuses the claim (`concurrent_sims`, `model_changed`, `serving_not_captured`), so a non-gate reader never sees `established` on a record B0 itself would refuse |
| **How the run ended** (`finish_reason`) | A stopped, yielded or failed run is a typed abort; keying on the report `deadline` alone misses an abort with no deadline [R1-SF3] | The verdict takes `finish_reason` as a required keyword and refuses (`not_citable_finish`) unless it passes the gate's own rule (`_evidence_records.py::FINISH_OK` / `FINISH_OK_PREFIX`, `finish_ok`). The writer restates the set in `src/` (scripts are not importable from `src/`), and a parity test pins the two to the same answer on every listed value and a corpus of others |
| **Prior state** (`session_index`, `resume`, an adopted agent, `aut_component_registry` reuse) | A resumed or adopted AUT brings memory, NAc biases or imagined components from an earlier run, so the "AUT" is not the configured model alone [R1-SF6] | AT6 |
| **The report schema** (`provenance_schema`) | A record or projection claims 3 but drops `identities`; an old writer stamps a new value | The gate takes the schema from the executed commit (`provenance_schema_in`), never the record; at 3 it requires `identities` on every serial and `aut_agent_id` (§5). When OB4 bumps it to 4, the gate dispatches 2 / 3 / ≥ 4 explicitly, with a G4-style test that a schema-3 record still judges as 3 [R1-N5] |
| **The gate's anchor logic** (`provenance_schema_anchor`) | A later commit sets `PROVENANCE_SCHEMA = 2` again | The anchor (value 2) permits it, but a schema-2 record must carry the literal `not_established`, so a downgrade can only lose the claim (fail-closed). No second anchor is needed |
| **The stamped verdict** itself | A writer bug stamps `established` | `scripts/_evidence_records.py::judge_b0b_attribution` recomputes EVERY refusal computable from the record with its own code [R2-DSF3]: I7's clauses, the identity-sum balance, AT1 (every AUT-serial entry `local_file`), AT2 (one distinct (identity, identity_source, model, served_id)), AT6 (`session_index == 0`), plus the window flags; `finish_ok` is already judged by `judge_sim_fields`. It fails a record whose `established` it cannot reproduce. It still trusts the writer for which serials are persisted, `aut_router_serial`, the worker/router match and the counts themselves (AT3 [R1-SF7]); G6 and G9 guard those on the writer's side |
| **Router bypasses** (`agents/llm_agent.py`'s two `backend.complete` calls) | AUT cognition through a bypass has no serial, so it is invisible to every check above, the composed gate's recording backends included | G7 asserts REACHABILITY, not a site count [R1-SF5]: no class whose call path reaches `LLMAgent` / `ChatLLMAgent` is instantiated on the sim path. Today: `simulation_generator.generate_scenario` (reached only through `simulation/tools.py::GenerateScenarioTool`, whose name is in `modes/definitions.py::REGISTERED_TOOL_NAMES`; that set is the universe of tool names, and no `src/` site instantiates the tool on 2f0eeca4, so it is dormant, not live); ExecAgent's `BUILD_OWN` `ChatLLMAgent` (the sim AUT's ExecAgent is handed `aut_router` by `orchestrator._aut_maxim_agent`). PR 1 routes `GenerateScenarioTool` / `generate_scenario` through a handed-in router with a required `role=` (under 50 lines, Filing is not fixing), so registering it later cannot reopen the hole. `router.py::_warm_default_backend` calls a backend directly too; it is warmup, never counted and harmless (1227 §3.5) |

## 4. The attribution rule (decision I7, pinned; restated, not changed)

Inside the B0b window (from `report.capture_start_provenance` to B0's end snapshot), a record may claim the AUT's
model only when **all** of these hold (1227 note §3.7):

1. no call with **role** `unattributed` on ANY serial (never keyed on `agent_id == "unattributed"`);
2. on the AUT's serial every call has role `aut`;
3. no `aut` call on any other serial;
4. no call whose `agent_id` is the AUT's carries a role other than `aut` (this reaches only threads that bind the
   AUT's id; G8 covers the rest [R1-SF1]);
5. not vacuous: `aut_router is not llm_router` (here: distinct serials), and at least one dispatch at exactly
   (AUT serial, `aut`, stamped AUT id) with `success > 0` (its `ServedCall` exists because the serial's entries sum
   to its successes, B0's check);
6. the AUT id does not collide (reserved ids), and no `<other>` bucket moved in the window.

B0b adds only preconditions B0 or the gate already refuse records for (window complete, no concurrent sims, no model
change, captured, a citable `finish_reason`), the identity-sum balance, the worker/router match, and AT1, AT2 and
AT6.

**Outcomes, typed, never a silent `established`.** `aut_model_attribution` is `established` or `not_established`,
and `aut_model_attribution_reasons` lists EVERY refusal found, from a closed enum
(`serving_provenance.AttributionRefusal`): `serving_not_captured`, `window_incomplete`, `concurrent_sims`,
`model_changed`, `not_citable_finish`, `no_aut_router`, `shared_router`, `aut_worker_router_mismatch`,
`no_aut_agent_id`, `colliding_aut_agent_id`, `unattributed_call`, `non_aut_role_on_aut_router`,
`aut_role_off_aut_router`, `aut_agent_id_non_aut_role`, `capped_agent_ids`, `identity_counts_unbalanced`,
`no_completed_aut_dispatch`, `multiple_aut_identities` (AT2), `aut_identity_attested` (AT1), `aut_identity_late` (AT1, R2-DSF2), `prior_state` (AT6).
The list is empty exactly when the value is `established`. The verdict function is pure (snapshot data in, verdict
out), so every reason is unit-testable without a sim. `not_established` keeps its old spelling, so a pre-B0b reader
still reads "no claim".

## 5. Record shape, schema bump, and every consumer

**Schema 2 → 3** (`report.py::PROVENANCE_SCHEMA = 3`, still a plain top-level int). Forced, not a choice: a schema-2
gate requires the literal, and schema 3 is what lets the gate require the new keys from the code that ran.

New or changed `provenance` keys (all inside the existing `report.json`, which already carries `_format_version`;
additive per `public_format_freeze.md`):
- `llm_calls[<serial>].identities`: `[{"role", "agent_id", "counts": {started, success, exhausted, budget_reject,
  raised}}]`, sorted by (role, agent_id), from the window delta. Under AT4 (a) the AUT's id and the code-constant
  reserved ids (`sim_orchestrator`, `unattributed`, `<other>`, `sim_sub_aut`) appear verbatim; every other id appears
  as `utils/seeding.py::stable_hash_64_signed` of a per-record nonce plus the id, the nonce drawn from `secrets` (never
  the seeded RNG, so `--seed` cannot reproduce it) and stored in the record (`identity_hash_nonce`) [R3-N-g]. The gate needs equality only within one record, so this stays two-process safe, and the
  same NPC cannot be linked across committed records. Honestly stated: the AUT's own id, which can be a user-chosen
  adopted-agent name, is already in evidence as `aut_agent_id`, and stays there [R1-N3, R2-N-c];
- `aut_router_serial` / `language_router_serial`: now from the routers themselves (§3), same keys;
- `aut_model_attribution` and `aut_model_attribution_reasons` (§4);
- `aut_agent_id`: unchanged (written by #1227), now projected;
- `identity_hash_nonce` (AT4). It and the hashed ids differ on every run by design, so they are excluded from
  `tests/fixtures/orchestrator_characterization_golden_v1.json` and from any byte-identical rerun comparison [R3-N-g];
- optionally `window_started_total` (§3, the persisted-serials check).

No duplicate "served model of the AUT" field: readers take `llm_calls[str(aut_router_serial)].entries`, so two
fields can never disagree.

**Consumers in PR 1 (grep `aut_model_attribution|llm_calls|provenance_schema|PROVENANCE_SCHEMA|_router_serial` over
`src/` and `scripts/`, plus tests and fixtures):**

| Site | Change |
|---|---|
| `src/maxim/simulation/serving_provenance.py::serving_provenance` | persist `identities`; take `aut_router=`, `llm_router=`, `finish_reason=`; call the verdict; both returns (the uncaptured one stamps `serving_not_captured`); the (ii)/(iii) join checks |
| `src/maxim/simulation/report.py` (`PROVENANCE_SCHEMA`, `run_provenance`) | 3; required keyword-only `aut_router=` / `llm_router=` / `finish_reason=` forwarded (a forgotten one is a `TypeError`, not a silent worker-derived serial) |
| `src/maxim/simulation/sim_teardown.py::_sim_provenance` and both callers (`save_run_report`, the stopped tail) | pass the tail's routers and finish reason; no `orchestrator.py` edit (outside e6's fence) |
| the in-process llama backend (`models/language/`) | record the model file's stat and digest at load (SF-2 (i)) |
| `src/maxim/models/language/call_accounting.py` | reserve `sim_sub_aut` with the other code-constant ids |
| `src/maxim/simulation/tools.py::GenerateScenarioTool`, `simulation/simulation_generator.py::generate_scenario` | a handed-in router and required `role=` instead of a private `LLMAgent` (G7) |
| `src/maxim/cli.py`'s `generate_scenario(..., llm_profile=...)` caller | builds a router and passes it with `role=CallRole.AGENT` (outside a sim) [R2-N-e] |
| `src/maxim/runtime/llm_server.py` (`set_active_spawner`, `active_spawner_digest`) | the "digest started at spawn" flag (R2-DSF2) |
| `scripts/_evidence_records.py::judge_b0_fields` | schema 2: the literal, as today; schema ≥ 3: `judge_b0b_attribution`, which recomputes every refusal computable from the record (§3) over `llm_calls[*]`, `aut_agent_id`, `session_index`, the two serials; closed value and reason sets; `established` only when its recomputation agrees. `B0_IDENTITY_SOURCES` gains `local_file_late` (SHA-256 checked like `local_file`) |
| `scripts/o19_verdict.py::b0_problems` | the same schema-keyed restatement (C4''), `B0_IDENTITY_SOURCES` with `local_file_late`; committed 63b/63c records are schema 2, so their re-judged verdicts are unchanged (`o19_difference` None) |
| `scripts/_provenance.py::_EVIDENCE_PROVENANCE` | add `aut_agent_id`, `aut_model_attribution_reasons` (`llm_calls` already carries `identities`) |
| `scripts/o19_rerun.py::_mock_b0_fields` | schema 3 with matching `identities`, so the mock's shape matches the writer (B0's rule for mocks) |
| `tests/unit/test_o19_rerun.py::test_c4_double_prime_restates_the_gate_functions_it_was_pinned_against` | new source hash, re-read against the new gate |
| `tests/unit/test_baseline_floors_b0.py`, `tests/unit/test_request_identity_composed_1227.py` | §7 |
| `tests/fixtures/orchestrator_characterization_golden_v1.json` | fixture-only `--regen` commit naming the changed arms (e6's terms, 1227 §5) |
| Docs: `baseline_floors_b0.md` (table row, gate list, As built), `docs/agents/simulation-experiments.md` (the B0 invariant's "Every record stamps..." sentence), `baseline_floors.md` §Stages B0 | in the same PR; plus one `changelog.d/` fragment (`changed`) |

**The consumer that REQUIRES `established`** [R1-SF4]: a record alone moves nothing, so B0b names its reader. PR 1b
adds a verdict / prereg field `requires_aut_attribution: {"identity": <sha256 or attested id>, "identity_source":
...}`, judged in `scripts/_evidence_records.py::judge_verdict`: every sim the verdict cites must stamp `established`
(recomputed, §3), and the AUT serial's single distinct model (AT2) must equal the claimed one. B4's prereg uses it
(OB4): PR 1b carries B4's prereg amendment adding the field, and mechanization-backlog row
[M104](outstanding.md) (refuse an AUT-model claim that does not set the field) makes it enforced rather than
attended [R2-N-d]. It is its own PR because it touches the pass-table and prereg formats; it lands before any run that cites
B0b.

## 6. OB4, the leader's report of the served model: inside B0b or after (AT1)

B4's OB4 (wait, the strict option) needs the leader to attest the served model (file SHA-256, n_ctx, KV type) into
each sim's provenance. Today no leader endpoint reports it: `/v1/debug/version` gives the proxy's disk HEAD,
`/v1/models` an alias, `/v1/debug/status` a VRAM projection with the running n_ctx
(`leader_proxy._handle_debug_status`). OB4 is a new leader surface (an endpoint, `_MaximPeerBackend` probes, a
`leader_attested` identity source the gate accepts, its own lie table: the leader is operator-run, a model can
switch between probe and call, the proxy is not the upstream), so it is a gate input with its own approach note.

Trade-off. Inside B0b: one review, one schema bump, but roughly double the diff, a `leader_proxy.py` edit that
collides with the in-flight #1762 proxy admission work, and a claim that also waits on every leader running the new
version. After B0b: B0b lands on its own scope now (local runs, where the closed `local_file` join applies, can
claim at once), OB4 follows with its own note and bumps the schema to 4; until it lands a peer-path or cloud AUT
cannot be `established`, and the record says so instead of over-claiming.

## 7. Guards (each proven by deletion) and PR slicing

| Guard | Deletion probe (must turn red) |
|---|---|
| G1 `test_baseline_floors_b0b.py`: one test per refusal reason on hand-built snapshots, plus a clean `established` case | delete each clause of the verdict function in turn |
| G2 gate: a schema-3 record stamped `established` with an `unattributed` call on the narrator's serial fails `judge_b0_fields`; one with no `identities` fails; a schema-2 record with anything but the literal fails | make `judge_b0b_attribution` accept the stamped value |
| G3 parity: writer verdict, `judge_b0b_attribution` and `b0_problems` agree on a perturbation corpus (the C4'' pattern) that varies each recomputed refusal in turn (each I7 clause, the sum balance, an attested / late / unhashed AUT entry, two distinct models, `session_index` 1 and `None`) [R2-DSF3]; the writer's finish set agrees with `FINISH_OK` / `finish_ok` | drop one clause from `b0_problems` only; drop the AT1, AT2 or AT6 check from `judge_b0b_attribution` only; add a value to one finish set only |
| G4 committed evidence: 63b/63c records re-judge identically with the new `o19_verdict.py`; at OB4's bump, a schema-3 record still judges as 3 | key the literal check on "any schema" instead of schema 2 |
| G5 composed (extends `test_request_identity_composed_1227.py`): the dual arms' reports stamp `established`; an arm that hands the AUT's `EntityDesigner` `llm_router` stamps `aut_role_off_aut_router`; a single-model arm stamps `shared_router` | hand the designer `llm_router` with the reason check removed |
| G6 the AUT serial comes from `aut_router`: a run whose AUT worker holds another router stamps `aut_worker_router_mismatch`; the stamped serial is `aut_router.call_serial` | read the serial from `aut_worker.router` again |
| G7 bypass reachability: no class reaching `LLMAgent` / `ChatLLMAgent` is instantiated on the sim path; `GenerateScenarioTool` takes a router and role | in a scratch copy, instantiate a bypassing tool in the narrator's or the AUT's registry |
| G8 closed site table, mechanical coverage (static AST, read-only over `orchestrator.py`, `tools.py`; §3) [R2-DSF1, R3-SF1, R4-SF1]: every call passing `llm_router`, `aut_router` or `self._llm_router` is a row or an enumerated allowlist entry (per call site, with a reason; an allowlisted callee in the two files has its body scanned too; a callee in any other module is a row with its bound role pinned, plus a test in its own module pinning that binding); every rebinding of those names outside a call's arguments is enumerated [R4-N1, R5-N1]; `SimTail` is a per-field row (NARRATOR roundup consumer, NO ROLE otherwise) [R5-N2]; every NO ROLE class has no `self._llm` load beyond its assignment [R4-N2] | in a scratch copy: (1) the consistent swap at `_aut_entity_designer`, `EntityDesigner(llm_router=llm_router, role=CallRole.NARRATOR)`; (2) an unlisted class receiving `llm_router` with `role=CallRole.NARRATOR`; (3) an unlisted class receiving `aut_router`; (4) a new forwarding call to a helper outside the two files; (5) `r = aut_router` then `Foo(llm=r)`; (6) a `self._llm.generate(...)` added to `CheckCompletionTool` |
| G9 persisted serials: every serial with window activity is in `llm_calls` (and, if adopted, the persisted serials sum to `window_started_total`) | filter `llm_calls` to role serials only |
| G10 `local_file` holes: a llama file changed between load and report → `local_file_unhashed`; an owned-server entry whose `served_id` does not match the spawner → not `local_file`; a digest started after spawn (`set_active_spawner`'s flag false) → `local_file_late`, B0-valid, attribution `aut_identity_late`; a server spawned by an earlier sim in the same process → `local_file`; two differing load digests for one path → refused | remove each check in turn |

**Slicing.**
- **PR 1, B0b (this note):** writer, verdict, the `local_file` checks, gate, restatement, projection, mock,
  `GenerateScenarioTool` routing, golden regen, docs, G1–G10. About 260–340 `src/` lines, 150–220 `scripts/`
  lines, 450–600 test lines. One PR because the defect lives in the composition of writer and gate (D43/#590).
- **PR 1b, the consumer** (`requires_aut_attribution` in `judge_verdict` and the prereg format, plus B4's prereg
  amendment, §5; M104 tracks refusing its absence). About 80–150
  `scripts/` lines. Lands before any run cites B0b.
- **PR 2, OB4 (under AT1 (a)):** its own approach note and adversarial pass, then the leader endpoint, probe and
  `leader_attested` source, schema 3 → 4 with the gate's explicit dispatch. About 300–450 `src/` lines. Starts after
  #1762's proxy admission lands (`fenced:` ask to that line first).
- None touches `orchestrator.py`; G8 only reads it. The `report.py` / `serving_provenance.py` / `sim_teardown.py`
  functions are all under 200 lines, so rule T does not bite.

## 8. Owner decisions (asked together; strict option first)

**All six decided by the owner on 2026-12-05: option (a), the strict option, on AT1–AT6.** The alternatives stay
listed below for the record.

- **AT1, where OB4's leader report goes, and what B0b stamps without it.**
  - **OWNER DECISION 2026-12-05: (a).**
  - (a) A following PR. Until it lands, B0b stamps `established` only when every entry on the AUT serial is
    `local_file`, and only with the three `local_file` holes closed in PR 1 (digest at load, `served_id` matched to
    the spawner, a late-started digest stamped `local_file_late`, refused as `aut_identity_late`); any other identity stamps `not_established` with
    `aut_identity_attested`. A cloud AUT (`provider_name`) can therefore never be `established`. *Recommended
    (strict).* Cost: peer-path and cloud runs claim nothing until OB4 lands, and PR 1 grows by the three checks.
  - (b) Inside B0b. Cost: about double the diff, a `leader_proxy.py` edit colliding with #1762's fence, and every
    claim waits on leaders running the new version.
  - (c) A following PR, with `server_reported` counted as `established`. Cost: fails open at every reader that does
    not apply the weak-evidence rule (M46's parity check). Not recommended.
- **AT2, more than one model on the AUT's serial** (fallback provider, tier downgrade), distinct on (identity,
  - **OWNER DECISION 2026-12-05: (a).**
  identity_source, model, served_id), never on temperature or seed.
  - (a) Refuse: `multiple_aut_identities`. *Recommended (strict).* Cost: a run that fell back even once claims
    nothing.
  - (b) `established`, listing every model. Cost: every consumer must check for one model itself.
- **AT3, who decides the verdict.**
  - **OWNER DECISION 2026-12-05: (a).**
  - (a) The writer stamps it AND the gate (`judge_b0b_attribution`) recomputes every refusal computable from the
    record (I7, AT1, AT2, AT6, the balance) independently, failing any `established` it cannot reproduce (refined by
    R2-DSF3 within (a)). The gate still trusts the writer for which serials are persisted,
    `aut_router_serial`, the worker/router match and the counts; G6 and G9 (and optionally `window_started_total`)
    guard those. *Recommended (strict).* Cost: two restatements of the rule to keep in parity (G3).
  - (b) The gate only (the record carries identities, no verdict). Cost: readers outside the gate get no verdict.
  - (c) The writer only. Cost: the gate takes the writer's word.
- **AT4, how much of `identities` is persisted.**
  - **OWNER DECISION 2026-12-05: (a).**
  - (a) Every (role, agent_id) key in the window, so the gate can recompute every clause, with the AUT's id and the
    code-constant reserved ids verbatim and every other id as `stable_hash_64_signed` salted with a per-record nonce
    stored in the record (refined by R2-N-c within (a)). *Recommended (strict).* Cost:
    a hashed id is not readable when debugging a refusal (the sim JSONL still has the names), and with a per-record
    salt the same NPC cannot be linked across committed records (nothing reads NPC ids across records today).
  - (b) Writer-aggregated (AUT id vs other, per role). Cost: the gate must trust the aggregation, which AT3 (a)
    rules out.
- **AT5, a run whose `finish_reason` is not citable** (stopped, yielded, failed; the gate's `FINISH_OK` set).
  - **OWNER DECISION 2026-12-05: (a).**
  - (a) Always `not_established` with `not_citable_finish`, keyed on `finish_reason` (not the report `deadline`),
    with a parity test against the gate's set. *Recommended (strict).* Cost: one restated constant in `src/`.
  - (b) Judge it like any run and let the gate refuse the record. Cost: a non-gate reader can see `established` on
    a typed abort.
- **AT6, prior state** (a resumed or adopted AUT, `session_index` other than 0, a reused component registry).
  - **OWNER DECISION 2026-12-05: (a).**
  - (a) Refuse with `prior_state` unless `session_index == 0`. *Recommended (strict).* Cost: carry-over runs (B4's
    resumed arms, T1-16) cannot claim the AUT's model from the resumed session's record and must cite the fresh
    session's record for it.
  - (b) List prior state under "Still not established" and require each consumer to check `session_index` itself.
    Cost: a consumer that forgets reads a carried agent as the bare model.

## Review record

**CONVERGED 2026-12-05 after five rounds** (round 5 returned NITs only, so no further round is owed).

**Round 1 (adversarial design pass, 2026-12-05): 7 SHOULD-FIX, 8 NIT, 1 correction, plus AT2's key. All folded in v2.**
- Correction: the primitives live in `src/maxim/utils/call_identity.py` (§1, §3).
- [R1-SF1] a router and role mis-wired together stamps `established` (clause 4 never fires under
  `_sim_orchestrator_scope`): G8 static pairing test; the `agent_id` row and clause 4 narrowed to threads that bind
  the AUT's id; §1's claim now says role-bound components, pinned by G8.
- [R1-SF2] `local_file` holes (report-time llama digest, URL-root-only join, pre-window spawner): three checks in
  PR 1, G10; AT1 (a) made conditional on them.
- [R1-SF3] aborted runs keyed on `finish_reason` against `FINISH_OK` with a parity test, reason
  `not_citable_finish` (AT5 reworded).
- [R1-SF4] the consumer that requires `established`: `requires_aut_attribution` in `judge_verdict`, PR 1b (§5).
- [R1-SF5] G7 asserts reachability; `GenerateScenarioTool` routed through a handed-in router in PR 1; out-of-process
  tool calls added to "Still not established"; `_warm_default_backend` named. Fold note: on 2f0eeca4 no `src/` site
  instantiates `GenerateScenarioTool` (`REGISTERED_TOOL_NAMES` is the universe of names, not a roster), so the path
  is dormant rather than live; the routing stays in PR 1 so registering the tool later cannot reopen it.
- [R1-SF6] prior state: AT6 and reason `prior_state`.
- [R1-SF7] AT3 (a) reworded to say what the gate still trusts; G6 and G9 writer guards; optional
  `window_started_total`.
- AT2: distinctness on (identity, identity_source, model, served_id).
- [R1-N1] `language_router_serial` from the router. [R1-N2] probes run on the workers' routers, stated.
  [R1-N3] AT4 (a) hashes non-reserved ids. [R1-N4] hand-edited records named as undefended (M1's class).
  [R1-N5] the gate's explicit schema dispatch at OB4's bump with a G4-style test. [R1-N6] a cloud AUT is never
  `established` under AT1 (a), said in AT1. [R1-N7] the cap is lifetime-per-serial; fresh sim routers and the
  `<other>` refusal make it fail closed. [R1-N8] `sim_sub_aut`'s legitimate (aut, other id) calls stated; the id is
  reserved.

**Round 2 (delta round on v2, 2026-12-05): converging, nothing DO-NOT-BUILD; 3 SHOULD-FIX, 5 NIT. All folded.** The
reviewer withdrew round 1's SF-5 "reachable" premise: `GenerateScenarioTool` is dormant (no `src/` site instantiates
it), as v2's fold note said; the routing fix stays in PR 1.
- [R2-DSF1] v2's G8 missed the consistent narrator pair at the AUT site and failed legitimate code (`SimTail`, the
  `_warm`/`_build`/`_aut_maxim_agent`/`_fear_gate` helpers, attribute reads): replaced by a closed site table (§3, G8),
  whose deletion probe is the consistent swap at `_aut_entity_designer`.
- [R2-DSF2] `local_file_late`: one definition (the "digest started at spawn" flag in `set_active_spawner`; a server
  spawned by an earlier sim in the same process is not late), B0-valid in `B0_IDENTITY_SOURCES` and `b0_problems`,
  its own attribution reason `aut_identity_late` (§3, §4, §5, G10, AT1).
- [R2-DSF3] the gate recomputes every record-computable refusal, not only I7: `judge_b0b_attribution` covers AT1,
  AT2, AT6 and the balance; `finish_ok` is already in `judge_sim_fields`; G3's corpus varies each (§3, §5, G3, AT3).
- [R2-N-a] only `True` from `_served_model_matches` joins, its alias branch excluded. [R2-N-b] load digests per
  backend instance; differing digests for one path refuse. [R2-N-c] AT4's hash salted with a per-record nonce, and
  the evidence wording made honest. [R2-N-d] mechanization-backlog row M104 added in `outstanding.md`, and B4's prereg
  amendment made part of PR 1b. [R2-N-e] `cli.py`'s `generate_scenario` caller added to §5 (`CallRole.AGENT`).

**Round 3 (delta round on the round-2 folds, 2026-12-05): converging; 1 SHOULD-FIX, 2 NIT, 1 cost line. All folded.**
- [R3-SF1] G8's coverage made mechanical: every call passing `llm_router`, `aut_router` or `self._llm_router` as a
  direct argument is a row or allowlisted (allowlist extended with the narrator-side forwarding helpers); a new
  deletion probe, an unlisted class receiving `llm_router` with `role=CallRole.NARRATOR` (§3, G8).
- [R3-N-f] the row schema's third value, NO ROLE ("LLM held, not called"), for `CheckCompletionTool` and
  `AnalyzeResultsTool` (checked: neither reads `self._llm`); fail-closed.
- [R3-N-g] the nonce comes from `secrets`; it and the hashed ids are excluded from the orchestrator golden and any
  byte-identical rerun comparison (§5).
- AT4 (a)'s cost line: the same NPC cannot be linked across committed records.

**Round 4 (delta round on the round-3 folds, 2026-12-05): 1 SHOULD-FIX, 2 NIT. All folded.**
- [R4-SF1] the open-ended "any other narrator-side helper" allowlist clause dropped; the allowlist is an enumerated
  per-call-site table with reasons, under two rules (a callee in the two scanned files has its body scanned; a callee
  elsewhere is a row with its bound role pinned and a pinning test in its own module), folded verbatim (§3, G8).
- [R4-N1] any assignment or keyword rebinding `llm_router`, `aut_router` or `self._llm_router` fails G8 unless
  enumerated.
- [R4-N2] NO ROLE asserted mechanically: no `self._llm` load beyond the assignment.

**Round 5 (delta round on the round-4 folds, 2026-12-05): NITs only; CONVERGED.**
- [R5-N1] R4-N1's rebinding rule limited to name rebindings outside a call's argument list (`Assign`, `AnnAssign`,
  `NamedExpr`, tuple unpacking, `for` and `with ... as` targets); keyword arguments stay under the row/allowlist rule.
- [R5-N2] `SimTail` split by field: `aut_router` NO ROLE; `llm_router` NARRATOR via `run_roundup` →
  `analyze_simulation` (`role_scope(CallRole.NARRATOR)`, `sim_orchestrator`), with pins on that scope, on the roundup
  running after `save_run_report`'s end snapshot, and on exactly two `SimTail` router consumers.
