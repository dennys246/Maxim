# Baseline floors B0b: attributing calls to the agent under test (approach note)

> **Approach note v1, 2026-12-05 (gates lane).** For [baseline_floors_b0.md](baseline_floors_b0.md) §B0b, after
> [#1227](https://github.com/dennys246/Maxim/issues/1227) (PR #1878, merged 9735e098) and #1228 (fixed by #1777).
> B0b writes into an evidence gate's inputs, so it gets an adversarial design pass on this note before any code
> (CLAUDE.md "Faster without lowering the bar" (1)). No code until §8 is answered. Every code claim was checked
> against `origin/main` at bafb8e46. It does not change any #1227 decision: the attribution rule is decision
> **I7** ([request_identity_1227_approach.md](request_identity_1227_approach.md) §3.7), restated in §4, not
> re-decided. The owner decisions here are named **AT1–AT5** so they do not collide with B0's A–D, #1227's I1–I10
> or B4's OB1–OB7.

## 1. Problem, and what B0b lets a reader establish

Every sim record stamps `aut_model_attribution: "not_established"`
(`simulation/serving_provenance.py::serving_provenance`, both returns), and the evidence gate requires that literal
(`scripts/_evidence_records.py::judge_b0_fields`; restated in `scripts/o19_verdict.py::b0_problems`). So no
comparison can claim which model the AUT ran on: M46's model parity, B4's arms (OB4) and the T1-16 63d attribution
re-run all wait on it.

#1227 gave every counted dispatch a (role, agent_id) next to its router serial
(`models/language/call_accounting.py::record_start` / `record_outcome`, key `identities`), and stamps the AUT's id
once (`simulation/orchestrator.py::_stamp_aut_agent_id` → `provenance.aut_agent_id`). It left three things to B0b
(1227 note §7a): the claim verdict, the colliding-id stamp, and persisting `identities` into `report.json`
(today `serving_provenance` copies only `entries` and `counts`).

**After B0b a record can establish:** inside the sim's window, every dispatch that AUT cognition made through the
router was served by the AUT's own router object, and nothing else was, so the served set on that serial
(`llm_calls[<aut serial>].entries`, with B0's joined identity) is the AUT's served set.

**Still not established:**
- calls that bypass the router (§3, last rows) or never start (refused before `_complete_text_locked`);
- what model a `server_reported` or `provider_name` identity really is. The peer path records an alias, which is
  attested, not established (B4 wiring D2). That is OB4's leader report, placed by AT1;
- sampling beyond temperature and seed (B0's list), and whether a sub-sim ran the arm its row claims
  (`arm_effective`, M46 / B4);
- any claim from a stopped run (a typed abort, D22) or across two sim processes sharing one server (B0's
  `concurrent_sims` covers one process).

## 2. Front gate: why existing infrastructure suffices

No new mechanism. The accumulator already counts per (serial, role, agent_id), strongly held, with the same
snapshot/delta/balance machinery B0 uses (`call_accounting.delta` already deltas `identities`, refuses a vanished
or shrinking key and drops zero-delta ones). `serving_provenance` already computes the window and the per-serial
records. B0b adds: (1) the identities in the persisted record, (2) one pure verdict function beside
`serving_provenance`, (3) the gate's independent restatement. What existing infrastructure cannot do, and B0b
does not attempt: see a router bypass, and attest a remote model file (AT1).

## 3. Every input the attribution consults, how it could lie, and the defence

| Input | How it could lie | Defence |
|---|---|---|
| **Call accounting rows** (`snapshot()` at window open, at report) | Calls from an earlier sim, a pre-sim call, a router collected before report, a dispatch in flight across a snapshot | B0's rules, unchanged: start-to-report delta, strong refs, registration at construction, balance in the window and at both snapshots (`window_problems`). An incomplete window refuses the claim (`window_incomplete`) |
| **The identity counts** (`identities`, per serial) | Fewer identity counts than router counts (a dispatch counted with `identity=None`, a future path that skips it), so a hole hides a call | `router._complete_text_locked` always passes `current_identity()` today; the verdict AND the gate also require, per serial and per outcome, that the identities sum to the serial's `counts` (`identity_counts_unbalanced`) |
| **Role tags** (`call_identity.claim_call_role` → `dispatch_role`) | A missed site, a broad scope, a wrapped helper calling twice, a wrong literal, an inherited token | #1227's own guards (one router call per `role_scope`, the by-reference token, `scripts/lint_request_identity.py`, the composed gate). Every miss counts `unattributed`, which refuses on any serial (I7) |
| **`agent_id`** (`call_identity.bound_agent_id`) | A swapped LLMWorker flips role and serial together; an unbound hop | I7's cross-check: the AUT's id with any non-`aut` role refuses. An unbound call keeps its component role, so the verdict does not change (1227 §3.7) |
| **The `<other>` bucket** (`call_accounting.OTHER_AGENT_ID`, past `MAX_AGENT_IDS_PER_SERIAL`) | Capped ids are merged, so the cross-check cannot see them | The AUT id is reserved (`reserve_agent_id`), so it never caps; any `<other>` delta in the window refuses anyway (`capped_agent_ids`; 1227 §7 pass 4/5 NITs) |
| **The AUT's id** (`provenance.aut_agent_id`) | Missing (a path that never stamps it); colliding with `sim_orchestrator`, `unattributed`, `<other>` or an NPC id; a second source | One source (the variable bound at the loop seam, 1227 pass 4 SF-1). Missing → `no_aut_agent_id`; a reserved id → `colliding_aut_agent_id`; an NPC id collision makes NPC calls carry the AUT id with role `npc`, which the cross-check refuses. The non-vacuous key (§4) proves the loop carried this id |
| **The AUT router's identity** (`aut_router_serial`) | Today it is read from `aut_worker.router` (`serving_provenance`), the worker, not the router the AUT's components hold; a swapped worker would name the narrator's serial as the AUT's | B0b reads the serial from `aut_router` itself (`SimTail.aut_router`, the object #1228 hands every AUT slot), passed as a new required keyword to `run_provenance` / `serving_provenance`; `aut_worker.router is not aut_router` refuses (`aut_worker_router_mismatch`, writer-only) |
| **Router serials** (`call_serial`) | Two roles on one object; a serial reused | Serials are process-unique (`register_router`), so serial inequality is object inequality. `aut_router_serial == language_router_serial` refuses (`shared_router`; a run without `--aut-model` shares, `orchestrator._build_aut_router`). `aut_router_serial` `None` refuses (`no_aut_router`) |
| **Served-call entries** on the AUT serial | Fallback providers, tier downgrades or placement tails on one router put more than one model there | Every entry is listed with its identity; more than one distinct (identity, identity_source) is AT2 |
| **Identity strength** (`identity_source`) | `server_reported` is an operator alias; `provider_name` a model string | The weak-evidence rule: attested identity is never the sole evidence for a status change. AT1 decides how the record says so |
| **Leader-reported data** (`leader_disk_heads`, `/v1/models` served id) | Proxy HEAD, not code identity; an alias | Not consulted by the attribution. The served id feeds only `server_reported` identity (above) and `model_changed_during_run` |
| **Env and config** (`MAXIM_LLM_PROFILE`, `llm.json` tiers, `--aut-model`) | The profile name says one model, the server serves another (#1538) | The attribution reads no profile name, env var or config value: serials, roles, ids and served entries only. Tier downgrades show up as entries (AT2). No new env var, so no conftest scrub |
| **Window state** (`concurrent_sims`, `model_changed_during_run`, `serving_captured`, a report `deadline`) | A shared accumulator; a model swap; a stopped sim's skipped probes | Each refuses the claim (`concurrent_sims`, `model_changed`, `serving_not_captured`, `stopped_run`), so a non-gate reader never sees `established` on a record B0 itself would refuse |
| **The report schema** (`provenance_schema`) | A record or projection claims 3 but drops `identities`; an old writer stamps a new value | The gate takes the schema from the executed commit (`provenance_schema_in`), never the record; at 3 it requires `identities` on every serial and `aut_agent_id` (§5) |
| **The gate's anchor logic** (`provenance_schema_anchor`) | A later commit sets `PROVENANCE_SCHEMA = 2` again | The anchor (value 2) permits it, but a schema-2 record must carry the literal `not_established`, so a downgrade can only lose the claim (fail-closed). No second anchor is needed |
| **The stamped verdict** itself | A writer bug stamps `established` | The gate never trusts it: it recomputes I7 from the persisted identities with its own code (AT3) and fails a record whose `established` it cannot reproduce |
| **Router bypasses** (`agents/llm_agent.py`'s two `backend.complete` calls: `simulation_generator.py`'s `LLMAgent`, ExecAgent's `BUILD_OWN` `ChatLLMAgent`) | AUT cognition through a bypass has no serial, so it is invisible to every check above, the composed gate's recording backends included | Known-cause and small, so in this PR (Filing is not fixing): a test pins the bypass sites to exactly those two, and that the sim AUT's ExecAgent is never `BUILD_OWN` (`orchestrator._aut_maxim_agent` hands it `aut_router`) |

## 4. The attribution rule (decision I7, pinned; restated, not changed)

Inside the B0b window (from `report.capture_start_provenance` to B0's end snapshot), a record may claim the AUT's
model only when **all** of these hold (1227 note §3.7):

1. no call with **role** `unattributed` on ANY serial (never keyed on `agent_id == "unattributed"`);
2. on the AUT's serial every call has role `aut`;
3. no `aut` call on any other serial;
4. no call whose `agent_id` is the AUT's carries a role other than `aut`;
5. not vacuous: `aut_router is not llm_router` (here: distinct serials), and at least one dispatch at exactly
   (AUT serial, `aut`, stamped AUT id) with `success > 0` (its `ServedCall` exists because the serial's entries sum
   to its successes, B0's check);
6. the AUT id does not collide (reserved ids), and no `<other>` bucket moved in the window.

B0b adds only window preconditions that B0 already refuses records for (window complete, no concurrent sims, no
model change, captured, not stopped), the identity-sum balance (§3 row 2), the worker/router match (§3), and AT2.

**Outcomes, typed, never a silent `established`.** `aut_model_attribution` takes a closed set of values (AT1 sets
the middle one), and `aut_model_attribution_reasons` lists EVERY refusal found, from a closed enum
(`serving_provenance.AttributionRefusal`): `serving_not_captured`, `window_incomplete`, `concurrent_sims`,
`model_changed`, `stopped_run`, `no_aut_router`, `shared_router`, `aut_worker_router_mismatch`,
`no_aut_agent_id`, `colliding_aut_agent_id`, `unattributed_call`, `non_aut_role_on_aut_router`,
`aut_role_off_aut_router`, `aut_agent_id_non_aut_role`, `capped_agent_ids`, `identity_counts_unbalanced`,
`no_completed_aut_dispatch`, `multiple_aut_identities` (AT2), `aut_identity_attested` (AT1). The list is empty
exactly when the value is `established`. The verdict function is pure (snapshot data in, verdict out), so every
reason is unit-testable without a sim. `not_established` keeps its old spelling, so a pre-B0b reader still reads
"no claim".

## 5. Record shape, schema bump, and every consumer in the same PR

**Schema 2 → 3** (`report.py::PROVENANCE_SCHEMA = 3`, still a plain top-level int). Forced, not a choice: a schema-2
gate requires the literal, and schema 3 is what lets the gate require the new keys from the code that ran.

New or changed `provenance` keys (all inside the existing `report.json`, which already carries `_format_version`;
additive per `public_format_freeze.md`):
- `llm_calls[<serial>].identities`: `[{"role", "agent_id", "counts": {started, success, exhausted, budget_reject,
  raised}}]`, sorted by (role, agent_id), from the window delta (AT4 decides full ids vs aggregation);
- `aut_router_serial`: now from `aut_router.call_serial` (§3), same key;
- `aut_model_attribution`: the closed set (§4), and `aut_model_attribution_reasons`: list of enum values;
- `aut_agent_id`: unchanged (written by #1227), now projected.

No duplicate "served model of the AUT" field: readers take `llm_calls[str(aut_router_serial)].entries`, so two
fields can never disagree.

**Consumers (grep `aut_model_attribution|llm_calls|provenance_schema|PROVENANCE_SCHEMA|_router_serial` over `src/`
and `scripts/`, plus tests and fixtures), all in the one PR:**

| Site | Change |
|---|---|
| `src/maxim/simulation/serving_provenance.py::serving_provenance` | persist `identities`; take `aut_router=`; call the verdict; both returns (the uncaptured one stamps `serving_not_captured`) |
| `src/maxim/simulation/report.py` (`PROVENANCE_SCHEMA`, `run_provenance`) | 3; required keyword-only `aut_router=` forwarded (a forgotten one is a `TypeError`, not a silent worker-derived serial) |
| `src/maxim/simulation/sim_teardown.py::_sim_provenance` and both callers (`save_run_report`, the stopped tail) | pass `tail.aut_router` / the local `aut_router`; no `orchestrator.py` edit (outside e6's fence) |
| `scripts/_evidence_records.py::judge_b0_fields` | schema 2: the literal, as today; schema ≥ 3: the gate's own I7 recomputation (`judge_b0b_attribution`) over `llm_calls[*].identities`, `aut_agent_id`, the two serials; closed value and reason sets; `established` only when its recomputation agrees |
| `scripts/o19_verdict.py::b0_problems` | the same schema-keyed restatement (C4''); committed 63b/63c records are schema 2, so their re-judged verdicts are unchanged (`o19_difference` None) |
| `scripts/_provenance.py::_EVIDENCE_PROVENANCE` | add `aut_agent_id`, `aut_model_attribution_reasons` (`llm_calls` already carries `identities`) |
| `scripts/o19_rerun.py::_mock_b0_fields` | schema 3 with matching `identities`, so the mock's shape matches the writer (B0's rule for mocks) |
| `tests/unit/test_o19_rerun.py::test_c4_double_prime_restates_the_gate_functions_it_was_pinned_against` | new source hash, re-read against the new gate |
| `tests/unit/test_baseline_floors_b0.py`, `tests/unit/test_request_identity_composed_1227.py` | §7 |
| `tests/fixtures/orchestrator_characterization_golden_v1.json` | fixture-only `--regen` commit naming the changed arms (e6's terms, 1227 §5) |
| Docs: `baseline_floors_b0.md` (table row, gate list, As built), `docs/agents/simulation-experiments.md` (the B0 invariant's "Every record stamps..." sentence), `baseline_floors.md` §Stages B0 | in the same PR; plus one `changelog.d/` fragment (`changed`) |

## 6. OB4, the leader's report of the served model: inside B0b or after (AT1)

B4's OB4 (wait, the strict option) needs the leader to attest the served model (file SHA-256, n_ctx, KV type) into
each sim's provenance. Today no leader endpoint reports it: `/v1/debug/version` gives the proxy's disk HEAD,
`/v1/models` an alias, `/v1/debug/status` a VRAM projection with the running n_ctx
(`leader_proxy._handle_debug_status`). OB4 is a new leader surface (an endpoint, `_MaximPeerBackend` probes, a
`leader_attested` identity source the gate accepts, its own lie table: the leader is operator-run, a model can
switch between probe and call, the proxy is not the upstream), so it is a gate input with its own approach note.

Trade-off. Inside B0b: one review, one schema bump, but roughly double the diff, a `leader_proxy.py` edit that
collides with the in-flight #1762 proxy admission work, and a claim that also waits on every leader running the new
version. After B0b: B0b lands on its own scope now (local runs, where the owned spawner gives `local_file`, can
claim at once), OB4 follows with its own note and bumps the schema again; the cost is that until it lands a
peer-path AUT cannot be `established`, and the record must say so instead of over-claiming.

## 7. Guards (each proven by deletion) and PR slicing

| Guard | Deletion probe (must turn red) |
|---|---|
| G1 `test_baseline_floors_b0b.py`: one test per refusal reason on hand-built snapshots, plus a clean `established` case | delete each clause of the verdict function in turn |
| G2 gate: a schema-3 record stamped `established` with an `unattributed` call on the narrator's serial fails `judge_b0_fields`; one with no `identities` fails; a schema-2 record with anything but the literal fails | make `judge_b0b_attribution` accept the stamped value |
| G3 parity: writer verdict, `judge_b0_fields` and `b0_problems` agree on a perturbation corpus (the C4'' pattern) | drop one clause from `b0_problems` only |
| G4 committed evidence: 63b/63c records re-judge identically with the new `o19_verdict.py` | key the literal check on "any schema" instead of schema 2 |
| G5 composed (extends `test_request_identity_composed_1227.py`): the dual arms' reports stamp `established`; an arm that hands the AUT's `EntityDesigner` `llm_router` stamps `aut_role_off_aut_router`; a single-model arm stamps `shared_router` | hand the designer `llm_router` with the reason check removed |
| G6 the AUT serial comes from `aut_router`: a run whose AUT worker holds another router stamps `aut_worker_router_mismatch` | read the serial from `aut_worker.router` again |
| G7 bypasses: `backend.complete` call sites outside `models/language/` are exactly `agents/llm_agent.py`'s two; the sim AUT's ExecAgent is not `BUILD_OWN` | add a third call site in a scratch copy |

**Slicing.**
- **PR 1, B0b (this note):** writer, verdict, gate, restatement, projection, mock, golden regen, docs, guards.
  About 180–250 `src/` lines, 150–200 `scripts/` lines, 350–450 test lines. One PR because the defect lives in the
  composition of writer and gate (D43/#590): a writer that stamps `established` before the gate can judge it would
  be refused by every gate run, and a gate change alone has nothing to read.
- **PR 2, OB4 (under AT1 (a)):** its own approach note and adversarial pass, then the leader endpoint, probe and
  `leader_attested` source, schema 3 → 4. About 300–450 `src/` lines. Starts after #1762's proxy admission lands
  (`fenced:` ask to that line first).
- Neither touches `orchestrator.py`; `report.py` / `serving_provenance.py` / `sim_teardown.py` functions are all
  under 200 lines, so rule T does not bite.

## 8. Owner decisions (asked together; strict option first)

- **AT1, where OB4's leader report goes, and what B0b stamps without it.**
  - (a) A following PR. Until it lands, B0b stamps `established` only when every entry on the AUT serial is
    `local_file`; an attributed run with any attested identity stamps `not_established` with reason
    `aut_identity_attested` (the attribution held; the model did not). *Recommended (strict).* Nothing over-claims,
    B0b is not held by #1762's fence, and B4 still waits for OB4 as OB4 decided.
  - (b) Inside B0b: one PR, about double the size, colliding with #1762's `leader_proxy.py` work.
  - (c) A following PR, with B0b stamping `established` on `server_reported` identity and leaving the
    weak-evidence rule to catch it at a status change. Fails open at every reader that does not apply that rule
    (M46's parity check). Not recommended.
- **AT2, more than one model on the AUT's serial** (fallback provider, tier downgrade).
  - (a) Refuse: `multiple_aut_identities`. *Recommended (strict).* "The AUT's model" then always names one model.
  - (b) `established`, listing every entry; each consumer must check for one.
- **AT3, who decides the verdict.**
  - (a) The writer stamps it AND the gate recomputes it with its own code from the persisted identities, failing
    any `established` it cannot reproduce. *Recommended (strict):* the gate never takes the writer's word, and
    non-gate readers still get a typed verdict.
  - (b) The gate only (the record carries identities, no verdict). Readers outside the gate get nothing.
  - (c) The writer only. The gate trusts its say-so.
- **AT4, how much of `identities` is persisted.**
  - (a) Every (role, agent_id) key in the window, NPC and adopted agent ids included, so the gate can recompute
    every clause. *Recommended (strict).* Cost: agent names (already in the sim JSONL) enter committed
    `report.json` evidence.
  - (b) Writer-aggregated (AUT id vs other, per role). Smaller, but the gate must trust the writer's
    aggregation, which AT3 (a) rules out.
- **AT5, a stopped run** (report `deadline` set, a typed abort). (a) Always `not_established` with `stopped_run`,
  whatever the counts show. *Recommended (strict).* (b) Judge it like any run; the gate refuses it anyway.

## Review record

None yet. An adversarial reviewer reads this note next; each pass and its folds are recorded here.
