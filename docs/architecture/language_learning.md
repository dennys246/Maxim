# Language Learning Architecture

**Status:** Living reference. Describes what exists and what the coding-agent line plans to build, marked per component.
**Last updated:** 2026-12-21 (owner decisions on licences, model sweep and machine roles; P0 recording proxy in review)
**Plan:** [coding_agent_learning.md](../plans/coding_agent_learning.md) (decisions CA1–CA12, phases P0–P6, rules M112(a)–(f))
**Maintenance contract:** update this doc **in the same PR** that adds, changes or removes any component listed in
§Components, changes a contract in §Contracts, or settles an open question in §Open design questions. Add a row to
§Evolution log in that PR. If the doc and the code disagree, the doc is wrong and must be fixed. The plan says what
the line intends; this doc says what is true, and keeps a dated history of how it got there.

## How to read this doc

Each component carries one marker:

- **[Present]**: the code exists on `main` today.
- **[In review]**: the code exists on a branch or open PR, not yet on `main`.
- **[Target]**: planned, with the phase that delivers it. Treat it as a specification, not a description.

Check every claim against `src/maxim/` and `scripts/` before acting on it.

Every mechanism in this line enters at the `[engineering]` tier. Nothing here is a behavioural claim, and no ledger
row moves on anything in this line until a pre-registered experiment earns it (plan, CA1).

How served models *behave* on Maxim's prompts is recorded separately, in
[../behaviors/language_model_behaviors.md](../behaviors/language_model_behaviors.md).

## Purpose

Maxim has two relationships to a language model:

1. **The default path: a frozen LLM.** Maxim's thesis is that a persisted, non-parametric reward substrate steers a
   **frozen** LLM (plan, CA1). Nothing in `src/maxim/` trains or updates model weights. Learning lives in the
   substrate (NAc, Hippocampus, ATL, EC and the rest), and the model's weights never change.
2. **The parallel fine-tune line.** The coding-agent line records Maxim's model calls, exports a training set from
   them, fine-tunes a base model (SFT, then RL with the NAc as a candidate critic), and serves the result as an
   **optional profile**. A tuned profile is stamped as tuned in every run record and is never the system under test
   in a ledger experiment unless that experiment's prereg names it as an arm (CA1).

This doc describes where the second path attaches to the first, and which contracts keep the two apart.

## The default path [Present]

The routing layers are documented in [llm_routing.md](llm_routing.md). In short: a caller names a function and a
`RequestContext`; `FunctionRouter`, `LaneBackendManager` and `LLMRouter` pick a tier, a backend and a provider; a
backend makes the HTTP call through `utils/http.py`.

The fine-tune line uses the `openai_compatible` provider type (`models/language/cloud_dispatch.py::OPENAI_TYPES`),
served by `models/language/openai_backend.py::_OpenAIBackend`. With `allow_local_endpoints` on the provider entry,
`utils/net.py::validate_base_url` accepts plain `http://` to a private-network address. This is the seam where the
recording proxy is inserted: a provider entry's `base_url` points at the proxy instead of the model server. Nothing above
the backend changes.

Every `_OpenAIBackend` call sends an `X-Maxim-Request-Id` header (`models/language/mesh_trace.py::REQUEST_ID_HEADER`).
On `main` today the non-streamed path sends it; the P0 branch adds it to the streamed path.

## Data flow

```
Maxim call (agent loop, harness episode)
  │  FunctionRouter → LaneBackendManager → LLMRouter → _OpenAIBackend   [Present]
  ▼
Recording proxy (scripts/recording_proxy.py)                           [In review: P0]
  │  forwards the body byte for byte (allowlisted headers) to the model server,
  │  keeps one JSON record per exchange in its store
  ▼
Model server (llama-server, mlx_lm.server or LM Studio)                 [operator-run, outside the repo]

Proxy store ──► Exporter ──► Training set + manifest                   [Target: P3]
                  │  refuses held-out, narrated, imagined, apparatus,
                  │  harm-labelled, cloud-authored, non-agent-role and
                  │  unattributable turns, and any record whose
                  │  run has no passing sidecar (M112(a), (f))
                  ▼
               Trainer (LoRA/QLoRA SFT; later RL)                       [Target: P3 SFT, P4b RL]
                  │  reward for RL = prediction error R − V (CA5),
                  │  V from the NAc critic view or a baseline arm
                  ▼
               Adapter / merged GGUF + manifest                         [Target: P3]
                  ▼
               Served as an optional, stamped profile                   [Target: P3]
                  └─► back to the top: Maxim calls the tuned profile like any openai_compatible model
```

The task harness [Target: P2] drives episodes through this loop inside one throwaway container per episode, with
egress allowed only to the model server's address (through the recording proxy).

## Components

| Component | Marker | Where | What it does |
|---|---|---|---|
| Routing layers, `openai_compatible` backend | **[Present]** | `models/language/`, `utils/http.py` | Unchanged by this line. See [llm_routing.md](llm_routing.md) |
| NAc (reward learning) | **[Present]** | `decisions/nac.py`, `decisions/causal_link.py` | Per-link value learning with the Rescorla-Wagner delta rule (`causal_link.py::CausalLink.update_prediction_rw`: ΔV = α(R − V)). Not TD: no bootstrapping, no discount, no value chaining (module docstring of `decisions/nac.py`). `CausalLink.last_rpe` stores the magnitude \|R − V\|. Not yet usable as a critic (see NAc critic view) |
| Per-invocation RPE carrier | **[Present]** | `tools/base.py::ToolOutput.rpe` (#847) | The seam a signed prediction error would travel (plan P4a (ii)) |
| Call role | **[Present]**, in process only | `utils/call_identity.py::CallRole` (#1227) | Names whose cognition made a call: `aut`, `narrator`, `npc`, `agent`, `unattributed`. Not sent on the wire (see §Open design questions) |
| Recording proxy | **[In review: P0]**, branch `feat/p0-recording-proxy` (PR number added when it opens) | `scripts/recording_proxy.py` | OpenAI-compatible pass-through that keeps every POST exchange as a JSON record. Contract in §Recording proxy store |
| Task harness | **[Target: P2]** | `scripts/` | Its own world (CA7): Maxim and the task repo in one container per episode; hidden-test grader; test-tamper zero-scoring; containment probe (M112(e)) |
| Exporter | **[Target: P3]** | `scripts/` | Reads the proxy store and harness metadata, writes a training set and its manifest; refuses the classes in M112(a) |
| In-process turn record | **[Target: after P4a's design pass]** | `src/` (llm-routing and runtime-tools briefs own it) | Joins a completion's `request_id` to the `invocation_id` of each tool call it produced and to that call's outcome; stamps the turn's `CallRole`, provenance kind, world, harm label and author |
| NAc critic view | **[Target: P4a]** | `scripts/` first, read-only | A projection over the NAc keyed on state, not action, with a signed prediction error and per-episode traces. Gate: its V must predict hidden-test outcomes better than the per-task group mean on held-out episodes, by a margin frozen beforehand |
| Trainer | **[Target: P3 SFT, P4b RL]** | `scripts/`, behind a new `pymaxim[train]` extra via `utils/optional_deps.py` | LoRA/QLoRA SFT; RL arms in P4b (GRPO, NAc critic, critic twin, random-reward control). Base tokenizer and chat template unchanged, no added special tokens |
| Adapter serving | **[Target: P3]** | operator-run model server + a profile | Weights as safetensors or GGUF only, never `.bin`/`.pt`, never `trust_remote_code`; merged and converted to GGUF for serving |

Nothing in this table except the routing layers, the NAc, `ToolOutput.rpe` and `CallRole` exists on `main` as of
2026-12-21.

## Recording proxy store [In review: P0]

Source of truth: the module docstring of `scripts/recording_proxy.py` on the P0 branch. Summary, to be re-checked
when P0 merges:

- **One file per exchange**, `<store>/<seq:08d>-<proxy_id>.json`, mode 0600 in a 0700 directory, written with
  `utils/atomic_io.py::atomic_write_json_at`, stamped `_format_version` with file type `recording_proxy_exchange`, and
  read back with `recording_proxy.py::load_exchange`, which refuses a file that is not a JSON object, carries
  another format version, or lacks `role` or `proxy_run_id`.
- **One store per proxy:** an exclusive `flock` on the store directory refuses a second proxy on a store in use; a
  filesystem where the lock cannot be taken (some network filesystems) refuses to start.
- **Request target:** only an origin-form path is forwarded; an absolute URL is refused with 400, and a refused POST
  is recorded with `error: bad_request_target`, so the proxy reaches only its pinned upstream.
- **Fields:** `proxy_run_id`, `role` (the proxy's required `--role`: `aut`, `agent` or `world`), `proxy_id`, `request_id` (the caller's `X-Maxim-Request-Id`, or null), `maxim_headers`
  (an allowlist of `X-Maxim-*` identity and routing headers), `received_at`, `upstream`, `method`, `path`,
  `request`, `stream`, `response` (or `assembled` for a stream), `stream_complete`, `error`, `latency_ms`,
  `url_scrubbed` (always true).
- **Only POSTs are recorded.** `GET /v1/models` passes through unrecorded.
- **Stats:** `GET /__proxy__/stats` reports the run's `proxy_run_id` and `role` (for the run sidecar, M112(f)) and `received`, `in_flight`, `recorded`, `record_failures`,
  `incomplete_streams`, `proxy_errors`. A harness waits for `in_flight == 0`, then trusts a run only if
  `recorded == received` and the other three counters are 0.
- **Upstream:** registered with a private address policy, so the proxy dials only a loopback or LAN address.
- **No auth of its own.** It binds 127.0.0.1 by default.
- **Secrets in bodies are kept.** `Authorization` is forwarded and never written, but a prompt or tool output that
  contains a key keeps it. Never commit or upload a store unredacted.

## Contracts

These must hold for every component, present or future. Each names what enforces it today.

| Contract | Source | Enforced by |
|---|---|---|
| Model text never reaches a log line; logs carry counts, ids and type names. The proxy store is a record, not a log | #1775; [../agents/llm-routing.md](../agents/llm-routing.md) §3 | `tests/unit/test_reply_text_not_logged_1775.py` for `src/`; for the proxy, `tests/unit/test_recording_proxy.py` on the P0 branch |
| URLs in kept text are reduced (`utils/net.py::url_scrubbed`), model text included, so a record can differ from what the model saw; `url_scrubbed: true` says so | #1801 | `tests/unit/test_url_boundaries_1801.py` for `src/`; the proxy's own test on the P0 branch |
| Every persisted JSON file carries `_format_version` and is written atomically | CLAUDE.md architectural invariants | `tests/integration/test_persistence_compat.py`; `scripts/lint_atomic_io_ratchet.py` |
| Training data: local-model outputs and owner-written or owner-corrected turns only, never cloud-model outputs | CA4 | [Target] exporter test, M112(a) |
| Narrated outcomes never train, nor `imagined` or `apparatus` records. Stricter than grounding.md G6, on purpose: this rule governs a different learner | CA6 | [Target] exporter test, M112(a) |
| Only agent turns train; narrator, NPC and unattributed turns are refused, and a trainable proxy is reachable only at the agent's own profile address, recorded in one sidecar per proxy run | Plan P3, §Rules (f) | [Target] exporter test, M112(a) (P3); harness test, M112(f) (P0 sweep runner, P2 harness). See the open question below |
| No tuned model in an Exp K or E1–E3 arm, checked by the served model's SHA-256, never by profile name | M112(b) | [Target] harness assert |
| Every run record names its model (SHA-256, manifest hash for a tuned model) and its code (image digest, stamped git hash and clean flag for a container) | M112(c), M1 | [Target] M1 stamp + P2 entry script |
| No tuned weights or adapters in a Hivemind bundle | M112(d) | [Target] bundle-export test |
| Containment holds before every RL campaign | M112(e) | [Target] P2 containment probe |
| Apache-2.0-licensed base models only (check each checkpoint's LICENSE) | CA9, owner 2026-12-21 | Process; no check yet |

## Open design questions

**OQ1. The proxy cannot see which role made a call. DECIDED 2026-12-21 (owner): one proxy per role, agent + world.**
A record says what was asked and answered, not who asked, and nothing on the wire carries the role: `CallRole`
(`utils/call_identity.py`) is bound in process only, no code sends a role header, and `_OpenAIBackend` sends only
`X-Maxim-Request-Id`.

The decisions:

- The harness runs one recording proxy per role it can separate, and the proxy's required `--role` is stamped on every
  record (`scripts/recording_proxy.py::RECORDABLE_ROLES`).
- `aut` and `agent` are the agent's own cognition (`aut` inside a simulation, `agent` standalone); they are
  `TRAINABLE_ROLES`, the only roles the P3 exporter may train on. `CallRole.AGENT` is also bound by non-cognition
  callers (`cli.py::_handle_generate_simulation` scenario generation, `simulation/research_agents.py` paper writer and
  reviewer), so the role name alone does not make a call trainable: the address behind the proxy does.
- `world` is a shared world-side router: without `--aut-model`, `simulation/orchestrator.py::_build_aut_router`
  returns the world router, which also serves the narrator, DM, campaign and arc-planning calls. The NPC pool runs on
  whatever router its caller hands `create.py::pool(llm_router=...)` (`runtime/agent_pool.py` binds the NPC role in
  process). One proxy cannot tell these calls apart and the label says so. Recorded for the audit, never trained on.
- The stamp says which proxy a call reached; it is only as true as the harness's routing.
- **Rule (plan §Rules (f), backlog M112(f)):** the proxy is wired in by address (a provider's `base_url`), so every
  router the process builds from a profile pointing at it records into it, whatever made the call. A trainable
  (`aut` or `agent`) proxy is therefore reachable from exactly one place in the effective routing config, the
  agent's own; the narrator and world router, an NPC pool's router and the process's other routers (the benchmark
  paper writer, research mode's LLM, foundry curation) reach other addresses, and so does every other provider
  entry, profile, lane and fallback placement. The harness asserts that before it starts the proxy. Today only a
  standalone `agent` run can meet it: `--aut-model` builds the AUT's router on the narrator's peer and lane
  addresses and profiles carry no `base_url`, so the harness refuses an `aut` proxy until #2021 lands (owner
  decision 2026-12-21). After the run it stops its clients, reads `/__proxy__/stats` once `in_flight == 0`, stops
  the proxy, and writes one sidecar per proxy run (`run-<proxy_run_id>.json`, which `RECORD_FILE_RE` does not match): `proxy_run_id` and role from the proxy's stats,
  the assertion as structured fields with a pass/fail value, and the final stats. The run fails unless both are
  clean. The P3 exporter refuses any record whose run has no passing sidecar or whose role differs from it,
  recomputing the pass from the stored stats (M112(a)). The sidecar is as trusted as the store: the exporter checks
  consistency, not authenticity. Without this, a shared address would stamp world text as trainable (silent-wrong
  training data).

Still open: whether to also send the role on the wire (a remote's header is untrusted text, so it could only ever be a
hint, never the authority), and the in-process turn record as the longer-term answer.

**OQ2. NAc critic view: a projection or a separate store?** Plan P4a's required design outputs: projection over
existing links or a separate store, persisted or not, exported or not. Default: a read-only projection in `scripts/`
that changes no NAc behaviour, because re-keying links would move the link ids Hivemind merge shares (#913) and
`recommend_action` reads.

**OQ3. Plan-level open decisions** CA10 (held-out repos, frozen and hashed before the first export), CA11 (Q1 seed
count, from the P0 noise floor) and CA12 (whether P1 lands before the 1.4.0 cut; default no) live in the plan.

## Model sweep and machine roles (owner decisions, 2026-12-21)

**Licences (CA9, confirmed 2026-12-21):** Apache-2.0-licensed base models only.

**The zero-shot sweep (P0):**

| Base | Role in the sweep |
|---|---|
| Qwen3 4B | Size within one family |
| Qwen3 8B | Size within one family; family comparison at ~8B |
| Qwen3 14B | Size within one family |
| One other Apache-2.0 family at ~8B (not yet chosen) | Family at a fixed size |
| Qwen3.8-27B | Serving-only reference; not trained |

Per-model behaviour observations go in [../behaviors/language_model_behaviors.md](../behaviors/language_model_behaviors.md).

**Machine roles** (described by role only; hostnames, addresses and tunnel ids never appear in this repo):

| Machine | Role |
|---|---|
| RTX 5080 box | Serves models; later QLoRA RL |
| RTX 3060 box | Serves a second model; runs evals |
| Mac M4 Pro | Runs the harness; MLX SFT |
| Linux box | RL rollout containers (rollouts run on Linux hosts only, plan P2) |

**Task repos:** Claude drafts them, the owner reviews them.

## What this architecture does not do

- No weight updates anywhere in `src/maxim/`. Training code lives in `scripts/` behind an optional extra.
- No tokenizer work, no added tokens, no pretraining.
- No tuned model in a ledger experiment unless its prereg names it.
- No tuned weights in Hivemind bundles.

## Related docs

- **Plan:** [../plans/coding_agent_learning.md](../plans/coding_agent_learning.md); roadmap entry
  [../plans/roadmap_1_4.md](../plans/roadmap_1_4.md) §Parallel lines; decision record
  [../../DECISIONS.md](../../DECISIONS.md) (2026-12-19); related deferred plan
  [../plans/deferred/three_factor_credit_assignment.md](../plans/deferred/three_factor_credit_assignment.md) (open decision A)
- **Routing layers:** [llm_routing.md](llm_routing.md)
- **Behaviour records:** [../behaviors/language_model_behaviors.md](../behaviors/language_model_behaviors.md)
- **Briefs:** [../agents/llm-routing.md](../agents/llm-routing.md) (proxy, backends, #1775),
  [../agents/bio-memory.md](../agents/bio-memory.md) (NAc invariants),
  [../agents/world-integration.md](../agents/world-integration.md) (`run_loop_stack`, for the P2 entry script)

## Evolution log

Newest last. Every PR that changes a component above adds a row.

| Date | Change | PR / commit | Evidence |
|---|---|---|---|
| 2026-12-19 | Plan proposed: one parallel line for the coding agent and a learned language model; owner decisions CA1–CA8 (thesis kept, frozen-LLM default path unchanged) | #2020 (plan) | [coding_agent_learning.md](../plans/coding_agent_learning.md); [DECISIONS.md](../../DECISIONS.md) 2026-12-19 |
| 2026-12-21 | Owner decisions: CA9 confirmed (Apache-2.0 bases only); sweep = Qwen3 4B/8B/14B + one other Apache-2.0 family at ~8B + Qwen3.8-27B serving-only; machine roles; task repos drafted by Claude, reviewed by the owner | this PR (plan §Owner decisions) | Owner, in session, 2026-12-21 |
| 2026-12-21 | Attribution decided (owner): one recording proxy per separable role, agent + world; `--role` is `aut`, `agent` (both train) or `world` (narrator + NPC, never trains), stamped on every record (OQ1) | branch `feat/p0-recording-proxy` | `tests/unit/test_recording_proxy.py::test_a_proxy_records_for_exactly_one_named_role` |
| 2026-12-21 | P0 recording proxy in review: `scripts/recording_proxy.py`; streamed `_OpenAIBackend` calls gain `X-Maxim-Request-Id` | branch `feat/p0-recording-proxy` | `tests/unit/test_recording_proxy.py` on that branch |
| 2026-12-21 | Attribution rule generalized (review round 2, superseded by round 3): a trainable proxy's router serves only the agent's own cognition, asserted by the harness and recorded in a per-run sidecar the exporter requires (plan §Rules (f), M112(a)/(f)) | this PR | harness test owed with P0's sweep runner (M112(f)) |
| 2026-12-21 | Review round 4 (owner decision): P0–P3 record and train standalone `agent` runs only; the harness refuses an `aut` proxy until `--aut-model` can name an address of its own (#2021). The address check covers every provider entry, profile, lane and fallback placement; final stats are read from the stats endpoint at `in_flight == 0` | this PR; proxy PR | #2021; harness test owed (M112(f)) |
| 2026-12-21 | Attribution rule set by address (review round 3, superseded in part by round 4): a trainable proxy is reachable at exactly one profile's `base_url`, the agent's own; one sidecar per proxy run (`run-<proxy_run_id>.json`), filled from the proxy's stats, which now carry `proxy_run_id` and `role` | this PR; proxy PR | `tests/unit/test_recording_proxy.py::test_stats_name_the_run_its_records_carry` on the proxy branch; harness test owed (M112(f)) |
| 2026-12-21 | This doc created | this PR | none |
