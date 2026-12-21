# The embeddable agent: an agent a host builds, steps and saves, with no loop, thread, clock, model or tool of its own

> **PROPOSED 2026-12-19, plan only. No `src/` change in this PR.** Every mechanism enters as `[engineering]`.
> **Why it exists now:** the owner's ruling of 2026-12-19, route (b), as owner of Maxim and of Maxim Overdrive. Maxim's
> [overdrive_refactor_candidates.md](overdrive_refactor_candidates.md) §Order item 3 waited for "Overdrive's
> embeddable-agent plan" to pass review. Overdrive's draft waited for Maxim to accept it ("No Maxim `src/` lands for
> the contract until you accept it"). No plan was in `docs/plans/` and no issue tracked it, so nothing scheduled
> candidate A4 or Overdrive's asks OD-A10, OD-A11 and OD-A12. This plan ends that wait: it is Maxim's sub-plan, with
> Maxim's three-lens review, owned by a named Maxim lane and tracked by [#2014](https://github.com/dennys246/Maxim/issues/2014) (§Owner and tracking).
> **Review:** a three-lens plan review (Executor, Architecture, Wire integrity) ran on the v1 draft, and all three lenses
> returned NOT READY. A delta round ran on v2, and both of its readers returned NOT READY. Every finding of both
> rounds is folded here (§Review record).
> **Input** (read-only; Overdrive is private, the owner shares access). Read with `git show` in `dennys246/Maxim-Overdrive`:
> - `origin/main` `e48e5176`:
>   - `docs/maxim_upstream/embeddable_agent_DRAFT.md` **v7** (2026-11-19, last changed in `caac644f`);
>   - its review history, `docs/design/reviews/agent_draft_v3/`. `maxim_review_v6.md` is Maxim's verdict on v6,
>     **SOUND**;
>   - `docs/roadmap.md` Phase 3, tier A (O6, O29);
> - `phase3/upstream-slice2` `b16f35a1` (unmerged): `docs/maxim_upstream/embeddable_agent_acceptance_DRAFT.md`, which
>   records the wait and the ruling (O227), and OD-C21 to OD-C24 with their probe;
> - `phase1/agents-audit` `90262af9` (unmerged): `docs/plans/next_steps/agent_line.md`. Overdrive's agent line builds
>   against a scripted double, and real Maxim is a strict red gate until this contract ships (O223).
>
> Where v7 and the candidates list differ, the candidates list wins (v7 says so itself). This plan restates only what
> Maxim builds and owns, in Maxim's ids. Overdrive's ids appear only as cross-references.
> Every `file::symbol` here was read on Maxim `origin/main` **2f6aeb16d** (2026-12-19). §Measured gaps were run there.

## What this plan is, and what it is not

**The claim, as a target, not today's state.** A host can build a Maxim agent through one constructor, beside
`console/handle.py::MaximHandle` and not through it, and get an object that:
- runs no loop and keeps no thread alive across any of its lifecycle calls;
- reads no environment variable, config file or `data_home()` while it is built, saved, loaded or stepped. Every
  setting the robot reads from those places is a constructor value;
- keeps every byte it persists under the one home the host named at construction. This holds for the three
  hub-reached stores only if Q7 is yes;
- reads time only from collaborators the host passes, and (Q2) draws Hippocampus memory ids only from a source the
  host seeds;
- refuses, at construction and naming the cause, any roster entry outside a closed capability allowlist.

§Measured gaps shows how far today's code is from each of these.

**What this plan owns.** It owns candidate A4, plus the parts of A1 and A3 that only the entry point can own:

| Maxim id | What | Overdrive cross-ref |
|---|---|---|
| **EA-0** | this plan, the roadmap placement, the candidates-list edits, the umbrella issue | — |
| **EA-2a** | the robot-path root fix: `runtime/prefetch.py::discover_files_with_find`'s debug-level swallow, with no dependency | A4's robot-path defects |
| **EA-1** | the embedded constructor and its sealed roster; every construction-time env and config read turned into a value (G5); the three hub-reached stores routed under the home **if Q7 is yes** | OD-A10, OD-A11; OD-A12's store half for those three stores (Q7) |
| **EA-2** | the leak closure: a static ban over load-time imports, a run-time `sys.modules` test, and EA-1's read tripwire | OD-A17 |
| **EA-3** | no concept-extraction thread on the embedded path, through every lifecycle call; a host-driven bounded extraction call | OD-A12's thread half |
| **EA-4** | one world-time source for the machinery clock and the experience-clock driver | A-pre §Placements row "One world-time source" |
| **EA-5** | a seeded Hippocampus memory-id source | part of OD-A7 (**owner decision owed: Q2**) |
| **EA-6** | `step(agent, world_dt_us, frame)` with the drives and the experience clock | OD-A9's Maxim half, after #1361 |

**What it does not own.** Each item stays with the plan or issue that already owns it, named so nothing is lost:

| Item | Owner | Why not here |
|---|---|---|
| `think`, `Pending` and the deliberation continuation (candidate B1, B3; OD-A14, OD-A15) | the 1.5 hybrid line, §A.1b, after the 1.4.0 cut | M89 rule (1): no hybrid-family `src/` before the cut. See §The stepped think. |
| `settle`, and writes applied at settle (candidate B2 with A6; OD-A18) | #1150, then an A6 design pass | #1150 is the robot path's dispatch/settle split, and the embedded `settle` door rides on it |
| Shared learned state outside what EA-1's constructor reaches (escalation thresholds in the orchestrator, the rest of `_GLOBAL_PATHS`), and the three hub-reached stores too **if Q7 is no** | #984, with candidate A1 | EA-1 takes only what its own constructor reaches (G5), and only by Q7. The rest needs two agents in one process. |
| Keyed RNG substreams (candidate A2) and `base_seed` | a new 1.4.x release-gate item, after the cut (owner 2026-11-19) | unchanged; EA-1 takes no `base_seed` |
| The stamp half: capture and access stamps (`Hippocampus._build_capture_record`'s `time.time()`), SCN registration, the percept stamp, `SituationSignature` binning (A-pre D-WC6) | A-post, with A-pre's open placement question 1 | moves whole reader sets, including sleep and eviction (#1361 Q5) |
| `decisions/causal_link.py`'s `last_observed` wall stamp | **unplaced**: a question to both A-post's owner and #1361's owner | neither `world_clock_a_pre.md` nor `experience_clock_decay.md` lists it, and this plan places it on neither by wording |
| NAc stamps, anchors, `time_ns` event ids, decay on world time | #1361 S3a, S3b, S4 | #1361 owns the windows; A-pre keeps `decisions/nac.py`'s selection path untouched |
| Ids minted by ATL (`memory/atl.py::ATL.find_or_create`), EC (`similarity/ec.py`), `memory/concept_grounder.py`, and `MemoryRecord`'s default (`memory/base.py`); `similarity/semantic.py`'s LSH seed from `get_global_seed() or 42` | after the cut, with A2 (OD-A7, D-WC1) | named limits of EA-5 (Q2) |
| `PhysicalEventId` and the per-agent `EventSequencer` (G17) | `autonomic_layer.md`'s post-fence resume stage | not in `src` at 2f6aeb16d; an embedded intent's pid stays reserved and null until then (v7 §5) |
| The workspace manifest and the exec agent's ungated WORKSPACE section (candidates A4) | B1's design pass | both are prompt text; the embedded agent has no prompt before B1 |
| Containment for file capabilities (`tools/base.py`'s `base or os.getcwd()`, `contained_path` with no `allowed_dirs`; candidates A4: "The embedded roster must always set containment. A test proves it does.") | **the first slice that binds a file capability in the roster** (B2-era), which owes that test | no tool runs on the embedded path before then. `tools.base` is in the import closure (through `agents/bus.py`), so it is not closed "structurally". |

## Motivation and front gate

The front gate for a new runtime mode passed on 2026-11-19 (owner; candidates §A4: replay, one door and trust). That
accepted the case for the mode, not a design. This plan is the design review that line waited for.

**What it rides on** (front-gate scope pressure, CLAUDE.md), each checked on 2f6aeb16d:
- **Store construction:** `runtime/agent_factory.py::AgentFactory`'s per-store builders (`_create_hippocampus`,
  `_create_nac`, `_create_atl`, `_create_scn`, `_create_memory_hub`), which already scope each store to an agent
  directory, and `integration/memory_hub.py::build_memory_hub`.
- **The thread:** `build_memory_hub(start_background_workers=...)` already exists. It is not enough on its own (G2).
- **The clocks:**
  - `time/agent_time.py::MachineryClock` and `PerceivedTime` (A-pre PR 1a, #1769), with `NO_CALENDAR`;
  - `Hippocampus.__init__` takes the machinery clock, which so far drives only the dedup window (A-pre PR 4);
  - `runtime/experience_time.py::ExperienceClockDriver` already takes a `monotonic=` source.
- **Ids:** Hippocampus's persisted capture counter (`_capture_seq_next`, resumed on load).

**Why not `runtime/bio_stack.py::build_bio_stack`,** the canonical bio builder (world-integration.md §1)? It builds a
loop agent's stack: the pain bus, thought gate, enrichment pipeline, cerebellum, temporal credit and, on request, the
default network. Each of those serves the loop the embedded agent does not run, or the deliberation path, which is
B1's. The embedded constructor builds the five stores and the hub, and states what it omits, under the #1858 rule:

| `bootstrap.WORLD_COMPONENTS` / stack component | Embedded before B1/B2 | Why |
|---|---|---|
| `hippocampus`, `memory_hub` | built | the stores |
| `pain_bus` | omitted | intents run in the host; pain arrives through `step`'s frame (EA-6) and `settle` (B2) |
| `bio_enrichment_pipeline`, `thought_gate`, `imagination_trigger` | omitted | deliberation-path components (B1) |
| `default_network` | omitted | OD-A9 (`DefaultNetwork.step(now)`) is Overdrive's draft with #1263, not Maxim's yet |
| cerebellum, temporal credit | omitted | motor learning and credit arrive through settle (B2) |

**What is new, and why existing infrastructure cannot do it:**
- **The constructor (EA-1) lives in `runtime/agent_factory.py`,** as a module-level function beside `AgentFactory`.
  There is one set of store builders for both paths, so the embedded agent cannot drift from the factory's stores
  (the #1858 lesson).
  - **The measured obstacle** (2f6aeb16d, `python -I`, scratch `HOME`): importing `agent_factory` loads
    `runtime.config_loader`. That is its only banned load-time import, at module level, for
    `resolve_hippocampus_memory_kwargs` and `resolve_memory_strategy`.
  - **The fix:** that import moves into the robot-path call sites. The per-store builders (`_create_hippocampus`,
    `_create_nac`, `_create_atl`, `_create_scn`, `_create_memory_hub`) take explicit values. `AgentFactory` resolves
    those values from `config_loader` on the robot path, and the embedded constructor takes them as arguments.
  - **It never constructs `AgentFactory`,** whose `__init__` calls `data_home()` when `base_data_dir` is unset.
  - Its arguments are keyword-only and required, so a forgotten collaborator is a `TypeError` (the
    `build_executor(pain_bus=...)` pattern).
  - **Public surface:** the function stays private (no `maxim.create` export, no `__all__` entry) until EA-6 makes the
    contract usable. It then goes public under `docs/agents/runtime-tools.md`'s public-API rules.
  - **No `src/` caller before then, by design.** Its consumer is an external host, so before EA-6 this plan ships
    capability, not a host path, and says so (CLAUDE.md, "A fix ships with a CALLER").
- **The read tripwire, the load-time ban and the `sys.modules` test (EA-2).**
  - The advisor gate's dynamic tests see only imports on paths a test runs.
  - No existing lint checks an entry point's load-time imports.
  - No test fails on an env or `data_home()` read during construction.
- **A hub mode with no worker (EA-3).** A call-site flag is undone by the hub's own revival paths (G2).

## Measured gaps (run 2026-12-19 on 2f6aeb16d, pymaxim 1.3.6)

**Setup:**
- a scratch `HOME`, `MAXIM_SKIP_REMOTE_PROBE=1`, and a recording fake router, so no network;
- `PYTHONPATH` set to the worktree's `src`, with `maxim.__file__` checked to resolve there.

**The probes:**
- drove `AgentPool` over an `AgentFactory.create_npc_agent` NPC;
- drove Hippocampus and NAc directly, in separate processes;
- recorded every `os.environ` lookup and every `data_home()` call during construction;
- counted wall-clock reads with `sys.setprofile`/`threading.setprofile` on C calls named `time`, `time_ns`,
  `monotonic`, `perf_counter`, `localtime`, `now`, `utcnow`, `today`, `fromtimestamp` and `strftime`.

The probe scripts are not committed, so their method is given here for anyone to rerun them. Two lenses re-ran parts
(G2, G5) and confirmed them. The ids are G1–G5, kept apart from the mechanization backlog's M-numbers.

| # | Overdrive's finding (at 2f6aeb16) | Measured here | Verdict | This plan |
|---|---|---|---|---|
| G1 | `create_npc_agent`/`AgentPool` makes one synchronous model call per turn, with no memory between turns | 5 turns → 5 `router.generate` calls, each on the calling thread. Turn 1 planted "ZORBLAX-7"; turn 2's prompt and system text did not contain it. The prompt is the percept alone plus a fixed persona system line (`runtime/agent_pool.py::AgentPool._generate_llm_response`). Each turn writes the percept to Hippocampus (`store_observation`) and NAc (`observe`); nothing reads it back. | **Confirmed.** Memory is write-only on this path. | **Not taken.** The pool is not the embedded path, and the embedded agent calls no model (B1, after the cut). Q5 asks about the pool. |
| G2 | it always starts a concept-extractor thread | `create_npc_agent` started `concept-extractor-worker`, still alive after five turns; turns start no other thread. **The cause is not only the builder default.** `_create_memory_hub` omits `start_background_workers`, and with the flag forced False the worker still starts: `create_agent` calls `start_session()` → `MemoryHub.on_session_start`, whose reclaim branch calls `start_background_workers()`. So does `_reload_concept_stores` on the load path (Executor and Wire lenses, by probe). | **Confirmed**, with two causes. | **EA-3** |
| G3 | it reads the wall clock 9–17 times a step | **11 per turn, identical across 5 turns**, all on the calling thread: `time/scn.py` `add` ×4; `runtime/agent_pool.py` ×2 (the pool's duration timer); `agents/percept_factory.py::make_text_percept`; `time/agent_time.py::HostMachineryClock.now_s` (the dedup window, through the A-pre seam); `memory/hippocampus.py::Hippocampus._build_capture_record`; `time/temporal_signature.py::TemporalSignature.from_timestamp` (`datetime.fromtimestamp`); `decisions/causal_link.py::_record_observation_unlocked` | **Confirmed, inside the range.** One read already goes through an injectable seam; two belong to the pool. | **The 8 store-path reads are placed, not taken:** the SCN, capture and percept stamps go to the A-post stamp half. The causal-link stamp is unplaced (§What it does not own). EA-4 supplies the clock they will read. |
| G4 | Hippocampus + NAc driven directly aren't bit-identical across processes; NAc matches only with `time.time` frozen; memory ids are uuid4 (`hippocampus.py:931`) | Six `store_observation` + six `NAc.observe` calls, saved, then SHA-256 of the sorted JSON, in two processes (`PYTHONHASHSEED` 1 and 2). **(a)** Wall clock: both digests differ. **(b)** `time.time`/`time_ns` frozen: NAc **matches**, Hippocampus differs. **(c)** `time.time`, `time_ns`, `monotonic` and `perf_counter` frozen, and `uuid.uuid4` seeded **process-wide**: **both match**. | **Confirmed.** The uuid4 is in `Hippocampus._build_capture_record` (line 931 today). The capture stamp beside it reads `time.time()` directly, not the machinery clock. Run (c) froze every wall read and seeded every uuid4 site in the process, so it shows what replay needs on this path, not what EA-4 and EA-5 alone deliver. | **EA-5** takes the Hippocampus id. The stamp is A-post's. Every other id site is a named limit (above). |

| G5 | (new; v7 §3 says "no env reads (A4 waits for A1)") | Building one `create_npc_agent` with `base_data_dir` set: **11 `MAXIM_*` reads**, from `runtime/config_loader.py` (`MAXIM_MEMORY_STRATEGY` ×2, `MAXIM_MEMORY_K`, `MAXIM_MEMORY_S_BASE`, `MAXIM_MEMORY_RETRO_TAU_US`, `MAXIM_MEMORY_RETRO_CUTOFF_US`, through `resolve_hippocampus_memory_kwargs`), `decisions/nac.py::NAc.__init__` (`MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT`, `MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU`, `MAXIM_NAC_REWARD_BIAS_DISABLED`), `integration/memory_hub.py::_wire_substrate_encoder` (`MAXIM_SUBSTRATE_PATH`) and `utils/paths.py::data_home` (`MAXIM_DATA_HOME`); `XDG_CONFIG_HOME` ×7 (`maxim_config_dir`); and **three `data_home()` calls** through `utils/paths.py::resolve_user_state`, from `MemoryHub.__post_init__` (`util/semantic_embeddings.npz`, with mkdir), `bridges/escalation_bridge.py`'s and `bridges/fear_bridge.py`'s `__post_init__`. The lenses read three more on paths the probe did not drive: `MAXIM_CONCEPT_DECOMPOSITION` and `MAXIM_ENABLE_BODY_STATE_PROMPT` (hub wiring), and `MAXIM_EC_TRACE_ACTIVATIONS` (`similarity/ec.py`, per call). Session end saves the embeddings to the shared file (`integration/session_end.py`). | **New.** A host's agent today writes outside its home, and its memory settings come from the operator's environment. Building with no config reads would silently give `access_based` defaults, unlike the robot. | **EA-1** |

**What G4 does not show.** Bit-identical stores are necessary for replay, not sufficient. The probe never ran any of
these:
- `sleep()`: retention is scored on `time.time()` (`memory/hippocampus_consolidation.py`), which is #1361 Q5's;
- retrieval strengthening;
- NAc credit: anchor similarity stays on the host calendar, since OD-A20 was declined.

Those are the known divergences v7 §4 names. Their red gates are Overdrive's. EA-5's strict red gate flipping would
therefore not mean that replay is done.

## Decisions

The owner decisions this plan needs, asked together at its start (CLAUDE.md "Faster without lowering the bar" (3)).
Each has a recommendation, listed first. None is taken by this plan's wording.

- **Q1. Where the constructor lives.**
  - *Recommended:* a module-level `create_embedded_agent(...)` in `runtime/agent_factory.py`, returning an
    `EmbeddedAgent` holder that exposes no public store attributes. The module's one banned load-time import
    (`config_loader`) becomes lazy, and the per-store builders take values (§Motivation).
  - *Alternative:* a new module, `runtime/embedded_agent.py`. Measured, the stores' own load-time closure is already
    clean, so a new module would not give a cleaner root than fixing one import. It would also need its own store
    wiring, which can drift from the factory's.
- **Q2. Move the Hippocampus id source (EA-5) before the 1.4.0 cut?** A-pre D-WC1 placed OD-A7 (ids and RNG) after the
  cut (owner 2026-11-19).
  - *Strict default, recommended:* keep D-WC1 as it is. EA-5 lands after the cut with A2, and nothing in this plan
    moves it.
  - *Alternative:* the id half only, as an `IdSource` collaborator whose host default keeps today's format
    (`str(uuid4())`; a test pins the format, since random bytes cannot be pinned).
  - *Why the default is recommended:* the alternative gains little before the cut. G4 shows the capture stamp beside
    the id stays on the wall until A-post, so Hippocampus is not bit-identical at 1.4.0 either way.
- **Q3. The embedded id format** (when EA-5 lands). *Recommended:* `f"{seq}.{segment}.{npc_key}"`, with `seq` unpadded
  and first, so the `[:8]` diagnostic renders differ between memories.
  - `seq` is the capture seq the capture is actually assigned. On the sync path that is `_capture_seq_next` under its
    lock. On the async path it is the seq reserved at enqueue (`request.capture_seq`). It is never a second counter.
  - Today `_build_capture_record` mints the id before `_stamp_encoding_strength` assigns the seq. EA-5 either mints the
    id after the seq is assigned, or passes the reserved seq in. Its design pass says which.
  - The id has no `:`, as A2's key rule requires.
- **Q4. Concept extraction without a worker (EA-3).** `memory/concept_extractor.py` can process one capture on the
  caller's thread (`_process_capture` under `_consume_lock`, draining `_queue` with `get_nowait()`). The queue is
  bounded (`queue_size=200`): past 200 captures between host calls, `put_nowait` drops items with only a WARNING.
  - *Recommended:* a bounded host call `extract_concepts(agent, max_items) → (processed, dropped)`. An overflow is
    counted and returned to the host, never only logged.
  - *Alternative:* no extractor on the embedded path, and no capture callback wired, so ATL learns nothing there.
- **Q5. AgentPool's write-only memory (G1).** #1686 already corrected `ARCHITECTURE.md`'s claim that DM NPCs have real
  memory.
  - *Recommended:* say in `AgentPool`'s docstring that pool NPCs record and never recall.
  - *Alternative:* treat it as a defect and file it.

  It is outside this plan either way. It is asked so the finding is not dropped.
- **Q6. The owner of `MAXIM_ENABLE_BODY_STATE_PROMPT`** (Overdrive OD-C22). An env toggle can never reach an embedded
  agent. If body state in the prompt is wanted there, it becomes a constructor value in B1's design. It first needs a
  live owner: `deferred/acting_coach_body_state_ablation.md` is archived, and its trigger cannot fire. *Recommended:*
  B1's design pass owns the question.
- **Q7. The three hub-reached shared stores (G5).**
  - *Recommended:* EA-1 routes `MemoryHub`'s semantic embeddings, and the state of `EscalationLearningBridge` and
    `FearCircuitBridge`, under the agent's home when the hub is built embedded.
    - Both bridges already have a `persist_path` field, and `session_end.py` saves the embeddings through
      `hub.embedding_persist_path`. So each becomes a path the builder passes, with the host default unchanged.
    - If this is chosen, #984 keeps the rest of shared learned state and is told on the issue.
  - *Alternative:* EA-1 waits for #984, which is open with no milestone and no owner. That would recreate a wait.
- **Q8. The NAc settings.** `NAc.__init__` reads three env knobs and is pinned at 303 lines.
  - **Today the knobs layer on top of every config passed in**, including `None`, so they reach every builder:
    - in `src/`: `bio_stack.py`'s `NAc(_nac_config)`, the factory's `_create_nac`, `create.py` and
      `simulation/foundry.py`;
    - in `scripts/`: 38 harness calls that pass `NAc(NACConfig(...))` and 18 that pass nothing (counted by the delta
      round on 2f6aeb16d).
  - `MAXIM_NAC_REWARD_BIAS_DISABLED` is #889's ablation toggle, and two harnesses rely on it reaching
    `NAc(NACConfig())`: `orient_substrate/9_hunger_relief_orient.py` and `gaze_substrate/3_geometry_generalization.py`.
  - *Recommended:* keep the layering in `__init__` for every config, so no caller changes. Add one keyword-only opt-out
    for the embedded path, which EA-1's design pass names (for example `env_overrides=False`).
    - Under the opt-out, the three values come from `NACConfig` fields. `reward_bias_disabled` becomes a field (today
      it is `self._reward_bias_disabled`).
    - The read moves into one extracted helper, which both carries the touch-it-shrink-it edit and is what the opt-out
      skips.
    - A test pins that each knob still reaches a passed config and a bare `NAc()`.

## The design

### EA-2a: the prefetch root fix (no dependency)

**Today a refused discovery and an empty result look the same.** The offline latch's refusal (`_offline.OfflineRefusal`,
a `RuntimeError`) meets three DEBUG-level catch-alls on its way up:
1. `runtime/prefetch.py::discover_files_with_find`'s inner `except Exception` around the `find` subprocess;
2. its outer `except Exception` ("File discovery failed");
3. `SpeculativePrefetcher._systematic_file_discovery`'s `except Exception` ("Systematic discovery failed, falling
   back"), which runs the fallback.

The chain is `discover_files_with_find` → `discover_and_read_files` → `SpeculativePrefetcher._systematic_file_discovery`
→ `SpeculativePrefetcher.prefetch_for_input` → `LoopController.run_prefetch`.

**The fix.** Each of the three handlers narrows to its own failures. The refusal reaches `LoopController.run_prefetch`,
which reports it through its existing `log_swallowed_exception()`. Whether the fallbacks still run after a refusal is
decided in the fix's PR. That covers both `_systematic_file_discovery`'s fallback and `prefetch_for_input`'s
topic-discovery fallback, which a propagating refusal would also skip. Its red test pins whichever behaviour is chosen.
- The `lint_cut_before_redact.py` pin on `discover_files_with_find` stays.
- It is a robot-path behaviour change: a refusal becomes visible (§Impact).
- It is known-cause and small. If it needs no decision, it lands in 1.3.7 as its own `small-fix` PR, with an
  `xfail(strict=True)` red test first.

### EA-1: the constructor, its values and the sealed roster

- **The signature:** `create_embedded_agent(*, npc_key, home, machinery_clock, perceived_time, roster,
  memory_settings, nac_config, hub_settings)`. Every argument is required.
  - `memory_settings` carries what `resolve_hippocampus_memory_kwargs` and `resolve_memory_strategy` read today, for
    both `HippocampusConfig` and `ATLConfig.memory_strategy`.
  - `hub_settings` carries the hub's own env reads, which are `MAXIM_SUBSTRATE_PATH` (`_wire_substrate_encoder`) and
    `MAXIM_CONCEPT_DECOMPOSITION`. They become values passed through `build_memory_hub`, with the env read kept as the
    robot path's default. An argument a later slice consumes (`id_source`, the frame
  schema) is added **in that slice**, never earlier: a required argument nothing reads is a silent no-op.
- **What it builds:**
  - Hippocampus, with `machinery_clock` and the explicit `memory_settings` that today
    `resolve_hippocampus_memory_kwargs` reads from the environment;
  - NAc, with `nac_config` (Q8);
  - SCN, EC and ATL, under `home`;
  - the hub, through `build_memory_hub`, in the host-driven mode (EA-3), with the three store paths routed under
    `home` if Q7 is yes.
- **An experience-clock strategy is refused before EA-6.** `memory_settings` naming a strategy whose
  `requires_experience_clock` is true (`strength`) refuses with a typed error until EA-6 advances the clock.
  Otherwise session end raises `ExperienceClockStalled` (`_assert_experience_advanced`), because nothing calls
  `on_live_pass` before `step`.
- **What it never builds:** `LLMRouter`, `Executor`, `ToolRegistry`, `PromptBuilder` or `LoopController`.
- **`perceived_time` is held for B1.** No embedded consumer reads it before B1 builds a prompt. A-pre D-WC7's "a test
  proves an embedded agent carries the non-default" is met by EA-1's test that the `EmbeddedAgent` holds exactly the
  object it was given. B1 adds the test that its renders honour it.
- **The roster** is a set of capability names, checked at construction against a closed allowlist. A name outside it,
  such as `bash`, refuses construction with a typed error that names it (OD-EA1). Until a slice binds a capability to
  a tool, the roster is a declaration. The first slice that binds a file capability owes A4's containment test.
- **The inputs:** `npc_key` refuses `:` (A2's rule). `home` must be an existing directory. The constructor does not
  try to judge whether a home is "the operator's", because that would need the `Path.home()` read it bans. The host
  owns its home.
- **Lifecycle:** `save()` and `load()` use the construction home only; there is no second home argument. Both are JSON
  (#1685 removed the pickle load), and each returns an ack or a typed refusal. `close()` asserts there is nothing to
  stop.
- **Guards.** Each is red against today's code and proven by deleting what it guards:
  - the G5 tripwire: construct, save, load and close under an `os.environ` and `data_home()` tripwire that fails on
    any read (the G5 probe, as a test);
  - a filesystem trace showing that every write (an open for writing, `mkdir`, `replace`/`rename`) lands under `home`.
    Reads of package data are outside the invariant. The three hub-reached stores are listed as pending until Q7 is
    answered yes and routed;
  - OD-EA1 (a planted `bash` refuses).
- **CC3:** `EmbeddedAgent` is in-process and never crosses a wire. Every value type a later slice returns
  (`StepOutput`, intents) declares path (a).

### EA-2: the leak closure

**What was measured on 2f6aeb16d** (`python -I`, scratch `HOME`). Building Hippocampus, NAc, SCN, EC, ATL and the hub
directly, then capturing once, loads 79 `maxim` modules. The only banned module among them is `maxim.tools.base`
(through `agents/bus.py`). The banned set checked was `maxim.api`, `maxim.cli`, `maxim.utils.audit`,
`maxim.runtime.lane_backends`, `maxim.runtime.config_loader`, `maxim.runtime.bio_stack`, `maxim.runtime.bootstrap`,
`maxim.runtime.agent_factory` and the backends.

A walk that follows function-body imports reaches 472 modules and every banned one. The delta round traced these
chains:
- `maxim/__init__.py::__getattr__` → `maxim.api`;
- `models/download.py` → `config_loader`;
- `runtime.role` → `tunnel.keys` → `peer` → `doctor.checks` → `lane_backends`;
- `tools.base` → `utils.net` → `utils.logging` → `simulation.sim_logger` → `utils.http` → `mesh_trace` → `router` →
  `openai_backend`.

A ban over that closure would be red on its first day.

**So EA-2 is three checks, each over what it can see:**
- **A static ban over load-time imports.** `scripts/lint_embedded_closure.py` (CI lint job) walks module-level imports
  only, excluding `TYPE_CHECKING` blocks, from `create_embedded_agent`'s module. It fails on:
  - `maxim.api`, `maxim.cli`, `maxim.utils.audit`, `maxim.runtime.lane_backends` and `maxim.runtime.config_loader`;
  - any `maxim.models.language` backend;
  - a `logging.basicConfig(force=True)` or `configure_logging(..., force=True)` at module level.

  `maxim.tools.base` is a named, known member. It is allowed, and the read tripwire watches it (below). The ban is red
  today on `agent_factory` (`config_loader`) and green after EA-1's lazy import.
- **A run-time `sys.modules` test.** This test is the guard for lazy paths. They are what a static walk cannot judge:
  function-body imports, `importlib.import_module(...)` with a string, `__import__(...)` (as `lane_backends` loads
  backends from `BACKEND_CLASSES`) and `getattr(module, ...)`. The test builds an agent in a fresh process, runs
  session open, capture, save, load and session end on it, and asserts that no banned module was loaded (v7 §3). A
  lazy edge that never runs on an embedded lifecycle call is not a leak. One that runs fails this test.
- **EA-1's read tripwire** for env, config and `data_home()` reads.

**Paths it closes without a fix:**
- Prefetch's two `os.getcwd()` reads (`LoopController.run_prefetch`, and `loop_setup.py`'s `init_prefetcher` call)
  and `ExecAgent._enforce_rate_limit`'s `time.sleep` are on the loop path. Their modules are never loaded on the
  embedded lifecycle (the `sys.modules` test). On the robot they are intended.
- `tools/base.py` is loaded (through `agents/bus.py`), so it is **not** closed by structure. The read tripwire closes
  it until a slice binds a file capability, and that slice owes the containment test (§What it does not own).

### EA-3: no thread through any lifecycle call

- **The root fix is in the hub, not the call site.** A hub built for a host carries a **host-driven mode**, a new
  constructor property of `MemoryHub`. In that mode `start_background_workers()` returns without starting anything.
  - It is distinct from the existing `_start_background_workers` field. That field is a construction-time deferral,
    which `build_memory_hub` always sets False before starting the worker itself.
  - Reusing that flag would stop the robot's worker. A parity pin asserts the robot hub still starts its worker.
- **Every revival path honours the mode:** `MemoryHub.on_session_start`'s reclaim branch, `_reload_concept_stores` and
  `BioStack`'s start. A future revival path inherits the mode, because the refusal lives in
  `start_background_workers` itself.
- **The host drives extraction** through Q4's bounded call. An overflow is counted and returned, never only logged.
  `flush()` on a workerless hub returns at once and never waits out its timeout.
- **The guard** reuses `1263.thread-guard`'s machinery. It checks that build → session open → capture → save → load →
  session end leaves `threading.enumerate()` unchanged (OD-EA7). Deleting the mode check must make the reclaim branch
  restart the thread, and the guard is red against today's `create_npc_agent` (G2).

### EA-4: one world-time source

The constructor takes one host source of world seconds and builds both the `MachineryClock` and an
`ExperienceClockDriver` from it (through the driver's existing `monotonic=` argument), so the two can never disagree.
EA-4 moves no reader:
- the driver gets its consumers when #1361 S3a ships;
- G3's 8 store-path reads stay on the wall until the A-post stamp half.

Its test asserts that both are built from the one source, and lists the pending readers by name.

### EA-5: the Hippocampus id source (placed by Q2; after the cut under the strict default)

`Hippocampus` takes an `id_source` collaborator, by keyword, defaulting to today's `str(uuid4())`.
`_build_capture_record` draws from it, at the point Q3 names. The `record=` door does not re-id a pre-built record,
which would break `MemoryLayer.store`'s callers. Instead, under a non-default source it refuses, with a typed error,
any record whose id the source did not issue.

**Guards:**
- **live:** two processes with differing `PYTHONHASHSEED` and one host source give the same memory-id sequence;
- **strict red, `xfail(strict=True)`, until the A-post stamp half lands:** byte-identical Hippocampus saves across the
  two processes, through the shipped constructor and no monkeypatch. It flips when the capture stamp reads the
  machinery clock;
- **format pin:** a third test pins the host default's format.

**Named limits:** the ATL, EC, concept-grounder and `MemoryRecord` ids, and the global LSH seed (§What it does not
own).

### EA-6: `step` (after #1361 S3a, S3b and S4)

`step(agent, world_dt_us, frame)` advances the drives (`Embodiment.advance(dt)`, S4) and the experience clock (S3a,
through EA-4's driver), and reads percepts from the frame. It returns a `StepOutput` value.
- **Before B1 and B2,** `StepOutput` carries substrate intents only: no thought requests and no proposed writes. M89
  holds: no `think`, `Pending` or continuation.
- **Tracked rights:** only danger tracks are delivered through `step` (candidates §Not decided here, from hybrid
  §A.1b.5 and `thalamic_relay.md` TR6). A non-danger track counts only when a plan rung names it.
- **Open for EA-6's design pass, not decided here:** whether capturing a percept into Hippocampus during `step` is a
  write that must wait for `settle` (v7 §2 calls `settle` "the only write door"). The answer decides whether `step`
  can store anything before B2.

## Placement against the release cadence

The cadence is the owner's (2026-12-10, `release_1_3_7.md`): 1.3.7 mid-January (2027-01-15), 1.3.8 mid-February, 1.3.9
mid-March, and 1.4.0 in April (milestone due 2027-04-30).
- The 1.4.0 critical path is B4, and the merge train is full (`release_1_3_7.md` §Why).
- This lane adds no gate item to any release and holds no cut.
- The estimates are this plan's, made before any slice's design pass. Each slice's PR re-sizes its own work.

| Slice | Earliest | Depends on | Lands by 1.4.0? |
|---|---|---|---|
| EA-0: this plan, the roadmap, the candidates edits, the umbrella issue | 1.3.7 | — | **yes** |
| EA-2a: the prefetch root fix | 1.3.7 | none | **yes** |
| EA-3: the hub's no-worker mode and host-driven extraction | 1.3.8 | Q4 | **yes**. It is small: `memory_hub.py` and `concept_extractor.py`. |
| EA-1: the constructor, its values, the lazy import and (by Q7) the three store paths | 1.3.8–1.3.9 | Q1, Q7, Q8; EA-3 | **likely, not certain.** It touches the hub, two bridges (if Q7 is yes), NAc's pinned `__init__` and the factory's store builders, and migrates about four NAc config sites (Q8). That is about 300–500 `src/` lines with tests. It can make 1.3.9 if Q1, Q7 and Q8 are answered by the 1.3.7 kickoff. **If Q7 is no**, it still lands, but its "only under the home" claim waits for #984. |
| EA-2: the load-time ban and the `sys.modules` test | with EA-1 | EA-1 (the lazy `config_loader` import) | **with EA-1** |
| EA-4: one time source | with EA-1 | — | **with EA-1.** Its readers arrive with #1361 and A-post. |
| EA-5: the id source | after the cut (strict default), or 1.3.9 if Q2 is yes | Q2 | **no** under the strict default |
| EA-6: `step` | after #1361 S3a, S3b and S4 | #1361 | **no.** `experience_clock_decay.md` is PROPOSED with no `src/`, #1361 has no milestone, and `release_1_3_7.md` doesn't schedule it. Earliest honest date: 1.4.x, unless #1361 gets an owner and the 1.3.8 milestone at the 1.3.7 kickoff. |
| B2's embedded `settle` | after #1150, then an A6 design pass | #1150; G17 or a null pid | **no.** #1150 (open, no milestone, queued in the orchestrator line) splits dispatch from settle on the robot path. The host door, A6's write proposals and the receipt's world-time duration (A-pre §Placements) each need their own design pass after it. Not to be confused with `release_1_3_7.md`'s "B2" (#1352), which is the baseline-floors bare loop. |
| B1's stepped `think` | after the 1.4.0 cut | M89, hybrid §A.1b | **no, by rule** |

**So, plainly:**
- **By 1.4.0, at best**, an embedding host can build a sealed Maxim agent that keeps no thread alive, reads no
  environment or config, runs on one host time source, and writes only under the host's home (if Q7 is yes). It can
  save and load that agent.
- **It is not bit-identical across processes by 1.4.0.** The capture stamp stays on the wall until the A-post stamp
  half, NAc's stamps until #1361 S3b, and the ids until EA-5, which comes after the cut under the strict default.
- **It cannot step with world time, settle outcomes or think.** Overdrive's first real NPC needs all three (its O29
  subset), so **it cannot run before 1.4.0**. It runs after B1 ships on the 1.5 line, which is undated. Overdrive
  already expects "after mid-2027 at the earliest", and this placement does not change that.
- **What changes:** every Maxim-side piece now has an owner, a slice and a dependency, not a mutual wait. EA-1 also
  turns Overdrive's construction-time red gates (OD-EA1, OD-EA7, OD-EA10) green against real Maxim before 1.4.0.

## The stepped think (B1): where it sits, and what can move earlier

- **Where:** candidates §B1, the 1.5 hybrid line's `src` phase, one design with hybrid §A.1b, sequenced with the
  agent-loop decomposition slices, after the 1.4.0 cut. It is undated.
- **What M89 forbids before the cut:** hybrid-family `src/`. It does not forbid paper. Two pieces can move earlier
  without breaking it:
  1. **The census of think-path writes** (v7 §2: "A census of think-path writes comes first"). It is a read-only audit
     of every store write reachable from `runtime/agent_loop.py::_run_deliberation_cycles` and
     `agents/llm_worker.py::LLMWorker._process_request`, with no `src/`. Both B1 and A6 need it as input. **This lane
     runs it in the 1.3.9 window.**
  2. **B1's design pass,** on paper, after the census, with its three-lens review. Under M89 it may merge before the
     cut as a plan. `src/` waits.
- **What cannot move earlier:**
  - the request-value cut at `models/language/router.py::LLMRouter._complete_text` (a hot file, and the cut is
    hybrid-family);
  - the continuation type.

  So **B1's `src` starts in May 2027 at the earliest**, after the cut, and only once the decomposition slices it is
  sequenced with have landed.

## Where Overdrive's other asks touch this plan

Each ask is Maxim's to accept, question or decline through its own process. This plan records only where it touches
them.
- **OD-C23 (a legible refusal):** a declined turn is a `ThoughtOutput` variant, part of B1's reply type. B1's design
  pass decides whether it carries a type, a reason and an addressee (#1743's decline carries none). EA-6's `StepOutput`
  reserves nothing for it.
- **OD-C24 (whether a listener is addressed):** EA-6 passes frame percepts through as the robot's intake does. Whether
  a percept is addressed stays D5's rule (read from the source) and #1928's `addressed=`. The frame does not decide it.
- **OD-C22:** Q6.
- **OD-C21 (a model of another agent), OD-I15 (substring tagging) and the thermal-drive finding:** not touched by this
  plan. OD-I15 cites `experience_clock_decay.md:250`, which on 2f6aeb16d is §(e), link-confidence decay, not tagging.
  The citation has drifted, and re-pointing it is Overdrive's to do.

## Gates

- Engineering only: no ledger row and no experiment. **Game runs never go on Maxim's ledger** (candidates header).
- Each `src/` slice gets its own three-lens code review (`docs/CODE_REVIEW.md`) and a `changelog.d/` fragment. Each
  guard is proven by deletion. Each red gate is written `xfail(strict=True)` before its fix.
- **Robot parity:** EA-1 to EA-5 add paths, modes or defaulted collaborators. Tests pin the host defaults:
  - the robot's NAc reads its knobs through `NACConfig.from_env()`, unchanged;
  - the robot's hub starts its worker as it does today;
  - the id format is unchanged.

  EA-2a is the one intended robot-path change.
- **Touch-it-shrink-it:** `NAc.__init__` is pinned at 303 lines, and Q8's extraction carries the edit. No other
  pinned function is on EA-1 to EA-5's path at 2f6aeb16d.

## New invariants (each `[engineering]`)

Each enters its brief in the slice that builds its guard. `docs/agents/world-integration.md` §1 also gets one line: an
embedded agent is the one sanctioned way into Maxim without `run_loop_stack`, and its component table is this plan's
§Motivation.
- **`docs/agents/bio-memory.md`** (`integration/memory_hub.py`, `decisions/nac.py`):
  - **A hub in host-driven mode never starts a worker, on any revival path.** Regression guard: EA-3's lifecycle
    thread test (proven by deleting the mode check).
- **`docs/agents/runtime-tools.md`** (`runtime/agent_factory.py`):
  - **The embedded path reads no environment, config or `data_home()`, and loads no banned module.** Regression guard:
    EA-1's read tripwire, `scripts/lint_embedded_closure.py` and EA-2's `sys.modules` test.
  - **An embedded agent persists only under the home its host named.** Regression guard: EA-1's filesystem-trace
    test.

## Owner and tracking

- **Owner:** the embeddable-agent lane, carrying this plan from 2026-12-19 by the owner's ruling. It is tracked by the
  umbrella issue [#2014](https://github.com/dennys246/Maxim/issues/2014), opened with this plan and milestoned 1.4.0. Each `src/` slice
  gets its own issue once it is placed.
- **Idle trigger:** if no EA-1 or EA-3 PR is open as a draft by the **1.3.8 kickoff**, the lane is re-assigned at
  that kickoff. The owner names the new holder there. The merge-train session takes no duty it hasn't accepted.
  - That is a named date, not "when convenient", and the lane never waits on Overdrive.
  - Until a check enforces it, it is a process rule with a mechanization-backlog row (M111 in `outstanding.md`): a
    release-kickoff check that every umbrella issue milestoned for the next release has an open PR or an owner
    exception.
- **Status for Overdrive** lives on the umbrella issue; the owner relays it. Nothing in this plan changes Overdrive's
  repository.

## Impact

- **Robot, console, pulse:** EA-2a reports a refused prefetch discovery that today looks like an empty result. That is
  an intended robot-path behaviour change. Everything else adds a path, a mode or a defaulted collaborator, with the
  host defaults pinned.
- **Research integrity:** EA-1 and EA-3 make an embedded agent's construction reproducible, with no ambient settings
  and no background ordering. That is a step toward paired replays, the candidates list's reason for the ranking.
  Nothing here makes a claim.

## Review record (v1 → v2, 2026-12-19)

The three lenses ran in parallel on v1, read-only; two of them probed in scratch trees. All three returned NOT READY.
Every finding was dispositioned FOLD and is folded above, with cross-confirmed findings first.

| Finding | Lenses | Fold |
|---|---|---|
| "Reads no env or `data_home()`" is false for the stores EA-1 builds; EA-2's read ban is red on day one; `AgentFactory` poisons the closure's root | all three (BLOCKER) | G5 measured; Q1 → a new module; Q7 and Q8 added; EA-2 bans modules, and EA-1's run-time tripwire guards reads |
| The thread restarts through `on_session_start` and `_reload_concept_stores`, so the flag alone is inert | Executor, Wire (BLOCKER) | G2's cause corrected; EA-3 is a hub mode that every revival path honours; the guard covers the full lifecycle |
| "Bit-identical by 1.4.0" is overclaimed, and EA-5's guard cannot pass while the capture stamp stays on the wall | Architecture (BLOCKER), Executor, Wire | claim withdrawn; EA-5's byte guard is `xfail(strict=True)` pending A-post, with a live id-sequence guard and named limits |
| Candidates item 3 pre-decided Q2 | Architecture, Executor | item 3 reworded; Q2's strict default listed first |
| The robot-path swallow fix was tied to EA-1 | Architecture | now EA-2a, with no dependency, in 1.3.7 |
| Containment and the WORKSPACE section dropped from A4 | Architecture, Wire | placed in §What it does not own; `tools.base` noted as inside the closure |
| `build_bio_stack` not considered; no omitted-components table; the wrong brief | Architecture | §Motivation; runtime-tools.md, plus one world-integration.md line |
| An invented #1361 placement for `causal_link` | Architecture | moved to the A-post stamp half, as a question to #1361's owner |
| Required arguments with no reader (`id_source`, `base_seed`, `perceived_time`) | Architecture, Wire | each added in the slice that consumes it; `perceived_time` held for B1 with D-WC7's test |
| Q3's counter duplicated `capture_seq`, and `:` ids broke the `[:8]` renders | Wire | Q3 derives the id from `_capture_seq_next`, counter first |
| Q4's queue bound and drop mode unstated | Executor, Wire | stated; an overflow is counted and returned |
| `load(home)` had a second home source | Wire | `save()`/`load()` use the construction home only |
| The home refusal needed the banned `data_home()` read | Executor | dropped; the host owns its home |
| EA-2's blind spots (`__import__`, `getattr`, function-body imports) | Executor | named |
| Ownership not durable | Architecture | umbrella issue opened now; idle trigger at the 1.3.8 kickoff |
| §Impact said "none" despite EA-2a | Architecture | stated |
| G-ids collided with the backlog's M-numbers | Architecture | renamed G1–G5 |
| Q5 re-asked what #1686 settled | Architecture | cites #1686; narrowed |
| EA-6 lacked the danger-tracks-only rule | Architecture | added |
| The "reconciled each release" rule had no check | Architecture | dropped; status lives on the umbrella issue |
| Stale lines in candidates §A4 ("Venue", "Overdrive's plan still gets its own review") | Wire | edited in this diff |
| The prefetch fix's upstream handler and the `lint_cut_before_redact` pin unnamed | Wire | named |
| EA-4 missed the driver's existing `monotonic=` seam | Wire | EA-4 builds the driver now |
| No route for the `memory.*` settings into the embedded build | Wire | `memory_settings` is a required value |

### Delta round (v2 → v3, 2026-12-19)

Two readers ran: Executor and Wire integrity together, and Architecture. Both were scoped to the v1→v2 delta under the
stop rule, and both returned NOT READY. The findings converged on v1's closure question, one level down, rather than
opening new failure modes, so the rounds continue. Every finding was dispositioned FOLD.

| Finding | Reader | Fold |
|---|---|---|
| A module ban that follows function-body imports reaches every banned module (`maxim/__init__`'s `__getattr__` → `api`, and others), so Q1's "clean root" held only for load-time imports | both (BLOCKER) | **measured**: the stores' load-time closure is clean apart from `tools.base`, and `agent_factory` adds only `config_loader`. EA-2 is now a load-time ban, a run-time `sys.modules` test over the lifecycle, and the read tripwire. Q1 now keeps the constructor in `agent_factory.py` with one lazy import and one set of store builders. |
| EA-2a named a handler chain that does not exist (`prefetch_file_contents`); two more DEBUG catch-alls swallow the refusal | Executor/Wire | the real chain and all three handlers named |
| Q8: the env knobs apply on top of every passed config at about four builders, plus bare `NAc()` and the #889 harnesses | Executor/Wire | `from_env(base)`; `config=None` unchanged; the migrating sites listed and pinned; new `reward_bias_disabled` field |
| EA-1 had no value for the hub's own env reads, or for ATL's strategy | Executor/Wire | `hub_settings`; `memory_settings` covers ATL |
| A `strength` strategy before EA-6 raises `ExperienceClockStalled` at session end | Executor/Wire | refused until EA-6 |
| Q3's padded format made every `[:8]` render alike, and the id was minted before the seq was assigned | Executor/Wire | unpadded, seq first, from the assigned or reserved seq |
| Wording still settled Q7 | Architecture | conditional everywhere, including the roadmap |
| `causal_link` placed on A-post by wording | Architecture | unplaced; a question to both owners |
| The hub-mode invariant was routed to the wrong brief | Architecture | bio-memory.md |
| v1's "what M4 does not show" caveat was deleted | Architecture | restored under G4 |
| The README overstated the placement; the roadmap's estimate covered the wrong slices | Architecture | both fixed |
| The idle trigger had no check, and gave the merge-train session a duty | Architecture | the owner names the holder; backlog row M111 |
| No `src/` caller and no public-API status named | Architecture | private until EA-6, capability not a host path, stated |
| Q7's class names were wrong | Executor/Wire | `EscalationLearningBridge`, `FearCircuitBridge`; existing `persist_path` noted |
| EA-3's mode could be confused with the existing deferral flag | Executor/Wire | named distinct; parity pin |
| EA-5's `record=` door would re-id pre-built records | Executor/Wire | typed refusal of a foreign id |

### Delta round 2 (v3 → v4, 2026-12-19): rounds stop here

One reader covered all three lenses, scoped to the v3 folds under the stop rule. It found **no BLOCKER**, and it
verified the measured closure, the prefetch handlers, the settings fields, the strength refusal and the Q7 classes on
disk. It found three SHOULD-FIX and two NITs, all FOLD, all folded:
- **Q8 contradicted itself and miscounted the config sites.** Layering now stays in `__init__` for every config,
  behind one opt-out, with the counts corrected.
- **The G4 caveat broke the table.** It is moved below the table.
- **M110 is claimed by open PR #2012.** This plan now uses M111.
- **NIT: the filesystem trace was too broad.** It now traces writes only.
- **NIT: a missing prefetch link.** `prefetch_for_input` and its fallback are now named.

**Why no further round.** The rounds converged: blockers went from three, to one, to none, each narrower than the
last, and the last round's findings were corrections to facts that round had itself checked. CLAUDE.md does not owe a
further round for a docs-only touch-up. That does not apply to the Q8 fold, which changes a design recommendation, so
**Q8 is put to the owner as a decision, and EA-1's code review re-reads it** before any `src/` lands.
