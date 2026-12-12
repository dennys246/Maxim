# #1227 approach note: bind the call's identity at the boundary

Status: v7, design pass CONVERGED (2026-11-29, gates lane). The owner decisions are settled: (a) on all of I1–I10
(§6).
- Six adversarial passes, each folded (§7): 1 (2 DO-NOT-BUILD, 7 SHOULD-FIX, 6 NIT), 2 (1 DO-NOT-BUILD, 3
  SHOULD-FIX), 3 (2 SHOULD-FIX, 4 NIT), 4 (2 SHOULD-FIX, 3 NIT), 5 (1 SHOULD-FIX, 3 NIT) and 6 (CONVERGED, 2
  NIT).
- Every pass narrowed the same two classes, where identity comes from and how far a role scope reaches, so the
  passes converged rather than diverged. No code until the owner decisions in §6 are settled. It is the prerequisite
for B0b ([baseline_floors_b0.md](baseline_floors_b0.md) §B0b), which the T1-16 63d attribution re-run waits on.
The decisions here are named **I1–I10** so they do not collide with B0's owner decisions A–D.

## 1. The defect, as measured on main (read-only map, 2026-11-29; every claim checked by pass 1)

`RequestContext.agent_id` (`utils/http.py`) is the only call-level identity. On the sim's main path it is
wrong even where the boundary binds it.

**How the AUT's own calls lose the id.**
- `orchestrator._run_sim_aut` (was `_aut_worker`, moved by #1840 PR 7) binds `context_scope(agent_id=<aut id>)` on `sim.aut`.
- The AUT's planning calls run in `runtime/worker_pool.py`: an executor, a dispatcher, `_wait_then_dispatch` and
  `prefetch-early` threads. None of them copies the context.
- The job `LLMWorker._process_request` sends `request_context={"agent": "llm_worker"}`.
- `_call_llm_with_timeout` then **re-binds the contextvar from that dict**. The router and the peer backend also
  normalize the same dict again, with the dict winning.
- `_normalize_request_context`: any non-None dict wins, and a dict with no agent key blanks a bound scope.

**Class constants stamped as the id.** ExecAgent's `"exec_agent"`, `"llm_worker"`, the roundup's
`"sim_roundup"`.

**Unbound callers.**
- Threads: `sim.dm`, `sim.sub_aut`, `console.talk.<id>`, `maxim.agentic`, ExecAgent's worker, `LLMWarmup`,
  `ConcurrentExecutor.execute_batch` (no production caller).
- Loop entry points: `api.py`, `cli.py`, `interactive.py`, `minecraft_harness.py`.
- **Main-thread work before any scope:** `generate_scene_manifest`, `run_generative_campaign`,
  `run_precampaign_turns`, `_warm_aut_router`, and, most important, the AUT's imagination designer's
  pre-trigger (`aut_imagination_trigger.process_manifest(scene_id="pre_trigger")`; the fixture path in
  `fixture_orchestrator.py` does the same). That is **AUT cognition on the main thread**.

**Readers that read different things.**
- The cloud audit (`router._emit_cloud_audit`) reads the raw dict `"agent"` key.
- The peer events, `dispatch_exhausted*` and `X-Maxim-Agent-Id` read the normalized context.
- `InstrumentedExecutor` reads `current_context()`.
- `sim_logger._current_agent_id` is a second contextvar.
- `sim_log` tags `[AUT]`/`[ORCH]` from the thread name, a third carrier.
- `LLMWorker._record_usage` writes the label as the energy record's `mode`.

**Cost.** Nothing attributes COST by agent; `call_accounting` is per router serial, which is what B0 relies on.
The harm is mislabelled records, plus the missing per-role tag that B0b needs.

## 2. Why not existing infrastructure

The serial accumulator (`models/language/call_accounting.py`) tells which router served a call. It cannot tell
whose cognition asked, and B0's passes showed why that matters: a mis-wired slot (#1228) puts AUT work on the
narrator's router, where no per-router check sees it. The contextvar is the right carrier: the router's helper
thread already copies it, and the peer backend reads it. It lies only because non-boundary writers set it and
some hops drop it. So the fix is to the carrier's write rules, plus one new key in the existing accumulator. No
new mechanism.

## 3. The shape

1. **Three fields, separate owners.**
   - `agent_id`: who. Bound by the run or thread boundary.
   - `role`: whose cognition. A closed `CallRole` enum, bound by the COMPONENT that owns the LLM client (item 2).
   - `component`: which code path. The request dict's legacy `"agent"` / `"agent_id"` keys feed `component` and
     can never set `agent_id` or `role`.
   - `_normalize_request_context` returns the bound context with only the dict's non-None `request_id` / `lane`
     / `session_id` / `component` layered on, and keeps the bound `parent_request_id`.
2. **Role is bound by the component, not the thread (pass 1 DNB-1; decision I6).**
   - Every LLM client component takes a required keyword-only `role: CallRole`, next to its router, and binds
     `role_scope(role)` around each router call. A forgotten role is a `TypeError`, not a silent default.
   - AUT side, #1228's slot list: the LLMWorker, the FearAgent gate, Entity/ImaginationDesigner, the sub-sim
     agent, ExecAgent's slot.
   - Narrator side: the narrator, the DM runtime, the scene manifest, the campaign runners, the roundup.
     B0's decision D keeps world generation narrator.
   - **Function-shaped callers bind the role at the call itself** (pass 2 DNB-A), because no constructor can
     carry it. Every one is a narrator caller: `narrator.generate_scene_manifest`, `plan_arc_bridge`'s
     `generate_json`, `DMRuntime._classify` and `report.analyze_simulation`. The orchestrator's
     `MaximAgent(shared_router=llm_router)` is a component with `role=narrator`.
   - **A `role_scope` wraps exactly ONE router-call expression** (pass 3 F2): never a function body, a
     campaign runner or a thread. A component's `role_scope(self.role)` always binds, `unattributed` included,
     and an inner `unattributed` is never filled from an outer scope (`UNATTRIBUTED` is a real enum value, never
     `None`). So a missed site really is `unattributed`, never an inherited `narrator`.
   - **The runtime backstop** (pass 4 SF-2): the router enforces "one scope, one call" itself, so the rule does
     not rest on the lint.
     - Each `role_scope` entry stamps a fresh token: a mutable `_RoleToken` object, shared by reference, as the
       cancel Event already is. The contextvar holds a REFERENCE to it, never a "claimed" flag (pass 5).
       `_complete_text_abandonable` and the LLMWorker both run the dispatch in a `copy_context()` copy, so a
       claim written to a contextvar there never reaches the scope's own context. Pass 5's probe of that shape
       printed `['narrator', 'narrator']`.
     - The router claims the token at the top of `_complete_text`, the one dispatch entry, with an atomic
       test-and-set under the token's own lock (pass 6 NIT-A).
       - The claim runs in the owner's context, before the abandonable copy. Every early return (yield, offline
         refusal, disabled, cost ceiling, the D12 lock timeout) therefore still spends the token.
       - The verdict (the role, or `unattributed`) goes in a per-dispatch contextvar set before the copy, and
         `_complete_text_locked` counts from it.
       - A token handed to the router is always spent. So a thread that inherits the reference (a 3.14
         free-threaded build, or an explicit copy) cannot later launder the owner's role.
     - A second public-entry dispatch under an already-claimed token is counted `unattributed`, which B0b
       refuses.
     - Retries and fallbacks inside one public entry share it. Pass 5 checked that each public method calls
       `_complete_text` exactly once and that provider fallback stays inside one `_complete_text_locked`, so a
       legitimate single call is never double-claimed. A worker timeout re-submit re-enters
       `_call_llm_with_timeout` under a fresh scope, so it gets a fresh token. A wrapped helper that calls the
       router twice therefore refuses rather than inheriting the role.
     - **Red tests:** a `role_scope` around a helper that calls `router.generate` twice, run (a) from an
       unmarked thread (the abandonable helper path), (b) under `mark_abandons_on_stop` (inline) and (c) through a
       helper that copies the context per call. Each counts the second dispatch `unattributed`. As built, the
       claim sits at the top of `_complete_text` in the caller's own context, so a contextvar flag would also
       spend in (a) and (b); only (c), the shape pass 5 probed, tells the by-reference token from a flag, and the
       deletion control turns exactly (c) red (build finding, 2026-11-29).
   - The §3.9 lint accepts exactly two `role_scope` body shapes:
     - one `Call` to a public `LLMRouter` method name (or `_complete_text`, for `research_agents.py`'s
       `WriterAgent._generate_prose`, which is off the sim path; pass 5 NIT-1) on a Name/Attribute receiver, with no `Call` in the
       receiver chain or the arguments (build the prompt before the `with`);
     - exactly `ctx = contextvars.copy_context()`, for the allowlisted copy sites. An allowlisted copy is run
       exactly once, and a requeue re-enters the scope, never a stored `Context` (pass 6 NIT-B). A unit test
       asserts that `_resubmit` goes through `_call_llm_with_timeout`. The LLMWorker binds its role
       around its `copy_context()`, which the executor's `ctx.run` then carries.
   - **Per-instance roles** (pass 3 NIT-2): the role is set per instance, not per class.
     - `aut_llm_worker` and the sub-sim's worker (`tools.py`) are `aut`; `orch_llm_worker` is `narrator`.
     - ExecAgent's own `LLMWorker` (built in `on_start`) takes ExecAgent's role.
     - A class whose `llm` parameter no caller passes (`ToolPainBridge`) needs a role only when `llm` is given:
       `role` is validated as required-if-`llm` at construction.
   - The innermost scope wins, so the designer's pre-trigger on the main thread is `aut` whatever thread runs
     it. A designer mis-wired to `llm_router` then shows as an `aut` call on the narrator's serial, and B0b
     refuses it.
   - **Why the component and not the router handle.** A role-bound router view (`router.for_role(...)`) would
     move the role and the serial together at the wiring site, so a #1228 mis-wire would flip both and stay
     invisible. A role bound by the component that does the thinking is independent of which router it was
     handed. That independence is the information B0b needs.
   - **The LLMWorker is a router holder, not the thinker** (pass 3 F1). Handing the AUT loop the narrator's
     worker (`llm_worker=orch_llm_worker`) would flip the role and the serial together, as a router view
     would. So the role gets a cross-check from a source the worker does not control: the loop seam's
     `agent_id`, which the run boundary binds and the job captures at enqueue (§3.4). The accumulator key is
     (serial, role, agent_id), and B0b refuses any call whose `agent_id` is the AUT's but whose role is not
     `aut` (§3.7). **The AUT's id has one source** (pass 4 SF-1): the orchestrator's `_aut_agent_id` is the same
     variable passed to the loop seam's `identity=`, and the build stamps it into the provenance record that
     B0b reads. No second lookup is made (not substrate telemetry, not a memory hub). The reverse, the
     narrator's id with role `aut`, is legitimate: the designer's main-thread
     pre-trigger is AUT cognition on the orchestrator's thread. A unit test pins the worker swap.
   - Residual (named, not closed by the rule): one site that is mis-wired AND given the wrong role literal at
     the same time, on a thread whose `agent_id` is not the AUT's (`FearAgent(llm=llm_router, role=NARRATOR)`
     for the AUT's gate on the main thread). The composed gate's independent oracle (§3.9) catches it, for
     the arms the harness drives.
3. **No re-binding from a dict.** `_call_llm_with_timeout` stops calling `set_context` with the dict-derived
   context. Its executor already runs `copy_context()`.
4. **Capture at enqueue.**
   - The LLMWorker binds its OWN role inside `_call_llm_with_timeout`, so ExecAgent's synchronous
     `generate_json_direct` path (outside the queue) is covered too.
   - `LLMWorker.submit_context`, on the loop's thread, captures the current `RequestContext` (never a
     `contextvars.Context`) into a new required `LLMRequest` field (`compare=False`; the class is
     `order=True`).
   - Each pool job enters a fresh `context_scope(captured)`.
   - `_resubmit` / `requeue_request` / `requeue_last_request` / `retry_with_timeout` reuse the captured value
     and never re-capture. Concurrent re-entry is safe because a `RequestContext` is a value, and each run gets
     its own token.
5. **The loop seam binds `agent_id` (decision I9).**
   - `run_agentic_loop` / `run_loop_stack` take a required keyword-only `identity=` (`agent_id` ONLY, never a
     role; pass 2 DNB-A) and bind it for the loop's thread. That covers `api.py`, `cli.py`,
     `interactive.py`, `minecraft_harness.py`, `sim.aut`, `sim.sub_aut`, `maxim.agentic` and `console.talk`
     at one seam.
   - The orchestrator's main thread binds `agent_id="sim_orchestrator"`, with no role.
   - `sim.dm` binds its `agent_id` at its start (the DM runtime is a narrator component with its own `role=`).
     `agent_pool` binds the NPC's id and its turn's role `npc`.
   - Warmup needs nothing: `router.warmup` → `_warm_default_backend` calls the backend directly. It never reaches
     `_complete_text` or the accumulator, and a test pins that `router.warmup()` leaves `call_accounting`'s
     snapshot unchanged (pass 2 SF-A).
   - ExecAgent's long-lived worker binds per task from its owning agent, never from a start-time snapshot.
6. **An unmarked call is named, never blank.**
   - A call with no bound scope, or a bound scope with no role, normalizes to `role=unattributed`,
     `agent_id="unattributed"`.
   - `RequestContext.__post_init__` rejects a `role` outside `CallRole`.
   - The role is read ONCE per dispatch, in `router._complete_text_locked` (where the accounting sits; every public
     method reaches it through `_complete_text`, inline or abandonable) with the copied context, and enters `call_accounting`'s key as (serial, role, agent_id) next to `record_start` /
     `record_outcome` (decision I8). It is the same accumulator B0 holds strongly, so a collected router's
     counts survive.
7. **B0b's refusal rule, pinned (decision I7).** Inside the B0b window, which opens at
   `capture_start_provenance`:
   - an `unattributed` call on ANY serial refuses the claim (pass 2 DNB-A). Every missed site therefore fails
     closed, and that refusal, not the convention, is the guard;
   - on the AUT's serial, every call must be `role=aut`, and any other role refuses;
   - an `aut` call on any other serial refuses;
   - a call whose `agent_id` is the AUT's with any role other than `aut` refuses (pass 3 F1);
   - **not vacuous** (pass 2 SF-C): the claim also needs `aut_router is not llm_router` and at least one
     dispatch at exactly the key (AUT serial, `aut`, the stamped AUT id) with `outcome == "success"` and a
     `ServedCall` (pass 3 NIT-1). Pass 4 SF-1: that proves the id B0b compares with is the id the loop actually
     carried;
   - "an `unattributed` call" means **role** `unattributed`, never `agent_id == "unattributed"`. The main
     thread's pre-loop router-calling blocks (`generate_scene_manifest` and the others) each get their own
     `context_scope(agent_id="sim_orchestrator")`, inside the helper Rule T extracts anyway (maxim-e6's option
     1a, 2026-11-29). That avoids re-indenting the roughly 1,680-line body. A pre-loop site missed this way
     carries `agent_id="unattributed"` but keeps its component-bound role, so B0b's verdict does not change.
     The composed gate asserts that no main-thread call is unbound;
   - **a colliding AUT id** (an adopted AUT named `sim_orchestrator`, an NPC id or `unattributed`) stamps
     `not_established` with a typed reason when the window opens (pass 4 NIT). Otherwise the record stamps `not_established`. A
     Minecraft AUT (`shared_router=None`) or a router-bypassing AUT claims nothing;
   - no role is exempt. Warmup is simply not counted (§3.5);
   - the window closes at B0's end snapshot. The roundup (`analyze_simulation`, from `sim_teardown`) is
     `narrator` wherever it falls, so its placement cannot change a verdict; the build records which side of
     the snapshot it lands on (pass 3 NIT-4).

   This replaces v1's "can refuse".
8. **One reader of record.**
   - The cloud audit, the peer events, `dispatch_exhausted*`, the header, `InstrumentedExecutor` and the energy
     record all read the normalized `(agent_id, role, component)`.
   - `sim_logger._current_agent_id` and `sim_log`'s thread-name tag derive from the RAW `current_context()`
     (decision I4), so a log line never shows an id the call did not carry.
   - `utils/cloud_redaction` does not key on identity, and its `record_dispatches` contextvar is untouched.
9. **Enforcement, mechanized.**
   - **An AST lint over `src/` and `scripts/`, resolving aliases and refusing `getattr` on `utils.http`.** It
     covers every identity write: `set_context`, `context_scope`, `role_scope`, `new_request_context`,
     direct `RequestContext(...)`, `dataclasses.replace` on one, `_current_context.set`, an explicit
     `context=` to `http.*`, and `copy_context` / `Context.run`.
   - Its allowlist entries are `(file::symbol, role literal)`, and the lint checks the role argument is that
     literal and that every `role_scope` body is a single router-call expression. The two `copy_context` sites (`llm_worker`, `router`) are allowlisted.
   - A test proves that no request-dict key changes `agent_id` or `role`.
   - **The composed red gate** (pass 2 SF-B):
     - It drives `start_simulation_mode` with two REAL `LLMRouter`s, each with an injected recording backend.
       `_orch_harness.FakeRouter` overrides `generate_json` and would never reach `_complete_text_locked`, so
       the harness needs a rework, which is in the estimate.
     - It asserts against `call_accounting.snapshot()`.
     - Its oracle is independent of the role literals: every recorded call's bound role must match the
       harness's prompt-marker classification (`FakeRouter.classify`'s roles), with zero unsorted and zero
       `unattributed` calls.
     - It is `xfail(strict=True)` on main first.

## 4. Every input the identity consults, and how it could lie

| Input | How it could lie | Closed by |
|---|---|---|
| Request dict keys | override or blank the bound id (today) | §3.1: they feed `component` only; only non-None fields layer |
| A worker-side `set_context` | re-binds from the dict (today) | §3.3, plus the lint (§3.9) |
| A hop with no copy | the pool, the threads (today) | §3.4/§3.5. A miss is `unattributed`, which refuses B0b on any serial (§3.7) |
| A function-shaped caller | no constructor to carry a role | it binds the role in its body (§3.2); a missed one is `unattributed` and refuses |
| A role literal that is wrong | a component tagged with the other side's role | an `aut` tag off the AUT's serial refuses; a double mistake is caught by the gate's oracle (§3.9) |
| A swapped LLMWorker | the role and serial flip together (pass 3 F1) | the AUT's `agent_id` with a non-`aut` role refuses (§3.7) |
| A broad role scope | a missed site inherits `narrator` (pass 3 F2) | one router call per `role_scope`, linted; an inner `unattributed` is never filled (§3.2) |
| An AUT that makes no LLM calls | B0b passes vacuously | §3.7: needs one completed `aut` dispatch and distinct routers |
| Warmup | an exemption any writer could claim | none exists: warmup is not counted (§3.5) |
| The thread a call runs on | AUT cognition on the main thread is tagged narrator (pass 1 DNB-1) | §3.2: the component binds the role |
| A boundary that forgets `role=` | `role=None`, neither `aut` nor `unattributed` | a required kwarg; `None` normalizes to `unattributed`; the enum is validated |
| A non-`aut` role on the AUT's serial | passes B0b's old wording (pass 1 DNB-2) | §3.7 refuses any non-`aut` role |
| A mis-wired component | the #1228 class | an `aut`-tagged call on the narrator's serial refuses (§3.7) |
| A nested scope | an inner scope replaces the outer | the innermost wins by design; only allowlisted `(symbol, role)` writers can bind |
| Lint evasion | aliases, `RequestContext(...)`, `replace`, raw `.set`, `context=`, stale snapshots | the AST lint covers each form (§3.9) |
| An agent id that collides | an adopted AUT named `sim_orchestrator`, an NPC id or `unattributed` | `not_established` with a typed reason at window open (§3.7) |
| A second source for the AUT's id | B0b compares with an id the loop never bound (pass 4 SF-1) | one variable feeds `identity=` and the provenance stamp; the non-vacuous key proves it (§3.7) |
| A scope around a helper or wrapper | a multi-call helper inherits one role (pass 4 SF-2) | the router's token claim counts a second dispatch `unattributed` (§3.2); the lint's two shapes |
| Router bypasses | `simulation_generator`, `interactive.LLMAgent`'s direct `backend.complete` | out of scope; B0 names them, and they carry no serial |
| A remote `X-Maxim-Agent-Id` | arbitrary text | nothing reads it today; recorded as untrusted |
| Counting per normalize | normalize runs several times per call | counted once per dispatch (§3.6) |

## 5. Contract changes

- **Persisted meaning changes**, needing the persistence brief's checks and a `changed` changelog fragment:
  - The cloud audit (JSONL, no root `_format_version`): `agent` becomes the bound id; `role` and `component`
    are added. Per-line records follow the envelope rule in persistence-config.md §3.
  - `ActionRecord.agent_id` / `actions.jsonl`: `None` becomes `"unattributed"`.
  - The `call_accounting` snapshot key gains the role.
  - The sim JSONL `agent_id`, under I4.
- **`RequestContext` CC3: path (b).** It becomes `SHAPE-FROZEN at 1.0 (CC3)`. An `extra` dict would be a new
  channel a request dict could write identity through.
- **Test pins that change on purpose:**
  - `test_maxim_peer_backend.py::test_explicit_dict_still_wins_over_contextvar`, and its legacy-key tests;
  - `test_llm_worker_cancellation.py`'s Plan 4 A.2 block (the pool binds `npc-mother` now);
  - `test_backend_error_taxonomy.py`'s normalize tests (legacy key, precedence);
  - `test_router_typed_exceptions.py`'s `dispatch_exhausted` agent assertion and its `request_context`
    forwards;
  - `test_llm_worker_pool.py::test_normalize_request_context_surfaces_session_id`.
- **Fences and Rule T (decision I5):**
  - `start_simulation_mode` is fenced by maxim-e6's SimRun line.
  - `run_agentic_loop` / `run_loop_stack` are fenced by maxim-3b's loop line.
  - `AgenticRuntimeMixin._start_agentic_runtime` (agentic_runtime.py, which builds an `LLMWorker`) is pinned
    too.
  - All three are pinned over 200 lines, so each edit pays touch-it-shrink-it.
  - maxim-3b's drafts #1857 (deletes `interactive.py`) and #1860 (the Minecraft change) touch two loop-seam
    callers, so they join the `fenced:maxim-3b` ask.
  - **maxim-e6 answered 2026-11-29: (a), build on main** for the constructor `role=` sites and the
    `_aut_agent_id` stamp, with option 1a for the main-thread scope (§3.7). Terms:
    - the Rule T extractions follow the SimRun note's shape (`orchestrator_simrun_approach.md` §3, §4 rule (d)):
      frozen bundles unpacked into the existing local names, sub-builders of 200 lines or fewer,
      function-local imports moving with their block, helpers named after the block, and a
      `NEW_PRE_SLICE_MODULE_FUNCTIONS` entry for each;
    - e6 reviews the `orchestrator.py` diff as fence holder before READY (one round);
    - the orchestrator golden stays byte-identical, or it gets a fixture-only `--regen` commit that names the
      changed arms;
    - the provenance stamp reads the ADOPTED id when a template is adopted, not the `"sim_aut"` fallback.
  - **maxim-3b answered 2026-11-29: (b), wait.**
    - #1857 (READY) deletes `interactive.py`, so that caller is not touched.
    - #1860 retargets to main once #1857 merges. The ETA for both is about a day, gated on the owner's merges.
    - The seam is `bootstrap.run_loop_stack`: every caller but the sub-sim AUT and the orchestrator AUT uses it
      (`scripts/loop_stack_ledger.json`). `identity=` becomes a required keyword there and is forwarded.
    - `scripts/lint_loop_stack.py` bans `**` splats and aliases, so each caller states `identity=` explicitly.
    - 3b's coming #1844 PR touches `api.py::run`'s call and `loop_request._submit_request`; whichever lands
      second rebases.
  - Estimate: 450–650 `src/` lines, plus the AST lint in `scripts/` (about 250), plus the harness rework.
    Under I10(a), add test churn: 58 test files call the loop and 22 construct `LLMWorker` / `FearAgent`.

## 6. Owner decisions (asked together; the strict option first)

**Decided 2026-11-29 (owner): option (a) on every decision, I1–I10**, including I10(a) (a required `role=`) and
I5(a) (one PR, with `fenced:` asks to maxim-e6 and maxim-3b before any code).

- **I1, precedence.** (a) The bound scope always wins; dict keys become `component`. *Recommended.* (b) A dict
  may set the id when nothing is bound, which fails open.
- **I2, an unmarked call.**
  - (a) `unattributed`, counted per (serial, role), and B0b refuses on it on ANY serial (§3.7).
    *Recommended.* With that rule it is as strict as (b) for every claim, and it does not abort runs that
    claim nothing.
  - (b) Raise in a run that claims B0b. That gives a typed abort, which is not data.
- **I3, roles.** (a) A closed `CallRole` enum (`aut`, `narrator`, `npc`, `agent`, `unattributed`; no `warmup`),
  validated; additions only by PR. *Recommended.* (b) Derive the role from `agent_id`, which fails open on
  collisions.
- **I4, the logger carriers.** (a) `sim_logger` and `sim_log` derive from the raw `current_context()`, so there
  is one carrier. *Recommended.* (b) Leave them out of scope.
- **I5, PR shape.**
  - (a) One PR. The defect lives in the composition (D43/#590). The work needs `fenced:` asks to maxim-e6 and
    maxim-3b first, and pays Rule T in both pinned functions. *Recommended.*
  - (b) Split the carrier and the lint from the bindings and consumers.
- **I6, where the role binds.** (a) The component, through a required `role=` (§3.2). *Recommended.* It
  closes DNB-1. (b) The thread, which fails open on AUT cognition off the AUT thread.
- **I7, B0b's rule.** (a) §3.7: only `aut` on the AUT's serial, `aut` only there, `unattributed` nowhere,
  and not vacuous. *Recommended.* (b) The
  old wording: untagged or misplaced-`aut` only. It fails open on a `narrator` tag.
- **I8, where the role is counted.** (a) In `call_accounting`'s key, as (serial, role, agent_id).
  *Recommended.* (b) A
  router-instance counter, which loses the counts of collected routers.
- **I9, where `agent_id` binds.** (a) The loop seam, through a required `identity=` that carries no role.
  *Recommended.* (b) Each thread starter, which repeats the work per site.
- **I10, the component's `role=` keyword.**
  - (a) Required. A forgotten role is a `TypeError` at construction, at the cost of the test churn in §5.
    *Recommended (strict).*
  - (b) Default `unattributed`. This is fail-closed only because B0b refuses `unattributed` everywhere, and it
    is caught later, at the claim, instead of at construction. It holds only because a component always binds
    its own role, `unattributed` included (§3.2).

## 7a. As built (2026-11-29, deviations from this note)

- **The lint's allowlist** is keyed `(file, qualname)`, with an exact count per write kind. A literal role is
  pinned per site in `ROLE_SITES`, `(file, qualname)` → `(member, count)` (review round 1, SF-3; the count
  added by #1879). `self.role` / `self._role` sites are pinned by their constructor's type check. The constructor
  call sites are pinned too (#1879): every def with a `CallRole`-annotated parameter, plus `ROLE_KEYWORDS`
  (`create_full_agent`'s `fear_role`), is watched; a `role=CallRole.<M>` literal is pinned in `ROLE_CTOR_SITES`,
  `(file, qualname, callee)` → `{member: count}`, and any other role expression (a forwarded role) fails closed
  unless `ROLE_CTOR_PASSTHROUGH` lists it with a count and a reason. A role passed positionally or hidden in a
  splat is refused. Watched constructors also include a CallRole dataclass field, a subclass of a watched class
  and a module-level alias (`AgenticMaximAgent = MaximAgent`); a constructor used as a value
  (`ROLE_CTOR_VALUES`) and a `.role` write outside its `__init__` (`ROLE_ATTR_WRITES`) need a reviewed entry.
- **`sim_agent_context`** is a no-op that ignores its argument, the shape CLAUDE.md warns about. It is kept only
  to avoid de-indenting inside pinned `start_simulation_mode`, and it is removed by the SimRun line
  (`orchestrator_simrun_approach.md` P0), not here.
- **`LLMRequest.identity`** defaults to `None` rather than being required. A request built outside
  `submit_context` carries no capture and is `unattributed`, which fails a B0b claim closed. That spares
  churning every hand-built `LLMRequest` in tests.
- **`_normalize_request_context`** layers the dict's fields on truthiness, so `""` does not layer, which is
  stricter than "non-None". `component` prefers `component`, then `agent`, then `agent_id`.
- **The pool job's re-entry** is `LLMWorker._run_request`, a wrapper around the unchanged `_process_request`,
  so the long function keeps its name in `release_gates.json`'s debt snapshot.
- **The loop seam's scope** is `bootstrap._loop_identity_scope`, so the identity lint never names
  `run_loop_stack` as a string, which `lint_loop_stack` counts as a dynamic lookup.
- **ExecAgent's long-lived worker** binds per task (`ExecAgent._propose_goal_as_owner`), and the roundup
  (`sim_teardown`'s `analyze_simulation`) binds `sim_orchestrator`, so no main-thread call is unbound (review
  round 1, Executor SF-4 and NIT 3).
- **The primitives live in `utils/call_identity.py`**, not `utils/http.py` (review round 1, architecture DNM-1):
  every thinking component names its role, and the router claims one on every dispatch, so they must not pull
  `httpx` into the router's import closure, which the atonia observer's closure gate forbids. `http.py`
  re-exports `CallRole` and `UNATTRIBUTED_AGENT_ID` for readers. `call_identity.bound_agent_id` is the one
  "bound id or `unattributed`" rule.
- **One logger carrier** (review round 1, SF-4): the legacy `sim_logger._current_agent_id` contextvar is
  removed. `sim_agent_context` stays as a stateless no-op at the orchestrator's two `with` sites, because
  de-indenting them inside pinned `start_simulation_mode` would cost rule T the whole block.
- **New persisted key** (review round 1, SF-5): `report.json`'s `provenance.aut_agent_id`, the adopted AUT id
  (`orchestrator._stamp_aut_agent_id`). `PROVENANCE_SCHEMA` stays 2, since the key is additive. B0b projects it
  (`scripts/_provenance.py::sim_evidence`) and decides any schema bump.
- **Left to B0b's own build:** the claim verdict (§3.7), the colliding-id `not_established` stamp, and
  persisting `call_accounting`'s `identities` into `report.json` (today `serving_provenance` copies only
  `entries` and `counts`). This PR provides the record; B0b reads it.
- **Research mode** (`research_agents.py`) binds `CallRole.AGENT`, and the foundry's `EntityDesigner` binds
  `NARRATOR` (world assets).
- **`AgentPool.run_round`** reads the caller's `session_id` on its own thread and passes it to
  `AgentPool._scoped_turn`, because the pool threads copy no context.

## 7. Findings, folded

Pass 6 (CONVERGED):
- **NIT-A** (an unclaimed token could be inherited and claimed later): the claim moves to the top of
  `_complete_text` (§3.2).
- **NIT-B** (a stored `Context` run twice): the one-run rule and its test (§3.2).
- Probe: `scratchpad/p6/probe.py` printed `['narrator', 'unattributed']` on the abandonable and inline paths,
  `['aut', 'aut']` on the worker shape, and `['narrator', 'narrator']` with pass 5's contextvar claim (the
  deletion control).

Pass 5:
- **SF** (a contextvar claim is lost in the router's `copy_context` path): §3.2, a shared `_RoleToken` with
  an atomic test-and-set, plus two red tests.
- **NITs:**
  - the private `_complete_text` entry: §3.2's lint shape;
  - the `other` bucket's keys and window delta: pass 4's NIT line;
  - on 3.14 free-threaded builds (`sys.flags.thread_inherit_context`), threads DO inherit contexts, so
    nothing may rely on a thread starting unbound. The verdict does not change, because the refusal keys on
    the role and the token is per scope.

Pass 4:
- **SF-1** (where the AUT's id comes from): §3.2, §3.7.
- **SF-2** (lint evasion by a helper or wrapper; the LLMWorker site): §3.2 (the runtime token backstop and the
  two lint shapes).
- **NITs:**
  - the colliding id: §3.7 and §4;
  - `unattributed` keys on the role, and the main-thread bind moves to function entry: §3.7;
  - the accumulator grows one key per distinct `agent_id` in a long-lived process. That is a bounded memory
    cost, accepted, and the build caps the distinct ids per serial with an `other` bucket that B0b refuses. Pass 5
    NIT-2: the stamped AUT id, `sim_orchestrator` and `unattributed` stay exact keys outside the cap; B0b judges
    `other` by its delta inside the window; and the cap is sized above a campaign's NPC roster, so a long-lived
    process cannot fill it and refuse every later window.

Pass 3:
- **F1** (a swapped LLMWorker flips the role and serial together): §3.2, §3.6, §3.7, I8.
- **F2** (a broad scope fills a missed site with `narrator`): §3.2, §3.9, I10.
- **NITs:**
  - a `success` outcome with a `ServedCall`: §3.7;
  - per-instance worker roles: §3.2;
  - the tools that never use `_llm` dropped, and the required-if-`llm` role: §3.2;
  - the window's close: §3.7.

Pass 2:
- **DNB-A** (`unattributed` / `narrator` off the AUT's serial passes; `identity=` re-introduces a thread role;
  function-shaped callers): §3.2, §3.5, §3.7, I2, I7, I9, I10.
- **SF-A** (the warmup premise was false): §3.5, §3.7, I3.
- **SF-B** (the gate cannot reach the counting site; no independent oracle): §3.9.
- **SF-C** (vacuous pass): §3.7.
- **NITs:** `_complete_text_locked` (§3.6); the LLMWorker role inside `_call_llm_with_timeout` (§3.4); the
  fences and estimate (§5).

Pass 1:

- **DNB-1** (a thread-bound role): §3.2, I6.
- **DNB-2** (B0b's rule): §3.7, I7.
- **SF-1** (where to count): §3.6, I8.
- **SF-2** (a forgotten role): §3.6, I3.
- **SF-3** (lint evasion): §3.9.
- **SF-4** (loop entry points and the main thread): §1, §3.5, I9.
- **SF-5** (the composed gate): §3.9.
- **SF-6** (contracts and pins): §5.
- **SF-7** (fences and size): §5, I5.
- **NITs:**
  - requeue: §3.4;
  - ExecAgent's worker: §3.5;
  - `ConcurrentExecutor`: §1, covered by the lint;
  - non-None layering: §3.1;
  - cloud redaction: §3.8;
  - the label collision: I1–I10;
  - the energy `mode`: §1, §3.8.
