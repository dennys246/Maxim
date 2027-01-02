# Public API stability — 1.0 contract

This page lists what is **stable** in pymaxim 1.0 and what is **experimental**. The contract is:

- **Stable** symbols: removal or rename is a breaking change. Argument names + types do not shift without a major-version bump. New keyword-only arguments with defaults are allowed.
- **Experimental** symbols: marked in the symbol's docstring header. Shape may shift in 1.x without a major-version bump. Use at your own risk; pin to a version if you build hard against them.

**Anything not listed on this page is not part of the public 1.0 contract** — it is fair game for changes in any future release. If you want a non-listed symbol elevated to stable, open an issue.

---

## Stable verbs (`maxim.*`)

| Symbol | Stable | Notes |
|---|---|---|
| `maxim.configure(...)` | ✅ | Logging + display settings. Keyword-only. |
| `maxim.run(...)` | ✅ | Blocking agentic-cycle entry point. **`model=` defaults to `None` since 1.3.8** (here and on `imagine()`, `campaign()` and `research()`, #2087): the cloud model or leader the user set up answers, else the remembered model, else `mistral-7b`. `goal` seeds canonical ingress but does not auto-stop the loop; `goal=None` installs no stdin reader. One call may be active per process. `robot` wakes the selected controller for direct motion and requires `headless=False`; full capture/vision/DoA remain on the CLI runtime. Its path-taking file tools (`read_file`, `write_file`, `edit_file`, `glob`, `search_code`, the git tools) refuse any path outside the run's workspace, `<home>/.maxim_workspace` (`home_dir`, default `~/.maxim`): not the process working directory, not the home's own stores and config (#1342). `bash` and `execute_file` are confined only by their working directory (a shell command, or the file's code, can reach any absolute path), and `maxim.run`'s passive mode refuses both. |
| `maxim.imagine(...) -> Session` | ✅ | Generative simulation. Returns persistent Session. `resume=` takes a session ID, a path, or a prefix of exactly one session; an unknown one raises `maxim.RunDirNotFound` and a prefix of several `maxim.RunDirAmbiguous`, before any model is built (#932); a memory store the session saved that fails to load raises `maxim.ResumeStoreUnloadable` during setup, before the first turn (#2066). |
| `maxim.connect(robot_type, ...) -> RobotController` | ✅ | Robot registry connection. **Unpinned**: robots.yaml and its `hardware_id:` pins are not read, so no identity check runs, and the log says so (#1806). |
| `maxim.diagnose(...) -> DiagnosticReport` | ✅ | Local + peer diagnostics. |
| `maxim.observe(subsystem, ...)` | ✅ | Cognitive subsystem inspection. |
| `maxim.introspect(...)` | ✅ | Alias for `observe`. |
| `maxim.campaign(path, ...) -> CampaignResult` | ✅ | DM campaign runner. **Two documented parameters now REJECT in 1.1.1** (they had no consumer and were silently ignored — score card N1, bugs ledger D40): `npc_model=` raises `NotImplementedError` (party-mode NPC agents do not exist — `party_mode` is parsed into the campaign definition and read by nothing), and `prompt_handler=` raises `NotImplementedError` (the orchestrator builds its own handler; use `interactive=`). `interactive=` is now honoured — `None` (default) leaves the process-wide mode alone, `True`/`False` force it for the run and restore it afterwards. **This is a behaviour change in a patch release:** code that passed either rejected argument worked on 1.1.0 and raises on 1.1.1 — deliberately, because a documented argument with no observable effect is a worse contract than a loud refusal. |
| `maxim.benchmark(models, ...) -> BenchmarkResult` | ✅ | Multi-model benchmark. |
| `maxim.list_models() -> dict[str, list[ModelInfo]]` | ✅ | Profile discovery. |
| `maxim.download_model(name) -> bool` | ✅ | Local LLM download. |
| `maxim.delete_model(name) -> bool` | ✅ | Local LLM cleanup. |
| `maxim.register_tool(tool, *, effect=None)` | ✅ | Custom tool registration. Process-wide and **persistent** — every later `run()`/`imagine()`/`campaign()` sees the tool; same-name re-registration replaces. The optional `effect=` (a `maxim.tools.base.Effect`, added in the atonia gate, #1315) declares everything the tool can cause; without it the tool counts as `Effect.ALL`, which `run()` still runs. No shipped agent narrows its tools yet; when one does, an undeclared tool is refused there and the refusal is logged. |
| `maxim.unregister_tool(name) -> bool` | ✅ | Remove one registration; `True` if found. |
| `maxim.clear_registered_tools() -> int` | ✅ | Remove all registrations; returns the count. |
| `maxim.tool` (decorator) | ✅ | Function-as-tool decorator. `@maxim.tool(effect=Effect.READ)` is the optional declared form (same rule as `register_tool`'s `effect=`). |
| `maxim.get_version_info() -> dict` | ✅ | Version + git hash. |
| `maxim.__version__` | ✅ | Package version string. |

## Experimental verbs

| Symbol | Stable | Notes |
|---|---|---|
| `maxim.research(...) -> ResearchResult` | ⚠️ Experimental | Research orchestrator surface still evolving. Prompt templates, paper structure, and reviewer logic may change. |
| `maxim.devices` (`entries`, `get`, `resolve`, `check`, `bare_run_entry`, `open_controller`, `add`, `rename`, `forget`, `repin`, `use`, `validate_name`, `RepinContext`, `plan_launch`, `save_launch_defaults`, `LaunchPlan`, `discover`, `DiscoveryReport`, `DiscoveredDevice`, `Advertised`, `relocate`, `RelocateContext`) | ⚠️ Experimental | The device registry as a library (#1806). A namespace, not a verb. `resolve`, `use` and `open_controller` are strict: an unpinned entry needs `unpinned=True`. `open_controller` has daemon side effects (a live SDK session). `add`/`rename`/`forget`/`repin`/`use` write robots.yaml through its one writer (operator verbs); `repin` needs a `confirm=` callback, which receives the `RepinContext` the CLI prints. `plan_launch` checks and describes what `maxim embody` launches and changes nothing (it does not read `runtime` config: a caller passes the session's LLM pin as `pinned_llm=`, else the plan names no model); `save_launch_defaults` writes an entry's `launch:` defaults. `discover` browses mDNS and verifies nothing: its names and TXT values are `Advertised` values that print as `<advertised>` (`reveal_advertised_text()` returns the text, for an operator's display only: never put it in a prompt or a log); `relocate` saves a pinned robot's new address once its daemon reports the pin over REST, after a `confirm=` callback that receives the `RelocateContext`. `maxim.connect(...)` and `maxim.run(robot=...)` stay unpinned paths. |
| `maxim.on(event_name, callback) -> EventHandle` | ⚠️ Experimental | Event names + payload fields may grow. Subscription mechanism may evolve to support filters or async callbacks. |
| `maxim.register_persona(...)` | ⛔ REMOVED in 1.1 | Raises `RuntimeError` (the promised 1.1 removal — the symbol survives one cycle so old code fails loudly with a pointer, not an `AttributeError`; dropped entirely in 1.2). The persona system was hard-deleted; use `--sim-mode` / `imagine(mode=...)` for the report label plus bio-emergent disposition mechanics. See [`docs/plans/archive/persona_cleanup_and_mode_transition.md`](../plans/archive/persona_cleanup_and_mode_transition.md). |

---

## Stable result types (importable from `maxim.*`)

| Symbol | Stable | Notes |
|---|---|---|
| `DiagnosticReport` | ✅ | Returned by `diagnose()`. |
| `CampaignResult` | ✅ | Returned by `campaign()`. |
| `BenchmarkResult` | ✅ | Returned by `benchmark()`. |
| `ModelInfo` | ✅ | Element of `list_models()` output. |
| `Session` | ✅ | Returned by `imagine()`; load via `maxim.load.session(...)`. |
| `Report` | ✅ | Final-form simulation report. |
| `Entity` | ✅ | SEM entity composition root. |
| `RobotController` | ✅ | Returned by `connect()`. |

## Experimental result + event types

| Symbol | Stable | Notes |
|---|---|---|
| `ResearchResult` | ⚠️ Experimental | Returned by `research()`. Field set may grow; `finish_reason` carries underlying simulation run integrity. |
| `EventHandle` | ⚠️ Experimental | Returned by `on()`. |
| `ToolCallEvent` | ⚠️ Experimental | Payload type for `on("tool_call", ...)`. |
| `MemoryCaptureEvent` | ⚠️ Experimental | RESERVED payload type — `"memory_capture"` is not yet a bridged event name (it was declared but never fired; removed from `on()`'s supported set in the EVENT-seam cleanup). |
| `PainSignalEvent` | ⚠️ Experimental | Payload type for `on("pain_signal", ...)`. |
| `PromptEvent` | ⚠️ Experimental | RESERVED payload type — `"prompt"` is not yet a bridged event name (same EVENT-seam cleanup as `MemoryCaptureEvent`). |

---

## Stable error hierarchy

**Category-level** exceptions are importable from `maxim.*` (leaf subclasses live in
`maxim.exceptions` — catch the category, or import the leaf explicitly). The leaves
exported directly are `MemoryCorruptionError`, because `load.agent()` and `load.hippocampus/nac/atl()`
document it as their raise type, `StoreOverwriteRefused` (#939), which a store's `save()` raises
over a file it never read and `create.hippocampus` / `create.atl` raise at construction over an existing file
(#1071) (also catchable as `MaximMemoryError` or `FileExistsError`), and
`RunDirAmbiguous` (#932), which `load.session()` raises for an ID or prefix naming more than one session
(also catchable as `MaximMemoryError` or `ValueError`), and `ResumeStoreUnloadable` (#2066), which
`imagine(resume=)` raises when a memory store the session saved fails to load, during setup and before the first turn (also catchable
as `MaximMemoryError` or `RuntimeError`):

| Symbol | Stable | Notes |
|---|---|---|
| `MaximError` | ✅ | Base class for catch-all. |
| `ConfigurationError` | ✅ | Config / model unavailable / SDK missing. |
| `MaximConnectionError` | ✅ | Robot / peer connect failures. |
| `ModelError` | ✅ | LLM-level errors (base). |
| `ModelLoadError` | ✅ | Backend / GGUF load failures. |
| `ToolExecutionError` | ✅ | Tool dispatch / execution failures. |
| `ToolNotFoundError` | ✅ | Tool registry lookup failures. |
| `MaximMemoryError` | ✅ | Persistence / load failures. |
| `PlanningError` | ✅ | Goal / plan failures. |
| `HardwareError` | ✅ | Robot hardware faults. |
| `MaximRuntimeError` | ✅ | Generic runtime fallback. |

---

## Stable namespaces

### `maxim.create.*` — factory namespace

| Symbol | Stable | Notes |
|---|---|---|
| `create.hippocampus(...)` | ✅ | A NEW, empty store. An existing file at `persistence_path` raises `StoreOverwriteRefused` at construction (#1071): open it with `load.hippocampus`, or pass `overwrite=True` to replace it on purpose. A plain constructor's `save()` still refuses an existing file it never read (#939). |
| `create.nac(...)` | ✅ | |
| `create.atl(...)` | ✅ | A NEW, empty store; refuses an existing file at construction, as for `create.hippocampus` (`overwrite=True` to replace it). |
| `create.scn()` | ✅ | |
| `create.angular_gyrus(...)` | ✅ | |
| `create.agent(name, ...) -> AgentInstance` | ✅ | Raises `FileExistsError` when the agent's home already holds persisted state (#939); continue it with `load.agent(name)`. |
| `create.pool(..., llm_router=...) -> AgentPool` | ✅ | **Breaking since the next release after 1.3.3, owner decision 2026-10-26 (#1338):** needs an LLM router (`llm_router=maxim.create.router(<profile>)`) and raises `ConfigurationError` without one, since a pool with no LLM could only return persona stubs. An LLM failure in `run_turn` comes back as a `TurnResult` with `error` set, `error_type` naming the class and no `response`. |
| `create.entity(template_ref, ...) -> Entity` | ✅ | |
| `create.embodiment(root_entity, ...) -> Embodiment` | ✅ | |
| `create.templates() -> dict[str, list[str]]` | ✅ | |
| `create.router(model) -> LLMRouter` | ✅ | **Breaking since the next release after 1.3.3, owner decision 2026-10-26 (#1338):** raises `ConfigurationError` naming what is missing (the cloud profile's key or a configured local profile) instead of returning `None`. `LLMRouter.generate(prompt, *, system=None, max_tokens=256, temperature=None, request_context=None) -> str` returns the text or raises `ModelInferenceError`. |

### `maxim.load.*` — deserialization namespace

| Symbol | Stable | Notes |
|---|---|---|
| `load.hippocampus(path) -> Hippocampus` | ✅ | `~` expands. Raises `FileNotFoundError` (missing) or `MemoryCorruptionError` (unreadable). |
| `load.nac(path) -> NAc` | ✅ | As `load.hippocampus`. Loads the maps exactly as saved: no offline decay (owner decision 2026-10-17). `NAc.load(apply_decay=)` / `NAc.load_safe(apply_decay=)` are ⚠️ DEPRECATED (a `DeprecationWarning` through 1.4.x, during which `True`/`False` decides offline decay for that one load; removed in 1.5.0, when passing it raises `TypeError`); offline wall-clock decay is the Dormant opt-in `NACConfig(offline_wall_decay=True)`. |
| `load.atl(path) -> ATL` | ✅ | As `load.hippocampus`. |
| `load.session(session_id) -> Session` | ✅ | An ID, a unique ID prefix or a path, resolved like the CLI (`resolve_run_dir`). Raises `FileNotFoundError` for none, `RunDirAmbiguous` for several (#932). |
| `load.sessions(*, limit=20) -> list[Session]` | ✅ | |
| `load.agent(name, *, base_dir=None, on_corrupt="raise") -> AgentInstance` | ✅ | Restores Hippocampus, NAc, ATL and SCN **before returning**. Raises `MemoryCorruptionError` naming every unreadable file; pass `on_corrupt="fresh"` to accept empty state for those subsystems (an unreadable Hippocampus or ATL file is first copied to `<name>.corrupt-<UTC timestamp>`). |
| `load.entity(path) -> Entity` | ✅ | |

`AgentInstance`, `AgentPool`, `LLMRouter`, `Hippocampus`, `NAc`, `ATL`, and `Embodiment` are returned by these factory/loader functions; their **public** methods (the ones documented in [python-api.md](python-api.md)) are stable. Internal helper methods (leading underscore) are not.

---

## Token telemetry contract (CC12)

Per-call token telemetry is exposed under these field names — frozen at 1.0:

| Field | Meaning |
|---|---|
| `input_tokens` | Total prompt tokens (cached + uncached). |
| `output_tokens` | Generated tokens. |
| `cached_tokens` | Cached portion of the input. Read from prompt cache, charged at the cached rate (or free, depending on provider). |

These names appear in:

- `LLMResponse.input_tokens`, `LLMResponse.output_tokens`, `LLMResponse.cached_tokens` (property alias for `cached_input_tokens`)
- The `usage` dict returned alongside `LLMRouter.generate(...)` results
- JSONL log records emitted under `MAXIM_LOG_FILE` for `peer_backend_call`, `peer_stream_complete`, and the leader proxy's per-request log entry
- `CostTracker.get_session_tokens()`

Legacy field names (`cached_input_tokens`, `uncached_input_tokens`, `prompt_tokens`, `completion_tokens`) are kept as **permanent legacy aliases** — internal cost-calculation paths still reference `cached_input_tokens`/`uncached_input_tokens`, and the peer wire format mirrors OpenAI's `prompt_tokens`/`completion_tokens`. Removing any of these is a major-version-bump change. **External callers should prefer the standard names** (`input_tokens`, `output_tokens`, `cached_tokens`).

See [configuration.md](configuration.md) for the full token telemetry surface table.

---

## Stable env var + CLI flag contracts

See [configuration.md](configuration.md) for the public env-var classification and CLI flag `[experimental]` tags.

---

## Credential reference URI namespace (CC13)

`lanes.<tier>.remote_api_key_ref` in `config.json` references the credential a peer presents to a leader proxy. The validator ([`_validate_api_key_ref`](../../src/maxim/runtime/config_loader.py)) is **deny-by-default** — inline plaintext keys are rejected so a stray `maxim config set ... sk-abc` can never write a mode-0644 key to disk. Two reference forms are accepted at 1.0:

| Form | Example | Resolves via |
|---|---|---|
| File path (`/...` or `~/...`) | `~/.config/maxim/api_key` | reads the file (must be mode-0600) |
| `keyring:<service>:<account>` | `keyring:maxim:leader` | OS keyring lookup |

**Reserved for future use (1.1+).** These URI scheme prefixes are reserved for hardware-token, secret-manager, and environment-indirection backends. They are **not accepted at 1.0** — the validator rejects them today. They are documented here so the namespace is frozen: each is a non-breaking *widening* of the validator when its resolver lands, never a breaking reinterpretation of an already-accepted form.

| Reserved scheme | Intended backend |
|---|---|
| `pkcs11:<slot>:<id>` | PKCS#11 / smartcard / HSM token (e.g. YubiKey PIV) |
| `fido2:<credential-id>` | FIDO2 / WebAuthn credential |
| `tpm:<handle>` | TPM-sealed key |
| `vault:<path>` | HashiCorp Vault secret path |
| `op://<vault>/<item>` | 1Password CLI item reference (matches the `op://` URI `op` emits) |
| `env:<VAR_NAME>` | Environment-variable indirection |

The 1.0 contract: the two accepted forms above are frozen, and the reserved schemes will be added by extending the validator (and this table) in a minor release. No application should rely on a reserved scheme being *rejected* — a future `pkcs11:` ref that is rejected on 1.0 but accepted on 1.1 is an intentional, non-breaking widening, not a regression.

This is intentionally a **closed enum**: each reserved scheme is a discrete name, with no open `<prefix>:*` wildcard, because the validator is deny-by-default and every accepted scheme must map to a concrete resolver. (Contrast the Hivemind bundle `signature_algorithm` [registry](hivemind_bundle_format.md), which is documentation-only with no validator and so reserves open `hsm:*` / `kms:*` / `vendor:*` prefixes.) A future cloud-KMS- or HSM-backed credential reference is added here as its own explicit scheme (e.g. `kms:aws:...`) when its resolver lands, not via a wildcard. Full pluggable credential-provider work is a 1.1+ track (see the [Auth Format-Freeze Audit](../plans/archive/auth_format_freeze_audit.md)).

---

## Async wrappability (CC10)

The Maxim public verbs in [`api.py`](../../src/maxim/api.py) are **synchronous**. To call them from async code (FastAPI, Pydantic AI, LangGraph, etc.), wrap them with `asyncio.to_thread`:

```python
import asyncio
import maxim

async def handler():
    # Run a sync verb on a worker thread; the event loop stays free.
    session = await asyncio.to_thread(
        maxim.imagine,
        goal="test memory recall",
        max_turns=20,
    )
    return {"session_id": session.id}
```

This pattern is **stable in 1.0** for every public verb. Each verb satisfies three constraints:

- **No internal `asyncio` usage that needs a running event loop.** Verbs are pure-sync internally; they don't `await` anything.
- **No required stdin input.** Verbs don't call `input()` on the calling thread. (`imagine()` and `campaign()` spawn a daemon stdin-reader thread for slash-command support. It handles end of input gracefully, is not load-bearing for the verb's success, and stops when the run ends (#1541). On a selectable stdin (a terminal, a pipe or a file, on POSIX) it reads the file descriptor directly, so on a piped or file stdin, lines Python had already buffered before the run are not seen by the run (they stay for your own `input()`), and lines the reader read ahead past the last one it processed are lost to your `input()` afterwards; a terminal is unaffected.)
- **No CWD assumption** — with three documented exceptions:
  - `maxim.benchmark(suite=...)` accepts a bare suite name like `"cognitive"` and looks for `./scenarios/benchmarks/cognitive.yaml` *relative to the current working directory*. This is a developer-checkout convenience. **From async / pip-install / arbitrary-CWD callers, pass an absolute path** — e.g. `suite="/abs/path/to/cognitive.yaml"`. The verb raises `ConfigurationError` (with the active CWD in the message) when the bare-name lookup fails so the failure mode is obvious.
  - `maxim.imagine(scenario=...)` accepts a YAML path; relative paths resolve against the CWD via `pathlib.Path(scenario)`. Same guidance — pass an absolute path from async or arbitrary-CWD contexts.
  - `maxim.campaign(path=...)` accepts a campaign YAML path; relative paths resolve against the CWD. Same guidance — pass an absolute path from async or arbitrary-CWD contexts.

### Cancellation from async

Cancelling the wrapping `asyncio.Task` does **not** stop the synchronous verb mid-execution — `asyncio.to_thread` cannot interrupt a running thread. Treat the verb as fire-and-forget once it starts. For long-running sims, use the `max_turns=` parameter as the upper bound, or run the verb in a subprocess that you can terminate.

For finer-grained cancellation **inside** a verb (e.g. aborting an in-flight tool's HTTP request), the Tool ABC exposes `Tool.cancel()` (CC11) — the agent loop can call it to ask a tool to abort cleanly. Built-in tools that override the default no-op:

| Tool | Cancel semantics |
|---|---|
| `HttpFetchTool` | Sets a flag; the next `execute()` safety-check returns a "cancelled" error before issuing the network call. Does not interrupt a thread already inside the underlying HTTP request. What bounds that request is its whole-request deadline (`fetch_url(deadline_s=)`, #1715): the per-read timeout plus 2 s, shared by the robots.txt hops and the page. Two things are not bounded: the DNS lookup, and HTTPS through an `https://` proxy when `block_private_ips` is off. |
| `InternetSearchTool` | Same shape as `HttpFetchTool`. |

Other tools inherit the default no-op `cancel()` and require their `timeout` setting to bound runtime.

---

## Adapter contract (CC8)

`PerceptSource` ([`simulation/sources.py`](../../src/maxim/simulation/sources.py)) and `ActionSink` ([`simulation/sinks.py`](../../src/maxim/simulation/sinks.py)) are the two protocols an external integration implements to drive the agent loop with non-sim percepts and capture its actions. The protocols are deliberately minimal — see the module docstrings for the full contract:

- `PerceptSource`: `name`, `next_percept()`, `is_exhausted()`, `capabilities`. Optional duck-typed extensions: `has_pending()`, `advance_step()`.
- `ActionSink`: `record(action)`, `actions` property.

Neither protocol assumes the simulation orchestrator, narrative phases, conversational turns, or the tool registry. A future Mineflayer / Minecraft adapter (or any other game/world client) implementing these can drive `run_agentic_loop` directly.

The `is_sim_mode` flag inside `runtime/sim_adapter.py` is more accurately read as "an external adapter is driving percepts" — it gates behaviors that fire when a `PerceptSource` is supplied, not behaviors specific to the simulation orchestrator. The field is retained as `is_sim_mode` for back-compat.

**Caveat for long-running adapters:** when `is_sim_mode=True`, the agent loop ends its session via `MemoryHub.on_session_end_lightweight(ticket)` rather than the full `on_session_end(ticket)` (the full path runs blocking sleep/replay consolidation). This is correct for short-lived sim runs but may surprise an external adapter (e.g. a Minecraft session running for hours) that expects full consolidation at session end. Adapter integrations that need the full path pass `run_agentic_loop(consolidation="full")`, which the loop's session honors first (#1438; the session is owned and ended by the loop's `bio_session`). This trade-off is preserved in 1.0 to avoid changing existing sim behavior.

---

## Stability rules

1. **Adding** a new keyword-only argument with a default to a stable verb is non-breaking and may happen in any minor release.
2. **Removing** or **renaming** a stable symbol or argument is a breaking change and only happens at a major-version bump (1.x → 2.0).
3. **Behavior** of stable verbs may evolve (smarter defaults, better error messages, additional internal validation) without a major-version bump as long as the documented input/output contract holds.
4. **Adding** a new method to the `Tool` ABC with a default body is non-breaking (CC11 `cancel()` is the canonical example). Adding an `@abstractmethod` is a breaking change for third-party tool authors.
5. **Experimental** symbols may shift in a minor release (1.0 → 1.1). When they stabilize, the experimental note is removed and the row in this table moves to the stable section.
6. **Internal** symbols (anything starting with `_`, anything not on this page) are not part of the contract regardless of how someone is using them today.
