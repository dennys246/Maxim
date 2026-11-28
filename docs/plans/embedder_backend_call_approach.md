# One backend call for an embedder, and the GPU-less router (approach note)

> **Status:** DRAFT v2 2026-11-28 (design pass, release 1.3.5 line 6 item 5; #1763, which carries Overdrive's OD-A24
> and OD-A14; and #1737). Docs only, no code. Read against `origin/main` at `e54bb8b3`; every citation is
> `file::symbol`.
> - **The adversarial design pass (gate rule 1) is folded.** Its verdict was BUILD after findings 1–4, with no
>   DO-NOT-BUILD, and the front-gate "no" holds. The folds are tagged AD1–AD5:
>   - AD1: the registry has no removal (§3a, PR 1).
>   - AD2: the import guard's blind forms (§3a).
>   - AD3: DNS outside the deadline (§3a, §3c).
>   - AD4: the offline `close_all()` and the deadline ContextVar crossing threads (§3c).
>   - AD5: stable_api has no row of this kind (§5).
> - The pass also ran a probe on the endpoint registry, recorded in §1.
> - A three-lens round (Executor, Architecture, Wire integrity) is still owed before the owner sees §6.

## 1. Problem and evidence

Overdrive's gateway (`docs/design/inference_gateway.md` and `inference_placement.md` on Overdrive's main) runs one
process per placement. It builds an `LLMConfig` from its own files and calls the private `_MaximPeerBackend`
directly, because Maxim has no public surface for one backend call. OD-A24 asks Maxim to let an embedder that owns
scheduling resolve placement outside `LLMRouter`, keeping one backend call per dispatch. Its call pattern:
- **one call**: one HTTP request per dispatch, with no failover and no retries, because retries belong to its lane;
- **a chosen placement**: an endpoint, model and key the host picked, plus an egress class it checks;
- **a deadline**: a whole-call bound (`call_ceiling_s`). Today it kills the gateway process to enforce one;
- **a typed error**: the failure class, which its health logic needs (overloaded, timeout, auth and so on);
- **concurrency**: up to `max_in_flight` (at most 10 on `maxim_peer`) attempts in flight on one gateway;
- **no global state**: no `MAXIM_*` or key env reads, no `~/.maxim` reads or writes, no spawn, no profiles, no
  hardware tier detection (OD-A14: "the request is cut without building an `LLMRouter`").

The three router defects the issue names, verified in the code:
- **The serialisation is real.** `models/language/router.py::LLMRouter.__init__` makes one
  `self._inference_lock = threading.Lock()  # Serializes inference calls (llama-cpp not thread-safe)`.
  `LLMRouter._complete_text_dispatch` holds it across the whole dispatch, every provider attempt and every remote
  HTTP read included. A timed-out acquire returns `("", None)`. The per-dispatch state (`_dispatch_attempts`,
  `_dispatch_served`, `last_used_*`) is "safe as a plain list because `_complete_text` holds `_inference_lock`".
  So 10 concurrent calls on one router run one at a time, remote or not.
- **Timeouts are per read.** `models/language/maxim_peer_backend.py::_MaximPeerBackend._get_timeout_policy` reads
  `timeout_s` as "a per-read bound, not a whole-request one (#1715)". `utils/http.py::TimeoutPolicy` says "nothing in
  httpx is" a whole-request deadline. A server that drips bytes, such as the leader proxy's own TTFT keepalive
  (`runtime/leader_proxy.py::_run_keepalive_emitter`), keeps a call alive indefinitely.
- **There is no whole-call deadline on the backend path, but the machinery exists.** #1715 built one in
  `utils/http.py` (`_REQUEST_DEADLINE`, a ContextVar, and `_install_deadline_backend`). It is installed only on
  `fetch_url`'s endpoints (`_DEADLINE_ENDPOINTS`). The router's `allowed_s` (`LLMRouter._dispatch_locked`) feeds only
  the stall registry. `LLMWorker`'s `MAXIM_LLM_CALL_TIMEOUT_S` abandons the caller's wait. The orphan keeps the lock
  and the socket, as the D12 comment in `_complete_text_dispatch` records.

Three things the issue did not name also block the router path:
- **The typed error is lost.** `LLMRouter._try_provider` catches every `BackendError` and returns
  `("", None, "failed")`. `LLMRouter.generate` then raises `ModelInferenceError("LLM returned no text (...)")`, so the
  class is gone.
- **The router owns placement health.** An auth failure sets `_set_long_backoff(provider_key, 300.0)`. The next call
  on a one-provider router returns "No eligible LLM providers" without dialling.
- **The router reads and writes process state.**
  - `CostTracker` reads and writes `resolve_user_state("util/cost_state.json")` (`cost_tracker.py::CostTrackerConfig`).
  - Every router registers an `atexit` flush.
  - `utils/cloud_audit.py::CloudAuditLogger` defaults to the CWD-relative `data/logs/cloud_audit.jsonl`.
  - `call_accounting.register_router` and `llm_call_registry.register_call_start` are process registries.
  - It reads `MAXIM_INFERENCE_LOCK_TIMEOUT_S`.
  - It refuses a call under a process stop (`yield_requested`).
  - `_neutralize_stray_frame_markers` rewrites the prompt the caller sent.

`create.router` has no placement input at all. `create.py::router(model)` takes a profile name, writes
`os.environ["MAXIM_LLM_ENABLED"]` around the build, and runs `runtime/lane_backends.py::build_primary_router`. That
build does hardware tier detection, reads llm.json, may auto-spawn a llama server, and may download behind the consent
gate.

A defect found while reading (not in either issue) is that backends hold process-global endpoints.
`_MaximPeerBackend._ensure_endpoint_registered` registers `peer-{provider_key}` in `utils/http.py`'s process registry,
and `_EndpointRegistry.register` replaces and closes an earlier client of the same name. Lane provider keys
(`lane-large`, `primary`) repeat across routers. Two backends with the same key and different URLs or keys therefore
share whichever registered last, and the first keeps `_endpoint_registered=True`. The lazy registration also races
under concurrent first calls.

**The design pass's probe confirmed it.** The probe scripts were kept in the session scratchpad, not in the tree, so
PR 1's guard test is the durable form.
- **Different URLs.** Take two `_MaximPeerBackend`s with the same `provider_key`. After the second registers, the
  first's next call goes to the second's URL and returns that server's content, with no error.
- **Same URL, different keys.** The first backend sends the second's key.
- **A held client.** A client held across a re-registration raises a raw
  `RuntimeError: Cannot send a request, as the client has been closed`, which is outside the `BackendError` types.
- **Reachable today only with the same URL and key.** These callers rebuild with `peer-lane-large`:
  - `simulation/orchestrator.py::_build_run_llms` (dual-LLM);
  - `console/handle.py`;
  - `api.py`;
  - `create.py::router`.
- **An untyped failure in shipped runs.** The AUT warmup (`orchestrator.py::_warm_aut_router`) closes the
  narrator's client, so a call the narrator has in flight fails untyped.

So it is not yet `silent-wrong` in shipped runs, but it is latent for every embedder that builds two backends. The
fix and the two-backend probe as its guard go in PR 1 (§7).

## 2. The front-gate answer: no, the router should not do it. A public factory should, for one transport

**A fixed one-provider router does not suffice, because what blocks the embedder is the router's job, not its
defects.**
- The router's failover, cooldowns, cost ceiling, redaction, audit, call accounting, stall registry and process stop
  are features Maxim's own runs depend on.
- Turning them off for an embedder needs an "embedded mode" inside `LLMRouter`. That would be a flag toggling around
  half its behaviour, which is the band-aid shape CLAUDE.md forbids, and a second router personality to keep correct.
- `create.router` cannot express a chosen placement without becoming a resolver that takes endpoints.
- The `closed_local.py` precedent turned the router down for exactly these reasons: "the router reads the data home
  (its cost tracker), registers `atexit` writes, reads `MAXIM_*` knobs and resolves profiles that may download".

**Two of the named defects are real for Maxim too, and are fixed where both paths share them.**
- **The deadline** goes at the backend layer, PR 1. The router passes its caller's `allowed_s` as the deadline, which
  frees the D12 orphan's socket and lock. The factory requires a deadline.
- **The lock** is not needed by the factory. Whether to scope it to in-process providers waits on item 1's
  measurement, since the leader serves about one generation at a time (§6, decision 7).

**This is not a second resolver.** The invariant's hazard is one dispatch making several calls. The factory resolves
nothing: the caller hands it one endpoint, and it makes one call. Maxim's own placement still rides
`provider_priority`. The amendment narrows the rule's subject to Maxim's own inference (§3b).

## 3. The factory

### 3a. Signature (module `models/language/embedder.py`; name is decision 4)

```python
def open_backend(
    transport: Literal["maxim_peer"],      # decision 2: more transports only after #1766 (OD-I9)
    *,
    base_url: str,                         # validate_base_url, then the address policy at dial (#921)
    model: str,
    api_key: str | None,                   # required keyword; None sends no auth; no env is ever read
    address_policy: Literal["private", "public", "any"],  # required: the caller's egress class
    strict_address_check: bool = False,    # #1782 / D16: refuse every env proxy (OD-I10's "expose it")
) -> EmbedderBackend: ...

class EmbedderBackend:                     # Experimental (decision 3); wraps the private backend
    def complete(self, *, system: str, user: str, max_tokens: int, temperature: float,
                 deadline: float,          # a time.monotonic() instant, as closed_local's complete_tokens
                 stream: bool = False, stop: tuple[str, ...] = (),
                 cancel: threading.Event | None = None) -> LLMResponse: ...
    def close(self) -> None: ...
```

The contract, each item a test (§7):
- `complete` makes exactly one HTTP call. It returns an `LLMResponse` with the CC12 token fields and non-empty content.
- Every failure raises a `models/language/types.py` `BackendError` subclass. Past `deadline` it is `BackendTimeout`
  with `elapsed_s`, mid-stream too. If the buffered path can return empty content, the fix goes in
  `_MaximPeerBackend._parse_llm_response`, not in the wrapper.
- Construction is eager and validates `base_url`. It registers an endpoint whose name is unique per instance, so
  there is no lazy race and no shared name. `complete` validates `deadline > now`.
- **AD1: `close` removes the endpoint for real.** `utils/http.py::_EndpointRegistry` has no `unregister`, so names
  that are unique per instance would leak an endpoint and an httpx pool for every backend. PR 1 adds
  `_EndpointRegistry.unregister(name)` (and a public `utils/http.unregister_endpoint`), which closes that name's
  client. `EmbedderBackend.close` calls it, and so does leaving `with open_backend(...) as b:` (no `__del__`).
  The router's per-instance names use it on `unload`. A call after `close` raises `BackendDown`, never the raw
  `RuntimeError`.
- **AD3: DNS is outside the deadline, and the promise says so.** `utils/http.py`'s address-checking network backend
  (`_AddressCheckingBackend`) calls `socket.getaddrinfo` before the deadline clamp, and the resolver cannot be
  cancelled from Python. The contract therefore reads: "`deadline` bounds connect, TLS, every read and write and the
  pool wait. Name resolution is bounded only by the system resolver." The alternative is a bounded resolver thread,
  which still leaves a stuck `getaddrinfo` thread behind. Overdrive's gateway resolves on a box it controls.
  `utils/http.py::TimeoutPolicy`'s docstring already says DNS is not timed. A test pins the documented gap: a
  slow-resolver stub outlives the deadline, and the docstring names that.
- `api_key=None` sets the backend's `_api_key_override` to `""`, never `None`. Otherwise
  `_MaximPeerBackend._get_api_key` falls back to `MAXIM_PEER_API_KEY`, as `for_url(api_key=None)` does today.
- `complete` reads only the caller's `cancel`, never Maxim's process stop (`models/language/cancellation.py`), set as
  an instance attribute in the `for_url` pattern (decision 5). With `stream=False` a cancel frees nothing early;
  the deadline bounds the call (Overdrive's F5 stays true).
- The prompt is sent as given, with no frame-marker rewrite, and `request_context` is `None`.
- The offline latch still refuses it (`maxim._offline`), which is correct, since the latch is the operator's.

**Allow-list (the `closed_local` pattern, stricter).** No module in `src/maxim/` or `scripts/` outside
`models/language/` imports `embedder`. Maxim's own inference stays router-only.

**AD2: the test.yml grep is not enough.** test.yml's "1.0 guard promotion" `BACKEND_IMPORT_ALL` matches only
`from maxim.models.language.<mod> import`. A re-export (`from maxim.models.language import open_backend`) and
attribute access (`maxim.models.language.open_backend`, or `language.embedder.…`) both pass it. The word "embedder"
already appears in about ten modules, so a bare-word grep would false-positive. The guard is therefore an AST test
over `src/maxim/` and `scripts/`, like
`tests/unit/test_advisor_session.py::test_only_the_observer_imports_the_closed_backend`. It fails on every form:
- `import` and `from … import` of `maxim.models.language.embedder`;
- the package re-export of `open_backend` or `EmbedderBackend`;
- relative imports from inside `maxim`;
- any `Attribute` chain resolving to `models.language.open_backend`, `.EmbedderBackend` or `.embedder`;
- `importlib.import_module` with a literal name.

The grep gains the module-path line as a cheap second fence, and its comment points at the AST test.

### 3b. The DECISIONS entry (text for the owner)

> **2026-11-?? — An embedder makes one backend call through `open_backend`, outside the router (#1763; OD-A24).**
> *Decision:* Maxim's own inference stays router-only. A process embedding pymaxim that resolves placement itself
> calls `maxim.models.language.open_backend(...)`. It gets one transport (`maxim_peer`), one endpoint, one HTTP call
> per `complete`, a required deadline, a typed `BackendError` on every failure, and no process state read or written:
> no env, no data home, no `atexit`, no profile, no tier detection, no spawn. No module in `src/maxim/` outside
> `models/language/` imports it. llm-routing.md's rule "placement rides on `provider_priority`, NOT a new resolver"
> now reads "Maxim's own placement rides on…". The factory resolves nothing, and one dispatch is still one call.
> Cloud stays router-only, so the 2026-02-25 decision (redaction, cost ceiling, audit through `LLMRouter`) stands.
> The surface is Experimental from 1.3.5.
> *Reason:* the router's failover, health, spend and stop machinery are its job, and an embedder with its own lane
> needs none of them. A mode flag would fork the router. A private symbol used downstream has no stability promise.
> *Tradeoffs:* a second sanctioned non-router path to keep honest (the `closed_local` precedent), and one more
> public symbol under semver.

### 3c. The adversarial input pass (gate rule 1)

| Input it consults | How it could lie | Answer |
|---|---|---|
| `MAXIM_PEER_API_KEY` / `api_key_env` | the env key is used when the caller passed none | override set to `""`; planted-env test |
| proxy env, `NO_PROXY` | a proxy dials an unchecked URL | D16 holds; `strict_address_check=True` refuses every env proxy |
| `MAXIM_BACKEND_TRACE`, `MAXIM_LOG_FILE` | they change logs only | allowed, and documented as the one env effect |
| `MAXIM_OFFLINE` | — | refuses, by design |
| endpoint registry (process-global) | another backend's same-named endpoint replaces this one's | per-instance name; two-backend test |
| shutdown event, cancel ContextVar | Maxim's sim end abandons the embedder's call | the caller's `cancel` only; test with the event set |
| `llm_call_registry` byte hook | a write into Maxim's stall registry | no call id is registered, so it is a no-op; asserted |
| `base_url` | DNS rebinding, redirect, or a public host where the caller said private | checked at the dialled address (#921), with the caller's policy |
| system resolver (AD3) | a slow `getaddrinfo` outlives `deadline` | scoped out of the promise in the docstring; a test pins the gap |
| offline latch's `utils/http.py::close_all` (AD4) | `engage()` closes every registered client, the embedder's included, mid-call, which raises the raw closed-client `RuntimeError` | the backend maps a closed client to `BackendDown` (in PR 1's `_typed_http_failure` path, which also covers the registry finding); a test engages the latch during a call |
| #1715's `_REQUEST_DEADLINE` ContextVar (AD4) | work handed to a thread (a pool, the router's `_complete_text_abandonable` helper, an embedder's executor) loses it, so the call runs unbounded | `complete` sets the ContextVar on the thread that dials and runs synchronously. The router path copies the context (`contextvars.copy_context`, as `_complete_text_abandonable` already does). A test runs `complete` from a `ThreadPoolExecutor` worker and from the router's helper thread, and the deadline still fires |
| filesystem | `~/.maxim` read or written | none; a scratch-HOME test asserts no file is created and no llm.json is read |

## 4. #1737: the GPU-less router, built from the lane system

**The problem, verified.** On a box with no GPU, `runtime/lane_models.py::detect_tiers` builds `small` (smollm) and,
with 8 GB of RAM, `medium` (`build_profile(profile)` or `_pick_medium_profile(ram, profile_available)`), but no
`large`. `runtime/lane_backends.py::_primary_router_and_manager` serves `manager.get_backend("large")` only. So
`build_run_router` falls to `load_llm_config`, whose only input for the default is `MAXIM_LLM_PROFILE`. Both CPU
fallbacks write it: `cli_utils.py::configure_cpu_fallback_model` and
`embodied_runtime/agentic_runtime.py::AgenticRuntimeMixin._apply_llm_backend_fallback`. V31 made that write a pin,
which fails closed. The CLI agentic path builds through `agents/exec_agent.py::ExecAgent._ensure_router`
(`load_llm_config` + `consented_router`), not `build_run_router`.

**The design. It shares one principle with §3: a router's inputs are values, never env writes (#1538).**
- **The served tier.** `_primary_router_and_manager` serves the highest tier the table built: `large`, else
  `medium`, else `small`. It is one helper beside `get_backend`, recorded in the decision log. A pin
  (`profile=`, the env, config.json `llm.profile` through its projection, or llm.json `tiers.<lane>.model_profile`)
  lands on the served tier exactly as it lands on `large` today.
- **The CPU fallbacks stop writing `MAXIM_LLM_PROFILE`.** The default then comes from the tier table, which already
  walks availability (`profile_available`). With no env write, config.json `llm.profile` is no longer shadowed:
  round 9's N1 resolves by removal. Both drop out of
  `tests/unit/test_aut_router_profile_1538.py::PROFILE_ENV_WRITERS`. There is no process-local preference left to
  reset in conftest, because V30's mechanism is not revived.
- **The re-walk rules (round 8).** A pinned lane is never swapped: offline, a missing pin refuses by name (V25). An
  unpinned lane takes the first profile on disk. A lane on a missing file is recorded as "has no model on disk" and
  is never served, small included (decision 9c).
- **The CLI agentic path** builds through `build_run_router` and hands the router to the agent (`llm_router=`, V29's
  shape), so `ExecAgent._ensure_router`'s own build has no CLI caller. This half is fenced to Session A (`cli.py`).
- **Flip the guards.** `tests/unit/test_offline_call_sites_10b.py::test_the_cli_cpu_fallback_default_reads_as_a_pin`
  and `::test_the_robot_cpu_fallback_default_reads_as_a_pin` flip. A composed test covers offline, no GPU, smollm
  missing and another model on disk, and each path serves the on-disk model.

**Size: not small** (every GPU-less caller, the decision log, two runtimes, a three-lens round). Per the release plan
it is built in the loop line's release (1.3.6) unless the owner pulls it in (decision 9d).

## 5. Public surface and stability

- **New:** `open_backend` and `EmbedderBackend`, marked Experimental in their docstring headers and in
  `docs/user/stable_api.md`.
  - **AD5:** `stable_api.md`'s Experimental tables list top-level verbs and result types only, and do not list
    `maxim.advisor` either. A `maxim.models.language` row is a new kind of entry: a submodule symbol.
  - PR 2 adds an "Experimental submodule surfaces" table holding this row. The table is offered to `maxim.advisor`
    too, which is a separate docs fix, not assumed here. Shipped with a `changelog.d/<slug>.added.md` fragment.
  `LLMResponse`'s CC12 fields and the `BackendError` hierarchy are already stable
  (`docs/user/extension_api.md` §3), so the return and error types make no new promise.
- **Semver.** `docs/pypi_maintenance.md` puts additive features in a minor release. 1.3.4 shipped `maxim.advisor`,
  Experimental, in a patch, which is the precedent decision 3 follows. Promotion to stable happens at a minor (1.4.0
  at the earliest), once Overdrive's drift job (M97) has run against it. After that, the stable rules apply: new
  keyword-only arguments with defaults only, and removals only at 2.0.
- **Deprecation path for the private route.** `_MaximPeerBackend` is internal (stable_api rule 6), so no promise is
  owed. As a courtesy its constructor and `complete_with_usage` keep their signatures through 1.4.x, and
  `maxim_response_2` tells Overdrive to move to `open_backend`. A later change to the private class is listed in the
  release check's drift read (M97).
- **Found in passing:** `docs/user/stable_api.md`'s token-telemetry section names "the `usage` dict returned
  alongside `LLMRouter.generate(...)`", but `generate` returns `str` only. That doc fix rides PR 2.

## 6. Owner decisions (asked together; the recommended option first, strict by default)

1. **Front gate:** (a) a public factory outside the router, as §2–3 (recommended); (b) an embedded mode in
   `LLMRouter`.
2. **Transports in 1.3.5:** (a) `maxim_peer` only, which covers loopback and LAN OpenAI-compatible servers
   (recommended). Cloud and `openai_compatible` wait for #1766 (typed errors, a retry budget of 0, including the
   SDKs' retries) and a decision on cloud redaction and spend outside the router. (b) All three now.
3. **Stability:** (a) Experimental in 1.3.5, following the `maxim.advisor` precedent, and stable no earlier than
   1.4.0 after M97 has run (recommended); (b) hold the whole surface for 1.4.0, per the semver policy's letter.
4. **Name and home:** (a) `maxim.models.language.open_backend`, with zero importers in `src/maxim` (recommended);
   (b) also `maxim.create.backend`, with `create.py` allow-listed.
5. **Stop:** (a) the factory's calls read only the caller's `cancel` (recommended, the `closed_local` rule); (b) they
   also honour Maxim's process stop.
6. **Router deadline:** (a) the router passes its caller's `allowed_s` as the whole-dispatch deadline, so the fix has
   a caller and frees the D12 orphan (recommended); (b) only the factory uses it.
7. **`_inference_lock`:** (a) unchanged now, and scoped to in-process providers only if item 1 shows parallel
   upstream slots (recommended); (b) scope it now, with a per-dispatch state object.
8. **DECISIONS text:** approve §3b as written, or amend it.
9. **#1737:** (a) serve `large`, else `medium`, else `small` (recommended; the alternative is `small` before
   `medium`); (b) config.json `llm.profile` counts as a pin (recommended yes); (c) a lane on a missing file is never
   served, small included (recommended); (d) build in 1.3.6 with the loop line (recommended) or pull it into 1.3.5.
10. **OD-A14's reply:** the declared function name and envelope belong to B1's request value after 1.4.0
    (`overdrive_refactor_candidates.md` B1, B3). Its "cut without building an `LLMRouter`" is answered by
    `open_backend` now (recommended).

## 7. PR slicing and regression guards

| PR | Scope | Guards (each proven by deleting its mechanism) |
|---|---|---|
| 0 | this note; its review rounds | — |
| 1 | backend layer, Maxim-wide: a whole-call deadline on `_MaximPeerBackend` through #1715's ContextVar, installed on backend endpoints; a deadline expiry maps to `BackendTimeout`; the router sets it from `allowed_s` in `_dispatch_locked` (not `_try_provider`, pinned at 203 lines); per-instance endpoint names and eager registration; `_EndpointRegistry.unregister` (AD1); a closed client maps to `BackendDown` (AD4) | a drip-feed fake server ends at the deadline, buffered and streamed; a keepalive-only stream ends too; the two-backend probe as a test: two same-key backends each dial their own URL with their own key; N concurrent first calls close no client; the registry's names shrink after `unload`/`close`; a re-registration or offline `close_all` mid-call raises `BackendDown`, never `RuntimeError`; the deadline survives a copied context on another thread; the D12 orphan releases the lock at the deadline |
| 2 | `embedder.py`, `open_backend`, `EmbedderBackend`; the CI grep line + AST import test; DECISIONS entry; CLAUDE.md, llm-routing.md §3 and `llm-router-only-access.md` amendments; stable_api Experimental row and the `usage` doc fix; changelog fragment; `mypy` public list | the AD2 AST import test (every form, the package re-export and attribute access); `close` empties its registry entry; the slow-resolver gap is pinned (AD3); the scratch-HOME no-effect test (planted `MAXIM_PEER_API_KEY`, `MAXIM_LANE_*` and llm.json never read; no file under HOME; no spawn; no `atexit` registered); one HTTP call per `complete`; each `BackendError` class surfaces as itself; `api_key=None` sends no auth; the prompt is sent byte for byte; the shutdown event set leaves a call running |
| 3a | #1737 served tier + robot runtime fallback (`lane_backends`, `agentic_runtime`) | the composed offline test; the robot pin test flips; `PROFILE_ENV_WRITERS` shrinks |
| 3b | #1737 CLI half (`cli.py`, Session A's grant) | the CLI pin test flips; the CLI composed test |

Overdrive's relay (`maxim_response_2`): OD-A24 is answered by PR 2, OD-A14 by decision 10, and OD-I10's "expose
`strict_address_check`" by §3a's argument.

## 8. Out of scope

- Streaming tokens to the caller (OD-A25), which comes after 1.4.0 with B1.
- `open_backend` for cloud transports and `openai_compatible`, which waits for #1766 (decision 2).
- `LLMRouter.generate` carrying the last `BackendError` as its cause. Deferred because: owner-decision (the public
  error shape of a stable verb).
- `create.router`'s `os.environ["MAXIM_LLM_ENABLED"]` write around the build, the #1538 pattern on another variable.
  It is to be checked against `api._enable_llm_for_run`'s setdefault and filed. Deferred because: needs-repro (a
  concurrent build that reads the variable has not been shown).
- Leader admission and advertised capacity (item 3), and the measurement (item 1).
