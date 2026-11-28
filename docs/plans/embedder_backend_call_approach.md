# One backend call for an embedder, and the GPU-less router (approach note)

> **Status:** DRAFT v5.1 2026-11-28 (design pass, release 1.3.5 line 6 item 5; #1763, which carries Overdrive's OD-A24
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
> - **The three-lens round on v2 is folded.** Every lens said BUILD after fixes, with no DO-NOT-BUILD. The folds
>   are tagged by lens:
>   - Architecture: A1, the AST test allows the in-package re-export; A2, the public path is settled; A3, the
>     invariant texts PR 2 amends; A4, why not generalise `closed_local`; A5, why #1737 stays in this note.
>   - Executor: E1, an absolute deadline instant, not `allowed_s`; E2, the cancel checkpoints listed; E3, the
>     deadline as an endpoint field and the test updates; E4, the `validate_base_url` path.
>   - Wire integrity: W1, config-keyed endpoint names, not per-instance; W2, the `peer-probe` audit; W3, the
>     closed-client mapping inside `utils/http.py`.
> - **The delta round on v3 is folded,** tagged D1–D5:
>   - D1: the config key covers every endpoint field (SHOULD-FIX, silent-wrong if missed);
>   - D2: no key hash in a logged name (SHOULD-FIX);
>   - D3: eager registration is scoped to the factory (SHOULD-FIX);
>   - D4: a closed client is detected by state (NIT);
>   - D5: callers that bypass `LLMWorker` (NIT).
> - The narrow delta on v4 found a new class, idempotency, so the stop rule was not met. Its folds are tagged
>   N1–N5:
>   - N1: the key is derived from the dataclass fields, never a hand list;
>   - N2: `unload` is idempotent and latches closed;
>   - N3: the key's repr is redacted;
>   - N4: legacy `register` refuses counter names;
>   - N5: one reference per factory instance.
> - **Delta round 3: stop rule met.** Its two NITs are folded into N2 and N3.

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

**W2: the shared `peer-probe` name is not cross-wired in any shipped path.** Every `_MaximPeerBackend.for_url` site
uses `provider_key="probe"`, so a registered `peer-probe` would be the same latent defect. No shipped `src/` site
registers it, though. They call only `health_check` or `_try_discover_served_model`, which dial through
`fetch_url` (`_probe_once`, `_probe_stage2_readiness`, `_get_json`) and never reach `_ensure_endpoint_registered`.
The `health_check` comment says so. The sites, read on `e54bb8b3`, are:
- `doctor/checks.py`, three sites, including the multi-peer mesh walk;
- `runtime/llm_server.py`, two sites;
- `runtime/lane_backends.py`;
- `peer/drain_routing.py`;
- `peer/mesh_cli.py`;
- `console/server.py`.

So doctor probing several peers in one process is safe today. The only registrations are
`scripts/behavioral_convergence_exp3_tier2.py::_call_llm` and `scripts/behavioral_convergence_exp4_tier3.py`, which
call `complete_with_usage` on a `for_url` backend. Each run targets one URL (`read_peer_config`), so they are not
cross-wired either. They are, however, inference dispatched outside the router, which
`llm-router-only-access.md` sanctions only for `bench/recovery_time.py`, and the CI grep scans `src/maxim/` only.
That is filed with PR 1: Deferred because: owner-decision (retire the scripts, or route them through
`open_backend`, which is their natural home once PR 2 lands).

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
- **A4: why not generalise `closed_local` instead of adding a second non-router path.** `closed_local` is an
  in-process llama.cpp loader taking a model path. Its prompts are token ids defanged by token attribute, and it
  completes grammar-constrained, bounded per token. It is the observer's security surface, and only `maxim.advisor`
  may import it. An HTTP transport shares none of that machinery: no tokenizer, no grammar, no model file. What the
  two share is the rule "no process state". Widening `closed_local` to carry HTTP would put a network path inside
  the observer's allow-listed module and blur the guard that keeps it observer-only. So the rule is shared and the
  modules stay separate, each with its own import guard.

**Two of the named defects are real for Maxim too, and are fixed where both paths share them.**
- **The deadline** goes at the backend layer, PR 1. The factory requires one.
  - **E1: the router passes an absolute instant, not `allowed_s`.** `allowed_s` is a duration, stamped at submit by
    `agents/llm_worker.py`. Re-basing it at dispatch, after the `_inference_lock` wait, would let the orphan outlive
    its caller by that wait.
  - `LLMWorker` instead stamps `deadline_at`, a `time.monotonic()` instant, in the request context at submit,
    beside `allowed_s`, which the stall registry keeps reading.
  - `_dispatch_locked` sets the deadline from `deadline_at`. That frees the D12 orphan's socket and lock when its
    caller gives up.
  - **D5: callers that bypass `LLMWorker`** get no `deadline_at` and keep today's behaviour, with no whole-dispatch
    deadline. These are `LLMRouter.generate`/`generate_json` called directly (for example `create.router` users,
    `ToolPainBridge`, `FearAgent`) and the router bypasses `simulation_generator.py` and `interactive.py`. Giving
    them one would need a default, which is an owner decision for a follow-up, not assumed here.
- **The lock** is not needed by the factory. Whether to scope it to in-process providers waits on item 1's
  measurement, since the leader serves about one generation at a time (§6, decision 7).

**This is not a second resolver.** The invariant's hazard is one dispatch making several calls. The factory resolves
nothing: the caller hands it one endpoint, and it makes one call. Maxim's own placement still rides
`provider_priority`. The amendment narrows the rule's subject to Maxim's own inference (§3b).

## 3. The factory

### 3a. Signature (module `models/language/embedder.py`; name is decision 4)

**A2: the public path.** The public path is `maxim.models.language.open_backend` (and `.EmbedderBackend`), re-exported
in `models/language/__init__.py`'s `__all__` beside `LLMRouter`. The module `maxim.models.language.embedder` is an
implementation detail with no promise, as `router.py` is for `LLMRouter`.

```python
def open_backend(
    transport: Literal["maxim_peer"],      # decision 2: more transports only after #1766 (OD-I9)
    *,
    base_url: str,                         # utils/net.py::validate_base_url, then the policy at dial (#921)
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
- **Eagerness is scoped to the factory (D3).** `open_backend` validates `base_url` (`utils/net.py::validate_base_url`)
  and acquires its endpoint at construction, so the factory has no lazy race. **N5:** the eager acquire calls the
  wrapped backend's own `_ensure_endpoint_registered`, so later lazy calls find it set and each factory instance holds
  exactly one reference. `complete` validates `deadline > now`.
  `_MaximPeerBackend` itself stays lazy. Its `__init__` registers nothing, so the `for_url` probe sites (W2) never
  hold a reference. `_ensure_endpoint_registered` gains a per-instance lock, which closes the lazy race on concurrent
  first calls for the router's backends.
- **W1, re-cut by the delta round (D1, D2): endpoint names come from an in-memory config map, not a hash.** This
  replaces v3's `stable_hash_64_signed` name.
  - **Why not per-instance names.** Most router owners never call `LLMRouter.unload` (the orchestrator, console,
    `api.py` and `create.router` rebuild without it), so per-instance names would leak a pool on every build.
  - **Why not a hash (D2).** `stable_hash_64_signed` is unsalted SHA-256 cut to 64 bits, so a hash of the api key in
    a logged name lets a low-entropy key be confirmed offline. The names are process-local, so no stable hash is
    needed.
  - **The key (D1, N1).** `utils/http.py::_EndpointRegistry` keys on the full endpoint configuration: every
    `HTTPEndpoint` field except `name` and `auth_provider`. The key is derived from
    `dataclasses.fields(HTTPEndpoint)` minus those two, never from a hand-written list. A guard test fails when a
    field is added to `HTTPEndpoint` and the key does not cover it: it builds two endpoints that differ only in each
    field in turn and asserts different names. `default_headers`, a mutable mapping, is frozen to a sorted tuple, and
    `TimeoutPolicy` is frozen and hashable. Today the derived key includes `base_url`, `default_headers` (frozen to a
    sorted tuple), every `timeouts` field (`_MaximPeerBackend._get_timeout_policy` differs per provider),
    `max_pool_connections`, `internal`, `address_policy`, `strict_address_check` and `deadline_capable`. In place of
    the callable it keys on the auth secret the backend captured, which is held in memory only, exactly where the
    `auth_provider` closure already holds it.
  - **The name.** It is a counter-based `peer-<n>`, assigned the first time a configuration is seen. Only that name
    is logged. It carries nothing derived from the key, URL or policy.
  - **N3: the key never prints its secret.** The key is a small class of its own, not a bare tuple. Its `__repr__`
    and `__str__` show `secret=<redacted>`, so a `KeyError(key)`, a `%r` log or a traceback cannot leak it. A test
    formats the key and the registry's errors and asserts that the secret is absent.
    - The secret is not a dataclass field. It lives in a `__slots__` attribute set in `__init__`, outside the fields
      that equality and hashing use, so `vars()`, `dataclasses.asdict` and `fields()` cannot expose it.
    - Equality and hashing compare the secret through a private method, so two keys that differ only in the key still
      get different names.
    - The test covers `repr`, `str`, `vars` (it raises: there is no `__dict__`), `asdict`, a `KeyError` and a logged
      `%r`.
  - **N4:** the legacy `register(endpoint)`, used by `fetch_url`'s fixed endpoints, refuses a name in the `peer-<n>`
    form with a typed error, so it cannot overwrite a counted entry.
  - **What it gives.**
    - Identical configurations share one endpoint and pool, which is today's behaviour for the same-URL rebuilds.
    - Any field that differs (URL, key, timeouts, pool size, headers) gets its own name. So no backend can run with
      another's settings, and a re-acquire with mismatched fields cannot happen by construction.
    - A guard test builds two backends that differ only in `timeout_s` and asserts each endpoint's own
      `TimeoutPolicy`. The test is proven by deleting `timeouts` from the key.
- **AD1, re-scoped by W1: removal is reference-counted.** `utils/http.py::_EndpointRegistry` has no `unregister`.
  PR 1 adds `acquire(config) -> name` and `release(name)`. They count holders per configuration, and the last
  `release` closes the client and drops the map entry.
  - `EmbedderBackend.close` and leaving `with open_backend(...) as b:` release it (there is no `__del__`).
  - `_MaximPeerBackend.unload`, reached from `LLMRouter.unload`, releases a backend that acquired.
  - **N2: `unload` is idempotent per instance and latches it closed, under the same per-instance lock as
    `_ensure_endpoint_registered`.** A second `unload` releases nothing; otherwise it would drop another instance's
    shared reference, and that instance would then fail for good, since its flag stays set. `unload` also sets a
    closed latch, so the next call raises `BackendDown` instead of re-acquiring lazily and leaking a reference.
  - **The double-checked lock is sound** because `_ensure_endpoint_registered` stores the acquired name before it
    sets `_endpoint_registered`. A reader that sees the flag set therefore always sees the name.
  - The closed latch is checked again inside the lock, after the fast-path check, so an `unload` that wins the race
    cannot be followed by a lazy re-acquire.
  - A test runs a first call against a concurrent `unload`. The call either succeeds or raises `BackendDown`, and the
    reference count ends at zero.
  - Tests cover a double `unload` (the other instance's calls still succeed) and a call after `unload`
    (`BackendDown`, with the registry count unchanged).
  - A router that is never unloaded keeps its one shared pool, as today.
  - A call after `close` raises `BackendDown`.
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
  - **E2: the checkpoints this changes.** All are in `maxim_peer_backend.py`, and PR 2 routes each through one
    instance method, `_stop_requested()`, which reads the instance's stop source:
    - `_MaximPeerBackend.complete_with_usage`: `is_shutdown_requested()` and `is_cancelled()` before the call;
    - `_MaximPeerBackend._parse_llm_response`: `is_cancelled()` after a buffered return;
    - `_MaximPeerBackend._stream_response`: `is_shutdown_requested()` and `is_cancelled()` per chunk.
  - The router's backends keep today's sources, so their behaviour is unchanged. The factory's backend reads only its
    caller's `cancel`.
  - A test sets the process shutdown event and asserts the factory's call runs. A control asserts a router call
    still unwinds at the same checkpoint.
- **E3, W-deadline: the deadline is an endpoint field.** `utils/http.py::_DEADLINE_ENDPOINTS` is a fixed frozenset
  of `fetch_url`'s names, so a generated name cannot join it.
  - PR 1 adds `HTTPEndpoint.deadline_capable: bool = False`, a runtime-only field: `HTTPEndpoint` is never persisted
    or sent, so CC3 does not apply.
  - `_EndpointRegistry` installs `_install_deadline_backend` when the field is set. `_DEADLINE_ENDPOINTS` becomes
    those endpoints' own flag.
  - `http.post` never sets `_REQUEST_DEADLINE` today; only `fetch_url(deadline_s=)` does. PR 1 adds a keyword-only
    `deadline: float | None = None` (a monotonic instant) to `http.post` and its streaming twin. They set and reset
    the ContextVar around the request, as `fetch_url` does.
  - **Test updates.** `tests/unit/test_http_address_policy.py`'s cleanup pops the literal `"peer-t921-peer"` from
    `_registry._endpoints` and `_registry._clients`. It moves to `release()` on the backend's own name. Any other
    test that names a `peer-<key>` endpoint is found by grep in PR 1 and moved the same way.
- The prompt is sent as given, with no frame-marker rewrite, and `request_context` is `None`.
- The offline latch still refuses it (`maxim._offline`), which is correct, since the latch is the operator's.

**Allow-list (the `closed_local` pattern, stricter).** No module in `src/maxim/` or `scripts/` outside
`models/language/` imports `embedder`. Maxim's own inference stays router-only.

**AD2: the test.yml grep is not enough.** test.yml's "1.0 guard promotion" `BACKEND_IMPORT_ALL` matches only
`from maxim.models.language.<mod> import`. A re-export (`from maxim.models.language import open_backend`) and
attribute access (`maxim.models.language.open_backend`, or `language.embedder.…`) both pass it. The word "embedder"
already appears in about ten modules, so a bare-word grep would false-positive. The guard is therefore an AST test
over `src/maxim/` and `scripts/`, like
`tests/unit/test_advisor_session.py::test_only_the_observer_imports_the_closed_backend`.

**A1: the test allows the in-package re-export.** Decision 4's public path needs the re-export, so the test allows
importers inside `src/maxim/models/language/`, which include `__init__.py`. Outside that directory it fails on every
form:
- `import` and `from … import` of `maxim.models.language.embedder`;
- `from maxim.models.language import open_backend` (or `EmbedderBackend`);
- relative imports from inside `maxim`;
- any `Attribute` chain resolving to `models.language.open_backend`, `.EmbedderBackend` or `.embedder`;
- `importlib.import_module` with a literal name.

A positive control asserts that the test sees the `__init__.py` re-export, so a rotted matcher fails loudly. The grep
gains the module-path line as a cheap second fence, and its comment points at the AST test.

**A3: the invariant texts PR 2 amends.**
- `docs/agents/llm-routing.md`'s `closed_local` invariant calls it "the one sanctioned LLM path that is not the
  router". That becomes "one of two", naming `open_backend`.
- `docs/agents/llm-routing.md` gains a sibling `[engineering]` invariant for the factory, with its own
  `Regression guard:` line.
- CLAUDE.md's router-only invariant adds `open_backend` to its sanctioned exceptions, "for embedders; no `src/maxim`
  importer outside `models/language/`". Its `Regression guard:` line adds the AST test path beside the CI grep.
- `docs/lessons/llm-router-only-access.md` gets a dated entry.
- `scripts/lint_claude_md_invariants.py` must pass on all three.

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
| endpoint registry (process-global) | another backend's same-named endpoint replaces this one's | config-keyed counter name over every endpoint field (W1, D1); two-backend and timeout-only tests |
| shutdown event, cancel ContextVar | Maxim's sim end abandons the embedder's call | the caller's `cancel` only; test with the event set |
| `llm_call_registry` byte hook | a write into Maxim's stall registry | no call id is registered, so it is a no-op; asserted |
| `base_url` | DNS rebinding, redirect, or a public host where the caller said private | checked at the dialled address (#921), with the caller's policy |
| system resolver (AD3) | a slow `getaddrinfo` outlives `deadline` | scoped out of the promise in the docstring; a test pins the gap |
| offline latch's `utils/http.py::close_all` (AD4) | `engage()` closes every registered client, the embedder's included, mid-call, which raises the raw closed-client `RuntimeError` | **W3:** the mapping lives in `utils/http.py`, not the backend. The closed-client `RuntimeError` and the `KeyError` from a request on a released name are not `HTTPError`s, so `_MaximPeerBackend._typed_http_failure` never sees them. The registry's request path detects a closed client by state (`client.is_closed`, never by httpx's message text; D4) and a released name by the map lookup, and raises `HTTPConnectionError` with a static `fix_hint`. That one seam covers every registry user, and the backend's existing mapping turns it into `BackendDown`. Tests engage the latch during a call, and call after `release` |
| #1715's `_REQUEST_DEADLINE` ContextVar (AD4) | work handed to a thread (a pool, the router's `_complete_text_abandonable` helper, an embedder's executor) loses it, so the call runs unbounded | `complete` sets the ContextVar on the thread that dials and runs synchronously. The router path copies the context (`contextvars.copy_context`, as `_complete_text_abandonable` already does). A test runs `complete` from a `ThreadPoolExecutor` worker and from the router's helper thread, and the deadline still fires |
| endpoint name in logs (D2) | a key-derived name lets a weak key be confirmed offline | counter names; nothing key-derived is logged; a test greps captured logs for the key and any hash of it |
| filesystem | `~/.maxim` read or written | none; a scratch-HOME test asserts no file is created and no llm.json is read |

## 4. #1737: the GPU-less router, built from the lane system

**A5: why it stays in this note.** The release plan (`release_1_3_5.md`, #1737 and the sessions table: "one note,
one owner") put #1737 in the same note as item 5. Its PRs (3a, 3b) are already separate from the factory's, and
neither depends on the other. If the owner prefers, this section moves verbatim to its own note at PR 3a, with no
redesign.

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
    too, which is a separate docs fix, not assumed here.
  - It ships with a `changelog.d/<slug>.added.md` fragment.
  - `LLMResponse`'s CC12 fields and the `BackendError` hierarchy are already stable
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
4. **Name and home:** (a) `maxim.models.language.open_backend`, re-exported from the package, with zero importers
   in `src/maxim` outside `models/language/` (recommended, A1/A2); (b) also `maxim.create.backend`, with `create.py`
   allow-listed.
5. **Stop:** (a) the factory's calls read only the caller's `cancel` (recommended, the `closed_local` rule); (b) they
   also honour Maxim's process stop.
6. **Router deadline:** (a) `LLMWorker` stamps an absolute `deadline_at` at submit, and the router sets it as the
   whole-dispatch deadline, so the fix has a caller and frees the D12 orphan (recommended, E1); (b) only the
   factory uses it.
7. **`_inference_lock`:** (a) unchanged now, and scoped to in-process providers only if item 1 shows parallel
   upstream slots (recommended); (b) scope it now, with a per-dispatch state object.
8. **DECISIONS text:** approve §3b as written, or amend it.
9. **#1737:** (a) serve `large`, else `medium`, else `small` (recommended; the alternative is `small` before
   `medium`); (b) config.json `llm.profile` counts as a pin (recommended yes); (c) a lane on a missing file is never
   served, small included (recommended); (d) build in 1.3.6 with the loop line (recommended) or pull it into 1.3.5.
10. **OD-A14's reply:** the declared function name and envelope belong to B1's request value after 1.4.0
    (`overdrive_refactor_candidates.md` B1, B3). Its "cut without building an `LLMRouter`" is answered by
    `open_backend` now (recommended).
11. **The two experiment scripts** that dispatch through `for_url` (W2): (a) move them onto `open_backend` once PR 2
    lands (recommended); (b) retire them.

## 7. PR slicing and regression guards

| PR | Scope | Guards (each proven by deleting its mechanism) |
|---|---|---|
| 0 | this note; its review rounds | — |
| 1 | backend layer and `utils/http.py`, Maxim-wide: `HTTPEndpoint.deadline_capable` and `http.post(deadline=)` (E3); a deadline expiry maps to `BackendTimeout`; `LLMWorker` stamps `deadline_at` and `_dispatch_locked` sets it (E1; not `_try_provider`, pinned at 203 lines); config-keyed counter names over every endpoint field (W1, D1, D2); lazy registration under a per-instance lock (D3); reference-counted `acquire`/`release` (AD1); the closed-client and released-name mapping to `HTTPConnectionError` inside `utils/http.py` (W3); `test_http_address_policy.py`'s cleanup moved (E3) | a drip-feed fake server ends at the deadline, buffered and streamed; a keepalive-only stream ends too; the two-backend probe as a test: two same-key backends each dial their own URL with their own key; identical configs share one pool; the dataclass-fields key test fails on an unkeyed new field (N1); a double `unload` leaves another instance working and a call after `unload` raises `BackendDown` (N2); the key's repr hides the secret (N3); legacy `register` refuses a `peer-<n>` name (N4); two backends differing only in `timeout_s` each keep their own `TimeoutPolicy` (D1); `for_url` probes acquire nothing (D3); N concurrent first calls close no client; the registry's names shrink after the last `release`; a re-registration, an offline `close_all` or a released name mid-call raises `BackendDown`, never `RuntimeError` or `KeyError`; the deadline survives a copied context on another thread; a deadline stamped at submit still fires after a long lock wait (E1); the D12 orphan releases the lock at the deadline |
| 2 | `embedder.py`, `open_backend`, `EmbedderBackend`, the package re-export; the `_stop_requested()` seam over the five checkpoints (E2); the CI grep line + AST import test; DECISIONS entry; the invariant-text amendments (A3: CLAUDE.md's router-only invariant and its guard line, llm-routing.md's `closed_local` invariant plus a new sibling, `llm-router-only-access.md`); stable_api Experimental row and the `usage` doc fix; changelog fragment; `mypy` public list | the AD2 AST import test (every form outside `models/language/`, attribute access, and a positive control on the `__init__.py` re-export); the shutdown-event test and its router control (E2); `close` empties its registry entry; the slow-resolver gap is pinned (AD3); the scratch-HOME no-effect test (planted `MAXIM_PEER_API_KEY`, `MAXIM_LANE_*` and llm.json never read; no file under HOME; no spawn; no `atexit` registered); one HTTP call per `complete`; each `BackendError` class surfaces as itself; `api_key=None` sends no auth; the prompt is sent byte for byte; the shutdown event set leaves a call running |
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
