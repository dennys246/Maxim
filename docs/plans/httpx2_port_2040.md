# An `httpx2` client for the SDK backends (#2040, approach note v5)

Status: v5, BUILD after #2016 lands; `src/` targeted for 1.3.8 (cut 2027-01-15). History:
- The v1 adversarial design pass (2026-12-24) returned BUILD-AFTER-FOLDS, with no fail-open finding (§v1 pass).
- The three-lens review of v2 (Executor, Architecture, Wire integrity, 2026-12-24) returned BUILD-AFTER-FOLDS from
  every lens, again with no fail-open finding (§v2 round).
- The delta round on v3 (2026-12-24) returned BUILD-AFTER-FOLDS: three SHOULD-FIX and one borderline, all fail-closed
  (§v3 delta round).
- A second delta round on v4 (2026-12-24) returned BUILD-AFTER-FOLDS: two SHOULD-FIX wording folds, fail-closed, neither
  touching the boundary's logic (§v4 delta round).
- Owner decisions D1–D6 were taken 2026-12-24 (§Owner decisions).

Everything is folded here. This is a security boundary, the connect-time address check (#921), so CLAUDE.md "Faster
without lowering the bar" (1) applies.

## Why

`anthropic` 1.0 and later depend on `httpx2` and refuse any `httpx` object passed as `http_client`. Since #1902 the
Anthropic backend always passes the client `utils/http.py::address_checked_client` builds, so with `anthropic>=1` no
Claude client can be built at all. #2042 capped the extra at `anthropic>=0.40.0,<1` as a stop-gap. It ships in the next
release cut from `main`, the early 1.3.7 (`docs/plans/release_1_3_7.md`), not in a back-port. `openai` 3.x also
depends on `httpx2`; it still accepts a legacy `httpx.Client` today, through a compatibility path it can drop in any
release.

Done when: the cap is lifted and the tests in §Tests pass, transport-level ones per flavour and backend-level ones on
every lane in §CI.

**Sequencing:** after #2016 (#2039). #2016 edits the same client builds (`max_retries=0`, the shared
`cancellation.wait_unless_abandoned`). It also adds the guard this port must pass, and it is the PR that makes CI's
`unit-tests` install and require both SDKs. Today no CI lane installs `openai` or `anthropic`, so every SDK test skips
in CI, which is how the `anthropic` 1.0 break reached users.

**Front-gate check:** this adds no mechanism. `httpx2` / `httpcore2` 2.18 are a structural fork of httpx 0.28–0.29 /
httpcore 1.0:
- `HTTPTransport._pool._network_backend` and `_socket_options` are the same, on `ConnectionPool`, `HTTPProxy` and
  `SOCKSProxy` alike.
- The parameters of `SyncBackend.connect_tcp` and of the `NetworkStream` methods are the same.
- The exception names are the same, and so is `map_httpcore_exceptions`, which maps only that flavour's httpcore
  classes, by `isinstance`.
- `Client(_transport, _mounts, trust_env, event_hooks)` is the same, a `None` mount still means the default
  transport, and `_utils.get_environment_proxies` exists in both.

The v1 pass ran the unmodified layer over `httpx2` against anthropic 2.25.0 and openai 3.76.1:
- a `public` client refused 127.0.0.1, with the refusal marker found in the cause chain;
- a cancel at 0.3 s ended the call at 0.50 s with one connection;
- proxied URLs reached a proxy pool carrying the deadline backend;
- neither SDK builds a second client for Maxim's calls, nor hops threads.

On the floor SDKs (anthropic 0.40, openai 1.17, httpx 0.29), calls through a passed `httpx.Client` succeed. The
existing layer is therefore parametrised by flavour; nothing is redesigned. Two other shapes were rejected:
- **Moving all of `http.py` to `httpx2`:** forces `httpx2` into the core dependencies and breaks the floor SDKs.
- **Letting the SDK build its own client:** silently drops the address check and the cancel transport.

## What changes

0. **Verified:** httpcore 1.0.9 and httpcore2 2.18.2 duck-type the network backend and stream. Neither calls
   `isinstance` on `SyncBackend` or `NetworkStream`; a delegating backend that subclasses neither served a 200 on both
   pools (v3 delta round). The PR re-runs this probe on its pinned versions; a failure means a re-review, not a change
   of shape.
1. **A flavour record, not a closure factory.** A small frozen record holds one module pair, with the attributes the
   layer uses: `Client`, `HTTPTransport`, `Limits`, `get_environment_proxies`, `SyncBackend`, the timeout and
   `ConnectError` classes, and the per-flavour concrete marker classes (below). It is runtime-only and never
   persisted, so it is `SHAPE-FROZEN at 1.0 (CC3)`.

   The stream and backend classes (`_DeadlineStream`, `_DeadlineBackend`, the `_AddressCheckingBackend` family) stay
   at module level, with their names, qualnames and test pins unchanged. They hold their flavour on the instance:
   `except self._fl.ReadTimeout`, and they delegate to `self._fl.SyncBackend()` instead of subclassing httpcore. The
   delegation covers the whole backend interface: `connect_tcp`, `connect_unix_socket` and `sleep`, which httpcore2
   calls on its connection-retry and SOCKS paths.

   The functions and builders that name httpx or httpcore take the flavour as a parameter:
   - `_read_unless_cancelled`;
   - the address check's `ConnectError` raise and its per-address fallback catch;
   - `_install_deadline_backend`;
   - `_policy_backend`, `_checked_transport`, `_checked_client`, `_proxy_mounts`, `_proxyless_client`,
     `_sdk_default_client` and `_install_sdk_keepalive`, plus `_SDK_CONNECTION_LIMITS`, which becomes a per-flavour
     value.

   Maxim's own request path (`fetch_url`, the registry, downloads) keeps calling them with the `httpx` flavour, so its
   behaviour is unchanged. This shape keeps every function under the 200-line rule
   (`scripts/lint_function_length.py`) and adds no dynamic base classes. Dynamic bases would raise `name-defined`
   errors under mypy 1.20 and break `scripts/lint_mypy_ratchet.py`'s per-file count.

   Two tests guard against a wrong-flavour reference, which fails closed but breaks every call. For example, a
   wrong-flavour catch in the 0.25 s cancel slice would fail every call with a bound cancel after 0.25 s of server
   silence. The tests:
   - An AST test over all of `http.py` lists every `httpx.` / `httpcore.` attribute reference, every module-level
     class base naming either, and every in-function `import` / `from` of either. Annotations are exempt: `http.py`
     has `from __future__ import annotations`, so they never execute.
     - The test fails on any such reference inside the transport set above, and anywhere outside an allowed set it
       names.
     - The allowed set is the request path, listed by name: `TimeoutPolicy`, `_EndpointRegistry`, `request`,
       `_resolve_timeout`, `_classify_httpx_error`, `_read_capped`, `_send_and_read`, `fetch_url`,
       `StreamingResponse`, `stream_post`, `_download_client`, `download_to_file`, `raw_proxy_forward` and
       `raw_proxy_forward_streaming`. This list was generated from `http.py` at 2b3bab605.
     - The rest of the allowed set is the module-level imports, the offline event hook, and the `httpx`-flavour
       record's construction.
     - That catches a builder left unparametrised, which a check on the flavour code alone cannot. A new request-path
       function that names httpx is added to the list in the same PR, which makes the choice visible in review.
   - A per-flavour behavioural test: cancel bound and unset, server silent for 1 s, and the call must succeed.

   The return annotation of `address_checked_client` becomes `httpx.Client | Any` (the httpx2 type is not importable
   at type-check time). It is checked under the mypy ratchet in the PR. The classes' flavour defaults to the `httpx`
   record, so the existing tests that build `_DeadlineStream(inner)` or `_DeadlineBackend()` with no flavour keep
   passing unchanged.
2. **The public names are the markers.** `AddressRefused`, `NonPublicAddressRefused` and `PublicAddressRefused`
   become shared marker classes that subclass `Exception`, so `except`, `pytest.raises` and direct construction all
   keep working. `_CallCancelled` and `_DeadlineExceeded` stay plain mixins.
   - ALL TEN concrete classes are per-flavour members of the record (nine are raised on the SDK path;
     `_DeadlinePoolExceeded` only on the request path, and per-flavour for uniformity). Each flavour's classes are built with `type()`, each subclassing its marker and that flavour's `ConnectError` or timeout. The httpx2 flavour's
     class names carry a `_httpx2` suffix so logs tell them apart. The ten:
     - the three refusals;
     - the four deadline classes (`_DeadlineReadExceeded`, `_DeadlineWriteExceeded`, `_DeadlineConnectExceeded`,
       `_DeadlinePoolExceeded`);
     - the three cancel classes (`_CancelledRead`, `_CancelledWrite`, `_CancelledConnect`).

     A cancel raised with the wrong flavour's base escapes httpx2's exception map raw, and the SDK reports
     `APIConnectionError` instead of `APITimeoutError`. The module-level names stay bound to the `httpx` flavour's
     classes, for `_classify_httpx_error` and the `test_http_deadline_1715.py` pins.
   - Raise sites use only the flavour's concrete classes: `refused`, the deadline and the cancel classes are resolved
     from `self._fl`, or from the flavour parameter in the free functions. A test enumerates every class in each
     record and asserts it subclasses that flavour's httpcore base and its marker. A test per flavour drives a cancel
     and a deadline through a real client and asserts the flavour's httpx-level timeout in the cause chain.
   - Every existing `isinstance` on a marker matches either flavour with no change: `openai_backend._address_refusal`'s
     cause walk, the marker check in `_classify_httpx_error` (request path only; its `httpx.ConnectError` check stays
     httpx-only, correctly), and `test_http_address_policy.py`'s three sites.
   - The Anthropic backend gets the same named refusal (another site of the pattern; today an Anthropic refusal
     surfaces as a generic connection error).
3. **The SDK picks the flavour, in `http.py` (D1).**
   - The flavour is derived in ONE place, `http.py::sdk_transport_flavour(cls)`, from the SDK's public
     `DefaultHttpxClient`. It returns an opaque flavour token that the backend passes to `address_checked_client`'s new
     required, keyword-only `flavour=`. The backends never name `httpx` or `httpx2`, as `scripts/lint_http_surface.py`
     rule A requires, and never look inside the token.
   - The read takes `httpx2` from `sys.modules`, where the SDK put it. Maxim never imports `httpx2` unless it is
     already loaded, so a floor environment without it is never asked to. Its httpcore pair is NOT loaded at that
     point: httpx and httpx2 import their httpcore only when an `HTTPTransport` is built. So once `httpx2` is known
     to be loaded, `http.py` imports `httpcore2` itself (`importlib.import_module`, allowed in `http.py` and no new
     dependency: `httpx2` requires it). A fresh-subprocess test imports only the SDK and derives the flavour, which a
     fake-module test cannot prove.
   - Subclass of `httpx2.Client` → `httpx2`; of `httpx.Client` → `httpx`. A missing export or any other base raises
     a typed error. There is no fallback to the SDK's own client.
   - The flavour cache is keyed by module identity: `httpx2.alias_httpx()` aliases httpx and httpcore together (and
     refuses if httpx is already imported), giving one flavour.
   - **Where it raises, and how it gets out:** each backend calls `sdk_transport_flavour` BEFORE its client-build
     `try`, next to `require_optional_dependency("anthropic"/"openai")`. Inside the `try` the typed error would become `warn` + `None`, the "no eligible providers" mask the
     2026-06-05 fix removed.
     - The router re-raises only `OptionalDependencyError`; anything else is counted as an unclassified provider
       failure and dispatch moves to the next provider. So the typed error SUBCLASSES `OptionalDependencyError`.
     - **Construction route.** Today the base's `__init__` always builds "required dependency 'X' is not installed"
       and a `pip install` hint, which is wrong for an installed SDK. So the base gains two optional keyword-only
       overrides, both defaulting to today's text:
       - `detail=` replaces the "is not installed" clause of the message;
       - `fix_hint=` replaces the `pip install` hint.

       The subclass passes both.
       - `import_name` is the SDK and `extra` its LLM extra.
       - `fix_hint` names the supported SDK range and the reinstall command.
       - The message says the installed SDK's HTTP client is not one Maxim can check, never "not installed".
       - The attributes stay the base's (`.import_name`, `.extra`, `.fix_hint`, and the existing `.feature`): no
         parallel attribute.
       - The base class docstring and its access-patterns line are widened to "missing or unusable", listing
         `.feature`, which it already has.
       - A test asserts the refusal's `str()` and `fix_hint` name the range and do not say "not installed".
       - Two texts outside the plan's files are reworded, since they would mislabel the refusal:
         `llm_worker.py`'s "LLM backend dependency missing" log line and `router.py`'s "NOT installed" re-raise
         comment.
     - **The token's path:** `_ensure_client` derives the token before its `try` and passes it as a parameter to
       `_client_endpoint_kwargs` (Anthropic) and to the OpenAI client build, which pass it to
       `address_checked_client`. Callers of `_client_endpoint_kwargs()` with no argument
       (`test_stop_inflight_llm_1902.py`) are updated.
     - A test asserts it LEAVES `router.generate`, not just that it reaches it. Deleting the subclassing is a probe.
   - Checked 2026-12-24: anthropic 0.40, 0.106 and 2.25 export `DefaultHttpxClient`; openai exports it from 1.17
     (1.16.2 has none). The `openai` floor rises to `>=1.17` in `llm-server` and `llm-openai` (D6). `openai` is not a
     base dependency. openai 3.x gets the `httpx2` flavour (D2).
4. **No new dependency (D4).** Maxim never imports `httpx2` (change 3), so it needs no `optional_deps` entry and no
   `EXTRA_FOR_IMPORT` mapping. A missing `httpx2` is impossible: an SDK whose client class subclasses
   `httpx2.Client` has loaded it.
5. **Parity fixes, and the other sites of the denylist pattern:**
   - **Proxy keepalive:** httpcore2's proxy pools pass socket options through (httpcore 1.0.9's do not), and
     anthropic 2.25's own client sets keepalive on its proxy mounts. The `httpx2` flavour does the same, and
     `_install_sdk_keepalive`'s docstring says which flavour does what.
   - **Logging:** `utils/logging.py` quiets the `httpx2` and `httpcore2` loggers (httpx2 logs every request at INFO),
     with `test_logging_helpers.py` extended.
   - **Lints and denylists:** `httpx2` and `httpcore2` are added to:
     - `scripts/lint_http_surface.py::HTTP_CLIENT_MODULES`, with its test and test.yml's comment that lists them (today
       an `import httpx2` anywhere in `src/` passes);
     - `sandbox_executor.BLOCKED_PYTHON_IMPORTS`, together with `httpcore`;
     - `agents/fear_agent.py::SUSPICIOUS_PATTERNS`;
     - `tests/integration/test_advisor_gate.py`'s forbidden modules.
6. **The cap and its pins go:**
   - `llm-anthropic` returns to `anthropic>=0.40.0`, which also reaches the `pi` and `all` aggregates;
   - `tests/unit/test_anthropic_extra_cap_2040.py` and #2016's `test_the_anthropic_extra_stays_below_the_httpx2_sdk`
     are deleted;
   - the port's changelog fragment supersedes `2040-anthropic-cap.fixed.md`, or edits it if no release has carried it.
7. **Docs updated:**
   - `docs/agents/llm-routing.md`, which names "httpcore" / "httpx" as the SDK transport: the bounded-stop invariant
     #2016 adds, the 1.0 HTTP lines, and the keepalive line;
   - `docs/plans/http_deadline_1715.md`;
   - the `_install_sdk_keepalive` docstring.

## Every input the gate consults, and how each could lie

| Input | How it could lie | Rule |
|---|---|---|
| The SDK's `DefaultHttpxClient` base class | An SDK changes its base, wraps it, or stops exporting it | Unknown → a typed error raised before the backend's `try`, never the SDK's own client. A unit test with fake SDK modules covers every case: an `httpx` subclass, an `httpx2` subclass, another base, a missing export, and an aliased process. The CI lanes also pin each real SDK's export. |
| `httpx` vs `httpx2` module identity | `alias_httpx()` makes them one module | The flavour cache is keyed by module identity. |
| `httpcore2` internals (`_pool._network_backend`, `_socket_options`) | A release renames them; our backend is silently not installed and the SDK dials unchecked | A transport-level test per flavour asserts the installed backend IS ours on the default transport and every proxy mount. |
| Each flavour's `_utils.get_environment_proxies` | Moves, or reads `NO_PROXY` differently from the other flavour (it does: with `NO_PROXY=192.0.2.0/24`, httpx proxies `192.0.2.7`, httpx2 dials it direct and checked) | Each flavour uses its OWN helper, so a proxy decision matches what that client does. Where the two differ this fails safe (more traffic is checked). A per-flavour case pins the CIDR and `*.host` forms. |
| Exception classes, raised AND caught | A wrong-flavour marker escapes httpx's exception map, or a wrong-flavour `except` misses a timeout | Change 2's concrete classes and raise-site test, change 1's AST test, and a marker-through-client test per flavour. That test asserts the marker AND the flavour's httpx-level class in the cause chain (the SDKs wrap everything in `APIConnectionError`, so the SDK-side type alone proves nothing). |
| CA trust (`SSL_CERT_FILE`, `SSL_CERT_DIR`, the default store) | httpx trusts `certifi`; httpx2 trusts the OS store (via `truststore` on macOS and Windows, OpenSSL's paths on Linux) and honours `SSL_CERT_*` only with `trust_env` | Each flavour keeps its own default (D5). A test pins that the httpx2 flavour's context comes from `httpcore2.default_ssl_context` and honours `SSL_CERT_FILE`. |
| Env proxies and the offline latch (`_offline.is_offline`) | A flavour reads the env where the other would not | The same `trust_env=False` + explicit mounts on checked clients, and the same offline event hook, per flavour. |
| Any client-class method override in `http.py` | Added to one flavour, forgotten on the other | A parity test lists the methods each flavour's client class overrides and fails if the two sets differ. |
| Socket options (the Anthropic SDK's TCP keepalive) | The two flavours apply them differently (proxy pools, above) | The keepalive test runs per flavour, on the default transport and on proxy pools. |

Fail-closed everywhere: an input that cannot be read refuses the client build with a typed error that reaches the
router.

**Residual, documented:** with `truststore` (macOS, Windows), certificate verification runs inside the OS during the
TLS handshake and may fetch over the network (revocation, intermediate certificates) outside Maxim's backend and past
the deadline clamp. This is the same class as the documented TLS-in-TLS `start_tls` residual
(`docs/plans/http_deadline_1715.md`). It does not bypass the address check: the connection being verified was already
checked.

## Tests

- **Transport level, parametrised over the flavours.** These call `address_checked_client` directly, and each case
  resolves its module pair, its monkeypatch targets (e.g. `<httpcore>.SyncBackend.connect_tcp`) and its expected
  classes from the flavour, never from the module-level httpx names. They cover:
  - the SDK cases in `test_http_address_policy.py`, `test_stop_inflight_llm_1902.py` and
    `test_no_proxy_backend_path_1782.py`;
  - the 2 SDK-client cases in `test_http_public_only.py` and in `test_http_deadline_1715.py`;
  - a new `test_httpx2_flavour_2040.py`: the flavour read with fake SDK modules, the AST and raise-site tests, the
    marker-through-client test, the cancel-slice silence test, the keepalive, `NO_PROXY` and CA pins, and the parity
    test.
- **Not parametrised:** the rest of `test_http_public_only.py`, `test_http_deadline_1715.py` and
  `test_1806_pr0_http_strict_private.py`. They drive Maxim's own requests, which stay on httpx.
- **Backend level, flavour from the installed SDK** (coverage comes from the lanes):
  - `test_sdk_backend_cancel_2016.py`;
  - `test_blocked_base_url_fails_closed.py`;
  - `tests/integration/test_offline_latch.py`, which drives `anthropic` and so runs the `httpx2` SDK after the lift;
  - a new test that the typed flavour refusal reaches the router.

  `test_cloud_backends.py` mocks the client away and tests no transport, so it counts for neither.
- **Deletion probes, each red on the PR-time lane, not only nightly:**
  - the per-flavour backend install;
  - the flavour read (the fake-module test catches a hard-coded flavour);
  - the refusal (the fall-through case);
  - the marker base on each concrete class;
  - the concrete class's httpcore base (the cause-chain assertion);
  - one flavour-held `except`;
  - the propagation before `try`.

## CI

- **`unit-tests`** installs and requires both SDKs at the latest release (#2016 adds the step and its pins in
  `run_fast_suite.py`, `lint_coverage.py`, `lint_release_gates.py` rule 9 and `test_ci_workflow_shape.py`). The
  latest SDKs give the `httpx2` flavour.
- **Pinning the latest SDKs:** an unpinned latest release can turn every PR red overnight, as `huggingface-hub` once
  did (test.yml's comment). The PR proposes a constraint pin with a nightly unpinned cell. That is an owner decision,
  asked with the PR.
- **Extras-matrix cells (D3):** `llm-anthropic` and `llm-openai`, each × `floor` / `latest`, i.e. four cells.
  - Floors are derived from pyproject (anthropic 0.40.0; openai 1.17 and tiktoken 0.7.0) and give the `httpx` flavour.
  - Each cell installs only its own extra.
  - The wiring this needs:
    - `scripts/extras_matrix.py::EXTRAS` entries with scope paths;
    - removing both extras from `test_extras_matrix.py`'s `_NOT_YET_IN_MATRIX`, which lowers `_NOT_YET_CEILING` by 2;
    - `check_lane_roster.py::LANES` entries and two `scripts/lane_rosters/extras-llm-*.json` rosters;
    - registering the markers in pyproject;
    - the `check_nightlies` release gate, which then counts the new cells.
  - The extra names have hyphens, so the marker is normalised to `extras_llm_anthropic` / `extras_llm_openai`.
    One shared `marker_for(extra)` replaces the `f"extras_{extra}"` sites (`extras_matrix.py`'s builders,
    `test_extras_matrix.py`'s `LANES` assertion, and conftest's, if the LLM extras ever join
    `_MARKER_REQUIRED_WHEN_SKIPPED`). A workflow expression cannot replace characters, so the matrix carries an
    `include:` marker field per cell. The test pinning the workflow's `-m` changes with it.
- **Skip enforcement per lane:** a pytest option `--require-flavours=`, like `--require-extras`, which
  `run_fast_suite.py` already forwards verbatim.
  - On `unit-tests` it is pinned in `run_fast_suite.py::CI_PYTEST_ARGS`, its duplicate in `lint_coverage.py`,
    `lint_release_gates.py` rule 9 and `test_ci_workflow_shape.py`.
  - The extras cells share one test step, so each cell takes its value from a per-cell `include:` field, beside the
    marker field.
  Dropping it from a lane is a deletion probe. A flavour case that skips on a lane requiring it FAILS:
  - `unit-tests` and the latest cells expect `httpx2`;
  - the floor cells expect `httpx`, and the `httpx2` cases skip there by design.

  `--require-extras` alone cannot enforce this: `conftest.py::required_extra_skip` matches only import names an extra
  declares, and `httpx2` is declared by none (D4).

## §v3 delta round (2026-12-24): BUILD-AFTER-FOLDS

All fail-closed. The SHOULD-FIX items:

| Finding | Folded at |
|---|---|
| `httpcore2` is not loaded at flavour-read time, so a `sys.modules`-only read refuses every latest-SDK client, and the fake-module test cannot see it | Change 3: import `httpcore2` in `http.py`, and a fresh-subprocess test |
| The pre-`try` typed error is swallowed by the router's generic `except` | Change 3: it subclasses `OptionalDependencyError`, and the test asserts it leaves `router.generate` |
| Seven concrete deadline and cancel classes were left single-flavour, and the AST test could not see module-level bases or imports | Change 2: all ten classes are per flavour; change 1: a wider AST test |
| Nothing pinned the per-lane flavour variable (borderline) | §CI: a `--require-flavours=` option pinned per lane |

NITs folded:
- the delegation covers `sleep` and `connect_unix_socket` (change 1);
- change 0's fallback becomes a re-review;
- `marker_for(extra)` and the `include:` field (§CI);
- the `_classify_httpx_error` wording (change 2);
- passing the derived flavour on (change 3).

Folded at build time: the flavour comparison in `_install_deadline_backend` and in the "installed backend is ours"
test.

## §v4 delta round (2026-12-24): BUILD-AFTER-FOLDS

Both SHOULD-FIX items are wording, fail-closed:

| Finding | Folded at |
|---|---|
| The base `OptionalDependencyError` constructor cannot build the refusal described ("not installed", a `pip install` hint) | Change 3: the construction route, a `fix_hint=` keyword on the base, the widened docstring, and a test |
| The wider AST test contradicted the plan's own annotations, and its request-path set was not named | Change 1: annotations exempt (`from __future__ import annotations`), and the allowed set listed by name |

NITs folded:
- one argument for the flavour, an opaque token (change 3);
- `_DeadlinePoolExceeded`'s path (change 2);
- every `--require-flavours=` pin and the per-cell `include:` value (§CI);
- the httpx default for flavourless construction (change 1);
- the `_httpx2` name suffix (change 2);
- the roadmap wording.

## §v5 delta round (2026-12-24): BUILD-AFTER-FOLDS, one wording SHOULD-FIX

- **The finding:** the construction route named a `fix_hint=` keyword only, but the base's message is fixed.
- **The fold:** change 3 now has the `detail=` and `fix_hint=` keywords.
- **NITs folded:** the title version, the token's path, and the two outside texts reworded (all in change 3).
- **Recorded only:** CLAUDE.md's optional-deps rule names three attributes where the class has four (`.feature`).
  That predates this plan.
- **No further round:** this was a docs-only wording fold, so CLAUDE.md's review-round rule owes none.

## Out of scope

Maxim's own requests (`fetch_url`, the endpoint registry, downloads, `raw_proxy_forward`) stay on `httpx`; moving
them is a separate decision with no deadline. Async SDK clients are out of scope (neither backend uses one).

## Owner decisions (2026-12-24)

- **D1:** the flavour comes from the SDK's `DefaultHttpxClient` base, not from version numbers. It is read in
  `http.py` from the class the backend passes.
- **D2:** `openai` 3.x gets the `httpx2` flavour now.
- **D3:** CI runs the latest SDKs in `unit-tests` and floor and latest cells in the extras matrix.
- **D4:** `httpx2` is not declared by Maxim; it arrives with the SDK.
- **D5:** each flavour keeps its own CA default, as the SDK's own client does.
- **D6:** the `openai` floor rises to `>=1.17`, the first release exporting `DefaultHttpxClient`. The decision was
  asked as "base dependencies and `llm-openai`". `openai` is in `llm-server` and `llm-openai`, not the base, so the
  floor rises in those two, and the owner was told of the corrected wording.

## §v1 pass (adversarial design pass, 2026-12-24): BUILD-AFTER-FOLDS

All fail-closed:
- The `openai==1.0.0` floor contradicted the refuse rule → D6.
- The factory scope missed the functions that raise or catch → change 1.
- `AddressRefused` must be the marker → change 2.
- Sequencing and the suites by name → §Why, §Tests.
- NITs: proxy-pool keepalive, the `NO_PROXY` CIDR difference, `alias_httpx()`, the `httpx2` logger, the sandbox
  denylist, sync only, the `truststore` handshake, `EXTRA_FOR_IMPORT` (now moot, change 4), httpx 0.29. Each is
  folded where it is named.

## §v2 round (three-lens review, 2026-12-24): BUILD-AFTER-FOLDS from all three lenses

No fail-open finding. Each SHOULD-FIX, with where it is folded:

| Finding | Lens | Folded at |
|---|---|---|
| A closure factory breaks the mypy ratchet (dynamic bases) and the 200-line rule | Architecture | Change 1: a flavour record and instance-held flavour |
| The flavour read in the backends breaks `lint_http_surface` rule A, or duplicates the refuse rule | Architecture, Wire | Change 3: `sdk_client_class=` and one read in `http.py` |
| `lint_http_surface` lacks `httpx2` / `httpcore2` | Architecture, Wire | Change 5 |
| The fear and advisor-gate denylists lack them too | Wire | Change 5 |
| No lane installs the SDKs today | Architecture, Wire | §Why sequencing, §CI |
| `--require-extras` cannot enforce a flavour skip | Executor, Wire | §CI: per-lane flavour enforcement |
| The floor lane does not fit the matrix contract (one extra per cell, hyphenated markers, rosters, ceilings) | Executor, Wire | §CI |
| The typed refusal is swallowed by the backends' `except Exception` | Executor, Wire | Change 3: raised before the `try`, propagation test |
| The "Done when" suites cannot be parametrised as listed | Executor | §Tests: transport level vs backend level |
| Parametrised tests patch the httpx seam only | Wire | §Tests: patch targets from the flavour |
| The deletion probe of the flavour read is red only nightly | Executor | §Tests: the fake-module test |
| `_checked_client` and `_policy_backend` were missing; the structural test was vacuous | Executor | Change 1: the AST test over all of `http.py` |
| The markers must stay `Exception` subclasses; raise sites | Architecture, Executor | Change 2 |
| The `openai` floor is in `llm-server`, not the base | Architecture, Wire | Change 3, D6 |
| The cap ships in the early 1.3.7, not a 1.3.6.x back-port | Architecture | §Why, the roadmap bullet |

NITs folded:
- the cap pins and the changelog fragment (change 6);
- the briefs to update (change 7);
- the cause-chain assertion and the D5 pin (the input table);
- reading `httpx2` from `sys.modules` (change 3);
- the return annotation (change 1);
- the 1.3.8 target in the Status line and the index;
- the Anthropic named refusal (change 2);
- `test_offline_latch.py` (§Tests);
- the logging test (change 5).

Reported only, not changed: the client-retire logic duplicated across the two backends (pre-existing).

## Estimate

About 300–400 `src/` lines (the flavour record, the parametrised layer, the markers, the read, two backends, the
parity fixes, the denylists) and 500+ test and CI lines (the new test file, parametrising the transport-level cases,
the four matrix cells and their wiring). One PR after #2016, with the cap lifted and the `openai` floor raised in the
same PR.
