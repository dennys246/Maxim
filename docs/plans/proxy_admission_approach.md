# Proxy admission: a queue, a truthful cap, principals and the hold mark (approach note, #1762)

> **Status:** v10 2026-12-05, ready for the owner. Every §6 decision is taken. Decisions 1–5 and 7–13 were taken
> 2026-11-28. **Decisions 6 and 14 were re-decided 2026-12-05** after v9's review:
> - **6: a `max_concurrent` of 0 is refused loudly.** `proxy.max_inflight` is the cap key.
> - **14: (a), keep `http.server`,** with a bounded request-parsing checklist.
> v9's h11 text rested on a false premise. h11 0.16 accepts absolute-form targets and chunked or TE+CL framing; a
> probe confirmed it (§6 decision 14). v8 (2026-11-28) stopped the design-pass rounds at divergence (1.3.5 line 6
> item 3, plan [release_1_3_5.md](release_1_3_5.md); D6, D12). Read on `origin/main` at `e54bb8b3`, re-checked on
> `bafb8e46`. This is a GATE (CLAUDE.md "Faster without lowering the bar" (1)), so the owner decisions in §6 were
> asked together. Item 1's measurements (D17's rig window) are not taken, so every claim about the upstream under load
> is the code's reading, not a number.
> **Disclosure (2026-12-05):** §1 items 9, 10 and 11, and item 6's fixed body ceiling, are the request-parsing flaws
> in [GHSA-6q46-55c7-j3qr](https://github.com/dennys246/Maxim/security/advisories/GHSA-6q46-55c7-j3qr). The fix shipped
> in pymaxim 1.3.5 (`leader_proxy.py::_parse_request_target`, `_upstream_url_for`, `_framing_refusal` and
> `_MAX_REQUEST_BODY_BYTES`), and the advisory was published with it. So this note is pushed under decision 12(a).
> - **Round 1** (adversarial design pass) returned 1 DO-NOT-BUILD, 8 SHOULD-FIX and 7 NITs. All are folded and
>   tagged below: [D1], [S1]–[S8], [N].
> - **Round 2** (three lenses on v2) returned 0 DO-NOT-BUILD. Its findings are folded and tagged by lens: [A]
>   Architecture, [E] Executor, [W] Wire integrity.
>   - [A] and [E] together changed decision 6. Refusing an existing `0` is a change in what a key means, so it now
>     needs a config format bump. The 0-refusal is scoped to `max_concurrent` alone.
>   - [W] found a missed consumer of the false in-flight number (`b1_floor_run.py::rig_problems`). It is fixed in
>     PR 1.
>   - [W] replaced the three hand-written route lists with one route table.
> - **The delta round on v3** returned 3 SHOULD-FIX and 3 NITs, folded as [delta]:
>   - the config bump is to 1.6, and the per-version default lookup is new work;
>   - the route table gets a fail-closed default entry;
>   - the NITs: `vram` is refused during a hold, release fsyncs the directory, and the fd carrier's 401 is stated.
> - **The narrow delta on v4** returned 1 SHOULD-FIX, which was fail-open, and 3 NITs, folded as [delta2]. The
>   paths are normalised once; the route object is handed to its handler; principals match exactly; a malformed
>   path gets a 400. The existing bug that skips context admission is recorded in §1 item 9 (SECURITY).
> - **The narrow delta on v5** returned 1 SHOULD-FIX, which was fail-open (any escape not on the list), and 4
>   NITs, folded as [delta3]. Any `%` or `#` in the path now gets a 400. The `self.path` call sites are listed as
>   PR 1 migration work, and a guard test is added.
> - **The delta on v6** returned 1
>   DO-NOT-BUILD, which was fail-open and a new class, folded as [delta4]. It is recorded in §1 item 10. The fix
>   accepts origin-form targets only, builds the upstream URL from its parts, and refuses out-of-range bytes.
> - **The delta on v7** returned 1
>   SHOULD-FIX, a third parsing class (§1 item 11), and 3 NITs, folded as [delta5]. **This was the last fold round on
>   the parsing design.** Three rounds in a row each found a new class, which is divergence, so the rounds stopped.
>   Whether to stay on `http.server` is decision 14, with the owner.
> - §1 items 6, 9, 10 and 11, input rows 11 and 15, and
>   PR 1's input-hardening bullets describe an authenticated denial-of-service class [S8]. This note keeps them at
>   the level of "what is fixed". The detail, and whether the note is pushed before the fix ships, is decision 12.

## 1. Problem and evidence

Admission today is `runtime/leader_proxy.py::_ProxyHandler._check_admission`. It is built in
`start_leader_proxy`: a `threading.Semaphore(max_concurrent)` and a `runtime/rate_limiter.py::PeerRateLimiter`.

- **No queue.** `_check_admission` calls `concurrency_semaphore.acquire(blocking=False)`. Anything over the cap gets an
  instant 429.
- **The cap does not match the upstream.** `local_server_spawner.py::LocalServerSpawner._build_cmd` spawns
  `llama_cpp.server` with no parallel slots. That server serialises generation behind its own lock (#1609's
  verified facts), so its parallelism is 1, and the proxy admits 4. Nothing advertises either number.
- **No client identity.** The rate limiter buckets by `self.client_address[0]`. Behind cloudflared every caller is
  `127.0.0.1`. `_check_auth` compares one bearer key, the mesh key every peer holds. It is also the **only** gate on
  `/v1/admin/*` (before `_admin_refused`) and on every debug route [D1]. So the proxy cannot tell clients apart, and
  D12 has no refusal path.

**What the code says beyond the issue text** (each verified; labels per "Filing is not fixing" [S8]):

1. **`silent-wrong`: `proxy.max_concurrent` in config.json is dead.** `start_leader_proxy` reads only
   `os.environ["MAXIM_PROXY_MAX_CONCURRENT"]`, never `resolve_setting`. The key is parsed and range-checked
   (`config_loader.py::ProxyConfigSection`, `_FIELD_TO_ENV`), but `maxim config set proxy.max_concurrent 1` changes
   nothing. `proxy.rate_limit_rpm` is the same (`PeerRateLimiter.__init__` reads the env), so a rate limit an
   operator configured does not apply.
2. **`silent-wrong`: only POST is admitted.** `do_GET` and `do_HEAD` call `_proxy_request` with no
   `_check_admission`, so a keyed `GET /v1/models` reaches the upstream's lock un-counted. That is #1609's
   truncation path. `_handle_debug_ping` → `_probe_upstream_ready` sends the same keyed upstream GET [S1].
3. **Substrate traffic shares the inference slots.** `_handle_substrate_get` and the `/v1/substrate/contribute` POST
   take the same semaphore. With a cap of 1, a bundle download would block inference.
4. **The reported depth is not the proxy's.** The 429 body's `queue_depth`, the `X-Maxim-Queue-Depth` header and
   `/v1/debug/status`'s `infer_lane.in_flight` all read `LaneMetrics.current_in_flight`. That number moves only on
   `record_start`/`record_end`, which this process's own large-lane client calls. The proxy calls `record_call`, which
   never touches it. Two consumers read it as the proxy's count, and both are wrong:
   - #1609's design, condition 2, as "the proxy's in-flight count";
   - `scripts/survival_world/b1_floor_run.py::rig_problems`, as the experiment's idle gate. The same script stamps
     that `in_flight` into its run record [W].

   PR 1 points both at the proxy's own counter (`capacity.in_flight`). `infer_lane` keeps its meaning, "this
   process's own lane", and its docstring says so. PR 1's wire scan lists every other reader of `infer_lane`.
5. **The 429s carry no machine-readable retry hint.** `utils/http.py::_classify_status` reads only the `Retry-After`
   header. The proxy puts `retry_after_s` in the body (the rate-limit 429) or nowhere (the concurrency 429). It also
   sends no `X-Maxim-Queue-Depth` on a 429, so `maxim_peer_backend.py::_MaximPeerBackend._parse_queue_depth` always
   returns 0 there.
6. **`security`: the proxied path does not
   bound or validate request input as the other routes do**, and an authenticated client can tie up the proxy's
   capacity with it [S5, S8]. 1.3.5 shipped a fixed 32 MiB ceiling (GHSA-6q46); the rest is PR 1b.
7. **Leader-box callers bypass the proxy.** `lane_backends.py::_maybe_auto_spawn_server` routes the leader's own
   client and every reused-server sub-sim to `http://127.0.0.1:8100/v1` directly. No proxy cap, count or hold can
   see them [N]. #1609 records the same gap.
8. **The upstream gets the client's `Authorization` verbatim** (`_proxy_request`'s `forwarded_headers`). A client
   holding any key other than the mesh key would get a 401 from the upstream. That is why a distinct principal
   needs #1632's auth rewrite (§5).
9. **`security`: a path spelling can skip
   the context admission check** [delta2]. `_proxy_request` matches the raw `self.path` against
   `_PROXY_INFERENCE_PATHS` and the lane-metrics paths, and forwards that raw path upstream. So the paths the
   checks see are not normalised the way routing is. It was an existing defect, a skipped safety check, and it was
   **fixed in 1.3.5** (`_parse_request_target`: one parsed path for routing, checks and forwarding).
10. **`security`: a request-target form lets
    the client influence the upstream URL** [delta4]. `_proxy_request` builds the upstream URL by joining strings
    (`f"{self.upstream_url}{self.path}"`). `http.server` does not require the target to start with `/`, and
    `utils/http.py::raw_proxy_forward_streaming` does no host check. It was an existing defect, **fixed in 1.3.5**
    (origin form only, and `_upstream_url_for` builds the URL from its parts).
11. **`security`: the request body's framing
    is read from one header only** [delta5]. `_proxy_request` reads `Content-Length` and never checks
    `Transfer-Encoding`, on keep-alive HTTP/1.1 connections (`protocol_version = "HTTP/1.1"`). A request framed any
    other way leaves bytes on the connection that are then read as a further request. That request still passes auth
    on its own headers, so this is not an auth bypass. But behind a front end that shares connections across clients
    (the tunnel), responses can be matched to the wrong request, and a real chunked client loses its body. It was an
    existing defect, **fixed in 1.3.5** (`_framing_refusal`: any `Transfer-Encoding` gets a 411).

**Three request-parsing classes in four rounds** (items 9, 10 and 11, found by the delta rounds on v4, v6 and v7).
Each round found a new class, so this is divergence under CLAUDE.md's cycle rule, and the design pass on parsing
has stopped. Decision 14 took (a), keep `http.server`, and it closes the parsing layer with a bounded checklist,
not further review rounds (§6, §7 PR 1a).

## 2. The front-gate question: can this ride on existing infrastructure?

Mostly yes, and the design does:

- the **admission point** stays `_check_admission` (console PR 3's front-gate note already decided this: generalise
  it, no second limiter);
- the **queue deadline** is `utils/deadline.py::Deadline` (monotonic, never persisted);
- **principal keys** are named key files through `tunnel/keys.py::_ensure_named_key` and `_validated_key`, the
  machinery the mesh key, `llm_server_key` and `console_token` already use;
- the **upstream key rewrite** is #1632's design, not a new one;
- the **waiter** is `scripts/box_quiet.py` (D12: one waiter, not a second one). Its **rig kind is new** in PR 5;
  today it has only `--kind suite|check` [E]. box_quiet stays stdlib-only and never writes the mark itself. The rig
  kind queues and launches `<python> -m maxim leader hold run --holder H --principal P -- <command>`, and that
  `src/` command owns the whole lifecycle: create, read back, run the command, then compare-and-delete. `<python>`
  is resolved through box_quiet's `_child_env` copy, and the launch first asserts that this interpreter imports the
  `maxim` from box_quiet's own repo (the harness-provenance rule; `scripts/lint_harness_provenance.py`). So a stray
  copy of `maxim` cannot write a mark to a different util dir [W, S2];
- the **mark's lock** is `utils/process_lock.py::file_lock`;
- the **config** is the `proxy.*` section through `resolve_setting`;
- the **client side** keeps `HTTPRateLimited` → `BackendOverloaded` → `LLMRouter._note_provider_overload`, which
  already honours `retry_after_s`.

**One new piece:** a FIFO admission queue class. The `Semaphore` cannot do it, because it has no order, no deadline,
no depth and no per-client view. `PeerRateLimiter` is a token bucket, a different job. `runtime/rate_limit.py::
KeyedRateLimiter` is Dormant since 2026-07-14, and the dormancy rule forbids building on it. The class goes in the
existing `runtime/rate_limiter.py` (prefer an existing module), stdlib-only and thread-based. It also gets a
non-blocking `try_admit`, so the ASGI console can use it without blocking its event loop (D6).

**Layering of the console import** [A]. `console/` already imports `maxim.runtime.*` lazily (for example
`console/handle.py` imports `runtime.lane_backends` and `runtime.bootstrap`), and `utils/audit.py::LAYER_RULES` has
no rule keeping `console` from `runtime`. So PR 6 adds no `LAYER_RULES` entry. To keep the console import-light
(ARCHITECTURE.md), `rate_limiter.py` stays stdlib-only, and the console middleware imports it inside the function
that builds the app. PR 6's architecture review re-checks this against the audit's output.

**One route table** [W]. Today three hand-written lists decide routing and auth (`_is_debug_path`, `_route_debug`
and `do_POST`'s `if` chain), and they normalise a path in different orders. PR 4 replaces them with one table,
`_ROUTES`. Each `(method, path or prefix)` maps to a handler, a scope, a hold class and an admission pool. A path is
normalised once: the query is stripped first, then the trailing slash (the order `do_GET` uses). `_check_auth`
reads the scope from that table, and dispatch reads the handler from it. So a route with no scope cannot exist, and
the D1 test scans that one table.

**Normalised once, and only once** [delta2]:
- **Origin-form targets only** [delta4].
  The request target must start with `/`. Any other form, absolute-form included, gets a 400. Parsing it with
  `urlsplit` and accepting it when the authority is the proxy's own was considered and not chosen: refusing is the
  smaller surface.
- **The upstream URL is built from its parts,
  never by joining strings** [delta4]. The scheme, host and port come from config (`upstream_url` parsed once at
  start); the path and query come from the validated route object. A guard test checks that the forwarded URL's
  host and port always equal the configured upstream, whatever the target.
- **A malformed path is refused before
  anything else.** It gets a 400, and that check runs before the scope check. A path is malformed when it contains
  [delta3, delta4]:
  - **any `%`**, whatever escape follows it. A per-escape list fails open: an escaped letter in an inference path
    would miss the exact match, fall to the default entry and be forwarded, and the upstream would decode it
    without the context check;
  - **any `#`** in the request target;
  - **any byte outside printable ASCII** (`!` to `~`), and also `;` and `\` [delta4]. That covers non-ASCII and
    overlong UTF-8. The upstream may fail these closed, but the proxy does not rely on it;
  - a dot segment (`.` or `..`);
  - an empty segment (`//`). Python 3.12's `http.server` already collapses a leading `//`, so the test for this
    targets an inner `//` [delta5].

  No in-tree client sends any of these in a path. Release ids are sha256 hex
  (`hivemind/store.py::is_valid_release_id`).
- **Body framing** (§1 item 11) [delta5].
  A request carrying `Transfer-Encoding` gets a 411, and so does one carrying both `Transfer-Encoding` and
  `Content-Length`. Either way the connection is closed. Only a single, valid `Content-Length` frames a body.
- **Hop-by-hop headers are stripped before forwarding** [delta5]. Added to today's `skip_headers`: `te`, `trailer`,
  `upgrade`, and every header named in the request's `Connection` header.
- **`Expect: 100-continue`** [delta4]. `http.server` answers it before auth runs. That sends no data and reaches
  no upstream, so it is harmless, and it is stated here so that no review mistakes it for an auth bypass.
- **The check covers the path component only.** The query string is split off first and is not checked, so a `%`
  in a query value is allowed and forwarded as it came [delta3]. The query gets the path's byte rule (printable
  ASCII only), with `%` allowed [delta5]. Otherwise building the upstream URL from its parts would raise an untyped
  `UnicodeDecodeError` past the handler. The URL build also turns any parse error into a 400.
- **`GET /` normalises to `""`,** which is mapped back to `/` [delta3].
- **Matching is case-sensitive.** `/V1/chat/completions` matches nothing a principal may use, so it falls to the
  mesh-only default entry [delta3].
- **Dispatch hands the matched route object to its handler.** The object holds the normalised path, the query
  string and the table entry. No handler reads `self.path` again: not `_proxy_request`, not the context check, not
  the lane metrics.
- **PR 1's migration work** [delta3]. Today `self.path` is read in many places, and each moves to the route object:
  - `_handle_debug_logs`, for its query;
  - `_is_debug_path` and `_route_debug`, called with `self.path` from `do_GET`;
  - `_proxy_request`: the inference-path match, the oversize log line, the upstream URL and the stream-interrupt
    log;
  - its tail: the request-log entry, the lane-metrics `/chat/completions` check and the structured log line;
  - the `do_GET` and `do_POST` route parsing.

  A guard test (an AST scan of `leader_proxy.py`) asserts that `self.path` is read only in the dispatch function.
- **The upstream receives the normalised path,** with the original query string re-attached.
- **The four upstream entries a principal may use match exactly,** never by prefix. Prefix matching stays only
  for the `/v1/substrate/bundle/<id>` and admin entries, which are mesh-only.

**The catch-all is fail-closed** [delta]. Today `do_GET`, `do_POST` and `do_HEAD` send any unmatched path to
`_proxy_request`, so it reaches the upstream. In `_ROUTES`, three entries are therefore explicit:
- **the default entry**, for an unmatched GET, POST or HEAD path: forward upstream, **mesh scope only**. A method
  with no `do_X` handler (PUT, DELETE and the rest) already gets http.server's own 501, with no auth, and never
  reaches the upstream, and that stays as it is [delta2];
- **`GET /v1/models`**: forward upstream, scope `inference`, because `_try_discover_served_model` needs it;
- **`OPTIONS`**: the CORS preflight on every path, explicitly with no auth and never forwarded, as today [delta2].

A principal key reaches no upstream path beyond its scopes: exactly `/v1/models`, `/v1/chat/completions`,
`/v1/completions` and `/v1/embeddings`. Any other path is a 403 for it.

**One new persisted file:** the hold mark (§4e). Today no file carries "an experiment holds this leader". The
proxy cannot read `box_quiet`'s state, because `src/` does not import `scripts/` and that state is a waiter's
internals. So `src/` owns the mark's format and its one reader and writer, and `box_quiet` calls that writer.
`atomic_write_json` replaces whatever is there, so it cannot give an exclusive create [S3]. The exclusive publish
(§4e) is added to `utils/atomic_io.py` as its one helper, not hand-rolled at the call site.

## 3. Inputs the admission decision consults, and how each could lie

| # | Input | How it could lie | Fail-closed behaviour |
|---|---|---|---|
| 1 | `Authorization` bearer | Every peer and the game hold the shared mesh key. A key leaks. A crafted non-ASCII token is sent. | An unknown credential gets a 401 (unchanged). The mesh key **never** satisfies a hold. Every principal key is compared with `compare_digest`, and all of them are compared, so the timing does not say which one matched. |
| 2 | Principal key files | Missing, empty, short, group or world readable, a symlink, not a regular file. | Read through `_validated_key`, the leader key's checks. An unusable file disables that principal with one WARNING. A hold naming a principal with no usable key refuses **everyone** and says why. |
| 3 | **The route a principal asks for** [D1] | A principal key, or later a console device token, passes `_check_auth` and reaches `/v1/admin/*` or `/v1/debug/logs`: an experiment key could restart the leader or swap its model. | Every principal carries **scopes**, read from the one route table [W]. The mesh key keeps `{inference, status, debug, substrate_read, substrate_write, admin}`. Every other principal gets `{inference, status}`. `status` covers `/v1/debug/ping`, `/v1/debug/status` and `/v1/debug/version`. Version is included because experiment records stamp `leader_disk_head` from it, and a swallowed 403 would silently leave that stamp as None [W]. A route outside the scope gets a 403, checked in `_check_auth` itself, before any handler runs. `/v1/admin/*`, `/v1/debug/logs` and the substrate routes stay mesh-key only. |
| 4 | Self-reported labels (`X-Maxim-Client`, `X-Maxim-Request-Id`) | Anyone can set any value. | Display and accounting only. Never consulted for admission. Capped at 64 chars of `[A-Za-z0-9._:-]`, otherwise dropped. |
| 5 | Source IP (`client_address`) | Through the tunnel every caller is 127.0.0.1. Over Tailscale it is per node, but the experiment harness and the game share one client machine (D17, no-harness lesson). | Accounting sub-key under a principal only. `X-Forwarded-For` is never read. |
| 6 | The hold mark file | Stale (its holder died), malformed, a future `_format_version`, a symlink, another user's file, a hand edit, two writers at once [S3]. | Opened `O_NOFOLLOW`, must be a regular file owned by our uid and not group or world writable. Anything unreadable or invalid is **held by `<unreadable mark>`**, and all inference is refused with the path and the fix. A stale holder stays held until an operator releases it (decision 4). Created exclusively; cleared only by compare-and-delete (§4e). |
| 7 | **A missing mark** [S2] | The writer and the proxy resolve different util dirs (a scratch HOME, sudo, a worktree's env), so the writer's mark is never seen and the hold silently does nothing. | Missing means "not held", so the writer cannot trust its own write. It reads the hold back from the proxy (`/v1/debug/status` → `capacity.hold`), and refuses to start its command unless the proxy names its holder. The status also reports `hold.mark_path`, so a mismatch shows where each side looked. |
| 8 | The holder's name in the mark | Text that reaches every refused client's logs. | `[A-Za-z0-9._:-]{1,64}`, otherwise the mark is invalid (row 6). The body still goes through `url_scrubbed` (#1801). |
| 9 | Config `proxy.*` | Malformed, negative, 0, a cap above the upstream's slots, an older file whose 0 meant "unlimited" [A]. | `resolve_setting` raises `ConfigurationError` at start (no more "invalid, using 4"). **`max_concurrent`'s 0 is refused where it is used, from env or config** (decision 6, re-decided 2026-12-05): by `resolve_setting` and at `start_leader_proxy`, never on the load path, so `maxim config unset` and doctor still work (§4b). Today it means unlimited, and an unlimited cap on a one-slot upstream is §1's defect. Refusing a value that used to be valid changes what the key means, so PR 1a carries a meaning-change format bump (§4b). The cap key is the new `proxy.max_inflight` (≥ 1, absent = auto, PR 2). `max_concurrent` caps only when set explicitly; its default 4 never caps. `proxy.rate_limit_rpm` and `cloud.max_lanes` keep 0 (unlimited, none). Doctor warns when the cap is above the resolved slots. |
| 10 | Env `MAXIM_PROXY_MAX_CONCURRENT` / `_RATE_LIMIT_RPM` | Leaks from a shell or into a test. | It stays the env layer of `resolve_setting`. PR 1 adds a conftest autouse scrub for both, because it changes their read path. |
| 11 | `Content-Length` / the body | See §1 item 6. | Validated and bounded, and read **before** a slot or a queue place is taken [S5]. The bound is sized from `n_ctx`, not a flat 1 MB, so long-context and vision requests fit [N]. The 413 context check also runs before queueing, so a doomed request never takes a place. |
| 12 | The upstream's reported state (which spawner owns it, `/props`) | A reused or foreign server has no spawner of ours. A foreign server reports 8 slots it lacks. `llama_cpp.server` has no slots endpoint. | Unknown means **1**. An explicit config value wins. A probe can lower the default but never raise it above config. |
| 13 | Time, and the client's deadline header | Wall clock jumps. macOS monotonic time pauses while the machine sleeps. A client sends a huge, negative, `inf` or `NaN` deadline: `min()` with a NaN is order-dependent [S6]. | Deadlines are `Deadline` (monotonic). Wall time only for display (`since`). `X-Maxim-Queue-Deadline-S` must parse as finite and > 0 (`math.isfinite`), or the request gets a 400; it can only shorten the server's deadline. A sleep stretches a wait, and that is accepted. |
| 14 | Method and path | GET and HEAD skip admission today (§1 item 2), and so does the ping's upstream probe [S1]. | Every request forwarded upstream passes the hold check. The slot queue covers the inference paths (`_PROXY_INFERENCE_PATHS` plus `/v1/embeddings`). `/v1/models` stays un-queued until #1609 decision 4 makes the proxy answer it itself. The ping's probe becomes keyless (401 = ready; #1609 decision 1), so it never takes the upstream lock. |
| 15 | The client's connection | It disconnects while queued, or it holds a connection open without finishing its request [S5, S6]. | The socket timeout is set per phase. A short timeout covers reading the request. Once admitted, the timeout is raised above twice the resolved keepalive interval, because a socket timeout bounds sends too, and a TTFT keepalive must not trip it [W]. The proxy caps its open connections. A refusal over the cap is a **429** with `"type": "proxy_connections_full"` and `Retry-After`, so a Maxim peer reads it as overloaded, not `BackendDown` [W]. A waiter wakes every 0.5 s and peeks at its socket (`MSG_PEEK`); an EOF gives its place up. It peeks once more, non-blocking (`MSG_PEEK \| MSG_DONTWAIT`), at dequeue, so an orphan never takes the slot. |
| 16 | Leader-box callers on :8100 | They use the slot without passing the proxy, and they bypass the hold too [N] (§1 item 7). | Not closable inside the proxy. The advertised capacity says `"counts_loopback_direct": false` until decision 8 lands. The rig kind's drain check cannot see them either; it says so in its output. |
| 17 | **Where the experiment key lives on the client machine** [S4] | `peer/config.py::apply_peer_config_to_env` and `lane_backends.py::_project_env` project `peer.yml` and `config.json` into `MAXIM_LANE_LARGE_REMOTE_API_KEY`. `~/.maxim` is shared, and `utils/child_env.py::child_env` passes the environment through. So the natural operator step, putting the key in config, hands it to the game. | The key lives in its own store, which no projection reads (§5). It is never written to `peer.yml`, `config.json` or `maxim peer key set`, and it never reaches a process environment (#1371): it is passed by file descriptor (§5, decision 13) [W]. A guard scans `src/` to check that no projection or config reader opens that store. |

**What D12 can and cannot promise.** The proof is holding a key the game is not configured with. That guards
against accidental co-scheduling on the operator's own machine. It is no defence against a hostile co-tenant who can read
the harness's key, and the note does not claim one. **An `--insecure` proxy** (`maxim oasis serve --insecure`) has
no principal at all, so a hold on one refuses every inference request [N].

## 4. The design, piece by piece

**Order inside a request:**
1. auth, which yields a principal and checks the route against its scopes [D1];
2. the bounded body read (400/413) [S5];
3. the context check (413);
4. the hold check (503);
5. the rate limit (429);
6. the queue;
7. forward the request;
8. release in `finally`.

No slot or queue place is held before step 6. Today the context check runs inside
`_ProxyHandler._proxy_request`, after `_check_admission` [E]. Moving it ahead of the queue is an extraction: it
becomes a pre-admission phase of its own, in PR 1. That extraction also counts toward the touch rule's shrink of
`_proxy_request`. When a waiter is dequeued, the hold is checked again and its socket
is peeked again, so a hold that starts while it waits still refuses it, and a client that left does not take the
slot.

**(a) A bounded FIFO with a deadline.** `AdmissionQueue(slots, max_queue, timeout_s)` holds one `threading.Condition`,
a `collections.deque` of tickets and an in-flight count. `admit(principal, deadline) -> Ticket | Refusal`. A ticket
is a context manager that releases exactly once. The head ticket is admitted when `in_flight < slots`. A waiter
leaves on its deadline, on a disconnect or on a hold.
- **The deadline covers queueing only**, never generation. It is
  `min(proxy.queue_timeout_s, X-Maxim-Queue-Deadline-S)`, with the header validated per input row 13. The default is
  60 s.
- **The client's budget** [S6]. `_MaximPeerBackend` sends `X-Maxim-Queue-Deadline-S` derived from its own remaining
  budget: its timeout, minus the generation time it must keep for itself (its `max_tokens` at the lane's observed
  rate, with a floor). So a request is never admitted after its caller has given up. Without the header, the
  server's 60 s stands.
- **cloudflared's silent window** [S6]. No byte goes out while a request is queued, and the TTFT keepalive starts
  only once the upstream sends its headers. Through the tunnel, the queue wait plus the silent time before the first
  upstream byte must stay under the edge's idle cut of about 100 s. The 60 s default keeps 40 s for that. A loopback
  source, which is where tunnel traffic arrives, never waits more than 60 s, whatever its header says. Item 1
  measures the time to the first upstream byte under load. If that leaves too little margin, the alternative is to
  send a stream request's 200 and SSE headers at admission. That is decided from the numbers, not now.
- **This also bounds #1609's condition 7** (a queued call outliving the 300 s proxy timeout).
- **The client sees 429** in two cases:
  - the queue is full, with `"type": "proxy_queue_full"`;
  - the deadline passed, with `"type": "proxy_queue_timeout"`.

  Both carry a `Retry-After` header (whole seconds: the mean service time times the position, clamped to 1–30),
  `X-Maxim-Queue-Depth` and `X-Maxim-Capacity`. The body is OpenAI-shaped, like the 413:
  `{"error": {"message", "type", "code": 429, "retry_after_s", "queue_depth", "capacity"}}`. A Maxim peer then gets
  the hint through the existing `HTTPRateLimited` path, with no client change.
- **Per-client share:** one principal-and-IP key may hold at most `max(1, max_queue // 2)` places (decision 10)
  [N]. During its own hold the holder's principal is exempt from the share, since it is the only one admitted. It
  stays bound by `max_queue`.
- **Substrate routes get their own semaphore of 4**, the old default, so they never take an inference slot.

**(b) A cap that defaults to the upstream's real parallelism (decision 6, re-decided 2026-12-05).** A new key,
`proxy.max_inflight` (`int | None`, ≥ 1, None or absent = auto), carries the cap. It is config-only
(`_CONFIG_ONLY_FIELDS`, decision 9(a)), with no env alias and no scrub. Both keys are read through `resolve_setting`
(fixing §1 item 1). A new resolver, `_resolve_upstream_slots`, gives `(slots, source)`:
- an explicit `max_inflight` (`"config"`);
- else this process's spawner, when it is `llama_cpp.server`, gives 1 (`"spawner:llama_cpp.server"`);
- else anything unknown or reused gives 1 (`"unknown"`).

**The admitted cap** is those slots, lowered to `max_concurrent` only when `max_concurrent` is set explicitly (it
appears in `explicit_paths`, or its env var is set). Its default 4 is never a ceiling, so an explicit `max_inflight: 8`
or a future `--parallel 8` branch is never silently capped by a value nobody chose. Doctor reports the effective cap
and its source, and warns when it is above the resolved slots. The resolver and `max_inflight` land **with the queue**
(PR 2), never after it, so the queue never fronts a cap of 4 on a one-slot upstream [S7]. Until PR 2, an explicit
`max_concurrent: N` gives N and an unset one keeps today's 4.

**What an existing value means** [A]. Two steps change the config format:
- **PR 1a's meaning-change bump, 1.5 → 1.6.** `max_concurrent: 0` means "unlimited" today, from the env (the only
  layer that works) and in config.json (read, but never applied). From PR 1a it is refused **where the value is
  used**, not where the file is loaded: `resolve_setting` for this key (which covers env and config alike) raises
  `ConfigurationError`, and `start_leader_proxy` refuses to start, at any version and from either layer. The load
  path (`config_loader.py::_range_check_int`) keeps accepting 0, because `maxim config unset` loads the file
  before it edits it (`config_writer.py::mutate_config`), and `maxim doctor` must still run; doctor reports the 0
  as a FAIL. The error names the fix: `maxim config unset proxy.max_concurrent`, or
  `set … N`, and for the env, unset `MAXIM_PROXY_MAX_CONCURRENT`. The leader refuses to start rather than silently
  changing from unlimited to a cap. persistence-config.md's config.json 1.2 rule makes this a format bump, because
  a key's meaning changes. The refusal lands in the same PR that makes the config layer live, so a config.json 0
  never becomes live unlimited admission (v9 review S3).
- **PR 2's additive step, 1.6 → 1.7,** for `max_inflight` and §4's queue keys.

A file then resolves like this:
- **`max_concurrent: 0`** (env or config, any version): refused, as above. No version key is needed for this row.
- **`max_concurrent: N ≥ 1`**: explicit. Until PR 2 it is the cap; from PR 2 it is a ceiling on the resolved slots.
  Doctor and the start log WARN when it is above the resolved slots ("a ceiling only; set `proxy.max_inflight` to
  raise the cap"), so an operator whose explicit 8 narrows to the auto 1 at PR 2 is told.
- **`max_concurrent` absent, or a `< 1.2` full dump's 4:** not a ceiling. A full dump never chose its 4. Since the
  default 4 is never a ceiling, v8's "default before 1.2" lookup is not needed: a dumped 4 and the default 4 behave
  the same.
- **`max_inflight` absent or `null`:** auto. Every file older than 1.7 lands here.
- **`max_inflight: N ≥ 1`:** explicit. A 0 or a negative is a `ConfigurationError` that names the fix.

Each of these gets an append-only row in `tests/fixtures/config_resolution_by_version.json`, driven by
`tests/unit/test_config_format_version_856.py`. That fixture's `proxy` block today pins `proxy.max_concurrent` as
`unset`. That fixture records only set or unset per version, so the refused 0 is tested in config_loader's and
doctor's own tests. PR 1a's 1.6 still adds a `"1.6"` entry to `config_schema_by_version.json` (the same field list
as 1.5) and a carry-forward `"1.6"` row to `config_resolution_by_version.json`, so
`test_the_current_version_has_a_pinned_resolution` holds. `proxy.max_inflight` gets fixture rows with PR 2's 1.7 step.

**Conditional:** if item 1's numbers lead the owner to serve llama.cpp's own `llama-server` with `--parallel N`,
the resolver gains one branch that reads the server's reported slot count (it is believed to be `/props`'s
`total_slots`; verify it on the pinned build). That branch is never built before that decision.

**(c) Advertised capacity.** It goes on `/v1/debug/status`, which is proxy-owned and keyed; `/v1/models` is still
the upstream's until #1609 decision 4. A new `capacity` block holds:
- `slots` and `slots_source`;
- `in_flight`, `queued`, `max_queue` and `queue_timeout_s`;
- `in_flight_other`: the in-flight count for every principal except the holder, which the drain check reads;
- `counts_loopback_direct`;
- `hold`: `{held, holder, principal, since, holder_alive, mark_path}`.

The same `X-Maxim-Capacity` / `X-Maxim-In-Flight` / `X-Maxim-Queue-Depth` headers go on every proxied reply. They
come from the queue's own counter (fixing §1 item 4). `_queue_depth()` and #1609's ping read that counter, never
`LaneMetrics`. When #1609 decision 4 lands, the proxy-served `/v1/models` carries the same block as a `maxim`
extension field. Overdrive sets `max_in_flight` from `slots`.

**(d) Per-client accounting.** Keyed by `(principal, source IP)`, in a bounded table (64 entries, LRU). That table
also replaces the rate limiter's unbounded per-IP bucket dict. Each entry holds in-flight, queued, admitted,
refused-by-reason, maximum and mean wait, and last seen. The self-reported label (input row 4) shows beside the entry.
It is served on `/v1/debug/status` to bearer callers, with no key material. Only the principal's name is shown.

**(e) D12's hold mark.** The file is `<maxim util dir>/leader_hold.json`:
`{"_format_version": "1.0", "holder", "principal", "since", "pid", "pid_start"}`.

Writing and clearing the mark [S3]:
- **Create** through a new `utils/atomic_io.py::atomic_create_json`. It writes and fsyncs a temp file, `os.link`s
  it to the mark's name, unlinks the temp file and **fsyncs the directory** [W]. An existing mark is a
  `FileExistsError`, and that is a refusal naming the current holder, never an overwrite. It wraps
  `with_format_version`, and the reader calls `check_format_version`.
- **Clear** with a compare-and-delete under `file_lock`: re-read the mark, and unlink it only if `holder`, `pid`,
  `pid_start` and the inode are the caller's.
- **`maxim leader hold release`** [W] shows the operator those four values, and takes no lock while it waits for
  the answer. After a yes, it takes `file_lock`, re-reads the mark, and deletes it only if all four still match
  what it showed. A new holder's mark, created while the prompt waited, therefore survives, and the command says so.
  Every delete, here and in `hold run`'s own clear, fsyncs the directory after the unlink [delta].
- **The proxy's cache** of the mark is keyed on `(st_ino, st_mtime_ns, st_size)`, so a replace within one mtime tick
  is still seen.

The one writer and reader live in `src/maxim/runtime/` and are reached two ways:
- `maxim leader hold run`, launched by `scripts/box_quiet.py`'s new rig kind **on the leader host** (§2), creates
  the mark before its command and clears it after;
- `maxim leader hold release` clears a stale one, after printing the holder and asking.

**Read-back before the command starts** [S2]. After it creates the mark, the rig kind polls the local proxy's
`/v1/debug/status` (mesh key, through `utils/http.py`). It starts its command only when:
- `capacity.hold.holder` is its own holder;
- `capacity.hold.mark_path` is the path it wrote;
- `in_flight_other` is 0 (decision 5's drain).

If any of these does not hold within its timeout, it clears its mark and exits non-zero, naming what it saw. The
experiment harness on the client machine makes the same check with its own key (the `status` scope) before its
first run. So a hold that the proxy cannot see stops the experiment, instead of passing in silence.

There is **no remote endpoint** that sets or clears a hold (decision 11): the mesh key is held by the very clients
the hold refuses.

**While the mark is set:**
- **Inference.** A request from the named principal is admitted as usual. Every other request gets **503**, with
  `Retry-After: 300` and
  `{"error": {"message": "Leader held by experiment 'exp63' (principal 'experiment') since 2026-11-28T14:02Z; non-experiment clients are refused (D12). Retry later.", "type": "leader_held", "code": 503, "holder", "principal", "held_since", "holder_alive", "retry_after_s"}}`.
  When `pid` + `pid_start` no longer name a live process, `holder_alive` is false. The message then adds "the holder's
  process has exited; an operator on the leader host runs `maxim leader hold release`" [N]. Waiters already queued are
  refused the same way.
- **Admin routes** [S1]. Every `/v1/admin/*` (update, install, restart, llm-swap) gets the same 503, whoever sends
  it. The mesh key cannot tell the operator from the game, so the operator releases the hold first, or acts on the
  leader host's CLI.
- **Debug and substrate routes** [S1, W]. Each route's hold class is in the route table, and none is left
  unclassified:

  | Hold class | Routes |
  |---|---|
  | **served** (read-only, never touches the upstream) | `ping` with its now-keyless probe, `status`, `version`, `metrics`, `heartbeat`, `logs`, `last-requests` (still loopback only), `install-status`, `deps`, and the substrate reads |
  | **served, own pool** | `/v1/substrate/contribute`: it writes the oasis store, not the LLM, so it is no co-scheduling risk |
  | **refused** (like inference) | any route that reaches the upstream with a key, including `/v1/debug/vram`, which makes a keyed upstream probe through `served_n_ctx(..., api_key=upstream_key)` [delta], and the default catch-all entry |

Requests already in flight finish (decision 5); the read-back above waits for them. On the client side,
`_MaximPeerBackend._typed_http_failure` gains one branch: a 503 whose body type is `leader_held` becomes
`BackendOverloaded(retry_after_s=…)`, with the holder in `detail`. The `fix_hint` stays static. Without that branch
the holder's name is lost in `BackendDown`. That client branch is part of the same contract, so it ships in the same
PR.

**Config keys and env.** The new keys are `proxy.max_queue` (default 8), `proxy.queue_timeout_s` (default 60) and
`proxy.max_connections` (default 64) [S5]. They are **config-only** (`_CONFIG_ONLY_FIELDS`), with no env alias, so
no new conftest scrub is owed for them (decision 9). Adding them is PR 2's additive 1.7 step (#856), shared with
`max_inflight` (§4b). PR 1a's 1.6 is the separate meaning-change bump. The existing `ProxyConfigSection` is SHAPE-FROZEN, and that exception covers
config sections. If the owner wants env aliases, each needs an autouse scrub in `tests/conftest.py` in the same
commit, and a row in llm-routing.md §7.

## 5. How a client proves it is the experiment (D12)

| Option | How it proves | Verdict |
|---|---|---|
| A. A label header (`X-Maxim-Principal: experiment`) with the mesh key | It proves nothing. Every mesh-key holder, the game included, can send it. | Rejected. |
| B. The source address | The harness and the game run on the same client machine. Through a tunnel every caller is 127.0.0.1. | Rejected. |
| C. A per-hold ephemeral key, minted when the hold starts and dead when it ends | It is strong and self-revoking. But the key is minted on the leader host and has to reach the client machine's harness for every run: by hand, or over a new remote surface. | Workable, with more operator steps each run. |
| **D. Named principal keys, scoped** (recommended) | Each key is made once on the leader host with `maxim tunnel key add <principal>` (scopes `{inference, status}`, [D1]). It is a 0600 file through `_ensure_named_key` that names its principal. It is copied once to the harness. A hold names the principal it admits. The game's clients keep the mesh key. | **Recommended.** It also gives (d) its principal. The same table later carries the console's per-device tokens (console_tunnel_hardening PR 4), which get their own scopes and never `admin` on the proxy. |

**The client-side store** [S4]:
- The experiment key lives in `maxim_config_dir()/principal_keys/<principal>` on the client machine: 0600, read by
  `_validated_key`. It is outside `~/.maxim`, `peer.yml` and `config.json`.
- Only the harness reads it, by an explicit `--principal-key <name>` argument.
- **It never reaches a process environment** [W]. Putting it in `MAXIM_LANE_LARGE_REMOTE_API_KEY` would break
  #1371's rule that keys are carried on the provider entry, never in process env: every grandchild of a sub-sim
  would inherit it. So the harness opens the key file and passes it **by file descriptor**:
  - it launches each sub-sim with `pass_fds=(fd,)` and a new `--lane-key-fd N` flag;
  - the sub-sim reads the key once at startup, puts it on the large lane's provider entry as a resolved key (the
    #1371 path, `types.py::resolved_entry_key`), and closes the descriptor;
  - `subprocess`'s `close_fds` default then keeps the descriptor from reaching anything the sub-sim starts.
  - **The cost** [delta]: a child the sub-sim starts that needs the large lane itself has no key. It gets a loud 401
    (`BackendAuthFailed`), never a silent fallback. Such a child must be handed its own descriptor in the same way.
    The PR lists every sub-sim child that builds a router.
- **Decision 13 asks which carrier.** The alternative is a key-file path flag, `--lane-key-file PATH`. A path is
  simpler, but every process that can read that path can read the key.
- The game is a separate process tree that never runs through the harness, so nothing hands the key to it.
- **Guards:**
  - a `src/`-wide scan checks that `apply_peer_config_to_env`, `_project_env` and every config reader leave
    `principal_keys/` alone;
  - a test checks that neither the harness's nor the sub-sim's `os.environ` holds the key;
  - a test checks that a grandchild of the sub-sim cannot read the descriptor.

D, and C as well, need the proxy to **stop forwarding the client's `Authorization` upstream** (§1 item 8), because
the upstream knows only its own key. That rewrite is #1632's design: authenticate the client at the proxy, and send
the server's own key upstream. So #1632 lands first, and the principal PR rides on it (decision 2). The harness also
stamps the principal it used in `report.json`, so a run's record says whether it held the leader. That is M1's
territory, and it is noted here, not built.

## 6. Owner decisions (asked together; the recommended, strict option first)

1. **Experiment identity:** (a) scoped named principal keys, option D; (b) a per-hold ephemeral key, option C.
2. **Order with #1632:** (a) #1632 lands first, then principals ride its upstream-key rewrite; (b) this line rewrites
   upstream auth to the mesh key itself (it duplicates #1632's boundary, so it is not recommended).
3. **Hold refusal status:** (a) 503 + `Retry-After` + `"type": "leader_held"`; (b) 429; (c) 423.
   - Against (b): Overdrive's planned handling of a 429 is to classify it as overloaded (release_1_3_5.md §Line 6,
     "Overdrive's side": "classify a 429 as overloaded"), that is, a short retry [A].
   - "It would keep retrying through a hold that lasts hours" is this note's inference from that classification.
     No Overdrive record says how long it retries.
4. **A stale or unreadable mark:** (a) it refuses everyone until an operator runs `maxim leader hold release`;
   (b) it expires on its own when the holder's pid and start time are gone.
   - **The cost of (a)** [N]: after a crashed experiment, every client (the game, peers, remote admin) is refused
     until someone logs in to the leader host and releases the hold. On an unattended leader that can be hours.
   - The 503's `holder_alive: false` makes the cause visible, but it does not shorten the wait.
5. **Work in flight when a hold starts:** (a) let it finish, and the hold counts as taken only after the read-back
   sees `in_flight_other == 0`; (b) cancel it.
6. **The default cap, and what an existing `0` means** [A, E]:
   - **OWNER DECISION 2026-11-28: (b)**, the additive `proxy.max_inflight` key. **Re-decided 2026-12-05:** v9's
     review showed (b) cannot keep "no key changes meaning". An env `0` (unlimited) becomes a cap under any combine
     rule, and the default 4 would silently cap an explicit `max_inflight`. So `max_inflight` stays the cap key, a
     `max_concurrent` of 0 is **refused loudly** with a meaning-change bump (0 only), `max_concurrent` caps only when
     set explicitly, and its default never caps (§4b). Also recorded: decisions 1–5, 7–11 and 13 take option (a). Decision 12 took (a): the fix shipped in 1.3.5 and the advisory, [GHSA-6q46-55c7-j3qr](https://github.com/dennys246/Maxim/security/advisories/GHSA-6q46-55c7-j3qr), was published with it on 2026-12-05, with a 32 MiB fixed outer body ceiling that this note's n_ctx-derived bound must take the smaller of (or replace on purpose). Decision 14: see its entry (re-decided (a), 2026-12-05).
   - (a) auto (1 for `llama_cpp.server` or an unknown upstream; an explicit value wins). `max_concurrent`'s 0 is
     refused from PR 1 on, through a config format bump to 1.6 and the migration in §4b.
     - The cost: a leader whose config.json or env carries `0` refuses to start after the upgrade, until the
       operator unsets the key.
     - It ships as a `.changed.md` fragment and a note to Overdrive.
   - (b) additive only: a new key, `proxy.max_inflight` (≥ 1, absent = auto), wins when present.
     `max_concurrent` keeps its meaning (0 = unlimited, now with a doctor FAIL), with no format bump past the
     additive minor.
   - (c) keep 4, with 0 meaning unlimited.
7. **The dead `proxy.max_concurrent` / `rate_limit_rpm` config keys:** (a) fix them in PR 1, because they share this
   PR's root cause ("Filing is not fixing"); (b) file them.
8. **Leader-box callers on :8100:** (a) route them through the proxy, in their own PR after #1632, so every
   consumer is admitted, counted and held; (b) document the gap (`counts_loopback_direct: false`) and leave it.
9. **New keys:** (a) config-only, with no env alias and no scrub; (b) env aliases, each with its scrub.
10. **Fairness:** (a) one client key may hold at most `max(1, max_queue // 2)` places, and the holder is exempt
    during its hold; (b) a pure global FIFO.
11. **Who sets a hold:** (a) only a local process on the leader host (the rig kind); (b) a `/v1/admin/hold`
    endpoint (refused unless it needs a principal other than the mesh key).
12. **Disclosure, and how the fix ships, for §1 items 6, 9, 10 and 11** [S8, delta2, delta4, delta5]:
    - (a) treat it as an unpublished security fix:
      - PR 1 is never pushed as an early draft, and it keeps a local full suite (M64's exception);
      - this note is pushed only with item 6, rows 11 and 15 and PR 1's hardening bullets at their present level;
      - the detail goes in a private advisory, published with the fix;
    - (b) it is an authenticated-only denial of service: publish the detail now, and PR 1 follows the normal draft
      flow.
13. **How the experiment key reaches a sub-sim** [W]: (a) a file descriptor (`--lane-key-fd`), so the key never
    appears in env or argv and a grandchild cannot inherit it; (b) a key-file path (`--lane-key-file`); (c) the
    `MAXIM_LANE_LARGE_REMOTE_API_KEY` env override, a stated exception to #1371 (not recommended).
14. **The parsing layer** (the cycle rule's
    audit question) [delta5]. Keep hardening a hand-rolled HTTP/1.1 proxy on `http.server`, or move the proxy's
    request parsing to a maintained HTTP stack?
    - **OWNER DECISION 2026-12-05: (a), keep `http.server`,** with the 1.3.5 rules and a **bounded request-parsing
      checklist** (§7 PR 1a). It was first taken as (b), h11, on option text that overstated h11, and re-decided the
      same day.
      - **What a probe of h11 0.16 (the installed version, server role) showed:** it accepts an absolute-form
        target (`http://host/…`), it accepts `Transfer-Encoding: chunked`, also together with `Content-Length`
        (TE wins), and it reads a POST with no length as an empty body. It refuses only conflicting
        `Content-Length`, an unknown or repeated TE, malformed syntax and oversized headers, and it never answers
        411.
      - So h11 would remove part of one of the three classes (framing), and none of the path or target rules,
        under any option (uvicorn parses with h11 or httptools). It would also cost every response write, the
        keepalive emitter's included, a route through a non-thread-safe h11 connection.
    - **The evidence:** three request-parsing classes, one per delta round (§1 items 9, 10 and 11):
      - a path spelling skips a check;
      - the request-target form steers the upstream URL;
      - the body's framing is read from one header.

      Items 6 and 2 are older neighbours of the same layer.
    - **(a) Keep `http.server`, with PR 1's hardening.** It is the smallest change, with no new dependency and no
      change to the threading, keepalive or streaming code. The cost: every rule (target form, bytes, framing,
      hop-by-hop) is ours to get right. The rounds so far suggest the list is not finished, and each new class is
      found only by review.
    - **(b) Parse requests with h11.** It is already installed with every pymaxim, through httpx and httpcore; verify
      the pinned range. *(v8's claim, corrected above: h11 does not reject target forms or chunked framing.)* The proxy's threads and
      `write_lock` keepalive stay. The cost: the request loop in `_ProxyHandler` is rewritten (reading, chunked
      responses, close semantics). That is about M-size, plus a re-review of the keepalive invariant
      (llm-routing.md).
    - **(c) Move the proxy to uvicorn/ASGI,** as the console already runs. That gives one admission primitive for
      both, and console PR 6 gets simpler. The cost: the largest change. uvicorn is only in the `[console]` extra,
      so a leader would gain a dependency. The keepalive emitter, streaming forward and every handler become
      async. And the "no FastAPI/uvicorn dep" design in `leader_proxy.py`'s docstring is reversed, which needs a
      DECISIONS entry.

    httpx has no server side of its own; its HTTP/1.1 parser is h11, which (b) uses directly. Whichever path is
    taken, the §1 items 9 to 11 fixes in PR 1 are needed now, because the defects are live today.

## 7. The PR slicing

Every slice gets the three-lens review, a `changelog.d/` fragment, and a test proven by deleting the mechanism it
guards. `_ProxyHandler._proxy_request` is pinned at 324 lines, so the touch rule applies: each edit moves its code
out into a helper, and the function shrinks.

1. **Truthful refusals and input hardening** (S–M; labels `security` + `silent-wrong` [S8]). PR 1 has two halves:
   the public **PR 1a**, which follows M64's normal draft flow, and **PR 1b**, which stays under decision 12(a) (owner,
   2026-12-05). 1b is never pushed as an early public draft, and it gets a local full suite. 1b lands after 1a. 1a carries everything below except the bullets marked **(1b)**.
   - **The request-parsing checklist (decision 14(a)).** A test table in `tests/unit/test_leader_proxy.py`, whose
     row set is defined by citation, not by judgment: **every recipient or server requirement (MUST, MUST NOT,
     SHOULD) in RFC 9112 §2–§7, §9 (connection management) and §11 (security, including §11.2 request smuggling),
     and in RFC 9110 §5 (fields), §9.1 (methods) and §10.1.1 (`Expect`).** Each row is keyed by section and
     requirement and says one of two things: "enforced by <the 1.3.5 or PR 1a code, or the stdlib>", with a request
     that must be refused, normalised or answered as the rule says; or "N/A because <reason>". There is no silent
     omission, so the list is closed by its citation rather than by review. That is what "bounded" means here: a
     rule outside the cited sections is out of scope by definition, and widening the citation is a reviewed
     change. The GHSA-6q46 tests stay unchanged as rows of it.
   - **Config:**
     - `resolve_setting` for both `proxy.*` keys, which makes them live (§1 item 1);
     - `max_concurrent`'s **0 refused** at start, from env or config, with the 1.6 meaning-change bump and its tests (§4b);
     - an explicit `max_concurrent: N` is honoured, and an unset one keeps today's 4 until PR 2's resolver;
     - the load path still accepts 0 for all three of `cloud.max_lanes`, `proxy.max_concurrent` and
       `proxy.rate_limit_rpm`, so no `_coerce_int` / `_range_check_int` set split is needed (v8's [E] item, dropped).
   - **Refusals:** a `Retry-After` header and `X-Maxim-Queue-Depth` on every 429.
   - **Counter:** an honest proxy in-flight counter behind `_queue_depth()`, exposed as `capacity.in_flight` (the
     rest of the block comes in PR 3). It is given to #1609's ping, and `b1_floor_run.py::rig_problems` and its run
     record are repointed to it [W].
   - **Extraction:** the context check moves out of `_proxy_request` into a pre-admission phase [E].
   - **Path normalisation, target form, framing and hop-by-hop headers (§1 items 9–11): shipped in 1.3.5**
     (`_parse_request_target`, `_upstream_url_for`, `_framing_refusal`, the extended `skip_headers`). PR 1a only
     adds their checklist rows. PR 4's route table builds on `_RequestTarget` and does not write a second
     normaliser.
   - **Input hardening (1b, under 12(a)):**
     - the input bound and validation (§1 item 6), sized from `n_ctx` and never above 1.3.5's 32 MiB ceiling;
     - the per-phase socket timeout, kept above twice the keepalive interval while a reply streams [W];
     - the connection cap, whose refusal is a typed 429 [W];
     - `do_POST` reads and bounds the body **before** it takes a slot [S5].
   - **Upstream probe:** the ping's upstream probe becomes keyless [S1]. If #1609's PR lands first, its change is
     used, and there is one implementation, not two.
   - **Substrate:** a semaphore of its own.
   - **Tests:** conftest scrubs for both env vars.

   Guards in `tests/unit/test_leader_proxy.py`:
   - a config-only `max_concurrent` applies, and its 0 (from config or env) is refused at `start_leader_proxy`,
     naming the fix; a config.json holding the 0 can still be `maxim config unset`, and `maxim doctor` still runs
     and reports it as a FAIL;
   - the retry hint round-trips to `BackendOverloaded.retry_after_s`;
   - a header-only depth reaches `_parse_queue_depth`;
   - the input-hardening tests (the GHSA-6q46 fix in 1.3.5 added them);
   - (1b) a slot stays free while a client has not finished sending;
   - (1b) a keepalive-paced stream outlives the read-phase timeout;
   - (1b) the connection-cap refusal maps to `BackendOverloaded`;
   - `rig_problems` reports a proxied request as in flight;
   - an unset `max_concurrent`, and a `< 1.2` dump's 4, both keep today's 4 (never a ceiling once PR 2 lands);
   - `rate_limit_rpm: 0` still loads;
   - the request-parsing checklist table, every row enforced;
   - every spelling of an inference path
     gets the context check or a 400. The test uses a table of variants: escapes, a raw `#`, out-of-range bytes,
     and a target that is not in origin form, each described generically here, with the literals in the test file
     only. Nothing upstream sees the raw path, the forwarded host and port always equal the configured upstream,
     and `self.path` is read only in dispatch. The GHSA-6q46 fix in 1.3.5 added them
     [delta2, delta4];
   - body framing: a request with
     `Transfer-Encoding`, or with both framing headers, gets a 411 and its connection closes, with no further
     request read from it. The hop-by-hop headers are never forwarded, and a non-ASCII query gets a 400, not an
     untyped error [delta5].
2. **`AdmissionQueue` and the slots resolver** (M) [S7]. The queue and its deadline replace the semaphore, and
   `_resolve_upstream_slots` lands with it, so the default cap is 1 from the first queued build. Also: the
   header's validation, the client's deadline header from `_MaximPeerBackend`, the dequeue peek, the new config
   keys (`max_inflight`, config-only with its ≥ 1 range check, and the queue keys) and their additive 1.7 step, with
   `max_inflight`'s fixture rows. The ceiling rule (§4b): an explicit `max_concurrent` lowers the cap, and its
   default never does. Guards, as thread tests:
   - FIFO order;
   - the deadline giving a 429, and a full queue giving a 429;
   - a NaN, `inf` or negative header giving a 400;
   - release on every exit path, including an upstream exception;
   - a disconnected waiter freeing its place, and a waiter that disconnects right at dequeue not taking the slot;
   - the `max(1, …)` share;
   - an unknown upstream resolving to 1.
3. **Advertising** (S): the `capacity` block and its headers, the doctor warning, and the `.changed.md` fragment.
   Guard: a test of the status payload's shape. Overdrive is told.
4. **Principals, scopes, the route table and accounting** (M, **after #1632**): `maxim tunnel key add|list|revoke`;
   the one `_ROUTES` table [W]; auth returns the principal and checks its scope; the client-side `principal_keys/`
   store with the `--lane-key-fd` carrier; the bounded accounting table.
   - **`_check_auth` changes shape** [E]. It returns a principal, or sends the 401/403 and returns None, instead of
     a bool. Its call sites today are `do_GET` (the debug branch and the proxy branch), `do_POST`, `do_HEAD` and
     `_handle_substrate_get`; `/v1/substrate/contribute` reaches it through `do_POST`. With the route table these
     collapse into one call in the single dispatch, and the PR lists each removed site.

   Guards:
   - **[D1]** a principal key gets a 403 on every `/v1/admin/*` route, on `/v1/debug/logs` and on every substrate
     route, and the test scans `_ROUTES` so that a new route without a scope fails it;
   - a `{inference, status}` principal gets 200 on ping, status and version [W];
   - **[delta]** a principal key gets a 403 on an unmatched upstream path (the default entry) and 200 on
     `GET /v1/models`, and `OPTIONS` needs no key;
   - the mesh key never authenticates as another principal;
   - a revoked key gets a 401;
   - the table stays bounded;
   - **[S4]** the projection scan, no key in either `os.environ`, and no descriptor in a grandchild.
5. **The hold mark** (M; **depends on PR 4 and on #1632** [E], because the hold admits a principal). It contains:
   - the `src/` reader and writer: `atomic_create_json` with the directory fsync, compare-and-delete, and the
     `(ino, mtime_ns, size)` cache;
   - `maxim leader hold run`, with its read-back;
   - `maxim leader hold release`, with its show-then-compare;
   - the proxy check and its re-check at dequeue;
   - the hold classes in `_ROUTES`;
   - the 503 body with `holder_alive`;
   - the peer backend's `leader_held` branch;
   - box_quiet's **new** rig kind, launching `-m maxim leader hold run` under the provenance assert [E, W].

   Guards:
   - **M96's test**: a playtest request carrying the mesh key is refused, naming the holder, while an
     experiment-principal request in the same window is served. This closes M96's `src/` half.
   - **[S1]** a mesh-key `llm-swap` and `restart` are refused during a hold.
   - **[S2]** a writer whose proxy reads another util dir refuses to start its command.
   - **[S3]** a second create fails, naming the first holder, and a clear by a different holder leaves the mark.
   - **[W]** a release whose shown mark was replaced while its prompt waited leaves the new mark.
   - **[W]** the rig kind refuses an interpreter whose `maxim` is not its own repo's.
6. **Console half** (D6, console_tunnel_hardening PR 3): `limit_concurrency`, `ws_max_size`, the input cap and the
   `/api/pair/claim` rate limit, through `try_admit`, imported lazily and adding no `LAYER_RULES` entry [A]. It has
   its own design delta.

## 8. Out of scope

- Serving llama.cpp's `llama-server` with parallel slots. That waits for item 1's numbers (§4b, conditional).
- `--interrupt_requests False` and the proxy-served `/v1/models` (#1609, item 2), beyond sharing the keyless probe.
- Cancelling an orphan upstream generation when its client is killed (item 1 measures it; Overdrive's OD-A23).
- Streaming queue position to a waiting client, and sending a stream's headers at admission (§4a, decided from
  item 1).
- Defending D12 against a hostile process that can read the harness's key.
- The client-side hold check (an ask to Overdrive, D12).
- The console's per-device tokens (console_tunnel_hardening PR 4), beyond sharing the principal table and its scopes.
- #1633 and #1478 (item 4's other key work).
