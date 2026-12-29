# Typed failures from the cloud backends (#2017, approach note v3.1)

Status: v3.1. Two PRs, owner OK 2026-12-26 (§Sizing and sequencing): PR A after the #2052/#2053
fix PR, targeted for 1.3.8 (cut 2027-01-15); PR B after #2016 (#2039) and the #2040 `httpx2` port, 1.3.8 if #2040
merges by 2027-01-05, else 1.3.9. It adds no 1.4.0 gate item. History:
- Owner decisions Q1–Q4 were taken 2026-12-26 (§Owner decisions).
- The v1 adversarial design pass (2026-12-26) returned BUILD-AFTER-FOLDS: nine SHOULD-FIX and nine NIT, no
  DO-NOT-BUILD. Seven SHOULD-FIX failed open. All are folded (§v1 pass).
- The three-lens round on v2 (2026-12-26) returned BUILD-AFTER-FOLDS from all three lenses. All are folded
  (§Review).
- The delta round on v3 (2026-12-26) returned BUILD-AFTER-FOLDS: 3 SHOULD-FIX, 4 NIT, all folded here (§Review).

The rounds still owed are in §Review.

## Why

`_OpenAIBackend` and `_AnthropicBackend` return `LLMResponse(content="")` for every failure: a missing key, a refused
address, a shutdown, an abandoned call (#2016), exhausted retries. Neither the router nor a host can tell a failure
from load, a cancel from a failure, or any of them from a model that answered with nothing. Overdrive raises this as
OD-I9 (its findings F2, F4 and F8); its stand-in, `failed(empty)`, is marked `TEMPORARY(phase3)`.

The router already has the machinery. `_MaximPeerBackend` raises the `types.py` `BackendError` hierarchy, and
`router.py::_try_provider` maps each subclass to its own cooldown, attempt outcome and auto-drain check. The cloud
backends never reach those branches: every cloud failure lands in `_try_provider`'s tail as `empty_response`, with the
generic exponential cooldown. This note moves the cloud backends onto the existing hierarchy. It adds no new mechanism
beyond one exception subclass and one opt-in sink (§Front gate).

Done when:
- both cloud backends raise a typed error on every failure path, and return an `LLMResponse` only for a reply;
- every existing caller still gets `("", None)` from `_complete_text` and the same return from `generate` and
  `generate_json`;
- an opted-in host can read each dispatch's typed outcome;
- the tests in §Tests pass, deletion probes red.

### The decision this replaces

`docs/plans/archive/llm_path_fast_failover.md` says "Backend failures raise typed exceptions, not return empty
content", yet its backend table kept the cloud backends' empty reply (the row "Returns empty `LLMResponse` on
failure | Matches router expectations"). This note retires that exception through the DECISIONS.md entry in
§DECISIONS.

## Owner decisions (2026-12-26)

- **Q1, two cost defects found by this pass, ship apart from #2017.** One small fix PR off `main`, two issues, two
  `Closes` lines, for the early 1.3.7 cut: #2052 and #2053.
  - #2052: `router.py::_invoke_backend` Path B falls through to Path C on an empty reply. That makes a second full
    call, `backend.complete(redacted_user)`, without the system prompt, the tier's `model_override`, the tools or
    thinking. The call runs its own whole retry loop, and if it answers, nothing bills or audits it. Every cloud
    failure, and every empty peer reply, triggers it today. The code has had no `else` since `399aaff83` (Feb 2026),
    and no test pins it.
  - #2053: `anthropic_backend.py::_parse_response` treats Anthropic's `input_tokens` as the total. It is the uncached
    part only, so the code subtracts the cache reads a second time and never bills `cache_creation_input_tokens`.
    Claude spend is under-counted, and the router's budget caps are enforced against the low number. The fix adds an
    optional `cache_write_price` to `ModelPricing`, whose docstring already allows it.
  The same PR also bills a reply with no text that still used tokens, through one helper, `_bill_reply`, shared with
  Path B's normal reply, and corrects the built-in Haiku 4.5 and Opus 4.6 prices. So OD-I9 F8 (complete usage counts)
  and the billing half of §Empty reply leave this note's scope; this note only reads the new fields. This note
  assumes the #2052/#2053 PR has merged.
- **Q2, the carrier: an opt-in context sink.** `call_accounting.record_call_outcomes()`, shaped like
  `cloud_redaction.record_dispatches()` (§Router).
- **Q3, the cancel type: a new `BackendAbandoned`, not a `BackendDown`.** Every peer cancel and shutdown site moves to
  it in the same PR (five raises and one mapping, §Backend layer).
- **Q4, retry budgets: the SDKs stay at `max_retries=0` (#2016).** Maxim's loop owns every retry. The hard-coded
  OpenAI gateway retry count (4) becomes a per-provider `gateway_max_retries` key, same default.
- **Q5, two PRs (owner, 2026-12-26, after the v2 round's Arch7 finding).** PR A (the router, the peer side, the sink)
  ships after the #2052/#2053 fix PR, in 1.3.8; PR B (the cloud classifier and both cloud backends) ships after #2040
  (§Sizing and sequencing).

## Front gate

Does this need its own mechanism? No new bus, bridge or builder. It rides on:
- the `BackendError` hierarchy and `_try_provider`'s branches (unchanged except one new branch);
- `_dispatch_attempts`, which already records a per-attempt outcome for the `dispatch_exhausted` warning;
- the ContextVar-sink pattern `record_dispatches` already uses across `_complete_text_abandonable`'s helper thread.

The one new type, `BackendAbandoned`, exists because no existing class means "nobody wants this answer any more":
`BackendDown` cools the provider down and counts a failure, which an abandon must not do.

## Backend layer

### `BackendAbandoned`

It lives in `types.py` with an explicit keyword-only constructor,
`__init__(provider_key, *, reason: Literal["caller", "shutdown"])`, so a raise cannot omit or misspell the reason.
The two reasons are a module tuple, `ABANDON_REASONS`, beside it; `call_accounting` reads the same tuple (§The
carrier). Its `fix_hint` is a static class attribute.

**One stop, one label** (v3 delta, fold 3). The reasons mean:
- `shutdown`: the process stop request (`utils.cancellation.yield_requested`) or the LLM shutdown event
  (`models/language/cancellation.py::is_shutdown_requested`). The two are linked today: the stop request's hook,
  `models/language/cancellation.py::_on_stop_requested`, sets the shutdown event; the event alone is also set by `request_shutdown()` at a
  sim's end (`simulation/sim_teardown.py`) and by the SIGINT safety net (`cli_signals.py`);
- `caller`: everything else that cancelled the call (its timeout, a worker stop without a process stop).

One helper decides the label: `models/language/cancellation.py::abandon_reason()`, which returns `"shutdown"` when
either stop signal is set and `"caller"` otherwise. The order is settled once, there: a stop outranks the caller's
cancel, because a process stop also sets every registered stop event (`utils.cancellation.request_stop`), so a cancel
seen during a stop is the stop's. The backends, `_dispatch_locked`, `_complete_text_abandonable` and `TimedCaller`
all call it; none tests the two signals itself. `turn/` may import it (`LAYER_RULES["turn"]` does not forbid
`models`).

### What each failure becomes

One classifier, `cloud_dispatch.classify_sdk_error(err, provider_key, sdk_errors) -> BackendError | None`, shared by
both backends. `cloud_dispatch.py` already holds the shared SDK helpers (`sdk_endpoint`).

**It imports no SDK** (v2 round, Arch5). Each backend passes its own SDK's error classes as a frozen tuple, built once
at client build (`APIStatusError`, `APIConnectionError`, `APITimeoutError` and so on, from whichever flavour #2040
loaded). The classifier matches them with `isinstance`, never by class name, and reads `status_code` and the response
body from a match. Maxim's own refusal types (the #921 address refusal, `sdk_endpoint`'s refusal) are matched with
`isinstance` too.

| Failure | Today | Raises | Router branch (existing unless marked) |
|---|---|---|---|
| Missing API key | `""` + WARN | `BackendAuthFailed`, static fix hint naming the env var | 300 s hold |
| `sdk_endpoint` refuses the configured base URL (GHSA-rjg9) | `""` + WARN | `BackendAuthFailed`, static hint: fix the config | 300 s hold |
| Client build fails, not an import error | `""` + WARN | `BackendDown`, `detail` = exception type | exponential |
| Missing or unusable SDK package (incl. #2040's `OptionalDependencyError` subclass) | `OptionalDependencyError` | unchanged; the classifier never wraps it | re-raised, aborts the run |
| 401 / 403 | `""` after retries | `BackendAuthFailed` | 300 s hold |
| 429 `insufficient_quota` (OpenAI) | `""` after retries | `BackendAuthFailed`, `detail` = `insufficient_quota` | 300 s hold: billing, not load |
| 404 model not found | `""` after retries | `BackendModelMissing(requested_model=)` | 60 s hold |
| 400 context overflow, 413 `request_too_large` | `""` after retries | `BackendContextOverflow(requested_tokens=, context_window=)` | no cooldown (#1369) |
| other 400 / 422 | `""` after retries | `BackendError` base, `detail` = status | `generic_backend_error` |
| 429 / 529 after the capacity budget | `""` | `BackendOverloaded(retry_after_s=)` | cooldown from `retry_after_s` |
| SDK timeout | `""` after retries | `BackendTimeout(elapsed_s=)` | exponential |
| Connection error, 5xx, gateway budget spent | `""` | `BackendDown(status=)` | exponential |
| Refused dial (#921) | `""` + WARN | `BackendDown`, `detail` = the static refusal reason | exponential |
| Anthropic `_stream_response` with no client (after a 401 dropped it) | `""` | `BackendAuthFailed` | 300 s hold |
| Caller abandoned the call (#2016) | `""` + INFO | **`BackendAbandoned(reason=abandon_reason())`**, `caller` unless a stop is set | **new**: no cooldown, no count, dispatch stops |
| Process shutdown | `""` + WARN | **`BackendAbandoned(reason="shutdown")`** | **new**, same |
| Not an SDK or transport error (a code defect) | `""` | **not typed**: re-raised as itself | the router's `unclassified` safety net (#1749) |

**Which statuses are retried** (v2 round, Exec4). 401, 403, 404, 400 and 413 are final on the first answer: a retry
cannot change them, and today's loops re-send them up to `max_retries` times. Every other status keeps today's
retry: 429 and 529 through the capacity budget, 502/503/504 through the gateway budget, the rest through
`max_retries`.

Rules the classifier keeps:
- **It types only SDK and transport errors** (v1 pass 5): an instance of one of the backend's SDK error classes or of
  Maxim's refusal types. Anything else, such as an `AttributeError` in `_parse_response` after an SDK upgrade or one
  in `enrich_trace_with_leader_status`, returns `None` from the classifier and is re-raised unchanged. It reaches
  `_try_provider`'s `except Exception` branch, which counts it in `backend_unclassified_errors_total` (#1749:
  non-zero means "file a bug"). Typing it as `generic_backend_error` would hide exactly the defects that counter
  exists for.
- **An error raised after a response arrived is not retried.** Today the OpenAI loop retries an exception thrown while
  parsing a reply, re-sending and re-billing a call that already succeeded. The loops' `try` narrows to the SDK call
  itself; parsing and trace enrichment run after it.
- **`fix_hint` is a static literal** (v1 pass 9, v2 round Exec3). It is either the class attribute or a per-backend
  constant from a fixed table, such as the missing key's env-var name. It is never built from an exception's or a
  provider's text. That matters more than v2 said: today's class hints are peer text ("Verify
  mesh.yml::cluster_key", "Run `maxim peer --node <name> install`"), wrong for a cloud provider, so the cloud
  backends pass their own static hint for each class. Provider text goes only into `detail`, through `redact_urls`
  and cut to 200 characters, as the #2016 warnings already do.
- **The order of checks is fixed** (v2 round, Exec11). At the error site, at each backoff exit and at the loop tail:
  1. if `is_cancelled()` or `is_shutdown_requested()`, the error IS the abandon (the transport raised it, #2016):
     `BackendAbandoned(reason=abandon_reason())`, whatever the error says;
  2. else the classifier.
  The same order goes into `_MaximPeerBackend._typed_http_failure`.
- **The loop tail raises from an explicit exit reason** (v2 round, Exec11). Each `break` records why it left (shutdown,
  a refused dial, a budget spent), and the tail raises from that reason. It never calls `classify(last_err)` alone,
  because after a shutdown `break` `last_err` may be a stale earlier error or the synthetic `RuntimeError`.
- **`_ensure_client` raises the typed error itself** (missing key, refused base URL, client build failure). It no
  longer returns `None` for the caller to turn into `""`.
- **Context overflow reuses the peer backend's parser** (§The overflow parser).

### The overflow parser

The parser moves to `types.py`, beside `BackendContextOverflow`, not to `cloud_dispatch.py` (v2 round, Arch2): the
peer backend must not import a cloud module, and the type and its reader belong together. The moved set, verbatim
from `maxim_peer_backend.py`:
- `_context_overflow_counts`, `_count`, `_overflow_counts_in`;
- the three regexes `_OVERFLOW_WINDOW_FIRST`, `_OVERFLOW_REQUESTED_FIRST`, `_OVERFLOW_WITHOUT_NUMBERS`;
- `_json_body`, the decoded-JSON reader `_typed_http_failure` passes it.

The peer backend imports them from `types.py`. Two references name the old home and are updated: the
`BackendContextOverflow` docstring in `types.py` and the comment in `runtime/leader_proxy.py` that cites
`maxim_peer_backend._context_overflow_counts`.

Two additions in the same move:
- patterns for Anthropic's `prompt is too long: N tokens > M maximum` and its 413 `request_too_large` body;
- **vLLM's `(N > W - P)` read** (#1630's Executor note). vLLM's "max_tokens too large" message, for example
  "maximum context length is 4096 tokens and your request has 3000 input tokens (2000 > 4096 - 3000)", reads today
  as `requested 3000, window 4096`, which does not look like an overflow. When the parenthesis is present, the
  parser reads `requested = P + N` and `window = W`.

**#1630.** It asks for the cloud `_OpenAIBackend` half, the shared classifier location, the `(N > W - P)` read, and
the in-process `_LlamaCppBackend` half. PR A and PR B together deliver the first three. The llama half is not traced
(#1630 says so itself), so both PRs say `Part of #1630`, not `Closes`, and PR B leaves a comment on #1630: what is
done, and what is left, with `Deferred because: needs-repro: the in-process llama-cpp overflow exception was never
traced; the peer and cloud paths are ruled out by #2017`.

### The peer backend's cancels (Q3)

Most peer cancels never reach the three `BackendDown(fix_hint="…cancelled…")` sites (v1 pass 6). The common one is a
cancelled read. `utils/http.py` maps it to `HTTPTimeout(fix_hint=_CANCELLED_FIX_HINT)`, and
`maxim_peer_backend.py::_typed_http_failure` turns that into `BackendTimeout`, so a host would see `timeout`. The build:
- applies the check order above (cancel, then shutdown) in `_typed_http_failure`;
- moves all five raises to `BackendAbandoned(reason=abandon_reason())`: the three caller-cancel sites (`caller`
  unless a stop is set) and the two shutdown sites ("before peer call", "during stream", always `shutdown`). Cloud
  and peer backends then agree;
- updates the docstrings and comments that name `BackendDown(fix_hint="cancelled")` or say a cancel raises
  `BackendDown`: `utils/cancellation.py`, `router.py::_is_cancelled`, both `simulation/sim_teardown.py` sites
  (`reset_llm_cancellation`'s docstring and the roundup comment), the two in `turn/timeout.py::TimedCaller._timed_call`
  (its docstring and the inline comment), and the branch-order comment above `_backend_unclassified_errors` in
  `models/language/lane_metrics.py`.

**A peer shutdown stops cooling the provider down.** Today a peer's shutdown `BackendDown` takes the exponential
cooldown, counts a failure and can schedule an auto-drain. Every sim end sets the shutdown, so every sim end can do
that to a healthy peer. The new branch stops it.

### A reply that is empty is still a reply

After the change, a backend returns an `LLMResponse` only when the provider answered. A reply whose `content` is empty
(thinking used up `max_tokens`, a tool-only turn the parser does not serialise) is no longer a failure signal.

**The router tells the two apart explicitly** (v1 pass 1). `_try_provider`'s tail cannot: Path A's
`_LlamaCppBackend.complete` returns `""` on a load failure and on a parse failure, and `_invoke_backend_noted` passes
back only `(text, usage)`. So `_invoke_backend` returns a third value, `replied`:
- `None` when no reply arrived. Path A and Path C return it for an empty text, which stays a failure as today;
- the reply's `stop_reason` (`""` when the provider gave none) when Path B received an `LLMResponse` from a backend
  that declares typed failures (below).

The tail tests `replied is not None`, never truthiness (v3 delta, fold 2): an empty `stop_reason` is a reply. The
peer gives `""` when `finish_reason` is null (`maxim_peer_backend.py`: `str(first.get("finish_reason") or "")`), so a
truthiness test would read a real empty reply as a failure.

**The 3-tuple is enforced** (v2 round, Wire1/Exec9). `_invoke_backend_noted` raises `TypeError` naming the expected
shape when `_invoke_backend` returns anything but a 3-tuple. Without that, a stale 2-tuple fake would raise a
`ValueError` on unpacking, which `_try_provider`'s `unclassified` safety net would swallow as a provider failure, and
the test would pass for the wrong reason. Four test files feed or unpack a 2-tuple today, and the build migrates them
in the same commit:
- fakes for `_invoke_backend`: `tests/unit/test_llm_worker_cancellation.py` (three fakes),
  `tests/unit/test_baseline_floors_b0.py`, `tests/unit/test_cloud_redaction_sections.py`;
- an unpack of the real return: `tests/unit/test_cost_tracker_local.py` (and, on the #2052/#2053 branch,
  `tests/unit/test_cloud_cost_accounting.py`).
The other four test files that name `_invoke_backend` (`test_router_typed_exceptions.py`,
`test_llm_typed_failures_1370_1369.py`, `test_router_generate_1338.py`, `_orch_harness.py`) only raise from it or
fake the backend beneath it; the build greps again at its head.

**Only a backend that declares typed failures can produce a reply flag.** `backend_protocol.py` gains a class
attribute, `typed_failures: bool = False`, read as `getattr(type(backend), "typed_failures", False) is True`, so a
`MagicMock` backend does not opt in. `_MaximPeerBackend` sets it in PR A; both cloud backends set it in PR B, in the
same commit that makes them raise. This keeps PR A safe alone: until PR B, a cloud failure's `""` still reads as a
failure, never as an empty reply that skips the cooldown.

On a reply with empty content, the router:
- **bills and audits it, and nothing else** (v1 pass 3). The #2052/#2053 PR already does this, through
  `_bill_reply`, for a reply that used tokens: the cost, the session tokens and, for a cloud provider, the
  cloud-audit row. This note keeps that and adds the rest below. It does **not** call `_note_provider_success`, which
  would reset `consecutive_errors`, `backoff_until` and `last_error` and name a provider that never answered as
  `_last_used_provider`.
- **records it through one helper, `_note_empty_reply(provider_key, stop_reason)`** (v2 round, Exec1/Wire3/Arch6).
  It is guarded by `_is_cancelled()`, like every `_note_*`, and it:
  - sets `last_error = "empty_reply"` without counting a failure, so `simulation/report.py::_provider_failures` still
    names a provider that only ever answers empty;
  - records the attempt as `empty_reply`, with the stop reason in its extra;
  - counts `ProviderState.consecutive_empty`. At 2 in a row it sets `backoff_until = now +
    INFERENCE_BROKEN_BACKOFF_S` directly. It does not go through `_set_short_backoff`, which counts a failure
    (`consecutive_errors += 1`). So: the same backoff length as `inference_broken`, not its counting. No
    `consecutive_errors` change and no auto-drain. The threshold of 2 is this note's default; the build PR's review
    may move it.
- **treats a `length` / `max_tokens` stop as the request's fault.** An empty reply whose stop reason is `length`
  (OpenAI) or `max_tokens` (Anthropic) is recorded as `empty_reply` with the stop reason, and logs a WARNING naming
  `max_tokens` as the likely cause. It does not count toward `consecutive_empty`: like a context overflow, the request
  caused it, and the #1369 rule is that a request's fault never cools a healthy provider down.
- **moves to the next provider.** Callers see no change.

`consecutive_empty` is reset in two places only: by a reply with content, in `_note_provider_success`, and in
`reset_session_cost`, beside the `backoff_until` reset it already does between runs. A test pins both.

**`note_dispatch` stays keyed on non-empty text, never on `replied`** (v2 round, Wire4/Exec9). `record_dispatches`
answers "did a model read this prompt and give the turn something", and the #1750 owner decision counts non-empty
replies only. The build rewords `agents/llm_worker.py::_no_model_read_it`'s docstring, which today says "an empty
answer is a failed attempt to the router": after the change it is "an empty answer is not recorded
(`note_dispatch` takes non-empty text only), so unread".

**The peer backend changes here too.** `_MaximPeerBackend` returns an empty `LLMResponse` when its model outputs
nothing in a non-streamed call. Today that reads as `empty_response`: an exponential cooldown, and an auto-drain once
the transient threshold is reached. After the change it reads as `empty_reply`, with the treatment above, so one
empty answer from a healthy peer no longer counts toward draining it. A streamed empty stays what it is today,
`BackendDown` with the `empty_stream` log kind (v2 round, Wire5), so the peer streaming contract is unchanged.
§What changes for providers that are not cloud lists it.

**Where the cost of an empty reply shows up.** It reaches the cost tracker, `session_cost` and the cloud audit. It
does not reach `lane_metrics.record_session_call` or `llm_worker._record_usage`, because `usage` stays `None` for every
caller. So per-agent energy and token totals can trail the ledger by the empty replies. This note leaves that gap,
since `usage` stays `None` by the issue's own boundary. The changelog fragment says so.

### Streaming

No caller in `src/` passes a truthy `stream` (the caller map, §Wire map), so the streamed paths are unused in
production. They raise the same types through the same classifier. A cloud stream that fails part-way raises the
typed error and drops the partial output: it never returns what it had collected. (The OpenAI `_stream_response`
has no mid-stream catch today, so the error already reaches the loop; the brief's "cloud silently collects partial
output" is stale, and §DECISIONS replaces it.) Two known gaps stay out of scope and are listed in §Out of scope: a
mid-stream retry re-sends and re-bills the whole stream, and the Anthropic streamed path has no per-chunk cancel
check or stall-registry byte mark.

### Retry budgets (Q4)

- The SDK clients keep `max_retries=0`, from #2016.
- Maxim's loop keeps `max_retries` (both backends) and `capacity_max_retries` (Anthropic) as they are, except that
  the final statuses above are not retried.
- `openai_backend.py`'s hard-coded `max_gateway_retries = 4` becomes the per-provider key `gateway_max_retries`,
  default 4, read like `max_retries`. It is a config key, not an env var, so it needs no conftest scrub. The row goes
  into `docs/agents/llm-routing.md`'s provider-key table.

### Traces

An abandoned OpenAI call emits no `mesh_trace.TraceRecord` (v2 round, Wire8). On the #2016 branch a caller abandon
already returns before the error trace ("no error trace"), but a shutdown `break`s into the tail and emits
`status="error"`. After the change neither emits one. `TraceRecord.status` stays `"ok" | "error" | "timeout"`: a
fourth value would need every trace reader checked, and an abandon is not a provider event worth tracing. A real
failure keeps `status="error"`, with the typed `problem` as its error text.

## Router

### The new branch

`_try_provider` gets an `except BackendAbandoned:` branch. `BackendAbandoned` subclasses `BackendError`, so the branch
goes before `except BackendError` and `except Exception` (v1 pass 10). It:
- calls no `_note_provider_*`, `_set_*_backoff` or auto-drain check;
- records the attempt as `abandoned`;
- returns a new status, `"abandoned"`, which `_dispatch_locked` treats as a stop: no next provider, no
  `dispatch_exhausted` warning.

**The attempt fields come from one helper** (v1 pass 9, v2 round Wire8). `_note_typed_failure(provider_key, e,
kind)` records the attempt with its error class, status and static hint. It records attempt fields only. The
cooldowns stay where they are, in the per-class `_note_*` helpers (`_note_provider_down`,
`_note_context_overflow`, and the ones the build extracts for the other branches).

**`_dispatch_locked` treats three exits as abandoned** (v2 round, Exec5): the new `"abandoned"` status and both
existing `_is_cancelled()` returns (the top-of-loop check and the check after the loop). On each it sets the
holder's outcome to `abandoned`. The `"abandoned"` status carries the exception's own reason, which `_try_provider`
passes back with it; `_dispatch_locked` does not recompute it (v3 delta, fold 3). The two `_is_cancelled()` returns
have no exception, so they take `abandon_reason()`. On each it
returns `"exhausted"` to call accounting, by name (v1 pass 7). `call_accounting.record_outcome` warns and drops any
outcome outside `OUTCOMES`, which would stamp the run incomplete. A balance test pins it.

Two behaviour changes follow (v1 pass 16). §DECISIONS lists both:
- **A shutdown abandon suppresses a real failure's cooldown.** If a 529 or a 401 arrives while shutdown is set, the
  provider is not cooled down. `sim_teardown::reset_llm_cancellation` resets the shutdown, so the next run in the same
  process starts with that provider uncooled. That is the intended cost: the call was not the provider's fault to
  judge.
- **A cloud shutdown now stops the dispatch** instead of falling back to a local provider. Today the cloud backend's
  `""` sends the dispatch on to local llama during a shutdown, which is work for nobody.

The hierarchy's docstring (SHAPE-FROZEN at 1.0, CC3) requires a new subclass to come with its `_try_provider` branch.
This note adds both in one PR (PR A).

### The attempt buffer

One helper, `_take_attempts()`, returns `_dispatch_attempts` and clears it (v2 round, Arch4/Exec6). It replaces every
`_dispatch_attempts.clear()` in the router: the top-of-dispatch reset, the four terminal clears in
`_dispatch_locked` (the in-loop cancel, success, `budget_reject`, the post-loop cancel), and the copy-and-clear in
`_emit_dispatch_exhausted`, which becomes a plain read.

The holder is fed once, in `_dispatch_locked`'s `finally`, which takes the attempts and hands them over. That
`finally` runs on every exit, a raise such as `OptionalDependencyError` included; `_complete_text_locked`'s `except`
then sets the outcome to `raised`. The top-of-dispatch `_take_attempts()` discards what it takes and never feeds the
holder: what it clears belongs to no call. A test pins that no `.clear()` on `_dispatch_attempts` remains outside
the helper.

That `finally` today starts after `register_call_start`, so two exits skip it: the `no_providers` return and a raise
from `_candidate_providers`, both before the registry call (v3 delta, fold 5). The build adds an outer `try/finally`
around the whole body of `_dispatch_locked` (128 lines, under the limit) for the holder's feed, and leaves the inner
one to `register_call_end`.

### The carrier (Q2)

`call_accounting.record_call_outcomes()`: a context manager yielding a list. While it is open, every `_complete_text`
in that context appends exactly one `CallOutcome`:

```python
CALL_OUTCOMES = (*OUTCOMES, "abandoned", "refused")
REFUSE_REASONS = ("shutdown", "not_admitted", "closed", "disabled", "session_cost", "lock_timeout")

@dataclass(frozen=True, slots=True)
class AttemptOutcome:
    provider_key: str = ""
    kind: str = ""                 # the _record_attempt_outcome label: success, empty_reply, abandoned, overloaded, ...
    error_class: str = ""          # "" on success; type(e).__name__ otherwise
    status: int | None = None      # the HTTP status when there was one
    fix_hint: str = ""             # a static literal only; "" on success
    extra: dict = field(default_factory=dict, hash=False, compare=False)

@dataclass(frozen=True, slots=True)
class CallOutcome:
    outcome: str = "raised"        # one of CALL_OUTCOMES
    reason: str = ""               # refused: one of REFUSE_REASONS; abandoned: one of ABANDON_REASONS;
                                   # exhausted: "" or "no_providers"; success, budget_reject, raised: ""
    router_serial: int = 0         # LLMRouter.call_serial, the call_accounting join key
    attempts: tuple[AttemptOutcome, ...] = ()
    extra: dict = field(default_factory=dict, hash=False, compare=False)
```

- **The outcomes are closed sets** (v2 round, Arch8). `CallOutcome.__post_init__` rejects an outcome outside
  `CALL_OUTCOMES` and a reason outside its outcome's set; the set for `success`, `budget_reject` and `raised` is
  `("",)` (v3 delta, fold 6). Both classes reject an `extra` key that collides with a
  field name, as the persistence-config rule requires.
- **Both classes cross a wire to a host,** so they take CC3 path (a): defaults on every field, an `extra` dict (v1
  pass 12). Their docstrings say so, and the build adds both to `docs/agents/persistence-config.md` §3's path-(a)
  roster.
- **`router_serial` is `LLMRouter.call_serial`** (v2 round, Wire9), the same key `call_accounting` counts by. An
  ExecAgent's private router shares the caller's context, and so its sink; the serial tells the two apart.
- **`detail` is left out.** It can carry provider text; a host gets the class, the status and the static hint.
- **Each call outcome maps to one accounting outcome,** pinned by a test: `success`, `exhausted`, `budget_reject`
  and `raised` to themselves; `abandoned` to `exhausted` (when a dispatch ran); `refused` to none, since a refused
  call never reached `record_start`.

**One entry per call, and none after the caller has left** (v1 pass 4, v2 round Arch3/Exec2/Wire2/Exec7). `LLMWorker`
calls through `turn/timeout.py::TimedCaller._timed_call`, which runs the router call (`mark_abandons_on_stop`, so the
router runs it inline) on its own daemon thread and returns `TIMED_OUT` without waiting. `_complete_text`'s work then
ends later, on that orphan thread, after the host's `with` block may have closed. So the carrier is a holder: a small
object with a lock, an outcome, the attempts, and a `closed` state.
- **`call_accounting.open_call()` creates the holder on the caller's thread** when a sink is active, binds it in
  the caller's context, and returns a reset token. With no sink it binds nothing and returns a no-op token.
- **`TimedCaller._timed_call` opens it before its single `copy_context()`,** so the orphan's copy carries it.
  `scripts/lint_request_identity.py` pins exactly one `copy_context()` in `_timed_call`, and this adds none.
  `_timed_call`'s `finally` resets the token, and closes a holder nobody adopted (v3 delta, fold 1; v3.1 re-check
  NIT): as `raised` if the call raised before `_complete_text` (for example `generate_json`'s `self._get_backend()`);
  as `refused`, reason `disabled`, if it returned (the public method returned before `_complete_text` and recorded
  nothing); otherwise the holder is already closed, as `abandoned`, by the timeout or stop path. A test covers the
  raise case.
- **`_complete_text` adopts any bound holder not yet adopted, closed or not;** with none bound it opens its own. It
  never opens a second holder while one is bound. So the call `TimedCaller` opened for is the one that fills it, even
  when the timeout closed the holder before the orphan reached `_complete_text` (writes to a closed holder are
  dropped). `_complete_text_abandonable`'s own copy runs after the adoption, so its helper thread shares the holder.
- **`close_open_call(outcome)` is the one public close.** Whoever finishes first calls it: `_complete_text`'s own
  `finally`, or `TimedCaller` on a timeout or a stop, which closes the holder as `abandoned` with
  `abandon_reason()`. Closing builds the frozen entry and appends it under the holder's lock.
- **A public method that returns before `_complete_text` records the refusal itself** (v3 delta, fold 1), through
  the same holder: `route` and `generate_json` on `not self.enabled()` (they return `None`) and `generate` on it (it
  raises `ModelInferenceError`) record `refused`, reason `disabled`. `generate_json`'s `tool_system` `ValueError`
  records `raised`: it is the caller's programming error, raised to the caller, not a router refusal of a valid
  call, and `raised` is what the dispatch records for any other exception that reaches the caller.
- **After close, every write is dropped.** That covers the orphan's dispatch finishing, and its `finally`. One call
  makes one entry, and nothing arrives after the caller left.
- **`turn/` imports two names from `call_accounting`, `open_call` and `close_open_call`,** plus
  `cancellation.abandon_reason`, and nothing else from the sink: not the holder,
  not the dataclasses. `utils/audit.py::LAYER_RULES["turn"]` forbids only the bio layers, `runtime` and `agents`, so
  `turn` → `models.language.call_accounting` is allowed.
- In `_complete_text_abandonable`, the caller's own cancel (`outer`) does not make it leave: it forwards the cancel and
  keeps waiting for the dispatch to unwind. Only a stop request or a `BaseException` makes it leave, and both close
  the holder.
- `record_dispatches` has the same late-append property today: an orphan's `note_dispatch` can land in a host's list
  after its `with` closed. It is the same defect in a sibling sink, so PR A fixes it the same way, with a guard
  test (CLAUDE.md "Filing is not fixing").

Every early return sets the holder's outcome and reason before it returns:
- refused (`outcome="refused"`):
  - `_complete_text`: a stop request (`shutdown`; it reads `yield_requested`, one of the two signals that
    `shutdown` names, so v3's `stop_requested` is renamed to match), a refused `_enter_dispatch` (`not_admitted`);
  - `_complete_text_dispatch_body`: not enabled (`disabled`), the session-cost flag and the ceiling reached
    (`session_cost`), the inference-lock timeout (`lock_timeout`), sealed while waiting (`closed`);
- abandoned (`outcome="abandoned"`): `_complete_text_abandonable`'s stop request while it waits (reason
  `abandon_reason()`, which is `shutdown` there).
  It is an abandon, not a refusal: the dispatch had started;
- exhausted (`outcome="exhausted"`, reason `no_providers`): `_dispatch_locked`'s return when no provider is eligible.

**A nested sink shadows the outer one** for the calls inside it, as `record_dispatches` already does (v1 pass 13);
the sink's docstring says so. Each public call makes one entry: `generate` and `generate_json` each reach
`_complete_text` once on every path (`generate_json`'s ANSWER_ONLY "two-stage" path wraps the one reply in JSON
itself, with no second call; verified in v3).

**`call_accounting.OUTCOMES` is unchanged.** Its four outcomes are per router serial, and `check_balanced` requires
them to sum to the starts. `abandoned` counts as `exhausted` there. A new accounting outcome would change
`run_evidence.py` and `serving_provenance.py` for no reader that needs it.

`_complete_text` still returns `("", None)` on every failure. `usage` stays `None`. Errors still do not raise out of the
router. Both stay out of scope, per the issue.

### What changes for providers that are not cloud

`_OpenAIBackend` also serves self-hosted OpenAI-compatible servers (llama-cpp-server, Ollama, vLLM). Their failures move
from the generic ramp to the typed branches too (PR B):
- an auth error gets the 300 s hold instead of a ramp of at most 60 s;
- a context overflow no longer cools the provider down;
- a missing model gets the 60 s hold.
- If such a provider's URL maps to a mesh node (`peer/drain_routing.AutoDrainWriter`'s URL table), `auth_failed` and
  `model_missing` now trip the auto-drain at the lower permanent-failure threshold. A pure cloud provider maps to no
  node, so for it the auto-drain does nothing (`AutoDrainWriter.maybe_auto_drain` returns on an unmapped key).
- A non-streamed empty reply from it, or from a peer, is `empty_reply` (§A reply that is empty is still a reply). It
  is no longer an `empty_response` failure that counts toward an auto-drain.
- A peer's shutdown or cancel is `BackendAbandoned` (PR A): no cooldown, no count, no auto-drain.

These are the behaviour the peer backend already has, and the reason the typed branches exist. The changelog fragment
names them.

## Wire map

Mapped 2026-12-26 at `568277dd2`, outside `models/language/` unless marked.

- **The router's public text methods are `generate` and `generate_json`.** It has no public `complete` or
  `complete_with_usage`; both public methods go through the private `_complete_text`, once per call. Two callers use
  `_complete_text` directly (`simulation/research_agents.py::_generate_prose`, `scripts/smoke_test_remote_lane.py`),
  so its `("", None)` shape is a de facto contract, and this note keeps it.
- **19 call sites,** in `runtime/agent_pool.py`, `simulation/` (`simulation_generator`, `dm_runtime`,
  `plan_arc_bridge`, `report`, `entity_designer`, `narrator` ×4, `research_agents` ×3), `bridges/tool_pain_bridge.py`,
  `agents/fear_agent.py`, `agents/exec_agent.py` ×2, `agents/llm_worker.py` and `scripts/exp44/rerun_ablated_offline.py`.
  None checks `usage is None`. All see the same values after the change, because `_try_provider` already turns every
  `BackendError` into `("", None, "failed")`.
- **The backend protocol.** `backend_protocol.py::complete_with_usage`'s docstring gains "raises `BackendError` on
  failure; an `LLMResponse` means a reply", and the protocol gains the `typed_failures` attribute. The build names
  `typed_failures` in `docs/agents/llm-routing.md`'s backend-protocol text (a build-PR edit; v3 delta, fold 7).
- **A null stop reason** (v3 delta, fold 7). The non-streamed OpenAI and Anthropic parsers build `stop_reason` with
  `str(getattr(…, "finish_reason"/"stop_reason", ""))`, which turns a null into the text `"None"`. PR B normalises
  both with `or ""`, as the peer already does, so a host and the `length`/`max_tokens` check see `""`.
- **Sites that read empty content as a failure:**
  - inside the router: `_try_provider`'s tail; `_invoke_backend`'s Path B → C fall-through (removed by #2052);
    `_invoke_backend_noted`; `generate`; `generate_json` and its helpers; `_dispatch_locked`'s exhausted warning;
  - outside it: `agent_pool` (`ModelInferenceError`), the research Writer (no paper), `llm_worker` / `exec_agent` (the
    `_llm_unavailable` synthetic action), `llm_worker._record_usage` (no energy or cost record), and
    `llm_worker._no_model_read_it` (through `note_dispatch`, unchanged; docstring reworded).
  - None is keyed on the cloud backend's empty reply rather than the router's `("", None)`, so none changes.
  - No NAc or pain signal reads empty LLM text.
- **`except BackendError` outside the package:**
  - `research_agents.py` ×3: dead today, because the router absorbs every `BackendError`, and still dead after;
  - `cli.py` ×2 and `simulation/orchestrator.py`: build-time only;
  - `bench/recovery_time.py` (sanctioned, peer only): `_classify_error_raw` has no branch for the new class. The build
    adds an `abandoned` label to it (v1 pass 17), so a cancelled bench call no longer reads as `down` or `timeout`.
- **Direct backend calls that skip the router:** none on the OpenAI or Anthropic backends. The peer and llama sites
  (`bench/recovery_time.py`, two `scripts/behavioral_convergence_exp*` scripts, the grandfathered `agents/llm_agent.py`)
  are untouched except for the peer's cancel type.
- **Docstrings and comments that say a cancel raises `BackendDown`:** listed in §The peer backend's cancels.
- **Tests that flip** (v2 round, Wire6/Wire7):
  - the cancel fakes in `tests/unit/test_llm_worker_cancellation.py` raise `BackendAbandoned`, not `BackendDown`;
  - the `content == ""` failure asserts in `tests/unit/test_cloud_backends.py` and
    `tests/unit/test_http_address_policy.py` assert the typed raise;
  - `tests/unit/test_sim_teardown_steps.py`'s assertion message ("the next LLM call in this process raises
    BackendDown") names `BackendAbandoned`;
  - the existing peer cancel tests switch class.
- **Records:**
  - The cost ledger (`cost_tracker.py`, `~/.maxim/util/cost_state.json`) and the cloud audit
    (`data/logs/cloud_audit.jsonl`) gain the empty-reply rows above; no shape change. `lane_metrics` and
    `llm_worker._record_usage` do not (§A reply that is empty is still a reply).
  - `mesh_trace.TraceRecord` keeps `status="error"` for a failure, with the typed `problem` as its text; an abandon
    emits none (§Traces).
  - `lane_metrics.record_session_call` is unchanged: `success` is still the router's `outcome == "success"`.
  - `call_accounting` is unchanged (§Router), with `abandoned` reported as `exhausted`.
  - `simulation/report.py::_provider_failures` reads `ProviderState.last_error`, which gains the typed labels
    (`auth_failed`, `timeout_…`, `down_…`, `empty_reply`) instead of `call_failed`. It prints them as text; no parser
    reads them.
  - `ProviderState` gains `consecutive_empty`. It is in-memory only, never persisted.
- **A host-facing surface.** `record_call_outcomes` is the one new public surface. The build names it in
  `docs/agents/runtime-tools.md`'s pymaxim section as a host-facing context manager (a build-PR edit).

## DECISIONS

A dated entry, "Cloud backends raise the typed `BackendError` hierarchy (#2017)":
- **Decision.** Both SDK backends raise. The router keeps `("", None)` for every caller, and an opted-in host reads
  each dispatch's typed outcome from `call_accounting.record_call_outcomes()`. An abandoned call is
  `BackendAbandoned`, from the cloud and the peer backends alike, which stops the dispatch and costs the provider
  nothing. An empty reply is billed, is not a failure, and cools the provider down only on repeats. A code defect
  stays untyped, so the unclassified counter still sees it. A cloud stream that fails part-way raises its typed error
  and drops the partial output.
- **Replaces:**
  - the cloud-backend row in `archive/llm_path_fast_failover.md`'s backend table ("Returns empty `LLMResponse` on
    failure | Matches router expectations");
  - `docs/agents/llm-routing.md`'s dispatch-chain prose ("`_OpenAIBackend` (cloud: internal retry tolerance,
    lenient streaming)");
  - the brief's streaming-contract invariant's cloud half ("Cloud silently collects partial output mid-stream") and
    its lesson, `docs/lessons/peer-vs-cloud-streaming-contract.md`, which the build updates to match;
  - the #1369 invariant's "within the peer backend, in ONE place, `maxim_peer_backend.py::_context_overflow_counts`"
    and "the cloud `_OpenAIBackend` … do not type overflows yet (#1630)" sentences: the one place becomes `types.py`,
    and the cloud half is done;
  - the brief's call-accounting "Not counted" list: those calls stay out of `call_accounting`, and the list adds
    that the sink reports each of them as `refused`, and an abandon as `abandoned`.
- **Why.** The empty reply hid every failure class from the router's own typed branches, and from any host; Overdrive
  OD-I9.
- **Tradeoffs.**
  - Self-hosted OpenAI-compatible providers and peers change cooldown and auto-drain behaviour (§Router).
  - A shutdown suppresses a real failure's cooldown, and a cloud shutdown no longer falls back to a local provider.
  - A peer cancel is retyped: a host or log reader that matched `BackendDown`/`timeout` on a cancel now sees
    `abandoned`. Today a peer's shutdown `BackendDown` cools the provider and can schedule an auto-drain at every sim
    end; the new branch stops that.
  - `bench/recovery_time.py` gains an `abandoned` label, so its result tables gain a row kind.
  - One new subclass in a SHAPE-FROZEN hierarchy, with its branch.

The build adds one `[engineering]` invariant to `docs/agents/llm-routing.md`: "Cloud backends raise typed: every
failure is a `BackendError` subclass, an empty reply is a reply and not a failure, and `BackendAbandoned` stops the
dispatch without touching provider state." Regression guard: the classifier-table test and the router's
`BackendAbandoned` and empty-reply tests (§Tests), cited by `file::symbol` in the build.

## Tests

Each guard is shown red by deleting the mechanism it guards.

- **Classifier table:** each row of §Backend layer, driven through `complete_with_usage` of both backends with a
  stub transport, asserts the class and its fields. It runs on both SDK flavours where #2040's matrix provides them.
  The final statuses (401/403/404/400/413) make one SDK call, not `max_retries + 1`.
- **Check order:** an error arriving with only the cancel set raises `BackendAbandoned(reason="caller")`; with the
  shutdown event or the stop request set, with or without the cancel, `reason="shutdown"`; at the error site, a
  backoff exit and the loop tail. `abandon_reason()` is unit-tested for all four combinations. A shutdown `break` with a
  stale `last_err` still raises `BackendAbandoned`, not the stale error's class.
- **`fix_hint` is static:** a provider error body containing a URL and a newline shows up redacted in `detail`, and
  never in `fix_hint`; no cloud raise carries a peer hint (`mesh.yml`, `maxim peer`).
- **A code defect stays untyped:** an `AttributeError` raised in `_parse_response` reaches `_try_provider`'s
  `unclassified` branch, and `backend_unclassified_errors_total` counts it. The same error raised after a reply arrived
  is not retried: one SDK call, not three.
- **`OptionalDependencyError` passes through** the classifier unwrapped and aborts the run.
- **The overflow parser:** the existing shapes from their new home; the vLLM `(N > W - P)` message reads
  `requested = P + N`; Anthropic's `prompt is too long` and 413 bodies.
- **`BackendAbandoned`:**
  - raised when the cancel fires before an attempt, during one, and during a backoff (the #2016 guard cases, now
    asserting the type instead of `""`);
  - its constructor refuses a missing or unknown reason;
  - `_try_provider` leaves `ProviderState` untouched and the dispatch stops at the first provider;
  - call accounting stays balanced, with the stop counted as `exhausted`; the holder says `abandoned`;
  - an abandoned OpenAI call emits no `TraceRecord`.
- **The peer backend:** all five sites raise `BackendAbandoned`, and a cancelled read reaches
  `_typed_http_failure` as `BackendAbandoned`, not `BackendTimeout`. A shutdown no longer cools the peer down or
  schedules an auto-drain.
- **The 3-tuple:** `_invoke_backend_noted` raises `TypeError` naming the shape on a 2-tuple.
- **The attempt buffer:** no `.clear()` on `_dispatch_attempts` outside `_take_attempts` (a source scan); the holder
  gets each dispatch's attempts once, on success, exhaustion, `budget_reject`, an abandon and a raise.
- **Empty reply:**
  - billed (cost tracker and cloud audit) and recorded `empty_reply`;
  - next provider tried;
  - `_note_provider_success` not called: `consecutive_errors` and `backoff_until` unchanged, `last_error ==
    "empty_reply"`, `_last_used_provider` unchanged;
  - the backoff applied at the second empty reply in a row, and not at the first; `consecutive_errors` unchanged by
    it, and no auto-drain;
  - a `length` / `max_tokens` empty reply is recorded with its stop reason, warns, and does not count;
  - `consecutive_empty` reset by a reply with content and by `reset_session_cost`;
  - nothing recorded while `_is_cancelled()`;
  - a backend without `typed_failures` (a `MagicMock`, and the cloud backends before PR B) still reads `""` as a
    failure;
  - Path A's `""` (a llama load failure) is still a failure with the exponential cooldown;
  - `note_dispatch` is not called for an empty reply;
  - a peer empty reply with `finish_reason: null` (`stop_reason == ""`) is recorded as `empty_reply`, not as a
    failure (v3 delta, fold 2).
- **`typed_failures` is a class attribute** (PR B; v3 delta, fold 7): `type(b).typed_failures is True` for both cloud
  backends (and the peer, in PR A). An instance attribute would silently never open the gate.
- **A null stop reason** (PR B): an OpenAI `finish_reason` or Anthropic `stop_reason` of `None` gives `stop_reason
  == ""`, not `"None"`.
- **The sink:**
  - each early return produces exactly one `CallOutcome` with its outcome and `reason`;
  - **through `LLMWorker._call_llm_with_timeout`:** a call that times out gives exactly one `abandoned` entry while
    the `with` block is open, and the orphan, finishing later, adds none and raises nothing;
  - a stop request while `_complete_text_abandonable`'s helper thread still runs gives one `abandoned` entry;
  - a raise produces `raised`;
  - two threads under separate sinks see only their own calls; a nested sink shadows the outer one;
  - `router_serial` equals the serving router's `call_serial`;
  - each call outcome maps to its accounting outcome (one parametrised test);
  - `CallOutcome` refuses an unknown outcome, a reason outside its set, and an `extra` key that names a field;
  - outside a sink, nothing is recorded and nothing raises;
  - **a disabled router under `TimedCaller`** gives exactly one `refused` entry, reason `disabled`, from each of
    `route`, `generate` and `generate_json` (v3 delta, fold 1);
  - **a timeout before adoption:** the orphan is still waiting on `_inference_lock` when the timeout fires; the host
    sees one `abandoned` entry, and the orphan, adopting the closed holder later, adds none and opens no second
    holder (v3 delta, fold 1);
  - `generate_json` with a non-`TOOL_PROMPT|` `tool_system` gives one `raised` entry.
- **`record_dispatches` after its `with` has closed:** an orphan's `note_dispatch` lands nowhere.
- **Callers unchanged:** `generate`, `generate_json` and `_complete_text` return the same values as today for each
  failure class (one parametrised test against the router with a raising stub backend).
- **`gateway_max_retries`** is read per provider, with default 4.

## Sizing and sequencing

**Two PRs** (v2 round, Arch7), owner OK 2026-12-26. v2's one PR waited on #2040 for all of it, though
only the cloud half touches what #2040 rewrites.

- **PR A, the router and the peer side.** After the #2052/#2053 PR (it rewrites the same Path B). Target 1.3.8.
  About 280 `src/` lines:
  - `types.py`: `BackendAbandoned`, `ABANDON_REASONS`, the overflow parser's move and its two additions, about 40 new;
  - the peer backend's five sites, `_typed_http_failure`'s check order, `typed_failures`, about 25;
  - the router: the branch, `_note_typed_failure`, `_take_attempts`, the 3-tuple, `_note_empty_reply`, about 110;
  - the sink, the holder, its two dataclasses and `TimedCaller`'s open and close, about 85;
  - the `record_dispatches` fix, about 20.
- **PR B, the cloud backends.** After #2016 (#2039) and #2040. 1.3.8 if #2040 merges by 2027-01-05, else 1.3.9.
  About 190 `src/` lines: the classifier with its SDK class tuples and static hint table, about 70; both backends'
  loops, exits, `_ensure_client` and `typed_failures`, about 110; `gateway_max_retries`, about 10.

Each PR gets its own three-lens round. PR A's changelog fragment names the peer behaviour changes, and says that
until PR B a host sink sees an untyped `empty_response` attempt for every cloud failure (v3 delta, fold 7); PR B's
names the cloud and self-hosted ones.

**Function length** (v1 pass 8, v2 round Wire8):
- `_try_provider` is exactly 200 lines today (AST count), and it is unpinned: its baseline entry was removed after the
  #1753 trim. So what binds it is the lint's 200-line limit, not the touch rule. Any new branch pushes it over, so
  PR A moves the branches' bodies into their `_note_*` helpers first, in the same PR. That extraction carries the new
  branch.
- `_openai_backend.complete_with_usage` is 189 lines on the #2016 branch. PR B's narrowed `try` and exit reasons go
  in with an extraction of the trace emission.
- `_invoke_backend` is 178 lines on `main` and 124 after #2052/#2053 (AST count on that branch). Path B's bookkeeping
  moves into `_bill_reply` there; PR A's third
  value rides on that helper.

Order: #2052/#2053 → PR A; #2016 (#2039, parked; it waits on an owner sequencing call) → #2040 (the `httpx2` port)
→ PR B. #2040 rewrites the same client builds and transport; PR B rewrites the same retry loops' exits. Building PR B
first would force #2040 to redo its loop edits. The v1 pass checked that order against `httpx2_port_2040.md` and
found it holds. PR A touches neither backend's loop, so it does not wait on #2040.

## Out of scope

- `usage` stays `None` on failure, and errors do not raise out of the router (the issue's own boundary). So
  `lane_metrics` and `llm_worker._record_usage` do not see empty-reply cost (§A reply that is empty is still a reply).
- The #2052/#2053 defects.
- #1630's in-process llama half (§The overflow parser).
- Mid-stream retry re-billing, and the Anthropic streamed path's missing cancel check and stall-registry mark. Both are
  on unused paths. They are filed as `small-fix` when PR B opens, unless that PR's review finds them reachable.
- `agents/llm_agent.py`'s grandfathered direct import (its own TODO, `router-migration`).

## v1 pass (2026-12-26)

An adversarial design pass on v1, checked against `568277dd2` plus the #2016 branch. Verdict BUILD-AFTER-FOLDS: nine
SHOULD-FIX, nine NIT. Each fold is marked "(v1 pass N)" where it landed.

| # | Finding | Fails | Fold |
|---|---|---|---|
| 1 | The router tail cannot tell an empty reply from Path A's failure `""`; the peer's empty reply unmentioned | open | `replied` value from `_invoke_backend`; peer named |
| 2 | An always-empty provider is billed on every call, with no cooldown | open | `consecutive_empty`, short backoff at 2 |
| 3 | Running `_note_provider_success` on an empty reply erases a real ramp | open | bill and audit only; `last_error="empty_reply"` |
| 4 | `TimedCaller`'s orphan appends after the host's sink closed | open | holder with a lock and a close; `TimedCaller` closes it; `record_dispatches` fixed too |
| 5 | Wrapping any exception as `BackendError` hides code defects | open | types only SDK and transport errors; no retry after a reply |
| 6 | Peer cancels mostly arrive as `BackendTimeout`; peer shutdown stays `BackendDown` | open | cancel-first in `_typed_http_failure`; all five sites |
| 7 | `"abandoned"` outside `OUTCOMES` is dropped by accounting | closed | mapped to `exhausted`, balance test |
| 8 | `_try_provider` is at 200 lines | closed | extraction into the `_note_*` helpers |
| 9 | Attempt fields not in `_dispatch_attempts`; `fix_hint` not always static | open | recorded per branch; static literal only |
| 10–18 | Branch order wording; five peer sites, not three; CC3 defaults and `router_serial`; N entries per public call and nested sinks; 413, `insufficient_quota`, the GHSA-rjg9 refusal row; the stream's no-client row; shutdown side effects; `bench/recovery_time.py`, the `lane_metrics` gap, stale docstrings; #2040's `OptionalDependencyError` | — | folded in place |

Not verified by the pass: the SDK error class names per version (finding 14 depends on them). The build verifies them
against the installed SDKs on every lane in #2040's matrix; the classifier's class tuples (§What each failure
becomes) make that a per-backend constant rather than a name match.

## Review

### Three-lens round on v2 (2026-12-26)

Executor, Architecture and Wire integrity, checked against `568277dd2`, the #2016 branch and the #2052/#2053 branch.
All three returned BUILD-AFTER-FOLDS, no DO-NOT-BUILD:
- Executor: 5 SHOULD-FIX, 6 NIT;
- Architecture: 6 SHOULD-FIX, 3 NIT;
- Wire integrity: 5 SHOULD-FIX, 4 NIT.

Each fold is marked "(v2 round, …)" where it landed.

| Findings | Fold | Where |
|---|---|---|
| Arch3, Exec2, Wire2, Exec7 | the holder: `open_call` on the caller's thread before `TimedCaller`'s one copy, adopted once by `_complete_text`, one public close, writes dropped after it; `turn/` imports two names | §The carrier |
| Arch4, Exec6 | `_take_attempts()` replaces every `.clear()`; the holder fed once, in `_dispatch_locked`'s `finally`; a source-scan test | §The attempt buffer |
| Exec5 | the in-loop and post-loop cancel returns and the new status set `abandoned`; the abandonable stop is `abandoned`, not refused; `no_providers` is `exhausted` | §The new branch, §The carrier |
| Arch8, Wire9 | `CALL_OUTCOMES`, `REFUSE_REASONS`, `ABANDON_REASONS`; `__post_init__` checks; the mapping test; `router_serial` is `call_serial` | §The carrier |
| Exec1, Wire3, Arch6 | `_note_empty_reply`: cancel-guarded, backoff set directly (no failure count), `length`/`max_tokens` not counted, resets in two places; `note_dispatch` stays on non-empty text; a streamed peer empty stays `BackendDown` | §A reply that is empty is still a reply |
| Wire1, Exec9 | the 3-tuple enforced with a `TypeError`; the test files that feed or unpack a 2-tuple migrated in the same commit | §A reply that is empty is still a reply |
| Arch5, Exec3, Exec4, Exec11 | SDK classes passed as a tuple, matched by `isinstance`; the check order and explicit exit reasons; final statuses not retried; static hints from a fixed table; `_ensure_client` raises; `BackendAbandoned`'s keyword-only constructor (Arch9) | §Backend layer |
| Arch2, Exec10 | the overflow parser moves to `types.py`; the moved set and its two references named; the vLLM `(N > W - P)` read; #1630 left open for its llama half | §The overflow parser |
| Arch1, Wire5 | §DECISIONS names every text it replaces, the cloud stream's partial output, the new invariant and the path-(a) roster; the peer shutdown auto-drain and the retypes in the tradeoffs | §DECISIONS |
| Wire6, Wire7, Wire8, Arch9 | the protocol docstring; the stale `BackendDown` docstrings; the tests that flip; no trace for an abandon; `_note_typed_failure` records attempt fields only; the 200-line limit, not the touch rule; `record_call_outcomes` named in runtime-tools.md | §Wire map, §Traces, §Sizing |
| Exec8 | the `RLock.locked()` caveat deleted: `_inference_lock` is a `threading.Lock` | §v1 pass |
| Arch7 | two PRs, re-sized | §Sizing and sequencing |

Verified in v3 rather than folded: `generate_json` reaches `_complete_text` once on every path, so v2's "two-stage
path makes two entries" claim is deleted.

### Delta round on v3 (2026-12-26)

Verdict BUILD-AFTER-FOLDS: 3 SHOULD-FIX, 4 NIT, all folded in v3.1. Each fold is marked "(v3 delta, fold N)" where
it landed.

| # | Finding | Kind | Fold | Where |
|---|---|---|---|---|
| 1 | A holder nobody adopts (a disabled router, a public method returning early) is never closed; a timeout before adoption could open a second holder | SHOULD-FIX | `open_call` returns a token; `TimedCaller`'s `finally` resets it and closes an unadopted holder as `refused`/`disabled`; `_complete_text` adopts any unadopted holder, closed or not, and never opens a second; `route`/`generate`/`generate_json` record their own refusals; the `tool_system` `ValueError` is `raised`; two tests | §The carrier, §Tests |
| 2 | The tail could test `replied` by truthiness; the peer's null `finish_reason` is `""` | SHOULD-FIX | `replied is not None`; a test | §A reply that is empty is still a reply, §Tests |
| 3 | Two labels for one stop; the `abandoned` reason recomputed | SHOULD-FIX | `abandon_reason()` in `models/language/cancellation.py`, the one order (a stop outranks the cancel); the status carries the exception's reason; `stop_requested` renamed `shutdown` | §`BackendAbandoned`, §Backend layer, §The new branch, §The carrier |
| 4 | `_invoke_backend` size after #2052/#2053 | NIT | 124 lines there | §Sizing |
| 5 | The `no_providers` return and a `_candidate_providers` raise skip `_dispatch_locked`'s `finally` | NIT | an outer `try/finally` | §The attempt buffer |
| 6 | The reason set for `success`, `budget_reject`, `raised` unstated | NIT | `("",)` | §The carrier |
| 7 | `"None"` stop reasons; `typed_failures` as a class attribute; the brief's protocol text; the interim changelog note | NIT | `or ""`; a class-attribute test; a build-PR brief edit; PR A's fragment | §Wire map, §Tests, §Sizing |

**Narrow re-check (2026-12-26): folds 1–3 RESOLVED, decisions (a)–(d) sound, one NIT folded (an unadopted holder closes as `raised` when the call raised). No further round owed.** Each build PR (A and B) then gets its own three-lens round.
