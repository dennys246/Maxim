# Auth in health probes

**Archived from CLAUDE.md on 2026-08-13** (claude_md_diet Stage 1). The enforced rule
survives as a compressed stub — in the slim CLAUDE.md core or in the owning
`docs/agents/<subsystem>.md` brief (see CLAUDE.md's routing table). This file preserves
the full original narrative: incident history, dates, PR numbers, dead-end hypotheses.

---

**[engineering] Auth in health probes:** Any HTTP health check that probes an endpoint behind API key auth MUST include the auth header. The leader's `_probe_upstream_ready()` was silently getting 401s from an auth-gated llama-cpp-server, causing `llm_ready` to be permanently false. Always send auth in probes, and treat 401 as "server is up" (auth-gated but alive). Regression guard: [src/maxim/models/language/maxim_peer_backend.py](src/maxim/models/language/maxim_peer_backend.py) — `_MaximPeerBackend.health_check` is the canonical probe entry point and sends the `Authorization` header (built inline from `api_key`) at every request site, treating 401 as "server is up".

---

## 2026-12-05: the rule inverts for probes aimed straight at llama (#1609)

**What changed.** #1609 spawns llama-cpp-server with `--interrupt_requests False`. Its default (`True`) let any request
that took the generation lock end a running stream early with a normal-looking `[DONE]`: one peer's keyed `/v1/models`
health check, or another peer's completion, silently truncated someone else's output. With interruption off, that
keyed request instead WAITS on the lock until the stream ends.

**Why the old rule broke.** "Always send the key" made every health probe a keyed request, so with interruption off
every probe of a busy leader queued and timed out. A flag-only build (never pushed) got a three-lens round in
2026-11-29, and two lenses independently found it: the keyed probe timed out, the peer dropped the leader lane to
local, and the result was cached for 60 s. The owner moved the fix to 1.3.6 so the flag ships with the tolerance
design (owner decision D20 in `docs/plans/release_1_3_5.md`).

**The new rule.** llama-cpp-server authenticates every route before it takes the lock, so a KEYLESS request gets 401 at
once, busy or not, and a cold server refuses connections (it loads the model before it listens), so a 401 means "up
and loaded". A probe aimed straight at llama whose only question is "is it up?" is therefore keyless and reads 401 as
ready. The 2026-08-13 incident (a probe that read 401 as "not ready") stays fixed because 401 still counts as ready.
Probes of the leader proxy keep the key (it is the proxy's auth, and a 401 there is a real key problem), and the proxy
answers them without touching llama's lock: `/v1/models` from its cached list, `/v1/debug/ping` with a keyless upstream
check and its in-flight count, and a peer sends no readiness completion while that count is above 0 (`busy`).

**Dead ends.** Making the peer's stage 1 keyless: against the proxy a keyless request is a 401 from the proxy itself,
which would hide a stale peer key. Re-checking the in-flight count after a stage-2 timeout: the timed-out probe is
itself still in flight upstream, so the count is never 0 and a wedged leader would always read `busy`.

**The wedge rule (review fold, owner decision 2026-12-05).** The same trap survived the first build: two review lenses
found that probe 1 against a wedged leader read `inference_broken`, but its abandoned completion then held the
in-flight count, so probe 2 read `busy` and the lane came back. A count cannot tell a busy server from a wedged one;
progress can. The proxy now records the last time its upstream made progress (a response header or body byte, or a
completion; a request start does not count, or new requests would keep a wedge alive), the ping reports
`in_flight_idle_s`, and a peer reads `busy` only while that is within `BUSY_MAX_PROGRESS_IDLE_S` (120 s). Two smaller
traps from the same round: an UNKEYED upstream has no auth step, so even the keyless probe takes the lock (a read
timeout after connect is therefore "up"), and the per-outcome probe-cache TTLs had no production caller until this
fold wired them into `_validate_remote_urls`.

**Second delta round (2026-12-05).** Two refinements. (1) llama_cpp 0.3.36's `EventSourceResponse` sends a stream's
200 headers BEFORE `get_event_publisher` takes the generation lock, so for `text/event-stream` responses headers are
not progress: only body bytes and a clean stream end are (a buffered reply's headers still are, since llama sends them
at completion); a failed or timed-out stream is not progress either. (2) The owner's "a start is not progress" is
refined to: **a start from idle (0→1) restarts the clock; starts behind in-flight work never do.** Without it, a leader
idle for longer than the bound read as wedged the moment its next request started. The bounded worst case: a wedged
upstream whose requests all end at the proxy's 300 s timeout buys at most 120 s of `busy` per new start from idle.
The cached `/v1/models` regained a bounded refresh (once per 30 s, only with nothing in flight), with a cache
generation so a read racing a swap's clear cannot store the old model's list.

**Third delta round (2026-12-05): what "progress" means took three rounds.** Honestly recorded: the first build used
the in-flight count alone, which an abandoned probe holds forever on a wedged upstream; round 2 counted response
headers, which llama's `EventSourceResponse` sends before it takes the lock; round 3 found that sse-starlette's
comment pings (`: ping - <ts>`, every 15 s, `DEFAULT_PING_INTERVAL` in sse-starlette 3.7.1, on unless
`--disable_ping_events`) flow from the first byte while a request still waits on the lock, so "a body byte" was
wrong too. **The final definition: an SSE data event or a clean stream end** (a buffered reply's bytes still count,
since llama sends them only at completion). The same pings reset httpx's 300 s per-read timeout, so a wedged stream
never ended and held its proxy slot forever; the relay now cuts a stream with no data event for 300 s, restoring the
read timeout's intent. Lesson: when a liveness signal is defined over a vendor stream, read the vendor's stream
code for everything it emits while idle before choosing the signal.
