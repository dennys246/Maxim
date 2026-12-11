- **A second request to the LLM server no longer cuts a running stream short** (#1609): the llama-cpp-server Maxim
  spawns now runs with `--interrupt_requests false`. Before, any request that reached it mid-stream, another peer's
  completion or a health check, ended the running stream with a normal-looking `[DONE]`, so one client could
  silently truncate another's output. A second request now **queues** until the running one finishes instead of
  truncating it. A server started by hand, or an orphan left by an older Maxim, keeps truncating until it is
  restarted (add `--interrupt_requests false` to a manual start command).
  - Health probes tolerate the queue. The leader proxy checks its upstream with a keyless request (a 401, or a read
    timeout from an unkeyed server, means up and loaded; it never waits on the generation lock of a keyed server),
    and answers `GET /v1/models` itself from a cached list: read keyed when it has none, re-read at most every 30 s
    while nothing is in flight, and cleared by a model swap or an outage; when it has none and the server is busy it
    answers a 503 of type `models_unread`, which peers read as `loading` (or `busy`). `/v1/debug/ping` reports
    `in_flight`, the requests it has forwarded and not yet finished, and `in_flight_idle_s`, the seconds since the
    server last made progress on them (an SSE data event or a clean end; a stream's headers and its `: ping` comments
    do not count, since llama sends both before it starts generating; a start from idle restarts the clock, a start
    behind running work does not).
  - A streamed request that sends no data event for 300 s is now cut by the proxy. llama's keep-alive pings reset the
    proxy's 300 s read timeout, so a wedged stream used to hold its proxy slot and the in-flight count forever; this
    restores the behaviour that read timeout was meant to have. That includes a stream queued behind other
    generations for more than 300 s with only pings: it is now cut, and the peer gets `BackendDown` and fails over.
  - A partial completion is never delivered as a normal reply. When the proxy cuts a stream, or the upstream fails
    mid-stream, it now ends the response without the chunked terminator and closes the connection (it used to end it
    cleanly, so a peer read the partial text as a success). A peer also refuses a stream that ends with neither `[DONE]`
    nor a `finish_reason` as truncated (`BackendDown`, logged as `stream_truncated`), which covers older leaders and
    network cuts; a `finish_reason` without `[DONE]` (older native `llama-server` builds) is still a complete reply.
  - A peer sends no readiness completion while requests are in flight: the new probe outcome `busy` keeps the
    leader's lane, as long as the server made progress within the last 120 s. With no progress for longer the leader
    is treated as wedged (`inference_broken`, the lane is dropped). With nothing in flight a readiness timeout still
    drops the lane. A ping reporting `llm_ready: false` is the new outcome `loading`, never `ok`. A non-streamed
    generation longer than 120 s therefore reads as wedged to a peer probing meanwhile (Maxim's own peers always
    stream).
  - The proxy's in-flight numbers are real now: `X-Maxim-Queue-Depth` (also on its 429s), `/v1/debug/metrics`, the
    heartbeat and a report's lane breakdown all read 0 before. That lane latency now covers the whole forward, the
    stream included, so the heartbeat's and a report's lane p50/p99 in a leader process will rise. An admin model swap
    now waits (up to 5 s) for in-flight requests to finish before stopping the server, which it never did.
  - Behaviour changes: a sub-sim that finds the leader's server mid-generation for longer than the spawn budget now
    exits 2 (`LLMServerPortBusy`) where the stream used to be truncated; an older peer's readiness completion still
    queues behind a generation. A cached probe result is trusted for `MAXIM_REMOTE_PROBE_CACHE_TTL_S` (0-600 s) when it
    is `ok` or `auth_rejected`; any other outcome for that or its own shorter window, whichever is less (15 s for
    `busy`, `loading` and `inference_broken`). An older Maxim sharing `~/.maxim` reads a cached `busy` or `loading` as
    a failed probe for its own 60 s.
  - Known gap: the leader's own direct calls to its server bypass the proxy's count, so while one runs a peer's
    readiness probe is still sent, times out, and drops the lane.
