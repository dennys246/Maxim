- **A second request to the LLM server no longer cuts a running stream short** (#1609): the llama-cpp-server Maxim
  spawns now runs with `--interrupt_requests false`. Before, any request that reached it mid-stream, another peer's
  completion or a health check, ended the running stream with a normal-looking `[DONE]`, so one client could
  silently truncate another's output. A second request now **queues** until the running one finishes instead of
  truncating it. A server started by hand, or an orphan left by an older Maxim, keeps truncating until it is
  restarted (add `--interrupt_requests false` to a manual start command).
  - Health probes tolerate the queue. The leader proxy checks its upstream with a keyless request (a 401, or a read
    timeout from an unkeyed server, means up and loaded; it never waits on the generation lock of a keyed server),
    and answers `GET /v1/models` itself from the list it cached at its first keyed read (re-read only after a model
    swap or an outage; when it has none yet and the server is busy, a 503 of type `models_unread` that peers read as
    `loading`). `/v1/debug/ping` reports `in_flight`, the requests it has forwarded and not yet finished, and
    `in_flight_idle_s`, the seconds since the server last made progress on them.
  - A peer sends no readiness completion while requests are in flight: the new probe outcome `busy` keeps the
    leader's lane, as long as the server made progress within the last 120 s. With no progress for longer the leader
    is treated as wedged (`inference_broken`, the lane is dropped). With nothing in flight a readiness timeout still
    drops the lane. A ping reporting `llm_ready: false` is the new outcome `loading`, never `ok`.
  - The proxy's in-flight numbers are real now: `X-Maxim-Queue-Depth` (also on its 429s), `/v1/debug/metrics`, the
    heartbeat and a report's lane breakdown all read 0 before. An admin model swap now waits (up to 5 s) for
    in-flight requests to finish before stopping the server, which it never did.
  - Behaviour changes: a sub-sim that finds the leader's server mid-generation for longer than the spawn budget now
    exits 2 (`LLMServerPortBusy`) where the stream used to be truncated; an older peer's readiness completion still
    queues behind a generation. Cached probe results now expire per outcome (15 s for `busy`, `loading` and
    `inference_broken`); an older Maxim sharing `~/.maxim` reads a cached `busy` or `loading` as a failed probe for
    its own 60 s.
  - Known gap: the leader's own direct calls to its server bypass the proxy's count, so while one runs a peer's
    readiness probe is still sent, times out, and drops the lane.
