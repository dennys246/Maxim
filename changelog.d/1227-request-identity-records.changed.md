- **Identity fields in logs and run files changed meaning** (#1227):
  - `cloud_audit.jsonl`: `agent` is now the bound agent id (it was the request's code-path label). New `role` and
    `component` keys, and every line carries `"_format_version": "1.0"`; a line without one predates this change.
  - `actions.jsonl` 1.3: an action no boundary bound reads `agent_id: "unattributed"` where it read `null`. The
    console's credit check (1.2+) is unaffected.
  - The `peer_backend_call`, `peer_backend_failed`, `peer_stream_start` and `dispatch_exhausted*` events gain
    `role` and `component`, and their `agent_id` is always a string. On peer-backend calls the `X-Maxim-Agent-Id`
    header is now always sent, carrying `unattributed` where it was omitted; other internal HTTP calls are
    unchanged.
  - A request whose dict names no `request_id` now carries the BOUND scope's request id rather than a fresh one
    (the roundup, ExecAgent's contemplation and NPC turns), and the cloud audit's `request_id` is an id where it
    was `""`. All consumers are log-only; correlation by request id across those calls becomes many-to-one.
  - The console's run-history API returns `agent_id: "unattributed"` for an unbound action in a new run (it was
    `null`/blank).
  - `report.json`'s `provenance` gains `aut_agent_id`, the adopted agent-under-test id, which a baseline-floor
    attribution claim will read (B0b decides any schema bump).
  - Simulation JSONL lines from worker and router helper threads now carry the bound agent id where they carried
    none, so per-agent counts of `sim_exec` lines rise (a correction).
