- **A sim report's `lane_breakdown` and latency percentiles are that session's own LLM calls** (#1265): they came
  from the process lane metrics, which only the LeaderProxy writes, so a report showed whatever the in-process
  LeaderProxy forwarded (peers' requests on a leader box, nothing elsewhere), cumulative over the process, and never
  the sim's own calls. Each sim now opens a lane-metrics sink under its session id; every router dispatch bound to
  that session (by its request or the bound request context) is recorded there (its lane, latency, outcome, tokens,
  cost and call kind), and the report reads only that sink. The report gains `lane_metrics_scope` (`"session"`, or `"unavailable"`; absent in older reports, whose
  numbers are the proxy's) and `lane_metrics_unattributed_calls`; each lane entry gains `latency_samples` and
  `calls_without_usage` and drops `in_flight`, `peak_in_flight` and `failover_count`, which a session never measures. `latency_p50_ms` / `latency_p99_ms` pool every lane's samples. The console's run history
  shows latencies only for a session-scoped report. A sim result's `router_stats` (JSON-parse compliance) now counts
  the parses made in the process during the run, not since the process started.
