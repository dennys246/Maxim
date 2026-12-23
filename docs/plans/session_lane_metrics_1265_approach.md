# #1265: a sim report's lane metrics from the session's own router calls (approach note, rev 2)

Release-gate item `1265` (1.4.0): *a sim report's `lane_breakdown` and latency percentiles count only that session's
LLM calls, never an earlier sim's in the same process.* Owner decisions (2026-12-17): per-call attribution, the run's
own router calls; the report marks its scope with an additive root field; an adversarial design pass before building.
Rev 2 folds that pass: rev 1's window over every router serial was the window attribution the owner rejected (D1).

## What is wrong today

`report.py::build_report` fills `lane_breakdown` and `latency_p50_ms` / `latency_p99_ms` from the process-global lane
`MetricsRegistry`. Its only production writer is `leader_proxy._UpstreamCall` (the LeaderProxy's forwards). A sim's
own calls go through `LLMRouter` and never reach it, so the report has never measured the sim: it reports the
in-process LeaderProxy's traffic (peers' requests on a leader box, nothing elsewhere), cumulative over the process.

## The design: a per-session sink, fed by the router, keyed by the call's bound session

Every sim dispatch already carries the run's `session_id` in its request context (the orchestrator generates it at
the sim's start and threads it into every LLMWorker's `request_context`; the design pass's probe saw it on 26 of 26
in-run dispatches through the real routers).

1. **A session opens a sink.** `models/language/lane_metrics.py` gains `open_session_sink`, `read_session_sink`
   and `close_session_sink`: a module-level map, under a lock, from a session id to its own `MetricsRegistry` (the
   existing class). `orchestrator.py::_begin_session` (keyword-only `setup_abort` and `scenario_objects`, listed in
   `tests/unit/_orchestrator_source.py::PARTS`) mints the session id, opens the sink, and arms its close on
   `setup_abort` (`RELEASE_SESSION_SINK`, an abort-only step), so a setup that raises leaves no sink behind. On the
   normal path `end_run`'s `finally` closes it after the run's last report save (a stopped run saves twice, so the
   report reads the sink without closing it). A session id opened again while open (two sims in the same second) is
   kept and marked collided, never reset; such a report says `"unavailable"`. Open sinks are bounded, a backstop.
2. **The router records into it.** `LLMRouter._complete_text_locked` reads the call's lane and session once, before
   its `try`, guarded (S1): the request dict's value, else the bound request context's (`utils.http.current_context`,
   which every sim path binds with `context_scope`; the narrator's direct `generate_json` passes no dict), the same
   layering as `_normalize_request_context` without minting a request id. In its `finally`, after `call_accounting.record_outcome`, it calls
   `lane_metrics.record_session_call(session_id, lane, ...)`, which never raises (it logs at most once per process)
   and coerces the raw usage and resolves the call kind itself, inside its guard. A dispatch whose session has no open sink (none bound, or another process's run)
   adds one to that process's `unattributed_calls` total instead: never silently dropped.
3. **What a recorded call carries.**
   - The latency of the dispatch: `_dispatch_locked`, provider failover and backend retries included, the inference
     lock's wait excluded (dispatch-only, S6; the brief says so, and that the pre-#1265 numbers were the LeaderProxy's
     upstream time, a different quantity).
   - The outcome: success completed, every other outcome (`exhausted`, `budget_reject`, `raised`) failed.
     Refusals before dispatch (the inference-lock timeout, the cost ceiling, a sealed or disabled router) are not
     dispatches and are not counted (named in the brief).
   - The call kind from what the router already decided for the answering attempt (S2): the in-process llama backend
     local, a peer peer, a provider it treats as cloud cloud, any other self-hosted endpoint remote. Carried beside
     `ServedCall`, never added to it (its `KEY_FIELDS` feed the persisted `provenance.llm_calls` entries).
   - The usage's input and output tokens and its `cost_usd` (S3), each coerced; a call whose usage has none counts in
     `calls_without_usage` (N3).
4. **The report reads the sink.** `sim_teardown` passes the run's `session_id` (already on `SimTail`) to
   `build_report`, which reads that session's sink and reports its lanes, leaving out `in_flight`, `peak_in_flight`
   and `failover_count`, which a sink never measures. `latency_p50_ms` / `latency_p99_ms` pool
   every lane's samples into one set (N2), the most recent 200 per lane; each lane entry gains `latency_samples`. The
   report root gains `lane_metrics_scope`: `"session"`, or `"unavailable"` when the sink is missing or reading it
   fails, or two runs opened its id (logged at WARNING, never read as "no calls"); a report without the field predates #1265. It also gains
   `lane_metrics_unattributed_calls`: dispatches anywhere in the process bound to no open sim session while this one
   was open (a sim path not binding, or another router user such as a console talk loop).
5. **What it excludes by construction.** The LeaderProxy's forwards (no router), any other router in the process (a
   pymaxim run on another thread, a console talk loop: a different or no session), an earlier sim's late calls
   (their session's sink is closed), and a concurrent sim (its own session). Calls with no lane are reported under
   `"unknown"`: today the narrator's direct `generate_json` calls (N1). The post-report roundup is bound to the session
   but runs after the report, so it is not in it.
6. **Two scopes, named (S4).** `cost_usd` and `total_input_tokens` / `total_output_tokens` stay what they are (the
   narrator's and AUT's routers' lifetime counters, `_run_costs`); the lane sums are the session's dispatches. The
   brief names each field's scope, since a reused or adopted router can make them differ.
7. **The console (S5).** `console/run_store.py` reads `latency_p50_ms` / `latency_p99_ms` into run history: it reads
   them as null unless the report's `lane_metrics_scope` is `"session"`, so a pre-#1265 report's proxy numbers and an
   unavailable report's zeros never mix with session latencies.
8. **The lane `MetricsRegistry` singleton is unchanged**, process-wide for doctor, the heartbeat and the LeaderProxy.
   Rev 1's registry-window code (`LaneMetrics.mark` / `snapshot_since`, `SimTail.metrics_mark`) is removed. The
   JSON-parse counters behind `SimulationResult.router_stats` get the same session start-and-delta (first review
   round) over the run: a process-wide window, named so (it is outside the gate's scope), and the golden's and
   harness's stale #1265 comments are corrected.

## Gate evidence (S7)

Separate strict red gates, each shown failing on main on its own, through the real `start_simulation_mode`
(the characterization harness with `real_routers=True`, which sends real dispatches through `_complete_text_locked`):

- the session's own dispatches are in the report: its lanes appear with `latency_samples > 0` (the scripted backend
  answers in ~0 ms, so not latency > 0) and the root says `lane_metrics_scope: "session"`;
- stand-in LeaderProxy traffic, written to the process registry after the harness's registry swap, is absent;
- a second sim in the same process reports only its own dispatches (run the arm twice; the second report's counts
  equal one run's);
- `lane_metrics_unattributed_calls` is 0 for a harness run (every sim dispatch bound its session).

Unit: the sink's open/close and record path, `record_session_call` never raising (a non-string lane, `None` and
non-numeric usage), a dispatch with no open sink counted unattributed, pooled percentiles, the call kinds, and the
console's null latency for a non-session report.

## Touches

`models/language/lane_metrics.py` (the sinks), `models/language/router.py::_complete_text_locked` (read before the
`try`, record in the `finally`), `simulation/report.py` (`_lane_breakdown`, the two root fields),
`simulation/orchestrator.py::_begin_session`, `simulation/sim_teardown.py`, `console/run_store.py`, the briefs
(simulation-experiments, llm-routing), a changelog fragment, and the structural tests the first review round named
(`test_sim_abort`, `test_config_sparse_1_2`, `test_orchestrator_source`, `test_report_provenance_m1`).
