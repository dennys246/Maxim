"""#1265: a sim report's lane metrics are that session's own router dispatches.

The red gates drive the real ``start_simulation_mode`` through the characterization harness with real routers, so every
dispatch passes ``LLMRouter._complete_text_locked``. Before #1265 the report read the process lane ``MetricsRegistry``,
which only the LeaderProxy writes: the session's own calls never appeared, and the proxy's traffic did. Each gate is
red on main on its own assertion (``raises=AssertionError``): the report fields are read with ``.get``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from maxim.models.language import lane_metrics
from maxim.simulation import orchestrator as orch
from tests.unit._orch_harness import run_arm

PROXY_LANE = "proxy_forward_stand_in"
# The narrator arm's calls carry the session in their request dict; the generative arm's narrator and arc calls carry
# it only in the bound request context (``context_scope``), the path a dict-only read missed.
SESSION_ARMS = ("narrator", "generative")


def _run(workdir: Path, arm: str = "narrator", **kwargs) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    return run_arm(arm, workdir, real_routers=True, **kwargs)["report"]


def _calls(report: dict) -> int:
    lanes = (report.get("lane_breakdown") or {}).values()
    return sum(int(lane.get("jobs_completed", 0)) + int(lane.get("jobs_failed", 0)) for lane in lanes)


@pytest.mark.parametrize("arm", SESSION_ARMS)
def test_the_report_holds_the_sessions_own_router_dispatches(arm: str, tmp_path: Path) -> None:
    report = _run(tmp_path, arm)
    lanes = report.get("lane_breakdown") or {}
    assert lanes and _calls(report) > 0, "the session's dispatches are missing from its report"
    assert all(lane.get("latency_samples", 0) > 0 for lane in lanes.values())  # the scripted backend answers in ~0 ms
    assert report.get("lane_metrics_scope") == "session"
    # Some generative calls carry the session in their request dict, so this gate alone would not catch a router that
    # ignores the bound context; test_every_sim_dispatch_is_bound_to_its_session[generative] does.


def test_leader_proxy_traffic_is_not_the_sessions(tmp_path: Path) -> None:
    capture = orch.capture_start_provenance

    def proxy_traffic_then_capture(*args, **kwargs):  # mid-run, after the harness swapped in its fresh registry
        for _ in range(3):
            lane_metrics.get_metrics_registry().get(PROXY_LANE).record_call(90_000.0, kind="remote")
        return capture(*args, **kwargs)

    report = _run(tmp_path, extra_patches=((orch, "capture_start_provenance", proxy_traffic_then_capture),))
    assert PROXY_LANE not in (report.get("lane_breakdown") or {})


def test_a_second_sim_in_the_process_reports_only_its_own_dispatches(tmp_path: Path) -> None:
    first = _run(tmp_path / "first")
    second = _run(tmp_path / "second")
    assert _calls(first) > 0
    assert _calls(second) == _calls(first), "the second report holds the first sim's calls, or lost its own"


@pytest.mark.parametrize("arm", SESSION_ARMS)
def test_every_sim_dispatch_is_bound_to_its_session(arm: str, tmp_path: Path) -> None:
    report = _run(tmp_path, arm)
    assert report.get("lane_metrics_unattributed_calls") == 0


# ── units ──────────────────────────────────────────────────────────────────


def _read_and_close(session_id: str) -> lane_metrics.SessionLaneMetrics | None:
    sink = lane_metrics.read_session_sink(session_id)
    lane_metrics.close_session_sink(session_id)
    return sink


def test_a_session_sink_collects_only_its_own_dispatches() -> None:
    lane_metrics.open_session_sink("s-a")
    lane_metrics.open_session_sink("s-b")
    try:
        usage = {"input_tokens": 5, "output_tokens": 7, "cost_usd": 0.25}
        lane_metrics.record_session_call("s-a", "large", latency_ms=10.0, success=True, kind="local", usage=usage)
        lane_metrics.record_session_call("s-a", "large", latency_ms=30.0, success=False, kind=None, usage=None)
        lane_metrics.record_session_call(
            "s-b", "small", latency_ms=99.0, success=True, kind=lambda: "cloud", usage=usage
        )
    finally:
        a = _read_and_close("s-a")
        b = _read_and_close("s-b")
    assert a is not None and b is not None and not a.collided
    large = a.registry.get("large")
    assert (large.jobs_completed, large.jobs_failed, large.local_calls) == (1, 1, 1)
    assert (large.total_input_tokens, large.total_output_tokens, large.total_cost_usd) == (5, 7, 0.25)
    assert large.calls_without_usage == 1 and sorted(large.latencies()) == [10.0, 30.0]
    assert set(a.registry.all_metrics()) == {"large"} and set(b.registry.all_metrics()) == {"small"}
    assert b.registry.get("small").cloud_calls == 1  # a callable kind is resolved inside the guard
    assert lane_metrics.read_session_sink("s-a") is None  # closed


def test_reading_a_sink_leaves_it_open_until_closed() -> None:
    """A stopped run saves its report twice: the second read must see the same sink."""
    lane_metrics.open_session_sink("s-r")
    try:
        lane_metrics.record_session_call("s-r", "large", latency_ms=1.0, success=True, kind="local", usage={})
        first = lane_metrics.read_session_sink("s-r")
        lane_metrics.record_session_call("s-r", "large", latency_ms=2.0, success=True, kind="local", usage={})
        second = lane_metrics.read_session_sink("s-r")
    finally:
        lane_metrics.close_session_sink("s-r")
    assert first is not None and second is not None
    assert second.registry.get("large").jobs_completed == 2


def test_a_session_id_opened_twice_is_kept_and_reported_unavailable() -> None:
    from maxim.simulation.report import _lane_breakdown

    lane_metrics.open_session_sink("s-twice")
    try:
        lane_metrics.record_session_call("s-twice", "large", latency_ms=1.0, success=True, kind="local", usage={})
        lane_metrics.open_session_sink("s-twice")  # a second run in the same second
        sink = lane_metrics.read_session_sink("s-twice")
        assert sink is not None and sink.collided and sink.registry.get("large").jobs_completed == 1  # not erased
        assert _lane_breakdown("s-twice")[3] == "unavailable"
    finally:
        lane_metrics.close_session_sink("s-twice")


def test_a_dispatch_bound_to_no_open_session_counts_unattributed() -> None:
    lane_metrics.open_session_sink("s-u")
    try:
        before = lane_metrics.read_session_sink("s-u")
        lane_metrics.record_session_call(None, "large", latency_ms=1.0, success=True, kind="local", usage={})
        lane_metrics.record_session_call("not-open", "large", latency_ms=1.0, success=True, kind="local", usage={})
        after = _read_and_close("s-u")
    finally:
        lane_metrics.close_session_sink("s-u")
    assert before is not None and after is not None
    assert after.unattributed_calls - before.unattributed_calls == 2
    assert after.registry.all_metrics() == {}


@pytest.mark.parametrize(
    ("lane", "usage"),
    [(123, None), (None, {"input_tokens": None, "output_tokens": "x", "cost_usd": float("nan")}), ("", "not a dict")],
)
def test_recording_never_raises_on_odd_values(lane, usage) -> None:
    def broken_kind() -> str:
        raise RuntimeError("a kind that cannot be read")

    lane_metrics.open_session_sink("s-odd")
    try:
        lane_metrics.record_session_call("s-odd", lane, latency_ms=float("inf"), success=True, kind=None, usage=usage)
        lane_metrics.record_session_call("s-odd", lane, latency_ms=1.0, success=True, kind=broken_kind, usage=usage)
    finally:
        closed = _read_and_close("s-odd")
    assert closed is not None
    unknown = closed.registry.get("unknown")
    assert unknown.jobs_completed == 1 and unknown.total_input_tokens == 0 and unknown.total_cost_usd == 0.0


def test_open_sinks_are_bounded() -> None:
    ids = [f"s-bound-{i}" for i in range(lane_metrics.MAX_OPEN_SESSION_SINKS + 3)]
    try:
        for sid in ids:
            lane_metrics.open_session_sink(sid)
        assert lane_metrics.read_session_sink(ids[0]) is None  # the oldest was evicted
        assert lane_metrics.read_session_sink(ids[-1]) is not None
    finally:
        for sid in ids:
            lane_metrics.close_session_sink(sid)


def test_a_dispatch_reads_its_session_from_the_bound_context_when_the_dict_has_none() -> None:
    """The narrator's direct ``generate_json`` passes no request dict; its session is the bound context's."""
    from maxim.models.language.router import _session_and_lane
    from maxim.utils.http import context_scope, new_request_context

    with context_scope(new_request_context(session_id="S1", lane="medium")):
        assert _session_and_lane(None) == ("S1", "medium")
        assert _session_and_lane({"session_id": None, "lane": "large"}) == ("S1", "large")  # the dict's value wins
    assert _session_and_lane({"session_id": "S2"}) == ("S2", None)
    assert _session_and_lane("not a dict") == (None, None)


def test_the_router_names_the_answering_attempts_kind() -> None:
    from maxim.models.language.router import LLMRouter

    router = LLMRouter.__new__(LLMRouter)
    served = SimpleNamespace(backend_kind="other")
    assert router._served_kind(served) == "remote"  # a router built without __init__ has no cloud flag: not cloud
    router._dispatch_cloud = True
    assert router._served_kind(served) == "cloud"
    assert router._served_kind(SimpleNamespace(backend_kind="llama")) == "local"
    assert router._served_kind(SimpleNamespace(backend_kind="peer")) == "peer"
    assert router._served_kind(None) is None


def test_the_report_pools_its_lanes_samples_and_says_its_scope() -> None:
    from maxim.simulation.report import _lane_breakdown

    lane_metrics.open_session_sink("s-pool")
    try:
        for ms in (10.0, 20.0, 30.0):
            lane_metrics.record_session_call("s-pool", "large", latency_ms=ms, success=True, kind="local", usage={})
        lane_metrics.record_session_call("s-pool", "small", latency_ms=1000.0, success=True, kind="local", usage={})
        breakdown, p50, p99, scope, unattributed = _lane_breakdown("s-pool")
        assert _lane_breakdown("s-pool")[3] == "session"  # reading leaves the sink open (a stopped run's second save)
    finally:
        lane_metrics.close_session_sink("s-pool")
    assert scope == "session" and unattributed is not None
    assert breakdown["large"]["latency_samples"] == 3 and breakdown["small"]["latency_samples"] == 1
    assert not {"in_flight", "peak_in_flight", "failover_count"} & set(breakdown["large"])  # never measured by a sink
    assert (p50, p99) == (30.0, 1000.0)  # pooled over all four samples, not a count-weighted average
    assert _lane_breakdown("s-pool")[3] == "unavailable"  # closed
    assert _lane_breakdown(None)[3] == "unavailable"


def test_run_history_shows_latency_only_for_a_session_scoped_report() -> None:
    from maxim.console.run_store import _session_scoped

    assert _session_scoped({"lane_metrics_scope": "session"})
    assert not _session_scoped({"lane_metrics_scope": "unavailable"})
    assert not _session_scoped({})  # a report from before #1265: the LeaderProxy's traffic


def test_the_results_json_stats_are_the_sessions_delta() -> None:
    from maxim.simulation.sim_teardown import _json_stats_since

    start = {"json_first_try": 4, "json_total": 5, "json_repaired": 1}
    now = {"json_first_try": 7, "json_total": 9, "json_repaired": 2}
    assert _json_stats_since(now, start) == {
        "json_first_try": 3,
        "json_total": 4,
        "json_repaired": 1,
        "json_compliance_rate": 0.75,
    }
    assert _json_stats_since(now, None)["json_total"] == 9  # no baseline: the whole process, as before #1265
