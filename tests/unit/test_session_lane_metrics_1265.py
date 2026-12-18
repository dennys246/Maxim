"""#1265: a sim report's lane metrics are that session's own router dispatches.

The red gates drive the real ``start_simulation_mode`` through the characterization harness with real routers, so every
dispatch passes ``LLMRouter._complete_text_locked``. Before #1265 the report read the process lane ``MetricsRegistry``,
which only the LeaderProxy writes: the session's own calls never appeared, and the proxy's traffic did. Each gate is
red on main on its own assertion (``raises=AssertionError``): the report fields are read with ``.get``.
"""

from __future__ import annotations

from pathlib import Path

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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#1265: the report never held the session's dispatches")
@pytest.mark.parametrize("arm", SESSION_ARMS)
def test_the_report_holds_the_sessions_own_router_dispatches(arm: str, tmp_path: Path) -> None:
    report = _run(tmp_path, arm)
    lanes = report.get("lane_breakdown") or {}
    assert lanes and _calls(report) > 0, "the session's dispatches are missing from its report"
    assert all(lane.get("latency_samples", 0) > 0 for lane in lanes.values())  # the scripted backend answers in ~0 ms
    assert report.get("lane_metrics_scope") == "session"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#1265: the report counted the LeaderProxy's traffic")
def test_leader_proxy_traffic_is_not_the_sessions(tmp_path: Path) -> None:
    capture = orch.capture_start_provenance

    def proxy_traffic_then_capture(*args, **kwargs):  # mid-run, after the harness swapped in its fresh registry
        for _ in range(3):
            lane_metrics.get_metrics_registry().get(PROXY_LANE).record_call(90_000.0, kind="remote")
        return capture(*args, **kwargs)

    report = _run(tmp_path, extra_patches=((orch, "capture_start_provenance", proxy_traffic_then_capture),))
    assert PROXY_LANE not in (report.get("lane_breakdown") or {})


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#1265: a second sim's report did not hold its own calls")
def test_a_second_sim_in_the_process_reports_only_its_own_dispatches(tmp_path: Path) -> None:
    first = _run(tmp_path / "first")
    second = _run(tmp_path / "second")
    assert _calls(first) > 0
    assert _calls(second) == _calls(first), "the second report holds the first sim's calls, or lost its own"


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="#1265: sim dispatches were not attributed to the session"
)
@pytest.mark.parametrize("arm", SESSION_ARMS)
def test_every_sim_dispatch_is_bound_to_its_session(arm: str, tmp_path: Path) -> None:
    report = _run(tmp_path, arm)
    assert report.get("lane_metrics_unattributed_calls") == 0
