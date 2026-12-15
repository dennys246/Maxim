"""#1749: the fail-closed prompt guards are visible in the run's record, and their counters are thread-safe.

A tool prompt the cache split refuses (two delimiters, or a private section in the cacheable prefix) is sent whole and
never cached; an unbalanced frame marker is neutralized in place. Before #1749 each left one log line per process and
an unlocked, unread module counter. Now the router counts both per session (``prompt_guard_counts``), the sim report
carries them, and its summary names them when nonzero.
"""

from __future__ import annotations

from maxim.simulation.run_evidence import NoRunEvidence
import logging

import pytest

from tests.unit.test_cloud_redaction_sections import _router

_REFUSED = "TOOL_PROMPT|=== Recent Speech ===\n- SENTINEL_X\n\x1e=== Instructions ===\ndo"
_CLEAN = "TOOL_PROMPT|=== Available Tools ===\n- respond\x1e=== Instructions ===\ndo"


@pytest.fixture(autouse=True)
def _fresh_process_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    import maxim.models.language.router as router_mod

    monkeypatch.setattr(router_mod, "_segment_split_refused", 0)
    monkeypatch.setattr(router_mod, "_stray_frame_markers", 0)


def test_a_refused_split_is_counted_in_the_routers_session_record() -> None:
    router, _backend = _router(cloud=True)
    router.generate_json(_CLEAN, 0.3, 100)
    assert router.prompt_guard_counts()["prompt_split_refused"] == 0
    router.generate_json(_REFUSED, 0.3, 100)
    router.generate_json(_REFUSED, 0.3, 100)
    assert router.prompt_guard_counts()["prompt_split_refused"] == 2
    router.reset_session_cost()
    assert router.prompt_guard_counts() == {"prompt_split_refused": 0, "stray_frame_markers": 0}


def test_a_stray_frame_marker_is_counted_in_the_routers_session_record() -> None:
    router, _backend = _router(cloud=False)
    router.generate("hello <<TOOL_OUTPUT id=ab12>> no closer", max_tokens=10)
    assert router.prompt_guard_counts()["stray_frame_markers"] == 1


def test_the_first_refusal_warns_once_and_the_process_counter_counts_all(caplog: pytest.LogCaptureFixture) -> None:
    import maxim.models.language.router as router_mod

    caplog.set_level(logging.WARNING, logger=router_mod.logger.name)
    for _ in range(3):
        assert router_mod._split_prompt_segments(_REFUSED.removeprefix("TOOL_PROMPT|"))[2] is True
    assert router_mod._segment_split_refused == 3
    warnings = [r for r in caplog.records if "segment delimiter" in r.getMessage()]
    assert len(warnings) == 1


def test_each_process_counter_moves_only_inside_the_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``+=`` is a read-modify-write that loses counts across threads unless it runs under the lock. A thread race
    is too rare to catch in a test, so this pins the structure: a stand-in lock records each counter on entry and on
    exit, and every move of a counter happens between the two."""
    import maxim.models.language.router as router_mod

    moves: list[tuple[int, int, int, int]] = []

    class _RecordingLock:
        def __enter__(self) -> None:
            self._at = (router_mod._segment_split_refused, router_mod._stray_frame_markers)

        def __exit__(self, *_exc: object) -> None:
            moves.append((*self._at, router_mod._segment_split_refused, router_mod._stray_frame_markers))

    monkeypatch.setattr(router_mod, "_prompt_guard_lock", _RecordingLock())
    router_mod._split_prompt_segments(_REFUSED.removeprefix("TOOL_PROMPT|"))
    router_mod._neutralize_stray_frame_markers("a <<TOOL_OUTPUT id=ab12>> b")
    assert (router_mod._segment_split_refused, router_mod._stray_frame_markers) == (1, 1)
    assert moves == [(0, 0, 1, 0), (1, 0, 1, 1)]


def test_the_report_sums_the_guards_over_distinct_routers_and_names_them() -> None:
    from maxim.simulation.report import SimulationReport, _run_costs

    class _R:
        session_cost = 0.0
        _cost_tracker = None

        def __init__(self, split: int, stray: int) -> None:
            self._counts = {"prompt_split_refused": split, "stray_frame_markers": stray}

        def prompt_guard_counts(self) -> dict[str, int]:
            return dict(self._counts)

    narrator, aut = _R(2, 1), _R(3, 0)
    two = _run_costs(narrator, aut)
    assert (two["prompt_split_refused"], two["stray_frame_markers"]) == (5, 1)
    one = _run_costs(narrator, narrator)  # a shared router is counted once
    assert (one["prompt_split_refused"], one["stray_frame_markers"]) == (2, 1)
    assert _run_costs(None, None)["prompt_split_refused"] == 0

    assert {"prompt_split_refused", "stray_frame_markers"} <= set(SimulationReport.__dataclass_fields__)


def test_the_printed_summary_names_a_fired_guard_and_is_silent_otherwise(capsys: pytest.CaptureFixture[str]) -> None:
    from maxim.simulation.report import SimulationReport, print_report

    print_report(SimulationReport())
    assert "Prompt guards" not in capsys.readouterr().out
    print_report(SimulationReport(prompt_split_refused=4))
    out = capsys.readouterr().out
    assert "Prompt guards: 4 tool prompt(s) sent uncached" in out


def test_an_untyped_backend_error_is_counted_per_router_and_named_in_the_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The router's safety-net counter (``lane_metrics``) was the same unread-counter pattern (#1749). It is now
    counted per router, so a report is this run's count, not the process's (round 2: a process-wide read made the
    golden depend on which earlier test had bumped it)."""
    from maxim.simulation.report import SimulationReport, print_report

    router, backend = _router(cloud=True)

    def _boom(**_kwargs: object) -> None:
        raise RuntimeError("not a BackendError")

    backend.complete_with_usage = _boom
    router.generate_json("TOOL_PROMPT|do", 0.3, 100)
    assert router.session_unclassified_errors == 1
    router.reset_session_cost()
    assert router.session_unclassified_errors == 0
    print_report(SimulationReport(backend_unclassified_errors=2))
    assert "Backend errors outside the typed taxonomy: 2" in capsys.readouterr().out


def test_build_report_carries_the_guards_into_report_json(tmp_path) -> None:
    """End to end on the shipped path: a real router's refusal and its own safety-net count reach ``report.json``
    through ``build_report`` and ``save_report``, and the process-wide counter does not."""
    import json
    from pathlib import Path

    from maxim.models.language import lane_metrics
    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.report import build_report, save_report

    router, _backend = _router(cloud=True)
    router.generate_json(_REFUSED, 0.3, 100)
    router._unclassified_errors = 1  # this run's safety-net count; the test above drives the real increment
    for _ in range(5):  # an earlier run's, process-wide: must not reach this run's report
        lane_metrics.record_backend_unclassified_error("an-earlier-run")
    try:
        report = build_report(
            goal="g",
            mode="m",
            bridge=SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report")),
            duration_s=1.0,
            finish_reason="completed",
            llm_router=router,
            started_at=1790000000.0,
            provenance={},
        )
    finally:
        lane_metrics.reset_backend_unclassified_errors()
    saved = json.loads(Path(save_report(report, base_dir=str(tmp_path))).read_text())
    assert (saved["prompt_split_refused"], saved["stray_frame_markers"], saved["backend_unclassified_errors"]) == (
        1,
        0,
        1,
    )
