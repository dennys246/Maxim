"""A run that raises during setup releases what its setup started (#1839 PR B; orchestrator_simrun_approach.md §8.5).

Each test drives the REAL ``start_simulation_mode`` offline through ``tests/unit/_orch_harness.py`` and makes it raise
at one point of its setup, on a throwaway AUT (the ``narrator`` arm) and on an adopted agent (the ``persistent_agent``
arm, a real console ``MaximHandle``). The assertions run INSIDE the arm (``run_arm(on_raise=)``), before
``_GlobalState.restore()`` puts the process state back, which would otherwise hide a release the run skipped (W8-S5):

- the original exception propagates, with its ``__cause__``;
- the run's serving registration (``serving_provenance._ACTIVE``) is released;
- no thread the run started is alive after a bounded wait;
- sim logging is off, and the LLM cancellation is reset;
- on the adopted agent, its tool lease is restored and its persistent pain bus has its subscribers back to baseline.

The boundaries (a raise at the first call of the phase that follows, so the earlier phase's resources all exist):
``_build_run_llms`` (before P0's resources), P0, P1, P2a, P2b, P3, P4 (a pre-campaign runner's end), P6 (the stall
detector's build, after the stdin reader started) and the P7 head (the spinner's planning window, after it started).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.unit._orch_harness import _PRECAMPAIGN_TURNS, _THREADS_EXCLUDED, _handle_view, run_arm  # noqa: E402

THREAD_WAIT_S = 20.0  # a run thread still alive after this is a leak, not a slow exit

# The arms: a throwaway AUT, and an adopted persistent agent.
ARMS = ("narrator", "persistent_agent")


class BoundaryRaise(RuntimeError):
    """What the injected raise throws; its ``__cause__`` must survive the abort."""


def _raiser(where: str) -> Callable[..., Any]:
    def boom(*_a: Any, **_k: Any) -> Any:
        try:
            raise ValueError(f"the root of {where}")
        except ValueError as root:
            raise BoundaryRaise(where) from root

    return boom


def _boundaries() -> dict[str, Callable[[], tuple[tuple[Any, str, Any], ...]]]:
    """Each boundary's patch: the first call of the next phase raises."""
    from maxim.simulation import orchestrator as orch
    from maxim.simulation import sim_aut_build as SAB
    from maxim.simulation import sim_logger as SL
    from maxim.simulation.spinner import Spinner
    from maxim.simulation.stall_detector import StallDetector

    def p2b_banner() -> tuple[tuple[Any, str, Any], ...]:
        # Replaces the harness's own status recorder for this run (restored with it): P3 opens with the banner.
        def status(message: str, *a: Any, **k: Any) -> None:
            if message.startswith("SIMULATION MODE"):
                _raiser("P2b")()

        return ((SL, "display_status", status),)

    return {
        "before_P0": lambda: ((orch, "_build_run_llms", _raiser("before_P0")),),
        "P0": lambda: ((SAB, "_select_aut_prompt_handler", _raiser("P0")),),  # build_aut's first helper call
        "P1": lambda: ((orch, "_register_narrator_sim_tools", _raiser("P1")),),
        "P2a": lambda: ((orch, "_orchestrator_agent_config", _raiser("P2a")),),
        "P2b": p2b_banner,
        "P3": lambda: ((orch, "_narrator_tools_block", _raiser("P3")),),
        "P4": lambda: ((orch, "_finish_runner", _raiser("P4")),),
        "P6": lambda: ((StallDetector, "__init__", _raiser("P6")),),
        "P7_head": lambda: ((Spinner, "set_planning_window", _raiser("P7_head")),),
    }


def _new_threads_alive(before: list[threading.Thread], timeout_s: float = THREAD_WAIT_S) -> list[str]:
    """The threads started since ``before`` still alive after ``timeout_s`` (the harness's own left out, and any
    the harness's ``_THREADS_EXCLUDED`` names, none since #1263's memctx fix)."""
    deadline = time.monotonic() + timeout_s
    while True:
        alive = sorted(
            t.name
            for t in threading.enumerate()
            if t.is_alive()
            and not any(t is b for b in before)
            and not t.name.startswith(("harness.", *_THREADS_EXCLUDED))
        )
        if not alive or time.monotonic() > deadline:
            return alive
        time.sleep(0.1)


def _serving_registrations() -> set[int]:
    from maxim.simulation import serving_provenance

    with serving_provenance._LOCK:
        return set(serving_provenance._ACTIVE)


class _Checked:
    """What ``on_raise`` saw, asserted inside the arm (before ``_GlobalState.restore()``)."""

    def __init__(self, registrations_before: set[int], *, expect_cancellation_reset: bool = True) -> None:
        self.registrations_before = registrations_before
        self.expect_cancellation_reset = expect_cancellation_reset
        self.ran = False
        self.exc: BaseException | None = None
        self.threads_left: list[str] = []

    def __call__(self, exc: BaseException, view: Any) -> None:
        from maxim.models.language import cancellation
        from maxim.simulation import sim_logger as SL

        self.ran = True
        self.exc = exc
        assert _serving_registrations() <= self.registrations_before, "the run's serving registration is still held"
        assert not SL._sim_active and SL._log_file is None, "sim logging is still on"
        assert cancellation.is_shutdown_requested() is not self.expect_cancellation_reset
        self.threads_left = _new_threads_alive(view.threads_before)
        assert self.threads_left == [], f"threads the run started are still alive: {self.threads_left}"
        if view.handle is not None:
            before = dict(view.handle_before)
            after = _handle_view(view.handle.instance, before)
            assert after["tools"] == before["tools"] and after["replaced"] == [], "the tool lease was not restored"
            assert after["pain_subscribers"] == before["pain_subscribers"], "the DN pain bridge is still subscribed"


def _run_raising(
    arm: str, tmp_path: Path, patches: tuple[tuple[Any, str, Any], ...], **overrides: Any
) -> tuple[_Checked, pytest.ExceptionInfo[BaseException]]:
    checked = _Checked(_serving_registrations(), **overrides.pop("checked", {}))
    with pytest.raises(BaseException) as info:
        run_arm(arm, tmp_path, extra_patches=patches, on_raise=checked, spec_overrides=overrides or None)
    assert checked.ran, f"the run did not raise inside the arm: {info.value!r}"
    return checked, info


@pytest.mark.timeout(300)
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("boundary", ["before_P0", "P0", "P1", "P2a", "P2b", "P3", "P4", "P6", "P7_head"])
def test_a_raise_at_a_phase_boundary_releases_what_setup_started(tmp_path: Path, arm: str, boundary: str) -> None:
    overrides: dict[str, Any] = {}
    if boundary == "P4":  # a campaign runner ends in P4: a pre-campaign of one turn
        overrides["pre_campaign_turns"] = _PRECAMPAIGN_TURNS[:1]
    checked, info = _run_raising(arm, tmp_path, _boundaries()[boundary](), **overrides)
    assert isinstance(info.value, BoundaryRaise) and str(info.value) == boundary
    assert isinstance(info.value.__cause__, ValueError), "the original exception lost its __cause__"
    assert str(info.value.__cause__) == f"the root of {boundary}"


# ── A stop during setup, a second Ctrl+C, a builder raising partway, the AUT dying early, a refusal ────────────────


@pytest.mark.timeout(300)
def test_a_stop_during_setup_bounds_every_wait_within_the_tails_share(tmp_path: Path) -> None:
    from maxim.simulation import orchestrator as orch
    from maxim.simulation.sim_teardown import _SIM_TAIL_SHARE
    from maxim.utils.cancellation import clear_stop_request, request_stop
    from maxim.utils.deadline import Deadline

    budget_s = 6.0
    marks: dict[str, float] = {}

    def stop_then_raise(*_a: Any, **_k: Any) -> Any:
        request_stop("test: a stop during setup", Deadline.after(budget_s))
        marks["raised"] = time.monotonic()
        _raiser("P3")()

    def timed(exc: BaseException, view: Any) -> None:
        marks["released"] = time.monotonic()
        checked(exc, view)

    checked = _Checked(_serving_registrations(), expect_cancellation_reset=False)  # a pending stop keeps it set
    try:
        with pytest.raises(BoundaryRaise):
            run_arm(
                "narrator", tmp_path, extra_patches=((orch, "_narrator_tools_block", stop_then_raise),), on_raise=timed
            )
    finally:
        clear_stop_request()
    # Each wait is capped at the tail's share; the LLM workers' stops are not (their own joins, ~6 s: sim_teardown's
    # _SIM_TAIL_SHARE note), so the bound is the share plus that, measured from the raise.
    assert marks["released"] - marks["raised"] <= budget_s * _SIM_TAIL_SHARE + 6.0
    assert checked.ran


@pytest.mark.timeout(300)
@pytest.mark.parametrize("where", ["in_the_aut_join", "between_two_steps"])
def test_a_second_ctrl_c_cuts_the_waits_and_keeps_the_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where: str
) -> None:
    """The remaining waits are cut, the AUT-live steps skip themselves, and the non-waiting releases (the sandbox, sim
    logging, the cancellation reset, the provenance release) and the original exception survive."""
    from maxim.simulation import orchestrator as orch
    from maxim.simulation import sim_teardown as td

    step = td.JOIN_AUT_THREAD if where == "in_the_aut_join" else td.TEAR_DOWN_SUB_SIMULATION
    original = td.STEP_FUNCTIONS[step]

    class _InterruptOnce:
        """The run's AUT thread, whose first join raises KeyboardInterrupt: the REAL join step records it on the
        abort's ``_RunWait`` (#1866 PR 1a) instead of propagating it, and the ledger reads it after the join."""

        def __init__(self, thread: Any) -> None:
            self._thread, self._raised = thread, False
            self.name = thread.name

        def join(self, timeout: float | None = None) -> None:
            if not self._raised:
                self._raised = True
                raise KeyboardInterrupt
            self._thread.join(timeout)

        def is_alive(self) -> bool:
            return self._thread.is_alive()

    def interrupted(*a: Any, **k: Any) -> None:
        if step == td.JOIN_AUT_THREAD:
            original(_InterruptOnce(a[0]), *a[1:], **k)
            return
        original(*a, **k)  # the step's work is done: the interrupt lands before the next step
        raise KeyboardInterrupt

    monkeypatch.setitem(td.STEP_FUNCTIONS, step, interrupted)
    cleaned: list[Any] = []
    orig_cleanup = td.STEP_FUNCTIONS[td.CLEANUP_SANDBOX]
    monkeypatch.setitem(
        td.STEP_FUNCTIONS, td.CLEANUP_SANDBOX, lambda *a, **k: (cleaned.append(a), orig_cleanup(*a, **k))
    )
    seen: dict[str, Any] = {}
    from maxim.simulation import sim_abort

    ledgers: list[Any] = []
    orig_abort = sim_abort.SetupAbort.abort

    def recording_abort(self: Any, original: Any) -> None:
        ledgers.append(self)
        orig_abort(self, original)

    monkeypatch.setattr(sim_abort.SetupAbort, "abort", recording_abort)

    def on_raise(exc: BaseException, view: Any) -> None:
        from maxim.models.language import cancellation
        from maxim.simulation import sim_logger as SL

        seen["exc"] = exc
        assert not SL._sim_active and SL._log_file is None
        assert not cancellation.is_shutdown_requested()
        # The stop stage ended the AUT whatever was cut; the cut waits' threads (the LLM workers', the plan writers')
        # are the accepted residual (§8.4), released here so they do not outlive the test.
        seen["threads"] = _new_threads_alive(view.threads_before, timeout_s=10.0)
        cut = (td.STOP_LLM_WORKER, td.SHUT_DOWN_ORCH_INSTANCE, td.SHUT_DOWN_AUT_INSTANCE, td.STOP_PLAN_THREADS)
        td.walk_steps(cut, lambda s: ledgers[0]._armed.get(s, []), bound=None, writers=ledgers[0].writers)
        seen["after_cleanup"] = _new_threads_alive(view.threads_before)

    before = _serving_registrations()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(BoundaryRaise) as info:
            run_arm(
                "narrator", tmp_path, extra_patches=((orch, "_narrator_tools_block", _raiser("P3")),), on_raise=on_raise
            )
    assert seen["exc"] is info.value and isinstance(info.value.__cause__, ValueError)
    assert _serving_registrations() <= before
    assert len(cleaned) == 1, "the sandbox cleanup did not run after the interrupt"
    assert "sim.aut" not in seen["threads"], "the stop stage did not end the AUT"
    assert any(name.startswith("Lane-") for name in seen["threads"]), "the worker stop was not cut"
    assert seen["after_cleanup"] == []
    summary = next(r.getMessage() for r in caplog.records if "Simulation setup aborted" in r.getMessage())
    assert "stop_llm_worker" in summary.split("cut by an interrupt:")[1], summary
    assert f"an interrupt arrived during {step}" in caplog.text
    assert f"interrupted during: {step}" in summary
    if step == td.JOIN_AUT_THREAD:
        assert "Interrupted while joining the run's threads" in caplog.text, "the real join did not record it"


@pytest.mark.timeout(300)
def test_the_stdin_phase_raising_after_its_reader_started_still_joins_the_reader(tmp_path: Path) -> None:
    """A builder raising partway: ``start_operator_input`` raises after ``stdin_thread.start()`` (here, building its
    result), and the reader it armed is still joined."""
    from maxim.simulation import operator_input

    checked, info = _run_raising("narrator", tmp_path, ((operator_input, "OperatorInput", _raiser("P6 builder")),))
    assert str(info.value) == "P6 builder"
    assert "sim.stdin" not in checked.threads_left


@pytest.mark.timeout(300)
def test_a_worker_whose_start_raises_halfway_is_still_stopped(tmp_path: Path) -> None:
    """The worker is armed before ``start()`` (E8-S4), so a ``start()`` that started its threads and then raised is
    stopped by the abort; ``LLMWorker.stop`` is safe on a worker that never started."""
    from maxim.agents.llm_worker import LLMWorker

    orig_start = LLMWorker.start

    def start_then_raise(self: Any, *a: Any, **k: Any) -> Any:
        orig_start(self, *a, **k)
        _raiser("worker start")()

    checked, info = _run_raising("narrator", tmp_path, ((LLMWorker, "start", start_then_raise),))
    assert str(info.value) == "worker start"

    from unittest.mock import MagicMock

    from maxim.utils.call_identity import CallRole

    LLMWorker(llm=MagicMock(), role=CallRole.NARRATOR).stop()  # never started: harmless (role= required since #1227)


@pytest.mark.timeout(300)
def test_an_aut_that_dies_before_its_loop_takes_the_session_leaves_no_concept_extractor(tmp_path: Path) -> None:
    """D2-E1: the throwaway instance opens its own hub session at construction; an AUT worker that dies before
    ``run_agentic_loop`` takes it over never ends it, so the abort's ``SHUT_DOWN_AUT_INSTANCE`` does."""
    from maxim.simulation import orchestrator as orch
    from maxim.simulation.stall_detector import StallDetector

    died = threading.Event()

    def aut_dies(*_a: Any, **_k: Any) -> Any:
        died.set()
        raise RuntimeError("the AUT worker died before its loop")

    def raise_after_the_aut_died(*_a: Any, **_k: Any) -> Any:
        assert died.wait(30.0), "the AUT worker never ran"
        _raiser("P6 after the AUT died")()

    checked, info = _run_raising(
        "narrator",
        tmp_path,
        ((orch, "_aut_percept_source_for", aut_dies), (StallDetector, "__init__", raise_after_the_aut_died)),
    )
    assert str(info.value) == "P6 after the AUT died"
    assert not any(name.startswith("concept-extractor") for name in checked.threads_left)


@pytest.mark.timeout(300)
def test_a_refusal_through_the_ledger_logs_warning_not_error(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A stop that lands during the model load refuses the run (``StopStillPending``); the ledger's summary of that
    typed refusal is a WARNING, and the ledger logs no ERROR (D1-A-N3)."""
    from maxim.exceptions import StopStillPending
    from maxim.utils.cancellation import clear_stop_request, request_stop
    from maxim.utils.deadline import Deadline
    from tests.unit._orch_harness import FakeRouter

    def stop_during_load(self: Any, timeout: float = 120.0) -> bool:
        request_stop("test: a stop during the model load", Deadline.after(30.0))
        return True

    try:
        with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
            checked, info = _run_raising(
                "narrator",
                tmp_path,
                ((FakeRouter, "wait_ready", stop_during_load),),
                checked={"expect_cancellation_reset": False},
            )
    finally:
        clear_stop_request()
    assert isinstance(info.value, StopStillPending)
    records = [r for r in caplog.records if r.name == "maxim.simulation.sim_abort"]
    summary = [r for r in records if "Simulation setup aborted" in r.getMessage()]
    assert len(summary) == 1 and summary[0].levelno == logging.WARNING
    assert not [r for r in records if r.levelno >= logging.ERROR]


@pytest.mark.timeout(300)
def test_a_model_build_refusal_is_summarised_at_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Round-1 SHOULD-FIX 2: ``LocalModelUnavailable`` from ``_build_run_llms`` is a typed setup refusal
    (``setup_refusals()``), so the ledger's summary is a WARNING and it logs no ERROR."""
    from maxim.models.language.types import LocalModelUnavailable
    from maxim.simulation import orchestrator as orch

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise LocalModelUnavailable("orch-missing-model")

    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        checked, info = _run_raising("narrator", tmp_path, ((orch, "_build_shared_router", refuse),))
    assert isinstance(info.value, LocalModelUnavailable)
    records = [r for r in caplog.records if r.name == "maxim.simulation.sim_abort"]
    summary = [r for r in records if "Simulation setup aborted" in r.getMessage()]
    assert len(summary) == 1 and summary[0].levelno == logging.WARNING
    assert not [r for r in records if r.levelno >= logging.ERROR]


@pytest.mark.timeout(300)
def test_a_resume_whose_memory_did_not_load_releases_setup_and_is_summarised_at_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#2066: the AUT store restore raises ``ResumeStoreUnloadable`` inside ``build_aut``, after the router, sandbox and
    AUT instance are armed. The ledger releases what setup started (``_Checked``), the refusal reaches the caller
    unchanged with its cause, and, an expected stop, it is summarised at WARNING with no ERROR."""
    from maxim.exceptions import ResumeStoreUnloadable
    from maxim.simulation import sim_aut_build

    root = ValueError("corrupt")

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise ResumeStoreUnloadable("not loaded", session="prior", failures={"nac": "ValueError: corrupt"}) from root

    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        checked, info = _run_raising("narrator", tmp_path, ((sim_aut_build, "_restore_aut_from_session", refuse),))
    assert isinstance(info.value, ResumeStoreUnloadable) and info.value.__cause__ is root
    records = [r for r in caplog.records if r.name == "maxim.simulation.sim_abort"]
    summary = [r for r in records if "Simulation setup aborted" in r.getMessage()]
    assert len(summary) == 1 and summary[0].levelno == logging.WARNING
    assert not [r for r in records if r.levelno >= logging.ERROR]
