"""The setup-abort ledger (#1839 PR B; docs/plans/orchestrator_simrun_approach.md §8.2, §8.5, §8.8).

``sim_abort.py``'s ledger releases what a run's setup started when the run raises before its tail. These tests pin
the ledger on its own: its guards, its order (the tail's table plus the abort-only steps), the stop stage, the stop
bound, the AUT-live skip, the interrupt policy, the summary's level, and the decorator's re-raise. The counterpart
half of the drift test checks that each abort-only step's normal-path release still exists where
``ABORT_ONLY_STEPS`` says it is.
"""

from __future__ import annotations

import ast
import inspect
import logging
import threading
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import pytest

from maxim.simulation import sim_abort
from maxim.simulation import sim_teardown as td
from maxim.utils.cancellation import clear_stop_request, request_stop
from maxim.utils.deadline import Deadline

_SRC = Path(__file__).resolve().parents[2] / "src" / "maxim"


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple, dict]]:
    """Every step function and the stop stage replaced by recorders (``STEP_FUNCTIONS`` is the walker's one lookup)."""
    import maxim.simulation.sim_logger as sim_logger

    calls: list[tuple[str, tuple, dict]] = []
    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)
    for step in sim_abort.ABORT_ORDER:
        monkeypatch.setitem(td.STEP_FUNCTIONS, step, lambda *a, _step=step, **k: calls.append((_step, a, k)))
    monkeypatch.setattr(td, "signal_run_stop", lambda *a: calls.append(("signal_run_stop", a, {})))
    return calls


def _performed(calls: list[tuple[str, tuple, dict]]) -> list[str]:
    return [c[0] for c in calls]


# ── The guards ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_no_ledger_is_bound_outside_a_guarded_call() -> None:
    with pytest.raises(RuntimeError, match="outside a @setup_abort_guarded call"):
        sim_abort.current_setup_abort()


def test_a_ledger_is_not_inherited_by_another_thread() -> None:
    seen: list[BaseException] = []

    @sim_abort.setup_abort_guarded
    def run() -> None:
        sim_abort.current_setup_abort().handoff(SimpleNamespace())

        def off_thread() -> None:
            try:
                sim_abort.current_setup_abort()
            except RuntimeError as e:
                seen.append(e)

        t = threading.Thread(target=off_thread)
        t.start()
        t.join(5.0)

    run()
    assert len(seen) == 1


def test_arm_and_arm_stop_after_handoff_raise_and_handoff_twice_raises() -> None:
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.handoff(SimpleNamespace())
    with pytest.raises(RuntimeError, match="after handoff"):
        ledger.arm(td.CLEANUP_SANDBOX, "another")
    with pytest.raises(RuntimeError, match="after handoff"):
        ledger.arm_stop(threading.Event(), object(), object())
    with pytest.raises(RuntimeError, match="twice"):
        ledger.handoff(SimpleNamespace())


def test_arming_an_unknown_step_raises() -> None:
    with pytest.raises(ValueError, match="unknown teardown step"):
        sim_abort.SetupAbort().arm("join_everything", object())


# ── The order ──────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_abort_order_is_the_tail_table_with_the_abort_only_steps_placed() -> None:
    assert sim_abort.ABORT_ORDER == (
        td.STOP_SPINNER,
        td.JOIN_STDIN_READER,
        td.JOIN_AUT_THREAD,
        td.JOIN_DM_THREAD,
        td.TEAR_DOWN_SUB_SIMULATION,
        td.STOP_LLM_WORKER,
        td.SHUT_DOWN_ORCH_INSTANCE,
        td.SHUT_DOWN_AUT_INSTANCE,
        td.STOP_PLAN_THREADS,
        td.RESTORE_ADOPTED_LEASE,
        td.UNSUBSCRIBE_DN_PAIN_BRIDGE,
        td.CLEANUP_SANDBOX,
        td.END_IMAGINATION_SESSION,
        td.RESET_LLM_CANCELLATION,
        td.STOP_SIM_LOGGING,
        td.RELEASE_SESSION_SINK,
        td.RELEASE_START_PROVENANCE,
    )
    order = sim_abort.ABORT_ORDER
    # The tail's table keeps its own order inside the abort's (the two paths cannot drift).
    assert tuple(s for s in order if s in td.TEARDOWN_STEPS) == td.TEARDOWN_STEPS
    # D2-E1: the AUT instance's shutdown always runs after the AUT thread's join.
    assert order.index(td.JOIN_AUT_THREAD) < order.index(td.SHUT_DOWN_AUT_INSTANCE)
    # The provenance release comes after sim logging stops; the summary goes out just before that.
    assert order.index(td.STOP_SIM_LOGGING) < order.index(td.RELEASE_START_PROVENANCE)


def test_every_step_function_is_in_the_abort_order_once_and_the_abort_only_steps_are_not_the_tails() -> None:
    abort_only = {step for step, _, _ in sim_abort.ABORT_ONLY_STEPS}
    assert set(td.STEP_FUNCTIONS) == set(sim_abort.ABORT_ORDER)
    assert len(set(sim_abort.ABORT_ORDER)) == len(sim_abort.ABORT_ORDER)
    assert set(td.TEARDOWN_STEPS) | abort_only == set(td.STEP_FUNCTIONS)
    assert not abort_only & set(td.TEARDOWN_STEPS), "end_run walks TEARDOWN_STEPS: an abort-only step is not in it"
    assert not abort_only & set(td._TAIL_RESOURCES)
    for step, after, counterpart in sim_abort.ABORT_ONLY_STEPS:
        assert after is None or after in td.TEARDOWN_STEPS, step
        assert counterpart, step
        fn = td.STEP_FUNCTIONS[step]
        assert fn.__name__ == step
        params = inspect.signature(fn).parameters
        assert params["bound"].kind is inspect.Parameter.KEYWORD_ONLY and "aut_running" not in params, step


def test_the_aut_live_steps_are_the_tails_in_table_order() -> None:
    """``sim_teardown.AUT_LIVE_STEPS`` (the name #1866 PR 3's deferred walk uses) is derived from the table; the
    ledger routes by it and keeps no copy."""
    assert td.AUT_LIVE_STEPS == (td.RESTORE_ADOPTED_LEASE, td.UNSUBSCRIBE_DN_PAIN_BRIDGE, td.END_IMAGINATION_SESSION)
    assert set(td.AUT_LIVE_STEPS) <= set(td._RELEASE_STEPS)
    assert list(td.AUT_LIVE_STEPS) == [s for s in td.TEARDOWN_STEPS if s in td.AUT_LIVE_STEPS]
    assert not hasattr(sim_abort, "_AUT_LIVE_STEPS")


def test_a_throwaway_aut_does_not_list_the_adopted_agent_steps_as_released(
    steps: list, caplog: pytest.LogCaptureFixture
) -> None:
    """Round-1 NIT: the summary lists a step only when it had something to release (``_adopted`` None: nothing)."""
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.UNSUBSCRIBE_DN_PAIN_BRIDGE, None, "dn", "bus")
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        ledger.abort(RuntimeError("x"))
    assert _performed(steps) == [td.UNSUBSCRIBE_DN_PAIN_BRIDGE, td.CLEANUP_SANDBOX]  # still walked, as on the tail
    assert "released cleanup_sandbox;" in caplog.text


def test_the_ledgers_wait_set_is_the_waits_before_the_releases() -> None:
    """The waits a second Ctrl+C cuts: every step before the plan writers' stop, plus the AUT instance's shutdown."""
    order = sim_abort.ABORT_ORDER
    expected = set(order[1 : order.index(td.STOP_PLAN_THREADS) + 1])
    assert sim_abort._WAIT_STEPS == expected


def test_the_ledger_never_calls_the_tails_own_walks() -> None:
    """The ledger rides on walk_steps and STEP_FUNCTIONS only: _wait_for_run and release_run_resources belong to
    end_run and may change shape (#1866)."""
    text = (_SRC / "simulation" / "sim_abort.py").read_text()
    for name in ("_wait_for_run", "release_run_resources", "_TAIL_RESOURCES", "td._WAIT_STEPS", "_RELEASE_STEPS"):
        assert name not in text, name


def test_the_abort_walks_what_was_armed_in_the_abort_order_not_the_arming_order(steps: list) -> None:
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    ledger.arm(td.RESET_LLM_CANCELLATION)
    ledger.arm(td.STOP_SIM_LOGGING)
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.arm(td.STOP_LLM_WORKER, "aut-worker")
    ledger.arm(td.STOP_LLM_WORKER, "orch-worker")
    ledger.arm(td.STOP_SPINNER, "spinner")
    ledger.abort(RuntimeError("setup broke"))
    assert _performed(steps) == [
        td.STOP_SPINNER,
        td.STOP_LLM_WORKER,
        td.STOP_LLM_WORKER,
        td.CLEANUP_SANDBOX,
        td.RESET_LLM_CANCELLATION,
        td.STOP_SIM_LOGGING,
        td.RELEASE_START_PROVENANCE,
    ]
    workers = [a for s, a, _ in steps if s == td.STOP_LLM_WORKER]
    assert workers == [("aut-worker",), ("orch-worker",)], "a step's resources go in the order they were armed"
    assert all(k == {"bound": None} for _, _, k in steps)


def test_the_stop_stage_runs_first_once_armed(steps: list) -> None:
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.STOP_SPINNER, "spinner")
    parts = (threading.Event(), "bridge", "source")
    ledger.arm_stop(*parts)
    ledger.abort(RuntimeError("x"))
    assert steps[0] == ("signal_run_stop", parts, {})
    assert _performed(steps) == ["signal_run_stop", td.STOP_SPINNER]


def test_before_the_stop_stage_is_armed_only_the_steps_run(steps: list) -> None:
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    ledger.abort(RuntimeError("x"))
    assert _performed(steps) == [td.RELEASE_START_PROVENANCE]


def test_signal_run_stop_is_the_tails_stop_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_signal_shutdown`` calls ``signal_run_stop``: the abort's stop stage and the tail's are one function."""
    from maxim.models.language import cancellation

    class _Finish:
        def __init__(self) -> None:
            self.finished = False

        def finish(self) -> None:
            self.finished = True

    stop, bridge, source = threading.Event(), _Finish(), _Finish()
    try:
        td.signal_run_stop(stop, bridge, source)
        assert cancellation.is_shutdown_requested()
    finally:
        cancellation.reset_shutdown()
    assert stop.is_set() and bridge.finished and source.finished
    calls = {
        n.func.id
        for n in ast.walk(ast.parse(inspect.getsource(td._signal_shutdown)))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "signal_run_stop" in calls and "request_shutdown" not in calls


# ── The stop bound and the AUT-live skip ───────────────────────────────────────────────────────────────────────────


def test_under_a_pending_stop_every_wait_gets_the_tails_share_of_its_deadline(steps: list) -> None:
    """The waits get the run wait's bound (the share of the stop, fixed once by ``_RunWait``); a release gets none,
    as on the normal path."""
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.JOIN_STDIN_READER, "reader")
    ledger.arm(td.STOP_LLM_WORKER, "worker")
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    deadline = Deadline.after(10.0)
    request_stop("test", deadline)
    try:
        ledger.abort(RuntimeError("x"))
    finally:
        clear_stop_request()
    bounds = {s: k["bound"] for s, _, k in steps}
    reader, worker = bounds[td.JOIN_STDIN_READER], bounds[td.STOP_LLM_WORKER]
    assert isinstance(reader, Deadline) and reader is worker, "one bound, fixed by the first stop seen"
    assert reader.remaining() <= deadline.share(td._SIM_TAIL_SHARE).remaining() + 0.01
    assert bounds[td.CLEANUP_SANDBOX] is None


class _Thread:
    """A stand-in for the AUT thread in its join tuple; the join steps are faked, so it is never joined."""

    def is_alive(self) -> bool:
        return False


@pytest.fixture
def live_aut() -> Any:
    """Arms the AUT join with a stand-in and, when ``alive``, starts a REAL writer on the ledger's ``RunWriters`` that
    runs until the returned event is set (#1866 PR 3: liveness is the writers', never a join's outcome)."""
    gates: list[threading.Event] = []

    def arm(ledger: sim_abort.SetupAbort, alive: bool) -> threading.Event | None:
        ledger.arm(td.JOIN_AUT_THREAD, _Thread(), sim_abort._RUN_WAIT)
        if not alive:
            return None
        gate = threading.Event()
        gates.append(gate)
        ledger.writers.start_writer(ledger.writers.writer_thread("sim.aut", gate.wait))
        return gate

    yield arm
    for gate in gates:
        gate.set()


_AUT_LIVE = [td.RESTORE_ADOPTED_LEASE, td.UNSUBSCRIBE_DN_PAIN_BRIDGE, td.END_IMAGINATION_SESSION]


def _wait_settled(ledger: sim_abort.SetupAbort) -> None:
    assert ledger.writers.wait_settled(5.0), "the deferred walk never ran"


@pytest.mark.parametrize("alive", [True, False])
def test_an_aut_that_outlives_its_join_defers_the_steps_that_act_on_it(steps: list, alive: bool, live_aut: Any) -> None:
    """#1866 PR 3: while a writer is alive the AUT-live steps are neither run nor skipped but deferred, and run once,
    in their order, at its exit; with none alive they run in their slot."""
    ledger = sim_abort.SetupAbort()
    gate = live_aut(ledger, alive)
    ledger.arm(td.RESTORE_ADOPTED_LEASE, "adopted", "registry", "agent")
    ledger.arm(td.UNSUBSCRIBE_DN_PAIN_BRIDGE, "adopted", "dn", "bus")
    ledger.arm(td.END_IMAGINATION_SESSION, "trigger", "nac", "registry")
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.abort(RuntimeError("x"))
    performed = [s for s in _performed(steps) if s != td.JOIN_AUT_THREAD]
    if alive:
        assert performed == [td.CLEANUP_SANDBOX] and ledger.writers.pending()
        gate.set()
        _wait_settled(ledger)
        assert [s for s in _performed(steps) if s != td.JOIN_AUT_THREAD] == [td.CLEANUP_SANDBOX, *_AUT_LIVE]
    else:
        assert performed == [td.RESTORE_ADOPTED_LEASE, td.UNSUBSCRIBE_DN_PAIN_BRIDGE, td.CLEANUP_SANDBOX, _AUT_LIVE[2]]


def test_a_deferral_logs_one_line_naming_its_steps_and_the_summary_says_deferred(
    steps: list, live_aut: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The deferral is one WARNING, ``aut_live_steps_deferred``, naming each step and the thread it waits for; the
    ledger's summary lists the steps as deferred, not released."""
    ledger = sim_abort.SetupAbort()
    gate = live_aut(ledger, True)
    ledger.arm(td.RESTORE_ADOPTED_LEASE, "adopted", "registry", "agent")
    ledger.arm(td.UNSUBSCRIBE_DN_PAIN_BRIDGE, "adopted", "dn", "bus")
    with caplog.at_level(logging.WARNING):
        ledger.abort(RuntimeError("x"))
    lines = [r.getMessage() for r in caplog.records if "aut_live_steps_deferred" in r.getMessage()]
    assert len(lines) == 2 and all("sim.aut" in m for m in lines), lines  # the ledger walks one step at a time
    assert "restore_adopted_lease" in lines[0] and "unsubscribe_dn_pain_bridge" in lines[1]
    summary = next(r.getMessage() for r in caplog.records if "Simulation setup aborted" in r.getMessage())
    assert "deferred to the AUT's exit: restore_adopted_lease, unsubscribe_dn_pain_bridge" in summary
    gate.set()
    _wait_settled(ledger)


# ── The interrupt policy ───────────────────────────────────────────────────────────────────────────────────────────


def _interrupting(monkeypatch: pytest.MonkeyPatch, steps: list, step: str) -> None:
    def interrupt(*a: Any, **k: Any) -> None:
        steps.append((step, a, k))
        raise KeyboardInterrupt

    monkeypatch.setitem(td.STEP_FUNCTIONS, step, interrupt)


def _arm_everything(ledger: sim_abort.SetupAbort) -> None:
    ledger.arm(td.STOP_SPINNER, "spinner")
    ledger.arm(td.JOIN_STDIN_READER, "reader")
    ledger.arm(td.JOIN_AUT_THREAD, _Thread(), sim_abort._RUN_WAIT)
    ledger.arm(td.JOIN_DM_THREAD, "dm", [], sim_abort._RUN_WAIT)
    ledger.arm(td.TEAR_DOWN_SUB_SIMULATION, "spawn")
    ledger.arm(td.STOP_LLM_WORKER, "worker")
    ledger.arm(td.SHUT_DOWN_ORCH_INSTANCE, "orch")
    ledger.arm(td.SHUT_DOWN_AUT_INSTANCE, "aut")
    ledger.arm(td.STOP_PLAN_THREADS, "agent")
    ledger.arm(td.RESTORE_ADOPTED_LEASE, "adopted", "registry", "id")
    ledger.arm(td.UNSUBSCRIBE_DN_PAIN_BRIDGE, "adopted", "dn", "bus")
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.arm(td.END_IMAGINATION_SESSION, "trigger", "nac", "registry")
    ledger.arm(td.RESET_LLM_CANCELLATION)
    ledger.arm(td.STOP_SIM_LOGGING)
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")


def test_a_second_interrupt_in_the_aut_join_cuts_the_waits_defers_the_aut_live_steps_and_keeps_the_releases(
    steps: list, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The interrupted join leaves the AUT running (a real writer here): the waits after it are cut, the AUT-live steps
    are deferred to its exit (#1866 PR 3), and the releases that do not wait still run."""
    _interrupting(monkeypatch, steps, td.JOIN_AUT_THREAD)
    ledger = sim_abort.SetupAbort()
    _arm_everything(ledger)
    gate = threading.Event()
    ledger.writers.start_writer(ledger.writers.writer_thread("sim.aut", gate.wait))
    try:
        with caplog.at_level(logging.WARNING, logger="maxim.simulation.sim_abort"):
            ledger.abort(KeyboardInterrupt())
        assert _performed(steps) == [
            td.STOP_SPINNER,
            td.JOIN_STDIN_READER,
            td.JOIN_AUT_THREAD,  # interrupted inside: every wait after it is cut
            td.CLEANUP_SANDBOX,
            td.RESET_LLM_CANCELLATION,
            td.STOP_SIM_LOGGING,
            td.RELEASE_START_PROVENANCE,
        ]
    finally:
        gate.set()
    _wait_settled(ledger)
    assert _performed(steps)[-3:] == _AUT_LIVE, "the deferred walk runs at the AUT's exit, in its order"
    assert "an interrupt arrived during join_aut_thread" in caplog.text
    summary = next(r for r in caplog.records if "Simulation setup aborted" in r.getMessage()).getMessage()
    assert "waits cut by an interrupt: join_dm_thread, tear_down_sub_simulation" in summary
    assert "interrupted during: join_aut_thread" in summary


def test_a_second_interrupt_between_the_waits_cuts_only_the_later_waits(
    steps: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupt in a step that has finished its work (as if it arrived between two steps): the waits after it are
    cut, the AUT's join had already run, so the AUT-live steps are not skipped."""
    _interrupting(monkeypatch, steps, td.TEAR_DOWN_SUB_SIMULATION)
    ledger = sim_abort.SetupAbort()
    _arm_everything(ledger)
    ledger.abort(RuntimeError("x"))
    performed = _performed(steps)
    assert performed[: performed.index(td.TEAR_DOWN_SUB_SIMULATION) + 1] == [
        td.STOP_SPINNER,
        td.JOIN_STDIN_READER,
        td.JOIN_AUT_THREAD,
        td.JOIN_DM_THREAD,
        td.TEAR_DOWN_SUB_SIMULATION,
    ]
    for cut in (td.STOP_LLM_WORKER, td.SHUT_DOWN_ORCH_INSTANCE, td.SHUT_DOWN_AUT_INSTANCE, td.STOP_PLAN_THREADS):
        assert cut not in performed, cut
    assert performed[-3:] == [td.RESET_LLM_CANCELLATION, td.STOP_SIM_LOGGING, td.RELEASE_START_PROVENANCE]
    assert [s for s in performed if s in _AUT_LIVE] == _AUT_LIVE, "no writer is alive: they run in their slot"


def test_an_interrupt_in_the_stop_stage_cuts_every_wait(steps: list, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(*a: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(td, "signal_run_stop", interrupt)
    ledger = sim_abort.SetupAbort()
    _arm_everything(ledger)
    ledger.arm_stop(threading.Event(), "bridge", "source")
    ledger.abort(RuntimeError("x"))
    performed = _performed(steps)
    assert not set(performed) & sim_abort._WAIT_STEPS
    assert performed[-3:] == [td.RESET_LLM_CANCELLATION, td.STOP_SIM_LOGGING, td.RELEASE_START_PROVENANCE]


def test_a_faulting_stop_stage_is_logged_and_the_steps_still_run(
    steps: list, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*a: Any) -> None:
        raise OSError("signal broke")

    monkeypatch.setattr(td, "signal_run_stop", broken)
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.JOIN_STDIN_READER, "reader")
    ledger.arm_stop(threading.Event(), "bridge", "source")
    with caplog.at_level(logging.DEBUG):
        ledger.abort(RuntimeError("x"))
    assert _performed(steps) == [td.JOIN_STDIN_READER]
    assert "the stop stage failed" in caplog.text


def test_a_faulting_step_is_logged_and_the_rest_still_run(
    steps: list, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*a: Any, **k: Any) -> None:
        raise OSError("cleanup broke")

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.CLEANUP_SANDBOX, broken)
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.arm(td.STOP_SIM_LOGGING)
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    with caplog.at_level(logging.DEBUG):
        ledger.abort(RuntimeError("x"))
    assert _performed(steps) == [td.STOP_SIM_LOGGING, td.RELEASE_START_PROVENANCE]
    assert "walk_steps:cleanup_sandbox" in caplog.text


# ── The summary line ───────────────────────────────────────────────────────────────────────────────────────────────


def _refusals() -> list[BaseException]:
    """One instance of every class in ``setup_refusals()``, each built explicitly (a class whose constructor changes
    fails here, never drops out of the test)."""
    from maxim._offline import OfflineRefusal
    from maxim.exceptions import (
        AdventureStillEnding,
        CloudBudgetInvalid,
        CloudLaneUnserved,
        ConfigJsonInvalid,
        ConfigJsonTooNew,
        ConfigJsonUnreadable,
        ContainmentRootRefused,
        LeaderRefusal,
        LLMRoutingConfigInvalid,
        ResumeStoreUnloadable,
        SandboxUnavailable,
        StopStillPending,
        UserProfilesInvalid,
    )
    from maxim.models.language.types import AutRouterUnavailable, LocalModelUnavailable

    found: list[BaseException] = [
        AdventureStillEnding("console_agent"),  # #1866 PR 3
        LeaderRefusal("refused"),
        OfflineRefusal("refused"),
        ContainmentRootRefused("refused"),  # #1811
        SandboxUnavailable("no sandbox"),  # #1596
        UserProfilesInvalid("invalid"),
        LLMRoutingConfigInvalid("invalid"),
        ConfigJsonInvalid("invalid"),  # #2107: config.json's refusals are CONFIG_REFUSALS
        ConfigJsonTooNew("too new"),
        ConfigJsonUnreadable("unreadable"),
        CloudLaneUnserved("medium", source="--cloud-lane"),  # #1781
        CloudBudgetInvalid("invalid"),  # #2043
        ResumeStoreUnloadable("not loaded", session="s", failures={"nac": "ValueError: corrupt"}),  # #2066
        StopStillPending("test", refused="simulation"),
        LocalModelUnavailable("some-model"),
        AutRouterUnavailable("some-aut-model", reason="refused"),
    ]
    assert {type(e) for e in found} == set(sim_abort.setup_refusals()), "a refusal class is not built here"
    return found


@pytest.mark.parametrize("original", _refusals(), ids=lambda e: type(e).__name__)
def test_a_typed_refusal_is_summarised_at_warning(
    steps: list, caplog: pytest.LogCaptureFixture, original: BaseException
) -> None:
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        ledger.abort(original)
    (summary,) = [r for r in caplog.records if "Simulation setup aborted" in r.getMessage()]
    assert summary.levelno == logging.WARNING
    assert type(original).__name__ in summary.getMessage()


@pytest.mark.parametrize("original", [RuntimeError("boom"), SystemExit(2), None], ids=repr)
def test_anything_else_is_summarised_at_error(
    steps: list, caplog: pytest.LogCaptureFixture, original: BaseException | None
) -> None:
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        ledger.abort(original)
    (summary,) = [r for r in caplog.records if "Simulation setup aborted" in r.getMessage()]
    assert summary.levelno == logging.ERROR
    assert "released release_start_provenance" in summary.getMessage()


@pytest.mark.parametrize("original", [KeyboardInterrupt(), SystemExit(0), SystemExit(None)], ids=repr)
def test_a_ctrl_c_or_a_clean_exit_is_summarised_at_warning(
    steps: list, caplog: pytest.LogCaptureFixture, original: BaseException
) -> None:
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        ledger.abort(original)
    (summary,) = [r for r in caplog.records if "Simulation setup aborted" in r.getMessage()]
    assert summary.levelno == logging.WARNING


def test_an_unprintable_original_is_summarised_by_its_type(steps: list, caplog: pytest.LogCaptureFixture) -> None:
    class Unprintable(RuntimeError):
        def __str__(self) -> str:
            raise ValueError("no")

    ledger = sim_abort.SetupAbort()
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        ledger.abort(Unprintable())
    assert "Unprintable (its message could not be rendered)" in caplog.text


def test_an_interrupt_during_the_summary_still_releases_the_rest(
    steps: list, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """SHOULD-FIX 1's real gap: an interrupt outside any step (the summary line) never escapes ``abort()``, and the
    two releases after it still run; the decorator then re-raises the original."""

    def interrupt(*a: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(sim_abort.SetupAbort, "_summary", staticmethod(interrupt))

    @sim_abort.setup_abort_guarded
    def run() -> None:
        ledger = sim_abort.current_setup_abort()
        ledger.arm(td.STOP_SIM_LOGGING)
        ledger.arm(td.RELEASE_START_PROVENANCE, "start")
        raise RuntimeError("setup broke")

    with caplog.at_level(logging.WARNING, logger="maxim.simulation.sim_abort"):
        with pytest.raises(RuntimeError, match="setup broke"):
            run()
    assert _performed(steps) == [td.STOP_SIM_LOGGING, td.RELEASE_START_PROVENANCE]
    assert "an interrupt arrived during the summary" in caplog.text


def test_a_wrong_arm_is_logged_at_error_and_the_walk_goes_on(
    steps: list, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``walk_steps`` re-raises ``TeardownArmError``; ``abort()`` must not (it names the arm and finishes)."""

    def wrong(*a: Any, **k: Any) -> None:
        raise td.TeardownArmError("a join step's run_wait must be the walk's _RunWait")

    monkeypatch.setitem(td.STEP_FUNCTIONS, td.CLEANUP_SANDBOX, wrong)
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        ledger.abort(RuntimeError("x"))
    assert _performed(steps) == [td.RELEASE_START_PROVENANCE]
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("cleanup_sandbox was armed wrong" in m for m in errors)
    assert "not released (a fault or a wrong arm): cleanup_sandbox" in caplog.text


def test_arm_checks_the_step_functions_arity() -> None:
    """Round-1 SHOULD-FIX 7 / wire N-a: a wrong-length arm fails at the arm site, not as a swallowed TypeError."""
    ledger = sim_abort.SetupAbort()
    with pytest.raises(td.TeardownArmError, match="restore_adopted_lease"):
        ledger.arm(td.RESTORE_ADOPTED_LEASE, "adopted", "registry")
    with pytest.raises(td.TeardownArmError):
        ledger.arm(td.JOIN_AUT_THREAD, threading.Thread(target=lambda: None), None)  # not through start_aut_thread
    with pytest.raises(td.TeardownArmError, match="not built by this run's RunWriters"):
        ledger.start_dm_thread(threading.Thread(target=lambda: None), [])  # a writer starts only through writer_thread
    aut = ledger.start_aut_thread(lambda: None, None)
    dm = ledger.writers.writer_thread("sim.dm", lambda: None)
    ledger.start_dm_thread(dm, [])
    aut.join(5.0)
    dm.join(5.0)
    assert not ledger.writers.any_alive()


def test_the_real_aut_join_records_an_interrupt_and_the_ledger_cuts_the_waits_after_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The REAL ``join_aut_thread`` over a thread whose ``join`` raises KeyboardInterrupt (#1866 PR 1a: a join slice
    never propagates it). The ledger reads ``_RunWait.interrupted`` after the join: the waits after it are cut, the
    releases still run, and nothing escapes ``abort()``. The stand-in reports no live writer, so the lease restore runs
    in its slot (#1866 PR 3: the walker routes by the run's writers, not by how a join ended)."""
    import maxim.simulation.sim_logger as sim_logger

    monkeypatch.setattr(sim_logger, "display_status", lambda *a, **k: None)

    class InterruptingThread:
        name = "sim.aut"

        def __init__(self) -> None:
            self.joins = 0

        def join(self, timeout: float | None = None) -> None:
            self.joins += 1
            if self.joins == 1:
                raise KeyboardInterrupt

        def is_alive(self) -> bool:
            return False

    calls: list[tuple[str, dict]] = []
    for step in (td.STOP_LLM_WORKER, td.RESTORE_ADOPTED_LEASE, td.CLEANUP_SANDBOX, td.RELEASE_START_PROVENANCE):
        monkeypatch.setitem(td.STEP_FUNCTIONS, step, lambda *a, _s=step, **k: calls.append((_s, k)))
    ledger = sim_abort.SetupAbort()
    thread = InterruptingThread()
    ledger.arm(td.JOIN_AUT_THREAD, thread, sim_abort._RUN_WAIT)
    ledger.arm(td.STOP_LLM_WORKER, "worker")
    ledger.arm(td.RESTORE_ADOPTED_LEASE, "adopted", "registry", "id")
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    with caplog.at_level(logging.WARNING):
        ledger.abort(RuntimeError("setup broke"))
    assert thread.joins >= 2, "the real join goes on after the interrupt, within its bound"
    performed = [s for s, _ in calls]
    assert performed == [td.RESTORE_ADOPTED_LEASE, td.CLEANUP_SANDBOX, td.RELEASE_START_PROVENANCE]
    assert dict(calls)[td.RESTORE_ADOPTED_LEASE] == {"bound": None}
    assert "Interrupted while joining the run's threads" in caplog.text
    summary = next(r.getMessage() for r in caplog.records if "Simulation setup aborted" in r.getMessage())
    assert "waits cut by an interrupt: stop_llm_worker" in summary and "interrupted during: join_aut_thread" in summary


def test_a_ceiling_hit_defers_the_aut_live_steps_but_runs_every_other_wait(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Delta round 1 (executor): an unattended-ceiling hit is not an interrupt. The tail's ``_wait_for_run`` runs the
    remaining waits under ``wait.current()``; so does the ledger: the worker and plan-writer stops still run (their
    threads would leak in the unattended process), the AUT-live steps are deferred to the still-running AUT's exit
    (#1866 PR 3), and the walk is not marked interrupted. (From the executor's delta-1 probe.)"""
    seen: list[tuple[str, dict]] = []
    for name in list(td.STEP_FUNCTIONS):

        def fake(*res: Any, _n: str = name, **kw: Any) -> None:
            seen.append((_n, kw))
            if _n == td.JOIN_AUT_THREAD:
                res[-1].ceiling_hit = True

        monkeypatch.setitem(td.STEP_FUNCTIONS, name, fake)
    walks: list[Any] = []
    orig_summary = sim_abort.SetupAbort._summary
    monkeypatch.setattr(
        sim_abort.SetupAbort, "_summary", staticmethod(lambda o, w: (walks.append(w), orig_summary(o, w)))
    )
    ledger = sim_abort.SetupAbort()
    gate = threading.Event()  # the AUT the ceiling left running: a real writer
    ledger.writers.start_writer(ledger.writers.writer_thread("sim.aut", gate.wait))
    ledger.arm(td.STOP_LLM_WORKER, object())
    ledger.arm(td.JOIN_AUT_THREAD, _Thread(), sim_abort._RUN_WAIT)
    ledger.arm(td.STOP_PLAN_THREADS, object())
    ledger.arm(td.RESTORE_ADOPTED_LEASE, "adopted", "registry", "id")
    with caplog.at_level(logging.DEBUG, logger="maxim.simulation.sim_abort"):
        ledger.abort(RuntimeError("x"))
    performed = [n for n, _ in seen]
    assert td.STOP_LLM_WORKER in performed and td.STOP_PLAN_THREADS in performed
    assert td.RESTORE_ADOPTED_LEASE not in performed and walks[0].deferred == [td.RESTORE_ADOPTED_LEASE]
    gate.set()
    assert ledger.writers.wait_settled(5.0)
    assert [n for n, _ in seen][-1] == td.RESTORE_ADOPTED_LEASE
    assert walks[0].interrupted is False and walks[0].cut == [] and walks[0].ceiling_at == [td.JOIN_AUT_THREAD]
    assert "the unattended join ceiling hit at: join_aut_thread" in caplog.text


def test_importing_the_orchestrator_does_not_load_the_llm_router(tmp_path: Path) -> None:
    """Delta round 1 (D1): the setup-refusal set is built on first use, so importing the orchestrator (and the
    ledger) loads no ``maxim.models.language`` module. A fresh interpreter under a scratch HOME."""
    import os
    import subprocess
    import sys

    code = (
        "import sys; import maxim.simulation.orchestrator; "
        "print(sorted(m for m in sys.modules if m.startswith('maxim.models.language')))"
    )
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(_SRC.parent)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    loaded = out.stdout.strip().splitlines()[-1]
    assert "maxim.models.language.router" not in loaded, loaded


def test_the_summary_goes_out_before_sim_logging_stops(
    steps: list, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """So it lands in the run's JSONL: the two steps after it log to the process log only (D3-A-N2)."""
    order: list[str] = []
    monkeypatch.setitem(td.STEP_FUNCTIONS, td.STOP_SIM_LOGGING, lambda **k: order.append("stop_sim_logging"))
    monkeypatch.setattr(sim_abort.SetupAbort, "_summary", staticmethod(lambda *a: order.append("summary")))
    ledger = sim_abort.SetupAbort()
    ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
    ledger.arm(td.STOP_SIM_LOGGING)
    ledger.arm(td.RELEASE_START_PROVENANCE, "start")
    ledger.abort(RuntimeError("x"))
    assert order == ["summary", "stop_sim_logging"]


# ── The decorator ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_raise_before_handoff_releases_and_re_raises_the_original_with_its_cause(steps: list) -> None:
    cause = ValueError("the root")

    @sim_abort.setup_abort_guarded
    def run() -> None:
        ledger = sim_abort.current_setup_abort()
        ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
        try:
            raise cause
        except ValueError as e:
            raise RuntimeError("setup broke") from e

    with pytest.raises(RuntimeError, match="setup broke") as info:
        run()
    assert info.value.__cause__ is cause and info.value.__context__ is cause
    assert _performed(steps) == [td.CLEANUP_SANDBOX]


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_a_base_exception_during_setup_tears_down_too(steps: list, exc: type[BaseException]) -> None:
    @sim_abort.setup_abort_guarded
    def run() -> None:
        sim_abort.current_setup_abort().arm(td.CLEANUP_SANDBOX, "sandbox")
        raise exc()

    with pytest.raises(exc):
        run()
    assert _performed(steps) == [td.CLEANUP_SANDBOX]


def test_after_handoff_a_raise_or_a_return_releases_nothing(steps: list) -> None:
    @sim_abort.setup_abort_guarded
    def run(fail: bool) -> str:
        ledger = sim_abort.current_setup_abort()
        ledger.arm(td.CLEANUP_SANDBOX, "sandbox")
        ledger.handoff(SimpleNamespace())
        if fail:
            raise RuntimeError("the tail raised")
        return "result"

    assert run(False) == "result"
    with pytest.raises(RuntimeError, match="the tail raised"):
        run(True)
    assert steps == []


def test_a_return_before_handoff_releases_then_raises_the_backstop(steps: list) -> None:
    from maxim.exceptions import RUN_REFUSALS

    @sim_abort.setup_abort_guarded
    def run() -> str:
        sim_abort.current_setup_abort().arm(td.CLEANUP_SANDBOX, "sandbox")
        return "result"

    with pytest.raises(sim_abort.SetupAbortNotHandedOff):
        run()
    assert _performed(steps) == [td.CLEANUP_SANDBOX]
    assert not issubclass(sim_abort.SetupAbortNotHandedOff, RUN_REFUSALS)


def test_the_decorator_keeps_the_signature_and_each_call_gets_its_own_ledger() -> None:
    ledgers: list[sim_abort.SetupAbort] = []

    @sim_abort.setup_abort_guarded
    def run(goal: str, *, depth: int = 0) -> None:
        """A run."""
        ledger = sim_abort.current_setup_abort()
        ledgers.append(ledger)
        ledger.handoff(SimpleNamespace())
        if depth == 0:
            run(goal, depth=1)  # the /new re-entry: the inner run opens its own ledger
        assert sim_abort.current_setup_abort() is ledger

    run("goal")
    assert list(inspect.signature(run).parameters) == ["goal", "depth"]
    assert run.__doc__ == "A run." and run.__name__ == "run"
    assert len(ledgers) == 2 and ledgers[0] is not ledgers[1]
    with pytest.raises(RuntimeError):
        sim_abort.current_setup_abort()  # reset once the call returned


# ── The drift test's counterpart half: each abort-only step's normal-path release still exists ────────────────────


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    (fn,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    return fn


def _called(node: ast.AST) -> set[str]:
    """Every called name in ``node``: ``f(...)`` as ``f``, ``a.b.f(...)`` as ``a.b.f``."""
    names: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            names.add(ast.unparse(n.func))
    return names


def test_each_abort_only_steps_counterpart_still_releases_on_the_normal_path() -> None:
    from tests.unit._orchestrator_source import start_simulation_mode_def

    counterparts = {step: counterpart for step, _, counterpart in sim_abort.ABORT_ONLY_STEPS}
    assert set(counterparts) == {
        td.STOP_SPINNER,
        td.SHUT_DOWN_AUT_INSTANCE,
        td.RELEASE_START_PROVENANCE,
        td.RELEASE_SESSION_SINK,
    }

    # STOP_SPINNER: the main try's finally stops the spinner.
    run = start_simulation_mode_def()
    finals = [n for n in ast.walk(run) if isinstance(n, ast.Try) and n.finalbody]
    assert any("bridge._spinner.stop" in _called(ast.Module(body=t.finalbody, type_ignores=[])) for t in finals)

    # SHUT_DOWN_AUT_INSTANCE: the AUT loop gets the instance's hub, and the loop's bio_session ends that session. The
    # sim AUT's loop runs through orchestrator._run_sim_aut's run_loop_stack call (#1840), which forwards memory_hub to
    # run_agentic_loop.
    sim_aut = _function(_SRC / "simulation" / "orchestrator.py", "_run_sim_aut")
    loop_call = next(
        n
        for n in ast.walk(sim_aut)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "run_loop_stack"
    )
    assert any(k.arg == "memory_hub" and ast.unparse(k.value) == "aut_memory_hub" for k in loop_call.keywords)
    forward = next(
        n
        for n in ast.walk(_function(_SRC / "runtime" / "bootstrap.py", "run_loop_stack"))
        if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("run_agentic_loop")
    )
    assert any(k.arg == "memory_hub" and ast.unparse(k.value) == "memory_hub" for k in forward.keywords)
    assert "bio_session" in _called(_function(_SRC / "runtime" / "agent_loop.py", "run_agentic_loop"))
    assert "end_bio_session" in _called(_function(_SRC / "runtime" / "bio_integration.py", "_close_session"))

    # RELEASE_START_PROVENANCE: save_run_report -> _sim_provenance -> report.run_provenance (pops the token) ->
    # serving_provenance.serving_provenance -> _release_sim.
    sim = _SRC / "simulation"
    assert "_sim_provenance" in _called(_function(sim / "sim_teardown.py", "save_run_report"))
    assert "run_provenance" in _called(_function(sim / "sim_teardown.py", "_sim_provenance"))
    run_prov = _function(sim / "report.py", "run_provenance")
    assert "start.pop" in _called(run_prov) and "serving_provenance" in _called(run_prov)
    assert "_release_sim" in _called(_function(sim / "serving_provenance.py", "serving_provenance"))
    # ... and the abort's own release is that same pop's registration.
    assert "release_serving_start" in _called(_function(sim / "report.py", "release_start_provenance"))
    # The run-evidence record (#1944 PR B): the normal path releases it in end_run's finally, after the last save; the
    # abort releases it with the serving registration.
    end_run = _function(sim / "sim_teardown.py", "end_run")
    finals = [n for n in ast.walk(end_run) if isinstance(n, ast.Try) and n.finalbody]
    assert any("run_evidence.release" in _called(ast.Module(body=t.finalbody, type_ignores=[])) for t in finals)
    assert "run_evidence.release" in _called(_function(sim / "report.py", "release_start_provenance"))
    # RELEASE_SESSION_SINK (#1265): end_run's finally closes the session's lane-metrics sink, after the last save.
    assert any("close_session_sink" in _called(ast.Module(body=t.finalbody, type_ignores=[])) for t in finals)
    assert "close_session_sink" in _called(_function(sim / "sim_teardown.py", "release_session_sink"))


def test_the_abort_only_step_functions_release_what_they_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    from maxim.simulation import report

    spinner = MagicMock()
    td.stop_spinner(spinner, bound=None)
    spinner.stop.assert_called_once_with()

    instance = MagicMock()
    td.shut_down_aut_instance(instance, bound=None)
    kwargs = instance.shutdown.call_args.kwargs
    assert kwargs["consolidation"] == "lightweight" and kwargs["deadline"] is None
    assert kwargs["loop_wait"].remaining() == 0.0, "unbounded: nothing waits for a loop that took the session"
    bound = Deadline.after(3.0)
    td.shut_down_aut_instance(instance, bound=bound)
    assert instance.shutdown.call_args.kwargs == {"consolidation": "lightweight", "deadline": bound, "loop_wait": bound}

    released: list[Any] = []
    monkeypatch.setattr(report, "release_start_provenance", released.append)
    td.release_start_provenance({"token": 1}, bound=None)
    assert released == [{"token": 1}]


# ── The run's arm lines: the static guards (commit 4) ──────────────────────────────────────────────────────────────


def _setup_functions() -> list[tuple[str, ast.FunctionDef]]:
    """The run and every builder it hands its ledger to, DERIVED (round-1 SHOULD-FIX 3): ``start_simulation_mode``
    and every ``_orchestrator_source.PARTS`` function that takes a ``setup_abort`` keyword (strict rule (d):
    ``setup_abort=setup_abort``), so a later slice's builder joins the census by its signature, not by a hand list."""
    from tests.unit._orchestrator_source import PARTS, SIMULATION

    found = []
    for file, name in PARTS:
        fn = _function(SIMULATION / file, name)
        if name == "start_simulation_mode" or "setup_abort" in {a.arg for a in fn.args.kwonlyargs}:
            found.append((name, fn))
    assert found[0][0] == "start_simulation_mode"
    return found


def test_the_census_finds_every_builder_the_run_hands_its_ledger_to() -> None:
    """Each ``setup_abort=setup_abort`` keyword the run, or a builder it handed the ledger to, passes names a builder
    the census reads (the build_aut slice: ``build_aut`` hands it on to its sub-builders)."""
    setup = _setup_functions()
    handed = {
        ast.unparse(n.func)
        for _, fn in setup
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and any(k.arg == "setup_abort" for k in n.keywords)
    }
    assert handed == {name for name, _ in setup[1:]}
    assert handed == {
        "start_operator_input",
        "_build_aut_default_network",
        "build_aut",
        "_build_aut_agent",
        "_build_aut_llm",
        "_begin_session",
        "_adopt_early",  # #932: the early persistent-agent adoption, moved out of the run, takes the ledger's writers
    }


def _is_ledger_call(node: ast.AST, method: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "setup_abort"
    )


# The ledger's named arms, each a fixed step (the join shapes live in sim_abort.py, one place for #1866's rebase).
# The two writer threads start AND arm through one ledger call each (#1866 PR 3: a writer starts only through the run's
# RunWriters, so its exit runs the deferred walk).
_NAMED_ARMS = {"start_aut_thread": td.JOIN_AUT_THREAD, "start_dm_thread": td.JOIN_DM_THREAD}


def _arm_of(node: Any) -> tuple[str, list[str]] | None:
    """``setup_abort.arm(STEP, *resources)`` or a named arm, as (the step's value, each resource as source text)."""
    if _is_ledger_call(node, "arm"):
        assert isinstance(node.args[0], ast.Name), ast.unparse(node)
        return getattr(td, node.args[0].id), [ast.unparse(a) for a in node.args[1:]]
    for method, step in _NAMED_ARMS.items():
        if _is_ledger_call(node, method):
            return step, [ast.unparse(a) for a in node.args]
    return None


def _arms(fn: ast.FunctionDef) -> list[tuple[str, list[str], int]]:
    """Every arm in ``fn``: (the step, each resource as source text, line)."""
    out = []
    for n in ast.walk(fn):
        arm = _arm_of(n)
        if arm is not None:
            out.append((arm[0], arm[1], n.lineno))
    return out


def _nested_defs(fn: ast.FunctionDef) -> set[int]:
    """The ids of every node inside a function nested in ``fn`` (a thread's target is not the run's setup)."""
    inner: set[int] = set()
    for n in ast.walk(fn):
        if n is not fn and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            inner |= {id(m) for m in ast.walk(n)}
    return inner


def test_handoff_precedes_every_return() -> None:
    """A8-S3: ``setup_abort.handoff()`` occurs exactly once in ``start_simulation_mode``, on the line before
    ``end_run``, and no return of the run's own precedes it (a nested function's returns are its own)."""
    (_, run), *_ = _setup_functions()
    inner = _nested_defs(run)
    handoffs = [n for n in ast.walk(run) if _is_ledger_call(n, "handoff") and id(n) not in inner]
    assert len(handoffs) == 1
    line = handoffs[0].lineno
    returns = [n.lineno for n in ast.walk(run) if isinstance(n, ast.Return) and id(n) not in inner]
    assert returns and all(r > line for r in returns), (line, returns)
    end_run = [
        n.lineno
        for n in ast.walk(run)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "end_run"
    ]
    assert end_run == [line + 1], "handoff() is the line before end_run"


def test_the_ledger_is_read_once_on_the_line_after_the_carried_settings() -> None:
    """The ContextVar is read once (A8-N3), after ``_carried_settings(locals())`` so it never joins the settings."""
    (_, run), *_ = _setup_functions()
    reads = [n for n in ast.walk(run) if isinstance(n, ast.Call) and ast.unparse(n.func) == "current_setup_abort"]
    carried = [n for n in ast.walk(run) if isinstance(n, ast.Call) and ast.unparse(n.func) == "_carried_settings"]
    assert len(reads) == 1 and len(carried) == 1 and reads[0].lineno == carried[0].lineno + 1
    decorators = [ast.unparse(d) for d in run.decorator_list]
    assert decorators == ["setup_abort_guarded"]


# Started, but armed elsewhere or not at all: the stall thread ends on the stop stage's stop_event alone.
_START_ALLOWLIST = {"stall_thread": "the stop stage only (a daemon that ends on stop_event)"}
# Parts whose starts are not setup's, by function: they run after handoff, inside the narrator loop.
_RUN_TIME_PARTS = {
    "_hard_abort": "the stall detector's D12 forced-exit backstop (sim.hard_abort): started by the narrator loop after "
    "handoff, and meant to outlive the run (it ends the process)",
}


def _every_part() -> list[tuple[str, ast.FunctionDef]]:
    """Every ``_orchestrator_source.PARTS`` function: wherever the run's code lives, whether or not it takes
    ``setup_abort`` (delta round 1, D2: a builder that forgot the keyword must still be scanned)."""
    from tests.unit._orchestrator_source import PARTS, SIMULATION

    return [(name, _function(SIMULATION / file, name)) for file, name in PARTS]


def test_every_start_is_armed() -> None:
    """A8-S4 / D1-W7: each ``<name>.start(...)`` in ANY of the run's parts (``PARTS``, not only the functions that
    take ``setup_abort``) is armed under that name in the same block: a worker (armed with ``STOP_LLM_WORKER``) before
    its ``start()``, anything else (a thread, the spinner) after it, since a join on an unstarted thread raises. A
    part that starts something but takes no ``setup_abort`` fails: it could not arm it. An armed name is never re-bound
    after its arm. Limits: by name, not type; per function; the threads ``create_full_agent`` and ``MaximAgent`` start
    are out of its reach (the instance and plan-thread steps cover them)."""
    seen_starts: set[str] = set()
    ledger_holders = {name for name, _ in _setup_functions()}
    assert set(_RUN_TIME_PARTS) <= {name for name, _ in _every_part()}, "a _RUN_TIME_PARTS entry names no part"
    for name, fn in _every_part():
        if name in _RUN_TIME_PARTS:
            continue
        inner = _nested_defs(fn)
        blocks = [
            body
            for n in ast.walk(fn)
            if id(n) not in inner or n is fn
            for body in (getattr(n, f, None) for f in ("body", "orelse", "finalbody"))
            if isinstance(body, list)
        ]
        for body in blocks:
            for i, stmt in enumerate(body):
                call = stmt.value if isinstance(stmt, ast.Expr) else None
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "start"
                    and not _is_ledger_call(call, "start")
                ):
                    continue
                receiver = ast.unparse(call.func.value)
                seen_starts.add(receiver)
                if receiver in _START_ALLOWLIST:
                    continue
                assert name in ledger_holders, f"{name} starts {receiver} but takes no setup_abort to arm it"
                armed = [
                    (j, arm[0])
                    for j, other in enumerate(body)
                    for arm in [_arm_of(other.value) if isinstance(other, ast.Expr) else None]
                    if arm is not None and arm[1] and arm[1][0] == receiver
                ]
                assert armed, f"{name}: {receiver}.start() is never armed in its block"
                for j, step in armed:
                    if step == td.STOP_LLM_WORKER:
                        assert j < i, f"{name}: the worker {receiver} is armed after its start()"
                    else:
                        assert j > i, f"{name}: {receiver} is armed before its start() (a join would raise)"
        arm_lines = {tuple(res): line for _, res, line in _arms(fn) if res}
        # A builder handed the ledger arms what it returns (``_build_aut_default_network`` arms the AUT DN): the name
        # its result is bound to counts as armed at the call, so a later re-bind in the run is caught too (#1866 PR 3,
        # delta round 8 NIT).
        for n in ast.walk(fn):
            if (
                isinstance(n, ast.Assign)
                and id(n) not in inner
                and isinstance(n.value, ast.Call)
                and any(k.arg == "setup_abort" for k in n.value.keywords)
            ):
                for target in n.targets:
                    arm_lines.setdefault((ast.unparse(target),), n.lineno)
        for res, line in arm_lines.items():
            names = {r for r in res if r.isidentifier()}
            rebinds = [
                n.lineno
                for n in ast.walk(fn)
                if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))
                and id(n) not in inner
                and n.lineno > line
                and names & {ast.unparse(t) for t in (n.targets if isinstance(n, ast.Assign) else [n.target])}
            ]
            assert rebinds == [], f"{name}: {res} is re-bound after its arm (line {line}): {rebinds}"
    assert {
        "aut_llm_worker",
        "orch_llm_worker",
        "stdin_thread",
        "stall_thread",
        "bridge._spinner",
    } <= seen_starts, sorted(seen_starts)
    # The registry writers never start bare: each through its ledger call, exactly once across the run's parts.
    assert not {"aut_thread", "_dm_thread"} & seen_starts, sorted(seen_starts)
    writer_starts = sorted(
        n.func.attr  # type: ignore[attr-defined]
        for _, fn in _every_part()
        for n in ast.walk(fn)
        if _is_ledger_call(n, "start_aut_thread") or _is_ledger_call(n, "start_dm_thread")
    )
    assert writer_starts == ["start_aut_thread", "start_dm_thread"]


def test_every_step_is_armed_and_each_resource_under_its_own_key() -> None:
    """The drift test's arms half (W8-N7): every step in ``ABORT_ORDER`` is armed at least once by the run or a
    builder, and each resource is armed under one step only. Two steps hold two resources each, the AUT's first."""
    arms = [arm for _, fn in _setup_functions() for arm in _arms(fn)]
    assert {step for step, _, _ in arms} == set(sim_abort.ABORT_ORDER)
    keyed = [(step, tuple(res)) for step, res, _ in arms]
    assert len(set(keyed)) == len(keyed), "a resource is armed twice under one step"
    # Each resource under one step: the first argument, except the adopted agent, the gate the lease and DN steps
    # share (``_adopted`` in the run; ``adopted`` in ``_build_aut_default_network``, which the run hands it to).
    gate = {"_adopted", "adopted"}
    first = [res[0] for _, res, _ in arms if res and res[0] not in gate]
    assert len(set(first)) == len(first), f"a resource is armed under two steps: {sorted(first)}"
    gated = sorted(step for step, res, _ in arms if res and res[0] in gate)
    assert gated == sorted([td.RESTORE_ADOPTED_LEASE, td.UNSUBSCRIBE_DN_PAIN_BRIDGE])
    by_step: dict[str, list[str]] = {}
    for step, res, _ in sorted(arms, key=lambda a: a[2]):
        if res:
            by_step.setdefault(step, []).append(res[0])
    assert by_step[td.STOP_LLM_WORKER] == ["aut_llm_worker", "orch_llm_worker"]
    assert by_step[td.STOP_PLAN_THREADS] == ["aut_agent", "orch_agent"]
    assert by_step[td.RESTORE_ADOPTED_LEASE] == ["_adopted"]
    assert by_step[td.SHUT_DOWN_AUT_INSTANCE] == ["_aut_instance"]
    no_resource = {step for step, res, _ in arms if not res}
    assert no_resource == {td.RESET_LLM_CANCELLATION, td.STOP_SIM_LOGGING}
    stops = [n for _, fn in _setup_functions() for n in ast.walk(fn) if _is_ledger_call(n, "arm_stop")]
    assert [ast.unparse(a) for a in stops[0].args] == ["stop_event", "bridge", "orchestrator_source"]  # type: ignore[attr-defined]
    assert len(stops) == 1


def test_the_aut_instance_is_armed_only_on_the_throwaway_branch() -> None:
    """Never for an adopted agent (D2-E1): its owner shuts it down. The branch lives wherever the run's setup does (the
    build_aut slice moved it to ``_build_aut_agent``), so every function in the census is searched."""
    for n in (m for _, fn in _setup_functions() for m in ast.walk(fn)):
        if isinstance(n, ast.If) and ast.unparse(n.test) == "_adopted is not None":
            in_adopted = [m for s in n.body for m in ast.walk(s) if _is_ledger_call(m, "arm")]
            in_throwaway = [m for s in n.orelse for m in ast.walk(s) if _is_ledger_call(m, "arm")]
            if any(ast.unparse(m.args[0]) == "SHUT_DOWN_AUT_INSTANCE" for m in in_throwaway):  # type: ignore[attr-defined]
                assert not any(ast.unparse(m.args[0]) == "SHUT_DOWN_AUT_INSTANCE" for m in in_adopted)  # type: ignore[attr-defined]
                return
    raise AssertionError("SHUT_DOWN_AUT_INSTANCE is not armed inside the throwaway branch of `if _adopted is not None`")


def test_the_run_is_guarded_so_the_runtime_backstop_covers_it() -> None:
    """The runtime backstop (a return before ``handoff()`` releases, then raises ``SetupAbortNotHandedOff``) is the
    decorator's (``test_a_return_before_handoff_releases_then_raises_the_backstop``); the run is wrapped by it, and the
    wrap keeps the signature ``NEW_RUN_CARRIES`` is checked against (W8-N6)."""
    from maxim.simulation import orchestrator as orch

    run = orch.start_simulation_mode
    assert run.__code__ is sim_abort.setup_abort_guarded(lambda: None).__code__
    assert inspect.signature(run) == inspect.signature(run.__wrapped__)  # type: ignore[attr-defined]
    assert run.__name__ == "start_simulation_mode"
