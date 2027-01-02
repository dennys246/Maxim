"""#1944 PR B2: the run-evidence stamp's accounting and sealing.

Design: docs/plans/run_evidence_stamps_approach.md (Design items 1, 2, 4, 6; Round-2 folds item 1; Round-3 folds item 1;
Round-4 folds item 2; the B2 build audit). What is pinned here:

- every dispatch is classified once, where it is counted: bound (its request names an ``InputSource``), derived (inside
  ``derived_scope``) or unmarked, and the default is the fail-closed class;
- a router seals: it waits for its pending dispatches, then refuses every later one, uncounted;
- the record seals only when every check holds, and otherwise stamps every count ``None``;
- every percept source a run builds declares its loop, and forgetting the slot is a ``TypeError``;
- the derived sites and the sim-path backend bypasses are pinned censuses;
- a composed run on real routers seals, with its accounting closed.
"""

from __future__ import annotations

import ast
import dataclasses
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.models.language import call_accounting
from maxim.simulation import run_evidence as rev
from maxim.utils.input_source import InputSource, derived_scope

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "maxim"


# ── Origin classification (design item 1, build audit items 3 and 4) ─────────────────────────────────────────────


def test_a_request_naming_an_input_source_is_bound() -> None:
    for source in InputSource:
        assert call_accounting.classify_origin({"origin": source}) == "bound:" + source.value


def test_a_derived_scope_marks_derived_and_a_bound_origin_wins_over_it() -> None:
    with derived_scope():
        assert call_accounting.classify_origin(None) == "derived"
        assert call_accounting.classify_origin({"origin": InputSource.SIM}) == "bound:sim"
    assert call_accounting.classify_origin(None) == "unmarked"


def test_anything_else_is_unmarked() -> None:
    for ctx in (None, {}, {"origin": None}, {"origin": "sim"}, {"agent": "x"}):
        assert call_accounting.classify_origin(ctx) == "unmarked"


# ── The router seal (round-2 item 1, round-3 item 1, round-4 item 2) ────────────────────────────────────────────


class _Backend:
    requires_prompt_formatting = False

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.gate = gate
        self.entered = threading.Event()
        self.calls = 0

    def complete_with_usage(self, **kwargs: Any) -> Any:
        from maxim.models.language.types import LLMResponse

        self.calls += 1
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10)
        return LLMResponse(content='{"ok": 1}', input_tokens=3, output_tokens=2, model="fake-model", provider="p")


def _router(backend: _Backend) -> Any:
    from maxim.models.language.config import LLMConfig
    from maxim.models.language.router import LLMRouter

    cfg = dataclasses.replace(
        LLMConfig(),
        enabled=True,
        providers={
            "fake-peer": {
                "type": "maxim_peer",
                "base_url": "http://127.0.0.1:9999/v1",
                "api_key_env": "FAKE_KEY",
                "model": "fake-model",
                "allow_local_endpoints": True,
                "pricing_required": False,
            }
        },
    )
    router = LLMRouter(cfg)
    router._backends["fake-peer"] = backend
    return router


def _send(router: Any, request_context: dict[str, Any] | None = None) -> tuple[str, Any]:
    result: tuple[str, Any] = router._complete_text(
        "", "hi", temperature=0.1, max_tokens=5, request_context=request_context
    )
    return result


def _origins(serial: int) -> dict[str, int]:
    return dict(call_accounting.snapshot()[serial]["origins"])


def test_an_origin_count_that_falls_between_snapshots_is_a_delta_problem() -> None:
    serial = call_accounting.register_router()
    call_accounting.record_start(serial, None, "derived")
    call_accounting.record_outcome(serial, "exhausted", None, None)
    start = call_accounting.snapshot()
    end = call_accounting.snapshot()
    end[serial]["origins"] = {"derived": 0}  # an end that reads lower than the start: never real, always refused
    _window, problems = call_accounting.delta(start, end)
    assert f"router {serial}: an origin count fell between snapshots" in problems


def test_the_router_counts_each_dispatch_in_its_origin_class() -> None:
    router = _router(_Backend())
    _send(router, {"origin": InputSource.SIM})
    with derived_scope():
        _send(router)
    _send(router)
    assert _origins(router.call_serial) == {"bound:sim": 1, "derived": 1, "unmarked": 1}
    assert call_accounting.snapshot()[router.call_serial]["counts"]["started"] == 3


def test_a_sealed_router_refuses_every_dispatch_uncounted() -> None:
    backend = _Backend()
    router = _router(backend)
    assert router.seal(1.0) is True and router.closed
    assert _send(router, {"origin": InputSource.SIM}) == ("", None)
    assert backend.calls == 0
    assert call_accounting.snapshot()[router.call_serial]["counts"]["started"] == 0


def test_a_sealed_router_refuses_at_entry_without_waiting_on_the_inference_lock() -> None:
    """The entry check, not only the re-check under the lock: a call on a sealed router returns at once even while
    another dispatch holds ``_inference_lock``, and is never counted pending."""
    router = _router(_Backend())
    router.seal(1.0)
    router._inference_lock.acquire()
    try:
        result: list[Any] = []
        sender = threading.Thread(target=lambda: result.append(_send(router)), daemon=True)
        sender.start()
        sender.join(2.0)
        assert result == [("", None)] and router._pending_dispatches == 0
    finally:
        router._inference_lock.release()


def test_the_seal_waits_for_a_pending_dispatch_and_reports_one_still_running() -> None:
    gate = threading.Event()
    backend = _Backend(gate)
    router = _router(backend)
    sender = threading.Thread(target=_send, args=(router,), daemon=True)
    sender.start()
    assert backend.entered.wait(5)
    assert router.seal(0.2) is False  # the dispatch is still pending: closed, but not idle in time
    assert router.closed
    gate.set()
    sender.join(5)
    assert router._pending_dispatches == 0


def test_a_seal_started_mid_dispatch_returns_idle_once_it_finishes() -> None:
    gate = threading.Event()
    backend = _Backend(gate)
    router = _router(backend)
    sender = threading.Thread(target=_send, args=(router,), daemon=True)
    sender.start()
    assert backend.entered.wait(5)
    result: list[bool] = []
    sealer = threading.Thread(target=lambda: result.append(router.seal(10.0)), daemon=True)
    sealer.start()
    sealer.join(0.3)
    assert sealer.is_alive()  # waiting on the Condition for the pending dispatch
    gate.set()
    sealer.join(5)
    sender.join(5)
    assert result == [True] and router.closed


def test_a_call_queued_on_the_inference_lock_when_the_router_seals_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-3 item 1: a dispatch that entered before the seal but waits on ``_inference_lock`` re-checks closed once it
    holds the lock, so a seal that timed out on it still lets nothing be sent after."""
    backend = _Backend()
    router = _router(backend)
    router._inference_lock.acquire()
    try:
        sender = threading.Thread(target=_send, args=(router,), daemon=True)
        sender.start()
        for _ in range(100):
            if router._pending_dispatches:
                break
            threading.Event().wait(0.01)
        assert router._pending_dispatches == 1
        assert router.seal(0.05) is False
    finally:
        router._inference_lock.release()
    sender.join(5)
    assert backend.calls == 0
    assert call_accounting.snapshot()[router.call_serial]["counts"]["started"] == 0


@pytest.mark.parametrize("fails", ["thread_start", "cancel_setup"])
def test_a_helper_thread_that_never_starts_leaves_no_pending_dispatch(
    monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    """Every step between the enter and the helper's own finally is covered: a raise there exits the dispatch, so
    the seal never waits on one that does not exist."""
    import maxim.utils.cancellation as cancellation

    router = _router(_Backend())

    def _refuse(*_args: Any) -> None:
        raise RuntimeError("can't start new thread")

    if fails == "thread_start":
        monkeypatch.setattr(threading.Thread, "start", _refuse)
    else:
        monkeypatch.setattr(cancellation, "current_cancel_event", _refuse)
    with pytest.raises(RuntimeError):
        _send(router)
    assert router._pending_dispatches == 0


# ── The record's seal ───────────────────────────────────────────────────────────────────────────────────────────


class _SealableRouter:
    """A router the record can bind and seal: a registered serial, and a seal that answers ``idle``."""

    def __init__(self, *, idle: bool = True) -> None:
        self.call_serial = call_accounting.register_router()
        self.idle = idle
        self.sealed_with: float | None = None

    def seal(self, timeout: float) -> bool:
        self.sealed_with = timeout
        return self.idle

    def dispatch(self, origin_class: str, *, finish: bool = True) -> None:
        call_accounting.record_start(self.call_serial, None, origin_class)
        if finish:
            call_accounting.record_outcome(self.call_serial, "exhausted", None, None)


@pytest.fixture
def record() -> Any:
    token = rev.begin(harness_run=False)
    yield rev.lookup(token)
    rev.release(token)


def _seal(record: Any, *, finish_reason: str = "completed", writers_alive: bool = False) -> dict[str, Any]:
    record.seal(finish_reason=finish_reason, writers_alive=writers_alive, state_owed=False, timeout_s=1.0)
    stamp: dict[str, Any] = record.stamp()
    return stamp


def test_a_clean_run_seals_with_closed_accounting(record: Any) -> None:
    router = _SealableRouter()
    record.bind_routers(llm=router, aut=router)  # the AUT shares the narrator's router: one serial
    for cls in ("bound:sim", "bound:sim", "bound:operator", "derived", "derived"):
        router.dispatch(cls)
    stamp = _seal(record)
    assert stamp["sealed"] is True and stamp["diagnostics"]["seal_problems"] == []
    assert (stamp["sent_calls"], stamp["bound_sends"], stamp["derived_calls"], stamp["unverified_requests"]) == (
        5,
        3,
        2,
        0,
    )
    assert router.sealed_with is not None


def test_voice_unknown_and_unmarked_dispatches_count_as_unverified(record: Any) -> None:
    router = _SealableRouter()
    record.bind_routers(llm=router)
    for cls in ("bound:voice", "bound:unknown", "unmarked", "bound:sim"):
        router.dispatch(cls)
    stamp = _seal(record)
    assert stamp["sealed"] is True
    assert (stamp["bound_sends"], stamp["unverified_requests"]) == (3, 3)


@pytest.mark.parametrize(
    "spoil",
    [
        "foreign_router",
        "unbalanced",
        "router_busy",
        "not_sealable",
        "overlapped",
        "finish_not_citable",
        "writers_alive",
        "no_router",
    ],
)
def test_any_failed_check_unseals_and_stamps_every_count_none(record: Any, spoil: str) -> None:
    router = _SealableRouter(idle=spoil != "router_busy")
    if spoil != "no_router":
        record.bind_routers(llm=router if spoil != "not_sealable" else _Unsealable(router.call_serial))
    router.dispatch("bound:sim")
    if spoil == "foreign_router":
        _SealableRouter().dispatch("bound:sim")  # a router outside the run dispatched in its window
    if spoil == "unbalanced":
        router.dispatch("bound:sim", finish=False)
    other = rev.begin(harness_run=False) if spoil == "overlapped" else None
    try:
        stamp = _seal(
            record,
            finish_reason="planning_failed" if spoil == "finish_not_citable" else "completed",
            writers_alive=spoil == "writers_alive",
        )
    finally:
        rev.release(other)
    assert stamp["sealed"] is False
    assert all(stamp[k] is None for k in ("sent_calls", "bound_sends", "derived_calls", "unverified_requests"))
    expected = {
        "foreign_router": "not this run's, dispatched",
        "unbalanced": "the llm router: 2 started",
        "router_busy": "the llm router still had a dispatch pending at the seal",
        "not_sealable": "the llm router cannot be sealed",
        "overlapped": "another run overlapped this one in this process",
        "finish_not_citable": "finish 'planning_failed' is not citable",
        "writers_alive": "is still alive",
        "no_router": "no run router was bound",
    }[spoil]
    assert any(expected in p for p in stamp["diagnostics"]["seal_problems"]), stamp["diagnostics"]["seal_problems"]


def test_seal_problems_name_a_router_by_its_role_never_its_serial(record: Any) -> None:
    """A serial counts every router the process built, so a message carrying one would differ by test order (and
    break the golden across processes)."""
    unsealable = _Unsealable(_SealableRouter().call_serial)
    record.bind_routers(llm=unsealable, aut=unsealable)
    stamp = _seal(record)
    assert "the llm/aut router cannot be sealed" in stamp["diagnostics"]["seal_problems"]
    assert not any(str(unsealable.call_serial) in p for p in stamp["diagnostics"]["seal_problems"])


@pytest.mark.parametrize("when", ["at_start", "at_seal"])
def test_audio_orient_forces_clean_sim_false(monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    """Owner rule D2 (12-11): a run with audio orient on is never clean, whatever its loops recorded, and whether
    the env var was on when the run began or only when it sealed."""
    if when == "at_start":
        monkeypatch.setenv("MAXIM_SIM_AUDIO_ORIENT", "1")
    token = rev.begin(harness_run=False)
    try:
        record = rev.lookup(token)
        router = _SealableRouter()
        record.bind_routers(llm=router)
        record.declare("aut").record(True, source=SimpleNamespace(clean_sim=True), executor=None)
        router.dispatch("bound:sim")
        if when == "at_seal":
            monkeypatch.setenv("MAXIM_SIM_AUDIO_ORIENT", "1")
        stamp = _seal(record)
    finally:
        rev.release(token)
    assert stamp["loops"] == {"aut": True} and stamp["clean_sim"] is False
    assert stamp["sealed"] is True  # sealing is about the accounting, not about cleanliness


@pytest.mark.parametrize("source", list(InputSource))
def test_every_input_source_is_pinned_verified_or_unverified(record: Any, source: InputSource) -> None:
    """The split is an allow-list of verified origins: a new InputSource member counts as unverified until it is
    added to ``_VERIFIED_BOUND`` (and to this pin)."""
    verified = {InputSource.SIM, InputSource.OPERATOR, InputSource.LOOP, InputSource.SELF}
    assert rev._VERIFIED_BOUND == verified
    router = _SealableRouter()
    record.bind_routers(llm=router)
    router.dispatch(f"bound:{source.value}")
    stamp = _seal(record)
    assert stamp["sealed"] is True and stamp["unverified_requests"] == (0 if source in verified else 1)


def test_a_bound_class_naming_no_known_source_is_unverified(record: Any) -> None:
    router = _SealableRouter()
    record.bind_routers(llm=router)
    router.dispatch("bound:peer")
    assert _seal(record)["unverified_requests"] == 1


def _seal_run(monkeypatch: pytest.MonkeyPatch, token: int, *, stop: Any = None) -> tuple[dict[str, Any], list[Any]]:
    """``sim_teardown.seal_run`` on a bare tail for ``token``'s record; returns the stamp and the saves it made."""
    from maxim.simulation import report as report_mod
    from maxim.simulation import sim_teardown

    saves: list[Any] = []
    monkeypatch.setattr(sim_teardown, "current_stop", lambda: stop)

    def _save(report: Any, base_dir: Any, *, before_write: Any = None) -> None:
        if before_write is not None:  # the end digest and the re-stamp, between the telemetry and report.json (B5)
            before_write()
        saves.append(base_dir)

    monkeypatch.setattr(report_mod, "save_report", _save)
    tail = SimpleNamespace(
        stop=None,
        start_provenance={report_mod.RUN_EVIDENCE_TOKEN_KEY: token},
        writers=None,
        aut_thread=None,
        dm_thread=None,
        aut_memory_hub=None,
        aut_imagination_trigger=None,
        bridge=None,
        adopted=None,
        session_id="s1",
    )
    report = SimpleNamespace(provenance={}, session_id="S")
    sim_teardown.seal_run(tail, report, "dir", "completed")
    return rev.stamp_for(token), saves


def test_seal_run_seals_and_re_saves_the_report(monkeypatch: pytest.MonkeyPatch, record: Any) -> None:
    record.bind_routers(llm=_SealableRouter())
    token = next(t for t, r in rev._RECORDS.items() if r is record)
    stamp, saves = _seal_run(monkeypatch, token)
    assert stamp["sealed"] is True and saves == ["dir"]


def test_a_stop_seen_at_the_seal_step_leaves_the_run_unsealed(monkeypatch: pytest.MonkeyPatch, record: Any) -> None:
    """A stop that lands after the report save (so the stopped paths were not taken) still skips the seal."""
    record.bind_routers(llm=_SealableRouter())
    token = next(t for t, r in rev._RECORDS.items() if r is record)
    stamp, saves = _seal_run(monkeypatch, token, stop=SimpleNamespace(reason="test"))
    assert stamp["sealed"] is None and saves == []


def test_a_seal_that_raises_is_logged_and_leaves_the_run_unsealed(
    monkeypatch: pytest.MonkeyPatch, record: Any, caplog: pytest.LogCaptureFixture
) -> None:
    def _boom(**_kwargs: Any) -> None:
        raise RuntimeError("seal failed")

    monkeypatch.setattr(record, "seal", _boom)
    token = next(t for t, r in rev._RECORDS.items() if r is record)
    stamp, saves = _seal_run(monkeypatch, token)
    assert stamp["sealed"] is None and saves == []
    assert "seal_run" in caplog.text


def test_a_new_record_live_beside_another_marks_both_overlapped() -> None:
    first = rev.begin(harness_run=False)
    second = rev.begin(harness_run=False)
    try:
        assert rev.lookup(first)._overlapped and rev.lookup(second)._overlapped
    finally:
        rev.release(first)
        rev.release(second)


def test_a_lost_seal_closes_the_routers_without_waiting(record: Any) -> None:
    """A run already unsealed before the wait (here a writer still alive) closes its routers with no wait: teardown
    never spends the idle timeout on a seal that is lost anyway (review round 1, Executor 3)."""
    router = _SealableRouter(idle=False)
    record.bind_routers(llm=router)
    record.seal(finish_reason="completed", writers_alive=True, state_owed=False, timeout_s=30.0)
    assert router.sealed_with == 0.0


def test_bind_routers_skips_none_and_a_router_without_a_serial(record: Any) -> None:
    router = _SealableRouter()
    record.bind_routers(llm=router, aut=None, other=SimpleNamespace())
    assert record._router_names == {router.call_serial: "llm"}


def test_seal_run_without_a_record_keeps_the_empty_stamp(monkeypatch: pytest.MonkeyPatch) -> None:
    stamp, saves = _seal_run(monkeypatch, 10**9)  # a token no run began
    assert stamp == rev.empty_stamp() and saves == []


class _Unsealable:
    def __init__(self, serial: int) -> None:
        self.call_serial = serial


def test_a_second_seal_is_ignored(record: Any) -> None:
    router = _SealableRouter()
    record.bind_routers(llm=router)
    first = _seal(record)
    router.dispatch("unmarked")
    assert _seal(record) == first


def test_before_the_seal_every_sealed_key_is_none(record: Any) -> None:
    record.bind_routers(llm=_SealableRouter())
    stamp = record.stamp()
    for key in ("sealed", "clean_sim", "loops", "sent_calls", "bound_sends", "derived_calls", "unverified_requests"):
        assert stamp[key] is None, key


# ── Loop slots (design item 4) ──────────────────────────────────────────────────────────────────────────────────


class _Source:
    clean_sim = True


def test_a_declared_loop_that_never_records_leaves_clean_sim_none(record: Any) -> None:
    record.bind_routers(llm=_SealableRouter())
    record.declare("narrator").record(True, source=_Source(), executor=None)
    record.declare("aut")
    stamp = _seal(record)
    assert stamp["loops"] == {"aut": None, "narrator": True}
    assert stamp["clean_sim"] is None


def test_clean_sim_is_the_and_of_every_loop_re_read_at_the_seal(record: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime import loop_setup

    record.bind_routers(llm=_SealableRouter())
    narrator, aut = record.declare("narrator"), record.declare("aut")
    narrator.record(True, source=_Source(), executor=None)
    aut.record(True, source=_Source(), executor="robot")
    monkeypatch.setattr(loop_setup, "hardware_attached", lambda executor: executor == "robot")
    stamp = _seal(record)
    assert stamp["loops"] == {"aut": False, "narrator": True}  # a device attached by the seal unseals the claim
    assert stamp["clean_sim"] is False


def test_a_loop_set_up_twice_is_clean_only_if_both_setups_were() -> None:
    slot = rev.LoopSlot("aut")
    slot.record(True, source=_Source(), executor=None)
    slot.record(False, source=_Source(), executor=None)
    assert slot.sealed_value() is False


def test_a_loop_is_declared_once_and_sub_sims_are_numbered(record: Any) -> None:
    record.declare("aut")
    with pytest.raises(ValueError):
        record.declare("aut")
    assert [record.declare_next("sub_aut").name for _ in range(2)] == ["sub_aut:1", "sub_aut:2"]


def test_the_sim_adapter_records_the_loops_clean_sim_value_into_its_slot() -> None:
    from maxim.runtime.loop_setup import _build_sim_adapter
    from maxim.simulation.conversational_source import ConversationalSource

    source = ConversationalSource()
    source.clean_sim = True
    source.loop_slot = slot = rev.LoopSlot("aut")
    _build_sim_adapter(
        percept_source=source, response_policy=None, action_sink=None, pain_bus=None, sim_adapter=None, executor=None
    )
    assert slot.sealed_value() is True


@pytest.mark.parametrize("bad", [None, object(), "aut"])
def test_a_source_built_without_its_loop_slot_is_a_type_error(bad: Any) -> None:
    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.orchestrator import _narrator_source

    with pytest.raises(TypeError):
        SimulationBridge(approval_exempt=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SimulationBridge(approval_exempt=True, loop_slot=bad)
    with pytest.raises(TypeError):
        _narrator_source()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        _narrator_source(loop_slot=bad)


def test_no_run_evidence_needs_its_reason() -> None:
    for reason in ("", "  ", None):
        with pytest.raises(TypeError):
            rev.NoRunEvidence(reason)  # type: ignore[arg-type]


def test_a_sub_sim_finds_its_runs_record_through_its_router(record: Any) -> None:
    from maxim.simulation.tools import _sub_loop_slot

    router = _SealableRouter()
    assert isinstance(_sub_loop_slot(router), rev.NoRunEvidence)  # no run bound it
    record.bind_routers(llm=router)
    assert _sub_loop_slot(router).name == "sub_aut:1"


def test_release_drops_the_runs_router_entries() -> None:
    from maxim.simulation.tools import _sub_loop_slot

    token = rev.begin(harness_run=False)
    router = _SealableRouter()
    rev.lookup(token).bind_routers(llm=router)
    rev.release(token)
    assert rev.for_router(router) is None
    assert isinstance(_sub_loop_slot(router), rev.NoRunEvidence)


# ── Censuses (build audit items 2 and 5) ────────────────────────────────────────────────────────────────────────


def _called(expr: ast.expr, name: str) -> bool:
    return isinstance(expr, ast.Call) and getattr(expr.func, "id", None) == name


def _derived_shape_problem(node: ast.With) -> str | None:
    """A derived site is exactly ``with derived_scope():`` around ``with role_scope(...):`` around ONE statement
    (lint_request_identity then pins that statement as one router call): a call moved out of the scope, or a second
    call added inside it, breaks the shape (build audit item 14)."""
    if len(node.items) != 1:
        return "derived_scope() shares its with"
    if len(node.body) != 1 or not isinstance(node.body[0], ast.With):
        return "derived_scope()'s body is not one with"
    inner = node.body[0]
    if len(inner.items) != 1 or not _called(inner.items[0].context_expr, "role_scope"):
        return "derived_scope()'s body is not a sole role_scope(...)"
    if len(inner.body) != 1:
        return "the role_scope's body is not one statement"
    return None


def _derived_sites() -> set[tuple[str, str]]:
    """Every ``with ... derived_scope() ...:`` in src, as (file, enclosing function); each must have the derived
    shape (:func:`_derived_shape_problem`)."""
    found: set[tuple[str, str]] = set()
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "derived_scope()" not in text:
            continue
        tree = ast.parse(text)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.With) and any(_called(i.context_expr, "derived_scope") for i in node.items):
                    site = (str(path.relative_to(SRC)), fn.name)
                    problem = _derived_shape_problem(node)
                    assert problem is None, f"{site}: {problem}"
                    found.add(site)
    return found


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("with derived_scope():\n    with role_scope(r):\n        x = llm.generate(p)\n", None),
        ("with role_scope(r), derived_scope():\n    x = llm.generate(p)\n", "derived_scope() shares its with"),
        (
            "with derived_scope():\n    with role_scope(r):\n        pass\n    y = llm.generate(q)\n",
            "derived_scope()'s body is not one with",
        ),
        ("with derived_scope():\n    x = llm.generate(p)\n", "derived_scope()'s body is not one with"),
        (
            "with derived_scope():\n    with role_scope(r):\n        x = llm.generate(p)\n        y = llm.generate(q)\n",
            "the role_scope's body is not one statement",
        ),
    ],
)
def test_the_derived_shape_refuses_a_drifted_site(source: str, problem: str | None) -> None:
    node = ast.parse(source).body[0]
    assert isinstance(node, ast.With)
    assert _derived_shape_problem(node) == problem


def test_the_derived_sites_are_pinned() -> None:
    """D1's derived calls that a sim reaches (build audit item 2). Adding a site is a reviewed diff: its inputs must be
    the run's own text. A model call outside this list and with no bound origin counts as unverified."""
    assert _derived_sites() == {
        ("simulation/narrator.py", "decide"),
        ("simulation/narrator.py", "generate"),
        ("simulation/narrator.py", "generate_single"),
        ("simulation/narrator.py", "generate_scene_manifest"),
        ("simulation/plan_arc_bridge.py", "bridge_and_compress"),
        ("simulation/dm_runtime.py", "_classify_choice"),
        ("agents/fear_agent.py", "_analyze_with_llm"),
        ("simulation/entity_designer.py", "_design_with_llm"),
        ("simulation/report.py", "analyze_simulation"),
    }


def _direct_backend_calls() -> set[tuple[str, str]]:
    """Every ``<x>.complete(``, ``.complete_chat(`` or ``.complete_with_usage(`` call outside ``models/language`` (a backend reached
    without the router's counted dispatch), as (file, enclosing function)."""
    found: set[tuple[str, str]] = set()
    for path in SRC.rglob("*.py"):
        rel = str(path.relative_to(SRC))
        if rel.startswith("models/language/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("complete", "complete_chat", "complete_with_usage")
                    and (node.args or node.keywords)  # a backend call passes its prompt; a trace's complete() does not
                ):
                    found.add((rel, fn.name))
    return found


def test_the_backend_bypasses_are_pinned() -> None:
    """A backend called without the router's counted dispatch is invisible to the stamp (build audit item 5). Outside
    ``models/language`` the only ones are the ``BUILD_OWN`` agents (no sim builds one) and the recovery bench."""
    assert _direct_backend_calls() == {
        ("agents/llm_agent.py", "generate"),
        ("bench/recovery_time.py", "run_recovery_benchmark"),
    }


def test_the_routers_own_bypass_is_the_constant_warm_up_prompt() -> None:
    """``_warm_default_backend`` runs inside the run's window and calls its backend directly; its prompt is a literal,
    so it carries no run text (build audit item 5)."""
    import inspect

    from maxim.models.language.router import LLMRouter

    tree = ast.parse(inspect.getsource(LLMRouter._warm_default_backend).lstrip())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "complete"]
    assert len(calls) == 1
    prompt = {k.arg: k.value for k in calls[0].keywords}["prompt"]
    assert isinstance(prompt, ast.Constant) and prompt.value == "Hello"


# ── Composed: a real run on real routers (the shipped path) ─────────────────────────────────────────────────────


def test_a_composed_run_on_real_routers_seals_with_closed_accounting(tmp_path: Path) -> None:
    """The real ``start_simulation_mode``, each router a real ``LLMRouter`` over a scripted backend: the run seals
    through ``sim_teardown.seal_run``, its counts close, its bound sends are the planning sends and its derived calls
    the narrator's, and its routers refuse anything after."""
    from tests.unit._orch_harness import run_arm

    before = set(rev._RECORDS)
    (tmp_path / "work").mkdir()
    trace = run_arm("identity_narrator", tmp_path / "work", real_routers=True)
    stamp = trace["report"]["provenance"]["run_evidence"]
    assert stamp["sealed"] is True, stamp["diagnostics"]
    classes = stamp["diagnostics"]["origin_classes"]
    assert sum(classes.values()) == stamp["sent_calls"] > 0  # every dispatch in exactly one class
    assert stamp["bound_sends"] == sum(n for k, n in classes.items() if k.startswith("bound:")) > 0
    assert stamp["derived_calls"] == classes.get("derived", 0) > 0
    assert stamp["unverified_requests"] == (
        classes.get("bound:voice", 0) + classes.get("bound:unknown", 0) + classes.get("unmarked", 0)
    )
    # The narrator arm is a clean sim: both loops recorded clean, every planning send bound SIM, nothing unverified.
    assert stamp["loops"] == {"aut": True, "narrator": True} and stamp["clean_sim"] is True
    assert stamp["unverified_requests"] == 0 and set(classes) == {"bound:sim", "derived"}
    assert set(rev._RECORDS) == before
