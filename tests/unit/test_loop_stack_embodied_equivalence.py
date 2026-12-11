"""The embodied (Reachy) runtime's loop site, characterized across its move onto ``bootstrap.run_loop_stack`` (#1840).

``docs/plans/loop_stack_builder.md``: a migration changes nothing the loop receives. The robot's loop call was the
``_worker`` closure inside ``AgenticRuntimeMixin._start_agentic_runtime`` (774 lines, no seam to drive without a
robot), so it moved, with its ``self`` reads and its worker stop, into ``_run_embodied_agentic_loop`` (rule T), and
these tests drive that method with ``agent_loop.run_agentic_loop`` replaced by a recorder. ``_EMBODIED_STATES`` is the
keyword set the pre-migration call passed, read from it. Driving the method cannot see a swapped argument at the
``_start_agentic_runtime`` hop, so ``test_start_hands_the_loop_thread_its_own_components`` pins that hop's
keyword-to-variable map from the source.

The comparison is on VALUES (``_assert_rest_is_default``, shared with the api/cli file): every loop argument outside
the site's set must be the loop's own default, so the move cannot add a subsystem. #1858 PR B adds the stack's pain
bus, enrichment pipeline and thought gate to that set (the #1851 gap, owner 2026-12-05); with the robot broken, these
pins are the only evidence for that wiring.
"""

from __future__ import annotations

import ast
import inspect
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.unit.test_loop_stack_api_cli_equivalence import _assert_rest_is_default, _recorder

# The keywords the robot's loop call passed before the migration (agentic_runtime.py, the pre-#1840 ``_worker``).
_EMBODIED_STATES = {
    "agent",
    "environment",
    "state",
    "memory",
    "decision_engine",
    "executor",
    "autonomy_controller",
    "llm_worker",
    "default_network",
    "hippocampus",
    "memory_hub",
    "evaluators",
    "max_steps",
    "run_id",
    "stop_event",
    "on_step",
    "idle_sleep_s",
    "target_hz",
    "protocol_registry",
    "sim_adapter",
    "aut_mode",
    # #1858 PR B: the stack's three, wired (each None only with the stack)
    "pain_bus",
    "bio_enrichment_pipeline",
    "thought_gate",
}


class _Agent:
    def __init__(self, hub: Any = None) -> None:
        self.memory_hub = hub


class _Runtime:
    """The ``self`` the method reads: the runtime's logger, protocol registry, DoA adapter and capabilities."""

    def __init__(self, *, capabilities: Any = None, doa: Any = None, robot_config: Any = None) -> None:
        self.log = logging.getLogger("test.embodied_runtime")
        self._protocol_registry = object()
        if doa is not None:
            self._doa_sim_adapter = doa
        if capabilities is not None:
            self._capabilities = capabilities
        if robot_config is not None:
            self._resolved_robot_config = robot_config


_NO_BIO = object()


def _stack(hub: Any) -> Any:
    """The robot's BioStack around ``hub`` (#1858: run_loop_stack checks the hub and hippocampus are the stack's)."""
    return SimpleNamespace(
        hippocampus=hub.hippocampus,
        memory_hub=hub,
        pain_bus=object(),
        bio_enrichment_pipeline=object(),
        thought_gate=object(),
        default_network=None,
    )


def _worker(*, coach: Any = None, embodied: bool = False) -> Any:
    return SimpleNamespace(acting_coach=coach, is_embodied=embodied, stop=MagicMock(name="stop"))


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    loop: Any,
    runtime: Any = None,
    llm_worker: Any = None,
    executor: Any = None,
    hub: Any = None,
    agent: Any = None,
    bio: Any = _NO_BIO,
    default_network: Any = _NO_BIO,
) -> tuple[Any, dict[str, Any], list[tuple[Any, ...]]]:
    from maxim.embodied_runtime import agentic_runtime
    from maxim.embodied_runtime.agentic_runtime import AgenticRuntimeMixin
    from maxim.runtime import agent_loop

    monkeypatch.setattr(agent_loop, "run_agentic_loop", loop)
    warned: list[tuple[Any, ...]] = []
    monkeypatch.setattr(agentic_runtime, "warn", lambda msg, *a, **_k: warned.append((msg, *a)))
    rt = runtime or _Runtime()
    if bio is _NO_BIO:  # the bootstrap's stack: the hub's, or none when its build failed (no hub)
        bio = _stack(hub) if hub is not None else None
    if default_network is _NO_BIO:  # a DN on the stack's bus (R1), as _build_robot_default_network builds it
        default_network = SimpleNamespace(pain_bus=bio.pain_bus if bio is not None else None)
    kw = {
        "agent": agent if agent is not None else _Agent(hub),
        "environment": object(),
        "state": SimpleNamespace(data={}),
        "memory": object(),
        "decision_engine": object(),
        "executor": executor if executor is not None else SimpleNamespace(),
        "autonomy_controller": object(),
        "llm_worker": llm_worker,
        "bio": bio,
        "default_network": default_network,
        "memory_hub": hub,
        "evaluators": [object()],
        "run_id": "2026-11-28_120000",
        "stop_event": threading.Event(),
        "on_step": lambda ctx: None,
        "aut_mode": "llm-primary",
    }
    AgenticRuntimeMixin._run_embodied_agentic_loop(rt, **kw)
    return rt, kw, warned


def test_the_robot_states_its_old_arguments_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = SimpleNamespace(hippocampus=object())
    caps = SimpleNamespace(has_motor=True)
    doa = object()
    calls, loop = _recorder()
    worker = _worker()
    rt, kw, warned = _run(
        monkeypatch, loop=loop, runtime=_Runtime(capabilities=caps, doa=doa), llm_worker=worker, hub=hub
    )
    [got] = calls
    assert not warned
    for name in ("agent", "environment", "state", "memory", "decision_engine", "executor"):
        assert got[name] is kw[name], name
    for name in ("autonomy_controller", "llm_worker", "default_network", "memory_hub", "evaluators", "stop_event"):
        assert got[name] is kw[name], name
    assert got["on_step"] is kw["on_step"]
    assert got["hippocampus"] is hub.hippocampus
    for name in ("pain_bus", "bio_enrichment_pipeline", "thought_gate"):  # #1858 PR B: the stack's own, by identity
        assert got[name] is getattr(kw["bio"], name), name
    assert got["run_id"] == "2026-11-28_120000"
    assert got["max_steps"] == 0
    assert got["idle_sleep_s"] == 0.1
    assert got["target_hz"] == 30.0  # _compute_target_hz: a motor
    assert got["protocol_registry"] is rt._protocol_registry
    assert got["sim_adapter"] is doa
    assert got["aut_mode"] == "llm-primary"
    _assert_rest_is_default(got, _EMBODIED_STATES)
    worker.stop.assert_called_once_with()
    # #1858: the stack built, so the only absence is the trigger, a stated omission
    assert kw["state"].data["maxim_runtime"]["loop_components_absent"] == []
    assert kw["state"].data["maxim_runtime"]["loop_components_omitted"] == ["imagination_trigger"]


def test_a_failed_bio_stack_is_recorded_absent_not_a_dead_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1858 R4: the bootstrap's ``build_bio_stack`` failed (warned there), so no stack, hub or hippocampus: the loop
    still runs and the run state records what it ran without (the DN, here also failed)."""
    calls, loop = _recorder()
    _, kw, warned = _run(monkeypatch, loop=loop, llm_worker=None, bio=None, default_network=None)
    assert len(calls) == 1 and not warned
    assert kw["state"].data["maxim_runtime"]["loop_components_absent"] == [
        "bio_enrichment_pipeline",
        "default_network",
        "hippocampus",
        "memory_hub",
        "pain_bus",
        "thought_gate",
    ]


def test_a_dn_on_a_bus_other_than_the_stacks_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1858 R1: a DefaultNetwork built with no bus makes its own, learner-less one; the loop refuses it."""
    calls, loop = _recorder()
    hub = SimpleNamespace(hippocampus=object())
    _, _, warned = _run(
        monkeypatch, loop=loop, hub=hub, agent=_Agent(hub), default_network=SimpleNamespace(pain_bus=object())
    )
    assert calls == []
    [(_msg, err)] = warned
    assert "pain bus is not the bio stack's" in str(err)


def test_without_capabilities_a_doa_adapter_or_a_hub_the_robot_states_the_old_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, loop = _recorder()
    _run(monkeypatch, loop=loop, llm_worker=None)
    [got] = calls
    assert got["target_hz"] == 10.0
    assert got["sim_adapter"] is None
    assert got["hippocampus"] is None and got["memory_hub"] is None
    _assert_rest_is_default(got, _EMBODIED_STATES)


def test_a_body_through_the_fear_gate_states_embodied_and_matches_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """The live executor is a ``FearGatedExecutor``; it forwards ``.embodiment``, so the statement sees the body."""
    from maxim.runtime.fear_gate import FearGatedExecutor

    executor = FearGatedExecutor(SimpleNamespace(embodiment=object()), MagicMock(name="fear"))
    calls, loop = _recorder()
    _, _, warned = _run(monkeypatch, loop=loop, llm_worker=_worker(embodied=True), executor=executor)
    assert len(calls) == 1 and not warned


def test_a_worker_marked_embodied_without_a_body_is_refused_and_still_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, loop = _recorder()
    worker = _worker(embodied=True)
    _, _, warned = _run(monkeypatch, loop=loop, llm_worker=worker, executor=SimpleNamespace(embodiment=None))
    assert calls == []
    [(msg, err)] = warned
    assert msg == "Agentic runtime loop failed: %s" and "is_embodied=False" in str(err)
    worker.stop.assert_called_once_with()


def test_a_stray_coach_on_the_worker_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """No coach is ever set on the robot's worker; one appearing there now fails loudly instead of riding along."""
    calls, loop = _recorder()
    _, _, warned = _run(monkeypatch, loop=loop, llm_worker=_worker(coach=object()))
    assert calls == []
    [(_msg, err)] = warned
    assert "acting_coach" in str(err)


def test_without_a_worker_a_body_does_not_state_embodied(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, loop = _recorder()
    _, _, warned = _run(monkeypatch, loop=loop, llm_worker=None, executor=SimpleNamespace(embodiment=object()))
    assert len(calls) == 1 and not warned


def test_a_hub_the_agent_does_not_hold_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, loop = _recorder()
    worker = _worker()
    _, _, warned = _run(
        monkeypatch, loop=loop, llm_worker=worker, hub=SimpleNamespace(hippocampus=None), agent=_Agent(None)
    )
    assert calls == []
    [(_msg, err)] = warned
    assert "memory hub" in str(err)
    worker.stop.assert_called_once_with()


def test_a_raise_inside_the_loop_is_warned_and_the_worker_still_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    def loop(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("loop blew up")

    worker = _worker()
    _, _, warned = _run(monkeypatch, loop=loop, llm_worker=worker)
    [(msg, err)] = warned
    assert msg == "Agentic runtime loop failed: %s" and str(err) == "loop blew up"
    worker.stop.assert_called_once_with()


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, "llm-primary"), ("substrate-primary", "substrate-primary"), (" Substrate-Primary ", "substrate-primary")],
)
def test_robot_aut_mode_reads_robots_yaml(configured: Any, expected: str) -> None:
    from maxim.embodied_runtime.agentic_runtime import AgenticRuntimeMixin

    cfg = SimpleNamespace(config={} if configured is None else {"aut_mode": configured})
    assert AgenticRuntimeMixin._robot_aut_mode(_Runtime(robot_config=cfg)) == expected


def test_robot_aut_mode_warns_on_an_unknown_mode_and_uses_llm_primary(caplog: pytest.LogCaptureFixture) -> None:
    from maxim.embodied_runtime.agentic_runtime import AgenticRuntimeMixin

    caplog.set_level(logging.WARNING, logger="test.embodied_runtime")
    rt = _Runtime(robot_config=SimpleNamespace(config={"aut_mode": "telepathy"}))
    assert AgenticRuntimeMixin._robot_aut_mode(rt) == "llm-primary"
    assert any("telepathy" in r.getMessage() for r in caplog.records)


def test_start_hands_the_loop_thread_its_own_components() -> None:
    """The ``_start_agentic_runtime`` -> ``_run_embodied_agentic_loop`` hop, pinned from the AST: the thread runs the
    method with ``_loop_stack``, and each key is fed the variable the pre-migration call used, so a swap or a dropped
    component fails here instead of passing every method test silently. When ``_start_agentic_runtime`` is decomposed
    or its locals renamed, update the pinned map below to the new caller and names."""
    from maxim.embodied_runtime import agentic_runtime

    tree = ast.parse(Path(agentic_runtime.__file__).read_text(encoding="utf-8"))
    [start] = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_start_agentic_runtime"]
    stacks = [
        n
        for n in ast.walk(start)
        if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["_loop_stack"]
    ]
    assert len(stacks) == 1, f"_start_agentic_runtime assigns _loop_stack {len(stacks)} times"
    [stack] = stacks
    assert isinstance(stack.value, ast.Dict)
    got = {ast.literal_eval(k): ast.unparse(v) for k, v in zip(stack.value.keys, stack.value.values, strict=True)}
    assert got == {
        "agent": "agent",
        "environment": "env",
        "state": "state",
        "memory": "memory",
        "decision_engine": "decision_engine",
        "executor": "executor",
        "autonomy_controller": "autonomy_controller",
        "llm_worker": "llm_worker",
        "bio": "bio",
        "default_network": "default_network",
        "memory_hub": "memory_hub",
        "evaluators": "evaluators",
        "run_id": "run_id",
        "stop_event": "stop_event",
        "on_step": "_on_step",
        "aut_mode": "self._robot_aut_mode()",
    }
    # the thread binds _loop_stack to the method's keywords before its try/finally runs, so a missing or misspelled key
    # would raise outside it (the worker never stopped): the keys must be exactly the method's parameters
    from maxim.embodied_runtime.agentic_runtime import AgenticRuntimeMixin

    params = inspect.signature(AgenticRuntimeMixin._run_embodied_agentic_loop).parameters
    assert set(got) == {n for n in params if n != "self"}
    threads = [n for n in ast.walk(start) if isinstance(n, ast.Call) and ast.unparse(n.func) == "threading.Thread"]
    [thread] = threads
    kws = {kw.arg: ast.unparse(kw.value) for kw in thread.keywords}
    assert kws["target"] == "self._run_embodied_agentic_loop" and kws["kwargs"] == "_loop_stack"
    assert kws["name"] == "'maxim.agentic'"
