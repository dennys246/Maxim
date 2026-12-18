"""The api and cli loop sites, characterized across their move onto ``bootstrap.run_loop_stack`` (#1840, PR 2).

``docs/plans/loop_stack_builder.md``: a migration changes nothing the loop receives. Each test replaces
``agent_loop.run_agentic_loop`` with a recorder at its home, so it sees the call whichever caller makes it
(``run_loop_stack`` looks the loop up at call time).

- **api** (``maxim.run``): driven through the real ``api.run``. The api tests were written against the pre-migration
  code and pass on it unchanged (run on a scratch copy of ``origin/main`` before the migration).
- **cli**: the loop and the ``--sim`` verdict moved out of ``_main_impl`` into ``cli.py::_run_cli_agentic_loop``
  (rule T), so these drive that helper; the old code had no seam to drive, so the CLI half is not run against it.
  ``_CLI_STATES`` is the keyword set the pre-migration call passed, read from it. Driving the helper cannot see a
  swapped argument at the ``_main_impl`` hop, so ``test_main_impl_hands_the_helper_its_own_components`` pins that
  call's keyword-to-variable map from the source.

The comparison is on VALUES. Each site names the arguments it states. Every other loop argument must equal the loop's
own default, so the move cannot add a subsystem. The one stated value that is not the literal default is
``response_policy=None`` where the old call passed nothing. ``loop_setup`` treats ``None`` and unset the same when
there is no ``percept_source`` (both checks are ``percept_source``-gated), so that pair counts as equal.
"""

from __future__ import annotations

import inspect
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.unit.test_api_core import mocked_run_runtime  # noqa: F401  (the api fixture)

_POSITIONAL = ("agent", "environment", "state", "memory", "decision_engine", "executor")
_MISSING = object()


def _loop_signature() -> inspect.Signature:
    """The REAL loop's signature, read before any test patches ``agent_loop.run_agentic_loop`` with a recorder."""
    from maxim.runtime import agent_loop

    return inspect.signature(agent_loop.run_agentic_loop)


_LOOP_SIG = _loop_signature()


def _recorder() -> tuple[list[dict[str, Any]], Any]:
    calls: list[dict[str, Any]] = []

    def loop(*args: Any, **kwargs: Any) -> None:
        calls.append({**dict(zip(_POSITIONAL, args, strict=False)), **kwargs})

    return calls, loop


def _assert_rest_is_default(merged: dict[str, Any], states: set[str]) -> None:
    """Every loop argument outside ``states`` is absent or the loop's own default."""
    from maxim.runtime.loop_setup import RESPONSE_POLICY_UNSET

    sig = _LOOP_SIG
    unknown = set(merged) - set(sig.parameters)
    assert not unknown, f"the loop was handed keywords it does not take: {sorted(unknown)}"
    for name, param in sig.parameters.items():
        if name in states:
            continue
        got = merged.get(name, _MISSING)
        if got is _MISSING:
            continue
        if name == "response_policy" and param.default is RESPONSE_POLICY_UNSET:
            # None == unset without a percept_source (loop_setup's two checks are both percept_source-gated)
            assert merged.get("percept_source") is None and got is None, f"response_policy={got!r}"
            continue
        assert got == param.default, f"the loop got {name}={got!r}, not its default {param.default!r}"


# ── api: maxim.run ─────────────────────────────────────────────────────────────

# The keywords api.run passed before the migration (api.py, the pre-#1840 call).
_API_STATES = {
    *_POSITIONAL,
    "autonomy_controller",
    "llm_worker",
    "evaluators",
    "stop_event",
    "hippocampus",
    "memory_hub",
    "pain_bus",
    "state_home",
}


def _run_api(rt: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, instance: Any = None) -> dict[str, Any]:
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    if instance is not None:
        monkeypatch.setattr(rt.api, "_build_run_executor", lambda **kw: (rt.executor, instance))
    home = tmp_path / "home"
    rt.api.run(model="test-profile", goal="look around", home_dir=str(home), learning=instance is not None)
    [merged] = calls
    return merged


def test_api_run_states_its_old_arguments_and_nothing_else(
    mocked_run_runtime: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    merged = _run_api(mocked_run_runtime, monkeypatch, tmp_path)
    assert _API_STATES <= set(merged), sorted(_API_STATES - set(merged))
    assert merged["executor"] is mocked_run_runtime.executor
    assert merged["state"] is mocked_run_runtime.state
    assert merged["evaluators"] == []
    assert isinstance(merged["stop_event"], threading.Event)
    # learning=False: no instance, so no hippocampus, hub or pain bus
    assert merged["hippocampus"] is None and merged["memory_hub"] is None and merged["pain_bus"] is None
    _assert_rest_is_default(merged, _API_STATES)
    for name in ("bio_enrichment_pipeline", "thought_gate", "default_network", "run_id", "percept_source"):
        assert merged.get(name) is None, f"learning=False api.run got {name} (it builds no bio stack)"


def test_api_run_hands_the_loop_the_instances_subsystems_and_the_hub_the_agent_holds(
    mocked_run_runtime: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    hub = MagicMock(name="hub")
    pain = MagicMock(name="pain")
    inst = SimpleNamespace(
        hippocampus=hub.hippocampus,
        memory_hub=hub,
        pain_bus=pain,
        bio_stack=SimpleNamespace(
            hippocampus=hub.hippocampus,
            memory_hub=hub,
            pain_bus=pain,
            bio_enrichment_pipeline=MagicMock(name="enrich"),
            thought_gate=MagicMock(name="gate"),
            default_network=None,
        ),
        shutdown=lambda: None,
    )
    merged = _run_api(mocked_run_runtime, monkeypatch, tmp_path, instance=inst)
    assert merged["hippocampus"] is inst.hippocampus
    assert merged["memory_hub"] is inst.memory_hub
    assert merged["pain_bus"] is inst.pain_bus
    # #1844 (owner 2026-11-28): the memory-read path, from the instance's bio stack as talk and the cli take it
    assert merged["bio_enrichment_pipeline"] is inst.bio_stack.bio_enrichment_pipeline
    assert merged["thought_gate"] is inst.bio_stack.thought_gate
    assert getattr(merged["agent"], "memory_hub", inst.memory_hub) is inst.memory_hub  # wired before the call
    _assert_rest_is_default(merged, _API_STATES | {"bio_enrichment_pipeline", "thought_gate"})


# ── cli: _run_cli_agentic_loop ─────────────────────────────────────────────────

# The keywords the CLI's call passed before the migration (cli.py::_main_impl, the pre-#1840 call).
_CLI_STATES = {
    *_POSITIONAL,
    "autonomy_controller",
    "llm_worker",
    "hippocampus",
    "memory_hub",
    "evaluators",
    "max_steps",
    "run_id",
    "percept_source",
    "response_policy",
    "action_sink",
    "pain_bus",
    "bio_enrichment_pipeline",
    "thought_gate",
    "stop_event",
    "state_home",
}


class _Agent:
    def __init__(self, hub: Any = None) -> None:
        self.memory_hub = hub
        self.plan_threads_stopped = 0

    def stop_plan_threads(self) -> bool:
        self.plan_threads_stopped += 1
        return True


def _worker(*, coach: Any = None, embodied: bool = False) -> Any:
    w = MagicMock(name="llm_worker")
    w.acting_coach = coach
    w.is_embodied = embodied
    return w


class _State:
    """The run state ``run_loop_stack`` records its absent world components in (#1858 R4); compares equal to the
    string the pre-#1858 fixture passed, so the value pins below stay as they were."""

    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def __eq__(self, other: object) -> bool:
        return other == "state" or other is self

    __hash__ = object.__hash__


def _cli_hub() -> Any:
    hub = MagicMock(name="hub")
    hub.hippocampus = "hippo"
    return hub


def _cli_bio(hub: Any) -> Any:
    """The CLI's BioStack (``with_bio_stack=True`` always builds one): the helper reads the deliberation pair from it."""
    return SimpleNamespace(
        hippocampus="hippo",
        memory_hub=hub,
        pain_bus="pain",
        bio_enrichment_pipeline="enrich",
        thought_gate="gate",
        default_network=None,
    )


def _cli_call(args: Any, *, llm_worker: Any, embodiment_ref: Any = None, hub: Any = _MISSING, agent: Any = None) -> int:
    from maxim import cli

    hub = _cli_hub() if hub is _MISSING else hub
    return cli._run_cli_agentic_loop(
        args,
        agent=agent if agent is not None else _Agent(hub),
        environment="env",
        state=_State(),
        memory="memory",
        decision_engine="de",
        executor="executor",
        autonomy_controller="autonomy",
        llm_worker=llm_worker,
        hippocampus="hippo",
        memory_hub=hub,
        pain_bus="pain",
        nac="nac",
        bio=_cli_bio(hub),
        evaluators=["ev"],
        max_steps=7,
        run_id="run-1",
        embodiment_ref=embodiment_ref,
    )


def test_cli_states_its_old_arguments_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    worker = _worker()
    hub = _cli_hub()
    rc = _cli_call(SimpleNamespace(), llm_worker=worker, hub=hub)
    assert rc == 0
    [merged] = calls
    assert _CLI_STATES <= set(merged), sorted(_CLI_STATES - set(merged))
    expected = {
        "environment": "env",
        "state": "state",
        "memory": "memory",
        "decision_engine": "de",
        "executor": "executor",
        "autonomy_controller": "autonomy",
        "hippocampus": "hippo",
        "pain_bus": "pain",  # no --sim: the bio-stack's own bus
        "bio_enrichment_pipeline": "enrich",
        "thought_gate": "gate",
        "evaluators": ["ev"],
        "max_steps": 7,
        "run_id": "run-1",
        "percept_source": None,
        "action_sink": None,
        "response_policy": None,
        "state_home": None,
    }
    for name, value in expected.items():
        assert merged[name] == value, (name, merged[name])
    assert merged["llm_worker"] is worker and merged["memory_hub"] is hub
    assert isinstance(merged["stop_event"], threading.Event) and not merged["stop_event"].is_set()
    _assert_rest_is_default(merged, _CLI_STATES)
    worker.stop.assert_called_once_with()


def test_cli_embodiment_is_stated_from_embodiment_ref_and_matches_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    coach = object()
    assert _cli_call(SimpleNamespace(), llm_worker=_worker(coach=coach, embodied=True), embodiment_ref="b/r") == 0
    assert len(calls) == 1
    # A worker that is embodied when no --embodiment was given disagrees with the statement: loud
    with pytest.raises(ValueError, match="is_embodied"):
        _cli_call(SimpleNamespace(), llm_worker=_worker(coach=None, embodied=True), embodiment_ref=None)


def test_cli_states_no_coach_without_embodiment_so_a_stray_coach_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``--embodiment`` the CLI states ``acting_coach=None`` itself (not read back from the worker), so a
    worker holding a coach it should not have disagrees with the statement and the call raises before the loop."""
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    with pytest.raises(ValueError, match="acting_coach"):
        _cli_call(SimpleNamespace(), llm_worker=_worker(coach=object(), embodied=False), embodiment_ref=None)
    assert calls == []


def test_cli_without_a_worker_states_no_coach_and_not_embodied(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    assert _cli_call(SimpleNamespace(), llm_worker=None, embodiment_ref="b/r") == 0
    [merged] = calls
    assert merged["llm_worker"] is None


def test_cli_hub_mismatch_is_refused_before_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    worker = _worker()
    agent = _Agent(None)
    with pytest.raises(ValueError, match="memory hub"):
        _cli_call(SimpleNamespace(), llm_worker=worker, hub=_cli_hub(), agent=agent)
    assert calls == []
    worker.stop.assert_called_once_with()  # the finally still stops the worker
    assert agent.plan_threads_stopped == 1  # and the agent's plan writers (#1263)


def test_cli_loop_raise_still_stops_the_worker_and_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_kw: Any) -> None:
        raise RuntimeError("loop died")

    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", boom)
    worker = _worker()
    agent = _Agent(_cli_hub())
    with pytest.raises(RuntimeError, match="loop died"):
        _cli_call(SimpleNamespace(), llm_worker=worker, hub=agent.memory_hub, agent=agent)
    worker.stop.assert_called_once_with()
    assert agent.plan_threads_stopped == 1  # the agent's plan writers stop with the run (#1263)


def test_cli_run_stops_the_agent_plan_writers_without_a_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1263: the CLI's MaximAgent starts its plan logger and dashboard writers in __init__; the run's end stops
    them, with or without an LLM worker."""
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    agent = _Agent(_cli_hub())
    assert _cli_call(SimpleNamespace(), llm_worker=None, hub=agent.memory_hub, agent=agent) == 0
    assert agent.plan_threads_stopped == 1


@pytest.mark.parametrize("passed, rc", [(True, 0), (False, 1)])
def test_cli_sim_run_wires_the_scenario_reuses_the_pain_bus_and_returns_the_verdict(
    monkeypatch: pytest.MonkeyPatch, passed: bool, rc: int
) -> None:
    from maxim import cli

    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    reports: list[dict[str, Any]] = []
    order: list[str] = []
    monkeypatch.setattr(
        cli,
        "_report_scenario_validation",
        lambda a, src, sink, **kw: reports.append({"src": src, "sink": sink, **kw}) or passed,
    )
    monkeypatch.setattr("maxim.simulation.sim_logger.disable_sim_logging", lambda: order.append("log") or None)
    monkeypatch.setattr(cli, "_cleanup_sim_sandbox", lambda a: order.append("cleanup"))
    args = SimpleNamespace(_sim_source="SRC", _sim_sink="SINK", _sim_tmpdir="/tmp/sbx")
    worker = _worker()
    assert _cli_call(args, llm_worker=worker) == rc
    [merged] = calls
    assert merged["percept_source"] == "SRC" and merged["action_sink"] == "SINK"
    assert merged["response_policy"] is None
    assert merged["state_home"] == "/tmp/sbx"
    assert merged["pain_bus"] == "pain" and args._sim_pain_bus == "pain"  # the bio-stack's bus, reused (F2)
    assert args._sim_hippo == "hippo"
    [report] = reports
    assert report == {
        "src": "SRC",
        "sink": "SINK",
        "nac": "nac",
        "memory_hub": report["memory_hub"],
        "executor": "executor",
    }
    assert report["memory_hub"] is merged["memory_hub"]
    assert order == ["log", "cleanup"]
    worker.stop.assert_called_once_with()


def test_cli_the_loop_always_gets_the_stacks_bus(monkeypatch: pytest.MonkeyPatch) -> None:
    """The old ``getattr(args, "_sim_pain_bus", None) or pain_bus`` indirection is gone (#1858 review): only
    ``_reuse_bio_pain_bus_for_sim`` set that attribute, to the stack's own bus, so the loop takes the bus it is
    handed and a stray bus on args never reaches it."""
    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    _cli_call(SimpleNamespace(_sim_pain_bus="stray"), llm_worker=_worker())
    [merged] = calls
    assert merged["pain_bus"] == "pain"


def test_main_impl_hands_the_helper_its_own_components() -> None:
    """The ``_main_impl`` -> ``_run_cli_agentic_loop`` hop, pinned from the AST: each keyword is fed the variable that
    held that component in the pre-migration call, so a swap (``nac=_cli_pain_bus``) or a dropped component fails
    here instead of passing every helper test silently (Executor review NIT, PR 2). When ``_main_impl`` is decomposed
    or its ``_cli_*`` locals renamed, update the pinned map below to the new caller and names."""
    import ast

    from maxim import cli

    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    [main] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_main_impl"]
    calls = [
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_run_cli_agentic_loop"
    ]
    assert len(calls) == 1, f"_main_impl calls _run_cli_agentic_loop {len(calls)} times"
    [call] = calls
    assert [ast.unparse(a) for a in call.args] == ["args"]
    got = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
    assert got == {
        "agent": "agentic_agent",
        "environment": "env",
        "state": "state",
        "memory": "memory",
        "decision_engine": "decision_engine",
        "executor": "executor",
        "autonomy_controller": "autonomy_controller",
        "llm_worker": "llm_worker",
        "hippocampus": "_cli_hippocampus",
        "memory_hub": "_cli_memory_hub",
        "pain_bus": "_cli_pain_bus",
        "nac": "_cli_nac",
        "bio": "_cli_bio",
        "evaluators": "evaluators",
        "max_steps": "epochs_value",
        "run_id": "run_id",
        "embodiment_ref": "_embodiment_ref",
    }


def test_api_run_learning_hands_the_loop_the_real_bio_stacks_pipeline_and_gate(
    mocked_run_runtime: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """#1844 through the REAL ``AgentFactory`` (only the LLM, agent and loop mocked): a fake instance cannot see a
    renamed bio-stack field, which ``getattr(..., None)`` would turn into a silent ``None``, and the bio stack builds
    both under a logged ``except`` that leaves them ``None``."""
    from maxim.integration.bio_enrichment import BioEnrichmentPipeline
    from maxim.runtime.thought_gate import ThoughtGate

    calls, loop = _recorder()
    monkeypatch.setattr("maxim.runtime.agent_loop.run_agentic_loop", loop)
    mocked_run_runtime.api.run(model="test-profile", goal="look around", home_dir=str(tmp_path / "home"), learning=True)
    [merged] = calls
    assert isinstance(merged["bio_enrichment_pipeline"], BioEnrichmentPipeline), merged["bio_enrichment_pipeline"]
    assert isinstance(merged["thought_gate"], ThoughtGate), merged["thought_gate"]


def test_cli_interactive_sim_stops_the_worker_and_the_agent_plan_writers(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1263: ``--sim interactive`` runs the generative sim (its own agents) and exits; the CLI's own worker and its
    agent's plan writers stop on the way out."""
    from maxim import cli

    monkeypatch.setattr("maxim.simulation.orchestrator.start_simulation_mode", lambda **_kw: {"status": "completed"})
    monkeypatch.setattr(cli, "_simulation_result_exit_code", lambda result: 0)
    monkeypatch.setattr(cli, "_cli_llm_profile", lambda args: None)
    worker = _worker()
    agent = _Agent(None)
    with pytest.raises(SystemExit) as exc:
        cli._run_cli_interactive_sim(SimpleNamespace(), agent=agent, llm_worker=worker, entity_ref=None)
    assert exc.value.code == 0
    worker.stop.assert_called_once_with()
    assert agent.plan_threads_stopped == 1
