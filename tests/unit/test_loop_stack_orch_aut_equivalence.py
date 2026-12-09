"""#1840 build_loop_stack: the orchestrator's sim AUT (``start_simulation_mode``'s ``_aut_worker``) keeps its component
set when it moves onto ``bootstrap.run_loop_stack`` (owner decision 1, 2026-11-27: migrated last).

Driven through the REAL ``start_simulation_mode`` (``tests/unit/_orch_harness.py``, the offline driver) with a
pass-through spy on ``agent_loop.run_agentic_loop``. The keywords the AUT passed before the migration must be present,
each arm's set of non-None components is pinned as measured on the unmigrated call, the bridge's objects are checked
by identity, and every other loop argument must be the loop's own default. It also pins, on the real wiring, the two facts ``run_loop_stack``
checks before it starts a loop (the agent's hub is the one handed; the coach and embodiment are the worker's own), so
the migration cannot pass this test while the real run would raise in its AUT thread.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.unit.test_loop_stack_api_cli_equivalence import _POSITIONAL, _assert_rest_is_default

# The keywords the sim AUT's call passed before the migration (orchestrator.py, the pre-#1840 _aut_worker call).
_ORCH_AUT_STATES = {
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
    "max_steps",
    "stop_event",
    "target_hz",
    "percept_source",
    "response_policy",
    "state_home",
    "action_sink",
    "pain_bus",
    "imagination_trigger",
    "bio_enrichment_pipeline",
    "thought_gate",
    "aut_mode",
    "substrate_telemetry",
    "substrate_action_gate",
    "consolidation",
}

# arm -> (embodied?, persistent agent?)
_ARMS = {"precampaign": (False, False), "imagination": (True, False), "persistent_agent": (False, True)}

# The stated keywords that are NOT None in each arm, measured on the unmigrated call (2026-11-30, main b713ce54). A
# component dropped or stated as None moves it out of this set; ``<= set(merged)`` alone cannot see that, since
# run_loop_stack forwards every keyword (PR 7 review, executor lens).
_SET_EVERYWHERE = {
    "action_sink",
    "agent",
    "aut_mode",
    "autonomy_controller",
    "bio_enrichment_pipeline",
    "decision_engine",
    "default_network",
    "environment",
    "executor",
    "hippocampus",
    "llm_worker",
    "max_steps",
    "memory",
    "memory_hub",
    "pain_bus",
    "percept_source",
    "response_policy",
    "state",
    "state_home",
    "stop_event",
    "target_hz",
    "thought_gate",
}
_SET_IN_ARM = {
    "precampaign": _SET_EVERYWHERE,
    "imagination": _SET_EVERYWHERE | {"imagination_trigger"},
    "persistent_agent": _SET_EVERYWHERE | {"consolidation"},
}


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_the_orchestrator_aut_states_its_old_arguments_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arm: str
) -> None:
    import threading

    from maxim.runtime import agent_loop
    from maxim.simulation import bridge as bridge_mod
    from tests.unit._orch_harness import run_arm

    embodied, persistent = _ARMS[arm]
    real = agent_loop.run_agentic_loop
    calls: list[dict[str, Any]] = []

    def _spy(*args: Any, **kwargs: Any) -> Any:
        merged = {**dict(zip(_POSITIONAL, args, strict=False)), **kwargs}
        # The narrator's loop is called with the same max_steps/target_hz, so the AUT's call is told apart by the
        # thread it runs on (the orchestrator starts the AUT's loop on its "sim.aut" thread; the narrator's runs on
        # the main thread), never by its arguments or by which call lands first.
        if threading.current_thread().name == "sim.aut":
            calls.append(merged)
        return real(*args, **kwargs)

    monkeypatch.setattr(agent_loop, "run_agentic_loop", _spy)
    bridges: list[Any] = []
    real_init = bridge_mod.SimulationBridge.__init__

    def _init(self: Any, *a: Any, **kw: Any) -> None:
        real_init(self, *a, **kw)
        bridges.append(self)

    monkeypatch.setattr(bridge_mod.SimulationBridge, "__init__", _init)
    run_arm(arm, tmp_path)
    assert len(calls) == 1, f"the sim AUT's loop was reached {len(calls)} times on its thread"
    merged = calls[0]
    assert _ORCH_AUT_STATES <= set(merged), sorted(_ORCH_AUT_STATES - set(merged))
    _assert_rest_is_default(merged, _ORCH_AUT_STATES)
    assert {k for k in _ORCH_AUT_STATES if merged[k] is not None} == _SET_IN_ARM[arm]
    # the bridge's own objects, by identity (the audio-orient composite is off by default)
    (bridge,) = bridges
    assert merged["percept_source"] is bridge.percept_source
    assert merged["action_sink"] is bridge.action_sink
    assert merged["response_policy"] is bridge.response_policy
    assert isinstance(merged["stop_event"], threading.Event)
    assert Path(merged["state_home"]).resolve().is_relative_to(tmp_path.resolve())
    # run_loop_stack's two checks, on the real wiring
    assert merged["agent"].memory_hub is merged["memory_hub"]
    worker = merged["llm_worker"]
    assert worker is not None
    assert bool(worker.is_embodied) is embodied
    assert (worker.acting_coach is not None) is embodied
    assert merged["consolidation"] == ("full" if persistent else None)
    assert merged["aut_mode"] in ("llm-primary", "substrate-primary")
    assert merged["substrate_action_gate"] is None  # llm-primary in every arm here
    # #1858 R4: the trigger (no entity, no component registry) is the one optional component absent outside the
    # imagination arm; the DN built in every arm
    absent = merged["state"].data["maxim_runtime"]["loop_components_absent"]
    assert absent == ([] if embodied else ["imagination_trigger"])
    assert merged["state"].data["maxim_runtime"]["loop_components_omitted"] == []  # the sim AUT omits nothing


def _wired_aut(**over: Any) -> dict[str, Any]:
    """``_run_sim_aut``'s stack keywords on a fake but CONSISTENT stack (#1858: run_loop_stack checks each component is
    the stack's own), with every non-stack keyword None. The default network and the trigger arrive None, as on a
    sim whose DN build failed and that has no entity: both are stated ``optional``."""
    from types import SimpleNamespace

    hub = SimpleNamespace(hippocampus=object())
    bio = SimpleNamespace(
        hippocampus=hub.hippocampus,
        memory_hub=hub,
        pain_bus=object(),
        bio_enrichment_pipeline=object(),
        thought_gate=object(),
        default_network=None,
    )
    kw: dict[str, Any] = dict.fromkeys(
        (
            "aut_env aut_memory aut_decision_engine aut_executor aut_autonomy aut_default_network "
            "aut_imagination_trigger aut_substrate_telemetry persistent_agent"
        ).split()
    )
    kw.update(
        aut_agent=SimpleNamespace(memory_hub=hub),
        aut_state=SimpleNamespace(data={}),
        aut_memory_hub=hub,
        aut_hippocampus=hub.hippocampus,
        aut_pain_bus=bio.pain_bus,
        aut_bio_enrichment_pipeline=bio.bio_enrichment_pipeline,
        _aut_thought_gate=bio.thought_gate,
        _aut_bio_stack=bio,
    )
    kw.update(over)
    return kw


def test_an_aut_with_no_llm_still_reaches_its_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """No model found and none named: ``aut_llm_worker`` is None, and the direct call ran the loop with
    ``llm_worker=None``. The migrated call must state no coach and no body, not read them off a missing worker (an
    AttributeError there would end every such run ``aut_died``; PR 7 review, wire-integrity B1)."""
    import threading
    from types import SimpleNamespace

    from maxim.runtime import agent_loop
    from maxim.simulation import orchestrator as orch

    from maxim.utils.http import current_context

    calls: list[dict[str, Any]] = []
    bound: list[Any] = []
    monkeypatch.setattr(
        agent_loop, "run_agentic_loop", lambda *a, **kw: (calls.append(kw), bound.append(current_context()))
    )
    monkeypatch.setattr(orch, "_aut_percept_source_for", lambda bridge, agent_id: None)
    bridge = SimpleNamespace(
        finish_context={},
        finish=lambda: None,
        action_sink=None,
        response_policy=None,
        percept_source=None,
        substrate_action_allowed=None,
    )
    errors: list[Exception] = []
    states: list[Any] = []
    for entity_ref in (None, "bodies/base_humanoid"):
        wired = _wired_aut()
        states.append(wired["aut_state"])
        orch._run_sim_aut(
            aut_error=errors,
            aut_llm_worker=None,
            aut_mode="llm-primary",
            bridge=bridge,
            stop_event=threading.Event(),
            sim_tmpdir="/nonexistent",
            session_id="s",
            _aut_agent_id="sim_aut",
            entity_ref=entity_ref,
            **wired,
        )
    assert not errors, errors
    # #1858 R4: the DN and trigger the sim states optional arrived None, recorded in the AUT's state
    assert [st.data["maxim_runtime"]["loop_components_absent"] for st in states] == [
        ["default_network", "imagination_trigger"]
    ] * 2
    assert bridge.finish_context.get("status") is None
    assert [c["llm_worker"] for c in calls] == [None, None]
    # #1227: run_loop_stack(identity=_aut_agent_id) binds the stamped AUT id and keeps the thread's session.
    assert [(c.agent_id, c.session_id) for c in bound] == [("sim_aut", "s"), ("sim_aut", "s")], bound


def _dead_aut_bridge(*, update_raises: bool, finish_raises: bool) -> Any:
    from types import SimpleNamespace

    class _Ctx(dict):
        def update(self, *a: Any, **kw: Any) -> None:
            if update_raises:
                raise RuntimeError("update")
            super().update(*a, **kw)

    finished: list[bool] = []

    def _finish() -> None:
        finished.append(True)
        if finish_raises:
            raise RuntimeError("finish")

    return SimpleNamespace(
        finish_context=_Ctx(),
        finish=_finish,
        finished=finished,
        action_sink=None,
        response_policy=None,
        percept_source=None,
        substrate_action_allowed=None,
    )


@pytest.mark.parametrize("update_raises,finish_raises", [(False, False), (True, True)])
def test_a_loop_that_raises_ends_the_run_aut_died(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, update_raises: bool, finish_raises: bool
) -> None:
    """The dead-AUT surfacing moved with the body (pre-merge review B1/F4, 2026-08-19): the loop's exception is kept,
    the run ends ``aut_died`` with ``initiated_by="aut_worker"``, the bridge is finished and the stop event set; a
    failure in either of those two steps is logged and the rest still runs."""
    import logging
    import threading

    from maxim.runtime import agent_loop
    from maxim.simulation import orchestrator as orch

    boom = ValueError("loop boom")

    def _raise(*a: Any, **kw: Any) -> None:
        raise boom

    monkeypatch.setattr(agent_loop, "run_agentic_loop", _raise)
    monkeypatch.setattr(orch, "_aut_percept_source_for", lambda bridge, agent_id: None)
    bridge = _dead_aut_bridge(update_raises=update_raises, finish_raises=finish_raises)
    stop_event = threading.Event()
    errors: list[Exception] = []
    wired = _wired_aut(aut_llm_worker=None, entity_ref=None)
    with caplog.at_level(logging.DEBUG, logger=orch.logger.name):
        orch._run_sim_aut(
            aut_error=errors,
            aut_mode="llm-primary",
            bridge=bridge,
            stop_event=stop_event,
            sim_tmpdir="/nonexistent",
            session_id="s",
            _aut_agent_id="sim_aut",
            **wired,
        )
    assert errors == [boom]
    assert bridge.finished == [True] and stop_event.is_set()
    text = caplog.text
    assert "AUT loop failed: loop boom" in text
    if update_raises:
        assert dict(bridge.finish_context) == {}
        assert "finish_context update failed" in text and "bridge.finish failed" in text
    else:
        ctx = bridge.finish_context
        assert ctx["status"] == "aut_died" and ctx["initiated_by"] == "aut_worker"
        assert ctx["reason"] == "ValueError: loop boom"


def test_a_dn_build_failure_warns_at_the_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """#1858 R4: the loop states the AUT's DN ``optional`` and records its absence without warning, so the build
    failure itself WARNS (it was a DEBUG line, invisible in a normal run)."""
    import logging

    from maxim.runtime import bootstrap
    from maxim.simulation import orchestrator as orch

    def _boom(**_kw: Any) -> None:
        raise RuntimeError("dn exploded")

    monkeypatch.setattr(bootstrap, "build_default_network", _boom)
    with caplog.at_level(logging.WARNING, logger=orch.logger.name):
        assert (
            orch._build_aut_default_network(setup_abort=MagicMock(), adopted=None, aut_nac=None, aut_pain_bus=None)
            is None
        )
    [rec] = [r for r in caplog.records if "AUT DefaultNetwork creation failed" in r.getMessage()]
    assert rec.levelno == logging.WARNING and "dn exploded" in rec.getMessage()


def test_an_early_pain_bus_failure_hands_the_aut_the_stacks_own_bus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#1858 review (wire): ``_setup_sim_sandbox``'s early, learner-less bus can fail to build. The AUT then takes the
    bus its stack built (``_aut_instance.pain_bus``) instead of ``None``, which ``run_loop_stack`` would refuse (R2) and
    end the run ``aut_died``; the early failure WARNS (it was a DEBUG line)."""
    import logging

    import maxim.proprioception.pain_bus as pb
    from maxim.runtime import agent_loop
    from tests.unit._orch_harness import run_arm

    real_build = pb.build_pain_bus

    def _early_fails(*a: Any, **kw: Any) -> Any:
        if "bus" not in kw and kw.get("hippocampus") is None and kw.get("nac") is None and not a:
            raise RuntimeError("early bus refused")
        return real_build(*a, **kw)

    monkeypatch.setattr(pb, "build_pain_bus", _early_fails)
    real_loop = agent_loop.run_agentic_loop
    calls: list[dict[str, Any]] = []

    def _spy(*args: Any, **kwargs: Any) -> Any:
        merged = {**dict(zip(_POSITIONAL, args, strict=False)), **kwargs}
        if merged.get("max_steps") == 0 and merged.get("target_hz") == 2.0:  # the AUT's call, not the narrator's
            calls.append(merged)
        return real_loop(*args, **kwargs)

    monkeypatch.setattr(agent_loop, "run_agentic_loop", _spy)
    with caplog.at_level(logging.WARNING, logger="maxim.simulation.orchestrator"):
        run_arm("precampaign", tmp_path)
    assert any("AUT PainBus early build failed" in r.getMessage() for r in caplog.records)
    assert calls, "the AUT's loop was refused: run_loop_stack got no bus beside the stack's"
    merged = calls[0]
    assert merged["pain_bus"] is not None
    assert merged["state"].data["maxim_runtime"]["loop_components_absent"] == ["imagination_trigger"]
