"""B4 prerequisite 4: the realized semantic stamps and the action-bounded AUT turn.

Design: docs/plans/b4_prereq4_stamps_approach.md (rev 4; three adversarial rounds). Each test names the finding it
guards ([S4], [Δ-DNB1], [R3] …). The fence half lives in tests/unit/test_b4_harness_fence.py.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import _b4_fence as F  # noqa: E402
import _b4_launch as L  # noqa: E402

from maxim.agents.llm_types import LLMAttemptState  # noqa: E402
from maxim.embodiment import component_index as ci  # noqa: E402
from maxim.runtime import loop_gates  # noqa: E402
from maxim.simulation import generative_runner as gr  # noqa: E402
from maxim.simulation.bridge import SimulationBridge  # noqa: E402
from maxim.simulation.run_evidence import NoRunEvidence  # noqa: E402
from maxim.simulation.sim_teardown import aut_turn_stamp, semantic_components_stamp  # noqa: E402
from maxim.simulation.sinks import ActionRecord  # noqa: E402
from maxim.similarity.ec import ECConfig, EntorhinalCortex  # noqa: E402
from maxim.similarity.encoder import loaded_model_identity  # noqa: E402

REV = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


# ─── ComponentIndex (§1) ─────────────────────────────────────────────────


class _FakeModel:
    """A loaded SentenceTransformer's shape: ``model[0].auto_model.config`` carries the name and snapshot."""

    def __init__(self, name: str, rev: str | None, *, fail: bool = False) -> None:
        self._cfg = SimpleNamespace(_name_or_path=name, _commit_hash=rev)
        self.fail = fail

    def __getitem__(self, i: int) -> Any:
        return SimpleNamespace(auto_model=SimpleNamespace(config=self._cfg))

    def encode(self, text: str, convert_to_numpy: bool = True) -> Any:
        if self.fail:
            raise RuntimeError("encode failed")
        import numpy as np

        return np.ones(8, dtype="float32")


def _index_with(monkeypatch: pytest.MonkeyPatch, model: Any) -> ci.ComponentIndex:
    from maxim.similarity import encoder

    monkeypatch.setattr(encoder, "_get_encoder", lambda name: model)
    return ci.ComponentIndex(SimpleNamespace(), encoder_model="all-mpnet-base-v2")


@pytest.fixture(autouse=True)
def _no_registry_build(monkeypatch: pytest.MonkeyPatch) -> None:
    # The registry walk is not under test; the eager health reading at build is.
    monkeypatch.setattr(ci.ComponentIndex, "_build_from_registry", lambda self, registry: None)


def test_the_index_stamps_the_model_that_loaded_read_off_the_object(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = _index_with(monkeypatch, _FakeModel("sentence-transformers/all-mpnet-base-v2", REV))
    stamp = idx.semantic_stamp()
    assert stamp == {
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "model_revision": REV,
        "using_fallback": False,
        "fallback_calls": 0,
    }


def test_a_thrashed_shared_slot_does_not_change_the_stamp(monkeypatch: pytest.MonkeyPatch) -> None:
    """[S5] Another caller loading a different model into ``_get_encoder``'s one slot after this build."""
    from maxim.similarity import encoder

    idx = _index_with(monkeypatch, _FakeModel("sentence-transformers/all-mpnet-base-v2", REV))
    monkeypatch.setattr(encoder, "_encoder_model_name", "paraphrase-mpnet-base-v2")
    assert idx.semantic_stamp()["model_name"] == "sentence-transformers/all-mpnet-base-v2"


def test_the_model_loads_at_build_even_with_nothing_to_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    """[N3, Δ-N3] A health reading exists before any embed, so the seal never loads a model during teardown."""
    idx = _index_with(monkeypatch, None)
    assert idx.semantic_stamp()["using_fallback"] is True
    assert ci.ComponentIndex().semantic_stamp()["using_fallback"] is None  # never built for a registry: unknown


def test_every_hash_embed_counts_as_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = _index_with(monkeypatch, None)
    idx._embed("a red fire pit")
    idx._embed("a blanket")
    assert idx.semantic_stamp()["fallback_calls"] == 2


def test_a_failed_encode_counts_and_still_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """[S4] bio_enrichment swallows this at DEBUG; the count is the only record that recall degraded."""
    idx = _index_with(monkeypatch, _FakeModel("m", REV, fail=True))
    with pytest.raises(RuntimeError, match="encode failed"):
        idx._embed("x")
    assert idx.semantic_stamp()["fallback_calls"] == 1
    assert idx.semantic_stamp()["using_fallback"] is False  # healthy model, one degraded call: the fence refuses both


def test_an_object_without_a_snapshot_stamps_no_revision() -> None:
    """[Δ-N3] A shape that does not expose the commit stamps None, and the fence fails the row closed."""
    assert loaded_model_identity(object()) == (None, None)
    assert loaded_model_identity(_FakeModel("m", None)) == ("m", None)
    assert loaded_model_identity(None) == (None, None)


# ─── EC similarity (§1, S1) ──────────────────────────────────────────────


def test_the_shipped_ec_builds_no_similarity() -> None:
    assert EntorhinalCortex(ECConfig()).similarity_stamp() == {
        "mode": "none",
        "using_fallback": False,
        "fallback_calls": 0,
    }


def test_a_failed_neural_request_is_a_word_lsh_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.similarity import ec as ec_mod

    monkeypatch.setattr(ec_mod, "_NEURAL_SEMANTIC_AVAILABLE", False)
    stamp = EntorhinalCortex(ECConfig(enable_semantic=True)).similarity_stamp()
    assert stamp["mode"] == "word_lsh" and stamp["using_fallback"] is True


def test_a_built_neural_embedder_reports_its_health() -> None:
    ec = EntorhinalCortex(ECConfig())
    ec._neural_embedder = SimpleNamespace(is_healthy=False)
    assert ec.similarity_stamp() == {"mode": "neural", "using_fallback": True, "fallback_calls": 0}


# ─── the seal reads only this run's own objects (§1, S2) ────────────────


def _tail(**kw: Any) -> Any:
    ec = EntorhinalCortex(ECConfig())
    index = SimpleNamespace(
        semantic_stamp=lambda: {"model_name": "m", "model_revision": REV, "using_fallback": False, "fallback_calls": 0}
    )
    base = {
        "aut_memory_hub": SimpleNamespace(ec=ec, linguistic_encoder=None),
        "aut_imagination_trigger": SimpleNamespace(component_index=index),
        "adopted": None,
        "session_id": "s1",
        "bridge": None,
    }
    return SimpleNamespace(**{**base, **kw})


def test_the_seal_stamps_the_aut_hub_and_the_aut_index_only() -> None:
    stamps = semantic_components_stamp(_tail())
    assert set(stamps) == {"ec_similarity", "component_index"}
    assert all(s["session_id"] == "s1" and s["adopted"] is False for s in stamps.values())


def test_a_failed_trigger_build_leaves_the_index_missing() -> None:
    """start_simulation_mode leaves the trigger None when its build raised: the pinned index is then missing."""
    assert "component_index" not in semantic_components_stamp(_tail(aut_imagination_trigger=None))


def test_an_adopted_agent_is_stamped_as_such() -> None:
    stamps = semantic_components_stamp(_tail(adopted=object()))
    assert all(s["adopted"] is True for s in stamps.values())


def test_a_substrate_encoder_is_stamped_so_the_fence_can_refuse_it() -> None:
    enc = SimpleNamespace(config=SimpleNamespace(model_name="paraphrase-mpnet-base-v2"), using_fallback=False)
    hub = SimpleNamespace(ec=EntorhinalCortex(ECConfig()), linguistic_encoder=enc)
    assert "linguistic_encoder" in semantic_components_stamp(_tail(aut_memory_hub=hub))


def test_a_run_with_no_bridge_has_no_turn_stamp() -> None:
    assert aut_turn_stamp(_tail()) is None


# ─── the parked predicate (§2, Δ-DNB1, R3) ──────────────────────────────


class _Source:
    def __init__(self) -> None:
        self.parks = 0

    def note_parked(self) -> None:
        self.parks += 1


def _worker(state: Any) -> Any:
    def latest() -> Any:
        if isinstance(state, Exception):
            raise state
        return state

    return SimpleNamespace(latest_attempt_state=latest)


@pytest.mark.parametrize(
    ("state", "parked"),
    [
        (LLMAttemptState.NONE, True),
        (LLMAttemptState.CONSUMED, True),
        (LLMAttemptState.PENDING, False),
        (LLMAttemptState.RUNNING, False),
        (LLMAttemptState.COMPLETED, False),  # published but not consumed: the loop still has work
        (LLMAttemptState.FAILED, False),
        (LLMAttemptState.MISSING, False),
    ],
)
def test_only_a_consumed_or_absent_job_parks(state: Any, parked: bool) -> None:
    src = _Source()
    loop_gates._note_parked(src, _worker(state), False)
    assert src.parks == int(parked)


def test_a_call_running_past_the_legacy_window_never_parks() -> None:
    """[R3] The sleep gate's 120 s ``_submitted_recently`` would call this idle; the exact state does not."""
    src = _Source()
    for _ in range(3):
        loop_gates._note_parked(src, _worker(LLMAttemptState.RUNNING), False)
    assert src.parks == 0


def test_a_consumed_job_parks_inside_the_legacy_window() -> None:
    """[R3] The other half: a turn whose result was executed must be able to settle within 120 s of its submit."""
    src = _Source()
    loop_gates._note_parked(src, _worker(LLMAttemptState.CONSUMED), False)
    assert src.parks == 1


def test_a_woken_loop_or_an_unreadable_worker_does_not_park(monkeypatch: pytest.MonkeyPatch) -> None:
    sites: list[str] = []
    monkeypatch.setattr(loop_gates, "log_swallowed_exception", lambda **kw: sites.append(kw.get("site", "")))
    src = _Source()
    loop_gates._note_parked(src, _worker(LLMAttemptState.NONE), True)
    loop_gates._note_parked(src, _worker(RuntimeError("boom")), False)
    assert src.parks == 0
    assert sites == ["loop_gates.py:_note_parked"]  # reported in the Stage-1 form, never silent


def test_a_loop_without_a_worker_parks_and_a_source_without_the_hook_is_skipped() -> None:
    src = _Source()
    loop_gates._note_parked(src, None, False)
    loop_gates._note_parked(object(), None, False)  # no note_parked: nothing to call, nothing raised
    assert src.parks == 1


# ─── the bridge's turn records (§2, D1, Δ-SF1) ──────────────────────────


_BRIDGES: list[SimulationBridge] = []


@pytest.fixture(autouse=True)
def _stop_spinners() -> Any:
    """A turn leaves the bridge's spinner running ("planning next probe"); stop it so no thread outlives the test."""
    yield
    while _BRIDGES:
        _BRIDGES.pop()._spinner.stop()


def _bridge(settle: float = 0.05, timeout: float = 2.0) -> SimulationBridge:
    bridge = SimulationBridge(
        approval_exempt=True, response_timeout=timeout, settle_s=settle, loop_slot=NoRunEvidence("test: no run report")
    )
    _BRIDGES.append(bridge)
    return bridge


def _act(bridge: SimulationBridge, tool: str = "say", *, agent_id: str | None = "aut") -> None:
    bridge.action_sink.record(ActionRecord(timestamp=time.time(), tool_name=tool, agent_id=agent_id))


def _turn(bridge: SimulationBridge, aut: Any, **kw: Any) -> dict[str, Any]:
    """Run one real ``send_and_wait`` while ``aut(bridge)`` plays the AUT on another thread."""
    t = threading.Thread(target=aut, args=(bridge,))
    t.start()
    try:
        return bridge.send_and_wait("the fire crackles", **kw)
    finally:
        t.join()


def test_a_turn_settles_only_after_the_loop_parks() -> None:
    bridge = _bridge()

    def aut(b: SimulationBridge) -> None:
        time.sleep(0.05)
        _act(b)
        time.sleep(0.01)
        b.percept_source.note_parked()

    _turn(bridge, aut, timeout=2.0, timeout_source="config", runner="generative")
    stamp = bridge.turn_stamp()
    assert stamp["ended_by_counts"] == {"settled": 1}
    assert stamp["timeout_source"] == ["config"] and stamp["runner"] == ["generative"]
    assert stamp["timeout_s_used"] == [2.0] and stamp["actions_per_turn"] == [1]


def test_a_settle_window_that_cuts_a_working_aut_is_settle_cut() -> None:
    """[D1] One action, then the AUT keeps working (no park) past the settle window."""
    bridge = _bridge()

    def aut(b: SimulationBridge) -> None:
        time.sleep(0.05)
        _act(b)

    _turn(bridge, aut, timeout=2.0)
    assert bridge.turn_stamp()["ended_by_counts"] == {"settle_cut": 1}


def test_a_park_before_the_last_action_does_not_settle_the_turn() -> None:
    bridge = _bridge()

    def aut(b: SimulationBridge) -> None:
        time.sleep(0.02)
        b.percept_source.note_parked()
        time.sleep(0.02)
        _act(b)

    _turn(bridge, aut, timeout=2.0)
    assert bridge.turn_stamp()["ended_by_counts"] == {"settle_cut": 1}


def test_a_silent_turn_hits_the_deadline_and_records_the_bridge_default() -> None:
    bridge = _bridge(timeout=0.2)
    _turn(bridge, lambda b: None)
    stamp = bridge.turn_stamp()
    assert stamp["ended_by_counts"] == {"deadline": 1}
    assert stamp["timeout_source"] == ["bridge_default"] and stamp["runner"] == ["None"]


def test_an_action_landing_between_turns_is_an_orphan_whatever_its_agent_id() -> None:
    """[Δ-SF1, R3 NIT] No agent_id filter: an unbound record (agent_id None) still counts; markers do not."""
    bridge = _bridge()

    def aut(b: SimulationBridge) -> None:
        time.sleep(0.05)
        _act(b)
        time.sleep(0.01)
        b.percept_source.note_parked()

    _turn(bridge, aut, timeout=2.0)
    _act(bridge, agent_id=None)  # lands between turns
    bridge.action_sink.record_noop("marker")  # synthetic: not an orphan
    _turn(bridge, aut, timeout=2.0)
    _act(bridge)  # lands after the last turn closed: still counted at seal
    stamp = bridge.turn_stamp()
    assert stamp["orphan_actions"] == 2
    assert stamp["turns"] == 2


# ─── the runner's timeout and its source (§2, S7, Δ-N2) ─────────────────


def test_the_runner_records_the_timeout_and_its_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAXIM_SIM_AUT_TURN_TIMEOUT_S", "300")
    assert gr._aut_turn_timeout() == (300.0, "env")
    seen: dict[str, Any] = {}
    fake = SimpleNamespace(send_and_wait=lambda text, **kw: seen.update(kw) or {})
    gr._send_aut_turn(fake, "n")
    assert seen["timeout"] == 300.0 and seen["timeout_source"] == "env" and seen["runner"] == "generative"


def test_a_resolver_error_is_logged_and_reads_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime import config_loader

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("config gone")

    monkeypatch.setattr(config_loader, "resolve_setting", boom)
    calls: list[str] = []
    monkeypatch.setattr(gr, "log_swallowed_exception", lambda **kw: calls.append(kw.get("site", "")))
    assert gr._aut_turn_timeout() == (30.0, "error")
    assert calls and calls[0].endswith("_aut_turn_timeout")


# ─── pins and preflight (§1, §2, §5) ────────────────────────────────────


def _semantic_pins(**over: Any) -> dict[str, Any]:
    spec = {
        "component_index": {"model_name": "sentence-transformers/all-mpnet-base-v2", "model_revision": REV},
        "ec_similarity": {"mode": "none"},
    }
    return {"semantic_components_by_arm": {"A": {**spec, **over}}}


@pytest.mark.parametrize(
    ("over", "want"),
    [
        ({}, None),
        ({"ec_similarity": {"mode": "neural"}}, "is not one of"),
        ({"ec_similarity": {"mode": "word_lsh"}}, "is not one of"),
        ({"linguistic_encoder": {}}, "is not pinnable"),
        ({"component_index": {"model_name": "m"}}, "must name exactly"),
        ({"component_index": {"model_name": "m", "model_revision": "main"}}, "40-hex snapshot revision"),
    ],
)
def test_the_pins_refuse_a_component_set_the_shipped_aut_cannot_build(over: dict[str, Any], want: str | None) -> None:
    problems = F._pinned_semantic_problems(_semantic_pins(**over), ["A"])
    assert (problems == []) if want is None else any(want in p for p in problems), problems


def test_every_maxim_arm_needs_its_component_set() -> None:
    assert any("arm 'B'" in p for p in F._pinned_semantic_problems(_semantic_pins(), ["A", "B"]))


@pytest.mark.parametrize(
    ("pin", "ok"),
    [
        ({"timeout_s": 600, "settle_s": 3.0, "runner": "generative"}, True),
        ({"timeout_s": 2400, "settle_s": 3.0, "runner": "generative"}, False),  # resolve_setting would clamp it
        ({"timeout_s": 4, "settle_s": 3.0, "runner": "generative"}, False),
        ({"timeout_s": True, "settle_s": 3.0, "runner": "generative"}, False),
        ({"timeout_s": 600, "settle_s": 0, "runner": "generative"}, False),
        ({"timeout_s": 600, "settle_s": 3.0, "runner": "dm"}, False),
        ({"timeout_s": 600, "settle_s": 3.0}, False),
    ],
)
def test_the_turn_pins_stay_inside_the_clamp(pin: dict[str, Any], ok: bool) -> None:
    assert (F._pinned_aut_turn_problems({"aut_turn": pin}) == []) is ok


@pytest.mark.parametrize(
    "cls",
    [
        "maxim.tools.git_tools::GitDiffTool",
        "maxim.tools.git_tools::GitCommitTool",
        "maxim.tools.sandbox::ReadDataFileTool",
        "maxim.tools.sandbox::ReadOtherInstanceOutputTool",
        "maxim.tools.sandbox::ListOtherInstanceOutputsTool",
    ],
)
def test_the_pins_refuse_a_tool_that_can_reach_the_data_home(cls: str) -> None:
    assert F._pinned_tool_problems({"tools_by_arm": {"A": [[cls, "sub_aut"], ["maxim.tools.speech::Say", "aut"]]}})


def test_the_sink_reaching_list_is_the_analysis_result() -> None:
    """The fence's list must be exactly what the effect policy's call-graph analysis finds: a new process runner
    that is not listed would pass the fence (fail-open), so this fails until the fixture is updated."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_atonia_red_gates_effect_policy as policy

    reach = policy._Reach()
    found = {f"{m}::{c}" for (m, c) in policy._tool_closure() if reach.tool_class((m, c))}
    assert F.sink_reaching_classes() == frozenset(found)


def test_an_unreadable_sink_list_refuses_every_tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(F, "SINK_REACHING_PATH", tmp_path / "missing.json")
    assert F._pinned_tool_problems({"tools_by_arm": {"A": [["maxim.tools.speech::Say", "aut"]]}})


def test_the_preflight_never_probes_the_semantic_singleton() -> None:
    """semantic._get_or_load_model ignores the name after the first load, so a probe of it proves nothing."""
    assert "semantic" not in L._ENCODER_PROBE.replace("require_semantic_encoder", "")


def test_the_preflight_checks_the_loaded_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = {"model_name": "sentence-transformers/all-mpnet-base-v2", "model_revision": REV}
    answer = {spec["model_name"]: {"ok": True, "model_name": spec["model_name"], "model_revision": "f" * 40}}
    monkeypatch.setattr(L, "probe_in_child", lambda *a, **k: answer)
    assert any("loaded snapshot" in f for f in L.encoder_preflight(sys.executable, {}, component_index=[spec]))
    answer[spec["model_name"]]["model_revision"] = REV
    assert L.encoder_preflight(sys.executable, {}, component_index=[spec]) == []
    answer[spec["model_name"]] = {"ok": False, "error": "ModelLoadError: gone"}
    assert L.encoder_preflight(sys.executable, {}, component_index=[spec]) == [
        "component_index sentence-transformers/all-mpnet-base-v2: ModelLoadError: gone"
    ]


def test_the_uncontained_readers_still_name_real_tool_classes() -> None:
    """A rename would silently empty the denylist (the new name passes); each entry must resolve to a Tool subclass."""
    import importlib

    from maxim.tools.base import Tool

    for qual in F.UNCONTAINED_READERS:
        module, _, cls = qual.partition("::")
        assert issubclass(getattr(importlib.import_module(module), cls), Tool), qual


def test_the_fence_clamp_is_the_config_loaders() -> None:
    from maxim.runtime import config_loader

    assert F.AUT_TURN_TIMEOUT_CLAMP == (config_loader.AUT_TURN_TIMEOUT_MIN_S, config_loader.AUT_TURN_TIMEOUT_MAX_S)


def test_a_source_without_the_park_hook_never_settles() -> None:
    """The bridge cannot prove the AUT finished on a source with no ``parked_at``: every settle break is settle_cut."""
    bridge = _bridge()
    bridge.percept_source = SimpleNamespace()  # type: ignore[assignment]
    bridge._record_turn(
        "settle", [], end_idx=0, injected_at=0.0, timeout_s=1.0, settle_s=0.1, timeout_source="config", runner="g"
    )
    assert bridge.turn_stamp()["ended_by_counts"] == {"settle_cut": 1}


@pytest.mark.parametrize(
    "cls",
    ["maxim.tools.sandbox.ReadDataFileTool", "ReadDataFileTool", "", None, "a::b::c", "a..b::C", "m::C.", "m::Cé"],
)
def test_a_tool_class_not_in_module_class_form_is_refused(cls: Any) -> None:
    """[wire SHOULD-FIX] A dot-form name would never match the denylist or the exemption list (fail-open)."""
    assert F._forbidden_tool(cls, frozenset()) == "is not a module::Class name"


def test_the_preflight_checks_the_loaded_name_too(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = {"model_name": "all-mpnet-base-v2", "model_revision": REV}
    answer = {
        "all-mpnet-base-v2": {
            "ok": True,
            "model_name": "sentence-transformers/all-mpnet-base-v2",
            "model_revision": REV,
        }
    }
    monkeypatch.setattr(L, "probe_in_child", lambda *a, **k: answer)
    assert any("not the pinned name" in f for f in L.encoder_preflight(sys.executable, {}, component_index=[spec]))


@pytest.mark.parametrize(
    ("got", "bad"),
    [
        ({"timeout_s": 600.0, "source": "config", "settle_s": 3.0, "wait_for_park": [True, "config"]}, False),
        ({"timeout_s": 600.0, "source": "config", "settle_s": 3.0, "wait_for_park": [False, "default"]}, True),
        ({"timeout_s": 30.0, "source": "default", "settle_s": 3.0, "wait_for_park": [True, "config"]}, True),
        ({"timeout_s": 600.0, "source": "env", "settle_s": 3.0, "wait_for_park": [True, "config"]}, True),
        ({"timeout_s": 600.0, "source": "config", "settle_s": 1.0, "wait_for_park": [True, "config"]}, True),
    ],
)
def test_the_turn_preflight_halts_before_any_attempt_is_spent(
    monkeypatch: pytest.MonkeyPatch, got: Any, bad: bool
) -> None:
    monkeypatch.setattr(L, "probe_in_child", lambda *a, **k: got)
    pin = {"timeout_s": 600, "settle_s": 3.0, "runner": "generative"}
    assert bool(L.turn_preflight(sys.executable, {}, pin)) is bad


def test_the_turn_probe_runs_against_the_real_resolver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe's code really runs: a child with no config resolves the 30 s default and the bridge's own 3.0."""
    import os
    import subprocess

    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "MAXIM_DATA_HOME": str(tmp_path / "d"),
    }
    env.pop("MAXIM_SIM_AUT_TURN_TIMEOUT_S", None)
    got = L.probe_in_child(
        sys.executable, {"env": env, "cwd": str(tmp_path), "stdin": subprocess.DEVNULL}, L._TURN_PROBE
    )
    assert got == {"timeout_s": 30.0, "source": "default", "settle_s": 3.0, "wait_for_park": [False, "default"]}


def test_the_audio_orient_composite_forwards_the_park_mark() -> None:
    """[wire NIT] Under MAXIM_SIM_AUDIO_ORIENT the bridge's source is wrapped; the park mark must reach it."""
    from maxim.simulation.composite_source import CompositePerceptSource
    from maxim.simulation.conversational_source import ConversationalSource

    inner = ConversationalSource()
    comp = CompositePerceptSource([inner, SimpleNamespace(is_exhausted=lambda: False)])
    assert comp.parked_at() is None
    comp.note_parked()
    assert inner.parked_at() is not None and comp.parked_at() == inner.parked_at()


def test_a_record_landing_between_the_slice_and_the_record_is_an_orphan() -> None:
    """[exec S2] The turn's window closes at its slice's end, so a late record is counted, never lost."""
    bridge = _bridge()
    _act(bridge)  # the turn's one action, already sliced
    _act(bridge)  # lands after the slice, before the record
    bridge._record_turn(
        "settle",
        bridge.action_sink.actions[:1],
        end_idx=1,
        injected_at=0.0,
        timeout_s=1.0,
        settle_s=0.1,
        timeout_source="config",
        runner="g",
    )
    assert bridge.turn_stamp()["orphan_actions"] == 1


@pytest.mark.parametrize("by_arm", [None, [], {"A": "maxim.tools.speech::Say"}, {"A": 3}])
def test_malformed_tool_pins_are_refused_not_raised(by_arm: Any) -> None:
    assert F._pinned_tool_problems({"tools_by_arm": by_arm})


def test_a_sub_aut_allowance_does_not_clear_the_class_in_the_aut_registry() -> None:
    """[ea, B4c] Pins are (class, registry) pairs."""
    pins = {"tools_by_arm": {"B": [["maxim.tools.speech::Say", "sub_aut"]]}}
    assert F._allowed_pairs(pins, "B") == {("maxim.tools.speech::Say", "sub_aut")}


@pytest.mark.parametrize(
    "entry", ["maxim.tools.speech::Say", ["maxim.tools.speech::Say"], ["maxim.tools.speech::Say", "cloud"]]
)
def test_a_tool_pin_must_be_a_class_registry_pair(entry: Any) -> None:
    assert F._pinned_tool_problems({"tools_by_arm": {"A": [entry]}})


def test_a_waiting_bridge_holds_the_turn_until_the_loop_parks() -> None:
    """[owner 2026-12-17] With wait_for_park on, a turn whose AUT keeps working past the settle window is not cut:
    it ends settled once the loop parks, with both actions in the turn."""
    bridge = _bridge(settle=0.05)
    bridge._wait_for_park = True

    def aut(b: SimulationBridge) -> None:
        time.sleep(0.05)
        _act(b)
        time.sleep(0.4)  # still working well past the 0.05 s settle window
        _act(b)
        time.sleep(0.02)
        b.percept_source.note_parked()

    _turn(bridge, aut, timeout=2.0)
    stamp = bridge.turn_stamp()
    assert stamp["ended_by_counts"] == {"settled": 1} and stamp["actions_per_turn"] == [2]
    assert stamp["wait_for_park"] == [True] and stamp["orphan_actions"] == 0


def test_a_waiting_bridge_still_ends_at_the_deadline() -> None:
    bridge = _bridge(settle=0.05, timeout=0.5)
    bridge._wait_for_park = True

    def aut(b: SimulationBridge) -> None:
        time.sleep(0.05)
        _act(b)  # then never parks

    _turn(bridge, aut)
    assert bridge.turn_stamp()["ended_by_counts"] == {"deadline": 1}


def test_wait_for_park_is_config_only_and_off_by_default() -> None:
    from maxim.runtime import config_loader

    assert "sim.aut_turn_wait_for_park" in config_loader.SETTABLE_FIELDS
    assert "sim.aut_turn_wait_for_park" not in config_loader._FIELD_TO_ENV
    assert config_loader.resolve_setting("sim.aut_turn_wait_for_park") == (False, "default")
    assert _bridge()._wait_for_park is False


@pytest.mark.parametrize(
    "cls",
    [
        "maxim.simulation.tools::SpawnSubSimulationTool",  # narrator, every run, records Effect.ALL
        "maxim.simulation.tools::SendMessageTool",
        "maxim.embodiment.tool_bridge::ModulatorAffordanceTool",  # the AUT's own affordance tool, Effect.ALL
        "maxim.embodiment.tool_bridge::SensorReadTool",
    ],
)
def test_a_tool_declaring_all_for_its_collaborators_is_not_refused(cls: str) -> None:
    """Effect.ALL is not the data-home property: refusing it refused every row (build note, §5)."""
    assert F._forbidden_tool(cls, F.sink_reaching_classes()) is None


def _row_tool(cls: str, registry: str, effects: list[str]) -> list[str]:
    tool = {"class": cls, "registry": registry, "backend_kind": "sim", "effects": effects}
    pins = {"tools_by_arm": {"A": [[cls, registry]]}, "tools_without_backend": []}
    return F._check_tools({"arm": "A"}, [tool], pins)


@pytest.mark.parametrize(
    ("cls", "registry"),
    [
        (
            "maxim.tools.sandbox::ExecuteSandboxScriptTool",
            "aut",
        ),  # runs through a collaborator: the sink list misses it
        ("maxim.tools.sandbox::ExecuteSandboxScriptTool", "sub_aut"),
        ("maxim.simulation.tools::SendMessageTool", "aut"),  # reviewed under narrator only
        ("maxim.embodiment.tool_bridge::ModulatorAffordanceTool", "sub_aut"),
    ],
)
def test_an_unreviewed_all_effect_tool_is_refused(cls: str, registry: str) -> None:
    """[delta B2] ALL is the sound side: the call-graph list is a lower bound."""
    assert any("records Effect.ALL" in r for r in _row_tool(cls, registry, sorted(F.EFFECT_ALL_NAMES)))


@pytest.mark.parametrize("pair", sorted(F.ALL_EFFECT_REVIEWED))
def test_a_reviewed_all_effect_pair_passes(pair: tuple[str, str]) -> None:
    assert _row_tool(pair[0], pair[1], sorted(F.EFFECT_ALL_NAMES)) == []


def test_the_fence_effect_names_are_maxims_own() -> None:
    from maxim.tools.base import Effect, effect_names

    assert F.EFFECT_ALL_NAMES == frozenset(effect_names(Effect.ALL))


def test_every_reviewed_all_pair_names_a_real_tool_that_records_all() -> None:
    """A rename or a narrowed effect must reopen the review, never pass silently."""
    import importlib

    from maxim.tools.base import Tool, effect_names, effect_of

    for cls_name, _registry in F.ALL_EFFECT_REVIEWED:
        module, _, name = cls_name.partition("::")
        cls = getattr(importlib.import_module(module), name)
        assert issubclass(cls, Tool), cls_name
        assert frozenset(effect_names(effect_of(object.__new__(cls)))) == F.EFFECT_ALL_NAMES, cls_name


def test_the_class_form_matches_b4cs_producer() -> None:
    """ea's B4c stamp checks the same regex; a nested qualname and a stub's exported qualname pass."""
    for ok in ("maxim.tools.reachy_stubs::NoOpFocusOnSound", "maxim.simulation.tools::Outer.Inner"):
        assert F._TOOL_CLASS.fullmatch(ok), ok
    assert F._TOOL_CLASS.pattern == r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*::[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
