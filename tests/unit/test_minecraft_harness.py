"""Guards for 1.1.4 PR 4 — the two-AUT-one-world harness and the ship gate.

The gate, executable and non-vacuous (D64's lesson): the reduced end-to-end
smoke runs the REAL `run_agentic_loop` (substrate-primary, no LLM in the
action path) for two full AUTs against one `FakeBridgeServer`, then asserts
world-modality EC nodes exist on the LIVE store AND in the ec.json the FULL
close persisted. Plus: the consolidation/aut-mode pin on the kwargs
`run_minecraft_aut` hands the loop (recorded at the loop, the exact call the
harness makes — not a hand-composed sequence), the staleness gate, and the
D77 acquisition fix.
"""

from __future__ import annotations

import threading
import time

from maxim.simulation.minecraft_harness import (
    FakeBridgeServer,
    MinecraftSyncPump,
    build_minecraft_aut,
    run_minecraft_aut,
    smoke_verdict,
    verdict_is_green,
)
from tests.policy_helpers import TEST_POLICY


class TestLoopKwargsPins:
    @staticmethod
    def _recorded(tmp_path, monkeypatch, **run):
        """What ``run_minecraft_aut`` hands the loop, recorded at ``agent_loop.run_agentic_loop`` (#1840). Each bio
        component is its own sentinel, so dropping one to ``None`` fails the identity pins (PR 5 review)."""
        from maxim.agents import maxim_agent
        from maxim.runtime import agent_loop

        class _Stub:
            pass

        class _Agent:  # the real wire_memory_hub calls into the hub; the pin needs only the hub it was handed
            memory_hub = None

            def __init__(self, **_: object) -> None:
                pass

            def wire_memory_hub(self, hub: object) -> None:
                self.memory_hub = hub

            def stop_plan_threads(self, **_: object) -> bool:
                stopped.append(self)
                return True

        stopped: list[object] = []
        aut = _Stub()
        aut.agent_id = "pin"
        aut.executor = _Stub()
        aut.executor.registry = object()  # the voice ceiling's resolver reads it (#1729)
        aut.percept_source = object()
        aut.bio = _Stub()
        hub = _Stub()
        hub.hippocampus = object()  # run_loop_stack checks hippocampus is memory_hub.hippocampus (#1858 R1)
        aut.bio.pain_bus, aut.bio.memory_hub, aut.bio.hippocampus = object(), hub, hub.hippocampus
        # #1858 PR B: the stack's pipeline and gate reach the loop; it builds no DN (#1949)
        aut.bio.bio_enrichment_pipeline, aut.bio.thought_gate = object(), object()
        aut.bio.default_network = None
        aut.bio.on_session_end = lambda: None
        aut.persistence_dir = str(tmp_path / "aut")
        calls: list[dict] = []
        monkeypatch.setattr(maxim_agent, "MaximAgent", _Agent)
        monkeypatch.setattr(agent_loop, "run_agentic_loop", lambda **kw: calls.append(kw))
        run_minecraft_aut(aut, max_steps=5, target_hz=2.0, **run)
        (kwargs,) = calls
        # The agent is built per run, so its plan writers end with the run (#1263)
        assert stopped == [kwargs["agent"]], "run_minecraft_aut left its agent's plan writers running"
        return aut, kwargs

    def test_the_runs_absent_components_are_stored_on_the_aut(self, tmp_path, monkeypatch):
        """#1858 R4: every Minecraft absence is a stated omission, so the run records an empty list, and
        ``run_minecraft_aut`` copies it onto the AUT (a present key: ``[]``, not the unknown ``None``)."""
        aut, kwargs = self._recorded(tmp_path, monkeypatch)
        assert aut.loop_components_absent == []
        assert kwargs["state"].data["maxim_runtime"]["loop_components_absent"] == []
        # owner decision 2026-12-05: the stated omissions ride beside it; after #1858 PR B, the DN and trigger (#1949)
        omitted = ["default_network", "imagination_trigger"]
        assert aut.loop_components_omitted == omitted
        assert kwargs["state"].data["maxim_runtime"]["loop_components_omitted"] == omitted

    def test_the_stacks_pipeline_and_gate_reach_the_loop(self, tmp_path, monkeypatch):
        """#1858 PR B: the enrichment pipeline and thought gate the loop gets are the stack's own, by identity (a stub
        dropped to ``None`` or swapped for another object fails); no DefaultNetwork (#1949)."""
        aut, kwargs = self._recorded(tmp_path, monkeypatch)
        for name in ("bio_enrichment_pipeline", "thought_gate"):
            assert kwargs[name] is getattr(aut.bio, name), name
        assert kwargs["default_network"] is None

    def test_consolidation_full_and_substrate_primary_are_pinned(self, tmp_path, monkeypatch):
        """The ship gate's second half: the HARNESS passes consolidation=full
        — pinned on the kwargs the harness's own loop call passes."""
        aut, kwargs = self._recorded(tmp_path, monkeypatch)
        assert kwargs["consolidation"] == "full"
        # #1264: the loop's state file stays in the AUT's own home, never the operator's data home
        assert kwargs["state_home"] == aut.persistence_dir
        # AUTONOMOUS (orchestrator parity): PLANNING never executes a substrate proposal
        from maxim.agents.autonomy import AutonomyLevel

        assert kwargs["autonomy_controller"].current_level == AutonomyLevel.AUTONOMOUS
        # the optional telemetry writer reaches the loop as given, the loop's own default (None) otherwise
        assert kwargs["substrate_telemetry"] is None
        telemetry = object()
        _, with_t = self._recorded(tmp_path, monkeypatch, substrate_telemetry=telemetry)
        assert with_t["substrate_telemetry"] is telemetry
        assert kwargs["aut_mode"] == "substrate-primary"

    def test_every_other_loop_argument_is_the_loops_default(self, tmp_path, monkeypatch):
        """#1840: the explicit call states the harness's set and nothing more (owner Q1: the same components as
        the pre-migration ``**_loop_kwargs`` call, which left everything else to the loop's defaults)."""
        from tests.unit.test_loop_stack_api_cli_equivalence import _assert_rest_is_default

        aut, kwargs = self._recorded(tmp_path, monkeypatch)
        harness = {
            "aut_mode",
            "autonomy_controller",
            "percept_source",
            "response_policy",
            "pain_bus",
            "memory_hub",
            "hippocampus",
            "bio_enrichment_pipeline",
            "thought_gate",
            "max_steps",
            "stop_event",
            "target_hz",
            "consolidation",
            "state_home",
        }
        positionals = {"agent", "environment", "state", "memory", "decision_engine", "executor"}
        assert kwargs["executor"] is aut.executor and kwargs["percept_source"] is aut.percept_source
        assert kwargs["pain_bus"] is aut.bio.pain_bus and kwargs["hippocampus"] is aut.bio.hippocampus
        assert kwargs["memory_hub"] is aut.bio.memory_hub and kwargs["agent"].memory_hub is aut.bio.memory_hub
        assert kwargs["response_policy"] is None and kwargs["max_steps"] == 5 and kwargs["target_hz"] == 2.0
        _assert_rest_is_default(kwargs, harness | positionals)


class TestStalenessGate:
    def test_pump_refuses_stale_snapshots(self):
        class _StaleClient:
            def state_age_s(self):
                return 99.0

        class _Backend:
            def __init__(self):
                self.calls = 0

            def sync_world_sensors(self):
                self.calls += 1
                return 1

        class _Aut:
            agent_id = "stale_test"
            client = _StaleClient()
            backend = _Backend()

        pump = MinecraftSyncPump(_Aut(), interval_s=0.01, max_state_age_s=5.0)
        pump.start()
        time.sleep(0.15)
        pump.stop()
        assert pump.stale_skips > 0
        assert _Aut.backend.calls == 0, "a stale snapshot must never reach the substrate"


class TestD77AcquisitionRegeneration:
    def test_picked_up_breads_eat_still_applies_self_effect(self, tmp_path):
        """D77 guard: after acquisition regenerates the item's tools, the
        replacement eat tool's self_effect must still write to the agent
        body (it was dead — regeneration omitted embodiment=)."""
        import yaml

        from maxim.embodiment.body import Embodiment
        from maxim.embodiment.entity_map import EntityMap
        from maxim.embodiment.spec import _parse_entity
        from maxim.tools.registry import ToolRegistry
        from maxim.utils.paths import bundled_data

        body = _parse_entity(
            {
                "name": "agent_body",
                "sensors": {"food": {"range": [0, 20], "initial": 10}},
            }
        )
        embodiment = Embodiment(body, agent_id="d77_test")

        bread_spec = yaml.safe_load((bundled_data() / "components" / "items" / "minecraft_bread.yaml").read_text())
        bread = _parse_entity(dict(bread_spec["entity"]))

        registry = ToolRegistry()
        entity_map = EntityMap()
        entity_map.register(bread)

        # D79 fold: a real Executor with the collaborators as declared
        # constructor fields — the old `_Ex` duck stashed `_entity_map` by
        # hand, which is exactly the assignment NOTHING in production ever
        # made (the takes-but-does-not-stash class this test now pins the
        # fix for).
        from maxim.runtime.executor import Executor

        ex = Executor(registry, policy=TEST_POLICY, embodiment=embodiment, entity_map=entity_map)
        ex._handle_entity_acquisition({"entity_acquired": "minecraft_bread"})
        eat = registry.get("minecraft_bread_eat_bread")
        assert eat is not None, "acquisition must register the item's tools"
        before = body.vital_metrics["food"]
        out = eat.execute()
        assert out.success
        assert body.vital_metrics["food"] > before, (
            "the regenerated eat tool's self_effect is dead — D77 (regeneration without embodiment=)"
        )
        assert bread.vital_metrics["portions"] == 4.0


class TestReducedEndToEndSmoke:
    # Deliberately NOT slow-marked: ~5s, and this IS the 1.1.4 ship gate —
    # a gate in the nightly-only lane is a gate that mostly does not run
    # (D65's shape).

    """THE 1.1.4 ship gate, reduced: two full AUTs, one fake world, real
    agent loops, substrate-primary, full close — then the non-vacuous
    verdict on live AND persisted world nodes."""

    def test_two_aut_smoke_is_green_and_non_vacuous(self, tmp_path, monkeypatch):
        from maxim.utils.paths import _reset_caches

        monkeypatch.chdir(tmp_path)  # a scratch CWD (data/short_term_memory still lands here); no state file (#1264)
        monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data_home"))  # to prove nothing lands there either
        _reset_caches()
        server = FakeBridgeServer(seed=42, state_interval_s=0.05)
        auts = []
        pumps = []
        close_calls: dict[str, dict[str, int]] = {}
        try:
            for name in ("aut_a", "aut_b"):
                aut = build_minecraft_aut(
                    agent_id=name,
                    bridge_port=server.port,
                    persistence_dir=str(tmp_path / name),
                    action_timeout_s=2.0,
                )
                # RUNTIME close-flavor discriminator (architecture-lens
                # review): on_session_end_lightweight ALSO writes ec.json,
                # so the persisted-nodes assertion alone cannot tell the
                # flavors apart — this observes which closer actually ran,
                # pinning the loop->_end_bio_session seam no other test
                # covers.
                counts = {"full": 0, "lightweight": 0}
                close_calls[name] = counts
                hub = aut.bio.memory_hub
                real_full = hub.on_session_end
                real_light = hub.on_session_end_lightweight

                def _full(*a, _c=counts, _f=real_full, **k):
                    _c["full"] += 1
                    return _f(*a, **k)

                def _light(*a, _c=counts, _f=real_light, **k):
                    _c["lightweight"] += 1
                    return _f(*a, **k)

                hub.on_session_end = _full
                hub.on_session_end_lightweight = _light
                auts.append(aut)
                pump = MinecraftSyncPump(aut, interval_s=0.05, max_state_age_s=5.0)
                pump.start()
                pumps.append(pump)

            threads = [
                threading.Thread(
                    # 60 steps (not 30): the gained N=16 channel legitimately
                    # CONCENTRATES (~4 clusters vs the 6-sensor body's ~12),
                    # so a contended loop needs more proposal ticks to clear
                    # the >=2 change-driven bar — widen the run, never the gate.
                    target=run_minecraft_aut,
                    kwargs={"aut": a, "max_steps": 60, "target_hz": 8.0},
                )
                for a in auts
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60.0)
                assert not t.is_alive(), "an AUT loop failed to finish"
        finally:
            for p in pumps:
                p.stop()
            for a in auts:
                a.client.close()
            server.close()

        for aut, pump in zip(auts, pumps):
            verdict = smoke_verdict(aut, pump)
            # THE gate, via the one shared function the CLI also uses. Its
            # liveness half exists because the executor lens DEMONSTRATED
            # the node counts alone go green with the pumps never started
            # (the body's non-neutral initials mint one static encode).
            assert verdict_is_green(verdict), f"{verdict}: the smoke gate is RED"
            assert verdict["ec_json_exists"], f"{verdict}: the close never persisted the EC"
        for name, counts in close_calls.items():
            assert counts["full"] >= 1, f"{name}: the FULL close never ran ({counts})"
            assert counts["lightweight"] == 0, (
                f"{name}: the session took the LIGHTWEIGHT close ({counts}) — "
                "the harness's consolidation='full' did not reach _end_bio_session"
            )
        # #1264: each AUT's loop kept ONE state file, in its own home; none landed under the CWD or the data home.
        from pathlib import Path

        from maxim.utils.paths import data_home

        for aut in auts:
            assert len(list(Path(aut.persistence_dir).glob("runtime_state/*/state_*.json"))) == 1, aut.agent_id
        # (Not ``data/`` as a whole: ``data/short_term_memory`` is another CWD-relative writer, outside #1264.)
        assert not list(tmp_path.glob("data/agents/*/runtime/state_*.json"))
        assert list(data_home().glob("runtime_state/*/state_*.json")) == []

    def test_dead_world_feed_is_red(self, tmp_path, monkeypatch):
        """The executor lens's vacuity demonstration, pinned as a negative
        control: pumps never started -> the gate must be RED even though a
        static-initials encode mints a node or two."""
        monkeypatch.chdir(tmp_path)
        server = FakeBridgeServer(seed=7, state_interval_s=0.05)
        aut = None
        try:
            aut = build_minecraft_aut(
                agent_id="dead_feed",
                bridge_port=server.port,
                persistence_dir=str(tmp_path / "dead_feed"),
                action_timeout_s=2.0,
            )
            pump = MinecraftSyncPump(aut, interval_s=0.05)  # NEVER started
            run_minecraft_aut(aut, max_steps=15, target_hz=8.0)
            verdict = smoke_verdict(aut, pump)
            assert not verdict_is_green(verdict), (
                f"{verdict}: a dead world feed must not smoke GREEN (the vacuity the review demonstrated)"
            )
        finally:
            if aut is not None:
                aut.client.close()
            server.close()

    def test_two_runs_on_one_aut_record_what_each_ran(self, tmp_path, monkeypatch):
        """#1858 PR B review: scripts run several loops on one AUT (Exp 58's pre/post probe, water_trial's windows,
        r3_pilot), and ``run_minecraft_aut`` ends each with the stack's session end. Each run gets the stack's
        pipeline and gate, the second as the first, and records the same composition; the stack holds no DN that a
        per-run session end could close (``run_loop_stack`` refuses a closed one, R1)."""
        monkeypatch.chdir(tmp_path)
        server = FakeBridgeServer(seed=11, state_interval_s=0.05)
        aut = None
        try:
            aut = build_minecraft_aut(
                agent_id="two_runs",
                bridge_port=server.port,
                persistence_dir=str(tmp_path / "two_runs"),
                action_timeout_s=2.0,
            )
            assert aut.bio.default_network is None
            assert aut.bio.bio_enrichment_pipeline is not None and aut.bio.thought_gate is not None
            for _ in range(2):
                aut.loop_components_absent = aut.loop_components_omitted = None
                run_minecraft_aut(aut, max_steps=3, target_hz=8.0)
                assert aut.loop_components_absent == []
                assert aut.loop_components_omitted == ["default_network", "imagination_trigger"]
        finally:
            if aut is not None:
                aut.client.close()
            server.close()


class TestBodyFakeLockstep:
    def test_fake_snapshot_covers_every_declared_world_sensor(self):
        """The L11 lockstep: the fake's snapshot keys must cover the body's
        declared modality:world set exactly — a fake that drifts under the
        body silently starves sensors in the CI smoke, and one that grows
        past it emits keys the backend ignores."""
        import yaml

        from maxim.utils.paths import bundled_data

        spec = yaml.safe_load((bundled_data() / "components" / "bodies" / "minecraft_player.yaml").read_text())
        declared = {
            name
            for name, sd in spec["entity"]["sensors"].items()
            if isinstance(sd, dict) and sd.get("modality") == "world"
        }
        assert len(declared) >= 13, "the L11 re-measure needs the channel above the ~12 safe band"
        fake = FakeBridgeServer(seed=1)
        try:
            snap = fake._snapshot()
        finally:
            fake.close()
        assert set(snap) == declared, (
            f"fake/body drift: fake-only={set(snap) - declared} body-only={declared - set(snap)}"
        )


class TestL11AnalyzerOnSyntheticTrace:
    def test_analyzer_produces_both_arms_and_a_verdict(self, tmp_path):
        """The frozen analyzer end to end on a synthetic mini-trace with
        REALISTIC capture timing (the review round caught the first draft
        encoding ideal timing the real capture never produces): the event
        line carries the ts of the PRE-event snapshot, and the changed
        state lands in the NEXT snapshot — exactly how capture() writes.
        Numbers here are not evidence; the shape and the timing are."""
        import importlib.util
        import json as _json
        import random
        from datetime import datetime, timedelta, timezone
        from pathlib import Path as _P

        spec = importlib.util.spec_from_file_location(
            "l11r", str(_P(__file__).resolve().parents[2] / "scripts" / "l11_real_trace_remeasure.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        rng = random.Random(3)
        t0 = datetime.now(timezone.utc)
        base = {
            "health": 20.0,
            "food": 20.0,
            "saturation": 10.0,  # fed = bridge clamp = body rest
            "oxygen": 20.0,
            "light_level": 7.0,
            "y_altitude": 64.0,
            "nearest_hostile_dist": 64.0,
            "hostile_count": 0.0,
            "nearest_player_dist": 64.0,
            "distance_from_spawn": 2.0,
            "speed": 0.0,
            "on_ground": 1.0,
            "is_raining": 0.0,
            "is_in_water": 0.0,
            "xp_level": 0.0,
            "look_pitch": 0.0,
            "time_of_day": 0.6,
        }
        event_at = {
            100: "damage",
            200: "spawn",
            300: "damage",
            400: "spawn",
            470: "damage",
            500: "spawn",
            530: "damage",
            560: "spawn",
            590: "damage",
        }
        trace = tmp_path / "trace.jsonl"
        with trace.open("w") as f:
            f.write(_json.dumps({"kind": "header", "ts": t0.isoformat()}) + "\n")
            excited = 0
            for i in range(650):
                ts = (t0 + timedelta(seconds=0.5 * i)).isoformat()
                state = {k: v + rng.gauss(0, 0.005 * (abs(v) + 1)) for k, v in base.items()}
                if excited > 0:
                    # post-event world: the changed values PERSIST a few frames
                    state["health"] = 6.0 + rng.gauss(0, 0.1)
                    state["nearest_hostile_dist"] = 2.0 + rng.gauss(0, 0.1)
                    state["hostile_count"] = 4.0
                    excited -= 1
                f.write(_json.dumps({"kind": "snapshot", "ts": ts, "state": state}) + "\n")
                if i in event_at:
                    # capture() stamps the drain with the SAME clock as the
                    # snapshot it just wrote — the pre-event push
                    f.write(_json.dumps({"kind": "event", "ts": ts, "event_kind": event_at[i], "text": "x"}) + "\n")
                    excited = 4
        out = tmp_path / "verdict.json"

        class _A:
            pass

        a = _A()
        a.trace = str(trace)
        a.json = str(out)
        a.allow_dirty = True  # synthetic shape test, not evidence
        rc = mod.analyze(a)
        assert rc == 0
        verdict = _json.loads(out.read_text())
        for arm in ("A4", "A0"):
            for key in ("stability", "separation", "discrimination", "primary_min", "clusters"):
                assert key in verdict["result"][arm]
        assert verdict["result"]["decision"]["verdict"] in (
            "retired-eligible",
            "mitigation-confirmed",
            "not-confirmed",
            "refuted-blind",
        )
        assert verdict["result"]["apparatus"]["resolved_onsets"] >= 8

    def test_analyzer_refuses_a_trace_with_no_resolvable_onsets(self, tmp_path):
        """The review round's demonstrated gap, pinned: events past the last
        snapshot resolve to no onset and must REFUSE (exit 4), never
        zero-fill into a verdict."""
        import importlib.util
        import json as _json
        from datetime import datetime, timedelta, timezone
        from pathlib import Path as _P

        spec = importlib.util.spec_from_file_location(
            "l11r2", str(_P(__file__).resolve().parents[2] / "scripts" / "l11_real_trace_remeasure.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        t0 = datetime.now(timezone.utc)
        base = {
            "health": 20.0,
            "food": 20.0,
            "saturation": 10.0,  # fed = bridge clamp = body rest
            "oxygen": 20.0,
            "light_level": 7.0,
            "y_altitude": 64.0,
            "nearest_hostile_dist": 64.0,
            "hostile_count": 0.0,
            "nearest_player_dist": 64.0,
            "distance_from_spawn": 2.0,
            "speed": 0.0,
            "on_ground": 1.0,
            "is_raining": 0.0,
            "is_in_water": 0.0,
            "xp_level": 0.0,
            "look_pitch": 0.0,
            "time_of_day": 0.6,
        }
        trace = tmp_path / "trace.jsonl"
        with trace.open("w") as f:
            for i in range(620):
                ts = (t0 + timedelta(seconds=0.5 * i)).isoformat()
                f.write(_json.dumps({"kind": "snapshot", "ts": ts, "state": dict(base)}) + "\n")
            for j in range(10):  # all AFTER the last snapshot: zero onsets
                ts = (t0 + timedelta(seconds=400 + j)).isoformat()
                f.write(
                    _json.dumps({"kind": "event", "ts": ts, "event_kind": "damage" if j % 2 else "spawn", "text": "x"})
                    + "\n"
                )

        class _A:
            pass

        a = _A()
        a.trace = str(trace)
        a.json = str(tmp_path / "v.json")
        a.allow_dirty = True
        import pytest as _pytest

        with _pytest.raises(SystemExit) as exc:
            mod.analyze(a)
        assert exc.value.code == 4


def test_the_fake_bridge_ends_a_connection_when_the_client_hangs_up():
    """#1645: the hang-up return had no direct test; it ran only when a test's client happened to close first."""
    import socket
    import threading

    srv = FakeBridgeServer(state_interval_s=0.05)
    a, b = socket.socketpair()
    try:
        t = threading.Thread(target=srv._serve, args=(a,), daemon=True)
        t.start()
        b.shutdown(socket.SHUT_WR)  # the client hangs up its side; it can still read
        t.join(timeout=5)
        assert not t.is_alive(), "_serve must return when recv reads end-of-stream"
    finally:
        srv.close()
        a.close()
        b.close()


def test_smoke_verdict_reports_the_loops_absent_components_and_null_when_unknown(tmp_path):
    """#1858 R4: the verdict carries what the loop ran without; ``None`` (never ``[]``) when no loop wrote it."""
    from types import SimpleNamespace

    from maxim.simulation.minecraft_harness import MinecraftAut

    def _aut(**extra: object) -> MinecraftAut:
        return MinecraftAut(
            agent_id="v",
            persistence_dir=str(tmp_path),
            bio=SimpleNamespace(ec=SimpleNamespace(_substrate_nodes={})),
            client=SimpleNamespace(state_age_s=lambda: 0.0),
            **extra,
        )

    unknown = smoke_verdict(_aut())
    assert unknown["loop_components_absent"] is None and unknown["loop_components_omitted"] is None
    known = smoke_verdict(_aut(loop_components_absent=["default_network"], loop_components_omitted=["thought_gate"]))
    assert known["loop_components_absent"] == ["default_network"]
    assert known["loop_components_omitted"] == ["thought_gate"]


def test_run_minecraft_aut_records_unknown_when_the_loop_refuses_before_the_write(tmp_path, monkeypatch):
    """A gate breach (R1-R3) raises before the record is written: the AUT then says ``None`` ("unknown")."""
    from maxim.runtime import bootstrap
    from maxim.simulation import minecraft_harness as MH

    def _refuse(**_kw: object) -> None:
        raise ValueError("run_loop_stack: refused")

    monkeypatch.setattr(bootstrap, "run_loop_stack", _refuse)
    aut = MH.MinecraftAut(
        agent_id="u",
        persistence_dir=str(tmp_path),
        bio=type(
            "B",
            (),
            dict.fromkeys(
                ("memory_hub", "hippocampus", "pain_bus", "bio_enrichment_pipeline", "thought_gate", "default_network")
            ),
        )(),
        executor=None,
        percept_source=None,
    )
    aut.bio.on_session_end = lambda: None
    aut.loop_components_absent = ["stale"]
    aut.loop_components_omitted = ["stale"]
    import pytest

    with pytest.raises(ValueError, match="refused"):
        MH.run_minecraft_aut(aut, max_steps=1)
    assert aut.loop_components_absent is None and aut.loop_components_omitted is None
