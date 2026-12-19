"""Tests for maxim.runtime.agent_factory + agent_pool — multi-agent infrastructure."""

from __future__ import annotations

import threading

import pytest

from maxim.runtime.agent_factory import AgentConfig, AgentFactory, AgentInstance
from maxim.runtime.agent_pool import AgentPool, TurnResult
from tests.policy_helpers import TEST_POLICY, policy_for


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def factory(tmp_path):
    """Create an AgentFactory with temp data directory."""
    return AgentFactory(base_data_dir=tmp_path / "agents")


@pytest.fixture
def guard_config():
    return AgentConfig(
        agent_id="npc_guard",
        role="npc",
        personality="A stern town guard.",
        remembers=True,
        learns=True,
        policy=None,
    )


@pytest.fixture
def merchant_config():
    return AgentConfig(
        agent_id="npc_merchant",
        role="npc",
        personality="A shrewd merchant.",
        remembers=True,
        learns=False,
        policy=None,
    )


# ---------------------------------------------------------------------------
# AgentConfig
# ---------------------------------------------------------------------------


class TestAgentConfig:
    def test_defaults(self):
        cfg = AgentConfig(agent_id="test", policy=None)
        assert cfg.role == "npc"
        assert cfg.remembers is True
        assert cfg.learns is True
        assert cfg.policy is None
        assert cfg.personality is None

    def test_custom_config(self):
        from maxim.agents.permissions import AgentPermissions

        cfg = AgentConfig(
            agent_id="pc",
            role="pc",
            model_profile="large",
            policy=policy_for(AgentPermissions(tool_allow=frozenset({"speak", "fight"}))),
            personality="A brave warrior.",
        )
        assert cfg.role == "pc"
        assert cfg.model_profile == "large"
        assert cfg.policy.permissions.can_invoke_tool("speak")[0] is True
        assert cfg.policy.permissions.can_invoke_tool("bash")[0] is False

    def test_dead_tool_whitelist_field_is_gone(self):
        """1.0-1.1.2 ``tool_whitelist`` was written to ``ToolRegistry.
        _tool_whitelist`` and read by nothing. It must not come back as a
        silent no-op: the restriction is ``policy``."""
        from dataclasses import fields

        assert "tool_whitelist" not in {f.name for f in fields(AgentConfig)}
        with pytest.raises(TypeError):
            AgentConfig(agent_id="x", tool_whitelist={"speak"}, policy=None)  # type: ignore[call-arg]

    @pytest.mark.parametrize("bad", ["team:alpha", "a\x1fb", ""])
    def test_agent_id_with_a_key_separator_is_refused(self, bad):
        """``reward_bias`` keys split on ``:`` and the composite keys on ``\\x1f``, so NAc refuses such an
        id on every write (``nac._require_reward_bias_agent_id``). Accepting it here built an agent whose
        every credit write raised, and the reaction path logged that only at DEBUG."""
        from maxim.exceptions import InvalidAgentIdError

        with pytest.raises(InvalidAgentIdError, match="agent_id"):
            AgentConfig(agent_id=bad, policy=None)

    def test_create_agent_refuses_a_colon_name_before_building_a_home(self, tmp_path):
        import maxim
        from maxim.exceptions import InvalidAgentIdError

        with pytest.raises(InvalidAgentIdError, match="agent_id"):
            maxim.create.agent("team:alpha", persistence_dir=str(tmp_path / "home"))
        assert not (tmp_path / "home").exists()

    def test_build_bio_stack_refuses_a_colon_id_without_an_agent_config(self, tmp_path):
        """The Minecraft harness, the robot runtime and the scripts name an agent through
        ``build_bio_stack(agent_id=)`` with no ``AgentConfig``; the same rule holds there."""
        from maxim.exceptions import InvalidAgentIdError
        from maxim.runtime.bio_stack import build_bio_stack

        with pytest.raises(InvalidAgentIdError, match="build_bio_stack"):
            build_bio_stack(agent_id="team:alpha", persistence_dir=tmp_path / "home")
        assert not (tmp_path / "home").exists()

    def test_one_agent_id_rule_for_nac_and_hivemind(self):
        """NAc owns the key format, so the rule is defined once there and hivemind re-exports it."""
        from maxim.decisions import nac
        from maxim.hivemind import entry_index, merge

        assert entry_index.is_agent_id is nac.is_agent_id
        assert merge.NAC_KEY_SEP is nac.NAC_KEY_SEP
        with pytest.raises(ValueError, match="agent_id"):
            nac.NAc().credit_node("x\x1fy", "node", 0.5)


# ---------------------------------------------------------------------------
# AgentFactory
# ---------------------------------------------------------------------------


class TestAgentFactory:
    def test_create_agent_returns_instance(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        assert isinstance(instance, AgentInstance)
        assert instance.agent_id == "npc_guard"
        assert instance.role == "npc"

    def test_creates_hippocampus_when_remembers(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        assert instance.hippocampus is not None

    def test_skips_hippocampus_when_not_remembers(self, owned, factory):
        cfg = AgentConfig(agent_id="forgetful", remembers=False, policy=None)
        instance = owned(factory.create_agent(cfg))
        assert instance.hippocampus is None

    @pytest.mark.parametrize("on_corrupt", ["warn", "raise"])
    @pytest.mark.parametrize(("remembers", "learns"), [(False, True), (True, False)])
    def test_a_deliberate_no_hub_agent_reports_no_corruption(
        self, owned, factory, caplog, remembers, learns, on_corrupt
    ):
        """#1522: an agent without a Hippocampus or a NAc is a configuration, not a failure. The hub needs both, so
        none is built, and nothing is reported as corrupt (under "raise" that report refused to build the agent)."""
        import logging

        cfg = AgentConfig(
            agent_id=f"no_hub_{int(remembers)}{int(learns)}_{on_corrupt}",
            remembers=remembers,
            learns=learns,
            on_corrupt=on_corrupt,
            policy=None,
        )
        with caplog.at_level(logging.WARNING, logger="maxim"):
            instance = owned(factory.create_agent(cfg))
        assert instance.memory_hub is None
        assert (instance.hippocampus is not None) is remembers and (instance.nac is not None) is learns
        assert "memory_hub" not in caplog.text, caplog.text

    @pytest.mark.parametrize("on_corrupt", ["warn", "raise"])
    def test_a_no_hub_agent_never_reads_the_hub_stores_files(self, factory, on_corrupt):
        """#1522 (the review rounds' audit): SCN and EC are only the hub's stores, so an agent with no hub builds and
        reads neither. A bad ec.json beside a learns-only agent is not its file: under "raise" the agent still builds,
        and under "warn" nothing is copied aside and its NAc is not reset beside an EC it never uses (it was, on every
        load)."""
        cfg = AgentConfig(
            agent_id=f"no_hub_stale_ec_{on_corrupt}", remembers=False, learns=True, on_corrupt=on_corrupt, policy=None
        )
        first = factory.create_agent(cfg)
        from maxim.decisions.nac import Valence

        first.nac.observe(
            event_type="tool",
            event_signature="wolves_at_dusk",
            outcome_type="result",
            outcome_signature="fled",
            outcome_valence=Valence.NEGATIVE,
            delta_seconds=1.0,
        )
        first.shutdown()
        agent_dir = factory._resolve_persistence_dir(cfg)
        assert "wolves_at_dusk" in (agent_dir / "nac.json").read_text()
        (agent_dir / "ec.json").write_text("{not json")
        (agent_dir / "scn.json").write_text("{not json")
        for _ in range(2):
            factory.create_agent(cfg, auto_load=True).shutdown()
        assert not [p.name for p in agent_dir.iterdir() if ".corrupt-" in p.name]
        assert "wolves_at_dusk" in (agent_dir / "nac.json").read_text(), "the NAc was reset beside an EC it never uses"
        assert (agent_dir / "ec.json").read_text() == "{not json", "a no-hub agent touched the hub's ec.json"

    def test_a_no_hub_agent_is_not_warned_about_a_missing_ec(self, factory, caplog):
        """#1522 delta round 3: a learns-only agent saves nac.json and, having no EC, never ec.json; the NAc/EC
        pairing check warned about that half-present pair on every load."""
        import logging

        cfg = AgentConfig(agent_id="no_hub_pair", remembers=False, learns=True, policy=None)
        factory.create_agent(cfg).shutdown()
        with caplog.at_level(logging.WARNING, logger="maxim"):
            factory.create_agent(cfg, auto_load=True).shutdown()
        assert "Half-present" not in caplog.text, caplog.text

    @pytest.mark.parametrize("error", [TypeError, RuntimeError])  # read as unreadable / as failed otherwise
    def test_an_ec_constructor_defect_does_not_reset_the_nac(self, factory, monkeypatch, error):
        """#1522 delta round 3: an EC whose constructor failed read no file, so the NAc beside the intact ec.json
        keeps its biases (a loader regression must fail loudly, not read as a corrupt file)."""
        from maxim.decisions.nac import Valence
        from maxim.similarity import ec as ec_mod

        cfg = AgentConfig(
            agent_id=f"ec_ctor_defect_{error.__name__}", remembers=True, learns=True, on_corrupt="warn", policy=None
        )
        first = factory.create_agent(cfg)
        first.nac.observe(
            event_type="tool",
            event_signature="wolves_at_dusk",
            outcome_type="result",
            outcome_signature="fled",
            outcome_valence=Valence.NEGATIVE,
            delta_seconds=1.0,
        )
        first.shutdown()
        agent_dir = factory._resolve_persistence_dir(cfg)

        def _broken(*a, **k):
            raise error("constructor defect")

        monkeypatch.setattr(ec_mod, "EntorhinalCortex", _broken)
        second = factory.create_agent(cfg, auto_load=True)
        try:
            assert not [p.name for p in agent_dir.iterdir() if p.name.startswith("nac.json.corrupt-")]
            assert second.nac.stats()["total_observations"] > 0, "the NAc was emptied beside an EC that never loaded"
        finally:
            second.shutdown()

    def test_creates_nac_when_learns(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        assert instance.nac is not None

    def test_skips_nac_when_not_learns(self, owned, factory, merchant_config):
        instance = owned(factory.create_agent(merchant_config))
        assert instance.nac is None

    def test_creates_memory_hub(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        assert instance.memory_hub is not None

    def test_creates_tool_registry(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        assert instance.tool_registry is not None

    def test_personality_preserved(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        assert instance.personality == "A stern town guard."

    def test_agents_have_separate_memory(self, owned, factory, guard_config, merchant_config):
        guard = owned(factory.create_agent(guard_config))
        merchant = owned(factory.create_agent(merchant_config))

        # Separate hippocampus instances
        assert guard.hippocampus is not merchant.hippocampus

        # Separate persistence paths
        guard_path = guard.hippocampus.config.persistence_path
        merchant_path = merchant.hippocampus.config.persistence_path
        assert guard_path != merchant_path

    def test_per_agent_persistence_directory(self, owned, factory, tmp_path):
        cfg = AgentConfig(agent_id="test_agent", policy=None)
        owned(factory.create_agent(cfg))
        agent_dir = tmp_path / "agents" / "test_agent"
        assert agent_dir.is_dir()

    def test_create_npc_agent_convenience(self, owned, factory):
        instance = owned(
            factory.create_npc_agent(
                npc_name="aldric",
                personality="A battle-hardened captain.",
            )
        )
        assert instance.agent_id == "npc_aldric"
        assert instance.role == "npc"
        assert instance.personality == "A battle-hardened captain."
        assert instance.hippocampus is not None
        assert instance.nac is not None
        # No Executor → no gate, and the config says so instead of carrying a
        # permissions object nothing enforces (D73's shape).
        assert instance.executor is None
        assert instance.config.policy is None
        assert not hasattr(instance.tool_registry, "_tool_whitelist")

    def test_create_agent_public_entry_refuses_tool_whitelist(self):
        import maxim

        with pytest.raises(ValueError, match="no Executor"):
            maxim.create.agent("gated", tool_whitelist={"speak"})


class TestPermissionsArming:
    """A fix ships with a CALLER: ``create_full_agent`` must pass
    ``config.policy`` into ``build_executor`` so the gate is live on
    the instance's Executor — not merely constructible."""

    def _registry(self):
        from maxim.tools.base import Tool, ToolOutput
        from maxim.tools.registry import ToolRegistry

        class _ReadStub(Tool):
            name = "read_stub"
            description = "stub"
            input_schema: dict = {}

            def execute(self, **kwargs):
                return ToolOutput(success=True, output="read")

        class _Speak(Tool):
            name = "speak"
            description = "stub"
            input_schema: dict = {}

            def execute(self, **kwargs):
                return ToolOutput(success=True, output="spoke")

        registry = ToolRegistry()
        registry.register(_ReadStub())
        registry.register(_Speak())
        return registry

    def test_create_full_agent_arms_permissions_on_executor(self, factory):
        from maxim.agents.permissions import AgentPermissions

        perms = AgentPermissions(tool_allow=frozenset({"speak"}))
        cfg = AgentConfig(agent_id="gated", with_executor=True, policy=policy_for(perms))
        instance = factory.create_full_agent(cfg, tool_registry=self._registry())
        try:
            assert instance.executor.policy is cfg.policy  # the configured object itself, not a rebuilt one
            assert instance.executor.policy.permissions == perms
            refused = instance.executor.execute({"tool_name": "read_stub", "params": {}})
            assert refused.success is False
            assert "allow-list" in (refused.error or "")
            assert instance.executor.execute({"tool_name": "speak", "params": {}}).success is True
        finally:
            instance.shutdown()

    def test_create_full_agent_without_permissions_has_no_gate(self, factory):
        from maxim.agents.permissions import AgentPermissions
        from maxim.tools.base import Effect

        cfg = AgentConfig(agent_id="open", with_executor=True, policy=TEST_POLICY)
        instance = factory.create_full_agent(cfg, tool_registry=self._registry())
        try:
            assert instance.executor.policy.permissions == AgentPermissions()
            assert instance.executor.policy.ceiling == Effect.ALL
            assert instance.executor.execute({"tool_name": "read_stub", "params": {}}).success is True
        finally:
            instance.shutdown()


class TestAgentInstance:
    def test_export_memories(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        export = instance.export_memories()
        assert export["agent_id"] == "npc_guard"
        assert export["role"] == "npc"
        assert export["episodic_memories"] == 0  # the COUNT, not only the key

    def test_export_memories_counts_what_the_hippocampus_holds(self, owned, factory, guard_config):
        """It read a `.memories` attribute that does not exist and reported 0 behind an except."""
        instance = owned(factory.create_agent(guard_config))
        instance.hippocampus.store_observation("a stranger entered the market")
        instance.hippocampus.store_observation("the gate was left open")
        export = instance.export_memories()
        assert export["episodic_memories"] == len(instance.hippocampus) == 2
        assert len(export["memory_summaries"]) == 2

    def test_export_summaries_are_the_newest_twenty(self, owned, factory, guard_config):
        instance = owned(factory.create_agent(guard_config))
        ids = [instance.hippocampus.store_observation(f"event {n}") for n in range(25)]
        export = instance.export_memories()
        assert export["episodic_memories"] == 25
        assert [s["id"] for s in export["memory_summaries"]] == [str(i) for i in ids[-20:]]

    def test_shutdown_safe(self, factory, guard_config):
        instance = factory.create_agent(guard_config)
        # Should not raise
        instance.shutdown()


# ---------------------------------------------------------------------------
# F2: create_full_agent
# ---------------------------------------------------------------------------


class TestCreateFullAgent:
    """Tests for create_full_agent — the F2 canonical agent construction."""

    def test_full_agent_with_bio_stack(self, owned, factory):
        """Bio-stack is constructed when with_bio_stack=True."""
        cfg = AgentConfig(
            agent_id="full_bio",
            with_bio_stack=True,
            policy=None,
        )
        instance = owned(factory.create_full_agent(cfg))
        assert instance.bio_stack is not None
        assert instance.pain_bus is not None
        assert instance.hippocampus is not None
        assert instance.nac is not None
        assert instance.memory_hub is not None

    @pytest.mark.parametrize(
        ("remembers", "learns", "fields"),
        [(False, True, ("remembers",)), (True, False, ("learns",)), (False, False, ("remembers", "learns"))],
    )
    def test_bio_stack_refuses_a_flag_it_would_undo(self, factory, remembers, learns, fields):
        """#1225: with_bio_stack=True builds a Hippocampus and a NAc whatever remembers/learns say, so a config
        that turns either off beside it is refused where it is built, never undone in silence by create_full_agent."""
        from maxim.exceptions import AgentConfigContradiction

        with pytest.raises(AgentConfigContradiction) as exc:
            AgentConfig(agent_id="contradiction", with_bio_stack=True, remembers=remembers, learns=learns, policy=None)
        assert exc.value.fields == fields
        assert isinstance(exc.value, ValueError)
        # The flags alone (no bio stack) stay a valid lightweight agent.
        AgentConfig(agent_id="no_bio_flags", remembers=remembers, learns=learns, policy=None)

    def test_create_full_agent_refuses_a_flag_set_after_construction(self, factory):
        """#1225: AgentConfig is mutable, so a flag set after __post_init__ is refused again by create_full_agent,
        before anything is built."""
        from maxim.exceptions import AgentConfigContradiction

        cfg = AgentConfig(agent_id="late_flag", with_bio_stack=True, policy=None)
        cfg.learns = False
        with pytest.raises(AgentConfigContradiction) as exc:
            factory.create_full_agent(cfg)
        assert exc.value.fields == ("learns",)

    def test_full_agent_without_bio_stack(self, owned, factory):
        """Bio-stack is NOT constructed when with_bio_stack=False."""
        cfg = AgentConfig(agent_id="no_bio", policy=None)
        instance = owned(factory.create_full_agent(cfg))
        assert instance.bio_stack is None
        assert instance.pain_bus is None

    def test_full_agent_with_executor(self, owned, factory):
        """Executor is constructed when with_executor=True + tool_registry provided."""
        from maxim.tools.registry import ToolRegistry

        cfg = AgentConfig(
            agent_id="full_exec",
            with_bio_stack=True,
            with_executor=True,
            policy=TEST_POLICY,
        )
        registry = ToolRegistry()
        instance = owned(factory.create_full_agent(cfg, tool_registry=registry))
        assert instance.executor is not None
        assert instance.tool_registry is registry

    def test_full_agent_executor_requires_registry(self, factory):
        """create_full_agent raises ValueError without tool_registry."""
        cfg = AgentConfig(
            agent_id="no_reg",
            with_executor=True,
            policy=TEST_POLICY,
        )
        with pytest.raises(ValueError, match="tool_registry"):
            factory.create_full_agent(cfg)

    def test_full_agent_shutdowns_partial_bio_stack_on_executor_failure(self, owned, factory, monkeypatch):
        """A late factory failure cannot orphan an unreturned bio stack."""
        from maxim.tools.registry import ToolRegistry

        cfg = AgentConfig(
            agent_id="partial_exec",
            with_bio_stack=True,
            with_executor=True,
            policy=TEST_POLICY,
        )
        shutdown_instances = []
        original_shutdown = AgentInstance.shutdown

        def record_shutdown(instance, **kwargs):
            shutdown_instances.append(instance)
            return original_shutdown(instance, **kwargs)

        def fail_executor(*args, **kwargs):
            raise RuntimeError("executor failed")

        monkeypatch.setattr(AgentInstance, "shutdown", record_shutdown)
        monkeypatch.setattr("maxim.runtime.bootstrap.build_executor", fail_executor)

        with pytest.raises(RuntimeError, match="executor failed"):
            factory.create_full_agent(cfg, tool_registry=ToolRegistry())

        assert len(shutdown_instances) == 1
        assert shutdown_instances[0].bio_stack is not None

    def test_full_agent_with_fear_gate(self, owned, factory):
        """FearGatedExecutor wraps the executor when with_fear_gate=True."""
        from maxim.tools.registry import ToolRegistry

        cfg = AgentConfig(
            agent_id="full_fear",
            with_bio_stack=True,
            with_executor=True,
            with_fear_gate=True,
            policy=TEST_POLICY,
        )
        registry = ToolRegistry()
        instance = owned(factory.create_full_agent(cfg, tool_registry=registry))
        assert instance.executor is not None
        # FearGatedExecutor wraps the inner executor
        from maxim.runtime.fear_gate import FearGatedExecutor

        assert isinstance(instance.executor, FearGatedExecutor)

    def test_full_agent_memory_upgraded_from_bio_stack(self, owned, factory):
        """Memory subsystems are upgraded to bio-stack versions."""
        cfg = AgentConfig(
            agent_id="upgraded",
            with_bio_stack=True,
            policy=None,
        )
        instance = owned(factory.create_full_agent(cfg))
        # hippocampus/nac/memory_hub should come from bio-stack
        assert instance.hippocampus is instance.bio_stack.hippocampus
        assert instance.nac is instance.bio_stack.nac
        assert instance.memory_hub is instance.bio_stack.memory_hub

    def test_full_agent_stops_superseded_skeleton_worker(self, factory, monkeypatch):
        """Bio-stack upgrade leaves exactly its returned MemoryHub worker alive."""
        skeleton_hubs = []
        original_create = factory.create_agent

        def capture_skeleton(*args, **kwargs):
            instance = original_create(*args, **kwargs)
            skeleton_hubs.append(instance.memory_hub)
            return instance

        monkeypatch.setattr(factory, "create_agent", capture_skeleton)
        cfg = AgentConfig(agent_id="worker_ownership", with_bio_stack=True, policy=None)
        instance = factory.create_full_agent(cfg)

        skeleton = skeleton_hubs[0]
        assert skeleton is not instance.memory_hub
        assert skeleton._concept_extractor._worker.is_alive() is False
        assert instance.memory_hub._concept_extractor._worker.is_alive() is True

        instance.shutdown()
        assert instance.memory_hub._concept_extractor._worker.is_alive() is False

    def test_full_agent_interrupt_during_skeleton_cleanup_unwinds_both_hubs(self, owned, factory, monkeypatch):
        """Ownership transfers before superseded-hub cleanup can be interrupted."""
        import maxim.runtime.bio_stack as bio_stack_module

        skeleton_hubs = []
        returned_bio = []
        original_create = factory.create_agent
        original_build_bio = bio_stack_module.build_bio_stack

        def capture_skeleton(*args, **kwargs):
            instance = original_create(*args, **kwargs)
            skeleton = instance.memory_hub
            original_shutdown = skeleton.shutdown
            shutdown_calls = 0

            def interrupt_once():
                nonlocal shutdown_calls
                shutdown_calls += 1
                if shutdown_calls == 1:
                    raise KeyboardInterrupt
                original_shutdown()

            skeleton.shutdown = interrupt_once
            skeleton_hubs.append(skeleton)
            return instance

        def capture_bio(**kwargs):
            bio = original_build_bio(**kwargs)
            returned_bio.append(bio)
            return bio

        monkeypatch.setattr(factory, "create_agent", capture_skeleton)
        monkeypatch.setattr(bio_stack_module, "build_bio_stack", capture_bio)
        cfg = AgentConfig(agent_id="interrupt_ownership", with_bio_stack=True, policy=None)

        with pytest.raises(KeyboardInterrupt):
            factory.create_full_agent(cfg)

        assert skeleton_hubs[0]._concept_extractor._worker.is_alive() is False
        assert returned_bio[0].memory_hub._concept_extractor._worker.is_alive() is False

    def test_full_agent_bio_failure_does_not_persist_empty_skeleton(self, owned, factory, monkeypatch):
        """Resource rollback cannot overwrite restored agent memory."""
        from unittest.mock import MagicMock

        skeletons = []
        original_create = factory.create_agent

        def capture_skeleton(*args, **kwargs):
            instance = original_create(*args, **kwargs)
            instance.hippocampus.save = MagicMock()
            instance.nac.save = MagicMock()
            skeletons.append(instance)
            return instance

        def fail_bio(**kwargs):
            raise RuntimeError("bio construction failed")

        monkeypatch.setattr(factory, "create_agent", capture_skeleton)
        monkeypatch.setattr("maxim.runtime.bio_stack.build_bio_stack", fail_bio)

        with pytest.raises(RuntimeError, match="bio construction failed"):
            factory.create_full_agent(AgentConfig(agent_id="rollback", with_bio_stack=True, policy=None))

        skeleton = skeletons[0]
        skeleton.hippocampus.save.assert_not_called()
        skeleton.nac.save.assert_not_called()
        assert skeleton.memory_hub._concept_extractor._worker.is_alive() is False

    def test_full_agent_pre_built_pain_bus(self, owned, factory):
        """Pre-built PainBus is passed through to build_bio_stack."""
        from maxim.proprioception.pain_bus import PainBus

        pre_bus = PainBus(_allow_raw=True)
        cfg = AgentConfig(
            agent_id="pre_bus",
            with_bio_stack=True,
            policy=None,
        )
        instance = owned(factory.create_full_agent(cfg, pain_bus=pre_bus))
        assert instance.pain_bus is pre_bus

    def test_full_agent_separate_persistence(self, owned, factory, tmp_path):
        """Two full agents get separate persistence directories."""
        cfg_a = AgentConfig(agent_id="agent_a", with_bio_stack=True, policy=None)
        cfg_b = AgentConfig(agent_id="agent_b", with_bio_stack=True, policy=None)
        a = owned(factory.create_full_agent(cfg_a))
        b = owned(factory.create_full_agent(cfg_b))
        # Separate hippocampus instances
        assert a.hippocampus is not b.hippocampus
        assert a.nac is not b.nac

    def test_full_agent_backward_compat(self, owned, factory):
        """create_full_agent with no F2 flags behaves like create_agent."""
        cfg = AgentConfig(agent_id="compat", policy=None)
        instance = owned(factory.create_full_agent(cfg))
        assert instance.bio_stack is None
        assert instance.executor is None
        assert instance.hippocampus is not None  # from create_agent


# ---------------------------------------------------------------------------
# AgentPool
# ---------------------------------------------------------------------------


class TestAgentPool:
    def test_add_and_get(self, owned, factory, guard_config):
        pool = AgentPool()
        guard = owned(factory.create_agent(guard_config))
        pool.add(guard)

        assert pool.size == 1
        assert "npc_guard" in pool.agent_ids
        assert pool.get_agent("npc_guard") is guard

    def test_remove(self, owned, factory, guard_config):
        pool = AgentPool()
        guard = owned(factory.create_agent(guard_config))
        pool.add(guard)
        pool.remove("npc_guard")

        assert pool.size == 0
        with pytest.raises(KeyError):
            pool.get_agent("npc_guard")

    def test_remove_clears_per_agent_stash(self, owned, factory, guard_config):
        """remove() must drop module-level bio_integration stash entries
        so a future agent that reuses the id doesn't inherit stale state.
        """
        from maxim.runtime import bio_integration

        pool = AgentPool()
        guard = owned(factory.create_agent(guard_config))
        pool.add(guard)

        # Seed all three stash dicts for this agent.
        bio_integration._episode_ticks["npc_guard"] = 42
        bio_integration._latest_pain_intensity["npc_guard"] = 0.7
        bio_integration._latest_substrate_nodes["npc_guard"] = ("node-a",)

        pool.remove("npc_guard")

        assert "npc_guard" not in bio_integration._episode_ticks
        assert "npc_guard" not in bio_integration._latest_pain_intensity
        assert "npc_guard" not in bio_integration._latest_substrate_nodes

    def test_run_turn(self, owned, factory, guard_config):
        pool = AgentPool()
        guard = owned(factory.create_agent(guard_config))
        pool.add(guard)

        result = pool.run_turn("npc_guard", "A stranger approaches the gate.")
        assert isinstance(result, TurnResult)
        assert result.agent_id == "npc_guard"
        assert result.error is None
        assert result.duration_ms > 0

    def test_run_round_sequential(self, owned, factory, guard_config, merchant_config):
        pool = AgentPool()
        pool.add(owned(factory.create_agent(guard_config)))
        pool.add(owned(factory.create_agent(merchant_config)))

        results = pool.run_round(
            {
                "npc_guard": "A hooded figure approaches.",
                "npc_merchant": "The market opens at dawn.",
            },
            concurrent=False,
        )

        assert "npc_guard" in results
        assert "npc_merchant" in results
        assert results["npc_guard"].error is None
        assert results["npc_merchant"].error is None

    def test_run_round_concurrent(self, owned, factory, guard_config, merchant_config):
        with AgentPool() as pool:  # #1263: the concurrent path starts the pool's executor; the exit shuts it
            pool.add(owned(factory.create_agent(guard_config)))
            pool.add(owned(factory.create_agent(merchant_config)))

            results = pool.run_round(
                {
                    "npc_guard": "A hooded figure approaches.",
                    "npc_merchant": "The market opens at dawn.",
                },
                concurrent=True,
            )

            assert len(results) == 2
            for result in results.values():
                assert result.error is None

    def test_broadcast_percept(self, owned, factory, guard_config, merchant_config):
        with AgentPool() as pool:  # #1263: the concurrent path starts the pool's executor; the exit shuts it
            pool.add(owned(factory.create_agent(guard_config)))
            pool.add(owned(factory.create_agent(merchant_config)))

            results = pool.broadcast_percept("The town bell rings loudly.")
            assert len(results) == 2

    def test_export_all_memories(self, owned, factory, guard_config, merchant_config):
        pool = AgentPool()
        pool.add(owned(factory.create_agent(guard_config)))
        pool.add(owned(factory.create_agent(merchant_config)))

        pool.get_agent("npc_guard").hippocampus.store_observation("a stranger entered the market")
        exports = pool.export_all_memories()
        assert exports["npc_guard"]["episodic_memories"] == 1
        assert exports["npc_merchant"]["episodic_memories"] == 0

    def test_shutdown(self, factory, guard_config):
        pool = AgentPool()
        pool.add(factory.create_agent(guard_config))
        pool.shutdown()
        assert pool.size == 0

    def test_missing_agent_raises(self):
        pool = AgentPool()
        with pytest.raises(KeyError, match="not found"):
            pool.get_agent("nonexistent")


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


class TestThreadSafety:
    def test_concurrent_pool_access(self, factory):
        """Multiple threads adding/running agents concurrently."""
        pool = AgentPool()
        errors: list[str] = []

        def worker(idx: int) -> None:
            try:
                cfg = AgentConfig(agent_id=f"agent_{idx}", personality=f"Agent {idx}", policy=None)
                instance = factory.create_agent(cfg)
                pool.add(instance)
                result = pool.run_turn(f"agent_{idx}", "Hello")
                if result.error:
                    errors.append(f"agent_{idx}: {result.error}")
            except Exception as e:
                errors.append(f"agent_{idx}: {e}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"
        assert pool.size == 8

        pool.shutdown()

    def test_tool_registry_concurrent_access(self):
        """ToolRegistry handles concurrent register/deregister."""
        from maxim.tools.registry import ToolRegistry
        from maxim.tools.base import Tool

        class DummyTool(Tool):
            def __init__(self, name: str):
                self.name = name
                self.description = f"Dummy tool {name}"
                self.input_schema = {}

            def execute(self, **kwargs):
                return {"result": self.name}

        registry = ToolRegistry()
        errors: list[str] = []

        def writer(idx: int) -> None:
            try:
                for i in range(50):
                    registry.register(DummyTool(f"tool_{idx}_{i}"))
                    registry.list()
                    if i % 3 == 0:
                        registry.deregister(f"tool_{idx}_{i}")
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"
        # Should have registered tools (some deregistered)
        assert len(registry.list()) > 0
