"""The AUT's build for a simulation run: ``start_simulation_mode``'s P1, moved verbatim (the decomposition's
``build_aut`` slice, ``docs/plans/orchestrator_simrun_approach.md``).

:func:`build_aut` is that phase's text at its original indentation, cut into four pieces of 200 lines or fewer
(owner decision 3, 2026-11-27): the core (environment, state, memory, tool registry, decision engine, agent, autonomy
and energy) stays in :func:`build_aut`, and :func:`_build_aut_agent` (the AgentFactory instance, its bio-system
handles and the session restore), :func:`_wire_aut_tools` (the tracers, the introspection and narrative tools and the
sim-irrelevant tool drop) and :func:`_build_aut_llm` (SEM tool discovery and the AUT's LLM worker) hold the rest, in
source order. Each takes the locals its text reads as keyword-only parameters under the locals' own names (strict
rule (d)) and returns the locals read after it, which its caller unpacks into their original names, so every moved
line reads exactly the names it read in the run.

The module-level helpers that only this phase called moved with it (rule (a)). ``_warm_aut_router`` and
``_sem_trace`` have callers in ``orchestrator.py`` too (``_build_aut_router``, the scene manifest), which imports them
from here: no extracted module imports ``orchestrator`` (§5).

The executor that :class:`SimAut` returns is the one BEFORE the pain layers and the fear gate, so the field is
``aut_executor_unwrapped`` (§3, D-S3). Until the ``wire_aut_late`` slice lands, ``start_simulation_mode`` unpacks it
into ``aut_executor`` and P2b wraps it as before; that slice then passes it straight into ``wire_aut_late``.

Function-local imports stay function-local (§3a): a test that patches a name on its source module (for example
``maxim.runtime.bootstrap``) must still reach the call.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from maxim.simulation.sim_abort import SetupAbort
from maxim.simulation.sim_teardown import SHUT_DOWN_AUT_INSTANCE, STOP_LLM_WORKER, STOP_PLAN_THREADS

# The orchestrator's logger name, kept (§3, W-N2): tests set caplog levels on it.
logger = logging.getLogger("maxim.simulation.orchestrator")


@dataclass(frozen=True)
class SimAut:
    """The AUT that :func:`build_aut` built: every local of ``start_simulation_mode``'s P1 that a later phase reads.

    In-process only, never persisted or sent, like ``SimTail``: its fields are live objects (an agent, a worker, a
    router). So the CC3 forward-compat rule for frozen dataclasses (docs/agents/persistence-config.md §3) does not
    apply: there is no stored or wire shape to evolve. Frozen so the run's handles cannot be swapped after the phase
    returns; the objects themselves stay mutable. ``aut_executor_unwrapped`` is the executor before the pain layers
    and the fear gate (module docstring)."""

    aut_agent: Any
    aut_autonomy: Any
    aut_bio_enrichment_pipeline: Any
    aut_bio_stack: Any
    aut_component_registry: Any
    aut_decision_engine: Any
    aut_energy_registry: Any
    aut_entity_map: Any
    aut_env: Any
    aut_executor_unwrapped: Any
    aut_hippocampus: Any
    aut_instance: Any
    aut_llm_worker: Any
    aut_memory: Any
    aut_memory_hub: Any
    aut_nac: Any
    aut_pain_bus: Any
    aut_registry: Any
    aut_router: Any
    aut_state: Any
    aut_thought_gate: Any
    count_operator_injection: Any
    resume_record: Any
    sandbox_dirs: Any
    sim_prompt_handler: Any


@dataclass(frozen=True)
class _AutAgentParts:
    """What :func:`_build_aut_agent` returns to :func:`build_aut` (in-process only, like :class:`SimAut`; CC3 does
    not apply)."""

    aut_bio_enrichment_pipeline: Any
    aut_bio_stack: Any
    aut_component_registry: Any
    aut_executor_unwrapped: Any
    aut_hippocampus: Any
    aut_instance: Any
    aut_memory_hub: Any
    aut_nac: Any
    aut_pain_bus: Any
    aut_thought_gate: Any
    resume_record: Any


@dataclass(frozen=True)
class _AutLlmParts:
    """What :func:`_build_aut_llm` returns to :func:`build_aut` (in-process only, like :class:`SimAut`; CC3 does not
    apply). ``aut_router`` is the warmed router (``_warm_aut_router`` returns its argument)."""

    aut_entity_map: Any
    aut_llm_worker: Any
    aut_router: Any


def build_aut(
    *,
    _adopted: Any,
    aut_model: str | None,
    aut_pain_bus: Any,
    aut_router: Any,
    bridge: Any,
    carry_aut_from: Any,
    debug: bool,
    entity_ref: str | None,
    goal: str,
    llm_router: Any,
    persistent_agent: Any,
    prompt_handler: Any,
    resume_session: str | None,
    sandbox_root: Any,
    session_id: str,
    setup_abort: SetupAbort,
    sim_tmpdir: Any,
    start_provenance: dict[str, Any],
    stop_event: Any,
) -> SimAut:
    """Build the run's AUT: ``start_simulation_mode``'s P1, verbatim, in four pieces (module docstring). The run's
    ``setup_abort`` ledger arms what it starts (the AUT agent's plan threads, its instance, its LLM worker)."""
    from maxim.runtime.bootstrap import build_decision_engine, build_memory

    # ── Build AUT pipeline ───────────────────────────────────────────────
    from maxim.environment.filesystem_env import FileSystemEnv
    from maxim.runtime.state import RuntimeState

    aut_env = FileSystemEnv(str(sim_tmpdir))
    aut_state = RuntimeState()
    aut_state.data["mode"] = "active"
    aut_state.data["in_simulation"] = True
    aut_state.data["active_goal"] = goal
    aut_memory = build_memory()

    # Arm the gated subprocess tools for the throwaway AUT only (see
    # `_arm_sandboxed_aut_subprocess_tools` for why, and why NOT when adopted).
    if _adopted is None:
        _arm_sandboxed_aut_subprocess_tools()

    # Constrain AUT filesystem tools to sandbox tmpdir (if available)
    sandbox_dirs = [sandbox_root, str(sim_tmpdir)] if sandbox_root else None

    # Give the AUT a ResponseOutput so RespondTool is registered.
    # Without it, LLM timeout fallbacks (which generate respond actions)
    # fail with "Tool not registered: respond".
    aut_response_output = None
    try:
        from maxim.utils.response_output import ResponseOutput

        aut_response_output = ResponseOutput(sandbox_path=str(sim_tmpdir))
    except Exception as e:
        logger.debug("Failed to create ResponseOutput for AUT: %s", e)

    # PromptHandler: routes `request_interaction` tool calls to the user, recorded on the run's evidence (#1944 B3).
    aut_registry, _sim_prompt_handler, _count_operator_injection = _aut_prompting(
        prompt_handler=prompt_handler,
        stop_event=stop_event,
        start_provenance=start_provenance,
        bridge=bridge,
        adopted=_adopted,
        aut_response_output=aut_response_output,
        sandbox_dirs=sandbox_dirs,
    )

    aut_decision_engine = build_decision_engine()
    aut_agent = _aut_maxim_agent(aut_router)
    setup_abort.arm(STOP_PLAN_THREADS, aut_agent)

    # AUT runs AUTONOMOUS — no human confirmation prompts (SUPERVISED would
    # deadlock because stdin is captured by the orchestrator's reader thread).
    # FearGatedExecutor is wired below to gate all tool calls through FearAgent.
    aut_autonomy = _aut_autonomy(aut_registry)  # AUTONOMOUS, its voice ceiling over the AUT's registry (#1729)

    # Build AUT's energy tracking (wired to LLMWorker for real token data)
    aut_energy_registry = None
    try:
        from maxim.energy.registry import EnergyRegistry
        from maxim.energy.llm_tracker import LLMEnergyTracker

        aut_energy_registry = EnergyRegistry()
        aut_energy_registry.register(LLMEnergyTracker())
        logger.info("AUT energy tracking enabled")
    except Exception as e:
        logger.debug("AUT energy tracking not available: %s", e)

    agent = _build_aut_agent(
        _adopted=_adopted,
        aut_agent=aut_agent,
        aut_pain_bus=aut_pain_bus,
        aut_registry=aut_registry,
        carry_aut_from=carry_aut_from,
        entity_ref=entity_ref,
        persistent_agent=persistent_agent,
        resume_session=resume_session,
        setup_abort=setup_abort,
        sim_tmpdir=sim_tmpdir,
    )
    aut_bio_enrichment_pipeline = agent.aut_bio_enrichment_pipeline
    _aut_bio_stack = agent.aut_bio_stack
    aut_component_registry = agent.aut_component_registry
    aut_executor = agent.aut_executor_unwrapped
    aut_hippocampus = agent.aut_hippocampus
    _aut_instance = agent.aut_instance
    aut_memory_hub = agent.aut_memory_hub
    aut_nac = agent.aut_nac
    aut_pain_bus = agent.aut_pain_bus
    _aut_thought_gate = agent.aut_thought_gate
    resume_record = agent.resume_record

    _wire_aut_tools(
        _aut_thought_gate=_aut_thought_gate,
        aut_bio_enrichment_pipeline=aut_bio_enrichment_pipeline,
        aut_energy_registry=aut_energy_registry,
        aut_hippocampus=aut_hippocampus,
        aut_memory_hub=aut_memory_hub,
        aut_nac=aut_nac,
        aut_registry=aut_registry,
        bridge=bridge,
        debug=debug,
    )
    llm = _build_aut_llm(
        _aut_instance=_aut_instance,
        aut_component_registry=aut_component_registry,
        aut_model=aut_model,
        aut_registry=aut_registry,
        aut_router=aut_router,
        entity_ref=entity_ref,
        goal=goal,
        llm_router=llm_router,
        session_id=session_id,
        setup_abort=setup_abort,
    )
    _aut_entity_map = llm.aut_entity_map
    aut_llm_worker = llm.aut_llm_worker
    aut_router = llm.aut_router

    return SimAut(
        aut_agent=aut_agent,
        aut_autonomy=aut_autonomy,
        aut_bio_enrichment_pipeline=aut_bio_enrichment_pipeline,
        aut_bio_stack=_aut_bio_stack,
        aut_component_registry=aut_component_registry,
        aut_decision_engine=aut_decision_engine,
        aut_energy_registry=aut_energy_registry,
        aut_entity_map=_aut_entity_map,
        aut_env=aut_env,
        aut_executor_unwrapped=aut_executor,
        aut_hippocampus=aut_hippocampus,
        aut_instance=_aut_instance,
        aut_llm_worker=aut_llm_worker,
        aut_memory=aut_memory,
        aut_memory_hub=aut_memory_hub,
        aut_nac=aut_nac,
        aut_pain_bus=aut_pain_bus,
        aut_registry=aut_registry,
        aut_router=aut_router,
        aut_state=aut_state,
        aut_thought_gate=_aut_thought_gate,
        count_operator_injection=_count_operator_injection,
        resume_record=resume_record,
        sandbox_dirs=sandbox_dirs,
        sim_prompt_handler=_sim_prompt_handler,
    )


def _build_aut_agent(
    *,
    _adopted: Any,
    aut_agent: Any,
    aut_pain_bus: Any,
    aut_registry: Any,
    carry_aut_from: Any,
    entity_ref: str | None,
    persistent_agent: Any,
    resume_session: str | None,
    setup_abort: SetupAbort,
    sim_tmpdir: Any,
) -> _AutAgentParts:
    """The AUT's agent instance (adopted, or built by the AgentFactory), its bio-system handles and the session
    restore: P1's second piece, verbatim."""
    # ── AUT agent construction via AgentFactory (F3 migration) ─────────
    # Replaces ~90 lines of hand-rolled bio-stack + cerebellum construction.
    # The factory composes build_bio_stack (bio-pipeline) + build_executor
    # (tool execution + ToolPainBridge) + optional FearGatedExecutor into a
    # single create_full_agent call. Sim-specific wiring (pain layers,
    # DefaultNetwork, tracers, introspection tools) stays below.
    #
    # ComponentRegistry must be created before the factory call so
    # build_executor can instantiate the entity and register affordance tools.
    aut_component_registry = None
    if entity_ref is not None:
        from maxim.embodiment.component_registry import ComponentRegistry

        aut_component_registry = ComponentRegistry()
        logger.info("AUT ComponentRegistry created for entity_ref=%r", entity_ref)

    from maxim.runtime.agent_factory import AgentFactory

    # pain_bus decision for executor subscription:
    # - entity_ref is None: with_pain_bridge=False → pain_bus not passed to
    #   executor. Out-of-band pain→NAc is handled by create_pain_nac_subscriber
    #   on aut_pain_bus. Bridge still constructed for direct attribution
    #   (record_tool_complete / record_tool_embodiment_failure).
    # - entity_ref is set: with_pain_bridge=True → pain_bus passed to executor.
    #   build_executor precondition requires a live bus for Embodiment._publish_pain.
    # with_fear_gate=False (so no fear_llm: the factory would not use it) — sim wraps FearGatedExecutor AFTER pain
    # layers (PainInterceptor + AnticipatoryPain) so the fear gate is
    # outermost. The factory wraps fear gate directly on the executor
    # which would put it under the pain layers (wrong order).
    if _adopted is not None:
        # HANDLE seam (a), branch 1: ADOPT the live persistent instance —
        # no create_full_agent, no "sim_aut", no sim_tmpdir persistence.
        # Every aut_* binding below derives from this instance, which is
        # what routes campaign episodes into the persistent agent's home.
        _aut_instance = _adopted.instance
    else:
        _aut_config = _aut_agent_config(sim_tmpdir=sim_tmpdir, entity_ref=entity_ref)
        _aut_factory = AgentFactory(
            component_registry=aut_component_registry,
            base_data_dir=sim_tmpdir,
        )
        _aut_instance = _aut_factory.create_full_agent(
            _aut_config,
            tool_registry=aut_registry,
            pain_bus=aut_pain_bus,
        )
        setup_abort.arm(SHUT_DOWN_AUT_INSTANCE, _aut_instance)

    # Extract bio-system references for downstream sim-specific wiring.
    aut_hippocampus = _aut_instance.hippocampus
    aut_nac = _aut_instance.nac
    aut_memory_hub = _aut_instance.memory_hub
    aut_executor = _aut_instance.executor
    # PFC deliberation: ThoughtGate + BioEnrichmentPipeline from BioStack
    # (constructed in build_bio_stack, no longer sim-only).
    _aut_bio_stack = _aut_instance.bio_stack
    # #1858: every consumer below, the loop included, takes the bus the stack built (the early bus when it was built)
    aut_pain_bus = _aut_instance.pain_bus
    aut_bio_enrichment_pipeline = (
        getattr(_aut_bio_stack, "bio_enrichment_pipeline", None) if _aut_bio_stack is not None else None
    )
    _aut_thought_gate = getattr(_aut_bio_stack, "thought_gate", None) if _aut_bio_stack is not None else None

    if aut_memory_hub is not None:
        aut_agent.wire_memory_hub(aut_memory_hub)

    if entity_ref is not None and _aut_instance.embodiment is not None:
        logger.info(
            "AUT Embodiment loaded: entity_ref=%r, pain_bus=injected, affordance tools registered",
            entity_ref,
        )

    # Restore AUT state from previous session if resuming; what loaded is stamped into the report (#1003).
    resume_record = _restore_aut_from_session(
        resume_session,
        persistent_agent=persistent_agent,
        aut_hippocampus=aut_hippocampus,
        aut_nac=aut_nac,
        aut_memory_hub=aut_memory_hub,
        carry_from=carry_aut_from,
    )

    return _AutAgentParts(
        aut_bio_enrichment_pipeline=aut_bio_enrichment_pipeline,
        aut_bio_stack=_aut_bio_stack,
        aut_component_registry=aut_component_registry,
        aut_executor_unwrapped=aut_executor,
        aut_hippocampus=aut_hippocampus,
        aut_instance=_aut_instance,
        aut_memory_hub=aut_memory_hub,
        aut_nac=aut_nac,
        aut_pain_bus=aut_pain_bus,
        aut_thought_gate=_aut_thought_gate,
        resume_record=resume_record,
    )


def _wire_aut_tools(
    *,
    _aut_thought_gate: Any,
    aut_bio_enrichment_pipeline: Any,
    aut_energy_registry: Any,
    aut_hippocampus: Any,
    aut_memory_hub: Any,
    aut_nac: Any,
    aut_registry: Any,
    bridge: Any,
    debug: bool,
) -> None:
    """The bio-system tracers and the AUT's introspection and narrative tools, then the sim-irrelevant tools dropped
    from its registry: P1's third piece, verbatim. It returns nothing: what it builds lands on the registry."""

    # Attach bio-system tracers based on --debug flags / env vars
    def _env_trace(var: str) -> bool:
        return os.environ.get(var, "").strip().lower() in ("1", "true", "t", "yes", "y", "on")

    if aut_hippocampus is not None and (_env_trace("MAXIM_HIPPO_TRACE") or debug):
        try:
            from maxim.memory.hippo_tracer import HippocampusTracer

            HippocampusTracer(aut_hippocampus)
        except Exception as e:
            logger.debug("Hippo tracer not available: %s", e)

    if aut_nac is not None and (_env_trace("MAXIM_NAC_TRACE") or debug):
        try:
            from maxim.decisions.nac_tracer import NacTracer

            NacTracer(aut_nac)
        except Exception as e:
            logger.debug("NAc tracer not available: %s", e)

    if aut_memory_hub is not None and (_env_trace("MAXIM_ATL_TRACE") or debug):
        try:
            from maxim.memory.atl_tracer import ATLTracer

            atl = getattr(aut_memory_hub, "_atl", None) or getattr(aut_memory_hub, "atl", None)
            if atl is not None:
                ATLTracer(atl)
        except Exception as e:
            logger.debug("ATL tracer not available: %s", e)

    # --- AUT introspection tools ---
    # Give the AUT access to its own cognitive subsystems so it can
    # actively recall memories, predict outcomes, etc. during action
    # selection.  Without these, the AUT has memories but can't query them.
    try:
        from maxim.tools.introspection import (
            MemoryRecallTool,
            PredictOutcomeTool,
            CausalLinksTool,
            TemporalPatternsTool,
            EnergyStatusTool,
            ConceptQueryTool,
            SimilaritySearchTool,
            SystemStatsTool,
        )

        if aut_hippocampus is not None:
            aut_registry.register(MemoryRecallTool(hippocampus=aut_hippocampus))
            logger.info("AUT introspection: memory_recall registered")

        if aut_memory_hub is not None:
            if aut_memory_hub.ec is not None:
                aut_registry.register(SimilaritySearchTool(ec=aut_memory_hub.ec))
            if aut_memory_hub.scn is not None:
                aut_registry.register(TemporalPatternsTool(scn=aut_memory_hub.scn))
            if aut_memory_hub.atl is not None:
                aut_registry.register(ConceptQueryTool(atl=aut_memory_hub.atl))

        if aut_nac is not None:
            aut_registry.register(PredictOutcomeTool(nac=aut_nac))
            aut_registry.register(CausalLinksTool(nac=aut_nac))

        if aut_energy_registry is not None:
            trackers = list(aut_energy_registry._trackers.values()) if hasattr(aut_energy_registry, "_trackers") else []
            energy_tracker = trackers[0] if trackers else None
            if energy_tracker is not None:
                aut_registry.register(EnergyStatusTool(energy_tracker=energy_tracker))

        aut_registry.register(
            SystemStatsTool(
                hippocampus=aut_hippocampus,
                nac=aut_nac,
                ec=aut_memory_hub.ec if aut_memory_hub else None,
                atl=aut_memory_hub.atl if aut_memory_hub else None,
                energy_tracker=None,
                pain_detector=None,
                significance_learner=None,
            )
        )

        logger.info("AUT introspection tools registered")
    except Exception as e:
        logger.debug("Failed to register AUT introspection tools: %s", e)

    # --- AUT narrative tools (sim-only) ---
    # Let the AUT speak in-world, reason explicitly, and examine scene details.
    # ThinkTool gets the BioEnrichmentPipeline for L1 enrichment.
    # NOTE: ThoughtGate + BioEnrichmentPipeline now come from BioStack
    # (constructed in build_bio_stack, extracted above). The dead
    # wire_thought_gate / wire_bio_enrichment calls to ExecAgent are
    # removed — deliberation lives in the agentic loop's PFC cycle.
    if _aut_thought_gate is not None:
        logger.info(
            "AUT ThoughtGate + BioEnrichment from BioStack (refractory=%d, min_score=%.1f)",
            _aut_thought_gate._config.refractory_ticks,
            _aut_thought_gate._config.min_combined_score,
        )

    try:
        from maxim.tools.narrative import ExamineTool, SayTool, ThinkTool

        aut_registry.register(SayTool())
        aut_registry.register(ThinkTool(pipeline=aut_bio_enrichment_pipeline))
        aut_registry.register(ExamineTool(bridge=bridge, hippocampus=aut_hippocampus))
        logger.info("AUT narrative tools registered (say, think, examine)")
    except Exception as e:
        logger.debug("Failed to register AUT narrative tools: %s", e)

    # --- Deregister irrelevant tools in sim mode ---
    # Robot tools return "No live robot connected"; dev tools (bash, git,
    # filesystem editing) are noise that dilutes the LLM's attention away
    # from sim-relevant tools (affordances, narrative, introspection,
    # interaction).  Audit (2026-04-20) found 35+ tools on the AUT — the
    # LLM defaults to safe tools instead of exploring affordances.
    _irrelevant_tools = [
        # Robot-only (no hardware in sim)
        "focus_interests",
        "track_target",
        "move",
        "novelty_track",
        "maxim_command",
        "autonomy_level",
        "mode_switch",
        # Dev tools (sim agents don't write code)
        "bash",
        "git_commit",
        "git_diff",
        "edit_file",
        "execute_file",
        "run_tests",
        "search_code",
        "request_directory_change",
        "glob",
        "read_file",
        "write_file",
    ]
    # When adopted, dropped persistent tools come back at lease restore —
    # the snapshot holds the baseline {name: tool_object} map.
    for _rt in _irrelevant_tools:
        if aut_registry.deregister(_rt):
            logger.debug("Deregistered irrelevant tool from AUT: %s", _rt)


def _build_aut_llm(
    *,
    _aut_instance: Any,
    aut_component_registry: Any,
    aut_model: str | None,
    aut_registry: Any,
    aut_router: Any,
    entity_ref: str | None,
    goal: str,
    llm_router: Any,
    session_id: str,
    setup_abort: SetupAbort,
) -> _AutLlmParts:
    """SEM tool discovery and the AUT's LLM worker (the router warmed first): P1's last piece, verbatim."""
    from maxim.agents.llm_worker import LLMWorker
    from maxim.utils.call_identity import CallRole

    # --- SEM Tool Discovery: hybrid prompt mode ---
    # Replace per-entity sensor tools with universal sense + sense_tools.
    # Keep top-k goal-relevant affordance tools visible, deactivate the rest.
    _aut_entity_map = None
    if entity_ref is not None and _aut_instance.embodiment is not None:
        from maxim.embodiment.entity_map import EntityMap
        from maxim.tools.discovery import (
            SenseToolsTool,
            SensePresenceTool,
            UniversalSenseTool,
            select_goal_relevant_tools,
        )

        _aut_entity_map = EntityMap()
        _aut_entity_map.register_self(_aut_instance.embodiment.root)

        # Deregister per-entity sensor tools (replaced by universal sense)
        _sensor_tools_removed = 0
        for _tname in list(aut_registry.list_all()):
            if _tname.startswith("sense_") or _tname.startswith("read_"):
                if aut_registry.deregister(_tname):
                    _sensor_tools_removed += 1
        logger.debug("SEM discovery: removed %d per-entity sensor tools", _sensor_tools_removed)

        # Register universal sense + sense_tools + sense_presence as core tools
        aut_registry.register(UniversalSenseTool(entity_map=_aut_entity_map))
        aut_registry.register(
            SenseToolsTool(
                entity_map=_aut_entity_map,
                tool_registry=aut_registry,
                component_index=None,  # wired later if imagination is available
            )
        )
        # sense_presence: imagination_trigger wired later (after trigger construction)
        aut_registry.register(
            SensePresenceTool(
                entity_map=_aut_entity_map,
                imagination_trigger=None,  # wired below after ImaginationTrigger is built
            )
        )

        # Goal-based top-k: keep relevant affordances active, deactivate rest.
        # generate_tools_for_entity registers tools as core (no scene metadata).
        # We need to add scene metadata so deactivate_tool works. Re-register
        # affordance tools as scene-scoped, then deactivate non-top-k ones.
        from maxim.embodiment.tool_bridge import ModulatorAffordanceTool
        from maxim.tools.discovery import mark_goal_selected

        _keep_active = set(select_goal_relevant_tools(goal, _aut_entity_map, aut_registry))
        mark_goal_selected(list(_keep_active))

        # Collect affordance tools and re-register as scene-scoped
        _affordance_tools = []
        for _tname in list(aut_registry.list_all()):
            try:
                _tool = aut_registry.get(_tname)
                if isinstance(_tool, ModulatorAffordanceTool):
                    _affordance_tools.append(_tool)
            except KeyError:
                pass

        if _affordance_tools:
            aut_registry.register_scene_tools(_affordance_tools, "aut_affordances")

        # Deactivate non-top-k affordance tools individually
        _deactivated_count = 0
        for _tool in _affordance_tools:
            if _tool.name not in _keep_active:
                if aut_registry.deactivate_tool(_tool.name):
                    _deactivated_count += 1

        _active_count = len(aut_registry.list())
        _all_tools = list(aut_registry.list_all())
        _active_tools = list(aut_registry.list())
        logger.info(
            "SEM discovery: hybrid prompt mode ��� %d active tools "
            "(%d goal-selected, %d affordance tools deactivated, "
            "sense + sense_tools registered)",
            _active_count,
            len(_keep_active),
            _deactivated_count,
        )
        # Trace: log all registered tools for debugging SEM availability
        _trace_sem_tools(_all_tools, _active_tools, _keep_active, _aut_entity_map)

    # AUT PainBus subscriptions are now handled by build_bio_stack above
    # (Wave 3: pre-built pain_bus= parameter subscribes standard learners).

    # Build AUT's LLM worker. When --aut-model is set, the AUT gets its
    # own LLMRouter so there's no inference contention and the experiment
    # can isolate memory recall from LLM context window effects.
    aut_router = _warm_aut_router(aut_router, llm_router, aut_model)

    aut_llm_worker: LLMWorker | None = None
    if aut_router is not None:
        aut_llm_worker = LLMWorker(
            llm=aut_router,
            stale_threshold_s=30.0 if aut_router is llm_router else 15.0,
            n_ctx=aut_router.n_ctx,
            token_counter=aut_router.get_token_counter(),
            session_id=session_id,
            role=CallRole.AUT,
        )
        setup_abort.arm(STOP_LLM_WORKER, aut_llm_worker)
        aut_llm_worker.start()

        # Exp 44 counterfactual capture (DORMANT unless MAXIM_EXP44_CAPTURE_LOG
        # is set). Installs the paired-prompt capture on THIS process's AUT worker
        # — the one place reachable in-process, since the benchmark vehicle
        # subprocesses `maxim --sim`. Gated experiment hook, mirrors how
        # substrate_telemetry is threaded through the sim; never runs in prod.
        _exp44_log = os.environ.get("MAXIM_EXP44_CAPTURE_LOG")
        if _exp44_log:
            try:
                import importlib.util as _ilu
                from pathlib import Path as _P

                _cap_path = _P(__file__).resolve().parents[3] / "scripts" / "exp44" / "capture_paired_prompts.py"
                _spec = _ilu.spec_from_file_location("_exp44_capture", _cap_path)
                if _spec and _spec.loader:
                    _mod = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    _mod.install_capture(aut_llm_worker, _exp44_log)
                    logger.info("Exp44 paired-prompt capture installed -> %s", _exp44_log)
            except Exception as _e:  # capture must never break the sim
                logger.warning("Exp44 capture install failed (continuing): %s", _e)

        # B3: Enable Acting Coach when embodiment tools are available.
        # The coach encourages the agent to explore affordances instead of
        # entering respond loops. Bio-system modulation (NAc valence, pain
        # anticipation, cerebellum predictions) annotates the base directive
        # via existing StructuredContext fields at prompt-build time.
        if entity_ref is not None:
            from maxim.prompts.acting_coach import acting_coach_config_from_env

            aut_llm_worker.acting_coach = acting_coach_config_from_env()
            aut_llm_worker.is_embodied = True

            # E2: Inject entity context into AUT prompt
            if aut_component_registry is not None:
                try:
                    _entity_raw = aut_component_registry.get(entity_ref)
                    aut_llm_worker.entity_spec = _entity_raw.get("entity", _entity_raw)
                except Exception as _e:
                    logger.debug("Entity context injection failed: %s", _e)

    return _AutLlmParts(
        aut_entity_map=_aut_entity_map,
        aut_llm_worker=aut_llm_worker,
        aut_router=aut_router,
    )


def _arm_sandboxed_aut_subprocess_tools() -> None:
    """Opt the THROWAWAY sim AUT into ``bash``.

    ``BashTool`` checks ``MAXIM_ALLOW_BASH``; without it every bash call fails
    with "BashTool disabled" even though autonomy allows it. Simulation mode
    is sandboxed (tmpdir + FearGatedExecutor), so bash is safe there. NEVER
    called for an adopted persistent agent: bash is deregistered during the
    campaign anyway, and the env var outlives the sim — it would arm the
    persistent agent's (unsandboxed) bash for later Talk-mode turns.

    Deliberately NOT the gates sandbox-launch added for git_diff / run_tests:
    the AUT registry deregisters both tools alongside bash, so arming them
    here would be dead code. Since #949 both take ``allowed_dirs`` and run in
    ``tool_workdir`` with the host-tool env allowlist, so if a sim ever needs
    them, register them with the sandbox root as ``allowed_dirs``.
    """
    os.environ.setdefault("MAXIM_ALLOW_BASH", "1")


def _restore_aut_from_session(
    resume_session: str | None,
    *,
    persistent_agent: Any,
    aut_hippocampus: Any,
    aut_nac: Any,
    aut_memory_hub: Any,
    carry_from: str | None = None,
) -> dict[str, Any] | None:
    """Restore the AUT's stores from ``--resume-sim``'s session directory, and say what happened (#1003).

    ``carry_from`` is the same restore for the ``/new`` run (#1454), stamped ``via: "/new"``: this process just saved
    those files, so a store this run has and the session lacks is ``missing``, not ``absent``, and a carry that fell
    short warns, because the post-sim prompt promised it.

    ``None`` when the run is not a resume. Otherwise ``{"requested", "state_dir", "stores"}``, one outcome per
    store: ``loaded``; ``owed`` (the session's owed marker names it: deferred to its AUT's exit and never written, or
    a failed save, #1867; not loaded); ``absent`` (the prior session never wrote it); ``no_store_in_run``
    (written, but this run has no such store); ``skipped_persistent_agent``; ``not_restored``. A resume's directory is
    ``utils/paths.py::resolve_sim_session``'s answer, the one the resume prompt reads too (#932; the restore used to
    take the exact name while the prompt also accepted a prefix, #1009): an unknown session raises ``RunDirNotFound``
    and a prefix of several ``RunDirAmbiguous``. A carry's is the exact session this process just saved, under the
    data home. Neither lookup creates a directory. A carry adds ``missing``. :func:`_inject_opening` reads the run's
    resume and carry from this stamp (``requested`` and ``via``, and a resume's report from ``state_dir``), so a carry
    must keep its ``via`` and both must keep ``requested`` (#1944 PR B5). A store whose ``load()`` raises makes the
    whole restore raise ``ResumeStoreUnloadable`` once all four were tried (#2066), so no returned record carries
    ``failed:<Exc>`` any more; the stamp the error carries still does.
    """
    if resume_session and carry_from:
        raise ValueError("resume_session and carry_aut_from cannot be combined: /new sets carry_aut_from itself")
    resume_session = resume_session or carry_from
    if not resume_session:
        return None
    from maxim.utils.paths import RUN_DIR_KINDS, data_home, resolve_sim_session

    # A carry names the session this process just saved (its own id, never a prefix); a resume resolves (#932).
    prev_dir = (
        data_home() / RUN_DIR_KINDS["sim"] / resume_session if carry_from else resolve_sim_session(resume_session)
    )
    paths = {name: prev_dir / f"aut_{name}.json" for name in ("hippocampus", "nac", "ec", "atl")}
    record: dict[str, Any] = {"requested": resume_session, "state_dir": str(prev_dir.resolve()), "stores": {}}
    if carry_from:
        record["via"] = "/new"
    stores = record["stores"]
    owed = _aut_state_owed(prev_dir, resume_session)
    # HANDLE seam (a), branch 2: gated on persistent_agent is None — an
    # adopted agent already restored its live state via auto_load at handle
    # construction; re-loading a session AUT file here would CLOBBER it.
    # An owed store is stamped ``owed`` on every branch (#1867, delta round 5): never ``absent``, which a resume
    # stamp reads as "never written" and so as loaded.
    if persistent_agent is not None:
        for name, path in paths.items():
            stores[name] = "owed" if name in owed else ("skipped_persistent_agent" if path.exists() else "absent")
        return record
    if aut_hippocampus is None and aut_nac is None:
        for name, path in paths.items():
            stores[name] = "owed" if name in owed else ("not_restored" if path.exists() else "absent")
        return record

    # The log lines keep their old spelling: operators grep them (e.g. "Restored AUT EC", Roy 5a protocol).
    display = {"hippocampus": "hippocampus", "nac": "NAc", "ec": "EC", "atl": "ATL"}
    failed: dict[str, BaseException] = {}

    def _restore(name: str, store: Any, load: Any, describe: Any) -> None:
        path = paths[name]
        if name in owed:
            stores[name] = "owed"
        elif not path.exists():
            stores[name] = "missing" if carry_from and store is not None else "absent"
        elif store is None:
            stores[name] = "no_store_in_run"
        else:
            try:
                load(str(path))
                stores[name] = "loaded"
                logger.info("Restored AUT %s from %s%s", display[name], path, describe())
            except Exception as e:  # every store is tried, then the run refuses (#2066): never a silent partial memory
                stores[name] = f"failed:{type(e).__name__}"
                failed[name] = e

    _restore(
        "hippocampus",
        aut_hippocampus,
        lambda p: aut_hippocampus.load(p),
        lambda: f" ({len(aut_hippocampus)} memories)",
    )
    # apply_decay=False: sims are tick-anchored (agent_loop §8.5); wall-clock elapsed between a training run
    # and its --resume-sim is the OPERATOR's schedule, not agent-experienced time — decaying here would make
    # resume-based harnesses (Exp 44's tau-hold pre-load) silently lose their held cluster biases and turn the
    # resume gap into an unrecorded experimental variable (review fold, Arch #1 + Exec #2, cross-confirmed).
    _restore(
        "nac",
        aut_nac,
        lambda p: aut_nac.load(p, apply_decay=False),
        lambda: f" ({sum(len(v) for v in aut_nac._links.values())} links)",
    )
    # Any, as aut_memory_hub's stores are: the lambdas run only after _restore's `store is None` check, which mypy cannot
    # see into (the build_aut slice moved this helper into a new module, which the mypy ratchet starts at zero errors)
    aut_ec: Any = aut_memory_hub.ec if aut_memory_hub is not None else None
    _restore("ec", aut_ec, lambda p: aut_ec.load(p), lambda: f" ({len(aut_ec._substrate_nodes)} substrate nodes)")
    aut_atl: Any = aut_memory_hub.atl if aut_memory_hub is not None else None
    _restore("atl", aut_atl, lambda p: aut_atl.load(p), lambda: "")
    if failed:
        _refuse_unloaded_stores(resume_session, prev_dir, failed, stores, display)
    if carry_from and any(outcome.startswith(("missing", "owed")) for outcome in stores.values()):
        logger.warning("/new did not carry all of the AUT's memory from %s: %s", carry_from, stores)
    return record


def _refuse_unloaded_stores(
    session: str, prev_dir: Any, failed: dict[str, BaseException], stores: dict[str, str], display: dict[str, str]
) -> None:
    """Raise :class:`~maxim.exceptions.ResumeStoreUnloadable` for the stores whose ``load()`` raised (#2066, owner
    decision 2026-12-28: a resumed run stops rather than continue with part of its memory). It used to stamp them
    ``failed:<Exc>``, log at DEBUG and run on, which only a harness reading ``resume_loaded`` noticed. Refusing also
    keeps a store a failed load left partly filled (``ATL.load_state`` clears, then rebuilds) out of any run."""
    from maxim.exceptions import ResumeStoreUnloadable

    failures = {name: f"{type(e).__name__}: {e}" for name, e in failed.items()}
    listed = "; ".join(f"{display[name]} ({prev_dir / f'aut_{name}.json'}): {why}" for name, why in failures.items())
    raise ResumeStoreUnloadable(
        f"Failed to restore AUT memory from session {session!r}, so the run will not start: {listed}",
        session=session,
        failures=failures,
        stores=dict(stores),
    ) from next(iter(failed.values()))


def _aut_state_owed(prev_dir: Any, session: str) -> frozenset[str]:
    """The stores the session's AUT snapshot still owes (#1867; ``sim_teardown.read_aut_state_owed``), logged once
    at WARNING when there are any."""
    from maxim.simulation.sim_teardown import read_aut_state_owed

    owed = read_aut_state_owed(prev_dir)
    if owed:
        logger.warning(
            "Session %s's AUT state still owes %s (deferred to its AUT's exit, which this process did not see, or a "
            "store failed to save): this run starts without %s",
            session,
            ", ".join(sorted(owed)),
            "them" if len(owed) > 1 else "it",
        )
    return owed


def _select_aut_prompt_handler(prompt_handler: Any, stop_event: Any, *, on_answer: Any = None) -> tuple[Any, Any]:
    """``(aut_handler, sim_handler)`` -- the handler the AUT's ``request_interaction`` tool asks, and the
    interactive SimPromptHandler the stdin reader must coordinate with (None unless one was built).

    A caller's ``prompt_handler`` wins (D40: ``maxim.campaign(prompt_handler=...)`` used to be refused
    because nothing threaded it here). Otherwise the interactive mode picks: ON -> SimPromptHandler (the
    stdin reader delivers answers to it), OFF -> ``NonInteractiveHandler``, which never reads stdin (#1944, owner
    decision D4: ``--interactive false`` never reads stdin for a prompt), AUTO -> the auto handler
    (``prompts.handler_for_interactive_mode``). The tool itself gates on ``sim_logger.should_prompt``, so passing a
    handler unconditionally is safe. ``on_answer`` is the run's evidence counter for each answer the operator's
    reader delivers to the SimPromptHandler (#1944 PR B3), None without a record."""
    if prompt_handler is not None:
        return prompt_handler, None
    try:
        from maxim.simulation.sim_logger import get_interactive_mode as _get_im
        from maxim.simulation.sim_logger import InteractiveMode as _IM

        if _get_im() == _IM.ON:
            from maxim.interactive.prompts import SimPromptHandler

            sim_handler = SimPromptHandler(stop_event=stop_event, on_answer=on_answer)
            return sim_handler, sim_handler
        from maxim.interactive.prompts import handler_for_interactive_mode

        return handler_for_interactive_mode(), None
    except Exception as _ph_exc:
        logger.debug("PromptHandler unavailable for AUT: %s", _ph_exc)
        return None, None


def _aut_prompting(
    *,
    prompt_handler: Any,
    stop_event: Any,
    start_provenance: dict[str, Any],
    bridge: Any,
    adopted: Any,
    aut_response_output: Any,
    sandbox_dirs: Any,
) -> tuple[Any, Any, Any]:
    """``(aut_registry, sim_prompt_handler, count_operator_injection)``: the handler the AUT's ``request_interaction`` asks, the AUT's registry
    built around it, and both recorded on the run's evidence by identity (#1944 PR B3, §Round-7 folds item 3; moved
    out of ``start_simulation_mode``, rule T). When --interactive is on, the SimPromptHandler coordinates with the
    stdin reader (two threads never fight over stdin) and gates the bridge, so the orchestrator waits for the person
    to answer. A caller's ``prompt_handler`` is recorded as not built-in, so its answers count as unverified. The third
    item is the record's operator counter for the operator's stdin reader (``start_operator_input``), None without
    a record. The user-registered tools (``maxim.register_tool``, ``@maxim.tool``) are injected last, after the
    recording, so a caller's ``request_interaction`` that replaces the run's own is not the recorded one (moved
    verbatim, rule T)."""
    from maxim.simulation.run_evidence import for_start

    record = for_start(start_provenance)
    count = record.count_operator_injection if record is not None else None
    aut_prompt_handler, sim_prompt_handler = _select_aut_prompt_handler(prompt_handler, stop_event, on_answer=count)
    if sim_prompt_handler is not None:
        bridge._prompt_gate = sim_prompt_handler
    aut_registry = _aut_registry(
        adopted=adopted,
        aut_response_output=aut_response_output,
        sandbox_dirs=sandbox_dirs,
        prompt_handler=aut_prompt_handler,
        approval_exempt=bridge.percept_source.approval_exempt is True,
    )
    if record is not None:
        record.record_prompting(
            tool=aut_registry.find("request_interaction"), handler=aut_prompt_handler, builtin=prompt_handler is None
        )
    # Inject user-registered tools from maxim.register_tool() / @maxim.tool
    from maxim.api import _inject_registered_tools

    _inject_registered_tools(aut_registry)
    return aut_registry, sim_prompt_handler, count


def _aut_registry(
    *, adopted: Any, aut_response_output: Any, sandbox_dirs: Any, prompt_handler: Any, approval_exempt: bool
) -> Any:
    """The sim AUT's tool registry (moved out of ``start_simulation_mode``, rule T for #1944's required keyword): the
    adopted persistent agent's own registry, with respond/speak leased onto it, or a fresh one for the throwaway AUT.

    The fresh registry is approval-exempt when ``approval_exempt`` (the run's ``SimulationBridge`` source is stamped
    exempt): it holds no hardware, since ``maxim`` is not passed (only the robot tools' no-op stubs are registered)
    and the throwaway AUT's config attaches no SEM backend (#1944 D4b). An adopted agent's registry was built by its
    console handle with ``approval_exempt=False``, so a console campaign's critical request refuses when nobody
    answers."""
    if adopted is not None:
        # HANDLE seam (a), branch 4: the campaign runs on the PERSISTENT
        # agent's registry (its executor is bound to it — a fresh registry
        # would dispatch nothing). Sim/DM tools registered below are leased:
        # the lease snapshot was taken at adoption, restore happens at
        # shutdown so the agent's registry returns to its pre-campaign state.
        aut_registry = adopted.registry
        # respond/speak are how SimulationBridge.send_and_wait collects the
        # AUT's reply text; the handle's registry (built without a
        # response_output) lacks them, so every DM turn would silently read
        # back None. Registered AFTER the lease snapshot → campaign-scoped,
        # dropped at restore. (Review fold: Executor #1 / Architecture #5.)
        if aut_response_output is not None:
            try:
                from maxim.tools.response import RespondTool, SpeakTool

                aut_registry.register(RespondTool(aut_response_output))
                aut_registry.register(SpeakTool(aut_response_output))
            except Exception as e:
                logger.warning("Failed to lease respond/speak onto adopted registry: %s", e)
        return aut_registry
    from maxim.runtime.bootstrap import build_tool_registry

    return build_tool_registry(
        internet_launch_enabled=False,
        operational_mode="active",
        allowed_dirs_override=sandbox_dirs,
        response_output=aut_response_output,
        prompt_handler=prompt_handler,
        approval_exempt=approval_exempt,
    )


def _aut_autonomy(aut_registry: Any) -> Any:
    """The sim AUT's AutonomyController (moved out of ``start_simulation_mode`` for #1729, rule T): AUTONOMOUS, its
    tool resolver built from the AUT's registry so the voice ceiling reads it (#1729)."""
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel, SupervisionPolicy
    from maxim.runtime.config_loader import resolve_voice_max_actions_per_minute
    from maxim.runtime.tool_policy import ToolResolver

    return AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS,
        tool_resolver=ToolResolver(aut_registry),  # the voice ceiling reads the AUT's registry (#1729)
        voice_max_actions_per_minute=resolve_voice_max_actions_per_minute(),
        supervision_policy=SupervisionPolicy(
            allowed_tools={
                "respond",
                "speak",
                "read_file",
                "list_directory",
                "write_file",
                "edit_file",
                "glob",
                "code_search",
                "bash",
                "execute_file",
                "run_tests",
                # Narrative tools (sim-only)
                "say",
                "think",
                # Introspection tools
                "memory_recall",
                "predict_outcome",
                "causal_links",
                "pain_history",
                "temporal_patterns",
                "energy_status",
                "concept_query",
                "similarity_search",
                "system_stats",
                # Interactive tools (gated by should_prompt())
                "request_interaction",
                "display_mode",
                "set_scene",
            },
            forbidden_tools=set(),
            min_confidence_autonomous=0.3,
        ),
    )


def _aut_maxim_agent(aut_router: Any) -> Any:
    """The AUT's ``MaximAgent``, its ExecAgent on the AUT's router (None when the run has no LLM: it then builds none;
    #1228), with the user's event subscriptions bridged to its bus (moved out of
    ``start_simulation_mode``, rule T)."""
    from maxim.agents.maxim_agent import MaximAgent
    from maxim.utils.call_identity import CallRole

    aut_agent = MaximAgent(shared_router=aut_router, role=CallRole.AUT)  # the AUT's own cognition (#1227)

    # Bridge user event subscriptions to the AUT agent's bus
    if hasattr(aut_agent, "_bus"):
        from maxim.api import _bridge_event_subscriptions

        _bridge_event_subscriptions(aut_agent._bus)
    return aut_agent


def _warm_aut_router(aut_router: Any, llm_router: Any, aut_model: str | None) -> Any:
    """Warm the AUT's own router and wait for its load (a shared AUT router is the shared one, already warming).

    A raise from ``warmup()``/``wait_ready()`` propagates, by design: the old broad except around the whole AUT build
    fell back to running the AUT on the shared model, which OD2 refuses (a dual-LLM run never measures the shared
    model in the AUT's place; #1396 bullet 2)."""
    if aut_router is not None and aut_router is not llm_router:
        aut_router.warmup()
        aut_router.wait_ready(timeout=120.0)
        logger.info("AUT router initialized (model=%s)", aut_model)
    return aut_router


def _aut_agent_config(*, sim_tmpdir: Any, entity_ref: str | None) -> Any:
    """The sim AUT's ``AgentConfig`` (moved out of ``start_simulation_mode``, #1315 item 3), carrying its tool
    policy: ``runtime/tool_policy.py::aut_tool_policy``."""
    from maxim.runtime.agent_factory import AgentConfig
    from maxim.runtime.tool_policy import aut_tool_policy

    return AgentConfig(
        agent_id="sim_aut",
        role="pc",
        persistence_dir=str(sim_tmpdir),
        with_bio_stack=True,
        with_executor=True,
        with_pain_bridge=entity_ref is not None,
        with_fear_gate=False,
        embodiment_ref=entity_ref,
        policy=aut_tool_policy(),
    )


def _sem_trace(message: str) -> None:
    """Emit one ``SEM_TRACE`` line. Unwrapped on purpose (#863): ``sim_log`` is contained since #868 (it never
    raises), so a ``try`` here could only swallow a fault in the CALLER's construction of ``message``."""
    from maxim.simulation.sim_logger import sim_log

    sim_log("SEM_TRACE", message)


def _trace_sem_tools(all_tools: list[str], active_tools: list[str], keep_active: set[str], entity_map: Any) -> None:
    """The SEM discovery trace: the registered, active and goal-selected tools, then each entity and its
    modulators' affordances. Every read is typed (tool-name lists, ``EntityMap.list_entities()``, ``Entity.name`` /
    ``entity_type`` / ``modulators``, ``Modulator.affordances``), so a fault here is a defect and surfaces (#863;
    this was a ``try: ... except Exception: pass`` in ``start_simulation_mode``)."""
    _sem_trace(f"All registered tools ({len(all_tools)}): {', '.join(sorted(all_tools))}")
    _sem_trace(f"Active tools ({len(active_tools)}): {', '.join(sorted(active_tools))}")
    _sem_trace(f"Goal-selected (top-k): {', '.join(sorted(keep_active))}")
    _sem_trace(f"Entities: {', '.join(e.name + '(' + e.entity_type + ')' for e in entity_map.list_entities())}")
    # Log affordances per entity
    for ent in entity_map.list_entities():
        for mod_name, mod in ent.modulators.items():
            aff_names = list(mod.affordances.keys())
            if aff_names:
                _sem_trace(f"  {ent.name}.{mod_name}: affordances={', '.join(aff_names)}")
