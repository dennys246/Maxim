"""Generative campaign runner — LLM-driven narrative simulation.

Entry point: ``run_generative_campaign()`` — generates narrative turns
dynamically following a narrative arc, sends them through the
SimulationBridge, and collects AUT responses.

Supports two approaches (auto-selected by model capability):
- Two-call (Option C): separate decision + generation LLM calls
- Single-call (Option B): combined in one call (small models)

Integrates with:
- SimulationBridge for AUT communication
- SEM entities for structured world objects (swords, NPCs)
- NarrativeArc for phase structure
- YAML export for replay
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from maxim.utils.logging import log_swallowed_exception

# Default AUT per-turn response timeout for the generative runner. 30s
# keeps narrator pacing snappy for fast models — a confused/frozen infant
# (deliberation converges to no-action after being burned) shouldn't stall
# the narrative for 2 minutes; the narrator continues to the next scene.
_DEFAULT_AUT_TURN_TIMEOUT_S: float = 30.0


_MOTHER_CREDIT_MODES = ("relief", "constant")


def resolve_mother_credit_mode(log=None) -> str:
    """The cradle-mother operant credit's VALUE source (Exp 52), from
    ``MAXIM_CRADLE_MOTHER_CREDIT``: ``"relief"`` (default — the sign of the drive
    relief the feed produced) or ``"constant"`` (the pre-Exp-52 by-fiat
    ``feed_reward``). Any other value raises — a typo must not silently run a
    campaign on the wrong apparatus (S6). Logged once at INFO so the resolved
    mode is in every run log. Scrub: tests/conftest.py::_isolate_cradle_mother_credit_env.
    """
    import os as _os

    raw = _os.environ.get("MAXIM_CRADLE_MOTHER_CREDIT", "").strip().lower()
    mode = raw or "relief"
    if mode not in _MOTHER_CREDIT_MODES:
        raise ValueError(
            f"MAXIM_CRADLE_MOTHER_CREDIT={raw!r} is not one of {_MOTHER_CREDIT_MODES}; refusing to run the "
            "cradle mother on an undefined credit mode"
        )
    if log is not None:
        try:
            log.info("cradle_mother operant credit mode: %s%s", mode, "" if raw else " (default)")
        except Exception:
            pass
    return mode


def _aut_turn_timeout() -> tuple[float, str]:
    """``(timeout_s, source)``: the AUT per-turn response timeout and where it came from (B4 prereq 4, §2).

    Resolved via the config precedence chain. Reads ``sim.aut_turn_timeout_s`` through
    :func:`maxim.runtime.config_loader.resolve_setting` — precedence
    CLI > ``MAXIM_SIM_AUT_TURN_TIMEOUT_S`` env > ``config.json`` >
    builtin 30s default. Operators set a persistent value via
    ``maxim config set sim.aut_turn_timeout_s 300``; the env var is the
    one-off override (e.g. the Exp 37 harness exports it per fire).

    Reasoning models (DeepSeek-R1 distills etc.) emit ``<think>`` chains
    that take ~150s per action — far longer than the 30s default, so every
    turn would time out mid-thought and the AUT looks permanently IDLE.
    The resolver clamps to [5, 1800]; any resolution error (malformed
    value, config-loader import failure in a stripped env) falls back to
    the 30s default rather than crashing the sim.

    ``source`` is ``resolve_setting``'s (``"cli"``, ``"env"``, ``"config"`` or ``"default"``). A resolution error is
    logged, not swallowed, and reads ``"error"`` while the 30 s default still applies, so a sim outside B4 behaves as
    before and the B4 fence (which pins the source) refuses the row.
    """
    try:
        from maxim.runtime.config_loader import resolve_setting

        value, source = resolve_setting("sim.aut_turn_timeout_s")
        return float(value), str(source)
    except Exception:
        log_swallowed_exception(site="generative_runner.py:_aut_turn_timeout")
        return _DEFAULT_AUT_TURN_TIMEOUT_S, "error"


def _send_aut_turn(bridge: Any, narrative: str) -> dict[str, Any]:
    """One AUT turn through the bridge, with this runner's resolved timeout and its source recorded (prereq 4)."""
    timeout_s, source = _aut_turn_timeout()
    return bridge.send_and_wait(
        narrative,
        salience=0.8,
        novelty=0.7,
        timeout=timeout_s,
        timeout_source=source,
        runner="generative",
    )


from maxim.simulation.arcs import (
    NarrativeArc,
    load_arc_yaml,
    require_arc_for_goal,
)
from maxim.simulation.narrator import Narrator
from maxim.simulation.sim_logger import sim_log

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class GenerativeCampaignResult:
    """Result of a generative campaign run."""

    goal: str
    arc_name: str
    total_turns: int
    turns: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    aut_responses: list[str] = field(default_factory=list)
    finish_reason: str = "completed"  # "completed", "max_turns", "error", "yielded" (a process stop, #1438)
    duration_s: float = 0.0
    entity_tools_generated: int = 0
    exported_yaml_path: str | None = None


# ---------------------------------------------------------------------------
# SEM entity loading
# ---------------------------------------------------------------------------


def _load_world_entities(
    arc: NarrativeArc,
    tool_registry: Any = None,
    *,
    embodiment: Any = None,
    entity_map: Any = None,
) -> int:
    """Load SEM world_entities from arc metadata if available.

    ``embodiment``/``entity_map`` are threaded through to the affordance tools
    (same contract as ``_activate_phase_entities``): substrate-primary passes
    the AUT body so scene ``self_effect`` writes land on the agent, LLM-AUT
    passes ``None`` so scene tools stay inert (harm flows via the narrator
    proximity layer). Without this, an arc that declares arc-level
    ``world_entities`` would silently route substrate-primary scene affordances
    with ``embodiment=None`` → no self_effect → no harm → silent VOID.

    Returns the number of tools generated.
    """
    world_entities_data = arc.metadata.get("world_entities")
    if not world_entities_data or tool_registry is None:
        return 0

    try:
        from maxim.embodiment.spec import _parse_entity
        from maxim.embodiment.tool_bridge import generate_tools_for_entity

        tools_generated = 0
        for ent_data in world_entities_data:
            entity = _parse_entity(ent_data)
            tools = generate_tools_for_entity(
                entity,
                tool_registry,
                embodiment=embodiment,
                entity_map=entity_map,
            )
            tools_generated += len(tools)
        return tools_generated
    except ImportError:
        log.debug("Embodiment module not available — skipping world entities")
        return 0


def _activate_phase_entities(
    phase_entities: tuple[str, ...],
    tool_registry: Any,
    activated: set[str],
    *,
    embodiment: Any = None,
    entity_map: Any = None,
) -> int:
    """Activate entities for a narrative phase via component refs.

    Resolves refs from ComponentRegistry. When a ref is not found,
    falls back to the imagination system to design an entity on the fly.
    Already-activated entities (tracked in *activated* set) are skipped.

    Returns the number of new tools generated.
    """
    if not phase_entities or tool_registry is None:
        return 0

    new_refs = [ref for ref in phase_entities if ref not in activated]
    if not new_refs:
        return 0

    tools_generated = 0
    try:
        from maxim.embodiment.component_registry import ComponentRegistry
        from maxim.embodiment.tool_bridge import generate_tools_for_entity
        from maxim.exceptions import ComponentNotFoundError

        registry = ComponentRegistry()

        for ref in new_refs:
            entity = None
            try:
                entity = registry.instantiate(ref)
                log.info("Phase entity activated from registry: %s", ref)
            except (KeyError, ValueError, ComponentNotFoundError):
                # Not in registry — fall back to imagination
                log.warning(
                    "World entity %r not found in ComponentRegistry — "
                    "imagining one from the name. Create a YAML spec in "
                    "_data/components/ for precise control.",
                    ref,
                )
                entity = _imagine_entity_from_ref(ref)

            if entity is not None:
                tools = generate_tools_for_entity(
                    entity,
                    tool_registry,
                    embodiment=embodiment,
                    entity_map=entity_map,
                )
                tools_generated += len(tools)
                activated.add(ref)
                log.info(
                    "Phase entity %s: %d tools registered",
                    ref,
                    len(tools),
                )
    except ImportError:
        log.debug("Embodiment module not available — skipping phase entities")

    return tools_generated


def _imagine_entity_from_ref(ref: str) -> Any:
    """Design an entity from a component ref string via imagination.

    Extracts a human-readable name from the ref path (e.g.,
    ``"items/cradle_sticky_lever"`` → ``"sticky lever"``) and uses
    the EntityDesigner to create a minimal entity spec.

    Returns an Entity or None if imagination is unavailable.
    """
    # Extract readable name: "items/cradle_sticky_lever" → "sticky lever"
    name = ref.rsplit("/", 1)[-1]
    name = name.replace("cradle_", "").replace("_", " ")

    try:
        from maxim.embodiment.sem import Entity
        from maxim.embodiment.spec import SpecSensor

        # Minimal entity with an examine affordance — imagination would
        # produce richer specs but we keep this as a lightweight fallback
        # that doesn't require an LLM call.
        entity = Entity(
            name=name.replace(" ", "_"),
            entity_type="item",
            metadata={"imagined": True, "source_ref": ref},
        )
        entity.sensors["presence"] = SpecSensor(
            _name="presence",
            _entity_name=entity.name,
            _unit="ratio",
            _schema={"type": "float", "range": [0, 1]},
            _initial=1.0,
            _entity_ref=entity,
        )
        entity.vital_metrics["presence"] = 1.0
        log.info("Imagined minimal entity %r from ref %r", entity.name, ref)
        return entity
    except Exception as exc:
        log.warning("Failed to imagine entity from ref %r: %s", ref, exc)
        return None


# ---------------------------------------------------------------------------
# YAML export
# ---------------------------------------------------------------------------


def export_campaign_yaml(
    session_dir: str | Path,
    result: GenerativeCampaignResult,
) -> Path:
    """Export generated turns + arc metadata as a replayable campaign YAML.

    Saved to ``{session_dir}/generated_campaign.yaml``.
    The format matches the existing campaign YAML schema so ``--campaign``
    can load it directly.
    """
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    path = session_dir / "generated_campaign.yaml"

    # Build campaign YAML structure
    campaign: dict[str, Any] = {
        "name": f"generated_{result.arc_name}",
        "description": f"Auto-generated campaign for: {result.goal}",
        "generated": True,
        "goal": result.goal,
        "arc": result.arc_name,
        "total_turns": result.total_turns,
        "finish_reason": result.finish_reason,
        "duration_s": round(result.duration_s, 2),
    }

    # Convert turns to campaign percept format
    percepts: list[dict[str, Any]] = []
    for turn in result.turns:
        percept: dict[str, Any] = {
            "at": turn.get("turn", 0),
            "text": turn.get("narrative", ""),
            "phase": turn.get("phase", "unknown"),
            "salience": turn.get("salience", 0.8),
            "novelty": turn.get("novelty", 0.7),
        }
        if turn.get("aut_response"):
            percept["aut_response"] = turn["aut_response"]
        percepts.append(percept)

    campaign["percepts"] = percepts

    # Include decisions for analysis
    if result.decisions:
        campaign["decisions"] = result.decisions

    with open(path, "w") as f:
        yaml.dump(campaign, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    log.info("Exported generative campaign to %s", path)
    return path


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def _narrate_turn(
    narrator: Narrator, last_aut_response: str, use_two_call: bool, turn_idx: int
) -> tuple[str, dict[str, Any], str | None]:
    """One narrator turn: ``(narrative, decision, finish)``, where a non-None ``finish`` ends the campaign.

    ``error`` when the narrator raised; ``yielded`` when a process stop was requested before or during the call
    (#1438 PR 1c). The router abandons a call in flight at a stop and the narrator falls back to a stub decision, so
    the stop is checked AFTER the call too: a fabricated fallback turn is never delivered or recorded.
    """
    from maxim.utils.cancellation import yield_requested

    if yield_requested():
        return "", {}, "yielded"
    try:
        if use_two_call:
            narrative, decision = _two_call_turn(narrator, last_aut_response)
        else:
            narrative, decision = _single_call_turn(narrator, last_aut_response)
    except Exception as e:
        log.error("Narrator failed at turn %d: %s", turn_idx + 1, e)
        return "", {}, "yielded" if yield_requested() else "error"
    if yield_requested():
        return "", {}, "yielded"
    return narrative, decision, None


def _mother_scaffold_for(phase: Any) -> Any:
    """The phase's mother scaffold with the harness's ablation and stimulus-order toggles applied (moved verbatim
    out of :func:`run_generative_campaign`, rule T for #1262)."""
    import os
    from dataclasses import replace

    _scaffold = phase.mother_scaffold
    # Ablation arm ``no_feed`` (the control): the mother still PLACES
    # the sound (stimulus) so there is something to orient toward, but
    # does NOT feed/credit — with the intrinsic orient drive removed
    # (bodies/infant_operant) the infant then has NO teacher and stays
    # at chance. Isolates the mother's operant contribution. Env toggle
    # so the harness selects the arm; the arc is unchanged.
    if os.environ.get("MAXIM_CRADLE_MOTHER_DISABLE_CARE"):
        _scaffold = replace(_scaffold, guide_strength=0.0, feed_amount=0.0)
    # Stimulus-order toggle (the Exp 48 phase-lock fix): "shuffled"
    # applies a seeded per-block permutation so the deterministic
    # cycle can't phase-lock with a deterministic agent. Seeded
    # from the run's --seed so runs stay reproducible per seed
    # (and finally DIFFER across seeds on this apparatus).
    if os.environ.get("MAXIM_CRADLE_MOTHER_STIMULUS_ORDER", "").strip().lower() == "shuffled":
        from maxim.utils.seeding import get_global_seed

        _scaffold = replace(
            _scaffold,
            stimulus_order="shuffled",
            stimulus_seed=int(get_global_seed() or 0),
        )
    return _scaffold


def _log_mother_tick(act: str | None, mtel: dict[str, Any]) -> None:
    """The reactive mother's per-turn ``mother`` trace line. Unwrapped (#863): ``sim_log`` never raises (#868),
    so a missing telemetry key is the caller's defect and surfaces (this was a ``try: ... except Exception: pass``
    inside ``run_generative_campaign``, under the tick's own ``except`` that logs at DEBUG)."""
    sim_log(
        "mother",
        f"act={act or '?'} fed={mtel['fed']} credited={mtel['credited']} "
        f"credit={mtel.get('credit_mode')} relief={mtel.get('relief')} reward={mtel.get('reward')} "
        f"guided={mtel['guided']} progress={mtel['progress']} "
        f"az_prior={mtel['az_prior']} az_stimulus={mtel['az_stimulus']} az_guided={mtel['az_guided']}",
    )


def _build_campaign_narrator(llm: Any, arc: Any, aut_name: str, goal: str, memory_context: str) -> Narrator:
    """The campaign's Narrator, a world component (role NARRATOR, B0 decision D; #1227). Moved out of
    ``run_generative_campaign`` (rule T), which pays for the new ``role=``."""
    from maxim.utils.call_identity import CallRole

    return Narrator(
        llm=llm, arc=arc, aut_name=aut_name, goal=goal, memory_context=memory_context, role=CallRole.NARRATOR
    )


def run_generative_campaign(
    goal: str,
    bridge: Any,
    llm: Any,
    *,
    arc: NarrativeArc | None = None,
    arc_yaml: str | None = None,
    aut_name: str = "AUT",
    max_turns: int = 50,
    use_two_call: bool = True,
    memory_context: str = "",
    tool_registry: Any = None,
    session_dir: str | None = None,
    planner: Any = None,
    planner_state: Any = None,
    embodiment: Any = None,
    entity_map: Any = None,
    nac: Any = None,
    agent_id: str = "",
) -> GenerativeCampaignResult:
    """Run a generative campaign.

    Parameters
    ----------
    goal : str
        The simulation goal.
    bridge : SimulationBridge
        Bridge for sending narrative to AUT and receiving responses.
    llm : LLMRouter or similar
        LLM for narrator generation.
    arc : NarrativeArc, optional
        Pre-built arc. If None, selected from builtins or YAML.
    arc_yaml : str, optional
        Path to custom arc YAML file.
    aut_name : str
        Display name for the AUT.
    max_turns : int
        Hard cap on total turns.
    use_two_call : bool
        If True, use two-call approach (Option C).
        If False, use single-call (Option B).
    memory_context : str
        Context from AdaptivePlanner/PlanningContext for narrator.
    tool_registry : ToolRegistry, optional
        If provided, SEM world entities generate tools here.
    session_dir : str, optional
        Directory for YAML export.

    Returns
    -------
    GenerativeCampaignResult
        Complete result including turns, decisions, and export path.
    """
    start_time = time.time()

    # Resolve arc — planner-driven if available, else keyword match / YAML
    planning_context_str = memory_context
    if arc is None:
        if arc_yaml:
            arc = load_arc_yaml(arc_yaml)
        elif planner is not None:
            arc, planning_context_str = _resolve_arc_via_planner(
                goal,
                planner,
                planner_state,
                memory_context,
            )
        if arc is None:  # keyword match; NoArcForGoal, never a silent memory_recall run (owner decision)
            arc = require_arc_for_goal(goal)

    log.info(
        "Starting generative campaign: goal=%r, arc=%s (%s), turns=%d-%d",
        goal,
        arc.name,
        arc.source,
        arc.total_turns_min,
        arc.total_turns_max,
    )

    # Load SEM world entities if available
    entity_tools = _load_world_entities(arc, tool_registry, embodiment=embodiment, entity_map=entity_map)

    # Create narrator with enriched memory context
    narrator = _build_campaign_narrator(llm, arc, aut_name, goal, planning_context_str)

    # Run turn loop
    turns: list[dict[str, Any]] = []
    aut_responses: list[str] = []
    last_aut_response = ""
    finish_reason = "completed"
    # Track per-phase entity activation
    _activated_entities: set[str] = set()
    _last_phase_idx: int = -1
    # Reactive-mother operant shaping: the sound placed last turn, fed back as
    # this turn's ``prev_stimulus`` so the mother can reward the infant for
    # having turned TOWARD it (cradle_mother operant redesign).
    _mother_prev_stimulus: float | None = None
    # Exp 52 credit-value source, validated ONCE before the loop (review fold): the
    # per-turn mother tick sits inside a debug-swallowing try, so an invalid value
    # would otherwise kill the mother for the whole campaign at DEBUG level.
    _mother_credit_mode = resolve_mother_credit_mode(log)

    # Embodied arcs (any arc with world_entities) no longer deregister the
    # conversational ``respond`` / ``say`` tools. Instead, ``LLMWorker.is_embodied``
    # propagates onto every ``LLMRequest`` and ``prompt_builder`` suppresses
    # the conversational tool guidance — so the LLM is steered toward the
    # body-prefixed affordances without us removing the upstream conversational
    # tools (which non-cradle producers still need). See
    # docs/plans/archive/cradle_activation_fixes.md (Finding B) for the prior
    # silent-loop class this replaces.

    for turn_idx in range(max_turns):
        if narrator.is_done:
            break

        # Activate world_entities when entering a new phase
        if narrator._phase_idx != _last_phase_idx:
            _last_phase_idx = narrator._phase_idx
            if narrator._phase_idx < len(arc.phases):
                phase = arc.phases[narrator._phase_idx]
                if phase.world_entities:
                    n_tools = _activate_phase_entities(
                        phase.world_entities,
                        tool_registry,
                        _activated_entities,
                        embodiment=embodiment,
                        entity_map=entity_map,
                    )
                    if n_tools > 0:
                        log.info(
                            "Phase %r (act=%s): activated %d entity tools",
                            phase.name,
                            phase.act or "?",
                            n_tools,
                        )

        narrative, decision, finish = _narrate_turn(narrator, last_aut_response, use_two_call, turn_idx)
        if finish is not None:
            finish_reason = finish
            break
        if not bridge.hold_dispatch():  # the run ended during an operator pause, the mother's tick included (#1262)
            finish_reason = "yielded"
            break

        if narrator.is_done and not narrative:
            break

        # Reactive mother (cradle): a world-driven caregiver acts on the PASSIVE
        # infant each turn BEFORE its substrate-primary turn — feed-if-oriented
        # (rewards the prior orient) → place the sound stimulus → guide the head
        # (fading scaffold) → speak motherese. ``embodiment`` is already in scope;
        # motherese uses the NON-gated percept-source inject (send_and_wait is
        # suppressed in substrate-primary). See docs/plans/deferred/cradle_mother.md.
        _phase = arc.phases[narrator._phase_idx] if narrator._phase_idx < len(arc.phases) else None
        if _phase is not None and getattr(_phase, "mother_scaffold", None) is not None and embodiment is not None:
            try:
                from maxim.simulation.cradle_mother import reactive_mother_tick

                def _mother_inject(text: str) -> None:
                    src = getattr(bridge, "percept_source", None)
                    fn = getattr(src, "inject_cli", None)
                    if callable(fn):
                        fn(text)

                _scaffold = _mother_scaffold_for(_phase)

                # Credit-value source (Exp 52): "relief" (default — the sign of
                # the drive relief the feed produced) or "constant" (the pre-Exp-52
                # by-fiat value, kept for the A/B). S6: a declared fidelity toggle;
                # never changes between arms within a campaign. Scrub:
                # tests/conftest.py::_isolate_cradle_mother_credit_env.
                mtel = reactive_mother_tick(
                    embodiment,
                    scaffold=_scaffold,
                    turn_idx=turn_idx,
                    inject=_mother_inject,
                    nac=nac,
                    agent_id=agent_id,
                    prev_stimulus=_mother_prev_stimulus,
                    credit=_mother_credit_mode,
                )
                # Feed this turn's sound back as next turn's shaping reference.
                if mtel.get("az_stimulus") is not None:
                    _mother_prev_stimulus = float(mtel["az_stimulus"])
                _log_mother_tick(_phase.act, mtel)
            except Exception:
                log.debug("reactive mother tick failed at turn %d", turn_idx, exc_info=True)

        # Send to AUT via bridge.  Shorter timeout than the bridge default
        # (120s) because the generative narrator drives pacing — if the AUT
        # goes IDLE (deliberation converges to no-action, e.g., confused
        # infant freezing after being burned), the narrator should continue
        # with the next scene rather than waiting. Overridable via
        # MAXIM_SIM_AUT_TURN_TIMEOUT_S for slow/reasoning models whose
        # per-action thinking exceeds the 30s default (see
        # ``_aut_turn_timeout``).
        try:
            bridge_result = _send_aut_turn(bridge, narrative)
            if bridge_result.get("not_sent"):  # the run ended during the operator's pause
                finish_reason = "yielded"
                break
            last_aut_response = bridge_result.get("response", "") or ""
            if bridge_result.get("timed_out"):
                log.info("AUT went IDLE on turn %d (no action in the window) — narrator continuing", turn_idx + 1)
            elif last_aut_response:
                # Surface the AUT's textual reply so users can see what the
                # agent actually said.  Captured into ``last_aut_response``
                # for the next narrator turn but had no display surface.
                sim_log("RESPONSE", last_aut_response)
        except Exception as e:
            log.error("Bridge failed at turn %d: %s", turn_idx + 1, e)
            last_aut_response = ""

        # Record turn
        turn_record = {
            "turn": turn_idx + 1,
            "phase": decision.get("phase", narrator.current_phase),
            "narrative": narrative,
            "aut_response": last_aut_response,
            "decision": decision,
            "salience": 0.8,
            "novelty": 0.7,
        }
        turns.append(turn_record)
        aut_responses.append(last_aut_response)

        log.info(
            "Turn %d [%s]: %s",
            turn_idx + 1,
            decision.get("phase", "?"),
            narrative[:80] + "..." if len(narrative) > 80 else narrative,
        )
    else:
        if not narrator.is_done:
            finish_reason = "max_turns"

    duration = time.time() - start_time

    result = GenerativeCampaignResult(
        goal=goal,
        arc_name=arc.name,
        total_turns=len(turns),
        turns=turns,
        decisions=narrator.export_decisions(),
        aut_responses=aut_responses,
        finish_reason=finish_reason,
        duration_s=duration,
        entity_tools_generated=entity_tools,
    )

    # Export to YAML
    if session_dir:
        export_path = export_campaign_yaml(session_dir, result)
        result.exported_yaml_path = str(export_path)

    log.info(
        "Generative campaign complete: %d turns, %s, %.1fs",
        len(turns),
        finish_reason,
        duration,
    )

    return result


# ---------------------------------------------------------------------------
# Turn execution helpers
# ---------------------------------------------------------------------------


def _two_call_turn(
    narrator: Narrator,
    last_aut_response: str,
) -> tuple[str, dict[str, Any]]:
    """Execute one turn using two-call approach (Option C)."""
    decision = narrator.decide(last_aut_response)
    if decision.get("done"):
        return ("", decision)
    narrative = narrator.generate(decision, last_aut_response)
    return (narrative, decision)


def _single_call_turn(
    narrator: Narrator,
    last_aut_response: str,
) -> tuple[str, dict[str, Any]]:
    """Execute one turn using single-call approach (Option B)."""
    return narrator.generate_single(last_aut_response)


# ---------------------------------------------------------------------------
# Planner-driven arc resolution
# ---------------------------------------------------------------------------


def _resolve_arc_via_planner(
    goal: str,
    planner: Any,
    planner_state: Any,
    memory_context: str,
) -> tuple[NarrativeArc | None, str]:
    """Use AdaptivePlanner to decompose goal into a NarrativeArc.

    Returns (arc, enriched_memory_context). If planner fails,
    returns (None, original_memory_context).
    """
    try:
        from maxim.simulation.plan_arc_bridge import (
            enrich_narrator_context,
            translate_plan_to_arc,
        )

        # Ask planner to decompose the goal
        candidates = planner.propose_plans(
            goal={"description": goal, "goal": goal},
            state=planner_state,
            memory=None,
        )

        if not candidates:
            return None, memory_context

        best = candidates[0]
        actions = best.actions if hasattr(best, "actions") else []

        if not actions:
            return None, memory_context

        # Translate plan to arc
        arc = translate_plan_to_arc(actions, goal)

        # Enrich narrator context from planning memory signals
        pctx = getattr(best, "planning_context", None)
        enriched = enrich_narrator_context(pctx)
        if enriched:
            if memory_context:
                enriched = f"{memory_context}\n\n{enriched}"
        else:
            enriched = memory_context

        log.info("Planner decomposed goal into arc: %s (%d phases)", arc.name, len(arc.phases))
        return arc, enriched

    except Exception as e:
        log.debug("Planner arc resolution failed: %s", e)
        return None, memory_context
