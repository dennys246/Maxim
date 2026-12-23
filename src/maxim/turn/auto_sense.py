"""The per-percept sensing (D3 kept it in the bare-LLM arm: world information, not the bio stack), moved out of
``runtime/loop_perception.py`` and ``agents/prompt_builder.py`` (B2 #1352): ``auto_sense`` runs every ``auto_fire``
tool on each new percept (and the ``sense`` tool per self-entity), through the executor's gates, and returns the text;
``add_auto_sense_section`` hands that text to a prompt budgeter under ``AUTO_SENSE_HEADER``.

The old names stay importable where they were. The code LOGS on the ``maxim.runtime.agent_loop`` logger, and its
handlers report under their ``loop_perception.py:auto_sense:*`` sites, the names their records have always had.
"""

from __future__ import annotations

import logging
from typing import Any

from maxim.utils.logging import log_swallowed_exception

# The SAME logger object as ``agent_loop.logger`` (logging returns one logger per name), so records keep the
# ``maxim.runtime.agent_loop`` name.
logger = logging.getLogger("maxim.runtime.agent_loop")

AUTO_SENSE_HEADER = "=== What you perceive right now ==="

#: The fewest tokens the auto-sense section is cut to (``add_auto_sense_section``).
AUTO_SENSE_MIN_TOKENS = 30


def _checked_call(executor: Any, tool: Any) -> Any:
    """Run an auto-fire tool directly only when the executor's gates would dispatch it (V6, #1315 item 3:
    ``Executor.check``, the dispatch seam without dispatch); otherwise its typed refusal, which is not shown."""
    refusal = executor.check(tool)
    return refusal if refusal is not None else tool.execute()


def auto_sense(*, step_num: int, observation: Any, executor: Any) -> str:
    """§1.15 AUTO-SENSE: passive perception (exteroception + interoception). Returns the auto-sense text
    (``""`` when there is no new percept or nothing to report)."""
    _auto_sense_text = ""  # populated by section 1.15, set on context at submission

    # On each new percept (not empty ticks), auto-run sense_presence
    # (what's around me?) and sense on self-entity (how do I feel?).
    # Results are injected into StructuredContext so the LLM sees them
    # alongside the narrative — the agent passively perceives its
    # surroundings and body state without choosing to call tools.
    # Check if there's a new percept this tick (reuse observation parsing)
    _has_new_percept = False
    if hasattr(observation, "get"):
        _has_new_percept = bool(
            observation.get("transcript") or observation.get("raw_transcript_text") or observation.get("cli_input")
        )
    elif hasattr(observation, "transcript"):
        _has_new_percept = bool(getattr(observation, "transcript", ""))
    if _has_new_percept and executor is not None:
        try:
            _tool_reg = getattr(executor, "_registry", None) or getattr(executor, "registry", None)
            if _tool_reg is not None:
                _auto_sense_parts = []

                # Exteroception: dispatch every auto_fire tool with no
                # arguments. Pre-W1 this hardcoded ``sense_presence``;
                # the declarative ``auto_fire=True`` metadata on
                # ``SensePresenceTool`` (and any future auto-discovery
                # tool) drives this loop now. The
                # ``get_auto_fire_tools()`` helper preserves the
                # bypass invariant: results are injected into the
                # next prompt as passive perception, never logged to
                # ``actions.jsonl``. See
                # [docs/plans/deferred/sense_tool_registry.md] § "Phase 2".
                _presence_tool = None  # canonical sense_presence instance, for entity_map handoff
                _auto_fire_tools = []
                try:
                    _auto_fire_tools = _tool_reg.get_auto_fire_tools()
                except AttributeError:
                    # Older registries without the helper — fall back
                    # to the legacy by-name lookup so out-of-tree
                    # ToolRegistry subclasses keep working.
                    try:
                        _auto_fire_tools = [_tool_reg.get("sense_presence")]
                    except KeyError:
                        _auto_fire_tools = []
                for _af_tool in _auto_fire_tools:
                    if _af_tool is None:
                        continue
                    try:
                        # V6: a direct call outside dispatch runs only what dispatch would (#1315 item 3)
                        _af_result = _checked_call(executor, _af_tool)
                        if _af_result.success and _af_result.output:
                            _auto_sense_parts.append(str(_af_result.output))
                    except Exception:
                        log_swallowed_exception(
                            site="loop_perception.py:auto_sense:auto_fire",
                            context={"step": step_num, "tool": _af_tool.name},
                        )
                    # Capture an entity-map source so the
                    # interoception block below can reuse the same
                    # entity tree the auto-fire scan saw. Pre-fold,
                    # this keyed on the literal name "sense_presence"
                    # — re-introducing the implicit-by-name coupling
                    # Phase 2 set out to retire. Capturing by
                    # attribute presence (any auto-fire tool that
                    # exposes ``_entity_map``) keeps the loop name-
                    # agnostic: a future auto-discovery tool that
                    # carries an entity map participates without
                    # needing a hardcoded branch here.
                    if _presence_tool is None and hasattr(_af_tool, "_entity_map"):
                        _presence_tool = _af_tool

                # Interoception: sense self-entity (health, stamina,
                # hunger). This is NOT auto_fire today — it's a
                # special dispatch path that needs to be called
                # once per self-entity with the entity name. The
                # underlying ``sense`` tool stays LLM-callable
                # (``kind="core-universal"``, ``auto_fire=False``)
                # so the agent can also invoke it explicitly.
                # Deferring the metadata-fication of this loop to
                # 1.1+ (multi-arg auto_fire is out of MVP scope).
                _sense = None
                try:
                    _sense = _tool_reg.get("sense")
                except KeyError:
                    pass
                if _sense is not None and _presence_tool is not None and executor.check(_sense) is not None:
                    logger.debug("auto-sense interoception skipped: the executor's gates refuse %r", _sense.name)
                elif _sense is not None and _presence_tool is not None:
                    try:
                        _emap = getattr(_presence_tool, "_entity_map", None)
                        if _emap is not None:
                            _self_ents = _emap.list_self_entities()
                            for _se in _self_ents:
                                _sense_result = _sense.execute(entity_name=_se.name)
                                if _sense_result.success and _sense_result.output:
                                    _auto_sense_parts.append(f"Body state ({_se.name}): {_sense_result.output}")
                    except Exception:
                        log_swallowed_exception(
                            site="loop_perception.py:auto_sense:self_sense", context={"step": step_num}
                        )
                elif _sense is not None and _presence_tool is None and _auto_fire_tools:
                    # Observable signal that interoception was
                    # skipped despite ``sense`` being registered.
                    # Avoids the silent-no-op that the architecture
                    # review flagged if a future auto-fire tool
                    # roster doesn't expose an entity_map.
                    logger.debug(
                        "auto-sense interoception skipped: no auto-fire tool exposes _entity_map "
                        "(sense tool present but cannot be dispatched per-entity)",
                    )

                if _auto_sense_parts:
                    _auto_sense_text = "\n".join(_auto_sense_parts)
        except Exception:
            log_swallowed_exception(site="loop_perception.py:auto_sense:section", context={"step": step_num})
        else:
            # Outside the try (#863, owner 2026-11-27: fail loud): a fault building the trace is the caller's own.
            if _auto_sense_text:
                from maxim.simulation.sim_logger import sim_log

                _n_entities = _auto_sense_text.count("[SCENE]") + _auto_sense_text.count("[YOU]")
                sim_log("PERCEPTION", f"auto-sense: {_n_entities} entities, body state updated")
    return _auto_sense_text


def truncate_auto_sense(content: str, max_tokens: int) -> str:
    """The auto-sense section cut to a token budget: its first ``max(1, max_tokens // 15 - 1)`` lines."""
    return "\n".join(content.split("\n")[: max(1, max_tokens // 15 - 1)])


def add_auto_sense_section(budgeter: Any, context: Any, *, priority: Any) -> None:
    """Auto-sense: passive perception of surroundings + body state, injected by the agent loop's auto-sense sweep
    (section 1.15) as ``context.auto_sense_context``: added to ``budgeter`` (``PromptBudgeter.add``) as a truncatable
    data section under ``AUTO_SENSE_HEADER`` at the caller's ``priority`` (the AUT: ``SectionPriority.IMPORTANT``);
    nothing when there is no text."""
    _auto_sense = getattr(context, "auto_sense_context", "") or ""
    if _auto_sense:
        budgeter.add(
            "auto_sense",
            _auto_sense,
            priority,
            truncatable=True,
            min_tokens=AUTO_SENSE_MIN_TOKENS,
            truncate_fn=truncate_auto_sense,
            source="data",
            header=AUTO_SENSE_HEADER,
        )
