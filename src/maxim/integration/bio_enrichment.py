"""BioEnrichmentPipeline — source-agnostic text enrichment via bio-systems.

The thalamic relay for text: all text the agent processes can pass
through this pipeline.  Novelty gating ensures only interesting inputs
get the full enrichment treatment (~26ms budget).

Architecture:
- Novelty gate via ``TextSalienceScorer`` (from ``runtime/gating.py``)
- Parallel queries to hippocampus, NAc, ATL, ComponentIndex
- Returns structured ``EnrichmentResult`` with memories, predictions,
  concepts, affordances, and overall valence

Consumers:
- ThinkTool (always enriched, L1)
- Text percepts (gated by novelty threshold, L1)
- Future: internet search results, audio transcripts
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from maxim.utils.command_text import event_may_hold_command_text, may_hold_command_text
from maxim.utils.prompt_text import RECALLED_WORDS_MAX_CHARS, frame_external
from maxim.memory.types import record_success
from maxim.utils.logging import log_swallowed_exception

if TYPE_CHECKING:
    from maxim.decisions.nac import NAc
    from maxim.embodiment.component_index import ComponentIndex
    from maxim.embodiment.component_registry import ComponentRegistry
    from maxim.embodiment.reflex import ReflexRegistry
    from maxim.memory.atl import ATL
    from maxim.memory.hippocampus import Hippocampus
    from maxim.runtime.gating import TextSalienceScorer
    from maxim.similarity.ec import EntorhinalCortex

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


# An enrichment memory's valence from its outcome (#991): success leans approach, failure avoid, and an
# unknown outcome (a percept, #843) neither. The sign is the invariant; the +-0.3 magnitudes (they predate
# #991) and unknown's 0.0 are an innate prior -- revisit if valence ever ranks, filters or caps memories,
# or feeds a salience or a credit.
_OUTCOME_VALENCE: dict[bool | None, float] = {True: 0.3, False: -0.3, None: 0.0}


@dataclass(frozen=True, slots=True)
class EpisodicSummary:
    """One-line summary of a past episode surfaced by hippocampal recall."""

    memory_id: str
    summary: str
    valence: float  # -1 to +1
    relevance: float  # 0 to 1 (match score)


@dataclass(frozen=True, slots=True)
class CausalPrediction:
    """NAc prediction for a recognized event/action."""

    event: str
    outcome: str
    confidence: float  # 0 to 1
    valence: str  # "positive" / "negative" / "neutral"


@dataclass(frozen=True, slots=True)
class ConceptLink:
    """ATL concept association surfaced by spreading activation."""

    concept: str
    category: str
    activation: float  # 0 to 1
    concept_id: str = ""  # ATL record id, so rendering it can count as a use (honest activation)


@dataclass(frozen=True, slots=True)
class EnrichmentResult:
    """Bio-system associations surfaced for a text input.

    Each field represents one bio-system's contribution to the
    agent's understanding of the input text.
    """

    memories: tuple[EpisodicSummary, ...] = ()
    predictions: tuple[CausalPrediction, ...] = ()
    concepts: tuple[ConceptLink, ...] = ()
    affordances: tuple[str, ...] = ()
    recent_context: tuple[str, ...] = ()  # WMS summaries (recent actions/outcomes)
    valence: float = 0.0  # overall approach/avoid signal (-1 to +1)
    novel: bool = True  # whether the novelty gate fired
    reflexes_fired: tuple[str, ...] = ()  # names of reflexes whose response ACTED this tick


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EnrichmentContext:
    """Context for enrichment — goal, recent thoughts, entity names."""

    active_goal: str | None = None
    goal_keywords: tuple[str, ...] = ()
    recent_thoughts: tuple[str, ...] = ()  # last 3 thoughts for convergence
    entity_names: tuple[str, ...] = ()  # known entity names
    resolved_entities: tuple[str, ...] = ()  # entity refs resolved by ImaginationTrigger
    # The user's words this turn, when the text being enriched IS them (the loop's percept path); "" for a thought
    # or a deliberation cycle.
    user_input: str = ""
    # The record those words became at arrival (``take_user_input``), "" if none: the turn's own capture, stored before
    # the query, would otherwise recall itself (Session R F11/N6; by identity since #1573, earlier copies are memories).
    own_capture_id: str = ""

    def to_gating_context(self) -> Any:
        """Convert to GatingContext for the scorer."""
        from maxim.runtime.gating import GatingContext

        return GatingContext(
            active_goal=self.active_goal,
            goal_keywords=self.goal_keywords,
        )


class BioEnrichmentPipeline:
    """Thalamic relay for text — gates and enriches via bio-systems.

    All text the agent processes can pass through this pipeline.
    Novelty gating ensures only interesting inputs get the full
    enrichment treatment (prevents wasting ~26ms on "hello").

    Latency budget: < 50ms total (no LLM call).

    Example::

        pipeline = BioEnrichmentPipeline(
            scorer=text_scorer,
            hippocampus=hippo,
            nac=nac,
        )
        result = pipeline.enrich("the rusty gate blocks the path", context=ctx)
        if result is not None:
            print(result.memories)     # past episodes about gates/rust
            print(result.predictions)  # NAc predictions for force/unlock
            print(result.affordances)  # available physical actions
    """

    def __init__(
        self,
        *,
        scorer: TextSalienceScorer | None = None,
        hippocampus: Hippocampus | None = None,
        nac: NAc | None = None,
        atl: ATL | None = None,
        ec: EntorhinalCortex | None = None,
        encoder: Any | None = None,
        component_index: ComponentIndex | None = None,
        component_registry: ComponentRegistry | None = None,
        reflex_registry: ReflexRegistry | None = None,
        novelty_threshold: float = 0.4,
        agent_id: str = "",
        trace_agent_id: str = "",
    ) -> None:
        self._scorer = scorer
        self._hippocampus = hippocampus
        self._nac = nac
        self._atl = atl
        self._ec = ec
        self._encoder = encoder  # LinguisticEncoder for graph-based retrieval
        self._component_index = component_index
        self._component_registry = component_registry
        self._reflex_registry = reflex_registry
        self._novelty_threshold = novelty_threshold
        self._agent_id = agent_id
        # Logging only (Exp 63's trace attribution): ``agent_id`` above switches on per-agent reads (aversions,
        # reward bias), so the trace's label is kept apart from it and changes no behaviour.
        self._trace_agent_id = trace_agent_id
        self._unrendered_episodes = 0  # recalled episodes that rendered as "past experience" (#1444)
        self._turn_capture_id = ""  # the record ``_turn_input`` became at arrival, "" if none (#1573)
        self._turn_input = ""  # the latest user words the percept path enriched: the turn a thought belongs to

    def enrich(
        self,
        text: str,
        *,
        context: EnrichmentContext | None = None,
        bypass_gate: bool = False,
        working_memory: Any | None = None,
        evaluate_reflexes: bool = True,
    ) -> EnrichmentResult | None:
        """Enrich text with bio-system associations.

        Returns None if the novelty gate rejects the input (familiar,
        low salience).  Pass ``bypass_gate=True`` for think tool calls
        (always enrich deliberate thoughts).

        Args:
            text: Input text to enrich.
            context: Goal, recent thoughts, entity names.
            bypass_gate: Skip novelty gating (for explicit think calls).
            working_memory: Optional WorkingMemorySet.  When provided,
                recent actions/outcomes are summarized and included in the
                result.  This is the PFC's short-term/working-memory
                retrieval path — even in a fresh session, the agent's
                recent actions inform the next decision.
            evaluate_reflexes: Run the reflex registry on the text (the body
                responds before the mind decides). ``False`` for a recall-only
                enrichment: the loop's addressed input that the PFC gate
                rejected (D5) is recalled for, but its reflexes stay behind the
                gate until #1178's L5 fix moves them.

        Returns:
            EnrichmentResult or None if below threshold.
        """
        if not text or not text.strip():
            return None

        ctx = context or EnrichmentContext()

        # Novelty gate (unless bypassed for explicit think calls)
        if not bypass_gate and self._scorer is not None:
            gating_ctx = ctx.to_gating_context()
            # Wire 2 (release_0_9_1.md Stage 3): inject the per-agent
            # Pavlovian aversion snapshot.  The scorer will not call
            # NAc — the read happens here so the snapshot stays
            # consistent across the (potentially slow) scoring call.
            # Per-agent isolation: ``self._agent_id`` was bound at
            # pipeline construction (AgentFactory wires per-agent).
            aversions = self._snapshot_learned_aversions()
            if aversions:
                from dataclasses import replace as _replace

                gating_ctx = _replace(gating_ctx, learned_aversions=aversions)
            score = self._scorer.score(text, gating_ctx)

            # Wire 2 JSONL emission (pre-merge bio-fidelity review B1
            # fold): emit a structured ``WIRE_2_AVERSION`` event when
            # an aversion match would lift salience.  This mirrors
            # Wire 3's ``WIRE_3_FILTER`` emission — Roy-3 analyses
            # need to distinguish "Pavlovian aversion did the work"
            # from "the percept was inherently salient via the NAc
            # link signal."  Without this, the wire's behavioral
            # contribution is structurally unmeasurable in post-hoc
            # JSONL.  Emit only when an aversion DID match (zero-cost
            # for cold-start agents).
            if aversions:
                self._emit_wire_2_aversion_event(text, aversions, score)

            if score.combined < self._novelty_threshold:
                return None

        # Extract keywords for bio-system queries
        keywords = self._extract_keywords(text)

        # Query bio-systems (each handles None gracefully)
        memories, memory_paths, goal_path_horizon, goal_path_holes, own_ids, recall_failed = (
            self._query_hippocampus_traced(text, keywords, context=ctx)
        )
        predictions = self._query_nac(keywords)
        concepts = self._query_atl(keywords)
        affordances = self._query_component_index(text, resolved_entities=ctx.resolved_entities)
        recent_context = self._query_working_memory(working_memory)

        # Structured trace for JSONL capture
        _trace = log.info
        _trace(
            "enrichment trace",
            extra={
                "event": "enrichment_trace",
                "data": {
                    "agent_id": self._trace_agent_id,
                    "query_text": text[:120],
                    "keywords": keywords[:8],
                    "goal": (getattr(ctx, "active_goal", "") or "")[:80] if ctx else "",
                    "memories": len(memories),
                    # Exp 63: which memories surfaced, by which path, and what the store held at the query's entry
                    # (its highest stored capture_seq and the unstored numbers below it; a None horizon means the
                    # read failed, and the JSONL drops the key; docs/experiments/exp63_carried_recall_prereg.md).
                    "memory_ids": [m.memory_id for m in memories],
                    "memory_paths": memory_paths,
                    "goal_path_horizon": goal_path_horizon,
                    "goal_path_holes": goal_path_holes,
                    "own_ids": own_ids,  # the turn's own records, excluded on every path (#1573)
                    # Exp 63b's I1: the whole text the cue path queried (never cut: a cut query keys differently), and
                    # whether the recall itself failed (the outer handler below), so a short result is told apart. A
                    # failed graph path is not counted (its own handler, inert in production: D6).
                    "cue_text": text,
                    "recall_failed": recall_failed,
                    "reflexes_evaluated": evaluate_reflexes,  # False: recall only, the gate rejected the text (Exp 09b)
                    "predictions": len(predictions),
                    "concepts": len(concepts),
                    "affordances": len(affordances),
                    "recent_context": len(recent_context),
                    "hippocampus_wired": self._hippocampus is not None,
                    "nac_wired": self._nac is not None,
                    "hippocampus_size": len(getattr(self._hippocampus, "_memories", {}))
                    if self._hippocampus is not None
                    else 0,
                    "nac_sigs": list(self._nac._links.keys())[:8] if self._nac is not None else [],
                },
            },
        )

        # Compute overall valence from memories + predictions
        valence = self._compute_valence(memories, predictions)

        # Reflex evaluation: innate body responses to percept signals.
        # Fires BEFORE the LLM deliberates — the body responds before the
        # mind decides.  Predictions are passed in (not re-queried) for
        # pre-emption suppression.
        latent_affordance_strs: list[str] = []
        reflexes_fired = (
            self._evaluate_reflexes(text, tuple(predictions), latent_affordance_strs) if evaluate_reflexes else ()
        )

        # Merge latent affordances into affordances (reflex-triggered
        # motor programs the agent can take — "dodge", "block", etc.)
        all_affordances = list(affordances) + latent_affordance_strs

        # Track 4: Emit enrichment transparency logs so display/JSONL
        # captures WHAT each bio-system contributed, not just that it did.
        self._log_enrichment_contributions(memories, predictions, concepts, all_affordances, recent_context)

        return EnrichmentResult(
            memories=tuple(memories),
            predictions=tuple(predictions),
            concepts=tuple(concepts),
            affordances=tuple(all_affordances),
            recent_context=tuple(recent_context),
            valence=valence,
            novel=True,
            reflexes_fired=reflexes_fired,
        )

    def format_thought_response(self, result: EnrichmentResult) -> str:
        """Format an EnrichmentResult as a human-readable thought response.

        This is what the LLM sees as the think tool's "system response."
        """
        lines: list[str] = []

        if result.memories:
            lines.append("Your experience suggests:")
            for mem in result.memories[:3]:
                valence_icon = "+" if mem.valence > 0 else "-" if mem.valence < 0 else "~"
                lines.append(f"  [{valence_icon}] {mem.summary}")

        if result.predictions:
            lines.append("Predictions from past actions:")
            for pred in result.predictions[:3]:
                conf_word = "high" if pred.confidence >= 0.7 else "moderate"
                outcome = pred.outcome
                if event_may_hold_command_text(pred.event):
                    outcome = frame_external("recalled_cause", outcome, secret=True)
                lines.append(f"  - {pred.event} → {outcome} ({conf_word} confidence, {pred.valence})")

        if result.concepts:
            # ATL names are stored text (formed from what the agent heard and did), so framed (#1516 F15).
            # A concept promoted from a learned link is named after it, outcome included, so those get their own frame.
            links: tuple[list[str], list[str]] = ([], [])
            for c in result.concepts[:5]:
                links[event_may_hold_command_text(c.concept)].append(c.concept)
            for secret, names in enumerate(links):
                if names:
                    shown = frame_external("recalled_concepts", ", ".join(names), secret=bool(secret))
                    lines.append(f"Related concepts: {shown}")

        if result.affordances:
            lines.append(f"Available actions (use via use tool): {', '.join(result.affordances[:5])}")

        if result.recent_context:
            lines.append("Recent actions and outcomes:")
            for rc in result.recent_context[:5]:
                lines.append(f"  - {rc}")

        if not lines:
            return ""

        text = "\n".join(lines)
        self._activate_rendered(result)
        return text

    def _activate_rendered(self, result: EnrichmentResult) -> None:
        """Count what the formatter just put in front of the LLM -- and only that (Phase 1).

        The render caps are the consumption boundary: ``_query_hippocampus`` may surface more
        episodes than the three rendered, and those were not used. Every ``enrich`` caller renders
        through this formatter, so this is the pipeline's one activation point.
        """
        from maxim.memory.layer import activate_after_use

        if result.memories:
            activate_after_use(self._hippocampus, (m.memory_id for m in result.memories[:3]), source="enrichment")
        if result.concepts:
            # _query_atl dedups by NAME, so a shared name counts its first concept only -- which is
            # the one rendered.
            ids = [c.concept_id for c in result.concepts[:5] if c.concept_id]
            if ids:
                activate_after_use(self._atl, ids, source="enrichment")

    @staticmethod
    def _log_enrichment_contributions(
        memories: list[EpisodicSummary],
        predictions: list[CausalPrediction],
        concepts: list[ConceptLink],
        affordances: list[str],
        recent_context: list[str],
    ) -> None:
        """Emit sim_enrichment logs for each bio-system that contributed."""
        try:
            from maxim.simulation.sim_logger import sim_enrichment
        except ImportError:
            return

        if memories:
            # The summaries' framed (recalled) text is never logged: the activity stream is read back by consumers
            # this pipeline does not frame for, so a log line carries the frame-free part and the memory id (F18).
            from maxim.utils.content_safety import drop_unbalanced_frames, outside_tool_output

            summaries = [
                f"{_frame_free(drop_unbalanced_frames(outside_tool_output(m.summary))[0])[:60]} [{m.memory_id[:8]}]"
                for m in memories[:3]
            ]
            sim_enrichment("hippocampus", f"{len(memories)} episode(s): {'; '.join(summaries)}")

        if predictions:
            pred_strs = [f"{p.event}→{p.outcome} ({p.confidence:.0%})" for p in predictions[:3]]
            sim_enrichment("nac", f"{len(predictions)} prediction(s): {', '.join(pred_strs)}")

        if concepts:
            # ATL names are stored text, framed in the prompt and never logged (#1516 F15): the count and ids only.
            ids = ", ".join(c.concept_id[:8] for c in concepts[:5] if c.concept_id) or "no ids"
            sim_enrichment("atl", f"{len(concepts)} concept(s): [{ids}]")

        if affordances:
            sim_enrichment("component_index", f"{len(affordances)} affordance(s): {', '.join(affordances[:5])}")

        if recent_context:
            sim_enrichment("working_memory", f"{len(recent_context)} recent action(s)")

    def _evaluate_reflexes(
        self,
        text: str,
        predictions: tuple[CausalPrediction, ...],
        latent_out: list[str] | None = None,
    ) -> tuple[str, ...]:
        """Evaluate reflex registry against percept text.

        Reflexes fire tools (damage_component, set_entity_sensor) as
        automatic body responses.  The pain pipeline handles NAc learning
        — no separate Reaction is emitted.

        When reflexes fire and ``_entity_root`` is set, also collects
        latent motor programs (dodge, block, brace) from ALL body
        modulators that pass integrity gating.  These are appended to
        ``latent_out`` for merging into the affordances tuple.

        Returns the names of reflexes whose response ACTED (the tool ran and
        did not report failure). Triggered-but-failed and suppressed reflexes
        are reported in telemetry, not returned, and do not surface latent
        motor programs — a reflex that did not act offers no evasive options.
        """
        if self._reflex_registry is None:
            return ()

        # evaluate() RUNS body tools (damage_component), so once it returns,
        # the firings are fact. The names are computed first and returned
        # whatever happens after: every enrich() caller swallows an exception
        # quietly, so letting a later failure propagate would drop the whole
        # enrichment AND still hide the firing. Only telemetry follows, and it
        # is contained and reported (Stage-1) — it can never erase the result.
        try:
            firings = self._reflex_registry.evaluate(
                text,
                predictions=predictions,
                execute_tool=self._dispatch_reflex_tool,
            )
        except Exception:
            log_swallowed_exception()
            return ()
        if not firings:
            return ()
        names = tuple(f.reflex_name for f in firings if f.acted)

        # Surface latent motor programs from ALL body modulators — only when
        # the body actually responded. Whole-body response: an attack to torso
        # also surfaces dodge (legs) and block (arms). Contains its own failures.
        if names and latent_out is not None:
            self._collect_latent_affordances(latent_out)

        try:
            from maxim.simulation.sim_logger import sim_enrichment

            details = [
                f"{f.reflex_name}({f.tool}, intensity={f.effective_intensity:.2f}, {f.outcome})" for f in firings
            ]
            sim_enrichment("reflex", f"{len(names)}/{len(firings)} reflex(es) acted: {', '.join(details)}")
            if latent_out:
                sim_enrichment("latent", f"{len(latent_out)} motor program(s): {', '.join(latent_out[:5])}")
        except Exception:
            log_swallowed_exception()
        return names

    def _collect_latent_affordances(self, out: list[str]) -> None:
        """Collect integrity-gated latent affordances from all body modulators.

        Called when reflexes fire — surfaces motor programs the agent
        could take in response (dodge, block, brace).  Only available
        affordances (passing integrity threshold) are included.
        """
        entity_root = getattr(self, "_entity_root", None)
        if entity_root is None:
            return

        seen: set[str] = set()
        try:
            for mod in entity_root.modulators.values():
                if not hasattr(mod, "available_latent_affordances"):
                    continue
                for la in mod.available_latent_affordances():
                    if la.name not in seen:
                        seen.add(la.name)
                        label = f"{la.name} — {la.description}" if la.description else la.name
                        out.append(label)
        except Exception as e:
            log.debug("Latent affordance collection failed: %s", e)

    def _dispatch_reflex_tool(self, tool_name: str, **params: Any) -> Any:
        """Dispatch a reflex tool invocation.

        Called by ReflexRegistry.evaluate() for each reflex that fires.
        The tool dispatch is intentionally simple — reflexes only use
        tools that operate on the embodiment (damage_component,
        set_entity_sensor), not full agent tools.

        The actual tool instances are set via ``_reflex_damage_tool`` and
        ``_reflex_sensor_tool`` attributes, wired by the orchestrator
        after pipeline construction.
        """
        if tool_name == "damage_component":
            tool = getattr(self, "_reflex_damage_tool", None)
            if tool is not None:
                return tool.execute(**params)
        elif tool_name == "set_entity_sensor":
            tool = getattr(self, "_reflex_sensor_tool", None)
            if tool is not None:
                return tool.execute(**params)
        # A wiring fault, not a body state: raise so ReflexRegistry.evaluate
        # records the firing as ``failed`` and reports it (Stage-1). This used
        # to return None at DEBUG, which counted as the body having responded.
        raise RuntimeError(f"reflex tool {tool_name!r} is not wired on this BioEnrichmentPipeline")

    # -- Private query methods -------------------------------------------------

    @staticmethod
    def _query_working_memory(working_memory: Any | None) -> list[str]:
        """Summarize recent actions/outcomes from WorkingMemorySet.

        This is the PFC's working-memory retrieval path.  Even in a fresh
        session with no episodic memories, the agent's recent actions and
        their outcomes are available to inform the next decision.
        """
        if working_memory is None:
            return []
        try:
            from maxim.agents.working_memory import WorkingMemoryKind

            # Pull recent outcomes and conversations (last 5). Each entry renders by the provenance it was stored
            # with (``WMEntry.prompt_text``, #1519): a stored percept's outside text is never shown raw.
            relevant_kinds = {
                WorkingMemoryKind.OUTCOME,
                WorkingMemoryKind.CONVERSATION,
                WorkingMemoryKind.PERCEPT,
            }
            entries = working_memory.by_kind(relevant_kinds, limit=5)
            summaries = [shown for shown in (entry.prompt_text() for entry in entries) if shown]
            return summaries
        except Exception:
            return []

    def _snapshot_learned_aversions(self) -> dict[str, float] | None:
        """Snapshot ``NAc.get_percept_aversions`` for the gating-context inject.

        Wire 2 (release_0_9_1.md Stage 3).  Returns ``None`` when no NAc
        is wired, when no agent_id is set, or when NAc raises.  The
        scorer treats ``None`` and an empty dict as identical opt-out
        signals.  Failures are logged at DEBUG (not WARNING) to keep
        the salience hot path quiet; this surface is purely
        informational and a temporary NAc read failure must not break
        text scoring.
        """
        if self._nac is None or not self._agent_id:
            return None
        try:
            return self._nac.get_percept_aversions(agent_id=self._agent_id)
        except Exception as exc:
            log.debug("Wire 2 aversion snapshot failed: %s", exc)
            return None

    def _emit_wire_2_aversion_event(
        self,
        text: str,
        aversions: dict[str, float],
        score: Any,
    ) -> None:
        """Emit ``WIRE_2_AVERSION`` sim_log event for Roy-3 disambiguation.

        Wire 2 (release_0_9_1.md Stage 3), pre-merge bio-fidelity review
        B1 fold.  Mirrors Wire 3's ``WIRE_3_FILTER`` emission shape:
        post-hoc JSONL analysis needs to distinguish "Pavlovian aversion
        lifted salience" from "the percept fired high salience via the
        existing NAc link signal."  Without this event the wire's
        behavioral contribution is structurally unmeasurable.

        Emits only when an aversion DID match the percept; cold-start
        agents and percept-vocab disjoint percepts produce no event.
        Best-effort — sim_log import failures swallow silently (the
        salience hot path must not break on observability failures).
        """
        try:
            from maxim.runtime.gating import _match_learned_aversion
            from maxim.simulation.sim_logger import sim_log
        except Exception:
            return
        words = {w for w in text.strip().lower().replace("_", " ").split() if w}
        magnitude, matched_class = _match_learned_aversion(words, aversions)
        if magnitude <= 0.0 or matched_class is None:
            return
        try:
            sim_log(
                "WIRE_2_AVERSION",
                f"wire_2: aversion={magnitude:.2f} entity_class={matched_class}",
                {
                    "matched_entity_class": matched_class,
                    "aversion_magnitude": round(magnitude, 4),
                    "salience_combined": round(getattr(score, "combined", 0.0), 4),
                    "salience_base": round(getattr(score, "salience", 0.0), 4),
                    "percept_words_sample": sorted(words)[:8],
                    "n_aversions": len(aversions),
                },
                agent_id=self._agent_id or None,
            )
        except Exception as exc:
            log.debug("WIRE_2_AVERSION emit failed: %s", exc)

    def _extract_keywords(self, text: str) -> list[str]:
        """The content keys of ``text``, in order and once each: ``memory/text.py``'s one standard (owner decision D3,
        2026-10-24), the same function every store keys its text with, so a cue and a stored record agree on what a
        word is ("Denny's" is ``denny``; "color?" is ``color``)."""
        from maxim.memory.text import key_tokens

        return list(dict.fromkeys(key_tokens(text)))

    def _query_hippocampus(
        self,
        text: str,
        keywords: list[str],
        context: "EnrichmentContext | None" = None,
    ) -> list[EpisodicSummary]:
        return self._query_hippocampus_traced(text, keywords, context=context)[0]

    def _query_hippocampus_traced(
        self,
        text: str,
        keywords: list[str],
        context: "EnrichmentContext | None" = None,
    ) -> tuple[list[EpisodicSummary], list[str], int | None, list[list[int]], list[str], bool]:
        """Search hippocampus for episodes matching the text.

        Four retrieval paths, tried in order:
        1. **Graph path**: encode text → EC pattern complete → retrieve_on_cue
           (spreading activation on binding graph) → reverse index → memories.
           This is the INTENDED associative path, and it is inert in production: it walks
           ``Hippocampus._binding_graph``, which never grows on the percept path because
           ``memory/episode.py::apply_hebbian_on_close`` is Dormant (one node per percept, bugs
           ledger D6; ledger T3-7). Nothing links a "fire" concept to pain here. See
           ``docs/plans/grounding.md``.
        2. **Cue path** (#1447): the input's own content words, ranked by ``recall(query=text)``. Before it, nothing
           cued on what was just said: Talk's goal is the constant "converse with the user", so a question only
           surfaced its answer when recency happened to.
        3. **Goal path**: query by goal (when goal matches prior sessions).
        4. **Substring path**: legacy full-text search (fallback).

        The turn's own records are never recalled: its arrival capture (``context.own_capture_id``, inherited by the
        turn's deliberation cycles and thoughts) and any later record holding its words (``Hippocampus.turn_records``).
        They are excluded before every path's limit, so they cost no place; an earlier record of those words is an
        earlier episode and is recalled like any other (#1573). On the cue, goal and substring paths an episode stored
        many times takes one place (``distinct_copies``), so repeats cannot crowd out what they ask about; the graph
        path takes no collapse (inert, D6).
        """
        if self._hippocampus is None:
            return [], [], None, [], [], False

        summaries: list[EpisodicSummary] = []
        paths: list[str] = []  # parallel to ``summaries`` (appended with it): which retrieval path surfaced each
        seen_ids: set[str] = set()
        horizon: int | None = None
        holes: list[list[int]] = []

        # This turn's own words: the percept path names them; a deliberation cycle or a thought enriches the model's
        # text and inherits the turn's (design review SF4), so the just-stored capture is never "earlier input".
        turn_input = (getattr(context, "user_input", "") or "") if context else ""
        if turn_input:
            self._turn_input = turn_input
            self._turn_capture_id = getattr(context, "own_capture_id", "") or ""
        own_ids = self._turn_own_ids(self._hippocampus)

        def _add_memory(mem: Any, relevance: float, path: str) -> None:
            if mem.id in seen_ids:
                return
            seen_ids.add(mem.id)
            summary = self._summarize_episode(mem)
            valence = getattr(mem, "valence", None)
            if valence is None:
                # A record carries no valence of its own: read its outcome, whichever kind it is (#991;
                # every episode read as a failure). Unknown (a percept, #843) is neutral.
                valence = _OUTCOME_VALENCE[record_success(mem)]
            summaries.append(
                EpisodicSummary(
                    memory_id=mem.id,
                    summary=summary,
                    valence=float(valence),
                    relevance=relevance,
                )
            )
            paths.append(path)

        try:  # what the store held at entry (Exp 63): a failed read loses only the trace's horizon, never recall
            horizon, holes = self._hippocampus.stored_capture_seqs()
            horizon, holes = int(horizon), [[int(a), int(b)] for a, b in holes]
        except Exception:  # noqa: BLE001 -- logged; the trace then has no horizon, which Exp 63's C5 aborts on
            horizon, holes = None, []
            log_swallowed_exception()

        try:
            # Path 1: Graph-based retrieval via spreading activation.
            # Encode percept → EC READ-ONLY pattern completion → spreading
            # activation on binding graph → ATL concept names → hippocampus
            # recall by concept.
            if self._encoder is not None and self._ec is not None:
                try:
                    embedding = self._encoder.embed(text)
                    if embedding is not None:
                        from maxim.similarity.ec import PatternResult

                        # Gate 1 / D1: this is the SECOND live recall path
                        # against the shared EC, and it bypassed the geometry
                        # guard entirely — ask the encoder what space it
                        # produces rather than passing None.
                        #
                        # D8 (1.2 gate 3, measured 2026-09-05, verdict
                        # separate-required): this is a RECALL, so it goes
                        # through the read-only completion. The old call to
                        # pattern_complete_or_separate moved the matched
                        # centroid ~1/(n+1) and incremented its member count
                        # per query — "intentional reconsolidation" whose
                        # measured cost was min_cos 0.9521 over one
                        # session-scale workload plus counts conflating query
                        # traffic with observation evidence in merge weighting.
                        pr: PatternResult = self._ec.pattern_complete_readonly(
                            embedding,
                            "text",
                            geometry=self._encoder.geometry_for(embedding, "text"),
                        )
                        if not pr.is_new and pr.similarity > 0.3:
                            # Found a known substrate node — spread activation
                            activated = self._hippocampus.retrieve_on_cue(pr.node_id, limit=5, multi_hop=True)
                            # Map activated substrate nodes → ATL concept names
                            # → hippocampus recall by concept. Substrate node_id
                            # IS the ATL concept record_id (set by LinguisticEncoder).
                            if self._atl is not None and activated:
                                for node_id, activation in activated[:5]:
                                    concept = self._atl.get(node_id)
                                    name = getattr(concept, "name", "") if concept else ""
                                    if name:
                                        mems = self._hippocampus.recall(
                                            object_detected=name, limit=2, exclude_ids=own_ids
                                        )
                                        for mem in mems:
                                            _add_memory(mem, relevance=float(activation), path="graph")
                except Exception as e:
                    log.debug("Graph-based hippocampus query failed: %s", e)

            # Path 2: the cue -- what was just said (#1447), on the content-token ranker (#1064).
            if len(summaries) < 3:
                for mem in self._hippocampus.recall(query=text, limit=5, exclude_ids=own_ids, collapse_copies=True):
                    if len(summaries) >= 3:
                        break
                    _add_memory(mem, relevance=0.8, path="cue")

            # Path 3: Free-text query by goal (cross-session).
            # Uses recall(query=goal) for keyword-relevance ranking, NOT
            # recall(goal=goal) which does exact index key match. The index
            # stores LLM-generated plan text as goal keys, not the user's
            # sim goal, so exact match fails.
            if len(summaries) < 3:
                goal = getattr(context, "active_goal", None) if context else None
                if goal:
                    goal_results = self._hippocampus.recall(
                        query=goal, limit=5, exclude_ids=own_ids, collapse_copies=True
                    )
                    for mem in goal_results[:3]:
                        _add_memory(mem, relevance=0.7, path="goal")

            # Path 4: Substring fallback
            if len(summaries) < 3:
                results = self._hippocampus.search_by_content(text, limit=5, exclude_ids=own_ids, collapse_copies=True)
                for mem in results[:3]:
                    _add_memory(mem, relevance=0.5, path="substring")

            return summaries[:3], paths[:3], horizon, holes, list(own_ids), False
        except Exception:  # noqa: BLE001 -- logged; the trace's recall_failed carries it to Exp 63b's C5(L)
            log_swallowed_exception()
            return [], [], horizon, holes, list(own_ids), True

    def _turn_own_ids(self, hippocampus: Any) -> tuple[str, ...]:
        """The records this turn made, which recall never surfaces. A failed read costs at most one echo of the turn's
        later records, never the recall (as the horizon read above)."""
        capture_id = self._turn_capture_id
        if not capture_id:
            return ()
        try:
            return tuple(hippocampus.turn_records(capture_id, self._turn_input))
        except Exception:  # noqa: BLE001 -- logged; the arrival capture itself is still excluded
            log_swallowed_exception()
            return (capture_id,)

    def _query_nac(self, keywords: list[str]) -> list[CausalPrediction]:
        """Query NAc for causal predictions matching keywords.

        NAc stores event signatures under canonical shapes like
        ``tool:rusty_sword_slash``, while percept keywords are narrative
        words like ``"rusty"`` / ``"sword"`` / ``"slash"``. The exact
        ``get_links_for_event`` lookup will never match narrative
        keywords against compound tool signatures, so this delegates to
        ``scan_links_for_keywords``, which matches the keywords (already
        content keys, ``memory/text.py::key_tokens``) against each
        signature's own keys, then dedupes and sorts by confidence.
        """
        if self._nac is None:
            return []
        try:
            from maxim.decisions.causal_link import Valence

            links = self._nac.scan_links_for_keywords(
                keywords[:5],
                min_confidence=0.3,
                max_matches=10,
            )
            predictions: list[CausalPrediction] = []
            seen_events: set[str] = set()
            for link in links:
                if link.event_signature in seen_events:
                    continue
                seen_events.add(link.event_signature)
                # D56 (d). The `else` folded NEUTRAL and UNKNOWN into one
                # string — the single point where the typed layer's four-value
                # enum loses a distinction on the way out, irreversibly.
                # They are not the same claim: NEUTRAL is "observed, and it
                # taught nothing directional"; UNKNOWN is "not observed". A
                # reader that cannot tell them apart cannot tell a settled
                # question from an open one.
                if link.outcome_valence == Valence.POSITIVE:
                    valence_str = "positive"
                elif link.outcome_valence == Valence.NEGATIVE:
                    valence_str = "negative"
                elif link.outcome_valence == Valence.NEUTRAL:
                    valence_str = "neutral"
                else:
                    valence_str = "unknown"
                predictions.append(
                    CausalPrediction(
                        event=link.event_signature,
                        outcome=link.outcome_signature,
                        confidence=link.confidence,
                        valence=valence_str,
                    )
                )
            return predictions[:3]
        except Exception as e:
            log.debug("Bio-enrichment NAc query failed: %s", e)
            return []

    def _query_atl(self, keywords: list[str]) -> list[ConceptLink]:
        """Query ATL for related concepts matching keywords."""
        if self._atl is None:
            return []
        concepts: list[ConceptLink] = []
        try:
            for keyword in keywords[:3]:
                # By content word (D3): the cue's tokens and the concept names share one standard (the token index).
                results = self._atl.recall(limit=3, name_token=keyword)
                for concept in results:
                    name = getattr(concept, "name", str(concept))
                    category = getattr(concept, "category", "")
                    concepts.append(
                        ConceptLink(
                            concept=name,
                            category=category,
                            activation=0.7,
                            concept_id=getattr(concept, "id", ""),
                        )
                    )
            # Deduplicate
            seen: set[str] = set()
            unique: list[ConceptLink] = []
            for c in concepts:
                if c.concept not in seen:
                    seen.add(c.concept)
                    unique.append(c)
            return unique[:5]
        except Exception as e:
            log.debug("Bio-enrichment ATL query failed: %s", e)
            return []

    def _query_component_index(
        self,
        text: str,
        resolved_entities: tuple[str, ...] = (),
    ) -> list[str]:
        """Query ComponentIndex for available affordances matching text.

        When *resolved_entities* are provided (entity refs already resolved
        by ImaginationTrigger), loads their specs from ComponentRegistry
        and surfaces ALL affordance names with NAc valence annotations.
        This gives the agent a complete view of what the scene entities can
        do — "claw_strike [effective — worked well before]" (no danger label, #910) — instead
        of relying on text-similarity guesswork.

        Falls back to the text-similarity path when no resolved entities
        are available (fresh session, no ImaginationTrigger wired).

        When ATL + NAc are available, annotates each affordance with
        valence from substrate concept nodes. Decomposes affordance names
        into components (e.g., "fire_breath" → "fire", "breath") and
        checks NAc reward_bias on their substrate nodes. This is the
        "last mile" for cross-entity knowledge transfer — the agent sees an
        [effective] annotation from prior success with similar affordances on
        different entities. There is no danger label (#910): every writer clamps
        reward_bias to [0, max], so harm can only remove the label.
        """
        affordances: list[str] = []
        seen: set[str] = set()

        # Primary path: surface affordances from already-resolved entities.
        # ImaginationTrigger resolved these before enrichment runs, so we
        # know they're live scene entities with valid specs.
        if resolved_entities and self._component_registry is not None:
            for ref in resolved_entities:
                try:
                    spec = self._component_registry.get(ref)
                except (KeyError, Exception):
                    continue  # Unknown ref — skip, don't abort loop
                entity_spec = spec.get("entity", spec)
                entity_name = entity_spec.get("name", ref.rsplit("/", 1)[-1])
                for mod_spec in entity_spec.get("modulators", {}).values():
                    for aff_name in mod_spec.get("affordances", {}):
                        if aff_name in seen:
                            continue
                        seen.add(aff_name)
                        annotated = self._annotate_affordance_valence(aff_name)
                        affordances.append(f"{entity_name}: {annotated}")

        # Fallback: text-similarity search when no resolved entities available
        if not affordances and self._component_index is not None:
            try:
                matches = self._component_index.find_similar(text, k=3)
                for match in matches:
                    if match.score >= 0.5:
                        annotated = self._annotate_affordance_valence(match.name)
                        affordances.append(annotated)
            except Exception as e:
                log.debug("Bio-enrichment ComponentIndex query failed: %s", e)

        return affordances

    def _annotate_affordance_valence(self, affordance_name: str) -> str:
        """Annotate an affordance as ``[effective]`` when a component substrate node was rewarded.

        Decomposes the affordance name, looks up component substrate nodes in ATL and reads NAc
        ``reward_bias``. Effective or unlabeled, never "dangerous" (#910): every writer clamps
        ``reward_bias`` to ``[0, max]`` (load does not yet, #1102), so harm can only remove the label.
        Harm lives in ``percept_valences`` / ``cluster_fear`` and causal links, which this does not read
        (engram plan E3, option 1 deferred). Tier: learned (positive reward_bias only).

        Lookup is by EXACT chunk name (``atl.recall(name=chunk.text)``): a component close to its
        compound never forms its own node (it completes into the compound, #1120), and a paraphrase
        merged into another node's name is invisible. No live producer pays a positive reward into
        ``credit_node`` (#1120 audit; a loaded state can restore a positive bias via
        ``NAc.load_state``), so ``[effective]`` is unreachable from live experience today.
        """
        if self._nac is None or self._atl is None:
            return affordance_name

        try:
            from maxim.similarity.decomposer import AFFORDANCE_STRATEGY

            chunks = AFFORDANCE_STRATEGY.extract(affordance_name)

            max_bias = 0.0
            for chunk in chunks:
                concepts = self._atl.recall(name=chunk.text, category="substrate", limit=1)
                for concept in concepts:
                    max_bias = max(max_bias, self._nac.reward_bias(self._agent_id, concept.id))

            if max_bias > 0.01:
                return f"{affordance_name} [effective — worked well before]"
        except Exception as e:
            log.debug("Affordance valence annotation failed for '%s': %s", affordance_name, e)

        return affordance_name

    def _compute_valence(self, memories: list[EpisodicSummary], predictions: list[CausalPrediction]) -> float:
        """Compute overall valence signal from memories + predictions.

        Positive = approach (past success, predicted good outcomes).
        Negative = avoid (past pain, predicted failure).
        """
        signals: list[float] = []
        for mem in memories:
            signals.append(mem.valence)
        for pred in predictions:
            if pred.valence == "positive":
                signals.append(0.5 * pred.confidence)
            elif pred.valence == "negative":
                signals.append(-0.5 * pred.confidence)
        if not signals:
            return 0.0
        return max(-1.0, min(1.0, sum(signals) / len(signals)))

    def _summarize_episode(self, mem: Any) -> str:
        """Create a one-line summary from a recalled record: its action, goal, and what it heard, framed (#1444).

        What the episode heard (``input_text``: the user's words, a transcript, a narrated percept) used to be dropped,
        so a tool-less episode -- a fact the user stated -- rendered as "past experience" and never reached the prompt.
        It is stored text from outside the agent, replayed into every later session: a stored-injection channel. So it
        is rendered only inside an untrusted-content frame (``frame_tool_output``, external), NFKC-normalized and
        whitespace-collapsed BEFORE the bound so normalization cannot grow it past it, and labelled as earlier input,
        claiming no speaker (a narrated sim percept arrives on the same field). The outcome's own text is framed the
        same way. An episode with nothing to render still reads "past experience", now counted and logged once.
        """
        parts: list[str] = []
        # Tool action
        tool = mem.tool_name or ""  # both record kinds answer it (#995)
        if tool:
            success = record_success(mem)
            status = "succeeded" if success else "failed" if success is False else ""
            parts.append(f"{tool} {status}".strip())
        heard = _bounded_text(_input_text(mem), RECALLED_WORDS_MAX_CHARS)
        if heard:
            parts.append(f"earlier input: {frame_external('recalled_input', heard)}")
        # Goal context, after what was heard (a cut drops the later frame first). Intent goal, else active goal:
        # ``goal`` answers exactly that on both record kinds (#995). Stored text, often the user's: framed (#1516 F15,
        # N11).
        goal = _bounded_text(str(mem.goal or ""), _RECALLED_GOAL_MAX_CHARS)
        if goal:
            parts.append(f"(goal: {frame_external('recalled_goal', goal)})")
        # Outcome
        if hasattr(mem, "outcome") and hasattr(mem.outcome, "result"):
            said = _bounded_text(_result_text(mem.outcome.result), _RECALLED_RESULT_MAX_CHARS)
            if said:
                shown = frame_external("recalled_outcome", said, secret=may_hold_command_text(tool))
                parts.append(f"→ {shown}")

        if parts:
            return " ".join(parts)
        self._unrendered_episodes += 1
        if self._unrendered_episodes == 1:
            log.warning(
                "Bio-enrichment recalled an episode with nothing to render (memory %s); it reads 'past experience'. "
                "Further ones are counted in BioEnrichmentPipeline._unrendered_episodes, not logged",
                getattr(mem, "id", "?"),
            )
        return "past experience"


# Recalled text is bounded AFTER normalization (design review F7: NFKC can expand a character up to ~18x):
# ``utils/prompt_text.py::bounded_words``, whose ``RECALLED_WORDS_MAX_CHARS`` compression keeps too (#1137); 80 holds an
# outcome's gist.
_RECALLED_RESULT_MAX_CHARS = 80
_RECALLED_GOAL_MAX_CHARS = 40


def _input_text(mem: Any) -> str:
    """What a recalled record heard: both stored kinds answer ``input_text`` as a ``str``; any other reader-side
    record (a duck-typed one) has heard nothing this pipeline can render."""
    text = getattr(mem, "input_text", "")
    return text if isinstance(text, str) else ""


def _bounded_text(text: str, limit: int) -> str:
    from maxim.utils.prompt_text import bounded_words

    return bounded_words(text, limit)


def _result_text(result: Any) -> str:
    """The text an outcome said: a stored tool result's ``output`` (a string, or the string values inside it) and
    ``error``; a plain string result as is. A receipt (``{"delivered": True}``) says nothing."""
    from maxim.memory.text import text_values

    if isinstance(result, str):
        return result
    if isinstance(result, dict) and "output" in result:
        return " ".join([*text_values(result.get("output")), *text_values(result.get("error"))])
    return ""


def _frame_free(text: str) -> str:
    """A summary with its frames removed, as a log line shows it: whitespace collapsed and the labels a removed frame
    left empty (``(goal: )``, ``earlier input:``, a bare ``→``) dropped."""
    text = " ".join(text.split())
    text = re.sub(r"\(goal: \)|earlier input:(?= |$)|→(?= |$)", "", text)
    return " ".join(text.split())
