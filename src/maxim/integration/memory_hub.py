"""MemoryHub - Central coordinator for all memory-subsystem bridges.

The MemoryHub serves as the integration point between the Hippocampus
episodic memory system and external perception/decision/action systems.

Architecture:
                      ┌─────────────────────────────────────────┐
                      │            HIPPOCAMPUS                  │
                      │  ┌───────┐ ┌───────┐ ┌───────┐         │
                      │  │  SCN  │ │  NAc  │ │  EC   │         │
                      │  └───┬───┘ └───┬───┘ └───┬───┘         │
                      └──────┼─────────┼─────────┼──────────────┘
                             │         │         │
     ┌──────────────┬────────┴─────────┼─────────┴────────┬──────────────┐
     ▼              ▼                  ▼                  ▼              ▼
  Attention     Salience          Spatial            Fear           Planning
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal
from maxim.utils.logging import log_swallowed_exception

if TYPE_CHECKING:
    from collections.abc import Mapping

    from maxim.agents.fear_agent import FearAgent
    from maxim.attention.attention_network import AttentionNetwork
    from maxim.bridges.escalation_bridge import EscalationLearningBridge
    from maxim.bridges.fear_bridge import FearCircuitBridge
    from maxim.bridges.planning_bridge import PlanHistoryBridge
    from maxim.bridges.salience_bridge import SalienceMemoryBridge
    from maxim.bridges.spatial_bridge import SpatialMemoryBridge
    from maxim.decisions.nac import NAc
    from maxim.math.angular_gyrus import AngularGyrus
    from maxim.memory.atl import ATL
    from maxim.memory.cross_layer import CrossLayerGraph
    from maxim.memory.hippocampus import Hippocampus
    from maxim.memory.semantic_promoter import PromotionSource, SemanticPromoter
    from maxim.runtime.worker_pool import WorkerPool
    from maxim.salience.salience_network import SalienceNetwork
    from maxim.similarity.ec import EntorhinalCortex
    from maxim.spatial.spatial_map import SpatialMap
    from maxim.time.scn import SCN

from maxim.integration.session_end import end_session
from maxim.integration.session_ownership import SessionOwnership, SessionTicket
from maxim.utils.deadline import Deadline

logger = logging.getLogger(__name__)


def body_state_prompt_enabled() -> bool:
    """Exp 44 opt-in: should the executor's Embodiment be wired into the hub?

    ``MAXIM_ENABLE_BODY_STATE_PROMPT`` (the canonical ``maxim._offline.truthy``:
    1/true/yes/on, case-insensitive, whitespace-tolerant) routes ``instance.embodiment``
    into ``MemoryHub.embodiment`` at AgentFactory wiring time, which
    activates ``format_body_state_for_prompt`` → ``StructuredContext.
    body_state`` → the body_state prompt section + Acting Coach Layers 2+4.
    Default OFF: no production path has ever populated body_state (the
    prompt's body-state carrier is auto-sense), and flipping it on is a
    prompt-content behavioral delta that must go through the pre-registered
    ablation in docs/plans/deferred/acting_coach_body_state_ablation.md before it
    can become the default. Autouse env scrub:
    tests/conftest.py::_isolate_maxim_body_state_prompt_env.
    """
    import os

    # The one canonical parser (#1315 step 0b): ``maxim._offline`` is a top-level stdlib leaf, so the integration
    # layer takes no prompts-layer import for it (the reason this used to be a replica).
    from maxim._offline import truthy

    return truthy(os.environ.get("MAXIM_ENABLE_BODY_STATE_PROMPT"))


@dataclass
class MemoryHub:
    """Central hub coordinating all memory-subsystem bridges.

    The MemoryHub manages lifecycle, connectivity, and fault tolerance
    for all bridge modules. It provides a unified interface for:
    - Session lifecycle management
    - Cross-system queries
    - Consolidated sleep/consolidation
    - Health monitoring

    Example:
        # Create core memory systems
        hippocampus = Hippocampus()
        scn = SCN()
        nac = NAc()
        ec = EntorhinalCortex()

        # Create hub
        hub = MemoryHub(
            hippocampus=hippocampus,
            scn=scn,
            nac=nac,
            ec=ec,
        )

        # Connect external systems
        hub.connect(
            spatial=spatial_map,
            attention=attention_network,
            salience=salience_network,
        )

        # Claim the session (restores priors from memory on a fresh open); keep the ticket
        ticket = hub.on_session_start(owner=me)

        # During operation...
        boosts = hub.get_spatial_boosts("find mug")
        enriched = hub.enrich_salience(detections, goal="find mug")

        # End the session as its owner (consolidates learning)
        hub.on_session_end(ticket)
    """

    # Core memory systems (required)
    hippocampus: "Hippocampus"
    scn: "SCN"
    nac: "NAc"
    ec: "EntorhinalCortex"

    # Bridges (lazy-initialized via connect())
    _spatial_bridge: "SpatialMemoryBridge | None" = None
    _salience_bridge: "SalienceMemoryBridge | None" = None
    _plan_bridge: "PlanHistoryBridge | None" = None
    _escalation_bridge: "EscalationLearningBridge | None" = None
    _fear_bridge: "FearCircuitBridge | None" = None

    # External system references
    _spatial_map: "SpatialMap | None" = None
    _attention: "AttentionNetwork | None" = None
    _fear_agent: "FearAgent | None" = None
    _salience_network: "SalienceNetwork | None" = None

    # Session state. WHO owns the session, and who may end it, is the three-state ledger (#1438 PR 0):
    # CLOSED -> OPEN(gen, owner) -> ENDING -> CLOSED, every transition under its own lock. Only the ticket that
    # opened a generation ends it (see integration/session_ownership.py).
    _ownership: SessionOwnership = field(default_factory=SessionOwnership, repr=False, compare=False)
    # Whether a session was EVER opened on this hub. `_session_active` alone cannot
    # tell "nobody ever opened one" (the D41 defect) from "an inner scope opened and
    # already closed one" (the agent loop's normal start/end pair around a run) —
    # and warning on the second makes the guard fire on every clean shutdown.
    _session_ever_started: bool = False
    _session_start_time: float = 0.0
    # How much experience had been DRIVEN, and how much memory work this Hippocampus had done, when
    # the session opened (memory-strength Phase 2c-3). Both session-end paths compare against these
    # to raise ``ExperienceClockStalled``; see ``_assert_experience_advanced``.
    _session_advanced_us: int = 0
    _session_work_at_start: tuple[int, int] = (0, 0)
    # The hippocampus's change mark when the session end last saved it; None before (``hippocampus_unsaved``).
    _hippocampus_saved_mark: tuple[int, ...] | None = None
    _refs_pruned: bool = False  # ``_prune_dangling_refs`` ran (once per hub)

    # Disabled bridges (for fault isolation)
    _disabled_bridges: set[str] = field(default_factory=set)

    # Callbacks for memory deletion
    _deletion_callbacks: list[Callable[[str], None]] = field(default_factory=list)

    # Semantic embedding settings (Phase 4)
    embedding_persist_path: str = ""  # resolved lazily via _resolve_embedding_path()
    # Whether on_session_start restores the ATL, AngularGyrus and cross-layer graph from their files. The
    # builder decides, and must (#972: build_memory_hub requires it). False for an agent that restores
    # nothing: the write-but-don't-read agent (build_bio_stack(load_persisted=False), the sim orchestrator),
    # which declares its overwrites, and a factory agent built without auto_load, which does not -- over
    # an existing home its saves are refused.
    load_persisted: bool = True

    # Multi-layer memory (optional)
    atl: "ATL | None" = None
    angular_gyrus: "AngularGyrus | None" = None
    _cross_layer: "CrossLayerGraph | None" = None
    _promoter: "SemanticPromoter | None" = None

    # Concept extraction, grounding, context, and pattern completion (wired in _wire_multi_layer)
    _concept_extractor: Any = None
    _concept_grounder: Any = None
    _concept_context_builder: Any = None
    _pattern_completer: Any = None

    # WorkerPool for background concept memory processing (optional)
    worker_pool: "WorkerPool | None" = None

    # Motor learning (optional)
    cerebellum: Any = None  # Cerebellum for forward models + motor programs

    # Embodiment runtime (optional — for body state access + cascade evaluation)
    embodiment: Any = None

    # Long-horizon planning (optional)
    _plan_manager: Any = None

    # Salience integration hooks (S-0 infrastructure, wired in S-3/S-4)
    # Callbacks receive (memory_id, memory, salience, novelty) and can
    # modify the dynamic interest set or trigger concept extraction.
    _salience_callbacks: list[Callable] = field(default_factory=list)

    # Substrate path (P1): LinguisticEncoder routes text through EC → ATL.
    # Active when MAXIM_SUBSTRATE_PATH=1 and ATL is wired.
    _encoder: Any = None
    _substrate_enabled: bool = False

    # P4 multi-agent attribution: this hub's owning agent_id, used as
    # the fallback bio_integration stash key when a percept arrives
    # without PerceptContext.agent_id populated. Single-agent CLI/sim
    # paths today don't propagate agent_id through make_text_percept,
    # so the hub-owned fallback keeps the substrate→episode bridge
    # alive without re-introducing a process-global default key.
    # Multi-agent paths construct one MemoryHub per agent (see
    # build_memory_hub + AgentFactory), so the fallback never crosses
    # agents.
    agent_id: str = "default_agent"

    # C6 deprecation: raw construction is deprecated; production code goes
    # through build_memory_hub. Keyword-only, kept out of repr/compare so
    # the existing dataclass surface is unchanged.
    _allow_raw: bool = field(default=False, kw_only=True, repr=False, compare=False)
    _start_background_workers: bool = field(default=True, kw_only=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Initialize and wire core systems."""
        if not self._allow_raw:
            raise TypeError(
                "Raw MemoryHub() construction is rejected; use "
                "maxim.integration.memory_hub.build_memory_hub(...) instead. "
                "The builder always calls .connect() so PlanHistoryBridge, "
                "EscalationLearningBridge, and FearCircuitBridge are alive on "
                "every returned hub (see docs/plans/archive/memory_hub_unification.md) — "
                "two production CLI sites previously constructed MemoryHub() "
                "and never called .connect(), silently disabling all three "
                "bridges. Tests that need a bare hub may pass _allow_raw=True. "
                "(C6)"
            )
        # Resolve default embedding persist path lazily
        if not self.embedding_persist_path:
            from maxim.utils.paths import resolve_user_state

            self.embedding_persist_path = str(resolve_user_state("util/semantic_embeddings.npz"))

        # Connect SCN to Hippocampus for temporal-aware consolidation
        self.hippocampus.connect_scn(self.scn)

        # Register EC for memory deletion cleanup
        self.hippocampus.register_deletion_callback(self.ec.remove_signature)

        # Register NAc for memory deletion cleanup
        self.hippocampus.register_deletion_callback(self.nac.remove_memory)

        # Register SCN for temporal indexing on capture (not just consolidation)
        self.hippocampus.register_capture_callback(self._on_memory_captured_scn)

        # Register salience-aware capture hook (fires S-3/S-4 callbacks)
        self.hippocampus.register_capture_callback(self._fire_salience_callbacks)

        # Phase 4: Register for semantic embedding on capture
        if self.ec.semantic_enabled:
            self.hippocampus.register_capture_callback(self._on_memory_captured)
            # Also register embedding store for deletion cleanup
            if self.ec._embedding_store is not None:
                self.hippocampus.register_deletion_callback(self.ec._embedding_store.remove)
            logger.info("Semantic embedding enabled")

        # Wire substrate path (P1) when ATL is available and flag is set.
        # Must run BEFORE _wire_multi_layer because _wire_concept_extractor
        # (called from _wire_multi_layer) needs self._decomposer to be set.
        self._decomposer = None  # explicit init for type clarity
        self._wire_substrate_encoder()

        # Wire multi-layer memory (ATL, CrossLayerGraph, SemanticPromoter)
        if self.atl is not None:
            self._wire_multi_layer()

        logger.info("MemoryHub initialized with core systems")

    def _wire_substrate_encoder(self) -> None:
        """Wire the LinguisticEncoder for substrate path (P1).

        Gated by MAXIM_SUBSTRATE_PATH=1 env var and requires ATL.
        During Phase 1 (dual-write), the encoder runs alongside the
        legacy transcript_chunk path — both write, only legacy reads.

        Concept decomposition (post-P4): when spaCy is available and
        decomposition is enabled, the encoder breaks text inputs into
        concept-level chunks before encoding each independently.
        """
        import os

        if not os.environ.get("MAXIM_SUBSTRATE_PATH"):
            return
        if self.atl is None:
            logger.warning("MAXIM_SUBSTRATE_PATH=1 but ATL not available; substrate path disabled")
            return

        from maxim.similarity.encoder import LinguisticEncoder

        # Wire concept decomposer (optional — auto-detects spaCy).
        # Opt-in via MAXIM_CONCEPT_DECOMPOSITION=1, consistent with
        # MAXIM_SUBSTRATE_PATH. Without this, decomposition is off
        # even if spaCy is installed as a transitive dep.
        decomposer = None
        if os.environ.get("MAXIM_CONCEPT_DECOMPOSITION") == "1":
            from maxim.similarity.decomposer import ConceptDecomposer

            decomposer = ConceptDecomposer()
            logger.info("Concept decomposition enabled (strategy: %s)", decomposer.strategy_name)

        self._encoder = LinguisticEncoder(ec=self.ec, atl=self.atl, nac=self.nac, decomposer=decomposer)
        self._decomposer = decomposer  # Stage 3: shared with ConceptExtractor
        self._substrate_enabled = True
        logger.info("Substrate path enabled (Phase 1 dual-write)")

    def on_percept_received(self, percept: Any) -> None:
        """Process a percept through the substrate path (if enabled).

        Called by the memory agent when a new percept arrives. During
        Phase 1, this runs the encoder alongside the legacy path —
        the percept gets embedding + substrate_node_id populated, but
        the prompt builder continues to read from transcript_chunk.

        When concept decomposition is active, ``encode_decomposed``
        breaks text into concept-level chunks and encodes each
        independently. The first node ID goes to
        ``percept.substrate_node_id`` for backward compat.

        Safe to call even when substrate path is disabled (no-op).
        """
        if not self._substrate_enabled or self._encoder is None:
            return

        text = percept.transcript_chunk or percept.content
        if not text:
            return

        try:
            self._encoder.encode(percept)
            # Stash substrate node IDs for the next observe_episode call.
            # This bridges the encoding path to the episode binding path.
            node_id = getattr(percept, "substrate_node_id", None)
            if node_id:
                from maxim.runtime import bio_integration

                # Per-agent stash: prefer the percept's own agent_id
                # (set by F0.5 when the producer threads it through
                # PerceptContext); fall back to this hub's owning
                # agent so single-agent CLI/sim paths — which today
                # don't propagate agent_id through the percept
                # factories — keep their substrate→episode bridge
                # working. Multi-agent paths construct one MemoryHub
                # per agent (build_memory_hub + AgentFactory route
                # config.agent_id through), so this fallback never
                # crosses agents.
                ctx_agent_id: str | None = None
                ctx = getattr(percept, "context", None)
                if ctx is not None:
                    ctx_agent_id = getattr(ctx, "agent_id", None)
                stash_agent_id = ctx_agent_id or self.agent_id
                bio_integration.record_substrate_nodes((node_id,), agent_id=stash_agent_id)
        except Exception as e:
            logger.warning("Substrate encoding failed: %s", e)

    def _wire_multi_layer(self) -> None:
        """Wire ATL, CrossLayerGraph, and SemanticPromoter when ATL is available."""
        layers = self._build_layer_map()
        self._wire_cross_layer_graph(layers)
        self._wire_semantic_promoter()
        self._wire_concept_extractor()
        self._wire_concept_grounder()
        self._wire_concept_context_builder(layers)
        self._wire_pattern_completer(layers)

        logger.info(
            "Multi-layer memory wired: ATL=%s, AG=%s, cross_layer=%s",
            self.atl is not None,
            self.angular_gyrus is not None,
            self._cross_layer is not None,
        )

    def _build_layer_map(self) -> dict[str, Any]:
        """Collect available memory layers into a dict for CrossLayerGraph."""
        layers: dict[str, Any] = {"hippocampus": self.hippocampus}
        if self.atl is not None:
            layers["atl"] = self.atl
        if self.angular_gyrus is not None:
            layers["angular_gyrus"] = self.angular_gyrus
        return layers

    def _wire_cross_layer_graph(self, layers: dict[str, Any]) -> None:
        """Build (or reuse) the CrossLayerGraph and register deletion callbacks."""
        from maxim.memory.cross_layer import CrossLayerGraph

        if self._cross_layer is None:
            self._cross_layer = CrossLayerGraph(layers=layers)

        if self._cross_layer is None:
            return

        self.hippocampus.register_deletion_callback(lambda rid: self._cross_layer.remove_record("hippocampus", rid))
        if self.atl is not None:
            self.atl.register_deletion_callback(lambda rid: self._cross_layer.remove_record("atl", rid))

    def _wire_semantic_promoter(self) -> None:
        """Build the SemanticPromoter when ATL is present."""
        if self.atl is None:
            return
        from maxim.memory.semantic_promoter import SemanticPromoter

        sources: list[Any] = [self.nac]  # NAc always available
        self._promoter = SemanticPromoter(
            hippocampus=self.hippocampus,
            atl=self.atl,
            sources=sources,
            cross_layer=self._cross_layer,
        )

    def _wire_concept_extractor(self) -> None:
        """Wire percept-to-concept extraction (requires ATL + cross_layer)."""
        if not (self.atl is not None and self._cross_layer is not None):
            return
        from maxim.memory.concept_extractor import ConceptExtractor

        self._concept_extractor = ConceptExtractor(
            atl=self.atl,
            cross_layer=self._cross_layer,
            scn=self.scn,
            worker_pool=self.worker_pool,
            decomposer=self._decomposer,
            start_worker=self._start_background_workers,
        )
        # Hook into hippocampus capture/delete/compress lifecycle
        self.hippocampus.register_capture_callback(self._concept_extractor.on_memory_captured)
        self.hippocampus.register_deletion_callback(self._concept_extractor.on_memory_deleted)
        self.hippocampus.register_compression_callback(self._concept_extractor.on_memory_compressed)
        # Rebuild reverse index from persisted ATL state
        self._concept_extractor.rebuild_reverse_index()

    def _wire_concept_grounder(self) -> None:
        """Wire AG numerical grounding of concepts (requires ATL + AG + cross_layer)."""
        if not (self.atl is not None and self.angular_gyrus is not None and self._cross_layer is not None):
            return
        from maxim.math.ips import IPS
        from maxim.memory.concept_grounder import ConceptGrounder

        self._concept_grounder = ConceptGrounder(
            atl=self.atl,
            angular_gyrus=self.angular_gyrus,
            ips=IPS(),
            cross_layer=self._cross_layer,
            worker_pool=self.worker_pool,
        )

    def _wire_concept_context_builder(self, layers: dict[str, Any]) -> None:
        """Wire concept-aware recall context builder (requires ATL)."""
        if self.atl is None:
            return
        from maxim.memory.concept_context import ConceptContextBuilder

        self._concept_context_builder = ConceptContextBuilder(
            atl=self.atl,
            layers=layers,
            concept_grounder=self._concept_grounder,
        )

    def _wire_pattern_completer(self, layers: dict[str, Any]) -> None:
        """Wire graph-chaining pattern completion (requires ATL)."""
        if self.atl is None:
            return
        from maxim.memory.pattern_completer import PatternCompleter

        self._pattern_completer = PatternCompleter(
            atl=self.atl,
            layers=layers,
        )

    def _situation_cue_report(self) -> dict[str, int]:
        """The 2S-d cue's counters for the session-end results (and so its INFO line): how many cues,
        how many were situation CHANGES, how many changes found memories, and how many ids. Cumulative
        for this hub's life. This is what makes "the cue fires and finds nothing" visible in a run."""
        if self._pattern_completer is None:
            return {}
        return {f"situation_cue_{k}": v for k, v in self._pattern_completer.situation_cue_stats().items()}

    @property
    def linguistic_encoder(self) -> Any:
        """The substrate path's ``LinguisticEncoder``, or ``None`` when ``MAXIM_SUBSTRATE_PATH`` is unset (read by the
        B4 prereq-4 seal stamp, which refuses a built encoder as unpinned)."""
        return self._encoder

    @property
    def situation_cue(self) -> "Callable[[str, Mapping[str, str] | None], tuple[str, ...]]":
        """The 2S-d situation cue for ``propose_via_substrate(situation_cue=...)``.

        Raises when there is no ``PatternCompleter`` (it needs the ATL): a hub whose ATL failed to
        build would otherwise hand the survival path a cue that silently recalls nothing. A caller
        with no memory at all passes ``NO_SITUATION_CUE`` explicitly instead.
        """
        if self._pattern_completer is None:
            raise RuntimeError(
                "MemoryHub has no PatternCompleter (no ATL), so it has no situation cue; pass "
                "NO_SITUATION_CUE explicitly if this run deliberately has no episodic memory"
            )
        return self._pattern_completer.cue_situation

    def register_promotion_source(self, source: "PromotionSource") -> None:
        """Register an additional promotion source (e.g., StatisticianAgent)."""
        if self._promoter is not None:
            self._promoter._sources.append(source)

    # ─────────────────────────────────────────────────────────────────────────
    # Bridge Connection
    # ─────────────────────────────────────────────────────────────────────────

    def connect(
        self,
        spatial: "SpatialMap | None" = None,
        attention: "AttentionNetwork | None" = None,
        salience: "SalienceNetwork | None" = None,
        fear_agent: "FearAgent | None" = None,
        novelty_tracker: Any = None,
    ) -> None:
        """Wire up bridges to external systems.

        Call this after creating the hub with external systems you want
        to integrate with memory.

        Args:
            spatial: SpatialMap for spatial memory bridge
            attention: AttentionNetwork (used with spatial)
            salience: SalienceNetwork for salience memory bridge
            fear_agent: FearAgent for fear circuit bridge
            novelty_tracker: NoveltyTracker for sensitization wiring
        """
        from maxim.bridges.escalation_bridge import EscalationLearningBridge
        from maxim.bridges.fear_bridge import FearCircuitBridge
        from maxim.bridges.planning_bridge import PlanHistoryBridge
        from maxim.bridges.salience_bridge import SalienceMemoryBridge
        from maxim.bridges.spatial_bridge import SpatialMemoryBridge

        # Store references
        self._spatial_map = spatial
        self._attention = attention
        self._salience_network = salience
        self._fear_agent = fear_agent

        # Create spatial bridge
        if spatial:
            self._spatial_bridge = SpatialMemoryBridge(
                hippocampus=self.hippocampus,
                spatial_map=spatial,
                ec=self.ec,
                attention=attention,
            )
            logger.info("Connected SpatialMemoryBridge")

        # Create salience bridge
        if salience:
            self._salience_bridge = SalienceMemoryBridge(
                hippocampus=self.hippocampus,
                ec=self.ec,
                salience_network=salience,
            )
            logger.info("Connected SalienceMemoryBridge")

        # Create planning bridge (uses NAc) — guard so a second .connect()
        # call (e.g., build_memory_hub then late spatial/salience wiring in
        # agentic_runtime.py) doesn't silently recreate bridges that might
        # gain constructor side effects in future.
        if self._plan_bridge is None:
            self._plan_bridge = PlanHistoryBridge(
                hippocampus=self.hippocampus,
                nac=self.nac,
                ec=self.ec,
            )
            logger.info("Connected PlanHistoryBridge")

        # Create escalation bridge (uses SCN + NAc)
        if self._escalation_bridge is None:
            self._escalation_bridge = EscalationLearningBridge(
                hippocampus=self.hippocampus,
                scn=self.scn,
                nac=self.nac,
            )
            logger.info("Connected EscalationLearningBridge")

        # Create fear circuit bridge (uses NAc for risk learning)
        if self._fear_bridge is None:
            self._fear_bridge = FearCircuitBridge(
                hippocampus=self.hippocampus,
                nac=self.nac,
                ec=self.ec,
            )
            logger.info("Connected FearCircuitBridge")

        # Wire sensitization modulation if both salience bridge and tracker available
        if self._salience_bridge and novelty_tracker is not None:
            self._wire_sensitization(novelty_tracker)

    def _wire_sensitization(self, novelty_tracker: Any) -> None:
        """Wire SalienceMemoryBridge interaction history to NoveltyTracker sensitization.

        Creates a callback that computes extremity-based modulation:
        - Classes with strongly positive OR strongly negative interaction history get
          sensitized (modulation > 1.0), resisting habituation.
        - Classes with no history or neutral outcomes get modulation = 1.0 (no effect).

        This mirrors VTA dopaminergic modulation: significant outcomes (both reward
        and aversion) slow sensory cortex habituation for those stimulus categories.
        """
        from maxim.tools.reachy import COCO_CLASSES

        bridge = self._salience_bridge
        min_interactions = 5
        sensitization_scale = 0.5

        def modulation_lookup(class_id: int) -> float:
            class_name = COCO_CLASSES.get(class_id)
            if class_name is None:
                return 1.0
            record = bridge.get_interaction_history(class_name)
            if record is None or record.total_interactions == 0:
                return 1.0
            # D56 (c). This block documented "neutral outcomes get modulation
            # = 1.0 (no effect)" and delivered the exact inverse. Neutrals land
            # in ``total_interactions`` and in neither count, so an all-neutral
            # class computed success_rate 0.0 -> extremity 1.0 -> MAXIMUM
            # sensitization: the strongest possible signal derived from the
            # complete absence of one. Rate over DECISIVE interactions instead,
            # and an all-neutral class now takes the documented no-effect path.
            decisive = record.success_count + record.failure_count
            if decisive == 0:
                return 1.0
            success_rate = record.success_count / decisive
            extremity = abs(success_rate - 0.5) * 2  # 0..1
            confidence = min(1.0, decisive / min_interactions)
            return 1.0 + extremity * confidence * sensitization_scale

        if hasattr(novelty_tracker, "set_modulation_lookup"):
            novelty_tracker.set_modulation_lookup(modulation_lookup)
            logger.info("Wired sensitization modulation to NoveltyTracker")

    # ─────────────────────────────────────────────────────────────────────────
    # Session Lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def _session_active(self) -> bool:
        """An OPEN session (read-only; the ledger owns the state). Kept for ``stats()`` and the bridges' readers."""
        return self._ownership.state == "OPEN"

    def holds_session(self, ticket: SessionTicket | None) -> bool:
        """Whether ``ticket`` is this hub's CURRENT session: only that ticket ends its generation."""
        return self._ownership.is_current(ticket)

    def release_session_claim(self, ticket: SessionTicket) -> None:
        """A loop's ``bio_session`` let go of its live claim (its end already ran, or could not start in time)."""
        self._ownership.release_live(ticket)

    def abandon_session(self, ticket: SessionTicket) -> None:
        """Close ``ticket``'s generation WITHOUT persisting: a closer whose stop bound expired before its persist could
        start (``bio_session``). The session must not stay OPEN with nobody able to end it."""
        self._abandon_ending(ticket)

    def _abandon_ending(self, ticket: SessionTicket) -> None:
        """The abandon (#1866 PR 3, S1; owner decision Q4 (a)): ``begin_end``, then the workers' stop with NO flush,
        then ``finish_end`` dropping the after-steps.

        The stop runs while ENDING, before CLOSED and ``end_done``: a claimer waiting on ``end_done`` (a persistent
        agent's talk loop) opens only after it, so the fresh extractor its open restarts is never stopped by this
        abandon. A ticket ``begin_end`` refuses (stale, or the session is not OPEN) stops nothing. Both abandon sites
        call this: ``abandon_session`` and the open-failure abandon in ``on_session_start``."""
        if not self._ownership.begin_end(ticket):
            return
        try:
            self._stop_workers_unflushed()
        finally:
            self._ownership.finish_end(ticket, run_after_steps=False)

    def _stop_workers_unflushed(self) -> None:
        """An abandon's worker stop: the ConceptExtractor, with no flush (S1, bio S-2).

        Not "an end minus the flush": the capture workers stay (``bio_session`` owns the stop of the shared
        ``Hippocampus._capture_queue``), and the semantic embedder is not drained. The grounder/completer are left
        alone, as a normal session end leaves them: ``_shutdown_grounder_completer`` is ``shutdown()``'s terminal step,
        and no open restarts them on this hub, which lives on. No queue is dropped: the extractor's queue outlives the
        stop, and the next session's restart drains it into the reloaded ATL."""
        extractor = self._concept_extractor
        if extractor is not None:
            try:
                extractor.shutdown(timeout=0)
                logger.warning(
                    "memory session abandoned: ConceptExtractor stopped unflushed, %d queued capture(s) held for "
                    "the next session",
                    extractor.queued(),
                )
            except Exception:
                log_swallowed_exception(site="memory_hub.py:_stop_workers_unflushed")

    def wait_session_ended(self, *, deadline_s: float | None = None) -> bool:
        """For a non-owner closer: wait until no session is open or ending, within ``deadline_s`` (else a 60 s cap)."""
        return self._ownership.wait_ended(deadline_s=deadline_s)

    def on_session_start(self, *, owner: Any, deadline_s: float | None = None, live: bool = False) -> SessionTicket:
        """Claim this hub's memory session for ``owner`` and, on a FRESH open, restore every bridge (#1438 PR 0).

        ``owner`` is REQUIRED and keyword-only: an object identity (the ``AgentInstance``, a fresh token per loop
        invocation, or a harness's token), never a label. The claim rules live in
        ``integration/session_ownership.py``: the same owner gets the same ticket (idempotent; no second restore,
        whose ``atl.load()`` would clear what was stored since the open); a loop (``live=True``) takes over an owner
        with no live loop as a new generation WITHOUT a restore (the session data is continuous); a live loop
        refuses anyone else (``SessionHeld``); an ENDING session is waited for within ``deadline_s``
        (``SessionStillEnding``). Only the returned ticket ends its generation.

        Returns:
            The ticket. ``ticket.start_stats`` holds the restore counts per bridge on a fresh open, else ``{}``.
        """
        # Read BEFORE the claim (review round, Executor #8: fail fast before mutation). A stand-in hippocampus
        # missing these would otherwise leave the session half-open.
        advanced_at_start = self.hippocampus.experience_clock.advanced_us()
        work_at_start = self.hippocampus.session_work()
        ticket, opened = self._ownership.claim_reporting(owner=owner, live=live, deadline_s=deadline_s)
        if not (opened and ticket.fresh):
            logger.debug("Memory session generation %d claimed without a restore", ticket.generation)
            # Every claim leaves the worker running, not only a fresh open's restore (#1263): a stack end that stopped
            # it while this session stayed open must not leave the claimer capturing with extraction dead. Idempotent.
            try:
                self.start_background_workers()
            except Exception:
                log_swallowed_exception(site="memory_hub.py:on_session_start:reclaim_restart_worker")
            return ticket
        self._session_ever_started = True
        self._session_start_time = time.time()
        self._session_advanced_us = advanced_at_start
        self._session_work_at_start = work_at_start
        try:
            ticket.start_stats = self._restore_on_open()
        except BaseException:
            # Never leave an OPEN session nobody holds a ticket to; the restore may already have restarted the
            # extractor, which the abandon stops (S1).
            self._abandon_ending(ticket)
            raise
        return ticket

    def _restore_on_open(self) -> dict[str, int]:
        """The fresh-open restore body; ``on_session_start`` already claimed the session."""
        if self._pattern_completer is not None:
            self._pattern_completer.reset_situations()

        results = {}

        # Phase 4: Load semantic embeddings
        if self.ec.semantic_enabled and self.ec._embedding_store is not None:
            try:
                import os

                if os.path.exists(self.embedding_persist_path):
                    loaded = self.ec._embedding_store.load(self.embedding_persist_path)
                    results["semantic_embeddings_loaded"] = loaded
            except Exception as e:
                logger.warning("Failed to load semantic embeddings: %s", e)

        # Initialize each bridge
        if self._spatial_bridge and "spatial" not in self._disabled_bridges:
            try:
                results["spatial_priors"] = self._spatial_bridge.on_session_start()
            except Exception as e:
                logger.error("Spatial bridge startup failed: %s", e)
                self._disabled_bridges.add("spatial")

        if self._salience_bridge and "salience" not in self._disabled_bridges:
            try:
                results["salience_history"] = self._salience_bridge.on_session_start()
            except Exception as e:
                logger.error("Salience bridge startup failed: %s", e)
                self._disabled_bridges.add("salience")

        if self._escalation_bridge and "escalation" not in self._disabled_bridges:
            try:
                results["escalation_thresholds"] = self._escalation_bridge.on_session_start()
            except Exception as e:
                logger.error("Escalation bridge startup failed: %s", e)
                self._disabled_bridges.add("escalation")

        self._reload_concept_stores(results)
        self._restore_plan(results)

        logger.info("Session started: %s", results)
        return results

    def _reload_concept_stores(self, results: dict[str, Any]) -> None:
        """Reload the ATL, AG and cross-layer graph, rebuild the extractor's reverse index, prune, THEN restart the
        extractor: all with the extractor paused (#1866 PR 1b, X3 and bio S-1).

        Paused, so no capture is mid-flight while ``ATL.load_safe`` clears and reloads the store (it would land in the
        store being cleared, or its reverse-index entry would be wiped by the rebuild). The restart comes last, so a
        backlog queued since the last end lands in the reloaded ATL: the new worker blocks on the consumer lock until
        the pause ends. Nothing inside takes the consumer lock (it is not re-entrant).
        """
        extractor = self._concept_extractor
        with extractor.paused() if extractor is not None else contextlib.nullcontext():
            # Load ATL state.
            # Skipped exactly once when AgentFactory already restored it (i.e. the
            # maxim.load.agent() path): ATL.load_state clears before restoring, so
            # re-reading here would silently discard concepts stored between the
            # load and the session start. The flag is consumed, so the next session
            # — which follows an on_session_end save — reloads normally.
            if self.atl is not None:
                if getattr(self.atl, "restored_at_construction", False):
                    self.atl.restored_at_construction = False
                    results["atl_concepts"] = len(self.atl)
                    logger.debug("ATL already restored at construction; skipping session-start reload")
                elif not self.load_persisted:
                    # Write-but-don't-read (#972). Orthogonal to the flag above: that one skips ONE reload
                    # of an ATL restored at construction; this one means the agent never restores.
                    results["atl_concepts"] = len(self.atl)
                else:
                    try:
                        # Load-if-present (a new agent has no atl.json yet, which is not a failure); a
                        # corrupt one is copied aside and the ATL starts empty (#939).
                        if getattr(self.atl.config, "persistence_path", None):
                            ok, atl_error = self.atl.load_safe()
                            if not ok:
                                results["atl_load_error"] = atl_error
                        results["atl_concepts"] = len(self.atl)
                    except Exception as e:
                        logger.warning("Failed to load ATL state: %s", e)

            # Load Angular Gyrus state (not for a write-but-don't-read agent, #972)
            if self.angular_gyrus is not None and self.load_persisted:
                try:
                    self.angular_gyrus.load()
                    results["ag_records"] = len(self.angular_gyrus)
                except Exception as e:
                    logger.warning("Failed to load Angular Gyrus state: %s", e)

            # Load cross-layer graph (not for a write-but-don't-read agent, #972)
            if self._cross_layer is not None and self.load_persisted:
                try:
                    self._cross_layer.load()
                    results["cross_layer_edges"] = self._cross_layer.stats()["total_edges"]
                except Exception as e:
                    logger.warning("Failed to load cross-layer graph: %s", e)

            # The ConceptExtractor's reverse index (memory id -> concepts) is first built at hub construction, before
            # build_bio_stack's ATL is loaded above: rebuilt here, or the restored concepts' refs are never cleaned when
            # their memory is deleted this session (#1438 PR 1a).
            if self._concept_extractor is not None and self.atl is not None:
                try:
                    self._concept_extractor.rebuild_reverse_index()
                except Exception:
                    log_swallowed_exception(site="memory_hub.py:_reload_concept_stores:rebuild_reverse_index")
            pruned = self._prune_dangling_refs()
            if pruned:
                results["pruned_refs"] = pruned

            # Repeated-session support (HANDLE seam): on_session_end shuts the
            # ConceptExtractor worker down; a persistent agent's NEXT session on
            # the same hub must revive it or ATL concept extraction is silently
            # dead while episode capture visibly continues (the asymmetry that
            # makes the loss invisible). restart_worker() is a no-op when running.
            if extractor is not None:
                try:
                    if self.start_background_workers():
                        results["concept_extractor_restarted"] = 1
                except Exception as e:
                    logger.warning("ConceptExtractor restart failed: %s", e)

    def _restore_plan(self, results: dict[str, Any]) -> None:
        """Long-horizon planning session restore, outside the extractor's pause (#1866 PR 1b, architecture review):
        it publishes ``PlanRestored`` to bus subscribers, which must not run under the consumer lock."""
        if self._plan_manager is not None:
            try:
                plan_result = self._plan_manager.on_session_start()
                if plan_result.get("plan_restored"):
                    results["plan_restored"] = plan_result["plan_restored"]
            except Exception as e:
                logger.warning("PlanManager session start failed: %s", e)

    def _prune_dangling_refs(self) -> dict[str, int]:
        """Drop and COUNT references to records their target store no longer holds (#1438 PR 1a; plan §5).

        Every store has loaded by now on both build paths (a holder's own loader cannot resolve its targets: NAc loads
        before EC, ATL before AG). A session end that was cut short, or a crash between two saves, leaves such refs.
        Pruned, resolvable refs only, and only against a target that READ its file (``store_file_loaded``): a target
        that came up empty (missing, unreadable or refused file) would make every ref look dangling.

        - NAc causal links' ``memory_ids`` (not imagined links), ATL ``memory_refs`` / ``source_episode_ids`` -> the
          hippocampus's ids;
        - NAc's EC-keyed biases and fears -> EC's substrate nodes (``NAc.prune_ec_keys``, in place under its lock);
        - ATL ``memory_refs["angular_gyrus"]`` -> AG's ids.

        NOT pruned: SCN and EC signatures, whose ids are not the hippocampus's (SCN mixes in the tool-pain bridge's
        persistent event signatures and temporal credit's events; EC's ``register`` is an open id space no shipped
        path fills with hippocampus ids); NAc label / ``entity_ref`` keys and percept refs; imagined links; the semantic
        embedding store (its file is MACHINE-WIDE: pruning against one agent's hippocampus would delete other agents'
        rows); the cross-layer graph (pathless in every shipped builder). Under ``MAXIM_SUBSTRATE_PATH`` an ATL
        substrate concept's ``source_episode_ids`` also holds EC node ids (``ATL.activate_substrate_node``), which this
        pass drops with the dangling hippocampus ids. Returns the per-store counts that were non-zero.
        """
        if not self.load_persisted or self._refs_pruned:
            return {}  # nothing was restored; or the first open already pruned what the files held
        # ONCE per hub: refs dangle in what was read from disk, and NAc, EC and the hippocampus are loaded once, at
        # build. (ATL and AG reload at every fresh open; their files were saved consistent by the previous end.)
        self._refs_pruned = True
        counts: dict[str, int] = {}

        def _count(name: str, prune: Callable[[], int]) -> None:
            try:
                n = prune()
            except Exception:
                log_swallowed_exception(site=f"memory_hub.py:_prune_dangling_refs:{name}")
                return
            if n:
                counts[name] = n

        nac, atl, ag = self.nac, self.atl, self.angular_gyrus
        if self.hippocampus.store_file_loaded():
            memory_ids = self.hippocampus.memory_ids()
            if nac is not None:
                _count("nac_memory_ids", lambda: nac.prune_memory_refs(memory_ids))
            if atl is not None:
                _count("atl_hippocampus_refs", lambda: atl.prune_refs("hippocampus", memory_ids))
        if nac is not None and self.ec.store_file_loaded():
            _count("nac_ec_keys", lambda: nac.prune_ec_keys(self.ec.substrate_node_ids()))
        if atl is not None and ag is not None and ag.store_file_loaded():
            ag_ids = frozenset(record.id for record in ag)
            _count("atl_angular_gyrus_refs", lambda: atl.prune_refs("angular_gyrus", ag_ids))
        if counts:
            logger.info("Pruned dangling cross-store refs at session start: %s", counts)
        return counts

    def shutdown(self) -> None:
        """Stop constructor-owned background workers without requiring a session.

        ``on_session_end`` is intentionally a no-op when no session started,
        but the ConceptExtractor worker starts during construction. Factory
        rollback and superseded hubs therefore need this independent,
        idempotent lifecycle seam.
        """
        self.stop_background_workers()
        self._shutdown_grounder_completer()

    def stop_background_workers(self, timeout: float = 5.0, *, defer_to_live_session: bool = False) -> None:
        """Flush and stop the ConceptExtractor worker, the counterpart of ``start_background_workers`` (#1263).

        Not terminal: the next ``on_session_start`` restarts the worker, and the queue outlives the stop. Only a
        RUNNING worker is flushed: a flush on a stopped worker with items left would only wait out ``timeout`` (#1438
        PR 1a; ``shutdown`` runs again after a session end). ``timeout`` bounds each wait (the flush, then the join).
        Idempotent; a failure is logged, never raised.

        ``defer_to_live_session``: a caller outside the session (``BioStack.on_session_end``) leaves the worker alone
        while a live loop holds the session or a session end is running, since that generation's own end stops it
        (stopping it here would leave the loop capturing with extraction dead, and its end's flush waiting on a
        stopped worker)."""
        # Not atomic against a concurrent ``restart_worker`` (as the old ``shutdown`` body was not): no caller runs
        # the two at once; a restart inside this window would have its new worker stopped.
        extractor = self._concept_extractor
        if extractor is None:
            return
        try:
            if not extractor.is_running():
                return
            if defer_to_live_session and self._ownership.held_by_a_loop_or_ending():
                logger.info(
                    "ConceptExtractor left running: a live loop holds the session, and its end stops the worker"
                )
                return
            if not extractor.flush(timeout=timeout):
                logger.warning("ConceptExtractor flush timed out while stopping its worker")
            extractor.shutdown(timeout=timeout)
        except Exception:
            log_swallowed_exception(site="memory_hub.py:stop_background_workers")

    def _shutdown_grounder_completer(self) -> None:
        """Defensive shutdown for grounder/completer (no-op today — they share
        the LLMWorker's pool and own no threads — but future background work
        should not leak if someone adds threads here).

        ``shutdown()``'s terminal step only: neither a session end nor an abandon calls it (#1866 PR 3), since no
        open restarts these components."""
        for name, component in (
            ("ConceptGrounder", self._concept_grounder),
            ("PatternCompleter", self._pattern_completer),
        ):
            if component is None:
                continue
            shutdown_fn = getattr(component, "shutdown", None)
            if callable(shutdown_fn):
                try:
                    shutdown_fn()
                except Exception as e:
                    logger.warning("%s shutdown failed: %s", name, e)

    def start_background_workers(self) -> bool:
        """Start constructor-deferred workers after transactional assembly."""
        if self._concept_extractor is None:
            return False
        return self._concept_extractor.restart_worker()

    def _assert_experience_advanced(self, results: dict[str, Any]) -> None:
        """Raise ``ExperienceClockStalled`` if a strength-model session did work on a frozen clock.

        Gated on the CAPABILITY the strategy declares (``requires_experience_clock``), never on the
        strategy's NAME: a name comparison would be a second source of truth that no third-party
        model running on experience time could satisfy, which is the concern
        ``docs/plans/config_extensibility.md`` exists for.

        Called LAST on both session-end paths, after every save. A diagnostic must not cost the
        session its memories -- the same principle as ``activate_after_use`` -- so the work is done
        and persisted first, and the exception carries ``results`` so a caller that wanted them
        still has them.

        It LOGS at ERROR before raising, because every production session-end caller catches broad
        ``Exception`` and two of them log it at DEBUG (review round, cross-confirmed by both
        lenses): an exception nobody can hear is not a loud failure, it is the silent one wearing a
        type. The log survives every handler; the raise is for callers that want to act.

        "Did the clock advance" is asked of ``advanced_us``, never of ``now_us``: a ``--resume-sim``
        restores a clock reading hours, and a ``now_us`` comparison would see that jump and pass --
        inertly, on exactly the resumed harnesses this assert exists for (Executor #2).
        """
        if not self.hippocampus.requires_experience_clock:
            return
        if self.hippocampus.experience_clock.advanced_us() > self._session_advanced_us:
            return
        captures, activations = self.hippocampus.session_work()
        did = (captures - self._session_work_at_start[0], activations - self._session_work_at_start[1])
        if not any(did):
            return  # an honestly empty session: nothing happened, so nothing should have aged
        from maxim.memory.experience_clock import ExperienceClockStalled

        logger.error(
            "experience clock stalled: this session captured %d and activated %d memories on a "
            "retention model that runs on experience time, and nothing advanced the clock. Every "
            "trace stays at R = 1 and nothing will ever be forgotten. Something must drive it "
            "(runtime/experience_time.py::ExperienceClockDriver).",
            did[0],
            did[1],
        )
        raise ExperienceClockStalled(captures=did[0], activations=did[1], results=results)

    def on_session_end(
        self,
        ticket: SessionTicket,
        *,
        deadline: Deadline | None = None,
        consolidation_bound: Callable[[], Deadline | None] | None = None,
    ) -> dict[str, Any]:
        """End the session ``ticket`` holds: save every store first, then consolidate within ``deadline``.

        The phases and the store/lock table: ``integration/session_end.py`` (#1438 PR 1a). ``deadline=None`` is no
        bound: every consolidation step runs, after the saves. A stale or foreign ticket ends nothing (``{}``).
        ``consolidation_bound`` (#1536) bounds consolidation only, read before each step (a per-handle stop).

        Returns:
            Dict with consolidation statistics; ``consolidation_skipped`` names steps the deadline left no time for.
        """
        return self._end(ticket, "on_session_end", "full", deadline, consolidation_bound)

    def on_session_end_lightweight(self, ticket: SessionTicket, *, deadline: Deadline | None = None) -> dict[str, Any]:
        """Lightweight session end for sim mode: the same saves as :meth:`on_session_end`, no consolidation.

        Skips the expensive hippocampus.sleep() replay (and promotion, ATL/AG consolidation), which can block for
        seconds on large episode sets, so learning from sim sessions is saved without it.
        """
        return self._end(ticket, "on_session_end_lightweight", "lightweight", deadline)

    def sleep(self, ticket: SessionTicket, *, deadline: Deadline | None = None) -> dict[str, Any]:
        """Consolidate learning across all bridges: :meth:`on_session_end` for the session ``ticket`` holds."""
        return self.on_session_end(ticket, deadline=deadline)

    def _end(
        self,
        ticket: SessionTicket,
        closer: str,
        consolidation: Literal["full", "lightweight"],
        deadline: Deadline | None,
        consolidation_bound: Callable[[], Deadline | None] | None = None,
    ) -> dict[str, Any]:
        if not self._begin_session_end(ticket, closer):
            return {}
        try:
            results = end_session(
                self,
                deadline=deadline or Deadline.none(),
                consolidation=consolidation,
                consolidation_bound=consolidation_bound,
            )
            # (the ticket moved the session to ENDING at entry.)
            session_duration = time.time() - self._session_start_time
            results["session_duration_seconds"] = session_duration
            results.update(self._situation_cue_report())
            logger.info(
                "Session ended%s after %.1fs: %s",
                " (lightweight)" if consolidation == "lightweight" else "",
                session_duration,
                results,
            )
            self._assert_experience_advanced(results)
            return results
        finally:
            self._ownership.finish_end(ticket)

    def note_hippocampus_saved(self, mark: tuple[int, ...]) -> None:
        """The session end saved the hippocampus at ``mark`` (``Hippocampus.change_mark``, read in the read section)."""
        self._hippocampus_saved_mark = mark

    def hippocampus_unsaved(self) -> bool:
        """Whether the hippocampus changed since this hub's session end last saved it (#1438 PR 1a).

        Compared by ``Hippocampus.change_mark`` (write sections, episode events, activations), so a removal, a load
        or a sleep outside the session end counts too. True when no session end has saved it yet: the closers that
        ask (``AgentInstance.shutdown``'s after-steps, ``end_bio_session``) then save it themselves, as they always
        did before the hub's end took the save over.
        """
        if self._hippocampus_saved_mark is None:
            return True
        return self.hippocampus.change_mark() != self._hippocampus_saved_mark

    def run_after_session_end(self, name: str, step: Callable[[], None]) -> bool:
        """Hand ``step`` to the end of a session a running loop holds (#1520); see ``SessionOwnership.defer_until_ended``.

        False: nothing is going to end a session (none is open, or no loop holds it), so the caller runs ``step``."""
        return self._ownership.defer_until_ended(name, step)

    def run_after_session_end_ticket(self, name: str, step: Callable[[], None]) -> SessionTicket | None:
        """:meth:`run_after_session_end`, returning the ticket of the generation that will run ``step`` (#1866 PR 1b,
        S2). None: the caller runs ``step``. Test the result with ``is not None``; wait on its ``end_done``, then read
        its ``after_steps_dropped`` (True when that generation was abandoned and ``step`` never ran)."""
        return self._ownership.defer_until_ended_ticket(name, step)

    def _begin_session_end(self, ticket: SessionTicket | None, closer: str) -> bool:
        """OPEN -> ENDING for the CURRENT ticket only (#1438 PR 0). Any other ticket ends nothing.

        Silence there IS D41/N2 only when this hub NEVER had a session: an owner that never opened one loses
        EC/SCN/ATL on every close and finds out when a later load warns "Half-present NAc/EC pair". A stale ticket
        (its generation was handed over or already ended) is the normal create -> loop -> shutdown path: DEBUG.
        """
        if self._ownership.begin_end(ticket):
            return True
        if not self._session_ever_started:
            logger.warning(
                "%s with no session ever started on this MemoryHub — nothing is consolidated or persisted beyond what "
                "the caller saves itself. A session OWNER must call on_session_start(owner=...) / "
                "AgentInstance.start_session() first (bugs ledger D41).",
                closer,
            )
        else:
            logger.debug("%s: the ticket is not this hub's current session; nothing ended", closer)
        return False

    # ─────────────────────────────────────────────────────────────────────────
    # Multi-Layer Knowledge Queries
    # ─────────────────────────────────────────────────────────────────────────

    def recall_concepts(self, limit: int = 10, **filters: Any) -> list[Any]:
        """Query ATL semantic concepts. Delegates to ATL.recall()."""
        if self.atl is None:
            return []
        return self.atl.recall(limit=limit, **filters)

    def recall_with_knowledge(
        self,
        seed_ids: list[str],
        start_layer: str = "hippocampus",
        limit: int = 10,
    ) -> dict[str, list[tuple[str, float]]]:
        """Cross-layer spreading activation across all three memory layers.

        Returns: {layer_name: [(record_id, activation_score), ...]}
        """
        if self._cross_layer is None:
            return {}
        return self._cross_layer.cross_layer_activation(
            start_layer=start_layer,
            seed_ids=seed_ids,
            max_depth=2,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Salience Integration (S-0 hooks for S-3/S-4 bio-system wiring)
    # ─────────────────────────────────────────────────────────────────────────

    def register_salience_callback(
        self,
        callback: Callable,
    ) -> None:
        """Register a callback for salience-aware memory processing.

        Callbacks are invoked when a memory is captured with salience/novelty
        data. Used by S-3 (ATL concept boost) and S-4 (NAc reward feedback)
        to wire bio-system signals into the salience network.

        Args:
            callback: ``fn(memory_id: str, memory: Any, salience: float, novelty: float)``
        """
        self._salience_callbacks.append(callback)

    def _fire_salience_callbacks(self, memory_id: str, memory: Any) -> None:
        """Fire salience callbacks with the memory's salience/novelty data."""
        salience = 0.5
        novelty = 0.5
        if hasattr(memory, "perception"):
            salience = getattr(memory.perception, "salience", 0.5)
            novelty = getattr(memory.perception, "novelty", 0.5)

        for cb in self._salience_callbacks:
            try:
                cb(memory_id, memory, salience, novelty)
            except Exception as e:
                logger.debug("Salience callback error: %s", e)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 4: Semantic Embedding
    # ─────────────────────────────────────────────────────────────────────────

    def _on_memory_captured_scn(self, memory_id: str, memory: Any) -> None:
        """Register newly captured memory in SCN temporal bins.

        Without this, SCN bins are only populated during consolidation
        (sleep), leaving temporal queries empty during active sessions.
        """
        try:
            from maxim.time.temporal_signature import TemporalSignature

            ts = getattr(memory, "timestamp", None)
            if ts is None and hasattr(memory, "perception"):
                ts = getattr(memory.perception, "timestamp", None)
            if ts is None:
                ts = time.time()

            sig = TemporalSignature.from_timestamp(ts)
            salience = 0.5
            if hasattr(memory, "perception") and hasattr(memory.perception, "salience"):
                salience = memory.perception.salience or 0.5
            self.scn.register(memory_id, sig, significance=salience)
            try:
                # Only log to terminal for real action captures (not settling observations)
                has_action = hasattr(memory, "action") and getattr(memory.action, "tool_name", None)
                if has_action:
                    from maxim.simulation.sim_logger import sim_scn

                    sim_scn(memory_id, f"circadian={sig.circadian_phase:.2f}", salience)
                else:
                    from maxim.simulation.sim_logger import sim_debug

                    sim_debug(
                        "SCN",
                        f"Registered {memory_id[:8]} in circadian={sig.circadian_phase:.2f} (significance={salience:.2f})",
                    )
            except Exception:
                log_swallowed_exception()
        except Exception:
            log_swallowed_exception()  # Don't let SCN errors block memory capture

    def _on_memory_captured(self, memory_id: str, memory: Any) -> None:
        """Handle memory capture for semantic embedding.

        Called by Hippocampus when a new memory is captured.
        Schedules async embedding if semantic is enabled.
        """
        if not self.ec.semantic_enabled:
            return

        if self.ec._neural_embedder is None or self.ec._embedding_store is None:
            return

        # Extract text for embedding from memory
        text_parts = []
        if hasattr(memory, "decision"):
            if hasattr(memory.decision, "intent"):
                intent = memory.decision.intent
                if isinstance(intent, dict):
                    text_parts.append(str(intent.get("goal", "")))
                else:
                    text_parts.append(str(intent))
            if hasattr(memory.decision, "reasoning"):
                text_parts.append(str(memory.decision.reasoning or ""))

        if hasattr(memory, "context"):
            if hasattr(memory.context, "active_goal"):
                text_parts.append(str(memory.context.active_goal or ""))

        text = " ".join(text_parts).strip()
        if not text:
            return

        # Schedule async embedding
        def embedding_callback(mid: str, embedding: Any, hash_bits: tuple[int, ...]) -> None:
            if self.ec._embedding_store is not None:
                self.ec._embedding_store.set(mid, embedding, hash_bits)

        scheduled = self.ec._neural_embedder.schedule_embedding(memory_id, text, callback=embedding_callback)

        if not scheduled:
            # Fallback to sync embedding if queue full
            try:
                embedding = self.ec._neural_embedder.embed(text)
                hash_bits = self.ec._neural_embedder.hash(text)
                self.ec._embedding_store.set(memory_id, embedding, hash_bits)
            except Exception as e:
                logger.warning("Sync embedding fallback failed: %s", e)

    def find_semantic(
        self,
        query: str,
        k: int = 10,
        threshold: float = 0.5,
    ) -> list[tuple[str, float]]:
        """Find memories semantically similar to query text.

        Phase 4 feature: Uses neural embeddings for deep semantic similarity.
        "find mug" will match memories about "cup", "greet" matches "say hello".

        Falls back to structural similarity if semantic not enabled.

        Args:
            query: Natural language query
            k: Maximum results
            threshold: Minimum similarity (0-1)

        Returns:
            List of (memory_id, similarity) tuples
        """
        return self.ec.find_semantic(query, k=k, threshold=threshold)

    @property
    def semantic_enabled(self) -> bool:
        """Check if neural semantic similarity is available."""
        return self.ec.semantic_enabled

    # ─────────────────────────────────────────────────────────────────────────
    # Associative Recall API
    # ─────────────────────────────────────────────────────────────────────────

    def recall_associated(
        self,
        seed_ids: list[str],
        limit: int = 10,
        **kwargs: Any,
    ) -> list[tuple[Any, float]]:
        """Retrieve memories via spreading activation through the associative graph.

        Follows recall-triggered edges formed during memory capture to find
        related memories that may not share direct features but are linked
        through chains of association.

        This is the primary API for context-bridging recall:
        "make coffee" -> recalls cup memory -> which is linked to kitchen memory.

        Args:
            seed_ids: Memory IDs to start activation from.
            limit: Maximum memories to return.
            **kwargs: Passed to hippocampus.recall_associated (decay, max_depth, threshold).

        Returns:
            List of (memory, activation_score) tuples, highest activation first.
        """
        try:
            return self.hippocampus.recall_associated(seed_ids, limit, **kwargs)
        except Exception as e:
            logger.warning("Associative recall failed: %s", e)
            return []

    def recall_with_associations(
        self,
        limit: int = 10,
        association_limit: int = 5,
        *,
        goal: str | None = None,
        tool: str | None = None,
        success: bool | None = None,
        object_detected: str | None = None,
        **recall_kwargs: Any,
    ) -> list[Any]:
        """Recall memories and expand results with associative neighbors.

        First performs a standard recall(), then follows associative edges
        from the results to find additional related memories. This enriches
        recall results with context that wouldn't be found by filter-based
        queries alone.

        Args:
            limit: Maximum direct recall results.
            association_limit: Maximum associated memories to add.
            goal: Goal filter for initial recall.
            tool: Tool filter for initial recall.
            success: Success filter for initial recall.
            object_detected: Object filter for initial recall.
            **recall_kwargs: Additional args for hippocampus.recall.

        Returns:
            Combined list of direct and associated memories (deduplicated).
        """
        try:
            # Step 1: Standard recall
            direct = self.hippocampus.recall(
                limit=limit,
                goal=goal,
                tool=tool,
                success=success,
                object_detected=object_detected,
                **recall_kwargs,
            )

            if not direct:
                return []

            # Step 2: Follow associations from direct results
            seed_ids = [m.id for m in direct]
            associated = self.hippocampus.recall_associated(seed_ids, limit=association_limit)

            # Step 3: Merge and deduplicate
            seen_ids = set(seed_ids)
            combined = list(direct)
            for mem, _score in associated:
                if mem.id not in seen_ids:
                    seen_ids.add(mem.id)
                    combined.append(mem)

            return combined

        except Exception as e:
            logger.warning("Recall with associations failed: %s", e)
            # Fall back to standard recall
            return list(
                self.hippocampus.recall(
                    limit=limit,
                    goal=goal,
                    tool=tool,
                    success=success,
                    object_detected=object_detected,
                )
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Spatial Bridge API
    # ─────────────────────────────────────────────────────────────────────────

    def get_spatial_boosts(
        self,
        goal: str,
        boost_factor: float = 1.5,
    ) -> list[tuple[tuple[int, int], float]]:
        """Get spatial attention boosts for a goal.

        Args:
            goal: Current goal text
            boost_factor: Multiplier for attention

        Returns:
            List of ((grid_u, grid_v), boost) tuples
        """
        if "spatial" in self._disabled_bridges:
            return []

        if self._spatial_bridge and self._spatial_bridge.is_healthy:
            try:
                return self._spatial_bridge.boost_attention_for_goal(goal, boost_factor)
            except Exception as e:
                logger.warning("Spatial boost failed: %s", e)
                return []

        return []

    def get_likely_positions(
        self,
        object_class: str,
        top_k: int = 5,
    ) -> list[tuple[int, int, float]]:
        """Get likely positions for an object class.

        Args:
            object_class: Object to find
            top_k: Maximum positions

        Returns:
            List of (grid_u, grid_v, probability) tuples
        """
        if "spatial" in self._disabled_bridges:
            return [(5, 5, 0.1)]

        if self._spatial_bridge and self._spatial_bridge.is_healthy:
            try:
                return self._spatial_bridge.get_likely_positions(object_class, top_k)
            except Exception as e:
                logger.warning("Position lookup failed: %s", e)

        return [(5, 5, 0.1)]

    def record_spatial_success(
        self,
        object_class: str,
        position: tuple[float, float],
        goal: str | None = None,
    ) -> None:
        """Record successful object find at position."""
        if "spatial" in self._disabled_bridges:
            return

        if self._spatial_bridge and self._spatial_bridge.is_healthy:
            try:
                self._spatial_bridge.record_success(object_class, position, goal)
            except Exception as e:
                logger.warning("Spatial recording failed: %s", e)

    # ─────────────────────────────────────────────────────────────────────────
    # Salience Bridge API
    # ─────────────────────────────────────────────────────────────────────────

    def enrich_salience(
        self,
        detections: list[dict[str, Any]],
        goal: str | None = None,
    ) -> list[dict[str, Any]]:
        """Enrich detection salience with interaction history.

        Args:
            detections: Detection dicts with "label" and "salience"
            goal: Current goal for goal-aware boosting

        Returns:
            Enriched detections with updated "salience" values
        """
        if "salience" in self._disabled_bridges:
            return detections

        if self._salience_bridge and self._salience_bridge.is_healthy:
            try:
                return self._salience_bridge.enrich_salience(detections, goal)
            except Exception as e:
                logger.warning("Salience enrichment failed: %s", e)

        return detections

    def record_interaction(
        self,
        object_class: str,
        success: bool | None,
        goal: str | None = None,
    ) -> None:
        """Record an interaction with an object.

        ``success=None`` is NEUTRAL — observed, taught nothing directional.
        Widened with the bridge it delegates to (D56 g): leaving this at
        ``bool`` would have narrowed the tier back at the hub boundary, which
        is how a widened sink ends up unreachable.
        """
        if "salience" in self._disabled_bridges:
            return

        if self._salience_bridge and self._salience_bridge.is_healthy:
            try:
                self._salience_bridge.record_interaction(object_class, success, goal)
            except Exception as e:
                logger.warning("Interaction recording failed: %s", e)

    # ─────────────────────────────────────────────────────────────────────────
    # Planning Bridge API
    # ─────────────────────────────────────────────────────────────────────────

    def get_plan_templates(
        self,
        goal: str,
        limit: int = 5,
    ) -> list[Any]:
        """Get successful plan templates for a goal.

        Args:
            goal: Goal to find templates for
            limit: Maximum templates

        Returns:
            List of PlanTemplate objects
        """
        if "planning" in self._disabled_bridges:
            return []

        if self._plan_bridge and self._plan_bridge.is_healthy:
            try:
                return self._plan_bridge.get_plan_templates(goal, limit)
            except Exception as e:
                logger.warning("Plan template lookup failed: %s", e)

        return []

    def get_predicted_success(
        self,
        goal: str,
        tool_sequence: list[str],
    ) -> float:
        """Predict success for a plan.

        Args:
            goal: Goal to achieve
            tool_sequence: Tools in the plan

        Returns:
            Predicted success probability (0-1)
        """
        if "planning" in self._disabled_bridges:
            return 0.5

        if self._plan_bridge and self._plan_bridge.is_healthy:
            try:
                return self._plan_bridge.get_predicted_success(goal, tool_sequence)
            except Exception as e:
                logger.warning("Success prediction failed: %s", e)

        return 0.5

    def record_plan_outcome(
        self,
        goal: str,
        tool_sequence: list[str],
        success: bool,
        memory_id: str | None = None,
    ) -> None:
        """Record outcome of a plan execution."""
        if "planning" in self._disabled_bridges:
            return

        if self._plan_bridge and self._plan_bridge.is_healthy:
            try:
                self._plan_bridge.record_plan_outcome(goal, tool_sequence, success, memory_id=memory_id)
            except Exception as e:
                logger.warning("Plan outcome recording failed: %s", e)

    # ─────────────────────────────────────────────────────────────────────────
    # Escalation Bridge API
    # ─────────────────────────────────────────────────────────────────────────

    def get_escalation_threshold(
        self,
        goal: str | None = None,
        novelty: float = 0.5,
        salience: float = 0.5,
    ) -> float:
        """Get learned escalation threshold.

        Args:
            goal: Current goal
            novelty: Current novelty level
            salience: Current salience level

        Returns:
            Threshold value (0-1)
        """
        if "escalation" in self._disabled_bridges:
            return 0.65  # Default

        if self._escalation_bridge and self._escalation_bridge.is_healthy:
            try:
                return self._escalation_bridge.get_threshold(goal, novelty, salience)
            except Exception as e:
                logger.warning("Threshold lookup failed: %s", e)

        return 0.65

    def should_escalate(
        self,
        goal: str | None = None,
        novelty: float = 0.5,
        salience: float = 0.5,
    ) -> tuple[bool, str]:
        """Determine if we should escalate to human.

        Args:
            goal: Current goal
            novelty: Current novelty level
            salience: Current salience level

        Returns:
            (should_escalate, reason) tuple
        """
        if "escalation" in self._disabled_bridges:
            return False, "bridge_disabled"

        if self._escalation_bridge and self._escalation_bridge.is_healthy:
            try:
                return self._escalation_bridge.should_escalate(goal, novelty, salience)
            except Exception as e:
                logger.warning("Escalation check failed: %s", e)
                return True, f"error: {e}"  # Safe default

        return False, "no_bridge"

    def record_escalation_outcome(
        self,
        goal: str | None,
        escalated: bool,
        success: bool,
        novelty: float = 0.5,
        salience: float = 0.5,
    ) -> None:
        """Record the outcome of an escalation decision."""
        if "escalation" in self._disabled_bridges:
            return

        if self._escalation_bridge and self._escalation_bridge.is_healthy:
            try:
                self._escalation_bridge.record_outcome(goal, escalated, success, novelty, salience)
            except Exception as e:
                logger.warning("Escalation outcome recording failed: %s", e)

    # ─────────────────────────────────────────────────────────────────────────
    # Fear Bridge API
    # ─────────────────────────────────────────────────────────────────────────

    def get_risk_adjustment(
        self,
        category: str,
        pattern: str,
        context: str = "",
    ) -> float:
        """Get learned risk adjustment for a pattern.

        Returns a value between -0.3 and +0.3:
        - Negative: Lower risk than default (many false positives)
        - Zero: Use default risk assessment
        - Positive: Higher risk than default (many true positives)

        Args:
            category: DangerCategory value
            pattern: Specific pattern (e.g., "subprocess", "eval")
            context: Additional context

        Returns:
            Risk adjustment (-0.3 to +0.3)
        """
        if "fear" in self._disabled_bridges:
            return 0.0

        if self._fear_bridge and self._fear_bridge.is_healthy:
            try:
                return self._fear_bridge.get_risk_adjustment(category, pattern, context)
            except Exception as e:
                logger.warning("Risk adjustment lookup failed: %s", e)

        return 0.0

    def should_block_action(
        self,
        category: str,
        severity: str,
        pattern: str = "",
        context: str = "",
    ) -> tuple[bool, str]:
        """Determine if action should be blocked with memory-informed adjustment.

        Args:
            category: DangerCategory value
            severity: RiskLevel value
            pattern: Specific pattern detected
            context: Additional context

        Returns:
            (should_block, reason) tuple
        """
        if "fear" in self._disabled_bridges:
            # Default to static severity check
            return severity.lower() in ("high", "critical"), "bridge_disabled"

        if self._fear_bridge and self._fear_bridge.is_healthy:
            try:
                return self._fear_bridge.should_block(category, severity, pattern, context)
            except Exception as e:
                logger.warning("Block check failed: %s", e)
                return True, f"error: {e}"

        return severity.lower() in ("high", "critical"), "no_bridge"

    def record_risk_outcome(
        self,
        category: str,
        pattern: str,
        was_blocked: bool,
        actual_harm: bool | None = None,
        severity: str = "medium",
        context: str = "",
    ) -> None:
        """Record the outcome of a risk assessment for learning.

        Args:
            category: DangerCategory value
            pattern: Specific pattern detected
            was_blocked: Whether action was blocked
            actual_harm: Whether actual harm occurred (None if unknown)
            severity: RiskLevel value
            context: Additional context
        """
        if "fear" in self._disabled_bridges:
            return

        if self._fear_bridge and self._fear_bridge.is_healthy:
            try:
                self._fear_bridge.record_outcome(
                    category=category,
                    pattern=pattern,
                    was_blocked=was_blocked,
                    actual_harm=actual_harm,
                    severity=severity,
                    context=context,
                )
            except Exception as e:
                logger.warning("Risk outcome recording failed: %s", e)

    def get_false_positive_rate(self, category: str | None = None) -> float:
        """Get false positive rate for risk assessments.

        Args:
            category: Specific category, or None for overall

        Returns:
            False positive rate (0-1)
        """
        if "fear" in self._disabled_bridges:
            return 0.0

        if self._fear_bridge and self._fear_bridge.is_healthy:
            try:
                return self._fear_bridge.get_false_positive_rate(category)
            except Exception as e:
                logger.warning("FP rate lookup failed: %s", e)

        return 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Concept Context
    # ─────────────────────────────────────────────────────────────────────────

    def build_concept_context(
        self,
        detected_objects: list[str] | None = None,
        detected_people: list[str] | None = None,
        active_goal: str | None = None,
        limit: int = 5,
        budget_ms: float | None = None,
        count_access: bool = True,
    ) -> list[dict]:
        """Build concept context entries for the current percept.

        Delegates to ConceptContextBuilder if available (``count_access``: see its ``build``). Returns empty list
        if ATL or ConceptContextBuilder is not wired.
        """
        if self._concept_context_builder is None:
            return []
        try:
            return self._concept_context_builder.build(
                detected_objects=detected_objects,
                detected_people=detected_people,
                active_goal=active_goal,
                limit=limit,
                budget_ms=budget_ms,
                count_access=count_access,
            )
        except Exception as e:
            logger.warning("Concept context build failed: %s", e)
            return []

    # ─────────────────────────────────────────────────────────────────────────
    # Bridge Properties
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def spatial(self) -> "SpatialMemoryBridge | None":
        """Get spatial memory bridge."""
        return self._spatial_bridge

    @property
    def salience(self) -> "SalienceMemoryBridge | None":
        """Get salience memory bridge."""
        return self._salience_bridge

    @property
    def planning(self) -> "PlanHistoryBridge | None":
        """Get plan history bridge."""
        return self._plan_bridge

    @property
    def escalation(self) -> "EscalationLearningBridge | None":
        """Get escalation learning bridge."""
        return self._escalation_bridge

    @property
    def fear(self) -> "FearCircuitBridge | None":
        """Get fear circuit bridge."""
        return self._fear_bridge

    # ─────────────────────────────────────────────────────────────────────────
    # Memory Deletion Handling
    # ─────────────────────────────────────────────────────────────────────────

    def _on_memory_deleted(self, memory_id: str) -> None:
        """Handle memory deletion across all subsystems.

        Called by Hippocampus when a memory is removed during sleep.
        Propagates to all subsystems that might reference this memory.
        """
        # SCN and EC are already registered directly with Hippocampus
        # NAc is also registered

        # Notify any additional callbacks
        for callback in self._deletion_callbacks:
            try:
                callback(memory_id)
            except Exception as e:
                logger.warning("Deletion callback failed: %s", e)

    def register_deletion_callback(
        self,
        callback: Callable[[str], None],
    ) -> None:
        """Register a callback for memory deletion notifications."""
        self._deletion_callbacks.append(callback)

    # ─────────────────────────────────────────────────────────────────────────
    # Health and Statistics
    # ─────────────────────────────────────────────────────────────────────────

    def health_check(self) -> dict[str, bool]:
        """Check health of all bridges.

        Returns:
            Dict mapping bridge name to health status
        """
        return {
            "spatial": (self._spatial_bridge.is_healthy if self._spatial_bridge else False),
            "salience": (self._salience_bridge.is_healthy if self._salience_bridge else False),
            "planning": (self._plan_bridge.is_healthy if self._plan_bridge else False),
            "escalation": (self._escalation_bridge.is_healthy if self._escalation_bridge else False),
            "fear": (self._fear_bridge.is_healthy if self._fear_bridge else False),
            "disabled_bridges": list(self._disabled_bridges),
        }

    def stats(self) -> dict[str, Any]:
        """Return comprehensive statistics from all subsystems."""
        stats = {
            "session_active": self._session_active,
            "disabled_bridges": list(self._disabled_bridges),
            "hippocampus": self.hippocampus.stats(),
            "scn": self.scn.stats(),
            "nac": self.nac.stats(),
            "ec": self.ec.stats(),
        }

        if self._spatial_bridge:
            stats["spatial_bridge"] = self._spatial_bridge.stats()

        if self._salience_bridge:
            stats["salience_bridge"] = self._salience_bridge.stats()

        if self._plan_bridge:
            stats["plan_bridge"] = self._plan_bridge.stats()

        if self._escalation_bridge:
            stats["escalation_bridge"] = self._escalation_bridge.stats()

        if self._fear_bridge:
            stats["fear_bridge"] = self._fear_bridge.stats()

        return stats

    def enable_bridge(self, bridge_name: str) -> bool:
        """Re-enable a disabled bridge.

        Args:
            bridge_name: "spatial", "salience", "planning", "escalation", or "fear"

        Returns:
            True if bridge was enabled, False if not found
        """
        if bridge_name in self._disabled_bridges:
            self._disabled_bridges.remove(bridge_name)
            logger.info("Re-enabled bridge: %s", bridge_name)
            return True
        return False


def build_memory_hub(
    *,
    hippocampus: "Hippocampus",
    scn: "SCN",
    nac: "NAc",
    ec: "EntorhinalCortex",
    # Optional bio-systems (explicit None = deliberate opt-out)
    atl: "ATL | None" = None,
    angular_gyrus: "AngularGyrus | None" = None,
    worker_pool: "WorkerPool | None" = None,
    cerebellum: Any | None = None,
    embodiment: Any | None = None,
    # Bridge deps — external systems wired via .connect()
    spatial: "SpatialMap | None" = None,
    attention: "AttentionNetwork | None" = None,
    salience: "SalienceNetwork | None" = None,
    fear_agent: "FearAgent | None" = None,
    novelty_tracker: Any | None = None,
    # P4: owning agent's id — fallback for the bio_integration substrate
    # stash when a percept has no PerceptContext.agent_id.
    #
    # REQUIRED keyword-only (exp 32 Bug A fold, 2026-05-27): the previous
    # ``default_agent`` default silently produced cross-session agent_id
    # divergence at the AgentFactory production door. Mirrors
    # ``build_bio_stack``'s required-keyword-only contract.
    agent_id: str,
    # REQUIRED keyword-only (#972): whether the hub's session start restores the ATL, AngularGyrus and
    # cross-layer graph. A default here is how a write-but-don't-read agent came to restore them anyway --
    # the fourth silent miss of "the builder's load choice never reached a restore or save" (#939, #971,
    # D28), so forgetting it is a TypeError, not a restore.
    load_persisted: bool,
    start_background_workers: bool = True,
) -> MemoryHub:
    """Construct a MemoryHub with bridges ALWAYS wired.

    This is the canonical MemoryHub construction site (Wave 2 of
    biosystem_unification). Calling this function guarantees that
    ``.connect()`` is invoked, so the three always-created bridges
    (PlanHistoryBridge, EscalationLearningBridge, FearCircuitBridge)
    are alive on the returned hub.  Callers that don't need
    spatial / salience / attention simply omit those kwargs —
    the corresponding bridges are ``None`` by design, not by accident.

    Raw ``MemoryHub(...)`` construction requires ``_allow_raw=True``
    explicitly (C6 hard-error flip, PR #301) — tests that need a bare
    hub pass the keyword. Production code uses this builder.

    Args:
        hippocampus: Required.  Episodic memory store.
        scn: Required.  Suprachiasmatic nucleus (temporal indexing).
        nac: Required.  Nucleus accumbens (reward / causal learning).
        ec: Required.  Entorhinal cortex (similarity / pattern separation).
        atl: Anterior temporal lobe (semantic concepts).  None to opt out.
        angular_gyrus: Numerical grounding.  None to opt out.
        worker_pool: Background processing pool.  None to opt out.
        cerebellum: Motor learning.  None to opt out.
        embodiment: Body state access.  None to opt out.
        spatial: SpatialMap for spatial memory bridge.
        attention: AttentionNetwork (used with spatial).
        salience: SalienceNetwork for salience memory bridge.
        fear_agent: FearAgent reference (stored, not used by any bridge today).
        novelty_tracker: NoveltyTracker for sensitization wiring.
        start_background_workers: Start the ConceptExtractor immediately.
            Transactional builders may defer it until assembly succeeds.
        load_persisted: REQUIRED. Whether ``on_session_start`` restores the ATL, AngularGyrus and
            cross-layer graph from their files. False for a builder that restores nothing
            (write-but-don't-read, a fresh factory agent; #972).
    """
    hub = MemoryHub(
        hippocampus=hippocampus,
        scn=scn,
        nac=nac,
        ec=ec,
        atl=atl,
        angular_gyrus=angular_gyrus,
        worker_pool=worker_pool,
        cerebellum=cerebellum,
        embodiment=embodiment,
        agent_id=agent_id,
        load_persisted=load_persisted,
        _allow_raw=True,
        # Construction and bridge wiring are fallible. Defer worker start
        # until the complete builder transaction has succeeded.
        _start_background_workers=False,
    )
    try:
        hub.connect(
            spatial=spatial,
            attention=attention,
            salience=salience,
            fear_agent=fear_agent,
            novelty_tracker=novelty_tracker,
        )
        if start_background_workers:
            hub.start_background_workers()
    except BaseException:
        hub.shutdown()
        raise
    return hub


__all__ = ["MemoryHub", "build_memory_hub"]
