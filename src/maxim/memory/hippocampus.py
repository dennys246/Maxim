"""Hippocampus - Associative memory graph for agentic loops.

Phase 1 Implementation:
- Core capture and retrieval
- Hash index for O(1) lookups
- JSON persistence
- RWLock for concurrent access
- StateStore for state snapshot caching

See hippocampus_plan.md for full design and future phases.

Bio-mapping: FUNCTIONAL. Shares the hippocampal role — episodic capture,
tiered consolidation, cue-based recall, replay-driven strengthening. The
algorithm is an associative graph store with tier promotion and recall-side
reconsolidation touches; it does NOT implement CA1/CA3 circuitry, place
fields, or sharp-wave ripple dynamics.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Literal, overload
from uuid import uuid4

if TYPE_CHECKING:
    from maxim.memory.strategies import MemoryStrategy
    from maxim.models.bio_context import RetrievalContext
    from maxim.time.scn import SCN

from maxim.agents.bus import DependencyGraph, EdgeType
from maxim.agents.modality import SubstrateModality
from maxim.memory.encoding import (
    K_DEFAULT,
    RETRO_CUTOFF_US_DEFAULT,
    RETRO_TAG_MODALITIES,
    RETRO_TAG_THRESHOLD,
    RETRO_TAU_US_DEFAULT,
    S_BASE_DEFAULT,
    EncodingSignals,
    encoding_tag,
    initial_storage_strength,
    require_encoding,
    SituationContractError,
)
from maxim.memory.experience_clock import ExperienceClock
from maxim.memory.episode import (
    BoundaryRule,
    CaptureEvent,
    Episode,
    EpisodeBoundaryDetector,
    EpisodeStore,
    PendingEpisodeState,
    apply_hebbian_on_close,
    channel_change_rule,
    scn_tag_change_rule,
    tick_gap_rule,
    tool_execution_rule,
)
from maxim.memory.hippocampus_consolidation import ConsolidationMixin
from maxim.memory.hippocampus_persistence import PersistenceMixin
from maxim.memory.hippocampus_retrieval import RetrievalMixin, distinct_copies
from maxim.memory.layer import MemoryLayer
from maxim.memory.rwlock import RWLock
from maxim.memory.state_store import StateStore
from maxim.memory.types import (
    Action,
    CompressedMemory,
    Context,
    Decision,
    EpisodicMemory,
    Outcome,
    Perception,
)
from maxim.time.agent_time import HOST_MACHINERY_CLOCK, MachineryClock
from maxim.utils.logging import log_swallowed_exception

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HebbianConfig:
    """P3a Stage 1 — Hebbian edge update knobs for ``apply_hebbian_on_close``.

    Separated from retrieval tuning and boundary detection so each
    concern has a focused home. Stage 2 Arch-lens finding #4: the
    original flat ``EpisodeConfig`` was absorbing edge-update,
    retrieval, and boundary knobs on one dataclass, heading toward
    kitchen-sink as P3b (channel) / P4 (cross-modal) / P6 (extinction)
    add their own tuning.
    """

    # Initial edge weight for a fresh Hebbian edge between two nodes
    # co-occurring in an episode for the first time.
    init: float = 0.3

    # Per-close weight increment for an existing Hebbian edge whose
    # endpoints co-occur again in a newly-closed episode.
    delta: float = 0.1

    # Upper clamp on Hebbian edge weight — no single episode sequence
    # can drive a weight above this. Named ``max_weight`` rather than
    # ``max`` to avoid shadowing the builtin.
    max_weight: float = 1.0

    # Decay factor applied to existing edge valence before adding a
    # new episode's valence contribution.
    valence_decay: float = 0.95


@dataclass(frozen=True)
class RetrievalConfig:
    """P3a Stage 2 — multi-hop retrieval knobs for
    ``Hippocampus.retrieve_on_cue(..., multi_hop=True)``.

    These drive the ``DependencyGraph.spreading_activation`` traversal
    on the binding graph. One-hop retrieval ignores them entirely.

    **Default calibration** (hub+chain Stage 2 fixture):
    ``decay=0.7 × max_core_weight=0.4 = 0.28`` per hop. With
    ``threshold=0.001``, effective reach is
    ``log(0.001 / 1.0) / log(0.28) ≈ 5.4`` hops, bounded by
    ``max_depth=5``. If a future fixture has different weight
    stratification (e.g., P3b real-text episodes averaging ~0.2 edge
    weight), the threshold will prune earlier and multi-hop will not
    reach deep targets. Re-tune when ``retrieve_on_cue`` recall drops
    on real-text fixtures.
    """

    # Per-hop activation decay for ``spreading_activation``. Values in
    # ``[0, 1]``; higher = activation travels farther.
    decay: float = 0.7

    # Minimum activation to keep a node in the retrieved set. Nodes
    # whose multi-hop weight falls below this are pruned. Low values
    # reach deeper chains; very low values risk spreading to
    # cross-topic noise.
    threshold: float = 0.001

    # Maximum hops from the cue. Hard cap on traversal depth.
    max_depth: int = 5


@dataclass(frozen=True)
class EpisodeConfig:
    """P3a Stage 1 + Stage 2 — configuration knobs for episode binding.

    Composes ``HebbianConfig`` (edge-update) and ``RetrievalConfig``
    (edge-traversal) plus the boundary detector knob. Each concern is
    in its own dataclass so P3b/P4/P6 can extend without ballooning
    a single flat config.

    Override patterns:

    - ``HippocampusConfig(episode=EpisodeConfig(hebbian=HebbianConfig(delta=0.2)))``
    - ``HippocampusConfig(episode=EpisodeConfig(retrieval=RetrievalConfig(decay=0.8)))``
    - ``HippocampusConfig(episode=EpisodeConfig(boundary_tick_gap=100))``

    Defined ABOVE ``HippocampusConfig`` so the ``episode: EpisodeConfig``
    field's type annotation resolves eagerly under ``get_type_hints()``
    and dict-shaped YAML construction — P3.5 Round 2 Arch critical #1.
    """

    # Episode boundary detector: close the pending episode when the
    # next capture is more than this many ticks after the previous.
    boundary_tick_gap: int = 50

    # Nested edge-update knobs (Stage 1 Hebbian mechanism).
    hebbian: HebbianConfig = field(default_factory=HebbianConfig)

    # Nested multi-hop retrieval knobs (Stage 2).
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)


@dataclass(eq=False)
class CaptureWorker:
    """One capture worker's thread and its own stop event (#1438 PR 0). In-process only."""

    thread: threading.Thread
    stop: threading.Event


@dataclass(frozen=True)
class HippocampusConfig:
    """Configuration for the Hippocampus."""

    # The capacity cap. At the cap an insert evicts the lowest-scored memory that is NOT long-term; when
    # every memory is long-term nothing may be evicted, the insert proceeds, and that is logged at WARNING
    # (#819). A byte budget + lazy-heap eviction is memory-strength Phase 4.
    max_nodes: int = 10_000

    # State store capacity
    state_store_max_entries: int = 1000

    # Persistence path (None = no auto-persistence)
    persistence_path: str | None = None

    # Index keys that should be tracked
    indexed_keys: frozenset[str] = field(
        default_factory=lambda: frozenset({"goal", "tool", "object", "person", "success", "mode"})
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3: Sleep Consolidation Settings
    # ─────────────────────────────────────────────────────────────────────────

    # Enable sleep consolidation
    enable_sleep_consolidation: bool = True

    # Default time without access before memory is candidate for removal (1 week)
    max_age_without_access: float = 7 * 24 * 3600  # 604800 seconds

    # Time after which full memories are compressed to CompressedMemory (1 day)
    compression_age: float = 24 * 3600  # 86400 seconds

    # Retention threshold: memories scoring below this are removed
    retention_threshold: float = 0.3

    # Compression threshold: memories scoring below this get compressed
    compression_threshold: float = 0.6

    # Memory strategy to use: "access_based", "importance_based", "composite"
    memory_strategy: str = "access_based"

    # Encoding strength (memory-strength Phase 2c-2): S0 = s_base * (1 + k * tag), in the
    # experience clock's own MICROSECONDS -- the unit R = exp(-dt/S) compares S against, so no
    # conversion exists on this path. Settable since 2c-3 as ``memory.s_base`` / ``memory.k``,
    # which is when the code that READS S landed: a config key nothing reads is the defect 2c-1's
    # review caught, so the keys ship with their reader, never before it.
    strength_s_base: float = S_BASE_DEFAULT
    strength_k: float = K_DEFAULT
    # Retroactive tagging's window (2d-2), experience MICROSECONDS (``memory.retro_tau_us`` /
    # ``memory.retro_cutoff_us``).
    retro_tau_us: int = RETRO_TAU_US_DEFAULT
    retro_cutoff_us: int = RETRO_CUTOFF_US_DEFAULT

    def __post_init__(self) -> None:
        """Reject an unusable strength knob HERE, where the operator set it.

        Unvalidated, a bad value raises inside ``capture()`` instead -- and on the async capture
        worker that is caught by its broad "Async capture failed" handler, so the memory is lost
        rather than the mistake reported. Validating at construction makes stamping unable to fail.
        """
        initial_storage_strength(0.0, s_base=self.strength_s_base, k=self.strength_k)
        for name in ("retro_tau_us", "retro_cutoff_us"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"HippocampusConfig.{name} must be a positive int (µs), got {value!r}")

    # ─────────────────────────────────────────────────────────────────────────
    # Long-Term Memory Consolidation
    # ─────────────────────────────────────────────────────────────────────────

    # Run consolidation during sleep()
    consolidate_during_sleep: bool = True

    # Maximum candidates to track for consolidation (bounded queue)
    max_consolidation_candidates: int = 500

    # Immediate promotion thresholds (at capture time)
    immediate_promotion_salience: float = 0.95
    immediate_promotion_novelty: float = 0.95

    # Retention score boost for long-term memories (multiplicative)
    long_term_retention_boost: float = 2.0

    # Auto-save after sleep consolidation
    auto_save_after_sleep: bool = True

    # ─────────────────────────────────────────────────────────────────────────
    # Associative Graph Settings
    # ─────────────────────────────────────────────────────────────────────────

    # Enable associative edge formation during capture
    enable_associative_graph: bool = True

    # Max similar memories to link per capture
    association_limit: int = 5

    # Minimum similarity score to form an edge (0-1)
    association_threshold: float = 0.5

    # Observation dedup window — reject near-identical observations within this
    # time window to reduce memory spam from repetitive percepts.
    dedup_window_s: float = 30.0

    # Spreading activation defaults
    spreading_activation_decay: float = 0.5
    spreading_activation_max_depth: int = 3
    spreading_activation_threshold: float = 0.05

    # ─────────────────────────────────────────────────────────────────────────
    # Async Capture Settings
    # ─────────────────────────────────────────────────────────────────────────

    # Maximum pending captures before drop-oldest
    capture_queue_size: int = 100

    # ─────────────────────────────────────────────────────────────────────────
    # P3a Stage 1 — Episode binding settings
    # Held as a nested EpisodeConfig block so tests + Stage 2 sweeps can
    # override these independently of the rest of HippocampusConfig.
    # ─────────────────────────────────────────────────────────────────────────

    episode: EpisodeConfig = field(default_factory=lambda: EpisodeConfig())


class _SnapshotState:
    """Minimal state-like wrapper around a pre-resolved dict snapshot.

    capture_from_loop() accesses state attributes (e.g. state.data,
    state.processing_state). This wrapper presents a dict snapshot as
    if it were a real state object so capture_from_loop() works unchanged.
    """

    def __init__(self, data: dict[str, Any] | None) -> None:
        self.data = data or {}
        self.processing_state = self.data.get("processing_state")
        self.operational_mode = self.data.get("operational_mode")
        self.strategy = self.data.get("strategy")

    def snapshot(self) -> dict[str, Any]:
        return dict(self.data)


def _require_situation(situation: Any) -> dict[str, str] | None:
    """The loop capture's situation, validated (memory-strength Phase 2S-b).

    ``None``, or an empty mapping (the loop computed no clusters this pass), is "no situation". A
    non-empty mapping must be ``{modality: EC cluster id}`` with non-empty string keys and values;
    anything else is a caller bug and raises ``SituationContractError`` HERE, on the caller's thread --
    the async worker only logs a failure, and the loop's capture swallows everything but the capture
    contract, so a bad situation must fail as a contract break before it is queued.
    """
    if situation is None:
        return None
    if not isinstance(situation, Mapping):
        raise SituationContractError(
            f"situation must be a mapping of modality -> cluster id, got {type(situation).__name__}"
        )
    if not situation:
        return None
    for key, value in situation.items():
        if not (isinstance(key, str) and key and isinstance(value, str) and value):
            raise SituationContractError(f"situation entries must be non-empty strings, got {key!r}: {value!r}")
    return dict(situation)


@dataclass
class _CaptureRequest:
    """Immutable snapshot of capture data, queued for background processing."""

    observation: dict[str, Any]
    state_snapshot: dict[str, Any] | None
    intent: dict[str, Any]
    decision: dict[str, Any]
    action: dict[str, Any]
    result: Any
    run_id: str
    queued_at: float
    encoding: EncodingSignals
    situation: dict[str, str] | None
    # When the moment happened (Phase 2d-1), stamped at enqueue so the worker's lag is not the trace's.
    experience_us: int
    capture_seq: int


class Hippocampus(PersistenceMixin, ConsolidationMixin, RetrievalMixin, MemoryLayer):
    """Hybrid hash-table graph for associative memory of agentic loops.

    Each node stores a complete EpisodicMemory (observe -> decide -> act -> outcome).
    Combines O(1) context lookup with graph-based relational queries.
    Thread-safe for concurrent access via RWLock.

    Phase 1 Features:
    - capture(): Store a complete agentic loop
    - get(): Retrieve by memory_id
    - recall(): Query with filters
    - recall_similar(): Find memories similar to current perception
    - save()/load(): JSON persistence

    Example:
        hippocampus = Hippocampus()

        # Capture a memory
        memory_id = hippocampus.capture(
            perception=Perception(detected_objects=["cup"]),
            context=Context(active_goal="find cup"),
            decision=Decision(intent={"goal": "pick up cup"}),
            action=Action(tool_name="grasp"),
            outcome=Outcome(success=True),
            encoding=EncodingSignals.unmeasured("api"),
        )

        # Query memories
        memories = hippocampus.recall(goal="find cup", success=True)
    """

    def __init__(
        self, config: HippocampusConfig | None = None, *, machinery_clock: MachineryClock = HOST_MACHINERY_CLOCK
    ) -> None:
        self.config = config or HippocampusConfig()
        # The seconds that drive this store's own machinery (world clock A-pre PR 4, OD-A5's window half): today
        # the observation de-duplication window. The host default is the wall clock, read at call time.
        self._machinery_clock = machinery_clock

        # Primary storage: memory_id -> EpisodicMemory or CompressedMemory
        self._memories: dict[str, EpisodicMemory | CompressedMemory] = {}

        # This agent's experience time (memory-strength Phase 2 decision 1): advanced by its WORLD's
        # time once per live loop pass (runtime/experience_time.py), persisted with this store and
        # restored in place on load, so references hold.
        self.experience_clock = ExperienceClock()

        # Hash index: context_key -> set of memory_ids
        # e.g., "goal:find cup" -> {"mem_123", "mem_456"}
        self._context_index: dict[str, set[str]] = defaultdict(set)

        # Reverse index for cleanup: memory_id -> set of context_keys
        self._memory_contexts: dict[str, set[str]] = defaultdict(set)

        # State store for full snapshots (EpisodicMemory only stores hash reference)
        self._state_store = StateStore(max_entries=self.config.state_store_max_entries)

        # Thread safety - RWLock for concurrent reads, exclusive writes
        self._rwlock = RWLock()

        # Statistics
        self._stats = {
            "memories_captured": 0,
            "queries": 0,
        }

        # In-process tallies of MEMORY WORK, for the stalled-clock assert (memory-strength 2c-3).
        # Not ``_stats``: that dict is persisted and restored, so it cannot answer "did anything
        # happen since this session opened" after a load. These start at 0 for this object's life
        # and only ever rise, so any snapshot pair reads as a difference.
        self._work_lock = threading.Lock()
        # Inserts that exceeded max_nodes because nothing was evictable (#819), and the overage at which
        # the next warning fires (it doubles, so a store stuck over its cap logs O(log n) times).
        self._over_capacity_inserts = 0
        self._over_capacity_next_warning = 1
        self._captures_this_process = 0
        self._capture_seq_next = 0  # Phase 2d-1; guarded by _work_lock; resumed past the saved max on load
        # The first number this process can reserve (guarded by _work_lock): every lower number is loaded or gone
        # for good, so stored_capture_seqs reports holes only from here (Exp 63).
        self._capture_seq_floor = 0
        self._activations_this_process = 0
        self._episode_changes = 0  # episode events, closes and reactions (``change_mark``)

        # Deletion callbacks for subsystem cleanup
        self._on_memory_deleted: list[Callable[[str], None]] = []

        # Capture callbacks for subsystem notification (e.g., semantic embedding)
        self._on_memory_captured: list[Callable[[str, "EpisodicMemory"], None]] = []

        # Compression callbacks for subsystem cleanup (e.g., ConceptExtractor ref removal)
        self._on_memory_compressed: list[Callable[[str], None]] = []

        # Provenance collector (wired by MaximAgent.wire_provenance)
        self._collector: Any = None

        # Consolidation candidates queue (memories to evaluate for long-term promotion)
        # Bounded deque: oldest candidates are evicted when full so new memories
        # always get a chance at promotion instead of being silently dropped.
        self._consolidation_candidates: deque[str] = deque(maxlen=self.config.max_consolidation_candidates)

        # Track compressed vs full memory counts
        self._compressed_count: int = 0

        # Associative graph: memory nodes connected by recall-triggered
        # edges. Nodes here are memory_id strings; edges represent "this
        # memory record was recalled alongside that memory record". See
        # ``_restore_graph`` for the persistence shape.
        #
        # NOTE (Round 2 Arch important #3): this is a DIFFERENT graph
        # from ``self._binding_graph`` (P3a), which holds Hebbian edges
        # between substrate node IDs (not memory record IDs). The two
        # never share node-id namespaces and never cross-query. Stage 2
        # may rename one of them for clarity; Stage 1 keeps the names
        # distinguished via field comments + docstrings on the public
        # methods that query each.
        self._graph: DependencyGraph[str] = DependencyGraph()

        # Optional SCN reference for temporal-aware strategies
        self._scn: "SCN | None" = None

        # Async capture infrastructure
        self._capture_queue: queue.Queue[_CaptureRequest] = queue.Queue(maxsize=self.config.capture_queue_size)
        self._capture_worker_thread: threading.Thread | None = None
        self._capture_stop = threading.Event()
        # Every worker started and not yet stopped, so the session end can stop them all (#1438 PR 1a).
        self._capture_workers: list[CaptureWorker] = []
        self._capture_workers_lock = threading.Lock()

        # Dedup tracking: hash of recent observations → machinery-clock seconds. The class is documented thread-safe for
        # concurrent access, so the check, the update and the prune run as one step under this lock (#1135:
        # the unlocked prune raced concurrent ``store_observation`` callers on one instance).
        self._recent_observations: dict[int, float] = {}
        self._recent_observations_lock = threading.Lock()

        # ─────────────────────────────────────────────────────────────
        # P3a Stage 1 — Episode binding surface
        # ─────────────────────────────────────────────────────────────

        # Standalone store for closed episodes (held here rather than
        # inlined so P3b + P5 can extend EpisodeStore without touching
        # Hippocampus — Round 1 Arch important finding #1).
        self._episode_store: EpisodeStore = EpisodeStore()

        # Separate DependencyGraph for Hebbian co-activation edges
        # between SUBSTRATE NODE IDs (not memory record IDs). Kept
        # orthogonal to self._graph (which carries associative edges
        # between memory records) and orthogonal to ATL.graph (the
        # concept topology). See memory/episode.py for the binding-
        # graph ownership rationale.
        #
        # NOTE (Round 2 Arch important #3): node-id namespaces never
        # overlap with self._graph. Callers querying by memory record
        # id get nothing from this graph; callers querying by substrate
        # node id get nothing from self._graph. retrieve_on_cue() is
        # the Stage 1 public query surface and hits ONLY this graph.
        self._binding_graph: DependencyGraph[str] = DependencyGraph()

        # Pending-episode state — the episode currently being built,
        # one per Hippocampus instance. Created lazily on the first
        # observe_episode_event() call; cleared when the boundary
        # detector decides to close.
        self._pending_episode: PendingEpisodeState | None = None

        # Episode boundary detector with four default rules.
        # P3b will append per-channel rules via detector.add_rule().
        self._episode_detector = EpisodeBoundaryDetector(
            rules=[
                tick_gap_rule(self.config.episode.boundary_tick_gap),
                channel_change_rule(),
                scn_tag_change_rule(),
                tool_execution_rule(),
            ]
        )

        # Monotonic episode-id counter. Kept simple (string, not UUID)
        # so Stage 1 tests get deterministic ids.
        self._next_episode_ordinal: int = 0
        self._episode_lock = threading.RLock()

        # P4 Stage 1 — per-node modality sidecar. Maps substrate node
        # id → "text" | "vision". Populated automatically inside
        # _close_pending_episode_locked by draining
        # pending.node_modality_buffer BEFORE the Hebbian close runs.
        # There is NO public tag method — modality flows in through
        # CaptureEvent.modality and is structurally coupled to
        # activated_nodes by _apply_event_to_pending. Guarded by
        # self._episode_lock (matches the convention every other piece
        # of episode-binding state already follows). retrieve_cross_modal
        # snapshots the matching subset under _episode_lock and returns
        # a lock-free closure to spreading_activation; see that method
        # for the lock-inversion rationale. Persisted under the
        # "node_modality" top-level key in dump(); load_state replaces
        # wholesale (clear-then-load) for P3.5 atomic-rollback semantics.
        self._node_modality: dict[str, SubstrateModality] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # Factory class methods
    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        config: HippocampusConfig,
        persistence_path: str | None = None,
        *,
        machinery_clock: MachineryClock = HOST_MACHINERY_CLOCK,
    ) -> "Hippocampus":
        """Create hippocampus from config, auto-loading saved state if the file exists.

        The file is ``persistence_path`` when given, else ``config.persistence_path`` (#939: a path set
        only on the config used to be ignored here, so this "loading" constructor started empty).
        """
        instance = cls(config=config, machinery_clock=machinery_clock)
        path = persistence_path or config.persistence_path
        if path:
            instance.load(path, missing_ok=True)
        return instance

    @classmethod
    def empty(
        cls, config: HippocampusConfig | None = None, *, machinery_clock: MachineryClock = HOST_MACHINERY_CLOCK
    ) -> "Hippocampus":
        """Create empty hippocampus with no saved state."""
        return cls(config=config or HippocampusConfig(), machinery_clock=machinery_clock)

    # ─────────────────────────────────────────────────────────────────────────
    # SCN Integration
    # ─────────────────────────────────────────────────────────────────────────

    def connect_scn(self, scn: "SCN") -> None:
        """Connect SCN for temporal-aware sleep consolidation.

        When connected, the Hippocampus will:
        - Use TemporalAwareStrategy for smarter memory retention
        - Protect sole representatives of time slots
        - Preserve memories in rhythmic patterns
        - Enable temporal clustering for batch operations

        Args:
            scn: SCN instance to use for temporal queries
        """
        self._scn = scn
        # Register for memory deletion notifications
        self.register_deletion_callback(scn.remove_memory)
        logger.info("Connected SCN to Hippocampus (temporal-aware consolidation enabled)")

    @property
    def scn(self) -> "SCN | None":
        """Get the connected SCN, if any."""
        return self._scn

    # ─────────────────────────────────────────────────────────────────────────
    # MemoryLayer Protocol
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def layer_name(self) -> str:
        return "hippocampus"

    @property
    def graph(self) -> DependencyGraph:
        return self._graph

    def store(self, record: "EpisodicMemory", **kwargs: Any) -> str:  # ``encoding=`` required, as capture()
        """MemoryLayer protocol: store a pre-built EpisodicMemory."""
        return self.capture(record=record, **kwargs)

    def remove(self, record_id: str) -> None:
        """MemoryLayer protocol: remove a memory by ID."""
        with self._rwlock.write():
            if record_id in self._memories:
                mem = self._memories[record_id]
                if isinstance(mem, CompressedMemory):
                    self._compressed_count -= 1
                self._remove_memory(record_id)

    # ─────────────────────────────────────────────────────────────────────────
    # Core Operations
    # ─────────────────────────────────────────────────────────────────────────

    def capture(
        self,
        perception: Perception | None = None,
        context: Context | None = None,
        decision: Decision | None = None,
        action: Action | None = None,
        outcome: Outcome | None = None,
        run_id: str = "",
        *,
        encoding: EncodingSignals,
        record: EpisodicMemory | None = None,
        state_snapshot: dict[str, Any] | None = None,
        situation: "Mapping[str, str] | None" = None,
        experience_us: int | None = None,
        capture_seq: int | None = None,
    ) -> str:
        """Capture a complete agentic loop as an episodic memory.

        ``encoding`` is REQUIRED (memory-strength Phase 2b): the importance signals present at this
        capture, each measured or ``None``. A site with none passes
        ``EncodingSignals.unmeasured(site)`` -- explicitly, so no path stores a trace without saying what
        it was encoded with.

        Supports two paths:
        1. Individual args (existing API): perception, context, etc.
        2. Pre-built record (MemoryLayer protocol): record=EpisodicMemory(...)

        Args:
            perception: What was observed.
            context: State context at decision time.
            decision: What was decided and why.
            action: What action was taken.
            outcome: What happened as a result.
            run_id: Optional run identifier.
            record: Pre-built EpisodicMemory (overrides individual args).
            state_snapshot: Optional full state to store in StateStore.
            situation: The loop's substrate clusters at capture, ``{modality: EC cluster id}``
                (Phase 2S-b). Set BEFORE the insert, because the insert notifies ConceptExtractor,
                which links the situation's concepts to this trace.
            experience_us: When the moment happened, in experience µs (Phase 2d-1). Defaults to
                now -- right for every door that captures on the moment's own thread; only the async
                loop path passes it (stamped at enqueue).
            capture_seq: This capture's place in the store's sequence; defaults to the next one.
                Passed with ``experience_us`` by the async path, reserved at enqueue.

        Returns:
            The memory_id of the captured memory.
        """
        # Fail before any mutation (2d-1): a seconds float here is the seconds-vs-µs seam the strength
        # model exists to keep out, and the loader would refuse on reload what this door had accepted.
        for _name, _value in (("experience_us", experience_us), ("capture_seq", capture_seq)):
            if _value is not None and (not isinstance(_value, int) or isinstance(_value, bool) or _value < 0):
                raise ValueError(
                    f"capture(): {_name} must be a non-negative int (experience µs / a sequence number), got {_value!r}"
                )
        # The record parts are typed objects, not text (1.3.1): `capture(perception="dark cave ahead")`
        # used to fail deep inside with "'str' object has no attribute 'salience'".
        for _name, _value, _type in (
            ("perception", perception, Perception),
            ("context", context, Context),
            ("decision", decision, Decision),
            ("action", action, Action),
            ("outcome", outcome, Outcome),
            ("record", record, EpisodicMemory),
        ):
            if _value is not None and not isinstance(_value, _type):
                hint = " -- wrap text as Perception(observations={'text': ...})" if _name == "perception" else ""
                raise TypeError(f"capture(): {_name} must be a {_type.__name__}, got {type(_value).__name__}{hint}")
        memory_id, memory = self._build_capture_record(
            perception=perception,
            context=context,
            decision=decision,
            action=action,
            outcome=outcome,
            run_id=run_id,
            record=record,
            state_snapshot=state_snapshot,
        )
        memory.encoding = require_encoding(encoding)
        # A pre-built record keeps its own situation unless one is passed; either is validated.
        memory.situation = _require_situation(situation if situation is not None else memory.situation)
        self._stamp_encoding_strength(memory, experience_us=experience_us, capture_seq=capture_seq)
        memory.content_tokens()  # keyed once here, outside the lock: a query never re-keys a store (SF5)

        with self._rwlock.write():
            self._insert_and_index_locked(memory_id, memory)

        self._emit_capture_telemetry(memory_id, memory)
        return memory_id

    def activate(self, record_ids: "Iterable[str]", *, source: str) -> int:
        """``MemoryLayer.activate``, plus this store's own tally of activations (2c-3).

        The tally is what lets ``MemoryHub`` tell "the clock did not move because nothing happened"
        (fine) from "the clock did not move although memories were used" (the silent no-op that
        leaves a strength model keeping everything forever).
        """
        counted = super().activate(record_ids, source=source)
        if counted:
            with self._work_lock:
                self._activations_this_process += counted
        return counted

    def session_work(self) -> tuple[int, int]:
        """``(captures, activations)`` since this object was constructed. Monotonic; never loaded."""
        with self._work_lock:
            return (self._captures_this_process, self._activations_this_process)

    def stored_capture_seqs(self) -> tuple[int, list[list[int]]]:
        """``(horizon, holes)``: the highest ``capture_seq`` stored now (-1 when none is; the stored set is read under
        one lock, the floor under the work lock, and the floor moves only at a load), and
        the numbers from this process's first reservable one up to the horizon that are not stored, as inclusive
        ``[start, end]`` ranges (Exp 63's ``goal_path_horizon`` / ``goal_path_holes``). Numbers are reserved before
        their memory lands (the loop's async capture reserves at enqueue, a direct capture at insert), so a later
        number can be stored while an earlier one is in flight: what a recall can see is ``capture_seq <= horizon``
        minus the holes. Numbers below the floor were loaded or are gone for good (never in a later save either),
        assuming the load precedes the first reservation (it does: a store loads at construction)."""
        with self._rwlock.read():
            stored = {s for m in self._memories.values() if isinstance(s := getattr(m, "capture_seq", None), int)}
        with self._work_lock:
            floor = self._capture_seq_floor
        horizon = max(stored) if stored else -1
        holes: list[list[int]] = []
        for s in range(floor, horizon + 1):
            if s in stored:
                continue
            if holes and holes[-1][1] == s - 1:
                holes[-1][1] = s
            else:
                holes.append([s, s])
        return horizon, holes

    def turn_records(self, capture_id: str, text: str) -> tuple[str, ...]:
        """The turn's own records: its arrival capture, and every later record holding exactly its words (``text``),
        because an action taken on the same observation stores them too. Earlier records of those words are earlier
        episodes, which are ordinary memories (#1573). A capture not yet stored is still its own id."""
        from maxim.memory.text import same_words

        words = same_words(text)
        with self._rwlock.read():
            first = getattr(self._memories.get(capture_id), "capture_seq", None)
            if not words or not isinstance(first, int):
                return (capture_id,)
            later = (
                m.id
                for m in self._memories.values()
                if isinstance(seq := getattr(m, "capture_seq", None), int)
                and seq > first
                and same_words(m.input_text) == words
            )
            return (capture_id, *later)

    def next_capture_seq(self) -> int:
        """Reserve the next capture sequence number (Phase 2d-1). Monotonic per store, across loads --
        ordered, not contiguous: a capture the full queue drops has already taken its number. The clock
        read and this reservation are separate, so order traces by ``(encoded_at_us, capture_seq)``."""
        with self._work_lock:
            seq = self._capture_seq_next
            self._capture_seq_next += 1
            return seq

    def _resolve_retro_tags_locked(self) -> int:
        """Retroactive tagging (memory-strength 2d-2; docs/plans/memory_2d2_retroactive_tagging.md).

        Every trace whose ``encoding_tag`` is STRICTLY above
        ``RETRO_TAG_THRESHOLD`` reaches back over the related traces encoded before it, within
        ``retro_cutoff_us``, and raises their ``retro_tag`` to
        ``max(retro_tag, tag_e * exp(-dt / retro_tau_us) * rel)`` -- a backward eligibility window read
        at consolidation. Relatedness is the fraction of the event's world/audio clusters the earlier
        trace shares (situation-only: no situation, no tag). Only episodic traces that recorded when
        they happened (2d-1: both ``encoded_at_us`` and ``capture_seq``, so the order is total) take part. The caller holds the store's write lock; each record update
        takes that record's ``_touch_lock`` (store -> record, the existing order). Stamped whatever
        the strategy; only ``StrengthStrategy`` reads ``retro_tag``. Returns the number of tag raises (a trace raised by two events counts twice).

        Every strong event is re-resolved at every sleep -- idempotent, because a tag only ever rises
        to the max. There is deliberately no "resolved up to" watermark: an async capture reserves its
        ``capture_seq`` when it is QUEUED and lands when the worker stores it, possibly after a sleep
        that already saw a later seq, so a watermark would skip a late strong event forever (and leave
        a late lead-in untagged by an event already resolved).

        One action writes several traces (loop, reflection, pain); only the loop capture carries a
        situation, so under situation-only relatedness they never tag each other. A new site that
        stamps a situation on a secondary trace must revisit that.
        """
        from maxim.memory.types import EpisodicMemory

        timed = sorted(
            (
                m
                for m in self._memories.values()
                if isinstance(m, EpisodicMemory) and m.encoded_at_us is not None and m.capture_seq is not None
            ),
            key=lambda m: (m.encoded_at_us, m.capture_seq),
        )
        tau = float(self.config.retro_tau_us)
        cutoff = self.config.retro_cutoff_us
        raised = 0
        for idx, event in enumerate(timed):
            if (event.encoding_tag or 0.0) <= RETRO_TAG_THRESHOLD:
                continue
            cue = {m: c for m, c in (event.situation or {}).items() if m in RETRO_TAG_MODALITIES}
            if not cue:
                continue
            for j in range(idx - 1, -1, -1):  # strictly before, by (encoded_at_us, capture_seq)
                earlier = timed[j]
                dt = event.encoded_at_us - earlier.encoded_at_us
                if dt > cutoff:
                    break
                shared = sum(1 for m, c in cue.items() if (earlier.situation or {}).get(m) == c)
                if not shared:
                    continue
                r = event.encoding_tag * math.exp(-dt / tau) * (shared / len(cue))
                with earlier._touch_lock:
                    if earlier.retro_tag is None or r > earlier.retro_tag:
                        earlier.retro_tag = r  # <= 1: tag_e, the decay and rel are each in [0, 1]
                        raised += 1
        return raised

    def _resume_capture_seq(self) -> None:
        """After a load: continue the sequence past every saved trace, so order survives a restart."""
        saved = [s for m in self._memories.values() if (s := getattr(m, "capture_seq", None)) is not None]
        with self._work_lock:
            self._capture_seq_next = max(self._capture_seq_next, max(saved) + 1 if saved else 0)
            self._capture_seq_floor = self._capture_seq_next

    def _stamp_encoding_strength(
        self, memory: "EpisodicMemory", *, experience_us: int | None = None, capture_seq: int | None = None
    ) -> None:
        """Record how strongly this trace encoded, from the signals it was captured with.

        Stamped at capture, never recomputed: novelty is weighted by how many traces the store held
        when this one formed, so the same signals in a bigger store are a different tag. Re-tuning
        ``strength_s_base`` / ``strength_k`` therefore changes what encodes NEXT, not what already
        happened -- the record is history, not a view.

        The ANCHOR is stamped here too (2c-3): the experience time ``R = exp(-dt/S)`` decays from.
        Stamped on EVERY capture, whatever the configured strategy, for the same reason ``S`` is --
        a trace that was alive before the strategy was selected must still be able to say when it
        formed, and a field only some runs stamp is one no later run can trust.
        """
        if memory.encoding is None:  # store()/capture() require encoding, so this is belt not braces
            return
        reference_size = len(self._memories)
        tag = encoding_tag(memory.encoding, novelty_reference_size=reference_size)
        memory.encoding_tag = tag
        memory.novelty_reference_size = reference_size
        memory.storage_strength = initial_storage_strength(
            tag, s_base=self.config.strength_s_base, k=self.config.strength_k
        )
        # 2d-1: when it HAPPENED (enqueue time on the async path), fixed; R decays from the same moment.
        encoded = self.experience_clock.now_us() if experience_us is None else experience_us
        memory.encoded_at_us = encoded
        memory.capture_seq = self.next_capture_seq() if capture_seq is None else capture_seq
        memory.retrievability_anchor_us = encoded

    def _build_capture_record(
        self,
        *,
        perception: Perception | None,
        context: Context | None,
        decision: Decision | None,
        action: Action | None,
        outcome: Outcome | None,
        run_id: str,
        record: EpisodicMemory | None,
        state_snapshot: dict[str, Any] | None,
    ) -> tuple[str, EpisodicMemory]:
        """Build a capture-ready (id, EpisodicMemory) tuple.

        Two paths: a pre-built record passes through unchanged, otherwise
        the individual percept/decision/action/outcome args are normalized
        and wrapped in a fresh ``EpisodicMemory``. Pre-lock so callers can
        keep critical-section work to the minimum.
        """
        if record is not None:
            return record.id, record

        memory_id = str(uuid4())
        now = time.time()

        # Store state snapshot and get reference
        if state_snapshot is not None:
            if context is None:
                context = Context()
            context.state_ref = self._state_store.store(state_snapshot)

        # Clamp salience to valid range
        if perception is not None and perception.salience is not None:
            perception.salience = max(0.0, min(1.0, perception.salience))

        memory = EpisodicMemory(
            id=memory_id,
            timestamp=now,
            run_id=run_id,
            created_at=now,
            accessed_at=now,
            access_count=1,
            perception=perception or Perception(),
            context=context or Context(),
            decision=decision or Decision(),
            action=action or Action(),
            # No outcome given is not a failure (#843): an observation or a bare capture is unknown.
            outcome=outcome or Outcome(success=None),
        )
        return memory_id, memory

    def _insert_and_index_locked(self, memory_id: str, memory: EpisodicMemory) -> None:
        """Insert + index a memory inside the write lock.

        Caller must hold ``self._rwlock.write()``. Handles capacity
        eviction, indexing, stats bookkeeping, immediate-promotion checks,
        consolidation-candidate enrollment, and associative-graph linking.
        """
        # Capacity check — evict before insert. The cap is judged AFTER the eviction attempt: a store
        # can already be over it (a load_state of a larger store; memories promoted to long-term at
        # birth), and then one eviction still leaves it over. Either way the insert is loud (#819).
        if len(self._memories) >= self.config.max_nodes:
            self._evict_one()
            if len(self._memories) >= self.config.max_nodes:
                self._note_over_capacity()
        else:
            self._over_capacity_next_warning = 1  # back under the cap: the next overage warns again

        self._memories[memory_id] = memory
        self._index_memory(memory_id, memory)

        # Update stats
        self._stats["memories_captured"] += 1
        with self._work_lock:
            self._captures_this_process += 1
        if memory.outcome.success is True:
            self._stats["successful"] = self._stats.get("successful", 0) + 1
        elif memory.outcome.success is False:
            self._stats["failed"] = self._stats.get("failed", 0) + 1
        else:  # not an action outcome (#843)
            self._stats["unknown_outcome"] = self._stats.get("unknown_outcome", 0) + 1

        # Check for immediate promotion to long-term (very high importance)
        if (
            memory.perception.salience >= self.config.immediate_promotion_salience
            or memory.perception.novelty >= self.config.immediate_promotion_novelty
        ):
            memory.long_term = True
            memory.consolidated_at = time.time()
            self._stats["long_term_count"] = self._stats.get("long_term_count", 0) + 1
            logger.debug("Immediately promoted memory %s to long-term", memory_id[:8])
        elif (
            memory.perception.salience > 0.7
            or memory.perception.novelty > 0.7
            or memory.perception.cli_input
            or memory.perception.transcript
        ):
            self._add_consolidation_candidate(memory_id)

        # Form associative edges to similar recalled memories
        if self.config.enable_associative_graph:
            self._form_associations(memory_id, memory)

    def _emit_capture_telemetry(self, memory_id: str, memory: EpisodicMemory) -> None:
        """Emit logging, sim traces, and capture-callback notifications.

        Runs after the write lock is released so callbacks don't deadlock
        or block other captures. Best-effort: callback failures are logged
        as warnings, sim-logger failures as debug.
        """
        logger.debug(
            "Captured memory %s: goal=%s, tool=%s, success=%s",
            memory_id[:8],
            memory.context.active_goal,
            memory.action.tool_name,
            memory.outcome.success,
        )

        # Simulation verbosity (best-effort trace).
        # Low-salience observations (settling cycles) go to debug only —
        # real action captures (tool_name set) always print.
        try:
            from maxim.simulation.sim_logger import sim_memory, sim_debug

            is_observation = not memory.action.tool_name
            msg = f"Captured: {memory.action.tool_name or 'observation'} (salience={memory.perception.salience:.2f})"
            if is_observation:
                sim_debug("HIPPOCAMPUS", msg, goal=memory.context.active_goal, success=memory.outcome.success)
            else:
                sim_memory(msg, goal=memory.context.active_goal, success=memory.outcome.success)
        except Exception as e:
            logger.debug("sim_logger unavailable for capture trace: %s", e)

        # Notify capture callbacks (e.g., for semantic embedding)
        for callback in self._on_memory_captured:
            try:
                callback(memory_id, memory)
            except Exception as e:
                logger.warning("Memory capture callback failed: %s", e)

    def store_observation(self, text: str, metadata: dict[str, Any] | None = None) -> str:
        """Lightweight observation capture for NPC agents.

        Stores a text percept as a minimal EpisodicMemory without full
        decision/action/outcome structure.  Suitable for NPC agents that
        witness events but don't make complex tool-based decisions.

        Applies dedup: near-identical observations within ``dedup_window_s``
        (default 30s) of the machinery clock are silently dropped to reduce memory spam. The window never
        persists, so its stamp and its reader are one closed pair (world clock A-pre PR 4).

        Args:
            text: The observation text (scene narrative, outcome description).
            metadata: Optional dict with extra context (agent_id, encounter, etc.).

        Returns:
            Memory ID (UUID string), or empty string if deduped.
        """
        # Dedup check — reject near-identical observations within window. Check, record and prune are one
        # step under the lock, so two threads cannot both admit the same observation and a prune never
        # iterates the tracker while another thread writes it (#1135). The capture itself runs unlocked.
        obs_hash = hash(text.strip().lower()[:200])
        window = self.config.dedup_window_s
        with self._recent_observations_lock:
            now = self._machinery_clock.now_s()
            last_seen = self._recent_observations.get(obs_hash)
            # A clock that went backwards (a world that reset its clock, a wall stepped back) leaves stamps in the
            # future: a negative gap is outside the window, and the prune drops them, so nothing is suppressed until
            # the clock catches up (owner, PR 4 review).
            if last_seen is not None and 0.0 <= (now - last_seen) < window:
                return ""  # Deduped
            self._recent_observations[obs_hash] = now
            cutoff = now - window
            self._recent_observations = {h: t for h, t in self._recent_observations.items() if cutoff < t <= now}

        perception = Perception(
            observations={"text": text, **(metadata or {})},
            detected_objects=[],
            detected_people=[],
            tool_alternatives=[],
            salience=0.5,
            novelty=0.3,
        )
        # Those two are constants, not measurements: the trace records that nothing was measured.
        return self.capture(perception=perception, encoding=EncodingSignals.unmeasured("observation"))

    def capture_from_loop(
        self,
        observation: dict[str, Any],
        state: Any,
        intent: dict[str, Any],
        decision: dict[str, Any],
        action: dict[str, Any],
        result: Any,
        evaluations: list[dict[str, Any]] | None = None,
        run_id: str = "",
        *,
        encoding: EncodingSignals,
        situation: "Mapping[str, str] | None",
        experience_us: int | None = None,
        capture_seq: int | None = None,
    ) -> str:
        """Convenience method to capture from agent_loop outputs.

        ``situation`` is REQUIRED (memory-strength Phase 2S-b): the loop's substrate clusters at this
        capture, or ``None`` when the path computed none -- stated explicitly, so no loop path
        silently records a trace without saying where it happened.

        Converts the raw loop data into structured EpisodicMemory components.
        """
        # Extract perception
        perception = Perception(
            observations=observation if isinstance(observation, dict) else {},
            cli_input=observation.get("cli_input") if isinstance(observation, dict) else None,
            transcript=observation.get("transcript") if isinstance(observation, dict) else None,
            detected_objects=observation.get("detected_objects", []) if isinstance(observation, dict) else [],
            detected_people=observation.get("detected_people", []) if isinstance(observation, dict) else [],
            salience=observation.get("salience", 0.5) if isinstance(observation, dict) else 0.5,
            novelty=observation.get("novelty", 0.5) if isinstance(observation, dict) else 0.5,
        )

        # Extract state snapshot
        state_snapshot = None
        if hasattr(state, "snapshot") and callable(state.snapshot):
            try:
                state_snapshot = state.snapshot()
            except Exception as e:
                logger.warning("State snapshot failed during capture: %s", e)
        elif hasattr(state, "data"):
            state_snapshot = dict(state.data) if hasattr(state.data, "items") else {}

        # Build context
        ctx = Context(
            active_goal=intent.get("goal") if intent else None,
            active_mode=state_snapshot.get("mode", "observe") if state_snapshot else "observe",
        )

        # Build decision
        dec = Decision(
            intent=intent or {},
            reasoning=intent.get("reasoning") if intent else None,
            confidence=intent.get("confidence", 1.0) if intent else 1.0,
        )

        # Build action
        # Shapes are checked, not guessed (#815): a non-mapping `action` used to reach `.get` and
        # raise AttributeError deep in the capture, so failed tool results were never stored.
        if action and not isinstance(action, Mapping):
            raise TypeError(
                f"capture_from_loop: action must be a mapping like {{'tool': ...}}, got {type(action).__name__}"
            )
        act = Action(
            tool_name=action.get("tool", "") if action else "",
            tool_params=action.get("params", {}) if action else {},
        )

        # Build outcome. `result` is a ToolResult-like object OR a mapping with success/error keys
        # (#814: a dict result used to read as success, storing goal failures as successes). A result
        # that states no success -- a percept's empty one -- is not an action outcome: unknown, None
        # (#843; it defaulted to True, earning the percept a "successful interaction" floor).
        success: bool | None = None
        error = None
        if isinstance(result, Mapping):
            if result.get("success") is not None:  # a stated None stays unknown
                success = bool(result["success"])
            if result.get("error"):
                error = str(result["error"])
        else:
            if getattr(result, "success", None) is not None:
                success = bool(result.success)
            if hasattr(result, "error"):
                error = str(result.error) if result.error else None

        out = Outcome(
            success=success,
            result=result
            if not hasattr(result, "to_dict")
            else result.to_dict()
            if hasattr(result, "to_dict")
            else str(result),
            error=error,
            evaluations=evaluations or [],
        )

        return self.capture(
            perception=perception,
            context=ctx,
            decision=dec,
            action=act,
            outcome=out,
            run_id=run_id,
            state_snapshot=state_snapshot,
            encoding=encoding,
            situation=situation,
            experience_us=experience_us,
            capture_seq=capture_seq,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Async Capture (Passive Hippocampus)
    # ─────────────────────────────────────────────────────────────────────────

    def start_capture_worker(
        self,
        thread_registry: Any | None = None,
    ) -> CaptureWorker:
        """Start a background capture worker and return its handle (#1438 PR 0).

        Each worker has its OWN stop event, so a session that stops its worker never stops another loop's on the same
        Hippocampus (the old single shared event did). Two workers may overlap briefly, which is safe:
        ``queue.Queue.get`` hands each item to exactly one worker, and there is never a window with none.

        Args:
            thread_registry: Optional ThreadRegistry for coordinated shutdown.
        """
        stop = threading.Event()
        thread = threading.Thread(target=self._capture_worker, args=(stop,), daemon=True, name="hippocampus-capture")
        worker = CaptureWorker(thread=thread, stop=stop)
        # The most recent worker, for a caller that stops without a handle (scripts; stop_capture_worker()).
        self._capture_stop = stop
        self._capture_worker_thread = thread
        with self._capture_workers_lock:
            self._capture_workers.append(worker)
        thread.start()
        if thread_registry is not None:
            thread_registry.register("hippocampus-capture", thread)
        return worker

    def stop_capture_worker(self, worker: CaptureWorker | None = None, *, timeout: float = 5.0) -> None:
        """Drain the queue, then stop ``worker`` (else the most recently started one), within about ``timeout``."""
        started = time.monotonic()
        self.flush(timeout=max(0.0, timeout))
        stop, thread = (
            (worker.stop, worker.thread) if worker is not None else (self._capture_stop, self._capture_worker_thread)
        )
        stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, min(2.0, timeout - (time.monotonic() - started))))
        with self._capture_workers_lock:
            self._capture_workers = [w for w in self._capture_workers if w.thread is not thread]

    def stop_capture_workers(self, timeout: float) -> bool:
        """Drain the queue, then stop EVERY worker this Hippocampus started, within ``timeout`` (#1438 PR 1a).

        The session end's flush step: the last queued captures land (and feed the ConceptExtractor and the embedder,
        flushed next) before the stores are saved. Returns False when a worker is still alive when the time runs out;
        the session end logs it and saves anyway (every store guards itself, so a late capture is in the next save).

        It stops EVERY worker, unlike :meth:`stop_capture_worker`'s per-handle stop (PR 0): the session is ending, and
        no shipped path runs two loops on one Hippocampus at once.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        self.flush(timeout=max(0.0, timeout))
        with self._capture_workers_lock:
            workers = list(self._capture_workers)
        for worker in workers:
            worker.stop.set()
        for worker in workers:
            if worker.thread.is_alive():
                worker.thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._capture_workers_lock:
            self._capture_workers = [w for w in self._capture_workers if w.thread.is_alive()]
            return not self._capture_workers

    def capture_from_loop_async(
        self, *, encoding: EncodingSignals, situation: "Mapping[str, str] | None", **kwargs: Any
    ) -> None:
        """Non-blocking capture: queue for background processing.

        Snapshots mutable data immediately to avoid closure issues.
        If the queue is full, drops the oldest capture (logged warning).

        Accepts the same kwargs as capture_from_loop(); ``encoding`` and ``situation`` are REQUIRED and
        checked HERE, on the caller's thread -- the worker only logs a failure, so a bad capture must
        fail before it is queued.
        """
        require_encoding(encoding)
        situation = _require_situation(situation)
        # Snapshot state NOW to avoid stale references
        state = kwargs.get("state")
        state_snapshot = None
        if hasattr(state, "snapshot") and callable(state.snapshot):
            try:
                state_snapshot = state.snapshot()
            except Exception as e:
                logger.warning("State snapshot failed during capture: %s", e)
        elif hasattr(state, "data") and hasattr(state.data, "items"):
            state_snapshot = dict(state.data)

        request = _CaptureRequest(
            observation=dict(kwargs.get("observation", {})),
            state_snapshot=state_snapshot,
            intent=dict(kwargs.get("intent", {})),
            decision=dict(kwargs.get("decision", {})),
            action=dict(kwargs.get("action", {})),
            result=kwargs.get("result"),
            run_id=kwargs.get("run_id", ""),
            queued_at=time.time(),
            encoding=encoding,
            situation=situation,
            experience_us=self.experience_clock.now_us(),
            capture_seq=self.next_capture_seq(),
        )
        try:
            self._capture_queue.put(request, timeout=0.1)
        except queue.Full:
            # Queue full — drop oldest to make room.  The get+put is not
            # atomic, but the worst case is a dropped item (acceptable)
            # rather than a crash (unacceptable).
            logger.warning("Hippocampus capture queue full, dropping oldest")
            try:
                self._capture_queue.get_nowait()
                self._capture_queue.task_done()
            except queue.Empty:
                pass
            try:
                self._capture_queue.put_nowait(request)
            except queue.Full:
                logger.warning("Hippocampus capture queue still full after drop — item lost")

    def flush(self, timeout: float = 10.0) -> bool:
        """Block until all queued captures are processed.

        Call before session-end consolidation or final save.
        Returns True if queue drained within timeout.

        Uses the Queue's internal condition variable (``all_tasks_done``)
        instead of polling ``empty()`` — this is both more reliable and
        more efficient (no busy-wait).
        """
        if self._capture_queue.unfinished_tasks == 0:
            return True
        with self._capture_queue.all_tasks_done:
            if self._capture_queue.unfinished_tasks > 0:
                self._capture_queue.all_tasks_done.wait(timeout=timeout)
        if self._capture_queue.unfinished_tasks > 0:
            logger.warning(
                "Hippocampus flush timed out, %d items remain",
                self._capture_queue.unfinished_tasks,
            )
            return False
        return True

    def _capture_worker(self, stop: threading.Event | None = None) -> None:
        """Background thread: drain capture queue, process each, until ITS stop event is set."""
        stop = stop if stop is not None else self._capture_stop
        while not stop.is_set():
            try:
                request = self._capture_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process_capture(request)
            except Exception as e:
                logger.error("Async capture failed: %s", e)
            finally:
                self._capture_queue.task_done()

    def _process_capture(self, request: _CaptureRequest) -> None:
        """Process a queued capture request. Runs on worker thread."""
        latency_ms = (time.time() - request.queued_at) * 1000
        logger.debug("Processing capture (queue latency: %.1fms)", latency_ms)
        self.capture_from_loop(
            observation=request.observation,
            state=_SnapshotState(request.state_snapshot),
            intent=request.intent,
            decision=request.decision,
            action=request.action,
            result=request.result,
            run_id=request.run_id,
            encoding=request.encoding,
            situation=request.situation,
            experience_us=request.experience_us,
            capture_seq=request.capture_seq,
        )

    def get(self, memory_id: str) -> EpisodicMemory | CompressedMemory | None:
        """Get a memory by its ID.

        Updates the access timestamp and count.

        Args:
            memory_id: The memory ID to retrieve.

        Returns:
            The memory (EpisodicMemory or CompressedMemory), or None if not found.
        """
        with self._rwlock.write():  # Write lock because we update access tracking
            memory = self._memories.get(memory_id)
            if memory is not None:
                memory.accessed_at = time.time()
                memory.access_count += 1
            return memory

    def recall_by_ids(
        self,
        record_ids: list[str],
    ) -> list[EpisodicMemory | CompressedMemory]:
        """Bulk-load memories by ID. Skips missing IDs.

        Single lock acquisition for the entire batch — more efficient
        than iterating get() which acquires a write lock per call.
        Does NOT update access tracking (callers doing bulk analysis
        shouldn't inflate access counts).
        """
        with self._rwlock.read():
            results = []
            for rid in record_ids:
                mem = self._memories.get(rid)
                if mem is not None:
                    results.append(mem)
            return results

    def search_by_content(
        self,
        query: str,
        limit: int = 20,
        *,
        retrieval_context: RetrievalContext | None = None,
        exclude_ids: Collection[str] = (),
        collapse_copies: bool = False,
    ) -> list[EpisodicMemory | CompressedMemory]:
        """Search memories by text content across all fields.

        Searches perception.observations, outcome.result, and
        decision.reasoning for the query string (case-insensitive).

        Args:
            query: Text to search for.
            limit: Maximum number of results.
            exclude_ids: Never matches, so they take no place inside ``limit``.
            collapse_copies: An episode stored many times takes one place (``distinct_copies``, #1573).

        Returns:
            Matching memories, most recent first.
        """
        if not query:
            return []

        query_lower = query.lower()
        results: list[EpisodicMemory | CompressedMemory] = []

        with self._rwlock.read():
            n_total = len(self._memories)
            for memory in self._memories.values():
                if memory.id not in exclude_ids and self._memory_matches_query(memory, query_lower):
                    results.append(memory)

            # Structured trace for JSONL capture
            sample_obs = ""
            sample_res = ""
            if not results and self._memories:
                sample = next(iter(self._memories.values()))
                p = getattr(sample, "perception", None)
                sample_obs = str(getattr(p, "observations", ""))[:120] if p else ""
                o = getattr(sample, "outcome", None)
                sample_res = str(getattr(o, "result", ""))[:120] if o else ""
            logger.info(
                "hippocampus search",
                extra={
                    "event": "hippocampus_search",
                    "data": {
                        "query": query[:80],
                        "total_memories": n_total,
                        "matches": len(results),
                        "sample_obs": sample_obs,
                        "sample_result": sample_res,
                    },
                },
            )

            results.sort(key=lambda m: m.timestamp, reverse=True)
            return (distinct_copies(results) if collapse_copies else results)[:limit]

    @staticmethod
    def _searchable_values(memory: Any) -> list[Any]:
        """The fields ``search_by_content`` matches on: a record's ``text_fields`` (an episode: what it heard, its
        reasoning, its outcome; a compressed record: what its episode heard, #1137), else a duck-typed record's
        perception observations, outcome result, decision reasoning, and summary. One list for the matcher and for
        ``matching_sentence`` (#845: a consumer kept its own copy, and the two drifted)."""
        text_fields = getattr(memory, "text_fields", None)
        if callable(text_fields):  # an episode names its own text, the list its ranker reads too (S4)
            return list(text_fields())
        perception = getattr(memory, "perception", None)
        outcome = getattr(memory, "outcome", None)
        decision = getattr(memory, "decision", None)
        return [
            getattr(perception, "observations", None) if perception is not None else None,
            getattr(outcome, "result", None) if outcome is not None else None,
            getattr(decision, "reasoning", None) if decision is not None else None,
            getattr(memory, "summary", None),
        ]

    @staticmethod
    def _memory_matches_query(memory: Any, query_lower: str) -> bool:
        """Check if a memory's TEXT matches the query: its readable text values, never ``str(value)`` -- a dict's
        repr made its keys content, so "error", "salience" or "pain" matched every record (#1163)."""
        return any(query_lower in text.lower() for text in Hippocampus.memory_texts(memory))

    @staticmethod
    def memory_texts(memory: Any) -> list[str]:
        """The readable text a memory holds: the string values of the searchable fields, inside dicts and lists to
        a bounded depth, metadata keys skipped and derived (framed) text removed (``memory/text.py::text_values``)."""
        from maxim.memory.text import text_values

        texts: list[str] = []
        for value in Hippocampus._searchable_values(memory):
            texts.extend(text_values(value))
        return texts

    @staticmethod
    def matching_sentence(memory: Any, query: str, *, max_chars: int = 200) -> str:
        """The sentence of ``memory``'s text that mentions ``query`` (case-insensitive), or "".

        A sentence longer than ``max_chars`` is cut to a window around the match, so the shown
        text still contains it. A memory that matched only through a non-text value or a dict key
        has no such sentence.
        """
        query_lower = query.lower()
        for text in Hippocampus.memory_texts(memory):
            for sentence in text.replace("\n", " ").split(". "):
                sentence = sentence.strip().rstrip(".")
                at = sentence.lower().find(query_lower)
                if at < 0:
                    continue
                if len(sentence) > max_chars:
                    start = max(0, min(at - (max_chars - len(query)) // 2, len(sentence) - max_chars))
                    sentence = sentence[start : start + max_chars].strip()
                return sentence + "."
        return ""

    def get_state(self, state_ref: str) -> dict[str, Any] | None:
        """Retrieve a full state snapshot from the StateStore.

        Args:
            state_ref: The state reference from a memory's context.state_ref.

        Returns:
            The full state dictionary, or None if evicted.
        """
        return self._state_store.get(state_ref)

    # ─────────────────────────────────────────────────────────────────────────
    # Index Views (for subsystem access)
    # ─────────────────────────────────────────────────────────────────────────

    def get_memories_by_index(self, index_key: str) -> list[EpisodicMemory]:
        """Get all memories matching an index key.

        Args:
            index_key: Full index key like "goal:find cup" or "tool:speak".

        Returns:
            List of matching memories.
        """
        with self._rwlock.read():
            memory_ids = self._context_index.get(index_key, set())
            return [self._memories[mid] for mid in memory_ids if mid in self._memories]

    def index_keys(self) -> list[str]:
        """Return all index keys."""
        with self._rwlock.read():
            return list(self._context_index.keys())

    # ─────────────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Return hippocampus statistics."""
        with self._rwlock.read():
            # Count long-term memories
            long_term_count = sum(1 for m in self._memories.values() if getattr(m, "long_term", False))

            # Count graph nodes and edges
            graph_stats = self._graph.to_dict()
            graph_node_count = len(graph_stats.get("nodes", []))
            graph_edge_count = len(graph_stats.get("edges", []))

            return {
                **self._stats,
                "total_memories": len(self._memories),
                "compressed_memories": self._compressed_count,
                "full_memories": len(self._memories) - self._compressed_count,
                "long_term_memories": long_term_count,
                "index_keys": len(self._context_index),
                "consolidation_candidates": len(self._consolidation_candidates),
                "state_store": self._state_store.stats(),
                "graph_nodes": graph_node_count,
                "graph_edges": graph_edge_count,
                "graph_enabled": self.config.enable_associative_graph,
                # This process only, NOT restored with the rest of these stats: inserts that left the
                # store over max_nodes (#819).
                "over_capacity_inserts_this_process": self._over_capacity_inserts,
            }

    def check_consistency(self) -> list[str]:
        """Check for consistency issues between memories and indices.

        Returns:
            List of issue descriptions (empty if consistent).
        """
        issues = []

        with self._rwlock.read():
            # Check: All indexed memory IDs exist
            for index_key, memory_ids in self._context_index.items():
                for memory_id in memory_ids:
                    if memory_id not in self._memories:
                        issues.append(f"Orphan index entry: {index_key} -> {memory_id[:8]}")

            # Check: All memories are indexed
            for memory_id in self._memories:
                if memory_id not in self._memory_contexts:
                    issues.append(f"Unindexed memory: {memory_id[:8]}")

            # Check: Reverse index consistency
            for memory_id, index_keys in self._memory_contexts.items():
                for index_key in index_keys:
                    if memory_id not in self._context_index.get(index_key, set()):
                        issues.append(f"Reverse index mismatch: {memory_id[:8]} claims {index_key}")

            # Check: Graph node consistency (nodes should reference existing memories)
            graph_data = self._graph.to_dict()
            for node_id in graph_data.get("nodes", []):
                if node_id not in self._memories:
                    issues.append(f"Orphan graph node: {node_id[:8]} not in memories")

            # Check: Graph edge consistency (edges should reference existing nodes)
            for edge_data in graph_data.get("edges", []):
                source = edge_data.get("source", "")
                target = edge_data.get("target", "")
                if source not in self._memories:
                    issues.append(f"Graph edge source missing: {source[:8]}")
                if target not in self._memories:
                    issues.append(f"Graph edge target missing: {target[:8]}")

        return issues

    def repair_consistency(self) -> int:
        """Repair consistency issues.

        Returns:
            Number of issues repaired.
        """
        with self._rwlock.write():
            repaired = 0

            # Remove orphan index entries
            for index_key in list(self._context_index.keys()):
                original_count = len(self._context_index[index_key])
                valid_ids = {mid for mid in self._context_index[index_key] if mid in self._memories}
                removed = original_count - len(valid_ids)
                if removed > 0:
                    self._context_index[index_key] = valid_ids
                    repaired += removed

                # Remove empty index entries
                if not self._context_index[index_key]:
                    del self._context_index[index_key]

            # Rebuild reverse index
            self._memory_contexts.clear()
            for index_key, memory_ids in self._context_index.items():
                for memory_id in memory_ids:
                    self._memory_contexts[memory_id].add(index_key)

            # Re-index any unindexed memories
            for memory_id, memory in self._memories.items():
                if memory_id not in self._memory_contexts or not self._memory_contexts[memory_id]:
                    self._index_memory(memory_id, memory)
                    repaired += 1

            # Remove orphan graph nodes (nodes whose memories no longer exist)
            graph_data = self._graph.to_dict()
            for node_id in graph_data.get("nodes", []):
                if node_id not in self._memories:
                    self._graph.remove_node(node_id)
                    repaired += 1

            if repaired > 0:
                logger.info("Repaired %d consistency issues", repaired)

            return repaired

    def __len__(self) -> int:
        """Return number of memories."""
        with self._rwlock.read():
            return len(self._memories)

    def change_mark(self) -> tuple[int, int, int]:
        """``(write sections, episode changes, activations)`` so far: it differs from an earlier mark when the store
        changed since (#1438 PR 1a; ``MemoryHub.hippocampus_unsaved``). Every insert, removal, consolidation and load
        takes the write lock; episode events and activations do not, so they are counted beside it. Read inside a read
        section, the first is exact."""
        with self._episode_lock:
            episode_changes = self._episode_changes
        with self._work_lock:
            activations = self._activations_this_process
        return (self._rwlock.writes, episode_changes, activations)

    def memory_ids(self) -> frozenset[str]:
        """Every stored memory id, read in one read section (the loaders' prune pass resolves refs against it)."""
        with self._rwlock.read():
            return frozenset(self._memories)

    def __iter__(self) -> Iterator[EpisodicMemory | CompressedMemory]:
        """Iterate over all memories (both full and compressed)."""
        with self._rwlock.read():
            yield from self._memories.values()

    # ─────────────────────────────────────────────────────────────────────────
    # P3a Stage 1 — Episode binding (public surface)
    # ─────────────────────────────────────────────────────────────────────────

    def observe_episode_event(self, event: CaptureEvent) -> None:
        """Feed an event into the episode boundary detector.

        If no pending episode exists, this opens one. Otherwise the
        detector's rule list decides whether to close the pending
        episode first (which triggers Hebbian updates on the binding
        graph) and open a new one.

        This method is separate from ``capture()`` / ``capture_from_loop``
        to keep P3a Stage 1 fully isolated from the existing memory
        capture path. Production integration (wiring the agent loop to
        call this alongside capture) is a post-Stage-1 task.
        """
        with self._episode_lock:
            self._episode_changes += 1
            if self._pending_episode is None:
                self._pending_episode = self._start_episode(event)
                return

            if self._episode_detector.should_close(self._pending_episode, event):
                self._close_pending_episode_locked()
                self._pending_episode = self._start_episode(event)
                return

            self._apply_event_to_pending(self._pending_episode, event)

    def finalize_pending_episode(self) -> Episode | None:
        """Force-close the current pending episode, if any.

        Used by tests + by end-of-session teardown. Returns the closed
        episode (or ``None`` if there was nothing pending).
        """
        with self._episode_lock:
            if self._pending_episode is None:
                return None
            self._episode_changes += 1
            return self._close_pending_episode_locked()

    def capture_reaction(self, reaction: Any) -> None:
        """Append a Reaction to the current pending episode's reactions list."""
        with self._episode_lock:
            if self._pending_episode is not None:
                self._episode_changes += 1
                self._pending_episode.reactions.append(reaction)

    @overload
    def retrieve_on_cue(
        self,
        cue_node_id: str,
        limit: int = 10,
        *,
        multi_hop: bool = True,
        node_filter: Callable[[str], bool] | None = None,
        include_valence: Literal[False] = False,
        retrieval_context: RetrievalContext | None = None,
    ) -> list[tuple[str, float]]: ...

    @overload
    def retrieve_on_cue(
        self,
        cue_node_id: str,
        limit: int = 10,
        *,
        multi_hop: bool = True,
        node_filter: Callable[[str], bool] | None = None,
        include_valence: Literal[True] = ...,
        retrieval_context: RetrievalContext | None = None,
    ) -> list[tuple[str, float, float]]: ...

    def retrieve_on_cue(
        self,
        cue_node_id: str,
        limit: int = 10,
        *,
        multi_hop: bool = True,
        node_filter: Callable[[str], bool] | None = None,
        include_valence: bool = False,
        retrieval_context: RetrievalContext | None = None,
    ) -> list[tuple[str, float]] | list[tuple[str, float, float]]:
        """Return substrate nodes co-activated with the cue, ranked by binding weight.

        **Two retrieval modes:**

        - ``multi_hop=True`` (default, Stage 2+ primary path) — walks
          the binding graph via
          ``DependencyGraph.spreading_activation`` with decay
          ``self.config.episode.retrieval.decay``, threshold
          ``self.config.episode.retrieval.threshold``, and max depth
          ``self.config.episode.retrieval.max_depth``. Recovers nodes
          reachable through intermediate edges, including transitive
          structure that bag-of-words baselines (e.g., TF-IDF) cannot
          represent. The Hebbian binding mechanism's structural
          advantage over TF-IDF manifests here. Stage 2's
          architectural finding: one-hop Hebbian ≈ TF-IDF on bag-of-
          words; the value lives in multi-hop traversal.
        - ``multi_hop=False`` (explicit opt-in) — one-hop retrieval
          via ``DependencyGraph.get_associated``. Returns direct
          neighbors of the cue sorted by edge weight. Used by Stage 1
          mechanism tests that specifically exercise the one-hop
          semantics. Production callers (P3b / P4 / P5 / P6) should
          leave the default alone.

        **Default flipped from one-hop to multi-hop in Stage 2** per
        the Arch-lens review — the Stage 1 "backward compat" hedge
        protected exactly one test suite while silently degrading every
        future caller that forgets the kwarg. Stage 1 mechanism tests
        explicitly opt into ``multi_hop=False``.

        ``node_filter`` is an optional callable ``(node_id) -> bool``
        applied to every intermediate and destination node visited
        during traversal. Edges through nodes the filter rejects are
        not followed (the multi-hop path drops them before the decay
        step; the one-hop path drops them from the returned list).
        This is the P3b channel-filter / P4 modality-filter seam —
        reserved in Stage 2 so P3b doesn't have to reach into the
        binding graph internals or rebuild this method.

        **Return shape is distinct from ``recall``/``recall_similar``**.
        Those methods return ``list[EpisodicMemory | CompressedMemory]``
        (memory records). This method returns
        ``list[tuple[node_id, weight]]`` where ``node_id`` is a
        SUBSTRATE node identifier (from ``LinguisticEncoder`` + EC),
        NOT a memory record id. The two namespaces never overlap.

        Queries ``self._binding_graph`` ONLY. Does NOT touch
        ``self._graph`` (memory-record associations).
        """
        if multi_hop:
            retrieval_cfg = self.config.episode.retrieval
            if include_valence:
                activations_with_valence = self._binding_graph.spreading_activation(
                    source_ids=[cue_node_id],
                    initial_activation=1.0,
                    decay=retrieval_cfg.decay,
                    threshold=retrieval_cfg.threshold,
                    max_depth=retrieval_cfg.max_depth,
                    node_filter=node_filter,
                    propagate_valence=True,
                )
                ranked_v = sorted(
                    ((node, act, val) for node, (act, val) in activations_with_valence.items() if node != cue_node_id),
                    key=lambda t: t[1],
                    reverse=True,
                )
                return ranked_v[:limit]

            activations = self._binding_graph.spreading_activation(
                source_ids=[cue_node_id],
                initial_activation=1.0,
                decay=retrieval_cfg.decay,
                threshold=retrieval_cfg.threshold,
                max_depth=retrieval_cfg.max_depth,
                node_filter=node_filter,
            )
            # spreading_activation returns dict[str, float] including the
            # cue itself with activation 1.0; filter it out.
            ranked = sorted(
                ((node, score) for node, score in activations.items() if node != cue_node_id),
                key=lambda pair: pair[1],
                reverse=True,
            )
            return ranked[:limit]

        associated = self._binding_graph.get_associated(
            cue_node_id,
            edge_types={EdgeType.ASSOCIATES},
        )
        # get_associated returns list[(neighbor, weight)]; sort + cap
        if node_filter is not None:
            associated = [(n, w) for n, w in associated if node_filter(n)]
        associated.sort(key=lambda pair: pair[1], reverse=True)

        if include_valence:
            result_v: list[tuple[str, float, float]] = []
            for n, w in associated[:limit]:
                edge = self._binding_graph.find_edge(cue_node_id, n, EdgeType.ASSOCIATES)
                val = edge.metadata.get("valence", 0.0) if edge is not None else 0.0
                result_v.append((n, w, val))
            return result_v

        return associated[:limit]

    def retrieve_cross_modal(
        self,
        cue_node_id: str,
        target_modality: SubstrateModality,
        limit: int = 10,
        *,
        multi_hop: bool = True,
    ) -> list[tuple[str, float]]:
        """Cross-modal retrieval — return substrate nodes of
        ``target_modality`` co-activated with the cue.

        Dormant since 2026-10-07: no src/ caller (only the P4 sweep scripts,
        scripts/p4_*.py); the binding graph it walks never grows on the
        production percept path (D6). Resurrection trigger: the grounding
        line's binding stage (``docs/plans/grounding.md``).

        **P4 Stage 1 — the canonical cross-modal retrieval entry point.**
        Mirror P3b's ``episode_membership_filter`` snapshot pattern
        exactly: build a frozenset of node ids matching
        ``target_modality`` under ``self._episode_lock`` at filter
        construction time, release the lock, return a lock-free closure
        that just checks set membership, then delegate to
        ``retrieve_on_cue(cue, limit, multi_hop=multi_hop,
        node_filter=closure)``.

        **Lock-inversion safety.** ``DependencyGraph.spreading_activation``
        invokes the ``node_filter`` callback while holding
        ``binding_graph._lock``. If the closure re-acquired
        ``self._episode_lock`` at call time, a concurrent
        ``observe_episode_event`` (which holds ``_episode_lock`` then
        eventually touches ``binding_graph._lock`` via Hebbian close)
        would deadlock against it. The snapshot pattern kills the
        inversion at the closure-build site: the closure does not
        acquire any lock at call time. This mirrors the P3b regression
        guard, see
        ``tests/substrate/test_p3b_channel_integration.py
        ::TestConcurrency::test_filter_closure_holds_no_lock_after_construction``.

        **Defensive same-modality check.** If the cue's own modality
        (looked up under the same ``_episode_lock`` snapshot) equals
        ``target_modality``, raise ``ValueError`` with the cue id and
        modality. The alternative would be silently returning zero
        matches (since the snapshot excludes the cue's own modality
        bucket) — which would mask the caller bug rather than surface
        it. This is the same "push silent no-op into a TypeError /
        ValueError" rule the executor-bootstrap unification applies.

        **Cue not yet tagged is OK.** A cue whose modality is unknown
        (the cue node id never appeared in any episode close before
        this call, e.g. because the caller is pre-seeding a probe)
        does NOT raise — the snapshot still returns the target-modality
        nodes and retrieve_on_cue traverses normally. Same-modality
        check applies only when the cue IS tagged.

        **Point-in-time read semantics.** The snapshot captures
        ``_node_modality`` at filter-build time under ``_episode_lock``,
        then releases the lock before delegating to
        ``retrieve_on_cue``. A concurrent ``_close_pending_episode_locked``
        running between release and the start of ``spreading_activation``
        may add new edges to the binding graph whose endpoint nodes
        carry modality tags NOT present in the frozenset — those new
        tags are invisible to this call and surface on the NEXT call.
        This mirrors P3b's ``episode_membership_filter`` contract;
        callers that need fresh semantics must re-invoke. Holding
        ``_episode_lock`` for the full ``spreading_activation`` duration
        would prevent the torn read but violates the lock-inversion
        rule the snapshot pattern is designed to kill.

        **Stage 1 limitation: single-hop cross-modal only.** Multi-hop
        paths that transit a same-modality intermediate node
        (``text_cue → text_bridge → vision_target``) are silently
        truncated because ``_modality_filter`` rejects the intermediate
        at traversal time. The Stage 1 mug-test fixture has no such
        chains — cross-modal partners are always direct neighbors in
        one episode — so this limitation does not affect Stage 1 tests.
        Whether Stage 2/3 needs chain traversal is an open design
        question: see
        ``test_p4_cross_modal_mechanism.py::TestStageThreeLimitation``
        for the pin regression guard, and the PR description for the
        Stage 2/3 design-decision note. If chain traversal is needed,
        the fix is at the ``retrieve_on_cue`` layer — split the filter
        into a ``traversal_filter`` (always True) and a
        ``result_filter`` (target-modality only) — NOT a band-aid in
        ``retrieve_cross_modal``.

        **Runtime validation.** ``target_modality`` is a typed Literal
        at the annotation layer but Python does not enforce Literal
        values at runtime. A caller passing a typo (``"vison"``)
        without mypy would produce an empty frozenset and silently
        return ``[]`` — exactly the silent-no-op failure mode the
        Literal was introduced to prevent. The explicit runtime check
        below raises ``ValueError`` loudly on any unknown value,
        mirroring ``load_state``'s validation of the same field.

        Returns the same ``list[tuple[str, float]]`` shape as
        ``retrieve_on_cue``.
        """
        if target_modality not in ("text", "vision"):
            raise ValueError(
                f"retrieve_cross_modal: target_modality must be 'text' or 'vision', got {target_modality!r}"
            )

        with self._episode_lock:
            cue_modality = self._node_modality.get(cue_node_id)
            if cue_modality is not None and cue_modality == target_modality:
                raise ValueError(
                    f"retrieve_cross_modal: cue {cue_node_id!r} is already "
                    f"tagged as modality {cue_modality!r}; cross-modal retrieval "
                    f"requires target_modality to differ from the cue's modality. "
                    f"Use retrieve_on_cue for same-modality retrieval."
                )
            allowed: frozenset[str] = frozenset(
                node_id for node_id, mod in self._node_modality.items() if mod == target_modality
            )

        # Lock-free closure over the frozenset. Captures ``allowed`` and
        # ``cue_node_id`` by value; both are immutable strings/frozensets
        # so there is no race.
        #
        # **Cue exemption is structural to cross-modal semantics, NOT a
        # band-aid.** ``DependencyGraph.spreading_activation`` applies
        # the node_filter to the source node first (bus.py line 1302).
        # For P3b's ``episode_filter(channel="sms")`` this is correct:
        # if the cue is not in any SMS episode, the user's query "find
        # SMS neighbors of this cue" is vacuous. For P4 cross-modal the
        # structural invariant is the OPPOSITE: the cue is in the
        # opposite modality bucket from the target set BY DEFINITION,
        # so without exempting the cue the source-filter check would
        # reject every cross-modal cue and break the mechanism on every
        # call. The cue is still excluded from the returned ranking by
        # ``retrieve_on_cue``'s ``node != cue_node_id`` line, so the
        # exemption only affects traversal seeding, not result
        # composition. Same exemption is applied for the one-hop
        # ``multi_hop=False`` branch — its filter runs on neighbors
        # only, so the exemption is a no-op there.
        def _modality_filter(node_id: str) -> bool:
            return node_id == cue_node_id or node_id in allowed

        return self.retrieve_on_cue(
            cue_node_id,
            limit,
            multi_hop=multi_hop,
            node_filter=_modality_filter,
        )

    def add_boundary_rule(self, rule: BoundaryRule) -> None:
        """Append a boundary rule to the episode detector.

        Public P3b extension seam (Round 2 Arch important #1). P3b
        channel integration will call this to register per-channel
        rules without reaching into ``self._episode_detector``
        directly. The rule is appended to the existing rule list and
        consulted on every subsequent ``observe_episode_event`` call.

        **Boundary rules are NOT persisted** (Round 1 Exec important
        #3 for P3b). After ``Hippocampus.load_state``, the reloaded
        instance's ``_episode_detector`` contains only whatever rules
        the new instance's ``__init__`` registered (the defaults).
        Callers that added P3b channel rules via this method must
        re-add them at construction time on every load.
        """
        self._episode_detector.add_rule(rule)

    def episode_filter(
        self,
        *,
        membership_mode: Literal["any", "exclusive"] = "any",
        **criteria: Any,
    ) -> Callable[[str], bool]:
        """Convenience forwarder for ``EpisodeStore.episode_membership_filter``.

        Builds a ``node_filter`` callable suitable for
        ``Hippocampus.retrieve_on_cue(cue, node_filter=...)`` by
        forwarding ``**criteria`` to the underlying store. The general
        filter lives on ``EpisodeStore`` (Round 1 Arch important #3) —
        that's where the inverted index is. This method exists for
        ergonomics on Hippocampus call sites; it adds no logic of its
        own.

        **Round 2 fold: replaces the earlier
        ``channel_membership_filter(channel, sender)`` per-axis
        alias** (Round 2 Arch important #1). The narrow alias would
        have forced P4 cross-modal to add ``modality_membership_filter``,
        P5 to add ``stress_membership_filter``, and so on — N
        per-axis aliases each requiring sync with the underlying
        signature. The general ``**criteria`` form takes any
        combination of ``Episode`` field matchers and inherits future
        axes for free.

        Examples::

            # P3b: SMS channel only
            h.episode_filter(channel="sms")

            # P3b: SMS + alice as sender (sender_ids is a tuple — pass
            # the single string to match via membership)
            h.episode_filter(channel="sms", sender_ids="alice")

            # P4 will use: vision modality only
            h.episode_filter(modality="vision")

            # Combinations
            h.episode_filter(channel="sms", thread_id="t_123")

        ``membership_mode``:
        - ``"any"`` (default, Stage 1): node retained if it appears
          in ≥1 matching episode.
        - ``"exclusive"`` (committed parameter shape, primary
          consumer is P4 cross-modal): node retained ONLY if every
          episode containing it matches all criteria.

        Unknown criterion keys raise ``ValueError`` at filter build
        time (Round 2 cross-confirmed critical). Collection-typed
        criterion VALUES raise ``TypeError`` (subset semantics are
        deferred to a future plan).
        """
        return self._episode_store.episode_membership_filter(
            membership_mode=membership_mode,
            **criteria,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # P3a Stage 1 — Episode binding (private helpers)
    # ─────────────────────────────────────────────────────────────────────────

    def _start_episode(self, event: CaptureEvent) -> PendingEpisodeState:
        """Open a fresh pending episode seeded by ``event``. Caller must
        hold ``self._episode_lock``.

        Constructs a bare pending state fixed by the episode-open event
        (``id``, ``start_tick``, ``channel``, ``scn_tag``) and then
        delegates the per-event merge (``last_tick``, ``sender_ids``,
        ``thread_id``, ``activated_nodes``, future P4 modality buffer)
        to ``_apply_event_to_pending`` so there is exactly one site
        where event fields fold into a pending episode. This is the
        structural enforcement seam for P4: any new per-event field
        added to ``CaptureEvent`` is folded into pending state in one
        place, not at every caller.
        """
        self._next_episode_ordinal += 1
        pending = PendingEpisodeState(
            id=f"ep_{self._next_episode_ordinal}",
            start_tick=event.tick,
            last_tick=event.tick,
            channel=event.channel,
            sender_ids=set(),
            thread_id=None,
            activated_nodes=[],
            reward_events=[],
            scn_tag=event.scn_tag,
        )
        self._apply_event_to_pending(pending, event)
        return pending

    def _apply_event_to_pending(self, pending: PendingEpisodeState, event: CaptureEvent) -> None:
        """Fold a single event's per-event fields into an existing
        pending episode. Caller must hold ``self._episode_lock``.

        This is the SINGLE site where ``CaptureEvent`` fields get
        merged into ``PendingEpisodeState``. Both ``_start_episode``
        (post-construction) and ``observe_episode_event``'s extend
        branch route through here. Adding a new per-event field (P4
        ``modality``, future per-event signals) is one edit, not N.

        Touches ``last_tick``, ``sender_ids``, ``thread_id``, and
        ``activated_nodes``. Does NOT touch ``id``, ``start_tick``,
        ``channel``, ``scn_tag``, or ``reward_events``: those are
        either episode-open invariants (set once by ``_start_episode``,
        protected from change by the boundary detector closing the
        episode if they would shift) or fed in via a separate path
        (reward events are appended by reward-recording code, not by
        capture events).
        """
        pending.last_tick = event.tick
        if event.sender_id is not None:
            pending.sender_ids.add(event.sender_id)
        if event.thread_id is not None and pending.thread_id is None:
            pending.thread_id = event.thread_id
        for node_id in event.activated_nodes:
            pending.activated_nodes.append(node_id)
            if event.modality is not None:
                # P4 Stage 1 — modality coupling is structural: the
                # same loop that adds a node to activated_nodes also
                # records its modality in the per-node buffer.
                # _close_pending_episode_locked drains the buffer into
                # Hippocampus._node_modality before Hebbian close.
                pending.node_modality_buffer[node_id] = event.modality
        # Concept decomposition Stage 2 — accumulate relation metadata.
        # First-write wins: if a later event provides a different relation
        # for the same pair, the first one is kept.
        if event.node_relations is not None:
            for pair, relation in event.node_relations.items():
                if pair not in pending.node_relations:
                    pending.node_relations[pair] = relation
        # v1_refinement P2 — fold the event's text embedding into the
        # pending episode's running-mean centroid. ``update_centroid``
        # tolerates None embeddings as no-ops, preserving the
        # backwards-compat contract for callers that don't yet supply an
        # embedding (the rule then never fires).
        pending.update_centroid(event.embedding)

    def _close_pending_episode_locked(self) -> Episode:
        """Finalize ``self._pending_episode``, add it to the store, and
        apply Hebbian updates to the binding graph. Caller must hold
        ``self._episode_lock``.

        **P4 Stage 1 — modality drain happens LAST.** After
        ``_episode_store.add`` and ``apply_hebbian_on_close`` both
        succeed, drain the pending state's ``node_modality_buffer``
        into ``self._node_modality``. Drain-last is intentional per the
        Round 2 pre-merge Executor-lens review: the drain is a pure
        dict update (essentially infallible), so placing it last
        means if either of the two earlier mutations raises, neither
        the episode store nor the binding graph ends up with new
        entries and the sidecar likewise stays consistent. The
        symmetric "drain-first" choice introduced a window where the
        sidecar could hold entries for nodes that never landed in the
        binding graph; flipping the order closes that window without
        introducing a new one.
        """
        assert self._pending_episode is not None, "caller must check before closing"
        pending = self._pending_episode
        episode = pending.finalize()
        self._pending_episode = None

        # Add to store first (so the store has the episode before Hebbian
        # edges reference its nodes). EpisodeStore takes its own lock;
        # since we already hold self._episode_lock, the ordering is
        # deterministic: episode_lock → episode_store._lock →
        # binding_graph._lock.
        #
        # **Lock-inversion safety (P3b Round 2 self-found critical):**
        # this ordering would deadlock against any caller that holds
        # binding_graph._lock and then tries to acquire
        # episode_store._lock. The most natural such caller is a
        # node_filter callback passed to retrieve_on_cue —
        # spreading_activation holds binding_graph._lock for the entire
        # BFS and invokes node_filter while the lock is held. P3b's
        # EpisodeStore.episode_membership_filter would have hit this
        # exact inversion if it had been a lazy lookup. The fix lives
        # on the FILTER side: episode_membership_filter snapshots the
        # allowed-node set under episode_store._lock once at filter
        # construction and returns a lock-free closure. Any future
        # node_filter implementation that re-acquires
        # episode_store._lock at call time MUST adopt the same
        # snapshot pattern, OR this code MUST be reordered to acquire
        # binding_graph._lock first. See
        # tests/substrate/test_p3b_channel_integration.py
        # ::TestConcurrency::test_filter_closure_holds_no_lock_after_construction.
        self._episode_store.add(episode)

        # Hebbian updates on the binding graph
        hebbian_cfg = self.config.episode.hebbian
        apply_hebbian_on_close(
            self._binding_graph,
            episode,
            hebbian_init=hebbian_cfg.init,
            hebbian_delta=hebbian_cfg.delta,
            hebbian_max=hebbian_cfg.max_weight,
            valence_decay=hebbian_cfg.valence_decay,
            node_relations=pending.node_relations or None,
        )

        # P4 Stage 1 — drain the per-node modality buffer into the
        # sidecar AFTER episode_store.add and apply_hebbian_on_close
        # both succeed. Drain-last is intentional (Round 2 Exec-lens
        # fold): the drain is a pure dict update, so placing it last
        # means a partial failure in either earlier step leaves all
        # three pieces of episode-binding state consistent (nothing
        # added to store, nothing added to binding graph, nothing
        # added to sidecar). Last-write-wins on duplicate keys within
        # one pending episode's buffer — the degenerate "same node id,
        # two different modalities in one episode" case is covered by
        # the last-write-wins regression guard in
        # test_p4_cross_modal_mechanism.py.
        for node_id, modality in pending.node_modality_buffer.items():
            self._node_modality[node_id] = modality

        # Log episode close for display/JSONL (Track 5: bio observability)
        try:
            from maxim.simulation.sim_logger import sim_hippocampus_episode

            sim_hippocampus_episode(
                "close",
                episode_id=episode.id,
                node_count=len(episode.activated_nodes),
                valence=episode.valence,
            )
        except Exception:
            log_swallowed_exception()

        return episode

    # ─────────────────────────────────────────────────────────────────────────
    # Internal Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _index_memory(self, memory_id: str, memory: EpisodicMemory) -> None:
        """Build hash index entries for a memory (lock must be held)."""
        index_entries: list[str] = []

        # Index by goal
        if memory.context.active_goal:
            index_entries.append(f"goal:{memory.context.active_goal}")

        # Index by tool
        if memory.action.tool_name:
            index_entries.append(f"tool:{memory.action.tool_name}")

        # Index by success/failure
        index_entries.append(f"success:{memory.outcome.success}")

        # Index by mode
        if memory.context.active_mode:
            index_entries.append(f"mode:{memory.context.active_mode}")

        # Index by detected objects
        for obj in memory.perception.detected_objects:
            index_entries.append(f"object:{obj}")

        # Index by detected people
        for person in memory.perception.detected_people:
            index_entries.append(f"person:{person}")

        # Add all entries to indices
        for index_key in index_entries:
            self._context_index[index_key].add(memory_id)
            self._memory_contexts[memory_id].add(index_key)

    def _make_index_key(self, key: str, value: Any) -> str:
        """Create an index key from a key-value pair."""
        return f"{key}:{value}"

    def _remove_memory(self, memory_id: str) -> None:
        """Remove a memory and clean up all references (lock must be held).

        This method handles:
        1. Context index cleanup
        2. Associative graph edge cleanup
        3. Subsystem notification via callbacks
        """
        # Clean up context index
        for index_key in self._memory_contexts.get(memory_id, set()):
            self._context_index[index_key].discard(memory_id)
            if not self._context_index[index_key]:
                del self._context_index[index_key]

        self._memory_contexts.pop(memory_id, None)

        # Clean up associative graph node and its edges
        if self._graph.get_node(memory_id) is not None:
            self._graph.remove_node(memory_id)

        # Notify subsystems of deletion
        for callback in self._on_memory_deleted:
            try:
                callback(memory_id)
            except Exception as e:
                logger.warning("Memory deletion callback failed: %s", e)

        self._memories.pop(memory_id, None)

    def _note_over_capacity(self) -> None:
        """An insert will leave the store over its cap (#819): nothing was evictable, or it was already
        over. Count it, and warn at the first overage and each time the overage doubles (reset once the
        store is back under the cap). Must be called with the write lock held."""
        self._over_capacity_inserts += 1
        overage = len(self._memories) + 1 - self.config.max_nodes  # after the pending insert
        if overage >= self._over_capacity_next_warning:
            self._over_capacity_next_warning = overage * 2
            logger.warning(
                "Hippocampus over capacity: %d memories against max_nodes=%d. Store-time eviction never removes a "
                "long-term memory, so nothing more could be evicted (#819). Raise max_nodes or let sleep() "
                "consolidate; the byte budget is memory-strength Phase 4.",
                len(self._memories) + 1,
                self.config.max_nodes,
            )

    def _evict_one(self) -> bool:
        """Evict the lowest-scored memory to make room; return whether one was evicted.

        Reuses _get_memory_strategy() for consistent scoring between
        store-time eviction and sleep consolidation. Never evicts
        long-term memories at store time. Must be called with write lock held.
        """
        import heapq

        from maxim.memory.types import CompressedMemory

        strategy = self._get_memory_strategy()

        now = time.time()
        scored: list[tuple[float, str]] = []

        for memory_id, record in self._memories.items():
            if record.long_term:
                continue
            edge_count = (
                record.edge_count
                if isinstance(record, CompressedMemory)
                else len(self._graph.get_associated(memory_id))
            )
            score = strategy.score_for_retention(record, now, edge_count)
            heapq.heappush(scored, (score, memory_id))

        if scored:
            _, evict_id = heapq.heappop(scored)
            self._remove_memory(evict_id)
            logger.debug("Evicted memory %s at capacity", evict_id[:8])
            return True
        return False

    def register_deletion_callback(self, callback: Callable[[str], None]) -> None:
        """Register a callback to be notified when memories are deleted.

        Subsystems like SCN, NAc, and EC can register to clean up their
        own indices when memories are removed.

        Args:
            callback: Function that takes memory_id and handles cleanup.
        """
        self._on_memory_deleted.append(callback)

    def register_capture_callback(
        self,
        callback: Callable[[str, "EpisodicMemory"], None],
    ) -> None:
        """Register a callback to be notified when memories are captured.

        Subsystems like EC can register to schedule async semantic embedding
        when new memories are captured.

        Args:
            callback: Function that takes (memory_id, memory) and handles processing.
        """
        self._on_memory_captured.append(callback)

    def register_compression_callback(
        self,
        callback: Callable[[str], None],
    ) -> None:
        """Register a callback to be notified when memories are compressed.

        Subsystems like ConceptExtractor can register to clean up references
        when a full EpisodicMemory is replaced with CompressedMemory.

        Args:
            callback: Function that takes memory_id and handles cleanup.
        """
        self._on_memory_compressed.append(callback)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3: Sleep Consolidation
    # ─────────────────────────────────────────────────────────────────────────

    def _get_memory_strategy(self) -> "MemoryStrategy":
        """Get the configured memory strategy.

        If SCN is connected, wraps the base strategy with TemporalAwareStrategy
        for temporal-context-aware memory consolidation.
        """
        from maxim.memory.strategies import TemporalAwareStrategy

        base_strategy = self._build_base_strategy()

        # Wrap with TemporalAwareStrategy if SCN is connected
        if self._scn is not None:
            strategy = TemporalAwareStrategy(
                scn=self._scn,
                base_strategy=base_strategy,
            )
            # Pre-compute bin populations for efficient lookups
            strategy.prepare()
            return strategy

        return base_strategy

    def activation_strategy(self) -> "MemoryStrategy":
        """The model that sees this store's activation EVENTS (memory-strength Phase 2c-3).

        The BASE model, not the SCN-wrapped one: retrieval strengthening belongs to the retention
        model, while the temporal wrapper only boosts scores -- and ``TemporalAwareStrategy.prepare``
        snapshots every SCN bin population, which would be real work on a path that runs at every
        memory use. Built per call rather than cached, so a test or an operator that changes
        ``config.memory_strategy`` is never served a stale model.
        """
        return self._build_base_strategy()

    @property
    def requires_experience_clock(self) -> bool:
        """Whether this store's retention model reads :attr:`experience_clock`.

        The CAPABILITY ``MemoryHub`` gates its stalled-clock assert on. Deliberately not a
        comparison against the name ``"strength"``: that would be a second source of truth, and a
        third-party strategy running on experience time could never satisfy it.
        """
        return self._build_base_strategy().requires_experience_clock

    def _build_base_strategy(self) -> "MemoryStrategy":
        """The configured retention model, with no SCN wrapper and no side effects."""
        from maxim.memory.strategies import (
            AccessBasedStrategy,
            CompositeStrategy,
            ImportanceBasedStrategy,
            StrengthStrategy,
        )

        strategy_name = self.config.memory_strategy

        # Build base strategy
        if strategy_name == "access_based":
            base_strategy = AccessBasedStrategy(
                max_age_without_access=self.config.max_age_without_access,
                compression_age=self.config.compression_age,
            )
        elif strategy_name == "importance_based":
            base_strategy = ImportanceBasedStrategy(
                compression_age=self.config.compression_age,
            )
        elif strategy_name == "composite":
            base_strategy = CompositeStrategy(
                [
                    (
                        AccessBasedStrategy(
                            max_age_without_access=self.config.max_age_without_access,
                            compression_age=self.config.compression_age,
                        ),
                        0.6,
                    ),
                    (
                        ImportanceBasedStrategy(
                            compression_age=self.config.compression_age,
                        ),
                        0.4,
                    ),
                ]
            )
        elif strategy_name == "strength":
            # The clock is this store's own, passed by reference: ``load`` restores it IN PLACE, so
            # a strategy built before a load still reads the restored time.
            base_strategy = StrengthStrategy(self.experience_clock, s_base=self.config.strength_s_base)
        else:
            # No silent fallback: a typo ("strenght") used to quietly run access_based, which is
            # exactly the hole the memory-strength plan's config contract closes. A MISSING value
            # still falls back — that is the dataclass default, not this branch.
            raise ValueError(
                f"unknown memory strategy {strategy_name!r}; expected one of "
                "'access_based', 'importance_based', 'composite', 'strength'"
            )

        return base_strategy

    def touch(self, memory_id: str) -> None:
        """Update the accessed_at timestamp for a memory.

        Called automatically when a memory is retrieved via get() or recall().
        Can also be called manually to mark a memory as "used".
        """
        with self._rwlock.write():
            self._touch_internal(memory_id)

    def _touch_internal(self, memory_id: str) -> None:
        """Internal touch (lock must be held)."""
        if memory_id in self._memories:
            record = self._memories[memory_id]
            record.accessed_at = time.time()
            record.access_count += 1

    # ─────────────────────────────────────────────────────────────────────────
    # Temporal Clustering (SCN-integrated consolidation)
    # ─────────────────────────────────────────────────────────────────────────
