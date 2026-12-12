"""ATL (Anterior Temporal Lobe) — Semantic concept memory layer.

Implements MemoryLayer ABC for semantic knowledge: facts, concepts,
entities, and their typed relationships.  Structurally mirrors
Hippocampus but stores SemanticMemory instead of EpisodicMemory.

Brain mapping: In the brain the ATL is a cross-modal semantic hub that
integrates multimodal information into unified semantic representations.
It captures *what things mean* rather than *what happened* (episodic) or
*how to compute* (angular gyrus).  **Here it is not cross-modal:** concepts
are keyed by name, substrate concepts are per-modality, and no edge links a
text node to a sensor-cluster concept (``Hippocampus.retrieve_cross_modal``
has no ``src/`` caller; the binding graph is inert, bugs ledger D6).
Planned: the 1.4 grounding line (``docs/plans/grounding.md``).

Concepts are promoted from episodes (via NAc reward signals and
StatisticianAgent pattern confirmation) or ingested directly (RAG).

Bio-mapping: FUNCTIONAL. Shares the anterior-temporal role as a semantic hub
(what things mean, promoted from episodic evidence). The algorithm is a typed
concept store with reinforcement counters; it does NOT implement hub-and-spoke
degradation dynamics or semantic dementia's graded loss patterns.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Iterator
from uuid import uuid4

if TYPE_CHECKING:
    from maxim.models.bio_context import SemanticContext

from maxim.agents.bus import DependencyGraph
from maxim.memory.layer import MemoryLayer
from maxim.memory.rwlock import RWLock
from maxim.memory.semantic_types import (
    CompressedSemantic,
    Concept,
    ConceptProvenance,
    RelationshipRegistry,
    SemanticMemory,
    SemanticRelationship,
)
from maxim.memory.semantics import Semantics
from maxim.memory.store import StoreFileOwnership, is_unreadable_store_error
from maxim.utils.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)

# One line per process when `memory.strategy=strength` reaches the ATL, which keeps access-based
# scoring by design (plan decision 5). Module-level so a per-consolidation rebuild cannot repeat it.
_WARNED_STRENGTH_ON_ATL = False


@dataclass
class ATLConfig:
    """Configuration for the ATL semantic memory layer."""

    max_concepts: int = 10_000
    persistence_path: str | None = None
    indexed_keys: frozenset[str] = frozenset({"name", "category"})
    retention_threshold: float = 0.2  # Lower than hippocampus — concepts more stable
    compression_threshold: float = 0.4
    max_age_without_access: float = 30 * 86400  # 30 days (slower decay)
    # Which retention model this store uses; resolved once by the runtime (memory-strength Phase
    # 2c) and passed in, since memory/ may not read runtime config. Concepts previously hard-coded
    # access-based scoring, so the default keeps that byte-identical.
    memory_strategy: str = "access_based"
    name_similarity_threshold: float = 0.8  # For deduplication


class ATL(StoreFileOwnership, MemoryLayer):
    """Anterior Temporal Lobe — Semantic concept memory.

    MemoryLayer protocol (store/get/recall/consolidate/save/load)
    plus semantic-specific methods (define_relationship, find_or_create).

    Thread-safe via RWLock. Paths expand ``~`` (#950), and a save never replaces an existing file
    this instance did not read (``StoreFileOwnership``, #939).
    """

    _store_name = "atl"

    # P3.5 Stage 1 — BioSystemSnapshot Protocol envelope version.
    # Payload-layer legacy version string "1.0" is tombstoned; all future
    # migrations land at the envelope layer. See memory/snapshot.py docstring.
    schema_version: ClassVar[int] = 1

    def __init__(self, config: ATLConfig | None = None) -> None:
        self.config = config or ATLConfig()

        # Primary storage: concept_id -> SemanticMemory | CompressedSemantic
        self._concepts: dict[str, SemanticMemory | CompressedSemantic] = {}

        # Hash index: context_key -> set of concept_ids
        self._context_index: dict[str, set[str]] = defaultdict(set)
        self._concept_contexts: dict[str, set[str]] = defaultdict(set)

        # Relationship graph + typed semantics manager
        self._graph: DependencyGraph[str] = DependencyGraph()
        self._semantics = Semantics(self._graph)

        # Thread safety
        self._rwlock = RWLock()

        # Callbacks
        self._on_concept_captured: list[Callable[[str, SemanticMemory], None]] = []
        self._on_concept_deleted: list[Callable[[str], None]] = []

        # Optional SCN reference for temporal-aware strategies
        self._scn: Any = None

        # Substrate modality index (P1): modality → set of concept_ids
        self._modality_index: dict[str, set[str]] = defaultdict(set)

        # Stats
        self._stats: dict[str, int] = {"concepts_stored": 0, "queries": 0}
        # Guards every read and write of ``_stats`` (#1217): ``recall`` counts under the SHARED read lock, so the
        # RWLock alone cannot serialize two recalls' increments or a copy against them. A leaf lock: nothing is
        # called while holding it.
        self._stats_lock = threading.Lock()
        self._compressed_count: int = 0

    # ------------------------------------------------------------------
    # SCN Integration
    # ------------------------------------------------------------------

    def connect_scn(self, scn: Any) -> None:
        """Connect SCN for temporal-aware eviction and consolidation.

        When connected, ATL will use TemporalAwareStrategy for smarter
        concept retention — rhythmically relevant concepts survive even
        if they haven't been accessed recently.
        """
        self._scn = scn
        logger.info("Connected SCN to ATL (temporal-aware consolidation enabled)")

    @property
    def scn(self) -> Any:
        """Get the connected SCN, if any."""
        return self._scn

    # ------------------------------------------------------------------
    # MemoryLayer Protocol
    # ------------------------------------------------------------------

    @property
    def layer_name(self) -> str:
        return "atl"

    @property
    def graph(self) -> DependencyGraph:
        return self._graph

    def store(self, record: SemanticMemory, **kwargs: Any) -> str:
        """Store a semantic concept. Returns its ID."""
        with self._rwlock.write():
            self._store_locked(record)
        self._fire_captured(record)  # outside the lock
        return record.id

    def _store_locked(self, record: SemanticMemory) -> None:
        """``store``'s write section, for a caller already holding the write lock (the RWLock is not re-entrant)."""
        # Capacity check — evict before insert
        if len(self._concepts) >= self.config.max_concepts:
            self._evict_one()

        self._concepts[record.id] = record

        # Build index entries
        self._index_concept(record.id, record)

        # Add graph node (lock order: this RWLock -> the graph's leaf lock)
        self._graph.add_node(record.id, record.id)

        with self._stats_lock:
            self._stats["concepts_stored"] += 1

    def _fire_captured(self, record: SemanticMemory) -> None:
        """Run the capture callbacks, never under the write lock."""
        for cb in self._on_concept_captured:
            try:
                cb(record.id, record)
            except Exception as e:
                logger.warning("ATL capture callback failed: %s", e)

    def get(self, record_id: str) -> SemanticMemory | CompressedSemantic | None:
        """Retrieve a concept by ID. Updates access tracking."""
        with self._rwlock.read():
            concept = self._concepts.get(record_id)
            if concept is not None:
                concept.touch()
            return concept

    def remove(self, record_id: str) -> None:
        """Remove a concept and clean up references."""
        with self._rwlock.write():
            if record_id not in self._concepts:
                return

            # Clean up context index
            for key in self._concept_contexts.get(record_id, set()):
                self._context_index[key].discard(record_id)
                if not self._context_index[key]:
                    del self._context_index[key]
            self._concept_contexts.pop(record_id, None)

            # Clean up modality index
            for mod_set in self._modality_index.values():
                mod_set.discard(record_id)

            # Clean up graph
            if self._graph.get_node(record_id) is not None:
                self._graph.remove_node(record_id)

            mem = self._concepts.pop(record_id, None)
            if isinstance(mem, CompressedSemantic):
                self._compressed_count -= 1

        # Fire callbacks outside lock
        for cb in self._on_concept_deleted:
            try:
                cb(record_id)
            except Exception as e:
                logger.warning("ATL deletion callback failed: %s", e)

    def add_memory_ref(self, concept_id: str, layer: str, memory_id: str) -> bool:
        """Record that ``memory_id`` (in ``layer``) references the concept, under the WRITE lock (#1438).

        Every ``Concept.add_ref`` goes through here (``ConceptExtractor``, ``ConceptGrounder``): ``add_ref`` can
        create a layer key in ``memory_refs`` and evict an old ref, which tore a concurrent ``dump``/``save``
        iterating the same dicts. Returns False when the concept is gone or compressed (it holds no refs). Lock
        order: callers hold no Hippocampus or ATL lock; nothing is called while holding it (``add_ref``'s
        ``touch`` is the record's own leaf lock, not an activation).
        """
        with self._rwlock.write():
            concept = self._concepts.get(concept_id)
            if not isinstance(concept, Concept):
                return False
            concept.add_ref(layer, memory_id)
            return True

    def reinforce_concept(self, concept_id: str, episode_id: str) -> bool:
        """``SemanticMemory.reinforce`` under the WRITE lock (#1438): it appends to ``source_episode_ids``, which
        ``dump`` serializes. Returns False when the concept is gone or compressed (no ``reinforce``)."""
        with self._rwlock.write():
            concept = self._concepts.get(concept_id)
            if not isinstance(concept, SemanticMemory):
                return False
            concept.reinforce(episode_id)
            return True

    def remove_memory_refs(self, layer: str, memory_id: str, concept_ids: Iterable[str]) -> int:
        """Drop ``memory_id`` from the ``layer`` refs of the given concepts, under the WRITE lock; return how many.

        The deletion path's ref removal (``ConceptExtractor._remove_refs_for``, #1438): a Hippocampus deletion
        callback that edited ``Concept.memory_refs`` outside this lock tore a concurrent ``dump``/``save``. Lock
        order: Hippocampus RWLock (write, the deletion callback) -> this RWLock. Nothing is called while holding it,
        and it does not ``touch`` the concepts: deletion bookkeeping is not a use.
        """
        removed = 0
        with self._rwlock.write():
            for cid in concept_ids:
                concept = self._concepts.get(cid)
                if isinstance(concept, Concept):
                    refs = concept.memory_refs.get(layer)
                    if refs is not None and memory_id in refs:
                        del refs[memory_id]
                        removed += 1
        return removed

    def prune_refs(self, layer: str, valid_ids: Collection[str]) -> int:
        """Drop every ``layer`` ref to a record not in ``valid_ids``, under the WRITE lock; return how many.

        The loaders' post-load pass (``MemoryHub._prune_dangling_refs``, #1438) calls it once every store has loaded,
        so a concept does not keep pointing at a memory the other store no longer holds. Removes
        ``Concept.memory_refs[layer]`` entries and, for ``layer == "hippocampus"``, ``SemanticMemory.source_episode_ids``
        entries; the count is the total of both. Compressed concepts hold neither and are left alone. In memory
        only, nothing touched or activated: the caller saves.
        """
        valid = valid_ids if isinstance(valid_ids, (set, frozenset, dict)) else set(valid_ids)
        removed = 0
        with self._rwlock.write():
            for concept in self._concepts.values():
                if isinstance(concept, Concept):
                    refs = concept.memory_refs.get(layer)
                    if refs:
                        stale = [mid for mid in refs if mid not in valid]
                        for mid in stale:
                            del refs[mid]
                        removed += len(stale)
                if layer == "hippocampus" and isinstance(concept, SemanticMemory) and concept.source_episode_ids:
                    kept = [eid for eid in concept.source_episode_ids if eid in valid]
                    removed += len(concept.source_episode_ids) - len(kept)
                    concept.source_episode_ids[:] = kept
        if removed:
            logger.debug("ATL: pruned %d %s ref(s) to records that no longer exist", removed, layer)
        return removed

    def recall_by_ids(
        self,
        record_ids: list[str],
    ) -> list[SemanticMemory | CompressedSemantic]:
        """Bulk-load concepts by ID. Skips missing IDs.

        Single lock acquisition — more efficient than iterating get().
        Does NOT update access tracking.
        """
        with self._rwlock.read():
            results = []
            for rid in record_ids:
                concept = self._concepts.get(rid)
                if concept is not None:
                    results.append(concept)
            return results

    def recall(
        self,
        limit: int = 10,
        *,
        semantic_context: "SemanticContext | None" = None,
        **filters: Any,
    ) -> list[SemanticMemory | CompressedSemantic]:
        """Query concepts with optional filters.

        Supported filters: name, name_token, category, min_confidence,
        property_key, property_value, include_compressed,
        substrate_modality. ``name_token`` is one content word, keyed by
        ``memory/text.py::key_tokens`` (substrate concepts are not
        indexed by it).
        """
        with self._stats_lock:
            self._stats["queries"] = self._stats.get("queries", 0) + 1
        with self._rwlock.read():
            return self._recall_locked(limit, **filters)

    def _recall_locked(self, limit: int = 10, **filters: Any) -> list[SemanticMemory | CompressedSemantic]:
        """``recall``'s body, for a caller already holding the lock (read or write); counts no query."""
        name = filters.get("name")
        name_token = filters.get("name_token")
        category = filters.get("category")
        min_confidence = filters.get("min_confidence")
        prop_key = filters.get("property_key")
        prop_value = filters.get("property_value")
        include_compressed = filters.get("include_compressed", True)
        substrate_modality = filters.get("substrate_modality")

        # Use index if we have a specific filter
        if name is not None:
            candidate_ids = self._context_index.get(f"name:{name}", set())
        elif name_token is not None:
            candidate_ids = self._context_index.get(f"name_token:{name_token}", set())
        elif category is not None:
            candidate_ids = self._context_index.get(f"category:{category}", set())
        elif substrate_modality is not None:
            candidate_ids = self._modality_index.get(substrate_modality, set())
        else:
            candidate_ids = set(self._concepts.keys())

        results: list[SemanticMemory | CompressedSemantic] = []
        for cid in candidate_ids:
            concept = self._concepts.get(cid)
            if concept is None:
                continue

            if not include_compressed and isinstance(concept, CompressedSemantic):
                continue

            # Apply filters
            if name is not None and concept.name != name:
                continue
            if category is not None and concept.category != category:
                continue
            if min_confidence is not None and concept.confidence < min_confidence:
                continue
            if (
                substrate_modality is not None
                and isinstance(concept, SemanticMemory)
                and concept.substrate_modality != substrate_modality
            ):
                continue
            if prop_key is not None and isinstance(concept, SemanticMemory):
                if prop_value is not None:
                    if concept.properties.get(prop_key) != prop_value:
                        continue
                elif prop_key not in concept.properties:
                    continue

            results.append(concept)

        # Sort by access time (most recent first) and limit
        results.sort(key=lambda c: c.accessed_at, reverse=True)
        return results[:limit]

    def recall_associated(
        self,
        seed_ids: list[str],
        limit: int = 10,
        **kwargs: Any,
    ) -> list[tuple[SemanticMemory | CompressedSemantic, float]]:
        """Spreading activation from seed concepts."""
        decay = kwargs.get("decay", 0.5)
        max_depth = kwargs.get("max_depth", 3)

        with self._rwlock.read():
            activated = self._graph.spreading_activation(
                seed_ids,
                decay=decay,
                max_depth=max_depth,
            )

            results: list[tuple[SemanticMemory | CompressedSemantic, float]] = []
            for cid, score in activated.items():
                if cid in seed_ids:
                    continue
                concept = self._concepts.get(cid)
                if concept is not None:
                    concept.touch()
                    results.append((concept, score))

            results.sort(key=lambda x: x[1], reverse=True)
            return results[:limit]

    def dump(self) -> dict[str, Any]:
        """Return ATL state as a JSON-serializable dict.

        P3.5 Stage 1 — BioSystemSnapshot Protocol conformance. Acquires the
        same read lock the pre-refactor save() body held, so concurrent
        concept inserts cannot race the dict build.
        """
        with self._rwlock.read():
            return {
                "version": "1.0",  # legacy payload string — tombstoned, do not bump
                "concepts": {cid: c.to_dict() for cid, c in self._concepts.items()},
                "graph": self._graph.to_dict(),
                "registry": self._semantics.registry.to_dict(),
                "stats": self._stats_copy(),
                "compressed_count": self._compressed_count,
            }

    def load_state(self, state: dict[str, Any]) -> None:
        """Mutate self in place from a state dict.

        P3.5 Stage 1 — BioSystemSnapshot Protocol conformance. Does NOT
        construct a new ATL; this preserves runtime wires (config,
        self._semantics callbacks, self._concept_deletion_callback, etc.).
        """
        with self._rwlock.write():
            self._concepts.clear()
            self._context_index.clear()
            self._concept_contexts.clear()
            self._modality_index.clear()
            self._compressed_count = 0

            for cid, c_data in state.get("concepts", {}).items():
                if c_data.get("_compressed"):
                    concept = CompressedSemantic.from_dict(c_data)
                    self._compressed_count += 1
                elif c_data.get("_concept"):
                    concept = Concept.from_dict(c_data)
                else:
                    concept = SemanticMemory.from_dict(c_data)

                self._concepts[cid] = concept
                self._index_concept(cid, concept)

            # Restore graph
            graph_data = state.get("graph")
            if graph_data:
                self._graph = DependencyGraph.from_dict(graph_data)
                self._semantics = Semantics(self._graph)

            # Restore registry
            reg_data = state.get("registry")
            if reg_data:
                self._semantics._registry = RelationshipRegistry.from_dict(reg_data)

            with self._stats_lock:
                # A copy over the defaults: a caller never holds the live dict, and a missing key cannot raise (#1217).
                self._stats = {"concepts_stored": 0, "queries": 0, **(state.get("stats") or {})}
            self._compressed_count = state.get("compressed_count", self._compressed_count)

    def save(self, path: str | None = None, *, overwrite: bool = False) -> None:
        """Persist ATL state to JSON (no-op when no path is given or configured).

        ``overwrite`` replaces an existing file this instance never read; without it such a save
        raises ``StoreOverwriteRefused`` (#939).
        """
        if not (path or self.config.persistence_path):
            return
        path = self._default_store_path(path)
        self._check_store_write(path, overwrite=overwrite)

        from maxim.utils.format_version import with_format_version

        atomic_write_json(path, with_format_version(self.dump()), default=None)
        self._claim_store_file(path)
        logger.debug("ATL saved to %s (%d concepts)", path, len(self._concepts))

    def load(self, path: str | None = None, *, missing_ok: bool = False) -> None:
        """Restore ATL state from JSON (no-op when no path is given or configured).

        A missing file raises ``FileNotFoundError`` unless ``missing_ok`` (load-if-present).
        """
        if not (path or self.config.persistence_path):
            return
        path = self._default_store_path(path)
        if not os.path.exists(path):
            if missing_ok:
                return
            raise FileNotFoundError(f"ATL file not found: {path}")

        with open(path) as f:
            state = json.load(f)

        from maxim.utils.format_version import check_format_version

        check_format_version(state, "atl", log=logger)
        self.load_state(state)
        self._claim_store_file(path)

        logger.debug("ATL loaded from %s (%d concepts)", path, len(self._concepts))

    def load_safe(self, path: str | None = None) -> tuple[bool, str | None]:
        """Load with recovery on failure. Returns (success, error_message).

        A corrupt file is copied to ``<name>.corrupt-<UTC timestamp>`` and the store starts empty; the
        next save replaces the original (#939, owner decision)."""
        path = path or self.config.persistence_path
        if path is not None:
            path = self._default_store_path(path)
        if path is None or not os.path.exists(path):
            logger.info("No existing ATL file, starting fresh")
            return True, None
        try:
            self.load(path)
            return True, None
        except Exception as e:
            if not is_unreadable_store_error(e):
                raise
            error_msg = f"Corrupt ATL file ({type(e).__name__}): {e}"
            logger.warning("%s — starting with empty concept store", error_msg)
            self.start_fresh_keeping_copy(path)  # keep a copy, then save fresh in its place (#939)
            return False, error_msg

    def consolidate(self, **kwargs: Any) -> dict[str, int]:
        """Consolidation cycle: score concepts via MemoryStrategy, compress/remove."""
        strategy = self._get_memory_strategy()
        now = time.time()
        removed = 0
        compressed = 0

        with self._rwlock.write():
            to_remove: list[str] = []
            to_compress: list[str] = []

            for cid, concept in self._concepts.items():
                if isinstance(concept, CompressedSemantic):
                    score = strategy.score_for_retention(concept, now, concept.edge_count)
                    if score < self.config.retention_threshold:
                        to_remove.append(cid)
                    continue

                edge_count = len(self._graph._outgoing.get(cid, []))
                degree = edge_count
                if isinstance(concept, Concept):
                    degree += concept.ref_count()

                score = strategy.score_for_retention(concept, now, degree)

                if score < self.config.retention_threshold:
                    to_remove.append(cid)
                elif score < self.config.compression_threshold:
                    if strategy.should_compress(concept, now, degree):
                        to_compress.append(cid)

            # Remove
            for cid in to_remove:
                mem = self._concepts.get(cid)
                if isinstance(mem, CompressedSemantic):
                    self._compressed_count -= 1
                self._remove_concept(cid)
                if self._scn:
                    self._scn.unregister(cid)
                removed += 1

            # Compress
            for cid in to_compress:
                concept = self._concepts.get(cid)
                if isinstance(concept, SemanticMemory):
                    edge_count = len(self._graph._outgoing.get(cid, []))
                    comp = CompressedSemantic.from_semantic(concept, edge_count)
                    self._concepts[cid] = comp
                    self._compressed_count += 1
                    compressed += 1

        return {"removed": removed, "compressed": compressed}

    def register_capture_callback(
        self,
        callback: Callable[[str, SemanticMemory], None],
    ) -> None:
        self._on_concept_captured.append(callback)

    def register_deletion_callback(
        self,
        callback: Callable[[str], None],
    ) -> None:
        self._on_concept_deleted.append(callback)

    def _stats_copy(self) -> dict[str, int]:
        """A point-in-time copy of the counters, taken under ``_stats_lock`` (#1217)."""
        with self._stats_lock:
            return dict(self._stats)

    def stats(self) -> dict[str, Any]:
        with self._rwlock.read():
            return {
                **self._stats_copy(),
                "total_concepts": len(self._concepts),
                "compressed_count": self._compressed_count,
                "full_count": len(self._concepts) - self._compressed_count,
                "graph_nodes": len(self._graph._nodes),
                "relationship_types": len(self._semantics.list_types()),
            }

    def __len__(self) -> int:
        return len(self._concepts)

    def __iter__(self) -> Iterator[SemanticMemory | CompressedSemantic]:
        """Iterate a snapshot of the concepts taken under the read lock (#1438).

        The lock is released before the first ``yield``, so a loop body may call any ATL method (the RWLock is not
        re-entrant: holding it across the loop, as ``Hippocampus.__iter__`` does, deadlocks a body that re-reads
        behind a queued writer) and a concurrent ``store``/``remove`` cannot change the dict mid-loop. The concepts
        themselves are the live records.
        """
        with self._rwlock.read():
            concepts = list(self._concepts.values())
        yield from concepts

    def ref_index(self, layer: str) -> dict[str, set[str]]:
        """``{memory_id: {concept_id, ...}}`` for every ``layer`` ref, built under the read lock (#1438).

        ``ConceptExtractor.rebuild_reverse_index``'s source: reading ``Concept.memory_refs`` outside the lock raced
        ``add_memory_ref``/``remove_memory_refs``.
        """
        index: dict[str, set[str]] = defaultdict(set)
        with self._rwlock.read():
            for cid, concept in self._concepts.items():
                if isinstance(concept, Concept):
                    for mid in concept.memory_refs.get(layer, {}):
                        index[mid].add(cid)
        return dict(index)

    # ------------------------------------------------------------------
    # ATL-Specific Methods
    # ------------------------------------------------------------------

    def find_or_create(
        self,
        name: str,
        category: str,
        definition: str = "",
        provenance: ConceptProvenance = ConceptProvenance.EPISODIC_CONSOLIDATION,
        source_episode_id: str | None = None,
        semantic_context: "SemanticContext | None" = None,
    ) -> tuple[str, bool]:
        """Find existing concept by name or create a new one.

        Returns (concept_id, was_created). One write section (#1866 PR 1b, Y4): the lookup, the reinforce and the
        store happen under the write lock together, so two threads naming the same concept make ONE (a lookup and a
        store in two sections let both miss and both create). The lookup is the exact-name index, not a scan. The
        capture callbacks fire after the lock is released, as ``store``'s do.
        """
        with self._stats_lock:
            self._stats["queries"] = self._stats.get("queries", 0) + 1
        with self._rwlock.write():
            existing = self._recall_locked(limit=1, name=name, category=category)
            if existing:
                found = existing[0]
                if isinstance(found, SemanticMemory) and source_episode_id:
                    found.reinforce(source_episode_id)  # under the write lock (#1438), as reinforce_concept does
                return found.id, False

            # Create new Concept (extends SemanticMemory with memory_refs)
            concept = Concept(
                id=str(uuid4()),
                timestamp=time.time(),
                name=name,
                category=category,
                definition=definition,
                provenance=provenance,
                source_episode_ids=[source_episode_id] if source_episode_id else [],
            )
            self._store_locked(concept)
        self._fire_captured(concept)
        return concept.id, True

    def activate_substrate_node(
        self,
        node_id: str,
        text: str,
        substrate_modality: str,
        embedding_text: str = "",
    ) -> str:
        """Activate an existing substrate node or create it if new.

        Called by LinguisticEncoder after EC pattern_complete_or_separate.
        If ``node_id`` already exists in ATL, reinforces it and returns
        the existing ID. Otherwise creates a new Concept with the given
        modality tag.

        Returns:
            The concept ID (same as ``node_id`` for new nodes).
        """
        # One write section (#1866 PR 1b, bio review: the Y4 pattern): a get and a store in two sections let two
        # percept threads both miss, and the second store replaced the first's concept (and its refs).
        with self._rwlock.write():
            existing = self._concepts.get(node_id)
            if existing is not None:
                existing.touch()  # get()'s access tracking
                if isinstance(existing, SemanticMemory):
                    existing.reinforce(node_id)  # under the write lock (#1438), as reinforce_concept does
                return existing.id

            concept = Concept(
                id=node_id,
                timestamp=time.time(),
                name=text[:80],
                category="substrate",
                definition=text,
                provenance=ConceptProvenance.AGENT_INFERENCE,
                embedding_text=embedding_text or text,
                substrate_modality=substrate_modality,
            )
            self._store_locked(concept)
        self._fire_captured(concept)
        return concept.id

    def get_by_modality(
        self,
        substrate_modality: str,
        limit: int = 100,
    ) -> list[SemanticMemory | CompressedSemantic]:
        """Return all concepts with a given substrate modality tag."""
        with self._rwlock.read():
            ids = self._modality_index.get(substrate_modality, set())
            results = []
            for cid in ids:
                concept = self._concepts.get(cid)
                if concept is not None:
                    results.append(concept)
            results.sort(key=lambda c: c.accessed_at, reverse=True)
            return results[:limit]

    def define_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        weight: float = 1.0,
        confidence: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Define a typed relationship between concepts."""
        return self._semantics.define(
            source_id,
            target_id,
            rel_type,
            weight,
            confidence,
            metadata,
        )

    def find_or_define_relationship(
        self,
        source_id: str,
        target_id: str,
        rel_type: str,
        *,
        weight: float = 1.0,
        confidence: float = 0.5,
        reinforce_delta: float = 0.05,
    ) -> bool:
        """Reinforce the ``source -> target`` edge of ``rel_type`` if it exists, else define it; True when it did not
        exist (a define ran; ``Semantics.define`` itself refuses an unregistered ``rel_type``).

        One ATL write section (#1866 PR 1b, Y4): a find and a define in two sections let two threads both miss and
        both add the edge. The graph's own lock is a plain Lock that ``find`` and ``define`` each take, so it cannot
        be held across both; this RWLock serialises the pair instead. Lock order: this RWLock -> the graph lock.
        A caller that finds and defines through ``semantics`` directly is not covered (the residual the note names).
        """
        with self._rwlock.write():
            # update_edge finds the edge by (source, target, type) with no result limit (architecture review: a
            # find(..., limit=20) misses a target past the 20th edge of that type and defines a duplicate).
            if self._semantics.update_edge(source_id, target_id, rel_type, confidence_delta=reinforce_delta):
                return False
            self._semantics.define(source_id, target_id, rel_type, weight, confidence, None)
            return True

    def find_by_relationship(
        self,
        concept_id: str,
        rel_type: str | None = None,
        direction: str = "outgoing",
        limit: int = 20,
    ) -> list[tuple[str, SemanticRelationship]]:
        """Find concepts related by a specific relationship type."""
        return self._semantics.find(concept_id, rel_type, direction, limit)

    def propose_relationship_type(
        self,
        name: str,
        description: str,
        symmetric: bool = False,
    ) -> bool:
        """Propose a new relationship type (agent-callable)."""
        return self._semantics.propose_type(name, description, symmetric)

    @property
    def semantics(self) -> Semantics:
        """Access the typed relationship manager."""
        return self._semantics

    # ------------------------------------------------------------------
    # Capacity management
    # ------------------------------------------------------------------

    def _get_memory_strategy(self) -> Any:
        """Get the configured memory strategy, wrapped with SCN if available.

        ATL uses a 30-day access window (vs Hippocampus's 7-day) and
        1-week compression age. Concepts decay slower than episodes.
        """
        from maxim.memory.strategies import (
            AccessBasedStrategy,
            CompositeStrategy,
            ImportanceBasedStrategy,
            TemporalAwareStrategy,
        )

        # The configured model, HONOURED here (it used to be hard-coded access-based; validating a
        # name and then ignoring it would be the silent no-op this phase exists to close).
        name = self.config.memory_strategy
        access = AccessBasedStrategy(
            max_age_without_access=self.config.max_age_without_access,
            compression_age=7 * 86400,
        )
        if name == "access_based":
            base = access
        elif name == "importance_based":
            base = ImportanceBasedStrategy(compression_age=7 * 86400)
        elif name == "composite":
            base = CompositeStrategy([(access, 0.6), (ImportanceBasedStrategy(compression_age=7 * 86400), 0.4)])
        elif name == "strength":
            # Phase 2's strength model is the HIPPOCAMPUS' (plan decision 5): concepts carry no
            # storage strength, and the ATL's own compression/eviction path moves onto the model
            # when it earns it. Named here on purpose rather than left to fall through: a valid
            # config name that crashes a store at its first consolidation is the exact defect
            # 2c-1's review caught, and silence would be the band-aid version of the same bug.
            # Said out loud once per process too, so an operator who selected one model does not
            # have to read this comment to learn the two stores are on different ones.
            global _WARNED_STRENGTH_ON_ATL
            if not _WARNED_STRENGTH_ON_ATL:
                _WARNED_STRENGTH_ON_ATL = True
                logger.info(
                    "memory.strategy=strength applies to the Hippocampus only; the ATL keeps "
                    "access-based scoring until its own path earns the model (plan decision 5)"
                )
            base = access
        else:
            raise ValueError(
                f"unknown memory strategy {name!r}; expected one of 'access_based', "
                "'importance_based', 'composite', 'strength'"
            )

        if self._scn is not None:
            strategy = TemporalAwareStrategy(self._scn, base_strategy=base)
            strategy.prepare()
            return strategy
        return base

    def _evict_one(self) -> None:
        """Evict the lowest-scored concept to make room.

        Uses _get_memory_strategy() for consistent scoring with
        consolidate(). Must be called with write lock held.
        """
        import heapq

        strategy = self._get_memory_strategy()

        now = time.time()
        scored: list[tuple[float, str]] = []

        for cid, concept in self._concepts.items():
            edge_count = len(self._graph._outgoing.get(cid, []))
            degree = edge_count
            if isinstance(concept, Concept):
                degree += concept.ref_count()
            score = strategy.score_for_retention(concept, now, degree)
            heapq.heappush(scored, (score, cid))

        if scored:
            _, evict_id = heapq.heappop(scored)
            mem = self._concepts.get(evict_id)
            if isinstance(mem, CompressedSemantic):
                self._compressed_count -= 1
            self._remove_concept(evict_id)
            if self._scn:
                self._scn.unregister(evict_id)
            logger.debug(
                "ATL capacity eviction: removed %s (at %d/%d)",
                evict_id[:8],
                len(self._concepts),
                self.config.max_concepts,
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _index_concept(
        self,
        concept_id: str,
        concept: SemanticMemory | CompressedSemantic,
    ) -> None:
        """Build context index entries for a concept."""
        keys: set[str] = set()

        if concept.name:
            keys.add(f"name:{concept.name}")
            # The token index (Session R, D3): a concept is found by any of its name's content words, through the one
            # standard every store keys text with, so "mugs" finds "mug" and "Denny" finds "denny". Not for substrate
            # concepts: their names are raw percept text (``activate_substrate_node(text=...)``) or EC ids, so a
            # word match would surface a stored utterance verbatim as a "concept". Keyed on the CATEGORY, which
            # compression keeps (a ``CompressedSemantic`` drops ``substrate_modality``: design review S5/SF3). Rebuilt on
            # load: not persisted.
            if concept.category != "substrate" and not getattr(concept, "substrate_modality", None):
                from maxim.memory.text import key_tokens

                keys.update(f"name_token:{t}" for t in key_tokens(concept.name))
        if concept.category:
            keys.add(f"category:{concept.category}")

        # Index properties (full concepts only)
        if isinstance(concept, SemanticMemory):
            for pk, pv in concept.properties.items():
                keys.add(f"property:{pk}:{pv}")

        for key in keys:
            self._context_index[key].add(concept_id)
        self._concept_contexts[concept_id] = keys

        # Substrate modality index (P1)
        if isinstance(concept, SemanticMemory) and concept.substrate_modality:
            self._modality_index[concept.substrate_modality].add(concept_id)

    def _remove_concept(self, concept_id: str) -> None:
        """Remove a concept and clean up (lock must be held)."""
        for key in self._concept_contexts.get(concept_id, set()):
            self._context_index[key].discard(concept_id)
            if not self._context_index[key]:
                del self._context_index[key]
        self._concept_contexts.pop(concept_id, None)

        # Clean up modality index
        for mod_set in self._modality_index.values():
            mod_set.discard(concept_id)

        if self._graph.get_node(concept_id) is not None:
            self._graph.remove_node(concept_id)

        for cb in self._on_concept_deleted:
            try:
                cb(concept_id)
            except Exception as e:
                logger.warning("ATL deletion callback failed: %s", e)

        self._concepts.pop(concept_id, None)


__all__ = ["ATL", "ATLConfig"]
