"""ConceptExtractor — extracts concepts from episodic memories into ATL.

Registered as a capture callback on Hippocampus. When an episode is captured,
the extractor identifies percept-derived concepts (objects, people, locations,
goals, actions) and registers them in the ATL via find_or_create().

Uses a queue-based async worker to decouple concept registration from the
capture callback chain — prevents ATL lock contention from stalling
Hippocampus capture callbacks (NAc, SCN, EC).

Also forms inline categorical relationships between concepts found in the
same episode — no batch sleep job needed. Relationships start at low
confidence (0.3) and are strengthened by AG numerical grounding during recall.

Brain mapping: This is the percept-to-concept bridge. Biologically, the
ventral visual stream feeds object/face recognition into the ATL, which
integrates these percepts into unified semantic representations.
"""

from __future__ import annotations

import logging
import queue
import threading
import time as _time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any, TYPE_CHECKING

from maxim.memory.semantic_types import Concept, ConceptProvenance
from maxim.memory.text import normalize_tokens
from maxim.memory.types import EpisodicMemory, MemoryRecord

if TYPE_CHECKING:
    from maxim.memory.atl import ATL
    from maxim.memory.cross_layer import CrossLayerGraph
    from maxim.runtime.worker_pool import WorkerPool
    from maxim.time.scn import SCN

logger = logging.getLogger(__name__)


def _is_structured_goal(goal_text: str) -> bool:
    """Return True if a goal string looks structured enough to tokenize.

    Structured goals yield meaningful concepts when split into tokens:
      - compound identifiers: ``navigate_to_kitchen`` -> navigate, kitchen
      - short phrases:        ``find red cup``        -> find, red, cup

    Free-form natural-language goals yield concept noise when tokenized —
    every word becomes a pseudo-concept (``"so"``, ``"before"``, ``"plan,"``).
    We treat anything longer than 4 whitespace-separated tokens as opaque
    context and decline to extract per-word concepts from it.

    This is a pragmatic gate, not a linguistic analysis. The tradeoff:
    long narrative goals lose their concept contribution, but the ATL
    store stays clean. Proper narrative concept extraction requires
    keyphrase extraction or LLM assistance — tracked as a future arc in
    docs/plans/.
    """
    if not goal_text:
        return False
    if "_" in goal_text:
        return True
    return len(goal_text.split()) <= 4


class ConceptExtractor:
    """Extracts concepts from episodic memories and registers them in ATL.

    Registered as a capture callback on Hippocampus. Fires after the write
    lock releases, so concept registration is non-blocking to the capture path.

    Also forms inline categorical relationships between concepts found in
    the same episode — no batch sleep job needed.

    Stage 3 convergence: when a ``decomposer`` is provided, goal text is
    extracted using the NLP-backed decomposer instead of the legacy
    ``_is_structured_goal`` + ``normalize_tokens`` pipeline. This unifies
    the noun-phrase extraction used by the substrate encoding path
    (``LinguisticEncoder.encode_decomposed``) and the ATL concept path.
    """

    # Max relationships formed per episode to prevent noise
    MAX_RELATIONSHIPS_PER_EPISODE = 6

    def __init__(
        self,
        atl: ATL,
        cross_layer: CrossLayerGraph,
        scn: SCN | None = None,
        queue_size: int = 200,
        worker_pool: WorkerPool | None = None,
        decomposer: Any | None = None,
        *,
        start_worker: bool = True,
    ) -> None:
        self._atl = atl
        self._cross_layer = cross_layer
        self._scn = scn
        self._pool = worker_pool
        self._decomposer = decomposer

        # Provenance collector (wired by MaximAgent.wire_provenance)
        self._collector: Any = None

        # Reverse index for O(1) cleanup on memory deletion
        self._reverse_index: dict[str, set[str]] = defaultdict(set)
        # Modalities whose situation cluster was missing from the ATL: warn once each (Phase 2S-b).
        self._warned_unlinked_situation: set[str] = set()

        # Queue-based async extraction
        self._queue: queue.Queue[tuple[str, EpisodicMemory]] = queue.Queue(
            maxsize=queue_size,
        )
        # One consumer at a time (#1866 PR 1b, X3): held around each item, and by ``paused()`` across a reload.
        # The ATL's own lock is per call, and ``_reverse_index`` has none. Lock order: consumer -> ATL. Nothing the
        # consume path calls takes it again, so it stays a plain Lock (a re-entry fails loudly as a deadlock in
        # test_paused_section_never_reenters_the_consumer_lock, never silently).
        self._consume_lock = threading.Lock()
        # Each worker thread has its own stop Event (#1866 PR 1b, B1), as CaptureWorker does: a restart after a
        # shutdown whose join timed out must not revive the old thread by clearing a shared flag.
        # Guards the (worker, stop Event) pair, swapped by restart_worker and read by shutdown (executor review): a
        # shutdown that read the old Event and the new thread would leave the new worker unstopped. A leaf lock.
        self._lifecycle_lock = threading.Lock()
        self._worker_stop = threading.Event()
        self._worker = self._new_worker(self._worker_stop)
        if start_worker:
            self._worker.start()

    def _new_worker(self, stop: threading.Event) -> threading.Thread:
        return threading.Thread(
            target=self._worker_loop,
            args=(stop,),
            name="concept-extractor-worker",
            daemon=True,
        )

    # ------------------------------------------------------------------
    # Capture callback (enqueue — non-blocking)
    # ------------------------------------------------------------------

    def on_memory_captured(self, memory_id: str, record: MemoryRecord) -> None:
        """Enqueue for background processing — non-blocking callback."""
        if not isinstance(record, EpisodicMemory):
            return
        try:
            self._queue.put_nowait((memory_id, record))
        except queue.Full:
            logger.warning("ConceptExtractor queue full, dropping %s", memory_id[:8])

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def _worker_loop(self, stop: threading.Event) -> None:
        """Background worker: drain queue, register concepts, until ITS OWN ``stop`` is set.

        An item taken is processed under the consumer lock, never re-queued: a stale worker (told to stop while
        it waited on ``get``) lands its item once, after a ``paused()`` reload if one is running, then exits.
        """
        while not stop.is_set():
            try:
                memory_id, record = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                with self._consume_lock:
                    self._process_capture(memory_id, record)
            except Exception as e:
                logger.warning("ConceptExtractor failed for %s: %s", memory_id[:8], e)
            finally:
                self._queue.task_done()

    def _process_capture(self, memory_id: str, record: EpisodicMemory) -> None:
        """Actual concept extraction — runs in worker thread."""
        concepts_found: list[tuple[str, str]] = []  # (name, category)

        # Objects
        for obj in record.perception.detected_objects:
            concepts_found.append((obj.lower(), "object"))

        # People
        for person in record.perception.detected_people:
            concepts_found.append((person, "person"))

        # Location (extracted from observations if available)
        location = record.perception.observations.get("location")
        if not location:
            location = record.perception.observations.get("room")
        if isinstance(location, str) and location:
            concepts_found.append((location.lower(), "location"))

        # Goal concept extraction — two paths:
        #
        # Stage 3 (decomposer available): use NLP-backed noun-phrase
        # extraction. Handles both structured ("navigate_to_kitchen")
        # and natural-language goals ("find the red cup on the table")
        # cleanly — noun chunks extract real concepts, not every word.
        #
        # Legacy (no decomposer): use the _is_structured_goal 4-token
        # heuristic + normalize_tokens. Only tokenizes structured goals
        # (compound identifiers, short phrases) to avoid concept noise.
        goal_text = record.context.active_goal
        if goal_text:
            if self._decomposer is not None:
                for chunk in self._decomposer.extract(goal_text):
                    concepts_found.append((chunk.text.lower(), "goal"))
            elif _is_structured_goal(goal_text):
                for token in normalize_tokens(goal_text):
                    concepts_found.append((token, "goal"))

        # Action/tool
        if record.action.tool_name:
            concepts_found.append((record.action.tool_name, "action"))

        # Register each concept and collect IDs
        concept_ids: list[tuple[str, str, str]] = []  # (id, name, category)
        for name, category in concepts_found:
            cid = self._register_concept(name, category, memory_id, record)
            if cid:
                concept_ids.append((cid, name, category))
                self._reverse_index[memory_id].add(cid)

        # Skill auto-association (A7.2): register a skill concept if active
        skill_name = record.perception.observations.get("_skill_name")
        if skill_name:
            skill_cid = self._register_concept(
                name=f"skill:{skill_name}",
                category="skill_execution",
                memory_id=memory_id,
                record=record,
            )
            if skill_cid:
                concept_ids.append((skill_cid, f"skill:{skill_name}", "skill_execution"))
                self._reverse_index[memory_id].add(skill_cid)

        # The situation the trace happened in (memory-strength Phase 2S-b, #848).
        self._link_situation(memory_id, record)

        # Log concept extraction activity (P3d — Tier 2)
        if self._collector and self._collector.verbosity >= 1:
            from maxim.provenance.types import PipelineStage, ProvenanceRef

            refs = [ProvenanceRef("atl", cid, f"{name} ({cat})") for cid, name, cat in concept_ids]
            self._collector.log_activity(
                PipelineStage.FORMATION,
                "concept_extractor",
                f"Extracted {len(refs)} concepts from hpc:{memory_id[:8]}",
                sources=refs,
            )

        # Form inline relationships between co-occurring concepts
        if self._pool is not None and len(concept_ids) >= 2:
            try:
                self._pool.submit(
                    lane="small",
                    job_id=f"rel-formation-{memory_id}-{_time.monotonic_ns()}",
                    fn=partial(self._form_inline_relationships_consuming, list(concept_ids)),
                    priority=8,  # Lower priority than concept grounding reviews
                )
            except Exception as e:
                logger.debug("Failed to enqueue relationship formation: %s", e)
                self._form_inline_relationships(concept_ids)
        else:
            self._form_inline_relationships(concept_ids)

    # ------------------------------------------------------------------
    # Concept registration
    # ------------------------------------------------------------------

    def _register_concept(
        self,
        name: str,
        category: str,
        memory_id: str,
        record: EpisodicMemory,
    ) -> str | None:
        """Find or create a concept and link it to the source memory."""
        from maxim.memory.cross_layer import CrossLayerEdgeType

        concept_id, was_created = self._atl.find_or_create(
            name=name,
            category=category,
            definition=f"{category}: {name}",
            provenance=ConceptProvenance.EPISODIC_CONSOLIDATION,
            source_episode_id=memory_id,
        )

        concept = self._atl.get(concept_id)
        if concept and isinstance(concept, Concept):
            self._atl.add_memory_ref(concept_id, "hippocampus", memory_id)  # under the ATL write lock (#1438)
        # A plain SemanticMemory hit was already reinforced once, by find_or_create (it has
        # source_episode_id); reinforcing it again here counted every episode twice (#843). A
        # CompressedSemantic has no reinforce() (compression is one-way until the memory-strength plan's
        # Phase 3, #816) and find_or_create skips it, so it is simply not strengthened.

        # Bio-tier trace: surface concept formation and reinforcement so
        # --display bio runs can observe the ATL's semantic accumulation in
        # real time. Best-effort — sim_logger is optional and unrelated to
        # the concept store's correctness.
        try:
            from maxim.simulation.sim_logger import sim_log

            if was_created:
                sim_log("ATL", f'Concept formed: "{name}" → {category}')
            else:
                sim_log("ATL", f'Concept reinforced: "{name}" ({category})')
        except Exception:
            pass

        # Cross-layer edge: episode INSTANCE_OF concept
        self._cross_layer.add_edge(
            source_layer="hippocampus",
            source_id=memory_id,
            target_layer="atl",
            target_id=concept_id,
            edge_type=CrossLayerEdgeType.INSTANCE_OF,
            weight=1.0,
        )

        # Register concept in SCN for temporal rhythm tracking
        if self._scn:
            from maxim.time.temporal_signature import TemporalSignature

            sig = TemporalSignature.from_timestamp(record.timestamp)
            self._scn.register(
                concept_id,
                sig,
                significance=concept.confidence if concept else 0.5,
            )

        return concept_id

    def _link_situation(self, memory_id: str, record: EpisodicMemory) -> None:
        """Link the trace to the ATL concepts of the situation it happened in (Phase 2S-b).

        ``record.situation`` is the loop's substrate clusters, ``{modality: EC cluster id}``. Those
        ids ARE ATL concept ids -- ``SensorEncoder`` registers each cluster in the ATL when it
        encodes -- so this links the EXISTING concepts and never creates one: a cluster missing
        from the ATL is a wiring gap to surface, not a concept to invent. This is the
        substrate-native cue survival memory lacked (survival percepts carry no text, so
        name-keyed extraction never reached the situation).

        No inline relationships are formed for situation concepts (they stay out of the
        co-occurrence set), and they are not registered with the SCN (``_register_concept`` does
        that for name-keyed concepts): the link is for retrieval only.

        The refs are a DERIVED index; the durable key is ``EpisodicMemory.situation``. Two ATL
        behaviours lose refs: a COMPRESSED concept (``CompressedSemantic``) has no ``memory_refs``,
        so consolidation drops every link on it and new ones cannot form (warned below); and
        ``Concept.MAX_REFS_PER_LAYER`` evicts in insertion order, which after a reload is sorted
        uuid order, not age. A retrieval built on these links (2S-d) must be able to fall back to,
        or rebuild from, the records' own ``situation``. The added refs also count toward the ATL's
        retention centrality (``ref_count`` in consolidation / eviction scoring).
        """
        from maxim.memory.cross_layer import CrossLayerEdgeType

        situation = getattr(record, "situation", None)
        if not situation:
            return
        for modality, cluster_id in situation.items():
            concept = self._atl.get(cluster_id)
            if not isinstance(concept, Concept):
                if modality not in self._warned_unlinked_situation:
                    self._warned_unlinked_situation.add(modality)
                    if concept is None:
                        logger.warning(
                            "ConceptExtractor: situation cluster %s (%s) is not an ATL concept; the trace "
                            "cannot be cued by it (was the SensorEncoder built without the ATL?)",
                            cluster_id,
                            modality,
                        )
                    else:
                        logger.warning(
                            "ConceptExtractor: situation cluster %s (%s) is a compressed ATL concept, which "
                            "holds no memory refs; the trace cannot be cued by it until #816 makes "
                            "compression reversible",
                            cluster_id,
                            modality,
                        )
                continue
            if not self._atl.add_memory_ref(cluster_id, "hippocampus", memory_id):  # under the ATL lock (#1438)
                continue  # compressed or removed since the lookup above: it holds no refs
            self._reverse_index[memory_id].add(cluster_id)
            self._cross_layer.add_edge(
                source_layer="hippocampus",
                source_id=memory_id,
                target_layer="atl",
                target_id=cluster_id,
                edge_type=CrossLayerEdgeType.INSTANCE_OF,
                weight=1.0,
            )

    # ------------------------------------------------------------------
    # Inline relationships
    # ------------------------------------------------------------------

    def _form_inline_relationships(self, concept_ids: list[tuple[str, str, str]]) -> None:
        """Form tentative relationships between concepts in the same episode.

        Only relates concepts where at least one is an "active" concept —
        the goal being pursued, the action being performed, or the object
        being interacted with. Background objects that happen to share a
        frame don't auto-relate to each other (that's noise, not signal).
        """
        active_categories = {"goal", "action"}
        active_ids = {cid for cid, _, cat in concept_ids if cat in active_categories}

        formed = 0
        for i, (cid_a, name_a, cat_a) in enumerate(concept_ids):
            if formed >= self.MAX_RELATIONSHIPS_PER_EPISODE:
                break
            for cid_b, name_b, cat_b in concept_ids[i + 1 :]:
                if cid_a == cid_b:
                    continue
                if formed >= self.MAX_RELATIONSHIPS_PER_EPISODE:
                    break

                # At least one concept must be active (goal/action),
                # OR both must be non-object categories.
                if not (cid_a in active_ids or cid_b in active_ids or (cat_a != "object" and cat_b != "object")):
                    continue

                rel_type = self._infer_relationship_type(cat_a, cat_b)

                # Reinforce the edge if it exists (confidence +0.05), else define a tentative one (low confidence):
                # one ATL write section, so two episodes on the worker pool cannot both add it (#1866 PR 1b, Y4).
                if self._atl.find_or_define_relationship(
                    cid_a, cid_b, rel_type, weight=0.3, confidence=0.3, reinforce_delta=0.05
                ):
                    # Phrase-level alias for new relationships (A7.3)
                    compound = f"{name_a} {name_b}"
                    alias_id, alias_created = self._atl.find_or_create(
                        name=compound,
                        category="compound_alias",
                        definition=f"Co-occurring: {name_a} + {name_b}",
                        provenance=ConceptProvenance.EPISODIC_CONSOLIDATION,
                    )
                    if alias_created:
                        self._atl.define_relationship(
                            alias_id,
                            cid_a,
                            "ALIAS_OF",
                            weight=0.8,
                        )
                        self._atl.define_relationship(
                            alias_id,
                            cid_b,
                            "ALIAS_OF",
                            weight=0.8,
                        )
                formed += 1

    def _form_inline_relationships_consuming(self, concept_ids: list[tuple[str, str, str]]) -> None:
        """The pool job's form: under the consumer lock, like the item that queued it (#1866 PR 1b, bio review).

        Off the lock it could interleave with the reload's clear-and-load; under it, it runs wholly before or after a
        pause. It does not drain the job at a session end: a job that runs between the end's ATL save and the next
        reload is still lost, as before (a residual; no ``src/`` caller passes a worker pool today). No deadlock:
        the worker that submits never waits on the pool (``submit`` is ``put_nowait``, and a full lane runs the job
        inline, already under the worker's lock)."""
        with self._consume_lock:
            self._form_inline_relationships(concept_ids)

    @staticmethod
    def _infer_relationship_type(cat_a: str, cat_b: str) -> str:
        """Infer relationship type from concept category pairing."""
        cats = frozenset({cat_a, cat_b})

        if cats == {"person", "location"}:
            return "RELATED_TO"
        elif cats == {"object", "location"}:
            return "RELATED_TO"
        elif cats == {"person", "object"}:
            return "RELATED_TO"
        elif cats == {"action", "object"}:
            return "RELATED_TO"
        elif cats == {"goal", "action"}:
            return "HAS_PART"
        elif cat_a == cat_b == "object":
            return "RELATED_TO"
        elif "skill_execution" in cats:
            return "EXECUTES_WITH"
        else:
            return "ASSOCIATES"

    # ------------------------------------------------------------------
    # Cleanup callbacks
    # ------------------------------------------------------------------

    def on_memory_deleted(self, memory_id: str) -> None:
        """Clean up concept references when an episode is deleted.

        Uses reverse index for O(1) lookup instead of scanning all concepts.
        """
        self._remove_refs_for(memory_id)

    def on_memory_compressed(self, memory_id: str) -> None:
        """Clean up concept references when an episode is compressed.

        CompressedMemory drops the fields ConceptGrounder and
        PatternCompleter need (action timing, decision confidence,
        detected_objects list, etc.). Keeping stale refs would cause
        those systems to load CompressedMemory records and silently
        skip all numerical extraction. Removing the ref is cleaner.
        """
        self._remove_refs_for(memory_id)

    def _remove_refs_for(self, memory_id: str) -> None:
        """Remove all concept refs for a memory ID.

        Through ``ATL.remove_memory_refs``, under the ATL's write lock (#1438): this runs as a Hippocampus deletion
        callback while the session end may be saving the ATL, and editing ``Concept.memory_refs`` outside that lock
        tore the save. Lock order: Hippocampus write lock -> ATL write lock.
        """
        concept_ids = self._reverse_index.pop(memory_id, set())
        if concept_ids:
            self._atl.remove_memory_refs("hippocampus", memory_id, concept_ids)

    # ------------------------------------------------------------------
    # Startup + Shutdown
    # ------------------------------------------------------------------

    def rebuild_reverse_index(self) -> None:
        """Rebuild reverse index from ATL concept memory_refs.

        Called on startup to restore the reverse index (which is not
        persisted). O(concepts * avg_refs) but only runs once on boot.
        """
        start = _time.monotonic()
        self._reverse_index.clear()
        ref_count = 0
        # One snapshot under the ATL's read lock (#1438): the refs are written under its write lock.
        for mem_id, concept_ids in self._atl.ref_index("hippocampus").items():
            self._reverse_index[mem_id].update(concept_ids)
            ref_count += len(concept_ids)
        elapsed_ms = (_time.monotonic() - start) * 1000
        logger.info(
            "ConceptExtractor reverse index rebuilt: %d refs across %d memories in %.1fms",
            ref_count,
            len(self._reverse_index),
            elapsed_ms,
        )

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop the worker thread, joining it for at most ``timeout`` (the session end passes its share)."""
        with self._lifecycle_lock:
            worker, stop = self._worker, self._worker_stop
            stop.set()
        if worker.is_alive():
            worker.join(timeout=max(0.0, timeout))

    def queued(self) -> int:
        """Captures waiting in the queue, not yet taken by a worker (approximate, ``Queue.qsize``)."""
        return self._queue.qsize()

    def is_running(self) -> bool:
        """Whether a worker is draining: alive and not told to stop (#1866 PR 1b, X6). A worker told to stop drains
        at most the item it holds, so a flush on it would only wait out its timeout."""
        return self._worker.is_alive() and not self._worker_stop.is_set()

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Hold the consumer lock: no item is in progress inside, and none starts until it exits (#1866 PR 1b, X3).

        ``MemoryHub._reload_concept_stores`` reloads the ATL inside it, so no capture lands in the store being cleared.
        Nothing inside may take the consumer lock again (it is not re-entrant)."""
        with self._consume_lock:
            yield

    def restart_worker(self) -> bool:
        """Revive the worker after a ``shutdown()`` (repeated-session support).

        ``MemoryHub.on_session_end`` shuts the worker down, but a persistent
        agent (HANDLE seam) starts a NEW session on the same hub — without a
        restart, every session after the first captures episodes while ATL
        concept extraction is silently dead (the hippocampus capture worker
        restarts per session; this is the matching half). Callbacks stay
        registered on the hippocampus — they are bound methods of THIS object,
        so no re-wiring (and no double-registration) is needed.

        Returns True if a new worker was started, False if one is running (alive and not told to stop). A worker
        told to stop whose join timed out is left to finish its item and exit on its own Event, beside the new one
        (#1866 PR 1b, B1): the consumer lock keeps them to one item at a time.
        """
        with self._lifecycle_lock:
            if self._worker.is_alive() and not self._worker_stop.is_set():
                return False
            self._worker_stop = threading.Event()
            self._worker = self._new_worker(self._worker_stop)
            self._worker.start()
            return True

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until the extraction queue is drained.

        Returns True if drained within timeout, False otherwise.
        Useful for testing and ensuring all captures are processed
        before assertions.
        """
        deadline = _time.monotonic() + max(0.0, timeout)
        # Queue.join() has no timeout. Use the same condition and unfinished
        # task counter so cleanup remains bounded if a worker stalls or dies.
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - _time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(timeout=remaining)
        return True


__all__ = ["ConceptExtractor"]
