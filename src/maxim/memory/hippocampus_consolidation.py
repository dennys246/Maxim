"""Hippocampus consolidation mixin — sleep, compression, and promotion."""

from __future__ import annotations

import hashlib
import logging
import time
from typing import TYPE_CHECKING
from maxim.utils.logging import log_swallowed_exception

if TYPE_CHECKING:
    from maxim.memory.strategies import MemoryStrategy
    from maxim.memory.types import CompressedMemory, EpisodicMemory

logger = logging.getLogger(__name__)

# Use-based consolidation constants
_PRESSURE_DECAY_RATE = 0.02  # pressure units lost per second of wall-clock time
_PROMOTION_PRESSURE_THRESHOLD = 3.0  # pressure needed to promote SHORT_TERM → LONG_TERM


def _context_signature(query: str) -> str:
    """Hash a query string into a short context signature for diversity checking.

    Normalizes whitespace and case before hashing so semantically equivalent
    queries produce the same signature.
    """
    normalized = " ".join(query.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:12]


class ConsolidationMixin:
    """Consolidation methods for Hippocampus.

    Provides sleep(), consolidate(), memory compression, and
    long-term promotion. Mixed into the Hippocampus class.
    """

    def sleep(
        self,
        strategy: "MemoryStrategy | None" = None,
        *,
        auto_save: bool = True,
    ) -> dict[str, int]:
        """Perform sleep-like memory consolidation.

        This is the primary memory management process, inspired by biological
        sleep consolidation. It:
        1. Promotes important memories to long-term storage
        2. Compresses old, infrequently-accessed full memories
        3. Removes stale memories that haven't been accessed in too long

        Should be called periodically (e.g., during idle time, end of session).

        Args:
            strategy: Memory strategy to use. Defaults to config.memory_strategy.
            auto_save: False skips the ``auto_save_after_sleep`` save. The hub's session end passes it: it
                re-saves the hippocampus with the stores keyed on its ids, in one read section (#1438 PR 1a).

        Returns:
            Dict with counts: {"compressed": N, "removed": M, "preserved": P, "promoted": Q}
        """

        with self._rwlock.write():
            results = self._sleep(strategy)

        # Auto-save AFTER releasing the write lock. save_with_backup → dump
        # acquires a READ lock on the same non-reentrant RWLock — running it
        # inside the write block (as the pre-fix _sleep did) self-deadlocks
        # the calling thread forever. Masked in CI because tests set
        # auto_save_after_sleep=False; surfaced by the HANDLE seam's
        # repeated-session guard, where a persistent agent runs full
        # consolidation with a live persistence_path every campaign.
        if auto_save and self.config.auto_save_after_sleep and self.config.persistence_path:
            self._auto_save_after_sleep()

        # Log consolidation activity OUTSIDE rwlock (P3f — Tier 2)
        if hasattr(self, "_collector") and self._collector and self._collector.verbosity >= 1:
            from maxim.provenance.types import PipelineStage

            self._collector.log_activity(
                PipelineStage.CONSOLIDATION,
                "hippocampus",
                f"Promoted {results['promoted']}, compressed {results['compressed']}, removed {results['removed']}",
            )

        return results

    def _sleep(
        self,
        strategy: "MemoryStrategy | None" = None,
    ) -> dict[str, int]:
        """Internal sleep implementation (lock must be held)."""
        from maxim.memory.types import CompressedMemory

        # 2d-2: retroactive tagging resolves FIRST, at consolidation, while every capture is in the
        # store -- before anything below scores (or removes) a trace it would have protected.
        self._resolve_retro_tags_locked()

        if not self.config.enable_sleep_consolidation:
            return {
                "compressed": 0,
                "removed": 0,
                "preserved": len(self._memories),
                "promoted": 0,
            }

        # Step 1: Consolidate important memories to long-term (before any removal)
        consolidation_results = {"promoted": 0}
        if self.config.consolidate_during_sleep:
            consolidation_results = self._consolidate()

        # Get or create strategy
        if strategy is None:
            strategy = self._get_memory_strategy()

        now = time.time()
        results = {
            "compressed": 0,
            "removed": 0,
            "preserved": 0,
            "promoted": consolidation_results.get("promoted", 0),
        }

        # Process each memory
        memories_to_remove: list[str] = []
        memories_to_compress: list[str] = []

        for memory_id, record in list(self._memories.items()):
            # Skip if already compressed
            if isinstance(record, CompressedMemory):
                # Still evaluate for removal (use stored edge_count)
                score = strategy.score_for_retention(record, now, record.edge_count)
                # Apply long-term boost
                if record.long_term:
                    score *= self.config.long_term_retention_boost
                    score = min(1.0, score)

                if score < self.config.retention_threshold:
                    memories_to_remove.append(memory_id)
                else:
                    results["preserved"] += 1
                continue

            # Full EpisodicMemory - evaluate
            edge_count = len(self._graph.get_associated(memory_id))
            score = strategy.score_for_retention(record, now, edge_count)
            # Apply long-term boost
            if record.long_term:
                score *= self.config.long_term_retention_boost
                score = min(1.0, score)

            if score < self.config.retention_threshold:
                # Remove entirely
                memories_to_remove.append(memory_id)
            elif score < self.config.compression_threshold:
                # Candidate for compression
                if strategy.should_compress(record, now, 0):
                    memories_to_compress.append(memory_id)
                else:
                    results["preserved"] += 1
            else:
                # Keep as full record
                results["preserved"] += 1

        self._execute_disposals(memories_to_compress, memories_to_remove, results)

        # Update stats
        self._stats["consolidations"] = self._stats.get("consolidations", 0) + 1
        self._stats["compressions"] = self._stats.get("compressions", 0) + results["compressed"]
        self._stats["removals"] = self._stats.get("removals", 0) + results["removed"]

        # NOTE: auto-save happens in the public sleep()/sleep_with_clustering()
        # wrappers AFTER the write lock is released — saving here (under the
        # caller's write lock) self-deadlocks the non-reentrant RWLock because
        # save_with_backup → dump takes a read lock.

        logger.info(
            "Sleep consolidation complete: compressed=%d, removed=%d, preserved=%d, promoted=%d",
            results["compressed"],
            results["removed"],
            results["preserved"],
            results["promoted"],
        )

        # Surface the consolidation summary as a LEARN headline so users
        # see the "session-end residue" — what crossed to long-term, what
        # got compressed, what got pruned.  The differentiator from a
        # transient chat history.
        if any(results.get(k, 0) > 0 for k in ("promoted", "compressed", "removed")):
            try:
                from maxim.simulation.sim_logger import sim_learn

                sim_learn(
                    "sleep consolidation",
                    detail=(
                        f"promoted={results['promoted']}, "
                        f"compressed={results['compressed']}, "
                        f"removed={results['removed']}, "
                        f"preserved={results['preserved']}"
                    ),
                    source="hippocampus",
                    promoted=results["promoted"],
                    compressed=results["compressed"],
                    removed=results["removed"],
                    preserved=results["preserved"],
                )
            except Exception:
                log_swallowed_exception()

        return results

    def _execute_disposals(self, to_compress: list[str], to_remove: list[str], results: dict[str, int]) -> None:
        """Compress, then remove, the records a sleep pass chose (lock must be held), and count them.

        A full record whose perception holds ``cli_input`` or ``transcript`` (what a person typed or said, and also a
        tool follow-up the loop feeds back as input) is COMPRESSED instead of removed: #1137's design ages user words
        through compression, and ``CompressedMemory.heard`` keeps them, bounded. Compression does not raise the
        retention score, so the compressed record is removed at a later sleep unless something used it in between
        (recall touches what it returns): one more stage, not a retention floor (#843 removed that for percepts).
        It skips ``should_compress``'s age gate (the record was already chosen for removal), and a caller-passed
        ``strategy`` cannot opt out: this is the one execution step every sleep path shares, so the rule lives here
        rather than in each strategy or each of the four removal decisions. Behaviour tier: innate prior.

        Without it an aged user-words record that scored below ``retention_threshold`` was deleted outright unless it
        had been promoted to long-term at birth, and that depended on a race: the talk loop ticking before the words
        arrived made them read as novelty 0 (#1710).
        """
        from maxim.memory.types import EpisodicMemory

        compress = list(to_compress)
        remove: list[str] = []
        for memory_id in to_remove:
            record = self._memories.get(memory_id)
            if isinstance(record, EpisodicMemory) and (record.perception.cli_input or record.perception.transcript):
                compress.append(memory_id)
            else:
                remove.append(memory_id)
        for memory_id in compress:
            self._compress_memory(memory_id)
            results["compressed"] += 1
        for memory_id in remove:
            self._remove_memory(memory_id)
            results["removed"] += 1

    def _compress_memory(self, memory_id: str) -> None:
        """Compress a full EpisodicMemory to CompressedMemory (lock must be held)."""
        from maxim.memory.types import CompressedMemory, EpisodicMemory

        if memory_id not in self._memories:
            return

        record = self._memories[memory_id]
        if not isinstance(record, EpisodicMemory):
            return  # Already compressed or invalid

        # Create compressed version with actual edge count from the graph
        actual_edge_count = len(self._graph.get_associated(memory_id))
        compressed = CompressedMemory.from_episodic(record, edge_count=actual_edge_count)
        compressed.content_tokens()  # keyed once at compression: a query never re-keys a store (#1137 review)

        # Replace in storage
        self._memories[memory_id] = compressed  # type: ignore[assignment]
        self._compressed_count += 1

        logger.debug("Compressed memory %s", memory_id[:8])

        # Notify subsystems of compression (e.g., ConceptExtractor ref cleanup)
        for callback in self._on_memory_compressed:
            try:
                callback(memory_id)
            except Exception as e:
                logger.warning("Memory compression callback failed: %s", e)

    # ─────────────────────────────────────────────────────────────────────────
    # Long-Term Memory Consolidation
    # ─────────────────────────────────────────────────────────────────────────

    def consolidate(
        self,
        *,
        force_ids: list[str] | None = None,
        max_promotions: int = 100,
    ) -> dict[str, int]:
        """Consolidate important short-term memories into long-term storage.

        Long-term memories are resistant (but not immune) to removal during
        sleep consolidation. This mimics biological memory consolidation
        where important experiences get "burned in" over time.

        Can be called:
        - Automatically during sleep() (default behavior)
        - Manually to force promotion of specific memories
        - Periodically during idle time

        Args:
            force_ids: Specific memory IDs to promote (bypasses threshold check).
            max_promotions: Maximum memories to promote in one call.

        Returns:
            Dict with counts: {"promoted": N, "already_long_term": M, "skipped": P}
        """
        with self._rwlock.write():
            return self._consolidate(force_ids=force_ids, max_promotions=max_promotions)

    def _consolidate(
        self,
        *,
        force_ids: list[str] | None = None,
        max_promotions: int = 100,
    ) -> dict[str, int]:
        """Internal consolidation (lock must be held)."""
        now = time.time()
        results = {"promoted": 0, "already_long_term": 0, "skipped": 0}

        # Process forced promotions first
        if force_ids:
            for memory_id in force_ids[:max_promotions]:
                promoted = self._promote_to_long_term(memory_id, now)
                if promoted:
                    results["promoted"] += 1
                else:
                    results["already_long_term"] += 1
            return results

        # Evaluate candidates from the queue
        candidates_to_evaluate = list(self._consolidation_candidates)
        self._consolidation_candidates.clear()

        for memory_id in candidates_to_evaluate:
            if results["promoted"] >= max_promotions:
                # Re-queue remaining candidates for next consolidation
                self._consolidation_candidates.append(memory_id)
                continue

            if memory_id not in self._memories:
                continue

            record = self._memories[memory_id]
            if getattr(record, "long_term", False):
                results["already_long_term"] += 1
                continue

            # Check promotion criteria
            if self._should_promote(record, now):
                if self._promote_to_long_term(memory_id, now):
                    results["promoted"] += 1
                else:
                    results["already_long_term"] += 1
            else:
                results["skipped"] += 1

        return results

    def _should_promote(
        self,
        record: EpisodicMemory | CompressedMemory,
        now: float,
    ) -> bool:
        """Decide if a memory should be promoted to long-term.

        Promotion criteria (any of these triggers promotion):
        1. Very high salience (> 0.9)
        2. Very high novelty (> 0.9)
        3. User interaction with successful outcome
        4. High access count (> 5)
        """
        from maxim.memory.types import CompressedMemory

        # Extract fields (works for both types)
        if isinstance(record, CompressedMemory):
            novelty = record.novelty
            salience = record.salience
            had_user_input = record.had_user_input
            success = record.success
            access_count = record.access_count
        else:
            novelty = record.perception.novelty
            salience = record.perception.salience
            had_user_input = bool(record.perception.cli_input or record.perception.transcript)
            success = record.outcome.success
            access_count = record.access_count

        # Criterion 1: Very high salience
        if salience > 0.9:
            return True

        # Criterion 2: Very high novelty
        if novelty > 0.9:
            return True

        # Criterion 3: Successful user interaction. `is True`: an unknown outcome (a percept, #843) is not
        # a success, and it used to promote every percept with user text to long-term, never evicted.
        if had_user_input and success is True:
            return True

        # Criterion 4: Frequently accessed
        if access_count >= 5:
            return True

        # Criterion 5: Use-based promotion pressure (Stage 7)
        pressure = getattr(record, "promotion_pressure", 0.0)
        if pressure >= _PROMOTION_PRESSURE_THRESHOLD:
            return True

        return False

    def _promote_to_long_term(self, memory_id: str, now: float) -> bool:
        """Promote a memory to long-term status (lock must be held)."""
        if memory_id not in self._memories:
            return False

        record = self._memories[memory_id]
        if record is None:
            return False

        if getattr(record, "long_term", False):
            return False  # Already long-term

        # Update the record
        record.long_term = True
        record.consolidated_at = now

        # Reset use-based promotion fields (clean slate as long-term)
        record.promotion_pressure = 0.0
        record.last_scored_at = 0.0
        record.access_contexts.clear()

        self._stats["long_term_count"] = self._stats.get("long_term_count", 0) + 1
        logger.debug("Promoted memory %s to long-term", memory_id[:8])

        # Surface the SHORT_TERM → LONG_TERM crossing as a LEARN headline.
        # This is the differentiator from "LLM with chat history" — once a
        # memory crosses to long-term it survives sleep consolidation and
        # carries forward across sessions.
        try:
            from maxim.simulation.sim_logger import sim_learn

            # What the record is, from fields both record kinds answer (#991, #995). It read ``content``/``summary``,
            # which neither EpisodicMemory nor CompressedMemory carries, so the preview was always empty (#845's
            # pattern: a reader of fields no real record has).
            tool = getattr(record, "tool_name", "") or ""
            goal = getattr(record, "goal", None) or ""
            preview = (f"{tool} for {goal}" if tool and goal else tool or goal)[:60].replace("\n", " ")
            sim_learn(
                f"memory promoted → LONG_TERM ({memory_id[:8]})",
                detail=preview,
                source="hippocampus",
                memory_id=memory_id,
            )
        except Exception:
            log_swallowed_exception()
        return True

    def _add_consolidation_candidate(self, memory_id: str) -> None:
        """Add a memory to the consolidation candidate queue (lock must be held).

        Called during capture() for memories that might be promotable but
        don't meet immediate promotion criteria.
        """
        # Deque has maxlen — append always succeeds and oldest is rotated out.
        self._consolidation_candidates.append(memory_id)

    # ─────────────────────────────────────────────────────────────────────────
    # Use-Based Consolidation (Stage 7)
    # ─────────────────────────────────────────────────────────────────────────

    def _score_and_maybe_promote_batch(
        self,
        memories: list["EpisodicMemory | CompressedMemory"],
        query: str,
    ) -> None:
        """Score recalled memories for use-based promotion (write lock must be held).

        Each context-diverse recall accumulates promotion_pressure on the
        memory. When pressure crosses the threshold, SHORT_TERM memories
        promote to LONG_TERM. Pressure decays with wall-clock elapsed time
        so infrequent trickle-access doesn't eventually promote everything.

        Context diversity: the query string is hashed into a short signature.
        If this signature already appears in the memory's access_contexts
        deque, the access is redundant (same question, same context) and
        does NOT accumulate pressure. Only novel-context access counts.
        """
        now = time.time()
        ctx_sig = _context_signature(query)

        for mem in memories:
            # Skip already-promoted memories
            if getattr(mem, "long_term", False):
                continue

            # Decay existing pressure by elapsed wall-clock time
            if mem.last_scored_at > 0:
                elapsed = now - mem.last_scored_at
                decay = elapsed * _PRESSURE_DECAY_RATE
                mem.promotion_pressure = max(0.0, mem.promotion_pressure - decay)

            mem.last_scored_at = now

            # Context-diversity gate: only accumulate on novel contexts
            if ctx_sig in mem.access_contexts:
                continue
            mem.access_contexts.append(ctx_sig)

            # Score this access — composite of salience + access frequency
            score = self._compute_access_score(mem)
            mem.promotion_pressure += score

            # Promotion gate
            if mem.promotion_pressure >= _PROMOTION_PRESSURE_THRESHOLD:
                if self._promote_to_long_term(mem.id, now):
                    mem.promotion_pressure = 0.0
                    mem.access_contexts.clear()
                    logger.info(
                        "Use-based promotion: memory %s → LONG_TERM (pressure=%.2f)",
                        mem.id[:8],
                        _PROMOTION_PRESSURE_THRESHOLD,
                    )

    def _compute_access_score(
        self,
        record: "EpisodicMemory | CompressedMemory",
    ) -> float:
        """Score a single recall access for promotion pressure.

        Combines salience and access frequency into a 0-2 score.
        Higher salience and more frequent access both contribute.
        """
        from maxim.memory.types import CompressedMemory

        if isinstance(record, CompressedMemory):
            salience = record.salience
        else:
            salience = record.perception.salience

        # Salience contribution (0-1)
        salience_score = min(salience, 1.0)

        # Frequency contribution: diminishing returns via log-like curve
        # access_count=1 → 0.0, 2 → 0.5, 3 → 0.7, 5 → 0.85, 10 → 0.95
        freq = record.access_count
        freq_score = min(1.0, 1.0 - (1.0 / max(freq, 1)))

        return salience_score + freq_score

    # ─────────────────────────────────────────────────────────────────────────
    # Temporal Clustering (SCN-integrated consolidation)
    # ─────────────────────────────────────────────────────────────────────────

    def sleep_with_clustering(
        self,
        max_per_cluster: int = 3,
    ) -> dict[str, int]:
        """Perform temporal cluster-based sleep consolidation.

        This is the most efficient consolidation method when SCN is connected.
        Instead of evaluating each memory individually, it groups memories by
        temporal cluster (hour, day) and keeps only the best representatives.

        This can reduce 10K memories to ~500 while maintaining full temporal
        coverage.

        Args:
            max_per_cluster: Maximum memories to keep per (hour, day) cluster.
                Default is 3 (best, most accessed, most recent).

        Returns:
            Dict with counts including "clusters_processed".

        Raises:
            RuntimeError: If SCN is not connected.
        """
        if self._scn is None:
            raise RuntimeError("SCN must be connected for cluster-based consolidation")

        with self._rwlock.write():
            results = self._sleep_with_clustering(max_per_cluster)

        # Auto-save AFTER releasing the write lock (same self-deadlock hazard
        # as sleep(): save_with_backup → dump takes a read lock on this
        # non-reentrant RWLock).
        if self.config.auto_save_after_sleep and self.config.persistence_path:
            self._auto_save_after_sleep()

        return results

    def _auto_save_after_sleep(self) -> None:
        """The post-sleep auto-save. A refusal to overwrite a file this store never read (#939) is
        logged at ERROR and does not undo the sleep: the consolidation results still stand, and the
        file on disk is left as it was."""
        from maxim.exceptions import StoreOverwriteRefused

        try:
            self.save_with_backup(self.config.persistence_path)
        except StoreOverwriteRefused as e:
            logger.error("Hippocampus auto-save after sleep refused: %s", e)

    def _sleep_with_clustering(
        self,
        max_per_cluster: int = 3,
    ) -> dict[str, int]:
        """Internal clustering implementation (lock must be held)."""
        from maxim.memory.strategies import TemporalAwareStrategy
        from maxim.memory.types import EpisodicMemory

        if self._scn is None:
            return self._sleep()
        # 2d-2: every consolidation that can remove traces resolves retroactive tags first -- this
        # path removes traces too, so it must not skip what ``_sleep`` does before scoring.
        self._resolve_retro_tags_locked()

        now = time.time()
        results = {
            "compressed": 0,
            "removed": 0,
            "preserved": 0,
            "promoted": 0,
            "clusters_processed": 0,
        }

        # Step 1: Consolidate important memories first
        if self.config.consolidate_during_sleep:
            consolidation_results = self._consolidate()
            results["promoted"] = consolidation_results.get("promoted", 0)

        # Step 2: Get all temporal clusters from SCN
        clusters = self._scn.get_all_clusters()
        results["clusters_processed"] = len(clusters)

        # Step 3: Build strategy for selecting representatives
        base_strategy = self._get_memory_strategy()
        if isinstance(base_strategy, TemporalAwareStrategy):
            strategy = base_strategy
        else:
            strategy = TemporalAwareStrategy(
                scn=self._scn,
                base_strategy=base_strategy,
            )
            strategy.prepare()

        memories_to_remove: list[str] = []
        memories_to_compress: list[str] = []

        # Step 4: Process each cluster
        for (hour, day), cluster_ids in clusters.items():
            if len(cluster_ids) <= max_per_cluster:
                # Small cluster - keep all, evaluate individually
                for memory_id in cluster_ids:
                    record = self._memories.get(memory_id)
                    if record is None:
                        continue

                    score = strategy.score_for_retention(record, now, 0)
                    if record.long_term:
                        score *= self.config.long_term_retention_boost
                        score = min(1.0, score)

                    if score < self.config.retention_threshold:
                        memories_to_remove.append(memory_id)
                    elif score < self.config.compression_threshold:
                        if isinstance(record, EpisodicMemory):
                            if strategy.should_compress(record, now, 0):
                                memories_to_compress.append(memory_id)
                            else:
                                results["preserved"] += 1
                        else:
                            results["preserved"] += 1
                    else:
                        results["preserved"] += 1
                continue

            # Large cluster - select best representatives
            # Score all memories in cluster
            scored: list[tuple[str, float]] = []
            for memory_id in cluster_ids:
                record = self._memories.get(memory_id)
                if record is None:
                    continue

                score = strategy.score_for_retention(record, now, 0)
                if record.long_term:
                    score *= self.config.long_term_retention_boost
                    score = min(1.0, score)

                scored.append((memory_id, score))

            # Sort by score descending
            scored.sort(key=lambda x: x[1], reverse=True)

            # Keep top max_per_cluster, compress/remove the rest
            for i, (memory_id, score) in enumerate(scored):
                record = self._memories.get(memory_id)
                if record is None:
                    continue

                if i < max_per_cluster:
                    # Keep as representative
                    if score < self.config.compression_threshold:
                        if isinstance(record, EpisodicMemory):
                            memories_to_compress.append(memory_id)
                        else:
                            results["preserved"] += 1
                    else:
                        results["preserved"] += 1
                else:
                    # Not a top representative - remove if low score, else compress
                    if score < self.config.retention_threshold:
                        memories_to_remove.append(memory_id)
                    elif isinstance(record, EpisodicMemory):
                        memories_to_compress.append(memory_id)
                    else:
                        # Already compressed, remove
                        memories_to_remove.append(memory_id)

        # Step 5: Handle memories not in any cluster (no temporal signature)
        clustered_ids = set()
        for cluster_ids in clusters.values():
            clustered_ids.update(cluster_ids)

        for memory_id, record in self._memories.items():
            if memory_id in clustered_ids:
                continue

            # No temporal data - use standard evaluation
            score = strategy.score_for_retention(record, now, 0)
            if record.long_term:
                score *= self.config.long_term_retention_boost
                score = min(1.0, score)

            if score < self.config.retention_threshold:
                memories_to_remove.append(memory_id)
            elif score < self.config.compression_threshold:
                if isinstance(record, EpisodicMemory):
                    if strategy.should_compress(record, now, 0):
                        memories_to_compress.append(memory_id)
                    else:
                        results["preserved"] += 1
                else:
                    results["preserved"] += 1
            else:
                results["preserved"] += 1

        # Step 6: Execute compression and removal
        self._execute_disposals(memories_to_compress, memories_to_remove, results)

        # Update stats
        self._stats["consolidations"] = self._stats.get("consolidations", 0) + 1
        self._stats["compressions"] = self._stats.get("compressions", 0) + results["compressed"]
        self._stats["removals"] = self._stats.get("removals", 0) + results["removed"]

        # NOTE: auto-save lives in the public wrapper AFTER the write lock is
        # released (read-lock-under-write self-deadlock — see sleep()).

        logger.info(
            "Cluster consolidation complete: clusters=%d, compressed=%d, removed=%d, preserved=%d",
            results["clusters_processed"],
            results["compressed"],
            results["removed"],
            results["preserved"],
        )

        return results
