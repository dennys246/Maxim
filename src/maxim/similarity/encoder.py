"""Linguistic Encoder — text percept → embedding → EC → ATL substrate path.

P1 implementation. Takes text from a Percept, encodes it into a dense
embedding, routes through EC pattern_complete_or_separate, and activates
or creates the corresponding ATL node.

The encoder is the substrate's "front door" for language input. It runs
alongside (not instead of) the legacy transcript_chunk → prompt path
during the dual-write migration phase.

Embedding model is sentence-transformers (optional dependency via the
``semantic`` extra). Falls back to a bag-of-words hash if
sentence-transformers is not installed — this gives deterministic
behaviour in test environments but won't pass the P1 paraphrase
collapse criterion.
"""

from __future__ import annotations

import json

import hashlib
import math
import logging
from dataclasses import dataclass
from typing import Any
from maxim import _offline
from maxim.utils.logging import log_swallowed_exception

logger = logging.getLogger(__name__)

# Lazy-loaded sentence-transformers model (shared singleton).
_encoder_model: Any = None
_encoder_model_name: str = ""


def loaded_model_identity(model: Any) -> tuple[str | None, str | None]:
    """``(name, snapshot commit)`` read off a loaded SentenceTransformer, or ``(None, None)``.

    The commit is the HF snapshot the weights came from (``config._commit_hash``, equal to the cache's
    ``snapshots/<commit>`` directory), so a pin binds the weights, not just the name (B4 prereq 4, round 1 S5). Any
    shape that does not expose them yields ``None``, which the B4 fence refuses.
    """
    if model is None:
        return None, None
    try:
        config = model[0].auto_model.config
    except (AttributeError, IndexError, KeyError, TypeError):
        return None, None
    name = getattr(config, "_name_or_path", None)
    rev = getattr(config, "_commit_hash", None)
    return (name if isinstance(name, str) and name else None, rev if isinstance(rev, str) and rev else None)


def _get_encoder(model_name: str = "all-mpnet-base-v2") -> Any | None:
    """Lazy-load the sentence-transformers model.

    Returns None if sentence-transformers is not installed.
    Thread-safe: worst case two threads load simultaneously, second
    overwrites first with identical model.
    """
    global _encoder_model, _encoder_model_name
    if _encoder_model is not None and _encoder_model_name == model_name:
        return _encoder_model

    try:
        from sentence_transformers import SentenceTransformer

        _encoder_model = SentenceTransformer(model_name, **_offline.local_files_only_kwargs(SentenceTransformer))
        _encoder_model_name = model_name
        logger.info("LinguisticEncoder loaded model: %s", model_name)
        return _encoder_model
    except ImportError:
        from maxim.utils.optional_deps import warn_optional_fallback

        warn_optional_fallback(
            "sentence_transformers",
            fallback="LinguisticEncoder is using deterministic bag-of-words hash embeddings (lower semantic quality)",
            feature="LinguisticEncoder",
            log=logger,
        )
        return None
    except Exception as e:
        if _offline.is_offline():  # a model it may not fetch: the hash fallback runs, and the run says degraded
            _offline.mark_degraded("similarity.encoder", _offline.load_failure_reason(model_name, e))
        logger.warning("Failed to load encoder model %s: %s", model_name, e)
        return None


def _fallback_embed(text: str, dim: int = 384) -> list[float]:
    """Deterministic bag-of-words fallback embedding.

    Produces a fixed-dimension vector from a SHA-256 hash of sorted
    unique words. Not semantically meaningful — paraphrase collapse
    will NOT work with this. Exists so the substrate pipeline can
    run end-to-end in test environments without sentence-transformers.
    """
    words = sorted(set(text.lower().split()))
    digest = hashlib.sha256(" ".join(words).encode()).digest()
    # Expand digest bytes into floats in [-1, 1]
    vec = []
    for i in range(dim):
        byte_val = digest[i % len(digest)]
        vec.append((byte_val / 127.5) - 1.0)
    return vec


def require_semantic_encoder(model_name: str = "paraphrase-mpnet-base-v2", *, context: str) -> None:
    """Assert that the REAL sentence-transformers model loads (apparatus check).

    ``_fallback_embed`` exists so the substrate pipeline can run end-to-end
    without sentence-transformers, and its own docstring says the vectors are
    "not semantically meaningful — paraphrase collapse will NOT work". That is
    the right behaviour for plumbing and the wrong behaviour for MEASUREMENT:
    a validation sweep running on hash embeddings still produces numbers, and
    those numbers look like a substrate regression rather than a missing model.

    Observed 2026-08-20 (bugs ledger D26): with the weights absent,
    ``test_p1_recognition`` reported "Substrate only beats random by -0.9%,
    need >30pp" — the exact shape of a genuine failure of the project's central
    claim. Nothing distinguished "the substrate is broken" from "the encoder
    never loaded".

    Any code path whose OUTPUT IS EVIDENCE — validation sweeps, calibration
    runs, experiment harnesses — must call this before measuring, so an
    apparatus failure raises instead of being published (apparatus standard S3:
    pathologies get assertions inside the run).

    Args:
        model_name: The model the caller will actually encode with.
        context: What is being measured, echoed in the error so the operator
            knows which run was refused.

    Raises:
        ModelLoadError: The real model is unavailable, naming the reason and
            the two ways to fix it.
    """
    from maxim.exceptions import ModelLoadError

    if _get_encoder(model_name) is not None:
        return

    raise ModelLoadError(
        f"{context}: refusing to measure — the encoder '{model_name}' did not load, so "
        f"embeddings would come from the deterministic hash fallback, which cannot "
        f"represent paraphrase similarity. Any metric produced here would be an artifact "
        f"of the missing model, not a property of the substrate. Fixes, most likely "
        f"first: (1) point HF_HOME at your populated cache — the test suite "
        f"redirects HOME/HF_HOME to a temp root by default, so an installed extra "
        f"and a warm ~/.cache can both be present and still unreachable; "
        f"(2) install the 'semantic' extra; (3) pre-populate the cache, or unset "
        f"HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE to allow a download.",
        model_name=model_name,
    )


@dataclass
class EncoderConfig:
    """Configuration for the LinguisticEncoder."""

    model_name: str = "paraphrase-mpnet-base-v2"
    fallback_dim: int = 384


class LinguisticEncoder:
    """Encodes text percepts into the substrate.

    Coordinates: text → embedding → EC.pattern_complete_or_separate →
    ATL.activate_substrate_node. Populates ``percept.embedding`` and
    ``percept.substrate_node_id``.

    Usage::

        encoder = LinguisticEncoder(ec=ec, atl=atl)
        encoder.encode(percept)
        # percept.embedding and percept.substrate_node_id are now set
    """

    def __init__(
        self,
        ec: Any,
        atl: Any,
        config: EncoderConfig | None = None,
        nac: Any | None = None,
        decomposer: Any | None = None,
    ) -> None:
        self.ec = ec
        self.atl = atl
        self.config = config or EncoderConfig()
        self._nac = nac  # P2: for reward-bias threshold overrides
        self._decomposer = decomposer  # Concept decomposition (optional)
        self._model: Any | None = None
        self._model_loaded = False
        self._using_fallback = False

    def _ensure_model(self) -> None:
        """Ensure the embedding model is loaded (lazy)."""
        if self._model_loaded:
            return
        self._model = _get_encoder(self.config.model_name)
        self._using_fallback = self._model is None
        self._model_loaded = True

    def embed(self, text: str) -> list[float]:
        """Produce a dense embedding for a text string."""
        self._ensure_model()
        if self._model is not None:
            vec = self._model.encode(text, convert_to_numpy=True)
            embedding = vec.tolist()
        else:
            embedding = _fallback_embed(text, dim=self.config.fallback_dim)
        # Artifact stamping (1.1 item 7): record the REALIZED state — the
        # dim is measured on the actual vector, and using_fallback is only
        # knowable here (a 384-dim array could be the fallback OR a real
        # 384-dim model; post-hoc array inspection cannot distinguish).
        # Direct call, not a getattr probe (review fold): every other
        # encoder→EC call in this file is direct and typed, and a silent
        # no-op on an EC-shaped substitute missing the method would ship
        # stamp-less state — the exact leak this feature exists to prevent.
        self.ec.record_encoder_provenance(
            "linguistic",
            {
                "model_name": self.config.model_name,
                "using_fallback": self._using_fallback,
                "embedding_dim": len(embedding),
            },
        )
        return embedding

    def geometry_for(self, embedding: list[float], modality: str) -> str:
        """Gate 2 / D4 geometry tag for text embeddings — PUBLIC.

        Public because a sibling consumer needs it: `bio_enrichment` runs its
        own text recall against the shared EC and had no supported way to ask
        this encoder what space it produces, so it passed no geometry at all
        and silently bypassed the gate-1 guard.

        For text the basis set is the MODEL — swapping models (or silently
        falling back to the hash encoder) produces vectors that are not
        comparable to the old ones even at identical dimension, which is the
        same-dim corruption `_cosine`'s length guard cannot catch.
        """
        return encoding_geometry_tag(
            encoder="linguistic",
            modality=modality,
            model_name=self.config.model_name,
            using_fallback=self._using_fallback,
            embedding_dim=len(embedding),
        )

    def encode(self, percept: Any) -> str | None:
        """Run the full substrate encoding pipeline on a percept.

        Extracts text from ``percept.transcript_chunk`` or
        ``percept.content``, embeds it, routes through EC, and
        activates the ATL node.

        When a decomposer is wired and the modality is ``"text"``,
        breaks the input into concept-level chunks and encodes each
        independently via ``encode_decomposed``. The first node ID
        goes to ``percept.substrate_node_id``; embedding is from the
        first chunk. Non-text modalities bypass decomposition.

        Mutates the percept in-place: sets ``percept.embedding`` and
        ``percept.substrate_node_id``.

        Returns:
            The ATL node ID if encoding succeeded, None if no text
            was available.
        """
        text = percept.transcript_chunk or percept.content
        if not text:
            return None

        from maxim.agents.modality import substrate_modality

        modality = substrate_modality(percept)

        # Concept decomposition path: text modality + decomposer wired
        if self._decomposer is not None and modality == "text":
            agent_id = ""
            if percept.context is not None and hasattr(percept.context, "agent_id"):
                agent_id = percept.context.agent_id or ""
            node_ids = self.encode_decomposed(text, modality, agent_id)
            if node_ids:
                percept.substrate_node_id = node_ids[0]
                # Embedding from the first chunk's text (aligned with substrate_node_id)
                chunks = self._decomposer.extract(text)
                percept.embedding = self.embed(chunks[0].text)
            return node_ids[0] if node_ids else None

        # Standard single-node path (non-text or no decomposer)
        embedding = self.embed(text)
        percept.embedding = embedding

        # EC pattern complete or separate.
        # Note: `is not None` — NAc defines __len__ over causal links, so
        # `if self._nac` is falsy for a fresh NAc with zero links even
        # though it's wired. P2 reward overrides must fire regardless of
        # whether any causal links have been recorded yet.
        threshold_override = self._get_reward_overrides(percept) if self._nac is not None else None
        geometry = self.geometry_for(embedding, modality)
        result = self.ec.pattern_complete_or_separate(
            embedding=embedding,
            modality=modality,
            threshold_override=threshold_override,
            geometry=geometry,
        )

        if result.is_new:
            self.ec.register_substrate_node(result.node_id, embedding, modality, geometry=geometry)

        self.atl.activate_substrate_node(
            node_id=result.node_id,
            text=text,
            substrate_modality=modality,
            embedding_text=text,
        )

        percept.substrate_node_id = result.node_id

        # P2: Update eligibility trace (with temporal anchor for phase-
        # similarity credit — same pattern as encode_decomposed).
        if self._nac is not None:
            agent_id = ""
            if percept.context is not None and hasattr(percept.context, "agent_id"):
                agent_id = percept.context.agent_id or ""
            activation = 1.0 if result.is_new else result.similarity
            temporal_sig = None
            try:
                from maxim.time.temporal_signature import TemporalSignature

                temporal_sig = TemporalSignature.now()
            except Exception:
                log_swallowed_exception()
            self._nac.update_eligibility(agent_id, result.node_id, activation, temporal_sig=temporal_sig)

        logger.debug(
            "Encoded percept → node %s (sim=%.3f, new=%s, mod=%s)",
            result.node_id[:8],
            result.similarity,
            result.is_new,
            modality,
        )

        return result.node_id

    def encode_decomposed(self, text: str, modality: str, agent_id: str = "") -> list[str]:
        """Concept-decomposed encoding: text → chunks → embed each → EC → node IDs.

        If a decomposer is wired and the modality is ``"text"``, breaks
        the input into concept-level chunks (e.g., noun phrases) and
        encodes each independently. Non-text modalities bypass
        decomposition (vision, proprioceptive, SEM inputs should not
        be noun-chunked).

        All returned node IDs should land in the same
        ``CaptureEvent.activated_nodes`` so they co-activate in one
        episode and get Hebbian-bound together.

        After this call, ``self.last_node_relations`` contains a mapping
        from ``frozenset({node_a, node_b})`` → relation type for any
        pairs whose chunks carried relation metadata (Stage 2). Callers
        can pass this to ``CaptureEvent.node_relations``.

        Returns:
            List of substrate node IDs (at least one).
        """
        self.last_node_relations: dict[frozenset[str], str] = {}

        if not text or not text.strip():
            return []

        # Modality gate: decompose text only
        if self._decomposer is not None and modality == "text":
            chunks = self._decomposer.extract(text)
        else:
            from maxim.similarity.decomposer import ConceptChunk

            chunks = [ConceptChunk(text=text, span=(0, len(text)))]

        threshold_override = None
        if self._nac is not None:
            overrides = self._nac.get_threshold_overrides(
                agent_id,
                base_threshold=self.ec.config.pattern_complete_threshold,
            )
            threshold_override = overrides if overrides else None

        node_ids: list[str] = []
        chunk_node_map: list[tuple[Any, str]] = []  # (chunk, node_id) pairs
        for chunk in chunks:
            embedding = self.embed(chunk.text)

            geometry = self.geometry_for(embedding, modality)
            result = self.ec.pattern_complete_or_separate(
                embedding=embedding,
                modality=modality,
                threshold_override=threshold_override,
                geometry=geometry,
            )

            if result.is_new:
                self.ec.register_substrate_node(result.node_id, embedding, modality, geometry=geometry)

            self.atl.activate_substrate_node(
                node_id=result.node_id,
                text=chunk.text,
                substrate_modality=modality,
                embedding_text=chunk.text,
            )

            if self._nac is not None:
                activation = 1.0 if result.is_new else result.similarity
                # Pass TemporalSignature for SCN-coupled eligibility credit.
                # If the fast-decay trace expires before a reward arrives,
                # distribute_reward can still credit this node via temporal
                # similarity (affordance concept transfer).
                temporal_sig = None
                try:
                    from maxim.time.temporal_signature import TemporalSignature

                    temporal_sig = TemporalSignature.now()
                except Exception:
                    log_swallowed_exception()
                self._nac.update_eligibility(agent_id, result.node_id, activation, temporal_sig=temporal_sig)

            node_ids.append(result.node_id)
            chunk_node_map.append((chunk, result.node_id))

            logger.debug(
                "Decomposed chunk '%s' → node %s (sim=%.3f, new=%s, rel=%s)",
                chunk.text[:30],
                result.node_id[:8],
                result.similarity,
                result.is_new,
                chunk.relation,
            )

        # Stage 2: build relation mapping between node pairs.
        # For each pair of chunks that both have relations, the relation
        # on the "dependent" chunk (the one whose relation describes its
        # connection to the head) annotates the edge.
        if len(chunk_node_map) >= 2:
            import itertools

            for (c1, nid1), (c2, nid2) in itertools.combinations(chunk_node_map, 2):
                if nid1 == nid2:
                    continue
                # Use the relation from whichever chunk has one.
                # First non-None wins (c1 preferred by iteration order).
                rel = c1.relation or c2.relation
                if rel is not None:
                    self.last_node_relations[frozenset({nid1, nid2})] = rel

        return node_ids

    def _get_reward_overrides(self, percept: Any) -> dict[str, float] | None:
        """P2: Get per-node threshold overrides from NAc reward bias.

        Returns None if NAc has no reward biases. Otherwise returns
        a dict mapping node_id → adjusted threshold for nodes whose
        reward bias should widen their recognition radius.
        """
        if self._nac is None:
            return None

        # Determine agent_id from percept context
        agent_id = ""
        if percept.context is not None and hasattr(percept.context, "agent_id"):
            agent_id = percept.context.agent_id or ""

        overrides = self._nac.get_threshold_overrides(
            agent_id,
            base_threshold=self.ec.config.pattern_complete_threshold,
        )
        return overrides if overrides else None

    @property
    def using_fallback(self) -> bool:
        """True if using the bag-of-words fallback instead of sentence-transformers."""
        self._ensure_model()
        return self._using_fallback

    def stats(self) -> dict[str, Any]:
        """Return encoder statistics."""
        return {
            "model_name": self.config.model_name,
            "using_fallback": self._using_fallback,
            "model_loaded": self._model_loaded,
        }


# ---------------------------------------------------------------------------
# Sensor encoding — Phase 0 of grounded_language_acquisition.md
# ---------------------------------------------------------------------------


def _stable_basis(name: str, dim: int, salt: str = "") -> list[float]:
    """Deterministic basis vector for a sensor name (+ optional salt).

    Same (name, salt) pair → same basis across processes/machines
    (SHA-256 over ``salt:name``, expanded to ``dim`` floats in [-1, 1]).
    Salt is used by ``_sensor_embed`` to derive two uncorrelated bases
    per sensor — ``low`` and ``high`` — so value changes rotate the
    embedding direction rather than just scaling magnitude.
    """
    keyed = f"{salt}:{name}".encode("utf-8") if salt else name.encode("utf-8")
    seed = hashlib.sha256(keyed).digest()
    out: list[float] = []
    counter = 0
    while len(out) < dim:
        block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        for b in block:
            out.append((b / 127.5) - 1.0)
            if len(out) >= dim:
                break
        counter += 1
    return out


def _normalize_value(value: float, value_range: "tuple[float, float] | None" = None) -> float:
    """Map a sensor value to [0, 1] for low/high basis interpolation.

    **Range-aware path (P1):** when ``value_range = (lo, hi)`` is supplied, maps
    linearly ``(v - lo) / (hi - lo)`` and clamps to ``[0, 1]``. A ``[0, 1]``
    range is the identity (unchanged from legacy). A ``[-1, 1]`` range becomes
    the monotonic ``(v + 1) / 2`` across the WHOLE range — center ``0.0 -> 0.5``,
    left ``< 0.5``, right ``> 0.5`` — so a signed sensor's left / center / right
    stay distinct. **This is what a signed azimuth needs**: the legacy
    range-blind map below folds it (see below).

    **Legacy range-blind fallback:** with no ``value_range`` (existing callers),
    reproduces the pre-P1 bimodal map EXACTLY — ``[-1, 0] -> [0, 0.5]`` via
    ``(v + 1) / 2``, ``[0, 1]`` identity — so those callers are byte-identical.
    But it CANNOT tell a ``[-1, 1]`` sensor's positive half from a ``[0, 1]``
    sensor: ``az = +0.5`` and ``hunger = 0.5`` both map to ``0.5``, and the fold
    at ``0`` collides opposite-signed values (``az = -0.5 -> 0.25`` equals
    ``az = +0.25 -> 0.25``). Supply a range for any ``[-1, 1]`` sensor.

    Values outside the range clip rather than raise — telemetry should never
    crash on a weird sensor reading.
    """
    v = float(value)
    if value_range is not None:
        lo, hi = value_range
        if hi > lo:
            return max(0.0, min(1.0, (v - lo) / (hi - lo)))
        return max(0.0, min(1.0, v))  # degenerate range -> clamp
    # --- legacy range-blind fallback (byte-identical to pre-P1) ---
    if v < -1.0:
        v = -1.0
    elif v > 1.0:
        v = 1.0
    if v < 0.0:
        # [-1, 0] half — remap to [0, 0.5]
        return (v + 1.0) * 0.5
    # [0, 1] half stays as-is for sensors already in that range
    return v if v <= 1.0 else 1.0


def _sensor_embed(
    sensors: dict[str, float],
    ranges: "dict[str, tuple[float, float]] | None" = None,
    dim: int = 384,
    gain_exponent: float | None = None,
) -> list[float]:
    """Hash a ``{sensor_name: value}`` dict into a fixed-dim embedding.

    Each sensor contributes ``(1 - v) * basis_low(name) + v * basis_high(name)``
    to the sum, where ``v = _normalize_value(value, ranges.get(name))`` lives in
    [0, 1] and ``basis_low``/``basis_high`` are two uncorrelated SHA-derived
    bases for the same sensor name. This makes value changes *rotate* the
    embedding direction (rather than just scaling magnitude, which cosine
    similarity ignores) so EC pattern_complete_or_separate can actually tell
    "hunger=0" from "hunger=1".

    ``ranges`` (P1) maps a sensor to its ``(lo, hi)`` range so signed sensors
    (azimuth, thermal on ``[-1, 1]``) normalize monotonically instead of folding.
    A sensor absent from ``ranges`` (or ``ranges=None``) uses the legacy
    range-blind map — byte-identical to pre-P1.

    Geometry sanity check — single-sensor sweep, all other sensors
    fixed at neutral, ``dim=384``:

      ``cos(emb(v=0.0), emb(v=0.7)) ≈ 0.4`` (across the EC threshold)
      ``cos(emb(v=0.0), emb(v=1.0)) ≈ 0.0`` (orthogonal — different concept)

    Cross-sensor (hunger up vs thirst up) gives the orthogonal pattern
    that Phase 0 wants to distinguish.

    ``gain_exponent`` (A4, 1.1.4 — L11's selected mitigation): when set, each
    sensor's contribution is weighted by ``(|v − 0.5| · 2) ** gain_exponent`` —
    a sensor resting at its neutral point contributes NOTHING, one at an
    extreme contributes fully. This is what keeps a single meaningful swing
    visible in a many-sensor sum (the 1/N dilution law dilutes the UNIFORM
    sum; the gain concentrates mass on the sensors that moved). Measured:
    bake-off arm A4 scores 1.00/1.00/1.00 from N=30 up at the UNCHANGED 0.85
    threshold — and stability 0.62 at N=6, so it is a many-sensor tool, WRONG
    for a six-drive body (see `docs/limits/l11_sensor_dilution.md` §Bake-off
    + the N=6/8 rows). The neutral point is the literal normalized 0.5 (range
    midpoint), exactly as measured — there is no set-point plumbing here, and
    an unmeasured set-point-aware variant must not be improvised (plan
    decision D1). ``None`` (default) is byte-identical to the pre-A4 sum.

    Empty dict short-circuits to the zero vector — and so does a gained call
    whose sensors ALL rest at neutral (every weight 0). Callers must treat a
    zero vector as "nothing to encode" (``SensorEncoder.encode_sensors``
    returns ``None`` for it, plan decision D2).
    """
    vec = [0.0] * dim
    if not sensors:
        return vec
    for name in sorted(sensors):  # deterministic ordering
        vr = ranges.get(name) if ranges else None
        v = _normalize_value(sensors[name], vr)
        w = 1.0 if gain_exponent is None else (abs(v - 0.5) * 2.0) ** gain_exponent
        if w == 0.0:
            continue
        basis_low = _stable_basis(name, dim, salt="low")
        basis_high = _stable_basis(name, dim, salt="high")
        for i in range(dim):
            vec[i] += w * ((1.0 - v) * basis_low[i] + v * basis_high[i])
    return vec


def sensor_geometry_fields(
    *,
    modality: str,
    declared_sensors: "list[str] | None",
    declared_ranges: "dict[str, tuple[float, float]] | None",
    embedding_dim: int,
    gain: float | None,
) -> dict[str, Any]:
    """The ONE derivation of a sensor node's geometry-tag fields (D66 obligation discharged).

    ``encode_sensors`` (live) and ``EntorhinalCortex._migrate_legacy_geometries`` (the D66
    migrate half) both build their tag through this function, so the two sites cannot drift
    — the risk ``ec.py`` recorded when ``gain`` was added to one site and not the other.

    Fields: ``encoder``/``modality``/``declared_sensors``/``normalization``/``embedding_dim``
    always; ``gain`` only when a gain applies (an ungained modality's tag is byte-identical to
    pre-A4, pinned by the golden); and, ONLY under gain, ``ranges`` — the declared range VALUES,
    float-normalised so ``[0, 20]`` and ``[0.0, 20.0]`` are one space. A range is part of the
    ``v → contribution`` map, so a re-declaration is a same-dimension space change the tag must
    see: ``saturation`` ``[0,10] → [0,20]`` (#726) changed every saturation reading's position on
    its bases while the tag stayed identical, and persisted world nodes silently pattern-completed
    across it. Scoped to gained modalities (2026-09-16 H2, Option A): that is where a wrong rest
    is a full-weight constant and where the hole was walked through; an ungained range
    re-declaration keeps the hole and is the recorded trigger for widening the scope.

    Under gain with no declared ranges the field is simply absent (a range-blind gained encode
    is a distinct space by its ``normalization`` already). A caller migrating a GAINED node from
    provenance must pass the RECORDED ranges — never guess them — or not migrate at all.
    """
    ranges_norm: dict[str, list[float]] | None = None
    if declared_ranges:
        # Validated HERE, once, for every caller: lists from JSON or tuples from the body walk
        # alike; a malformed entry raises (a DECLARATION error is loud — unlike a weird reading,
        # which `_normalize_value` clips); zeros are sign-normalised (`-0.0` and `0.0` are one
        # space); and when `declared_sensors` is also given it must name the same set — two
        # inputs for one fact must not disagree inside the one helper.
        ranges_norm = {}
        for name, value in sorted(declared_ranges.items()):
            try:
                lo, hi = value
                lo_f, hi_f = float(lo) + 0.0, float(hi) + 0.0
            except (TypeError, ValueError) as exc:
                raise ValueError(f"declared range for {name!r} must be [lo, hi], got {value!r}") from exc
            if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
                raise ValueError(f"declared range for {name!r} must be finite, got {value!r}")
            ranges_norm[str(name)] = [lo_f, hi_f]
        if declared_sensors is not None and set(map(str, declared_sensors)) != set(ranges_norm):
            raise ValueError(
                f"declared_sensors {sorted(map(str, declared_sensors))} != declared_ranges keys {sorted(ranges_norm)}"
            )
        declared_sensors = sorted(ranges_norm)
    fields: dict[str, Any] = {
        "encoder": "sensor",
        "modality": modality,
        "declared_sensors": sorted(declared_sensors) if declared_sensors else None,
        "normalization": "range-aware" if declared_sensors else "range-blind",
        "embedding_dim": embedding_dim,
    }
    if gain is not None:
        # float() normalizes the format: a config carrying int 3 and one carrying 3.0 are the
        # SAME space and must produce the SAME tag ("p3.0"), or same-space nodes mutually skip.
        fields["gain"] = f"p{float(gain)}"
        if ranges_norm:
            fields["ranges"] = ranges_norm
    return fields


def encoding_geometry_tag(**fields: Any) -> str:
    """A short stable id for the ENCODING SPACE a vector was produced in.

    Gate 2 / D4. ``_cosine`` already refuses a dimension mismatch — vectors of
    different length come from different spaces. The hole that guard cannot
    see is a **same-dimension** geometry change: a place code adds sensor
    names, so ``_sensor_embed`` sums a different set of bases while keeping
    ``dim=384`` and the same ``"audio"`` modality tag. Old- and new-geometry
    nodes then merge whenever the partial cosine clears the threshold, counts
    and contributors inflate, and because ``audio`` is a frozen-centroid
    modality the centroid never moves — so nothing is observably wrong.

    What makes two vectors comparable is the basis set and how values were
    mapped onto it, NOT the vector length. For ``_sensor_embed`` that is the
    sensor-name set (each name contributes ``stable_basis(f"{name}:low")`` and
    ``:high``) plus the normalization mode; for text it is the model. Those
    fields are exactly what the encoders already stamp into
    ``encoder_provenance``, so this derives the tag rather than inventing a
    parallel record.

    Hashed with :func:`stable_hash_32` because the tag is persisted and
    compared across processes — builtin ``hash()`` would make it
    permanently unmatchable (see the stable-hash invariant).
    """
    from maxim.utils.seeding import stable_hash_32

    canonical = json.dumps(
        {k: (sorted(v) if isinstance(v, (list, tuple, set)) else v) for k, v in sorted(fields.items())},
        sort_keys=True,
        default=str,
    )
    return f"g{stable_hash_32(canonical):08x}"


@dataclass
class SensorEncoderConfig:
    """Configuration for SensorEncoder."""

    embedding_dim: int = 384
    # Skip re-encoding when no sensor has moved by at least this much
    # since the last firing. Phase 0 perf optimization — without it,
    # EC.pattern_complete_or_separate scans every node every tick. The
    # default is conservative (5% of a [0,1] drive range).
    min_delta: float = 0.05
    # Cosine-similarity threshold for the interoception modality.
    # Higher than EC.pattern_complete_threshold (0.44, tuned for
    # paraphrase-mpnet text embeddings) because the SHA-derived
    # low/high bases produce embeddings where a single-sensor swing
    # from 0→1 still leaves cos≈0.83 with the baseline (the other
    # sensors share bases). 0.85 lets multi-sensor pattern shifts
    # form new clusters while drift within a single sensor pattern-
    # completes onto an existing node. Phase 0+ work will retune
    # this once we have cluster-purity data from a Roy run.
    pattern_threshold: float = 0.85
    # A4 nonlinear gain (1.1.4, L11's selected mitigation): weight each
    # sensor's contribution by (|v-0.5|*2)**gain_exponent so a sensor at
    # rest is silent and a moved one dominates the sum. Applied ONLY to
    # modalities in `gain_modalities`, at the UNCHANGED pattern_threshold
    # (arm A5 — gain + moved threshold — collapsed to 0.00 stability;
    # never combine). Membership is measured, not assumed:
    #   world          GAINED — the large-N channel (a Minecraft body is
    #                  ~50 sensors; A4 is 1.00/1.00/1.00 from N=30 up)
    #   interoception  UNGAINED — at its actual scale (N=6) A4's
    #                  stability COLLAPSES 0.97 -> 0.62 (noise separates,
    #                  churning cluster identity for existing drive
    #                  states), it loses to A1 (0.62 vs 0.88 primary) and
    #                  allocates 21x the clusters; every EARNED row rides
    #                  on the ungained space. (On the frozen primary A4
    #                  still beats A0's 0.37 — the grounds are the
    #                  stability collapse + re-stale cost, not "worse
    #                  than shipping".) Bake-off N=6/8 rows
    #   audio          UNGAINED — gain over the place code degrades
    #                  jitter-stability (1.000 -> 0.957) and buys
    #                  nothing; a gained raw azimuth would zero-vector
    #                  the CENTERED reading, deleting the "sound dead
    #                  ahead" cluster the operant results key on
    # Flipping a modality in is a GEOMETRY change (the tag moves) and a
    # graduation-trigger event — measure first, like these were.
    gain_exponent: float = 3.0
    gain_modalities: frozenset[str] = frozenset({"world"})


class SensorEncoder:
    """Hashes ``{sensor_name: value}`` dicts into the substrate.

    The substrate's "front door" for non-linguistic input. Mirrors the
    contract of :class:`LinguisticEncoder` (route through EC pattern
    completion, optionally update NAc eligibility), but takes a sensor
    dict rather than a percept and tags embeddings with the
    ``"interoception"`` modality so they don't collide with text/vision
    in EC's per-modality similarity scan.

    Modality choice — ``"interoception"``: the cradle drives this is
    built for (hunger, thirst, core_temperature, arms.thermal,
    arms.pressure, head.thermal) are all interoceptive. The biological
    term matches :class:`SensoryModality.INTEROCEPTION` in
    ``maxim.agents.modality``. A future ``"sensor"`` umbrella tag for
    exteroceptive surfaces (vision-as-pattern, audio-as-pattern) is a
    separate concern; keeping interoception distinct prevents the two
    cluster spaces from polluting each other when both encoders run
    side by side.

    Pattern of use (Phase 0 — substrate-primary AUT):

        encoder = SensorEncoder(ec=ec, atl=atl, nac=nac)
        encoder.encode_sensors(
            agent_id="cradle_infant",
            sensors={"hunger": 0.65, "core_temperature": -0.1, ...},
        )

    Returns the EC node ID the sensor pattern resolved to (existing or
    new). When ``min_delta`` gates the call, returns the previously
    resolved node ID without touching EC.
    """

    def __init__(
        self,
        *,
        ec: Any,
        atl: Any | None = None,
        nac: Any | None = None,
        config: SensorEncoderConfig | None = None,
    ) -> None:
        self.ec = ec
        self.atl = atl
        self._nac = nac
        self.config = config or SensorEncoderConfig()
        self._last_sensors: dict[tuple[str, str], dict[str, float]] = {}  # per (agent_id, modality)
        self._last_node_id: dict[tuple[str, str], str] = {}  # per (agent_id, modality)
        self._last_margin: dict[tuple[str, str], float] = {}  # per (agent_id, modality), issue #786
        # Ranges identity per stash key (executor-lens review, artifact
        # stamping): the delta gate keyed on VALUES only, so a caller
        # switching ranges (range-blind → range-aware — exactly the P1
        # calibration event) while sensor values sat still was gated out:
        # the STALE node id came back even though the embedding function
        # had changed, and the provenance stamp never saw the mode flip.
        self._last_ranges: dict[tuple[str, str], "dict[str, tuple[float, float]] | None"] = {}
        # Stash keys whose LAST encode was the D2 designed-rest branch (a
        # gained body at neutral): the loop's no-cluster WARNING consults
        # this to log designed rest at debug instead (plan §PR 3 seam note).
        self._designed_rest: set[tuple[str, str]] = set()

    def encode_sensors(
        self,
        *,
        agent_id: str,
        sensors: dict[str, float],
        modality: str = "interoception",
        ranges: "dict[str, tuple[float, float]] | None" = None,
    ) -> str | None:
        """Encode the current sensor reading; return EC node ID.

        Args:
            agent_id: Per-agent stash key for delta tracking and NAc
                eligibility updates. Empty string is permitted but the
                delta gate becomes process-global instead of per-agent.
            sensors: ``{sensor_name: float_value}`` snapshot. Empty
                dict short-circuits and returns None.
            modality: EC substrate modality tag for the encoded node.
                Defaults to ``"interoception"`` (the cradle drive path —
                existing callers are byte-identical). Exteroceptive
                sensors pass a distinct tag (e.g. ``"audio"`` for sound
                localization) so their nodes form a separate within-modality
                cluster space and inherit the right centroid policy (audio
                is frozen-centroid by default, like interoception — see
                ``ECConfig.frozen_centroid_modalities`` and
                ``docs/plans/deferred/perception_pipeline_placement.md`` Q5).
            ranges: (P1) ``{sensor_name: (lo, hi)}`` per-sensor value range so
                signed sensors (azimuth / thermal on ``[-1, 1]``) normalize
                MONOTONICALLY instead of folding (left / center / right stay
                distinct EC clusters). A sensor absent from ``ranges`` (or
                ``ranges=None``) uses the legacy range-blind map — byte-identical
                to pre-P1, so callers that don't pass ranges are unchanged. A
                ``[0, 1]`` range is the identity, also unchanged. Supply ranges
                for any ``[-1, 1]`` sensor whose SIGN must be preserved.

        Returns:
            The EC node ID the pattern resolved to, or ``None`` when
            the input is empty.
        """
        if not sensors:
            return None

        # Delta gate — skip EC scan when nothing has moved enough.
        # Keyed per (agent_id, modality) so an agent encoding multiple
        # modalities through one SensorEncoder (e.g. interoception drives +
        # audio localization) cannot conflate delta stashes across
        # modalities — the per-agent-stash footgun from CLAUDE.md.
        stash_key = (agent_id, modality)
        prev = self._last_sensors.get(stash_key)
        # The gate bypasses only when BOTH values and ranges identity are
        # unchanged: a ranges flip changes the embedding function itself,
        # so returning the cached node would hand back a node computed
        # under a different normalization (and hide the flip from the
        # provenance stamp).
        if (
            prev is not None
            and self._max_delta(prev, sensors) < self.config.min_delta
            and self._last_ranges.get(stash_key) == ranges
        ):
            # No scan happened, so there is no margin for THIS call. Dropping the stash makes
            # `last_encode_margin` return None ("not measured") rather than silently handing back
            # the previous scan's number as if it described this one (issue #786).
            self._last_margin.pop(stash_key, None)
            return self._last_node_id.get(stash_key)

        # A4 (1.1.4): per-modality nonlinear gain — see SensorEncoderConfig
        # for the measured membership rationale. `None` keeps ungained
        # modalities byte-identical to pre-A4 (their geometry tags must not
        # move — pinned by tests).
        applied_gain: float | None = self.config.gain_exponent if modality in self.config.gain_modalities else None
        embedding = _sensor_embed(
            sensors,
            ranges=ranges,
            dim=self.config.embedding_dim,
            gain_exponent=applied_gain,
        )
        if applied_gain is not None and all(x == 0.0 for x in embedding):
            # D2: a gained body resting AT neutral embeds to the zero vector —
            # cosine against it is degenerate, and "a body at rest encodes
            # nothing" is the same principle as the gain itself. Stash the
            # reading so the delta gate engages (returning the cached None
            # via _last_node_id.get), but drop any stale node id.
            self._last_sensors[stash_key] = dict(sensors)
            self._last_node_id.pop(stash_key, None)
            self._last_ranges[stash_key] = dict(ranges) if ranges else None
            # PR 3 seam obligation (plan §PR 3): the agent loop's per-channel
            # "yielded no cluster" WARNING must be able to tell DESIGNED rest
            # from an encode failure — record which this was.
            self._designed_rest.add(stash_key)
            logger.debug(
                "SensorEncoder: %s reading rests at neutral under gain — nothing to encode",
                modality,
            )
            return None
        self._designed_rest.discard(stash_key)

        # Artifact stamping (1.1 item 7): the sensor-NAME SET and the
        # normalization mode are part of the embedding's identity —
        # `_sensor_embed` sums a SHA basis per name, and range-aware vs
        # range-blind `_normalize_value` are different functions. A bundle
        # missing this stamp lets a range-blind-folded azimuth cluster
        # circulate as if comparable to a range-aware one. Per-sensor
        # granularity: a call may range only SOME sensors, so the mode is
        # recorded as mixed when the ranges dict doesn't cover the set.
        # SCOPE (stated deferral, fabric-plan Stage 4): the RANGE VALUES /
        # units bullet ("a raw-unit range with normalized values is worse
        # than the fold") and body-YAML-derived declarative fields are NOT
        # covered by this pull-forward — they land with the Stage-4
        # projection artifact in 1.3. This stamp records WHETHER ranges
        # were applied, not whether they were the right ranges.
        if not ranges:
            mode = "range-blind"
        elif all(name in ranges for name in sensors):
            mode = "range-aware"
        else:
            mode = "range-partial"
        declared = sorted(ranges) if ranges else None
        self.ec.record_encoder_provenance(
            f"sensor:{modality}",
            {
                "embedding_dim": len(embedding),
                "sensor_names": sorted(sensors.keys()),
                "normalization": mode,
                # D66. `sensor_names` is the READING (state-dependent, and
                # accumulated here as a union), which is NOT what the geometry
                # tag hashes — so a file stamped only with it cannot have its
                # tag reconstructed at load. Recording the DECLARED set makes
                # the migration possible for files written from here on;
                # files written before this cannot be migrated and must be
                # re-encoded, which the load-time warning says explicitly.
                "declared_sensors": declared,
                # H2 (2026-09-16): the declared range VALUES, so the D66 migrate
                # half can re-derive a GAINED tag (which carries them) instead of
                # guessing. Merge rule in `record_encoder_provenance`: last-write,
                # and a session that changes them mid-way is flagged mixed.
                "declared_ranges": (
                    {str(n): [float(lo) + 0.0, float(hi) + 0.0] for n, (lo, hi) in sorted(ranges.items())}
                    if ranges
                    else None
                ),
                # A4: the applied gain is part of the embedding's identity —
                # None for ungained modalities (pre-A4-identical space).
                "gain_exponent": applied_gain,
            },
        )

        # Gate 2 / D4: the sensor-name set IS the basis set (`_sensor_embed`
        # sums `stable_basis(f"{name}:low")` / `:high` per sensor), and the
        # normalization mode decides how values map onto it. A place code that
        # adds sensor names changes the space while keeping dim and modality,
        # which is precisely the merge corruption the dimension guard cannot see.
        # The tag must name the SPACE, not the SAMPLE. Keying it on
        # `sensors.keys()` was wrong and the bio-fidelity lens measured the
        # consequence: `substrate_proposal._read_drive_states` emits `cold` only while
        # a thermal drive is outside its comfort band
        # (`drives.setdefault("cold", cold_need)`), so a warm infant and a cold
        # one hashed to DIFFERENT geometries and their interoception clusters
        # became mutually unreachable — a contingency learned while warm is
        # invisible the moment the body gets cold, which is exactly when the
        # corrective affordance should be salient. The warning fired in both
        # directions on routine thermoregulation.
        #
        # `ranges` comes from the body walk (`_read_drive_ranges` /
        # `_read_exteroceptive_ranges`), so its KEY SET is what the body
        # declares rather than what happened to be above threshold this tick.
        # A place code adds declared sensors and moves the tag (D4's case); a
        # drive crossing a comfort band does not. Derived needs like `cold`
        # carry no range entry and so cannot perturb it.
        #
        # With no ranges there is no declared set to name, and the
        # `range-blind` mode below already records that difference, so
        # `sensor_names` is omitted rather than filled in from the sample.
        # `mode` above is the PROVENANCE stamp and keeps its documented
        # meaning (it reports "range-partial" when the ranges dict does not
        # cover the reading — a genuine finding worth recording). It must NOT
        # feed the geometry tag: an undeclared derived sensor appearing flips
        # it range-aware -> range-partial, so it is state-dependent for the
        # same reason the key set was, and both axes moved on one thermal
        # event. The SPACE's normalization is a property of the declared set,
        # which is range-covered by construction.
        # A4: a gained modality is a DIFFERENT SPACE at the same dimension —
        # exactly the same-dim hole the tag exists to close — so the applied
        # exponent enters the tag. The field is added ONLY when gain applies:
        # an ungained modality's tag stays byte-identical to pre-A4 (adding
        # `gain="linear"` would gratuitously re-stale every existing node's
        # tag for a space that did not change). Pinned by tests.
        # H2 (2026-09-16): ONE helper derives the fields here and in the D66
        # migrate half; under gain it also carries the declared range VALUES
        # (a range re-declaration is a same-dimension space change — the
        # `saturation` [0,10]→[0,20] hole). See `sensor_geometry_fields`.
        geometry = encoding_geometry_tag(
            **sensor_geometry_fields(
                modality=modality,
                declared_sensors=declared,
                declared_ranges=ranges,
                embedding_dim=len(embedding),
                gain=applied_gain,
            )
        )
        result = self.ec.pattern_complete_or_separate(
            embedding=embedding,
            modality=modality,
            threshold=self.config.pattern_threshold,
            geometry=geometry,
        )
        if result.is_new:
            self.ec.register_substrate_node(result.node_id, embedding, modality, geometry=geometry)

        # ATL activation gives the node a human-readable label so
        # operator tooling that pages through EC nodes sees the
        # sensor snapshot rather than an opaque UUID. The label is
        # not used for substrate matching — the embedding is.
        if self.atl is not None:
            label = self._format_label(sensors)
            try:
                self.atl.activate_substrate_node(
                    node_id=result.node_id,
                    text=label,
                    substrate_modality=modality,
                    embedding_text=label,
                )
            except Exception:
                logger.debug("SensorEncoder: ATL activation raised", exc_info=True)

        # NAc eligibility update — same shape as LinguisticEncoder so
        # downstream temporal-credit machinery treats sensor-pattern
        # nodes uniformly with text-pattern nodes once Phase 0+ wires
        # reward distribution into them.
        if self._nac is not None:
            try:
                from maxim.time.temporal_signature import TemporalSignature

                temporal_sig = TemporalSignature.now()
            except Exception:
                temporal_sig = None
            try:
                activation = 1.0 if result.is_new else result.similarity
                self._nac.update_eligibility(
                    agent_id,
                    result.node_id,
                    activation,
                    temporal_sig=temporal_sig,
                )
            except Exception:
                logger.debug("SensorEncoder: NAc.update_eligibility raised", exc_info=True)

        self._last_sensors[stash_key] = dict(sensors)
        self._last_node_id[stash_key] = result.node_id
        self._last_ranges[stash_key] = dict(ranges) if ranges else None
        # The MARGIN this encode resolved by (issue #786) — stashed the same per-(agent, modality)
        # way `last_encode_was_designed_rest` already is, so no signature and no hot path moves.
        # Read-only: nothing decides on it.
        self._last_margin[stash_key] = result.best_similarity

        logger.debug(
            "Encoded sensor pattern → node %s (sim=%.3f, new=%s, sensors=%d)",
            result.node_id[:8],
            result.similarity,
            result.is_new,
            len(sensors),
        )

        return result.node_id

    def last_encode_margin(self, *, agent_id: str, modality: str) -> float | None:
        """The best COMPARABLE similarity the most recent ``encode_sensors`` for this
        (agent, modality) saw — the match margin, whatever the threshold did with it.

        ``None`` when this pair has not encoded yet, or when the most recent call was bypassed by
        the ``min_delta`` gate (no scan ran, so no margin exists for it — the cached node is still
        returned); ``-1.0`` when there was nothing comparable
        to score against, which is different from "scored 0.0". On a completion it equals the
        similarity that earned the node; on a separation it is the score the reading separated BY,
        which the node id alone cannot express. READ-ONLY instrumentation (issue #786).
        """
        return self._last_margin.get((agent_id or "", modality))

    def last_encode_was_designed_rest(self, *, agent_id: str, modality: str) -> bool:
        """True when the most recent ``encode_sensors`` for this (agent,
        modality) returned ``None`` BY DESIGN — the D2 gained-body-at-rest
        branch — rather than through a failure. The agent loop consults this
        so designed rest logs at debug while a genuine no-cluster outcome
        keeps its WARNING (plan §PR 3 seam note). Repeat rest ticks short-
        circuit through the delta gate without re-entering the D2 branch;
        the flag deliberately persists until the next real encode."""
        return (agent_id, modality) in self._designed_rest

    @staticmethod
    def _max_delta(a: dict[str, float], b: dict[str, float]) -> float:
        """Largest absolute change across the union of keys."""
        keys = set(a) | set(b)
        return max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys), default=0.0)

    @staticmethod
    def _format_label(sensors: dict[str, float]) -> str:
        """Human-readable label for ATL display only; not used for matching."""
        parts = [f"{name}={value:.2f}" for name, value in sorted(sensors.items())]
        return "sensors:" + ",".join(parts)
