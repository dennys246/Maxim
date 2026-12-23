"""Causal link data structures for NAc.

Represents learned causal relationships between events and outcomes.

Bio-mapping: MECHANISM (Rescorla-Wagner value learning). ``update_prediction_rw``
implements the delta rule ``dV = alpha * (R - V)`` with a novelty-adaptive
learning rate, and ``last_rpe`` is the genuine single-trial reward-prediction
error magnitude ``|R - V|``. NOT implemented: temporal-difference bootstrapping
(no gamma*V(s') term, no value chaining across states).
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
import threading
from enum import Enum
from typing import Any


_log = logging.getLogger(__name__)


def hash_link_context(context: dict[str, Any]) -> str:
    """The context component of a link's identity (NAc's ``_hash_context``)."""
    sorted_items = sorted(context.items())
    return hashlib.sha256(str(sorted_items).encode()).hexdigest()[:8]


def causal_link_id(event_signature: str, outcome_signature: str, context_hash: str) -> str:
    """A link's id: its event signature, outcome signature and context hash (NAc's
    ``_generate_link_id``). One definition, shared with the hivemind merge (#913), so a merged link's id
    is the id NAc itself would give it."""
    combined = f"{event_signature}:{outcome_signature}:{context_hash}"
    return hashlib.sha256(combined.encode()).hexdigest()[:16]


def bound_predicted_value(value: float, *, where: str) -> float:
    """The Rescorla-Wagner value ``V`` lives in ``[0, 1]`` (``R`` is 0 / 0.5 / 1), so ``|R - V|``
    -- the surprise a capture records -- never exceeds 1. The one place a value is brought back
    into range, loudly: hivemind used to accept ``[-1, 1]``, which let one imported link make a
    surprise of up to 2 (found by the memory-strength Phase 2b review).
    """
    if value is None:  # an explicit null in a persisted link: the neutral prior, said out loud
        _log.warning("causal link predicted_value is null at %s; using the neutral prior 0.5", where)
        return 0.5
    v = float(value)
    bounded = min(1.0, max(0.0, v))
    if bounded != v:
        _log.warning("causal link predicted_value %r at %s bounded to %r (must be in [0, 1])", v, where, bounded)
    return bounded


class Valence(Enum):
    """Outcome quality classification."""

    POSITIVE = "positive"  # Goal achieved, user satisfied, success
    NEGATIVE = "negative"  # Error, failure, user frustrated
    NEUTRAL = "neutral"  # Expected outcome, no strong signal
    UNKNOWN = "unknown"  # Not yet classified


# Canonical reward-value mapping. Reused by Welford online variance
# (Wire 1) and by ``CausalLink.update_prediction_rw``. Unknown/neutral
# midpoint (0.5) matches the Rescorla-Wagner prior; binary {0, 1}
# success/failure makes Bernoulli variance the natural risk metric.
_VALENCE_TO_REWARD: dict[Valence, float] = {
    Valence.POSITIVE: 1.0,
    Valence.NEGATIVE: 0.0,
    Valence.NEUTRAL: 0.5,
    Valence.UNKNOWN: 0.5,
}


@dataclass(frozen=True, slots=True)
class TemporalDelta:
    """Learned temporal relationship between event and outcome.

    Rather than fixed delays, we learn the distribution of observed
    delays to enable flexible temporal predictions.

    Forward-compat (CC3, 1.0): defaults to an empty tuple so the
    constructor stays callable without arguments — adding additive
    fields at the end with defaults is non-breaking. Persisted
    indirectly via :class:`CausalLink.to_dict`.
    """

    observed_deltas: tuple[float, ...] = ()  # All observed delays (seconds)

    @property
    def mean(self) -> float:
        """Average observed delay."""
        if not self.observed_deltas:
            return 0.0
        return sum(self.observed_deltas) / len(self.observed_deltas)

    @property
    def min(self) -> float:
        """Fastest observed delay."""
        return min(self.observed_deltas) if self.observed_deltas else 0.0

    @property
    def max(self) -> float:
        """Slowest observed delay."""
        return max(self.observed_deltas) if self.observed_deltas else 0.0

    @property
    def variance(self) -> float:
        """Variance in observed delays (high = unpredictable timing)."""
        if len(self.observed_deltas) < 2:
            return 0.0
        mean = self.mean
        return sum((d - mean) ** 2 for d in self.observed_deltas) / len(self.observed_deltas)

    def add_observation(self, delta: float) -> TemporalDelta:
        """Return new TemporalDelta with added observation."""
        # Keep last 100 observations to prevent unbounded growth
        observations = list(self.observed_deltas)[-99:] + [delta]
        return TemporalDelta(observed_deltas=tuple(observations))

    def predict_delay(self, confidence_interval: float = 0.8) -> tuple[float, float, float]:
        """Predict expected delay with confidence bounds.

        Args:
            confidence_interval: Confidence level (0.0-1.0)

        Returns:
            Tuple of (expected_delay, lower_bound, upper_bound)
        """
        if not self.observed_deltas:
            return (0.0, 0.0, 0.0)

        sorted_deltas = sorted(self.observed_deltas)
        n = len(sorted_deltas)

        # Use percentiles for confidence bounds
        lower_idx = int((1 - confidence_interval) / 2 * n)
        upper_idx = int((1 + confidence_interval) / 2 * n) - 1

        return (
            self.mean,
            sorted_deltas[max(0, lower_idx)],
            sorted_deltas[min(n - 1, upper_idx)],
        )

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {"observed_deltas": list(self.observed_deltas)}

    @classmethod
    def from_dict(cls, data: dict) -> TemporalDelta:
        """Deserialize from dictionary."""
        return cls(observed_deltas=tuple(data.get("observed_deltas", [])))


@dataclass
class CausalLink:
    """A learned causal relationship between an event and an outcome.

    Events can be:
    - Tool executions (tool_name + params hash)
    - User inputs (intent classification)
    - Temporal events (SCN-triggered)
    - Environmental changes (state transitions)

    Outcomes can be:
    - Tool results (success/failure + output classification)
    - User responses (satisfaction signals)
    - State changes (mode transitions)
    - Follow-up events (subsequent actions)

    Attributes:
        id: Unique link identifier
        event_type: Category of event
        event_signature: Hashable identifier for the event
        event_context: Context when event occurred
        outcome_type: Category of outcome
        outcome_signature: Hashable identifier for the outcome
        outcome_valence: Quality of outcome
        temporal_delta: Learned delay distribution
        predicted_value: Rescorla-Wagner prediction (0.0-1.0)
        observation_count: How many times observed
        confidence: Confidence in this link (0.0-1.0)
        last_observed: Timestamp of last observation
        memory_ids: Hippocampus memory IDs where observed

    Wire 1 architecture (release_0_9_1.md Stage 4): outcome-reward
    variance lives on ``NAc._event_outcome_welford`` keyed by
    ``(agent_id, event_signature)``, NOT on this class. The split is
    structural: ``_generate_link_id`` makes ``outcome_signature`` part
    of the link key (and ``outcome_signature`` embeds valence), so each
    ``(event_sig, outcome_valence)`` pair allocates a separate
    ``CausalLink``. Reward variance per individual link is therefore
    always 0 for binary success/failure observations — the "is this
    tool reliable" signal Wire 1 surfaces requires variance over the
    cross-link outcome distribution, which is the NAc-level
    aggregation. The earlier plan draft placed variance on
    ``CausalLink``; per the no-band-aid-fixes rule the architecture
    moved one level up to the place where the statistic carries signal.
    See ``NAc._event_outcome_welford`` and CLAUDE.md "Key-embedded
    values produce structurally-degenerate statistics" for the
    generalised lesson.
    """

    id: str

    # Event identification (what triggered this)
    event_type: str  # "tool", "user_input", "temporal", "state_change"
    event_signature: str  # Hashable identifier for the event type
    event_context: dict[str, Any]  # Context when event occurred

    # Outcome identification (what resulted)
    outcome_type: str  # "tool_result", "user_response", "state_change", "followup"
    outcome_signature: str  # Hashable identifier for the outcome type
    outcome_valence: Valence  # Was it positive/negative/neutral?

    # Temporal learning (flexible delays)
    temporal_delta: TemporalDelta  # Learned delay distribution

    # Rescorla-Wagner prediction
    predicted_value: float = 0.5  # V - expected outcome (0=negative, 1=positive)
    prediction_history: list[float] = field(default_factory=list)  # Track V over time

    # Confidence tracking
    observation_count: int = 0  # How many times observed
    confidence: float = 0.5  # 0.0-1.0 (increases with observations)
    last_observed: float = field(default_factory=time.time)

    # Hippocampus integration
    memory_ids: list[str] = field(default_factory=list)  # Episodes where observed

    # Context sensitivity (same event, different context → different outcome)
    context_factors: dict[str, float] = field(default_factory=dict)

    # Most recent Rescorla-Wagner prediction error magnitude (set by update_prediction_rw)
    last_rpe: float | None = None

    # P2: Percept trace snapshots that were active when this link was
    # observed. Enables reward attribution back to specific substrate nodes.
    percept_refs: tuple[Any, ...] = ()  # tuple[TraceSnapshot, ...]

    # Provenance: True when this link was learned from imagined (session-scoped) entities.
    # On entity discard, imagined links get 0.5x confidence decay (partial learning).
    imagined: bool = False

    # Hivemind shareability (v1_refinement.md §B5): source instance ID for the
    # single contributor that originally learned this link. ``"local"`` for
    # links learned on this Maxim; an opaque identifier (e.g. ``"oasis-abc123"``)
    # for links imported from a substrate bundle of a single contributor.
    source: str = "local"

    # Hivemind shareability: substrate domain tag scoping which bundles this
    # link participates in (``"combat"``, ``"cooking"``, ``"medical"``, ...).
    # ``None`` means undomained / generic.
    domain: str | None = None

    # Hivemind shareability: full contributor set for fan-in links. Empty
    # tuple ``()`` means single-contributor (source is the sole contributor).
    # Populated by PR B's ``nac.merge()`` Bayesian aggregation: when links
    # from contributors A + B aggregate into one link, ``source`` becomes
    # ``"consensus"`` (a reserved sentinel) and ``contributors = ("A", "B")``
    # preserves the audit trail. Reserved as ``tuple`` rather than ``set`` /
    # ``frozenset`` because the JSON round-trip is unambiguous (list ↔ tuple)
    # and contributor order can carry weight in some aggregation schemes.
    contributors: tuple[str, ...] = ()

    # Thread safety for concurrent record_observation calls
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def __post_init__(self) -> None:
        # Validate that outcome_valence is a real Valence enum, not a float/int.
        # This catches a class of bugs where callers pass numeric scores
        # (e.g., outcome_valence=1.0) into APIs that expect the enum, which
        # would otherwise silently store the float and crash later in
        # record_observation when accessing self.outcome_valence.value.
        if not isinstance(self.outcome_valence, Valence):
            raise TypeError(
                f"CausalLink.outcome_valence must be a Valence enum, "
                f"got {type(self.outcome_valence).__name__} ({self.outcome_valence!r}). "
                f"Use Valence.POSITIVE / Valence.NEGATIVE / Valence.NEUTRAL / Valence.UNKNOWN."
            )

    def record_observation(
        self,
        delta_seconds: float,
        valence: Valence,
        memory_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Record a new observation of this causal relationship.

        Thread-safe: uses RLock to prevent lost updates when multiple
        threads call record_observation concurrently.

        Args:
            delta_seconds: Time between event and outcome
            valence: Quality of the outcome
            memory_id: Optional hippocampus memory ID
            context: Optional context for context-sensitive learning
        """
        with self._lock:
            self._record_observation_unlocked(delta_seconds, valence, memory_id, context)

    def _record_observation_unlocked(
        self,
        delta_seconds: float,
        valence: Valence,
        memory_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Internal observation recording (caller must hold _lock)."""
        # Update temporal delta
        self.temporal_delta = self.temporal_delta.add_observation(delta_seconds)

        # Update observation count and confidence
        self.observation_count += 1
        # Confidence grows logarithmically (diminishing returns)
        self.confidence = min(0.99, 0.5 + 0.1 * (self.observation_count**0.5))

        # Update valence (exponential moving average)
        valence_value = {
            "positive": 1.0,
            "negative": -1.0,
            "neutral": 0.0,
            "unknown": 0.0,
        }
        current_v = valence_value.get(self.outcome_valence.value, 0.0)
        new_v = valence_value.get(valence.value, 0.0)
        blended_v = 0.8 * current_v + 0.2 * new_v

        if blended_v > 0.3:
            self.outcome_valence = Valence.POSITIVE
        elif blended_v < -0.3:
            self.outcome_valence = Valence.NEGATIVE
        else:
            self.outcome_valence = Valence.NEUTRAL

        # Track memory reference
        if memory_id and memory_id not in self.memory_ids:
            self.memory_ids.append(memory_id)
            # Keep last 50 memory references
            if len(self.memory_ids) > 50:
                self.memory_ids = self.memory_ids[-50:]

        self.last_observed = time.time()

    def update_prediction_rw(
        self,
        actual_valence: Valence,
        learning_rate: float = 0.2,
        novelty: float = 0.5,
    ) -> float:
        """Update prediction using Rescorla-Wagner.

        Args:
            actual_valence: The actual outcome valence
            learning_rate: Base learning rate (α)
            novelty: How novel is this situation (0=familiar, 1=novel)

        Returns:
            Prediction error (for logging/analysis)
        """
        # Convert valence to reward value (canonical mapping at module scope)
        actual_reward = _VALENCE_TO_REWARD.get(actual_valence, 0.5)

        # Adaptive learning rate based on novelty
        min_lr = 0.05
        max_lr = 0.5
        alpha = min_lr + (max_lr - min_lr) * novelty * learning_rate * 2

        # Rescorla-Wagner: ΔV = α × (R - V)
        error = actual_reward - self.predicted_value
        self.last_rpe = abs(error)  # Store magnitude for salience signalling
        delta_v = alpha * error
        new_prediction = self.predicted_value + delta_v

        # Clamp to valid range
        new_prediction = max(0.0, min(1.0, new_prediction))

        # Store history for analysis
        self.prediction_history.append(self.predicted_value)
        if len(self.prediction_history) > 50:
            self.prediction_history = self.prediction_history[-50:]

        self.predicted_value = new_prediction
        return error

    def decay(self, factor: float = 0.99) -> None:
        """Apply temporal decay to confidence (unused links fade)."""
        with self._lock:
            self.confidence *= factor

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "event_type": self.event_type,
            "event_signature": self.event_signature,
            "event_context": self.event_context,
            "outcome_type": self.outcome_type,
            "outcome_signature": self.outcome_signature,
            "outcome_valence": self.outcome_valence.value,
            "temporal_delta": self.temporal_delta.to_dict(),
            "predicted_value": self.predicted_value,
            "prediction_history": self.prediction_history,
            "observation_count": self.observation_count,
            "confidence": self.confidence,
            "last_observed": self.last_observed,
            "memory_ids": self.memory_ids,
            "context_factors": self.context_factors,
            "last_rpe": self.last_rpe,
            "percept_refs": [r.to_dict() if hasattr(r, "to_dict") else r for r in self.percept_refs],
            "imagined": self.imagined,
            "source": self.source,
            "domain": self.domain,
            "contributors": list(self.contributors),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CausalLink:
        """Deserialize from dictionary."""
        # P2: Rehydrate percept_refs as dicts (TraceSnapshot.from_dict
        # is wired when the reactions module is available).
        raw_refs = data.get("percept_refs", [])
        try:
            from maxim.reactions.types import TraceSnapshot

            percept_refs = tuple(TraceSnapshot.from_dict(r) if isinstance(r, dict) else r for r in raw_refs)
        except ImportError:
            percept_refs = tuple(raw_refs)

        return cls(
            id=data["id"],
            event_type=data["event_type"],
            event_signature=data["event_signature"],
            event_context=data.get("event_context", {}),
            outcome_type=data["outcome_type"],
            outcome_signature=data["outcome_signature"],
            outcome_valence=Valence(data["outcome_valence"]),
            temporal_delta=TemporalDelta.from_dict(data["temporal_delta"]),
            predicted_value=bound_predicted_value(data.get("predicted_value", 0.5), where=f"link {data['id']}"),
            prediction_history=data.get("prediction_history", []),
            observation_count=data.get("observation_count", 0),
            confidence=data.get("confidence", 0.5),
            last_observed=data.get("last_observed", time.time()),
            memory_ids=data.get("memory_ids", []),
            context_factors=data.get("context_factors", {}),
            last_rpe=data.get("last_rpe"),
            percept_refs=percept_refs,
            imagined=bool(data.get("imagined", False)),
            source=data.get("source", "local"),
            domain=data.get("domain"),
            contributors=tuple(data.get("contributors", ())),
        )


@dataclass
class OutcomePrediction:
    """A prediction about what will happen if an event occurs.

    Wire 1 (release_0_9_1.md Stage 4, 2026-05-17): ``uncertainty_interval``
    is WIRED in 0.9.1 as ``(predicted_value − std, predicted_value + std)``
    clamped to ``[0.0, 1.0]``, where ``std = sqrt(variance)`` and
    ``variance = NAc._event_outcome_welford[(agent_id, event_sig)]["m2"] / n``.
    Variance is updated by Welford's online algorithm at the NAc level
    (not per-CausalLink — see CausalLink docstring for the design note
    on why per-link variance is structurally 0 for binary outcomes).
    The ``n < 2`` cold-start case returns ``(0.0, 0.0)`` — the same
    sentinel pre-0.9.1 callers got, so absence-of-data reads unchanged.
    When the prediction context lacks ``agent_id`` (raw-loop test callers),
    the sentinel is returned because the per-agent stash key cannot be
    formed. Field stays in-memory only — deliberately omitted from
    ``to_dict()`` so the serialization shape is not committed before 1.1+
    picks the representation (bounds tuple vs. ``{lower, upper, std}`` dict).
    See docs/plans/deferred/bio_emergent_persona_foundations.md § Wire 1 and
    docs/plans/archive/release_0_9_1.md § Stage 4.
    """

    event_signature: str
    predicted_outcome: str  # Expected outcome signature
    predicted_valence: Valence  # Expected quality
    predicted_value: float  # Rescorla-Wagner value (0-1)
    predicted_delay: float  # Expected seconds until outcome
    delay_bounds: tuple[float, float]  # (lower, upper) confidence interval
    confidence: float  # How confident in this prediction
    contributing_links: list[str]  # CausalLink IDs that informed this
    context_match: float  # How well current context matches learned context
    # Wire 1 (release_0_9_1.md Stage 4): (lower, upper) bounds on
    # predicted_value from ``NAc._event_outcome_welford[(agent_id,
    # event_signature)]``. Default (0.0, 0.0) is the "no uncertainty
    # data yet" sentinel returned when ``n < 2`` OR when the prediction
    # context lacks ``agent_id``. In-memory only; not serialized in
    # to_dict until 1.1+ picks the representation shape (bounds tuple
    # vs. {lower, upper, std} dict).
    #
    # SCOPE CAVEAT: this field is the consumer side of a HYBRID bio +
    # LLM design. The producer is substrate-driven (Welford variance on
    # the binary reward signal); the consumer wiring presents the
    # bounds to the LLM via tool-description annotation rather than
    # pre-filtering / re-ranking the agent's action choices. A pure
    # substrate-primary design (post-1.0) would gate or re-rank tools
    # before the LLM constructs its choice set. Wire 1 ships the
    # hybrid version to keep 0.9.1 scope tight; see
    # release_0_9_1.md § Stage 4.
    uncertainty_interval: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "event_signature": self.event_signature,
            "predicted_outcome": self.predicted_outcome,
            "predicted_valence": self.predicted_valence.value,
            "predicted_value": self.predicted_value,
            "predicted_delay": self.predicted_delay,
            "delay_bounds": list(self.delay_bounds),
            "confidence": self.confidence,
            "contributing_links": self.contributing_links,
            "context_match": self.context_match,
        }


__all__ = [
    "Valence",
    "TemporalDelta",
    "CausalLink",
    "OutcomePrediction",
]
