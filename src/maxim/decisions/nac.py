"""Nucleus Accumbens (NAc) - Causal inference and reward-modulated credit assignment.

Learns event → outcome relationships as explicit CausalLinks (with Welford
online variance over outcomes), and assigns credit for rewards via
eligibility-trace-weighted proportional distribution: fast-decaying traces
credit recently-active substrate nodes, with an SCN phase-similarity fallback
for expired traces. Accumulated per-node/per-tool/per-goal reward biases
(clamped ≥ 0) widen EC recognition and steer action selection; they never
narrow recognition — avoidance is carried by valence, not negative bias.

Bio-mapping: FUNCTIONAL at the module level; MECHANISM at the link level.
The biological NAc story is dopaminergic reward-prediction error via
temporal-difference learning (δ = r + γV(s') − V(s)). This module does NOT
implement TD — no bootstrapping, no discount factor, no value chaining.
What IS earned: per-link value learning uses the genuine Rescorla-Wagner
delta rule (``CausalLink.update_prediction_rw``: ΔV = α(R − V), with
``last_rpe`` = |R − V| a true single-trial prediction error) — the
non-bootstrapped sibling of TD. The credit-assignment layer above it
(eligibility-trace proportional distribution) shares the biological ROLE,
not the algorithm.
"""

from __future__ import annotations

import functools
import itertools
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, ClassVar

from maxim.decisions.causal_link import (
    CausalLink,
    OutcomePrediction,
    TemporalDelta,
    Valence,
    _VALENCE_TO_REWARD,
    causal_link_id,
    hash_link_context,
)
from maxim.utils.store_ownership import StoreFileOwnership, is_unreadable_store_error
from maxim.utils.logging import log_swallowed_exception

if TYPE_CHECKING:
    from maxim.memory.semantic_promoter import PromotionCandidate
    from maxim.models.bio_context import PredictionContext

logger = logging.getLogger(__name__)


# ── Multi-modality cluster set (extero/intero seam) ──────────────────────
#
# ``{modality_tag: ec_cluster_id}`` — the per-modality active-cluster set a
# substrate-primary proposer captures (one entry per ModalityChannel that
# encoded this tick) and threads through ``recommend_action`` (additive
# cluster_reward_bias sum) and the outcome path (credit routing). Cluster
# ids are UUID-unique per modality, so the ``_cluster_reward_bias`` key
# ``(agent_id, cluster_id, tool_signature)`` is unchanged — the modality
# tag exists for ROUTING and observability, not for keying.
# See docs/plans/archive/exteroception_interoception_seam.md.
ModalityClusters = dict[str, str]

# The interoceptive modality tag (mirrors
# ``embodiment.sensory_streams.INTEROCEPTION_TAG`` — duplicated here because
# ``decisions/`` must not depend on ``embodiment/``; the value is pinned by
# a cross-module test in tests/unit/test_modality_seam.py).
INTEROCEPTION_MODALITY = "interoception"


def require_valid_modality_clusters(clusters: "ModalityClusters | None") -> "ModalityClusters":
    """Validate a ``{modality: cluster_id}`` set at the NAc boundary.

    An empty modality tag or empty cluster id would silently key learning
    onto a degenerate slot — the same silent-dilution class the seam exists
    to kill — so both are a loud ``ValueError`` per the CLAUDE.md
    silent-no-op rule. ``None`` (no cluster context — the LLM-primary /
    single-cluster legacy path) normalizes to an empty dict.

    Returns a shallow copy so callers can't mutate the validated set out
    from under the consumer.
    """
    if clusters is None:
        return {}
    validated: ModalityClusters = {}
    for tag, cluster_id in clusters.items():
        if not isinstance(tag, str) or not tag:
            raise ValueError(
                f"ModalityClusters contains an empty/non-string modality tag: {tag!r} (clusters={clusters!r})"
            )
        if not isinstance(cluster_id, str) or not cluster_id:
            raise ValueError(
                f"ModalityClusters[{tag!r}] has an empty/non-string cluster id: {cluster_id!r} — "
                "a degenerate key would silently swallow cluster-keyed learning"
            )
        validated[tag] = cluster_id
    return validated


def fold_legacy_cluster_id(
    clusters: "ModalityClusters | None",
    cluster_id: str | None,
) -> "ModalityClusters":
    """Fold the legacy single-cluster scalar into the modality set.

    The pre-seam surfaces carried one scalar (``current_cluster_id`` /
    ``LLMProposal.cluster_id``) that was always the interoception cluster.
    Callers that still pass only the scalar get ``{"interoception": id}``;
    when both are passed the explicit set wins for the interoception slot
    (the scalar is the alias, not a second opinion). The RESULT is
    validated: a truthy non-string scalar raises the same loud
    ``ValueError`` as a malformed set entry (pre-merge review caught the
    scalar slipping past the guard unvalidated). A falsy scalar (``None``,
    ``""``) is silently skipped — that matches the legacy
    ``update_cluster_reward`` no-op contract for empty cluster ids.
    """
    folded = require_valid_modality_clusters(clusters)
    if cluster_id and INTEROCEPTION_MODALITY not in folded:
        if not isinstance(cluster_id, str):
            raise ValueError(
                f"legacy cluster_id must be a string, got {cluster_id!r} — "
                "a non-string key would silently corrupt cluster-keyed learning"
            )
        folded[INTEROCEPTION_MODALITY] = cluster_id
    return folded


# NAc persistence schema version.
#
# - 1.0 → 1.1 (Wire 2, release_0_9_1.md Stage 3): added ``percept_valences``.
# - 1.1 → 1.2 (Wire 1, release_0_9_1.md Stage 4): added
#   ``event_outcome_welford`` top-level key carrying per-(agent_id,
#   event_signature) Welford variance state.
# - 1.2 → 1.3 (nac_cross_session_persistence.md): added ``saved_at``
#   wall-clock stamp; ``load()`` uses it for decay-on-load. Missing
#   ``saved_at`` (pre-1.3 payload) → no decay applied. Since 2026-10-18 it
#   is read only under the Dormant ``NACConfig.offline_wall_decay`` opt-in
#   (still written: a diagnostic, and the opt-in's clock).
# - 1.3 → 1.4 (Wire 4, Exp 58 / 1.3 Phase 1): added ``cluster_fear`` —
#   situation-keyed fear (pain→cluster negative valence), keyed
#   (agent_id, cluster_id, failure_mode). Missing → empty.
#
# All upgrades are additive: ``load_state`` reads missing keys as empty
# dicts so older payloads (1.0 / 1.1 / 1.2) load cleanly. The bumped
# version gives a ``check_format_version`` drift-warning surface that the
# file was written by a different schema generation. The schema-version
# coexistence convention is documented in CLAUDE.md
# ("Persistence-format contract").
_NAC_FORMAT_VERSION: str = "1.4"


def _version_series(raw: str) -> tuple[int, int]:
    """``(major, minor)`` of a package version string; ``(0, 0)`` if unparseable (the compatible branch).

    An unparseable version (``"v1.5.0"``, ``""``) falls to ``(0, 0)`` and so keeps the warn-only branch.

    Gates the ``apply_decay=`` removal at 1.5.0 (``NAc._offline_decay_enabled``), as ``api.register_persona``
    gated its own removal on the package version.
    """
    parts = raw.split(".")
    if len(parts) < 2 or not parts[0].isdigit():
        return (0, 0)
    minor = "".join(itertools.takewhile(str.isdigit, parts[1]))
    return (int(parts[0]), int(minor or 0))


def _require_finite(value: float, *, op: str, name: str) -> None:
    """Raise ``ValueError`` when a credit/update input is NaN or infinite.

    A non-finite input is a caller bug, and the clamps cannot absorb it:
    ``max(-cap, min(nan, cap))`` is ``-cap``, so a NaN reward stored FULL
    aversion, and a NaN that reached a dict was never pruned (``nan < 0.001``
    is False). Loud at the entry point, like the empty-``agent_id`` guards.
    """
    if not math.isfinite(value):
        raise ValueError(f"{op} requires a finite {name}, got {value!r}")


def _count_non_finite(value: float, surface: str, counts: dict[str, int]) -> bool:
    """True (and ``counts[surface]`` incremented) when a LOADED value is NaN/inf."""
    if math.isfinite(value):
        return False
    counts[surface] = counts.get(surface, 0) + 1
    return True


def _clamp_loaded(value: float, bounds: tuple[float, float], surface: str, counts: dict[str, int]) -> float:
    """A LOADED finite value clamped to its NAc writer's ``bounds`` (#1102); ``counts[surface]`` += 1 if it moved.

    Not every producer of a stored map clamps: ``hivemind.merge.nac_merge_many`` folds ``reward_bias`` with no upper
    cap and ``goal_reward_bias`` with no clamp (docs/bugs D85), and a file saved under a higher config cap exceeds a
    default one. This is where such a value is caught on reload.
    """
    lo, hi = bounds
    clamped = max(lo, min(value, hi))
    if clamped != value:
        counts[surface] = counts.get(surface, 0) + 1
    return clamped


#: Separator inside NAc's composite dict keys: the ``(agent_id, cluster_id, tool_signature)`` triple and the
#: ``(agent_id, entity_class, failure_mode)`` pair persist as ``\x1f``-joined strings. NAc owns the key format,
#: so the separator and the agent-id rule live here; hivemind imports both (it already loads this module).
NAC_KEY_SEP = "\x1f"


def is_agent_id(value: Any) -> bool:
    """A usable agent id: a non-empty string holding neither key separator.

    ``reward_bias`` persists as ``"<agent_id>:<node_id>"`` and every reader (``load_state``, hivemind
    ``entry_index`` / ``merge``) splits on the FIRST ``:``; the composite keys split on ``NAC_KEY_SEP``. Node
    ids may contain ``:`` (event signatures such as ``tool:use``), so the split is unambiguous only while
    agent ids hold neither. The one definition: NAc's writes, hivemind's readers, ``AgentConfig`` and
    ``build_bio_stack`` all use it.
    """
    return isinstance(value, str) and bool(value) and ":" not in value and NAC_KEY_SEP not in value


def require_agent_id(agent_id: Any, *, where: str) -> None:
    """Refuse a NAMED agent's id that is not ``is_agent_id``, with ``InvalidAgentIdError``.

    Called where an agent is named (``AgentConfig``) and where its bio stack is built (``build_bio_stack``,
    which the sim, Minecraft and robot paths reach without an ``AgentConfig``), so a name NAc cannot key
    fails before any home is built, not on the first credit write.
    """
    if not is_agent_id(agent_id):
        from maxim.exceptions import InvalidAgentIdError

        raise InvalidAgentIdError(
            f"{where} must be a non-empty string without ':' or '\\x1f' (NAc keys split on them), "
            f"got {agent_id!r}. An agent home saved under such a name must be renamed before it can load.",
            context={"agent_id": agent_id, "where": where},
        )


def _require_reward_bias_agent_id(agent_id: str, *, op: str) -> None:
    """Refuse an ``agent_id`` holding a key separator on the ``(agent_id, node_id)`` surfaces.

    Held here so such a key is never written, rather than re-encoding a key the bundle wire format freezes.
    An empty id is let through: it splits cleanly, and the read paths and tests use ``""`` as the
    anonymous agent. A NAMED agent is refused an empty id where it is named (``AgentConfig``,
    ``build_bio_stack``).
    """
    if agent_id and not is_agent_id(agent_id):
        raise ValueError(f"{op}: agent_id must not contain ':' or '\\x1f' (NAc keys split on them), got {agent_id!r}")


# Exp 37 cross-session graduation ablation arm 3 env var.
# When ``MAXIM_NAC_REWARD_BIAS_DISABLED`` is set to a truthy value, the
# reward bias is ablated end to end: the live write (``credit_node``, which
# ``TemporalCreditDistributor.distribute`` calls), every read
# (``reward_bias``, ``get_threshold_overrides``), the legacy
# ``distribute_reward``, ``decay_reward_biases`` and ``get_agent_tool_biases``
# all no-op. Before #889 only the last three were gated — the live path wrote,
# selection read, and the skipped decay kept the bias at full value.
# Scope: ``_reward_bias`` only. For ``_cluster_reward_bias`` the switch hides
# just the Wire-A prompt read (``get_agent_tool_biases``); its writes and
# ``recommend_action``'s cluster term are NOT gated. ``_goal_reward_bias``
# (``credit_goal``, read by ThoughtGate) is outside the scope too, by the same
# reading (A2 decision, pinned in tests/unit/test_nac_credit_path_a2.py). Loaded biases are kept
# (``dump``/hivemind export ship them unchanged) — the ablation hides, it does
# not destroy donor state. Bookkeeping (``stats``, telemetry) still counts them,
# and the uncalled ``memory/sleep_replay.py`` reads the dict directly. Tests whether bio-learning is load-bearing for the
# cross-session behavioral delta vs LLM in-context recall doing the
# work. See ``docs/experiments/37_cross_session_graduation.md``.
#
# Read ONCE at NAc construction (per the existing env-var pattern in
# ``__init__``); env-var changes after construction are NOT picked up
# until the next NAc instance is built. Pairs with the autouse env-
# scrub fixture in ``tests/conftest.py`` per the CLAUDE.md "Opt-in
# env vars in hot startup paths need autouse scrubs" rule.
def _read_nac_reward_bias_disabled_env() -> bool:
    """Return True when ``MAXIM_NAC_REWARD_BIAS_DISABLED`` is truthy.

    Parsed by the one canonical parser, ``maxim._offline.truthy`` (1/true/yes/on; #1315 step 0b). It is a
    top-level stdlib leaf, so ``decisions/`` takes no dependency on ``prompts/`` (the reason this used to be a
    replica of ``annotation_disabled_via_env``).
    """
    from maxim._offline import truthy

    return truthy(os.environ.get("MAXIM_NAC_REWARD_BIAS_DISABLED"))


def _emit_recommend_action_event(
    *,
    agent_id: str,
    current_cluster_id: str | None,
    cluster_reward_bias_consulted: float | None,
    best_tool: str | None,
    best_score: float,
    min_confidence: float,
    passed_gate: bool,
    current_clusters: "ModalityClusters | None" = None,
    consulted_bias_by_modality: dict[str, float] | None = None,
    score_components: dict[str, float] | None = None,
    runner_up_score: float | None = None,
    n_candidates: int | None = None,
    visit_count: float | None = None,
    explore_decisive: bool | None = None,
    learned_margin: float | None = None,
) -> None:
    """Emit a ``sim_recommend_action`` event for Stage 0c telemetry.

    Per release_0_9_1.md Stage 0c, every ``recommend_action`` call MUST
    emit exactly one event — even the early-return paths (empty
    available_tools, empty scores, sub-threshold) — so Roy-3 measurement
    can distinguish "gate fired but consumer did nothing" from
    "consumer ran and proposed nothing."

    The event lands on the ``sim_log("NAc_RECOMMEND", ...)`` channel,
    which routes through the standard sim_log JSONL writer + the
    MAXIM_LOG_FILE bridge.

    **Tick alignment with Stage 0d (CRITICAL):** the ``tick`` field
    matches Stage 0d's ``sim_ec_activation`` tick space —
    ``int(time.time() - sim_logger._sim_start)``, NOT raw epoch seconds.
    Without this alignment Roy-3 cannot left-join the two channels
    on tick (a 1e9 offset returns zero matches every time). For
    sub-second ordering use the sim_log JSONL's top-level ``t`` field,
    which sim_log auto-attaches with millisecond resolution from the
    same ``_sim_start`` reference.

    The emission is fail-soft: ``ImportError`` (non-sim runtime where
    sim_logger isn't importable at all) is swallowed silently. Any
    other exception propagates — a real sim_logger bug should surface
    rather than masquerade as silent annotation-off.

    **Decision-provenance field contract** (decision_provenance.md
    Stages 1+2; this docstring is the schema of record for consumers):

    - ``explore_decisive``: would the same call with the explore term
      removed — no novelty score AND no explore-first hard gate; the
      drive gate still applies — have produced a different OUTCOME?
      The comparison includes ``None``: when the explore-first gate
      selects a sub-threshold tool (proposal suppressed) while the
      no-explore argmax would have passed, this reads ``True``. It is
      NOT a bare tool-identity comparison. ``False`` when exploration
      is off (the term is structurally zero); ``None`` when no
      decision was scored at all.
    - ``runner_up_score`` / ``learned_margin``: the runner-up is the
      best OTHER tool by the same ``(score, name)`` ordering from the
      UN-gated score table. When a hard gate (explore-first / drive)
      overrode the argmax, ``best_score - runner_up_score`` and
      ``learned_margin`` can be NEGATIVE — that is signal (the gate
      decided, not the score), not an error. Naive "margin must be
      positive" analyzers will misread gated decisions.
    - ``n_candidates``: ``0`` = tools existed but none scored > 0;
      ``None`` = no tools were available (mirrors the
      ``_consulted_on_empty`` distinction).
    - ``visit_count``: the winner's visit count read BEFORE this
      selection's increment — the novelty driver at decision time.
    """
    try:
        from maxim.simulation import sim_logger as _sl

        tick = int(time.time() - _sl._sim_start) if _sl._sim_start > 0.0 else 0
        _sl.sim_log(
            "NAc_RECOMMEND",
            f"recommend_action: passed_gate={passed_gate}",
            {
                "tick": tick,
                "current_cluster_id": current_cluster_id,
                "cluster_reward_bias_consulted": cluster_reward_bias_consulted,
                # Seam observability: the per-modality active-cluster set and
                # the per-modality bias consulted for the best tool, so a run
                # can SEE whether the audio channel was present-and-consulted
                # or silently missing (the dilution failure mode). Legacy
                # fields above stay populated for existing analyzers.
                "current_clusters": dict(current_clusters) if current_clusters else None,
                "consulted_bias_by_modality": (
                    {k: round(v, 4) for k, v in consulted_bias_by_modality.items()}
                    if consulted_bias_by_modality
                    else None
                ),
                "best_tool": best_tool,
                "best_score": round(best_score, 4),
                "min_confidence": min_confidence,
                "passed_gate": passed_gate,
                # Decision provenance (decision_provenance.md Stages 1+2):
                # the score decomposition for the SELECTED tool, the margin
                # over the runner-up, and the counterfactual "would argmax
                # WITHOUT the explore term have produced a different
                # outcome?". None on paths where a value is uncomputable
                # (early returns) — fields are always present so a jq query
                # never has to guess the schema.
                "score_components": (
                    {k: round(v, 4) for k, v in score_components.items()} if score_components is not None else None
                ),
                "runner_up_score": (round(runner_up_score, 4) if runner_up_score is not None else None),
                "n_candidates": n_candidates,
                "visit_count": (round(visit_count, 4) if visit_count is not None else None),
                "explore_decisive": explore_decisive,
                "learned_margin": (round(learned_margin, 4) if learned_margin is not None else None),
            },
            agent_id=agent_id,
        )
    except ImportError:
        # Non-sim runtime: sim_logger isn't importable at all (e.g.,
        # headless API without the simulation extras). Stage 0c is
        # observability only, not load-bearing for correctness —
        # swallow silently. Any OTHER exception (a real sim_logger
        # bug, an attribute error from a broken refactor) propagates
        # so we don't silently disable telemetry the Roy-3 measurement
        # arm depends on.
        pass


# Wire-4 situation-keyed fear: the ONE source for the two numbers the hivemind boundary must agree
# with the read path on (Exp 61 fear transport, 2026-09-16 — bio-faithful lens SF-2/SF-3: a second
# literal at the ingest bound would rot silently, exactly like a duplicated modality string).
# ``NACConfig`` defaults reference these; ``hivemind/bundle.py``, ``hivemind/ingest.py`` and
# ``hivemind/merge.py`` import them lazily — not for a cycle (the NAc imports no hivemind
# module) but by the hivemind convention that its modules carry no module-level ``maxim.*``
# imports outside ``hivemind``/``utils``, keeping the ``oasis``/``hive`` CLIs import-light.
# HONEST LIMIT: the bundle boundary enforces the SHIPPED DEFAULT, not a receiver's configured
# ``NACConfig`` (``ingest_bundle`` takes dicts and has no config handle, and ``load_state``
# does not re-filter); a receiver whose config NARROWS the allowlist or raises θ is not
# protected at ingest. Exp 61 runs both sides at the default; widening the boundary to a
# configured receiver is the recorded follow-up if a narrowed receiver ever ingests.
DEFAULT_CLUSTER_FEAR_FAILURE_MODES: "frozenset[str]" = frozenset({"drive:health", "drive:oxygen"})
DEFAULT_CLUSTER_FEAR_THRESHOLD: float = 0.5


@dataclass(frozen=True)
class NACConfig:
    """Configuration for Nucleus Accumbens."""

    max_links: int = 10000  # Maximum causal links to track
    min_confidence_threshold: float = 0.3  # Min confidence to use for predictions
    # Dead config: nothing reads it (link decay runs from memory_hub's decay_all
    # calls). Kept so existing NACConfig(...) calls stay valid; build nothing on it.
    decay_interval_hours: float = 24.0
    context_similarity_threshold: float = 0.5  # Min context match for retrieval
    temporal_window_seconds: float = 300.0  # Max time between event and outcome
    max_pending_events: int = 100  # Hard cap on awaiting-outcome event buffer
    enable_hippocampus_queries: bool = True  # Query Hippocampus for similar episodes
    base_learning_rate: float = 0.2  # Rescorla-Wagner base learning rate
    use_ec_similarity: bool = False  # Phase 3 flag, default OFF
    persistence_path: str | None = None  # Path for save/load (set by build_bio_stack / AgentFactory)

    # Offline wall-clock decay ("decay-on-load"), DORMANT since 2026-10-18.
    #
    # Owner decision 2026-10-17 (experience_clock_decay.md, decision 2 + Q7):
    # NO forgetting while the agent is switched off — decay runs on
    # experience time, not wall clock. ``load()`` therefore applies NO
    # offline decay unless ``offline_wall_decay=True``, which restores the
    # 1.3-era behaviour unchanged: ``apply_wall_clock_decay(now - saved_at)``
    # over every map it ever decayed (``_cluster_fear`` included), with the
    # inherent-class exemption. Dormant (CLAUDE.md "Dormancy over deletion"):
    # kept wired and tested, nothing new builds on it; resurrection needs an
    # experiment that earns offline forgetting a behavioural weight.
    #
    # The half-lives below apply ONLY under the opt-in. They were an
    # [engineering]-tier first calibration (nac_cross_session_persistence.md),
    # not a validated bio claim:
    # - ``cluster_bias_wall_decay_half_life_s`` (1 day) — ``cluster_reward_bias``
    # - ``bias_wall_decay_half_life_s`` (7 days) — ``reward_bias``,
    #   ``goal_reward_bias``, ``percept_valences``, ``cluster_fear``
    # Causal links + Welford variance are never decayed on load. A payload
    # without ``saved_at`` (pre-1.3 format) loads undecayed either way.
    offline_wall_decay: bool = False
    bias_wall_decay_half_life_s: float = 604800.0  # 7 days
    cluster_bias_wall_decay_half_life_s: float = 86400.0  # 1 day

    # P2: Reward modulation of recognition
    reward_bias_alpha: float = 0.15  # Threshold modulation strength
    reward_bias_decay_tau: float = 50.0  # Decay timescale (ticks) for reward bias
    max_reward_bias: float = 0.20  # Cap on how much bias can lower EC threshold

    # Track 2 of grounded_language_acquisition.md Phase 0+: cluster-keyed
    # tool reward bias for substrate-primary action selection. Range
    # [-max_cluster_reward_bias, +max_cluster_reward_bias]. Larger than
    # max_reward_bias because cluster bias is a primary action-selection
    # score (it competes with causal_pos and the cold-start drive-affinity
    # heuristic, both of which contribute up to ~1.0), not a recognition
    # modulator like _reward_bias.
    # Extero/intero seam: this caps PER cluster — recommend_action sums the
    # bias across the active {modality: cluster} set, so an N-modality agent's
    # summed cluster term can reach ±N (deliberately flat/binding-free; a
    # total cap would be arbitration, which is deferred). Adding a substrate
    # channel is therefore a selection-dynamics change — re-check gate
    # calibration when the channel registry grows.
    max_cluster_reward_bias: float = 1.0

    # Wire 4 (Exp 58, 1.3 Phase 1): pain→cluster fear — SITUATION-keyed
    # negative valence, keyed (agent_id, cluster_id, failure_mode). Written
    # by the PainBus subscriber ``create_pain_cluster_fear_subscriber``
    # against the clusters noted per tick via ``note_active_clusters``;
    # read as an ANTICIPATORY threat need (``anticipatory_threat_need``)
    # that feeds the drive-prior machinery. Clamped to
    # ``[-max_cluster_fear, 0]`` (fear only in v1 — counter-conditioning
    # has no producer; extinction is active re-learning, not a timer, so
    # there is NO per-tick decay by design: the store lives in the SLOW
    # 7-day wall-decay class beside ``percept_valences``). The
    # ``failure_mode`` key + allowlist exist so hunger pain cannot write
    # fear onto lit/dining clusters (Exp 58 wiring lens W-5).
    cluster_fear_alpha: float = 0.5
    max_cluster_fear: float = 1.0
    # θ: |fear| at/above this on an ACTIVE cluster reads as anticipatory
    # threat. COUPLED to recommend_action's drive-relevance activation
    # floor (drive_value > 0.5): a need in (0.3, 0.5] would clear a lower
    # θ and then be silently ignored by the floor — a dead zone the
    # executor-lens review caught. Keep θ ABOVE that floor. Arithmetic:
    # K=10 episodes × alpha 0.5 saturates at the 1.0 cap — 2× margin
    # over θ=0.5 (the pre-registered arithmetic, Exp 58 confounding S3).
    cluster_fear_threshold: float = DEFAULT_CLUSTER_FEAR_THRESHOLD
    # `drive:oxygen` (Exp 60): air-hunger pain books drowning-fear onto the
    # underwater cluster before tissue damage. Added alongside `drive:health`
    # so the drowning contingency has a drowning-SPECIFIC failure mode rather
    # than collapsing into generic injury fear (bio-faithful lens, Exp 60).
    cluster_fear_failure_modes: "frozenset[str]" = DEFAULT_CLUSTER_FEAR_FAILURE_MODES

    # Wire 2 (release_0_9_1.md Stage 3): Pavlovian percept aversion.
    # Per-agent, per-(entity_class, failure_mode) valence accumulated by the
    # PainBus subscriber. Range [-1.0, +1.0] — wider than max_reward_bias
    # because this is a salience modulator on the gating path (text scorer)
    # rather than a recognition-threshold modulator.
    max_percept_valence: float = 1.0

    # Learning rate for ``record_percept_valence``.  Bio-fidelity tune
    # (pre-merge bio-fidelity review B3 fold): raised from 0.20 → 0.35
    # so that a single moderate pain (intensity = 0.3, the subscriber's
    # default ``intensity_threshold``) writes magnitude 0.105 —
    # comfortably above ``percept_aversion_floor`` (0.05) with ~2x
    # margin.  Pavlovian fear conditioning is one of the few learning
    # classes for which single-trial bio-realism is well-attested; the
    # initial 0.20 left a single mild pain only one tick above the
    # floor, which contradicts the wire's thesis ("burned-by-dragon
    # once → wary of dragons").
    percept_valence_alpha: float = 0.35

    # Decay timescale for Pavlovian percept valence.  Bio-fidelity tune
    # (pre-merge bio-fidelity review B2 fold): decoupled from
    # ``reward_bias_decay_tau`` (50.0) because Pavlovian fear
    # conditioning is biologically slower-extincting than action-outcome
    # reward bias.  200.0 ticks ≈ 4x slower; lets a single moderate
    # pain persist for ~200-300 ticks before falling below the aversion
    # floor, matching the "burned-by-dragon once → wary of dragons for
    # the session" behavioral signal Wire 2 exists to produce.  Still
    # bidirectional — positive percept valence (when a positive-
    # conditioning producer ships post-1.0) decays at the same rate.
    percept_valence_decay_tau: float = 200.0

    # Wire-A cluster-reward-bias annotation decay timescale (release_0_9_1.md
    # Stage 2 + cluster_reward_bias_decay_tau_split.md Phase 1).
    #
    # Wire-A's prompt annotation reads ``_cluster_reward_bias`` at every LLM
    # submission and renders it as the substrate's "felt familiarity" voice.
    # Pre-merge bio-fidelity review B2 already established the precedent for
    # splitting decay timescales by use case: ``percept_valence_decay_tau``
    # (200.0) was decoupled from ``reward_bias_decay_tau`` (50.0) because
    # per-tick threshold modulation and multi-turn substrate-voice rendering
    # need different timescales. Wire-A's cluster-keyed read shares Wire 2's
    # multi-turn-rendering use case, not the original reward_bias's
    # per-tick threshold-modulation use case, so the cluster decay needs its
    # own tau too.
    #
    # Calibration (see cluster_reward_bias_decay_tau_split.md):
    # at tau=300, the priming-end +0.98 bias decays to ~+0.51 at 225 ticks
    # (mid-test-arm in Roy-3-shape iterations) — just above the 0.5
    # "strongly rewarding" band. The partial-bias +0.20 cluster decays to
    # ~+0.10 — at the 0.1 "mildly rewarding" floor. Both classes stay
    # expressive at Wire-A's render time without becoming permanent
    # fossils across sessions.
    #
    # Subject to retune if decay feels wrong. See
    # ``feedback_nac_decay_tau_is_calibration_knob.md`` for the framing rule
    # and ``docs/plans/archive/cluster_reward_bias_decay_tau_split.md`` for the
    # full calibration math. Currently tick-anchored per agent_loop section
    # 8.5; SCN-tying is a separate follow-up tracked in
    # ``docs/plans/deferred/scn_decay_anchoring.md`` (TBD).
    #
    # Override: MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU
    # (numeric, clamped [50, 1000]; out-of-range or invalid → default + WARN).
    cluster_reward_bias_decay_tau: float = 300.0

    # Wire 2 minimum |bias| reported by ``get_percept_aversions`` so that
    # decayed-to-noise entries don't bleed back into the salience scorer
    # as ghost aversions.  Mirrors the 0.001 prune floor used by
    # ``decay_*`` methods but kept separate so the read-side floor can be
    # tuned without changing prune semantics.
    percept_aversion_floor: float = 0.05

    # Substrate exploration policy (substrate_exploration_policy.md, 1.1).
    # Novelty-bonus-before-gate term added to each AVAILABLE tool's score in
    # ``recommend_action``: ``bonus = substrate_explore_bonus_weight / (1 +
    # visit_count)``. A never-tried tool (visit_count 0) gets the full weight;
    # heavily-tried tools decay toward their learned score. This is the lever
    # that breaks the deterministic-argmax fixation the 2026-06-17 spike
    # quantified (a safe tool's causal-link confidence snowballs while
    # never-tried interaction affordances stay flat and are never selected).
    #
    # Default 0.0 == OFF == byte-identical legacy argmax (the regression
    # anchor + the Exp 41 control arm). Substrate-primary-only; the LLM-primary
    # path provides its own behavioral diversity. Wired from
    # ``config.json::sim.substrate_explore_bonus_weight`` at build_bio_stack;
    # the harness toggles it per-arm via MAXIM_SIM_SUBSTRATE_EXPLORE_BONUS_WEIGHT.
    substrate_explore_bonus_weight: float = 0.0

    # Decay timescale (ticks) for the per-(agent, tool) exploration visit count.
    # Mirrors the reward_bias decay shape; lets a tool the agent stopped picking
    # regain its *soft* novelty bonus (re-selection ordering among already-tried
    # tools). NOTE: this does NOT re-open the explore-FIRST hard gate — that gate
    # keys on the sticky ``_ever_selected`` set and is one-shot-per-session by
    # design (see ``decay_exploration_visits``). Only consulted when
    # substrate_explore_bonus_weight > 0.
    substrate_explore_decay_tau: float = 50.0

    # Drive-gating (motivated attention, Exp 42).
    #
    # DORMANT since 2026-06-23: the Exp 42 frozen run's gating-OFF ablation
    # graduated IDENTICALLY to the gating-ON arm (safe_pref 0.984/0.965, same C1
    # flip + C2 signs — docs/experiments/42_substrate_primary_preference.md
    # §Results), so this gate did NOT earn behavioral weight — clean per-source
    # credit assignment (B8 delta-attribution) + the drive-affinity heuristic
    # carry the discrimination on their own. Kept wired + default-OFF per the
    # dormancy-over-deletion principle; build nothing new on it. Resurrection
    # requires a future experiment that earns it (e.g. a task where the affinity
    # nudge genuinely can't out-compete a snowballed zero-stakes tool).
    #
    # When a drive's intensity
    # exceeds ``drive_gate_threshold``, recommend_action narrows the
    # exploitation-phase candidate set to drive-RELEVANT tools (those a
    # >0.5 drive matched by name or affinity table) — a HARD attentional
    # gate, mirroring the explore-first gate. Bio-rationale: a strong unmet
    # need focuses behavior (a freezing infant orients to warmth, it does
    # not survey the room). This is the fix for the meta-tool fixation that
    # VOID'd the Exp 42 triage: an always-succeeding zero-stakes tool
    # (sense_presence) snowballs its causal confidence toward the cap and
    # wins plain argmax, while the weak drive-affinity nudge (~0.5) can't
    # overcome it — so the cold agent fidgets instead of warming. The gate
    # makes drive-irrelevant tools UNSELECTABLE while the drive is intense,
    # regardless of how high their learned score climbed. A score term can't
    # guarantee that (same reason the explore-first gate is hard, not a term).
    # Applies in the exploitation phase only: the explore-first gate still
    # runs first, so every tool — including the harmful affordance the
    # discrimination needs — gets its one forced trial before gating engages.
    # Default OFF == legacy semantics (learned link is primary, drive affinity
    # is the cold-start fallback — the documented recommend_action design and
    # the ``test_learned_link_dominates_drive_heuristic`` invariant). Enabling
    # it INVERTS that for intense drives (motivated attention overrides a
    # learned link on a drive-IRRELEVANT tool), so it is opt-in per experiment,
    # wired from ``config.json::sim.drive_gate_enabled`` at build_bio_stack
    # (mirroring ``substrate_explore_bonus_weight``). Substrate-primary-only
    # (the LLM-primary path never calls recommend_action).
    drive_gate_enabled: bool = False

    # Drive intensity above which the attentional gate engages. Matches the
    # 0.5 activation floor the drive-affinity heuristic already uses, so a
    # drive that contributes affinity scoring is exactly one that can gate.
    drive_gate_threshold: float = 0.5

    # Temporal credit weight for SCN-coupled eligibility (affordance transfer).
    # When fast-decay traces expire, nodes with temporal anchors still receive
    # credit at this fraction of the temporal similarity score.
    # Override: MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT (clamped 0.05-1.0)
    temporal_credit_weight: float = 0.3


# Phase -1 prototype — drive→tool affinity table for cold-start action
# proposal. Stand-in for proper EC embedding similarity (Phase 0+ replaces).
# See NAc.recommend_action(). Keys are lowercase drive names; values are
# substrings to match in tool names (also lowercase).
# The naming convention for a passive sensor-READ tool (emitted by
# embodiment/tool_bridge as ``read_<entity>_<sensor>``). A drive-need is never relieved
# by reading the sensor that measures it, so these accrue no drive relevance (R2 break 1).
# Documented here as the contract; a body whose sensor-read tools are named otherwise
# (e.g. the ``sense`` universal-sense scheme) is unaffected by the exclusion.
_PASSIVE_READ_PREFIX = "read_"

_DRIVE_TOOL_AFFINITIES: dict[str, tuple[str, ...]] = {
    "hunger": ("eat", "pick_up", "food", "consume", "feed"),
    "thirst": ("drink", "water", "consume"),
    "fatigue": ("rest", "sleep", "sit", "lie"),
    "stamina": ("rest", "sleep", "sit", "lie"),
    "cold": ("warm", "fire", "blanket", "huddle"),
    "thermal": ("warm", "fire", "blanket", "huddle"),
    "fear": ("flee", "hide", "retreat", "escape"),
    # Interoceptive floor for a health deficit ("I am injured"): FLIGHT / FREEZE /
    # recover only. FIGHT (attack) is deliberately EXCLUDED — attacking when merely
    # injured with no threat present is wrong (review round, both lenses); the full
    # fight/flight/freeze/fawn response fires on a DANGER CUE at the Phase-1b reflex
    # tier (its own mechanism), not from interoception. "fawn"/appease and most of
    # these have no clean world affordance in the void body yet. No "block" keyword —
    # it false-matches place_block/mine_block. Keywords name defensive ACTIONS.
    "threat": ("flee", "hide", "retreat", "escape", "withdraw", "defend", "shelter"),
    "curiosity": ("examine", "look", "sense", "inspect"),
    "pain": ("rest", "heal", "tend", "withdraw"),
}


@functools.lru_cache(maxsize=8192)
def _signature_tokens(signature: str) -> frozenset[str]:
    """An event signature's content words (``scan_links_for_keywords``): split on ``:``/``_``/``-`` and normalized by
    ``memory/text.py``'s one standard. Memoized: enrichment scans every signature on every enrich, inside a < 50 ms
    budget."""
    from maxim.memory.text import key_tokens

    return frozenset(key_tokens(re.sub(r"[:_\-]+", " ", signature)))


class NAc(StoreFileOwnership):
    """Nucleus Accumbens - Causal inference and reward prediction engine.

    Learns event → outcome relationships through observation, enabling
    prediction of outcomes before taking actions.

    Integration points:
    - SCN: Temporal eligibility credit via ``_temporal_anchors``.
      First closed loop (2026-04-24): affordance concept nodes get
      ``TemporalSignature`` anchors at encoding time; ``distribute_reward``
      uses ``TemporalSignature.similarity()`` to credit nodes whose
      fast-decay traces expired but whose temporal phase matches the
      reward. Broader temporal pattern learning (tool reliability by
      time-of-day, oscillator-driven prediction) remains unbuilt.
    - Hippocampus: Query similar episodes for causal inference

    Example:
        nac = NAc()

        # Record an observation
        nac.observe(
            event_type="tool",
            event_signature="internet_search",
            outcome_type="tool_result",
            outcome_signature="success_with_results",
            outcome_valence=Valence.POSITIVE,
            delta_seconds=2.3,
            context={"mode": "exploration", "query_type": "factual"},
        )

        # Predict outcome for a potential action
        prediction = nac.predict(
            event_type="tool",
            event_signature="internet_search",
            context={"mode": "exploration", "query_type": "factual"},
        )
        if prediction:
            print(f"Expected: {prediction.predicted_outcome}")
            print(f"Confidence: {prediction.confidence:.2f}")
    """

    _store_name = "nac"  # StoreFileOwnership (#971): never saves over a file it did not read

    # P3.5 Stage 1 — BioSystemSnapshot Protocol envelope version.
    # Payload-layer legacy version string "1.0" is tombstoned; all future
    # migrations land at the envelope layer. See memory/snapshot.py docstring.
    schema_version: ClassVar[int] = 1
    # Event ids must be unique: the tool-pain bridge books and retires BY id (#1207), and time_ns ticks in
    # microseconds on some platforms, so two same-signature events in one tick would share an id. Ids need
    # only be unique within one instance, whose ``record_event`` reads this counter under ``self._lock``;
    # sharing the counter across instances is harmless.
    _event_seq: ClassVar[itertools.count[int]] = itertools.count()

    def __init__(self, config: NACConfig | None = None, ec: Any = None):
        config = config or NACConfig()
        # Apply env-var override for temporal_credit_weight if set
        tcw_env = os.environ.get("MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT")
        if tcw_env is not None:
            try:
                from dataclasses import replace

                tcw = max(0.05, min(1.0, float(tcw_env)))
                config = replace(config, temporal_credit_weight=tcw)
            except (ValueError, TypeError):
                pass
        # Apply env-var override for cluster_reward_bias_decay_tau if set.
        # Stricter than the temporal_credit_weight clamp pattern: invalid or
        # out-of-range values fall back to the default + emit a WARNING,
        # because the tau is a deliberately-tuned calibration knob (see
        # plan doc cluster_reward_bias_decay_tau_split.md) and silently
        # clamping to a bound would hide an operator misconfiguration.
        cluster_tau_env = os.environ.get("MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU")
        if cluster_tau_env is not None and cluster_tau_env.strip():
            from dataclasses import replace

            try:
                cluster_tau = float(cluster_tau_env)
            except (ValueError, TypeError):
                logger.warning(
                    "MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU=%r is not numeric; falling back to default %.1f",
                    cluster_tau_env,
                    config.cluster_reward_bias_decay_tau,
                )
            else:
                if 50.0 <= cluster_tau <= 1000.0:
                    config = replace(config, cluster_reward_bias_decay_tau=cluster_tau)
                else:
                    logger.warning(
                        "MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU=%s out of range "
                        "[50, 1000]; falling back to default %.1f",
                        cluster_tau,
                        config.cluster_reward_bias_decay_tau,
                    )
        self.config = config

        # Reward-bias ablation: when ``MAXIM_NAC_REWARD_BIAS_DISABLED=1`` the
        # ``_reward_bias`` surface is ablated end to end (write, reads, decay —
        # see the module-level note) and ``get_agent_tool_biases`` (the Wire-A
        # prompt read of cluster bias) returns empty. Read here
        # ONCE at construction (existing env-var pattern in this
        # __init__); changes after construction are not picked up.
        # See ``docs/experiments/37_cross_session_graduation.md``.
        self._reward_bias_disabled: bool = _read_nac_reward_bias_disabled_env()
        if self._reward_bias_disabled:
            logger.info(
                "NAc constructed with MAXIM_NAC_REWARD_BIAS_DISABLED=1 - "
                "reward bias ablated (credit_node / reward_bias / "
                "get_threshold_overrides / distribute_reward / decay_reward_biases "
                "no-op) and get_agent_tool_biases returns empty; "
                "_cluster_reward_bias writes and its recommend_action term are NOT gated"
            )

        # Thread safety: RLock for concurrent access from multi-agent party mode
        # and Mother Maxim's contribution processing. RLock (not Lock) because
        # record_outcome() calls _find_matching_link() which also reads _links.
        self._lock = threading.RLock()

        # Primary storage: event_signature → list of CausalLinks
        self._links: dict[str, list[CausalLink]] = {}

        # EC reference for causal pattern similarity registration (Phase 2)
        self._ec = ec

        # Provenance collector (wired by MaximAgent.wire_provenance)
        self._collector: Any = None

        # Index by outcome for reverse lookups
        self._outcome_index: dict[str, set[str]] = {}  # outcome_sig → link_ids

        # Pending events awaiting outcome attribution
        self._pending_events: list[dict[str, Any]] = []

        # Cold start priors: event_sig → (predicted_value, confidence)
        self._priors: dict[str, tuple[float, float]] = {}

        # P2: Per-node reward bias keyed by (agent_id, node_id).
        # Positive bias = node has been rewarded → EC should widen recognition radius.
        # Decays toward 0 over time when reinforcement stops.
        self._reward_bias: dict[tuple[str, str], float] = {}

        # Substrate exploration policy (substrate_exploration_policy.md, 1.1).
        # Per-(agent_id, tool) effective visit count for the novelty bonus in
        # recommend_action. Incremented on selection, decayed per-tick via
        # decay_exploration_visits(). Session-scoped (NOT persisted), like
        # eligibility traces. Only consulted when
        # config.substrate_explore_bonus_weight > 0.
        self._visit_count: dict[tuple[str, str], float] = {}

        # Sticky "ever selected this session" set, keyed (agent_id, tool).
        # Drives the explore-FIRST guarantee: a never-selected available tool
        # gets the FULL bonus weight (dominating any learned score), so every
        # available tool is tried exactly once before exploitation begins. The
        # 2026-06-17 spike showed that decaying novelty alone is leaky — per-tick
        # decay lets an already-tried high-alphabetical tool recover novelty and
        # re-win the name tiebreak, starving low-alphabetical interaction
        # affordances (hearth_warm_self/touch) that never get their first try.
        # The sticky set removes that re-exploration churn. NOT persisted.
        self._ever_selected: set[tuple[str, str]] = set()

        # P2: Eligibility traces — nodes that were recently active and
        # should receive credit when a reward arrives. Maps
        # (agent_id, node_id) → activation strength, written by the encoders and
        # TemporalCreditDistributor.record_event (not by PerceptTraceBuffer, which is Dormant).
        self._eligibility: dict[tuple[str, str], float] = {}

        # SCN temporal anchors for eligibility credit (affordance transfer).
        # When fast-decay traces expire, temporal anchors let distribute_reward
        # credit nodes that were activated in the same temporal phase as the
        # reward, via TemporalSignature.similarity(). Session-scoped — NOT
        # persisted (wall-clock timestamps go stale across sessions).
        self._temporal_anchors: dict[tuple[str, str], tuple[float, Any]] = {}
        # Maps (agent_id, node_id) → (original_activation, TemporalSignature)

        # Track 2 of grounded_language_acquisition.md Phase 0+: cluster-keyed
        # reward bias for substrate-primary action selection. Keyed by
        # (agent_id, cluster_id, tool_signature) → reward in
        # [-max_cluster_reward_bias, +max_cluster_reward_bias]. Bidirectional
        # like _goal_reward_bias (positive = "this tool worked here", negative
        # = "this tool failed here"). Wired by SensorEncoder via
        # propose_via_substrate, which captures the EC interoception cluster
        # id once per tick and passes it to recommend_action.
        self._cluster_reward_bias: dict[tuple[str, str, str], float] = {}
        # S1 (annotation_context_and_provenance.md): WHY a cluster bias exists —
        # the credit SOURCE, keyed identically to _cluster_reward_bias. The
        # substrate distinguishes drive relief from a bare tool-success floor at
        # write time (tool_dispatch branches on drive_potential_diff) and then
        # throws that away, so "strongly rewarding" reads the same whether the
        # agent's cold went away or a call merely returned True. Recording it
        # lets the prompt say which, so the LLM can judge APPLICABILITY instead
        # of pattern-matching a band. Vocabulary is CREDIT_SOURCES; a triple that
        # accumulates two different sources promotes to "mixed" (honest, and the
        # promotion is one-way — see _note_cluster_reward_source).
        self._cluster_reward_source: dict[tuple[str, str, str], str] = {}
        # 1.2 poison-resistance slice (coding_habits_oasis.md §4): the INHERENT
        # bias class — cluster biases distributed through Queen-tier curation
        # rather than learned locally ("innate fears": a human is born afraid
        # of falls and snakes because the species paid for them). Keys here are
        # a SUBSET of _cluster_reward_bias's keys. Semantics enforced elsewhere:
        # decay-exempt (decay_cluster_reward_biases skips these — innate fears
        # do not extinguish), tighten-only under merge (hivemind.merge), and
        # entry ONLY via Queen provenance at the ingestion adapter — no
        # learning path calls mark_inherent_bias (a locally-learned bias never
        # self-promotes; the safety floor must not contain a privilege
        # escalation). See docs/plans/archive/oasis_ingestion_contract.md §6.
        self._inherent_bias_keys: set[tuple[str, str, str]] = set()

        # |RPE| of the most recent outcome; see _note_rpe / last_rpe (D60).
        self._last_rpe: float = 0.0

        # Operant delayed-reward memory (cradle_mother, 2026-07-21): the
        # last ``(cluster_id, tool_signature)`` the agent executed, per
        # agent. Set by the substrate-primary action path when an action
        # runs; consumed by ``credit_operant_reward`` when an EXTERNAL,
        # caregiver-caused drive relief arrives (e.g. a mother feeding the
        # infant *because* it oriented). This is the mirror image of the
        # ``_drive_potential_diff`` self_effect motor-credit: that path
        # deliberately EXCLUDES a caregiver's ``target_effect`` (so the
        # caregiver's own policy isn't credited by the recipient's relief);
        # operant conditioning credits the RECIPIENT's own recent action by
        # the relief IT experienced. Session-scoped, NOT persisted — an
        # operant contingency is a within-episode learning signal; the
        # durable trace lives in ``_cluster_reward_bias`` (which IS
        # persisted). Overwritten on each action, so the feed at turn T
        # credits the action from T-1 that produced the fed orientation.
        self._pending_operant_action: dict[str, tuple[str, str]] = {}

        # Goal-level reward bias: tracks whether deliberation under a goal
        # type historically produces good outcomes.  Keyed by goal string.
        # Range: [-max_reward_bias, +max_reward_bias] — UNLIKE _reward_bias
        # which clamps to [0, max].  Positive = direct pathway "go" (lower
        # ThoughtGate threshold), negative = indirect pathway "no-go" (raise
        # threshold, skip deliberation).  Persisted across sessions.
        self._goal_reward_bias: dict[str, float] = {}

        # Wire 2 (release_0_9_1.md Stage 3, lifted from
        # bio_emergent_persona_foundations.md § Wire 2): per-agent
        # percept-level valence keyed by ``(agent_id, entity_class,
        # failure_mode)`` → float in ``[-max_percept_valence,
        # +max_percept_valence]``.  Pavlovian fear conditioning — a
        # percept (independent of action context) acquires learned
        # valence by being co-present at the moment a pain signal fires.
        # The PainBus subscriber ``create_percept_valence_subscriber``
        # writes here; ``TextSalienceScorer._compute_salience`` reads
        # ``get_percept_aversions`` to modulate salience.
        #
        # Disjoint from ``_cluster_reward_bias`` (Wire-A) by construction:
        # Wire-A writes on ``(agent_id, cluster_id, tool_signature)`` via
        # ``update_cluster_reward`` from ``record_outcome``; Wire 2 writes
        # on ``(agent_id, entity_class, failure_mode)`` via the new
        # subscriber.  Different maps, different key shapes — pre-merge
        # review verified no double-attribution.  (See
        # ``docs/plans/archive/pain_bus_unification.md`` for the latent-bridge ×
        # subscriber trap reference.)
        #
        # Persistence: ``f"{aid}\x1f{ec}\x1f{fm}"`` join mirrors
        # ``_cluster_reward_bias``'s ASCII unit-separator encoding so
        # entity_class / failure_mode values containing ``:`` (drive
        # spec names like ``drive:hunger``) round-trip cleanly.
        # ``_format_version`` bumped from 1.0 → 1.1 on the NAc dump;
        # backward-compat reader returns empty dict for older payloads.
        self._percept_valences: dict[tuple[str, str, str], float] = {}

        # Wire 4 (Exp 58, 1.3 Phase 1): situation-keyed fear —
        # (agent_id, cluster_id, failure_mode) → valence in
        # [-max_cluster_fear, 0]. Same ``\x1f`` persistence encoding as
        # the sibling triple-keyed maps. Written by the pain→cluster-fear
        # subscriber against ``_noted_active_clusters``; NOT touched by
        # per-tick decay (extinction is re-learning, not a timer — Exp 58
        # bio lens SF-2); wall-decays in the SLOW 7-day class.
        self._cluster_fear: dict[tuple[str, str, str], float] = {}
        # The per-tick active-cluster stash the fear subscriber reads —
        # {agent_id: {modality: cluster_id}}, noted by the agent loop
        # right after each tick's encode (the ``set_pending_operant_action``
        # precedent: loop-owned state stashed ON NAc so PainBus subscribers
        # need only the NAc handle). Runtime-ephemeral: never persisted.
        self._noted_active_clusters: dict[str, dict[str, str]] = {}

        # Wire 1 (release_0_9_1.md Stage 4): per-(agent_id, event_signature)
        # Welford online variance state for the reward signal across
        # outcomes. Variance lives here, NOT on CausalLink: link IDs key
        # on ``outcome_signature`` (which embeds valence), so each
        # (event, outcome_valence) pair allocates a separate link and
        # per-link variance is structurally 0 for binary success/failure
        # — the "is this tool reliable" signal Wire 1 surfaces requires
        # variance over the cross-link outcome distribution. See the
        # ``CausalLink`` class docstring and the CLAUDE.md lesson
        # "Key-embedded values produce structurally-degenerate
        # statistics" for the generalised rule.
        #
        # Value shape: ``{"mean": float, "m2": float, "n": float}`` with
        # ``variance = m2 / n``. ``n`` is float-typed (not int) so the
        # in-place ``+= 1.0`` update keeps the dict's value type uniform
        # across every entry — load_state then needs one coerce path,
        # not two. The accumulator is lifetime-cumulative: there is NO
        # decay surface today (in contrast to ``_reward_bias`` which has
        # ``decay_reward_biases``). Across a long-lived NAc the count
        # grows monotonically; float64 precision holds variance stable
        # well past 10⁹ samples on binary {0, 0.5, 1} rewards. If a
        # forgetting curve is wanted post-1.0, the per-tick hook in
        # ``agent_loop.py`` section 8.5 is the place to add a decay
        # call.
        #
        # Update site: ``_record_outcome_impl`` runs the Welford update
        # exactly once per outcome under ``self._lock``. The
        # eligibility-trace credit-distribution path
        # (``distribute_reward``) operates on ``_reward_bias`` and does
        # NOT touch this state. Read sites
        # (``get_action_risk_profile``, ``_predict_impl`` /
        # ``predict_all_outcomes`` for ``OutcomePrediction.uncertainty_interval``)
        # acquire ``self._lock`` before reading ``state["m2"] /
        # state["n"]``. **The dict value is mutated in-place under the
        # lock — a future refactor that replaces
        # ``state["n"] += 1.0`` with ``self._event_outcome_welford[key]
        # = state.copy()`` would silently lose updates between getter
        # and setter if the lock is held across only one of the two
        # operations.** Keep the read-modify-write tight.
        #
        # **Producer entry-point asymmetry (Wire 1 SCOPE):** outcome
        # observations that flow through ``record_outcome`` /
        # ``record_outcome_full`` update Welford; observations that go
        # through ``observe()`` (the direct-attribution API used by
        # planner-style consumers) DO NOT. The asymmetry is documented
        # on ``observe()``'s docstring and pinned by a regression test
        # ``test_observe_path_does_not_update_welford`` —  if a future
        # consumer relies on ``get_action_risk_profile`` after calling
        # only ``observe()``, the variance map will be empty and the
        # test catches the divergence at import time. Unifying the two
        # entry points is post-1.0 cleanup (touch the Welford update
        # site once instead of factoring it into a helper).
        #
        # Per-agent stash discipline (CC4): required ``agent_id`` key
        # comes from ``event_context.get("agent_id")``. Outcomes whose
        # context lacks the tag (raw-loop test callers) are skipped —
        # the silent-no-op shape this codebase pushes structurally
        # elsewhere (e.g. ``build_executor(pain_bus=...)``) is
        # protected here by the test
        # ``test_record_outcome_without_agent_id_skips_welford`` in
        # tests/unit/test_wire_1_risk_annotation.py.
        #
        # **CONTEXT-AVERAGING THESIS CAVEAT:** the key is
        # ``(agent_id, event_signature)`` — NOT
        # ``(agent_id, event_signature, context_hash)``. This averages
        # variance across all contexts the agent has used the tool in.
        # A substrate that genuinely encoded context-conditioned
        # outcome predictability would route through
        # ``(agent_id, event_signature, context_hash)`` so a tool that
        # is reliable against straw dummies but erratic against
        # armored knights surfaces as TWO distinct entries the LLM can
        # read separately. Wire 1 ships the context-averaged version
        # to keep the 0.9.1 surface narrow; the context-conditioned
        # version is post-1.0 cleanup if Roy-3 finds the averaged
        # surface insufficient.
        self._event_outcome_welford: dict[tuple[str, str], dict[str, float]] = {}

        # Stats
        self._total_observations = 0

    def _generate_link_id(self, event_sig: str, outcome_sig: str, context_hash: str) -> str:
        """Generate unique ID for a causal link."""
        return causal_link_id(event_sig, outcome_sig, context_hash)

    def _hash_context(self, context: dict[str, Any]) -> str:
        """Create a hashable representation of context."""
        return hash_link_context(context)

    def _context_similarity(self, ctx1: dict[str, Any], ctx2: dict[str, Any]) -> float:
        """How well does ctx1 appear inside ctx2? (0.0-1.0)

        Directional: the denominator is ``len(ctx1)``, not the union of
        keys. Semantics: "how much of the pending event's context is
        matched by the outcome context (or: how much of a stored link's
        event context is matched by the current query context)?"

        This convention is load-bearing: every caller in this file
        passes the pending-event / stored-link side as ``ctx1`` and the
        outcome / current-query side as ``ctx2``. The outcome /
        query side is allowed to carry EXTRA keys that ctx1 doesn't
        have — those extras DO NOT dilute the similarity score. Keys
        present in ctx1 but absent from ctx2 count as misses because
        they're the things the event was conditioned on and the
        outcome couldn't confirm.

        Pre-Stage-2 this function used ``len(keys_union)`` as the
        denominator, which meant any caller passing a richer context
        on the outcome side (e.g., ``ToolPainBridge._on_embodiment_pain``
        passing 7 cause-description keys) would dilute legitimate
        2-key pending-event matches below the
        ``context_similarity_threshold`` (0.5 default). This was a
        silent learning failure: pending events never linked to
        pain outcomes, causal-link buffers filled with unlinked
        events, and nac.predict() returned None for actions that
        had clearly produced pain in the past. The pre-merge review
        round for Substrate P2 Stage 2 caught this.

        Callers must pass arguments in (event_or_stored, outcome_or_query)
        order. See ``_record_outcome_impl`` line ~322 and ``predict``
        line ~581 for the canonical call sites.
        """
        if not ctx1 or not ctx2:
            return 0.5  # Neutral if no context

        matches = 0.0
        for key in ctx1:
            v1 = ctx1[key]
            v2 = ctx2.get(key)
            if v1 == v2:
                matches += 1
            elif v1 is not None and v2 is not None:
                if isinstance(v1, str) and isinstance(v2, str):
                    if v1.lower() == v2.lower():
                        matches += 0.8

        return matches / len(ctx1)

    # ─────────────────────────────────────────────────────────────────────────
    # COLD START PRIORS
    # ─────────────────────────────────────────────────────────────────────────

    def set_prior(
        self,
        event_type: str,
        event_id: str,
        predicted_value: float,
        confidence: float,
    ) -> None:
        """Set a prior prediction for cold start.

        Args:
            event_type: Type of event (e.g., "tool")
            event_id: Identifier (e.g., "internet_search")
            predicted_value: Expected outcome (0-1)
            confidence: Confidence in prior (typically low, ~0.3)
        """
        self._priors[f"{event_type}:{event_id}"] = (predicted_value, confidence)

    # ─────────────────────────────────────────────────────────────────────────
    # EVENT RECORDING
    # ─────────────────────────────────────────────────────────────────────────

    def record_event(
        self,
        event_type: str,
        event_signature: str,
        context: dict[str, Any] | None = None,
        memory_id: str | None = None,
    ) -> str:
        """Record an event that may later be linked to an outcome.

        Call this when an action is taken. Later, when an outcome occurs,
        call record_outcome() to create the causal link.

        Returns:
            Event ID for later outcome attribution.
        """
        with self._lock:
            now = time.time()
            event_id = f"{event_signature}:{time.time_ns()}:{next(self._event_seq)}"

            # Age-prune stale events (no outcome ever arrived within 2× the
            # temporal window) so the buffer doesn't leak in failure-heavy runs.
            stale_cutoff = now - (self.config.temporal_window_seconds * 2)
            if self._pending_events and self._pending_events[0]["timestamp"] < stale_cutoff:
                self._pending_events = [e for e in self._pending_events if e["timestamp"] >= stale_cutoff]

            self._pending_events.append(
                {
                    "id": event_id,
                    "type": event_type,
                    "signature": event_signature,
                    "context": context or {},
                    "memory_id": memory_id,
                    "timestamp": now,
                }
            )

            # Hard cap in case of pathological bursts (keep most recent).
            if len(self._pending_events) > self.config.max_pending_events:
                self._pending_events = self._pending_events[-self.config.max_pending_events :]

            return event_id

    def discard_pending_event(self, event_id: str) -> bool:
        """Retire one pending event by its id, without booking an outcome (#1207).

        An invocation whose outcome is never booked (a failure nothing attributes, a call that never
        ran) must not stay pending: an outcome attributed by SIGNATURE would book it too, so a failure
        could be credited by a later success. The caller that recorded the event retires it when the
        event's lifecycle ends. Returns whether an event was removed (``False`` if it was already
        consumed by an outcome, aged out, or never existed).
        """
        with self._lock:
            before = len(self._pending_events)
            self._pending_events = [e for e in self._pending_events if e["id"] != event_id]
            return len(self._pending_events) != before

    def record_outcome(
        self,
        event_type: str,
        event_id: str,
        outcome_valence: Valence,
        context: dict[str, Any] | None = None,
        memory_id: str | None = None,
        prediction_context: PredictionContext | None = None,
    ) -> list[CausalLink]:
        """Record an outcome and attribute it to recent events.

        Simplified API for common case where we know the event.

        Args:
            event_type: Type of event
            event_id: Event signature (e.g., tool name)
            outcome_valence: Quality of outcome
            context: Current context. **Tag with ``"agent_id"`` to
                feed Wire 1's outcome-variance accumulator**
                (``_event_outcome_welford``) — outcomes without
                ``context["agent_id"]`` silently skip the Welford
                update per the CC4 stash rule, so
                ``get_action_risk_profile`` returns an empty profile
                for an agent whose producers forgot the tag. The
                regression test
                ``test_record_outcome_without_agent_id_skips_welford``
                pins this contract.
            memory_id: Hippocampus memory ID if available

        Returns:
            List of CausalLinks that were updated.
        """
        return self.record_outcome_full(
            outcome_type="result",
            outcome_signature=f"{event_id}:{outcome_valence.value}",
            outcome_valence=outcome_valence,
            context=context,
            memory_id=memory_id,
            attributed_event_signature=event_id,
        )

    def record_outcome_full(
        self,
        outcome_type: str,
        outcome_signature: str,
        outcome_valence: Valence,
        context: dict[str, Any] | None = None,
        memory_id: str | None = None,
        attributed_event_id: str | None = None,
        attributed_event_signature: str | None = None,
        prediction_context: "PredictionContext | None" = None,
    ) -> list[CausalLink]:
        """Record an outcome and attribute it to recent events (full API).

        Args:
            outcome_type: Category of outcome
            outcome_signature: Specific outcome identifier
            outcome_valence: Quality of outcome
            context: Current context for context-sensitive learning
            memory_id: Hippocampus memory ID if available
            attributed_event_id: If known, the specific event ID
            attributed_event_signature: If known, the event signature

        Returns:
            List of CausalLinks that were created or updated.
        """
        with self._lock:
            updated_links = self._record_outcome_impl(
                outcome_type,
                outcome_signature,
                outcome_valence,
                context,
                memory_id,
                attributed_event_id,
                attributed_event_signature,
            )

        # Surface NOVEL causal-link formations as LEARN headlines OUTSIDE
        # the lock — first-time observation of an (event_signature →
        # outcome_signature) pair is a "the agent just learned something
        # new" moment that belongs in the headline channel.  Subsequent
        # observations of the same pair stay at BIO tier via the existing
        # ``sim_nac_learn`` emission below.
        novel = [link for link in updated_links if link.observation_count == 1]
        if novel:
            try:
                from maxim.simulation.sim_logger import sim_learn

                for link in novel:
                    valence_str = getattr(link.outcome_valence, "value", str(link.outcome_valence))
                    sim_learn(
                        f"new causal link: {link.event_signature[:24]} → {link.outcome_signature[:24]}",
                        detail=f"valence={valence_str}, RPE={link.last_rpe:+.2f}",
                        source="NAc",
                        event=link.event_signature,
                        outcome=link.outcome_signature,
                        valence=valence_str,
                    )
            except Exception:
                log_swallowed_exception()

        return updated_links

    def _record_outcome_impl(
        self,
        outcome_type: str,
        outcome_signature: str,
        outcome_valence: Valence,
        context: dict[str, Any] | None = None,
        memory_id: str | None = None,
        attributed_event_id: str | None = None,
        attributed_event_signature: str | None = None,
    ) -> list[CausalLink]:
        """Internal implementation — called under self._lock."""
        now = time.time()
        context = context or {}
        updated_links: list[CausalLink] = []

        # Find events within temporal window
        events_to_link = []
        remaining_events = []

        for event in self._pending_events:
            delta = now - event["timestamp"]

            if delta <= self.config.temporal_window_seconds:
                # Check if this is the attributed event
                if attributed_event_id and event["id"] == attributed_event_id:
                    events_to_link.append((event, delta))
                elif attributed_event_signature and event["signature"] == attributed_event_signature:
                    events_to_link.append((event, delta))
                elif not attributed_event_id and not attributed_event_signature:
                    # No specific attribution, check context similarity
                    ctx_sim = self._context_similarity(event["context"], context)
                    if ctx_sim >= self.config.context_similarity_threshold:
                        events_to_link.append((event, delta))
                    else:
                        remaining_events.append(event)
                else:
                    remaining_events.append(event)
            elif delta > self.config.temporal_window_seconds * 2:
                pass  # Event too old, discard
            else:
                remaining_events.append(event)

        self._pending_events = remaining_events

        # Create or update causal links
        for event, delta in events_to_link:
            ctx_hash = self._hash_context(event["context"])
            link_id = self._generate_link_id(event["signature"], outcome_signature, ctx_hash)

            # Find existing link or create new one
            event_links = self._links.setdefault(event["signature"], [])
            existing_link = None
            for link in event_links:
                if link.id == link_id:
                    existing_link = link
                    break

            if existing_link:
                existing_link.record_observation(
                    delta_seconds=delta,
                    valence=outcome_valence,
                    memory_id=memory_id or event.get("memory_id"),
                    context=context,
                )
                existing_link.update_prediction_rw(outcome_valence, learning_rate=self.config.base_learning_rate)
                self._note_rpe(existing_link.last_rpe)
                # Register established causal patterns in EC similarity space
                if self._ec is not None and existing_link.observation_count >= 3:
                    self._register_causal_in_ec(existing_link)
                updated_links.append(existing_link)
            else:
                new_link = CausalLink(
                    id=link_id,
                    event_type=event["type"],
                    event_signature=event["signature"],
                    event_context=event["context"],
                    outcome_type=outcome_type,
                    outcome_signature=outcome_signature,
                    outcome_valence=outcome_valence,
                    temporal_delta=TemporalDelta(observed_deltas=(delta,)),
                    observation_count=1,
                    confidence=0.5,
                    memory_ids=[memory_id] if memory_id else [],
                )
                # Bootstrap RPE on first observation so callers
                # can gauge surprise even for novel events. Noted AFTER the
                # update: before it, ``last_rpe`` is None, ``_note_rpe``
                # ignores None, and NAc.last_rpe kept the PREVIOUS outcome's
                # surprise on exactly the most novel events (#850).
                new_link.update_prediction_rw(
                    outcome_valence,
                    learning_rate=self.config.base_learning_rate,
                )
                self._note_rpe(new_link.last_rpe)
                event_links.append(new_link)
                updated_links.append(new_link)

                # Update outcome index
                self._outcome_index.setdefault(outcome_signature, set()).add(link_id)

            self._total_observations += 1

        # Wire 1 (release_0_9_1.md Stage 4): NAc-level Welford on the
        # reward signal, keyed by (agent_id, event_signature). Fires
        # EXACTLY ONCE per outcome regardless of how many links were
        # touched in the loop above (events_to_link can contain
        # multiple pending events that all map to the same outcome —
        # the variance signal at the agent×tool grain should not
        # double-count them). The Welford state is updated under the
        # same self._lock that wraps record_outcome_full's call to
        # _record_outcome_impl, so reads from get_action_risk_profile
        # see a consistent snapshot. Skips when agent_id is absent
        # (CC4 silent-no-op trade-off — tagged in the docstring +
        # protected by a regression test).
        agent_id = context.get("agent_id")
        if agent_id and events_to_link:
            # Pick the event_signature from the first linked event. When
            # the outcome attributes to multiple events with different
            # event_signatures (a possibility under context-similarity
            # attribution), we accumulate variance per the FIRST event_sig
            # to avoid over-counting. The downstream consumer (tool
            # annotation) iterates events one at a time anyway.
            event_sig_for_welford = events_to_link[0][0]["signature"]
            reward = _VALENCE_TO_REWARD.get(outcome_valence, 0.5)
            key = (agent_id, event_sig_for_welford)
            state = self._event_outcome_welford.get(key)
            if state is None:
                state = {"mean": 0.0, "m2": 0.0, "n": 0.0}
                self._event_outcome_welford[key] = state
            state["n"] += 1.0
            n = state["n"]
            delta = reward - state["mean"]
            state["mean"] += delta / n
            delta2 = reward - state["mean"]
            state["m2"] += delta * delta2

        self._enforce_limits()

        # Log causal learning activity (P3g — Tier 2). The links are already written: a raise here
        # would report a booked outcome as unbooked, and the caller would book it again (#1221 2a).
        if hasattr(self, "_collector") and self._collector and self._collector.verbosity >= 1:
            from maxim.provenance.types import PipelineStage, ProvenanceRef

            for link in updated_links:
                try:
                    self._collector.log_activity(
                        PipelineStage.LEARNING,
                        "nac",
                        f"Causal: {link.event_signature} → {link.outcome_signature} "
                        f"(V={link.predicted_value:.2f}, n={link.observation_count})",
                        sources=[ProvenanceRef("nac", link.id, link.event_signature)],
                    )
                except Exception:
                    log_swallowed_exception(site="nac.py:_record_outcome_impl:collector")

        # Simulation verbosity — use structured sim_nac_learn for display + JSONL
        for link in updated_links:
            try:
                from maxim.simulation.sim_logger import sim_nac_learn

                sim_nac_learn(
                    event=link.event_signature,
                    outcome=link.outcome_signature,
                    confidence=link.confidence,
                    rpe=link.last_rpe,
                    link_type="updated" if link.observation_count > 1 else "new",
                )
            except Exception:
                log_swallowed_exception()

        return updated_links

    def observe(
        self,
        event_type: str,
        event_signature: str,
        outcome_type: str,
        outcome_signature: str,
        outcome_valence: Valence,
        delta_seconds: float,
        context: dict[str, Any] | None = None,
        memory_id: str | None = None,
    ) -> CausalLink:
        """Directly observe a complete causal relationship.

        Use this when you have both the event and outcome together — for
        example, when recording a plan outcome where you already know the
        tool that was called and whether it succeeded. Unlike
        :meth:`record_outcome`, this does NOT require the event to have
        been previously enqueued in ``_pending_events``; it creates the
        causal link directly.

        **Wire 1 divergence (release_0_9_1.md Stage 4):** this entry
        point does NOT update ``_event_outcome_welford``. Outcomes
        recorded via ``observe()`` are invisible to
        ``get_action_risk_profile``; ``OutcomePrediction.uncertainty_interval``
        reverts to the ``(0.0, 0.0)`` sentinel for events whose only
        history flowed through here. Production tool dispatch goes
        through ``record_outcome`` so the asymmetry is invisible
        in-band; the planner-style direct-attribution callers that
        prefer ``observe()`` are the surface where this matters. The
        regression test ``test_observe_path_does_not_update_welford``
        pins the divergence so a future consumer notices the gap. Post-
        1.0 cleanup is to factor the Welford update into a helper that
        both entry points share.
        """
        context = context or {}
        ctx_hash = self._hash_context(context)
        link_id = self._generate_link_id(event_signature, outcome_signature, ctx_hash)

        with self._lock:
            event_links = self._links.setdefault(event_signature, [])

            # Find or create link
            existing_link = None
            for link in event_links:
                if link.id == link_id:
                    existing_link = link
                    break

            if existing_link:
                existing_link.record_observation(
                    delta_seconds=delta_seconds,
                    valence=outcome_valence,
                    memory_id=memory_id,
                    context=context,
                )
                existing_link.update_prediction_rw(outcome_valence, learning_rate=self.config.base_learning_rate)
                self._note_rpe(existing_link.last_rpe)
                self._total_observations += 1
                try:
                    from maxim.simulation.sim_logger import sim_nac_learn

                    sim_nac_learn(
                        event=event_signature,
                        outcome=outcome_signature,
                        confidence=existing_link.confidence,
                        rpe=existing_link.last_rpe,
                        link_type="observed",
                    )
                except Exception:
                    log_swallowed_exception()
                return existing_link

            new_link = CausalLink(
                id=link_id,
                event_type=event_type,
                event_signature=event_signature,
                event_context=context,
                outcome_type=outcome_type,
                outcome_signature=outcome_signature,
                outcome_valence=outcome_valence,
                temporal_delta=TemporalDelta(observed_deltas=(delta_seconds,)),
                observation_count=1,
                confidence=0.5,
                memory_ids=[memory_id] if memory_id else [],
            )
            # Bootstrap RPE on first observation so callers
            # can gauge surprise even for novel events.
            new_link.update_prediction_rw(
                outcome_valence,
                learning_rate=self.config.base_learning_rate,
            )
            self._note_rpe(new_link.last_rpe)
            event_links.append(new_link)
            self._outcome_index.setdefault(outcome_signature, set()).add(link_id)
            self._total_observations += 1
            self._enforce_limits()
            try:
                from maxim.simulation.sim_logger import sim_nac_learn

                sim_nac_learn(
                    event=event_signature,
                    outcome=outcome_signature,
                    confidence=new_link.confidence,
                    rpe=new_link.last_rpe,
                    link_type="new_observed",
                )
            except Exception:
                log_swallowed_exception()
            # Capture new-link payload for the OUTSIDE-the-lock LEARN
            # headline emission below.  ``observe`` is the direct-observation
            # API (caller already attributed event → outcome), so any new
            # link here is a first-time observation that warrants a
            # CLEAN-tier headline.  ``outcome_valence`` is the ``Valence``
            # enum — capture its ``.value`` string for display.
            _new_link_summary: tuple[str, str, str, float] | None = (
                new_link.event_signature,
                new_link.outcome_signature,
                getattr(new_link.outcome_valence, "value", str(new_link.outcome_valence)),
                new_link.last_rpe,
            )

        # Outside the lock — surface novel causal links as LEARN headlines.
        if _new_link_summary is not None:
            try:
                from maxim.simulation.sim_logger import sim_learn

                event_sig, outcome_sig, valence_str, rpe = _new_link_summary
                sim_learn(
                    f"new causal link: {event_sig[:24]} → {outcome_sig[:24]}",
                    detail=f"valence={valence_str}, RPE={rpe:+.2f}",
                    source="NAc",
                    event=event_sig,
                    outcome=outcome_sig,
                    valence=valence_str,
                )
            except Exception:
                log_swallowed_exception()
        return new_link

    # ─────────────────────────────────────────────────────────────────────────
    # PREDICTION
    # ─────────────────────────────────────────────────────────────────────────

    def predict(
        self,
        event_type: str,
        event_signature: str,
        context: dict[str, Any] | None = None,
        prediction_context: "PredictionContext | None" = None,
    ) -> OutcomePrediction | None:
        """Predict the outcome of a potential event/action.

        Uses learned causal links to predict:
        - What outcome is likely
        - How long until the outcome
        - Confidence in the prediction

        Args:
            event_type: Type of event being considered
            event_signature: Signature of the potential event
            context: Current context for context-sensitive prediction

        Returns:
            OutcomePrediction if any relevant links exist, None otherwise.
        """
        with self._lock:
            result = self._predict_impl(event_type, event_signature, context)
        # Log prediction outside lock to avoid import-under-lock.
        #
        # The payload is built OUTSIDE the guard on purpose (#861). It used to sit inside, reading
        # a field ``OutcomePrediction`` does not have -- so every prediction raised an
        # ``AttributeError`` here, the guard swallowed it, and the sim log lost every NAc
        # prediction while the predictions themselves were fine. A guard meant for the logging
        # subsystem was catching this method's own bug. Same principle as
        # ``memory/layer.py::activate_after_use``: build the content first, then hand it to a call
        # that cannot cost you what you already have.
        outcomes = [(result.predicted_outcome, result.confidence)] if result is not None else []
        try:
            from maxim.simulation.sim_logger import sim_nac_predict

            sim_nac_predict(event=event_signature, outcomes=outcomes)
        except Exception:
            log_swallowed_exception()
        return result

    def _predict_impl(
        self,
        event_type: str,
        event_signature: str,
        context: dict[str, Any] | None = None,
    ) -> OutcomePrediction | None:
        """Internal implementation — called under self._lock."""
        context = context or {}
        event_links = self._links.get(event_signature, [])

        # Phase 3: augment with EC-similar causal patterns
        if self._ec is not None and self.config.use_ec_similarity:
            try:
                from maxim.similarity.signature import SituationSignature

                sig = SituationSignature(
                    structural_hash=hash(event_signature),
                    temporal_hash=(0, 0, 0, 0),
                    tool_name=(event_signature.split(":")[-1] if ":" in event_signature else event_signature),
                    outcome_type="",
                    mode="",
                    goal_keywords=tuple((context or {}).get("goal", "").split()[:3]),
                    context_hash=(hash(frozenset(sorted((context or {}).items()))) if context else 0),
                    semantic_hash=(),
                )
                similar = self._ec.find_similar(sig, k=10, min_similarity=0.5)
                existing_ids = {id(lnk) for lnk in event_links}
                for causal_id, score in similar:
                    if causal_id.startswith("causal:"):
                        link_id = causal_id[7:]
                        link = self._get_link_by_id(link_id)
                        if link and id(link) not in existing_ids:
                            event_links = list(event_links) + [link]
                            existing_ids.add(id(link))
            except Exception:
                log_swallowed_exception()  # EC query is best-effort

        if not event_links:
            # Check priors
            prior_key = f"{event_type}:{event_signature}"
            if prior_key in self._priors:
                pred_val, conf = self._priors[prior_key]
                return OutcomePrediction(
                    event_signature=event_signature,
                    predicted_outcome="unknown",
                    predicted_valence=(Valence.POSITIVE if pred_val > 0.6 else Valence.NEUTRAL),
                    predicted_value=pred_val,
                    predicted_delay=0.0,
                    delay_bounds=(0.0, 0.0),
                    confidence=conf,
                    contributing_links=[],
                    context_match=0.0,
                )
            return None

        # Filter to high-confidence links
        valid_links = [link for link in event_links if link.confidence >= self.config.min_confidence_threshold]

        if not valid_links:
            return None

        # Score links by context similarity and confidence
        scored_links: list[tuple[CausalLink, float]] = []
        for link in valid_links:
            ctx_sim = self._context_similarity(link.event_context, context)
            score = link.confidence * (0.5 + 0.5 * ctx_sim)
            scored_links.append((link, score))

        scored_links.sort(key=lambda x: x[1], reverse=True)
        best_link, best_score = scored_links[0]

        # Context match floor — don't surface predictions from completely wrong contexts
        best_ctx_match = self._context_similarity(best_link.event_context, context)
        if best_ctx_match < 0.2:
            return None

        contributing_ids = [link.id for link, _ in scored_links[:5]]
        expected_delay, lower, upper = best_link.temporal_delta.predict_delay()

        return OutcomePrediction(
            event_signature=event_signature,
            predicted_outcome=best_link.outcome_signature,
            predicted_valence=best_link.outcome_valence,
            predicted_value=best_link.predicted_value,
            predicted_delay=expected_delay,
            delay_bounds=(lower, upper),
            confidence=best_score,
            contributing_links=contributing_ids,
            context_match=best_ctx_match,
            uncertainty_interval=self._uncertainty_for(event_signature, best_link.predicted_value, context),
        )

    def _uncertainty_for(
        self,
        event_signature: str,
        predicted_value: float,
        context: dict[str, Any] | None,
    ) -> tuple[float, float]:
        """Compute Wire 1 uncertainty interval for an OutcomePrediction.

        Single source of truth shared by ``_predict_impl`` and
        ``predict_all_outcomes`` so the two sibling methods cannot
        diverge silently. Returns ``(predicted_value − std,
        predicted_value + std)`` clamped to ``[0, 1]`` where
        ``std = sqrt(NAc._event_outcome_welford[(agent_id, event_signature)] m2 / n)``.

        Returns the ``(0.0, 0.0)`` sentinel when:
          - the prediction context lacks ``agent_id``
            (no per-agent stash key can be formed),
          - no Welford state exists for the (agent_id, event_signature)
            pair (cold-start, OR producer used ``observe()`` which
            doesn't update Welford — see ``observe()`` docstring),
          - ``n < 2`` (variance undefined for one sample),
          - ``variance == 0`` (all observations identical reward).
        """
        ctx = context or {}
        agent_id = ctx.get("agent_id")
        if not agent_id:
            return (0.0, 0.0)
        welford = self._event_outcome_welford.get((agent_id, event_signature))
        if welford is None or welford["n"] < 2:
            return (0.0, 0.0)
        variance = welford["m2"] / welford["n"]
        if variance <= 0.0:
            return (0.0, 0.0)
        std = math.sqrt(variance)
        return (max(0.0, predicted_value - std), min(1.0, predicted_value + std))

    def predict_all_outcomes(
        self,
        event_type: str,
        event_signature: str,
        context: dict[str, Any] | None = None,
        prediction_context: "PredictionContext | None" = None,
    ) -> list[OutcomePrediction]:
        """Predict all possible outcomes for an event."""
        context = context or {}
        event_links = self._links.get(event_signature, [])

        predictions = []
        seen_outcomes: set[str] = set()

        for link in event_links:
            if link.confidence < self.config.min_confidence_threshold:
                continue
            if link.outcome_signature in seen_outcomes:
                continue

            ctx_sim = self._context_similarity(link.event_context, context)
            score = link.confidence * (0.5 + 0.5 * ctx_sim)
            expected_delay, lower, upper = link.temporal_delta.predict_delay()

            predictions.append(
                OutcomePrediction(
                    event_signature=event_signature,
                    predicted_outcome=link.outcome_signature,
                    predicted_valence=link.outcome_valence,
                    predicted_value=link.predicted_value,
                    predicted_delay=expected_delay,
                    delay_bounds=(lower, upper),
                    confidence=score,
                    contributing_links=[link.id],
                    context_match=ctx_sim,
                    # Wire 1: shared helper with _predict_impl so both
                    # sibling methods populate uncertainty consistently.
                    uncertainty_interval=self._uncertainty_for(event_signature, link.predicted_value, context),
                )
            )
            seen_outcomes.add(link.outcome_signature)

        predictions.sort(key=lambda p: p.confidence, reverse=True)
        return predictions

    # ─────────────────────────────────────────────────────────────────────────
    # QUERIES
    # ─────────────────────────────────────────────────────────────────────────

    def get_links_for_event(
        self,
        event_signature: str,
        prediction_context: "PredictionContext | None" = None,
    ) -> list[CausalLink]:
        """Get all causal links originating from an event type."""
        return self._links.get(event_signature, [])

    def scan_links_for_keywords(
        self,
        keywords: list[str],
        *,
        min_keyword_length: int = 3,
        min_confidence: float = 0.3,
        max_matches: int = 10,
    ) -> list[CausalLink]:
        """Find causal links whose event signature shares a content word with the keywords.

        Companion to ``get_links_for_event`` for narrative-keyword queries
        where the caller doesn't know the exact stored signature. Tool
        events are stored under canonical signatures like
        ``tool:rusty_sword_slash``; a query keyword ``rusty`` or ``slash``
        finds those links. Both sides go through ``memory/text.py``'s one
        standard (Session R, owner decision D3): the signature is split on
        ``:``/``_``/``-`` and normalized, then intersected with the keywords'
        tokens. Substring containment broke on lemmas ("berry" vs
        ``eat_berries``). The namespace segment (``tool:``, ``drive:``, ...)
        is kept, as substring matching kept it: a keyword "tool" still
        matches every tool link.

        Returns links sorted by confidence descending, deduplicated by
        link id, capped at ``max_matches``. Keywords shorter than
        ``min_keyword_length`` are dropped.
        """
        if not keywords:
            return []
        from maxim.memory.text import settle_key

        # The keywords arrive KEYED (enrichment's ``key_tokens``): settled, never re-tokenized (design review S1/SF2)
        kw_tokens = {settle_key(kw.lower()) for kw in keywords if kw and len(kw) >= min_keyword_length}
        if not kw_tokens:
            return []
        matched: list[CausalLink] = []
        seen_ids: set[str] = set()
        with self._lock:
            for sig, links in self._links.items():
                if not kw_tokens & _signature_tokens(sig):
                    continue
                for link in links:
                    if link.confidence < min_confidence:
                        continue
                    if link.id in seen_ids:
                        continue
                    seen_ids.add(link.id)
                    matched.append(link)
        matched.sort(key=lambda lk: lk.confidence, reverse=True)
        return matched[:max_matches]

    def get_links_for_outcome(self, outcome_signature: str) -> list[CausalLink]:
        """Get all causal links leading to an outcome type."""
        link_ids = self._outcome_index.get(outcome_signature, set())
        result = []
        for links in self._links.values():
            for link in links:
                if link.id in link_ids:
                    result.append(link)
        return result

    def get_links_for(self, memory_id: str) -> list[CausalLink]:
        """Get all causal links referencing a memory ID."""
        result = []
        for links in self._links.values():
            for link in links:
                if memory_id in link.memory_ids:
                    result.append(link)
        return result

    def get_positive_outcomes(self, event_signature: str) -> list[CausalLink]:
        """Get links where this event led to positive outcomes."""
        return [link for link in self._links.get(event_signature, []) if link.outcome_valence == Valence.POSITIVE]

    def get_negative_outcomes(self, event_signature: str) -> list[CausalLink]:
        """Get links where this event led to negative outcomes."""
        return [link for link in self._links.get(event_signature, []) if link.outcome_valence == Valence.NEGATIVE]

    def get_promotion_candidates(
        self,
        min_confidence: float = 0.6,
        min_observations: int = 3,
    ) -> list["PromotionCandidate"]:
        """Scan all CausalLinks for promotion-worthy patterns.

        Implements PromotionSource protocol for the SemanticPromoter.
        Returns high-confidence positive causal links as candidates
        for ATL semantic memory promotion.
        """
        # Lazy import to break the circular dependency with maxim.memory
        # (NAc → memory.semantic_promoter → memory.__init__ → ... → nac).
        from maxim.memory.semantic_promoter import PromotionCandidate

        candidates: list[PromotionCandidate] = []
        for event_sig, links in self._links.items():
            for link in links:
                if (
                    link.confidence >= min_confidence
                    and link.observation_count >= min_observations
                    and link.outcome_valence == Valence.POSITIVE
                ):
                    candidates.append(
                        PromotionCandidate(
                            pattern_name=f"{link.event_signature} → {link.outcome_signature}",
                            category="causal_pattern",
                            confidence=link.confidence,
                            source_memory_ids=list(link.memory_ids),
                            metadata={
                                "event_signature": link.event_signature,
                                "outcome_signature": link.outcome_signature,
                                "valence": link.outcome_valence.value,
                                "observation_count": link.observation_count,
                            },
                        )
                    )
        return candidates

    def remove_memory(self, memory_id: str) -> None:
        """Remove a memory reference from all causal links."""
        for links in self._links.values():
            for link in links:
                if memory_id in link.memory_ids:
                    link.memory_ids.remove(memory_id)

    def prune_ec_keys(self, valid_node_ids: Collection[str]) -> int:
        """Drop the biases and fears keyed on an EC node not in ``valid_node_ids``; returns how many (#1438 PR 1a).

        In place, under ``_lock`` (a dump/``load_state`` round trip would lose a credit landing in between): the
        per-node ``reward_bias``, ``cluster_reward_bias`` / ``cluster_reward_source`` and ``cluster_fear``, plus the
        inherent markers of the pruned cluster biases (a dangling marker could bless a later foreign bias at the same
        key as decay-exempt; ``hivemind/merge.py::prune_nac_cluster_biases``, whose rule this is). Markers are not
        counted, as there. The loaders' prune pass (``MemoryHub._prune_dangling_refs``) is the caller."""
        pruned = 0
        with self._lock:
            for bias_key in [k for k in self._reward_bias if k[1] not in valid_node_ids]:
                del self._reward_bias[bias_key]
                pruned += 1
            for table in (self._cluster_reward_bias, self._cluster_fear):
                for cluster_key in [k for k in table if k[1] not in valid_node_ids]:
                    del table[cluster_key]
                    pruned += 1
            for source_key in [k for k in self._cluster_reward_source if k[1] not in valid_node_ids]:
                del self._cluster_reward_source[source_key]
                pruned += 1
            self._inherent_bias_keys = {k for k in self._inherent_bias_keys if k[1] in valid_node_ids}
        return pruned

    def prune_memory_refs(self, valid_ids: Collection[str]) -> int:
        """Drop every causal link's ``memory_ids`` entry not in ``valid_ids``; returns how many (#1438 PR 1a).

        The loaders' prune pass (``MemoryHub._prune_dangling_refs``): those ids flow into semantic promotion, which
        writes them into ATL and the cross-layer graph. IMAGINED links are left alone (plan §5: imagination-tagged
        links are not pruned; they decay on their own schedule)."""
        pruned = 0
        with self._lock:
            for links in self._links.values():
                for link in links:
                    if link.imagined:
                        continue
                    kept = [memory_id for memory_id in link.memory_ids if memory_id in valid_ids]
                    pruned += len(link.memory_ids) - len(kept)
                    link.memory_ids[:] = kept
        return pruned

    # ─────────────────────────────────────────────────────────────────────────
    # MAINTENANCE
    # ─────────────────────────────────────────────────────────────────────────

    def _get_link_by_id(self, link_id: str) -> CausalLink | None:
        """Find a CausalLink by its ID across all event signatures."""
        for links in self._links.values():
            for link in links:
                if link.id == link_id:
                    return link
        return None

    def _register_causal_in_ec(self, link: CausalLink) -> None:
        """Register an established causal pattern in EC for similarity queries."""
        try:
            from maxim.similarity.signature import SituationSignature
            from maxim.utils.seeding import stable_hash_32

            # stable_hash_32, NOT builtin hash(): these signatures land in
            # EC._signatures, which is persisted via the agent-home
            # ec.json — a randomized hash could never match across a
            # process boundary (review fold, Arch #3; same rule as
            # signature.py's from_memory path).
            sig = SituationSignature(
                structural_hash=stable_hash_32(f"{link.event_signature}:{link.outcome_signature}"),
                temporal_hash=(0, 0, 0, 0),
                tool_name=(
                    link.event_signature.split(":")[-1] if ":" in link.event_signature else link.event_signature
                ),
                outcome_type=link.outcome_valence.value,
                mode="",
                goal_keywords=(
                    tuple(link.event_context.get("goal", "").split()[:3]) if link.event_context.get("goal") else ()
                ),
                context_hash=(
                    stable_hash_32(":".join(f"{k}={v}" for k, v in sorted(link.event_context.items())))
                    if link.event_context
                    else 0
                ),
                semantic_hash=(),
            )
            self._ec.register(f"causal:{link.id}", sig)
        except Exception:
            log_swallowed_exception()  # EC registration is best-effort

    def _register_imported_link(self, link: CausalLink) -> None:
        """Register an externally-imported CausalLink.

        The link should already have transfer discount applied to confidence,
        predicted_value reset, and provenance tagged in event_context.
        """
        event_links = self._links.setdefault(link.event_signature, [])
        event_links.append(link)
        self._outcome_index.setdefault(link.outcome_signature, set()).add(link.id)
        self._register_causal_in_ec(link)

    def _deregister_causal_from_ec(self, link_id: str) -> None:
        """Remove a causal pattern from EC when link is evicted."""
        if self._ec is not None:
            try:
                self._ec.remove_signature(f"causal:{link_id}")
            except Exception:
                log_swallowed_exception()

    def _enforce_limits(self) -> None:
        """Enforce max_links limit by removing lowest-confidence links."""
        total_links = sum(len(links) for links in self._links.values())

        if total_links <= self.config.max_links:
            return

        # Collect all links with confidence
        all_links: list[tuple[str, CausalLink]] = []
        for event_sig, links in self._links.items():
            for link in links:
                all_links.append((event_sig, link))

        # Sort by confidence (lowest first)
        all_links.sort(key=lambda x: x[1].confidence)

        # Remove lowest until under limit
        to_remove = total_links - self.config.max_links
        emptied: set[str] = set()
        for event_sig, link in all_links[:to_remove]:
            self._links[event_sig].remove(link)
            if not self._links[event_sig]:
                emptied.add(event_sig)
            # Clean up EC registration
            self._deregister_causal_from_ec(link.id)
            # Clean up outcome index
            for outcome_sig, link_ids in list(self._outcome_index.items()):
                link_ids.discard(link.id)
                if not link_ids:
                    del self._outcome_index[outcome_sig]
        # A signature whose LAST link was just evicted is forgotten with it (A2): its empty
        # ``_links`` slot and its Welford state. Welford entries are only ever created on a
        # booked link, so this bounds them by the links (``max_links``) instead of by every
        # signature ever seen (``tool:use:<action>`` carries a free-form action). Entries a
        # hivemind ingest brought in with no local link are untouched: only an eviction prunes.
        if emptied:
            for event_sig in emptied:
                del self._links[event_sig]
            for key in [k for k in self._event_outcome_welford if k[1] in emptied]:
                del self._event_outcome_welford[key]

    def decay_all(self, factor: float = 0.99) -> None:
        """Apply decay to all links, under ``self._lock`` like every other link mutator."""
        with self._lock:
            for links in self._links.values():
                for link in links:
                    link.decay(factor)

    def tag_imagined_links(self, entity_refs: frozenset[str]) -> int:
        """Retroactively tag causal links involving imagined entities.

        Called at session end with the set of imagined entity refs.
        Matches links whose ``event_signature`` contains any of the
        entity ref basenames (e.g., ``"crystal_dragon"`` matches
        ``"crystal_dragon_bite"``).

        Returns the number of links tagged.
        """
        if not entity_refs:
            return 0

        # Extract basenames from refs: "imagined/crystal_dragon" → "crystal_dragon"
        basenames = {ref.rsplit("/", 1)[-1] for ref in entity_refs}

        count = 0
        with self._lock:
            for links in self._links.values():
                for link in links:
                    if link.imagined:
                        continue  # Already tagged
                    sig = link.event_signature
                    if any(base in sig for base in basenames):
                        link.imagined = True
                        count += 1
        if count:
            logger.info("NAc: tagged %d links as imagined (from %d entity refs)", count, len(entity_refs))
        return count

    def decay_imagined_links(self, factor: float = 0.5) -> int:
        """Decay confidence of all links with ``imagined=True`` provenance.

        Called at session end when ephemeral (imagined) entities are
        discarded. Reduces confidence by *factor* (default 50%) rather
        than deleting — partial learning from imagined experiences is
        useful at reduced confidence.

        Returns the number of links decayed.
        """
        count = 0
        with self._lock:
            for links in self._links.values():
                for link in links:
                    if link.imagined:
                        link.decay(factor)
                        count += 1
        if count:
            logger.debug("NAc: decayed %d imagined links by factor %.2f", count, factor)
        return count

    # ─────────────────────────────────────────────────────────────────────────
    # Phase -1 prototype — substrate-driven action proposal
    # ─────────────────────────────────────────────────────────────────────────
    #
    # See docs/plans/grounded_language_acquisition.md Phase -1 for the gating
    # Boolean experiment this method enables: can the substrate propose even
    # one non-reflex action without LLM mediation? The answer determines
    # whether substrate-primary AUT mode is feasible at all.
    #
    # This is a PROTOTYPE. The drive-relevance heuristic is a temporary
    # stand-in for proper EC embedding similarity (Phase 0+ will replace it).
    # The method exists to answer the Boolean, not to ship as final API.

    def recommend_action(
        self,
        *,
        agent_id: str,
        available_tools: "list[str] | set[str] | tuple[str, ...]",
        current_drives: dict[str, float] | None = None,
        current_cluster_id: str | None = None,
        current_clusters: "ModalityClusters | None" = None,
        min_confidence: float = 0.3,
    ) -> dict[str, Any] | None:
        """Substrate-driven action proposal — Phase -1 prototype.

        Returns an action dict (compatible with ``Proposal.action``) or
        ``None`` if no tool meets the confidence threshold. Random
        selection is explicitly NOT a fallback — substrate must have an
        opinion (learned bias OR coherent drive signal) to act.

        Algorithm:
          1. For each available tool, score by learned ``reward_bias``
             (positive value means the agent has been rewarded for this
             tool; zero for new agents).
          2. Add ``cluster_reward_bias`` when ``current_cluster_id`` is
             set — the per-(agent, cluster, tool) signal accumulated by
             :meth:`update_cluster_reward`. Replaces the drive-affinity
             substring heuristic as the substrate's primary action-
             selection signal once any history exists for the active
             interoception cluster.
          3. Augment with drive-relevance heuristic: active drives
             (value > 0.5) bias scoring toward semantically-related
             tools via name substring match + a small affinity table.
             This is the Phase -1 cold-start fallback — when no cluster
             history exists for any tool, drive affinity carries the
             selection.
          4. Return the highest-scoring tool above ``min_confidence``,
             else ``None``.

        Args:
            agent_id: Per-agent scoping for ``reward_bias`` lookup.
                Empty string is rejected (per the multi-agent isolation
                invariant in CLAUDE.md "Per-agent stash dicts" lesson).
            available_tools: Tool names the substrate may propose.
                Order is irrelevant; ties resolved by name sort.
            current_drives: Optional ``{drive_name: value in [0, 1]}``.
                Drives with value > 0.5 contribute drive-relevance
                scoring. ``None`` skips the cold-start heuristic.
            current_cluster_id: LEGACY single-cluster alias — the active
                interoception cluster (from
                ``SensorEncoder.encode_sensors``). Folded into
                ``current_clusters`` as ``{"interoception": id}`` when the
                explicit set doesn't already carry an interoception entry.
                Kept through 1.x for single-cluster callers.
            current_clusters: ``{modality: cluster_id}`` active-cluster set
                (extero/intero seam — one entry per ModalityChannel that
                encoded this tick, e.g. ``{"interoception": I, "audio": A}``).
                ``cluster_reward_bias`` is summed ADDITIVELY across the set,
                so a policy learned on the audio cluster (orient toward the
                sound) and interoceptive cluster history coexist as
                different additive terms — no arbitration, deliberately
                binding-free (cross-modal binding is deferred). Validated
                loudly: empty tags/ids raise ``ValueError``.
            min_confidence: Threshold below which we return ``None``
                instead of proposing a low-confidence action. Default
                ``0.3`` matches ``NACConfig.min_confidence_threshold``.

        Returns:
            ``{"tool_name", "params", "confidence", "source", "reasoning"}``
            on success, or ``None`` when nothing scores high enough.
            ``source`` is always ``"substrate-primary"`` so the executor
            can distinguish substrate-proposed actions from LLM-proposed.
        """
        if not agent_id:
            raise ValueError("recommend_action requires non-empty agent_id")
        # Extero/intero seam: fold the legacy scalar into the modality set
        # (loud validation — empty tags/ids raise, never silently dilute).
        active_clusters = fold_legacy_cluster_id(current_clusters, current_cluster_id)
        # Legacy telemetry field: the interoception entry (identical to the
        # scalar for pre-seam callers, so existing analyzers see no change).
        _intero_cluster = active_clusters.get(INTEROCEPTION_MODALITY)
        if not available_tools:
            # Stage 0c: empty available_tools is a legitimate early return
            # (e.g., the scene_actor filter trimmed the executor's tool set
            # to nothing). Still emit so Roy-3 can distinguish "no tools
            # available" from "no tools scored above gate."
            _emit_recommend_action_event(
                agent_id=agent_id,
                current_cluster_id=_intero_cluster,
                cluster_reward_bias_consulted=None,
                best_tool=None,
                best_score=0.0,
                min_confidence=min_confidence,
                passed_gate=False,
                current_clusters=active_clusters or None,
            )
            return None

        drives = current_drives or {}
        tool_list = sorted(available_tools)

        scores: dict[str, float] = {}
        reasoning_parts: dict[str, list[str]] = {}
        # Decision provenance (decision_provenance.md Stage 1): the named
        # score components, kept per tool so the emitted event can carry the
        # winner's decomposition and the Stage 2 counterfactual can subtract
        # the explore term. Pure bookkeeping — the selection below reads only
        # ``scores``; if this dict ever changes a choice, that's a bug (see
        # the byte-identical-selection guard in test_decision_provenance.py).
        components: dict[str, dict[str, float]] = {}
        # Tools a drive above the affinity floor matched (name or affinity) —
        # the drive-relevant set the attentional gate narrows to (Exp 42).
        drive_relevant: set[str] = set()

        for tool_name in tool_list:
            score = 0.0
            comp = {"causal": 0.0, "reward_bias": 0.0, "learned_bias": 0.0, "drive": 0.0, "explore": 0.0}
            parts: list[str] = []
            event_sig = f"tool:{tool_name}"

            # Component 1 (primary learned signal): causal-link confidence.
            # Positive outcomes contribute their best confidence; negative
            # outcomes subtract (weighted lower so a single bad outcome
            # doesn't permanently block exploration).
            pos_links = self.get_positive_outcomes(event_sig)
            if pos_links:
                best_pos = max(link.confidence for link in pos_links)
                score += best_pos
                comp["causal"] += best_pos
                parts.append(f"causal_pos={best_pos:.2f}")
            neg_links = self.get_negative_outcomes(event_sig)
            if neg_links:
                best_neg = max(link.confidence for link in neg_links)
                score -= best_neg * 0.5
                comp["causal"] -= best_neg * 0.5
                parts.append(f"causal_neg={best_neg:.2f}")

            # Component 2 (secondary learned signal): reward bias. Capped at
            # max_reward_bias (default 0.20) by design — it's a recognition
            # modulator, not a primary action-selection score. Adds a small
            # positive nudge when present.
            bias = self.reward_bias(agent_id, event_sig)
            if bias > 0:
                score += bias
                comp["reward_bias"] += bias
                parts.append(f"reward_bias={bias:.2f}")

            # Component 2b (Track 2 of grounded_language_acquisition.md +
            # the extero/intero seam): cluster-keyed reward bias, summed
            # ADDITIVELY across the active per-modality cluster set.
            # Positive value = this tool worked in this cluster; negative =
            # it failed here. Added directly to score (range [-1, +1] per
            # cluster) so it competes with causal_pos and dominates
            # cold-start drive affinity once any history exists. The
            # additive sum is deliberately binding-free: an orient policy
            # learned on the audio cluster and interoceptive history are
            # separate terms — late convergence at selection, no arbitration.
            for _mod_tag, _mod_cluster in active_clusters.items():
                cluster_bias = self.cluster_reward_bias(agent_id, _mod_cluster, event_sig)
                if cluster_bias != 0.0:
                    score += cluster_bias
                    comp["learned_bias"] += cluster_bias
                    parts.append(f"cluster_bias[{_mod_tag}]={cluster_bias:+.2f}")

            # Component 3: drive-relevance (cold-start heuristic)
            tool_lower = tool_name.lower()
            # R2 break 1: a drive-need is relieved by a corrective ACTION, never by
            # reading the sensor that measures it — `health` was name-matching
            # `read_minecraft_player_health` (and even the "hunger"→"food" affinity
            # keyword matches `read_..._food`). Passive sensor-read tools accrue NO
            # drive relevance; corrective needs reach real affordances (eat / the
            # defensive repertoire) through the matches below.
            # (docs/experiments/r2_drive_premise_check.md). `_PASSIVE_READ_PREFIX` is
            # the sensor-read tool naming convention emitted by tool_bridge.
            drive_items = {} if tool_lower.startswith(_PASSIVE_READ_PREFIX) else drives
            for drive_name, drive_value in drive_items.items():
                # NOTE: this 0.5 activation floor is intentionally the same value
                # as ``drive_gate_threshold`` (the B7 gate below). They are
                # coupled by design — a tool only enters ``drive_relevant`` when a
                # drive clears this floor, and the gate only engages when a drive
                # clears its threshold. If you retune one, retune the other (or
                # derive both from one constant) so a drive-relevant tool can't
                # exist that the gate excludes. (review fold)
                if drive_value <= 0.5:
                    continue
                # ROOT fix (R2, cross-confirmed by both review lenses): this heuristic
                # operates on [0,1] NEED intensities. A raw sensor value (health/food on
                # a 0-40 scale, largest when SATIATED) is not a normalized need and must
                # never reach the score — it would swamp the derived corrective need with
                # inverted polarity on ANY matching tool, not only read_ ones (a
                # `gather_food` affordance would re-home the exact R2 pathology). The
                # derived corrective need (in [0,1]) carries the signal; the raw drive is
                # skipped. Drives are [0,1] by contract; a value >1 is a raw sensor.
                if drive_value > 1.0:
                    continue
                drive_lower = drive_name.lower()

                # Direct name substring match (passive reads already excluded above).
                if drive_lower in tool_lower:
                    score += drive_value
                    comp["drive"] += drive_value
                    parts.append(f"drive:{drive_name}({drive_value:.2f}) name-match")
                    drive_relevant.add(tool_name)
                    continue

                # Affinity table — semantic stand-in until EC integration
                affinities = _DRIVE_TOOL_AFFINITIES.get(drive_lower, ())
                for keyword in affinities:
                    if keyword in tool_lower:
                        score += drive_value * 0.7
                        comp["drive"] += drive_value * 0.7
                        parts.append(f"drive:{drive_name}({drive_value:.2f}) →{keyword}")
                        drive_relevant.add(tool_name)
                        break

            # Component 4 (substrate exploration policy,
            # substrate_exploration_policy.md): novelty-bonus-before-gate.
            # Added LAST — before the ``score > 0`` filter — so a never-tried
            # tool with zero learned/drive signal still enters ``scores`` and
            # can cross the min_confidence gate. This is the lever that breaks
            # the deterministic-argmax fixation (the 2026-06-17 spike: a safe
            # tool's causal confidence snowballs to ~1.66 while never-tried
            # interaction affordances stay flat at ~0.35 and are never picked).
            # ``bonus = weight / (1 + visit_count)``; weight 0.0 (default) is a
            # no-op → byte-identical legacy argmax. Substrate-primary only.
            explore_weight = self.config.substrate_explore_bonus_weight
            if explore_weight > 0.0:
                key = (agent_id, tool_name)
                if key not in self._ever_selected:
                    # Never tried this session → full, dominating bonus.
                    # explore-FIRST: guarantees one trial of every available
                    # tool (incl. the harmful affordance Exp 41 must surface)
                    # before any learned score can lock selection. Requires
                    # weight > min_confidence to clear the gate on a zero-base
                    # tool — that's the operator's contract for "exploration on."
                    novelty = explore_weight
                else:
                    # Already tried → decaying soft novelty so a tool the agent
                    # stopped picking can be revisited later (after the world
                    # changes), but never ahead of a still-untried tool.
                    visits = self._visit_count.get(key, 0.0)
                    novelty = explore_weight / (1.0 + visits)
                if novelty > 0.0:
                    score += novelty
                    comp["explore"] += novelty
                    parts.append(f"explore={novelty:.2f}")

            if score > 0:
                scores[tool_name] = score
                components[tool_name] = comp
                reasoning_parts[tool_name] = parts

        # Stage 0c (release_0_9_1.md): emit `sim_recommend_action` for
        # post-hoc Roy-3 measurement. Every recommend_action call emits
        # exactly one event — even on the early-return paths (no scores,
        # sub-threshold) — so Roy iterations can distinguish "gate fired
        # but consumer didn't run" from "consumer ran and proposed
        # nothing." Per the plan: "the event MUST emit even when
        # recommend_action returns None."
        if not scores:
            # Bio-fidelity review fold: distinguish "cluster known, no
            # tool scored" (0.0 sentinel — agent had context but nothing
            # rewarded) from "cluster unknown" (None — no
            # current_cluster_id at all). Roy-3 needs this distinction
            # to expose the Wire-A vs recommend_action gap; collapsing
            # both into None would elide the H1 signal.
            _consulted_on_empty: float | None = 0.0 if active_clusters else None
            _emit_recommend_action_event(
                agent_id=agent_id,
                current_cluster_id=_intero_cluster,
                cluster_reward_bias_consulted=_consulted_on_empty,
                best_tool=None,
                best_score=0.0,
                min_confidence=min_confidence,
                passed_gate=False,
                current_clusters=active_clusters or None,
                # Provenance: tools existed but none scored > 0 — the
                # 0 here vs None on the no-tools path mirrors the
                # _consulted_on_empty distinction above.
                n_candidates=0,
            )
            return None

        best_tool = max(scores, key=lambda t: (scores[t], t))

        # Explore-FIRST hard gate (substrate_exploration_policy.md). When
        # exploration is on AND any scored tool has never been selected this
        # session, restrict selection to those untried tools — guaranteeing one
        # trial of every available tool before exploitation. This is a HARD gate,
        # not a score term, because a score term cannot guarantee it: the
        # per-tick visit-count decay resurrects a tried tool's novelty back
        # toward the full weight (``weight / (1 + visits)`` with ``visits → 0``),
        # so tried high-alphabetical tools keep re-tying with untried ones and
        # the name tiebreak starves low-alphabetical interaction affordances
        # (the 2026-06-18 spike: ``hearth_warm_self`` sat in ``scores`` at the
        # full bonus for 122 ticks but was never selected). The sticky
        # ``_ever_selected`` set is the gate's source of truth; the novelty
        # bonus still orders soft re-exploration AMONG tried tools afterwards.
        # NOTE: this gate (and the drive gate below) is MIRRORED in the
        # decision-provenance counterfactual further down — a new gate or a
        # change to either gate's conditions must be reflected there, or
        # ``explore_decisive`` silently mismeasures. Change both.
        in_explore_first = False
        if self.config.substrate_explore_bonus_weight > 0.0:
            untried = [t for t in scores if (agent_id, t) not in self._ever_selected]
            if untried:
                best_tool = max(untried, key=lambda t: (scores[t], t))
                in_explore_first = True

        # Drive-gating hard gate (motivated attention, Exp 42). In the
        # exploitation phase (explore-first not active this tick), when a drive
        # exceeds ``drive_gate_threshold`` AND at least one scored tool is
        # drive-relevant, restrict selection to the drive-relevant subset.
        # This forbids an always-succeeding zero-stakes tool (sense_presence)
        # from winning argmax on a snowballed causal score while the agent has
        # an intense unmet need — the meta-tool fixation that VOID'd the Exp 42
        # triage. HARD (not a score term) for the same reason the explore-first
        # gate is: a maxed causal score would otherwise out-add the affinity
        # nudge. Explore-first runs first so every tool still gets its forced
        # trial before gating engages. No-op when disabled, no drive is intense,
        # or nothing scored is drive-relevant.
        #
        # NOTE (review fold): ``drive_relevant`` is the UNION across all intense
        # (> floor) drives, so the gated set admits tools relevant to ANY intense
        # drive, not only the most-intense one. With multiple simultaneous needs
        # an always-succeeding tool that happens to match a second drive's
        # affinity could re-enter; not reachable for the single-cold-drive Exp 42
        # fixture, but relevant if a future body has several concurrent drives.
        # NOTE: mirrored in the decision-provenance counterfactual below
        # (which applies it unconditionally — correct, since at explore
        # weight 0 ``in_explore_first`` is vacuously False). Change both.
        if self.config.drive_gate_enabled and not in_explore_first and drive_relevant:
            max_drive_intensity = max(drives.values(), default=0.0)
            if max_drive_intensity > self.config.drive_gate_threshold:
                gated = [t for t in scores if t in drive_relevant]
                if gated:
                    best_tool = max(gated, key=lambda t: (scores[t], t))

        best_score = scores[best_tool]

        # Record the cluster_reward_bias consulted for the best tool —
        # informative for Roy-3 because Wire-A renders aggregate biases
        # across all clusters, but recommend_action only consults the
        # active-cluster value. Mismatch between rendered Wire-A signal
        # and consulted recommend_action signal is the failure mode the
        # H1 sub-hypothesis branches (cross_modal_substrate_binding.md /
        # jepa_cross_modal_alignment.md) eventually address.
        consulted_bias: float | None = None
        consulted_by_modality: dict[str, float] | None = None
        if active_clusters:
            consulted_by_modality = {
                tag: self.cluster_reward_bias(agent_id, cid, f"tool:{best_tool}")
                for tag, cid in active_clusters.items()
            }
            # Legacy scalar = the total the additive sum consulted (identical
            # to the single-cluster value for pre-seam callers).
            consulted_bias = sum(consulted_by_modality.values())

        # ── Decision provenance (decision_provenance.md Stages 1+2) ─────
        # Pure observation computed from values already in hand — if any
        # of this changes a selection, it has a bug (pinned by the
        # byte-identical-selection guard in test_decision_provenance.py).
        #
        # Runner-up under the same (score, name) ordering, from the
        # un-gated score table. When a hard gate (explore-first / drive)
        # selected a non-argmax tool, the margin can go NEGATIVE — that
        # is signal (the gate overrode the score), not an error.
        _prov_others = [t for t in scores if t != best_tool]
        _prov_runner_up = max(_prov_others, key=lambda t: (scores[t], t)) if _prov_others else None
        _prov_runner_up_score = scores[_prov_runner_up] if _prov_runner_up is not None else None
        # learned_margin: the winner's learned-bias lead over the
        # runner-up — the quantity that must exceed the novelty gap for
        # learning to be expressible (the Exp 48 ~0.11 visibility floor).
        _prov_learned_margin = (
            components[best_tool]["learned_bias"] - components[_prov_runner_up]["learned_bias"]
            if _prov_runner_up is not None
            else None
        )
        # Read BEFORE the selection increment below — this is the novelty
        # driver at decision time.
        _prov_visit_count = self._visit_count.get((agent_id, best_tool), 0.0)

        # Stage 2 counterfactual: re-run the selection pipeline with the
        # explore term removed — no novelty score, no explore-first hard
        # gate. The drive gate still applies (it is exploitation-phase
        # machinery, active regardless of exploration). Removing explore
        # only ever LOWERS scores, but the explore-first gate can select a
        # sub-threshold tool while the global argmax would have passed —
        # so the counterfactual is compared against the ACTUAL outcome
        # (None when the gate fails), not against best_tool.
        explore_decisive: bool
        if self.config.substrate_explore_bonus_weight > 0.0:
            _cf_scores = {t: s - components[t]["explore"] for t, s in scores.items()}
            _cf_scores = {t: s for t, s in _cf_scores.items() if s > 0}
            _cf_best: str | None = None
            if _cf_scores:
                _cf_best = max(_cf_scores, key=lambda t: (_cf_scores[t], t))
                if self.config.drive_gate_enabled and drive_relevant:
                    if max(drives.values(), default=0.0) > self.config.drive_gate_threshold:
                        _cf_gated = [t for t in _cf_scores if t in drive_relevant]
                        if _cf_gated:
                            _cf_best = max(_cf_gated, key=lambda t: (_cf_scores[t], t))
                if _cf_scores[_cf_best] < min_confidence:
                    _cf_best = None
            _actual: str | None = best_tool if best_score >= min_confidence else None
            explore_decisive = _cf_best != _actual
        else:
            # Exploration off → the explore term is structurally zero and
            # cannot have decided anything.
            explore_decisive = False

        if best_score < min_confidence:
            _emit_recommend_action_event(
                agent_id=agent_id,
                current_cluster_id=_intero_cluster,
                cluster_reward_bias_consulted=consulted_bias,
                best_tool=best_tool,
                best_score=best_score,
                min_confidence=min_confidence,
                passed_gate=False,
                current_clusters=active_clusters or None,
                consulted_bias_by_modality=consulted_by_modality,
                score_components=components[best_tool],
                runner_up_score=_prov_runner_up_score,
                n_candidates=len(scores),
                visit_count=_prov_visit_count,
                explore_decisive=explore_decisive,
                learned_margin=_prov_learned_margin,
            )
            return None

        # Exploration policy: record the selection so this tool's novelty
        # bonus shrinks next tick (and unvisited rivals' relative novelty
        # grows). No-op when exploration is off. Written under the lock — the
        # read in the scoring loop above is an unlocked heuristic by design.
        if self.config.substrate_explore_bonus_weight > 0.0:
            with self._lock:
                _vk = (agent_id, best_tool)
                self._ever_selected.add(_vk)
                self._visit_count[_vk] = self._visit_count.get(_vk, 0.0) + 1.0

        _emit_recommend_action_event(
            agent_id=agent_id,
            current_cluster_id=_intero_cluster,
            cluster_reward_bias_consulted=consulted_bias,
            best_tool=best_tool,
            best_score=best_score,
            min_confidence=min_confidence,
            passed_gate=True,
            current_clusters=active_clusters or None,
            consulted_bias_by_modality=consulted_by_modality,
            score_components=components[best_tool],
            runner_up_score=_prov_runner_up_score,
            n_candidates=len(scores),
            visit_count=_prov_visit_count,
            explore_decisive=explore_decisive,
            learned_margin=_prov_learned_margin,
        )
        return {
            "tool_name": best_tool,
            "params": {},
            "confidence": min(best_score, 1.0),
            "source": "substrate-primary",
            "reasoning": "; ".join(reasoning_parts[best_tool]),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # P2: Reward Bias — per-node recognition modulation
    # ─────────────────────────────────────────────────────────────────────────

    def reward_bias(self, agent_id: str, node_id: str) -> float:
        """Get the current reward bias for a substrate node.

        Returns a value in [0, max_reward_bias]. Positive means the node
        has been rewarded and EC should lower its threshold for this node.
        Always 0.0 under ``MAXIM_NAC_REWARD_BIAS_DISABLED`` (#889): every reader —
        ``recommend_action``, the prompt annotations — goes through here, so a
        bias a resumed session carries in is invisible too.
        """
        if self._reward_bias_disabled:
            return 0.0
        return self._reward_bias.get((agent_id, node_id), 0.0)

    def eligibility_snapshot(self, agent_id: str, *, min_strength: float = 0.01) -> dict[str, float]:
        """``{node_id: strength}`` for ``agent_id``'s traces above ``min_strength``, copied under the lock.

        The read surface for composers (``TemporalCreditDistributor``):
        ``decay_eligibility`` mutates ``_eligibility`` under ``self._lock`` from
        the loop thread, so iterating the dict under any OTHER lock can raise
        "dictionary changed size during iteration".
        """
        with self._lock:
            return {nid: s for (aid, nid), s in self._eligibility.items() if aid == agent_id and s > min_strength}

    def get_temporal_anchors(self, agent_id: str) -> dict[str, tuple[float, Any]]:
        """Return temporal anchors for an agent, keyed by node_id.

        The distributor reads these to provide phase-similarity credit
        after fast-decay traces expire.  NAc owns the anchors — the
        distributor does NOT mutate them.

        Returns:
            ``{node_id: (original_activation, TemporalSignature)}``
        """
        with self._lock:
            return {nid: anchor for (aid, nid), anchor in self._temporal_anchors.items() if aid == agent_id}

    def credit_node(
        self,
        agent_id: str,
        node_id: str,
        reward: float,
    ) -> None:
        """Credit a substrate node with reward, strengthening its recognition bias.

        Called when a Reaction (positive or negative) is attributed to a
        node via eligibility traces. Positive reward increases bias
        (widens recognition radius), negative reward decreases it.

        A bias that clamps to zero is REMOVED, not stored: ``reward_bias()``
        reads an absent key as 0.0, so a stored 0.0 carried no meaning — it
        only shipped. (The decay path keeps its own, separate floor: it
        prunes a bias that FALLS below 0.001, so a tiny positive credit may
        be stored here and pruned on the next tick. Two thresholds, one
        meaning: zero is absent.) Before
        2026-09-17 a pain credited to a fresh node stored ``0.0`` under the
        node's key; in Exp 61's dry run those phantom keys travelled in the
        donor bundle and tripped the staged-donor sanity check.

        Args:
            agent_id: Agent whose recognition should be modulated.
            node_id: ATL node to credit.
            reward: Reward magnitude. Positive = reinforce, negative = weaken.

        A no-op under ``MAXIM_NAC_REWARD_BIAS_DISABLED`` (#889): this is the LIVE
        write path (``TemporalCreditDistributor.distribute`` calls it), so gating
        only ``distribute_reward`` — which has no production caller — ablated
        nothing.
        """
        _require_finite(reward, op="credit_node", name="reward")
        _require_reward_bias_agent_id(agent_id, op="credit_node")
        if self._reward_bias_disabled:
            return
        with self._lock:
            key = (agent_id, node_id)
            current = self._reward_bias.get(key, 0.0)
            updated = current + self.config.reward_bias_alpha * reward
            # Clamp to [0, max_reward_bias] — bias only widens, never inverts
            new_bias = max(0.0, min(updated, self.config.max_reward_bias))
            if new_bias <= 0.0:
                # zero is absent (the same meaning the decay prune gives it)
                self._reward_bias.pop(key, None)
            else:
                self._reward_bias[key] = new_bias
            logger.debug(
                "NAc credit_node(%s, %s): %.4f → %.4f (reward=%.2f)",
                agent_id[:8] if agent_id else "?",
                node_id[:8],
                current,
                new_bias,
                reward,
            )
        # NOTE: per-node LEARN headlines are emitted by the *batch*
        # caller (NAc.distribute_reward / TemporalCreditDistributor.
        # distribute), aggregating across nodes instead of one line
        # per credit_node call.  A 20-node distribution would otherwise
        # produce 20 LEARN lines from a single reward arrival, flooding
        # the sparse-headline channel — pre-merge review caught this.

    # -- Cluster-keyed tool reward bias (Track 2, Phase 0+) ---------------

    # Credit-source vocabulary (S1). Deliberately small and closed: these are
    # the branches tool_dispatch actually distinguishes when it books cluster
    # reward. Adding a value means a new BRANCH exists, not a new adjective.
    CREDIT_SOURCES: ClassVar[frozenset[str]] = frozenset(
        {
            "drive_relief",  # a drive moved toward comfort (interoceptive)
            "orient_relief",  # exteroceptive relief — the sound got more centred
            "tool_success",  # the floor: the call succeeded, no drive moved
            "operant",  # a caregiver/world contingency credited it
            "mixed",  # two or more of the above, over time
        }
    )

    def _note_cluster_reward_source(self, key: tuple[str, str, str], source: str | None) -> None:
        """Record/merge the credit source for one cluster-bias triple.

        Caller holds ``self._lock``. First source wins; a DIFFERENT source
        promotes to ``"mixed"`` and stays there — promotion is one-way, because
        a triple that has ever been credited two ways cannot honestly be
        narrated as either one. Unknown values are dropped (never stored), so a
        typo degrades to "no provenance" rather than inventing a category.
        """
        if source is None:
            return
        if source not in self.CREDIT_SOURCES or source == "mixed":
            return
        existing = self._cluster_reward_source.get(key)
        if existing is None:
            self._cluster_reward_source[key] = source
        elif existing != source:
            self._cluster_reward_source[key] = "mixed"

    def get_cluster_reward_sources(self, *, agent_id: str) -> dict[str, str]:
        """``{tool_signature: source}`` for one agent, aggregated across clusters.

        Mirrors ``get_agent_tool_biases``' agent-wide aggregation so the two can
        be zipped at the annotation site. A tool credited differently in
        different clusters reports ``"mixed"`` — which is the true answer
        AGENT-WIDE, though not necessarily of the single displayed number:
        ``get_agent_tool_biases`` renders the max-|bias| single-cluster value,
        so a bias earned wholly via one branch can still gloss ``"mixed"``
        when another cluster holds a negligible credit from a different
        branch. The mismatch can only degrade toward vagueness (a SPECIFIC
        gloss requires every agent-wide credit to agree), never toward a
        false specific claim — the right conservatism for an LLM-steering
        string (review fold).
        """
        if not agent_id:
            raise ValueError("get_cluster_reward_sources requires non-empty agent_id")
        # Exp 37 ablation arm 3 symmetry (review fold): when reward-bias
        # surfaces are gated off, the annotation's provenance map must go
        # dark with them — otherwise an "annotation ablated" arm still
        # carries substrate provenance in its context object.
        if self._reward_bias_disabled:
            return {}
        out: dict[str, str] = {}
        with self._lock:
            for (aid, _cid, tsig), src in self._cluster_reward_source.items():
                if aid != agent_id:
                    continue
                prev = out.get(tsig)
                out[tsig] = src if prev is None or prev == src else "mixed"
        return out

    def update_cluster_reward(
        self,
        agent_id: str,
        cluster_id: str | None,
        tool_signature: str,
        reward: float,
        source: str | None = None,
    ) -> None:
        """Update cluster-keyed reward bias for a tool.

        ``source`` (S1) records WHY, from ``CREDIT_SOURCES``. Optional and
        defaulting to ``None`` so every existing caller is unchanged; unknown
        values are ignored rather than stored.

        Used by substrate-primary action selection (Track 2 of
        grounded_language_acquisition.md Phase 0+) to record which
        tools work in which EC interoception clusters. The cluster id
        comes from SensorEncoder.encode_sensors().

        Args:
            agent_id: Per-agent scoping (CLAUDE.md per-agent stash
                invariant). Empty string is rejected.
            cluster_id: EC node id for the active interoception cluster.
                ``None`` or empty string is a no-op — without cluster
                context the substrate cannot key the learning.
            tool_signature: From ``build_tool_signature(tool_name, params)``.
                Same shape as the event_signature used by reward_bias.
            reward: Positive reinforces, negative punishes. Accumulated
                via the same ``reward_bias_alpha`` as ``_reward_bias`` and
                clamped to ``[-max_cluster_reward_bias, +max_cluster_reward_bias]``.
        """
        if not agent_id:
            raise ValueError("update_cluster_reward requires non-empty agent_id")
        _require_finite(reward, op="update_cluster_reward", name="reward")
        if not cluster_id:
            return
        with self._lock:
            key = (agent_id, cluster_id, tool_signature)
            current = self._cluster_reward_bias.get(key, 0.0)
            updated = current + self.config.reward_bias_alpha * reward
            cap = self.config.max_cluster_reward_bias
            self._cluster_reward_bias[key] = max(-cap, min(updated, cap))
            self._note_cluster_reward_source(key, source)

    def cluster_reward_bias(
        self,
        agent_id: str,
        cluster_id: str | None,
        tool_signature: str,
    ) -> float:
        """Read cluster-keyed reward bias.

        Returns 0.0 when ``cluster_id`` is missing/empty (no cluster
        context to key against) or when no learning exists for the
        ``(agent_id, cluster_id, tool_signature)`` triple.
        """
        if not cluster_id:
            return 0.0
        return self._cluster_reward_bias.get((agent_id, cluster_id, tool_signature), 0.0)

    # -- Inherent bias class (1.2 poison-resistance slice) ----------------

    def mark_inherent_bias(
        self,
        agent_id: str,
        cluster_id: str,
        tool_signature: str,
    ) -> None:
        """Mark an EXISTING cluster bias as inherent-class (Queen curation surface).

        CURATION-ONLY API (coding_habits_oasis.md §4): the only sanctioned
        callers are Queen-tier curation tooling and the ingestion adapter's
        transport of already-marked bundles — NO learning path may call this
        (a locally-learned bias never self-promotes into the safety floor).
        The guard test greps production callers.

        Raises ``KeyError`` when the triple holds no bias — a marker naming
        a bias that does not exist would be the dangling-half shape (D2).
        """
        key = (agent_id, cluster_id, tool_signature)
        with self._lock:
            if key not in self._cluster_reward_bias:
                raise KeyError(f"no cluster bias exists for {key!r}; mark_inherent_bias marks existing biases only")
            self._inherent_bias_keys.add(key)

    @property
    def inherent_bias_keys(self) -> frozenset[tuple[str, str, str]]:
        """The inherent-class subset of cluster-bias keys (read-only view)."""
        return frozenset(self._inherent_bias_keys)

    # -- Operant delayed-reward credit (cradle_mother) --------------------

    def set_pending_operant_action(
        self,
        agent_id: str,
        cluster_id: str | None,
        tool_signature: str,
    ) -> None:
        """Remember the agent's most-recent ``(cluster_id, tool_signature)``.

        The substrate-primary action path calls this when an action runs so
        a later EXTERNAL, caregiver-caused drive relief can be attributed to
        the recipient's own preceding action (operant conditioning). A
        no-op when ``cluster_id`` is missing/empty — without cluster context
        the operant reward has no action-selection key to credit, matching
        ``update_cluster_reward``'s guard. Overwrites any prior pending
        action for the agent (one-step memory): the relief that arrives next
        credits exactly the action that produced the rewarded state.
        """
        if not agent_id:
            raise ValueError("set_pending_operant_action requires non-empty agent_id")
        if not cluster_id:
            return
        with self._lock:
            self._pending_operant_action[agent_id] = (cluster_id, tool_signature)

    def credit_operant_reward(
        self,
        agent_id: str,
        reward: float,
    ) -> tuple[str, str] | None:
        """Credit the agent's pending operant action with an external reward.

        Operant conditioning: an environmental reward the agent did NOT
        cause through its own ``self_effect`` (e.g. a mother feeding the
        infant *because* it oriented toward her) reinforces the agent's own
        most-recent action on the ``_cluster_reward_bias`` action-selection
        surface — the SAME surface ``update_cluster_reward`` writes and
        ``recommend_action`` reads, so the credit actually shapes future
        action choice (unlike ``distribute_reward``/``credit_node``, which
        writes the recognition-widening ``_reward_bias`` surface).

        This is deliberately NOT ``distribute_reward``: that path credits
        recognition (which node a percept maps to), not motor selection
        (which action to take in a cluster). Teaching "turn toward the
        voice" requires the motor surface.

        The pending action is NOT cleared on credit — the substrate path
        overwrites it on the next action, so a sustained contingency (fed
        every turn the agent stays oriented) keeps reinforcing whatever the
        agent most recently did, as real operant reinforcement does.

        Returns the credited ``(cluster_id, tool_signature)``, or ``None``
        when the agent has no pending action (nothing to credit).
        """
        if not agent_id:
            raise ValueError("credit_operant_reward requires non-empty agent_id")
        _require_finite(reward, op="credit_operant_reward", name="reward")
        with self._lock:
            pending = self._pending_operant_action.get(agent_id)
        if pending is None:
            return None
        cluster_id, tool_signature = pending
        self.update_cluster_reward(
            agent_id=agent_id,
            cluster_id=cluster_id,
            tool_signature=tool_signature,
            reward=reward,
            # S1: the caregiver/world contingency is a DISTINCT credit source
            # from drive relief — "the mother fed me for this" is a different
            # reason than "my cold went away", and the annotation should be
            # able to say which.
            source="operant",
        )
        return pending

    def known_agent_ids(self) -> list[str]:
        """Distinct agent ids that have any learned reward-bias signal.

        Extracted from the reward-bias surfaces (``_cluster_reward_bias`` +
        ``_reward_bias``) — the keys carry ``agent_id`` as their first element.
        Lets a consumer that lacks an agent_id (e.g. the Console RECALL read,
        which loads a persisted NAc standalone) enumerate whose biases to
        surface via :meth:`get_agent_tool_biases`. Sorted for stable output;
        empty for a cold-start NAc.
        """
        with self._lock:
            ids = {key[0] for key in self._cluster_reward_bias}
            ids |= {key[0] for key in self._reward_bias}
        return sorted(a for a in ids if a)

    def get_agent_tool_biases(
        self,
        *,
        agent_id: str,
        top_n: int = 5,
    ) -> list[tuple[str, float]]:
        """Aggregate per-tool reward bias across all clusters for one agent.

        Used by Wire-A (release_0_9_1.md Stage 2) to surface substrate-
        acquired tool-level reward signal to the LLM prompt. The
        aggregation is **agent-wide** (no active-cluster filter) because
        Roy-2c confirmed the encoder-alignment gap makes priming clusters
        structurally disjoint from test-fixture clusters — restricting
        rendering to active-cluster intersection reproduces the exact
        bug Wire-A exists to fix.

        For each unique ``tool_signature`` under ``agent_id``, takes the
        bias whose absolute value is largest across all clusters. This
        treats a strong negative (avoidance) and a strong positive
        (attraction) as equally diagnostic of substrate-acquired signal,
        and surfaces whichever is stronger. The sign is preserved in the
        returned bias so the caller can render aversion vs reward
        distinctly.

        Args:
            agent_id: Per-agent scoping (CLAUDE.md per-agent stash
                invariant). Empty string is rejected.
            top_n: Maximum number of (tool, bias) pairs to return.
                Sorted by ``abs(bias)`` descending; ties broken by
                ``tool_signature`` ascending for stable output.

        Returns:
            List of ``(tool_signature, bias)`` tuples. Empty list when
            ``agent_id`` has no entries in ``_cluster_reward_bias`` (a
            cold-start agent OR an agent that has never run a
            substrate-primary tick).
        """
        if not agent_id:
            raise ValueError("get_agent_tool_biases requires non-empty agent_id")
        # Exp 37 ablation arm 3: no-op when MAXIM_NAC_REWARD_BIAS_DISABLED=1.
        # Returns empty list so Wire-A's prompt annotation sees no substrate-
        # acquired tool bias to surface to the LLM.
        if self._reward_bias_disabled:
            return []
        # Aggregate per tool_signature: keep the bias with the largest
        # |bias| seen across all (agent_id, cluster_id, tool_signature)
        # entries matching agent_id.
        per_tool: dict[str, float] = {}
        with self._lock:
            for (aid, _cid, tool_sig), bias in self._cluster_reward_bias.items():
                if aid != agent_id:
                    continue
                existing = per_tool.get(tool_sig)
                if existing is None or abs(bias) > abs(existing):
                    per_tool[tool_sig] = bias
        if not per_tool:
            return []
        # Sort by |bias| desc, tool_signature asc (stable tiebreaker).
        items = sorted(per_tool.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        return items[: max(0, top_n)]

    # -- Wire 1: risk-sensitive action profile (release_0_9_1.md Stage 4) -

    def get_action_risk_profile(
        self,
        event_sig: str | None = None,
        *,
        agent_id: str,
        min_observations: int = 5,
    ) -> dict[str, float]:
        """Return ``{event_signature → variance}`` for one agent.

        Wire 1 (release_0_9_1.md Stage 4). Reads
        ``self._event_outcome_welford[(agent_id, event_sig)]`` and returns
        the variance (= ``m2 / n``) for entries whose observation count
        meets ``min_observations``. Variance is over the binary {0, 0.5,
        1} reward signal that ``_VALENCE_TO_REWARD`` maps from outcome
        valence. Max value 0.25 (Bernoulli p=0.5).

        The per-agent stash is filterable by ``agent_id`` (the CC4 rule)
        AND uses the ``(agent_id, event_sig)`` composite key so two agents
        sharing one NAc instance write to disjoint slots.

        **SCOPE CAVEAT (hybrid bio + LLM, not pure substrate-primary):**
        this method exposes variance for *annotation*, not for
        *pre-filtering*. The consumer at ``runtime/agent_loop.py`` reads
        the profile and appends felt-sensation phrases to tool
        descriptions; the LLM then reads those phrases as input to its
        next-action choice. A pure substrate-primary design would gate
        or re-rank tools before the LLM constructs its choice set
        (post-1.0 cleanup if Roy-3 finds the annotation surface
        insufficient). Wire 1 ships the hybrid version to keep 0.9.1
        scope tight. See ``docs/plans/archive/release_0_9_1.md`` § Stage 4 and
        ``docs/plans/deferred/bio_emergent_persona_foundations.md`` § Wire 1.

        Args:
            event_sig: Optional event_signature filter. When provided,
                returns at most one entry (the matching key); when None
                (default), returns all entries for the agent.
            agent_id: Per-agent scoping per the CLAUDE.md CC4 stash rule.
                Required keyword-only. Empty string raises ``ValueError``.
            min_observations: Minimum ``n`` (observation count) for a
                state to appear in the profile. Default 5 — under this
                floor Welford variance is too noisy to drive LLM
                annotation.

        Returns:
            Dict mapping ``event_signature → variance`` in ``[0.0, 0.25]``.
            Empty dict when no qualifying states exist (cold-start agent
            OR all states below ``min_observations``).

        Raises:
            ValueError: ``agent_id`` is empty.
        """
        if not agent_id:
            raise ValueError("get_action_risk_profile requires non-empty agent_id")

        per_event: dict[str, float] = {}
        with self._lock:
            for (aid, evt_sig), state in self._event_outcome_welford.items():
                if aid != agent_id:
                    continue
                if event_sig is not None and evt_sig != event_sig:
                    continue
                n = state["n"]
                if n < min_observations:
                    continue
                per_event[evt_sig] = state["m2"] / n if n > 0 else 0.0
        return per_event

    # -- Goal-level reward bias (bidirectional, for ThoughtGate) ----------

    def credit_goal(self, goal_tag: str | None, reward: float) -> None:
        """Update goal-level reward bias.

        Unlike credit_node (unidirectional [0, max]), goal bias allows
        negative values for indirect pathway "no-go" suppression.

        Args:
            goal_tag: Active goal string.  None is a no-op (guard against
                phantom None key in _goal_reward_bias).
            reward: Positive = deliberation helped, negative = wasted time.
        """
        _require_finite(reward, op="credit_goal", name="reward")
        if goal_tag is None:
            return
        with self._lock:
            current = self._goal_reward_bias.get(goal_tag, 0.0)
            updated = current + self.config.reward_bias_alpha * reward
            cap = self.config.max_reward_bias
            self._goal_reward_bias[goal_tag] = max(-cap, min(updated, cap))

    def get_goal_reward_bias(self, goal_tag: str | None) -> float:
        """Return goal-level reward bias for ThoughtGate modulation.

        Returns 0.0 for None goal (no modulation when goalless).
        Positive = lower threshold (deliberate more).
        Negative = raise threshold (skip deliberation).
        """
        if goal_tag is None:
            return 0.0
        return self._goal_reward_bias.get(goal_tag, 0.0)

    def decay_goal_reward_biases(self) -> int:
        """Decay goal-level biases toward zero.  Called alongside decay_reward_biases().

        Uses same decay tau as node biases.  Returns count pruned.
        """
        if not self._goal_reward_bias:
            return 0
        decay_factor = 1.0 / self.config.reward_bias_decay_tau
        pruned = 0
        with self._lock:
            to_remove = []
            for goal, bias in self._goal_reward_bias.items():
                new_bias = bias * (1.0 - decay_factor)
                if abs(new_bias) < 0.001:
                    to_remove.append(goal)
                    pruned += 1
                else:
                    self._goal_reward_bias[goal] = new_bias
            for goal in to_remove:
                del self._goal_reward_bias[goal]
        return pruned

    def decay_cluster_reward_biases(self) -> int:
        """Decay cluster-keyed reward biases toward zero.

        Called per-tick alongside ``decay_reward_biases()`` and
        ``decay_goal_reward_biases()``. Without per-tick decay the
        cluster-bias map accumulates indefinitely; Wire-A
        (release_0_9_1.md Stage 2) reads this map at every LLM
        submission and renders it as the substrate's "felt familiarity"
        annotation, so stale-forever biases would silently lie about
        being "from prior experience" when they're actually "from
        forever ago."

        Uses ``NACConfig.cluster_reward_bias_decay_tau`` (default 300.0,
        ~6x slower than ``reward_bias_decay_tau``). The cluster decay
        timescale is decoupled from the per-tick threshold-modulation
        timescale because Wire-A's substrate-voice annotation needs to
        survive a multi-turn test phase to be expressive — the same
        rationale that decoupled ``percept_valence_decay_tau`` from
        ``reward_bias_decay_tau`` in Wire 2 (B2 fold). See
        ``docs/plans/archive/cluster_reward_bias_decay_tau_split.md`` for the
        calibration math.

        Bidirectional (mirrors ``decay_goal_reward_biases``); prunes
        when ``|bias| < 0.001``. Returns count pruned.
        """
        if not self._cluster_reward_bias:
            return 0
        decay_factor = 1.0 / self.config.cluster_reward_bias_decay_tau
        pruned = 0
        with self._lock:
            to_remove = []
            for key, bias in self._cluster_reward_bias.items():
                # Inherent-class biases (coding_habits_oasis.md §4) are
                # decay-EXEMPT entirely — no decay, no pruning. Innate fears
                # do not extinguish the way learned ones do; pruning-exempt-
                # but-still-decaying would extinguish to an un-pruned ~0,
                # which is extinction with extra steps.
                if key in self._inherent_bias_keys:
                    continue
                new_bias = bias * (1.0 - decay_factor)
                if abs(new_bias) < 0.001:
                    to_remove.append(key)
                    pruned += 1
                else:
                    self._cluster_reward_bias[key] = new_bias
            for key in to_remove:
                del self._cluster_reward_bias[key]
                # A source never outlives its bias (A2): a stale one turns a later, different
                # credit into "mixed" and narrates a bias that no longer exists.
                self._cluster_reward_source.pop(key, None)
        return pruned

    def decay_exploration_visits(self) -> int:
        """Decay per-(agent, tool) exploration visit counts toward zero.

        Part of the substrate exploration policy
        (substrate_exploration_policy.md, Phase 2). Called per-tick from
        agent_loop §8.5 alongside the other ``decay_*`` methods.

        SCOPE — this decays ONLY ``_visit_count`` (the *soft* novelty bonus
        that orders re-selection among already-tried tools). It deliberately
        does NOT touch the sticky ``_ever_selected`` set, so the explore-FIRST
        HARD GATE is **one-shot-per-session**: every available tool is forced
        once, then selection is driven by learned scores + soft novelty — the
        hard gate does not re-open mid-session. That's the right semantics for
        the cradle (no mid-session entity removal). Genuine re-exploration after
        a world change would require ageing ``_ever_selected`` in lockstep here
        — intentionally not implemented (no consumer needs it; the VOID Exp 41
        result did not depend on re-exploration).

        No-op when exploration is off (the map is only populated when
        ``substrate_explore_bonus_weight > 0``). Uses
        ``NACConfig.substrate_explore_decay_tau``; prunes when the effective
        count falls below 0.05. Returns count pruned.
        """
        if not self._visit_count:
            return 0
        decay_factor = 1.0 / self.config.substrate_explore_decay_tau
        pruned = 0
        with self._lock:
            to_remove = []
            for key, count in self._visit_count.items():
                new_count = count * (1.0 - decay_factor)
                if new_count < 0.05:
                    to_remove.append(key)
                    pruned += 1
                else:
                    self._visit_count[key] = new_count
            for key in to_remove:
                del self._visit_count[key]
        return pruned

    # -- Wire 2: Pavlovian percept aversion ------------------------------

    def record_percept_valence(
        self,
        entity_class: str,
        failure_mode: str,
        valence: float,
        *,
        agent_id: str,
    ) -> None:
        """Accumulate Pavlovian percept valence for an (entity_class, failure_mode) pair.

        Called by the PainBus subscriber ``create_percept_valence_subscriber``
        when a pain signal carries enough cause-description metadata to
        attribute valence to a percept *class* (independent of action
        context). Unlike ``record_outcome`` which attributes to a specific
        pending action event, this attributes to the *percept itself* —
        a dragon that burned the agent once now carries elevated aversion
        for *all* dragon percepts in future, even before any action choice.

        The salience-side read happens through
        ``TextSalienceScorer._compute_salience`` via
        ``GatingContext.learned_aversions``.

        Args:
            entity_class: Coarse entity category (e.g., ``"dragon"``,
                ``"fire"``, ``"infant_humanoid"``).  Derived from
                ``PainSignal.context["entity_type"]`` in the subscriber.
                Empty string is rejected.
            failure_mode: Failure-mode key (e.g., ``"burn"``, ``"crush"``,
                ``"drive:hunger"``).  From ``signal.context["failure_mode"]``.
                Empty string is rejected.
            valence: Signed reinforcement.  Pain → negative
                (typical magnitude ``-signal.intensity``); positive
                valences are reserved for future ventral-striatal positive
                conditioning (no producer in 0.9.1).
            agent_id: Per-agent scoping per the CLAUDE.md per-agent stash
                rule.  Required keyword-only.  Empty string is rejected
                (silent collision class — every "agent" merging through
                one shared key is exactly the bug per-agent stash
                discipline closes).

        Raises:
            ValueError: ``agent_id``, ``entity_class``, or ``failure_mode``
                is empty.
        """
        if not agent_id:
            raise ValueError("record_percept_valence requires non-empty agent_id")
        if not entity_class:
            raise ValueError("record_percept_valence requires non-empty entity_class")
        if not failure_mode:
            raise ValueError("record_percept_valence requires non-empty failure_mode")
        _require_finite(valence, op="record_percept_valence", name="valence")
        with self._lock:
            key = (agent_id, entity_class, failure_mode)
            current = self._percept_valences.get(key, 0.0)
            updated = current + self.config.percept_valence_alpha * valence
            cap = self.config.max_percept_valence
            self._percept_valences[key] = max(-cap, min(updated, cap))

    def get_percept_valence(
        self,
        entity_class: str,
        failure_mode: str,
        *,
        agent_id: str,
    ) -> float:
        """Read accumulated Pavlovian valence for an (entity_class, failure_mode) pair.

        Returns 0.0 when ``agent_id`` is empty, when ``entity_class`` /
        ``failure_mode`` is empty, or when no learning exists for the
        triple (cold-start agent or never-encountered failure mode).
        """
        if not agent_id or not entity_class or not failure_mode:
            return 0.0
        return self._percept_valences.get((agent_id, entity_class, failure_mode), 0.0)

    # -- Wire 4: situation-keyed fear (Exp 58, 1.3 Phase 1) ---------------

    def note_active_clusters(self, agent_id: str, clusters: "dict[str, str] | None") -> None:
        """Stash the CURRENT tick's active clusters for the fear subscriber.

        Called by the agent loop right after each tick's encode (which the
        loop performs BEFORE its ``evaluate_failures`` pain tick — Exp 58
        wiring W-4: pain must see this tick's situation, or damage on the
        lit→dark transition tick books fear on the LIT cluster). ``None``
        or empty clears the stash — pain with no noted situation books
        nothing, which is the honest no-op (never a stale situation).
        """
        if not agent_id:
            raise ValueError("note_active_clusters requires non-empty agent_id")
        with self._lock:
            if clusters:
                self._noted_active_clusters[agent_id] = dict(clusters)
            else:
                self._noted_active_clusters.pop(agent_id, None)

    def active_clusters(self, agent_id: str) -> "dict[str, str]":
        """The clusters last noted for ``agent_id`` (empty when none)."""
        with self._lock:
            return dict(self._noted_active_clusters.get(agent_id, {}))

    def record_cluster_fear(
        self,
        agent_id: str,
        cluster_id: str,
        failure_mode: str,
        intensity: float,
    ) -> None:
        """Accumulate situation-keyed fear from a pain signal.

        ``intensity`` is the PainSignal intensity in [0, 1]; the update is
        ``valence -= cluster_fear_alpha * intensity``, clamped to
        ``[-max_cluster_fear, 0]``. ``failure_mode`` outside the
        ``cluster_fear_failure_modes`` allowlist is a silent no-op BY
        DESIGN (Exp 58 wiring W-5: hunger pain must not write fear onto
        the lit/dining clusters — the allowlist is the filter, and it
        lives here so every write path inherits it). Empty ``agent_id``
        raises; empty ``cluster_id`` is a no-op (no situation to key —
        the ``update_cluster_reward`` contract).
        """
        if not agent_id:
            raise ValueError("record_cluster_fear requires non-empty agent_id")
        _require_finite(intensity, op="record_cluster_fear", name="intensity")
        if not cluster_id or not failure_mode:
            return
        if failure_mode not in self.config.cluster_fear_failure_modes:
            return
        with self._lock:
            key = (agent_id, cluster_id, failure_mode)
            current = self._cluster_fear.get(key, 0.0)
            updated = current - self.config.cluster_fear_alpha * max(0.0, float(intensity))
            self._cluster_fear[key] = max(-self.config.max_cluster_fear, min(updated, 0.0))

    def cluster_fear(self, agent_id: str, cluster_id: "str | None") -> float:
        """Read the deepest fear on a cluster (≤ 0; 0.0 when none/unknown)."""
        if not agent_id or not cluster_id:
            return 0.0
        with self._lock:
            values = [v for (aid, cid, _fm), v in self._cluster_fear.items() if aid == agent_id and cid == cluster_id]
        return min(values) if values else 0.0

    def anticipatory_threat_need(self, agent_id: str, clusters: "dict[str, str] | None") -> float:
        """Learned fear of the ACTIVE situation as a normalized [0, 1] need.

        The Wire-3 READ: the deepest fear across the given active clusters,
        expressed as a positive threat-need intensity when it clears
        ``cluster_fear_threshold`` (θ), else 0.0. The caller combines it
        with the innate reactive ``health→threat`` need by **max, never
        sum** (Exp 58 bio SF-6: a sum can exceed 1.0 and be dropped by the
        raw-sensor guard). Normalized by construction: |valence| ≤
        ``max_cluster_fear`` = 1.0.
        """
        if not agent_id or not clusters:
            return 0.0
        deepest = min((self.cluster_fear(agent_id, cid) for cid in clusters.values()), default=0.0)
        # min(1.0, ...) guards a config with max_cluster_fear > 1.0: a need
        # above 1.0 would be silently dropped by recommend_action's
        # raw-sensor guard (drive_value > 1.0 → skip) — the fear signal
        # vanishing entirely is worse than saturating it.
        magnitude = min(1.0, -deepest)
        return magnitude if magnitude >= self.config.cluster_fear_threshold else 0.0

    def _note_rpe(self, rpe: float | None) -> None:
        """Stash the most recent Rescorla-Wagner prediction error magnitude.

        ``CausalLink.update_prediction_rw`` already computes
        ``last_rpe = abs(R - V)``; nothing on NAc exposed it, so
        ``agents/exec_agent.py::_evaluate_staging`` read a
        ``last_predicted_valence`` attribute that has never existed and its
        significance heuristic was a constant (D60). Mirrors what
        ``bridges/tool_pain_bridge.py`` already does internally. Since #850
        staging reads the goal's own surprise instead, and ``last_rpe`` is
        dormant (see it).
        """
        if rpe is None:
            return
        try:
            self._last_rpe = float(rpe)
        except (TypeError, ValueError):
            return

    @property
    def last_rpe(self) -> float:
        """|RPE| of the most recent outcome, 0.0 before any is recorded.

        Surprise, in the Rescorla-Wagner sense: how far the outcome fell from
        what the causal link predicted. Whose outcome it was is not recorded:
        it is whatever NAc updated last.

        Dormant since 2026-12-21: no production reader. Acute staging read it
        until #850, and on the shipped path got the goal's own new
        contemplation link's first surprise, a constant 0.5; it now reads the
        goal's own tool calls' surprise (``GoalCompleted.surprise``).
        ``docs/plans/hybrid_arbitration.md`` names it as a future "recent
        surprise" input. Behaviour tier: n/a.
        """
        return self._last_rpe

    def get_percept_aversions(
        self,
        *,
        agent_id: str,
    ) -> dict[str, float]:
        """Aggregate per-entity_class aversion magnitude for one agent.

        Used by ``TextSalienceScorer`` (via ``GatingContext.learned_aversions``)
        to modulate salience when a percept's text overlaps a known
        aversive entity_class.  Aggregation is **agent-wide** (no
        active-cluster filter) and across all failure modes: for each
        ``entity_class`` under ``agent_id``, takes the most-negative
        valence across all failure modes and returns its absolute value.
        Positive valences are treated as zero (this surface is the
        aversion-side read; positive-conditioning surfaces — when they
        ship — get a separate ``get_percept_attractions``).

        Entries below ``percept_aversion_floor`` are dropped so that
        decayed-to-noise valences don't bleed back into the scorer as
        ghost aversions.

        Args:
            agent_id: Per-agent scoping. Required keyword-only.
                Empty string raises ``ValueError``.

        Returns:
            Dict mapping ``entity_class`` → aversion magnitude in
            ``(0.0, max_percept_valence]``.  Empty dict when the agent
            has no aversive entries.
        """
        if not agent_id:
            raise ValueError("get_percept_aversions requires non-empty agent_id")
        floor = self.config.percept_aversion_floor
        # Most-negative valence per entity_class for this agent.
        per_class: dict[str, float] = {}
        with self._lock:
            for (aid, entity_class, _fm), valence in self._percept_valences.items():
                if aid != agent_id:
                    continue
                if valence >= 0.0:
                    continue  # aversion-side read only
                existing = per_class.get(entity_class)
                if existing is None or valence < existing:
                    per_class[entity_class] = valence
        result: dict[str, float] = {}
        for entity_class, valence in per_class.items():
            magnitude = abs(valence)
            if magnitude < floor:
                continue
            result[entity_class] = magnitude
        return result

    def decay_percept_valences(self) -> int:
        """Decay per-(agent, entity_class, failure_mode) valences toward zero.

        Called per-tick alongside ``decay_reward_biases()``,
        ``decay_goal_reward_biases()``, and ``decay_cluster_reward_biases()``.
        Without per-tick decay the percept-valence map accumulates
        indefinitely; ``TextSalienceScorer`` reads aversion magnitudes
        on every percept arrival and would silently treat
        "burned-by-dragon once, six sessions ago" as equally salient
        to "burned-by-dragon last tick."

        Uses ``NACConfig.percept_valence_decay_tau`` (default 200.0,
        ~4x slower than ``reward_bias_decay_tau``).  Pavlovian fear
        conditioning is biologically slower-extincting than action-
        outcome reward bias; the separate tau preserves that asymmetry.
        Bidirectional — ``abs(new_value) < 0.001`` prune, mirroring
        ``decay_goal_reward_biases`` and ``decay_cluster_reward_biases``.
        Returns count pruned.
        """
        if not self._percept_valences:
            return 0
        decay_factor = 1.0 / self.config.percept_valence_decay_tau
        pruned = 0
        with self._lock:
            to_remove = []
            for key, valence in self._percept_valences.items():
                new_valence = valence * (1.0 - decay_factor)
                if abs(new_valence) < 0.001:
                    to_remove.append(key)
                    pruned += 1
                else:
                    self._percept_valences[key] = new_valence
            for key in to_remove:
                del self._percept_valences[key]
        return pruned

    def update_eligibility(
        self,
        agent_id: str,
        node_id: str,
        activation: float,
        temporal_sig: Any = None,
    ) -> None:
        """Update the eligibility trace for a node.

        Called when a percept activates (completes to) a node. The
        activation strength determines how much credit the node receives
        when a reward arrives later.

        When ``temporal_sig`` (a ``TemporalSignature``) is provided, a
        temporal anchor is also stored. If the fast-decay trace expires
        before a reward arrives, ``distribute_reward`` can still credit
        the node via SCN temporal similarity — at reduced weight
        (``NACConfig.temporal_credit_weight``).

        Args:
            agent_id: Agent context.
            node_id: ATL node that was activated.
            activation: Activation strength (an encoder's match similarity, 1.0 for a new node,
                or a TemporalCreditDistributor event weight).
            temporal_sig: Optional TemporalSignature for SCN-coupled credit.
        """
        _require_finite(activation, op="update_eligibility", name="activation")
        _require_reward_bias_agent_id(agent_id, op="update_eligibility")
        with self._lock:
            self._eligibility[(agent_id, node_id)] = activation
            if temporal_sig is not None:
                self._temporal_anchors[(agent_id, node_id)] = (activation, temporal_sig)

    def distribute_reward(
        self,
        agent_id: str,
        reward: float,
    ) -> list[tuple[str, float]]:
        """Distribute reward to all eligible nodes for an agent.

        Two-path credit assignment:

        1. **Fast-decay path** (existing): nodes with active eligibility
           traces (> 0.01) receive credit proportional to trace strength.
        2. **Temporal fallback** (SCN coupling): nodes whose fast-decay
           trace has expired but that have a temporal anchor receive credit
           proportional to ``TemporalSignature.similarity(anchor, now)``
           scaled by ``NACConfig.temporal_credit_weight`` (default 0.3x).

        The temporal path only fires for nodes NOT already credited by
        the fast-decay path, preventing double-counting.

        Returns list of (node_id, credit_applied) for logging.
        """
        # Exp 37 ablation arm 3: no-op when MAXIM_NAC_REWARD_BIAS_DISABLED=1.
        # Tests whether bio-learning is load-bearing for the cross-session
        # behavioral delta vs LLM in-context recall.
        _require_finite(reward, op="distribute_reward", name="reward")
        if self._reward_bias_disabled:
            return []
        credited: list[tuple[str, float]] = []
        with self._lock:
            # 1. Fast-decay path
            eligible = {
                (aid, nid): strength
                for (aid, nid), strength in self._eligibility.items()
                if aid == agent_id and strength > 0.01
            }

            # 2. Temporal fallback — nodes with expired traces but valid anchors
            temporal_eligible: dict[tuple[str, str], float] = {}
            if self._temporal_anchors:
                try:
                    from maxim.time.temporal_signature import TemporalSignature

                    now_sig = TemporalSignature.now()
                    tcw = self.config.temporal_credit_weight
                    for (aid, nid), (orig_activation, anchor_sig) in self._temporal_anchors.items():
                        if aid != agent_id:
                            continue
                        if (aid, nid) in eligible:
                            continue  # Already credited by fast-decay
                        sim = anchor_sig.similarity(now_sig)
                        temporal_strength = tcw * sim * orig_activation
                        if temporal_strength > 0.01:
                            temporal_eligible[(aid, nid)] = temporal_strength
                except Exception:
                    log_swallowed_exception()  # TemporalSignature not available — skip fallback

            all_eligible = {**eligible, **temporal_eligible}
            if not all_eligible:
                return credited

            # Normalize so total credit = reward
            total_strength = sum(all_eligible.values())
            for (aid, nid), strength in all_eligible.items():
                proportion = strength / total_strength
                credit = reward * proportion
                self.credit_node(aid, nid, credit)
                credited.append((nid, credit))

        # Emit ONE LEARN headline aggregating the per-node updates,
        # outside the lock so disk I/O does not block the next reward
        # arrival.  ``credited`` was populated inside the lock; reading
        # it here is safe because the loop has exited.
        if credited:
            try:
                from maxim.simulation.sim_logger import sim_learn

                top_nid, top_credit = max(credited, key=lambda kv: abs(kv[1]))
                more = f" +{len(credited) - 1} more" if len(credited) > 1 else ""
                sim_learn(
                    f"reward distributed (reward={reward:+.2f}, {len(credited)} nodes)",
                    detail=f"top: {top_nid[:16]} credit={top_credit:+.3f}{more}",
                    source="NAc",
                    agent_id=agent_id or None,
                    reward=reward,
                    nodes_credited=len(credited),
                )
            except Exception:
                log_swallowed_exception()

        return credited

    def decay_reward_biases(self) -> int:
        """Decay all reward biases toward zero.

        Called periodically (e.g., on each tick). Uses exponential decay
        with timescale tau from config. Returns count of biases pruned.
        """
        # Exp 37 ablation arm 3: no-op when MAXIM_NAC_REWARD_BIAS_DISABLED=1.
        if self._reward_bias_disabled:
            return 0
        if not self._reward_bias:
            return 0

        decay_factor = 1.0 / self.config.reward_bias_decay_tau
        pruned = 0
        with self._lock:
            to_remove = []
            for key, bias in self._reward_bias.items():
                new_bias = bias * (1.0 - decay_factor)
                if new_bias < 0.001:
                    to_remove.append(key)
                    pruned += 1
                else:
                    self._reward_bias[key] = new_bias

            for key in to_remove:
                del self._reward_bias[key]

        return pruned

    def decay_eligibility(self, factor: float = 0.9) -> None:
        """Decay all eligibility traces. Called on each tick.

        Also prunes, on every call, each temporal anchor whose fast-decay trace
        has expired AND whose temporal signature is older than
        ``temporal_window_seconds`` (#888), so the anchor fallback reaches back
        at most one window, and ``_temporal_anchors`` cannot grow unboundedly.
        """
        now = time.time()
        temporal_window = self.config.temporal_window_seconds
        with self._lock:
            to_remove = []
            for key, strength in self._eligibility.items():
                new_strength = strength * factor
                if new_strength < 0.01:
                    to_remove.append(key)
                else:
                    self._eligibility[key] = new_strength
            for key in to_remove:
                del self._eligibility[key]
            # Prune every anchor whose fast trace has expired AND that is older than the
            # temporal window — checked on EVERY call, on the anchor's own age (#888). The old
            # check ran only on the call that deleted the trace, so an anchor still young at that
            # moment (any tick faster than ~7 s at the defaults) was never visited again and drew
            # a share of every later reward for the rest of the session.
            stale = [
                key
                for key, (_, sig) in self._temporal_anchors.items()
                if key not in self._eligibility and now - getattr(sig, "timestamp", 0.0) > temporal_window
            ]
            for key in stale:
                del self._temporal_anchors[key]

    def clear_temporal_anchors(self) -> int:
        """Drop every temporal anchor; returns how many. Anchors are session-scoped (never
        persisted), so session end clears them — called from
        ``TemporalCreditDistributor.cleanup_session`` (``BioStack.on_session_end``). (#888)"""
        with self._lock:
            n = len(self._temporal_anchors)
            self._temporal_anchors.clear()
            return n

    def get_threshold_overrides(
        self,
        agent_id: str,
        *,
        base_threshold: float | None = None,
    ) -> dict[str, float]:
        """Build EC threshold overrides from reward biases for an agent.

        Returns a dict of node_id → adjusted_threshold suitable for
        EC.pattern_complete_or_separate(threshold_override=...).

        Formula: threshold_override = base - reward_bias(agent_id, node)
        Clamped to [0.1, base] to prevent degenerate matching.

        Args:
            agent_id: Agent whose reward biases drive the overrides.
            base_threshold: The EC pattern-complete threshold the
                overrides subtract bias from. Production callers
                (LinguisticEncoder) hold a reference to the live EC
                config and MUST pass
                ``ec.config.pattern_complete_threshold`` so the override
                tracks whatever threshold the matching EC instance is
                using. ``None`` falls back to ``0.44`` — the
                ECConfig.pattern_complete_threshold default — preserved
                for legacy callers that lack an EC reference (the few
                isolated unit tests at
                tests/substrate/test_p2_reward_modulation.py::TestP2Mechanism::test_per_agent_isolation,
                tests/unit/test_ec_centroid_drift_fix.py::test_nac_threshold_override_base_tracks_ec_default,
                and tests/unit/test_substrate_recognition.py that
                exercise the NAc directly). The fallback is pinned to
                the EC default by
                ``test_nac_threshold_override_base_tracks_ec_default``.

        Phase 3.5 of docs/plans/archive/ec_centroid_drift_fix.md (2026-05-23)
        replaced a hardcoded ``base = 0.44`` with this parameterized
        form. At non-default EC thresholds (e.g., 0.80 in the P2
        validation sweep) the hardcoded form produced a coupling
        artifact: the override widened recognition by 0.46 in cosine
        space (= 0.80 - 0.44 + bias) instead of the bio-correct
        bias-magnitude widening (0.20 with reward 2.0).
        """
        overrides: dict[str, float] = {}
        # Fallback pinned to ECConfig().pattern_complete_threshold; the
        # coupling test in tests/unit/test_ec_centroid_drift_fix.py
        # asserts both move together.
        base = 0.44 if base_threshold is None else base_threshold
        if self._reward_bias_disabled:  # #889: the ablated bias widens nothing
            return overrides
        with self._lock:
            for (aid, nid), bias in self._reward_bias.items():
                if aid != agent_id or bias < 0.001:
                    continue
                adjusted = base - bias
                overrides[nid] = max(0.10, adjusted)
        return overrides

    def stats(self) -> dict[str, Any]:
        """Return NAc statistics."""
        total_links = sum(len(links) for links in self._links.values())
        return {
            "total_links": total_links,
            "event_signatures": len(self._links),
            "outcome_signatures": len(self._outcome_index),
            "total_observations": self._total_observations,
            "pending_events": len(self._pending_events),
            "priors": len(self._priors),
            "reward_biases": len(self._reward_bias),
            "eligibility_traces": len(self._eligibility),
        }

    def __bool__(self) -> bool:
        """A store that EXISTS is truthy even when EMPTY (#839).

        Defining ``__len__`` alone makes an empty store falsy, so ``if store:`` / ``if not store:``
        silently skipped it until something else wrote its first entry (e.g. MemoryAgent dropped
        every capture into an empty hippocampus). Presence is ``is not None``; emptiness is
        ``len(store) == 0``.
        """
        return True

    def __len__(self) -> int:
        """Total number of causal links."""
        return sum(len(links) for links in self._links.values())

    # ─────────────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────────────

    def dump(self) -> dict[str, Any]:
        """Return NAc state as a JSON-serializable dict.

        P3.5 Stage 1 — BioSystemSnapshot Protocol conformance. Acquires
        the same mutex the pre-refactor save() body held.

        Wire 2 (release_0_9_1.md Stage 3): adds ``percept_valences``.
        Wire 1 (release_0_9_1.md Stage 4): adds
        ``event_outcome_welford``. The envelope-level
        ``_format_version`` stamped by ``save()`` is ``_NAC_FORMAT_VERSION``
        (its history is the comment at its definition); backward-compat
        readers (``load_state``) read every later-added key as empty so
        older payloads still load.
        """
        with self._lock:
            return {
                "version": "1.0",  # legacy payload string — tombstoned, do not bump
                "links": {event_sig: [link.to_dict() for link in links] for event_sig, links in self._links.items()},
                # Sets of link ids: written sorted, or the saved bytes follow PYTHONHASHSEED (#1789).
                "outcome_index": {k: sorted(v) for k, v in self._outcome_index.items()},
                "priors": self._priors,
                "total_observations": self._total_observations,
                "reward_bias": {f"{aid}:{nid}": bias for (aid, nid), bias in self._reward_bias.items()},
                "goal_reward_bias": dict(self._goal_reward_bias),
                # G4: cluster-keyed tool reward bias (Track 2 of
                # grounded_language_acquisition.md Phase 0+). Keys join
                # the (agent_id, cluster_id, tool_signature) triple with
                # ``\x1f`` (ASCII unit separator) so they can be split
                # back unambiguously even when tool_signature contains
                # ``:`` (which ``build_tool_signature`` does for the
                # ``use`` tool — ``tool:use:dodge``).
                "cluster_reward_bias": {
                    f"{aid}\x1f{cid}\x1f{tsig}": bias for (aid, cid, tsig), bias in self._cluster_reward_bias.items()
                },
                # S1: credit provenance, same key encoding. Absent in pre-S1
                # files -> loads as empty -> annotation renders without a "why"
                # clause (degrades to the old behaviour, never fabricates one).
                "cluster_reward_source": {
                    f"{aid}\x1f{cid}\x1f{tsig}": src for (aid, cid, tsig), src in self._cluster_reward_source.items()
                },
                # 1.2 poison-resistance slice: the inherent-class marker — a
                # sorted list (deterministic serialization) of composite keys
                # that are a subset of cluster_reward_bias's keys. Absent in
                # pre-1.2 files -> loads as empty (additive-key precedent).
                "inherent_bias_keys": sorted(
                    f"{aid}\x1f{cid}\x1f{tsig}" for (aid, cid, tsig) in self._inherent_bias_keys
                ),
                # Wire 2 (release_0_9_1.md Stage 3): per-agent Pavlovian
                # percept valences.  Same ``\x1f`` separator as
                # ``cluster_reward_bias`` so entity_class / failure_mode
                # values containing ``:`` (drive specs like
                # ``drive:hunger``) round-trip cleanly.
                "percept_valences": {
                    f"{aid}\x1f{ec}\x1f{fm}": valence for (aid, ec, fm), valence in self._percept_valences.items()
                },
                # Wire 4 (Exp 58, 1.3 Phase 1): situation-keyed fear, same
                # ``\x1f`` encoding (failure_mode carries ``:``). Absent in
                # pre-1.4 files → loads as empty. The active-cluster stash is
                # runtime-ephemeral and deliberately NOT persisted.
                "cluster_fear": {
                    f"{aid}\x1f{cid}\x1f{fm}": valence for (aid, cid, fm), valence in self._cluster_fear.items()
                },
                # Wire 1 (release_0_9_1.md Stage 4): per-(agent_id,
                # event_signature) Welford state for outcome variance.
                # ``\x1f`` separator joins the composite key so a future
                # event_signature containing ``:`` (e.g. ``tool:use:dodge``)
                # round-trips unambiguously. The value is a JSON-serializable
                # 3-tuple dict ``{"mean": float, "m2": float, "n": float}``;
                # ``n`` stays float-typed because it's only used for
                # division and that avoids an int/float JSON round-trip
                # issue under some loaders.
                "event_outcome_welford": {
                    f"{aid}\x1f{evt_sig}": dict(state) for (aid, evt_sig), state in self._event_outcome_welford.items()
                },
            }

    def load_state(self, state: dict[str, Any]) -> None:
        """Mutate self in place from a state dict.

        P3.5 Stage 1 — BioSystemSnapshot Protocol conformance. Preserves
        runtime wires (self.config, self.ec, whatever was wired at
        construction). Does NOT acquire the NAc mutex because callers
        expect load-time quiescence; acquiring self._lock here would
        deadlock with any concurrent observe() call in a long-running
        sim.

        Round 2 fold: the payload-layer ``version`` check is removed
        for consistency with the envelope-authoritative versioning
        tombstone documented in ``memory/snapshot.py``.
        """
        self._links = {
            event_sig: [CausalLink.from_dict(link_data) for link_data in links]
            for event_sig, links in state.get("links", {}).items()
        }
        self._outcome_index = {k: set(v) for k, v in state.get("outcome_index", {}).items()}
        self._priors = state.get("priors", {})
        self._total_observations = state.get("total_observations", 0)

        # P2: Load reward biases. float() coercion + skip-on-failure
        # mirrors the Welford block below: a corrupt (e.g. string-valued)
        # bias must not load "successfully" and then poison every later
        # arithmetic consumer — decay-on-load and the per-tick agent_loop
        # §8.5 decay block both multiply these values, and a TypeError
        # there disables ALL per-tick NAc maintenance for the session
        # (review fold, Exec #1).
        # A non-finite value (``json.load`` accepts NaN/Infinity) is DROPPED
        # and counted: NaN is never pruned (``nan < 0.001`` is False) and the
        # clamps turn it into the cap. Disk data, so drop + one warning below,
        # where a live caller passing one raises (``_require_finite``).
        # A finite value outside its live writer's range is CLAMPED to it and
        # counted (#1102): a pre-clamp, hand-edited or corrupt file otherwise
        # loads a negative ``reward_bias`` (an invariant the #910 annotators
        # rely on) or an above-cap bias. ``_load_bounds`` is the one table.
        non_finite: dict[str, int] = {}
        out_of_range: dict[str, int] = {}
        bounds = self._load_bounds()
        self._reward_bias = {}
        for key_str, bias in state.get("reward_bias", {}).items():
            # First ':' — agent ids cannot hold one (_require_reward_bias_agent_id); node ids can.
            parts = key_str.split(":", 1)
            if len(parts) != 2:
                continue
            try:
                value = float(bias)
            except (TypeError, ValueError):
                continue
            if _count_non_finite(value, "reward_bias", non_finite):
                continue
            value = _clamp_loaded(value, bounds["reward_bias"], "reward_bias", out_of_range)
            if value > 0.0:  # zero is absent, as credit_node leaves it
                self._reward_bias[(parts[0], parts[1])] = value

        # Goal-level reward biases (backward-compatible: missing → empty)
        self._goal_reward_bias = {}
        for goal, bias in state.get("goal_reward_bias", {}).items():
            try:
                value = float(bias)
            except (TypeError, ValueError):
                continue
            if not _count_non_finite(value, "goal_reward_bias", non_finite):
                self._goal_reward_bias[goal] = _clamp_loaded(
                    value, bounds["goal_reward_bias"], "goal_reward_bias", out_of_range
                )

        # G4: cluster-keyed reward biases. Missing field → empty dict
        # (backward-compatible: every aut_nac.json written before G4
        # closure lacks this key, and substrate-primary still works —
        # ``cluster_reward_bias()`` returns 0.0 for unknown triples).
        self._cluster_reward_bias = {}
        for key_str, bias in state.get("cluster_reward_bias", {}).items():
            parts = key_str.split("\x1f", 2)
            if len(parts) != 3:
                continue
            try:
                value = float(bias)
            except (TypeError, ValueError):
                continue
            if not _count_non_finite(value, "cluster_reward_bias", non_finite):
                self._cluster_reward_bias[(parts[0], parts[1], parts[2])] = _clamp_loaded(
                    value, bounds["cluster_reward_bias"], "cluster_reward_bias", out_of_range
                )

        # 1.2 inherent-class marker. Missing field → empty (pre-1.2 files).
        # Only markers whose bias actually loaded are kept — a marker naming
        # a bias the file does not hold would be a dangling exemption that
        # silently shields nothing (and could shield a LATER unrelated bias
        # that reuses the key).
        self._inherent_bias_keys = set()
        for key_str in state.get("inherent_bias_keys", []) or []:
            parts = str(key_str).split("\x1f", 2)
            if len(parts) != 3:
                continue
            key = (parts[0], parts[1], parts[2])
            if key in self._cluster_reward_bias:
                self._inherent_bias_keys.add(key)

        # S1 credit provenance. Missing field → empty (pre-S1 files).
        self._cluster_reward_source = {}
        for key_str, src in state.get("cluster_reward_source", {}).items():
            parts = key_str.split("\x1f", 2)
            if len(parts) != 3 or not isinstance(src, str):
                continue
            if src in self.CREDIT_SOURCES:
                self._cluster_reward_source[(parts[0], parts[1], parts[2])] = src
        # A file written before A2 can hold sources whose bias had already decayed away.
        orphaned = self._drop_orphan_cluster_reward_sources()
        if orphaned:
            logger.warning("NAc load: dropped %d orphaned cluster_reward_source entries (no matching bias)", orphaned)

        # Wire 2 (release_0_9_1.md Stage 3): per-agent percept valences.
        # Missing field → empty dict (backward-compat: any ``aut_nac.json``
        # written by a 1.0 ``_format_version`` build lacks this key and
        # ``get_percept_valence`` / ``get_percept_aversions`` return
        # empty for unknown triples).
        self._percept_valences = {}
        for key_str, valence in state.get("percept_valences", {}).items():
            parts = key_str.split("\x1f", 2)
            if len(parts) != 3:
                continue
            try:
                value = float(valence)
            except (TypeError, ValueError):
                continue
            if not _count_non_finite(value, "percept_valences", non_finite):
                self._percept_valences[(parts[0], parts[1], parts[2])] = _clamp_loaded(
                    value, bounds["percept_valences"], "percept_valences", out_of_range
                )

        # Wire 4 (Exp 58): situation-keyed fear. Missing field → empty
        # (backward-compat: pre-1.4 payloads). Loaded values are re-clamped
        # to [-max_cluster_fear, 0] so a hand-edited or foreign file cannot
        # smuggle positive "fear" or exceed the cap.
        self._cluster_fear = {}
        for key_str, valence in state.get("cluster_fear", {}).items():
            parts = key_str.split("\x1f", 2)
            if len(parts) != 3:
                continue
            try:
                v = float(valence)
            except (TypeError, ValueError):
                continue
            if _count_non_finite(v, "cluster_fear", non_finite):
                continue  # before the clamp, which reads NaN / -inf as the deepest fear
            self._cluster_fear[(parts[0], parts[1], parts[2])] = _clamp_loaded(
                v, bounds["cluster_fear"], "cluster_fear", out_of_range
            )

        # Wire 1 (release_0_9_1.md Stage 4): per-(agent_id, event_signature)
        # Welford state. Missing field → empty dict (backward-compat: any
        # ``aut_nac.json`` written before Wire 1 lacks this key and
        # ``get_action_risk_profile`` returns ``{}`` for cold-start until
        # the first new outcome refreshes the state).
        self._event_outcome_welford = {}
        for key_str, raw_state in state.get("event_outcome_welford", {}).items():
            parts = key_str.split("\x1f", 1)
            if len(parts) != 2:
                continue
            if not isinstance(raw_state, dict):
                continue
            # Coerce to float for the divisions in get_action_risk_profile;
            # JSON loaders may surface int for n if it was a whole number.
            try:
                self._event_outcome_welford[(parts[0], parts[1])] = {
                    "mean": float(raw_state.get("mean", 0.0)),
                    "m2": float(raw_state.get("m2", 0.0)),
                    "n": float(raw_state.get("n", 0.0)),
                }
            except (TypeError, ValueError):
                # Corrupt entry — skip; tests assert this doesn't crash load.
                continue
            welford = self._event_outcome_welford[(parts[0], parts[1])]
            if any(_count_non_finite(v, "event_outcome_welford", non_finite) for v in welford.values()):
                del self._event_outcome_welford[(parts[0], parts[1])]
        if non_finite:
            logger.warning("NAc load dropped non-finite stored values (NaN/inf): %s", non_finite)
        if out_of_range:
            logger.warning("NAc load clamped stored values out of range to their writers' bounds: %s", out_of_range)

    def _load_bounds(self) -> dict[str, tuple[float, float]]:
        """Each restored bias map's range: the clamp its NAc writer applies (#1102). Behaviour tier: invariant.

        ``load_state`` reads this one table, so a restored value lands where repeated live NAc credit saturates
        (pinned by ``test_nac_load_clamp_1102.py::test_load_bounds_equal_what_the_live_writers_saturate_at``).
        The NAc writers clamp; not every producer of a stored map does. ``hivemind.merge.nac_merge_many`` folds
        ``reward_bias`` with no upper cap and ``goal_reward_bias`` with no clamp (docs/bugs D85, open), and
        ``nac_merge`` clamps to its own default caps, not this NAc's config. The load clamp catches both on reload.
        Only ``reward_bias`` drops a value at 0 ("zero is absent", as ``credit_node`` does); a positive fear
        clamps to a KEPT 0.0, as ``record_cluster_fear`` keeps one.
        """
        c = self.config
        return {
            "reward_bias": (0.0, c.max_reward_bias),  # credit_node; a 0 is dropped (zero is absent)
            "goal_reward_bias": (-c.max_reward_bias, c.max_reward_bias),  # credit_goal
            "cluster_reward_bias": (-c.max_cluster_reward_bias, c.max_cluster_reward_bias),  # update_cluster_reward
            "percept_valences": (-c.max_percept_valence, c.max_percept_valence),  # record_percept_valence
            "cluster_fear": (-c.max_cluster_fear, 0.0),  # record_cluster_fear
        }

    def apply_wall_clock_decay(self, elapsed_s: float) -> dict[str, int]:
        """Age the bias surfaces by elapsed wall-clock seconds.

        Dormant since 2026-10-18: owner decision 2026-10-17 (experience_clock_decay.md
        decision 2, Q7), no forgetting while the agent is switched off. ``load()`` calls
        this with ``now - saved_at`` ONLY when ``NACConfig.offline_wall_decay`` is True
        (default False); the behaviour under that opt-in is the 1.3-era one, unchanged.
        Resurrection (a default-on path, or new features on this one) needs an
        experiment that earns offline forgetting a behavioural weight. Schedule
        rationale on the NACConfig field comments.

        Two half-life schedules:
        - ``cluster_bias_wall_decay_half_life_s`` → ``_cluster_reward_bias``
        - ``bias_wall_decay_half_life_s`` → ``_reward_bias``,
          ``_goal_reward_bias``, ``_percept_valences``, ``_cluster_fear``
          (fear has NO tick-anchored decay, so unlike its siblings a
          sub-floor fear entry is never pruned by a later in-session
          tick — it wall-decays only)

        Entries the decay itself pushes below the 0.001 magnitude floor
        are pruned (same floor as the tick-anchored ``decay_*``
        methods). Entries ALREADY below the floor at save time pass
        through decayed-but-kept — pruning them here would make an
        immediate save→load round-trip lossy (the first in-session tick
        decay prunes them anyway, so production behavior is unchanged).
        Causal links and Welford variance are deliberately untouched —
        they are accumulated statistics, not activations. Inherent-class
        cluster biases (``_inherent_bias_keys``, Queen curation) are exempt
        here exactly as in the per-tick ``decay_cluster_reward_biases`` —
        no decay, no pruning (#818: they halved every day offline, and a
        pruned one left its inherent marker pointing at nothing).

        Returns:
            Dict of ``{surface_name: pruned_count}`` for surfaces that
            had at least one entry pruned (empty when nothing changed).
        """
        if elapsed_s <= 0:
            return {}

        def _decay(biases: dict, half_life_s: float, exempt: frozenset | set = frozenset()) -> tuple[dict, int]:
            if not biases or half_life_s <= 0:
                return biases, 0
            factor = 0.5 ** (elapsed_s / half_life_s)
            kept: dict = {}
            pruned = 0
            for key, value in biases.items():
                if key in exempt:
                    kept[key] = value
                    continue
                new_value = value * factor
                if abs(new_value) < 0.001 and abs(value) >= 0.001:
                    pruned += 1
                else:
                    kept[key] = new_value
            return kept, pruned

        results: dict[str, int] = {}
        slow = self.config.bias_wall_decay_half_life_s
        fast = self.config.cluster_bias_wall_decay_half_life_s
        with self._lock:
            self._reward_bias, p = _decay(self._reward_bias, slow)
            if p:
                results["reward_bias_pruned"] = p
            self._goal_reward_bias, p = _decay(self._goal_reward_bias, slow)
            if p:
                results["goal_reward_bias_pruned"] = p
            self._percept_valences, p = _decay(self._percept_valences, slow)
            if p:
                results["percept_valences_pruned"] = p
            # Wire 4: fear wall-decays in the SLOW class only — no per-tick
            # decay caller exists BY DESIGN (Exp 58: extinction is active
            # re-learning; a fear must survive the training→probe gap and
            # the cross-session boundary Phase 2 needs).
            self._cluster_fear, p = _decay(self._cluster_fear, slow)
            if p:
                results["cluster_fear_pruned"] = p
            self._cluster_reward_bias, p = _decay(self._cluster_reward_bias, fast, self._inherent_bias_keys)
            if p:
                results["cluster_reward_bias_pruned"] = p
            self._drop_orphan_cluster_reward_sources()
        return results

    def _drop_orphan_cluster_reward_sources(self) -> int:
        """Drop every ``_cluster_reward_source`` entry whose ``_cluster_reward_bias`` entry is gone (A2).

        A source is provenance OF a bias, so it must not outlive it: an orphan made a later credit from a
        different branch report ``"mixed"``, glossed a "why" for a bias that no longer exists, and grew and
        persisted without bound. Caller holds ``self._lock`` (or load-time quiescence). Returns the count.
        """
        orphans = [key for key in self._cluster_reward_source if key not in self._cluster_reward_bias]
        for key in orphans:
            del self._cluster_reward_source[key]
        return len(orphans)

    def save(self, path: str | None = None, *, overwrite: bool = False) -> None:
        """Save NAc state to JSON file.

        If ``path`` is omitted, falls back to ``self.config.persistence_path``.
        Raises ``ValueError`` if neither is set. ``overwrite`` replaces an existing file this instance
        never read; without it such a save raises ``StoreOverwriteRefused`` (#971).

        Stamps ``_format_version`` at ``_NAC_FORMAT_VERSION`` (the
        version history is the comment at its definition).
        Backward-compat reader accepts older payloads:
            - 1.0: ``percept_valences`` + ``event_outcome_welford`` absent
            - 1.1 (Wire 2): ``event_outcome_welford`` absent
            - ≤1.2: ``saved_at`` absent (no decay-on-load)
            - ≤1.3: ``cluster_fear`` absent (Wire 4, Exp 58)
        Missing keys deserialise to empty dicts; the version drift
        is surfaced once per process via ``check_format_version``.
        """
        path = path or self.config.persistence_path
        if path is None:
            raise ValueError("NAc.save() requires a path or NACConfig.persistence_path to be set")
        path = self._default_store_path(path)  # `~` means home (#950)
        self._check_store_write(path, overwrite=overwrite)

        from maxim.utils.atomic_io import atomic_write_json
        from maxim.utils.format_version import with_format_version

        payload = self.dump()
        # Wall-clock stamp for decay-on-load (1.3,
        # nac_cross_session_persistence.md). Stamped HERE, not in dump():
        # dump() is the BioSystemSnapshot state surface (two dumps of
        # identical state must compare equal — pinned by
        # test_bio_system_snapshot.py); saved_at is a persistence-envelope
        # concern of the file writer. Without it a future loader has
        # nothing but file mtime to age biases by.
        payload["saved_at"] = time.time()
        atomic_write_json(path, with_format_version(payload, version=_NAC_FORMAT_VERSION))
        self._claim_store_file(path)
        logger.info("Saved NAc to %s (%d links)", path, len(self))

    def _offline_decay_enabled(self, apply_decay: bool | None, *, caller: str) -> bool:
        """Resolve the offline wall-clock decay switch for one ``load``/``load_safe`` call.

        ``NACConfig.offline_wall_decay`` is the switch (default False, owner decision
        2026-10-17). The deprecated ``apply_decay=`` keyword is accepted through 1.4.x and,
        when passed, decides this one load whatever the config says (owner decision
        2026-10-18): ``True`` applies the offline decay, ``False`` applies none. It is
        removed in 1.5.0 (Q7): from that series on, passing it raises ``TypeError``, so the
        release that bumps to 1.5 must delete it.
        """
        if apply_decay is None:
            return self.config.offline_wall_decay
        import importlib
        import warnings

        # Read at call time (tests patch it). Not a static ``from maxim import``: that edge from decisions/ to the
        # package root changes the mypy ratchet's import graph and surfaces a real, pre-existing error in
        # runtime/bootstrap.py::build_default_network: `Incompatible types in assignment (expression has type
        # "None", variable has type "DNConfig")` (``dn_config = None`` in its no-YAML branch). Tracked for
        # Session V as #1377 (bootstrap.py dn_config typing); switch to the static import once #1377 is fixed.
        version = str(getattr(importlib.import_module("maxim"), "__version__", ""))
        if _version_series(version) >= (1, 5):
            raise TypeError(
                f"NAc.{caller}(apply_decay=...) was removed in 1.5.0; offline decay is "
                "NACConfig(offline_wall_decay=True) (default off: no forgetting while switched off)"
            )
        warnings.warn(
            f"NAc.{caller}(apply_decay=...) is deprecated and removed in 1.5.0. NAc no longer "
            "forgets while switched off by default; offline wall-clock decay is the Dormant opt-in "
            "NACConfig(offline_wall_decay=True). Until then apply_decay=True/False decides this one "
            "load (decay / no decay).",
            DeprecationWarning,
            stacklevel=3,
        )
        return bool(apply_decay)

    def load(self, path: str | None = None, *, apply_decay: bool | None = None) -> None:
        """Load NAc state from JSON file.

        If ``path`` is omitted, falls back to ``self.config.persistence_path``.
        Raises ``ValueError`` if neither is set.

        No offline forgetting by default (owner decision 2026-10-17): the maps load
        exactly as saved, whatever wall-clock time passed. Only under the Dormant
        ``NACConfig.offline_wall_decay=True`` opt-in are the bias surfaces aged by the
        wall-clock time since the file's ``saved_at`` stamp (``apply_wall_clock_decay``).

        Args:
            apply_decay: DEPRECATED, removed in 1.5.0 (see ``_offline_decay_enabled``).
                ``True``/``False`` decides offline decay for this one load; omit it to use
                ``NACConfig.offline_wall_decay``.
        """
        decay = self._offline_decay_enabled(apply_decay, caller="load")
        path = path or self.config.persistence_path
        if path is None:
            raise ValueError("NAc.load() requires a path or NACConfig.persistence_path to be set")
        self._load_file(self._default_store_path(path), decay=decay)  # `~` means home (#950)

    def _load_file(self, path: str, *, decay: bool) -> None:
        """The body of ``load`` once the path and the offline-decay switch are resolved."""
        with open(path, encoding="utf-8") as f:
            state = json.load(f)

        from maxim.utils.format_version import check_format_version

        check_format_version(state, "nac", log=logger)
        # load_state also drops orphaned cluster_reward_source entries (A2), decay or not.
        self.load_state(state)
        self._claim_store_file(path)

        # Opt-in offline decay. Lives HERE (the file entry point) and NOT in load_state,
        # so dump-shape round-trips that never crossed a wall-clock gap — hivemind
        # nac_merge, snapshot restores — stay byte-faithful. ``isinstance(saved_at, bool)``
        # guard: JSON ``true`` passes the (int, float) check and would read as epoch-second
        # 1 → ~56 years elapsed → every bias pruned from a corrupt-but-parseable file.
        saved_at = state.get("saved_at")
        if decay and isinstance(saved_at, (int, float)) and not isinstance(saved_at, bool) and saved_at > 0:
            elapsed_s = time.time() - float(saved_at)
            decayed = self.apply_wall_clock_decay(elapsed_s)
            if decayed:
                # WARNING, not INFO: pruned learning is irreversible once the next save
                # overwrites the file, so an operator must be able to see it happened.
                logger.warning(
                    "NAc decay-on-load pruned entries: %.1fh elapsed since save — %s",
                    elapsed_s / 3600.0,
                    decayed,
                )
        logger.info("Loaded NAc from %s (%d links, %d biases)", path, len(self), len(self._reward_bias))

    def load_safe(self, path: str | None = None, *, apply_decay: bool | None = None) -> tuple[bool, str | None]:
        """Load with recovery on failure. Returns (success, error_message).

        A missing file is a fresh start. An UNREADABLE one (``is_unreadable_store_error``) is copied to
        ``<name>.corrupt-<UTC timestamp>``, the store is emptied through its snapshot contract, and the
        next save replaces the original (#971, the #939 rule). An ``OSError`` propagates: it never
        licenses replacing the file. Offline decay as in ``load`` (default none); ``apply_decay=`` is
        deprecated the same way and warns here even when the file is missing.
        """
        decay = self._offline_decay_enabled(apply_decay, caller="load_safe")
        path = path or self.config.persistence_path
        if path is None:
            raise ValueError("NAc.load_safe() requires a path or NACConfig.persistence_path to be set")
        path = self._default_store_path(path)  # `~` means home (#950)
        if not os.path.exists(path):
            logger.info("No existing NAc file at %s, starting fresh", path)
            return True, None
        try:
            self._load_file(path, decay=decay)
            return True, None
        except Exception as e:
            if not is_unreadable_store_error(e):
                raise
            error_msg = f"Corrupt NAc file ({type(e).__name__}): {e}"
            logger.warning("%s — starting with empty causal model", error_msg)
            # Empties EVERY surface load_state sets (a load that failed partway can leave some
            # populated), then keeps a copy. The hand-kept reset list it replaces had drifted: it missed
            # cluster_fear, cluster_reward_source and the inherent-bias keys.
            self.start_fresh_keeping_copy(path)
            return False, error_msg

    def get_version(self) -> str:
        """Return the data format version ``save()`` stamps."""
        return _NAC_FORMAT_VERSION


__all__ = ["NAc", "NACConfig"]
