"""Modality tags and the ``{modality: cluster_id}`` set, in a leaf module with no ``maxim`` imports (#1150).

The shared dispatch path (``runtime/tool_dispatch.py::record_outcome``) validates the cluster set and routes
credit by these tags on every outcome, with or without an NAc. They live here, not in ``decisions/nac.py`` and
``embodiment/sensory_streams.py``, so that path loads no bio package: B2 prerequisite 2, guarded by
``tests/unit/test_tool_dispatch_bio_free_1150.py``. Both old homes re-export every name, so the objects are the
same.
"""

from __future__ import annotations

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

# The interoceptive channel tag. Interoception is special-cased by consumers
# by NAME: it feeds ``current_drives`` (the drive-affinity heuristic), it is
# the legacy single-cluster alias (``current_cluster_id`` /
# ``LLMProposal.cluster_id``), and it is the ONLY channel generic
# tool-success credit may write to (the write-side complement of
# de-dilution — see tool_dispatch.record_outcome). ``decisions.nac`` names it
# ``INTEROCEPTION_MODALITY`` and ``embodiment.sensory_streams`` names it
# ``INTEROCEPTION_TAG``; both re-export this one constant (they were two
# copies pinned equal by tests/unit/test_modality_seam.py until #1150).
INTEROCEPTION_TAG = "interoception"
INTEROCEPTION_MODALITY = INTEROCEPTION_TAG

# The shipped exteroceptive channel tag (sound localization / azimuth).
# Consumers special-case it by NAME: the credit router prefers it as the
# operant pending-action key (``tool_dispatch.record_outcome``), and EC
# gives it frozen-centroid semantics. A rename must go through this
# constant — a bare string literal would silently de-preference operant
# routing (pre-merge review finding, cross-confirmed by both lenses).
AUDIO_TAG = "audio"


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


__all__ = [
    "AUDIO_TAG",
    "INTEROCEPTION_MODALITY",
    "INTEROCEPTION_TAG",
    "ModalityClusters",
    "fold_legacy_cluster_id",
    "require_valid_modality_clusters",
]
