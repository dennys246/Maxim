"""Named Percept factories — canonical constructors for common percept types.

Phase 4 of reaction_abstraction_plan. Every Percept produced in the
codebase should flow through one of these factories so context, modality,
and agent_id are populated uniformly. F0.6 (Percept factory consolidation)
is absorbed into this module.

The factories are functions, not classes. They return Percept instances
with the right PerceptContext and modality set. Callers that need a
PerceptProducer-shaped object (next_percept() → Percept | None) wrap
the factory in a polling adapter — the factory itself is stateless.

**This module is the SINGLE percept-logging layer.** Each factory calls
``_log_percept`` once at construction, so a percept appears exactly once in
the terminal trace, the JSONL log, and the console ``/ws`` stream. A caller
that ALSO logs its percept double-counts it — ``ConversationalSource`` did
exactly that and every conversational percept was emitted twice. Do not add
a ``sim_percept`` call at a layer that builds percepts through this module.

Known exception: ``simulation/scenario_source.py`` constructs ``Percept``
DIRECTLY rather than through a factory, so it carries its own ``sim_percept``
call (single, not duplicated). Routing it through a factory would fold that
last case in and is the tidier end state.
"""

from __future__ import annotations

import time
from typing import Any

from maxim.agents.bus import Percept
from maxim.agents.modality import SensoryModality, SensoryTag
from maxim.agents.percept_context import PerceptContext
from maxim.utils.input_source import InputSource


def _log_percept(source: str, content: str | None, modality: str) -> None:
    """Best-effort sim_percept call. No-op outside simulation context."""
    try:
        from maxim.simulation.sim_logger import sim_percept

        sim_percept(source, (content or "")[:200], modality=modality)
    except Exception:
        pass


def make_text_percept(
    text: str,
    *,
    source: str = "text",
    agent_id: str | None = None,
    channel: str | None = None,
    sender: str | None = None,
    salience: float = 0.5,
    novelty: float = 0.3,
    metadata: dict[str, Any] | None = None,
    sensory: SensoryTag | None = None,
    origin: InputSource,
) -> Percept:
    """Create a text-modality Percept with proper context.

    This is the canonical factory for string-based stimuli: CLI input,
    NPC scene text, narrative, conversation archives. Both MaximAgent
    (single-agent) and AgentPool (multi-agent) use this to produce
    typed Percepts from string input.

    ``origin`` is REQUIRED, with no default (#1729): who the text came from, the voice-turn gate's input. Comms,
    another agent's narrative and a non-clean sim are ``InputSource.UNKNOWN``; forgetting it is a ``TypeError``.
    """
    if not isinstance(origin, InputSource):
        raise TypeError(f"make_text_percept(origin=) needs an InputSource, got {origin!r}")
    ts = time.time()
    ctx = PerceptContext(
        channel=channel,  # type: ignore[arg-type]
        sender=sender,
        timestamp=ts,
        agent_id=agent_id,
    )
    if sensory is None:
        sensory = SensoryTag(modality=SensoryModality.NARRATIVE)
    _log_percept(source, text, "text")
    return Percept(
        timestamp=ts,
        source=source,
        content=text,
        salience=salience,
        novelty=novelty,
        context=ctx,
        modality="text",
        metadata=metadata,
        sensory=sensory,
        origin=origin,
    )


def make_scene_percept(
    scene_text: str,
    *,
    agent_id: str | None = None,
    salience: float = 0.6,
    metadata: dict[str, Any] | None = None,
    sensory: SensoryTag | None = None,
) -> Percept:
    """Create a narrative/scene Percept for DM campaign encounters."""
    ts = time.time()
    ctx = PerceptContext(
        channel="narrative",
        timestamp=ts,
        agent_id=agent_id,
    )
    if sensory is None:
        sensory = SensoryTag(modality=SensoryModality.NARRATIVE)
    _log_percept("narrative", scene_text, "text")
    return Percept(
        timestamp=ts,
        source="narrative",
        content=scene_text,
        salience=salience,
        novelty=0.5,
        context=ctx,
        modality="text",
        metadata=metadata,
        sensory=sensory,
    )


def make_intero_percept(
    content: str,
    *,
    source: str = "embodiment",
    agent_id: str | None = None,
    salience: float = 0.3,
    novelty: float = 0.2,
    metadata: dict[str, Any] | None = None,
    sensory: SensoryTag | None = None,
) -> Percept:
    """Create an interoceptive Percept (body state, vital metrics)."""
    ts = time.time()
    ctx = PerceptContext(
        channel="internal",
        timestamp=ts,
        agent_id=agent_id,
    )
    if sensory is None:
        sensory = SensoryTag(modality=SensoryModality.INTEROCEPTION)
    _log_percept(source, content, "intero")
    return Percept(
        timestamp=ts,
        source=source,
        content=content,
        salience=salience,
        novelty=novelty,
        context=ctx,
        modality="intero",
        metadata=metadata,
        sensory=sensory,
    )


def make_audio_percept(
    azimuth: float,
    *,
    source: str = "audio",
    agent_id: str | None = None,
    salience: float = 0.5,
    novelty: float = 0.3,
    metadata: dict[str, Any] | None = None,
    sensory: SensoryTag | None = None,
) -> Percept:
    """Create an audio sound-localization Percept (sound direction).

    ``azimuth`` is the normalized horizontal direction in ``[-1, 1]``
    (``-1`` = left, ``0`` = centered/front, ``+1`` = right). It is carried
    both in the human-readable ``content`` and in ``metadata["azimuth"]``
    so the substrate encoder can route it through the ``"audio"`` modality
    (see :func:`maxim.similarity.encoder.SensorEncoder.encode_sensors`).

    Channel is ``"internal"`` (sensor telemetry) and the sensory tag is
    ``SOUND``; modality is ``"audio"``. See
    ``docs/embodiment/reachy_mini/audio_localization.md`` for how a real device's onboard DoA
    feeds this factory.
    """
    ts = time.time()
    ctx = PerceptContext(
        channel="internal",
        timestamp=ts,
        agent_id=agent_id,
    )
    if sensory is None:
        sensory = SensoryTag(modality=SensoryModality.SOUND)
    meta: dict[str, Any] = {"azimuth": float(azimuth)}
    if metadata:
        meta.update(metadata)
    content = f"sound at azimuth {azimuth:+.2f}"
    _log_percept(source, content, "audio")
    return Percept(
        timestamp=ts,
        source=source,
        content=content,
        salience=salience,
        novelty=novelty,
        context=ctx,
        modality="audio",
        metadata=meta,
        sensory=sensory,
    )
