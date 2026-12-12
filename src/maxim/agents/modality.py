"""Sensory modality types for entity-modulated perception.

Defines the modality system that tags percepts with sensory metadata.
Existing consumers check ``percept.source`` (string) and ignore
``sensory`` — backward compatible. New consumers (DM campaigns,
embodiment, novelty tracking) use ``percept.sensory`` for richer
processing.

Modality surface
================

+----------------+--------------------+------------------------------+--------------------------------------+
| Modality       | Typical submodality| Fields used                  | Producer location                    |
+================+====================+==============================+======================================+
| SIGHT          | "detection",       | spatial_source, intensity,   | agents/perception_agent.py           |
|                | "scene"            | entity_source                | (_on_captured_frame,                 |
|                |                    |                              |  process_captured_frame,             |
|                |                    |                              |  process_observation vision branch)  |
+----------------+--------------------+------------------------------+--------------------------------------+
| NARRATIVE      | "cli", "transcript"| (none required)              | agents/perception_agent.py           |
|                | "observed" (#1928) |                              | (process_observation text branch,    |
|                |                    |                              |  publish_arrival non-addressed),     |
|                |                    |                              | agents/percept_factory.py            |
|                |                    |                              | (make_text_percept,                  |
|                |                    |                              |  make_scene_percept),                |
|                |                    |                              | comms/gateway.py,                    |
|                |                    |                              | comms/conversation.py                |
+----------------+--------------------+------------------------------+--------------------------------------+
| INTEROCEPTION  | "vital", "pain",   | intensity, entity_source     | embodiment/percepts.py               |
|                | "fatigue"          |                              | (EmbodimentPerceptSource),           |
|                |                    |                              | agents/percept_factory.py            |
|                |                    |                              | (make_intero_percept),               |
|                |                    |                              | simulation/conversational_source.py  |
|                |                    |                              | (inject_pain legacy path)            |
+----------------+--------------------+------------------------------+--------------------------------------+
| SOUND          | "speech",          | spatial_source, intensity,   | (stub — future audio pipeline)       |
|                | "ambient"          | entity_source                |                                      |
+----------------+--------------------+------------------------------+--------------------------------------+
| TOUCH          | "pressure", "pain",| spatial_source, intensity    | (stub — future tactile sensors)      |
|                | "texture"          |                              |                                      |
+----------------+--------------------+------------------------------+--------------------------------------+
| SMELL          | "environmental",   | spatial_source, intensity    | (stub — future olfactory)            |
|                | "tracking"         |                              |                                      |
+----------------+--------------------+------------------------------+--------------------------------------+
| ABSTRACT       | "tool_result",     | (none required)              | mesh/peer_channel.py,                |
|                | "system"           |                              | runtime/agent_loop.py                |
+----------------+--------------------+------------------------------+--------------------------------------+

Example::

    from maxim.agents.modality import SensoryModality, SensoryTag

    tag = SensoryTag(
        modality=SensoryModality.SOUND,
        submodality="speech",
        spatial_source="ahead",
        intensity=0.7,
        entity_source="guard_captain",
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from maxim.agents.bus import Percept

# Substrate processing path — coarser than SensoryModality.
# TEXT covers speech, narrative, abstract (anything EC encodes as language).
# VISION covers sight (anything EC encodes as spatial/visual features).
# INTEROCEPTION covers drive + somatosensor patterns (hunger, thermal, pressure)
# encoded numerically by SensorEncoder for substrate-primary AUT mode. Phase 0
# of grounded_language_acquisition.md. Kept separate from "text" so sensor
# embeddings don't collide with linguistic embeddings in EC pattern matching.
#
# NOTE (extero/intero seam): this Literal is the PERCEPT-path vocabulary only.
# Substrate sensor-CHANNEL tags are an open string vocabulary — EC accepts any
# modality string, and the ModalityChannel registry in runtime/substrate_proposal.py
# mints per-channel tags (e.g. "audio" via embodiment.sensory_streams.AUDIO_TAG)
# that deliberately do not route through this Literal. Do not treat this type
# as exhaustive over EC node modalities.
SubstrateModality = Literal["text", "vision", "interoception"]

# SensoryModality → SubstrateModality mapping.  Modalities that don't
# map cleanly (TOUCH, SMELL, INTEROCEPTION) default to TEXT because
# their substrate representation is a text description today.
_SUBSTRATE_MAP: dict[SensoryModality, SubstrateModality] = {}  # populated after class


def substrate_modality(percept: "Percept") -> SubstrateModality:
    """Derive the substrate processing path for a percept.

    Resolution order:
    1. percept.sensory.modality → lookup table
    2. percept.modality literal ("text"/"vision") → direct
    3. Default → "text"
    """
    if percept.sensory is not None and hasattr(percept.sensory, "modality"):
        mapped = _SUBSTRATE_MAP.get(percept.sensory.modality)
        if mapped is not None:
            return mapped
    if percept.modality == "vision":
        return "vision"
    return "text"


class SensoryModality(Enum):
    """What sense channel produced this percept."""

    SIGHT = "sight"  # Visual — detections, scene descriptions
    SOUND = "sound"  # Auditory — speech, ambient, alerts
    TOUCH = "touch"  # Tactile — proprioception, pain, texture
    SMELL = "smell"  # Olfactory — environmental, tracking
    INTEROCEPTION = "intero"  # Internal — hunger, fatigue, emotional state
    NARRATIVE = "narrative"  # Meta — DM scene-setting, exposition (not a real sense)
    ABSTRACT = "abstract"  # Non-sensory — tool results, system messages


# Populate _SUBSTRATE_MAP now that SensoryModality is defined.
_SUBSTRATE_MAP.update(
    {
        SensoryModality.SIGHT: "vision",
        SensoryModality.SOUND: "text",  # speech → language
        SensoryModality.TOUCH: "text",  # described as text today
        SensoryModality.SMELL: "text",  # described as text today
        SensoryModality.INTEROCEPTION: "text",
        SensoryModality.NARRATIVE: "text",
        SensoryModality.ABSTRACT: "text",
    }
)


@dataclass(frozen=True)
class SensoryTag:
    """Rich sensory metadata attached to a Percept.

    Attributes:
        modality: Which sense channel produced this percept.
        submodality: Finer distinction within a modality (e.g., "speech"
            vs "ambient" for SOUND, "pain" vs "pressure" for TOUCH).
        spatial_source: Where the stimulus came from relative to the
            perceiver ("behind", "left", "overhead", "ahead").
        intensity: Raw signal strength before entity modulation (0-1).
        entity_source: SEM entity name that produced this percept
            (e.g., "guard_captain", "longsword"). Empty if no entity.
        perceived_intensity: Signal strength after entity sensor
            filtering. Set by SensoryGate. None if unmodulated.
        modulated_by: Which entity sensor filtered this percept
            (e.g., "derek.perception.sight_acuity"). Empty if unmodulated.
    """

    modality: SensoryModality
    submodality: str = ""
    spatial_source: str = ""
    intensity: float = 0.5
    entity_source: str = ""
    # Set by SensoryGate (entity modulation):
    perceived_intensity: float | None = None
    modulated_by: str = ""

    def to_dict(self) -> dict:
        """Serialize for JSON persistence."""
        return {
            "modality": self.modality.value,
            "submodality": self.submodality,
            "spatial_source": self.spatial_source,
            "intensity": self.intensity,
            "entity_source": self.entity_source,
            "perceived_intensity": self.perceived_intensity,
            "modulated_by": self.modulated_by,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SensoryTag:
        """Deserialize from dict."""
        return cls(
            modality=SensoryModality(data["modality"]),
            submodality=data.get("submodality", ""),
            spatial_source=data.get("spatial_source", ""),
            intensity=data.get("intensity", 0.5),
            entity_source=data.get("entity_source", ""),
            perceived_intensity=data.get("perceived_intensity"),
            modulated_by=data.get("modulated_by", ""),
        )
