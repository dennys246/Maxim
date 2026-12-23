"""Time module - SCN (Suprachiasmatic Nucleus) temporal indexing.

Provides temporal rhythm indexing and querying for memories,
plus a Kuramoto coupled oscillator network for temporal rhythm learning.

The package namespace is lazy (PEP 562, B2 #1352), like ``runtime`` and ``agents``: importing a leaf such as
``maxim.time.calendar`` no longer loads the SCN, the oscillator and the temporal signature. Each name below loads its
module on first access, so ``from maxim.time import SCN`` keeps working.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from maxim.time.oscillator import OscillatorConfig, OscillatorNetwork
    from maxim.time.scn import SCN
    from maxim.time.temporal_signature import TemporalSignature, circular_distance

_LAZY: dict[str, str] = {
    "SCN": "maxim.time.scn",
    "TemporalSignature": "maxim.time.temporal_signature",
    "circular_distance": "maxim.time.temporal_signature",
    "OscillatorNetwork": "maxim.time.oscillator",
    "OscillatorConfig": "maxim.time.oscillator",
}

__all__ = [
    "SCN",
    "TemporalSignature",
    "circular_distance",
    "OscillatorNetwork",
    "OscillatorConfig",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
