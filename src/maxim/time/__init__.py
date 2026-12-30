"""Time module - SCN (Suprachiasmatic Nucleus) temporal indexing.

Provides temporal rhythm indexing and querying for memories (``maxim.time.scn``,
``maxim.time.temporal_signature``), a Kuramoto coupled oscillator network for temporal rhythm learning
(``maxim.time.oscillator``), and the clock and perceived-time ports (``maxim.time.agent_time``).

The package namespace is lazy (PEP 562, B2 #1352; owner decision D7, 2026-12-23), like ``runtime`` and ``agents``:
importing a leaf such as ``maxim.time.agent_time`` does not load the SCN, the oscillator or the temporal signature.
Each name in ``_LAZY`` loads its leaf module on first access and is cached in the module globals, so
``from maxim.time import SCN`` keeps working (``docs/time.md`` teaches it).

``_LAZY`` is also read statically by the architecture audit (``utils/audit.py::_lazy_table``): it must stay a
module-level dict literal of name -> dotted leaf module, so ``from maxim.time import SCN`` in a layer that denies
``time.scn`` is judged as an import of ``maxim.time.scn`` and flagged.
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
