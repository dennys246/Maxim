"""The turn policy (``src/maxim/turn/``, B2 #1352) loads no bio module and none of the AUT's scaffolding.

``utils/audit.py::LAYER_RULES["turn"]`` denies ``turn/``'s OWN imports (any scope) of the canonical bio list,
``maxim.runtime`` and ``maxim.agents``. This is the transitive half: each leaf imported alone in a fresh interpreter
loads nothing under ``BIO_LAYERS``, ``maxim.runtime`` or ``maxim.agents``, whatever its dependencies pull in. The leaf
list is read from the package directory, so a new leaf is checked the day it lands; the denied list is derived from
``BIO_LAYERS``, so this check and the static rule cannot drift.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from maxim.utils.audit import BIO_LAYERS

REPO = Path(__file__).resolve().parents[2]
TURN = REPO / "src" / "maxim" / "turn"
DENIED = tuple(f"maxim.{entry}" for entry in (*BIO_LAYERS, "runtime", "agents"))
LEAVES = sorted(f"maxim.turn.{p.stem}" for p in TURN.glob("*.py") if p.stem != "__init__")


def test_the_leaf_list_is_not_empty() -> None:
    """A glob that found nothing would make every check below pass vacuously."""
    assert "maxim.turn.planning" in LEAVES and len(LEAVES) >= 10, LEAVES


@pytest.mark.parametrize("leaf", ["maxim.turn", *LEAVES])
def test_importing_a_turn_leaf_loads_no_bio_runtime_or_agents_module(leaf: str) -> None:
    """A fresh interpreter (this process has the whole loop loaded), on this checkout's ``src``."""
    code = (
        f"import json, sys; import {leaf}; "
        f"print(json.dumps(sorted(m for m in sys.modules if any(m == d or m.startswith(d + '.') for d in {DENIED!r}))))"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [], f"{leaf} loads denied modules"


def test_the_package_init_imports_nothing() -> None:
    """``turn/__init__`` stays light, so importing one leaf loads only that leaf's own closure."""
    code = "import json, sys; import maxim.turn; print(json.dumps(sorted(m for m in sys.modules if m.startswith('maxim.turn.'))))"
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == []
