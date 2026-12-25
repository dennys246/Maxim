"""#2040: the ``llm-anthropic`` extra stays below the httpx2 SDK until ``utils/http.py`` can build an httpx2 client.

``anthropic`` 1.0 moved to ``httpx2`` and refuses the ``httpx`` client the Anthropic backend hands it (the address
check and the cancel-aware deadline transport, #1902), so no Claude client is built at all: 1.3.6's uncapped extra
resolved 2.25.0 on a fresh install. Bisected in a clean venv: 0.125.0 works, 1.0.0 does not. Lift the cap only with
the httpx2 port (#2040), and remove this test with it.
"""

from __future__ import annotations

import importlib.metadata
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def _declared_spec():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    (spec,) = [Requirement(r).specifier for r in extras["llm-anthropic"] if Requirement(r).name == "anthropic"]
    return spec


def test_the_anthropic_extra_stays_below_the_httpx2_sdk() -> None:
    spec = _declared_spec()
    assert spec.contains("0.125.0") and not spec.contains("1.0.0"), spec


def test_an_installed_anthropic_is_inside_the_declared_range() -> None:
    """A lane that installs the SDK tests the range users get, not a newer one the extra refuses."""
    try:
        installed = importlib.metadata.version("anthropic")
    except importlib.metadata.PackageNotFoundError:
        return  # nothing installed: the declared range is the whole guard
    spec = _declared_spec()
    assert spec.contains(installed), f"anthropic {installed} is outside the declared {spec}"
