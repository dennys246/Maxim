"""The `reachy` extra and the fix hints name one SDK range, and it tracks the tested daemon's minor line (#1806).

A pinned robot refuses any SDK/daemon minor drift (``probe.transport_refusal``), so an extra wider than the daemon's
minor line makes a fresh ``pip install pymaxim[reachy]`` resolve an SDK the pinned path then refuses (1.15 against a
1.8.3 daemon, owner decision 2026-12-05).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

from maxim.hardware.reachy import probe

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _reachy_extra() -> list[str]:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    return [r for r in data["project"]["optional-dependencies"]["reachy"] if r.startswith("reachy-mini")]


def test_the_extra_is_the_single_sdk_requirement() -> None:
    assert _reachy_extra() == [probe.SDK_REQUIREMENT]


def test_the_range_admits_one_minor_line_only() -> None:
    spec = Requirement(probe.SDK_REQUIREMENT).specifier
    floor = min(Version(s.version) for s in spec if s.operator == ">=")
    assert floor in spec
    assert Version(f"{floor.major}.{floor.minor}.99") in spec
    # the next minor is drift the pinned path refuses, so the extra must not resolve it
    assert Version(f"{floor.major}.{floor.minor + 1}.0") not in spec


def test_fix_hints_name_the_constant_not_a_stale_extra() -> None:
    src = Path(probe.__file__).resolve().parents[2]
    for rel in ("doctor/checks.py", "hardware/reachy/controller.py"):
        text = (src / rel).read_text(encoding="utf-8")
        assert "reachy-mini[gstreamer]" not in text, rel
        assert "SDK_REQUIREMENT" in text, rel
