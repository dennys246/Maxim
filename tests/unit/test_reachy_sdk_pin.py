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

_REPO = Path(__file__).resolve().parents[2]
_PYPROJECT = _REPO / "pyproject.toml"
_SDK_NAMES = {"reachy-mini", "reachy_mini", "reachy.mini"}
# Living docs a user follows to install the SDK by hand; they must name the same range.
_INSTALL_DOCS = (
    "docs/embodiment/reachy_mini/README.md",
    "docs/embodiment/reachy_mini/engineering.md",
    "docs/embodiment/reachy_mini/getting_started.md",
)


def _reachy_extra() -> list[str]:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    return [r for r in data["project"]["optional-dependencies"]["reachy"] if Requirement(r).name in _SDK_NAMES]


def test_the_extra_is_the_single_sdk_requirement() -> None:
    assert _reachy_extra() == [probe.SDK_REQUIREMENT]


def test_the_range_admits_one_minor_line_only() -> None:
    spec = Requirement(probe.SDK_REQUIREMENT).specifier
    floors = [Version(s.version) for s in spec if s.operator == ">="]
    assert floors, f"{probe.SDK_REQUIREMENT!r} needs an explicit >= floor"
    floor = min(floors)
    assert floor in spec
    assert Version(f"{floor.major}.{floor.minor}.99") in spec
    # the next minor is drift the pinned path refuses, so the extra must not resolve it
    assert Version(f"{floor.major}.{floor.minor + 1}.0") not in spec


def test_fix_hints_name_the_constant_not_a_stale_extra() -> None:
    src = Path(probe.__file__).resolve().parents[2]
    for rel in ("doctor/checks.py", "hardware/reachy/controller.py"):
        text = (src / rel).read_text(encoding="utf-8")
        assert "reachy-mini[gstreamer]" not in text, rel
        # a literal range in a hint is the drift this pins; hints interpolate the constant instead
        assert "reachy-mini>=" not in text, rel
        assert "{SDK_REQUIREMENT}" in text or "{reachy_probe.SDK_REQUIREMENT}" in text, rel


def test_install_docs_name_the_pinned_range() -> None:
    upper = next(s.version for s in Requirement(probe.SDK_REQUIREMENT).specifier if s.operator == "<")
    for rel in _INSTALL_DOCS:
        text = (_REPO / rel).read_text(encoding="utf-8")
        assert "1.8.3,<2.0" not in text, rel
        assert f"<{upper}`" in text, rel


def test_sdk_minor_line_is_the_floor() -> None:
    assert probe.sdk_minor_line() == (1, 8)


def test_a_drift_hint_names_the_extra_only_for_another_daemon_line() -> None:
    from types import SimpleNamespace

    from maxim.doctor.checks import _outside_extra_note

    assert _outside_extra_note(SimpleNamespace(daemon_version=probe.sdk_minor_line())) == ""
    assert _outside_extra_note(SimpleNamespace(daemon_version=None)) == ""
    note = _outside_extra_note(SimpleNamespace(daemon_version=(1, 15)))
    assert probe.SDK_REQUIREMENT in note and "downgrades" in note


def test_the_no_sdk_row_hints_the_daemon_version_and_the_extra() -> None:
    from types import SimpleNamespace

    from maxim.doctor.checks import _grade_daemon

    def row(version: str, mm: tuple[int, int]) -> str:
        outcome = SimpleNamespace(
            era="sdk_missing", version=version, daemon_version=mm, sdk_version=None, state="running"
        )
        return _grade_daemon("robot", "robot.local", outcome, None).fix

    assert row("1.8.3", (1, 8)) == 'pip install "reachy_mini==1.8.3" (in the interpreter you run Maxim from)'
    newer = row("1.15.1", (1, 15))
    assert newer.startswith('pip install "reachy_mini==1.15.1"') and "downgrades" in newer
