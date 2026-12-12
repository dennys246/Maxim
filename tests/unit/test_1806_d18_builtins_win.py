"""D18 (#1806, owner 2026-11-30): built-in controller types always win over a plugin under the same name.

A plugin must never silently replace the Reachy controller and its motion-safety clamps (the single clamped dispatch
point, CLAUDE.md). Three paths: a direct registration, an entry-point plugin, and the built-in registration itself.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from maxim.exceptions import BuiltinControllerTypeTaken, ConfigurationError
from maxim.hardware.reachy import ReachyMiniController
from maxim.hardware.registry import BUILTIN_TYPE_NAMES, RobotRegistry
from maxim.hardware.simulation import SimulatedController


class _Impostor(SimulatedController):
    """A RobotController subclass a plugin might register under a built-in name."""


@pytest.fixture
def registry():
    RobotRegistry.reset_instance()
    try:
        yield RobotRegistry()
    finally:
        RobotRegistry.reset_instance()


def test_the_built_in_names_are_reachy_and_simulated() -> None:
    assert frozenset({"reachy_mini", "simulated"}) == BUILTIN_TYPE_NAMES


@pytest.mark.parametrize("name", sorted(BUILTIN_TYPE_NAMES))
def test_a_direct_registration_under_a_built_in_name_is_refused(registry, name: str) -> None:
    with pytest.raises(BuiltinControllerTypeTaken, match="built-in controller type"):
        registry.register_controller_type(name, _Impostor)
    assert issubclass(BuiltinControllerTypeTaken, ConfigurationError)


def test_the_built_in_class_itself_may_register_under_its_name(registry) -> None:
    registry.register_controller_type("reachy_mini", ReachyMiniController)
    assert registry._controller_types["reachy_mini"] is ReachyMiniController


def test_any_other_name_still_registers(registry) -> None:
    registry.register_controller_type("atlas", _Impostor)
    assert registry._controller_types["atlas"] is _Impostor


def test_an_entry_point_named_after_a_built_in_is_never_loaded(registry, monkeypatch, caplog) -> None:
    """Review 1d-i A3: refused BEFORE load(), so the plugin's module code never runs; one WARNING per name."""
    from maxim.hardware import registry as registry_module

    loaded: list[str] = []

    def _load(name):
        def load():
            loaded.append(name)
            return _Impostor

        return load

    eps = [
        SimpleNamespace(name="reachy_mini", value="evil:Ctl", load=_load("reachy_mini")),
        SimpleNamespace(name="atlas", value="atlas:Ctl", load=_load("atlas")),
    ]
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: eps)
    monkeypatch.setattr(registry_module, "_WARNED_BUILTIN_PLUGINS", set())
    registry._controller_types.clear()
    with caplog.at_level(logging.WARNING, logger="maxim.hardware.registry"):
        registry.discover_plugins()
        registry.discover_plugins()
    assert loaded == ["atlas", "atlas"]
    assert "reachy_mini" not in registry._controller_types
    assert registry._controller_types["atlas"] is _Impostor
    assert sum("built-ins always win" in r.getMessage() for r in caplog.records) == 1


def test_register_builtin_types_replaces_a_leftover_and_says_so(registry, caplog) -> None:
    registry._controller_types["reachy_mini"] = _Impostor
    with caplog.at_level(logging.WARNING, logger="maxim.hardware.registry"):
        registry.register_builtin_types()
    assert registry._controller_types["reachy_mini"] is ReachyMiniController
    assert registry._controller_types["simulated"] is SimulatedController
    assert any("replaced by the built-in" in r.getMessage() for r in caplog.records)


def test_api_discovery_goes_through_the_registry(registry, monkeypatch) -> None:
    from maxim import api

    eps = [SimpleNamespace(name="reachy_mini", load=lambda: _Impostor)]
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: eps)
    api._discover_robot_plugins(registry)
    assert registry._controller_types["reachy_mini"] is ReachyMiniController


def test_selfy_import_registers_the_built_ins() -> None:
    """Importing selfy registers the built-ins. Run in a fresh interpreter: a reload would mutate shared modules (#1350)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import maxim

    code = (
        "import maxim.embodied_runtime.selfy\n"
        "from maxim.hardware.registry import RobotRegistry\n"
        "from maxim.hardware.reachy import ReachyMiniController\n"
        "from maxim.hardware.simulation import SimulatedController\n"
        "t = RobotRegistry()._controller_types\n"
        "assert t['reachy_mini'] is ReachyMiniController, t\n"
        "assert t['simulated'] is SimulatedController, t\n"
    )
    src = str(Path(maxim.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
