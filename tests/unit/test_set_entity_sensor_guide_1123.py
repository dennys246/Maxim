"""#1123: the narrator's ``set_entity_sensor`` guide must describe the body it writes, and a call must say what it sets.

The guide was a module constant that offered ``health, stamina, hunger, visibility`` with a ``Target value 0.0-1.0``.
``health`` is ``derived`` on every humanoid and creature body (it cannot be set, so the hint steered the narrator
to a failing call), a body's sensors are not that list (``host_machine`` has no stamina; ``minecraft_player``'s
health is writable, range [0, 40]), and a write is clamped to the sensor's declared range, not to [0, 1]. The tool's
schema also defaulted ``value`` to 1.0 and ``sensor`` to ``health``, so a call that named neither value nor delta
set the sensor to 1.0 and reported success, and a call that named no sensor wrote health.

Every test reads the guide the way the narrator's prompt does (``loop_state.tool_description_overlay`` →
``loop_request._describe_tools_for_prompt``), from a real ``SimToolRegistry`` holding the real tool on a real body.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from maxim.embodiment.body import Embodiment
from maxim.embodiment.component_registry import ComponentRegistry
from maxim.runtime.loop_request import _describe_tools_for_prompt
from maxim.runtime.loop_state import tool_description_overlay
from maxim.simulation.tools import DamageComponentTool, SetEntitySensorTool, SimToolRegistry
from maxim.tools.base import ToolErrorKind


@pytest.fixture(autouse=True)
def _frozen_body_clock(monkeypatch):
    """Freeze the clock ``Embodiment.evaluate_failures`` drifts vitals by (as test_set_entity_sensor_value_874)."""
    import types

    import maxim.embodiment.body as body_module

    monkeypatch.setattr(body_module, "time", types.SimpleNamespace(time=lambda: 1_000_000.0))


_MISSING = object()  # a call that leaves the parameter out


class _Bus:
    def publish(self, signal) -> None:
        pass


def _tool(body: str) -> tuple[object, SetEntitySensorTool]:
    """The real tool on a real body, as a run holds it: failures evaluated once, so a derived ``health`` is present."""
    root = ComponentRegistry().instantiate(body)
    embodiment = Embodiment(root, pain_bus=_Bus())
    embodiment.evaluate_failures()
    return root, SetEntitySensorTool(embodiment=embodiment, entity_map=None)


def _guide(body: str, tool_name: str = "set_entity_sensor") -> str:
    """The narrator prompt's ``tool_name`` entry, as text, for a run whose AUT has ``body``."""
    root, sensor_tool = _tool(body)
    registry = SimToolRegistry()
    registry.register(sensor_tool)
    registry.register(DamageComponentTool(embodiment=sensor_tool._embodiment, entity_map=None))
    executor = SimpleNamespace(registry=registry)
    described = _describe_tools_for_prompt([tool_name], executor, overlay=tool_description_overlay(executor))
    return json.dumps(described[tool_name])


@pytest.mark.parametrize("body", ["bodies/base_humanoid", "bodies/infant_humanoid", "creatures/dragon"])
@pytest.mark.xfail(strict=True, reason="#1123 health-hint: the guide is a constant that offers health")
def test_the_guide_offers_no_health_on_a_body_whose_health_is_derived_1123(body):
    root, _ = _tool(body)
    assert root.metadata.get("health") == "derived"  # the premise: these bodies cannot have health set
    guide = _guide(body)
    assert not re.search(r"\bhealth\b", guide), guide
    assert "stamina" in guide or "aggression" in guide, guide  # it names what the body CAN set


@pytest.mark.xfail(strict=True, reason="#1123 range-text: the guide states a fixed 0.0-1.0 range")
def test_the_guide_states_each_sensors_own_range_not_a_unit_range_1123():
    infant = _guide("bodies/infant_humanoid")
    assert "0.0-1.0" not in infant, infant
    assert "arms.thermal [-1, 1]" in infant, infant  # a signed sensor
    assert "hunger [0, 1]" in infant, infant
    minecraft = _guide("bodies/minecraft_player")
    assert "health [0, 40]" in minecraft, minecraft  # writable here, and not on a unit scale
    assert "stamina" not in minecraft, minecraft  # a sensor this body does not have is not offered
    _, tool = _tool("bodies/infant_humanoid")
    registry = SimToolRegistry()
    registry.register(tool)
    entry = registry.tool_descriptions()["set_entity_sensor"]
    with pytest.raises(TypeError):  # read-only all the way down, as NARRATOR_TOOL_DESCRIPTIONS (#1260)
        entry["params"]["sensor"] = "health"  # type: ignore[index]


@pytest.mark.xfail(strict=True, reason="#1123 value-default: value defaults to 1.0")
def test_a_call_with_neither_value_nor_delta_fails_and_writes_nothing_1123():
    root, tool = _tool("bodies/base_humanoid")
    root.vital_metrics["stamina"] = 0.4
    out = tool.run(sensor="stamina", source="rest")  # run(): the executor's path, schema validation first
    assert out.success is False, out
    assert "value" in out.error and "delta" in out.error, out.error
    assert out.error_kind is ToolErrorKind.INVALID_INPUT, out
    assert root.vital_metrics["stamina"] == pytest.approx(0.4)


@pytest.mark.xfail(strict=True, reason="#1123 value-default: sensor defaults to health")
def test_a_call_that_names_no_sensor_fails_and_writes_nothing_1123():
    root, tool = _tool("bodies/minecraft_player")  # health is writable here, so a 'health' default would land
    before = dict(root.vital_metrics)
    out = tool.run(value=1.0, source="potion")  # run(): the executor's path, schema validation first
    assert out.success is False, out
    assert "food" in out.error, out.error  # it names the sensors this body has
    assert out.error_kind is ToolErrorKind.INVALID_INPUT, out
    assert root.vital_metrics == before


@pytest.mark.xfail(strict=True, reason="#1123 health-hint/range-text: the constant offers health and 0.0-1.0")
def test_the_static_entry_offers_no_health_and_no_unit_range_1123():
    """No set_entity_sensor tool registered (no embodiment): the overlay is the constant, which must not lie either."""
    executor = SimpleNamespace(registry=SimToolRegistry())
    entry = json.dumps(dict(tool_description_overlay(executor)["set_entity_sensor"]["params"]))
    assert not re.search(r"\bhealth\b", entry), entry
    assert "0.0-1.0" not in entry, entry


@pytest.mark.xfail(strict=True, reason="#1123 (same pattern): the damage guide names fixed parts")
def test_the_damage_guide_names_the_parts_this_body_has_1123():
    """The same fixed-list pattern on damage_component: it offered head/torso/wing/leg to every body."""
    machine = _guide("bodies/host_machine", "damage_component")
    assert "chassis" in machine and "processor" in machine, machine
    assert not re.search(r"\btorso\b", machine), machine  # host_machine has no torso
    infant = _guide("bodies/infant_humanoid", "damage_component")
    assert "torso" in infant and not re.search(r"\bwing\b", infant), infant


@pytest.mark.xfail(strict=True, reason="#1123 (same pattern): a partless body is shown a wing example")
def test_a_body_with_no_damageable_part_is_told_the_tool_is_not_available_1123():
    guide = _guide("bodies/minecraft_player", "damage_component")
    assert "NOT AVAILABLE" in guide and not re.search(r"\bwing\b", guide), guide


def _damage_without_a_part(component: object) -> None:
    root, sensor_tool = _tool("bodies/infant_humanoid")
    tool = DamageComponentTool(embodiment=sensor_tool._embodiment, entity_map=None)
    before = {name: dict(mod.vital_metrics) for name, mod in root.modulators.items()}
    params = {"amount": 0.3, "source": "club"} | ({} if component is _MISSING else {"component": component})
    out = tool.run(**params)  # run(): the executor's path, schema validation first
    assert out.success is False, out
    assert "torso" in out.error, out.error  # the error lists the parts that can take damage
    assert out.error_kind is ToolErrorKind.INVALID_INPUT, out
    assert {name: dict(mod.vital_metrics) for name, mod in root.modulators.items()} == before


@pytest.mark.xfail(strict=True, reason="#1123 (owner 2026-12-18): component defaults to torso")
@pytest.mark.parametrize("component", [_MISSING, ["torso"]], ids=["missing", "a_list"])
def test_a_damage_call_that_names_no_part_fails_and_damages_nothing_1123(component):
    """Owner decision 2026-12-18: component is required, as set_entity_sensor's sensor. Left out, it used to hit
    the torso; a non-string one raised out of the part lookup as a bare error."""
    _damage_without_a_part(component)


@pytest.mark.parametrize("component", ["", None, 5], ids=["empty", "none", "an_int"])
def test_a_damage_call_with_a_blank_or_non_string_part_fails_and_damages_nothing_1123(component):
    _damage_without_a_part(component)


@pytest.mark.xfail(strict=True, reason="#1123 (same pattern): bad-input refusals carry no error kind")
def test_every_bad_input_refusal_is_invalid_input_1123():
    """One pain type for one class of narrator error: an unknown sensor, a derived health, a non-number."""
    _, tool = _tool("bodies/base_humanoid")
    for params in (
        {"sensor": "hungr", "value": 0.0},
        {"sensor": "health", "value": 1.0},
        {"sensor": "stamina", "value": "lots"},
        {"sensor": "stamina", "delta": float("nan")},
        {"sensor": "stamina", "delta": True},
        {"sensor": "stamina", "value": True},
        {"sensor": "stamina", "value": float("inf")},
        {"sensor": "stamina", "delta": "x"},
        {"sensor": "hungr", "delta": 0.1},
    ):
        out = tool.run(**params)
        assert out.success is False and out.error_kind is ToolErrorKind.INVALID_INPUT, (params, out)
    damage = DamageComponentTool(embodiment=tool._embodiment, entity_map=None)
    for amount in (-0.5, 2.0, "heavy"):
        out = damage.run(component="torso", amount=amount)
        assert out.success is False and out.error_kind is ToolErrorKind.INVALID_INPUT, (amount, out)


@pytest.mark.xfail(strict=True, reason="#1123 (same pattern): the error ends in a dangling list")
def test_a_body_with_no_settable_sensor_says_so_1123():
    from maxim.simulation.tools import _missing_sensor_error

    empty = SimpleNamespace(name="husk", vital_metrics={}, modulators={}, metadata={})
    assert _missing_sensor_error(empty, "stamina").endswith("it has no sensor that can be set")


@pytest.mark.xfail(strict=True, reason="#1123 (found in review): float(True) is 1.0")
def test_a_boolean_damage_amount_is_refused_not_read_as_one_1123():
    """``_unit_interval_arg`` read a JSON ``true`` as 1.0: full damage."""
    root, sensor_tool = _tool("bodies/infant_humanoid")
    before = dict(root.modulators["torso"].vital_metrics)
    out = DamageComponentTool(embodiment=sensor_tool._embodiment, entity_map=None).run(component="torso", amount=True)
    assert out.success is False and "amount" in out.error, out
    assert root.modulators["torso"].vital_metrics == before


@pytest.mark.xfail(strict=True, reason="#1123 (found in review): float(True) is 1.0")
def test_a_boolean_pain_intensity_is_refused_not_read_as_one_1123():
    """``_unit_interval_arg`` read a JSON ``true`` as 1.0: full-intensity pain."""
    from maxim.simulation.tools import InjectPainTool

    sent = []
    bridge = SimpleNamespace(inject_pain=lambda **kw: sent.append(kw) or True)
    out = InjectPainTool(bridge).run(intensity=True)
    assert out.success is False and "intensity" in out.error, out
    assert sent == []
