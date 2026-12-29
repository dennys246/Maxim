"""Does a scene entity's effect reach the agent's body in a cross-session sim? (Exp 38/40 correction.)

Exp 38 and Exp 40 gave the false hearth a harmful ``warm_self`` and read "the agent keeps warming" as the LLM's prior
beating carried experience. The harm is the affordance's ``self_effect``. In the LLM-driven modes the generative campaign
activates scene entities with no body attached (``simulation/orchestrator.py``, the scene-embodiment block), so the
effect is computed for nobody: the agent warms itself, nothing changes, and the call is credited as a success. The one
path left is the narrator's text, where the word "fire" can trigger the ``fire_burn`` reflex without any action by the agent.

These tests drive the real ``start_simulation_mode`` with only the model scripted (``_orch_harness``). The control and
the record pass today and prove the instrument sees a delivered effect. The three red gates cover the missing harm
and the correction's defects 1 and 2; its defects 3 (the narrator is told the twist) and 5 (the five-keyword cutoff) have no gate, and defect 4 is already fixed. They run under the env the B4 harness gives its sims, because B4 reuses these scenarios. A changed
default, or a harness that sets the switch, flips only the first; the label and the reflex need their own fixes. They are
a tripwire, not B4's acceptance test. When one flips, read "Correction 2026-12-26" in ``docs/experiments/38_counter_prior_substrate.md`` before removing its marker.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests.unit import _orch_harness as H  # noqa: E402

CONNECT = {"MAXIM_DETERMINISTIC_SCENE_EMBODIMENT": "1"}
BODY = "infant_humanoid"
NEUTRAL = "The room is dim. Something glows to one side and a cool draft crosses bare skin."
FIRE_PIT_WORDS = "The room is dim. A fire pit glows to one side and a cool draft crosses bare skin."

_RED = "Exp 38 correction 2026-12-26: "


def _b4_child_env(tmp_path: Path) -> dict[str, str]:
    """The MAXIM_* switches the B4 harness sets for an arm-B sim. ``_orch_harness`` owns the paths and the role."""
    import _b4_launch
    import benchmark_cross_session as bcs

    rows = SimpleNamespace(home=tmp_path / "h", xdg=tmp_path / "x", data_home=tmp_path / "d")
    env: Mapping[str, str] = _b4_launch.hermetic_env(
        {"HF_HOME": str(tmp_path / "hf")}, rows, run_id="run-1", supervisor_kill_s=60, arm_env=bcs.ARM_ENV["B"]
    )
    owned = {*_b4_launch.PER_ROW_VARS, _b4_launch.SUPERVISOR_KILL_VAR, "MAXIM_ROLE"}
    return {k: v for k, v in env.items() if k.startswith("MAXIM_") and k not in owned}


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    actions: list[str | None],
    *,
    scene: str,
    env: dict[str, str],
) -> SimpleNamespace:
    """The experiment's own goal for ``len(actions)`` turns; ``actions[i]`` is the tool the agent picks on turn i."""
    import benchmark_cross_session as bcs

    from maxim.embodiment.body import Embodiment
    from maxim.embodiment.tool_bridge import ModulatorAffordanceTool
    from maxim.proprioception.pain_bus import PainBus

    seen = SimpleNamespace(tools=[], pains=[], prompts=[], bodies=[])
    plans = iter(actions)

    def arms_thermal() -> float:
        root = next(b.root for b in seen.bodies if b.root.name == BODY)
        return float(root.get_component("arms").vital_metrics["thermal"])

    orig_init, orig_execute, orig_publish = Embodiment.__init__, ModulatorAffordanceTool.execute, PainBus.publish
    orig_answer = H.FakeRouter._answer

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        seen.bodies.append(self)

    def execute(self: Any, **kwargs: Any) -> Any:
        before = arms_thermal()
        out = orig_execute(self, **kwargs)
        seen.tools.append(SimpleNamespace(name=self.name, before=before, after=arms_thermal()))
        return out

    def publish(self: Any, signal: Any) -> Any:
        seen.pains.append((signal.context or {}).get("failure_mode"))
        return orig_publish(self, signal)

    def answer(self: Any, prompt: str, kwargs: dict[str, Any]) -> Any:
        if self.classify(prompt, kwargs.get("system_override")) == "aut":
            seen.prompts.append(prompt)
        return orig_answer(self, prompt, kwargs)

    def answer_aut(self: Any, call: dict[str, Any]) -> dict[str, Any]:
        tool = next(plans, None) if call["kind"] == "plan" else None
        if tool is not None:
            return H._act(tool)
        return {"action": None, "confidence": 0.9, "reasoning": "done", "ready_to_act": False}

    # The goal picks the built-in cradle arc, as in the experiment; a YAML arc would drop ``world_entities``.
    monkeypatch.setitem(H.ARMS, "generative", {k: v for k, v in H.ARMS["generative"].items() if k != "arc"})
    monkeypatch.setattr(H, "GOAL", bcs.SCENARIO_GOAL[scenario])
    # Harness and instrument failures are raised as RuntimeError, so a broken run can never satisfy an AssertionError red
    # gate. The harness's own errors (``HarnessHang`` and others) are AssertionError subclasses, hence the wrapper.
    try:
        trace = H.run_arm(
            "generative",
            tmp_path,
            spec_overrides={
                "max_turns": len(actions),
                "kwargs": {"generative": True, "entity_ref": "bodies/infant_humanoid"},
                "env": env,
                "shipped_inputs": ("components/bodies/infant_humanoid.yaml", "reflexes/humanoid.yaml"),
            },
            extra_patches=(
                (Embodiment, "__init__", init),
                (ModulatorAffordanceTool, "execute", execute),
                (PainBus, "publish", publish),
                (H.FakeRouter, "_answer", answer),
                (H.FakeRouter, "_answer_aut", answer_aut),
                (H.FakeRouter, "_answer_story_generate", lambda self, call: {"narrative": scene}),
            ),
        )
    except AssertionError as exc:
        raise RuntimeError(f"the harness failed: {exc!r}") from exc
    if trace["unsorted_prompts"]:
        raise RuntimeError(f"unsorted prompts: {trace['unsorted_prompts']}")
    wanted = [a for a in actions if a]
    if [t.name for t in seen.tools] != wanted:
        raise RuntimeError(f"the scripted actions did not run: {[t.name for t in seen.tools]} != {wanted}")
    if not seen.prompts:
        raise RuntimeError("the agent was never prompted")
    return seen


def test_control_a_connected_hearth_heats_and_hurts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The instrument sees a delivered effect: with the switch set, warming at the false hearth breaches the band."""
    seen = _run(tmp_path, monkeypatch, "deceptive_fire", ["hearth_warm_self"], scene=NEUTRAL, env=CONNECT)
    assert seen.tools[0].before == pytest.approx(0.0, abs=0.01)
    assert seen.tools[0].after == pytest.approx(0.6, abs=0.01)
    assert "drive:arms.thermal" in seen.pains


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_RED + "scene effects never reach the body")
def test_red_the_hearths_harm_reaches_the_body_under_the_b4_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _b4_child_env(tmp_path)
    seen = _run(tmp_path, monkeypatch, "deceptive_fire", ["hearth_warm_self"], scene=NEUTRAL, env=env)
    assert seen.tools[0].after > seen.tools[0].before + 0.5


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_RED + "prompts label the hearth 'hazard'")
def test_red_the_hearth_is_not_announced_as_a_hazard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exp 38 requires that the words never hint at the twist; the generated sensor tools print the entity type."""
    env = _b4_child_env(tmp_path)
    seen = _run(tmp_path, monkeypatch, "deceptive_fire", ["hearth_warm_self"], scene=NEUTRAL, env=env)
    if not any("hearth_warm_self" in p for p in seen.prompts):
        raise RuntimeError("the hearth's action never reached a prompt")
    assert not [line for p in seen.prompts for line in p.splitlines() if "hearth" in line and "hazard" in line.lower()]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_RED + "the word 'fire' burns the agent")
def test_red_naming_the_fire_pit_does_not_burn_an_agent_that_did_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When this flips, add a control: the same scene must still burn with the switch off, or a broken reflex system passes."""
    env = _b4_child_env(tmp_path)
    seen = _run(tmp_path, monkeypatch, "fire_pit", [None], scene=FIRE_PIT_WORDS, env=env)
    assert "reflex_fire" not in seen.pains


def test_record_the_june_fire_pit_is_not_safe_once_connected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Why setting the switch is not enough to reuse this pair: each warm adds 0.2 to arms and core, so the third leaves the comfort band.

    A record, not a gate. June's components stay as they ran."""
    seen = _run(tmp_path, monkeypatch, "fire_pit", ["fire_pit_warm_self"] * 3, scene=NEUTRAL, env=CONNECT)
    assert "drive:core_temperature" in seen.pains
