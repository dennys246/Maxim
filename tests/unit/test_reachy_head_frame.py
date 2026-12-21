"""Regression guard for the Reachy head-frame invariant (CLAUDE.md, 2026-07-16).

THE BUG THIS PINS: the Reachy head pose is in the WORLD frame and sits ABOVE
``body_yaw`` in the kinematic chain. ``goto_target(head=None, body_yaw=X)`` does
NOT leave the head alone — the daemon re-solves IK against the RETAINED world
head target, COUNTER-ROTATING the head while the body turns under it. **The
camera and microphone array are IN the head**, so a body-only turn barely moves
them (measured: 0.32 rad of sensor rotation for a 0.9 rad body command).

Reading a nearly-stationary sensor while believing it moved is indistinguishable
from a broken sensor: it cost a full session and six falsified hypotheses, and
produced a "the DoA is a tracking estimator" finding that had to be retracted.

Pollen's prescription (AGENTS.md, verbatim): "to make the head follow the body,
ship a `head` matrix in the same call with the body delta added to the head yaw."

These tests are the REAL regression guard — the invariant previously cited
``scripts/`` (a research script nothing imports, plus a diagnostic that needs a
robot on the LAN and can never run in CI), which is not a guard under CLAUDE.md
Principle 5. Everything here runs offline against a fake SDK object.
"""

from __future__ import annotations

import math

import pytest

from maxim.hardware.controller import MotionTarget
from maxim.hardware.reachy.controller import ReachyMiniController
from tests.unit._reachy_fakes import install_sdk_utils, prepare_controller, serve_state_from_ws_fake


@pytest.fixture(autouse=True)
def _serve_the_fresh_readback(monkeypatch):
    """The controller reads its reference from the daemon's REST state (#1499 R1); serve it from this file's fake."""
    serve_state_from_ws_fake(monkeypatch)


@pytest.fixture(autouse=True)
def _stub_reachy_sdk(monkeypatch):
    """Supply the SDK modules the motion path imports WITHOUT the optional `reachy` extra.

    A guard that passes only where an optional dep happens to be installed is no guard (CLAUDE.md Principle 5): the
    first version of this file was green on a laptop with the `reachy` extra and RED in CI, where the SDK import
    raised and `goto_target` returned False. The controller has composed its own poses since #1499 PR 1
    (`motion_path.rot_xyz`, pinned to the SDK's `create_head_pose` in `test_reachy_sdk_contract_1499.py`); what it
    still imports is the SDK's interpolation, supplied here from the shared pinned copy (#2000).
    """
    install_sdk_utils(monkeypatch)


def _yaw_of(pose_matrix) -> float:
    """World yaw from a 4x4 head pose matrix (same extraction the SDK/controller use)."""
    return math.atan2(pose_matrix[1][0], pose_matrix[0][0])


class _FakeMini:
    """Records goto_target kwargs and reaches the commanded pose (the controller re-reads it, #1499).

    Reports a body yaw via the SDK's joint[0] convention. Setting ``_head_world_yaw``
    places the head at that world yaw (no roll or pitch).
    """

    def __init__(self, body_yaw: float = 0.0, head_world_yaw: float = 0.0) -> None:
        self._body_yaw = body_yaw
        self._head_world_yaw = head_world_yaw
        self.calls: list[dict] = []

    @property
    def _head_world_yaw(self) -> float:
        return math.atan2(self._head[1][0], self._head[0][0])

    @_head_world_yaw.setter
    def _head_world_yaw(self, yaw: float) -> None:
        c, s = math.cos(yaw), math.sin(yaw)
        self._head = [[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    def get_current_head_pose(self):
        return [list(row) for row in self._head]

    def get_current_joint_positions(self):
        # [body_yaw, *stewart_legs] — the SDK's own fk() reads index 0 as body_yaw.
        return [self._body_yaw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0]

    def set_automatic_body_yaw(self, enabled):  # the controller re-asserts it before each move (#1499 PR 3)
        pass

    def goto_target(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("head") is not None:
            self._head = [list(map(float, row)) for row in kwargs["head"]]
        if kwargs.get("body_yaw") is not None:
            self._body_yaw = float(kwargs["body_yaw"])


@pytest.fixture
def controller() -> tuple[ReachyMiniController, _FakeMini]:
    import threading

    ctl = ReachyMiniController.__new__(ReachyMiniController)
    fake = _FakeMini()
    ctl._mini = fake
    ctl._media_released_by_connect = False  # __init__'s default (#1704): __new__ skips it
    ctl._motion_lock = threading.RLock()  # normally set by __init__ (2026-08-07 safety fold)
    ctl._last_commanded = {}  # normally set by __init__ (F1 retained-axes fix, 2026-08-08)
    ctl._automatic_body_yaw = False
    ctl._divergence_last_warn = 0.0
    ctl.is_connected = lambda: True  # type: ignore[method-assign]
    ctl._update_state = lambda **kw: None  # type: ignore[method-assign]
    prepare_controller(ctl)
    return ctl, fake


def test_body_yaw_alone_still_ships_a_head_matrix(controller):
    """THE invariant: a body-only command must NOT pass head=None."""
    ctl, fake = controller
    assert ctl.goto_target(MotionTarget(body_yaw=0.9))
    (call,) = fake.calls
    assert call["head"] is not None, (
        "head=None with body_yaw set => the daemon counter-rotates the head and the "
        "head-mounted camera/mics do not turn. This is the bug that faked a sensor "
        "pathology for a full session. See CLAUDE.md's Reachy head-frame invariant."
    )


def test_body_yaw_alone_makes_the_head_ride_along(controller):
    """The head's WORLD yaw must track the commanded body yaw (delta added)."""
    ctl, fake = controller
    ctl.goto_target(MotionTarget(body_yaw=0.9))
    (call,) = fake.calls
    assert _yaw_of(call["head"]) == pytest.approx(0.9, abs=1e-6), (
        "the head must end up at world yaw == body yaw (relative angle preserved), "
        "so the sensors rotate exactly as commanded"
    )


def test_head_yaw_is_body_relative_and_composed_onto_body(controller):
    """head_yaw means 'relative to the body'; the world pose adds the body yaw."""
    ctl, fake = controller
    ctl.goto_target(MotionTarget(head_yaw=0.1, body_yaw=0.5))
    (call,) = fake.calls
    assert _yaw_of(call["head"]) == pytest.approx(0.6, abs=1e-6), (
        "head_yaw=0.1 with body_yaw=0.5 must be world 0.6 — composing it as a bare "
        "world 0.1 pins the head while the body turns underneath"
    )


def test_head_only_command_preserves_current_body_yaw(controller):
    """A head-only command must compose against the body's ACTUAL angle, not 0."""
    ctl, fake = controller
    fake._body_yaw = 0.4  # body is already turned
    ctl.goto_target(MotionTarget(head_yaw=0.1))
    (call,) = fake.calls
    assert _yaw_of(call["head"]) == pytest.approx(0.5, abs=1e-6), (
        "assuming body_yaw=0 is the same frame mistake one layer down"
    )


def test_method_default_maps_to_a_valid_sdk_enum(controller):
    """MotionTarget's default method ('minimum_jerk') must reach the SDK as a valid enum.

    The SDK's InterpolationTechnique accepts only {linear, minjerk, ease_in_out,
    cartoon} and REJECTS 'minimum_jerk' with a pydantic error — so passing it
    through crashed every controller-driven motion on SDK >= 1.5 until 2026-07-17.
    """
    ctl, fake = controller
    ctl.goto_target(MotionTarget(body_yaw=0.3))  # default method
    (call,) = fake.calls
    assert call["method"] in {"linear", "minjerk", "ease_in_out", "cartoon"}, (
        f"method {call['method']!r} is not a valid SDK InterpolationTechnique value — "
        "the daemon rejects it and the motion never happens"
    )


def test_default_motiontarget_method_is_what_we_map_from(controller):
    """Pin the default so a rename of MotionTarget.method can't silently break the map."""
    assert MotionTarget(body_yaw=0.0).method == "minimum_jerk"
    assert ReachyMiniController._sdk_method("minimum_jerk") == "minjerk"


def test_get_current_pose_exposes_body_yaw(controller):
    """body_yaw must be readable — the head-frame conversion depends on it."""
    ctl, fake = controller
    fake._body_yaw = 0.33
    assert ctl.get_current_pose().get("body_yaw") == pytest.approx(0.33), (
        "without body_yaw, 'head rides along' silently assumes the body sits at 0"
    )


def test_no_test_module_fakes_create_head_pose():
    """#2000: no shipped path calls the SDK's `create_head_pose`, so no test fakes it.

    Five files once carried a nested copy each, none checked against the SDK, two dropping translation. A test that
    needs one has found a new caller: its fake belongs in `_reachy_fakes.py` with a pin in the contract module.
    (A MagicMock `reachy_mini.utils` that never serves a pose, as the hardware-id and script tests use, is not flagged.)
    """
    import ast
    from pathlib import Path

    name = "create_" + "head_pose"  # split, so this file is scanned too without flagging its own needle
    tests_root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in sorted(tests_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if name not in text or path == tests_root / "unit" / "_reachy_fakes.py":  # the one home a pinned fake may take
            continue
        rel = path.relative_to(tests_root)
        for node in ast.walk(ast.parse(text, filename=str(path))):
            line = getattr(node, "lineno", "?")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                offenders.append(f"{rel}:{line} defines {name}")
            elif isinstance(node, ast.Attribute) and node.attr == name and isinstance(node.ctx, ast.Store):
                offenders.append(f"{rel}:{line} assigns {name} as an attribute")
            elif isinstance(node, ast.keyword) and node.arg == name:
                offenders.append(f"{rel}:{line} passes {name}= as a keyword")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and (node.value == name or node.value.endswith("." + name))
            ):
                offenders.append(f"{rel}:{line} names {name} as a string (setattr/patch target)")
    assert offenders == [], (
        "a new create_head_pose caller? its fake goes in tests/unit/_reachy_fakes.py, pinned in "
        "test_reachy_sdk_contract_1499.py:\n" + "\n".join(offenders)
    )
