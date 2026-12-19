"""A shared fake Reachy Mini SDK handle and daemon for the motion tests (#1499; docs/plans/motion_path_model.md §7).

The fake models the daemon facts the motion-path design rests on (reachy-mini 1.8.3):

- F1: ``look_at_image(..., perform_movement=True)`` sends the body to 0 (``goto_target``'s ``body_yaw`` default).
- F2: a ``goto_target`` with ``body_yaw=None`` holds the body where it is.
- F3: a move can be dropped silently while the client still reports it complete (``drop_next``).
- F11: the canned ``wake_up``/``goto_sleep`` drive the body to 0 (O8: maxim must call neither; ``media.sounds`` records
  the sounds maxim's composed lifecycle plays in their place).
- F12: the REST ``GET /api/state/full`` read, served from the modelled state, with its failure modes.

``linear_pose_interpolation`` is a verbatim copy of the SDK's (``reachy_mini/utils/interpolation.py``) and
``head_pose`` builds the poses the fake daemon serves in the SDK's ``create_head_pose`` convention, because the unit lane
has no ``reachy`` extra. ``tests/unit/test_reachy_sdk_contract_1499.py`` pins both to the real functions wherever the SDK
is installed: the R2 extras matrix's reachy cells, at its floor and its latest (#1980). No shipped path calls
``create_head_pose`` (the controller composes its poses with ``motion_path.rot_xyz``, pinned there too), so no test
fakes it (#2000: five files once carried an unchecked copy each).
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
import types
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

INIT_HEAD_POSE = np.eye(4)
INIT_ANTENNAS = (-0.1745, 0.1745)  # the SDK's INIT_ANTENNAS_JOINT_POSITIONS
SLEEP_HEAD_POSE = np.array(
    [
        [math.cos(math.radians(24)), 0.0, math.sin(math.radians(24)), -0.021],
        [0.0, 1.0, 0.0, 0.0],
        [-math.sin(math.radians(24)), 0.0, math.cos(math.radians(24)), -0.044],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def head_pose(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
    """Extrinsic "xyz" (Rz·Ry·Rx), the SDK's ``create_head_pose(..., degrees=False)`` (F7; pinned in the contract module)."""
    m = np.eye(4)
    m[:3, :3] = R.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
    m[:3, 3] = [x, y, z]
    return m


def linear_pose_interpolation(start_pose, target_pose, t: float):
    """Verbatim copy of reachy_mini 1.8.3 ``utils.interpolation.linear_pose_interpolation``."""
    rot_start = R.from_matrix(start_pose[:3, :3])
    rot_end = R.from_matrix(target_pose[:3, :3])
    q_rel = rot_start.inv() * rot_end
    rotvec_rel = q_rel.as_rotvec()
    rot_interp = (rot_start * R.from_rotvec(rotvec_rel * t)).as_matrix()
    pos_start = start_pose[:3, 3]
    pos_end = target_pose[:3, 3]
    pos_interp = pos_start + (pos_end - pos_start) * t
    interp_pose = np.eye(4)
    interp_pose[:3, :3] = rot_interp
    interp_pose[:3, 3] = pos_interp
    return interp_pose


def neck_twist_deg(world: np.ndarray, body: float) -> float:
    """The neck twist about the body's z axis (R5's measure), degrees, in (-180, 180]."""
    c, s = math.cos(-body), math.sin(-body)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    q = R.from_matrix(rz @ world[:3, :3]).as_quat()  # x, y, z, w
    tw = math.degrees(2.0 * math.atan2(q[2], q[3]))
    return (tw + 180.0) % 360.0 - 180.0


def worst_path_twist_deg(start_world, start_body, target_world, target_body, samples: int = 64) -> float:
    """The largest |neck twist| along the SDK's own path between two states (head geodesic, body joint line)."""
    worst = 0.0
    for s in np.linspace(0.0, 1.0, samples):
        w = linear_pose_interpolation(start_world, target_world, float(s))
        b = start_body + (target_body - start_body) * float(s)
        worst = max(worst, abs(neck_twist_deg(w, b)))
    return worst


class FakeMedia:
    """``mini.media``: records ``play_sound`` names; ``sound_raises`` makes every call raise."""

    def __init__(self) -> None:
        self.sounds: list[str] = []
        self.sound_raises = False

    def play_sound(self, name: str) -> None:
        if self.sound_raises:
            raise RuntimeError("audio device busy")
        self.sounds.append(name)


class FakeDaemon:
    """The SDK handle and the daemon behind it, as one object. Every motion call is recorded with its start state."""

    def __init__(self, *, body: float = 0.0, head=None, antennas=(0.0, 0.0), control_mode: str = "enabled"):
        self.body = float(body)
        self.head = (head_pose(yaw=body) if head is None else np.array(head, dtype=float)).copy()
        self.antennas = list(antennas)
        self.control_mode = control_mode
        self.calls: list[dict[str, Any]] = []
        self.drop_next = 0  # F3: drop this many upcoming goto_target moves, reporting them complete
        self.timeout_on_goto: int | None = None  # raise TimeoutError on this goto_target index (0-based)
        self.enable_raises = False
        self.auto_yaw_raises = False  # set_automatic_body_yaw raises (a dropped transport, an SDK without it)
        self.torque_delay_s = 0.0  # enable_motors takes effect this long after the call (fire-and-forget)
        self._torque_at: float | None = None
        # ok (the 1.8.3 shape) | status500 | timeout | missing_body | nan_body | nested | head_m | unknown
        self.rest_mode = "ok"
        self.rest_calls = 0
        self.rest_delay_s = 0.0  # each REST read takes this long (the controller's deadline check)
        self.fail_rest_calls: set[int] = set()  # 1-based REST call numbers that time out (the retry)
        self.last_fetch_kwargs: dict[str, Any] = {}  # what the controller passed to fetch_url
        self.lock = threading.Lock()
        self.media = FakeMedia()

    # ── recording ──────────────────────────────────────────────────────────
    def _record(self, name: str, **kw) -> None:
        self.calls.append({"name": name, "start_body": self.body, "start_head": self.head.copy(), **kw})

    def motion_calls(self) -> list[dict[str, Any]]:
        return [
            c
            for c in self.calls
            if c["name"] in {"goto_target", "set_target", "look_at_image_move", "wake_up", "goto_sleep"}
        ]

    def gotos(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["name"] == "goto_target"]

    # ── SDK motion ─────────────────────────────────────────────────────────
    def goto_target(self, head=None, antennas=None, duration=0.5, method="minimum_jerk", body_yaw=None, **_):
        index = len(self.gotos())
        self._record(
            "goto_target",
            head=None if head is None else np.array(head),
            body_yaw=body_yaw,
            antennas=antennas,
            duration=duration,
            method=method,
        )
        if self.timeout_on_goto is not None and index == self.timeout_on_goto:
            raise TimeoutError("task did not complete in time")
        if self.drop_next > 0:
            self.drop_next -= 1
            return  # F3: dropped, but the client reports it complete
        if body_yaw is not None:
            self.body = float(body_yaw)  # F2: None holds the body
        if head is not None:
            self.head = np.array(head, dtype=float)
        if antennas is not None:
            self.antennas = list(antennas)

    def set_target(self, **kw):
        self._record("set_target", **kw)

    def look_at_image(self, u, v, duration=1.0, perform_movement=True, **_):
        """The pose the head would take: the current head, turned by the pixel offset (centre = no change)."""
        yaw_off = -(float(u) - 320.0) / 640.0 * math.radians(60)
        pitch_off = (float(v) - 240.0) / 480.0 * math.radians(45)
        pose = self.head.copy()
        pose[:3, :3] = pose[:3, :3] @ R.from_euler("xyz", [0.0, pitch_off, yaw_off]).as_matrix()
        if perform_movement:
            self._record("look_at_image_move", u=u, v=v, duration=duration)
            self.body = 0.0  # F1
            self.head = pose
        return pose

    def wake_up(self):
        self._record("wake_up")
        self.body = 0.0  # F11
        self.head = INIT_HEAD_POSE.copy()

    def goto_sleep(self):
        self._record("goto_sleep")
        self.body = 0.0  # F11
        self.head = SLEEP_HEAD_POSE.copy()

    def enable_motors(self):
        self._record("enable_motors")
        if self.enable_raises:
            raise RuntimeError("enable_motors failed")
        if self.torque_delay_s <= 0:
            self.control_mode = "enabled"
        else:
            self._torque_at = time.monotonic() + self.torque_delay_s

    def disable_motors(self):
        self._record("disable_motors")
        self.control_mode = "disabled"

    def set_automatic_body_yaw(self, enabled):
        self._record("set_automatic_body_yaw", enabled=bool(enabled))
        if self.auto_yaw_raises:
            raise ConnectionError("Lost connection with the server.")

    # ── WS cache reads (observation; R2: no longer a dispatch reference) ─
    def get_current_head_pose(self):
        return self.head.copy()

    def get_current_joint_positions(self):
        return [self.body] + [0.0] * 6, list(self.antennas)

    def get_present_antenna_joint_positions(self):
        return tuple(self.antennas)

    # ── REST: GET /api/state/full (F12) ────────────────────────────────────
    def _control_mode_now(self) -> str:
        if self._torque_at is not None and time.monotonic() >= self._torque_at:
            self.control_mode = "enabled"
            self._torque_at = None
        return self.control_mode

    def state_full(self) -> dict[str, Any]:
        body: Any = self.body
        if self.rest_mode == "nan_body":
            body = float("nan")
        state: dict[str, Any] = {
            "control_mode": self._control_mode_now(),
            # The daemon's Matrix4x4Pose serialises as {"m": [16 floats]}, row-major (daemon/app/models.py).
            "head_pose": {"m": self.head.ravel().tolist()},
            "body_yaw": body,
            "antennas_position": list(self.antennas),
            "timestamp": "2026-10-29T00:00:00+00:00",
        }
        if self.rest_mode == "missing_body":
            state.pop("body_yaw")
        elif self.rest_mode == "nested":
            state["body"] = {"body_yaw": state.pop("body_yaw")}
        elif self.rest_mode == "head_m":
            state["head_pose"] = {"m": self.head.tolist()}  # a nested 4×4 under "m"
        elif self.rest_mode == "unknown":
            state = {"pose": "?"}
        return state

    def fetch_url(self, url: str, **_kw):
        from maxim.utils.http import Response

        if "/api/state/full" in url:
            self.rest_calls += 1
            self.last_fetch_kwargs = dict(_kw)
            if self.rest_delay_s:
                time.sleep(self.rest_delay_s)
            if self.rest_mode == "timeout" or self.rest_calls in self.fail_rest_calls:
                raise TimeoutError("read timed out")
            if self.rest_mode == "status500":
                return Response(
                    status=500, headers={}, content=b"{}", elapsed_ms=1.0, endpoint="_external", request_id="t"
                )
            body = json.dumps(self.state_full()).encode()
            return Response(status=200, headers={}, content=body, elapsed_ms=1.0, endpoint="_external", request_id="t")
        if "/api/daemon/status" in url:
            return Response(
                status=200,
                headers={},
                content=b'{"state": "running"}',
                elapsed_ms=1.0,
                endpoint="_external",
                request_id="t",
            )
        raise AssertionError(f"unexpected URL in a motion test: {url}")


def install(monkeypatch, daemon: FakeDaemon) -> None:
    """Route the SDK utils and the daemon's REST read to *daemon* (CI has no ``reachy`` extra)."""
    import maxim.utils.http as maxim_http

    install_sdk_utils(monkeypatch)
    monkeypatch.setattr(maxim_http, "fetch_url", daemon.fetch_url)


def install_sdk_utils(monkeypatch) -> None:
    """Install ``reachy_mini.utils.interpolation`` (this module's pinned copy) and its parent packages.

    The unit lane has no ``reachy`` extra; the #1499 path sampler imports the SDK's interpolation. ``reachy_mini.utils``
    carries nothing else: no shipped path calls ``create_head_pose``, so a test that needs it has found a new caller,
    and its fake belongs here with a pin (#2000; ``test_reachy_head_frame.py::test_no_test_module_fakes_create_head_pose``).
    """
    pkg = sys.modules.get("reachy_mini") or types.ModuleType("reachy_mini")
    utils = types.ModuleType("reachy_mini.utils")
    interpolation = types.ModuleType("reachy_mini.utils.interpolation")
    interpolation.linear_pose_interpolation = linear_pose_interpolation
    utils.interpolation = interpolation
    monkeypatch.setattr(pkg, "utils", utils, raising=False)
    monkeypatch.setitem(sys.modules, "reachy_mini", pkg)
    monkeypatch.setitem(sys.modules, "reachy_mini.utils", utils)
    monkeypatch.setitem(sys.modules, "reachy_mini.utils.interpolation", interpolation)


def controller(daemon: FakeDaemon):
    """A connected ``ReachyMiniController`` over *daemon*, without the network connect."""
    from maxim.hardware.reachy.controller import ReachyMiniController

    ctl = ReachyMiniController.__new__(ReachyMiniController)
    ctl._mini = daemon
    ctl._media_released_by_connect = False  # __init__'s default (#1704): __new__ skips it
    ctl._motion_lock = threading.RLock()
    ctl._last_commanded = {}
    ctl._automatic_body_yaw = False
    ctl._divergence_last_warn = 0.0
    ctl._robot_name = "test_reachy"
    ctl._resolved_host = "127.0.0.1"
    ctl._connection_mode = "network"
    ctl.last_clamped_axes = ()
    ctl._tunnel = False
    ctl._init_motion_state()
    ctl._auto_yaw_asserted = True  # a connected controller asserted set_automatic_body_yaw(False) at connect
    ctl.is_connected = lambda: True  # type: ignore[method-assign]
    ctl._update_state = lambda **kw: None  # type: ignore[method-assign]
    return ctl


def serve_state_from_ws_fake(monkeypatch) -> None:
    """For the older WS-style fakes (``_BiasedFakeMini``, ``_Mini``, …): answer the controller's REST read from them.

    The controller's fresh readback (#1499 R1) is ``GET /api/state/full``. These
    fakes model the daemon through ``get_current_head_pose`` /
    ``get_current_joint_positions`` only, so the transport seam
    ``ReachyMiniController._get_state_full`` is served from those reads, in the
    1.8.3 shape. The parsing, the torque check and every refusal stay real. A
    fake with ``rest_fails = True``, an unreadable pose, or a raising read
    answers as a failed REST read.
    """
    from maxim.exceptions import MotionRefused
    from maxim.hardware.reachy.controller import ReachyMiniController

    def _state(self):
        mini = self._mini
        if getattr(mini, "rest_fails", False):
            raise MotionRefused("reference", "the fake daemon's REST read failed")
        try:
            head = mini.get_current_head_pose()
            joints, antennas = mini.get_current_joint_positions()
        except Exception as e:  # a raising fake read is a failed REST read
            raise MotionRefused("reference", f"the fake daemon's read raised: {e}") from e
        if head is None or joints is None or len(joints) < 1:
            raise MotionRefused("reference", "the fake daemon has no pose to serve")
        state = {
            "control_mode": getattr(mini, "control_mode", "enabled"),
            "head_pose": {"m": np.asarray(head, dtype=object).ravel().tolist()},
            "body_yaw": joints[0],
        }
        if antennas is not None and len(antennas) == 2:
            state["antennas_position"] = list(antennas)
        return state

    monkeypatch.setattr(ReachyMiniController, "_get_state_full", _state)
    # The R5 sampler imports the SDK's own interpolation (install_sdk_utils installs it too, with its parents).
    interpolation = types.ModuleType("reachy_mini.utils.interpolation")
    interpolation.linear_pose_interpolation = linear_pose_interpolation
    monkeypatch.setitem(sys.modules, "reachy_mini.utils.interpolation", interpolation)


def prepare_controller(ctl):
    """The #1499 dispatch state for a controller a test built with ``__new__`` (connected, auto-yaw asserted off)."""
    ctl._init_motion_state()
    ctl._auto_yaw_asserted = True
    ctl._tunnel = False
    ctl._resolved_host = "127.0.0.1"
    return ctl
