"""Reachy Mini controller implementation.

Wraps the Reachy Mini SDK to provide a RobotController interface.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from maxim.hardware.capabilities import (
    REACHY_MINI_CAPABILITIES,
    RobotConnectionState,
)
from maxim.exceptions import (
    DeviceConfigRefused,
    DeviceLocalRefused,
    DeviceConnectRefused,
    DeviceIdentityDivergence,
    DeviceIdentityUnreported,
    DeviceMediaUnavailable,
    DeviceUnreachable,
    InvalidConfigError,
    MotionRefused,
)
from maxim.utils.optional_deps import OptionalDependencyError
from maxim.hardware.controller import (
    ANTENNA_EXTRAS,
    HEAD_TRANSLATION_EXTRAS,
    MotionOutcome,
    MotionTarget,
    PixelTarget,
    RobotController,
    clamp_finite,
    mark_motion_accepted,
    normalize_method,
    require_duration,
    require_finite,
)
from maxim.hardware.reachy import motion_path as mp
from maxim.hardware.config import check_reachy_media
from maxim.hardware import device_state
from maxim.hardware.devices_types import DevicePin
from maxim.hardware.reachy import identity as reachy_identity
from maxim.hardware.reachy import probe as reachy_probe
from maxim.utils.logging import log_swallowed_exception
from maxim.hardware.reachy.streams import ReachyAudioStream, ReachyVideoStream
from maxim.hardware.streams import AudioStream, VideoStream

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ── Reachy last-mile checks (#1496) ───────────────────────────────────────────
# One copy, used by every SDK motion call site: the controller dispatch,
# look_at_pixel, motion/movement.py's primitives, Selfy's SDK look_at wrapper
# and the allow-listed live harness. docs/plans/motion_finite_1496.md.

# Provisional: neither the SDK nor the daemon declares an antenna limit. To be
# replaced by the hand-measured range (requested from pulse 2026-10-26).
ANTENNA_LIMIT_RAD = math.radians(90.0)

# ── The motion-path model (#1499; docs/plans/motion_path_model.md) ────────────
# The math (rate, neck path, split, the REST parser) is in motion_path.py; these
# are the controller's own bounds.

# goto_target and look_at_pixel wait at most this long for _motion_lock, then
# return "motor busy" (delta N5). It bounds the WAIT only: a tool whose move
# starts at 24 s still runs past per_tool_timeout (30 s), and its executor
# abandons the result while the robot finishes the move. Every caller is
# bounded, the motor thread included (it logs and drops the command). The
# lifecycle (wake, sleep) waits without a bound; the stop fence bounds it.
MOTION_LOCK_WAIT_S = 25.0
# The fresh readback's overall deadline (R1): the most a reference may age. Each
# httpx phase may use all of it (#1706); the check after the read enforces it.
# Provisional; measured on the rig before release (§12 item 3), and to be
# re-measured on the robot under #1706 before any change to the number.
# Tunnel: an auto-tunnel or a manual one (connection_mode localhost_only). The reads between chunks and after the last
# chunk get one retry (owner, 2026-10-29); the first read of a move never does.
_TUNNEL_PORT_TAKEN = (
    "localhost:8000 is already in use before the SSH tunnel starts (a local daemon, or a tunnel started by hand): "
    "stop it, or drop tunnel: true and connect through it as connection_mode: localhost_only"
)
FRESH_READ_DEADLINE_S = 0.1
FRESH_READ_DEADLINE_TUNNEL_S = 0.3
_STATE_FULL_QUERY = (
    "use_pose_matrix=true&with_head_pose=true&with_body_yaw=true&with_antenna_positions=true&with_control_mode=true"
)
# The daemon's media re-acquire endpoint (E2, #1806 PR 1b-ii; the SDK's own acquire_media() POSTs the same path).
MEDIA_ACQUIRE_PATH = "/api/media/acquire"
# #1806 PR 2b-i (approach note §3a, safety delta-6 H1): a connect with media_required must see a frame this soon
CAMERA_LIVENESS_DEADLINE_S = 5.0
_CAMERA_LIVENESS_POLL_S = 0.1
# A retained axis whose readback is this far from the last command is refused
# and forgotten (decision 3), and the per-chunk re-check and the final-target
# check use the same tolerance. Provisional 5°: end-of-move lag plus a margin.
_STASH_DIVERGENCE_REFUSE_RAD = math.radians(5.0)
# A readback body or neck beyond its limit by more than this is impossible (R2).
_IMPOSSIBLE_MARGIN_RAD = math.radians(5.0)
# After an SDK timeout: settled when within 2° of the timed-out chunk, or when
# stable within 0.5° for a full second (the move ended somewhere else).
_SETTLED_NEAR_RAD = math.radians(2.0)
_SETTLED_STABLE_RAD = math.radians(0.5)
_SETTLED_STABLE_S = 1.0

# Lifecycle motion (5.3, O8). Maxim composes the SDK's wake_up / goto_sleep
# steps itself (reachy_mini.py 1.8.3), each one a clamped controller dispatch:
# the SDK's own sleep sends the antennas to ±3.05 rad, past any measured range.
INIT_HEAD_POSE = np.eye(4)
SLEEP_HEAD_POSE = np.array(
    [
        [0.911, 0.004, 0.413, -0.021],
        [-0.004, 1.0, -0.001, 0.001],
        [-0.413, -0.001, 0.911, -0.044],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
INIT_ANTENNAS_RAD = (-0.1745, 0.1745)
SLEEP_ANTENNAS_RAD = (-3.05, 3.05)  # clamped to ±ANTENNA_LIMIT_RAD before dispatch
_LIFECYCLE_DEADBAND_RAD = math.radians(2.0)
_LIFECYCLE_RECENTRE_FLOOR_S = 2.0
_SLEEP_VIA_INIT_RAD = 0.2  # pose-space stand-in for the SDK's 0.2 joint-space test
_TORQUE_ON_WAIT_S = 1.0
# After an SDK timeout, sleep waits this long for the robot to settle before it
# refuses; wake refuses at once (owner, 2026-10-29).
_SLEEP_SETTLE_WAIT_S = 2.0


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


# What every dispatch returns while the stop latch is set (goto_sleep / disconnect until wake_up / connect).
_STOPPED = MotionOutcome(ok=False, kind="cancelled", reason="stopped: the robot is asleep or stopping; wake it first")

# A lifecycle step: (world head pose, antennas or None, duration, sound) — a move when the head is set, a sound when
# it is None.
_LifecycleStep = tuple[Any, "tuple[float, float] | None", float, "str | None"]


# Canonical interpolation name (hardware.controller.normalize_method) -> the
# SDK's InterpolationTechnique spelling. No default: an unknown name is refused,
# and ``cartoon`` is absent because it overshoots its target past any clamp.
_SDK_METHODS = {
    "minimum_jerk": "minjerk",
    "linear": "linear",
    "ease_in_out": "ease_in_out",
}


def sdk_method(method: Any) -> str:
    """The Reachy SDK spelling of an interpolation method, or ``MotionRefused(kind="method")``."""
    return _SDK_METHODS[normalize_method(method)]


def _numeric_or_missing(read: Any) -> np.ndarray | None:
    """A readback as an object array (entries checked one by one), or None when it is missing."""
    if read is None:
        return None
    try:
        arr = np.asarray(read, dtype=object)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    return arr


def require_present_pose_finite(mini: Any) -> None:
    """Refuse when a RETURNED present pose holds a non-finite value (defence in depth).

    Over the reachy-mini WS transport this cannot fire: the daemon serialises a
    non-finite pose as ``null`` and the client drops the message, keeping the last
    finite pose. It guards fakes, sims and future transports; the hardware signal
    (a stale cache) is #1499's. A read that raises, returns None, has the wrong
    shape or will not convert counts as MISSING and never refuses; a ``None``
    inside a returned matrix or vector is refused.
    """
    reads: list[tuple[str, Any, tuple[int, ...] | None]] = []
    try:
        reads.append(("head pose", mini.get_current_head_pose(), (4, 4)))
    except Exception:  # missing, not refused (#1499 owns missing readbacks)
        log_swallowed_exception()
    try:
        head_joints, antenna_joints = mini.get_current_joint_positions()
        reads.append(("head joints", head_joints, None))
        reads.append(("antenna joints", antenna_joints, None))
    except Exception:  # missing, not refused
        log_swallowed_exception()
    for name, read, shape in reads:
        arr = _numeric_or_missing(read)
        if arr is None or (shape is not None and arr.shape != shape) or (shape is None and arr.ndim != 1):
            continue
        for entry in arr.ravel():
            if entry is None:
                raise MotionRefused("non_finite", f"present {name} contains None")
            try:
                number = float(entry)
            except (TypeError, ValueError):
                break  # a non-numeric object (a test double) is missing, not refused
            if not math.isfinite(number):
                raise MotionRefused("non_finite", f"present {name} is not finite")


def check_sdk_command(
    mini: Any,
    *,
    duration: Any,
    head: Any = None,
    body_yaw: Any = None,
    antennas: Any = None,
    method: Any = "minimum_jerk",
) -> tuple[float, str]:
    """The last mile before a Reachy SDK motion call: refuse, or return ``(duration, sdk_method)``.

    Every scalar handed to the SDK must be finite (the 16 head-matrix entries,
    body yaw, antennas), the duration must lie in [0.1 s, 10 s] (0 or NaN takes
    the SDK's instant set_target branch), the method must be known, and the
    present pose must not be non-finite (defence in depth). Raises ``MotionRefused``.
    """
    if body_yaw is not None:
        require_finite("body_yaw", body_yaw)
    for name, values in (("head pose entry", head), ("antenna", antennas)):
        if values is not None:
            try:
                entries = np.asarray(values, dtype=np.float64).ravel()
            except (TypeError, ValueError) as e:
                raise MotionRefused("invalid", f"{name} values are not numbers: {e}") from e
            for entry in entries:
                require_finite(name, entry)
    checked = require_duration(duration), sdk_method(method)
    require_present_pose_finite(mini)
    return checked


class ReachyMiniController(RobotController):
    """Controller for Reachy Mini robot.

    Wraps the reachy-mini SDK to provide hardware-agnostic
    robot control through the RobotController interface.
    """

    # #1806 PR 1b: class-level defaults, so a controller the motion-test fakes build with ``__new__`` reads as an
    # unpinned one. ``connect`` and ``_drop_handle`` reset the two per-connect values on the instance.
    _expected_identity: DevicePin = DevicePin.UNPINNED
    _verified_identity: DevicePin = DevicePin.UNPINNED
    _proven_onboard: bool = False
    # D16 (#1806 PR 1b-ii): the last connection of THIS controller had a camera or microphone stream; reconnect()
    # carries it into its connects as _media_required_on_reconnect, so only a RECONNECT that would lose it stops
    # the run, never a deliberate connect() after a disconnect().
    # D19 (#1806 PR 1c): the ONE record of which streams (camera, microphone) the last connection had, and, during
    # reconnect(), which the reconnect must bring back. D16's booleans are derived from it (properties below), so the
    # two rules can never disagree (review A4/W10).
    _connected_streams: tuple[bool, bool] = (False, False)
    _streams_required_on_reconnect: tuple[bool, bool] = (False, False)
    # #1806 PR 2b-i (§3a "Perception without media"): set by connect(media_required=True) for THAT call only and
    # cleared when it returns, so reconnect() (which calls connect() without it) never inherits it (safety delta-5 N2).
    _media_required_now: bool = False

    @property
    def _connected_with_media(self) -> bool:
        """D16: the last connection had a camera or microphone stream (``any`` of :attr:`_connected_streams`)."""
        return any(self._connected_streams)

    @property
    def _media_required_on_reconnect(self) -> bool:
        """D16: inside ``reconnect()``, the run had media, so a reconnect that would lose it stops the run."""
        return any(self._streams_required_on_reconnect)

    def __init__(
        self,
        robot_id: str | None = None,
        *,
        robot_name: str = "reachy_mini",
        media_backend: str = "default",
        connection_mode: str = "network",
        host: str | None = None,
        hostname: str | None = None,
        tunnel: bool = False,
        ssh_user: str = "pollen",
        ssh_port: int = 22,
        automatic_body_yaw: bool = False,
        expected_identity: DevicePin = DevicePin.UNPINNED,
    ) -> None:
        """Initialize Reachy Mini controller.

        All keyword args below are populated from ``robots.yaml``'s per-robot
        ``config:`` block (the registry splats it as ``**config``).

        Args:
            robot_id: Unique identifier for this robot (defaults to robot_name).
            robot_name: mDNS name of the robot (default: "reachy_mini").
            media_backend: Media backend to use (default: "default").
            connection_mode: SDK connection mode (WS era, SDK >= 1.5) —
                ``"network"`` (direct WebSocket to ``ws://<host>:8000/ws/sdk``,
                default), ``"localhost_only"`` (localhost:8000 — onboard or
                through a tunnel), or ``"auto"`` (localhost first, then host).
            host: Robot IP or hostname, passed straight into
                ``ReachyMini(host=...)``. Prefer the IP: ``.local`` resolution
                from Python is unreliable on macOS (getaddrinfo/IPv6-first),
                even when curl resolves it. When unset, the controller
                resolves ``<robot-name>.local`` via IPv4-only
                ``socket.gethostbyname`` — which sidesteps the IPv6-first
                flake — and passes the RESOLVED IP to the SDK. (TCC-blocked
                mDNS still requires an explicit ``host:``.)
            hostname: The entry-level ``hostname:`` (not under ``config:``),
                the name re-resolved when ``host`` is unset (#1806 §4.2).
                The address rule is ``probe.dial_target``: ``host``, else
                ``hostname``, else (unpinned only) ``<robot-name>.local``; a
                pinned entry with neither is refused.
            tunnel: DEPRECATED for wireless robots — the ``--wireless-version``
                daemon binds 0.0.0.0:8000, no tunnel needed. Still useful for
                loopback-bound daemons (Lite / non-wireless, Pollen PR #1205):
                auto-starts ``ssh -N -L 8000:127.0.0.1:8000 <ssh_user>@<host>``
                and dials ``127.0.0.1`` in ``network`` mode (#1806 PR 1b: never
                ``localhost_only``, whose ``default`` media reads THIS host's
                camera). Needs key-based SSH (BatchMode). A tunnel started by
                hand and written ``connection_mode: localhost_only`` looks like
                Maxim running on the robot itself; only a pinned entry can tell
                the two apart (the onboard proof, ``connect``).
                (Zenoh-era :7447 tunnels are obsolete — see
                docs/embodiment/reachy_mini/README.md, transport pivot.)
            ssh_user: SSH user for the tunnel (default "pollen").
            ssh_port: SSH port for the tunnel (default 22).
            automatic_body_yaw: Must be ``False``; ``True`` raises
                ``InvalidConfigError`` (#1499 O6). With it on, the daemon
                rotates the body behind the runtime (observed 2026-08-03:
                −25° of uncommanded body rotation put every focus_on_sound
                aim off by up to that much with a perfect sensor), and its
                IK moves the body itself, so no readback-based check can hold.
                The parameter stays so that a robots.yaml
                ``automatic_body_yaw: true`` is refused rather than silently
                dropped by the registry's signature filter.
            expected_identity: The robots.yaml entry's ``hardware_id:`` pin,
                passed by the registry (#1806 PR 1b). Pinned, ``connect`` runs
                the identity sequence and raises a typed
                ``DeviceConnectRefused`` instead of returning ``False``.

        Raises:
            InvalidConfigError: ``automatic_body_yaw`` is true, or the
                media/mode/tunnel combination breaks the networked-camera rule
                (``hardware.config.check_reachy_media``, the one copy).
            TypeError: ``expected_identity`` is not a ``DevicePin``.
        """
        if automatic_body_yaw:
            raise InvalidConfigError(
                "automatic_body_yaw: true is not supported: the daemon would rotate the body behind Maxim's "
                "motion checks (#1499). Remove it from robots.yaml."
            )
        if not isinstance(expected_identity, DevicePin):
            raise TypeError(f"expected_identity must be a DevicePin, got {type(expected_identity).__name__}")
        # The networked-camera rule holds for a controller built directly too, not only for a loaded robots.yaml.
        checked = check_reachy_media(
            {"connection_mode": connection_mode, "media_backend": media_backend, "tunnel": tunnel},
            where=f"ReachyMiniController({robot_id or robot_name!r})",
            error=InvalidConfigError,
        )
        super().__init__(robot_id or robot_name)
        self._robot_name = robot_name
        self._media_backend = checked["media_backend"]
        self._connection_mode = checked["connection_mode"]
        self._expected_identity = expected_identity
        # "" is unset, as doctor (`bool(host)`) and the tunnel check (`not self._host`) already read it (#1806 PR 0 N2)
        self._host = host or None
        self._hostname = hostname or None
        self._tunnel = tunnel
        self._ssh_user = ssh_user
        self._ssh_port = ssh_port
        self._automatic_body_yaw = False
        self._tunnel_proc: subprocess.Popen | None = None
        self._mini: Any = None  # ReachyMini SDK instance
        # True only when THIS connect released the daemon's media (#1704): disconnect re-acquires it.
        self._media_released_by_connect = False
        self._video_stream: ReachyVideoStream | None = None
        self._audio_stream: ReachyAudioStream | None = None
        # The host connect() actually resolved + spoke to (mDNS-resolved IP,
        # explicit host, or 127.0.0.1 under tunnel/localhost_only). connect()
        # previously resolved this as a local and dropped it; the DoA REST
        # reader needs it to be self-sufficient (Stage 1b).
        self._resolved_host: str | None = None
        # Serializes goto_target's read→compose→dispatch. Two overlapping
        # callers (e.g. focus_on_sound + a SEM body turn) each read
        # get_current_pose() and compose a head matrix against it; without
        # the lock the second composes against a body yaw the first is
        # already changing (TOCTOU on live kinematic state).
        self._motion_lock = threading.RLock()
        # Honesty surface for the clamps: axes clamped by the MOST RECENT
        # goto_target dispatch. Callers that report pose outcomes to the
        # LLM (MoveTool) read this instead of echoing the commanded value —
        # a silently-clamped "success" is the faced_sound=True dishonesty
        # class PR #459 fixed.
        self.last_clamped_axes: tuple[str, ...] = ()
        # Last COMMANDED value per axis, as dispatched (post-clamp). Keys:
        # "head_roll" / "head_pitch" / "head_rel_yaw" (body-relative) /
        # "body_yaw". goto_target fills UNSPECIFIED head axes from here, never
        # from the live readback (the F1 ratchet, see _compose). The body
        # stash is only checked for divergence (#1499 R1). Mutated only
        # under _motion_lock; cleared on disconnect, and per axis when it
        # diverges, so the next fill-in re-seeds from the readback once.
        self._last_commanded: dict[str, float] = {}
        # Throttle for the achieved-vs-commanded divergence WARNING.
        self._divergence_last_warn: float = 0.0
        self._init_motion_state()

    def _init_motion_state(self) -> None:
        """The #1499 dispatch state (also called by test fakes that build the controller without connecting)."""
        # The abort generation (5.1 stop fence): _stop() (sleep, disconnect) and
        # request_abort() increment it, under _abort_lock.
        self._abort_lock = threading.Lock()
        self._abort_gen = 0
        # Set after an SDK timeout: (timed-out chunk, stability anchor, anchor time).
        self._unsettled: tuple[mp.Pose, mp.Pose | None, float | None] | None = None
        # True once set_automatic_body_yaw(False) has been asserted on this handle (O6).
        self._auto_yaw_asserted = False
        # The stop latch (owner, 2026-10-29): set by goto_sleep and disconnect.
        # While set, goto_target and look_at_pixel refuse, so a head or body
        # command that starts after a stop never moves the robot, and the robot
        # reports is_awake=False. Only a wake that SUCCEEDS clears it; connect
        # clears it only when disconnect, not a sleep, set it (_stop_by_sleep).
        self._stop_latched = False
        self._stop_by_sleep = False

    @property
    def robot_type(self) -> str:
        """Get the robot type identifier."""
        return "reachy_mini"

    @property
    def mini(self) -> Any | None:
        """Get the underlying ReachyMini SDK instance.

        Provided for backward compatibility during migration.
        Prefer using the abstracted methods.
        """
        return self._mini

    # ─────────────────────────────────────────────────────────────────────────
    # Connection Management
    # ─────────────────────────────────────────────────────────────────────────

    def _precheck_daemon(self, effective_mode: str, timeout: float) -> tuple[str | None, bool | None]:
        """Reachability pre-check before ``ReachyMini(``: ``(host to dial, media_released before the connect)``.

        WS era (SDK >= 1.5): the single control port is the daemon's FastAPI :8000 (WebSocket ``/ws/sdk`` rides
        it). A resolvable name / alive host is NOT enough -- the daemon can be down. When ``host`` is unset,
        ``<robot-name>.local`` is resolved via the OS FIRST and the RESOLVED IP goes to the SDK (python's own
        ``.local`` resolution is flaky on macOS even when the OS resolver works); an explicit ``host`` is handed to
        the SDK verbatim, as before; a ``hostname:`` is re-resolved like the derived name, its IP to the SDK (#1806
        PR 1c review E2). ``None`` as the host: unreachable, already logged. The status read is
        best-effort: an unreadable one only leaves ``media_released`` unknown (``None``), which the #1704
        ownership rule reports rather than guesses.
        """
        # 127.0.0.1, else host:, else hostname:, else <daemon name>.local: the one rule doctor shares (#1806 PR 1c)
        dial = reachy_identity.unpinned_first_candidate(
            host=self._host,
            hostname=self._hostname,
            daemon_name=self._robot_name,
            local_link=effective_mode == "localhost_only",
        )
        if dial is None:
            logger.warning(
                "Reachy %s has no address (no host:, hostname: or robot_name) — skipping SDK connection", self._robot_id
            )
            return None, None
        mdns = effective_mode != "localhost_only" and not dial.explicit_host
        target = dial.target
        stage_s = min(timeout, 5.0)
        outcome = reachy_probe.probe_daemon(target, deadline_s=stage_s, explicit_host=dial.explicit_host)
        if reachy_probe.connects_as_given(outcome):
            # An explicit IPv6 host: the pre-check cannot probe it, so keep main's behaviour and let the SDK dial
            # it as given (review E1); the IPv4-only rule for pinned entries is #1806 PR 1's.
            logger.warning("%s: %s — pre-check skipped, connecting as given", target, outcome.error)
            return target, None
        if outcome.failure == "resolve":
            if mdns:
                logger.warning(
                    "Could not resolve %s — robot not reachable, skipping SDK connection "
                    "(set host: <ip> in robots.yaml; on macOS grant Local Network permission)",
                    target,
                )
            else:
                logger.warning("%s — skipping SDK connection", outcome.error)
            return None, None
        if mdns:
            logger.info("Resolved %s -> %s", target, outcome.address)
        if outcome.failure == "tcp":
            logger.warning(
                "daemon :8000 unreachable at %s — skipping SDK connection (daemon down, "
                "wrong host, or on macOS grant Local Network permission)",
                target if not mdns else outcome.address,
            )
            return None, None
        if outcome.status_read:
            logger.info(
                "Reachy daemon at %s: version=%s state=%s",
                outcome.address,
                outcome.version or "?",
                outcome.state or "?",
            )
        else:
            logger.debug("Reachy daemon status unreadable at %s: %s (non-fatal)", outcome.address, outcome.error)
        return (outcome.address if mdns else target), outcome.media_released

    def _is_onboard(self) -> bool:
        """Whether Maxim runs ON the robot (local-USB DoA, LOCAL media). A pinned entry needs the onboard proof
        (#1806 PR 1b, N5); an unpinned one cannot be proven and keeps the label (``localhost_only``, no tunnel)."""
        if self._expected_identity.is_pinned:
            return self._proven_onboard
        return self._connection_mode == "localhost_only" and not self._tunnel

    def _link_is_tunnelled(self) -> bool:
        """Whether the daemon is reached through a tunnel (the readback's longer deadline): an auto tunnel, or a
        ``localhost_only`` entry that is not proven onboard. Unpinned, the label still decides, as before."""
        if self._expected_identity.is_pinned:
            return self._tunnel or (self._connection_mode == "localhost_only" and not self._proven_onboard)
        return self._tunnel or self._connection_mode == "localhost_only"

    def _wait_local_port(self, port: int, timeout: float) -> bool:
        """Wait for ``127.0.0.1:port``. An SSH process that already exited fails the wait (safety N10): a port that
        opens anyway is another listener, not this tunnel, and is never taken for the robot."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            proc = self._tunnel_proc
            if proc is not None and proc.poll() is not None:
                logger.error(
                    "the SSH tunnel process exited (code %s) before localhost:%d opened", proc.returncode, port
                )
                return False
            if reachy_probe.tcp_connect_error("127.0.0.1", port, timeout=1.0) is None:
                return True
            time.sleep(0.3)
        return False

    def _start_ssh_tunnel(self, timeout: float = 10.0) -> bool:
        """Auto-start ``ssh -N -L 8000:127.0.0.1:8000 user@host`` (key-based / BatchMode).

        WS-era (SDK >= 1.5): the daemon's single control port is 8000. Only
        needed for loopback-bound daemons; wireless daemons bind 0.0.0.0.
        """
        cmd = [
            "ssh",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            # This process owns its -L listener (review D2E1): with a user's ControlMaster/ControlPersist the Popen'd
            # ssh would be a mux client and a backgrounded master would keep :8000 open after this tunnel stops.
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-p",
            str(self._ssh_port),
            "-L",
            "8000:127.0.0.1:8000",
            f"{self._ssh_user}@{self._host}",
        ]
        if self._tunnel_port_taken():
            logger.error("%s", _TUNNEL_PORT_TAKEN)
            return False
        logger.info("Starting SSH tunnel: %s", " ".join(cmd))
        try:
            self._tunnel_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            logger.error("ssh not found — cannot auto-tunnel")
            return False
        if self._wait_local_port(8000, timeout=timeout):
            logger.info("SSH tunnel up: localhost:8000 -> %s:8000", self._host)
            return True
        logger.error(
            "SSH tunnel to %s did not open localhost:8000. Auto-tunnel needs key-based SSH "
            "(BatchMode) — run `ssh-copy-id %s@%s` — OR start it manually and set "
            "tunnel=false, connection_mode=localhost_only.",
            self._host,
            self._ssh_user,
            self._host,
        )
        self._stop_ssh_tunnel()
        return False

    @staticmethod
    def _tunnel_port_taken() -> bool:
        """Whether ``127.0.0.1:8000`` already accepts connections before this controller's SSH tunnel starts.

        ssh binds ``-L`` only after it authenticates, so a listener already here would answer the port wait as if it
        were the tunnel (review E6): the tunnel refuses rather than take it for the robot.
        """
        return reachy_probe.tcp_connect_error("127.0.0.1", 8000, timeout=0.5) is None

    def _stop_ssh_tunnel(self) -> None:
        if self._tunnel_proc is None:
            return
        try:
            self._tunnel_proc.terminate()
            try:
                self._tunnel_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._tunnel_proc.kill()
                self._tunnel_proc.wait(timeout=1.0)  # the listener closes when ssh is reaped (review D2E1)
        except Exception as e:  # noqa: BLE001
            logger.debug("Error stopping SSH tunnel: %s", e)
        finally:
            self._tunnel_proc = None

    def connect(self, timeout: float = 30.0, *, media_required: bool = False) -> bool:
        """Connect to the Reachy Mini.

        An entry that pins ``hardware_id:`` (``expected_identity``) takes :meth:`_connect_pinned`, which verifies the
        robot's identity and RAISES a typed :class:`~maxim.exceptions.DeviceConnectRefused` on any failure, never
        returning ``False`` (#1806 PR 1b). An unpinned entry connects as before and returns ``False`` on failure.

        ``media_required`` (#1806 PR 2b-i, approach note §3a): this run needs the robot's camera, so a connect that
        would go without it raises :class:`~maxim.exceptions.DeviceMediaUnavailable` instead, pinned or not: a
        configured ``no_media`` before anything is dialled, a forced one at its decision (before any SDK handle
        exists, so nothing is released), and after ``ReachyMini(`` returns a handle with no camera, or a camera that
        yields no frame within :data:`CAMERA_LIVENESS_DEADLINE_S` (on top of ``timeout``). A connect that fails for
        any other reason still returns ``False`` unpinned; ``RobotRegistry`` turns that into a refusal when media is
        required, so the run never goes headless. It holds for this call only; :meth:`reconnect` connects without it
        (D16 governs a reconnect).

        Args:
            timeout: Connection timeout in seconds.
            media_required: Refuse rather than connect without a live camera.

        Returns:
            True if connection successful.
        """
        self._media_required_now = media_required
        try:
            self._refuse_configured_no_media()
            return self._connect(timeout)
        finally:
            self._media_required_now = False

    def _refuse_configured_no_media(self) -> None:
        """§3a (review R-SF4): a configured ``no_media`` is a fact of this controller, so a connect that requires media
        refuses it before any tunnel, REST probe or SDK handle; a configured ``no_media`` is not a grant (G1)."""
        if not (self._media_required_now and self._media_backend == "no_media"):
            return
        refused = DeviceMediaUnavailable(
            f"robot {self._robot_id!r}: this run requires the robot's camera, but its robots.yaml entry sets "
            "media_backend: no_media; drop --require-media to run without the camera"
        )
        logger.error("Refused to connect Reachy Mini %s: %s", self._robot_id, refused)
        self._update_state(connection_state=RobotConnectionState.ERROR, error_message=str(refused))
        raise refused

    def _connect(self, timeout: float) -> bool:
        """:meth:`connect`'s body, with ``_media_required_now`` set for exactly this call."""
        self._verified_identity = DevicePin.UNPINNED
        self._proven_onboard = False
        self._update_state(connection_state=RobotConnectionState.CONNECTING)
        if self._expected_identity.is_pinned:
            return self._connect_pinned(timeout)

        try:
            from reachy_mini import ReachyMini

            era = self._sdk_era_refusal()
            if era is not None:
                logger.error("%s", era)
                self._update_state(connection_state=RobotConnectionState.ERROR, error_message=era)
                return False

            # Optional SSH tunnel: localhost:8000 -> robot:8000. Only needed for loopback-bound daemons (Lite);
            # wireless daemons bind 0.0.0.0:8000. A tunnel dials 127.0.0.1 in "network" mode (#1806 PR 1b, plan §4.2
            # M9-2): "localhost_only" would let default/auto media pick LOCAL, THIS host's camera.
            probe_mode = self._connection_mode
            dial_mode = self._connection_mode
            media = self._media_backend
            if self._tunnel:
                if not self._host:
                    logger.error("tunnel=True requires host= (robot IP / SSH target)")
                    self._update_state(connection_state=RobotConnectionState.DISCONNECTED)
                    return False
                if not self._start_ssh_tunnel(timeout=min(timeout, 10.0)):
                    self._update_state(connection_state=RobotConnectionState.DISCONNECTED)
                    return False
                probe_mode, dial_mode = "localhost_only", "network"
                media = self._unpinned_tunnel_media()

            # Reachability pre-check (fast-fail so we don't wait on the SDK), through the one daemon probe
            # (hardware/reachy/probe.py, #1806). A failed status read stays non-fatal here.
            probe_host, media_released_before = self._precheck_daemon(probe_mode, timeout)
            if probe_host is None:
                self._stop_ssh_tunnel()
                self._update_state(connection_state=RobotConnectionState.DISCONNECTED)
                return False
            self._warn_if_media_already_released(media_released_before, self._host or probe_host, media_backend=media)
            logger.info("Connecting to Reachy Mini: %s (mode=%s)", self._robot_name, dial_mode)

            connect_host = "127.0.0.1" if probe_mode == "localhost_only" else probe_host
            self._resolved_host = connect_host
            self._mini = ReachyMini(
                robot_name=self._robot_name,
                host=connect_host,
                port=8000,
                connection_mode=dial_mode,
                media_backend=media,
                timeout=timeout,
                # Maxim owns the yaw axis (head-frame invariant, O6): stop the
                # daemon from rotating the body behind the runtime.
                automatic_body_yaw=False,
            )
            self._media_released_by_connect = self._connect_released_media(media_released_before)
            self._require_live_camera(media)  # after the release is recorded, so the cleanup re-acquires it (N3)
            self._assert_auto_yaw_off()
            self._probe_state_shape()
            self._clear_latch_after_connect()
            self._finish_connect(media)
            return True

        except DeviceMediaUnavailable as e:
            # media_required (§3a): typed, through the normal cleanup, and never False (D13′: the run exits 2)
            logger.error("Refused to connect Reachy Mini %s: %s", self._robot_id, e)
            self._fail_connect(str(e))
            raise

        except ImportError:
            logger.error("reachy-mini SDK not installed")
            self._update_state(
                connection_state=RobotConnectionState.ERROR,
                error_message="reachy-mini SDK not installed",
            )
            return False

        except Exception as e:
            logger.error("Failed to connect to Reachy Mini: %s", e)
            self._fail_connect(str(e))
            return False

    def _unpinned_tunnel_media(self) -> str:
        """``no_media`` for an unpinned tunnel, with a WARNING, unless it already is (#1806 PR 1b review W3).

        In ``network`` mode the SDK points WebRTC signalling at the daemon's ``wlan_ip:8443`` (``"localhost"`` when it
        is ``None``), which the SSH tunnel does not carry: the camera reaches either nothing, or whatever listens on
        this host's :8443 (a local simulator), which is the wrong body. An UNPINNED tunnel cannot check that
        ``wlan_ip`` is the robot's, so it never uses media; a PINNED tunnel keeps media when its ``wlan_ip``
        re-probes as the pin (``_pinned_media``, #1806 PR 1b-ii).
        """
        if self._media_backend == "no_media":
            return "no_media"
        self._refuse_media_off("no_media", "an unpinned SSH tunnel carries :8000 only, never the robot's media")
        logger.warning(
            "Tunnel entry %s: media_backend %r forced to no_media: no camera and no robot microphone (the SSH tunnel "
            "carries :8000 only, so the media would not come from the robot). no_media releases them daemon-wide until "
            "POST http://127.0.0.1:8000/api/media/acquire through the tunnel.",
            self._robot_id,
            self._media_backend,
        )
        return "no_media"

    def _sdk_era_refusal(self) -> str | None:
        """Why the installed SDK cannot drive this controller, or ``None``.

        Era gate: client and daemon must both be post-v1.5.0 (zenoh was removed there; this controller speaks the
        WS transport). A pre-pivot SDK would fail with a cryptic TypeError on host=, so fail loud with the fix.
        """
        sdk_version = reachy_probe.installed_sdk_version()
        if reachy_probe.sdk_pre_pivot(sdk_version):
            return (
                f"reachy-mini SDK {'.'.join(str(x) for x in sdk_version)} is pre-v1.5.0 (zenoh era); this "
                f"controller requires the WebSocket transport. Fix: pip install '{reachy_probe.SDK_REQUIREMENT}' "
                "(and check you're running the right interpreter/venv)."
            )
        return None

    def _fail_connect(self, message: str) -> None:
        """A failed connect's cleanup (never the divergence path's, :meth:`_diverged`).

        A connect that fails after its SDK handle released the media undoes the release (#1704); the failed
        connect's handle is dropped (#1712: a later disconnect must not retry its re-acquire on it); then the tunnel.
        """
        if self._mini is not None and self._media_released_by_connect:
            self._reacquire_media(during="a failed connect")
        self._drop_handle()
        self._stop_ssh_tunnel()
        self._update_state(connection_state=RobotConnectionState.ERROR, error_message=message)

    def _finish_connect(self, media_backend: str) -> None:
        """The stream wrappers, the capabilities and the CONNECTED state, after a connect's checks all passed.

        Create stream wrappers, but only for devices that exist. Under media_backend="no_media" the SDK's media
        manager has camera=None / audio=None; wrapping it anyway made get_video_stream()/get_audio_stream() return
        live-looking objects for absent hardware, defeating the stream-surface contract derive_media_capabilities
        relies on ("a connected controller whose getter returns None has positively declared the device absent").
        Mirror its semantics: downgrade only on positive evidence; an un-introspectable media shape keeps the
        wrapper. ``media_backend`` is what THIS connect used (a pinned connect may force ``no_media``).
        """
        _has_cam, _has_aud = self._media_devices()
        self._video_stream = (
            ReachyVideoStream(
                self._mini,
                resolution=(640, 480),  # Will be updated after recording starts
            )
            if _has_cam
            else None
        )
        self._audio_stream = ReachyAudioStream(self._mini) if _has_aud else None
        # what the run actually has (review E3/W6): a run already blind is not "losing" anything on a reconnect
        self._connected_streams = (_has_cam, _has_aud) if media_backend != "no_media" else (False, False)
        if not _has_cam or not _has_aud:
            logger.info(
                "Media streams gated by backend '%s': video=%s audio=%s",
                media_backend,
                _has_cam,
                _has_aud,
            )

        # Build capabilities
        self._capabilities = dataclasses.replace(
            REACHY_MINI_CAPABILITIES,
            robot_id=self._robot_id,
        )

        self._update_state(
            connection_state=RobotConnectionState.CONNECTED,
            last_heartbeat=time.time(),
        )

        logger.info("Connected to Reachy Mini: %s", self._robot_name)

    # ─── the pinned connect (#1806 PR 1b; approach note §4.3) ───

    def verified_identity(self) -> DevicePin:
        """The pin THIS connection verified on the SDK session (§4.3 step 3), else ``DevicePin.UNPINNED``.

        Reset on connect entry and when the handle is dropped (disconnect, a failed connect), and set only after
        step 3 passes, so the registry's post-connect check (``verified_identity() == pin``) cannot be satisfied
        by an earlier connection.
        """
        return self._verified_identity

    def _media_devices(self) -> tuple[bool, bool]:
        """``(camera, microphone)`` present on the SDK handle; downgraded only on positive evidence (an introspectable
        media manager reporting ``None``), as the stream-surface contract requires."""
        _media = getattr(self._mini, "media", None)
        _has_cam = not (hasattr(_media, "camera") and _media.camera is None) if _media is not None else True
        _has_aud = not (hasattr(_media, "audio") and _media.audio is None) if _media is not None else True
        return _has_cam, _has_aud

    def _refuse_media_off(self, media: str, reason: str) -> None:
        """§3a (#1806 PR 2b-i): a connect that requires media refuses a FORCED ``no_media`` at its decision, before any
        SDK handle exists, so nothing is released daemon-wide (a configured one is refused at :meth:`connect` entry)."""
        if self._media_required_now and media == "no_media":
            raise DeviceMediaUnavailable(
                f"robot {self._robot_id!r}: this run requires the robot's camera, but this connect would go without it "
                f"({reason}); drop --require-media to run without the camera"
            )

    def _require_live_camera(self, media: str) -> None:
        """§3a postcondition and liveness (safety delta-5 G1, delta-6 H1, delta-7 N7-2), for ``media_required`` only.

        The SDK also picks NO_MEDIA unforced (the daemon reports ``no_media``), and a camera can be constructed but
        dead (LOCAL's ``open()`` waits up to 2 s for a first frame and returns either way; a WebRTC producer whose
        video never flows only reaches PLAYING). So the handle must have a camera, and ``media.get_frame()`` must
        return a frame within :data:`CAMERA_LIVENESS_DEADLINE_S`; any exception from it counts as no camera. Runs
        before CONNECTED and before the motion latch clears; the raise takes the connect's normal cleanup.
        Residuals, stated: liveness is checked at connect only, and the deadline is checked between polls, so it
        holds only while ``get_frame()`` itself returns (the SDK's GStreamer pull is bounded at 20 ms; a plugin
        camera whose read blocks would hold the connect). Only the camera is checked, never the microphone.
        """
        if not self._media_required_now:
            return
        has_camera = media != "no_media" and self._media_devices()[0]
        media_manager = getattr(self._mini, "media", None)
        if not has_camera or media_manager is None:
            raise DeviceMediaUnavailable(
                f"robot {self._robot_id!r}: the session came up without a camera (media_backend {media!r}); "
                "this run requires it (drop --require-media to run without the camera)"
            )
        deadline = time.monotonic() + CAMERA_LIVENESS_DEADLINE_S
        while True:
            try:
                frame = media_manager.get_frame()
            except Exception as e:  # noqa: BLE001 - re-raised typed: any failure is "no live camera" (N7-2)
                raise DeviceMediaUnavailable(
                    f"robot {self._robot_id!r}: reading a camera frame failed ({type(e).__name__}: {e}); "
                    "this run needs a live camera"
                ) from e
            if frame is not None:
                return
            if time.monotonic() >= deadline:
                raise DeviceMediaUnavailable(
                    f"robot {self._robot_id!r}: the camera gave no frame within {CAMERA_LIVENESS_DEADLINE_S:.0f} s; "
                    "this run requires a live camera (drop --require-media to run without the camera)"
                )
            time.sleep(_CAMERA_LIVENESS_POLL_S)

    def _refuse_lost_streams(self, media: str) -> None:
        """D19 (#1806 PR 1c): a pinned RECONNECT that connected but came back without a camera or microphone stream
        the run had raises :class:`~maxim.exceptions.DeviceMediaUnavailable`, and the run ends (D16 extended past
        the pre-connect check). Runs after the session's identity check and before the motion latch clears; the
        raise goes through :meth:`_connect_pinned`'s cleanup. A first connect, or a ``connect()`` after a
        deliberate ``disconnect()``, is not held to it.
        """
        had_cam, had_aud = self._streams_required_on_reconnect
        if not (had_cam or had_aud):
            return
        has_cam, has_aud = self._media_devices() if media != "no_media" else (False, False)
        lost = [
            n for n, had, has in (("camera", had_cam, has_cam), ("microphone", had_aud, has_aud)) if had and not has
        ]
        if lost:
            raise DeviceMediaUnavailable(
                f"pinned robot {self._robot_id!r}: the reconnect came back without its {' and '.join(lost)} "
                f"(media_backend {media!r}); the run stops rather than continue without it (D19)"
            )

    def _connect_pinned(self, timeout: float) -> bool:
        """The §4.3 sequence for an entry that pins ``hardware_id:``; ``True`` or a typed raise, never ``False``.

        Every failure is a :class:`~maxim.exceptions.DeviceConnectRefused` subclass: an identity failure as itself,
        anything else (a raw SDK ``ConnectionError``/``TimeoutError``, a Wi-Fi blip) wrapped as
        :class:`~maxim.exceptions.DeviceUnreachable` ``from`` it, so the §4.5 reconnect sees it typed. The cleanup
        is :meth:`_fail_connect`. After a divergence :meth:`_diverged` has already dropped the handle, so
        ``_fail_connect`` finds no handle to re-acquire media on: the other daemon's media is never touched.
        """
        try:
            self._connect_pinned_steps(self._expected_identity, timeout)
            return True
        except DeviceConnectRefused as e:
            logger.error("Refused to connect pinned robot %s: %s", self._robot_id, e)
            self._fail_connect(str(e))
            raise
        except OptionalDependencyError as e:
            # A missing SDK is a local setting: typed (exit 2) with the optional-deps message and its fix hint intact,
            # chained to the original (reviews A2, D2E4), so the CLI needs no OptionalDependencyError branch.
            missing = DeviceLocalRefused(str(e))  # no robot could pass it (review DA2-1)
            logger.error("Refused to connect pinned robot %s: %s", self._robot_id, missing)
            self._fail_connect(str(missing))
            raise missing from e
        except Exception as e:  # noqa: BLE001 - wrapped typed and re-raised, never swallowed (§4.3 step 4)
            refused = DeviceUnreachable(f"connecting pinned robot {self._robot_id!r} failed: {type(e).__name__}: {e}")
            logger.error("%s", refused)
            self._fail_connect(str(refused))
            raise refused from e

    def _connect_pinned_steps(self, pin: DevicePin, timeout: float) -> None:
        """Steps 1-3 in order; raises on the first that refuses. See :meth:`_connect_pinned`."""
        from maxim.utils.optional_deps import require_optional_dependency

        sdk = require_optional_dependency("reachy_mini", feature="a pinned Reachy Mini connect")
        era = self._sdk_era_refusal()
        if era is not None:  # the local SDK's era, whatever robot answers: DeviceLocalRefused (review DA2-1)
            raise DeviceLocalRefused(era)
        dial, local_link, dial_mode = self._pinned_link(pin, timeout)
        outcome = reachy_identity.probe_candidates(
            pin, dial, local_link=local_link, robot_id=self._robot_id, timeout=timeout
        )
        proxy = reachy_identity.proxy_refusal(str(outcome.address))
        if proxy is not None:
            raise proxy
        media = self._pinned_media(pin, outcome, local_link=local_link, timeout=timeout)
        media, outcome = self._reacquire_carried_release(media, outcome)  # E2, after every no_media decision
        self._warn_if_media_already_released(outcome.media_released, outcome.address, media_backend=media)
        snapshot = self._media_released_by_connect  # after E2; restored, never re-acquired, on a divergence
        self._resolved_host = outcome.address
        logger.info(
            "Connecting to pinned Reachy Mini %s at %s (mode=%s, media=%s, hardware_id=%s)",
            self._robot_name,
            outcome.address,
            dial_mode,
            media,
            pin,
        )
        self._mini = sdk.ReachyMini(
            robot_name=self._robot_name,
            host=outcome.address,  # the verified literal, never a name the SDK would re-resolve (A9)
            port=reachy_probe.DAEMON_PORT,
            connection_mode=dial_mode,
            media_backend=media,
            timeout=timeout,
            automatic_body_yaw=False,
        )
        self._media_released_by_connect = self._connect_released_media(outcome.media_released)
        self._verify_session(pin, outcome, snapshot=snapshot, timeout=timeout, local_link=local_link)  # step 3
        self._verified_identity = pin
        if not local_link:  # the session-verified literal becomes this identity's second candidate (§4.2)
            device_state.record_last_good(pin, str(outcome.address))
        self._refuse_lost_streams(media)  # D19: before the latch clears, so nothing moves on a blind reconnect
        self._require_live_camera(media)  # §3a: after the session is verified, so frames come from the pinned robot
        self._assert_auto_yaw_off()
        self._probe_state_shape()
        self._clear_latch_after_connect()
        self._finish_connect(media)

    def _pinned_link(self, pin: DevicePin, timeout: float) -> tuple[reachy_probe.DialTarget, bool, str]:
        """``(probe target, local link, SDK connection_mode)`` for a pinned entry; starts the SSH tunnel if it has one.

        A tunnel entry and an UNPROVEN ``localhost_only`` entry (a manual SSH tunnel) dial ``127.0.0.1`` in
        ``network`` mode; only an entry that passes the onboard proof (:func:`~maxim.hardware.reachy.identity.
        onboard_proven`) dials ``localhost_only`` and may use LOCAL media (§4.3 step 1, G2). A networked entry
        dials the probe's verified IPv4 literal in ``network`` mode; ``auto`` is forced to ``network``. Its address
        is ``host:``, else ``hostname:`` (``probe.dial_target``); with neither the connect is refused, since the daemon
        name never chooses where a pinned robot is looked for (§4.2; #1806 PR 1c).
        """
        if self._tunnel:
            if not self._host:
                raise DeviceConfigRefused("tunnel: true needs host: (the robot's IP or SSH target)")
            if self._tunnel_port_taken():  # a local listener is a setting, not a flaky robot (review DE5)
                raise DeviceConfigRefused(_TUNNEL_PORT_TAKEN)
            if not self._start_ssh_tunnel(timeout=min(timeout, 10.0)):
                raise DeviceUnreachable(f"the SSH tunnel to {self._host} did not open localhost:8000")
            loopback = reachy_identity.first_candidate(
                host=None, hostname=None, local_link=True, robot_id=self._robot_id
            )
            return loopback, True, "network"
        if self._connection_mode == "localhost_only":
            self._proven_onboard, refused = reachy_identity.onboard_media(pin, self._media_backend)
            if refused is not None:
                raise refused
            loopback = reachy_identity.first_candidate(
                host=None, hostname=None, local_link=True, robot_id=self._robot_id
            )
            return loopback, True, ("localhost_only" if self._proven_onboard else "network")
        dial = reachy_identity.first_candidate(
            host=self._host, hostname=self._hostname, local_link=False, robot_id=self._robot_id
        )
        return dial, False, "network"

    def _pinned_media(
        self, pin: DevicePin, outcome: reachy_probe.ProbeOutcome, *, local_link: bool, timeout: float
    ) -> str:
        """The media backend THIS pinned connect uses: the configured one, or ``no_media`` forced (§4.2, §4.3 step 1).

        ``ReachyMini.__init__`` opens WebRTC to the status ``wlan_ip`` (signalling on :8443, ``"localhost"`` when it
        is ``None``) and calls ``camera.open()`` before step 3 can run, so the media target must already be the
        verified robot. In order:

        - ``no_media`` configured, or a proven-onboard entry (the host's camera IS the robot's): as configured;
        - any proxy configured at all (``identity.media_proxy_reason``): forced, since the media signaller cannot be
          asked about proxies;
        - ``wlan_ip`` ``None``: forced (E4: signalling would go to THIS host);
        - ``wlan_ip`` equal to the dialled literal on a networked entry: as configured;
        - otherwise (``wlan_ip`` differs, or a tunnel, whose media bypasses it): a REST re-probe at ``wlan_ip``
          (``probe_daemon`` + ``identity.pinned_refusal``: same pin, sim off, a unicast IPv4) keeps the media; a
          failed one forces it off (#1806 PR 1b-ii).

        A forced ``no_media`` is for this connect only (``self._media_backend`` is never rewritten) and releases the
        daemon's camera for every client of that robot (E5), which the WARNING says. On a RECONNECT of a controller
        whose previous connection had media, a forced ``no_media`` raises ``DeviceMediaUnavailable`` instead (owner
        decision D16): the run stops rather than continue blind, and nothing is released.
        """
        media = self._media_backend
        if media == "no_media" or self._proven_onboard:
            return media
        reason = reachy_identity.media_proxy_reason()
        if reason is None and outcome.wlan_ip is None:
            reason = "the daemon reports no wlan_ip, so the camera stream would be signalled from THIS host"
        if reason is None and (local_link or outcome.wlan_ip != outcome.address):
            reason = self._wlan_ip_refusal(pin, str(outcome.wlan_ip), timeout=timeout)
        if reason is None:
            return media
        return self._forced_no_media(media, reason, str(outcome.address))

    def _wlan_ip_refusal(self, pin: DevicePin, wlan_ip: str, *, timeout: float) -> str | None:
        """Why the media target ``wlan_ip`` is not provably the pinned robot, or ``None`` (the re-probe passed).

        The SDK signals to the RAW ``wlan_ip`` string (GStreamer resolves it again), so that string itself must be
        a canonical unicast IPv4 literal before anything is probed (reviews E2/A2), which the probe then dials as is:
        a name such as ``reachy-mini.local`` that anyone on the LAN can answer is refused. On a
        RECONNECT a network failure at ``wlan_ip`` is a blip, not proof: it raises ``DeviceUnreachable`` and is
        retried (owner decision D16′); only a definite answer (another pin, the sim flags, a bad address) is.
        """
        hygiene = reachy_identity.dial_address_refusal(wlan_ip, local_link=False)
        if hygiene is not None:
            return f"the media target wlan_ip is not a robot address ({hygiene})"
        again = reachy_probe.probe_daemon(wlan_ip, deadline_s=min(timeout, 5.0))
        refused = reachy_identity.pinned_refusal(again, pin, local_link=False, robot_id=self._robot_id)
        if refused is None:
            refused = reachy_identity.proxy_refusal(wlan_ip)
        if refused is None:
            logger.info("Pinned robot %s: media target wlan_ip %s re-probed and verified", self._robot_id, wlan_ip)
            return None
        if self._media_required_on_reconnect and isinstance(refused, DeviceUnreachable):
            raise DeviceUnreachable(f"pinned robot {self._robot_id!r}: the media target wlan_ip {wlan_ip}: {refused}")
        return f"the media target wlan_ip {wlan_ip} did not verify as the pinned robot ({refused})"

    def _forced_no_media(self, media: str, reason: str, address: str) -> str:
        """``no_media`` for this connect, with the E5 WARNING; ``DeviceMediaUnavailable`` on a reconnect (D16), or
        when this connect requires media (§3a), before anything is released."""
        self._refuse_media_off("no_media", reason)
        if self._media_required_on_reconnect:
            raise DeviceMediaUnavailable(
                f"pinned robot {self._robot_id!r}: the reconnect would lose its media, the camera or microphone the run "
                f"had ({reason}); the run stops rather than continue without it (D16)"
            )
        logger.warning(
            "Pinned robot %s: media_backend %r forced to no_media for this connect (%s). no_media releases the "
            "camera and the robot microphone daemon-wide, for every client of this robot, until "
            "POST http://%s:8000/api/media/acquire.",
            self._robot_id,
            media,
            reason,
            address,
        )
        return "no_media"

    def _reacquire_carried_release(
        self, media: str, outcome: reachy_probe.ProbeOutcome
    ) -> tuple[str, reachy_probe.ProbeOutcome]:
        """E2: undo a media release this controller carries from an earlier connect before a connect that wants media.

        Runs only after step 1 passed and after every no_media decision (safety delta-4 F1), at the verified literal
        (through the tunnel for a tunnel entry), never at connect entry. ``POST /api/media/acquire`` directly
        (``fetch_url(..., strict=True)``: never a proxy). A 2xx clears the carried ownership and records the
        pre-connect state as ``media_released: False``, so a later SDK release is classed as ours, not another
        client's (N1). Any failure keeps the ownership and takes ``no_media`` for this connect (or D16's stop).
        """
        if media == "no_media" or not self._media_released_by_connect:
            return media, outcome
        from maxim.utils import http as maxim_http

        url = f"http://{outcome.address}:{reachy_probe.DAEMON_PORT}{MEDIA_ACQUIRE_PATH}"
        try:
            maxim_http.fetch_url(
                url, method="POST", timeout=5.0, deadline_s=5.0, address_policy="private", strict=True
            )  # raises on a non-2xx (HTTPClientError / HTTPServerError carry the status)
        except (maxim_http.HTTPTimeout, maxim_http.HTTPConnectionError) as e:
            # never answered: a blip, not proof (D16′). A reconnect retries it; a first connect goes without media.
            if self._media_required_on_reconnect:
                raise DeviceUnreachable(f"pinned robot {self._robot_id!r}: re-acquiring its media: {e}") from e
            reason = f"the media this controller released earlier could not be re-acquired ({e})"
        except maxim_http.HTTPError as e:
            reason = f"the daemon refused to re-acquire the media this controller released earlier ({e})"
        else:
            self._media_released_by_connect = False
            return media, dataclasses.replace(outcome, media_released=False)
        logger.warning("Re-acquiring the carried media release at %s failed: %s", outcome.address, reason)
        return self._forced_no_media(media, reason, str(outcome.address)), outcome

    def _verify_session(
        self, pin: DevicePin, rest: reachy_probe.ProbeOutcome, *, snapshot: bool, timeout: float, local_link: bool
    ) -> None:
        """§4.3 step 3: the SDK session itself must report the pin, immediately after ``ReachyMini(`` returns.

        A timeout, or a session that reports no identity, is most likely the pinned daemon itself (a slow link, an
        old daemon), so REST is re-probed at the literal (D2): the same pin (and, for "no identity", the session's
        own version/wlan_ip/state equal to step 1's) is our own robot, which takes the normal cleanup; anything else
        is a divergence. A session that reports another id or a simulation is a divergence outright: REST said the
        pin, so REST and the session reached different daemons.
        """
        address = str(rest.address)
        try:
            session = reachy_identity.session_outcome(self._mini, address=address, timeout_s=min(timeout, 5.0))
        except Exception as e:  # noqa: BLE001 - classified by the REST re-probe below, never swallowed (review E4)
            logger.warning("Reading the SDK session's status failed (%s: %s): re-probing REST", type(e).__name__, e)
            self._session_unconfirmed(pin, rest, None, snapshot=snapshot, local_link=local_link)
        failure = reachy_probe.identity_failure(session, pin)
        if failure is None:
            return
        if failure[0] == "unreported":
            self._session_unconfirmed(pin, rest, session, snapshot=snapshot, local_link=local_link)
        self._diverged(rest, session, failure[1], snapshot=snapshot)

    def _session_unconfirmed(
        self,
        pin: DevicePin,
        rest: reachy_probe.ProbeOutcome,
        session: reachy_probe.ProbeOutcome | None,
        *,
        snapshot: bool,
        local_link: bool,
    ) -> NoReturn:
        """No identity from the session (``session`` is ``None`` when its read failed): re-probe REST, classify, raise."""
        again = reachy_probe.probe_daemon(str(rest.address), deadline_s=5.0)
        ours = reachy_identity.pinned_refusal(again, pin, local_link=local_link, robot_id=self._robot_id) is None and (
            session is None or reachy_identity.same_daemon(session, rest)
        )
        if not ours:
            why = "no status read from the SDK session" if session is None else "the session reported no hardware_id"
            self._diverged(
                rest, session, f"{why}, and the re-probe did not confirm the pinned daemon", snapshot=snapshot
            )
        if session is None:
            raise DeviceUnreachable(
                f"pinned robot {self._robot_id!r}: no status could be read from the SDK session at {rest.address}, so "
                "its identity is unconfirmed (REST still reports the pin: likely a slow link)"
            )
        raise DeviceIdentityUnreported(
            f"pinned robot {self._robot_id!r}: identity not reported by the SDK session at {rest.address} "
            "(REST reports the pin)"
        )

    def _diverged(
        self,
        rest: reachy_probe.ProbeOutcome,
        session: reachy_probe.ProbeOutcome | None,
        reason: str,
        *,
        snapshot: bool,
    ) -> NoReturn:
        """REST and the SDK session reached different daemons: clean up without touching that daemon's media. Raises.

        The recorded media ownership came from the OTHER daemon's REST pre-state, so it is not trusted: no
        re-acquire and no release on the session's daemon (re-acquiring could steal a deliberate release; a
        leftover release is undone with one command). In this order: close the media manager, drop the handle,
        restore the pre-connect ownership snapshot, stop the tunnel. The ERROR names what that daemon received.
        """
        mini = self._mini
        media = getattr(mini, "media", None)
        close = getattr(media, "close", None)
        if callable(close):
            try:
                close()
            except Exception as e:  # noqa: BLE001 - reported; the divergence cleanup goes on
                logger.warning("Closing the media manager after a divergence raised: %s", e)
        released = getattr(mini, "media_released", None) is True
        self._drop_handle()
        self._media_released_by_connect = snapshot
        self._stop_ssh_tunnel()
        other = (session.wlan_ip if session is not None else None) or rest.address
        message = (
            f"pinned robot {self._robot_id!r}: REST at {rest.address} reported hardware_id {self._expected_identity} "
            f"but the SDK session did not ({reason}). That daemon (wlan_ip {other}) received "
            "SetAutomaticBodyYaw(False)"
            + (" and a media release (POST /api/media/release)" if released else "")
            + f"; to restore its camera: POST http://{other}:8000/api/media/acquire"
        )
        logger.error("%s", message)
        self._update_state(connection_state=RobotConnectionState.ERROR, error_message=message)
        raise DeviceIdentityDivergence(message)

    def reconnect(self, timeout: float = 30.0, max_attempts: int = 3) -> bool:
        """The base reconnect, carrying whether the previous connection had media into its connects (D16).

        ``_connected_with_media`` is read here, before the reconnect's own ``disconnect``: a pinned reconnect that would
        come back without the media the run had raises ``DeviceMediaUnavailable`` (proof) or ``DeviceUnreachable`` (a
        network failure at ``wlan_ip``, retried; D16′). A deliberate ``connect()`` after ``disconnect()`` is a new
        connection and is not held to it.
        """
        self._streams_required_on_reconnect = self._connected_streams  # D16 and D19 both read it
        try:
            return super().reconnect(timeout=timeout, max_attempts=max_attempts)
        finally:
            self._streams_required_on_reconnect = (False, False)

    def stop_motion(self) -> None:
        """Latch and end any move at its next chunk, without disconnecting (#1499).

        Kept as a sleep's latch is: only a successful wake clears it, never a
        connect. A soft reconnect that connects after the stop would otherwise
        clear it, and a move could start before the reconnect re-latched.
        ``goto_sleep`` still runs (it latches anyway). The live teardown calls
        it after stopping the loop and closing the motor queue, so a body turn
        or a direct dispatch after a stop is refused too, not only a queued
        one. It reports the robot not awake.
        """
        self._stop(by_sleep=True)

    def _connect_released_media(self, media_released_before: bool | None) -> bool:
        """Whether the connect that just built ``self._mini`` released the daemon's media (#1704).

        SDK 1.8.3's ``no_media`` connect calls ``release_media()``, which is daemon-wide, and only the SDK's
        ``__exit__`` re-acquires. This controller owns the re-acquire only for a release it caused: the SDK
        handle reports ``media_released`` now, and the daemon reported ``media_released: false`` before the
        connect. A release someone else made stays theirs; an unknown pre-connect state is reported, never
        guessed. A release of this controller's whose re-acquire was never confirmed (a dead link on
        ``reconnect()``) carries over, so the daemon's ``media_released: true`` before this connect is still
        ours to undo.
        """
        if getattr(self._mini, "media_released", None) is not True:
            return False
        before = media_released_before  # the pre-connect probe's typed read; None = unknown
        if before is False or (before is True and self._media_released_by_connect):
            return True
        if before is True:
            logger.info("The daemon's media was released before this connect by another client: left to it (#1704).")
        if before is None:
            logger.warning(
                "The daemon's media is released after this connect, but its state before the connect is "
                "unknown (no /api/daemon/status read): this controller will not re-acquire it on disconnect. "
                "If no other client released it, POST /api/media/acquire to restore the camera (#1704)."
            )
        return False

    def _reacquire_media(self, *, during: str = "disconnect") -> None:
        """Re-acquire the daemon's media this controller's connect released (#1704), as the SDK's ``__exit__`` does.

        The SDK's ``acquire_media()`` POSTs ``/api/media/acquire`` (10 s timeout) and then rebuilds its media
        manager (a ``get_status`` of up to 5 s), so on a dead link this can block a disconnect for ~15 s, once.
        Ownership is cleared only when the SDK confirms the re-acquire; otherwise it carries over to the next
        connect (``_connect_released_media``), so a failed attempt on ``reconnect()`` is retried, not lost.
        """
        try:
            self._mini.acquire_media()
        except Exception as e:  # noqa: BLE001 - any SDK/transport failure: report it; ownership carries over
            logger.warning("acquire_media() raised during %s: %s", during, e)
        if getattr(self._mini, "media_released", None) is False:
            self._media_released_by_connect = False
            return
        logger.warning(
            "The daemon's media could not be confirmed re-acquired during %s: if GET /api/daemon/status "
            "shows media_released: true, every later camera client fails to connect until "
            "POST /api/media/acquire (#1704).",
            during,
        )

    def _drop_handle(self) -> None:
        """Close the SDK handle's WebSocket client and forget the handle and its stream wrappers (#1712).

        The controller is the handle's only long-lived holder (``Selfy.mini`` reads through ``self.mini``; the
        stream wrappers are dropped here), so it closes the client the SDK's ``__exit__`` would, rather than
        leave its thread to ``ReachyMini.__del__``, which runs only once no frame still holds the handle.
        ``client.disconnect()`` sets a stop event and closes the socket, so it is idempotent and never blocks,
        and ``__del__`` calling it again is harmless. ``media_manager.close()`` is NOT mirrored: the media
        lifecycle owner closes it, after stopping the speaker (#1435).
        """
        mini, self._mini = self._mini, None
        self._video_stream = None
        self._audio_stream = None
        self._resolved_host = None
        # A dropped handle is no longer the verified session (#1806 PR 1b): the registry's check reads this.
        self._verified_identity = DevicePin.UNPINNED
        self._proven_onboard = False
        close = getattr(getattr(mini, "client", None), "disconnect", None)
        if callable(close):
            try:
                close()
            except Exception as e:  # noqa: BLE001 - any SDK/transport failure: report it; the handle is gone anyway
                logger.warning("The SDK client's disconnect() raised: %s (#1712)", e)

    def _warn_if_media_already_released(
        self, media_released_before: bool | None, host: str | None, *, media_backend: str | None = None
    ) -> None:
        """Name the fix when the daemon's media is released before a connect that needs the camera (#1712).

        A ``no_media`` client that died without re-acquiring (SIGKILL, power loss on the client side) leaves
        the daemon released, and the SDK never re-acquires for a camera backend, so the media connect fails
        later with a bare ``Errno 61``. A ``no_media`` connect needs nothing and is not warned.
        """
        media = self._media_backend if media_backend is None else media_backend  # a pinned connect may force no_media
        if media_released_before is not True:
            return
        if str(media).lower() == "no_media":
            return
        logger.warning(
            "The daemon reports media_released: true before this connect (media_backend=%s): another client "
            "holds the camera, or a no_media client exited without re-acquiring it (e.g. killed). The camera "
            "connect will fail (Errno 61) until POST http://%s:8000/api/media/acquire (#1712).",
            media,
            host or "<robot>",
        )

    def disconnect(self) -> None:
        """Disconnect from the Reachy Mini."""
        # Latch (nothing new starts; connect clears it unless a sleep set it) and the stop
        # fence (5.1: a split in progress ends at its next chunk), as one step.
        self._stop(by_sleep=False)
        self._unsettled = None  # a reconnect starts from a fresh read (§12 item 18)
        self._auto_yaw_asserted = False
        # Before the tunnel stops: under tunnel=True the SDK client's host is the tunnel's 127.0.0.1 end (#1704).
        if self._mini is not None and self._media_released_by_connect:
            self._reacquire_media()
        if self._mini is None:
            self._stop_ssh_tunnel()
            return

        try:
            # Stop streams
            if self._video_stream:
                self._video_stream.stop()
            if self._audio_stream:
                self._audio_stream.stop()

        except Exception as e:
            logger.error("Error during disconnect: %s", e)

        finally:
            # The handle goes whatever the stream stops did (#1712: a handle kept past a raising stop would be
            # re-used by the next connect's failure path). Then the tunnel, which the client may still ride.
            self._drop_handle()
            # Again, after the swap (#1712): a chunk that timed out during the re-acquire or the stream stops
            # still held its handle, so it latched; from here on a timeout takes _run_move's dropped-handle branch.
            self._unsettled = None
            self._stop_ssh_tunnel()
            # A reconnect finds the robot wherever it is now — stale
            # commanded values from the previous connection must not
            # masquerade as its pose. In the finally block so a raising
            # stream stop cannot skip the clear (two-lens fold).
            self._forget_commanded()
            self._update_state(
                connection_state=RobotConnectionState.DISCONNECTED,
                is_awake=False,
                is_recording=False,
            )

        logger.info("Disconnected from Reachy Mini: %s", self._robot_name)

    # ─────────────────────────────────────────────────────────────────────────
    # Motion Control
    # ─────────────────────────────────────────────────────────────────────────

    # MotionTarget.method is the SDK-AGNOSTIC name (documented "minimum_jerk"). The
    # Reachy SDK's InterpolationTechnique enum spells it "minjerk" and REJECTS
    # anything else with a pydantic validation error — so passing target.method
    # straight through crashed EVERY controller-driven motion on SDK >= 1.5
    # (caught 2026-07-17 by the #397 hardware smoke, before which nothing exercised
    # this path on hardware). Translation is the controller's job — the abstract
    # MotionTarget must not know SDK spellings.
    #
    # Keyed by the CANONICAL name (hardware.controller.normalize_method). There is
    # no default: an unknown name is refused, never silently minjerk, and
    # ``cartoon`` is absent because it overshoots its target past any clamp (#1496).
    _METHOD_MAP = _SDK_METHODS

    @classmethod
    def _sdk_method(cls, method: str) -> str:
        """Map a MotionTarget.method name to the Reachy SDK's InterpolationTechnique value."""
        return sdk_method(method)

    # ── PHYSICAL workspace limits (radians) ──────────────────────────────
    # These are CAPABILITY limits, not style preferences — commanding past
    # them is what destroyed motors 2+3 (2026-08-07 hardware note: a pose
    # beyond physical capability made the motors glitch, the head snapped to
    # the opposite extreme, and the robot rotated itself off the table).
    # Sources: Reachy Mini SDK docs — roll/pitch ±40°, head yaw RELATIVE TO
    # BODY max 65°; body yaw ±160° matches the SEM motor backend's
    # _MAX_BODY_YAW_RAD. The clamp lives HERE, at the single dispatch point
    # every sanctioned caller routes through, so no caller can forget it.
    _MAX_HEAD_ROLL_RAD = 0.6981317007977318  # 40°
    _MAX_HEAD_PITCH_RAD = 0.6981317007977318  # 40°
    _MAX_HEAD_REL_YAW_RAD = 1.1344640137963142  # 65° head-relative-to-body
    _MAX_BODY_YAW_RAD = 2.792526803190927  # 160°

    def _clamp(self, value: float, limit: float, axis: str, clamped_axes: list[str]) -> float:
        """Clamp to ±limit; WARN + record the axis when the command exceeded it.

        A non-finite value is refused (#1496): ``abs(nan) > limit`` is False, so
        NaN would otherwise pass straight through to the SDK.
        """
        value = require_finite(axis, value)
        if abs(value) > limit:
            logger.warning(
                "goto_target: %s %.3f rad exceeds physical limit ±%.3f — clamping "
                "(a pose beyond capability is the motor-destruction failure class)",
                axis,
                value,
                limit,
            )
            clamped_axes.append(axis)
            return limit if value > 0 else -limit
        return value

    def _forget_commanded(self, *axes: str) -> None:
        """Drop retained commanded values (all of them when no axes given).

        Call after any motion the stash did not see (look_at_pixel, wake_up,
        goto_sleep) so the next goto_target fill-in re-seeds the dropped
        axes from the readback ONCE. A one-shot seed absorbs at most one
        step of achieved-vs-commanded bias; RE-USING the readback on every
        command is the F1 ratchet this stash exists to prevent.
        """
        with self._motion_lock:
            if not axes:
                self._last_commanded.clear()
            else:
                for axis in axes:
                    self._last_commanded.pop(axis, None)

    def request_abort(self) -> None:
        """Stop any move in progress at its next chunk boundary, without latching (#1499 5.1, the stop fence).

        Increments the abort generation. A dispatch records the generation
        before it waits for the lock and checks it before every chunk, so a
        dispatch waiting behind a stop, or a split that is mid-way, ends
        ``cancelled``. ``goto_sleep`` and ``disconnect`` do not call this: they
        use ``_stop``, which also sets the stop latch in the same locked step.
        This is the generation-only stop, for a caller that wants the current
        move to end but the next command to run.
        """
        with self._abort_lock:
            self._abort_gen += 1

    def goto_target(self, target: MotionTarget) -> MotionOutcome:
        """Move robot to target pose (#1499: fresh readback, rate cap, neck-path split).

        Args:
            target: Target pose specification.

        Returns:
            A ``MotionOutcome``, truthy iff the whole move completed. A refusal
            carries its ``kind`` and ``reason`` and moves nothing.
        """
        if self._mini is None or not self.is_connected():
            return MotionOutcome.refused("error", "the robot is not connected")
        if self._stop_latched:
            return _STOPPED
        gen = self._abort_gen
        # Bounded (delta N5): a dispatch behind a long move returns "motor busy"
        # instead of waiting without limit (the bound covers the wait only).
        if not self._motion_lock.acquire(timeout=MOTION_LOCK_WAIT_S):
            return MotionOutcome.refused("cancelled", "motor busy")
        try:
            # Owner, 2026-11-01 (PR 3): re-assert before each discrete move, since a second SDK client can turn the
            # daemon-wide setting back on; look_at_pixel's tracking stream relies on the last assertion instead.
            if not self._assert_auto_yaw_off():
                return MotionOutcome.refused("reference", "automatic_body_yaw could not be asserted off")
            return self._goto_target_locked(target, gen=gen)
        except Exception as e:
            logger.error("Motion command failed: %s", e)
            return MotionOutcome.refused(
                "ik" if mp.names_ik_failure(str(e)) else "error", f"motion command failed: {e}"
            )
        finally:
            self._motion_lock.release()

    def _goto_target_locked(self, target: MotionTarget, *, gen: int, start: mp.Pose | None = None) -> MotionOutcome:
        """Body of goto_target; runs under ``_motion_lock``. Phases (5.1): read, divergence, compose, then move.

        THE HEAD-FRAME RULE (CLAUDE.md invariant). The SDK's head pose is WORLD
        frame and sits above body_yaw in the kinematic chain: ``head=None``
        counter-rotates the head while the body turns, and a body-relative yaw
        sent as world pins the head at the wrong angle. So every dispatch ships a
        world head matrix composed as ``Rz(body) · R_rel``.
        """
        if self._abort_gen != gen:
            return MotionOutcome.refused("cancelled", "a stop was requested before the move started")
        if self._stop_latched:
            return _STOPPED
        try:
            if start is None:
                start = self._fresh_readback()
            self._require_settled(start)
            self._check_divergence(target, start)
            clamped: list[str] = []
            composed = self._compose(target, start, clamped)
        except MotionRefused as e:
            logger.warning("goto_target refused (%s): %s", e.kind, e.reason)
            return MotionOutcome.refused(e.kind, e.reason)
        if composed is None:
            if not mark_motion_accepted():  # a no-op is accepted like any dispatch, so a cancel is honoured
                return MotionOutcome.refused("cancelled", "cancelled before the move started")
            return MotionOutcome(ok=True, reason="nothing to move", duration_s=0.0)
        pose, axes, body_commanded = composed
        return self._run_move(
            start,
            pose,
            requested=target.duration,
            method=target.method,
            policy=target.duration_policy,
            gen=gen,
            body_commanded=body_commanded,
            final_axes=axes,
            clamped=clamped,
            translation_body_frame=self._body_frame_translation(target),
        )

    # ── 5.1 phase 1: the fresh readback (R1, O3) ──────────────────────────────

    def _get_state_full(self) -> Any:
        """``GET /api/state/full`` from the daemon this controller connected to; JSON or ``MotionRefused``.

        Through ``maxim_http.fetch_url`` (as ``reachy_probe.read_daemon_status`` does) with a
        private address policy. The deadline is the whole read's budget (#1706):
        httpx has no whole-request timeout, so every phase it does time (the pool
        wait, the connect, each write and each socket read) may use the whole
        deadline, and the elapsed-time check on return is what bounds the
        reference's age: a read that succeeds is never older than the deadline.

        A read that FAILS can block for longer, because the phases run one after
        another: about 3-4x the deadline before the first byte (pool, connect,
        write, read; ~0.3-0.4 s on the LAN, ~0.9-1.2 s tunnelled, doubled by
        ``_fresh_readback(retry=True)``), plus an untimed DNS lookup when the host
        is a name, and a body trickled out in small pieces is bounded only by
        each piece. Every such read is refused on return. Before #1706 each
        phase got a third of the deadline (~1x before the first byte). One read,
        no retry: ``_fresh_readback(retry=True)`` owns the single retry.
        """
        from maxim.utils import http as maxim_http

        host = self._resolved_host
        if not host:
            raise MotionRefused("reference", "no daemon host to read the pose from")
        tunnelled = self._link_is_tunnelled()
        deadline = FRESH_READ_DEADLINE_TUNNEL_S if tunnelled else FRESH_READ_DEADLINE_S
        started = time.monotonic()
        try:
            resp = maxim_http.fetch_url(
                f"http://{host}:8000/api/state/full?{_STATE_FULL_QUERY}",
                timeout=maxim_http.TimeoutPolicy(connect_s=deadline, read_s=deadline, pool_s=deadline),
                address_policy="private",
                strict=True,  # #1806 PR 0: the reference every move starts from never travels through a proxy
            )
        except Exception as e:  # noqa: BLE001 - any transport failure is a missing reference
            raise MotionRefused("reference", f"fresh readback failed: {e}") from e
        elapsed = time.monotonic() - started
        logger.debug("fresh readback: %.1f ms (deadline %.0f ms)", elapsed * 1000, deadline * 1000)
        if elapsed > deadline:
            raise MotionRefused(
                "reference", f"fresh readback took {elapsed * 1000:.0f} ms (deadline {deadline * 1000:.0f} ms)"
            )
        if resp.status != 200:
            raise MotionRefused("reference", f"fresh readback returned HTTP {resp.status}")
        try:
            return resp.json()
        except ValueError as e:
            raise MotionRefused("reference", f"fresh readback is not JSON: {e}") from e

    def _fresh_readback(self, *, retry: bool = False) -> mp.Pose:
        """The pose every check starts from (R1, R2), or ``MotionRefused("reference")``.

        ``retry``: one more read when ``_get_state_full`` fails (the transport, the
        deadline, a non-200 status, a body that is not JSON, a missing host) on
        the reads between chunks and after the last chunk. A read that parses but
        says torque-off or impossible, or has the wrong shape, is never retried.
        """
        if self._automatic_body_yaw or not self._auto_yaw_asserted:
            # O6: with the daemon moving the body behind us, no readback-based check describes what the motors do.
            raise MotionRefused(
                "reference", "automatic_body_yaw is not asserted off, so the daemon may rotate the body"
            )
        try:
            data = self._get_state_full()
        except MotionRefused as first:
            if not retry:
                raise
            logger.debug("fresh readback failed (%s); retrying once", first.reason)
            data = self._get_state_full()
        pose, control_mode = mp.parse_full_state(data)
        return self._checked_pose(pose, control_mode)

    def read_body_yaw(self) -> float:
        """The body yaw from the fresh daemon readback (R1), never the WS mirror (#1499 5.8)."""
        return self._fresh_readback(retry=True).body

    def _checked_pose(self, pose: mp.Pose, control_mode: str) -> mp.Pose:
        """A parsed readback that moves may start from: torque on and nothing impossible (R1, R2)."""
        if control_mode != "enabled":
            raise MotionRefused("reference", f"motor torque is not enabled (control_mode={control_mode})")
        # R2: an impossible body or neck value is refused (world yaw is never
        # bounded: body 160° plus neck 65° legitimately reaches 225°).
        if abs(pose.body) > self._MAX_BODY_YAW_RAD + _IMPOSSIBLE_MARGIN_RAD:
            raise MotionRefused("reference", f"fresh readback body_yaw {math.degrees(pose.body):.0f}° is impossible")
        twist = mp.neck_twist(pose.head, pose.body)
        if abs(twist) > self._MAX_HEAD_REL_YAW_RAD + _IMPOSSIBLE_MARGIN_RAD:
            raise MotionRefused("reference", f"fresh readback neck twist {math.degrees(twist):.0f}° is impossible")
        return pose

    def _require_settled(self, start: mp.Pose) -> None:
        """After an SDK timeout the daemon may still be moving: refuse until it has settled (5.1, delta N4)."""
        unsettled = self._unsettled
        if unsettled is None:
            return
        target, anchor, anchor_t = unsettled
        if self._pose_distance(start, target) <= _SETTLED_NEAR_RAD:
            self._unsettled = None
            return
        now = time.monotonic()
        if anchor is not None and anchor_t is not None and self._pose_distance(start, anchor) <= _SETTLED_STABLE_RAD:
            if now - anchor_t >= _SETTLED_STABLE_S:
                self._unsettled = None  # the move ended somewhere else
                return
        else:
            self._unsettled = (target, start, now)
        raise MotionRefused("reference", "the last move timed out and the robot has not settled yet")

    @staticmethod
    def _pose_distance(a: mp.Pose, b: mp.Pose) -> float:
        """The largest per-axis difference between two poses, radians (body, world head geodesic, antennas)."""
        dist = max(abs(a.body - b.body), mp.geodesic(a.head, b.head))
        if a.antennas is not None and b.antennas is not None:
            dist = max(dist, *(abs(x - y) for x, y in zip(a.antennas, b.antennas, strict=True)))
        return dist

    # ── 5.1 phase 2: divergence (decision 3) ─────────────────────────────────

    def _check_divergence(self, target: MotionTarget, start: mp.Pose) -> None:
        """Refuse when a retained axis (or the body stash) disagrees with the readback; forget that axis.

        Retained axes are the head axes this command leaves unspecified, which
        the stash fills. Relative yaw is compared through R_rel (R3).
        """
        stash = self._last_commanded
        roll, pitch, rel = mp.euler_xyz(mp.relative_rotation(start.head, start.body))
        checks = []
        if target.head_roll is None and "head_roll" in stash:
            checks.append(("head_roll", stash["head_roll"], roll))
        if target.head_pitch is None and "head_pitch" in stash:
            checks.append(("head_pitch", stash["head_pitch"], pitch))
        if target.head_yaw is None and "head_rel_yaw" in stash:
            checks.append(("head_rel_yaw", stash["head_rel_yaw"], rel))
        if "body_yaw" in stash:
            checks.append(("body_yaw", stash["body_yaw"], start.body))
        self._warn_commanded_vs_achieved(checks)
        diverged = [
            f"{axis} {math.degrees(_wrap(commanded - achieved)):+.1f}°"
            for axis, commanded, achieved in checks
            if abs(_wrap(commanded - achieved)) > _STASH_DIVERGENCE_REFUSE_RAD
        ]
        if diverged:
            self._forget_commanded(*(d.split(" ", 1)[0] for d in diverged))
            raise MotionRefused(
                "reference",
                f"the readback diverges from the last command ({', '.join(diverged)}); "
                "the stale axis is forgotten, so the next command reads it back",
            )

    # ── 5.1 phase 3: compose against the readback body and the stash-filled head axes ──

    def _compose(
        self, target: MotionTarget, start: mp.Pose, clamped: list[str]
    ) -> tuple[mp.Pose, tuple[float, float, float], bool] | None:
        """(target pose, (roll, pitch, rel_yaw), body commanded?) — None when nothing is asked to move.

        Unspecified head axes fill from the last COMMANDED value, never the
        readback (the H1 F1 ratchet: filling from the readback integrates any
        achieved-vs-commanded bias). The readback seeds an axis only when the
        stash has none. The body composes against the READBACK, never the stash
        (R1): the stash is only checked for divergence.
        """
        head_requested = any(x is not None for x in (target.head_roll, target.head_pitch, target.head_yaw))
        antennas = self._compose_antennas(target, start, clamped)
        stash = self._last_commanded
        roll0, pitch0, rel0 = mp.euler_xyz(mp.relative_rotation(start.head, start.body))
        if not head_requested and target.body_yaw is None:
            if antennas is None:
                return None
            # Antennas only: the head holds where the readback has it (composing it
            # would reset its translation), and the stash keeps what it had.
            held = (stash.get("head_roll", roll0), stash.get("head_pitch", pitch0), stash.get("head_rel_yaw", rel0))
            return mp.Pose(start.head, start.body, antennas), held, False
        body_commanded = target.body_yaw is not None
        body = (
            self._clamp(target.body_yaw, self._MAX_BODY_YAW_RAD, "body_yaw", clamped)
            if target.body_yaw is not None
            else start.body
        )

        def pick(value: float | None, key: str, readback: float) -> float:
            if value is not None:
                return value
            return stash.get(key, readback)

        # Clamp in the BODY-RELATIVE frame, where the 65° neck limit lives.
        rel = self._clamp(
            pick(target.head_yaw, "head_rel_yaw", rel0), self._MAX_HEAD_REL_YAW_RAD, "head_yaw (body-relative)", clamped
        )
        roll = self._clamp(pick(target.head_roll, "head_roll", roll0), self._MAX_HEAD_ROLL_RAD, "head_roll", clamped)
        pitch = self._clamp(
            pick(target.head_pitch, "head_pitch", pitch0), self._MAX_HEAD_PITCH_RAD, "head_pitch", clamped
        )
        translation = self._body_frame_translation(target)
        world_t = None if translation is None else mp.rz(body) @ translation
        head = mp.compose_head(roll, pitch, rel, body, world_t)
        return mp.Pose(head, body, antennas), (roll, pitch, rel), body_commanded

    def _compose_antennas(self, target: MotionTarget, start: mp.Pose, clamped: list[str]) -> tuple[float, float] | None:
        """(right, left) antenna target in radians (the SDK's order), or None when neither is asked to move (5.4).

        A side not asked for holds its readback. The rate cap reads the antenna
        delta from the readback, so a move with no antenna readback is refused
        rather than dispatched unchecked.
        """
        right, left = (target.extras.get(key) for key in ANTENNA_EXTRAS)
        if right is None and left is None:
            return None
        if start.antennas is None:
            raise MotionRefused("reference", "the fresh readback has no antenna positions, so the move is not checked")
        right0, left0 = start.antennas
        limit = ANTENNA_LIMIT_RAD
        return (
            self._clamp(right0 if right is None else right, limit, "antenna_right", clamped),
            self._clamp(left0 if left is None else left, limit, "antenna_left", clamped),
        )

    @staticmethod
    def _body_frame_translation(target: MotionTarget) -> np.ndarray | None:
        """The head translation a caller asked for, body frame, metres (``extras`` ``head_x/y/z``), or None.

        ``motion/movement.py::move_head`` carries its mm-scale nudges here when it
        delegates (5.4). Without them the head composes at zero translation, as
        it always has.
        """
        if not any(key in target.extras for key in HEAD_TRANSLATION_EXTRAS):
            return None
        return np.array([float(target.extras.get(key, 0.0)) for key in HEAD_TRANSLATION_EXTRAS])

    # ── 5.1 phases 4 and 5: plan every chunk, then move them one by one ───────

    def _plan(
        self,
        start: mp.Pose,
        pose: mp.Pose,
        *,
        requested: float,
        method: str,
        policy: str,
        translation_body_frame: Any = None,
    ) -> list[tuple[mp.Pose, float]]:
        """Every chunk and its duration, all checked before anything moves (R4, R5); or ``MotionRefused``."""
        if policy == "exact":
            # An explicit duration is never split: rate first (the whole move), then the path as one dispatch.
            duration = mp.resolve_duration(requested, mp.move_delta_deg(start, pose), method, "exact")
            sigma = mp.sigma_deg(start, pose)
            ok, worst = mp.neck_path_ok(start, pose)
            if sigma > mp.PATH_SIGMA_PREFILTER_DEG or not ok:
                raise MotionRefused(
                    "path",
                    f"this move would sweep the neck to {worst:.0f}° mid-path (world-yaw swing {sigma:.0f}°); "
                    "drop the explicit duration so it can be split, or move in smaller steps",
                )
            return [(pose, duration)]
        chunks = mp.plan_chunks(start, pose, translation_body_frame=translation_body_frame)
        shares = [requested] if len(chunks) == 1 else mp.share_durations(requested, start, chunks)
        planned = []
        previous = start
        for chunk, share in zip(chunks, shares, strict=True):
            planned.append((chunk, mp.resolve_duration(share, mp.move_delta_deg(previous, chunk), method, "at_least")))
            previous = chunk
        return planned

    def _run_move(
        self,
        start: mp.Pose,
        pose: mp.Pose,
        *,
        requested: float,
        method: str,
        policy: str,
        gen: int,
        body_commanded: bool,
        final_axes: tuple[float, float, float] | None = None,
        clamped: list[str] | None = None,
        translation_body_frame: Any = None,
    ) -> MotionOutcome:
        """Plan, then dispatch each chunk: abort check, re-check, last mile, SDK call, stash write (5.1)."""
        try:
            planned = self._plan(
                start,
                pose,
                requested=requested,
                method=method,
                policy=policy,
                translation_body_frame=translation_body_frame,
            )
        except MotionRefused as e:
            logger.warning("goto_target refused (%s): %s", e.kind, e.reason)
            return MotionOutcome.refused(e.kind, e.reason)
        n = len(planned)
        done = 0
        total = 0.0
        previous = start
        for k, (chunk, duration) in enumerate(planned, start=1):
            if self._abort_gen != gen:
                return MotionOutcome(
                    ok=False,
                    kind="cancelled",
                    reason="stopped before chunk %d/%d" % (k, n),
                    duration_s=total,
                    chunks_planned=n,
                    chunks_done=done,
                )
            sent_on = self._mini  # the handle this chunk goes out on (#1712: a disconnect drops it mid-chunk)
            try:
                if k > 1:
                    self._recheck_before_chunk(previous, chunk)
                body_yaw = chunk.body if body_commanded else None
                checked, sdk_m = check_sdk_command(
                    self._mini,
                    duration=duration,
                    head=chunk.head,
                    body_yaw=body_yaw,
                    antennas=chunk.antennas,
                    method=method,
                )
                if k == 1 and clamped is not None:
                    self.last_clamped_axes = tuple(clamped)  # after the last mile: a refusal leaves it as it was
                kwargs: dict[str, Any] = {
                    "head": chunk.head,
                    "body_yaw": body_yaw,
                    "duration": checked,
                    "method": sdk_m,
                }
                if chunk.antennas is not None:
                    kwargs["antennas"] = list(chunk.antennas)
                if k == 1 and not mark_motion_accepted():
                    # Every check passed and the first SDK call starts now: a queued
                    # command's ticket is accepted here, under the lock (#1499 5.6, §4),
                    # unless its tool cancelled it while it waited; then nothing moves.
                    return MotionOutcome.refused("cancelled", "cancelled before the move started")
                self._mini.goto_target(**kwargs)
            except MotionRefused as e:
                if k == 1:
                    logger.warning("goto_target refused (%s): %s", e.kind, e.reason)
                    return MotionOutcome.refused(e.kind, e.reason, chunks_planned=n)
                return self._partial(f"chunk {k}/{n}: {e.reason}", total, n, done)
            except TimeoutError as e:
                if self._mini is not sent_on:
                    # A disconnect dropped the handle this chunk went out on and closed its client (#1712), so
                    # the completion could never arrive. Its disconnect already reset the settle state for the
                    # next connection, which reads the robot afresh: latching here would refuse that
                    # connection's first move. Identity, not None: a reconnect may have installed a new handle.
                    # An abort or a sleep keeps the handle, so a genuine timeout under either still latches (F4).
                    return self._partial(f"chunk {k}/{n} cut off by a disconnect ({e})", total, n, done)
                # F4: the daemon may still be moving. Refuse until it settles.
                self._unsettled = (chunk, None, None)
                return self._partial(f"chunk {k}/{n} timed out ({e}); waiting for the robot to settle", total, n, done)
            except Exception as e:
                if k == 1:
                    raise
                return self._partial(f"chunk {k}/{n} failed: {e}", total, n, done)
            # Stash AFTER the dispatch returns (fail-fast-before-mutation), describing this chunk.
            axes = (
                final_axes
                if k == n and final_axes is not None
                else mp.euler_xyz(mp.relative_rotation(chunk.head, chunk.body))
            )
            self._last_commanded.update({"head_roll": axes[0], "head_pitch": axes[1], "head_rel_yaw": axes[2]})
            if body_commanded:
                self._last_commanded["body_yaw"] = chunk.body
            done = k
            total += checked
            previous = chunk
        try:
            final = self._fresh_readback(retry=True)
        except MotionRefused as e:
            return self._partial(f"the final readback failed: {e.reason}", total, n, done)
        if self._pose_distance(final, previous) > _STASH_DIVERGENCE_REFUSE_RAD:
            return self._partial("the robot did not reach the target (final readback)", total, n, done)
        return MotionOutcome(ok=True, duration_s=total, chunks_planned=n, chunks_done=done)

    def _recheck_before_chunk(self, previous: mp.Pose, chunk: mp.Pose) -> None:
        """Before chunk k > 1: the robot must be where chunk k − 1 went, and chunk k's path from there must pass (R5).

        Catches a chunk the daemon dropped silently while the client reported
        it complete (F3): without this, the next chunk would run from the old
        start as one oversized move.
        """
        read = self._fresh_readback(retry=True)
        if self._pose_distance(read, previous) > _STASH_DIVERGENCE_REFUSE_RAD:
            raise MotionRefused("reference", "the previous chunk did not arrive (the daemon may have dropped it)")
        ok, worst = mp.neck_path_ok(read, chunk)
        if not ok:
            raise MotionRefused("path", f"from the re-read pose the next chunk would sweep the neck to {worst:.0f}°")

    @staticmethod
    def _partial(reason: str, total: float, planned: int, done: int) -> MotionOutcome:
        logger.warning("goto_target stopped after %d/%d chunks: %s", done, planned, reason)
        return MotionOutcome(
            ok=False, kind="partial", reason=reason, duration_s=total, chunks_planned=planned, chunks_done=done
        )

    # Achieved-vs-commanded divergence threshold + throttle for the
    # observability WARNING below. 5° is well above the XVF-era measured
    # per-command bias (~1.3°) so healthy hardware stays quiet.
    _DIVERGENCE_WARN_RAD = 0.0872664625997  # 5°
    _DIVERGENCE_WARN_INTERVAL_S = 30.0

    def _warn_commanded_vs_achieved(self, checks: list[tuple[str, float, float]]) -> None:
        """Rate-limited WARNING when the readback diverges from the stash (progressive-degradation early warning, H1 F1).

        Observational: compare what we last commanded against what the
        hardware reports, per retained axis, and warn (throttled) past 5°. The
        refusal itself is ``_check_divergence``'s.
        """
        deltas = [
            f"{axis} {math.degrees(_wrap(commanded - achieved)):+.1f}deg"
            for axis, commanded, achieved in checks
            if abs(_wrap(commanded - achieved)) > self._DIVERGENCE_WARN_RAD
        ]
        if not deltas:
            return
        now = time.time()
        if now - self._divergence_last_warn < self._DIVERGENCE_WARN_INTERVAL_S:
            return
        self._divergence_last_warn = now
        logger.warning(
            "goto_target: achieved pose diverges from last commanded (%s) — "
            "possible actuator degradation or external motion the controller "
            "did not see (progressive-degradation early warning, H1 F1)",
            ", ".join(deltas),
        )

    def note_external_head_motion(self) -> None:
        """Tell the controller the head moved outside its dispatch paths.

        For scripts that drive the raw SDK and hand control back. Drops the
        retained head axes so the next ``goto_target`` fills them from the
        readback once, instead of snapping the head back to a stale stashed
        pose. (The body is never composed from the stash, R1.)
        """
        self._forget_commanded("head_roll", "head_pitch", "head_rel_yaw")

    def look_at_pixel(self, target: PixelTarget) -> MotionOutcome:
        """Turn the head to look at a pixel, head only: the body never moves (#1499 5.2, F1).

        The SDK's ``look_at_image(perform_movement=True)`` sends the body to 0.
        Instead the SDK only computes the world pose (``perform_movement=False``),
        the controller takes it relative to the fresh readback's body and
        dispatches it through the same path as ``goto_target``.
        """
        if self._mini is None or not self.is_connected():
            return MotionOutcome.refused("error", "the robot is not connected")
        if self._stop_latched:
            return _STOPPED
        gen = self._abort_gen
        if not self._motion_lock.acquire(timeout=MOTION_LOCK_WAIT_S):
            return MotionOutcome.refused("cancelled", "motor busy")
        try:
            try:
                # Last mile first (#1496): PixelTarget is mutable, so a
                # post-construction 0 or NaN duration is refused here.
                require_finite("u", target.u)
                require_finite("v", target.v)
                require_duration(target.duration)
                start = self._fresh_readback()
            except MotionRefused as e:
                return MotionOutcome.refused(e.kind, e.reason)
            world = self._mini.look_at_image(target.u, target.v, duration=target.duration, perform_movement=False)
            roll, pitch, rel = mp.euler_xyz(mp.relative_rotation(np.asarray(world, dtype=float), start.body))
            head_only = MotionTarget(
                head_roll=roll,
                head_pitch=pitch,
                head_yaw=rel,
                duration=target.duration,
                duration_policy=target.duration_policy,
            )
            return self._goto_target_locked(head_only, gen=gen, start=start)
        except Exception as e:
            logger.error("Look-at command failed: %s", e)
            return MotionOutcome.refused("ik" if mp.names_ik_failure(str(e)) else "error", f"look-at failed: {e}")
        finally:
            self._motion_lock.release()

    def get_current_pose(self) -> dict[str, float]:
        """Get current joint positions.

        Returns:
            Dict mapping joint names to current angles. ``yaw``/``pitch``/``roll``
            are the head's **WORLD-frame** euler angles (the SDK's fk() folds
            body_yaw in), and ``body_yaw`` is the base angle — so the head's angle
            RELATIVE to the body is ``yaw - body_yaw``. Mixing those frames up is
            the head-frame trap (see CLAUDE.md).
        """
        if self._mini is None:
            return {}

        try:
            pose = {}

            # SDK >= 1.5: get_current_joint_positions() returns the 7 Stewart
            # MOTOR angles — not (roll, pitch, yaw). Euler angles come from
            # the 4x4 head pose matrix instead.
            import math

            m = self._mini.get_current_head_pose()
            if m is not None:
                pose["yaw"] = float(math.atan2(m[1][0], m[0][0]))
                pose["pitch"] = float(math.atan2(-m[2][0], math.hypot(m[2][1], m[2][2])))
                pose["roll"] = float(math.atan2(m[2][1], m[2][2]))

            try:
                head_joints, antenna_joints = self._mini.get_current_joint_positions()
                # The SDK's joint vector is [body_yaw, *stewart_legs] — its own
                # kinematics reads index 0 as body_yaw (analytical_kinematics.fk:
                # `body_yaw = joint_angles[0]`; ik returns `[body_yaw] + stewart`).
                # Load-bearing for goto_target's head-frame handling: the head pose
                # is WORLD-referenced, so converting a body-relative head yaw needs
                # the body's actual angle. Without this, "head rides along" silently
                # assumes the body sits at 0.
                if head_joints is not None and len(head_joints) >= 1:
                    pose["body_yaw"] = float(head_joints[0])
                if antenna_joints is not None and len(antenna_joints) >= 2:
                    pose["antenna_left"] = float(antenna_joints[0])
                    pose["antenna_right"] = float(antenna_joints[1])
            except Exception:  # noqa: BLE001 - joint read is best-effort
                pass

            self._update_state(current_pose=pose)
            return pose

        except Exception as e:
            logger.debug("Failed to get pose: %s", e)
            return {}

    # ─────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def _assert_auto_yaw_off(self) -> bool:
        """Assert ``set_automatic_body_yaw(False)`` on the handle (O6); motion is refused until it succeeds.

        The setting is daemon-global and has no getter, so another client (or an
        SDK default of True on a handle Maxim did not build) can turn it on.
        The SDK sends it as one WebSocket frame and nothing acknowledges it, so
        "failed" means the call raised (a dead link, an SDK without the setter),
        never that the daemon ignored it. A failure stands until an assertion
        succeeds: ``look_at_pixel`` does not re-assert, so tracking stays refused
        until the next discrete move, wake or connect asserts it again.
        """
        try:
            self._mini.set_automatic_body_yaw(False)
        except Exception as e:  # noqa: BLE001 - an SDK without the setter cannot be trusted with the body
            logger.error(
                "set_automatic_body_yaw(False) failed (%s): refusing motion, since the daemon may rotate the body", e
            )
            self._auto_yaw_asserted = False
            return False
        self._auto_yaw_asserted = True
        return True

    def _probe_state_shape(self) -> None:
        """One readback at connect: an unknown ``/api/state/full`` shape is one ERROR now, not a refusal later."""
        try:
            mp.parse_full_state(self._get_state_full())
        except MotionRefused as e:
            logger.error(
                "The daemon's GET /api/state/full could not be read or did not parse (%s; reachy-mini SDK %s): "
                "every motion will be refused with 'reference' until it can",
                e.reason,
                ".".join(str(x) for x in (reachy_probe.installed_sdk_version() or ("?",))),
            )

    def _wait_torque_on(self) -> bool:
        """Poll the REST ``control_mode`` until ``enabled`` (``enable_motors`` is fire-and-forget; delta S3)."""
        deadline = time.monotonic() + _TORQUE_ON_WAIT_S
        while True:
            try:
                _, control_mode = mp.parse_full_state(self._get_state_full())
                if control_mode == "enabled":
                    return True
            except MotionRefused as e:
                logger.debug("torque-on poll: %s", e.reason)
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _play_sound(self, name: str) -> None:
        """A lifecycle sound, best-effort: a failed sound fails no step (O8)."""
        try:
            self._mini.media.play_sound(name)
        except Exception as e:  # noqa: BLE001 - audio is cosmetic here; the move is what matters
            logger.warning("lifecycle sound %s failed: %s", name, e)

    def _lifecycle_step(
        self, head: Any, antennas: tuple[float, float] | None, duration: float, *, gen: int
    ) -> MotionOutcome:
        """One composed lifecycle step: a world head pose at body 0, antennas clamped, through the dispatch (O8)."""
        start = self._fresh_readback()
        clamped = None
        if antennas is not None:
            clamped = (
                clamp_finite("antenna left", antennas[0], -ANTENNA_LIMIT_RAD, ANTENNA_LIMIT_RAD),
                clamp_finite("antenna right", antennas[1], -ANTENNA_LIMIT_RAD, ANTENNA_LIMIT_RAD),
            )
        target = mp.Pose(np.asarray(head, dtype=float), 0.0, clamped)
        return self._run_move(
            start,
            target,
            requested=duration,
            method="minimum_jerk",
            policy="at_least",
            gen=gen,
            body_commanded=True,
        )

    def _recentre_if_turned(self, *, gen: int) -> MotionOutcome | None:
        """Before a lifecycle move: bring a turned body and neck to 0 first (5.3), or None when already there.

        Holds the readback's roll, pitch and translation (in the body frame), so
        the head is never lifted out of the sleep pose, with a 2 s floor shared
        across the chunks.
        """
        start = self._fresh_readback()
        twist = mp.neck_twist(start.head, start.body)
        if abs(start.body) <= _LIFECYCLE_DEADBAND_RAD and abs(twist) <= _LIFECYCLE_DEADBAND_RAD:
            return None
        roll, pitch, _ = mp.euler_xyz(mp.relative_rotation(start.head, start.body))
        held = mp.rz(-start.body) @ np.asarray(start.head, dtype=float)[:3, 3]
        target = mp.Pose(mp.compose_head(roll, pitch, 0.0, 0.0, held), 0.0)
        return self._run_move(
            start,
            target,
            requested=_LIFECYCLE_RECENTRE_FLOOR_S,
            method="minimum_jerk",
            policy="at_least",
            gen=gen,
            body_commanded=True,
            translation_body_frame=held,
        )

    def _await_settled(self, wait_s: float, *, gen: int) -> MotionOutcome | None:
        """After an SDK timeout: settled now, or within ``wait_s`` (re-reading every 0.1 s), else ``MotionRefused``.

        Returns None once settled; a stop during the wait ends it at once with a ``cancelled`` outcome
        (a stop is not a refusal, so it is not raised as one).
        """
        deadline = time.monotonic() + wait_s
        while True:
            if self._abort_gen != gen:
                return MotionOutcome.refused("cancelled", "a stop was requested while waiting for the robot to settle")
            try:
                self._require_settled(self._fresh_readback())
                return None
            except MotionRefused:
                if time.monotonic() >= deadline:
                    raise
            time.sleep(0.1)

    def _run_lifecycle(self, steps: list[_LifecycleStep], *, gen: int, settle_wait_s: float) -> MotionOutcome:
        """Re-centre if needed, then each step in order; the first failure, or a stop, ends it (5.3, O8).

        A step is ``(head, antennas, duration)`` for a move or ``(None, None, 0, sound)`` for a sound.
        ``gen`` is the stop generation captured once for the whole call, so a
        stop between steps ends the sequence, not just the current chunk.
        Every failure, an unexpected one included, returns a refused outcome.
        """
        try:
            if self._unsettled is not None:
                stopped = self._await_settled(settle_wait_s, gen=gen)
                if stopped is not None:
                    return stopped
            recentred = self._recentre_if_turned(gen=gen)
            if recentred is not None and not recentred:
                return recentred
            outcome = MotionOutcome(ok=True, duration_s=recentred.duration_s if recentred else 0.0)
            total = outcome.duration_s or 0.0
            for head, antennas, duration, sound in steps:
                if self._abort_gen != gen:
                    return MotionOutcome.refused("cancelled", "a stop was requested between lifecycle steps")
                if head is None:
                    self._play_sound(sound or "")
                    continue
                outcome = self._lifecycle_step(head, antennas, duration, gen=gen)
                if not outcome:
                    return outcome
                total += outcome.duration_s or 0.0
            # (_await_settled has already cleared any unsettled state: a lifecycle that ran is settled.)
            return MotionOutcome(
                ok=True, duration_s=total, chunks_planned=outcome.chunks_planned, chunks_done=outcome.chunks_done
            )
        except MotionRefused as e:
            logger.error("lifecycle motion refused (%s): %s", e.kind, e.reason)
            return MotionOutcome.refused(e.kind, e.reason)
        except Exception as e:  # noqa: BLE001 - the lifecycle reports, never raises (callers do not guard it)
            logger.error("lifecycle motion failed: %s", e)
            return MotionOutcome.refused("error", f"lifecycle motion failed: {e}")

    def wake_up(self) -> MotionOutcome:
        """Enable torque, then wake the robot with the SDK's steps, composed and clamped here (#1499 5.3, O8).

        SDK >= 1.5: the daemon boots torque-off (``--no-wake-up-on-start``),
        and without ``enable_motors()`` every motion command is silently
        ignored while reads keep working (docs/embodiment/reachy_mini/
        troubleshooting.md). ``enable_motors`` is fire-and-forget, so the
        wake waits (≤ 1 s) for the REST ``control_mode`` to read ``enabled``.
        A turned body is re-centred first; then INIT with the INIT antennas
        (2 s), the wake sound, a 20° roll and back (0.2 s each). Only a wake that
        succeeds clears the stop latch; a stop requested after the wake was,
        while it waits or during it, ends it and leaves the latch set.

        Returns:
            A ``MotionOutcome``, truthy iff the robot is awake.
        """
        return self._wake(self._abort_gen)

    def stop_token(self) -> int:
        """The stop generation now: a later ``stop_motion``, sleep or disconnect moves it on (#1499)."""
        with self._abort_lock:
            return self._abort_gen

    def wake_up_unless_stopped_since(self, token: object) -> MotionOutcome:
        """Wake, unless a stop came after *token* (from ``stop_token``); a stop during the wake still ends it.

        The soft reconnect's and the wake word's wake: read the token, then
        check that the live loop has not stopped (or read the queue), then
        call this. A token that is not this controller's refuses ``cancelled``. The teardown stops the loop
        before it latches, so a stop either shows in that check or moves the
        generation on, and this refuses ``cancelled``. No lock is held across
        the wake, so a stop still cuts it at its next step.
        """
        if not isinstance(token, int):  # not one of ours: no proof that no stop came, so no wake
            return MotionOutcome.refused("cancelled", "the wake's stop token is not this controller's")
        return self._wake(token)

    def _wake(self, requested_gen: int) -> MotionOutcome:
        """``wake_up``'s body, for a wake requested at stop generation *requested_gen*."""
        if self._mini is None or not self.is_connected():
            return MotionOutcome.refused("error", "the robot is not connected")
        with self._motion_lock:  # the lifecycle waits without the tool bound (5.1)
            gen = requested_gen  # one read: a stop at any point after the request ends this wake
            if self._abort_gen != gen:
                return MotionOutcome.refused("cancelled", "a stop was requested while the wake waited")
            try:
                self._mini.enable_motors()
            except Exception as e:  # noqa: BLE001 - hardware boundary must fail closed
                # No motion here (Executor S6): torque state is unknown, so a move could fight it.
                logger.error("enable_motors() failed (%s) — refusing to claim the robot is awake", e)
                try:
                    self._mini.disable_motors()
                except Exception as off_error:  # noqa: BLE001 - best-effort, logged
                    logger.error("disable_motors() after the failed enable also failed: %s", off_error)
                self._update_state(is_awake=False)
                return MotionOutcome.refused("error", f"enable_motors failed: {e}")
            if not self._assert_auto_yaw_off():
                self._update_state(is_awake=False)
                return MotionOutcome.refused("reference", "automatic_body_yaw could not be asserted off")
            if not self._wait_torque_on():
                logger.error("motor torque did not come on within %.1f s — not waking", _TORQUE_ON_WAIT_S)
                self._update_state(is_awake=False)
                return MotionOutcome.refused("reference", "motor torque did not come on")
            roll_20 = mp.compose_head(math.radians(20.0), 0.0, 0.0, 0.0)
            outcome = self._run_lifecycle(
                [
                    (INIT_HEAD_POSE, INIT_ANTENNAS_RAD, 2.0, None),
                    (None, None, 0.0, "wake_up.wav"),
                    (roll_20, None, 0.2, None),
                    (INIT_HEAD_POSE, None, 0.2, None),
                ],
                gen=gen,
                settle_wait_s=0.0,  # wake refuses until the robot has settled (owner, 2026-10-29)
            )
            # Only a wake that SUCCEEDED, with no stop since it was requested, ends a stop (owner, 2026-10-29).
            if outcome and self._clear_latch_after_wake(gen):
                self._update_state(is_awake=True)
                logger.info("Reachy Mini awake: %s", self._robot_name)
                return outcome
            self._update_state(is_awake=False)
            return (
                outcome if not outcome else MotionOutcome.refused("cancelled", "a stop was requested during the wake")
            )

    def goto_sleep(self) -> MotionOutcome:
        """Put the robot to sleep with the SDK's steps, composed and clamped here (#1499 5.3, O8).

        Sets the stop latch (and is_awake=False) and calls the stop fence first:
        no new head or body move starts, a move in progress ends at its next
        chunk (or step), and sleep never waits behind it as "motor busy". The
        latch holds even when the sleep then fails, until a wake succeeds. With
        torque already off the robot is safe and nothing moves (ok). After an SDK timeout it waits up to 2 s for
        the robot to settle. A turned body is re-centred; the head goes through
        INIT when far from it, then the sleep sound and the sleep pose with the
        antennas clamped to ±``ANTENNA_LIMIT_RAD`` (the SDK's ±3.05 rad never
        reaches a motor). Torque stays on, as with the SDK's own sleep.

        Returns:
            A ``MotionOutcome``, truthy iff the robot is in the sleep pose or its torque is off.
        """
        # Latch and stop first, as one step, even with no SDK handle (mid-reconnect):
        # nothing new may move the robot, and connect will not clear a sleep's latch.
        self._stop(by_sleep=True)
        if self._mini is None:
            # Owner, 2026-10-29: nothing was made safe, so this refuses (api.py keeps treating it as unproven).
            return MotionOutcome.refused("error", "not connected: the robot was not put to sleep")
        with self._motion_lock:  # no timeout: the fence bounds the wait to the current chunk
            # Again under the lock: a wake that won the (unfair) lock while this
            # sleep waited must not leave the sleeping robot unlatched.
            self._latch_for_sleep()
            gen = self._abort_gen
            try:
                if self._automatic_body_yaw or not self._assert_auto_yaw_off():  # a discrete move re-asserts (PR 3)
                    raise MotionRefused("reference", "automatic_body_yaw is not asserted off")
                pose, control_mode = mp.parse_full_state(self._get_state_full())  # one read for both questions
                if control_mode == "disabled":
                    logger.info("Reachy Mini asleep: %s (torque off, nothing to move)", self._robot_name)
                    return MotionOutcome(ok=True, reason="torque off: already safe")
                start = self._checked_pose(pose, control_mode)
            except MotionRefused as e:
                logger.error("goto_sleep refused (%s): %s", e.kind, e.reason)
                return MotionOutcome.refused(e.kind, e.reason)
            steps: list[_LifecycleStep] = []
            if mp.geodesic(mp.relative_rotation(start.head, start.body), INIT_HEAD_POSE) > _SLEEP_VIA_INIT_RAD:
                steps.append((INIT_HEAD_POSE, INIT_ANTENNAS_RAD, 1.0, None))
            steps.append((None, None, 0.0, "go_sleep.wav"))
            steps.append((SLEEP_HEAD_POSE, SLEEP_ANTENNAS_RAD, 2.0, None))
            outcome = self._run_lifecycle(steps, gen=gen, settle_wait_s=_SLEEP_SETTLE_WAIT_S)
            if outcome:
                logger.info("Reachy Mini asleep: %s", self._robot_name)
            return outcome

    # ── The stop latch (MP9). Every transition runs under _abort_lock together with
    # the stop generation, so no read-then-write of the latch can interleave with
    # another (connect, a wake's success, a sleep, a disconnect).

    def _stop(self, *, by_sleep: bool) -> None:
        """Latch and bump the stop generation as one step (goto_sleep, disconnect)."""
        with self._abort_lock:
            self._stop_latched = True
            if by_sleep:
                self._stop_by_sleep = True
            self._abort_gen += 1
        if by_sleep:
            self._update_state(is_awake=False)

    def _latch_for_sleep(self) -> None:
        """Re-assert a sleep's latch once it holds the motion lock (a wake may have won the lock first)."""
        with self._abort_lock:
            self._stop_latched = True
            self._stop_by_sleep = True
        self._update_state(is_awake=False)

    def _clear_latch_after_connect(self) -> None:
        """A new connection ends a disconnect's latch, never a sleep's."""
        with self._abort_lock:
            if not self._stop_by_sleep:
                self._stop_latched = False

    def _clear_latch_after_wake(self, gen: int) -> bool:
        """End the stop after a successful wake, only if no stop came since the wake was requested."""
        with self._abort_lock:
            if self._abort_gen != gen:
                return False
            self._stop_latched = False
            self._stop_by_sleep = False
            return True

    def start_recording(self) -> bool:
        """Start media recording/streaming.

        Returns:
            True if recording started.
        """
        if self._mini is None or not self.is_connected():
            return False

        try:
            self._mini.start_recording()

            # Start streams
            if self._video_stream:
                self._video_stream.start()
            if self._audio_stream:
                self._audio_stream.start()
                self._audio_stream.update_sample_rates()

            self._update_state(is_recording=True)
            logger.info("Recording started: %s", self._robot_name)
            return True

        except Exception as e:
            logger.error("Failed to start recording: %s", e)
            return False

    def stop_recording(self) -> bool:
        """Stop media recording/streaming.

        Returns:
            True if recording stopped.
        """
        if self._mini is None:
            return True

        try:
            # Stop streams
            if self._video_stream:
                self._video_stream.stop()
            if self._audio_stream:
                self._audio_stream.stop()

            self._mini.stop_recording()

            self._update_state(is_recording=False)
            logger.info("Recording stopped: %s", self._robot_name)
            return True

        except Exception as e:
            logger.error("Failed to stop recording: %s", e)
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # Data Streams
    # ─────────────────────────────────────────────────────────────────────────

    def get_video_stream(self) -> VideoStream | None:
        """Get the video stream.

        Returns:
            ReachyVideoStream, or None if not available.
        """
        return self._video_stream

    def get_audio_stream(self) -> AudioStream | None:
        """Get the audio stream.

        Returns:
            ReachyAudioStream, or None if not available.
        """
        return self._audio_stream

    def get_doa_reader(self):
        """Get a DoA reader for the XVF3800 sound-localization chip.

        Transport choice mirrors ``build_reachy_audio_orienting_source``
        (live_audio_orient_wiring.md Stage 1b):

        * Running ON the robot (``localhost_only`` without a tunnel): the
          onboard local-USB path — ``mini.media.get_DoA()`` via
          ``make_reachy_doa_reader``. This call is local-USB in SDK >= 1.5
          and yields nothing off-robot, hence the split.
        * Networked / tunneled: the daemon serves DoA at
          ``GET /api/state/doa`` — ``make_reachy_rest_doa_reader`` against
          the host ``connect()`` resolved (127.0.0.1 under a tunnel, which
          the tunnel forwards).

        Returns ``None`` when not connected — absent capability, no dead
        config.
        """
        if self._mini is None or not self.is_connected():
            return None
        from maxim.embodiment.audio_localization import (
            make_reachy_doa_reader,
            make_reachy_rest_doa_reader,
        )

        if self._is_onboard():
            return make_reachy_doa_reader(self._mini)
        if self._resolved_host:
            return make_reachy_rest_doa_reader(self._resolved_host)
        return None
