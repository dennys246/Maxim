"""Reachy Mini connection management with automatic reconnection.

Handles robot connection lifecycle, failure tracking, graceful reconnection,
and runtime capability degradation/restoration via ConnectionState callbacks.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from maxim.exceptions import DeviceConnectRefused, DeviceIdentityUnverified, DeviceSelectionRefused
from maxim.hardware.config import RobotRequest
from maxim.hardware.controller import as_outcome
from maxim.utils.gpu_compat import is_connection_error
from maxim.utils.logging import warn

if TYPE_CHECKING:
    from maxim.hardware.config import RobotSelection
    from maxim.hardware.controller import RobotController

logger = logging.getLogger(__name__)


class ConnectionState(Enum):
    """Robot connection lifecycle states."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


@dataclass
class ConnectionConfig:
    """Connection configuration for Reachy Mini."""

    robot_name: str = "reachy_mini"
    timeout: float = 30.0
    media_backend: str = "default"
    localhost_only: bool = False  # Deprecated: use connection_mode instead
    connection_mode: str = "network"  # "auto", "localhost_only", or "network"
    spawn_daemon: bool = False
    use_sim: bool = False

    # Reconnection settings
    reconnect_cooldown_s: float = 20.0
    reconnect_window_s: float = 5.0

    # Failure thresholds before reconnect
    motor_failure_threshold: int = 3
    video_failure_threshold: int = 5
    audio_failure_threshold: int = 5


@dataclass
class FailureState:
    """Tracks connection failures for a subsystem."""

    count: int = 0
    last_ts: float = 0.0


@dataclass
class FailureTracker:
    """Track connection failures across subsystems.

    Triggers reconnection when failures exceed thresholds within
    a time window.
    """

    motor: FailureState = field(default_factory=FailureState)
    video: FailureState = field(default_factory=FailureState)
    audio: FailureState = field(default_factory=FailureState)

    thresholds: dict[str, int] = field(default_factory=lambda: {"motor": 3, "video": 5, "audio": 5})
    window_s: float = 5.0

    def record_failure(self, subsystem: str) -> bool:
        """Record a connection failure.

        Args:
            subsystem: One of "motor", "video", "audio".

        Returns:
            True if failure count reached threshold.
        """
        state = getattr(self, subsystem, None)
        if not isinstance(state, FailureState):
            return False

        now = time.time()

        # Reset counter if outside time window
        if now - state.last_ts > self.window_s:
            state.count = 0

        state.count += 1
        state.last_ts = now

        threshold = self.thresholds.get(subsystem, 3)
        return state.count >= threshold

    def reset(self) -> None:
        """Reset all failure counters."""
        self.motor = FailureState()
        self.video = FailureState()
        self.audio = FailureState()

    def reset_subsystem(self, subsystem: str) -> None:
        """Reset failure counter for a specific subsystem."""
        state = getattr(self, subsystem, None)
        if isinstance(state, FailureState):
            state.count = 0
            state.last_ts = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# ConnectionMixin — extracted from selfy.py for compartmentalization
# ─────────────────────────────────────────────────────────────────────────────


def _import_cv2():
    try:
        import cv2

        return cv2
    except ImportError:
        raise ImportError(
            "OpenCV is required for display features. Install with: pip install 'pymaxim[vision]'"
        ) from None


class ConnectionMixin:
    """Mixin providing connection management methods for the Maxim class.

    Handles CV2 resource release, media cleanup, connection failure tracking,
    and soft reconnection logic. Self-contained reconnection state machine.
    """

    log: logging.Logger  # set by the host (Selfy.__init__)
    # #1806 §4.5: the refusal that ended this run, set by _end_run_on_refusal, raised by _shutdown_after_live
    _run_refusal: DeviceConnectRefused | None = None
    _robot: Optional[RobotController]  # set by the host (Selfy.__init__); None without a robot
    _simulation: bool
    _reconnect_lock: threading.Lock
    _reconnect_thresholds: dict[str, int]
    _connection_failures: dict[str, dict[str, Any]]
    # #1806 PR 1c: the resolved selection (D13′ reads its ``strict``); a class default so a runtime built with
    # ``__new__`` (test fakes) reads as no selection, i.e. the legacy headless fallback.
    _robot_selection: RobotSelection | None = None
    # #1806 PR 2b-i: the run's request (the host's ``_init_robot_request`` always sets it); a frozen, empty class
    # default so a ``__new__``-built fake reads as a request with no --require-media.
    _robot_request: RobotRequest = RobotRequest()

    def _release_cv2(self) -> None:
        try:
            cv2 = _import_cv2()
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass

    def _release_media(self) -> None:
        mini = getattr(self, "mini", None)
        if mini is None:
            return

        # Forget and stop the speaker player first: close() keeps the same manager with
        # ``audio = None``, so a stale record would let the sink claim a silent push (#1435).
        from maxim.utils.audio import stop_device_player

        stop_device_player(mini, log=getattr(self, "log", None))
        try:
            mini.media.close()
        except Exception as e:
            warn("Failed to close media: %s", e, logger=getattr(self, "log", None))

        self._release_cv2()

    def _reset_connection_failures(self) -> None:
        for state in self._connection_failures.values():
            try:
                state["count"] = 0
                state["last_ts"] = 0.0
            except Exception:
                continue

    def _note_connection_failure(self, kind: str, error: object) -> None:
        if not is_connection_error(error):
            if int(getattr(self, "verbosity", 0) or 0) >= 2:
                try:
                    self.log.debug("Ignoring non-connection error (%s): %s", kind, error)
                except Exception:
                    pass
            return
        stop_event = getattr(self, "_live_stop_event", None)
        if stop_event is not None and stop_event.is_set():
            if int(getattr(self, "verbosity", 0) or 0) >= 2:
                try:
                    self.log.debug("Ignoring connection failure during shutdown (%s): %s", kind, error)
                except Exception:
                    pass
            return
        requested_mode = str(getattr(self, "requested_mode", "") or "").strip().lower()
        if requested_mode:
            if int(getattr(self, "verbosity", 0) or 0) >= 2:
                try:
                    self.log.debug(
                        "Ignoring connection failure during mode switch (%s -> %s): %s",
                        str(getattr(self, "mode", "") or "").strip().lower(),
                        requested_mode,
                        error,
                    )
                except Exception:
                    pass
            return

        state = self._connection_failures.get(kind)
        if not isinstance(state, dict):
            state = {"count": 0, "last_ts": 0.0}
            self._connection_failures[kind] = state

        now = time.time()
        last_ts = float(state.get("last_ts") or 0.0)
        if now - last_ts > float(getattr(self, "_reconnect_window_s", 5.0) or 5.0):
            state["count"] = 0

        state["count"] = int(state.get("count", 0) or 0) + 1
        state["last_ts"] = now

        threshold = int(self._reconnect_thresholds.get(kind, 3) or 3)
        if int(getattr(self, "verbosity", 0) or 0) >= 2:
            try:
                self.log.debug(
                    "Connection failure (%s): count=%d threshold=%d window_s=%.1f error=%s",
                    kind,
                    int(state["count"]),
                    threshold,
                    float(getattr(self, "_reconnect_window_s", 5.0) or 5.0),
                    error,
                )
            except Exception:
                pass
        if state["count"] >= threshold:
            self._soft_reconnect(reason=f"{kind}_connection_failed", error=error)

    def _degrade_capabilities(self) -> None:
        """Mark robot capabilities as unavailable during connection outage.

        Called when reconnection fails.  The existing capability gates
        (CaptureManager, DefaultNetwork, tool registry, _compute_target_hz)
        will automatically adapt to headless behavior.
        """
        caps = getattr(self, "_capabilities", None)
        if caps is None:
            return
        caps.has_robot = False
        caps.has_motor = False
        caps.has_vision = False
        caps.has_audio = False
        try:
            self.log.warning("Capabilities degraded — robot unavailable")
        except Exception:
            pass

    def _restore_capabilities(self) -> None:
        """Restore robot capabilities after successful reconnection.

        Vision/audio are RE-DERIVED from the robot's actual media state
        (2026-08-01 fold) — the pre-fix unconditional ``True`` silently
        undid the no_media capability truth on every soft reconnect,
        re-enabling the capture loops against absent devices.
        """
        caps = getattr(self, "_capabilities", None)
        if caps is None:
            return
        from maxim.runtime.capabilities import derive_media_capabilities

        caps.has_robot = True
        caps.has_motor = True
        caps.has_vision, caps.has_audio = derive_media_capabilities(getattr(self, "_robot", None))
        try:
            self.log.info("Capabilities restored — robot reconnected")
        except Exception:
            pass

    def _resume_after_reconnect(self, robot: RobotController) -> bool:
        """Restart the recording and, unless asleep, wake the robot; False when the loop stopped first (#1499).

        The wake is tied to the stop generation read before the last check:
        the teardown stops the loop before it latches, so a stop either shows
        in that check or moves the generation on and the controller refuses
        the wake. A stop during the wake still cuts it, as any stop does.
        """
        try:
            robot.start_recording()
        except Exception as e:
            warn("Failed to start recording after reconnect: %s", e, logger=self.log)

        if getattr(self, "_woke_up", False):
            from maxim.modes.definitions import HEAD_STILL_RUN_MODES

            mode = str(getattr(self, "mode", "") or "").strip().lower()
            if mode not in HEAD_STILL_RUN_MODES:
                token = robot.stop_token()
                if self._stopped_during_reconnect():
                    return False
                try:
                    woke = as_outcome(robot.wake_up_unless_stopped_since(token))
                except Exception as e:
                    warn("Failed to wake Reachy after reconnect: %s", e, logger=self.log)
                    return True
                if not woke and woke.kind == "cancelled":
                    self.log.warning("Soft reconnect: the live loop stopped during the wake (%s)", woke.reason)
                    return False
        return True

    def _stopped_during_reconnect(self) -> bool:
        """True when the live loop stopped while the reconnect blocked: re-latch, and wake nothing (#1499).

        The wake after the connect would clear the teardown's latch
        (``stop_motion``), so a robot stopped mid-reconnect would move again
        until shutdown disconnects it. Re-latching here is belt and braces: a
        connect does not clear that latch. ``_live_stopped`` outlives the stop event, which the teardown drops
        before ``shutdown`` sets ``_closed``.
        """
        stop_event = getattr(self, "_live_stop_event", None)
        stopped = getattr(self, "_live_stopped", False) or getattr(self, "_closed", False)
        if not (stopped or (stop_event is not None and stop_event.is_set())):
            return False
        self.log.warning("Soft reconnect: the live loop stopped meanwhile; the robot stays stopped")
        robot = self._robot
        if robot is None:
            return True
        try:
            robot.stop_motion()
        except Exception as e:  # a plugin's stop: this runs on a capture thread, which must not die of it
            self.log.error("Re-latching after the reconnect failed: %s", e, exc_info=True)
        return True

    def _camera_required(self) -> bool:
        """Whether THIS run's connect requires a live camera (#1806 PR 2b-i; D28 as amended 2026-12-10): the typed
        ``--require-media`` grant, enforced only in a run mode that perceives through the camera
        (``PERCEPTION_RUN_MODES``). A sleep/train/reflection run carries the grant (the re-exec replays it) without
        needing the camera, so a later switch back to a perception mode is strict again."""
        from maxim.modes.definitions import PERCEPTION_RUN_MODES

        return self._robot_request.media_required and getattr(self, "mode", None) in PERCEPTION_RUN_MODES

    def _refuse_headless_fallback(self) -> None:
        """The connect returned no robot: end the run rather than fall back to headless mode when either rule holds.

        D13′ (#1806 PR 1c review W1): a strictly selected robot (``--device``/``$MAXIM_DEVICE``, or any robot in a
        robots.yaml that pins one) did not connect. §3a (PR 2b-i): this run requires its camera; the registry
        already raises for that, so this is the runtime's own refusal for any registry that returns no robot. It
        lives on the mixin so it is measured.
        """
        selection = self._robot_selection
        if selection is not None and selection.strict:
            raise DeviceSelectionRefused(
                f"robot {selection.robot_id!r} (chosen by {selection.source}) did not connect; a robot chosen by "
                "--device/$MAXIM_DEVICE, or in a robots.yaml that pins robots, never falls back to headless mode"
            )
        if self._camera_required():
            raise DeviceSelectionRefused(
                f"no robot connected, and this {getattr(self, 'mode', None)!r} run requires its camera "
                "(--require-media); it never falls back to headless mode"
            )

    def _end_run_on_refusal(self, error: DeviceConnectRefused) -> None:
        """A mid-run reconnect was refused for good: a different robot (or none provable) answers at the pinned
        address, or a local setting refuses the connect (#1806 §4.5). D16's media-loss stop (PR 1b-ii) ends a run
        through here too.

        The controller already latched its sticky stop; nothing retries. This owns the rest: the capabilities go
        down, the live loop's stop event is set so the run ends at its next safe point, and the refusal is kept as
        ``_run_refusal``: ``_soft_reconnect`` refuses every later attempt while it is set (review E7), and
        ``_shutdown_after_live`` raises it after the teardown, so the run exits 2 with the fix hint. Residual (review
        E8): a reconnect still running when the teardown's 2 s thread join gives up stores its refusal after
        ``_shutdown_after_live`` read it; the controller's stop latch and the shutdown's disconnect still hold.
        """
        self.log.error("Soft reconnect refused; ending the run: %s", error)
        self._run_refusal = error  # written before the event is set, so the main thread sees it
        self._degrade_capabilities()
        stop_event = getattr(self, "_live_stop_event", None)
        if stop_event is not None:
            stop_event.set()

    def _reconnect_left_pin_unverified(self) -> DeviceIdentityUnverified | None:
        """After a reconnect, the controller must still have verified the entry's pin (review W5).

        ``RobotController.reconnect`` calls ``connect()`` directly, past the registry's post-connect check, so a
        plugin that verifies only on its first connect would otherwise stay trusted. ``None`` for an unpinned run.
        """
        entry = getattr(self, "_resolved_robot_config", None)
        pin = getattr(entry, "hardware_id", None)
        if pin is None or not pin.is_pinned:
            return None
        accessor = getattr(self._robot, "verified_identity", None)
        try:
            verified = accessor() if callable(accessor) else None
        except Exception as e:  # noqa: BLE001 - an accessor that raises verifies nothing (as the registry's check)
            return DeviceIdentityUnverified(f"after a reconnect verified_identity() raised {type(e).__name__}: {e}")
        if verified == pin:
            return None
        return DeviceIdentityUnverified(f"after a reconnect the controller verified {verified}, not the pin {pin}")

    def _soft_reconnect(self, *, reason: str, error: object | None = None) -> bool:
        if getattr(self, "_closed", False) or getattr(self, "_live_stopped", False):
            return False
        if self._run_refusal is not None:  # a refused reconnect is never retried (#1806 §4.5, review E7)
            return False
        stop_event = getattr(self, "_live_stop_event", None)
        if stop_event is not None and stop_event.is_set():
            return False

        now = time.time()
        last_ts = float(getattr(self, "_last_reconnect_ts", 0.0) or 0.0)
        cooldown_s = float(getattr(self, "_reconnect_cooldown_s", 20.0) or 20.0)
        if now - last_ts < cooldown_s:
            if int(getattr(self, "verbosity", 0) or 0) >= 2:
                try:
                    remaining = max(0.0, cooldown_s - (now - last_ts))
                    self.log.debug(
                        "Soft reconnect suppressed (cooldown %.1fs remaining): %s",
                        remaining,
                        reason,
                    )
                except Exception:
                    pass
            return False
        if not self._reconnect_lock.acquire(blocking=False):
            if int(getattr(self, "verbosity", 0) or 0) >= 2:
                try:
                    self.log.debug("Soft reconnect suppressed (lock busy): %s", reason)
                except Exception:
                    pass
            return False

        self._last_reconnect_ts = now
        try:
            if int(getattr(self, "verbosity", 0) or 0) >= 2:
                try:
                    self.log.debug("Soft reconnect begin: %s", reason)
                except Exception:
                    pass
            warn(
                "Soft reconnect requested (%s): %s",
                reason,
                error if error is not None else "unknown error",
                logger=self.log,
            )

            old_mini = getattr(self, "mini", None)
            if old_mini is not None:
                try:
                    old_mini.stop_recording()
                except Exception:
                    pass

                from maxim.utils.audio import stop_device_player

                stop_device_player(
                    old_mini, log=getattr(self, "log", None)
                )  # before the close, as in _release_media (#1435)
                try:
                    media = getattr(old_mini, "media", None)
                    if media is not None:
                        media_lock = getattr(self, "_media_lock", None)
                        if media_lock is not None:
                            with media_lock:
                                media.close()
                        else:
                            media.close()
                except Exception as e:
                    warn("Failed to close media during reconnect: %s", e, logger=self.log)

                # The SDK handle's WebSocket client is closed by the controller's reconnect below (its
                # disconnect() runs _drop_handle, #1712). ReachyMini has no disconnect/close/shutdown of its own.

            # Use the RobotController's reconnect method
            if self._robot is None:
                warn("Soft reconnect failed (no robot controller)", logger=self.log)
                self._degrade_capabilities()
                return False

            # For simulation mode, just reset state
            if self._simulation:
                self.log.info("Simulation mode - skipping reconnect")
                return True

            # Attempt reconnection via the controller
            try:
                reconnected = self._robot.reconnect(timeout=30.0, max_attempts=1)
            except DeviceConnectRefused as e:
                self._end_run_on_refusal(e)
                return False
            if not reconnected:
                warn("Soft reconnect failed (controller reconnect failed)", logger=self.log)
                self._degrade_capabilities()
                return False
            # Only after a reconnect that SUCCEEDED (review DE1): a failed, retryable one has dropped its handle, so
            # its verified identity is UNPINNED by design and must not read as "unverified".
            unverified = self._reconnect_left_pin_unverified()
            if unverified is not None:
                self._robot.stop_motion()
                self._end_run_on_refusal(unverified)
                return False
            if self._stopped_during_reconnect():
                return False
            if not self._resume_after_reconnect(self._robot):
                return False

            motor_queue = getattr(self, "_motor_queue", None)
            if motor_queue is not None:
                motor_queue.drain()  # each dropped command resolves superseded (#1499 5.6)

            self._reset_connection_failures()
            self._restore_capabilities()
            # The new SDK handle's speaker player starts here, as at media start (#1435).
            if getattr(getattr(self, "_capabilities", None), "has_audio", True):
                from maxim.utils.audio import start_device_player

                start_device_player(getattr(self, "mini", None), log=getattr(self, "log", None))
            self.log.info("Soft reconnect complete.")
            return True
        finally:
            self._reconnect_lock.release()


__all__ = [
    "ConnectionConfig",
    "ConnectionMixin",
    "ConnectionState",
    "FailureState",
    "FailureTracker",
]
