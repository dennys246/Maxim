"""Robot registry for managing multiple robot connections.

The RobotRegistry is a singleton that manages all robot connections,
allowing coordination between multiple robots.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from maxim.exceptions import (
    BuiltinControllerTypeTaken,
    DeviceConfigRefused,
    DeviceIdentityUnverified,
    DeviceMediaUnavailable,
    DeviceUnreachable,
    RobotsConfigError,
)
from maxim.hardware.controller import RobotController, as_outcome
from maxim.hardware.devices_types import DevicePin

if TYPE_CHECKING:
    from maxim.hardware.controller import MotionTarget, PixelTarget

logger = logging.getLogger(__name__)


# The built-in controller types (D18, #1806): they always win over a plugin or caller registered under the same name.
BUILTIN_TYPE_NAMES: frozenset[str] = frozenset({"reachy_mini", "simulated"})
_WARNED_BUILTIN_PLUGINS: set[str] = set()  # one WARNING per refused plugin name per process


def _builtin_types() -> dict[str, type[RobotController]]:
    """The built-in name -> class table; imported lazily, as Reachy's wrapper pulls no SDK until ``connect()``."""
    from maxim.hardware.reachy import ReachyMiniController
    from maxim.hardware.simulation import SimulatedController

    return {"reachy_mini": ReachyMiniController, "simulated": SimulatedController}


@dataclass
class RobotRegistration:
    """Registration info for a connected robot."""

    robot_id: str
    robot_type: str
    controller: RobotController
    config: dict[str, Any]
    is_primary: bool = False
    media_required: bool = False  # connected with connect(media_required=True) (#1806 PR 2b-i)


@dataclass(frozen=True, slots=True)
class RobotConnectionResult:
    """Atomic result of connecting or reusing a registered robot."""

    controller: RobotController
    registration_key: str
    created: bool


def _connect_controller(controller: RobotController, timeout: float, *, media_required: bool) -> bool:
    """``controller.connect``, passing ``media_required`` only when it is set (#1806 PR 2b-i), so a plugin written
    before the keyword existed still connects as before; :func:`_require_media_parameter` has already refused one
    that cannot take it when it is set."""
    if media_required:
        return bool(controller.connect(timeout=timeout, media_required=True))
    return bool(controller.connect(timeout=timeout))


def _require_media_parameter(controller_class: Any, robot_id: str) -> None:
    """Raise unless ``controller_class.connect`` DECLARES ``media_required`` by name (#1806 PR 2b-i, §3a).

    The twin of :func:`_require_pin_parameter`: a ``**kwargs`` catch-all does not count (it could drop the
    requirement and connect blind), and an unsignaturable ``connect`` is refused rather than guessed. Checked on the
    class, before anything is built.
    """
    import inspect

    name = getattr(controller_class, "__name__", repr(controller_class))
    try:
        params = inspect.signature(controller_class.connect).parameters
    except (TypeError, ValueError, AttributeError) as e:
        raise DeviceMediaUnavailable(
            f"robot {robot_id!r}: {name}.connect cannot be inspected ({e}), so it cannot be shown to require a live "
            "camera; drop --require-media to run without the camera"
        ) from e
    param = params.get("media_required")
    if param is None or param.kind not in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        raise DeviceMediaUnavailable(
            f"robot {robot_id!r}: its controller ({name}) cannot guarantee a live camera (its connect() does not "
            "declare media_required); drop --require-media to run without the camera"
        )


def _require_pin_parameter(controller_class: Any, pin: DevicePin, robot_id: str) -> None:
    """Raise unless ``controller_class``'s constructor can take ``pin`` (a no-op for an unpinned one; §4.1).

    A pinned entry needs a constructor that DECLARES ``expected_identity`` by name: a ``**kwargs`` catch-all does
    not count (it could drop the pin), and an unsignaturable constructor is refused rather than guessed.
    """
    if not pin.is_pinned:
        return
    import inspect

    try:
        params = inspect.signature(controller_class.__init__).parameters
    except (TypeError, ValueError) as e:
        raise DeviceIdentityUnverified(
            f"robot {robot_id!r} pins hardware_id {pin}, and {controller_class.__name__}'s constructor cannot be "
            f"inspected ({e}), so it cannot be shown to take the pin"
        ) from e
    param = params.get("expected_identity")
    if param is None or param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
        raise DeviceIdentityUnverified(
            f"robot {robot_id!r} pins hardware_id {pin}, and {controller_class.__name__} takes no expected_identity, "
            "so it cannot verify the pin"
        )


def _disconnect_logged(controller: Any, robot_id: str, when: str) -> None:
    """Disconnect ``controller`` during a refused connect's cleanup; a failure is logged, never raised over the cause."""
    try:
        controller.disconnect()
    except BaseException as cleanup_error:
        logger.warning("Failed to clean up robot %s %s: %s", robot_id, when, cleanup_error)


def _require_verified(controller: Any, pin: DevicePin, robot_id: str, *, reused: bool) -> None:
    """Raise unless ``controller`` verified ``pin`` on its current connection (a no-op for an unpinned entry).

    Reads the controller's typed ``verified_identity()`` rather than trusting a capability flag a subclass could
    inherit: a plugin whose ``connect()`` override skips the check reports ``UNPINNED`` and is refused (N3/N11).
    """
    if not pin.is_pinned:
        return
    accessor = getattr(controller, "verified_identity", None)
    try:
        verified = accessor() if callable(accessor) else None
    except Exception as e:  # noqa: BLE001 - an accessor that raises verifies nothing; refused, with its cause
        raise DeviceIdentityUnverified(f"robot {robot_id!r}: verified_identity() raised {type(e).__name__}: {e}") from e
    if verified != pin:
        what = "the already-connected controller" if reused else "the controller"
        raise DeviceIdentityUnverified(
            f"robot {robot_id!r} pins hardware_id {pin}, but {what} verified {verified} on its connection"
        )


class RobotRegistry:
    """Singleton registry for managing multiple robot connections.

    The registry allows:
    - Registering controller types (factories)
    - Connecting/disconnecting robots
    - Accessing robots by ID
    - Designating a primary robot
    - Coordinated operations across robots

    Usage:
        registry = RobotRegistry()

        # Register controller types
        registry.register_controller_type("reachy_mini", ReachyMiniController)
        registry.register_controller_type("simulated", SimulatedController)

        # Connect robots
        registry.connect_robot(
            robot_id="reachy_1",
            robot_type="reachy_mini",
            config={"robot_name": "reachy_mini"},
            set_primary=True,
        )

        # Access robots
        primary = registry.primary
        reachy_1 = registry.get_robot("reachy_1")

        # Iterate robots
        for robot_id in registry.list_robots():
            robot = registry.get_robot(robot_id)
            robot.wake_up()

        # Cleanup
        registry.disconnect_all()
    """

    _instance: RobotRegistry | None = None
    _lock = threading.Lock()

    def __new__(cls) -> RobotRegistry:
        """Singleton pattern - return existing instance or create new."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        """Initialize the registry (only once due to singleton)."""
        if getattr(self, "_initialized", False):
            return

        self._controller_types: dict[str, type[RobotController]] = {}
        self._robots: dict[str, RobotRegistration] = {}
        self._primary_id: str | None = None
        self._robots_lock = threading.RLock()

        # Event callbacks
        self._on_connect_callbacks: list[Callable[[str, str], None]] = []
        self._on_disconnect_callbacks: list[Callable[[str], None]] = []

        self._initialized = True

        # Auto-discover external robot plugins via the ``maxim.robots``
        # entry-point group. Lets third-party packages register controllers
        # without modifying core code:
        #
        #     [project.entry-points."maxim.robots"]
        #     atlas = "maxim_atlas.controller:AtlasController"
        #
        # Failures are silent at debug level — a missing optional plugin
        # shouldn't crash the registry.
        self.discover_plugins()

    def discover_plugins(self) -> None:
        """Discover and register robot controllers from the ``maxim.robots`` entry-point group.

        The one plugin discovery (``api`` calls it too). An entry point named after a built-in type
        (``reachy_mini``, ``simulated``) is skipped with a WARNING: built-ins always win (D18, #1806), so a plugin can
        never replace the Reachy controller and its motion-safety clamps.
        """
        try:
            from importlib.metadata import entry_points
        except ImportError:
            return

        try:
            eps = entry_points(group="maxim.robots")
        except Exception as e:
            logger.debug("entry_points() lookup failed: %s", e)
            return

        for ep in eps:
            if ep.name in BUILTIN_TYPE_NAMES:  # before load(): the plugin's module code never runs (review 1d-i A3)
                if ep.name not in _WARNED_BUILTIN_PLUGINS:
                    _WARNED_BUILTIN_PLUGINS.add(ep.name)
                    logger.warning(
                        "Robot plugin %r (%s) not loaded: %r is a built-in controller type, and built-ins always "
                        "win (D18); register the plugin under its own name",
                        ep.name,
                        getattr(ep, "value", "?"),
                        ep.name,
                    )
                continue
            try:
                controller_class = ep.load()
                if not isinstance(controller_class, type) or not issubclass(controller_class, RobotController):
                    logger.warning(
                        "Entry-point %s did not yield a RobotController subclass; got %r",
                        ep.name,
                        controller_class,
                    )
                    continue
                self.register_controller_type(ep.name, controller_class)  # the one D18 enforcement point
                logger.info(
                    "Auto-registered robot plugin: %s -> %s",
                    ep.name,
                    controller_class.__name__,
                )
            except Exception as e:
                logger.debug("Failed to load robot plugin %s: %s", ep.name, e)

    # ─────────────────────────────────────────────────────────────────────────
    # Controller Type Registration
    # ─────────────────────────────────────────────────────────────────────────

    def register_controller_type(
        self,
        robot_type: str,
        controller_class: type[RobotController],
    ) -> None:
        """Register a controller class for a robot type.

        Args:
            robot_type: Type identifier (e.g., "reachy_mini", "simulated").
            controller_class: Controller class to instantiate for this type.

        Raises:
            BuiltinControllerTypeTaken: ``robot_type`` names a built-in type and ``controller_class`` is not that
                built-in's class (D18, #1806): a plugin or embedder can never replace the Reachy controller.
        """
        if robot_type in BUILTIN_TYPE_NAMES and controller_class is not _builtin_types()[robot_type]:
            raise BuiltinControllerTypeTaken(
                f"{robot_type!r} is a built-in controller type; {controller_class.__name__} cannot replace it (D18). "
                "Register it under its own robot_type."
            )
        self._controller_types[robot_type] = controller_class
        logger.debug("Registered controller type: %s -> %s", robot_type, controller_class.__name__)

    def get_controller_types(self) -> list[str]:
        """Get list of registered controller types."""
        return list(self._controller_types.keys())

    # ─────────────────────────────────────────────────────────────────────────
    # Robot Connection
    # ─────────────────────────────────────────────────────────────────────────

    def connect_robot(
        self,
        robot_id: str,
        robot_type: str,
        config: dict[str, Any] | None = None,
        *,
        set_primary: bool = False,
        timeout: float = 30.0,
        expected_identity: DevicePin = DevicePin.UNPINNED,
        media_required: bool = False,
    ) -> RobotController | None:
        """Connect a robot.

        Args:
            robot_id: Unique identifier for this robot.
            robot_type: Type of robot (must be registered).
            config: Configuration dict passed to controller.
            set_primary: If True, set this robot as the primary.
            timeout: Connection timeout in seconds.
            expected_identity: The robots.yaml entry's ``hardware_id:`` pin (#1806 PR 1b); see
                :meth:`connect_robot_with_status`.
            media_required: The run needs the robot's camera (#1806 PR 2b-i); see :meth:`connect_robot_with_status`.

        Returns:
            Connected RobotController, or None if connection failed.

        Raises:
            DeviceConnectRefused: a pinned connect was refused (never ``None`` for a pinned entry's refusal).
        """
        result = self.connect_robot_with_status(
            robot_id=robot_id,
            robot_type=robot_type,
            config=config,
            set_primary=set_primary,
            timeout=timeout,
            expected_identity=expected_identity,
            media_required=media_required,
        )
        return result.controller if result is not None else None

    def connect_robot_with_status(
        self,
        robot_id: str,
        robot_type: str,
        config: dict[str, Any] | None = None,
        *,
        set_primary: bool = False,
        timeout: float = 30.0,
        expected_identity: DevicePin = DevicePin.UNPINNED,
        media_required: bool = False,
    ) -> RobotConnectionResult | None:
        """Atomically connect or reuse a robot and report ownership.

        Unlike a preflight ``get_robot()`` followed by ``connect_robot()``, the
        ``created`` flag is decided under the registry lock. This lets callers
        clean up only connections they actually created.

        ``expected_identity`` (#1806 PR 1b, approach note §4.1): a PINNED entry connects only through a controller
        class whose constructor declares an ``expected_identity`` parameter (passed outside the signature filter),
        and only if ``controller.verified_identity()`` equals the pin after ``connect``. A reused registration must
        already be verified for the same pin. Each refusal raises a typed
        :class:`~maxim.exceptions.DeviceConnectRefused` subclass, never ``None``; a pinned connect's own refusals
        propagate as raised. ``config`` may not carry ``expected_identity`` itself: the pin comes from the entry.

        ``media_required`` (#1806 PR 2b-i, approach note §3a) is passed to ``controller.connect`` for this connect
        only. A controller class whose ``connect`` does not declare it is refused before anything is built
        (:class:`~maxim.exceptions.DeviceMediaUnavailable`), and a required connect that does not connect raises
        rather than returning ``None``, so the run never goes headless. A reused registration must itself have been
        connected with it; a reuse trusts that connect's check (liveness is a connect-time guarantee).
        """
        if not isinstance(expected_identity, DevicePin):
            raise TypeError(f"expected_identity must be a DevicePin, got {type(expected_identity).__name__}")
        if config is not None and "expected_identity" in config:
            raise RobotsConfigError(
                f"robot {robot_id!r}: 'expected_identity' is set from the entry's hardware_id:, never from config:"
            )
        refused = self.pinned_type_refusal(robot_type, expected_identity, robot_id)
        if refused is not None:  # before anything is built (wire N10: a pinned entry never silently gets no robot)
            raise refused
        if media_required:
            self._require_media_type(robot_type, robot_id)
        if robot_type not in self._controller_types:
            logger.error("Unknown robot type: %s (registered: %s)", robot_type, list(self._controller_types.keys()))
            return None

        with self._robots_lock:
            if robot_id in self._robots:
                registration = self._robots[robot_id]
                try:
                    registration_is_live = registration.controller.is_connected()
                except Exception:
                    registration_is_live = False
                if not registration_is_live:
                    logger.warning("Replacing stale disconnected robot registration: %s", robot_id)
                    self.disconnect_robot(robot_id)
                elif registration.robot_type != robot_type:
                    logger.error(
                        "Robot ID %s is already registered as type %s, not requested type %s",
                        robot_id,
                        registration.robot_type,
                        robot_type,
                    )
                    if expected_identity.is_pinned:  # review A1/W1: a pinned entry never gets None (headless)
                        raise DeviceIdentityUnverified(
                            f"robot {robot_id!r} pins hardware_id {expected_identity}, but that id is already "
                            f"connected as type {registration.robot_type!r}, not {robot_type!r}"
                        )
                    if media_required:  # §3a: a required camera never becomes a headless run
                        raise DeviceConfigRefused(
                            f"robot {robot_id!r} is already connected as type {registration.robot_type!r}, not "
                            f"{robot_type!r}, and this run requires its camera"
                        )
                    return None
                else:
                    logger.warning("Robot already connected: %s", robot_id)
                    # S9: a reuse is checked before set_primary, against what the live controller VERIFIED.
                    _require_verified(registration.controller, expected_identity, robot_id, reused=True)
                    if media_required and not registration.media_required:
                        raise DeviceMediaUnavailable(
                            f"robot {robot_id!r} is already connected without the camera guarantee this run needs; "
                            "disconnect it first"
                        )
                    if set_primary:
                        self.set_primary(robot_id)
                    return RobotConnectionResult(
                        controller=registration.controller,
                        registration_key=robot_id,
                        created=False,
                    )

            config = config or {}
            controller_class = self._controller_types[robot_type]
            pin_kwargs: dict[str, Any] = {"expected_identity": expected_identity} if expected_identity.is_pinned else {}

            # robots.yaml's free-form ``config:`` dict legitimately carries
            # WIRING-layer keys the controller constructor does not accept
            # (``body`` — the SEM body declaration read by
            # _resolve_body_wiring; ``audio_localization`` — the DoA feed
            # opt-out). Splatting those raised TypeError and silently
            # produced "Failed to connect" for a perfectly valid config, so
            # filter to the constructor's accepted kwargs and log what was
            # set aside. Controllers declaring ``**kwargs`` get everything.
            ctor_config = dict(config)
            try:
                import inspect

                sig = inspect.signature(controller_class.__init__)
                params = sig.parameters
                if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    known = set(params) - {"self"}
                    dropped = sorted(k for k in config if k not in known)
                    if dropped:
                        logger.debug(
                            "connect_robot(%s): config keys not taken by %s constructor "
                            "(wiring-layer keys, read elsewhere): %s",
                            robot_id,
                            controller_class.__name__,
                            dropped,
                        )
                    ctor_config = {k: v for k, v in config.items() if k in known}
            except (TypeError, ValueError):
                pass  # unsignaturable constructor — fall back to the raw dict

            try:
                controller = controller_class(robot_id=robot_id, **ctor_config, **pin_kwargs)
            except TypeError as e:
                # Try without robot_id if controller doesn't expect it
                logger.debug("Retrying controller init without robot_id: %s", e)
                controller = controller_class(**ctor_config, **pin_kwargs)

            logger.info("Connecting robot: %s (type=%s)", robot_id, robot_type)

            try:
                connected = _connect_controller(controller, timeout, media_required=media_required)
            except BaseException:
                try:
                    controller.disconnect()
                except BaseException as cleanup_error:
                    logger.warning(
                        "Failed to clean up robot %s after connection error: %s",
                        robot_id,
                        cleanup_error,
                    )
                raise
            if not connected:
                logger.error("Failed to connect robot: %s", robot_id)
                _disconnect_logged(controller, robot_id, "after unsuccessful connection")
                if expected_identity.is_pinned:  # review A1/W1: a plugin's False never makes a pinned run headless
                    raise DeviceUnreachable(
                        f"robot {robot_id!r} pins hardware_id {expected_identity}, and its controller's connect() "
                        "returned False"
                    )
                if media_required:  # §3a (2b-i review, all three lenses): never headless, never blind
                    raise DeviceUnreachable(
                        f"robot {robot_id!r} did not connect, and this run requires its camera (--require-media), "
                        "so it does not run headless; see the log above"
                    )
                return None
            try:
                _require_verified(controller, expected_identity, robot_id, reused=False)
            except BaseException:
                # A raising disconnect must not replace the refusal (review E2): the CLI's exit 2 rests on its type.
                _disconnect_logged(controller, robot_id, "after an unverified connection")
                raise

            registration = RobotRegistration(
                robot_id=robot_id,
                robot_type=robot_type,
                controller=controller,
                config=config,
                is_primary=set_primary,
                media_required=media_required,
            )

            self._robots[robot_id] = registration

            if set_primary or self._primary_id is None:
                self._primary_id = robot_id

            # Notify callbacks
            for callback in self._on_connect_callbacks:
                try:
                    callback(robot_id, robot_type)
                except Exception as e:
                    logger.error("Connect callback error: %s", e)

            logger.info("Robot connected: %s (primary=%s)", robot_id, set_primary or self._primary_id == robot_id)
            return RobotConnectionResult(
                controller=controller,
                registration_key=robot_id,
                created=True,
            )

    def register_builtin_types(self) -> None:
        """Register the built-in controller types (``reachy_mini``, ``simulated``), replacing whatever held the name.

        The ONE list of built-ins (:data:`BUILTIN_TYPE_NAMES`, :func:`_builtin_types`): ``api``,
        ``config.setup_robots_from_config``, doctor and ``selfy`` call this, so doctor's registry sees what a run's
        sees. Built-ins always win (D18, #1806). Reachy's optional SDK is imported lazily by ``connect()``, so
        registering its wrapper is safe in a core-only install.
        """
        for name, cls in _builtin_types().items():
            replaced = self._controller_types.get(name)
            if replaced is not None and replaced is not cls:
                logger.warning("Controller type %r: %s replaced by the built-in (D18)", name, replaced.__name__)
            self._controller_types[name] = cls

    def _require_media_type(self, robot_type: str, robot_id: str) -> None:
        """A required-camera connect's type check, before anything is built: a registered type whose ``connect``
        declares ``media_required`` (:func:`_require_media_parameter`), else a typed refusal, never ``None``."""
        controller_class = self._controller_types.get(robot_type)
        if controller_class is None:
            raise DeviceConfigRefused(
                f"robot {robot_id!r}: type {robot_type!r} is not a registered controller type (registered: "
                f"{sorted(self._controller_types)}), and this run requires its camera"
            )
        _require_media_parameter(controller_class, robot_id)

    def pinned_type_refusal(
        self, robot_type: str, pin: DevicePin, robot_id: str
    ) -> RobotsConfigError | DeviceIdentityUnverified | None:
        """Why ``robot_type`` cannot connect an entry pinned to ``pin``, or ``None`` (always ``None`` unpinned).

        The ONE check of the type (review DE3): :meth:`connect_robot_with_status` raises what this returns, and
        ``maxim doctor`` renders it, so doctor never calls a pinned entry connectable that the run refuses. An
        unregistered type is a ``RobotsConfigError``; a controller class that does not declare ``expected_identity``
        is a ``DeviceIdentityUnverified`` (``_require_pin_parameter``).
        """
        if not pin.is_pinned:
            return None
        controller_class = self._controller_types.get(robot_type)
        if controller_class is None:
            return RobotsConfigError(
                f"robot {robot_id!r} pins hardware_id {pin} but its type {robot_type!r} is not a registered "
                f"controller type (registered: {sorted(self._controller_types)})"
            )
        try:
            _require_pin_parameter(controller_class, pin, robot_id)
        except DeviceIdentityUnverified as e:
            return e
        return None

    def disconnect_robot(self, robot_id: str) -> bool:
        """Disconnect a robot.

        Args:
            robot_id: ID of robot to disconnect.

        Returns:
            True if robot was disconnected.
        """
        with self._robots_lock:
            if robot_id not in self._robots:
                logger.warning("Robot not found: %s", robot_id)
                return False

            registration = self._robots[robot_id]

            try:
                registration.controller.disconnect()
            except Exception as e:
                logger.error("Error disconnecting robot %s: %s", robot_id, e)
                return False

            del self._robots[robot_id]

            if self._primary_id == robot_id:
                # Promote next robot to primary, or None if empty
                self._primary_id = next(iter(self._robots.keys()), None)
                if self._primary_id:
                    self._robots[self._primary_id].is_primary = True

            # Notify callbacks
            for callback in self._on_disconnect_callbacks:
                try:
                    callback(robot_id)
                except Exception as e:
                    logger.error("Disconnect callback error: %s", e)

            logger.info("Robot disconnected: %s", robot_id)
            return True

    def disconnect_all(self) -> None:
        """Disconnect all robots."""
        with self._robots_lock:
            robot_ids = list(self._robots.keys())

        for robot_id in robot_ids:
            self.disconnect_robot(robot_id)

    # ─────────────────────────────────────────────────────────────────────────
    # Robot Access
    # ─────────────────────────────────────────────────────────────────────────

    def get_robot(self, robot_id: str) -> RobotController | None:
        """Get a robot by ID.

        Args:
            robot_id: Robot identifier.

        Returns:
            RobotController, or None if not found.
        """
        with self._robots_lock:
            registration = self._robots.get(robot_id)
            return registration.controller if registration else None

    @property
    def primary(self) -> RobotController | None:
        """Get the primary robot controller."""
        with self._robots_lock:
            if self._primary_id is None:
                return None
            registration = self._robots.get(self._primary_id)
            return registration.controller if registration else None

    @property
    def primary_id(self) -> str | None:
        """Get the primary robot's ID."""
        return self._primary_id

    def set_primary(self, robot_id: str) -> bool:
        """Set a robot as the primary.

        Args:
            robot_id: ID of robot to set as primary.

        Returns:
            True if primary was set.
        """
        with self._robots_lock:
            if robot_id not in self._robots:
                logger.warning("Cannot set primary - robot not found: %s", robot_id)
                return False

            # Demote old primary
            if self._primary_id and self._primary_id in self._robots:
                self._robots[self._primary_id].is_primary = False

            self._primary_id = robot_id
            self._robots[robot_id].is_primary = True
            logger.info("Primary robot set: %s", robot_id)
            return True

    def list_robots(self) -> list[str]:
        """Get list of connected robot IDs."""
        with self._robots_lock:
            return list(self._robots.keys())

    def list_robots_by_type(self, robot_type: str) -> list[str]:
        """Get list of robot IDs of a specific type."""
        with self._robots_lock:
            return [reg.robot_id for reg in self._robots.values() if reg.robot_type == robot_type]

    @property
    def robot_count(self) -> int:
        """Get number of connected robots."""
        with self._robots_lock:
            return len(self._robots)

    # ─────────────────────────────────────────────────────────────────────────
    # Event Callbacks
    # ─────────────────────────────────────────────────────────────────────────

    def on_connect(self, callback: Callable[[str, str], None]) -> None:
        """Register callback for robot connection events.

        Callback receives (robot_id, robot_type).
        """
        self._on_connect_callbacks.append(callback)

    def on_disconnect(self, callback: Callable[[str], None]) -> None:
        """Register callback for robot disconnection events.

        Callback receives (robot_id,).
        """
        self._on_disconnect_callbacks.append(callback)

    # ─────────────────────────────────────────────────────────────────────────
    # Coordinated Operations
    # ─────────────────────────────────────────────────────────────────────────

    def wake_all(self) -> dict[str, bool]:
        """Wake up all connected robots.

        Returns:
            Dict mapping robot_id to success status.
        """
        results = {}
        with self._robots_lock:
            for robot_id, registration in self._robots.items():
                try:
                    results[robot_id] = bool(as_outcome(registration.controller.wake_up()))
                except Exception as e:
                    logger.error("Failed to wake robot %s: %s", robot_id, e)
                    results[robot_id] = False
        return results

    def sleep_all(self) -> dict[str, bool]:
        """Put all connected robots to sleep.

        Returns:
            Dict mapping robot_id to success status.
        """
        results = {}
        with self._robots_lock:
            for robot_id, registration in self._robots.items():
                try:
                    results[robot_id] = bool(as_outcome(registration.controller.goto_sleep()))
                except Exception as e:
                    logger.error("Failed to sleep robot %s: %s", robot_id, e)
                    results[robot_id] = False
        return results

    def move_all(
        self,
        target: "MotionTarget",
        robot_ids: list[str] | None = None,
    ) -> dict[str, bool]:
        """Move multiple robots to the same target pose.

        Args:
            target: Target pose for all robots.
            robot_ids: Optional list of robot IDs. If None, moves all robots.

        Returns:
            Dict mapping robot_id to success status.
        """

        results = {}
        with self._robots_lock:
            ids_to_move = robot_ids if robot_ids else list(self._robots.keys())
            for robot_id in ids_to_move:
                registration = self._robots.get(robot_id)
                if registration is None:
                    results[robot_id] = False
                    continue
                try:
                    results[robot_id] = bool(as_outcome(registration.controller.goto_target(target)))
                except Exception as e:
                    logger.error("Failed to move robot %s: %s", robot_id, e)
                    results[robot_id] = False
        return results

    def look_at_all(
        self,
        target: "PixelTarget",
        robot_ids: list[str] | None = None,
    ) -> dict[str, bool]:
        """Make multiple robots look at the same pixel coordinate.

        Args:
            target: Target pixel coordinates.
            robot_ids: Optional list of robot IDs. If None, all robots look.

        Returns:
            Dict mapping robot_id to success status.
        """

        results = {}
        with self._robots_lock:
            ids_to_look = robot_ids if robot_ids else list(self._robots.keys())
            for robot_id in ids_to_look:
                registration = self._robots.get(robot_id)
                if registration is None:
                    results[robot_id] = False
                    continue
                try:
                    results[robot_id] = bool(as_outcome(registration.controller.look_at_pixel(target)))
                except Exception as e:
                    logger.error("Failed look_at for robot %s: %s", robot_id, e)
                    results[robot_id] = False
        return results

    def center_all(
        self,
        duration: float = 0.5,
        robot_ids: list[str] | None = None,
    ) -> dict[str, bool]:
        """Center vision on all robots.

        Args:
            duration: Movement duration in seconds.
            robot_ids: Optional list of robot IDs. If None, centers all robots.

        Returns:
            Dict mapping robot_id to success status.
        """
        results = {}
        with self._robots_lock:
            ids_to_center = robot_ids if robot_ids else list(self._robots.keys())
            for robot_id in ids_to_center:
                registration = self._robots.get(robot_id)
                if registration is None:
                    results[robot_id] = False
                    continue
                try:
                    results[robot_id] = bool(as_outcome(registration.controller.center_vision(duration)))
                except Exception as e:
                    logger.error("Failed to center robot %s: %s", robot_id, e)
                    results[robot_id] = False
        return results

    def get_all_poses(self) -> dict[str, dict[str, float]]:
        """Get current poses from all robots.

        Returns:
            Dict mapping robot_id to pose dict.
        """
        results = {}
        with self._robots_lock:
            for robot_id, registration in self._robots.items():
                try:
                    results[robot_id] = registration.controller.get_current_pose()
                except Exception as e:
                    logger.error("Failed to get pose for robot %s: %s", robot_id, e)
                    results[robot_id] = {}
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # Testing Support
    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance (for testing only)."""
        with cls._lock:
            if cls._instance is not None:
                cls._instance.disconnect_all()
                cls._instance = None

    def __repr__(self) -> str:
        return (
            f"RobotRegistry(robots={len(self._robots)}, "
            f"primary={self._primary_id!r}, "
            f"types={list(self._controller_types.keys())})"
        )
