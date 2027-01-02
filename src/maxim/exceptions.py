"""Custom exception hierarchy for Maxim.

Provides specific exception types for different error categories,
enabling more precise error handling and better debugging.

Usage::

    from maxim.exceptions import MaximConnectionError, ToolExecutionError

    try:
        robot.connect()
    except MaximConnectionError as e:
        logger.error("Robot connection failed: %s", e)
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Literal


class MaximError(Exception):
    """Base exception for all Maxim-related errors.

    All custom exceptions in Maxim inherit from this base class,
    allowing catch-all handling when needed:

        try:
            ...
        except MaximError as e:
            logger.error("Maxim operation failed: %s", e)
    """

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        """Initialize with message and optional context.

        Args:
            message: Human-readable error description.
            context: Additional context for debugging (logged, not displayed).
        """
        super().__init__(message)
        self.message = message
        self.context = context or {}

    def __str__(self) -> str:
        return self.message


def _rebuild_with_state(cls: type[BaseException], args: tuple[Any, ...], state: dict[str, Any]) -> BaseException:
    """Rebuild an exception whose ``__init__`` takes keyword-only fields, for pickle and copy: ``cls.__new__`` plus
    its ``args`` and attribute ``state``, without calling ``__init__`` (a subclass may narrow its signature, as
    ``tunnel.keys.LeaderKeyMissing`` does). Used by the ``__reduce__`` of :class:`KeyFileUnusable`,
    :class:`CampaignUnloadable` and :class:`CliOptionsRefused`."""
    obj = cls.__new__(cls, *args)
    obj.args = args
    obj.__dict__.update(state)
    return obj


class KeyFileUnusable(MaximError, RuntimeError):
    """A key file exists but cannot be used, so it is refused rather than read as absent or overwritten.

    Key-neutral base of every key-file refusal (#1402): ``tunnel.keys.ensure_key`` (the mesh key) and
    ``ensure_console_token`` raise it plainly; ``tunnel.keys.LeaderKeyError`` (a leader's mesh key, also a
    :class:`LeaderRefusal`) and its subclasses build on it. ``path`` is the resolved file, ``reason`` names what is
    wrong with it and ``fix_hint`` says how to repair it. Generating a new key over the file would silently rotate it
    and 401 every peer or device holding the old one.
    """

    def __init__(self, *, path: Path, reason: str, fix_hint: str, message: str | None = None) -> None:
        self.path = path
        self.reason = reason
        self.fix_hint = fix_hint
        super().__init__(message or f"key file unusable ({reason}): {path}")

    def __reduce__(self) -> tuple[Any, ...]:
        # Keyword-only fields (and subclasses that narrow them): rebuilt from state, so pickle and copy round-trip.
        return (_rebuild_with_state, (type(self), self.args, dict(self.__dict__)))


class StopStillPending(MaximError, RuntimeError):
    """Something refused to start while a process stop request is set: a console (#1438 PR 1b) or a simulation
    (PR 1c).

    The request is cleared only by the owner that made it, after a stop that finished; a stop that overran its budget
    (a campaign or a session end still running) leaves it set. Starting anyway would build loops and LLM workers that
    are born stopped. ``reason`` is the pending request's reason; ``refused`` names what refused, when it is not the
    console (a simulation's stop is usually still in progress, not overrun).
    """

    def __init__(self, reason: str, *, refused: str = "") -> None:
        self.reason = reason
        if refused:
            message = f"{refused} not started: a process stop ({reason!r}) is in progress or did not finish"
        else:
            message = (
                f"refusing to start: an earlier stop ({reason!r}) has not finished; restart the process to recover"
            )
        super().__init__(message)


class LLMServerPortBusy(MaximError, RuntimeError):
    """The port this process would spawn its llama-cpp-server on is held by a listener it cannot reuse: a keyed
    server that stayed busy for the whole spawn budget, a server that answers without a key, or something that is not
    a llama-cpp-server (#1344 PR 3a). Nothing is killed: a server maxim did not start is the operator's to stop.

    Not a :class:`LeaderRefusal`: server mode reports it NOT READY and stays up behind its proxy (``peer restart``
    still reaches it), and the CLI exits 2 with ``fix_hint``. Raised by ``runtime/llm_server.py::preflight_spawn``.
    """

    fix_hint = (
        "Wait for that server to finish (a leader's server is busy while it generates), reuse it with the same model, "
        "or stop the process named above; then start maxim again."
    )

    def __init__(self, port: int, listener: str, why: str) -> None:
        super().__init__(
            f"port {port} is held by {listener}, which {why}: this process cannot reuse it, and will not spawn a "
            "second llama-cpp-server beside it (it would load the model again and fail to bind)"
        )
        self.port = port


class LLMSwapRefused(MaximError, RuntimeError):
    """A hot swap (the leader proxy's llm-swap admin route) this process will not do, for a reason the operator can
    act on (#1408).
    The message and ``fix_hint`` are static, so the leader proxy returns both as a 409
    (``leader_proxy.py::_ProxyHandler._handle_admin_llm_swap``) instead of a generic 500. Raised by
    ``runtime/lane_backends.py::_swap_key`` when no llama-cpp-server started by this process is there to swap.

    Not a :class:`LeaderRefusal`: a swap refusal is not a security refusal. A ``RuntimeError``, so a caller catching
    that still catches it.
    """

    fix_hint = "Restart maxim on the leader with the new model."


class LLMSwapInProgress(LLMSwapRefused):
    """Another hot swap is running in this process (``lane_backends.py::swap_llm_server``'s swap lock is held)."""

    fix_hint = "Wait for the running swap to finish, then check `maxim peer llm --status`."


class LeaderRefusal(MaximError, RuntimeError):
    """A process refused to serve because doing so would be unauthenticated or over-exposed.

    Base of ``tunnel.keys.LeaderKeyError`` (a leader with no usable key),
    ``runtime.leader_proxy.ProxyAuthError`` (a proxy port held by something
    that is not an authenticated LeaderProxy) and
    ``runtime.local_server_spawner.LLMServerExposureError`` (a llama-cpp-server
    answering without its key, or reachable on the LAN). A broad
    ``except Exception`` that would degrade to "run without the LLM" must
    re-raise this first: a security refusal is not an availability fallback.
    """


class ContainmentRootRefused(MaximError, RuntimeError):
    """A file-tool containment root (the ``.maxim_workspace`` folder, or an override root) is a symbolic link.

    Maxim would otherwise take the link's target as an allowed root, so the agent's file tools could read and write
    outside the working directory (#1811). Raised before any directory is created through the link. A broad
    ``except Exception`` around STARTING a run must re-raise it: a refused root is not a startup failure to degrade
    around. A tool that meets it mid-run (``request_directory_change``) reports it as that tool's failure instead.
    """

    fix_hint = "Replace the link with a real directory, or remove it."


class SandboxUnavailable(MaximError, RuntimeError):
    """A simulation's sandbox could not be built, so the run refuses to start (#1596).

    Raised by ``simulation/orchestrator.py::_setup_sim_sandbox``; the message carries the cause. Running on without
    one would hand the agent its file tools rooted in the operator's working directory, with less isolation than was
    asked for. ``--sandbox auto`` falls back to a host tmpdir inside ``create_sandbox`` only when no Docker daemon
    answers; a daemon that answers but cannot start the container (an image it cannot pull, a full disk) refuses
    here, as does a tmpdir sandbox that cannot be made.
    """

    fix_hint = (
        "Fix the cause in the message (start Docker, or let it pull the image), "
        "or pass `--sandbox tmpdir` for host-side isolation."
    )


def _security_refusals() -> tuple[type[BaseException], ...]:
    from maxim._offline import OfflineRefusal  # a stdlib-only leaf: no cycle

    return (LeaderRefusal, OfflineRefusal, ContainmentRootRefused, SandboxUnavailable)


SECURITY_REFUSALS: tuple[type[BaseException], ...] = _security_refusals()
"""What a broad ``except Exception`` around starting a run or building the LLM must re-raise before it degrades:
:class:`LeaderRefusal`, ``maxim._offline.OfflineRefusal`` (the offline latch refused a lane, #1315 item 10a),
:class:`ContainmentRootRefused` (a file-tool root is a symbolic link, #1811) and :class:`SandboxUnavailable` (a sim
whose sandbox could not be built, #1596). None is an outage, so none may fall back to "run without the LLM", to
another router, or to a run without its containment or its sandbox."""


class AdvisorError(MaximError):
    """Base of the observer's errors (``maxim.advisor``, #1315 items 1 and 5), so an embedder catches them in one."""


class AdvisorLogBroken(AdvisorError, RuntimeError):
    """The observer's proposal and refusal log refused a write (#1315 item 5).

    An earlier ``OSError`` (a write or fsync that failed, a full disk) marked the log broken, or it was closed. The
    log never writes to that fd again, so a torn line can only be the file's last one. The turn that hit it reports
    ``error``.
    """


class AdvisorCompositionError(AdvisorError, ValueError):
    """``maxim.advisor.open()`` refused to build the observer (#1315 item 1, §4.2 "Refusals at open()").

    A pinned code-loading variable is set, the model is not an existing regular file, the home or report directory
    is missing, not writable, a symlink or overlaps the other, a limit is out of range, the backend failed to
    load, or the platform is not POSIX, so the offline latch refused (#1687; ``__cause__`` is the latch's
    ``OfflineUnsupportedPlatform``). Nothing was built, so there is no report.
    """


class AdvisorInputError(AdvisorError, ValueError):
    """``AdvisorSession.ingest`` refused a batch before any turn ran: a malformed event, or a missing ``cursor``
    once cursors are in play (§1A.8 "Cursors")."""


class AdvisorReportWriteFailed(AdvisorError, RuntimeError):
    """``AdvisorSession.ingest`` could not write its report durably (#1315 item 1, review S5/W2). The turn's log
    records stand; the session's cursor did not advance, so the caller re-feeds the batch (§1A.8 "Cursors")."""


class AdvisorStopped(AdvisorError, RuntimeError):
    """``AdvisorSession.ingest`` was called on a stopped session (``request_stop``); no turn ran (§1A.8)."""


class SealedRegistryError(AdvisorError, TypeError):
    """A write to the observer's sealed tool registry: its contents are fixed at ``open()`` (§4.2)."""


class AdvisorLogMalformed(AdvisorError, ValueError):
    """``maxim.advisor.log.read_log`` found a log it cannot vouch for (#1315 item 5).

    No header, a second header, a bad line before the last, a record after the close record, or a ``seq`` that does
    not rise. Only a torn final line is dropped silently: a crash mid-append can only tear the last one.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Connection Errors
# ─────────────────────────────────────────────────────────────────────────────


class MaximConnectionError(MaximError):
    """Robot connection issues.

    Raised when:
    - Initial connection to Reachy Mini fails
    - Connection is lost during operation
    - Reconnection attempts fail
    """

    pass


class ConnectionTimeoutError(MaximConnectionError):
    """Connection attempt timed out."""

    pass


class ConnectionLostError(MaximConnectionError):
    """Connection was lost during operation."""

    pass


class ReconnectionFailedError(MaximConnectionError):
    """Automatic reconnection failed after multiple attempts."""

    pass


class DeviceConnectRefused(MaximConnectionError):
    """A connect to a robots.yaml entry that pins ``hardware_id:`` was refused or failed (#1806 PR 1b), or the run's
    robot selection was refused before any connect (:class:`DeviceSelectionRefused`, PR 1c).

    A pinned connect never falls back to headless mode: ``ReachyMiniController.connect`` and the registry raise one
    of the subclasses below instead of returning ``False``, and the robot run renders the message and ``fix_hint``
    and exits 2 (``cli._run_error_exit``, plan D13'). Each subclass names one cause, so a caller (the §4.5 reconnect)
    can tell "retry later" from "a different robot answers here".
    """

    fix_hint = "Run `maxim doctor` to see which check failed."


class DeviceUnreachable(DeviceConnectRefused):
    """The pinned robot could not be reached or connected: resolution, TCP, the daemon status, its version or state,
    or an SDK failure during the connect. Retryable: the §4.5 reconnect keeps its retry and backoff for this one,
    and only this one."""

    fix_hint = (
        "Check that the robot is on and reachable, then run `maxim doctor`. If DHCP moved a pinned robot on "
        "the network (not a tunnel or onboard entry), `maxim device relocate <name>` finds it again. A pinned entry never falls back to headless mode."
    )


class DeviceConfigRefused(DeviceConnectRefused):
    """A local setting refuses the connect: a proxy the SDK would route the robot connection
    through (or an SDK client that cannot be asked), a dial address that is not
    the robot's (loopback, link-local, multicast), LOCAL media on an entry not proven to run on the robot, a
    ``tunnel: true`` entry without ``host:`` or whose local port is taken, a missing or mismatched local SDK. Raised
    by a pinned connect, and by any controller's ``reconnect`` whose SDK vanished mid-run. Not retryable: the §4.5
    reconnect ends the run on it, as on an identity failure (reviews A2, D2A3). The subset no robot at any address
    could pass (the proxy rule, a missing or pre-1.5 local SDK) is :class:`DeviceLocalRefused`; an SDK version
    mismatch against the daemon that answered stays this class, since another robot may not have it."""

    fix_hint = (
        "Fix the setting the message names (robots.yaml, the proxy environment or the SDK), then run `maxim doctor`."
    )


class DeviceLocalRefused(DeviceConfigRefused):
    """A :class:`DeviceConfigRefused` that no robot at any address could avoid: the control-path proxy rule (a proxy
    the SDK would use, or SDK clients that cannot be asked, ``identity.proxy_refusal``), or a local SDK that is
    missing or pre-1.5 (a pinned connect, a reconnect, ``identity.transport_error``). Unlike an
    SDK version mismatch, which depends on whichever daemon answers, it does not say the address is wrong, so
    ``maxim.devices.relocate`` reports it rather than browse (#1806 PR 3, review DX-1/DW-1)."""

    fix_hint = (
        "Fix the local setting the message names, then run `maxim doctor`: for a proxy, add the robot's address to "
        "NO_PROXY and no_proxy; for the SDK, install the reachy extra (pip install 'pymaxim[reachy]')."
    )


class DeviceMediaUnavailable(DeviceConnectRefused):
    """A connect would leave the run WITHOUT the robot media it needs. Never retried; the run stops (exit 2) rather
    than continue blind or deaf. Three cases:

    - §3a (#1806 PR 2b-i): a connect that requires the camera (``--require-media``,
      ``connect(media_required=True)``, pinned or not) would go without it: a ``no_media`` backend (configured, or
      forced before ``ReachyMini(`` so nothing is released), a session without a camera, a camera that gives no frame
      in time, or a controller type that cannot take the requirement.

    - D16 (#1806 PR 1b-ii): the media target can no longer be shown to be the pinned robot (its ``wlan_ip`` changed
      or stopped answering with the pin, a proxy appeared, a carried media release could not be undone). Raised
      before ``ReachyMini(``, so the daemon's media is not released by it.
    - D19 (#1806 PR 1c): the reconnect connected with media, but the SDK came back without a stream the run had.
      Raised after the session's identity check and before the motion latch clears; the connect's cleanup
      (``_fail_connect``) re-acquires any media this connect released.
    """

    fix_hint = (
        "The robot's camera (or, on a reconnect, its microphone) could not be verified. Check that the robot's "
        "wlan_ip is reachable from this machine (and not through a proxy), that its robots.yaml entry does not set "
        "media_backend: no_media, and that its media is not held by another client, then start the run again; or "
        "run without the camera by dropping --require-media."
    )


class DeviceSelectionRefused(DeviceConnectRefused):
    """The robot a run asked for is refused (#1806 PR 1c, approach note §3.1). The subclasses name the cause, each
    with its own ``fix_hint``: :class:`DeviceSelectionConflict`, :class:`DeviceNotFound`, :class:`DeviceUnpinned`,
    :class:`DeviceAddressless`; this class itself is raised for a strict selection whose connect then failed
    (D13′: no headless fallback). The robot run renders the message and ``fix_hint`` and exits 2, as for every refused
    pinned connect. A ``DeviceConnectRefused`` (a ``MaximConnectionError``) rather than the plan's
    ``ConfigurationError``, so the run's existing exit-2 routing covers it (review A1)."""

    fix_hint = (
        "Check that the robot is on and reachable (`maxim doctor`); a robot chosen by --device/$MAXIM_DEVICE, or in "
        "a robots.yaml that pins robots, never runs headless."
    )


class DeviceSelectionConflict(DeviceSelectionRefused):
    """``--device`` was given together with a typed ``--robot``/``--robot-name`` (§3.1: the whole definition of a
    conflict, whatever the values)."""

    fix_hint = "Keep one: --device <entry name> (a robots.yaml entry) or --robot-name <daemon name>, not both."


class DeviceNotFound(DeviceSelectionRefused):
    """An explicit device name (``--device``, ``$MAXIM_DEVICE``, a ``maxim.devices`` verb or ``maxim device``) names no
    robots.yaml entry (it matches exactly, with no fallback to the primary), or a typed ``--device`` is empty."""

    fix_hint = "Use an entry name exactly as robots.yaml spells it (`maxim device list` lists them)."


class DeviceUnpinned(DeviceSelectionRefused):
    """The selection lands on a robot without an identity pin where that needs the typed ``--unpinned`` grant: an
    unpinned entry named by ``--device``/``$MAXIM_DEVICE`` (any registry), or, in a registry that pins any robot, a
    legacy resolution that does not land on a pinned entry."""

    fix_hint = (
        "Add --unpinned to run this robot without an identity check, or pin its entry (`maxim device repin <name> "
        "<robot-ip>`; a tunnel entry's hardware_id is set by hand), or name a pinned entry with --device <name>."
    )


class DeviceNameClaimed(DeviceSelectionRefused):
    """An explicit device name is also a mesh node's name (``~/.config/maxim/mesh.yml``): one namespace, so the name
    is refused rather than meaning a robot here and a machine there (#1806 §1). The read-time twin of
    :class:`DeviceNameRefused` (raised by ``select_robot``: ``--device``, ``$MAXIM_DEVICE``, ``maxim.devices.resolve``,
    ``use`` and ``open_controller``); reading the entry (``get``, ``list``, ``check``, ``forget``) is not refused."""

    fix_hint = "Rename the robots.yaml entry (`maxim device rename <old> <new>`) or the mesh node, so the names differ."


class DeviceAddressless(DeviceSelectionRefused):
    """A Reachy entry has nowhere to be looked for: an unpinned entry chosen by a non-legacy surface with no
    ``host:``, ``hostname:`` or ``config.robot_name`` (it would be dialled at a guessed ``<name>.local`` that could be
    another robot; ``--unpinned`` does not lift it), or an entry ``maxim device repin`` would pin that has no
    ``host:``/``hostname:``, the only places a pinned robot is looked for (PR 2-ii)."""

    fix_hint = (
        "Give the entry an address: `maxim device repin <name> <robot-ip>` reads its hardware_id there and saves both, "
        "or add host: <robot-ip> to it in robots.yaml (an unpinned entry may use hostname: or config.robot_name)."
    )


class DeviceIdentityError(DeviceConnectRefused):
    """The daemon that answered is not provably the pinned robot. Never retried: on a mid-run reconnect the
    controller latches its stop (``stop_motion``) and the run ends (§4.5)."""

    fix_hint = (
        "Check your network or DHCP first: another robot (or a simulator) may now answer at this address; for a "
        "network entry (not a tunnel or onboard one), `maxim device relocate <name>` finds where the pinned robot went. Only if "
        "this robot's audio board was replaced is the pin itself stale: then `maxim device repin <name>` saves the "
        "new one after showing it."
    )


class DeviceIdentityMismatch(DeviceIdentityError):
    """The daemon's ``/api/daemon/status`` reports a different ``hardware_id`` than the entry pins, or reports a
    simulation (``simulation_enabled``/``mockup_sim_enabled`` not ``false``). Raised before ``ReachyMini(``: nothing
    on that daemon was touched."""


class DeviceIdentityUnreported(DeviceIdentityError):
    """The daemon reports no ``hardware_id`` at all (off Linux, an older daemon, or the SDK session's status left it
    out). A null identity never matches a pin."""

    fix_hint = (
        "The daemon does not report a hardware_id (it is null off Linux and on older daemons), so a pin cannot be "
        "checked: update the robot's daemon, or set 'hardware_id: unpinned' for this entry."
    )


class DeviceIdentityDivergence(DeviceIdentityError):
    """REST (``/api/daemon/status``) and the SDK session reached DIFFERENT daemons: REST reported the pin, the
    session did not. Raised after ``ReachyMini(``; the session's daemon received the SDK's connect-time commands
    (``SetAutomaticBodyYaw(False)``, and for ``no_media`` a media release), which the ERROR log names. Its media
    ownership is never touched (plan §4.3 step 4).

    ``maxim.devices.relocate`` raises it too (#1806 PR 3, §3d), before anything is dialled by an SDK: two addresses
    report the pin with different ``wlan_ip``, or discovery was cut short (a record or address dropped over a cap, or a
    name left unresolved), so a single match could not be trusted. Its ``fix_hint`` then names ``repin``."""

    fix_hint = (
        "Two daemons answer for this address (an IP conflict, a proxy, or a listener on the tunnel port). Find the "
        "other one before reconnecting; the log names it and how to restore its camera."
    )


class DiscoveryUnavailable(DeviceConnectRefused):
    """mDNS discovery could not run here (#1806 PR 3, §3d): the offline latch is up (chained from its
    ``OfflineRefusal``), the browser could not start (no ``dns-sd`` on macOS, no ``zeroconf``), or the network
    refused it (multicast, UDP 5353). Raised by ``maxim.devices.discover`` and the verbs built on it; nothing was
    dialled. Its message carries no advertised text."""

    fix_hint = (
        "Give the robot's address instead (`maxim device add <name> <host>`, `maxim device repin <name> <host>`), or "
        "check that this machine may use multicast DNS (macOS: System Settings > Privacy & Security > Local Network; "
        "Linux: multicast and UDP 5353 allowed by the firewall)."
    )


class DeviceIdentityUnverified(DeviceIdentityError):
    """The registry connected a pinned entry, but the controller did not verify the pin (its constructor takes no
    ``expected_identity``, or its ``verified_identity()`` is not the pin, e.g. a plugin ``connect()`` override that
    skips the check), or an already-connected controller was never verified for this pin (plan §4.1)."""

    fix_hint = "This controller cannot verify a pin: set 'hardware_id: unpinned' for this entry to connect it."


# ─────────────────────────────────────────────────────────────────────────────
# Tool Execution Errors
# ─────────────────────────────────────────────────────────────────────────────


class ToolExecutionError(MaximError):
    """Tool execution failed.

    Raised when a tool (look_around, move_head, speak, etc.) fails
    during execution.
    """

    def __init__(
        self,
        message: str,
        *,
        tool_name: str | None = None,
        tool_params: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        if tool_name:
            ctx["tool_name"] = tool_name
        if tool_params:
            ctx["tool_params"] = tool_params
        super().__init__(message, context=ctx)
        self.tool_name = tool_name
        self.tool_params = tool_params


class ToolNotFoundError(ToolExecutionError):
    """Requested tool does not exist."""

    pass


class ToolValidationError(ToolExecutionError):
    """Tool parameters failed validation."""

    pass


class ToolTimeoutError(ToolExecutionError):
    """Tool execution timed out."""

    pass


class ToolEffectRefused(MaximError):
    """A registry refused to admit a tool because of its declared effect (#1315 item 2): the tool's effect exceeds
    the registry's ceiling, its class's ``effect`` was reassigned after creation, or it would replace a same-name
    tool under a ceiling below ``ALL``. ``effect`` and ``ceiling`` are sorted flag-name lists (the serialised form).
    """

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        effect: list[str],
        ceiling: list[str],
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message, context={**(context or {}), "tool_name": tool_name, "effect": effect, "ceiling": ceiling}
        )
        self.tool_name = tool_name
        self.effect = effect
        self.ceiling = ceiling


# ─────────────────────────────────────────────────────────────────────────────
# Embodiment Errors
# ─────────────────────────────────────────────────────────────────────────────


class DamageRefused(MaximError, ValueError):
    """Damage aimed at a body part that cannot carry it (#1719).

    ``SpecModulator.apply_damage`` raises it for a modulator with no sub-sensors, which used to return ``1.0``
    and drop the damage. How a partless body should take damage is open
    (``docs/plans/deferred/reflex_layering.md`` §3); until it is decided, the call refuses. Also a
    ``ValueError``, so it reads as bad input (like ``MotionRefused``). That makes any ``except ValueError`` around
    ``apply_damage`` that substitutes a default integrity a hazard: it would bring back the silent drop.

    Attributes:
        modulator: The name of the part that refused.
    """

    def __init__(self, message: str, *, modulator: str) -> None:
        super().__init__(message, context={"modulator": modulator})
        self.modulator = modulator

    def __reduce__(self) -> tuple[Any, ...]:
        # A keyword-only init: bind ``modulator`` so pickle and copy keep it (and a subclass stays itself).
        return (functools.partial(type(self), modulator=self.modulator), (self.message,))


# ─────────────────────────────────────────────────────────────────────────────
# Model Errors
# ─────────────────────────────────────────────────────────────────────────────


class ModelError(MaximError):
    """ML model-related errors.

    Raised when:
    - Model loading fails
    - Inference fails
    - Model returns invalid output
    """

    def __init__(
        self,
        message: str,
        *,
        model_name: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        if model_name:
            ctx["model_name"] = model_name
        super().__init__(message, context=ctx)
        self.model_name = model_name


class ModelLoadError(ModelError):
    """Failed to load ML model."""

    pass


class GGUFHeaderError(ModelLoadError, ValueError):
    """A model file's GGUF header can't be read: not a GGUF, damaged, or past the reader's bounds
    (``maxim.models.gguf_header``)."""


class ServerChatFormatError(ModelLoadError, ValueError):
    """No chat format is known to carry both the system and the user text to this model, so no server is started for
    it (#2071). Raised by ``maxim.runtime.server_chat_format``. A ``ValueError``: a hot-swap answers 400."""


class ClosedLocalError(ModelLoadError, ValueError):
    """The atonia observer's closed backend will not load this model file (#1315 item 1): not a regular file, not a
    readable GGUF, or a non-positive ``n_ctx``. Raised by ``maxim.models.language.closed_local``."""


class ModelInferenceError(ModelError):
    """Model inference failed."""

    pass


class LLMCallStopped(ModelInferenceError):
    """An LLM call was refused or abandoned because a process stop was requested (#1438 PR 1c).

    Raised by ``LLMRouter.generate`` (owner decision 2026-10-30: typed where the API already raises). A
    ``ModelInferenceError``, so a caller that catches that is unchanged, and any caller can tell a stop from a model
    failure. ``generate_json`` keeps its documented ``None`` and logs the stop by name.
    """

    pass


class ModelConfigError(ModelError):
    """Model configuration is invalid."""

    pass


# ─────────────────────────────────────────────────────────────────────────────
# Memory Errors
# ─────────────────────────────────────────────────────────────────────────────


class MaximMemoryError(MaximError):
    """Memory system errors.

    Raised when:
    - Memory storage/retrieval fails
    - Memory corruption is detected
    - Memory capacity is exceeded
    """

    pass


class MemoryCorruptionError(MaximMemoryError):
    """Memory data is corrupted or inconsistent."""

    pass


class StoreOverwriteRefused(MaximMemoryError, FileExistsError):
    """A memory store refused to save over an existing file it never read (#939), or ``create.hippocampus`` /
    ``create.atl`` refused to start a new store over an existing file (#1071).

    Saving would replace memories this instance never loaded. Open the file with ``maxim.load.*`` (or
    the store's ``load()``) to keep them, save elsewhere, or declare the overwrite with
    ``save(overwrite=True)`` / ``allow_overwrite()``. Also a ``FileExistsError``, so ordinary
    file-error handling still sees it.
    """

    def __init__(self, message: str = "", *, path: str = "", store: str = "") -> None:
        # Defaults keep it picklable/copyable, like the other keyword-only Maxim errors.
        super().__init__(message, context={"path": path, "store": store})
        self.path = path
        self.store = store
        self.filename = path  # what a plain FileExistsError handler reads


class RunDirNotFound(MaximMemoryError, ValueError):
    """``utils/paths.py::resolve_run_dir`` found no directory; the message names every place it searched.

    Also a ``ValueError``, which is what it was before it joined the hierarchy (1.3.1).
    """


class RunDirAmbiguous(MaximMemoryError, ValueError):
    """A run ID or ID prefix names more than one directory; the message lists them (#932).

    Raised by ``resolve_run_dir`` and ``maxim.load.session``: a guess could read, or write to, the wrong
    run. Pass a path, or the full ID. Also a ``ValueError``.
    """


class ResumeStoreUnloadable(MaximMemoryError, RuntimeError):
    """A resumed sim (``--resume-sim``, or ``/new``'s carry) could not load a memory store the prior session wrote
    (#2066, owner decision 2026-12-28: stop, not warn).

    Raised by ``simulation/sim_aut_build.py::_restore_aut_from_session`` after it has tried all four stores, before
    the run starts, so no run proceeds with part of its memory missing, and a store a failed load left partly filled
    is never used. ``failures`` maps each failed store to ``"<ExceptionName>: <message>"``; ``stores`` is the full
    per-store record the run would have stamped; ``session`` is the session asked for. The first failure's exception
    is chained as ``__cause__``. Not a :class:`MemoryCorruptionError`: a loader fault (a code path this version cannot
    run) fails the same way as a damaged file. An expected stop, in :data:`EXPECTED_RUN_STOPS`.
    """

    fix_hint = (
        "Read the cause above: a file in the session directory that cannot be read, or a loader this version cannot "
        "run. Start a fresh run (without --resume-sim, or a new sim instead of /new) to begin with empty memory."
    )

    def __init__(
        self,
        message: str = "",
        *,
        session: str = "",
        failures: dict[str, str] | None = None,
        stores: dict[str, str] | None = None,
    ) -> None:
        # Defaults keep it picklable/copyable, like the other keyword-only Maxim errors.
        super().__init__(message, context={"session": session, "failures": dict(failures or {})})
        self.session = session
        self.failures = dict(failures or {})
        self.stores = dict(stores or {})


class SessionRefusal(MaximMemoryError, RuntimeError):
    """A memory-session claim was refused (#1438): the one class a loop's caller catches (PR 1/2 map it to a 409 or
    exit 2). Its subclasses say why."""


class SessionHeld(SessionRefusal):
    """A memory session is held by a live loop, so another owner cannot claim it (#1438 PR 0).

    Raised by ``integration.session_ownership.SessionOwnership.claim`` (through ``MemoryHub.on_session_start``) when
    a running agent loop holds the hub's session. It propagates as a typed abort of the loop that tried to claim it.
    """


class SessionStillEnding(SessionRefusal):
    """A memory session is still ending and did not finish within the claimer's deadline (#1438 PR 0)."""


class MemoryCapacityError(MaximMemoryError):
    """Memory capacity limit exceeded."""

    pass


# ─────────────────────────────────────────────────────────────────────────────
# Planning Errors
# ─────────────────────────────────────────────────────────────────────────────


class PlanningError(MaximError):
    """Planning and decision-making errors."""

    pass


class ConstraintViolation(PlanningError):
    """Safety or policy constraint was violated.

    Raised when a proposed action violates configured constraints,
    such as movement limits or forbidden operations.
    """

    def __init__(
        self,
        message: str,
        *,
        constraint_name: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx = context or {}
        if constraint_name:
            ctx["constraint_name"] = constraint_name
        super().__init__(message, context=ctx)
        self.constraint_name = constraint_name


class NoValidPlanError(PlanningError):
    """No valid plan could be generated for the given goal."""

    pass


# ─────────────────────────────────────────────────────────────────────────────
# Configuration Errors
# ─────────────────────────────────────────────────────────────────────────────


class ConfigurationError(MaximError):
    """Configuration-related errors.

    Raised when:
    - Required configuration is missing
    - Configuration values are invalid
    - Configuration file parsing fails
    """

    pass


class BuiltinControllerTypeTaken(ConfigurationError):
    """A non-built-in class was registered under a built-in controller type name (D18, #1806).

    Built-in types (``reachy_mini``, ``simulated``) always win, so a plugin or embedder can never replace the Reachy
    controller and its motion-safety clamps. Register the class under its own ``robot_type``.
    """


class ConfigDirUnreadable(ConfigurationError):
    """The operator config directory (``~/.config/maxim``) cannot be read, so no command can know its config.

    Raised by :func:`maxim.utils.paths.config_file_present`; the message names the directory and the
    ``chmod 700`` fix. Distinct from a malformed file, which role detection warns about and falls past (#1403).
    """


class ConfigLockHeld(MaximError, RuntimeError):
    """This thread already holds the config file lock and asked for it again: a config read or write reached while
    a config write is in progress in the same thread.

    A second ``FileLock`` on the same path is a new descriptor, and on Unix its ``flock`` waits on the first one
    forever, so the nested take is refused instead of hanging. Raised by ``config_writer._config_file_lock`` (a nested
    write) and ``config_loader.load_config`` (a read that may migrate peer.yml, i.e. write). A code defect, not an
    operator error, so deliberately NOT a :class:`ConfigurationError`: the handlers that fall past a malformed config
    (role detection, ``resolve_setting``) must not turn it into a silently wrong value. Under the lock, read the raw
    file or use the config writer's own read.
    """


class PeerYmlMigrationUnavailable(ConfigurationError):
    """peer.yml is still to be migrated into config.json, but the migration cannot be prepared: peer.yml exists but
    cannot be read (not UTF-8 text included), or its API key cannot be written to its key file beside config.json.

    A config write refuses on it and writes nothing (owner decision, 2026-12-30): writing config.json without the
    migrated leader would end the migration for good. A config read warns and leaves the migration for the next read
    or write. The message names the key file by name, not by path (the Console returns it in a 400), and the error.
    """

    fix_hint = (
        "Make peer.yml readable UTF-8 text (re-save it as UTF-8, or move it aside) and the config directory writable "
        "(or free disk space), then run the command again."
    )


class UserProfilesInvalid(ConfigurationError):
    """The user's ``profiles.yml`` cannot be loaded (malformed YAML, a schema error, an unreadable file), so no run
    can know which models it may use (#1315 step 0a).

    Raised by ``models/language/config.py::_ensure_user_profiles`` and refused up front by
    ``require_valid_user_profiles`` at every run entry point. The message names the file; ``fix_hint`` says how to
    recover. ``maxim doctor`` still runs and reports the specific error.
    """

    fix_hint = "Fix the file, or move it aside, then run `maxim doctor` to check it."
    event = "user_profiles_invalid"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class RobotsConfigError(ConfigurationError):
    """The operator's ``robots.yaml`` cannot be read as a robot registry, so no robot run can know which robot it
    means (#1806 PR 0).

    Raised by ``hardware/config.py``: a YAML parse error or a duplicate key, a top level or entry that is not a
    mapping, ``config: null``, a data home that cannot be resolved, or a relative ``MAXIM_DATA_HOME`` (PR 0); an
    unknown root or entry key, a mistyped value, more than one primary, a malformed or newer ``_format_version``, or
    a LOCAL media backend on a networked Reachy entry (PR 1a). Its subclasses are the write verbs' refusals, which leave
    the file unchanged: :class:`DeviceNameRefused` (PR 2-i), :class:`DevicePinTaken` and :class:`DeviceRepinDeclined`
    (PR 2-ii), :class:`DeviceRelocateDeclined` (PR 3). A missing file is not an error (it means no entries). It propagates out of the robot runtime's connect, so a robot run with a broken file
    fails instead of running headless or connecting with defaults. ``maxim doctor`` reports it as a warning.
    """

    fix_hint = "Fix robots.yaml (or move it aside), then run `maxim doctor` to check it."


class DeviceNameRefused(RobotsConfigError):
    """A name ``maxim device rename``/``add`` would write is not a valid device name (``[a-z0-9][a-z0-9_-]{0,62}``,
    lowercase), is already an entry (compared casefolded; the loader itself accepts names differing only in case, a
    hand-written legacy shape), or is a mesh node's name (#1806 §1, PR 2-i). Nothing is written. The write-time twin
    of :class:`DeviceNameClaimed`."""

    fix_hint = "Pick a lowercase name of letters, digits, '-' and '_' (at most 63) that no entry or mesh node uses."


class DevicePinTaken(RobotsConfigError):
    """``maxim device add``/``repin`` read a ``hardware_id`` that another robots.yaml entry already pins (#1806 PR
    2-ii, §4.2, adversarial delta-2 N1). One robot is one entry, so nothing is written."""

    fix_hint = (
        "Check your network or DHCP first: the address may now reach the robot the other entry names. If it is that "
        "robot, use that entry (`maxim device list`), or remove it (`maxim device forget <other>`) first."
    )


class DeviceRepinDeclined(RobotsConfigError):
    """``maxim device repin`` was not confirmed: the operator (or the ``confirm=`` callback) declined, or the CLI had
    no terminal to ask at and no ``--yes`` (#1806 PR 2-ii, §3b). Nothing is written. An id other than
    ``expected_new=`` is a :class:`DeviceIdentityMismatch` instead."""

    fix_hint = (
        "Run it again and confirm after checking the identity it shows (at a terminal, or with --yes; in Python, a "
        "confirm= callback that returns True)."
    )


class DeviceRelocateDeclined(RobotsConfigError):
    """``maxim device relocate`` was not confirmed: the operator (or the ``confirm=`` callback) declined, or the CLI had
    no terminal to ask at and no ``--yes`` (#1806 PR 3, §3d). Nothing is written."""

    fix_hint = (
        "Run it again and confirm after checking the address it shows (at a terminal, or with --yes; in Python, a "
        "confirm= callback that returns True)."
    )


class CampaignUnloadable(MaximError, ValueError):
    """Research mode's explicit campaign cannot be run as scripted turns: it is missing, malformed, or holds a
    percept that is not a ``cli_input`` line (#1621). Raised by ``research_orchestrator._load_campaign_turns`` before
    any session directory or LLM is built, so research never runs a free-form sim in its place. A ``ValueError``, so
    ``maxim.research()`` callers catching that keep working; the CLI exits 2 with ``fix_hint``. ``campaign`` is the
    path as given and ``reason`` the loader's message.
    """

    fix_hint = (
        "Give --campaign a scenario whose percepts are all cli_input lines (one turn each); a scenario with other "
        "percepts runs through `maxim --sim <scenario>`, and a DM campaign through `maxim --sim <campaign.yaml>`."
    )

    def __init__(self, *, campaign: str, reason: str) -> None:
        self.campaign = campaign
        self.reason = reason
        # Name the campaign exactly once: always here, and never again as the reason's leading label. The loaders
        # label their errors three ways: load_scenario's "Scenario <Path>: ", and load_campaign_turns' "<path>: "
        # as given or Path-normalised (which drops "./"). A name inside a sentence ("not found: x") is left alone.
        detail = reason
        for prefix in (f"Scenario {Path(campaign)}: ", f"{campaign}: ", f"{Path(campaign)}: "):
            if reason.startswith(prefix):
                detail = reason[len(prefix) :]
                break
        super().__init__(f"research campaign {campaign} cannot be loaded: {detail}")

    def __reduce__(self) -> tuple[Any, ...]:
        # Keyword-only fields: rebuilt from state, so pickle and copy round-trip.
        return (_rebuild_with_state, (type(self), self.args, dict(self.__dict__)))


class CliOptionsRefused(ConfigurationError):
    """Explicit CLI options the selected run cannot honour, refused before it starts instead of silently dropped.

    Raised by ``cli.py::_research_refusal`` (#1680): ``--research`` under llm-primary runs the research protocol,
    whose sim call takes none of the goal-string sim's embodiment, sim-mode, full-turn, sandbox or resume options.
    ``fix_hint`` names the options to drop. The CLI prints both and exits 2.
    """

    def __init__(self, message: str, *, fix_hint: str) -> None:
        super().__init__(message)
        self.fix_hint = fix_hint

    def __reduce__(self) -> tuple[Any, ...]:
        # Keyword-only fix_hint: rebuilt from state, so pickle and copy round-trip (#1680).
        return (_rebuild_with_state, (type(self), self.args, dict(self.__dict__)))


class ComponentNotFoundError(ConfigurationError):
    """Requested SEM component template does not exist.

    Raised by ``maxim.create.entity()`` when the template reference
    (e.g., ``"npcs/guard"``) is not found in any component directory.
    The error message includes the list of available components.
    """

    pass


class MissingConfigError(ConfigurationError):
    """Required configuration is missing."""

    pass


class InvalidConfigError(ConfigurationError):
    """Configuration value is invalid."""

    pass


class LLMRoutingConfigInvalid(InvalidConfigError):
    """llm.json's routing sections cannot be applied as written, so no run can know which model a lane serves (#1601).

    Raised, naming the file or the entry, by:
    - ``models/language/config.py::llm_json_routing_sections``: an llm.json that exists but does not parse, a root
      that is not an object, or a ``tiers``/``functions`` section that is not an object;
    - ``runtime/lane_models.py::require_valid_llm_routing``: a malformed ``tiers`` entry, a field no lane reads yet
      (``device``, ``max_workers``), or any ``functions`` entry (the function router routes nothing yet, #1833);
    - ``runtime/lane_backends.py``'s tier overlay: a lane's ``tiers`` ``model_profile`` that differs from the session's
      model, which every lane the build starts serves instead (owner decision 2026-11-27: the conflict refuses).

    Refused up front at run start like :class:`UserProfilesInvalid`, and in :data:`CONFIG_REFUSALS`, so no broad
    handler turns it into a run without the LLM. ``maxim doctor`` still runs and reports it.
    """

    fix_hint = "Fix llm.json (or move it aside), then run `maxim doctor` to check it."
    event = "llm_routing_invalid"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class PromptStyleUnknown(LLMRoutingConfigInvalid):
    """A configured prompt style is not one Maxim can build a prompt in (#2097).

    Raised by ``models/language/config.py::require_known_prompt_styles`` when a run starts, and by
    ``models/language/prompt_formats.py`` for a config built in code (the router re-raises that one, never trying the next
    provider). A :class:`LLMRoutingConfigInvalid`, so it is in :data:`CONFIG_REFUSALS` and ``maxim doctor`` reports it.
    """

    fix_hint = (
        "Use one of the listed names in the setting named above. Remove the setting only if the model's profile has a "
        "prompt style of its own, or the model comes with a chat template."
    )
    event = "prompt_style_unknown"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class ConfigJsonInvalid(InvalidConfigError):
    """config.json parses but fails validation (a value of the wrong type or out of range, an unknown key, a bad
    ``_format_version`` string), so no run can know the operator's settings.

    Raised by ``runtime/config_loader.py::load_config`` for every failure of the validation step, so every reader
    sees it: before this class a run that read config through a fallback (``resolve_setting`` without a config, the
    lane projection) silently ran on the built-in defaults, settings the operator never chose. A file that cannot be
    read or parsed, or whose root is not an object, raises :class:`ConfigJsonUnreadable`, and a newer major format
    :class:`ConfigJsonTooNew`. In :data:`CONFIG_REFUSALS`, so every run mode refuses it with exit 2.
    ``maxim config edit`` and ``maxim doctor`` still run against a file that fails validation.
    """

    fix_hint = "Run `maxim config edit` to fix the setting named above, then `maxim doctor` to check it."
    event = "config_json_invalid"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class ConfigJsonTooNew(ConfigurationError):
    """config.json declares a newer major ``_format_version`` than this build reads (a breaking format, CC1).

    Raised by ``runtime/config_loader.py::_check_format_version``. In :data:`CONFIG_REFUSALS`, so every run mode
    refuses it with exit 2 instead of running on the built-in defaults.
    """

    fix_hint = "Upgrade Maxim to a version that reads this format (a newer major format cannot be downgraded)."
    event = "config_json_too_new"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class ConfigJsonUnreadable(ConfigurationError):
    """config.json exists but cannot be read or parsed: not UTF-8, unreadable, not JSON, a root that is not an object
    (a bare ``null`` included), an integer literal past Python's digit limit or nesting past the recursion limit.

    Raised by ``runtime/config_loader.py::_read_config_json``. ``cli.main`` refuses it before any command (V20, it may
    mean offline); in :data:`CONFIG_REFUSALS` so a library caller's run refuses it too, never runs on the defaults.
    """

    fix_hint = "Fix or remove the file named above, then run `maxim doctor` to check it."
    event = "config_json_unreadable"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class ChatFormatRefused(PromptStyleUnknown):
    """No chat format is known for a model run in this process (#2097, #2106): its file or tokenizer has no usable chat
    template and nothing sets a prompt style, or its template can't carry the system and the user text.

    Raised by ``models/language/file_chat_format.py`` before the model is loaded. A :class:`PromptStyleUnknown`, so the
    router re-raises it and never tries the next provider. Unlike the other config refusals it is only known once the
    file or tokenizer is read, so ``LLMRouter.wait_ready`` re-raises it to a run that waits for its model.
    """

    fix_hint = (
        "Set MAXIM_LLM_PROMPT_STYLE, or prompt_style next to the model in llm.json or profiles.yml, to the format the "
        "model was trained on, or use a model whose file or tokenizer includes a chat template."
    )
    event = "chat_format_refused"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class CloudBudgetInvalid(InvalidConfigError):
    """The cloud session budget cannot be read as an amount, so no run can know its spend cap (#2043).

    Raised by ``models/language/config.py::with_cloud_settings`` when a router that may dispatch to a cloud is built.
    In :data:`CONFIG_REFUSALS`, so no broad handler turns it into a run without the LLM.
    """

    fix_hint = (
        "Set MAXIM_CLOUD_SESSION_BUDGET (or cloud.session_budget_usd) to an amount in USD, such as 5.0; if config.json "
        "does not load, run `maxim doctor`."
    )
    event = "cloud_budget_invalid"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)


class CloudLaneUnserved(InvalidConfigError):
    """``--cloud-lane <tier> <model>`` (or ``MAXIM_CLOUD_LANE_<TIER>_MODEL``) names a tier no model call uses (#1781).

    Only the tiers in ``runtime/config_loader.py::SERVED_LANE_TIERS`` (the large tier today) have a consumer, so a cloud
    model put on another tier would be accepted and never called. Raised by ``cli_utils.normalize_args`` for the flag
    (the CLI exits 2) and by ``runtime/lane_backends.py::_apply_cloud_cli_overrides`` for the env alias. In
    :data:`CONFIG_REFUSALS`, so no broad handler turns it into a run without the LLM.
    """

    fix_hint = (
        "Use `--cloud-lane large <model>` (or `--llm <cloud-model>`), or `--cloud-fallback <model>` for a cloud "
        "fallback; the medium and small lanes serve no model call yet (#1781)."
    )
    event = "cloud_lane_unserved"  # the CLI's warning event for this refusal (CONFIG_REFUSALS)

    def __init__(self, tier: str, *, source: str) -> None:
        # ``tier`` is operator text: shown repr-quoted in the message, never in fix_hint (which stays static).
        super().__init__(
            f"{source} names the {tier!r} lane, which no model call uses: only the large lane serves model calls, "
            "so a cloud model there would never be called"
        )
        self.tier = tier
        self.source = source

    def __reduce__(self) -> tuple[Any, ...]:
        # Keyword-only source: rebuilt from state, so pickle and copy round-trip (the CliOptionsRefused pattern).
        return (_rebuild_with_state, (type(self), self.args, dict(self.__dict__)))


class InvalidAgentIdError(InvalidConfigError, ValueError):
    """An agent id that the memory keys cannot hold.

    ``reward_bias`` persists as ``"<agent_id>:<node_id>"`` and the composite keys join on ``\\x1f``; every
    reader splits on the first separator, so an id containing either (or an empty id) would be misread
    as another agent. NAc refuses a key separator on its credit writes, so the id is refused where an agent
    is named (``AgentConfig``, ``build_bio_stack``), before any home is built
    (``decisions/nac.py::require_agent_id``). A ``ValueError`` too, for callers that caught the plain one.
    """

    pass


class AgentConfigContradiction(InvalidConfigError, ValueError):
    """An ``AgentConfig`` asks for two things the factory cannot both honour (#1225).

    ``with_bio_stack=True`` builds a Hippocampus and a NAc whatever ``remembers`` / ``learns`` say, so
    ``remembers=False`` or ``learns=False`` beside it used to be undone in silence. The config is refused where it
    is built (``AgentConfig.__post_init__``). ``fields`` names the flags that contradict ``with_bio_stack``.
    """

    def __init__(self, message: str = "", *, fields: tuple[str, ...] = ()) -> None:
        # Defaults keep it picklable/copyable, like the other keyword-only Maxim errors.
        super().__init__(message, context={"fields": list(fields)})
        self.fields = fields


# ─────────────────────────────────────────────────────────────────────────────
# Hardware Errors
# ─────────────────────────────────────────────────────────────────────────────


class HardwareError(MaximError):
    """Hardware-related errors.

    Raised when:
    - Motor control fails
    - Sensor reading fails
    - Hardware is in an unexpected state
    """

    pass


class MotorError(HardwareError):
    """Motor control error."""

    pass


MotionRefusalKind = Literal[
    "non_finite", "duration", "method", "range", "invalid", "rate", "reference", "path", "limit"
]


class MotionRefused(HardwareError, ValueError):
    """A motion command refused before it reached a motor (#1496).

    Raised for a non-finite value, a duration outside [0.1 s, 10 s], an
    interpolation method that overshoots, a config value past a hard cap, or
    structurally invalid input. Also a ``ValueError``, so a refusal reads as bad
    input; that makes every ``except ValueError`` that substitutes a default
    motion a hazard: validation never sits inside such a handler
    (docs/plans/motion_finite_1496.md section 3).

    Attributes:
        kind: ``"non_finite"`` (NaN or Inf), ``"duration"`` (outside the range),
            ``"method"`` (an unknown or overshooting interpolation), ``"range"``
            (a config value past a hard cap, e.g. an orient delta over 90 deg),
            ``"invalid"`` (not a number, the wrong shape, an unknown pose), or one
            of #1499's: ``"rate"`` (an explicit duration faster than the rate cap),
            ``"reference"`` (no fresh, trusted readback to move from), ``"path"``
            (the move would sweep the neck mid-path) and ``"limit"`` (a turn that
            cannot fit within the body limit; ``Selfy.turn_around`` returns it as a
            ``MotionOutcome`` kind, never raises it).
            No kind feeds the gaze or workspace-bounds learners (#1499 O4); a tool
            that reports one still reaches the tool-outcome path like any failure.
        reason: Human-readable reason, returned to the model by the tools.
    """

    def __init__(self, kind: MotionRefusalKind = "invalid", reason: str = "") -> None:
        super().__init__(reason, context={"kind": kind})
        self.kind: MotionRefusalKind = kind
        self.reason = reason

    def __reduce__(self) -> tuple[Any, ...]:
        # Positional (kind, reason), so pickle and copy rebuild it faithfully.
        return (type(self), (self.kind, self.reason))


class SensorError(HardwareError):
    """Sensor reading error."""

    pass


class CameraError(HardwareError):
    """Camera/vision hardware error."""

    pass


class AudioError(HardwareError):
    """Audio hardware error."""

    pass


# ─────────────────────────────────────────────────────────────────────────────
# Runtime Errors
# ─────────────────────────────────────────────────────────────────────────────


class MaximRuntimeError(MaximError):
    """Runtime system errors.

    Raised for errors in the agent loop, thread management, etc.
    """

    pass


class ShutdownRequestedError(MaximRuntimeError):
    """Shutdown was requested during operation.

    This is not an error per se, but a signal to stop processing.
    """

    pass


class AgentLoopError(MaximRuntimeError):
    """Error in the agent loop."""

    pass


class AdventureStillEnding(MaximRuntimeError):
    """A persistent agent's previous adventure still owes its AUT-live walk (#1866 PR 3, Q3 (a)): its AUT loop has not
    exited yet, so the steps that act on its live state (the tool-lease restore, the DN pain-bridge backstop,
    imagination's tag/decay) wait for that exit (``sim_teardown.RunWriters``). Raised by the adoption, ``talk()`` and
    ``rest()``; the console maps it to 409. The gate opens when the loop exits. ``failed_step`` names the lease restore
    when it failed or was missed, which keeps it shut: a new handle (a new registry) is the way out, and
    ``MaximHandle.stop()`` returns False meanwhile.

    Expected, not a refusal the operator must act on: in :data:`EXPECTED_RUN_STOPS`, never in :data:`RUN_REFUSALS`."""

    def __init__(self, agent_id: str, *, failed_step: str | None = None) -> None:
        self.agent_id = agent_id
        self.failed_step = failed_step
        if failed_step is not None:
            message = (
                f"agent {agent_id!r}: its previous adventure's {failed_step} step failed, so its registry may still be "
                "in campaign shape; build a new handle to recover"
            )
        else:
            message = (
                f"agent {agent_id!r}: its previous adventure is still ending (its AUT loop has not exited); "
                "try again when it has"
            )
        super().__init__(message)


CONFIG_REFUSALS: tuple[type[BaseException], ...] = (
    ConfigJsonInvalid,
    ConfigJsonTooNew,
    ConfigJsonUnreadable,
    UserProfilesInvalid,
    LLMRoutingConfigInvalid,
    CloudLaneUnserved,
    CloudBudgetInvalid,
)
"""A model config that cannot be applied as written (#1601; a cloud lane no call uses, #1781; a spend cap, #2043; a config.json that
cannot be read or parsed, fails validation or is a newer major format, D1). Each class carries a
static ``fix_hint`` and an ``event`` (the CLI's warning event name, read by ``cli._main_guarded``). It is not an outage, so it never degrades to "run
without the LLM": a broad handler around starting or building the LLM re-raises it through :data:`RUN_REFUSALS`."""

CONFIG_JSON_UNLOADABLE: tuple[type[BaseException], ...] = (
    ConfigDirUnreadable,
    ConfigJsonUnreadable,
    ConfigJsonInvalid,
    ConfigJsonTooNew,
)
"""Every way config.json as a WHOLE does not load (D1): the config dir cannot be read, the file cannot be read or
parsed, it fails validation, or it is a newer major format. A handler written for one bad setting (a malformed env
value, say) catches ``ConfigurationError``; it checks this tuple first, so a whole-file failure is never reported as
that one setting, nor read as "nothing set"."""

RUN_REFUSALS: tuple[type[BaseException], ...] = (*SECURITY_REFUSALS, *CONFIG_REFUSALS)
"""The one tuple a broad ``except Exception`` around starting a run or building the LLM re-raises: every refusal
(:data:`SECURITY_REFUSALS`) and every model config that cannot be applied as written (:data:`CONFIG_REFUSALS`). A
build-wrapping handler names this, not either half, so a refusal added to one half reaches every such site (#1601
review). Handlers around a running model's calls keep :data:`SECURITY_REFUSALS`: a run's config was checked at its start."""

EXPECTED_RUN_STOPS: tuple[type[BaseException], ...] = (
    *RUN_REFUSALS,
    StopStillPending,
    AdventureStillEnding,
    ResumeStoreUnloadable,
)
"""Every way a run refuses or stops that is expected, not a failure (#1866 Y3): :data:`RUN_REFUSALS` (the operator must
act), :class:`StopStillPending` (a process stop is in progress) and :class:`AdventureStillEnding`. Two consumers: ``cli._run_menu_sim``'s campaign
branch, which re-raises it instead of printing "Failed to load campaign", and ``simulation/sim_abort.py``'s setup-refusal
set (``setup_refusals()``: this plus the two model-build refusals), which the setup-abort ledger summarises at WARNING
and ``orchestrator._build_run_llms`` releases on (#1839 PR B). ``RUN_REFUSALS`` itself is unchanged. :class:`AdventureStillEnding` (an adopted agent's
deferred AUT-live walk still pending, #1866 PR 3) is the third member, and :class:`ResumeStoreUnloadable` (a resumed
run whose saved memory did not load, #2066) the fourth: a ``/new`` carry inside a menu campaign must not read as "Failed
to load campaign"."""


__all__ = [
    # Base
    "MaximError",
    "KeyFileUnusable",
    "StopStillPending",
    "LLMServerPortBusy",
    "LLMSwapRefused",
    "LLMSwapInProgress",
    "LeaderRefusal",
    "SandboxUnavailable",
    "ContainmentRootRefused",
    "CampaignUnloadable",
    "AdvisorError",
    "AdvisorCompositionError",
    "AdvisorInputError",
    "AdvisorStopped",
    "AdvisorReportWriteFailed",
    "SealedRegistryError",
    "AdvisorLogBroken",
    "AdvisorLogMalformed",
    # Connection
    "MaximConnectionError",
    "ConnectionTimeoutError",
    "ConnectionLostError",
    "ReconnectionFailedError",
    "DeviceConnectRefused",
    "DeviceUnreachable",
    "DeviceConfigRefused",
    "DeviceLocalRefused",
    "DeviceMediaUnavailable",
    "DeviceSelectionRefused",
    "DeviceSelectionConflict",
    "DeviceNotFound",
    "DeviceUnpinned",
    "DeviceAddressless",
    "DeviceNameClaimed",
    "DeviceNameRefused",
    "DevicePinTaken",
    "DeviceRepinDeclined",
    "DeviceRelocateDeclined",
    "DiscoveryUnavailable",
    "DeviceIdentityError",
    "DeviceIdentityMismatch",
    "DeviceIdentityUnreported",
    "DeviceIdentityDivergence",
    "DeviceIdentityUnverified",
    # Tools
    "ToolExecutionError",
    "ToolNotFoundError",
    "ToolValidationError",
    "ToolTimeoutError",
    "ToolEffectRefused",
    # Embodiment
    "DamageRefused",
    # Models
    "ModelError",
    "ModelLoadError",
    "ClosedLocalError",
    "ModelInferenceError",
    "LLMCallStopped",
    "ModelConfigError",
    # Memory
    "MaximMemoryError",
    "MemoryCorruptionError",
    "StoreOverwriteRefused",
    "RunDirNotFound",
    "RunDirAmbiguous",
    "MemoryCapacityError",
    "ResumeStoreUnloadable",
    "SessionRefusal",
    "SessionHeld",
    "SessionStillEnding",
    # Planning
    "PlanningError",
    "ConstraintViolation",
    "NoValidPlanError",
    # Configuration
    "BuiltinControllerTypeTaken",
    "ConfigurationError",
    "ConfigDirUnreadable",
    "ConfigLockHeld",
    "PeerYmlMigrationUnavailable",
    "UserProfilesInvalid",
    "RobotsConfigError",
    "CliOptionsRefused",
    "ComponentNotFoundError",
    "MissingConfigError",
    "InvalidConfigError",
    "LLMRoutingConfigInvalid",
    "ChatFormatRefused",
    "PromptStyleUnknown",
    "CloudLaneUnserved",
    "CloudBudgetInvalid",
    "ConfigJsonInvalid",
    "ConfigJsonTooNew",
    "ConfigJsonUnreadable",
    "CONFIG_JSON_UNLOADABLE",
    "CONFIG_REFUSALS",
    "RUN_REFUSALS",
    "EXPECTED_RUN_STOPS",
    "AdventureStillEnding",
    "InvalidAgentIdError",
    "AgentConfigContradiction",
    # Hardware
    "HardwareError",
    "MotorError",
    "MotionRefused",
    "SensorError",
    "CameraError",
    "AudioError",
    # Runtime
    "MaximRuntimeError",
    "ShutdownRequestedError",
    "AgentLoopError",
]
