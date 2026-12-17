"""The read verbs and the session verb of ``maxim.devices`` (#1806 PR 1d-ii, approach note §3b).

Each rides the one existing rule rather than restating it:

- which entry a name means: ``hardware/config.py::select_robot`` with an explicit name, the strict surface (§3.1):
  an exact entry id, ``--unpinned``/``unpinned=True`` for an unpinned entry, and never a guessed ``<name>.local``;
- where a pinned robot is looked for: ``hardware/reachy/identity.py::probe_candidates`` (§4.2), the walk the
  controller's §4.3 step 1 uses;
- what ``check`` reports: doctor's per-robot rows (``doctor/checks.py::check_robot_entries``), REST/TCP only;
- how a controller is opened: ``hardware/config.py::resolve_robot_connection`` + ``RobotRegistry.connect_robot``
  with the entry's pin, the live run's own composition.

Nothing here writes robots.yaml or ``device_state.json``: only a session-verified connect records an address.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from maxim.exceptions import DeviceAddressless, DeviceNotFound, DeviceUnreachable
from maxim.hardware.config import RobotConfig, RobotRequest, load_robots_config, select_robot
from maxim.hardware.devices_types import DeviceEntry, ResolvedDevice

if TYPE_CHECKING:
    from maxim.api import DiagnosticReport
    from maxim.hardware.controller import RobotController

logger = logging.getLogger(__name__)

SOURCE = "maxim.devices"  # the selection source the strict-surface refusals name
_RESOLVE_TIMEOUT_S = 5.0
_CONNECT_TIMEOUT_S = 30.0  # $MAXIM_ROBOT_TIMEOUT overrides this default, never an explicit timeout=


def entries() -> tuple[DeviceEntry, ...]:
    """Every robots.yaml entry, in file order. Raises :class:`~maxim.exceptions.RobotsConfigError` for a broken file."""
    return tuple(DeviceEntry.from_robot_config(r) for r in load_robots_config().robots)


def get(name: str) -> DeviceEntry:
    """The entry named exactly ``name``, or :class:`~maxim.exceptions.DeviceNotFound` (no primary fallback)."""
    return DeviceEntry.from_robot_config(_entry(name))


def _selected(entry: RobotConfig | None, name: str) -> RobotConfig:
    """An explicit selection's entry: ``select_robot`` lands on one or raises, so ``None`` is a broken invariant."""
    if entry is None:
        raise DeviceNotFound(f"{SOURCE}: the selection for {name!r} returned no entry")
    return entry


def _entry(name: str) -> RobotConfig:
    robots = load_robots_config()
    entry = robots.get(name) if name else None
    if entry is None:
        known = ", ".join(sorted(r.robot_id for r in robots.robots)) or "none"
        raise DeviceNotFound(f"no robots.yaml entry is named {name!r} (entries: {known})")
    return entry


def bare_run_entry() -> tuple[str | None, str | None]:
    """What a run with no robot named would select in THIS environment: ``(entry name or None, refusal or None)``.

    The live run's own rule (``robot_request`` + ``select_robot``, the request a bare CLI run builds), so ``maxim
    connect`` can say when ``primary:`` is not what such a run uses (#1806 PR 2-i review W1): ``$MAXIM_DEVICE``,
    ``$MAXIM_ROBOT_NAME`` and an entry keyed ``reachy_mini`` all come before the primary. ``(None, None)``: no entry
    (a headless run); ``(None, reason)``: the run would be refused, e.g. in a registry that pins robots.
    """
    from maxim.exceptions import DeviceConnectRefused, RobotsConfigError
    from maxim.hardware.config import robot_request

    try:
        selection = select_robot(load_robots_config(), robot_request(log=logger))
    except (DeviceConnectRefused, RobotsConfigError) as e:
        return None, str(e)
    return (selection.entry.robot_id if selection.entry is not None else None), None


def resolve(name: str, *, unpinned: bool = False, timeout: float = _RESOLVE_TIMEOUT_S) -> ResolvedDevice:
    """Find and verify ``name`` over REST without connecting; changes nothing (§3b, §4.2).

    A pinned entry is probed at ``host:``/``hostname:``, then at its last verified address, and must report its pin
    with the simulation flags off, at a dial-clean address with no proxy in the way; a pinned ``localhost_only``
    entry must also pass the onboard media rule, and a pinned non-Reachy entry needs a type that takes the pin (the
    connect's own refusals). An unpinned entry needs ``unpinned=True`` and is only checked for reachability (a
    resolvable name and an open daemon port), as the unpinned connect's pre-check is; an IPv6 ``host:`` is dialled as
    given and not probed. A ``tunnel:`` entry is not probed (a read verb never opens the SSH tunnel). Refused while
    the offline latch is up. Raises a typed :class:`~maxim.exceptions.DeviceConnectRefused`: ``DeviceNotFound``,
    ``DeviceUnpinned``, ``DeviceAddressless``, ``DeviceUnreachable``, ``DeviceConfigRefused`` or an identity error;
    a broken robots.yaml or a pinned type the registry cannot take is :class:`~maxim.exceptions.RobotsConfigError`.
    """
    from maxim.hardware.reachy import identity

    selection = select_robot(load_robots_config(), RobotRequest(device=name, device_source=SOURCE, unpinned=unpinned))
    entry = DeviceEntry.from_robot_config(_selected(selection.entry, name))
    if entry.robot_type != "reachy_mini":
        _refuse_unpinnable_type(entry)
        return ResolvedDevice(entry=entry, via="not_probed")
    if entry.link == "tunnel":
        return ResolvedDevice(entry=entry, via="tunnel")
    _refuse_offline(entry.name)
    local_link = entry.link == "localhost_only"
    if not entry.pin.is_pinned:
        return _resolve_unpinned(entry, local_link=local_link, timeout=timeout)
    if local_link:
        _proven, refused = identity.onboard_media(entry.pin, str(entry.config.get("media_backend", "default")))
        if refused is not None:
            raise refused
    dial = identity.first_candidate(
        host=entry.host, hostname=entry.hostname, local_link=local_link, robot_id=entry.name
    )
    outcome = identity.probe_candidates(entry.pin, dial, local_link=local_link, robot_id=entry.name, timeout=timeout)
    proxy = identity.proxy_refusal(str(outcome.address))
    if proxy is not None:
        raise proxy
    via = "local" if local_link else ("host" if outcome.target == dial.target else "cache")
    return ResolvedDevice(entry=entry, via=via, address=outcome.address, verified=True, outcome=outcome)


def _resolve_unpinned(entry: DeviceEntry, *, local_link: bool, timeout: float) -> ResolvedDevice:
    """Reachability only, as ``ReachyMiniController._precheck_daemon`` (review W3): unreachable is refused; era
    drift, an unreadable status or a non-running daemon are reported in ``outcome``, not refused."""
    from maxim.hardware.reachy import identity, probe

    dial = identity.unpinned_first_candidate(
        host=entry.host, hostname=entry.hostname, daemon_name=entry.daemon_name, local_link=local_link
    )
    if dial is None:  # select_robot already refuses an addressless unpinned entry; the type stays the same
        raise DeviceAddressless(f"robots.yaml entry {entry.name!r} has no address")
    outcome = probe.probe_daemon(
        dial.target, deadline_s=min(timeout, 5.0), explicit_host=dial.explicit_host and not local_link
    )
    via = "local" if local_link else "unpinned"
    if probe.connects_as_given(outcome):  # an IPv6 host: is dialled as typed and never probed
        return ResolvedDevice(entry=entry, via=via, outcome=outcome)
    if not outcome.reachable:
        raise DeviceUnreachable(f"robot {entry.name!r}: {probe.transport_refusal(outcome)}")
    return ResolvedDevice(entry=entry, via=via, address=outcome.address, outcome=outcome)


def _refuse_unpinnable_type(entry: DeviceEntry) -> None:
    """A pinned non-Reachy entry whose type cannot verify the pin is the connect's refusal here too (review W4),
    asked of the same registry ``open_controller`` connects through (plugins, then the built-ins over them)."""
    if not entry.pin.is_pinned:
        return
    refused = _registry().pinned_type_refusal(entry.robot_type, entry.pin, entry.name)
    if refused is not None:
        raise refused


def _registry() -> Any:
    """The process's ``RobotRegistry`` with plugins discovered and the built-ins registered over them (D18), as
    ``api._discover_robot_plugins`` sets it up for a run."""
    from maxim.hardware.registry import RobotRegistry

    registry = RobotRegistry()
    registry.discover_plugins()
    registry.register_builtin_types()
    return registry


def _refuse_offline(name: str) -> None:
    from maxim import _offline

    if _offline.is_offline():
        raise DeviceUnreachable(f"robot {name!r}: refused (offline): resolving a robot needs the network")


def check(name: str | None = None) -> DiagnosticReport:
    """Layered REST/TCP diagnosis of one entry, or of every entry; never actuates and never opens a tunnel (§4.4).

    The rows are doctor's (``maxim doctor``'s robot section), so the two never disagree. An unknown ``name`` raises
    :class:`~maxim.exceptions.DeviceNotFound`. A broken robots.yaml is doctor's warn row without a name, and raises
    with one (``maxim device check`` exits 2 for it either way).
    """
    from maxim.api import DiagnosticReport
    from maxim.doctor.checks import check_robot_entries, check_robot_reachable
    from maxim.doctor.platform_detect import detect_platform

    info = detect_platform()
    rows = check_robot_reachable(info) if name is None else check_robot_entries(info, [_entry(name)])
    return DiagnosticReport(platform=info, sections=[("Robots", rows)])  # doctor's section label


def open_controller(
    name: str, *, unpinned: bool = False, timeout: float | None = None, media_required: bool = False
) -> RobotController:
    """A live, connected controller for ``name`` through ``RobotRegistry`` and the entry's pin (§3b, §4.3).

    A session verb with daemon side effects: it opens an SDK session, turns automatic body yaw off and may release
    the daemon's camera. A pinned entry connects only to the robot it pins (the session's own identity is checked).
    It registers under the entry's name, so a second call reuses the verified controller; the caller disconnects it
    with ``RobotRegistry().disconnect_robot(name)``. Media is best effort by default: a connect that has to drop the
    camera still connects (a WARNING says so); ``media_required=True`` requires a live camera at connect instead, or
    raises :class:`~maxim.exceptions.DeviceMediaUnavailable` (#1806 PR 2b-i, §3a). ``timeout`` is the
    connect timeout in seconds; when omitted, ``$MAXIM_ROBOT_TIMEOUT`` or 30 s (a malformed variable raises
    :class:`~maxim.exceptions.InvalidConfigError`). Raises a typed :class:`~maxim.exceptions.DeviceConnectRefused`,
    never returns ``None`` (D13').
    """
    from maxim.hardware.config import resolve_robot_connection, robot_connect_timeout

    request = RobotRequest(device=name, device_source=SOURCE, unpinned=unpinned)
    selection, robot_type, connect_config = resolve_robot_connection(request, "default", log=logger)
    pin = _selected(selection.entry, name).hardware_id
    if not media_required:
        logger.warning(
            "maxim.devices.open_controller(%r) opens a daemon session (automatic body yaw off; the camera may be "
            "released); media is not required, so a connect without the camera still succeeds",
            name,
        )
    registry = _registry()
    controller = registry.connect_robot(
        robot_id=selection.robot_id,
        robot_type=robot_type,
        config=connect_config,
        timeout=timeout if timeout is not None else robot_connect_timeout(_CONNECT_TIMEOUT_S),
        expected_identity=pin,
        media_required=media_required,
    )
    if controller is None:
        raise DeviceUnreachable(f"robot {name!r} did not connect ({SOURCE}.open_controller); see the log above")
    return controller
