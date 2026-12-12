"""The write verbs of ``maxim.devices`` (#1806 PR 2-i/2-ii, approach note §3b, §4.2, §7): ``add``, ``rename``,
``forget``, ``repin``, ``use``.

Each is one call to ``hardware/config.py::write_robots_config``, the only robots.yaml writer, editing the raw mapping
under its lock; this module is that writer's only ``src/`` caller (D10, ``utils/audit.py::robots_writer_violations``).
Python write verbs are operator writers: the architecture audit keeps every agent-reachable layer from importing
this package (``utils/audit.py`` ``LAYER_RULES``), and the agent's file tools may not write robots.yaml (D14).

``add`` and ``repin`` save an identity read over REST at the address being written
(``hardware/reachy/identity.py::read_identity``: the connect's own refusals), refuse an id another entry already
pins, and write ``host:`` as the verified IPv4 literal. Neither records an address in ``device_state.json``: only a
session-verified connect does (as for ``use``, owner D25).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from maxim.exceptions import (
    DeviceAddressless,
    DeviceConfigRefused,
    DeviceIdentityMismatch,
    DeviceNameRefused,
    DeviceNotFound,
    DevicePinTaken,
    DeviceRepinDeclined,
    RobotsConfigError,
)
from maxim.hardware.config import RobotConfig, mesh_name_claim, write_robots_config
from maxim.hardware.devices_types import UNPINNED_LITERAL, DeviceEntry, RepinContext, ResolvedDevice

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_S = 5.0

NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")


def validate_name(name: object) -> str:
    """``name`` when it may be written as a device name (#1806 §1), else :class:`~maxim.exceptions.DeviceNameRefused`.

    Lowercase letters, digits, ``-`` and ``_``, starting with a letter or digit, at most 63 characters; and not the
    name of a mesh node (one namespace; a solo box or an unreadable mesh.yml only warns). Names already in a
    hand-written file are not re-checked: this gates what the writer creates.
    """
    if not isinstance(name, str) or NAME_PATTERN.fullmatch(name) is None:
        raise DeviceNameRefused(
            f"{name!r} is not a device name: use lowercase letters, digits, '-' and '_', starting with a letter or "
            "digit, at most 63 characters"
        )
    claimed = mesh_name_claim(name)
    if claimed is not None:
        raise DeviceNameRefused(f"{name!r} is the mesh node {claimed!r}; a device and a node cannot share a name")
    return name


def _robots(data: dict[str, Any]) -> dict[str, Any]:
    robots = data.get("robots")
    return robots if isinstance(robots, dict) else {}


def _require(robots: dict[str, Any], name: str) -> dict[str, Any]:
    entry = robots.get(name)
    if not isinstance(entry, dict):
        known = ", ".join(sorted(str(k) for k in robots)) or "none"
        raise DeviceNotFound(f"no robots.yaml entry is named {name!r} (entries: {known})")
    return entry


def _raw_pin(entry: dict[str, Any]) -> str:
    """The entry's pin as written (``unpinned`` for an absent key), to notice a concurrent change."""
    value = entry.get("hardware_id", UNPINNED_LITERAL)
    return value if isinstance(value, str) else repr(value)


def _require_unchanged(data: dict[str, Any], name: str, expected: DeviceEntry, doing: str) -> dict[str, Any]:
    """Entry ``name`` under the writer's lock, refused unless it is still exactly the entry the verb checked (every
    field, the address and config included), so nothing edited in between is acted on."""
    raw = _require(_robots(data), name)
    try:
        now: DeviceEntry | None = DeviceEntry.from_robot_config(
            RobotConfig.from_dict(name, raw, managed="_format_version" in data)
        )
    except RobotsConfigError:
        now = None
    if now != expected:
        raise RobotsConfigError(f"robots.yaml entry {name!r} changed while {doing}; try again")
    return raw


def rename(old: str, new: str) -> DeviceEntry:
    """Rename entry ``old`` to ``new``, keeping its position, its ``primary:`` and everything in it.

    ``new`` must pass :func:`validate_name` and match no other entry (casefolded). ``device_state.json`` is keyed by
    identity, so it is untouched. Returns the renamed entry.
    """
    validate_name(new)

    def edit(data: dict[str, Any]) -> None:
        robots = _robots(data)
        _require(robots, old)
        taken = [k for k in robots if k != old and str(k).casefold() == new.casefold()]
        if taken:
            raise DeviceNameRefused(f"robots.yaml already has an entry named {taken[0]!r}")
        data["robots"] = {(new if k == old else k): v for k, v in robots.items()}

    write_robots_config(edit)
    logger.info("robots.yaml entry %r renamed to %r", old, new)
    from maxim.devices._read import get

    return get(new)


def forget(name: str) -> DeviceEntry:
    """Remove entry ``name``; returns what it was. On the primary entry the marker is cleared, never reassigned (§7).

    After the robots.yaml write, the identity's cached address is dropped too, unless another entry still pins it
    (the two files are not one transaction; a crash between them leaves a harmless stale row).
    """
    from maxim.devices._read import get
    from maxim.hardware import device_state

    removed = get(name)
    still_pinned = False

    def edit(data: dict[str, Any]) -> None:
        nonlocal still_pinned
        robots = _robots(data)
        _require_unchanged(data, name, removed, "it was being removed")
        del robots[name]
        still_pinned = _pinned_by(robots, str(removed.pin)) is not None

    write_robots_config(edit)
    if removed.primary:
        logger.warning(
            "Removed the primary entry %r: no entry is marked primary now (none was chosen for you; a run with no "
            "name still uses the only entry when exactly one is left)",
            name,
        )
    if removed.pin.is_pinned and not still_pinned:
        device_state.forget_identity(removed.pin)
    return removed


def _pinned_by(robots: dict[str, Any], hardware_id: str, *, besides: str | None = None) -> str | None:
    """The name of an entry other than ``besides`` that pins ``hardware_id`` as written, or ``None``."""
    for key, entry in robots.items():
        if key != besides and isinstance(entry, dict) and _raw_pin(entry) == hardware_id:
            return str(key)
    return None


def _pin_taken(hardware_id: str, other: str) -> DevicePinTaken:
    return DevicePinTaken(f"hardware_id {hardware_id} is already pinned by the robots.yaml entry {other!r}")


def _refuse_taken(robots: dict[str, Any], hardware_id: str, *, besides: str | None = None) -> None:
    other = _pinned_by(robots, hardware_id, besides=besides)
    if other is not None:
        raise _pin_taken(hardware_id, other)


def add(name: str, host: str, *, unpinned: bool = False, timeout: float = _PROBE_TIMEOUT_S) -> DeviceEntry:
    """Register the Reachy Mini at ``host`` as the new robots.yaml entry ``name`` (§3.1, §4.2). Returns it.

    ``name`` must pass :func:`validate_name` and match no entry (casefolded). The daemon at ``host`` (an IPv4
    literal or a name, resolved once) is read over REST and must pass a pinned connect's refusals
    (``identity.read_identity``). Its ``hardware_id`` becomes the pin; a daemon that reports none is refused unless
    ``unpinned=True``, which writes ``hardware_id: unpinned`` (a reported id is always pinned). An id another entry
    pins is :class:`~maxim.exceptions.DevicePinTaken`. The entry is written with ``host:`` set to the verified IPv4
    literal and ``config.robot_name`` to the daemon's reported name. It is not made primary (``maxim connect`` does
    that), and no address is cached. Refused while the offline latch is up. Picking a discovered candidate instead
    of a host arrives with discovery (PR 3).
    """
    from maxim.devices._read import _refuse_offline
    from maxim.hardware.reachy import identity, probe

    from maxim.devices._read import entries

    validate_name(name)
    taken = next((e.name for e in entries() if e.name.casefold() == name.casefold()), None)
    if taken is not None:  # before dialling; the write re-checks under the lock
        raise DeviceNameRefused(f"robots.yaml already has an entry named {taken!r}")
    _refuse_offline(name)
    outcome = identity.read_identity(
        probe.DialTarget(str(host), True), local_link=False, robot_id=name, timeout=timeout, allow_unreported=unpinned
    )
    hardware_id = outcome.hardware_id or UNPINNED_LITERAL
    config: dict[str, Any] = {"host": outcome.address}
    if outcome.robot_name:
        config["robot_name"] = outcome.robot_name

    def edit(data: dict[str, Any]) -> None:
        robots = _robots(data)
        taken = [k for k in robots if str(k).casefold() == name.casefold()]
        if taken:
            raise DeviceNameRefused(f"robots.yaml already has an entry named {taken[0]!r}")
        if hardware_id != UNPINNED_LITERAL:
            _refuse_taken(robots, hardware_id)
        robots[name] = {"type": "reachy_mini", "hardware_id": hardware_id, "config": config}
        data["robots"] = robots

    write_robots_config(edit)
    logger.info("robots.yaml: added %r, hardware_id %s at %s", name, hardware_id, outcome.address)
    from maxim.devices._read import get

    return get(name)


def _repin_dial(entry: DeviceEntry, host: str | None) -> tuple[Any, bool]:
    """Where ``repin`` reads the new identity: ``(DialTarget, local_link)``. ``host`` if given (a networked entry
    only); else where a PINNED entry is looked for (``identity.first_candidate``: 127.0.0.1 over ``localhost_only``,
    else ``host:``/``hostname:``), since that is what the entry becomes. Never a ``<robot_name>.local`` (a pinned
    entry is never looked for there, so its next connect would refuse it) and never the cached address (that belongs
    to the identity being replaced)."""
    from maxim.hardware.reachy import identity, probe

    if entry.robot_type != "reachy_mini":
        raise DeviceConfigRefused(
            f"robots.yaml entry {entry.name!r} is type {entry.robot_type!r}: only a Reachy Mini is repinned"
        )
    if entry.link == "tunnel":
        raise DeviceConfigRefused(
            f"robots.yaml entry {entry.name!r} is a tunnel entry: repin opens no SSH tunnel; edit its hardware_id by "
            "hand"
        )
    local_link = entry.link == "localhost_only"
    if host is not None:
        if local_link:
            raise DeviceConfigRefused(f"robots.yaml entry {entry.name!r} is localhost_only: it takes no host")
        return probe.DialTarget(str(host), True), False
    if not local_link and not entry.host and not entry.hostname:
        raise DeviceAddressless(
            f"robots.yaml entry {entry.name!r} has no host: or hostname:, where a pinned robot is looked for: give "
            f"one, `maxim device repin {entry.name} <host>`"
        )
    return identity.first_candidate(
        host=entry.host, hostname=entry.hostname, local_link=local_link, robot_id=entry.name
    ), local_link


def repin(
    name: str,
    host: str | None = None,
    *,
    confirm: Callable[[RepinContext], bool],
    expected_new: str | None = None,
    timeout: float = _PROBE_TIMEOUT_S,
) -> DeviceEntry:
    """Save the identity the robot at ``name``'s address (or ``host``) reports now, e.g. after an audio-board swap
    (§4.2, adversarial N1). Returns the updated entry.

    The id is read over REST through a pinned connect's refusals (``identity.read_identity``; a null id is
    refused). An id other than ``expected_new`` (when given; checked first, the same id included) is
    :class:`~maxim.exceptions.DeviceIdentityMismatch`; an id another entry pins is
    :class:`~maxim.exceptions.DevicePinTaken`. The id is read where a pinned entry is looked for, so an entry with
    no ``host:``/``hostname:`` needs ``host``. ``confirm`` receives the
    :class:`~maxim.hardware.devices_types.RepinContext` the CLI prints and must return ``True``, or nothing is
    written (``DeviceRepinDeclined``). With ``host``, ``host:`` is rewritten to the verified literal too. The
    replaced identity's cached address is dropped unless another entry still pins it; the new one is not recorded
    (a session-verified connect does that). The same id with no ``host`` changes nothing. The entry must be
    unchanged between the check and the write. Refused while the offline latch is up.
    """
    from maxim.devices._read import _refuse_offline, entries, get
    from maxim.hardware import device_state
    from maxim.hardware.reachy import identity

    entry = get(name)
    dial, local_link = _repin_dial(entry, host)
    _refuse_offline(name)
    outcome = identity.read_identity(
        dial,
        local_link=local_link,
        robot_id=name,
        timeout=timeout,
        media_backend=str(entry.config.get("media_backend", "default")),
    )
    new = str(outcome.hardware_id)
    new_host = str(outcome.address) if host is not None and str(outcome.address) != entry.host else None
    if expected_new is not None and new != expected_new:
        raise DeviceIdentityMismatch(
            f"robot {name!r}: the daemon at {outcome.address} reports hardware_id {new}, not the expected "
            f"{expected_new}; nothing is written"
        )
    if entry.pin.matches(new) and new_host is None:
        logger.info("robots.yaml entry %r already pins %s: nothing to repin", name, new)
        return entry
    context = RepinContext(
        name=name,
        old=entry.pin,
        new=new,
        address=str(outcome.address),
        host=new_host,
        version=outcome.version,
        robot_name=outcome.robot_name,
        wlan_ip=outcome.wlan_ip,
        last_seen=device_state.last_seen(entry.pin),
    )
    other = next((e.name for e in entries() if e.name != name and e.pin.matches(new)), None)
    if other is not None:  # before asking; the write re-checks under the lock
        raise _pin_taken(new, other)
    if confirm(context) is not True:
        raise DeviceRepinDeclined(f"repin of {name!r} to hardware_id {new} was not confirmed; nothing was written")
    old_still_pinned = False

    def edit(data: dict[str, Any]) -> None:
        nonlocal old_still_pinned
        robots = _robots(data)
        raw = _require_unchanged(data, name, entry, "it was being repinned")
        _refuse_taken(robots, new, besides=name)
        raw["hardware_id"] = new
        if new_host is not None:
            config = raw.setdefault("config", {})
            config["host"] = new_host
        old_still_pinned = _pinned_by(robots, str(entry.pin), besides=name) is not None

    write_robots_config(edit)
    logger.warning(
        "robots.yaml entry %r repinned: hardware_id %s -> %s%s",
        name,
        entry.pin,
        new,
        f", host: {new_host}" if new_host else "",
    )
    if entry.pin.is_pinned and not entry.pin.matches(new) and not old_still_pinned:
        device_state.forget_identity(entry.pin)
    return get(name)


def use(name: str, *, unpinned: bool = False) -> ResolvedDevice:
    """What ``maxim connect <name>`` does: :func:`~maxim.devices.resolve` the entry, then make it the only primary.

    Verification is REST only (owner D25): the identity, simulation flags, dial hygiene and proxy, as ``resolve``
    checks them; no SDK session is opened, and ``device_state.json`` is not written (only a session-verified
    connect records an address, so the next real run refreshes it). Strict, like ``resolve``: an unpinned entry needs
    ``unpinned=True``. The entry must be unchanged between the check and the write. Returns what ``resolve`` found.
    ``primary:`` is what a run with no robot named falls back to LAST (§3.1); :func:`~maxim.devices.bare_run_entry`
    says what such a run picks here, which ``maxim connect`` prints when it differs.
    """
    from maxim.devices._read import resolve

    found = resolve(name, unpinned=unpinned)

    def edit(data: dict[str, Any]) -> None:
        robots = _robots(data)
        _require_unchanged(data, name, found.entry, "connecting")
        for key, entry in robots.items():
            if not isinstance(entry, dict):
                continue
            if key == name:
                entry["primary"] = True
            else:
                entry.pop("primary", None)

    write_robots_config(edit)
    logger.info("robots.yaml: %r is now the primary robot (verified over REST via %s)", name, found.via)
    return found


def save_launch_defaults(
    name: str,
    *,
    mode: str | None = None,
    llm: str | None = None,
    interactive: bool | None = None,
    expected: DeviceEntry | None = None,
) -> DeviceEntry:
    """Save ``maxim embody``'s launch defaults on entry ``name`` (``--save-defaults``, #1806 PR 2b-ii, §3a, D8).

    Writes only the values given into the entry's ``launch:`` (``mode``, ``llm``, ``interactive``), leaving the
    others as they are; the operational mode is never stored (D8). The written file must load, so a ``mode`` that is
    not an embodied run mode is refused by the loader's own rule and nothing is written. The entry must still be
    ``expected`` (``maxim embody`` passes the entry its plan checked), else the one read here. Returns the updated
    entry, which ``maxim embody`` launches with.
    """
    from maxim.devices._read import get

    values = {k: v for k, v in (("mode", mode), ("llm", llm), ("interactive", interactive)) if v is not None}
    if not values:
        raise ValueError("save_launch_defaults needs at least one of mode=, llm=, interactive=")
    before = expected if expected is not None else get(name)

    def edit(data: dict[str, Any]) -> None:
        raw = _require_unchanged(data, name, before, "saving its launch defaults")
        launch = raw.get("launch")
        raw["launch"] = {**(launch if isinstance(launch, dict) else {}), **values}

    write_robots_config(edit)
    logger.info("robots.yaml entry %r: launch defaults saved (%s)", name, ", ".join(sorted(values)))
    return get(name)
