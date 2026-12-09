"""The write verbs of ``maxim.devices`` (#1806 PR 2-i, approach note §3b, §7): ``rename``, ``forget``, ``use``.

Each is one call to ``hardware/config.py::write_robots_config``, the only robots.yaml writer, editing the raw mapping
under its lock; this module is that writer's only ``src/`` caller (D10, ``utils/audit.py::robots_writer_violations``).
Python write verbs are operator writers: the architecture audit keeps every agent-reachable layer from importing
this package (``utils/audit.py`` ``LAYER_RULES``), and the agent's file tools may not write robots.yaml (D14).

``add`` and ``repin``, which read an identity from a daemon, arrive in PR 2-ii.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from maxim.exceptions import DeviceNameRefused, DeviceNotFound, RobotsConfigError
from maxim.hardware.config import RobotConfig, mesh_name_claim, write_robots_config
from maxim.hardware.devices_types import UNPINNED_LITERAL, DeviceEntry, ResolvedDevice

logger = logging.getLogger(__name__)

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
        still_pinned = any(isinstance(e, dict) and _raw_pin(e) == str(removed.pin) for e in robots.values())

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
