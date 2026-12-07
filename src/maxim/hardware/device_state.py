"""``<data_home>/util/device_state.json``: the last-good address of each pinned robot, keyed by identity (#1806 §4.2).

A pinned entry's candidates are, in order, its ``host:`` / ``hostname:`` resolved once, then the address its
identity was last VERIFIED at (§4.2). This module is that second candidate. It is a cache, never a trust anchor:

- a row is written only after the SDK session itself reported the pin (§4.3 step 3), by the controller, for a
  networked connect at an IPv4 literal (never a tunnel or ``localhost_only`` link);
- a cached address is re-verified like any candidate (REST pre-filter, then the session re-check), so a reassigned
  address fails the identity check rather than reaching another robot;
- it holds pinned identities only, keyed by ``hardware_id``, so renaming an entry need not touch it;
- it is NOT role-scoped: an address does not depend on the node's role (§2 front-gate table);
- the agent's file tools may not write it (``tools/base.py::_CONTROL_PLANE_DATA_FILES``, D14).

Failures never stop a connect: an unreadable, malformed or newer file means "no cached candidate" (logged), and a
write that cannot happen is logged and skipped. Shape: ``{"_format_version": "1.0", "identities": {<hardware_id>:
{"address": "192.0.2.10", "last_seen": "<UTC ISO-8601>"}}}``.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from maxim.exceptions import RobotsConfigError
from maxim.hardware.devices_types import HARDWARE_ID_PATTERN, DevicePin

logger = logging.getLogger(__name__)

DEVICE_STATE_FILE_TYPE = "device_state"
DEVICE_STATE_FORMAT_VERSION = "1.0"
_LOCK_TIMEOUT_S = 5.0


class _Unusable(Exception):
    """The file exists but cannot be used (unreadable, malformed, or written by a newer Maxim)."""

    def __init__(self, reason: str, *, newer: bool = False) -> None:
        super().__init__(reason)
        self.newer = newer


def device_state_path() -> Path:
    """``<data_home>/util/device_state.json``; never role-scoped (an address does not depend on the role).

    Resolved like robots.yaml (``robots_yaml_data_home``), so a relative ``MAXIM_DATA_HOME`` raises
    ``RobotsConfigError`` rather than caching under whatever directory the run started in (review 1d-i W5).
    """
    from maxim.hardware.config import robots_yaml_data_home

    return robots_yaml_data_home() / "util" / "device_state.json"


def _canonical_ipv4(value: object) -> str | None:
    """``value`` when it is already a canonical dotted-quad IPv4 literal, else ``None`` (no octal/hex/short forms)."""
    if not isinstance(value, str):
        return None
    try:
        return value if str(ipaddress.IPv4Address(value)) == value else None
    except ValueError:
        return None


def _read(target: Path) -> dict[str, dict[str, str]]:
    """The valid rows of ``target`` (``{}`` when it does not exist); raises :class:`_Unusable`."""
    from maxim.utils.format_version import check_format_version

    try:
        if not target.is_file():  # raises PermissionError (EACCES) on 3.12+ for an unreadable parent (review E2)
            return {}
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise _Unusable(f"unreadable ({type(e).__name__}: {e})") from e
    if not isinstance(data, dict) or not isinstance(data.get("identities", {}), dict):
        raise _Unusable("malformed (root or 'identities' is not a mapping)")
    raw = data.get("_format_version")
    if not isinstance(raw, str) or re.fullmatch(r"[0-9]+\.[0-9]+", raw) is None:
        raise _Unusable(f"malformed _format_version {raw!r}")
    if tuple(int(p) for p in raw.split(".")) > tuple(int(p) for p in DEVICE_STATE_FORMAT_VERSION.split(".")):
        raise _Unusable(f"written by a newer Maxim (_format_version {raw!r})", newer=True)
    check_format_version(data, DEVICE_STATE_FILE_TYPE, log=logger)
    rows: dict[str, dict[str, str]] = {}
    for hardware_id, row in data.get("identities", {}).items():
        address = _canonical_ipv4(row.get("address")) if isinstance(row, dict) else None
        if not isinstance(hardware_id, str) or HARDWARE_ID_PATTERN.fullmatch(hardware_id) is None or address is None:
            logger.warning("%s: ignoring a malformed row for %r", target, hardware_id)
            continue
        last_seen = row.get("last_seen")
        rows[hardware_id] = {"address": address, "last_seen": last_seen if isinstance(last_seen, str) else ""}
    return rows


def _row(pin: DevicePin) -> dict[str, str] | None:
    """``pin``'s row (``address``, ``last_seen``), or ``None`` (unpinned, no row, or an unusable file, logged)."""
    if not pin.is_pinned:
        return None
    try:
        target = device_state_path()
    except RobotsConfigError as e:
        logger.warning("No cached address for %s: %s", pin, e)
        return None
    try:
        return _read(target).get(str(pin.hardware_id))
    except _Unusable as e:
        logger.warning("%s is %s: no cached address for %s", target, e, pin)
        return None


def last_good_address(pin: DevicePin) -> str | None:
    """The address ``pin`` was last verified at, or ``None`` (unpinned, no row, or an unusable file, logged)."""
    row = _row(pin)
    return row["address"] if row else None


def last_seen(pin: DevicePin) -> str | None:
    """When ``pin`` was last session-verified (an ISO-8601 UTC stamp), or ``None``; what ``maxim device repin``
    shows for the identity it replaces (§4.2)."""
    row = _row(pin)
    stamp = row["last_seen"] if row else ""
    try:  # the file is data, not trusted text: only a real timestamp is shown, canonicalised
        return datetime.fromisoformat(stamp).isoformat(timespec="seconds") if stamp else None
    except ValueError:
        logger.warning("Ignoring a malformed last_seen for %s", pin)
        return None


def record_last_good(pin: DevicePin, address: str) -> None:
    """Record that ``pin`` was session-verified at ``address`` now. Logs and skips when it cannot (a cache, §4.2).

    Only for a pinned identity at a canonical IPv4 literal. The read-modify-write runs under a ``FileLock`` beside
    the file, written through ``atomic_write_json`` with ``_format_version`` (the ``util/*`` rule). A newer file is
    never overwritten; a malformed one is replaced.
    """
    from filelock import FileLock, Timeout

    from maxim.utils.atomic_io import atomic_write_json
    from maxim.utils.format_version import with_format_version

    literal = _canonical_ipv4(address)
    if not pin.is_pinned or literal is None:
        logger.warning("Not caching %r for %s: only a pinned identity at an IPv4 literal is cached", address, pin)
        return
    try:
        target = device_state_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock", timeout=_LOCK_TIMEOUT_S):
            try:
                rows = _read(target)
            except _Unusable as e:
                if e.newer:
                    logger.warning("%s is %s: not overwriting it with %s's address", target, e, pin)
                    return
                logger.warning("%s is %s: replacing it", target, e)
                rows = {}
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            rows[str(pin.hardware_id)] = {"address": literal, "last_seen": stamp}
            payload: dict[str, Any] = {"identities": rows}
            atomic_write_json(str(target), with_format_version(payload, DEVICE_STATE_FORMAT_VERSION))
    except (OSError, Timeout, RobotsConfigError) as e:
        logger.warning("Could not cache %s's address (%s: %s)", pin, type(e).__name__, e)


def forget_identity(pin: DevicePin) -> None:
    """Drop ``pin``'s row (``maxim device forget``, or ``repin`` for the identity it replaced, after the robots.yaml
    write; §7). Logs and skips when it cannot.

    Same lock and writer as :func:`record_last_good`. A missing row or file is nothing to do; a newer file is never
    rewritten. The two files are not one transaction: a crash between them leaves a harmless stale row (§7, N9).
    """
    from filelock import FileLock, Timeout

    from maxim.utils.atomic_io import atomic_write_json
    from maxim.utils.format_version import with_format_version

    if not pin.is_pinned:
        return
    try:
        target = device_state_path()
        if not target.exists():
            return
        with FileLock(str(target) + ".lock", timeout=_LOCK_TIMEOUT_S):
            try:
                rows = _read(target)
            except _Unusable as e:
                logger.warning("%s is %s: not removing %s's row", target, e, pin)
                return
            if rows.pop(str(pin.hardware_id), None) is None:
                return
            payload: dict[str, Any] = {"identities": rows}
            atomic_write_json(str(target), with_format_version(payload, DEVICE_STATE_FORMAT_VERSION))
    except (OSError, Timeout, RobotsConfigError) as e:
        logger.warning("Could not remove %s's cached address (%s: %s)", pin, type(e).__name__, e)


__all__ = [
    "DEVICE_STATE_FILE_TYPE",
    "device_state_path",
    "forget_identity",
    "last_good_address",
    "last_seen",
    "record_last_good",
]
