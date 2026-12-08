"""``maxim device list | show <name> | check [<name>]``: a thin shell over ``maxim.devices`` (#1806 PR 1d-ii).

Plain text, no Rich markup, so a device-reported string (already sanitised at ingest, §6) is printed as is and
nothing in it can render as markup or a link. ``--json`` prints the same data machine-readably. Exit codes: 0, or
1 when ``check`` reports a failing row (doctor's convention); 2 for a broken robots.yaml or an unknown name. The
write verbs (``add``, ``rename``, ``forget``, ``repin``, ``use``/``maxim connect``) arrive in PR 2.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from typing import Any

from maxim.exceptions import DeviceSelectionRefused, RobotsConfigError

DEVICE_USAGE = """usage: maxim device list [--json]
       maxim device show <name> [--json]
       maxim device check [<name>] [--json]

  list    every robots.yaml entry: name, type, identity pin (or UNPINNED), address, link
  show    one entry, matched by its exact name
  check   layered REST/TCP diagnosis, the rows `maxim doctor` shows (resolution, TCP :8000, daemon status, identity, era, state, proxy);
          never moves the robot and never opens an SSH tunnel. Without a name, every entry.

Not `maxim peer connect`: these commands manage robots (devices), not leader/peer nodes."""


def run_device_subcommand(argv: Sequence[str]) -> int:
    args = list(argv)
    if any(a in ("-h", "--help") for a in args):
        print(DEVICE_USAGE)
        return 0
    as_json = "--json" in args
    rest = [a for a in args if a != "--json"]
    unknown = [a for a in rest if a.startswith("-")]
    if not rest or unknown:
        what = f"unknown option(s) {' '.join(unknown)}" if unknown else "give a command"
        print(f"maxim device: {what}\n\n{DEVICE_USAGE}", file=sys.stderr)
        return 2
    verb, names = rest[0], rest[1:]
    if verb not in ("list", "show", "check") or (verb == "list" and names) or len(names) > 1:
        print(f"maxim device: unknown or malformed command {' '.join(rest)!r}\n\n{DEVICE_USAGE}", file=sys.stderr)
        return 2
    if verb == "show" and not names:
        print("maxim device show: give an entry name\n\n" + DEVICE_USAGE, file=sys.stderr)
        return 2
    try:
        if verb == "list":
            return _list(as_json)
        if verb == "show":
            return _show(names[0], as_json)
        return _check(names[0] if names else None, as_json)
    except (RobotsConfigError, DeviceSelectionRefused) as e:
        print(f"maxim device {verb}: {e}", file=sys.stderr)
        hint = getattr(e, "fix_hint", None)
        if hint:
            print(f"  fix: {hint}", file=sys.stderr)
        return 2


def _entry_dict(entry: Any) -> dict[str, Any]:
    return {
        "name": entry.name,
        "type": entry.robot_type,
        "kind": entry.kind,
        "primary": entry.primary,
        "hardware_id": entry.pin.hardware_id,
        "host": entry.host,
        "hostname": entry.hostname,
        "daemon_name": entry.daemon_name,
        "link": entry.link,
        "launch": dict(entry.launch),
    }


def _address(entry: Any) -> str:
    """Where a connect looks for the robot: the address rule itself (``probe.dial_target``), never a restatement."""
    from maxim.hardware.reachy import probe

    if entry.robot_type != "reachy_mini":
        return "not networked"
    if entry.link == "localhost_only":
        return "127.0.0.1 (localhost_only)"
    if entry.link == "tunnel":
        return f"127.0.0.1 via an SSH tunnel to {entry.host}" if entry.host else "tunnel (no host:)"
    dial = probe.dial_target(
        host=entry.host, hostname=entry.hostname, daemon_name=entry.daemon_name, pinned=entry.pin.is_pinned
    )
    if dial is None:
        return "no address"
    if dial.explicit_host:
        return f"host {dial.target}"
    return f"hostname {dial.target}" if dial.typed else f"{dial.target} (mDNS)"


def _list(as_json: bool) -> int:
    from maxim import devices

    found = devices.entries()
    if as_json:
        print(json.dumps([_entry_dict(e) for e in found], indent=2))
        return 0
    if not found:
        print("No robots.yaml entries. Add one with host: <robot-ip> (see docs/user/robot-setup.md).")
        return 0
    for e in found:
        mark = "*" if e.primary else " "
        pin = str(e.pin) if e.pin.is_pinned else "UNPINNED"
        print(f"{mark} {e.name}  type={e.robot_type}  pin={pin}  {_address(e)}  link={e.link}")
    return 0


def _show(name: str, as_json: bool) -> int:
    from maxim import devices

    entry = devices.get(name)
    data = _entry_dict(entry)
    if as_json:
        print(json.dumps({**data, "config": dict(entry.config)}, indent=2, default=str))
        return 0
    data["hardware_id"] = data["hardware_id"] or "UNPINNED (no identity check)"
    for key, value in data.items():
        print(f"{key:12} {value}")
    for key, value in entry.config.items():
        print(f"config.{key:5} {value}")
    return 0


def _check(name: str | None, as_json: bool) -> int:
    from maxim import devices
    from maxim.doctor.cli import json_report, print_report, worst_status

    if name is None:
        devices.entries()  # a broken robots.yaml exits 2 here, as for list/show; the library reports it as a row
    report = devices.check(name)
    if as_json:
        json_report(report.sections, report.platform)
    else:
        print_report(report.sections)
    return 1 if worst_status(report.sections) == "fail" else 0
