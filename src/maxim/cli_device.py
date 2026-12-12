"""``maxim device list | show | check | add | rename | forget | repin`` and ``maxim connect``: a thin shell over
``maxim.devices``.

#1806 PR 1d-ii (the read verbs), PR 2-i and PR 2-ii (the write verbs). Plain text, no Rich markup, so a device-reported string
(already sanitised at ingest, §6) is printed as is and nothing in it can render as markup or a link. ``--json``
prints the read verbs' data machine-readably. Exit codes: 0, or 1 when ``check`` reports a failing row (doctor's
convention); 2 for a broken robots.yaml, an unknown name, a refused name, identity or connect, an unconfirmed
repin, or a bad command.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from maxim.exceptions import DeviceConnectRefused, RobotsConfigError

if TYPE_CHECKING:
    from maxim.hardware.devices_types import RepinContext

DEVICE_USAGE = """usage: maxim device list [--json]
       maxim device show <name> [--json]
       maxim device check [<name>] [--json]
       maxim device add <name> <host> [--unpinned]
       maxim device rename <old> <new>
       maxim device forget <name>
       maxim device repin <name> [<host>] [--yes]

  list    every robots.yaml entry: name, type, identity pin (or UNPINNED), address, link
  show    one entry, matched by its exact name
  check   layered REST/TCP diagnosis, the rows `maxim doctor` shows (resolution, TCP :8000, daemon status, identity,
          era, state, proxy); never moves the robot and never opens an SSH tunnel. Without a name, every entry.
  add     register the robot at <host> (an IP or a name) as entry <name>: its hardware_id is read over REST there
          and pinned, host: is saved as the verified IP. A daemon that reports no hardware_id needs --unpinned.
          Never made primary (see `maxim connect`). Picking a discovered robot instead of a host comes later.
  rename  rename an entry (lowercase letters, digits, '-', '_'); its primary marker moves with it
  forget  remove an entry; removing the primary leaves no primary (none is chosen for you)
  repin   save the hardware_id the robot reports now (after an audio-board swap), at its address or <host> (which
          then becomes its host:). Shows the old and new identity and asks; --yes skips the question, and without
          a terminal --yes is required. If a run was refused for an identity mismatch, check your network or DHCP
          first: another robot may answer at that address.

See also `maxim connect <name>`.
Not `maxim peer connect`: these commands manage robots (devices), not leader/peer nodes."""

CONNECT_USAGE = """usage: maxim connect <name> [--unpinned]

  Verify the robots.yaml entry <name> over REST (the daemon must report the entry's hardware_id, with simulation
  off, at a clean address with no proxy in the way) and make it the primary robot. Opens no robot session and moves
  nothing. An entry with no hardware_id needs --unpinned. Not `maxim peer connect`, which joins a leader."""

# verb -> (min names, max names, the options it takes)
_VERBS: dict[str, tuple[int, int, frozenset[str]]] = {
    "list": (0, 0, frozenset({"--json"})),
    "show": (1, 1, frozenset({"--json"})),
    "check": (0, 1, frozenset({"--json"})),
    "add": (2, 2, frozenset({"--unpinned"})),
    "rename": (2, 2, frozenset()),
    "forget": (1, 1, frozenset()),
    "repin": (1, 2, frozenset({"--yes"})),
}


def _refused(where: str, e: Exception) -> int:
    print(f"{where}: {e}", file=sys.stderr)
    hint = getattr(e, "fix_hint", None)
    if hint:
        print(f"  fix: {hint}", file=sys.stderr)
    return 2


def run_device_subcommand(argv: Sequence[str]) -> int:
    args = list(argv)
    if any(a in ("-h", "--help") for a in args):
        print(DEVICE_USAGE)
        return 0
    known = frozenset().union(*(shape[2] for shape in _VERBS.values()))
    options = {a for a in args if a in known}
    rest = [a for a in args if a not in known]
    unknown = [a for a in rest if a.startswith("-")]
    if not rest or unknown:
        what = f"unknown option(s) {' '.join(unknown)}" if unknown else "give a command"
        print(f"maxim device: {what}\n\n{DEVICE_USAGE}", file=sys.stderr)
        return 2
    verb, names = rest[0], rest[1:]
    shape = _VERBS.get(verb)
    if shape is None or not shape[0] <= len(names) <= shape[1] or not options <= shape[2]:
        print(f"maxim device: unknown or malformed command {' '.join(args)!r}\n\n{DEVICE_USAGE}", file=sys.stderr)
        return 2
    as_json = "--json" in options
    try:
        if verb == "list":
            return _list(as_json)
        if verb == "show":
            return _show(names[0], as_json)
        if verb == "check":
            return _check(names[0] if names else None, as_json)
        if verb == "add":
            return _add(names[0], names[1], unpinned="--unpinned" in options)
        if verb == "rename":
            return _rename(names[0], names[1])
        if verb == "repin":
            return _repin(names[0], names[1] if len(names) > 1 else None, yes="--yes" in options)
        return _forget(names[0])
    except (RobotsConfigError, DeviceConnectRefused) as e:
        return _refused(f"maxim device {verb}", e)


def run_connect_subcommand(argv: Sequence[str]) -> int:
    """``maxim connect <name> [--unpinned]``: ``maxim.devices.use`` (D1, D2; owner D25: REST-verified, no session)."""
    from maxim import devices

    args = list(argv)
    if any(a in ("-h", "--help") for a in args):
        print(CONNECT_USAGE)
        return 0
    unpinned = "--unpinned" in args
    rest = [a for a in args if a != "--unpinned"]
    if len(rest) != 1 or rest[0].startswith("-"):
        print(f"maxim connect: give one entry name\n\n{CONNECT_USAGE}", file=sys.stderr)
        return 2
    try:
        found = devices.use(rest[0], unpinned=unpinned)
    except (RobotsConfigError, DeviceConnectRefused) as e:
        return _refused("maxim connect", e)
    if found.verified:
        what = f"verified hardware_id {found.entry.pin} at {found.address} ({found.via})"
    elif found.via == "tunnel":
        what = "a tunnel entry: checked at connect, when a run opens the tunnel"
    elif found.via == "not_probed":
        what = f"type {found.entry.robot_type!r}: not probed"
    else:
        what = f"UNPINNED: reachable at {found.address or found.entry.host}, no identity check"
    print(f"{found.entry.name} is now the primary robot ({what}).")
    picks, refused = devices.bare_run_entry()
    if picks != found.entry.name:
        if refused is not None:
            what = f"would be refused ({refused})"
        else:
            what = f"still picks {picks!r}" if picks else "still picks no entry (headless)"
        print(
            f"Note: a run with no robot named {what} here ($MAXIM_DEVICE, $MAXIM_ROBOT_NAME or an entry named "
            f"reachy_mini comes before the primary). Use --device {found.entry.name}"
            f"{'' if found.entry.pin.is_pinned else ' --unpinned'} to choose it explicitly."
        )
    return 0


def _add(name: str, host: str, *, unpinned: bool) -> int:
    from maxim import devices

    before = devices.bare_run_entry()
    entry = devices.add(name, host, unpinned=unpinned)
    pin = f"pinned to hardware_id {entry.pin}" if entry.pin.is_pinned else "UNPINNED (no identity check)"
    print(f"Added {entry.name}: host {entry.host}, {pin}.")
    print(f"Make it the primary robot with `maxim connect {entry.name}`, or use --device {entry.name}.")
    after = devices.bare_run_entry()
    if after != before:  # a new entry, or the first pin, changes what a run with no robot named does (review W-F1)
        picks, refused = after
        was = "was refused" if before[1] else f"used {before[0] or 'no robot (headless)'}"
        now = f"is refused ({refused})" if refused is not None else f"picks {picks or 'no robot (headless)'}"
        print(f"Note: a run with no robot named {was}; it now {now}. Name one with --device, or `maxim connect`.")
    return 0


def _ask_repin(context: RepinContext) -> bool:
    for line in context.lines():
        print(line)
    try:
        answer = input(f"Save hardware_id {context.new} for {context.name}? [y/N] ")
    except EOFError:
        print()  # end the prompt line, so the refusal starts on its own
        return False
    return answer.strip().lower() in ("y", "yes")


def _repin(name: str, host: str | None, *, yes: bool) -> int:
    from maxim import devices
    from maxim.exceptions import DeviceRepinDeclined

    if not yes and not sys.stdin.isatty():
        raise DeviceRepinDeclined(f"maxim device repin {name} needs a terminal to confirm, or --yes")

    def confirm(context: RepinContext) -> bool:
        if yes:
            for line in context.lines():
                print(line)
            return True
        return _ask_repin(context)

    before = devices.get(name)
    entry = devices.repin(name, host, confirm=confirm)
    if entry.pin == before.pin and entry.host == before.host:
        print(f"{name} already pins hardware_id {entry.pin}: nothing changed.")
        return 0
    moved = f", host {entry.host}" if entry.host != before.host else ""
    print(f"Repinned {name}: hardware_id {entry.pin}{moved}.")
    return 0


def _rename(old: str, new: str) -> int:
    from maxim import devices

    entry = devices.rename(old, new)
    print(f"Renamed {old} to {entry.name}" + (" (still the primary robot)." if entry.primary else "."))
    return 0


def _forget(name: str) -> int:
    from maxim import devices

    removed = devices.forget(name)
    print(f"Removed {removed.name}.")
    if removed.primary:
        print(
            "It was the primary robot; no entry is marked primary now (with exactly one entry left, a run with no name "
            "still uses it). Pick one with `maxim connect <name>`."
        )
    return 0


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
