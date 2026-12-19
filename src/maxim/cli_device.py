"""``maxim device list | show | check | add | rename | forget | repin | relocate``, ``maxim connect``, ``maxim
discover`` and ``maxim embody``'s planning: a thin shell over ``maxim.devices``.

#1806 PR 1d-ii (the read verbs), PR 2-i and PR 2-ii (the write verbs), PR 3 (discovery: ``maxim discover``,
``relocate``, ``add`` with no host). This module and ``hardware/reachy/discovery.py`` are the only places that may
reveal advertised text (``Advertised.reveal_advertised_text``; ``utils/audit.py::advertised_reveal_violations``): the
operator's display and ``--json``, always labelled as advertised and unverified. Plain text, no Rich markup, so a device-reported string
(already sanitised at ingest, §6) is printed as is and nothing in it can render as markup or a link. ``--json``
prints the read verbs' data machine-readably. Exit codes: 0, or 1 when ``check`` reports a failing row (doctor's
convention); 2 for a broken robots.yaml, an unknown name, a refused name, identity or connect, an unconfirmed
repin, or a bad command.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from maxim.exceptions import DeviceConnectRefused, RobotsConfigError

if TYPE_CHECKING:
    from maxim.devices._read import RefusalKind
    from maxim.hardware.devices_types import LaunchPlan, RepinContext
    from maxim.hardware.reachy.discovery import Advertised, DiscoveredDevice, DiscoveryReport, RelocateContext

DEVICE_USAGE = """usage: maxim device list [--json]
       maxim device show <name> [--json]
       maxim device check [<name>] [--json]
       maxim device add <name> [<host>] [--unpinned]
       maxim device rename <old> <new>
       maxim device forget <name>
       maxim device repin <name> [<host>] [--yes]
       maxim device relocate <name> [--yes]

  list    every robots.yaml entry: name, type, identity pin (or UNPINNED), address, link
  show    one entry, matched by its exact name
  check   layered REST/TCP diagnosis, the rows `maxim doctor` shows (resolution, TCP :8000, daemon status, identity,
          era, state, proxy); never moves the robot and never opens an SSH tunnel. Without a name, every entry.
  add     register the robot at <host> (an IP or a name) as entry <name>: its hardware_id is read over REST there
          and pinned, host: is saved as the verified IP. A daemon that reports no hardware_id needs --unpinned.
          Never made primary (see `maxim connect`). Without <host> (at a terminal): discover robots on this
          network, read each one's identity over REST and pick one by number (--unpinned needs a <host>).
  rename  rename an entry (lowercase letters, digits, '-', '_'); its primary marker moves with it
  forget  remove an entry; removing the primary leaves no primary (none is chosen for you)
  repin   save the hardware_id the robot reports now (after an audio-board swap), at its address or <host> (which
          then becomes its host:). Shows the old and new identity and asks; --yes skips the question, and without
          a terminal --yes is required. If a run was refused for an identity mismatch, check your network or DHCP
          first: another robot may answer at that address.
  relocate  find a pinned robot whose address changed (DHCP): its host: is checked first, then the network is
          browsed and only an address whose daemon reports the entry's hardware_id over REST is offered. Shows the
          old and new address and asks; --yes skips the question, and without a terminal --yes is required.

See also `maxim connect <name>` and `maxim discover`.
Not `maxim peer connect`: these commands manage robots (devices), not leader/peer nodes."""

CONNECT_USAGE = """usage: maxim connect <name> [--unpinned]

  Verify the robots.yaml entry <name> over REST (the daemon must report the entry's hardware_id, with simulation
  off, at a clean address with no proxy in the way) and make it the primary robot. Opens no robot session and moves
  nothing. An entry with no hardware_id needs --unpinned. Not `maxim peer connect`, which joins a leader."""

EMBODY_USAGE = """usage: maxim embody <name> [--mode MODE] [--operational-mode {passive,active,singularity}] [--llm PROFILE]
                    [--interactive {true,false}] [--unpinned] [--no-media] [--dry-run] [--save-defaults]

  Check the robots.yaml entry <name> and launch the robot runtime on it  [experimental]. It resolves and verifies the
  robot over REST (its hardware_id, simulation off, a clean address), refuses a daemon that is unreachable, on
  another SDK version or not running, and an LLM the run could not load, prints the plan (address, identity, run mode, operational mode,
  whether the head moves, the LLM, media) and launches it: the verified address and pin are used as checked, and the
  run is refused if the entry is edited in between.

  --mode            an embodied run mode: exploration (default), live, sleep, train, reflection; else the entry's
                    launch.mode
  --operational-mode  the capability you grant (default: what the run mode implies); never saved
  --llm, --interactive  else the entry's launch: values, else MAXIM_LLM_PROFILE or maxim config llm.profile
                    (else the run chooses the LLM at start), and the run's default interactivity
  --unpinned        allow an entry with no hardware_id (no identity check)
  --no-media        run without the camera; otherwise exploration and live require a live camera at connect,
                    and a run started in another mode requires it once it switches to one of them
  --dry-run         print the plan and stop; nothing connects and nothing moves
  --save-defaults   save the typed --mode/--llm/--interactive as the entry's launch: defaults (then launch, or stop
                    with --dry-run)

  The only `maxim device` command that can move the robot. Exits 2 when the entry, the check or the connect is
  refused; a failed connect never falls back to headless."""

# verb -> (min names, max names, the options it takes)
_VERBS: dict[str, tuple[int, int, frozenset[str]]] = {
    "list": (0, 0, frozenset({"--json"})),
    "show": (1, 1, frozenset({"--json"})),
    "check": (0, 1, frozenset({"--json"})),
    "add": (1, 2, frozenset({"--unpinned"})),
    "rename": (2, 2, frozenset()),
    "forget": (1, 1, frozenset()),
    "repin": (1, 2, frozenset({"--yes"})),
    "relocate": (1, 1, frozenset({"--yes"})),
}

DISCOVER_USAGE = """usage: maxim discover [--timeout SECONDS] [--json]

  Browse this network for Reachy Mini robots over mDNS (default 5 s, at most 30). Everything shown is ADVERTISED and
  UNVERIFIED: any device on the network can advertise any name or id. At most 16 names are kept, only private
  addresses (RFC 1918, or 100.64.0.0/10 for Tailscale), and an address counts as answering when the daemon port
  (8000) accepts a connection; the advertised port is never dialled and no robot session is opened. Also lists the
  robots.yaml entries and the mesh nodes. Add one with `maxim device add <name>` (which verifies it over REST)."""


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
            if len(names) == 1:
                return _add_discovered(names[0], unpinned="--unpinned" in options)
            return _add(names[0], names[1], unpinned="--unpinned" in options)
        if verb == "rename":
            return _rename(names[0], names[1])
        if verb == "repin":
            return _repin(names[0], names[1] if len(names) > 1 else None, yes="--yes" in options)
        if verb == "relocate":
            return _relocate(names[0], yes="--yes" in options)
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


def _relocate(name: str, *, yes: bool) -> int:
    from maxim import devices
    from maxim.exceptions import DeviceRelocateDeclined

    if not yes and not sys.stdin.isatty():
        raise DeviceRelocateDeclined(f"maxim device relocate {name} needs a terminal to confirm, or --yes")

    def confirm(context: RelocateContext) -> bool:
        for line in context.lines():
            print(line)
        print(f"advertised   {_shown(context.advertised_name) or 'none'} (advertised, unverified)")
        if yes:
            return True
        try:
            answer = input(f"Save host: {context.address} for {context.name}? [y/N] ")
        except EOFError:
            print()
            return False
        return answer.strip().lower() in ("y", "yes")

    before = devices.get(name)
    entry = devices.relocate(name, confirm=confirm)
    if entry.host == before.host:
        print(f"{name} answers at its current address ({entry.host or entry.hostname}): nothing changed.")
        return 0
    print(f"Relocated {name}: host {entry.host} (hardware_id {entry.pin} verified there over REST).")
    return 0


def _shown(value: Advertised | None) -> str:
    """Advertised text for the operator's own display (sanitised at ingest; the CLI prints no markup)."""
    return value.reveal_advertised_text() if value is not None else ""


def _add_discovered(name: str, *, unpinned: bool) -> int:
    """``maxim device add <name>`` with no host (owner D34): discover, read each answering address over REST, list
    only the verified rows and add the picked literal (``devices.add`` reads the identity again)."""
    from maxim import devices
    from maxim.devices._read import VERIFY_MAX
    from maxim.exceptions import DeviceNameRefused

    if unpinned:
        print("maxim device add: --unpinned needs a <host> (a discovered robot is always pinned)", file=sys.stderr)
        return 2
    if not sys.stdin.isatty():
        print(
            f"maxim device add: give the host (`maxim device add {name} <host>`), or run it at a terminal",
            file=sys.stderr,
        )
        return 2
    devices.validate_name(name)
    if any(e.name.casefold() == name.casefold() for e in devices.entries()):
        raise DeviceNameRefused(f"robots.yaml already has an entry named {name!r}")
    report = devices.discover()
    answering = [(d, a) for d in report.devices for a in d.reachable]
    if report.truncated or len(answering) > VERIFY_MAX:
        print(
            f"maxim device add: discovery was cut short or found more than {VERIFY_MAX} answering addresses "
            f"({len(answering)} answering; {report.counts()}); give the host: `maxim device add {name} <host>`",
            file=sys.stderr,
        )
        return 2
    rows, unpickable, kind = _verified_rows(answering)
    for line in unpickable:
        print(line)
    if rows is None:
        print(
            "maxim device add: two addresses report the same hardware_id with different wlan_ip; give the host",
            file=sys.stderr,
        )
        return 2
    if not rows:
        if kind is not None:  # a local cause, not the network: the mDNS hint would be wrong (reviews DW-2, EX2-2)
            cause = (
                "a local setting refused every address (a proxy: add the robot's address to NO_PROXY and "
                "no_proxy; or the reachy extra's install)"
                if kind == "local"
                else "a local setting or the SDK version refused an address listed above before its id could be read "
                "(a version mismatch names the SDK to install)"
            )
            print(
                f"No robot could be verified over REST: {cause}. Run `maxim doctor`, or "
                "`maxim device add <name> <host>` to see the full refusal.",
                file=sys.stderr,
            )
            return 2
        print(f"No robot could be verified over REST.{_no_candidates_hint()}", file=sys.stderr)
        return 2
    for number, (address, outcome, device) in enumerate(rows, 1):
        flag = " (advertised name shared with another record)" if device.duplicate_name else ""
        print(
            f"{number}. {address}  hardware_id {outcome.hardware_id}  daemon {outcome.robot_name or 'unnamed'}, "
            f"version {outcome.version or 'unknown'}  advertised as {_shown(device.instance) or '?'}{flag}"
        )
    try:
        answer = input(f"Add which robot as {name}? [1-{len(rows)}, Enter to cancel] ").strip()
    except EOFError:
        print()
        answer = ""
    if not answer.isdecimal() or not 1 <= int(answer) <= len(rows):
        print("Nothing added.")
        return 0
    return _add(name, rows[int(answer) - 1][0], unpinned=False)


def _verified_rows(
    answering: list[tuple[DiscoveredDevice, str]],
) -> tuple[list[tuple[str, Any, DiscoveredDevice]] | None, list[str], RefusalKind | None]:
    """Each answering address read over REST through ``maxim.devices``' own reader (``read_candidates``, the save
    path's refusals; relocate's too). Returns the pickable rows, one per robot (``robots_by_id``), or ``None`` when one
    id answers as two robots (different ``wlan_ip``); the lines for rows that cannot be picked (a refusal is shown by
    its class name only); and, when no row can be picked, the local cause that makes the network hint wrong
    (``refusal_kind``, relocate's rule too)."""
    from maxim.devices._read import read_candidates, refusal_kind, robot_literal, robots_by_id

    device_at = {address: device for device, address in answering}
    outcomes, failures = read_candidates(list(device_at), robot_id="discovered", timeout=5.0, allow_unreported=True)
    unpickable = [f"-  {address}  refused ({cls})" for address, cls in failures]
    unpickable += [
        f"-  {o.address}  unreported hardware_id: use `maxim device add <name> {o.address} --unpinned`"
        for o in outcomes
        if o.hardware_id is None
    ]
    outcome_at = {str(o.address): o for o in outcomes}
    rows: list[tuple[str, Any, DiscoveredDevice]] = []
    for robots in robots_by_id(outcomes).values():
        if len(robots) > 1:
            return None, unpickable, None
        ((key, addresses),) = robots.items()
        literal = robot_literal(key, addresses)
        rows.append((literal, outcome_at[literal], device_at[literal]))
    return rows, unpickable, (refusal_kind(failures, answered=bool(outcomes)) if not rows else None)


def _no_candidates_hint() -> str:
    if sys.platform == "darwin":
        return (
            " If the robot is on, check that this terminal may use the local network (System Settings > Privacy & "
            "Security > Local Network), or give its address."
        )
    return " If the robot is on, check that multicast and UDP 5353 are allowed here, or give its address."


def run_discover_subcommand(argv: Sequence[str]) -> int:
    """``maxim discover [--timeout S] [--json]``: ``maxim.devices.discover``, then the entries and mesh nodes."""
    import argparse

    from maxim import devices

    if any(a in ("-h", "--help") for a in argv):
        print(DISCOVER_USAGE)
        return 0
    parser = argparse.ArgumentParser(
        prog="maxim discover", usage="maxim discover [--timeout S] [--json]", add_help=False
    )
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--json", action="store_true")
    try:
        opts = parser.parse_args(list(argv))
    except SystemExit:
        return 2
    try:
        report = devices.discover(opts.timeout)
        registered = devices.entries()
    except ValueError as e:
        print(f"maxim discover: {e}", file=sys.stderr)
        return 2
    except (RobotsConfigError, DeviceConnectRefused) as e:
        return _refused("maxim discover", e)
    nodes = _mesh_node_names()
    if opts.json:
        print(json.dumps(_report_dict(report, registered, nodes), indent=2))
        return 0
    _print_report(report)
    print("Registered entries:" if registered else "Registered entries: none")
    for entry in registered:
        print(f"  {entry.name}  pin={entry.pin if entry.pin.is_pinned else 'UNPINNED'}  {_address(entry)}")
    print(f"Mesh nodes: {', '.join(nodes) if nodes else 'none'}")
    return 0


def _print_report(report: DiscoveryReport) -> None:
    if not report.devices:
        print(f"No robots advertised.{_no_candidates_hint()}")
    else:
        print("Discovered (advertised, unverified):")
    for d in report.devices:
        answering = ", ".join(d.reachable) or "none answering"
        claim = f"claims {d.claimed_id}" + (f" (= entry {d.entry})" if d.entry else "") if d.claimed_id else "no id"
        dup = "  [name shared with another record]" if d.duplicate_name else ""
        print(
            f"  {_shown(d.instance) or '?'}  {answering}  {claim}  robot_name {_shown(d.robot_name) or '-'}  "
            f"version {_shown(d.version) or '-'}{dup}"
        )
    if report.truncated:
        print(f"  dropped over cap: {report.counts()}")


def _report_dict(report: DiscoveryReport, registered: Sequence[Any], nodes: Sequence[str]) -> dict[str, Any]:
    return {
        "advertised_unverified": [
            {
                "instance": _shown(d.instance) or None,
                "host": _shown(d.host) or None,
                "advertised_port": d.advertised_port,
                "addresses": list(d.addresses),
                "reachable": list(d.reachable),
                "claimed_id": d.claimed_id,
                "entry": d.entry,
                "robot_name": _shown(d.robot_name) or None,
                "version": _shown(d.version) or None,
                "model": _shown(d.model) or None,
                "duplicate_name": d.duplicate_name,
            }
            for d in report.devices
        ],
        "dropped_records": report.dropped_records,
        "unresolved_records": report.unresolved_records,
        "dropped_addresses": report.dropped_addresses,
        "unchecked_addresses": report.unchecked_addresses,
        "truncated": report.truncated,
        "entries": [_entry_dict(e) for e in registered],
        "mesh_nodes": list(nodes),
    }


def _mesh_node_names() -> list[str]:
    """The mesh node names ``maxim discover`` lists (``hardware.config.mesh_node_names``, the one mesh.yml reader)."""
    from maxim.hardware.config import mesh_node_names

    return mesh_node_names(why="mesh nodes not listed")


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


def _embody_parser() -> Any:
    import argparse

    from maxim.modes.definitions import EMBODIED_RUN_MODES, OPERATIONAL_MODES

    parser = argparse.ArgumentParser(
        prog="maxim embody", usage="maxim embody <name> [options] (see --help)", add_help=False
    )
    parser.add_argument("name")
    parser.add_argument("--mode", choices=sorted(EMBODIED_RUN_MODES))
    parser.add_argument("--operational-mode", choices=sorted(OPERATIONAL_MODES))
    parser.add_argument("--llm")
    parser.add_argument("--interactive", choices=("true", "false"))
    for flag in ("--unpinned", "--no-media", "--dry-run", "--save-defaults"):
        parser.add_argument(flag, action="store_true")
    return parser


def _pinned_llm() -> tuple[str, str] | None:
    """The session's LLM pin and its label, for the plan block: ``MAXIM_LLM_PROFILE``, else ``maxim config``'s
    ``llm.profile`` (``resolve_setting``, the reader the run's router build projects from). A pin is the model the run
    serves: it outranks the persisted model and a leader, and the GPU-less fallbacks keep it
    (``lane_backends.apply_llm_profile_pin``). The C7a cloud auto-detect, which runs earlier in ``main``, exports its
    own pick, named as such. ``None``: nothing pins one."""
    from maxim.runtime.config_loader import resolve_setting

    value, source = resolve_setting("llm.profile")
    profile = str(value or "").strip()
    if source not in ("env", "config") or not profile:
        return None
    if source == "config":
        return profile, "maxim config llm.profile"
    from maxim.cli_utils import auto_detected_llm_profile

    exported = auto_detected_llm_profile()
    return profile, (exported[1] if exported is not None and exported[0] == profile else "MAXIM_LLM_PROFILE")


def plan_embody(argv: Sequence[str]) -> LaunchPlan | int:
    """``maxim embody``'s plan (#1806 PR 2b-ii, §3a): the checked :class:`LaunchPlan` to launch, or an exit code.

    0 for ``--help`` or a ``--dry-run``; 2 for a usage error or a refused entry, check, mode or save (D13′). The
    launch itself is ``cli.py::_parsed_launch``'s: the plan becomes the run's typed settings there.
    """
    from maxim import devices
    from maxim.exceptions import ConfigurationError

    if any(a in ("-h", "--help") for a in argv):
        print(EMBODY_USAGE)
        return 0
    try:
        opts = _embody_parser().parse_args(list(argv))
    except SystemExit:  # argparse printed its error (no -h: --help is answered above); a usage error is exit 2
        return 2
    interactive = None if opts.interactive is None else opts.interactive == "true"
    if opts.save_defaults and opts.mode is None and opts.llm is None and interactive is None:
        print("maxim embody: --save-defaults saves --mode, --llm or --interactive; give one", file=sys.stderr)
        return 2
    try:
        plan = devices.plan_launch(
            opts.name,
            mode=opts.mode,
            operational_mode=opts.operational_mode,
            llm=opts.llm,
            interactive=interactive,
            unpinned=opts.unpinned,
            no_media=opts.no_media,
            pinned_llm=_pinned_llm(),
        )
        for line in plan.lines():
            print(line)
        for warning in plan.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if opts.save_defaults:  # the launch then selects the entry as saved, which the plan carries (D29)
            saved = devices.save_launch_defaults(
                opts.name, mode=opts.mode, llm=opts.llm, interactive=interactive, expected=plan.device.entry
            )
            plan = dataclasses.replace(plan, device=dataclasses.replace(plan.device, entry=saved))
            print(f"Saved the launch defaults on {opts.name!r}.")
    except (ConfigurationError, DeviceConnectRefused) as e:
        return _refused("maxim embody", e)
    if opts.dry_run:
        print("Dry run: nothing connected, nothing moved.")
        return 0
    return plan
