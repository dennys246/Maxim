"""``maxim.devices``: the device registry as a library (#1806, approach note §3b). ⚠️ Experimental.

Every ``maxim device`` CLI verb is a function here first; the CLI (``maxim/cli_device.py``) is a thin shell.

Read verbs, which change nothing:

- :func:`entries` / :func:`get`: the robots.yaml entries as read-only :class:`~maxim.hardware.devices_types.DeviceEntry`
  copies; ``get`` matches a name exactly (no primary fallback).
- :func:`resolve`: find and verify an entry over REST (§4.2: ``host:``/``hostname:``, then the identity's last
  verified address), returning a :class:`~maxim.hardware.devices_types.ResolvedDevice`. Strict: an unpinned entry
  needs ``unpinned=True``.
- :func:`check`: the layered REST/TCP diagnosis, as a ``maxim.diagnose()`` ``DiagnosticReport``; never actuates.
- :func:`bare_run_entry`: which entry a run with no robot named would select here, or why it would be refused.
- :func:`discover` (PR 3): a bounded mDNS browse for Reachy Mini daemons, as a
  :class:`~maxim.hardware.reachy.discovery.DiscoveryReport`. Advertised, never verified: names and TXT values are
  :class:`~maxim.hardware.reachy.discovery.Advertised` and print as ``<advertised>``.

The launch planner :func:`plan_launch` (PR 2b-ii) resolves an entry, runs the REST/TCP preflight and returns the
:class:`~maxim.hardware.devices_types.LaunchPlan` ``maxim embody`` prints and launches; it changes nothing.

The session verb :func:`open_controller` opens a live controller through ``RobotRegistry`` and the entry's pin; it
has daemon side effects.

Write verbs (PR 2-i), each one call to the only robots.yaml writer (``hardware/config.py::write_robots_config``):

- :func:`rename` / :func:`forget`: an entry's name, or the entry; ``forget`` on the primary clears the marker.
- :func:`use`: what ``maxim connect`` does, ``resolve`` then make the entry the only primary (REST-verified; no
  cache write, owner D25).
- :func:`add` / :func:`repin` (PR 2-ii): save the identity a daemon reports over REST at the address being written,
  through a pinned connect's refusals; an id another entry pins is refused. ``repin`` needs a ``confirm=``
  callback, which receives the :class:`~maxim.hardware.devices_types.RepinContext` the CLI prints.
- :func:`relocate` (PR 3): find where a pinned robot moved over mDNS and save its new ``host:``; only an address
  whose daemon reports the pin over REST qualifies (D32), and ``confirm=`` receives the
  :class:`~maxim.hardware.reachy.discovery.RelocateContext`.
- :func:`save_launch_defaults` (PR 2b-ii): ``maxim embody --save-defaults``, an entry's ``launch:`` mode, LLM and
  interactive setting (never the operational mode, D8).

The architecture audit keeps
this package out of the agent-reachable layers and keeps the CLI and console out of it (``utils/audit.py``
``LAYER_RULES``; ``tests/unit/test_1806_devices_import_closure.py``).
"""

from __future__ import annotations

from maxim.devices._read import (
    bare_run_entry,
    check,
    discover,
    entries,
    get,
    open_controller,
    plan_launch,
    resolve,
)
from maxim.devices._write import add, forget, relocate, rename, repin, save_launch_defaults, use, validate_name
from maxim.hardware.devices_types import LaunchPlan, RepinContext
from maxim.hardware.reachy.discovery import Advertised, DiscoveredDevice, DiscoveryReport, RelocateContext

__all__ = [
    "Advertised",
    "DiscoveredDevice",
    "DiscoveryReport",
    "LaunchPlan",
    "RelocateContext",
    "RepinContext",
    "add",
    "bare_run_entry",
    "check",
    "discover",
    "entries",
    "forget",
    "get",
    "open_controller",
    "plan_launch",
    "relocate",
    "rename",
    "repin",
    "resolve",
    "save_launch_defaults",
    "use",
    "validate_name",
]
