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

The session verb :func:`open_controller` opens a live controller through ``RobotRegistry`` and the entry's pin; it
has daemon side effects.

Write verbs (PR 2-i), each one call to the only robots.yaml writer (``hardware/config.py::write_robots_config``):

- :func:`rename` / :func:`forget`: an entry's name, or the entry; ``forget`` on the primary clears the marker.
- :func:`use`: what ``maxim connect`` does, ``resolve`` then make the entry the only primary (REST-verified; no
  cache write, owner D25).

``add`` and ``repin`` arrive in PR 2-ii. The architecture audit keeps
this package out of the agent-reachable layers and keeps the CLI and console out of it (``utils/audit.py``
``LAYER_RULES``; ``tests/unit/test_1806_devices_import_closure.py``).
"""

from __future__ import annotations

from maxim.devices._read import bare_run_entry, check, entries, get, open_controller, resolve
from maxim.devices._write import forget, rename, use, validate_name

__all__ = [
    "bare_run_entry",
    "check",
    "entries",
    "forget",
    "get",
    "open_controller",
    "rename",
    "resolve",
    "use",
    "validate_name",
]
