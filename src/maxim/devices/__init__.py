"""``maxim.devices``: the device registry as a library (#1806, approach note §3b). ⚠️ Experimental.

Every ``maxim device`` CLI verb is a function here first; the CLI (``maxim/cli_device.py``) is a thin shell.

Read verbs, which change nothing:

- :func:`entries` / :func:`get`: the robots.yaml entries as read-only :class:`~maxim.hardware.devices_types.DeviceEntry`
  copies; ``get`` matches a name exactly (no primary fallback).
- :func:`resolve`: find and verify an entry over REST (§4.2: ``host:``/``hostname:``, then the identity's last
  verified address), returning a :class:`~maxim.hardware.devices_types.ResolvedDevice`. Strict: an unpinned entry
  needs ``unpinned=True``.
- :func:`check`: the layered REST/TCP diagnosis, as a ``maxim.diagnose()`` ``DiagnosticReport``; never actuates.

The session verb :func:`open_controller` opens a live controller through ``RobotRegistry`` and the entry's pin; it
has daemon side effects.

The write verbs (``add``, ``rename``, ``forget``, ``repin``, ``use``) arrive in PR 2. The architecture audit keeps
this package out of the agent-reachable layers and keeps the CLI and console out of it (``utils/audit.py``
``LAYER_RULES``; ``tests/unit/test_1806_devices_import_closure.py``).
"""

from __future__ import annotations

from maxim.devices._read import check, entries, get, open_controller, resolve

__all__ = ["check", "entries", "get", "open_controller", "resolve"]
