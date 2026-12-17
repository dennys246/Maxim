"""#1806 §3b (c), D4-3: ``maxim.devices`` pulls in no CLI or console module, transitively, lazy imports included.

``LAYER_RULES`` checks direct imports; this checks the closure. It runs in a child process (pytest's own
``sys.modules`` is already full). The child imports every submodule of the package via ``pkgutil.walk_packages``,
then CALLS every verb, the write verbs included, against a scratch registry with the network and the registry faked,
because the package imports most of what it uses inside functions (review 1d-ii A1). Then it asserts, by prefix,
that nothing from ``maxim.cli*``, ``maxim.console*`` or ``maxim.peer.cli`` loaded (review 2-i A2: the mesh-name read
goes through ``maxim.peer``).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import maxim

_CHILD = """
import importlib, os, pkgutil, sys, tempfile
home = tempfile.mkdtemp()
os.environ["HOME"] = home
os.environ["MAXIM_DATA_HOME"] = home
with open(os.path.join(home, "robots.yaml"), "w") as f:
    f.write('robots:\\n  rosie:\\n    type: reachy_mini\\n    hardware_id: "0123456789abcdef"\\n'
            '    config: {host: 192.0.2.10}\\n')
import maxim.devices as pkg
names = [m.name for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + ".")]
for name in names:
    importlib.import_module(name)
from maxim.hardware.reachy import probe, identity
import maxim.hardware.registry as registry_module
probe.probe_daemon = lambda target, **kw: probe.ProbeOutcome(target=target, failure="resolve", error="child")
identity.proxy_refusal = lambda address: None
class _Registry:
    def discover_plugins(self): pass
    def register_builtin_types(self): pass
    def pinned_type_refusal(self, *a): return None
    def connect_robot(self, **kw): return object()
registry_module.RobotRegistry = _Registry
PROBE_HOOK
pkg.entries(); pkg.get("rosie"); pkg.check(); pkg.check("rosie"); pkg.open_controller("rosie")
try:
    pkg.resolve("rosie")
except Exception as e:
    print("RESOLVE", type(e).__name__)
try:
    pkg.use("rosie")
except Exception as e:
    print("USE", type(e).__name__)
for verb, call in (("ADD", lambda: pkg.add("newbie", "192.0.2.20")), ("REPIN", lambda: pkg.repin("rosie", confirm=bool))):
    try:
        call()
    except Exception as e:
        print(verb, type(e).__name__)
from maxim.hardware.reachy import discovery
discovery._browse = lambda timeout: discovery._Browse()
print("DISCOVER", len(pkg.discover(1.0).devices))
try:
    pkg.relocate("rosie", confirm=bool)
except Exception as e:
    print("RELOCATE", type(e).__name__)
pkg.rename("rosie", "rosa"); pkg.forget("rosa"); pkg.validate_name("x")
banned = ("maxim.cli", "maxim.console", "maxim.peer.cli")
loaded = sorted(m for m in sys.modules if m.startswith(banned))
print("IMPORTED", len(names))
print("BANNED", ",".join(loaded))
"""


def _run(hook: str = "") -> str:
    src = str(Path(maxim.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))}
    code = _CHILD.replace("PROBE_HOOK", hook)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


def test_devices_imports_no_cli_or_console_module_even_when_called() -> None:
    stdout = _run()
    assert "IMPORTED " in stdout and "IMPORTED 0" not in stdout  # it walked the package's submodules
    assert "RESOLVE DeviceUnreachable" in stdout  # resolve ran to its (faked) network outcome
    assert "USE DeviceUnreachable" in stdout  # so did use, through the same resolve
    assert "ADD DeviceUnreachable" in stdout and "REPIN DeviceUnreachable" in stdout  # PR 2-ii's identity reads
    assert "DISCOVER 0" in stdout and "RELOCATE DeviceUnreachable" in stdout  # PR 3: browse faked, nothing found
    assert stdout.rstrip().endswith("BANNED"), stdout


def test_the_closure_check_sees_a_lazy_cli_import() -> None:
    """The probe (review A1): a CLI import reached only when a verb runs is reported, so the empty result is real."""
    hook = (
        "import maxim.devices._read as _r\n"
        "_orig = _r.check\n"
        "def _check(name=None):\n"
        "    import maxim.cli_device\n"
        "    return _orig(name)\n"
        "pkg.check = _check\n"
    )
    assert "BANNED maxim.cli_device" in _run(hook)
