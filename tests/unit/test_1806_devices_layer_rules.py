"""#1806 §3b (b)-(d), PR 1d-i: no agent-reachable layer can reach maxim.devices, and the library needs no CLI.

Each rule is proven by deletion on a ``tmp_path`` tree, as test_architecture_audit.py does: the spelling is planted in
a banned layer and must be found; the residual rows (computed names, D5-3) must return 0. maxim.devices itself lands
in 1d-ii; these rules hold from the first commit it appears in.
"""

from __future__ import annotations

import pytest

from maxim.utils.audit import DEVICES_ACCESS_MARKER, LAYER_RULES, SCOPES, audit_architecture

BANNING = ("runtime", "tools", "agents", "planning", "memory", "bridges", "hardware", "embodied_runtime")


def _audit(tmp_path, layer: str, body: str, *, path: str = "mod.py"):
    d = tmp_path / layer
    (d / path).parent.mkdir(parents=True, exist_ok=True)
    (d / "__init__.py").write_text("")
    (d / path).write_text(body)
    return [v for v in audit_architecture(src_root=tmp_path) if "devices" in v.rule]


def test_every_agent_reachable_layer_bans_devices() -> None:
    for layer in BANNING:
        assert "devices" in LAYER_RULES[layer]["must_not_import"], layer
    assert "hardware" not in LAYER_RULES["embodied_runtime"]["must_not_import"]


def test_the_library_bans_the_cli_console_and_agent_layers() -> None:
    assert set(LAYER_RULES["devices"]["must_not_import"]) == {
        "runtime",
        "tools",
        "agents",
        "planning",
        "console",
        "cli",
        "cli_parser",
        "cli_utils",
        "cli_device",
        "cli_signals",
    }
    assert "embodied_runtime" not in LAYER_RULES["devices"]["must_not_import"]  # #1808 needs it


def test_every_cli_module_is_banned() -> None:
    """Rules match the first segment exactly, so a new top-level cli* module must join the ban (review 1d-ii A1)."""
    from pathlib import Path

    import maxim

    root = Path(maxim.__file__).parent
    cli_modules = {p.stem for p in root.glob("cli*.py")} | {p.name for p in root.glob("cli*") if p.is_dir()}
    assert cli_modules - {"__pycache__"} <= set(LAYER_RULES["devices"]["must_not_import"])


# the static spellings (b): one violation each, in every banning layer
STATIC = [
    "from maxim.devices import add\n",
    "import maxim.devices._write\n",
    "import maxim.devices as d\n",
    "from maxim import devices\n",
    "from maxim.devices._write import write\n",
]


@pytest.mark.parametrize("layer", BANNING)
@pytest.mark.parametrize("body", STATIC)
def test_static_imports_are_found(tmp_path, layer: str, body: str) -> None:
    assert _audit(tmp_path, layer, body)


# the lazy spellings (d), receiver-agnostic, plus the literal spellings (D5-1) and star imports (D5-2)
LAZY = [
    "import maxim\nmaxim.devices.add('x')\n",
    "import maxim as m\nm.devices.use('x')\n",
    "def f(pkg):\n    return pkg.devices\n",
    "x = __import__('maxim').devices\n",
    "import importlib\nimportlib.import_module('maxim.devices')\n",
    "import importlib\nimportlib.import_module('.devices', 'maxim')\n",
    "__import__('maxim.devices._write')\n",
    "import maxim\ngetattr(maxim, 'devices')\n",
    "import maxim\nvars(maxim)['devices']\n",
    "import sys\nsys.modules['maxim.devices']\n",
    "from maxim import *\n",
]


@pytest.mark.parametrize("body", LAZY)
def test_lazy_and_literal_spellings_are_found(tmp_path, body: str) -> None:
    found = _audit(tmp_path, "runtime", body)
    assert found, body
    for v in found:
        assert v.names and v.scope in SCOPES
        assert v.rule.startswith("runtime must_not_import devices")


def test_a_relative_star_import_of_maxim_is_found(tmp_path) -> None:
    """D5-2: ``from .. import *`` in ``runtime/mod.py`` resolves to ``maxim``, the package that holds devices."""
    found = _audit(tmp_path, "runtime", "from .. import *\n")
    assert [v.names for v in found] == [("*",)]


RESIDUAL = [
    "import maxim\ngetattr(maxim, 'dev' + 'ices')\n",
    "import maxim\nname = ''.join(['dev', 'ices'])\ngetattr(maxim, name)\n",
]


@pytest.mark.parametrize("body", RESIDUAL)
def test_computed_names_are_the_stated_residual(tmp_path, body: str) -> None:
    assert _audit(tmp_path, "runtime", body) == []


def test_an_unbanned_layer_is_not_flagged(tmp_path) -> None:
    assert _audit(tmp_path, "skills", "import maxim\nmaxim.devices.add('x')\n") == []


def test_devices_importing_the_cli_is_found(tmp_path) -> None:
    for body in ("from maxim.cli import main\n", "import maxim.console.server\n", "from maxim import cli_utils\n"):
        d = tmp_path / "devices"
        d.mkdir(exist_ok=True)
        (d / "__init__.py").write_text("")
        (d / "verbs.py").write_text(body)
        assert any(v.layer == "devices" for v in audit_architecture(src_root=tmp_path)), body


def test_a_lazy_finding_carries_its_own_rule_marker(tmp_path) -> None:
    """D5-3: a lazy-access finding is told apart from a static import by its rule marker."""
    (lazy,) = _audit(tmp_path, "runtime", "def f(pkg):\n    return pkg.devices\n")
    assert DEVICES_ACCESS_MARKER in lazy.rule and lazy.names == (".devices",)


def test_the_live_tree_has_no_devices_access() -> None:
    assert [v for v in audit_architecture() if "devices" in v.rule] == []
