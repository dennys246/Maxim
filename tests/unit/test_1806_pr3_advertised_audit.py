"""#1806 PR 3 (owner D37): who may reveal advertised text, and who may import discovery at all.

``utils/audit.py::advertised_reveal_violations`` is M106's discovery half, beside the ``Advertised`` type: the one
reader, ``reveal_advertised_text``, is allowed only in ``cli_device.py`` and ``hardware/reachy/discovery.py`` (and the
rule itself). ``discovery_importer_violations`` is the second layer: an exact importer allowlist for the discovery
module and ``maxim.devices``, and ``cli_device``'s pinned entry points. Each rule has planted proofs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import maxim
from maxim.utils.audit import (
    ADVERTISED_REVEAL_ALLOWED,
    CLI_DEVICE_SURFACE,
    DISCOVERY_IMPORTERS,
    advertised_reveal_violations,
    discovery_importer_violations,
)

SRC = Path(maxim.__file__).resolve().parent
REPO = SRC.parents[1]


def test_the_tree_is_clean() -> None:
    assert advertised_reveal_violations() == []
    assert discovery_importer_violations() == []
    scripts = REPO / "scripts"
    if scripts.is_dir():
        assert advertised_reveal_violations(scripts, allowed=frozenset()) == []
        assert discovery_importer_violations(scripts) == []
    assert ADVERTISED_REVEAL_ALLOWED == {"cli_device.py", "hardware/reachy/discovery.py", "utils/audit.py"}
    assert DISCOVERY_IMPORTERS == {"devices/__init__.py", "devices/_read.py", "devices/_write.py", "cli_device.py"}
    assert CLI_DEVICE_SURFACE == {
        "run_device_subcommand",
        "run_connect_subcommand",
        "run_discover_subcommand",
        "plan_embody",
    }


def test_a_grep_for_the_reader_finds_only_the_allowed_files() -> None:
    """The name is unique in the repo, so the rule is finite (§3d): a plain grep agrees with the AST rule."""
    files = {
        f.relative_to(SRC).as_posix()
        for f in SRC.rglob("*.py")
        if "reveal_advertised_text" in f.read_text(encoding="utf-8")
    }
    scripts = REPO / "scripts"
    stray = [f for f in scripts.rglob("*.py") if "reveal_advertised_text" in f.read_text(encoding="utf-8")]
    assert stray == []
    assert files == ADVERTISED_REVEAL_ALLOWED


REVEALS = [
    "def leak(adv):\n    return adv.reveal_advertised_text()\n",
    "def leak(adv):\n    return getattr(adv, 'reveal_advertised_text')()\n",
    "import operator\nleak = operator.methodcaller('reveal_advertised_text')\n",
    "def leak(adv):\n    return adv._Advertised__text\n",
    "def leak(adv):\n    return getattr(adv, '_Advertised__TEXT')\n",
    "from maxim.hardware.reachy.discovery import _Advertised__TEXT\n",
    "from maxim.hardware.reachy.discovery import Advertised\nreader = Advertised.reveal_advertised_text\n",
    "class Advertised:\n    def peek(self):\n        return self.__text\n",
]


@pytest.mark.parametrize("source", REVEALS)
def test_every_reveal_spelling_is_caught(tmp_path: Path, source: str) -> None:
    for where in ("tools/reachy_tool.py", "runtime/prompt_bits.py", "cli_other.py"):
        path = tmp_path / where
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    hits = {v.file for v in advertised_reveal_violations(tmp_path)}
    assert hits == {"tools/reachy_tool.py", "runtime/prompt_bits.py", "cli_other.py"}


def test_docstrings_and_allowed_files_are_not_reveals(tmp_path: Path) -> None:
    (tmp_path / "doc.py").write_text('"""Mentions reveal_advertised_text in prose."""\n')
    (tmp_path / "cli_device.py").write_text("def show(adv):\n    return adv.reveal_advertised_text()\n")
    assert advertised_reveal_violations(tmp_path) == []


IMPORTS = [
    "from maxim.hardware.reachy.discovery import DiscoveryReport\n",
    "from maxim.hardware.reachy import discovery\n",
    "import maxim.hardware.reachy.discovery as d\n",
    "from maxim import devices\n",
    "from maxim.devices import discover\n",
    "import maxim.devices._read\n",
    "import maxim\nreport = maxim.devices.discover()\n",
    "import importlib\nm = importlib.import_module('maxim.devices')\n",
    "import maxim.hardware.reachy as r\nd = r.discovery\n",
    "from maxim import *\n",
    "from maxim.cli_device import _verified_rows\n",
    "import maxim.cli_device as cd\n",
    "from maxim import cli_device\n",
]


@pytest.mark.parametrize("source", IMPORTS)
def test_every_import_spelling_is_caught(tmp_path: Path, source: str) -> None:
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "robot.py").write_text(source)
    assert {v.file for v in discovery_importer_violations(tmp_path)} == {"tools/robot.py"}


def test_a_relative_import_is_resolved(tmp_path: Path) -> None:
    (tmp_path / "hardware" / "reachy").mkdir(parents=True)
    (tmp_path / "hardware" / "reachy" / "controller.py").write_text("from .discovery import Advertised\n")
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "x.py").write_text("from ..devices import relocate\n")
    assert {v.file for v in discovery_importer_violations(tmp_path)} == {
        "hardware/reachy/controller.py",
        "runtime/x.py",
    }


def test_the_allowlisted_importers_and_cli_entry_points_pass(tmp_path: Path) -> None:
    (tmp_path / "devices").mkdir()
    (tmp_path / "devices" / "_read.py").write_text("from maxim.hardware.reachy import discovery\n")
    (tmp_path / "cli.py").write_text("from maxim.cli_device import run_discover_subcommand, plan_embody\n")
    (tmp_path / "__init__.py").write_text("_LAZY = {'devices': 'maxim.devices'}\n")
    assert discovery_importer_violations(tmp_path) == []
