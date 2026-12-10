"""Tests for the orphan-module ratchet (scripts/lint_orphan_modules.py).

The guard's whole value is that it FIRES on a new unreferenced module and does NOT false-flag a live one. These pin:
clean-on-main, the allow-lists' own checks, and #1856's three blind spots, each as a positive control on a small fake
repo in ``tmp_path`` (the lint reads its roots from module globals, monkeypatched here).

Note: this file is itself scanned by the real-repo test. So no real module's dotted name or allow-list key appears
here as a literal (it would mark the module live and silently disarm its entry), and the fake package's names are
built at runtime from ``_ROOT`` rather than written as ``maxim.<x>`` tokens.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
_SPEC = importlib.util.spec_from_file_location("lint_orphan_modules", _REPO / "scripts" / "lint_orphan_modules.py")
assert _SPEC and _SPEC.loader
_LINT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_LINT)

_ROOT = "max" + "im"  # the package name, never a whole `maxim.<x>` token in this file


def _fake_repo(monkeypatch: pytest.MonkeyPatch, tmp: Path, files: dict[str, str], *, dormant=None, dynamic=None):
    """A repo with ``files`` (paths relative to the repo root; ``{R}`` is replaced by the package name) and empty
    allow-lists unless given."""
    for rel, text in files.items():
        p = tmp / rel.replace("{R}", _ROOT)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text.replace("{R}", _ROOT))
    for d in ("src/{R}", "tests", "scripts"):
        (tmp / d.replace("{R}", _ROOT)).mkdir(parents=True, exist_ok=True)
    (tmp / f"src/{_ROOT}/__init__.py").touch()
    (tmp / "pyproject.toml").touch()
    monkeypatch.setattr(_LINT, "_REPO", tmp)
    monkeypatch.setattr(_LINT, "_SRC", tmp / "src")
    monkeypatch.setattr(_LINT, "_CANDIDATE_ROOT", tmp / "src" / _ROOT)
    monkeypatch.setattr(_LINT, "_REFERENCE_ROOTS", [tmp / "src", tmp / "tests", tmp / "scripts"])
    monkeypatch.setattr(_LINT, "_DORMANT", dict(dormant or {}))
    monkeypatch.setattr(_LINT, "_DYNAMIC_ALLOW", dict(dynamic or {}))


def _n(dotted_tail: str) -> str:
    return f"{_ROOT}.{dotted_tail}"


# ── the real repo ────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def real_scan():
    """One scan of the real repo (tens of seconds), shared by the tests that read its result."""
    mods = _LINT._candidate_modules()
    return mods, set(_LINT._all_orphans(mods))


def test_clean_on_main_zero_orphans(real_scan):
    assert _LINT._judged(real_scan[1]) == set()


def test_check_passes_on_main():
    assert _LINT.check() == 0


def test_grandfather_set_is_empty():
    # The honest baseline: every module is referenced, dormant (_DORMANT) or dynamic (_DYNAMIC_ALLOW).
    assert _LINT._GRANDFATHERED == set()


def test_main_entrypoint_is_dynamic():
    assert _n("__main__") in _LINT._DYNAMIC_ALLOW


# ── #1856's blind spots, each a positive control ────────────────────────────────────────────────────────


def test_shared_stem_does_not_hide_a_second_module(monkeypatch, tmp_path):
    """B1: two modules named ``util``; only the one that sorts LAST is imported. Stem keying kept the last file per
    stem, so it checked only the imported one and missed the orphan."""
    _fake_repo(
        monkeypatch,
        tmp_path,
        {
            "src/{R}/a/util.py": "x = 1\n",
            "src/{R}/b/util.py": "x = 1\n",
            "tests/test_b.py": "from {R}.b import util\n",
        },
    )
    assert _LINT._orphans() == [_n("a.util")]
    assert _LINT.check() == 1


def test_a_package_part_does_not_revive_a_module_of_that_name(monkeypatch, tmp_path):
    """B2: ``{R}.interactive.prompts`` is imported; ``{R}.sim.interactive`` is not, and stays an orphan."""
    _fake_repo(
        monkeypatch,
        tmp_path,
        {
            "src/{R}/interactive/__init__.py": "",
            "src/{R}/interactive/prompts.py": "x = 1\n",
            "src/{R}/sim/interactive.py": "x = 1\n",
            "tests/test_p.py": "from {R}.interactive.prompts import x\n",
        },
    )
    assert _LINT._orphans() == [_n("sim.interactive")]


def test_a_longer_name_does_not_revive_its_prefix(monkeypatch, tmp_path):
    """B3: ``rate_limiter`` is mentioned everywhere; ``rate_limit`` is not, and stays an orphan."""
    _fake_repo(
        monkeypatch,
        tmp_path,
        {
            "src/{R}/rt/rate_limit.py": "x = 1\n",
            "src/{R}/rt/rate_limiter.py": "x = 1\n",
            "tests/test_r.py": "from {R}.rt.rate_limiter import x\n# see {R}.rt.rate_limiter and {R}/rt/rate_limiter.py\n",
        },
    )
    assert _LINT._orphans() == [_n("rt.rate_limit")]


@pytest.mark.parametrize(
    "mention",
    [
        "s = '{R}.rt.mod'",  # an importlib / _LAZY string
        "patch('{R}.rt.mod.Thing')",  # a dotted attribute after the module
        "# see src/{R}/rt/mod.py",  # a path token, '/' before it
        "ep = '{R}.rt.mod:main'",  # an entry point
    ],
)
def test_whole_token_text_mentions_count(monkeypatch, tmp_path, mention):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/mod.py": "x = 1\n", "scripts/s.py": mention + "\n"})
    assert _LINT._orphans() == []


@pytest.mark.parametrize(
    "mention",
    [
        "s = 'py{R}.rt.mod'",  # a word character before the dotted token
        "s = 'src.{R}.rt.mod'",  # a '.' before it
        "# see x{R}/rt/mod.py",  # a word character before the path token
        "# see {R}/rt/mod.pyc",  # a word character after it
    ],
)
def test_text_that_only_contains_the_name_does_not_count(monkeypatch, tmp_path, mention):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/mod.py": "x = 1\n", "scripts/s.py": mention + "\n"})
    assert _LINT._orphans() == [_n("rt.mod")]


def test_a_bare_stem_mention_does_not_count(monkeypatch, tmp_path):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/mod.py": "x = 1\n", "scripts/s.py": "mod = 'mod'\n"})
    assert _LINT._orphans() == [_n("rt.mod")]


def test_a_modules_own_text_does_not_revive_it(monkeypatch, tmp_path):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/mod.py": "'''{R}.rt.mod, at {R}/rt/mod.py'''\n"})
    assert _LINT._orphans() == [_n("rt.mod")]


def test_relative_imports_resolve_in_a_module_and_in_a_package_init(monkeypatch, tmp_path):
    _fake_repo(
        monkeypatch,
        tmp_path,
        {
            "src/{R}/pkg/__init__.py": "from .inner import x\nfrom . import sibling\n",
            "src/{R}/pkg/inner.py": "x = 1\n",
            "src/{R}/pkg/sibling.py": "from ..other import y\n",
            "src/{R}/other.py": "y = 1\n",
            "src/{R}/pkg/lonely.py": "z = 1\n",
        },
    )
    assert _LINT._orphans() == [_n("pkg.lonely")]


def test_a_relative_import_above_the_top_package_names_nothing_real(monkeypatch, tmp_path):
    """``from .... import foo`` in ``{R}/a/x.py`` climbs past the top package: it must not count as importing
    ``{R}.foo`` (unclamped slicing kept the parts and revived it)."""
    _fake_repo(
        monkeypatch,
        tmp_path,
        {
            "src/{R}/a/__init__.py": "from . import x\n",
            "src/{R}/a/x.py": "from .... import foo\n",
            "src/{R}/foo.py": "",
        },
    )
    assert _LINT._orphans() == [_n("foo")]


def test_pyproject_counts(monkeypatch, tmp_path):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/cli_entry.py": "x = 1\n"})
    (tmp_path / "pyproject.toml").write_text(f'[project.scripts]\nm = "{_n("rt.cli_entry")}:main"\n')
    assert _LINT._orphans() == []


# ── the allow-lists ──────────────────────────────────────────────────────────────────────────────────────

_MARKED = "'''A thing.\n\nDormant since 2026-12-05: nothing uses it yet.\n'''\n"


def test_a_dormant_orphan_passes(monkeypatch, tmp_path):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/old.py": _MARKED}, dormant={_n("rt.old"): "kept"})
    assert _LINT._orphans() == []
    assert _LINT.check() == 0


def test_a_dormant_entry_needs_the_marker(monkeypatch, tmp_path, capsys):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/old.py": "'''A thing.'''\n"}, dormant={_n("rt.old"): "kept"})
    assert _LINT.check() == 1
    assert "Dormant since" in capsys.readouterr().out


def test_a_revived_dormant_entry_fails(monkeypatch, tmp_path, capsys):
    _fake_repo(
        monkeypatch,
        tmp_path,
        {"src/{R}/rt/old.py": _MARKED, "tests/test_o.py": "from {R}.rt import old\n"},
        dormant={_n("rt.old"): "kept"},
    )
    assert _LINT.check() == 1
    assert "referenced again" in capsys.readouterr().out


def test_a_stale_dormant_entry_fails(monkeypatch, tmp_path, capsys):
    _fake_repo(monkeypatch, tmp_path, {}, dormant={_n("rt.gone"): "kept"})
    assert _LINT.check() == 1
    assert "is not a module" in capsys.readouterr().out


def test_dynamic_allow_suppresses_a_would_be_orphan(monkeypatch, tmp_path):
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/dyn.py": "x = 1\n"}, dynamic={_n("rt.dyn"): "importlib"})
    assert _LINT._orphans() == []
    assert _LINT.check() == 0


def test_a_dynamic_entry_may_be_mentioned(monkeypatch, tmp_path):
    """No still-unreferenced rule for _DYNAMIC_ALLOW: a dynamic module may be named in text."""
    _fake_repo(
        monkeypatch,
        tmp_path,
        {"src/{R}/rt/dyn.py": "x = 1\n", "tests/test_d.py": "SKIP = {'{R}.rt.dyn'}\n"},
        dynamic={_n("rt.dyn"): "importlib"},
    )
    assert _LINT.check() == 0


def test_a_healed_grandfathered_entry_is_only_a_note(monkeypatch, tmp_path, capsys):
    _fake_repo(monkeypatch, tmp_path, {})
    monkeypatch.setattr(_LINT, "_GRANDFATHERED", {_n("rt.healed")})
    assert _LINT.check() == 0
    assert "no longer orphaned" in capsys.readouterr().out


def test_a_parenthetical_dormant_marker_passes(monkeypatch, tmp_path):
    marked = "'''A thing.\n\nDormant since 2026-12-05 (#1): nothing uses it yet.\n'''\n"
    _fake_repo(monkeypatch, tmp_path, {"src/{R}/rt/old.py": marked}, dormant={_n("rt.old"): "kept"})
    assert _LINT.check() == 0


def test_a_stale_dynamic_entry_fails(monkeypatch, tmp_path, capsys):
    _fake_repo(monkeypatch, tmp_path, {}, dynamic={_n("rt.gone"): "importlib"})
    assert _LINT.check() == 1
    assert "is not a module" in capsys.readouterr().out


def test_the_real_dormant_entries_are_marked_and_still_orphans(real_scan):
    """Each real _DORMANT entry passes its own checks (the keys come from the lint, never a literal here)."""
    assert _LINT._allow_list_findings(*real_scan) == []
