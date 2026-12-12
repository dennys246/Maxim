#!/usr/bin/env python3
"""Ratchet lint: no NEW orphan modules ship in the wheel.

CLAUDE.md's dead-code lesson: "15 dead modules (~8,500 LOC) shipping in the wheel", found
once by a manual grep, with "no automated test enforces". This is that enforcement — as a
ratchet, not a purge: it lists every `src/maxim/**` module that nothing in the repo
references, grandfathers the current set, and fails only when a NEW orphan appears. Removing
a module from the grandfather list (by wiring or deleting it) is the ratchet-down.

Deliberately NOT a bulk-delete: the repo is intimately wired and CLAUDE.md prefers
dormancy over whim-deletion (secondary-breakage history), so the grandfathered set is
tracked here for triage, not auto-removed.

**Keyed on dotted module paths** (#1856, design: ``docs/plans/orphan_lint_dotted_paths_approach.md``). A candidate is
``src/maxim/a/b.py`` -> ``maxim.a.b``. It counts as referenced when:

- an import names it in full, across ``src/``, ``tests/`` and ``scripts/``: ``import maxim.a.b``, or
  ``from maxim.a import b`` (``from P import n`` names both ``P`` and ``P.n``), or a relative import under ``src/``
  resolved against the importing file's package. Imports are never split into parts (the old part split let any
  ``from maxim.interactive.prompts import x`` keep every module named ``interactive`` alive);
- or, permissively (the safe direction is to under-report), its dotted name or its path ``maxim/a/b.py`` occurs as a
  WHOLE TOKEN in the text of any other scanned file or ``pyproject.toml`` (console_scripts). ``/`` may precede a token
  and ``.`` or ``:`` may follow it, so ``src/maxim/a/b.py``, ``maxim.a.b.Class`` and ``maxim.cli:main`` all match;
  ``maxim.a.bc`` does not match ``maxim.a.b`` (the old substring match let ``rate_limiter`` revive ``rate_limit``).
  The bare stem never counts.

**Named blind spots.** A computed import name cuts both ways. A module mentioned nowhere but loaded through a computed
string is missed (fail-open, the safe direction). A bare-name table plus an f-string (``advisor/__init__.py`` loads
``f"maxim.advisor.{name}"``) would FLAG a live module once its other importers go (fail-closed): add it to
``_DYNAMIC_ALLOW`` with that reason. Not scanned, as before: workflow ``python -m`` lines, shell scripts, YAML/JSON
under ``src/maxim``, and packages with only an ``__init__.py``. The lookbehind refuses any preceding word character,
so a mention right after a literal ``\\n`` escape in a string is not a token (fail-closed; such modules are imported
elsewhere today). A module that imports its own dotted name stays live (imports are not own-file excluded; rare).

**The allow-lists, checked by ``check()`` itself:**

- ``_DYNAMIC_ALLOW`` (reached dynamically): every key must be an existing module. No still-unreferenced rule: a
  dynamic module may be mentioned in text (``maxim.__main__`` is).
- ``_DORMANT`` (kept under the dormancy policy): every key must be an existing module whose docstring carries
  ``Dormant since YYYY-MM-DD: <reason>``, and must STILL be an orphan. A revived entry fails (a healed
  ``_GRANDFATHERED`` entry is only a note): remove it from ``_DORMANT`` and drop its marker, or reword the mention.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_SRC = _REPO / "src"
_CANDIDATE_ROOT = _SRC / "maxim"
_REFERENCE_ROOTS = [_REPO / "src", _REPO / "tests", _REPO / "scripts"]

# Modules reached dynamically (entry points, lazy importlib by a computed string). Each key must exist.
_DYNAMIC_ALLOW: dict[str, str] = {
    "maxim.__main__": "`python -m maxim` entry point",
}

# Orphans kept under CLAUDE.md's dormancy policy (#1856, owner decisions 2026-12-05). Each key must exist, carry a
# `Dormant since` docstring line, and still be an orphan.
_DORMANT: dict[str, str] = {
    "maxim.memory.spatial": "SpatialContext, a type-only POG-0d placeholder never wired (D45); owner 2026-12-05",
    "maxim.runtime.rate_limit": "KeyedRateLimiter, dormant since 2026-07-14 with a named resurrection trigger",
}

# Grandfathered orphans as of this lint's introduction (2026-09-10): NONE. Ratchet-DOWN only: never ADD to this set
# to make a new orphan pass — wire it, delete it, mark it dormant (`_DORMANT`), or (if reached purely dynamically) add
# it to `_DYNAMIC_ALLOW` with a reason.
_GRANDFATHERED: set[str] = set()

_DORMANT_MARKER = re.compile(r"^Dormant since \d{4}-\d{2}-\d{2}(?: \([^)\n]+\))?: \S", re.MULTILINE)


def _dotted(path: Path) -> str:
    """``src/maxim/a/b.py`` -> ``maxim.a.b``; a package ``__init__.py`` -> the package."""
    parts = list(path.relative_to(_SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _relpath(name: str) -> str:
    """The path token of a dotted name, derived from the name (never a ``Path``, so a test's ``tmp_path`` candidate
    works): ``maxim.a.b`` -> ``maxim/a/b.py``."""
    return name.replace(".", "/") + ".py"


def _candidate_modules() -> dict[str, Path]:
    return {_dotted(p): p for p in sorted(_CANDIDATE_ROOT.rglob("*.py")) if p.name != "__init__.py"}


def _package_of(path: Path) -> str | None:
    """The package a relative import in ``path`` resolves against: its path parts (``__init__`` included) minus the
    last. ``None`` outside ``src/`` (only ``src/maxim`` modules are candidates)."""
    try:
        parts = list(path.relative_to(_SRC).with_suffix("").parts)
    except ValueError:
        return None
    return ".".join(parts[:-1])


def _imports(tree: ast.AST, package: str | None) -> set[str]:
    """Every full dotted name the file's import statements name."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if package is None:
                    continue
                base_parts = package.split(".") if package else []
                if node.level > 1:
                    base_parts = base_parts[: max(0, len(base_parts) - (node.level - 1))]
                base = ".".join(base_parts + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            if base:
                names.add(base)
            names.update(f"{base}.{a.name}" if base else a.name for a in node.names)
    return names


def _collect_references() -> tuple[set[str], list[tuple[Path, str]]]:
    """Return (imported dotted names, [(path, text)] of every reference file, pyproject included)."""
    imported: set[str] = set()
    texts: list[tuple[Path, str]] = []
    for root in _REFERENCE_ROOTS:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.py")):
            if p.resolve() == Path(__file__).resolve():
                continue  # this lint's own text (its allow-list keys) is not a reference
            text = p.read_text(encoding="utf-8", errors="ignore")
            texts.append((p, text))
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            imported |= _imports(tree, _package_of(p))
    pyproject = _REPO / "pyproject.toml"
    texts.append((pyproject, pyproject.read_text(encoding="utf-8")))
    return imported, texts


_DOTTED_TOKEN = re.compile(r"(?<![\w.])maxim(?:\.\w+)*")
_PATH_TOKEN = re.compile(r"(?<![\w.])maxim(?:/\w+)+\.py(?![\w])")


def _mentions(texts: list[tuple[Path, str]]) -> dict[str, set[Path]]:
    """Every whole-token mention, tokenised once per file: each dotted token and each of its ``.``-prefixes
    (``maxim.a.b.Class`` mentions ``maxim.a.b``; a prefix ends at a ``.``, which a token may be followed by), and each
    path token ``maxim/a/b.py``, mapped to the files that mention it."""
    found: dict[str, set[Path]] = {}
    for path, text in texts:
        own = path.resolve()
        for m in _DOTTED_TOKEN.finditer(text):
            parts = m.group(0).split(".")
            for i in range(2, len(parts) + 1):
                found.setdefault(".".join(parts[:i]), set()).add(own)
        for m in _PATH_TOKEN.finditer(text):
            found.setdefault(m.group(0), set()).add(own)
    return found


def _referenced_in_text(name: str, path: Path, mentions: dict[str, set[Path]]) -> bool:
    own = path.resolve()
    return any(mentions.get(token, set()) - {own} for token in (name, _relpath(name)))


def _all_orphans(mods: dict[str, Path] | None = None) -> list[str]:
    """Every unreferenced candidate, BEFORE any allow-list skip (so ``_DORMANT``'s still-an-orphan rule can read it)."""
    mods = _candidate_modules() if mods is None else mods
    imported, texts = _collect_references()
    mentions = _mentions(texts)
    return sorted(
        name for name, path in mods.items() if name not in imported and not _referenced_in_text(name, path, mentions)
    )


def _judged(all_orphans: list[str] | set[str]) -> set[str]:
    """The orphans the ratchet judges: every unreferenced module not allow-listed."""
    return {o for o in all_orphans if o not in _DYNAMIC_ALLOW and o not in _DORMANT}


def _orphans() -> list[str]:
    return sorted(_judged(_all_orphans()))


def _allow_list_findings(mods: dict[str, Path], all_orphans: set[str]) -> list[str]:
    findings: list[str] = []
    for name in sorted(_DYNAMIC_ALLOW):
        if name not in mods:
            findings.append(f"_DYNAMIC_ALLOW: {name} is not a module (stale entry: remove it)")
    for name in sorted(_DORMANT):
        path = mods.get(name)
        if path is None:
            findings.append(f"_DORMANT: {name} is not a module (stale entry: remove it)")
            continue
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8", errors="ignore"))) or ""
        if not _DORMANT_MARKER.search(doc):
            findings.append(
                f"_DORMANT: {name}'s docstring has no line 'Dormant since YYYY-MM-DD: <reason>' "
                "(or 'Dormant since YYYY-MM-DD (#NNN): <reason>')"
            )
        if name not in all_orphans:
            findings.append(
                f"_DORMANT: {name} is referenced again: remove it from _DORMANT and drop its marker, "
                "or reword the mention"
            )
    return findings


def check() -> int:
    mods = _candidate_modules()
    all_orphans = set(_all_orphans(mods))
    orphans = _judged(all_orphans)
    new = sorted(orphans - _GRANDFATHERED)
    healed = sorted(_GRANDFATHERED - orphans)
    allow = _allow_list_findings(mods, all_orphans)

    print(
        f"orphan-module ratchet: {len(orphans)} orphan(s); {len(_GRANDFATHERED)} grandfathered; "
        f"{len(_DORMANT)} dormant; {len(_DYNAMIC_ALLOW)} dynamic"
    )
    for o in sorted(orphans):
        print(f"  [{'NEW' if o in new else 'grandfathered'}] {o}")
    for o in sorted(_DORMANT):
        print(f"  [dormant] {o}: {_DORMANT[o]}")

    if healed:
        print("\nNote: these are no longer orphaned — remove from _GRANDFATHERED to ratchet down: " + ", ".join(healed))

    if new or allow:
        print("\norphan-module ratchet: FAIL")
        if new:
            print("  New orphan module(s) with no reference anywhere (import, text, or pyproject): " + ", ".join(new))
            print(
                "  Wire it in, delete it, mark it dormant (_DORMANT), or (if reached dynamically) add to _DYNAMIC_ALLOW."
            )
        for f in allow:
            print(f"  {f}")
        return 1
    print("orphan-module ratchet: clean")
    return 0


if __name__ == "__main__":
    sys.exit(check())
