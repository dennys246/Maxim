# Approach note: key the orphan-module lint on dotted paths (#1856)

Status: v3, 2026-12-05, design pass COMPLETE. Round 1 (an independent probe reproduced the orphan set exactly; no
DO-NOT-BUILD; one fail-closed and one fail-open SHOULD-FIX, four NITs) and round 2 (delta: one SHOULD-FIX, two NITs,
all fail-closed in covered classes; no further round owed) are folded below. Owner decisions taken 2026-12-05 (§4). Owner decision (2026-12-01, on #1856): key
`scripts/lint_orphan_modules.py` on dotted module paths, resolving relative imports, which closes both blind spots.
Any newly found dead module goes to the owner before deletion (dormancy over deletion).

## 1. The defect, measured on `origin/main` (bafb8e46)

- **B1, stem keying.** `_candidate_modules` keys `src/maxim/**` modules by `p.stem`. Shared stems overwrite each
  other, so only one module per shared stem is ever checked.
- **B2, part matching.** `_collect_references` splits every import into dotted parts and adds each, so
  `from maxim.interactive.prompts import x` marks every module named `interactive` as imported. That is how
  `simulation/interactive.py` stayed unflagged from e1869d47 until #1840 PR 4 deleted it.
- **B3, substring text matching (new, found by the probe).** The text fallback is `re.findall(re.escape(name), blob)`
  with no boundary, so a name that prefixes another is "referenced" by it: `maxim.runtime.rate_limit` matches every
  `maxim.runtime.rate_limiter`.

A scratch probe with dotted keys and resolved relative imports finds, with a boundary-free text match, one orphan
(`maxim.memory.spatial`); with B3 fixed, also `maxim.runtime.rate_limit` (its only other mention, ``runtime/rate_limit.py``
in `mesh/__init__.py`'s docstring, is a short path that the old stem match counted and the full path token does not).
The design pass's own probe over 511 candidates gave exactly these two, and on today's tree the text fallback keeps no
module alive that an import does not already reach. Both go to the owner (§4).

## 2. Proposal

- **Candidates** keyed by dotted name: `src/maxim/a/b.py` → `maxim.a.b` (`__init__.py` still skipped).
- **Imported** = the set of full dotted names an import statement names, across `src/`, `tests/`, `scripts/`:
  `import a.b.c` adds `a.b.c`; `from P import n` adds `P` and `P.n` (so `from maxim.memory import spatial` reaches
  `maxim.memory.spatial`); a relative `from .x import n` / `from .. import n` resolves against the importing file's
  package with one rule: the file's path parts (`__init__` included) minus the last, minus (level − 1) more (which handles `__init__.py`;
  a positive control pins it). Only under `src/`: candidates are `src/maxim` modules, so a relative import in
  `tests/` (a package, but never a candidate's importer by relative path) is skipped. No part splitting.
- **Text fallback, kept permissive** (the safe direction is to under-report): a module counts as referenced if its
  dotted name, or its path relative to `src/` (`maxim/a/b.py`), occurs outside its own file **as a whole token**:
  `(?<![\w.])maxim\.a\.b(?![\w])` and likewise for the path (`/` may precede it, so `src/maxim/a/b.py` matches; `.`
  or `:` may follow, so `pkg.mod.Class` and `maxim.cli:main` match). This keeps `importlib`/`_LAZY` strings,
  `mock.patch` targets and docstring references counting, and ends B2/B3. The bare stem never counts. The path token
  is derived from the dotted key (`key.replace(".", "/") + ".py"`), never from the file's `Path`, so the tests'
  `tmp_path` candidates keep working. `pyproject.toml` stays in the blob (console_scripts).
- **`_DYNAMIC_ALLOW`** becomes `{dotted name: reason}`; `__main__` → `maxim.__main__`. `check()` itself (not only the
  test) fails a key whose module does not exist. It deliberately gets NO still-unreferenced rule: a dynamically reached
  module may be mentioned in text (`maxim.__main__` is, in `test_fresh_import_sweep.py` and `audit_release_build.py`).
- **`_DORMANT`** = `{dotted name: reason}`, for orphans kept under the dormancy policy. `check()` fails an entry whose
  module is missing, whose docstring (`ast.get_docstring`) lacks `^Dormant since \d{4}-\d{2}-\d{2}: \S`, or which is no
  longer an orphan (orphan status computed BEFORE the allow-list skip). The asymmetry is deliberate: a healed
  `_GRANDFATHERED` entry is a note, a revived `_DORMANT` entry fails, with the remedy in the message ("remove it from
  `_DORMANT` and its marker, or reword the mention").
- **`_GRANDFATHERED`** stays empty and ratchet-down only.

**Front-gate scope check.** Same file, same CI step, same test module: no new mechanism.

## 3. Inputs the gate consults, and how each could lie

| Input | How it could lie | Answer |
|---|---|---|
| The candidate walk | a module outside `src/maxim` | out of scope, as today (the wheel ships `src/maxim`) |
| Import statements | `__import__`/`importlib` with a computed name | two directions, both named in the docstring: a computed name whose module is mentioned nowhere else is missed (fail-open, the safe direction); a bare-name table plus an f-string (`advisor/__init__.py` loads `f"maxim.advisor.{name}"`) would FLAG a live module once its other importers go (fail-closed): the remedy is a `_DYNAMIC_ALLOW` entry with that reason. Not scanned, as today: workflow `python -m` lines, shell scripts, YAML/JSON under `src/maxim` |
| The text blob | any mention keeps a module alive (a docstring, a comment, a test that only imports it) | accepted and unchanged: the lint finds modules NOTHING mentions; a test-only module is a separate question (not this issue) |
| The lint's own file | its `_DYNAMIC_ALLOW` keys name modules | excluded from the blob, as today |
| Its test file | a synthetic module name in a literal would mark it live; so would a test naming an allow-list key, which silently disarms that entry (fail-open, found in the pass) | every name and allow-list key in the tests is built by concatenation, as today's `_FAKE` is; the new positive controls (shared stem, package-name stem, prefix name, relative import in an `__init__`) likewise; and every `_DORMANT` entry must still be an orphan (a stale or text-revived entry fails) |
| `_DYNAMIC_ALLOW` | widened to pass a new orphan | each key needs a reason and must exist; review is the guard (the same residual as today) |

## 4. Owner decisions owed before the PR can pass CI

Under the fix, two modules become orphans, and `_GRANDFATHERED` may not grow:
1. **`maxim.memory.spatial`** (82 lines, a type-only `SpatialContext` placeholder from POG-0d 4d1a7df9, never wired).
   Options: delete; mark `Dormant since 2026-12-05` and add it to `_DYNAMIC_ALLOW` with a reason; or wire it.
2. **`maxim.runtime.rate_limit`** (`KeyedRateLimiter`, already `Dormant since 2026-07-14` with a named resurrection
   trigger, zero callers, zero tests). Options: add it to `_DYNAMIC_ALLOW` with its dormancy reason (recommended: the
   dormancy policy keeps code wired-in-place, and this one is already marked), or delete it.

**Owner decisions, 2026-12-05:** (1) `maxim.memory.spatial` gets `Dormant since 2026-12-05: <reason>` and a
`_DORMANT` entry; (2) `maxim.runtime.rate_limit` gets a `_DORMANT` entry (its marker already matches). The `_DORMANT`
map replaces a false "dynamic" claim in `_DYNAMIC_ALLOW`; anyone can add the marker, so the still-an-orphan rule and
review are the guard.

Cite D45 (`docs/bugs/README.md`: "wire it there or say it is unused") with (1), and close or update it to match.
