"""``tests/unit/_orchestrator_source.py``'s registry stays complete as the orchestrator is decomposed.

The source pins on ``start_simulation_mode`` follow its code through ``PARTS`` (that module's docstring). A
slice that moves code out and forgets to register it would leave every pin on the moved text reading a
function that no longer holds it, which fails loudly, or, worse, a pin that only counts occurrences going
quietly short. These tests make the registration itself mechanical, against the frozen pre-slice snapshot
(``PRE_SLICE_SNAPSHOT``, main 17710609):

  - every top-level function of an ``EXTRACTION_MODULES`` module is a ``PARTS`` entry, or a named
    ``MOVED_MODULE_HELPERS`` or ``NEW_RUN_SUPPORT`` exception;
  - no extraction module imports ``orchestrator.py`` back, transitively through ``maxim.simulation`` (§5's import
    direction);
  - every ``maxim.simulation`` module ``orchestrator.py`` imports (relative imports resolved) beyond the
    snapshot is an ``EXTRACTION_MODULES`` entry, so a new extraction module cannot be left off the list;
  - every OTHER ``maxim`` module it imports beyond the snapshot is a named ``NEW_ORCHESTRATOR_IMPORTS``
    entry, so code moved to a module outside ``maxim.simulation`` cannot slip past the first check;
  - every top-level function of a PRE-SLICE ``maxim.simulation`` module the orchestrator imports that the
    snapshot does not hold is a ``PARTS`` entry or a named ``NEW_PRE_SLICE_MODULE_FUNCTIONS`` exception, so
    run code moved into an EXISTING module (``report.py``, ``campaign_runner.py``) shows. This freezes all
    15 such modules, not only the plausible targets: measured over the 30 days before 2026-10-13, 13
    commits changed a top-level ``def`` line in them (``report``, ``tools``, ``sim_types``, ``sim_logger``), a
    one-line exception each, which is the deliberate cost.

STATED LIMITS (what these do not see):

  - a module the orchestrator reaches only TRANSITIVELY (it imports ``a``, run code moved to ``b``, which
    ``a`` imports) is not required to be registered; the staleness half of the second check does follow imports
    transitively, but only through registered extraction modules (a registered module reached through an
    unregistered one reads as stale);
  - the import-direction check follows ``maxim.simulation`` modules only: a path back to the orchestrator through
    another package (``maxim`` itself, whose ``__init__`` imports ``maxim.api``, which imports it) is not seen, and a
    package's ``__init__`` (``maxim.simulation``'s own, or a subpackage's) is not followed; a name that resolves to
    neither a module file nor a package fails the check rather than being skipped;
  - an extraction module outside ``maxim.simulation`` is caught only through the orchestrator's own new
    import (the third check), not by the function checks, which read ``maxim.simulation`` files;
  - ``importlib``/``__import__`` and any other dynamic import;
  - run code moved into a CLASS (a method), or into the body of a function that already existed in a
    pre-slice module: only new top-level function names are compared.
"""

from __future__ import annotations

import ast
import json

from tests.unit._orchestrator_source import (
    EXTRACTION_MODULES,
    MOVED_MODULE_HELPERS,
    NEW_ORCHESTRATOR_IMPORTS,
    NEW_RUN_SUPPORT,
    NEW_PRE_SLICE_MODULE_FUNCTIONS,
    NEW_SIMULATION_IMPORTS,
    PARTS,
    PRE_SLICE_SNAPSHOT,
    SIMULATION,
    maxim_imports,
)

_PREFIX = "maxim.simulation."


def _file(module: str) -> str:
    """``maxim.simulation.tty_stdin`` -> ``tty_stdin.py`` (relative to ``SIMULATION``, as ``PARTS`` names it)."""
    assert module.startswith(_PREFIX), f"{module}: extraction modules live under maxim.simulation"
    return module[len(_PREFIX) :].replace(".", "/") + ".py"


def _top_level_functions(file: str) -> set[str]:
    tree = ast.parse((SIMULATION / file).read_text())
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _snapshot() -> dict:
    data = json.loads(PRE_SLICE_SNAPSHOT.read_text())
    assert data["generated_at_commit"] == "17710609"
    return data


def _orchestrator_imports() -> set[str]:
    return maxim_imports((SIMULATION / "orchestrator.py").read_text())


def test_every_function_of_an_extraction_module_is_a_part() -> None:
    parts = set(PARTS)
    for module in EXTRACTION_MODULES:
        file = _file(module)
        named = set(MOVED_MODULE_HELPERS) | set(NEW_RUN_SUPPORT)
        missing = sorted(f for f in _top_level_functions(file) if (file, f) not in parts and (file, f) not in named)
        assert not missing, f"{file}: append {missing} to _orchestrator_source.PARTS (or name it a moved helper)"
    files = {_file(m) for m in EXTRACTION_MODULES}
    # Every named helper lives in a registered module and still exists there.
    for registry in (MOVED_MODULE_HELPERS, NEW_RUN_SUPPORT):
        assert {f for f, _ in registry} <= files
        for file, name in registry:
            assert name in _top_level_functions(file), (file, name)
    assert not set(PARTS) & set(MOVED_MODULE_HELPERS)
    assert not set(PARTS) & set(NEW_RUN_SUPPORT) and not set(MOVED_MODULE_HELPERS) & set(NEW_RUN_SUPPORT)


def test_a_new_simulation_import_of_the_orchestrator_is_a_registered_extraction_module() -> None:
    pre = {m for m in _snapshot()["maxim_imports"] if m.startswith(_PREFIX)}
    imported = {m for m in _orchestrator_imports() if m.startswith(_PREFIX)}
    unregistered = sorted(imported - pre - set(EXTRACTION_MODULES) - set(NEW_SIMULATION_IMPORTS))
    assert not unregistered, (
        f"orchestrator.py imports {unregistered}: add it to EXTRACTION_MODULES (run code moved there) or, for new "
        "support code, to NEW_SIMULATION_IMPORTS with its reason"
    )
    assert set(NEW_SIMULATION_IMPORTS) <= imported - pre, (
        "a NEW_SIMULATION_IMPORTS entry the orchestrator no longer needs"
    )
    assert not set(NEW_SIMULATION_IMPORTS) & set(EXTRACTION_MODULES)
    # Each registered module is really reached from the orchestrator (the list does not go stale): imported by it, or
    # by an extraction module it reaches (#1839 PR B: stdin_lines is now read by operator_input and sim_teardown, which
    # took the orchestrator's code that read it, so the orchestrator itself no longer imports it).
    reached, frontier = set(imported), set(imported) & set(EXTRACTION_MODULES)
    while frontier:
        found = {
            m for e in frontier for m in maxim_imports((SIMULATION / _file(e)).read_text()) if m.startswith(_PREFIX)
        }
        frontier = (found - reached) & set(EXTRACTION_MODULES)
        reached |= found
    assert set(EXTRACTION_MODULES) <= reached, sorted(set(EXTRACTION_MODULES) - reached)


def test_a_new_non_simulation_import_of_the_orchestrator_is_named() -> None:
    pre = set(_snapshot()["maxim_imports"])
    new = sorted(m for m in _orchestrator_imports() - pre if not m.startswith(_PREFIX))
    unnamed = [m for m in new if m not in NEW_ORCHESTRATOR_IMPORTS]
    assert not unnamed, (
        f"orchestrator.py newly imports {unnamed}: run code moved outside maxim.simulation must be registered "
        "(and is a limit of the function checks), and a new dependency is named in NEW_ORCHESTRATOR_IMPORTS"
    )
    assert set(NEW_ORCHESTRATOR_IMPORTS) <= set(new), (
        "a NEW_ORCHESTRATOR_IMPORTS entry the orchestrator no longer needs"
    )


def test_no_run_code_hides_in_a_pre_slice_simulation_module() -> None:
    parts = set(PARTS)
    frozen = _snapshot()["simulation_module_functions"]
    assert frozen and sum(map(len, frozen.values())) > 100  # the snapshot is the real one, not emptied
    seen: set[tuple[str, str]] = set()
    for module, before in frozen.items():
        file = _file(module)
        for name in sorted(_top_level_functions(file) - set(before)):
            seen.add((file, name))
            assert (file, name) in parts or (file, name) in NEW_PRE_SLICE_MODULE_FUNCTIONS, (
                f"{file}::{name} is new since 17710609: run code moved there goes in PARTS; other new code is "
                "named in NEW_PRE_SLICE_MODULE_FUNCTIONS with its reason"
            )
    assert set(NEW_PRE_SLICE_MODULE_FUNCTIONS) <= seen, "a stale NEW_PRE_SLICE_MODULE_FUNCTIONS entry"


def test_the_import_resolver_sees_every_static_form() -> None:
    """A negative control per form: each would otherwise be a way around the checks above."""
    text = (
        "import maxim.runtime.a\n"
        "from maxim.runtime.b import x\n"
        "from maxim.simulation import tools\n"
        "from .rel_mod import y\n"
        "from . import rel_pkg_mod\n"
        "from ..runtime.c import z\n"
        "def f():\n    from maxim.simulation.nested import w\n"
    )
    got = maxim_imports(text)
    assert {
        "maxim.runtime.a",
        "maxim.runtime.b",
        "maxim.simulation.tools",
        "maxim.simulation.rel_mod",
        "maxim.simulation.rel_pkg_mod",
        "maxim.runtime.c",
        "maxim.simulation.nested",
    } <= got


def _simulation_closure(start: str) -> set[str]:
    """Every ``maxim.simulation`` module ``start`` imports, transitively, through ``maxim.simulation`` modules only
    (a package's ``__init__`` is skipped, as ``test_loop_setup.loop_import_closure`` skips the runtime's)."""
    seen: set[str] = set()
    queue = [start]
    while queue:
        module = queue.pop()
        if module in seen:
            continue
        seen.add(module)
        path = SIMULATION / _file(module)
        if not path.is_file():
            package_init = SIMULATION / _file(module)[: -len(".py")] / "__init__.py"
            if module == "maxim.simulation" or package_init.is_file():
                continue  # a package: its __init__ is not followed (STATED LIMITS)
            raise AssertionError(
                f"{module} resolves to neither a module file nor a package: the closure would fail open"
            )
        package = module.rsplit(".", 1)[0]
        queue.extend(m for m in maxim_imports(path.read_text(), package) if m.startswith(_PREFIX))
    return seen


def test_no_extraction_module_imports_the_orchestrator() -> None:
    """§5's import direction (A-S6): the orchestrator imports its extraction modules, never the other way, directly
    or through another ``maxim.simulation`` module (``curriculum_runner`` imports the orchestrator lazily, so a
    direct-only check would miss a path through it). Limit: module docstring, STATED LIMITS."""
    for module in EXTRACTION_MODULES:
        reached = _simulation_closure(module)
        assert "maxim.simulation.orchestrator" not in reached, f"{module} reaches orchestrator.py: {sorted(reached)}"
