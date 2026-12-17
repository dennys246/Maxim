"""Structural guards for the build_aut slice (docs/plans/orchestrator_simrun_approach.md §3 and §5).

``start_simulation_mode``'s P1 moved verbatim to ``simulation/sim_aut_build.py``. Three things the move must not
open, each read off the source:

- **The fear-gate bypass (§3, D-S3).** ``SimAut.aut_executor_unwrapped`` is the executor BEFORE the pain layers and
  the fear gate. Until the ``wire_aut_late`` slice takes it as a keyword, the run unpacks it into ``aut_executor``
  once, and every read of that name until the fear gate re-binds it is the first argument of a wrap.
- **The import direction (§5, A-S6).** No module ``sim_aut_build`` imports, transitively within
  ``maxim.simulation``, imports ``orchestrator`` back (``curriculum_runner`` imports it lazily, so a direct-only check
  would miss a path through it).
- **Dead patches (§5, D-N3).** A name a test patches on ``orchestrator`` that the orchestrator only IMPORTS must still
  be read there: once its caller moves out, a kept import makes the patch intercept nothing, and the test passes
  dead.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.unit._orchestrator_source import SIMULATION, maxim_imports, start_simulation_mode_def

TESTS = Path(__file__).resolve().parents[1]
ORCH_MODULE = "maxim.simulation.orchestrator"
WRAPS = ("PainInterceptorExecutor", "AnticipatoryPainExecutor", "_fear_gate_aut_executor")


def _callee(call: ast.Call) -> str:
    return ast.unparse(call.func)


def _unwrapped_executor_problems(fn: ast.FunctionDef) -> list[str]:
    """Every way ``fn`` lets the unwrapped executor reach anything but a wrap (empty: the invariant holds)."""
    problems: list[str] = []
    reads = [n for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr == "aut_executor_unwrapped"]
    unpacks = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "aut_executor"
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == "aut_executor_unwrapped"
    ]
    if len(reads) != 1 or len(unpacks) != 1:
        return [f"aut_executor_unwrapped is read {len(reads)}x, unpacked into aut_executor {len(unpacks)}x (want 1, 1)"]
    unpack = unpacks[0]
    gates = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "aut_executor" for t in n.targets)
        and isinstance(n.value, ast.Call)
        and _callee(n.value) == "_fear_gate_aut_executor"
    ]
    if len(gates) != 1:
        return [f"the fear gate re-binds aut_executor {len(gates)}x (want 1)"]
    gate = gates[0]
    stores = [
        n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "aut_executor" and isinstance(n.ctx, ast.Store)
    ]
    if any(n.lineno < unpack.lineno for n in stores):
        problems.append("aut_executor is bound before the unpack")
    wrap_args = {
        id(call.args[0]) for call in ast.walk(fn) if isinstance(call, ast.Call) and _callee(call) in WRAPS and call.args
    }
    for n in ast.walk(fn):
        if (
            isinstance(n, ast.Name)
            and n.id == "aut_executor"
            and isinstance(n.ctx, ast.Load)
            and unpack.lineno < n.lineno <= gate.end_lineno
            and id(n) not in wrap_args
        ):
            problems.append(f"line {n.lineno}: the unwrapped aut_executor is read outside a wrap")
    return problems


def test_the_unwrapped_executor_reaches_only_the_pain_and_fear_wraps() -> None:
    assert _unwrapped_executor_problems(start_simulation_mode_def()) == []


def test_a_read_of_the_unwrapped_executor_before_the_gate_is_caught() -> None:
    """Deletion probe: hand the unwrapped executor to anything before the fear gate, and the guard names the line."""
    fn = start_simulation_mode_def()
    unpack = next(
        i
        for i, s in enumerate(fn.body)
        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Attribute) and s.value.attr == "aut_executor_unwrapped"
    )
    leak = ast.parse("leaked = SomeTool(executor=aut_executor)").body[0]
    ast.copy_location(leak, fn.body[unpack])
    for node in ast.walk(leak):
        node.lineno = fn.body[unpack].lineno + 1  # type: ignore[attr-defined]
        node.end_lineno = node.lineno  # type: ignore[attr-defined]
    fn.body.insert(unpack + 1, leak)
    problems = _unwrapped_executor_problems(fn)
    assert problems and "read outside a wrap" in problems[0]


def _simulation_closure(module: str) -> set[str]:
    """Every ``maxim.simulation`` module ``module`` imports, transitively, at any depth of each file."""
    seen: set[str] = set()
    todo = [module]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = SIMULATION / f"{name.rsplit('.', 1)[1]}.py"
        if not path.is_file():
            continue
        todo += [m for m in maxim_imports(path.read_text()) if m.startswith("maxim.simulation.")]
    return seen


def test_sim_aut_build_never_imports_the_orchestrator() -> None:
    closure = _simulation_closure("maxim.simulation.sim_aut_build")
    assert "maxim.simulation.sim_teardown" in closure  # the walk follows its imports
    assert ORCH_MODULE not in closure


def _orch_aliases(tree: ast.Module) -> set[str]:
    """The names a test file binds to the orchestrator module."""
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "maxim.simulation":
            out |= {a.asname or a.name for a in n.names if a.name == "orchestrator"}
        elif isinstance(n, ast.Import):
            out |= {a.asname for a in n.names if a.name == ORCH_MODULE and a.asname}
    return out


def _patched_on_orchestrator(text: str) -> set[str]:
    """The attribute names a test file patches on the orchestrator module: ``setattr(orch, "<n>", ...)``,
    ``patch.object(orch, "<n>")``, ``(orch, "<n>", ...)`` tuples, and ``"maxim.simulation.orchestrator.<n>"``."""
    tree = ast.parse(text)
    aliases = _orch_aliases(tree)
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith(ORCH_MODULE + "."):
            rest = n.value[len(ORCH_MODULE) + 1 :]
            if rest.isidentifier():
                out.add(rest)
        pair = None
        if isinstance(n, ast.Call) and _callee(n).rsplit(".", 1)[-1] in ("setattr", "object") and len(n.args) >= 2:
            pair = n.args[:2]
        elif isinstance(n, ast.Tuple) and len(n.elts) >= 2:
            pair = n.elts[:2]
        if (
            pair
            and isinstance(pair[0], ast.Name)
            and pair[0].id in aliases
            and isinstance(pair[1], ast.Constant)
            and isinstance(pair[1].value, str)
        ):
            out.add(pair[1].value)
    return out


def _imported_but_unread(orch_text: str, names: set[str]) -> set[str]:
    tree = ast.parse(orch_text)
    imported = {
        a.asname or a.name.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
    }
    defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return {name for name in names if name in imported and name not in defined and name not in read}


def test_orchestrator_patch_targets_are_read() -> None:
    patched: dict[str, set[str]] = {}
    for path in sorted(TESTS.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "orchestrator" not in text:
            continue
        for name in _patched_on_orchestrator(text):
            patched.setdefault(name, set()).add(str(path.relative_to(TESTS)))
    assert "_select_aut_prompt_handler" not in patched  # moved: its patches follow it to sim_aut_build
    assert "capture_start_provenance" in patched  # the scan sees the forms the tests use
    dead = _imported_but_unread((SIMULATION / "orchestrator.py").read_text(), set(patched))
    assert not dead, {name: sorted(patched[name]) for name in dead}


def test_a_kept_import_that_is_no_longer_read_is_caught() -> None:
    """Deletion probe: a name the orchestrator imports but no longer reads, patched by a test, is reported."""
    orch = "from maxim.simulation.sim_aut_build import _warm_aut_router\n\ndef f():\n    return 1\n"
    assert _imported_but_unread(orch, {"_warm_aut_router"}) == {"_warm_aut_router"}
    assert _imported_but_unread(orch + "\nx = _warm_aut_router\n", {"_warm_aut_router"}) == set()
    test = 'from maxim.simulation import orchestrator as orch\nmonkeypatch.setattr(orch, "_warm_aut_router", f)\n'
    assert _patched_on_orchestrator(test) == {"_warm_aut_router"}
