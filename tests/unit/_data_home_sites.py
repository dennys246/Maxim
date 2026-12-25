"""Find every path Maxim builds under its data home, for the D20 control-plane completeness guard (#1806 PR 1d).

A site is one of:

- ``resolve_user_state(<path>)``;
- ``data_home() / <part> / ...`` (``data_home`` called bare or as an attribute, e.g. ``paths.data_home()``);
- D23: a local name bound to either of those (``root = data_home()``, ``util = data_home() / "util"``) and then
  joined, ``root / "x"``, within the same function or module body;
- a call to a WRAPPER, a function anywhere in ``src/maxim`` whose return is a bare data home
  (``robots_yaml_data_home()``), or to ``data_home_if_resolved()``;
- a ``home_dir`` name or attribute (the embodied run's home, the data home by default), joined;
- ``os.path.join(<root>, ...)``, ``<root>.joinpath(...)``, and ``Path(<root>)`` / ``str(<root>)`` around a root;
  either branch of a conditional (``Path(root) if root else data_home()``); an annotated binding
  (``root: Path = data_home()``);
- ``<any home> / ".maxim"``: the default data home spelled from a home directory (the passwd home's spawn records).

Each site yields a relative pattern: literal parts joined by ``/``; an f-string's replacement fields become ``{}``;
anything else (a variable, a call) becomes ``<computed>``. A bare ``data_home()`` that is never joined is not a site.
A module-level string constant (``ROBOTS_YAML_NAME = "robots.yaml"``) used as a part resolves to its value when one
module in ``src/maxim`` defines that name. Residuals, stated: a data home passed through another attribute name or a
function argument, and a helper returning ``data_home() / "x"`` is found at the helper, not at its callers' joins.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

COMPUTED = "<computed>"


@dataclass(frozen=True)
class Site:
    """SHAPE-FROZEN at 1.0 (CC3): a test-only value, never persisted or sent."""

    file: str
    line: int
    pattern: str
    func: str = (
        "<module>"  # the qualified enclosing function (Class.method), so a computed pattern is keyed per function
    )


_CONSTANTS: dict[str, str] = {}
_ROOT_CALLS: set[str] = {"data_home", "data_home_if_resolved", "_data_home_path"}
_HOME_NAMES = frozenset({"home_dir"})


def _part(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)  # type: ignore[misc]
    return COMPUTED


def _is_call_to(node: ast.expr, name: str) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Name) and f.id == name) or (isinstance(f, ast.Attribute) and f.attr == name)


class _Scope(ast.NodeVisitor):
    """One function (or the module body): tracks names bound to a data-home-rooted path, in source order."""

    def __init__(self, file: str, sites: list[Site], func: str = "<module>") -> None:
        self.file = file
        self.sites = sites
        self.func = func
        self.bound: dict[str, list[str]] = {}

    def _root(self, node: ast.expr) -> list[str] | None:
        """The literal parts under the data home ``node`` denotes, or ``None`` when it is not data-home-rooted."""
        if any(_is_call_to(node, name) for name in _ROOT_CALLS):
            return []
        if (isinstance(node, ast.Name) and node.id in _HOME_NAMES) or (
            isinstance(node, ast.Attribute) and node.attr in _HOME_NAMES
        ):
            return []
        if isinstance(node, ast.IfExp):
            for branch in (node.body, node.orelse):
                rooted = self._root(branch)
                if rooted is not None:
                    return rooted
            return None
        if isinstance(node, ast.Call) and node.args and (_is_call_to(node, "Path") or _is_call_to(node, "str")):
            return self._root(node.args[0]) if len(node.args) == 1 else None
        if _is_call_to(node, "join") and node.args:  # os.path.join(<root>, part, ...)
            head = self._root(node.args[0])  # type: ignore[attr-defined]
            return None if head is None else [*head, *(_part(a) for a in node.args[1:])]  # type: ignore[attr-defined]
        if _is_call_to(node, "resolve_user_state") and node.args:  # type: ignore[attr-defined]
            return [_part(node.args[0])]  # type: ignore[attr-defined]
        if isinstance(node, ast.Name) and node.id in self.bound:
            return list(self.bound[node.id])
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and _part(node.right) == ".maxim":
            return []  # <any home> / ".maxim": the default data home spelled from a home dir (e.g. the passwd home)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "joinpath"
            and node.args
        ):
            head = self._root(node.func.value)
            return None if head is None else [*head, *(_part(a) for a in node.args)]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left = self._root(node.left)
            return None if left is None else [*left, _part(node.right)]
        return None

    def _record(self, node: ast.expr) -> None:
        parts = self._root(node)
        if parts:
            pattern = "/".join(p.strip("/") for p in parts)
            self.sites.append(Site(self.file, node.lineno, pattern, self.func))

    def _qualified(self, name: str) -> str:
        return name if self.func == "<module>" else f"{self.func}.{name}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # a class body only qualifies its methods' names (two classes' ``__init__`` are two keys, review 1d-i NIT)
        inner = _Scope(self.file, self.sites, self._qualified(node.name))
        inner.bound = dict(self.bound)
        for stmt in node.body:
            inner.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        inner = _Scope(self.file, self.sites, self._qualified(node.name))
        for stmt in node.body:
            inner.visit(stmt)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        parts = self._root(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if parts is None:
                    self.bound.pop(target.id, None)
                else:
                    self.bound[target.id] = parts

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is None:
            return
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            parts = self._root(node.value)
            if parts is None:
                self.bound.pop(node.target.id, None)
            else:
                self.bound[node.target.id] = parts

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Div) and self._root(node) is not None:
            self._record(node)  # the outermost join only: do not descend into its left operand
            self.visit(node.right)
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (
            _is_call_to(node, "resolve_user_state") or _is_call_to(node, "join") or _is_call_to(node, "joinpath")
        ) and node.args:
            self._record(node)
        self.generic_visit(node)


def _learn_constants_and_wrappers(trees: dict[str, ast.Module]) -> None:
    """Pass 1: module-level ``NAME = "str"`` constants defined in exactly one module, and the wrapper functions."""
    seen: dict[str, set[str]] = {}
    for tree in trees.values():
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id.isupper():
                        seen.setdefault(target.id, set()).add(stmt.value.value)
    _CONSTANTS.clear()
    _CONSTANTS.update({name: next(iter(values)) for name, values in seen.items() if len(values) == 1})
    for tree in trees.values():
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                probe = _Scope("", [])
                returns = []
                ordered = sorted(
                    (n for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.Return))), key=lambda n: n.lineno
                )  # source order: ast.walk is breadth-first, so a top-level return precedes a nested assignment
                for stmt in ordered:
                    if isinstance(stmt, ast.Assign):
                        probe.visit_Assign(stmt)
                    if isinstance(stmt, ast.Return) and stmt.value is not None:
                        returns.append(probe._root(stmt.value))
                if returns and all(r == [] for r in returns):
                    _ROOT_CALLS.add(fn.name)


def data_home_sites(src_root: Path) -> list[Site]:
    """Every data-home path site under ``src_root`` (``src/maxim``), in file then line order."""
    trees = {
        path.relative_to(src_root.parent).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(src_root.rglob("*.py"))
    }
    _learn_constants_and_wrappers(trees)
    sites: list[Site] = []
    for rel, tree in trees.items():
        _Scope(rel, sites).visit(tree)
    return sites
