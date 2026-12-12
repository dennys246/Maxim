#!/usr/bin/env python3
"""Every agent-loop entry point goes through ``bootstrap.run_loop_stack`` (docs/plans/loop_stack_builder.md).

``run_loop_stack`` takes every stack component as a REQUIRED keyword, so a site that forgets one gets a TypeError
instead of a silently less capable loop. This lint makes it the only way in. Over every ``.py`` under ``src/maxim/``
and ``scripts/`` (``tests/`` and ``docs/`` excluded on purpose: tests drive the loop with fakes, docs are examples):

**Counted sites.** Per innermost enclosing def, with ``lint_loop_mode_reads``' visitor and qualname convention
(``.<locals>.``; a lambda counts toward its enclosing def; decorators and defaults in the outer scope), a site is any
LOAD of a guarded name (``NAMES``): a Name (including an alias bound by ``import … as``) or an Attribute, plus any
non-docstring string constant equal to one (``getattr``, ``importlib``, ``_LAZY`` keys, ``__all__``). A load counts,
not only a call, so ``Thread(target=…)``, ``partial(…)`` and a stored reference count. Exempt: the sanctioned caller
(``SANCTIONED_QUALNAME``), ``run_agentic_loop``'s own call to ``_run_agentic_loop_body`` in ``agent_loop.py``, and in
this file only the string constants inside the module-level ``NAMES`` / ``SANCTIONED_QUALNAME`` / ``BUILDER_NAME``
assignments. Every counted site needs an entry in ``scripts/loop_stack_ledger.json``.

**The builder is called directly, without a splat.** Any load of ``run_loop_stack`` (``BUILDER_NAME``, same
definition of a load) is a finding unless it is the callee of a Call with no ``*``/``**`` argument. A splat-free
direct call through an alias or an attribute is allowed. So every site writes out each STACK keyword, and a reviewer
sees every ``None`` at the call. And a STACK keyword's value may not be a parameter WITH A DEFAULT of an enclosing
def (any enclosing function scope): ``def easy_loop(pain_bus=None): run_loop_stack(pain_bus=pain_bus, ...)`` would
reintroduce the silent omission. A parameter with no default is fine: it pushes the requirement up to the wrapper's
callers. The STACK names are read from ``bootstrap.LOOP_PARAMETERS`` by parsing its AST (plus ``run_loop_stack``'s
five statements, ``_STATEMENTS``: the worker's ``acting_coach`` and ``is_embodied``, and the world-integration gate's
``bio``, ``omitted`` and ``optional``, S4); an unparsable table exits 2.

**The world-integration gate, static half** (#1858, docs/plans/world_integration_gate_approach.md §2; the runtime
half is ``bootstrap.check_world_components``). Per ``run_loop_stack`` call, with ``WORLD_COMPONENTS`` and
``STACK_SOURCED`` read from bootstrap's AST (missing or non-literal: exit 2):

- S1. ``omitted=`` and ``optional=`` are each a dict display, or a Name bound exactly once, by assignment at module
  level in the same file, to a dict display. Keys are string literals in ``WORLD_COMPONENTS`` (no duplicates);
  values are string literals containing an issue ref (``_lint_allowance.REF_RE.search``). A table's name may appear
  nowhere else in its file (no ``_T.update(...)``, ``_T[k] = ...``, ``del``, alias or ``global``), so the table the
  reader sees is the table the call passes. Named residuals: a reason such as "n/a #1" passes; another module that
  imports the table and mutates it (``tools._SUB_AUT_OMITTED.clear()``), or reaches it through ``globals()`` or
  ``vars()``, is invisible to this per-file read; review is the guard for both.
- S2. A world-component keyword whose value is the literal ``None`` must be keyed in ``omitted``; a key in
  ``omitted`` must have a literal ``None`` value; a key in ``optional`` must have a non-literal value. A literal
  ``bio=None`` must key every ``STACK_SOURCED`` component in ``omitted``.
- S3. A call missing ``bio=``, ``omitted=`` or ``optional=`` is a finding (statically, not only when a test reaches
  it).
- S4. ``bio``, ``omitted`` and ``optional`` are in ``_STATEMENTS``, so the defaulted-parameter rule covers them.

**The ledger** (``{file, qualname, count, ref, reason, permanent, moved_from?}``, keyed by ``file::qualname``):

1. measured equality: each entry's count equals its measured count; a measured 0 is an orphan and fails;
2. unlisted fails: a counted site with no entry fails;
3. shrink only: HEAD's entries are a subset of the merge-base's, except valid moves (4); no count rises above its
   base pin, and ``permanent`` never changes;
4. moves: an entry not at base needs ``moved_from: {file, qualname}`` naming a base entry absent at HEAD, with a count
   no larger than the source's and the source's ``permanent``; each source is used once (no splits or merges: those
   need a reviewed change to this lint);
5. bootstrap: a ledger absent at base passes rules 3-4 only when this branch adds it (diff status ``A``);
6. a readable HEAD ledger: missing, unparsable or malformed exits 2.

Rules 1, 2 and 6 read HEAD and always run. Rules 3-5 need the base; with no base ref they skip on a local run and
exit 2 on a pull request or push (``_lint_git.must_not_skip``; no verdict, as the sibling diff-scoped lints). A broken
scope exits 2.

**Accepted blind spots:** a computed string (``"run_" + x``), ``exec``/``eval``, a new caller of a wrapper that is
already allow-listed (its entry's ``reason`` names it), and, for the defaulted-parameter rule, which sees only a
bare Name value: local reassignment (``p = pain_bus; run_loop_stack(pain_bus=p)``), a dataclass or NamedTuple field default
(``cfg.pain_bus``, the plausible accidental route), ``kw.get("pain_bus")``, ``pain_bus or None``, and a walrus; and a
default one CALL up: the rule reads the enclosing defs, not callers, so a public function whose defaulted parameter it
passes to a helper with that parameter required is not flagged (``minecraft_harness.run_minecraft_aut``'s
``substrate_telemetry=None``/``substrate_policy=None`` into ``_run_minecraft_loop``: optional per-run instruments
whose ``None`` is the loop's own default, #1840 PR 5). The rule's scope walk ignores non-parameter bindings, which fails closed: a
defaulted parameter rebound before the call, a comprehension variable, or an inner def's local that shadows the
parameter is still flagged. The answer is to rename. For S2, which sees only the literal at the call: a wrapper one
call up (a literal ``None`` passed into ``_run_minecraft_loop``/``_run_embodied_agentic_loop``, whose own call passes
a Name) is invisible to it, and ``run_loop_stack``'s R2/R3 catch it at run time; and a local bound to ``None``
(``dn = None; run_loop_stack(default_network=dn, optional={"default_network": ...})``) parks a never-wired component
in ``optional``, where R4 records it absent on every run, so the run's report shows it. **Residual:** the same PR can widen this file's constants and
their pins in ``tests/unit/test_lint_loop_stack.py`` together; review is the guard.

Positive control: ``tests/unit/test_lint_loop_stack.py``.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lint_allowance import REF_RE, ref_ok  # noqa: E402
from _lint_git import GitUnavailable, base_ref, git, must_not_skip, show  # noqa: E402
from lint_loop_mode_reads import Module, ScopeError, _is_docstring, _parse  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOTS = ("src/maxim", "scripts")
LEDGER = "scripts/loop_stack_ledger.json"
AGENT_LOOP = "src/maxim/runtime/agent_loop.py"
BOOTSTRAP = "src/maxim/runtime/bootstrap.py"
SELF = "scripts/lint_loop_stack.py"

# The lint's own name constants: the only strings in this file it does not count (module-level assignments only).
NAMES = ("run_agentic_loop", "_run_agentic_loop_body", "run_agent_loop")
BUILDER_NAME = "run_loop_stack"
SANCTIONED_QUALNAME = "src/maxim/runtime/bootstrap.py::run_loop_stack"
_SELF_CONSTANTS = frozenset({"NAMES", "BUILDER_NAME", "SANCTIONED_QUALNAME"})

# run_loop_stack's required statements, not loop parameters: the two worker statements and the world-integration
# gate's three (#1858: the stack the site built and its two absence tables)
_STATEMENTS = ("acting_coach", "is_embodied", "bio", "omitted", "optional")
_ABSENCE_TABLES = ("omitted", "optional")

_ENTRY_KEYS = frozenset({"file", "qualname", "count", "ref", "reason", "permanent"})


@dataclass(frozen=True)
class Site:
    file: str  # repo-relative
    qualname: str
    line: int
    what: str

    @property
    def key(self) -> str:
        return f"{self.file}::{self.qualname}"


class LedgerError(RuntimeError):
    """The HEAD ledger cannot be read or is malformed -- exit 2, never a pass."""


class NoVerdict(RuntimeError):
    """Git cannot answer the base-comparing rules on a pull request or push (``_lint_git.must_not_skip``) -- exit 2,
    as the sibling diff-scoped lints do: no verdict, never a pass and never a finding."""


# ── scanning ─────────────────────────────────────────────────────────────────────────────────────────────


def scan_files(root: Path) -> list[str]:
    files: list[str] = []
    for top in ROOTS:
        base = root / top
        if not base.is_dir():
            raise ScopeError(f"{top}/ is missing")
        files += sorted(p.relative_to(root).as_posix() for p in base.rglob("*.py"))
    if not files:
        raise ScopeError("no .py files in scope")
    for required in (AGENT_LOOP, BOOTSTRAP):
        if required not in files:
            raise ScopeError(f"{required} is missing from the scan")
    return files


def _parse_rel(root: Path, rel: str) -> Module:
    top, _, inner = rel.partition("/")
    if top == "src":
        return _parse(root, rel.removeprefix("src/maxim/"), "src/maxim")
    return _parse(root, inner, top)


def _aliases(tree: ast.Module, names: tuple[str, ...]) -> dict[str, str]:
    """``import … as`` bindings of a guarded name, module-wide: alias -> the name it binds."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                leaf = a.name.rsplit(".", 1)[-1]
                if leaf in names and a.asname:
                    out[a.asname] = leaf
    return out


def _self_constant_nodes(tree: ast.Module) -> set[int]:
    """ids of the string constants inside this lint's module-level name-constant assignments."""
    out: set[int] = set()
    for stmt in tree.body:
        targets: list[ast.expr] = []
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id in _SELF_CONSTANTS for t in targets):
            out |= {id(n) for n in ast.walk(value) if isinstance(n, ast.Constant)}
    return out


def _loaded_name(node: ast.AST, aliases: dict[str, str], names: tuple[str, ...]) -> str | None:
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        if node.id in names:
            return node.id
        return aliases.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr in names:
        return node.attr
    return None


def _splat_free_callee(m: Module, node: ast.AST) -> bool:
    call = m.parents.get(node)
    return (
        isinstance(call, ast.Call)
        and call.func is node
        and not any(k.arg is None for k in call.keywords)
        and not any(isinstance(a, ast.Starred) for a in call.args)
    )


def stack_names(bootstrap: Module) -> frozenset[str]:
    """The STACK keywords: ``LOOP_PARAMETERS``' "stack" entries, read from bootstrap's AST (never imported, so the lint
    needs no ``src`` import), plus the two worker statements. A missing or non-literal table is a broken scope."""
    for stmt in bootstrap.tree.body:
        target = (
            stmt.target
            if isinstance(stmt, ast.AnnAssign)
            else (stmt.targets[0] if isinstance(stmt, ast.Assign) else None)
        )
        if isinstance(target, ast.Name) and target.id == "LOOP_PARAMETERS":
            value = stmt.value
            try:
                table = ast.literal_eval(value) if value is not None else None
            except (ValueError, TypeError) as e:  # TypeError: an unhashable literal key
                raise ScopeError(f"{BOOTSTRAP}::LOOP_PARAMETERS is not a literal dict ({e})") from e
            if not isinstance(table, dict) or not table:
                raise ScopeError(f"{BOOTSTRAP}::LOOP_PARAMETERS is not a non-empty dict")
            return frozenset(k for k, v in table.items() if v == "stack") | frozenset(_STATEMENTS)
    raise ScopeError(f"{BOOTSTRAP}::LOOP_PARAMETERS is missing")


def _literal_tuple(bootstrap: Module, name: str) -> frozenset[str]:
    """A module-level literal tuple of strings in bootstrap (``WORLD_COMPONENTS``, ``STACK_SOURCED``), read from its
    AST. A missing or non-literal table is a broken scope."""
    for stmt in bootstrap.tree.body:
        target = (
            stmt.target
            if isinstance(stmt, ast.AnnAssign)
            else (stmt.targets[0] if isinstance(stmt, ast.Assign) else None)
        )
        if isinstance(target, ast.Name) and target.id == name:
            try:
                table = ast.literal_eval(stmt.value) if stmt.value is not None else None
            except (ValueError, TypeError) as e:
                raise ScopeError(f"{BOOTSTRAP}::{name} is not a literal tuple ({e})") from e
            if not isinstance(table, tuple) or not table or not all(isinstance(x, str) for x in table):
                raise ScopeError(f"{BOOTSTRAP}::{name} is not a non-empty tuple of strings")
            return frozenset(table)
    raise ScopeError(f"{BOOTSTRAP}::{name} is missing")


@dataclass(frozen=True)
class World:
    """The world-integration gate's two tables (#1858), read from bootstrap: every world component, and the five a
    bio stack sources (which a literal ``bio=None`` must key in ``omitted``)."""

    components: frozenset[str]
    stack_sourced: frozenset[str]


def world_tables(bootstrap: Module) -> World:
    world = World(_literal_tuple(bootstrap, "WORLD_COMPONENTS"), _literal_tuple(bootstrap, "STACK_SOURCED"))
    if not world.stack_sourced <= world.components:
        raise ScopeError(f"{BOOTSTRAP}::STACK_SOURCED is not a subset of WORLD_COMPONENTS")
    return world


def _module_dicts(tree: ast.Module) -> dict[str, ast.Dict | None]:
    """Module-level names bound by assignment: the dict display a name is bound to when it is bound exactly once to
    one, else ``None`` (S1: a table must be readable from the AST, so a rebinding or a computed value is a finding)."""
    seen: dict[str, list[ast.expr | None]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            pairs = [(t, stmt.value) for t in stmt.targets]
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            pairs = [(stmt.target, stmt.value if isinstance(stmt, ast.AnnAssign) else None)]
        else:
            continue
        for target, value in pairs:
            for node in ast.walk(target):
                if isinstance(node, ast.Name):
                    seen.setdefault(node.id, []).append(value if node is target else None)
    return {
        name: values[0] if len(values) == 1 and isinstance(values[0], ast.Dict) else None
        for name, values in seen.items()
    }


def _is_none(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _table_keys(
    label: str, value: ast.expr, tables: dict[str, ast.Dict | None], world: World
) -> tuple[set[str] | None, list[str]]:
    """S1 for one ``omitted=``/``optional=`` value: (its keys, or None when unreadable; findings)."""
    display: ast.Dict | None
    if isinstance(value, ast.Dict):
        display = value
    elif isinstance(value, ast.Name):
        display = tables.get(value.id)
        if display is None:
            return None, [
                f"{label}={value.id} is not a name bound once, at module level in this file, to a dict display (S1)"
            ]
    else:
        return None, [f"{label}= must be a dict display or a module-level table in this file (S1)"]
    keys: set[str] = set()
    findings: list[str] = []
    for k, v in zip(display.keys, display.values, strict=True):
        if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
            findings.append(f"{label}= has a key that is not a string literal (S1)")
            continue
        if k.value not in world.components:
            findings.append(f"{label}= key {k.value!r} is not in bootstrap.WORLD_COMPONENTS (S1)")
        elif k.value in keys:
            findings.append(f"{label}= keys {k.value!r} twice (S1)")
        keys.add(k.value)
        if not (isinstance(v, ast.Constant) and isinstance(v.value, str) and REF_RE.search(v.value)):
            findings.append(f"{label}[{k.value!r}]'s reason must be a string literal citing an issue (#NNN) (S1)")
    return keys, findings


def statement_findings(call: ast.Call, tables: dict[str, ast.Dict | None], world: World) -> list[str]:
    """S1-S3 for one ``run_loop_stack`` call (#1858): the gate's three statements are written, each absence table is
    readable and cites an issue, and every literal ``None`` component is ``omitted`` (and only those)."""
    kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
    findings = [f"{BUILDER_NAME}(...) is missing {name}= (S3)" for name in ("bio", *_ABSENCE_TABLES) if name not in kw]
    keys: dict[str, set[str] | None] = {}
    for label in _ABSENCE_TABLES:
        if label in kw:
            keys[label], found = _table_keys(label, kw[label], tables, world)
            findings += found
    omitted, optional = keys.get("omitted"), keys.get("optional")
    if omitted is not None:
        for name in sorted(world.components & set(kw)):
            if _is_none(kw[name]) and name not in omitted:
                findings.append(f"{name}=None is not keyed in omitted= (S2)")
        for name in sorted(omitted):
            if not _is_none(kw.get(name)):
                findings.append(f"omitted= keys {name!r}, but {name}= is not the literal None (S2)")
        if _is_none(kw.get("bio")):
            for name in sorted(world.stack_sourced - omitted):
                findings.append(f"bio=None: the stack-sourced {name!r} must be keyed in omitted= (S2)")
    if optional is not None:
        for name in sorted(optional):
            if name not in kw or _is_none(kw[name]):
                findings.append(f"optional= keys {name!r}, but {name}= is the literal None or missing (S2)")
    return findings


def _defaulted_params(fn: ast.AST) -> tuple[set[str], set[str]]:
    """(every parameter name, the ones with a default) of a def or lambda."""
    a = fn.args  # type: ignore[attr-defined]
    positional = [*a.posonlyargs, *a.args]
    with_default = {p.arg for p in positional[len(positional) - len(a.defaults) :]} if a.defaults else set()
    with_default |= {p.arg for p, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d is not None}
    names = {p.arg for p in [*positional, *a.kwonlyargs]}
    names |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
    return names, with_default


def _defaulted_stack_values(m: Module, call: ast.Call, stack: frozenset[str]) -> list[str]:
    """The STACK keywords of a ``run_loop_stack`` call whose value is a defaulted parameter of an enclosing def."""
    out: list[str] = []
    for kw in call.keywords:
        if kw.arg not in stack or not isinstance(kw.value, ast.Name):
            continue
        scope: ast.AST | None = m.funcs.get(call)
        while scope is not None:
            names, defaulted = _defaulted_params(scope)
            if kw.value.id in names:
                if kw.value.id in defaulted:
                    out.append(kw.arg)
                break
            scope = m.funcs.get(scope)
    return out


def scan_module(rel: str, m: Module, stack: frozenset[str], world: World) -> tuple[list[Site], list[Site]]:
    """(counted sites of a guarded name, builder findings) in one module. ``stack`` and ``world`` are required, never
    defaulted: an empty default would switch the defaulted-parameter rule or S1-S3 off silently."""
    loop_aliases = _aliases(m.tree, NAMES)
    builder_aliases = _aliases(m.tree, (BUILDER_NAME,))
    exempt_consts = _self_constant_nodes(m.tree) if rel == SELF else set()
    tables = _module_dicts(m.tree)
    table_uses: list[ast.Name] = []
    sites: list[Site] = []
    builder: list[Site] = []
    for node in ast.walk(m.tree):
        qual = m.quals.get(node, "<module>")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in exempt_consts or _is_docstring(m, node):
                continue
            if node.value in NAMES:
                sites.append(Site(rel, qual, node.lineno, f"the string {node.value!r}"))
            elif node.value == BUILDER_NAME:
                builder.append(Site(rel, qual, node.lineno, f"the string {BUILDER_NAME!r} (a dynamic lookup)"))
            continue
        name = _loaded_name(node, loop_aliases, NAMES)
        if name is not None:
            key = f"{rel}::{qual}"
            if key == SANCTIONED_QUALNAME:
                continue
            if rel == AGENT_LOOP and qual == NAMES[0] and name == NAMES[1]:
                continue  # run_agentic_loop's own call to its body
            sites.append(Site(rel, qual, getattr(node, "lineno", 0), f"a load of {name}"))
            continue
        if _loaded_name(node, builder_aliases, (BUILDER_NAME,)) is not None:
            line = getattr(node, "lineno", 0)
            if not _splat_free_callee(m, node):
                builder.append(Site(rel, qual, line, f"{BUILDER_NAME} used other than as a splat-free callee"))
                continue
            call = m.parents[node]
            assert isinstance(call, ast.Call)
            for name in _defaulted_stack_values(m, call, stack):
                builder.append(
                    Site(
                        rel,
                        qual,
                        line,
                        f"{BUILDER_NAME}({name}=...) takes a parameter WITH A DEFAULT of an enclosing def: a wrapper "
                        "that defaults a stack component reintroduces the silent omission",
                    )
                )
            for finding in statement_findings(call, tables, world):
                builder.append(Site(rel, qual, line, finding))
            table_uses += [k.value for k in call.keywords if k.arg in _ABSENCE_TABLES and isinstance(k.value, ast.Name)]
    for node, what in _table_reference_findings(m, table_uses):
        builder.append(Site(rel, m.quals.get(node, "<module>"), getattr(node, "lineno", 0), what))
    return sites, builder


def _table_reference_findings(m: Module, uses: list[ast.Name]) -> list[tuple[ast.AST, str]]:
    """S1, the table half (#1858 review): a module-level ``omitted=``/``optional=`` table is referenced only by its
    one module-level assignment and by those keyword values. Any other reference in the file (``_T.update(...)``,
    ``_T[k] = ...``, ``del _T[k]``, an alias, a ``global _T``) is a finding: the call site must show every absence."""
    names = {u.id for u in uses}
    if not names:
        return []
    allowed = {id(u) for u in uses}
    for stmt in m.tree.body:
        targets = (
            stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
        )
        allowed |= {id(t) for t in targets if isinstance(t, ast.Name) and t.id in names}
    out: list[tuple[ast.AST, str]] = []
    for node in ast.walk(m.tree):
        if isinstance(node, ast.Name) and node.id in names and id(node) not in allowed:
            out.append(
                (
                    node,
                    f"the absence table {node.id} is referenced other than at its module-level "
                    f"assignment and as an omitted=/optional= value (S1: a table may not be mutated or aliased)",
                )
            )
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and names & set(node.names):
            out.append((node, f"{sorted(names & set(node.names))}: an absence table declared global (S1)"))
    return out


def measure(root: Path) -> tuple[list[Site], list[Site]]:
    sites: list[Site] = []
    builder: list[Site] = []
    files = scan_files(root)
    bootstrap = _parse_rel(root, BOOTSTRAP)
    stack = stack_names(bootstrap)
    world = world_tables(bootstrap)
    for rel in files:
        s, b = scan_module(rel, _parse_rel(root, rel), stack, world)
        sites += s
        builder += b
    if not any(
        isinstance(n, ast.FunctionDef) and n.name == BUILDER_NAME for n in bootstrap.tree.body
    ):  # the sanctioned caller must exist, or every migrated site is calling nothing
        raise ScopeError(f"{SANCTIONED_QUALNAME} is missing")
    return sites, builder


# ── the ledger ───────────────────────────────────────────────────────────────────────────────────────────


def parse_ledger(text: str, *, where: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(text)
    except ValueError as e:
        raise LedgerError(f"{where}: not JSON ({e})") from e
    if not isinstance(data, list):
        raise LedgerError(f"{where}: the ledger is a JSON list of entries")
    seen: set[str] = set()
    for i, e in enumerate(data):
        if not isinstance(e, dict):
            raise LedgerError(f"{where}[{i}]: an entry is an object")
        keys = set(e)
        if not _ENTRY_KEYS <= keys or not keys <= _ENTRY_KEYS | {"moved_from"}:
            raise LedgerError(f"{where}[{i}]: keys must be {sorted(_ENTRY_KEYS)} plus an optional moved_from")
        if not (isinstance(e["file"], str) and isinstance(e["qualname"], str) and e["file"] and e["qualname"]):
            raise LedgerError(f"{where}[{i}]: file and qualname are non-empty strings")
        if not (isinstance(e["count"], int) and not isinstance(e["count"], bool) and e["count"] > 0):
            raise LedgerError(f"{where}[{i}]: count must be a positive int")
        if not isinstance(e["permanent"], bool):
            raise LedgerError(f"{where}[{i}]: permanent must be true or false")
        if not ref_ok(e["ref"]):
            raise LedgerError(f"{where}[{i}]: ref {e['ref']!r} is not #NNN or a github.com PR/issue URL")
        if not (isinstance(e["reason"], str) and e["reason"].strip()):
            raise LedgerError(f"{where}[{i}]: reason is empty")
        mf = e.get("moved_from")
        if mf is not None and not (
            isinstance(mf, dict)
            and set(mf) == {"file", "qualname"}
            and all(isinstance(v, str) and v for v in mf.values())
        ):
            raise LedgerError(f"{where}[{i}]: moved_from must be {{file, qualname}}")
        key = f"{e['file']}::{e['qualname']}"
        if key in seen:
            raise LedgerError(f"{where}[{i}]: duplicate entry for {key}")
        seen.add(key)
    return data


def _key(e: dict[str, Any]) -> str:
    return f"{e['file']}::{e['qualname']}"


def head_rules(ledger: list[dict[str, Any]], sites: list[Site]) -> tuple[list[str], list[str]]:
    """Rules 1 and 2: (failures, report lines)."""
    failures: list[str] = []
    report: list[str] = []
    measured = Counter(s.key for s in sites)
    listed = {_key(e): e for e in ledger}
    report.append(f"ledger: {len(ledger)} entries")
    for key, e in listed.items():
        n = measured.get(key, 0)
        tag = "permanent, non-shrinking" if e["permanent"] else "shrinks when the site migrates"
        report.append(f"  {key} = {n} (pin {e['count']}, {tag}, {e['ref']}): {e['reason']}")
        if n == 0:
            failures.append(f"{key}: listed but measures 0 (orphan: a migrated or moved site deletes its entry)")
        elif n != e["count"]:
            failures.append(f"{key}: measures {n}, the ledger pins {e['count']} (strict equality)")
    for s in sites:
        if s.key not in listed:
            failures.append(
                f"{s.file}:{s.line}: {s.what} in {s.qualname}: an unlisted loop entry point -- call "
                f"bootstrap.{BUILDER_NAME}(...) instead"
            )
    return failures, report


def base_rules(base: list[dict[str, Any]], head: list[dict[str, Any]]) -> list[str]:
    """Rules 3 and 4 against the merge-base ledger."""
    failures: list[str] = []
    base_by = {_key(e): e for e in base}
    head_keys = {_key(e) for e in head}
    sources: Counter[str] = Counter()
    for e in head:
        key = _key(e)
        b = base_by.get(key)
        if b is not None:
            if e["count"] > b["count"]:
                failures.append(f"{key}: count {e['count']} rises above its base pin {b['count']} (shrink only)")
            if e["permanent"] != b["permanent"]:
                failures.append(f"{key}: permanent changed from {b['permanent']} (it never changes)")
            continue
        mf = e.get("moved_from")
        if mf is None:
            failures.append(f"{key}: a new entry with no moved_from (shrink only: migrate the site instead)")
            continue
        src = f"{mf['file']}::{mf['qualname']}"
        sources[src] += 1
        s = base_by.get(src)
        if s is None:
            failures.append(f"{key}: moved_from {src} is not a base entry")
            continue
        if src in head_keys:
            failures.append(f"{key}: moved_from {src} is still present (a move removes its source)")
        if e["count"] > s["count"]:
            failures.append(f"{key}: moved count {e['count']} is above its source's {s['count']}")
        if e["permanent"] != s["permanent"]:
            failures.append(f"{key}: a move keeps its source's permanent ({s['permanent']})")
    for src, n in sources.items():
        if n > 1:
            failures.append(f"{src}: named as moved_from by {n} entries (no splits: change this lint, reviewed)")
    return failures


def _added_on_branch(root: Path, base: str, rel: str) -> bool:
    out = git(root, "diff", "--name-status", base, "HEAD", "--", rel)
    return any(line.split("\t")[0] == "A" for line in out.splitlines())


def check(root: Path) -> tuple[list[str], list[str]]:
    """(failures, report). Raises ScopeError / LedgerError / NoVerdict for exit 2."""
    sites, builder = measure(root)
    path = root / LEDGER
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise LedgerError(f"{LEDGER}: cannot read ({e})") from e
    head = parse_ledger(text, where=LEDGER)
    failures, report = head_rules(head, sites)
    failures += [f"{b.file}:{b.line}: {b.what} in {b.qualname}" for b in builder]
    try:
        base = base_ref(root)
        base_text = show(root, base, LEDGER)
        added = not base_text and _added_on_branch(root, base, LEDGER)
    except GitUnavailable as e:
        if must_not_skip(f"git cannot answer rules 3-5: {e}"):
            raise NoVerdict(f"rules 3-5 cannot run: {e}") from e
        report.append(f"rules 3-5 skipped locally: git cannot answer ({e})")
        return failures, report
    if not base_text:
        if added:
            report.append(f"{LEDGER} is added by this branch: rules 3-4 have no base to compare (rule 5)")
        else:
            failures.append(f"{LEDGER} is absent at the merge-base but not added by this branch (rule 5)")
        return failures, report
    failures += base_rules(parse_ledger(base_text, where=f"{LEDGER}@base"), head)
    return failures, report


def main(argv: list[str] | None = None) -> int:
    del argv
    try:
        failures, report = check(REPO_ROOT)
    except (ScopeError, LedgerError, NoVerdict) as e:
        print(f"lint_loop_stack: ERROR: {e}", file=sys.stderr)
        return 2
    print("\n".join(report))
    if failures:
        print(f"\nlint_loop_stack: {len(failures)} finding(s) (see this script's docstring):", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        return 1
    print("lint_loop_stack: OK -- every loop entry point is run_loop_stack or a ledgered site")
    return 0


if __name__ == "__main__":
    sys.exit(main())
