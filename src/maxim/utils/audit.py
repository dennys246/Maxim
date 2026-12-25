"""Architecture audit: verify layer ownership and one-way dependency rules.

Two halves:

1. ``audit_architecture()`` scans ``src/maxim/`` for imports that cross a
   forbidden layer boundary (``LAYER_RULES``) and reports each as an
   :class:`AuditViolation`, tagged with the *scope* of the import — module
   level, function-local, or under ``if TYPE_CHECKING:``.
2. ``compare_to_baseline()`` diffs those findings against the committed,
   reviewed accepted-debt baseline (``architecture_baseline.json``, next to
   this file). The baseline is what makes the audit a regression gate instead
   of a permanently-red report (bugs ledger D19): CI fails on any finding that
   is not in the baseline, on any baseline entry that no longer matches the
   code (stale — the baseline must shrink with the debt), and on any entry
   whose disposition is still ``UNREVIEWED``.

Baseline entries are keyed by ``file::imported_module::scope`` with a count
AND the accepted symbol set, never by line number — line numbers drift on
every unrelated edit. The same import escalating from ``type-checking`` to
``module`` scope therefore reads as a NEW finding, and so does widening an
accepted ``from X import a`` to ``from X import a, b``: both are added debt.
A symbol no longer imported makes the entry stale, like a dropped occurrence.

``from maxim import tools`` and relative forms (``from .. import tools``) are
resolved to the canonical ``maxim.<layer>...`` module and checked per imported
name, so an accepted edge has one key whether written absolute or relative.
Dynamic imports (``importlib.import_module``, ``__import__``) are out of scope
by design. A bare ``import maxim.agents.bus`` records the module path as its
only symbol, which accepts every attribute — accepted debt should be written
``from X import name`` so the symbol check has teeth.

The baseline is a checked-in review artifact shipped as package data, not
runtime persistence: it is versioned by ``baseline_format_version`` (like
``console/contract_surface.json``), not by the ``_format_version`` stamp that
``utils/format_version.py`` puts on files Maxim writes at runtime.

Scope detection is conservative in the runtime direction: ``if TYPE_CHECKING
and X:`` (a BoolOp test) and the ``else`` branch of ``if not TYPE_CHECKING:``
are both reported as ``module`` scope. Over-reporting a typing edge as runtime
is the safe failure; none of those shapes exist in ``src/maxim/`` today.
"""

from __future__ import annotations

import ast
import functools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASELINE_PATH = Path(__file__).with_name("architecture_baseline.json")
BASELINE_FORMAT_VERSION = 1

SCOPE_MODULE = "module"
SCOPE_FUNCTION_LOCAL = "function-local"
SCOPE_TYPE_CHECKING = "type-checking"
SCOPES = (SCOPE_MODULE, SCOPE_FUNCTION_LOCAL, SCOPE_TYPE_CHECKING)

DISPOSITION_ACCEPTED = "accepted"
DISPOSITION_TYPING_ONLY = "typing-only"
DISPOSITION_UNREVIEWED = "UNREVIEWED"
REVIEWED_DISPOSITIONS = (DISPOSITION_ACCEPTED, DISPOSITION_TYPING_ONLY)


@dataclass(frozen=True)
class AuditViolation:
    """A single architecture rule violation.

    Runtime-ephemeral (never persisted or sent over a wire): the committed
    baseline is its own JSON shape, rendered by :func:`render_baseline`.
    ``scope`` defaults to ``"module"`` so pre-existing constructors keep working.
    """

    file: str
    line: int
    layer: str
    imported_module: str
    rule: str  # e.g., "agents must_not_import tools"
    scope: str = SCOPE_MODULE
    names: tuple[str, ...] = ()  # imported symbols (``from X import a, b`` → ("a", "b"))

    @property
    def baseline_key(self) -> str:
        return baseline_key(self.file, self.imported_module, self.scope)


@dataclass(frozen=True)
class BaselineEntry:
    """One reviewed accepted-debt finding from ``architecture_baseline.json``.

    In-memory form of a checked-in record. Forward-compat lives in
    :func:`parse_baseline`, not here: unknown keys are ignored, ``rationale``
    defaults, and the document is gated on ``baseline_format_version``.
    """

    file: str
    imported_module: str
    rule: str
    scope: str
    count: int
    disposition: str
    symbols: tuple[str, ...] = ()
    rationale: str = ""

    @property
    def key(self) -> str:
        return baseline_key(self.file, self.imported_module, self.scope)

    @property
    def is_reviewed(self) -> bool:
        return self.disposition in REVIEWED_DISPOSITIONS and bool(self.rationale.strip())


@dataclass(frozen=True)
class StaleEntry:
    """A baseline entry the code no longer justifies (runtime-ephemeral)."""

    entry: BaselineEntry
    live_count: int
    missing_symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class BaselineDiff:
    """Result of comparing live findings against the baseline (runtime-ephemeral).

    ``added``: findings with no baseline entry, in excess of an entry's count,
    or importing a symbol the entry does not accept. ``stale``: baseline
    entries with fewer live findings than their count or listing symbols no
    longer imported (the debt shrank — tighten the baseline). ``unreviewed``:
    entries still carrying the ``UNREVIEWED`` disposition or no rationale.
    """

    added: tuple[AuditViolation, ...] = ()
    stale: tuple[StaleEntry, ...] = ()
    unreviewed: tuple[BaselineEntry, ...] = ()
    accepted_count: int = 0
    baseline_entry_count: int = 0

    @property
    def ok(self) -> bool:
        return not (self.added or self.stale or self.unreviewed)


def baseline_key(file: str, imported_module: str, scope: str) -> str:
    return f"{file}::{imported_module}::{scope}"


# The canonical bio list (B2 #1352): the packages and modules that carry Maxim's bio stack (the memory systems and
# their retrieval, learned state, the bio bridges, attention and spatial memory, the adaptive planner, the circadian
# index). The bare-LLM floor arm (``baselines``) and the shared turn policy (``turn``) deny it statically below, and
# the import-closure tests derive their lists from it, so the guards cannot drift (``test_loop_intake_bio_free.py``,
# ``test_turn_bio_free.py``, the router isolation test in ``test_router_prompt_cache_split.py``). An entry is a
# package or a dotted module under ``maxim``, matched on a module boundary. ``time`` is split because
# ``time.agent_time`` (the clock and perceived-time ports, no state) is world plumbing the prompt's calendar line
# needs, while the SCN, the oscillator and the temporal signatures are the bio index. ``maxim/time/__init__``
# re-exports them lazily (owner D7, the pymaxim API), and ``_check_file`` judges a name the package's ``_LAZY`` table
# lists by the leaf it loads, so ``from maxim.time import SCN`` is flagged as ``time.scn``. ``math`` is whole: its
# ``__init__`` loads ``math.angular_gyrus`` (a ``MemoryLayer``) eagerly, so any ``maxim.math`` import loads the memory
# stack.
# ``energy`` is left out on purpose: it records resource spend (LLM tokens, compute time) and imports no bio module;
# what is learned from it is learned in ``decisions`` (the NAc), which is listed, and the bare arm's roster drops its
# ``energy_status`` tool anyway (D3).
BIO_LAYERS: tuple[str, ...] = (
    "memory",
    "decisions",
    "embodiment",
    "harm",
    "default_network",
    "salience",
    "imagination",
    "integration",
    "reactions",
    "proprioception",
    "similarity",
    "hivemind",
    "spatial",
    "attention",
    "bridges",
    "retrieval",
    "planning",
    "math",
    "time.scn",
    "time.oscillator",
    "time.temporal_signature",
    "time.temporal_event",
    "time.circadian",
)

# ``must_not_import`` entries are a package (``tools``) or a dotted module under it (``time.scn``), matched on a module
# boundary. ``may_import`` (B2 #1352, owner D2/D6) names the dotted modules a layer may import although their package
# is denied; an ``ImportFrom`` of the denied package itself is then judged per imported name, so
# ``from maxim.runtime import tool_dispatch`` passes and ``from maxim.runtime import loop_state`` does not.
LAYER_RULES: dict[str, dict[str, list[str]]] = {
    "agents": {
        "must_not_import": ["tools", "environment", "hardware", "conscience", "runtime", "devices"],
    },
    "planning": {
        "must_not_import": ["tools", "environment", "hardware", "runtime", "devices"],
    },
    "environment": {
        "must_not_import": ["tools", "hardware"],
    },
    "tools": {
        "must_not_import": ["agents", "planning", "environment", "runtime", "conscience", "devices"],
    },
    "memory": {
        "must_not_import": ["agents", "planning", "tools", "environment", "runtime", "devices"],
    },
    "runtime": {
        "must_not_import": ["conscience", "devices"],
    },
    "skills": {
        "must_not_import": ["agents", "planning", "runtime", "conscience"],
    },
    "bridges": {
        "must_not_import": ["agents", "planning", "tools", "runtime", "conscience", "devices"],
    },
    # #1499 (Architecture scoped S1): the motion types (MotionOutcome, and PR 2's
    # MotionTicket) live in hardware/, so the controller never reaches up into
    # the runtime that drives it.
    "hardware": {
        "must_not_import": ["embodied_runtime", "tools", "runtime", "agents", "planning", "devices"],
    },
    # #1806 §3b (b): the embodied runtime may use hardware/, never the operator verbs in maxim.devices (its write
    # verbs are operator writers, D10). #1808 will add devices -> embodied_runtime, never the reverse.
    "embodied_runtime": {
        "must_not_import": ["devices"],
    },
    # #1806 §3b (c): the device library depends on no CLI, console or agent layer, so the library is usable without
    # the CLI. embodied_runtime is left off for #1808. Rules match the first segment exactly, so every cli* module is
    # named (review 1d-ii A1); the transitive half, lazy imports included, is test_1806_devices_import_closure.py.
    "devices": {
        "must_not_import": [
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
        ],
    },
    # #1315 §1A.3: the observer (maxim.advisor) composes a sealed executor and a closed backend, never the agent,
    # memory or network layers. runtime.agent_loop cannot be fenced here (the observer needs runtime.executor, and
    # rules match the first segment only); test_advisor_gate.py::test_import_closure enforces that one.
    "advisor": {
        "must_not_import": ["agents", "memory", "default_network", "comms", "hivemind", "peer", "mesh", "tunnel"],
    },
    # B2 #1352 (baseline_floors.md §Guards, owner Q5 widened by D6): the bare-LLM floor arm runs no bio stack and no
    # Maxim scaffolding. Its three exceptions are the execution seam it shares with the AUT (#1150) and the
    # autonomy gate that seam calls unguarded. The transitive half is the subprocess ``sys.modules`` check.
    "baselines": {
        "must_not_import": [*BIO_LAYERS, "runtime", "agents"],
        "may_import": ["runtime.tool_dispatch", "runtime.executor", "agents.autonomy"],
    },
    # B2 #1352: the turn policy both loops share. No exception: it may not reach back into the AUT's scaffolding
    # (``runtime.loop_state`` and friends), which the bio-only ``sys.modules`` check would miss.
    "turn": {
        "must_not_import": [*BIO_LAYERS, "runtime", "agents"],
    },
}


def audit_architecture(src_root: str | Path | None = None) -> list[AuditViolation]:
    """Scan src/maxim/ for layer dependency violations.

    Returns list of violations found. Empty list means all rules pass.
    """
    if src_root is None:
        # Find src/maxim/ relative to this file
        src_root = Path(__file__).resolve().parent.parent  # src/maxim/
    src_root = Path(src_root)

    violations: list[AuditViolation] = []

    for layer, rules in LAYER_RULES.items():
        layer_dir = src_root / layer
        if not layer_dir.is_dir():
            continue

        forbidden = rules.get("must_not_import", [])
        if not forbidden:
            continue
        may_import = tuple(rules.get("may_import", []))

        for py_file in sorted(layer_dir.rglob("*.py")):
            file_violations = _check_file(py_file, layer, forbidden, src_root, may_import=may_import)
            violations.extend(file_violations)

    return violations


def _is_type_checking_test(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _iter_imports_with_scope(tree: ast.AST):
    """Yield ``(import_node, scope)`` for every import in the tree.

    Scope is determined by the innermost enclosing construct: an
    ``if TYPE_CHECKING:`` body wins over a function body, so a typing-only
    import inside a function is still ``type-checking``.
    """
    stack: list[tuple[ast.AST, str]] = [(tree, SCOPE_MODULE)]
    while stack:
        node, scope = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                yield child, scope
                continue
            child_scope = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and scope != SCOPE_TYPE_CHECKING:
                child_scope = SCOPE_FUNCTION_LOCAL
            elif isinstance(child, ast.If) and _is_type_checking_test(child.test):
                # Only the ``if`` body is typing-only; the ``else`` branch is real.
                stack.append((_BodyOnly(child.orelse), scope))
                stack.append((_BodyOnly(child.body), SCOPE_TYPE_CHECKING))
                continue
            stack.append((child, child_scope))


class _BodyOnly(ast.AST):
    """Wrapper so ``ast.iter_child_nodes`` walks just one branch of an ``if``."""

    _fields = ("body",)

    def __init__(self, body: list[ast.stmt]):
        super().__init__()
        self.body = body


def _check_file(
    file_path: Path,
    layer: str,
    forbidden_layers: list[str],
    src_root: Path,
    *,
    may_import: tuple[str, ...] = (),
) -> list[AuditViolation]:
    """Check a single Python file for forbidden imports (``may_import``: see ``LAYER_RULES``)."""
    violations = []
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (SyntaxError, UnicodeDecodeError):
        return []

    rel_path = str(file_path.relative_to(src_root.parent))  # Relative to src/
    # Dotted package of this file relative to the maxim package root, for
    # resolving relative imports: memory/foo.py → ["memory"]; memory/__init__.py → ["memory"].
    # (dropping the last part covers both cases: the module name, or ``__init__``).
    package_parts = list(file_path.relative_to(src_root).with_suffix("").parts)[:-1]

    for node, scope in _iter_imports_with_scope(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                violation = _check_import_name(
                    alias.name,
                    layer,
                    forbidden_layers,
                    rel_path,
                    node.lineno,
                    scope,
                    names=(alias.name,),
                    may_import=may_import,
                )
                if violation:
                    violations.append(violation)

        elif isinstance(node, ast.ImportFrom):
            module = _resolve_from_module(node, package_parts)
            names = tuple(alias.name for alias in node.names)
            violation = (
                _check_import_name(
                    module, layer, forbidden_layers, rel_path, node.lineno, scope, names=names, may_import=may_import
                )
                if module
                else None
            )
            if violation and not _opens_allowed(module, may_import):
                violations.append(violation)
                continue
            # ``from maxim import tools`` / ``from .. import tools``: the layer is
            # the imported NAME, not the module. One violation per offending name.
            # A name the package loads lazily (its ``__init__``'s ``_LAZY`` table) is judged by the leaf module it
            # resolves to (B2 #1352, D7): ``from maxim.time import SCN`` imports ``maxim.time.scn``.
            # A star import of such a package loads every name its ``__all__`` names, so it is judged by every leaf
            # the table maps to (delta round 2).
            lazy = _lazy_table(src_root, module) if module else {}
            for alias in node.names:
                if alias.name == "*" and lazy:
                    candidates = sorted(set(lazy.values()))
                else:
                    candidates = [lazy.get(alias.name) or (f"{module}.{alias.name}" if module else alias.name)]
                for candidate in candidates:
                    violation = _check_import_name(
                        candidate,
                        layer,
                        forbidden_layers,
                        rel_path,
                        node.lineno,
                        scope,
                        names=(alias.name,),
                        may_import=may_import,
                    )
                    if violation:
                        violations.append(violation)

    if DEVICES_LAYER in forbidden_layers:
        violations.extend(_devices_access_violations(tree, layer, rel_path, package_parts))
    violations.sort(key=lambda v: v.line)
    return violations


# #1806 §3b (d): the paths into maxim.devices that are not a static import, flagged receiver-agnostically in every
# layer that bans it (v6 D4-1, delta-5 D5-1..D5-3). No alias table, so no scope tracking to get wrong. Residual,
# stated: a COMPUTED name (``getattr(maxim, "dev" + "ices")``).
DEVICES_LAYER = "devices"
DEVICES_ACCESS_MARKER = "lazy access"


def _names_devices(text: str) -> bool:
    return text in ("devices", ".devices") or text.startswith(("maxim.devices", ".devices"))


def _devices_access_violations(
    tree: ast.AST, layer: str, rel_path: str, package_parts: list[str]
) -> list[AuditViolation]:
    """``<any>.devices`` loaded, ``from maxim import *`` (any spelling), and any string naming ``maxim.devices``."""
    found: list[AuditViolation] = []
    for node in ast.walk(tree):
        what = None
        if isinstance(node, ast.Attribute) and node.attr == DEVICES_LAYER and isinstance(node.ctx, ast.Load):
            what = ".devices"
        elif (
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "*" for alias in node.names)
            and _resolve_from_module(node, package_parts) == "maxim"
        ):
            what = "*"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _names_devices(node.value):
            what = node.value
        if what is not None:
            found.append(
                AuditViolation(
                    file=rel_path,
                    line=getattr(node, "lineno", 0),
                    layer=layer,
                    imported_module="maxim.devices",
                    rule=f"{layer} must_not_import {DEVICES_LAYER} ({DEVICES_ACCESS_MARKER})",
                    scope=SCOPE_MODULE,
                    names=(what,),
                )
            )
    return found


ROBOTS_WRITER = "write_robots_config"
# The only src/ modules that may name the robots.yaml writer (#1806 D10, approach note §3b (a)): the operator verbs and
# this rule. Its definition in hardware/config.py is not a reference (a ``def`` is not flagged), so that file is NOT
# allowed: select_robot and resolve_robot_connection live beside it (review 2-i delta D1). Paths are relative to
# src/maxim/.
ROBOTS_WRITER_ALLOWED = frozenset({"devices/_write.py", "utils/audit.py"})


def robots_writer_violations(src_root: str | Path | None = None) -> list[AuditViolation]:
    """Every reference to ``write_robots_config`` in ``src/maxim`` outside :data:`ROBOTS_WRITER_ALLOWED`.

    C2 for robots.yaml (#1806 PR 2-i): the writer lives in ``hardware/``, which the agent-reachable layers may
    import, so this is what keeps runtime code from writing the operator's registry. An AST rule, not a grep, so no
    spelling escapes it: a call, a bare or attribute reference (``f = config.write_robots_config``,
    ``partial(config.write_robots_config, ...)``), an import of the name (aliased, multi-line, relative), or a string
    naming it (``getattr``; docstrings are prose, not references). A computed name stays a stated residual. Scans
    every module, not only the ``LAYER_RULES`` layers.
    """
    if src_root is None:
        src_root = Path(__file__).resolve().parent.parent
    src_root = Path(src_root)
    found: list[AuditViolation] = []
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root).as_posix()
        if rel in ROBOTS_WRITER_ALLOWED:
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, SyntaxError, UnicodeDecodeError) as e:
            found.append(AuditViolation(rel, 0, "robots_writer", "?", f"unparseable, so unaudited ({e})"))
            continue
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if id(node) in docstrings:
                continue
            hit = (
                (isinstance(node, ast.Name) and node.id == ROBOTS_WRITER)
                or (isinstance(node, ast.Attribute) and node.attr == ROBOTS_WRITER)
                or (isinstance(node, ast.alias) and node.name.split(".")[-1] == ROBOTS_WRITER)
                or (isinstance(node, ast.Constant) and isinstance(node.value, str) and ROBOTS_WRITER in node.value)
            )
            if hit:
                found.append(
                    AuditViolation(
                        file=rel,
                        line=getattr(node, "lineno", 0),
                        layer=rel.split("/")[0],
                        imported_module="maxim.hardware.config",
                        rule=f"only {sorted(ROBOTS_WRITER_ALLOWED)} may name {ROBOTS_WRITER} (#1806 D10)",
                        names=(ROBOTS_WRITER,),
                    )
                )
    return found


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """``id()`` of every module, class and function docstring constant in ``tree``."""
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                found.add(id(first.value))
    return found


ADVERTISED_REVEAL = "reveal_advertised_text"
ADVERTISED_MANGLED = "_Advertised__"
ADVERTISED_CLASS = "Advertised"
# The only src/ modules that may reveal advertised mDNS text (#1806 PR 3, owner D37; M106's discovery half): the
# operator's display and --json, the type's own module, and this rule (which names what it looks for). Relative to
# src/maxim/; scripts/ is scanned with no exceptions.
ADVERTISED_REVEAL_ALLOWED = frozenset({"cli_device.py", "hardware/reachy/discovery.py", "utils/audit.py"})


def advertised_reveal_violations(
    src_root: str | Path | None = None, *, allowed: frozenset[str] = ADVERTISED_REVEAL_ALLOWED
) -> list[AuditViolation]:
    """Every way to reach an ``Advertised`` value's text outside :data:`ADVERTISED_REVEAL_ALLOWED` (D37).

    ``hardware/reachy/discovery.py::Advertised`` formats as ``<advertised>`` everywhere, so advertised text reaches
    a log, an exception or a prompt only through its one reader. Flagged: a ``reveal_advertised_text`` name,
    attribute or import (aliased, relative); any string constant containing that name or starting with
    ``_Advertised__`` (``getattr``, ``operator.methodcaller``/``attrgetter``); any ``_Advertised__`` name or
    attribute (the slot); and any other ``class Advertised``, inside which ``self.__text`` would mangle into the
    slot. Docstrings are prose. Residuals, caught only in review: a computed name (``getattr(x, "reveal_" + ...)``),
    and ``object.__getattribute__``/``__class__``/``gc`` tricks. Scans every module.
    """
    if src_root is None:
        src_root = Path(__file__).resolve().parent.parent
    src_root = Path(src_root)
    found: list[AuditViolation] = []
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root).as_posix()
        if rel in allowed:
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, SyntaxError, UnicodeDecodeError) as e:
            found.append(AuditViolation(rel, 0, "advertised", "?", f"unparseable, so unaudited ({e})"))
            continue
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if id(node) in docstrings:
                continue
            what = _advertised_reach(node)
            if what is not None:
                found.append(
                    AuditViolation(
                        file=rel,
                        line=getattr(node, "lineno", 0),
                        layer=rel.split("/")[0],
                        imported_module="maxim.hardware.reachy.discovery",
                        rule=f"only {sorted(allowed)} may reveal advertised text (#1806 D37, M106)",
                        names=(what,),
                    )
                )
    return found


def _is_advertised_name(text: str) -> bool:
    return text == ADVERTISED_REVEAL or text.startswith(ADVERTISED_MANGLED)


def _advertised_reach(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name) and _is_advertised_name(node.id):
        return node.id
    if isinstance(node, ast.Attribute) and _is_advertised_name(node.attr):
        return node.attr
    if isinstance(node, ast.alias) and any(
        _is_advertised_name(n) for n in (node.name.split(".")[-1], node.asname or "")
    ):
        return node.name
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if ADVERTISED_REVEAL in node.value or node.value.startswith(ADVERTISED_MANGLED):
            return node.value[:60]
    if isinstance(node, ast.ClassDef) and node.name == ADVERTISED_CLASS:
        return f"class {ADVERTISED_CLASS}"
    return None


# The second layer of M106's discovery half (#1806 PR 3, D37 "second layer"): who may import the discovery module and
# the operator verbs at all. Exact paths relative to src/maxim/. ``maxim/__init__.py`` holds the lazy ``devices``
# entry and this module names them, as strings only.
DISCOVERY_GUARDED = ("maxim.hardware.reachy.discovery", "maxim.devices")
DISCOVERY_IMPORTERS = frozenset({"devices/__init__.py", "devices/_read.py", "devices/_write.py", "cli_device.py"})
DISCOVERY_NAMERS = frozenset({"__init__.py", "utils/audit.py"})
# What the rest of maxim may take from cli_device (cli.py's dispatch): the CLI entry points only, never a helper that
# could hand on a report.
CLI_DEVICE_SURFACE = frozenset(
    {"run_device_subcommand", "run_connect_subcommand", "run_discover_subcommand", "plan_embody"}
)


def _guarded(module: str) -> str | None:
    for root in DISCOVERY_GUARDED:
        if module == root or module.startswith(root + "."):
            return root
    return None


def discovery_importer_violations(src_root: str | Path | None = None) -> list[AuditViolation]:
    """Every reference to the discovery module or ``maxim.devices`` outside the exact importer allowlist, and every
    use of ``cli_device`` beyond its pinned entry points (D37's second layer).

    Flagged outside :data:`DISCOVERY_IMPORTERS`: an import of ``maxim.hardware.reachy.discovery`` or
    ``maxim.devices*`` (absolute, relative, ``from maxim import devices``, ``from maxim.hardware.reachy import
    discovery``, ``from maxim import *``); a ``.devices``/``.discovery`` attribute load (``maxim.devices``, a report's
    ``.devices``); and, outside :data:`DISCOVERY_NAMERS` too, a string naming either module. Outside ``cli_device.py``
    itself: an import of ``cli_device`` as a module object, or of a name not in :data:`CLI_DEVICE_SURFACE`. The
    ``Advertised`` type is the first layer (:func:`advertised_reveal_violations`); a value passed on at run time is
    that layer's to stop. Scans every module. The attribute rule is receiver-agnostic on purpose (fail-closed): a
    future, unrelated ``x.devices`` or ``x.discovery`` anywhere is flagged too, so rename it or extend the allowlist
    with a reason.
    """
    if src_root is None:
        src_root = Path(__file__).resolve().parent.parent
    src_root = Path(src_root)
    found: list[AuditViolation] = []
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root).as_posix()
        if rel in DISCOVERY_IMPORTERS:
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, SyntaxError, UnicodeDecodeError) as e:
            found.append(AuditViolation(rel, 0, "discovery", "?", f"unparseable, so unaudited ({e})"))
            continue
        package_parts = list(Path(rel).parent.parts)
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if id(node) in docstrings:
                continue
            for what in _discovery_reach(node, rel, package_parts):
                found.append(
                    AuditViolation(
                        file=rel,
                        line=getattr(node, "lineno", 0),
                        layer=rel.split("/")[0],
                        imported_module=what[0],
                        rule=f"{what[0]} is reached only from {sorted(DISCOVERY_IMPORTERS)} (#1806 D37)",
                        names=(what[1],),
                    )
                )
    return found


def _discovery_reach(node: ast.AST, rel: str, package_parts: list[str]) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = _guarded(alias.name)
            if root is not None:
                hits.append((root, alias.name))
            elif alias.name == "maxim.cli_device" and rel != "cli_device.py":
                hits.append(("maxim.cli_device", "module object"))
    elif isinstance(node, ast.ImportFrom):
        module = _resolve_from_module(node, package_parts)
        root = _guarded(module)
        for alias in node.names:
            full = f"{module}.{alias.name}" if module else alias.name
            if root is not None or _guarded(full) is not None:
                hits.append((root or str(_guarded(full)), alias.name))
            elif alias.name == "*" and module in ("maxim", "maxim.hardware.reachy"):
                hits.append((module, "*"))
            elif module == "maxim.cli_device" and alias.name not in CLI_DEVICE_SURFACE and rel != "cli_device.py":
                hits.append(("maxim.cli_device", alias.name))
            elif full == "maxim.cli_device" and rel != "cli_device.py":
                hits.append(("maxim.cli_device", "module object"))
    elif isinstance(node, ast.Attribute) and node.attr in ("devices", "discovery") and isinstance(node.ctx, ast.Load):
        hits.append((DISCOVERY_GUARDED[0] if node.attr == "discovery" else DISCOVERY_GUARDED[1], f".{node.attr}"))
    elif isinstance(node, ast.Constant) and isinstance(node.value, str) and rel not in DISCOVERY_NAMERS:
        if any(module in node.value for module in DISCOVERY_GUARDED) or "reachy.discovery" in node.value:
            hits.append(("string", node.value[:60]))
    return hits


def _resolve_from_module(node: ast.ImportFrom, package_parts: list[str]) -> str:
    """Absolute dotted module for an ``ImportFrom``, relative to the maxim package root.

    Relative imports resolve against ``package_parts`` (the file's package):
    ``from . import x`` in ``memory/foo.py`` → ``"memory"``; ``from .. import
    tools`` → ``""`` (package root, so the names are checked directly).
    Absolute imports are returned unchanged. A relative import deeper than the
    package root (an ``ImportError`` at runtime) clamps to the root and is
    still checked — over-reporting dead code is the safe direction.
    """
    if node.level == 0:
        return node.module or ""
    base = package_parts[: max(0, len(package_parts) - (node.level - 1))]
    if node.module:
        base = base + node.module.split(".")
    # Canonical ``maxim.``-prefixed form so absolute and relative spellings of
    # the same edge share one baseline key.
    return ".".join(["maxim", *base]) if base else "maxim"


_ALL_TARGETS: frozenset[str] = frozenset(t for rules in LAYER_RULES.values() for t in rules["must_not_import"])


def _layer_path(import_name: str) -> str | None:
    """``maxim.time.scn.SCN`` / ``tools.base`` → ``"time.scn.SCN"`` / ``"tools.base"``: the dotted path under ``maxim``.

    A bare absolute name (no ``maxim.`` prefix) is read as a layer when its first segment names one, but never when it
    is a standard-library module: ``import math`` and ``import time`` are the stdlib, not ``maxim.math`` or
    ``maxim.time`` (relative imports are already resolved to ``maxim.*`` by ``_resolve_from_module``)."""
    parts = import_name.split(".")
    if parts[0] == "maxim":
        parts = parts[1:]
    elif parts[0] in sys.stdlib_module_names or (parts[0] not in LAYER_RULES and parts[0] not in _ALL_TARGETS):
        return None
    return ".".join(parts) or None


LAZY_TABLE_NAME = "_LAZY"


@functools.lru_cache(maxsize=256)
def _parse_lazy_table(init_path: Path) -> dict[str, str]:
    """The ``_LAZY`` dict literal at module level in a package ``__init__`` (name -> dotted module), read statically.

    Only string-to-string entries of a literal count; anything else (no file, no table, a computed table) is empty.
    The package is never imported: an audit of ``src/`` must not run its code."""
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == LAZY_TABLE_NAME for t in targets):
            continue
        if not isinstance(value, ast.Dict):
            return {}
        return {
            k.value: v.value
            for k, v in zip(value.keys, value.values, strict=True)
            if isinstance(k, ast.Constant)
            and isinstance(k.value, str)
            and isinstance(v, ast.Constant)
            and isinstance(v.value, str)
        }
    return {}


def _lazy_table(src_root: Path, module: str) -> dict[str, str]:
    """The lazy re-export table of the ``maxim`` package ``module`` names (``maxim.time`` -> ``time/__init__.py``'s
    ``_LAZY``), so an ``ImportFrom`` of a lazily re-exported name is judged by the leaf it loads. Stated residual: an
    attribute read through the package (``import maxim.time`` then ``maxim.time.SCN``) is not an import and is not
    seen, like every attribute path except ``.devices``."""
    path = _layer_path(module)
    if path is None or module.split(".")[0] != "maxim":
        return {}
    return _parse_lazy_table(src_root.joinpath(*path.split("."), "__init__.py"))


def _on_boundary(path: str, entry: str) -> bool:
    return path == entry or path.startswith(entry + ".")


def _forbidden_entry(import_name: str, forbidden_layers: list[str]) -> str | None:
    """The ``must_not_import`` entry ``import_name`` falls under, matched on a module boundary."""
    path = _layer_path(import_name)
    if path is None:
        return None
    return next((entry for entry in forbidden_layers if _on_boundary(path, entry)), None)


def _opens_allowed(module: str | None, may_import: tuple[str, ...]) -> bool:
    """True when ``from <module> import ...`` could name a ``may_import`` module, so its names decide, not the package."""
    path = _layer_path(module) if module else None
    return path is not None and any(entry.startswith(path + ".") for entry in may_import)


def _check_import_name(
    import_name: str,
    layer: str,
    forbidden_layers: list[str],
    file_path: str,
    line: int,
    scope: str = SCOPE_MODULE,
    names: tuple[str, ...] = (),
    may_import: tuple[str, ...] = (),
) -> AuditViolation | None:
    """Check if an import name violates layer rules (``may_import`` modules, on a module boundary, are exempt)."""
    target = _forbidden_entry(import_name, forbidden_layers)
    path = _layer_path(import_name)
    if target is not None and path is not None and any(_on_boundary(path, entry) for entry in may_import):
        return None
    if target is not None:
        return AuditViolation(
            file=file_path,
            line=line,
            layer=layer,
            imported_module=import_name,
            rule=f"{layer} must_not_import {target}",
            scope=scope,
            names=names,
        )
    return None


# ── Baseline ──────────────────────────────────────────────────────────────


class BaselineFormatError(ValueError):
    """The baseline file is malformed (wrong version, duplicate key, bad scope)."""


def load_baseline(path: str | Path = BASELINE_PATH) -> dict[str, BaselineEntry]:
    """Load ``architecture_baseline.json`` → ``{key: BaselineEntry}``.

    Raises :class:`FileNotFoundError` if absent and :class:`BaselineFormatError`
    on a malformed file — never returns a partial baseline.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BaselineFormatError(f"architecture baseline: invalid JSON at {path}: {exc}") from exc
    return parse_baseline(data)


def parse_baseline(data: Any) -> dict[str, BaselineEntry]:
    if not isinstance(data, dict) or data.get("baseline_format_version") != BASELINE_FORMAT_VERSION:
        raise BaselineFormatError(
            f"architecture baseline: expected baseline_format_version={BASELINE_FORMAT_VERSION}, "
            f"got {data.get('baseline_format_version') if isinstance(data, dict) else type(data).__name__}"
        )
    entries: dict[str, BaselineEntry] = {}
    raw_entries = data.get("entries", [])
    if not isinstance(raw_entries, list):
        raise BaselineFormatError(f"architecture baseline: 'entries' must be a list, got {type(raw_entries).__name__}")
    for raw in raw_entries:
        if not isinstance(raw, dict):
            raise BaselineFormatError(f"architecture baseline: bad entry {raw!r}: not an object")
        if not isinstance(raw.get("symbols"), list) or not raw["symbols"]:
            raise BaselineFormatError(
                f"architecture baseline: 'symbols' must be a non-empty list in entry {raw.get('file')!r} → {raw.get('imported_module')!r}"
            )
        try:
            entry = BaselineEntry(
                file=str(raw["file"]),
                imported_module=str(raw["imported_module"]),
                rule=str(raw["rule"]),
                scope=str(raw["scope"]),
                count=int(raw["count"]),
                disposition=str(raw["disposition"]),
                symbols=tuple(sorted(str(n) for n in raw["symbols"])),
                rationale=str(raw.get("rationale", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BaselineFormatError(f"architecture baseline: bad entry {raw!r}: {exc}") from exc
        if entry.scope not in SCOPES:
            raise BaselineFormatError(f"architecture baseline: unknown scope {entry.scope!r} in {entry.key}")
        if entry.count < 1:
            raise BaselineFormatError(f"architecture baseline: count must be >= 1 in {entry.key}")
        if (entry.disposition == DISPOSITION_TYPING_ONLY) != (entry.scope == SCOPE_TYPE_CHECKING):
            raise BaselineFormatError(
                f"architecture baseline: disposition {entry.disposition!r} does not match scope "
                f"{entry.scope!r} in {entry.key} (typing-only <=> type-checking scope)"
            )
        if entry.key in entries:
            raise BaselineFormatError(f"architecture baseline: duplicate key {entry.key}")
        entries[entry.key] = entry
    return entries


def compare_to_baseline(
    violations: list[AuditViolation],
    baseline: dict[str, BaselineEntry],
) -> BaselineDiff:
    """Diff live findings against the reviewed baseline (see :class:`BaselineDiff`)."""
    by_key: dict[str, list[AuditViolation]] = {}
    for v in violations:
        by_key.setdefault(v.baseline_key, []).append(v)

    added: list[AuditViolation] = []
    accepted = 0
    for key, live in by_key.items():
        entry = baseline.get(key)
        allowed = entry.count if entry else 0
        accepted_symbols = set(entry.symbols) if entry else set()
        # Occurrences whose symbols the review accepted fill the allowance first,
        # lowest line first; whatever is left over is the surplus. Every
        # occurrence is listed by key so a reviewer can find them all.
        live = sorted(live, key=lambda v: (not set(v.names) <= accepted_symbols, v.line))
        kept, surplus = live[:allowed], live[allowed:]
        added.extend(sorted(surplus, key=lambda v: v.line))
        # An accepted edge that now pulls in symbols the review never saw is
        # new debt even though the key and count are unchanged.
        widened = [v for v in kept if not set(v.names) <= accepted_symbols]
        added.extend(widened)
        accepted += len(kept) - len(widened)

    stale: list[StaleEntry] = []
    unreviewed: list[BaselineEntry] = []
    for key, entry in baseline.items():
        live = by_key.get(key, [])
        live_symbols = {n for v in live for n in v.names}
        missing = tuple(sorted(set(entry.symbols) - live_symbols))
        if len(live) < entry.count or missing:
            stale.append(StaleEntry(entry, len(live), missing))
        if not entry.is_reviewed:
            unreviewed.append(entry)

    return BaselineDiff(
        added=tuple(added),
        stale=tuple(stale),
        unreviewed=tuple(unreviewed),
        accepted_count=accepted,
        baseline_entry_count=len(baseline),
    )


def render_baseline(
    violations: list[AuditViolation],
    existing: dict[str, BaselineEntry] | None = None,
    *,
    reviewed: str = "",
    comment: str = "",
) -> dict[str, Any]:
    """Build a baseline document from live findings (there is no CLI writer — this
    is for tests and for maintainers regenerating the file by hand).

    Known keys keep their existing disposition/rationale; new keys enter as
    ``UNREVIEWED`` so the gate stays red until a human classifies them. The
    symbol set is always taken from the live code.
    """
    existing = existing or {}
    grouped: dict[str, list[AuditViolation]] = {}
    for v in violations:
        grouped.setdefault(v.baseline_key, []).append(v)
    entries = []
    for key in sorted(grouped):
        live = grouped[key]
        prior = existing.get(key)
        entries.append(
            {
                "file": live[0].file,
                "imported_module": live[0].imported_module,
                "rule": live[0].rule,
                "scope": live[0].scope,
                "count": len(live),
                "symbols": sorted({n for v in live for n in v.names}),
                "disposition": prior.disposition if prior else DISPOSITION_UNREVIEWED,
                "rationale": prior.rationale if prior else "",
            }
        )
    doc: dict[str, Any] = {}
    if comment:
        doc["_comment"] = comment
    doc.update(
        {
            "baseline_format_version": BASELINE_FORMAT_VERSION,
            "reviewed": reviewed,
            "entries": entries,
        }
    )
    return doc


def format_diff(diff: BaselineDiff, baseline_path: str | Path = BASELINE_PATH) -> str:
    """Human-readable report for the CLI and test failure messages."""
    lines = [
        f"Architecture audit: {diff.accepted_count} accepted-debt finding(s) across "
        f"{diff.baseline_entry_count} baseline entr{'y' if diff.baseline_entry_count == 1 else 'ies'} "
        f"({baseline_path})."
    ]
    if diff.added:
        lines.append(f"NEW (not in baseline) — {len(diff.added)}:")
        for v in diff.added:
            lines.append(
                f"  {v.file}:{v.line} — {v.rule} (from {v.imported_module} import {', '.join(v.names) or '*'}; scope={v.scope})"
            )
        lines.append(
            "  Fix the import, or — if it is deliberate accepted debt — add/extend the entry in the "
            "baseline (symbols, count) with a disposition and rationale."
        )
    if diff.stale:
        lines.append(f"STALE (baseline overstates the debt) — {len(diff.stale)}:")
        moved = {(v.imported_module, v.scope) for v in diff.added}
        for st in diff.stale:
            entry = st.entry
            detail = f"baseline count {entry.count}, live {st.live_count}"
            if st.missing_symbols:
                detail += f"; symbols no longer imported: {', '.join(st.missing_symbols)}"
            hint = (
                " (a NEW finding shares module+scope — a move? carry the rationale over)"
                if (entry.imported_module, entry.scope) in moved
                else ""
            )
            lines.append(f"  {entry.key}: {detail} — shrink or remove the entry{hint}")
    if diff.unreviewed:
        lines.append(f"UNREVIEWED — {len(diff.unreviewed)}:")
        for entry in diff.unreviewed:
            lines.append(
                f"  {entry.key}: disposition={entry.disposition!r}, rationale={'set' if entry.rationale.strip() else 'EMPTY'}"
            )
    if diff.ok:
        lines.append("No new, stale, or unreviewed findings.")
    return "\n".join(lines)
