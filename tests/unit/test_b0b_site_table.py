"""B0b's static guards over the sim's router wiring (docs/plans/baseline_floors_b0b_approach.md §3, §7: G7 and G8).

READ-ONLY over ``simulation/orchestrator.py``, ``simulation/tools.py`` and ``simulation/sim_aut_build.py`` (the run's
P1, moved there by the build_aut slice; the orchestrator line's fenced files are never edited for B0b): every check
parses source.

G8, the CLOSED SITE TABLE. A record can show which serial each dispatch used and the role its component bound; it
cannot show that a component bound to the narrator's role is really the world's. A narrator-side component pasted
into the AUT's path with the narrator's router AND ``role=NARRATOR`` stamps ``established``. So: in the scanned files,
every ``ast.Call`` that passes ``llm_router``, ``aut_router`` or ``self._llm_router`` as a direct argument (positional
or keyword) must be a ROW of :data:`ROWS` (its site, the router it is handed, and the role it binds) or an entry of
:data:`ALLOWLIST` (one per call site, with a reason; only a callee DEFINED in the scanned files, whose own body this scan
covers). A callee defined in any other module is a row with its bound role pinned, and a test below pins that binding
in the callee's own module (:data:`NARRATOR_CHAINS`). Every rebinding of those names outside a call's argument list
is enumerated (:data:`REBINDINGS`). A NO ROLE row ("LLM held, not called") is asserted mechanically: its class body
loads ``self._llm`` only in its own assignment.

G7, BYPASS REACHABILITY. ``agents/llm_agent.py``'s agents call ``backend.complete`` directly, so their calls have no
serial. No ``simulation/`` module may reach them: no reference to ``LLMAgent`` / ``ChatLLMAgent`` / ``TaskLLMAgent`` /
``maxim.agents.llm_agent``, and no ``BUILD_OWN`` (the sentinel that makes an ``ExecAgent`` build a ``ChatLLMAgent``).
``GenerateScenarioTool`` / ``generate_scenario`` take a router and a required ``role=`` (PR 1).
"""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
SIM = REPO / "src/maxim/simulation"
SCANNED = ("orchestrator.py", "tools.py", "sim_aut_build.py")  # sim_aut_build: P1, moved (the build_aut slice)
ROUTER_NAMES = frozenset({"llm_router", "aut_router"})

AUT, NARRATOR, NO_ROLE, SELF_ROLE = "CallRole.AUT", "CallRole.NARRATOR", "NO ROLE", "self._role"

# (file, enclosing qualname, callee, site) -> (router expression, role). ``site`` disambiguates two calls of one callee
# in one function: the assignment target the call's value feeds, the function a ``_as_sim_orchestrator`` call runs, or
# the keyword a router is passed as (``SimTail``, split by field). A row whose role is NARRATOR and whose callee lives
# in another module carries no ``role=`` at the call: its binding is pinned in that module (NARRATOR_CHAINS).
ROWS: dict[tuple[str, str, str, str], tuple[str, str]] = {
    ("sim_aut_build.py", "_aut_maxim_agent", "MaximAgent", "aut_agent"): ("aut_router", AUT),
    ("orchestrator.py", "_fear_gate_aut_executor", "FearAgent", "fear_agent"): ("aut_router", AUT),
    ("sim_aut_build.py", "_build_aut_llm", "LLMWorker", "aut_llm_worker"): ("aut_router", AUT),
    ("orchestrator.py", "start_simulation_mode", "EntityDesigner", "_aut_entity_designer"): ("aut_router", AUT),
    ("orchestrator.py", "start_simulation_mode", "SpawnSubSimulationTool", "spawn_tool"): ("aut_router", AUT),
    ("orchestrator.py", "start_simulation_mode", "MaximAgent", "orch_agent"): ("llm_router", NARRATOR),
    ("orchestrator.py", "start_simulation_mode", "LLMWorker", "orch_llm_worker"): ("llm_router", NARRATOR),
    ("orchestrator.py", "_register_narrator_sim_tools", "CheckCompletionTool", "orch_registry.register"): (
        "llm_router",
        NO_ROLE,
    ),
    ("orchestrator.py", "_register_narrator_sim_tools", "AnalyzeResultsTool", "orch_registry.register"): (
        "llm_router",
        NO_ROLE,
    ),
    # Callees in other modules (rule 2): NARRATOR, pinned in their own module below.
    ("orchestrator.py", "_generative_campaign", "_run_gen", "gen_result"): ("llm_router", NARRATOR),
    ("orchestrator.py", "_scene_manifest_pre_trigger", "generate_scene_manifest", "manifest_text"): (
        "llm_router",
        NARRATOR,
    ),
    ("orchestrator.py", "start_simulation_mode", "dict", "_dm_kwargs"): ("llm_router", NARRATOR),
    ("orchestrator.py", "start_simulation_mode", "_as_sim_orchestrator", "_run_fix"): ("llm_router", NARRATOR),
    # SimTail lives in sim_teardown.py: split by field (R5-N2), each consumer pinned in test_simtail_* below.
    ("orchestrator.py", "start_simulation_mode", "SimTail", "llm_router"): ("llm_router", NARRATOR),
    ("orchestrator.py", "start_simulation_mode", "SimTail", "aut_router"): ("aut_router", NO_ROLE),
    # The sub-sim tool's own constructions: ``role=self._role``, valid because its site row above is AUT.
    ("tools.py", "SpawnSubSimulationTool._run_sub_simulation", "MaximAgent", "sub_agent"): (
        "self._llm_router",
        SELF_ROLE,
    ),
    ("tools.py", "SpawnSubSimulationTool._run_sub_simulation", "FearAgent", "fear_agent"): (
        "self._llm_router",
        SELF_ROLE,
    ),
    ("tools.py", "SpawnSubSimulationTool._run_sub_simulation", "LLMWorker", "sub_worker"): (
        "self._llm_router",
        SELF_ROLE,
    ),
}
# The class whose own site row makes ``role=self._role`` an AUT binding (the SELF_ROLE rows' class).
SELF_ROLE_CLASSES = {"SpawnSubSimulationTool": ("orchestrator.py", "start_simulation_mode", "SpawnSubSimulationTool")}

# (file, enclosing qualname, callee) -> (the router expressions it is handed, in order; reason). Only callees DEFINED in the scanned files: their bodies are scanned
# too, so wherever the forwarded router reaches a construction, that construction is a row.
ALLOWLIST: dict[tuple[str, str, str], tuple[tuple[str, ...], str]] = {
    ("orchestrator.py", "start_simulation_mode", "_await_llm_ready_or_refuse"): (
        ("llm_router",),
        "readiness wait, attribute reads only",
    ),
    # the build_aut slice: start_simulation_mode's P1, moved to sim_aut_build.py (its calls follow it there)
    ("orchestrator.py", "start_simulation_mode", "build_aut"): (
        ("aut_router", "llm_router"),
        "builds the AUT (its rows are in sim_aut_build.py, which this scan covers)",
    ),
    ("sim_aut_build.py", "build_aut", "_aut_maxim_agent"): (
        ("aut_router",),
        "builds the AUT's MaximAgent (its row)",
    ),
    ("sim_aut_build.py", "build_aut", "_build_aut_llm"): (
        ("aut_router", "llm_router"),
        "warms the AUT's router and builds its LLMWorker (its row)",
    ),
    ("sim_aut_build.py", "build_aut", "SimAut"): (
        ("aut_router",),
        "the frozen bundle that hands the warmed AUT router back to the run (a field, no dispatch)",
    ),
    ("sim_aut_build.py", "_build_aut_llm", "_AutLlmParts"): (
        ("aut_router",),
        "the frozen bundle that hands the warmed AUT router back to build_aut (a field, no dispatch)",
    ),
    ("sim_aut_build.py", "_build_aut_llm", "_warm_aut_router"): (
        ("aut_router", "llm_router"),
        "warmup of the AUT's own build, no dispatch",
    ),
    ("orchestrator.py", "_build_aut_router", "_warm_aut_router"): (  # imported back from sim_aut_build.py
        ("aut_router", "llm_router"),
        "warmup of the AUT's own build, no dispatch",
    ),
    ("orchestrator.py", "_build_run_llms", "_build_aut_router"): (
        ("llm_router",),
        "builds the AUT's router (or shares the narrator's)",
    ),
    ("orchestrator.py", "start_simulation_mode", "_fear_gate_aut_executor"): (
        ("aut_router",),
        "builds the AUT's FearAgent (its row)",
    ),
    ("orchestrator.py", "start_simulation_mode", "_register_narrator_sim_tools"): (
        ("llm_router",),
        "the narrator's tools (their rows)",
    ),
    ("orchestrator.py", "start_simulation_mode", "_generative_campaign"): (
        ("llm_router",),
        "runs the generative campaign (its row)",
    ),
    ("orchestrator.py", "start_simulation_mode", "_scene_manifest_pre_trigger"): (
        ("llm_router",),
        "the manifest call (its row)",
    ),
    ("tools.py", "SpawnSubSimulationTool._run_sub_simulation", "_sub_loop_slot"): (
        ("self._llm_router",),
        "finds the run's run-evidence record by the router's serial (#1944 PR B2), no dispatch",
    ),
}

# Callees OUTSIDE the scanned files that a router is handed to, so rule 1's "the scan covers its body" cannot hold:
# (file, qualname, callee) -> (handed, module, attribute path, reason). Each is pinned instead by
# test_g8_external_callees_never_dispatch, which parses the callee's own body and refuses any call of a router method
# that reaches the dispatch.
EXTERNAL_ALLOWLIST: dict[tuple[str, str, str], tuple[tuple[str, ...], str, str, str]] = {
    ("orchestrator.py", "_build_run_llms", "record.bind_routers"): (
        ("llm_router", "aut_router"),
        "maxim.simulation.run_evidence",
        "RunEvidence.bind_routers",
        "binds the run's routers to its run-evidence record for the seal (#1944 PR B2); reads call_serial only",
    ),
}

# Every rebinding of a router name outside a call's argument list: (file, qualname, unparsed statement head).
REBINDINGS = {
    ("tools.py", "SpawnSubSimulationTool.__init__", "self._llm_router = llm_router"),
    # the build_aut slice: the warmed AUT router (``_warm_aut_router`` returns its argument) unpacked from its bundles
    ("orchestrator.py", "start_simulation_mode", "aut_router = aut.aut_router"),
    ("sim_aut_build.py", "build_aut", "aut_router = llm.aut_router"),
}

# A callee in another module that a row hands the narrator's router to: each hop's (file, qualname, parameter) and,
# per call it passes the router to, either the next hop, ``NARRATOR`` (the call binds ``role=CallRole.NARRATOR``), or
# ``SCOPED`` (a function whose every router dispatch sits inside ``role_scope(CallRole.NARRATOR)``).
SCOPED = "SCOPED"
NARRATOR_CHAINS: dict[tuple[str, str, str], dict[str, Any]] = {
    ("campaign_runner.py", "run_generative_campaign", "llm_router"): {
        "_run": ("generative_runner.py", "run_generative_campaign", "llm")
    },
    ("generative_runner.py", "run_generative_campaign", "llm"): {
        "_build_campaign_narrator": ("generative_runner.py", "_build_campaign_narrator", "llm")
    },
    ("generative_runner.py", "_build_campaign_narrator", "llm"): {"Narrator": NARRATOR},
    ("campaign_runner.py", "run_dm_campaign", "llm_router"): {"DMRuntime": NARRATOR},
    ("campaign_runner.py", "run_fixture_campaign", "llm_router"): {
        "orch.run": ("fixture_orchestrator.py", "FixtureDrivenOrchestrator.run", "llm_router")
    },
    ("fixture_orchestrator.py", "FixtureDrivenOrchestrator.run", "llm_router"): {
        "self._substrate_pretrigger": (
            "fixture_orchestrator.py",
            "FixtureDrivenOrchestrator._substrate_pretrigger",
            "llm_router",
        )
    },
    ("fixture_orchestrator.py", "FixtureDrivenOrchestrator._substrate_pretrigger", "llm_router"): {
        "generate_scene_manifest": ("narrator.py", "generate_scene_manifest", "llm")
    },
    ("narrator.py", "generate_scene_manifest", "llm"): {SCOPED: True},
    ("report.py", "analyze_simulation", "llm_router"): {SCOPED: True},
}
# Each external NARRATOR row's first hop.
ROW_CALLEES = {
    "_run_gen": ("campaign_runner.py", "run_generative_campaign", "llm_router"),
    "generate_scene_manifest": ("narrator.py", "generate_scene_manifest", "llm"),
    "_dm_kwargs": ("campaign_runner.py", "run_dm_campaign", "llm_router"),
    "_run_fix": ("campaign_runner.py", "run_fixture_campaign", "llm_router"),
}


def _parse(name: str, base: Path = SIM) -> ast.Module:
    return ast.parse((base / name).read_text(encoding="utf-8"))


ROUTER_ATTRS = frozenset({"router", "llm_router", "aut_router", "_llm_router"})


def _is_router(node: ast.AST) -> bool:
    """A router name (``llm_router`` / ``aut_router``) or any attribute that holds one (``x.router``,
    ``self._llm_router``, ``tail.aut_router``, ...): a router reached through an object is still a router."""
    if isinstance(node, ast.Name):
        return node.id in ROUTER_NAMES
    return isinstance(node, ast.Attribute) and node.attr in ROUTER_ATTRS


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


def _qualname(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    names = []
    while node in parents:
        node = parents[node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
    return ".".join(reversed(names))


def _site(call: ast.Call, parents: dict[ast.AST, ast.AST], callee: str) -> str:
    """What a call feeds: its assignment target, the call it is an argument of, or its ``_as_sim_orchestrator`` fn."""
    if callee == "_as_sim_orchestrator" and len(call.args) >= 2:
        return ast.unparse(call.args[1])
    node: ast.AST = call
    while node in parents:
        parent = parents[node]
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            return ast.unparse(targets[0])
        if isinstance(parent, ast.Call) and node is not parent.func:
            return ast.unparse(parent.func)
        if isinstance(parent, (ast.stmt,)):
            return "<expr>"
        node = parent
    return "<expr>"


def router_calls(name: str, base: Path = SIM, tree: ast.Module | None = None) -> list[dict[str, Any]]:
    """Every call in ``name`` passing a router name as a direct argument."""
    tree = tree or _parse(name, base)
    parents = _parents(tree)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        hits = [(None, a) for a in node.args if _is_router(a)] + [
            (k.arg, k.value) for k in node.keywords if _is_router(k.value)
        ]
        if not hits:
            continue
        callee = ast.unparse(node.func)
        role = next((ast.unparse(k.value) for k in node.keywords if k.arg == "role"), None)
        out.append(
            {
                "file": name,
                "qualname": _qualname(node, parents),
                "callee": callee,
                "site": _site(node, parents, callee),
                "hits": [(kw, ast.unparse(v)) for kw, v in hits],
                "role": role,
                "line": node.lineno,
            }
        )
    return out


def rebindings(name: str, tree: ast.Module | None = None) -> set[tuple[str, str, str]]:
    """Name rebindings of a router outside a call's arguments (R4-N1, R5-N1): assignments, walrus, tuple unpacking,
    ``for`` and ``with ... as`` targets whose value is (or holds) a router name."""
    tree = tree or _parse(name)
    parents = _parents(tree)

    def holds(value: ast.AST | None) -> bool:
        if value is None:
            return False
        if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            return any(_is_router(e) for e in value.elts)
        return _is_router(value)

    out = set()
    for node in ast.walk(tree):
        value = None
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            value = node.value
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            value = node.iter
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            value = node.context_expr
        if holds(value):
            out.add((name, _qualname(node, parents), ast.unparse(node).splitlines()[0]))
    return out


def _defined_top_level(name: str) -> set[str]:
    return {n.name for n in _parse(name).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


# ── G8 ───────────────────────────────────────────────────────────────────────


def g8_problems(trees: dict[str, ast.Module] | None = None) -> list[str]:
    """Every G8 finding over the scanned files (``trees``: parsed overrides, for the deletion probes)."""
    trees = trees or {}
    problems: list[str] = []
    seen_rows: set[tuple[str, str, str, str]] = set()
    for name in SCANNED:
        for c in router_calls(name, tree=trees.get(name)):
            key3 = (c["file"], c["qualname"], c["callee"])
            if key3 in ALLOWLIST or key3 in EXTERNAL_ALLOWLIST:
                pinned = (ALLOWLIST.get(key3) or EXTERNAL_ALLOWLIST[key3])[0]
                handed = tuple(expr for _kw, expr in c["hits"])
                if handed != pinned:
                    problems.append(f"{key3}: handed {handed}, the allowlist pins {pinned}")
                continue
            for kw, expr in c["hits"]:
                site = kw if c["callee"] == "SimTail" else c["site"]
                key = (c["file"], c["qualname"], c["callee"], site)
                row = ROWS.get(key)
                if row is None:
                    problems.append(f"{name}:{c['line']} {c['qualname']} -> {c['callee']}({expr}) is not a row: {key}")
                    continue
                seen_rows.add(key)
                want_router, want_role = row
                if expr != want_router:
                    problems.append(f"{key}: handed {expr}, the row expects {want_router}")
                external = c["callee"] in (
                    "SimTail",
                    "dict",
                    "_as_sim_orchestrator",
                    "_run_gen",
                    "generate_scene_manifest",
                )
                if want_role in (AUT, SELF_ROLE) or (want_role == NARRATOR and not external):
                    if c["role"] != want_role:
                        problems.append(f"{key}: binds role {c['role']}, the row expects {want_role}")
                elif c["role"] is not None:
                    problems.append(f"{key}: binds role {c['role']}, the row expects none at the call ({want_role})")
    for key in ROWS:
        if key not in seen_rows:
            problems.append(f"stale row (no such call): {key}")
    return problems


def test_g8_every_router_handing_call_is_a_row_or_allowlisted() -> None:
    assert g8_problems() == []


def test_g8_allowlisted_callees_are_defined_in_the_scanned_files() -> None:
    """Rule 1: an allowlist entry's callee is defined in one of the scanned files, so this scan covers its body."""
    defined = set().union(*(_defined_top_level(name) for name in SCANNED))
    used = {(c["file"], c["qualname"], c["callee"]) for name in SCANNED for c in router_calls(name)}
    for key in ALLOWLIST:
        assert key[2] in defined, f"allowlisted callee {key[2]} is not defined in {SCANNED}"
        assert key in used, f"stale allowlist entry: {key}"


def _function_nodes(module: str, path: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """The function definitions at ``path`` (``"Cls.meth"``, ``"func"``, or ``"Cls"`` for all its methods) in
    ``module``'s own parsed source."""
    import importlib

    nodes: list[Any] = ast.parse(inspect.getsource(importlib.import_module(module))).body
    for part in path.split("."):
        node = next(
            n for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == part
        )
        nodes = node.body if isinstance(node, ast.ClassDef) else [node]
    return [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _attribute_calls(node: ast.AST) -> set[str]:
    """The attribute names a definition's own body calls (``x.name(...)``)."""
    return {n.func.attr for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}


def _router_dispatch_methods() -> set[str]:
    """Every ``LLMRouter`` method whose own body calls a dispatch (``_complete_text`` or another such method), to a
    fixed point: the names an external callee must never call."""
    bodies = {n.name: _attribute_calls(n) for n in _function_nodes("maxim.models.language.router", "LLMRouter")}
    dispatch = {"_complete_text"}
    while True:
        grown = dispatch | {name for name, calls in bodies.items() if calls & dispatch}
        if grown == dispatch:
            return dispatch
        dispatch = grown


def test_g8_external_callees_never_dispatch() -> None:
    """Rule 1's stand-in for a callee outside the scan: its own body calls no router method that reaches the dispatch,
    and each entry is still used (a stale one fails)."""
    dispatch = _router_dispatch_methods()
    assert {"_complete_text", "generate", "generate_json"} <= dispatch  # the fixed point found the public dispatch
    used = {(c["file"], c["qualname"], c["callee"]) for name in SCANNED for c in router_calls(name)}
    for key, (_handed, module, path, _reason) in EXTERNAL_ALLOWLIST.items():
        assert key in used, f"stale external allowlist entry: {key}"
        (node,) = _function_nodes(module, path)
        called = _attribute_calls(node)
        assert not called & dispatch, f"{module}.{path} calls a dispatching router method: {called & dispatch}"


def test_g8_every_router_rebinding_is_enumerated() -> None:
    found = set().union(*(rebindings(name) for name in SCANNED))
    assert found == REBINDINGS


def test_g8_self_role_rows_sit_in_a_class_whose_own_site_row_is_aut() -> None:
    for key, (_router, role) in ROWS.items():
        if role != SELF_ROLE:
            continue
        cls = key[1].split(".")[0]
        assert cls in SELF_ROLE_CLASSES, key
        site = SELF_ROLE_CLASSES[cls]
        rows = [r for k, r in ROWS.items() if k[:3] == site]
        assert rows and all(r[1] == AUT for r in rows), (key, rows)


def _no_role_class_problems(tree: ast.Module, cls: str) -> list[str]:
    """A NO ROLE class loads ``self._llm`` only in its own assignment (R4-N2)."""
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    loads = [
        a.lineno
        for a in ast.walk(node)
        if isinstance(a, ast.Attribute)
        and a.attr == "_llm"
        and isinstance(a.value, ast.Name)
        and a.value.id == "self"
        and isinstance(a.ctx, ast.Load)
    ]
    return [f"{cls} loads self._llm at {loads}"] if loads else []


@pytest.mark.parametrize("cls", ["CheckCompletionTool", "AnalyzeResultsTool"])
def test_g8_no_role_classes_hold_the_router_and_never_call_it(cls: str) -> None:
    assert _no_role_class_problems(_parse("tools.py"), cls) == []


# ── G8 rule 2: each external NARRATOR row's binding, pinned in the callee's module ──


def _function(tree: ast.Module, qualname: str) -> ast.AST:
    node: ast.AST = tree
    for part in qualname.split("."):
        node = next(
            n
            for n in ast.iter_child_nodes(node)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == part
        )
    return node


def _router_methods() -> frozenset[str]:
    sys.path.insert(0, str(REPO / "scripts"))
    import lint_request_identity as L

    return L.derive_tables(REPO)[2]


def _scoped(fn: ast.AST, param: str) -> list[str]:
    """Every router dispatch on ``param`` in ``fn`` sits inside ``with role_scope(CallRole.NARRATOR)``."""
    methods = _router_methods()
    parents = _parents(fn)
    bad = []
    dispatches = 0
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == param
            and node.func.attr in methods
        ):
            dispatches += 1
            up: ast.AST = node
            ok = False
            while up in parents:
                up = parents[up]
                if isinstance(up, ast.With) and any(
                    ast.unparse(i.context_expr) == "role_scope(CallRole.NARRATOR)" for i in up.items
                ):
                    ok = True
                    break
            if not ok:
                bad.append(f"line {node.lineno}: {ast.unparse(node.func)} outside role_scope(CallRole.NARRATOR)")
    return bad if dispatches else [f"no dispatch on {param} found (the pin went stale)"]


def chain_problems(key: tuple[str, str, str], seen: set | None = None) -> list[str]:
    seen = seen if seen is not None else set()
    if key in seen:
        return []
    seen.add(key)
    file, qualname, param = key
    fn = _function(_parse(file), qualname)
    spec = NARRATOR_CHAINS[key]
    if spec.get(SCOPED):
        return [f"{file}::{qualname}: {p}" for p in _scoped(fn, param)]
    problems = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        if not any(isinstance(a, ast.Name) and a.id == param for a in [*node.args, *(k.value for k in node.keywords)]):
            continue
        callee = ast.unparse(node.func)
        nxt = spec.get(callee)
        if nxt is None:
            problems.append(f"{file}::{qualname} hands {param} to {callee}, which is not pinned")
        elif nxt == NARRATOR:
            role = next((ast.unparse(k.value) for k in node.keywords if k.arg == "role"), None)
            if role != NARRATOR:
                problems.append(f"{file}::{qualname} -> {callee}: role {role}, pinned NARRATOR")
        else:
            problems += chain_problems(nxt, seen)
    for node in ast.walk(fn):  # a dispatch on the router itself would need its own scope
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == param
            and node.func.attr in _router_methods()
        ):
            problems.append(f"{file}::{qualname} dispatches on {param} directly")
    return problems


@pytest.mark.parametrize("row_callee", sorted(ROW_CALLEES))
def test_g8_each_external_narrator_row_binds_narrator_in_its_own_module(row_callee: str) -> None:
    assert chain_problems(ROW_CALLEES[row_callee]) == []


def test_g8_the_roundup_dispatches_under_the_narrators_scope() -> None:
    assert chain_problems(("report.py", "analyze_simulation", "llm_router")) == []


# ── SimTail: its two router fields' consumers in sim_teardown.py (R5-N2) ─────

# (function in sim_teardown.py, field) -> the one call that field's value is handed to there.
SIMTAIL_CONSUMERS = {
    ("save_run_report", "llm_router"): "build_report",
    ("save_run_report", "aut_router"): "build_report",
    ("_sim_provenance", "llm_router"): "run_provenance",
    ("_sim_provenance", "aut_router"): "run_provenance",
    ("run_roundup", "llm_router"): "analyze_simulation",
}
# NO ROLE consumers in report.py / serving_provenance.py: (file, function, parameter) -> the calls it may hand the router
# to (each itself listed, or a builtin), and never a router dispatch.
NO_ROLE_CONSUMERS = {
    ("report.py", "build_report", "llm_router"): {"_run_costs", "_provider_failures", "getattr"},
    ("report.py", "build_report", "aut_router"): {"_run_costs", "getattr"},
    ("report.py", "_run_costs", "llm_router"): {"_router_cost", "_prompt_guards"},
    ("report.py", "_run_costs", "aut_router"): {"_router_cost", "_prompt_guards"},
    ("report.py", "_prompt_guards", "router"): {"getattr", "counts"},
    ("report.py", "_router_cost", "router"): {"getattr"},
    ("report.py", "_provider_failures", "llm_router"): {"getattr"},
    ("report.py", "run_provenance", "llm_router"): {"serving_provenance"},
    ("report.py", "run_provenance", "aut_router"): {"serving_provenance"},
    ("serving_provenance.py", "serving_provenance", "llm_router"): {"getattr"},
    ("serving_provenance.py", "serving_provenance", "aut_router"): {"getattr", "_attribution_fields"},
    ("serving_provenance.py", "_attribution_fields", "aut_router"): set(),
}


def test_simtail_router_fields_have_exactly_the_enumerated_consumers() -> None:
    tree = _parse("sim_teardown.py")
    parents = _parents(tree)
    found: dict[tuple[str, str], set[str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in ROUTER_NAMES
            and isinstance(node.value, ast.Name)
            and node.value.id == "tail"
        ):
            fn = _qualname(node, parents)
            found.setdefault((fn, node.attr), set())
    assert set(found) == set(SIMTAIL_CONSUMERS), "a SimTail router field gained or lost a consumer: enumerate it"
    for (fn, field), callee in SIMTAIL_CONSUMERS.items():
        body = _function(tree, fn)
        handed = set()
        for node in ast.walk(body):
            if isinstance(node, ast.Call):
                args = [*node.args, *(k.value for k in node.keywords)]
                if any(ast.unparse(a) in (f"tail.{field}", field) for a in args):
                    handed.add(ast.unparse(node.func))
        assert callee in handed, (fn, field, handed)
        assert handed <= {callee, "getattr"}, (fn, field, handed)


@pytest.mark.parametrize("key", sorted(NO_ROLE_CONSUMERS))
def test_simtail_no_role_consumers_never_dispatch(key: tuple[str, str, str]) -> None:
    file, fn_name, param = key
    fn = _function(_parse(file), fn_name)
    methods = _router_methods()
    handed = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        assert not (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == param
            and func.attr in methods
        ), f"{file}::{fn_name} dispatches on {param}"
        if any(isinstance(a, ast.Name) and a.id == param for a in [*node.args, *(k.value for k in node.keywords)]):
            handed.add(ast.unparse(func))
    assert handed <= NO_ROLE_CONSUMERS[key], (key, handed)


def test_end_run_runs_the_roundup_after_the_report_takes_its_end_snapshot() -> None:
    fn = _function(_parse("sim_teardown.py"), "_end_run")  # end_run's body since #1866 PR 1a
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call)}
    assert calls["save_run_report"] < calls["run_roundup"]


# ── G7: no sim-path class reaches a router bypass ────────────────────────────

BYPASS_NAMES = frozenset({"LLMAgent", "ChatLLMAgent", "TaskLLMAgent", "BUILD_OWN"})


def g7_problems(files: dict[str, str] | None = None) -> list[str]:
    """Every ``simulation/`` module reference to a router bypass (``files``: path -> source overrides, for probes)."""
    files = files or {}
    problems = []
    for path in sorted(SIM.rglob("*.py")):
        rel = str(path.relative_to(SIM))
        tree = ast.parse(files.get(rel, path.read_text(encoding="utf-8")))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
                if any(m and m.startswith("maxim.agents.llm_agent") for m in mods):
                    problems.append(f"{rel}:{node.lineno} imports maxim.agents.llm_agent")
                if any(a.name in BYPASS_NAMES for a in node.names):
                    problems.append(f"{rel}:{node.lineno} imports a bypass name")
            elif isinstance(node, ast.Name) and node.id in BYPASS_NAMES:
                problems.append(f"{rel}:{node.lineno} references {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in BYPASS_NAMES:
                problems.append(f"{rel}:{node.lineno} references .{node.attr}")
    return problems


def test_g7_no_simulation_module_reaches_a_router_bypass() -> None:
    assert g7_problems() == []


SRC = REPO / "src/maxim"
# Where a router-bypass agent may be constructed: its own module and the backends' package.
BYPASS_HOMES = ("agents/llm_agent.py", "models/language/")
BYPASS_CTORS = frozenset({"LLMAgent", "ChatLLMAgent", "TaskLLMAgent"})


def bypass_construction_sites(files: dict[str, str] | None = None) -> list[str]:
    """Every ``LLMAgent(`` / ``ChatLLMAgent(`` / ``TaskLLMAgent(`` call across ``src/maxim/`` outside its homes, as
    ``<path>::<qualname>`` (``files``: path -> source overrides or additions, for the deletion probe)."""
    files = files or {}
    sources = {str(p.relative_to(SRC)): p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")}
    sources.update(files)
    sites = []
    for rel, text in sorted(sources.items()):
        if rel.startswith(BYPASS_HOMES):
            continue
        tree = ast.parse(text)
        parents = _parents(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                name = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
                if name in BYPASS_CTORS:
                    sites.append(f"{rel}::{_qualname(n, parents)}")
    return sites


def test_g7_the_only_bypass_construction_in_src_is_exec_agents_build_own_path() -> None:
    """Reachability across ALL of ``src/maxim/`` (architecture fold): the one bypassing agent built outside its
    homes is ExecAgent's ``_ensure_llm``, behind ``_builds_own`` (set only by ``BUILD_OWN``, which no ``simulation/``
    module names: the test above)."""
    assert bypass_construction_sites() == ["agents/exec_agent.py::ExecAgent._ensure_llm"]
    tree = ast.parse((SRC / "agents/exec_agent.py").read_text(encoding="utf-8"))
    fn = _function(tree, "ExecAgent._ensure_llm")
    first = fn.body[1] if isinstance(fn.body[0], ast.Expr) else fn.body[0]  # after the docstring
    assert ast.unparse(first).startswith("if not self._builds_own:")


_BYPASS_TOOL = (
    "from maxim.agents.llm_agent import LLMAgent\n"
    "from maxim.tools.base import Tool\n\n\n"
    "class SceneWriterTool(Tool):\n"
    "    name = 'scene_writer'\n\n"
    "    def execute(self, **kwargs):\n"
    "        return LLMAgent(profile=None).generate(kwargs['text'])\n"
)


def test_g7_deletion_probe_a_bypassing_tool_outside_simulation_turns_it_red() -> None:
    """The note's probe: a tool defined OUTSIDE ``simulation/`` that builds its own model, registered in a sim
    registry. The src-wide construction scan is what catches the outside tool: registering it needs no bypass name in
    ``simulation/``, so the import scan alone would miss it. (A ``simulation/`` module that does import a bypass is
    red in the import scan too, the second assert.)"""
    assert "tools/scene_writer.py::SceneWriterTool.execute" in bypass_construction_sites(
        {"tools/scene_writer.py": _BYPASS_TOOL}
    )
    tools_src = (SIM / "tools.py").read_text(encoding="utf-8")
    registered = tools_src + "\n\nfrom maxim.agents.llm_agent import LLMAgent as _Probe  # noqa\n"
    assert g7_problems({"tools.py": registered})


def test_g7_generate_scenario_takes_a_router_and_a_required_role() -> None:
    from maxim.simulation.simulation_generator import generate_scenario
    from maxim.simulation.tools import GenerateScenarioTool

    for fn, names in ((generate_scenario, ("llm", "role")), (GenerateScenarioTool.__init__, ("llm", "role"))):
        params = inspect.signature(fn).parameters
        for name in names:
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, (fn, name)
            assert params[name].default is inspect.Parameter.empty, (fn, name)
    with pytest.raises(TypeError):
        GenerateScenarioTool(llm=object(), role="aut")  # type: ignore[arg-type]


def test_g7_generate_scenario_dispatches_through_the_router_under_its_role() -> None:
    from maxim.simulation.simulation_generator import generate_scenario
    from maxim.utils.call_identity import CallRole, claim_call_role

    seen = []

    class Router:
        def generate(self, prompt: str, **_k: Any) -> str:
            seen.append(claim_call_role())
            return '{"name": "n", "description": "d", "percepts": [], "expectations": []}'

    generate_scenario("a test", llm=Router(), role=CallRole.AGENT)
    assert seen == [CallRole.AGENT]


def test_g7_generate_scenario_refuses_a_role_that_is_not_a_call_role() -> None:
    from maxim.simulation.simulation_generator import generate_scenario

    class Router:
        def generate(self, prompt: str, **_k: Any) -> str:  # pragma: no cover - never reached
            raise AssertionError("a refused role must not dispatch")

    with pytest.raises(TypeError, match="must be a CallRole"):
        generate_scenario("a test", llm=Router(), role="agent")  # type: ignore[arg-type]


def test_g7_generate_simulation_exits_1_when_no_router_can_be_built(monkeypatch, capsys) -> None:
    """``maxim --generate-simulation`` with no buildable router: one error line and exit 1, never a private backend."""
    import types

    from maxim import cli
    from maxim.runtime import lane_backends

    monkeypatch.setattr(lane_backends, "build_primary_router", lambda **_k: (None, None))
    args = types.SimpleNamespace(output=None, language_model="")
    with pytest.raises(SystemExit) as exc:
        cli._handle_generate_simulation(args, "a test")
    assert exc.value.code == 1
    assert "Error generating scenario: no LLM router could be built for profile None" in capsys.readouterr().out


# ── G8's six deletion probes (approach note §7), each on an in-memory scratch copy of the source ─────────────────

_DESIGNER = """                llm_router=aut_router,  # the AUT's own imagination runs on the AUT's model (#1228)
                role=CallRole.AUT,
            )
            _aut_imagination_designer"""
_AFTER_DESIGNER = "            _aut_imagination_designer = ImaginationDesigner("
_G8_PROBES = {
    # (1) the consistent narrator swap at the AUT's designer site
    "consistent_swap": (
        "orchestrator.py",
        _DESIGNER,
        _DESIGNER.replace("llm_router=aut_router,", "llm_router=llm_router,").replace(
            "role=CallRole.AUT", "role=CallRole.NARRATOR"
        ),
    ),
    # (2) an unlisted class handed the narrator's router with role=NARRATOR
    "unlisted_narrator_class": (
        "orchestrator.py",
        _AFTER_DESIGNER,
        "            _x = NewNarratorThing(llm_router=llm_router, role=CallRole.NARRATOR)\n" + _AFTER_DESIGNER,
    ),
    # (3) an unlisted class handed the AUT's router
    "unlisted_aut_class": (
        "orchestrator.py",
        _AFTER_DESIGNER,
        "            _y = NewAutThing(aut_router, role=CallRole.AUT)\n" + _AFTER_DESIGNER,
    ),
    # (4) a new forwarding call to a helper outside the scanned files
    "external_forward": (
        "orchestrator.py",
        _AFTER_DESIGNER,
        "            some_module.helper(llm_router)\n" + _AFTER_DESIGNER,
    ),
    # (5) a rebinding, then the alias handed on
    "alias": (
        "orchestrator.py",
        _AFTER_DESIGNER,
        "            r = aut_router\n            _z = Foo(llm=r)\n" + _AFTER_DESIGNER,
    ),
    # (7, fold) an allowlisted helper handed the other router: its pinned router expression catches it
    "allowlist_router_swap": (
        "orchestrator.py",
        "    _await_llm_ready_or_refuse(llm_router, start_provenance)",
        "    _await_llm_ready_or_refuse(aut_router, start_provenance)",
    ),
    # (6) a NO ROLE class starts calling its router
    "no_role_calls": (
        "tools.py",
        "        self._continuous = continuous\n\n    def execute(self, **kwargs: Any) -> ToolOutput:\n",
        "        self._continuous = continuous\n\n    def execute(self, **kwargs: Any) -> ToolOutput:\n"
        "        self._llm.generate_json('x')\n",
    ),
}


@pytest.mark.parametrize("probe", sorted(_G8_PROBES))
def test_g8_each_deletion_probe_turns_it_red(probe: str) -> None:
    name, old, new = _G8_PROBES[probe]
    source = (SIM / name).read_text(encoding="utf-8")
    assert source.count(old) == 1, f"probe {probe}: its anchor moved"
    tree = ast.parse(source.replace(old, new))
    red = (
        g8_problems({name: tree})
        + sorted(rebindings(name, tree) - REBINDINGS)
        + (_no_role_class_problems(tree, "CheckCompletionTool") if name == "tools.py" else [])
    )
    assert red, f"probe {probe} left G8 green"
