"""``runtime/loop_setup.py`` pieces the public-entry characterization cannot reach (1.3.2 slice 1).

``tests/unit/test_loop_setup_characterization.py`` pins the setup through ``run_agentic_loop``. The
thought-novelty gate is consumed only on the LLM-primary deliberation path (outside phase 1), so its
semantics, moved verbatim from the loop's old closure, are pinned here directly.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.runtime.loop_setup import LoopRun, _novelty_gate
from tests.policy_helpers import TEST_POLICY


def test_a_novel_thought_is_shown_and_a_repeat_is_not():
    is_novel = _novelty_gate()
    assert is_novel("the river is cold today") is True
    assert is_novel("The river is COLD today") is False  # same words, case-folded
    assert is_novel("climb the hill to find food") is True


def test_an_empty_thought_is_never_shown():
    assert _novelty_gate()("   ") is False


def test_overlap_at_the_threshold_is_suppressed():
    # Jaccard 3/5 = 0.6 >= 1 - 0.40: suppressed; 2/6 = 0.33 < 0.6: shown.
    is_novel = _novelty_gate()
    assert is_novel("a b c d") is True
    assert is_novel("a b c e") is False
    assert is_novel("a b x y") is True


def test_a_suppressed_thought_is_not_remembered():
    is_novel = _novelty_gate()
    assert is_novel("a b c d") is True
    assert is_novel("a b c e") is False  # not added: "e" alone stays new against the tracker
    assert is_novel("e f g h") is True


def test_the_tracker_keeps_the_last_eight():
    is_novel = _novelty_gate()
    assert is_novel("first thought here") is True
    for i in range(8):
        assert is_novel(f"filler{i} words{i} only{i}") is True
    assert is_novel("first thought here") is True  # evicted from the 8-deep tracker


def test_each_gate_has_its_own_tracker():
    a, b = _novelty_gate(), _novelty_gate()
    assert a("same words") is True
    assert b("same words") is True


def test_loop_run_is_frozen():
    fields = {f.name: None for f in dataclasses.fields(LoopRun)}
    run = LoopRun(**fields)  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        run.ctrl = object()  # type: ignore[misc]


# ── build_loop_run's own outputs, and the loop's unpack of them (slice 1 review, executor lens) ──


def _build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **overrides: Any) -> LoopRun:
    from maxim.runtime.bootstrap import build_executor
    from maxim.runtime.loop_setup import build_loop_run
    from maxim.runtime.state import RuntimeState
    from maxim.tools.registry import ToolRegistry

    from maxim.utils.paths import _reset_caches

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "home"))  # the first persist lands in the data home (#1264)
    _reset_caches()
    kwargs: dict[str, Any] = dict(
        agent=SimpleNamespace(name="unit"),
        environment=None,
        state=RuntimeState(),
        memory=None,
        decision_engine=None,
        executor=build_executor(ToolRegistry(), pain_bus=None, policy=TEST_POLICY),
        autonomy_controller=None,
        llm_worker=None,
        default_network=None,
        hippocampus=None,
        memory_hub=None,
        evaluators=None,
        max_steps=1,
        run_id="unit",
        stop_event=None,
        on_step=None,
        on_event=None,
        idle_sleep_s=0.0,
        persist_every_n_steps=10,
        target_hz=30.0,
        context_pool_config=None,
        use_tool_prompting=True,
        protocol_registry=None,
        percept_source=None,
        response_policy=None,
        action_sink=None,
        pain_bus=None,
        aut_mode="substrate-primary",
        planning_liveness=False,
        sim_adapter=None,
        state_home=None,
    )
    kwargs.update(overrides)
    if "session" not in kwargs:  # #1438 PR 0: run_agentic_loop's bio_session hands setup the claimed session
        from maxim.runtime.bio_integration import BioSession

        kwargs["session"] = BioSession(memory_hub=kwargs["memory_hub"], hippocampus=kwargs["hippocampus"], ticket=None)
    return build_loop_run(**kwargs)


def test_each_run_gets_its_own_novelty_gate(monkeypatch, tmp_path):
    a, b = _build(monkeypatch, tmp_path), _build(monkeypatch, tmp_path)
    assert a.is_novel_thought is not b.is_novel_thought
    assert a.is_novel_thought("same words") is True
    assert b.is_novel_thought("same words") is True  # not a tracker shared across runs


def test_the_overrides_come_from_their_own_positions(monkeypatch, tmp_path):
    from maxim.runtime import loop_setup

    monkeypatch.setattr(loop_setup, "resolve_llm_loop_overrides", lambda: (111, 2))
    run = _build(monkeypatch, tmp_path)
    assert run.max_response_tokens_override == 111
    assert run.max_cycles_override == 2


def test_the_result_cache_is_the_global_one(monkeypatch, tmp_path):
    from maxim.runtime.prefetch import get_result_cache

    assert _build(monkeypatch, tmp_path).result_cache is get_result_cache()


# The loop's unpack: every local the body reads maps to its own LoopRun field. A source pin (AST of
# run_agentic_loop): the override and result-cache consumers sit only on the LLM-primary submit and
# deliberation paths, which no cheap drive reaches (phase 1 stays off that path). FUNCTION-SPECIFIC:
# the slice that moves the unpack updates it.
_UNPACK = {
    "executor": "executor",
    "sim": "sim",
    "ctrl": "ctrl",
    "autonomy_controller": "autonomy_controller",
    "run_id": "run_id",
    "agent_name": "agent_name",
    "state_path": "state_path",
    "context_pool": "context_pool",
    "prefetcher": "prefetcher",
    "result_cache": "result_cache",
    "_is_novel_thought": "is_novel_thought",
    "_max_response_tokens_override": "max_response_tokens_override",
    "_max_cycles_override": "max_cycles_override",
    "_loop_nac": "nac",
    "_loop_xclock": "xclock",
    "_loop_agent_id": "agent_id",
    "_drive_relief_only": "drive_relief_only",
    "_rec_outcome": "rec_outcome",
    "_loop_sensor_encoder": "sensor_encoder",
    "_loop_situation_cue": "situation_cue",
    "_planning_liveness_on": "planning_liveness_on",
    "_execute_and_learn": "execute_and_learn",
    "_book_refusal": "book_refusal",
    "_book_machine_refusal": "book_machine_refusal",
    "_book_hard_rejection": "book_hard_rejection",
    "_tool_overlay": "tool_overlay",
}


def _unpack_map() -> dict[str, list[str]]:
    import maxim.runtime.agent_loop as agent_loop

    tree = ast.parse(Path(agent_loop.__file__).read_text())
    [fn] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_agentic_loop_body"]
    seen: dict[str, list[str]] = {}
    for stmt in fn.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target, value = stmt.targets[0], stmt.value
        names = target.elts if isinstance(target, ast.Tuple) else [target]
        values = value.elts if isinstance(value, ast.Tuple) else [value]
        if len(names) != len(values):
            continue
        for n, v in zip(names, values):
            if isinstance(n, ast.Name) and isinstance(v, ast.Attribute) and getattr(v.value, "id", None) == "run":
                seen.setdefault(n.id, []).append(v.attr)
    return seen


def test_the_loop_unpacks_every_field_into_its_own_local():
    assert _unpack_map() == {local: [field] for local, field in _UNPACK.items()}
    assert set(_UNPACK.values()) == {f.name for f in dataclasses.fields(LoopRun)}


def test_execute_and_learn_is_bound_to_the_runs_own_handles(monkeypatch, tmp_path):
    """#1133: the run's execute-and-learn credits through the run's recorder (``drive_relief_only``
    bound), under the hub ``agent_id``, into the controller's outcome list and the run's NAc, pool,
    cache and adapter -- the same objects every other path of the run uses. Only the per-action
    arguments are left for the caller."""
    import inspect

    from maxim.runtime.tool_dispatch import capped_execute_and_learn, execute_and_learn

    run = _build(monkeypatch, tmp_path)
    capped = run.execute_and_learn  # the gate-refusal cap wraps the binding (#1549), on the run's own controller
    assert capped.func is capped_execute_and_learn and capped.keywords["ctrl"] is run.ctrl
    (bound,) = capped.args
    assert bound.func is execute_and_learn
    kw = bound.keywords
    for name, value in {
        "executor": run.executor,
        "sim": run.sim,
        "rec_outcome": run.rec_outcome,
        "nac": run.nac,
        "context_pool": run.context_pool,
        "result_cache": run.result_cache,
        "recent_outcomes": run.ctrl.recent_outcomes,
        "autonomy_controller": run.autonomy_controller,
    }.items():
        assert kw[name] is value, name
    assert (kw["agent_id"], kw["agent_name"], kw["run_id"]) == (run.agent_id, run.agent_name, run.run_id)
    assert kw["max_recent"] == run.ctrl.max_recent_outcomes
    assert kw["overlay"] is run.tool_overlay  # #1260: the follow-up type reads the run's own, resolved at setup
    unbound = [p for p in inspect.signature(execute_and_learn).parameters if p not in kw]
    assert unbound == ["action", "confidence", "proposal", "observation", "human_involved"]


@pytest.mark.parametrize("has_ticket", [True, False])
def test_execute_and_learn_gets_the_hub_only_when_its_session_started(monkeypatch, tmp_path, has_ticket):
    """#1133: ``execute_and_learn`` books a plan outcome iff ``memory_hub`` is not None, so the binding must
    pass ``None`` when the run holds no hub session (#1438 PR 0: the session's ticket is that gate)."""
    from maxim.runtime.bio_integration import BioSession
    from tests.unit.test_loop_setup_characterization import _Hub

    hub = _Hub([])
    ticket = SimpleNamespace(generation=1, start_stats={}) if has_ticket else None
    session = BioSession(memory_hub=hub, hippocampus=None, ticket=ticket)
    run = _build(monkeypatch, tmp_path, memory_hub=hub, session=session)
    assert run.execute_and_learn.args[0].keywords["memory_hub"] is (hub if has_ticket else None)  # inside the cap


def test_book_refusal_is_bound_to_the_runs_own_handles(monkeypatch, tmp_path):
    """#1133 (D4): a refused confirmation or plan books through the run's recorder under the hub
    ``agent_id``, into the controller's outcome list; callers pass only what was refused."""
    import inspect

    from maxim.runtime.tool_dispatch import book_refusal

    run = _build(monkeypatch, tmp_path)
    bound = run.book_refusal
    assert bound.func is book_refusal
    kw = bound.keywords
    for name, value in {
        "rec_outcome": run.rec_outcome,
        "nac": run.nac,
        "context_pool": run.context_pool,
        "recent_outcomes": run.ctrl.recent_outcomes,
        "state": run.ctrl.state,
    }.items():
        assert kw[name] is value, name
    assert kw["agent_id"] == run.agent_id
    assert [p for p in inspect.signature(book_refusal).parameters if p not in kw] == [
        "source",
        "tool_name",
        "error",
        "reasoning",
    ]


def test_book_machine_refusal_is_bound_without_a_nac(monkeypatch, tmp_path):
    """#1085: a refusal no person made (blocked at drain time, a drain aborted by a raise) books through the run's
    recorder under the hub ``agent_id`` into the controller's outcome list -- and has no ``nac``, no situation and
    no state (so no active goal) to pass at all, so it cannot teach the NAc or credit a goal."""
    import inspect

    from maxim.runtime.tool_dispatch import book_machine_refusal

    run = _build(monkeypatch, tmp_path)
    bound = run.book_machine_refusal
    assert bound.func is book_machine_refusal
    kw = bound.keywords
    for name, value in {
        "rec_outcome": run.rec_outcome,
        "context_pool": run.context_pool,
        "recent_outcomes": run.ctrl.recent_outcomes,
    }.items():
        assert kw[name] is value, name
    assert kw["agent_id"] == run.agent_id
    params = inspect.signature(book_machine_refusal).parameters
    assert "nac" not in params and "source" not in params and "state" not in params
    assert [p for p in params if p not in kw] == ["tool_name", "error", "reasoning"]


def test_both_bindings_carry_the_runs_real_nac_worker_and_outcome_window(monkeypatch, tmp_path):
    """#1133 delta review: the binding pins above build with ``nac``/``llm_worker`` = None, where binding
    ``None`` would pass (None is None). Here the hub exposes a real NAc stand-in and the loop has a worker,
    so a binding that drops either (the pre-P4 'zero NAc links' class) or narrows the outcome window fails."""
    from tests.unit.test_loop_setup_characterization import _Hub

    nac, worker = object(), SimpleNamespace(name="worker")
    run = _build(monkeypatch, tmp_path, memory_hub=_Hub([], nac=nac), llm_worker=worker)
    assert run.nac is nac
    for bound in (run.execute_and_learn.args[0], run.book_refusal):  # the binding inside the cap (#1549)
        kw = bound.keywords
        assert kw["nac"] is nac, bound.func.__name__
        assert kw["llm_worker"] is worker, bound.func.__name__
        assert kw["max_recent"] == run.ctrl.max_recent_outcomes != 1, bound.func.__name__
    machine = run.book_machine_refusal.keywords  # #1085: the worker and window, and still no NAc
    assert "nac" not in machine
    assert machine["llm_worker"] is worker
    assert machine["max_recent"] == run.ctrl.max_recent_outcomes


@pytest.mark.parametrize("bad", [{"target_hz": 0.0}, {"max_steps": "x"}])
def test_bad_timing_args_are_refused_before_any_thread_starts(monkeypatch, tmp_path, bad):
    """The loop's three timing lines (``target_period``, ``max_steps_i``, ``step_iter``) sat inside the
    setup block and now run after ``build_loop_run``, i.e. after the Default Network and bio-session
    starts (wire-integrity review, slice 1). The behaviour is unchanged only because
    ``LoopController.__init__``, built early in setup, refuses these values first: this pins that, so a
    bad timing argument never leaves a started Default Network or capture worker without its stop."""
    from tests.unit.test_loop_setup_characterization import _DN, _Hub, _run

    events: list[str] = []
    hub = _Hub(events)
    with pytest.raises((ValueError, TypeError, ZeroDivisionError)):
        _run(monkeypatch, tmp_path, events=events, default_network=_DN(events), memory_hub=hub, **bad)
    assert "dn.start" not in events, events
    # #1438 PR 0: the session is claimed BEFORE setup (bio_session), so the refusal ends it, and with it the capture
    # worker, on the abnormal path: nothing is left started without its stop.
    assert events[0].startswith("hub.on_session_start"), events
    assert hub.ended == ["lightweight"]


# ── import direction, rule (c) (1.3.2 decomposition; closed in slice 5) ─────────────────────────────────────

_RUNTIME = Path(__file__).resolve().parents[2] / "src" / "maxim" / "runtime"
_PACKAGE = "maxim.runtime"
_AGENT_LOOP = "maxim.runtime.agent_loop"
# Modules the derived closure below must contain (fail closed: each must exist AND be reached). Not the scan
# set: that is derived, every ``loop_*.py`` plus every ``maxim.runtime`` module they import, transitively.
_MUST_SCAN = ("loop_setup", "loop_gates", "loop_perception", "tool_dispatch", "substrate_proposal", "loop_types")
_CLOSURE_FLOOR = 15  # the closure was 23 modules at slice 5; a collapse below this means the derivation broke


def _resolve(module: str, level: int, package: str = _PACKAGE) -> str:
    """The absolute name of ``from <'.' * level><module> import ...`` written in a module of ``package``."""
    if not level:
        return module
    parts = package.split(".")
    base = parts[: len(parts) - (level - 1)] if level - 1 <= len(parts) else []
    return ".".join([*base, module] if module else base)


def _names_agent_loop(module: str, fromlist: list[str]) -> bool:
    return (
        module == _AGENT_LOOP
        or module.startswith(_AGENT_LOOP + ".")
        or (module == _PACKAGE and "agent_loop" in fromlist)
    )


def _const_str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _dynamic_target(call: ast.Call) -> tuple[str, list[str]] | None:
    """``importlib.import_module(...)`` / ``import_module(...)`` / ``__import__(...)`` with a constant name."""
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
    if name not in ("import_module", "__import__"):
        return None
    name_node = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "name"), None)
    target = _const_str(name_node)
    if target is None:
        return None
    if name == "import_module":
        package = _const_str(call.args[1]) if len(call.args) > 1 else None
        package = package or next((_const_str(k.value) for k in call.keywords if k.arg == "package"), None)
        level = len(target) - len(target.lstrip("."))
        return _resolve(target[level:], level, package or _PACKAGE), []
    fromlist_node = (
        call.args[3] if len(call.args) > 3 else next((k.value for k in call.keywords if k.arg == "fromlist"), None)
    )
    fromlist = [_const_str(e) or "" for e in getattr(fromlist_node, "elts", [])]
    level_node = (
        call.args[4] if len(call.args) > 4 else next((k.value for k in call.keywords if k.arg == "level"), None)
    )
    level = level_node.value if isinstance(level_node, ast.Constant) and isinstance(level_node.value, int) else 0
    return _resolve(target, level), fromlist


def _is_sys_modules(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and (node.value.id == "sys")
    )


def agent_loop_imports(source: str) -> list[int]:
    """Line numbers in ``source`` (a module of ``maxim.runtime``) that import or look up ``agent_loop``: ``import``
    and ``from`` statements (absolute, or relative at any level), ``importlib.import_module`` / ``import_module`` /
    ``__import__`` calls (positional or ``name=``) and ``sys.modules[...]`` / ``sys.modules.get(...)`` lookups whose
    constant argument names it, and ANY attribute access named ``agent_loop`` (``maxim.runtime.agent_loop.x``,
    ``runtime.agent_loop``). A bare string is NOT an import (``logging.getLogger("maxim.runtime.agent_loop")`` is
    legitimate).

    Known blind spots (not seen in ``src/`` today; a reviewer's grep is the belt): a name built at run time,
    ``getattr(sys.modules[...], "agent_loop")`` (the attribute is a string), ``pkgutil.resolve_name(...)``, and
    ``from sys import modules`` followed by ``modules[...]``."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            hit = any(_names_agent_loop(a.name, []) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            hit = _names_agent_loop(_resolve(node.module or "", node.level), [a.name for a in node.names])
        elif isinstance(node, ast.Attribute) and node.attr == "agent_loop":
            hit = True
        elif isinstance(node, ast.Call):
            target = _dynamic_target(node)
            hit = target is not None and _names_agent_loop(*target)
            if (
                not hit
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and _is_sys_modules(node.func.value)
                and node.args
            ):
                hit = _names_agent_loop(_const_str(node.args[0]) or "", [])
        elif isinstance(node, ast.Subscript) and _is_sys_modules(node.value):
            hit = _names_agent_loop(_const_str(node.slice) or "", [])
        else:
            hit = False
        if hit:
            hits.append(node.lineno)
    return hits


def runtime_imports(source: str) -> set[str]:
    """The ``maxim.runtime`` submodules ``source`` (a module of ``maxim.runtime``) imports, at any depth (lazy imports
    inside functions too): ``import maxim.runtime.x``, ``from maxim.runtime.x import y``, ``from maxim.runtime import x``
    (``x`` a submodule), relative ``from .x import y`` / ``from . import x``, and ``import_module`` / ``__import__``
    with a constant name. Returns bare module names (``"tool_dispatch"``); the package itself is ``""``. A
    ``from maxim.runtime import x`` whose ``x`` has no module file is read as an attribute of the package, not a
    submodule, so it is not followed (the dotted forms are, and fail closed in ``loop_import_closure``)."""
    names: set[str] = set()

    def _add(module: str, fromlist: list[str]) -> None:
        if module == _PACKAGE:
            names.update(n for n in fromlist if (_RUNTIME / f"{n}.py").exists())
            names.add("")
        elif module.startswith(_PACKAGE + "."):
            names.add(module[len(_PACKAGE) + 1 :].split(".")[0])

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for a in node.names:
                _add(a.name, [])
        elif isinstance(node, ast.ImportFrom):
            _add(_resolve(node.module or "", node.level), [a.name for a in node.names])
        elif isinstance(node, ast.Call):
            target = _dynamic_target(node)
            if target is not None:
                _add(*target)
    return names


def loop_import_closure() -> list[Path]:
    """The scan set, DERIVED: every ``runtime/loop_*.py`` plus every ``maxim.runtime`` module they import,
    transitively, minus ``agent_loop`` itself (the importer) and the package ``__init__``. Fails closed: a name that
    resolves to no module file is an error, not a skip."""
    seen: dict[str, Path] = {}
    queue = [p.stem for p in sorted(_RUNTIME.glob("loop_*.py"))]
    while queue:
        name = queue.pop()
        if name in seen or name in ("", "agent_loop", "__init__"):
            continue
        path = _RUNTIME / f"{name}.py"
        assert path.is_file(), f"maxim.runtime.{name} is imported by the loop modules but has no module file"
        seen[name] = path
        queue.extend(runtime_imports(path.read_text()))
    return sorted(seen.values())


def test_no_loop_module_or_leaf_imports_agent_loop():
    """Rule (c) of the decomposition's import direction (``docs/plans/roadmap_1_3_x.md``), closed in slice 5:
    ``agent_loop`` imports the ``runtime/loop_*.py`` modules, and they and every runtime module they import
    (derived, transitively: ``loop_import_closure``) never import ``agent_loop`` back, in any form (``loop_setup``
    once did, lazily inside a function, to reach two patch seams; slice 5 deleted that and the
    ``agent_loop._record_outcome`` re-export the old pin here checked)."""
    modules = loop_import_closure()
    names = {p.stem for p in modules}
    assert len(modules) >= _CLOSURE_FLOOR, sorted(names)
    for must in _MUST_SCAN:
        assert (_RUNTIME / f"{must}.py").is_file(), f"{must}.py is gone: update _MUST_SCAN"
        assert must in names, f"{must} is no longer reached from the loop modules"
    assert "agent_loop" not in names and len(names) == len(modules)  # one entry per module, no duplicates
    offenders = [f"{p.name}:{line}" for p in modules for line in agent_loop_imports(p.read_text())]
    assert offenders == []


def test_the_closure_follows_every_import_form_to_a_runtime_module():
    src = (
        "import maxim.runtime.a\nfrom maxim.runtime.b import x\nfrom maxim.runtime import loop_state, not_a_module\n"
        "from .c import y\nfrom . import tool_dispatch\ndef f():\n    from maxim.runtime.d import z\n"
        "import importlib\nimportlib.import_module('maxim.runtime.e')\n__import__(name='maxim.runtime.f')\n"
        "from maxim.agents import bus\n"
    )
    assert runtime_imports(src) == {"a", "b", "c", "d", "e", "f", "loop_state", "tool_dispatch", ""}


def test_agent_loop_no_longer_re_binds_the_setups_seams():
    """The two seams the setup used to read through ``agent_loop`` live at their homes (slice 5, rule (c)): the
    run's outcome recorder is ``tool_dispatch.record_outcome`` bound through the module reference, and
    ``resolve_llm_loop_overrides`` is the setup's own function."""
    from maxim.runtime import agent_loop, loop_setup, tool_dispatch

    assert not hasattr(agent_loop, "_record_outcome")
    assert not hasattr(agent_loop, "resolve_llm_loop_overrides")
    assert loop_setup._td is tool_dispatch


@pytest.mark.parametrize(
    "source",
    [
        "from maxim.runtime import agent_loop",
        "from maxim.runtime import agent_loop as _al",
        "import maxim.runtime.agent_loop",
        "import maxim.runtime.agent_loop as al",
        "from maxim.runtime.agent_loop import run_agentic_loop",
        "from . import agent_loop",
        "from .agent_loop import _record_outcome",
        "from ..runtime import agent_loop",
        "from ..runtime.agent_loop import x",
        "def f():\n    from maxim.runtime import agent_loop as _al\n",
        "import importlib\nimportlib.import_module('maxim.runtime.agent_loop')",
        "from importlib import import_module\nimport_module('maxim.runtime.agent_loop')",
        "import importlib\nimportlib.import_module('.agent_loop', 'maxim.runtime')",
        "import importlib\nimportlib.import_module('.agent_loop', package='maxim.runtime')",
        "__import__('maxim.runtime.agent_loop')",
        "__import__('maxim.runtime', fromlist=['agent_loop'])",
        "import sys\nsys.modules['maxim.runtime.agent_loop']",
        "import sys\nsys.modules.get('maxim.runtime.agent_loop')",
        "import importlib\nimportlib.import_module(name='maxim.runtime.agent_loop')",
        "__import__(name='maxim.runtime.agent_loop')",
        "import maxim.runtime\nmaxim.runtime.agent_loop.run_agentic_loop",
        "from maxim import runtime\nrun = runtime.agent_loop",
    ],
)
def test_the_guard_catches_every_import_form(source):
    """Negative controls: each spelling of an ``agent_loop`` import, written in a ``maxim.runtime`` module."""
    assert agent_loop_imports(source) != []


@pytest.mark.parametrize(
    "source",
    [
        'import logging\nlogger = logging.getLogger("maxim.runtime.agent_loop")',
        '"""See maxim.runtime.agent_loop for the caller."""',
        "from maxim.runtime import tool_dispatch as _td",
        "from maxim.runtime.loop_state import operational_mode",
        "from . import loop_state",
        "import importlib\nimportlib.import_module('maxim.runtime.loop_state')",
        "import sys\nsys.modules['maxim.runtime.loop_state']",
        "from maxim.runtime import agent_loop_helpers",
    ],
)
def test_the_guard_ignores_strings_and_other_modules(source):
    assert agent_loop_imports(source) == []


# ── #1260: the run's own tool descriptions are resolved once, at setup ──


def test_the_run_carries_its_registrys_tool_descriptions(monkeypatch, tmp_path):
    from maxim.runtime.bootstrap import build_executor
    from maxim.simulation.tools import NARRATOR_TOOL_DESCRIPTIONS, SimToolRegistry

    assert dict(_build(monkeypatch, tmp_path).tool_overlay) == {}  # a plain ToolRegistry: the builtins only
    narrator = build_executor(SimToolRegistry(), pain_bus=None, policy=TEST_POLICY)  # type: ignore[arg-type]
    assert _build(monkeypatch, tmp_path, executor=narrator).tool_overlay is NARRATOR_TOOL_DESCRIPTIONS


@pytest.mark.parametrize(
    "registry, error",
    [(SimpleNamespace(), AttributeError), (SimpleNamespace(tool_descriptions=lambda: ["respond"]), TypeError)],
)
def test_a_registry_without_tool_descriptions_fails_the_run_at_setup(monkeypatch, tmp_path, registry, error):
    """Before any action runs: a forgotten ``tool_descriptions()`` can neither book an already-run success as a
    failure (the dispatch) nor turn into a per-tick warning (the prompt), because the loop never starts."""
    from maxim.runtime.bootstrap import build_executor
    from maxim.tools.registry import ToolRegistry

    executor = build_executor(ToolRegistry(), pain_bus=None, policy=TEST_POLICY)
    executor.registry = registry
    executed: list[Any] = []
    monkeypatch.setattr(executor, "execute", lambda *a, **k: executed.append(a))
    with pytest.raises(error):
        _build(monkeypatch, tmp_path, executor=executor)
    assert executed == []


def test_run_agentic_loop_is_a_wrapper_that_forwards_every_argument_to_the_body() -> None:
    """bounded_stop.md §3 step 0: ``run_agentic_loop`` keeps the public signature and only forwards to
    ``_run_agentic_loop_body`` (the loop, moved verbatim), so PR 0 can wrap the body in its session seam. A
    parameter added to one but not the other, forwarded under another name, or dropped fails here, and so does a
    second caller of the body: the wrapper is its one entry."""
    import inspect

    import maxim.runtime.agent_loop as agent_loop

    wrapper_sig = inspect.signature(agent_loop.run_agentic_loop)
    body_params = inspect.signature(agent_loop._run_agentic_loop_body).parameters
    # Keyword-only parameters only the wrapper supplies (PR 0 adds ``session``); every other one is public and shared.
    body_only: frozenset[str] = frozenset(
        {"session", "inbound_inbox"}
    )  # the wrapper hands both to the body: the bio_session (#1438 PR 0) and the held inbound comms (#1481)
    # Keyword-only parameters only the wrapper reads (its own bio_session): never forwarded to the body.
    wrapper_only: frozenset[str] = frozenset({"end_bound"})  # #1536: a per-handle stop's bound on the session end
    # Parameters the wrapper defaults and the body REQUIRES (its one caller always passes them): #1264 ``state_home``.
    # Same name, kind and annotation; only the default differs, so forgetting the forward is a TypeError.
    required_in_body: frozenset[str] = frozenset({"state_home"})
    for name in required_in_body:
        assert body_params[name].default is inspect.Parameter.empty, name
        assert body_params[name].replace(default=wrapper_sig.parameters[name].default) == wrapper_sig.parameters[name]
    wrapper_params = {p: v for p, v in wrapper_sig.parameters.items() if p not in wrapper_only}
    assert {p: v for p, v in body_params.items() if p not in body_only | required_in_body} == {
        p: v for p, v in wrapper_params.items() if p not in required_in_body
    }
    tree = ast.parse(Path(agent_loop.__file__).read_text())
    [fn] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_agentic_loop"]
    calls = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_run_agentic_loop_body"
    ]
    assert len(calls) == 1
    [call] = calls
    positional = [a.id for a in call.args if isinstance(a, ast.Name)]
    keywords = {k.arg: k.value.id for k in call.keywords if isinstance(k.value, ast.Name) and k.arg not in body_only}
    params = wrapper_params
    assert len(call.args) == len(positional)  # no starred or non-name positional
    assert positional == [p for p, v in params.items() if v.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert keywords == {p: p for p, v in params.items() if v.kind is inspect.Parameter.KEYWORD_ONLY}
    assert {k.arg for k in call.keywords} - set(params) <= body_only
    callers = [
        p
        for p in (Path(agent_loop.__file__).parents[1]).rglob("*.py")
        if "_run_agentic_loop_body(" in p.read_text() and p.name != "agent_loop.py"
    ]
    assert callers == []
    assert Path(agent_loop.__file__).read_text().count("_run_agentic_loop_body(") == 2  # its def and the one call
