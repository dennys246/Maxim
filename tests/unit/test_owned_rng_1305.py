"""#1305: the default network, attention, spatial and significance modules draw from owned generators.

A draw there must not advance the process-global ``random`` / ``np.random`` streams, and after ``seed_all(s)`` the
same calls on objects built after it (in the same order) yield the same draws, whatever else drew from the global
streams meanwhile. Each object's generator comes from ``utils/seeding.py::owned_rng`` / ``owned_np_rng``.
"""

from __future__ import annotations

import ast
import os
import random
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import maxim.utils.seeding as seeding
from maxim.utils.seeding import seed_all

_SRC = Path(__file__).resolve().parents[2] / "src" / "maxim"
_SCOPED = [
    _SRC / "default_network",
    _SRC / "attention",
    _SRC / "spatial",
    _SRC / "decisions" / "significance.py",
]
# Names a type annotation may take from the modules (``rng: random.Random``); never called in scope.
_TYPE_NAMES = {"Random", "Generator"}


@pytest.fixture(autouse=True)
def _isolate_seed_state(monkeypatch) -> Iterator[None]:
    """``seed_all`` sets process-wide state (the seed, the owned counts, both global streams, PYTHONHASHSEED);
    put all of it back so no later test runs seeded."""
    with seeding._owned_lock:
        saved = (seeding._global_seed, dict(seeding._owned_counts))
    py_state, np_state = random.getstate(), np.random.get_state()
    torch = sys.modules.get("torch")
    torch_state = torch.random.get_rng_state() if torch is not None else None
    hashseed = os.environ.get("PYTHONHASHSEED")  # seed_all writes it directly: put back exactly what was there
    yield
    if hashseed is None:
        os.environ.pop("PYTHONHASHSEED", None)
    else:
        os.environ["PYTHONHASHSEED"] = hashseed
    if torch is not None and torch_state is not None:
        torch.random.set_rng_state(torch_state)
    with seeding._owned_lock:
        seeding._global_seed = saved[0]
        seeding._owned_counts.clear()
        seeding._owned_counts.update(saved[1])
    random.setstate(py_state)
    np.random.set_state(np_state)


def _scoped_files() -> list[Path]:
    files: list[Path] = []
    for p in _SCOPED:
        files.extend(sorted(p.rglob("*.py")) if p.is_dir() else [p])
    return files


def _annotation_nodes(tree: ast.AST) -> set[int]:
    """ids of every node inside an annotation (arguments, returns, annotated assignments)."""
    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for a in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                if a is not None and a.annotation is not None:
                    roots.append(a.annotation)
            if node.returns is not None:
                roots.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            roots.append(node.annotation)
    return {id(n) for r in roots for n in ast.walk(r)}


def _global_draws(path: Path) -> list[str]:
    """Every use, in ``path``, of the stdlib ``random`` module or of ``numpy.random`` other than a type annotation:
    a call into either (a global draw, or a generator built outside ``owned_rng`` / ``owned_np_rng``, whose seed
    would not derive from ``seed_all``), the module object itself (``self._rng = random``, ``getattr(random, ...)``),
    a name imported from either, a star import, or an ``__import__`` / ``importlib`` of either."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    in_annotation = _annotation_nodes(tree)
    random_aliases: set[str] = set()
    np_aliases: set[str] = set()
    np_random_aliases: set[str] = set()
    imported: dict[str, str] = {}  # local name -> "random.f" / "np.random.f"
    type_names: dict[str, str] = {}  # local name of an imported Random / Generator: an annotation, never a call
    hits: list[str] = []

    def where(node: ast.AST) -> str:
        rel = path.relative_to(_SRC) if path.is_relative_to(_SRC) else path.name
        return f"{rel}:{getattr(node, 'lineno', 0)}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "random":
                    random_aliases.add(a.asname or "random")
                elif a.name == "numpy":
                    np_aliases.add(a.asname or "numpy")
                elif a.name == "numpy.random":
                    (np_random_aliases if a.asname else np_aliases).add(a.asname or "numpy")
        elif isinstance(node, ast.ImportFrom) and node.module in ("random", "numpy.random", "numpy"):
            for a in node.names:
                if a.name == "*":
                    hits.append(f"{where(node)} from {node.module} import *")
                elif node.module == "numpy":
                    if a.name == "random":
                        np_random_aliases.add(a.asname or "random")
                elif a.name in _TYPE_NAMES:
                    prefix = "random" if node.module == "random" else "np.random"
                    type_names[a.asname or a.name] = f"{prefix}.{a.name}"
                else:
                    prefix = "random" if node.module == "random" else "np.random"
                    imported[a.asname or a.name] = f"{prefix}.{a.name}"
                    hits.append(f"{where(node)} from {node.module} import {a.name}")
        elif isinstance(node, ast.Call):
            f = node.func
            is_import = (isinstance(f, ast.Name) and f.id == "__import__") or (
                isinstance(f, ast.Attribute) and f.attr == "import_module"
            )
            first = node.args[0] if node.args else None
            if is_import and isinstance(first, ast.Constant) and first.value in ("random", "numpy.random", "numpy"):
                hits.append(f"{where(node)} dynamic import of {first.value}")

    for node in ast.walk(tree):
        if id(node) in in_annotation:
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in random_aliases or node.id in np_random_aliases:
                hits.append(f"{where(node)} use of {node.id}")
            elif node.id in imported:
                hits.append(f"{where(node)} {imported[node.id]}")
            elif node.id in type_names:
                hits.append(f"{where(node)} {type_names[node.id]} outside an annotation")
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "random"
            and isinstance(node.value, ast.Name)
            and node.value.id in np_aliases
        ):
            hits.append(f"{where(node)} use of np.random")
    return hits


def test_no_scoped_module_draws_from_a_process_global_generator() -> None:
    hits = [h for p in _scoped_files() for h in _global_draws(p)]
    assert hits == []


def test_the_scan_sees_each_form_of_a_global_draw(tmp_path) -> None:
    """The scan's own guard: every spelling of a use of either module is caught, and an annotation is not."""
    probe = tmp_path / "probe_1305_scan.py"
    lines = [
        "import random",
        "import random as r2",
        "import numpy as np",
        "from numpy import random as npr",
        "from random import uniform",  # 1: the import
        "from numpy.random import choice",  # 2: the import
        "from random import *",  # 3
        "from random import Random",  # a type name: not a hit by itself
        "random.uniform(0, 1)",  # 4
        "r2.random()",  # 5
        "np.random.choice(3)",  # 6
        "npr.rand()",  # 7
        "uniform(0, 1)",  # 8
        "choice(3)",  # 9
        "random.Random(1).random()",  # 10: a generator not from owned_rng
        "np.random.default_rng(1).random()",  # 11
        "u = random.uniform",  # 12
        "rng = random",  # 13: the module as a generator
        "r = np.random",  # 14
        "getattr(random, 'uniform')()",  # 15
        "__import__('random')",  # 16
        "Random(5)",  # 17: a generator built from the imported type name
        "def f(rng: random.Random, g: np.random.Generator) -> random.Random: ...",  # annotations: not hits
        "x: random.Random",  # not a hit
    ]
    probe.write_text("\n".join(lines) + "\n", encoding="utf-8")
    hits = _global_draws(probe)
    assert len(hits) == 17, hits


def _significance_draws(tmp_path: Path) -> list[float]:
    from maxim.decisions.significance import SignificanceWeightLearner

    learner = SignificanceWeightLearner(str(tmp_path / "absent.json"), hippocampus=None)
    return [w.weight for w in learner.weights.values()]


def _salience_draws() -> list[tuple[float, float]]:
    from maxim.attention.salience_map import SalienceMap

    smap = SalienceMap()
    return [smap.sample_target(avoid_current=False) for _ in range(20)]


def _dn_draws() -> list[Any]:
    from maxim.default_network import DefaultNetwork, DefaultNetworkConfig

    dn = DefaultNetwork(None, config=DefaultNetworkConfig(enabled=False), closed_by="session")
    try:
        exploration = [dn._generate_exploration_target() for _ in range(5)]
        dn._gaze_history.record_gaze((100.0, 120.0))
        return [exploration, dn.get_opposite_position()]  # the first exploration delay is drawn before these
    finally:
        dn.close()


def test_seeded_draws_replay_whatever_else_drew_globally(tmp_path) -> None:
    seed_all(1305)
    first = (_significance_draws(tmp_path), _salience_draws(), _dn_draws())
    seed_all(1305)
    random.random()  # another thread's draw from the global streams, between the seed and the calls
    np.random.random()
    second = (_significance_draws(tmp_path), _salience_draws(), _dn_draws())
    assert first == second


def test_a_draw_in_the_scoped_modules_does_not_advance_the_global_streams(tmp_path) -> None:
    seed_all(1305)
    expected = (random.random(), np.random.random())
    seed_all(1305)
    _significance_draws(tmp_path)
    _salience_draws()
    _dn_draws()
    assert (random.random(), np.random.random()) == expected


def _owners() -> list[tuple[str, Callable[[], Any], str]]:
    """Every owner the scope names, how to build one cheaply, and the attribute holding its generator."""
    from maxim.attention.attention_network import AttentionNetwork
    from maxim.attention.gaze_controller import GazeController
    from maxim.attention.salience_map import SalienceMap
    from maxim.decisions.significance import SignificanceWeightLearner
    from maxim.default_network.behaviors.idle import IdleScan, Microsaccades
    from maxim.default_network.behaviors.turn_around import TurnAround
    from maxim.spatial.spatial_map import SpatialMap

    return [
        ("AttentionNetwork", AttentionNetwork, "_rng"),
        ("GazeController", GazeController, "_rng"),
        ("SalienceMap", SalienceMap, "_np_rng"),
        ("SignificanceWeightLearner", lambda: SignificanceWeightLearner("/nonexistent/1305.json", None), "_rng"),
        ("IdleScan", IdleScan, "_rng"),
        ("Microsaccades", Microsaccades, "_rng"),
        ("TurnAround", TurnAround, "_rng"),
        ("SpatialMap", SpatialMap, "_rng"),
    ]


def _state(gen: Any) -> Any:
    return gen.getstate() if isinstance(gen, random.Random) else gen.bit_generator.state


@pytest.mark.parametrize("name", [o[0] for o in _owners()] + ["DefaultNetwork"])
def test_each_owner_holds_a_generator_seeded_from_seed_all(name: str) -> None:
    """Built twice after the same ``seed_all``, an owner's generator starts in the same state (so it derives from
    the seed, not OS entropy or a module), and two instances built after one seed differ (per-instance streams)."""
    if name == "DefaultNetwork":
        from maxim.default_network import DefaultNetwork, DefaultNetworkConfig

        def build() -> Any:
            dn = DefaultNetwork(None, config=DefaultNetworkConfig(enabled=False), closed_by="session")
            dn.close()
            return dn

        factory, attr = build, "_dn_rng"
    else:
        (factory, attr) = next((f, a) for n, f, a in _owners() if n == name)
    seed_all(1305)
    first, second = factory(), factory()
    seed_all(1305)
    again = factory()
    gen = getattr(first, attr)
    assert isinstance(gen, (random.Random, np.random.Generator))
    assert gen is not random and _state(gen) == _state(getattr(again, attr))
    assert _state(getattr(second, attr)) != _state(gen)


def test_the_movement_helpers_take_the_callers_generator() -> None:
    """Their ``rng`` is required: a call that forgets it is a TypeError, never a draw from a shared stream."""
    from maxim.default_network.movement_utils import (
        compute_dynamic_duration,
        compute_opposite_position,
        suggest_exploration_direction,
    )

    for call in (
        lambda **kw: compute_dynamic_duration((0, 0), (320, 240), **kw),
        lambda **kw: compute_opposite_position((100, 100), **kw),
        lambda **kw: suggest_exploration_direction((100, 100), **kw),
    ):
        with pytest.raises(TypeError):
            call()
        state = random.getstate()
        assert call(rng=random.Random(3)) == call(rng=random.Random(3))
        assert random.getstate() == state


def _every_draw_site() -> list[Any]:
    """One call into each draw site the fix reroutes, from objects built after the seed, recording what it drew."""
    from maxim.attention.attention_network import AttentionNetwork
    from maxim.attention.gaze_controller import GazeController
    from maxim.default_network import DefaultNetwork, DefaultNetworkConfig
    from maxim.default_network.behaviors.base import BehaviorState
    from maxim.default_network.behaviors.idle import IdleScan, Microsaccades
    from maxim.default_network.behaviors.turn_around import TurnAround
    from maxim.spatial.spatial_map import SpatialMap

    out: list[Any] = []
    out.append([AttentionNetwork().get_next_target() for _ in range(5)])
    out.append([GazeController()._sample_fixation_duration() for _ in range(5)])
    scan = IdleScan(idle_timeout=0.0)
    out.append([scan._pick_zone_waypoint() for _ in range(5)])
    scan.evaluate([], BehaviorState())
    out.append((scan._current_waypoint, scan._waypoint_dwell_time, scan._interpolation_progress))
    saccade = Microsaccades(fixation_timeout=0.0)
    out.append(saccade.evaluate([], BehaviorState()).metadata)
    turn = TurnAround()
    turn._head_yaw = 0.95 * turn.max_yaw  # at its left limit, with something interesting on the left edge
    proposal = turn.evaluate([{"class_id": 1, "bbox": [0, 100, 20, 140], "conf": 0.9}], BehaviorState(interests={1}))
    out.append(proposal.metadata if proposal is not None else None)
    out.append([SpatialMap().get_safe_exploration_target() for _ in range(5)])
    dn = DefaultNetwork(None, config=DefaultNetworkConfig(enabled=False), closed_by="session")
    try:
        dn._gaze_history.record_gaze((100.0, 120.0))
        dn._spatial_map = None  # the fallback draws from the network's own generator
        out.append([dn._generate_exploration_target() for _ in range(3)])
        dn.look_opposite()  # draws the opposite position and the movement duration, then finds no motor
        out.append(dn.to_context_str().split("[EXPLORATION]")[1])
    finally:
        dn.close()
    return out


def test_every_rerouted_draw_site_replays_and_leaves_the_global_streams_alone() -> None:
    seed_all(1305)
    expected_global = (random.random(), np.random.random())
    seed_all(1305)
    first = _every_draw_site()
    assert (random.random(), np.random.random()) == expected_global
    seed_all(1305)
    random.random()  # another thread's global draws in between
    np.random.random()
    assert _every_draw_site() == first
    assert first[5] is not None  # the turn really fired and drew its duration
