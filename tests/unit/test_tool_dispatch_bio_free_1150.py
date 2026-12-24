"""#1150 PR A guards (B2 prerequisite 2). Both were committed as
``xfail(strict=True)`` red gates before PR A's fix commit: ``runtime.tool_dispatch`` is bio-free at import, and
``execute_and_learn`` runs with every learner handle ``None``, as ``maxim_all_off`` passes them.

Both checks run in a FRESH interpreter (a subprocess), because an import check inside the suite's own
process sees whatever earlier tests already loaded. An AST check on ``tool_dispatch``'s own file is not
enough either: the function-local imports in ``record_outcome`` (E3, E4) and ``_stash_timeout_retry`` (E5)
fire only on a call (docs/plans/execute_and_learn_1150_approach.md §2).

G2 binds ``rec_outcome`` to the REAL ``tool_dispatch.record_outcome`` exactly as
``loop_setup.py`` does (``functools.partial(_td.record_outcome, drive_relief_only=...)``): a mock would skip
the call-time imports, and the deletion probe "re-add the import" would stay green.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

from tests._child_env import isolation_env, without_maxim_overrides


SRC = Path(__file__).resolve().parents[2] / "src"

# baseline_floors.md §Guards: the packages LAYER_RULES["baselines"] denies that are bio, plus ``time`` (the SCN).
BIO_PACKAGES = (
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
    "time",
)

_PRELUDE = textwrap.dedent(
    """
    import json, sys
    BIO = set(json.loads(sys.argv[1]))

    import maxim
    from pathlib import Path
    assert Path(maxim.__file__).resolve().is_relative_to(Path(sys.argv[2]).resolve()), maxim.__file__

    def bio_loaded():
        return sorted(m for m in sys.modules if m.startswith("maxim.") and m.split(".")[1] in BIO)
    """
)

_IMPORT_PROBE = _PRELUDE + textwrap.dedent(
    """
    import maxim.runtime.tool_dispatch  # noqa: F401
    print(json.dumps({"bio": bio_loaded()}))
    """
)

_CALL_PROBE = _PRELUDE + textwrap.dedent(
    """
    import functools
    from types import SimpleNamespace

    import maxim.runtime.tool_dispatch as td

    swallowed = []
    _real_swallow = td.log_swallowed_exception

    def _spy(e=None, *a, **k):
        swallowed.append(k.get("operation") or k.get("site") or repr(e))
        return _real_swallow(e, *a, **k)

    td.log_swallowed_exception = _spy

    class Executor:
        registry = None
        def effective_operational_mode(self):
            return None
        def execute(self, action):
            return SimpleNamespace(success=True, output="done", error=None)

    class State:
        def __init__(self):
            self.data = {}
        def update(self, *a, **k):
            pass
        def mark_failure(self, *a, **k):
            pass

    class Environment:
        def step(self, result):
            return {}

    class Audit:
        def log_action(self, **k):
            pass

    class Pool:
        def add_outcome(self, *a, **k):
            pass

    class Cache:
        def invalidate(self, *a, **k):
            pass

    from maxim.utils.input_source import InputSource

    sim = SimpleNamespace(
        is_sim_mode=False,
        log=lambda *a, **k: None,
        resolve_timeout_retry=lambda timeout_s: "yes",
        answer_source=lambda: InputSource.LOOP,
    )
    rec_outcome = functools.partial(td.record_outcome, drive_relief_only=False)
    proposal = SimpleNamespace(reasoning="probe", citations=[], cluster_id=None, clusters=None)

    results = {}
    for case, action in (
        ("ordinary", {"tool_name": "probe_tool", "params": {}}),
        ("timeout_retry", {"tool_name": "probe_tool", "params": {}, "_timeout_retry": True}),
    ):
        outcome = td.execute_and_learn(
            agent=None,
            agent_name="aut",
            agent_id="aut_1150",
            executor=Executor(),
            sim=sim,
            state=State(),
            environment=Environment(),
            memory=None,
            hippocampus=None,
            memory_hub=None,
            result_cache=Cache(),
            autonomy_controller=Audit(),
            rec_outcome=rec_outcome,
            recent_outcomes=[],
            max_recent=5,
            llm_worker=None,
            context_pool=Pool(),
            nac=None,
            run_id="run_1150",
            overlay={},
            action=action,
            confidence=0.9,
            proposal=proposal,
            observation=None,
            human_involved=False,
        )
        results[case] = {"raised": outcome.raised, "success": outcome.success}
    print(json.dumps({"bio": bio_loaded(), "swallowed": swallowed, "results": results}))
    """
)


def _run(probe: str, tmp_path: Path) -> dict:
    env = {
        **without_maxim_overrides(),
        "PYTHONPATH": str(SRC),
        "HOME": str(tmp_path),
        **isolation_env(),  # beside HOME: the host's /etc/cloudflared and LLM spawn records never reach the child
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe, json.dumps(BIO_PACKAGES), str(SRC)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_tool_dispatch_imports_no_bio_package(tmp_path: Path) -> None:
    """G1: a fresh ``import maxim.runtime.tool_dispatch`` loads no module from a bio package."""
    report = _run(_IMPORT_PROBE, tmp_path)
    assert report["bio"] == [], report["bio"]


def test_execute_and_learn_runs_with_every_learner_absent(tmp_path: Path) -> None:
    """G2: with ``nac``, ``hippocampus``, ``memory_hub`` and ``memory`` all ``None``, an ordinary action and a
    timeout-retry action both run without raising, without one swallowed exception, and without loading a
    bio module."""
    report = _run(_CALL_PROBE, tmp_path)
    assert report["results"] == {
        "ordinary": {"raised": False, "success": True},
        "timeout_retry": {"raised": False, "success": True},
    }, report["results"]
    assert report["swallowed"] == [], report["swallowed"]
    assert report["bio"] == [], report["bio"]


def test_store_action_stores_nothing_without_a_memory_and_swallows_nothing(monkeypatch) -> None:
    """The ``memory=None`` skip, in process (G2 reaches it only in its subprocess): no store and no swallowed
    exception without a memory; with one, exactly the store ``execute_and_learn`` made inline before #1150."""
    from types import SimpleNamespace

    from maxim.runtime import tool_dispatch as td

    swallowed: list[object] = []
    monkeypatch.setattr(td, "log_swallowed_exception", lambda *a, **k: swallowed.append((a, k)))
    action = {"tool_name": "probe_tool", "params": {}}
    proposal = SimpleNamespace(reasoning="probe")
    result = SimpleNamespace(output="done", success=True)

    td._store_action(None, action, proposal, result)
    assert swallowed == []

    stored: list[dict] = []

    class Memory:
        def store_raw(self, **kwargs):
            stored.append(kwargs)

    td._store_action(Memory(), action, proposal, result)
    assert stored == [
        {
            "content": {"action": action, "reasoning": "probe", "result": "done", "success": True},
            "metadata": {"type": "action_execution"},
        }
    ]
    assert swallowed == []
