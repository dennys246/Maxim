"""Characterization for the AUT build (``start_simulation_mode``'s P1), ahead of its move into ``build_aut`` (S2).

These pin what P1 does today on the two paths the golden arms do not reach, so the verbatim move is checked by
behaviour on them too (docs/plans/orchestrator_simrun_approach.md §6, "Characterization first"):

- ``debug`` attaches the bio-system tracers to the AUT's own Hippocampus, NAc and ATL, once each;
- ``MAXIM_EXP44_CAPTURE_LOG`` installs the Exp 44 paired-prompt capture on the AUT's ``LLMWorker`` with that path.

Both drive the real ``start_simulation_mode`` offline through ``tests/unit/_orch_harness.py`` (the narrator arm).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from tests.unit._orch_harness import run_arm


@pytest.mark.timeout(240)
def test_debug_attaches_each_bio_tracer_to_the_auts_own_system_once(tmp_path: Path) -> None:
    from maxim.decisions import nac_tracer
    from maxim.decisions.nac import NAc
    from maxim.memory import atl_tracer, hippo_tracer
    from maxim.memory.hippocampus import Hippocampus

    attached: dict[str, list[Any]] = {"hippocampus": [], "nac": [], "atl": []}

    def _spy(kind: str) -> Any:
        return lambda system: attached[kind].append(system)

    trace = run_arm(
        "narrator",
        tmp_path,
        spec_overrides={"kwargs": {"debug": True}},
        extra_patches=(
            (hippo_tracer, "HippocampusTracer", _spy("hippocampus")),
            (nac_tracer, "NacTracer", _spy("nac")),
            (atl_tracer, "ATLTracer", _spy("atl")),
        ),
    )

    assert trace["result"]["finish_reason"] == "completed", trace["result"]
    assert [type(h) for h in attached["hippocampus"]] == [Hippocampus], attached
    assert [type(n) for n in attached["nac"]] == [NAc], attached
    assert len(attached["atl"]) == 1 and attached["atl"][0] is not None, attached


@pytest.mark.timeout(240)
def test_the_exp44_capture_is_installed_on_the_auts_llm_worker(tmp_path: Path) -> None:
    """The run loads the capture script by path (a module that is never put in ``sys.modules``), so the stub
    standing in for it records each install in a file."""
    calls = tmp_path / "capture_calls.txt"
    hook = tmp_path / "capture_hook.py"
    hook.write_text(
        "def install_capture(worker, log_path):\n"
        f"    with open({str(calls)!r}, 'a') as fh:\n"
        "        fh.write(f'{type(worker).__module__}.{type(worker).__name__} {log_path}\\n')\n"
    )
    real_spec = importlib.util.spec_from_file_location
    loads: list[str] = []

    def _spec(name: str, location: Any, *args: Any, **kwargs: Any) -> Any:
        if name != "_exp44_capture":
            return real_spec(name, location, *args, **kwargs)
        loads.append(Path(location).name)
        return real_spec("_exp44_capture_stub", hook)

    log_path = str(tmp_path / "exp44.jsonl")
    trace = run_arm(
        "narrator",
        tmp_path,
        spec_overrides={"env": {"MAXIM_EXP44_CAPTURE_LOG": log_path}},
        extra_patches=((importlib.util, "spec_from_file_location", _spec),),
    )

    assert trace["result"]["finish_reason"] == "completed", trace["result"]
    assert loads == ["capture_paired_prompts.py"], "the shipped script's path, loaded once, for the AUT"
    assert calls.read_text().splitlines() == [f"maxim.agents.llm_worker.LLMWorker {log_path}"]
