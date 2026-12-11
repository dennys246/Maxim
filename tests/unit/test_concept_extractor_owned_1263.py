"""#1263 (ConceptExtractor part): no ConceptExtractor worker outlives the test that started it.

A ``MemoryHub`` starts a ``concept-extractor-worker`` thread when its background workers start, and the hub's
``shutdown()`` (or a session end, or the agent's ``shutdown()``) stops it. #1263's rule is that whoever starts a worker
stops it, so a test that builds a bio stack, a hub or an agent owns that worker and must stop it in its teardown. No
end-of-run sweep by thread name.

A probe measured 150 such threads still alive at the end of a fast run of the tests that build stacks, hubs and agents
(132 tests in 23 files, 2026-12-11). The gate runs one leaking test from each of those files in a child pytest, with a
small plugin that records any extractor thread a test leaves alive after its own teardown, and asserts there are none.
It SAMPLES the class (one test per file); the general guard is ``1263.thread-guard`` (a conftest check on every test),
which subsumes this gate when it lands. A renamed test fails it loudly (the ran-count check), never silently.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# One test per file the 2026-12-11 probe found leaking (the first leaking test of each file, in run order).
LEAKING_TESTS = (
    "tests/unit/test_clear_memory_1337.py::test_clear_memory_all_leaves_no_agent_state_in_any_agent_home",
    "tests/unit/test_agent_factory.py::TestAgentFactory::test_create_agent_returns_instance",
    "tests/unit/test_temporal_credit.py::TestBioStackIntegration::test_build_bio_stack_has_distributor",
    "tests/unit/test_water_trial_smoke.py::test_settle_guard_refuses_rain_and_an_absent_key",
    "tests/unit/test_memory_unknown_outcome_843.py::test_a_plain_semantic_memory_is_reinforced_once_per_episode",
    "tests/unit/test_agent_isolation.py::TestSCNConstructor::test_factory_binds_per_agent_scn_path",
    "tests/unit/test_load_agent_restore_contract.py::test_atl_is_restored_before_load_agent_returns",
    "tests/unit/test_b1_floor_run.py::test_affordances_with_required_params_refuse_empty_params_before_execute",
    "tests/unit/test_prune_dangling_refs_1438.py"
    "::test_a_memory_missing_from_the_saved_hippocampus_is_pruned_from_atl_and_counted",
    "tests/unit/test_build_memory_hub.py::TestBuildMemoryHub::test_atl_forwarded",
    "tests/unit/test_interoceptive_outcome.py::test_record_iff_an_agent_bound_body_and_the_tool_ran",
    "tests/unit/test_session_end_phases_1438.py"
    "::test_a_restored_concept_ref_is_cleaned_when_its_memory_is_deleted_next_session",
    "tests/unit/test_scn_oscillator_feedback.py::TestBioStackOscillatorEnabled::test_oscillator_enabled_in_bio_stack",
    "tests/unit/test_build_bio_stack.py::TestBuildBioStackCore::test_returns_bio_stack_instance",
    "tests/unit/test_bio_stack_persistence_paths.py::test_core_systems_have_a_persistence_path[hippocampus-config]",
    "tests/unit/test_memory_2s_d_situation_cue.py"
    "::test_the_hub_refuses_to_hand_over_a_cue_it_does_not_have_and_resets_at_session_start",
    "tests/unit/test_substrate_recognition.py::TestDualPathWiring::test_memory_hub_substrate_enabled_with_flag",
    "tests/unit/test_water_trial_lethal.py::test_lethal_event_surface_by_own_escape_teleports_before_the_loop_stops",
    "tests/unit/test_memory_strategy_config.py::test_every_builder_threads_the_one_resolver",
    "tests/unit/test_experience_clock_decay.py::test_s0_which_builders_give_a_nac_without_a_hippocampus",
    "tests/integration/test_persistent_agent_campaign.py::TestAdoption::test_adoption_binds_persistent_systems",
    "tests/integration/test_multi_agent_attribution.py"
    "::TestMultiAgentNacAttribution::test_concurrent_record_outcome_isolates_per_agent_nac",
    "tests/integration/test_cross_session_persistence.py"
    "::TestLoadPersistedOptOut::test_load_persisted_false_starts_fresh_but_keeps_write_paths",
)

_PROBE = textwrap.dedent(
    '''
    """Record each test that leaves a concept-extractor worker alive after its own teardown."""
    import json, os, threading, time

    _OUT = os.environ["CE_LEAK_OUT"]
    _before = {}
    _ran = []
    _outcome = {}

    def _alive():
        return {t.ident for t in threading.enumerate() if t.name == "concept-extractor-worker" and t.is_alive()}

    def pytest_runtest_setup(item):
        _before[item.nodeid] = _alive()

    def pytest_runtest_logreport(report):
        # A test's outcome is its worst phase: a failed or skipped setup/call/teardown is never "passed".
        prior = _outcome.get(report.nodeid, "passed")
        if report.outcome != "passed" and prior == "passed":
            _outcome[report.nodeid] = report.outcome
        else:
            _outcome.setdefault(report.nodeid, prior)

    def pytest_runtest_logfinish(nodeid, location):
        _ran.append(nodeid)
        new = _alive() - _before.pop(nodeid, set())
        if new:
            time.sleep(1.0)  # a worker told to stop exits within its 0.5 s queue poll
            new &= _alive()
        if new:
            with open(_OUT, "a") as f:
                f.write(json.dumps({"leaked": nodeid, "threads": len(new)}) + "\\n")

    def pytest_sessionfinish(session):
        with open(_OUT, "a") as f:
            f.write(json.dumps({"ran": _ran, "outcome": _outcome}) + "\\n")
    '''
)


def _run_probe(tmp_path: Path, nodeids: tuple[str, ...]) -> tuple[dict[str, str], list[str]]:
    """Run *nodeids* in a child pytest with the probe; return ({test that ran: its outcome}, tests that leaked)."""
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "ce_leak_probe_1263.py").write_text(_PROBE)
    out = tmp_path / "leaks.jsonl"
    env = dict(os.environ)
    env["CE_LEAK_OUT"] = str(out)
    env["PYTHONPATH"] = os.pathsep.join([str(plugin_dir), str(REPO / "src"), env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "ce_leak_probe_1263", "-p", "no:cacheprovider", *nodeids],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    final = next((r for r in rows if "ran" in r), {"ran": [], "outcome": {}})
    leaked = [r["leaked"] for r in rows if "leaked" in r]
    detail = f"(rc={proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    assert final["ran"], f"the child pytest ran nothing {detail}"
    return {nodeid: final["outcome"].get(nodeid, "unreported") for nodeid in final["ran"]}, leaked


def test_the_probe_sees_a_worker_a_test_leaves_running(tmp_path: Path) -> None:
    """Precondition (green): the probe catches a leak, so an empty leak list below is not a blind probe."""
    leaky = tmp_path / "test_leaky_1263.py"
    leaky.write_text(
        textwrap.dedent(
            """
            import threading

            def test_leaves_a_worker():
                stop = threading.Event()
                threading.Thread(target=stop.wait, name="concept-extractor-worker", daemon=True).start()
                test_leaves_a_worker.stop = stop
            """
        )
    )
    ran, leaked = _run_probe(tmp_path, (str(leaky),))
    assert list(ran.values()) == ["passed"]
    assert leaked == list(ran)


def test_the_probe_reports_a_sampled_test_that_fails_as_not_passed(tmp_path: Path) -> None:
    """Precondition (green): a sampled test that fails before building anything leaks nothing, so the gate must see
    its outcome, not only that it ran."""
    broken = tmp_path / "test_broken_1263.py"
    broken.write_text("def test_breaks_before_building():\n    raise RuntimeError('broken setup')\n")
    ran, leaked = _run_probe(tmp_path, (str(broken),))
    assert list(ran.values()) == ["failed"]
    assert leaked == []


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#1263: tests that build a stack, hub or agent leave its ConceptExtractor worker running",
)
def test_no_test_leaves_a_concept_extractor_worker_running(tmp_path: Path) -> None:
    ran, leaked = _run_probe(tmp_path, LEAKING_TESTS)
    assert len(ran) == len(LEAKING_TESTS), f"expected {len(LEAKING_TESTS)} tests, ran {len(ran)}: a test id drifted"
    not_passed = {nodeid: outcome for nodeid, outcome in ran.items() if outcome != "passed"}
    # A sampled test that fails or skips before building anything would leak nothing and hide its file's leaks.
    assert not not_passed, f"sampled test(s) did not pass, so their leak check proves nothing: {not_passed}"
    assert leaked == [], f"{len(leaked)} test(s) left a concept-extractor-worker running:\n" + "\n".join(leaked)
