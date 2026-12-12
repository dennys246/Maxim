"""#1263 (ConceptExtractor part): no ConceptExtractor worker outlives the test that started it.

A ``MemoryHub`` starts a ``concept-extractor-worker`` thread when its background workers start, and the hub's
``shutdown()`` (or a session end, or the agent's ``shutdown()``) stops it. #1263's rule is that whoever starts a worker
stops it, so a test that builds a bio stack, a hub or an agent owns that worker and must stop it in its teardown. No
end-of-run sweep by thread name.

A probe measured 150 such threads still alive at the end of a fast run of the tests that build stacks, hubs and agents
(132 tests in 23 files, 2026-12-11); a later full fast-suite run found 24 more in 2 files that build Minecraft AUTs. The
gate runs one leaking test from each of those 25 files in a child pytest, with a small plugin that records any
extractor thread a test leaves alive after its own teardown, and asserts there are none.
It SAMPLES the class (one test per file); the general guard is ``1263.thread-guard`` (a conftest check on every test),
which subsumes this gate when it lands. A renamed test fails it loudly (the ran-count check), never silently.

The shipped side: ``BioStack.on_session_end()`` stops the worker ``build_bio_stack`` started (owner decision
2026-12-11). Survival-world harness teardowns that end a still-open, non-loop session through the stack's end alone
(after the water trial's reopen, for one) used to leave one worker running per row in a multi-row process.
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
    # Found by the full fast-suite probe (2026-12-11), not by the first, name-filtered one.
    "tests/unit/test_substrate_policy_hook.py::test_a_policy_picks_in_place_of_recommend_action",
    "tests/unit/test_water_trial_encoding.py::test_shipped_body_at_defaults_passes_and_records_its_identity",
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


def test_no_test_leaves_a_concept_extractor_worker_running(tmp_path: Path) -> None:
    ran, leaked = _run_probe(tmp_path, LEAKING_TESTS)
    assert len(ran) == len(LEAKING_TESTS), f"expected {len(LEAKING_TESTS)} tests, ran {len(ran)}: a test id drifted"
    not_passed = {nodeid: outcome for nodeid, outcome in ran.items() if outcome != "passed"}
    # A sampled test that fails or skips before building anything would leak nothing and hide its file's leaks.
    assert not not_passed, f"sampled test(s) did not pass, so their leak check proves nothing: {not_passed}"
    assert leaked == [], f"{len(leaked)} test(s) left a concept-extractor-worker running:\n" + "\n".join(leaked)


def test_the_stack_end_stops_the_worker_its_builder_started_and_the_next_session_revives_it(
    tmp_path: Path, owned
) -> None:
    """The shipped seam (owner decision 2026-12-11): ``BioStack.on_session_end`` stops the extractor worker that
    ``build_bio_stack`` started, so a harness that ends the stack (the Minecraft harness, the survival-world scripts)
    leaves no worker behind. The stop is not terminal: the hub's next session start restarts it."""
    from maxim.runtime.bio_stack import build_bio_stack

    bio = owned(build_bio_stack(agent_id="ce_owned_1263", persistence_dir=tmp_path))
    extractor = bio.memory_hub._concept_extractor
    assert extractor is not None and extractor.is_running(), "precondition: the builder started the worker"
    worker = extractor._worker

    bio.on_session_end()

    assert not extractor.is_running()
    assert not worker.is_alive(), "the stack's end joined the worker it stopped"

    bio.memory_hub.on_session_start(owner=bio)
    assert extractor.is_running(), "the next session start restarts the worker"


def test_owned_refuses_an_object_that_holds_no_hub(owned) -> None:
    with pytest.raises(TypeError, match="holds no MemoryHub"):
        owned(object())


def test_the_stack_end_leaves_the_worker_of_a_session_a_live_loop_holds(tmp_path: Path, owned) -> None:
    """A stack end while a live loop still holds the hub's session (a ``SessionHeld`` at a second loop's entry still
    runs that harness's ``finally``) must not stop the holder's worker: the holder keeps capturing, and its own end
    stops the worker after flushing."""
    from maxim.runtime.bio_stack import build_bio_stack

    bio = owned(build_bio_stack(agent_id="ce_owned_1263_live", persistence_dir=tmp_path))
    extractor = bio.memory_hub._concept_extractor
    holder = object()
    bio.memory_hub.on_session_start(owner=holder, live=True)

    bio.on_session_end()

    assert extractor.is_running(), "the live loop's session keeps its extractor until that loop's own end"


def test_a_re_claim_of_a_session_still_open_restarts_the_worker_the_stack_end_stopped(tmp_path: Path, owned) -> None:
    """A harness holds a non-loop session, the stack ends (stopping the worker), then the harness re-claims the same
    open session (the water trial's reopen after a loop that never claimed it). The re-claim returns the same ticket
    and must leave the worker running: before, capture went on with extraction dead, and the session's end waited out
    a flush on the stopped worker."""
    from maxim.runtime.bio_stack import build_bio_stack

    bio = owned(build_bio_stack(agent_id="ce_owned_1263_reclaim", persistence_dir=tmp_path))
    hub = bio.memory_hub
    harness = object()
    first = hub.on_session_start(owner=harness)
    bio.on_session_end()
    assert not hub._concept_extractor.is_running(), "precondition: the stack's end stopped the worker"

    again = hub.on_session_start(owner=harness)

    assert again is first, "precondition: a re-claim of the open session, not a fresh open"
    assert hub._concept_extractor.is_running()


def test_stopping_the_workers_never_raises(tmp_path: Path, owned, caplog: pytest.LogCaptureFixture) -> None:
    """``stop_background_workers`` sits on the save path (the session end's phase a, the robot teardown): a defect in
    the extractor is reported through ``log_swallowed_exception`` (WARNING on a site's first fire in a process, DEBUG
    after), never raised past it."""
    import logging

    from maxim.runtime.bio_stack import build_bio_stack

    hub = owned(build_bio_stack(agent_id="ce_owned_1263_raise", persistence_dir=tmp_path)).memory_hub
    extractor = hub._concept_extractor

    def _broken() -> bool:
        raise RuntimeError("is_running blew up")

    real = extractor.is_running
    extractor.is_running = _broken
    try:
        with caplog.at_level(logging.DEBUG, logger="maxim"):
            hub.stop_background_workers(defer_to_live_session=True)
    finally:
        extractor.is_running = real
    assert any("site=memory_hub.py:stop_background_workers" in r.getMessage() for r in caplog.records)


def test_a_failed_restart_on_a_re_claim_is_reported_never_raised(
    tmp_path: Path, owned, caplog: pytest.LogCaptureFixture
) -> None:
    """The re-claim's restart is best effort: a defect is reported through ``log_swallowed_exception`` and the claim
    still returns its ticket."""
    import logging

    from maxim.runtime.bio_stack import build_bio_stack

    hub = owned(build_bio_stack(agent_id="ce_owned_1263_restart", persistence_dir=tmp_path)).memory_hub
    harness = object()
    first = hub.on_session_start(owner=harness)

    def _broken() -> bool:
        raise RuntimeError("restart blew up")

    hub.start_background_workers = _broken
    with caplog.at_level(logging.DEBUG, logger="maxim"):
        again = hub.on_session_start(owner=harness)
    assert again is first
    assert any("site=memory_hub.py:on_session_start:reclaim_restart_worker" in r.getMessage() for r in caplog.records)
