"""B4 prerequisite 7b-2a: the fields a B4 row carries for the analysis, written at the source, and the pilot's launch
preflights (docs/plans/b4_prereq7_evidence_approach.md §14.6 and §14.8; prereg Amendment 1 items 10 and 16).

The row half runs ``run_benchmark``'s real B4 loop with the sims stubbed (``test_b4_block``'s fixture) and reads the
rows it wrote with the keys ``_b4_analysis`` reads, so the writer and the reader share one definition.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from maxim.simulation.bridge import SimulationBridge
from maxim.simulation.report import _examine_recall_lines, build_report
from maxim.simulation.run_evidence import NoRunEvidence
from maxim.simulation.instrumented_executor import InstrumentedExecutor
from maxim.simulation.sinks import DELIBERATION_NOOP, SYNTHETIC_TOOL_NAMES, ActionRecord, RecordingSink
from maxim.tools.narrative import RECALL_LINES_METADATA_KEY, ExamineTool
from tests.unit.test_b4_block import FIRE, RUN
from tests.unit.test_b4_harness_fence import COMMIT, PINS, _p
from tests.unit.test_memory_consumers_845 import _bridge, _hippocampus

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_analysis as X  # noqa: E402
import _b4_block as B  # noqa: E402
import _b4_fence as F  # noqa: E402
import _b4_launch as L  # noqa: E402


@pytest.fixture(scope="module")
def harness() -> Any:
    from tests.unit.test_b4_harness_fence import _load

    return _load("benchmark_cross_session")


# ─── the examine tool's structured recall count (#845) ──────────────────────


def _recall_lines(out: Any) -> Any:
    return out.metadata[RECALL_LINES_METADATA_KEY]


def test_examine_reports_how_many_recall_lines_it_showed() -> None:
    h = _hippocampus()
    h.store_observation("Yesterday the brass key opened the cellar door.")
    h.store_observation("Last week a brass key was found in the well.")
    out = ExamineTool(bridge=_bridge("A brass key glints on the table."), hippocampus=h).execute(target="brass key")
    assert _recall_lines(out) == out.output["observation"].count("You recall") == 2


def test_examine_with_nothing_notable_recalled_none() -> None:
    out = ExamineTool(hippocampus=_hippocampus()).execute(target="dragon")
    assert out.success and _recall_lines(out) == 0


def test_the_recall_count_is_the_lines_shown_under_the_five_line_cap() -> None:
    """Scene lines come first: a recall line the cap cuts was never shown, so it is not counted."""
    scene = "A brass key here. Another brass key there. A third brass key below. A fourth brass key above."
    h = _hippocampus()
    for n in range(3):
        h.store_observation(f"Long ago brass key number {n} was lost.")
    out = ExamineTool(bridge=_bridge(scene), hippocampus=h).execute(target="brass key")
    assert _recall_lines(out) == out.output["observation"].count("You recall") == 1


def test_the_count_never_reaches_the_models_follow_up() -> None:
    """The count is a measurement: it rides in ``metadata``, never in ``output``, which the follow-up reads."""
    from maxim.runtime.tool_dispatch import _followup_result_text

    h = _hippocampus()
    h.store_observation("Yesterday the brass key opened the cellar door.")
    out = ExamineTool(hippocampus=h).execute(target="brass key")
    assert set(out.output) == {"target", "observation"}
    assert RECALL_LINES_METADATA_KEY not in (_followup_result_text("examine", out.output, out, 10_000) or "")


# ─── the recorder and the report, on the production path ────────────────────


def _instrumented(h: Any) -> tuple[InstrumentedExecutor, RecordingSink]:
    from maxim.runtime.bootstrap import build_executor
    from maxim.tools.registry import ToolRegistry
    from tests.policy_helpers import TEST_POLICY

    registry = ToolRegistry()
    registry.register(ExamineTool(hippocampus=h))
    sink = RecordingSink()
    return InstrumentedExecutor(build_executor(registry, pain_bus=None, policy=TEST_POLICY), sink), sink


@pytest.mark.parametrize("name", ["examine", "look", "inspect"])
def test_a_call_that_ran_as_examine_is_counted_by_any_name(name: str) -> None:
    """``look`` runs ``ExamineTool`` through ``TOOL_ALIASES``: the recorder records what it RAN, so it counts."""
    h = _hippocampus()
    h.store_observation("Yesterday the brass key opened the cellar door.")
    executor, sink = _instrumented(h)
    executor.execute({"tool_name": name, "params": {"target": "brass key"}})
    executor.execute({"tool_name": name, "params": {"target": "dragon"}})
    [first, second] = sink.actions
    assert first.tool_name == name and first.ran_as == "examine" and first.recall_lines == 1
    assert second.recall_lines == 0
    assert _examine_recall_lines(sink.actions) == 1


def test_compression_keeps_the_count() -> None:
    sink = RecordingSink(max_actions=2)
    for n in range(3):
        sink.record(_examine(n + 1))
    assert sink.actions[0].result_output is None  # compressed
    assert _examine_recall_lines(sink.actions) == 6


def _examine(lines: Any, *, success: bool = True, tool: str = "examine", ran_as: str | None = "examine") -> Any:
    return ActionRecord(
        timestamp=0.0,
        tool_name=tool,
        result_success=success,
        result_output={"target": "t", "observation": "o"},
        ran_as=ran_as,
        recall_lines=lines,
    )


def test_the_report_sums_every_successful_examine() -> None:
    actions = [
        _examine(2),
        _examine(0),
        _examine(1, tool="look"),
        _examine(None, success=False),
        _examine(None, tool="speak", ran_as="speak"),
    ]
    assert _examine_recall_lines(actions) == 3
    assert _examine_recall_lines([]) == 0
    # A record no recorder resolved still counts by its own name.
    assert _examine_recall_lines([_examine(4, ran_as=None)]) == 4


@pytest.mark.parametrize("bad", [None, True, -1, 1.0, "2"])
def test_a_successful_examine_without_a_count_makes_the_sum_unknown(bad: Any) -> None:
    """A record without a valid count is never read as 0 lines."""
    assert _examine_recall_lines([_examine(2), _examine(bad)]) is None


def test_build_report_writes_the_count(tmp_path: Path) -> None:
    bridge = SimulationBridge(approval_exempt=True, loop_slot=NoRunEvidence("test: no run report"))
    bridge.action_sink.record(_examine(2))
    bridge.action_sink.record(_examine(1, tool="look"))
    report = build_report(
        goal="g",
        mode="m",
        bridge=bridge,
        duration_s=1.0,
        finish_reason="completed",
        started_at=1790000000.5,
        provenance={},
    )
    assert report.examine_recall_line_count == 3


# ─── the rows the harness writes ────────────────────────────────────────────


def _run_block(
    harness: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    report: dict,
    fail: Any = None,
    logged: bool = True,
):
    """``run_benchmark``'s real B4 loop over one attempt, A then B, with each sim's report given."""
    out = tmp_path / "b4_fire-1.jsonl"
    monkeypatch.setattr(harness, "b4_block_preflight", lambda b4: None)
    monkeypatch.setattr(harness, "_assert_failure_class_matches_yaml", lambda sc: None)
    monkeypatch.setattr(harness, "_is_cloud_model", lambda model: False)
    monkeypatch.setattr(harness, "copy_home_for_resume", lambda src, dst, *, digest: "d1")
    monkeypatch.setattr(harness._b4_block, "push_block_open", lambda *a, **k: "tip")
    actions = [{"tool": "look"}, {"tool": "speak"}, {"tool": DELIBERATION_NOOP}]

    def sim(**kwargs: Any) -> Any:
        if kwargs["resume_session"] and fail is not None:
            raise fail
        if logged:
            session = kwargs["data_home"] / "sim_reports" / "s"
            session.mkdir(parents=True, exist_ok=True)
            (session / "actions.jsonl").write_text("")
        return harness.SimResult(
            session_id="s",
            data_home=kwargs["data_home"],
            report=dict(report),
            actions=list(actions),
            evidence={"harness_run_id": RUN, "executed_git_hash": COMMIT},
            b4={"row_dir": "x"},
        )

    monkeypatch.setattr(harness, "run_one_sim", sim)
    pin = _p(PINS)
    b4 = harness.B4Launch(
        pins=pin,
        pinned_config_dir=tmp_path,
        workdir=tmp_path,
        language_model="m",
        server_port=8100,
        supervisor_kill_s=60,
    )
    block = B.Block(
        fire=FIRE,
        run_id=RUN,
        planned=(("fire_pit", 1, 1),),
        arms=pin.arms,
        ledger_tip="tip",
        seed_base=pin.data["seed_base"],
    )
    try:
        harness.run_benchmark(
            out_path=out,
            workdir=tmp_path / "work",
            arms=("A", "B"),
            scenarios=("fire_pit",),
            trials=1,
            model="m",
            cost_cap=100.0,
            max_turns=1,
            seed_base=0,
            mock=False,
            b4=b4,
            b4_block=block,
            b4_ledger=tmp_path,
        )
    except BaseException:  # noqa: BLE001 - a failed row aborts the fire; the test reads what was written
        if fail is None:
            raise
    return [r for r in map(json.loads, out.read_text().splitlines()) if r["record_kind"] == "harness_row"]


def test_an_ok_b4_row_carries_its_counts_and_time(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert DELIBERATION_NOOP in SYNTHETIC_TOOL_NAMES
    rows = _run_block(
        harness, tmp_path, monkeypatch, report={"duration_s": 12.5, "total_actions": 3, "examine_recall_line_count": 2}
    )
    assert [r["arm"] for r in rows] == ["A", "B"]
    for row in rows:
        assert row[X.DURATION_KEY] == 12.5
        assert row[X.NON_CONTACT_KEYS[0]] == 2  # the synthetic marker left out
        assert row[X.NON_CONTACT_KEYS[1]] == 3
        assert row[X.RECALL_LINES_KEY] == 2


def test_a_report_without_a_time_or_counts_leaves_them_none(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No 0.0 default (Amendment 1 item 16): a missing time is counted by the analysis, never a measured zero."""
    rows = _run_block(harness, tmp_path, monkeypatch, report={})
    for row in rows:
        assert row[X.DURATION_KEY] is None
        assert row[X.NON_CONTACT_KEYS[1]] is None and row[X.RECALL_LINES_KEY] is None


def test_a_session_without_its_action_log_has_no_agent_count(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_own_session`` reads a missing ``actions.jsonl`` as no actions: the count is None, never a counted 0."""
    rows = _run_block(harness, tmp_path, monkeypatch, report={"total_actions": 0}, logged=False)
    assert [r[X.NON_CONTACT_KEYS[0]] for r in rows] == [None, None]


def test_the_june_row_has_no_duration_default(harness: Any) -> None:
    sim = harness.SimResult(session_id="s", data_home=Path("."), report={}, actions=[], evidence={})
    rec = harness.build_record(
        sim, trial_pair_id=1, arm="A", scenario=None, prior_session=None, seed=1, model="m", versions={}
    )
    assert rec["duration_s"] is None


@pytest.mark.parametrize(
    ("exc", "cause"),
    [
        (L.SubsimTimeout("t"), "SubsimTimeout"),
        (L.BlockHalt("h"), "BlockHalt"),
        (KeyError("k"), L.UNCLASSIFIED_CAUSE),
    ],
)
def test_a_failed_b4_row_carries_its_cause_and_time(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException, cause: str
) -> None:
    rows = _run_block(harness, tmp_path, monkeypatch, report={"duration_s": 1.0}, fail=exc)
    failed = rows[-1]
    assert failed["status"] == "failed" and failed["arm"] == "B"
    assert failed[X.FAILURE_CAUSE_KEY] == cause
    assert isinstance(failed[X.DURATION_KEY], float) and failed[X.DURATION_KEY] >= 0


def test_a_child_whose_pipes_outlive_its_kill_halts_as_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_child``'s own halt (a grandchild holds the pipes after SIGKILL) is reached only after a timeout, so it
    carries ``timed_out`` and the row's cause is ``SubsimTimeout``."""
    import subprocess

    class Child:
        pid, returncode = 4242, None
        signals: list[str] = []

        def __init__(self, *a: Any, **k: Any) -> None:
            pass

        def communicate(self, timeout: float) -> tuple[str, str]:
            raise subprocess.TimeoutExpired("maxim", timeout)

        def send_signal(self, sig: int) -> None:
            self.signals.append("int")

        def kill(self) -> None:
            self.signals.append("kill")

    monkeypatch.setattr(L.subprocess, "Popen", Child)
    monkeypatch.setattr(L, "child_env", lambda env: env)
    with pytest.raises(L.BlockHalt, match="pipes stayed open") as raised:
        L.run_child(["maxim"], {"env": {}}, timeout_s=1, grace_s=1)
    assert Child.signals == ["int", "kill"]
    assert raised.value.timed_out and L.failure_cause(raised.value) == "SubsimTimeout"


def test_a_halt_after_a_timeout_keeps_the_timeout_as_the_cause() -> None:
    halt = L.BlockHalt("the row named no server pid")
    assert L.failure_cause(halt) == "BlockHalt"
    halt.timed_out = True
    assert L.failure_cause(halt) == "SubsimTimeout"


def test_the_failure_causes_are_closed_and_named_by_class() -> None:
    import _provenance

    assert L.failure_cause(_provenance.SimRunFailed("x", sims=[])) == "SimRunFailed"
    assert L.failure_cause(_provenance.OwnReportError("x", sims=[])) == "OwnReportError"
    assert L.failure_cause(L.LaunchRefused("x")) == "LaunchRefused"
    assert L.failure_cause(RuntimeError("x")) == L.UNCLASSIFIED_CAUSE
    assert all(c.isidentifier() for c in L.FAILURE_CAUSES)


@pytest.mark.parametrize("server_halts", [False, True])
def test_a_timed_out_child_raises_the_typed_timeout(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_halts: bool
):
    """The B4 runner's timeout is its own class, so the row's cause tells it from any other failure. A killed child
    usually wrote no report, so the server check after the row halts the block: the halt propagates (the block must
    stop) and carries the timeout, so the row's cause is still ``SubsimTimeout``."""
    dirs = L.RowDirs(root=tmp_path, home=tmp_path, xdg=tmp_path, config_dir=tmp_path, cwd=tmp_path, data_home=tmp_path)
    monkeypatch.setattr(L, "prepare_row", lambda *a, **k: dirs)
    monkeypatch.setattr(harness, "_link_models", lambda home: None)
    monkeypatch.setattr(harness, "_resolve_maxim_binary", lambda: "maxim")
    monkeypatch.setattr(L, "hermetic_env", lambda *a, **k: {})
    monkeypatch.setattr(L, "launch_kwargs", lambda env, cwd: {})
    monkeypatch.setattr(L, "launch_spec", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(harness._provenance, "_shebang_interpreter", lambda cmd: "python")

    def halt(*a: Any, when: str, **k: Any) -> None:
        if server_halts and when == "after the row":
            raise L.BlockHalt("the row named no server pid")

    monkeypatch.setattr(harness, "_halt_if_server", halt)
    monkeypatch.setattr(harness._provenance, "list_sessions", lambda home: set())
    monkeypatch.setattr(harness, "_newest_own_report", lambda *a: None)
    monkeypatch.setattr(L, "server_pids_from_report", lambda report: [])
    monkeypatch.setattr(
        L, "run_child", lambda *a, **k: L.ChildOutcome(None, "", "", timed_out=True, escalated_to_kill=False)
    )
    b4 = harness.B4Launch(
        pins=_p(PINS),
        pinned_config_dir=tmp_path,
        workdir=tmp_path,
        language_model="m",
        server_port=8100,
        supervisor_kill_s=60,
    )
    with pytest.raises((L.SubsimTimeout, L.BlockHalt)) as raised:
        harness._real_sim_b4(tmp_path, "g", 1, None, {}, 5, RUN, b4, tmp_path, seed=1)
    assert isinstance(raised.value, L.BlockHalt if server_halts else L.SubsimTimeout)
    assert L.failure_cause(raised.value) == "SubsimTimeout"


# ─── the pilot's launch preflights (§14.8, item 10) ─────────────────────────


def _pilot(**changes: Any) -> F.Pins:
    return _p({**PINS, "phase": "pilot", **changes})


_TABLE = (Path(__file__).resolve().parents[2] / "docs/experiments/evidence_pass_table.json").read_text()
KILL_S = 60
GRACE = L.grace_for(KILL_S) + L.KILL_DRAIN_S  # the SIGINT grace, then the drain after SIGKILL (``run_child``)


def _git_answers(calls: list[list[str]], *, analysis: int = 0, table: str | None = _TABLE) -> Any:
    class Done:
        def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
            self.returncode, self.stdout, self.stderr = returncode, stdout, stderr

    def git(repo: Path, *args: str, **k: Any) -> Done:
        calls.append(list(args))
        if args[0] == "cat-file":
            return Done(analysis)
        return Done(0, table) if table is not None else Done(128, stderr="fatal: invalid object name 'origin/main'")

    return git


@pytest.fixture
def has_analysis(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []
    monkeypatch.setattr(B, "_git", _git_answers(calls))
    return calls


def _check(pins: F.Pins, *, trials: int = 6, timeout: int = 1800) -> None:
    B.check_phase(Path("."), pins, trials=trials, subsim_timeout_s=timeout, supervisor_kill_s=KILL_S)


def test_a_pilot_inside_every_bound_launches(has_analysis: list[list[str]]) -> None:
    pins = _pilot()
    _check(pins, timeout=L.PILOT_SESSION_BOUND_S - GRACE)
    assert has_analysis == [
        ["cat-file", "-e", f"{pins.commit}:scripts/_b4_analysis.py"],
        ["show", "origin/main:docs/experiments/evidence_pass_table.json"],
    ]


@pytest.mark.parametrize("phase", ["engagement", "confirmatory"])
def test_the_later_phases_wait_for_7b_2b(has_analysis: list[list[str]], phase: str) -> None:
    with pytest.raises(L.LaunchRefused, match="7b-2b"):
        _check(_p({**PINS, "phase": phase}))


def test_a_pinned_commit_without_the_analysis_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(B, "_git", _git_answers([], analysis=128))
    with pytest.raises(L.LaunchRefused, match="_b4_analysis.py"):
        _check(_pilot())


def test_an_unreadable_pass_table_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed ``git show`` names itself and git's own words, not a missing phase."""
    monkeypatch.setattr(B, "_git", _git_answers([], table=None))
    with pytest.raises(L.LaunchRefused, match="cannot read origin/main:.*invalid object name"):
        _check(_pilot())


@pytest.mark.parametrize(
    "table",
    ["not json", "{}", "[]", '"a string"', "3", _TABLE.replace('"phase": "pilot"', '"phase": "pilot-x"')],
)
def test_no_readable_pilot_spec_on_main_refuses(monkeypatch: pytest.MonkeyPatch, table: str) -> None:
    """Any table the gate's reader cannot use, a JSON non-object included, is a typed refusal, never a traceback."""
    monkeypatch.setattr(B, "_git", _git_answers([], table=table))
    with pytest.raises(L.LaunchRefused, match="spec"):
        _check(_pilot())


def test_the_trials_come_from_the_pass_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """One source for n: the spec the gate reads. A table with four pilot trials launches four, refuses six."""
    import json as _json

    table = _json.loads(_TABLE)
    table["b4_pilot_verdict"]["complete"]["trials"] = [1, 2, 3, 4]
    monkeypatch.setattr(B, "_git", _git_answers([], table=_json.dumps(table)))
    _check(_pilot(), trials=4)
    with pytest.raises(L.LaunchRefused, match="--trials"):
        _check(_pilot(), trials=6)
    # Not 1..n (the harness plans 1..--trials), or not exact ints (``True == 1`` and ``1.0 == 1`` compare equal).
    for bad in ([2, 3, 4, 5], [True, 2, 3, 4], [1.0, 2, 3, 4]):
        table["b4_pilot_verdict"]["complete"]["trials"] = bad
        monkeypatch.setattr(B, "_git", _git_answers([], table=_json.dumps(table)))
        with pytest.raises(L.LaunchRefused, match="--trials"):
            _check(_pilot(), trials=4)


@pytest.mark.parametrize("trials", [1, 5, 7, 34])
def test_a_pilot_runs_its_phases_trials(has_analysis: list[list[str]], trials: int) -> None:
    with pytest.raises(L.LaunchRefused, match="--trials"):
        _check(_pilot(), trials=trials)


def test_a_session_that_could_run_past_the_pilot_bound_is_refused(has_analysis: list[list[str]]) -> None:
    """The bound covers the whole session: the sub-sim timeout, the SIGINT grace and the drain after SIGKILL."""
    with pytest.raises(L.LaunchRefused, match="per-session bound"):
        _check(_pilot(), timeout=L.PILOT_SESSION_BOUND_S - GRACE + 1)
    with pytest.raises(L.LaunchRefused, match="per-session bound"):
        _check(_pilot(), timeout=L.PILOT_SESSION_BOUND_S)


def test_the_estimate_is_item_10s_formula() -> None:
    assert L.fire_estimate_s(100.0, 3) == 100 * 3 * 2 + 2 * 86_400
    assert L.FIRE_LIMIT_S == 28 * 86_400 and L.PILOT_SESSION_BOUND_S == 7_200


def test_a_fire_over_28_days_is_refused(has_analysis: list[list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    """The pass table's 2 scenarios × 6 trials × 2 pinned arms = 24 sessions: at the 7,200 s bound the estimate is 6
    days, so in 7b-2a this check cannot fire; at a bound of 54,000 s it is 2 + 30 = 32 days, over the limit."""
    monkeypatch.setattr(L, "PILOT_SESSION_BOUND_S", 54_000)
    with pytest.raises(L.LaunchRefused, match=r"28-day limit") as refused:
        _check(_pilot(), timeout=1800)
    assert "(24 sessions)" in str(refused.value)  # the fire's scenarios from the spec, not the block's


def test_the_block_args_run_the_phase_preflight(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The shipped launch calls ``check_phase`` between the arm check and the plan: a refusal stops the block."""
    import argparse

    seen: list[dict[str, Any]] = []

    def check(repo: Path, pins: F.Pins, **kw: Any) -> None:
        seen.append(kw)
        raise L.LaunchRefused("phase preflight")

    monkeypatch.setattr(harness._b4_block, "check_code", lambda repo, pins: None)
    monkeypatch.setattr(harness._b4_block, "check_arms", lambda arms, pins: None)
    monkeypatch.setattr(harness._b4_block, "check_phase", check)
    args = argparse.Namespace(allow_dirty=False, trials=6, subsim_timeout_s=900, supervisor_kill_s=KILL_S)
    with pytest.raises(L.LaunchRefused, match="phase preflight"):
        harness._b4_block_from_args(args, _pilot(), ("A", "B"), ("fire_pit",), tmp_path)
    assert seen == [{"trials": 6, "subsim_timeout_s": 900, "supervisor_kill_s": KILL_S}]


def test_a_pilot_launch_passes_the_real_preflight_to_the_next_check(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_analysis: list[list[str]]
) -> None:
    """End to end with pilot pins: the real ``check_phase`` passes and the launch reaches the seed-base check."""
    import argparse

    monkeypatch.setattr(harness._b4_block, "check_code", lambda repo, pins: None)
    monkeypatch.setattr(harness._b4_block, "check_arms", lambda arms, pins: None)
    monkeypatch.setattr(harness._b4_block, "_git", B._git)
    pins = _pilot()
    args = argparse.Namespace(
        allow_dirty=False,
        trials=6,
        subsim_timeout_s=1800,
        supervisor_kill_s=KILL_S,
        seed_base=pins.data["seed_base"] + 1,
    )
    with pytest.raises(L.LaunchRefused, match="not the pinned seed_base"):
        harness._b4_block_from_args(args, pins, ("A", "B"), X.SCENARIOS, tmp_path)
    assert [c[0] for c in has_analysis] == ["cat-file", "show"]


def test_every_named_failure_cause_is_a_real_exception_class() -> None:
    """The causes are class names: a renamed class would turn its failures into ``Unclassified`` without this."""
    import _provenance

    classes = {c.__name__ for m in (L, _provenance) for c in vars(m).values() if isinstance(c, type)}
    named = set(L.FAILURE_CAUSES) - {L.UNCLASSIFIED_CAUSE}
    assert named <= classes
    assert all(issubclass(getattr(L, n, None) or getattr(_provenance, n), Exception) for n in named)
