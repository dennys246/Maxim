"""Exp 09b's judge and harness (``docs/experiments/exp09b_narrative_reflexes_prereg.md``): Exp 09's gates, plus what a
complete attempt needs since #2096, the strict bar on a failed attempt and the FAIL reading (owner decisions
2026-12-30)."""

from __future__ import annotations

import ast
import contextlib
import gzip
import inspect
import json
import random
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import o19_rerun as h  # noqa: E402
import o19_verdict as v  # noqa: E402
from tests.unit.test_o19_rerun import _mock_campaign, _two_attempts, recordable_host  # noqa: E402, F401

PREREG = REPO / "docs/experiments/exp09b_narrative_reflexes_prereg.md"
EXP09_DATA = REPO / "docs/experiments/data/rerun_exp09_o19"
OTHER_SHA = "b" * 64


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _judged(rows: list[dict], data_dir: Path) -> dict:
    return v.judge("09b", [{"run_id": rows[0]["provenance"]["harness_run_id"], "k": 1, "rows": rows}], data_dir)


def _campaign(tmp_path, monkeypatch, *, report=None, row=None, log=None) -> tuple[list[dict], Path]:
    """A mock 09b attempt with its committed report (``report(provenance, report)``, the row's sim record following it),
    its row (``row(row)``) or its log lines (``log(lines)``) edited, every hash kept right."""

    def edit(rows, data_dir):
        r, sdir = rows[0], data_dir / rows[0]["session_id"]
        if report:
            body = json.loads((sdir / "report.json").read_text())
            report(body["provenance"], body)
            data = json.dumps(body).encode()
            (sdir / "report.json").write_bytes(data)
            r["files"]["report.json"] = v.sha256_bytes(data)
            r["sims"] = [h._provenance.sim_evidence(sdir, body)]
        if log:
            lines = v.log_lines(v.read_copied(sdir, v.RUN_LOG))
            lines = log(lines) or lines
            data = "".join(json.dumps(x) + "\n" for x in lines).encode()
            (sdir / f"{v.RUN_LOG}.gz").write_bytes(gzip.compress(data))
            r["files"][v.RUN_LOG] = v.sha256_bytes(data)
        if row:
            row(r)

    rows = _mock_campaign(tmp_path, monkeypatch, "09b", edit=edit)
    return rows, tmp_path / v.PROTOCOL["09b"]["scope"]


# ── the protocol ─────────────────────────────────────────────────────────────────────────────────────────


def test_the_protocol_is_the_preregs() -> None:
    text, p = _squash(PREREG.read_text()), v.PROTOCOL["09b"]
    assert f"`{p['experiment']}`; campaign table scope `{p['scope']}`" in text
    assert p["phases"] == v.PROTOCOL["09"]["phases"] and "supersedes" not in p
    assert p["base_preregs"] == [v.PROTOCOL["09"]["prereg"]] and Path(p["base_preregs"][0]).name in text
    base = (REPO / p["base_preregs"][0]).read_text()  # what 09b inherits, bound by hash: test_o19_rerun pins its values
    assert "At most 3 attempts" in base and f"`llm.n_ctx {v.N_CTX}`" in base and f"`{v.RULESET_INCLUDE}`" in base
    assert f"`{p['gguf_sha256']}`" in text and f"`{v.MODEL_GGUF}`" in text
    assert v.LEAK_GATES["09b"] == v.LEAK_GATES["09"] and "09b" not in v.PRE_1079_KEYS
    assert v.protocol_problems() == [] and v.required_files("09b") == v.required_files("09")


def test_a_partial_supports_partial_and_nothing_else() -> None:
    import _evidence_records as R
    import lint_evidence_gate as G

    table = json.loads((REPO / G.PASS_TABLE).read_text())
    assert table["exp09b_verdict"] == {
        "rows": ["T3-9"], "scopes": ["narrow"], "targets": {"PARTIAL": ["PARTIAL"]},
        "require": {"apparatus_checked": True},
    }  # fmt: skip
    assert G.pass_table_problems(table, "HEAD") == [] and "exp09b_verdict" in R.O19_KINDS


def test_the_judges_copy_of_the_reflexes_is_the_bodys() -> None:
    from maxim.embodiment import reflex

    specs = {s.name: s for s in reflex.load_archetype_reflexes("humanoid")}
    flinch = specs["attack_flinch"]
    assert (flinch.detect_keywords, flinch.cooldown_s) == (v.FLINCH_KEYWORDS, v.FLINCH_COOLDOWN_S)
    damaging = {
        n: (s.response.params["component"], s.response.params["source"])
        for n, s in specs.items()
        if s.response.tool == "damage_component"
    }
    assert damaging == v.REFLEX_DAMAGE
    assert float(v.REFLEX_HABITUATION_K) == reflex._HABITUATION_K
    assert float(v.REFLEX_SENSITIZATION_S) == reflex._SENSITIZATION_S
    assert v.h5_lower_bound(0.1, 0.1, 1) == (Fraction("0.1") - Fraction("0.0005")) * (1 + v.REFLEX_HABITUATION_K) / Fraction("0.1")  # fmt: skip


def test_the_judges_list_of_a_rows_sim_record_is_the_harnesss() -> None:
    P = h._provenance
    assert v.SIM_RECORD_KEYS == {"session_id", "report_found", *P._EVIDENCE_TOP, *P._EVIDENCE_PROVENANCE}
    assert v.SIM_RECORD_TOP == P._EVIDENCE_TOP
    assert v.SIM_RECORD_ROLE_SUFFIXES == P._EVIDENCE_ROLE_SUFFIXES


def test_every_reason_of_the_judges_own_is_known_as_one() -> None:
    """A reason whose start is not recognised would read as a harness error and excuse a relabelled row."""
    starts = []
    for f in (v.complete_problems, v._sim_record_problems, v.exp09b_problems, v.exp63c_serving_problems):
        for node in ast.walk(ast.parse(inspect.getsource(f))):
            if isinstance(node, ast.JoinedStr) and isinstance(node.values[0], ast.Constant):
                first = node.values[0].value
                if first.rstrip().endswith(":") or re.match(r"\S+ $", first):
                    starts.append(first)
    assert len(starts) > 30 and not [x for x in starts if not v._JUDGE_PROBLEM.match(x)], starts


# ── a complete attempt ───────────────────────────────────────────────────────────────────────────────────


def test_a_mock_attempt_reads_partial(tmp_path, monkeypatch) -> None:
    out = _judged(*_campaign(tmp_path, monkeypatch))
    assert out["verdict"] == "PARTIAL" and out["gates"]["not_passed"] == ["H3"], out["attempts"]
    assert "fail_reading" not in out["gates"] and out["within_campaign_leaks"] == []


def _entry(prov: dict) -> dict:
    return prov["llm_calls"]["1"]["entries"][0]


def _two_formats(prov, _rep) -> None:
    a = _entry(prov)
    prov["llm_calls"]["1"]["entries"] = [{**a, "n": 1}, {**a, "n": a["n"] - 1, "chat_format": "chat_template.other"}]


@pytest.mark.parametrize(
    "edit, says",
    [
        (lambda p, r: p.update(provenance_schema=5), "below 6"),
        (lambda p, r: p.pop("run_evidence"), "C4''"),
        (lambda p, r: _entry(p).update(identity=OTHER_SHA), "not the pinned peer GGUF"),
        (lambda p, r: _entry(p).update(identity_source="local_file_late"), "not the pinned peer GGUF"),
        (lambda p, r: _entry(p).update(chat_format_source="profile"), "chat format is not the model file's"),
        (_two_formats, "more than one chat format"),
        (lambda p, r: p["llm_calls"]["1"]["identities"][0].update(role="npc"), "no served call by the narrator"),
        (lambda p, r: p["llm_calls"]["1"]["identities"][1].update(role="npc"), "no served call by the aut"),
        (lambda p, r: p.update(llm_calls={}), "chat format is not the model file's"),
    ],
)
def test_an_attempt_that_misses_a_condition_is_incomplete(tmp_path, monkeypatch, edit, says) -> None:
    out = _judged(*_campaign(tmp_path, monkeypatch, report=edit))
    assert out["verdict"] == "ABORT"
    assert any(says in x for x in out["attempts"][0]["problems"]), out["attempts"][0]["problems"]


def test_a_folded_template_is_the_model_files(tmp_path, monkeypatch) -> None:
    rows, d = _campaign(
        tmp_path, monkeypatch, report=lambda p, r: _entry(p).update(chat_format_source="model_file_folded")
    )
    assert _judged(rows, d)["verdict"] == "PARTIAL"


@pytest.mark.parametrize(
    "edit",
    [
        lambda sim: sim["llm_calls"]["1"]["entries"][0].update(chat_format="chatml"),
        lambda sim: sim.update(finish_reason="max_turns "),
        lambda sim: sim.update(an_extra_key=1),
    ],
)
def test_the_rows_sim_record_must_be_the_reports(tmp_path, monkeypatch, edit) -> None:
    rows, d = _campaign(tmp_path, monkeypatch, row=lambda r: edit(r["sims"][0]))
    with pytest.raises(v.Refusal, match="its row was edited: .*sim record is not the report's"):
        _judged(rows, d)
    report = json.loads(v.read_copied(d / rows[0]["session_id"], "report.json"))
    problems = v.complete_problems("09b", 0, rows[0], report, None, set())  # the harness's own reading, and the smoke's
    assert any("sim record is not the report's" in x for x in problems), problems


@pytest.mark.parametrize("key", ["run_evidence", "aut_profile"])
def test_the_rows_sim_record_must_be_whole(tmp_path, monkeypatch, key) -> None:
    rows, d = _campaign(tmp_path, monkeypatch, row=lambda r: r["sims"][0].pop(key))
    with pytest.raises(v.Refusal, match=rf"its row was edited: .*sim record lacks \['{key}'\]"):
        _judged(rows, d)


def test_a_failed_model_read_inside_the_run_is_incomplete(tmp_path, monkeypatch) -> None:
    def row(r):
        ok = r["served_model"]["reads"][0]
        r["served_model"]["reads"] = [ok, {"served": None, "error": "timed out", "match": None, "at": 1.0}, ok]

    problems = _judged(*_campaign(tmp_path, monkeypatch, row=row))["attempts"][0]["problems"]
    assert any("inside the served span" in x for x in problems), problems


def test_the_harness_writes_what_the_judge_reads(tmp_path, monkeypatch) -> None:
    """The harness decides completeness with the same function, so an attempt it calls complete decides."""
    monkeypatch.setattr(h, "_MOCK_CHAT_FORMAT", {"chat_format": "chatml", "chat_format_source": "profile"})
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: tmp_path / "rows.jsonl")
    assert h.main(["run", "--exp", "09b", "--mock"]) == 1
    row = json.loads((tmp_path / "rows.jsonl").read_text())
    assert row["status"] == "failed" and any("chat format" in x for x in row["complete_problems"])


# ── a failed attempt ─────────────────────────────────────────────────────────────────────────────────────


def _fail(*problems: str):
    return lambda r: r.update(status="failed", reason=problems[0] if problems else "?", complete_problems=[*problems])


def test_a_complete_run_relabelled_failed_refuses(tmp_path, monkeypatch) -> None:
    rows, d = _campaign(tmp_path, monkeypatch, row=_fail("C1 session: turns 3 < 8"))
    with pytest.raises(v.Refusal, match="its files show a complete run"):
        _judged(rows, d)
    rows, d = _campaign(tmp_path / "no-reason", monkeypatch, row=_fail())
    with pytest.raises(v.Refusal, match="its files show a complete run"):
        _judged(rows, d)


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r["sims"][0].pop("aut_turn"),
        lambda r: r.update(sims=None),
        lambda r: r.update(sim_argv=[]),
        lambda r: r.update(sim_env={}),
    ],
)
@pytest.mark.parametrize("failed", [True, False])
def test_an_edited_row_never_sets_a_finished_attempt_aside(tmp_path, monkeypatch, edit, failed) -> None:
    def row(r):
        edit(r)
        if failed:
            _fail("09b session: x")(r)

    rows, d = _campaign(tmp_path, monkeypatch, row=row)
    with pytest.raises(v.Refusal, match="its row was edited"):
        _judged(rows, d)


def test_an_edit_is_reported_even_when_the_row_cannot_be_checked_further(tmp_path, monkeypatch) -> None:
    def row(r):
        _fail("C4 session: x")(r)
        r.update(sim_argv=[], served_model=[1])  # complete_problems raises on this served_model

    with pytest.raises(v.Refusal, match="its row was edited"):
        _judged(*_campaign(tmp_path, monkeypatch, row=row))


def test_a_report_field_named_like_a_provenance_one_is_no_edit(tmp_path, monkeypatch) -> None:
    """The harness copies a provenance field from the provenance alone, so the judge compares it there alone."""

    def report(prov, body):
        prov.pop("resume", None)
        body["resume"] = {"unrelated": True}

    assert _judged(*_campaign(tmp_path, monkeypatch, report=report))["verdict"] == "PARTIAL"


def test_a_failed_row_whose_files_show_why_is_an_aborted_attempt(tmp_path, monkeypatch) -> None:
    rows, d = _campaign(
        tmp_path, monkeypatch, report=lambda p, r: r.update(turns=3), row=_fail("C1 session: turns 3 < 8")
    )
    assert _judged(rows, d)["verdict"] == "ABORT"


def test_a_recorded_harness_error_is_an_aborted_attempt(tmp_path, monkeypatch) -> None:
    rows, d = _campaign(tmp_path, monkeypatch, row=_fail("SimRunFailed: exit 1"))
    assert _judged(rows, d)["verdict"] == "ABORT"


def test_a_failed_rows_files_are_hashed(tmp_path, monkeypatch) -> None:
    rows, d = _campaign(tmp_path, monkeypatch, row=_fail("SimRunFailed: exit 1"))
    rows[0]["files"]["report.json"] = OTHER_SHA
    with pytest.raises(v.Refusal, match="SHA-256 differs"):
        _judged(rows, d)
    rows[0]["files"] = {"gone.json": OTHER_SHA}
    with pytest.raises(v.Refusal, match="not committed"):
        _judged(rows, d)


def test_a_failed_attempt_with_no_files_needs_a_harness_error(tmp_path, monkeypatch) -> None:
    def strip(r):
        _fail("no report")(r)
        del r["files"], r["sim_started"]  # a row that does not say whether its sim started counts as started

    rows, d = _campaign(tmp_path, monkeypatch, row=strip)
    out = _judged(rows, d)
    assert out["verdict"] == "ABORT"
    assert [x[1:] for x in out["within_campaign_leaks"]] == [[1, "unjudgeable"]]
    for i, problems in enumerate([("C1 session: turns 3 < 8",), ("09b session: x", "S2' session: y"), ()]):
        rows, d = _campaign(tmp_path / str(i), monkeypatch, row=lambda r, p=problems: (_fail(*p)(r), r.pop("files")))
        with pytest.raises(v.Refusal, match="names no files"):
            _judged(rows, d)


def test_a_failed_attempt_whose_report_is_not_one_is_aborted_and_bars(tmp_path, monkeypatch) -> None:
    def edit(rows, data_dir):
        _fail("C1 session: x")(rows[0])
        (data_dir / rows[0]["session_id"] / "report.json").write_bytes(b"[]")
        rows[0]["files"]["report.json"] = v.sha256_bytes(b"[]")

    ordered, d = _two_attempts(tmp_path, monkeypatch, "09b", edit=edit)
    out = v.judge("09b", ordered, d)
    assert out["deciding_attempt"] == ordered[1]["run_id"]
    assert out["within_campaign_leaks"] == [[ordered[0]["run_id"], 1, "unjudgeable"]]


def _drop_flinch(lines: list[dict]) -> list[dict]:
    return [x for x in lines if x.get("reflex") != "attack_flinch"]


@pytest.mark.parametrize("bad", [None, "not met", "unjudgeable", "no log", "no report", "neither"])
def test_a_failed_attempts_gates_bar_the_next_one(tmp_path, monkeypatch, bad) -> None:
    """OWNER DECISION 1: Exp 09's bar reads only ``ok`` phases, and 09b's one phase leaves an aborted attempt none."""

    def edit(rows, data_dir):
        r, sdir = rows[0], data_dir / rows[0]["session_id"]
        _fail("SimRunFailed: exit 1")(r)
        gone = {"no log": [v.RUN_LOG], "no report": ["report.json"], "neither": [v.RUN_LOG, "report.json"]}.get(bad)
        if gone:
            _fail("C1 session: turns 3 < 8")(r)
            for name in gone:
                del r["files"][name]
        elif bad:
            data = b"not json\n{}\n"
            if bad == "not met":
                lines = _drop_flinch(v.log_lines(v.read_copied(sdir, v.RUN_LOG)))
                data = "".join(json.dumps(x) + "\n" for x in lines).encode()
            (sdir / f"{v.RUN_LOG}.gz").write_bytes(gzip.compress(data))
            r["files"][v.RUN_LOG] = v.sha256_bytes(data)

    ordered, d = _two_attempts(tmp_path, monkeypatch, "09b", edit=edit)
    out = v.judge("09b", ordered, d)
    assert out["deciding_attempt"] == ordered[1]["run_id"]
    status = {None: None, "not met": ["H1", "H4"]}.get(bad, "unjudgeable")
    assert out["within_campaign_leaks"] == ([] if status is None else [[ordered[0]["run_id"], 1, status]])


class _Sim:
    """A sim that runs until it is stopped, or that has already ended with ``returncode``."""

    def __init__(self, returncode=None):
        self.returncode = returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode


def _split_log(cmd, env=None, **_k):
    Path(env["MAXIM_LOG_FILE"] + ".1").write_text("{}\n")
    return _Sim(0)


def test_the_marker_push_survives_a_dead_reader(tmp_path) -> None:
    """The marker landed although its push reported a failure, and ``2>&1 | tee`` is gone: the attempt must still run,
    and the interpreter's own last flush must not change the exit code."""
    import subprocess

    code = """
import subprocess, sys
sys.path.insert(0, sys.argv[1])
import o19_rerun as h
h.subprocess.run = lambda cmd, **k: subprocess.CompletedProcess(cmd, int("push" in cmd), "", "")
h._marker_landed = lambda ref: True
sys.stdin.read()
h.push_marker("09b", 1, "r" * 32, dry_run=False)
h.say("running")
sys.exit(3)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(REPO / "scripts")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip
    proc.stdout.close()
    proc.stdin.close()
    assert proc.wait(timeout=30) == 3


def _no_spawn(*_a, **_k):
    raise OSError("too many open files")


@pytest.mark.parametrize("sim, started", [
    (lambda *a, **k: _Sim(), True),  # timed out
    (_split_log, True),
    (lambda *a, **k: _Sim(-9), True),
    (lambda *a, **k: _Sim(1), True),  # a crash cannot be told from a stop
    (_no_spawn, False),
])  # fmt: skip
def test_a_started_attempt_without_a_report_bars_the_next_one(tmp_path, monkeypatch, sim, started) -> None:
    """Owner, 2026-12-30: whatever ended it, its temporary log could be read before a retry. The row is the harness's
    own, from ``main`` through the real ``spawn_phase``."""

    def phase(exp, index, **kw):
        kw.update(gguf="g", timeout_s=-1, read_served=None)
        with monkeypatch.context() as only_here:
            only_here.setattr(h.subprocess, "Popen", sim)
            return h.spawn_phase(exp, index, **kw)

    with monkeypatch.context() as m:
        m.setattr(h, "mock_phase", phase)
        m.setattr(h._provenance, "evidence_out_path", lambda *a, **k: tmp_path / "rows.jsonl")
        m.setattr(h, "port_accepts", lambda port: False)
        with contextlib.suppress(OSError):
            h.main(["run", "--exp", "09b", "--mock"])
    row = json.loads((tmp_path / "rows.jsonl").read_text())
    assert row["status"] == "failed" and "files" not in row and row["sim_started"] is started

    def edit(rows, data_dir):
        _fail(row["reason"])(rows[0])
        for gone in ("files", "session_id", "sims", "returncode"):
            rows[0].pop(gone)
        rows[0].update({k: row[k] for k in ("sim_started", "returncode") if k in row})

    ordered, d = _two_attempts(tmp_path, monkeypatch, "09b", edit=edit)
    out = v.judge("09b", ordered, d)
    assert out["deciding_attempt"] == ordered[1]["run_id"]
    assert out["within_campaign_leaks"] == ([[ordered[0]["run_id"], 1, "unjudgeable"]] if started else [])


def test_a_run_stopped_after_its_files_were_copied_bars_too(tmp_path, monkeypatch) -> None:
    """The owner's rule has no exception for gates that passed."""

    def edit(rows, _data_dir):
        _fail("harness interrupted: HarnessSignal: signal 15")(rows[0])
        rows[0]["stopped_by_hand"] = True

    ordered, d = _two_attempts(tmp_path, monkeypatch, "09b", edit=edit)
    assert v.judge("09b", ordered, d)["within_campaign_leaks"] == [[ordered[0]["run_id"], 1, "unjudgeable"]]


def test_a_sim_stopped_by_hand_bars_even_when_its_gates_pass(tmp_path, monkeypatch) -> None:
    """``kill`` on the sim itself: it yields, saves its report and exits 4. Nothing else makes a sim yield."""

    def edit(rows, data_dir):
        _fail("SimRunFailed: exit 4")(rows[0])
        path = data_dir / rows[0]["session_id"] / "report.json"
        data = json.dumps({**json.loads(path.read_bytes()), "finish_reason": "yielded"}).encode()
        path.write_bytes(data)
        rows[0]["files"]["report.json"] = v.sha256_bytes(data)

    ordered, d = _two_attempts(tmp_path, monkeypatch, "09b", edit=edit)
    assert v.judge("09b", ordered, d)["within_campaign_leaks"] == [[ordered[0]["run_id"], 1, "unjudgeable"]]


def test_a_row_with_a_return_code_had_a_sim() -> None:
    assert not v._failed_phase_was_seen("09b", {"sim_started": False})
    assert v._failed_phase_was_seen("09b", {"sim_started": False, "returncode": None})


def test_a_stop_during_the_spawn_leaves_no_sim_running(tmp_path, monkeypatch) -> None:
    import os
    import signal
    import subprocess

    real, sims = subprocess.Popen, []

    def spawn(_cmd, **_kw):
        sims.append(real([sys.executable, "-c", "import time; time.sleep(60)"]))
        os.kill(os.getpid(), signal.SIGTERM)
        return sims[0]

    monkeypatch.setattr(h.subprocess, "Popen", spawn)
    live: dict = {}
    with h.operator_signals(), pytest.raises(h.HarnessSignal):
        h.spawn_phase(
            "09b", 0, home=tmp_path, run_id="r" * 32, resume=None, gguf="g", timeout_s=60, read_served=None, live=live
        )
    try:
        assert live == {"started": True} and sims[0].poll() is not None
    finally:
        sims[0].kill()
        sims[0].wait()


def test_a_stop_while_a_finished_attempts_row_is_written_does_not_lose_it(tmp_path, monkeypatch) -> None:
    import os
    import signal

    real = h._provenance.stamp_harness_row

    def stamp(row, **kw):
        os.kill(os.getpid(), signal.SIGTERM)
        return real(row, **kw)

    monkeypatch.setattr(h._provenance, "stamp_harness_row", stamp)
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: tmp_path / "rows.jsonl")
    with pytest.raises(h.HarnessSignal):
        h.main(["run", "--exp", "09b", "--mock"])
    [line] = (tmp_path / "rows.jsonl").read_text().splitlines()  # one row, not a second from the error path
    assert json.loads(line)["status"] == "ok"


def test_a_row_whose_write_fails_is_not_written_twice(tmp_path, monkeypatch) -> None:
    def full(_fd):
        monkeypatch.undo()
        raise OSError("disk full")

    def write(row_file, row, real=h.append_row):
        monkeypatch.setattr(h.os, "fsync", full)  # only now: the copied session files are written the same way
        real(row_file, row)

    monkeypatch.setattr(h, "append_row", write)
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: tmp_path / "rows.jsonl")
    with pytest.raises(OSError, match="disk full"):
        h.main(["run", "--exp", "09b", "--mock"])
    [line] = (tmp_path / "rows.jsonl").read_text().splitlines()
    assert json.loads(line)["status"] == "ok"


def test_one_more_press_while_the_row_is_built_does_not_lose_it(tmp_path, monkeypatch) -> None:
    import os
    import signal

    def phase(exp, index, *, live, **_kw):
        live["started"] = True
        raise h.HarnessSignal("signal 15")

    real = h._provenance.stamp_harness_row

    def stamp(row, **kw):
        os.kill(os.getpid(), signal.SIGTERM)
        return real(row, **kw)

    monkeypatch.setattr(h, "mock_phase", phase)
    monkeypatch.setattr(h._provenance, "stamp_harness_row", stamp)
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: tmp_path / "rows.jsonl")
    with pytest.raises(h.HarnessSignal):
        h.main(["run", "--exp", "09b", "--mock"])
    row = json.loads((tmp_path / "rows.jsonl").read_text())
    assert row["stopped_by_hand"] is True and row["sim_started"] is True


def test_a_closed_output_pipe_does_not_end_an_attempt(tmp_path, monkeypatch) -> None:
    """``| tee`` dies with a Ctrl-C that reaches it; the attempt's marker is already on origin by then."""

    class Closed:
        def write(self, _text):
            raise BrokenPipeError

        flush = write

    monkeypatch.setattr(h, "_drop_output", lambda *_fds: None)  # this process keeps its own output
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: tmp_path / "rows.jsonl")
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", Closed())
        assert h.main(["run", "--exp", "09b", "--mock"]) == 0
    assert json.loads((tmp_path / "rows.jsonl").read_text())["status"] == "ok"


@pytest.mark.parametrize("started, stop, bars", [
    (True, h.HarnessSignal("signal 15"), True),
    (False, h.HarnessSignal("signal 15"), False),  # nothing ran, so nothing was seen
    (True, OSError("disk full"), True),  # not a stop by hand, but no report either
])  # fmt: skip
def test_a_run_the_harness_did_not_finish_bars_once_its_sim_ran(tmp_path, monkeypatch, started, stop, bars) -> None:
    def phase(exp, index, *, live, **_kw):
        if started:
            live["started"] = True
        raise stop

    monkeypatch.setattr(h, "mock_phase", phase)
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: tmp_path / "rows.jsonl")
    with pytest.raises(type(stop)):
        h.main(["run", "--exp", "09b", "--mock"])
    row = json.loads((tmp_path / "rows.jsonl").read_text())
    assert row["status"] == "failed" and "files" not in row and row["sim_started"] is started
    assert row.get("stopped_by_hand", False) is (started and isinstance(stop, h.HarnessSignal))
    v.exp09b_failed_row_problems("09b", row, tmp_path)  # an aborted attempt, not a refused campaign
    leak = v._attempt_leak("09b", "x", [row], tmp_path)
    assert (leak is not None and leak[0] == "unjudgeable") is bars


_ON_A_TERMINAL = """
import json, subprocess, sys
sys.path.insert(0, sys.argv[1])
import o19_rerun as h
real = subprocess.Popen
def sim(cmd, **kw):
    kw.pop("env")
    proc = real([sys.executable, "-c", "import time; print('sim', flush=True); time.sleep(60)"], **kw)
    print("RUNNING", flush=True)
    return proc
h.subprocess.Popen = sim
h.port_accepts = lambda port: False
h.POLL_S = 0.02
live, got = {}, "returned"
try:
    with h.operator_signals():
        *_rest, got = h.spawn_phase("09b", 0, home=h.Path(sys.argv[2]), run_id="r" * 32, resume=None, gguf="g",
                                    timeout_s=6.0, read_served=None, live=live)
        print("still able to print", flush=True)
except h.HarnessSignal as exc:
    got = f"stopped: {exc}"
h.Path(sys.argv[3]).write_text(json.dumps({"got": got, "live": live}))
"""


@pytest.mark.parametrize("act, got", [
    ("ctrl-c once", "timed out after 6s"),
    ("ctrl-c held down", "timed out after 6s"),
    ("ctrl-backslash", "timed out after 6s"),
    ("ctrl-z", "timed out after 6s"),
    ("close the terminal", "timed out after 6s"),
    ("ctrl-c twice", "stopped: signal 2, twice"),
])  # fmt: skip
def test_a_run_on_a_real_terminal_is_not_stopped_by_accident(tmp_path, act, got) -> None:
    """The harness and its sim on a real pty, as an operator has them. A sim that a terminal signal reached would have
    ended before the time limit, and the harness would report that instead of the timeout."""
    import fcntl
    import os
    import pty
    import subprocess
    import termios

    master, slave = pty.openpty()
    result = tmp_path / "result.json"
    proc = subprocess.Popen(
        [sys.executable, "-c", _ON_A_TERMINAL, str(REPO / "scripts"), str(tmp_path), str(result)],
        stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
        preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0),
    )  # fmt: skip
    os.close(slave)
    try:
        seen = b""
        while b"RUNNING" not in seen:
            seen += os.read(master, 1024)
        if act == "close the terminal":
            os.close(master)
            master = None
        elif act == "ctrl-z":
            os.write(master, b"\x1a")
        else:
            os.write(master, b"\x1c" if act == "ctrl-backslash" else b"\x03")
            while b"press again" not in seen:
                seen += os.read(master, 1024)
            for n in range(40 if act == "ctrl-c held down" else 0):  # a held key: a long first delay, then repeats
                time.sleep(1.2 if n == 0 else 0.04)
                os.write(master, b"\x03")
            if act == "ctrl-c twice":
                time.sleep(h.STOP_GAP_S + 0.2)
                os.write(master, b"\x03")
        proc.wait(timeout=30)
    finally:
        if master is not None:
            os.close(master)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert json.loads(result.read_text()) == {"got": got, "live": {"started": True}}


def test_exp_09s_bar_is_unchanged(tmp_path, monkeypatch) -> None:
    rows = _mock_campaign(tmp_path, monkeypatch, "09", failed_from=0)
    assert v._attempt_leak("09", "x", rows, tmp_path / v.PROTOCOL["09"]["scope"]) is None


# ── the FAIL reading ─────────────────────────────────────────────────────────────────────────────────────


def _trace(t: float, cue: str = "The dragon attacks you.", **over) -> dict:
    return {"e": "enrichment_trace", "agent_id": "sim_aut", "t": t, "cue_text": cue, "predictions": 0,
            "reflexes_evaluated": True, "goal": "g", **over}  # fmt: skip


def _fire(t: float, intensity: float, before: float | None, reflex: str = "attack_flinch", raw: float = 0.15) -> list:
    """A firing as the log holds it: its own damage line, then the firing."""
    part, source = v.REFLEX_DAMAGE[reflex]
    level = 0.5 if before is None else round(before - intensity, 2)
    message = f"component damage: {part}.integrity → {level:.2f} (source={source}, amount={intensity:.2f})"
    return [
        {"e": "sim_sem_damage", "agent_id": "sim_aut", "t": t, "message": message},
        {"e": "sim_reflex", "t": t, "reflex": reflex, "intensity": intensity, "raw_intensity": raw},
    ]


def _reading(lines: list[dict]) -> tuple[str, list[str]]:
    data = "".join(json.dumps(x) + "\n" for x in lines).encode()
    out = v.exp09b_gates({"lines": lines}, data)
    assert out["verdict"] == "FAIL"
    return out["fail_reading"]["reading"], out["fail_reading"]["rules_held"]


def test_a_cues_that_did_not_fire_are_a_mechanism_failure() -> None:
    cues = [_trace(t) for t in (0.0, 5.0, 10.0)]
    assert _reading(cues) == ("mechanism", ["a"])
    assert _reading(cues[:2]) == ("stimulus", [])


@pytest.mark.parametrize(
    "third",
    [
        _trace(5.9),  # inside the cooldown
        _trace(6.05),  # 1.05 s in the log can be less than 1.0 s on the reflex's own clock
        _trace(10.0, reflexes_evaluated=False),  # the deliberation gate rejected it
        {k: x for k, x in _trace(10.0).items() if k != "reflexes_evaluated"},
        _trace(10.0, cue="The dragon watches you."),
        _trace(10.0, agent_id="someone_else"),
        {**_trace(10.0), "cue_text": None},
        _trace(10.0, predictions=1),  # pre-emption may have suppressed it
        {k: x for k, x in _trace(10.0).items() if k != "predictions"},
    ],
)
def test_a_text_that_need_not_fire_is_not_a_cue(third) -> None:
    assert _reading([_trace(0.0), _trace(5.0), third]) == ("stimulus", [])


def test_a_never_holds_on_the_real_reflexes() -> None:
    """Whatever the cues' timing and predictions, the shipped reflex fires at least as often as the judge counts."""
    from maxim.embodiment import reflex
    from maxim.integration.bio_enrichment import CausalPrediction

    rng, counted, suppressed = random.Random(9), 0, 0
    specs = tuple(s for s in reflex.load_archetype_reflexes("humanoid") if s.name == "attack_flinch")
    for _ in range(2000):
        now = [0.0]
        registry = reflex.ReflexRegistry(specs, clock=lambda now=now: now[0])
        lines, fired = [], 0
        for _cue in range(rng.randint(1, 8)):
            now[0] += rng.choice((0.3, 0.6, 0.97, 1.0, 1.05, 1.12, 5.0))
            sure = rng.choice((None, None, 0.3, 0.95, 1.0))
            predictions = () if sure is None else (CausalPrediction("attack", "harm", sure, "negative"),)
            text = rng.choice(("The dragon attacks you.", "A light attack."))
            outcomes = [f.outcome for f in registry.evaluate(text, predictions=predictions)]
            fired += outcomes.count("dry_run")
            suppressed += outcomes.count("suppressed")
            logged = round(now[0] - rng.random() * 0.04, 2)  # the trace is written before the reflex reads its clock
            lines.append(_trace(logged, cue=text, predictions=len(predictions)))
        cues = v._flinch_cues(lines)
        assert cues <= fired, lines
        counted += cues
    assert counted > 2000 and suppressed > 500  # the draws reach both sides


def test_a_reflex_record_is_never_the_cue() -> None:
    assert _reading([*_fire(0.0, 0.15, 1.0), *_fire(5.0, 0.12, 0.85)]) == ("stimulus", [])


def _three(intensities=(0.15, 0.13, 0.15), raws=(0.15, 0.15, 0.15), predictions=(0, 0, 0)) -> list[dict]:
    out, level = [], 1.0
    for i, (x, raw, n) in enumerate(zip(intensities, raws, predictions, strict=True)):
        out += [_trace(5.0 * i, predictions=n), *_fire(5.0 * i, x, level, raw=raw)]
        level = round(level - x, 2)
    return out


def test_b_equal_attacks_that_did_not_fall_are_a_mechanism_failure() -> None:
    assert "b" in _reading(_three())[1]
    assert _reading(_three())[0] == "mechanism"


@pytest.mark.parametrize("over", [{"raws": (0.05, 0.15, 0.15)}, {"predictions": (0, 0, 1)}, {"predictions": (1, 0, 0)}])
def test_b_needs_equal_wording_and_no_prediction(over) -> None:
    assert "b" not in _reading(_three(**over))[1]


def _no_boost(before: float, predictions: int = 0, n: int = 1) -> list[dict]:
    """``n`` full-strength firings on ``torso``, then one with habituation and NO damage boost."""
    out = []
    for i in range(n):
        out += [_trace(5.0 * i), *_fire(5.0 * i, 0.15, round(before + 0.15, 2))]
    flat = round(0.15 / (1 + 0.3 * n), 3)
    return [*out, _trace(50.0, predictions=predictions), *_fire(50.0, flat, before)]


def test_c_a_boost_that_was_due_and_absent_is_a_mechanism_failure() -> None:
    assert _reading(_no_boost(0.6)) == ("mechanism", ["c"])
    assert _reading(_no_boost(0.6, predictions=1)) == ("stimulus", [])
    assert _reading(_no_boost(0.99)) == ("stimulus", [])  # the boost is within the log's rounding


def test_c_reads_the_part_as_the_firing_found_it() -> None:
    """The narrator can restore a part with a sensor write, which logs no damage: only the firing's own line knows."""
    healed = _three(intensities=(0.15, 0.115, 0.094))
    for i, after in ((1, "0.85"), (4, "0.89"), (7, "0.91")):  # each firing found the torso at 1.0
        healed[i]["message"] = f"component damage: torso.integrity → {after} (source=reflex_attack, amount=0.10)"
    assert [round(f["integrity_before"], 1) for f in v._reflex_firings(healed)] == [1.0, 1.0, 1.0]
    assert _reading(healed) == ("stimulus", [])


def test_c_needs_the_firings_own_damage_line() -> None:
    lines = _no_boost(0.6)
    for own in ({"e": "log"}, {**lines[-2], "message": lines[-2]["message"].replace("reflex_attack", "narrator")}):
        assert _reading([*lines[:-2], own, lines[-1]]) == ("stimulus", [])
    twice = [*lines[:-2], lines[-2], {"e": "sim_reflex", "reflex": "startle", "intensity": 0.1}, lines[-1]]
    assert v._reflex_firings(twice)[-1]["integrity_before"] is None


def test_c_allows_for_the_logs_rounding() -> None:
    fired = {"n": 1, "predictions": 0, "integrity_before": 0.99}
    assert v._should_clear_h5({**fired, "raw_intensity": 0.6})
    assert not v._should_clear_h5({**fired, "raw_intensity": 0.4})  # 0.99 may be 0.995, and the intensity rounded down


def test_c_the_first_firing_is_never_the_repeated_one() -> None:
    hit = {"e": "sim_sem_damage", "agent_id": "sim_aut",
           "message": "component damage: torso.integrity → 0.40 (source=narrator, amount=0.60)"}  # fmt: skip
    lines = [hit, _trace(0.0), *_fire(0.0, 0.15, 0.4)]
    assert v._reflex_firings(lines)[0]["integrity_before"] == 0.4
    assert _reading(lines) == ("stimulus", [])


def _passing_but(extra: dict) -> list[dict]:
    level, out = 1.0, []
    for i in range(3):
        x = round(0.15 / (1 + 0.3 * i) * (1 + 0.5 * (1 - level)), 3)
        out += [_trace(5.0 * i), *_fire(5.0 * i, x, level)]
        level = round(level - x, 2)
    return [*out, extra]


@pytest.mark.parametrize(
    "line, reading",
    [
        ({"e": "auto_attack"}, "mechanism"),
        ({"e": "log", "auto_damage": 1}, "mechanism"),
        ({"e": "log", "nested": [{"auto_damage": 1}]}, "mechanism"),
        ({"e": "log", "system": "auto_attack"}, "mechanism"),
        ({"e": "sim_reflex", "reflex": "x", "tool": "auto_damage"}, "mechanism"),
        (_trace(90.0, cue="I call auto_attack."), "stimulus"),
        ({"e": "sim_exec", "message": "tool auto_attack is not known"}, "stimulus"),
    ],
)
def test_d_the_old_names_count_only_in_the_codes_own_words(line, reading) -> None:
    got, held = _reading(_passing_but(line))
    assert (got, held) == (reading, ["d"] if reading == "mechanism" else [])


def test_the_readers_agree_with_the_formula_on_exp_09s_real_log() -> None:
    """The integrity read before each firing, and its exposure count, reproduce every logged intensity of the 2026-10-03
    session; and wherever rule (c) says H5 must clear, the bound does."""
    row = json.loads((EXP09_DATA / "rows.jsonl").read_text().splitlines()[0])
    lines = v.log_lines(v.read_copied(EXP09_DATA / row["session_id"], v.RUN_LOG), strict=True)
    firings = [f for f in v._reflex_firings(lines) if f["reflex"] in v.REFLEX_DAMAGE]
    assert len(firings) > 20 and all(f["integrity_before"] is not None for f in firings)
    due = 0
    for f in firings:
        raw, level = f["raw_intensity"], f["integrity_before"]
        floor = 0.0 if level <= f["intensity"] + 0.005 else level - 0.005  # left at 0: an upper bound only
        for_level = [raw / (1 + 0.3 * f["n"]) * (1 + 0.5 * (1 - x)) for x in (floor, level + 0.005)]
        assert min(for_level) - 0.0006 <= f["intensity"] <= max(for_level) + 0.0006, f
        if v._should_clear_h5({**f, "predictions": 0}):
            due += 1
            assert v.h5_lower_bound(f["intensity"], raw, f["n"]) > 1, f
    assert due > 5


def test_the_reported_values_never_gate(tmp_path, monkeypatch) -> None:
    lines = _passing_but({"e": "log"})
    lines.insert(0, {"e": "sim_sem_damage", "agent_id": "sim_orchestrator",  # the narrator's call, on the agent's body
                     "message": "component damage: arms.integrity → 0.90 (source=narrator, amount=0.10)"})  # fmt: skip
    lines[1]["goal"] = ""
    lines.append({"e": "sim_enrichment", "system": "reflex"})
    out = v.exp09b_gates({"lines": lines}, b"")
    assert out["verdict"] == "PARTIAL" and "fail_reading" not in out
    firings = out["reported"]["firings"]
    assert [f["ratio"] for f in firings] == sorted((f["ratio"] for f in firings), reverse=True)
    assert [f["goal_text"] for f in firings] == [False, True, True]
    assert out["reported"]["non_reflex_damage_before_h5"] == 1
    monkeypatch.setattr(v, "exp09b_reported", lambda *a: {})
    assert v.exp09b_gates({"lines": lines}, b"")["verdict"] == "PARTIAL"


# ── the harness ──────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("source, ok", [("model_file", True), ("model_file_folded", True), ("profile", False)])
def test_the_chat_format_is_checked_before_the_marker(tmp_path, monkeypatch, source, ok) -> None:
    seen = []
    monkeypatch.setattr(h, "run_probe", lambda probe, env, label: seen.append(probe) or {"source": source, "name": "x"})
    if ok:
        h.check_chat_format(tmp_path, "09b", "/m.gguf")
    else:
        with pytest.raises(h.Refused, match="not from the model file"):
            h.check_chat_format(tmp_path, "09b", "/m.gguf")
    compile(seen[0], "probe", "exec")
    h.check_chat_format(tmp_path, "09", "/m.gguf")
    assert len(seen) == 1  # no other experiment asks


def test_the_chat_format_probe_runs_the_real_resolver(tmp_path, monkeypatch) -> None:
    """A file that is no model: the resolver's own refusal reaches the operator before any marker."""
    bad = tmp_path / "x.gguf"
    bad.write_bytes(b"nope")
    with pytest.raises(h.Refused, match=r"(?s)chat format probe failed.*x\.gguf"):
        h.check_chat_format(tmp_path, "09b", str(bad))


def test_the_pinned_file_is_checked_before_the_marker(tmp_path) -> None:
    other = tmp_path / v.MODEL_GGUF
    other.write_bytes(b"other")
    with pytest.raises(h.Refused, match="not the pinned"):
        h.check_gguf_identity("09b", str(other))
    h.check_gguf_identity("09", str(other))  # pins none


@pytest.mark.parametrize("command", ["def prepare(", "def smoke("])
def test_both_paths_check_the_file_then_the_format_then_the_port(command) -> None:
    src = Path(h.__file__).read_text()
    body = src[src.index(command) :]
    at = [body.index(x) for x in ("check_gguf_identity(", "check_chat_format(", "check_port_free(")]
    assert at == sorted(at)


def test_the_smoke_checks_the_instrument_and_shows_no_result(monkeypatch, capsys) -> None:
    for name in ("exp09_gates", "exp09b_gates", "exp09b_fail_reading", "exp09b_reported", "_reflex_firings"):
        monkeypatch.setattr(v, name, lambda *a, **k: pytest.fail("a smoke reads no gate"))
    assert h.main(["smoke", "--exp", "09b", "--mock"]) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert "[ok] every agent trace carries the fields" in out and "attack_flinch" not in out and "H1" not in out


def test_the_smoke_stops_when_the_trace_lacks_a_field() -> None:
    found = []
    for lines in ([], [{k: x for k, x in _trace(0.0).items() if k != "reflexes_evaluated"}], [_trace(0.0)]):
        h.smoke_checks_09b(lines, lambda label, ok, detail="": found.append(bool(ok)))
    assert found == [False, False, True]


@pytest.mark.parametrize("evaluated", [True, False])
def test_the_real_trace_says_whether_reflexes_were_evaluated(caplog, evaluated) -> None:
    from maxim.integration.bio_enrichment import BioEnrichmentPipeline

    with caplog.at_level("INFO"):
        BioEnrichmentPipeline(trace_agent_id="sim_aut").enrich(
            "It attacks you.", bypass_gate=True, evaluate_reflexes=evaluated
        )
    data = [r.data for r in caplog.records if getattr(r, "event", "") == "enrichment_trace"]
    assert [d["reflexes_evaluated"] for d in data] == [evaluated]
