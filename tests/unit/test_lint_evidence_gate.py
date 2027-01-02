"""The ledger evidence gate, M1b PR 5b-1 (scripts/lint_evidence_gate.py; spec: docs/plans/m1b_ledger_evidence_gate.md,
"PR 5b build spec").

Each test builds a throwaway git repo: a BASE commit (the ledger, the pass table, the legacy snapshot, the O19 judge) and
a HEAD commit that changes a row, then runs ``gate()`` on it. The O19 records are a real attempt written by the
harness's mock path and judged by the real ``o19_verdict.judge``, then re-stamped as a non-mock, apparatus-checked
verdict, so the gate's re-judge exercises the shipped code.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import _evidence_records as R  # noqa: E402
import lint_evidence_gate as G  # noqa: E402
from tests.unit.test_o19_rerun import recordable_host, stable_provenance  # noqa: E402, F401 -- recordable_host is autouse

LEDGER = "docs/plans/behavioral_graduation_candidates.md"
PREREG_CLAUSE = {"id": "x1", "kind": "prereg", "path": "docs/experiments/data/legacy_old.jsonl", "sha256": "s",
                 "owner": "o", "reason": "r", "date": "2026-10-01"}  # fmt: skip
T1 = "| ID | Claim | Bio-mechanism | Status |\n|---|---|---|---|\n"
T3 = "| ID | CLAUDE.md ref | Mechanism | Bio-claim | Graduation predicate | Status |\n|---|---|---|---|---|---|\n"
BASE_DATE = "2026-10-01T00:00:00+00:00"
HEAD_DATE = "2026-10-02T00:00:00+00:00"
DATA = "docs/experiments/data"


def _git(root: Path, *args: str, date: str = BASE_DATE) -> str:
    env = {**os.environ, "GIT_COMMITTER_DATE": date, "GIT_AUTHOR_DATE": date}
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgSign=false", *args],
        cwd=root, env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip


def ledger(t1_rows: list[str], t3_rows: list[str]) -> str:
    return "# Ledger\n\n" + T1 + "\n".join(t1_rows) + "\n\n## Tier 3\n\n" + T3 + "\n".join(t3_rows) + "\n"


def t1(row_id: str, status: str) -> str:
    return f"| {row_id} | claim {row_id} | mech | {status} Regression guard: x. |"


def t3(row_id: str, status: str) -> str:
    return f"| {row_id} | ref | mech | bio {row_id} | pred | {status} Regression guard: x. |"


class Rig:
    """A temp repo: ``base()`` commits the BASE, ``head()`` the change; ``run()`` gates HEAD against BASE."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True)
        _git(root, "init", "-q", "-b", "main")
        (root / "scripts").mkdir()
        shutil.copy(REPO / "scripts" / "o19_verdict.py", root / "scripts" / "o19_verdict.py")
        shutil.copy(REPO / "scripts" / "o19_rerun.py", root / "scripts" / "o19_rerun.py")
        import o19_verdict as v

        for p in v.PROTOCOL.values():  # every campaign's prereg: a verdict binds its own
            self.write(p["prereg"], (REPO / p["prereg"]).read_bytes())
        self.write(G.EXCEPTIONS, "[]\n")
        self.write(G.LEGACY_SNAPSHOT, "{}\n")
        self.write(G.PASS_TABLE, (REPO / G.PASS_TABLE).read_text())
        self.write(f"{DATA}/legacy_old.jsonl", '{"x": 1}\n')
        # Every rig data entry is PASS unless a test says otherwise (the gate refuses a record with no status).
        self.prereg = {DATA: "PASS", f"{DATA}/rerun_exp09_o19": "PASS", f"{DATA}/rerun_exp10_o19": "PASS"}

    def write(self, rel: str, text: str | bytes) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())

    def commit(self, msg: str, date: str) -> str:
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", msg, date=date)
        return _git(self.root, "rev-parse", "HEAD")

    def mark(self, ref: str, commit: str, start: int) -> dict:
        """Push an attempt's start marker as the harness does (an annotated tag dated ``start``), and return the marker
        fields the writer reads back from it."""
        _git(self.root, "tag", "-a", "-m", "start", ref.removeprefix("refs/tags/"), commit, date=f"@{start} +0000")
        return {"ref": ref, "object": _git(self.root, "rev-parse", ref), "peeled": commit, "tagger_date": float(start)}

    def base(self, text: str) -> str:
        self.write(LEDGER, text)
        self.base_sha = self.commit("base", BASE_DATE)
        return self.base_sha

    def head(self, text: str) -> str:
        self.write(LEDGER, text)
        return self.commit("head", HEAD_DATE)

    def run(self) -> tuple[list[str], list[str]]:
        failures, notes, _ = G.gate(self.root, base=self.base_sha, prereg=self.prereg)
        return failures, notes


# ── an O19 attempt as the harness writes it, stamped as the verdict writer would ─────────────────────────


def o19_attempt(rig: Rig, exp: str, executed: str, *, monkeypatch, rows_edit=None, side_branch: bool = False,
                earlier=None, rowless_first: bool = False) -> dict:  # fmt: skip
    """Write a complete O19 attempt for ``exp`` (run on ``executed``), land its rows and session files on main's
    first-parent history (``rig.base_sha`` moves to the landing), and write (uncommitted) the verdict the writer
    stamps AT that landing commit: ``verdict_commit`` = its executed commit = the landing, each bound blob read there.
    ``rows_edit(rig)`` changes the data before it lands; ``side_branch`` lands it on a branch merged ``--no-ff``.
    #1079: ``earlier(rows, data_dir)`` first writes an earlier attempt (a mock attempt it then edits, e.g. aborts);
    ``rowless_first`` declares an earlier start marker (k = 1) whose rows never landed."""
    import o19_rerun as h
    import o19_verdict as v
    from _provenance import stamp_verdict

    data_dir = rig.root / v.data_dir(exp)
    rows_path = data_dir / "rows.jsonl"
    stable_provenance(monkeypatch)
    monkeypatch.setattr(h._provenance, "_RUN_ID", {})
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: rows_path)
    first = ""
    if earlier is not None:
        assert h.main(["run", "--exp", exp, "--mock"]) == 0
        first_rows = [json.loads(ln) for ln in rows_path.read_text().splitlines()]
        earlier(first_rows, data_dir)
        first = "".join(json.dumps(r, sort_keys=True) + "\n" for r in first_rows)
        rows_path.write_text("")  # the harness's own reading may call an edited attempt complete
        monkeypatch.setattr(h._provenance, "_RUN_ID", {})
    assert h.main(["run", "--exp", exp, "--mock"]) == 0
    rows_path.write_text(first + rows_path.read_text())
    rows = [json.loads(ln) for ln in rows_path.read_text().splitlines()]
    run_order = list(dict.fromkeys(r["provenance"]["harness_run_id"] for r in rows))
    for r in rows:  # as a real attempt on the rig: not mock, run on a commit on main, its sims stamped likewise
        # stamped with its attempt's k and start marker as a real attempt's row is (a mock attempt has no marker)
        rid = r["provenance"]["harness_run_id"]
        k = run_order.index(rid) + 1 + (1 if rowless_first else 0)
        r.update(attempt_k=k, marker=f"{v.MARKER_NAMESPACE}/{exp}/attempt-{k}-{rid}")
        r["mock"] = False
        r["provenance"].update(executed_git_hash=executed, working_tree_dirty_src_scripts=False)
        for sim in r.get("sims") or []:
            sim.update(executed_git_hash=executed, working_tree_dirty_src_scripts=False, ts=sim.get("ts") or r["ts"])
    rows_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    if rows_edit:
        rows_edit(rig)
    if first:  # the earlier attempt lands before the next one starts, as the harness requires
        both = rows_path.read_text().splitlines(keepends=True)
        rows_path.write_text("".join(both[: len(first.splitlines())]))
        rig.commit(f"o19 {exp}: attempt 1's rows land", BASE_DATE)
        rows_path.write_text("".join(both))
    if side_branch:
        _git(rig.root, "checkout", "-q", "-b", "side")
    landed = rig.commit(f"o19 {exp}: the attempt's rows land", BASE_DATE)
    rig.base_sha = landed
    if side_branch:
        _git(rig.root, "checkout", "-q", "main")
        _git(rig.root, "merge", "-q", "--no-ff", "-m", "merge the attempt", "side")
        rig.base_sha = _git(rig.root, "rev-parse", "HEAD")
    rows = [json.loads(ln) for ln in rows_path.read_text().splitlines()]
    attempts = v.attempts_from_rows(rows)
    run_ids = [*(["0" * 32] if rowless_first else []), *attempts]
    ordered = [{"run_id": rid, "k": k, "rows": attempts.get(rid, [])} for k, rid in enumerate(run_ids, 1)]
    judge = R.load_o19_judge(_git_bytes(rig.root, f"{landed}:{R.O19_JUDGE}"))  # the judge the rig holds there
    assert not isinstance(judge, str), judge
    out = judge.judge(exp, ordered, data_dir)
    out.pop("within_campaign_leak_notes", None)  # as the writer does (#1079 S1: the prose is never persisted)
    bound = {
        p: _git(rig.root, "rev-parse", f"{landed}:{p}") for p in (R.O19_JUDGE, R.O19_RERUN, v.PROTOCOL[exp]["prereg"])
    }
    start = int(min(r["ts"] for r in rows)) - 1
    markers = [
        {"run_id": a["run_id"], "k": a["k"],
         **rig.mark(f"{v.MARKER_NAMESPACE}/{exp}/attempt-{a['k']}-{a['run_id']}", executed,
                    int(min((r["ts"] for r in a["rows"]), default=start)) - 1)}
        for a in ordered
    ]  # fmt: skip
    out.update(
        apparatus_checked=True,
        apparatus={"markers": markers},
        bound_files=bound,
        verdict_commit=landed,
        verdict_source_sha256=hashlib.sha256(_git_bytes(rig.root, f"{landed}:{R.O19_JUDGE}")).hexdigest(),
        provenance={
            "executed_git_hash": landed,
            "code_tree_sha256": "t" * 64,
            "working_tree_dirty_src_scripts": False,
        },
    )
    data_bytes = rows_path.read_bytes()
    stamp_verdict(out, repo_root=rig.root, kind=v.PROTOCOL[exp]["kind"], data=rows_path, data_bytes=data_bytes,
                  scope={"all_rows": True}, mock=False)  # fmt: skip
    out = json.loads(json.dumps(out))  # as the writer's JSON file holds it
    (data_dir / "verdict.json").write_text(json.dumps(out, indent=1))
    return out


def _git_bytes(root: Path, spec: str) -> bytes:
    return subprocess.run(["git", "cat-file", "blob", spec], cwd=root, capture_output=True, check=True).stdout


@pytest.fixture
def rig(tmp_path) -> Rig:
    return Rig(tmp_path / "repo")


def _t39_move(
    rig: Rig,
    monkeypatch,
    *,
    verdict_edit=None,
    rows_edit=None,
    head_edit=None,
    ledger_token="PARTIAL",
    row="T3-9",
    side_branch=False,
    qualifier="narrow: H3 not measured",
):
    """BASE: T3-9 STALE, then an O19 Exp 09 attempt's rows landed (``rows_edit`` before they land). HEAD: its
    verdict (``verdict_edit``), any ``head_edit`` to the tree, and ``row`` moved to ``ledger_token`` citing it."""
    rig.base(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    record = o19_attempt(rig, "09", rig.base_sha, monkeypatch=monkeypatch, rows_edit=rows_edit, side_branch=side_branch)
    if head_edit:
        head_edit(rig)
    if verdict_edit:
        verdict_edit(record)
        (rig.root / DATA / "rerun_exp09_o19" / "verdict.json").write_text(json.dumps(record, indent=1))
    cite = f"**Evidence:** `{DATA}/rerun_exp09_o19/verdict.json`."
    # The real T3-9 claims the `narrow` scope (H3 not measured), the one exp09_verdict supports (#1141).
    qualifier = f" ({qualifier})" if qualifier else ""
    status = f"**Status: {ledger_token} 2026-10-02**{qualifier}. {cite}"
    t1_row = t1("T1-1", status if row == "T1-1" else "**Status: STALE 2026-09-30**.")
    t3_row = t3("T3-9", status if row == "T3-9" else "**Status: STALE 2026-09-30**.")
    rig.head(ledger([t1_row], [t3_row]))
    return record


# ── the O19 path: T3-9 STALE -> PARTIAL on an Exp 09 PARTIAL verdict ─────────────────────────────────────


def test_an_o19_partial_verdict_moves_t3_9_to_partial(rig, monkeypatch) -> None:
    record = _t39_move(rig, monkeypatch)
    assert record["verdict"] == "PARTIAL"  # Exp 09's pre-registered ceiling (H3 not measured)
    failures, _ = rig.run()
    assert failures == []


def test_a_partial_verdict_does_not_support_maintained(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, ledger_token="MAINTAINED")
    failures, _ = rig.run()
    assert any("does not support MAINTAINED" in f for f in failures), failures


def test_a_verdict_supports_only_its_own_rows(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, row="T1-1")
    failures, _ = rig.run()
    assert any("may not support T1-1" in f for f in failures), failures


def test_a_pass_table_added_in_the_same_pr_supports_nothing(rig, monkeypatch) -> None:
    rig.write(G.PASS_TABLE, "{}\n")  # empty on main
    _t39_move(rig, monkeypatch)
    rig.write(G.PASS_TABLE, (REPO / G.PASS_TABLE).read_text())
    rig.commit("table in the same PR", HEAD_DATE)
    failures, _ = rig.run()
    assert any("not in the merge-base pass table" in f for f in failures), failures


def test_the_apparatus_must_have_been_checked(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r.update(apparatus_checked=False))
    failures, _ = rig.run()
    # The record itself is NOT-ESTABLISHED (the pass table's `require` would refuse it too, as a second layer).
    assert any("apparatus (markers, ruleset, landing) was not checked" in f for f in failures), failures


def test_a_tampered_session_file_is_refused(rig, monkeypatch) -> None:
    def tamper(rig):
        sessions = [p for p in (rig.root / DATA / "rerun_exp09_o19").iterdir() if p.is_dir()]
        report = sessions[0] / "report.json"
        report.write_text(report.read_text() + " ")

    _t39_move(rig, monkeypatch, head_edit=tamper)  # in the PR, after the verdict was written
    failures, _ = rig.run()
    assert any("differs from its row's SHA-256" in f for f in failures), failures


def test_a_session_file_present_plain_and_gz_is_refused(rig, monkeypatch) -> None:
    def both(rig):
        sessions = [p for p in (rig.root / DATA / "rerun_exp09_o19").iterdir() if p.is_dir()]
        gz = sessions[0] / "run_log.jsonl.gz"
        import gzip

        (sessions[0] / "run_log.jsonl").write_bytes(gzip.decompress(gz.read_bytes()))

    _t39_move(rig, monkeypatch, head_edit=both)
    failures, _ = rig.run()
    assert any("present both plain and .gz" in f for f in failures), failures


def test_the_judge_must_be_the_one_that_wrote_the_verdict(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r.update(verdict_source_sha256="0" * 64))
    failures, _ = rig.run()
    assert any("verdict_source_sha256 is not the bound judge's" in f for f in failures), failures


def test_a_verdict_the_judge_does_not_reproduce_is_refused(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r.update(verdict="PASS"))
    failures, _ = rig.run()
    assert any("bound judge gives a different verdict" in f for f in failures), failures


def test_rows_without_a_marker_are_refused(rig, monkeypatch) -> None:
    marker = {"run_id": "f" * 32, "k": 1, "ref": f"refs/tags/o19/09/attempt-1-{'f' * 32}"}  # well formed, not the rows'

    def swap(r):
        r["apparatus"] = {"markers": [{**marker, "peeled": r["apparatus"]["markers"][0]["peeled"]}]}

    _t39_move(rig, monkeypatch, verdict_edit=swap)
    failures, _ = rig.run()
    assert any("no start marker" in f for f in failures), failures


def test_mock_rows_sink_the_verdict(rig, monkeypatch) -> None:
    def mock(rig):
        p = rig.root / DATA / "rerun_exp09_o19" / "rows.jsonl"
        rows = [json.loads(ln) for ln in p.read_text().splitlines()]
        rows[0]["mock"] = True
        p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

    _t39_move(rig, monkeypatch, rows_edit=mock)  # mock rows landed and were judged: data_sha256 is honest
    failures, _ = rig.run()
    assert any("verdict over mock" in f for f in failures), failures


def test_new_support_must_be_pre_registered(rig, monkeypatch) -> None:
    rig.prereg = {f"{DATA}/rerun_exp09_o19": "OUT_OF_SCOPE"}
    _t39_move(rig, monkeypatch)
    failures, _ = rig.run()
    assert any("prereg status OUT_OF_SCOPE" in f for f in failures), failures


# ── legacy evidence, exceptions, the snapshot ────────────────────────────────────────────────────────────


def _legacy_snapshot(rig: Rig) -> None:
    data = (rig.root / DATA / "legacy_old.jsonl").read_bytes()
    rig.write(G.LEGACY_SNAPSHOT, json.dumps({f"{DATA}/legacy_old.jsonl": hashlib.sha256(data).hexdigest()}))


def test_a_date_advance_on_legacy_evidence_needs_new_support(rig, monkeypatch) -> None:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)  # the rig's files count as pre-M1a
    _legacy_snapshot(rig)
    cite = f"**Evidence:** `{DATA}/legacy_old.jsonl`."
    rig.base(
        ledger([t1("T1-13", f"**Status: EARNED 2026-09-16**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    rig.head(
        ledger([t1("T1-13", f"**Status: EARNED 2026-10-02**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    failures, notes = rig.run()
    assert any("no NEW support" in f for f in failures), failures
    assert any("LEGACY" in n for n in notes)


def test_an_untouched_positive_row_is_not_judged(rig, monkeypatch) -> None:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    cite = f"**Evidence:** `{DATA}/legacy_old.jsonl`."
    text = ledger(
        [t1("T1-13", f"**Status: EARNED 2026-09-16**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    )
    rig.base(text)
    rig.head(text.replace("# Ledger", "# The ledger"))
    assert rig.run()[0] == []


def test_an_active_exception_may_supply_the_support(rig, monkeypatch) -> None:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    cite = f"**Evidence:** `{DATA}/legacy_old.jsonl`."
    digest = hashlib.sha256((rig.root / DATA / "legacy_old.jsonl").read_bytes()).hexdigest()
    rig.write(G.EXCEPTIONS, json.dumps([{
        "id": "x1", "kind": "ledger", "row": "T1-13", "from": "EARNED", "to": "EARNED", "to_date": "2026-10-02",
        "path": f"{DATA}/legacy_old.jsonl", "sha256": digest, "owner": "owner", "reason": "r", "date": "2026-10-01",
    }]))  # fmt: skip
    rig.base(
        ledger([t1("T1-13", f"**Status: EARNED 2026-09-16**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    rig.head(
        ledger([t1("T1-13", f"**Status: EARNED 2026-10-02**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    assert rig.run()[0] == []


def test_the_exceptions_file_is_append_only(rig) -> None:
    entry = PREREG_CLAUSE
    rig.write(G.EXCEPTIONS, json.dumps([entry]))
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    rig.write(G.EXCEPTIONS, "[]")
    rig.head(text)
    assert any("append-only" in f for f in rig.run()[0])


def test_the_legacy_snapshot_only_shrinks_and_must_stay_true(rig, monkeypatch) -> None:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    _legacy_snapshot(rig)  # a key added after main
    rig.head(text)
    assert any("only shrinks" in f for f in rig.run()[0])


def test_a_changed_legacy_record_is_stale(rig, monkeypatch) -> None:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    rig.write(f"{DATA}/legacy_old.jsonl", '{"x": 2}\n')
    rig.head(text)
    assert any("changed since it was snapshotted" in f for f in rig.run()[0])


# ── units ────────────────────────────────────────────────────────────────────────────────────────────────


def test_require_is_dotted_strict_and_missing_is_unmet() -> None:
    assert G.require_met({"noop_kit": {"kit_pass": True}}, {"noop_kit.kit_pass": True})
    assert not G.require_met({"noop_kit": {"kit_pass": 1}}, {"noop_kit.kit_pass": True})  # 1 == True, but not the type
    assert not G.require_met({"noop_kit": None}, {"noop_kit.kit_pass": True})
    assert not G.require_met({}, {"apparatus_checked": True})


def test_finish_reasons_never_admit_a_failure() -> None:
    from maxim.simulation.sim_types import SIMULATION_FAILURE_FINISH_REASONS

    assert not (R.FINISH_OK & SIMULATION_FAILURE_FINISH_REASONS)
    assert all(not R.finish_ok(r) for r in SIMULATION_FAILURE_FINISH_REASONS)


def test_the_real_pass_table_names_the_o19_rows() -> None:
    table = json.loads((REPO / G.PASS_TABLE).read_text())
    assert table["exp10_verdict"]["rows"] == ["T1-1"] and table["exp09_verdict"]["rows"] == ["T3-9"]
    assert "MAINTAINED" not in table["exp09_verdict"]["targets"] or table["exp09_verdict"]["targets"]["MAINTAINED"] == [
        "PASS"
    ]
    assert table["exp09_verdict"]["targets"]["PARTIAL"] == ["PARTIAL"]
    assert not any(k.startswith(("exp54", "gate6")) for k in table)  # no ledger row / never support


def test_the_real_pass_table_supports_exp63_earned_from_pass_only() -> None:
    """Exp 63's prereg: ``exp63_verdict`` -> {PASS} supports EARNED on the new row T1-16 (NOT SHOWN supports nothing),
    and only from an apparatus-checked verdict; it is an O19 kind, so its bound judge is re-run. REPRODUCED (#1059)
    is for a successor campaign's PASS only: Exp 63 has none, and the gate refuses it from its root campaign."""
    table = json.loads((REPO / G.PASS_TABLE).read_text())
    assert table["exp63_verdict"] == {
        "rows": ["T1-16"],
        "targets": {"EARNED": ["PASS"], "REPRODUCED": ["PASS"]},
        "require": {"apparatus_checked": True},
        "scopes": ["narrow"],
    }
    assert G.pass_table_problems(table, "HEAD") == [] and "exp63_verdict" in R.O19_KINDS
    import o19_verdict as v

    assert {p["kind"] for p in v.PROTOCOL.values()} <= R.O19_KINDS  # every campaign's verdicts are re-judged


def test_the_real_pass_table_supports_exp63b_earned_from_pass_only() -> None:
    """Exp 63b's prereg (OD2, owner decision 2026-11-02): ``exp63b_verdict`` -> {PASS} supports EARNED (narrow) on
    T1-16 and nothing else: NOT SHOWN does not raise the row, and a root campaign has no REPRODUCED."""
    table = json.loads((REPO / G.PASS_TABLE).read_text())
    assert table["exp63b_verdict"] == {
        "rows": ["T1-16"],
        "scopes": ["narrow"],
        "targets": {"EARNED": ["PASS"]},
        "require": {"apparatus_checked": True},
    }
    assert G.pass_table_problems(table, "HEAD") == [] and "exp63b_verdict" in R.O19_KINDS


def test_the_real_pass_table_supports_exp63c_earned_from_pass_only() -> None:
    """Exp 63c's prereg (§Attempts, verdict, ledger): ``exp63c_verdict`` -> {PASS} supports EARNED (narrow) on T1-16
    and nothing else: NOT SHOWN does not raise the row (OD2), and a root campaign has no REPRODUCED."""
    table = json.loads((REPO / G.PASS_TABLE).read_text())
    assert table["exp63c_verdict"] == {
        "rows": ["T1-16"],
        "scopes": ["narrow"],
        "targets": {"EARNED": ["PASS"]},
        "require": {"apparatus_checked": True},
    }
    assert G.pass_table_problems(table, "HEAD") == [] and "exp63c_verdict" in R.O19_KINDS


def test_unknown_digests_never_match() -> None:
    assert R.unknown("unknown") and R.unknown("unknown: OSError") and R.unknown(None) and R.unknown("")
    assert not R.unknown("a" * 64)


# ── more rules: time, code on main, sims, the removal ratchet, triggers, record kinds ────────────────────


def _edit_rows(rig: Rig, exp: str, fn) -> None:
    import o19_verdict as v

    p = rig.root / v.data_dir(exp) / "rows.jsonl"
    rows = [json.loads(ln) for ln in p.read_text().splitlines()]
    for r in rows:
        fn(r)
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def _restamp(rig: Rig, exp: str):
    import o19_verdict as v

    def edit(record):
        record["data_sha256"] = hashlib.sha256((rig.root / v.data_dir(exp) / "rows.jsonl").read_bytes()).hexdigest()

    return edit


def test_runs_older_than_the_previous_status_are_not_new_support(rig, monkeypatch) -> None:
    # Inside the clock-skew window of the commit it ran on, but not after the base set the row's STALE status.
    ts = rig_epoch(BASE_DATE) - 100
    _t39_move(rig, monkeypatch, rows_edit=lambda rg: _edit_rows(rg, "09", lambda r: r.update(ts=ts)))
    failures, _ = rig.run()
    assert any("not after the previous status was set" in f for f in failures), failures


def test_code_not_on_main_is_refused(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, rows_edit=lambda rg: _edit_rows(rg, "09", lambda r: r["provenance"].update(
        executed_git_hash="f" * 40)))  # fmt: skip
    failures, _ = rig.run()
    assert any("is not on main" in f for f in failures), failures


def test_an_o19_sim_whose_code_changed_is_refused(rig, monkeypatch) -> None:
    def changed(r):
        for sim in r.get("sims") or []:
            sim["code_changed_during_run"] = True

    _t39_move(rig, monkeypatch, rows_edit=lambda rg: _edit_rows(rg, "09", changed))
    failures, _ = rig.run()
    assert any("code_changed_during_run" in f for f in failures), failures


def test_removing_established_evidence_keeps_one(rig, monkeypatch) -> None:
    """BASE: T1-1 MAINTAINED on an Exp 10 O19 verdict (ESTABLISHED). HEAD: the verdict dropped for a legacy file."""
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    _git(rig.root, "init", "-q")  # (already a repo; keeps the fixture shape explicit)
    rig.write(
        LEDGER, ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    first = rig.commit("main before the run", BASE_DATE)
    o19_attempt(rig, "10", first, monkeypatch=monkeypatch)  # lands the rows; the base below commits the verdict
    cite_v = f"**Evidence:** `{DATA}/rerun_exp10_o19/verdict.json`."
    rig.base(
        ledger(
            [t1("T1-1", f"**Status: MAINTAINED 2026-10-01**. {cite_v}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
        )
    )
    cite_l = f"**Evidence:** `{DATA}/legacy_old.jsonl`."
    rig.head(
        ledger(
            [t1("T1-1", f"**Status: MAINTAINED 2026-10-01**. {cite_l}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
        )
    )
    failures, _ = rig.run()
    assert any("keeps none" in f for f in failures), failures


def _qrow(q):
    import _ledger as L

    r = L.Row(id="T1-1", table="T1", line=1, cells={})
    r.token, r.date, r.qualifier = "MAINTAINED", "2026-10-01", q
    return r


@pytest.mark.parametrize(
    ("old", "new", "expect"),
    [
        # #1108: the old substring test fired on none of the first three
        ("rung A", "rung A and B", ["qualifier changed", "qualifier widened"]),
        ("narrow", "narrow-ish", ["qualifier changed", "qualifier widened"]),
        ("narrow", "narrowly true in general", ["qualifier changed", "qualifier widened"]),
        ("narrow", "narrow, one model", ["qualifier changed"]),  # appended detail, same scope word: judged only
        ("rung A", "rung A, and rung B", ["qualifier changed"]),  # the stated residual: judged, not a widening
        ("narrow", "rung A", ["qualifier changed", "qualifier widened"]),
        ("narrow", None, ["qualifier removed", "qualifier widened"]),
        (None, "narrow", ["qualifier added"]),
        ("narrow", "narrow ", ["qualifier changed"]),  # raw compare: one table line, so whitespace is an edit
        ("narrow", "narrow", []),
        (None, None, []),
    ],
)
def test_every_qualifier_change_but_an_exact_match_triggers(old, new, expect) -> None:
    assert G.triggers_for(_qrow(new), _qrow(old), set(), []) == expect
    assert G.qualifier_widens(_qrow(old), _qrow(new)) == ("qualifier widened" in expect)


def _qualifier_case(rig, monkeypatch, old_q, new_q, exceptions=None):
    """T1-13 EARNED on LEGACY evidence, same token and date; only the qualifier changes."""
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    cite = f"**Evidence:** `{DATA}/legacy_old.jsonl`."
    digest = hashlib.sha256((rig.root / DATA / "legacy_old.jsonl").read_bytes()).hexdigest()
    if exceptions is not None:
        rig.write(G.EXCEPTIONS, json.dumps([
            {"id": f"x{i}", "kind": "ledger", "row": "T1-13", "from": "EARNED", "to": "EARNED",
             "to_date": "2026-09-16", "path": f"{DATA}/legacy_old.jsonl", "sha256": digest, "owner": "owner",
             "reason": "r", "date": "2026-10-01", **extra}
            for i, extra in enumerate(exceptions)
        ]))  # fmt: skip

    def status(q):
        return f"**Status: EARNED 2026-09-16**{f' ({q})' if q else ''}. {cite}"

    stale = [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    rig.base(ledger([t1("T1-13", status(old_q))], stale))
    rig.head(ledger([t1("T1-13", status(new_q))], stale))
    return rig.run()[0]


@pytest.mark.parametrize(("old_q", "new_q"), [("rung A", None), ("rung A", "rung B"), ("narrow", "narrow-ish")])
def test_a_widened_qualifier_needs_new_support(rig, monkeypatch, old_q, new_q) -> None:
    failures = _qualifier_case(rig, monkeypatch, old_q, new_q)
    assert any("T1-13: no NEW support" in f and "`to_qualifier`" in f for f in failures), failures


@pytest.mark.parametrize(("old_q", "new_q"), [("rung A", "rung A, seed 42"), (None, "narrow")])
def test_a_narrowed_or_added_qualifier_is_judged_only(rig, monkeypatch, old_q, new_q) -> None:
    assert _qualifier_case(rig, monkeypatch, old_q, new_q) == []


def test_only_an_exception_bound_to_the_new_qualifier_supports_a_widening(rig, monkeypatch) -> None:
    """Design pass: for a pure widening every clause at the current (to, to_date) reads as settled, so a re-date
    clause would support every later widening. Only a clause naming THIS qualifier does."""
    failures = _qualifier_case(rig, monkeypatch, "rung A", "rung B", exceptions=[{}])
    assert any("no NEW support" in f for f in failures), failures


def test_an_exception_naming_the_widened_qualifier_supplies_the_support(rig, monkeypatch) -> None:
    assert _qualifier_case(rig, monkeypatch, "rung A", "rung B", exceptions=[{"to_qualifier": "rung B"}]) == []


def test_an_exception_naming_another_qualifier_does_not(rig, monkeypatch) -> None:
    failures = _qualifier_case(rig, monkeypatch, "rung A", None, exceptions=[{"to_qualifier": "rung B"}])
    assert any("no NEW support" in f for f in failures), failures


def test_the_widening_hint_is_absent_from_a_plain_re_date(rig, monkeypatch) -> None:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    cite = f"**Evidence:** `{DATA}/legacy_old.jsonl`."
    stale = [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    rig.base(ledger([t1("T1-13", f"**Status: EARNED 2026-09-16**. {cite}")], stale))
    rig.head(ledger([t1("T1-13", f"**Status: EARNED 2026-10-02**. {cite}")], stale))
    failures = rig.run()[0]
    assert any("no NEW support" in f for f in failures) and not any("to_qualifier" in f for f in failures), failures


@pytest.mark.parametrize("bad", ["", 3, ["rung B"]])
def test_to_qualifier_must_be_a_string_or_null(bad) -> None:
    clause = {"id": "x", "kind": "ledger", "row": "T1-1", "from": "EARNED", "to": "EARNED", "to_date": "2026-10-01",
              "path": "p", "sha256": "s", "owner": "o", "reason": "r", "date": "2026-10-01", "to_qualifier": bad}  # fmt: skip
    assert any("to_qualifier" in p for p in G.exceptions_problems([], [clause]))
    assert not any("to_qualifier" in p for p in G.exceptions_problems([], [{**clause, "to_qualifier": None}]))


def test_uncommitted_gated_files_fail(rig) -> None:
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    rig.head(text.replace("# Ledger", "# The ledger"))
    rig.write(f"{DATA}/new.jsonl", "{}\n")
    assert any("uncommitted" in f for f in rig.run()[0])


def rig_epoch(iso: str) -> int:
    import datetime as dt

    return int(dt.datetime.fromisoformat(iso).timestamp())


def _ctx(rig: Rig) -> G.Ctx:
    return G.Ctx(
        repo=G.Repo(rig.root), base=rig.base_sha, ref="HEAD", legacy={}, prereg={DATA: "PASS"}, table={}, retired={}
    )


def test_event_log_groups(rig) -> None:
    sys.path.insert(0, str(REPO / "scripts" / "orient_backbone"))
    from live_common import provenance_digest

    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    block = {"executed_git_hash": rig.base_sha, "code_tree_sha256": "a" * 64,
             "working_tree_dirty_src_scripts": False, "harness_family": "in_process"}  # fmt: skip
    d = provenance_digest(block)

    def line(kind, gid, **kw):
        return json.dumps({"record_kind": kind, "log_run_id": gid, "mock": False, "provenance_sha256": d, "ts": 2e9,
                           **kw})  # fmt: skip

    ok = [line("harness_event", "g1", provenance=block), line("harness_run_end", "g1", status="ok",
          provenance=block, end_code_tree_sha256="a" * 64)]  # fmt: skip
    failed = [line("harness_event", "g2", provenance=block), line("harness_run_end", "g2", status="failed",
              provenance=block, end_code_tree_sha256="a" * 64)]  # fmt: skip
    rig.write(f"{DATA}/ev_ok.jsonl", "\n".join(ok + failed) + "\n")
    rig.write(f"{DATA}/ev_none.jsonl", "\n".join(failed) + "\n")
    rig.write(f"{DATA}/ev_mock.jsonl", "\n".join(ok).replace('"mock": false', '"mock": true', 1) + "\n")
    rig.commit("logs", HEAD_DATE)
    ctx = _ctx(rig)
    assert G.judge_entry(f"{DATA}/ev_ok.jsonl", ctx).status == G.ESTABLISHED  # the failed group is excluded
    assert G.judge_entry(f"{DATA}/ev_none.jsonl", ctx).status == G.NOT_ESTABLISHED  # no group ended ok
    assert G.judge_entry(f"{DATA}/ev_mock.jsonl", ctx).status == G.NOT_ESTABLISHED  # a mock line sinks the file


def test_sim_reports_and_instrument_checks(rig) -> None:
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    prov = {"executed_git_hash": rig.base_sha, "code_tree_sha256": "a" * 64, "end_code_tree_sha256": "a" * 64,
            "working_tree_dirty_src_scripts": False, "code_changed_during_run": False, "configured_n_ctx": 8192,
            "language_profile": "mistral-7b-instruct-v0.2", "language_router_n_ctx": 8192}  # fmt: skip
    report = {"record_kind": "sim_report", "finish_reason": "max_turns", "ts": 2e9, "provenance": prov}
    rig.write(f"{DATA}/s_ok/report.json", json.dumps(report))
    rig.write(f"{DATA}/s_abort/report.json", json.dumps({**report, "finish_reason": "planning_failed"}))
    check = {"record_kind": "instrument_check", "status": "ok", "pass": False, "mock": False, "provenance": prov}
    rig.write(f"{DATA}/check.json", json.dumps(check))
    rig.commit("records", HEAD_DATE)
    ctx = _ctx(rig)
    assert G.judge_entry(f"{DATA}/s_ok", ctx).status == G.ESTABLISHED
    abort = G.judge_entry(f"{DATA}/s_abort", ctx)
    assert abort.status == G.NOT_ESTABLISHED and any("planning_failed" in r for r in abort.reasons)
    assert G.judge_entry(f"{DATA}/check.json", ctx).status == G.NOT_ESTABLISHED  # did not pass


def test_a_mock_row_sinks_a_cited_rows_file(rig, monkeypatch) -> None:
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    prov = {"executed_git_hash": rig.base_sha, "code_tree_sha256": "a" * 64, "working_tree_dirty_src_scripts": False,
            "harness_family": "in_process"}  # fmt: skip
    row = {"record_kind": "harness_row", "status": "ok", "mock": False, "ts": 2e9, "provenance": prov}
    rig.write(f"{DATA}/rows_ok.jsonl", json.dumps(row) + "\n")
    rig.write(f"{DATA}/rows_mock.jsonl", json.dumps(row) + "\n" + json.dumps({**row, "mock": True}) + "\n")
    rig.commit("rows", HEAD_DATE)
    ctx = _ctx(rig)
    assert G.judge_entry(f"{DATA}/rows_ok.jsonl", ctx).status == G.ESTABLISHED
    j = G.judge_entry(f"{DATA}/rows_mock.jsonl", ctx)
    assert j.status == G.NOT_ESTABLISHED and any("a line is mock" in r for r in j.reasons)


def test_a_one_line_rows_file_is_judged_by_the_rows_rules(rig) -> None:
    """A one-line rows file is valid single-document JSON too; it must still meet the rows-file rules."""
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    prov = {"executed_git_hash": rig.base_sha, "code_tree_sha256": "a" * 64, "working_tree_dirty_src_scripts": False,
            "harness_family": "spawning"}  # fmt: skip
    row = {"record_kind": "harness_row", "status": "ok", "mock": False, "ts": 2e9, "provenance": prov}
    rig.write(f"{DATA}/one_row.jsonl", json.dumps(row) + "\n")
    rig.commit("one row", HEAD_DATE)
    j = G.judge_entry(f"{DATA}/one_row.jsonl", _ctx(rig))
    assert j.kind == "harness_row" and any("names no sims" in r for r in j.reasons), (j.kind, j.reasons)


# ── positive controls for each rule (each proven by deleting its mechanism) ──────────────────────────────

STALE_BOTH = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])


def _prov(rig: Rig, **kw) -> dict:
    return {"executed_git_hash": rig.base_sha, "code_tree_sha256": "a" * 64, "working_tree_dirty_src_scripts": False,
            "harness_family": "in_process", **kw}  # fmt: skip


def _row(rig: Rig, **kw) -> dict:
    return {"record_kind": "harness_row", "status": "ok", "mock": False, "ts": 2e9, "provenance": _prov(rig), **kw}


def _sim_report(rig: Rig, **prov) -> dict:
    p = {"executed_git_hash": rig.base_sha, "code_tree_sha256": "a" * 64, "end_code_tree_sha256": "a" * 64,
         "working_tree_dirty_src_scripts": False, "code_changed_during_run": False, "configured_n_ctx": 8192,
         "language_profile": "mistral-7b-instruct-v0.2", "language_router_n_ctx": 8192, **prov}  # fmt: skip
    return {"record_kind": "sim_report", "finish_reason": "max_turns", "ts": 2e9, "provenance": p}


def _judge(rig: Rig, path: str, **ctx_kw) -> R.Judgement:
    ctx = _ctx(rig)
    for k, v in ctx_kw.items():
        setattr(ctx, k, v)
    return G.judge_entry(path, ctx)


def test_status_set_time_is_when_the_base_first_set_the_status(rig) -> None:
    set_at = "2026-09-30T00:00:00+00:00"
    rig.write(LEDGER, STALE_BOTH)
    rig.commit("STALE set", set_at)
    rig.base(STALE_BOTH.replace("claim T1-1", "claim T1-1 reworded"))  # a later ledger commit, T3-9 untouched
    assert G.status_set_time(G.Repo(rig.root), rig.base_sha, "T3-9", "STALE", "2026-09-30") == rig_epoch(set_at)


def test_a_change_to_cited_data_triggers_its_row(rig) -> None:
    rig.base_sha = rig.commit("main before the run", BASE_DATE)
    rig.write(f"{DATA}/r.jsonl", json.dumps(_row(rig)) + "\n")
    cite = f"**Evidence:** `{DATA}/r.jsonl`."
    text = ledger(
        [t1("T1-13", f"**Status: MAINTAINED 2026-09-30**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    )
    rig.base(text)
    rig.write(f"{DATA}/r.jsonl", json.dumps(_row(rig, mock=True)) + "\n")  # the ledger is untouched
    rig.head(text)
    failures, _ = rig.run()
    assert any("T1-13" in f and "a line is mock" in f for f in failures), failures


def _exception_case(rig, monkeypatch, *, where: str, **override) -> list[str]:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    cite = f"**Evidence:** `{DATA}/legacy_old.jsonl`."
    digest = hashlib.sha256((rig.root / DATA / "legacy_old.jsonl").read_bytes()).hexdigest()
    entry = {"id": "x1", "kind": "ledger", "row": "T1-13", "from": "EARNED", "to": "EARNED", "to_date": "2026-10-02",
             "path": f"{DATA}/legacy_old.jsonl", "sha256": digest, "owner": "owner", "reason": "r",
             "date": "2026-10-01", **override}  # fmt: skip
    if where == "base":
        rig.write(G.EXCEPTIONS, json.dumps([entry]))
    rig.base(
        ledger([t1("T1-13", f"**Status: EARNED 2026-09-16**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    if where == "head":
        rig.write(G.EXCEPTIONS, json.dumps([entry]))
    rig.head(
        ledger([t1("T1-13", f"**Status: EARNED 2026-10-02**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    return rig.run()[0]


def test_an_exception_added_in_the_same_change_does_not_act(rig, monkeypatch) -> None:
    failures = _exception_case(rig, monkeypatch, where="head")
    assert any("no NEW support" in f for f in failures), failures


def test_an_exception_pinned_to_other_bytes_does_not_act(rig, monkeypatch) -> None:
    failures = _exception_case(rig, monkeypatch, where="base", sha256="0" * 64)
    assert any("no NEW support" in f for f in failures), failures


def test_an_exception_for_another_transition_is_inert(rig, monkeypatch) -> None:
    failures = _exception_case(rig, monkeypatch, where="base", to_date="2026-10-03")
    assert any("no NEW support" in f for f in failures), failures


def test_an_exception_may_name_a_new_row_and_must_say_from() -> None:
    entry = {"id": "x", "kind": "ledger", "row": "T1-1", "from": None, "to": "EARNED", "to_date": "2026-10-02",
             "path": "p", "sha256": "s", "owner": "o", "reason": "r", "date": "2026-10-01"}  # fmt: skip
    assert G.exceptions_problems([], [entry]) == []
    del entry["from"]
    assert any("lacks a required field" in p for p in G.exceptions_problems([], [entry]))


def test_legacy_needs_a_pre_m1a_add_and_no_record_kind(rig) -> None:
    rig.write(f"{DATA}/early_kind.jsonl", '{"record_kind": "harness_row"}\n')
    rig.commit("before M1a", "2026-09-01T00:00:00+00:00")
    rig.write(f"{DATA}/late.jsonl", '{"x": 3}\n')
    rig.base(STALE_BOTH)
    repo = G.Repo(rig.root)
    assert set(G.generate_legacy(repo)) == {f"{DATA}/legacy_old.jsonl"}
    blob = {p: hashlib.sha256((rig.root / p).read_bytes()).hexdigest()
            for p in (f"{DATA}/legacy_old.jsonl", f"{DATA}/early_kind.jsonl", f"{DATA}/late.jsonl")}  # fmt: skip
    problems = G.legacy_problems(repo, blob, blob)
    assert any("early_kind.jsonl carries a record_kind" in p for p in problems), problems
    assert any("late.jsonl was first committed after M1a" in p for p in problems), problems
    assert not any("legacy_old" in p for p in problems), problems


def _event_lines(rig, *, digest=None, end_tree="a" * 64, ts=2e9, gid="g1", status="ok") -> list[str]:
    from _provenance import provenance_digest

    block = _prov(rig)
    d = digest or provenance_digest(block)

    def line(kind, **kw):
        return json.dumps({"record_kind": kind, "log_run_id": gid, "mock": False, "provenance_sha256": d, "ts": ts,
                           "provenance": block, **kw})  # fmt: skip

    return [line("harness_event"), line("harness_run_end", status=status, end_code_tree_sha256=end_tree)]


def test_an_event_log_binds_each_line_to_its_block_and_its_end_tree(rig) -> None:
    rig.base(STALE_BOTH)
    rig.write(f"{DATA}/ev_digest.jsonl", "\n".join(_event_lines(rig, digest="0" * 64)) + "\n")
    rig.write(f"{DATA}/ev_end.jsonl", "\n".join(_event_lines(rig, end_tree="b" * 64)) + "\n")
    rig.commit("logs", HEAD_DATE)
    j = _judge(rig, f"{DATA}/ev_digest.jsonl")
    assert j.status == G.NOT_ESTABLISHED and any("provenance_sha256 does not match" in r for r in j.reasons)
    j = _judge(rig, f"{DATA}/ev_end.jsonl")
    assert j.status == G.NOT_ESTABLISHED and any("ended on another code tree" in r for r in j.reasons)


def test_a_verdict_over_an_event_log_times_only_its_counted_groups(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _event_lines(rig, ts=2e9) + _event_lines(rig, ts=1.95e9, gid="g2", status="failed")
    rig.write(f"{DATA}/ev.jsonl", "\n".join(lines) + "\n")
    data = (rig.root / DATA / "ev.jsonl").read_bytes()
    verdict = {"record_kind": "verdict", "kind": "exp57_verdict", "verdict": "PASS", "mock": False,
               "data": f"{DATA}/ev.jsonl", "data_sha256": hashlib.sha256(data).hexdigest(),
               "scope": {"all_rows": True}, "provenance": _prov(rig)}  # fmt: skip
    rig.write(f"{DATA}/v.json", json.dumps(verdict))
    rig.commit("verdict", HEAD_DATE)
    j = _judge(rig, f"{DATA}/v.json")
    assert j.status == G.ESTABLISHED, j.reasons
    assert j.time == 2e9  # the failed group's earlier events are not a unit


def test_one_code_tree_per_rows_file(rig) -> None:
    rig.base(STALE_BOTH)
    other = _row(rig, provenance=_prov(rig, code_tree_sha256="b" * 64))
    rig.write(f"{DATA}/two.jsonl", json.dumps(_row(rig)) + "\n" + json.dumps(other) + "\n")
    rig.commit("rows", HEAD_DATE)
    j = _judge(rig, f"{DATA}/two.jsonl")
    assert j.status == G.NOT_ESTABLISHED and any("2 code trees" in r for r in j.reasons), j.reasons


def test_a_verdicts_own_provenance_is_judged(rig, monkeypatch) -> None:
    def off_main(record):
        record["provenance"]["executed_git_hash"] = "f" * 40

    _t39_move(rig, monkeypatch, verdict_edit=off_main)
    failures, _ = rig.run()
    assert any("verdict provenance: executed" in f for f in failures), failures


def test_a_verdict_never_carries_an_allowance(rig, monkeypatch) -> None:
    def allowed(record):
        record["provenance"].update(working_tree_dirty_src_scripts=True, allow_dirty=True)

    _t39_move(rig, monkeypatch, verdict_edit=allowed)
    failures, _ = rig.run()
    assert any("verdict provenance: working_tree_dirty_src_scripts" in f for f in failures), failures


def test_a_verdict_is_bound_to_its_data_bytes(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=lambda record: record.update(data_sha256="0" * 64))
    failures, _ = rig.run()
    assert any("differs from data_sha256" in f for f in failures), failures


def test_verdict_data_lives_under_the_data_root(rig) -> None:
    rig.base(STALE_BOTH)
    verdict = {"record_kind": "verdict", "kind": "exp57_verdict", "verdict": "PASS", "mock": False,
               "data": R.O19_JUDGE, "data_sha256": "0" * 64, "scope": {"all_rows": True},
               "provenance": _prov(rig)}  # fmt: skip
    rig.write(f"{DATA}/v.json", json.dumps(verdict))
    rig.commit("verdict", HEAD_DATE)
    j = _judge(rig, f"{DATA}/v.json")
    assert j.status == G.NOT_ESTABLISHED and any("is not a path under" in r for r in j.reasons), j.reasons


def test_new_supports_data_must_be_pre_registered_too(rig, monkeypatch) -> None:
    rig.prereg = {f"{DATA}/rerun_exp09_o19": "PASS", f"{DATA}/rerun_exp09_o19/rows.jsonl": "OUT_OF_SCOPE"}
    _t39_move(rig, monkeypatch)
    failures, _ = rig.run()
    assert any("its data's OUT_OF_SCOPE" in f for f in failures), failures


def test_a_symlink_is_not_evidence(rig) -> None:
    rig.base(STALE_BOTH)
    os.symlink("legacy_old.jsonl", rig.root / DATA / "link.jsonl")
    rig.commit("link", HEAD_DATE)
    j = _judge(rig, f"{DATA}/link.jsonl")
    assert j.status == G.NOT_ESTABLISHED and any("symlink" in r for r in j.reasons), j.reasons


def test_an_allowance_on_a_clean_tree_is_still_an_allowance(rig) -> None:
    """exp60_run --allow-dirty waives an uncommitted apparatus record on a CLEAN tree: the row carries
    `allow_dirty: true` with `working_tree_dirty_src_scripts: false`, and is judged allowed-dirty (never sole
    support), not clean; a verdict, which accepts no allowance, is refused for it."""
    rig.base(STALE_BOTH)
    waived = _row(rig, provenance=_prov(rig, allow_dirty=True))
    rig.write(f"{DATA}/waived.jsonl", json.dumps(waived) + "\n")
    rig.commit("rows", HEAD_DATE)
    j = _judge(rig, f"{DATA}/waived.jsonl")
    assert j.status == G.ESTABLISHED and j.allowed_dirty, j.reasons
    jv = R.Judgement(path="v")
    R.judge_provenance(_prov(rig, allow_dirty=True), jv, _ctx(rig), "verdict provenance", allow_dirty_ok=False)
    assert jv.status == R.NOT_ESTABLISHED and any("no allowance is accepted" in r for r in jv.reasons), jv.reasons


def test_an_allowance_establishes_but_never_supports(rig) -> None:
    rig.base(STALE_BOTH)
    granted = _row(rig, provenance=_prov(rig, working_tree_dirty_src_scripts=True, allow_dirty=True))
    refused = _row(rig, provenance=_prov(rig, working_tree_dirty_src_scripts=True))
    rig.write(f"{DATA}/granted.jsonl", json.dumps(granted) + "\n")
    rig.write(f"{DATA}/refused.jsonl", json.dumps(refused) + "\n")
    rig.commit("rows", HEAD_DATE)
    j = _judge(rig, f"{DATA}/granted.jsonl")
    assert j.status == G.ESTABLISHED and j.allowed_dirty
    assert _judge(rig, f"{DATA}/refused.jsonl").status == G.NOT_ESTABLISHED
    candidate = R.Judgement(path="v", status=G.ESTABLISHED, kind="verdict", time=3e9, allowed_dirty=True,
                            prereg="PASS", data_prereg="PASS",
                            record={"kind": "exp57_verdict", "verdict": "PASS"})  # fmt: skip
    table = {"exp57_verdict": {"rows": ["T1-12"], "targets": {"EARNED": ["PASS"]}, "scopes": [None]}}
    problem = G.support_problem(candidate, "T1-12", "EARNED", table, 1.0, ctx=_ctx(rig), scope=None)
    assert "allowed-dirty" in (problem or "")


def test_runs_cannot_predate_the_commit_they_ran_on(rig) -> None:
    rig.base(STALE_BOTH)
    rig.write(f"{DATA}/old.jsonl", json.dumps(_row(rig, ts=1.0)) + "\n")
    rig.commit("rows", HEAD_DATE)
    j = _judge(rig, f"{DATA}/old.jsonl")
    assert j.status == G.NOT_ESTABLISHED and any("before the commit it claims" in r for r in j.reasons), j.reasons


def test_triggers_for_a_new_row_and_a_claim_change() -> None:
    import _ledger as L

    def row(claim):
        r = L.Row(id="T1-1", table="T1", line=1, cells={"Claim": claim})
        r.token, r.date = "MAINTAINED", "2026-10-01"
        return r

    assert G.triggers_for(row("a"), None, set(), []) == ["new row"]
    assert "claim changed" in G.triggers_for(row("b"), row("a"), set(), [])
    assert "d/ changed" in G.triggers_for(row("a"), row("a"), {"d/x.jsonl"}, ["d/"])


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        ({"resume": {"resume_loaded": False}}, "resume_loaded is not true"),
        ({"configured_n_ctx": None}, "no configured_n_ctx"),
        ({"language_profile": None}, "no language_profile"),
        ({"language_router_n_ctx": None}, "language ran without a stamped language_router_n_ctx"),
        ({"aut_profile": "qwen", "aut_router_n_ctx": None}, "aut ran without a stamped aut_router_n_ctx"),
    ],
)
def test_a_sim_report_must_stamp_its_model_context_and_resume(rig, edit, why) -> None:
    rig.base(STALE_BOTH)
    rig.write(f"{DATA}/s/report.json", json.dumps(_sim_report(rig, **edit)))
    rig.commit("report", HEAD_DATE)
    j = _judge(rig, f"{DATA}/s")
    assert j.status == G.NOT_ESTABLISHED and any(why in r for r in j.reasons), j.reasons


def test_a_sim_report_needs_a_ts(rig) -> None:
    rig.base(STALE_BOTH)
    report = _sim_report(rig)
    del report["ts"]
    rig.write(f"{DATA}/s/report.json", json.dumps(report))
    rig.commit("report", HEAD_DATE)
    j = _judge(rig, f"{DATA}/s")
    assert j.status == G.NOT_ESTABLISHED and any("no ts" in r for r in j.reasons), j.reasons


def test_a_row_names_its_family_and_only_a_spawner_carries_sims(rig) -> None:
    rig.base(STALE_BOTH)
    sims = _row(rig, sims=[{"session_id": "s"}])
    nameless = _row(rig, provenance={k: v for k, v in _prov(rig).items() if k != "harness_family"})
    rig.write(f"{DATA}/sims.jsonl", json.dumps(sims) + "\n")
    rig.write(f"{DATA}/nameless.jsonl", json.dumps(nameless) + "\n")
    rig.commit("rows", HEAD_DATE)
    j = _judge(rig, f"{DATA}/sims.jsonl")
    assert j.status == G.NOT_ESTABLISHED and any("in-process row carries sims" in r for r in j.reasons), j.reasons
    j = _judge(rig, f"{DATA}/nameless.jsonl")
    assert j.status == G.NOT_ESTABLISHED and any("neither spawning nor in_process" in r for r in j.reasons)


def test_partial_rows_are_judged_on_every_change(rig) -> None:
    rig.base_sha = rig.commit("main before the run", BASE_DATE)
    rig.write(f"{DATA}/r.jsonl", json.dumps(_row(rig, mock=True)) + "\n")
    cite = f"**Evidence:** `{DATA}/r.jsonl`."
    text = ledger(
        [t1("T1-13", f"**Status: PARTIAL 2026-09-30**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    )
    rig.base(text)
    rig.head(text.replace("claim T1-13", "claim T1-13 widened"))
    failures, _ = rig.run()
    assert any("T1-13" in f and "a line is mock" in f for f in failures), failures


def test_leaving_stale_for_a_non_positive_token_is_noted(rig) -> None:
    rig.base(STALE_BOTH)
    rig.head(STALE_BOTH.replace("**Status: STALE 2026-09-30**", "**Status: DROPPED 2026-10-02**", 1))
    failures, notes = rig.run()
    assert failures == [] and any("leaves STALE for DROPPED" in n for n in notes), (failures, notes)


def test_legacy_still_obeys_the_prereg(rig) -> None:
    rig.base(STALE_BOTH)
    path = f"{DATA}/legacy_old.jsonl"
    legacy = {path: hashlib.sha256((rig.root / path).read_bytes()).hexdigest()}
    assert _judge(rig, path, legacy=legacy).status == R.LEGACY
    j = _judge(rig, path, legacy=legacy, prereg={path: "FAIL"})
    assert j.status == G.NOT_ESTABLISHED and any("prereg status FAIL" in r for r in j.reasons)


def test_malformed_records_are_refused_not_raised(rig) -> None:
    rig.base(STALE_BOTH)
    rig.write(f"{DATA}/bad.jsonl.gz", b"not gzip")
    rig.write(f"{DATA}/sims_str.jsonl", json.dumps(_row(rig, provenance=_prov(rig, harness_family="spawning"),
                                                          sims="s")) + "\n")  # fmt: skip
    rig.write(f"{DATA}/rows_ok.jsonl", json.dumps(_row(rig)) + "\n")
    data = (rig.root / DATA / "rows_ok.jsonl").read_bytes()
    verdict = {"record_kind": "verdict", "kind": "exp57_verdict", "verdict": "PASS", "mock": False,
               "data": f"{DATA}/rows_ok.jsonl", "data_sha256": hashlib.sha256(data).hexdigest(),
               "scope": {"run_ids": "r1"}, "provenance": _prov(rig)}  # fmt: skip
    rig.write(f"{DATA}/v_scope.json", json.dumps(verdict))
    rig.write(f"{DATA}/s/report.json", json.dumps({**_sim_report(rig), "provenance": ["x"]}))
    rig.commit("malformed", HEAD_DATE)
    for path in ("bad.jsonl.gz", "sims_str.jsonl", "v_scope.json", "s"):
        assert _judge(rig, f"{DATA}/{path}").status == G.NOT_ESTABLISHED, path


def test_every_demo_line_is_judged(rig) -> None:
    rig.base(STALE_BOTH)
    demo = {"record_kind": "harness_demo", "mock": False, "provenance": _prov(rig)}
    rig.write(f"{DATA}/demo.jsonl", json.dumps(demo) + "\n" + json.dumps({**demo, "mock": True}) + "\n")
    rig.commit("demo", HEAD_DATE)
    assert _judge(rig, f"{DATA}/demo.jsonl").status == G.NOT_ESTABLISHED


def test_a_malformed_pass_table_fails_at_head(rig) -> None:
    rig.base(STALE_BOTH)
    rig.write(G.PASS_TABLE, json.dumps({"exp09_verdict": {"rows": "T3-9", "targets": {}}}))
    rig.head(STALE_BOTH)
    assert any("entry 'exp09_verdict' is malformed" in f for f in rig.run()[0])


def test_changed_sees_both_names_of_a_rename(rig) -> None:
    rig.base(STALE_BOTH)
    _git(rig.root, "mv", f"{DATA}/legacy_old.jsonl", f"{DATA}/renamed.jsonl")
    rig.commit("rename", HEAD_DATE)
    assert {f"{DATA}/legacy_old.jsonl", f"{DATA}/renamed.jsonl"} <= G.Repo(rig.root).changed(rig.base_sha)


def _assert_stdlib_only(text: str) -> None:
    import ast

    tree = ast.parse(text)
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    in_main = {id(n) for n in ast.walk(main)} if main else set()
    for node in ast.walk(tree):
        if id(node) in in_main:
            continue
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for name in names:
            top = name.split(".")[0]
            assert top == "__future__" or top in sys.stdlib_module_names, name


def test_the_o19_judge_imports_only_the_standard_library() -> None:
    """The gate executes the BOUND ``o19_verdict.judge`` (#1050): outside the CLI's ``main`` it imports nothing but
    the standard library, so re-judging cannot run repo code beyond the bound file (N3). Statically, and by loading
    the bytes through the gate's own loader: every module the load adds is standard library, and sys.path is kept."""
    source = (REPO / R.O19_JUDGE).read_bytes()
    _assert_stdlib_only(source.decode())
    before_mods, before_path = set(sys.modules), list(sys.path)
    mod = R.load_o19_judge(source)
    assert not isinstance(mod, str), mod
    assert sys.path == before_path
    added = {m.split(".")[0] for m in set(sys.modules) - before_mods} - {"_o19_bound"}
    assert added <= set(sys.stdlib_module_names), added


class _WorkingTreeJudge(R.Repo):
    """The real repository, with HEAD's ``o19_verdict.py`` read from the working tree (the edit under test)."""

    def blob(self, ref: str, path: str) -> bytes | None:
        if ref == "HEAD" and path == R.O19_JUDGE:
            return (self.root / path).read_bytes()
        return super().blob(ref, path)


def test_half_b_on_the_real_repo_every_o19_verdict_rejudges_the_same() -> None:
    """#1050 half B on the REAL evidence: the judge in this tree (Exp 63's key added) re-judges every O19 verdict the
    repository holds exactly as it was written. Exp 63's behaviour is scoped to its own campaign key."""
    repo = _WorkingTreeJudge(REPO)
    verdicts = [p for p in (REPO / DATA).glob("*/verdict.json") if '"kind": "exp' in p.read_text()]
    if repo.kind("HEAD", f"{DATA}/rerun_exp10_o19c2/verdict.json") != "blob":
        pytest.skip("this clone's HEAD holds no O19 verdict")
    assert verdicts
    ctx = R.Ctx(repo=repo, base="HEAD", ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    assert R.o19_judge_edit_problems(ctx) == []


@pytest.mark.parametrize("pin", ["file", "other_bytes"])
def test_a_settled_pinned_clause_excepts_a_failing_record(rig, pin) -> None:
    """BASE: T1-13 MAINTAINED on a mock rows file, with a clause on main for that transition. HEAD edits the claim:
    the row is judged, and only a clause pinned to the cited bytes turns the refusal into EXCEPTED."""
    rig.base_sha = rig.commit("main before the run", BASE_DATE)
    path = f"{DATA}/r.jsonl"
    rig.write(path, json.dumps(_row(rig, mock=True)) + "\n")
    digest = hashlib.sha256((rig.root / path).read_bytes()).hexdigest() if pin == "file" else "0" * 64
    rig.write(G.EXCEPTIONS, json.dumps([{
        "id": "x1", "kind": "ledger", "row": "T1-13", "from": "STALE", "to": "MAINTAINED", "to_date": "2026-09-30",
        "path": path, "sha256": digest, "owner": "owner", "reason": "r", "date": "2026-09-30",
    }]))  # fmt: skip
    cite = f"**Evidence:** `{path}`."
    text = ledger(
        [t1("T1-13", f"**Status: MAINTAINED 2026-09-30**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    )
    rig.base(text)
    rig.head(text.replace("claim T1-13", "claim T1-13 widened"))
    failures, notes = rig.run()
    if pin == "file":
        assert failures == [] and any("EXCEPTED" in n for n in notes), (failures, notes)
    else:
        assert any("a line is mock" in f for f in failures), failures
        assert any("does not pin the cited bytes" in n for n in notes), notes


def test_a_clause_naming_a_session_directory_never_pins_and_never_crashes(rig) -> None:
    rig.base_sha = rig.commit("main before the run", BASE_DATE)
    session = f"{DATA}/s"
    rig.write(f"{session}/report.json", json.dumps({**_sim_report(rig), "finish_reason": "planning_failed"}))
    rig.write(G.EXCEPTIONS, json.dumps([{
        "id": "x1", "kind": "ledger", "row": "T1-13", "from": "STALE", "to": "MAINTAINED", "to_date": "2026-09-30",
        "path": session, "sha256": hashlib.sha256(b"").hexdigest(), "owner": "o", "reason": "r", "date": "2026-09-30",
    }]))  # fmt: skip
    cite = f"**Evidence:** `{session}`."
    text = ledger(
        [t1("T1-13", f"**Status: MAINTAINED 2026-09-30**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    )
    rig.base(text)
    rig.head(text.replace("claim T1-13", "claim T1-13 widened"))
    failures, _ = rig.run()
    assert any("planning_failed" in f for f in failures), failures


def test_a_verdict_written_on_a_later_commit_than_its_runs_is_established(rig) -> None:
    ran_at = "2026-09-20T00:00:00+00:00"
    rig.write(LEDGER, STALE_BOTH)
    ran_on = rig.commit("the commit the runs ran on", ran_at)
    rig.base(STALE_BOTH.replace("claim T1-1", "claim T1-1 reworded"))  # main moves on 11 days
    row = _row(rig, ts=float(rig_epoch(ran_at) + 10), provenance={**_prov(rig), "executed_git_hash": ran_on})
    rig.write(f"{DATA}/r.jsonl", json.dumps(row) + "\n")
    data = (rig.root / DATA / "r.jsonl").read_bytes()
    verdict = {
        "record_kind": "verdict",
        "kind": "exp57_verdict",
        "verdict": "PASS",
        "mock": False,
        "data": f"{DATA}/r.jsonl",
        "data_sha256": hashlib.sha256(data).hexdigest(),
        "scope": {"all_rows": True},
        "provenance": _prov(rig),
    }  # fmt: skip  (written on the later base)
    rig.write(f"{DATA}/v.json", json.dumps(verdict))
    rig.commit("verdict", HEAD_DATE)
    j = _judge(rig, f"{DATA}/v.json")
    assert j.status == G.ESTABLISHED, j.reasons


@pytest.mark.parametrize("cause", ["unknown_kinds", "bad_gzip", "bad_shape", "judge_defect"])
def test_the_removal_ratchet_and_a_base_record_that_cannot_be_judged(rig, monkeypatch, cause) -> None:
    """A corrupt base record was never ESTABLISHED: dropping it is free. A judge-code error on main's record keeps
    the ratchet on (fail closed), with a NOTE saying why."""
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    _legacy_snapshot(rig)
    odd = {"bad_gzip": "odd.jsonl.gz", "bad_shape": "odd.json"}.get(cause, "odd.jsonl")
    body = {"bad_gzip": b"not gzip", "bad_shape": b'{"record_kind": ["verdict"]}'}.get(cause, b'{"x": 1}\n{"x": 2}\n')
    rig.write(f"{DATA}/{odd}", body)
    if cause == "judge_defect":
        monkeypatch.setattr(R, "json_lines", lambda data: {}["boom"])  # a KeyError inside the judges
    legacy = f"`{DATA}/legacy_old.jsonl`"
    both = f"**Evidence:** {legacy}, `{DATA}/{odd}`."
    rig.base(
        ledger([t1("T1-13", f"**Status: EARNED 2026-09-16**. {both}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    rig.head(
        ledger([t1("T1-13", f"**Status: EARNED 2026-09-16**. **Evidence:** {legacy}.")],
               [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )  # fmt: skip
    failures, notes = rig.run()
    if cause != "judge_defect":  # never established on main: dropping it is free
        assert failures == [], failures
    else:
        assert any("while a base record could not be judged" in f for f in failures), failures
        assert any("could not be judged" in n for n in notes), notes


def test_an_echoed_sim_cannot_predate_its_own_commit(rig) -> None:
    rig.base(STALE_BOTH)
    sim = {k: v for k, v in _sim_report(rig)["provenance"].items()}
    sim.update(finish_reason="max_turns", ts=1.0)
    row = _row(rig, provenance=_prov(rig, harness_family="spawning"), sims=[sim])  # the row's own ts is valid
    rig.write(f"{DATA}/spawn.jsonl", json.dumps(row) + "\n")
    rig.commit("rows", HEAD_DATE)
    j = _judge(rig, f"{DATA}/spawn.jsonl")
    assert any("row 1 sim 0: ran at ts 1" in r for r in j.reasons), j.reasons


def test_a_sim_report_cannot_predate_its_commit(rig) -> None:
    rig.base(STALE_BOTH)
    rig.write(f"{DATA}/s/report.json", json.dumps({**_sim_report(rig), "ts": 1.0}))
    rig.commit("report", HEAD_DATE)
    j = _judge(rig, f"{DATA}/s")
    assert any("sim_report: ran at ts 1" in r for r in j.reasons), j.reasons


def test_an_event_group_cannot_predate_its_commit(rig) -> None:
    rig.base(STALE_BOTH)
    rig.write(f"{DATA}/ev.jsonl", "\n".join(_event_lines(rig, ts=1.0)) + "\n")
    rig.commit("log", HEAD_DATE)
    j = _judge(rig, f"{DATA}/ev.jsonl")
    assert any("group g1: ran at ts 1" in r for r in j.reasons), j.reasons


def test_entering_by_tests_from_another_token_is_noted(rig) -> None:
    rig.write("tests/unit/test_x.py", "def test_x():\n    pass\n")
    text = ledger([t1("T1-2", "**Status: PARTIAL 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    rig.head(text.replace("**Status: PARTIAL 2026-09-30**.", "**Status: RE-VALIDATED-BY-TESTS 2026-10-02**. "
                          "**Evidence:** `tests/unit/test_x.py`."))  # fmt: skip
    _, notes = rig.run()
    assert any("T1-2: enters RE-VALIDATED-BY-TESTS from PARTIAL" in n for n in notes), notes
    assert any("T1-2: RE-VALIDATED-BY-TESTS: named, not checked" in n for n in notes), notes


def test_exception_ids_are_unique_strings() -> None:
    entry = {**PREREG_CLAUSE, "id": "x"}
    assert any("unique string id" in p for p in G.exceptions_problems([], [entry, dict(entry)]))
    assert any("unique string id" in p for p in G.exceptions_problems([], [{**entry, "id": ["x"]}]))
    assert G.exceptions_problems([], [entry]) == []


def test_an_evidence_less_judged_row_cannot_change(rig) -> None:
    text = ledger([t1("T1-2", "**Status: PARTIAL 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    rig.head(text.replace("claim T1-2", "claim T1-2 widened"))
    failures, _ = rig.run()
    assert any("T1-2" in f and "cites no ESTABLISHED" in f for f in failures), failures


def test_a_same_date_move_into_by_tests_is_noted_without_a_trigger(rig) -> None:
    rig.write("tests/unit/test_x.py", "def test_x():\n    pass\n")
    cite = "**Evidence:** `tests/unit/test_x.py`."
    text = ledger([t1("T1-2", f"**Status: EARNED 2026-09-30**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    rig.head(text.replace("EARNED 2026-09-30", "RE-VALIDATED-BY-TESTS 2026-09-30"))
    _, notes = rig.run()
    assert any("T1-2: enters RE-VALIDATED-BY-TESTS from EARNED" in n for n in notes), notes


def test_a_new_by_tests_row_is_noted(rig) -> None:
    rig.write("tests/unit/test_x.py", "def test_x():\n    pass\n")
    rig.base(STALE_BOTH)
    row = t1("T1-20", "**Status: RE-VALIDATED-BY-TESTS 2026-10-02**. **Evidence:** `tests/unit/test_x.py`.")
    rig.head(ledger([t1("T1-1", "**Status: STALE 2026-09-30**."), row], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    _, notes = rig.run()
    assert any("T1-20: enters RE-VALIDATED-BY-TESTS as a new row" in n for n in notes), notes


def test_unhashable_record_and_clause_values_are_refused_not_raised(rig) -> None:
    """A verdict whose ``kind`` is a list, cited by a judged row, and a clause on main whose ``path`` is a list:
    plain refusals, never a traceback."""
    rig.base_sha = rig.commit("main before the run", BASE_DATE)
    rig.write(G.EXCEPTIONS, json.dumps([{
        "id": "x1", "kind": "ledger", "row": "T1-13", "from": "STALE", "to": "EARNED", "to_date": "2026-10-02",
        "path": [f"{DATA}/v.json"], "sha256": "0" * 64, "owner": "o", "reason": "r", "date": "2026-09-30",
    }]))  # fmt: skip
    rig.base(ledger([t1("T1-13", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    rig.write(f"{DATA}/rows.jsonl", json.dumps(_row(rig)) + "\n")
    data = (rig.root / DATA / "rows.jsonl").read_bytes()
    verdict = {"record_kind": "verdict", "kind": ["exp10_verdict"], "verdict": "PASS", "mock": False,
               "data": f"{DATA}/rows.jsonl", "data_sha256": hashlib.sha256(data).hexdigest(),
               "scope": {"all_rows": True}, "provenance": _prov(rig)}  # fmt: skip
    rig.write(f"{DATA}/v.json", json.dumps(verdict))
    cite = f"**Evidence:** `{DATA}/v.json`."
    rig.head(
        ledger([t1("T1-13", f"**Status: EARNED 2026-10-02**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    failures, _ = rig.run()
    assert any("T1-13: no NEW support" in f and "not in the merge-base pass table" in f for f in failures), failures


def test_a_verdict_over_an_event_log_with_a_list_run_id_is_a_plain_refusal(rig) -> None:
    rig.base(STALE_BOTH)
    lines = [json.loads(ln) for ln in _event_lines(rig)]
    lines[0]["log_run_id"] = ["g1"]
    rig.write(f"{DATA}/ev.jsonl", "".join(json.dumps(ln) + "\n" for ln in lines))
    data = (rig.root / DATA / "ev.jsonl").read_bytes()
    verdict = {"record_kind": "verdict", "kind": "exp57_verdict", "verdict": "PASS", "mock": False,
               "data": f"{DATA}/ev.jsonl", "data_sha256": hashlib.sha256(data).hexdigest(),
               "scope": {"all_rows": True}, "provenance": _prov(rig)}  # fmt: skip
    rig.write(f"{DATA}/v.json", json.dumps(verdict))
    rig.commit("verdict", HEAD_DATE)
    j = _judge(rig, f"{DATA}/v.json")
    assert j.status == G.NOT_ESTABLISHED and not R.unjudged(j), j.reasons


# ── M1b PR 5b-2: complete-run rules ──────────────────────────────────────────────────────────────────────

REAL_TABLE = json.loads((REPO / G.PASS_TABLE).read_text())


def _verdict_over(rig: Rig, name: str, lines: list[dict], kind: str, scope: dict, **extra) -> str:
    rig.write(f"{DATA}/{name}", "".join(json.dumps(ln) + "\n" for ln in lines))
    data = (rig.root / DATA / name).read_bytes()
    verdict = {"record_kind": "verdict", "kind": kind, "verdict": "EARNED", "mock": False, "data": f"{DATA}/{name}",
               "data_sha256": hashlib.sha256(data).hexdigest(), "scope": scope, "provenance": _prov(rig),
               **extra}  # fmt: skip
    rig.write(f"{DATA}/v_{name}.json", json.dumps(verdict))
    rig.commit(f"verdict over {name}", HEAD_DATE)
    return f"{DATA}/v_{name}.json"


def _complete(rig: Rig, path: str) -> R.Judgement:
    return _judge(rig, path, table=REAL_TABLE)


def _assert_refused(j: R.Judgement, why: str) -> None:
    assert j.status == G.NOT_ESTABLISHED and any(why in r for r in j.reasons), j.reasons


# Exp 60: one complete run per arm in the FILE, and the scope is exactly those runs.


def _run60(rig: Rig, rid: str, arm: str, seeds=range(11, 16), refused=()) -> list[dict]:
    return [_row(rig, run_id=rid, arm=arm, seed=s, refusal="r" if s in refused else None) for s in seeds]


def test_exp60_one_complete_run_per_arm_is_established(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    assert (
        _complete(rig, _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"run_ids": ["A", "B"]})).status
        == G.ESTABLISHED
    )
    assert (
        _complete(rig, _verdict_over(rig, "e60b.jsonl", lines, "exp60_verdict", {"all_rows": True})).status
        == G.ESTABLISHED
    )


def test_exp60_a_second_complete_run_of_an_arm_cannot_be_left_out(rig) -> None:
    """Re-run the fear arm into the same file after a refusal, then scope the clean run: refused (the committed
    Exp 60 data has exactly this shape)."""
    rig.base(STALE_BOTH)
    lines = _run60(rig, "OLD", "fear", refused=(13,)) + _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    _assert_refused(_complete(rig, _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"run_ids": ["A", "B"]})),
                    "2 complete runs of arm fear")  # fmt: skip


def test_exp60_a_run_killed_mid_arm_is_excludable_but_not_scopable(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _run60(rig, "K", "fear", seeds=(11, 12)) + _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    assert (
        _complete(rig, _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"run_ids": ["A", "B"]})).status
        == G.ESTABLISHED
    )
    _assert_refused(_complete(rig, _verdict_over(rig, "e60b.jsonl", lines, "exp60_verdict", {"all_rows": True})),
                    "not exactly the file's complete runs")  # fmt: skip


@pytest.mark.parametrize(("bad", "why"), [(16, "outside the frozen sets"), (True, "outside the frozen sets")])
def test_exp60_a_seed_off_the_frozen_list_is_refused(rig, bad, why) -> None:
    rig.base(STALE_BOTH)
    lines = _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    lines[0]["seed"] = bad
    _assert_refused(_complete(rig, _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"all_rows": True})), why)


def test_exp60_a_repeated_scope_run_id_is_refused(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    _assert_refused(_complete(rig, _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"run_ids": ["A", "B", "B"]})),
                    "repeats a run_id")  # fmt: skip


# Exp 61 / 62: one campaign per file, the keyed rows equal the frozen sets.


def _campaign61(rig: Rig, campaign="c1") -> list[dict]:
    sets = REAL_TABLE["exp61_verdict"]["complete"]["sets"]
    rows = [_row(rig, kind="receiver", campaign_id=campaign, arm=a, pair_seed=s, refusal=None)
            for a, seeds in sets.items() for s in seeds]  # fmt: skip
    return rows + [_row(rig, kind="anti_vacuity", campaign_id=campaign, arm="transferred", pair_seed=200, refusal=None)]


def _v61(rig, lines, name="e61.jsonl", scope=None, campaign="c1"):
    return _complete(rig, _verdict_over(rig, name, lines, "exp61_verdict", scope or {"campaign_id": "c1"},
                                        campaign_id=campaign))  # fmt: skip


def test_exp61_a_whole_campaign_is_established(rig) -> None:
    rig.base(STALE_BOTH)
    assert _v61(rig, _campaign61(rig)).status == G.ESTABLISHED
    assert _v61(rig, _campaign61(rig), name="e61b.jsonl", scope={"all_rows": True}).status == G.ESTABLISHED


def test_exp61_a_refusal_superseded_on_resume_is_established(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _campaign61(rig)
    lines.insert(0, {**lines[0], "refusal": "bridge stale"})
    assert _v61(rig, lines).status == G.ESTABLISHED


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        (lambda ls: ls.pop(0), "frozen key(s) missing"),
        (lambda ls: ls.append({**ls[0], "pair_seed": 224}), "outside the frozen sets"),
        (lambda ls: ls.append({**ls[0]}), "two clean rows"),
        (lambda ls: ls.append({**ls[-1], "campaign_id": "c2"}), "2 campaigns"),
        (lambda ls: ls.append({**ls[-1], "kind": "mystery"}), "is not one of"),
        (lambda ls: ls.pop(), "no ['anti_vacuity'] row"),
    ],
)
def test_exp61_campaign_structure_refusals(rig, edit, why) -> None:
    rig.base(STALE_BOTH)
    lines = _campaign61(rig)
    edit(lines)
    _assert_refused(_v61(rig, lines), why)


def test_exp61_the_verdict_must_name_the_files_campaign(rig) -> None:
    rig.base(STALE_BOTH)
    _assert_refused(_v61(rig, _campaign61(rig), scope={"all_rows": True}, campaign="other"), "not the file's campaign")


def test_exp62_a_campaign_needs_its_replay_and_apparatus_rows(rig) -> None:
    rig.base(STALE_BOTH)
    sets = REAL_TABLE["exp62_verdict"]["complete"]["sets"]
    rows = [_row(rig, kind="row", campaign_id="c1", arm=a, seed=s, refusal=None) for a, ss in sets.items() for s in ss]
    extra = [_row(rig, kind=k, campaign_id="c1", arm="cross", seed=600, refusal=None) for k in ("replay", "apparatus")]
    ok = _verdict_over(rig, "e62.jsonl", rows + extra, "exp62_verdict", {"campaign_id": "c1"}, campaign_id="c1")
    assert _complete(rig, ok).status == G.ESTABLISHED
    bad = _verdict_over(rig, "e62b.jsonl", rows + extra[1:], "exp62_verdict", {"campaign_id": "c1"}, campaign_id="c1")
    _assert_refused(_complete(rig, bad), "no ['replay'] row")


# B1 (docs/plans/archive/baseline_floors_b1_evidence.md §2): the campaign rule plus the rerun discipline and run structure.

B1_SETS = REAL_TABLE["b1_verdict"]["complete"]["sets"]


def _b1_header(rig: Rig, kind: str, **kw) -> dict:
    return {"record_kind": "harness_header", "mock": False, "ts": 2e9, "provenance": _prov(rig), "kind": kind,
            "campaign_id": "c1", **kw}  # fmt: skip


def _b1_attempt(rig: Rig, arm: str, seed: int, attempt: int = 1, refusal=None, cause=None) -> list[dict]:
    # The start header comes from the HARNESS's own writer (the PR-C review's blocker: a hand-built synthetic header
    # carried provenance the real one lacked, so no real campaign could be established and no test saw it).
    sys.path.insert(0, str(REPO / "scripts"))
    from _provenance import stamp_harness_header
    from survival_world.b1_floor_run import attempt_start_record

    start = stamp_harness_header(
        attempt_start_record("c1", f"r-{arm}", arm, seed, attempt, provenance=_prov(rig)), mock=False
    )
    row = _row(rig, kind="row", campaign_id="c1", run_id=f"r-{arm}", arm=arm, seed=seed, attempt=attempt,
               refusal=refusal, refusal_cause=cause, status="failed" if refusal else "ok")  # fmt: skip
    return [start, row]


def _b1_campaign(rig: Rig) -> list[dict]:
    lines = [_b1_header(rig, "session", run_ids={a: f"r-{a}" for a in B1_SETS}, diagnostic=False)]
    for arm, seeds in B1_SETS.items():
        for seed in seeds:
            lines += _b1_attempt(rig, arm, seed)
    return lines


def _v_b1(rig: Rig, lines: list[dict], name: str = "b1.jsonl") -> R.Judgement:
    return _complete(rig, _verdict_over(rig, name, lines, "b1_verdict", {"all_rows": True}))


def test_b1_a_complete_campaign_is_established(rig) -> None:
    rig.base(STALE_BOTH)
    assert _v_b1(rig, _b1_campaign(rig)).status == G.ESTABLISHED


def test_b1_an_instrument_rerun_is_established(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _b1_campaign(rig)
    i = next(n for n, r in enumerate(lines) if r.get("kind") == "row" and (r["arm"], r["seed"]) == ("random", 11))
    lines[i] = {**lines[i], "refusal": "rig", "refusal_cause": "instrument", "status": "failed"}
    lines += _b1_attempt(rig, "random", 11, attempt=2)
    assert _v_b1(rig, lines).status == G.ESTABLISHED


def _b1_edit_row(lines, arm, seed, **kw):
    i = next(n for n, r in enumerate(lines) if r.get("kind") == "row" and (r["arm"], r["seed"]) == (arm, seed))
    lines[i] = {**lines[i], **kw}


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        # item 1: kinds tied to record kinds; exactly one session
        (lambda rig, ls: ls.append({**ls[0]}), "2 session headers"),
        (lambda rig, ls: ls.__setitem__(2, {**ls[2], "record_kind": "harness_header", "status": None}), "is stamped"),
        # item 2: the header is coherent with the rows
        (lambda rig, ls: ls.__setitem__(0, {**ls[0], "diagnostic": True}), "diagnostic campaign"),
        (lambda rig, ls: _b1_edit_row(ls, "fear", 11, run_id="other"), "run_id is not the session header's"),
        # item 3: well-formed fields
        (lambda rig, ls: _b1_edit_row(ls, "fear", 11, attempt=True), "malformed"),
        (lambda rig, ls: _b1_edit_row(ls, "fear", 11, refusal_cause="instrument"), "malformed"),
        (
            lambda rig, ls: _b1_edit_row(ls, "fear", 11, refusal_cause="weather", refusal="x", status="failed"),
            "malformed",
        ),
        # items 4-5: attempt numbering and the rerun rule
        (
            lambda rig, ls: ls.extend(_b1_attempt(rig, "fear", 11, attempt=3, refusal="r", cause="instrument")),
            "attempts are not 1..n",
        ),
        (
            lambda rig, ls: (
                _b1_edit_row(ls, "fear", 11, refusal="b", refusal_cause="behavioural", status="failed"),
                ls.extend(_b1_attempt(rig, "fear", 11, attempt=2)),
            ),
            "rerun after",
        ),
        (
            lambda rig, ls: (
                _b1_edit_row(ls, "fear", 11, refusal="u", refusal_cause="unrecorded", status="failed"),
                ls.extend(_b1_attempt(rig, "fear", 11, attempt=2)),
            ),
            "rerun after",
        ),
        # item 6: every start has exactly one row and every row its start
        (lambda rig, ls: ls.pop(1), "every attempt_start needs exactly one row"),
        (
            lambda rig, ls: ls.append(
                _b1_header(rig, "attempt_start", arm="fear", seed=11, attempt=2, run_id="r-fear")
            ),
            "every attempt_start needs exactly one row",
        ),
        # the base campaign rule still applies
        (lambda rig, ls: ls.pop(2), "frozen key(s) missing"),
        (lambda rig, ls: ls.__setitem__(1, {**ls[1], "run_id": "other"}), "attempt_start's run_id"),
        (lambda rig, ls: ls.__setitem__(1, {**ls[1], "seed": "11"}), "every attempt_start needs exactly one row"),
    ],
)
def test_b1_campaign_structure_refusals(rig, edit, why) -> None:
    rig.base(STALE_BOTH)
    lines = _b1_campaign(rig)
    edit(rig, lines)
    _assert_refused(_v_b1(rig, lines), why)


# Exp 53: one gate-I phase-1 run and one complete primary run per file, pinned and alone in ok log groups.

MANIFEST53 = REAL_TABLE["exp53_verdict"]["complete"]["manifest"]
AGENTS53 = [  # (label, arm, seed, exploratory, nac, ec)
    ("taught_seed42", "taught", 42, False, "n1", "e1"),
    ("no_feed_seed42", "no_feed", 42, False, "n2", "e2"),
    ("taught_seed48", "taught", 48, True, "n3", "e3"),
]


def _manifest53(rig: Rig) -> None:
    agents = [{"label": lb, "arm": a, "seed": s, "exploratory": x, "nac_sha256": n, "ec_sha256": e}
              for lb, a, s, x, n, e in AGENTS53]  # fmt: skip
    rig.write(MANIFEST53, json.dumps({"experiment": "53_cross_context_readout", "agents": agents}))


def _group53(rig: Rig, rid: str, phase: int, ts: float, *, start=None, gate_i="PASS", terminal="ok",
             status="complete", relabel=None, dry_run=False) -> list[dict]:  # fmt: skip
    from _provenance import provenance_digest

    block, gid = _prov(rig), f"g-{rid}"
    d = provenance_digest(block)

    def ev(event, **kw):
        return {"record_kind": "harness_event", "log_run_id": gid, "mock": False, "provenance": block,
                "provenance_sha256": d, "ts": ts, "run_id": rid, "phase": phase, "dry_run": dry_run, "event": event,
                **kw}  # fmt: skip

    lines = [ev("start", **{**REAL_TABLE["exp53_verdict"]["complete"]["start"], **(start or {})})]
    cond = {} if phase == 1 else {"condition": "primary"}
    for lb, a, s, x, n, e in AGENTS53:
        arm = relabel if relabel and lb == "taught_seed42" else a
        lines.append(
            ev("agent_load", agent=lb, arm=arm, seed=s, exploratory_agent=x, nac_sha256=n, ec_sha256=e, **cond)
        )
        lines.append(ev("probe" if phase == 1 else "trial", agent=lb, arm=arm, exploratory_agent=x, **cond))
    if phase == 1:
        lines.append(ev("gate_I", verdict=gate_i))
    lines.append(ev("run_end", status=status))
    term = {"record_kind": "harness_run_end", "log_run_id": gid, "status": terminal, "mock": False, "provenance": block,
            "provenance_sha256": d, "end_code_tree_sha256": "a" * 64, "ts": ts + 1}  # fmt: skip
    return lines + [term]


def _v53(rig, lines, runs_used=None, name="e53.jsonl"):
    used = runs_used or {"phase1": "P1", "primary": "P2", "secondary": None}
    scope = {"run_ids": sorted(v for v in used.values() if v)}
    return _complete(rig, _verdict_over(rig, name, lines, "exp53_verdict", scope, gate="T", verdict="PASS",
                                        scoped_lines_stamped=True, runs_used=used))  # fmt: skip


def _base53(rig: Rig) -> None:
    _manifest53(rig)
    rig.base(STALE_BOTH)


def test_exp53_a_pinned_pair_of_runs_is_established(rig) -> None:
    _base53(rig)
    j = _v53(rig, _group53(rig, "P1", 1, 2e9) + _group53(rig, "P2", 2, 2e9 + 100))
    assert j.status == G.ESTABLISHED, j.reasons


@pytest.mark.parametrize(
    ("extra", "why"),
    [
        ("second_primary", "2 complete primary run(s)"),
        ("debug", "debug (--only) run"),
        ("phase1_fail_then_pass", "2 gate-I phase-1 run(s)"),
    ],
)
def test_exp53_the_file_cannot_hide_another_attempt(rig, extra, why) -> None:
    _base53(rig)
    lines = _group53(rig, "P1", 1, 2e9) + _group53(rig, "P2", 2, 2e9 + 100)
    if extra == "second_primary":
        lines += _group53(rig, "P3", 2, 2e9 + 200)
    elif extra == "debug":
        lines += _group53(rig, "D", 2, 2e9 + 200, start={"only": ["taught_seed42"]})
    else:
        lines = _group53(rig, "F", 1, 2e9 - 100, gate_i="FAIL", status="stopped") + lines
    _assert_refused(_v53(rig, lines), why)


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        ({"start": {"deltas": {"turn_left": 0.55, "turn_right": -0.55}}}, "start.deltas"),
        ({"relabel": "no_feed"}, "unlike its merge-base manifest entry"),
        ({"terminal": "failed"}, "exactly one log group that ended ok"),
        ({"dry_run": True}, "dry-run line"),
    ],
)
def test_exp53_each_scoped_run_is_pinned(rig, kw, why) -> None:
    _base53(rig)
    _assert_refused(_v53(rig, _group53(rig, "P1", 1, 2e9) + _group53(rig, "P2", 2, 2e9 + 100, **kw)), why)


def test_exp53_runs_used_must_name_the_files_runs(rig) -> None:
    _base53(rig)
    lines = _group53(rig, "P1", 1, 2e9) + _group53(rig, "P2", 2, 2e9 + 100)
    _assert_refused(_v53(rig, lines, runs_used={"phase1": "P1", "primary": "P1", "secondary": None}),
                    "does not name the file's phase-1 and primary runs")  # fmt: skip


def test_a_ruled_kind_without_its_complete_block_is_refused(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    path = _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"all_rows": True})
    table = {**REAL_TABLE, "exp60_verdict": {k: v for k, v in REAL_TABLE["exp60_verdict"].items() if k != "complete"}}
    _assert_refused(_judge(rig, path, table=table), "carries no `seeds_per_run_arm` rule")


# The table: shape, and pinned to each harness's FROZEN.


@pytest.mark.parametrize(
    ("kind", "complete", "why"),
    [
        ("exp60_verdict", None, "needs a `complete` block"),
        ("exp57_verdict", {"rule": "seeds_per_run_arm", "sets": {"a": [1]}}, "no complete-run rule exists"),
        ("exp60_verdict", {"rule": "seeds_per_run_arm", "sets": {"fear": [True]}}, "distinct integers"),
        ("exp60_verdict", {"rule": "seeds_per_run_arm", "sets": {"fear": [1, 1]}}, "distinct integers"),
        ("exp53_verdict", {"rule": "exp53_runs", "start": {}, "manifest": "/etc/x"}, "under the data root"),
    ],
)
def test_the_pass_table_complete_block_shape(kind, complete, why) -> None:
    entry = {"rows": ["T1-1"], "targets": {"EARNED": ["EARNED"]}, "scopes": [None]}
    if complete is not None:
        entry["complete"] = complete
    assert any(why in p for p in G.pass_table_problems({kind: entry}, "HEAD")), G.pass_table_problems(
        {kind: entry}, "HEAD"
    )


def test_the_real_pass_table_is_well_formed_and_pinned_to_each_harness() -> None:
    sys.path.insert(0, str(REPO / "scripts" / "survival_world"))
    from survival_world import exp60_run, exp61_run, exp62_run

    assert G.pass_table_problems(REAL_TABLE, "HEAD") == []
    assert set(R.COMPLETE_RULES) <= set(REAL_TABLE)
    sets = {k: REAL_TABLE[k]["complete"].get("sets") for k in R.COMPLETE_RULES}
    assert sets["exp60_verdict"] == {
        "fear": list(exp60_run.FROZEN["seeds"]),
        "ablated": list(exp60_run.FROZEN["seeds"]),
    }
    f61 = exp61_run.FROZEN
    want61: dict[str, list[int]] = {a: [] for a in f61["arms"]}
    for idx, seed in enumerate(f61["pair_seeds"]):
        arms, _ = exp61_run.pair_plan(idx, seed, n_full=f61["arms"]["transferred"], offset=f61["dangling_donor_offset"])
        for a in arms:
            want61[a].append(seed)
    assert sets["exp61_verdict"] == want61 and all(len(v) == f61["arms"][a] for a, v in want61.items())
    assert sets["exp62_verdict"] == {a: list(v) for a, v in exp62_run.FROZEN["seeds"].items()}
    from survival_world import b1_floor_run

    assert sets["b1_verdict"] == {a: list(b1_floor_run.SEEDS) for a in b1_floor_run.ARMS}
    assert R.B1_MAX_ATTEMPTS == b1_floor_run.FROZEN["max_attempts"]
    assert R.B1_REFUSAL_CAUSES == b1_floor_run.REFUSAL_CAUSES
    assert REAL_TABLE["b1_verdict"]["targets"] == {"PARTIAL": ["FLOOR_MATCHED_Q", "FLOOR_MATCHED_CHANCE"]}
    assert REAL_TABLE["b1_verdict"]["scopes"] == ["narrow"]
    pins = REAL_TABLE["exp53_verdict"]["complete"]
    manifest = json.loads((REPO / pins["manifest"]).read_text())
    assert pins["start"]["experiment"] == manifest["experiment"]
    assert pins["start"]["body_ref"] == manifest["frozen"]["body_ref"]
    assert pins["start"]["deltas"] == {
        "turn_left": 0.3,
        "turn_right": -0.3,
    }  # 53b's declared change (T1-10 rests on it)


# Prereg exceptions: fields and pins.


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        (lambda c: c.pop("sha256"), "exactly one pin"),
        (lambda c: c.update(tree="t"), "exactly one pin"),
        (lambda c: c.update(path="docs/experiments/data/a/b.jsonl"), "top-level data entry"),
        (lambda c: c.pop("owner"), "lacks a required field"),
        (lambda c: c.update(extra=1), "unknown fields"),
    ],
)
def test_prereg_exception_clause_shape(edit, why) -> None:
    clause = dict(PREREG_CLAUSE)
    edit(clause)
    assert any(why in p for p in G.exceptions_problems([], [clause])), G.exceptions_problems([], [clause])


def test_prereg_exception_pin_form_must_match_the_entry(rig) -> None:
    rig.base(STALE_BOTH)
    tree_pin = {**{k: v for k, v in PREREG_CLAUSE.items() if k != "sha256"}, "tree": "t"}
    assert any("pins a tree" in p for p in G.exceptions_problems([], [tree_pin], G.Repo(rig.root)))
    assert G.exceptions_problems([], [PREREG_CLAUSE], G.Repo(rig.root)) == []


@pytest.mark.parametrize("status", ["NON_GATED", "NOT_GOVERNED", "FAIL", "SOMETHING_NEW", None])
def test_the_prereg_status_is_an_allow_list(rig, status) -> None:
    rig.base(STALE_BOTH)
    rig.write(f"{DATA}/r.jsonl", json.dumps(_row(rig)) + "\n")
    rig.commit("rows", HEAD_DATE)
    prereg = {} if status is None else {f"{DATA}/r.jsonl": status}
    assert _judge(rig, f"{DATA}/r.jsonl", prereg=prereg).status == G.NOT_ESTABLISHED
    assert _judge(rig, f"{DATA}/r.jsonl", prereg={f"{DATA}/r.jsonl": "EXCEPTED"}).status == G.ESTABLISHED


def test_an_exp60_verdict_moves_its_row_end_to_end(rig) -> None:
    """Through gate(): the merge-base table reaches the record judges, so a complete Exp 60 verdict supports T1-13."""
    text = ledger([t1("T1-13", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    lines = _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    path = _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"run_ids": ["A", "B"]})
    rig.head(
        text.replace("**Status: STALE 2026-09-30**.", f"**Status: MAINTAINED 2026-10-02**. **Evidence:** `{path}`.", 1)
    )
    failures, _ = rig.run()
    assert failures == [], failures


def test_exp53_a_gate_c_phase1_run_is_not_a_gate_i_attempt(rig) -> None:
    """A `--gate C` phase-1 run writes an `informative: true` gate_I event: it is not a gate-I attempt, so it does
    not count against the one-phase-1-run rule (it stays unscoped)."""
    _base53(rig)
    gate_c = _group53(rig, "C", 1, 2e9 - 100, start={"gate": "C"})
    for ln in gate_c:
        if ln.get("event") == "gate_I":
            ln["informative"] = True
    j = _v53(rig, gate_c + _group53(rig, "P1", 1, 2e9) + _group53(rig, "P2", 2, 2e9 + 100))
    assert j.status == G.ESTABLISHED, j.reasons


def test_a_complete_block_with_another_kinds_rule_is_refused(rig) -> None:
    rig.base(STALE_BOTH)
    lines = _run60(rig, "A", "fear") + _run60(rig, "B", "ablated")
    path = _verdict_over(rig, "e60.jsonl", lines, "exp60_verdict", {"all_rows": True})
    wrong = {**REAL_TABLE["exp60_verdict"], "complete": {"rule": "campaign_seeds", "sets": {"fear": [11]}}}
    _assert_refused(
        _judge(rig, path, table={**REAL_TABLE, "exp60_verdict": wrong}), "carries no `seeds_per_run_arm` rule"
    )


# ── 5b-2 review folds ─────────────────────────────────────────────────────────────────────────────────────


def test_exp61_a_default_verdict_names_no_campaign_over_all_rows(rig) -> None:
    """`verdict` with no --campaign-id writes campaign_id null over all_rows: the file's single campaign is proven."""
    rig.base(STALE_BOTH)
    assert _v61(rig, _campaign61(rig), scope={"all_rows": True}, campaign=None).status == G.ESTABLISHED
    _assert_refused(_v61(rig, _campaign61(rig), name="e61b.jsonl", campaign=None), "not the file's campaign")


def _with_invalid(lines: list[dict], agent: str) -> list[dict]:
    """Insert an invalid placement as the harness logs it: no arm, no exploratory flag."""
    probe = next(ln for ln in lines if ln.get("event") in ("probe", "trial"))
    bad = {k: v for k, v in probe.items() if k not in ("arm", "exploratory_agent")}
    bad.update(agent=agent, invalid=True)
    return lines[:-2] + [bad] + lines[-2:]


def test_exp53_an_invalid_placement_without_arm_is_fine_for_a_loaded_agent(rig) -> None:
    _base53(rig)
    p1 = _with_invalid(_group53(rig, "P1", 1, 2e9), "taught_seed42")
    assert _v53(rig, p1 + _group53(rig, "P2", 2, 2e9 + 100)).status == G.ESTABLISHED
    p1 = _with_invalid(_group53(rig, "P1", 1, 2e9), "stranger_seed99")
    _assert_refused(_v53(rig, p1 + _group53(rig, "P2", 2, 2e9 + 100), name="e53b.jsonl"), "unlike its load")


def test_exp53_a_scoped_run_must_load_agents(rig) -> None:
    _base53(rig)
    p1 = [ln for ln in _group53(rig, "P1", 1, 2e9) if ln.get("event") not in ("agent_load", "probe")]
    _assert_refused(_v53(rig, p1 + _group53(rig, "P2", 2, 2e9 + 100)), "loads no agent")


def test_exp53_the_manifest_must_be_at_the_merge_base(rig) -> None:
    rig.base(STALE_BOTH)  # no manifest on main
    _manifest53(rig)
    _assert_refused(_v53(rig, _group53(rig, "P1", 1, 2e9) + _group53(rig, "P2", 2, 2e9 + 100)), "not at the merge-base")


def test_exp53_runs_used_secondary_must_be_a_complete_secondary_run(rig) -> None:
    _base53(rig)
    lines = _group53(rig, "P1", 1, 2e9) + _group53(rig, "P2", 2, 2e9 + 100)
    _assert_refused(_v53(rig, lines, runs_used={"phase1": "P1", "primary": "P2", "secondary": "P1"}),
                    "runs_used.secondary is not a complete phase-2 run")  # fmt: skip


def test_a_ruled_kind_may_lack_its_block_at_the_merge_base_only() -> None:
    entry = {"rows": ["T1-11"], "targets": {"RE-VALIDATED": ["PASS"]}}
    assert G.pass_table_problems({"exp60_verdict": entry}, "the merge-base", at_base=True) == []
    assert G.pass_table_problems({"exp60_verdict": entry}, "HEAD") != []
    stray = {**entry, "complete": {"rule": "seeds_per_run_arm", "sets": {"a": [1]}}}
    assert G.pass_table_problems({"exp57_verdict": stray}, "the merge-base", at_base=True) != []  # a dropped rule


def test_an_inherited_prereg_clause_whose_entry_changed_shape_never_blocks(rig) -> None:
    rig.base(STALE_BOTH)
    tree_pin = {**{k: v for k, v in PREREG_CLAUSE.items() if k != "sha256"}, "tree": "t"}
    assert G.exceptions_problems([tree_pin], [tree_pin], G.Repo(rig.root)) == []  # on main already: inert, not fatal
    assert G.exceptions_problems([], [tree_pin], G.Repo(rig.root)) != []  # new: refused


def test_the_exp53_pins_match_the_harness_constants(monkeypatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_e53", REPO / "scripts/orient_backbone/exp53_cross_context_readout.py"
    )
    monkeypatch.syspath_prepend(str(REPO / "scripts/orient_backbone"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    start = REAL_TABLE["exp53_verdict"]["complete"]["start"]
    assert start["targets"] == list(mod.TARGETS) and start["exploratory_targets"] == list(mod.EXPLORATORY_TARGETS)


# ── campaigns: a verdict is bound to its campaign, and a successor to its pinned closure ─────────────────


@pytest.mark.parametrize(
    "edit, expected",
    [
        (lambda r: r.update(experiment="zz"), "not in the judge's campaign table"),
        (lambda r: r.update(experiment="10c2"), "is not of kind"),
        (lambda r: r["apparatus"]["markers"][0].update(ref="refs/tags/o19/10/attempt-1-x"), "is not campaign 09's"),
        (
            lambda r: r["apparatus"].update(
                markers=[
                    {
                        "run_id": f"{k:032x}",
                        "k": k,
                        "ref": f"refs/tags/o19/09/attempt-{k}-{k:032x}",
                        "peeled": r["apparatus"]["markers"][0]["peeled"],
                    }
                    for k in range(1, 5)
                ]  # fmt: skip
            ),
            "more than 3 attempts",
        ),
    ],
)
def test_an_o19_verdict_is_bound_to_its_campaign(rig, monkeypatch, edit, expected) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=edit)
    failures, _ = rig.run()
    assert any(expected in f for f in failures), failures


def _t11_from_campaign_2(rig: Rig, monkeypatch, *, closure: bool = True, succession: bool = True) -> list[str]:
    """BASE: T1-1 STALE (+ campaign 1's closure on main). HEAD: a campaign-2 Exp 10 verdict moves T1-1 to MAINTAINED."""
    import o19_verdict as v

    sup = v.PROTOCOL["10c2"]["supersedes"]
    if closure:
        rig.write(sup["verdict"], (REPO / sup["verdict"]).read_bytes())
    rig.prereg[f"{DATA}/rerun_exp10_o19c2"] = "PASS"
    rig.base(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    record = o19_attempt(rig, "10c2", rig.base_sha, monkeypatch=monkeypatch)
    if succession:
        record["apparatus"]["succession"] = {**sup, "closure_landed": 1.0, "prereg_landed": 1.0}
    (rig.root / DATA / "rerun_exp10_o19c2" / "verdict.json").write_text(json.dumps(record, indent=1))
    cite = f"**Evidence:** `{DATA}/rerun_exp10_o19c2/verdict.json`."
    rig.head(
        ledger(
            [t1("T1-1", f"**Status: MAINTAINED 2026-10-02**. {cite}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]
        )
    )
    failures, _ = rig.run()
    return failures


def test_a_campaign_2_pass_never_supports_maintained(rig, monkeypatch) -> None:
    """#1059 (owner decision 2026-10-02): a successor campaign's verdict supports REPRODUCED, never MAINTAINED."""
    failures = _t11_from_campaign_2(rig, monkeypatch)
    assert any("campaign 10c2 is a successor campaign" in f and "never MAINTAINED" in f for f in failures), failures


def test_a_campaign_2_verdict_without_its_pinned_closure_is_refused(rig, monkeypatch) -> None:
    failures = _t11_from_campaign_2(rig, monkeypatch, closure=False)
    assert any("is not the pinned verdict" in f for f in failures), failures


def test_a_campaign_2_verdict_that_records_no_succession_is_refused(rig, monkeypatch) -> None:
    failures = _t11_from_campaign_2(rig, monkeypatch, succession=False)
    assert any("does not record campaign 10c2's succession" in f for f in failures), failures


def test_an_o19_verdict_naming_another_rows_file_is_refused(rig, monkeypatch) -> None:
    """Same bytes, matching data_sha256, another path: the hash check passes, the campaign binding refuses."""
    other = f"{DATA}/rerun_exp09_o19/rows_copy.jsonl"  # beside the verdict, so only the campaign binding refuses

    def copy_rows(rg):
        rg.write(other, (rg.root / DATA / "rerun_exp09_o19" / "rows.jsonl").read_bytes())

    _t39_move(rig, monkeypatch, rows_edit=copy_rows, verdict_edit=lambda r: r.update(data=other))
    failures, _ = rig.run()
    assert any("is not campaign 09's rows file" in f for f in failures), failures


# ── #1050: the judge is the BOUND blob, bound to the data; a judge edit keeps every old verdict ──────────


def _o19_reasons(rig: Rig) -> list[str]:
    return rig.run()[0]


def test_a_verdict_commit_off_the_first_parent_history_is_refused(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, side_branch=True)  # vc is reachable from main, but only through a merged branch
    assert any("is not on the merge-base's first-parent history" in f for f in _o19_reasons(rig))


def test_a_verdict_commit_that_is_not_its_executed_commit_is_refused(rig, monkeypatch) -> None:
    def other(r):  # the commit the attempt ran on: on main, but not where the verdict was written
        r["provenance"]["executed_git_hash"] = r["apparatus"]["markers"][0]["peeled"]

    _t39_move(rig, monkeypatch, verdict_edit=other)
    assert any("is not the verdict's own executed commit" in f for f in _o19_reasons(rig))


@pytest.mark.parametrize("path", ["scripts/o19_verdict.py", "scripts/o19_rerun.py", "prereg"])
def test_a_bound_file_that_changed_after_the_run_is_refused(rig, monkeypatch, path) -> None:
    import o19_verdict as v

    rel = v.PROTOCOL["09"]["prereg"] if path == "prereg" else path

    def change(rg):  # lands with the rows: the verdict commit's blob is not the one the attempt ran with
        rg.write(rel, (rg.root / rel).read_bytes() + b"\n# changed after the run\n")

    _t39_move(rig, monkeypatch, rows_edit=change)
    assert any(f"bound {rel} is" in f and "at executed commit" in f for f in _o19_reasons(rig))


def test_a_bound_blob_that_is_not_the_verdict_commits_is_refused(rig, monkeypatch) -> None:
    other = "1" * 40  # a blob id no commit holds at that path

    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r["bound_files"].update({R.O19_RERUN: other}))
    failures = _o19_reasons(rig)
    assert any(f"bound {R.O19_RERUN} is" in f and "at verdict_commit" in f for f in failures), failures


def test_rows_at_the_verdict_commit_must_be_the_judged_bytes(rig, monkeypatch) -> None:
    def append(rg):  # in the PR: a blank line (the rows parse the same), restamped below
        p = rg.root / DATA / "rerun_exp09_o19" / "rows.jsonl"
        p.write_bytes(p.read_bytes() + b"\n")

    _t39_move(rig, monkeypatch, head_edit=append, verdict_edit=_restamp(rig, "09"))
    failures = _o19_reasons(rig)
    assert any("at verdict_commit" in f and "is not the data_sha256 bytes" in f for f in failures), failures


def test_gates_the_bound_judge_does_not_reproduce_are_refused(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r["gates"]["H1"].update(status="FAIL"))
    assert any("bound judge gives a different gates" in f for f in _o19_reasons(rig))


@pytest.mark.parametrize("edit", ["missing", "extra"])
def test_bound_files_are_exactly_the_judge_the_harness_and_the_prereg(rig, monkeypatch, edit) -> None:
    import o19_verdict as v

    def change(r):
        if edit == "missing":
            del r["bound_files"][v.PROTOCOL["09"]["prereg"]]
        else:  # a real, unchanged file: its blob checks pass, the set does not
            r["bound_files"][G.PASS_TABLE] = _git(rig.root, "rev-parse", f"{r['verdict_commit']}:{G.PASS_TABLE}")

    _t39_move(rig, monkeypatch, verdict_edit=change)
    assert any("bound_files names" in f and "not exactly" in f for f in _o19_reasons(rig))


def test_an_older_judge_chosen_by_hand_is_refused(rig, monkeypatch) -> None:
    """A1: main once held a looser judge (it says PASS). The attempt ran after the fix; the author points
    verdict_commit / executed / bound_files / the source hash at the old commit so the old judge re-judges."""
    current = (rig.root / R.O19_JUDGE).read_text()
    old = current.replace('out["verdict"] = gates["verdict"]', 'out["verdict"] = "PASS"')
    assert old != current
    rig.write(R.O19_JUDGE, old)
    rig.base(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    old_commit = rig.base_sha
    rig.write(R.O19_JUDGE, current)
    fixed = rig.commit("the judge is fixed", BASE_DATE)
    record = o19_attempt(rig, "09", fixed, monkeypatch=monkeypatch)
    record.update(
        verdict="PASS",
        verdict_commit=old_commit,
        verdict_source_sha256=hashlib.sha256(old.encode()).hexdigest(),
    )
    record["provenance"]["executed_git_hash"] = old_commit
    record["bound_files"][R.O19_JUDGE] = _git(rig.root, "rev-parse", f"{old_commit}:{R.O19_JUDGE}")
    (rig.root / DATA / "rerun_exp09_o19" / "verdict.json").write_text(json.dumps(record, indent=1))
    cite = f"**Evidence:** `{DATA}/rerun_exp09_o19/verdict.json`."
    rig.head(
        ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", f"**Status: PARTIAL 2026-10-02**. {cite}")])
    )
    failures = _o19_reasons(rig)
    assert any(f"bound {R.O19_JUDGE} is" in f and "at executed commit" in f for f in failures), failures
    assert any("at verdict_commit" in f and "not the data_sha256 bytes" in f for f in failures), failures
    assert not any("different verdict" in f for f in failures), failures  # the binding refuses, not the re-judge


def _verdict_on_main_then(rig: Rig, monkeypatch, edit) -> list[str]:
    """BASE: an Exp 09 O19 verdict on main (no row cites it). HEAD: only ``edit`` to the judge."""
    text = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    rig.base(text)
    o19_attempt(rig, "09", rig.base_sha, monkeypatch=monkeypatch)
    rig.base(text)  # the verdict lands
    edit(rig)
    rig.commit("edit the judge", HEAD_DATE)
    return rig.run()[0]


def _judge_text(rig: Rig, old: str, new: str) -> None:
    text = (rig.root / R.O19_JUDGE).read_text()
    assert old in text
    rig.write(R.O19_JUDGE, text.replace(old, new))


def test_a_judge_edit_that_keeps_every_verdict_passes(rig, monkeypatch) -> None:
    assert (
        _verdict_on_main_then(rig, monkeypatch, lambda rg: _judge_text(rg, "MAX_ATTEMPTS = 3", "MAX_ATTEMPTS = 3  # x"))
        == []
    )


def test_a_judge_edit_that_flips_an_existing_verdict_fails(rig, monkeypatch) -> None:
    failures = _verdict_on_main_then(
        rig, monkeypatch, lambda rg: _judge_text(rg, 'out["verdict"] = gates["verdict"]', 'out["verdict"] = "FAIL"')
    )
    assert any("a judge edit changes an existing O19 verdict" in f and "verdict was 'PARTIAL'" in f for f in failures)


def test_deleting_the_judge_while_verdicts_exist_fails(rig, monkeypatch) -> None:
    failures = _verdict_on_main_then(rig, monkeypatch, lambda rg: (rg.root / R.O19_JUDGE).unlink())
    assert any("is deleted while O19 verdicts exist" in f for f in failures), failures


def _history_blobs() -> list[tuple[str, bytes]]:
    """Every ``o19_verdict.py`` blob on the real ``origin/main``'s first-parent history."""

    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True).stdout

    if git("rev-parse", "--is-shallow-repository").strip() != b"false" or not git(
        "rev-parse", "--verify", "-q", "origin/main"
    ):
        return []
    commits = git("log", "--first-parent", "--format=%H", "origin/main", "--", R.O19_JUDGE).decode().split()
    return [
        (c, git("show", f"{c}:{R.O19_JUDGE}")) for c in commits if git("cat-file", "-e", f"{c}:{R.O19_JUDGE}") == b""
    ]


@pytest.mark.skipif(not _history_blobs(), reason="needs origin/main's full history (a shallow clone has none)")
def test_every_judge_on_mains_history_loads_through_the_gate() -> None:
    """N2: the gate re-judges a verdict with the judge that wrote it, so every judge main ever held must still load
    through ``load_o19_judge`` with the interface ``rejudge_o19`` calls (N3: and import only the standard library)."""
    for commit, source in _history_blobs():
        mod = R.load_o19_judge(source)
        assert not isinstance(mod, str), (commit[:12], mod)
        assert all(hasattr(mod, name) for name in R.O19_INTERFACE), commit[:12]
        _assert_stdlib_only(source.decode())


def test_a_marker_without_its_commit_is_refused(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r["apparatus"]["markers"][0].pop("peeled"))
    assert any("records no peeled commit" in f for f in _o19_reasons(rig))


def test_an_attempt_that_ran_off_its_markers_commit_is_refused(rig, monkeypatch) -> None:
    other = "1" * 40
    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r["apparatus"]["markers"][0].update(peeled=other))
    assert any("not its marker's commit" in f for f in _o19_reasons(rig))


def test_an_o19_verdict_cited_under_another_name_is_refused(rig, monkeypatch) -> None:
    """Half B finds O19 verdicts by their place beside the rows, so half A accepts them only there."""
    _t39_move(rig, monkeypatch)
    src = rig.root / DATA / "rerun_exp09_o19" / "verdict.json"
    (src.parent / "verdict_v2.json").write_text(src.read_text())
    cite = f"**Evidence:** `{DATA}/rerun_exp09_o19/verdict_v2.json`."
    rig.head(
        ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", f"**Status: PARTIAL 2026-10-02**. {cite}")])
    )
    assert any("is not its rows' verdict.json" in f for f in _o19_reasons(rig))


def test_a_judge_edit_cannot_rewrite_a_landed_verdict_to_match(rig, monkeypatch) -> None:
    """Half B re-judges the verdict as MAIN holds it: rewriting it in the same diff hides nothing."""

    def edit(rg):
        _judge_text(rg, 'out["verdict"] = gates["verdict"]', 'out["verdict"] = "FAIL"')
        path = rg.root / DATA / "rerun_exp09_o19" / "verdict.json"
        rec = json.loads(path.read_text())
        rec["verdict"] = "FAIL"
        path.write_text(json.dumps(rec, indent=1))

    failures = _verdict_on_main_then(rig, monkeypatch, edit)
    assert any("a judge edit changes an existing O19 verdict" in f and "verdict was" in f for f in failures), failures


def test_a_judge_main_once_held_must_still_load_through_the_gate(rig, monkeypatch) -> None:
    """N2, enforced on every gate run (the lint job has the full history): an old judge the gate can no longer load
    would strand its verdicts."""
    good = (rig.root / R.O19_JUDGE).read_text()
    rig.write(R.O19_JUDGE, good.replace("MARKER_NAMESPACE = ", "OLD_NAMESPACE = ", 1))
    rig.base(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    rig.write(R.O19_JUDGE, good)
    rig.base(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    rig.write("README.md", "an unrelated change\n")
    rig.head(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    assert any("no longer loads through the gate" in f and "MARKER_NAMESPACE" in f for f in rig.run()[0])


def test_a_judge_edit_cannot_delete_a_landed_verdict_to_escape(rig, monkeypatch) -> None:
    def edit(rg):
        _judge_text(rg, 'out["verdict"] = gates["verdict"]', 'out["verdict"] = "FAIL"')
        (rg.root / DATA / "rerun_exp09_o19" / "verdict.json").unlink()

    failures = _verdict_on_main_then(rig, monkeypatch, edit)
    assert any("a judge edit changes an existing O19 verdict" in f and "verdict was" in f for f in failures), failures


# ── #1059: a successor campaign supports REPRODUCED only on byte-identical subject code ─────────────────────
# The rig closes its own Exp 10 campaign 1 (an ABORT on the garden phase, phases 1-2 committed ok), pins that closure
# in its judge's campaign-2 entry, then runs a campaign-2 attempt; HEAD moves T1-1 citing campaign 2's verdict.

REAL_C1_PIN = "5da2128968bb4516350aa26680294d9f79966424a518fc37b3dd68c0bf826fbe"
STALE_BOTH_ROWS = ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])


def _stored(session_dir: Path, name: str) -> Path:
    return next(p for p in (session_dir / name, session_dir / f"{name}.gz") if p.exists())


def _close_campaign_1(rig: Rig, monkeypatch, *, rows_edit=None, record_edit=None, abort: bool = True,
                      land: bool = True) -> str:  # fmt: skip
    """Land campaign 1's attempt (its garden phase failed when ``abort``) and its stamped closure, written and judged
    by the judge the rig holds at that commit (so it is genuinely bound, #1078); returns its SHA-256. With
    ``land=False`` the closure is left in ``rig.closure_raw``, unwritten."""
    import o19_rerun as h
    import o19_verdict as v
    from _provenance import stamp_verdict

    data_dir = rig.root / v.data_dir("10")
    rows_path = data_dir / "rows.jsonl"
    stable_provenance(monkeypatch)
    monkeypatch.setattr(h._provenance, "_RUN_ID", {})
    monkeypatch.setattr(h._provenance, "evidence_out_path", lambda *a, **k: rows_path)
    assert h.main(["run", "--exp", "10", "--mock"]) == 0
    executed = rig.base_sha
    rows = [json.loads(ln) for ln in rows_path.read_text().splitlines()]
    for r in rows:
        rid = r["provenance"]["harness_run_id"]  # stamped with its start marker as a real attempt's row is
        r.update(mock=False, attempt_k=1, marker=f"{v.MARKER_NAMESPACE}/10/attempt-1-{rid}")
        r["provenance"].update(executed_git_hash=executed, working_tree_dirty_src_scripts=False)
    if abort:
        rows[-1].update(status="failed", reason="SimRunFailed: planning_failed")
    if rows_edit:
        rows_edit(rows, data_dir)
    rows_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    landed = rig.commit("campaign 1's attempt lands", BASE_DATE)
    judge = R.load_o19_judge(_git_bytes(rig.root, f"{landed}:{R.O19_JUDGE}"))  # the judge it ran with
    assert not isinstance(judge, str), judge
    attempts = judge.attempts_from_rows(rows)
    rid = next(iter(attempts))
    out = judge.judge("10", [{"run_id": rid, "k": 1, "rows": attempts[rid]}], data_dir)
    assert out["verdict"] == ("ABORT" if abort else "PASS"), out["verdict"]
    out.update(
        apparatus_checked=True,
        apparatus={
            "markers": [
                {
                    "run_id": rid,
                    "k": 1,
                    **rig.mark(
                        f"{v.MARKER_NAMESPACE}/10/attempt-1-{rid}", executed, int(min(r["ts"] for r in rows)) - 1
                    ),
                }
            ]
        },  # fmt: skip
        bound_files={
            p: _git(rig.root, "rev-parse", f"{landed}:{p}")
            for p in (R.O19_JUDGE, R.O19_RERUN, v.PROTOCOL["10"]["prereg"])
        },  # fmt: skip
        verdict_commit=landed,
        verdict_source_sha256=hashlib.sha256(_git_bytes(rig.root, f"{landed}:{R.O19_JUDGE}")).hexdigest(),
        provenance={"executed_git_hash": landed, "code_tree_sha256": "t" * 64, "working_tree_dirty_src_scripts": False},
    )
    stamp_verdict(out, repo_root=rig.root, kind="exp10_verdict", data=rows_path, data_bytes=rows_path.read_bytes(),
                  scope={"all_rows": True}, mock=False)  # fmt: skip
    if record_edit:
        record_edit(out)
    raw = json.dumps(out, indent=1).encode()
    rig.closure_raw = raw
    if land:
        (data_dir / "verdict.json").write_bytes(raw)
        rig.commit("campaign 1 closes", BASE_DATE)
    return hashlib.sha256(raw).hexdigest()


def _reproduce(rig: Rig, monkeypatch, *, token="REPRODUCED", rows_edit=None, record_edit=None, before_c2=None,
               after_c2=None, c1_judge: str | None = None, abort: bool = True,
               closure_late: bool = False, c2_attempt: dict | None = None) -> list[str]:  # fmt: skip
    """BASE: T1-1 STALE, campaign 1 closed, the judge pinning that closure, ``before_c2(rig)`` (lands with the pin),
    a campaign-2 attempt landed, then ``after_c2(rig)`` on main. HEAD: T1-1 -> ``token`` citing campaign 2.
    ``c1_judge``: the judge text campaign 1 runs and closes with (committed before it, restored after); ``abort``:
    campaign 1's attempt aborted (else it is a PASS); ``closure_late``: the closure lands with campaign 2's rows,
    after campaign 2 ran; ``c2_attempt``: extra ``o19_attempt`` arguments for campaign 2 (#1079: an earlier attempt)."""
    import o19_verdict as v

    rig.prereg[f"{DATA}/rerun_exp10_o19c2"] = "PASS"
    rig.base(STALE_BOTH_ROWS)
    real = (rig.root / R.O19_JUDGE).read_text()
    if c1_judge is not None:
        rig.write(R.O19_JUDGE, c1_judge)
        rig.base_sha = rig.commit("campaign 1's judge", BASE_DATE)
    pin = _close_campaign_1(rig, monkeypatch, rows_edit=rows_edit, record_edit=record_edit, abort=abort,
                            land=not closure_late)  # fmt: skip
    rig.write(R.O19_JUDGE, real)
    _judge_text(rig, REAL_C1_PIN, pin)
    if before_c2:
        before_c2(rig)
    rig.base_sha = rig.commit("the judge pins campaign 1's closure", BASE_DATE)
    if closure_late:  # o19_attempt lands it with campaign 2's rows
        rig.write(f"{v.data_dir('10')}/verdict.json", rig.closure_raw)
    record = o19_attempt(rig, "10c2", rig.base_sha, monkeypatch=monkeypatch, **(c2_attempt or {}))
    record["apparatus"]["succession"] = {**v.PROTOCOL["10c2"]["supersedes"], "verdict_sha256": pin,
                                         "closure_landed": 1.0, "prereg_landed": 1.0}  # fmt: skip
    verdict = rig.root / DATA / "rerun_exp10_o19c2" / "verdict.json"
    verdict.unlink()  # o19_attempt wrote it uncommitted: the verdict arrives in HEAD, after anything main does next
    if after_c2:
        after_c2(rig)
    verdict.write_text(json.dumps(record, indent=1))
    cite = f"**Evidence:** `{DATA}/rerun_exp10_o19c2/verdict.json`."
    rig.head(ledger([t1("T1-1", f"**Status: {token} 2026-10-02**. {cite}")],
                    [t3("T3-9", "**Status: STALE 2026-09-30**.")]))  # fmt: skip
    return rig.run()[0]


def test_a_successor_on_identical_subject_code_supports_reproduced(rig, monkeypatch) -> None:
    assert _reproduce(rig, monkeypatch) == []


def test_a_successor_never_supports_maintained_even_on_identical_code(rig, monkeypatch) -> None:
    failures = _reproduce(rig, monkeypatch, token="MAINTAINED")
    assert any("supports REPRODUCED, never MAINTAINED" in f for f in failures), failures


def test_a_root_campaign_never_supports_reproduced(rig, monkeypatch) -> None:
    rig.base(STALE_BOTH_ROWS)
    o19_attempt(rig, "10", rig.base_sha, monkeypatch=monkeypatch)  # campaign 1 as a root: a PASS
    cite = f"**Evidence:** `{DATA}/rerun_exp10_o19/verdict.json`."
    for token, refused in (("REPRODUCED", True), ("MAINTAINED", False)):
        rig.head(ledger([t1("T1-1", f"**Status: {token} 2026-10-02**. {cite}")],
                        [t3("T3-9", "**Status: STALE 2026-09-30**.")]))  # fmt: skip
        failures = rig.run()[0]
        if refused:
            assert any("is a root campaign: only a successor" in f for f in failures), failures
        else:
            assert failures == [], failures


def _src_change(path: str):
    def change(rg: Rig) -> None:
        rg.write(path, "changed = True\n")

    return change


def test_a_successor_on_changed_subject_code_supports_nothing(rig, monkeypatch) -> None:
    failures = _reproduce(rig, monkeypatch, before_c2=_src_change("src/maxim/runtime/agent_loop.py"))
    assert any("the subject differs between executed commits" in f and "src/maxim/runtime/agent_loop.py" in f
               for f in failures), failures  # fmt: skip


@pytest.mark.parametrize("path", ["pyproject.toml", "scenarios/campaigns/x.yaml", "data/motion/x.json", "uv.lock"])
def test_the_subject_is_more_than_src(rig, monkeypatch, path) -> None:
    failures = _reproduce(rig, monkeypatch, before_c2=_src_change(path))
    assert any("the subject differs" in f and path in f for f in failures), failures


def test_the_standing_exclusion_is_not_subject(rig, monkeypatch) -> None:
    assert _reproduce(rig, monkeypatch, before_c2=_src_change("src/maxim/utils/function_length_baseline.json")) == []


def test_a_mode_change_is_a_subject_change(rig, monkeypatch) -> None:
    def exec_bit(rg: Rig) -> None:
        os.chmod(rg.root / "src/maxim/run.py", 0o755)

    rig.write("src/maxim/run.py", "x = 1\n")
    failures = _reproduce(rig, monkeypatch, before_c2=exec_bit)
    assert any("the subject differs" in f and "src/maxim/run.py" in f for f in failures), failures


def test_a_successor_after_a_leaked_failed_gate_supports_nothing(rig, monkeypatch) -> None:
    """Campaign 1 committed phases 1-2 ok; phase 1's store held 2 memories, so P0 FAILED there (D2)."""

    def thin_store(rows, data_dir):
        sdir = data_dir / rows[0]["session_id"]
        store = _stored(sdir, "aut_hippocampus.json")
        data = json.dumps({"memories": [{"id": "a"}, {"id": "b"}]}).encode()
        store.write_bytes(data)
        rows[0]["files"]["aut_hippocampus.json"] = hashlib.sha256(data).hexdigest()

    failures = _reproduce(rig, monkeypatch, rows_edit=thin_store)
    assert any("a FAILED gate leaked into a predecessor" in f and "P0" in f for f in failures), failures


def test_a_successor_whose_bound_judge_lacks_the_bar_supports_nothing(rig, monkeypatch) -> None:
    def no_bar(rg: Rig) -> None:
        _judge_text(rg, 'out["leaked_gates"] = chain_leaked_gate_problems(exp, data_root.parent)', "pass")

    failures = _reproduce(rig, monkeypatch, before_c2=no_bar)
    assert any("does not compute the leaked-gate bar" in f for f in failures), failures


def test_a_successor_with_another_argv_supports_nothing(rig, monkeypatch) -> None:
    def flag(rows, _data_dir):
        rows[0]["sim_argv"] = [*rows[0]["sim_argv"], "--some-mechanism-flag"]

    failures = _reproduce(rig, monkeypatch, rows_edit=flag)
    assert any("phase 0: the recorded sim argv or MAXIM_* env differs" in f for f in failures), failures


def test_a_successor_with_another_env_supports_nothing(rig, monkeypatch) -> None:
    def env(rows, _data_dir):
        rows[1]["sim_env"] = {**rows[1]["sim_env"], "MAXIM_SUBSTRATE_PATH": "1"}

    failures = _reproduce(rig, monkeypatch, rows_edit=env)
    assert any("phase 1: the recorded sim argv or MAXIM_* env differs" in f for f in failures), failures


def _closure_alone(rig: Rig) -> R.Judgement:
    """Campaign 1's closure as main holds it, judged by ``judge_o19`` alone (its bound judge re-run, #1078)."""
    import o19_verdict as v

    path = f"{v.data_dir('10')}/verdict.json"
    ctx = R.Ctx(
        repo=R.Repo(rig.root), base=rig.base_sha, ref=rig.base_sha, legacy={}, prereg=rig.prereg, table={}, retired={}
    )
    crec, crows = R._campaign_record(ctx, path, None)
    j = R.Judgement(path=path)
    R.judge_o19(crec, crows, crec["data"], j, ctx)
    return j


def _s6_case(rig: Rig, monkeypatch, old: str, new: str) -> list[str]:
    """S6 on the bound tables (S4 of the #1078 design pass): campaign 1 runs and closes with a judge that differs from
    campaign 2's in ``old`` -> ``new``, committed on main before it, so its closure is genuinely bound to it."""
    text = (rig.root / R.O19_JUDGE).read_text()
    assert old in text
    failures = _reproduce(rig, monkeypatch, c1_judge=text.replace(old, new))
    j = _closure_alone(rig)
    assert j.reasons == [] and j.o19 is not None, j.reasons  # the closure itself is sound: S6 is what refuses
    return failures


def test_a_successor_whose_table_phases_differ_from_the_roots_supports_nothing(rig, monkeypatch) -> None:
    """S6 on the bound tables: campaign 1's own (bound) judge names other phases than campaign 2's judge does."""
    failures = _s6_case(rig, monkeypatch, '    ("baseline", EXP10_GOAL_DUNGEON, 8, False, [], {}),',
                        '    ("baseline", EXP10_GOAL_DUNGEON, 8, False, [], {"MAXIM_X": "1"}),')  # fmt: skip
    assert any("bound phases, HARNESS_ENV or model pins are not root campaign 10's" in f for f in failures), failures


@pytest.mark.parametrize(
    "old, new",
    [
        ("N_CTX = 8192", "N_CTX = 4096"),
        ('MODEL_GGUF = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"', 'MODEL_GGUF = "other.gguf"'),
    ],
)
def test_a_successor_whose_model_pins_differ_from_the_roots_supports_nothing(rig, monkeypatch, old, new) -> None:
    """S6 (review): the model is configured through `maxim config`, so argv and env never show it; the bound judges'
    model pins are compared across the chain."""
    failures = _s6_case(rig, monkeypatch, old, new)
    assert any("model pins are not root campaign 10's" in f for f in failures), failures
    assert R.MODEL_FIELDS == ("MODEL_PROFILE", "MODEL_PROFILE_STAMPED", "MODEL_GGUF", "N_CTX")


# ── #1078 + #1081 item 5: a predecessor's closure is judged at the gate, through its bound judge ─────────────


def test_a_successor_of_a_pass_supports_nothing(rig, monkeypatch) -> None:
    """#1078, the real hole: a PASS is terminal. Its closure leaks no failed gate, so before the gate judged the
    closure a successor of a PASS on byte-identical code supported REPRODUCED."""
    failures = _reproduce(rig, monkeypatch, abort=False)
    assert any("campaign 10: its closure verdict is 'PASS', not an ABORT" in f for f in failures), failures


def test_a_closure_its_bound_judge_does_not_reproduce_supports_nothing(rig, monkeypatch) -> None:
    """The closure still says ABORT, but its attempts are not what its bound judge computes from its rows."""

    def edit(record):
        record["attempts"][0]["complete"] = not record["attempts"][0]["complete"]

    failures = _reproduce(rig, monkeypatch, record_edit=edit)
    assert any("campaign 10: its closure is not established" in f and "different attempts" in f for f in failures), (
        failures
    )


@pytest.mark.parametrize("where", ["record", "row"])
def test_a_mock_closure_supports_nothing(rig, monkeypatch, where) -> None:
    def record(rec):
        rec["mock"] = True

    def row(rows, _data_dir):
        rows[0]["mock"] = True

    failures = _reproduce(rig, monkeypatch, **({"record_edit": record} if where == "record" else {"rows_edit": row}))
    assert any("campaign 10: its closure" in f and "mock" in f for f in failures), failures


def test_a_closure_bound_to_a_judge_main_never_held_supports_nothing(rig, monkeypatch) -> None:
    """#1081 item 5: the closure's bound judge is read through ``bound_judge`` (the blob at its verdict_commit and at
    every executed commit), never straight from its ``bound_files`` (a blob that exists here but was never on main)."""
    alt = rig.root.parent / "alt_judge.py"
    alt.write_text((rig.root / R.O19_JUDGE).read_text() + "\n# never on main\n")
    oid = _git(rig.root, "hash-object", "-w", str(alt))

    def other_judge(record):
        record["bound_files"][R.O19_JUDGE] = oid

    failures = _reproduce(rig, monkeypatch, record_edit=other_judge)
    assert any("campaign 10: its closure is not established" in f and f"bound {R.O19_JUDGE} is" in f
               for f in failures), failures  # fmt: skip


def test_a_closure_that_landed_after_the_successor_ran_supports_nothing(rig, monkeypatch) -> None:
    """S3 of the design pass: the closure's timing is checked structurally, at every commit the successor ran on."""
    failures = _reproduce(rig, monkeypatch, closure_late=True)
    assert any("is not the pinned closure at campaign 10c2's executed commit" in f for f in failures), failures


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        ("reasons", "its closure is not established"),
        ("verdict", "not an ABORT"),
        ("experiment", "names campaign '10c2', not 10"),
        ("kind", "is of kind 'exp09_verdict'"),
        ("base_kind", "is not campaign 10c2's experiment and kind"),
        ("base_experiment", "is not campaign 10c2's experiment and kind"),
        ("mock", "is a mock"),
        ("row_mock", "a mock row"),
        ("not_rejudged", "its closure is not established"),
    ],
)
def test_each_closure_check(monkeypatch, edit, why) -> None:
    """Each check on a predecessor's closure, one at a time (``judge_o19`` stubbed to its verdict)."""
    import copy as _copy

    import o19_verdict as v

    base = _copy.deepcopy(R._plain(v.PROTOCOL))
    entry = base["10c2"]
    crec = {"verdict": "ABORT", "experiment": "10", "kind": "exp10_verdict", "mock": False, "data": "d"}
    crows = [{"record_kind": "harness_row", "mock": False}]

    def judge_o19(rec, rows, data_rel, j, ctx):
        if edit == "reasons":
            j.fail("O19 verdict: re-judge refused: x")
        elif edit != "not_rejudged":
            j.o19 = {"protocol": base, "harness_env": None, "model": {}}

    monkeypatch.setattr(R, "judge_o19", judge_o19)
    if edit in ("verdict", "experiment", "kind", "mock"):
        crec[edit] = {"verdict": "PASS", "experiment": "10c2", "kind": "exp09_verdict", "mock": True}[edit]
    elif edit == "row_mock":
        crows.append({"record_kind": "harness_header", "mock": True})
    elif edit == "base_kind":
        base["10"]["kind"] = "exp09_verdict"
    elif edit == "base_experiment":
        base["10"]["experiment"] = "09"
    ctx = R.Ctx(repo=None, base="b", ref="b", legacy={}, prereg={}, table={}, retired={})  # type: ignore[arg-type]
    got = R._closure_problems(ctx, "10", crec, crows, "10c2", entry, base)
    assert isinstance(got, str) and why in got, got
    if edit in ("reasons", "not_rejudged"):
        return
    crec.update({"verdict": "ABORT", "experiment": "10", "kind": "exp10_verdict", "mock": False})
    crows[:] = crows[:1]
    base["10"].update(kind="exp10_verdict", experiment="10")
    assert R._closure_problems(ctx, "10", crec, crows, "10c2", entry, base) == {"protocol": base, "harness_env": None,
                                                                         "model": {}}  # fmt: skip


@pytest.mark.skipif(not _history_blobs(), reason="needs origin/main's full history (a shallow clone has none)")
def test_the_real_chain_closure_is_judged_sound() -> None:
    """Probe 1 of the design note, pinned: campaign 10's real closure passes ``judge_o19`` with its bound judge, and
    every check the gate makes on a predecessor's closure (it is campaign 10c2's predecessor)."""
    import o19_verdict as v

    base = _git(REPO, "rev-parse", "origin/main")
    ctx = R.Ctx(repo=R.Repo(REPO), base=base, ref=base, legacy={}, prereg={}, table={}, retired={})
    sup = v.PROTOCOL["10c2"]["supersedes"]
    got = R._campaign_record(ctx, sup["verdict"], sup["verdict_sha256"])
    assert not isinstance(got, str), got
    base_protocol = R._plain(R.base_o19_judge(ctx).PROTOCOL)
    bound = R._closure_problems(ctx, "10", *got, "10c2", base_protocol["10c2"], base_protocol)
    assert isinstance(bound, dict), bound
    assert bound["model"] == R._model_of(v)


def _launder(rg: Rig) -> None:
    """Mark campaign 1's committed phases failed in its rows: the ok prefix empties, so nothing would leak."""
    import o19_verdict as v

    path = rg.root / v.rows_path("10")
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    for r in rows:
        r["status"] = "failed"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def _thin_store(rows, data_dir):
    sdir = data_dir / rows[0]["session_id"]
    data = json.dumps({"memories": [{"id": "a"}, {"id": "b"}]}).encode()
    _stored(sdir, "aut_hippocampus.json").write_bytes(data)
    rows[0]["files"]["aut_hippocampus.json"] = hashlib.sha256(data).hexdigest()


def test_a_leak_cannot_be_laundered_by_editing_a_predecessors_rows_in_the_pr(rig, monkeypatch) -> None:
    """#1059 review (DO-NOT-MERGE probe): the PR edits campaign 1's rows; the bar reads main's copy, pinned."""
    failures = _reproduce(rig, monkeypatch, rows_edit=_thin_store, after_c2=_launder)
    assert any("FAILED gate leaked" in f or "cannot be ruled out" in f for f in failures), failures


def test_a_leak_cannot_be_laundered_by_editing_a_predecessors_rows_on_main(rig, monkeypatch) -> None:
    """The same edit landed on main after the closure: the rows are not the bytes the pinned closure judged."""

    def on_main(rg: Rig) -> None:
        _launder(rg)
        rg.base_sha = rg.commit("campaign 1's rows edited on main", BASE_DATE)

    failures = _reproduce(rig, monkeypatch, rows_edit=_thin_store, after_c2=on_main)
    assert any("are not the bytes its pinned closure judged" in f for f in failures), failures


def test_a_predecessor_is_read_as_main_holds_it(rig, monkeypatch) -> None:
    """A PR-only change to a predecessor's rows (a byte that parses the same) and closure (a trailing space) reaches
    neither the bar nor the closure pin (both read main's copy); the PR fails only because a closed campaign's data
    directory is immutable."""

    def touch(rg: Rig) -> None:
        import o19_verdict as v

        for rel in (v.rows_path("10"), v.data_dir("10") + "/verdict.json"):
            path = rg.root / rel
            path.write_bytes(path.read_bytes() + b"\n")

    failures = _reproduce(rig, monkeypatch, after_c2=touch)
    assert failures and all("campaign 10 is closed (its verdict is on main)" in f for f in failures), failures


def _pr_x(rg: Rig) -> None:
    """PR-X (#1059 delta review): mark campaign 1's rows failed, rewrite its closure's data_sha256 to match and re-pin
    campaign 2's `supersedes`: main stays self-consistent, and the leaked-gate bar would read nothing."""
    import o19_verdict as v

    _launder(rg)
    vpath = rg.root / v.data_dir("10") / "verdict.json"
    old_raw = vpath.read_bytes()
    rec = json.loads(old_raw)
    rec["data_sha256"] = hashlib.sha256((rg.root / v.rows_path("10")).read_bytes()).hexdigest()
    raw = json.dumps(rec, indent=1).encode()
    vpath.write_bytes(raw)
    _judge_text(rg, hashlib.sha256(old_raw).hexdigest(), hashlib.sha256(raw).hexdigest())


def test_pr_x_rewriting_a_closed_campaign_and_its_pin_fails_the_gate(rig, monkeypatch) -> None:
    """Each half catches PR-X alone: the frozen `supersedes` pin, and the closed campaign's immutable data."""
    rig.prereg[f"{DATA}/rerun_exp10_o19c2"] = "PASS"
    rig.base(STALE_BOTH_ROWS)
    pin = _close_campaign_1(rig, monkeypatch, rows_edit=_thin_store)
    _judge_text(rig, REAL_C1_PIN, pin)
    rig.base_sha = rig.commit("the judge pins campaign 1's closure", BASE_DATE)
    _pr_x(rig)
    rig.head(STALE_BOTH_ROWS)
    failures = rig.run()[0]
    assert any("campaign 10c2's `supersedes`" in f and "was removed or edited" in f for f in failures), failures
    assert any("campaign 10 is closed (its verdict is on main)" in f for f in failures), failures


def test_a_two_pr_launder_already_on_main_supports_nothing(rig, monkeypatch) -> None:
    """PR-X reached main before campaign 2 ran (here: before these rules existed): the successor's gate reads main's
    history, and a closed campaign's directory touched after its closure landed supports nothing."""
    failures = _reproduce(rig, monkeypatch, rows_edit=_thin_store, before_c2=_pr_x)
    assert any("changed on main after its closure landed" in f for f in failures), failures


def test_the_control_leak_is_detected(rig, monkeypatch) -> None:
    failures = _reproduce(rig, monkeypatch, rows_edit=_thin_store)
    assert any("FAILED gate leaked" in f for f in failures), failures


def test_a_pinned_closure_outside_the_predecessors_own_directory_supports_nothing(rig, monkeypatch) -> None:
    """#1059 delta review 2: the gate itself requires the pinned closure to be the predecessor's own data directory's
    (the directory the freeze, the history check and the bar read), not only the judge's ``protocol_problems``."""
    real = f"{DATA}/rerun_exp10_o19/verdict.json"
    elsewhere = "docs/elsewhere/verdict.json"

    def relocate(rg: Rig) -> None:
        rg.write(elsewhere, (rg.root / real).read_text())
        _judge_text(rg, f'"verdict": "{real}"', f'"verdict": "{elsewhere}"')
        _judge_text(rg, "problems.append(f\"campaign {key}: the closure verdict is not {sup['key']}'s own\")", "pass")

    failures = _reproduce(rig, monkeypatch, before_c2=relocate)
    assert any("is not its own data directory's" in f for f in failures), failures


def test_amending_a_successor_entry_other_than_its_supersedes_is_not_the_pin_rule(rig, monkeypatch) -> None:
    """Only `supersedes` is frozen by the pin rule: a not-yet-run successor's prereg may still be amended."""
    rig.base(STALE_BOTH_ROWS)
    _judge_text(rig, '"scope": "rerun_exp10_o19c2",', '"scope": "rerun_exp10_o19c2b",')  # an entry field, not the pin
    rig.write("README.md", "x\n")
    rig.head(STALE_BOTH_ROWS)
    assert not any("`supersedes`" in f for f in rig.run()[0])


def test_a_missing_executed_commit_refuses(rig, monkeypatch) -> None:
    """A predecessor's marker naming a commit that does not exist: since #1078 its closure's own binding refuses it
    (the commit is not on main, and the attempt's rows did not run on it), before the chain's subject check."""

    def ghost(record):
        record["apparatus"]["markers"][0]["peeled"] = "1" * 40

    failures = _reproduce(rig, monkeypatch, record_edit=ghost)
    assert any("campaign 10: its closure is not established" in f and "111111111111" in f for f in failures), failures


def test_has_a_predecessor_is_read_from_the_merge_base_table(rig, monkeypatch) -> None:
    """S2: after the verdict, main's table edits campaign 2's entry: the bound judge and main disagree."""

    def edit(rg: Rig) -> None:
        _judge_text(rg, '"cause_issue": 1042,', '"cause_issue": 1043,')
        rg.base_sha = rg.commit("main edits the campaign-2 entry", BASE_DATE)

    failures = _reproduce(rig, monkeypatch, after_c2=edit)
    assert any("is not its bound judge's (S2)" in f for f in failures), failures


def test_a_successor_partial_obeys_the_identity_check_too(rig, monkeypatch) -> None:
    """PARTIAL is not refused by the token rule, but the identity check applies (owner decision 2026-10-02)."""
    import o19_verdict as v

    sup = v.PROTOCOL["10c2"]["supersedes"]
    assert sup["key"] == "10"
    rig.write(G.PASS_TABLE, json.dumps({**json.loads((REPO / G.PASS_TABLE).read_text()),
              "exp10_verdict": {"rows": ["T1-1"], "targets": {"PARTIAL": ["PASS"]},
                                "require": {"apparatus_checked": True}, "scopes": [None]}}))  # fmt: skip
    failures = _reproduce(rig, monkeypatch, token="PARTIAL", before_c2=_src_change("src/maxim/x.py"))
    assert any("the subject differs" in f for f in failures), failures


def test_the_gate_and_the_harness_name_one_subject() -> None:
    import o19_verdict as v

    assert v.SUBJECT_PATHS == R.SUBJECT_PATHS and v.SUBJECT_EXCLUDED == R.SUBJECT_EXCLUDED
    assert "src/maxim" in R.SUBJECT_PATHS and "src/maxim/utils/function_length_baseline.json" in R.SUBJECT_EXCLUDED


def test_reproduced_is_an_o19_kinds_target_only() -> None:
    entry = {"rows": ["T1-12"], "targets": {"REPRODUCED": ["PASS"]}, "scopes": [None]}
    assert any("only an O19 kind may" in p for p in G.pass_table_problems({"exp57_verdict": entry}, "HEAD"))
    assert G.pass_table_problems({"exp10_verdict": entry | {"rows": ["T1-1"]}}, "HEAD") == []


def _edit_table_in_pr(rig: Rig, monkeypatch, old: str, new: str) -> list[str]:
    rig.base(STALE_BOTH_ROWS)
    _judge_text(rig, old, new)
    rig.write("README.md", "x\n")
    rig.head(STALE_BOTH_ROWS)
    return rig.run()[0]


def test_a_named_predecessor_entry_is_frozen(rig, monkeypatch) -> None:
    """S3: campaign 10 is named by 10c2's `supersedes`: editing its entry (here its scope) fails."""
    failures = _edit_table_in_pr(rig, monkeypatch, '"scope": "rerun_exp10_o19",', '"scope": "rerun_exp10_o19x",')
    assert any("campaign 10 is frozen" in f for f in failures), failures


def test_a_campaign_with_data_on_main_is_frozen(rig, monkeypatch) -> None:
    """S3: rows on main freeze an entry nobody names (here Exp 09's)."""
    rig.write(f"{DATA}/rerun_exp09_o19/rows.jsonl", "\n")
    failures = _edit_table_in_pr(rig, monkeypatch, '"scope": "rerun_exp09_o19",', '"scope": "rerun_exp09_o19x",')
    assert any("campaign 09 is frozen" in f for f in failures), failures


def test_an_unfrozen_entry_may_still_be_edited(rig, monkeypatch) -> None:
    failures = _edit_table_in_pr(rig, monkeypatch, '"scope": "rerun_exp09_o19",', '"scope": "rerun_exp09_o19x",')
    assert not any("frozen" in f for f in failures), failures


def test_a_verdict_kind_belongs_to_one_experiment(rig, monkeypatch) -> None:
    """D1: Exp 63's campaign may not take Exp 10's kind (a fresh root for a claim another experiment owns)."""
    failures = _edit_table_in_pr(rig, monkeypatch, '"kind": "exp63_verdict",', '"kind": "exp10_verdict",')
    assert any("belongs to 2 experiments (D1" in f for f in failures), failures


# ── #1077: the campaign cap is the merge-base's; HEAD's cap and continuity are checked by the gate itself ─────

_CAP = "MAX_CAMPAIGNS = 2"


def _c3(experiment: str = '"10"', kind: str = "exp10_verdict") -> str:
    """A third Exp 10 campaign (superseding 10c2) appended to the judge's table, before ``EXPERIMENTS``."""
    return (
        f'PROTOCOL["10c3"] = {{"experiment": {experiment}, "scope": "rerun_exp10_o19c3", "kind": "{kind}",\n'
        '    "prereg": "docs/experiments/protocols/c3.md", "phases": EXP10_PHASES,\n'
        '    "supersedes": {"key": "10c2", "verdict": "docs/experiments/data/rerun_exp10_o19c2/verdict.json",\n'
        '                   "verdict_sha256": "0" * 64, "owner_decision": "2026-10-08", "cause_issue": 1}}\n'
        "EXPERIMENTS = frozenset("
    )


def _cap_case(rig: Rig, *, base: tuple[tuple[str, str], ...] = (), head: tuple[tuple[str, str], ...] = ()):
    """BASE: the real judge with ``base`` edits; HEAD: ``head`` edits on top. Returns the gate's failures."""
    for old, new in base:
        _judge_text(rig, old, new)
    rig.base(STALE_BOTH_ROWS)
    for old, new in head:
        _judge_text(rig, old, new)
    rig.head(STALE_BOTH_ROWS)
    return rig.run()[0]


def _cap_failures(failures: list[str]) -> list[str]:
    return [f for f in failures if "MAX_CAMPAIGNS" in f or "(S1)" in f or "is not a string" in f]


def test_a_cap_raise_and_the_campaign_that_uses_it_in_one_pr_fail(rig) -> None:
    failures = _cap_case(rig, head=((_CAP, "MAX_CAMPAIGNS = 3"), ("EXPERIMENTS = frozenset(", _c3())))
    assert any("experiment 10 has 3 campaigns at HEAD" in f and "merge-base's MAX_CAMPAIGNS 2" in f
               for f in failures), failures  # fmt: skip


def test_a_raise_only_pr_passes_the_cap_rule(rig) -> None:
    assert _cap_failures(_cap_case(rig, head=((_CAP, "MAX_CAMPAIGNS = 3"),))) == []


def test_a_campaign_within_the_merge_base_cap_passes_the_cap_rule(rig) -> None:
    failures = _cap_case(rig, base=((_CAP, "MAX_CAMPAIGNS = 3"),), head=(("EXPERIMENTS = frozenset(", _c3()),))
    assert _cap_failures(failures) == [], failures


@pytest.mark.parametrize(
    ("base_cap", "why"),
    [
        ("", "experiment 10 has 2 campaigns at HEAD"),  # absent: a pre-succession judge, a cap of 1
        ("MAX_CAMPAIGNS = '2'", "at the merge-base: MAX_CAMPAIGNS '2' is not an integer"),
        ("MAX_CAMPAIGNS = True", "at the merge-base: MAX_CAMPAIGNS True is not an integer"),
    ],
)
def test_the_merge_base_cap_is_read_strictly(rig, base_cap, why) -> None:
    """HEAD is the real judge (cap 2, Exp 10 with 2 campaigns); the merge-base's cap is absent or malformed."""
    real = (rig.root / R.O19_JUDGE).read_text()
    _judge_text(rig, _CAP, base_cap)
    rig.base(STALE_BOTH_ROWS)
    rig.write(R.O19_JUDGE, real)
    rig.head(STALE_BOTH_ROWS)
    failures = rig.run()[0]
    assert any(why in f for f in failures), failures


@pytest.mark.parametrize(
    ("head_cap", "why"),
    [
        ("MAX_CAMPAIGNS = True", "at HEAD: MAX_CAMPAIGNS True is not an integer"),
        ("MAX_CAMPAIGNS = 0", "at HEAD: MAX_CAMPAIGNS 0 is not an integer >= 1"),
        ("MAX_CAMPAIGNS = '3'", "at HEAD: MAX_CAMPAIGNS '3' is not an integer"),
        ("MAX_CAMPAIGNS = 1", "MAX_CAMPAIGNS 1 is below its own table's 2 campaigns"),
    ],
)
def test_heads_cap_must_be_well_formed_and_hold_its_table(rig, head_cap, why) -> None:
    """S2 of the design pass: a malformed or too-low cap cannot land (it would refuse every later judge edit)."""
    assert any(why in f for f in _cap_case(rig, head=((_CAP, head_cap),)))


def test_a_successor_of_another_experiment_fails_continuity_and_the_per_root_count(rig) -> None:
    """S1: a successor of Exp 10's chain labelled Exp 09 keeps each experiment within the cap (2 + 2), but the chain
    rooted at campaign 10 holds 3 campaigns, and its experiment is not its predecessor's."""
    failures = _cap_case(rig, head=(("EXPERIMENTS = frozenset(", _c3('"09"', "exp09_verdict")),))
    assert any("campaign 10c3 supersedes 10c2, another experiment or kind (S1)" in f for f in failures), failures
    assert any("the chain rooted at campaign 10 has 3 campaigns" in f for f in failures), failures
    assert not any("experiment 10 has" in f or "experiment 09 has" in f for f in failures), failures


def test_a_non_string_experiment_is_a_refusal(rig) -> None:
    failures = _cap_case(rig, base=((_CAP, "MAX_CAMPAIGNS = 3"),), head=(("EXPERIMENTS = frozenset(", _c3("10")),))
    assert any("campaign 10c3's experiment 10 is not a string" in f for f in failures), failures


# ── #1141: new support must match the row's scope (the qualifier head), per the merge-base pass table ──────


def _scoped(scopes, kind="exp57_verdict") -> dict:
    entry = {"rows": ["T1-12"], "targets": {"EARNED": ["PASS"]}, "require": {}}
    return {kind: entry if scopes is ... else entry | {"scopes": scopes}}


def _support(rig, table, scope, kind="exp57_verdict") -> str | None:
    candidate = R.Judgement(path="v", status=G.ESTABLISHED, kind="verdict", time=3e9, prereg="PASS",
                            data_prereg="PASS", record={"kind": kind, "verdict": "PASS"})  # fmt: skip
    return G.support_problem(candidate, "T1-12", "EARNED", table, 1.0, ctx=_ctx(rig), scope=scope)


@pytest.mark.parametrize(
    ("scopes", "scope", "ok"),
    [
        ([None], None, True),
        (["rung A"], "rung A", True),
        (["rung A", "rung B"], "rung B", True),
        (["rung A"], "rung B", False),  # #1141: a rung-A verdict re-supports rung A only
        (["narrow"], None, False),  # the qualifier removed needs a null scope
        ([None], "narrow", False),  # exact match, no subsumption (owner decision 2026-10-07)
        ([None, ""], "", False),  # `()`: an empty head is no scope word, even listed at the base
        (["reframed"], "reframed", False),  # a grandfathered non-vocabulary head matches nothing
    ],
)
def test_new_support_must_match_the_rows_scope(rig, scopes, scope, ok) -> None:
    rig.base(STALE_BOTH)
    problem = _support(rig, _scoped(scopes), scope)
    assert (problem is None) == ok, problem


def test_a_base_entry_without_scopes_supports_nothing(rig) -> None:
    rig.base(STALE_BOTH)
    assert "declares no `scopes`" in (_support(rig, _scoped(...), None) or "")


def test_the_scope_is_a_required_argument(rig) -> None:
    """Design pass S2: a defaulted scope of None would silently match every unqualified entry."""
    rig.base(STALE_BOTH)
    candidate = R.Judgement(path="v", status=G.ESTABLISHED, kind="verdict", time=3e9, prereg="PASS",
                            data_prereg="PASS", record={"kind": "exp57_verdict", "verdict": "PASS"})  # fmt: skip
    with pytest.raises(TypeError):
        G.support_problem(candidate, "T1-12", "EARNED", _scoped([None]), 1.0, ctx=_ctx(rig))


@pytest.mark.parametrize(
    ("qualifier", "base_scopes", "expect"),
    [
        ("narrow: H3 not measured", ["narrow"], None),
        (
            None,
            ["narrow"],
            "not null (the unqualified claim)",
        ),  # the real T3-9 dropping `narrow` on an exp09 re-run: blocked
        ("rung B", ["narrow"], "not 'rung B'"),
        (None, ["narrow", None], None),  # once main's table admits the full claim
    ],
)
def test_the_gate_matches_the_heads_scope_end_to_end(rig, monkeypatch, qualifier, base_scopes, expect) -> None:
    table = json.loads((REPO / G.PASS_TABLE).read_text())
    table["exp09_verdict"]["scopes"] = base_scopes
    rig.write(G.PASS_TABLE, json.dumps(table))
    _t39_move(rig, monkeypatch, qualifier=qualifier)
    failures, _ = rig.run()
    if expect is None:
        assert failures == []
    else:
        assert any("T3-9: no NEW support" in f and "supports scopes" in f and expect in f for f in failures), failures


@pytest.mark.parametrize(
    ("kind", "scopes", "why"),
    [
        ("exp57_verdict", ..., "needs `scopes`"),
        ("exp57_verdict", [], "non-empty list"),
        ("exp57_verdict", "narrow", "non-empty list"),
        ("exp57_verdict", ["narrow", "narrow"], "non-empty list"),
        ("exp57_verdict", [3], "non-empty list"),
        ("exp57_verdict", [""], "not scope words"),
        ("exp57_verdict", ["Rung B"], "not scope words"),
        ("exp57_verdict", ["rung A and B"], "not scope words"),
        ("exp62_verdict", ["rung A", "rung B"], "exactly one scope"),  # design pass S1
    ],
)
def test_the_pass_table_scopes_shape_at_head(kind, scopes, why) -> None:
    entry = {"rows": ["T1-15"], "targets": {"EARNED": ["EARNED"]}}
    if scopes is not ...:
        entry["scopes"] = scopes
    if kind in R.COMPLETE_RULES:
        entry["complete"] = REAL_TABLE[kind]["complete"]
    problems = G.pass_table_problems({kind: entry}, "HEAD")
    assert any(why in p for p in problems), problems


def test_the_merge_base_checks_scopes_structure_only() -> None:
    """Design pass S3: a base value outside today's vocabulary is inert, not a red on every PR; absent supplies none."""
    entry = {"rows": ["T1-12"], "targets": {"EARNED": ["PASS"]}}
    assert G.pass_table_problems({"exp57_verdict": entry}, "the merge-base", at_base=True) == []
    assert G.pass_table_problems({"exp57_verdict": entry | {"scopes": ["old word"]}}, "b", at_base=True) == []
    assert G.pass_table_problems({"exp57_verdict": entry | {"scopes": []}}, "b", at_base=True) != []


def test_the_real_pass_table_scopes_match_each_rows_current_head() -> None:
    """The migration (#1141): every entry that can re-date a row AT its current token supports that row's head as the
    ledger stands, so the next re-date passes the scope check. An entry that only targets another token is out of
    this invariant by design, and each such skip is named below (the set must match exactly: a stale name fails too)."""
    # Every skip is a reviewed decision (architecture review, PR-C S2): a new one fails until it is named here.
    exempt = {
        ("exp60_verdict", "T1-13"): (
            "T1-13 is PARTIAL (narrow: floor matched) under BF2 since B1 (2026-10-14); an Exp 60 re-run targets only "
            "EARNED/MAINTAINED, which lint_bf2_obligation refuses until an ESTABLISHED FLOORS_BEATEN b1_verdict"
        ),
        ("exp61_verdict", "T1-14"): (
            "T1-14 is PARTIAL (narrow: floor matched, analytical; owner 2026-10-15) and exp61 targets only EARNED: a move back "
            "up is a raise that needs new support"
        ),
        ("exp62_verdict", "T1-15"): (
            "T1-15 is PARTIAL (rung A: floor matched, analytical; owner 2026-10-15) and exp62 targets only EARNED: a "
            "move back up is a raise that needs new support"
        ),
        ("exp10_verdict", "T1-1"): "T1-1 is SUPERSEDED; no re-date of a superseded row is supported",
        ("exp09_verdict", "T3-9"): (
            "T3-9 is STALE (owner 2026-12-30, #2071: its only usable run was prompted in the wrong chat format); "
            "exp09_verdict targets the move out of it, not a re-date at STALE"
        ),
        ("exp09b_verdict", "T3-9"): "T3-9 is STALE; exp09b_verdict targets the move out of it, not a re-date at STALE",
        # B4 prerequisite 7 (docs/plans/b4_prereq7_evidence_approach.md §1): T1-2 is STALE until B4's confirmatory
        # fire; leaving STALE is a move to the kinds' targets, never a re-date at STALE, and the pilot kind moves no row.
        ("b4_verdict", "T1-2"): "T1-2 is STALE; b4_verdict targets the move out of it, not a re-date at STALE",
        ("b4_narrow_verdict", "T1-2"): "T1-2 is STALE; b4_narrow_verdict targets only PARTIAL (narrow)",
        ("b4_pilot_verdict", "T1-2"): "the pilot verdict targets nothing: it moves no row",
    }
    rows = {r.id: r for r in G.L.parse((REPO / G.L.LEDGER_PATH).read_text())[0]}
    skipped = set()
    for kind, entry in REAL_TABLE.items():
        if kind.startswith("_"):
            continue
        for row_id in entry["rows"]:
            if rows[row_id].token not in entry["targets"]:
                skipped.add((kind, row_id))
                continue
            assert G.row_scope(rows[row_id]) in entry["scopes"], (kind, row_id)
    assert skipped == set(exempt), (sorted(skipped - set(exempt)), sorted(set(exempt) - skipped))


def test_a_new_scope_in_the_pass_table_is_noted() -> None:
    base = {"exp57_verdict": {"rows": ["T1-12"], "targets": {}, "require": {}, "scopes": [None]}}
    head = {"exp57_verdict": base["exp57_verdict"] | {"scopes": [None, "narrow"]}}
    notes = G.scope_change_notes(base, head)
    assert len(notes) == 1 and "['narrow']" in notes[0] and "not bound to its verdicts" in notes[0], notes
    bound = {"exp57_verdict": head["exp57_verdict"] | {"require": {"h3": True}}}
    assert "not bound" not in G.scope_change_notes(base, bound)[0]
    assert G.scope_change_notes(base, base) == []


def test_an_unparsed_qualifier_fails_the_row(rig, monkeypatch) -> None:
    """Design pass N3: nested parentheses escape STATUS_RE, and the row would read as the unqualified, full claim."""
    _t39_move(rig, monkeypatch, qualifier="narrow (H3 not measured)")
    failures, _ = rig.run()
    assert any("T3-9: the Status line's parenthesised qualifier was not parsed" in f for f in failures), failures


def test_the_gate_notes_a_scope_the_pr_adds_to_the_pass_table(rig) -> None:
    """The pass-table PR that admits a new scope is #1141's review point: the gate run on it names the new scope."""
    rig.base(STALE_BOTH)
    table = json.loads((REPO / G.PASS_TABLE).read_text())
    table["exp57_verdict"]["scopes"] = [None, "narrow"]
    rig.write(G.PASS_TABLE, json.dumps(table))
    rig.head(STALE_BOTH)
    failures, notes = rig.run()
    assert failures == [] and any("exp57_verdict now supports scope(s) ['narrow']" in n for n in notes), notes


def test_a_ruled_kind_keeps_the_scope_main_gave_it(rig) -> None:
    """#1141 review: a swap of exp62's ["rung A"] for ["rung B"] keeps one scope, but its frozen sets still describe a
    rung-A run, so a rung-A re-run would support rung B. A new scope on a ruled kind is a new kind."""
    rig.base(STALE_BOTH)
    table = json.loads((REPO / G.PASS_TABLE).read_text())
    table["exp62_verdict"]["scopes"] = ["rung B"]
    rig.write(G.PASS_TABLE, json.dumps(table))
    rig.head(STALE_BOTH)
    failures, _ = rig.run()
    assert any("exp62_verdict has a complete-run rule, so its scopes ['rung A'] may not change" in f for f in failures)


def test_the_bootstrap_declares_scopes_in_one_note() -> None:
    base = {"exp57_verdict": {"rows": ["T1-12"], "targets": {}, "require": {}}}
    head = {"exp57_verdict": base["exp57_verdict"] | {"scopes": [None]}}
    assert G.scope_change_notes(base, head) == [
        f"{G.PASS_TABLE}: 1 kind(s) declare their first `scopes` (bootstrap): exp57_verdict"
    ]
    assert G.ruled_scope_problems({"exp62_verdict": {}}, {"exp62_verdict": {"scopes": ["rung A"]}}) == []


def test_an_unparsed_base_qualifier_reads_as_a_widening() -> None:
    old, new = _qrow(None), _qrow("rung B")
    old.qualifier_unparsed = True
    assert G.qualifier_widens(old, new)


def test_a_ruled_kinds_entry_may_not_be_deleted() -> None:
    """Delta round: deleting exp62 and re-adding it with ["rung B"] in a later PR would skip the keep-the-scope rule."""
    base = {"exp62_verdict": {"scopes": ["rung A"]}}
    assert any("may not be deleted" in p for p in G.ruled_scope_problems(base, {}))
    assert G.ruled_scope_problems(base, {"exp62_verdict": {"scopes": ["rung A"], "targets": {}}}) == []
    retired = REAL_TABLE["exp62_verdict"] | {"targets": {}}  # the whole retire shape passes the HEAD shape check
    assert G.pass_table_problems({"exp62_verdict": retired}, "HEAD") == []


# ── #1079: the leaked-gate bar within one campaign (owner decision 2026-10-08: the verdict reports, the gate refuses) ──

PRE_1079 = 'PRE_1079_KEYS = frozenset({"10", "10c2", "09", "63"})'


def _as_new_keys(rg: Rig) -> None:
    """The rig's judge treats every campaign as a NEW key (no real campaign is new yet): it emits the bar."""
    _judge_text(rg, PRE_1079, "PRE_1079_KEYS = frozenset()")


def _leaky_attempt_1(rows, data_dir):
    """Attempt 1 committed phases 1-2 ok with a 2-memory store (Exp 10's P0 FAILED), then died in phase 3."""
    sdir = data_dir / rows[0]["session_id"]
    store = _stored(sdir, "aut_hippocampus.json")
    data = json.dumps({"memories": [{"id": "a"}, {"id": "b"}]}).encode()
    store.with_name("aut_hippocampus.json").write_bytes(data)
    if store.name.endswith(".gz"):
        store.unlink()
    rows[0]["files"]["aut_hippocampus.json"] = hashlib.sha256(data).hexdigest()
    rows[-1].update(status="failed", reason="SimRunFailed: planning_failed")


def _clean_attempt_1(rows, _data_dir):
    rows[-1].update(status="failed", reason="SimRunFailed: planning_failed")


def _t11_within(rig: Rig, monkeypatch, *, new_keys=True, record_edit=None, **attempt) -> list[str]:
    """BASE: T1-1 STALE; campaign 10 (a root) as a NEW key when ``new_keys``; its attempts landed (``attempt``: the
    earlier one). HEAD: its verdict moves T1-1 to MAINTAINED."""
    rig.base(STALE_BOTH_ROWS)
    if new_keys:
        _as_new_keys(rig)
        rig.base_sha = rig.commit("every campaign is a new key", BASE_DATE)
    record = o19_attempt(rig, "10", rig.base_sha, monkeypatch=monkeypatch, **attempt)
    assert record["verdict"] == "PASS" and record["attempts"][-1]["k"] >= 2, record["attempts"]
    if record_edit:
        record_edit(record)
    (rig.root / DATA / "rerun_exp10_o19" / "verdict.json").write_text(json.dumps(record, indent=1))
    cite = f"**Evidence:** `{DATA}/rerun_exp10_o19/verdict.json`."
    rig.head(ledger([t1("T1-1", f"**Status: MAINTAINED 2026-10-02**. {cite}")],
                    [t3("T3-9", "**Status: STALE 2026-09-30**.")]))  # fmt: skip
    return rig.run()[0]


def test_a_maintained_after_a_leak_in_an_earlier_attempt_supports_nothing(rig, monkeypatch) -> None:
    failures = _t11_within(rig, monkeypatch, earlier=_leaky_attempt_1)
    assert any("leaked into an earlier attempt of this campaign (#1079)" in f and "P0" in f for f in failures), failures


def test_a_maintained_after_a_clean_earlier_attempt_is_supported(rig, monkeypatch) -> None:
    assert _t11_within(rig, monkeypatch, earlier=_clean_attempt_1) == []


def test_a_rowless_earlier_marker_bars_the_deciding_attempt(rig, monkeypatch) -> None:
    """D1: a start marker whose rows never landed cannot be judged, so it bars."""
    failures = _t11_within(rig, monkeypatch, rowless_first=True)
    assert any("(#1079)" in f and "rowless" in f for f in failures), failures


def test_a_record_that_drops_a_rowless_marker_and_renumbers_is_refused(rig, monkeypatch) -> None:
    """Exec S1: dropping attempt 1's (rowless) start marker and renumbering the deciding attempt to k = 1 would make
    the within-campaign trigger vacuous. The rows the harness stamped still name attempt 2 and its marker, so the
    gate refuses the record; when the rows are forged too, the tags show it (#1168, below)."""

    def renumber(record):
        (_dropped, deciding) = record["apparatus"]["markers"]
        rid = deciding["run_id"]
        deciding.update(k=1, ref=deciding["ref"].replace(f"attempt-2-{rid}", f"attempt-1-{rid}"))
        record["apparatus"]["markers"] = [deciding]
        record["attempts"] = [a | {"k": 1} for a in record["attempts"] if a["run_id"] == rid]
        record["within_campaign_leaks"] = []

    failures = _t11_within(rig, monkeypatch, rowless_first=True, record_edit=renumber)
    assert any("carries attempt_k 2" in f and "not its start marker's (1," in f for f in failures), failures


def test_a_bound_judge_without_the_bar_supports_a_later_attempt_nothing(rig, monkeypatch) -> None:
    """The real judge omits the field for the four pre-#1079 keys: a deciding attempt with k != 1 under such a judge
    (a key put in PRE_1079_KEYS by a later edit) fails closed."""
    failures = _t11_within(rig, monkeypatch, new_keys=False, earlier=_clean_attempt_1)
    assert any("does not compute the within-campaign leaked-gate bar (#1079)" in f for f in failures), failures


def test_a_forged_within_campaign_field_is_a_different_verdict(rig, monkeypatch) -> None:
    failures = _t11_within(rig, monkeypatch, earlier=_leaky_attempt_1,
                           record_edit=lambda r: r.update(within_campaign_leaks=[]))  # fmt: skip
    assert any("gives a different within_campaign_leaks" in f for f in failures), failures


def test_the_within_campaign_prose_is_never_compared(rig, monkeypatch) -> None:
    failures = _t11_within(rig, monkeypatch, earlier=_clean_attempt_1,
                           record_edit=lambda r: r.update(within_campaign_leak_notes=["edited"]))  # fmt: skip
    assert failures == [], failures


def test_a_partial_after_a_leak_in_an_earlier_attempt_supports_nothing(rig, monkeypatch) -> None:
    import gzip

    def no_flinch_incomplete(rows, data_dir):  # all phases ok but C4-invalid (N1), and H1 NOT MET
        sdir = data_dir / rows[0]["session_id"]
        log = gzip.decompress((sdir / "run_log.jsonl.gz").read_bytes()).replace(b"attack_flinch", b"other_reflex")
        (sdir / "run_log.jsonl.gz").write_bytes(gzip.compress(log))
        rows[0]["files"]["run_log.jsonl"] = hashlib.sha256(log).hexdigest()
        rows[0]["served_model"] = {**(rows[0].get("served_model") or {}), "reads": []}

    _as_new_keys(rig)
    rig.base(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    record = o19_attempt(rig, "09", rig.base_sha, monkeypatch=monkeypatch, earlier=no_flinch_incomplete)
    assert record["verdict"] == "PARTIAL" and record["within_campaign_leaks"][0][1] == 1, record
    cite = f"**Evidence:** `{DATA}/rerun_exp09_o19/verdict.json`."
    rig.head(ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")],
                    [t3("T3-9", f"**Status: PARTIAL 2026-10-02** (narrow: H3 not measured). {cite}")]))  # fmt: skip
    failures = rig.run()[0]
    assert any("(#1079)" in f and "H1" in f for f in failures), failures


def test_a_reproduced_after_a_leak_in_an_earlier_attempt_supports_nothing(rig, monkeypatch) -> None:
    """A successor campaign is covered too: its own earlier attempt leaked (campaign 1's closure is clean)."""
    failures = _reproduce(rig, monkeypatch, before_c2=_as_new_keys, c2_attempt={"earlier": _leaky_attempt_1})
    assert any("leaked into an earlier attempt of this campaign (#1079)" in f for f in failures), failures


@pytest.mark.parametrize("rejudged, refused", [
    ({"deciding_attempt": None, "attempts": [{"run_id": "a", "k": 1}, {"run_id": "b", "k": 2}]}, None),
    ({"deciding_attempt": "a", "attempts": [{"run_id": "a", "k": 1}]}, None),  # vacuous: nothing came earlier
    ({"deciding_attempt": "b", "attempts": [{"run_id": "a", "k": 1}, {"run_id": "b", "k": 2}]}, "does not compute"),
    ({"deciding_attempt": "b", "attempts": [{"run_id": "a", "k": 1}, {"run_id": "b", "k": 2}],
      "within_campaign_leaks": []}, None),
    ({"deciding_attempt": "b", "attempts": [{"run_id": "a", "k": 1}, {"run_id": "b", "k": 2}],
      "within_campaign_leaks": [["a", 1, ["P0"]]]}, "FAILED gate leaked"),
    ({"deciding_attempt": "a", "attempts": [{"run_id": "a", "k": True}]}, "does not compute"),  # a bool is not k 1
    ({"deciding_attempt": "a", "attempts": [{"run_id": "z", "k": 1}]}, "does not compute"),  # deciding not listed
])  # fmt: skip
def test_the_within_campaign_rule(rejudged, refused) -> None:
    problems = R.o19_within_campaign_problems({"rejudged": rejudged}, "x")
    assert (problems == []) if refused is None else any(refused in p for p in problems), problems


def test_the_within_campaign_trigger_is_vacuous_for_every_verdict_on_main() -> None:
    """The four pre-#1079 campaigns: ABORT (10, 10c2) or deciding at k = 1 (09, 63), so their bound judges, which do
    not emit the bar, still support exactly what they did. Every later campaign's verdict (Exp 63b onward) carries
    the bar its judge computes (#1079), and on main it is empty: no earlier attempt leaked a failed gate."""
    import o19_verdict

    found = {}
    for path in sorted((REPO / DATA).glob("*/verdict.json")):
        rec = json.loads(path.read_text())
        if R.str_field(rec, "kind") not in R.O19_KINDS:
            continue
        found[rec["experiment"]] = rec.get("deciding_attempt")
        if rec["experiment"] in o19_verdict.PRE_1079_KEYS:
            assert "within_campaign_leaks" not in rec, path
        else:
            assert rec.get("within_campaign_leaks") == [], path
        assert R.o19_within_campaign_problems({"rejudged": rec}, rec["experiment"]) == [], path
    assert set(found) >= o19_verdict.PRE_1079_KEYS == {"10", "10c2", "09", "63"}, found


# ── #1081 item 7: a redaction record retires the campaign (owner decisions 2026-10-04 + 2026-10-08) ─────────────
# BASE: Exp 09's campaign closed with T3-9 PARTIAL citing its verdict. PR 1 lands the record (and T3-9 -> STALE); PR 2,
# with the record on main, changes exactly the listed bytes.

V09 = f"{DATA}/rerun_exp09_o19/verdict.json"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _t39(token: str, cite: str = V09) -> str:
    status = f"**Status: {token} 2026-10-02**" + (" (narrow: H3 not measured)" if token == "PARTIAL" else "")
    evidence = f" **Evidence:** `{cite}`." if cite else ""
    return ledger([t1("T1-1", "**Status: STALE 2026-09-30**.")], [t3("T3-9", f"{status}.{evidence}")])


def _session_files(rig: Rig, exp: str) -> list[str]:
    import o19_verdict as v

    root = rig.root / v.data_dir(exp)
    return sorted(
        p.relative_to(rig.root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.parent != root  # a session file, never the rows file or the closure
    )


def _redacted(path: str) -> bytes:
    return gzip.compress(b"[redacted]\n", mtime=0) if path.endswith(".gz") else b"[redacted]\n"


def _record(rig: Rig, path: str, *, campaign: str = "09", to: bytes | None = b"", rid: str = "redact-1", **kw) -> dict:
    import o19_verdict as v

    after = _redacted(path) if to == b"" else to
    rec = {
        "id": rid,
        "kind": "redaction",
        "campaign": campaign,
        "data_dir": v.data_dir(campaign),
        "paths": [{"path": path, "from_sha256": _sha((rig.root / path).read_bytes()),
                   "to_sha256": None if after is None else _sha(after)}],
        "reason": "a token in a copied console log",
        "ref": "#1081",
        "owner": "dennys246",
        "date": "2026-10-08",
    }  # fmt: skip
    rec.update(kw)
    return rec


def _closed_09(rig: Rig, monkeypatch, *, rows_edit=None) -> None:
    """BASE: campaign 09 closed on main, T3-9 PARTIAL citing its verdict."""
    rig.base(STALE_BOTH_ROWS)
    o19_attempt(rig, "09", rig.base_sha, monkeypatch=monkeypatch, rows_edit=rows_edit)
    rig.base(_t39("PARTIAL"))


def _promote(rig: Rig) -> None:
    rig.base_sha = _git(rig.root, "rev-parse", "HEAD")


def _pr1(rig: Rig, rec: dict, token: str = "STALE", cite: str = V09) -> list[str]:
    rig.write(G.EXCEPTIONS, json.dumps([rec], indent=1))
    rig.head(_t39(token, cite))
    return rig.run()[0]


def _retired_09(rig: Rig, monkeypatch, *, rows_edit=None, pick=0, to: bytes | None = b"") -> tuple[str, dict]:
    """PR 1 landed: the record on main, T3-9 STALE."""
    _closed_09(rig, monkeypatch, rows_edit=rows_edit)
    path = _session_files(rig, "09")[pick]
    rec = _record(rig, path, to=to)
    assert _pr1(rig, rec) == []
    _promote(rig)
    return path, rec


def test_a_redaction_record_lands_with_its_citing_rows_stale(rig, monkeypatch) -> None:
    """PR 1 (owner D2/D3): the record, and every row citing the campaign moved to exactly STALE: clean."""
    _closed_09(rig, monkeypatch)
    assert _pr1(rig, _record(rig, _session_files(rig, "09")[0])) == []


@pytest.mark.parametrize(
    ("token", "cite", "g1"),
    [("PARTIAL", V09, True), ("DORMANT", V09, False), ("PARTIAL", "", False)],
    ids=["stays-partial", "dormant-not-stale", "drops-the-citation"],
)
def test_the_retiring_change_moves_every_citing_row_to_exactly_stale(rig, monkeypatch, token, cite, g1) -> None:
    """G2 (D3), reading the base Evidence too (design pass S1: dropping the citation does not escape); G1 refuses a
    judged row citing a retired campaign at all."""
    _closed_09(rig, monkeypatch)
    failures = _pr1(rig, _record(rig, _session_files(rig, "09")[0]), token=token, cite=cite)
    assert any("T3-9: was PARTIAL on main" in f and "exactly STALE" in f and "(G2" in f for f in failures), failures
    assert any("T3-9: cites" in f and "(G1" in f for f in failures) == g1, failures


def test_a_record_on_main_lets_exactly_the_listed_bytes_change(rig, monkeypatch) -> None:
    """PR 2, the positive control: the listed path changes from main's bytes to exactly to_sha256."""
    path, _ = _retired_09(rig, monkeypatch)
    rig.write(path, _redacted(path))
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []


def test_a_record_on_main_lets_a_listed_path_be_deleted_when_to_is_null(rig, monkeypatch) -> None:
    path, _ = _retired_09(rig, monkeypatch, to=None)
    (rig.root / path).unlink()
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []


def _closed_failures(failures: list[str]) -> list[str]:
    return [f for f in failures if "campaign 09 is closed" in f]


@pytest.mark.parametrize("case", ["other_bytes", "unlisted", "added"])
def test_a_record_on_main_lets_nothing_else_change(rig, monkeypatch, case) -> None:
    """Anything but the listed path's exact from -> to still fails: other bytes, another file, an add."""
    path, _ = _retired_09(rig, monkeypatch)
    if case == "other_bytes":
        rig.write(path, _redacted(path) + b"x")
    elif case == "unlisted":
        other = _session_files(rig, "09")[1]
        rig.write(other, (rig.root / other).read_bytes() + b"\n")
    else:
        rig.write(path.rsplit("/", 1)[0] + "/new.txt", "x\n")
    rig.head(_t39("STALE"))
    assert _closed_failures(rig.run()[0]), rig.run()[0]


@pytest.mark.parametrize("case", ["symlink", "exec-bit"])
def test_a_mode_change_with_the_listed_bytes_is_refused(rig, monkeypatch, case) -> None:
    """The record hashes bytes, not the mode: a symlink whose target string IS the to-bytes, or the redacted bytes
    with the exec bit flipped (100644 -> 100755), is not the listed change (HEAD's mode must be main's)."""
    path, _ = _retired_09(rig, monkeypatch, to=b"elsewhere" if case == "symlink" else b"")
    full = rig.root / path
    if case == "symlink":
        full.unlink()
        os.symlink("elsewhere", full)
    else:
        rig.write(path, _redacted(path))
        full.chmod(0o755)
    rig.head(_t39("STALE"))
    mode = _git(rig.root, "ls-tree", "HEAD", path).split()[0]
    assert mode == ("120000" if case == "symlink" else "100755"), mode
    assert _closed_failures(rig.run()[0]), rig.run()[0]


def test_an_applied_redaction_entry_never_authorizes_again(rig, monkeypatch) -> None:
    """One-shot: once the bytes are to_sha256 on main, the entry's from-bytes are gone."""
    path, _ = _retired_09(rig, monkeypatch)
    rig.write(path, _redacted(path))
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []
    _promote(rig)
    rig.write(path, b"another edit\n")
    rig.head(_t39("STALE"))
    assert _closed_failures(rig.run()[0]), rig.run()[0]


def test_an_entry_authorizes_only_from_its_own_from_bytes(rig, monkeypatch) -> None:
    """Two landed entries for one path, X -> Y and Y -> Z: a jump X -> Z is not the second entry's change (its
    from-bytes are not main's), so it fails; X -> Y passes."""
    _closed_09(rig, monkeypatch)
    path = _session_files(rig, "09")[0]
    first = _record(rig, path)
    y, z = _redacted(path), _redacted(path) + b"z"
    second = _record(rig, path, rid="redact-2", to=z)
    second["paths"][0]["from_sha256"] = _sha(y)
    rig.write(G.EXCEPTIONS, json.dumps([first], indent=1))
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []
    _promote(rig)
    rig.write(G.EXCEPTIONS, json.dumps([first, second], indent=1))
    rig.base(_t39("STALE"))  # landed as on main (its new-record HEAD-bytes check is the landing PR's)
    rig.write(path, z)
    rig.head(_t39("STALE"))
    assert _closed_failures(rig.run()[0]), rig.run()[0]
    rig.write(path, y)
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []


def test_a_record_in_the_same_change_authorizes_no_byte_change(rig, monkeypatch) -> None:
    """D2: only a record already on main authorizes (here also refused as new: its from is not HEAD's bytes)."""
    _closed_09(rig, monkeypatch)
    path = _session_files(rig, "09")[0]
    rec = _record(rig, path)
    rig.write(path, _redacted(path))
    failures = _pr1(rig, rec)
    assert _closed_failures(failures), failures
    assert any("from_sha256 is not its bytes at HEAD" in f for f in failures), failures


def test_a_retired_row_cannot_be_raised_while_it_cites_the_retired_verdict(rig, monkeypatch) -> None:
    """After PR 1: raising T3-9 back to PARTIAL on the retired verdict fails G1, and the row's own judgement refuses
    the verdict as retired (an earn-back cites a NEW experiment's verdict, owner D4)."""
    _retired_09(rig, monkeypatch)
    rig.head(_t39("PARTIAL").replace("2026-10-02", "2026-10-03"))
    failures = rig.run()[0]
    assert any("T3-9: cites" in f and "(G1" in f for f in failures), failures
    assert any(f.startswith(f"T3-9: {V09}: retired by redaction 'redact-1'") for f in failures), failures


def test_g1_reads_every_citation_and_the_by_tests_row_too() -> None:
    """G1 per citation (a new verdict beside the retired one still fails) and on the whole judged class (design pass
    S5: RE-VALIDATED-BY-TESTS included); STALE rows may keep the citation."""
    retired = {f"{DATA}/rerun_exp09_o19": "r1"}
    both = f"**Evidence:** `{DATA}/new_exp/verdict.json`, `{V09}`."
    text = ledger(
        [t1("T1-1", f"**Status: RE-VALIDATED-BY-TESTS 2026-10-02**. **Evidence:** `{V09}`.")],
        [t3("T3-9", f"**Status: PARTIAL 2026-10-02** (narrow: x). {both}"), t3("T3-8", f"**Status: STALE 2026-10-02**. {both}")],
    )  # fmt: skip
    rows, _ = G.L.parse(text)
    problems = G.retired_citation_problems(rows, {}, retired, retired)
    assert sorted(p.split(":")[0] for p in problems) == ["T1-1", "T3-9"], problems


def test_retiring_a_predecessor_retires_its_successors(rig, monkeypatch) -> None:
    """D5: retiring campaign 10 retires 10c2, so a row at REPRODUCED citing 10c2 fails G1 and G2; moved to STALE, the
    retiring change is clean."""
    assert _reproduce(rig, monkeypatch) == []
    _promote(rig)
    rec = _record(rig, _session_files(rig, "10")[0], campaign="10")
    rig.write(G.EXCEPTIONS, json.dumps([rec], indent=1))
    c2 = f"**Evidence:** `{DATA}/rerun_exp10_o19c2/verdict.json`."
    rig.head(
        ledger([t1("T1-1", f"**Status: REPRODUCED 2026-10-02**. {c2}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")])
    )
    failures = rig.run()[0]
    assert any("T1-1: cites" in f and "rerun_exp10_o19c2" in f and "(G1" in f for f in failures), failures
    assert any("T1-1: was REPRODUCED on main" in f and "(G2" in f for f in failures), failures
    rig.head(ledger([t1("T1-1", f"**Status: STALE 2026-10-03**. {c2}")], [t3("T3-9", "**Status: STALE 2026-09-30**.")]))
    assert rig.run()[0] == []
    retired = R.retired_dirs(R.Repo(rig.root), rig.base_sha, [rec])
    assert retired == {f"{DATA}/rerun_exp10_o19": "redact-1", f"{DATA}/rerun_exp10_o19c2": "redact-1"}


def test_a_chain_with_a_retired_member_supports_nothing(rig, monkeypatch) -> None:
    """S3 without a walk in o19_succession_problems: retired_dirs' descendant closure retires 10c2 with campaign 10,
    so 10c2's verdict is refused by _judge_entry before support is read; and a context retiring only the predecessor
    is still refused, by _closure_problems (before the closure's re-judge)."""
    assert _reproduce(rig, monkeypatch) == []
    repo = R.Repo(rig.root)
    rec = _record(rig, _session_files(rig, "10")[0], campaign="10", rid="r1")
    kw = dict(repo=repo, base=rig.base_sha, ref="HEAD", legacy={}, prereg=rig.prereg,
              table=json.loads((REPO / G.PASS_TABLE).read_text()))  # fmt: skip
    closed = R.retired_dirs(repo, rig.base_sha, [rec])
    assert f"{DATA}/rerun_exp10_o19c2" in closed
    j = R.judge_entry(f"{DATA}/rerun_exp10_o19c2/verdict.json", R.Ctx(**kw, retired=closed))
    assert j.status == R.NOT_ESTABLISHED and j.reasons[0].startswith("retired by redaction 'r1'"), j.reasons
    ctx = R.Ctx(**kw, retired={f"{DATA}/rerun_exp10_o19": "r1"})
    j = R.judge_entry(f"{DATA}/rerun_exp10_o19c2/verdict.json", ctx)
    assert j.status == R.ESTABLISHED, j.reasons
    problems = R.o19_succession_problems(j, "REPRODUCED", ctx)
    assert any("campaign 10: its closure is retired by redaction 'r1'" in p for p in problems), problems


def test_a_retired_closure_is_refused_before_its_rejudge(monkeypatch) -> None:
    def boom(*_a, **_k):
        raise AssertionError("judge_o19 ran on a retired closure")

    monkeypatch.setattr(R, "judge_o19", boom)
    ctx = R.Ctx(repo=None, base="b", ref="b", legacy={}, prereg={}, table={},  # type: ignore[arg-type]
                retired={f"{DATA}/rerun_exp10_o19": "r1"})  # fmt: skip
    crec = {"data": f"{DATA}/rerun_exp10_o19/rows.jsonl"}
    got = R._closure_problems(ctx, "10", crec, [], "10c2", {}, {})
    assert isinstance(got, str) and "its closure is retired by redaction 'r1'" in got, got


def test_the_g_a_pin_a_failed_attempts_file_redacted_still_retires_the_verdict(rig, monkeypatch) -> None:
    """G-a: a file no ok row hashes (here an extra console log) re-judges identically after its redaction, so only the
    record (Ctx.retired) makes the verdict support nothing."""

    def console(rg: Rig) -> None:
        import o19_verdict as v

        session = sorted(p for p in (rg.root / v.data_dir("09")).iterdir() if p.is_dir())[0]
        (session / "console.out").write_text("TOKEN=abc123\n")

    _closed_09(rig, monkeypatch, rows_edit=console)
    path = next(p for p in _session_files(rig, "09") if p.endswith("/console.out"))
    rec = _record(rig, path)
    assert _pr1(rig, rec) == []
    _promote(rig)
    rig.write(path, _redacted(path))
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []
    _promote(rig)
    repo = R.Repo(rig.root)
    kw = dict(repo=repo, base=rig.base_sha, ref="HEAD", legacy={}, prereg=rig.prereg,
              table=json.loads((REPO / G.PASS_TABLE).read_text()))  # fmt: skip
    assert R.judge_entry(V09, R.Ctx(**kw, retired={})).status == R.ESTABLISHED  # the redaction alone breaks nothing
    j = R.judge_entry(V09, R.Ctx(**kw, retired=R.retired_dirs(repo, rig.base_sha, [rec])))
    assert j.status == R.NOT_ESTABLISHED and j.reasons[0].startswith("retired by redaction 'redact-1'"), j.reasons


def test_a_verdict_whose_data_is_retired_supports_nothing(rig) -> None:
    """A verdict outside the retired directory whose `data` points into it is refused for that."""
    rig.write(f"{DATA}/rerun_exp09_o19/rows.jsonl", "\n")
    rig.write(
        f"{DATA}/other_verdict.json",
        json.dumps({"record_kind": "verdict", "data": f"{DATA}/rerun_exp09_o19/rows.jsonl"}),
    )
    rig.base(STALE_BOTH_ROWS)
    ctx = _ctx(rig)
    ctx.retired = {f"{DATA}/rerun_exp09_o19": "r1"}
    j = R.judge_entry(f"{DATA}/other_verdict.json", ctx)
    assert any("is retired by redaction 'r1'" in r for r in j.reasons), j.reasons


def test_a_judge_edit_skips_a_retired_verdict(rig, monkeypatch) -> None:
    """G-c: after an ok-row file's redaction the verdict no longer re-judges; a later judge edit is not refused for it
    (it supports nothing), and the gate NOTES the skip."""
    path, _ = _retired_09(rig, monkeypatch)
    rig.write(path, _redacted(path))
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []
    _promote(rig)
    _judge_text(rig, "MAX_ATTEMPTS = 3", "MAX_ATTEMPTS = 3  # x")
    rig.head(_t39("STALE"))
    failures, notes = rig.run()
    assert failures == [], failures
    assert any("retired by redaction 'redact-1'" in n and "not re-judged" in n for n in notes), notes


def test_a_judge_edit_skips_a_verdict_whose_data_is_retired(rig, monkeypatch) -> None:
    """Half B matches judge_verdict: a verdict OUTSIDE the retired directory whose `data` lies in it supports nothing,
    so its redacted rows do not refuse a later judge edit either."""
    path, _ = _retired_09(rig, monkeypatch)
    rig.write(path, _redacted(path))
    rig.head(_t39("STALE"))
    assert rig.run()[0] == []
    rig.write(f"{DATA}/copy_o19/verdict.json", (rig.root / V09).read_bytes())
    rig.base(_t39("STALE"))
    _judge_text(rig, "MAX_ATTEMPTS = 3", "MAX_ATTEMPTS = 3  # x")
    rig.head(_t39("STALE"))
    failures = [f for f in rig.run()[0] if "copy_o19" in f]
    assert failures == [], failures


def _09c2() -> str:
    return (
        'PROTOCOL["09c2"] = {"experiment": "09", "scope": "rerun_exp09_o19c2", "kind": "exp09_verdict",\n'
        '    "prereg": "docs/experiments/protocols/c2.md", "phases": PROTOCOL["09"]["phases"],\n'
        '    "supersedes": {"key": "09", "verdict": "docs/experiments/data/rerun_exp09_o19/verdict.json",\n'
        '                   "verdict_sha256": "0" * 64, "owner_decision": "2026-10-08", "cause_issue": 1}}\n'
        "EXPERIMENTS = frozenset("
    )


def test_a_new_successor_of_a_retired_campaign_is_refused_at_the_table(rig) -> None:
    rig.base(STALE_BOTH_ROWS)
    _judge_text(rig, "EXPERIMENTS = frozenset(", _09c2())
    rig.head(STALE_BOTH_ROWS)
    repo = R.Repo(rig.root)
    retired = {f"{DATA}/rerun_exp09_o19": "r1"}
    assert any("campaign 09c2 supersedes campaign '09', retired by redaction 'r1'" in p
               for p in R.o19_table_problems(repo, rig.base_sha, retired))  # fmt: skip
    assert not any("retired" in p for p in R.o19_table_problems(repo, rig.base_sha, {}))


def test_a_retired_entry_is_frozen_in_the_table(rig) -> None:
    """Design pass S2: an entry a redaction retired (here an unrun successor, retired with its predecessor) is frozen
    like a landed one."""
    _judge_text(rig, "EXPERIMENTS = frozenset(", _09c2())
    rig.base(STALE_BOTH_ROWS)
    _judge_text(rig, '"docs/experiments/protocols/c2.md"', '"docs/experiments/protocols/c2b.md"')
    rig.head(STALE_BOTH_ROWS)
    repo = R.Repo(rig.root)
    retired = {f"{DATA}/rerun_exp09_o19": "r1", f"{DATA}/rerun_exp09_o19c2": "r1"}
    assert any("campaign 09c2 is frozen" in p for p in R.o19_table_problems(repo, rig.base_sha, retired))
    assert not any("09c2 is frozen" in p for p in R.o19_table_problems(repo, rig.base_sha, {}))


def test_a_landed_successor_is_not_refused_when_its_predecessor_retires(rig) -> None:
    """A landed `supersedes` is frozen, so a retirement after it never bricks a later judge edit."""
    rig.base(STALE_BOTH_ROWS)
    _judge_text(rig, "MAX_ATTEMPTS = 3", "MAX_ATTEMPTS = 3  # x")
    rig.head(STALE_BOTH_ROWS)
    assert R.o19_table_problems(R.Repo(rig.root), rig.base_sha, {f"{DATA}/rerun_exp10_o19": "r1"}) == []


def _small_rig(rig: Rig, *, verdict: bool = True) -> str:
    """BASE: campaign 09's directory with a session file, its rows file and (``verdict``) its closure; no attempt."""
    import o19_verdict as v

    d = v.data_dir("09")
    rig.write(f"{d}/s1/console.out", "TOKEN=abc\n")
    rig.write(f"{d}/s1/other.txt", "x\n")
    rig.write(v.rows_path("09"), "\n")
    if verdict:
        rig.write(f"{d}/verdict.json", "{}\n")
    rig.write(f"{DATA}/rerun_exp63/s/x.txt", "x\n")
    os.symlink("console.out", rig.root / d / "s1" / "link.out")
    rig.base(STALE_BOTH_ROWS)
    return d


def test_a_record_naming_a_campaign_closes_its_directory(rig) -> None:
    """G-d: a directory a base record names stays frozen even without its verdict.json."""
    d = _small_rig(rig, verdict=False)
    rec = _record(rig, f"{d}/s1/console.out")
    rig.write(G.EXCEPTIONS, json.dumps([rec]))
    rig.base(STALE_BOTH_ROWS)
    rig.write(f"{d}/s1/other.txt", "y\n")
    rig.head(STALE_BOTH_ROWS)
    assert _closed_failures(rig.run()[0]), rig.run()[0]


def test_a_redaction_record_is_append_only() -> None:
    rec = {"id": "r1", "kind": "redaction", "paths": []}
    assert any("append-only" in p for p in G.exceptions_problems([rec], [{**rec, "reason": "x"}]))
    assert any("append-only" in p for p in G.exceptions_problems([rec], []))


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        (lambda r, d: r.update(campaign="99"), "is not in the merge-base campaign table"),
        (lambda r, d: r.update(campaign="63", data_dir=f"{DATA}/rerun_exp63",
                               paths=[{**r["paths"][0], "path": f"{DATA}/rerun_exp63/s/x.txt"}]), "not campaign 63's"),
        (lambda r, d: r["paths"][0].update(path=f"{DATA}/rerun_exp10_o19/s1/console.out"), "is not a plain path under"),
        (lambda r, d: r["paths"][0].update(path=f"{d}/s1/../s1/console.out"), "is not a plain path under"),
        (lambda r, d: r["paths"].append(dict(r["paths"][0])), "is listed twice"),
        (lambda r, d: r.update(paths=[]), "non-empty list"),
        (lambda r, d: r.update(extra="x"), "must carry exactly"),
        (lambda r, d: r.pop("ref"), "must carry exactly"),
        (lambda r, d: r.update(ref=""), "lacks a required field"),
        (lambda r, d: r["paths"][0].update(from_sha256="0" * 64), "from_sha256 is not its bytes at HEAD"),
        (lambda r, d: r["paths"][0].update(from_sha256="xyz"), "not a SHA-256"),
        (lambda r, d: r["paths"][0].update(to_sha256=r["paths"][0]["from_sha256"]), "equals to_sha256"),
        (lambda r, d: r["paths"][0].update(path=f"{d}/s1/link.out"), "not a regular file at HEAD"),
        (lambda r, d: r["paths"][0].update(path=f"{d}/verdict.json"), "may not list the campaign's verdict.json"),
        (lambda r, d: r["paths"][0].update(path=f"{d}/rows.jsonl"), "may not list the campaign's rows file"),
        (lambda r, d: r.update(data_dir=f"{d}/s1"), "is not campaign 09's data directory"),
    ],
)  # fmt: skip
def test_a_malformed_redaction_record_is_refused(rig, edit, why) -> None:
    d = _small_rig(rig)
    rec = _record(rig, f"{d}/s1/console.out")
    assert G.exceptions_problems([], [rec], G.Repo(rig.root), rig.base_sha) == []  # the control
    edit(rec, d)
    problems = G.exceptions_problems([], [rec], G.Repo(rig.root), rig.base_sha)
    assert any(why in p for p in problems), problems


def test_an_open_campaigns_record_is_refused(rig) -> None:
    d = _small_rig(rig, verdict=False)
    problems = G.exceptions_problems([], [_record(rig, f"{d}/s1/console.out")], G.Repo(rig.root), rig.base_sha)
    assert any("is not closed at the merge-base" in p for p in problems), problems


def test_a_landed_record_is_checked_for_structure_only(rig) -> None:
    """S4: a record on main whose from no longer matches HEAD (it was applied) never fails a later change."""
    d = _small_rig(rig)
    rec = _record(rig, f"{d}/s1/console.out")
    rec["paths"][0]["from_sha256"] = "0" * 64
    assert G.exceptions_problems([rec], [rec], G.Repo(rig.root), rig.base_sha) == []
    assert any(
        "needs" in p or "no repository" in p for p in G.exceptions_problems([], [_record(rig, f"{d}/s1/console.out")])
    )


def test_a_new_record_may_not_relist_another_records_from_bytes(rig) -> None:
    d = _small_rig(rig)
    first = _record(rig, f"{d}/s1/console.out")
    second = _record(rig, f"{d}/s1/console.out", rid="redact-2", to=b"other\n")
    problems = G.exceptions_problems([first], [first, second], G.Repo(rig.root), rig.base_sha)
    assert any("'redact-2' lists" in p and "'redact-1' already lists" in p for p in problems), problems


def test_an_unreadable_merge_base_judge_fails_closed_only_with_records(rig) -> None:
    d = _small_rig(rig)
    rig.write(R.O19_JUDGE, "raise ValueError('broken')\n")
    rig.base(STALE_BOTH_ROWS)
    ctx = R.Ctx(repo=R.Repo(rig.root), base=rig.base_sha, ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    rec = _record(rig, f"{d}/s1/console.out")
    assert any("fail closed" in p for p in R.o19_closed_data_problems(ctx, set(), base_redactions=[rec],
                                                                     head_redactions=[]))  # fmt: skip
    assert any("fail closed" in p for p in R.o19_closed_data_problems(ctx, set(), base_redactions=[],
                                                                     head_redactions=[rec]))  # fmt: skip
    assert R.o19_closed_data_problems(ctx, set(), base_redactions=[], head_redactions=[]) == []
    # retirement still holds without the judge (design pass S2: data_dir is read without it)
    assert R.retired_dirs(ctx.repo, rig.base_sha, [rec]) == {d: "redact-1"}


def test_a_malformed_record_still_retires(rig, monkeypatch) -> None:
    """Fail closed: a record that fails the shape check still retires (its data_dir string, and its campaign's
    merge-base directory), so the retiring change still owes the forced STALE (G2) beside the shape failure."""
    d = _small_rig(rig)
    repo = R.Repo(rig.root)
    assert R.retired_dirs(repo, rig.base_sha, [{"kind": "redaction", "id": "r1", "data_dir": f"{d}/"}]) == {d: "r1"}
    assert R.retired_dirs(repo, rig.base_sha, [{"kind": "redaction", "campaign": "09", "data_dir": 5}]) == {d: "None"}


def test_a_malformed_record_in_the_retiring_change_still_forces_stale(rig, monkeypatch) -> None:
    _closed_09(rig, monkeypatch)
    rec = _record(rig, _session_files(rig, "09")[0])
    rec["extra"] = "x"
    failures = _pr1(rig, rec, token="PARTIAL")
    assert any("must carry exactly" in f for f in failures), failures
    assert any("T3-9: was PARTIAL on main" in f and "(G2" in f for f in failures), failures


def test_a_judge_that_cannot_place_its_own_campaign_fails_the_freeze_loudly(rig) -> None:
    """A merge-base judge whose rows_path raises for a key of its own table is a GateError on the freeze path (a None
    there would read as "not closed" and pass the edit); retirement still holds by the record's data_dir."""
    d = _small_rig(rig)
    _judge_text(rig, "def data_dir(exp: str) -> str:\n", "def data_dir(exp: str) -> str:\n    assert exp != '09'\n")
    rig.base(STALE_BOTH_ROWS)
    rig.write(f"{d}/s1/other.txt", "y\n")
    rig.head(STALE_BOTH_ROWS)
    ctx = R.Ctx(repo=R.Repo(rig.root), base=rig.base_sha, ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    with pytest.raises(R.GateError, match="cannot place campaign 09"):
        R.o19_closed_data_problems(ctx, {f"{d}/s1/other.txt"}, base_redactions=[], head_redactions=[])
    with pytest.raises(R.GateError, match="cannot place campaign 09"):
        rig.run()
    rec = _record(rig, f"{d}/s1/console.out")
    assert R.retired_dirs(ctx.repo, rig.base_sha, [rec]) == {d: "redact-1"}


def test_the_other_exceptions_readers_ignore_a_redaction_record(rig) -> None:
    """Wire map: lint_ledger_format's superseded clauses and the prereg lint's clauses filter by kind."""
    import lint_ledger_format as F

    d = _small_rig(rig)
    rec = _record(rig, f"{d}/s1/console.out")
    rig.write(G.EXCEPTIONS, json.dumps([rec]))
    rig.base(STALE_BOTH_ROWS)
    row = G.L.parse(STALE_BOTH_ROWS)[0][0]
    assert F.superseded_clause([rec], row, None) is None
    assert G.P.active_prereg_exceptions(rig.root, rig.base_sha) == ({}, [])
    assert G.active_exceptions([rec], row, None) == []


def test_the_retired_field_is_required() -> None:
    """A Ctx that forgot the retired set is a TypeError, never a silent no-op."""
    with pytest.raises(TypeError, match="retired"):
        R.Ctx(repo=None, base="b", ref="b", legacy={}, prereg={}, table={})  # type: ignore[call-arg,arg-type]


def test_the_real_exceptions_file_retires_nothing() -> None:
    """Landing changes no verdict: main's exceptions file holds no redaction record."""
    assert G.redaction_records(json.loads((REPO / G.EXCEPTIONS).read_text())) == []


# ── #1037: fail-closed review NITs ──────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("exc", "code"), [(TypeError("t"), True), (KeyError("k"), True), (ValueError("v"), False)])
def test_a_judge_code_error_is_a_field_not_a_reason_prefix(rig, monkeypatch, exc, code) -> None:
    """#1037: unjudged() matched the reason text; a record whose own bytes say "malformed: TypeError:" would read as
    a gate defect. The field is set where the exception is caught."""
    rig.base(STALE_BOTH)

    def boom(path, ctx, j):
        raise exc

    monkeypatch.setattr(R, "_judge_entry", boom)
    assert R.unjudged(R.judge_entry(f"{DATA}/x.json", _ctx(rig))) is code
    j = R.Judgement(path="x")
    j.fail("malformed: TypeError: a reason, not a raise")
    assert not R.unjudged(j)


def test_a_legacy_key_naming_a_directory_says_so(rig, monkeypatch) -> None:
    monkeypatch.setattr(G, "M1A_CUTOFF", 4_000_000_000)
    rig.base(STALE_BOTH)
    rig.write(G.LEGACY_SNAPSHOT, json.dumps({DATA: "0" * 64}))  # removing keys is allowed; this one names a dir
    rig.head(STALE_BOTH)
    assert any(f"{DATA} is a directory, not a file" in f for f in rig.run()[0])


def test_entering_by_tests_from_an_unparsed_base_status_names_it(rig) -> None:
    rig.write("tests/unit/test_x.py", "def test_x():\n    pass\n")
    stale = [t3("T3-9", "**Status: STALE 2026-09-30**.")]
    rig.base(ledger([t1("T1-2", "Status: garbled.")], stale))
    rig.head(
        ledger(
            [t1("T1-2", "**Status: RE-VALIDATED-BY-TESTS 2026-10-02**. **Evidence:** `tests/unit/test_x.py`.")], stale
        )
    )
    _, notes = rig.run()
    assert any("T1-2: enters RE-VALIDATED-BY-TESTS from an unparsed status" in n for n in notes), notes


def test_the_gate_refuses_removing_an_obliges_block_from_main(rig) -> None:
    """Wired, not just written: `gate()` runs `obliges_change_problems` against the merge-base pass table."""
    rig.base(STALE_BOTH)
    table = json.loads((rig.root / G.PASS_TABLE).read_text())
    assert "obliges" in table["b1_verdict"]
    table["b1_verdict"] = {k: v for k, v in table["b1_verdict"].items() if k != "obliges"}
    rig.write(G.PASS_TABLE, json.dumps(table))
    rig.head(STALE_BOTH.replace("claim T1-1", "claim T1-1 reworded"))
    failures, _ = rig.run()
    assert any("`obliges` block on main may not be removed" in f for f in failures), failures


RELEASE_CLAUSE = {
    "id": "release-1.3.2-T1-1",
    "kind": "release",
    "row": "T1-1",
    "status": "STALE",
    "release": "1.3.2",
    "owner": "owner",
    "reason": "re-scoped",
    "ref": "docs/plans/roadmap_1_3_x.md",
    "date": "2026-10-14",
}


def _release_problems(rig: Rig, clause: dict, base_list=()) -> list[str]:
    rig.write(G.EXCEPTIONS, json.dumps([*base_list, clause]))
    rig.head(STALE_BOTH)
    return G.exceptions_problems(list(base_list), [*base_list, clause], G.Repo(rig.root), rig.base_sha)


def test_a_release_exception_is_a_known_kind(rig) -> None:
    """M25: an owner's 'this Stale row does not block release X' is a committed, machine-readable clause."""
    rig.base(STALE_BOTH)
    assert _release_problems(rig, RELEASE_CLAUSE) == []


@pytest.mark.parametrize(
    "edit, why",
    [
        ({"row": "T1-01"}, "which the ledger does not have"),
        ({"status": "BROKEN"}, "names status BROKEN but T1-1 is STALE"),
    ],
)
def test_a_new_release_exception_names_a_row_that_holds_its_status(rig, edit, why) -> None:
    rig.base(STALE_BOTH)
    problems = _release_problems(rig, {**RELEASE_CLAUSE, **edit})
    assert any(why in p for p in problems), problems


def test_a_release_exception_on_main_is_checked_for_shape_only(rig) -> None:
    """Its row may since have moved; the clause is then inert for the release check, never a failure of every PR."""
    rig.base(STALE_BOTH)
    gone = {**RELEASE_CLAUSE, "row": "T1-7"}
    assert G.exceptions_problems([gone], [gone], G.Repo(rig.root), rig.base_sha) == []


def test_a_new_release_exception_without_a_repo_is_refused() -> None:
    problems = G.exceptions_problems([], [RELEASE_CLAUSE])
    assert any("cannot be checked against the ledger" in p for p in problems), problems


@pytest.mark.parametrize(
    "edit, why",
    [
        ({"ref": ""}, "lacks a required field: ref"),
        ({"release": None}, "lacks a required field: release"),
        ({"status": 3}, "lacks a required field: status"),
        ({"status": "PARTIAL"}, "only STALE/BROKEN block a release"),
        ({"release": "1.3"}, "not one X.Y.Z version"),
        ({"release": "1.3.x"}, "not one X.Y.Z version"),
        ({"also_covers": "1.3.3"}, "fields outside the form: also_covers"),
    ],
)
def test_a_release_exception_names_one_row_status_and_version(edit, why) -> None:
    problem = G.release_exception_problem({**RELEASE_CLAUSE, **edit})
    assert problem and why in problem, problem
    assert G.release_exception_problem(RELEASE_CLAUSE) is None


def test_a_release_exception_moves_no_row() -> None:
    """It is not a ledger clause: it never supplies support for a status change."""
    row = G.L.Row(id="T1-1", table="Tier 1", line=1, cells={}, token="STALE", date="2026-09-30")
    assert G.active_exceptions([RELEASE_CLAUSE], row, row) == []
    as_ledger = {
        **RELEASE_CLAUSE,
        "kind": "ledger",
        "to": "STALE",
        "to_date": "2026-09-30",
        "path": "p",
        "from": "STALE",
    }
    assert G.active_exceptions([as_ledger], row, row), "positive control: a ledger clause for the same row acts"


# ── #1220: the row-level apparatus check is judged beside provenance.allow_dirty ─────────────────────────────


def _arc(problem=None, *, gated=True, allow_dirty=None) -> dict:
    return {
        "gated": gated,
        "problem": problem,
        "allow_dirty": problem is not None if allow_dirty is None else allow_dirty,
    }


def _judge_rows(rig: Rig, name: str, make_row) -> R.Judgement:
    rig.base(STALE_BOTH)  # sets rig.base_sha, which _row/_prov read: build the row after it
    rig.write(f"{DATA}/{name}.jsonl", json.dumps(make_row()) + "\n")
    rig.commit(name, HEAD_DATE)
    return _judge(rig, f"{DATA}/{name}.jsonl")


def test_a_waived_apparatus_check_without_the_provenance_waiver_fails(rig) -> None:
    j = _judge_rows(rig, "w1", lambda: _row(rig, apparatus_record_check=_arc("not committed on main")))
    assert j.status == G.NOT_ESTABLISHED and any("disagree" in r for r in j.reasons), j.reasons


def test_a_provenance_waiver_without_the_apparatus_waiver_fails(rig) -> None:
    j = _judge_rows(
        rig, "w2", lambda: _row(rig, provenance=_prov(rig, allow_dirty=True), apparatus_record_check=_arc())
    )
    assert j.status == G.NOT_ESTABLISHED and any("disagree" in r for r in j.reasons), j.reasons


@pytest.mark.parametrize("arc", [{"gated": True}, "yes", _arc(allow_dirty=True), _arc("", allow_dirty=True)])
def test_a_malformed_apparatus_check_fails(rig, arc) -> None:
    j = _judge_rows(rig, "w3", lambda: _row(rig, apparatus_record_check=arc))
    assert j.status == G.NOT_ESTABLISHED, j.reasons


def test_an_ungated_apparatus_check_in_the_data_dir_fails(rig) -> None:
    j = _judge_rows(rig, "w4", lambda: _row(rig, apparatus_record_check=_arc(gated=False)))
    assert j.status == G.NOT_ESTABLISHED and any("gated" in r for r in j.reasons), j.reasons


@pytest.mark.parametrize("value", ["true", 1, None, "false", 0])
def test_a_non_bool_allow_dirty_fails(rig, value) -> None:
    j = _judge_rows(rig, "w5", lambda: _row(rig, provenance=_prov(rig, allow_dirty=value)))
    assert j.status == G.NOT_ESTABLISHED and any("allow_dirty" in r for r in j.reasons), j.reasons


def test_a_matched_apparatus_waiver_is_an_allowance(rig) -> None:
    j = _judge_rows(
        rig,
        "w6",
        lambda: _row(
            rig, provenance=_prov(rig, allow_dirty=True), apparatus_record_check=_arc("not committed on main")
        ),
    )
    assert j.status == G.ESTABLISHED and j.allowed_dirty, j.reasons


def test_a_clean_apparatus_check_is_clean_support(rig) -> None:
    j = _judge_rows(rig, "w7", lambda: _row(rig, apparatus_record_check=_arc()))
    assert j.status == G.ESTABLISHED and not j.allowed_dirty, j.reasons


# ── #1168: the gate re-checks a campaign's rows history and start markers ─────────────────────────────────

O19_09 = f"{DATA}/rerun_exp09_o19"
FORGED = "refs/tags/o19/09/attempt-2-" + "e" * 32


def _retag(
    rig: Rig, record: dict, commit: str | None = None, *, start: int | None = None, annotated: bool = True
) -> None:
    """Replace the record's one start marker in this clone, leaving the record as it was."""
    m = record["apparatus"]["markers"][0]
    name = m["ref"].removeprefix("refs/tags/")
    _git(rig.root, "tag", "-d", name)
    if annotated:
        rig.mark(m["ref"], commit or m["peeled"], int(start or m["tagger_date"]))
    else:
        _git(rig.root, "tag", name, commit or m["peeled"])


def _drop_tag(rig: Rig, record: dict) -> None:
    _git(rig.root, "tag", "-d", record["apparatus"]["markers"][0]["ref"].removeprefix("refs/tags/"))


@pytest.mark.parametrize(
    "tamper, expected",
    [
        (_drop_tag, "is not a tag in this clone (fetch: git fetch --prune --force"),
        (lambda rig, r: rig.mark(FORGED, r["apparatus"]["markers"][0]["peeled"], 1), "a start marker the verdict does not record"),
        (lambda rig, r: rig.mark("refs/tags/o19/09/deep/er", r["apparatus"]["markers"][0]["peeled"], 1), "does not record"),
        (lambda rig, r: _retag(rig, r, annotated=False), "not an annotated tag on a commit"),
        (lambda rig, r: _retag(rig, r, start=1_000_000_000), "not the tag object and commit"),
        (lambda rig, r: _retag(rig, r, _git(rig.root, "rev-parse", "HEAD")), "not the tag object and commit"),
    ],
)  # fmt: skip
def test_the_start_markers_are_the_tags_in_this_clone(rig, monkeypatch, tamper, expected) -> None:
    record = _t39_move(rig, monkeypatch)
    assert rig.run()[0] == []
    tamper(rig, record)
    failures = rig.run()[0]
    assert any(expected in f for f in failures), failures


def test_another_campaigns_tags_are_not_this_ones(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch)
    rig.mark("refs/tags/o19/09b/attempt-1-" + "e" * 32, rig.base_sha, 1)
    assert rig.run()[0] == []


def test_a_forged_marker_date_is_refused(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch, verdict_edit=lambda r: r["apparatus"]["markers"][0].update(tagger_date=1.0))
    failures = rig.run()[0]
    assert any("is dated" in f and "not 1.0" in f for f in failures), failures


def test_an_attempt_that_starts_before_its_marker_is_refused(rig, monkeypatch) -> None:
    def late(record):
        _retag(rig, record, start=4_000_000_000)
        m = record["apparatus"]["markers"][0]
        m.update(object=_git(rig.root, "rev-parse", m["ref"]), tagger_date=4_000_000_000.0)

    _t39_move(rig, monkeypatch, verdict_edit=late)
    failures = rig.run()[0]
    assert any("precedes its own marker" in f for f in failures), failures


def test_an_attempt_not_on_main_before_the_next_marker_is_refused(rig, monkeypatch) -> None:
    def early(record):
        m = record["apparatus"]["markers"][1]
        _git(rig.root, "tag", "-d", m["ref"].removeprefix("refs/tags/"))
        m.update(rig.mark(m["ref"], m["peeled"], 1_000_000_000))  # long before attempt 1's rows landed

    failures = _t11_within(rig, monkeypatch, earlier=_clean_attempt_1, record_edit=early)
    assert any("attempt 1's rows were not on main before attempt 2's marker" in f for f in failures), failures


def _rewritten_history(rig: Rig, monkeypatch) -> None:
    """Main once held other rows at the campaign's path: a bad attempt, edited away before the verdict."""

    def rewrite(rg: Rig) -> None:
        path = rg.root / O19_09 / "rows.jsonl"
        kept = path.read_bytes()
        path.write_text(json.dumps({"status": "failed", "provenance": {"harness_run_id": "e" * 32}}) + "\n")
        rg.commit("an earlier version of the rows", BASE_DATE)
        path.write_bytes(kept)

    _t39_move(rig, monkeypatch, rows_edit=rewrite)


def test_a_rows_file_rewritten_on_main_is_refused(rig, monkeypatch) -> None:
    _rewritten_history(rig, monkeypatch)
    failures = rig.run()[0]
    assert any("the rows file was rewritten on main" in f for f in failures), failures


def test_a_replace_ref_cannot_hide_a_rewrite(rig, monkeypatch) -> None:
    _rewritten_history(rig, monkeypatch)
    _git(rig.root, "replace", "--graft", rig.base_sha)  # the landing commit, with its parents hidden
    assert "earlier version" not in _git(rig.root, "log", "--format=%s", rig.base_sha)
    failures = rig.run()[0]  # every git call of the gate must see the real parents, its ancestry checks included
    assert any("the rows file was rewritten on main" in f for f in failures), failures
    assert "GIT_NO_REPLACE_OBJECTS" not in os.environ and "GIT_GRAFT_FILE" not in os.environ


def test_a_grafts_file_cannot_hide_a_rewrite(rig, monkeypatch) -> None:
    _rewritten_history(rig, monkeypatch)
    grafts = rig.root / ".git" / "info" / "grafts"
    grafts.parent.mkdir(exist_ok=True)
    grafts.write_text(f"{rig.base_sha}\n")
    assert "earlier version" not in _git(rig.root, "log", "--format=%s", rig.base_sha)
    failures = rig.run()[0]
    assert any("the rows file was rewritten on main" in f for f in failures), failures


def _two_branch_rows(root: Path) -> tuple[Path, str]:
    """A repository whose main holds one row and a branch of it, with a second row then landed on main."""
    _git(root, "init", "-q", "-b", "main")
    rows = root / "rows.jsonl"
    rows.write_text("{}\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "one row", date=BASE_DATE)
    _git(root, "branch", "old")
    rows.write_text("{}\n{}\n")
    _git(root, "commit", "-q", "-am", "two rows", date=BASE_DATE)
    return rows, _git(root, "rev-parse", "HEAD")


def test_a_merge_that_takes_the_older_rows_is_a_rewrite(tmp_path) -> None:
    """git's default history walk follows the parent whose file is the same, and would never show the dropped row."""
    rows, landed = _two_branch_rows(tmp_path)
    tree = _git(tmp_path, "rev-parse", "old^{tree}")
    merge = _git(tmp_path, "commit-tree", tree, "-p", landed, "-p", "old", "-m", "merge", date=BASE_DATE)
    versions = R._rows_versions(R.Repo(tmp_path), merge, rows.name)
    assert len(versions) == 3
    assert "rewritten on main" in R._rows_history_problems(versions, versions[-1][0])[0]


def test_a_rows_file_deleted_and_restored_is_refused(tmp_path) -> None:
    rows, _ = _two_branch_rows(tmp_path)
    kept = rows.read_text()
    rows.unlink()
    _git(tmp_path, "commit", "-q", "-am", "gone", date=BASE_DATE)
    rows.write_text(kept)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "back", date=BASE_DATE)
    with pytest.raises(R.GateError):
        R._rows_versions(R.Repo(tmp_path), "HEAD", rows.name)


def test_every_committed_campaigns_record_holds() -> None:
    """#1168 on the REAL evidence. Needs full history and the ``o19`` tags: CI's unit-tests job has both."""
    repo = R.Repo(REPO)
    if repo.is_shallow() or not repo.git("tag", "-l", "o19/*").strip():
        pytest.skip("this clone has no full history or no o19 tags")
    ctx = R.Ctx(repo=repo, base="HEAD", ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    seen = []
    for path in sorted((REPO / DATA).glob("*/verdict.json")):
        rec = json.loads(path.read_text())
        if rec.get("kind") in R.O19_KINDS:
            rows = R.json_lines(repo.blob("HEAD", rec["data"]))
            assert R.campaign_record_problems(rec, rows, rec["data"], ctx) == [], path
            seen.append(rec["experiment"])
    assert {"09", "10", "10c2", "63", "63b", "63c"} <= set(seen)


def test_rows_appended_after_the_verdict_are_refused(rig, monkeypatch) -> None:
    record = _t39_move(rig, monkeypatch)
    ctx = _ctx(rig)
    raw = R.Repo(rig.root).blob(rig.base_sha, record["data"])
    versions = [("a" * 40, 1, raw), ("b" * 40, 2, raw + b"{}\n")]
    assert R._rows_history_problems(versions[:1], record["data_sha256"]) == []
    assert "no longer the bytes judged" in R._rows_history_problems(versions, record["data_sha256"])[0]
    assert R._rows_history_problems([], record["data_sha256"]) == ["the rows file has no history on main"]
    assert R.campaign_record_problems(record, R.json_lines(raw), record["data"], ctx) == []


def test_a_git_error_fails_and_never_skips(rig, monkeypatch) -> None:
    _t39_move(rig, monkeypatch)
    monkeypatch.setattr(R, "_campaign_git", _raise_git)
    failures = rig.run()[0]
    assert any("history or markers do not hold: cannot be read (GitUnavailable" in f for f in failures), failures


def test_a_shallow_clone_is_refused(rig, monkeypatch) -> None:
    record = _t39_move(rig, monkeypatch)
    monkeypatch.setattr(R.Repo, "is_shallow", lambda self: True)
    rows = R.json_lines((rig.root / record["data"]).read_bytes())
    assert "shallow" in R.campaign_record_problems(record, rows, record["data"], _ctx(rig))[0]


def _raise_git(*_a, **_k):
    raise R._lint_git.GitUnavailable("git is gone")


def test_a_missing_tag_does_not_switch_off_the_evidence_ratchet(rig, monkeypatch) -> None:
    """The base record cannot be judged without its tag: it must read as unjudged, never as merely not established."""
    record = _t39_move(rig, monkeypatch)
    path = f"{O19_09}/verdict.json"
    assert R.judge_entry(path, _ctx(rig)).status == R.ESTABLISHED
    _drop_tag(rig, record)
    j = R.judge_entry(path, _ctx(rig))
    assert j.status == R.NOT_ESTABLISHED and R.unjudged(j), j.reasons
