"""B4 prerequisite 7b-1, code review round 1 folds (approach note §14.10): the gate side.

The amendment checks run against a real scratch git repo; the rest replace the git- and ledger-backed reads.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = REPO / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_fence as F  # noqa: E402
import _b4_order as O  # noqa: E402
import _evidence_b4 as E  # noqa: E402
import _evidence_records as R  # noqa: E402
import lint_evidence_gate as G  # noqa: E402

TABLE = json.loads((REPO / "docs/experiments/evidence_pass_table.json").read_text())


# ─── the merge-base pass table (review BLOCKER, wire B1) ─────────────────────────────────────────────────────


def test_a_merge_base_table_from_before_7b_may_lack_the_candidates() -> None:
    old = json.loads(json.dumps(TABLE))
    del old["b4_pilot_verdict"]["complete"]["candidates"]
    del old["b4_engagement_report"]
    assert G.pass_table_problems(old, "the merge-base", at_base=True) == []
    assert any("candidates" in p for p in G.pass_table_problems(old, "HEAD"))  # HEAD must carry them
    assert G.pass_table_problems(TABLE, "HEAD") == []


def test_the_real_merge_base_table_passes_at_base() -> None:
    """The table on origin/main, as the CI lint job reads it at the merge-base."""
    done = subprocess.run(
        ["git", "show", f"origin/main:{G.PASS_TABLE}"], cwd=REPO, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        pytest.skip("no origin/main in this checkout")
    assert G.pass_table_problems(json.loads(done.stdout), "the merge-base", at_base=True) == []


@pytest.mark.parametrize("bad", [["m", "m"], [""], "m", [1]])
def test_the_candidates_shape(bad: Any) -> None:
    complete = {**TABLE["b4_pilot_verdict"]["complete"], "candidates": bad}
    assert "candidates" in (G.b4_complete_problem(complete, TABLE["b4_pilot_verdict"]["values"]) or "")


def test_values_must_sit_inside_the_phases_set() -> None:
    complete = TABLE["b4_engagement_report"]["complete"]
    assert G.b4_complete_problem(complete, ["ENGAGEMENT_REPORTED"]) is None
    assert "must sit inside" in (G.b4_complete_problem(complete, ["FLOORS_BEATEN"]) or "")


# ─── amendments frozen since they first appeared (review: wire S3, architecture S4; decision 30) ─────────────

HEADER = "**Amendment {n} — 2026-12-21, PRE-DATA{scope}**\n\n"
LINE = "B4 candidates (machine-readable): `{c}`\n"


class GitRig:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.t = 1_800_000_000
        root.mkdir(parents=True, exist_ok=True)
        self._git("init", "-q", "-b", "main")

    def _git(self, *args: str) -> str:
        env = {**os.environ, "GIT_AUTHOR_DATE": f"{self.t} +0000", "GIT_COMMITTER_DATE": f"{self.t} +0000"}
        return subprocess.run(
            ["git", "-c", "commit.gpgsign=false", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def commit(self, prereg: str) -> int:
        self.t += 100
        path = self.root / E.PREREG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(prereg)
        self._git("add", "-A")
        self._git("commit", "-q", "-m", f"c{self.t}")
        return self.t


def _amend(n: int, body: str, scope: str = "") -> str:
    return HEADER.format(n=n, scope=scope) + body + "\n"


@pytest.fixture
def rig(tmp_path: Path) -> GitRig:
    return GitRig(tmp_path)


def test_an_amendment_edited_after_it_first_appeared_is_not_frozen(rig: GitRig) -> None:
    one = _amend(1, LINE.format(c="[]"))
    t1 = rig.commit("# prereg\n\n" + one)
    t2 = rig.commit("# prereg\n\n" + one + _amend(2, "sha aaaa", ", for `b4_c.jsonl`"))
    rig.commit("# prereg\n\n" + one + _amend(2, "sha aaaa bbbb", ", for `b4_c.jsonl`"))  # an in-place edit
    frozen = E.frozen_amendments(R.Repo(rig.root), "main")
    assert frozen[1][0] == t1 and 2 not in frozen
    assert t2 > t1


def test_an_amendment_removed_and_restored_is_not_frozen(rig: GitRig) -> None:
    one = _amend(1, LINE.format(c="[]"))
    rig.commit("# prereg\n\n" + one)
    rig.commit("# prereg\n")
    rig.commit("# prereg\n\n" + one)
    assert 1 not in E.frozen_amendments(R.Repo(rig.root), "main")


def test_a_bold_mention_in_prose_is_not_an_amendment_header() -> None:
    text = "See **Amendment 2** below.\n\n" + _amend(1, "one") + _amend(2, "two")
    assert E._amendment_text(text, 2).startswith("**Amendment 2 — ")
    assert E._amendment_text(text, 1).strip().endswith("one")


def _h(*versions: str, t: int = 10, removed: bool = False) -> E.P.AmendmentHistory:
    return E.P.AmendmentHistory(t, tuple(versions), removed)


def test_the_candidate_list_comes_from_the_highest_amendment_that_ever_carried_one() -> None:
    one, two = _amend(1, LINE.format(c='["a"]')), _amend(2, LINE.format(c='["b", "c"]'))
    assert E.prereg_candidates({1: _h(one), 2: _h(two, t=20)}, [1, 2]) == (["b", "c"], 20)
    assert E.prereg_candidates({1: _h(one), 2: _h(_amend(2, "no list"), t=20)}, [1, 2]) == (["a"], 10)
    assert E.prereg_candidates({1: _h(_amend(1, "no list"))}, [1]) is None
    assert E.prereg_candidates({1: _h(_amend(1, LINE.format(c='["a", "a"]')))}, [1]) is None


@pytest.mark.parametrize(
    "later",
    [
        _h(_amend(2, LINE.format(c='["b", "a"]')), _amend(2, "edited away"), t=20),
        _h(_amend(2, LINE.format(c='["b", "a"]')), t=20, removed=True),
    ],
    ids=["edited", "removed"],
)
def test_a_later_list_edited_or_removed_never_lets_an_earlier_one_count(later: E.P.AmendmentHistory) -> None:
    """Delta review S1: editing away a later list (a reorder after the pilot) must not revive the earlier one."""
    assert E.prereg_candidates({1: _h(_amend(1, LINE.format(c='["a", "b"]'))), 2: later}, [1, 2]) is None


def test_a_list_in_an_amendment_not_declared_pre_data_counts_for_nothing() -> None:
    one, two = _amend(1, LINE.format(c='["a"]')), _amend(2, LINE.format(c='["b"]'))
    assert E.prereg_candidates({1: _h(one)}, []) is None
    assert E.prereg_candidates({1: _h(one), 2: _h(two, t=20)}, [1]) is None  # the highest carrier is undeclared


def test_appending_the_next_amendment_after_a_blank_line_leaves_the_last_one_frozen(rig: GitRig) -> None:
    """Delta review BLOCKER: the usual layout (a blank line, then the next header or a heading) is not an edit."""
    one = "# prereg\n\n## Amendments\n\n" + _amend(1, LINE.format(c="[]"))
    t1 = rig.commit(one)
    two = one + "\n" + _amend(2, "the freeze", ", for `b4_c.jsonl`")
    t2 = rig.commit(two)
    rig.commit(two + "\n## Results\n\nlater prose\n")
    frozen = E.frozen_amendments(R.Repo(rig.root), "main")
    assert frozen[1][0] == t1 and frozen[2][0] == t2


def test_the_real_prereg_layout_survives_an_appended_amendment() -> None:
    text = (REPO / E.PREREG_PATH).read_text()
    nxt = text.rstrip("\n") + "\n\n**Amendment 2 — 2027-01-02, PRE-DATA, for `b4_c.jsonl`**\n\nThe pins: x.\n"
    assert E._amendment_text(text, 1) != "" and E._amendment_text(nxt, 1) == E._amendment_text(text, 1)


def _git_ctx(rig: GitRig) -> R.Ctx:
    return R.Ctx(repo=R.Repo(rig.root), base="main", ref="main", legacy={}, prereg={}, table={}, retired={})


def test_an_undatable_fire_on_the_ledger_refuses_the_stated_list(rig: GitRig) -> None:
    rig.commit("# prereg\n\n" + _amend(1, LINE.format(c="[]")))
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    fetched = {"b4_old": [{"utc": "not a time"}], "b4_p": [{"utc": "2099-01-01T00:00:00Z"}]}
    assert E._stated_candidates(fetched, j, _git_ctx(rig)) is None
    assert any("undatable" in r for r in j.reasons), j.reasons


def test_the_freeze_amendment_needs_the_sha_in_its_text_as_first_declared(rig: GitRig) -> None:
    sha = "f" * 64
    head = "# prereg\n\n" + _amend(1, "x")
    t = rig.commit(head + _amend(2, "the pins: TBD", ", for `b4_c.jsonl`"))
    rig.commit(head + _amend(2, f"the pins: {sha}", ", for `b4_c.jsonl`"))  # the sha written in after
    ctx = R.Ctx(repo=R.Repo(rig.root), base="main", ref="main", legacy={}, prereg={}, table={}, retired={})
    pins = F.Pins(data={"fire_id": "b4_c"}, sha256=sha)
    rec = {"ledger_window": {"start": "2030-01-01T00:00:00+00:00", "end": "2030-01-02T00:00:00+00:00"}}
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._freeze_problems(rec, pins, j, ctx)
    assert any("freeze amendment" in r for r in j.reasons), j.reasons
    # Declared with the sha from the start: it holds.
    rig2 = GitRig(rig.root.parent / "second")
    rig2.commit(head + _amend(2, f"the pins: {sha}", ", for `b4_c.jsonl`"))
    ctx2 = R.Ctx(repo=R.Repo(rig2.root), base="main", ref="main", legacy={}, prereg={}, table={}, retired={})
    j2 = R.Judgement(path="v", status=R.ESTABLISHED)
    E._freeze_problems(rec, pins, j2, ctx2)
    assert j2.status == R.ESTABLISHED, j2.reasons
    assert t < 1_900_000_000  # both declared before the window start (2030)


def test_the_candidate_list_must_predate_the_first_block_open(rig: GitRig) -> None:
    t = rig.commit("# prereg\n\n" + _amend(1, LINE.format(c="[]")))
    ctx = R.Ctx(repo=R.Repo(rig.root), base="main", ref="main", legacy={}, prereg={}, table={}, retired={})
    import datetime as dt

    def at(epoch: int) -> str:
        return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    after = {"b4_p": [{"utc": at(t + 60)}]}
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    assert E._stated_candidates(after, j, ctx) == [] and j.status == R.ESTABLISHED
    before = {"b4_p": [{"utc": at(t - 60)}], "b4_q": [{"utc": at(t + 60)}]}
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    assert E._stated_candidates(before, j, ctx) is None and "decision 30" in j.reasons[0]


def test_the_real_prereg_states_the_candidates_in_a_declared_pre_data_amendment() -> None:
    ctx = R.Ctx(repo=R.Repo(REPO), base="HEAD", ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    text = (REPO / E.PREREG_PATH).read_text()
    found = E._CANDIDATES_LINE.findall(E._amendment_text(text, 1))
    assert found and json.loads(found[-1]) == TABLE["b4_pilot_verdict"]["complete"]["candidates"]
    assert ctx.repo.root == REPO


def test_the_prereg_lists_exactly_the_skip_reasons() -> None:
    block = E._amendment_text((REPO / E.PREREG_PATH).read_text(), 1)
    assert "The only reason is `not_servable_on_pinned_box`" in block
    assert O.SKIP_REASONS == ("not_servable_on_pinned_box",)


# ─── the order key (decision 27) and the named fires' voids ──────────────────────────────────────────────────


def test_a_candidate_is_its_served_identity_never_a_model_name() -> None:
    assert O.candidate_key({"language_model": "qwen", "served_identity": "sha256:abc"}) == "sha256:abc"
    assert O.candidate_key({"served_identity": {"b": 1, "a": 2}}) == '{"a":2,"b":1}'
    for pins in ({"language_model": "qwen"}, {"served_identity": ""}, {"served_identity": {}}, {"served_identity": 3}):
        assert O.candidate_key(pins) is None


def test_the_order_reads_no_language_model(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = R.Ctx(repo=R.Repo(REPO), base="HEAD", ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._order_problems({}, F.Pins(data={"language_model": "qwen"}, sha256="0"), "b4_p", {}, j, ctx)
    assert any("served_identity" in r for r in j.reasons), j.reasons


@pytest.mark.parametrize("label", ["pilot", "engagement"])
def test_a_named_fire_must_not_be_voided_whatever_the_value(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    monkeypatch.setattr(E, "voids", lambda repo, ref: {"b4_x": {"reason": "owner"}})
    ctx = R.Ctx(repo=R.Repo(REPO), base="HEAD", ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    assert E._voided_named("b4_x", label, j, ctx) is True and f"named {label} fire b4_x is voided" in j.reasons[0]
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    assert E._voided_named("b4_y", label, j, ctx) is False and j.status == R.ESTABLISHED


def test_judging_other_verdicts_for_the_order_does_not_touch_the_gates_ctx() -> None:
    ctx = R.Ctx(repo=R.Repo(REPO), base="HEAD", ref="HEAD", legacy={}, prereg={}, table={}, retired={})
    assert ctx.reading_order is False
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._order_problems({}, F.Pins(data={}, sha256="0"), "b4_p", {}, j, R.Ctx(**{**vars(ctx), "reading_order": True}))
    assert j.status == R.ESTABLISHED and ctx.reading_order is False


# ─── the loader and the recompute trigger (review: executor S5) ──────────────────────────────────────────────


class BlobRepo:
    root = REPO

    def __init__(self, files: dict[tuple[str, str], bytes]) -> None:
        self.files = files
        self._cache: dict[str, object] = {}

    def blob(self, ref: str, path: str) -> bytes | None:
        return self.files.get((ref, path))


@pytest.mark.parametrize("name", ["exec", "eval", "compile", "open", "input"])
def test_the_loader_drops_the_dynamic_builtins(name: str) -> None:
    src = f"def analyze(fire):\n    return {name}\n".encode()
    analyze = E.load_analysis(BlobRepo({("c", E.ANALYSIS_PATH): src}), "c")  # type: ignore[arg-type]
    with pytest.raises(NameError):
        analyze({})


def test_a_data_only_change_triggers_the_recompute() -> None:
    files = {("BASE", "v.json"): b"v", ("HEAD", "v.json"): b"v", ("BASE", "d.jsonl"): b"1", ("HEAD", "d.jsonl"): b"2"}
    ctx = R.Ctx(repo=BlobRepo(files), base="BASE", ref="HEAD", legacy={}, prereg={}, table={}, retired={})  # type: ignore[arg-type]
    j = R.Judgement(path="v.json")
    assert E._changed({"data": "d.jsonl"}, j, ctx) is True
    files[("HEAD", "d.jsonl")] = b"1"
    assert E._changed({"data": "d.jsonl"}, j, ctx) is False


# ─── gate checks no earlier test executed (review: executor S5) ──────────────────────────────────────────────


class StubRepo(BlobRepo):
    def __init__(self, files: dict[tuple[str, str], bytes], first: set[str] | None = None) -> None:
        super().__init__(files)
        self.first = first or set()

    def first_parents(self, ref: str) -> set[str]:
        return self.first


def _ctx(repo: Any, table: dict | None = None) -> R.Ctx:
    return R.Ctx(repo=repo, base="BASE", ref="HEAD", legacy={}, prereg={}, table=table or {}, retired={})


WIN = {"ledger_window": {"start": "2027-01-01T00:00:00+00:00", "end": "2027-01-02T00:00:00+00:00"}}


def test_an_engagement_verdict_with_another_sha_refuses_while_its_blob_is_on_main() -> None:
    ctx = _ctx(StubRepo({("BASE", "e.json"): b"{}"}))
    rec = {**WIN, "engagement_verdict": {"path": "e.json", "sha256": "0" * 64}}
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    assert E._engagement_problems(rec, F.Pins(data={}, sha256="0"), "b4_p", {}, j, ctx) is None
    assert "with its stamped sha256" in j.reasons[0]


def test_engagement_pins_that_differ_beyond_the_free_keys_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    erec = {"kind": E.ENGAGEMENT_KIND, "verdict": E.ENGAGEMENT_REPORTED}
    raw = json.dumps(erec).encode()
    ctx = _ctx(StubRepo({("BASE", "e.json"): raw}))
    base = {"commit": "c" * 40, "arms": ["A", "B"], "seed_base": 1, "fire_id": "b4_e", "phase": "engagement"}
    monkeypatch.setattr(E, "first_parent_added", lambda repo, b, path: 0)
    monkeypatch.setattr(E, "judge_entry", lambda path, c: R.Judgement(path=path, status=R.ESTABLISHED))
    monkeypatch.setattr(E, "_pins", lambda r, j, c, **k: F.Pins(data={**base, "language_model": "other"}, sha256="1"))
    rec = {**WIN, "kind": "b4_verdict", "engagement_verdict": {"path": "e.json", "sha256": R.sha256(raw)}}
    cpins = F.Pins(
        data={**base, "fire_id": "b4_c", "phase": "confirmatory", "seed_base": 1000, "language_model": "m"}, sha256="2"
    )
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    assert E._engagement_problems(rec, cpins, "b4_p", {}, j, ctx) is None
    assert any("not its engagement fire's" in r and "language_model" in r for r in j.reasons), j.reasons


@pytest.mark.parametrize(("value", "refused"), [("FLOORS_BEATEN", True), ("MODEL_CHOSEN", False)])
def test_a_value_outside_the_pins_phase_refuses(monkeypatch: pytest.MonkeyPatch, value: str, refused: bool) -> None:
    pins = F.Pins(
        data={"fire_id": "b4_p", "phase": "pilot", "arms": ["A", "C_prior", "C"], "ledger_root": E.LEDGER_ROOT},
        sha256="0",
    )
    monkeypatch.setattr(E, "_pins", lambda r, j, c, **k: pins)
    monkeypatch.setattr(E, "b4_verdicts", lambda repo, ref: {})
    rec = {k: "x" for k in E.STAMP_KEYS} | {"kind": "b4_pilot_verdict", "fire_id": "b4_p", "verdict": value}
    spec = TABLE["b4_pilot_verdict"]["complete"]
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    E._record_problems(rec, [], spec, j, _ctx(StubRepo({}), TABLE))
    assert any("is not one of the pilot phase's" in r for r in j.reasons) is refused, j.reasons


def _order_rig(monkeypatch: pytest.MonkeyPatch, *, skip_landed: bool) -> tuple[R.Judgement, R.Ctx]:
    monkeypatch.setattr(E, "_stated_candidates", lambda fetched, j, ctx: ["s1", "s2"])
    monkeypatch.setattr(E.O, "skips", lambda repo, ref: {"s1": {"reason": "not_servable_on_pinned_box"}})
    monkeypatch.setattr(E, "_skip_commits", lambda repo, base: {"s1": "k1"})
    monkeypatch.setattr(E, "voids", lambda repo, ref: {})
    monkeypatch.setattr(
        E, "_order_verdicts", lambda path, fetched, j, ctx: [O.OrderVerdict("s2", "pilot", "MODEL_CHOSEN", 1.0, "b4_p")]
    )
    table = {"b4_pilot_verdict": {"complete": {"candidates": ["s1", "s2"]}}}
    return R.Judgement(path="v", status=R.ESTABLISHED), _ctx(StubRepo({}, {"k1"} if skip_landed else set()), table)


def test_the_order_holds_for_the_first_candidate_not_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    j, ctx = _order_rig(monkeypatch, skip_landed=True)
    fetched = {"b4_p": [{"commit": "pc", "utc": "2027-01-01T00:00:00Z"}]}
    E._order_problems({}, F.Pins(data={"served_identity": "s2"}, sha256="0"), "b4_p", fetched, j, ctx)
    assert j.status == R.ESTABLISHED, j.reasons


def test_a_skip_that_did_not_land_before_the_later_candidates_fires_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    j, ctx = _order_rig(monkeypatch, skip_landed=False)
    fetched = {"b4_p": [{"commit": "pc", "utc": "2027-01-01T00:00:00Z"}]}
    E._order_problems({}, F.Pins(data={"served_identity": "s2"}, sha256="0"), "b4_p", fetched, j, ctx)
    assert j.status != R.ESTABLISHED and any("candidate order" in r for r in j.reasons), j.reasons


def test_the_order_reads_only_established_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    verdicts = {
        "a.json": {"kind": "b4_pilot_verdict", "verdict": "NO_HEADROOM (pilot)"},
        "b.json": {"kind": "b4_pilot_verdict", "verdict": "MODEL_CHOSEN"},
    }
    monkeypatch.setattr(E, "b4_verdicts", lambda repo, ref: verdicts)
    seen: list[bool] = []

    def judge(path: str, c: R.Ctx) -> R.Judgement:
        seen.append(c.reading_order)
        return R.Judgement(path=path, status=R.ESTABLISHED if path == "b.json" else R.NOT_ESTABLISHED)

    monkeypatch.setattr(E, "judge_entry", judge)
    monkeypatch.setattr(
        E,
        "_pins",
        lambda v, j, c, **k: F.Pins(
            data={"served_identity": "s1", "language_model": "lm", "fire_id": "b4_b", "phase": "pilot"}, sha256="0"
        ),
    )
    j = R.Judgement(path="v", status=R.ESTABLISHED)
    got = E._order_verdicts("v", {"b4_b": [{"utc": "2027-01-01T00:00:00Z"}]}, j, _ctx(StubRepo({})))
    assert got is not None and [v.value for v in got] == ["MODEL_CHOSEN"] and seen == [True, True]
    assert [v.candidate for v in got] == ["s1"]  # the served identity, never the model name (decision 27)


def test_a_hash_line_in_a_fenced_block_does_not_end_the_amendment() -> None:
    """Delta review 3: a shell comment inside a fenced snippet is not a heading, so the lines after it stay in."""
    body = "Run:\n\n```bash\n# run this\nmake\n```\n\nThe pins sha: abc123\n" + LINE.format(c="[]")
    got = E._amendment_text("# prereg\n\n" + _amend(1, body) + "\n## Results\n\nlater\n", 1)
    assert "abc123" in got and "B4 candidates" in got and "later" not in got


def test_a_second_header_with_the_same_number_changes_the_amendment(rig: GitRig) -> None:
    """Delta review 3: a later PRE-DATA header reusing a number cannot borrow the first block's time unfrozen."""
    one = "# prereg\n\n" + _amend(1, LINE.format(c='["a"]'))
    rig.commit(one)
    rig.commit(one + "\n" + _amend(1, "now PRE-DATA"))
    assert 1 not in E.frozen_amendments(R.Repo(rig.root), "main")


@pytest.mark.parametrize(
    "fenced",
    [
        "````md\n```\n# not a heading\n```\n````\n",  # a shorter inner fence never closes a longer one
        "```\n```bash\n# not a heading\n```\n",  # a line with an info string never closes a fence
        "~~~\n```\n# not a heading\n~~~\n",  # nor one of the other character
    ],
)
def test_fences_close_as_commonmark_says(fenced: str) -> None:
    """Delta review 4: the body runs past a fence only where CommonMark closes it."""
    got = E._amendment_text("# prereg\n\n" + _amend(1, "Snippet:\n\n" + fenced + "\nSHA Z\n") + "\n## Results\n", 1)
    assert got.endswith("SHA Z"), got


def test_a_tab_indented_fence_is_not_a_fence() -> None:
    got = E._amendment_text("# prereg\n\n" + _amend(1, "a\n\t```\n# heading\nSHA Z\n"), 1)
    assert "SHA Z" not in got
