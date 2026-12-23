"""scripts/pr_overlap.py: which open PRs collide, and in what order to merge them (the merge-train stopgap, M83)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import pr_overlap as O  # noqa: E402

LOG = "# Changelog\n\n## [Unreleased]\n\n- base\n"


def _git(root: Path, *args: str) -> str:
    env = dict(
        os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t"
    )
    return subprocess.run(["git", *args], cwd=root, env=env, capture_output=True, text=True, check=True).stdout.strip()


def _branch(root: Path, name: str, edits: dict[str, str], *, start: str = "main") -> str:
    _git(root, "checkout", "-q", "-b", name, start)
    for path, text in edits.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", name)
    sha = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "main")
    return sha


def _advance_main(root: Path, edits: dict[str, str]) -> None:
    for path, text in edits.items():
        (root / path).write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "main moves")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "CHANGELOG.md").write_text(LOG)
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def _pr(n, head="h", files=(), *, ci="success", state="BEHIND", draft=False, main_conflicts=()):
    return O.PR(n, f"pr {n}", head, set(files), state, ci, f"2026-10-27T00:00:0{n}Z", draft, list(main_conflicts))


# ── the merge predictions, on real git ──────────────────────────────────────────────────────────────────────────


def test_merge_tree_finds_a_real_conflict_and_a_clean_merge_and_writes_nothing(repo):
    a = _branch(repo, "a", {"CHANGELOG.md": LOG + "- from A\n"})
    b = _branch(repo, "b", {"CHANGELOG.md": LOG + "- from B\n"})
    c = _branch(repo, "c", {"a.py": "x = 2\n"})
    assert O.merge_tree(a, b, repo)[1] == ["CHANGELOG.md"]
    assert O.merge_tree(a, c, repo)[1] == []
    assert _git(repo, "status", "--porcelain") == "" and _git(repo, "branch", "--show-current") == "main"


def test_an_unknown_commit_is_a_tool_error_never_a_conflict_list(repo):
    """git merge-tree exits 1 for an unknown commit too; that must not read as "conflicts"."""
    with pytest.raises(O.ToolError):
        O.merge_tree("0" * 40, "1" * 40, repo)


def test_a_conflict_with_main_is_the_prs_own_and_never_blamed_on_another_pr(repo):
    """Executor E1: #1 branched from old main and already conflicts with main in CHANGELOG.md; #2 also edits it and
    lands cleanly. Landing #2 adds NOTHING to what #1 owes, and #1's own landing cannot be simulated."""
    stale = _branch(repo, "stale", {"CHANGELOG.md": LOG + "- stale entry\n", "a.py": "x = 3\n"})
    _advance_main(repo, {"CHANGELOG.md": LOG + "- main moved\n"})
    fresh = _branch(repo, "fresh", {"CHANGELOG.md": LOG + "- main moved\n- fresh\n", "a.py": "x = 1\ny = 1\n"})
    prs = [_pr(1, stale), _pr(2, fresh)]
    (pair,) = O.analyse(prs, repo, base="main")
    assert prs[0].main_conflicts == ["CHANGELOG.md"] and prs[1].main_conflicts == []
    assert pair.owed[1] is None  # #1 cannot land on main as it stands
    assert "a.py" in pair.owed[2]  # landing #2 adds a.py, which #1 did not already owe main
    assert "CHANGELOG.md" not in pair.owed[2]  # #1's own conflict with main is not blamed on #2
    text = O.report(prs, [pair])
    assert "#1 pr 1 — BEHIND, unit-tests success; CONFLICTS WITH MAIN NOW in CHANGELOG.md" in text
    assert "#1 conflicts with main itself, so its landing cannot be simulated" in text


def test_a_conflict_that_only_appears_after_the_other_lands_is_predicted(repo):
    """Both PRs append to CHANGELOG.md from current main: each is clean against main, and whichever lands first
    leaves the other a CHANGELOG conflict."""
    a = _branch(repo, "a", {"CHANGELOG.md": LOG + "- from A\n"})
    b = _branch(repo, "b", {"CHANGELOG.md": LOG + "- from B\n"})
    (pair,) = O.analyse([_pr(1, a), _pr(2, b)], repo, base="main")
    assert pair.owed == {1: ["CHANGELOG.md"], 2: ["CHANGELOG.md"]}
    assert pair.shared == {"CHANGELOG.md"}


def test_file_sets_come_from_git_not_gh(repo):
    """Executor E2: gh returns at most 100 files per PR; git has no cap."""
    many = {f"pkg/f{i}.py": "" for i in range(150)}
    head = _branch(repo, "big", many)
    assert O.changed_files(head, repo, base="main") == set(many)


def test_fetch_heads_points_at_the_fetched_commit_and_drop_refs_cleans_up(repo, tmp_path_factory):
    """Wire W1: the PR heads land in a per-run namespace, and nothing is left behind afterwards."""
    origin = tmp_path_factory.mktemp("origin") / "origin.git"  # outside the work tree
    _git(origin.parent, "init", "-q", "--bare", str(origin))
    head = _branch(repo, "feature", {"a.py": "x = 9\n"})
    _git(repo, "push", "-q", str(origin), "main:refs/heads/main", f"{head}:refs/pull/7/head")
    _git(repo, "remote", "add", "origin", str(origin))
    pr = _pr(7, "stale-sha-from-gh")
    ns = O.fetch_heads([pr], repo, ns="refs/pr-overlap/test")
    assert pr.head == head
    assert _git(repo, "for-each-ref", "--format=%(refname)", ns + "/") == f"{ns}/7"
    O.drop_refs(ns, repo)
    assert _git(repo, "for-each-ref", "--format=%(refname)", "refs/pr-overlap/") == ""


def test_main_drops_its_refs_even_when_the_analysis_fails(monkeypatch, capsys):
    dropped = []
    monkeypatch.setattr(O, "list_prs", lambda: ([_pr(1)], O.Stacks()))
    monkeypatch.setattr(O, "fetch_heads", lambda prs, ns: ns)
    monkeypatch.setattr(O, "drop_refs", lambda ns: dropped.append(ns))

    def boom(prs):
        raise O.ToolError("git merge-base: bad object")

    monkeypatch.setattr(O, "analyse", boom)
    assert O.main([]) == 2 and dropped == [f"refs/pr-overlap/{os.getpid()}"]
    assert "cannot answer" in capsys.readouterr().err


def test_main_drops_its_refs_when_the_fetch_itself_fails_part_way(monkeypatch):
    """Delta S2: a fetch that wrote some refs then failed must still be cleaned up."""
    dropped = []
    monkeypatch.setattr(O, "list_prs", lambda: ([_pr(1)], O.Stacks()))

    def half_fetch(prs, ns):
        raise O.ToolError("git fetch: cannot lock ref")

    monkeypatch.setattr(O, "fetch_heads", half_fetch)
    monkeypatch.setattr(O, "drop_refs", lambda ns: dropped.append(ns))
    assert O.main([]) == 2 and dropped == [f"refs/pr-overlap/{os.getpid()}"]


# ── reading gh, ordering, wording ───────────────────────────────────────────────────────────────────────────────


def test_the_newest_unit_tests_run_is_the_prs_state():
    """Wire W2 / #1442: a superseded cancelled run is not the PR's state; the newest one is, and a run not started
    yet counts as newest. A StatusContext (context/state) is read too."""
    old_cancel = {
        "name": "unit-tests",
        "status": "COMPLETED",
        "conclusion": "CANCELLED",
        "startedAt": "2026-10-27T01:00:00Z",
    }
    new_green = {
        "name": "unit-tests",
        "status": "COMPLETED",
        "conclusion": "SUCCESS",
        "startedAt": "2026-10-27T02:00:00Z",
    }
    queued = {"name": "unit-tests", "status": "QUEUED", "conclusion": "", "startedAt": None}
    assert O._unit_tests([new_green, old_cancel]) == "success"
    assert O._unit_tests([old_cancel, new_green]) == "success"
    assert O._unit_tests([new_green, queued]) == "pending"
    assert O._unit_tests([{"context": "unit-tests", "state": "FAILURE"}]) == "failure"
    assert O._unit_tests([{"name": "lint", "status": "COMPLETED", "conclusion": "SUCCESS"}]) == "absent"


def test_parse_prs_keeps_main_based_prs_only():
    raw = [
        {"number": 7, "title": "t", "headRefOid": "abc", "baseRefName": "main", "mergeStateStatus": "BEHIND"},
        {"number": 8, "headRefOid": "d", "baseRefName": "release"},
    ]
    (pr,) = O.parse_prs(raw)
    assert (pr.number, pr.head, pr.merge_state, pr.unit_tests) == (7, "abc", "BEHIND", "absent")


@pytest.mark.parametrize(
    "case, expected",
    [
        ("draft_last", [2, 1]),
        ("blocked_after_ready", [2, 1]),
        ("isolated_first", [2, 1]),
        ("fewer_caused_conflicts_first", [2, 1]),
        ("fewer_hot_overlaps_first", [2, 1]),
    ],
)
def test_the_merge_order_key(case, expected):
    """Each clause of the order key, alone (Executor E3: every clause is pinned by a case)."""
    p1, p2 = _pr(1), _pr(2)
    ps: list[O.Pair] = []
    if case == "draft_last":
        p1.draft = True
    elif case == "blocked_after_ready":
        p1.main_conflicts = ["CHANGELOG.md"]
    elif case == "isolated_first":
        p3 = _pr(3)
        ps = [O.Pair(1, 3, {"x.py"}, {1: [], 3: []})]
        assert [p.number for p in O.merge_order([p1, p2, p3], ps)][0] == 2
        return
    elif case == "fewer_caused_conflicts_first":
        ps = [O.Pair(1, 2, {"x.py"}, {1: ["x.py"], 2: []})]
    elif case == "fewer_hot_overlaps_first":
        p3 = _pr(3)
        ps = [O.Pair(1, 3, {"CHANGELOG.md"}, {1: [], 3: []}), O.Pair(2, 3, {"x.py"}, {2: [], 3: []})]
        assert [p.number for p in O.merge_order([p1, p2, p3], ps)][:2] == [2, 1]
        return
    assert [p.number for p in O.merge_order([p1, p2], ps)] == expected


def test_a_dirty_pr_is_blocked():
    """Delta S1: GitHub's DIRTY alone (no main conflict computed) sorts the PR after a ready one."""
    assert [p.number for p in O.merge_order([_pr(1, state="DIRTY"), _pr(2)], [])] == [2, 1]


def test_red_ci_is_blocked_but_pending_is_not():
    assert [p.number for p in O.merge_order([_pr(1, ci="failure"), _pr(2, ci="pending")], [])] == [2, 1]


def test_owed_text_names_conflicts_and_a_floors_repin_with_advice_that_exists_today():
    """Arch A2 / Wire W3: --pins-from-run is not on main yet, and main's lint_coverage.py ignores an unknown flag,
    so the advice names only what exists: the values the lint prints."""
    pair = O.Pair(1, 2, {O.FLOORS, "CHANGELOG.md"}, {1: ["CHANGELOG.md"], 2: []})
    text = O.owed_text(1, 2, pair)
    assert text.startswith("if #1 lands first, #2 needs: merge main")
    assert "resolve CHANGELOG.md" in text and "the values lint_coverage.py prints" in text
    assert "--pins-from-run" not in text
    assert "resolve" not in O.owed_text(2, 1, pair)


def test_as_json_carries_the_order_and_the_owed_lists():
    prs = [_pr(1, files={"x.py"}), _pr(2, files={"x.py"}, draft=True)]
    ps = [O.Pair(1, 2, {"x.py"}, {1: ["x.py"], 2: None})]
    doc = O.as_json(prs, ps)
    assert doc["order"] == [1, 2]
    assert doc["pairs"] == [{"a": 1, "b": 2, "shared": ["x.py"], "owed": {"1": ["x.py"], "2": None}}]


# ── stacked PRs (docs/plans/stacked_prs_adoption.md §4) ─────────────────────────────────────────────────────────


def _raw(n, base="main", head=None, *, draft=False, fork=False):
    return {
        "number": n,
        "title": f"pr {n}",
        "headRefOid": f"sha{n}",
        "headRefName": head or f"b{n}",
        "baseRefName": base,
        "isDraft": draft,
        "isCrossRepository": fork,
        "mergeStateStatus": "BLOCKED",
    }


def test_two_and_three_layer_chains_are_listed_under_their_bottom_pr():
    raw = [_raw(10), _raw(11, "b10"), _raw(12, "b11", draft=True), _raw(20), _raw(21, "b20")]
    assert [p.number for p in O.parse_prs(raw)] == [10, 20]  # the simulated set is unchanged
    st = O.parse_stacks(raw)
    assert {k: [(s.pr.number, s.below) for s in v] for k, v in st.under.items()} == {
        10: [(11, [10]), (12, [10, 11])],
        20: [(21, [20])],
    }
    assert st.unrooted == []
    text = O.report(O.parse_prs(raw), [], st)
    assert (
        "    ↳ #11 pr 11 — unit-tests absent; stacked on #10\n" in text
    )  # no merge state: unreliable on an upper layer
    assert "    ↳ #12 pr 12 [draft] — unit-tests absent; stacked on #11 (bottom-up: #10 → #11 → #12)" in text
    assert text.index("#10 pr 10") < text.index("#11 pr 11") < text.index("#12 pr 12") < text.index("#20 pr 20")
    assert "3 stacked PR(s) (↳) are not simulated" in text


def test_a_pr_with_no_open_chain_to_main_is_listed_never_dropped():
    """Its base branch has no open PR, or the only PR with that head is a fork's (its branch lives in the fork)."""
    raw = [_raw(1), _raw(2, "gone"), _raw(3, "b4"), _raw(4, "main", "b4", fork=True)]
    st = O.parse_stacks(raw)
    assert st.under == {}
    assert [(s.pr.number, s.base, s.reason) for s in st.unrooted] == [
        (2, "gone", "no open PR has head branch gone"),
        (3, "b4", "no open PR has head branch b4"),
    ]
    text = O.report(O.parse_prs(raw), [], st)
    assert "#2 pr 2 — unit-tests absent; based on gone, no open PR chain to main" in text


def test_an_unrooted_reason_names_the_branch_where_the_chain_broke_and_the_prs_walked():
    """#3 sits on #2's branch, and #2 on a branch with no open PR: the break is at b1, not at b2."""
    raw = [_raw(2, "b1"), _raw(3, "b2")]
    by_pr = {s.pr.number: s for s in O.parse_stacks(raw).unrooted}
    assert (by_pr[3].below, by_pr[3].reason) == ([2], "no open PR has head branch b1")
    text = O.report([], [], O.parse_stacks(raw))
    assert (
        "#3 pr 3 — unit-tests absent; based on b2 via #2, no open PR chain to main (no open PR has head branch b1)"
        in text
    )


def test_a_cycle_ends_the_walk_and_is_reported():
    raw = [_raw(1, "b2"), _raw(2, "b3"), _raw(3, "b1")]
    st = O.parse_stacks(raw)
    assert [s.pr.number for s in st.unrooted] == [1, 2, 3] and st.under == {}
    assert all(s.reason.startswith("cycle through #") for s in st.unrooted)
    assert st.unrooted[0].reason == "cycle through #1"


def test_main_based_output_is_unchanged_when_nothing_is_stacked():
    prs = [_pr(1, files={"x.py"}), _pr(2, files={"x.py"})]
    ps = [O.Pair(1, 2, {"x.py"}, {1: [], 2: []})]
    assert O.report(prs, ps, O.Stacks()) == O.report(prs, ps)
    assert "stacked" not in O.report(prs, ps) and "↳" not in O.report(prs, ps)


def test_as_json_adds_stacked_and_unrooted_and_keeps_the_old_keys():
    raw = [_raw(10), _raw(11, "b10"), _raw(12, "b11"), _raw(30, "gone")]
    prs = O.parse_prs(raw)
    doc = O.as_json(prs, [], O.parse_stacks(raw))
    assert set(doc) == {"prs", "pairs", "order", "unrooted"}
    (entry,) = doc["prs"]
    assert set(entry) == {"number", "merge_state", "unit_tests", "main_conflicts", "stacked", "linked_stack"}
    assert entry["stacked"] == [
        {
            "number": 11,
            "base": "b10",
            "below": [10],
            "draft": False,
            "merge_state": "BLOCKED",
            "unit_tests": "absent",
            "stacked_on": 10,
        },
        {
            "number": 12,
            "base": "b11",
            "below": [10, 11],
            "draft": False,
            "merge_state": "BLOCKED",
            "unit_tests": "absent",
            "stacked_on": 11,
        },
    ]
    assert doc["unrooted"] == [
        {
            "number": 30,
            "base": "gone",
            "below": [],
            "draft": False,
            "merge_state": "BLOCKED",
            "unit_tests": "absent",
            "reason": "no open PR has head branch gone",
        },
    ]
    assert doc["order"] == [10]  # stacked PRs are not in the merge order


def _stack_line(n, *members):
    """One listing line; a member given as a negative number is closed (or merged: the API says "closed" for both)."""
    prs = [{"number": abs(m), "state": "closed" if m < 0 else "open"} for m in members]
    return json.dumps({"n": n, "prs": prs}) + "\n"


def test_parse_linked_maps_every_member_to_its_stack_and_top():
    lines = _stack_line(31, 29, 30) + _stack_line(40, 41, 42, 43)
    assert O.parse_linked(lines) == {29: (31, 30), 30: (31, 30), 41: (40, 43), 42: (40, 43), 43: (40, 43)}
    assert O.parse_linked("") == {}


def test_a_closed_member_is_never_the_top_and_an_all_closed_stack_is_skipped():
    """Measured on the scratch repo: an open stack kept a closed top member (stack 25: 22, 23 open, 24 closed)."""
    assert O.parse_linked(_stack_line(25, 22, 23, -24)) == {22: (25, 23), 23: (25, 23)}
    assert O.parse_linked(_stack_line(26, -1, -2)) == {}


def test_a_linked_bottom_pr_is_never_offered_alone_and_an_unlinked_one_says_retarget():
    raw = [_raw(10), _raw(11, "b10"), _raw(20), _raw(21, "b20"), _raw(30)]
    st = O.parse_stacks(raw)
    st.linked = {10: (7, 11), 11: (7, 11)}
    prs = O.parse_prs(raw)
    text = O.report(prs, [], st)
    assert (
        "#10 pr 10 — BLOCKED, unit-tests absent; LINKED stack #7: never merge #10 alone, the stack merges whole via #11"
        in text
    )
    assert "#20 pr 20 — BLOCKED, unit-tests absent; unlinked chain: merge one PR at a time, retarget the next" in text
    assert "#30 pr 30 — BLOCKED, unit-tests absent\n" in text  # nothing stacked on it: no mark
    assert text.splitlines()[-1] == "Suggested merge order: #10 (whole stack #7 via #11) → #20 → #30"
    doc = O.as_json(prs, [], st)
    assert [e["linked_stack"] for e in doc["prs"]] == [{"stack": 7, "top": 11}, None, None]


def test_main_wires_the_stacks_listing_through_to_text_and_json(monkeypatch, capsys):
    """The caller seam: list_prs reads both gh answers and main passes the stacks to report and as_json."""
    raw = [_raw(10), _raw(11, "b10")]
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[:3])
        out = json.dumps(raw) if cmd[:3] == ["gh", "pr", "list"] else _stack_line(7, 10, 11)
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(O, "_run", fake_run)
    monkeypatch.setattr(O, "fetch_heads", lambda prs, ns: ns)
    monkeypatch.setattr(O, "analyse", lambda prs: [])
    monkeypatch.setattr(O, "drop_refs", lambda ns: None)
    assert O.main([]) == 0
    text = capsys.readouterr().out
    assert "    ↳ #11 pr 11" in text and "LINKED stack #7" in text and "#10 (whole stack #7 via #11)" in text
    assert calls == [["gh", "pr", "list"], ["gh", "api", "--paginate"]]
    assert O.main(["--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["prs"][0]["stacked"][0]["number"] == 11 and doc["prs"][0]["linked_stack"] == {"stack": 7, "top": 11}


def test_the_stacks_listing_is_not_read_when_nothing_is_stacked(monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[:3])
        return subprocess.CompletedProcess(cmd, 0, json.dumps([_raw(1)]), "")

    monkeypatch.setattr(O, "_run", fake_run)
    O.list_prs()
    assert calls == [["gh", "pr", "list"]]
