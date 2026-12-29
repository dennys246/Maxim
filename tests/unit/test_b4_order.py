"""The B4 candidate order and the owner's pilot skips registry (scripts/_b4_order.py; approach note
docs/plans/b4_prereq7_evidence_approach.md §14.5), and the skips registry's lints in scripts/lint_bf2_obligation.py
(well formed, append-only, lands alone; mirrors the voids registry's, §12.1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import _b4_order as O  # noqa: E402
import _evidence_b4 as E  # noqa: E402
import lint_bf2_obligation as B  # noqa: E402

Q14, Q32, Q72 = "qwen2.5-14b@sha-a", "qwen2.5-32b@sha-b", "qwen2.5-72b@sha-c"
CANDS = (Q14, Q32, Q72)


def _v(cand: str, value: str, push: float, fire: str, phase: str = "pilot") -> O.OrderVerdict:
    return O.OrderVerdict(candidate=cand, phase=phase, value=value, first_push=push, fire_id=fire)


def _skip(cand: str) -> dict[str, str]:
    return {"candidate": cand, "reason": "not_servable_on_pinned_box", "decided": "2027-01-10"}


def _order(chosen: str, verdicts: list[O.OrderVerdict], skips: dict | None = None, *, pilot: str = "b4_p1",
           cands: tuple[str, ...] | list[str] = CANDS) -> list[str]:  # fmt: skip
    return O.order_problems(chosen, cands, verdicts, skips or {}, pilot_fire=pilot)


# ─── the order (§14.5) ───────────────────────────────────────────────────────────────────────────────────────


def test_the_first_candidate_chosen_by_its_pilot_holds() -> None:
    assert _order(Q14, [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1")]) == []


def test_no_headroom_passes_a_candidate_for_the_next() -> None:
    verdicts = [_v(Q14, "NO_HEADROOM (pilot)", 10, "b4_p0"), _v(Q32, "MODEL_CHOSEN", 20, "b4_p1")]
    assert _order(Q32, verdicts) == []
    assert any("not the first candidate not passed" in p for p in _order(Q14, verdicts, pilot="b4_p0"))


def test_no_headroom_is_for_good_even_after_a_later_re_pilot_reads_model_chosen() -> None:
    verdicts = [_v(Q14, "NO_HEADROOM (pilot)", 10, "b4_p0"), _v(Q14, "MODEL_CHOSEN", 30, "b4_p2")]
    assert any("not the first candidate not passed" in p for p in _order(Q14, verdicts, pilot="b4_p2"))
    assert _order(Q32, [*verdicts, _v(Q32, "MODEL_CHOSEN", 40, "b4_p1")]) == []


def test_a_confirmatory_no_headroom_passes_a_candidate_for_good() -> None:
    verdicts = [
        _v(Q14, "MODEL_CHOSEN", 10, "b4_p0"),
        _v(Q14, "NO_HEADROOM", 20, "b4_c0", phase="confirmatory"),
        _v(Q14, "MODEL_CHOSEN", 30, "b4_p2"),
    ]
    assert any("not the first candidate not passed" in p for p in _order(Q14, verdicts, pilot="b4_p2"))
    assert _order(Q32, [*verdicts, _v(Q32, "MODEL_CHOSEN", 40, "b4_p1")]) == []


def test_other_confirmatory_values_do_not_pass_a_candidate() -> None:
    verdicts = [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1"), _v(Q14, "INCOMPLETE", 20, "b4_c0", phase="confirmatory")]
    assert _order(Q14, verdicts) == []


def test_the_latest_pilot_by_first_push_decides() -> None:
    later_chosen = [_v(Q14, "INCOMPLETE (pilot)", 10, "b4_p0"), _v(Q14, "MODEL_CHOSEN", 20, "b4_p1")]
    assert _order(Q14, later_chosen) == []
    assert _order(Q14, list(reversed(later_chosen))) == []  # the list order is not the ledger order
    later_incomplete = [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1"), _v(Q14, "INCOMPLETE (pilot)", 20, "b4_p2")]
    assert any("latest pilot verdict is INCOMPLETE (pilot)" in p for p in _order(Q14, later_incomplete))


def test_an_incomplete_pilot_blocks_the_order() -> None:
    verdicts = [_v(Q14, "INCOMPLETE (pilot)", 10, "b4_p0"), _v(Q32, "MODEL_CHOSEN", 20, "b4_p1")]
    assert any(f"not the first candidate not passed ({Q14!r})" in p for p in _order(Q32, verdicts))


def test_a_tie_for_the_latest_pilot_fails_closed() -> None:
    verdicts = [_v(Q14, "INCOMPLETE (pilot)", 10, "b4_p0"), _v(Q14, "MODEL_CHOSEN", 10, "b4_p1")]
    assert any("tied" in p for p in _order(Q14, verdicts))


def test_a_skip_passes_a_candidate() -> None:
    verdicts = [_v(Q32, "MODEL_CHOSEN", 20, "b4_p1")]
    assert _order(Q32, verdicts, {Q14: _skip(Q14)}) == []
    assert any("not the first candidate not passed" in p for p in _order(Q32, verdicts))


@pytest.mark.parametrize("phase,value", [("pilot", "INCOMPLETE (pilot)"), ("pilot", "NO_HEADROOM (pilot)"),
                                         ("pilot", "MODEL_CHOSEN"), ("confirmatory", "INCOMPLETE")])  # fmt: skip
def test_a_skip_is_refused_for_a_candidate_with_a_verdict(phase: str, value: str) -> None:
    verdicts = [_v(Q14, value, 10, "b4_p0", phase=phase), _v(Q32, "MODEL_CHOSEN", 20, "b4_p1")]
    assert any("is skipped but has a verdict" in p for p in _order(Q32, verdicts, {Q14: _skip(Q14)}))


def test_a_skip_for_an_unlisted_candidate_is_a_problem() -> None:
    assert any("not a listed candidate" in p for p in _order(Q14, [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1")], {"x": {}}))


def test_the_chosen_model_must_be_the_first_not_passed() -> None:
    verdicts = [_v(Q14, "MODEL_CHOSEN", 10, "b4_p0"), _v(Q32, "MODEL_CHOSEN", 20, "b4_p1")]
    assert any("is not the first candidate not passed" in p for p in _order(Q32, verdicts))


@pytest.mark.parametrize("value", ["INCOMPLETE (pilot)", None])
def test_the_chosen_models_latest_pilot_must_be_model_chosen(value: str | None) -> None:
    verdicts = [] if value is None else [_v(Q14, value, 10, "b4_p1")]
    assert any("not MODEL_CHOSEN" in p for p in _order(Q14, verdicts))


def test_the_chosen_models_latest_pilot_must_be_the_named_pilot() -> None:
    verdicts = [_v(Q14, "MODEL_CHOSEN", 10, "b4_p0"), _v(Q14, "MODEL_CHOSEN", 20, "b4_p1")]
    assert _order(Q14, verdicts) == []
    assert any("not the named pilot b4_p0" in p for p in _order(Q14, verdicts, pilot="b4_p0"))


def test_a_chosen_model_off_the_list_is_a_problem() -> None:
    assert any("not a listed candidate" in p for p in _order("other", [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1")]))


def test_a_verdict_naming_an_unlisted_candidate_is_a_problem() -> None:
    verdicts = [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1"), _v("other", "NO_HEADROOM (pilot)", 5, "b4_px")]
    assert any("not a listed candidate" in p for p in _order(Q14, verdicts))


@pytest.mark.parametrize("cands", [(), (Q14, Q14, Q32), (Q14, "")])
def test_an_empty_or_duplicated_or_blank_candidate_list_is_a_problem(cands: tuple[str, ...]) -> None:
    assert _order(Q14, [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1")], cands=cands)


def test_no_candidate_left_is_a_problem() -> None:
    verdicts = [_v(c, "NO_HEADROOM (pilot)", i, f"b4_p{i}") for i, c in enumerate(CANDS)]
    assert any("none is left" in p for p in _order(Q72, verdicts, pilot="b4_p2"))


@pytest.mark.parametrize(
    "bad",
    [
        _v(Q14, "MODEL_CHOSEN", 10, "b4_p1", phase="engagement"),
        _v(Q14, "NO_HEADROOM", 10, "b4_p1"),  # a confirmatory value on a pilot verdict
        _v(Q14, "MODEL_CHOSEN", 10, "b4_p1", phase="confirmatory"),
        _v(Q14, "MODEL_CHOSEN", float("nan"), "b4_p1"),
    ],
)
def test_a_malformed_verdict_fails_closed(bad: O.OrderVerdict) -> None:
    assert _order(Q14, [bad])


def test_two_verdicts_over_one_fire_fail_closed() -> None:
    verdicts = [_v(Q14, "MODEL_CHOSEN", 10, "b4_p1"), _v(Q14, "MODEL_CHOSEN", 10, "b4_p1")]
    assert any("verdicts (one per fire)" in p for p in _order(Q14, verdicts))


# ─── skip timing (§14.5) ─────────────────────────────────────────────────────────────────────────────────────


def _ancestor(pairs: set[tuple[str, str]]):
    return lambda a, b: (a, b) in pairs


def test_a_skip_landed_before_every_later_fire_counts() -> None:
    later = {Q32: ["c1", "c2"], Q72: ["c3"]}
    ok = _ancestor({("s", "c1"), ("s", "c2"), ("s", "c3")})
    assert O.skip_timing_problems({Q14: "s"}, later, CANDS, ok) == []


def test_a_skip_not_an_ancestor_of_a_later_fire_does_not_count() -> None:
    later = {Q32: ["c1", "c2"]}
    problems = O.skip_timing_problems({Q14: "s"}, later, CANDS, _ancestor({("s", "c1")}))
    assert len(problems) == 1 and "c2" in problems[0]


def test_only_later_candidates_fires_are_read() -> None:
    later = {Q14: ["c0"], Q72: ["c3"]}  # Q14 is earlier than the skipped Q32
    assert O.skip_timing_problems({Q32: "s"}, later, CANDS, _ancestor({("s", "c3")})) == []
    assert O.skip_timing_problems({Q32: "s"}, later, CANDS, _ancestor(set()))


def test_skip_timing_fails_closed_on_unlisted_candidates_and_bad_lists() -> None:
    always = _ancestor({("s", "c")})
    assert O.skip_timing_problems({"x": "s"}, {}, CANDS, always)
    assert O.skip_timing_problems({Q14: "s"}, {"x": ["c"]}, CANDS, always)
    assert O.skip_timing_problems({Q14: "s"}, {}, (), always)
    assert O.skip_timing_problems({Q14: "s"}, {}, (Q14, Q14), always)
    assert O.skip_timing_problems({Q14: ""}, {Q32: ["c"]}, CANDS, lambda a, b: True)


# ─── the registry's shape ────────────────────────────────────────────────────────────────────────────────────


def _reg(*entries: Any) -> bytes:
    return json.dumps({"_format_version": "1.0", "skips": list(entries)}).encode()


def test_a_missing_registry_skips_nothing_and_a_good_one_parses() -> None:
    assert O.parse_skips(None, "BASE") == {}
    assert O.parse_skips(_reg(_skip(Q14), _skip(Q32)), "BASE") == {Q14: _skip(Q14), Q32: _skip(Q32)}


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"",
        json.dumps({"skips": []}).encode(),
        json.dumps({"_format_version": "2.0", "skips": []}).encode(),
        json.dumps({"_format_version": "1.0", "skips": [], "x": 1}).encode(),
        json.dumps({"_format_version": "1.0", "skips": {}}).encode(),
        json.dumps([]).encode(),
        _reg("q"),
        _reg({"candidate": Q14, "reason": "not_servable_on_pinned_box"}),
        _reg({**_skip(Q14), "extra": 1}),
        _reg({**_skip(Q14), "candidate": " "}),
        _reg({**_skip(Q14), "candidate": 7}),
        _reg({**_skip(Q14), "reason": "engagement"}),
        _reg({**_skip(Q14), "reason": ["not_servable_on_pinned_box"]}),
        _reg({**_skip(Q14), "decided": "2027-1-10"}),
        _reg({**_skip(Q14), "decided": "20270110"}),
        _reg({**_skip(Q14), "decided": 20270110}),
        _reg(_skip(Q14), _skip(Q14)),
    ],
)
def test_a_malformed_registry_raises_naming_the_file(raw: bytes) -> None:
    with pytest.raises(O.OrderError, match=O.SKIPS_PATH):
        O.parse_skips(raw, "BASE")


def test_a_malformed_entry_is_named_by_index() -> None:
    with pytest.raises(O.OrderError, match="entry 1"):
        O.parse_skips(_reg(_skip(Q14), {**_skip(Q32), "reason": "x"}), "BASE")


def test_the_skip_reasons_are_the_prereg_ob13_causes_only() -> None:
    assert O.SKIP_REASONS == ("not_servable_on_pinned_box",)


# ─── the lint (lint_bf2_obligation.py::b4_skips_problems) ───────────────────────────────────────────────────


class _Repo:
    """A fake repo: each ref holds one skips registry (None: missing) and the PR changed ``changed``."""

    def __init__(self, base: Any, head: Any, changed: set[str]):
        self.files = {"BASE": base, "HEAD": head}
        self._changed = changed

    def blob(self, ref: str, path: str) -> bytes | None:
        assert path == O.SKIPS_PATH
        reg = self.files[ref]
        return reg if reg is None or isinstance(reg, bytes) else _reg(*reg)

    def changed(self, base: str) -> set[str]:
        return self._changed


ALONE = {O.SKIPS_PATH}


def _lint(base: Any, head: Any, changed: set[str] = ALONE) -> list[str]:
    return B.b4_skips_problems(_Repo(base, head, changed), "BASE")  # type: ignore[arg-type]


def test_lint_an_appended_skip_landing_alone_is_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    assert _lint([_skip(Q14)], [_skip(Q14), _skip(Q32)]) == []
    assert _lint(None, [_skip(Q14)]) == []
    assert _lint(None, None, {"x.py"}) == []


def test_lint_a_skip_on_main_dropped_or_edited_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    assert any("the skip of" in p and "is gone or changed" in p for p in _lint([_skip(Q14)], []))
    assert any("is gone or changed" in p for p in _lint([_skip(Q14)], None))
    edited = {**_skip(Q14), "decided": "2027-01-11"}
    assert any("is gone or changed" in p for p in _lint([_skip(Q14)], [edited]))


def test_lint_a_skip_landing_with_other_files_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    problems = _lint([], [_skip(Q14)], {*ALONE, "scripts/x.py"})
    assert any("a skip lands in a PR of its own" in p and "this PR" in p for p in problems), problems


@pytest.mark.parametrize("ref", ["BASE", "HEAD"])
def test_lint_a_malformed_registry_fails(monkeypatch: pytest.MonkeyPatch, ref: str) -> None:
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    regs = {"BASE": [_skip(Q14)], "HEAD": [_skip(Q14)]}
    regs[ref] = b"not json"
    problems = _lint(regs["BASE"], regs["HEAD"])
    assert len(problems) == 1 and problems[0].startswith("B4 skips:") and O.SKIPS_PATH in problems[0]


def test_lint_on_a_push_each_merged_pr_lands_its_skip_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The push-range split reads the SKIPS path, not the voids path (the generalised ``landed``)."""
    diffs = {"v" * 40: f"{O.SKIPS_PATH}\0", "u" * 40: "scripts/x.py\0"}
    logged: list[str] = []

    class Repo(_Repo):
        root = Path(".")

        def git(self, *args: str) -> str:
            if args[0] == "log":
                logged.append(args[-1])
                return "a-commit\n"
            order = ["v" * 40, "u" * 40]
            return "".join(diffs[c] for c in order[order.index(args[-2][:-2]) : order.index(args[-1]) + 1])

    units = [B._lint_git.PushUnit("v" * 40, {"number": 1}, ("v" * 40,), 0),
             B._lint_git.PushUnit("u" * 40, {"number": 2}, ("u" * 40,), 0)]  # fmt: skip
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setattr(B._lint_git, "push_units", lambda root, base: units)
    repo = Repo([], [_skip(Q14)], {*ALONE, "scripts/x.py"})
    assert B.b4_skips_problems(repo, "BASE") == []  # type: ignore[arg-type]
    assert logged == [O.SKIPS_PATH]
    diffs["v" * 40] = f"{O.SKIPS_PATH}\0scripts/y.py\0"
    problems = B.b4_skips_problems(repo, "BASE")  # type: ignore[arg-type]
    assert any("PR #1, which also changes ['scripts/y.py']" in p for p in problems), problems


def test_the_voids_lint_still_reads_its_own_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The generalisation keeps the voids registry on its own file and messages."""
    one = {"_format_version": "1.0", "voids": [{"fire_id": "b4_a", "reason": "r", "decided": "2027-01-10"}]}

    class Repo:
        def blob(self, ref: str, path: str) -> bytes | None:
            assert path == E.VOIDS_PATH
            return json.dumps(one).encode()

        def changed(self, base: str) -> set[str]:
            return {E.VOIDS_PATH, "scripts/x.py"}

    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    problems = B.b4_voids_problems(Repo(), "BASE")  # type: ignore[arg-type]
    assert any(p.startswith("B4 voids:") and "a void lands in a PR of its own" in p for p in problems), problems


def test_the_skips_lint_runs_in_the_obligation_lint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(B, "b4_append_only_problems", lambda repo, base: [])
    monkeypatch.setattr(B, "b4_voids_problems", lambda repo, base: [])
    monkeypatch.setattr(B, "b4_skips_problems", lambda repo, base: ["skips sentinel"])
    monkeypatch.setattr(B, "obligations", lambda table: {})

    class Repo:
        def blob(self, ref: str, path: str) -> bytes:
            return b""

    ctx = type("C", (), {"table": {}})()
    assert B.obligation_problems(Repo(), "BASE", ctx=ctx) == ["skips sentinel"]  # type: ignore[arg-type]


def test_the_real_repository_skips_registry_is_well_formed() -> None:
    path = REPO / O.SKIPS_PATH
    O.parse_skips(path.read_bytes() if path.exists() else None, "worktree")
