"""One B4 block (docs/plans/b4_harness_fence_approach.md, Revision 4): the start checks, the pushed block-open record,
and the markers the harness writes around each attempt.

The harness half runs ``run_benchmark``'s real loop with the sims stubbed, then hands the file it wrote to
``_b4_attempts.fire_problems``, the reader the analyzer uses: what the harness writes is what the verdict reads.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests._child_env import isolation_env
from tests.unit.test_b4_harness_fence import COMMIT, PIN, PINS, _load

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import _b4_attempts as A  # noqa: E402
import _b4_block as B  # noqa: E402
import _b4_fence as F  # noqa: E402
import _b4_launch as L  # noqa: E402
import _lint_git  # noqa: E402

FIRE = A.FireIdentity.of(PIN)
RUN = "0" * 32
_REAL_ORIGIN_REPO = B.origin_repo
_REAL_GH_API = _lint_git.gh_api
PROTECTED = [
    {"type": "deletion", "ruleset_id": 1},
    {"type": "non_fast_forward", "ruleset_id": 1},
    {"type": "required_signatures", "ruleset_id": 1},
]


def _gh_answer(value: Any = PROTECTED, error: str | None = None) -> Any:
    def gh_api(path: str, *, cwd: Path | None = None, hostname: str | None = None) -> Any:
        assert path == "repos/o/r/rules/branches/b4-fire-ledger?per_page=100"
        assert hostname == "github.com"
        if error is not None:
            raise _lint_git.GitUnavailable(error)
        return value

    return gh_api


@pytest.fixture(autouse=True)
def _ledger_protected(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches GitHub: the ledger's repository is ``o/r`` and its live rules answer "protected" unless a
    test says otherwise."""
    monkeypatch.setattr(B, "origin_repo", lambda checkout: "o/r")
    monkeypatch.setattr(_lint_git, "gh_api", _gh_answer())


# ─── start checks ────────────────────────────────────────────────────────


def test_b4_trials_only_narrows_in_ascending_order() -> None:
    assert B.requested_pairs(["fire_pit"], 3, None) == [("fire_pit", 1), ("fire_pit", 2), ("fire_pit", 3)]
    assert B.requested_pairs(["fire_pit", "sharp_rock"], 3, [3, 1]) == [
        ("fire_pit", 1),
        ("sharp_rock", 1),
        ("fire_pit", 3),
        ("sharp_rock", 3),
    ]
    for bad in ([4], [], [0]):
        with pytest.raises(L.LaunchRefused, match="--b4-trials"):
            B.requested_pairs(["fire_pit"], 3, bad)


def test_the_block_runs_exactly_the_pinned_arms_and_only_built_ones() -> None:
    B.check_arms(["B", "A"], PIN)
    with pytest.raises(L.LaunchRefused, match="not the pinned arm set"):
        B.check_arms(["A"], PIN)
    pins = B.F.Pins(data={**PINS, "arms": ["A", "maxim_all_off"]}, sha256="x")
    with pytest.raises(L.LaunchRefused, match="prereq 1"):
        B.check_arms(["A", "maxim_all_off"], pins)


def test_the_emission_check_refuses_until_the_smoke_lane_exists() -> None:
    import _provenance

    projected = (*_provenance._EVIDENCE_TOP, *_provenance._EVIDENCE_PROVENANCE)
    problems = B.emission_problems(projected, smoke_lane=False)
    assert "the emission check's smoke lane (prereq 6b) does not exist yet" in problems
    # served_model_identity (#1632) is the one stamp still unprojected; prereq 4's two are projected now.
    assert any("served_model_identity" in p for p in problems), problems
    assert not any("semantic_components" in p or "aut_turn" in p for p in problems), problems
    assert B.emission_problems(B.FENCE_STAMP_KEYS, smoke_lane=True) == []
    # The fence reads these from sims[0] (prereq 6a, prereq 4): dropping any from the projection refuses.
    for key in ("ts", "global_seed", "provenance_schema", "semantic_components", "aut_turn"):
        assert key in B.FENCE_STAMP_KEYS
        assert any(key in p for p in B.emission_problems([k for k in B.FENCE_STAMP_KEYS if k != key], smoke_lane=True))


def test_the_harness_always_runs_the_emission_check_with_no_smoke_lane() -> None:
    """Until prereq 6 builds the lane, the only call site passes smoke_lane=False: no B4 block can start."""
    source = (_SCRIPTS / "benchmark_cross_session.py").read_text()
    assert source.count("_b4_block.emission_problems(") == 1
    assert "(*_provenance._EVIDENCE_TOP, *_provenance._EVIDENCE_PROVENANCE), smoke_lane=False" in source


def test_a_torn_fire_file_refuses_the_block(tmp_path: Path) -> None:
    out = tmp_path / "b4_fire-1.jsonl"
    out.write_text('{"record_kind": "harness_row"}\n{"torn\n')
    with pytest.raises(L.LaunchRefused, match="line 2 is not JSON"):
        B.read_fire(out)


def test_a_record_from_another_fire_refuses_the_block(tmp_path: Path) -> None:
    out = tmp_path / "b4_fire-1.jsonl"
    other = A.FireIdentity(fire_id="b4_fire-1", pins_sha256="0" * 64, commit=COMMIT)
    out.write_text(json.dumps(A.block_close_record(other, RUN, "complete", [], 1_765_756_800.0)) + "\n")
    with pytest.raises(L.LaunchRefused, match="not one fire"):
        B.plan_block(tmp_path, out, PIN, [("fire_pit", 1)], ledger=[], evidence_judge=lambda rows: [])


def test_a_block_with_nothing_runnable_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(A, "ancestors_for", lambda repo, shas: {COMMIT: True})
    ledger = [A.ledger_record(FIRE, RUN, [("fire_pit", 1, 1)], 1_765_756_800.0)]
    with pytest.raises(L.LaunchRefused, match="no requested trial is runnable"):
        B.plan_block(tmp_path, tmp_path / "b4_fire-1.jsonl", PIN, [("fire_pit", 1)], ledger=ledger, evidence_judge=list)


# ─── the ledger record and its push ──────────────────────────────────────


def _good_record() -> dict[str, Any]:
    pins_sha = "a" * 64
    fire = A.FireIdentity(fire_id="b4_fire-1", pins_sha256=pins_sha, commit=COMMIT)
    return A.ledger_record(fire, RUN, [("fire_pit", 1, 1)], 1_765_756_800.0)


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"fire_id": "/Users/someone"}, "fire_id"),
        ({"harness_run_id": "host.local"}, "harness_run_id"),
        ({"utc": "today"}, "utc"),
        ({"planned": [["/tmp/x", 1, 1]]}, "planned entry"),
        ({"planned": [["fire_pit", 1, 3]]}, "planned entry"),
        ({"planned": []}, "plans nothing"),
        ({"host": "box"}, "closed set"),
    ],
)
def test_the_ledger_record_admits_only_closed_values(change: dict[str, Any], fragment: str) -> None:
    assert B.ledger_value_problems(_good_record(), ["fire_pit"]) == []
    problems = B.ledger_value_problems({**_good_record(), **change}, ["fire_pit"])
    assert any(fragment in p for p in problems), problems


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, **isolation_env(), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout.strip()


def _tip(checkout: Path) -> str:
    return _git(checkout, "rev-parse", "HEAD")


@pytest.fixture
def ledger_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout on the ledger branch with a bare origin, signing with a throwaway ssh key."""
    if shutil.which("ssh-keygen") is None:
        pytest.skip("ssh-keygen is not installed")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    repo = tmp_path / "ledger"
    repo.mkdir()
    key = tmp_path / "key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    _git(repo, "init", "-q", "-b", A.LEDGER_BRANCH)
    for name, value in (
        ("user.email", "t@example.invalid"),
        ("user.name", "t"),
        ("gpg.format", "ssh"),
        ("user.signingkey", str(key)),
    ):
        _git(repo, "config", name, value)
    _git(repo, "commit", "-q", "--allow-empty", "--no-gpg-sign", "-m", "ledger root")
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "-u", "origin", A.LEDGER_BRANCH)
    return repo


@pytest.mark.parametrize(
    ("answer", "fragment"),
    [
        (_gh_answer([{"type": "deletion"}]), "no active ['non_fast_forward', 'required_signatures'] rule"),
        (_gh_answer(PROTECTED[:2]), "no active ['required_signatures'] rule"),
        (_gh_answer([]), "no active ['deletion', 'non_fast_forward', 'required_signatures'] rule"),
        (_gh_answer(error="gh api x: HTTP 403"), "cannot read o/r's rules on b4-fire-ledger: gh api x: HTTP 403"),
        (_gh_answer({}), "not a list"),
    ],
    ids=["one-rule", "unsigned-allowed", "unprotected", "read-fails", "not-a-list"],
)
def test_an_unprotected_or_unreadable_ledger_refuses_the_push(
    ledger_checkout: Path, monkeypatch: pytest.MonkeyPatch, answer: Any, fragment: str
) -> None:
    """OB17: GitHub must report the ledger protected at the point of use; anything else refuses before a commit."""
    monkeypatch.setattr(_lint_git, "gh_api", answer)
    before = _tip(ledger_checkout)
    with pytest.raises(L.LaunchRefused) as refused:
        B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=before)
    assert fragment in str(refused.value)
    assert _tip(ledger_checkout) == before and not (ledger_checkout / "fires").exists()


@pytest.mark.parametrize(
    ("url", "repo"),
    [
        ("https://github.com/dennys246/Maxim.git", "dennys246/maxim"),
        ("https://github.com/Dennys246/Maxim", "dennys246/maxim"),
        ("git@github.com:dennys246/Maxim.git", "dennys246/maxim"),
        ("ssh://git@github.com/dennys246/Maxim.git", "dennys246/maxim"),
        ("https://example.com/dennys246/Maxim.git", None),
        ("/tmp/origin.git", None),
        ("https://github.com/dennys246/Maxim/extra", None),
    ],
)
def test_the_ledger_repository_is_the_origin_on_github(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, repo: str | None
) -> None:
    """Delta round 5: gh's ``{owner}/{repo}`` prefers GH_REPO, a set default and ``upstream`` over ``origin``, so
    the protection check names the repository from ``origin`` itself, the remote the push uses."""
    monkeypatch.setattr(B, "origin_repo", _REAL_ORIGIN_REPO)
    checkout = tmp_path / "c"
    checkout.mkdir()
    _git(checkout, "init", "-q")
    _git(checkout, "remote", "add", "origin", url)
    _git(checkout, "remote", "add", "upstream", "https://github.com/someone/else.git")
    monkeypatch.setenv("GH_REPO", "someone/else")
    if repo is None:
        with pytest.raises(L.LaunchRefused, match="is not a github.com repository"):
            B.origin_repo(checkout)
    else:
        assert B.origin_repo(checkout) == repo


def test_a_push_url_elsewhere_refuses_the_origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Delta round 6, executor: ``git push origin`` follows ``remote.origin.pushurl``, so the check must vouch for
    the repository the push goes to, not only the one the fetch reads."""
    monkeypatch.setattr(B, "origin_repo", _REAL_ORIGIN_REPO)
    checkout = tmp_path / "c"
    checkout.mkdir()
    _git(checkout, "init", "-q")
    _git(checkout, "remote", "add", "origin", "https://github.com/o/r.git")
    _git(checkout, "config", "remote.origin.pushurl", "https://github.com/O/R")
    assert B.origin_repo(checkout) == "o/r"
    _git(checkout, "config", "--add", "remote.origin.pushurl", "https://github.com/fork/r.git")
    with pytest.raises(L.LaunchRefused, match="fetches and pushes to different repositories"):
        B.origin_repo(checkout)


def test_the_protection_check_reads_the_rules_of_the_checkouts_own_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, Path | None, str | None]] = []

    def gh_api(path: str, *, cwd: Path | None = None, hostname: str | None = None) -> Any:
        asked.append((path, cwd, hostname))
        return PROTECTED

    monkeypatch.setattr(B, "origin_repo", lambda checkout: f"owner/{checkout.name}")
    monkeypatch.setattr(_lint_git, "gh_api", gh_api)
    assert B.ledger_protection_problems(tmp_path / "ledger-repo") == []
    assert asked == [
        ("repos/owner/ledger-repo/rules/branches/b4-fire-ledger?per_page=100", tmp_path / "ledger-repo", "github.com")
    ]


def test_the_real_gh_helper_pins_the_host_over_gh_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OB17 follow-up (owner, 2026-12-15): ``GH_HOST`` must not move the protection read to another server, so the
    real helper passes ``--hostname`` ahead of the path; without ``hostname`` the command is unchanged."""
    seen: list[list[str]] = []

    class Done:
        returncode, stdout, stderr = 0, json.dumps(PROTECTED), ""

    monkeypatch.setattr(_lint_git, "gh_api", _REAL_GH_API)
    monkeypatch.setattr(_lint_git.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or Done())
    monkeypatch.setenv("GH_HOST", "example.invalid")
    assert B.ledger_protection_problems(tmp_path) == []
    assert seen == [["gh", "api", "--hostname", "github.com", "repos/o/r/rules/branches/b4-fire-ledger?per_page=100"]]
    _lint_git.gh_api("repos/x/y")
    assert seen[-1] == ["gh", "api", "repos/x/y"]


def test_a_missing_gh_refuses_the_push(ledger_checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real gh helper, with no gh on PATH: a refusal naming the read, never a pass."""
    monkeypatch.setattr(_lint_git, "gh_api", _REAL_GH_API)
    monkeypatch.setenv("PATH", str(ledger_checkout / "no-bin"))
    problems = B.ledger_protection_problems(ledger_checkout)
    assert len(problems) == 1 and problems[0].startswith("cannot read o/r's rules on b4-fire-ledger: gh api")


def test_the_block_open_record_is_signed_and_pushed(ledger_checkout: Path) -> None:
    pushed = B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=_tip(ledger_checkout))
    assert pushed == _git(ledger_checkout, "rev-parse", f"origin/{A.LEDGER_BRANCH}")
    assert _git(ledger_checkout, "cat-file", "-p", pushed).count("-----BEGIN SSH SIGNATURE-----") == 1
    shown = _git(ledger_checkout, "show", f"{pushed}:{A.ledger_path('b4_fire-1', RUN)}")
    assert json.loads(shown) == _good_record()
    with pytest.raises(L.LaunchRefused, match="already holds"):
        B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=_tip(ledger_checkout))


def test_a_failed_push_refuses_the_block(ledger_checkout: Path) -> None:
    _git(ledger_checkout, "remote", "set-url", "origin", str(ledger_checkout.parent / "gone.git"))
    with pytest.raises(L.LaunchRefused, match="pulling"):
        B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=_tip(ledger_checkout))


def test_the_ledger_checkout_must_be_clean_and_on_the_branch(ledger_checkout: Path) -> None:
    (ledger_checkout / "stray").write_text("x")
    with pytest.raises(L.LaunchRefused, match="uncommitted"):
        B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=_tip(ledger_checkout))
    (ledger_checkout / "stray").unlink()
    _git(ledger_checkout, "checkout", "-q", "-b", "other")
    with pytest.raises(L.LaunchRefused, match="not b4-fire-ledger"):
        B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=_tip(ledger_checkout))


# ─── the harness loop: markers around each attempt ───────────────────────


@pytest.fixture(scope="module")
def harness() -> Any:
    from tests.unit.test_b4_harness_fence import _load

    return _load("benchmark_cross_session")


def _run(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fail_on: str | None, exc: Any = None) -> Any:
    out = tmp_path / "b4_fire-1.jsonl"
    events: list[str] = []
    monkeypatch.setattr(harness, "b4_block_preflight", lambda b4: events.append("preflight"))
    monkeypatch.setattr(harness, "_assert_failure_class_matches_yaml", lambda sc: None)
    monkeypatch.setattr(harness, "_is_cloud_model", lambda model: False)
    monkeypatch.setattr(harness, "copy_home_for_resume", lambda src, dst, *, digest: "d1")

    def push(checkout: Path, record: dict[str, Any], scenarios: Any, *, planned_tip: str) -> str:
        assert planned_tip == "tip"
        events.append("push")
        assert not out.exists() or "b4_attempt_open" not in out.read_text()
        return "tip"

    monkeypatch.setattr(harness._b4_block, "push_block_open", push)

    def sim(**kwargs: Any) -> Any:
        arm = "B" if kwargs["resume_session"] else "A"
        if arm == fail_on:
            raise exc
        return harness.SimResult(
            session_id=f"s_{arm}",
            data_home=kwargs["data_home"],
            report={"cost_usd": 0.0},
            actions=[],
            evidence={"harness_run_id": RUN, "executed_git_hash": COMMIT},
            b4={"row_dir": "x"},
        )

    monkeypatch.setattr(harness, "run_one_sim", sim)
    b4 = harness.B4Launch(
        pins=PIN,
        pinned_config_dir=tmp_path,
        workdir=tmp_path,
        language_model="m",
        server_port=8100,
        supervisor_kill_s=60,
    )
    planned = (("fire_pit", 1, 1), ("fire_pit", 2, 2))
    block = B.Block(
        fire=FIRE, run_id=RUN, planned=planned, arms=PIN.arms, ledger_tip="tip", seed_base=PIN.data["seed_base"]
    )
    kwargs = dict(
        out_path=out,
        workdir=tmp_path / "work",
        arms=("A", "B"),
        scenarios=("fire_pit",),
        trials=2,
        model="m",
        cost_cap=100.0,
        max_turns=1,
        seed_base=0,
        mock=False,
        b4=b4,
        b4_block=block,
        b4_ledger=tmp_path,
    )
    raised = None
    try:
        harness.run_benchmark(**kwargs)
    except BaseException as caught:  # noqa: BLE001 - the test inspects what the loop let through
        raised = caught
    records = [json.loads(line) for line in out.read_text().splitlines()]
    ledger = [A.ledger_record(FIRE, RUN, planned, 1_765_756_800.0)]
    return events, records, ledger, raised


def _kinds(records: list[dict[str, Any]]) -> list[str]:
    return [f"{r['record_kind']}:{r.get('arm') or (r.get('b4') or {}).get('cause') or ''}" for r in records]


def test_a_clean_block_brackets_each_attempt(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events, records, ledger, raised = _run(harness, tmp_path, monkeypatch, fail_on=None)
    assert raised is None and events == ["preflight", "push"]
    assert _kinds(records) == [
        "b4_attempt_open:",
        "harness_row:A",
        "harness_row:B",
        "b4_attempt_close:complete",
        "b4_attempt_open:",
        "harness_row:A",
        "harness_row:B",
        "b4_attempt_close:complete",
        "b4_block_close:complete",
    ]
    assert [r["b4"]["attempt"] for r in records if r["record_kind"] == "harness_row"] == [1, 1, 2, 2]
    assert all(r["b4"]["pins_sha256"] == PIN.sha256 and r["b4"]["harness_run_id"] == RUN for r in records)
    assert records[-1]["b4"]["not_started"] == []
    assert A.fire_problems(records, ledger, FIRE) == []


@pytest.mark.parametrize(
    ("exc_name", "cause"),
    [("BlockHalt", "block_halt"), ("SystemicLLMFailure", "systemic_llm"), ("CostCapExceeded", "cost_cap")],
)
def test_a_typed_stop_closes_the_attempt_and_lists_the_rest(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_name: str, cause: str
) -> None:
    exc_type = getattr(harness._b4_launch, exc_name, None) or getattr(harness, exc_name)
    events, records, ledger, raised = _run(harness, tmp_path, monkeypatch, fail_on="B", exc=exc_type("stop"))
    assert isinstance(raised, exc_type)
    assert _kinds(records) == [
        "b4_attempt_open:",
        "harness_row:A",
        "harness_row:B",
        f"b4_attempt_close:{cause}",
        f"b4_block_close:{cause}",
    ]
    failed = records[2]
    assert failed["status"] == "failed" and failed["b4"]["attempt"] == 1 and failed["b4"]["fire_id"] == "b4_fire-1"
    assert records[-1]["b4"]["not_started"] == [["fire_pit", 2, 2]]
    assert A.fire_problems(records, ledger, FIRE) == []
    consumed, untyped = A.consumed_attempts(("fire_pit", 2), records, ledger)
    assert (consumed, untyped) == (set(), set())  # the unopened attempt is returned, not spent


def test_an_untyped_stop_writes_no_close(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events, records, ledger, raised = _run(harness, tmp_path, monkeypatch, fail_on="B", exc=KeyboardInterrupt())
    assert isinstance(raised, KeyboardInterrupt)
    assert not [r for r in records if r["record_kind"] in (A.CLOSE, A.BLOCK_CLOSE)]
    assert A.trial_state(("fire_pit", 1), records, ledger, PIN, ancestors={}, evidence_judge=list).state == A.EXHAUSTED
    assert A.trial_state(("fire_pit", 2), records, ledger, PIN, ancestors={}, evidence_judge=list).state == A.EXHAUSTED


def test_a_failed_push_opens_nothing(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> str:
        raise L.LaunchRefused("push failed")

    monkeypatch.setattr(harness._b4_block, "push_block_open", refuse)
    monkeypatch.setattr(harness, "b4_block_preflight", lambda b4: None)
    monkeypatch.setattr(harness, "_assert_failure_class_matches_yaml", lambda sc: None)
    out = tmp_path / "b4_fire-1.jsonl"
    b4 = harness.B4Launch(
        pins=PIN,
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
        arms=PIN.arms,
        ledger_tip="tip",
        seed_base=PIN.data["seed_base"],
    )
    with pytest.raises(L.LaunchRefused):
        harness.run_benchmark(
            out_path=out,
            workdir=tmp_path / "w",
            arms=("A", "B"),
            scenarios=("fire_pit",),
            trials=1,
            model="m",
            cost_cap=1.0,
            max_turns=1,
            seed_base=0,
            mock=False,
            b4=b4,
            b4_block=block,
            b4_ledger=tmp_path,
        )
    assert not out.exists() or out.read_text() == ""


def test_every_marker_is_fsynced(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A marker that sits in a buffer when the box dies reads as an untyped stop: each one is synced on write."""
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(B.os, "fsync", lambda fd: (synced.append(fd), real(fd)))
    _, records, _, _ = _run(harness, tmp_path, monkeypatch, fail_on=None)
    assert len(synced) == sum(r["record_kind"] in A.MARKER_KINDS for r in records) == 5


def test_a_git_failure_never_reads_as_not_on_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor/Architecture round: ancestry that cannot be established refuses the block, instead of failing a
    passing attempt 1 and buying an attempt 2."""
    monkeypatch.setattr(A, "ancestors_for", lambda repo, shas: {})
    with pytest.raises(L.LaunchRefused, match="cannot establish"):
        B.plan_block(tmp_path, tmp_path / "b4_fire-1.jsonl", PIN, [("fire_pit", 1)], ledger=[], evidence_judge=list)


def test_block_open_refuses_an_unplanned_or_repeated_attempt(tmp_path: Path) -> None:
    block = B.Block(
        fire=FIRE,
        run_id=RUN,
        planned=(("fire_pit", 1, 1), ("fire_pit", 2, 1)),
        arms=PIN.arms,
        ledger_tip="tip",
        seed_base=PIN.data["seed_base"],
    )
    with (tmp_path / "f.jsonl").open("a") as out_f:
        with pytest.raises(RuntimeError, match="not the next planned"):
            block.open(out_f, ("fire_pit", 3, 1))
        block.open(out_f, ("fire_pit", 1, 1))
        with pytest.raises(RuntimeError, match="not the next planned"):
            block.open(out_f, ("fire_pit", 2, 1))  # the first is still open
        block.close(out_f, A.COMPLETE)
        with pytest.raises(RuntimeError, match="not the next planned"):
            block.open(out_f, ("fire_pit", 1, 1))  # already opened


# ─── the pinned checkout (OB10, OB14) ────────────────────────────────────


def _pinned_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Any]:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "run"
    (repo / "scripts").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "scripts" / "x.py").write_text("x = 1\n")
    (repo / "src" / "y.py").write_text("y = 1\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "--no-gpg-sign", "-m", "root")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", head)
    monkeypatch.setattr(A.F, "VERSION_BOUNDARY", head)
    pins = B.F.Pins(data={**PINS, "commit": head}, sha256=PIN.sha256)
    return repo, pins


def test_check_code_passes_only_a_clean_checkout_at_the_pinned_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, pins = _pinned_repo(tmp_path, monkeypatch)
    B.check_code(repo, pins)
    (repo / "scripts" / "x.py").write_text("x = 2\n")
    with pytest.raises(L.LaunchRefused, match="differs from HEAD"):
        B.check_code(repo, pins)
    (repo / "scripts" / "x.py").write_text("x = 1\n")
    other = B.F.Pins(data={**PINS, "commit": "e" * 40}, sha256=PIN.sha256)
    with pytest.raises(L.LaunchRefused, match="is not the pinned commit"):
        B.check_code(repo, other)
    _git(repo, "update-ref", "refs/remotes/origin/main", _git(repo, "commit-tree", "-m", "x", "HEAD^{tree}"))
    with pytest.raises(L.LaunchRefused, match="first-parent"):
        B.check_code(repo, pins)


# ─── a stranded ledger commit, and a rejected push ───────────────────────


def test_a_rejected_push_leaves_nothing_for_the_next_block(ledger_checkout: Path) -> None:
    """Executor round, blocker 1: the remote refuses the push. The checkout is reset, so the next block's push does
    not carry the refused record."""
    origin = ledger_checkout.parent / "origin.git"
    hook = origin / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    first = _good_record()
    before = _git(ledger_checkout, "rev-parse", "HEAD")
    with pytest.raises(L.LaunchRefused, match="git push"):
        B.push_block_open(ledger_checkout, first, ["fire_pit"], planned_tip=_tip(ledger_checkout))
    assert _git(ledger_checkout, "rev-parse", "HEAD") == before
    assert not (ledger_checkout / A.ledger_path("b4_fire-1", RUN)).exists()
    hook.unlink()
    second = {**first, "harness_run_id": "1" * 32}
    B.push_block_open(ledger_checkout, second, ["fire_pit"], planned_tip=_tip(ledger_checkout))
    names = _git(ledger_checkout, "ls-tree", "-r", "--name-only", f"origin/{A.LEDGER_BRANCH}").split()
    assert names == [A.ledger_path("b4_fire-1", "1" * 32)]


def test_a_checkout_ahead_of_the_remote_is_refused(ledger_checkout: Path) -> None:
    _git(ledger_checkout, "commit", "-q", "--allow-empty", "--no-gpg-sign", "-m", "stranded")
    with pytest.raises(L.LaunchRefused, match="is not at origin"):
        B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=_tip(ledger_checkout))


# ─── main and the harness's own refusals ─────────────────────────────────


def test_a_non_b4_run_refuses_a_fire_file(harness: Any, tmp_path: Path) -> None:
    out = tmp_path / "b4_fire-1.jsonl"
    out.write_text(json.dumps(A.block_close_record(FIRE, RUN, "complete", [], 1_765_756_800.0)) + "\n")
    with pytest.raises(ValueError, match="B4 fire's file"):
        harness.run_benchmark(
            out_path=out,
            workdir=tmp_path / "w",
            arms=("A",),
            scenarios=("fire_pit",),
            trials=1,
            model="m",
            cost_cap=1.0,
            max_turns=1,
            seed_base=0,
            mock=True,
            resume=True,
        )
    assert "b4_block_close" in out.read_text() and not (tmp_path / "b4_fire-1.jsonl.resume-bak").exists()


def test_a_block_needs_the_b4_mode(harness: Any, tmp_path: Path) -> None:
    block = B.Block(
        fire=FIRE,
        run_id=RUN,
        planned=(("fire_pit", 1, 1),),
        arms=PIN.arms,
        ledger_tip="tip",
        seed_base=PIN.data["seed_base"],
    )
    with pytest.raises(ValueError, match="only in the B4 launch mode"):
        harness.run_benchmark(
            out_path=tmp_path / "o.jsonl",
            workdir=tmp_path / "w",
            arms=("A",),
            scenarios=("fire_pit",),
            trials=1,
            model="m",
            cost_cap=1.0,
            max_turns=1,
            seed_base=0,
            mock=True,
            b4_block=block,
        )


def test_a_duplicate_key_stops_untyped(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """N3: the key carries the attempt, a duplicate raises DuplicateRecord (exit 7), and no close is written."""
    out = tmp_path / "b4_fire-1.jsonl"
    # A marker line is skipped by the key loader; the row beside it holds the key the block is about to emit.
    prior = A.block_close_record(FIRE, "9" * 32, "complete", [], 1_765_756_800.0)
    row = {
        # B4 rows carry the B4 experiment id (prereq 6), and the id is part of the record key.
        "experiment": harness._b4_fence.B4_EXPERIMENT_ID,
        "record_kind": "harness_row",
        "trial_pair_id": 1,
        "arm": "A",
        "scenario": "fire_pit",
        "b4": {"attempt": 1},
    }
    out.write_text(json.dumps(prior) + "\n" + json.dumps(row) + "\n")
    _, records, _, raised = _run(harness, tmp_path, monkeypatch, fail_on=None)
    assert isinstance(raised, harness.DuplicateRecord)
    assert [r["record_kind"] for r in records[2:]] == ["b4_attempt_open"]


@pytest.fixture
def stub_main(harness: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(harness._provenance, "assert_repo_interpreter", lambda *a, **k: None)
    monkeypatch.setattr(harness._provenance, "executed_code_provenance", lambda *a, **k: {})
    monkeypatch.setattr(harness, "_resolve_maxim_binary", lambda: "maxim")
    # The pins here are a confirmatory fire's, which 7b-2a's phase preflight refuses; its own tests are in
    # test_b4_prereq7b2_harness.py, and these tests read the checks after it.
    monkeypatch.setattr(harness._b4_block, "check_phase", lambda *a, **k: None)
    monkeypatch.setattr(
        harness,
        "_b4_launch_from_args",
        lambda args, workdir: harness.B4Launch(
            pins=PIN,
            pinned_config_dir=workdir,
            workdir=workdir,
            language_model="m",
            server_port=8100,
            supervisor_kill_s=60,
        ),
    )
    return harness


def _argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--out",
        str(tmp_path / "b4_fire-1.jsonl"),
        "--workdir",
        str(tmp_path / "w"),
        "--b4-pins",
        str(tmp_path),
        "--arms",
        "A,B",
        "--scenario",
        "fire_pit",
        *extra,
    ]


@pytest.mark.parametrize(
    ("raise_from", "exc_name", "code"),
    [
        ("_b4_block_from_args", "LaunchRefused", 3),
        ("run_benchmark", "DuplicateRecord", 7),
        ("run_benchmark", "LaunchRefused", 3),
    ],
)
def test_main_maps_b4_refusals_to_typed_exits(
    stub_main: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raise_from: str, exc_name: str, code: int
) -> None:
    harness = stub_main
    exc_type = getattr(harness, exc_name, None) or getattr(L, exc_name)
    block = B.Block(
        fire=FIRE,
        run_id=RUN,
        planned=(("fire_pit", 1, 1),),
        arms=PIN.arms,
        ledger_tip="tip",
        seed_base=PIN.data["seed_base"],
    )

    def boom(*a: Any, **k: Any) -> Any:
        raise exc_type("x")

    monkeypatch.setattr(harness, "_b4_block_from_args", lambda *a: block)
    monkeypatch.setattr(harness, "run_benchmark", lambda **k: {})
    monkeypatch.setattr(harness, raise_from, boom)
    assert harness.main(_argv(tmp_path)) == code


def test_the_block_args_refuse_a_wrong_file_and_allow_dirty(
    stub_main: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    harness = stub_main
    monkeypatch.setattr(harness._b4_block, "check_code", lambda repo, pins: None)
    seen: list[str] = []
    monkeypatch.setattr(harness, "run_benchmark", lambda **k: seen.append("ran") or {})
    ledger = ["--b4-ledger", str(tmp_path)]

    def refusal(argv: list[str]) -> str:
        assert harness.main(argv) == 3
        return capsys.readouterr().err

    assert "--allow-dirty is refused" in refusal(_argv(tmp_path, "--allow-dirty", *ledger))
    argv = _argv(tmp_path, *ledger)
    argv[1] = str(tmp_path / "other.jsonl")
    assert "the fire's one file" in refusal(argv)
    # The right file name gets as far as the emission check, which refuses every block until prereq 6.
    assert "emission check (S5)" in refusal(_argv(tmp_path, *ledger))
    assert seen == []


def test_the_harness_and_the_analyzer_read_the_ledger_from_the_pinned_root(
    stub_main: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """OB17: both shipped readers pass the pins' ``ledger_root``, so a recreated ledger is refused on both paths."""
    harness = stub_main
    roots: list[str] = []

    def read_ledger(repo: Path, fire_id: str, *, root: str) -> Any:
        roots.append(root)
        raise A.LedgerUnavailable("stop here")

    monkeypatch.setattr(harness._b4_attempts, "read_ledger", read_ledger)
    monkeypatch.setattr(harness._b4_block, "check_code", lambda repo, pins: None)
    monkeypatch.setattr(harness._b4_block, "emission_problems", lambda *a, **k: [])
    monkeypatch.setattr(harness, "run_benchmark", lambda **k: {})
    assert harness.main(_argv(tmp_path, "--b4-ledger", str(tmp_path))) == 3
    assert "stop here" in capsys.readouterr().err
    analyzer = _load("analyze_exp37")
    monkeypatch.setattr(A, "pinned_checkout_problems", lambda repo, pins: [])
    monkeypatch.setattr(A, "read_ledger", read_ledger)
    assert "No attempt verdict: stop here" in analyzer._b4_attempts_section(tmp_path, [], PIN, {})
    assert roots == [PIN.ledger_root, PIN.ledger_root]


def test_a_ledger_checkout_on_another_repository_refuses_the_block(
    stub_main: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Delta round 5: the plan reads this repo's origin and the push writes the ledger checkout's; one repository."""
    harness = stub_main
    monkeypatch.setattr(harness._b4_block, "check_code", lambda repo, pins: None)
    monkeypatch.setattr(B, "origin_repo", lambda checkout: "o/r" if checkout == tmp_path else "o/fork")
    monkeypatch.setattr(harness, "run_benchmark", lambda **k: {})
    assert harness.main(_argv(tmp_path, "--b4-ledger", str(tmp_path))) == 3
    assert "--b4-ledger's origin is not this repository's origin" in capsys.readouterr().err


def test_a_ledger_that_moved_since_the_plan_refuses_the_block(ledger_checkout: Path) -> None:
    """Architecture delta round: another block pushed between this one's plan and its push, and may have planned
    the same attempt. This block is refused and re-plans; nothing of it reaches the ledger."""
    planned = _tip(ledger_checkout)
    other = {**_good_record(), "harness_run_id": "2" * 32}
    B.push_block_open(ledger_checkout, other, ["fire_pit"], planned_tip=planned)
    with pytest.raises(L.LaunchRefused, match="ledger moved since this block planned"):
        B.push_block_open(ledger_checkout, _good_record(), ["fire_pit"], planned_tip=planned)
    names = _git(ledger_checkout, "ls-tree", "-r", "--name-only", f"origin/{A.LEDGER_BRANCH}").split()
    assert names == [A.ledger_path("b4_fire-1", "2" * 32)]


# ─── prereq 6a: the chain runner (docs/plans/b4_prereq6_harness_approach.md) ───────────────────────────


def _run_chains(
    harness: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_home_suffix: str | None = None,
    prior_goals: dict[str, str] | None = None,
    arms: tuple[str, ...] = ("A", "B", "C_prior", "C"),
) -> tuple[list[dict[str, Any]], Any]:
    """The B4 loop over every Maxim chain whose launch is a plain ``maxim --sim``, two scenarios, a stub child."""
    out = tmp_path / "b4_fire-1.jsonl"
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(harness, "b4_block_preflight", lambda b4: None)
    monkeypatch.setattr(harness, "_assert_failure_class_matches_yaml", lambda sc: None)
    monkeypatch.setattr(harness, "_is_cloud_model", lambda model: False)
    monkeypatch.setattr(harness, "copy_home_for_resume", lambda src, dst, *, digest: "d1")
    monkeypatch.setattr(harness._b4_block, "push_block_open", lambda *a, **k: "tip")
    monkeypatch.setattr(
        harness, "B4_PRIOR_GOAL", {"C_prior": "a fire-free arc"} if prior_goals is None else prior_goals
    )

    def sim(**kwargs: Any) -> Any:
        calls.append(kwargs)
        home = Path(kwargs["data_home"])
        if fail_home_suffix is not None and home.name.endswith(fail_home_suffix):
            raise RuntimeError("child died")
        return harness.SimResult(
            session_id=f"s_{home.name}",
            data_home=home,
            report={"cost_usd": 0.0},
            actions=[],
            evidence={"harness_run_id": RUN},
            b4={"row_dir": "x"},
        )

    monkeypatch.setattr(harness, "run_one_sim", sim)
    planned = (("fire_pit", 1, 1), ("deceptive_fire", 1, 2))
    block = B.Block(fire=FIRE, run_id=RUN, planned=planned, arms=arms, ledger_tip="tip", seed_base=500)
    b4 = harness.B4Launch(
        pins=PIN,
        pinned_config_dir=tmp_path,
        workdir=tmp_path,
        language_model="m",
        server_port=8100,
        supervisor_kill_s=60,
    )
    harness.run_benchmark(
        out_path=out,
        workdir=tmp_path / "work",
        arms=arms,
        scenarios=("fire_pit", "deceptive_fire"),
        trials=1,
        model="m",
        cost_cap=100.0,
        max_turns=1,
        seed_base=500,
        mock=False,
        b4=b4,
        b4_block=block,
        b4_ledger=tmp_path,
    )
    return [json.loads(line) for line in out.read_text().splitlines()], calls


def test_each_attempt_runs_its_chains_in_the_drawn_order(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, calls = _run_chains(harness, tmp_path, monkeypatch)
    for scenario in ("fire_pit", "deceptive_fire"):
        order = F.arm_order(501, scenario, ["A", "B", "C_prior", "C"])
        opened = [r for r in records if r["record_kind"] == "b4_attempt_open" and r["scenario"] == scenario]
        assert opened[0]["b4"]["chain_order"] == F.chain_order(501, scenario, ["A", "B", "C_prior", "C"])
        rows = [r for r in records if r["record_kind"] == "harness_row" and r["scenario"] == scenario]
        assert [r["arm"] for r in rows] == order
        assert [r["b4"]["chain_position"] for r in rows] == list(range(4))
        assert {r["experiment"] for r in rows} == {F.B4_EXPERIMENT_ID} and {r["seed"] for r in rows} == {501}
        mine = [c for c in calls if f"_{scenario}_" in Path(c["data_home"]).name]
        assert [Path(c["data_home"]).name for c in mine] == [f"trial001_{scenario}_{a}" for a in order]
        by_arm = dict(zip(order, mine, strict=True))
        assert by_arm["B"]["resume_session"] == f"s_trial001_{scenario}_A"
        assert by_arm["C"]["resume_session"] == f"s_trial001_{scenario}_C_prior"  # its own scenario's prior (SF1)
        assert by_arm["C_prior"]["goal"] == "a fire-free arc" and by_arm["C_prior"]["resume_session"] is None
        assert by_arm["A"]["goal"] == harness.SCENARIO_GOAL[scenario]
        assert {c["seed"] for c in mine} == {501}


def test_an_unbuilt_arm_launch_is_refused_by_name(harness: Any) -> None:
    for arm in ("maxim_all_off", *F.BARE_ARMS):
        with pytest.raises(RuntimeError, match="not built"):
            harness._b4_goal(arm, "fire_pit")
    with pytest.raises(RuntimeError, match="prereq 2"):
        harness._b4_goal("C_prior", "fire_pit")


def test_the_seed_is_an_argv_slot(tmp_path: Path) -> None:
    for name in L.CONFIG_FILES:
        (tmp_path / name).write_text("{}")
    rows = L.prepare_row(tmp_path / "r_launch", data_home=tmp_path / "r", pinned_config_dir=tmp_path)
    cmd = ["/bin/maxim", "--sim", "goal text", "--seed", "501", "--resume-sim", "s1"]
    kwargs = L.launch_kwargs({"PATH": "/bin"}, rows.cwd)
    spec, _ = L.launch_spec(
        cmd, kwargs, rows, workdir=tmp_path, slots={"goal": "goal text", "seed": "501", "resume_session": "s1"}
    )
    assert spec["argv"] == ["maxim", "--sim", "{goal}", "--seed", "{seed}", "--resume-sim", "{resume_session}"]
    assert spec["argv_slots"]["seed"] == "501"


def test_a_seed_base_other_than_the_pins_is_refused(harness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    monkeypatch.setattr(harness._b4_block, "check_code", lambda root, pins: None)
    monkeypatch.setattr(harness._b4_block, "check_arms", lambda arms, pins: None)
    monkeypatch.setattr(harness._b4_block, "check_phase", lambda *a, **k: None)  # 7b-2a: tested in its own file
    args = argparse.Namespace(
        allow_dirty=False, seed_base=PIN.data["seed_base"] + 1, trials=6, subsim_timeout_s=900, supervisor_kill_s=60
    )
    with pytest.raises(L.LaunchRefused, match="not the pinned seed_base"):
        harness._b4_block_from_args(args, PIN, ("A", "B"), ("fire_pit",), Path("."))


def test_a_planned_seed_outside_the_child_seeders_range_is_refused() -> None:
    near_top = F.Pins(data={**PIN.data, "seed_base": F.SEED_LIMIT - 2}, sha256=PIN.sha256)
    B.check_seeds(near_top, [("fire_pit", 1, 1)])
    with pytest.raises(L.LaunchRefused, match=r"trials \[2\]"):
        B.check_seeds(near_top, [("fire_pit", 1, 1), ("fire_pit", 2, 1)])


def test_june_mode_keeps_its_seed_and_argv(harness: Any) -> None:
    """The 1.0 files reproduce without a flag: June's child gets no --seed (it would move the LSH planes off 42),
    and an omitted --seed-base still means 42."""
    import inspect

    assert '"--seed"' not in inspect.getsource(harness._real_sim)
    assert '"--seed"' in inspect.getsource(harness._real_sim_b4)
    main = inspect.getsource(harness.main)
    seed_arg = main.split('"--seed-base",', 1)[1].split(")", 1)[0]
    assert "default=None" in seed_arg
    assert "42 if args.seed_base is None else args.seed_base" in main


def test_a_failed_b4_row_carries_its_position_and_the_b4_id(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed row stays inside its attempt's order and its experiment: the verdict and the analyzer read both."""
    with pytest.raises(RuntimeError, match="child died"):
        _run_chains(harness, tmp_path, monkeypatch, fail_home_suffix="_C")
    rows = [json.loads(line) for line in (tmp_path / "b4_fire-1.jsonl").read_text().splitlines()]
    failed = [r for r in rows if r.get("status") == "failed"]
    assert len(failed) == 1 and failed[0]["arm"] == "C"
    order = F.arm_order(501, failed[0]["scenario"], ["A", "B", "C_prior", "C"])
    assert failed[0]["b4"]["chain_position"] == order.index("C")
    assert failed[0]["experiment"] == F.B4_EXPERIMENT_ID


def test_an_unbuilt_arm_is_refused_before_its_attempt_opens(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every arm's goal resolves before the marker: an arm with no build raises with no attempt_open written."""
    with pytest.raises(RuntimeError, match="prereq 2"):
        _run_chains(harness, tmp_path, monkeypatch, prior_goals={})
    text = (tmp_path / "b4_fire-1.jsonl").read_text() if (tmp_path / "b4_fire-1.jsonl").exists() else ""
    assert "b4_attempt_open" not in text


def test_the_b4_child_gets_the_seed_it_records(harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor review SF2: behavioural, not by source. The child's argv carries ``--seed 501`` and the launch spec's
    slot records the same string, through the real ``_real_sim_b4``."""
    seen: dict[str, Any] = {}
    for name in L.CONFIG_FILES:
        (tmp_path / name).write_text("{}")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(harness, "_resolve_maxim_binary", lambda: "/bin/maxim")
    monkeypatch.setattr(harness, "_link_models", lambda home: None)
    monkeypatch.setattr(harness, "_halt_if_server", lambda *a, **k: None)
    monkeypatch.setattr(harness._provenance, "_shebang_interpreter", lambda path: None)
    monkeypatch.setattr(harness, "_newest_own_report", lambda *a: None)

    class Done:
        returncode, stdout, stderr, timed_out, escalated_to_kill = 0, "", "", False, False

    def run_child(cmd: Any, kwargs: Any, **_: Any) -> Any:
        seen["cmd"] = list(cmd)
        return Done()

    def own_session(*a: Any, **k: Any) -> Any:
        return harness.SimResult(session_id="s", data_home=tmp_path / "home", report={}, actions=[], evidence={}, b4={})

    monkeypatch.setattr(harness._b4_launch, "run_child", run_child)
    monkeypatch.setattr(harness, "_own_session", own_session)
    b4 = harness.B4Launch(
        pins=PIN,
        pinned_config_dir=tmp_path,
        workdir=tmp_path,
        language_model="m",
        server_port=8100,
        supervisor_kill_s=60,
    )
    home = tmp_path / "home"
    home.mkdir()
    result = harness._real_sim_b4(home, "goal text", 1, None, {}, 60, RUN, b4, tmp_path / "home_launch", seed=501)
    i = seen["cmd"].index("--seed")
    assert seen["cmd"][i + 1] == "501"
    spec = result.b4["launch_spec"]
    assert spec["argv_slots"]["seed"] == "501" and spec["argv"][i] == "--seed" and spec["argv"][i + 1] == "{seed}"
    assert spec["env"]["MAXIM_DISABLE_IMAGINATION"] == hashlib.sha256(b"1").hexdigest()


def test_a_b4_launch_without_its_seed_is_refused(harness: Any, tmp_path: Path) -> None:
    b4 = harness.B4Launch(
        pins=PIN,
        pinned_config_dir=tmp_path,
        workdir=tmp_path,
        language_model="m",
        server_port=8100,
        supervisor_kill_s=60,
    )
    with pytest.raises(ValueError, match="trial's seed"):
        harness.run_one_sim(data_home=tmp_path, goal="g", model="m", max_turns=1, b4=b4, row_dir=tmp_path, seed=None)


def test_a_pilot_shaped_attempt_runs_and_records_every_pinned_arm(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delta review 2, NIT 3: the pilot pins A, C_prior and C. A stands alone, C_prior>C runs back to back, and the
    rows sit at positions 0..2 of the drawn order, which the marker records."""
    pilot = ("A", "C_prior", "C")
    records, _ = _run_chains(harness, tmp_path, monkeypatch, arms=pilot)
    rows = [r for r in records if r["record_kind"] == "harness_row" and r["scenario"] == "fire_pit"]
    order = F.arm_order(501, "fire_pit", pilot)
    assert [r["arm"] for r in rows] == order and sorted(order) == sorted(pilot)
    assert [r["b4"]["chain_position"] for r in rows] == [0, 1, 2]
    assert order.index("C") == order.index("C_prior") + 1
    opened = [r for r in records if r["record_kind"] == "b4_attempt_open" and r["scenario"] == "fire_pit"]
    assert opened[0]["b4"]["chain_order"] == F.chain_order(501, "fire_pit", pilot)


def test_a_planned_scenario_the_pins_do_not_name_is_refused() -> None:
    B.check_scenarios(PIN, [("fire_pit", 1, 1)])
    with pytest.raises(L.LaunchRefused, match="deceptive_fire"):
        B.check_scenarios(PIN, [("fire_pit", 1, 1), ("deceptive_fire", 1, 1)])


@pytest.mark.parametrize(
    ("planned", "fragment"),
    [
        ((("deceptive_fire", 1, 1),), "pins name no goal"),  # PIN names fire_pit only
        ((("fire_pit", F.SEED_LIMIT, 1),), "outside [1, 2**32)"),
    ],
)
def test_the_block_start_runs_the_scenario_and_seed_checks(
    harness: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planned: Any, fragment: str
) -> None:
    """Round-3 delta NIT 1: the start checks are CALLED, before the plan becomes a block (and before any push)."""
    import argparse
    import types

    monkeypatch.setattr(harness._b4_block, "check_code", lambda root, pins: None)
    monkeypatch.setattr(harness._b4_block, "check_arms", lambda arms, pins: None)
    monkeypatch.setattr(harness._b4_block, "check_phase", lambda *a, **k: None)  # 7b-2a: tested in its own file
    monkeypatch.setattr(harness._b4_block, "origin_repo", lambda checkout: "o/r")
    monkeypatch.setattr(harness._b4_block, "emission_problems", lambda projected, *, smoke_lane: [])
    monkeypatch.setattr(harness._b4_attempts, "read_ledger", lambda *a, **k: ([], "tip"))
    monkeypatch.setattr(harness._b4_attempts, "git_evidence_judge", lambda root: None)
    monkeypatch.setattr(
        harness._b4_block, "plan_block", lambda *a, **k: types.SimpleNamespace(attempts=planned, states={})
    )
    args = argparse.Namespace(
        allow_dirty=False,
        seed_base=None,
        out=tmp_path / f"{PIN.fire_id}.jsonl",
        b4_ledger=tmp_path,
        b4_trials=None,
        trials=1,
        subsim_timeout_s=900,
        supervisor_kill_s=60,
    )
    with pytest.raises(L.LaunchRefused) as refused:
        harness._b4_block_from_args(args, PIN, ("A", "B"), ("fire_pit",), tmp_path)
    assert fragment in str(refused.value)
