"""scripts/check_repo_settings.py — the merge gate's settings stay as committed (M6, D63; owner decisions 2026-10-06).

Every test drives `observe()` through a fake `gh api` built from the committed expected file, then perturbs ONE
setting, so the positive controls pin each kind of drift against the real expected shape.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

from scripts import check_repo_settings as S

EXPECTED = json.loads(S.EXPECTED.read_text(encoding="utf-8"))
REPO = "o/r"
BYPASS_KEY = f"repos/{REPO}/rulesets/rule-suites?ref=refs/heads/main&rule_suite_result=bypass&time_period=month&per_page=100&page=1"
ENV_KEY = f"repos/{REPO}/environments/settings-check"
LEDGER_RULES_KEY = f"repos/{REPO}/rules/branches/b4-fire-ledger?per_page=100"
LEDGER_BYPASS_KEY = BYPASS_KEY.replace("refs/heads/main", "refs/heads/b4-fire-ledger")
LEDGER_BRANCH_KEY = f"repos/{REPO}/branches/b4-fire-ledger"
NEWEST_KEY = f"repos/{REPO}/activity?ref=refs/heads/b4-fire-ledger&per_page=1"


def _activity_key(kind: str) -> str:
    return f"repos/{REPO}/activity?ref=refs/heads/b4-fire-ledger&activity_type={kind}&per_page=100"


def _activity(kind: str, i: int = 1, *, ref: str = "refs/heads/b4-fire-ledger") -> dict:
    return {
        "id": i,
        "activity_type": kind,
        "ref": ref,
        "before": "a" * 40,
        "after": "b" * 40,
        "timestamp": "2026-12-20T00:00:00Z",
        "actor": {"login": "someone"},
    }


def _responses(exp: dict) -> dict:
    """The API responses that observe() would normalise back into `exp`."""
    return {
        f"repos/{REPO}": {
            "default_branch": exp["default_branch"],
            "security_and_analysis": copy.deepcopy(exp["security_and_analysis"]),
        },
        f"repos/{REPO}/branches/main/protection": copy.deepcopy(exp["protection"]),
        f"repos/{REPO}/rules/branches/main?per_page=100": copy.deepcopy(exp["effective_rules"]),
        **{f"repos/{REPO}/rulesets/{rid}": {"enforcement": e} for rid, e in exp["ruleset_enforcement"].items()},
        f"repos/{REPO}/code-scanning/default-setup": copy.deepcopy(exp["codeql_default_setup"]),
        BYPASS_KEY: [],
        ENV_KEY: {"deployment_branch_policy": exp["token_environment"]["deployment_branch_policy"]},
        f"{ENV_KEY}/deployment-branch-policies?per_page=100": {
            "branch_policies": [{"id": 1, **b} for b in exp["token_environment"]["branch_policies"]]
        },
        LEDGER_RULES_KEY: copy.deepcopy(exp["ledger_effective_rules"]),
        **{f"repos/{REPO}/rulesets/{rid}": dict(rs) for rid, rs in exp["ledger_rulesets"].items()},
        LEDGER_BYPASS_KEY: [],
        _activity_key("branch_creation"): [
            {
                "id": c["id"],
                "activity_type": c["type"],
                "ref": "refs/heads/b4-fire-ledger",
                "before": c["before"],
                "after": c["after"],
                "timestamp": c["at"],
                "actor": {"login": c["actor"]},
            }
            for c in exp["ledger_creations"]
        ],
        _activity_key("force_push"): [],
        _activity_key("branch_deletion"): [],
        LEDGER_BRANCH_KEY: {"commit": {"sha": exp["ledger_creations"][-1]["after"]}},
        NEWEST_KEY: [
            {
                "ref": "refs/heads/b4-fire-ledger",
                "activity_type": "branch_creation",
                "after": exp["ledger_creations"][-1]["after"],
            }
        ],
    }


def _api(responses: dict):
    def api(path: str):
        if path not in responses:
            raise AssertionError(f"unexpected path {path}")
        value = responses[path]
        if isinstance(value, Exception):
            raise value
        return value

    return api


def _observe(responses: dict) -> dict:
    return S.observe(REPO, _api(responses), _api(responses))


def _check(mutate=None, expected: dict = EXPECTED) -> list[str]:
    responses = _responses(EXPECTED)
    if mutate:
        mutate(responses)
    return S.compare(expected, _observe(responses))


def test_the_committed_settings_compare_clean():
    assert _check() == []


@pytest.mark.parametrize(
    ("label", "mutate", "needle"),
    [
        (
            "a required check removed",
            lambda r: r[f"repos/{REPO}/branches/main/protection"]["required_status_checks"]["contexts"].pop(),
            "protection.",
        ),
        (
            "admins un-enforced",
            lambda r: r[f"repos/{REPO}/branches/main/protection"]["enforce_admins"].update(enabled=False),
            "protection.",
        ),
        (
            "strict mode off",
            lambda r: r[f"repos/{REPO}/branches/main/protection"]["required_status_checks"].update(strict=False),
            "protection.",
        ),
        (
            "the default branch renamed",
            lambda r: r[f"repos/{REPO}"].update(default_branch="trunk"),
            "default_branch drifted",
        ),
        (
            "a new ruleset rule on main",
            lambda r: r[f"repos/{REPO}/rules/branches/main?per_page=100"].append(
                {"type": "update", "parameters": None, "ruleset_id": 99}
            )
            or r.update({f"repos/{REPO}/rulesets/99": {"enforcement": "active"}}),
            "effective_rules drifted",
        ),
        (
            "push protection switched off",
            lambda r: r[f"repos/{REPO}"]["security_and_analysis"]["secret_scanning_push_protection"].update(
                status="disabled"
            ),
            "security_and_analysis.secret_scanning_push_protection",
        ),
        (
            "non-provider patterns changed (pinned disabled 2026-10-10; any change is drift)",
            lambda r: r[f"repos/{REPO}"]["security_and_analysis"]["secret_scanning_non_provider_patterns"].update(
                status="enabled"
            ),
            "security_and_analysis.secret_scanning_non_provider_patterns",
        ),
        (
            "CodeQL loses python",
            lambda r: r[f"repos/{REPO}/code-scanning/default-setup"]["languages"].remove("python"),
            "codeql_default_setup.",
        ),
    ],
)
def test_each_kind_of_drift_FAILS(label, mutate, needle):
    out = _check(mutate)
    assert any(needle in p for p in out), (label, out)


def test_a_ruleset_switched_to_evaluate_FAILS():
    rid = next(iter(EXPECTED["ruleset_enforcement"]))
    out = _check(lambda r: r.update({f"repos/{REPO}/rulesets/{rid}": {"enforcement": "evaluate"}}))
    assert any("ruleset_enforcement." in p for p in out), out


def test_an_unacknowledged_bypass_FAILS_and_an_acknowledged_one_passes():
    suite = {"id": 7, "actor_name": "someone", "pushed_at": "2026-10-06T00:00:00Z", "after_sha": "abc"}
    key = BYPASS_KEY
    out = _check(lambda r: r.update({key: [suite]}))
    assert any("was BYPASSED on main: suite 7 by someone" in p for p in out), out
    ack = {"id": 7, "reason": "release hotfix", "ref": "refs/heads/main", "at": "2026-10-06T00:00:00Z"}
    responses = _responses(EXPECTED)
    responses[key] = [suite]
    assert S.compare({**EXPECTED, "acknowledged_bypasses": [ack]}, _observe(responses)) == []
    # B4 prereq 7, design round 2 N-6: the ack must name the bypass's ref and its exact time.
    for bad in ({**ack, "ref": "refs/heads/b4-fire-ledger"}, {**ack, "at": "2026-10-07T00:00:00Z"}, {"id": 7}):
        assert S.compare({**EXPECTED, "acknowledged_bypasses": [bad]}, _observe(responses)), bad


def test_bypasses_are_read_past_the_first_page():
    page2 = BYPASS_KEY.replace("&page=1", "&page=2")
    first = [{"id": i, "actor_name": "a"} for i in range(100)]
    first = [{**f, "pushed_at": "2026-10-06T00:00:00Z"} for f in first]
    acks = [{"id": i, "ref": "refs/heads/main", "at": "2026-10-06T00:00:00Z"} for i in range(100)]
    acked = {**EXPECTED, "acknowledged_bypasses": acks}
    responses = _responses(EXPECTED)
    responses[BYPASS_KEY] = first
    responses[page2] = [{"id": 999, "actor_name": "late"}]
    out = S.compare(acked, _observe(responses))
    assert any("suite 999 by late" in p for p in out), out


def test_a_missing_or_unfenced_token_environment_is_drift():
    missing = _check(lambda r: r.update({ENV_KEY: S.NotFound("404")}))
    assert any("token_environment drifted" in p and "MISSING" in p for p in missing), missing
    unfenced = _check(lambda r: r.update({ENV_KEY: {"deployment_branch_policy": None}}))
    assert any("token_environment" in p for p in unfenced), unfenced
    widened = _check(
        lambda r: r[f"{ENV_KEY}/deployment-branch-policies?per_page=100"]["branch_policies"].append(
            {"id": 2, "name": "*", "type": "branch"}
        )
    )
    assert any("token_environment.branch_policies drifted" in p for p in widened), widened


def test_a_new_github_field_is_named_not_dumped():
    out = _check(lambda r: r[f"repos/{REPO}/branches/main/protection"].update(lock_branch_v2={"enabled": False}))
    assert out == [
        'protection.lock_branch_v2 drifted: a NEW GitHub field (review it, then pin it): {"enabled": false}'
    ], out


def test_an_unprotected_branch_is_drift_not_unverifiable():
    out = _check(lambda r: r.update({f"repos/{REPO}/branches/main/protection": S.Unprotected("x")}))
    assert any("protection drifted" in p and "UNPROTECTED" in p for p in out), out


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update({f"repos/{REPO}/branches/main/protection": S.CannotVerify("HTTP 401")}),
        lambda r: r.update({f"repos/{REPO}/code-scanning/default-setup": {"state": "configured"}}),  # field missing
        lambda r: r.update({BYPASS_KEY: {"message": "x"}}),
        lambda r: r[f"repos/{REPO}"].pop("security_and_analysis"),  # a token that cannot see it (#1081 D3)
        lambda r: r[f"repos/{REPO}"].update(security_and_analysis=None),
    ],
)
def test_an_unreadable_part_cannot_verify_never_passes(mutate):
    responses = _responses(EXPECTED)
    mutate(responses)
    with pytest.raises(S.CannotVerify):
        _observe(responses)


def test_no_token_is_exit_2(monkeypatch, capsys):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert S.main([]) == 2
    assert "SETTINGS_READ_TOKEN" in capsys.readouterr().err


# ── the static half: a required check maps to exactly one unconditional job ──────────────────────────


def _wf(tmp_path: Path, jobs: str) -> Path:
    d = tmp_path / "workflows"
    d.mkdir()
    (d / "test.yml").write_text(f"on: push\njobs:\n{jobs}")
    return d


def test_the_real_workflows_satisfy_the_static_rules():
    assert S.static_problems(EXPECTED["protection"]["required_status_checks"]["contexts"]) == []


def test_a_skippable_required_job_FAILS(tmp_path):
    wf = _wf(tmp_path, "  lint:\n    if: github.event_name == 'push'\n    runs-on: x\n    steps: []\n")
    assert any("job-level `if:`" in p for p in S.static_problems(["lint"], wf))


def test_a_required_job_needing_a_skippable_job_FAILS(tmp_path):
    wf = _wf(
        tmp_path,
        "  gate:\n    if: github.event_name == 'push'\n    runs-on: x\n    steps: []\n"
        "  mid:\n    needs: gate\n    runs-on: x\n    steps: []\n"
        "  lint:\n    needs: [mid]\n    runs-on: x\n    steps: []\n",
    )
    assert any("needs gate" in p for p in S.static_problems(["lint"], wf))


def test_a_missing_or_duplicated_required_job_FAILS(tmp_path):
    wf = _wf(
        tmp_path,
        "  a:\n    name: lint\n    runs-on: x\n    steps: []\n  b:\n    name: lint\n    runs-on: x\n    steps: []\n",
    )
    assert any("is the name of 2 jobs" in p for p in S.static_problems(["lint"], wf))
    assert any("is the name of 0 jobs" in p for p in S.static_problems(["unit-tests"], wf))


# ── the B4 fire ledger (OB17; docs/plans/b4_ledger_protection_approach.md) ─────────────────────────────


def test_the_ledger_constants_equal_the_harness_copies():
    """The checker keeps its own copies (no import of the harness); this holds them equal, so the nightly cannot watch
    a branch or a rule set the harness no longer uses."""
    import sys

    scripts = str(S.REPO_ROOT / "scripts")  # the harness modules import their siblings bare
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import _b4_attempts
    import _b4_block

    assert S.LEDGER_BRANCH == _b4_attempts.LEDGER_BRANCH
    assert S.LEDGER_REF == f"refs/heads/{_b4_attempts.LEDGER_BRANCH}"
    assert S.LEDGER_PROTECTION_RULES == _b4_block.LEDGER_PROTECTION_RULES


def test_the_committed_ledger_pin_is_itself_protected():
    """The snapshot must satisfy the every-run requirement, or the nightly is red from its first run."""
    assert {r["type"] for r in EXPECTED["ledger_effective_rules"]} >= set(S.LEDGER_PROTECTION_RULES)
    assert S.ledger_problems({**EXPECTED, "ledger_alarms": [], "ledger_branch": "PRESENT"}) == []


@pytest.mark.parametrize("dropped", S.LEDGER_PROTECTION_RULES)
def test_a_missing_ledger_rule_FAILS_even_when_the_expected_file_pins_its_absence(dropped):
    def drop(r):
        r[LEDGER_RULES_KEY] = [x for x in r[LEDGER_RULES_KEY] if x["type"] != dropped]

    weakened = {
        **EXPECTED,
        "ledger_effective_rules": [x for x in EXPECTED["ledger_effective_rules"] if x["type"] != dropped],
    }
    out = _check(drop, expected=weakened)
    assert out == [f"b4-fire-ledger lacks the active rule(s) {[dropped]} (OB17)"], out


def test_a_replaced_ledger_ruleset_or_a_moved_updated_at_is_drift():
    """Tests the pin only: whether GitHub bumps ``updated_at`` on a disable/re-enable was not probed live."""
    rid = next(iter(EXPECTED["ledger_rulesets"]))
    key = f"repos/{REPO}/rulesets/{rid}"
    toggled = _check(lambda r: r[key].update(updated_at="2027-01-01T00:00:00Z"))
    assert any(f"ledger_rulesets.{rid}.updated_at drifted" in p for p in toggled), toggled

    def replace(r):
        for x in r[LEDGER_RULES_KEY]:
            x["ruleset_id"] = 42
        r[f"repos/{REPO}/rulesets/42"] = dict(r[key])

    replaced = _check(replace)
    assert any("ledger_effective_rules drifted" in p for p in replaced), replaced


def test_a_ledger_bypass_capability_FAILS_and_its_absence_is_pinned():
    rid = next(iter(EXPECTED["ledger_rulesets"]))
    key = f"repos/{REPO}/rulesets/{rid}"
    can = _check(lambda r: r[key].update(current_user_can_bypass="always"))
    assert any("current_user_can_bypass is 'always'" in p for p in can), can
    absent = _check(lambda r: r[key].pop("current_user_can_bypass"))
    assert any("current_user_can_bypass drifted" in p and "ABSENT" in p for p in absent), absent


def test_the_bypass_case_is_printed():
    observed = _observe(_responses(EXPECTED))
    assert "bypass pinned `never`" in S._ledger_summary(observed)
    rid = next(iter(observed["ledger_rulesets"]))
    observed["ledger_rulesets"][rid]["current_user_can_bypass"] = "ABSENT"
    assert "bypass field absent, use watched only" in S._ledger_summary(observed)


@pytest.mark.parametrize("kind", S.LEDGER_ALARM_ACTIVITY)
def test_a_ledger_force_push_or_deletion_FAILS_until_acknowledged_with_a_consequence(kind, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REPO_ROOT", tmp_path)
    (tmp_path / "exc").mkdir()
    (tmp_path / "exc" / "ok.json").write_text(json.dumps({"activity_id": 77, "fire_id": "b4_x", "why": "owner"}))
    (tmp_path / "exc" / "other_fire.json").write_text(json.dumps({"activity_id": 77, "fire_id": "b4_y"}))
    (tmp_path / "exc" / "other_id.json").write_text(json.dumps({"activity_id": 78, "fire_id": "b4_x"}))
    (tmp_path / "exc" / "list.json").write_text("[77]")
    (tmp_path / "exc" / "text.md").write_text("not json")
    (tmp_path.parent / "outside.json").write_text(json.dumps({"activity_id": 77, "fire_id": "b4_x"}))

    def alarm(r):
        r[_activity_key(kind)] = [_activity(kind, 77)]

    out = _check(alarm)
    assert any(f"b4-fire-ledger saw a {kind} (unacknowledged): activity 77" in p for p in out), out
    at = "2026-12-20T00:00:00Z"  # the activity's own timestamp (fixture)
    exc = {"id": 77, "fire_id": "b4_x", "consequence": "owner_exception", "at": at}
    for ack, clean in [
        ({"id": 77, "fire_id": "b4_x", "at": at}, False),
        ({"id": 77, "fire_id": "b4_x", "consequence": "it was fine"}, False),
        ({"id": 77, "consequence": "fire_invalidated"}, False),  # names no fire
        (exc, False),  # names no exception
        ({**exc, "exception": "exc/missing.json"}, False),
        ({**exc, "exception": "../outside.json"}, False),  # outside the checkout
        ({**exc, "exception": "exc/text.md"}, False),  # not JSON
        ({**exc, "exception": "exc/list.json"}, False),  # not an object
        ({**exc, "exception": "exc/other_fire.json"}, False),  # about another fire
        ({**exc, "exception": "exc/other_id.json"}, False),  # about another activity
        ({**exc, "exception": "exc/ok.json"}, True),
        ({"id": 77, "fire_id": "all", "consequence": "fire_invalidated", "at": at}, True),
        # B4 prereq 7 (design round 2, N-6; round 1, D1): the time must be the activity's, and the id a real form.
        ({"id": 77, "fire_id": "all", "consequence": "fire_invalidated"}, False),  # no at
        ({"id": 77, "fire_id": "all", "consequence": "fire_invalidated", "at": "2026-12-21T00:00:00Z"}, False),
        ({"id": 77, "fire_id": "all", "consequence": "fire_invalidated", "at": "2026-12-19T19:00:00-05:00"}, True),
        ({"id": 77, "fire_id": "b4 x", "consequence": "fire_invalidated", "at": at}, False),  # not a fire id
        ({"id": 77, "fire_id": "fire-1", "consequence": "fire_invalidated", "at": at}, False),
    ]:
        got = _check(alarm, expected={**EXPECTED, "acknowledged_ledger_activity": [ack]})
        assert (got == []) is clean, (ack, got)


def test_a_deleted_ledger_is_named_as_drift_with_its_deletion():
    """Delta round 2: a 404 on the branch is the deletion the check exists for, reported as drift (exit 1) with the
    deletion entry, never as a 'cannot verify' that reads like a token problem."""

    def deleted(r):
        r[LEDGER_BRANCH_KEY] = S.NotFound("404")
        r[_activity_key("branch_deletion")] = [_activity("branch_deletion", 99)]

    out = _check(deleted)
    assert any("b4-fire-ledger is GONE" in p for p in out), out
    assert any("saw a branch_deletion (unacknowledged): activity 99" in p for p in out), out


def test_a_push_between_the_head_and_activity_reads_passes():
    responses = _responses(EXPECTED)
    old = responses[LEDGER_BRANCH_KEY]["commit"]["sha"]
    heads = iter([old, "e" * 40])
    responses[NEWEST_KEY] = [{"ref": "refs/heads/b4-fire-ledger", "activity_type": "push", "after": "e" * 40}]
    api = _api(responses)

    def racing(path):
        return {"commit": {"sha": next(heads)}} if path == LEDGER_BRANCH_KEY else api(path)

    assert S.observe(REPO, racing, api)["ledger_branch"] == "PRESENT"


def test_a_ledger_recreation_is_drift():
    out = _check(lambda r: r[_activity_key("branch_creation")].append(_activity("branch_creation", 10**12)))
    assert any("ledger_creations drifted" in p for p in out), out


def test_a_ledger_bypass_use_FAILS():
    suite = {"id": 8, "actor_name": "admin", "pushed_at": "2026-12-20T00:00:00Z", "after_sha": "c"}
    out = _check(lambda r: r.update({LEDGER_BYPASS_KEY: [suite]}))
    assert any("was BYPASSED on b4-fire-ledger: suite 8 by admin" in p for p in out), out


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update({LEDGER_RULES_KEY: {"message": "Not Found"}}),
        lambda r: r.update({LEDGER_RULES_KEY: [{"type": "deletion", "ruleset_id": 1}] * 100}),  # a full page
        lambda r: r.update({LEDGER_RULES_KEY: [{"type": "deletion", "ruleset_id": None}]}),
        lambda r: r.update({_activity_key("force_push"): S.CannotVerify("HTTP 403")}),  # token scope
        lambda r: r.update({_activity_key("force_push"): [_activity("force_push", ref="refs/heads/main")]}),
        lambda r: r.update({_activity_key("branch_deletion"): [_activity("push")]}),  # filter ignored
        lambda r: r.update(
            {_activity_key("force_push"): [{k: v for k, v in _activity("force_push").items() if k != "id"}]}
        ),
        lambda r: r[f"repos/{REPO}/rulesets/{next(iter(EXPECTED['ledger_rulesets']))}"].pop("updated_at"),
    ],
)
def test_an_unreadable_ledger_part_cannot_verify_never_passes(mutate):
    responses = _responses(EXPECTED)
    mutate(responses)
    with pytest.raises(S.CannotVerify):
        _observe(responses)


def test_every_read_is_pinned_to_github_com(monkeypatch):
    seen = []

    class R:
        returncode, stdout, stderr = 0, "[[1], [2, 3]]", ""

    monkeypatch.setattr(S.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or R())
    assert S.gh_api_pages("repos/o/r/activity") == [1, 2, 3]
    S.gh_api("repos/o/r")
    assert all(cmd[:4] == ["gh", "api", "--hostname", "github.com"] for cmd in seen), seen
    assert "--paginate" in seen[0] and "--slurp" in seen[0]
    R.stdout = "[{}]"
    with pytest.raises(S.CannotVerify):
        S.gh_api_pages("repos/o/r/activity")


def test_updated_at_is_compared_as_a_utc_instant():
    """Executor BLOCKER: gh renders ``updated_at`` in the caller's zone (Time-Zone header), so the owner's Mac and the
    UTC runner see different strings for one instant. Same instant, any offset: no drift; a different instant: drift."""
    rid = next(iter(EXPECTED["ledger_rulesets"]))
    key = f"repos/{REPO}/rulesets/{rid}"
    pinned = EXPECTED["ledger_rulesets"][rid]["updated_at"]
    from datetime import datetime, timedelta, timezone

    instant = datetime.fromisoformat(pinned)
    for offset in (-7, -5, 1):
        local = instant.astimezone(timezone(timedelta(hours=offset))).isoformat(timespec="milliseconds")
        assert _check(lambda r, v=local: r[key].update(updated_at=v)) == [], local
    later = (instant + timedelta(seconds=1)).isoformat()
    assert any("updated_at drifted" in p for p in _check(lambda r: r[key].update(updated_at=later)))
    responses = _responses(EXPECTED)
    responses[key]["updated_at"] = "yesterday"
    with pytest.raises(S.CannotVerify, match="unreadable timestamp"):
        _observe(responses)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update({NEWEST_KEY: []}),  # a blind read answered 200 []
        lambda r: r[NEWEST_KEY][0].update(after="f" * 40),  # the log does not reach the head
        lambda r: r[NEWEST_KEY][0].update(ref="refs/heads/main"),  # the ref filter ignored
        lambda r: r.update({LEDGER_BRANCH_KEY: {"name": "b4-fire-ledger"}}),
    ],
    ids=["blind", "lagging", "unfiltered", "no-head"],
)
def test_the_activity_read_must_see_the_branch_head(mutate):
    """Architecture SHOULD-FIX 3: a positive control that outlives the pinned creation aging out of the log."""
    responses = _responses(EXPECTED)
    mutate(responses)
    with pytest.raises(S.CannotVerify):
        _observe(responses)


def test_the_pinned_creation_is_the_ledger_root_the_prereg_states():
    """A re-snapshot after a re-created ledger must not drift from the root the experiment names."""
    root = EXPECTED["ledger_creations"][-1]["after"]
    prereg = (S.REPO_ROOT / "docs" / "experiments" / "b4_exp37_floors_prereg.md").read_text(encoding="utf-8")
    assert len(root) == 40 and f"root `{root}`" in prereg


def _run_main(monkeypatch, tmp_path, observed, argv, expected=None):
    exp_file = tmp_path / "expected.json"
    exp_file.write_text(json.dumps(expected or EXPECTED), encoding="utf-8")
    monkeypatch.setattr(S, "EXPECTED", exp_file)
    monkeypatch.setattr(S, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(S, "observe", lambda repo: observed)
    monkeypatch.setenv("GH_TOKEN", "x")
    return S.main(argv), exp_file


def test_main_clean_run_prints_the_bypass_case(monkeypatch, tmp_path, capsys):
    observed = _observe(_responses(EXPECTED))
    rc, _ = _run_main(monkeypatch, tmp_path, observed, [])
    assert rc == 0
    assert "b4-fire-ledger: 3 rules; ruleset" in capsys.readouterr().out


def test_main_snapshot_keeps_acknowledgements_and_refuses_a_weakened_ledger(monkeypatch, tmp_path, capsys):
    acks = [{"id": 5, "fire_id": "b4_x", "consequence": "fire_invalidated"}]
    observed = _observe(_responses(EXPECTED))
    rc, exp_file = _run_main(
        monkeypatch, tmp_path, observed, ["--snapshot"], {**EXPECTED, "acknowledged_ledger_activity": acks}
    )
    assert rc == 0 and json.loads(exp_file.read_text())["acknowledged_ledger_activity"] == acks
    weakened = {**observed, "ledger_effective_rules": observed["ledger_effective_rules"][:1]}
    rc, exp_file = _run_main(monkeypatch, tmp_path, weakened, ["--snapshot"])
    assert rc == 1 and "refusing to pin a weakened ledger" in capsys.readouterr().err
    assert json.loads(exp_file.read_text()) == EXPECTED  # a written snapshot would hold the weakened rules


@pytest.mark.parametrize(
    "rules",
    [[{"type": "deletion", "ruleset_id": "1"}], ["deletion"]],
    ids=["string-id", "not-an-object"],
)
def test_a_malformed_rule_cannot_verify(rules):
    responses = _responses(EXPECTED)
    responses[LEDGER_RULES_KEY] = rules
    with pytest.raises(S.CannotVerify):
        _observe(responses)


def test_main_refuses_to_snapshot_a_deleted_ledger(monkeypatch, tmp_path, capsys):
    responses = _responses(EXPECTED)
    responses[LEDGER_BRANCH_KEY] = S.NotFound("404")
    observed = _observe(responses)
    rc, exp_file = _run_main(monkeypatch, tmp_path, observed, ["--snapshot"])
    assert rc == 1 and "is GONE" in capsys.readouterr().err
    assert json.loads(exp_file.read_text()) == EXPECTED
    rc, _ = _run_main(monkeypatch, tmp_path, observed, [])
    assert rc == 1


def test_a_branch_deleted_between_the_two_head_reads_cannot_verify():
    responses = _responses(EXPECTED)
    old = responses[LEDGER_BRANCH_KEY]["commit"]["sha"]
    answers = iter([{"commit": {"sha": old}}, S.NotFound("404")])
    responses[NEWEST_KEY] = [{"ref": "refs/heads/b4-fire-ledger", "activity_type": "push", "after": "e" * 40}]
    api = _api(responses)

    def racing(path):
        if path != LEDGER_BRANCH_KEY:
            return api(path)
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(S.CannotVerify):
        S.observe(REPO, racing, api)


# ─── B4 prereq 7: acks that can refuse a fire are append-only, and checked statically (design round 2, N-3) ───

LEDGER_ACK = {"id": 77, "fire_id": "b4_x", "consequence": "fire_invalidated", "at": "2026-12-20T00:00:00Z"}
LEDGER_BYPASS_ACK = {"id": 9, "ref": "refs/heads/b4-fire-ledger", "at": "2026-12-20T00:00:00Z"}
MAIN_BYPASS_ACK = {"id": 8, "ref": "refs/heads/main", "at": "2026-12-20T00:00:00Z"}


def test_an_ack_that_can_refuse_a_fire_cannot_be_removed_or_edited():
    base = {"acknowledged_ledger_activity": [LEDGER_ACK], "acknowledged_bypasses": [LEDGER_BYPASS_ACK, MAIN_BYPASS_ACK]}
    assert S.ack_removal_problems(base, base) == []
    gone = S.ack_removal_problems(base, {"acknowledged_bypasses": [LEDGER_BYPASS_ACK, MAIN_BYPASS_ACK]})
    assert any("acknowledged_ledger_activity 77" in p for p in gone), gone
    edited = {**base, "acknowledged_ledger_activity": [{**LEDGER_ACK, "consequence": "owner_exception"}]}
    assert S.ack_removal_problems(base, edited)
    no_ledger_bypass = {**base, "acknowledged_bypasses": [MAIN_BYPASS_ACK]}
    assert any("acknowledged_bypasses 9" in p for p in S.ack_removal_problems(base, no_ledger_bypass))
    # A main-only bypass ack refuses no fire, so it may be pruned.
    assert S.ack_removal_problems(base, {**base, "acknowledged_bypasses": [LEDGER_BYPASS_ACK]}) == []
    # Appending is always fine.
    more = {**base, "acknowledged_ledger_activity": [LEDGER_ACK, {**LEDGER_ACK, "id": 78}]}
    assert S.ack_removal_problems(base, more) == []


def test_a_malformed_ack_is_caught_statically():
    good = {"acknowledged_ledger_activity": [LEDGER_ACK], "acknowledged_bypasses": [MAIN_BYPASS_ACK]}
    assert S.ack_format_problems(good) == []
    for bad in (
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "fire_id": "B4_X"}]},
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "at": "yesterday"}]},
        {"acknowledged_bypasses": [{"id": 1, "ref": "refs/heads/dev", "at": "2026-12-20T00:00:00Z"}]},
        {"acknowledged_bypasses": [{"id": 1, "ref": "refs/heads/main"}]},
        {"acknowledged_bypasses": ["7"]},
        # #1982 fold review: a naive or date-only time is read in the reader's zone; an id must be a real int.
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "at": "2026-12-20"}]},
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "at": "2026-12-20T00:00:00"}]},
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "at": 20261220}]},
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "id": 77.0}]},
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "id": "77"}]},
        {"acknowledged_ledger_activity": [{**LEDGER_ACK, "id": True}]},
        {"acknowledged_ledger_activity": [{k: v for k, v in LEDGER_ACK.items() if k != "id"}]},
        {"acknowledged_bypasses": [{**MAIN_BYPASS_ACK, "id": 8.0}]},
        {"acknowledged_ledger_activity": [LEDGER_ACK, {**LEDGER_ACK, "fire_id": "b4_y"}]},  # duplicate id
    ):
        assert S.ack_format_problems(bad), bad


def test_the_static_mode_reads_the_merge_base_and_refuses_a_removed_ack(monkeypatch, capsys):
    monkeypatch.setattr(S, "_base_expected", lambda: {**EXPECTED, "acknowledged_ledger_activity": [LEDGER_ACK]})
    monkeypatch.setattr(S, "_expected", lambda: {**EXPECTED, "acknowledged_ledger_activity": []})
    monkeypatch.setattr(S, "static_problems", lambda contexts: [])
    assert S.main(["--static"]) == 1
    assert "append-only" in capsys.readouterr().err

    def cannot():
        raise S.CannotVerify("no merge-base")

    monkeypatch.setattr(S, "_base_expected", cannot)
    assert S.main(["--static"]) == 2


def test_the_fire_id_form_is_the_fences():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import _b4_fence

    assert S.FIRE_ID_RE.pattern == _b4_fence._FIRE_ID.pattern


def test_a_float_or_retyped_id_is_an_edit_not_the_same_ack():
    base = {"acknowledged_ledger_activity": [LEDGER_ACK], "acknowledged_bypasses": [LEDGER_BYPASS_ACK]}
    for head in (
        {**base, "acknowledged_ledger_activity": [{**LEDGER_ACK, "id": 77.0}]},
        {**base, "acknowledged_bypasses": [{**LEDGER_BYPASS_ACK, "id": 9.0}]},
    ):
        assert S.ack_removal_problems(base, head), head


def test_a_ledger_ref_ack_clears_a_ledger_bypass():
    responses = _responses(EXPECTED)
    suite = {"id": 9, "actor_name": "owner", "pushed_at": "2026-12-20T00:00:00Z", "after_sha": "abc"}
    key = next(k for k in responses if "rule-suites" in k and "b4-fire-ledger" in k)
    responses[key] = [suite]
    assert any("BYPASSED on b4-fire-ledger" in p for p in S.compare(EXPECTED, _observe(responses)))
    acked = {**EXPECTED, "acknowledged_bypasses": [LEDGER_BYPASS_ACK]}
    assert S.compare(acked, _observe(responses)) == []


def _git(repo, *args):
    import subprocess

    subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=repo, check=True, capture_output=True)


def _repo_with(tmp_path, monkeypatch, files):
    """A real git repo whose origin/main holds ``files``; HEAD is one commit on top."""
    repo = tmp_path / "r"
    (repo / "scripts").mkdir(parents=True)
    _git(repo, "init", "-q")
    for rel, text in files.items():
        (repo / rel).write_text(text)
    (repo / "README").write_text("x")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.setattr(S, "REPO_ROOT", repo)
    monkeypatch.setattr(S, "EXPECTED", repo / "scripts" / "repo_settings_expected.json")
    monkeypatch.setattr(S, "__file__", str(repo / "scripts" / "check_repo_settings.py"))
    return repo


def test_the_base_read_returns_none_only_when_the_checker_is_new(tmp_path, monkeypatch):
    _repo_with(tmp_path, monkeypatch, {})
    assert S._base_expected() is None


def test_no_merge_base_with_origin_main_is_cannot_verify(tmp_path, monkeypatch):
    """#1982 fold delta round (probe Q): without origin/main the append-only check must not be skipped."""
    repo = _repo_with(tmp_path, monkeypatch, {"scripts/check_repo_settings.py": "# checker"})
    _git(repo, "update-ref", "-d", "refs/remotes/origin/main")
    with pytest.raises(S.CannotVerify, match="no merge-base"):
        S._base_expected()


def test_the_static_mode_refuses_a_malformed_ack(monkeypatch, capsys):
    """#1982 fold delta round (probe U): --static runs the format check, not only the removal check."""
    bad = {**EXPECTED, "acknowledged_ledger_activity": [{**LEDGER_ACK, "at": "2026-12-20T00:00:00"}]}
    monkeypatch.setattr(S, "_base_expected", lambda: {**EXPECTED, "acknowledged_ledger_activity": []})
    monkeypatch.setattr(S, "_expected", lambda: bad)
    monkeypatch.setattr(S, "static_problems", lambda contexts: [])
    assert S.main(["--static"]) == 1
    monkeypatch.setattr(S, "_expected", lambda: {**EXPECTED, "acknowledged_ledger_activity": [LEDGER_ACK]})
    assert S.main(["--static"]) == 0


def test_a_renamed_expected_file_cannot_empty_the_acks(tmp_path, monkeypatch):
    """#1982 fold review item 1: the base had the checker but not the file at this path."""
    _repo_with(tmp_path, monkeypatch, {"scripts/check_repo_settings.py": "# checker", "scripts/old_name.json": "{}"})
    with pytest.raises(S.CannotVerify, match="renamed or removed"):
        S._base_expected()


def test_the_base_file_is_read_and_must_be_json(tmp_path, monkeypatch):
    files = {"scripts/check_repo_settings.py": "# checker", "scripts/repo_settings_expected.json": '{"a": 1}'}
    _repo_with(tmp_path, monkeypatch, files)
    assert S._base_expected() == {"a": 1}
    repo = tmp_path / "r2"
    monkeypatch.undo()
    files["scripts/repo_settings_expected.json"] = "not json"
    _repo_with(repo, monkeypatch, files)
    with pytest.raises(S.CannotVerify, match="not JSON"):
        S._base_expected()


def test_an_observed_entry_without_a_time_is_cannot_verify(monkeypatch, capsys):
    monkeypatch.setenv("GH_TOKEN", "x")
    monkeypatch.setattr(S, "observe", lambda repo: {"bad": True})

    def boom(expected, observed):
        raise S.CannotVerify("bypass at: unreadable timestamp None")

    monkeypatch.setattr(S, "compare", boom)
    assert S.main([]) == 2


def test_a_mistyped_at_is_corrected_by_one_supersedes_entry_without_editing_the_original():
    """#1982 fold review 2: append-only forbids editing the merged ack, so a wrong `at` is fixed by appending ONE
    correction that changes only `at`; the nightly reads the correction."""
    wrong = {**LEDGER_ACK, "at": "2026-12-21T00:00:00Z"}
    fix = {**LEDGER_ACK, "supersedes": 77}
    base = {"acknowledged_ledger_activity": [wrong]}
    head = {"acknowledged_ledger_activity": [wrong, fix]}
    assert S.ack_format_problems(head) == []
    assert S.ack_removal_problems(base, head) == []
    assert S.effective_acks(head["acknowledged_ledger_activity"])["77"] is fix
    for bad in (
        [wrong, fix, {**fix, "at": "2026-12-22T00:00:00Z"}],  # two corrections
        [wrong, {**fix, "fire_id": "all"}],  # changes more than at
        [wrong, {**fix, "supersedes": 78}],  # names another id
        [fix],  # a correction with no original
    ):
        assert S.ack_format_problems({"acknowledged_ledger_activity": bad}), bad


def test_the_nightly_reads_the_correction(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REPO_ROOT", tmp_path)

    def alarm(r):
        r[_activity_key("force_push")] = [_activity("force_push", 77)]

    wrong = {**LEDGER_ACK, "at": "2026-12-21T00:00:00Z"}
    assert _check(alarm, expected={**EXPECTED, "acknowledged_ledger_activity": [wrong]})
    fixed = [wrong, {**LEDGER_ACK, "supersedes": 77}]
    assert _check(alarm, expected={**EXPECTED, "acknowledged_ledger_activity": fixed}) == []


def test_an_unreadable_base_object_is_cannot_verify_not_a_new_checker(tmp_path, monkeypatch):
    import subprocess as sp

    _repo_with(tmp_path, monkeypatch, {})
    real = sp.run

    def fake(cmd, *a, **k):
        if cmd[:3] == ["git", "cat-file", "-e"]:
            return sp.CompletedProcess(cmd, 128, "", "fatal: unable to read object\n")
        return real(cmd, *a, **k)

    monkeypatch.setattr(S.subprocess, "run", fake)
    with pytest.raises(S.CannotVerify, match="unable to read"):
        S._base_expected()
