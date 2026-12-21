"""Guard tests for scripts/pr_merge_readiness.py — the mechanical form of the green-PR invariant.

The invariant ("a PR showing all-green may have run NO tests"; "BLOCKED while every
required context is green means look at a surface `gh pr checks` does not render") carried
"no automated test; the mechanically checkable form is tracked follow-up work" from the day
it was written. These tests are that guard.

Two classes carry the weight:

- `TestReplaysPr654` replays the incident stage by stage.
- `TestNeverAssertsAbsenceOverAnUnsettledSnapshot` pins the fix for the review finding
  that this tool ORIGINALLY reproduced the very error it exists to prevent — asserting
  `required-check-absent` (with a fabricated cause) moments after a push, when the checks
  simply had not been created yet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from pr_merge_readiness import (  # noqa: E402
    BLOCKED,
    READY,
    UNSETTLED,
    evaluate,
)

_REQUIRED = [
    {"name": "unit-tests", "status": "completed", "conclusion": "success", "output_title": None, "app_id": 15368},
    {"name": "lint", "status": "completed", "conclusion": "success", "output_title": None},
    {"name": "Release build (wheel contents + version)", "status": "completed", "conclusion": "success"},
    {"name": "CodeQL", "status": "completed", "conclusion": "success", "output_title": "No new alerts"},
]


_ACTIONS = 15368  # the app scripts/repo_settings_expected.json pins for unit-tests


_SIGNED = [{"sha": "c0ffee" * 6 + "c0ff", "verified": True, "parents": ["p"], "committer_email": "dev@example.com"}]


def _eval(
    *,
    pr=None,
    checks=None,
    alerts=None,
    rules=None,
    contexts=None,
    errors=(),
    app_id=_ACTIONS,
    reuse="",
    default_branch="main",
    commits=None,
):
    # Owner decisions 1-2 (2026-12-19) apply to every PR: the default fake PR merges into the
    # default branch and carries one signed commit, so the tests below judge what they always did.
    return evaluate(
        pr={"baseRefName": "main", **(pr or {"mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE"})},
        checks=checks if checks is not None else list(_REQUIRED),
        alerts=alerts or [],
        ruleset_rules=rules or [],
        required_contexts=contexts,
        fetch_errors=tuple(errors),
        suite_app_id=app_id,
        default_branch=default_branch,
        commits=list(_SIGNED) if commits is None else commits,
        head_sha="abc123def4567890",
        suite_reuse=reuse,
    )


def _codes(result):
    return {f.code for f in result.findings}


class TestReady:
    def test_all_required_present_and_green(self):
        assert _eval().exit_code == READY
        assert "READY" in _eval().render()


class TestMergeStateIsConsulted:
    """Review BLOCKER B1: `mergeable` was fetched, printed, and never used."""

    @pytest.mark.parametrize(
        "pr",
        [
            {"mergeStateStatus": "DIRTY", "mergeable": "CONFLICTING"},
            {"mergeStateStatus": "DRAFT", "mergeable": "MERGEABLE"},
            {"mergeStateStatus": "BEHIND", "mergeable": "MERGEABLE"},
            {"mergeStateStatus": "UNSTABLE", "mergeable": "MERGEABLE"},
        ],
    )
    def test_non_clean_states_are_never_ready(self, pr):
        result = _eval(pr=pr)
        assert result.exit_code == BLOCKED, f"{pr} must not report READY"

    def test_conflicting_is_named_explicitly(self):
        """The lesson's own headline case (PR #576) must not read as 'ready to merge'."""
        result = _eval(pr={"mergeStateStatus": "DIRTY", "mergeable": "CONFLICTING"})
        assert "merge-conflict" in _codes(result)
        assert result.exit_code == BLOCKED


class TestNeverAssertsAbsenceOverAnUnsettledSnapshot:
    """Review BLOCKER B2 — the tool reproducing the #654 error inside itself."""

    def test_missing_required_check_while_others_run_is_not_blocking(self):
        """Moments after a push, required checks legitimately do not exist yet."""
        checks = [{"name": "CodeQL", "status": "queued", "conclusion": None}]
        result = _eval(checks=checks)
        assert result.exit_code == UNSETTLED, "absence cannot be asserted mid-flight"
        assert "required-check-not-yet-present" in _codes(result)
        assert "required-check-absent" not in _codes(result)

    def test_absence_becomes_blocking_once_everything_is_settled(self):
        checks = [c for c in _REQUIRED if c["name"] != "unit-tests"]
        result = _eval(checks=checks)
        assert result.exit_code == BLOCKED
        assert "required-check-absent" in _codes(result)

    def test_a_settled_failure_still_outranks_in_flight(self):
        """A positive fact (it failed) is not invalidated by other jobs still running."""
        checks = [
            *_REQUIRED,
            {"name": "Analyze (python)", "status": "in_progress", "conclusion": None},
            {"name": "some-check", "status": "completed", "conclusion": "failure", "output_title": "boom"},
        ]
        assert _eval(checks=checks).exit_code == BLOCKED

    def test_no_fabricated_cause_in_the_unsettled_message(self):
        """The original text asserted 'a CONFLICTING PR produces no merge commit'."""
        result = _eval(checks=[{"name": "CodeQL", "status": "queued", "conclusion": None}])
        joined = result.render().lower()
        assert "conflicting" not in joined


class TestSkippedIsNotPassing:
    """Review HIGH H2: a skipped required job satisfies the gate without running."""

    def test_skipped_required_check_blocks(self):
        checks = [dict(c, conclusion="skipped") for c in _REQUIRED]
        result = _eval(checks=checks)
        assert result.exit_code == BLOCKED
        assert "required-check-skipped" in _codes(result)

    def test_skipped_non_required_check_is_ignored(self):
        checks = [*_REQUIRED, {"name": "Slow tests (nightly)", "status": "completed", "conclusion": "skipped"}]
        assert _eval(checks=checks).exit_code == READY


class TestUnreadableSurfaceIsNotSilence:
    """Review HIGH H4: a failed fetch previously became 'no alerts found'."""

    def test_fetch_error_withholds_a_ready_verdict(self):
        result = _eval(errors=("could not read code-scanning alerts (403)",))
        assert result.exit_code == UNSETTLED
        assert "surface-unverified" in _codes(result)
        assert "NOT checked" in result.render()


class TestFailingCheckQuotesItsOwnOutput:
    def test_output_title_is_surfaced(self):
        checks = [
            *_REQUIRED,
            {
                "name": "CodeQL",
                "status": "completed",
                "conclusion": "failure",
                "output_title": "2 new alerts including 2 high severity security vulnerabilities",
            },
        ]
        result = _eval(checks=checks)
        assert result.exit_code == BLOCKED
        assert any("2 high severity security vulnerabilities" in f.detail for f in result.findings)

    def test_stale_conclusion_blocks(self):
        checks = [*_REQUIRED, {"name": "x", "status": "completed", "conclusion": "stale", "output_title": None}]
        assert _eval(checks=checks).exit_code == BLOCKED


class TestCodeScanningAlerts:
    def test_open_alert_blocks_and_names_rule_and_location(self):
        alerts = [
            {
                "number": 94,
                "rule_id": "py/clear-text-logging-sensitive-data",
                "severity": "high",
                "path": "src/maxim/hivemind/hive_cli.py",
                "line": 139,
            }
        ]
        result = _eval(alerts=alerts)
        assert result.exit_code == BLOCKED
        finding = next(f for f in result.findings if f.code == "code-scanning-alert")
        assert "py/clear-text-logging-sensitive-data" in finding.detail
        assert "hive_cli.py:139" in finding.detail
        assert "written reason" in finding.detail


class TestRequiredContextsPreferredOverPatterns:
    """Review MODERATE M1: substring patterns are fragile; ruleset contexts are exact."""

    def test_exact_contexts_catch_a_lookalike_check_name(self):
        checks = [
            {"name": "pre-commit lint (advisory)", "status": "completed", "conclusion": "success"},
            {"name": "unit-tests-nightly", "status": "completed", "conclusion": "success"},
        ]
        result = _eval(checks=checks, contexts=("unit-tests", "lint"))
        assert result.exit_code == BLOCKED
        assert "required-check-absent" in _codes(result)

    def test_pattern_fallback_still_works_without_contexts(self):
        assert _eval(checks=list(_REQUIRED), contexts=None).exit_code == READY


class TestBlockedWithoutExplanation:
    def test_unexplained_block_is_itself_reported(self):
        result = _eval(pr={"mergeStateStatus": "BLOCKED", "mergeable": "MERGEABLE"})
        assert result.exit_code == BLOCKED
        assert "blocked-unexplained" in _codes(result)

    def test_a_known_cause_suppresses_the_unexplained_finding(self):
        result = _eval(
            pr={"mergeStateStatus": "BLOCKED", "mergeable": "MERGEABLE"},
            alerts=[{"number": 1, "rule_id": "r", "severity": "high", "path": "p", "line": 1}],
        )
        assert "blocked-unexplained" not in _codes(result)
        assert result.exit_code == BLOCKED  # pin the code, not just the finding's absence

    def test_unsettled_also_suppresses_the_unexplained_finding(self):
        result = _eval(
            pr={"mergeStateStatus": "BLOCKED", "mergeable": "MERGEABLE"},
            checks=[*_REQUIRED, {"name": "x", "status": "in_progress", "conclusion": None}],
        )
        assert "blocked-unexplained" not in _codes(result)
        assert result.exit_code == UNSETTLED


class TestReplaysPr654:
    """Stage-by-stage replay of the real incident this tool exists to prevent."""

    def test_stage_2_neutral_check_while_python_still_running(self):
        """The moment the first wasted push was made. No verdict may be rendered."""
        checks = [
            *_REQUIRED[:3],
            {"name": "Analyze (actions)", "status": "completed", "conclusion": "success"},
            {"name": "Analyze (python)", "status": "in_progress", "conclusion": None},
            {
                "name": "CodeQL",
                "status": "completed",
                "conclusion": "neutral",
                "output_title": "1 configuration not found",
            },
        ]
        result = _eval(
            pr={"mergeStateStatus": "BLOCKED", "mergeable": "MERGEABLE"}, checks=checks, rules=["code_scanning"]
        )
        assert result.exit_code == UNSETTLED, "must refuse a verdict while a sub-job is running"
        assert not any(f.severity == "BLOCKING" for f in result.findings)
        # the neutral row's own text must be shown rather than interpreted
        assert any(f.code == "check-neutral" and "1 configuration not found" in f.detail for f in result.findings)

    def test_stage_4_settled_reveals_the_real_cause(self):
        checks = [
            *_REQUIRED[:3],
            {"name": "Analyze (python)", "status": "completed", "conclusion": "success"},
            {
                "name": "CodeQL",
                "status": "completed",
                "conclusion": "failure",
                "output_title": "2 new alerts including 2 high severity security vulnerabilities",
            },
        ]
        alerts = [
            {
                "number": 94,
                "rule_id": "py/clear-text-logging-sensitive-data",
                "severity": "high",
                "path": "src/maxim/hivemind/hive_cli.py",
                "line": 139,
            },
            {
                "number": 95,
                "rule_id": "py/clear-text-logging-sensitive-data",
                "severity": "high",
                "path": "src/maxim/hivemind/hive_cli.py",
                "line": 101,
            },
        ]
        result = _eval(
            pr={"mergeStateStatus": "BLOCKED", "mergeable": "MERGEABLE"},
            checks=checks,
            alerts=alerts,
            rules=["code_scanning"],
        )
        assert result.exit_code == BLOCKED
        rendered = result.render()
        assert "code-scanning-alert" in rendered
        assert "2 high severity security vulnerabilities" in rendered
        assert "ruleset-gate" in rendered  # the surface `gh pr checks` never renders

    def test_stage_5_after_dismissal_it_is_ready(self):
        result = _eval(pr={"mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE"}, rules=["code_scanning"])
        assert result.exit_code == READY


def _run(name, conclusion, *, started_at, run_id, status="completed", app_id=_ACTIONS):
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "output_title": None,
        "started_at": started_at,
        "id": run_id,
        "app_id": app_id,
    }


class TestOnlyTheLatestRunPerCheckIsJudged:
    """#1442: editing a PR's description starts a second `Tests` run on the same head
    commit and the workflow's `concurrency` block cancels the first. GitHub's merge gate
    reads the latest run per check name; the script read every run and printed one
    `check-failed … cancelled` row per job of the superseded run (seen on #1433)."""

    def test_a_superseded_cancelled_run_under_a_later_success_is_not_blocking(self):
        checks = [
            _run("unit-tests", "cancelled", started_at="2026-10-23T10:00:00Z", run_id=1),
            *_REQUIRED,
        ]
        checks[1] = {**checks[1], "started_at": "2026-10-23T10:05:00Z", "id": 2}
        result = _eval(checks=checks)
        assert "check-failed" not in _codes(result)
        assert result.exit_code == READY

    def test_a_latest_cancelled_run_is_still_blocking(self):
        checks = [
            {**_REQUIRED[0], "started_at": "2026-10-23T10:00:00Z", "id": 1},
            _run("unit-tests", "cancelled", started_at="2026-10-23T10:05:00Z", run_id=2),
            *_REQUIRED[1:],
        ]
        result = _eval(checks=checks)
        assert "check-failed" in _codes(result)
        assert result.exit_code == BLOCKED

    def test_an_older_success_does_not_hide_a_newer_failure(self):
        checks = [
            *_REQUIRED[1:],
            _run("unit-tests", "failure", started_at="2026-10-23T10:05:00Z", run_id=2),
            {**_REQUIRED[0], "started_at": "2026-10-23T10:00:00Z", "id": 1},
        ]
        result = _eval(checks=checks)
        assert "check-failed" in _codes(result)
        assert result.exit_code == BLOCKED

    def test_a_queued_rerun_without_started_at_is_the_latest(self):
        """A queued run has `started_at: null`; it is newer than any started run, so the
        verdict waits on it rather than reporting the old run's failure."""
        checks = [
            _run("unit-tests", "failure", started_at="2026-10-23T10:00:00Z", run_id=1),
            _run("unit-tests", None, started_at=None, run_id=2, status="queued"),
            *_REQUIRED[1:],
        ]
        result = _eval(checks=checks)
        assert "check-failed" not in _codes(result)
        assert result.exit_code == UNSETTLED

    def test_same_start_time_breaks_the_tie_on_id(self):
        checks = [
            _run("unit-tests", "success", started_at="2026-10-23T10:00:00Z", run_id=2),
            _run("unit-tests", "cancelled", started_at="2026-10-23T10:00:00Z", run_id=1),
            *_REQUIRED[1:],
        ]
        assert _eval(checks=checks).exit_code == READY

    def test_a_settled_run_without_started_at_is_the_oldest(self):
        """A job cancelled before it began is settled with no start time; it must not
        outrank the green run that replaced it (review fold)."""
        checks = [
            _run("unit-tests", "cancelled", started_at=None, run_id=1),
            _run("unit-tests", "success", started_at="2026-10-23T10:05:00Z", run_id=2),
            *_REQUIRED[1:],
        ]
        assert _eval(checks=checks).exit_code == READY

    def test_a_same_named_check_from_another_app_is_still_judged(self):
        """A check is name + app: a failing `lint` posted by a second app is not
        superseded by the Actions `lint` job that started later."""
        checks = [
            _run("lint", "failure", started_at="2026-10-23T10:00:00Z", run_id=1, app_id=99),
            _run("lint", "success", started_at="2026-10-23T10:01:00Z", run_id=2, app_id=15368),
            _REQUIRED[0],
            *_REQUIRED[2:],
        ]
        assert _eval(checks=checks).exit_code == BLOCKED

    def test_dropped_runs_are_reported_not_silent(self):
        checks = [_run("unit-tests", "cancelled", started_at="2026-10-23T10:00:00Z", run_id=1), *_REQUIRED]
        assert "superseded-runs-ignored" in _codes(_eval(checks=checks))
        assert "superseded-runs-ignored" not in _codes(_eval())

    def test_composed_shell_and_verdict_on_the_1433_shape(self, monkeypatch):
        """The real composition: two check suites on one head SHA, the first cancelled by
        the second; `_slurped_check_runs` feeds `evaluate` and the verdict is READY."""
        import pr_merge_readiness as mod

        def _api(name, conclusion, started, run_id):
            return {
                "name": name,
                "id": run_id,
                "status": "completed",
                "conclusion": conclusion,
                "started_at": started,
                "app": {"id": 15368},
                "output": {},
            }

        names = [c["name"] for c in _REQUIRED]
        old = [_api(n, "cancelled", "2026-10-23T10:00:00Z", i) for i, n in enumerate(names, 1)]
        new = [_api(n, "success", "2026-10-23T10:04:00Z", i) for i, n in enumerate(names, 100)]
        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: [{"check_runs": new}, {"check_runs": old}])
        result = _eval(checks=mod._slurped_check_runs("o/r", "sha"))
        assert result.exit_code == READY
        assert "check-failed" not in _codes(result)


class TestIoShell:
    """Review MODERATE M7: every earlier bug lived in the untested shell."""

    def test_slurped_check_runs_flattens_every_page(self, monkeypatch):
        """`--paginate --slurp` yields a LIST of pages; dropping pages 2+ would
        manufacture a false `required-check-absent`."""
        import pr_merge_readiness as mod

        pages = [
            {"check_runs": [{"name": "unit-tests", "status": "completed", "conclusion": "success", "output": {}}]},
            {"check_runs": [{"name": "lint", "status": "completed", "conclusion": "success", "output": {}}]},
        ]
        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: pages)
        runs = mod._slurped_check_runs("o/r", "sha")
        assert [r["name"] for r in runs] == ["unit-tests", "lint"]

    def test_slurped_check_runs_carry_started_at_and_id(self, monkeypatch):
        """The latest-run filter orders on these two fields; dropping them in the shell
        would leave the pure filter judging every run as equally old."""
        import pr_merge_readiness as mod

        page = {
            "check_runs": [
                {"name": "lint", "id": 7, "started_at": "2026-10-23T10:00:00Z", "app": {"id": 15368}, "output": {}}
            ]
        }
        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: [page])
        (run,) = mod._slurped_check_runs("o/r", "sha")
        assert (run["id"], run["started_at"], run["app_id"]) == (7, "2026-10-23T10:00:00Z", 15368)

    def test_slurped_check_runs_tolerates_a_single_object(self, monkeypatch):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: {"check_runs": [{"name": "lint", "output": {}}]})
        assert [r["name"] for r in mod._slurped_check_runs("o/r", "sha")] == ["lint"]

    def test_gh_json_raises_on_empty_output(self, monkeypatch):
        """Previously returned None, which callers then subscripted → traceback."""
        import pr_merge_readiness as mod

        class _P:
            returncode = 0
            stdout = ""
            stderr = ""

        monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: _P())
        with pytest.raises(RuntimeError, match="no output"):
            mod._gh_json(["api", "x"])

    def test_main_returns_tool_error_when_fetch_fails(self, monkeypatch):
        import pr_merge_readiness as mod

        def _boom(*a, **k):
            raise RuntimeError("gh exploded")

        monkeypatch.setattr(mod, "_fetch", _boom)
        assert mod.main(["654"]) == mod.TOOL_ERROR


class TestRendering:
    def test_blocking_sorts_before_info(self):
        result = _eval(
            pr={"mergeStateStatus": "BLOCKED", "mergeable": "MERGEABLE"},
            alerts=[{"number": 1, "rule_id": "r", "severity": "high", "path": "p", "line": 1}],
            rules=["code_scanning"],
        )
        assert result.render().splitlines()[0].startswith("[BLOCKING]")


@pytest.mark.parametrize("state", ["queued", "in_progress", "pending", "waiting", "requested"])
def test_every_unsettled_status_withholds_a_verdict(state):
    checks = [*_REQUIRED, {"name": "something", "status": state, "conclusion": None}]
    assert _eval(checks=checks).exit_code == UNSETTLED


class TestClosedOrMergedPr:
    """Live-run finding: a merged PR reported UNSETTLED with UNKNOWN merge fields."""

    @pytest.mark.parametrize("state", ["MERGED", "CLOSED"])
    def test_closed_pr_is_reported_plainly(self, state):
        result = _eval(pr={"state": state, "mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"})
        assert result.exit_code == READY
        assert "already-closed" in _codes(result)
        assert state in result.render()

    def test_open_pr_is_still_evaluated(self):
        result = _eval(pr={"state": "OPEN", "mergeStateStatus": "DIRTY", "mergeable": "CONFLICTING"})
        assert result.exit_code == BLOCKED


class TestBranchRulesFallback:
    """A failed /rules/branches read is not 'no rules': fall back to active rulesets.

    (The script first called /rules/branch/ — singular — which 404s on EVERY repo, so the
    fallback ran every time and reported other branches' rulesets as gating main.)"""

    def test_falls_back_to_active_rulesets(self, monkeypatch):
        import pr_merge_readiness as mod

        def fake(args, **kw):
            path = args[1]
            if "/rules/branches/" in path:
                raise RuntimeError("gh: Not Found (HTTP 404)")
            if path.endswith("/rulesets"):
                return [{"id": 1}]
            return {
                "enforcement": "active",
                "rules": [
                    {"type": "code_scanning"},
                    {
                        "type": "required_status_checks",
                        "parameters": {"required_status_checks": [{"context": "unit-tests"}]},
                    },
                ],
            }

        monkeypatch.setattr(mod, "_gh_json", fake)
        rules, contexts, err = mod._branch_rules("o/r", "main")
        assert err is None
        assert "code_scanning" in rules
        assert contexts == ["unit-tests"]

    def test_inactive_rulesets_are_ignored(self, monkeypatch):
        import pr_merge_readiness as mod

        def fake(args, **kw):
            path = args[1]
            if "/rules/branches/" in path:
                raise RuntimeError("404")
            if path.endswith("/rulesets"):
                return [{"id": 1}]
            return {"enforcement": "disabled", "rules": [{"type": "code_scanning"}]}

        monkeypatch.setattr(mod, "_gh_json", fake)
        rules, _, err = mod._branch_rules("o/r", "main")
        assert rules == [] and err is None

    def test_both_paths_failing_reports_unverified(self, monkeypatch):
        import pr_merge_readiness as mod

        def boom(*a, **k):
            raise RuntimeError("nope")

        monkeypatch.setattr(mod, "_gh_json", boom)
        _, _, err = mod._branch_rules("o/r", "main")
        assert err is not None and "could not read" in err


class TestBranchRulesScope:
    """A ruleset for another branch must never be reported as gating the PR's base."""

    @staticmethod
    def _fake(rulesets, *, effective_fails=True, default_branch="main"):
        def fake(args, **kw):
            path = args[1]
            if "/rules/branches/" in path:
                if effective_fails:
                    raise RuntimeError("gh: Not Found (HTTP 404)")
                return [{"type": "deletion"}]
            if path.endswith("/rulesets"):
                return [{"id": i} for i in rulesets]
            if "/rulesets/" in path:
                return rulesets[int(path.rsplit("/", 1)[1])]
            if default_branch is None:
                raise RuntimeError("repo read failed")
            return {"default_branch": default_branch}

        return fake

    def test_effective_endpoint_is_plural_branches(self, monkeypatch):
        import pr_merge_readiness as mod

        seen = []

        def fake(args, **kw):
            seen.append(args[1])
            return [{"type": "code_scanning"}]

        monkeypatch.setattr(mod, "_gh_json", fake)
        rules, _, err = mod._branch_rules("o/r", "main")
        assert seen == ["repos/o/r/rules/branches/main"]
        assert rules == ["code_scanning"] and err is None

    def test_fallback_skips_ruleset_for_another_branch(self, monkeypatch):
        import pr_merge_readiness as mod

        rulesets = {
            1: {
                "enforcement": "active",
                "target": "branch",
                "conditions": {"ref_name": {"include": ["~DEFAULT_BRANCH"], "exclude": []}},
                "rules": [{"type": "code_scanning"}],
            },
            2: {
                "enforcement": "active",
                "target": "branch",
                "conditions": {"ref_name": {"include": ["refs/heads/b4-fire-ledger"], "exclude": []}},
                "rules": [
                    {"type": "required_signatures"},
                    {
                        "type": "required_status_checks",
                        "parameters": {"required_status_checks": [{"context": "ledger-only"}]},
                    },
                ],
            },
            3: {"enforcement": "active", "target": "tag", "rules": [{"type": "creation"}]},
        }
        monkeypatch.setattr(mod, "_gh_json", self._fake(rulesets))
        rules, contexts, err = mod._branch_rules("o/r", "main")
        assert err is None
        assert rules == ["code_scanning"]
        assert contexts == []

    def test_ruleset_applies_patterns(self):
        import pr_merge_readiness as mod

        def rs(include, exclude=()):
            return {
                "target": "branch",
                "conditions": {"ref_name": {"include": list(include), "exclude": list(exclude)}},
            }

        assert mod._ruleset_applies(rs(["~ALL"]), "main", "main")
        assert mod._ruleset_applies(rs(["refs/heads/main"]), "main", "main")
        assert mod._ruleset_applies(rs(["refs/heads/rel*"]), "release-1", "main")
        assert not mod._ruleset_applies(rs(["~DEFAULT_BRANCH"]), "feature", "main")
        assert not mod._ruleset_applies(rs(["~ALL"], ["refs/heads/main"]), "main", "main")
        # Fail-closed: unknown default branch and wildcard excludes both keep the ruleset.
        assert mod._ruleset_applies(rs(["~DEFAULT_BRANCH"]), "main", None)
        assert mod._ruleset_applies(rs(["~ALL"], ["~DEFAULT_BRANCH"]), "release", None)
        assert not mod._ruleset_applies(rs(["~ALL"], ["~DEFAULT_BRANCH"]), "main", "main")
        # A bare-name exclude matches nothing on GitHub, so it must not drop the ruleset.
        assert mod._ruleset_applies(rs(["~ALL"], ["main"]), "main", "main")
        # Brace patterns cannot be evaluated here: count them as covering base.
        assert mod._ruleset_applies(rs(["refs/heads/{main,dev}"]), "main", "main")
        # Malformed conditions read as "no ref condition", never a crash.
        assert mod._ruleset_applies({"conditions": {"ref_name": ["x"]}}, "main", "main")
        assert mod._ruleset_applies({"conditions": ["x"]}, "main", "main")
        assert mod._ruleset_applies(rs(["~ALL"], ["refs/heads/ma*"]), "main", "main")
        # No ref_name condition: applies to every branch.
        assert mod._ruleset_applies({"target": "branch"}, "main", "main")

    def test_empty_base_is_unverified_not_empty(self, monkeypatch):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: [])
        rules, _, err = mod._branch_rules("o/r", "")
        assert rules == [] and err is not None

    def test_base_is_url_quoted(self, monkeypatch):
        import pr_merge_readiness as mod

        seen = []
        monkeypatch.setattr(mod, "_gh_json", lambda args, **k: seen.append(args[1]) or [])
        mod._branch_rules("o/r", "feat/a#b")
        assert seen == ["repos/o/r/rules/branches/feat/a%23b"]

    def test_malformed_ruleset_detail_is_unverified(self, monkeypatch):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", self._fake({1: ["not", "a", "dict"]}))
        _, _, err = mod._branch_rules("o/r", "main")
        assert err is not None and "could not read" in err

    def test_unreadable_default_branch_keeps_default_branch_rulesets(self, monkeypatch):
        import pr_merge_readiness as mod

        rulesets = {
            1: {
                "enforcement": "active",
                "conditions": {"ref_name": {"include": ["~DEFAULT_BRANCH"]}},
                "rules": [{"type": "code_scanning"}],
            }
        }
        monkeypatch.setattr(mod, "_gh_json", self._fake(rulesets, default_branch=None))
        rules, _, err = mod._branch_rules("o/r", "main")
        assert rules == ["code_scanning"] and err is None


class TestClassicProtectionContexts:
    """Required checks held by CLASSIC branch protection are read exactly, and CodeQL (D63,
    gated by a ruleset rule, never a context) stays required alongside them."""

    @staticmethod
    def _read(monkeypatch, payload):
        import pr_merge_readiness as mod

        def fake(args, **kw):
            if isinstance(payload, Exception):
                raise payload
            return payload

        monkeypatch.setattr(mod, "_gh_json", fake)
        return mod._classic_required_contexts("o/r", "main")

    def test_protected_branch_contexts_are_read(self, monkeypatch):
        payload = {
            "protected": True,
            "protection": {
                "required_status_checks": {"enforcement_level": "everyone", "contexts": ["unit-tests", "lint"]}
            },
        }
        assert self._read(monkeypatch, payload) == ["unit-tests", "lint"]

    def test_unprotected_branch_requires_none(self, monkeypatch):
        assert self._read(monkeypatch, {"protected": False}) == []

    def test_enforcement_off_requires_none(self, monkeypatch):
        payload = {"protected": True, "protection": {"required_status_checks": {"enforcement_level": "off"}}}
        assert self._read(monkeypatch, payload) == []

    def test_invisible_or_failed_read_is_unknown(self, monkeypatch):
        assert self._read(monkeypatch, {"protected": True}) is None
        assert self._read(monkeypatch, RuntimeError("403")) is None
        assert self._read(monkeypatch, ["not", "a", "dict"]) is None

    def test_fetch_merges_classic_contexts_into_required(self, monkeypatch):
        """The composition: `_fetch` hands classic protection's contexts to `evaluate`."""
        import pr_merge_readiness as mod

        def fake(args, **_):
            if args[:2] == ["pr", "view"]:
                return {"state": "OPEN", "headRefOid": "aaa", "baseRefName": "main"}
            if args[:2] == ["repo", "view"]:
                return {"nameWithOwner": "o/r"}
            if "check-runs" in args[1]:
                return [{"check_runs": []}]
            if args[1] == "repos/o/r/branches/main":
                return {
                    "protected": True,
                    "protection": {"required_status_checks": {"enforcement_level": "everyone", "contexts": ["lint"]}},
                }
            return []

        monkeypatch.setattr(mod, "_gh_json", fake)
        assert mod._fetch(1, None)["required_contexts"] == ("lint",)

    def test_required_check_sources(self):
        from pr_merge_readiness import (
            ALWAYS_REQUIRED_PATTERNS,
            REQUIRED_CHECK_PATTERNS,
            required_check_sources,
        )

        # Classic unknown: ruleset contexts are KEPT and every pattern applies too.
        assert required_check_sources(["ruleset-ctx"], None) == (("ruleset-ctx",), REQUIRED_CHECK_PATTERNS)
        assert required_check_sources([], None) == (None, REQUIRED_CHECK_PATTERNS)
        assert required_check_sources(["a", "b"], ["b", "c"]) == (("a", "b", "c"), ALWAYS_REQUIRED_PATTERNS)
        assert required_check_sources([], []) == (None, REQUIRED_CHECK_PATTERNS)

    def test_unknown_classic_still_checks_ruleset_contexts(self):
        """Review delta 2: an unreadable classic list must not drop a ruleset-required check."""
        from pr_merge_readiness import required_check_sources

        contexts, patterns = required_check_sources(["Python 3.11 compatibility"], None)
        result = evaluate(
            pr={"mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE", "baseRefName": "main"},
            checks=list(_REQUIRED),
            alerts=[],
            ruleset_rules=[],
            required_contexts=contexts,
            required_patterns=patterns,
            fetch_errors=(),
            suite_app_id=_ACTIONS,
            default_branch="main",
            commits=list(_SIGNED),
            head_sha="abc123def4567890",
            suite_reuse="",
        )
        assert result.exit_code == BLOCKED
        assert any("Python 3.11 compatibility" in f.detail for f in result.findings)

    def test_codeql_stays_required_with_exact_contexts(self):
        import pr_merge_readiness as mod

        checks = [c for c in _REQUIRED if c["name"] != "CodeQL"]
        contexts, patterns = mod.required_check_sources(
            ["unit-tests", "lint"], ["Release build (wheel contents + version)"]
        )
        result = evaluate(
            pr={"mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE", "baseRefName": "main"},
            checks=checks,
            alerts=[],
            ruleset_rules=[],
            required_contexts=contexts,
            required_patterns=patterns,
            fetch_errors=(),
            suite_app_id=_ACTIONS,
            default_branch="main",
            commits=list(_SIGNED),
            head_sha="abc123def4567890",
            suite_reuse="",
        )
        assert result.exit_code == BLOCKED
        assert any(f.code == "required-check-absent" and "codeql" in f.detail for f in result.findings)

    def test_exact_contexts_with_codeql_present_are_ready(self):
        result = _eval(contexts=("unit-tests", "lint", "Release build (wheel contents + version)"))
        assert result.exit_code == READY

    def test_exact_context_missing_blocks(self):
        checks = [c for c in _REQUIRED if c["name"] != "lint"]
        result = _eval(checks=checks, contexts=("unit-tests", "lint", "Release build (wheel contents + version)"))
        assert result.exit_code == BLOCKED


class TestSuiteOfRecord:
    """M64: CI's latest `unit-tests` run on the head SHA is the final full suite, so READY
    must prove it ran green (docs/plans/ci_suite_of_record_m64_approach.md)."""

    def _without_suite(self):
        return [c for c in _REQUIRED if c["name"] != "unit-tests"]

    def test_a_green_suite_is_named_as_the_final_full_suite(self):
        result = _eval()
        assert result.exit_code == READY
        record = next(f for f in result.findings if f.code == "suite-of-record")
        assert "abc123def456" in record.detail

    def test_the_pinned_app_id_matches_the_live_expected_settings_file(self):
        import pr_merge_readiness as mod

        assert mod.pinned_suite_app_id() == _ACTIONS

    def test_an_unreadable_settings_file_withholds_the_verdict(self, tmp_path):
        import pr_merge_readiness as mod

        assert mod.pinned_suite_app_id(tmp_path / "missing.json") is None
        (tmp_path / "s.json").write_text('{"protection": {"required_status_checks": {"checks": []}}}')
        assert mod.pinned_suite_app_id(tmp_path / "s.json") is None
        result = _eval(app_id=None)
        assert result.exit_code == UNSETTLED
        assert "suite-of-record-unpinned" in _codes(result)

    def test_a_same_named_suite_from_another_app_does_not_count(self):
        """Exact contexts match on name only; the suite of record also pins the app."""
        checks = [*self._without_suite(), _run("unit-tests", "success", started_at="t", run_id=5, app_id=99)]
        result = _eval(checks=checks, contexts=("unit-tests", "lint", "Release build (wheel contents + version)"))
        assert result.exit_code == BLOCKED
        assert "suite-of-record-absent" in _codes(result)

    def test_absent_suite_blocks_even_when_the_ruleset_no_longer_requires_it(self):
        result = _eval(checks=self._without_suite(), contexts=("lint",))
        assert result.exit_code == BLOCKED
        assert "suite-of-record-absent" in _codes(result)

    def test_absent_suite_while_checks_run_is_unsettled_not_blocking(self):
        checks = [*self._without_suite(), {"name": "lint2", "status": "queued", "conclusion": None}]
        result = _eval(checks=checks)
        assert result.exit_code == UNSETTLED
        assert "suite-of-record-not-yet-present" in _codes(result)

    def test_a_neutral_suite_is_not_green(self):
        """`neutral` is only INFO for other checks; for the suite of record it must block."""
        checks = [*self._without_suite(), _run("unit-tests", "neutral", started_at="t", run_id=5)]
        result = _eval(checks=checks)
        assert result.exit_code == BLOCKED
        assert "suite-of-record-not-green" in _codes(result)

    def test_a_cancelled_before_start_rerun_outranks_an_older_success(self):
        """Design review finding 6: the newest run by id is judged, start time or not."""
        checks = [
            *self._without_suite(),
            _run("unit-tests", "success", started_at="2026-10-23T10:00:00Z", run_id=1),
            _run("unit-tests", "cancelled", started_at=None, run_id=2),
        ]
        result = _eval(checks=checks)
        assert result.exit_code == BLOCKED
        assert "suite-of-record-not-green" in _codes(result)

    def test_a_running_suite_is_unsettled(self):
        checks = [*self._without_suite(), _run("unit-tests", None, started_at="t", run_id=3, status="in_progress")]
        result = _eval(checks=checks)
        assert result.exit_code == UNSETTLED
        assert "suite-of-record-running" in _codes(result)

    def test_a_reused_measurement_is_stated(self):
        result = _eval(reuse="reused")
        assert result.exit_code == READY
        assert "suite-of-record-reused" in _codes(result)

    def test_an_unknown_reuse_is_info_never_a_blocker(self):
        result = _eval(reuse="unknown: could not read job 1")
        assert result.exit_code == READY
        assert "suite-of-record-reuse-unknown" in _codes(result)

    def test_evaluate_without_the_app_id_is_a_type_error(self):
        """Forgetting the suite step must fail loudly, never skip it."""
        with pytest.raises(TypeError):
            evaluate(pr={}, checks=[], alerts=[], ruleset_rules=[])


class TestMergeStateUnknown:
    """Design review finding 2: UNKNOWN is GitHub still computing; a BEHIND PR reads this way."""

    @pytest.mark.parametrize(
        "pr",
        [
            {"state": "OPEN", "mergeStateStatus": "UNKNOWN", "mergeable": "MERGEABLE"},
            {"state": "OPEN", "mergeStateStatus": "CLEAN", "mergeable": "UNKNOWN"},
        ],
    )
    def test_unknown_is_unsettled(self, pr):
        result = _eval(pr=pr)
        assert result.exit_code == UNSETTLED
        assert "merge-state-unknown" in _codes(result)


class TestSuiteReuseLookup:
    """`_suite_reuse` reads the run's own job, exact per attempt (design review finding 3)."""

    def _run_with_job(self):
        return {"conclusion": "success", "details_url": "https://github.com/o/r/actions/runs/9/job/42"}

    @pytest.mark.parametrize(("step", "expected"), [("skipped", "reused"), ("success", "measured")])
    def test_the_fast_suite_step_decides(self, monkeypatch, step, expected):
        import pr_merge_readiness as mod

        calls = []

        def fake(args, **_):
            calls.append(args)
            return {"steps": [{"name": "Run required fast suite", "conclusion": step}]}

        monkeypatch.setattr(mod, "_gh_json", fake)
        assert mod._suite_reuse("o/r", self._run_with_job()) == expected
        assert calls == [["api", "repos/o/r/actions/jobs/42"]]

    def test_the_step_name_matches_the_workflow(self):
        """If the workflow renames the step, every lookup would silently read 'unknown'."""
        import pr_merge_readiness as mod

        workflow = (Path(__file__).resolve().parents[2] / ".github/workflows/test.yml").read_text()
        assert f"- name: {mod._FAST_SUITE_STEP}\n" in workflow

    @pytest.mark.parametrize(
        ("run", "job", "reason"),
        [
            ({"conclusion": "success", "details_url": "https://github.com/o/r/runs/9"}, None, "names no job"),
            (
                None,
                {"steps": [{"name": "Run required fast suite", "conclusion": "failure"}]},
                "ended failure",
            ),
            (None, {"steps": [{"name": "something else", "conclusion": "success"}]}, "has no"),
        ],
    )
    def test_every_unknown_path_says_why(self, monkeypatch, run, job, reason):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: job)
        got = mod._suite_reuse("o/r", run or self._run_with_job())
        assert got.startswith("unknown") and reason in got

    def test_a_failed_read_is_unknown(self, monkeypatch):
        import pr_merge_readiness as mod

        def boom(*a, **k):
            raise RuntimeError("403")

        monkeypatch.setattr(mod, "_gh_json", boom)
        assert mod._suite_reuse("o/r", self._run_with_job()).startswith("unknown")

    def test_no_lookup_for_a_run_that_did_not_pass(self, monkeypatch):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: pytest.fail("must not call gh"))
        assert mod._suite_reuse("o/r", {"conclusion": "failure"}) == ""
        assert mod._suite_reuse("o/r", None) == ""


class TestSuiteAppPin:
    """The pin is read from the PR's BASE branch, and any odd shape is 'unpinned', never a crash."""

    @pytest.mark.parametrize(
        "data", [[1], None, "x", {"protection": []}, {"protection": {"required_status_checks": 3}}]
    )
    def test_odd_shapes_are_unpinned(self, data):
        import pr_merge_readiness as mod

        assert mod.suite_app_id_from_settings(data) is None

    def test_the_pin_is_read_from_the_base_branch(self, monkeypatch):
        import pr_merge_readiness as mod

        seen = []

        def fake(args, **_):
            seen.append(args)
            return {"protection": {"required_status_checks": {"checks": [{"context": "unit-tests", "app_id": 7}]}}}

        monkeypatch.setattr(mod, "_gh_json", fake)
        assert mod._base_suite_app_id("o/r", "main") == (7, None)
        assert seen[0][-1] == "repos/o/r/contents/scripts/repo_settings_expected.json?ref=main"
        mod._base_suite_app_id("o/r", "feat/a+b#c")
        assert seen[1][-1].endswith("?ref=feat/a%2Bb%23c"), "a base name must not read another ref"

    def test_an_unreadable_base_pin_is_a_fetch_error(self, monkeypatch):
        import pr_merge_readiness as mod

        def boom(*a, **k):
            raise RuntimeError("404")

        monkeypatch.setattr(mod, "_gh_json", boom)
        app_id, err = mod._base_suite_app_id("o/r", "main")
        assert app_id is None and "could not read" in err
        assert mod._base_suite_app_id("o/r", "")[0] is None


def _fake_gh(*, heads, suite_conclusion="success", base_pin=15368):
    """A whole-repo `gh` stand-in: PR view (twice), check runs, alerts, rules, the base pin, the job."""
    heads = iter(heads)

    def fake(args, **_):
        if args[:2] == ["pr", "view"]:
            fields = args[args.index("--json") + 1]
            if fields == "headRefOid":
                return {"headRefOid": next(heads)}
            return {
                "state": "OPEN",
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "CLEAN",
                "headRefOid": next(heads),
                "baseRefName": "main",
            }
        if args[:2] == ["repo", "view"]:
            return {"nameWithOwner": "o/r"}
        path = " ".join(args)
        # Owner decisions 1-3 (2026-12-19): the default branch, the PR's REST record (unstacked), the
        # open-stacks list, and its commits (signed).
        if args[:2] == ["api", "repos/o/r"]:
            return {"default_branch": "main"}
        if args[1:2] and args[1].startswith("repos/o/r/pulls/") and args[1].count("/") == 4:
            return {"stack": None, "base": {"ref": "main", "repo": {"id": 1}}}
        if "pulls/" in path and "/commits" in path:
            return [[{"sha": "aaa", "parents": [{"sha": "p"}], "commit": {"verification": {"verified": True}}}]]
        if "check-runs" in path:
            runs = [
                {"name": c["name"], "id": i, "status": "completed", "conclusion": "success", "app": {"id": 15368}}
                for i, c in enumerate(_REQUIRED, 1)
            ]
            runs[0]["conclusion"] = suite_conclusion
            runs[0]["details_url"] = "https://github.com/o/r/actions/runs/9/job/42"
            return [{"check_runs": runs}]
        if "contents/scripts/repo_settings_expected.json" in path:
            return {
                "protection": {"required_status_checks": {"checks": [{"context": "unit-tests", "app_id": base_pin}]}}
            }
        if "actions/jobs/42" in path:
            return {"steps": [{"name": "Run required fast suite", "conclusion": "success"}]}
        return []

    return fake


class TestMainEndToEnd:
    """Executor finding 2: the real `main()` composition, `_fetch` keys feeding `evaluate`."""

    def test_a_green_pr_is_ready_and_names_its_head(self, monkeypatch, capsys):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", _fake_gh(heads=["aaa", "aaa"]))
        assert mod.main(["7"]) == READY
        out = capsys.readouterr().out
        assert "head aaa" in out and "suite-of-record" in out and "verdict is for head aaa" in out
        assert out.splitlines()[1].startswith("READY")

    def test_a_red_suite_blocks_through_main(self, monkeypatch):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", _fake_gh(heads=["aaa", "aaa"], suite_conclusion="neutral"))
        assert mod.main(["7"]) == BLOCKED

    def test_a_base_pin_for_another_app_blocks(self, monkeypatch):
        """The base branch's pin, not the checkout's, decides which app's unit-tests counts."""
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", _fake_gh(heads=["aaa", "aaa"], base_pin=99))
        assert mod.main(["7"]) == BLOCKED

    def test_a_merged_pr_prints_no_ready_line(self):
        result = _eval(pr={"state": "MERGED", "mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"})
        assert not result.render().startswith("READY")


class TestHeadMovedDuringRead:
    """Design review finding 1: a push between reads must withhold the verdict."""

    def test_a_moved_head_is_a_fetch_error(self, monkeypatch):
        import pr_merge_readiness as mod

        heads = iter(["aaa", "bbb"])

        def fake(args, **_):
            if args[:2] == ["pr", "view"]:
                fields = args[args.index("--json") + 1]
                if fields == "headRefOid":
                    return {"headRefOid": next(heads)}
                return {"state": "OPEN", "headRefOid": next(heads), "baseRefName": "main"}
            if args[:2] == ["repo", "view"]:
                return {"nameWithOwner": "o/r"}
            if "check-runs" in args[1]:
                return [{"check_runs": []}]
            return []

        monkeypatch.setattr(mod, "_gh_json", fake)
        surfaces = mod._fetch(1, None)
        assert any("moved from aaa to bbb" in e for e in surfaces["fetch_errors"])
        assert mod.evaluate(**surfaces).exit_code != READY

    def test_a_head_that_cannot_be_re_read_says_so(self, monkeypatch):
        import pr_merge_readiness as mod

        fake = _fake_gh(heads=["aaa", None])
        monkeypatch.setattr(mod, "_gh_json", fake)
        errors = mod._fetch(1, None)["fetch_errors"]
        assert any("could not re-read the PR head" in e for e in errors)


class TestWait:
    """`--wait` polls until nothing is in flight, waits through DRAFT, fails fast, never times out READY."""

    def _snapshots(self, monkeypatch, snapshots):
        import pr_merge_readiness as mod

        it = iter(snapshots)

        def fake_fetch(pr_number, repo):
            item = next(it)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(mod, "_fetch", fake_fetch)
        return mod

    @staticmethod
    def _surfaces(*, checks=None, state="CLEAN"):
        return {
            "pr": {
                "state": "OPEN",
                "mergeStateStatus": state,
                "mergeable": "MERGEABLE",
                "headRefOid": "aaa",
                "baseRefName": "main",
            },
            "checks": checks if checks is not None else list(_REQUIRED),
            "alerts": [],
            "ruleset_rules": [],
            "required_contexts": None,
            "fetch_errors": (),
            "suite_app_id": _ACTIONS,
            "default_branch": "main",
            "commits": list(_SIGNED),
            "head_sha": "aaa",
            "suite_reuse": "",
        }

    def _running(self, state="DRAFT"):
        checks = [_run("unit-tests", None, started_at="t", run_id=5, status="in_progress"), *_REQUIRED[1:]]
        return self._surfaces(checks=checks, state=state)

    def _wait(self, mod, *, timeout_s=1000.0, grace_s=25.0):
        now = [0.0]
        sleeps = []

        def sleep(s):
            sleeps.append(s)
            now[0] += s

        waited = mod._wait_for_verdict(
            1, None, timeout_s=timeout_s, interval_s=10, absent_grace_s=grace_s, clock=lambda: now[0], sleep=sleep
        )
        return waited, sleeps

    def test_waits_through_draft_until_ci_settles(self, monkeypatch):
        mod = self._snapshots(monkeypatch, [self._running(), self._running(), self._surfaces()])
        (surfaces, result), sleeps = self._wait(mod)
        assert result.exit_code == READY and len(sleeps) == 2

    def test_a_draft_with_ci_green_ends_the_wait_blocked_on_draft(self, monkeypatch):
        mod = self._snapshots(monkeypatch, [self._surfaces(state="DRAFT")])
        (_, result), sleeps = self._wait(mod)
        assert result.exit_code == BLOCKED and "merge-state-draft" in _codes(result) and not sleeps

    def test_a_settled_failure_ends_the_wait_while_others_still_run(self, monkeypatch):
        checks = [
            _run("unit-tests", "failure", started_at="t", run_id=5),
            {"name": "lint", "status": "in_progress", "conclusion": None},
            *_REQUIRED[2:],
        ]
        mod = self._snapshots(monkeypatch, [self._surfaces(checks=checks, state="DRAFT")])
        (_, result), sleeps = self._wait(mod)
        assert result.exit_code == BLOCKED and not sleeps

    def test_a_timeout_is_unsettled_never_a_verdict(self, monkeypatch):
        mod = self._snapshots(monkeypatch, [self._running()] * 5)
        (_, result), _ = self._wait(mod, timeout_s=25)
        assert result.exit_code == UNSETTLED

    def test_transient_read_errors_are_retried(self, monkeypatch):
        mod = self._snapshots(monkeypatch, [RuntimeError("502"), self._surfaces()])
        (_, result), sleeps = self._wait(mod)
        assert result.exit_code == READY and len(sleeps) == 1

    def test_three_read_errors_in_a_row_are_a_tool_error(self, monkeypatch):
        mod = self._snapshots(monkeypatch, [RuntimeError("502")] * 3)
        waited, _ = self._wait(mod)
        assert waited == mod.TOOL_ERROR

    def test_main_wait_prints_the_final_verdict_once(self, monkeypatch, capsys):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", _fake_gh(heads=["aaa", "aaa"]))
        assert mod.main(["7", "--wait", "--interval", "0"]) == READY
        out = capsys.readouterr().out
        assert out.count("PR #7:") == 1 and "suite-of-record" in out

    def test_a_wait_right_after_a_push_waits_for_the_check_runs_to_appear(self, monkeypatch):
        """Review SHOULD-FIX 1: no check runs yet is not 'absent' until the grace window passes."""
        none_yet = self._surfaces(checks=[], state="DRAFT")
        mod = self._snapshots(monkeypatch, [none_yet, self._running(), self._surfaces()])
        (_, result), sleeps = self._wait(mod)
        assert result.exit_code == READY and len(sleeps) == 2

    def test_checks_still_absent_after_the_grace_window_block(self, monkeypatch):
        mod = self._snapshots(monkeypatch, [self._surfaces(checks=[])] * 10)
        (_, result), sleeps = self._wait(mod, grace_s=25)
        assert result.exit_code == BLOCKED and "suite-of-record-absent" in _codes(result)
        assert sum(sleeps) >= 25

    def test_a_new_head_restarts_the_grace_window(self, monkeypatch):
        first = self._surfaces(checks=[])
        moved = {**self._surfaces(checks=[]), "head_sha": "bbb"}
        mod = self._snapshots(monkeypatch, [first, first, moved, moved, moved, moved])
        (surfaces, _), sleeps = self._wait(mod, grace_s=15)
        assert surfaces["head_sha"] == "bbb" and len(sleeps) == 4

    def test_a_merge_conflict_ends_the_wait(self, monkeypatch):
        conflicted = self._running(state="DIRTY")
        conflicted["pr"]["mergeable"] = "CONFLICTING"
        mod = self._snapshots(monkeypatch, [conflicted])
        (_, result), sleeps = self._wait(mod)
        assert "merge-conflict" in _codes(result) and not sleeps

    def test_a_failed_non_suite_check_ends_the_wait(self, monkeypatch):
        checks = [
            _run("unit-tests", None, started_at="t", run_id=5, status="in_progress"),
            _run("lint", "failure", started_at="t", run_id=6),
            *_REQUIRED[2:],
        ]
        mod = self._snapshots(monkeypatch, [self._surfaces(checks=checks, state="DRAFT")])
        (_, result), sleeps = self._wait(mod)
        assert "check-failed" in _codes(result) and not sleeps

    def test_an_unpinned_suite_ends_the_wait_at_once(self, monkeypatch):
        unpinned = {**self._running(), "suite_app_id": None}
        mod = self._snapshots(monkeypatch, [unpinned])
        (_, result), sleeps = self._wait(mod)
        assert result.exit_code != READY and "suite-of-record-unpinned" in _codes(result) and not sleeps

    def test_the_error_counter_resets_after_a_good_read(self, monkeypatch):
        boom = RuntimeError("502")
        mod = self._snapshots(monkeypatch, [boom, self._running(), boom, boom, self._surfaces()])
        (_, result), _ = self._wait(mod)
        assert result.exit_code == READY

    def test_a_timeout_with_no_successful_read_is_a_tool_error(self, monkeypatch):
        mod = self._snapshots(monkeypatch, [RuntimeError("502")])
        waited, _ = self._wait(mod, timeout_s=0)
        assert waited == mod.TOOL_ERROR

    @pytest.mark.parametrize("flag", ["--interval", "--timeout"])
    def test_negative_durations_are_refused(self, flag):
        import pr_merge_readiness as mod

        with pytest.raises(SystemExit) as exc:
            mod.main(["7", "--wait", flag, "-1"])
        assert exc.value.code == 2

    def test_a_transient_pin_read_error_keeps_waiting(self, monkeypatch):
        """Delta review: one failed read of the base pin is not 'unpinned for good'."""
        pin_error = {
            **self._running(),
            "suite_app_id": None,
            "fetch_errors": ("could not read scripts/repo_settings_expected.json on main (502)",),
        }
        mod = self._snapshots(monkeypatch, [pin_error, self._running(), self._surfaces()])
        (_, result), sleeps = self._wait(mod)
        assert result.exit_code == READY and len(sleeps) == 2

    def test_an_absence_that_clears_and_returns_gets_a_fresh_grace_window(self, monkeypatch):
        absent = self._surfaces(checks=[])
        snapshots = [absent, absent, self._running(), absent, absent, absent, absent, absent]
        mod = self._snapshots(monkeypatch, snapshots)
        (_, result), sleeps = self._wait(mod, grace_s=25)
        # Without the reset the second absence would inherit t=0 and end at the 4th read.
        assert result.exit_code == BLOCKED and len(sleeps) >= 6


class TestDraftFlag:
    """GitHub reported draft #1812 as mergeStateStatus=CLEAN; the isDraft flag is read on its own."""

    def test_a_draft_reported_clean_is_blocked(self):
        result = _eval(pr={"state": "OPEN", "mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE", "isDraft": True})
        assert result.exit_code == BLOCKED and "merge-state-draft" in _codes(result)
        assert not result.render().startswith("READY")

    def test_a_draft_state_and_flag_report_it_once(self):
        result = _eval(pr={"state": "OPEN", "mergeStateStatus": "DRAFT", "mergeable": "MERGEABLE", "isDraft": True})
        assert [f.code for f in result.findings].count("merge-state-draft") == 1

    def test_a_ready_pr_is_unaffected(self):
        pr = {"state": "OPEN", "mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE", "isDraft": False}
        assert _eval(pr=pr).exit_code == READY

    def test_the_flag_is_fetched(self, monkeypatch):
        import pr_merge_readiness as mod

        asked = []
        fake = _fake_gh(heads=["aaa", "aaa"])

        def spy(args, **k):
            if args[:2] == ["pr", "view"]:
                asked.append(args[args.index("--json") + 1])
            return fake(args, **k)

        monkeypatch.setattr(mod, "_gh_json", spy)
        mod._fetch(7, None)
        assert "isDraft" in asked[0].split(",")


# ── Linked stacks and owner decisions 1-3 (docs/plans/stacked_prs_readiness_approach.md) ──────

_REPO_ID = 1503452312  # the shapes below are those of dennys246/stack-rules-scratch, read 2026-12-19
_TIP = "e0e1323543e9ae1da453220db2f23c71d38dd6de"


def _sha(c):
    return c * 40


def _gh_commit(sha, parents, *, verified=True, committer="noreply@github.com"):
    return {
        "sha": sha,
        "parents": [{"sha": p} for p in parents],
        "commit": {"verification": {"verified": verified}, "committer": {"email": committer}},
    }


class _StackRepo:
    """A `gh` stand-in for a repo holding one linked stack, answering in the REST shapes measured on
    the scratch repo (`pulls/N`, `stacks/N`, `stacks?state=open`, `compare`, `pulls/N/commits`)."""

    def __init__(self, layers=None, *, number=25, base_ref="main", default="main"):
        self.number, self.base_ref, self.default = number, base_ref, default
        self.layers = layers or [
            {"number": 22, "ref": "t6a", "head": _sha("a")},
            {"number": 23, "ref": "t6b", "head": _sha("b")},
            {"number": 24, "ref": "t6c", "head": _sha("c")},
        ]
        for layer in self.layers:
            layer.setdefault("state", "open")
            layer.setdefault("merged", False)
            layer.setdefault("draft", False)
            layer.setdefault("repo_id", _REPO_ID)
            layer.setdefault("body", f"Stack layer.\n\nReviewed-head: {layer['head']}\n")
            layer.setdefault("checks", [dict(c) for c in _REQUIRED])
            layer.setdefault("commits", [_gh_commit(layer["head"], [_sha("9")])])
            layer.setdefault("merge_state", "CLEAN")
        self.compares = {}  # (base, head) -> response; default: base is an ancestor of head
        self.seen = []
        self.stack_reads = 0
        self.on_second_stack_read = None
        self.unstacked = []  # numbers whose pulls/N carries no stack
        self.tip = _TIP
        self.unsigned = set()  # SHAs whose commits/{sha} verification is false

    def layer(self, number):
        return next(layer for layer in self.layers if layer["number"] == number)

    def _bases(self):
        below, bases = self.base_ref, {}
        for layer in self.layers:
            bases[layer["number"]] = below
            if layer["state"] == "open":
                below = layer["ref"]
        return bases

    def _stack_object(self):
        bases = self._bases()
        return {
            "id": 5486758,
            "number": self.number,
            "base": {"ref": self.base_ref},
            "open": True,
            "pull_requests": [
                {
                    "number": layer["number"],
                    "head": {"ref": layer["ref"], "sha": layer["head"], "repo": {"id": layer["repo_id"]}},
                    "base": {"ref": bases[layer["number"]], "repo": {"id": _REPO_ID}},
                    "state": "closed" if layer["merged"] else layer["state"],
                    "merged_at": "2026-12-19T16:30:50Z" if layer["merged"] else None,
                    "draft": layer["draft"],
                }
                for layer in self.layers
            ],
        }

    def _pull(self, number):
        layer = self.layer(number)
        position = self.layers.index(layer) + 1
        data = {
            "number": number,
            "state": "closed" if layer["merged"] else layer["state"],
            "merged": layer["merged"],
            "draft": layer["draft"],
            "body": layer["body"],
            "head": {"ref": layer["ref"], "sha": layer["head"], "repo": {"id": layer["repo_id"]}},
            "base": {"ref": self._bases()[number], "repo": {"id": _REPO_ID}},
        }
        if number not in self.unstacked:  # GitHub omits the key for an unstacked PR (measured)
            data["stack"] = {
                "base": {"ref": self.base_ref, "sha": self.tip},
                "id": 5486758,
                "number": self.number,
                "position": position,
                "size": len(self.layers),
            }
        return data

    def _view(self, number, fields):
        layer = self.layer(number)
        if fields == "headRefOid":
            return {"headRefOid": layer["head"]}
        return {
            "state": "MERGED" if layer["merged"] else layer["state"].upper(),
            "mergeable": "MERGEABLE",
            "mergeStateStatus": layer["merge_state"],
            "headRefOid": layer["head"],
            "baseRefName": self._bases()[number],
            "isDraft": layer["draft"],
        }

    def _check_runs(self, sha):
        layer = next(layer for layer in self.layers if layer["head"] == sha)
        runs = [
            {
                "name": c["name"],
                "id": i,
                "status": c.get("status", "completed"),
                "conclusion": c.get("conclusion"),
                "app": {"id": c.get("app_id", 15368)},
            }
            for i, c in enumerate(layer["checks"], 1)
        ]
        return [{"check_runs": runs}]

    def __call__(self, args, **_):
        self.seen.append(args)
        if args[:2] == ["pr", "view"]:
            return self._view(int(args[2]), args[args.index("--json") + 1])
        if args[:2] == ["repo", "view"]:
            return {"nameWithOwner": "o/r"}
        path = args[1]
        if path == "repos/o/r":
            return {"default_branch": self.default}
        if path.startswith("repos/o/r/pulls/") and path.endswith("/commits"):
            return [self.layer(int(path.split("/")[4]))["commits"]]
        if path.startswith("repos/o/r/pulls/"):
            return self._pull(int(path.split("/")[4]))
        if path == f"repos/o/r/stacks/{self.number}":
            self.stack_reads += 1
            if self.stack_reads == 2 and self.on_second_stack_read:
                self.on_second_stack_read(self)
            return self._stack_object()
        if path.startswith("repos/o/r/stacks?state=open"):
            return [[self._stack_object()]]
        if path.startswith("repos/o/r/git/ref/heads/"):
            return {"object": {"sha": self.tip}}
        if path.startswith("repos/o/r/commits/") and path.count("/") == 4:
            sha = path.rsplit("/", 1)[1]
            return {"sha": sha, "commit": {"verification": {"verified": sha not in self.unsigned}}}
        if path.startswith("repos/o/r/compare/"):
            base, head = path.split("/compare/")[1].split("...")
            answer = self.compares.get((base, head), {"status": "ahead", "ahead_by": 1, "behind_by": 0})
            if isinstance(answer, Exception):
                raise answer
            return answer
        if "check-runs" in path:
            return self._check_runs(path.split("/")[4])
        if "contents/scripts/repo_settings_expected.json" in args[-1]:
            return {"protection": {"required_status_checks": {"checks": [{"context": "unit-tests", "app_id": 15368}]}}}
        return []


def _stack_run(monkeypatch, repo, pr_number):
    import pr_merge_readiness as mod

    monkeypatch.setattr(mod, "_gh_json", repo)
    surfaces = mod._fetch(pr_number, None)
    return mod.verdict(surfaces)


def _member(result, number):
    return next(m for m in result.members if m.number == number)


class TestStackVerdict:
    """Plan §4's list: the whole stack is judged, bottom-up, on its own heads, against main."""

    def test_a_green_stack_is_ready_bottom_up_through_main(self, monkeypatch, capsys):
        import pr_merge_readiness as mod

        repo = _StackRepo()
        monkeypatch.setattr(mod, "_gh_json", repo)
        assert mod.main(["24"]) == READY
        out = capsys.readouterr().out
        listed = out[out.index("Stack #25") :]
        assert listed.index("  #22 ") < listed.index("  #23 ") < listed.index("  #24 ")
        assert "merge-async on #24 merges #22..#24" in out and "Stack #25" in out
        assert f"reviewed {_sha('b')}" in out

    def test_a_stack_whose_middle_pr_is_red_is_blocked(self, monkeypatch):
        repo = _StackRepo()
        repo.layer(23)["checks"][0]["conclusion"] = "failure"
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED
        assert "check-failed" in _codes(_member(result, 23).result)
        assert _member(result, 22).result.exit_code == READY

    def test_a_stack_missing_a_check_on_one_head_is_blocked(self, monkeypatch):
        repo = _StackRepo()
        repo.layer(22)["checks"] = [c for c in repo.layer(22)["checks"] if c["name"] != "lint"]
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED
        assert "required-check-absent" in _codes(_member(result, 22).result)

    def test_an_upper_pr_is_judged_against_main_not_its_unprotected_base(self, monkeypatch):
        """The upper PRs' bases (t6a, t6b) have no rules and no pin file of their own; every rule,
        required-context and pin read must name main."""
        repo = _StackRepo()
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == READY
        rule_reads = [a[1] for a in repo.seen if a[0] == "api" and ("/rules/" in a[1] or "/branches/" in a[1])]
        pin_reads = [a[-1] for a in repo.seen if "repo_settings_expected.json" in a[-1]]
        assert rule_reads and all(r.endswith("/main") for r in rule_reads), rule_reads
        assert len(pin_reads) == 3 and all(r.endswith("?ref=main") for r in pin_reads)

    def test_an_upper_pr_never_reads_rules_for_its_feature_base(self, monkeypatch):
        repo = _StackRepo()
        _stack_run(monkeypatch, repo, 24)
        assert not [a for a in repo.seen if any(ref in " ".join(a) for ref in ("t6a", "t6b"))]

    def test_a_stack_behind_main_is_blocked_naming_the_merge_update_bottom_up(self, monkeypatch):
        repo = _StackRepo()
        for layer in repo.layers:
            repo.compares[(_TIP, layer["head"])] = {"status": "diverged", "ahead_by": 1, "behind_by": 14}
        result = _stack_run(monkeypatch, repo, 24)
        (finding,) = [f for f in result.stack_findings if f.code == "stack-behind"]
        assert result.exit_code == BLOCKED and finding.severity == "BLOCKING"
        assert "updatePullRequestBranch" in finding.detail and "#22, then #23, then #24" in finding.detail

    def test_a_behind_status_names_the_bottom_most_behind_layer(self, monkeypatch):
        repo = _StackRepo()
        repo.compares[(_TIP, _sha("b"))] = {"status": "behind", "ahead_by": 0, "behind_by": 2}
        result = _stack_run(monkeypatch, repo, 24)
        (finding,) = [f for f in result.stack_findings if f.code == "stack-behind"]
        assert "#23, then #24" in finding.detail and "#22" not in finding.detail

    def test_a_lower_head_that_moved_after_the_upper_ci_is_not_carried_up(self, monkeypatch):
        """A fold on #22 after #23's CI ran: #22's head is not in #23's (rule 4)."""
        repo = _StackRepo()
        repo.compares[(_sha("a"), _sha("b"))] = {"status": "diverged", "ahead_by": 1, "behind_by": 1}
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED
        (finding,) = [f for f in result.stack_findings if f.code == "stack-not-carried-up"]
        assert "#22" in finding.detail and "#23" in finding.detail

    def test_a_pr_outside_any_stack_keeps_the_single_verdict(self, monkeypatch, capsys):
        import pr_merge_readiness as mod

        monkeypatch.setattr(mod, "_gh_json", _fake_gh(heads=["aaa", "aaa"]))
        surfaces = mod._fetch(7, None)
        assert "stack" not in surfaces
        result = mod.verdict(surfaces)
        assert result.exit_code == READY and result.stack_number is None
        assert not _codes(result) & {"stack-state-unknown", "base-not-default", "unsigned-commit"}


class TestStackDesignPass:
    """One test per design-pass item of the approach note."""

    def test_n_not_the_top_is_blocked_naming_the_top(self, monkeypatch):
        result = _stack_run(monkeypatch, _StackRepo(), 23)
        (finding,) = [f for f in result.stack_findings if f.code == "stack-not-top"]
        assert result.exit_code == BLOCKED and "#24" in finding.detail

    def test_top_is_computed_from_open_members_not_size(self, monkeypatch):
        """Stack 25 as measured: #24 closed, so #23 is the top although `size` is 3."""
        repo = _StackRepo()
        repo.layer(24)["state"] = "closed"
        result = _stack_run(monkeypatch, repo, 23)
        assert "stack-not-top" not in {f.code for f in result.stack_findings}
        assert "stack-member-closed" in {f.code for f in result.stack_findings}
        assert result.exit_code == BLOCKED and _member(result, 24).result is None

    def test_a_missing_stack_key_with_an_open_stack_listing_it_is_unsettled(self, monkeypatch):
        """GitHub omits `stack` for an unstacked PR (measured), so a missing key is only "unstacked"
        when no open stack lists the PR; a bottom PR (base main) listed in one is never judged alone."""
        repo = _StackRepo()
        original = repo._pull

        def pull(number):
            data = original(number)
            if number == 22:
                del data["stack"]
            return data

        repo._pull = pull
        result = _stack_run(monkeypatch, repo, 22)
        assert result.stack_number is None
        assert result.exit_code == UNSETTLED and "stack-state-unknown" in _codes(result)

    def test_a_missing_stack_key_and_no_listing_is_unstacked(self, monkeypatch):
        import pr_merge_readiness as mod

        fake = _fake_gh(heads=["aaa", "aaa"])

        def no_stack_key(args, **k):
            if args[:2] == ["api", "repos/o/r/pulls/7"]:
                return {"number": 7, "base": {"ref": "main"}}
            return fake(args, **k)

        monkeypatch.setattr(mod, "_gh_json", no_stack_key)
        assert mod.verdict(mod._fetch(7, None)).exit_code == READY

    @pytest.mark.parametrize("raw", [RuntimeError("502"), ["not", "a", "pr"], {"stack": "weird"}])
    def test_an_unreadable_pull_or_stack_value_is_unsettled(self, monkeypatch, raw):
        import pr_merge_readiness as mod

        fake = _fake_gh(heads=["aaa", "aaa"])

        def broken(args, **k):
            if args[:2] == ["api", "repos/o/r/pulls/7"]:
                if isinstance(raw, Exception):
                    raise raw
                return raw
            return fake(args, **k)

        monkeypatch.setattr(mod, "_gh_json", broken)
        result = mod.verdict(mod._fetch(7, None))
        assert result.exit_code == UNSETTLED and "stack-state-unknown" in _codes(result)

    def test_an_unreadable_open_stacks_list_is_unsettled(self, monkeypatch):
        import pr_merge_readiness as mod

        fake = _fake_gh(heads=["aaa", "aaa"])

        def broken(args, **k):
            if args[1:2] and args[1].startswith("repos/o/r/stacks"):
                raise RuntimeError("502")
            return fake(args, **k)

        monkeypatch.setattr(mod, "_gh_json", broken)
        result = mod.verdict(mod._fetch(7, None))
        assert result.exit_code == UNSETTLED and "stack-state-unknown" in _codes(result)

    def test_null_stack_contradicted_by_the_open_stacks_list_is_unsettled(self, monkeypatch):
        repo = _StackRepo()
        repo.unstacked = [22]
        result = _stack_run(monkeypatch, repo, 22)
        assert result.stack_number is None
        assert result.exit_code == UNSETTLED and "stack-state-unknown" in _codes(result)

    def test_a_listed_stack_whose_open_is_false_does_not_contradict_null(self, monkeypatch):
        import pr_merge_readiness as mod

        repo = _StackRepo()
        repo.unstacked = [22]
        closed = repo._stack_object()
        closed["open"] = False
        monkeypatch.setattr(mod, "_gh_json", repo)
        monkeypatch.setattr(repo, "_stack_object", lambda: closed)
        assert mod._open_stacks_listing("o/r", 22) == ([], None)

    def test_a_partially_merged_stack_is_blocked(self, monkeypatch):
        """Stack 8 as measured: its bottom PR merged alone and the next one was retargeted to main."""
        repo = _StackRepo()
        repo.layer(22)["merged"] = True
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED
        assert "stack-partially-merged" in {f.code for f in result.stack_findings}
        assert _member(result, 22).state == "merged" and _member(result, 22).result is None

    def test_a_closed_member_below_the_top_is_blocked(self, monkeypatch):
        repo = _StackRepo()
        repo.layer(23)["state"] = "closed"
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED and "stack-member-closed" in {f.code for f in result.stack_findings}

    def test_a_fork_member_is_blocked(self, monkeypatch):
        repo = _StackRepo()
        repo.layer(23)["repo_id"] = 999
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED and "stack-member-fork" in {f.code for f in result.stack_findings}

    @pytest.mark.parametrize(
        "answer",
        [
            {"status": "diverged", "ahead_by": 1, "behind_by": 0},  # a status that contradicts its own counts
            {"status": "weird", "behind_by": 0},
            {"status": "ahead"},  # no behind_by
            RuntimeError("compare 404"),
        ],
    )
    def test_an_unreadable_or_contradictory_compare_is_unsettled(self, monkeypatch, answer):
        repo = _StackRepo()
        repo.compares[(_sha("a"), _sha("b"))] = answer
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == UNSETTLED
        assert "stack-ancestry-unverified" in {f.code for f in result.stack_findings}

    def test_a_diverged_compare_with_commits_missing_blocks(self, monkeypatch):
        """`diverged` with behind_by > 0 is how GitHub reports a branch that lacks commits of its
        base while having its own, so it is the behind / not-carried-up case, not an unknown."""
        repo = _StackRepo()
        repo.compares[(_TIP, _sha("a"))] = {"status": "diverged", "ahead_by": 1, "behind_by": 3}
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED and "stack-behind" in {f.code for f in result.stack_findings}

    def test_exit_precedence_is_blocked_before_unsettled(self, monkeypatch):
        """UNSETTLED=2 is numerically larger than BLOCKED=1; the precedence is not the max."""
        repo = _StackRepo()
        repo.layer(22)["checks"][1]["conclusion"] = "failure"  # BLOCKED member
        repo.layer(24)["checks"][1].update(status="in_progress", conclusion=None)  # UNSETTLED member
        result = _stack_run(monkeypatch, repo, 24)
        assert _member(result, 24).result.exit_code == UNSETTLED
        assert result.exit_code == BLOCKED

    def test_exit_code_for_precedence(self):
        from pr_merge_readiness import Finding, exit_code_for

        assert exit_code_for([Finding("UNSETTLED", "x", ""), Finding("BLOCKING", "y", "")]) == BLOCKED
        assert exit_code_for([Finding("UNSETTLED", "x", ""), Finding("INFO", "y", "")]) == UNSETTLED
        assert exit_code_for([Finding("INFO", "y", "")]) == READY

    def test_a_head_that_moves_during_the_read_is_unsettled(self, monkeypatch):
        repo = _StackRepo()

        def push(r):
            r.layer(23)["head"] = _sha("d")

        repo.on_second_stack_read = push
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == UNSETTLED
        assert "stack-moved-during-read" in {f.code for f in result.stack_findings}

    def test_membership_that_changes_during_the_read_is_unsettled(self, monkeypatch):
        repo = _StackRepo()

        def close(r):
            r.layer(24)["state"] = "closed"

        repo.on_second_stack_read = close
        result = _stack_run(monkeypatch, repo, 24)
        assert "stack-moved-during-read" in {f.code for f in result.stack_findings}
        assert result.exit_code != READY

    def test_a_member_whose_stack_number_disagrees_is_inconsistent(self, monkeypatch):
        repo = _StackRepo()
        original = repo._pull

        def pull(number):
            data = original(number)
            if number == 23:
                data["stack"]["number"] = 99
            return data

        repo._pull = pull
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == UNSETTLED and "stack-inconsistent" in {f.code for f in result.stack_findings}

    def test_a_stack_based_on_another_branch_is_blocked(self, monkeypatch):
        repo = _StackRepo(base_ref="develop")
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED
        assert "stack-base-not-default" in {f.code for f in result.stack_findings}
        assert "base-not-default" not in _codes(result), "a stacked member's own base is the layer below"

    def test_drafts_are_shown_distinctly(self, monkeypatch):
        repo = _StackRepo()
        repo.layer(23)["draft"] = True
        result = _stack_run(monkeypatch, repo, 24)
        rendered = result.render()
        assert "#23 [DRAFT]" in rendered and "#22 [DRAFT]" not in rendered
        blocking = {f.code for f in _member(result, 23).result.findings if f.severity == "BLOCKING"}
        assert blocking == {"merge-state-draft"}, "rule 4: only merge-state-draft remains, readable off the list"


class TestReviewedHead:
    """Owner decision 3: `Reviewed-head: <sha>` names the reviewed head of each stacked member."""

    @pytest.mark.parametrize(
        "body, code",
        [
            ("no line here", "reviewed-head-missing"),
            ("Reviewed-head: abc123", "reviewed-head-invalid"),
            (f"Reviewed-head: {_sha('b')}\nReviewed-head: {_sha('1')}", "reviewed-head-invalid"),
            (f"Reviewed-head: {_sha('B')}", "reviewed-head-invalid"),
        ],
    )
    def test_a_missing_or_invalid_line_blocks(self, monkeypatch, body, code):
        repo = _StackRepo()
        repo.layer(23)["body"] = body
        result = _stack_run(monkeypatch, repo, 24)
        assert result.exit_code == BLOCKED and code in _codes(_member(result, 23).result)

    def test_parse_reviewed_head(self):
        from pr_merge_readiness import parse_reviewed_head

        assert parse_reviewed_head(f"x\r\n  Reviewed-head: {_sha('a')}  \r\n") == (_sha("a"), None)
        assert parse_reviewed_head(None) == (None, "missing")

    def test_the_reviewed_sha_is_printed(self, monkeypatch):
        result = _stack_run(monkeypatch, _StackRepo(), 24)
        assert f"Reviewed-head {_sha('a')}" in result.render()


class TestOwnerDecisionsOnEveryPr:
    """Decisions 1 and 2 apply outside a stack too."""

    def test_a_non_default_base_blocks(self):
        result = _eval(pr={"mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE", "baseRefName": "feat/x"})
        assert result.exit_code == BLOCKED and "base-not-default" in _codes(result)

    def test_an_unreadable_default_branch_withholds_ready(self):
        result = _eval(default_branch=None)
        assert result.exit_code == UNSETTLED and "default-branch-unverified" in _codes(result)

    def test_an_unsigned_commit_blocks(self):
        commits = [*_SIGNED, {"sha": _sha("d"), "verified": False, "parents": [], "committer_email": ""}]
        result = _eval(commits=commits)
        assert result.exit_code == BLOCKED and "unsigned-commit" in _codes(result)
        assert _sha("d")[:12] in result.render()

    def test_unread_commits_are_unverified(self):
        from pr_merge_readiness import evaluate as ev

        result = ev(
            pr={"mergeStateStatus": "CLEAN", "mergeable": "MERGEABLE", "baseRefName": "main"},
            checks=list(_REQUIRED),
            alerts=[],
            ruleset_rules=[],
            suite_app_id=_ACTIONS,
            default_branch="main",
            commits=None,
        )
        assert result.exit_code == UNSETTLED and "commits-unverified" in _codes(result)

    def test_evaluate_without_the_new_surfaces_is_a_type_error(self):
        with pytest.raises(TypeError):
            evaluate(pr={}, checks=[], alerts=[], ruleset_rules=[], suite_app_id=_ACTIONS)

    def test_commits_at_the_api_cap_are_unverified(self, monkeypatch):
        import pr_merge_readiness as mod

        page = [_gh_commit(f"{i:040x}", ["p"]) for i in range(250)]
        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: [page])
        commits, err = mod._pr_commits("o/r", 7)
        assert commits is None and "cap" in err

    def test_commits_are_read_from_every_page(self, monkeypatch):
        import pr_merge_readiness as mod

        pages = [[_gh_commit(_sha("1"), ["p"])], [_gh_commit(_sha("2"), ["p"], verified=False)]]
        monkeypatch.setattr(mod, "_gh_json", lambda *a, **k: pages)
        commits, err = mod._pr_commits("o/r", 7)
        assert err is None and [c["verified"] for c in commits] == [True, False]

    def test_an_unsigned_commit_blocks_through_fetch(self, monkeypatch):
        import pr_merge_readiness as mod

        fake = _fake_gh(heads=["aaa", "aaa"])

        def unsigned(args, **k):
            if args[1:2] == ["repos/o/r/pulls/7/commits"]:
                return [[_gh_commit("aaa", ["p"], verified=False)]]
            return fake(args, **k)

        monkeypatch.setattr(mod, "_gh_json", unsigned)
        assert mod.main(["7"]) == BLOCKED

    def test_a_non_default_base_blocks_through_fetch(self, monkeypatch):
        """#2011's shape: an unlinked chain PR based on another feature branch."""
        import pr_merge_readiness as mod

        fake = _fake_gh(heads=["aaa", "aaa"])

        def feature_base(args, **k):
            if args[:2] == ["api", "repos/o/r"]:
                return {"default_branch": "trunk"}
            return fake(args, **k)

        monkeypatch.setattr(mod, "_gh_json", feature_base)
        result = mod.verdict(mod._fetch(7, None))
        assert result.exit_code == BLOCKED and "base-not-default" in _codes(result)


class TestStackWait:
    """--wait over a stack: fail fast on any member, absence grace per member head."""

    def test_a_failed_member_ends_the_wait_while_another_still_runs(self, monkeypatch):
        import pr_merge_readiness as mod

        repo = _StackRepo()
        repo.layer(22)["checks"][1]["conclusion"] = "failure"
        repo.layer(24)["checks"][1].update(status="in_progress", conclusion=None)
        monkeypatch.setattr(mod, "_gh_json", repo)
        sleeps = []
        surfaces, result = mod._wait_for_verdict(
            24, None, timeout_s=1000, interval_s=10, clock=lambda: 0.0, sleep=sleeps.append
        )
        assert result.exit_code == BLOCKED and sleeps == []

    def test_absence_grace_is_tracked_per_member_head(self, monkeypatch):
        import pr_merge_readiness as mod

        repo = _StackRepo()
        repo.layer(22)["checks"] = [c for c in repo.layer(22)["checks"] if c["name"] != "lint"]
        monkeypatch.setattr(mod, "_gh_json", repo)
        now = [0.0]

        def sleep(s):
            now[0] += s
            if now[0] == 20.0:  # a push to #23 mid-wait whose checks have not appeared yet
                repo.layer(23)["head"] = _sha("d")
                repo.layer(23)["body"] = f"Reviewed-head: {_sha('d')}"
                repo.layer(23)["checks"] = [c for c in _REQUIRED if c["name"] != "lint"]

        surfaces, result = mod._wait_for_verdict(
            24, None, timeout_s=1000, interval_s=10, absent_grace_s=25, clock=lambda: now[0], sleep=sleep
        )
        # #22's absence alone would be final at t=30; #23's new head restarts only its own window.
        assert result.exit_code == BLOCKED and now[0] >= 45.0
        assert {m.number for m in result.members if m.result and "required-check-absent" in _codes(m.result)} == {
            22,
            23,
        }


class _TinyRepo:
    """A throwaway git repo built from trees and commit-tree alone (never signed, never a checkout)."""

    def __init__(self, root):
        import subprocess

        self.root, self._sp = root, subprocess
        self.git("init", "-q")

    def git(self, *args, stdin=None):
        cmd = ["git", "-c", "commit.gpgsign=false", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
        return self._sp.run(cmd, cwd=self.root, input=stdin, check=True, capture_output=True, text=True).stdout.strip()

    def tree(self, files):
        lines = [
            f"100644 blob {self.git('hash-object', '-w', '--stdin', stdin=body)}\t{name}"
            for name, body in files.items()
        ]
        return self.git("mktree", stdin="\n".join(lines) + "\n")

    def commit(self, tree, *parents):
        args = [arg for p in parents for arg in ("-p", p)]
        return self.git("commit-tree", tree, *args, "-m", "c")

    def clean_merge(self, a, b):
        return self.commit(self.git("merge-tree", "--write-tree", a, b).splitlines()[0], a, b)


class TestReviewedHeadLocalGit:
    """Owner decision 3 as walked by local git (review fold A): no compare cap, tree equality."""

    @pytest.fixture
    def repo(self, tmp_path):
        r = _TinyRepo(tmp_path)
        r.base = r.commit(r.tree({"f": "base\n"}))
        r.reviewed = r.commit(r.tree({"f": "base\n", "h": "layer\n"}), r.base)
        r.main = r.commit(r.tree({"f": "main\n"}), r.base)
        return r

    @staticmethod
    def _judge(repo, head, *, reviewed=None, lower=None, tip=None, signed=True, known=True):
        from pr_merge_readiness import _LocalGit, reviewed_head_findings

        def lookup(sha):
            return {"commit": {"verification": {"verified": signed}}} if known else None

        sha, findings = reviewed_head_findings(
            f"Reviewed-head: {reviewed or repo.reviewed}",
            head,
            tip=tip or repo.main,
            lower_head=lower,
            git=_LocalGit(repo.root),
            lookup=lookup,
            slug="o/r",
        )
        return {f.code for f in findings if f.severity != "INFO"}, findings

    def test_a_clean_signed_merge_from_main_passes_and_is_printed(self, repo):
        head = repo.clean_merge(repo.reviewed, repo.main)
        problems, findings = self._judge(repo, head)
        assert problems == set()
        assert any(f.code == "carry-up-accepted" and head in f.detail for f in findings)

    def test_a_clean_owner_signed_carry_up_from_the_member_below_passes(self, repo):
        lower = repo.commit(repo.tree({"f": "base\n", "l": "lower\n"}), repo.base)
        head = repo.clean_merge(repo.reviewed, lower)
        assert self._judge(repo, head, lower=lower)[0] == set()

    def test_a_web_editor_conflict_resolution_blocks(self, repo):
        """Verified, two parents, made by GitHub: but the merge conflicts, so the content is hand-written."""
        reviewed = repo.commit(repo.tree({"f": "branch\n"}), repo.base)
        head = repo.commit(repo.tree({"f": "resolved by hand\n"}), reviewed, repo.main)
        assert self._judge(repo, head, reviewed=reviewed)[0] == {"reviewed-head-moved"}

    def test_a_merge_whose_tree_differs_from_the_clean_merge_blocks(self, repo):
        clean = repo.git("merge-tree", "--write-tree", repo.reviewed, repo.main).splitlines()[0]
        extra = repo.tree({"f": "main\n", "h": "layer\n", "sneaked": "in\n"})
        assert extra != clean
        head = repo.commit(extra, repo.reviewed, repo.main)
        assert self._judge(repo, head)[0] == {"reviewed-head-moved"}

    def test_a_non_merge_commit_after_the_reviewed_head_blocks(self, repo):
        head = repo.commit(repo.tree({"f": "edited\n"}), repo.reviewed)
        assert self._judge(repo, head)[0] == {"reviewed-head-moved"}

    def test_an_unsigned_clean_merge_blocks(self, repo):
        head = repo.clean_merge(repo.reviewed, repo.main)
        assert self._judge(repo, head, signed=False)[0] == {"reviewed-head-moved"}

    def test_a_merge_of_an_unrelated_branch_blocks(self, repo):
        other = repo.commit(repo.tree({"f": "base\n", "x": "x\n"}), repo.base)
        head = repo.clean_merge(repo.reviewed, other)
        assert self._judge(repo, head)[0] == {"reviewed-head-moved"}

    def test_a_reviewed_head_off_the_first_parent_path_blocks(self, repo):
        head = repo.clean_merge(repo.main, repo.reviewed)  # the reviewed head came in as the OTHER parent
        assert self._judge(repo, head)[0] == {"reviewed-head-moved"}

    def test_a_valid_looking_merge_that_skips_the_reviewed_head_blocks(self, repo):
        """Every commit on the path is a clean signed merge, but the path bottoms out below the
        reviewed head (it came in as a merge's other parent): only the path check catches this."""
        head = repo.clean_merge(repo.base, repo.reviewed)
        assert self._judge(repo, head, lower=repo.reviewed)[0] == {"reviewed-head-moved"}

    def _conflicting_pair(self, repo, files):
        base = repo.commit(repo.tree({**files, "f": "base\n"}))
        reviewed = repo.commit(repo.tree({**files, "f": "branch\n"}), base)
        main = repo.commit(repo.tree({**files, "f": "main\n"}), base)
        return reviewed, main

    def _outer_merge(self, repo, a, b):
        """The merge the running checkout would compute (what an attacker would commit)."""
        import subprocess

        out = subprocess.run(
            ["git", "merge-tree", "--write-tree", "--no-messages", a, b],
            cwd=repo.root,
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, "the outer repo's attributes/driver must make this merge clean"
        return repo.commit(out.stdout.splitlines()[0], a, b)

    @pytest.fixture(params=["attr-source", "bare-repo-alone"])
    def isolation(self, request, monkeypatch):
        """Each isolation layer on its own: with git < 2.40 no `--attr-source` is passed, so the
        bare repo and the stripped env alone must keep the outer repo's attributes out."""
        import pr_merge_readiness as mod

        if request.param == "bare-repo-alone":
            monkeypatch.setattr(mod._LocalGit, "_git_version", lambda self: (2, 39))
        return request.param

    def test_a_core_attributes_file_does_not_turn_a_conflict_clean(self, repo, isolation, tmp_path_factory):
        reviewed, main = self._conflicting_pair(repo, {})
        attributes = tmp_path_factory.mktemp("global-attrs") / "attributes"
        attributes.write_text("* merge=union\n")
        repo.git("config", "core.attributesFile", str(attributes))
        head = self._outer_merge(repo, reviewed, main)
        assert self._judge(repo, head, reviewed=reviewed, tip=main)[0] == {"reviewed-head-moved"}

    def test_a_union_attribute_does_not_turn_a_conflict_clean(self, repo, isolation):
        """`* merge=union` in the committed tree and in the running checkout: the outer repo merges
        clean, so the check must not run there."""
        reviewed, main = self._conflicting_pair(repo, {".gitattributes": "* merge=union\n"})
        (repo.root / ".gitattributes").write_text("* merge=union\n")
        head = self._outer_merge(repo, reviewed, main)
        assert self._judge(repo, head, reviewed=reviewed, tip=main)[0] == {"reviewed-head-moved"}

    def test_a_config_merge_driver_does_not_inject_content(self, repo, isolation):
        reviewed, main = self._conflicting_pair(repo, {})
        repo.git("config", "merge.evil.driver", "printf 'injected\\n' > %A")
        (repo.root / ".git" / "info").mkdir(exist_ok=True)
        (repo.root / ".git" / "info" / "attributes").write_text("* merge=evil\n")
        head = self._outer_merge(repo, reviewed, main)
        assert self._judge(repo, head, reviewed=reviewed, tip=main)[0] == {"reviewed-head-moved"}

    def test_a_reviewed_head_more_than_250_commits_behind_main_resolves(self, repo):
        tip, tree = repo.main, repo.tree({"f": "main\n"})
        for _ in range(260):
            tip = repo.commit(tree, tip)
        head = repo.clean_merge(repo.reviewed, tip)
        assert self._judge(repo, head, tip=tip)[0] == set()

    def test_a_nonexistent_reviewed_sha_is_invalid_not_unsettled(self, repo):
        head = repo.clean_merge(repo.reviewed, repo.main)
        assert self._judge(repo, head, reviewed=_sha("1"), known=False)[0] == {"reviewed-head-invalid"}

    def test_a_reviewed_sha_outside_the_head_history_is_not_an_ancestor(self, repo):
        head = repo.clean_merge(repo.reviewed, repo.main)
        assert self._judge(repo, head, reviewed=_sha("1"), known=True)[0] == {"reviewed-head-not-ancestor"}
        assert self._judge(repo, repo.reviewed, reviewed=repo.main)[0] == {"reviewed-head-not-ancestor"}

    def test_a_git_failure_is_unsettled(self, repo, tmp_path_factory):
        from pr_merge_readiness import _LocalGit, reviewed_head_findings

        head = repo.clean_merge(repo.reviewed, repo.main)
        not_a_repo = tmp_path_factory.mktemp("not-a-repo")  # outside the tiny repo, so git finds none
        _, findings = reviewed_head_findings(
            f"Reviewed-head: {repo.reviewed}",
            head,
            tip=repo.main,
            lower_head=None,
            git=_LocalGit(not_a_repo),
            lookup=lambda sha: pytest.fail("no lookup after a git failure"),
            slug="o/r",
        )
        assert {f.code for f in findings if f.severity == "UNSETTLED"} == {"reviewed-head-unverified"}

    def test_a_stack_with_a_clean_carry_up_is_ready_end_to_end(self, monkeypatch, repo):
        import pr_merge_readiness as mod

        lower = repo.commit(repo.tree({"f": "base\n", "l": "lower\n"}), repo.base)
        head = repo.clean_merge(repo.reviewed, repo.main)
        stack = _StackRepo(
            [
                {"number": 22, "ref": "t6a", "head": lower},
                {"number": 23, "ref": "t6b", "head": head, "body": f"Reviewed-head: {repo.reviewed}"},
            ]
        )
        stack.tip = repo.main
        monkeypatch.setattr(mod, "_local_git", lambda: mod._LocalGit(repo.root))
        result = _stack_run(monkeypatch, stack, 23)
        assert result.exit_code == READY, result.render()
        assert "carry-up-accepted" in _codes(_member(result, 23).result)
        stack.unsigned = {head}
        assert _stack_run(monkeypatch, stack, 23).exit_code == BLOCKED
