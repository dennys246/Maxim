#!/usr/bin/env python3
"""Answer "why is this PR not mergeable?" in one command — every gating surface at once.

CLAUDE.md's green-PR invariant says a PR page showing all-green may be lying: a check
that never ran is indistinguishable from one that passed, and a merge can be BLOCKED by
surfaces `gh pr checks` does not render at all. That invariant carried "the mechanically
checkable form is tracked follow-up work" from the day it was written. This is that form.

It exists because the process rule alone failed (2026-09-06, PR #654). The gating surface
was found correctly; the mistake came next — reaching for a remembered remedy before
reading the instrument. A CodeQL check read ``neutral — "1 configuration not found"``,
which matches the documented "default setup needs a PUSH" variant, so a push was made
**while `Analyze (python)` was still `in_progress`**. Two cycles were wasted before the
check's own summary — *"2 new alerts including 2 high severity security vulnerabilities"*,
one API call away the whole time — revealed a code-scanning ALERT.

Two design rules follow, and the first review of this script found the tool violating
both, so they are stated as rules rather than intentions:

1. **Never assert a NEGATIVE over an unsettled snapshot.** "Required check absent" is a
   claim about something not existing; it is only sound once nothing is in flight.
   Right after a push, checks legitimately do not exist yet. A settled *failure* of
   a check's latest run is a positive fact and does outrank in-flight; an absence does not.
   (A run superseded by a newer run of the same check is not judged at all, #1442.)
2. **Report what each surface SAYS, never a remembered cause.** No list of known causes
   is encoded here — the list is always missing the next variant. A surface that could
   not be read is reported as UNVERIFIED, never as "nothing found".

Usage:
    python scripts/pr_merge_readiness.py 654
    python scripts/pr_merge_readiness.py 654 --repo owner/name
    python scripts/pr_merge_readiness.py 654 --wait [--timeout 60] [--interval 90]

``--wait`` re-reads every surface until nothing is in flight, then prints the final verdict
once. It waits through a DRAFT state (under M64 a PR is a draft while CI runs, and DRAFT
alone would end a wait on the exit code at once), returns early on a settled failure (a fix
is owed now, whatever else still runs), retries a transient read error up to three times in a
row, and on timeout exits 2 (unsettled), never 0.

**The suite of record (M64, owner decisions 2026-10-16 and 2026-11-25).** CI's latest
`unit-tests` run on the PR's head SHA is the final full test suite; no local full suite is
owed before a merge. So READY also asserts: a `unit-tests` check run posted by the app
pinned in `scripts/repo_settings_expected.json` exists on the head, its newest run (by
check-run id, which GitHub assigns in creation order) settled as exactly `success`, and the
head did not move while the checks were read. A floors-only push that re-used an earlier
measurement (#1640) is named as such. Approach note and its design review:
docs/plans/ci_suite_of_record_m64_approach.md.

**Owner decisions 2026-12-19** (docs/plans/stacked_prs_readiness_approach.md). Every PR must
merge into the default branch and carry only signed commits. A PR in a LINKED STACK is judged
as the whole stack it merges with: every open member bottom-up on its own head, with the rules,
required contexts and pin of the stack's base, compare-API ancestry against the base's tip, and
each member's `Reviewed-head: <sha>` body line; READY only on the top PR with every member READY.

Exit codes: 0 ready · 1 blocked (reasons printed) · 2 unsettled/unverified (no verdict —
re-run when it settles) · 3 tool error.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: _child_env (#1593)
from _child_env import child_env  # noqa: E402

# Fallback only — the exact required contexts (rulesets + classic branch protection) are
# preferred when readable. CodeQL is included per bugs ledger D63, whose durable fix names it
# explicitly.
REQUIRED_CHECK_PATTERNS: tuple[str, ...] = ("unit-tests", "lint", "release build", "codeql")
# Checked even when exact contexts are known: D63 requires CodeQL, and GitHub gates it through
# a ruleset `code_scanning` rule, never as a required status-check context.
ALWAYS_REQUIRED_PATTERNS: tuple[str, ...] = ("codeql",)

# M64: the check whose green run on the head SHA is the final full suite, the settings file
# that pins which app may post it, and the step a floors-only re-use (#1640) skips.
SUITE_OF_RECORD = "unit-tests"
_EXPECTED_SETTINGS = Path(__file__).resolve().parent / "repo_settings_expected.json"
_EXPECTED_SETTINGS_REPO_PATH = "scripts/repo_settings_expected.json"
_FAST_SUITE_STEP = "Run required fast suite"

_UNSETTLED = frozenset({"queued", "in_progress", "pending", "waiting", "requested"})
_BAD_CONCLUSIONS = frozenset({"failure", "timed_out", "cancelled", "action_required", "stale", "startup_failure"})
# Merge states that are NOT ready. CLEAN/HAS_HOOKS/UNKNOWN are the mergeable-ish ones;
# everything else here is a distinct, actionable reason the PR cannot merge today.
_BAD_MERGE_STATES: dict[str, str] = {
    "DIRTY": "the branch has merge conflicts — resolve and push (a CONFLICTING PR also suppresses the whole "
    "pull_request-triggered workflow, so its green rows may be stale)",
    "DRAFT": "the PR is a draft — mark it ready for review",
    "BEHIND": "the branch is behind its base and the base requires up-to-date branches — update it",
    "BLOCKED": "a required review, gate, or ruleset is unsatisfied",
    "UNSTABLE": "a non-required check is failing",
}

READY, BLOCKED, UNSETTLED, TOOL_ERROR = 0, 1, 2, 3


@dataclass(frozen=True)
class Finding:
    """One reason the PR is not ready, or one thing worth knowing."""

    severity: str  # "BLOCKING" | "UNSETTLED" | "INFO"
    code: str
    detail: str


_SEVERITY_ORDER = {"BLOCKING": 0, "UNSETTLED": 1, "INFO": 2}
_VERDICT_NAMES = {0: "READY", 1: "BLOCKED", 2: "UNSETTLED", 3: "TOOL ERROR"}


def _finding_lines(findings: list[Finding] | tuple[Finding, ...], indent: str = "") -> list[str]:
    ordered = sorted(findings, key=lambda f: (_SEVERITY_ORDER.get(f.severity, 9), f.code))
    return [f"{indent}[{f.severity}] {f.code}: {f.detail}" for f in ordered]


def exit_code_for(findings: list[Finding] | tuple[Finding, ...]) -> int:
    """The single-PR precedence over findings: blocked, then unsettled, else ready.

    Never the numeric max (UNSETTLED=2 > BLOCKED=1). A tool error never reaches here: it is a
    raised read error, which `main` turns into exit 3 before any verdict exists.
    """
    severities = {f.severity for f in findings}
    if "BLOCKING" in severities:
        return BLOCKED
    if "UNSETTLED" in severities:
        return UNSETTLED
    return READY


@dataclass(frozen=True)
class MemberVerdict:
    """One PR of a linked stack, as the stack verdict prints it (bottom-up)."""

    number: int
    head_sha: str
    reviewed_sha: str | None
    draft: bool
    state: str  # "open", "closed" or "merged"
    result: Readiness | None  # None for a closed or merged member: the stack-level findings judge it


@dataclass(frozen=True)
class Readiness:
    exit_code: int
    findings: list[Finding] = field(default_factory=list)
    # A linked stack (owner decision 2026-12-19, rule 5): the members bottom-up, the findings about
    # the stack as a whole, and the merge line. `findings` then holds every finding, members' prefixed.
    stack_number: int | None = None
    members: tuple[MemberVerdict, ...] = ()
    stack_findings: tuple[Finding, ...] = ()
    merge_line: str = ""

    def render(self) -> str:
        if self.stack_number is not None:
            return self._render_stack()
        ready = "READY: no gating surface reports a problem."
        if not self.findings:
            return ready
        lines = _finding_lines(self.findings)
        # A READY verdict always carries the suite-of-record INFO row (M64), so say READY first.
        closed = any(f.code == "already-closed" for f in self.findings)
        return "\n".join([ready, *lines] if self.exit_code == READY and not closed else lines)

    def _render_stack(self) -> str:
        lines = [
            "READY: every PR in the stack is ready." if self.exit_code == READY else "NOT READY: see below.",
            f"Stack #{self.stack_number}, bottom-up (merging the top PR merges every open PR listed):",
        ]
        for m in self.members:
            verdict = _VERDICT_NAMES[m.result.exit_code] if m.result else m.state.upper()
            draft = " [DRAFT]" if m.draft else ""
            lines.append(
                f"  #{m.number}{draft} head {m.head_sha or '?'} reviewed {m.reviewed_sha or '(none)'}: {verdict}"
            )
            if m.result:
                lines.extend(_finding_lines(m.result.findings, indent="      "))
        if self.stack_findings:
            lines.append("Stack-level:")
            lines.extend(_finding_lines(self.stack_findings, indent="  "))
        if self.merge_line:
            lines.append(self.merge_line)
        return "\n".join(lines)


def _latest_run_per_check(checks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep only the newest run of each check, as GitHub's merge gate does (#1442).

    Returns the survivors (input order kept) and how many superseded runs were dropped.

    A head commit can carry several runs of one check: editing a PR's description starts a
    second workflow run and the `concurrency` block cancels the first. The cancelled run is
    superseded, not failed. The check-runs API's default ``filter=latest`` does NOT collapse
    these: it collapses re-runs inside one check suite, and each workflow run is its own suite.

    A check is its name plus the app that posted it (a ruleset context can pin the app), so a
    same-named check from another app is judged on its own, never hidden. "Newest" orders on
    `started_at`, then `id`. An unsettled run with no `started_at` yet counts as the newest, so
    a verdict waits on a pending re-run rather than repeating the old run's result; a SETTLED
    run with no `started_at` (cancelled before it began) counts as the oldest.
    """

    def _age(c: dict[str, Any]) -> tuple[int, str, int]:
        started = c.get("started_at")
        pending = not started and str(c.get("status", "")).lower() in _UNSETTLED
        run_id = c.get("id")
        return (1 if pending else 0, str(started or ""), run_id if isinstance(run_id, int) else 0)

    newest: dict[tuple[str, Any], dict[str, Any]] = {}
    for c in checks:
        key = (str(c.get("name", "")), c.get("app_id"))
        if key not in newest or _age(c) >= _age(newest[key]):
            newest[key] = c
    kept = {id(c) for c in newest.values()}
    return [c for c in checks if id(c) in kept], len(checks) - len(kept)


def _required_missing(
    checks: list[dict[str, Any]],
    required_contexts: tuple[str, ...] | None,
    required_patterns: tuple[str, ...],
) -> list[str]:
    """Names/patterns with no corresponding check run: exact contexts, then substring patterns.

    Both apply as given; which patterns still apply once exact contexts are known is decided
    where the surfaces are read (``required_check_sources``).
    """
    present = {str(c.get("name", "")) for c in checks}
    missing = [ctx for ctx in required_contexts or () if ctx not in present]
    joined = " | ".join(name.lower() for name in present)
    return missing + [p for p in required_patterns if p.lower() not in joined]


def suite_app_id_from_settings(data: Any) -> int | None:
    """The app id an expected-settings payload pins for the `unit-tests` context, or None.

    The expected-settings file, not live protection: reading protection needs admin scope, and
    the nightly `scripts/check_repo_settings.py` fails when the two drift. Any other shape is
    None (unpinned, so the verdict is withheld), never a crash.
    """
    if not isinstance(data, dict):
        return None
    protection = data.get("protection")
    status = protection.get("required_status_checks") if isinstance(protection, dict) else None
    checks = status.get("checks") if isinstance(status, dict) else None
    for chk in checks if isinstance(checks, list) else []:
        if isinstance(chk, dict) and chk.get("context") == SUITE_OF_RECORD and isinstance(chk.get("app_id"), int):
            return int(chk["app_id"])
    return None


def pinned_suite_app_id(path: Path = _EXPECTED_SETTINGS) -> int | None:
    """The pin in a local copy of the expected settings (tests, offline use); None if unreadable."""
    try:
        return suite_app_id_from_settings(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return None


def _base_suite_app_id(slug: str, base: str) -> tuple[int | None, str | None]:
    """The pin as the PR's BASE branch has it, read through the API (review round, 2026-11-25).

    Never the running checkout's copy: run from the PR's own worktree, a PR that edits the file
    would supply its own pin, and a stale checkout reads a stale one.
    """
    if not base:
        return None, "the PR names no base branch, so the suite-of-record app pin was not read"
    try:
        data = _gh_json(
            [
                "api",
                "-H",
                "Accept: application/vnd.github.raw+json",
                f"repos/{slug}/contents/{_EXPECTED_SETTINGS_REPO_PATH}?ref={urllib.parse.quote(base, safe='/')}",
            ]
        )
    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return None, f"could not read {_EXPECTED_SETTINGS_REPO_PATH} on {base} ({exc})"
    return suite_app_id_from_settings(data), None


def suite_of_record_run(checks: list[dict[str, Any]], app_id: int | None) -> dict[str, Any] | None:
    """The newest `unit-tests` run from the pinned app, by check-run id.

    Ids, not `started_at`: a run cancelled before it began has no start time but is still the
    newest run GitHub's gate judges (design review finding 6), and a re-run gets a new id.
    """
    if app_id is None:
        return None
    runs = [c for c in checks if c.get("name") == SUITE_OF_RECORD and c.get("app_id") == app_id]
    if not runs:
        return None
    return max(runs, key=lambda c: c.get("id") if isinstance(c.get("id"), int) else 0)


def _suite_of_record_findings(
    raw_checks: list[dict[str, Any]],
    *,
    app_id: int | None,
    head_sha: str,
    reuse: str,
    anything_unsettled: bool,
) -> list[Finding]:
    """M64: CI's `unit-tests` run on the head is the final full suite, so READY must prove it ran green."""
    if app_id is None:
        return [
            Finding(
                "UNSETTLED",
                "suite-of-record-unpinned",
                "cannot pin which app posts the suite of record: scripts/repo_settings_expected.json is "
                "unreadable or has no unit-tests entry — the final full suite was NOT checked",
            )
        ]
    run = suite_of_record_run(raw_checks, app_id)
    if run is None:
        if anything_unsettled:
            return [
                Finding(
                    "UNSETTLED",
                    "suite-of-record-not-yet-present",
                    f"no {SUITE_OF_RECORD} run from app {app_id} on this head yet, and checks are still in flight",
                )
            ]
        return [
            Finding(
                "BLOCKING",
                "suite-of-record-absent",
                f"no {SUITE_OF_RECORD} run from app {app_id} ran on this head — the final full suite never ran "
                "(a same-named check from another app does not count)",
            )
        ]
    status = str(run.get("status", "")).lower()
    if status in _UNSETTLED:
        return [Finding("UNSETTLED", "suite-of-record-running", f"{SUITE_OF_RECORD} run {run.get('id')} is {status}")]
    conclusion = str(run.get("conclusion") or "").lower()
    if conclusion != "success":
        return [
            Finding(
                "BLOCKING",
                "suite-of-record-not-green",
                f"the newest {SUITE_OF_RECORD} run ({run.get('id')}) ended {conclusion or 'without a conclusion'}; "
                "only `success` counts as the final full suite",
            )
        ]
    findings = [
        Finding(
            "INFO",
            "suite-of-record",
            f"{SUITE_OF_RECORD} run {run.get('id')} passed on head {head_sha[:12] or '(unknown)'} — "
            "this is the final full suite (M64)",
        )
    ]
    if reuse == "reused":
        findings.append(
            Finding(
                "INFO",
                "suite-of-record-reused",
                "this run re-used an earlier run's measurement (a floors-only push, #1640): its tests ran on a "
                "commit that differs from this head only in scripts/coverage_floors.json",
            )
        )
    elif reuse.startswith("unknown"):
        findings.append(Finding("INFO", "suite-of-record-reuse-unknown", f"could not tell whether it re-used: {reuse}"))
    return findings


# ── owner decisions 1-3 (2026-12-19): base branch, signatures, reviewed head ────────────────

_PR_COMMITS_CAP = 250  # pulls/N/commits lists at most this many commits, whatever the paging
_REVIEWED_HEAD_PREFIX = "Reviewed-head:"
_SHA40 = re.compile(r"[0-9a-f]{40}")
_READ_ERRORS = (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError)


def _base_findings(pr: dict[str, Any], default_branch: str | None) -> list[Finding]:
    """Decision 1: a PR merges into the default branch, or it is retargeted first.

    A PR on a feature branch (an unlinked chain, rule 0) is retargeted before it merges, so a
    verdict read from that branch's rules and pin file is never a verdict for the merge.
    """
    base = str(pr.get("baseRefName") or "")
    if default_branch is None:
        return [
            Finding(
                "UNSETTLED",
                "default-branch-unverified",
                "could not read the repo's default branch, so whether this PR merges into it was NOT checked",
            )
        ]
    if base == default_branch:
        return []
    if not base:
        return [Finding("UNSETTLED", "base-unverified", "the PR names no base branch, so its target was NOT checked")]
    return [
        Finding(
            "BLOCKING",
            "base-not-default",
            f"this PR merges into `{base}`, not `{default_branch}`: retarget it to `{default_branch}` once the "
            f"PR below has merged (or now, if it is not part of a chain); a verdict read against a feature "
            f"branch's rules and pin file is never a verdict for {default_branch}",
        )
    ]


def _signature_findings(commits: list[dict[str, Any]] | None) -> list[Finding]:
    """Decision 2: every commit in the PR carries a verified signature (GitHub-made merges verify)."""
    if commits is None:
        return [
            Finding(
                "UNSETTLED",
                "commits-unverified",
                "the PR's commits could not be read in full, so their signatures were NOT checked",
            )
        ]
    unsigned = [str(c.get("sha") or "?")[:12] for c in commits if c.get("verified") is not True]
    if not unsigned:
        return []
    shown = ", ".join(unsigned[:5]) + (f" and {len(unsigned) - 5} more" if len(unsigned) > 5 else "")
    return [
        Finding(
            "BLOCKING",
            "unsigned-commit",
            f"{len(unsigned)} commit(s) without a verified signature: {shown} — re-sign them (signed commits "
            "are this repo's rule; GitHub's own gate on main does not enforce it)",
        )
    ]


def _commit_facts(raw: Any) -> dict[str, Any]:
    """The fields judged of one commit object (pulls/N/commits or compare's `commits`)."""
    c = raw if isinstance(raw, dict) else {}
    commit = c.get("commit") if isinstance(c.get("commit"), dict) else {}
    verification = commit.get("verification") if isinstance(commit.get("verification"), dict) else {}
    parents = c.get("parents") if isinstance(c.get("parents"), list) else []
    return {
        "sha": str(c.get("sha") or ""),
        "verified": verification.get("verified") is True,
        "parents": [str(p.get("sha") or "") for p in parents if isinstance(p, dict)],
    }


def parse_reviewed_head(body: str | None) -> tuple[str | None, str | None]:
    """The PR body's single `Reviewed-head: <40-hex sha>` line: (sha, None), or (None, why not).

    Exactly one such line, holding a full lowercase SHA; a second line or a short SHA is invalid
    rather than guessed at.
    """
    lines = [ln.strip() for ln in str(body or "").splitlines() if ln.strip().startswith(_REVIEWED_HEAD_PREFIX)]
    if not lines:
        return None, "missing"
    if len(lines) > 1:
        return None, f"{len(lines)} Reviewed-head lines; exactly one is allowed"
    value = lines[0][len(_REVIEWED_HEAD_PREFIX) :].strip()
    if not _SHA40.fullmatch(value):
        return None, f"{value[:60]!r} is not a full 40-hex commit SHA"
    return value, None


def _compare_state(compare: Any, base: str | None, head: str | None) -> tuple[str, str]:
    """'ok' (base is an ancestor of head), 'behind' (head lacks commits of base) or 'unknown'.

    Judged on `behind_by`, which GitHub reports reliably (stacked_prs_adoption.md §2): a branch
    behind its target reads `diverged` whenever it also has commits of its own.
    """
    if not base or not head:
        return "unknown", "a SHA to compare is missing"
    try:
        data = compare(base, head)
    except _READ_ERRORS as exc:
        return "unknown", f"compare failed ({exc})"
    status = data.get("status") if isinstance(data, dict) else None
    behind = data.get("behind_by") if isinstance(data, dict) else None
    facts = f"status={status!r}, behind_by={behind!r}"
    if not isinstance(behind, int) or isinstance(behind, bool):
        return "unknown", facts
    if status in ("ahead", "identical") and behind == 0:
        return "ok", facts
    if status in ("behind", "diverged") and behind > 0:
        return "behind", facts
    return "unknown", facts


def ancestry_findings(
    heads: list[tuple[int, str]], *, tip: str | None, tip_error: str | None, base_ref: str, compare: Any
) -> list[Finding]:
    """The base's tip is in every open member's head, and each lower head is in the one above it."""
    if tip is None:
        return [
            Finding(
                "UNSETTLED",
                "stack-ancestry-unverified",
                f"could not read {base_ref}'s tip ({tip_error}), so no layer's ancestry was checked",
            )
        ]
    findings: list[Finding] = []
    behind_from: int | None = None
    for i, (number, head) in enumerate(heads):
        state, facts = _compare_state(compare, tip, head)
        if state == "behind" and behind_from is None:
            behind_from = i
        elif state == "unknown":
            findings.append(
                Finding("UNSETTLED", "stack-ancestry-unverified", f"{base_ref} {tip[:12]} vs #{number}: {facts}")
            )
        if not i:
            continue
        lower, lower_head = heads[i - 1]
        state, facts = _compare_state(compare, lower_head, head)
        if state == "behind":
            findings.append(
                Finding(
                    "BLOCKING",
                    "stack-not-carried-up",
                    f"#{lower}'s head {lower_head[:12]} is not in #{number}'s head {head[:12]} ({facts}): carry it "
                    f"up with the GraphQL merge-update on #{number} and every PR above it, bottom first (rule 4), "
                    "then CI runs again on each new head",
                )
            )
        elif state == "unknown":
            findings.append(Finding("UNSETTLED", "stack-ancestry-unverified", f"#{lower} vs #{number}: {facts}"))
    if behind_from is not None:
        layers = ", then ".join(f"#{n}" for n, _ in heads[behind_from:])
        findings.append(
            Finding(
                "BLOCKING",
                "stack-behind",
                f"#{heads[behind_from][0]} does not contain {base_ref}'s tip {tip[:12]}: update each layer from "
                f"the bottom with GraphQL updatePullRequestBranch(updateMethod: MERGE): {layers} "
                "(REST update-branch is refused for a linked stack)",
            )
        )
    return findings


_REPO_ROOT = Path(__file__).resolve().parent.parent
_GIT_ERRORS = (RuntimeError, OSError, subprocess.TimeoutExpired)
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
# Inherited variables that would point git at another repo, index or object store than the clone's.
_INHERITED_GIT_VARS = frozenset(
    {
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_WORK_TREE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    }
)


class _LocalGit:
    """Read-only questions about commits, answered by a local clone with no list cap.

    `ensure` fetches missing commits by SHA from the repo (objects only: no ref is written, and
    `--no-write-fetch-head`), so a reviewed head 700 commits behind main resolves the same as one
    a commit behind. Every git failure raises RuntimeError, which callers report as UNSETTLED.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def run(
        self, *args: str, ok: tuple[int, ...] = (0,), cwd: Path | None = None, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        if env is None:
            env = {k: v for k, v in os.environ.items() if k not in _INHERITED_GIT_VARS}
            env["GIT_TERMINAL_PROMPT"] = "0"  # a credential prompt fails, never hangs
            env["GIT_NO_REPLACE_OBJECTS"] = "1"  # refs/replace never changes what is read
        proc = subprocess.run(
            ["git", *args], cwd=cwd or self.root, capture_output=True, text=True, timeout=300, env=child_env(env)
        )
        if proc.returncode not in ok:
            raise RuntimeError(f"git {' '.join(args[:3])} failed: {proc.stderr.strip() or proc.returncode}")
        return proc

    def has(self, sha: str) -> bool:
        return self.run("cat-file", "-e", f"{sha}^{{commit}}", ok=(0, 1, 128)).returncode == 0

    def ensure(self, slug: str, shas: list[str]) -> None:
        if self.run("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
            raise RuntimeError("the local clone is shallow, so a missing commit proves nothing")
        missing = sorted({s for s in shas if s and not self.has(s)})
        if missing:
            self.run(
                "-c",
                "maintenance.auto=false",
                "-c",
                "gc.auto=0",
                "fetch",
                "-q",
                "--no-tags",
                "--no-write-fetch-head",
                f"https://github.com/{slug}.git",
                *missing,
            )

    def is_ancestor(self, a: str, b: str) -> bool:
        return self.run("merge-base", "--is-ancestor", a, b, ok=(0, 1)).returncode == 0

    def first_parent_path(self, base: str, head: str) -> list[list[str]]:
        """`[sha, parent1, parent2, ...]` for each commit on head's first-parent path down to base."""
        out = self.run("rev-list", "--first-parent", "--parents", f"{base}..{head}").stdout
        return [line.split() for line in out.splitlines() if line.strip()]

    def tree(self, sha: str) -> str:
        return self.run("rev-parse", f"{sha}^{{tree}}").stdout.strip()

    def clean_merge_tree(self, a: str, b: str) -> str | None:
        """The tree of a clean merge of ``a`` and ``b``, or None when the merge conflicts.

        Computed with no attribute file, merge driver or user config: `git merge-tree` in the
        running checkout would read its `.gitattributes`, `.git/info/attributes`,
        `core.attributesFile` and config-defined drivers (a `merge=union` attribute turns a
        conflict clean; a driver writes any content). So it runs in a throwaway bare repo that
        borrows this clone's objects through `objects/info/alternates`, with system and global
        config off, HOME elsewhere, no inherited GIT_* variable, and an empty attribute source.
        """
        common = self.run("rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
        object_format = self.run("rev-parse", "--show-object-format").stdout.strip() or "sha1"
        with tempfile.TemporaryDirectory(prefix="pr-readiness-merge-") as tmp:
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env.update(
                GIT_CONFIG_NOSYSTEM="1",
                GIT_CONFIG_GLOBAL=os.devnull,
                GIT_TERMINAL_PROMPT="0",
                GIT_NO_REPLACE_OBJECTS="1",
                HOME=tmp,
                XDG_CONFIG_HOME=tmp,
            )
            bare = Path(tmp) / "isolated.git"
            self.run("init", "-q", "--bare", f"--object-format={object_format}", str(bare), cwd=Path(tmp), env=env)
            (bare / "objects" / "info" / "alternates").write_text(
                str(Path(common) / "objects") + "\n", encoding="utf-8"
            )
            for leftover in (bare / "info").glob("*"):
                leftover.unlink()
            attr = [f"--attr-source={_EMPTY_TREE}"] if self._git_version() >= (2, 40) else []
            proc = self.run(*attr, "merge-tree", "--write-tree", "--no-messages", a, b, ok=(0, 1), cwd=bare, env=env)
        tree = (proc.stdout.splitlines() or [""])[0].strip()
        if proc.returncode == 1:
            return None
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", tree):
            raise RuntimeError(f"git merge-tree {a[:8]} {b[:8]} wrote no tree")
        return tree

    def _git_version(self) -> tuple[int, ...]:
        match = re.search(r"(\d+)\.(\d+)", self.run("--version").stdout)
        return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


def _local_git() -> _LocalGit:
    return _LocalGit(_REPO_ROOT)


def _api_commit_lookup(slug: str) -> Any:
    """``lookup(sha)`` -> the API commit object, or None when GitHub has no such commit."""

    def lookup(sha: str) -> dict[str, Any] | None:
        try:
            data = _gh_json(["api", f"repos/{slug}/commits/{sha}"])
        except RuntimeError as exc:
            if "HTTP 404" in str(exc) or "HTTP 422" in str(exc):
                return None
            raise
        if not isinstance(data, dict):
            raise RuntimeError(f"commits/{sha} returned no object")
        return data

    return lookup


def _carry_up_problem(
    path_entry: list[str], *, tip: str | None, lower_head: str | None, git: _LocalGit, lookup: Any
) -> Finding | None:
    """None when a commit after the reviewed head is a clean, verified carry-up; else the finding.

    Tree equality with git's own clean merge proves the commit adds no hand-written content (a
    conflict resolved in GitHub's web editor is a verified two-parent merge by GitHub, but its
    tree differs or the clean merge conflicts), so who made the merge does not matter.
    """
    sha, parents = path_entry[0], path_entry[1:]
    owed = "a new review round is owed (then update the Reviewed-head line)"
    if len(parents) != 2:
        return Finding(
            "BLOCKING", "reviewed-head-moved", f"{sha[:12]}, after the reviewed head, is not a merge: {owed}"
        )
    clean = git.clean_merge_tree(parents[0], parents[1])
    if clean is None or clean != git.tree(sha):
        why = "conflicts, so its resolution was written by hand" if clean is None else "differs from git's clean merge"
        return Finding("BLOCKING", "reviewed-head-moved", f"merge {sha[:12]} {why}: {owed}")
    if not any(target and git.is_ancestor(parents[1], target) for target in (tip, lower_head)):
        return Finding(
            "BLOCKING",
            "reviewed-head-moved",
            f"merge {sha[:12]} brings in {parents[1][:12]}, which is in neither the base branch nor the PR below: {owed}",
        )
    commit = lookup(sha)
    verification = ((commit or {}).get("commit") or {}).get("verification") or {}
    if verification.get("verified") is not True:
        return Finding("BLOCKING", "reviewed-head-moved", f"merge {sha[:12]} is not signed: {owed}")
    return None


def _commits_after_review(
    sha: str, head: str, *, tip: str | None, lower_head: str | None, git: _LocalGit, lookup: Any
) -> list[Finding]:
    """Head's first-parent path down to the reviewed head, each commit on it a clean carry-up."""
    owed = "a new review round is owed"
    if not git.has(sha):
        if lookup(sha) is None:
            return [
                Finding("BLOCKING", "reviewed-head-invalid", f"Reviewed-head {sha[:12]} names no commit in the repo")
            ]
        return [
            Finding(
                "BLOCKING",
                "reviewed-head-not-ancestor",
                f"Reviewed-head {sha[:12]} is not in head {head[:12]}'s history: the reviewed commits were rewritten, {owed}",
            )
        ]
    if not git.is_ancestor(sha, head):
        return [
            Finding(
                "BLOCKING",
                "reviewed-head-not-ancestor",
                f"Reviewed-head {sha[:12]} is not an ancestor of head {head[:12]}: the reviewed commits were rewritten, {owed}",
            )
        ]
    path = git.first_parent_path(sha, head)
    if not path or path[-1][1:2] != [sha]:
        return [
            Finding(
                "BLOCKING",
                "reviewed-head-moved",
                f"Reviewed-head {sha[:12]} is not on head {head[:12]}'s first-parent path, so what changed since "
                f"the review cannot be shown to be carry-ups: {owed}",
            )
        ]
    accepted: list[Finding] = []
    for entry in path:
        problem = _carry_up_problem(entry, tip=tip, lower_head=lower_head, git=git, lookup=lookup)
        if problem:
            return [problem]
        accepted.append(Finding("INFO", "carry-up-accepted", f"merge {entry[0]} is a clean, signed carry-up"))
    return accepted


def reviewed_head_findings(
    body: str | None,
    head: str,
    *,
    tip: str | None,
    lower_head: str | None,
    git: _LocalGit | None,
    lookup: Any,
    slug: str,
) -> tuple[str | None, list[Finding]]:
    """Decision 3: the stacked member's head is its reviewed head, plus only clean signed carry-ups.

    The line is self-attested, so it is printed for the owner (M4 covers the rest).
    """
    sha, problem = parse_reviewed_head(body)
    if sha is None:
        code = "reviewed-head-missing" if problem == "missing" else "reviewed-head-invalid"
        why = "the PR body has no" if problem == "missing" else f"{problem}; the PR body needs one valid"
        return None, [
            Finding(
                "BLOCKING",
                code,
                f"{why} `Reviewed-head: <40-hex sha>` line; the coordinator writes it after each review round "
                "(owner decision 3), and without it nothing shows this head is the reviewed code",
            )
        ]
    info = Finding("INFO", "reviewed-head", f"Reviewed-head {sha} (self-attested in the PR body; M4 checks the rest)")
    if sha == head:
        return sha, [info]
    try:
        if git is None:
            raise RuntimeError("no local clone to walk the commits with")
        git.ensure(slug, [s for s in (head, tip, lower_head) if s])
        return sha, [info, *_commits_after_review(sha, head, tip=tip, lower_head=lower_head, git=git, lookup=lookup)]
    except (*_GIT_ERRORS, *_READ_ERRORS) as exc:
        return sha, [
            info,
            Finding("UNSETTLED", "reviewed-head-unverified", f"could not walk {sha[:12]}..{head[:12]} ({exc})"),
        ]


# ── a linked stack's own shape (stacked_prs_readiness_approach.md, Discovery + Stack-level) ───


def _stack_member_findings(
    *, stack_number: int, base_repo_id: Any, members: list[dict[str, Any]], pulls: dict[int, dict[str, Any]]
) -> list[Finding]:
    """Per listed member: its own record agrees with the list; merged, closed and fork members block."""
    findings: list[Finding] = []
    for position, m in enumerate(members, 1):
        number, own = m["number"], pulls.get(m["number"]) or {}
        mismatches = [
            f"its stack is {own.get('stack_number')!r}" if own.get("stack_number") != stack_number else "",
            f"its position is {own.get('position')!r}, the list's is {position}"
            if own.get("position") != position
            else "",
            f"its head is {own.get('head_sha')!r}, the list's {m['head_sha']!r}"
            if not m["head_sha"] or own.get("head_sha") != m["head_sha"]
            else "",
        ]
        for why in filter(None, mismatches):
            findings.append(
                Finding("UNSETTLED", "stack-inconsistent", f"#{number} disagrees with stack #{stack_number}: {why}")
            )
        if m["merged"]:
            findings.append(
                Finding(
                    "BLOCKING",
                    "stack-partially-merged",
                    f"#{number} already merged on its own, so GitHub rewrote every PR above it and the reviewed "
                    "SHAs are gone: unlink, then retarget and re-review the rest (rule 1)",
                )
            )
        elif m["state"] != "open":
            findings.append(
                Finding("BLOCKING", "stack-member-closed", f"#{number} is closed but still listed in the stack")
            )
        if base_repo_id is None or m["head_repo_id"] is None:
            findings.append(
                Finding("UNSETTLED", "stack-inconsistent", f"cannot tell whether #{number}'s head lives in this repo")
            )
        elif m["head_repo_id"] != base_repo_id:
            findings.append(
                Finding("BLOCKING", "stack-member-fork", f"#{number}'s head lives in another repository (a fork)")
            )
    return findings


def stack_structure_findings(
    *,
    pr_number: int,
    stack_number: int,
    base_ref: str,
    default_branch: str | None,
    base_repo_id: Any,
    members: list[dict[str, Any]],
    pulls: dict[int, dict[str, Any]],
) -> list[Finding]:
    """Everything about a stack's shape: listed, top, base chain, base branch, member states."""
    findings: list[Finding] = []
    if pr_number not in [m["number"] for m in members]:
        findings.append(Finding("UNSETTLED", "stack-inconsistent", f"stack #{stack_number} does not list #{pr_number}"))
    findings += _stack_member_findings(
        stack_number=stack_number, base_repo_id=base_repo_id, members=members, pulls=pulls
    )
    if default_branch is None:
        findings.append(Finding("UNSETTLED", "default-branch-unverified", "could not read the repo's default branch"))
    elif base_ref != default_branch:
        findings.append(
            Finding(
                "BLOCKING",
                "stack-base-not-default",
                f"the stack merges into `{base_ref}`, not `{default_branch}`",
            )
        )
    open_members = [m for m in members if m["state"] == "open" and not m["merged"]]
    open_numbers = [m["number"] for m in open_members]
    if pr_number in open_numbers and open_numbers[-1] != pr_number:
        findings.append(
            Finding(
                "BLOCKING",
                "stack-not-top",
                f"#{pr_number} is not the top of stack #{stack_number}; merging it would merge it alone and "
                f"rewrite every PR above it. Merge the top PR #{open_numbers[-1]}, or unlink first (rules 0/1)",
            )
        )
    below_ref = base_ref
    for number in open_numbers:
        own = pulls.get(number) or {}
        if own.get("base_ref") != below_ref:
            findings.append(
                Finding(
                    "UNSETTLED",
                    "stack-inconsistent",
                    f"#{number} is based on {own.get('base_ref')!r}, but the open layer below it is {below_ref!r}",
                )
            )
        below_ref = own.get("head_ref")
    return findings


def evaluate_stack(
    *,
    pr_number: int,
    stack_number: int,
    base_ref: str,
    default_branch: str | None,
    base_repo_id: Any,
    members: list[dict[str, Any]],
    pulls: dict[int, dict[str, Any]],
    member_surfaces: dict[int, dict[str, Any]],
    reviewed: dict[int, str | None],
    member_findings: dict[int, list[Finding]],
    shell_findings: list[Finding],
) -> Readiness:
    """Pure verdict for a linked stack: READY only if the stack and every open member are READY.

    Each open member is judged by `evaluate` on its own head (its surfaces were read against
    the stack's base); closed and merged members are judged by the stack-level findings, never
    by `evaluate`, which would read a closed PR as `already-closed` READY.
    """
    stack_level = [
        *stack_structure_findings(
            pr_number=pr_number,
            stack_number=stack_number,
            base_ref=base_ref,
            default_branch=default_branch,
            base_repo_id=base_repo_id,
            members=members,
            pulls=pulls,
        ),
        *shell_findings,
    ]
    verdicts: list[MemberVerdict] = []
    everything = list(stack_level)
    for m in members:
        number = m["number"]
        draft = (pulls.get(number) or {}).get("draft") is True
        state = "merged" if m["merged"] else m["state"]
        surfaces = member_surfaces.get(number)
        if state != "open" or surfaces is None:
            if state == "open":  # listed open but never read: never a silent pass
                everything.append(Finding("UNSETTLED", "stack-inconsistent", f"#{number} was not read"))
            verdicts.append(MemberVerdict(number, m["head_sha"], None, draft, state, None))
            continue
        # One channel: the reviewed-head findings go in as extra findings, so step 8
        # (blocked-unexplained) sees them like any other.
        extra = (*surfaces.get("extra_findings", ()), *member_findings.get(number, []))
        result = evaluate(**{**surfaces, "extra_findings": extra})
        own = result.findings
        verdicts.append(MemberVerdict(number, m["head_sha"], reviewed.get(number), draft, state, result))
        everything += [Finding(f.severity, f.code, f"#{number}: {f.detail}") for f in own]
    open_numbers = [v.number for v in verdicts if v.state == "open"]
    merge_line = (
        f"merge-async on #{open_numbers[-1]} merges #{open_numbers[0]}..#{open_numbers[-1]}" if open_numbers else ""
    )
    return Readiness(
        exit_code_for(everything),
        everything,
        stack_number=stack_number,
        members=tuple(verdicts),
        stack_findings=tuple(stack_level),
        merge_line=merge_line,
    )


def verdict(surfaces: dict[str, Any]) -> Readiness:
    """The verdict for what `_fetch` read: a linked stack's, or a single PR's."""
    if "stack" in surfaces:
        return evaluate_stack(**surfaces["stack"])
    return evaluate(**surfaces)


def evaluate(
    *,
    pr: dict[str, Any],
    checks: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    ruleset_rules: list[str],
    required_patterns: tuple[str, ...] = REQUIRED_CHECK_PATTERNS,
    required_contexts: tuple[str, ...] | None = None,
    fetch_errors: tuple[str, ...] = (),
    suite_app_id: int | None,
    default_branch: str | None,
    commits: list[dict[str, Any]] | None,
    head_sha: str = "",
    suite_reuse: str = "",
    judge_base: bool = True,
    extra_findings: tuple[Finding, ...] = (),
) -> Readiness:
    """Pure verdict over already-fetched data (so this is testable without network).

    ``suite_app_id``, ``default_branch`` and ``commits`` are required (keyword-only, no
    default): a caller that forgets one must get a TypeError, not a verdict with that step
    silently skipped. ``None`` for the last two means "could not be read" and withholds READY.
    ``judge_base=False`` is for a linked-stack member, whose base is judged for the stack:
    ``default_branch`` is still required then, but ignored.
    """
    findings: list[Finding] = []
    raw_checks = checks
    checks, superseded = _latest_run_per_check(checks)
    if superseded:
        findings.append(
            Finding(
                "INFO",
                "superseded-runs-ignored",
                f"{superseded} older run(s) of a check that ran again on this commit were ignored; "
                "the latest run of each check is judged, as GitHub's merge gate does",
            )
        )

    # ── 0. A closed/merged PR has no merge to gate. Say so plainly rather than
    #      reporting UNKNOWN merge fields as if they were an unsettled diagnosis.
    pr_state = str(pr.get("state", "") or "").upper()
    if pr_state in {"MERGED", "CLOSED"}:
        return Readiness(READY, [Finding("INFO", "already-closed", f"this PR is {pr_state} — nothing left to gate")])

    # ── 1. Is anything still moving? Gates the negative claims below. ──────────
    unsettled = [c for c in checks if str(c.get("status", "")).lower() in _UNSETTLED]
    for c in unsettled:
        findings.append(Finding("UNSETTLED", "check-running", f"{c.get('name')} is {c.get('status')}"))

    # ── 2. A surface we could not read is UNVERIFIED, never "nothing found". ──
    for err in fetch_errors:
        findings.append(Finding("UNSETTLED", "surface-unverified", f"{err} — this gating surface was NOT checked"))
    findings.extend(extra_findings)

    # ── 2b. Owner decisions 1 and 2 (2026-12-19): merges into main, and every commit signed.
    if judge_base:
        findings.extend(_base_findings(pr, default_branch))
    findings.extend(_signature_findings(commits))

    # ── 3. The merge state itself. `mergeable` is consulted, not just printed. ─
    state = str(pr.get("mergeStateStatus", "") or "").upper()
    mergeable = str(pr.get("mergeable", "") or "").upper()
    if mergeable == "CONFLICTING":
        findings.append(Finding("BLOCKING", "merge-conflict", "mergeable=CONFLICTING — resolve conflicts and push"))
    if state in _BAD_MERGE_STATES and not (state == "BLOCKED"):
        findings.append(Finding("BLOCKING", f"merge-state-{state.lower()}", _BAD_MERGE_STATES[state]))
    # GitHub does not reliably report a draft as DRAFT (#1812 read CLEAN, #1815 BEHIND; 2026-11-25), so the flag is read on its own.
    if pr.get("isDraft") is True and state != "DRAFT":
        findings.append(Finding("BLOCKING", "merge-state-draft", _BAD_MERGE_STATES["DRAFT"]))
    if "UNKNOWN" in (state, mergeable):
        # GitHub is still computing it, so BEHIND (strict protection) cannot be ruled out yet.
        findings.append(
            Finding(
                "UNSETTLED",
                "merge-state-unknown",
                f"mergeStateStatus={state or '?'} mergeable={mergeable or '?'}: GitHub has not finished "
                "computing whether this PR can merge (a BEHIND branch would read this way) — re-run shortly",
            )
        )

    # ── 4. Required checks PRESENT — a negative claim, so gate it on settledness.
    missing = _required_missing(checks, required_contexts, required_patterns)
    source = " + ".join(
        part
        for part, used in (("exact required contexts", required_contexts), ("name patterns", required_patterns))
        if used
    )
    for name in missing:
        if unsettled:
            findings.append(
                Finding(
                    "UNSETTLED",
                    "required-check-not-yet-present",
                    f"no check matching {name!r} yet ({source}) — but other checks are still in flight, so "
                    "absence cannot be asserted; re-run when everything settles",
                )
            )
        else:
            findings.append(
                Finding(
                    "BLOCKING",
                    "required-check-absent",
                    f"no check matching {name!r} ran ({source}) — an absent check is not a passing one",
                )
            )

    # A skipped required check is PRESENT but did not run: the invariant's own sentence.
    for c in checks:
        if str(c.get("conclusion") or "").lower() != "skipped":
            continue
        label = str(c.get("name", ""))
        is_required = label in (required_contexts or ()) or any(p.lower() in label.lower() for p in required_patterns)
        if is_required:
            findings.append(
                Finding(
                    "BLOCKING",
                    "required-check-skipped",
                    f"{label} was SKIPPED — it satisfies the merge gate without having run "
                    "(a mechanism that does not run looks exactly like one that ran and found nothing)",
                )
            )

    # ── 5. Failing checks — always quote the check's OWN output. ───────────────
    for c in checks:
        conclusion = str(c.get("conclusion") or "").lower()
        title = c.get("output_title") or "(no output title)"
        if conclusion in _BAD_CONCLUSIONS:
            findings.append(Finding("BLOCKING", "check-failed", f"{c.get('name')} → {conclusion}: {title}"))
        elif conclusion == "neutral":
            findings.append(
                Finding(
                    "INFO",
                    "check-neutral",
                    f"{c.get('name')} → neutral: {title} (neutral commonly means 'not finished yet' or "
                    "'nothing to report', NOT a failure — do not act on it while anything is in flight)",
                )
            )

    # ── 5b. The suite of record (M64): CI's unit-tests run IS the final full suite.
    findings.extend(
        _suite_of_record_findings(
            raw_checks,
            app_id=suite_app_id,
            head_sha=head_sha,
            reuse=suite_reuse,
            anything_unsettled=bool(unsettled),
        )
    )

    # ── 6. Code-scanning alerts gate via a ruleset and render as no check row. ─
    for a in alerts:
        findings.append(
            Finding(
                "BLOCKING",
                "code-scanning-alert",
                f"#{a.get('number')} {a.get('severity')} {a.get('rule_id')} at "
                f"{a.get('path')}:{a.get('line')} — open on this ref (it may predate the PR). Fix it, or "
                "dismiss it as a false positive WITH a written reason; a ruleset code_scanning rule blocks on it",
            )
        )

    # ── 7. Name the gates that never appear as check rows. ────────────────────
    for rule in sorted(set(ruleset_rules)):
        if rule in {"code_scanning", "required_status_checks", "pull_request", "required_signatures"}:
            findings.append(
                Finding("INFO", "ruleset-gate", f"an effective ruleset {rule} rule gates this merge (not a check row)")
            )

    blocking = [f for f in findings if f.severity == "BLOCKING"]
    unsettled_findings = [f for f in findings if f.severity == "UNSETTLED"]

    # ── 8. BLOCKED with nothing to show for it is itself the finding. ─────────
    if state == "BLOCKED" and not blocking and not unsettled_findings:
        findings.append(
            Finding(
                "BLOCKING",
                "blocked-unexplained",
                "mergeStateStatus is BLOCKED but no check, alert, or readable ruleset rule explains it — "
                "look for required reviews, CODEOWNERS, or an org-level ruleset "
                "(`gh api repos/<o>/<r>/rules/branches/<base>`)",
            )
        )

    return Readiness(exit_code_for(findings), findings)


# ── thin I/O shell ────────────────────────────────────────────────────────────


def _gh_json(args: list[str], *, timeout: float = 60.0) -> Any:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=timeout, env=child_env())
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {proc.stderr.strip()}")
    out = proc.stdout.strip()
    if not out:
        raise RuntimeError(f"gh {' '.join(args)} returned no output")
    return json.loads(out)


def _slurped_check_runs(slug: str, sha: str) -> list[dict[str, Any]]:
    """All check runs across pages. `--slurp` wraps each page, so flatten every page."""
    pages = _gh_json(["api", f"repos/{slug}/commits/{sha}/check-runs", "--paginate", "--slurp"])
    if isinstance(pages, dict):  # defensive: a single un-slurped object
        pages = [pages]
    runs: list[dict[str, Any]] = []
    for page in pages or []:
        runs.extend((page or {}).get("check_runs", []) or [])
    return [
        {
            "name": c.get("name"),
            "id": c.get("id"),
            "started_at": c.get("started_at"),
            "app_id": (c.get("app") or {}).get("id"),
            "status": c.get("status"),
            "conclusion": c.get("conclusion"),
            "output_title": (c.get("output") or {}).get("title"),
            "details_url": c.get("details_url"),
        }
        for c in runs
    ]


def _suite_reuse(slug: str, run: dict[str, Any] | None) -> str:
    """'measured', 'reused', '' (nothing to look up) or 'unknown: <why>' for the suite-of-record run.

    Read from the run's own job (exact per attempt), not the run's artifact list, which keeps
    an attempt-1 `coverage-reused-from-1` listed after an attempt-2 re-run that measured.
    A failed read is reported, never a blocker: re-use is a fact worth stating, not a gate.
    """
    if run is None or str(run.get("conclusion") or "").lower() != "success":
        return ""
    match = re.search(r"/job/(\d+)", str(run.get("details_url") or ""))
    if not match:
        return "unknown: the unit-tests check run names no job"
    try:
        job = _gh_json(["api", f"repos/{slug}/actions/jobs/{match.group(1)}"]) or {}
    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return f"unknown: could not read job {match.group(1)} ({exc})"
    for step in job.get("steps") or []:
        if step.get("name") == _FAST_SUITE_STEP:
            conclusion = str(step.get("conclusion") or "").lower()
            if conclusion == "skipped":
                return "reused"
            if conclusion == "success":
                return "measured"
            return f"unknown: the {_FAST_SUITE_STEP!r} step ended {conclusion or 'without a conclusion'}"
    return f"unknown: job {match.group(1)} has no {_FAST_SUITE_STEP!r} step"


def _pr_view(pr_number: int, repo_args: list[str]) -> dict[str, Any]:
    pr = _gh_json(
        [
            "pr",
            "view",
            str(pr_number),
            *repo_args,
            "--json",
            "mergeable,mergeStateStatus,headRefOid,baseRefName,state,isDraft",
        ]
    )
    if not isinstance(pr, dict):
        raise RuntimeError(f"gh pr view {pr_number} returned no object")
    return pr


def _fetch(pr_number: int, repo: str | None) -> dict[str, Any]:
    """Every gating surface: `evaluate`'s keyword arguments, or under "stack" `evaluate_stack`'s."""
    repo_args = ["--repo", repo] if repo else []
    pr = _pr_view(pr_number, repo_args)
    slug = repo or _gh_json(["repo", "view", "--json", "nameWithOwner"])["nameWithOwner"]
    default_branch, _ = _default_branch(slug)  # a failed read is reported once, by evaluate
    stack_number, membership, pr_raw = _stack_membership(slug, pr_number)
    if stack_number is not None:
        return _fetch_stack(
            slug, repo_args, pr_number, stack_number, pr=pr, pr_raw=pr_raw, default_branch=default_branch
        )
    surfaces = _member_surfaces(slug, repo_args, pr_number, pr=pr, rules_base=pr.get("baseRefName") or "")
    surfaces.update(default_branch=default_branch, extra_findings=tuple(membership))
    return surfaces


def _member_surfaces(
    slug: str, repo_args: list[str], pr_number: int, *, pr: dict[str, Any], rules_base: str
) -> dict[str, Any]:
    """One PR's surfaces. Checks, alerts and commits are its own; rules, required contexts and the
    suite-of-record pin are read for ``rules_base`` (a stacked PR's is the stack's base, never the
    lower PR's unprotected branch, whose pin file the lower PR can edit)."""
    errors: list[str] = []

    checks = _slurped_check_runs(slug, pr["headRefOid"])
    suite_app_id, pin_err = _base_suite_app_id(slug, rules_base)
    if pin_err:
        errors.append(pin_err)
    suite_reuse = _suite_reuse(slug, suite_of_record_run(checks, suite_app_id))
    # A push between the two reads would make READY name checks of a stale head (design review finding 1).
    head_now = (_gh_json(["pr", "view", str(pr_number), *repo_args, "--json", "headRefOid"]) or {}).get("headRefOid")
    if not head_now:
        errors.append("could not re-read the PR head after reading its checks, so they may be of a stale head")
    elif head_now != pr["headRefOid"]:
        errors.append(f"the PR head moved from {pr['headRefOid']} to {head_now} while its checks were read")

    alerts, alert_err = _code_scanning_alerts(slug, pr_number)
    if alert_err:
        errors.append(alert_err)

    rules, contexts, rule_err = _branch_rules(slug, rules_base)
    if rule_err:
        errors.append(rule_err)
    required_contexts, required_patterns = required_check_sources(
        contexts, _classic_required_contexts(slug, rules_base)
    )
    commits, commits_err = _pr_commits(slug, pr_number)
    if commits_err:
        errors.append(commits_err)

    return {
        "pr": pr,
        "checks": checks,
        "alerts": alerts,
        "ruleset_rules": rules,
        "required_contexts": required_contexts,
        "required_patterns": required_patterns,
        "fetch_errors": tuple(errors),
        "suite_app_id": suite_app_id,
        "head_sha": pr["headRefOid"],
        "suite_reuse": suite_reuse,
        "commits": commits,
    }


def _gh_pages(path: str) -> list[Any]:
    """Every item across the pages of a paginated list endpoint (`--slurp` wraps each page)."""
    pages = _gh_json(["api", path, "--paginate", "--slurp"])
    if not isinstance(pages, list) or not all(isinstance(page, list) for page in pages):
        raise RuntimeError(f"{path} came back in an unexpected shape")
    return [item for page in pages for item in page]


def _code_scanning_alerts(slug: str, pr_number: int) -> tuple[list[dict[str, Any]], str | None]:
    try:
        flat = _gh_pages(f"repos/{slug}/code-scanning/alerts?pr={pr_number}&state=open")
    except _READ_ERRORS as exc:
        return [], f"could not read code-scanning alerts ({exc})"
    return [
        {
            "number": a.get("number"),
            "rule_id": (a.get("rule") or {}).get("id"),
            "severity": (a.get("rule") or {}).get("security_severity_level") or (a.get("rule") or {}).get("severity"),
            "path": ((a.get("most_recent_instance") or {}).get("location") or {}).get("path"),
            "line": ((a.get("most_recent_instance") or {}).get("location") or {}).get("start_line"),
        }
        for a in flat
    ], None


def _default_branch(slug: str) -> tuple[str | None, str | None]:
    """The repo's default branch, or (None, why) — decision 1's target and a stack's required base."""
    try:
        data = _gh_json(["api", f"repos/{slug}"])
    except _READ_ERRORS as exc:
        return None, f"could not read the repo's default branch ({exc})"
    name = data.get("default_branch") if isinstance(data, dict) else None
    if not isinstance(name, str) or not name:
        return None, "the repo object names no default branch"
    return name, None


def _pr_commits(slug: str, pr_number: int) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Every commit of the PR (decision 2), or (None, why) when the list cannot be read in full."""
    try:
        flat = _gh_pages(f"repos/{slug}/pulls/{pr_number}/commits")
    except _READ_ERRORS as exc:
        return None, f"could not read the commits of #{pr_number} ({exc})"
    if len(flat) >= _PR_COMMITS_CAP:
        return None, f"#{pr_number} lists {len(flat)} commits, the API's cap, so the signatures past it cannot be read"
    return [_commit_facts(c) for c in flat], None


def _stack_membership(slug: str, pr_number: int) -> tuple[int | None, list[Finding], dict[str, Any]]:
    """(stack number or None, findings, the REST PR object).

    "Not stacked" needs two agreeing reads: `pulls/N` carries no stack (GitHub OMITS the `stack`
    key for an unstacked PR, measured 2026-12-19 on this repo and the scratch repo, so a missing
    key reads like `null` here), AND no open stack lists N. The listing is what catches a linked
    stack's bottom PR (base main) whose own record does not say so; a failed read of either, or a
    `stack` value that is neither an object nor null, is UNSETTLED, never "unstacked".
    """

    def unknown(why: str) -> tuple[None, list[Finding], dict[str, Any]]:
        detail = f"{why}: whether #{pr_number} is in a linked stack (which merges whole) was NOT established"
        return None, [Finding("UNSETTLED", "stack-state-unknown", detail)], {}

    try:
        raw = _gh_json(["api", f"repos/{slug}/pulls/{pr_number}"])
    except _READ_ERRORS as exc:
        return unknown(f"could not read pulls/{pr_number} ({exc})")
    if not isinstance(raw, dict) or not isinstance(raw.get("number", pr_number), int):
        return unknown(f"pulls/{pr_number} is not a pull request object")
    stack = raw.get("stack")
    if stack is None:
        listed, err = _open_stacks_listing(slug, pr_number)
        if err:
            return unknown(err)
        if listed:
            return unknown(f"pulls/{pr_number} names no stack, but open stack #{listed[0]} lists it")
        return None, [], raw
    number = stack.get("number") if isinstance(stack, dict) else None
    if not isinstance(number, int) or isinstance(number, bool):
        return unknown(f"pulls/{pr_number} has an unreadable `stack` ({stack!r:.80})")
    return number, [], raw


def _open_stacks_listing(slug: str, pr_number: int) -> tuple[list[Any], str | None]:
    """Numbers of the open stacks listing ``pr_number``. The endpoint also returns stacks whose
    `open` is false (measured 2026-12-19); only those are skipped."""
    try:
        stacks = _gh_pages(f"repos/{slug}/stacks?state=open")
    except _READ_ERRORS as exc:
        return [], f"could not list the open stacks ({exc})"
    hits: list[Any] = []
    for stack in stacks:
        prs = stack.get("pull_requests") if isinstance(stack, dict) else None
        if not isinstance(prs, list):
            return [], "an open stack came back without its pull_requests list"
        if stack.get("open") is not False and any(isinstance(p, dict) and p.get("number") == pr_number for p in prs):
            hits.append(stack.get("number"))
    return hits, None


def _stack_members(stack: Any) -> tuple[str, list[dict[str, Any]]]:
    """(base ref, members bottom-up) from `stacks/{n}`; ValueError on a shape that cannot be read."""
    if not isinstance(stack, dict) or not isinstance(stack.get("pull_requests"), list):
        raise ValueError("stacks/{n} came back without a pull_requests list")
    base_ref = (stack.get("base") or {}).get("ref") if isinstance(stack.get("base"), dict) else None
    if not isinstance(base_ref, str) or not base_ref or not stack["pull_requests"]:
        raise ValueError("stacks/{n} names no base branch or no members")
    members = []
    for p in stack["pull_requests"]:
        if not isinstance(p, dict) or not isinstance(p.get("number"), int):
            raise ValueError(f"a stack member is unreadable: {p!r:.80}")
        head = p.get("head") if isinstance(p.get("head"), dict) else {}
        repo = head.get("repo") if isinstance(head.get("repo"), dict) else {}
        members.append(
            {
                "number": p["number"],
                "state": str(p.get("state") or ""),
                "merged": bool(p.get("merged_at")),
                "head_sha": str(head.get("sha") or ""),
                "head_repo_id": repo.get("id"),
            }
        )
    return base_ref, members


def _member_pull(slug: str, number: int) -> dict[str, Any]:
    """A member's own REST record: its stack, head, base, draft flag and body."""
    raw = _gh_json(["api", f"repos/{slug}/pulls/{number}"])
    if not isinstance(raw, dict):
        raise ValueError(f"pulls/{number} is not an object")
    stack = raw.get("stack") if isinstance(raw.get("stack"), dict) else {}
    head = raw.get("head") if isinstance(raw.get("head"), dict) else {}
    base = raw.get("base") if isinstance(raw.get("base"), dict) else {}
    return {
        "stack_number": stack.get("number"),
        "position": stack.get("position"),
        "head_sha": head.get("sha"),
        "head_ref": head.get("ref"),
        "base_ref": base.get("ref"),
        "draft": raw.get("draft") is True,
        "body": raw.get("body") or "",
    }


def _branch_tip(slug: str, ref: str) -> tuple[str | None, str | None]:
    """The branch's tip read now (never a stack's `base.sha`: a snapshot, null on a closed stack)."""
    try:
        data = _gh_json(["api", f"repos/{slug}/git/ref/heads/{urllib.parse.quote(ref, safe='/')}"])
    except _READ_ERRORS as exc:
        return None, str(exc)
    sha = (data.get("object") or {}).get("sha") if isinstance(data, dict) else None
    return (sha, None) if isinstance(sha, str) and sha else (None, "the ref names no commit")


def _comparer(slug: str) -> Any:
    def compare(base: str, head: str) -> dict[str, Any]:
        data = _gh_json(["api", f"repos/{slug}/compare/{base}...{head}"])
        if not isinstance(data, dict):
            raise RuntimeError(f"compare {base}...{head} returned no object")
        return data

    return compare


def _fetch_stack(
    slug: str,
    repo_args: list[str],
    pr_number: int,
    stack_number: int,
    *,
    pr: dict[str, Any],
    pr_raw: dict[str, Any],
    default_branch: str | None,
) -> dict[str, Any]:
    """Every surface of every member of a linked stack, bottom-up, then one consistency re-read."""
    base_ref, members = _stack_members(_gh_json(["api", f"repos/{slug}/stacks/{stack_number}"]))
    pulls = {m["number"]: _member_pull(slug, m["number"]) for m in members}
    open_numbers = [m["number"] for m in members if m["state"] == "open" and not m["merged"]]
    member_surfaces: dict[int, dict[str, Any]] = {}
    for number in open_numbers:
        view = pr if number == pr_number else _pr_view(number, repo_args)
        surfaces = _member_surfaces(slug, repo_args, number, pr=view, rules_base=base_ref)
        surfaces.update(default_branch=default_branch, judge_base=False)
        member_surfaces[number] = surfaces
    compare = _comparer(slug)
    git, lookup = _local_git(), _api_commit_lookup(slug)
    tip, tip_err = _branch_tip(slug, base_ref)
    heads = [(n, str(pulls[n]["head_sha"] or "")) for n in open_numbers]
    shell = ancestry_findings(heads, tip=tip, tip_error=tip_err, base_ref=base_ref, compare=compare)
    reviewed: dict[int, str | None] = {}
    member_findings: dict[int, list[Finding]] = {}
    for i, (number, head) in enumerate(heads):
        lower = heads[i - 1][1] if i else None
        reviewed[number], member_findings[number] = reviewed_head_findings(
            pulls[number]["body"], head, tip=tip, lower_head=lower, git=git, lookup=lookup, slug=slug
        )
    shell += _consistency_findings(slug, stack_number, members, pulls, member_surfaces)
    base_repo = (pr_raw.get("base") or {}).get("repo") if isinstance(pr_raw.get("base"), dict) else None
    return {
        "pr": pr,
        "head_sha": pr.get("headRefOid"),
        "stack": {
            "pr_number": pr_number,
            "stack_number": stack_number,
            "base_ref": base_ref,
            "default_branch": default_branch,
            "base_repo_id": base_repo.get("id") if isinstance(base_repo, dict) else None,
            "members": members,
            "pulls": pulls,
            "member_surfaces": member_surfaces,
            "reviewed": reviewed,
            "member_findings": member_findings,
            "shell_findings": shell,
        },
    }


def _consistency_findings(
    slug: str,
    stack_number: int,
    members: list[dict[str, Any]],
    pulls: dict[int, dict[str, Any]],
    member_surfaces: dict[int, dict[str, Any]],
) -> list[Finding]:
    """Re-read the stack and every member's head once more: any change means the read is mixed."""

    def moved(why: str) -> list[Finding]:
        return [Finding("UNSETTLED", "stack-moved-during-read", f"{why}: the verdict would mix two states; re-run")]

    def key(ms: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [(m["number"], m["state"], m["merged"], m["head_sha"]) for m in ms]

    try:
        _, again = _stack_members(_gh_json(["api", f"repos/{slug}/stacks/{stack_number}"]))
        heads_now = {number: _member_pull(slug, number)["head_sha"] for number in pulls}
    except (*_READ_ERRORS, ValueError) as exc:
        return moved(f"could not re-read stack #{stack_number} ({exc})")
    if key(again) != key(members):
        return moved(f"stack #{stack_number}'s membership, order, states or heads changed")
    for number, own in pulls.items():
        if heads_now.get(number) != own["head_sha"]:
            return moved(f"#{number}'s head moved from {own['head_sha']} to {heads_now.get(number)}")
    for number, surfaces in member_surfaces.items():
        if surfaces["head_sha"] != pulls[number]["head_sha"]:
            return moved(
                f"#{number}'s head read {surfaces['head_sha']} from one API, {pulls[number]['head_sha']} from another"
            )
        if str(surfaces["pr"].get("state") or "").upper() != "OPEN":
            return moved(f"#{number} is listed open but reads {surfaces['pr'].get('state')!r}")
    return []


def _collect_rule(rule: dict[str, Any], rules: list[str], contexts: list[str]) -> None:
    if not isinstance(rule, dict):
        raise TypeError(f"ruleset rule is not an object: {rule!r:.80}")
    rtype = rule.get("type")
    if rtype:
        rules.append(rtype)
    if rtype == "required_status_checks":
        for chk in (rule.get("parameters") or {}).get("required_status_checks", []) or []:
            if chk.get("context"):
                contexts.append(chk["context"])


def _ruleset_applies(detail: dict[str, Any], base: str, default_branch: str | None) -> bool:
    """Whether a ruleset's target and ``ref_name`` conditions cover branch ``base``.

    Errs toward "applies": a wildcard EXCLUDE is not honoured (fnmatch is looser than
    GitHub's matcher, so honouring it could drop a rule that does gate ``base``), and
    ``~DEFAULT_BRANCH`` counts as a match when the default branch could not be read. An
    over-reported rule makes the reader look for a gate; an under-reported one hides it.
    """
    if str(detail.get("target") or "branch").lower() != "branch":
        return False
    conditions = detail.get("conditions")
    ref_name = conditions.get("ref_name") if isinstance(conditions, dict) else None
    if not isinstance(ref_name, dict):
        return True  # no readable ref condition: treat as covering every branch
    ref = f"refs/heads/{base}"

    def hits(pattern: str, *, including: bool) -> bool:
        # Every uncertainty resolves toward keeping the ruleset: an unknown include matches,
        # an unknown exclude does not (so an exclude can never fail open).
        if pattern == "~ALL":
            return True
        if pattern == "~DEFAULT_BRANCH":
            return including if default_branch is None else default_branch == base
        if including:
            # fnmatch has no brace expansion; a "{a,b}" pattern counts as covering base.
            return "{" in pattern or fnmatch.fnmatchcase(ref, pattern) or fnmatch.fnmatchcase(base, pattern)
        return pattern == ref  # GitHub matches against refs/heads/...; a bare name excludes nothing

    if any(hits(p, including=False) for p in ref_name.get("exclude") or []):
        return False
    return any(hits(p, including=True) for p in ref_name.get("include") or [])


def _branch_rules(slug: str, base: str) -> tuple[list[str], list[str], str | None]:
    """Effective rules for ``base``, falling back to the repo's active rulesets.

    ``/rules/branches/{branch}`` is the precise answer (it honours enforcement and ref
    conditions). If it fails, that is NOT "no rules": the fallback enumerates active
    rulesets and keeps those whose target and ``ref_name`` conditions cover ``base``
    (``_ruleset_applies``), so a ruleset on another branch is never reported as gating
    this one. Only when BOTH fail is the surface reported unverified, because silently
    returning [] would tell the reader that a gate they cannot see does not exist.

    Rulesets only: required checks held by CLASSIC branch protection are read by
    ``_classic_required_contexts`` and merged by the caller.
    """
    rules: list[str] = []
    contexts: list[str] = []
    if not base:
        return rules, contexts, "could not read branch rules (PR has no base branch name)"
    try:
        for rule in _gh_json(["api", f"repos/{slug}/rules/branches/{urllib.parse.quote(base, safe='/')}"]) or []:
            _collect_rule(rule, rules, contexts)
        return rules, contexts, None
    except (RuntimeError, TypeError, subprocess.TimeoutExpired, json.JSONDecodeError):
        rules, contexts = [], []  # not fatal — fall back below, from a clean slate

    default_branch: str | None = None
    try:
        default_branch = (_gh_json(["api", f"repos/{slug}"]) or {}).get("default_branch") or None
    except (RuntimeError, AttributeError, subprocess.TimeoutExpired, json.JSONDecodeError):
        default_branch = None  # unknown: ~DEFAULT_BRANCH then counts as a match (fail-closed)
    try:
        for rs in _gh_json(["api", f"repos/{slug}/rulesets"]) or []:
            detail = _gh_json(["api", f"repos/{slug}/rulesets/{rs['id']}"]) or {}
            if not isinstance(detail, dict):
                raise TypeError(f"ruleset {rs['id']} is not an object")
            if str(detail.get("enforcement", "")).lower() != "active":
                continue
            if not _ruleset_applies(detail, base, default_branch):
                continue
            for rule in detail.get("rules", []) or []:
                _collect_rule(rule, rules, contexts)
        return rules, contexts, None
    except (RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return rules, contexts, f"could not read branch rules or rulesets ({exc})"


def required_check_sources(
    ruleset: list[str], classic: list[str] | None
) -> tuple[tuple[str, ...] | None, tuple[str, ...]]:
    """The exact contexts and the name patterns a PR's checks are held to.

    Classic protection known: the union of both exact lists, plus only
    ``ALWAYS_REQUIRED_PATTERNS``. Classic unknown (``None``): the ruleset contexts AND every
    fallback pattern, because the exact list is then incomplete and the patterns are the only
    cover for classic's checks. No exact context at all: every fallback pattern.
    """
    exact = tuple(dict.fromkeys([*ruleset, *(classic or [])])) or None
    if classic is None or not exact:
        return exact, REQUIRED_CHECK_PATTERNS
    return exact, ALWAYS_REQUIRED_PATTERNS


def _classic_required_contexts(slug: str, base: str) -> list[str] | None:
    """Required status-check contexts from CLASSIC branch protection on ``base``.

    ``[]`` when the branch is readable and requires none (unprotected, or required checks
    with ``enforcement_level`` "off"); None when that cannot be established (read failed, or a protected
    branch whose required checks are not visible to this token). None makes the caller fall
    back to name patterns rather than treat the exact list as complete.
    """
    if not base:
        return None
    try:
        branch = _gh_json(["api", f"repos/{slug}/branches/{urllib.parse.quote(base, safe='/')}"])
    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None
    if not isinstance(branch, dict):
        return None
    if branch.get("protected") is False:
        return []
    protection = branch.get("protection")
    status = protection.get("required_status_checks") if isinstance(protection, dict) else None
    if not isinstance(status, dict):
        return None
    if str(status.get("enforcement_level") or "").lower() == "off":
        return []
    contexts = status.get("contexts")
    if not isinstance(contexts, list):
        return None
    return [c for c in contexts if isinstance(c, str) and c]


_FETCH_ERRORS = (RuntimeError, KeyError, TypeError, ValueError, subprocess.TimeoutExpired, OSError)
# A settled failure ends a --wait early: the verdict cannot turn READY without a new push.
_FAIL_FAST = frozenset(
    {
        "check-failed",
        "suite-of-record-not-green",
        "merge-conflict",
        # Settled facts that only a push, a retarget or an unlink changes (owner decisions 2026-12-19).
        "unsigned-commit",
        "base-not-default",
        "stack-not-top",
        "stack-base-not-default",
        "stack-partially-merged",
        "stack-member-closed",
        "stack-member-fork",
    }
)
# Unsettled findings that never clear by waiting: the pin is a config fact, not a run in flight.
_NEVER_CLEARS = frozenset({"suite-of-record-unpinned"})
# Absences are BLOCKING once nothing is in flight, but right after a push the workflow may not
# have created its check runs yet (review round): under --wait they count as in flight until the
# same head has shown them absent for the grace window.
_ABSENCES = frozenset({"suite-of-record-absent", "required-check-absent"})
_WAIT_MAX_CONSECUTIVE_ERRORS = 3


def still_waiting(result: Readiness, *, absence_is_final: bool = True) -> bool:
    """True while a --wait should keep polling: something is in flight and nothing has failed."""
    codes = {f.code for f in result.findings}
    if codes & _FAIL_FAST:
        return False
    # Unpinned is final only when the settings file was READ and lacks the pin; a failed read of
    # it (surface-unverified) is transient, so keep polling (delta review, 2026-11-25).
    if codes & _NEVER_CLEARS and "surface-unverified" not in codes:
        return False
    if not absence_is_final and codes & _ABSENCES:
        return True
    return any(f.severity == "UNSETTLED" for f in result.findings)


def _absent_heads(surfaces: dict[str, Any], result: Readiness) -> set[str]:
    """The heads whose required checks read absent: each stack member's own, or the single PR's."""
    if result.stack_number is not None:
        return {m.head_sha for m in result.members if m.result and {f.code for f in m.result.findings} & _ABSENCES}
    if {f.code for f in result.findings} & _ABSENCES:
        return {str(surfaces.get("head_sha") or "")}
    return set()


def _wait_for_verdict(
    pr_number: int,
    repo: str | None,
    *,
    timeout_s: float,
    interval_s: float,
    absent_grace_s: float = 300.0,
    clock: Any = None,
    sleep: Any = None,
) -> tuple[dict[str, Any], Readiness] | int:
    """Poll `_fetch` + `evaluate` until `still_waiting` is False or the timeout passes.

    Returns the last surfaces and verdict, or TOOL_ERROR after three read errors in a row (or a
    timeout with no successful read). ``clock``/``sleep`` are injectable so tests do not wait.
    """
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    deadline = clock() + timeout_s
    errors_in_a_row = 0
    last: tuple[dict[str, Any], Readiness] | None = None
    absent_since: dict[str, float] = {}  # head -> first time it showed an absence (per member head)
    while True:
        try:
            surfaces = _fetch(pr_number, repo)
        except _FETCH_ERRORS as exc:
            errors_in_a_row += 1
            print(f"wait: could not read PR state ({exc}); retry {errors_in_a_row}", file=sys.stderr)
            if errors_in_a_row >= _WAIT_MAX_CONSECUTIVE_ERRORS:
                print(f"error: could not read PR state {errors_in_a_row} times in a row", file=sys.stderr)
                return TOOL_ERROR
        else:
            errors_in_a_row = 0
            result = verdict(surfaces)
            last = (surfaces, result)
            now = clock()
            absent_since = {head: absent_since.get(head, now) for head in _absent_heads(surfaces, result)}
            absence_is_final = bool(absent_since) and all(now - t >= absent_grace_s for t in absent_since.values())
            if not still_waiting(result, absence_is_final=absence_is_final):
                return last
            pending = sorted(f.code for f in result.findings if f.severity == "UNSETTLED" or f.code in _ABSENCES)
            print(f"wait: still in flight ({', '.join(pending)})", file=sys.stderr)
        if clock() >= deadline:
            if last is None:
                print("error: timed out without one successful read of the PR", file=sys.stderr)
                return TOOL_ERROR
            surfaces, result = last
            blocking = sorted({f.code for f in result.findings if f.severity == "BLOCKING"})
            note = f"; it already shows BLOCKING {', '.join(blocking)}" if blocking else ""
            print(f"wait: timed out; reporting the last snapshot as unsettled{note}", file=sys.stderr)
            # A timeout is never a verdict: report it as unsettled even if the last read was BLOCKED.
            return surfaces, dataclasses.replace(result, exit_code=UNSETTLED)
        sleep(interval_s)


def _non_negative(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report every surface gating a PR's merge.")
    parser.add_argument("pr", type=int, help="PR number")
    parser.add_argument("--repo", default=None, help="owner/name (defaults to the current repo)")
    parser.add_argument("--wait", action="store_true", help="poll until nothing is in flight, then report")
    parser.add_argument("--timeout", type=_non_negative, default=60.0, help="--wait: give up after this many minutes")
    parser.add_argument("--interval", type=_non_negative, default=90.0, help="--wait: seconds between reads")
    args = parser.parse_args(argv)

    if args.wait:
        waited = _wait_for_verdict(args.pr, args.repo, timeout_s=args.timeout * 60, interval_s=args.interval)
        if isinstance(waited, int):
            return waited
        surfaces, result = waited
    else:
        try:
            surfaces = _fetch(args.pr, args.repo)
        except _FETCH_ERRORS as exc:
            print(f"error: could not read PR state: {exc}", file=sys.stderr)
            return TOOL_ERROR
        result = verdict(surfaces)
    pr = surfaces["pr"]
    print(
        f"PR #{args.pr}: {pr.get('state')} / mergeable={pr.get('mergeable')} / {pr.get('mergeStateStatus')}"
        f" / head {pr.get('headRefOid')}"
    )
    print(result.render())
    if result.exit_code == READY and result.stack_number is not None:
        print("\nThis verdict is for the heads listed above; a later push to any of them needs a fresh run.")
    elif result.exit_code == READY and str(pr.get("state", "")).upper() == "OPEN":
        print(f"\nThis verdict is for head {pr.get('headRefOid')}; a later push needs a fresh run.")
    if result.exit_code == UNSETTLED:
        print("\nNo verdict: something is still in flight or unverified. Re-run when it settles.")
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
