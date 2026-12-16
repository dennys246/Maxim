#!/usr/bin/env python3
"""The merge gate's settings stay as committed (closes mechanization backlog M6 and D63's enforcement half).

GitHub itself refuses a merge while a required check is absent ("Expected — waiting for status"), given strict
required checks, admins enforced and no ruleset bypass. So the risk M6/D63 still carried was SETTINGS DRIFT: a removed
required check, admins un-enforced, a new ruleset, CodeQL losing a language. Owner decisions 2026-10-06: detect the
drift, don't duplicate the block. The settings are pinned in ``scripts/repo_settings_expected.json`` (a deliberate
change edits it in a reviewed PR; ``--snapshot`` rewrites it from the live state).

**Live check** (nightly job ``Repo settings (nightly)``, read by the release gate; token: ``SETTINGS_READ_TOKEN``, a
fine-grained PAT with Administration: Read-only, held in the ``settings-check`` environment limited to ``main`` so no PR
run can read it):

- ``default_branch`` is ``main`` (a ``~DEFAULT_BRANCH`` ruleset follows the default branch);
- the whole classic protection object on ``main`` (``url`` fields stripped): required contexts pinned per app,
  strict, admins enforced, reviews, signatures, linear history, force-push and deletion;
- the EFFECTIVE rules on ``main`` (``/rules/branches/main``, every ruleset that applies, globs and excludes resolved
  by GitHub) and each one's ruleset ``enforcement``;
- CodeQL default setup: state, languages, query suite;
- ``security_and_analysis`` (#1081, owner decision D3 2026-10-08): secret scanning and push protection (the only layer
  that runs BEFORE a secret is published) stay on, so neither can be switched off silently. Non-provider patterns
  are pinned DISABLED (re-pinned 2026-10-10, owner): GitHub does not offer the toggle for this repo, and
  ``scripts/lint_secrets.py`` covers those patterns on every PR, push and nightly. Any change to it is still drift.
  An absent object (token scope) is exit 2;
- the ``settings-check`` environment exists and is fenced to ``main`` (GitHub creates a missing environment UNFENCED
  the first time a job names it, so the owner creates it first and the check pins the fence);
- **the B4 fire ledger** (``b4-fire-ledger``, OB17; design: docs/plans/b4_ledger_protection_approach.md): its
  effective rules (pinned, and on EVERY run required to contain :data:`LEDGER_PROTECTION_RULES`, so a snapshot taken
  while the rule was weakened cannot pin the weakness); each applying ruleset's ``enforcement``, ``updated_at`` and,
  when GitHub returns it, ``current_user_can_bypass`` (required ``never``); its ``branch_creation`` activity
  (pinned: a later creation means the branch was deleted and re-made); and its ``force_push`` / ``branch_deletion``
  activity, each entry drift unless ``acknowledged_ledger_activity`` names its id, the fire and its consequence
  (:func:`ack_problem`; what is enforced is the record, and an acknowledgement restores no erased record). The
  activity read has a positive control: its newest entry must end at the branch head, so a blind read is exit 2, not
  a vacuous pass; a 404 on the branch itself is drift naming the deletion ("GONE"). Bypass USE on the ledger is watched like ``main``'s, below;
- **no ruleset bypass was USED on ``main``** in the last month (paginated) (``rule-suites`` with ``rule_suite_result=bypass``),
  except entries in ``acknowledged_bypasses``. The configured ``bypass_actors`` list needs Administration WRITE to
  read (adversarial pass), so the check watches for its use instead.

**Static check** (``--static``, lint job, no token): each pinned required context is the display name of exactly one
job across ``.github/workflows/*.yml``, and that job has no job-level ``if:`` (a skipped required check counts as
passing, and a second same-named job could satisfy it).

Exit 0 clean; 1 drift; 2 cannot verify (no token, a non-200 read, a missing field), except a 404 on the token's
environment or on the ledger branch, which is drift (both mean the thing is gone). Never a pass on an unreadable read.

Every read goes to ``--hostname github.com``, so ``GH_HOST`` or a gh default cannot point the check at another server.

Residuals (stated): a snapshot cannot see weaken → merge → restore inside a day, and a user-owned repo has no
audit-log API to cover it; the expected file can be weakened by a reviewed PR (this catches drift outside a PR, not
a reviewed decision), and that includes ``acknowledged_bypasses``: the admin who bypassed can acknowledge it, one
suite id per entry, in a reviewed PR; a bypass older than a month when the nightly has been red that long is missed;
CodeQL default setup analyses PRs to the default branch only; tag rulesets (``o19-markers``) are outside the pin,
since this guards the merge gate on ``main``. For the ledger: a configured but unused deploy-key or App bypass is
invisible to this token (only its use is); GitHub documents neither the activity log's retention nor the token
permission it needs, so an unreadable activity read is exit 2, and an old creation aging out shows as drift.

Regression guard: tests/unit/test_check_repo_settings.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED = REPO_ROOT / "scripts" / "repo_settings_expected.json"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
BRANCH = "main"
ENVIRONMENT = "settings-check"
BYPASS_PAGE = 100
API_HOST = "github.com"
# The B4 fire ledger (OB17). Copies, not imports, so the checker stays self-contained: a test holds them equal to
# scripts/_b4_attempts.py::LEDGER_BRANCH and scripts/_b4_block.py::LEDGER_PROTECTION_RULES.
LEDGER_BRANCH = "b4-fire-ledger"
LEDGER_REF = f"refs/heads/{LEDGER_BRANCH}"
LEDGER_PROTECTION_RULES = ("deletion", "non_fast_forward", "required_signatures")
LEDGER_ALARM_ACTIVITY = ("force_push", "branch_deletion")
ACK_CONSEQUENCES = ("fire_invalidated", "owner_exception")


class CannotVerify(Exception):
    """A read failed or a field is missing: exit 2, never a pass."""


class Unprotected(Exception):
    """GitHub says the branch has no classic protection at all: drift."""


class NotFound(CannotVerify):
    """HTTP 404. Fail-closed by default (it subclasses CannotVerify); only the environment read treats it as drift."""


def _gh(path: str, *flags: str) -> Any:
    r = subprocess.run(
        ["gh", "api", "--hostname", API_HOST, *flags, path], capture_output=True, text=True, timeout=60, check=False
    )
    if r.returncode != 0:
        if "Branch not protected" in r.stderr:
            raise Unprotected(path)
        if "(HTTP 404)" in r.stderr:
            raise NotFound(f"gh api {path}: 404")
        raise CannotVerify(f"gh api {path}: {r.stderr.strip() or r.returncode}")
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        raise CannotVerify(f"gh api {path}: unreadable JSON ({exc})") from exc


def gh_api(path: str) -> Any:
    return _gh(path)


def gh_api_pages(path: str) -> list[Any]:
    """Every page of a list endpoint, by gh's Link-header pagination (it follows ``after`` cursors too), flattened."""
    pages = _gh(path, "--paginate", "--slurp")
    if not isinstance(pages, list) or not all(isinstance(p, list) for p in pages):
        raise CannotVerify(f"gh api {path}: pages are not lists")
    return [item for page in pages for item in page]


def _strip_urls(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _strip_urls(v) for k, v in o.items() if not k.endswith("url")}
    if isinstance(o, list):
        return [_strip_urls(x) for x in o]
    return o


def _field(d: Any, key: str, where: str) -> Any:
    if not isinstance(d, dict) or key not in d:
        raise CannotVerify(f"{where}: no `{key}` in the response (token scope?)")
    return d[key]


def _rules(rules: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(rules, list):
        raise CannotVerify(f"{where}: not a list")
    if len(rules) >= 100:
        raise CannotVerify(f"{where}: a full page (100), more may follow")
    if not all(isinstance(r, dict) and isinstance(r.get("ruleset_id") or 0, int) for r in rules):
        raise CannotVerify(f"{where}: a rule that is not an object with an integer ruleset_id")
    return sorted(
        ({"type": r.get("type"), "parameters": r.get("parameters"), "ruleset_id": r.get("ruleset_id")} for r in rules),
        key=lambda r: (str(r["type"]), int(r["ruleset_id"] or 0)),
    )


def _utc(value: Any, where: str) -> str:
    """A timestamp as a UTC instant. gh sends a ``Time-Zone`` header from the caller's zone and GitHub renders some
    timestamps in it, so the raw string differs between the owner's Mac and the UTC runner for one instant."""
    try:
        return datetime.fromisoformat(str(value)).astimezone(timezone.utc).isoformat(timespec="milliseconds")
    except ValueError as exc:
        raise CannotVerify(f"{where}: unreadable timestamp {value!r}") from exc


def _bypasses(repo: str, ref: str, api: Callable[[str], Any]) -> list[dict[str, Any]]:
    suites: list[Any] = []
    for page in range(1, 101):
        batch = api(
            f"repos/{repo}/rulesets/rule-suites?ref={ref}&rule_suite_result=bypass"
            f"&time_period=month&per_page={BYPASS_PAGE}&page={page}"
        )
        if not isinstance(batch, list):
            raise CannotVerify("rule suites: not a list")
        suites.extend(batch)
        if len(batch) < BYPASS_PAGE:
            break
    else:
        raise CannotVerify("rule suites: more than 100 pages")
    return [
        {"id": s.get("id"), "actor": s.get("actor_name"), "at": s.get("pushed_at"), "sha": s.get("after_sha")}
        for s in suites
    ]


def _ledger_activity(repo: str, kind: str, pages: Callable[[str], list[Any]]) -> list[dict[str, Any]]:
    """The ledger ref's activity of one kind, every page, no ``time_period`` (all GitHub keeps). An entry for another
    ref or kind means the filter was ignored: cannot verify."""
    out = []
    for e in pages(f"repos/{repo}/activity?ref={LEDGER_REF}&activity_type={kind}&per_page=100"):
        if not isinstance(e, dict) or e.get("ref") != LEDGER_REF or e.get("activity_type") != kind:
            raise CannotVerify(f"ledger activity ({kind}): an entry for another ref or kind: {e!r:.200}")
        actor = e.get("actor")
        if not isinstance(e.get("id"), int):
            raise CannotVerify(f"ledger activity ({kind}): an entry without an integer id: {e!r:.200}")
        out.append(
            {
                "id": e["id"],
                "type": kind,
                "before": e.get("before"),
                "after": e.get("after"),
                "at": e.get("timestamp"),
                "actor": actor.get("login") if isinstance(actor, dict) else None,
            }
        )
    return sorted(out, key=lambda a: int(a["id"]))


def _activity_sees_the_head(repo: str, api: Callable[[str], Any]) -> str:
    """The activity read's positive control: its newest entry for the ledger ref must end at the branch's head. A token
    answered ``200 []`` (a blind read) would otherwise pass the force-push and deletion checks vacuously, and the
    pinned creation is a control only until it ages out of the log. The head is read again once on a mismatch, so a
    push landing between the two reads passes; a log lagging behind a push is exit 2, and the next run retries.

    Returns ``"PRESENT"``, or ``"MISSING"`` when the branch read is a 404: a deleted ledger is drift that
    :func:`ledger_problems` names, never a "cannot verify" that reads like a token problem."""

    def head() -> str:
        branch = api(f"repos/{repo}/branches/{LEDGER_BRANCH}")
        return str(_field(_field(branch, "commit", "ledger branch"), "sha", "ledger head"))

    try:
        first = head()
    except NotFound:
        return "MISSING"
    newest = api(f"repos/{repo}/activity?ref={LEDGER_REF}&per_page=1")
    if not isinstance(newest, list) or not newest or not isinstance(newest[0], dict):
        raise CannotVerify("ledger activity: no entry at all for the ledger ref (a blind read?)")
    ref, after = newest[0].get("ref"), newest[0].get("after")
    second = first if ref != LEDGER_REF or after == first else head()  # one re-read: a push between the reads
    if ref != LEDGER_REF or after not in (first, second):
        raise CannotVerify(
            f"ledger activity: the newest entry ({ref} -> {after}) does not end at the branch head "
            f"{first if second == first else f'{first}, then {second}'} (a blind, filtered or lagging read)"
        )
    return "PRESENT"


def _observe_ledger(repo: str, api: Callable[[str], Any], pages: Callable[[str], list[Any]]) -> dict[str, Any]:
    rules = _rules(api(f"repos/{repo}/rules/branches/{LEDGER_BRANCH}?per_page=100"), "ledger effective rules")
    rulesets = {}
    for rid in sorted({r["ruleset_id"] for r in rules}, key=lambda x: int(x or 0)):
        if not rid:
            raise CannotVerify("ledger effective rules: a rule without a ruleset_id")
        obj = api(f"repos/{repo}/rulesets/{rid}")
        rulesets[str(rid)] = {
            "enforcement": _field(obj, "enforcement", f"ruleset {rid}"),
            "updated_at": _utc(_field(obj, "updated_at", f"ruleset {rid}"), f"ruleset {rid}"),
            # Returned to some tokens only: its absence is pinned too, and printed, never skipped silently.
            "current_user_can_bypass": obj.get("current_user_can_bypass", "ABSENT"),
        }
    branch = _activity_sees_the_head(repo, api)
    return {
        "ledger_branch": branch,
        "ledger_effective_rules": rules,
        "ledger_rulesets": rulesets,
        "ledger_creations": _ledger_activity(repo, "branch_creation", pages),
        "ledger_alarms": [a for kind in LEDGER_ALARM_ACTIVITY for a in _ledger_activity(repo, kind, pages)],
        "ledger_bypasses": _bypasses(repo, LEDGER_REF, api),
    }


def observe(
    repo: str, api: Callable[[str], Any] = gh_api, pages: Callable[[str], list[Any]] = gh_api_pages
) -> dict[str, Any]:
    """The live settings, normalised for comparison. Raises CannotVerify on any unreadable part."""
    repo_obj = api(f"repos/{repo}")
    out: dict[str, Any] = {"default_branch": _field(repo_obj, "default_branch", "repo")}
    # GitHub omits (or nulls) this object for a token without admin read: that is "cannot verify", never a pass.
    security = _field(repo_obj, "security_and_analysis", "repo")
    if not isinstance(security, dict):
        raise CannotVerify("repo: `security_and_analysis` is not an object (token scope?)")
    out["security_and_analysis"] = security
    try:
        out["protection"] = _strip_urls(api(f"repos/{repo}/branches/{BRANCH}/protection"))
    except Unprotected:
        out["protection"] = "UNPROTECTED"
    out["effective_rules"] = _rules(api(f"repos/{repo}/rules/branches/{BRANCH}?per_page=100"), "effective rules")
    out["ruleset_enforcement"] = {
        str(rid): _field(api(f"repos/{repo}/rulesets/{rid}"), "enforcement", f"ruleset {rid}")
        for rid in sorted({r["ruleset_id"] for r in out["effective_rules"] if r["ruleset_id"]})
    }
    setup = api(f"repos/{repo}/code-scanning/default-setup")
    out["codeql_default_setup"] = {
        "state": _field(setup, "state", "code-scanning default setup"),
        "languages": sorted(_field(setup, "languages", "code-scanning default setup") or []),
        "query_suite": _field(setup, "query_suite", "code-scanning default setup"),
    }
    out["token_environment"] = _environment_fence(repo, api)
    out["bypasses"] = _bypasses(repo, f"refs/heads/{BRANCH}", api)
    out.update(_observe_ledger(repo, api, pages))
    return out


def _environment_fence(repo: str, api: Callable[[str], Any]) -> Any:
    """The token's environment and its deployment-branch fence. GitHub auto-creates a missing environment, UNFENCED, the
    first time a job references it, so a missing or unfenced environment is drift, not "cannot verify"."""
    try:
        env = api(f"repos/{repo}/environments/{ENVIRONMENT}")
    except NotFound:
        return "MISSING"
    policy = _field(env, "deployment_branch_policy", f"environment {ENVIRONMENT}")
    fence: dict[str, Any] = {"deployment_branch_policy": policy}
    if isinstance(policy, dict) and policy.get("custom_branch_policies"):
        listed = api(f"repos/{repo}/environments/{ENVIRONMENT}/deployment-branch-policies?per_page=100")
        fence["branch_policies"] = sorted(
            (
                {"name": b.get("name"), "type": b.get("type")}
                for b in _field(listed, "branch_policies", "branch policies")
            ),
            key=lambda b: (str(b["type"]), str(b["name"])),
        )
    return fence


PINNED = (
    "default_branch",
    "protection",
    "effective_rules",
    "ruleset_enforcement",
    "codeql_default_setup",
    "token_environment",
    "security_and_analysis",
    "ledger_effective_rules",
    "ledger_rulesets",
    "ledger_creations",
)


def _diff(key: str, exp: Any, obs: Any) -> list[str]:
    """Field by field through dicts, so a key GitHub adds or drops is named, not buried in a whole-object dump."""
    if isinstance(exp, dict) and isinstance(obs, dict):
        out = []
        for k in sorted(set(exp) | set(obs)):
            if k not in exp:
                out.append(
                    f"{key}.{k} drifted: a NEW GitHub field (review it, then pin it): {json.dumps(obs[k], sort_keys=True)}"
                )
            elif k not in obs:
                out.append(f"{key}.{k} drifted: the field is GONE (expected {json.dumps(exp[k], sort_keys=True)})")
            else:
                out.extend(_diff(f"{key}.{k}", exp[k], obs[k]))
        return out
    if exp == obs:
        return []
    return [
        f"{key} drifted:\n    expected {json.dumps(exp, sort_keys=True)}\n    observed {json.dumps(obs, sort_keys=True)}"
    ]


def ledger_problems(observed: dict[str, Any]) -> list[str]:
    """The ledger's protection, required on every run whatever the expected file pins (a snapshot taken while the rule
    was weakened must not pin the weakness)."""
    have = {r["type"] for r in observed["ledger_effective_rules"]}
    missing = [t for t in LEDGER_PROTECTION_RULES if t not in have]
    out = [f"{LEDGER_BRANCH} lacks the active rule(s) {missing} (OB17)"] if missing else []
    if observed["ledger_branch"] == "MISSING":
        out.append(f"{LEDGER_BRANCH} is GONE (the branch read is a 404): every record on it is in question (OB17)")
    for rid, rs in observed["ledger_rulesets"].items():
        if rs["current_user_can_bypass"] not in ("never", "ABSENT"):
            out.append(
                f"ruleset {rid} on {LEDGER_BRANCH}: current_user_can_bypass is {rs['current_user_can_bypass']!r}"
            )
    return out


def ack_problem(ack: dict[str, Any], root: Path = REPO_ROOT) -> str | None:
    """Why an ``acknowledged_ledger_activity`` entry does not count, or None. It names the fire it concerns
    (``fire_id``, or ``"all"``) and a consequence: ``fire_invalidated``, or ``owner_exception`` whose ``exception``
    is a committed JSON file in this checkout. What it enforces is the RECORD: nothing yet makes the analyzer refuse
    an invalidated fire (owed with prereq 7's evidence-entry spec, before the first fire)."""
    if not str(ack.get("fire_id") or "").strip():
        return "it names no fire_id"
    consequence = ack.get("consequence")
    if consequence not in ACK_CONSEQUENCES:
        return f"its consequence is not one of {ACK_CONSEQUENCES}"
    if consequence == "owner_exception":
        rel = str(ack.get("exception") or "")
        path = (root / rel).resolve()
        if not rel or not path.is_relative_to(root.resolve()) or not path.is_file():
            return f"its exception {rel!r} is not a file in this checkout"
        try:
            exception = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return f"its exception {rel!r} is not readable JSON"
        # Machine-readable and about THIS activity and fire, so an unrelated JSON file cannot stand in for it. A local
        # run would accept an untracked file; the nightly's checkout holds tracked files only.
        if (
            not isinstance(exception, dict)
            or str(exception.get("activity_id")) != str(ack.get("id"))
            or exception.get("fire_id") != ack.get("fire_id")
        ):
            return f"its exception {rel!r} does not name activity_id {ack.get('id')} and fire_id {ack.get('fire_id')!r}"
    return None


def compare(expected: dict[str, Any], observed: dict[str, Any]) -> list[str]:
    out = []
    for key in PINNED:
        out.extend(_diff(key, expected.get(key), observed.get(key)))
    acked = {str(a.get("id")) for a in expected.get("acknowledged_bypasses", []) if isinstance(a, dict)}
    for where, key in ((BRANCH, "bypasses"), (LEDGER_BRANCH, "ledger_bypasses")):
        for b in observed.get(key, []):
            if str(b["id"]) not in acked:
                out.append(
                    f"a ruleset was BYPASSED on {where}: suite {b['id']} by {b['actor']} at {b['at']} ({b['sha']})"
                )
    out.extend(ledger_problems(observed))
    acks = {str(a.get("id")): a for a in expected.get("acknowledged_ledger_activity", []) if isinstance(a, dict)}
    for a in observed.get("ledger_alarms", []):
        ack = acks.get(str(a["id"]))
        why = "unacknowledged" if ack is None else ack_problem(ack, REPO_ROOT)
        if why is not None:
            why = why if ack is None else f"acknowledgement refused: {why}"
            out.append(
                f"{LEDGER_BRANCH} saw a {a['type']} ({why}): activity {a['id']} by {a['actor']} at {a['at']}, "
                f"{a['before']} -> {a['after']}. Records may be erased: the fire is invalidated or needs an owner exception"
            )
    return out


def static_problems(contexts: list[str], workflows: Path = WORKFLOWS) -> list[str]:
    """Each required context is exactly one job's display name, and that job cannot be skipped by a job-level `if:`."""
    jobs: list[tuple[str, str, dict]] = []
    for wf in sorted(workflows.glob("*.y*ml")):
        doc = yaml.safe_load(wf.read_text(encoding="utf-8")) or {}
        for jid, job in (doc.get("jobs") or {}).items():
            if isinstance(job, dict):
                jobs.append((wf.name, jid, job))
    out = []
    for ctx in contexts:
        hits = [(wf, jid, job) for wf, jid, job in jobs if str(job.get("name", jid)) == ctx]
        if len(hits) != 1:
            out.append(
                f"required check {ctx!r} is the name of {len(hits)} jobs (must be exactly one): {hits and [h[:2] for h in hits]}"
            )
            continue
        wf, jid, job = hits[0]
        if "if" in job:
            out.append(f"required check {ctx!r} ({wf}::{jid}) has a job-level `if:`: a skipped required check passes")
        for dep in _skippable_needs(wf, jid, jobs):
            out.append(
                f"required check {ctx!r} ({wf}::{jid}) needs {dep}, which has a job-level `if:`: skipped with it"
            )
        if job.get("strategy", {}).get("matrix") if isinstance(job.get("strategy"), dict) else False:
            out.append(f"required check {ctx!r} ({wf}::{jid}) is a matrix job: its check names carry the matrix values")
    return out


def _skippable_needs(wf: str, jid: str, jobs: list[tuple[str, str, dict]]) -> list[str]:
    """Every job the given one transitively `needs:` that has a job-level `if:` (a skipped need skips the dependant)."""
    same = {j: job for w, j, job in jobs if w == wf}
    seen: set[str] = set()
    stack = [jid]
    out = []
    while stack:
        needs = same.get(stack.pop(), {}).get("needs") or []
        for dep in [needs] if isinstance(needs, str) else needs:
            if dep in seen:
                continue
            seen.add(dep)
            if "if" in same.get(dep, {}):
                out.append(dep)
            stack.append(dep)
    return sorted(out)


def _expected() -> dict[str, Any]:
    return json.loads(EXPECTED.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    repo = os.environ.get("GITHUB_REPOSITORY", "dennys246/Maxim")
    try:
        expected = _expected()
        contexts = list(expected["protection"]["required_status_checks"]["contexts"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {EXPECTED.name} unreadable: {exc}", file=sys.stderr)
        return 2
    if argv == ["--static"]:
        problems = static_problems(contexts)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print(f"repo settings (static): {len(contexts)} required checks, {len(problems)} problem(s)")
        return 1 if problems else 0
    if not os.environ.get("GH_TOKEN"):
        print(
            "ERROR: no GH_TOKEN: the settings check needs SETTINGS_READ_TOKEN (fine-grained PAT, Administration: "
            "Read-only, this repo only) in the `settings-check` environment. Cannot verify, so this is not a pass.",
            file=sys.stderr,
        )
        return 2
    try:
        observed = observe(repo)
    except CannotVerify as exc:
        print(f"ERROR: cannot verify the repo settings: {exc}", file=sys.stderr)
        return 2
    if argv == ["--snapshot"]:
        weak = ledger_problems(observed)
        if weak:
            print(f"ERROR: refusing to pin a weakened ledger: {weak}", file=sys.stderr)
            return 1
        snap = {k: observed[k] for k in PINNED}
        snap["acknowledged_bypasses"] = expected.get("acknowledged_bypasses", [])
        snap["acknowledged_ledger_activity"] = expected.get("acknowledged_ledger_activity", [])
        EXPECTED.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {EXPECTED.relative_to(REPO_ROOT)}: review the diff before committing")
        return 0
    problems = compare(expected, observed) + static_problems(contexts)
    if problems:
        print(
            "repo settings DRIFTED (a deliberate change edits scripts/repo_settings_expected.json in a PR):",
            file=sys.stderr,
        )
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print(
        f"repo settings: as committed ({len(contexts)} required checks, {len(observed['effective_rules'])} rules on {BRANCH})"
    )
    print(_ledger_summary(observed))
    return 0


def _ledger_summary(observed: dict[str, Any]) -> str:
    """Which bypass reading applies, stated every run: pinned ``never``, or absent and covered by watching use only."""
    cases = {rid: rs["current_user_can_bypass"] for rid, rs in observed["ledger_rulesets"].items()}
    how = ", ".join(
        f"ruleset {rid}: " + ("bypass pinned `never`" if v == "never" else "bypass field absent, use watched only")
        for rid, v in sorted(cases.items())
    )
    return f"{LEDGER_BRANCH}: {len(observed['ledger_effective_rules'])} rules; {how}"


if __name__ == "__main__":
    sys.exit(main())
