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
  activity, each entry drift unless ``acknowledged_ledger_activity`` names its id, the fire (``all`` or a ``b4_`` fire
  id), the activity's exact time (``at``) and its consequence (:func:`ack_problem`; what is enforced is the record, and
  an acknowledgement restores no erased record; B4's analyzer refuses every fire an ack names, whatever the
  consequence, owner 2026-12-17). The
  activity read has a positive control: its newest entry must end at the branch head, so a blind read is exit 2, not
  a vacuous pass; a 404 on the branch itself is drift naming the deletion ("GONE"). Bypass USE on the ledger is watched like ``main``'s, below;
- **no ruleset bypass was USED on ``main``** in the last month (paginated) (``rule-suites`` with ``rule_suite_result=bypass``),
  except entries in ``acknowledged_bypasses``, each naming the bypassed ref and its exact time (``ref``, ``at``;
  :func:`bypass_ack_problem`). The configured ``bypass_actors`` list needs Administration WRITE to
  read (adversarial pass), so the check watches for its use instead.

**Static check** (``--static``, lint job, no token): each pinned required context is the display name of exactly one
job across ``.github/workflows/*.yml``, and that job has no job-level ``if:`` (a skipped required check counts as
passing, and a second same-named job could satisfy it). Every committed ack is well formed, and an ack that can refuse
a B4 fire (a ledger-activity ack, or a bypass ack on the ledger ref) is APPEND-ONLY against the merge-base with
``origin/main`` (:func:`ack_removal_problems`), so no PR can delete the ack that refused a fire and re-run its analysis
(B4 prereq 7, ``docs/plans/b4_prereq7_evidence_approach.md`` §10). The PR run is that gate: a local run compares with the
local ``origin/main`` (stale until fetched), and a push to ``main`` compares the file with itself. Residual, stated: the
PR runs its own copy of this checker, so a PR that edits the checker can weaken the check it is judged by; review
(and the branch rules on ``main``) is what stands there.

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
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: _child_env (#1593)
from _child_env import child_env  # noqa: E402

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
# The repo whose settings and ledger this checks. The nightly may read it from GITHUB_REPOSITORY; the B4 analyzer
# reads only this one, so an environment value can never point its live activity read at another repo.
CANONICAL_REPO = "dennys246/Maxim"
LEDGER_PROTECTION_RULES = ("deletion", "non_fast_forward", "required_signatures")
LEDGER_ALARM_ACTIVITY = ("force_push", "branch_deletion")
ACK_CONSEQUENCES = ("fire_invalidated", "owner_exception")
# A fire id, copied from scripts/_b4_fence.py::_FIRE_ID (a test holds them equal). An ack names one fire or "all"; a
# typo'd id would match no fire and silently acknowledge nothing (B4 prereq 7 design round 1, D1).
FIRE_ID_RE = re.compile(r"b4_[A-Za-z0-9._-]{1,60}")


class CannotVerify(Exception):
    """A read failed or a field is missing: exit 2, never a pass."""


class Unprotected(Exception):
    """GitHub says the branch has no classic protection at all: drift."""


class NotFound(CannotVerify):
    """HTTP 404. Fail-closed by default (it subclasses CannotVerify); only the environment read treats it as drift."""


def _gh_stdout(path: str, *flags: str) -> str:
    r = subprocess.run(
        ["gh", "api", "--hostname", API_HOST, *flags, path],
        env=child_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if r.returncode != 0:
        if "Branch not protected" in r.stderr:
            raise Unprotected(path)
        if "(HTTP 404)" in r.stderr:
            raise NotFound(f"gh api {path}: 404")
        raise CannotVerify(f"gh api {path}: {r.stderr.strip() or r.returncode}")
    return r.stdout


def _json(text: str, path: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CannotVerify(f"gh api {path}: unreadable JSON ({exc})") from exc


def _gh(path: str, *flags: str) -> Any:
    return _json(_gh_stdout(path, *flags), path)


def gh_api(path: str) -> Any:
    return _gh(path)


def gh_api_pages(path: str) -> list[Any]:
    """Every page of a list endpoint, by gh's Link-header pagination (it follows ``after`` cursors too), flattened."""
    pages = _gh(path, "--paginate", "--slurp")
    if not isinstance(pages, list) or not all(isinstance(p, list) for p in pages):
        raise CannotVerify(f"gh api {path}: pages are not lists")
    return [item for page in pages for item in page]


def gh_api_dated(path: str) -> tuple[Any, float]:
    """One read with its response headers (``gh api -i``): the JSON body and the ``Date`` header as epoch seconds.
    The header is GitHub's clock, so a read time stamped from it does not depend on the reader's local clock. No
    ``Date`` header, or one that is not an RFC 7231 date with a zone, is cannot verify."""
    raw = _gh_stdout(path, "-i")
    parts = re.split(r"\r?\n\r?\n", raw, maxsplit=1)
    if len(parts) != 2:
        raise CannotVerify(f"gh api -i {path}: no blank line between the headers and the body")
    dates = [
        v.strip()
        for n, c, v in (ln.partition(":") for ln in parts[0].splitlines())
        if c and n.strip().lower() == "date"
    ]
    if len(dates) != 1:
        raise CannotVerify(f"gh api -i {path}: {len(dates)} Date headers, expected one")
    try:
        when = parsedate_to_datetime(dates[0])
    except (TypeError, ValueError) as exc:
        raise CannotVerify(f"gh api -i {path}: unreadable Date header {dates[0]!r}") from exc
    if when.tzinfo is None:
        raise CannotVerify(f"gh api -i {path}: a Date header without a zone {dates[0]!r}")
    return _json(parts[1], path), when.timestamp()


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


def _activity_entries(entries: list[Any], kind: str | None) -> list[dict[str, Any]]:
    """Ledger-ref activity entries, normalised and sorted by id. ``kind`` None reads every kind. An entry for another
    ref (or, with ``kind``, another kind) means the filter was ignored: cannot verify."""
    label = kind or "all kinds"
    out = []
    for e in entries:
        if not isinstance(e, dict) or e.get("ref") != LEDGER_REF or kind not in (None, e.get("activity_type")):
            raise CannotVerify(f"ledger activity ({label}): an entry for another ref or kind: {e!r:.200}")
        actor = e.get("actor")
        if not isinstance(e.get("id"), int):
            raise CannotVerify(f"ledger activity ({label}): an entry without an integer id: {e!r:.200}")
        if not isinstance(e.get("activity_type"), str):
            raise CannotVerify(f"ledger activity ({label}): an entry without an activity type: {e!r:.200}")
        out.append(
            {
                "id": e["id"],
                "type": e["activity_type"],
                "before": e.get("before"),
                "after": e.get("after"),
                "at": e.get("timestamp"),
                "actor": actor.get("login") if isinstance(actor, dict) else None,
            }
        )
    return sorted(out, key=lambda a: int(a["id"]))


def _ledger_activity(repo: str, kind: str, pages: Callable[[str], list[Any]]) -> list[dict[str, Any]]:
    """The ledger ref's activity of one kind, every page, no ``time_period`` (all GitHub keeps)."""
    return _activity_entries(pages(f"repos/{repo}/activity?ref={LEDGER_REF}&activity_type={kind}&per_page=100"), kind)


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


# The B4 window cap, copied from scripts/_evidence_b4.py::WINDOW_MAX_S (a test holds them equal; this checker stays
# free of the evidence modules' imports). It is the shortest month, inside the bypass read's ``time_period=month``.
B4_WINDOW_MAX_S = 28 * 86400
ZERO_SHA = "0" * 40


def _instant(value: Any, where: str) -> float:
    """An ISO time WITH an explicit offset (or ``Z``) as epoch seconds; anything else is cannot verify."""
    text = str(value)
    try:
        parsed = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError as exc:
        raise CannotVerify(f"{where}: unreadable timestamp {value!r}") from exc
    if parsed.tzinfo is None:
        raise CannotVerify(f"{where}: a timestamp without an offset {value!r}")
    return parsed.timestamp()


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds")


def _first_push(
    activity: list[dict[str, Any]], first_ledger_commit: str, is_ancestor: Callable[[str, str], bool]
) -> tuple[dict[str, Any] | None, str | None]:
    """The positive control: the one ``push`` entry whose ``before..after`` range holds the fire's first ledger commit
    (an ancestor-or-equal of ``after``, and not of ``before`` unless ``before`` is the zero sha). Returns the entry, or
    None and the problem."""
    hits = []
    for e in activity:
        before, after = e["before"], e["after"]
        if e["type"] != "push" or not isinstance(after, str) or not isinstance(before, str):
            continue
        if is_ancestor(first_ledger_commit, after) and (
            before == ZERO_SHA or not is_ancestor(first_ledger_commit, before)
        ):
            hits.append(e)
    if len(hits) == 1:
        return hits[0], None
    if not hits:
        return (
            None,
            f"no push activity entry on {LEDGER_REF} carries the fire's first ledger commit {first_ledger_commit}",
        )
    return None, f"{len(hits)} push activity entries (ids {[e['id'] for e in hits]}) each carry {first_ledger_commit}"


def b4_activity_read(
    *,
    repo: str,
    first_ledger_commit: str,
    earliest_block_utc: float,
    is_ancestor: Callable[[str, str], bool],
    api: Callable[[str], Any] = gh_api,
    pages: Callable[[str], list[Any]] = gh_api_pages,
    dated: Callable[[str], tuple[Any, float]] = gh_api_dated,
) -> dict[str, Any]:
    """The B4 analyzer's live activity read for one fire (approach note §14.6 step 3; §2 layer 1; §11.3).

    Reads, in order: ``_activity_sees_the_head`` (must be ``PRESENT``); the ledger branch with its ``Date`` header
    (the head id and the read time, GitHub's clock, never the local one); then ONE unfiltered, fully paginated read
    of the ledger ref's activity (no ``activity_type``, no ``time_period``), so every entry up to the read time is in
    it; then the live bypass read on the ledger ref (``_bypasses``: ``time_period=month``, GitHub's last month, which
    covers any window this function accepts, since the window ends at the read and is at most 28 days long).

    Returns ``{"window": {"start", "end"}, "activity_head", "read_at", "non_push", "bypasses", "problems"}``:

    - ``window``: ISO UTC with an offset. ``start`` = min(the positive-control push's time, ``earliest_block_utc``);
      ``end`` = ``read_at``. None when the positive control is missing or the ledger is MISSING.
    - ``activity_head``: the ledger head sha from the branches read; ``read_at``: its ``Date`` header as ISO UTC.
      These two are the verdict's activity stamp (§13.4 N1, §14.6). None only when the ledger is MISSING.
    - ``non_push``: every non-``push`` activity entry at or after ``start`` (every one, when there is no start);
      ``bypasses``: every bypass entry at or after ``start`` (every one, when there is no start). Both are returned,
      not judged: the analyzer refuses each one that the committed acks do not name. Entries after ``end`` are kept
      (a strict superset of the window); their ``at`` is normalised to ISO UTC.
    - ``problems``: why the read cannot back a verdict (the analyzer refuses on any); empty when it can.

    Raises :class:`CannotVerify` (no gh auth, any gh failure, an unreadable or undatable entry) and whatever
    ``is_ancestor`` raises: no verdict, never a default. ``earliest_block_utc`` must be a finite number."""
    if isinstance(earliest_block_utc, bool) or not isinstance(earliest_block_utc, (int, float)):
        raise TypeError(f"earliest_block_utc must be epoch seconds, got {earliest_block_utc!r}")
    if earliest_block_utc != earliest_block_utc or earliest_block_utc in (float("inf"), float("-inf")):
        raise ValueError(f"earliest_block_utc must be finite, got {earliest_block_utc!r}")
    out: dict[str, Any] = {
        "window": None,
        "activity_head": None,
        "read_at": None,
        "non_push": [],
        "bypasses": [],
        "problems": [],
    }
    if _activity_sees_the_head(repo, api) != "PRESENT":
        out["problems"].append(f"the ledger branch {LEDGER_BRANCH} is MISSING (deleted?)")
        return out
    branch, read_at = dated(f"repos/{repo}/branches/{LEDGER_BRANCH}")
    head = str(_field(_field(branch, "commit", "ledger branch"), "sha", "ledger head"))
    out["activity_head"], out["read_at"] = head, _iso(read_at)
    activity = _activity_entries(pages(f"repos/{repo}/activity?ref={LEDGER_REF}&per_page=100"), None)
    for e in activity:
        e["at"] = _iso(_instant(e["at"], f"ledger activity {e['id']}"))
    bypasses = [
        {**b, "at": _iso(_instant(b["at"], f"ledger bypass {b['id']}"))} for b in _bypasses(repo, LEDGER_REF, api)
    ]
    if not any(e["after"] == head for e in activity):
        out["problems"].append(f"the activity read has no entry ending at the ledger head {head}")
    control, problem = _first_push(activity, first_ledger_commit, is_ancestor)
    start: float | None = None
    if control is None:
        out["problems"].append(str(problem))
    else:
        # Stamp first, then judge the stamped strings, so the cap holds on exactly what the gate will re-read.
        window = {"start": _iso(min(_instant(control["at"], "push"), float(earliest_block_utc))), "end": _iso(read_at)}
        start, end = _instant(window["start"], "window start"), _instant(window["end"], "window end")
        out["window"] = window
        if end < start:
            out["problems"].append(f"the window ends ({window['end']}) before it starts ({window['start']})")
        elif end - start > B4_WINDOW_MAX_S:
            out["problems"].append(
                f"the window {window['start']} .. {window['end']} is longer than {B4_WINDOW_MAX_S // 86400} days"
            )
    out["non_push"] = [e for e in activity if e["type"] != "push" and (start is None or _instant(e["at"], "") >= start)]
    out["bypasses"] = [b for b in bypasses if start is None or _instant(b["at"], "") >= start]
    return out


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


def _ack_id_and_time_problem(ack: dict[str, Any]) -> str | None:
    """An ack's ``id`` is an int (never a bool, a float or a string: ``77.0 == 77`` would let an edit pass the
    append-only check while matching no observed id) and its ``at`` is an ISO string WITH an explicit offset (a naive
    or date-only time is read in the reading machine's zone, so the nightly and an analyzer on a laptop would place
    the ack hours apart). #1982 fold review, items 2 and 3."""
    if type(ack.get("id")) is not int:
        return f"its id {ack.get('id')!r} is not an integer"
    at = ack.get("at")
    if not isinstance(at, str):
        return f"its at {at!r} is not an ISO timestamp string"
    try:  # a trailing Z is UTC; Python 3.10's fromisoformat does not read it
        parsed = datetime.fromisoformat(at[:-1] + "+00:00" if at.endswith("Z") else at)
    except ValueError:
        return f"its at {at!r} is not a timestamp"
    if parsed.tzinfo is None:
        return f"its at {at!r} has no explicit UTC offset"
    return None


def ack_problem(
    ack: dict[str, Any],
    root: Path = REPO_ROOT,
    activity: dict[str, Any] | None = None,
    *,
    read_file: Callable[[str], bytes | None] | None = None,
) -> str | None:
    """Why an ``acknowledged_ledger_activity`` entry does not count, or None.

    It names the fire it concerns (``fire_id``: ``"all"`` or a ``b4_`` fire id), the activity's time (``at``) and a
    consequence: ``fire_invalidated``, or ``owner_exception`` whose ``exception`` is a committed JSON file in this
    checkout. ``at`` bounds the ack to the fires whose window holds it, so a stale ``all`` cannot refuse every later
    fire; given the observed ``activity``, it must equal that entry's timestamp, so a hand-copied time cannot move an
    ack out of a fire's window (B4 prereq 7, design round 2, N-6). B4's analyzer refuses EVERY fire an ack names,
    whatever its consequence (owner, 2026-12-17): an exception silences this alarm, it never makes the fire count.
    """
    fire = ack.get("fire_id")
    if not isinstance(fire, str) or not (fire == "all" or FIRE_ID_RE.fullmatch(fire)):
        return f"its fire_id {fire!r} is neither 'all' nor a b4_ fire id"
    if (why := _ack_id_and_time_problem(ack)) is not None:
        return why
    at = _utc(ack["at"], "ack at")
    if activity is not None and at != _utc(activity.get("at"), "activity at"):
        return f"its at {ack.get('at')!r} is not the activity's time {activity.get('at')!r}"
    consequence = ack.get("consequence")
    if consequence not in ACK_CONSEQUENCES:
        return f"its consequence is not one of {ACK_CONSEQUENCES}"
    if consequence == "owner_exception":
        rel = str(ack.get("exception") or "")
        if read_file is not None:  # B4's analyzer: the file as committed where it read the acks, not on disk
            raw = read_file(rel) if rel and not rel.startswith("/") and ".." not in Path(rel).parts else None
            if raw is None:
                return f"its exception {rel!r} is not a file at the acks commit"
            try:
                exception = json.loads(raw.decode("utf-8"))
            except ValueError:
                return f"its exception {rel!r} is not readable JSON"
        else:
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


def bypass_ack_problem(ack: dict[str, Any], ref: str | None = None, bypass: dict[str, Any] | None = None) -> str | None:
    """Why an ``acknowledged_bypasses`` entry does not count, or None. It names the ref it was on and the bypass's
    time (``at``), so a bypass acked on ``main`` never reads as one on the ledger, and B4's analyzer can date a ledger
    bypass into a fire's window (design round 2, N-6). Given the observed ``bypass``, both must match it."""
    if ack.get("ref") not in (f"refs/heads/{BRANCH}", LEDGER_REF):
        return f"its ref {ack.get('ref')!r} is neither refs/heads/{BRANCH} nor {LEDGER_REF}"
    if (why := _ack_id_and_time_problem(ack)) is not None:
        return why
    at = _utc(ack["at"], "bypass ack at")
    if ref is not None and ack.get("ref") != ref:
        return f"it is for {ack.get('ref')!r}, not {ref!r}"
    if bypass is not None and at != _utc(bypass.get("at"), "bypass at"):
        return f"its at {ack.get('at')!r} is not the bypass's time {bypass.get('at')!r}"
    return None


def _correction_problems(acks: list[dict[str, Any]]) -> list[str]:
    """Ids are unique, except that an ack may carry ONE correction: a later entry with ``"supersedes": <its id>`` and
    the same ``id`` that differs from it only in ``at``. Append-only forbids editing a merged ack, so without this a
    mistyped ``at`` would leave the nightly red for good (#1982 fold review 2). The correction can only refuse MORE:
    B4's analyzer refuses the fires in the windows of both times (prereq 7 approach note §2)."""
    out = []
    by_id: dict[str, list[dict[str, Any]]] = {}
    for a in acks:
        by_id.setdefault(json.dumps(a.get("id")), []).append(a)
    for key, group in sorted(by_id.items()):
        originals = [a for a in group if "supersedes" not in a]
        fixes = [a for a in group if "supersedes" in a]
        if len(originals) != 1 or len(fixes) > 1:
            out.append(f"id {key}: {len(originals)} original(s) and {len(fixes)} correction(s); one of each at most")
            continue
        for fix in fixes:
            same = {k: v for k, v in fix.items() if k not in ("at", "supersedes")}
            orig = {k: v for k, v in originals[0].items() if k != "at"}
            if json.dumps(fix["supersedes"]) != key or json.dumps(same, sort_keys=True) != json.dumps(
                orig, sort_keys=True
            ):
                out.append(f"id {key}: a correction must name its own id in supersedes and change only at")
    return out


def effective_acks(acks: list[Any]) -> dict[str, dict[str, Any]]:
    """The ack each id resolves to: its correction when it has one, else itself."""
    out: dict[str, dict[str, Any]] = {}
    for a in acks:
        if isinstance(a, dict) and ("supersedes" in a or str(a.get("id")) not in out):
            out[str(a.get("id"))] = a
    return out


def _refuses_fires(ack: dict[str, Any], kind: str) -> bool:
    """Whether an ack can refuse a B4 fire, so it is append-only (design round 2, N-3)."""
    if kind == "acknowledged_bypasses":
        return ack.get("ref") == LEDGER_REF
    fire = ack.get("fire_id")
    return isinstance(fire, str) and (fire == "all" or bool(FIRE_ID_RE.fullmatch(fire)))


def ack_format_problems(expected: dict[str, Any]) -> list[str]:
    """Every committed ack is well formed, checked statically on every PR rather than first at the nightly. Ids are
    unique per list, apart from one ``supersedes`` correction per ack (:func:`_correction_problems`), which is how a mistyped
    ``at`` is fixed without editing the append-only original."""
    out = []
    for kind in ("acknowledged_ledger_activity", "acknowledged_bypasses"):
        out.extend(
            f"{kind}: {p}" for p in _correction_problems([a for a in expected.get(kind, []) if isinstance(a, dict)])
        )
    for a in expected.get("acknowledged_ledger_activity", []):
        why = ack_problem(a) if isinstance(a, dict) else "it is not an object"
        if why:
            out.append(f"acknowledged_ledger_activity {a.get('id') if isinstance(a, dict) else a!r}: {why}")
    for a in expected.get("acknowledged_bypasses", []):
        why = bypass_ack_problem(a) if isinstance(a, dict) else "it is not an object"
        if why:
            out.append(f"acknowledged_bypasses {a.get('id') if isinstance(a, dict) else a!r}: {why}")
    return out


def ack_removal_problems(base: dict[str, Any], head: dict[str, Any]) -> list[str]:
    """Acks that can refuse a fire are APPEND-ONLY: one present at the base must stand unchanged at HEAD. Otherwise a
    PR could delete the ack that refused a fire and re-run its analysis (design round 2, N-3)."""
    out = []
    for kind in ("acknowledged_ledger_activity", "acknowledged_bypasses"):
        # Canonical JSON, not dict ==: Python's 77 == 77.0 == True would let a retargeted id pass as unchanged.
        now = {json.dumps(a, sort_keys=True) for a in head.get(kind, []) if isinstance(a, dict)}
        for a in base.get(kind, []):
            if isinstance(a, dict) and _refuses_fires(a, kind) and json.dumps(a, sort_keys=True) not in now:
                out.append(
                    f"{kind} {a.get('id')!r} was removed or edited; an ack that can refuse a fire is append-only"
                )
    return out


def _base_expected() -> dict[str, Any] | None:
    """The expected file at the merge-base with origin/main, or None when it did not exist there. A failed git read is
    CannotVerify, never "nothing to compare"."""
    rel = str(EXPECTED.relative_to(REPO_ROOT))
    try:
        base = subprocess.run(
            ["git", "merge-base", "HEAD", "origin/main"],
            cwd=REPO_ROOT,
            env=child_env(),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CannotVerify(f"no merge-base with origin/main: {exc}") from exc
    shown = subprocess.run(
        ["git", "show", f"{base}:{rel}"], cwd=REPO_ROOT, env=child_env(), capture_output=True, text=True
    )
    if shown.returncode != 0:
        script = str(Path(__file__).resolve().relative_to(REPO_ROOT))
        had_checker = subprocess.run(
            ["git", "cat-file", "-e", f"{base}:{script}"],
            cwd=REPO_ROOT,
            env=child_env(),
            capture_output=True,
            text=True,
        )
        if had_checker.returncode != 0:
            if "does not exist" in had_checker.stderr:
                return None  # the checker itself is new at this base: nothing existed to keep
            raise CannotVerify(f"git cat-file {base}:{script}: {had_checker.stderr.strip()}")
        # The base had the checker but no expected file at this path: a rename (or a deletion) would otherwise empty
        # every ack with a clean pass (#1982 fold review, item 1). Moving the file is an owner-reviewed change.
        raise CannotVerify(f"{rel} is not at the merge-base {base[:12]} although the checker is: renamed or removed")
    try:
        return json.loads(shown.stdout)
    except ValueError as exc:
        raise CannotVerify(f"{rel} at the merge-base is not JSON: {exc}") from exc


def compare(expected: dict[str, Any], observed: dict[str, Any]) -> list[str]:
    out = []
    for key in PINNED:
        out.extend(_diff(key, expected.get(key), observed.get(key)))
    acked = effective_acks(expected.get("acknowledged_bypasses", []))
    for where, key in ((BRANCH, "bypasses"), (LEDGER_BRANCH, "ledger_bypasses")):
        for b in observed.get(key, []):
            ack = acked.get(str(b["id"]))
            if ack is None or bypass_ack_problem(ack, f"refs/heads/{where}", b) is not None:
                out.append(
                    f"a ruleset was BYPASSED on {where}: suite {b['id']} by {b['actor']} at {b['at']} ({b['sha']})"
                )
    out.extend(ledger_problems(observed))
    acks = effective_acks(expected.get("acknowledged_ledger_activity", []))
    for a in observed.get("ledger_alarms", []):
        ack = acks.get(str(a["id"]))
        why = "unacknowledged" if ack is None else ack_problem(ack, REPO_ROOT, a)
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
    repo = os.environ.get("GITHUB_REPOSITORY", CANONICAL_REPO)
    try:
        expected = _expected()
        contexts = list(expected["protection"]["required_status_checks"]["contexts"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {EXPECTED.name} unreadable: {exc}", file=sys.stderr)
        return 2
    if argv == ["--static"]:
        problems = static_problems(contexts) + ack_format_problems(expected)
        try:
            base = _base_expected()
        except CannotVerify as exc:
            print(f"ERROR: cannot check the acks are append-only: {exc}", file=sys.stderr)
            return 2
        problems += ack_removal_problems(base or {}, expected)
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
    try:
        problems = compare(expected, observed) + static_problems(contexts)
    except CannotVerify as exc:  # an observed entry without a time: cannot verify, never "drift" or a pass
        print(f"ERROR: cannot verify the repo settings: {exc}", file=sys.stderr)
        return 2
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
