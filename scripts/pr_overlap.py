#!/usr/bin/env python3
"""Which open PRs collide, and in what order to merge them: the merge-train stopgap (owner request 2026-10-27, M83).

``main`` requires branches to be up to date (classic protection, ``strict``), and merge queues are not offered on a
personal-account repository. So every merge makes each other open PR BEHIND, its update restarts a ~40 min CI run, and
a PR that shares a hot file with the one that landed (``CHANGELOG.md``, which only a release bump edits since M83 step 3's
``changelog.d/`` fragments, ``scripts/coverage_floors.json``,
``src/maxim/utils/function_length_baseline.json``) also conflicts or must re-pin. This script makes that visible
before anyone clicks merge. For every open PR against ``main`` (stacked PRs: below) it prints:

- whether the PR conflicts with ``main`` NOW, and in which files (``git merge-tree`` of ``origin/main`` and the head):
  a PR that already conflicts owes a resolution whatever lands next, and that is never blamed on another PR;
- its merge state (BEHIND/DIRTY/...) and the NEWEST ``unit-tests`` run's conclusion on its head (a superseded,
  cancelled run is not its state, #1442);
- for each other PR it shares files with, what it owes if that PR lands first. The landing is SIMULATED: the other
  head is merged into ``origin/main`` (``merge-tree`` + ``commit-tree``, loose objects only) and this head is merged
  onto that. Only the conflicts that adds beyond this PR's own conflicts with ``main`` are listed, plus a floors
  re-pin when both edit ``coverage_floors.json``. A PR that itself conflicts with ``main`` cannot be simulated
  landing, and is reported as such;
- a suggested order: drafts last; then PRs that conflict with ``main`` or have red CI; then PRs that collide with
  nothing; then fewest new conflicts caused, fewest hot-file overlaps, oldest.

File sets come from git (``git diff --name-only`` from the merge-base with ``origin/main``), never from ``gh``, which
returns at most 100 files per PR. PR heads are fetched to ``refs/pr-overlap/<pid>/<n>`` (one namespace per run, so
two sessions never collide) and deleted when the run ends. Nothing else is written: no branch, index or checkout
changes, only loose objects for the simulated merges, and ``origin/main`` is fetched (as any ``git fetch`` would).

A PR stacked on another PR's branch (its base is that PR's head branch) is listed under the bottom PR of its chain,
"stacked on #N", with the chain bottom-up when it is longer than two, its draft flag and unit-tests state (not its
merge state, which GitHub reports unreliably for an upper layer; read ``compare`` for behind). Stacked PRs are NOT put
through the overlap simulation or the merge order: their diff against ``main`` includes the layers below, so a
simulated landing would mislead. A PR whose base chain reaches no open PR based on ``main`` (a base branch with no open
PR, a cycle, a fork or an ambiguous head) is listed as "based on <branch>, no open PR chain to main", with the branch
where the chain broke and the PRs walked before it; none is dropped.

A bottom PR with PRs stacked on it is marked by how it may merge, read from the open-stacks listing
(``GET /repos/{owner}/{repo}/stacks?state=open``, the one ``pr_merge_readiness.py`` reads). In a LINKED stack it is
never merged alone (a lone merge rewrites every PR above it): the stack merges whole through its top PR, so the line
and the merge order name the top PR and say to run ``pr_merge_readiness.py`` on it. An UNLINKED chain merges one PR at
a time, and the next PR is retargeted to ``main`` before the merged branch is deleted.

It is advisory: it gates nothing and exits 0 whatever it finds (2 when ``gh`` or ``git`` cannot answer). Running it
before asking the owner to merge is a rule followed by attention, not enforced; the merge train (M83 step 2) retires
it. Residual: predictions are pairwise. A three-way interaction, or one that appears only after ``main`` moves again,
is not seen. Nor is an overlap between a main-based PR and an UPPER layer of a stack: only bottom PRs are simulated, so
a file that only an upper layer touches is never compared (a later option: simulate a linked stack's top head as its
bottom PR's landing).

Usage:
    python scripts/pr_overlap.py            # every open PR against main, stacked PRs under their bottom PR
    python scripts/pr_overlap.py --json     # the same, machine-readable
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/: _child_env (#1593)
from _child_env import child_env  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
HOT_FILES: tuple[str, ...] = (
    "CHANGELOG.md",
    "scripts/coverage_floors.json",
    "src/maxim/utils/function_length_baseline.json",
)
FLOORS = "scripts/coverage_floors.json"
BASE_REF = "refs/remotes/origin/main"
_PR_FIELDS = (
    "number,title,headRefOid,headRefName,baseRefName,isCrossRepository,isDraft,mergeStateStatus,statusCheckRollup,"
    "createdAt"
)
_IDENT = ["-c", "user.name=pr-overlap", "-c", "user.email=pr-overlap@localhost", "-c", "commit.gpgsign=false"]


class ToolError(RuntimeError):
    """``gh`` or ``git`` could not answer: no advice is better than advice over missing data."""


@dataclass
class PR:
    number: int
    title: str
    head: str
    files: set[str]
    merge_state: str
    unit_tests: str  # the NEWEST unit-tests run's conclusion on the head, "pending", or "absent"
    created: str
    draft: bool = False
    main_conflicts: list[str] = field(default_factory=list)


@dataclass
class Stacked:
    """An open PR whose base is not ``main``. ``below`` is the chain under it, bottom-up: ``below[0]`` is the bottom PR
    (based on ``main``) and ``below[-1]`` the PR it is stacked on directly. Unrooted (``reason`` set): the partial
    chain walked before it broke."""

    pr: PR
    base: str
    below: list[int] = field(default_factory=list)
    reason: str = ""


@dataclass
class Stacks:
    under: dict[int, list[Stacked]] = field(default_factory=dict)  # bottom PR number: its stacked PRs
    unrooted: list[Stacked] = field(default_factory=list)
    linked: dict[int, tuple[int, int]] = field(default_factory=dict)  # PR number: (open stack number, its top PR)


@dataclass
class Pair:
    a: int
    b: int
    shared: set[str]
    # {PR that lands first: the conflicts the OTHER gains}; None when the first cannot land cleanly on main
    owed: dict[int, list[str] | None] = field(default_factory=dict)


def _run(cmd: list[str], *, cwd: Path = REPO_ROOT, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300, env=child_env())
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolError(f"{' '.join(cmd[:3])}: {exc}") from exc
    if check and r.returncode != 0:
        raise ToolError(f"{' '.join(cmd[:3])}: {r.stderr.strip() or r.returncode}")
    return r


def _unit_tests(rollup: list[dict[str, Any]] | None) -> str:
    """The newest ``unit-tests`` run's state (by ``startedAt``; a run not started yet counts as newest, #1442). A
    CheckRun carries ``name``/``status``/``conclusion``; a StatusContext carries ``context``/``state``."""
    runs = [c for c in rollup or [] if (c.get("name") or c.get("context")) == "unit-tests"]
    if not runs:
        return "absent"
    newest = max(runs, key=lambda c: (not c.get("startedAt"), str(c.get("startedAt") or "")))
    if "state" in newest and "conclusion" not in newest:
        state = str(newest.get("state") or "").lower()
        return "pending" if state in ("pending", "expected") else state
    if newest.get("status") and newest.get("status") != "COMPLETED":
        return "pending"
    return str(newest.get("conclusion") or "pending").lower()


def _to_pr(p: dict[str, Any]) -> PR:
    return PR(
        number=int(p["number"]),
        title=str(p.get("title", "")),
        head=str(p["headRefOid"]),
        files=set(),
        merge_state=str(p.get("mergeStateStatus") or "UNKNOWN"),
        unit_tests=_unit_tests(p.get("statusCheckRollup")),
        created=str(p.get("createdAt", "")),
        draft=bool(p.get("isDraft")),
    )


def parse_prs(raw: list[dict[str, Any]], base: str = "main") -> list[PR]:
    """The PRs based on ``base``: the ones the overlap simulation and the merge order cover."""
    return [_to_pr(p) for p in raw if p.get("baseRefName") == base]


def _walk(p: dict[str, Any], by_head: dict[str, list[dict[str, Any]]], base: str) -> tuple[list[int], str]:
    """Follow ``p``'s base through the open PRs' head branches to a PR based on ``base``: ``(chain bottom-up, "")``,
    or ``(the partial chain, why it broke)``. Each PR is visited once, so a cycle ends the walk."""
    below: list[int] = []
    seen, cur = {int(p["number"])}, p
    while cur.get("baseRefName") != base:
        branch = str(cur.get("baseRefName") or "")
        owners = by_head.get(branch, [])
        if len(owners) != 1:
            why = (
                f"no open PR has head branch {branch}" if not owners else f"{len(owners)} open PRs share head {branch}"
            )
            return below[::-1], why
        cur = owners[0]
        if int(cur["number"]) in seen:
            return below[::-1], f"cycle through #{cur['number']}"
        seen.add(int(cur["number"]))
        below.append(int(cur["number"]))
    return below[::-1], ""


def parse_stacks(raw: list[dict[str, Any]], base: str = "main") -> Stacks:
    """Every open PR not based on ``base``, under the bottom PR its chain reaches, or unrooted. A fork PR's head
    branch lives in the fork, so a branch here never resolves to it."""
    by_head: dict[str, list[dict[str, Any]]] = {}
    for p in raw:
        if p.get("headRefName") and not p.get("isCrossRepository"):
            by_head.setdefault(str(p["headRefName"]), []).append(p)
    out = Stacks()
    for p in raw:
        if p.get("baseRefName") == base:
            continue
        below, why = _walk(p, by_head, base)
        s = Stacked(_to_pr(p), str(p.get("baseRefName") or ""), below, why)
        (out.unrooted if why else out.under.setdefault(below[0], [])).append(s)
    for kids in out.under.values():
        kids.sort(key=lambda s: (len(s.below), s.pr.number))
    out.unrooted.sort(key=lambda s: s.pr.number)
    return out


def parse_linked(lines: str) -> dict[int, tuple[int, int]]:
    """``{open pr: (stack, top pr)}`` from the open-stacks listing, one ``{"n": stack, "prs": [{"number", "state"},
    bottom-up]}`` JSON object per line (the ``--jq`` in ``open_stacks``). The listing keeps closed and merged members
    (state "closed") in an open stack, so only open members count, and the top is the last OPEN member, as in
    ``pr_merge_readiness.py::_stack_member_findings``; a stack with no open member is skipped."""
    out: dict[int, tuple[int, int]] = {}
    for line in lines.splitlines():
        if line.strip():
            st = json.loads(line)
            members = [int(m["number"]) for m in st["prs"] if m.get("state") == "open"]
            if members:
                out.update({n: (int(st["n"]), members[-1]) for n in members})
    return out


def open_stacks() -> dict[int, tuple[int, int]]:
    jq = ".[] | select(.open != false) | {n: .number, prs: [.pull_requests[] | {number, state}]} | tojson"
    r = _run(["gh", "api", "--paginate", "repos/{owner}/{repo}/stacks?state=open", "--jq", jq])
    try:
        return parse_linked(r.stdout)
    except (ValueError, KeyError, TypeError) as exc:
        raise ToolError(f"gh api stacks: unreadable listing ({exc})") from exc


def list_prs() -> tuple[list[PR], Stacks]:
    r = _run(["gh", "pr", "list", "--state", "open", "--limit", "100", "--json", _PR_FIELDS])
    try:
        raw = json.loads(r.stdout)
        prs, stacks = parse_prs(raw), parse_stacks(raw)
    except (ValueError, KeyError, TypeError) as exc:
        raise ToolError(f"gh pr list: unreadable JSON ({exc})") from exc
    if stacks.under:
        stacks.linked = open_stacks()
    return prs, stacks


def fetch_heads(prs: list[PR], root: Path = REPO_ROOT, ns: str | None = None) -> str:
    """Fetch ``main`` and each PR head into this run's namespace, and point each ``PR.head`` at the fetched commit
    (a push after ``gh pr list`` must not leave a head the repo lacks). Returns the namespace, for cleanup."""
    ns = ns or f"refs/pr-overlap/{os.getpid()}"
    specs = ["+refs/heads/main:" + BASE_REF] + [f"+pull/{p.number}/head:{ns}/{p.number}" for p in prs]
    _run(["git", "fetch", "-q", "origin", *specs], cwd=root)
    for p in prs:
        p.head = _run(["git", "rev-parse", f"{ns}/{p.number}"], cwd=root).stdout.strip()
    return ns


def drop_refs(ns: str, root: Path = REPO_ROOT) -> None:
    refs = _run(["git", "for-each-ref", "--format=%(refname)", ns + "/"], cwd=root, check=False).stdout.split()
    for ref in refs:
        _run(["git", "update-ref", "-d", ref], cwd=root, check=False)


def changed_files(head: str, root: Path = REPO_ROOT, base: str = BASE_REF) -> set[str]:
    mb = _run(["git", "merge-base", base, head], cwd=root).stdout.strip()
    return set(_run(["git", "diff", "--name-only", mb, head], cwd=root).stdout.split())


def merge_tree(a: str, b: str, root: Path = REPO_ROOT) -> tuple[str, list[str]]:
    """``(tree, conflicted files)`` of a three-way merge of commits ``a`` and ``b``; only objects are written. Exit 1
    means "conflicts" only when git wrote the tree: an unknown commit also exits 1, and its error is never reported
    as a list of conflicting files."""
    r = _run(["git", "merge-tree", "--write-tree", "--name-only", "--no-messages", a, b], cwd=root, check=False)
    out = r.stdout.splitlines()
    tree = out[0].strip() if out else ""
    if r.returncode not in (0, 1) or len(tree) not in (40, 64) or any(c not in "0123456789abcdef" for c in tree):
        raise ToolError(f"git merge-tree {a[:8]} {b[:8]}: {r.stderr.strip() or r.returncode}")
    return tree, ([] if r.returncode == 0 else [line for line in out[1:] if line.strip()])


def land(head: str, root: Path = REPO_ROOT, base: str = BASE_REF) -> str | None:
    """The commit ``main`` would be after ``head`` merges cleanly, or None when it conflicts with ``main``."""
    tree, conflicts = merge_tree(base, head, root)
    if conflicts:
        return None
    main_sha = _run(["git", "rev-parse", base], cwd=root).stdout.strip()
    cmd = ["git", *_IDENT, "commit-tree", tree, "-p", main_sha, "-p", head, "-m", "pr-overlap simulated landing"]
    return _run(cmd, cwd=root).stdout.strip()


def analyse(prs: list[PR], root: Path = REPO_ROOT, base: str = BASE_REF) -> list[Pair]:
    """Fill each PR's files and conflicts with ``main``, and return every pair sharing files with its owed lists."""
    for p in prs:
        p.files = changed_files(p.head, root, base)
        p.main_conflicts = merge_tree(base, p.head, root)[1]
    landed = {p.number: land(p.head, root, base) for p in prs}
    out: dict[tuple[int, int], Pair] = {}
    for first, other in permutations(sorted(prs, key=lambda p: p.number), 2):
        shared = first.files & other.files
        if not shared:
            continue
        key = (min(first.number, other.number), max(first.number, other.number))
        pair = out.setdefault(key, Pair(key[0], key[1], shared))
        after = landed[first.number]
        if after is None:
            pair.owed[first.number] = None
            continue
        pair.owed[first.number] = sorted(set(merge_tree(after, other.head, root)[1]) - set(other.main_conflicts))
    return list(out.values())


def merge_order(prs: list[PR], ps: list[Pair]) -> list[PR]:
    """Drafts last; then a PR that conflicts with main or has red CI; then collide-with-nothing; then fewest new
    conflicts it causes, fewest hot-file overlaps, oldest."""

    def key(p: PR) -> tuple:
        mine = [x for x in ps if p.number in (x.a, x.b)]
        causes = sum(1 for x in mine if x.owed.get(p.number))
        n_hot = sum(1 for x in mine if x.shared & set(HOT_FILES))
        blocked = bool(p.main_conflicts) or p.merge_state == "DIRTY" or p.unit_tests not in ("success", "pending")
        return (p.draft, blocked, bool(mine), causes, n_hot, p.created, p.number)

    return sorted(prs, key=key)


def owed_text(first: int, other: int, pair: Pair) -> str:
    gained = pair.owed.get(first)
    if gained is None:
        return f"#{first} conflicts with main itself, so its landing cannot be simulated"
    owed = ["merge main (a new CI run)"]
    if gained:
        owed.append("resolve " + ", ".join(gained))
    if FLOORS in pair.shared:
        owed.append("re-pin coverage floors from its own new CI run (the values lint_coverage.py prints)")
    return f"if #{first} lands first, #{other} needs: " + "; ".join(owed)


def _state(p: PR) -> str:
    return f"{' [draft]' if p.draft else ''} — {p.merge_state}, unit-tests {p.unit_tests}"


def stacked_text(s: Stacked) -> str:
    p = s.pr
    state = f"{' [draft]' if p.draft else ''} — unit-tests {p.unit_tests}"
    if s.reason:
        via = f" via {' → '.join(f'#{n}' for n in s.below)}" if s.below else ""
        return f"  #{p.number} {p.title[:70]}{state}; based on {s.base}{via}, no open PR chain to main ({s.reason})"
    chain = f" (bottom-up: {' → '.join(f'#{n}' for n in [*s.below, p.number])})" if len(s.below) > 1 else ""
    return f"    ↳ #{p.number} {p.title[:70]}{state}; stacked on #{s.below[-1]}{chain}"


def bottom_text(n: int, stacks: Stacks) -> str:
    """How a bottom PR with PRs stacked on it may merge; "" for a PR nothing is stacked on."""
    if n not in stacks.under:
        return ""
    if n in stacks.linked:
        stack, top = stacks.linked[n]
        return (
            f"; LINKED stack #{stack}: never merge #{n} alone, the stack merges whole via #{top} (readiness on #{top})"
        )
    return "; unlinked chain: merge one PR at a time, retarget the next to main before deleting this branch"


def _order_label(n: int, stacks: Stacks) -> str:
    if n in stacks.under and n in stacks.linked:
        return f"#{n} (whole stack #{stacks.linked[n][0]} via #{stacks.linked[n][1]})"
    return f"#{n}"


def report(prs: list[PR], ps: list[Pair], stacks: Stacks | None = None) -> str:
    stacks = stacks or Stacks()
    lines = [f"{len(prs)} open PR(s) against main; {len(ps)} pair(s) share files."]
    if stacks.under:
        n = sum(len(k) for k in stacks.under.values())
        lines.append(f"{n} stacked PR(s) (↳) are not simulated: their diff against main includes the layers below.")
    for p in prs:
        main = f"; CONFLICTS WITH MAIN NOW in {', '.join(p.main_conflicts)}" if p.main_conflicts else ""
        lines.append(f"  #{p.number} {p.title[:70]}{_state(p)}{main}{bottom_text(p.number, stacks)}")
        lines.extend(stacked_text(s) for s in stacks.under.get(p.number, []))
    if stacks.unrooted:
        lines.append("Not based on main, no open PR chain to main (not simulated):")
        lines.extend(stacked_text(s) for s in stacks.unrooted)
    if ps:
        lines.append("Overlaps:")
    for x in ps:
        hot = sorted(x.shared & set(HOT_FILES))
        cold = len(x.shared) - len(hot)
        what = (", ".join(hot) + (f" + {cold} other file(s)" if cold else "")) if hot else f"{cold} file(s)"
        lines.append(f"  #{x.a} × #{x.b}: share {what}")
        lines.append(f"    {owed_text(x.a, x.b, x)}")
        lines.append(f"    {owed_text(x.b, x.a, x)}")
    lines.append("Suggested merge order: " + " → ".join(_order_label(p.number, stacks) for p in merge_order(prs, ps)))
    return "\n".join(lines)


def _stacked_json(s: Stacked) -> dict[str, Any]:
    p = s.pr
    out = {"number": p.number, "base": s.base, "below": s.below, "draft": p.draft, "merge_state": p.merge_state}
    out["unit_tests"] = p.unit_tests
    return out | ({"reason": s.reason} if s.reason else {"stacked_on": s.below[-1]})


def _linked_json(n: int, stacks: Stacks) -> dict[str, int] | None:
    if n in stacks.under and n in stacks.linked:
        return {"stack": stacks.linked[n][0], "top": stacks.linked[n][1]}
    return None


def as_json(prs: list[PR], ps: list[Pair], stacks: Stacks | None = None) -> dict[str, Any]:
    """``stacked`` (per main-based PR, bottom-up by depth), ``linked_stack`` (``{"stack", "top"}`` when the PR is the
    bottom of a linked stack, which merges whole via ``top``, else null) and ``unrooted`` were added for stacked PRs;
    every older key is unchanged. Stacked PRs are in neither ``pairs`` nor ``order``: they are not simulated."""
    stacks = stacks or Stacks()
    return {
        "prs": [
            {
                "number": p.number,
                "merge_state": p.merge_state,
                "unit_tests": p.unit_tests,
                "main_conflicts": p.main_conflicts,
                "stacked": [_stacked_json(s) for s in stacks.under.get(p.number, [])],
                "linked_stack": _linked_json(p.number, stacks),
            }
            for p in prs
        ],
        "unrooted": [_stacked_json(s) for s in stacks.unrooted],
        "pairs": [
            {"a": x.a, "b": x.b, "shared": sorted(x.shared), "owed": {str(k): v for k, v in x.owed.items()}} for x in ps
        ],
        "order": [p.number for p in merge_order(prs, ps)],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)
    ns = f"refs/pr-overlap/{os.getpid()}"  # chosen before the fetch, so a fetch that fails part-way is cleaned up too
    try:
        prs, stacks = list_prs()
        fetch_heads(prs, ns=ns)
        ps = analyse(prs)
    except ToolError as exc:
        print(f"pr_overlap: cannot answer: {exc}", file=sys.stderr)
        return 2
    finally:
        drop_refs(ns)
    print(json.dumps(as_json(prs, ps, stacks), indent=2) if args.json else report(prs, ps, stacks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
