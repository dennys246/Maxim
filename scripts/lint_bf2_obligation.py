#!/usr/bin/env python3
"""The BF2 obligation lint: a floor-matched B1 verdict obliges the Exp 60 row to sit at `PARTIAL (narrow: …)` or below.

Owner rule BF2 (docs/plans/baseline_floors.md): a claim that does not beat its floor takes `PARTIAL (narrow: floor
matched)`. The evidence gate (scripts/lint_evidence_gate.py) gates MOVES; nothing there forces the demotion, and an
ordinary Exp 60 re-run could re-earn EARNED over a floor-matched B1 verdict. This lint closes that for T1-13 (owner
decision D1, 2026-10-11; a partial mechanization of backlog row M46). The obligation is pass-table data (`obliges`
on the `b1_verdict` entry), read from the MERGE-BASE like the gate's own rule data.
Spec: docs/plans/archive/baseline_floors_b1_evidence.md §3.

Rules, judged at HEAD against the merge-base:
- B1 verdicts are append-only by identity (data_sha256, verdict value): every pair on the merge-base is still present
  under the data root at HEAD (a move keeps it; no B1 retirement route exists, backlog M50).
- Counted verdicts: FLOOR_MATCHED_* whatever their status (fail closed); FLOORS_BEATEN only when the gate's own judge
  calls it ESTABLISHED with prereg PASS; INCOMPLETE dropped. Grouped by data_sha256: differing counted values over one
  data file fail. Each group's data time is the latest `ts` over the harness rows of its bound bytes (sha-checked by
  the gate's shared helpers); unreadable fails. Newest by that float; an exact tie between data files fails.
- If the newest counted verdict obliges, the row's HEAD status is rank < 2, or PARTIAL with qualifier head `narrow`
  and a date on or after the verdict's data time (UTC day).
- B4 (T1-2, the cross-kind block; docs/plans/b4_prereq7_evidence_approach.md §12): no ordering. The strictest
  obligation of every obliging verdict whose fire is not voided in the owner's registry on the merge-base decides
  (DROPPED over narrow; narrow's due date from the latest such data time), so this lint is never looser than the
  verdict the gate lets stand. B4 verdicts are append-only by (fire_id, value); the registry is append-only and
  changes only in a PR of its own. The pilot skips registry (§14.5) takes the same three rules: well formed,
  append-only, and changed only in a PR of its own.

    python scripts/lint_bf2_obligation.py          # CI lint job
    python scripts/lint_bf2_obligation.py --base <sha>

Exits: 0 clean; 1 violations; 2 the base could not be read where a skip is not allowed.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import _b4_order  # noqa: E402
import _evidence_b4  # noqa: E402
import _ledger as L  # noqa: E402
import _lint_git  # noqa: E402
from _evidence_records import (  # noqa: E402
    B4_KINDS,
    DATA_ROOT,
    ESTABLISHED,
    MALFORMED,
    GateError,
    Repo,
    decompressed,
    json_lines,
    kind_of,
    verdict_data_bytes,
    verdict_data_path_problem,
)
from lint_evidence_gate import build_ctx, judge_entry  # noqa: E402

REPO_ROOT = SCRIPTS.parent


@dataclasses.dataclass(frozen=True)
class Obligation:
    """One `obliges` block, read from the MERGE-BASE table. ``kinds`` are read together (B4 prerequisite 7, §4, §12:
    the B4 confirmatory kinds, under the strictest-unvoided rule); ``status`` maps each obliging value to what it requires of the row (`narrow` or
    `DROPPED`). A B1-style block is its own kind with every value `narrow`. Lint-local, never persisted, so CC3 does
    not apply."""

    row: str
    kinds: tuple[str, ...]
    obliging: frozenset
    clearing: frozenset
    status: Mapping[str, str]


def obligations(table: dict) -> dict[str, Obligation]:
    """verdict kind owning the block -> its :class:`Obligation`, from the pass table's `obliges` blocks. Called with
    the MERGE-BASE table (like the gate's own rule data), so a PR cannot loosen its own obligation; a malformed block
    is the evidence gate's to fail (`obliges_problem`)."""
    out = {}
    for kind, entry in (table or {}).items():
        ob = entry.get("obliges") if isinstance(entry, dict) else None
        if isinstance(ob, dict) and isinstance(ob.get("row"), str):
            values = frozenset(v for v in ob.get("values") or () if isinstance(v, str))
            raw_kinds = ob.get("kinds")
            kinds = tuple(k for k in raw_kinds if isinstance(k, str)) if isinstance(raw_kinds, list) else (kind,)
            raw_status = ob.get("status") if isinstance(ob.get("status"), dict) else {}
            # A value with no (or an unknown) status reads as DROPPED: the strict end, so a malformed block can only
            # oblige more (the gate's obliges_problem fails it anyway).
            status = {v: raw_status.get(v, "narrow" if "status" not in ob else "DROPPED") for v in values}
            status = {v: s if s in ("narrow", "DROPPED") else "DROPPED" for v, s in status.items()}
            out[kind] = Obligation(
                row=ob["row"],
                kinds=kinds or (kind,),
                obliging=values,
                clearing=frozenset(ob.get("clears") or ()),
                status=MappingProxyType(status),
            )
    return out


def verdicts_at(repo: Repo, ref: str, kind: str | tuple[str, ...]) -> dict[str, dict]:
    """Every tracked verdict record of ``kind`` (one, or a tuple of kinds) under the data root at ``ref``."""
    kinds = (kind,) if isinstance(kind, str) else kind
    out = {}
    for path, (mode, _sha) in repo.tree(ref).items():
        if not path.startswith(DATA_ROOT + "/") or not path.endswith(".json") or mode == "120000":
            continue
        try:
            rec = json.loads(repo.blob(ref, path) or b"")
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("record_kind") == "verdict" and rec.get("kind") in kinds:
            out[path] = rec
    return out


def data_time(rec: dict, repo: Repo, ref: str, retired: dict) -> tuple[float | None, str | None]:
    """The latest harness-row `ts` in the verdict's bound bytes (the gate's own path + sha binding), or why not."""
    problem = verdict_data_path_problem(rec, retired)
    if problem is not None:
        return None, problem
    data, problem = verdict_data_bytes(rec, repo, ref)
    if data is None:
        return None, problem
    try:
        lines = json_lines(decompressed(rec["data"], data))
    except (GateError, *MALFORMED) as exc:  # a truncated or corrupt committed file: unreadable, reported, never a crash
        return None, f"verdict data {rec['data']} cannot be parsed ({type(exc).__name__}: {exc})"
    stamps = [
        r["ts"]
        for r in lines
        if kind_of(r) == "harness_row" and isinstance(r.get("ts"), (int, float)) and not isinstance(r["ts"], bool)
    ]
    if not all(math.isfinite(t) for t in stamps):  # json.loads reads NaN; max() would skip it (executor NIT)
        return None, f"verdict data {rec['data']} holds a harness row whose ts is not finite"
    if not stamps:
        return None, f"verdict data {rec['data']} holds no harness row with a numeric ts"
    return float(max(stamps)), None


def obligation_problems(repo: Repo, base: str, *, ctx=None) -> list[str]:
    """Every BF2 obligation violation at HEAD against ``base``, and the B4 verdicts' append-only rule."""
    if ctx is None:
        ctx, _ = build_ctx(repo, base)
    failures: list[str] = [
        *b4_append_only_problems(repo, base),
        *b4_voids_problems(repo, base),
        *b4_skips_problems(repo, base),
    ]
    rows = {r.id: r for r in L.parse((repo.blob("HEAD", L.LEDGER_PATH) or b"").decode("utf-8"))[0]}
    for owner, ob in obligations(ctx.table).items():
        failures += _one_obligation(owner, ob, repo, base, ctx, rows)
    return failures


def b4_append_only_problems(repo: Repo, base: str) -> list[str]:
    """B4 verdicts are append-only by ``(fire_id, value)`` across all three B4 kinds (prereq 7, design round 2, N-3):
    a verdict on main, of any value (INCOMPLETE included), is never deleted, so no fire's recorded outcome can be
    swapped for a later one."""
    kinds = tuple(sorted(B4_KINDS))
    # str(): a malformed (unhashable) stamp is still a pair, reported by name, never a crash (executor NIT)
    pairs = {
        ref: {(str(r.get("fire_id")), str(r.get("verdict"))) for r in verdicts_at(repo, ref, kinds).values()}
        for ref in (base, "HEAD")
    }
    return [
        f"B4: the verdict {value!r} over fire {fire!r} on main is gone at HEAD (B4 verdicts are append-only by "
        "(fire_id, value), prereq 7 N-3)"
        for fire, value in sorted(pairs[base] - pairs["HEAD"])
    ]


def b4_voids_problems(repo: Repo, base: str) -> list[str]:
    """The owner's B4 voids registry (prereq 7 approach note §12, §12.1): well formed at HEAD, append-only (every entry
    on main unchanged at HEAD), and changed only in a PR that changes nothing else, so each void is its own reviewed
    PR."""
    return registry_problems(
        repo, base, label="B4 voids", path=_evidence_b4.VOIDS_PATH, read=_evidence_b4.voids, entry="the void of",
        alone="a void lands in a PR of its own (§12.1)",
    )  # fmt: skip


def b4_skips_problems(repo: Repo, base: str) -> list[str]:
    """The owner's B4 pilot skips registry (approach note §14.5): the same three rules as the voids registry, so each
    skip is its own reviewed PR and no skip is edited or dropped once on main."""
    return registry_problems(
        repo, base, label="B4 skips", path=_b4_order.SKIPS_PATH, read=_b4_order.skips, entry="the skip of",
        alone="a skip lands in a PR of its own (§14.5)",
    )  # fmt: skip


def registry_problems(
    repo: Repo, base: str, *, label: str, path: str, read: Callable[[Repo, str], Mapping], entry: str, alone: str
) -> list[str]:
    """An owner registry at ``path`` (``read(repo, ref)`` -> key -> entry, raising on any malformed byte): well formed
    at HEAD and on the merge-base, append-only (every merge-base entry unchanged at HEAD), and landing alone (each PR or
    push unit that changes it changes nothing else)."""
    try:
        head = read(repo, "HEAD")
        on_main = read(repo, base)
    except (GateError, _b4_order.OrderError) as exc:
        return [f"{label}: {exc}"]
    out = [
        f"{label}: {entry} {key} on main is gone or changed at HEAD (the registry is append-only)"
        for key, value in sorted(on_main.items())
        if head.get(key) != value
    ]
    for where, files in landed(repo, base, path):
        others = sorted(files - {path})
        if path in files and others:
            out.append(f"{label}: {path} changes in {where}, which also changes {others[:5]}: {alone}")
    return out


def landed(repo: Repo, base: str, path: str) -> list[tuple[str, set[str]]]:
    """(what landed, the files it changed): on a pull request the PR's net diff against its merge-base; on a push to
    main, each merged unit on its own (``_lint_git.push_units``, #1089), since the range from the last green push can
    hold several PRs and judging it whole would leave main red after an innocent neighbour merged (round-4 review).
    ``path`` is the registry asking: a push range that never touches it is not split (round-5 NIT)."""
    if os.environ.get("GITHUB_EVENT_NAME") != "push":
        return [("this PR", repo.changed(base))]
    if not repo.git("log", "--full-history", "--format=%H", f"{base}..HEAD", "--", path).strip():
        return []  # the registry did not change in the range: no per-PR split, no API calls (round-5 NIT)
    groups: list[tuple[object, list[str]]] = []
    for unit in _lint_git.push_units(repo.root, base):
        pr = unit.pr["number"] if unit.pr else None
        if groups and pr is not None and groups[-1][0] == pr:
            groups[-1][1].append(unit.sha)  # a rebase-merged PR lands as several commits: one unit (round-5 SF1)
        else:
            groups.append((pr, [unit.sha]))
    out = []
    for pr, shas in groups:
        diff = repo.git("diff", "--name-only", "--no-renames", "-z", f"{shas[0]}^1", shas[-1])
        out.append((f"PR #{pr}" if pr is not None else f"commit {shas[0][:12]}", {p for p in diff.split("\0") if p}))
    return out


def _one_obligation(owner: str, ob: Obligation, repo: Repo, base: str, ctx, rows: dict) -> list[str]:
    failures: list[str] = []
    label = owner if ob.kinds == (owner,) else f"{owner} ({'+'.join(ob.kinds)})"
    head = verdicts_at(repo, "HEAD", ob.kinds)
    base_pairs = {(r.get("data_sha256"), r.get("verdict")) for r in verdicts_at(repo, base, ob.kinds).values()}
    head_pairs = {(r.get("data_sha256"), r.get("verdict")) for r in head.values()}
    for sha, value in sorted(base_pairs - head_pairs, key=repr):
        failures.append(
            f"{label}: the verdict {value!r} over data {str(sha)[:12]} on main is gone at HEAD (these verdicts are "
            "append-only by (data_sha256, value); no retirement route exists, backlog M50)"
        )
    if set(ob.kinds) & B4_KINDS:
        return failures or _b4_obligation(label, ob, head, repo, ctx, rows)
    groups: dict[str, set] = {}
    timed: dict[str, float] = {}
    for path, rec in sorted(head.items()):
        value = rec.get("verdict")
        if value in ob.clearing:
            j = judge_entry(path, ctx)
            if j.status != ESTABLISHED or j.prereg != "PASS" or j.data_prereg != "PASS":
                continue  # a clearing verdict is support: it counts only when judged established
        elif value not in ob.obliging:
            continue  # INCOMPLETE, NO_HEADROOM and anything else neither oblige nor clear (prereq 7, N-2)
        sha = str(rec.get("data_sha256"))
        groups.setdefault(sha, set()).add(value)
        when, problem = data_time(rec, repo, "HEAD", ctx.retired)
        if when is None:
            failures.append(f"{label}: {path}: its data time cannot be read ({problem})")
            continue
        timed[sha] = when
    for sha, values in groups.items():
        if len(values) > 1:
            failures.append(f"{label}: data {sha[:12]} carries differing verdicts {sorted(values)}")
    if failures or not timed:
        return failures
    newest = max(timed.values())
    top = [sha for sha, t in timed.items() if t == newest]
    if len(top) > 1:
        return [f"{label}: {len(top)} data files tie for the newest data time ({newest})"]
    (value,) = groups[top[0]]
    if value not in ob.obliging:
        return []  # the newest counted verdict clears
    return _row_problems(label, ob, value, newest, f"the newest {label} ({value}, data {top[0][:12]})", rows)


def _b4_obligation(label: str, ob: Obligation, head: dict, repo: Repo, ctx, rows: dict) -> list[str]:
    """B4 (prereq 7 approach note §12): the STRICTEST obligation of every obliging verdict whose fire the owner has not
    voided on the merge-base decides. No ordering: the gate lets a judged verdict count only when every other fire is
    voided, so this lint is never looser than it; a committed later verdict tightens until the owner voids its fire.
    A clearing value obliges nothing; a row citing a verdict on a voided fire must sit below PARTIAL (§12.2)."""
    failures: list[str] = []
    found: list[tuple[int, float, str, str]] = []
    voided = _evidence_b4.voids(repo, ctx.base)  # a malformed registry raises GateError: the lint fails
    failures += _voided_support_problems(label, ob, head, voided, rows, base_row(repo, ctx.base, ob.row))
    for path, rec in sorted(head.items()):
        value = rec.get("verdict")
        if value not in ob.obliging or str(rec.get("fire_id")) in voided:
            continue
        when, problem = data_time(rec, repo, "HEAD", ctx.retired)
        if when is None:
            failures.append(f"{label}: {path}: its data time cannot be read ({problem})")
            continue
        found.append((int(ob.status[value] == "DROPPED"), when, value, path))
    if failures or not found:
        return failures
    _, when, value, path = max(found)  # DROPPED over narrow; then the latest data time, the strictest due date
    return _row_problems(
        label, ob, value, when, f"the {label} verdict {path} ({value}; the strictest, prereq 7 §12)", rows
    )


def base_row(repo: Repo, base: str, row_id: str):
    """The row as it stands on the merge-base, or None."""
    rows = L.parse((repo.blob(base, L.LEDGER_PATH) or b"").decode("utf-8"))[0]
    return next((r for r in rows if r.id == row_id), None)


def _voided_support_problems(label: str, ob: Obligation, head: dict, voided: Mapping, rows: dict, on_main) -> list[str]:
    """A row never stands on evidence the owner set aside (owner, 2026-12-18; approach note §12.2): when the row cites
    a B4 verdict whose fire is voided on the merge-base, at HEAD or on the merge-base, it must sit below PARTIAL. The
    base's citations count too, so dropping the citation without re-dating does not keep the status (round-5 SF2); a
    re-dated row is exempt only in a status whose support the evidence gate checks (a positive one or PARTIAL), since
    the gate then demands new support; RE-VALIDATED-BY-TESTS is named, not checked, so it keeps the base's citations
    (round-6 SF1). The void PR itself stays registry-only, so this is due from the next PR on."""
    row = rows.get(ob.row)
    if row is None:
        return []
    evidence = list(row.evidence)
    gate_checked = row.token in L.POSITIVE or row.token == "PARTIAL"
    if on_main is not None and (on_main.date == row.date or not gate_checked):
        evidence += list(on_main.evidence)
    cited = sorted({e.path for e in evidence if str(head.get(e.path, {}).get("fire_id")) in voided})
    if cited and L.RANK.get(row.token or "", 0) >= 2:
        return [
            f"{ob.row} is {row.token}, but it cites {cited[:3]}, whose fire the owner voided: it must sit below PARTIAL "
            "(re-validation re-earns it; prereq 7 §12.2)"
        ]
    return []


def _row_problems(label: str, ob: Obligation, value: str, newest: float, which: str, rows: dict) -> list[str]:
    row = rows.get(ob.row)
    if row is None:
        return [f"{label}: obliges {ob.row}, which is not in the ledger"]
    if ob.status[value] == "DROPPED":
        if row.token != "DROPPED":
            return [f"{ob.row} is {row.token}, but {which} obliges it to be DROPPED (prereq 7, §4)"]
        return []
    due = dt.datetime.fromtimestamp(newest, tz=dt.timezone.utc).date().isoformat()
    low = L.RANK.get(row.token or "", 0) < 2
    narrow = (
        row.token == "PARTIAL"
        and not row.qualifier_unparsed
        and row.qualifier is not None
        and L.qualifier_head(row.qualifier) == "narrow"
        and row.date is not None
        and row.date >= due
    )
    if not (low or narrow):
        return [
            f"{ob.row} is {row.token} ({row.qualifier or 'unqualified'}) dated {row.date}, but {which} obliges it "
            f"to sit below PARTIAL, or at PARTIAL (narrow: …) dated on or after {due} (owner rule BF2)"
        ]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="the merge-base to compare against (default: as the evidence gate)")
    args = ap.parse_args(argv)
    repo = Repo(REPO_ROOT)
    try:
        base = args.base or _lint_git.base_ref(repo.root)
        failures = obligation_problems(repo, base)
    except _lint_git.GitUnavailable as exc:
        if _lint_git.must_not_skip(f"BF2 obligation: {exc}"):
            return 2
        print(f"SKIP BF2 obligation (no merge-base: {exc})", file=sys.stderr)
        return 0
    except GateError as exc:
        print(f"BF2 obligation FAILED: {exc}", file=sys.stderr)
        return 1
    if failures:
        print(f"BF2 obligation FAILED ({len(failures)}):", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        return 1
    print("BF2 obligation: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
