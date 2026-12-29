"""The evidence gate's B4 rule: a B4 verdict is judged over its whole fire (B4 prerequisite 7a).

Design: docs/plans/b4_prereq7_evidence_approach.md (rev 3; §10's round-2 folds bind). ``_evidence_records`` routes the
three B4 kinds here from ``judge_verdict`` (the ``b4_fire`` complete-run rule), so the generic rows-file judge never
sees a B4 data file: its marker lines are accepted for these kinds only (§3).

What the rule re-derives from committed bytes and the fetched ledger, refusing at the first failure of each:
- the record: its ``fire_id``, its data file ``<data root>/<fire_id>.jsonl``, ``{"all_rows": true}``, a value its kind
  lists (``values``), and the one counted B4 verdict per ``fire_id``, of ANY value (N-3);
- the pins: read at HEAD from the path the verdict stamps, by sha256; their ``phase``, ``fire_id`` and arm set equal
  the pass table's frozen ``complete`` spec (§3);
- the ledger: read at the tip the verdict stamps, which must be on the fetched ledger (N-5); the fire's records and
  that ledger pass ``_b4_attempts.fire_problems``; every frozen trial is DECIDED or EXHAUSTED, and no other trial
  exists (§3, S3);
- the acks: the union of the merge-base's and HEAD's ``repo_settings_expected.json``; any ledger-activity ack,
  whatever fire it names, and any ledger bypass ack, dated inside the stamped window (or undatable), refuses every value but ``INCOMPLETE`` (§2.3,
  N-3, N-6). Both times of a corrected ack count, so a correction can only refuse more;
- the rows: only the passing final attempts' rows are judged as evidence (``judge_row_file``, one code tree across the
  fire); a failed or excluded attempt is judged only through ``fire_problems`` (§3, S4);
- a confirmatory verdict names its pilot's ``MODEL_CHOSEN`` verdict, and the two pins are equal but for the
  pilot-free keys (owner decision 2; N-7);
- across fires (§12): a judged confirmatory verdict counts only if every other fire on the ledger at the FETCHED tip
  is its named pilot's or voided in the owner's registry on the merge-base; the pilot precedes it on the ledger, and
  neither fire pushed a block after its stamped tip.

The evidence judge and the first-parent check run against ``pins.commit``, never the PR's merge-base (N-5). The
verdict's VALUE is the analyzer's (owner decision 2026-10-01): this rule decides whether the fire it judged is whole.
No ``maxim`` import.
"""

from __future__ import annotations

import builtins
import datetime as dt
import json
import math
import re
from pathlib import Path
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import _b4_attempts as A
import _b4_fence as F
import _b4_order as O
import _lint_git
import lint_prereg_precedes_data as P
from _evidence_records import (
    B4_KINDS,
    DATA_ROOT,
    ESTABLISHED,
    Ctx,
    MALFORMED,
    GateError,
    Judgement,
    Repo,
    as_dict,
    judge_entry,
    judge_row_file,
    kind_of,
    sha256,
    str_field,
    unit_time,
)

PILOT_KIND = "b4_pilot_verdict"
PILOT_CHOSEN = "MODEL_CHOSEN"
# Each kind's incomplete value: the one value an ack in the fire's window leaves standing (executor review 2).
INCOMPLETE_VALUES = frozenset({"INCOMPLETE", "INCOMPLETE (pilot)", "INCOMPLETE (engagement)"})
ENGAGEMENT_KIND = "b4_engagement_report"
ENGAGEMENT_REPORTED = "ENGAGEMENT_REPORTED"
# 7b (approach note §14.7): the analysis the gate recomputes, loaded as the blob at pins.commit, and the only imports
# it may make there.
ANALYSIS_PATH = "scripts/_b4_analysis.py"
ANALYSIS_IMPORTS = frozenset({"__future__", "hashlib", "collections", "collections.abc", "fractions", "math", "typing"})
PREREG_PATH = "docs/experiments/b4_exp37_floors_prereg.md"
RULE = "b4_fire"
# The confirmatory values that decide T1-2. A verdict with one counts only when every other fire on the ledger is its
# pilot's or voided by the owner (approach note §12, owner 2026-12-17/18).
JUDGED_VALUES = frozenset({"FLOORS_BEATEN", "ISOLATED_FLOOR_MATCHED", "NOT_ISOLATED"})
# OB17's ledger root (created 2026-12-16; `git rev-list --max-parents=0` on b4-fire-ledger). The pins name it, and
# the gate requires that name, so pins naming a recreated ledger cannot carry a fire (architecture review S2).
LEDGER_ROOT = "17d1bc2ff2a1ef7cc8ea02ce03575439f9ad801f"
# The merge-base's settings checker must hold the ack rules this rule's reading relies on (#1982: the ack format and
# the append-only check), so "#1982 merges first" is checked, not prose (architecture review S5).
CHECKER_PATH = "scripts/check_repo_settings.py"
CHECKER_MARKERS = ("acknowledged_ledger_activity", "def ack_removal_problems")
# A ledger record's ``utc`` is written just before its push, and the window starts at that push: this much slack.
PUSH_SLACK_S = 300
# #1982's committed acks (scripts/check_repo_settings.py): read here as JSON, so the gate needs no network and no
# import of the settings checker.
ACKS_PATH = "scripts/repo_settings_expected.json"
LEDGER_ACKS = "acknowledged_ledger_activity"
BYPASS_ACKS = "acknowledged_bypasses"
LEDGER_REF = f"refs/heads/{A.LEDGER_BRANCH}"
# The bypass read looks back one month (``time_period=month``), so a longer window cannot be shown clean (N-4). The
# shortest month, so no calendar reading of "a month" is wider than this.
WINDOW_MAX_S = 28 * 86400
# The verdict's own stamps this rule reads (written by the 7b analyzer through ``stamp_verdict``).
STAMP_KEYS = ("fire_id", "pins", "pins_sha256", "ledger_tip", "ledger_window")
# The owner's voids registry (§12): every fire on the ledger but a counted fire and its pilot is voided here.
VOIDS_PATH = "docs/experiments/b4_fire_voids.json"
VOID_KEYS = frozenset({"fire_id", "reason", "decided"})


MALFORMED_GIT = (*MALFORMED, _lint_git.GitUnavailable)


def iso_instant(value: Any) -> float | None:
    """An ISO time WITH an explicit offset as epoch seconds, else None: a naive time is read in the reader's zone, so
    two machines would place it hours apart (#1982 fold review). A trailing ``Z`` is UTC (Python 3.10 cannot read it)."""
    if not isinstance(value, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    return parsed.timestamp() if parsed.tzinfo is not None else None


# ─── seams (the git- and network-backed reads; tests replace these) ──────────────────────────────────────────


def ledger_fires_at(repo: Repo, root: str, tip: str | None) -> dict[str, list[dict[str, Any]]]:
    """Every fire's block-open records by fire id, at a stamped ledger tip (an ancestor of the fetched tip) or, with
    ``tip=None``, at the fetched tip. Raises :class:`_b4_attempts.LedgerUnavailable`; the caller fails the verdict."""
    key = f"b4_ledger:{root}:{tip}"
    if key not in repo._cache:  # one fetch per lint run and stamped tip (architecture review N4)
        repo._cache[key], _ = A.read_ledger_fires(repo.root, root=root, at=tip)
    return repo._cache[key]  # type: ignore[return-value]


def first_parent_ancestors(repo: Repo, base: str, shas: Sequence[str]) -> dict[str, bool]:
    """``_b4_attempts.ancestors_for`` read against ``base`` instead of the fetched origin/main: the same predicate (a
    first-parent commit of ``base``'s line at or after the version boundary), and deterministic (N-5). The rule calls
    it with the PR's merge-base, which is main, so "on main" is checked here; the rows are then judged against
    ``pins.commit`` (both reviews' DO-NOT-MERGE: with ``pins.commit`` as the base, every commit passed)."""
    line = repo.first_parents(base)
    return {
        sha: sha in line and repo.ancestry(F.VERSION_BOUNDARY, sha) is True
        for sha in shas
        if isinstance(sha, str) and sha
    }


# ─── the rule ────────────────────────────────────────────────────────────────────────────────────────────────


def b4_fire(rec: dict, rows: list[dict], scoped, counted, spec, j: Judgement, ctx: Ctx) -> None:
    """The ``b4_fire`` complete-run rule (``_evidence_records.RULES``): judges the whole fire and sets the verdict's
    time and allowed-dirty from its counted rows. Every refusal is a reason on ``j``."""
    before = len(j.reasons)
    try:
        voids(ctx.repo, ctx.base)  # a malformed registry refuses EVERY B4 verdict (§12), not only the judged ones
    except GateError as exc:
        j.fail(f"b4_fire: {exc}")
        return
    pins = _record_problems(rec, rows, spec, j, ctx)
    if pins is None or len(j.reasons) > before:
        return
    on_main = first_parent_ancestors(ctx.repo, ctx.base, [pins.commit]).get(pins.commit) is True
    if not on_main:
        j.fail(
            f"b4_fire: the pinned commit {pins.commit[:12]} is not a first-parent commit of main (the merge-base) at "
            f"or after the version boundary {F.VERSION_BOUNDARY[:9]}"
        )
        return
    _ack_problems(rec, j, ctx)
    try:
        fires = ledger_fires_at(ctx.repo, pins.ledger_root, str(rec["ledger_tip"]))
    except A.LedgerUnavailable as exc:
        j.fail(f"b4_fire: the ledger at the stamped tip cannot be read: {exc}")
        return
    ledger = fires.get(pins.fire_id, [])
    try:
        fetched = ledger_fires_at(ctx.repo, pins.ledger_root, None)
    except A.LedgerUnavailable as exc:
        j.fail(f"b4_fire: the fetched ledger cannot be read: {exc}")
        return
    if _records(fetched.get(pins.fire_id, [])) != _records(ledger):
        j.fail("b4_fire: the fire pushed blocks after its stamped ledger tip: the verdict did not analyze them (§12.1)")
        return
    _window_bounds_ledger(rec, ledger, j, ctx)
    # N-5: the rows are judged against pins.commit, the analyzer's base, never the PR's merge-base. pins.commit is
    # on main (checked above), so its first-parent line is main's up to it.
    fire_ctx = replace(ctx, base=pins.commit)

    def judge(rows_: Sequence[Mapping[str, Any]]) -> list[str]:
        sub = Judgement(path=rec["data"])
        judge_row_file([dict(r) for r in rows_], sub, fire_ctx)
        return list(sub.reasons)

    shas = sorted({str(F._evidence(r).get("executed_git_hash")) for r in _ok_rows(rows)})
    ancestors = first_parent_ancestors(ctx.repo, ctx.base, [*shas, pins.commit])
    problems = A.fire_problems(rows, ledger, A.FireIdentity.of(pins))
    if problems:
        j.fail(f"b4_fire: the fire is not whole ({len(problems)}): " + "; ".join(problems[:5]))
        return
    frozen = {(s, t) for s in spec["scenarios"] for t in spec["trials"]}
    extra = sorted(set(A.all_pairs(rows, ledger)) - frozen)
    if extra:
        j.fail(f"b4_fire: trials outside the frozen set {extra[:5]}")
        return
    units: list[dict] = []
    trials: list[dict[str, Any]] = []
    for pair in sorted(frozen, key=lambda k: (k[1], k[0])):
        state = A.trial_state(pair, rows, ledger, pins, ancestors=ancestors, evidence_judge=judge)
        if state.state not in (A.DECIDED, A.EXHAUSTED):
            j.fail(f"b4_fire: trial {pair} is {state.state}: the fire is not finished (S3)")
            return
        trial, final_rows = trial_entry(pair, state, rows, ledger)
        trials.append(trial)
        units += final_rows
    if not units:
        j.fail("b4_fire: no trial's final attempt passed")
        return
    sub = Judgement(path=rec["data"], status=ESTABLISHED)
    judge_row_file(units, sub, fire_ctx)  # one code tree across the counted rows of the whole fire
    j.reasons += [f"data: {r}" for r in sub.reasons]
    if sub.status != ESTABLISHED:
        j.fail("b4_fire: the counted rows are not established")
    j.allowed_dirty = sub.allowed_dirty
    known = [t for t in (unit_time(u) for u in units) if t is not None]
    j.time = min(known) if known else None
    _window_bounds_data(rec, rows, j)
    fire = fire_input(pins, spec, trials, rows, acked=_acked(rec, j, ctx))
    if fire is None or len(j.reasons) > before:
        return
    _value_problems(rec, pins, fire, j, ctx)
    if pins.phase == "confirmatory":
        _confirmatory_problems(rec, pins, fetched, j, ctx)


def _confirmatory_problems(
    rec: Mapping[str, Any], pins: F.Pins, fetched: Mapping[str, Sequence[Mapping[str, Any]]], j: Judgement, ctx: Ctx
) -> None:
    """A confirmatory verdict's bindings (§14.3): its named pilot, its named engagement fire after that pilot, the
    freeze amendment, and, for a judged value, every other ledger fire voided."""
    pilot_fire = _pilot_problems(rec, pins, fetched, j, ctx)
    if pilot_fire is None:
        return
    engagement_fire = _engagement_problems(rec, pins, pilot_fire, fetched, j, ctx)
    if engagement_fire is None:
        return
    _freeze_problems(rec, pins, j, ctx)
    _order_problems(rec, pins, pilot_fire, fetched, j, ctx)
    if rec.get("verdict") in JUDGED_VALUES:
        _void_problems(rec, (pilot_fire, engagement_fire), fetched, j, ctx)


def fire_span(records: Sequence[Mapping[str, Any]]) -> tuple[float, float] | None:
    """(first, last) block-open ``utc`` of one fire's ledger records; None when empty or any is undatable. The ledger
    is append-only, so these times cannot be back-dated by a verdict (executor review round 2, finding 1)."""
    stamps = [iso_instant(e.get("utc")) for e in records]
    known = [t for t in stamps if t is not None]
    if not known or len(known) != len(stamps):
        return None
    return min(known), max(known)


def _records(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """One fire's records in a comparable form (order-free)."""
    return sorted(json.dumps(r, sort_keys=True) for r in records)


def voids(repo: Repo, ref: str) -> dict[str, dict[str, Any]]:
    """The owner's voids registry at ``ref`` (§12): fire id -> entry. Missing file: none. Raises :class:`GateError`
    on any malformed byte, so a bad registry refuses every B4 verdict and fails the obligation lint."""
    raw = repo.blob(ref, VOIDS_PATH)
    if raw is None:
        return {}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise GateError(f"{VOIDS_PATH} at {ref} is not JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"_format_version", "voids"} or data["_format_version"] != "1.0":
        raise GateError(f"{VOIDS_PATH} at {ref}: not exactly {{_format_version: '1.0', voids: [...]}}")
    if not isinstance(data["voids"], list):
        raise GateError(f"{VOIDS_PATH} at {ref}: voids is not a list")
    out: dict[str, dict[str, Any]] = {}
    for i, e in enumerate(data["voids"]):
        if (
            not isinstance(e, dict)
            or set(e) != VOID_KEYS
            or not isinstance(e["fire_id"], str)
            or not F._FIRE_ID.fullmatch(e["fire_id"])
            or not isinstance(e["reason"], str)
            or not e["reason"].strip()
            or not _iso_date(e["decided"])
        ):
            raise GateError(
                f"{VOIDS_PATH} at {ref}: entry {i} is not exactly {sorted(VOID_KEYS)} (a b4_ id, a reason, a date)"
            )
        if e["fire_id"] in out:
            raise GateError(f"{VOIDS_PATH} at {ref}: fire {e['fire_id']} is voided twice")
        out[e["fire_id"]] = e
    return out


_iso_date = O._iso_date


def _void_problems(
    rec: Mapping[str, Any],
    named: Sequence[str],
    fetched: Mapping[str, Sequence[Mapping[str, Any]]],
    j: Judgement,
    ctx: Ctx,
) -> None:
    """A judged confirmatory verdict counts only if every other fire on the ledger, at the fetched tip, is one it
    names (its pilot and its engagement fire, §14.3) or voided by the owner on the merge-base; a void naming this fire
    or a named one refuses (§12, owner 2026-12-17/18)."""
    try:
        voided = voids(ctx.repo, ctx.base)
    except GateError as exc:
        j.fail(f"b4_fire: {exc}")
        return
    own = str(rec["fire_id"])
    for fire in (own, *named):
        if fire in voided:
            j.fail(f"b4_fire: fire {fire} is voided on main ({voided[fire]['reason']!r}), so it counts for nothing")
    rest = sorted(set(fetched) - {own, *named} - set(voided))
    if rest:
        j.fail(
            f"b4_fire: {len(rest)} other fire(s) on the ledger are neither a fire this verdict names nor voided on main "
            f"({rest[:5]}): every other fire needs the owner's void (§12)"
        )


def _ok_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    return [dict(r) for r in rows if r.get("record_kind") == "harness_row" and r.get("status") == "ok"]


def _record_problems(rec: dict, rows: list[dict], spec, j: Judgement, ctx: Ctx) -> F.Pins | None:
    """The verdict's own shape, its pins and the one-verdict-per-fire rule. Returns the pins, or None after a fail."""
    kind = str_field(rec, "kind") or ""
    missing = [k for k in STAMP_KEYS if k not in rec]
    if missing:
        j.fail(f"b4_fire: the verdict does not stamp {missing}")
        return None
    fire_id = rec["fire_id"]
    if not isinstance(fire_id, str) or not F._FIRE_ID.fullmatch(fire_id):
        j.fail(f"b4_fire: fire_id {fire_id!r} is not a b4_ fire id")
        return None
    if rec.get("data") != f"{DATA_ROOT}/{fire_id}.jsonl":
        j.fail(f"b4_fire: data {rec.get('data')!r} is not {DATA_ROOT}/{fire_id}.jsonl (§6)")
    if rec.get("scope") != {"all_rows": True}:
        j.fail("b4_fire: a B4 verdict reads its whole fire (scope {'all_rows': true})")
    if not isinstance(as_dict(ctx.table.get(kind)).get("values"), list):  # a listed value is judge_verdict's check
        j.fail(f"b4_fire: the merge-base pass table gives {kind} no `values`, so no verdict of it counts")
    if not isinstance(rec.get("ledger_tip"), str) or not F._SHA40.fullmatch(rec["ledger_tip"]):
        j.fail(f"b4_fire: ledger_tip {rec.get('ledger_tip')!r} is not a full sha")
    others = [p for p, v in b4_verdicts(ctx.repo, ctx.ref).items() if v.get("fire_id") == fire_id]
    if len(others) > 1:
        j.fail(f"b4_fire: {len(others)} B4 verdicts name fire {fire_id} ({sorted(others)[:3]}): one per fire (N-3)")
    bad_kinds = sorted({kind_of(r) for r in rows} - {"harness_row", *A.MARKER_KINDS})
    if bad_kinds:
        j.fail(f"b4_fire: the fire file holds other kinds {bad_kinds}")
    pins = _pins(rec, j, ctx)
    if pins is None:
        return None
    if pins.ledger_root != LEDGER_ROOT:
        j.fail(f"b4_fire: the pins' ledger_root {pins.ledger_root[:12]} is not OB17's {LEDGER_ROOT[:12]}")
    if pins.fire_id != fire_id:
        j.fail(f"b4_fire: the pins' fire_id {pins.fire_id} is not the verdict's {fire_id}")
    if pins.phase != spec.get("phase"):
        j.fail(f"b4_fire: the pins' phase {pins.phase!r} is not {kind}'s frozen {spec.get('phase')!r}")
    elif rec.get("verdict") not in F.PHASE_VALUES.get(pins.phase, ()):
        j.fail(f"b4_fire: the value {rec.get('verdict')!r} is not one of the {pins.phase} phase's (§14.2)")
    if sorted(pins.arms) != sorted(spec.get("arms") or []):
        j.fail(f"b4_fire: the pins' arms {sorted(pins.arms)} are not {kind}'s frozen {sorted(spec.get('arms') or [])}")
    return pins


def _pins(rec: Mapping[str, Any], j: Judgement, ctx: Ctx, *, key: str = "pins") -> F.Pins | None:
    """The pins a verdict stamps, read at the MERGE-BASE and bound by sha256, then checked like the harness's
    ``load_pins``. The prereg states the pins' sha before the first row, so they are on main before any verdict over
    them; pins added in the verdict's own PR support nothing (the gate's rule for its own data, architecture
    review S2)."""
    path, want = rec.get(key), rec.get(f"{key}_sha256")
    if not isinstance(path, str) or ".." in path.split("/") or path.startswith("/"):
        j.fail(f"b4_fire: {key} {path!r} is not a repo path")
        return None
    raw = ctx.repo.blob(ctx.base, path)
    if raw is None or sha256(raw) != want:
        j.fail(f"b4_fire: {key} {path} is not on main (the merge-base) with sha256 {str(want)[:12]}")
        return None
    try:
        data = json.loads(raw)
    except ValueError as exc:
        j.fail(f"b4_fire: {key} {path} is not JSON ({exc})")
        return None
    problems = F.pins_identity_problems(data) if isinstance(data, dict) else ["not an object"]
    if problems:
        j.fail(f"b4_fire: {key} {path}: " + "; ".join(problems[:3]))
        return None
    return F.Pins(data=MappingProxyType(data), sha256=str(want))


def b4_verdicts(repo: Repo, ref: str) -> dict[str, dict]:
    """Every tracked B4 verdict under the data root at ``ref``, of any kind and value: path -> record (cached)."""
    key = f"b4_verdicts:{ref}"
    if key not in repo._cache:
        out: dict[str, dict] = {}
        for path, (mode, _oid) in repo.tree(ref).items():
            if not path.startswith(DATA_ROOT + "/") or not path.endswith(".json") or mode == "120000":
                continue
            try:
                rec = json.loads(repo.blob(ref, path) or b"")
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("record_kind") == "verdict" and rec.get("kind") in B4_KINDS:
                out[path] = rec
        repo._cache[key] = out
    return repo._cache[key]  # type: ignore[return-value]


# ─── acks (§2.3; N-3, N-6) ───────────────────────────────────────────────────────────────────────────────────


def window(rec: Mapping[str, Any]) -> tuple[float, float] | None:
    """The fire's ledger window ``(start, end)`` the verdict stamps: its first ledger push to the analyzer's live
    activity read. None when malformed, reversed or longer than :data:`WINDOW_MAX_S`."""
    w = rec.get("ledger_window")
    if not isinstance(w, dict) or set(w) != {"start", "end"}:
        return None
    start, end = iso_instant(w.get("start")), iso_instant(w.get("end"))
    if start is None or end is None or not start <= end or end - start > WINDOW_MAX_S:
        return None
    return start, end


def acks(repo: Repo, refs: Sequence[str]) -> tuple[list[Any], list[Any]]:
    """(ledger-activity acks, bypass acks): every entry, originals and corrections alike, across ``refs``."""
    ledger: list[Any] = []
    bypass: list[Any] = []
    for ref in refs:
        raw = repo.blob(ref, ACKS_PATH)
        try:
            expected = json.loads(raw) if raw else {}
        except ValueError as exc:
            raise GateError(f"{ACKS_PATH} at {ref} is not JSON: {exc}") from exc
        if not isinstance(expected, dict):
            raise GateError(f"{ACKS_PATH} at {ref} is not an object")
        for name, out in ((LEDGER_ACKS, ledger), (BYPASS_ACKS, bypass)):
            entries = expected.get(name, [])
            if not isinstance(entries, list):
                raise GateError(f"{ACKS_PATH} at {ref}: {name} is not a list")
            out.extend(entries)
    return ledger, bypass


def refusing_acks(fire_id: str, span: tuple[float, float], ledger: Sequence[Any], bypass: Sequence[Any]) -> list[str]:
    """Every ack that refuses this fire: a ledger-activity ack or a bypass ack on the ledger's ref, dated inside the
    window, whatever fire it names: ledger activity inside a fire's window is a problem for that fire, and the nightly
    checker verifies an ack's ``at`` but cannot tell a mistyped ``fire_id`` from a right one (#1982 fold delta round),
    so the ``fire_id`` parameter is not consulted (kept for the caller). An ack this rule cannot date is
    read as inside every window (fail closed; #1982 keeps an undated ack off main)."""
    start, end = span
    out = []
    for a in ledger:
        if not isinstance(a, dict):
            out.append(f"ledger-activity ack {a!r:.60}: not an object")
            continue
        named = a.get("fire_id")
        if not isinstance(named, str) or not (named == "all" or F._FIRE_ID.fullmatch(named)):
            # A typo'd or missing fire id names no fire the reader can rule out: refuse (architecture review S5).
            out.append(f"ledger-activity ack {a.get('id')!r}: fire_id {named!r} is neither 'all' nor a b4_ fire id")
            continue
        at = iso_instant(a.get("at"))
        if at is None or start <= at <= end:
            out.append(f"ledger-activity ack {a.get('id')!r} ({a.get('consequence')}, at {a.get('at')!r})")
    for a in bypass:
        if not isinstance(a, dict) or a.get("ref") not in (LEDGER_REF, "refs/heads/main"):
            out.append(f"bypass ack {a.get('id') if isinstance(a, dict) else a!r}: no recognised ref")
            continue
        if a.get("ref") != LEDGER_REF:
            continue
        at = iso_instant(a.get("at"))
        if at is None or start <= at <= end:
            out.append(f"ledger bypass ack {a.get('id')!r} (at {a.get('at')!r})")
    return out


def _ack_problems(rec: Mapping[str, Any], j: Judgement, ctx: Ctx) -> None:
    span = window(rec)
    if span is None:
        j.fail(f"b4_fire: ledger_window {rec.get('ledger_window')!r} is not an offset-dated span of at most 28 days")
        return
    checker = (ctx.repo.blob(ctx.base, CHECKER_PATH) or b"").decode("utf-8", "replace")
    if not all(marker in checker for marker in CHECKER_MARKERS):
        j.fail(f"b4_fire: main's {CHECKER_PATH} does not hold #1982's ack rules, so no ack can be read as complete")
        return
    ledger, bypass = acks(ctx.repo, [ctx.base, ctx.ref])
    hits = refusing_acks(str(rec["fire_id"]), span, ledger, bypass)
    if hits and rec.get("verdict") not in INCOMPLETE_VALUES:
        j.fail(
            f"b4_fire: {len(hits)} committed ack(s) fall in the fire's window, so it can only be INCOMPLETE (§2.3; an "
            f"owner exception silences the alarm, it never makes the fire count): {'; '.join(hits[:3])}"
        )


def _window_bounds_data(rec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], j: Judgement) -> None:
    """The stamped window covers the fire's rows: it starts at or before the first record (within
    :data:`PUSH_SLACK_S`) and ends after the last, so an analyzer cannot stamp a window that misses the time its rows
    ran."""
    span = window(rec)
    times = [float(r["ts"]) for r in rows if isinstance(r.get("ts"), (int, float)) and not isinstance(r["ts"], bool)]
    if not all(math.isfinite(t) for t in times):
        j.fail("b4_fire: a record's ts is not a finite number")
    elif span is None or not times:
        j.fail("b4_fire: the ledger window or the fire's record times cannot be read")
    elif not (span[0] <= min(times) + PUSH_SLACK_S and max(times) <= span[1]):
        # The start is GitHub's push time, the first marker the box's own clock a moment later: the same slack as the
        # ledger bound, on the start side only (wire review). 7b stamps start = min(push time, earliest ledger block-open
        # utc) (§14.6 step 3).
        j.fail("b4_fire: the stamped ledger window does not cover the fire's records")


def _window_bounds_ledger(rec: Mapping[str, Any], ledger: Sequence[Mapping[str, Any]], j: Judgement, ctx: Ctx) -> None:
    """The window starts no later than the fire's first block-open push (its record's ``utc``, plus
    :data:`PUSH_SLACK_S`) and ends no earlier than the stamped ledger tip's commit: a block that pushed its plan and
    then wrote nothing still lies inside it (executor review 4, architecture review S1)."""
    span = window(rec)
    stamps = [iso_instant(e.get("utc")) for e in ledger]
    if span is None or not stamps or any(t is None for t in stamps):
        j.fail("b4_fire: the ledger window or the ledger records' utc cannot be read")
        return
    first = min(t for t in stamps if t is not None)
    if span[0] > first + PUSH_SLACK_S:
        j.fail("b4_fire: the stamped ledger window starts after the fire's first block-open push")
    try:
        tip_time = float(ctx.repo.commit_time(str(rec["ledger_tip"])))
    except (GateError, *MALFORMED_GIT) as exc:
        j.fail(f"b4_fire: the stamped ledger tip's commit time cannot be read ({exc})")
        return
    if span[1] < tip_time:
        j.fail("b4_fire: the stamped ledger window ends before the stamped ledger tip was committed")


# ─── the confirmatory fire's pilot (owner decision 2; N-7) ───────────────────────────────────────────────────


def _pilot_problems(
    rec: Mapping[str, Any], pins: F.Pins, fetched: Mapping[str, Sequence[Mapping[str, Any]]], j: Judgement, ctx: Ctx
) -> str | None:
    """The named ``MODEL_CHOSEN`` pilot: on main by sha, judged established, its pins equal but for the pilot-free
    keys, and wholly BEFORE this fire on the ledger (its last push before this fire's first, and no block pushed after
    its stamped tip; §12.1 S3). Returns the pilot's fire id, or None after a fail."""
    pilot = rec.get("pilot_verdict")
    if not isinstance(pilot, dict) or not isinstance(pilot.get("path"), str):
        j.fail("b4_fire: a confirmatory verdict names no pilot_verdict {path, sha256}")
        return None
    raw = ctx.repo.blob(ctx.base, pilot["path"])
    if raw is None or sha256(raw) != pilot.get("sha256"):
        j.fail(f"b4_fire: the pilot verdict {pilot['path']} is not on main (the merge-base) with its stamped sha256")
        return None
    try:
        prec = json.loads(raw)
    except ValueError:
        j.fail(f"b4_fire: the pilot verdict {pilot['path']} is not JSON")
        return None
    if not isinstance(prec, dict) or prec.get("kind") != PILOT_KIND or prec.get("verdict") != PILOT_CHOSEN:
        j.fail(f"b4_fire: {pilot['path']} is not a {PILOT_KIND} reading {PILOT_CHOSEN}")
        return None
    pilot_span, span = window(prec), window(rec)
    if pilot_span is None or span is None or pilot_span[1] > span[0]:
        j.fail("b4_fire: the pilot's ledger window does not end before the confirmatory fire's begins")
        return None
    judged = judge_entry(pilot["path"], ctx)  # a pilot kind's rule never recurses: it names no pilot of its own
    if judged.status != ESTABLISHED:
        j.fail(f"b4_fire: the pilot verdict {pilot['path']} is {judged.status}: " + "; ".join(judged.reasons[:2]))
        return None
    pilot_pins = _pins(prec, j, ctx)
    if pilot_pins is None:
        return None
    problems = F.pilot_equality_problems(pilot_pins.data, pins.data)
    if problems:
        j.fail("b4_fire: the confirmatory pins are not the chosen pilot's: " + "; ".join(problems[:3]))
        return None
    if _voided_named(pilot_pins.fire_id, "pilot", j, ctx):
        return None
    return _pilot_ledger_problems(rec, prec, pilot_pins, fetched, j, ctx)


def _voided_named(fire_id: str, label: str, j: Judgement, ctx: Ctx) -> bool:
    """Whether a named fire (the pilot, the engagement fire) is voided on main, failing the judgement if so (§14.3:
    a named fire must not be voided, whatever this verdict's value; ``_void_problems`` adds the rest of the ledger
    for judged values only)."""
    try:
        voided = voids(ctx.repo, ctx.base)
    except GateError as exc:
        j.fail(f"b4_fire: {exc}")
        return True
    if fire_id in voided:
        j.fail(f"b4_fire: the named {label} fire {fire_id} is voided on main ({voided[fire_id]['reason']!r})")
        return True
    return False


def _pilot_ledger_problems(
    rec: Mapping[str, Any],
    prec: Mapping[str, Any],
    pilot_pins: F.Pins,
    fetched: Mapping[str, Sequence[Mapping[str, Any]]],
    j: Judgement,
    ctx: Ctx,
    *,
    label: str = "pilot",
) -> str | None:
    """The earlier fire ``prec`` names (the pilot, or the engagement fire, §14.3) is wholly before this one on the
    ledger, and pushed no block after its own stamped tip (§12.1 S3). Returns its fire id, or None after a fail."""
    fire = pilot_pins.fire_id
    tip = prec.get("ledger_tip")
    if not isinstance(tip, str) or not F._SHA40.fullmatch(tip):
        j.fail(f"b4_fire: the {label} verdict's ledger_tip {tip!r} is not a full sha")
        return None
    theirs, ours = fire_span(fetched.get(fire, [])), fire_span(fetched.get(str(rec["fire_id"]), []))
    if theirs is None or ours is None or not theirs[1] < ours[0]:
        j.fail(f"b4_fire: the {label} fire {fire}'s last push does not precede this fire's first on the ledger")
        return None
    try:
        stamped = ledger_fires_at(ctx.repo, pilot_pins.ledger_root, tip)
    except (A.LedgerUnavailable, GateError) as exc:
        j.fail(f"b4_fire: the {label}'s stamped ledger cannot be read: {exc}")
        return None
    if _records(stamped.get(fire, [])) != _records(fetched.get(fire, [])):
        j.fail(f"b4_fire: the {label} fire {fire} pushed blocks after its stamped ledger tip (§12.1)")
        return None
    return fire


# ─── 7b: the value, recomputed (approach note §14.6, §14.7) ──────────────────────────────────────────────────


def trial_entry(
    pair: tuple[str, int], state: A.TrialState, rows: Sequence[Mapping[str, Any]], ledger: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Any], list[dict]]:
    """One finished trial as the analysis reads it, and its passing final attempt's rows (empty when it failed).
    Every consumed attempt but a passing final one counts as failed (owner decision 3)."""
    consumed, _ = A.consumed_attempts(pair, rows, ledger)
    passed = state.result == "pass"
    final_rows: list[dict] = []
    if passed:
        final = (*pair, max(consumed))
        final_rows = [r for r in _ok_rows(rows) if A._attempt_key(r) == final]
    trial = {
        "scenario": pair[0],
        "trial": pair[1],
        "final": "pass" if passed else "fail",
        "failed_attempts": len(consumed) - (1 if passed else 0),
        "rows": {str(r.get("arm")): r for r in final_rows},
    }
    return trial, final_rows


def fire_input(
    pins: F.Pins,
    spec: Mapping[str, Any],
    trials: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    acked: bool | None,
) -> dict[str, Any] | None:
    """The :func:`_b4_analysis.analyze` input, built the same way by the gate and the analyzer: the fire's frozen
    trials, every record of the fire unshaped (the pinned analysis picks the sessions and reads their fields itself,
    so a later edit here cannot change what a session means; §14.7), and whether an ack fell in its window. None
    when ``acked`` could not be read (the caller has failed the judgement). The trials' attempt counts are
    ``_b4_attempts``' and are not pinned: the residual Amendment 1 states (owner decision 28)."""
    if acked is None:
        return None
    sessions = [dict(r) for r in rows]
    return {
        "phase": pins.phase,
        "fire_id": pins.fire_id,
        "seed_base": pins.data.get("seed_base"),
        "n": len(spec["trials"]),
        "acked": acked,
        "trials": [dict(t) for t in trials],
        "sessions": sessions,
    }


def _acked(rec: Mapping[str, Any], j: Judgement, ctx: Ctx) -> bool | None:
    """Whether a committed ack, at the commit the analyzer read the acks at (``acks_commit``, an ancestor of main),
    falls in the fire's window (decisions 16, 24): the analysis's ``acked`` input. None after a fail."""
    commit, span = rec.get("acks_commit"), window(rec)
    if not isinstance(commit, str) or not F._SHA40.fullmatch(commit) or span is None:
        j.fail(f"b4_fire: acks_commit {commit!r} is not a full sha, or the window cannot be read")
        return None
    try:
        on_main = ctx.repo.ancestry(commit, ctx.base)
        ledger, bypass = acks(ctx.repo, [commit])
    except (GateError, *MALFORMED_GIT) as exc:
        j.fail(f"b4_fire: the acks at {commit[:12]} cannot be read: {exc}")
        return None
    if on_main is not True:
        j.fail(f"b4_fire: acks_commit {commit[:12]} is not an ancestor of main (the merge-base)")
        return None
    return bool(refusing_acks(str(rec["fire_id"]), span, ledger, bypass))


def load_analysis(repo: Repo, commit: str):
    """``analyze`` from :data:`ANALYSIS_PATH` as the blob at ``commit`` (§14.7, decision 13), compiled into a fresh
    namespace, so a later edit to the file never changes an earlier verdict's recompute.

    This is NOT a containment boundary. The code it runs is trusted because ``commit`` is a reviewed first-parent commit of main
    (the pins' checks), where the AST test held the file to the stdlib. The ``__import__`` allow-list
    (:data:`ANALYSIS_IMPORTS`) and the dropped ``exec``/``eval``/``compile``/``open``/``input`` only catch drift
    into a repo or other import at load time: an allowed module still re-exports ``sys``. Raises
    :class:`GateError`."""
    key = f"b4_analysis:{commit}"
    if key in repo._cache:
        return repo._cache[key]
    raw = repo.blob(commit, ANALYSIS_PATH)
    if raw is None:
        raise GateError(f"{ANALYSIS_PATH} does not exist at the pinned commit {commit[:12]} (7b predates the pins)")
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002 (the builtin's signature)
        if level != 0 or name not in ANALYSIS_IMPORTS:
            raise ImportError(f"{ANALYSIS_PATH} at {commit[:12]} may not import {name!r}")
        return real_import(name, globals, locals, fromlist, level)

    allowed = {k: v for k, v in vars(builtins).items() if k not in ("exec", "eval", "compile", "open", "input")}
    allowed["__import__"] = guarded
    namespace: dict[str, Any] = {"__name__": f"_b4_analysis_at_{commit[:12]}", "__builtins__": allowed}
    try:
        exec(compile(raw.decode("utf-8"), f"{commit[:12]}:{ANALYSIS_PATH}", "exec"), namespace)  # noqa: S102
    except (SyntaxError, ImportError, UnicodeDecodeError) as exc:
        raise GateError(f"{ANALYSIS_PATH} at {commit[:12]} does not load: {exc}") from exc
    analyze = namespace.get("analyze")
    if not callable(analyze):
        raise GateError(f"{ANALYSIS_PATH} at {commit[:12]} has no analyze()")
    repo._cache[key] = analyze
    return analyze


def _without_intervals(analysis: Mapping[str, Any]) -> Any:
    """The analysis as JSON, with the reported-only bootstrap intervals dropped (never recomputed, §14.6 step 8)."""
    out = json.loads(json.dumps(analysis))
    if isinstance(out.get("reported"), dict):
        out["reported"].pop("intervals", None)
    return out


def _changed(rec: Mapping[str, Any], j: Judgement, ctx: Ctx) -> bool:
    """Whether this PR adds or changes the verdict or its data: only then is the value recomputed (§14.7). Otherwise
    the append-only lint and the sha binding hold what an earlier PR's gate recomputed."""
    return any(ctx.repo.blob(ctx.base, p) != ctx.repo.blob(ctx.ref, p) for p in (j.path, str(rec.get("data"))))


def _value_problems(rec: Mapping[str, Any], pins: F.Pins, fire: Mapping[str, Any], j: Judgement, ctx: Ctx) -> None:
    """The verdict's value is the analysis's at ``pins.commit`` (decisions 13, 14): the stamped analysis names the
    value and the phase, the verdict ran there, and, in a PR that adds or changes it, a recompute over the bound
    data equals the stamp."""
    analysis = rec.get("analysis")
    if not isinstance(analysis, dict) or analysis.get("verdict") != rec.get("verdict"):
        j.fail("b4_fire: the verdict stamps no analysis whose value is its own (§14.6 step 10)")
        return
    if analysis.get("phase") != pins.phase or analysis.get("fire_id") != pins.fire_id:
        j.fail("b4_fire: the stamped analysis is not this fire's phase and fire_id")
        return
    executed = as_dict(rec.get("provenance")).get("executed_git_hash")
    if executed != pins.commit:
        j.fail(f"b4_fire: the analyzer ran at {str(executed)[:12]}, not the pinned commit (decision 13)")
        return
    if not _changed(rec, j, ctx):
        return
    try:
        analyze = load_analysis(ctx.repo, pins.commit)
        got = analyze({**fire, "report_intervals": False})
    except GateError as exc:
        j.fail(f"b4_fire: {exc}")
        return
    except ValueError as exc:  # the blob's AnalysisError: the bound data is not a well-formed fire
        j.fail(f"b4_fire: the analysis refuses the bound fire: {exc}")
        return
    if _without_intervals(got) != _without_intervals(analysis):
        j.fail("b4_fire: the stamped analysis differs from the recompute at the pinned commit (§14.7)")


# ─── 7b: the confirmatory fire's engagement fire and freeze amendment (§14.3, §14.7) ─────────────────────────


def first_parent_added(repo: Repo, base: str, path: str) -> int | None:
    """The first-parent merge time (``%ct``) at which ``path`` was added on ``base``'s line, as
    ``lint_prereg_precedes_data`` dates a declaration; None when it never was."""
    key = f"fp_added:{base}:{path}"
    if key not in repo._cache:
        repo._cache[key] = P.first_commit_time(repo.root, base, Path(path))
    return repo._cache[key]  # type: ignore[return-value]


def _engagement_problems(
    rec: Mapping[str, Any],
    pins: F.Pins,
    pilot_fire: str,
    fetched: Mapping[str, Sequence[Mapping[str, Any]]],
    j: Judgement,
    ctx: Ctx,
) -> str | None:
    """The named engagement fire (§14.3): its ``ENGAGEMENT_REPORTED`` verdict on main by sha, judged established,
    committed by this fire's window start; its pins equal but for :data:`_b4_fence.ENGAGEMENT_FREE_KEYS` with
    disjoint seeds; wholly after the pilot and before this fire on the ledger. Returns its fire id, or None."""
    named = rec.get("engagement_verdict")
    if not isinstance(named, dict) or set(named) != {"path", "sha256"} or not isinstance(named.get("path"), str):
        j.fail("b4_fire: a confirmatory verdict names no engagement_verdict {path, sha256} (§14.3)")
        return None
    path = named["path"]
    raw = ctx.repo.blob(ctx.base, path)
    if raw is None or sha256(raw) != named["sha256"]:
        j.fail(f"b4_fire: the engagement verdict {path} is not on main (the merge-base) with its stamped sha256")
        return None
    try:
        erec = json.loads(raw)
    except ValueError:
        j.fail(f"b4_fire: the engagement verdict {path} is not JSON")
        return None
    if not isinstance(erec, dict) or erec.get("kind") != ENGAGEMENT_KIND or erec.get("verdict") != ENGAGEMENT_REPORTED:
        j.fail(f"b4_fire: {path} is not a {ENGAGEMENT_KIND} reading {ENGAGEMENT_REPORTED}")
        return None
    added, span = first_parent_added(ctx.repo, ctx.base, path), window(rec)
    if added is None or span is None or added > span[0]:
        j.fail(f"b4_fire: the engagement verdict {path} was not merged on main by this fire's window start")
        return None
    judged = judge_entry(path, ctx)  # an engagement kind's rule names no pilot or engagement of its own
    if judged.status != ESTABLISHED:
        j.fail(f"b4_fire: the engagement verdict {path} is {judged.status}: " + "; ".join(judged.reasons[:2]))
        return None
    epins = _pins(erec, j, ctx)
    if epins is None:
        return None
    problems = F.engagement_equality_problems(epins.data, pins.data) + F.seed_overlap_problems(
        epins.data,
        pins.data,
        as_dict(as_dict(ctx.table.get(ENGAGEMENT_KIND)).get("complete")).get("trials") or [],
        as_dict(as_dict(ctx.table.get(str_field(rec, "kind") or "")).get("complete")).get("trials") or [],
    )
    if problems:
        j.fail("b4_fire: the confirmatory pins are not its engagement fire's: " + "; ".join(problems[:3]))
        return None
    if _voided_named(epins.fire_id, "engagement", j, ctx):
        return None
    theirs, pilot = fire_span(fetched.get(epins.fire_id, [])), fire_span(fetched.get(pilot_fire, []))
    if theirs is None or pilot is None or not pilot[1] < theirs[0]:
        j.fail(f"b4_fire: the pilot fire's last push does not precede the engagement fire {epins.fire_id}'s first")
        return None
    return _pilot_ledger_problems(rec, erec, epins, fetched, j, ctx, label="engagement")


def _amendment_text(text: str, number: int) -> str:
    """Amendment ``number``'s body, as ``lint_prereg_precedes_data`` reads it (:func:`P.amendment_body`)."""
    return P.amendment_body(text, number)


def amendment_histories(repo: Repo, base: str) -> dict[int, P.AmendmentHistory]:
    """The prereg's amendments on ``base``'s first-parent line (``P.amendment_history``), read once per base."""
    key = f"amendment_history:{base}"
    if key not in repo._cache:
        repo._cache[key] = P.amendment_history(repo.root, base, Path(PREREG_PATH))
    return repo._cache[key]  # type: ignore[return-value]


def frozen_amendments(repo: Repo, base: str) -> dict[int, tuple[int, str]]:
    """Each amendment unchanged since it first appeared on ``base``'s line: ``{number: (first time, its body)}``. An
    amendment edited or removed after it first appeared is left out: a pre-data statement edited after data is not
    pre-data (§14.7; review round 1, the freeze sha and the candidate list)."""
    return {n: (h.first_time, h.versions[0]) for n, h in amendment_histories(repo, base).items() if h.frozen}


def _freeze_problems(rec: Mapping[str, Any], pins: F.Pins, j: Judgement, ctx: Ctx) -> None:
    """The freeze amendment (N-8 as §11.2 corrects it; §14.7): the prereg at the merge-base holds a scoped PRE-DATA
    amendment naming ``<fire_id>.jsonl`` whose text states the confirmatory pins' sha256, declared on main's first
    parent line at or before the window start."""
    span, entry = window(rec), f"{pins.fire_id}.jsonl"
    try:
        history = P.declaration_history(ctx.repo.root, ctx.base, Path(PREREG_PATH))
        frozen = frozen_amendments(ctx.repo, ctx.base)
    except (P.LintError, *MALFORMED_GIT) as exc:
        j.fail(f"b4_fire: the prereg's amendments cannot be read: {exc}")
        return
    # The sha must be in the amendment's text as first declared and never edited since: a sha written into an
    # amendment after data would otherwise pass (review round 1, wire S3).
    times = [  # a scope is part of its amendment, so it is declared no earlier than the amendment first appeared
        t
        for (number, named), t in history.get("scoped", {}).items()
        if named == entry and number in frozen and pins.sha256 in frozen[number][1]
    ]
    if span is None or not times or min(times) > span[0]:
        j.fail(
            f"b4_fire: no scoped PRE-DATA amendment for {entry} stating the pins sha {pins.sha256[:12]} was on main by "
            "the window start (the freeze amendment)"
        )


# ─── 7b: the candidate order (decisions 10, 22, 27 and 30; §14.5) ────────────────────────────────────────────


def _skip_commits(repo: Repo, base: str) -> dict[str, str]:
    """Each skipped candidate's first first-parent commit on ``base`` whose skips registry names it. Raises
    :class:`_b4_order.OrderError` on a malformed historical registry."""
    out: dict[str, str] = {}
    for sha in repo.git("log", "--first-parent", "--reverse", "--format=%H", base, "--", O.SKIPS_PATH).split():
        for candidate in O.parse_skips(repo.blob(sha, O.SKIPS_PATH), sha):
            out.setdefault(candidate, sha)
    return out


def _order_verdicts(
    rec_path: str, fetched: Mapping[str, Sequence[Mapping[str, Any]]], j: Judgement, ctx: Ctx
) -> list[O.OrderVerdict] | None:
    """Every committed pilot and confirmatory B4 verdict on main that judges established, voided or not (§14.5: a
    void releases only the cross-fire rule), as the order reads it. They are judged with ``reading_order`` set, so
    their own order is not re-read and two verdicts never judge each other in a loop (a verdict judged that way is
    still judged in full when the gate reaches it on its own). None after a fail."""
    out: list[O.OrderVerdict] = []
    inner = replace(ctx, reading_order=True)
    for path, v in sorted(b4_verdicts(ctx.repo, ctx.base).items()):
        if path == rec_path or v.get("kind") not in (PILOT_KIND, "b4_verdict", "b4_narrow_verdict"):
            continue
        if judge_entry(path, inner).status != ESTABLISHED:
            continue  # an unestablished verdict passes no candidate: the order fails closed
        vpins = _pins(v, Judgement(path=path), ctx)
        span = fire_span(fetched.get(vpins.fire_id, [])) if vpins is not None else None
        identity = O.candidate_key(vpins.data) if vpins is not None else None
        if vpins is None or span is None or identity is None:
            j.fail(f"b4_fire: the established verdict {path} has no readable pins, identity or ledger span")
            return None
        out.append(O.OrderVerdict(identity, vpins.phase, str(v.get("verdict")), span[0], vpins.fire_id))
    return out


_CANDIDATES_LINE = re.compile(r"^\s*B4 candidates \(machine-readable\): `(.*)`\s*$", re.M)


def prereg_candidates(
    history: Mapping[int, P.AmendmentHistory], declared: Sequence[int]
) -> tuple[list[str], int] | None:
    """The prereg's candidate list (decisions 22, 30): the JSON array on the ``B4 candidates (machine-readable)`` line
    of the highest-numbered amendment that has EVER carried one, with that amendment's first time. That amendment must
    be a declared PRE-DATA one (``declared``) and unchanged since it first appeared: a later list that was edited or
    removed never lets an earlier one count again (delta review, S1). None otherwise, or when the line is not a list
    of distinct non-empty strings."""
    carriers = [n for n, h in history.items() if any(_CANDIDATES_LINE.search(v) for v in h.versions)]
    if not carriers:
        return None
    number = max(carriers)
    h = history[number]
    if not h.frozen or number not in declared:
        return None
    found = _CANDIDATES_LINE.findall(h.versions[0])
    if not found:
        return None
    try:
        value = json.loads(found[-1])
    except ValueError:
        return None
    ok = isinstance(value, list) and all(isinstance(c, str) and c for c in value) and len(set(value)) == len(value)
    return (value, h.first_time) if ok else None


def _stated_candidates(fetched: Mapping[str, Sequence[Mapping[str, Any]]], j: Judgement, ctx: Ctx) -> list[str] | None:
    """The time-bound candidate list (decision 30): stated in a frozen PRE-DATA amendment first merged before the
    first block-open on the whole B4 ledger. None after a fail."""
    try:
        amendments = amendment_histories(ctx.repo, ctx.base)
        history = P.declaration_history(ctx.repo.root, ctx.base, Path(PREREG_PATH))
    except (P.LintError, *MALFORMED_GIT) as exc:
        j.fail(f"b4_fire: the prereg's amendments cannot be read: {exc}")
        return None
    declared = sorted({*history.get("unscoped", {}), *(n for n, _ in history.get("scoped", {}))})
    stated = prereg_candidates(amendments, declared)
    spans = [fire_span(recs) for recs in fetched.values()]
    if any(span is None for span in spans):  # an undatable fire could be the first: never skip it (delta review)
        j.fail("b4_fire: a fire on the ledger has an undatable block-open, so the first B4 block-open is unknown")
        return None
    opens = [span[0] for span in spans if span is not None]
    if stated is None or not opens or stated[1] > min(opens):
        j.fail(
            "b4_fire: the prereg states no candidate list in a PRE-DATA amendment, unchanged since declared and on "
            "main before the first B4 block-open (decision 30)"
        )
        return None
    return stated[0]


def _order_problems(
    rec: Mapping[str, Any],
    pins: F.Pins,
    pilot_fire: str,
    fetched: Mapping[str, Sequence[Mapping[str, Any]]],
    j: Judgement,
    ctx: Ctx,
) -> None:
    """The confirmatory's model is the prereg's first candidate not passed, its latest pilot the named
    ``MODEL_CHOSEN`` one, and every skip landed before the later candidates' fires (§14.5)."""
    if ctx.reading_order:
        return  # judged for another verdict's order: that verdict reads the order once, for all
    chosen = O.candidate_key(pins.data)
    candidates = as_dict(as_dict(ctx.table.get(PILOT_KIND)).get("complete")).get("candidates") or []
    if chosen is None:
        j.fail("b4_fire: the confirmatory pins name no served_identity, so the candidate order cannot be read")
        return
    try:
        skipped = O.skips(ctx.repo, ctx.base)
        added = _skip_commits(ctx.repo, ctx.base)
        voided = voids(ctx.repo, ctx.base)
    except (O.OrderError, GateError, *MALFORMED_GIT) as exc:
        j.fail(f"b4_fire: the candidate order cannot be read: {exc}")
        return
    stated = _stated_candidates(fetched, j, ctx)
    if stated is None:
        return
    if stated != candidates:
        j.fail(f"b4_fire: the pass table's candidates {candidates!r} are not the prereg's stated list {stated!r}")
        return
    verdicts = _order_verdicts(j.path, fetched, j, ctx)
    if verdicts is None:
        return
    problems = O.order_problems(chosen, candidates, verdicts, skipped, pilot_fire=pilot_fire)
    owner = {v.fire_id: v.candidate for v in verdicts}
    unverdicted = [f for f in fetched if f not in owner and f not in voided]
    later: dict[str, list[str]] = {}
    for c in candidates:  # an unverdicted fire counts as every candidate's (§14.5: later than any skip)
        fires = [f for f in fetched if f not in voided and (owner.get(f) == c or f in unverdicted)]
        later[c] = sorted({str(e.get("commit")) for f in fires for e in fetched[f]})
    problems += O.skip_timing_problems(
        {c: added.get(c, "") for c in skipped},
        later,
        candidates,
        lambda a, b: a in ctx.repo.first_parents(b),
    )
    if problems:
        j.fail("b4_fire: the candidate order (§14.5): " + "; ".join(problems[:3]))
