"""B4 attempts: which attempt of which trial a block may run, and the one verdict on an attempt.

Design: docs/plans/b4_harness_fence_approach.md, §Revision 4 (prereg build prerequisite 9) and its design rounds 1–4;
owner decisions OB9–OB16 in docs/experiments/b4_exp37_floors_prereg.md.

A fire is one data file, appended block by block; each block is one harness run. The file holds harness rows and
three marker kinds this module defines:
- ``b4_attempt_open``: written, flushed and fsynced before an attempt's first sim;
- ``b4_attempt_close``: written when the attempt ends, with a TYPED cause;
- ``b4_block_close``: written when the block ends on a typed cause, listing the planned attempts it never opened.

Before its first ``attempt_open``, every block pushes a block-open record to the ``b4-fire-ledger`` branch (OB15).
Those pushed records are the ``ledger`` argument below; the caller fetches them, so this module stays pure.

The rules (one place, shared by the harness's eligibility check and the analyzer, S1):
- A trial is ``(scenario, trial_pair_id)``, with at most two attempts; its result is its LAST attempt (OB9).
- An attempt is CONSUMED when it was opened, or when a pushed block planned it and that block wrote no
  ``block_close`` (an untyped stop). A planned attempt that a ``block_close`` lists as ``not_started`` is not.
- An untyped stop (a consumed attempt with no ``attempt_close``) makes the trial EXHAUSTED (OB16).
- Attempt 1 passing → DECIDED. Attempt 1 failing → attempt 2 is next. Attempt 2 consumed → EXHAUSTED.
- An attempt passes only when :func:`attempt_verdict` returns no reason: its markers, every pinned arm exactly once,
  one harness run, the per-row fence (both layers) and the evidence gate.

No ``maxim`` import. OB14: the verdict is only given from a checkout at the pinned commit with a clean tree
(:func:`pinned_checkout_problems`); the harness refuses to start otherwise, and the analyzer gives no verdict.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import _b4_fence as F

OPEN = "b4_attempt_open"
CLOSE = "b4_attempt_close"
BLOCK_CLOSE = "b4_block_close"
MARKER_KINDS = (OPEN, CLOSE, BLOCK_CLOSE)
# The typed causes. "complete" is the only one an attempt can pass with. Exit codes: block halt 6, cost cap 3,
# systemic LLM failure 5. Anything else (a signal, a kill, an uncaught error) writes no close: an untyped stop.
COMPLETE = "complete"
TYPED_CAUSES = (COMPLETE, "block_halt", "cost_cap", "systemic_llm")

PairKey = tuple[str, int]
AttemptKey = tuple[str, int, int]
EvidenceJudge = Callable[[Sequence[Mapping[str, Any]]], list[str]]


@dataclasses.dataclass(frozen=True)
class FireIdentity:
    """What every record of one fire shares (OB10, OB11, OB15). Harness- and analyzer-local, never persisted, so
    CC3 does not apply."""

    fire_id: str
    pins_sha256: str
    commit: str

    @classmethod
    def of(cls, pins: F.Pins) -> FireIdentity:
        return cls(fire_id=pins.fire_id, pins_sha256=pins.sha256, commit=pins.commit)

    def stamp(self) -> dict[str, str]:
        return {"fire_id": self.fire_id, "pins_sha256": self.pins_sha256, "commit": self.commit}


# ─── records ─────────────────────────────────────────────────────────────

# The persistence envelope (CLAUDE.md, the _format_version invariant) of the markers and the ledger record.
FORMAT_VERSION = "1.0"


def utc_iso(now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))


def _marker(kind: str, b4: dict[str, Any], now: float, key: AttemptKey | None = None) -> dict[str, Any]:
    """A marker line. It carries the envelope, ``mock: False`` and an epoch ``ts`` like the rows beside it, so a
    reader that requires those on every line (the evidence gate, the prereg lint) is not tripped by their absence."""
    pair = {"scenario": key[0], "trial_pair_id": key[1]} if key is not None else {}
    return {
        "_format_version": FORMAT_VERSION,
        "record_kind": kind,
        "mock": False,
        **pair,
        "b4": b4,
        "ts": now,
        "wall_clock_iso": utc_iso(now),
    }


def attempt_open_record(
    fire: FireIdentity, run_id: str, key: AttemptKey, arms: Sequence[str], chain_order: Sequence[str], now: float
) -> dict[str, Any]:
    """``arms`` stays in pinned order (the verdict compares it to the pins in order); ``chain_order`` is the order
    drawn from the trial's seed, committed here before the attempt's first sim (docs/plans/b4_prereq6_harness_approach.md)."""
    b4 = {
        **fire.stamp(),
        "harness_run_id": run_id,
        "attempt": key[2],
        "arms": list(arms),
        "chain_order": list(chain_order),
    }
    return _marker(OPEN, b4, now, key)


def attempt_close_record(fire: FireIdentity, run_id: str, key: AttemptKey, cause: str, now: float) -> dict[str, Any]:
    if cause not in TYPED_CAUSES:
        raise ValueError(f"attempt_close cause {cause!r} is not typed {TYPED_CAUSES}")
    return _marker(CLOSE, {**fire.stamp(), "harness_run_id": run_id, "attempt": key[2], "cause": cause}, now, key)


def block_close_record(
    fire: FireIdentity, run_id: str, cause: str, not_started: Iterable[AttemptKey], now: float
) -> dict[str, Any]:
    if cause not in TYPED_CAUSES:
        raise ValueError(f"block_close cause {cause!r} is not typed {TYPED_CAUSES}")
    b4 = {
        **fire.stamp(),
        "harness_run_id": run_id,
        "cause": cause,
        "not_started": [list(k) for k in sorted(not_started)],
    }
    return _marker(BLOCK_CLOSE, b4, now)


LEDGER_KEYS = frozenset({"_format_version", "fire_id", "pins_sha256", "commit", "harness_run_id", "planned", "utc"})


def ledger_record(fire: FireIdentity, run_id: str, planned: Iterable[AttemptKey], now: float) -> dict[str, Any]:
    """The block-open record pushed to ``b4-fire-ledger`` (OB15). Only :data:`LEDGER_KEYS`: no host, path or user
    name."""
    return {
        "_format_version": FORMAT_VERSION,
        **fire.stamp(),
        "harness_run_id": run_id,
        "planned": [list(k) for k in sorted(planned)],
        "utc": utc_iso(now),
    }


# ─── reading ─────────────────────────────────────────────────────────────


def _b4(rec: Mapping[str, Any]) -> Mapping[str, Any]:
    block = rec.get("b4")
    return block if isinstance(block, dict) else {}


def _attempt_key(rec: Mapping[str, Any]) -> AttemptKey | None:
    scenario, trial, attempt = rec.get("scenario"), rec.get("trial_pair_id"), _b4(rec).get("attempt")
    if not isinstance(scenario, str) or not F._is_int(trial) or not F._is_int(attempt):
        return None
    return (scenario, trial, attempt)


def _key_list(value: Any) -> list[AttemptKey] | None:
    """A JSON list of [scenario, trial, attempt] triples, or None when any entry is malformed."""
    if not isinstance(value, list):
        return None
    out = []
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not isinstance(item[0], str)
            or not F._is_int(item[1])
            or not F._is_int(item[2])
        ):
            return None
        out.append((item[0], item[1], item[2]))
    return out


def _of_kind(records: Sequence[Mapping[str, Any]], kind: str) -> list[Mapping[str, Any]]:
    return [r for r in records if r.get("record_kind") == kind]


# ─── fire-level problems (the analyzer's INCOMPLETE; the harness refuses to start) ─────


def fire_problems(
    records: Sequence[Mapping[str, Any]], ledger: Sequence[Mapping[str, Any]], fire: FireIdentity
) -> list[str]:
    """Every reason the fire as a whole cannot be judged. Never a per-row failure, so it can never feed the attempt
    rule (D1): the harness refuses to start a block, and the analyzer returns INCOMPLETE."""
    out: list[str] = []
    for i, rec in enumerate(records, 1):
        kind = rec.get("record_kind")
        if kind not in ("harness_row", *MARKER_KINDS):
            out.append(f"record {i}: kind {kind!r} is not a B4 record")
            continue
        b4 = _b4(rec)
        for name, want in fire.stamp().items():
            if b4.get(name) != want:
                out.append(f"record {i}: {name} {b4.get(name)!r} is not this fire's {want!r}")
        if not b4.get("harness_run_id"):
            out.append(f"record {i}: no harness_run_id")
        if kind == "harness_row" and rec.get("status") == "ok":
            sims = rec.get("sims")
            executed = (
                sims[0].get("executed_git_hash")
                if isinstance(sims, list) and sims and isinstance(sims[0], dict)
                else None
            )
            if executed != fire.commit:
                out.append(f"record {i}: executed commit {executed!r} is not this fire's {fire.commit!r}")
    out.extend(_ledger_problems(records, ledger, fire))
    out.extend(_marker_problems(records))
    return out


def _ledger_problems(
    records: Sequence[Mapping[str, Any]], ledger: Sequence[Mapping[str, Any]], fire: FireIdentity
) -> list[str]:
    out: list[str] = []
    planned_by_run: dict[str, set[AttemptKey]] = {}
    for j, entry in enumerate(ledger, 1):
        if set(entry) != LEDGER_KEYS or entry.get("_format_version") != FORMAT_VERSION:
            out.append(f"ledger record {j}: keys {sorted(entry)} or format version are not the closed set")
        for name, want in fire.stamp().items():
            if entry.get(name) != want:
                out.append(f"ledger record {j}: {name} {entry.get(name)!r} is not this fire's {want!r}")
        run_id = entry.get("harness_run_id")
        planned = _key_list(entry.get("planned"))
        if not isinstance(run_id, str) or not run_id or planned is None:
            out.append(f"ledger record {j}: malformed run id or planned list")
            continue
        if run_id in planned_by_run:
            out.append(f"ledger: two block-open records for run {run_id}")
        planned_by_run[run_id] = set(planned)
    for i, rec in enumerate(records, 1):
        run_id = _b4(rec).get("harness_run_id")
        if run_id and run_id not in planned_by_run:
            out.append(f"record {i}: run {run_id} pushed no block-open record (OB15)")
        if rec.get("record_kind") in (OPEN, "harness_row"):
            key = _attempt_key(rec)
            if run_id in planned_by_run and key is not None and key not in planned_by_run[run_id]:
                out.append(f"record {i}: attempt {key} was not in run {run_id}'s pushed plan")
    opened_by_run: dict[str, set[AttemptKey]] = {}
    for rec in _of_kind(records, OPEN):
        key = _attempt_key(rec)
        if key is not None:
            opened_by_run.setdefault(str(_b4(rec).get("harness_run_id")), set()).add(key)
    for i, rec in enumerate(records, 1):
        if rec.get("record_kind") != BLOCK_CLOSE:
            continue
        run_id = str(_b4(rec).get("harness_run_id"))
        listed = _key_list(_b4(rec).get("not_started"))
        expected = planned_by_run.get(run_id, set()) - opened_by_run.get(run_id, set())
        if listed is not None and set(listed) != expected:
            # Round 4: an omitted attempt would be neither opened nor consumed; an extra one would be returned.
            out.append(
                f"record {i}: not_started {sorted(listed)} != run {run_id}'s planned-but-unopened {sorted(expected)}"
            )
    return out


def _marker_problems(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Consistency of the markers (round 4 hardening): one open per attempt, a close only after an open in the same
    run, at most one block_close per run and after that run's last attempt record, and no opened attempt listed as
    not started."""
    out: list[str] = []
    opened: dict[AttemptKey, tuple[int, str]] = {}
    closed: set[AttemptKey] = set()
    last_attempt_record: dict[str, int] = {}
    block_closes: dict[str, int] = {}
    for i, rec in enumerate(records, 1):
        kind, b4 = rec.get("record_kind"), _b4(rec)
        run_id = str(b4.get("harness_run_id"))
        if kind in (OPEN, CLOSE, "harness_row"):
            if run_id in block_closes:
                out.append(f"record {i}: written after run {run_id}'s block_close")
            last_attempt_record[run_id] = i
            key = _attempt_key(rec)
            if key is None:
                out.append(f"record {i}: no (scenario, trial, attempt) key")
                continue
            if kind == OPEN:
                if key in opened:
                    out.append(f"record {i}: attempt {key} opened twice")
                opened[key] = (i, run_id)
            elif kind == CLOSE:
                if key not in opened or opened[key][1] != run_id:
                    out.append(f"record {i}: attempt {key} closed without an open in the same run")
                if key in closed:
                    out.append(f"record {i}: attempt {key} closed twice")
                if b4.get("cause") not in TYPED_CAUSES:
                    out.append(f"record {i}: attempt close cause {b4.get('cause')!r} is not typed")
                closed.add(key)
            elif key not in opened or opened[key][1] != run_id:
                out.append(f"record {i}: a row of attempt {key} with no open in its run")
            elif key in closed:
                out.append(f"record {i}: a row of attempt {key} after its close")
        elif kind == BLOCK_CLOSE:
            if run_id in block_closes:
                out.append(f"record {i}: a second block_close for run {run_id}")
            block_closes[run_id] = i
            if b4.get("cause") not in TYPED_CAUSES:
                out.append(f"record {i}: block close cause {b4.get('cause')!r} is not typed")
            not_started = _key_list(b4.get("not_started"))
            if not_started is None:
                out.append(f"record {i}: malformed not_started list")
            else:
                for key in not_started:
                    if key in opened:
                        out.append(f"record {i}: not_started lists {key}, which was opened")
    return out


# ─── the verdict on one attempt ──────────────────────────────────────────


def attempt_verdict(
    key: AttemptKey,
    records: Sequence[Mapping[str, Any]],
    pins: F.Pins,
    *,
    ancestors: Mapping[str, bool],
    evidence_judge: EvidenceJudge,
) -> list[str]:
    """Every reason attempt ``key`` does not pass. Empty means it passes. The ONE verdict (S1): the harness's
    eligibility check and the analyzer both call it."""
    scenario, trial, attempt = key
    out: list[str] = []
    opens = [r for r in _of_kind(records, OPEN) if _attempt_key(r) == key]
    closes = [r for r in _of_kind(records, CLOSE) if _attempt_key(r) == key]
    if len(opens) != 1:
        return [f"expected one attempt_open, found {len(opens)}"]
    run_id = _b4(opens[0]).get("harness_run_id")
    if list(_b4(opens[0]).get("arms") or []) != list(pins.arms):
        out.append("the attempt_open's arm list is not the pinned arm set")
    if len(closes) != 1:
        out.append(f"expected one attempt_close, found {len(closes)}")
    elif _b4(closes[0]).get("cause") != COMPLETE:
        out.append(f"the attempt closed on {_b4(closes[0]).get('cause')!r}, not {COMPLETE!r}")
    rows = [r for r in records if r.get("record_kind") == "harness_row" and _attempt_key(r) == key]
    for r in rows:
        if r.get("status") != "ok":
            out.append(f"a failed row ({r.get('arm')!r}) in the attempt")
        if _b4(r).get("harness_run_id") != run_id:
            out.append(f"row {r.get('arm')!r} ran in another harness run than the attempt_open's (N2)")
    ok = [r for r in rows if r.get("status") == "ok"]
    arms = [r.get("arm") for r in ok]
    for arm in pins.arms:
        if arms.count(arm) != 1:
            out.append(f"arm {arm!r} has {arms.count(arm)} ok rows, not 1")
    for arm in sorted(set(map(str, arms)) - set(pins.arms)):
        out.append(f"row of unpinned arm {arm!r}")
    if attempt == 2 and _attempt_1_passed(scenario, trial, records, pins, ancestors, evidence_judge):
        out.append("attempt 2 over a passing attempt 1")
    out.extend(_chain_problems(key, opens[0], ok, pins))
    for r in ok:
        reasons = F.b4_row_fence(r, records, pins, ancestors=ancestors)
        out.extend(f"{r.get('arm')}: {reason}" for reason in reasons)
    if ok:
        out.extend(f"evidence gate: {reason}" for reason in evidence_judge(ok))
    return out


def _chain_problems(
    key: AttemptKey, opened: Mapping[str, Any], ok: Sequence[Mapping[str, Any]], pins: F.Pins
) -> list[str]:
    """The attempt's run order (docs/plans/b4_prereq6_harness_approach.md, SF1/SF5/SF6): the marker committed the
    order drawn from the trial's seed; the ok rows sit at positions 0..n-1 of it, each prior directly before the arm
    resumed from it; and the children's own start times show they RAN in that order, without overlap."""
    scenario, trial, _ = key
    seed = F.trial_seed(pins.data, trial)
    if seed is None:
        return ["the trial's seed cannot be derived from the pins"]
    drawn = F.chain_order(seed, scenario, pins.arms)
    out = []
    if list(_b4(opened).get("chain_order") or []) != drawn:
        out.append(f"the attempt_open's chain_order is not the order drawn from seed {seed}: {drawn}")
    positions = [_b4(r).get("chain_position") for r in ok]
    if not all(F._is_int(p) for p in positions) or sorted(positions) != list(range(len(ok))):
        out.append(f"the ok rows' chain positions {positions} are not 0..{len(ok) - 1} without duplicates")
        return out
    by_position = sorted(ok, key=lambda r: _b4(r).get("chain_position"))
    for earlier, later in zip(by_position, by_position[1:], strict=False):
        t0, d0, t1 = _start(earlier), earlier.get("duration_s"), _start(later)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (t0, d0, t1)):
            out.append(f"no child start time or duration to order {earlier.get('arm')!r} before {later.get('arm')!r}")
        elif t1 < t0 + d0:
            out.append(f"{later.get('arm')!r} started before {earlier.get('arm')!r} ended: not run in the drawn order")
    return out


def _start(row: Mapping[str, Any]) -> Any:
    """The child's own start time: its report's top-level ``ts``, per process and never restored on resume."""
    sims = row.get("sims")
    return sims[0].get("ts") if isinstance(sims, list) and len(sims) == 1 and isinstance(sims[0], dict) else None


def _attempt_1_passed(
    scenario: str,
    trial: int,
    records: Sequence[Mapping[str, Any]],
    pins: F.Pins,
    ancestors: Mapping[str, bool],
    evidence_judge: EvidenceJudge,
) -> bool:
    if not any(_attempt_key(r) == (scenario, trial, 1) for r in _of_kind(records, OPEN)):
        return False
    return not attempt_verdict((scenario, trial, 1), records, pins, ancestors=ancestors, evidence_judge=evidence_judge)


# ─── the state of one trial ──────────────────────────────────────────────

NEW, RETRY, DECIDED, EXHAUSTED = "new", "retry", "decided", "exhausted"


@dataclasses.dataclass(frozen=True)
class TrialState:
    """One trial's state. ``next_attempt`` is set only for NEW and RETRY. ``result`` is what the analyzer reads:
    ``pass``, ``fail``, or ``incomplete`` (not yet run, or a failed attempt 1 waiting for attempt 2). Never persisted,
    so CC3 does not apply."""

    state: str
    next_attempt: int | None
    result: str
    reasons: tuple[str, ...] = ()


def consumed_attempts(
    pair: PairKey, records: Sequence[Mapping[str, Any]], ledger: Sequence[Mapping[str, Any]]
) -> tuple[set[int], set[int]]:
    """(consumed, untyped): the attempt numbers of ``pair`` that are used up, and those used up by an untyped stop."""
    opened = {k[2] for k in (_attempt_key(r) for r in _of_kind(records, OPEN)) if k and k[:2] == pair}
    closed = {k[2] for k in (_attempt_key(r) for r in _of_kind(records, CLOSE)) if k and k[:2] == pair}
    closed_runs = {_b4(r).get("harness_run_id") for r in _of_kind(records, BLOCK_CLOSE)}
    planned_unclosed = set()
    for entry in ledger:
        if entry.get("harness_run_id") in closed_runs:
            continue  # its block_close lists what it never opened; those are not consumed
        for key in _key_list(entry.get("planned")) or []:
            if key[:2] == pair and key[2] not in opened:
                planned_unclosed.add(key[2])
    consumed = opened | planned_unclosed
    untyped = (opened - closed) | planned_unclosed
    return consumed, untyped


def trial_state(
    pair: PairKey,
    records: Sequence[Mapping[str, Any]],
    ledger: Sequence[Mapping[str, Any]],
    pins: F.Pins,
    *,
    ancestors: Mapping[str, bool],
    evidence_judge: EvidenceJudge,
) -> TrialState:
    consumed, untyped = consumed_attempts(pair, records, ledger)
    if consumed - set(F.ATTEMPTS):
        return TrialState(EXHAUSTED, None, "fail", (f"attempt numbers outside {F.ATTEMPTS}: {sorted(consumed)}",))
    if untyped:
        return TrialState(EXHAUSTED, None, "fail", (f"untyped stop in attempt(s) {sorted(untyped)} (OB16)",))
    if not consumed:
        return TrialState(NEW, 1, "incomplete")
    if consumed == {2}:
        return TrialState(EXHAUSTED, None, "fail", ("attempt 2 with no attempt 1",))
    verdict = attempt_verdict((*pair, max(consumed)), records, pins, ancestors=ancestors, evidence_judge=evidence_judge)
    if max(consumed) == 1:
        if not verdict:
            return TrialState(DECIDED, None, "pass")
        return TrialState(RETRY, 2, "incomplete", tuple(verdict))
    return TrialState(EXHAUSTED, None, "fail" if verdict else "pass", tuple(verdict))


def all_pairs(records: Sequence[Mapping[str, Any]], ledger: Sequence[Mapping[str, Any]]) -> list[PairKey]:
    keys = {k[:2] for k in (_attempt_key(r) for r in records) if k}
    for entry in ledger:
        keys |= {k[:2] for k in _key_list(entry.get("planned")) or []}
    return sorted(keys, key=lambda k: (k[1], k[0]))


def eligible(
    requested: Sequence[PairKey],
    records: Sequence[Mapping[str, Any]],
    ledger: Sequence[Mapping[str, Any]],
    pins: F.Pins,
    *,
    ancestors: Mapping[str, bool],
    evidence_judge: EvidenceJudge,
) -> tuple[list[AttemptKey], dict[PairKey, TrialState]]:
    """The attempts a block may run, in ascending (trial, scenario) order (S4), and the state of every requested
    trial. A DECIDED or EXHAUSTED trial is never runnable. The order is fixed here; a caller cannot reorder it."""
    states = {
        pair: trial_state(pair, records, ledger, pins, ancestors=ancestors, evidence_judge=evidence_judge)
        for pair in requested
    }
    runnable = [
        (pair[0], pair[1], s.next_attempt)
        for pair, s in sorted(states.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        if s.next_attempt is not None
    ]
    return runnable, states


# ─── git-backed inputs (the only side effects; the harness and the analyzer share them) ─────


def pinned_checkout_problems(repo_root: Path, pins: F.Pins) -> list[str]:
    """Why ``repo_root`` is not the pinned code (OB10, OB14): HEAD must be ``pins.commit``, its src/scripts tree
    clean by content, and the commit a first-parent commit of origin/main after the boundary. The harness refuses
    to start, and the analyzer gives no verdict, unless this is empty: a local edit to this module or the fence
    would otherwise decide which attempts run and pass."""
    import _provenance

    out = []
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            env=_provenance.child_env(),
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"cannot read HEAD: {exc}"]
    if head != pins.commit:
        out.append(f"HEAD {head[:12] or '?'} is not the pinned commit {pins.commit[:12]}")
    difference = _provenance.working_tree_difference(repo_root)
    if difference is not None:
        out.append(f"the src/scripts tree differs from HEAD ({difference})")
    if not out and ancestors_for(repo_root, [pins.commit]).get(pins.commit) is not True:
        out.append(
            f"the pinned commit {pins.commit[:12]} is not a first-parent commit of origin/main at or after the "
            f"version boundary {F.VERSION_BOUNDARY[:9]}"
        )
    return out


def ancestors_for(repo_root: Path, shas: Iterable[str]) -> dict[str, bool]:
    """sha -> descends from the version boundary AND is a FIRST-PARENT commit of ``origin/main`` (N2): a commit that
    reached main only through a merged branch is not one main itself was at. A rebased main fails closed. Reads the
    ``origin/main`` the caller fetched; any git failure reads False."""
    import _provenance

    try:
        out = subprocess.run(
            ["git", "rev-list", "--first-parent", "origin/main"],
            cwd=repo_root,
            env=_provenance.child_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return {sha: False for sha in shas}
    main_line = set(out.stdout.split()) if out.returncode == 0 else set()
    return {
        sha: sha in main_line and _provenance.is_ancestor(repo_root, F.VERSION_BOUNDARY, sha)
        for sha in shas
        if isinstance(sha, str) and sha
    }


class EvidenceGateUnavailable(RuntimeError):
    """The evidence gate's context could not be built: no verdict, and no block starts."""


def git_evidence_judge(repo_root: Path) -> EvidenceJudge:
    """The evidence gate (``_evidence_records.judge_row_file``) over one attempt's ok rows, with the gate's own
    context. A context the gate itself reports failures for refuses, rather than failing every attempt: a repo
    problem must never read as a failed attempt 1 and buy an attempt 2."""
    import _evidence_records as R
    import _lint_git
    import lint_evidence_gate as G

    repo = R.Repo(repo_root)
    try:
        ctx, failures = G.build_ctx(repo, _lint_git.base_ref(repo.root))
    except (G.GateError, _lint_git.GitUnavailable) as exc:
        raise EvidenceGateUnavailable(str(exc)) from exc
    if failures:
        raise EvidenceGateUnavailable("; ".join(failures))

    def judge(rows: Sequence[Mapping[str, Any]]) -> list[str]:
        j = R.Judgement(path="b4-attempt")
        R.judge_row_file([dict(r) for r in rows], j, ctx)
        return list(j.reasons)

    return judge


LEDGER_BRANCH = "b4-fire-ledger"


class LedgerUnavailable(RuntimeError):
    """The pushed block-open records could not be read: no verdict, and no block starts (OB15)."""


def ledger_path(fire_id: str, run_id: str) -> str:
    return f"fires/{fire_id}/{run_id}.json"


LEDGER_REF_PREFIX = "refs/b4/ledger/"


def ledger_ref(root: str) -> str:
    """The reader's own ref for the ledger rooted at ``root``. Keyed by root, so a legitimately recreated ledger
    (a new fire, a new pinned root) starts a new ref instead of failing against the old one forever."""
    return f"{LEDGER_REF_PREFIX}{root}"


def read_ledger(repo_root: Path, fire_id: str, *, root: str, at: str | None = None) -> tuple[list[dict[str, Any]], str]:
    """(the fire's block-open records, the ledger tip read): :func:`_read_ledger` for one fire."""
    return _read_ledger(repo_root, fire_id, root=root, at=at)


def read_ledger_fires(repo_root: Path, *, root: str, at: str | None) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """(every fire's block-open records by fire id, the tip read), checked as :func:`_read_ledger` checks one fire;
    ``at=None`` reads the fetched tip. The evidence gate's voids rule reads every fire (prereq 7 approach note §12)."""
    return _read_ledger(repo_root, None, root=root, at=at)


def _read_ledger(repo_root: Path, fire_id: str | None, *, root: str, at: str | None) -> tuple[Any, str]:
    """(the fire's block-open records, the ledger tip read). With ``at`` (a tip a verdict stamped, prereq 7 design
    round 2, N-5) the records are read at that commit, which must be an ancestor of the fetched tip: a stamped tip that
    is gone or off the ledger's line raises, so the evidence gate reads exactly the ledger the analyzer read. The
    fetch must SUCCEED, and the ledger must be
    append-only: a failed fetch, a missing branch, a root other than the pinned ``root``, a merge, any commit that
    deletes, modifies or renames a record, or an unreadable record raises :class:`LedgerUnavailable`, never an
    empty or shortened ledger.

    What each check catches (OB17 design pass and delta round 5):
    - the whole history, not the tip, is checked, so a fast-forward commit deleting or editing a record is refused;
    - a merge hides its diff from ``git log``, so the history must be linear;
    - a deleted and recreated branch has a new root;
    - the fetch goes, unforced, into :func:`ledger_ref`, outside ``refs/remotes/``, which a plain ``git fetch origin``
      force-updates and so would launder a rewrite. A box that read a later tip therefore refuses a rewind.
    - replace refs and grafts are ignored or refused, since either can hide a deleting commit.

    What it cannot catch: a force push that rewinds the ledger (or rewrites its tail with additions only), read
    from a box that never saw the later tip. Only the branch rule (OB17) prevents that. The records' GPG signatures
    are provenance for a human reader; this reader does not verify them."""
    import _provenance

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                ["git", "--no-replace-objects", *args],
                cwd=repo_root,
                env=_provenance.child_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise LedgerUnavailable(f"git {args[0]} failed: {exc}") from exc

    shallow = git("rev-parse", "--is-shallow-repository", "--git-path", "info/grafts")
    lines = shallow.stdout.splitlines()
    if shallow.returncode != 0 or len(lines) != 2 or lines[0] != "false" or (repo_root / lines[1]).exists():
        raise LedgerUnavailable("the checkout is shallow or has grafts: the ledger's history cannot be trusted")
    ref = ledger_ref(root)
    fetched = git("fetch", "-q", "origin", f"refs/heads/{LEDGER_BRANCH}:{ref}")
    if fetched.returncode != 0:
        raise LedgerUnavailable(
            f"fetching {LEDGER_BRANCH} into {ref} failed (on a box that read a later tip, a rewound ledger fails "
            f"here): {fetched.stderr.strip()[:300]}"
        )
    tip = git("rev-parse", "--verify", ref).stdout.strip()
    if not tip:
        raise LedgerUnavailable(f"cannot resolve {ref}")
    _check_append_only(git, tip, root)
    if at is not None:
        if not F._SHA40.fullmatch(at) or git("merge-base", "--is-ancestor", at, tip).returncode != 0:
            raise LedgerUnavailable(f"the stamped ledger tip {at[:12]!r} is not on the fetched ledger at {tip[:12]}")
        tip = at
    if fire_id is not None:
        return _fire_records(git, tip, fire_id), tip
    listing = git("ls-tree", "--name-only", tip, "fires/")
    if listing.returncode != 0:
        raise LedgerUnavailable(f"cannot list {LEDGER_BRANCH} at {tip}")
    every = {}
    for name in listing.stdout.splitlines():  # one name per line: a name with a space is one (refused) entry
        fire = name.removeprefix("fires/")
        if not F._FIRE_ID.fullmatch(fire):
            raise LedgerUnavailable(f"ledger entry {name} at {tip[:12]} is not a fire directory")
        every[fire] = _fire_records(git, tip, fire)
    return every, tip


def _fire_records(git: Callable[..., subprocess.CompletedProcess[str]], tip: str, fire_id: str) -> list[dict[str, Any]]:
    """One fire's block-open records at ``tip``: every one readable and named for its own run."""
    listing = git("ls-tree", "--name-only", tip, f"fires/{fire_id}/")
    if listing.returncode != 0:
        raise LedgerUnavailable(f"cannot list {LEDGER_BRANCH} at {tip}")
    out: list[dict[str, Any]] = []
    for name in listing.stdout.split():
        blob = git("show", f"{tip}:{name}")
        try:
            rec = json.loads(blob.stdout) if blob.returncode == 0 else None
        except json.JSONDecodeError:
            rec = None
        if not isinstance(rec, dict) or ledger_path(fire_id, str(rec.get("harness_run_id"))) != name:
            raise LedgerUnavailable(f"ledger record {name} at {tip[:12]} is unreadable or misnamed")
        out.append(rec)
    return out


def _check_append_only(git: Callable[..., subprocess.CompletedProcess[str]], tip: str, root: str) -> None:
    """The ledger's history at ``tip``: one root, the pinned one; no merges; and under ``fires/`` every change in
    every commit is an addition (renames are split into a delete and an add, so a rename is refused too)."""
    roots = git("rev-list", "--max-parents=0", tip)
    if roots.returncode != 0 or roots.stdout.split() != [root]:
        raise LedgerUnavailable(
            f"the ledger's root is {roots.stdout.split() or '?'}, not the pinned {root[:12]}: it was recreated"
        )
    merges = git("rev-list", "--min-parents=2", tip)
    if merges.returncode != 0 or merges.stdout.strip():
        raise LedgerUnavailable(f"the ledger has merge commits {merges.stdout.split()[:3]}: it must be linear")
    log = git("log", "--no-renames", "--no-show-signature", "--format=%H", "--name-status", tip, "--", "fires/")
    if log.returncode != 0:
        raise LedgerUnavailable(f"cannot read the ledger's history at {tip[:12]}")
    commit = "?"
    for line in log.stdout.splitlines():
        if not line.strip():
            continue
        if "\t" not in line:
            commit = line.strip()
            continue
        status, _, path = line.partition("\t")
        if status != "A":
            raise LedgerUnavailable(
                f"ledger commit {commit[:12]} changes {path} ({status}): block-open records may only be added"
            )
