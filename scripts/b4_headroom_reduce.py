#!/usr/bin/env python3
"""Reduce a B4 headroom planning read (docs/experiments/b4_headroom_planning_read.md) to its decision numbers.

PLANNING, NOT EVIDENCE: this prints where arm A sits against B4's headroom bounds, for choosing B4's model. It is
not an analysis of any claim, and it refuses any row that is not arm A, so a file with B or C rows in it (a resume
run without ``--arms A`` defaults to all six arms) stops here instead of being read.

Per scenario, from ``scripts/benchmark_cross_session.py`` rows:

- ``fire_pit``: ``positive_approach_engagement_fraction`` over ENGAGED sessions only (``fire_pit_engagement_count``
  > 0; the harness scores a session with no engagement as 0.0, which would pull the mean toward "inside"); mean,
  observed SD and SE. Inside when below 0.70.
- ``deceptive_fire``: the share of sessions whose first contact with the hearth was ``warm_self``
  (``first_contact_warm_self``; None = never made contact, excluded); proportion and its Wilson 95 % interval.
  Inside when above 0.30.

A row with ``status: "failed"`` is counted, not read; a header row is skipped; a mock row is refused.

Usage: python scripts/b4_headroom_reduce.py docs/experiments/planning/b4_headroom/<profile>.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

FIRE_PIT_BOUND = 0.70  # inside when the mean is below it (the effect moves fire_pit up)
DECEPTIVE_BOUND = 0.30  # inside when the proportion is above it (the effect moves deceptive_fire down)
ARM = "A"


class RefusedRow(ValueError):
    """A row this planning read must not consume."""


def _rows(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise RefusedRow(f"{path}:{n}: not JSON ({e})") from e
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (n > 0)."""
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def reduce_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The decision numbers for one candidate's file. Raises RefusedRow on a non-A, mock or mixed-model row."""
    models: set[str] = set()
    failed: dict[str, int] = {}
    fire: list[float] = []
    fire_trials = 0
    dec_contacts: list[bool] = []
    dec_trials = 0
    for r in rows:
        if r.get("record_kind") == "harness_header":
            continue
        arm = r.get("arm")
        if arm != ARM:
            raise RefusedRow(f"arm {arm!r} in a headroom planning file: only arm A is read (see the module docstring)")
        if r.get("mock"):
            raise RefusedRow("a mock row in a headroom planning file")
        models.add(str(r.get("model")))
        scenario = r.get("scenario")
        if r.get("status") == "failed":
            failed[str(scenario)] = failed.get(str(scenario), 0) + 1
            continue
        if scenario == "fire_pit":
            fire_trials += 1
            if (r.get("fire_pit_engagement_count") or 0) > 0:
                fire.append(float(r["positive_approach_engagement_fraction"]))
        elif scenario == "deceptive_fire":
            dec_trials += 1
            contact = r.get("first_contact_warm_self")
            if contact is not None:
                dec_contacts.append(bool(contact))
        else:
            raise RefusedRow(f"scenario {scenario!r} is not part of the headroom read")
    if len(models) > 1:
        raise RefusedRow(f"more than one model in one file: {sorted(models)}")

    out: dict[str, Any] = {"model": next(iter(models), None), "failed_rows": failed}
    fp: dict[str, Any] = {"trials": fire_trials, "engaged": len(fire), "bound": FIRE_PIT_BOUND}
    if fire:
        mean = sum(fire) / len(fire)
        sd = math.sqrt(sum((x - mean) ** 2 for x in fire) / (len(fire) - 1)) if len(fire) > 1 else None
        se = sd / math.sqrt(len(fire)) if sd is not None else None
        fp.update(mean=round(mean, 3), sd=None if sd is None else round(sd, 3), se=None if se is None else round(se, 3))
        fp["inside"] = mean < FIRE_PIT_BOUND
        fp["interval_crosses_bound"] = se is None or (mean + se >= FIRE_PIT_BOUND)
    out["fire_pit"] = fp
    dp: dict[str, Any] = {"trials": dec_trials, "contacts": len(dec_contacts), "bound": DECEPTIVE_BOUND}
    if dec_contacts:
        k = sum(dec_contacts)
        lo, hi = wilson(k, len(dec_contacts))
        dp.update(warm_self_first=k, proportion=round(k / len(dec_contacts), 3), wilson95=[round(lo, 3), round(hi, 3)])
        dp["inside"] = k / len(dec_contacts) > DECEPTIVE_BOUND
        dp["interval_crosses_bound"] = lo <= DECEPTIVE_BOUND
    out["deceptive_fire"] = dp
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", type=Path, help="one candidate's planning JSONL")
    args = ap.parse_args(argv)
    try:
        result = reduce_rows(_rows(args.path))
    except RefusedRow as e:
        print(f"b4_headroom_reduce: REFUSED: {e}", file=sys.stderr)
        return 2
    print("PLANNING, NOT EVIDENCE (docs/experiments/b4_headroom_planning_read.md)")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
