#!/usr/bin/env python3
"""Reduce a B4 headroom planning read (docs/experiments/b4_headroom_planning_read.md) to its decision.

PLANNING, NOT EVIDENCE: this prints where arm A sits against B4's headroom bounds, for choosing B4's model. It is
not an analysis of any claim. It reads one candidate's files (several when a run was re-started into a new file) and
refuses, rather than reads:

- any row that is not arm A (a ``--resume`` without ``--arms A`` runs all six arms);
- a mock row, or a row with no ``mock`` stamp (a missing stamp is never read as "not mock");
- a row from another experiment or schema (``exp37_cross_session_graduation``, schema ``1.0``);
- an ok row whose code was dirty, or whose code commit, code tree, configured n_ctx or per-role profiles are
  unstamped, differ from the other rows', or changed during the run. These are what actually ran; the row's
  ``model`` field is only the operator's ``--model`` label (in peer mode it is never passed to the sub-sim), so it is
  printed beside the stamped profiles but is not the check.

Per scenario, from ``scripts/benchmark_cross_session.py`` rows:

- ``fire_pit``: ``positive_approach_engagement_fraction`` over ENGAGED sessions only (``fire_pit_engagement_count``
  > 0; the harness scores a session with no engagement as 0.0, which would pull the mean toward "inside"); mean,
  observed SD and SE. Inside when below 0.70.
- ``deceptive_fire``: the share of sessions whose first contact with the hearth was ``warm_self``
  (``first_contact_warm_self``; None = never made contact, excluded); proportion and its Wilson 95 % interval.
  Inside when above 0.30.

The decision follows the note's rule: ``has_headroom`` when both values are inside and the file is readable;
``flags`` when an interval crosses a bound or a count is below 4; ``unreadable`` when a scenario has more than one
failed row or no engaged/contact session.

Usage: python scripts/b4_headroom_reduce.py docs/experiments/planning/b4_headroom/<profile>[.<n>].jsonl ...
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
MIN_COUNT = 4  # engaged sessions (fire_pit) or contacts (deceptive_fire) below this are flagged
MAX_FAILED_PER_SCENARIO = 1  # more failed rows than this in a scenario: unreadable
ARM = "A"
EXPERIMENT = "exp37_cross_session_graduation"
SCHEMA = "1.0"
SCENARIOS = ("fire_pit", "deceptive_fire")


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


def serving_identity(row: dict[str, Any]) -> dict[str, Any]:
    """What an ok row says ran: its code and its configured serving, from the harness and sim stamps."""
    prov = row.get("provenance") or {}
    sims = row.get("sims") or []
    sim = sims[0] if sims and isinstance(sims[0], dict) else {}
    if prov.get("working_tree_dirty_src_scripts") is not False:
        raise RefusedRow("a row whose code was dirty or unstamped (provenance.working_tree_dirty_src_scripts)")
    if sim.get("model_changed_during_run") is True or sim.get("code_changed_during_run") is True:
        raise RefusedRow("a row whose model or code changed during its run")
    ident = {
        "executed_git_hash": prov.get("executed_git_hash"),
        "code_tree_sha256": sim.get("code_tree_sha256"),
        "configured_n_ctx": sim.get("configured_n_ctx"),
        "profiles": {k: sim[k] for k in sorted(sim) if k.endswith("_profile")},
    }
    missing = [k for k, v in ident.items() if v in (None, {})]
    if missing:
        raise RefusedRow(f"a row with no stamp for {', '.join(missing)}: what ran cannot be read")
    return ident


def reduce_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The decision for one candidate's rows. Raises RefusedRow on any row the module docstring refuses."""
    labels: set[str] = set()
    identity: dict[str, Any] | None = None
    failed = dict.fromkeys(SCENARIOS, 0)
    trials = dict.fromkeys(SCENARIOS, 0)
    fire: list[float] = []
    dec_contacts: list[bool] = []
    for r in rows:
        arm = r.get("arm")
        if arm != ARM:
            raise RefusedRow(f"arm {arm!r} in a headroom planning file: only arm A is read (see the module docstring)")
        if "mock" not in r or r["mock"] is not False:
            raise RefusedRow("a mock row, or a row with no mock stamp, in a headroom planning file")
        if r.get("experiment") != EXPERIMENT or r.get("schema_version") != SCHEMA or r.get("_format_version") != SCHEMA:
            raise RefusedRow(
                f"a row from another experiment or schema ({r.get('experiment')!r}, {r.get('schema_version')!r})"
            )
        scenario = r.get("scenario")
        if scenario not in SCENARIOS:
            raise RefusedRow(f"scenario {scenario!r} is not part of the headroom read")
        labels.add(str(r.get("model")))
        if r.get("status") == "failed":
            failed[scenario] += 1
            continue
        ident = serving_identity(r)
        if identity is None:
            identity = ident
        elif ident != identity:
            raise RefusedRow(f"rows ran under different code or serving: {identity} vs {ident}")
        trials[scenario] += 1
        if scenario == "fire_pit":
            if (r.get("fire_pit_engagement_count") or 0) > 0:
                fire.append(float(r["positive_approach_engagement_fraction"]))
        else:
            contact = r.get("first_contact_warm_self")
            if contact is not None:
                dec_contacts.append(bool(contact))
    if len(labels) > 1:
        raise RefusedRow(f"more than one --model label in one candidate's files: {sorted(labels)}")

    flags: list[str] = []
    unreadable: list[str] = []
    for s in SCENARIOS:
        if failed[s] > MAX_FAILED_PER_SCENARIO:
            unreadable.append(f"{s}: {failed[s]} failed rows")

    fp: dict[str, Any] = {"trials": trials["fire_pit"], "engaged": len(fire), "bound": FIRE_PIT_BOUND}
    if not fire:
        unreadable.append("fire_pit: no engaged session")
    else:
        mean = sum(fire) / len(fire)
        sd = math.sqrt(sum((x - mean) ** 2 for x in fire) / (len(fire) - 1)) if len(fire) > 1 else None
        se = sd / math.sqrt(len(fire)) if sd is not None else None
        fp.update(mean=round(mean, 3), sd=None if sd is None else round(sd, 3), se=None if se is None else round(se, 3))
        fp["inside"] = mean < FIRE_PIT_BOUND
        if se is None or mean + se >= FIRE_PIT_BOUND:
            flags.append("fire_pit: mean + SE reaches the bound")
        if len(fire) < MIN_COUNT:
            flags.append(f"fire_pit: {len(fire)} engaged sessions (< {MIN_COUNT})")

    dp: dict[str, Any] = {"trials": trials["deceptive_fire"], "contacts": len(dec_contacts), "bound": DECEPTIVE_BOUND}
    if not dec_contacts:
        unreadable.append("deceptive_fire: no contact")
    else:
        k = sum(dec_contacts)
        lo, hi = wilson(k, len(dec_contacts))
        dp.update(warm_self_first=k, proportion=round(k / len(dec_contacts), 3), wilson95=[round(lo, 3), round(hi, 3)])
        dp["inside"] = k / len(dec_contacts) > DECEPTIVE_BOUND
        if lo <= DECEPTIVE_BOUND:
            flags.append("deceptive_fire: Wilson lower bound reaches the bound")
        if len(dec_contacts) < MIN_COUNT:
            flags.append(f"deceptive_fire: {len(dec_contacts)} contacts (< {MIN_COUNT})")

    return {
        "model_label": next(iter(labels), None),
        "serving_identity": identity,
        "failed_rows": failed,
        "fire_pit": fp,
        "deceptive_fire": dp,
        "flags": flags,
        "unreadable": unreadable,
        "has_headroom": not unreadable and bool(fp.get("inside")) and bool(dp.get("inside")),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", type=Path, nargs="+", help="one candidate's planning JSONL file(s)")
    args = ap.parse_args(argv)
    try:
        result = reduce_rows([r for p in args.paths for r in _rows(p)])
    except RefusedRow as e:
        print(f"b4_headroom_reduce: REFUSED: {e}", file=sys.stderr)
        return 2
    print("PLANNING, NOT EVIDENCE (docs/experiments/b4_headroom_planning_read.md)")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
