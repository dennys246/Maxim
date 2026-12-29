"""The B4 candidate order (B4 prerequisite 7b; approach note docs/plans/b4_prereq7_evidence_approach.md §14.5, owner
decisions 10 and 22; prereg docs/experiments/b4_exp37_floors_prereg.md OB5, OB12, OB13).

The prereg lists the pilot's candidates in order; a candidate is its pinned served identity (:func:`candidate_key`,
owner decision 27), never a model name. The
confirmatory model must be the first candidate not passed, and its latest pilot verdict must be the named
``MODEL_CHOSEN`` pilot. This module holds the pure order rules and the owner's skips registry; the caller (the evidence
gate) reads the committed verdicts at the merge-base, decides which are established, and passes every established one,
voided or not: a void releases only the cross-fire rule (§14.3), never a verdict from the order.

- **Passed for good:** any established ``NO_HEADROOM (pilot)`` or confirmatory ``NO_HEADROOM`` verdict; no re-pilot
  gets round it (§0 item 9's intent).
- **Otherwise the latest pilot verdict by ledger order (``first_push``) decides:** ``MODEL_CHOSEN`` makes it chosen-able,
  ``INCOMPLETE (pilot)`` blocks until it is re-piloted (OB12: no automatic skip).
- **Skipped:** a candidate the owner skipped in :data:`SKIPS_PATH` is passed. A skip is refused for a candidate that
  has any verdict (decision 22), and counts only if the commit that added it is a first-parent ancestor of the
  ledger-stamped commit of every unvoided fire of a later candidate (:func:`skip_timing_problems`).

The skips registry is exactly ``{"_format_version": "1.0", "skips": [{candidate, reason, decided}, ...]}``, read at the
merge-base, append-only and landing alone (``lint_bf2_obligation.py``, as the voids registry). Its shape is frozen at
1.0, like the voids registry's (§12.1). ``reason`` is one of :data:`SKIP_REASONS`, the prereg's fixed list of OB13
ineligibility causes: **the prereg amendment (§14.9) must list exactly these codes.** Engagement is never a reason to
skip (decision 22).

Stdlib only plus the scripts modules; no ``maxim`` import. Fails closed: every rule returns a problem rather than a
default.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import _b4_fence as F


SKIPS_PATH = "docs/experiments/b4_pilot_skips.json"
SKIP_KEYS = frozenset({"candidate", "reason", "decided"})
# OB13: a candidate the box its confirmatory run would use (the Linux leader, under D6) cannot serve is not eligible.
# The prereg's PRE-DATA amendment lists these same codes (§14.5, §14.9).
SKIP_REASONS = ("not_servable_on_pinned_box",)

PILOT = "pilot"
CONFIRMATORY = "confirmatory"
CHOSEN = "MODEL_CHOSEN"
PILOT_INCOMPLETE = "INCOMPLETE (pilot)"
PILOT_NO_HEADROOM = "NO_HEADROOM (pilot)"
NO_HEADROOM = "NO_HEADROOM"
PILOT_VALUES = F.PHASE_VALUES[PILOT]
CONFIRMATORY_VALUES = F.PHASE_VALUES[CONFIRMATORY]


def _iso_date(value: Any) -> bool:
    """A ``YYYY-MM-DD`` date that round-trips: the voids and skips registries' rule (``_evidence_b4`` uses this one)."""
    try:
        return isinstance(value, str) and dt.date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def candidate_key(pins: Mapping[str, Any]) -> str | None:
    """A fire's candidate: its pins' ``served_identity`` (owner decision 27; the identity the fence holds every row
    to, OB4 / #1632), as canonical JSON when it is an object, else the string itself. None when it is missing or
    empty. The prereg's candidate list states these same strings; #1632 fixes the identity's form."""
    ident = pins.get("served_identity")
    if isinstance(ident, str):
        return ident or None
    if isinstance(ident, dict) and ident:
        return json.dumps(ident, sort_keys=True, separators=(",", ":"))
    return None


class OrderError(ValueError):
    """A malformed skips registry."""


@dataclasses.dataclass(frozen=True)
class OrderVerdict:
    """One committed B4 verdict the caller judged established, pilot or confirmatory phase: its candidate (the pinned
    model identity), phase, value, its fire's first block-open push (the box-written ``utc``, as a float; ledger order,
    §12.1) and its ``fire_id``. Built in memory from committed records, never persisted and never on a wire, so CC3
    does not apply."""

    candidate: str
    phase: str
    value: str
    first_push: float
    fire_id: str


def parse_skips(raw: bytes | None, where: str) -> dict[str, dict]:
    """The owner's skips registry (``raw`` its bytes, None when the file is missing; ``where`` names the ref it was
    read at) -> candidate -> entry. Missing: no skips. Raises :class:`OrderError` naming the file and entry on any
    malformed byte."""
    if raw is None:
        return {}
    at = f"{SKIPS_PATH} at {where}"
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise OrderError(f"{at} is not JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"_format_version", "skips"} or data["_format_version"] != "1.0":
        raise OrderError(f"{at}: not exactly {{_format_version: '1.0', skips: [...]}}")
    if not isinstance(data["skips"], list):
        raise OrderError(f"{at}: skips is not a list")
    out: dict[str, dict] = {}
    for i, e in enumerate(data["skips"]):
        if (
            not isinstance(e, dict)
            or set(e) != SKIP_KEYS
            or not isinstance(e["candidate"], str)
            or not e["candidate"].strip()
            or e["reason"] not in SKIP_REASONS
            or not _iso_date(e["decided"])
        ):
            raise OrderError(
                f"{at}: entry {i} is not exactly {sorted(SKIP_KEYS)} (a candidate, a reason from {list(SKIP_REASONS)}, "
                "an ISO date)"
            )
        if e["candidate"] in out:
            raise OrderError(f"{at}: entry {i}: candidate {e['candidate']!r} is skipped twice")
        out[e["candidate"]] = e
    return out


def skips(repo: Any, ref: str) -> dict[str, dict]:
    """The skips registry at ``ref`` of ``repo`` (anything with ``blob(ref, path)``)."""
    return parse_skips(repo.blob(ref, SKIPS_PATH), ref)


def _list_problems(candidates: Sequence[str]) -> list[str]:
    if not candidates:
        return ["B4 order: the candidate list is empty"]
    out = []
    if any(not isinstance(c, str) or not c.strip() for c in candidates):
        out.append("B4 order: a candidate is not a non-empty string")
    dup = sorted({str(c) for c in candidates if list(candidates).count(c) > 1})
    return out + [f"B4 order: candidate {c!r} is listed twice" for c in dup]


def _verdict_problems(candidates: Sequence[str], verdicts: Sequence[OrderVerdict]) -> list[str]:
    out = []
    fires: dict[str, int] = {}
    for v in verdicts:
        fires[v.fire_id] = fires.get(v.fire_id, 0) + 1
        if v.candidate not in candidates:
            out.append(f"B4 order: verdict over fire {v.fire_id} names {v.candidate!r}, not a listed candidate")
        if (v.phase, v.value in PILOT_VALUES, v.value in CONFIRMATORY_VALUES) not in {
            (PILOT, True, False),
            (CONFIRMATORY, False, True),
        }:
            out.append(f"B4 order: verdict over fire {v.fire_id} is {v.phase!r}/{v.value!r}, not a pilot or "
                       "confirmatory value")  # fmt: skip
        if (
            not isinstance(v.first_push, (int, float))
            or isinstance(v.first_push, bool)
            or not math.isfinite(v.first_push)
        ):
            out.append(f"B4 order: verdict over fire {v.fire_id} has no finite first push ({v.first_push!r})")
    out += [f"B4 order: fire {f} carries {n} verdicts (one per fire)" for f, n in sorted(fires.items()) if n > 1]
    return out


def _latest_pilot(candidate: str, verdicts: Sequence[OrderVerdict]) -> tuple[OrderVerdict | None, str | None]:
    """The candidate's latest pilot verdict by ledger order, or why there is none to read (a tie fails closed)."""
    pilots = sorted((v for v in verdicts if v.candidate == candidate and v.phase == PILOT), key=lambda v: v.first_push)
    if not pilots:
        return None, None
    if len(pilots) > 1 and pilots[-1].first_push == pilots[-2].first_push:
        return None, f"B4 order: {candidate!r} has two latest pilot verdicts tied at first push {pilots[-1].first_push}"
    return pilots[-1], None


def order_problems(
    chosen: str,
    candidates: Sequence[str],
    verdicts: Sequence[OrderVerdict],
    skips: Mapping[str, Mapping],
    *,
    pilot_fire: str,
) -> list[str]:
    """Every way the confirmatory's model ``chosen`` breaks the prereg's candidate order (§14.5), given every
    established pilot and confirmatory verdict (voided or not), the skips registry at the merge-base and the fire of
    the confirmatory's named pilot. Empty only when the order holds."""
    out = _list_problems(candidates) + _verdict_problems(candidates, verdicts)
    for cand in sorted(skips):
        if cand not in candidates:
            out.append(f"B4 order: a skip names {cand!r}, not a listed candidate")
        if any(v.candidate == cand for v in verdicts):
            out.append(f"B4 order: {cand!r} is skipped but has a verdict: a piloted candidate is never skipped (D22)")
    if out:
        return out
    passed = {
        c
        for c in candidates
        if c in skips or any(v.candidate == c and v.value in (PILOT_NO_HEADROOM, NO_HEADROOM) for v in verdicts)
    }
    first = next((c for c in candidates if c not in passed), None)
    if chosen not in candidates:
        return [f"B4 order: the confirmatory's model {chosen!r} is not a listed candidate"]
    if first is None:
        return ["B4 order: every candidate is passed; none is left to choose (T1-2 stays STALE until a new prereg)"]
    if chosen != first:
        return [f"B4 order: the confirmatory's model {chosen!r} is not the first candidate not passed ({first!r})"]
    latest, problem = _latest_pilot(chosen, verdicts)
    if problem is not None:
        return [problem]
    if latest is None or latest.value != CHOSEN:
        what = "no pilot verdict" if latest is None else f"{latest.value} (fire {latest.fire_id})"
        return [f"B4 order: {chosen!r}'s latest pilot verdict is {what}, not {CHOSEN}"]
    if latest.fire_id != pilot_fire:
        return [f"B4 order: {chosen!r}'s latest pilot is fire {latest.fire_id}, not the named pilot {pilot_fire}"]
    return []


def skip_timing_problems(
    skip_commits: Mapping[str, str],
    later_fire_commits: Mapping[str, Sequence[str]],
    candidates: Sequence[str],
    is_first_parent_ancestor: Callable[[str, str], bool],
) -> list[str]:
    """A skip counts only if the commit that added it (``skip_commits``: candidate -> commit) is a first-parent
    ancestor of the ledger-stamped commit of every unvoided fire of a LATER candidate (``later_fire_commits``:
    candidate -> those commits, voided fires already removed by the caller). ``is_first_parent_ancestor(a, b)``: ``a``
    is on ``b``'s first-parent line. One problem per violation."""
    out = _list_problems(candidates)
    out += [f"B4 skip timing: {c!r} is not a listed candidate" for c in sorted({*skip_commits, *later_fire_commits})
            if c not in candidates]  # fmt: skip
    if out:
        return out
    for i, cand in enumerate(candidates):
        if cand not in skip_commits:
            continue
        added = skip_commits[cand]
        for later in candidates[i + 1 :]:
            for commit in later_fire_commits.get(later, ()):
                if not added or not commit or not is_first_parent_ancestor(added, commit):
                    out.append(
                        f"B4 skip timing: the skip of {cand!r} (added in {str(added)[:12]}) is not a first-parent "
                        f"ancestor of {later!r}'s fire commit {str(commit)[:12]}: a skip must land before a later "
                        "candidate fires (§14.5)"
                    )
    return out
