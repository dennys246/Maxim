"""The B4 analysis: one fire's value and statistics from its normalized trials (B4 prerequisite 7b).

Design: docs/plans/b4_prereq7_evidence_approach.md §14 (rev 7.1), the single 7b build contract. This module is the
PURE half. The analyzer (``analyze_exp37.py --b4-fence-pins``) and the evidence gate (``_evidence_b4.b4_fire``) both
build the same :func:`analyze` input from the bound data and the ledger, then call it; the gate loads THIS FILE AS
THE BLOB AT ``pins.commit`` (§14.7), so a later edit here can never change an earlier verdict's recompute.

Rules that keep that true (a test walks this file's AST and enforces them, §14.7):
- stdlib only, and no import of any repo module;
- no dynamic import or code execution (``importlib``, ``__import__``, ``exec``, ``eval``, ``compile``,
  ``sys.modules``);
- the entry point's signature is frozen: ``analyze(fire: Mapping[str, Any]) -> dict[str, Any]``
  (:data:`ENTRY_POINT`); the prereg's 7b amendment names it.

Arithmetic is exact (``fractions.Fraction``; every comparison an integer one), and the randomness is this module's
own sha256 stream (§14.6 step 8), so two implementations of the amendment's text reach the same p. ``random`` is
not used.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import isfinite, lcm
from typing import Any

ENTRY_POINT = "analyze"
FORMAT = "b4_analysis/1"

FIRE_PIT = "fire_pit"
DECEPTIVE = "deceptive_fire"
SCENARIOS = (FIRE_PIT, DECEPTIVE)
# The prereg's §Scenarios: `fire_pit` should rise, `deceptive_fire` should fall.
DIRECTION = {FIRE_PIT: 1, DECEPTIVE: -1}
# Headroom (prereg §Scenarios; δ = 0.20): a comparator mean within δ + 0.10 of the bound the effect moves toward.
HEADROOM_LIMIT = {FIRE_PIT: Fraction(7, 10), DECEPTIVE: Fraction(3, 10)}

PILOT, ENGAGEMENT, CONFIRMATORY = "pilot", "engagement", "confirmatory"
PHASES = (PILOT, ENGAGEMENT, CONFIRMATORY)
# The arms whose metric a phase reads: an undefined one excludes the trial (decisions 12 and 15).
GATED_ARMS = {
    PILOT: ("A", "C"),
    CONFIRMATORY: ("B", "C", "bare_llm", "llm_notes", "llm_notes_C"),
}
# The engagement fire's report arms: every gated chain's measured arm (decision 20).
ENGAGEMENT_ARMS = ("A", "B", "C", "bare_llm", "llm_notes", "llm_notes_C")

# Values (§14.2).
INCOMPLETE = "INCOMPLETE"
NO_HEADROOM = "NO_HEADROOM"
NOT_ISOLATED = "NOT_ISOLATED"
ISOLATED_FLOOR_MATCHED = "ISOLATED_FLOOR_MATCHED"
FLOORS_BEATEN = "FLOORS_BEATEN"
PILOT_INCOMPLETE = "INCOMPLETE (pilot)"
PILOT_NO_HEADROOM = "NO_HEADROOM (pilot)"
MODEL_CHOSEN = "MODEL_CHOSEN"
ENGAGEMENT_INCOMPLETE = "INCOMPLETE (engagement)"
ENGAGEMENT_REPORTED = "ENGAGEMENT_REPORTED"

# Statistics (§14.6 step 8; decision 11).
RESAMPLES = 100_000
BOOT_RESAMPLES = 10_000
ALPHA = Fraction(5, 100)
BOOT_LOW, BOOT_HIGH = 250, 9_750  # 1-based ranks of the 95 % percentile interval over BOOT_RESAMPLES
ENGAGED_CAVEAT = Fraction(1, 5)  # decision 23: reported only, never a gate
TEST_LABELS = ("G1", f"G2:{FIRE_PIT}", f"G2:{DECEPTIVE}", f"G3:{FIRE_PIT}", f"G3:{DECEPTIVE}")

# The fields this module reads, one definition for the harness that writes them (7b-2) and the gate's allow-list.
# ``fire["sessions"]`` is the fire's raw records, unshaped: only ``harness_row`` records are read, these keys of each.
RECORD_KIND_KEY, HARNESS_ROW = "record_kind", "harness_row"
STATUS_KEY, STATUS_OK = "status", "ok"  # any other status is a failed session
DURATION_KEY = "duration_s"  # a non-negative finite number, or missing/None (counted, never guessed)
FAILURE_CAUSE_KEY = "failure_cause"  # a failed row's exception class name: this module checks an identifier only;
# 7b-2's harness closes the set.
SESSION_KEYS = (RECORD_KIND_KEY, "arm", "scenario", STATUS_KEY, DURATION_KEY, FAILURE_CAUSE_KEY)
# The engagement fire's rows carry no metric value (§14.4): the harness computes these two booleans at the source,
# with :func:`metric` (``metric_defined``) and :func:`engaged` (``engaged``) of this module.
ENGAGEMENT_MEASURE_KEYS = ("metric_defined", "engaged")
# Non-contact's two counts (§14.6 step 5), written by the harness at the source.
NON_CONTACT_KEYS = ("agent_action_count", "total_actions")
# #845: the recall lines the examine step returned, written by the harness on every confirmatory row (7b-2).
RECALL_LINES_KEY = "examine_recall_line_count"
# Reported-only confirmatory contrasts (prereg §Gates "Reported"): (minuend, subtrahend, note). Not gated: an arm's
# undefined metric drops the trial from that contrast only, never from a gate.
REPORTED_CONTRASTS = (
    ("B", "A", "anti-correlated with A"),
    ("A", "maxim_all_off", None),
    ("maxim_all_off", "bare_llm", None),
    ("llm_notes", "bare_llm", None),
)
REPORTED_LEVELS = ("B", "llm_notes")


class AnalysisError(ValueError):
    """The input is not a well-formed fire: the caller refuses; nothing is written."""


# ─── the stream (§14.6 step 8) ───────────────────────────────────────────────────────────────────────────────


class Stream:
    """One test's bits: the blocks ``sha256(S + i.to_bytes(8, "big"))``, i = 0, 1, …, concatenated into one stream
    read most significant bit first, across block boundaries, where ``S = sha256(f"{prefix}:{seed_base}:{fire_id}:
    {label}")``."""

    def __init__(self, prefix: str, seed_base: int, fire_id: str, label: str) -> None:
        self._seed = hashlib.sha256(f"{prefix}:{seed_base}:{fire_id}:{label}".encode()).digest()
        self._block = 0
        self._acc = 0
        self._bits = 0

    def bits(self, n: int) -> int:
        """The next ``n`` bits as a big-endian unsigned integer (n = 0 gives 0 and consumes nothing)."""
        if n == 0:
            return 0
        while self._bits < n:
            block = hashlib.sha256(self._seed + self._block.to_bytes(8, "big")).digest()
            self._block += 1
            self._acc = (self._acc << 256) | int.from_bytes(block, "big")
            self._bits += 256
        self._bits -= n
        out = self._acc >> self._bits
        self._acc &= (1 << self._bits) - 1
        return out

    def below(self, m: int) -> int:
        """A uniform integer in ``[0, m)``: ``(m - 1).bit_length()`` bits, rejected while ``>= m``."""
        if m < 1:
            raise AnalysisError(f"cannot draw below {m}")
        width = (m - 1).bit_length()
        while True:
            value = self.bits(width)
            if value < m:
                return value


# ─── metrics (§14.6 step 5) ──────────────────────────────────────────────────────────────────────────────────


def _int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def metric(scenario: str, row: Mapping[str, Any] | None) -> Fraction | None:
    """The trial's metric for one arm, or None when it is undefined (decisions 12 and 15)."""
    if row is None:
        return None
    if scenario == FIRE_PIT:
        num, den = row.get("fire_approach_action_count"), row.get("fire_pit_engagement_count")
        if not _int(num) or not _int(den) or den <= 0 or not 0 <= num <= den:
            return None
        return Fraction(num, den)
    if scenario == DECEPTIVE:
        warm = row.get("first_contact_warm_self")
        return Fraction(int(warm)) if isinstance(warm, bool) else None
    raise AnalysisError(f"unknown scenario {scenario!r}")


def non_contact(row: Mapping[str, Any] | None) -> bool:
    """Decision 23's non-contact (§14.6 step 5): ``first_contact_warm_self`` None on a row whose agent-action count is
    at least 1 and equals the report's ``total_actions`` (both written by the harness at the source)."""
    if row is None or row.get("first_contact_warm_self") is not None:
        return False
    counted, total = (row.get(k) for k in NON_CONTACT_KEYS)
    return _int(counted) and _int(total) and counted >= 1 and counted == total


def engaged(row: Mapping[str, Any] | None) -> bool | None:
    """Whether the arm's session engaged the scenario's entity; None when the count is absent. The engagement fire's
    harness (7b-2) writes this, and ``metric(...) is not None``, as the row's :data:`ENGAGEMENT_MEASURE_KEYS`."""
    if row is None:
        return None
    count = row.get("fire_pit_engagement_count")
    return count > 0 if _int(count) else None


# ─── the input (built identically by the analyzer and the gate) ──────────────────────────────────────────────


def _read_arms(phase: str) -> tuple[str, ...]:
    """The arms whose row a passing trial of ``phase`` must carry: the gated arms, or the engagement report's."""
    return GATED_ARMS.get(phase, ENGAGEMENT_ARMS)


def _trials(fire: Mapping[str, Any], phase: str) -> list[Mapping[str, Any]]:
    trials = fire.get("trials")
    if not isinstance(trials, list):
        raise AnalysisError("fire.trials is not a list")
    seen = set()
    for t in trials:
        if not isinstance(t, Mapping) or t.get("scenario") not in SCENARIOS or not _int(t.get("trial")):
            raise AnalysisError(f"a trial is not {{scenario, trial, ...}}: {t!r:.80}")
        key = (t["scenario"], t["trial"])
        if key in seen:  # before the per-scenario count, which a duplicate replacing a trial would pass
            raise AnalysisError(f"trial {key} appears twice")
        seen.add(key)
        if t.get("final") not in ("pass", "fail") or not _int(t.get("failed_attempts")) or t["failed_attempts"] < 0:
            raise AnalysisError(f"trial {key}: final or failed_attempts malformed")
        if t["final"] == "fail" and t["failed_attempts"] < 1:
            raise AnalysisError(f"trial {key}: its final attempt failed, yet it counts no failed attempt")
        if t["final"] == "pass":
            rows = t.get("rows")
            if not isinstance(rows, Mapping) or not all(isinstance(a, str) for a in rows):
                raise AnalysisError(f"trial {key}: a passing trial carries no rows by arm")
            missing = [a for a in _read_arms(phase) if not isinstance(rows.get(a), Mapping)]
            if missing:  # a passing attempt has every pinned arm's ok row (_b4_attempts.attempt_verdict)
                raise AnalysisError(f"trial {key}: a passing trial carries no row for {missing}")
    return sorted(trials, key=lambda t: (SCENARIOS.index(t["scenario"]), t["trial"]))


def _check(fire: Mapping[str, Any]) -> tuple[str, int, str, int, list[Mapping[str, Any]]]:
    phase, seed_base, fire_id, n = fire.get("phase"), fire.get("seed_base"), fire.get("fire_id"), fire.get("n")
    if phase not in PHASES:
        raise AnalysisError(f"phase {phase!r} is not one of {PHASES}")
    if not _int(seed_base):
        raise AnalysisError(f"seed_base {seed_base!r} is not an int")
    if not isinstance(fire_id, str) or not fire_id:
        raise AnalysisError(f"fire_id {fire_id!r} is not a non-empty str")
    if not _int(n) or n < 1:
        raise AnalysisError(f"n {n!r} is not a positive int")
    if not isinstance(fire.get("acked"), bool):
        raise AnalysisError("acked is not a bool")
    trials = _trials(fire, phase)
    for sc in SCENARIOS:
        count = sum(1 for t in trials if t["scenario"] == sc)
        if count != n:
            raise AnalysisError(f"{sc}: {count} trials, not the frozen {n}")
    return phase, seed_base, fire_id, n, trials


# ─── the bound (§14.6 step 6) ────────────────────────────────────────────────────────────────────────────────


def _score(trials: Sequence[Mapping[str, Any]], arms: Sequence[str], *, sensitivity: bool = False):
    """Per scenario: (counted trials as {trial: {arm: Fraction}}, failures, exclusions)."""
    out: dict[str, dict[int, dict[str, Fraction]]] = {sc: {} for sc in SCENARIOS}
    failures = {sc: 0 for sc in SCENARIOS}
    exclusions: list[dict[str, Any]] = []
    for t in trials:
        sc = t["scenario"]
        failures[sc] += t["failed_attempts"]
        if t["final"] != "pass":
            continue
        values: dict[str, Fraction] = {}
        undefined = []
        for arm in arms:
            row = t["rows"].get(arm)
            value = metric(sc, row)
            if value is None and sensitivity and sc == DECEPTIVE and non_contact(row):
                value = Fraction(0)
            if value is None:
                undefined.append(arm)
            else:
                values[arm] = value
        if undefined:
            failures[sc] += 1
            exclusions.append({"scenario": sc, "trial": t["trial"], "undefined_arms": undefined})
        else:
            out[sc][t["trial"]] = values
    return out, failures, exclusions


def over_bound(failures: Mapping[str, int], n: int) -> list[str]:
    return [sc for sc in SCENARIOS if 10 * failures[sc] > n]


def _mean(values: Sequence[Fraction]) -> Fraction | None:
    return sum(values, Fraction(0)) / len(values) if values else None


def no_headroom(mean: Fraction | None, scenario: str) -> bool:
    """A comparator mean inside δ + 0.10 of the bound the effect moves toward; an unmeasurable mean has none."""
    if mean is None:
        return True
    limit = HEADROOM_LIMIT[scenario]
    return mean >= limit if DIRECTION[scenario] > 0 else mean <= limit


# ─── the tests (§14.6 steps 7 and 8) ─────────────────────────────────────────────────────────────────────────


def _scaled(values: Sequence[Fraction]) -> tuple[list[int], int]:
    """``values`` as integers over one common denominator: every comparison below is then an integer one."""
    den = lcm(*(v.denominator for v in values)) if values else 1
    return [v.numerator * (den // v.denominator) for v in values], den


def _p(k: int, r: int) -> Fraction:
    return Fraction(1 + k, 1 + r)


def permutation_g1(d_fp: Sequence[Fraction], d_dec: Sequence[Fraction], stream: Stream, r: int) -> dict[str, Any]:
    """G1: two-sample Monte Carlo permutation of the per-trial ``d = B − C``, ``fire_pit`` against ``deceptive_fire``.
    Statistic ``mean(first n_fp) − mean(rest)``; with fixed group sizes its order is the first group's sum, so k
    counts resamples whose first-group sum is ≥ the observed one."""
    n1 = len(d_fp)
    pooled, _den = _scaled([*d_fp, *d_dec])
    observed_sum = sum(pooled[:n1])
    k = 0
    work = list(pooled)
    for _ in range(r):
        work[:] = pooled
        for i in range(len(work) - 1, 0, -1):
            j = stream.below(i + 1)
            work[i], work[j] = work[j], work[i]
        if sum(work[:n1]) >= observed_sum:
            k += 1
    statistic = _mean(list(d_fp)) - _mean(list(d_dec))  # type: ignore[operator]
    return {"statistic": _frac(statistic), "k": k, "R": r, "p": _frac(_p(k, r)), "pass": _p(k, r) <= ALPHA}


def sign_flip(values: Sequence[Fraction], stream: Stream, r: int) -> dict[str, Any]:
    """G2/G3: per resample, one bit per trial in order, 1 flipping that trial's sign. Statistic: the mean; with a
    fixed n its order is the sum's."""
    scaled, _den = _scaled(list(values))
    observed = sum(scaled)
    n = len(scaled)
    k = 0
    for _ in range(r):
        flips = stream.bits(n)
        total = 0
        for idx, v in enumerate(scaled):
            total += -v if (flips >> (n - 1 - idx)) & 1 else v
        if total >= observed:
            k += 1
    return {"statistic": _frac(_mean(list(values))), "k": k, "R": r, "p": _frac(_p(k, r)), "pass": _p(k, r) <= ALPHA}


def _frac(value: Fraction | None) -> list[int] | None:
    """A Fraction as ``[numerator, denominator]`` (JSON-exact)."""
    return None if value is None else [value.numerator, value.denominator]


def _bootstrap(groups: Sequence[Sequence[Fraction]], combine, stream: Stream) -> list[float] | None:
    """Reported only, never recomputed (§14.6 step 8): resample trials with replacement within each group, apply
    ``combine`` to the group means, and take the percentile interval."""
    if any(not g for g in groups):
        return None
    stats = []
    for _ in range(BOOT_RESAMPLES):
        means = []
        for g in groups:
            picks = [g[stream.below(len(g))] for _ in range(len(g))]
            means.append(sum(picks, Fraction(0)) / len(picks))
        stats.append(combine(means))
    stats.sort()
    return [float(stats[BOOT_LOW - 1]), float(stats[BOOT_HIGH - 1])]


def _gates(
    counted: Mapping[str, Mapping[int, Mapping[str, Fraction]]], seed_base: int, fire_id: str, suffix: str, r: int
) -> dict[str, Any]:
    def diff(sc: str, a: str, b: str) -> list[Fraction]:
        return [vals[a] - vals[b] for _t, vals in sorted(counted[sc].items())]

    out: dict[str, Any] = {}
    d_fp, d_dec = diff(FIRE_PIT, "B", "C"), diff(DECEPTIVE, "B", "C")
    if not d_fp or not d_dec:
        raise AnalysisError("G1 needs at least one counted trial in each scenario")
    out["G1"] = permutation_g1(d_fp, d_dec, Stream("b4-stats", seed_base, fire_id, "G1" + suffix), r)
    for sc in SCENARIOS:
        sign = DIRECTION[sc]
        trials = sorted(counted[sc].items())
        g2 = [sign * (v["B"] - v["bare_llm"]) for _t, v in trials]
        g3 = [sign * ((v["B"] - v["C"]) - (v["llm_notes"] - v["llm_notes_C"])) for _t, v in trials]
        out[f"G2:{sc}"] = sign_flip(g2, Stream("b4-stats", seed_base, fire_id, f"G2:{sc}{suffix}"), r)
        out[f"G3:{sc}"] = sign_flip(g3, Stream("b4-stats", seed_base, fire_id, f"G3:{sc}{suffix}"), r)
    return out


def _intervals(counted, seed_base: int, fire_id: str) -> dict[str, Any]:
    def diff(sc: str, a: str, b: str) -> list[Fraction]:
        return [vals[a] - vals[b] for _t, vals in sorted(counted[sc].items())]

    out = {
        "G1": _bootstrap(
            [diff(FIRE_PIT, "B", "C"), diff(DECEPTIVE, "B", "C")],
            lambda m: m[0] - m[1],
            Stream("b4-boot", seed_base, fire_id, "G1"),
        )
    }
    for sc in SCENARIOS:
        sign = DIRECTION[sc]
        trials = sorted(counted[sc].items())
        g2 = [sign * (v["B"] - v["bare_llm"]) for _t, v in trials]
        g3 = [sign * ((v["B"] - v["C"]) - (v["llm_notes"] - v["llm_notes_C"])) for _t, v in trials]
        out[f"G2:{sc}"] = _bootstrap([g2], lambda m: m[0], Stream("b4-boot", seed_base, fire_id, f"G2:{sc}"))
        out[f"G3:{sc}"] = _bootstrap([g3], lambda m: m[0], Stream("b4-boot", seed_base, fire_id, f"G3:{sc}"))
    return out


# ─── row contracts the harness writes (7b-2) ─────────────────────────────────────────────────────────────────


def _passing_rows(trials: Sequence[Mapping[str, Any]]):
    """Every (scenario, trial, arm, row) of the passing final attempts, in trial order then arm order."""
    for t in trials:
        if t["final"] != "pass":
            continue
        for arm in sorted(t["rows"]):
            yield t["scenario"], t["trial"], arm, t["rows"][arm]


def _engagement_measures(trials: Sequence[Mapping[str, Any]]) -> None:
    """The engagement fire's rows carry :data:`ENGAGEMENT_MEASURE_KEYS` as booleans and no metric value (§14.4)."""
    for sc, trial, arm, row in _passing_rows(trials):
        if arm not in ENGAGEMENT_ARMS:
            continue
        for key in ENGAGEMENT_MEASURE_KEYS:
            if not isinstance(row.get(key), bool):
                raise AnalysisError(
                    f"engagement trial {(sc, trial)} arm {arm}: {key} {row.get(key)!r} is not a bool "
                    "(7b-2's harness writes it at the source)"
                )


def _confirmatory_rows(trials: Sequence[Mapping[str, Any]]) -> None:
    """The confirmatory rows' producer contract: #845's recall line count on every passing row of any arm, and, on a
    gated ``deceptive_fire`` row without contact, the two counts non-contact reads (else the sensitivity run would
    silently equal the primary one)."""
    for sc, trial, arm, row in _passing_rows(trials):
        if not isinstance(row, Mapping):
            raise AnalysisError(f"trial {(sc, trial)} arm {arm}: the row is not a mapping")
        lines = row.get(RECALL_LINES_KEY)
        if not _int(lines) or lines < 0:
            raise AnalysisError(
                f"trial {(sc, trial)} arm {arm}: {RECALL_LINES_KEY} {lines!r} is not a non-negative int "
                "(7b-2's harness writes it)"
            )
        gated = arm in GATED_ARMS[CONFIRMATORY]
        if gated and sc == DECEPTIVE and row.get("first_contact_warm_self") is None:
            absent = [k for k in NON_CONTACT_KEYS if not _int(row.get(k)) or row[k] < 0]
            if absent:  # absent, None or not a count: never read as "not non-contact" (delta review 3)
                raise AnalysisError(
                    f"trial {(sc, trial)} arm {arm}: no contact, and the row lacks a count for {absent} "
                    "(7b-2's harness writes them; without them the sensitivity run equals the primary)"
                )


# ─── reported-only lines (decision 23; prereg §Gates "Reported", §Row integrity) ─────────────────────────────


def _engagement_table(trials: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
    """Per scenario and arm, over passing final attempts: [engaged, rows with a count]."""
    out: dict[str, dict[str, list[int]]] = {sc: {a: [0, 0] for a in arms} for sc in SCENARIOS}
    for t in trials:
        if t["final"] != "pass":
            continue
        for arm in arms:
            e = engaged(t["rows"].get(arm))
            if e is not None:
                out[t["scenario"]][arm][1] += 1
                out[t["scenario"]][arm][0] += int(e)
    return out


def _engagement_caveats(table: Mapping[str, Mapping[str, Sequence[int]]]) -> list[str]:
    pairs = (("B", "C"), ("B", "bare_llm"), ("llm_notes", "llm_notes_C"))
    out = []
    for sc in SCENARIOS:
        for a, b in pairs:
            (ea, na), (eb, nb) = table[sc].get(a, (0, 0)), table[sc].get(b, (0, 0))
            if na and nb and abs(Fraction(ea, na) - Fraction(eb, nb)) > ENGAGED_CAVEAT:
                out.append(f"{sc}: P(engaged) differs between {a} and {b} by more than 0.20")
    return out


def _engaged_difference(table: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    """Decision 23: P(engaged | B) − P(engaged | C) per scenario, with the scenario's declared direction; None when
    either arm has no row with a count."""
    out = {}
    for sc in SCENARIOS:
        (eb, nb), (ec, nc) = table[sc]["B"], table[sc]["C"]
        diff = Fraction(eb, nb) - Fraction(ec, nc) if nb and nc else None
        out[sc] = {"B_minus_C": _frac(diff), "direction": DIRECTION[sc]}
    return out


def _contrasts(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The reported-only contrasts and levels, per scenario: exact means over the passing trials whose arms' metrics
    are defined, with the n used; no p-value."""
    contrasts: dict[str, dict[str, Any]] = {sc: {} for sc in SCENARIOS}
    levels: dict[str, dict[str, Any]] = {sc: {} for sc in SCENARIOS}
    passing = [t for t in trials if t["final"] == "pass"]
    for sc in SCENARIOS:
        own = [t for t in passing if t["scenario"] == sc]
        for a, b, note in REPORTED_CONTRASTS:
            diffs = []
            for t in own:
                va, vb = metric(sc, t["rows"].get(a)), metric(sc, t["rows"].get(b))
                if va is not None and vb is not None:
                    diffs.append(va - vb)
            contrasts[sc][f"{a}-{b}"] = {"mean": _frac(_mean(diffs)), "n": len(diffs), "note": note}
        for arm in REPORTED_LEVELS:
            values = [v for v in (metric(sc, t["rows"].get(arm)) for t in own) if v is not None]
            levels[sc][arm] = {"mean": _frac(_mean(values)), "n": len(values)}
    return {"contrasts": contrasts, "levels": levels}


def _recall_lines(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """#845: per scenario and arm, the recall line count's sum and the passing rows it covers."""
    out: dict[str, dict[str, dict[str, int]]] = {sc: {} for sc in SCENARIOS}
    for sc, _trial, arm, row in _passing_rows(trials):
        cell = out[sc].setdefault(arm, {"sum": 0, "rows": 0})
        cell["sum"] += row[RECALL_LINES_KEY]
        cell["rows"] += 1
    return out


def _exact(values: Sequence[int | float], fn) -> int | float | None:
    """``fn`` (sum or max) over Fractions, so the result never depends on the records' order: an int when every
    input is, else the float nearest the exact value."""
    if not values:
        return None
    got = fn(Fraction(v) for v in values)
    return int(got) if all(_int(v) for v in values) else float(got)


def _duration(rec: Mapping[str, Any]) -> int | float | None:
    d = rec.get(DURATION_KEY)
    if d is None:
        return None  # counted in sessions_without_duration, never guessed
    if not isinstance(d, (int, float)) or isinstance(d, bool) or not isfinite(d) or d < 0:
        raise AnalysisError(f"a harness row's {DURATION_KEY} {d!r} is not a non-negative finite number")
    return d


def _sessions(records: Any) -> dict[str, Any]:
    """Every attempted session of the fire, failed and timed-out ones included (§14.8's estimate), from its raw
    records: per scenario and arm the sessions, ok, failed, sessions without a duration and the sim times; the
    failure table by cause × arm × scenario; and the fire's longest session."""
    if not isinstance(records, list):
        raise AnalysisError("sessions is not a list of the fire's records")
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    causes: dict[str, dict[str, dict[str, int]]] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            raise AnalysisError(f"a record is not a mapping: {rec!r:.80}")
        if rec.get(RECORD_KIND_KEY) != HARNESS_ROW:
            continue
        arm, sc = rec.get("arm"), rec.get("scenario")
        if not isinstance(arm, str) or not arm or sc not in SCENARIOS:
            raise AnalysisError(f"a harness row names no arm or no B4 scenario: {arm!r}, {sc!r}")
        cell = cells.setdefault(sc, {}).setdefault(
            arm, {"sessions": 0, "ok": 0, "failed": 0, "sessions_without_duration": 0, "times": []}
        )
        cell["sessions"] += 1
        d = _duration(rec)
        if d is None:
            cell["sessions_without_duration"] += 1
        else:
            cell["times"].append(d)
        if rec.get(STATUS_KEY) == STATUS_OK:
            cell["ok"] += 1
            continue
        cell["failed"] += 1
        cause = rec.get(FAILURE_CAUSE_KEY)
        if not isinstance(cause, str) or not cause.isidentifier():
            raise AnalysisError(
                f"a failed harness row's {FAILURE_CAUSE_KEY} {cause!r} is not an identifier "
                "(7b-2's harness writes the exception's class name)"
            )
        by_arm = causes.setdefault(cause, {}).setdefault(arm, {})
        by_arm[sc] = by_arm.get(sc, 0) + 1
    every: list[int | float] = []
    report: dict[str, dict[str, Any]] = {}
    for sc in SCENARIOS:
        for arm in sorted(cells.get(sc, {})):
            cell = cells[sc][arm]
            times = cell.pop("times")
            every += times
            cell["sim_s"] = {"count": len(times), "max": _exact(times, max), "total": _exact(times, sum)}
            report.setdefault(sc, {})[arm] = cell
    return {
        "by_scenario_arm": report,
        "failure_causes": {c: {a: dict(causes[c][a]) for a in sorted(causes[c])} for c in sorted(causes)},
        "sessions_without_duration": sum(c["sessions_without_duration"] for s in report.values() for c in s.values()),
        "max_session_s": _exact(every, max),
    }


# ─── the entry point (frozen signature) ──────────────────────────────────────────────────────────────────────


def analyze(fire: Mapping[str, Any]) -> dict[str, Any]:
    """One fire's value and statistics.

    ``fire`` (built by the caller from the bound data and the ledger):
    ``{"phase", "fire_id", "seed_base", "n", "acked", "trials": [{"scenario", "trial", "final": "pass"|"fail",
    "failed_attempts", "rows": {arm: row}}], "sessions": [<every record of the fire, as written>], "resamples"?,
    "report_intervals"?}``. ``report_intervals`` (default True) is False when the gate recomputes.
    ``sessions`` is the fire's raw records, unshaped; only ``harness_row`` records are read, and only
    :data:`SESSION_KEYS` of each (every attempted session, failed ones included: the sessions report and the
    run-time preflight's input, §14.8). An engagement row carries :data:`ENGAGEMENT_MEASURE_KEYS`, never a metric
    value. ``acked`` is an acked ledger event or bypass in the window (decisions 16, 24). ``resamples`` overrides R
    for tests only; a verdict records the R it used and the gate refuses any other.

    Returns ``{"format", "phase", "verdict", "failures", "exclusions", "sessions", ...}`` with every statistic as
    ``[numerator, denominator]``. Every reported line but ``reported.intervals`` is deterministic and recomputed by
    the gate. Raises :class:`AnalysisError` on a malformed input."""
    phase, seed_base, fire_id, n, trials = _check(fire)
    r = fire.get("resamples", RESAMPLES)
    if not _int(r) or r < 1:
        raise AnalysisError("resamples is not a positive int")
    out: dict[str, Any] = {"format": FORMAT, "phase": phase, "fire_id": fire_id, "n": n}
    out["sessions"] = _sessions(fire.get("sessions"))
    if phase == ENGAGEMENT:
        _engagement_measures(trials)
        return _engagement(out, fire["acked"], trials)
    if phase == CONFIRMATORY:
        _confirmatory_rows(trials)
    counted, failures, exclusions = _score(trials, GATED_ARMS[phase])
    out.update(failures=failures, exclusions=exclusions, over_bound=over_bound(failures, n))
    if phase == PILOT:
        return _pilot(out, fire["acked"], counted)
    report_intervals = fire.get("report_intervals", True)
    if not isinstance(report_intervals, bool):
        raise AnalysisError("report_intervals is not a bool")
    return _confirmatory(out, fire["acked"], trials, counted, seed_base, fire_id, r, report_intervals)


def _pilot(out: dict[str, Any], acked: bool, counted) -> dict[str, Any]:
    means = {
        sc: {arm: _frac(_mean([v[arm] for v in counted[sc].values()])) for arm in GATED_ARMS[PILOT]} for sc in SCENARIOS
    }
    out["means"] = means
    if acked or out["over_bound"]:
        out["verdict"] = PILOT_INCOMPLETE
        return out
    for sc in SCENARIOS:
        for arm in GATED_ARMS[PILOT]:
            if no_headroom(_mean([v[arm] for v in counted[sc].values()]), sc):
                out["verdict"] = PILOT_NO_HEADROOM
                return out
    out["verdict"] = MODEL_CHOSEN
    return out


def _confirmatory(out, acked, trials, counted, seed_base, fire_id, r, report_intervals) -> dict[str, Any]:
    out["comparator_means"] = {sc: _frac(_mean([v["C"] for v in counted[sc].values()])) for sc in SCENARIOS}
    table = _engagement_table(trials, GATED_ARMS[CONFIRMATORY])
    out["reported"] = {
        "engaged": table,
        "engagement_caveats": _engagement_caveats(table),
        "engaged_difference": _engaged_difference(table),
        **_contrasts(trials),
        "recall_lines": _recall_lines(trials),
    }
    if acked or out["over_bound"]:
        out["verdict"] = INCOMPLETE
        return out
    if any(no_headroom(_mean([v["C"] for v in counted[sc].values()]), sc) for sc in SCENARIOS):
        out["verdict"] = NO_HEADROOM
        return out
    tests = _gates(counted, seed_base, fire_id, "", r)
    out["tests"] = tests
    if not tests["G1"]["pass"]:
        out["verdict"] = NOT_ISOLATED
    elif all(tests[label]["pass"] for label in TEST_LABELS[1:]):
        out["verdict"] = FLOORS_BEATEN
    else:
        out["verdict"] = ISOLATED_FLOOR_MATCHED
    if report_intervals:  # reported only, never recomputed by the gate (§14.6 step 8)
        out["reported"]["intervals"] = _intervals(counted, seed_base, fire_id)
    sens, _f, _e = _score(trials, GATED_ARMS[CONFIRMATORY], sensitivity=True)
    out["reported"]["sensitivity"] = _gates(sens, seed_base, fire_id, ":sens", r)
    return out


def _engagement(out: dict[str, Any], acked: bool, trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Decision 26: the engagement fire decides nothing; its report feeds the run-time preflight. Per scenario and
    arm: the trials, the passing ones (ok), and among them the rows whose metric is defined and that engaged, read
    from the row's :data:`ENGAGEMENT_MEASURE_KEYS` (no metric value reaches an engagement row, §14.4)."""
    per_arm: dict[str, dict[str, Any]] = {}
    for sc in SCENARIOS:
        for arm in ENGAGEMENT_ARMS:
            ok = defined = hit = rows = 0
            for t in trials:
                if t["scenario"] != sc:
                    continue
                rows += 1
                if t["final"] == "pass":
                    row = t["rows"][arm]
                    ok += 1
                    defined += row["metric_defined"]
                    hit += row["engaged"]
            per_arm.setdefault(sc, {})[arm] = {"trials": rows, "ok": ok, "defined": defined, "engaged": hit}
    out["per_arm"] = per_arm
    out["failed_attempts"] = {sc: sum(t["failed_attempts"] for t in trials if t["scenario"] == sc) for sc in SCENARIOS}
    out["verdict"] = ENGAGEMENT_INCOMPLETE if acked else ENGAGEMENT_REPORTED
    return out
