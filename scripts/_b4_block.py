"""One B4 block: the start checks, the plan, the pushed block-open record and the attempt markers.

Design: docs/plans/b4_harness_fence_approach.md, §Revision 4 and the OB15/OB16 mechanics. The rules live in
``_b4_attempts``; this module is the harness's side effects around them.

Order at block start (delta round 2, C), every step before the push refusing with :class:`_b4_launch.LaunchRefused`:
1. the code: this repo's HEAD is the pinned commit, a first-parent commit of ``origin/main`` after the boundary;
2. the fire: every record already in the fire's file, and every pushed block-open record, is this fire's (D1);
3. the emission check (S5);
4. the plan: the eligible attempts, in ascending (trial, scenario) order (S4);
then the harness's server, port, semantic and import-root preflights, and only then :func:`push_block_open`. A push
that fails refuses the block before any ``attempt_open``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

import _b4_attempts as A
import _b4_fence as F
import _b4_launch

# The arms the harness can run today. The chain runner (prereq 6a) runs any chain, but C_prior (and so C) needs prereq
# 2's fire-free arc (benchmark_cross_session.B4_PRIOR_GOAL), and maxim_all_off and the bare arms need prereq 1's
# --aut-stack and baseline floors B2/B3: until those land, pins that name them are refused at start instead of failing
# every attempt.
RUNNABLE_ARMS = ("A", "B")
# The stamps the fence reads from ``sims[0]``. Each must be projected by ``_provenance._EVIDENCE_PROVENANCE`` before
# an attempt can be spent on rows that cannot carry it (S5).
FENCE_STAMP_KEYS = (
    "run_evidence",
    "global_seed",
    "ts",
    "provenance_schema",
    F.SEMANTIC_STAMPS_KEY,
    F.AUT_TURN_KEY,
    F.SERVED_IDENTITY_KEY,
)
_RUN_ID = re.compile(r"[0-9a-f]{32}")
_SHA64 = re.compile(r"[0-9a-f]{64}")
_SHA40 = re.compile(r"[0-9a-f]{40}")
_UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


def _git(repo: Path, *args: str, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    import _provenance

    try:
        return subprocess.run(
            ["git", *args], cwd=repo, env=_provenance.child_env(), capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _b4_launch.LaunchRefused(f"git {args[0]} failed: {exc}") from exc


# ─── start checks ────────────────────────────────────────────────────────


def check_code(repo_root: Path, pins: F.Pins) -> None:
    """OB10 and OB14: the harness runs the pinned commit from a clean tree, and that commit is on main after the
    boundary. The rows' own stamps stay the authority for each row; this keeps an edited tree from deciding which
    attempts run (``_b4_attempts.pinned_checkout_problems``)."""
    _git(repo_root, "fetch", "-q", "origin", "main")  # best effort; a stale origin/main fails the check closed
    problems = A.pinned_checkout_problems(repo_root, pins)
    if problems:
        raise _b4_launch.LaunchRefused(
            "; ".join(problems) + ". Run from a clean detached worktree at the pinned commit."
        )


def check_phase(repo_root: Path, pins: F.Pins, *, trials: int, subsim_timeout_s: int, supervisor_kill_s: int) -> None:
    """The phase's launch preflights (approach note §14.8, prereg Amendment 1 item 10), before the plan: the pinned
    commit holds the analysis the gate will run, the fire runs its phase's trials, and the fire fits in 28 days. The
    phase's scenarios and trials are the pass table's frozen ``complete`` spec on origin/main, read as the gate reads it
    (``_b4_verdict._spec``), so the launch and the gate count the same fire. ``--trials`` must be that n: every block
    of a fire then plans in the same ids ``1..n``, and the estimate counts the whole fire, never one block.
    Only the pilot launches here: the engagement and confirmatory launches read the earlier fire's measured times and
    its committed verdict, which B4 prerequisite 7b-2b builds, so until then they are refused."""
    import _b4_verdict

    if pins.phase != "pilot":
        raise _b4_launch.LaunchRefused(
            f"the {pins.phase} launch needs B4 prerequisite 7b-2b (the earlier fire's measured times and its verdict)"
        )
    if _git(repo_root, "cat-file", "-e", f"{pins.commit}:{F.ANALYSIS_PATH}").returncode != 0:
        raise _b4_launch.LaunchRefused(f"the pinned commit has no {F.ANALYSIS_PATH} for the gate to run")
    shown = _git(repo_root, "show", f"origin/main:{_b4_verdict.PASS_TABLE}")
    if shown.returncode != 0:
        raise _b4_launch.LaunchRefused(
            f"cannot read origin/main:{_b4_verdict.PASS_TABLE}: {(shown.stderr or '').strip()[-300:]}"
        )
    try:
        table = json.loads(shown.stdout)
        if not isinstance(table, dict):
            raise ValueError(f"the pass table is a {type(table).__name__}, not an object")
        spec = _b4_verdict._spec(table, pins.phase)
    except (ValueError, _b4_verdict.Refusal) as exc:
        raise _b4_launch.LaunchRefused(f"no {pins.phase} spec to launch from: {exc}") from exc
    want = list(range(1, len(spec["trials"]) + 1))
    exact_ints = all(type(t) is int for t in spec["trials"])  # ``True == 1`` and ``1.0 == 1`` would pass ``!=``
    if not exact_ints or spec["trials"] != want or trials != len(want):
        raise _b4_launch.LaunchRefused(
            f"--trials {trials} is not the {pins.phase} fire's trials {spec['trials']} (1..n, the pass table's)"
        )
    # The longest a child can run: its timeout, the SIGINT grace, then the drain after SIGKILL (``run_child``).
    session_cap = subsim_timeout_s + _b4_launch.grace_for(supervisor_kill_s) + _b4_launch.KILL_DRAIN_S
    if session_cap > _b4_launch.PILOT_SESSION_BOUND_S:
        raise _b4_launch.LaunchRefused(
            f"a session may run {session_cap} s (--subsim-timeout-s {subsim_timeout_s} + the kill grace and drain), above the "
            f"pilot's per-session bound {_b4_launch.PILOT_SESSION_BOUND_S} s (prereg Amendment 1 item 10)"
        )
    sessions = len(spec["scenarios"]) * len(want) * len(pins.arms)
    estimate = _b4_launch.fire_estimate_s(_b4_launch.PILOT_SESSION_BOUND_S, sessions)
    if estimate > _b4_launch.FIRE_LIMIT_S:
        raise _b4_launch.LaunchRefused(
            f"the fire's estimate {estimate / 86_400:.1f} days ({sessions} sessions) exceeds the 28-day limit"
        )


def check_arms(arms: Sequence[str], pins: F.Pins) -> None:
    """S2: the block runs exactly the pinned arm set, and only arms the harness can run today."""
    if sorted(arms) != sorted(pins.arms):
        raise _b4_launch.LaunchRefused(f"--arms {list(arms)} is not the pinned arm set {list(pins.arms)}")
    unbuilt = sorted(set(pins.arms) - set(RUNNABLE_ARMS))
    if unbuilt:
        raise _b4_launch.LaunchRefused(
            f"arms {unbuilt} cannot run yet: C_prior/C wait on prereq 2's fire-free arc, maxim_all_off and the bare "
            "arms on prereq 1 (--aut-stack) and baseline floors B2/B3"
        )


def check_seeds(pins: F.Pins, planned: Sequence[A.AttemptKey]) -> None:
    """Every planned trial's seed fits a child's ``seed_all`` (numpy and PYTHONHASHSEED refuse 2**32 and above)
    before the ledger push spends an attempt on it (delta pass NIT 3)."""
    bad = sorted({k[1] for k in planned if not 1 <= (F.trial_seed(pins.data, k[1]) or 0) < F.SEED_LIMIT})
    if bad:
        raise _b4_launch.LaunchRefused(f"trials {bad} have a seed outside [1, 2**32) under seed_base")


def check_scenarios(pins: F.Pins, planned: Sequence[A.AttemptKey]) -> None:
    """Every planned scenario has its pinned goal, so a scenario the pins never name is refused before the ledger
    push instead of failing every row of its attempts (delta review 2, NIT 2)."""
    named = set(pins.data.get("goal_sha256_by_scenario") or {})
    unknown = sorted({k[0] for k in planned} - named)
    if unknown:
        raise _b4_launch.LaunchRefused(f"scenarios {unknown} are planned but the pins name no goal for them")


def emission_problems(projected: Sequence[str], *, smoke_lane: bool) -> list[str]:
    """S5: every stamp the fence reads is projected into a row, and the recorded-response smoke row per pinned arm
    (prereq 6's smoke lane) went through the real loop and the real verdict. ``smoke_lane`` is False until that
    lane exists, and then no block starts."""
    out = [f"the harness does not project {key!r} into its rows" for key in FENCE_STAMP_KEYS if key not in projected]
    if not smoke_lane:
        out.append("the emission check's smoke lane (prereq 6b) does not exist yet")
    return out


def read_fire(out_path: Path) -> list[dict[str, Any]]:
    """Every record of the fire's file. A line that does not parse refuses the block: a torn line is evidence."""
    if not out_path.exists():
        return []
    records = []
    for n, line in enumerate(out_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise _b4_launch.LaunchRefused(f"{out_path} line {n} is not JSON ({exc}); the fire cannot be judged")
        if not isinstance(rec, dict):
            raise _b4_launch.LaunchRefused(f"{out_path} line {n} is not an object")
        records.append(rec)
    return records


def requested_pairs(scenarios: Sequence[str], trials: int, b4_trials: Sequence[int] | None) -> list[A.PairKey]:
    """``--b4-trials`` only narrows ``1..--trials`` (S4): it cannot add a trial or reorder the plan."""
    ids = list(range(1, trials + 1))
    if b4_trials is not None:
        outside = sorted(set(b4_trials) - set(ids))
        if outside or not b4_trials:
            raise _b4_launch.LaunchRefused(f"--b4-trials {list(b4_trials)} is empty or outside 1..{trials}")
        ids = sorted(set(b4_trials))
    return [(sc, t) for t in ids for sc in scenarios]


@dataclasses.dataclass(frozen=True)
class Plan:
    """The block's attempts and the state of every requested trial. Never persisted, so CC3 does not apply."""

    attempts: tuple[A.AttemptKey, ...]
    states: Mapping[A.PairKey, A.TrialState]


def plan_block(
    repo_root: Path,
    out_path: Path,
    pins: F.Pins,
    requested: Sequence[A.PairKey],
    *,
    ledger: Sequence[Mapping[str, Any]],
    evidence_judge: A.EvidenceJudge,
) -> Plan:
    """D1 then S4: refuse any record from another fire, then derive the attempts. Nothing is taken from the
    operator but the narrowing."""
    records = read_fire(out_path)
    problems = A.fire_problems(records, ledger, A.FireIdentity.of(pins))
    if problems:
        raise _b4_launch.LaunchRefused(
            f"the fire's file or ledger is not one fire ({len(problems)} problems): " + "; ".join(problems[:5])
        )
    # fire_problems already holds every ok row to the pinned commit, so its ancestry is the only one read.
    ancestors = A.ancestors_for(repo_root, [pins.commit])
    if ancestors.get(pins.commit) is not True:
        # A git failure must not read as "not on main": that would fail a passing attempt 1 and buy an attempt 2.
        raise _b4_launch.LaunchRefused(f"cannot establish the pinned commit {pins.commit[:12]}'s ancestry")
    attempts, states = A.eligible(requested, records, ledger, pins, ancestors=ancestors, evidence_judge=evidence_judge)
    if not attempts:
        raise _b4_launch.LaunchRefused("no requested trial is runnable: every one is DECIDED or EXHAUSTED")
    return Plan(attempts=tuple(attempts), states=states)


# ─── the pushed block-open record (OB15) ─────────────────────────────────


def ledger_value_problems(record: Mapping[str, Any], scenarios: Sequence[str]) -> list[str]:
    """The block-open record is public: every value must match a closed pattern, so no host, path or user name can
    reach it. This stands in for a text scan, which would need the private names it scans for."""
    out = []
    if set(record) != A.LEDGER_KEYS or record.get("_format_version") != A.FORMAT_VERSION:
        out.append(f"ledger record keys {sorted(record)} (or its format version) are not the closed set")
    checks = (
        ("fire_id", F._FIRE_ID),
        ("pins_sha256", _SHA64),
        ("commit", _SHA40),
        ("harness_run_id", _RUN_ID),
        ("utc", _UTC),
    )
    for key, pattern in checks:
        if not isinstance(record.get(key), str) or not pattern.fullmatch(record[key]):
            out.append(f"ledger {key} {record.get(key)!r} does not match its closed pattern")
    for item in record.get("planned") or []:
        if not (
            isinstance(item, list)
            and len(item) == 3
            and item[0] in scenarios
            and F._is_int(item[1])
            and item[1] > 0
            and item[2] in F.ATTEMPTS
        ):
            out.append(f"ledger planned entry {item!r} is not (scenario, trial, attempt)")
    if not record.get("planned"):
        out.append("ledger record plans nothing")
    return out


# The live rules GitHub must report on the ledger branch before a block-open record is pushed (OB17; the signed-commit
# rule is owner decision 2026-12-15). The nightly settings check (scripts/check_repo_settings.py) requires the same
# set from its own copy, which a test holds equal to this one.
LEDGER_PROTECTION_RULES = ("deletion", "non_fast_forward", "required_signatures")
LEDGER_API_HOST = "github.com"  # the origin regex below accepts github.com only, so the rules are read from there
_GITHUB_ORIGIN = re.compile(
    r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)([\w.-]+)/([\w.-]+?)(?:\.git)?/?"
)


def origin_repo(checkout: Path) -> str:
    """``owner/repo`` (lowercase) of ``checkout``'s ``origin``, the remote the harness fetches from and pushes to.
    Refused unless the fetch URL and every push URL are github.com URLs naming the same repository: gh's own
    ``{owner}/{repo}`` resolution prefers ``GH_REPO``, a set default and ``upstream`` over ``origin`` (delta round
    5), and a ``remote.origin.pushurl`` would send the push elsewhere than the fetch reads (delta round 6)."""
    found: set[str] = set()
    for args in (("remote", "get-url", "origin"), ("remote", "get-url", "--push", "--all", "origin")):
        url = _git(checkout, *args)
        lines = url.stdout.splitlines() if url.returncode == 0 else []
        if not lines:
            raise _b4_launch.LaunchRefused(f"{checkout} has no origin URL ({' '.join(args[1:])})")
        for line in lines:
            match = _GITHUB_ORIGIN.fullmatch(line.strip())
            if match is None:
                raise _b4_launch.LaunchRefused(f"{checkout}'s origin {line.strip()!r} is not a github.com repository")
            found.add(f"{match.group(1)}/{match.group(2)}".lower())
    if len(found) != 1:
        raise _b4_launch.LaunchRefused(
            f"{checkout}'s origin fetches and pushes to different repositories: {sorted(found)}"
        )
    return found.pop()


def ledger_protection_problems(ledger_checkout: Path) -> list[str]:
    """Empty only when GitHub reports every :data:`LEDGER_PROTECTION_RULES` rule on the ledger branch of the
    repository the ledger checkout pushes to. A failed read, a non-list or a missing rule is a problem, never a pass.

    What this confirms: the rules exist now, in an ACTIVE ruleset (GitHub's "Get rules for a branch" returns rules
    from active rulesets only). What it cannot see: bypass actors (the endpoint does not report them) and a change
    between this read and the push. Both are left to the nightly repo-settings check (scripts/check_repo_settings.py;
    docs/plans/b4_harness_fence_approach.md, §Residuals). The read goes to github.com whatever ``GH_HOST`` says."""
    import _lint_git

    repo = origin_repo(ledger_checkout)
    try:
        rules = _lint_git.gh_api(
            f"repos/{repo}/rules/branches/{A.LEDGER_BRANCH}?per_page=100",
            cwd=ledger_checkout,
            hostname=LEDGER_API_HOST,
        )
    except _lint_git.GitUnavailable as exc:
        return [f"cannot read {repo}'s rules on {A.LEDGER_BRANCH}: {exc}"]
    if not isinstance(rules, list):
        return [f"{repo}'s rules on {A.LEDGER_BRANCH} are not a list"]
    have = {rule.get("type") for rule in rules if isinstance(rule, dict)}
    missing = [t for t in LEDGER_PROTECTION_RULES if t not in have]
    if missing:
        return [f"{A.LEDGER_BRANCH} is not protected on {repo}: no active {missing} rule (OB17)"]
    return []


def push_block_open(
    ledger_checkout: Path, record: Mapping[str, Any], scenarios: Sequence[str], *, planned_tip: str
) -> str:
    """Commit (GPG-signed) and push the block-open record from the separate ledger checkout. The push must
    SUCCEED; anything else refuses the block. Returns the pushed commit.

    ``planned_tip`` is the ledger tip the block's plan read (``_b4_attempts.read_ledger``). If the ledger moved
    since, another block pushed in between and may have planned the same attempt, so this one is refused and
    re-plans; a push racing the other way is a non-fast-forward, which git rejects and the unwind handles.

    Before anything else, GitHub must report the ledger branch protected (:func:`ledger_protection_problems`)."""
    problems = ledger_value_problems(record, scenarios) or ledger_protection_problems(ledger_checkout)
    if problems:
        raise _b4_launch.LaunchRefused("; ".join(problems))
    branch = _git(ledger_checkout, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch != A.LEDGER_BRANCH:
        raise _b4_launch.LaunchRefused(f"the ledger checkout is on {branch!r}, not {A.LEDGER_BRANCH}")
    if _git(ledger_checkout, "status", "--porcelain").stdout.strip():
        raise _b4_launch.LaunchRefused("the ledger checkout has uncommitted changes")
    pulled = _git(ledger_checkout, "pull", "-q", "--ff-only", "origin", A.LEDGER_BRANCH)
    if pulled.returncode != 0:
        raise _b4_launch.LaunchRefused(f"pulling {A.LEDGER_BRANCH} failed: {pulled.stderr.strip()[:300]}")
    tip = _git(ledger_checkout, "rev-parse", "HEAD").stdout.strip()
    remote = _git(ledger_checkout, "rev-parse", f"origin/{A.LEDGER_BRANCH}").stdout.strip()
    if not tip or tip != remote:
        # A commit the remote never took (a refused block's) would ride out with this push and plan attempts that
        # never ran, which then read as untyped stops.
        raise _b4_launch.LaunchRefused(
            f"the ledger checkout ({tip[:12] or '?'}) is not at origin/{A.LEDGER_BRANCH} ({remote[:12] or '?'}): "
            "reset it to the remote before the next block"
        )
    if tip != planned_tip:
        raise _b4_launch.LaunchRefused(
            f"the ledger moved since this block planned ({planned_tip[:12]} -> {tip[:12]}): another block pushed in "
            "between; restart the block so it re-plans"
        )
    rel = A.ledger_path(str(record["fire_id"]), str(record["harness_run_id"]))
    path = ledger_checkout / rel
    if path.exists():
        raise _b4_launch.LaunchRefused(f"the ledger already holds {rel}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True) + "\n")
    steps = (
        ("add", "--", rel),
        ("commit", "-q", "-S", "-m", f"b4 block open: {record['fire_id']} {record['harness_run_id']}"),
        ("push", "-q", "origin", A.LEDGER_BRANCH),
    )
    for step in steps:
        done = _git(ledger_checkout, *step, timeout=600)
        if done.returncode != 0:
            _unwind(ledger_checkout, tip, path)
            raise _b4_launch.LaunchRefused(
                f"git {step[0]} of the block-open record failed: {done.stderr.strip()[:300]}. No attempt was "
                f"opened, and the ledger checkout was reset to {tip[:12]}."
            )
    return _git(ledger_checkout, "rev-parse", "HEAD").stdout.strip()


def _unwind(ledger_checkout: Path, tip: str, path: Path) -> None:
    """Back to the tip read before the write: no local commit or staged file of a refused block survives to ride
    out with the next block's push (Executor round, blocker 1). If the reset itself fails, the next block's
    tip-equals-remote check refuses."""
    _git(ledger_checkout, "reset", "-q", "--hard", tip)
    path.unlink(missing_ok=True)


# ─── the markers, written into the fire's file ───────────────────────────


@dataclasses.dataclass
class Block:
    """A running block: what it planned, what it opened, and the marker writes. Harness-local, never persisted."""

    fire: A.FireIdentity
    run_id: str
    planned: tuple[A.AttemptKey, ...]
    arms: tuple[str, ...]
    ledger_tip: str
    seed_base: int
    opened: list[A.AttemptKey] = dataclasses.field(default_factory=list)
    current: A.AttemptKey | None = None

    def stamp(self, record: dict[str, Any], key: A.AttemptKey) -> dict[str, Any]:
        """Every row of the attempt, ok or failed, carries the fire identity, the attempt and the run (D2)."""
        record["b4"] = {**(record.get("b4") or {}), **self.fire.stamp(), "harness_run_id": self.run_id}
        record["b4"]["attempt"] = key[2]
        return record

    def seed(self, key: A.AttemptKey) -> int:
        """Every arm and attempt of a trial runs on ``seed_base + trial`` (OB19)."""
        return self.seed_base + key[1]

    def arm_order(self, key: A.AttemptKey) -> list[str]:
        """The pinned arms in the order this attempt runs them, drawn from the trial's seed."""
        return F.arm_order(self.seed(key), key[0], self.arms)

    def open(self, out_f: IO[str], key: A.AttemptKey) -> None:
        if key not in self.planned or key in self.opened or self.current is not None:
            raise RuntimeError(f"attempt {key} is not the next planned attempt of this block")
        order = F.chain_order(self.seed(key), key[0], self.arms)
        _write_synced(out_f, A.attempt_open_record(self.fire, self.run_id, key, self.arms, order, time.time()))
        self.opened.append(key)
        self.current = key

    def close(self, out_f: IO[str], cause: str) -> None:
        if self.current is None:
            return
        _write_synced(out_f, A.attempt_close_record(self.fire, self.run_id, self.current, cause, time.time()))
        self.current = None

    def finish(self, out_f: IO[str], cause: str) -> None:
        """A typed stop or a normal end: close the open attempt, then list what was never opened (round 3)."""
        self.close(out_f, cause)
        not_started = [k for k in self.planned if k not in self.opened]
        _write_synced(out_f, A.block_close_record(self.fire, self.run_id, cause, not_started, time.time()))


def _write_synced(out_f: IO[str], record: Mapping[str, Any]) -> None:
    out_f.write(json.dumps(record) + "\n")
    out_f.flush()
    os.fsync(out_f.fileno())
