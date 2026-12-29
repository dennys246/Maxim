"""The B4 analyzer's verdict path (B4 prerequisite 7b): one fire's record, written once, or nothing.

Design: docs/plans/b4_prereq7_evidence_approach.md §14.6. ``analyze_exp37.py --b4-fence-pins ... --write-verdict``
calls :func:`run`; without ``--write-verdict`` the analyzer prints its record-only fence and attempt sections, never a
value or a statistic (§14.6, no peek). The value is ``_b4_analysis.analyze``'s, over the input ``_evidence_b4.fire_input`` builds, the
same builder the evidence gate uses when it recomputes the value at ``pins.commit`` (§14.7).

Order: the pins by hash and the pinned checkout (OB14); the fire's data file; the ledger at the fetched tip, its
fire whole and every frozen trial finished; the live activity read (``check_repo_settings.b4_activity_read``) with
every non-push entry and bypass acked at origin/main; the analysis; the record. Every failure is a :class:`Refusal`:
nothing is written, and the fire stays unanalyzed. The pilot, engagement, voids and order checks are the gate's.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import _b4_analysis as X
import _b4_attempts as A
import _b4_fence as F
import _evidence_b4 as E
import _evidence_records as R
import _provenance
import check_repo_settings as S

REPO_ROOT = Path(__file__).resolve().parents[1]
PASS_TABLE = "docs/experiments/evidence_pass_table.json"
_REPO = R.Repo(REPO_ROOT)


class Refusal(RuntimeError):
    """No verdict: the reason is printed, nothing is written."""


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            env=_provenance.child_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Refusal(f"git {' '.join(args[:2])} failed: {exc}") from exc
    if check and done.returncode != 0:
        raise Refusal(f"git {' '.join(args[:2])} failed: {done.stderr.strip()[:200]}")
    return done


def is_ancestor(a: str, b: str) -> bool:
    """``a`` is an ancestor of ``b`` or equal to it; any other git answer refuses."""
    code = _git("merge-base", "--is-ancestor", a, b, check=False).returncode
    if code not in (0, 1):
        raise Refusal(f"git cannot place {a[:12]} against {b[:12]}")
    return code == 0


def _blob(ref: str, path: str) -> bytes | None:
    """The file at ``ref`` (None only when absent there), read as the gate reads it; a git failure refuses."""
    try:
        return _REPO.blob(ref, path)
    except (R.GateError, *E.MALFORMED_GIT) as exc:  # a directory, or a git failure
        raise Refusal(f"{ref[:12]}:{path} cannot be read: {exc}") from exc


def named_verdict(path: str | None, main: str, label: str) -> dict[str, str]:
    """``{path, sha256}`` of a committed verdict on origin/main (the gate re-reads it at the merge-base)."""
    if not path:
        raise Refusal(f"a confirmatory verdict needs --{label}-verdict (§14.3)")
    raw = _blob(main, path)
    if raw is None:
        raise Refusal(f"the {label} verdict {path} is not on origin/main")
    return {"path": path, "sha256": R.sha256(raw)}


def _spec(table: Mapping[str, Any], phase: str) -> dict[str, Any]:
    """The phase's frozen ``complete`` spec. Every B4 kind of one phase must state the same one (the confirmatory's
    two kinds): the spec is read before the value, and so before the kind, is known."""
    specs = [
        R.as_dict(R.as_dict(table.get(kind)).get("complete"))
        for kind in sorted(R.B4_KINDS)
        if R.as_dict(R.as_dict(table.get(kind)).get("complete")).get("phase") == phase
    ]
    if not specs:
        raise Refusal(f"the pass table on origin/main has no B4 kind of phase {phase!r}")
    if any(s != specs[0] for s in specs):
        raise Refusal(f"the pass table's B4 kinds of phase {phase!r} state different complete specs")
    if not isinstance(specs[0].get("scenarios"), list) or not isinstance(specs[0].get("trials"), list):
        raise Refusal(f"the {phase} complete spec has no scenarios or trials list")
    return specs[0]


def kind_of(table: Mapping[str, Any], value: str) -> str:
    """The one B4 kind whose pass-table ``values`` hold ``value`` (§1: the kind follows from the value)."""
    kinds = [k for k in sorted(R.B4_KINDS) if value in (R.as_dict(table.get(k)).get("values") or [])]
    if len(kinds) != 1:
        raise Refusal(f"the value {value!r} is in {len(kinds)} B4 kinds' values on origin/main, not exactly one")
    return kinds[0]


def _records(data_bytes: bytes) -> list[dict[str, Any]]:
    """The data file's records, parsed as the gate parses them: a line that is not a JSON object refuses."""
    try:
        return R.json_lines(data_bytes)
    except (R.GateError, UnicodeDecodeError) as exc:
        raise Refusal(f"the data file: {exc}") from exc


def _trials(pins: F.Pins, spec: dict, records: list[dict], ledger: list[dict]) -> list[dict[str, Any]]:
    """Every frozen trial, finished (§3): the fire refuses while any is NEW or RETRY."""
    problems = A.fire_problems(records, ledger, A.FireIdentity.of(pins))
    if problems:
        raise Refusal(f"the fire is not whole ({len(problems)}): " + "; ".join(problems[:5]))
    frozen = {(s, t) for s in spec["scenarios"] for t in spec["trials"]}
    extra = sorted(set(A.all_pairs(records, ledger)) - frozen)
    if extra:
        raise Refusal(f"trials outside the frozen set {extra[:5]}")
    shas = {str(F._evidence(r).get("executed_git_hash")) for r in records if r.get("record_kind") == "harness_row"} | {
        pins.commit
    }
    ancestors = A.ancestors_for(REPO_ROOT, sorted(shas))
    judge = A.git_evidence_judge(REPO_ROOT)
    out = []
    unfinished = []
    for pair in sorted(frozen, key=lambda k: (k[1], k[0])):
        state = A.trial_state(pair, records, ledger, pins, ancestors=ancestors, evidence_judge=judge)
        if state.state not in (A.DECIDED, A.EXHAUSTED):
            unfinished.append(f"{pair[0]}/{pair[1]} {state.state}")
            continue
        out.append(E.trial_entry(pair, state, records, ledger)[0])
    if unfinished:
        raise Refusal(f"{len(unfinished)} trial(s) are not finished: {unfinished[:5]}")
    return out


def unacked_entries(
    read: Mapping[str, Any],
    ledger_acks: Sequence[Any],
    bypass_acks: Sequence[Any],
    read_file: Callable[[str], bytes | None],
) -> list[str]:
    """The live read's non-push entries and bypasses that no valid ack covers, matched as the nightly matches them
    (``check_repo_settings``: corrections resolved per namespace, ids compared as strings, the ack's ``at`` equal to
    the entry's own time, the bypass ack on the ledger ref). A ledger ack never covers a bypass, nor the reverse."""
    ledger = S.effective_acks(list(ledger_acks))
    bypass = S.effective_acks(list(bypass_acks))
    out: list[str] = []
    for e in read["non_push"]:
        ack = ledger.get(str(e.get("id")))
        if ack is None or S.ack_problem(ack, REPO_ROOT, e, read_file=read_file) is not None:
            out.append(f"activity {e.get('id')}")
    for b in read["bypasses"]:
        ack = bypass.get(str(b.get("id")))
        if ack is None or S.bypass_ack_problem(ack, S.LEDGER_REF, b) is not None:
            out.append(f"bypass {b.get('id')}")
    return out


def _activity(pins: F.Pins, ledger: list[dict], acks_at: str) -> tuple[dict, bool]:
    """The live read (§14.6 step 3), and whether a committed ack falls in its window. A non-push entry or a bypass
    that no ack at origin/main names refuses."""
    first = _git("log", "--reverse", "--format=%H", A.ledger_ref(pins.ledger_root), "--", f"fires/{pins.fire_id}/")
    commits = first.stdout.split()
    stamps = [E.iso_instant(e.get("utc")) for e in ledger]
    if not commits or not stamps or any(t is None for t in stamps):
        raise Refusal("the fire's first ledger commit or its block-open times cannot be read")
    try:
        read = S.b4_activity_read(
            repo=S.CANONICAL_REPO,
            first_ledger_commit=commits[0],
            earliest_block_utc=min(t for t in stamps if t is not None),
            is_ancestor=is_ancestor,
        )
    except (S.CannotVerify, OSError, subprocess.SubprocessError) as exc:  # no gh, or it hung: no verdict
        raise Refusal(f"the live activity read cannot verify: {exc}") from exc
    if read["problems"]:
        raise Refusal("the live activity read: " + "; ".join(read["problems"][:3]))
    try:
        ledger_acks, bypass_acks = E.acks(R.Repo(REPO_ROOT), [acks_at])
    except R.GateError as exc:
        raise Refusal(str(exc)) from exc
    try:
        unacked = unacked_entries(read, ledger_acks, bypass_acks, lambda rel: _blob(acks_at, rel))
    except S.CannotVerify as exc:  # an ack or entry time the checker cannot read
        raise Refusal(f"an ack or activity entry cannot be read: {exc}") from exc
    if unacked:
        raise Refusal(f"un-acked ledger activity or bypasses in the window {unacked[:5]} (decision 16: no verdict)")
    window = read["window"]
    span = E.window({"ledger_window": window})
    if span is None:
        raise Refusal(f"the live read's window {window!r} is not a span of at most 28 days")
    return read, bool(E.refusing_acks(pins.fire_id, span, ledger_acks, bypass_acks))


def prepare(pins_path: Path, pins_sha256: str | None, data_path: Path) -> dict[str, Any]:
    """Everything a verdict needs, or a :class:`Refusal`."""
    pins, problems = F.load_pins(pins_path, expected_sha256=pins_sha256)
    if pins is None or problems:
        raise Refusal("the pins: " + "; ".join(problems[:3]))
    pinned = A.pinned_checkout_problems(REPO_ROOT, pins)
    if pinned:
        raise Refusal("the checkout is not the pinned code (OB14): " + "; ".join(pinned))
    if not pins_path.resolve().is_relative_to(REPO_ROOT):
        raise Refusal(f"the pins {pins_path} are not in this checkout")
    rel = data_path.resolve().relative_to(REPO_ROOT).as_posix() if data_path.resolve().is_relative_to(REPO_ROOT) else ""
    if rel != f"{R.DATA_ROOT}/{pins.fire_id}.jsonl":
        raise Refusal(f"the data file is not {R.DATA_ROOT}/{pins.fire_id}.jsonl (§6)")
    try:
        data_bytes = data_path.read_bytes()
    except OSError as exc:
        raise Refusal(f"the data file cannot be read: {exc}") from exc
    records = _records(data_bytes)
    main = _git("rev-parse", "origin/main").stdout.strip()
    try:
        table = json.loads(_blob(main, PASS_TABLE) or b"{}")
    except ValueError as exc:
        raise Refusal(f"the pass table on origin/main is not JSON: {exc}") from exc
    if not isinstance(table, dict):
        raise Refusal("the pass table on origin/main is not an object")
    spec = _spec(table, pins.phase)
    try:
        fires, tip = A.read_ledger_fires(REPO_ROOT, root=pins.ledger_root, at=None)
    except A.LedgerUnavailable as exc:
        raise Refusal(f"the ledger: {exc}") from exc
    ledger = fires.get(pins.fire_id) or []
    if not ledger:
        raise Refusal(f"no ledger record for {pins.fire_id}")
    trials = _trials(pins, spec, records, ledger)
    read, acked = _activity(pins, ledger, main)
    fire = E.fire_input(pins, spec, trials, records, acked=acked)
    if fire is None:
        raise Refusal("the fire input cannot be built")
    return {
        "pins": pins,
        "pins_rel": pins_path.resolve().relative_to(REPO_ROOT).as_posix(),
        "data_path": data_path,
        "data_bytes": data_bytes,
        "records": records,
        "main": main,
        "tip": tip,
        "read": read,
        "fire": fire,
        "trials": trials,
        "table": table,
    }


def build_record(prep: dict[str, Any], analysis: dict[str, Any], named: dict[str, dict[str, str]]) -> dict[str, Any]:
    pins, read = prep["pins"], prep["read"]
    rec: dict[str, Any] = {
        "verdict": analysis["verdict"],
        "fire_id": pins.fire_id,
        "pins": prep["pins_rel"],
        "pins_sha256": pins.sha256,
        "ledger_tip": prep["tip"],
        "ledger_window": read["window"],
        "acks_commit": prep["main"],
        # A record of the live read, not a gate input: the gate cannot repeat it (§14.7).
        "activity": {"repo": S.CANONICAL_REPO, "head": read["activity_head"], "read_at": read["read_at"]},
        "analysis": analysis,
        **named,
    }
    _provenance.stamp_verdict(
        rec,
        repo_root=REPO_ROOT,
        kind=kind_of(prep["table"], analysis["verdict"]),
        data=prep["data_path"],
        data_bytes=prep["data_bytes"],
        scope={"all_rows": True},
        mock=_provenance.any_not_stamped_real([r for r in prep["records"] if r.get("record_kind") == "harness_row"]),
    )
    return rec


def run(pins_path: Path, pins_sha256: str | None, data_path: Path, *, pilot: str | None, engagement: str | None) -> int:
    """``--write-verdict``: exit 0 with the one verdict written; 2 on a refusal; 3 on a provenance refusal. Without
    the flag the analyzer prints the record-only fence and attempt sections, which carry no value (§14.6)."""
    try:
        prep = prepare(pins_path, pins_sha256, data_path)
    except Refusal as exc:
        print(f"ERROR: no B4 verdict: {exc}")
        return 2
    pins = prep["pins"]
    if pins.phase != "confirmatory" and (pilot is not None or engagement is not None):
        print(f"ERROR: no B4 verdict: a {pins.phase} fire names no pilot or engagement verdict (§14.3)")
        return 2
    target = REPO_ROOT / R.DATA_ROOT / f"{pins.fire_id}.verdict.json"
    # A courtesy for the operator, not the guarantee: two runs racing past it would both write. The guarantee is the
    # gate's: one counted verdict per fire, append-only once committed (§3).
    if target.exists():
        print(f"ERROR: {target.name} exists: one verdict per fire, never overwritten (§14.6 step 10)")
        return 2
    try:
        named = (
            {
                "pilot_verdict": named_verdict(pilot, prep["main"], "pilot"),
                "engagement_verdict": named_verdict(engagement, prep["main"], "engagement"),
            }
            if pins.phase == "confirmatory"
            else {}
        )
        analysis = X.analyze(prep["fire"])
        rec = build_record(prep, analysis, named)
    except (Refusal, X.AnalysisError) as exc:
        print(f"ERROR: no B4 verdict: {exc}")
        return 2
    import maxim  # noqa: PLC0415 (the provenance names the package the analyzer imported)
    from maxim.utils.atomic_io import atomic_write_json  # noqa: PLC0415
    from maxim.utils.format_version import with_format_version  # noqa: PLC0415

    try:
        rec["provenance"] = _provenance.in_process_code_provenance(REPO_ROOT, maxim.__file__, out_path=target)
    except _provenance.ProvenanceError as exc:
        print(f"PROVENANCE: {exc}")
        return 3
    if rec["provenance"].get("executed_git_hash") != pins.commit:
        print("PROVENANCE: the analyzer did not run at the pinned commit (decision 13)")
        return 3
    atomic_write_json(target, with_format_version(rec), indent=2)
    # The gate reads git refs, so it cannot judge the uncommitted record here: the self-check is the gate's run on
    # the commit that adds it (§14.6 step 10).
    print(
        f"Wrote {target.relative_to(REPO_ROOT)}: {analysis['verdict']}. Commit it with its data, then run the gate on "
        "that commit: python scripts/lint_evidence_gate.py"
    )
    return 0
