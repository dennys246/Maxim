#!/usr/bin/env python3
"""Pre-registration precedes data, checked by CI (roadmap 1.1.x item 16.8).

The rule (docs/agents/simulation-experiments.md §3, full history in
docs/lessons/experiment-prereg-precedes-data.md): a GATED experiment record —
anything under ``docs/experiments/data/`` — is only evidence of a frozen gate
if its pre-registration (and every amendment governing that data) was ON
``main`` before the first record was written, and the record came from a
clean tree (or says it did not). Exp 53/53b (2026-08-26, release day) broke
this — the 53 prereg reached ``main`` two hours AFTER the first record, the
53b prereg only in the squash that also landed its data — and got an EARNED
ledger row the same afternoon the tag was placed. This lint turns "was the
gate frozen before the data" from a self-attestation into something CI
answers.

What it checks, for every experiment token that has a pre-registration:

* **Map.** Pre-registrations are every ``protocols/*preregistration*.md``,
  every flat ``docs/experiments/*_prereg.md`` (the 1.3-era layout: Exp 58–62,
  R2, R3 — added 1.3.1, when none of 1.3.0's own experiments was governed),
  plus any such file a result doc ``docs/experiments/*.md`` links. A prereg's
  token is its filename up to the first ``_`` with a leading ``exp`` stripped
  (``exp53b_…`` → ``53b``, ``h1_healthy…`` → ``h1``). A data entry (file or
  directory directly under ``docs/experiments/data/``) has the same token
  rule (``53b_cross…`` → ``53b``, ``44b_pilot/`` → ``44b``). A data token is
  governed by the preregs with the same token AND, for a lettered token, by
  its numeric parent's (``53b`` data is governed by the ``53b`` prereg and
  the ``53`` prereg — 53b is 53's declared-delta follow-up). Data whose
  token has no prereg is out of scope (it never claimed a frozen gate).
* **Non-gated entries** are skipped by name: ``dry_run`` / ``dryrun`` /
  ``nonfrozen`` — harness shakedowns that legitimately predate the prereg's
  landing and are never cited as evidence — and by type: a ``.py`` file is an
  analysis instrument that lives beside the records, not a record (three of
  them — two Exp 60 oxygen checks and the Exp 62 cross-pool replay — landed
  in the same commit as their prereg).
* **Time the prereg REACHED the ref:** ``git log --first-parent <ref>
  --diff-filter=A --format=%ct -- <prereg>``. ``--first-parent`` is
  load-bearing: without it a merge-committed PR reports the file's BRANCH
  commit time, and the brief's rule (3) mandates merge commits for data /
  protocol PRs — both review lenses caught this on the first draft. A prereg
  missing from the ref = FAIL. A prereg renamed after its data is a FAIL by
  construction (the rename is when the new path reached the ref).
* **Time each PRE-DATA amendment reached the ref:** every line starting
  ``**Amendment N`` must be a header of the shape ``**Amendment N — <date>,
  PRE-DATA|POST-DATA, …**``; anything else, or an unclassified amendment, is
  a FAIL (a mis-formatted header must not silently drop out of the check).
  PRE-DATA amendments are judged by the first commit on the ref's
  first-parent chain that introduced their header; POST-DATA ones are
  reported, not judged.
* **Time of the data:** the minimum top-level ``ts`` across the entry's
  JSON/JSONL records (epoch seconds, or ISO-8601 WITH an offset; a naive ISO
  string is a FAIL for non-grandfathered entries because its zone is
  unknowable — the one producer, the 44b pilot harness, now writes epoch).
  Files without any ``ts`` (the Exp 52/54 campaign rows, JSON inputs) fall
  back to the entry's first-parent commit time on the ref, then on HEAD (a
  PR branch), then "now" for an uncommitted file. **Every fallback is MORE
  LENIENT than the true first-write time** — a later data time makes
  ``prereg < data`` easier — so the check degrades to commit granularity
  ("data committed after the prereg was on main") and says so with a NOTE
  per entry. A ``.jsonl`` entry first committed after 2026-08-29 with no
  ``ts`` at all is a FAIL: every harness now stamps one.
* **Assertion:** prereg time < data time, and every PRE-DATA amendment time
  < data time. Strict: the same commit fails (that is exactly the squash
  failure mode). A NOTE also counts commits that touched the prereg on the
  ref after the data's first ts (in-place edits without an amendment
  header are otherwise invisible — see "not caught").
* **Clean-tree attestation:** a record (top level or under ``provenance``)
  carrying ``working_tree_dirty_src_scripts: true`` without ``allow_dirty:
  true`` is a FAIL — the harness refused-or-allowed door (item 16.7) covers
  the write path; this covers the record after the fact, including one
  written to ``/tmp`` and moved in. Any ``allow_dirty: true`` must be
  echoed by a result doc for the experiment (the write-up cannot omit it).
* The lint refuses to pass vacuously: a shallow repository, a missing ref,
  or ZERO governed entries is exit 2, never a pass.

**Re-runs (M1b PR 4, 2026-09-30).**

* **Recognising a re-run.** A data entry is a re-run when:
  - its name starts ``rerun_``;
  - its token is ``NNd<MM>`` (a re-run of NN under a fix: ``42d53`` → parent ``42``; ``53bd53`` → ``53b`` → ``53``);
  - a governed entry's name carries a replication / re-baseline / rerun word; or
  - a pre-registration declares it (a scoped amendment, a ``**Scope:**`` line, or an ``RB-<n>`` section).
* **Tokens.** Tokens strip ``rerun_`` and leading zeros (``rerun_exp09_…`` → ``9``).
* **Declaring a re-run.** A re-run needs its own PRE-DATA declaration on the ref before its data:
  - an amendment scoped to it: ``**Amendment N — <date>, PRE-DATA, for `<entry>`[, `<entry>`] …**``, where
    ``for`` sits right after the class and the entries are backticked; or
  - a re-run pre-registration's ``**Scope:**`` line (``docs/experiments/protocols/TEMPLATE_rerun.md``; the
    ``exp<NN>_rerun_…`` filename marks one, and a Scope line in any other pre-registration FAILS, since it would
    otherwise take the original experiment's data out of the lint). A declared entry must be the
    pre-registration's own experiment's data.
* **Which data a declaration governs.**
  - A pre-registration with a Scope line governs only the entries it names.
  - A scoped amendment is judged only against its entries. An unscoped one is still judged against all of the
    token's data, and its failure message suggests scoping it.
* **The explicit forms need a pre-registration.** A ``rerun_`` or ``NNd<MM>`` entry with no governing
  pre-registration fails unless listed in ``UNGOVERNED_RERUNS``. A word-only match with no pre-registration is
  out of scope, as its original is.
* **Timing.** Declarations are timed by walking the pre-registration's first-parent history, not by
  ``git log -S`` on a header needle. The time of (amendment N, entry) is the first commit where N is PRE-DATA
  and its scope names the entry. So re-scoping or a POST→PRE relabel after the data dates from the edit. A
  historical header in an older shape counts by the class it names (``(pre-data; …)``); only the current text
  must meet the grammar.
* **``ts`` and session directories.** A re-run first committed after the freeze carries ``ts`` on every
  record. A directory of session ``report.json`` files is timed from those reports only.
* **A derived verdict is dated by its rows (owner decision 2026-10-12).** The ``ts`` rule applies to every record
  read except a bound verdict (rows, ``report.json``, instrument checks, diagnoses, headers, …). A verdict written by
  ``scripts/_provenance.py::stamp_verdict`` (which never stamps ``ts``) is exempt when its ``ts`` key is ABSENT and
  it is bound to its rows: ``record_kind == "verdict"``; it is the single object of a ``.json`` file; it carries
  ``kind``/``data``/``data_sha256``/``scope``; ``data`` is, as an exact string, a file this lint read in the SAME
  entry; neither file is a symlink; the rows' working-tree bytes hash to ``data_sha256``; and the rows file holds at
  least one record, all of one of the evidence gate's verdict-data kind sets (``VERDICT_DATA_KINDS``). The time argument: ``data_sha256`` hashes the rows' bytes, so the
  verdict post-dates them, and their own ``ts`` (judged by this rule, since they are read here) date the data. A
  ``ts``-less verdict adds nothing to ``first_ts`` and leaves the fallback unchanged, so it can never hide an
  earlier data time, but only while the binding holds. Any failed condition leaves it counted, and the failure
  names the file and the condition. The exemption skips only the ``ts`` count: a verdict's dirty flag, allowance
  and run ids are judged like any record's.
* **The allow_dirty echo.** It now needs a result doc that names the entry (on a path boundary, or by a
  ``harness_run_id`` from its records), in the paragraph that mentions ``allow_dirty``.
* **Frozen exception lists.** ``GRANDFATHERED`` / ``UNGOVERNED_RERUNS`` / ``NOT_GOVERNED`` may only SHRINK
  against the ref's copy of this file, and may only name data first committed before ``EXCEPTIONS_FROZEN``. A
  new exception goes through the committed exceptions file (M1b decision 1), never into this script beside the
  data it excuses.
* **``classify``.** The ``--json`` document is ``{"_format_version", "entries", "failures"}``; per entry it returns PASS | FAIL | GRANDFATHERED | UNGOVERNED_RERUN | NOT_GOVERNED |
  OUT_OF_SCOPE | NON_GATED, whether the entry is a re-run, and the problems. ``--json`` prints it: the surface
  the M1b evidence gate reads.

**Grandfathered entries** (``GRANDFATHERED`` below) are listed by path WITH
the reason — the rule is not weakened for them — and reported as
``GRANDFATHERED (still failing)``; an entry that starts passing (history
rewritten) or names a missing file fails the lint as stale, so the list
cannot outlive its reason.

**Not-governed entries** (``NOT_GOVERNED`` below) are the token rule's
false matches: an entry whose token collides with a prereg that does not
govern it (``r2`` names a ladder RUNG, and the R2 drive-premise check predates
— and is not — the R2 learned-bias experiment). Listed by path with the
reason, reported as ``NOT GOVERNED``, and stale-checked like the grandfather
list: an entry that no longer matches any prereg, or names a missing file,
fails the lint.

**Two classes only:** an amendment is PRE-DATA or POST-DATA for ALL of an
experiment's data. One that is POST-DATA for some records and PRE-DATA for
others (Exp 60's Amendment 2, the freeze: after the apparatus and gate data,
before the trials) is judged by the class its bold header names — here
POST-DATA, reported not judged. That it preceded the trials was checked by
hand (2026-09-27: ~3.5 min before the first trial ``ts``).

**Catches forgetting, not evasion** (house convention for heuristic lints):
``ts`` and the dirty flag are harness-self-reported; a prereg's frozen gates
edited in place after data with no amendment header are only visible through
the post-data-commit NOTE; a POST-DATA label written where PRE-DATA was true
is trusted; a record written elsewhere without provenance and moved in is
only caught if it carries the dirty flag; a ``ts``-less record self-labelled
``record_kind: "verdict"`` and sha-bound to dated rows is exempt whatever
else it carries. It is a forcing function for the
honest author, not a security boundary.

Exits: 0 clean; 1 violations (stderr); 2 cannot check (shallow repo, git
failure, missing ref, nothing governed).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF = "origin/main"

EXPERIMENTS_DIR = Path("docs/experiments")
DATA_DIR = EXPERIMENTS_DIR / "data"
PROTOCOLS_DIR = EXPERIMENTS_DIR / "protocols"

# Gated .jsonl entries first committed on or after this date must carry `ts`.
TS_REQUIRED_FROM = datetime(2026, 8, 29, tzinfo=timezone.utc).timestamp()

# M1b PR 4 (2026-09-30): the exception lists below are FROZEN. They may only shrink against the ref, and may
# only name data first committed on the ref before this instant; a new exception goes through the committed
# exceptions file (M1b decision 1), never into this script in the same PR as the data it excuses.
EXCEPTIONS_FROZEN = datetime(2026, 9, 30, 16, 0, tzinfo=timezone.utc).timestamp()

_RERUN_REASON = (
    "re-run under the original frozen gates before the M1b PR 4 rule (2026-09-30) required a re-run's own "
    "scoped PRE-DATA declaration; nothing declared it in advance"
)

# Explicit, reasoned exceptions — reported as still-failing on every run.
GRANDFATHERED: dict[str, str] = {
    "docs/experiments/data/52d53_phaseB_embodied.jsonl": f"Exp 52 post-D53 re-validation (2026-09-02): {_RERUN_REASON}.",
    "docs/experiments/data/53d53_cross_context_readout.jsonl": (
        f"Exp 53 post-D53 hardware re-run (2026-09-02): {_RERUN_REASON}."
    ),
    "docs/experiments/data/53d53_phase2_aborted_run.jsonl": (
        f"Exp 53 post-D53 phase-2 run, aborted (2026-09-02; disclosed, never evidence): {_RERUN_REASON}."
    ),
    "docs/experiments/data/53b_cross_context_readout_replication_2026-08-28.jsonl": (
        f"Exp 53 R1 replication (2026-08-28), re-reading the original's agent files from a clean tree: {_RERUN_REASON}."
    ),
    "docs/experiments/data/exp56_rebaseline_1204": (
        "Exp 56 re-baseline on Paper 1.20.4 (2026-09-19): declared in the pre-registration's RB-1 section before its "
        "data, but not as a scoped PRE-DATA amendment or Scope line (the grammar did not exist yet)."
    ),
    "docs/experiments/data/53_cross_context_readout.jsonl": (
        "Exp 53 original (2026-08-26 release day): first record 15:04Z from a DIRTY tree at 68f9026e (stamped, no "
        "allow_dirty — the flag did not exist); its pre-registration reached main at 17:05Z (#550), two hours AFTER "
        "the data. Disclosed in docs/experiments/53_cross_context_readout.md and docs/lessons/"
        "experiment-prereg-precedes-data.md; the ledger row rests on the R1 replication "
        "(53b_cross_context_readout_replication_2026-08-28.jsonl) — itself GRANDFATHERED since M1b PR 4 (2026-09-30) "
        "as a re-run with no scoped PRE-DATA declaration."
    ),
    "docs/experiments/data/53b_cross_context_readout.jsonl": (
        "Exp 53b original (2026-08-26): first record 15:57Z from the same DIRTY tree; its pre-registration's only "
        "appearance on main is the squash 617b1625 (#551, 18:27Z) that also landed this file — same commit, so the "
        "freeze-before-data evidence does not exist. Disclosed in the result doc + lesson; superseded by R1."
    ),
    "docs/experiments/data/53_agents": (
        "Exp 53 inputs (the nursery agents' nac/ec state, sha256-pinned by the manifest): landed in the same "
        "squash 617b1625 as PRE-DATA amendments 1–2 of the 53 pre-registration, so 'amendment before data' "
        "cannot be shown for the original run. R1 (2026-08-28) re-read these same files from a clean tree."
    ),
    "docs/experiments/data/53_agents_manifest.json": (
        "Exp 53 manifest — same squash 617b1625 as amendments 1–2 (see 53_agents)."
    ),
    "docs/experiments/data/44b_pilot": (
        "Exp 44b PILOT (instrument shakedown, docs/experiments/44b_pilot.md — explicitly not the confirmatory "
        "run and not evidence for the 44b gates): campaign_start `2026-08-10T11:53:49` is a NAIVE local time "
        "(−0600, i.e. 17:53Z) and precedes the pre-registration commit 1667ad19 (12:10:05 −0600) by 16 minutes "
        "— the prereg was on a branch, not on main, when the pilot began. Surfaced by this lint 2026-08-29; the "
        "confirmatory run has not happened; the harness now writes epoch `ts`."
    ),
    "docs/experiments/data/h1_partc_big_block.jsonl": (
        "H1 Part C `_big` block (2026-08-24, run 20260824T213320Z at b01a6589): stamped "
        "working_tree_dirty_src_scripts: true with no allowance (the --allow-dirty door did not exist). Cited by "
        "the Exp 45 EARNED ledger row (behavioral_graduation_candidates.md) as delivered-shift evidence — surfaced "
        "by the 2026-08-29 review round; disclosed on that row. Re-run under the refusal rule is owed (item 16.7)."
    ),
    "docs/experiments/data/54_targets.json": (
        "Exp 54 sweep-declared Phase B targets (2026-08-26, 93887e6e): provenance block stamped "
        "working_tree_dirty_src_scripts: true with no allowance. A gated INPUT to Phase B/C; disclosed in "
        "docs/experiments/54_nurture_reachy_body.md (2026-08-29). Phase B/C must re-declare from a clean tree "
        "or run with --allow-dirty and echo it."
    ),
}

# Re-runs of experiments with NO pre-registration (M1b PR 4). Frozen like GRANDFATHERED; the next re-run of
# any of these lands a re-run pre-registration first (docs/experiments/protocols/TEMPLATE_rerun.md).
UNGOVERNED_RERUNS: dict[str, str] = {
    "docs/experiments/data/42d53_results.jsonl": (
        "Exp 42 post-D53 re-validation (2026-09-01): Exp 42 never had a pre-registration file (its design lives in "
        "the result doc); rows rebuilt from sandboxes (ledger T1-6 caveat)."
    ),
    "docs/experiments/data/42d53_results_gateoff.jsonl": "Exp 42 post-D53 gate-off arm (2026-09-01): as 42d53_results.",
    "docs/experiments/data/rerun_exp09_2026-09-24": (
        "Exp 09 re-run (2026-09-24): Exp 09 has no pre-registration; the run ended planning_failed and backs no "
        "status (ledger T3-9 STALE since 2026-09-30)."
    ),
    "docs/experiments/data/rerun_exp10_2026-09-27": (
        "Exp 10 re-run (2026-09-27): Exp 10 has no pre-registration; every session ended planning_failed and it "
        "backs no status (ledger T1-1 STALE since 2026-09-30). The complete re-run (outstanding O19) lands a "
        "re-run pre-registration first."
    ),
}

# Token-collision exceptions: the entry matches a prereg's token but is not that experiment's data.
NOT_GOVERNED: dict[str, str] = {
    "docs/experiments/data/r2_drive_premise.json": (
        "The R2 drive-premise CHECK (2026-09-07, PREMISE-NULL; docs/experiments/r2_drive_premise_check.md): a "
        "premise probe run with no pre-registration. Its token `r2` is the ladder rung, shared with the later "
        "R2 LEARNED-BIAS preregs (r2_learned_bias_prereg.md 2026-09-12, _v2 2026-09-13), which do not govern it "
        "and which ran no live data (closed offline, 2026-09-12)."
    ),
}

NON_GATED_MARKERS = ("dry_run", "dryrun", "nonfrozen")
NON_RECORD_SUFFIXES = (".py",)
RERUN_PREFIX = "rerun_"
_RERUN_WORDS = re.compile(r"(?<![a-z])(?:rerun|replicat|rebaseline)", re.I)
# `**Scope:** \`<entry>\`[, …]` at a line start: the entries a re-run pre-registration governs (anything else
# after `**Scope:**` is prose and ignored — result docs use it that way).
_SCOPE_LINE = re.compile(r"^(?:>\s*)?\*\*Scope:\*\*\s*(`[^`]+`(?:\s*(?:,\s*and\b|,|;|\band\b)\s*`[^`]+`)*)", re.M)
_ENTRY_LIST = re.compile(r"`[^`]+`(?:\s*(?:,\s*and\b|,|;|\band\b)\s*`[^`]+`)*")
_RB_START = re.compile(r"^\s*(?:#+\s*|[-*]\s*)?\*{0,2}RB-\d+\b")
_SECTION_END = re.compile(r"^\s*(?:#|[-*]\s+\*\*)")
_PREREG_LINK = re.compile(
    r"\(([^)\s\[(]*(?:protocols/[^)\s\[(]*preregistration[^)\s\[(]*|[^)\s\[(/]*_prereg)\.md)(?:#[^)]*)?\)"
)
# A header may sit in a blockquote (`> **Amendment 2 — …**`, Exp 60's freeze): it must not drop out.
_AMENDMENT_LINE = re.compile(r"^(?:>\s*)?\*\*Amendment\s+(\d+)\b.*$", re.M)
# The bold header may wrap across lines: `**Amendment N — <date>, PRE-DATA, …**`
_AMENDMENT_HEADER = re.compile(r"^(?:>\s*)?\*\*Amendment\s+(\d+)\s+—(.*?)\*\*", re.M | re.S)
_TS_KEY = "ts"


class LintError(RuntimeError):
    """The check cannot be performed (exit 2) — never a pass."""


def _git(repo_root: Path, *args: str, check: bool = True) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:  # a hung git is a typed failure every caller handles, not a traceback
        raise LintError(f"git {' '.join(args)}: timed out after {exc.timeout}s") from exc
    if r.returncode != 0 and not check:
        return ""
    if r.returncode != 0:
        raise LintError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def token_of(name: str) -> str:
    """``exp53b_cross…`` → ``53b``; ``44b_pilot`` → ``44b``; ``h1_doa_sweep.jsonl`` → ``h1``;
    ``rerun_exp09_2026-09-24`` → ``9`` (M1b PR 4: the ``rerun_`` prefix and leading zeros are not the token)."""
    stem = name.split("/")[-1]
    if stem.startswith(RERUN_PREFIX):
        stem = stem[len(RERUN_PREFIX) :]
    if stem.startswith("exp") and len(stem) > 3 and stem[3].isdigit():
        stem = stem[3:]
    head = stem.split("_", 1)[0].split(".", 1)[0]
    m = re.fullmatch(r"0+(\d.*)", head)
    return m.group(1) if m else head


def parent_token(token: str) -> str | None:
    """``53b`` → ``53``; ``42d53`` → ``42`` (a re-run of 42 under the D53 fix); ``53bd53`` → ``53b``;
    ``53`` → None; ``h1`` → None."""
    m = re.fullmatch(r"(\d+[a-z]*)d\d+", token)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(\d+)[a-z]+", token)
    return m.group(1) if m else None


def parent_chain(token: str) -> list[str]:
    """Every ancestor: ``53bd53`` → [``53b``, ``53``]."""
    out: list[str] = []
    cur = parent_token(token)
    while cur and cur not in out:
        out.append(cur)
        cur = parent_token(cur)
    return out


def is_rerun_prereg(prereg: Path) -> bool:
    """The re-run pre-registration filename form (protocols/TEMPLATE_rerun.md): ``exp<NN>_rerun_…``."""
    return "_rerun_" in prereg.name


def owns(prereg: Path, entry: str) -> bool:
    """Whether ``prereg``'s experiment is the entry's own (its token or an ancestor of it)."""
    tok = token_of(entry)
    return token_of(prereg.name) in {tok, *parent_chain(tok)}


def rerun_by_name(name: str) -> bool:
    """A re-run by its name: ``rerun_…``, a ``NNd<MM>`` token, or a replication / re-baseline / rerun word."""
    return (
        name.startswith(RERUN_PREFIX)
        or bool(re.fullmatch(r"\d+[a-z]*d\d+", token_of(name)))
        or bool(_RERUN_WORDS.search(name))
    )


class Declarations:
    """What one version of a pre-registration declares: its amendments (number, PRE-DATA?, scope or None for
    unscoped), its ``**Scope:**`` entries (a re-run pre-registration governs only these), and the entries its
    ``RB-<n>`` re-baseline sections name."""

    __slots__ = ("amendments", "scope", "rb_entries")

    def __init__(self) -> None:
        self.amendments: list[tuple[int, bool, frozenset[str] | None]] = []
        self.scope: set[str] = set()
        self.rb_entries: set[str] = set()


def _normalise_entry(raw: str) -> str:
    """A declared entry as a top-level name under the data directory: whitespace from a wrapped line removed, a
    trailing ``/`` and a ``docs/experiments/data/`` or ``data/`` prefix dropped."""
    name = "".join(raw.split()).rstrip("/")
    for prefix in (f"{DATA_DIR.as_posix()}/", "data/"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return name


def _entry_list(text: str) -> list[str] | None:
    """Backticked entry names separated by ``,`` / ``;`` / ``and`` / ``, and``; None when ``text`` does not open
    with one. Raises LintError for a name that cannot be a top-level data entry."""
    m = _ENTRY_LIST.match(text)
    if not m:
        return None
    names = [_normalise_entry(n) for n in re.findall(r"`([^`]+)`", m.group(0))]
    bad = [n for n in names if not n or "/" in n]
    if bad:
        raise LintError(f"declared entry {bad[0]!r} is not a top-level name under {DATA_DIR}/")
    return names


def parse_declarations(text: str, label: str, *, strict: bool = True) -> Declarations:
    """Raises LintError on a malformed amendment header or an unparseable positional scope. ``strict=False`` reads
    a HISTORICAL version: a header of any shape counts by the class it names (``(pre-data; …)`` included) and
    one naming none is skipped — only the current text must meet the grammar, but a class declared earlier in
    an older shape still dates from when it was declared."""
    d = Declarations()
    for line_m in _AMENDMENT_LINE.finditer(text):
        header_m = _AMENDMENT_HEADER.match(text, line_m.start())
        if not strict:
            loose = re.match(r"(?:>\s*)?\*\*Amendment\s+(\d+)\b(.*?)\*\*", text[line_m.start() :], re.S)
            # The class must be the header's FIRST clause: `(pre-data; …)` or `— <date>, PRE-DATA`. A bold prose
            # line that merely mentions pre-data ("drafted as pre-data but not in force") declares nothing.
            lead = (
                re.match(
                    r"\s*(?:\(\s*(pre-data|post-data)\b|—\s*[^,*]*,\s*(pre-data|post-data)\b)", loose.group(2), re.I
                )
                if loose
                else None
            )
            if lead:
                body = " ".join(loose.group(2).split())
                scope = None
                fm = re.search(r"\b(?:PRE|POST)-DATA\s*,\s*for\s+", body, re.I)
                try:
                    names = _entry_list(body[fm.end() :]) if fm else None
                except LintError:
                    names = None
                if names:
                    scope = frozenset(names)
                kind = (lead.group(1) or lead.group(2)).upper()
                d.amendments.append((int(loose.group(1)), kind == "PRE-DATA", scope))
            continue
        body = " ".join(header_m.group(2).split()) if header_m else ""
        kinds = re.findall(r"\b(PRE-DATA|POST-DATA)\b", body)
        if header_m is None or len(set(kinds)) != 1:
            raise LintError(
                f"{label}: amendment header is not of the shape `**Amendment N — <date>, PRE-DATA|POST-DATA, …**`: "
                f"{line_m.group(0)[:90]!r} — an unclassified amendment cannot be judged and must not drop out"
            )
        after = body[re.search(r"\b(?:PRE|POST)-DATA\b", body).end() :]
        scope: frozenset[str] | None = None
        fm = re.match(r"\s*,\s*for\s+", after)
        if fm:
            names = _entry_list(after[fm.end() :])
            if not names:
                raise LintError(
                    f"{label}: amendment {header_m.group(1)} has `for` after its class but no backticked entry "
                    "(`for \\`<entry>\\`[, \\`<entry>\\`]`) — a scope that does not parse cannot be judged"
                )
            scope = frozenset(names)
        d.amendments.append((int(header_m.group(1)), kinds[0] == "PRE-DATA", scope))
    for m in _SCOPE_LINE.finditer(text):
        try:
            d.scope.update(_entry_list(m.group(1)) or [])
        except LintError:
            if strict:
                raise
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if _RB_START.match(line):
            j = i + 1
            block = [line]
            while j < len(lines) and not _SECTION_END.match(lines[j]):
                block.append(lines[j])
                j += 1
            d.rb_entries.update(re.findall(r"data/([\w.\-]+)", "\n".join(block)))
    return d


def declaration_history(repo_root: Path, ref: str, prereg: Path) -> dict[str, dict]:
    """First times on ``ref``'s first-parent chain (M1b PR 4 — replaces ``git log -S``, which an edited header
    defeats): ``unscoped[N]`` = the first commit where amendment N is PRE-DATA and unscoped; ``scoped[(N, e)]`` =
    the first where N is PRE-DATA and its scope names entry e; ``scope[e]`` = the first where a Scope line names e.
    Re-scoping, a POST→PRE label flip, or an entry added to a scope later all get the LATER time."""
    out: dict[str, dict] = {"unscoped": {}, "scoped": {}, "scope": {}}
    log = _git(repo_root, "log", "--first-parent", "--reverse", "--format=%H %ct", ref, "--", str(prereg))
    for line in log.split("\n"):
        if not line.strip():
            continue
        sha, ct = line.split()
        present = _git(repo_root, "cat-file", "-t", f"{sha}:{prereg.as_posix()}", check=False).strip() == "blob"
        text = _git(repo_root, "show", f"{sha}:{prereg.as_posix()}") if present else ""
        try:
            # A version that meets today's grammar is read by it (#1014: the lenient reading demands the class as the
            # header's FIRST clause, so `— 2026-10-01, apparatus, PRE-DATA` passed now but was never matched in history).
            decl = parse_declarations(text, f"{prereg}@{sha[:8]}")
        except LintError:
            decl = parse_declarations(text, f"{prereg}@{sha[:8]}", strict=False)
        now: dict[str, set] = {"unscoped": set(), "scoped": set(), "scope": set(decl.scope)}
        for num, pre, scope in decl.amendments:
            if pre and scope is None:
                now["unscoped"].add(num)
            elif pre:
                now["scoped"].update((num, e) for e in scope)
        # Only the CURRENT contiguous run counts: a declaration that disappears, or flips to POST-DATA, and comes
        # back later dates from its return (removed-then-re-added, PRE→POST→PRE).
        for kind, keys in now.items():
            for gone in set(out[kind]) - keys:
                del out[kind][gone]
            for k in keys:
                out[kind].setdefault(k, int(ct))
    return out


# Any markdown heading outside a fenced code block ends an amendment's body, as the next amendment header does.
_HEADING = re.compile(r"^#{1,6}\s")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _block_end(text: str, at: int, end: int) -> int:
    """Where the block starting at ``at`` ends: the first markdown heading line before ``end`` that sits outside a
    fenced code block (a ``# comment`` in a shell snippet is not a heading; delta review 3), else ``end``. Fences
    follow CommonMark (delta review 4): a closer is the opener's character, at least as long, with nothing after it,
    so a fenced ```` ```bash ```` line inside a longer fence does not close it."""
    pos, fence = at, ""
    for line in text[at:end].splitlines(keepends=True):
        m = _FENCE.match(line.rstrip("\n"))
        if fence:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2).strip():
                fence = ""
        elif m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = m.group(1)
        elif _HEADING.match(line):  # the header line itself is never a heading
            return pos
        pos += len(line)
    return end


def amendment_body(text: str, number: int) -> str:
    """Amendment ``number``'s text: each block headed ``number``, from its header line to the next amendment header
    or markdown heading outside a fenced code block, trailing whitespace dropped, so appending the next amendment
    (with its blank-line separator) never changes it. Two blocks with one number are both its text, so a second
    header added later changes the body (delta review 3: it cannot borrow the first block's time). Empty when absent.
    Headers are found line-anchored (:data:`_AMENDMENT_LINE`), so a bold mention in prose is not one."""
    starts = [(int(m.group(1)), m.start()) for m in _AMENDMENT_LINE.finditer(text)]
    blocks = []
    for i, (n, at) in enumerate(starts):
        if n == number:
            end = starts[i + 1][1] if i + 1 < len(starts) else len(text)
            blocks.append(text[at : _block_end(text, at, end)].rstrip())
    return "\n\n".join(blocks)


@dataclass(frozen=True)
class AmendmentHistory:
    """One amendment's life on a ref's first-parent line: when it first appeared, each distinct body it has had (in
    order), and whether it ever disappeared after appearing. Built in memory from git, never persisted, so CC3 does
    not apply."""

    first_time: int
    versions: tuple[str, ...]
    removed: bool

    @property
    def frozen(self) -> bool:
        """Unchanged since it first appeared: one body, never removed (B4 7b: a pre-data statement edited after data
        is not pre-data)."""
        return len(self.versions) == 1 and not self.removed


def amendment_history(repo_root: Path, ref: str, prereg: Path) -> dict[int, AmendmentHistory]:
    """Every amendment's :class:`AmendmentHistory` on ``ref``'s first-parent chain, read beside
    :func:`declaration_history` (which dates declarations; this one says whether the text held still)."""
    first: dict[int, int] = {}
    versions: dict[int, list[str]] = {}
    removed: set[int] = set()
    log = _git(repo_root, "log", "--first-parent", "--reverse", "--format=%H %ct", ref, "--", str(prereg))
    for line in log.split("\n"):
        if not line.strip():
            continue
        sha, ct = line.split()
        present = _git(repo_root, "cat-file", "-t", f"{sha}:{prereg.as_posix()}", check=False).strip() == "blob"
        text = _git(repo_root, "show", f"{sha}:{prereg.as_posix()}") if present else ""
        numbers = {int(m.group(1)) for m in _AMENDMENT_LINE.finditer(text)}
        removed |= set(first) - numbers
        for n in sorted(numbers):
            body = amendment_body(text, n)
            first.setdefault(n, int(ct))
            if not versions.get(n) or versions[n][-1] != body:
                versions.setdefault(n, []).append(body)
    return {n: AmendmentHistory(first[n], tuple(versions[n]), n in removed) for n in first}


def prereg_map(repo_root: Path) -> tuple[dict[str, set[Path]], dict[str, set[Path]], list[str]]:
    """(token → preregs, token → result docs naming a prereg, notes)."""
    preregs: dict[str, set[Path]] = {}
    docs: dict[str, set[Path]] = {}
    notes: list[str] = []
    for prereg in sorted((repo_root / PROTOCOLS_DIR).glob("*preregistration*.md")):
        preregs.setdefault(token_of(prereg.name), set()).add(prereg.relative_to(repo_root))
    # The 1.3-era layout: `docs/experiments/<token>_…_prereg.md`, flat beside the result docs (Exp 58-62,
    # R2, R3). Reading only protocols/ left every 1.3.0 experiment ungoverned (roadmap 1.3.1).
    for prereg in sorted((repo_root / EXPERIMENTS_DIR).glob("*_prereg.md")):
        preregs.setdefault(token_of(prereg.name), set()).add(prereg.relative_to(repo_root))
    for doc in sorted((repo_root / EXPERIMENTS_DIR).glob("*.md")):
        text = doc.read_text(errors="replace")
        for m in _PREREG_LINK.finditer(text):
            target = (doc.parent / m.group(1)).resolve()
            try:
                rel = target.relative_to(repo_root)
            except ValueError:
                notes.append(
                    f"{doc.relative_to(repo_root)}: prereg link resolves outside the repo — ignored: {m.group(1)}"
                )
                continue
            tok = token_of(rel.name)
            preregs.setdefault(tok, set()).add(rel)
            docs.setdefault(tok, set()).add(doc.relative_to(repo_root))
    return preregs, docs, notes


def first_commit_time(repo_root: Path, ref: str, path: Path) -> int | None:
    """Epoch of the first commit on ``ref``'s FIRST-PARENT chain that added ``path`` (None: not on ref)."""
    out = _git(repo_root, "log", "--first-parent", ref, "--diff-filter=A", "--format=%ct", "--", str(path)).split()
    return int(out[-1]) if out else None


def commits_after(repo_root: Path, ref: str, path: Path, after: float) -> int:
    """Commits on the ref's first-parent chain touching ``path`` with committer time > ``after``."""
    out = _git(repo_root, "log", "--first-parent", ref, "--format=%ct", "--", str(path)).split()
    return sum(1 for t in out if int(t) > after)


def _parse_ts(value: object) -> tuple[float | None, bool]:
    """(epoch, naive) from a float `ts` or an ISO-8601 string."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), False
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None, False
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc).timestamp(), True
        return dt.timestamp(), False
    return None, False


def _parse_records(suffix: str, text: str):
    if suffix == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj
    elif suffix == ".json":
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return
        if isinstance(obj, list):
            yield from (o for o in obj if isinstance(o, dict))
        elif isinstance(obj, dict):
            yield obj


def _dirty_flag(rec: dict) -> bool:
    prov = rec.get("provenance") if isinstance(rec.get("provenance"), dict) else {}
    return rec.get("working_tree_dirty_src_scripts") is True or prov.get("working_tree_dirty_src_scripts") is True


def _allow_flag(rec: dict) -> bool:
    prov = rec.get("provenance") if isinstance(rec.get("provenance"), dict) else {}
    return rec.get("allow_dirty") is True or prov.get("allow_dirty") is True


class DataFacts:
    __slots__ = (
        "first_ts",
        "naive",
        "allow_dirty",
        "dirty_unallowed",
        "has_records",
        "missing_ts",
        "missing",
        "exempt",
        "run_ids",
    )

    def __init__(self) -> None:
        self.first_ts: float | None = None
        self.naive = False
        self.allow_dirty = False
        self.dirty_unallowed = 0
        self.has_records = False
        self.missing_ts = 0  # records with no usable `ts` (a bound verdict's ABSENT `ts` is not counted)
        self.missing: dict[str, str | None] = {}  # file -> why a ts-less VERDICT in it is not exempt (None: not one)
        self.exempt: list[str] = []  # "<verdict> -> <rows>" for each ts-less verdict its binding exempted
        self.run_ids: set[str] = set()


_VERDICT_FIELDS: tuple[tuple[str, type], ...] = (("kind", str), ("data", str), ("data_sha256", str), ("scope", dict))
# The record kinds a verdict's data may hold: the evidence gate's own sets (scripts/_evidence_records.py::judge_verdict,
# pinned equal by a test), so this rule exempts no verdict that gate would refuse for its data's kinds.
VERDICT_DATA_KINDS: tuple[frozenset[str], ...] = (
    frozenset({"harness_row", "harness_header"}),
    frozenset({"harness_event", "harness_run_end"}),
)


def _exemptible(rec: dict) -> bool:
    """A record the ``ts`` rule MAY exempt: a derived verdict (``record_kind == "verdict"`` exactly) whose ``ts`` key
    is ABSENT, the shape ``scripts/_provenance.py::stamp_verdict`` writes. A present-but-broken ``ts`` is a broken
    record, never this shape. Whether it IS exempt is its binding's question (:func:`_verdict_binding_problem`)."""
    return rec.get("record_kind") == "verdict" and _TS_KEY not in rec


def _single_object_json(path: Path, raw: bytes) -> bool:
    if path.suffix != ".json":
        return False
    try:
        return isinstance(json.loads(raw.decode("utf-8", errors="replace")), dict)
    except json.JSONDecodeError:
        return False


def _verdict_binding_problem(rec: dict, rel: str, read: dict[str, tuple[Path, bytes, list[dict]]]) -> str | None:
    """Why a ts-less verdict is NOT bound to dated rows (None: it is, and it is exempt from the ``ts`` rule).
    ``rel`` is the verdict's own file; ``read`` maps the exact repo-relative posix path of every file
    :func:`data_facts` read for this entry to (the path, its bytes read ONCE, the records parsed from those bytes), so
    the bytes hashed here are the bytes whose ``ts`` this rule dated.

    The time argument (owner decision 2026-10-12): ``data_sha256`` hashes the rows' bytes, so the verdict was
    written after them. Its rows' own ``ts`` date the data, and this same rule judges them, because the rows must
    be a file read here. A verdict with no ``ts`` adds nothing to ``first_ts`` and leaves ``fallback`` unchanged,
    so exempting it can never hide an earlier data time. That holds only while the binding holds: every condition
    below is load-bearing, and any failure leaves the record counted (fail closed)."""
    path, raw, _ = read[rel]
    if not _single_object_json(path, raw):
        return "not a single-object .json verdict file (a .jsonl line or a list element)"
    lacking = [k for k, t in _VERDICT_FIELDS if not isinstance(rec.get(k), t)]
    if lacking:
        return f"lacks the stamp_verdict field(s) {', '.join(lacking)}"
    bound = read.get(rec["data"])  # the exact string, never normalised
    if bound is None:
        return f"`data` {rec['data']!r} is not a file this rule read in this entry"
    rows_path, rows_raw, rows = bound
    if path.is_symlink() or rows_path.is_symlink():
        return f"the verdict or its rows file {rec['data']} is a symlink"
    if hashlib.sha256(rows_raw).hexdigest() != rec["data_sha256"]:
        return f"the bytes of {rec['data']} do not hash to its data_sha256"
    kinds = {k if isinstance(k := r.get("record_kind"), str) else f"<{type(k).__name__}>" for r in rows}  # as kind_of
    if not rows or not any(kinds <= allowed for allowed in VERDICT_DATA_KINDS):
        return (
            f"{rec['data']} holds no record, or record kinds outside one of the evidence gate's verdict-data sets "
            "(harness_row/harness_header, or harness_event/harness_run_end): no verdict chaining"
        )
    return None


def data_facts(entry: Path, *, repo_root: Path) -> DataFacts:
    """A directory holding session ``report.json`` files is judged by those reports ONLY — its time, dirty flag,
    allowance and run ids (restored agent state and harness rows beside them are not read here; binding a sim to
    the harness row that allowed it is the evidence gate's job, M1b decision 4); otherwise every JSON / JSONL file
    under the entry. A ts-less verdict bound to its rows is not counted as missing ``ts``
    (:func:`_verdict_binding_problem`); its dirty flag, allowance and run ids are counted like any record's."""
    facts = DataFacts()
    if entry.is_file():
        files = [entry]
    else:
        reports = sorted(entry.rglob("report.json"))
        files = reports or sorted(p for p in entry.rglob("*") if p.suffix in (".json", ".jsonl"))
    read: dict[str, tuple[Path, bytes, list[dict]]] = {}
    for f in files:  # each file's bytes are read ONCE: parsed, dated and (if a verdict binds them) hashed
        raw = f.read_bytes()
        read[f.relative_to(repo_root).as_posix()] = (
            f,
            raw,
            list(_parse_records(f.suffix, raw.decode("utf-8", errors="replace"))),
        )
    for rel, (f, _raw, recs) in read.items():
        for rec in recs:
            facts.has_records = True
            if _allow_flag(rec):
                facts.allow_dirty = True
            elif _dirty_flag(rec):
                facts.dirty_unallowed += 1
            prov = rec.get("provenance") if isinstance(rec.get("provenance"), dict) else {}
            for rid in (rec.get("harness_run_id"), prov.get("harness_run_id")):
                if isinstance(rid, str) and rid:
                    facts.run_ids.add(rid)
            ts, naive = _parse_ts(rec.get(_TS_KEY))
            if ts is None:
                why = None
                if _exemptible(rec):
                    why = _verdict_binding_problem(rec, rel, read)
                    if why is None:  # skip ONLY the missing-`ts` count: the accounting above already ran
                        facts.exempt.append(f"{rel} -> {rec['data']}")
                        continue
                elif rec.get("record_kind") == "verdict":
                    why = "its `ts` is present but does not parse"
                facts.missing_ts += 1
                if facts.missing.get(rel) is None:  # keep a verdict's reason over a plain record's None
                    facts.missing[rel] = why
                continue
            facts.naive |= naive
            if facts.first_ts is None or ts < facts.first_ts:
                facts.first_ts = ts
    return facts


def data_time(repo_root: Path, ref: str, rel: Path, facts: DataFacts) -> tuple[float, str, bool]:
    """(first-write time, how it was established, fallback?)."""
    if facts.first_ts is not None:
        return facts.first_ts, "first ts", False
    t = first_commit_time(repo_root, ref, rel)
    if t is not None:
        return float(t), f"first commit on {ref} (no ts field — commit granularity, LENIENT)", True
    t = first_commit_time(repo_root, "HEAD", rel)
    if t is not None:
        return float(t), "first commit on HEAD (not on the ref yet; no ts field — LENIENT)", True
    return time.time(), "now (uncommitted; no ts field — LENIENT)", True


def _fmt(t: float | int) -> str:
    return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


class _Index:
    """Everything the per-entry judgement consults, built once per run."""

    def __init__(self, repo_root: Path, ref: str) -> None:
        self.repo_root, self.ref = repo_root, ref
        by_token, self.docs_by_token, self.notes = prereg_map(repo_root)
        self.decl: dict[Path, Declarations] = {}
        for preregs in by_token.values():
            for prereg in preregs:
                full = repo_root / prereg
                # A linked prereg that does not exist fails only when data it governs is judged (as before).
                self.decl[prereg] = (
                    parse_declarations(full.read_text(errors="replace"), str(prereg))
                    if full.exists()
                    else Declarations()
                )
        # A RE-RUN pre-registration (the template's filename form, `exp<NN>_rerun_…`) governs ONLY the entries its
        # `**Scope:**` line names: it must not retroactively govern the original run's data. The narrowing is keyed
        # on the filename, never on the Scope line alone — a Scope line added to an ORIGINAL pre-registration would
        # otherwise silently take that experiment's data out of the lint; there it is a failure (``self.problems``).
        self.problems: list[str] = []
        self.by_token = {t: {p for p in ps if not is_rerun_prereg(p)} for t, ps in by_token.items()}
        self.scoped: dict[str, set[Path]] = {}
        for prereg, d in self.decl.items():
            if d.scope and not is_rerun_prereg(prereg):
                self.problems.append(
                    f"{prereg}: a `**Scope:**` line belongs only in a re-run pre-registration (`exp<NN>_rerun_…`, "
                    "protocols/TEMPLATE_rerun.md); in an original pre-registration declare a re-run with a scoped amendment"
                )
                continue
            if is_rerun_prereg(prereg) and not d.scope:
                self.problems.append(f"{prereg}: a re-run pre-registration names its entries in a `**Scope:**` line")
            for e in d.scope:
                self.scoped.setdefault(e, set()).add(prereg)
        self.docs_by_prereg: dict[Path, set[Path]] = {}
        for doc in sorted((repo_root / EXPERIMENTS_DIR).glob("*.md")):
            for m in _PREREG_LINK.finditer(doc.read_text(errors="replace")):
                try:
                    rel = (doc.parent / m.group(1)).resolve().relative_to(repo_root)
                except ValueError:
                    continue
                self.docs_by_prereg.setdefault(rel, set()).add(doc.relative_to(repo_root))
        self._history: dict[Path, dict[str, dict]] = {}

    def history(self, prereg: Path) -> dict[str, dict]:
        if prereg not in self._history:
            self._history[prereg] = declaration_history(self.repo_root, self.ref, prereg)
        return self._history[prereg]

    def governing(self, name: str) -> set[Path]:
        tok = token_of(name)
        out = set(self.scoped.get(name, ()))
        for t in [tok, *parent_chain(tok)]:
            out |= self.by_token.get(t, set())
        return out

    def is_rerun(self, name: str) -> bool:
        return rerun_by_name(name) or name in self.scoped or any(name in d.rb_entries for d in self.decl.values())

    @staticmethod
    def explicit_rerun(name: str) -> bool:
        """The re-run forms that need a pre-registration even when the experiment has none: the ``rerun_``
        prefix and the ``NNd<MM>`` token. A replication / re-baseline word alone on an ungoverned entry is out of
        scope, as its original is."""
        return name.startswith(RERUN_PREFIX) or bool(re.fullmatch(r"\d+[a-z]*d\d+", token_of(name)))


def _names_entry(text: str, name: str) -> list[str]:
    """The paragraphs of ``text`` that name ``name`` on a path boundary (``53d53_x`` does not name ``53_x``)."""
    pat = re.compile(r"(?<![\w.\-])" + re.escape(name) + r"(?![\w\-]|\.\w)")
    return [para for para in re.split(r"\n\s*\n", text) if pat.search(para)]


def record_form_problems(ix: _Index, entry: Path, *, facts, fallback: bool, added, governing) -> list[str]:
    """The records' own form (ts present and zoned, dirty stamps allowed and echoed): judged on every governed or
    excepted entry, and never excused by an exceptions-file clause."""
    out: list[str] = []
    rerun = ix.is_rerun(entry.name)
    if fallback and entry.suffix == ".jsonl" and facts.has_records and added is not None and added >= TS_REQUIRED_FROM:
        out.append("a .jsonl record file committed after 2026-08-29 must carry epoch `ts` on its records")
    if rerun and (added is None or added >= EXCEPTIONS_FROZEN) and (fallback or facts.missing_ts):
        msg = "a re-run recorded after the M1b PR 4 freeze carries `ts` on every record (every report.json, if any)"
        if facts.missing:
            msg += "; no `ts` in: " + "; ".join(
                f"{f} (a verdict, not exempt: {why})" if why else f for f, why in sorted(facts.missing.items())
            )
        out.append(msg)
    if facts.naive:
        out.append("`ts` is a naive ISO-8601 string (no UTC offset) — its zone is unknowable; write epoch seconds")
    if facts.dirty_unallowed:
        out.append(
            f"{facts.dirty_unallowed} record(s) stamp working_tree_dirty_src_scripts: true without "
            "allow_dirty: true — a gated record from a dirty tree is refused or explicitly allowed, never silent"
        )
    if facts.allow_dirty:
        docs = set().union(*(ix.docs_by_prereg.get(p, set()) for p in governing))
        echoed = False
        for d in docs:
            text = (ix.repo_root / d).read_text(errors="replace")
            paras = _names_entry(text, entry.name) + [p for rid in facts.run_ids for p in _names_entry(text, rid)]
            echoed |= any("allow_dirty" in para for para in paras)
        if not echoed and not governing:
            out.append(
                "records carry allow_dirty: true, and no pre-registration governs the entry, so no result doc can echo "
                "the allowance — land a re-run pre-registration (protocols/TEMPLATE_rerun.md) to move the entry onto "
                "the governed path, then echo `allow_dirty` in its write-up (#1037)"
            )
        elif not echoed:
            out.append(
                "records carry allow_dirty: true but no result doc of this experiment names the entry (or its "
                "harness_run_id) in a paragraph mentioning `allow_dirty` — the write-up must echo the allowance"
            )
    return out


def classify(
    ix: _Index,
    entry: Path,
    *,
    grandfathered: dict[str, str],
    not_governed: dict[str, str],
    ungoverned_reruns: dict[str, str],
    excepted: dict[str, str] | None = None,
) -> dict:
    """One data entry's judgement: ``status`` PASS | FAIL | GRANDFATHERED | UNGOVERNED_RERUN | NOT_GOVERNED |
    OUT_OF_SCOPE | NON_GATED | EXCEPTED, ``rerun``, ``problems`` and ``notes``. ``excepted``: entry -> the reason of
    an ACTIVE `kind: "prereg"` clause (:func:`active_prereg_exceptions`); it excuses only a SUBSTANTIVE failure
    (the prereg missing, later than the data, a re-run undeclared), never a list-hygiene one. The surface M1b PR 5's evidence gate reads
    (also printed per entry by ``--json``)."""
    repo_root, ref = ix.repo_root, ix.ref
    excepted = excepted or {}
    rel = entry.relative_to(repo_root)
    key, name = rel.as_posix(), entry.name
    out: dict = {"entry": key, "status": "PASS", "rerun": False, "problems": [], "notes": []}
    if any(mk in name for mk in NON_GATED_MARKERS) or entry.suffix in NON_RECORD_SUFFIXES:
        out["status"] = "NON_GATED"
        return out
    governing = ix.governing(name)
    rerun = out["rerun"] = ix.is_rerun(name)
    if key in not_governed:
        if governing:
            out["status"] = "NOT_GOVERNED"
            out["notes"].append(f"NOT GOVERNED (token collision) — {not_governed[key]}")
        else:
            out["status"] = "FAIL"
            out["problems"].append("listed as NOT_GOVERNED but matches no prereg — remove the stale entry")
        return out
    if not governing:
        if not ix.explicit_rerun(name):
            out["status"] = "OUT_OF_SCOPE"
            return out
        if key in ungoverned_reruns:
            out["status"] = "UNGOVERNED_RERUN"
            out["notes"].append(f"UNGOVERNED RE-RUN (listed) — {ungoverned_reruns[key]}")
        elif key in excepted:
            # The clause excuses the missing pre-registration only: the records' own form is still judged.
            facts = data_facts(entry, repo_root=repo_root)
            _when, _how, fallback = data_time(repo_root, ref, rel, facts)
            added = first_commit_time(repo_root, ref, rel)
            hygiene = record_form_problems(ix, entry, facts=facts, fallback=fallback, added=added, governing=set())
            if hygiene:
                out["status"] = "FAIL"
                out["problems"].extend(hygiene)
                out["notes"].append("its exceptions-file clause does not apply: a record-form failure is present")
            else:
                out["status"] = "EXCEPTED"
                out["notes"].append(f"EXCEPTED (exceptions file) — an ungoverned re-run: {excepted[key]}")
        else:
            out["status"] = "FAIL"
            out["problems"].append(
                "a re-run whose experiment has no pre-registration: land a re-run pre-registration "
                "(docs/experiments/protocols/TEMPLATE_rerun.md) naming this entry in a `**Scope:**` line before the data"
            )
        return out
    if key in ungoverned_reruns:
        out["status"] = "FAIL"
        out["problems"].append("listed as UNGOVERNED_RERUNS but a pre-registration governs it — remove the stale entry")
        return out
    facts = data_facts(entry, repo_root=repo_root)
    when, how, fallback = data_time(repo_root, ref, rel, facts)
    problems, notes = out["problems"], out["notes"]
    added = first_commit_time(repo_root, ref, rel)
    out.update(
        data_time=when,
        data_time_source="fallback" if fallback else "ts",
        first_committed=added,
        run_ids=sorted(facts.run_ids),
        allow_dirty=facts.allow_dirty,
        dirty_unallowed=facts.dirty_unallowed,
        governing=sorted(p.as_posix() for p in governing),
        declared_by=[],
    )
    if fallback:
        notes.append(f"no `ts` in any record — judged at commit granularity ({how})")
    notes.extend(
        f"verdict {v} carries no `ts`: exempt, bound by data_sha256 to rows whose records date the data"
        for v in facts.exempt
    )
    declared = False
    for prereg in sorted(governing):
        if not (repo_root / prereg).exists():
            raise LintError(f"pre-registration {prereg} is named but does not exist in the working tree")
        p_time = first_commit_time(repo_root, ref, prereg)
        if p_time is None:
            problems.append(f"pre-registration {prereg} is not on {ref}")
            continue
        if not p_time < when:
            problems.append(
                f"pre-registration {prereg} reached {ref} at {_fmt(p_time)}, not before the data ({_fmt(when)}, {how})"
            )
        hist = ix.history(prereg)
        for num, pre, scope in ix.decl[prereg].amendments:
            if scope is not None and name not in scope:
                continue
            if not pre:
                notes.append(f"amendment {num} of {prereg.name} is POST-DATA — reported, not judged")
                continue
            a_time = hist["unscoped"].get(num) if scope is None else hist["scoped"].get((num, name))
            if a_time is None:
                problems.append(f"PRE-DATA amendment {num} of {prereg} is not on {ref} in its current form")
            elif not a_time < when:
                hint = "" if scope is not None else " — if it was written for a re-run, scope it: `for \\`<entry>\\``"
                problems.append(
                    f"PRE-DATA amendment {num} of {prereg} reached {ref} at {_fmt(a_time)}, "
                    f"not before the data ({_fmt(when)}, {how}){hint}"
                )
            elif scope is not None:
                declared = True
                out["declared_by"].append(f"{prereg.as_posix()}#amendment-{num}")
        if name in ix.decl[prereg].scope:
            s_time = hist["scope"].get(name)
            if s_time is None:
                problems.append(f"{prereg} names this entry in its Scope line, but not on {ref}")
            elif not s_time < when:
                problems.append(f"{prereg}'s Scope line named this entry on {ref} at {_fmt(s_time)}, after the data")
            else:
                declared = True
                out["declared_by"].append(f"{prereg.as_posix()}#scope")
        later = commits_after(repo_root, ref, prereg, when)
        if later:
            notes.append(
                f"{prereg.name} was touched by {later} commit(s) on {ref} after the data's first ts "
                "— in-place edits without an amendment header are not judged; check them"
            )
    if rerun and not declared:
        problems.append(
            "a re-run needs its own PRE-DATA declaration before its data: an amendment scoped to it "
            "(`**Amendment N — <date>, PRE-DATA, for \\`<entry>\\`, …**`) or a re-run pre-registration's `**Scope:**` line"
        )
    hygiene = record_form_problems(ix, entry, facts=facts, fallback=fallback, added=added, governing=governing)
    excusable = bool(problems) and not hygiene  # a clause excuses a SUBSTANTIVE failure only
    if problems and hygiene and key in excepted:
        notes.append("its exceptions-file clause does not apply: a record-form failure is present")
    problems.extend(hygiene)
    if problems and key in grandfathered:
        out["status"] = "GRANDFATHERED"
        notes.append(f"GRANDFATHERED (still failing) — {grandfathered[key]}")
        notes.extend(f"    {p}" for p in problems)
        out["problems"] = []
    elif excusable and key in excepted:
        out["status"] = "EXCEPTED"
        notes.append(f"EXCEPTED (exceptions file; still failing) — {excepted[key]}")
        notes.extend(f"    {p}" for p in problems)
        out["problems"] = []
    elif problems:
        out["status"] = "FAIL"
    elif key in grandfathered:  # list hygiene: never excused by a clause
        out["status"] = "FAIL"
        out["problems"] = ["listed as GRANDFATHERED but now PASSES — remove the stale entry"]
    if key in excepted and out["status"] in ("PASS", "FAIL") and not problems:
        notes.append("its exceptions-file clause is STALE: the entry passes without it")
    return out


def _exception_keys_at_ref(repo_root: Path, ref: str) -> dict[str, set[str]] | None:
    """The exception lists as they stand on the ref (None: the ref's lint predates the M1b PR 4 freeze)."""
    import ast

    rel = "scripts/lint_prereg_precedes_data.py"
    if _git(repo_root, "cat-file", "-t", f"{ref}:{rel}", check=False).strip() != "blob":
        return {}  # the file moved or is gone on the ref: every current key counts as new (fail closed)
    text = _git(repo_root, "show", f"{ref}:{rel}")
    if "EXCEPTIONS_FROZEN" not in text:
        return None  # the ref predates the freeze (this PR's own run)
    out: dict[str, set[str]] = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Dict):
                out[target.id] = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    return out


def frozen_list_problems(
    repo_root: Path, ref: str, lists: dict[str, dict[str, str]], frozen_at: float | None
) -> list[str]:
    """The exception lists may only SHRINK against the ref, and may only name entries first committed on the ref
    before the freeze: a new exception goes through the committed exceptions file (M1b decision 1), never
    into this script in the same PR as the data it excuses."""
    if frozen_at is None:
        return []
    out: list[str] = []
    at_ref = _exception_keys_at_ref(repo_root, ref)
    for list_name, entries in lists.items():
        for key in entries:
            if at_ref is not None and key not in at_ref.get(list_name, set()):
                out.append(f"{key}: added to {list_name} after the freeze — exceptions go through the exceptions file")
                continue
            added = first_commit_time(repo_root, ref, Path(key))
            if added is None or added >= frozen_at:
                out.append(f"{key}: {list_name} may only name data first committed on {ref} before the freeze")
                continue
            # The exception covers the data as it was: any later change under the path (a new session in a
            # listed directory, rows appended to a listed file) is new data and is not excused.
            touched = [
                int(t)
                for ref_ in (ref, "HEAD")
                for t in _git(repo_root, "log", "--format=%ct", ref_, "--", key).split()
            ]
            dirty = _git(repo_root, "status", "--porcelain", "--", key).strip()
            if (touched and max(touched) >= frozen_at) or dirty:
                out.append(f"{key}: {list_name} excuses the data as it stood at the freeze; it has changed since")
    return out


JSON_FORMAT_VERSION = "1.0"
# Every status classify() can return. A consumer (the M1b evidence gate) fails closed on any other value: the
# set will grow (e.g. an EXCEPTED status once the exceptions file is read here).
STATUSES = (
    "PASS",
    "FAIL",
    "GRANDFATHERED",
    "UNGOVERNED_RERUN",
    "NOT_GOVERNED",
    "OUT_OF_SCOPE",
    "NON_GATED",
    "EXCEPTED",
)
EXCEPTIONS_FILE = "docs/experiments/evidence_exceptions.json"
PREREG_EXCEPTION_FIELDS = ("id", "kind", "path", "owner", "reason", "date")


def prereg_exception_problem(c: dict, repo_root: Path | None) -> str | None:
    """Why a `kind: "prereg"` clause is malformed (None: well-formed): a top-level data entry, pinned by EXACTLY one
    of `sha256` (a file) or `tree` (a directory's git tree id). With ``repo_root`` the pin's form must match what the
    entry IS at HEAD. The one owner of the clause shape: the evidence gate calls it, and this lint never applies a
    clause it rejects."""
    if any(not isinstance(c.get(f), str) or not c.get(f) for f in PREREG_EXCEPTION_FIELDS):
        return "lacks a required field"
    path, root = c["path"], DATA_DIR.as_posix()
    if not path.startswith(root + "/") or "/" in path[len(root) + 1 :] or ".." in path.split("/"):
        return f"path {path!r} is not a top-level data entry"
    pins = [k for k in ("sha256", "tree") if k in c]
    if len(pins) != 1 or not isinstance(c[pins[0]], str) or not c[pins[0]]:
        return "needs exactly one pin: `sha256` (a file) or `tree` (a directory)"
    if set(c) - set(PREREG_EXCEPTION_FIELDS) - {"sha256", "tree"}:
        return "carries unknown fields"
    if repo_root is not None:
        want = "blob" if pins[0] == "sha256" else "tree"
        if _git(repo_root, "cat-file", "-t", f"HEAD:{path}", check=False).strip() != want:
            return f"pins a {want} but {path} is not one at HEAD"
    return None


def active_prereg_exceptions(repo_root: Path, ref: str) -> tuple[dict[str, str], list[str]]:
    """The `kind: "prereg"` clauses of the exceptions file AS IT STANDS ON ``ref`` (main: a clause is reviewed
    before it acts) whose pin still matches the entry at HEAD — a file by its sha256, a directory by its git tree id
    — and whose working copy is clean. Returns (entry -> reason, notes about inert clauses). The evidence gate
    also validates each clause on every PR; a malformed clause never acts here (a NOTE)."""
    if _git(repo_root, "cat-file", "-t", f"{ref}:{EXCEPTIONS_FILE}", check=False).strip() != "blob":
        return {}, []
    try:
        clauses = json.loads(_git(repo_root, "show", f"{ref}:{EXCEPTIONS_FILE}"))
    except ValueError:
        return {}, [f"{EXCEPTIONS_FILE} on {ref} is not JSON: no prereg exception acts"]
    active: dict[str, str] = {}
    notes: list[str] = []
    for c in clauses if isinstance(clauses, list) else []:
        if not isinstance(c, dict) or c.get("kind") != "prereg":
            continue
        problem = prereg_exception_problem(c, None)
        if problem:
            notes.append(f"exceptions-file clause {c.get('id')!r} is malformed ({problem}): it never acts")
            continue
        path, reason = c["path"], str(c.get("reason") or "")
        kind = _git(repo_root, "cat-file", "-t", f"HEAD:{path}", check=False).strip()
        if "sha256" in c and "tree" not in c and kind == "blob":
            data = subprocess.run(
                ["git", "cat-file", "blob", f"HEAD:{path}"], cwd=repo_root, capture_output=True
            ).stdout
            pinned = hashlib.sha256(data).hexdigest() == c["sha256"]
        elif "tree" in c and "sha256" not in c and kind == "tree":
            pinned = _git(repo_root, "rev-parse", f"HEAD:{path}", check=False).strip() == c["tree"]
        else:
            pinned = False
        if not pinned:
            notes.append(f"{path}: exceptions-file clause {c.get('id')!r} does not pin the entry at HEAD (inert)")
        elif _git(repo_root, "status", "--porcelain", "--untracked-files=all", "--", path).strip():
            notes.append(f"{path}: exceptions-file clause {c.get('id')!r} is inert: the working copy differs from HEAD")
        else:
            active[path] = reason
    return active, notes


def _envelope(results: list[dict], failures: list[str]) -> dict:
    """The ``--json`` document: per-entry classifications plus the failures no single entry carries."""
    return {"_format_version": JSON_FORMAT_VERSION, "entries": results, "failures": failures}


def classify_all(repo_root: Path = REPO_ROOT, ref: str = DEFAULT_REF) -> dict:
    """The ``--json`` envelope as a value, for the evidence gate: every data entry classified with the real
    exception lists. Raises LintError when the check cannot run."""
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = lint(repo_root, ref, as_json=True)
    if code == 2:
        raise LintError("cannot classify: the prereg lint could not run (see `--json` on the command line)")
    return json.loads(buf.getvalue())


def lint(
    repo_root: Path = REPO_ROOT,
    ref: str = DEFAULT_REF,
    *,
    grandfathered: dict[str, str] | None = None,
    not_governed: dict[str, str] | None = None,
    ungoverned_reruns: dict[str, str] | None = None,
    frozen_at: float | None = None,
    as_json: bool = False,
) -> int:
    repo_root = Path(repo_root).resolve()
    use_real = grandfathered is None and not_governed is None and ungoverned_reruns is None
    grandfathered = GRANDFATHERED if grandfathered is None else grandfathered
    not_governed = NOT_GOVERNED if not_governed is None else not_governed
    ungoverned_reruns = UNGOVERNED_RERUNS if ungoverned_reruns is None else ungoverned_reruns
    if frozen_at is None and use_real:
        frozen_at = EXCEPTIONS_FROZEN
    try:
        if _git(repo_root, "rev-parse", "--is-shallow-repository").strip() == "true":
            raise LintError("shallow repository — fetch full history (git fetch --unshallow) before running this lint")
        _git(repo_root, "rev-parse", "--verify", "--quiet", ref)
    except LintError as exc:
        print(f"ERROR: cannot check prereg-precedes-data: {exc}", file=sys.stderr)
        return 2

    failures: list[str] = []
    notes: list[str] = []
    results: list[dict] = []
    checked = 0
    try:
        ix = _Index(repo_root, ref)
        notes.extend(ix.notes)
        excepted, inert = active_prereg_exceptions(repo_root, ref)
        notes.extend(inert)
        failures.extend(ix.problems)
        data_root = repo_root / DATA_DIR
        names = {e.name for e in data_root.iterdir()} if data_root.exists() else set()
        for prereg, d in sorted(ix.decl.items()):
            named = set(d.scope) | {e for _n, _p, sc in d.amendments if sc for e in sc}
            for e in sorted(named):
                if e not in names:
                    notes.append(f"{prereg.name} declares `{e}`, which is not in {DATA_DIR} (yet)")
                elif not owns(prereg, e):
                    failures.append(f"{prereg}: declares `{e}`, which is not its experiment's data (token mismatch)")
        for entry in sorted(data_root.iterdir()) if data_root.exists() else []:
            r = classify(
                ix,
                entry,
                grandfathered=grandfathered,
                not_governed=not_governed,
                ungoverned_reruns=ungoverned_reruns,
                excepted=excepted,
            )
            results.append(r)
            if r["status"] not in ("NON_GATED", "OUT_OF_SCOPE", "NOT_GOVERNED", "UNGOVERNED_RERUN"):
                checked += 1
            notes.extend(f"{r['entry']}: {n}" for n in r["notes"])
            if r["status"] == "FAIL":
                failures.append(f"{r['entry']}:")
                failures.extend(f"    {p}" for p in r["problems"])
        for list_name, entries in (
            ("GRANDFATHERED", grandfathered),
            ("NOT_GOVERNED", not_governed),
            ("UNGOVERNED_RERUNS", ungoverned_reruns),
        ):
            for key in entries:
                if not (repo_root / key).exists():
                    failures.append(f"{key}: {list_name} entry names a file that no longer exists — remove it")
        failures.extend(
            frozen_list_problems(
                repo_root,
                ref,
                {"GRANDFATHERED": grandfathered, "NOT_GOVERNED": not_governed, "UNGOVERNED_RERUNS": ungoverned_reruns},
                frozen_at,
            )
        )
        if checked == 0:
            raise LintError(
                "zero governed data entries — the prereg map or the data glob is broken; refusing to pass vacuously"
            )
    except LintError as exc:
        print(f"ERROR: cannot check prereg-precedes-data: {exc}", file=sys.stderr)
        return 2

    if as_json:
        print(json.dumps(_envelope(results, failures), indent=2))
        return 1 if failures else 0
    for n in notes:
        print(f"NOTE: {n}")
    if failures:
        print("prereg-precedes-data lint FAILED:", file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        print(
            "\nA gated record's pre-registration (and each PRE-DATA amendment) must be ON main before the "
            "first record's ts, a re-run needs its own scoped PRE-DATA declaration, and the record must come from a "
            "clean tree or say allow_dirty — merge the prereg as its own PR first, then run "
            "(docs/agents/simulation-experiments.md §3; docs/lessons/experiment-prereg-precedes-data.md).",
            file=sys.stderr,
        )
        return 1
    print(
        f"prereg-precedes-data lint: clean — {checked} governed data entr{'y' if checked == 1 else 'ies'} "
        f"checked against {ref} (first-parent), {len(grandfathered)} grandfathered, {len(ungoverned_reruns)} "
        f"ungoverned re-runs and {len(not_governed)} not governed, by explicit frozen lists"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", default=DEFAULT_REF, help="the ref that counts as 'on main' (default: origin/main)")
    ap.add_argument("--json", action="store_true", help="print each data entry's classification as JSON")
    args = ap.parse_args(argv)
    return lint(REPO_ROOT, args.ref, as_json=args.json)


if __name__ == "__main__":
    sys.exit(main())
