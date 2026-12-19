"""One digest over a Maxim data home's stores (#1944 PR B: the run-evidence stamps).

A sim stamps this digest at its start (``boot_stores_sha256``) and at its sealed end (``end_stores_sha256``). B4's arm
C home is a copy of its C_prior home, so C's boot digest must equal C_prior's end digest; anything C_prior did not
produce makes them differ and the fence refuses the row (docs/plans/run_evidence_stamps_approach.md).

The exclusion list is a DENYLIST: everything under the root is digested except the entries named in
:data:`STORES_DIGEST_EXCLUDES`, so a store a later change adds is counted by default. Each exclusion names a path
whose bytes the two digests cannot bind, with the reason:

- ``models``: the harness links it to the GGUF cache (model weights, not prompt text).
- ``harness_logs``: the harness writes its children's logs there before and throughout the run.
- ``sim_reports/*/report.json``: a report cannot digest itself, and the roundup rewrites it. It IS read into a prompt:
  ``--resume-sim`` renders the prior report's summary into the resumed run's prompt. So the digest leaves it unbound,
  and the resume chain binds it by an outside hash (``inherited_from.report_sha256``: the SHA-256 of the exact bytes
  ``sim_types.read_resume_report_at`` parsed, #1944 PR B5).
- ``util/cost_state.json``: the cost ledger, written by an ``atexit`` hook after the end digest; never read into a
  prompt.
- ``run/llm_server``: spawn records, removed by an ``atexit`` hook after the end digest. Spawn records live under the
  passwd home whatever ``MAXIM_DATA_HOME`` says (``utils/paths.py::llm_spawn_record_dir``), so in a per-run data home
  this entry matches nothing.
- ``last_runs.json``: the CLI's saved invocations (``utils/last_run.py``), argv plus a timestamp, written from the
  launch's own argv before the boot digest (the B4 dry boot, #1944 PR B5). Read only by ``maxim --last`` (an argv
  replay), never into a prompt. A resumed copy carries the prior's argv and the resumed run appends its own, so it
  could never match across a resume. No AUT file tool reaches it: their containment (``tools/base.py::contained_path``)
  is the sandbox and the run's ``sim_sandbox/<run>`` directory, or without a sandbox the cwd, never the data home's
  root. The code-execution tools (``bash``, ``execute_file``, ``run_tests``) reach any path, and with it every store
  here; that is the tool channel, not this file. ``_b4_fence`` (B4 prereq 4, #2009) is a verdict gate, not a
  runtime block: it fails any B4 row, and refuses any pin, that admits a class in any of the four registries (aut,
  sub_aut, reflex, narrator) when that class is on the analysed sink list (``tests/fixtures/sink_reaching_tools.json``,
  which includes those three) or on its fixed, hand-listed set of readers that bypass ``contained_path``
  (``UNCONTAINED_READERS``, not proven complete). A row tool that records ``Effect.ALL`` fails unless its
  (class, registry) pair is on the reviewed list. No B4 row can pass the fence before #2009 lands.
- ``util/active_llm_model.solo.txt``: which model a solo node loads, written from ``--language-model`` before the boot
  digest. The run READS it (its model choice), so it is bound elsewhere: by the launch spec's pinned
  ``--language-model`` argv slot, and by the served model's identity (server identity, #1632). The solo suffix only:
  B4 pins ``MAXIM_ROLE=solo``, so another role's file stays counted and fails the row. An AUT file tool never writes
  it (``tools/base.py::_CONTROL_PLANE_DATA_FILES``).

The exclusions are for the DIGEST, not for a copy: a harness that copies a home for a resume copies everything
(the prior ``report.json`` is what ``--resume-sim`` reads), and the two digests match because both skip the same
paths over identical bytes.

What is digested: each regular file's relative path and the SHA-256 of its bytes, and each symlink's relative path
and target text (never followed). Directories add nothing, so an empty directory an accessor creates does not change
the digest. Modes and times are never read, so a ``copytree`` preserves the digest. Any other kind of entry (a
socket, a FIFO) is digested by path and kind.

A symlink that resolves OUTSIDE the root raises :class:`OSError`. Its target text survives a copy unchanged, so a
copied home would still read bytes in the original home (or anywhere else) that no digest binds; refusing it keeps
"anything the prior run did not produce refuses the row" true. A link inside the root is bound by its text, and what
it points at is digested in its own right. The excluded ``models`` link is never examined.

Stdlib only, and no ``maxim`` imports: scripts load this file by its path (``scripts/_store_digest.py``), so a harness
never imports the ``maxim`` package it is measuring. Regression guard: ``tests/unit/test_store_digest.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
from fnmatch import fnmatchcase
from pathlib import Path

# Relative POSIX patterns, matched component by component (``*`` never crosses a ``/``), so each names an exact
# depth. A matching entry is skipped whole and never descended into or followed.
STORES_DIGEST_EXCLUDES: tuple[str, ...] = (
    "models",
    "harness_logs",
    "sim_reports/*/report.json",
    "util/cost_state.json",
    "run/llm_server",
    "last_runs.json",
    "util/active_llm_model.solo.txt",
)

_EXCLUDE_PARTS = tuple(tuple(p.split("/")) for p in STORES_DIGEST_EXCLUDES)

KIND_FILE = "file"
KIND_SYMLINK = "symlink"
KIND_OTHER = "other"


def excluded(rel: str) -> bool:
    """Whether the relative POSIX path ``rel`` is one :data:`STORES_DIGEST_EXCLUDES` names."""
    parts = tuple(rel.split("/"))
    return any(
        len(parts) == len(pat) and all(fnmatchcase(a, b) for a, b in zip(parts, pat, strict=True))
        for pat in _EXCLUDE_PARTS
    )


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stores_entries(root: str | os.PathLike[str]) -> list[tuple[str, str, str]]:
    """Every digested entry under ``root`` as ``(kind, relative path, value)``, sorted by path: a file's value is the
    SHA-256 of its bytes, a symlink's its target text, any other entry's the empty string. A missing ``root`` has no
    entries. Raises :class:`OSError` when an entry cannot be read: an unreadable store is never digested as absent."""
    base = os.fspath(root)
    out: list[tuple[str, str, str]] = []
    if not os.path.lexists(base):
        return out
    real_root = os.path.realpath(base)
    # Iterative, so a pathologically deep tree raises OSError (a path too long), never RecursionError.
    pending: list[tuple[str, str]] = [(base, "")]
    while pending:
        directory, rel_dir = pending.pop()
        with os.scandir(directory) as it:
            for entry in it:
                rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                if excluded(rel):
                    continue
                if entry.is_symlink():
                    resolved = os.path.realpath(entry.path)
                    if os.path.commonpath([real_root, resolved]) != real_root:
                        raise OSError(f"store symlink {rel!r} resolves outside the data home: {resolved}")
                    out.append((KIND_SYMLINK, rel, os.readlink(entry.path)))
                elif entry.is_dir(follow_symlinks=False):
                    pending.append((entry.path, rel))
                elif entry.is_file(follow_symlinks=False):
                    out.append((KIND_FILE, rel, _file_sha256(entry.path)))
                else:
                    out.append((KIND_OTHER, rel, ""))
    out.sort(key=lambda e: e[1])
    return out


def digest_entries(entries: list[tuple[str, str, str]]) -> str:
    """The SHA-256 over ``entries`` (as :func:`stores_entries` returns them), one JSON line each."""
    h = hashlib.sha256()
    for entry in entries:
        h.update(json.dumps(list(entry), ensure_ascii=True).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def stores_digest(root: str | os.PathLike[str]) -> str:
    """The digest of ``root``'s stores (:func:`stores_entries` → :func:`digest_entries`). Raises :class:`OSError` when
    an entry cannot be read."""
    return digest_entries(stores_entries(Path(root)))


__all__ = [
    "KIND_FILE",
    "KIND_OTHER",
    "KIND_SYMLINK",
    "STORES_DIGEST_EXCLUDES",
    "digest_entries",
    "excluded",
    "stores_digest",
    "stores_entries",
]
