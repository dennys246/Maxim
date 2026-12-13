"""The run-evidence stamp, ``report.provenance["run_evidence"]`` (#1944 PR B).

B4 needs proof, from each run's ``report.json`` alone, that the run was a clean sim and that no outside text reached a
prompt the run sent. This module holds the per-run record that proof is read from, and the exact shape of the stamp
(docs/plans/run_evidence_stamps_approach.md §Final stamp names). Its consumer is the gates line's B4 fence, which
refuses any key it does not know, so the key sets below are the contract: a rename or an added key goes to the gates
line before merge, and ``tests/unit/test_run_evidence.py`` pins all three sets.

Fail-closed by construction: every value starts as ``None`` and a value is set only from what the run can prove.
A key this build does not yet compute stays ``None``, which every fence check refuses. So the stamp can ship ahead of
the code that fills it, and each later fill only ever turns a refusal into a proven value.

What this module computes today: ``boot_stores_sha256``, the digest of the data home's stores
(``maxim.utils.store_digest``), taken at the start of ``start_simulation_mode``, before the run builds its models.
What the process wrote to the data home before that point (the CLI's sandbox, a persistent agent's home) is inside
it; the dry boot that lists exactly what exists there is owed by the slice that stamps the end digest. The digest is
taken only for a run a harness spawned (``MAXIM_HARNESS_RUN_ID`` set): it walks and hashes the whole data home, its
only reader is a harness's fence, and a harness gives each trial its own fresh home. Any other run stamps ``None``,
which fails closed. A digest that cannot be read is ``None`` too.

Lifecycle: ``report.py::capture_start_provenance`` calls :func:`begin` and keeps only the returned integer token in
the start provenance, so that dict stays plain JSON; ``report.py::run_provenance`` stamps the record when the report
is built, and ``sim_teardown`` re-stamps it before every later save of the same report (``refresh_report_stamp``);
``sim_teardown.end_run`` calls :func:`release` after the last save, and a run that never builds a report releases it
through ``report.release_start_provenance``. A token with no record (released, or never begun) stamps
:func:`empty_stamp`, so a lost record fails closed.

Why a token registry and not a field on the run's tail object: the record must exist before
``start_simulation_mode`` builds anything (the boot digest is first), and that function is pinned over the
function-length limit, so carrying a new object through it costs an extraction; #1944's resume slice does that
extraction (``_build_run_sources``) and can move the record onto the tail then.
"""

from __future__ import annotations

import itertools
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

# The exact key sets. The B4 fence refuses unknown keys, so these are restated nowhere else in src/; the evidence
# gate (scripts/_evidence_records.py) restates them, and a parity test pins the two.
RUN_EVIDENCE_KEYS: tuple[str, ...] = (
    "sealed",
    "clean_sim",
    "loops",
    "sent_calls",
    "bound_sends",
    "derived_calls",
    "unverified_requests",
    "aut_state_origin",
    "inherited_from",
    "tag_coverage",
    "operator_injections",
    "external_tool_results",
    "channels",
    "diagnostics",
    "boot_stores_sha256",
    "stores_sha256",
    "end_stores_sha256",
)
CHANNEL_KEYS: tuple[str, ...] = (
    "stdin",
    "argv",
    "registered_tools",
    "prompt_handler",
    "entry",
    "comms",
    "tools",
    "prefetch",
    "components",
    "config",
    "prompts_dir",
    "llm_endpoints",
    "cloud_allowed",
)
# ``inherited_from`` is None unless ``aut_state_origin == "resumed"``; then it holds exactly these keys.
INHERITED_FROM_KEYS: tuple[str, ...] = ("harness_run_id", "session_id", "state_dir", "run_evidence", "report_sha256")


def empty_stamp() -> dict[str, Any]:
    """The stamp with nothing proved: every key present, every value ``None``, except ``channels`` (every channel
    ``None``) and ``diagnostics`` (empty)."""
    stamp: dict[str, Any] = dict.fromkeys(RUN_EVIDENCE_KEYS)
    stamp["channels"] = dict.fromkeys(CHANNEL_KEYS)
    stamp["diagnostics"] = {}
    return stamp


class RunEvidence:
    """One run's evidence record. Thread-safe: a plain ``Lock`` guards every field, no method calls another while
    holding it, and :meth:`stamp` returns a fresh copy."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._boot_stores_sha256: str | None = None

    def capture_boot(self) -> None:
        """Digest the data home's stores now, at the run's start. A digest that cannot be taken stays ``None``
        (any ``OSError``: an unreadable entry, a symlink out of the home, a path too deep)."""
        from maxim.utils.paths import data_home
        from maxim.utils.store_digest import stores_digest

        try:
            digest: str | None = stores_digest(data_home())
        except OSError as e:
            logger.warning("run evidence: boot stores digest not taken (%s: %s)", type(e).__name__, e)
            digest = None
        with self._lock:
            self._boot_stores_sha256 = digest

    def stamp(self) -> dict[str, Any]:
        """The ``run_evidence`` dict for a report build: :func:`empty_stamp` plus what this record has proved."""
        stamp = empty_stamp()
        with self._lock:
            stamp["boot_stores_sha256"] = self._boot_stores_sha256
        return stamp


_LOCK = threading.Lock()
_TOKENS = itertools.count(1)
_RECORDS: dict[int, RunEvidence] = {}


def begin(*, harness_run: bool) -> int:
    """Start a run's record and return its token. ``harness_run``: a harness spawned this run, so its boot digest is
    taken now; otherwise it stays ``None``."""
    record = RunEvidence()
    if harness_run:
        record.capture_boot()
    with _LOCK:
        token = next(_TOKENS)
        _RECORDS[token] = record
    return token


def lookup(token: Any) -> RunEvidence | None:
    """The record ``token`` names, or None (released, never begun, or not a token)."""
    if type(token) is not int:
        return None
    with _LOCK:
        return _RECORDS.get(token)


def stamp_for(token: Any) -> dict[str, Any]:
    """The stamp for ``token``'s record, or :func:`empty_stamp` when there is none."""
    record = lookup(token)
    return record.stamp() if record is not None else empty_stamp()


def release(token: Any) -> None:
    """Drop ``token``'s record (the run's last save is done). Unknown tokens are ignored."""
    if type(token) is not int:
        return
    with _LOCK:
        _RECORDS.pop(token, None)
