"""The serving, scenario and session half of a sim report's provenance (baseline floors B0).

``report.py::capture_start_provenance`` calls :func:`capture_serving_start` at sim entry and stamps only the
returned integer token (the stamp stays plain JSON); the capture itself is held here. ``report.py::run_provenance``
folds :func:`serving_provenance` into the report at the end. Design and the reason for every rule:
docs/plans/baseline_floors_b0.md.

What it establishes: which models and serving answered the sim's LLM calls (per router serial, over the sim's
window, with a completeness check), the scenario files its loaders read, the global seed, and the session
index. Since B0b (``provenance_schema`` 3, docs/plans/baseline_floors_b0b_approach.md) it also stamps whether the
record establishes the agent under test's model (``aut_model_attribution``, decision I7 of #1227): ``established``
only when every refusal in :class:`AttributionRefusal` is absent, else ``not_established`` with every refusal found
(``aut_model_attribution_reasons``). The verdict (:func:`aut_attribution`) is pure over the persisted record, and the
evidence gate recomputes it with its own code (``scripts/_evidence_records.py::judge_b0b_attribution``).

Overlap: sims register per thread. Sims on one thread run one after another, so a new sim drops its thread's
earlier registration (one that died before its report); registrations whose thread has ended are dropped too.
A sim whose window overlapped a live sim on another thread is stamped ``concurrent_sims`` and refused. This
covers one process only: two sim PROCESSES sharing a server each stamp ``False``. A sub-sim run synchronously
on its parent's thread replaces the parent's registration, so neither is marked; both windows then hold the
sub-sim's calls, which were made inside both. A sim that dies on a thread that lives on (a console's main
thread) stays registered until that thread starts another sim, so sims on other threads meanwhile read
concurrent (fail-closed).

The owned server's model file is hashed from its spawn (``runtime/llm_server.py::set_active_spawner``) once
this process has started a sim; a server spawned before the process's first sim is hashed from that sim's
start, so a file swapped before then is not seen, and its entries stamp ``local_file_late`` (B0-valid; the
attribution refuses it as ``aut_identity_late``). A peer entry joins the owned server's identity only when its root
matches AND its served id is the spawner's model file (``llm_server._served_model_matches`` returning ``True``, the
profile-alias branch excluded); otherwise it stays ``server_reported`` and the window is stamped incomplete (a
``sampling_problems`` line naming the unverified join), so the record is not B0-valid either. A digest counts as
started at spawn only when its stat equals the spawner's pre-launch stat (``LocalServerSpawner.prelaunch_stat``). The in-process llama backend's file is hashed
from its LOAD (``call_accounting.record_load_digest``), never at report time; two loads of one path that disagree,
or none recorded, stamp ``local_file_unhashed``. The digest is collected here with a bounded wait; an unfinished or
failed hash, or a file that changed, stamps ``local_file_unhashed``, which the evidence gate refuses.

The serving probes and the idle waits run on the WORKERS' routers; the AUT's and the narrator's serials are read from
the routers themselves (``aut_router`` / ``llm_router``), and an AUT worker whose router is not ``aut_router`` refuses
the attribution (``aut_worker_router_mismatch``), so on any run that can claim, the two are the same object.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import secrets
import threading
from collections.abc import Iterable
from enum import Enum
from pathlib import Path
from typing import Any

from maxim.models.language import call_accounting
from maxim.utils import scenario_inputs
from maxim.utils.net import redact_urls, url_origin
from maxim.utils.file_digest import file_stat
from maxim.utils.deadline import Deadline
from maxim.utils.seeding import stable_hash_64_signed

logger = logging.getLogger(__name__)

# How long report time waits for a model-file hash, and for a role router's in-flight call to finish.
HASH_JOIN_TIMEOUT_S = 300.0
ROUTER_IDLE_TIMEOUT_S = 30.0
# A role router's serving probes make two HTTP calls per peer backend, each capped at 4 s in total: under a report
# deadline (a stopped sim, #1438 PR 1c) they start only with this much time left.
PROBE_NEEDS_S = 4.0


def _wait_s(deadline: Deadline | None, default_s: float) -> float:
    """How long a report-time wait may block: its own default, capped by the report's deadline when it has one."""
    return default_s if deadline is None else deadline.cap(default_s)


_LOCK = threading.Lock()
_TOKENS = itertools.count(1)
_STARTS: dict[int, dict[str, Any]] = {}  # token -> the private start capture
_ACTIVE: dict[int, dict[str, Any]] = {}  # token -> {"thread": Thread, "overlapped": bool}


def _register_sim() -> int:
    me = threading.current_thread()
    with _LOCK:
        for token, reg in list(_ACTIVE.items()):
            if reg["thread"] is me or not reg["thread"].is_alive():
                del _ACTIVE[token]
                _STARTS.pop(token, None)
        token = next(_TOKENS)
        overlapped = bool(_ACTIVE)
        for reg in _ACTIVE.values():
            reg["overlapped"] = True
        _ACTIVE[token] = {"thread": me, "overlapped": overlapped}
        return token


def _release_sim(token: int) -> tuple[dict[str, Any] | None, bool]:
    """The start capture and whether the sim overlapped another (an unknown token reads as overlapped)."""
    with _LOCK:
        reg = _ACTIVE.pop(token, None)
        return _STARTS.pop(token, None), (reg is None or reg["overlapped"])


def release_serving_start(token: Any) -> None:
    """Drop a start capture whose sim never ran (it refused to start, #1438 PR 1c), so a later sim is not stamped
    ``concurrent_sims`` against it. An unknown or non-int token is a no-op."""
    if type(token) is int:
        _release_sim(token)


def capture_serving_start(*, scenario_objects: Iterable[Any] = ()) -> int:
    """Take the start capture and return its token. ``scenario_objects`` are what the sim was handed already
    loaded: an object with ``source_inputs`` (a DM campaign) has those files re-recorded into this sim's
    window; plain data (``pre_campaign_turns``, a list or dict) has its content hashed into the sim's
    ``scenario_sha256``, since its file was read before the sim or never recorded."""
    from maxim.runtime import llm_server

    token = _register_sim()
    call_accounting.prune_dead_load_digests()  # between sims only: a backend collected mid-window keeps its digest
    mark = scenario_inputs.mark()
    content = []
    for obj in scenario_objects:
        if isinstance(obj, (list, dict)):
            content.append(obj)
        elif obj is not None:
            scenario_inputs.renote(getattr(obj, "source_inputs", None) or ())
    llm_server.request_spawn_digests()  # this process runs sims: hash owned models from their spawn
    capture = {
        "calls": call_accounting.snapshot(),
        "scenario_mark": mark,
        "scenario_content_sha256": _content_sha256(content) if content else None,
        "spawner": llm_server.active_spawner(),
    }
    with _LOCK:
        _STARTS[token] = capture
    return token


_LOOPBACK = ("localhost", "[::1]", "0.0.0.0")


def _content_sha256(content: list[Any]) -> str:
    """The SHA-256 of scenario data handed over as turns. Key order is normalised when the keys allow it; data
    whose keys cannot be sorted (mixed types) is hashed in its given order rather than failing the sim's start."""
    try:
        text = json.dumps(content, sort_keys=True, default=str)
    except TypeError:
        text = json.dumps(content, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _root(url: str) -> str:
    """A base URL without its trailing ``/v1``, with loopback host names written one way (no DNS), so a
    provider configured as ``localhost`` matches the spawner's ``127.0.0.1``."""
    base = (url or "").rstrip("/")
    base = base[: -len("/v1")] if base.endswith("/v1") else base
    for name in _LOOPBACK:
        for sep in (":", "/"):
            base = base.replace(f"://{name}{sep}", f"://127.0.0.1{sep}")
        if base.endswith(f"://{name}"):
            base = base[: -len(name)] + "127.0.0.1"
    return base


def _owned_identity(start_spawner: Any | None, deadline: Deadline | None = None) -> tuple[dict[str, Any] | None, bool]:
    """The owned server's identity fields, and whether the model changed during the run. A server spawned
    inside the window (none at the start) is a fresh spawn, not a change. A digest that started after the server
    was already serving (``llm_server.active_spawner_digest_info``'s flag False) stamps ``local_file_late``."""
    from maxim.runtime import llm_server

    now = llm_server.active_spawner()
    changed = start_spawner is not None and now is not start_spawner
    if now is None:
        return None, changed
    info = llm_server.active_spawner_digest_info()
    digest, at_spawn = info if info is not None else (None, False)
    sha = digest.result(_wait_s(deadline, HASH_JOIN_TIMEOUT_S)) if digest is not None else None
    if digest is not None and file_stat(digest.path) != digest.stat:
        changed = True
    if sha is None:
        logger.warning(
            "serving provenance: owned model %s not hashed (%s)",
            getattr(now, "model_path", None),
            digest and digest.error,
        )
    return {
        "root": _root(now.base_url),
        "model_path": getattr(now, "model_path", None),
        "identity": sha,
        "identity_source": ("local_file" if at_spawn else "local_file_late") if sha else "local_file_unhashed",
        "kv_quant": now.kv_cache_type,
        "chat_format": now.chat_format.name,
        "chat_format_source": now.chat_format.source,
    }, changed


def _owned_join(entry: dict[str, Any], owned: dict[str, Any] | None) -> str | None:
    """Whether a peer entry is the owned server's (B0b (ii)): ``"join"`` when its root matches AND its served id is
    the spawner's model file (``_served_model_matches`` must return ``True``; ``None``, unknown, does not join; called
    with no profile so its alias branch cannot match); ``"unverified"`` when the root matches but the served id does
    not prove the file; ``None`` for any other server."""
    from maxim.runtime.llm_server import _served_model_matches

    if owned is None or _root(entry["endpoint"]) != owned["root"]:
        return None
    if _served_model_matches(entry["served_id"] or None, owned["model_path"], None) is True:
        return "join"
    return "unverified"


def _llama_identity(endpoint: str, deadline: Deadline | None) -> dict[str, Any]:
    """The in-process llama file's identity from its LOAD digests (B0b (i)): one agreed SHA-256 across every backend
    instance that loaded ``endpoint``, else ``local_file_unhashed`` (none recorded, unfinished, changed since load,
    or two loads that disagree)."""
    digests = call_accounting.load_digests(endpoint) if endpoint else []
    shas = {d.result(_wait_s(deadline, HASH_JOIN_TIMEOUT_S)) for d in digests}
    sha = next(iter(shas)) if len(shas) == 1 else None
    if sha is None:
        logger.warning(
            "serving provenance: llama model %s not hashed at load (%d load digests)", endpoint, len(digests)
        )
    return {"identity": sha, "identity_source": "local_file" if sha else "local_file_unhashed", "kv_quant": None}


# What the owned server's own launch proves about an entry it served. For every other entry the chat format stays as the
# router recorded it: the format of a prompt Maxim wrote, else unknown, since another program applied it (#2096).
_OWNED_FIELDS = ("identity", "identity_source", "kv_quant", "chat_format", "chat_format_source")


def _join_identity(
    entry: dict[str, Any],
    owned: dict[str, Any] | None,
    llama_cache: dict[str, Any],
    deadline: Deadline | None = None,
) -> str | None:
    """Fill ``entry``'s identity fields. Returns a problem string when an entry at the owned server's root does not
    prove it served the spawner's file (B0b (ii)): the entry stays ``server_reported`` and the window counts as
    incomplete, so the record loses B0 validity too, never a silent fall back to the alias."""
    kind = entry["backend_kind"]
    join = _owned_join(entry, owned) if kind == "peer" else None
    if join == "join" and owned is not None:  # a join implies an owned server; the check narrows the type
        entry.update({k: owned[k] for k in _OWNED_FIELDS})
        return None
    if join == "unverified" and owned is not None:
        entry.update({"identity": entry["served_id"] or None, "identity_source": "server_reported", "kv_quant": None})
        return (
            f"an entry at the owned server {owned['root']} serves {entry['served_id']!r}, not the spawner's file "
            f"{owned['model_path']!r}: its identity join is unverified"
        )
    elif kind == "llama":
        if entry["endpoint"] not in llama_cache:
            llama_cache[entry["endpoint"]] = _llama_identity(entry["endpoint"], deadline)
        entry.update(llama_cache[entry["endpoint"]])
    elif kind == "peer":
        entry.update({"identity": entry["served_id"] or None, "identity_source": "server_reported", "kv_quant": None})
    else:
        entry.update({"identity": entry["model"] or None, "identity_source": "provider_name", "kv_quant": None})
    return None


def _session_index(resume: dict[str, Any] | None, *, adopted: bool) -> int | None:
    """0 for a fresh run on a fresh agent (the sim AUT's stores live in a new temp dir); the prior report's
    index + 1 when a resume loaded; ``None`` whenever prior state could exist and its index is unknown."""
    if adopted:
        return None
    if resume is None:
        return 0
    if not resume.get("resume_loaded") or not resume.get("state_dir"):
        return None
    try:
        prior = json.loads((Path(resume["state_dir"]) / "report.json").read_text())
    except (OSError, ValueError) as e:
        logger.warning("serving provenance: prior report unreadable (%s)", e)
        return None
    index = (prior.get("provenance") or {}).get("session_index") if isinstance(prior, dict) else None
    return index + 1 if type(index) is int else None


# ── B0b: whether the record establishes the AUT's model (docs/plans/baseline_floors_b0b_approach.md §4) ────────────

# The evidence gate's citable finish reasons (``scripts/_evidence_records.py::FINISH_OK`` / ``FINISH_OK_PREFIX``),
# restated because ``scripts/`` is not importable from ``src/`` (owner decision AT5): a parity test pins the two.
FINISH_OK = frozenset({"completed", "max_turns", "complete", "all_encounters_complete"})
FINISH_OK_PREFIX = "campaign_end:"


def finish_ok(reason: Any) -> bool:
    """Whether a run that ended with ``reason`` can be cited (the gate's own rule; a typed abort cannot, D22)."""
    return isinstance(reason, str) and (reason in FINISH_OK or reason.startswith(FINISH_OK_PREFIX))


class AttributionRefusal(str, Enum):
    """Why a record does not establish the AUT's model: a closed set (approach note §4). The record lists every one
    found, in this order; the list is empty exactly when ``aut_model_attribution`` is ``established``."""

    SERVING_NOT_CAPTURED = "serving_not_captured"
    WINDOW_INCOMPLETE = "window_incomplete"
    CONCURRENT_SIMS = "concurrent_sims"
    MODEL_CHANGED = "model_changed"
    NOT_CITABLE_FINISH = "not_citable_finish"  # AT5
    NO_AUT_ROUTER = "no_aut_router"
    SHARED_ROUTER = "shared_router"
    AUT_WORKER_ROUTER_MISMATCH = "aut_worker_router_mismatch"  # writer-only: the record cannot show it
    NO_AUT_AGENT_ID = "no_aut_agent_id"
    COLLIDING_AUT_AGENT_ID = "colliding_aut_agent_id"
    UNATTRIBUTED_CALL = "unattributed_call"  # I7 clause 1
    NON_AUT_ROLE_ON_AUT_ROUTER = "non_aut_role_on_aut_router"  # clause 2
    AUT_ROLE_OFF_AUT_ROUTER = "aut_role_off_aut_router"  # clause 3
    AUT_AGENT_ID_NON_AUT_ROLE = "aut_agent_id_non_aut_role"  # clause 4
    CAPPED_AGENT_IDS = "capped_agent_ids"  # clause 6
    IDENTITY_COUNTS_UNBALANCED = "identity_counts_unbalanced"
    NO_COMPLETED_AUT_DISPATCH = "no_completed_aut_dispatch"  # clause 5
    MULTIPLE_AUT_IDENTITIES = "multiple_aut_identities"  # AT2
    AUT_IDENTITY_ATTESTED = "aut_identity_attested"  # AT1
    AUT_IDENTITY_LATE = "aut_identity_late"  # AT1, R2-DSF2
    PRIOR_STATE = "prior_state"  # AT6


ESTABLISHED = "established"
NOT_ESTABLISHED = "not_established"
# AUT ids that collide with a code-constant id (the reserved ones and the cap's bucket) refuse the claim; so does one
# that looks like a hashed id (AT4), which a hashed NPC id could otherwise equal.
COLLIDING_AUT_AGENT_IDS = frozenset({*call_accounting.CODE_RESERVED_AGENT_IDS, call_accounting.OTHER_AGENT_ID})
HASHED_ID_PREFIX = "#"
_COUNT_KEYS = ("started", *call_accounting.OUTCOMES)


def _persisted_identities(
    identities: dict[tuple[str, str], dict[str, int]], *, aut_agent_id: Any, nonce: str
) -> list[dict[str, Any]]:
    """A serial's window identities as persisted (AT4 (a)): the AUT's id and the code-constant ids verbatim, every
    other id as ``#`` + ``stable_hash_64_signed`` of the per-record nonce and the id (equality holds within one record,
    and the same NPC cannot be linked across records). Sorted by (role, agent_id)."""
    verbatim = set(COLLIDING_AUT_AGENT_IDS)
    if isinstance(aut_agent_id, str) and aut_agent_id:
        verbatim.add(aut_agent_id)
    rows = []
    for (role, agent_id), counts in identities.items():
        shown = (
            agent_id
            if agent_id in verbatim
            else f"{HASHED_ID_PREFIX}{stable_hash_64_signed(nonce + chr(0) + agent_id)}"
        )
        rows.append({"role": role, "agent_id": shown, "counts": {k: counts.get(k, 0) for k in _COUNT_KEYS}})
    return sorted(rows, key=lambda r: (r["role"], r["agent_id"]))


def _balanced(router: dict[str, Any]) -> bool:
    """A persisted serial's identities sum, per count, to its router counts (a hole would hide a call)."""
    ids, counts = router.get("identities"), router.get("counts")
    if not isinstance(ids, list) or not isinstance(counts, dict):
        return False
    try:
        return all(sum(i["counts"][k] for i in ids) == counts.get(k) for k in _COUNT_KEYS)
    except (KeyError, TypeError):
        return False


# One value of each across the AUT's entries, or the record holds more than one model (AT2), or one model prompted in
# more than one chat format (#2096).
_ONE_MODEL_FIELDS = ("identity", "identity_source", "model", "served_id", "chat_format", "chat_format_source")


def _call_refusals(calls: dict[str, Any], aut_serial: Any, aut_id: Any) -> set[AttributionRefusal]:
    """I7's clauses 1 to 6 over the persisted ``llm_calls``, the identity-sum balance, and AT1 / AT2 on the AUT's
    serial."""
    R = AttributionRefusal
    out: set[AttributionRefusal] = set()
    completed = False
    aut_id = aut_id if isinstance(aut_id, str) and aut_id else None
    for serial, router in calls.items():
        if not _balanced(router):
            out.add(R.IDENTITY_COUNTS_UNBALANCED)
        on_aut = type(aut_serial) is int and serial == str(aut_serial)
        for ident in router.get("identities") if isinstance(router.get("identities"), list) else []:
            role, agent_id, counts = ident.get("role"), ident.get("agent_id"), ident.get("counts") or {}
            if role == "unattributed":
                out.add(R.UNATTRIBUTED_CALL)
            if agent_id == call_accounting.OTHER_AGENT_ID:
                out.add(R.CAPPED_AGENT_IDS)
            if on_aut and role != "aut":
                out.add(R.NON_AUT_ROLE_ON_AUT_ROUTER)
            if not on_aut and role == "aut":
                out.add(R.AUT_ROLE_OFF_AUT_ROUTER)
            if aut_id is not None and agent_id == aut_id and role != "aut":
                out.add(R.AUT_AGENT_ID_NON_AUT_ROLE)
            if (
                on_aut
                and role == "aut"
                and aut_id is not None
                and agent_id == aut_id
                and (counts.get("success") or 0) > 0
            ):
                completed = True
        if on_aut:
            entries = router.get("entries") if isinstance(router.get("entries"), list) else []
            sources = {e.get("identity_source") for e in entries}
            # Deliberately one reason for every non-hashed source, ``local_file_unhashed`` included (AT1's "any other
            # identity"): B0 refuses an unhashed record on its own anyway.
            if sources - {"local_file", "local_file_late"}:
                out.add(R.AUT_IDENTITY_ATTESTED)
            if "local_file_late" in sources:
                out.add(R.AUT_IDENTITY_LATE)
            if len({tuple(e.get(k) for k in _ONE_MODEL_FIELDS) for e in entries}) > 1:
                out.add(R.MULTIPLE_AUT_IDENTITIES)
    if not completed:
        out.add(R.NO_COMPLETED_AUT_DISPATCH)
    return out


def aut_attribution(record: dict[str, Any], *, finish_reason: Any, worker_router_match: bool) -> tuple[str, list[str]]:
    """The AUT-model verdict over a persisted provenance ``record`` (pure: no live state). Returns the value and every
    refusal found (approach note §4: I7's six clauses, plus the window's flags, a citable finish (AT5), the identity
    sums, one local_file model on the AUT's serial (AT1, AT2) and a fresh session (AT6)). ``worker_router_match`` is
    the one input the record cannot carry (the AUT worker's router IS ``aut_router``)."""
    R = AttributionRefusal
    out: set[AttributionRefusal] = set()
    if record.get("serving_captured") is not True:
        out.add(R.SERVING_NOT_CAPTURED)
    if record.get("sampling_complete") is not True:
        out.add(R.WINDOW_INCOMPLETE)
    for key, reason in (("concurrent_sims", R.CONCURRENT_SIMS), ("model_changed_during_run", R.MODEL_CHANGED)):
        if record.get(key) is not False:
            out.add(reason)
    if not finish_ok(finish_reason):
        out.add(R.NOT_CITABLE_FINISH)
    aut_serial = record.get("aut_router_serial")
    if type(aut_serial) is not int:
        out.add(R.NO_AUT_ROUTER)
    elif aut_serial == record.get("language_router_serial"):
        out.add(R.SHARED_ROUTER)
    if not worker_router_match:
        out.add(R.AUT_WORKER_ROUTER_MISMATCH)
    aut_id = record.get("aut_agent_id")
    if not (isinstance(aut_id, str) and aut_id):
        out.add(R.NO_AUT_AGENT_ID)
    elif aut_id in COLLIDING_AUT_AGENT_IDS or aut_id.startswith(HASHED_ID_PREFIX):
        out.add(R.COLLIDING_AUT_AGENT_ID)
    calls = record.get("llm_calls")
    out |= _call_refusals(calls if isinstance(calls, dict) else {}, aut_serial, aut_id)
    if record.get("session_index") != 0 or type(record.get("session_index")) is not int:
        out.add(R.PRIOR_STATE)
    reasons = [r.value for r in R if r in out]
    return (NOT_ESTABLISHED if reasons else ESTABLISHED), reasons


def _attribution_fields(
    record: dict[str, Any], *, finish_reason: Any, aut_worker: Any, aut_router: Any
) -> dict[str, Any]:
    value, reasons = aut_attribution(
        record, finish_reason=finish_reason, worker_router_match=getattr(aut_worker, "router", None) is aut_router
    )
    return {"aut_model_attribution": value, "aut_model_attribution_reasons": reasons}


def serving_provenance(
    token: Any,
    *,
    llm_worker: Any | None,
    aut_worker: Any | None,
    llm_router: Any | None,
    aut_router: Any | None,
    finish_reason: Any,
    aut_agent_id: Any,
    resume: dict[str, Any] | None,
    adopted: bool,
    goal: str,
    deadline: Deadline | None = None,
) -> dict[str, Any]:
    """The B0 fields for the sim whose start capture is ``token``, with B0b's AUT-model verdict. Releases the sim's
    registration.

    ``llm_router`` / ``aut_router`` are the routers the run handed its narrator and AUT slots (``SimTail``): the two
    ``*_router_serial`` stamps are read from them, never from the workers (B0b). ``finish_reason`` is how the run
    ended (AT5) and ``aut_agent_id`` the id the AUT's loop bound (``provenance.aut_agent_id``); all four are required
    so a caller cannot forget one.

    ``deadline`` (a stopped sim's report, #1438 PR 1c) caps every wait here: the routers' idle wait, the model-file
    hash joins, and the serving probes, which are skipped once too little time is left. A check that did not run is
    never stamped as passed: an unhashed file stamps ``local_file_unhashed``, and skipped probes leave
    ``model_changed_during_run`` unknown (None) and the window incomplete. None: today's waits.
    """
    serials = {
        "language_router_serial": getattr(llm_router, "call_serial", None),
        "aut_router_serial": getattr(aut_router, "call_serial", None),
    }
    start, overlapped = _release_sim(token) if type(token) is int else (None, True)
    if start is None:
        logger.warning("serving provenance: no start capture for token %r", token)
        record = {"serving_captured": False, "concurrent_sims": overlapped, **serials, "aut_agent_id": aut_agent_id}
        fields = _attribution_fields(record, finish_reason=finish_reason, aut_worker=aut_worker, aut_router=aut_router)
        return {"serving_captured": False, "concurrent_sims": overlapped, **fields}
    routers = [getattr(w, "router", None) for w in (llm_worker, aut_worker)]
    for router in routers:
        if (
            router is not None
            and hasattr(router, "wait_idle")
            and not router.wait_idle(_wait_s(deadline, ROUTER_IDLE_TIMEOUT_S))
        ):
            logger.warning("serving provenance: router %s still busy at report time", router.call_serial)
    end = call_accounting.snapshot()
    window, problems = call_accounting.delta(start["calls"], end)
    problems += call_accounting.window_problems(start["calls"], end, window)
    owned, changed = _owned_identity(start["spawner"], deadline)
    role_serials = {getattr(r, "call_serial", None) for r in routers if r is not None} | set(serials.values())
    nonce = secrets.token_hex(16)  # AT4: never the seeded RNG, so --seed cannot reproduce it
    llama_cache: dict[str, Any] = {}
    served_ids: dict[str, set[str]] = {}
    llm_calls: dict[str, Any] = {}
    for serial, r in sorted(window.items()):
        if serial not in role_serials and not any(r["counts"].values()):
            continue
        entries = []
        for key, n in r["entries"].items():
            entry = call_accounting.entry_dict(key, n)
            unverified = _join_identity(entry, owned, llama_cache, deadline)
            if unverified:
                problems.append(f"router {serial}: {unverified}")
            if entry["backend_kind"] != "llama":  # a llama endpoint is its model file path, not a URL
                entry["endpoint"] = url_origin(entry["endpoint"])  # after the join, which matches the full URL (#997)
            entries.append(entry)
            if entry["backend_kind"] == "peer" and entry["served_id"]:
                served_ids.setdefault(entry["provider_key"], set()).add(entry["served_id"])
        identities = _persisted_identities(r.get("identities", {}), aut_agent_id=aut_agent_id, nonce=nonce)
        llm_calls[str(serial)] = {"entries": entries, "counts": r["counts"], "identities": identities}
    changed = changed or any(len(ids) > 1 for ids in served_ids.values())
    heads: dict[str, str | None] = {}
    probes_skipped = False
    for router in {id(r): r for r in routers if r is not None and hasattr(r, "serving_probes")}.values():
        if deadline is not None and deadline.remaining() < PROBE_NEEDS_S:
            probes_skipped = True
            continue
        for probe in router.serving_probes():
            cached, fresh = probe["cached_served_id"], probe["fresh_served_id"]
            changed = changed or bool(cached and fresh and cached != fresh)
            heads[url_origin(_root(probe["endpoint"]))] = probe["leader_disk_head"]
    inputs = scenario_inputs.since(start["scenario_mark"])
    content_sha = start["scenario_content_sha256"]
    scenario_sha = hashlib.sha256(
        json.dumps({"goal": goal, "inputs": inputs, "content": content_sha}, sort_keys=True).encode()
    ).hexdigest()
    from maxim.utils.seeding import get_global_seed

    if probes_skipped:
        problems.append("serving probes skipped (the report's deadline was spent)")
    problems = [redact_urls(p) for p in problems]  # an entry key in a problem string carries its endpoint (#997)
    if problems:
        logger.warning("serving provenance: incomplete call accounting: %s", "; ".join(problems))
    record = {
        "serving_captured": True,
        "llm_calls": llm_calls,
        # Every serial with window activity is persisted (G9); the gate checks the persisted serials sum to this.
        "window_started_total": sum(r["counts"].get("started", 0) for r in window.values()),
        **serials,
        "sampling_complete": not problems,
        "sampling_problems": problems,
        "model_changed_during_run": None if probes_skipped and not changed else changed,
        "concurrent_sims": overlapped,
        "leader_disk_heads": heads,
        "scenario_inputs": inputs,
        "scenario_content_sha256": content_sha,
        "scenario_sha256": scenario_sha,
        "global_seed": get_global_seed(),
        "session_index": _session_index(resume, adopted=adopted),
        "identity_hash_nonce": nonce,
    }
    fields = _attribution_fields(
        {**record, "aut_agent_id": aut_agent_id},
        finish_reason=finish_reason,
        aut_worker=aut_worker,
        aut_router=aut_router,
    )
    return {**record, **fields}
