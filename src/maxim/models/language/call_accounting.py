"""Which models answered a sim's LLM calls, per router object (baseline floors B0).

Every :class:`~maxim.models.language.router.LLMRouter` takes a process-unique serial at construction and is
registered here with zero counts, so a router that served no call and a router the report never saw cannot
look alike. Each dispatch through ``LLMRouter._complete_text_locked`` records one start and exactly one
terminal outcome; a success also records the served call (:class:`ServedCall`).
The store is module-level and holds plain data, so the counts of a router built outside the report's view
(ExecAgent's private router, the CLI's auto-curate router) or garbage-collected before report time survive.

A sim reports the DELTA between a snapshot at its start and one at report time (:func:`delta`), so calls from
an earlier sim in the same process, or before the sim began, are outside it. Two sims running at once in one
process share this store and cannot be separated; ``simulation/serving_provenance.py`` stamps such overlap.

Accounting never changes what a dispatch does: :func:`record_outcome` never raises, and a call it cannot
record is left without an outcome, which reads as an incomplete window. The store grows by one small entry
per router built, for the process's lifetime.

Per identity (#1227): each router also counts its dispatches per (role, agent_id), the role the router claimed
from the caller's ``call_identity.role_scope`` and the boundary-bound ``agent_id`` (``identities``). This is the record B0b
reads (docs/plans/request_identity_1227_approach.md §3.7); it does not itself decide a claim. Distinct
``agent_id``s per router are capped (``MAX_AGENT_IDS_PER_SERIAL``); later ones count as ``OTHER_AGENT_ID``,
except the reserved ids (``reserve_agent_id``: the stamped AUT id, ``sim_orchestrator``, ``unattributed``, and the
sub-sim AUT's ``sim_sub_aut``, B0b), which always keep their own key. Calls that bypass the router (``agents/llm_agent.py``'s
``backend.complete``) are not counted; no sim-path class reaches them (B0b G7, ``tests/unit/test_b0b_site_table.py``).

Load digests (B0b, docs/plans/baseline_floors_b0b_approach.md §3 ``local_file`` (i)): in a process that runs sims
(:func:`request_load_digests`) the in-process llama backend records its model file's stat and a background SHA-256
at each LOAD (:func:`record_load_digest`), under the served-call endpoint it reports, so a report reads the file the
backend loaded, never the bytes on disk at report time (:func:`load_digests`); a collected backend's digests are
dropped at the next sim's start (:func:`prune_dead_load_digests`), never mid-window.
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
from dataclasses import dataclass, fields
from typing import Any

# The terminal outcomes of one dispatch. A dispatch that ends without one leaves its router's counts
# unbalanced (started > sum of outcomes), which the report stamps as incomplete.
OUTCOMES = ("success", "exhausted", "budget_reject", "raised")

# Where a call's chat format came from (#2096): the model's profile, the default used when nothing names a style, the
# model's own template, in its file or tokenizer (as is, or with the system text folded into the user message), or
# nobody here knows.
CHAT_FORMAT_SOURCES = frozenset({"profile", "default", "model_file", "model_file_folded", "unknown"})


@dataclass(frozen=True)
class ServedCall:
    """The call a successful dispatch made: which provider answered and the model the router requested of it, through which kind of backend
    and endpoint (``backend_kind`` ``"llama"`` = the in-process llama backend, ``endpoint`` its model path;
    ``"peer"`` = a Maxim/llama.cpp server, ``endpoint`` its base URL, ``served_id`` its ``/v1/models`` id as
    cached then; else ``"other"``), the backend's seed and whether it honours it, the backend's quantization
    when it loads the file itself, and the call's temperature. ``chat_format`` is the format Maxim wrote the prompt in,
    from the profile or the model's own template (#2096, #2097, #2106), ``None`` with source ``"unknown"`` when another program applied the format. Every field is part of the entry key, so a
    served id discovered between calls splits the entry rather than merging. Runtime-ephemeral (never
    persisted as a dataclass)."""

    provider_key: str
    model: str
    backend_kind: str
    endpoint: str
    served_id: str
    quantization: str | None
    seed: int | None
    seed_honoured: bool
    temp: float
    chat_format: str | None
    chat_format_source: str

    def key(self) -> tuple[Any, ...]:
        return (
            self.provider_key,
            self.model,
            self.backend_kind,
            self.endpoint,
            self.served_id,
            self.quantization,
            self.seed,
            self.seed_honoured,
            self.temp,
            self.chat_format,
            self.chat_format_source,
        )


logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SERIALS = itertools.count(1)
# serial -> {"entries": {served-call key: n}, "counts": {"started": n, <outcome>: n}}
_ROUTERS: dict[int, dict[str, Any]] = {}

# #1227: the per-identity counts' agent_id cap, above a campaign's NPC roster, and the bucket past it.
MAX_AGENT_IDS_PER_SERIAL = 256
OTHER_AGENT_ID = "<other>"  # not an identifier, so no real agent id can collide with it
# The code-constant reserved ids: the narrator's main-thread scope, an unbound call, and a spawned sub-sim's AUT
# (``simulation/tools.py::SUB_SIM_AUT_AGENT_ID``, B0b): each keeps its own key and is persisted verbatim.
CODE_RESERVED_AGENT_IDS = frozenset({"sim_orchestrator", "unattributed", "sim_sub_aut"})
_RESERVED_AGENT_IDS: set[str] = set(CODE_RESERVED_AGENT_IDS)
# endpoint (the llama backend's model path, as its ServedCall reports it) -> {(backend load serial, load n): digest}
_LOAD_DIGESTS: dict[str, dict[tuple[int, int], Any]] = {}
_LOAD_SERIALS = itertools.count(1)
_LOAD_COUNTS = itertools.count(1)
_DEAD_LOAD_SERIALS: set[int] = set()  # backends collected since the last prune (``mark_load_dead``)
# Set once this process starts a sim (``runtime/llm_server.py::request_spawn_digests``): only then does a llama load
# re-read its model file (B0's rule: a process that never runs a sim never hashes its GGUF). A load before it records
# no digest, so its entries join as ``local_file_unhashed`` (fail-closed).
_load_digests_requested = False


def request_load_digests() -> None:
    """Record llama load digests from now on (a process that runs sims)."""
    global _load_digests_requested  # noqa: PLW0603
    _load_digests_requested = True


def load_digests_requested() -> bool:
    return _load_digests_requested


def new_load_serial() -> int:
    """A process-unique key for one backend instance's load digests."""
    return next(_LOAD_SERIALS)


def record_load_digest(endpoint: str, load_serial: int, digest: Any) -> None:
    """One load's digest, started at that load (it holds the file's stat from then). Every load is kept, so two loads
    of one path that read different bytes disagree at report time (and refuse)."""
    with _LOCK:
        _LOAD_DIGESTS.setdefault(endpoint, {})[(load_serial, next(_LOAD_COUNTS))] = digest


def mark_load_dead(load_serial: int) -> None:
    """A backend instance is gone (its weakref finalizer). Its digests stay readable until the next sim starts
    (:func:`prune_dead_load_digests`): a backend collected mid-window must not take a digest its report reads."""
    with _LOCK:
        _DEAD_LOAD_SERIALS.add(load_serial)


def prune_dead_load_digests() -> None:
    """Drop the digests of every backend collected since the last prune. Called only between sims
    (``serving_provenance.capture_serving_start``), so the store does not grow for the process's life."""
    with _LOCK:
        dead = set(_DEAD_LOAD_SERIALS)
        _DEAD_LOAD_SERIALS.clear()
        for endpoint in list(_LOAD_DIGESTS):
            loads = _LOAD_DIGESTS[endpoint]
            for key in [k for k in loads if k[0] in dead]:
                del loads[key]
            if not loads:
                del _LOAD_DIGESTS[endpoint]


def load_digests(endpoint: str) -> list[Any]:
    """Every live load's digest for ``endpoint`` in this process (empty: no load was recorded)."""
    with _LOCK:
        return list(_LOAD_DIGESTS.get(endpoint, {}).values())


def reserve_agent_id(agent_id: str) -> None:
    """Keep ``agent_id`` an exact key outside the cap (the orchestrator reserves the AUT id it stamps). Process
    state, not a run resource: the set is process-wide, never released and exempt from the cap, so a long-lived
    process grows it by one id per adopted agent, a bounded cost by design (maxim-e6, #1227 fence review)."""
    with _LOCK:
        _RESERVED_AGENT_IDS.add(agent_id)


def current_identity() -> tuple[str, str]:
    """The dispatch in progress's (role, agent_id): the role the router claimed (``call_identity.dispatch_role``)
    and the boundary-bound ``agent_id`` (``call_identity.bound_agent_id``: ``unattributed`` when none is bound)."""
    from maxim.utils.call_identity import bound_agent_id, dispatch_role

    return dispatch_role().value, bound_agent_id()


def _identity_slot(router: dict[str, Any], identity: tuple[str, str] | None) -> dict[Any, int] | None:
    """The counts for ``identity`` in ``router`` (created on first use, capped by distinct agent_id). Under _LOCK."""
    if identity is None:
        return None
    role, agent_id = identity
    ids = router["identities"]
    if (
        agent_id not in _RESERVED_AGENT_IDS
        and not any(a == agent_id for _, a in ids)
        and len({a for _, a in ids} - _RESERVED_AGENT_IDS) >= MAX_AGENT_IDS_PER_SERIAL
    ):
        agent_id = OTHER_AGENT_ID
    return ids.setdefault((role, agent_id), _zero_counts())


def _zero_counts() -> dict[Any, int]:
    return {"started": 0, **{o: 0 for o in OUTCOMES}}


def register_router() -> int:
    """A new router's serial, registered with zero counts."""
    with _LOCK:
        serial = next(_SERIALS)
        _ROUTERS[serial] = {"entries": {}, "counts": _zero_counts(), "identities": {}, "origins": {}}
        return serial


# A dispatch's origin class (#1944 PR B2, design item 1): ``bound:<InputSource value>`` when its request names an
# ``InputSource`` (``request_context["origin"]``), ``derived`` inside ``input_source.derived_scope()``, else
# ``unmarked``. Every dispatch gets exactly one, at the same site that counts it ``started``, so ``started`` always
# equals the sum of the classes (the stamp's closed accounting). The default is the unsafe-looking one on purpose:
# a site that forgets its origin counts as unmarked, which the run-evidence stamp counts as unverified.
DERIVED_CLASS = "derived"
UNMARKED_CLASS = "unmarked"
BOUND_PREFIX = "bound:"


def classify_origin(request_context: dict[str, Any] | None) -> str:
    """The origin class of a dispatch whose request is ``request_context`` (read in the dispatching context)."""
    from maxim.utils.input_source import InputSource, derived_active

    origin = (request_context or {}).get("origin")
    if isinstance(origin, InputSource):
        return BOUND_PREFIX + origin.value
    return DERIVED_CLASS if derived_active() else UNMARKED_CLASS


def record_start(serial: int, identity: tuple[str, str] | None, origin_class: str = UNMARKED_CLASS) -> None:
    """One dispatch started on router ``serial``, as ``identity`` (#1227), in ``origin_class`` (#1944 PR B2: the
    router passes :func:`classify_origin`'s answer; the default is the fail-closed class)."""
    with _LOCK:
        router = _ROUTERS.get(serial)
        if router is not None:
            router["counts"]["started"] += 1
            router["origins"][origin_class] = router["origins"].get(origin_class, 0) + 1
            slot = _identity_slot(router, identity)
            if slot is not None:
                slot["started"] += 1


def record_outcome(
    serial: int, outcome: str | None, served: ServedCall | None, identity: tuple[str, str] | None
) -> None:
    """One dispatch's terminal outcome. Never raises: ``None``, an unknown outcome, a success without its served
    call, or a non-finite temperature (it would break key equality) records nothing, so the dispatch shows as
    started without an outcome (an incomplete window), and the last three are logged."""
    if outcome is None:
        return
    if outcome not in OUTCOMES or (outcome == "success" and (served is None or not math.isfinite(served.temp))):
        logger.warning("call accounting: router %s dispatch %r not recorded (served=%r)", serial, outcome, served)
        return
    with _LOCK:
        router = _ROUTERS.get(serial)
        if router is None:
            return
        router["counts"][outcome] += 1
        slot = _identity_slot(router, identity)
        if slot is not None:
            slot[outcome] += 1
        if served is not None and outcome == "success":
            k = served.key()
            router["entries"][k] = router["entries"].get(k, 0) + 1


def snapshot() -> dict[int, dict[str, Any]]:
    """A deep copy of every router's counts, entries, per-identity counts (``identities``, #1227) and per-origin-class
    counts (``origins``, #1944 PR B2)."""
    with _LOCK:
        return {
            s: {
                "entries": dict(r["entries"]),
                "counts": dict(r["counts"]),
                "identities": {k: dict(v) for k, v in r["identities"].items()},
                "origins": dict(r["origins"]),
            }
            for s, r in _ROUTERS.items()
        }


def delta(start: dict[int, Any], end: dict[int, Any]) -> tuple[dict[int, Any], list[str]]:
    """The calls between two snapshots, and the problems that make it untrustworthy.

    Iterates ``end``'s serials with a zero baseline for any ``start`` lacks (a router built mid-sim is kept),
    and the same for entries within a serial. A serial or entry in ``start`` but missing from ``end``, or any
    negative difference, is a problem: the store only grows. Entries whose difference is 0 are dropped, so a
    model that served only before the sim is not in the result.
    """
    problems: list[str] = []
    out: dict[int, Any] = {}
    for serial in start:
        if serial not in end:
            problems.append(f"router {serial} vanished between snapshots")
    for serial, now in end.items():
        before = start.get(serial, {"entries": {}, "counts": {}, "identities": {}, "origins": {}})
        counts = {k: now["counts"].get(k, 0) - before["counts"].get(k, 0) for k in now["counts"]}
        for k in before["entries"]:
            if k not in now["entries"]:
                problems.append(f"router {serial}: entry {k!r} vanished between snapshots")
        entries = {}
        for k, n in now["entries"].items():
            d = n - before["entries"].get(k, 0)
            if d < 0:
                problems.append(f"router {serial}: entry {k!r} fell by {-d}")
            elif d > 0:
                entries[k] = d
        if any(v < 0 for v in counts.values()):
            problems.append(f"router {serial}: a count fell between snapshots")
        identities = {}
        before_ids = before.get("identities", {})
        for k in before_ids:
            if k not in now.get("identities", {}):
                problems.append(f"router {serial}: identity {k!r} vanished between snapshots")
        for k, c in now.get("identities", {}).items():
            d_counts = {o: n - before_ids.get(k, {}).get(o, 0) for o, n in c.items()}
            if any(v < 0 for v in d_counts.values()):
                problems.append(f"router {serial}: identity {k!r} fell between snapshots")
            elif any(d_counts.values()):
                identities[k] = d_counts
        before_origins = before.get("origins", {})
        origins = {k: n - before_origins.get(k, 0) for k, n in now.get("origins", {}).items()}
        if any(v < 0 for v in origins.values()) or set(before_origins) - set(now.get("origins", {})):
            problems.append(f"router {serial}: an origin count fell between snapshots")
        out[serial] = {
            "entries": entries,
            "counts": counts,
            "identities": identities,
            "origins": {k: n for k, n in origins.items() if n},
        }
    return out, problems


def check_balanced(snap: dict[int, Any], *, only: set[int] | None = None) -> list[str]:
    """Per router (or per router in ``only``): started equals the sum of terminal outcomes, and the entries'
    calls sum to the successes."""
    problems = []
    for serial, r in snap.items():
        if only is not None and serial not in only:
            continue
        counts = r["counts"]
        if counts.get("started", 0) != sum(counts.get(o, 0) for o in OUTCOMES):
            problems.append(f"router {serial}: {counts.get('started', 0)} started, outcomes {counts}")
        if sum(r["entries"].values()) != counts.get("success", 0):
            problems.append(f"router {serial}: entries sum to {sum(r['entries'].values())}, successes {counts}")
    return problems


def window_problems(start: dict[int, Any], end: dict[int, Any], window: dict[int, Any]) -> list[str]:
    """Completeness of a sim's window. Every router with activity in it must balance in the window AND at both
    snapshots: a dispatch in flight at the start and another in flight at the end would otherwise cancel out
    in the window. A router idle in the window is not judged (an older imbalance is not this sim's)."""
    active = {s for s, r in window.items() if any(r["counts"].values())}
    return check_balanced(window, only=active) + check_balanced(start, only=active) + check_balanced(end, only=active)


KEY_FIELDS = tuple(f.name for f in fields(ServedCall))


def entry_dict(key: tuple[Any, ...], n: int) -> dict[str, Any]:
    """A served-call key and its count as a JSON-ready dict."""
    return {**dict(zip(KEY_FIELDS, key)), "n": n}
