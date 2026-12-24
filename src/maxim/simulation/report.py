"""Post-simulation report: persist all data and optionally run LLM roundup.

After each simulation run, this module:
1. Saves all action records, AUT state, and sim metadata to a session directory
2. Optionally runs an LLM analysis to summarize outcomes and flag issues
3. Produces a human-readable report on stdout and a machine-readable JSON on disk
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from maxim.exceptions import StoreOverwriteRefused
from maxim.utils import code_tree
from maxim.utils.deadline import Deadline
from maxim.utils.net import redact_urls, url_origin
from maxim.utils.net import url_scrubbed as _url_scrubbed

logger = logging.getLogger(__name__)


def _record_dict(report: SimulationReport) -> dict[str, Any]:
    """The report as its JSON record is written, by every writer (``save_report``, ``emit_report_json``): its
    endpoints reduced and the URLs in its provider errors reduced (#997), however the report was built. The B0
    ``provenance`` block is reduced where it is produced (``serving_provenance.py``), not here."""
    record = asdict(report)
    record["language_endpoint"] = url_origin(record["language_endpoint"])
    record["aut_endpoint"] = url_origin(record["aut_endpoint"])
    # ``_provider_failures`` already scrubbed before its cut; this pass covers a report built directly.
    for failure in record["provider_failures"].values():
        if isinstance(failure, dict) and "last_error" in failure:
            failure["last_error"] = redact_urls(failure["last_error"])
    return record


@dataclass
class SimulationReport:
    """Complete post-simulation report with all captured data."""

    # Session identity
    session_id: str = ""
    timestamp: str = ""
    goal: str = ""
    # Orchestrator flow-shape label. Renamed from `persona` in 1.1 (persona
    # hard-remove); pre-1.1 report.json files carry the legacy "persona" key.
    mode: str = ""
    language_model: str = ""
    language_provider: str = (
        ""  # provider key (lane label, e.g. "lane-large", "anthropic"); first-tier coarse routing signal
    )
    language_backend_class: str = (
        ""  # backend class name (e.g. "_OpenAIBackend", "_MaximPeerBackend"); cloud-vs-self-hosted second-tier signal
    )
    language_endpoint: str = ""  # the endpoint's scheme://host[:port] (e.g. "https://api.anthropic.com", "http://127.0.0.1:8100"; never its path or credentials, #997); definitive routing-path third-tier signal
    aut_model: str = ""  # Separate AUT model when dual-LLM mode is active
    aut_provider: str = ""  # provider for aut_model when dual-LLM mode is active
    aut_backend_class: str = ""
    aut_endpoint: str = ""

    # Timing
    duration_s: float = 0.0
    turns: int = 0
    finish_reason: str = "unknown"

    # Action summary
    total_actions: int = 0
    blocked_actions: int = 0
    tool_usage: dict[str, int] = field(default_factory=dict)
    tool_success_rates: dict[str, float] = field(default_factory=dict)
    response_texts: list[str] = field(default_factory=list)
    # The recall lines the ``examine`` tool showed this session (#845), summed from each successful call's
    # ``ActionRecord.recall_lines`` (aliases included); None when such a call carries no valid count, never a guessed
    # 0. Read by the B4 harness (B4 prerequisite 7b-2). Additive key: ``_format_version`` stays "1.0".
    examine_recall_line_count: int | None = None

    # AUT cognitive state (from InspectAUTTool / direct access)
    aut_memories_formed: int = 0
    aut_causal_links: int = 0
    aut_nac_summary: dict[str, Any] = field(default_factory=dict)

    # Cost. The three totals are the whole run's: every router the run built, the narrator's and, in a two-model
    # run (``aut_model``), the AUT's (owner decision C, #1228; before it a two-model run counted the narrator's only).
    # The split follows, one triple per role; in a one-model run the AUT shares the narrator's router, so its triple
    # stays 0 and the narrator's equals the totals. Additive keys: ``_format_version`` stays "1.0".
    cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    narrator_cost_usd: float = 0.0
    narrator_input_tokens: int = 0
    narrator_output_tokens: int = 0
    aut_cost_usd: float = 0.0
    aut_input_tokens: int = 0
    aut_output_tokens: int = 0
    # The run's fail-closed prompt guards (#1749), summed over the same routers: tool prompts the cache split refused
    # (sent whole to the user message, so never cached) and unbalanced frame markers neutralized. Each is a prompt a
    # builder got wrong; nonzero means look. Additive keys.
    prompt_split_refused: int = 0
    stray_frame_markers: int = 0
    # Backend exceptions outside the typed BackendError taxonomy that the routers' safety net caught this run (#1749,
    # the same unread-counter pattern; ``LLMRouter.session_unclassified_errors``, summed like the guards above).
    backend_unclassified_errors: int = 0

    # Lane / latency breakdown (#1265): this session's own router dispatches, by request lane, from the session's
    # lane-metrics sink. Each lane maps to its snapshot dict (jobs_completed, p50/p99_latency_ms, latency_samples, ...);
    # the aggregate p50/p99 pool every lane's samples. ``lane_metrics_scope`` is ``"session"`` when the sink was read,
    # ``"unavailable"`` otherwise (never read as "no calls"); a report without it predates #1265 and holds the
    # in-process LeaderProxy's traffic instead. ``lane_metrics_unattributed_calls``: router dispatches anywhere in the
    # process bound to no open sim session while this one was open (a sim path not binding its session, or another
    # router user: a console talk loop, a pymaxim thread). Additive keys: ``_format_version`` stays "1.0".
    lane_breakdown: dict[str, dict[str, Any]] = field(default_factory=dict)
    latency_p50_ms: float = 0.0
    latency_p99_ms: float = 0.0
    lane_metrics_scope: str = "unavailable"
    lane_metrics_unattributed_calls: int | None = None

    # Bio-system event counts (counted from sim_logger records — single
    # source of truth, no parallel counters to maintain).
    pain_events_count: int = 0
    fear_blocks_count: int = 0
    learn_events_count: int = 0

    # Provider failure attribution — empty dict if no provider had a
    # consecutive_errors > 0 or last_error set during the session.  Each
    # entry: provider_key → {consecutive_errors, last_error, backoff_s}.
    provider_failures: dict[str, dict[str, Any]] = field(default_factory=dict)

    # LLM roundup (filled by analyze_simulation)
    llm_summary: str = ""
    llm_issues_found: list[str] = field(default_factory=list)
    llm_recommendations: list[str] = field(default_factory=list)

    # LLM-initiated finish (set when orchestrator calls finish_simulation)
    llm_finish_status: str = ""
    llm_finish_reason: str = ""
    llm_finish_summary: str = ""

    # Substrate metrics (populated by FixtureDrivenOrchestrator, S1)
    substrate_metrics: dict[str, Any] = field(default_factory=dict)

    # Bio-system telemetry (Track 3: rich event-level data for research)
    bio_telemetry_path: str = ""  # Path to bio_telemetry.jsonl if saved

    # Apparatus configuration (simulation_apparatus_standards.md S6):
    # experiment-visible bounds the run executed under, so the committed
    # artifact is self-auditing about its regime (the Exp 42b rule).
    # Currently: substrate_actions_per_turn (int | None = unbounded).
    apparatus: dict[str, Any] = field(default_factory=dict)

    # When the run started (epoch seconds) and which code, interpreter, model profile and context size it
    # ran under (mechanization backlog M1): the record carries what an operator used to attest by hand,
    # so a ledger lint can refuse a status change citing a run it cannot establish. Keys follow
    # ``scripts/_provenance.py`` (``executed_git_hash``, ``working_tree_dirty_src_scripts``, ...), the
    # vocabulary the prereg lint already reads. ``ts`` is the data time that lint takes; ``None`` = a
    # report not built by a sim (``build_report`` always sets it).
    ts: float | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    # What this file IS, for the ledger evidence gate (M1b): it classifies a record by this stamp, never by
    # its file name. Harness rows say ``"harness_row"`` and verdicts ``"verdict"`` (``scripts/_provenance.py``).
    record_kind: str = "sim_report"


# The code scope (``src/`` and ``scripts/``; a scenario YAML's state is not covered). The clean flag and the
# code digest are ``utils/code_tree.py``'s, the same file ``scripts/_provenance.py`` loads (#998).
_DIRTY_SCOPE = code_tree.SCOPE
_code_tree_sha256 = code_tree.code_tree_sha256
_tree_dirty = code_tree.tree_dirty


# A harness that spawns this sim exports its run id; the report stamps it so the harness can find ITS report
# and a gate can join the two (M1b, #1003). A join key, never evidence: a report is bound to a harness only when
# a harness row names its session.
HARNESS_RUN_ID_ENV = "MAXIM_HARNESS_RUN_ID"

# The provenance block's schema (baseline floors B0). The evidence gate reads this literal from the EXECUTED
# commit's source, so it must stay a plain top-level ``NAME = <int>`` assignment
# (docs/plans/baseline_floors_b0.md §What the gate checks). 3 since B0b: the per-serial ``identities``, the AUT-model
# verdict and its reasons (docs/plans/baseline_floors_b0b_approach.md §5). 4 since #1944 PR B: the ``run_evidence`` stamp
# (``simulation/run_evidence.py``), so a reader can tell code that cannot emit it from code that dropped it. 5 since B4
# prereq 4: the top-level ``semantic_components`` and ``aut_turn`` stamps (docs/plans/b4_prereq4_stamps_approach.md).
PROVENANCE_SCHEMA = 5

# The token of this sim's serving start capture (held in simulation/serving_provenance.py, so the stamp stays
# plain JSON); run_provenance pops it.
SERVING_TOKEN_KEY = "serving_token"
# The token of this sim's run-evidence record (held in simulation/run_evidence.py, for the same reason); run_provenance
# drops it from the stamp and reads the record at every report build, and the run's teardown releases it.
RUN_EVIDENCE_TOKEN_KEY = "run_evidence_token"


def capture_start_provenance(*, scenario_objects: tuple[Any, ...] = ()) -> dict[str, Any]:
    """What a sim runs with, taken at its start (M1): the imported code, the interpreter, and the
    configured context window. ``scenario_objects`` are scenario objects the sim was handed already loaded (a DM
    campaign), whose files enter its scenario inputs (baseline floors B0).

    A commit is claimed only when the imported ``maxim`` is the ``src/`` of a git checkout; a PyPI install
    stamps ``"unknown"``. As in ``scripts/_provenance.py``, a tree whose state cannot be established counts
    as DIRTY: unknown must never read as clean. ``configured_n_ctx`` is the ``llm.n_ctx`` setting, which an
    owned local server is spawned with; a remote server's own window is not knowable from here.
    """
    import maxim
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_loader import resolve_setting

    try:
        n_ctx, n_ctx_source = resolve_setting("llm.n_ctx")
    except ConfigurationError as e:  # a malformed env value must not cost the run its start
        logger.warning("report provenance: llm.n_ctx unresolved (%s: %s)", type(e).__name__, e)
        n_ctx, n_ctx_source = None, f"unresolved: {type(e).__name__}"
    from maxim.simulation import run_evidence
    from maxim.simulation.serving_provenance import capture_serving_start

    run_id = os.environ.get(HARNESS_RUN_ID_ENV, "").strip()
    # First, so its boot digest of the data home's stores is taken before anything below can write there. Released if
    # the rest of the capture raises: no token would reach a caller, so nothing else could release it.
    evidence_token = run_evidence.begin(harness_run=bool(run_id))
    try:
        return {
            RUN_EVIDENCE_TOKEN_KEY: evidence_token,
            SERVING_TOKEN_KEY: capture_serving_start(scenario_objects=scenario_objects),
            **_code_stamp(Path(maxim.__file__).resolve()),
            **({"harness_run_id": run_id} if run_id else {}),
            "python": sys.executable,
            "pythonpath": os.environ.get("PYTHONPATH", ""),
            "maxim_version": maxim.__version__,
            "configured_n_ctx": n_ctx,
            "configured_n_ctx_source": n_ctx_source,
        }
    except BaseException:
        run_evidence.release(evidence_token)
        raise


def release_start_provenance(start: dict[str, Any]) -> None:
    """Release the serving registration ``capture_start_provenance`` made, for a sim that will never build its report
    (#1438 PR 1c: one refused after its start was captured). A held registration would stamp every later sim
    ``concurrent_sims``. The run's evidence record is released with it."""
    from maxim.simulation import run_evidence
    from maxim.simulation.serving_provenance import release_serving_start

    release_serving_start(start.get(SERVING_TOKEN_KEY))
    run_evidence.release(start.get(RUN_EVIDENCE_TOKEN_KEY))


def run_provenance(
    start: dict[str, Any],
    *,
    llm_worker: Any | None,
    aut_worker: Any | None,
    llm_router: Any | None,
    aut_router: Any | None,
    finish_reason: Any,
    resume: dict[str, Any] | None,
    adopted: bool,
    goal: str,
    deadline: Deadline | None = None,
) -> dict[str, Any]:
    """``start`` (from :func:`capture_start_provenance`) plus what each LLM role actually ran with.

    ``llm_router`` / ``aut_router`` (the routers the run handed its narrator and AUT slots) and ``finish_reason`` feed
    B0b's AUT-model verdict (``serving_provenance.aut_attribution``): required keyword-only, so a forgotten one is a
    ``TypeError``, never a serial silently read from a worker.

    Per role (``language``, ``aut``; ``None`` = no such worker): the router's own profile and configured
    window, and the worker's prompt budget, which is that window clamped to the smallest declared provider
    context. The code is stamped again here: the run counts as dirty if either stamp saw a dirty tree, and
    ``code_changed_during_run`` is true when the commit, the clean-tree state or the uncommitted diff moved
    while the run was going (an edit made and reverted inside it is not seen); the end values are kept
    beside the start ones. Profile and windows are read here, at report time: a mid-run model switch
    would stamp the model the run ended on. ``run_evidence`` is the run's record (``simulation/run_evidence.py``) as it
    stands at this build; ``sim_teardown`` re-stamps it before each later save of the report. A start without a record
    stamps every value ``None``.

    ``resume`` is ``None`` for a fresh run, else what the ``--resume-sim`` restore actually did
    (:func:`resume_stamp`); required, so a caller cannot forget to say whether the run resumed. ``adopted``
    (an injected persistent agent) and ``goal`` feed the serving/scenario/session fields
    (``simulation/serving_provenance.py``, baseline floors B0); required for the same reason.

    ``deadline`` (a stopped sim's report, #1438 PR 1c) bounds this report-time work: the end code stamp (git calls
    that can each wait 60 s) is SKIPPED and fails closed (``unknown: stopped``, dirty, ``code_changed_during_run``
    unknown; the start stamp is never copied into the end fields), and the serving fields cap their waits by it. A
    stopped run is a typed abort, so no claim reads these stamps. None: today's stamps and waits.
    """
    import maxim

    from maxim.simulation import run_evidence
    from maxim.simulation.serving_provenance import serving_provenance

    start = dict(start)
    serving_token = start.pop(SERVING_TOKEN_KEY, None)
    evidence_token = start.pop(RUN_EVIDENCE_TOKEN_KEY, None)
    resume_record = resume_stamp(resume) if resume is not None else None

    end = _code_stamp(Path(maxim.__file__).resolve()) if deadline is None else _STOPPED_CODE_STAMP
    changed: bool | None = any(end[k] != start.get(k) for k in end) if deadline is None else None
    roles: dict[str, Any] = {}
    for role, worker in (("language", llm_worker), ("aut", aut_worker)):
        router = getattr(worker, "router", None)
        roles[f"{role}_profile"] = getattr(getattr(router, "cfg", None), "profile", None)
        roles[f"{role}_router_n_ctx"] = router.n_ctx if router is not None else None
        roles[f"{role}_budget_n_ctx"] = worker.n_ctx if worker is not None else None
    # Dirty if either stamp saw a dirty tree: code imported lazily after the start stamp is code too.
    dirty = start.get("working_tree_dirty_src_scripts") is not False or end["working_tree_dirty_src_scripts"]
    return {
        **start,
        **roles,
        "working_tree_dirty_src_scripts": dirty,
        "code_changed_during_run": changed,
        "end_executed_git_hash": end["executed_git_hash"],
        "end_code_tree_sha256": end["code_tree_sha256"],
        **({"resume": resume_record} if resume_record is not None else {}),
        "provenance_schema": PROVENANCE_SCHEMA,
        "run_evidence": run_evidence.stamp_for(evidence_token),
        **_offline_stamp(),
        "aut_agent_id": start.get("aut_agent_id"),  # #1227's one stamp; None when no AUT loop bound one
        **serving_provenance(
            serving_token,
            llm_worker=llm_worker,
            aut_worker=aut_worker,
            llm_router=llm_router,
            aut_router=aut_router,
            finish_reason=finish_reason,
            aut_agent_id=start.get("aut_agent_id"),
            resume=resume_record,
            adopted=adopted,
            goal=goal,
            deadline=deadline,
        ),
    }


# How many refusals an offline report lists (the count is always exact): a run refused per call stays bounded.
_OFFLINE_REFUSALS_LISTED = 50


def _offline_stamp() -> dict[str, Any]:
    """An offline run's report says what it could not do (#1315 item 10b, owner decision V27): the latch's refusals
    (the first :data:`_OFFLINE_REFUSALS_LISTED`, and the exact count) and every degraded fallback, once per site and
    reason. Empty online, so an online report is unchanged."""
    from maxim import _offline

    if not _offline.is_offline():
        return {}
    refusals = _offline.ledger()
    degraded = list(dict.fromkeys((d.site, d.reason) for d in _offline.degraded()))
    return {
        "offline": {
            "refusal_count": len(refusals),
            "refusals": [{"event": r.event, "detail": r.detail} for r in refusals[:_OFFLINE_REFUSALS_LISTED]],
            "degraded": [{"site": site, "reason": reason} for site, reason in degraded],
        }
    }


# The end stamp a stopped sim's report records instead of running git (#1438 PR 1c): fails closed.
_STOPPED_CODE_STAMP: dict[str, Any] = {
    "executed_git_hash": "unknown: stopped",
    "working_tree_dirty_src_scripts": True,
    "code_tree_sha256": "unknown: stopped",
}


# The stores a ``--resume-sim`` restore reads from the prior session's directory, and what each may report.
RESUME_STORES = ("hippocampus", "nac", "ec", "atl")
_STORE_OK = ("loaded", "absent")


def resume_stamp(resume: dict[str, Any]) -> dict[str, Any]:
    """What a resume actually restored (#1003). The restore and the resume prompt resolve ``--resume-sim``
    separately (the prompt also accepts a prefix, #1009), so ``resume_loaded`` holds only when the prompt's
    context loaded from the SAME directory the stores were read from, that directory exists, and every store
    either loaded or was never written by the prior session (``absent``). A store written but not loaded
    (``failed:<Exc>``, ``skipped_persistent_agent``), not attempted (``not_restored``) or owed to an AUT exit that
    never came (``owed``, #1867) makes it false.
    ``resumed_from_session`` names the resolved directory, and only when the resume loaded. A ``/new`` carry
    (``via``, #1454) has no resume prompt, so it loads on its stores alone, and at least one must have loaded."""
    stores = dict(resume.get("stores") or {})
    state_dir, context_dir = resume.get("state_dir"), resume.get("context_dir")
    via = resume.get("via")
    if via is not None:
        context_ok = "loaded" in stores.values()
    else:
        context_ok = bool(resume.get("context_loaded")) and state_dir == context_dir
    loaded = bool(
        context_ok
        and state_dir is not None
        and Path(state_dir).is_dir()
        and all(stores.get(name) in _STORE_OK for name in RESUME_STORES)
    )
    out = {
        "requested": resume.get("requested"),
        "state_dir": state_dir,
        "context_dir": context_dir,
        "context_loaded": bool(resume.get("context_loaded")),
        "stores": {name: stores.get(name, "not_restored") for name in RESUME_STORES},
        "resume_loaded": loaded,
    }
    if via is not None:
        out["via"] = via
    if loaded:
        out["resumed_from_session"] = Path(state_dir).name
    return out


def _code_stamp(maxim_file: Path) -> dict[str, Any]:
    from maxim import _has_git_metadata

    from maxim._offline import is_offline

    if is_offline():  # every git spawn is refused offline (#1315 §1A.7): no stamp, so it cannot gate a claim (M1)
        return {
            "executed_maxim_file": str(maxim_file),
            "executed_git_hash": "unknown: offline",
            "working_tree_dirty_src_scripts": True,
            "code_tree_sha256": "unknown: offline",
        }
    repo = maxim_file.parents[2]  # src/maxim/__init__.py -> repo
    in_checkout = _has_git_metadata(str(repo)) and (repo / "src" / "maxim").resolve() == maxim_file.parent
    return {
        "executed_maxim_file": str(maxim_file),
        "executed_git_hash": code_tree.head_commit(repo) if in_checkout else "unknown",
        "working_tree_dirty_src_scripts": _tree_dirty(repo) if in_checkout else True,
        "code_tree_sha256": _code_tree_sha256(repo) if in_checkout else "unknown",
    }


def _count_tokens(text: str, llm_router: Any | None) -> int:
    """Best-effort token count for a static template.

    Prefers the live ``llm_router.get_token_counter()`` so the count
    matches what the budgeter would charge. Falls back to a 4-char/token
    heuristic when no router is available — the heuristic is good enough
    for the V1 phase delta (we only need order-of-magnitude separation
    between "0 tokens" Phase A and "~1k tokens" Phase G).

    Pre-merge review fold: the inner ``except`` is narrowed to
    ``AttributeError`` (router missing the method) plus ``TypeError``
    (counter signature drift) so a real counter bug propagates loudly
    instead of silently returning the heuristic.
    """
    if not text:
        return 0
    if llm_router is not None:
        try:
            counter = llm_router.get_token_counter()
        except AttributeError:
            counter = None
        if counter is not None:
            try:
                return int(counter.count_tokens(text))
            except (AttributeError, TypeError):
                pass
    return max(1, len(text) // 4)


def _provider_failures(llm_router: Any | None) -> dict[str, dict[str, Any]]:
    """Provider failure attribution from router._provider_states.  Only
    surface providers that actually saw failures during the session —
    healthy providers are noise."""
    provider_failures: dict[str, dict[str, Any]] = {}
    if llm_router is not None:
        try:
            states = getattr(llm_router, "_provider_states", {}) or {}
            now = time.time()
            for key, state in states.items():
                errs = int(getattr(state, "consecutive_errors", 0) or 0)
                last_err = str(getattr(state, "last_error", "") or "")
                backoff_until = float(getattr(state, "backoff_until", 0.0) or 0.0)
                if errs > 0 or last_err:
                    provider_failures[key] = {
                        "consecutive_errors": errs,
                        "last_error": redact_urls(last_err)[:200],  # scrubbed before the cut can split a URL (#997)
                        "backoff_remaining_s": round(max(0.0, backoff_until - now), 1),
                    }
        except Exception as e:
            logger.debug("provider failure snapshot failed: %s", e)
    return provider_failures


def _router_cost(router: Any | None) -> tuple[float, int, int]:
    """``router``'s (cost USD, input tokens, output tokens) for this sim (0s for None).

    Cost data — session_cost is exact USD accumulated by the router during
    THIS sim's lifetime, incremented at router.py:786 on every LLM request.
    We deliberately do NOT fall back to the CostTracker hourly rolling
    window: that window is persisted across process invocations and counts
    cost events from prior unrelated sims (including past cloud runs), so
    a local mistral run with zero actual cost would otherwise display the
    previous Claude run's cost as its own. session_cost == 0 means this
    session spent nothing, full stop. (Moved out of ``build_report``, #1228 rule T.)"""
    cost_usd = 0.0
    input_tokens = 0
    output_tokens = 0
    if router is not None:
        try:
            cost_usd = float(getattr(router, "session_cost", 0.0) or 0.0)
            tracker = getattr(router, "_cost_tracker", None)
            if tracker and hasattr(tracker, "get_session_tokens"):
                tokens = tracker.get_session_tokens()
                input_tokens = int(tokens.get("input_tokens", 0))
                output_tokens = int(tokens.get("output_tokens", 0))
        except Exception as e:
            logger.debug("cost/token lookup failed: %s", e)
    return cost_usd, input_tokens, output_tokens


def _run_costs(llm_router: Any | None, aut_router: Any | None) -> dict[str, Any]:
    """The report's cost fields: the narrator's router, the AUT's when it is its own (a two-model run), and their sum
    (owner decision C, #1228). A shared AUT router is counted once, as the narrator's."""
    narrator = _router_cost(llm_router)
    aut = _router_cost(aut_router) if aut_router is not None and aut_router is not llm_router else (0.0, 0, 0)
    return {
        "cost_usd": round(narrator[0] + aut[0], 4),
        "total_input_tokens": narrator[1] + aut[1],
        "total_output_tokens": narrator[2] + aut[2],
        "narrator_cost_usd": round(narrator[0], 4),
        "narrator_input_tokens": narrator[1],
        "narrator_output_tokens": narrator[2],
        "aut_cost_usd": round(aut[0], 4),
        "aut_input_tokens": aut[1],
        "aut_output_tokens": aut[2],
        **_prompt_guards(llm_router, aut_router if aut_router is not llm_router else None),
    }


def _prompt_guards(*routers: Any | None) -> dict[str, int]:
    """The run's fail-closed counts (#1749), summed over its distinct routers: the prompt guards
    (``LLMRouter.prompt_guard_counts``) and the safety net's untyped backend errors
    (``LLMRouter.session_unclassified_errors``). A stand-in without them counts 0."""
    totals = {"prompt_split_refused": 0, "stray_frame_markers": 0, "backend_unclassified_errors": 0}
    for router in routers:
        counts = getattr(router, "prompt_guard_counts", None)
        if not callable(counts):
            continue
        for key, n in counts().items():
            if key in totals:
                totals[key] += int(n)
        totals["backend_unclassified_errors"] += int(getattr(router, "session_unclassified_errors", 0) or 0)
    return totals


def _tool_usage(all_actions: list[Any]) -> tuple[dict[str, int], dict[str, float], list[str]]:
    """The report's tool usage breakdown: counts, success rates and the words said (moved verbatim out of
    ``build_report``, rule T for #1185). ``all_actions`` is the agent's (synthetic markers left out)."""
    tool_counts: dict[str, int] = {}
    tool_successes: dict[str, int] = {}
    response_texts: list[str] = []

    for a in all_actions:
        tool_counts[a.tool_name] = tool_counts.get(a.tool_name, 0) + 1
        if a.result_success:
            tool_successes[a.tool_name] = tool_successes.get(a.tool_name, 0) + 1
        if a.utterance:  # the words, not respond's receipt (#1261)
            response_texts.append(a.utterance[:500])

    tool_rates = {}
    for tool, count in tool_counts.items():
        tool_rates[tool] = round(tool_successes.get(tool, 0) / count, 3) if count else 0.0
    return tool_counts, tool_rates, response_texts


# Keys of a lane snapshot that a session sink never measures (process gauges, and the router's failover is not fed
# to it): left out of a session's lane entries so none reads as a measured zero (#1265).
_UNMEASURED_SESSION_KEYS = ("in_flight", "peak_in_flight", "failover_count")


def _lane_breakdown(session_id: str | None) -> tuple[dict[str, dict[str, Any]], float, float, str, int | None]:
    """This session's lane / latency breakdown (#1265), read from its lane-metrics sink (left open: a stopped run
    saves its report twice, and the run's teardown closes it). Per lane, the lane's snapshot without the keys a sink
    never measures, plus ``latency_samples`` (how many of its most recent latencies the percentiles rest on, at most
    200) and ``calls_without_usage``; the report's p50/p99 pool every lane's samples. Returns ``(lane_breakdown, p50,
    p99, scope, unattributed_calls)``, scope ``"session"`` or ``"unavailable"`` (no sink for this session, two runs
    under its id, or reading it failed: each logged, never read as "no calls")."""
    from maxim.models.language.lane_metrics import _percentile_of, read_session_sink

    try:
        sink = read_session_sink(session_id)
        if sink is None or sink.collided:
            if session_id is not None:
                why = "two runs opened its id" if sink is not None else "no open sink"
                logger.warning("lane metrics for session %s are unavailable: %s", session_id, why)
            return {}, 0.0, 0.0, "unavailable", None
        breakdown: dict[str, dict[str, Any]] = {}
        pooled: list[float] = []
        for name, lane in sink.registry.all_metrics().items():
            samples = lane.latencies()
            pooled.extend(samples)
            entry = {k: v for k, v in lane.snapshot().items() if k not in _UNMEASURED_SESSION_KEYS}
            breakdown[name] = {
                **entry,
                "latency_samples": len(samples),
                "calls_without_usage": lane.calls_without_usage,
            }
        p50 = round(_percentile_of(pooled, 50), 1)
        p99 = round(_percentile_of(pooled, 99), 1)
        return breakdown, p50, p99, "session", sink.unattributed_calls
    except Exception as e:  # the report's measurement output: loud, and never mistaken for "no calls"
        logger.warning("lane metrics: reading session %s failed: %s", session_id, e)
        return {}, 0.0, 0.0, "unavailable", None


def _examine_recall_lines(actions: Any) -> int | None:
    """The recall lines every successful call that RAN as ``examine`` showed (#845): the sum of each record's
    ``recall_lines``, an aliased call (``look``) included through ``ran_as``. None when one such record carries no valid
    count (a recorder that did not fill it), so a lost count is never read as 0."""
    total = 0
    for action in actions:
        if (action.ran_as or action.tool_name) != "examine" or not action.result_success:
            continue
        lines = action.recall_lines
        if not isinstance(lines, int) or isinstance(lines, bool) or lines < 0:
            return None
        total += lines
    return total


def build_report(
    *,
    goal: str,
    mode: str,
    bridge: Any,
    duration_s: float,
    finish_reason: str,
    aut_hippocampus: Any | None = None,
    aut_nac: Any | None = None,
    aut_memory_hub: Any | None = None,
    llm_router: Any | None = None,
    aut_router: Any | None = None,
    language_model: str = "",
    language_provider: str = "",
    language_backend_class: str = "",
    language_endpoint: str = "",
    aut_model: str = "",
    aut_provider: str = "",
    aut_backend_class: str = "",
    aut_endpoint: str = "",
    llm_finish_context: dict[str, Any] | None = None,
    session_id: str | None = None,
    started_at: float,
    provenance: dict[str, Any],
) -> SimulationReport:
    """Build a SimulationReport from all available data sinks.

    Plan 4 follow-up (2026-04-14): ``session_id`` is now optionally
    supplied by the caller. The simulation orchestrator pre-generates
    the timestamp at sim entry (so it can thread it into every
    LLMWorker's ``request_context``) and forwards the same value here
    so the report directory name matches the session_id in the JSONL
    log trace. Legacy callers that don't supply it fall back to the
    old behavior (self-generated timestamp at report-build time).
    The lane metrics (#1265) are the given ``session_id``'s sink, read here and left open (``end_run`` closes it); with
    no ``session_id``, no open sink for it, or two runs under its id, they are ``"unavailable"``.
    """
    lanes = _lane_breakdown(session_id)
    if session_id is None:
        session_id = time.strftime("%Y%m%d_%H%M%S")

    all_actions = bridge.get_agent_actions()  # synthetic markers left out (#1185)
    blocked = [a for a in all_actions if a.blocked]

    tool_counts, tool_rates, response_texts = _tool_usage(all_actions)  # Tool usage breakdown
    examine_recall_lines = _examine_recall_lines(all_actions)

    # AUT cognitive state
    aut_memories = 0
    aut_links = 0
    nac_summary: dict[str, Any] = {}

    if aut_hippocampus is not None:
        try:
            aut_memories = len(aut_hippocampus)
        except Exception:
            pass

    if aut_nac is not None:
        try:
            aut_links = sum(len(v) for v in aut_nac._links.values())
            # Grab top confident links
            top_links = []
            for sig_links in aut_nac._links.values():
                for link in sig_links:
                    top_links.append(
                        {
                            "event": getattr(link, "event_signature", ""),
                            "outcome": getattr(link, "outcome_signature", ""),
                            "confidence": round(getattr(link, "confidence", 0), 3),
                            "observations": getattr(link, "observation_count", 0),
                        }
                    )
            top_links.sort(key=lambda x: x["confidence"], reverse=True)
            nac_summary = {
                "total_links": aut_links,
                "top_links": top_links[:5],
            }
        except Exception:
            pass

    costs = _run_costs(llm_router, aut_router)  # the narrator's, the AUT's own (two-model run) and their sum

    lane_breakdown, latency_p50_ms, latency_p99_ms, lane_scope, unattributed = lanes

    # Bio-system event counts from the sim_logger record buffer.  Counts
    # subsystems exactly once per emission, so a Reaction that fans out
    # to PainBus + ReactionBus shows as one PAIN event (the publisher) +
    # one REACTION event (the typed forward) — both meaningful.
    pain_events_count = 0
    fear_blocks_count = 0
    learn_events_count = 0
    try:
        from maxim.simulation.sim_logger import get_sim_records

        for rec in get_sim_records():
            sub = rec.get("subsystem", "")
            if sub == "PAIN":
                pain_events_count += 1
            elif sub == "BLOCKED":
                fear_blocks_count += 1
            elif sub == "LEARN":
                learn_events_count += 1
    except Exception as e:
        logger.debug("sim_log event count failed: %s", e)

    provider_failures = _provider_failures(llm_router)

    ctx = llm_finish_context or {}
    # S6 apparatus block: the bridge carries the substrate action budget it
    # ran under; None = unbounded. Recorded so report.json is self-auditing
    # about the regime (a budgeted run and an unbounded run must never look
    # identical in the committed artifact — review fold, BLOCKING finding).
    apparatus = {
        "substrate_actions_per_turn": getattr(bridge, "_substrate_actions_per_turn", None),
    }
    return SimulationReport(
        session_id=session_id,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        goal=goal,
        mode=mode,
        apparatus=apparatus,
        ts=started_at,
        provenance=dict(provenance),
        language_model=language_model,
        language_provider=language_provider,
        language_backend_class=language_backend_class,
        language_endpoint=language_endpoint,
        aut_model=aut_model,
        aut_provider=aut_provider,
        aut_backend_class=aut_backend_class,
        aut_endpoint=aut_endpoint,
        duration_s=round(duration_s, 1),
        turns=bridge.turn_count,
        finish_reason=finish_reason,
        total_actions=len(all_actions),
        blocked_actions=len(blocked),
        tool_usage=tool_counts,
        tool_success_rates=tool_rates,
        response_texts=response_texts[:10],  # Cap at 10
        examine_recall_line_count=examine_recall_lines,
        aut_memories_formed=aut_memories,
        aut_causal_links=aut_links,
        aut_nac_summary=nac_summary,
        **costs,
        lane_breakdown=lane_breakdown,
        latency_p50_ms=latency_p50_ms,
        latency_p99_ms=latency_p99_ms,
        lane_metrics_scope=lane_scope,
        lane_metrics_unattributed_calls=unattributed,
        pain_events_count=pain_events_count,
        fear_blocks_count=fear_blocks_count,
        learn_events_count=learn_events_count,
        provider_failures=provider_failures,
        llm_finish_status=str(ctx.get("status", "")),
        llm_finish_reason=str(ctx.get("reason", "")),
        llm_finish_summary=str(ctx.get("summary", "")),
    )


def save_report(
    report: SimulationReport, base_dir: str | None = None, *, before_write: Callable[[], None] | None = None
) -> Path:
    """Persist the full report as JSON to a session directory: the bio telemetry, then ``report.json``.

    ``before_write`` runs between the two, after the session directory's last write other than ``report.json``:
    ``sim_teardown.seal_run`` takes the run's end digest there and re-stamps the report (#1944 PR B5)."""
    if base_dir is None:
        from maxim.utils.paths import sim_reports

        base_dir = str(sim_reports())
    session_dir = Path(base_dir) / report.session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    # Save bio telemetry (Track 3: rich event-level data for research)
    try:
        from maxim.simulation.bio_telemetry import BioTelemetryCollector

        telemetry_path = BioTelemetryCollector().save(session_dir)
        if telemetry_path is not None:
            report.bio_telemetry_path = str(telemetry_path)
    except Exception as e:
        logger.debug("Bio telemetry save failed: %s", e)

    if before_write is not None:
        before_write()
    report_path = session_dir / "report.json"
    from maxim.utils.atomic_io import atomic_write_json
    from maxim.utils.format_version import with_format_version

    atomic_write_json(str(report_path), with_format_version(_record_dict(report)))

    logger.info("Simulation report saved: %s", report_path)
    return report_path


_ACTIONS_JSONL_FORMAT_VERSION = "1.3"
"""actions.jsonl ``_format_version``. Per release_0_9_1.md Stage 0b
("Cross-cutting: persistence schema"), "1.1" added the header line +
``agent_id`` / ``session_id`` / ``entity_class`` per-record fields, a minor
bump from the pre-0b unversioned ("0.x" per CC1) format. "1.2" adds the
per-action credit fields ``rpe`` / ``pain`` / ``nac_failure_booked``: the
console's run history (``console/run_store.py``) reads credit only from a 1.2+
header, so a 1.1 file reads as "credit not recorded" rather than "no credit".
"1.3" (#1227) changes ``agent_id``'s meaning: it is the BOUND identity, and an
action no boundary bound reads ``"unattributed"`` instead of ``null`` (a 1.2
file's ``null`` and a 1.3 file's ``"unattributed"`` mean the same). Readers
comparing the version as a tuple (the console's credit check, 1.2+) are
unaffected. A future change that requires readers to handle a removed field is a major
bump."""


def save_action_log(bridge: Any, base_dir: str, session_id: str) -> Path | None:
    """Save all action records as JSONL for post-hoc analysis.

    **Reader contract (Stage 0b):** the first line is a header record
    carrying ``_format_version`` per CLAUDE.md CC1. Consumers MUST
    skip any line where ``_record_kind == "header"`` before
    interpreting per-action fields. Roy analyzers shipped in 0.9.1+
    already follow this rule; third-party tooling that iterated the
    file assuming every line is a record needs a one-line filter
    update.

    Per-action records carry Stage 0b telemetry fields (``agent_id``,
    ``session_id``, ``entity_class``) populated by
    ``InstrumentedExecutor`` from the bound ``RequestContext`` —
    ``None`` when the context was unbound at execution time (e.g.,
    pre-0b sims, headless API runs) or when ``entity_class`` couldn't
    be derived from tool params.

    Since 1.2 every record also carries ``rpe``, ``pain`` and
    ``nac_failure_booked`` (``None`` where the action carried none).

    Format-version evolution rule: appending optional fields to the
    per-action record is back-compat (existing parsers ignore unknown
    keys); removing or renaming fields requires a major bump.
    """
    session_dir = Path(base_dir) / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    log_path = session_dir / "actions.jsonl"
    try:
        with open(str(log_path), "w", encoding="utf-8") as f:
            # Stage 0b: format-version header (one-line schema marker
            # at the top of the JSONL). Consumers MUST skip lines
            # where _record_kind=="header"; the docstring contract
            # above is the single source of truth.
            header = {
                "_format_version": _ACTIONS_JSONL_FORMAT_VERSION,
                "_record_kind": "header",
                "session_id": session_id,
            }
            f.write(json.dumps(header) + "\n")
            for a in bridge.get_all_actions():
                # Every string is URL-scrubbed (#1404 item 2; owner decision 2026-11-10): a URL keeps only its origin,
                # before the output's cut so a cut cannot split one.
                entry = {
                    "timestamp": a.timestamp,
                    "tool": a.tool_name,
                    "params": _url_scrubbed(a.tool_args),
                    "success": a.result_success,
                    "output": redact_urls(str(a.result_output))[:1000] if a.result_output else None,
                    "error": _url_scrubbed(a.result_error),
                    "blocked": a.blocked,
                    "block_reason": _url_scrubbed(a.block_reason),
                    # Stage 0b telemetry. agent_id is the bound identity, "unattributed"
                    # when no boundary bound one (#1227, format 1.3; None before);
                    # entity_class is None when it couldn't be derived from tool_args.
                    "agent_id": a.agent_id,
                    "session_id": a.session_id,
                    "entity_class": a.entity_class,
                    # 1.2: per-action credit off the executor's ToolOutput stamp.
                    "rpe": a.rpe,
                    "pain": a.pain,
                    "nac_failure_booked": a.nac_failure_booked,
                }
                f.write(json.dumps(entry, default=str) + "\n")
        logger.info("Action log saved: %s (%d records)", log_path, len(bridge.get_all_actions()))
        return log_path
    except Exception as e:
        logger.warning("Failed to save action log: %s", e)
        return None


def save_aut_state(
    *,
    hippocampus: Any | None,
    nac: Any | None,
    base_dir: str,
    session_id: str,
    ec: Any | None = None,
    atl: Any | None = None,
    scn: Any | None = None,
) -> tuple[str, ...]:
    """Persist AUT hippocampus, NAc, EC, ATL and SCN state for post-hoc analysis; returns the stores given that were
    NOT written (``"hippocampus"``, ``"nac"``, ...; empty: all of them landed). A failure is logged and the others
    are still written.

    ``ec``, ``atl`` and ``scn`` are keyword-only with a None default for
    back-compat with existing callers; pass the live instances
    (``memory_hub.ec`` / ``memory_hub.atl`` / ``memory_hub.scn``) to write
    ``aut_ec.json`` / ``aut_atl.json`` / ``aut_scn.json`` alongside the
    hippocampus/NAc dumps. Required for substrate-divergence analyzers
    (``analysis/substrate_diff.py::ec_diff`` and the Roy-5a
    cosine-localization analyzer) that key off persisted EC centroid
    state. Missing args silently skip the corresponding file — same shape
    as hippocampus/NAc handling above.

    ``scn`` carries the oscillator payload (``SCN.dump`` embeds
    ``OscillatorNetwork.to_dict``, incl. ``event_phases``), which is what
    ``scripts/check_oscillator_coldstart.py`` reads. Added 2026-07-28: the
    sim previously persisted every other bio-system EXCEPT SCN, so the
    oscillator's observation density was not inspectable from a completed
    run at all — the transition-based drive-pain fold changed drive
    ``TemporalEvent`` density and there was no artifact to measure it on.
    """
    session_dir = Path(base_dir) / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    stores = (("hippocampus", hippocampus), ("NAc", nac), ("EC", ec), ("ATL", atl), ("SCN", scn))
    saved = {name.lower(): _save_aut_store(name, store, session_dir) for name, store in stores if store is not None}
    return tuple(name for name, ok in saved.items() if not ok)  # every store was attempted


def _save_aut_store(name: str, store: Any, session_dir: Path) -> bool:
    """Save one AUT store as ``aut_<name>.json``; False (logged) when it was not written (#1867: the session's owed
    marker then names it)."""
    path = session_dir / f"aut_{name.lower()}.json"
    try:
        store.save(str(path))
    except StoreOverwriteRefused as e:  # (#939, #971): the run's state is unsaved
        logger.error("AUT %s not saved: %s", name, e)
        return False
    except Exception as e:
        logger.warning("AUT %s not saved to %s: %s", name, path, e)
        return False
    if name == "hippocampus":
        logger.info("AUT hippocampus saved: %s (%d memories)", path, len(store))
    else:
        logger.info("AUT %s saved: %s", name, path)
    return True


def analyze_simulation(
    report: SimulationReport,
    llm_router: Any | None = None,
) -> SimulationReport:
    """Run LLM-powered post-simulation roundup.

    Summarizes outcomes, identifies bugs/issues, and provides recommendations.
    Modifies report in-place with llm_summary, llm_issues_found, llm_recommendations.
    """
    if llm_router is None:
        logger.info("No LLM router available, skipping simulation roundup")
        return report

    from maxim.utils.call_identity import CallRole, role_scope

    from maxim.utils.input_source import derived_scope

    # Build analysis prompt from report data
    prompt = _build_roundup_prompt(report)
    system = (
        "You are a QA analyst reviewing a simulation test run of a robot assistant. "
        "Analyze the results and provide: 1) A concise summary, 2) Any issues or bugs found, "
        "3) Recommendations for improvement. Be specific and actionable."
    )
    request_context = {"agent": "sim_roundup", "lane": "large"}  # "agent" feeds only `component` (#1227)

    try:
        # A function, so the role binds at the call: the roundup is narrator wherever it falls (#1227, I7).
        with derived_scope():  # #1944 PR B2: a derived call (D1)
            with role_scope(CallRole.NARRATOR):
                response = llm_router.generate_json(
                    prompt,
                    system_override=system,
                    temperature=0.2,
                    max_tokens=2048,
                    request_context=request_context,
                )

        if isinstance(response, dict):
            report.llm_summary = str(response.get("summary", ""))
            issues = response.get("issues", response.get("issues_found", []))
            if isinstance(issues, list):
                report.llm_issues_found = [str(i) for i in issues]
            recs = response.get("recommendations", [])
            if isinstance(recs, list):
                report.llm_recommendations = [str(r) for r in recs]
        elif isinstance(response, str):
            report.llm_summary = response

        logger.info(
            "Simulation roundup complete: %d issues, %d recommendations",
            len(report.llm_issues_found),
            len(report.llm_recommendations),
        )

    except Exception as e:
        logger.warning("LLM roundup failed: %s", e)
        report.llm_summary = redact_urls(f"Roundup failed: {e}")  # scrubbed with the report's other fields (#1801)

    return report


def _format_model_routing(
    model: str,
    provider: str,
    backend_class: str,
    endpoint: str,
) -> str:
    """Render a one-line model+routing string for display.

    Picks the most-informative annotation available, in priority order:
    - With backend_class + endpoint: ``"model (BackendClass @ endpoint-host)"``
    - With backend_class only:        ``"model (BackendClass)"``
    - With provider only:             ``"model (via provider)"``
    - Bare model:                     ``"model"``

    Endpoint hostname is extracted from the URL for readability — the
    ``language_endpoint`` field in report.json keeps scheme, host and port
    (``utils/http.py::url_origin``, #997) for analyzer/downstream consumption.
    """
    if not model:
        return ""
    if backend_class and endpoint:
        host = endpoint
        if "://" in host:
            host = host.split("://", 1)[1]
        host = host.split("/", 1)[0]
        return f"{model} ({backend_class} @ {host})"
    if backend_class:
        return f"{model} ({backend_class})"
    if provider:
        return f"{model} (via {provider})"
    return model


def _build_roundup_prompt(report: SimulationReport) -> str:
    """Build the analysis prompt from report data."""
    model_disp = _format_model_routing(
        report.language_model,
        report.language_provider,
        report.language_backend_class,
        report.language_endpoint,
    )
    lines = [
        f"# Simulation Report — {report.goal}",
        f"Mode: {report.mode}",
        f"Model: {model_disp}",
        f"Duration: {report.duration_s}s, Turns: {report.turns}",
        f"Finish reason: {report.finish_reason}",
        "",
        f"## Actions: {report.total_actions} total, {report.blocked_actions} blocked",
        "",
        "Tool usage:",
    ]
    for tool, count in sorted(report.tool_usage.items(), key=lambda x: -x[1]):
        rate = report.tool_success_rates.get(tool, 0)
        lines.append(f"  {tool}: {count} calls, {rate:.0%} success")

    if report.response_texts:
        lines.append("")
        lines.append("## AUT Responses (first 5):")
        for i, text in enumerate(report.response_texts[:5], 1):
            lines.append(f"  {i}. {text[:200]}")

    lines.append("")
    lines.append("## AUT Cognitive State:")
    lines.append(f"  Episodic memories formed: {report.aut_memories_formed}")
    lines.append(f"  Causal links learned: {report.aut_causal_links}")
    if report.aut_nac_summary.get("top_links"):
        lines.append("  Top causal links:")
        for link in report.aut_nac_summary["top_links"][:3]:
            lines.append(
                f"    {link['event']} → {link['outcome']} (conf={link['confidence']}, obs={link['observations']})"
            )

    if report.cost_usd > 0:
        lines.append("")
        lines.append(
            f"## Cost: ${report.cost_usd:.4f} ({report.total_input_tokens} in, {report.total_output_tokens} out)"
        )

    lines.append("")
    lines.append('Respond with JSON: {"summary": "...", "issues": ["..."], "recommendations": ["..."]}')

    return "\n".join(lines)


def print_report(report: SimulationReport, *, session_dir: Path | str | None = None) -> None:
    """Print a human-readable report to stdout via display_summary().

    Args:
        report: The simulation report to render.
        session_dir: Optional path of the saved session directory.  When
            provided, surfaced as the final line so users can locate
            ``report.json`` / ``actions.jsonl`` / ``aut_nac.json`` without
            having to grep startup banners.  Always produced — replaces
            the previously-conditional ``Report saved: ...`` banner that
            only fired on certain code paths.
    """
    from maxim.simulation.sim_logger import display_summary

    model_disp = _format_model_routing(
        report.language_model,
        report.language_provider,
        report.language_backend_class,
        report.language_endpoint,
    )
    lines = [
        f"SIMULATION REPORT — {report.session_id}",
        f"  Goal: {report.goal}",
        f"  Mode: {report.mode}",
        f"  Model: {model_disp}",
        f"  Duration: {report.duration_s}s | Turns: {report.turns}",
        f"  Finish: {report.finish_reason}",
    ]
    if report.aut_model and report.aut_model != report.language_model:
        aut_disp = _format_model_routing(
            report.aut_model,
            report.aut_provider,
            report.aut_backend_class,
            report.aut_endpoint,
        )
        lines.insert(5, f"  AUT model: {aut_disp}")
    if report.llm_finish_status:
        lines.append(f"  Orchestrator status: {report.llm_finish_status}")
        if report.llm_finish_reason:
            lines.append(f"    Reason: {report.llm_finish_reason}")
        if report.llm_finish_summary:
            indented = "\n      ".join(report.llm_finish_summary.splitlines())
            lines.append(f"    Summary:\n      {indented}")
    lines.append(f"  Actions: {report.total_actions} ({report.blocked_actions} blocked)")
    lines.append(f"  AUT Memories: {report.aut_memories_formed} | Causal Links: {report.aut_causal_links}")

    # Bio-system event summary — surfaces what previously only existed in
    # the JSONL trail.  ``learn_events_count`` is the headline count of
    # substrate-weight changes / tier promotions / consolidations that
    # fired during the session.
    bio_parts = []
    if report.learn_events_count > 0:
        bio_parts.append(f"▲ Learn: {report.learn_events_count}")
    if report.pain_events_count > 0:
        bio_parts.append(f"Pain: {report.pain_events_count}")
    if report.fear_blocks_count > 0:
        bio_parts.append(f"Blocked: {report.fear_blocks_count}")
    if bio_parts:
        lines.append("  Bio events: " + " | ".join(bio_parts))

    if report.cost_usd > 0:
        lines.append(
            f"  Cost: ${report.cost_usd:.4f} ({report.total_input_tokens + report.total_output_tokens} tokens)"
        )
    if report.prompt_split_refused or report.stray_frame_markers:  # #1749: a fail-closed guard fired; say so
        lines.append(
            f"  Prompt guards: {report.prompt_split_refused} tool prompt(s) sent uncached (cache split refused), "
            f"{report.stray_frame_markers} stray frame marker(s) neutralized"
        )
    if report.backend_unclassified_errors:  # #1749: the router's safety net caught an untyped backend error
        lines.append(
            f"  Backend errors outside the typed taxonomy: {report.backend_unclassified_errors} (a gap to file)"
        )

    # Latency summary — only show when at least one LLM call completed.
    if report.latency_p50_ms > 0:
        lines.append(f"  Latency: p50={report.latency_p50_ms:.0f}ms, p99={report.latency_p99_ms:.0f}ms")
        if report.lane_breakdown:
            for lane, snap in sorted(report.lane_breakdown.items()):
                jobs = int(snap.get("jobs_completed", 0) or 0)
                if jobs == 0:
                    continue
                p50 = float(snap.get("p50_latency_ms", 0) or 0)
                p99 = float(snap.get("p99_latency_ms", 0) or 0)
                fail = int(snap.get("jobs_failed", 0) or 0)
                fail_str = f", {fail} failed" if fail > 0 else ""
                lines.append(f"    {lane}: {jobs} calls, p50={p50:.0f}ms, p99={p99:.0f}ms{fail_str}")

    # Top causal links — already computed for the LLM analysis prompt
    # but never surfaced to the user before.
    top_links = report.aut_nac_summary.get("top_links", []) if report.aut_nac_summary else []
    if top_links:
        lines.append("")
        lines.append("  Top Causal Links:")
        for link in top_links[:5]:
            lines.append(
                f"    {link.get('event', '?')} → {link.get('outcome', '?')} "
                f"(conf={link.get('confidence', 0):.2f}, obs={link.get('observations', 0)})"
            )

    # Provider failures — silenced/cooled-down providers that the user
    # might want to know about (auth rejected, model missing, overloaded).
    if report.provider_failures:
        lines.append("")
        lines.append("  Provider Failures:")
        for provider, info in sorted(report.provider_failures.items()):
            errs = info.get("consecutive_errors", 0)
            last = info.get("last_error", "")
            cooldown = info.get("backoff_remaining_s", 0)
            cooldown_str = f", cooldown={cooldown:.0f}s" if cooldown > 0 else ""
            lines.append(f"    {provider}: {errs} errors, last={last!r}{cooldown_str}")

    if report.tool_usage:
        lines.append("")
        lines.append("  Tool Usage:")
        for tool, count in sorted(report.tool_usage.items(), key=lambda x: -x[1]):
            rate = report.tool_success_rates.get(tool, 0)
            lines.append(f"    {tool}: {count} calls ({rate:.0%} success)")

    if report.llm_summary:
        lines.append("")
        lines.append("  LLM Analysis:")
        lines.append(f"    {report.llm_summary}")

    if report.llm_issues_found:
        lines.append("")
        lines.append(f"  Issues Found ({len(report.llm_issues_found)}):")
        for issue in report.llm_issues_found:
            lines.append(f"    - {issue}")

    if report.llm_recommendations:
        lines.append("")
        lines.append(f"  Recommendations ({len(report.llm_recommendations)}):")
        for rec in report.llm_recommendations:
            lines.append(f"    - {rec}")

    # Always surface the saved session location so users can find the
    # full report.json / actions.jsonl / aut_nac.json artifacts without
    # having to grep startup banners.
    if session_dir is not None:
        lines.append("")
        lines.append(f"  Session: {session_dir}")

    display_summary(lines)


def emit_report_json(report: SimulationReport, path: str = "-") -> None:
    """Emit the full report as JSON for CI / grading pipelines.

    Args:
        report: Report to serialize.
        path: Destination — ``"-"`` writes to stdout, otherwise treated as
            a file path that will be created with parents.

    File writes are atomic (write-temp + rename) per the project
    persistence convention and carry ``_format_version`` per the CC1
    invariant so downstream consumers can detect schema drift.
    """
    from maxim.utils.format_version import with_format_version

    payload_dict = with_format_version(_record_dict(report))
    payload = json.dumps(payload_dict, default=str, indent=2)
    if path in ("-", ""):
        print(payload)
        return
    out = Path(path)
    if out.is_dir():
        raise IsADirectoryError(f"emit_report_json: path is a directory: {out!s}. Pass a file path or '-' for stdout.")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write — write to a sibling temp file, then os.replace so a
    # mid-write crash leaves the previous file intact instead of a
    # truncated half-JSON the CI pipeline cannot parse.
    from maxim.utils.atomic_io import atomic_write_text

    atomic_write_text(str(out), payload)
