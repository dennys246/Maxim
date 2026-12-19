from __future__ import annotations

import contextvars
import errno
import functools
import logging
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any, ParamSpec, TypeVar

from maxim.agents.llm_types import LLMAttemptState
from maxim.modes.definitions import DEFAULT_RUN_MODE
from maxim.runtime import heartbeat as _heartbeat  # module-level: imported before any run, looked up per call
from maxim.utils.atomic_io import atomic_write_json
from maxim.utils.paths import loop_state_dir

from maxim.utils.logging import log_swallowed_exception

logger = logging.getLogger(__name__)


# A tool or param name the replan prompt may print: one identifier-like token, no whitespace or markup. Both come from
# the model's tool call unchecked and persist across runs, so a name outside it is dropped, never printed (#845 item 1).
# This guard, _extract_episode_actions and _episode_attempt_summary serve only _build_replan_context, which is Dormant
# since 2026-12-10 (owner decision D7, 2026-12-10 path-to-1.4.0 review); they are Dormant with it.
_PROMPT_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,127}")


def _prompt_safe_name(name: Any) -> bool:
    return isinstance(name, str) and _PROMPT_SAFE_NAME.fullmatch(name) is not None


def _extract_episode_actions(episode: Any) -> list[dict]:
    """The failed action a recalled record holds, for B4's prior-attempt comparison (#845 item 1).

    ``Hippocampus.recall`` returns ``EpisodicMemory`` and ``CompressedMemory`` records, each one loop cycle, so an
    attempt holds at most one action. Both kinds answer ``tool_name`` and ``success`` on the type (#991, #995); a full
    episode also keeps its params (``action.tool_params``), a compressed one does not (``{}``). Only a FAILED attempt
    (``success is False``) is returned: the prompt section says "ALL FAILED", and a success or a record that is no
    action outcome (``None``, #843) is not one. Empty when the record names no tool.
    A reflexion record (``tool_pain_bridge``) is also stored failed with the tool name as its goal, so a goal string
    equal to a tool name would count a reflection as an attempt.

    The tool name and param keys reach the prompt, and both are the model's unchecked tool-call text stored across
    runs, so a record whose tool name is not a plain identifier is skipped and a param whose key is not one is dropped.

    It used to read ``episode.content`` and ``metadata["plan_actions"]``, which no real record carries, so the
    section never rendered outside tests whose fake episodes had a ``.content`` dict.
    """
    from maxim.memory.types import record_success

    if record_success(episode) is not False:
        return []
    tool_name = getattr(episode, "tool_name", "")
    if not _prompt_safe_name(tool_name):
        if isinstance(tool_name, str) and tool_name:
            logger.info(
                "replan: skipped a failed attempt whose tool name is not a plain identifier (%d chars)", len(tool_name)
            )
        return []
    params = getattr(getattr(episode, "action", None), "tool_params", None)
    safe = {k: v for k, v in params.items() if _prompt_safe_name(k)} if isinstance(params, dict) else {}
    return [{"tool_name": tool_name, "params": safe}]


def _episode_attempt_summary(episode: Any, actions: list[dict]) -> str:
    """One line naming a recalled failed attempt for the replan prompt: its action signature (tool and param NAMES,
    ``structural_diff.action_signature``) and how long ago it ran, which tell two attempts with one tool apart.
    Deliberately not the stored error, result or param VALUES: that is stored, cross-run text that can carry a
    tool's untrusted output into the prompt (#845 item 1)."""
    from maxim.planning.structural_diff import action_signature

    signature = ", ".join(action_signature(a) for a in actions) or "an action"
    ts = getattr(episode, "timestamp", None)
    if isinstance(ts, (int, float)) and math.isfinite(ts) and ts > 0:
        return f"{signature} failed {max(0, int(time.time() - ts))}s ago"
    return f"{signature} failed"


# ── the loop's runtime-state file (#1264, D15): ONE path builder, under the data home, one file per run ──


class StatePathCollision(FileExistsError):
    """Two loop runs resolved to one runtime-state file (#1264). Raised at the claim, before the first write, so a
    second loop never overwrites the first's state; ``_persist_state_json``'s best-effort handler never sees it. A
    backstop: with a random token per run it is not an expected path. ``errno`` is EEXIST and ``filename`` the path."""


_UNSAFE_SEGMENT_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_DOT_RUNS = re.compile(r"\.{2,}")


# Moved verbatim from runtime/tool_dispatch.py (B2 prerequisite 1, after 1.3.6 slice 6): loop_controller needs them,
# and importing tool_dispatch pulled its bio imports (#1150) into every loop leaf's closure.
def safe_agent_name(agent: Any) -> str:
    """Extract a filesystem-safe agent name from an agent object."""
    raw = None
    try:
        raw = getattr(agent, "state_name", None) or getattr(agent, "agent_name", None) or getattr(agent, "name", None)
    except (AttributeError, TypeError) as e:
        log_swallowed_exception(e, operation="get_agent_name")
        raw = None
    if not raw:
        raw = type(agent).__name__
    name = str(raw).strip() or "agent"
    name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
    return name.strip("._-") or "agent"


def tool_to_run(executor: Any, tool_name: str) -> Any:
    """The registered tool a call to ``tool_name`` would RUN, resolved through the executor's one alias resolver (a
    ``reflect`` runs as ``think``), or ``None``. Its class declarations (``untrusted_output``, ``ends_run``) are read
    off this tool, never off the proposed name."""
    resolve = getattr(executor, "resolve_tool_name", None)
    registry = getattr(executor, "registry", None)
    ran = resolve(tool_name) if callable(resolve) else tool_name
    find = getattr(registry, "find", None)
    return find(ran) if callable(find) else None


def _run_id_segment(run_id: str) -> str:
    """The run id as one safe filename segment, in the style of ``safe_agent_name`` (above): any character
    outside ``[A-Za-z0-9._-]`` becomes ``_``, and a run of dots or a leading dot becomes underscores, so no run id
    can name a path outside the runtime directory. Only the FILENAME uses it; the raw run id is the one in the file's
    meta and everywhere else (the hippocampus and the bio-integration records persist it)."""
    segment = _UNSAFE_SEGMENT_CHARS.sub("_", str(run_id))
    segment = _DOT_RUNS.sub(lambda m: "_" * len(m.group()), segment)
    if segment.startswith("."):
        segment = "_" + segment[1:]
    return segment or "_"


def _state_token() -> str:
    """The per-run unique part of a state file's name: 48 random bits, so loops started in the same second (and
    with the same agent name and run id) never share a file."""
    return uuid.uuid4().hex[:12]


def loop_state_path(agent_name: str, run_id: str, *, root: str | os.PathLike[str] | None = None) -> str:
    """THE path of one loop run's runtime-state file (#1264; closes D15's CWD-relative half):
    ``<root or data home>/runtime_state/<agent_name>/state_<run_id segment>_<token>.json``.

    The directory is ``utils/paths.loop_state_dir`` (the data home is ``MAXIM_DATA_HOME``, else ``~/.maxim``; never
    the working directory). ``root`` is a data-home-shaped root (``run_agentic_loop(state_home=...)``: a sim's
    sandbox, a harness AUT's own home). ``agent_name`` is ``safe_agent_name(agent)``; the run id is
    unchanged and only its filename segment is sanitised (``_run_id_segment``); the token makes the name unique per
    call. Builds the path only: ``claim_state_path`` is what reserves it for a run."""
    name = f"state_{_run_id_segment(run_id)}_{_state_token()}.json"
    return str(loop_state_dir(agent_name, root=root) / name)


def claim_state_path(agent_name: str, run_id: str, *, root: str | os.PathLike[str] | None = None) -> str:
    """Build a run's state path (``loop_state_path``) and reserve it by EXCLUSIVE create of an empty file, which the
    first persist then replaces atomically (owner decisions 2026-11-16, option A).

    Only a file already there aborts the run: ``StatePathCollision``, so two runs that still resolve to one file
    never overwrite each other. Any other ``OSError`` (permissions, a full or read-only disk, a directory that cannot
    be made) is reported in the Stage-1 form and the run goes on with the path unclaimed, as before #1264: its
    persists then fail and are reported by ``_persist_state_json``."""
    path = loop_state_path(agent_name, run_id, root=root)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        msg = f"runtime-state file already belongs to another loop run (#1264): {path}"
        raise StatePathCollision(errno.EEXIST, msg, path) from None
    except OSError:
        log_swallowed_exception(site="loop_state.py:claim_state_path")  # the run continues; its persists report too
        return path
    os.close(fd)
    return path


def _drop_empty_placeholder(path: str) -> None:
    """After the first persist: a claim placeholder still at 0 bytes means that persist failed (and was reported);
    remove it so no empty, unversioned state file is left behind."""
    try:
        if os.path.getsize(path) != 0:
            return
        os.unlink(path)
    except FileNotFoundError:
        return  # never claimed (the claim was reported) or already gone: nothing is left behind
    except OSError:
        log_swallowed_exception(site="loop_state.py:_drop_empty_placeholder")
        return
    logger.warning("first state persist failed; removed the empty state-file placeholder %s (#1264)", path)


def start_run_state(
    state: Any, agent_name: str, run_id: str | None, *, root: str | os.PathLike[str] | None = None
) -> tuple[str, str]:
    """A loop run's state-file start: default the run id (a timestamp, as ever), claim the run's own state path
    (under ``root``, else the data home) and persist the state there once. Returns ``(run_id, state_path)``. Shared
    by ``agent_loop.run_agent_loop`` and ``loop_setup.build_loop_run``; a ``StatePathCollision`` propagates to the
    caller (the run does not start)."""
    run_id = run_id or time.strftime("%Y-%m-%d_%H%M%S")
    state_path = claim_state_path(agent_name, run_id, root=root)
    _persist_state_json(state, state_path, meta={"run_id": run_id, "agent_name": agent_name})
    _drop_empty_placeholder(state_path)
    return run_id, state_path


def _persist_state_json(state: Any, path: str, *, meta: dict[str, Any]) -> None:
    try:
        if hasattr(state, "save_json") and callable(getattr(state, "save_json")):
            try:
                state.save_json(path, meta=meta)
            except TypeError:
                state.save_json(path)
            return
        if hasattr(state, "snapshot") and callable(getattr(state, "snapshot")):
            snap = state.snapshot()
        else:
            snap = {"state": repr(state)}
        from maxim.utils.format_version import with_format_version

        abs_path = os.path.abspath(path)
        atomic_write_json(abs_path, with_format_version({"saved_at": time.time(), **meta, **snap}))
    except Exception:
        log_swallowed_exception()  # state persistence is best-effort, but a failure is reported (#1134)


def _get_failure_strategy(intent: dict, action: dict) -> str:
    """Extract failure strategy from intent/action metadata."""
    if isinstance(intent, dict):
        strategy = intent.get("on_failure", "")
        if strategy:
            return str(strategy).lower()
        sub_goals = intent.get("sub_goals", [])
        for sg in sub_goals:
            if isinstance(sg, dict) and sg.get("tool_name") == action.get("tool_name"):
                return str(sg.get("on_failure", "")).lower()
    return ""


def _get_plan_depth(decision: dict) -> int:
    """Extract current plan depth from decision metadata."""
    plan = decision.get("plan")
    if plan is not None and hasattr(plan, "depth"):
        return plan.depth
    return 0


def _build_replan_context(
    intent: dict,
    action: dict,
    result: Any,
    state: Any,
    *,
    hippocampus: Any = None,
) -> Any:
    """Build a ReplanContext from failure information.

    Dormant since 2026-12-10: no CLI or sim run reaches this path (owner decision D7 of the 2026-12-10 path-to-1.4.0
    review, #845). Its one caller is the public legacy ``agent_loop.run_agent_loop``, and the prior-attempt section
    renders only when that loop's ``memory`` returns failed episodes, which in practice means a Hippocampus. #845
    item 1's fix here is a capability, and release-gate item ``845.item1`` is retired rather than evidenced. Build
    nothing new on this path. Resurrecting it means first wiring a replan context into ``run_agentic_loop``, the loop
    runs actually take, and re-gating the item there.

    The ``hippocampus`` parameter enables B4 prior-attempt retrieval:
    when provided, episodes matching the current goal are retrieved
    and their action sequences are included as ``prior_attempt_actions``
    so the LLM can avoid repeating failed strategies.
    """
    from maxim.planning.plan_document import Phase, PhaseStatus, ReplanContext

    goal_str = str(intent.get("goal", ""))

    # Build a stub Phase so ReplanContext.to_llm_prompt_section works
    # (previously passed a raw string which would crash on .description access).
    stub_phase = Phase(
        id="replan_stub",
        description=goal_str,
        status=PhaseStatus.FAILED,
        plan_id="",
    )

    # B4: retrieve prior plan attempts for the same goal
    prior_attempt_actions: list[list[dict]] = []
    prior_attempt_summaries: list[str] = []
    if hippocampus is not None:
        try:
            # Failed records only, at the source (#845 item 1 review): filtering after a limit-10 recall let ten newer
            # successes crowd out every failure, and recall touches what it returns. _extract_episode_actions keeps
            # its own success check as the backstop.
            prior_episodes = hippocampus.recall(goal=goal_str, success=False, limit=10)
            rendered: list[Any] = []
            for ep in prior_episodes:
                ep_actions = _extract_episode_actions(ep)
                if ep_actions:
                    prior_attempt_actions.append(ep_actions)
                    prior_attempt_summaries.append(_episode_attempt_summary(ep, ep_actions))
                    rendered.append(ep)
        except Exception:
            log_swallowed_exception()  # B4 prior-attempt retrieval is best-effort (#1134)
        else:
            from maxim.memory.layer import activate_after_use

            # Only episodes that reach the replan prompt count as used (memory-strength Phase 1).
            activate_after_use(hippocampus, (ep.id for ep in rendered), source="replan")

    return ReplanContext(
        failed_phase=stub_phase,
        failure_reason=str(getattr(result, "error", "unknown")),
        failure_type=str(getattr(result, "error_kind", "unknown")),
        attempted_sub_goals=[
            {
                "description": goal_str,
                "tool_name": str(action.get("tool_name", "")),
                "params": action.get("params", {}),
                "result": str(getattr(result, "output", ""))[:200],
                "error": str(getattr(result, "error", "")),
            }
        ],
        attempted_tools=[str(action.get("tool_name", ""))],
        completed_phases=[],
        preserved_results={},
        remaining_phases=[],
        original_objective=goal_str,
        energy_remaining={},
        prior_attempt_actions=prior_attempt_actions,
        prior_attempt_summaries=prior_attempt_summaries,
    )


# ── the loop's mode (#963): ONE operational-mode reader, and the run mode for lifecycle only ──
# ``scripts/lint_loop_mode_reads.py`` (CI) holds every other read of the mode in the loop's modules to these.


def run_mode(state: Any) -> str | None:
    """The loop state's RUN mode, raw: ``state.data["mode"]`` when it is a non-empty string, else None.

    NOT the operational mode: a capability decision, or anything the model is shown, reads ``operational_mode``.
    The run mode serves the lifecycle reads only (``shutdown_requested``, ``seed_runtime_run_mode``) and the loop's
    mode source (``loop_setup._prepare_executor``), which the executor normalises."""
    mode = state.data.get("mode")
    return mode if isinstance(mode, str) and mode else None


def shutdown_requested(state: Any) -> bool:
    """The ``"shutdown"`` run-mode sentinel: the loop stops at its next pass (``loop_gates.pre_tick_gate``)."""
    return run_mode(state) == "shutdown"


def seed_runtime_run_mode(state: Any) -> None:
    """Copy the run mode into ``state.data["maxim_runtime"]["mode"]`` unless one is already there (the PerceptionAgent
    -> MemoryAgent -> ExecAgent run-mode axis: sleep, reflection; #963 Q5 keeps it on the RUN mode)."""
    runtime = state.data.get("maxim_runtime")
    mode = run_mode(state)
    if isinstance(runtime, dict) and mode is not None and "mode" not in runtime:
        runtime["mode"] = mode


def operational_mode(executor: Any, state: Any) -> str:
    """THE operational mode of the loop (#963): what the prompt roster, the context prompt, the Default Network,
    a tool's follow-up (its type and mode), the audit and the minimal context read -- the same value dispatch
    enforces, because both come from ``Executor.effective_operational_mode()`` (the operator's grant, else the
    loop's run mode through its mode source, never empty). With no executor, or one with neither a grant nor a mode
    source, it is the run mode, else ``DEFAULT_RUN_MODE`` (``observe``).

    The grant is a FLOOR as well as a ceiling (#922): it replaces the run mode whether it lowers the capability
    (``--operational-mode passive`` over a ``live`` run) or raises it (``active`` over ``observe``).

    Call it per use; never cache it (on ``ctrl`` or anywhere): the grant and the run mode can change between ticks.
    Raises ``TypeError`` when the executor gives anything but a string or None (a stand-in executor must be
    ``spec=Executor`` and say what it returns)."""
    mode = executor.effective_operational_mode() if executor is not None else None
    if mode is None:
        return run_mode(state) or DEFAULT_RUN_MODE
    if not isinstance(mode, str):
        raise TypeError(f"effective_operational_mode() returned {type(mode).__name__}, not str or None")
    return mode


def _advertisable_tools(tools: Any, executor: Any | None, autonomy_controller: Any | None) -> list[str]:
    """The tools the model may be shown: only what will be let through.

    A hard allow/deny list (``tools.allow``/``tools.deny``) used to gate at dispatch only, so the model kept
    seeing, and choosing, tools that could only ever answer with a denial (bugs ledger D82): ``executor.permits``.
    An autonomy hard forbid is the same class (#1412, Console Talk offered ``bash`` and then refused it):
    ``AutonomyController.forbids_tool``, the static ``SafetyConstraints.forbidden_tools``, never the moment's pause.
    """
    return [
        t
        for t in tools
        if (executor is None or executor.permits(t))
        and (autonomy_controller is None or not autonomy_controller.forbids_tool(t))
    ]


def tool_description_overlay(executor: Any) -> Mapping[str, Mapping[str, Any]]:
    """The run's own tool descriptions, layered over ``modes.definitions.TOOL_DESCRIPTIONS`` (#1260).

    The agent's registry carries them: ``ToolRegistry.tool_descriptions()`` none, the narrator's
    ``SimToolRegistry.tool_descriptions()`` its own entries; never the process-global dict, which the AUT running
    beside the narrator reads too. Resolved ONCE, by ``loop_setup.build_loop_run`` (``LoopRun.tool_overlay``), and
    handed to both readers: the prompt's tool section (``loop_request._describe_tools_for_prompt``) and a tool's
    follow-up type (``tool_dispatch.execute_and_learn`` -> ``get_tool_followup_type``). One read serves the run:
    the registries return module constants, except the narrator's entries for tools that define ``prompt_entry()``
    (``set_entity_sensor``, ``damage_component``), which each tool builds from the AUT's body when the read happens
    (#1123). No executor has no overlay. A registry without the method raises
    ``AttributeError``, and one returning a non-mapping a ``TypeError``: the run fails at setup, before any action."""
    if executor is None:
        return {}
    overlay = executor.registry.tool_descriptions()
    if not isinstance(overlay, Mapping):
        raise TypeError(f"registry.tool_descriptions() must return a Mapping, got {type(overlay).__name__}")
    return overlay


# ── the loop's wake predicates (1.3.2 slice 2): read by loop_gates.pre_tick_gate AND by the loop body ──


def _substrate_tick_due(aut_mode: str, ctrl: Any, llm_submit_interval: float) -> bool:
    """Is the substrate-primary branch due to propose? (Its OWN wake source.)

    Substrate-primary is a SENSOR-driven mode: it proposes from the sensed world
    (synced into the body), never from text percepts, so the percept/event queue is
    not its wake source — its submit cadence is. Without this term a live bridge that
    emits no chat/death events left the loop idling after step 0 (Exp 60, 2026-09-16:
    120 probe windows, ONE substrate tick each; the fake bridge's periodic "wind
    shifts" event masked it offline and produced the "one tick per five snapshots"
    cadence). Scope: the Minecraft HARNESS path passes no LLM worker; the orchestrator
    does construct one for substrate-primary runs, where ``_submitted_recently`` wakes
    the loop every iteration by accident (left as-is — NAc decay runs per non-idle
    iteration, so changing it would change what Exp 56/57 re-runs measure). The same
    predicate gates the substrate branch itself — ONE site, no drift.
    Guard: tests/unit/test_substrate_primary_wake.py (RED on the pre-fix loop).
    """
    return (
        aut_mode == "substrate-primary"
        and ctrl.pending_proposal is None
        and (time.time() - ctrl.last_llm_submit_time) > llm_submit_interval
    )


_ACTIVE_PLANNING_ATTEMPT_STATES = frozenset(
    {
        LLMAttemptState.PENDING,
        LLMAttemptState.RUNNING,
        LLMAttemptState.COMPLETED,
    }
)


def _planning_attempt_is_active(state: LLMAttemptState) -> bool:
    """Whether the exact worker job can still publish a proposal.

    ``COMPLETED`` remains active until the loop consumes the queued result.
    That closes the provider-return/result-publication race without guessing
    how many control-loop ticks response parsing should take.
    """
    return state in _ACTIVE_PLANNING_ATTEMPT_STATES


# ── loop liveness: what the heartbeat's stall rule reads (#1268 dormant producer 1) ──────────────────────────────

_P = ParamSpec("_P")
_R = TypeVar("_R")


class LoopLiveness:
    """One RUN's liveness: the LLM worker its planning turns go through, noted by ``pre_tick_gate`` each tick. A stall
    is a planning turn stuck past the threshold (owner decision 2026-10-14), so a run is "planning" while its worker
    has an attempt outstanding and "idle" otherwise: waiting for a human, running a tool or perceiving never counts."""

    __slots__ = ("worker",)

    def __init__(self) -> None:
        self.worker: Any = None


_LIVE: dict[int, LoopLiveness] = {}  # keyed per RUN (id of its entry): several loops share one process
_LIVE_LOCK = threading.Lock()
_CURRENT: contextvars.ContextVar[LoopLiveness | None] = contextvars.ContextVar("maxim_loop_liveness", default=None)
_LIVENESS_WRAPPED: set[Callable[..., Any]] = set()  # the decorated functions, for the structural tests


def current_liveness() -> LoopLiveness | None:
    """The liveness entry of the run executing in this context, or None outside a run."""
    return _CURRENT.get()


def _outstanding_s(worker: Any) -> float | None:
    try:
        age = worker.outstanding_attempt_s() if worker is not None else None
    except Exception:  # a worker the hook cannot read is no evidence of a stall
        log_swallowed_exception(site="loop_state.py:_outstanding_s")
        return None
    return age if isinstance(age, (int, float)) else None


def _loop_state_snapshot() -> dict[str, Any] | None:
    """The heartbeat's loop-state hook: the longest-outstanding planning turn over every live run, or None when no
    run is registered. ``outstanding_s`` is that turn's age; an idle snapshot reports 0.0."""
    with _LIVE_LOCK:
        workers = [e.worker for e in _LIVE.values()]
    if not workers:
        return None
    ages = [age for w in workers if (age := _outstanding_s(w)) is not None]
    if not ages:
        return {"state": "idle", "outstanding_s": 0.0, "loops": len(workers)}
    return {"state": "planning", "outstanding_s": max(ages), "loops": len(workers)}


def _set_hook(on: bool) -> None:
    """Called under ``_LIVE_LOCK`` so a register and the last unregister cannot interleave."""
    _heartbeat.get_heartbeat_monitor().set_loop_state_hook(_loop_state_snapshot if on else None)


def loop_liveness_scope(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorates ``run_agentic_loop``: one liveness entry per run, registered with the process heartbeat monitor and
    cleared in a ``finally`` (the loop has no ``finally`` of its own, and eight callers). The hook stays set while any
    run is alive and is cleared with the last, so an idle server never reports a stale loop as stalled."""

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        live = LoopLiveness()
        token = _CURRENT.set(live)
        with _LIVE_LOCK:
            _LIVE[id(live)] = live
            if len(_LIVE) == 1:
                _set_hook(True)
        try:
            return fn(*args, **kwargs)
        finally:
            with _LIVE_LOCK:
                _LIVE.pop(id(live), None)
                if not _LIVE:
                    _set_hook(False)
            _CURRENT.reset(token)

    _LIVENESS_WRAPPED.add(wrapper)
    return wrapper


def notes_loop_worker(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorates ``pre_tick_gate``: each tick records the run's ``llm_worker`` (keyword-only there), so the hook reads
    the planning attempt of the worker the run actually uses."""

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        live = _CURRENT.get()
        if live is not None:
            live.worker = kwargs.get("llm_worker")
        return fn(*args, **kwargs)

    _LIVENESS_WRAPPED.add(wrapper)
    return wrapper


def no_person_to_ask() -> bool:
    """True when no person can answer a gating prompt: the run is non-interactive (``--interactive false``, the
    sim logger's ``InteractiveMode.OFF``). Its approvals are then the MACHINE auto-approve (a clean sim's only,
    #1944), and its timeout retries the loop's own "yes" (#1185). Delegates to the one copy,
    ``interactive/prompts.py::no_person_to_ask`` (#1944)."""
    from maxim.interactive.prompts import no_person_to_ask as _no_person_to_ask

    return _no_person_to_ask()


def typed_channel_attached() -> bool:
    """True when a person can TYPE an answer to a gating prompt (#1729, owner decision 4): the run is interactive
    (``no_person_to_ask`` is False) AND an interactive stdin (a TTY) or a display is attached. Interactive mode
    left on in a headless run is not a typed channel. The voice ceiling's confirm is refused at once without one
    (``loop_execute.gate_voice_confirm``), never parked and never answered by the loop's auto-yes. Its TTY half is
    ``interactive/prompts.py::typed_at_terminal``, the one "a person typed this" predicate (#1944)."""
    from maxim.interactive.prompts import typed_at_terminal
    from maxim.simulation.sim_logger import get_active_display

    if no_person_to_ask():
        return False
    if get_active_display() is not None:
        return True
    return typed_at_terminal()


def speak_gate_message(executor: Any, text: str) -> None:
    """Say ``text`` to the person through the speech path a reply uses (#1729, O2): the run's ``respond`` tool with
    ``speak=True`` (shown on the CLI, spoken where TTS is on). A failure to say it is reported, never raised: the
    refusal or the parked prompt it announces already stands.

    The tool's own ``run()`` is called, NOT ``executor.execute`` (delta round 1): a gate message is the loop talking,
    not an action the agent chose, so it must not reach the dispatch stack, where it would book a positive NAc
    ``respond`` outcome through the tool-pain bridge's ``record_tool_start``/``record_tool_complete`` and, in a sim,
    write an AUT ``ActionRecord`` to the action sink, both measurements of a turn that never happened. The run's
    ToolPolicy permission check is skipped with it, on purpose: a policy that denies the agent ``respond`` still lets
    the loop tell the person why their request was refused (the text is the system's own)."""
    respond = tool_to_run(executor, "respond")
    if respond is None or not callable(getattr(respond, "run", None)):
        logger.warning("No respond tool is registered: the gate message was not said: %s", text)
        return
    try:
        result = respond.run(message=text, speak=True, output_type="cli")
    except Exception:
        log_swallowed_exception(site="loop_state.py:speak_gate_message")
        return
    if getattr(result, "success", True) is False:
        logger.warning("The gate message was not said (%s): %s", getattr(result, "error", None), text)
