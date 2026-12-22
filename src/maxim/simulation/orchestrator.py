"""Simulation orchestrator — boots and manages two-agent simulation mode.

Manages three threads:
- Thread 1 (AUT): The agent-under-test runs its full agentic loop
- Thread 2 (Orchestrator): A second agent drives the AUT via simulation tools
- Main thread (stdin): Routes user commands to the orchestrator

The orchestrator and AUT share a single LLMRouter instance to avoid
double model loading. The bridge (ConversationalSource + RecordingSink)
provides the thread-safe communication channel.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from maxim.simulation.operator_input import start_operator_input
from maxim.simulation.sim_abort import current_setup_abort, setup_abort_guarded, setup_refusals
from maxim.simulation.tty_stdin import read_post_sim_goal_raw
from maxim.exceptions import SECURITY_REFUSALS, SandboxUnavailable, StopStillPending
from maxim.utils.cancellation import current_stop


logger = logging.getLogger(__name__)

# Extracted to sim_types.py
from maxim.simulation.report import capture_start_provenance  # noqa: E402
from maxim.simulation.sim_teardown import (  # noqa: E402
    CLEANUP_SANDBOX,
    END_IMAGINATION_SESSION,
    RELEASE_SESSION_SINK,
    RELEASE_START_PROVENANCE,
    RESET_LLM_CANCELLATION,
    RESTORE_ADOPTED_LEASE,
    SHUT_DOWN_AUT_INSTANCE,
    SHUT_DOWN_ORCH_INSTANCE,
    STOP_LLM_WORKER,
    STOP_PLAN_THREADS,
    STOP_SIM_LOGGING,
    STOP_SPINNER,
    TEAR_DOWN_SUB_SIMULATION,
    UNSUBSCRIBE_DN_PAIN_BRIDGE,
    SimTail,
    _stop_by_operator,
    end_run,
    finish_run,
    generative_for_new_goal,
    save_session_aut_state,
)
from maxim.simulation.sim_types import (  # noqa: E402
    SimulationResult,
    read_resume_report_at as _read_resume_report_at,
    build_resume_prompt as _build_resume_prompt,
    build_kickoff_prompt as _build_kickoff_prompt,
    narrator_tools_block as _narrator_tools_block,
)


def _setup_sim_sandbox(
    *,
    backend: str = "auto",
    image: str = "python:3.12-slim",
    network: str = "none",
    populate: bool = True,
    announce: bool = False,
    pain_bus: Any | None = None,
) -> tuple[Any, str, Any]:
    """Build the AUT pain bus + sandbox for a simulation run.

    This helper exists to make the ordering contract explicit and
    testable — the pain bus MUST be created before the sandbox so
    PainTriggerLayer can route signals through it. A previous bug
    referenced ``aut_pain_bus`` before it was defined (silently
    caught by a broad try/except), disabling the sandbox entirely
    for weeks.

    Args:
        backend: "auto" (prefer Docker), "docker" (require Docker),
            or "tmpdir" (force host-side).
        image: Docker image name for the Docker backend.
        network: Container network mode ("none" / "bridge" / "host").
        populate: Whether to populate honeypot environment files.
        announce: If True, print a visible one-liner to stderr
            showing the selected backend.
        pain_bus: Pre-built PainBus to route sandbox pain through
            (HANDLE seam a: a persistent agent's own bus, which already
            carries its hippocampus/NAc learners). When ``None`` (all
            existing callers), a learner-less bus is built here and
            ``build_bio_stack`` attaches learners later.

    Returns:
        (sim_sandbox, sandbox_root, aut_pain_bus). Only ``aut_pain_bus``
        may be ``None`` (its early build failed, logged at WARNING).

    Raises:
        SandboxUnavailable: the sandbox could not be built, or has no
            workspace root (#1596). The run refuses to start rather than
            run unsandboxed; a half-built sandbox is cleaned up first.
        SECURITY_REFUSALS: re-raised as they are (e.g. ``--sandbox
            docker`` refused offline, #1315 item 10b).
    """
    # Build the pain bus first — the sandbox's PainTriggerLayer needs it.
    # The bus is intentionally created without learners here; build_bio_stack
    # later attaches them via build_pain_bus(bus=aut_pain_bus, ...).
    # HANDLE seam (a): an injected persistent agent supplies its OWN bus so
    # sandbox pain lands on the bus its learners are already subscribed to —
    # building a second bus here would silently orphan those signals.
    aut_pain_bus: Any = pain_bus
    if aut_pain_bus is None:
        try:
            from maxim.proprioception.pain_bus import build_pain_bus

            aut_pain_bus = build_pain_bus(hippocampus=None, nac=None)
        except Exception as e:
            # WARNING (#1858): the sandbox runs without a bus; the AUT takes the bus its stack builds instead
            logger.warning("AUT PainBus early build failed; the sandbox gets none, the AUT the stack's own: %s", e)

    sim_sandbox = None
    sandbox_root: str | None = None
    try:
        from maxim.agents.autonomy import AutonomyLevel as _AL
        from maxim.simulation.sandbox import (
            ContainerPermissions,
            DockerSandbox,
            TmpdirSandbox,
            create_sandbox,
            permissions_for_autonomy,
        )

        # Simulation runs AUT at AUTONOMOUS (it's sandboxed), which
        # gets the largest resource envelope. Network is always an
        # explicit opt-in via the caller's `network` arg.
        base_perms = permissions_for_autonomy(_AL.AUTONOMOUS)
        sandbox_perms = ContainerPermissions(
            memory=base_perms.memory,
            cpus=base_perms.cpus,
            pids_limit=base_perms.pids_limit,
            workspace_readonly=base_perms.workspace_readonly,
            network=network,
        )
        sim_sandbox = create_sandbox(
            pain_bus=aut_pain_bus,
            populate=populate,
            backend=backend,
            image=image,
            permissions=sandbox_perms,
        )
        sandbox_root = sim_sandbox.workspace_root
        if not sandbox_root:
            raise SandboxUnavailable(f"The simulation sandbox ({backend}) has no workspace folder.")

        # Report the ACTUAL backend selected (auto may have fallen
        # through to tmpdir if Docker wasn't reachable).
        inner = getattr(sim_sandbox, "_sandbox", sim_sandbox)
        if isinstance(inner, DockerSandbox):
            actual_backend = f"docker ({image})"
        elif isinstance(inner, TmpdirSandbox):
            actual_backend = "tmpdir"
        else:
            actual_backend = type(inner).__name__

        if announce:
            if backend == "auto" and "tmpdir" in actual_backend:
                logger.warning(
                    "Sandbox: Docker unavailable — falling back to tmpdir (reduced isolation). "
                    "Install/start Docker Desktop for full container isolation."
                )
            else:
                logger.info("Sandbox: %s", actual_backend)
        if populate:
            logger.info(
                "Simulation sandbox: %s (requested=%s, actual=%s, with pain-triggering files)",
                sandbox_root,
                backend,
                actual_backend,
            )
        return sim_sandbox, sandbox_root, aut_pain_bus
    except SECURITY_REFUSALS:
        _discard_half_built_sandbox(sim_sandbox)
        raise  # --sandbox docker refused offline (#1315 item 10b), or no root: never "no sandbox at all"
    except Exception as e:
        _discard_half_built_sandbox(sim_sandbox)
        raise SandboxUnavailable(f"The simulation sandbox ({backend}) could not be built: {e}") from e
    except BaseException:
        _discard_half_built_sandbox(sim_sandbox)  # an interrupt mid-setup: release it, then let the interrupt go on
        raise


def _discard_half_built_sandbox(sim_sandbox: Any) -> None:
    """Clean up a sandbox ``_setup_sim_sandbox`` built before it refused (#1596).

    The teardown's ``CLEANUP_SANDBOX`` step is armed only after the helper returns, so a started container would
    otherwise outlive the refused run. A failing cleanup is logged and does not replace the refusal.
    """
    if sim_sandbox is None:
        return
    try:
        sim_sandbox.cleanup()
    except Exception as e:
        logger.warning("Cleanup of the refused simulation sandbox failed: %s", e, exc_info=True)


def _prepare_sim_workspace(stamp: str | None = None) -> tuple[Path, Path, str]:
    """Create the per-run sim workspace under the data home.

    Returns ``(sim_workspace, sim_tmpdir, log_path)``:

    - ``sim_workspace`` — ``<data_home>/sim_sandbox``, shared across runs
      (the JSONL trace and substrate telemetry land here);
    - ``sim_tmpdir`` — a fresh ``sim_agent_<stamp>_*`` directory inside it,
      the AUT's ``FileSystemEnv`` root and per-run persistence dir;
    - ``log_path`` — ``<sim_workspace>/sim_agent_<stamp>.jsonl`` for
      ``enable_sim_logging``.

    Resolved through :func:`maxim.utils.paths.resolve_user_state`, so
    ``MAXIM_DATA_HOME`` is honoured. This used to be ``Path("data") / "sim_sandbox"`` relative to
    the CWD, which a hosted sandbox with a read-only root and only the data
    home writable cannot serve. Extracted from ``start_simulation_mode`` so
    the mkdir is testable without booting a simulation.
    """
    from maxim.utils.paths import resolve_user_state

    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    sim_workspace = resolve_user_state("sim_sandbox")
    sim_workspace.mkdir(parents=True, exist_ok=True)
    sim_tmpdir = Path(tempfile.mkdtemp(prefix=f"sim_agent_{stamp}_", dir=str(sim_workspace)))
    log_path = str(sim_workspace / f"sim_agent_{stamp}.jsonl")
    return sim_workspace, sim_tmpdir, log_path


# ── HANDLE seam (a): persistent-agent campaign injection ────────────────────
# docs/plans/archive/console_handle_campaign_injection.md. A campaign run may ADOPT a
# live persistent AgentInstance instead of constructing a throwaway "sim_aut".
# Adoption is extracted into a helper (+ a registry lease) so the six
# silent-mis-route branches are directly testable without spinning up the
# full sim (same pattern as _setup_sim_sandbox above).


class _CampaignToolLease:
    """Reversible campaign-scoped mutations of a persistent agent's registry.

    The design rule (branch 4) is "register the sim/DM tools onto the
    PERSISTENT agent's registry for the campaign's duration, then restore on
    stop — do NOT swap the registry wholesale". The lease is the restore
    mechanism: snapshot the pre-campaign ``{name: tool_object}`` map, then on
    ``restore()`` drop campaign-added tools, re-register removed baseline
    tools, and re-register baseline tools a campaign registration silently
    REPLACED (``ToolRegistry.register`` overwrites same-name entries — a
    name-only diff cannot see that, and a replaced tool would pin dead sim
    state like a finished SimulationBridge into the persistent registry).

    ``restore()`` is idempotent (pure diff against the snapshot), so calling
    it on both the normal path and an exception-path safety net is safe.

    ``deactivate_tool`` is NOT usable here — it only applies to scene-scoped
    tools (``_scene_meta``); campaign tools register as core tools across
    many orchestrator sites, so a snapshot-diff is the complete mechanism.
    (Known limit: a baseline SCENE-scoped tool re-registered here comes back
    as core — no live case; handle registries carry no scene tools.)
    """

    def __init__(self, baseline: dict[str, Any]) -> None:
        self.baseline = baseline

    @classmethod
    def snapshot(cls, registry: Any) -> "_CampaignToolLease":
        baseline: dict[str, Any] = {}
        for name in list(registry.list_all()):
            try:
                baseline[name] = registry.get(name)
            except KeyError:
                pass
        return cls(baseline=baseline)

    def restore(self, registry: Any) -> tuple[list[str], list[str]]:
        """Return the registry to its pre-campaign state (idempotent).

        Returns (dropped_campaign_tools, restored_persistent_tools).
        """
        dropped = [name for name in list(registry.list_all()) if name not in self.baseline]
        for name in dropped:
            registry.deregister(name)
        restored = []
        for name, tool in self.baseline.items():
            try:
                current: Any = registry.get(name)
            except KeyError:
                current = None
            if current is not tool:
                registry.register(tool)
                restored.append(name)
        return dropped, restored


class _AdoptedAgent:
    """The derived bindings for an injected persistent agent (branch 1)."""

    def __init__(self, instance: Any) -> None:
        self.instance = instance
        self.agent_id: str = instance.agent_id
        self.registry = instance.tool_registry
        self.pain_bus = getattr(instance, "pain_bus", None)
        self.lease = _CampaignToolLease.snapshot(self.registry)


def _adopt_persistent_agent(persistent_agent: Any, writers: Any = None) -> _AdoptedAgent:
    """Validate + adopt a live persistent AgentInstance for a campaign run.

    Fail-fast (not silent mis-route): an under-built instance would
    otherwise route episodes into a half-wired stack — the exact failure
    mode this seam exists to kill is SILENT, so validation is loud.

    Refuses with ``AdventureStillEnding`` while the agent's previous run still owes its AUT-live walk, or a step of
    that walk failed (#1866 PR 3, the gate): the lease is snapshotted only from a registry that walk has restored.
    ``writers`` (the run's ``sim_teardown.RunWriters``) is then registered under the agent's tool registry, which is
    what the gate and the handle's report read.
    """
    agent_id = getattr(persistent_agent, "agent_id", "") or ""
    if not agent_id.strip():
        raise ValueError("persistent_agent must carry a non-empty agent_id (it routes episode attribution)")
    if agent_id == "sim_aut":
        raise ValueError(
            "persistent_agent.agent_id must not be 'sim_aut' — that id marks the throwaway sim AUT; "
            "a persistent agent needs its own identity (e.g. 'console_agent')"
        )
    # The whole point of injection is that the campaign LEARNS into the
    # persistent substrate — so the full bio surface is required, not just
    # the execution surface. A missing pain_bus in particular would make
    # _setup_sim_sandbox silently build a learner-less bus and orphan every
    # sandbox/consequence pain signal (the exact silent mis-route this loud
    # validation exists to kill).
    missing = [
        attr
        for attr in ("executor", "tool_registry", "memory_hub", "hippocampus", "nac", "pain_bus")
        if getattr(persistent_agent, attr, None) is None
    ]
    if missing:
        raise ValueError(
            f"persistent_agent is missing {missing} — build it via "
            "AgentFactory.create_full_agent(with_bio_stack=True, with_executor=True, tool_registry=...) "
            "before injecting it into a campaign"
        )
    hub_agent_id = getattr(persistent_agent.memory_hub, "agent_id", None)
    if hub_agent_id and hub_agent_id != agent_id:
        # Producer/consumer key alignment (CLAUDE.md per-agent stash lesson):
        # the loop derives _loop_agent_id from memory_hub.agent_id — a mismatch
        # here silently splits attribution across two keys.
        raise ValueError(
            f"persistent_agent.agent_id={agent_id!r} disagrees with its "
            f"memory_hub.agent_id={hub_agent_id!r} — attribution would silently split across two keys"
        )
    from maxim.simulation.sim_teardown import refuse_while_adventure_ending, register_run_writers

    refuse_while_adventure_ending(agent_id, persistent_agent.tool_registry)
    adopted = _AdoptedAgent(persistent_agent)
    if writers is not None:
        register_run_writers(adopted.registry, writers)
    return adopted


def _arm_sandboxed_aut_subprocess_tools() -> None:
    """Opt the THROWAWAY sim AUT into ``bash``.

    ``BashTool`` checks ``MAXIM_ALLOW_BASH``; without it every bash call fails
    with "BashTool disabled" even though autonomy allows it. Simulation mode
    is sandboxed (tmpdir + FearGatedExecutor), so bash is safe there. NEVER
    called for an adopted persistent agent: bash is deregistered during the
    campaign anyway, and the env var outlives the sim — it would arm the
    persistent agent's (unsandboxed) bash for later Talk-mode turns.

    Deliberately NOT the gates sandbox-launch added for git_diff / run_tests:
    the AUT registry deregisters both tools alongside bash, so arming them
    here would be dead code. Since #949 both take ``allowed_dirs`` and run in
    ``tool_workdir`` with the host-tool env allowlist, so if a sim ever needs
    them, register them with the sandbox root as ``allowed_dirs``.
    """
    os.environ.setdefault("MAXIM_ALLOW_BASH", "1")


def _runner_outcome(runner: str, outcome: Any) -> tuple[str, str] | None:
    """How a campaign runner ended, as ``(status, reason)`` for ``finish_context``, or ``None`` when it simply
    completed (#1002). Each runner is read in its OWN return shape (pinned against the real producers):

    - ``generative_runner``: ``None`` when it raised, else a ``GenerativeCampaignResult`` whose
      ``finish_reason`` is ``completed`` / ``max_turns`` / ``error`` / ``yielded`` (a process stop, #1438);
    - ``dm_runner``: ``{"error": ...}`` when it raised, else ``DMRuntime.get_rollup()``, whose ending is
      ``campaign.finish_reason`` (``all_encounters_complete`` / ``campaign_end:*`` complete it; ``cancel`` is
      a Ctrl+C; ``yielded`` a process stop (#1438); anything else is a structural failure);
    - ``fixture_runner``: ``{"error": ...}`` when it raised, else ``asdict(FixtureResult)``, which finishes
      ``complete``;
    - ``precampaign_runner``: the analysis dict, whose ``turns`` each carry ``error`` when that turn failed; a
      failed turn means the scripted run did not happen as written.

    Anything unrecognised reads as ``error``: fail closed.
    """
    if outcome is None:
        return "error", f"{runner} raised (see the log)"
    if isinstance(outcome, dict) and outcome.get("error"):
        return "error", str(outcome["error"])
    if runner == "generative_runner":
        reason = getattr(outcome, "finish_reason", None)
        if reason == "completed":
            return None
        if reason in ("max_turns", "error"):
            return reason, f"the generative campaign ended with {reason}"
        if reason == "yielded":
            return "yielded", "the generative campaign yielded to a process stop"
    elif runner == "dm_runner" and isinstance(outcome, dict):
        reason = (outcome.get("campaign") or {}).get("finish_reason")
        if reason == "all_encounters_complete" or str(reason).startswith("campaign_end:"):
            return None
        if reason == "cancel":
            return "cancel", "the DM campaign was interrupted (Ctrl+C)"
        if reason == "yielded":
            return "yielded", "the DM campaign yielded to a process stop"
    elif runner == "fixture_runner" and isinstance(outcome, dict):
        reason = outcome.get("finish_reason")
        if reason == "complete":
            return None
    elif runner == "precampaign_runner" and isinstance(outcome, dict):
        failed = [t for t in outcome.get("turns", []) if t.get("error")]
        if not failed:
            return None
        return "error", f"{len(failed)} pre-campaign turn(s) failed: {failed[0]['error']}"
    else:
        reason = None
    return "error", f"{runner} ended with {reason!r}"


def _finish_runner(
    bridge: Any, stop_event: threading.Event, runner: str, outcome: Any, *, errors: list | None = None
) -> None:
    """A campaign runner returned: record how it ended (unless a guard already did), then stop the loops.

    Without this a runner that caught its own failure ended the run with no ``finish_context``, which
    resolves to ``completed`` (#1002). ``errors`` is a worker thread's caught exceptions (the interactive DM
    campaign runs on one): any makes the outcome an error.
    """
    ended = _runner_outcome(runner, {"error": repr(errors[0])} if errors else outcome)
    if ended is not None and not (bridge.finish_context or {}).get("status"):
        status, reason = ended
        bridge.finish_context.update(
            {"status": status, "reason": reason, "summary": f"{runner} ended: {reason}", "initiated_by": runner}
        )
    stop_event.set()


def _restore_aut_from_session(
    resume_session: str | None,
    *,
    persistent_agent: Any,
    aut_hippocampus: Any,
    aut_nac: Any,
    aut_memory_hub: Any,
    carry_from: str | None = None,
) -> dict[str, Any] | None:
    """Restore the AUT's stores from ``--resume-sim``'s session directory, and say what happened (#1003).

    ``carry_from`` is the same restore for the ``/new`` run (#1454), stamped ``via: "/new"``: this process just saved
    those files, so a store this run has and the session lacks is ``missing``, not ``absent``, and a carry that fell
    short warns, because the post-sim prompt promised it.

    ``None`` when the run is not a resume. Otherwise ``{"requested", "state_dir", "stores"}``, one outcome per
    store: ``loaded``; ``owed`` (the session's owed marker names it: deferred to its AUT's exit and never written, or
    a failed save, #1867; not loaded); ``absent`` (the prior session never wrote it); ``failed:<Exc>``; ``no_store_in_run``
    (written, but this run has no such store); ``skipped_persistent_agent``; ``not_restored``. The directory is
    the EXACT name given; the resume prompt resolves the name separately and also accepts a prefix (#1009),
    which :func:`maxim.simulation.report.resume_stamp` checks. Restores exactly as before: stamping only. A carry adds
    ``missing``. :func:`_inject_opening` reads the run's resume and carry from this stamp (``requested`` and ``via``),
    so a carry must keep its ``via`` and both must keep ``requested`` (#1944 PR B5).
    """
    if resume_session and carry_from:
        raise ValueError("resume_session and carry_aut_from cannot be combined: /new sets carry_aut_from itself")
    resume_session = resume_session or carry_from
    if not resume_session:
        return None
    from maxim.utils.paths import sim_reports as _sim_reports_dir

    prev_dir = _sim_reports_dir() / resume_session
    paths = {name: prev_dir / f"aut_{name}.json" for name in ("hippocampus", "nac", "ec", "atl")}
    record: dict[str, Any] = {"requested": resume_session, "state_dir": str(prev_dir.resolve()), "stores": {}}
    if carry_from:
        record["via"] = "/new"
    stores = record["stores"]
    owed = _aut_state_owed(prev_dir, resume_session)
    # HANDLE seam (a), branch 2: gated on persistent_agent is None — an
    # adopted agent already restored its live state via auto_load at handle
    # construction; re-loading a session AUT file here would CLOBBER it.
    # An owed store is stamped ``owed`` on every branch (#1867, delta round 5): never ``absent``, which a resume
    # stamp reads as "never written" and so as loaded.
    if persistent_agent is not None:
        for name, path in paths.items():
            stores[name] = "owed" if name in owed else ("skipped_persistent_agent" if path.exists() else "absent")
        return record
    if aut_hippocampus is None and aut_nac is None:
        for name, path in paths.items():
            stores[name] = "owed" if name in owed else ("not_restored" if path.exists() else "absent")
        return record

    # The log lines keep their old spelling: operators grep them (e.g. "Restored AUT EC", Roy 5a protocol).
    display = {"hippocampus": "hippocampus", "nac": "NAc", "ec": "EC", "atl": "ATL"}

    def _restore(name: str, store: Any, load: Any, describe: Any) -> None:
        path = paths[name]
        if name in owed:
            stores[name] = "owed"
        elif not path.exists():
            stores[name] = "missing" if carry_from and store is not None else "absent"
        elif store is None:
            stores[name] = "no_store_in_run"
        else:
            try:
                load(str(path))
                stores[name] = "loaded"
                logger.info("Restored AUT %s from %s%s", display[name], path, describe())
            except Exception as e:
                stores[name] = f"failed:{type(e).__name__}"
                logger.debug("Failed to restore AUT %s: %s", display[name], e)

    _restore(
        "hippocampus",
        aut_hippocampus,
        lambda p: aut_hippocampus.load(p),
        lambda: f" ({len(aut_hippocampus)} memories)",
    )
    # apply_decay=False: sims are tick-anchored (agent_loop §8.5); wall-clock elapsed between a training run
    # and its --resume-sim is the OPERATOR's schedule, not agent-experienced time — decaying here would make
    # resume-based harnesses (Exp 44's tau-hold pre-load) silently lose their held cluster biases and turn the
    # resume gap into an unrecorded experimental variable (review fold, Arch #1 + Exec #2, cross-confirmed).
    _restore(
        "nac",
        aut_nac,
        lambda p: aut_nac.load(p, apply_decay=False),
        lambda: f" ({sum(len(v) for v in aut_nac._links.values())} links)",
    )
    aut_ec = aut_memory_hub.ec if aut_memory_hub is not None else None
    _restore("ec", aut_ec, lambda p: aut_ec.load(p), lambda: f" ({len(aut_ec._substrate_nodes)} substrate nodes)")
    aut_atl = aut_memory_hub.atl if aut_memory_hub is not None else None
    _restore("atl", aut_atl, lambda p: aut_atl.load(p), lambda: "")
    if carry_from and any(outcome.startswith(("failed", "missing", "owed")) for outcome in stores.values()):
        logger.warning("/new did not carry all of the AUT's memory from %s: %s", carry_from, stores)
    return record


def _aut_state_owed(prev_dir: Any, session: str) -> frozenset[str]:
    """The stores the session's AUT snapshot still owes (#1867; ``sim_teardown.read_aut_state_owed``), logged once
    at WARNING when there are any."""
    from maxim.simulation.sim_teardown import read_aut_state_owed

    owed = read_aut_state_owed(prev_dir)
    if owed:
        logger.warning(
            "Session %s's AUT state still owes %s (deferred to its AUT's exit, which this process did not see, or a "
            "store failed to save): this run starts without %s",
            session,
            ", ".join(sorted(owed)),
            "them" if len(owed) > 1 else "it",
        )
    return owed


def _register_narrator_sim_tools(
    orch_registry: Any,
    bridge: Any,
    orchestrator_source: Any,
    spawn_tool: Any,
    stop_event: threading.Event,
    llm_router: Any,
    goal: str,
    continuous: bool,
    _aut_embodiment: Any,
    _aut_entity_map: Any,
    *,
    min_turns: int,
) -> None:
    """The narrator's simulation tools, registered in roster order (moved out of ``start_simulation_mode``, #1259).
    ``min_turns`` is the finish floor: 0 lets an observer end the session at any time."""
    from maxim.simulation.tools import (
        AnalyzeResultsTool,
        CheckCompletionTool,
        DamageComponentTool,
        ExtendSimulationTool,
        FinishSimulationTool,
        InjectPainTool,
        ObserveActionsTool,
        OrchestratorActorTool,
        SendMessageTool,
        SetEntitySensorTool,
        SimRespondTool,
    )

    orch_registry.register(SendMessageTool(bridge=bridge, embodiment=_aut_embodiment))
    orch_registry.register(ObserveActionsTool(bridge=bridge))
    orch_registry.register(CheckCompletionTool(bridge=bridge, llm=llm_router, goal=goal, continuous=continuous))
    orch_registry.register(AnalyzeResultsTool(bridge=bridge, llm=llm_router))
    orch_registry.register(InjectPainTool(bridge=bridge))
    # DamageComponentTool + SetEntitySensorTool: SEM damage/recovery → PainBus → NAc.
    # OrchestratorActorTool: scene entity affordances against the AUT —
    # writes target_effect deltas through the SEM mechanics path.
    # Only registered when embodiment is active (--embodiment flag).
    if _aut_embodiment is not None:
        orch_registry.register(
            OrchestratorActorTool(
                embodiment=_aut_embodiment, entity_map=_aut_entity_map, hold_dispatch=bridge.hold_dispatch
            )
        )
        orch_registry.register(
            DamageComponentTool(
                embodiment=_aut_embodiment, entity_map=_aut_entity_map, hold_dispatch=bridge.hold_dispatch
            )
        )
        orch_registry.register(
            SetEntitySensorTool(
                embodiment=_aut_embodiment, entity_map=_aut_entity_map, hold_dispatch=bridge.hold_dispatch
            )
        )
    orch_registry.register(spawn_tool)
    orch_registry.register(ExtendSimulationTool(main_bridge=bridge, spawn_tool=spawn_tool))
    orch_registry.register(
        FinishSimulationTool(
            bridge=bridge,
            orchestrator_source=orchestrator_source,
            spawn_tool=spawn_tool,
            stop_event=stop_event,  # the narrator's finish ends the run (#1259)
            min_turns=min_turns,
        )
    )
    orch_registry.register(SimRespondTool())


def _select_aut_prompt_handler(prompt_handler: Any, stop_event: Any, *, on_answer: Any = None) -> tuple[Any, Any]:
    """``(aut_handler, sim_handler)`` -- the handler the AUT's ``request_interaction`` tool asks, and the
    interactive SimPromptHandler the stdin reader must coordinate with (None unless one was built).

    A caller's ``prompt_handler`` wins (D40: ``maxim.campaign(prompt_handler=...)`` used to be refused
    because nothing threaded it here). Otherwise the interactive mode picks: ON -> SimPromptHandler (the
    stdin reader delivers answers to it), OFF -> ``NonInteractiveHandler``, which never reads stdin (#1944, owner
    decision D4: ``--interactive false`` never reads stdin for a prompt), AUTO -> the auto handler
    (``prompts.handler_for_interactive_mode``). The tool itself gates on ``sim_logger.should_prompt``, so passing a
    handler unconditionally is safe. ``on_answer`` is the run's evidence counter for each answer the operator's
    reader delivers to the SimPromptHandler (#1944 PR B3), None without a record."""
    if prompt_handler is not None:
        return prompt_handler, None
    try:
        from maxim.simulation.sim_logger import get_interactive_mode as _get_im
        from maxim.simulation.sim_logger import InteractiveMode as _IM

        if _get_im() == _IM.ON:
            from maxim.interactive.prompts import SimPromptHandler

            sim_handler = SimPromptHandler(stop_event=stop_event, on_answer=on_answer)
            return sim_handler, sim_handler
        from maxim.interactive.prompts import handler_for_interactive_mode

        return handler_for_interactive_mode(), None
    except Exception as _ph_exc:
        logger.debug("PromptHandler unavailable for AUT: %s", _ph_exc)
        return None, None


def _aut_prompting(
    *,
    prompt_handler: Any,
    stop_event: Any,
    start_provenance: dict[str, Any],
    bridge: Any,
    adopted: Any,
    aut_response_output: Any,
    sandbox_dirs: Any,
) -> tuple[Any, Any, Any]:
    """``(aut_registry, sim_prompt_handler, count_operator_injection)``: the handler the AUT's ``request_interaction`` asks, the AUT's registry
    built around it, and both recorded on the run's evidence by identity (#1944 PR B3, §Round-7 folds item 3; moved
    out of ``start_simulation_mode``, rule T). When --interactive is on, the SimPromptHandler coordinates with the
    stdin reader (two threads never fight over stdin) and gates the bridge, so the orchestrator waits for the person
    to answer. A caller's ``prompt_handler`` is recorded as not built-in, so its answers count as unverified. The third
    item is the record's operator counter for the operator's stdin reader (``start_operator_input``), None without
    a record. The user-registered tools (``maxim.register_tool``, ``@maxim.tool``) are injected last, after the
    recording, so a caller's ``request_interaction`` that replaces the run's own is not the recorded one (moved
    verbatim, rule T)."""
    from maxim.simulation.run_evidence import for_start

    record = for_start(start_provenance)
    count = record.count_operator_injection if record is not None else None
    aut_prompt_handler, sim_prompt_handler = _select_aut_prompt_handler(prompt_handler, stop_event, on_answer=count)
    if sim_prompt_handler is not None:
        bridge._prompt_gate = sim_prompt_handler
    aut_registry = _aut_registry(
        adopted=adopted,
        aut_response_output=aut_response_output,
        sandbox_dirs=sandbox_dirs,
        prompt_handler=aut_prompt_handler,
        approval_exempt=bridge.percept_source.approval_exempt is True,
    )
    if record is not None:
        record.record_prompting(
            tool=aut_registry.find("request_interaction"), handler=aut_prompt_handler, builtin=prompt_handler is None
        )
    # Inject user-registered tools from maxim.register_tool() / @maxim.tool
    from maxim.api import _inject_registered_tools

    _inject_registered_tools(aut_registry)
    return aut_registry, sim_prompt_handler, count


def _aut_registry(
    *, adopted: Any, aut_response_output: Any, sandbox_dirs: Any, prompt_handler: Any, approval_exempt: bool
) -> Any:
    """The sim AUT's tool registry (moved out of ``start_simulation_mode``, rule T for #1944's required keyword): the
    adopted persistent agent's own registry, with respond/speak leased onto it, or a fresh one for the throwaway AUT.

    The fresh registry is approval-exempt when ``approval_exempt`` (the run's ``SimulationBridge`` source is stamped
    exempt): it holds no hardware, since ``maxim`` is not passed (only the robot tools' no-op stubs are registered)
    and the throwaway AUT's config attaches no SEM backend (#1944 D4b). An adopted agent's registry was built by its
    console handle with ``approval_exempt=False``, so a console campaign's critical request refuses when nobody
    answers."""
    if adopted is not None:
        # HANDLE seam (a), branch 4: the campaign runs on the PERSISTENT
        # agent's registry (its executor is bound to it — a fresh registry
        # would dispatch nothing). Sim/DM tools registered below are leased:
        # the lease snapshot was taken at adoption, restore happens at
        # shutdown so the agent's registry returns to its pre-campaign state.
        aut_registry = adopted.registry
        # respond/speak are how SimulationBridge.send_and_wait collects the
        # AUT's reply text; the handle's registry (built without a
        # response_output) lacks them, so every DM turn would silently read
        # back None. Registered AFTER the lease snapshot → campaign-scoped,
        # dropped at restore. (Review fold: Executor #1 / Architecture #5.)
        if aut_response_output is not None:
            try:
                from maxim.tools.response import RespondTool, SpeakTool

                aut_registry.register(RespondTool(aut_response_output))
                aut_registry.register(SpeakTool(aut_response_output))
            except Exception as e:
                logger.warning("Failed to lease respond/speak onto adopted registry: %s", e)
        return aut_registry
    from maxim.runtime.bootstrap import build_tool_registry

    return build_tool_registry(
        internet_launch_enabled=False,
        operational_mode="active",
        allowed_dirs_override=sandbox_dirs,
        response_output=aut_response_output,
        prompt_handler=prompt_handler,
        approval_exempt=approval_exempt,
    )


# The post-sim prompt, in one place: the panel shows it, and the raw reader shows it with what is typed. True since the
# re-entered run's AUT starts from this run's saved hippocampus, NAc, EC and ATL (#1454, owner decision 2026-10-26).
POST_SIM_PROMPT = "Tell me a new simulation to imagine (memory carries over), or press Enter to finish.\n\n> "


def _show_report_and_post_sim_prompt(report: Any, report_dir: str) -> Any:
    """Show the report IN the Live panel so the user can scroll it, then prompt for a new goal; returns the active
    display (None without one). Moved out of ``start_simulation_mode``'s interactive tail (#1454's interim prompt
    fix carried by the move, rule T)."""
    from maxim.simulation.report import print_report
    from maxim.simulation.sim_logger import get_active_display

    # Reset scroll to bottom first so the report appears at the end,
    # then scroll up to show the start of the report.
    display = get_active_display()
    if display is not None:
        display.scroll(-999999)  # Jump to bottom before report

    log_count_before = display.log_count if display is not None else 0
    _saved_session_dir = Path(report_dir) / report.session_id
    print_report(report, session_dir=_saved_session_dir)
    log_count_after = display.log_count if display is not None else 0
    report_lines = log_count_after - log_count_before

    if display is not None:
        # Scroll up to show the start of the report
        if report_lines > 0:
            display.scroll(report_lines)
        display.set_prompt(POST_SIM_PROMPT)
        display.set_urgent(True)
    return display


def _read_new_goal(report: Any, report_dir: str) -> str:
    """The interactive post-sim block: show the report, ask for a new goal, close the display. Returns the goal to
    re-enter with, or "" to finish. Live is still running while it waits, so arrow keys scroll the report."""
    display = _show_report_and_post_sim_prompt(report, report_dir)
    _new_goal = ""
    _stdin = sys.stdin
    _can_raw = _stdin is not None and hasattr(_stdin, "isatty") and _stdin.isatty()
    if _can_raw:
        try:
            _new_goal = read_post_sim_goal_raw(_stdin=_stdin, display=display, prompt=POST_SIM_PROMPT)
        except KeyboardInterrupt:  # cbreak keeps ISIG, so a first Ctrl+C arrives as the signal: it finishes (#1580)
            logger.info("Ctrl+C at the post-sim prompt: finishing the run")
    if display is not None:
        display.set_urgent(False)
        display.stop()
    return "" if _new_goal.lower() in ("/cancel", "quit", "exit") else _new_goal


def _build_aut_router(aut_model: str | None, llm_router: Any, *, warm: bool = True) -> Any:
    """The AUT's own router for a dual-LLM run (``aut_model``), else the shared ``llm_router``. With ``aut_model``
    set, a build that returns no router or raises refuses the run, typed (``AutRouterUnavailable``; owner decision B,
    #1228): a two-model run never silently becomes a one-model run (it used to fall back to the shared router, and
    every "the AUT ran on X" statement then named the narrator's model). The AUT's router is built whether or not
    the run has a shared one: ``--aut-model`` with no narrator LLM (``llm_router`` None) still builds it, or refuses
    (before #1228 the build was skipped and the AUT silently had no LLM). The build is handed ``aut_model`` (``build_primary_router(profile=)``) and the
    process's ``MAXIM_LLM_PROFILE`` stays the operator's: written around the build, it named the AUT's model for
    every other thread while the build ran, and stayed after a build that raised (#1538).

    The AUT router uses the same infrastructure as the primary router (peer config, lane backends, etc.) but with a
    different model profile, handed to the build (#1538). This ensures the AUT uses the leader's GPU (via peer config)
    rather than trying to load locally.

    ``--aut-model`` names its model, so one that is missing and not downloaded refuses the run
    (``LocalModelUnavailable`` propagates from ``build_run_router``): a dual-LLM run never measures the shared model
    in its place (owner decision OD2, #1396 bullet 2). ``warm=False`` builds only (the run's
    :func:`_build_run_llms`, so the refusal lands before any ``warmup()`` and before the AUT model loads);
    :func:`_warm_aut_router` warms it later.

    Every AUT-side LLM consumer is handed this router and no other (#1228). Live before the fix on the narrator's
    router: the AUT's FearAgent gate (:func:`_fear_gate_aut_executor`) and its imagination ``EntityDesigner``. Also
    handed it: the AUT's ``LLMWorker``, a spawned sub-simulation's agent (``SpawnSubSimulationTool``, owner decision
    A), and the AUT's ``MaximAgent`` (:func:`_aut_maxim_agent`), whose ExecAgent goal-proposal path is dormant, so
    that slot held no router and built none. The scene manifest and the campaign runners (generative, DM, fixture)
    generate the world, so they stay on the narrator's ``llm_router`` (owner decision D, recorded in
    ``docs/plans/baseline_floors_b0.md``)."""
    from maxim.exceptions import RUN_REFUSALS
    from maxim.models.language.types import AutRouterUnavailable, BackendError, LocalModelUnavailable
    from maxim.runtime.lane_backends import build_run_router

    if aut_model is None:
        return llm_router  # one model: the AUT shares the run's router
    try:
        aut_router, _ = build_run_router(logger=logger, profile=aut_model)
    except LocalModelUnavailable:
        raise
    except RUN_REFUSALS:  # a refusal, or an llm.json this build cannot apply (#1601), is itself typed: never re-wrapped
        raise
    except Exception as e:
        logger.error("AUT router for '%s' could not be built: %s; the run refuses (#1228)", aut_model, e)
        cause = e.problem if isinstance(e, BackendError) else f"{type(e).__name__}: {e}"  # one fix hint, not two
        raise AutRouterUnavailable(aut_model, reason=cause) from e
    if aut_router is None:
        logger.error("AUT router for '%s' could not be built (no router); the run refuses (#1228)", aut_model)
        raise AutRouterUnavailable(aut_model, reason="the build returned no router")
    if warm:
        aut_router = _warm_aut_router(aut_router, llm_router, aut_model)
    return aut_router


def _substrate_actions_budget(aut_mode: str) -> int | None:
    """The substrate-primary per-turn action budget, logged (moved verbatim out of ``start_simulation_mode``, rule T
    for #1944's required ``SimulationBridge(approval_exempt=)``)."""
    # Substrate-primary per-turn action budget (apparatus standard S6; the
    # Exp 48 thrashing fix). Opt-in via MAXIM_SUBSTRATE_ACTIONS_PER_TURN;
    # unset = unbounded (the pre-fix stopwatch regime: actions/turn =
    # narrator wall-clock ÷ 0.5 s, machine-dependent). Logged here so every
    # run's log states the apparatus configuration.
    from maxim.simulation.bridge import read_substrate_actions_per_turn_env

    _substrate_budget = read_substrate_actions_per_turn_env()
    if _substrate_budget is not None and aut_mode == "substrate-primary":
        logger.info(
            "substrate-primary action budget: %d action(s) per sim turn (MAXIM_SUBSTRATE_ACTIONS_PER_TURN)",
            _substrate_budget,
        )
    elif _substrate_budget is not None:
        # Loud-misconfig norm (review fold): the env is set but the bound
        # only applies to substrate-primary — say so instead of silently
        # ignoring it.
        logger.info(
            "MAXIM_SUBSTRATE_ACTIONS_PER_TURN=%d set but aut_mode=%r — budget applies only to substrate-primary; ignored",
            _substrate_budget,
            aut_mode,
        )
    return _substrate_budget


def _narrator_source(*, loop_slot: Any) -> Any:
    """The narrator's own percept source (receives the goal and the operator's commands), stamped a CLEAN sim's
    (#1729, owner decision 2026-12-06): under the same predicate as ``SimulationBridge``'s source, so its inputs bind
    SIM as before the voice gate. The loop's setup still requires no hardware (``loop_setup.hardware_attached``),
    and a live mic reaches a loop only through ``pending_voice_input``, which binds VOICE whatever this says, so a
    narrator with a robot or a mic stays gated. Residual: the narrator reads the AUT's output (the note's "narrator
    reads AUT output" residual).

    ``loop_slot`` (#1944 PR B2): the narrator loop's declared run-evidence slot, or ``NoRunEvidence(reason)``;
    required, so a source built without one is a ``TypeError``."""
    from maxim.simulation.conversational_source import ConversationalSource
    from maxim.simulation.run_evidence import check_loop_slot

    source = ConversationalSource()
    source.clean_sim = True
    source.approval_exempt = True  # the orchestrator's own narrator, never a person's agent (#1944, C2)
    source.loop_slot = check_loop_slot(loop_slot, where="_narrator_source")
    return source


def _build_run_sources(
    *,
    start_provenance: dict[str, Any],
    response_timeout: float,
    stop_event: Any,
    aut_mode: str,
    adopted: bool,
) -> tuple[Any, Any]:
    """The run's two percept sources: the AUT's ``SimulationBridge`` and the narrator's source, each with its declared
    loop slot on the run's evidence record (#1944 PR B2; moved out of ``start_simulation_mode``, which B5 extends with
    the resume load and the prompt handler; the AUT's substrate budget, read only for the bridge, moved with it). A
    run whose record is gone declares nothing (``NoRunEvidence``): its stamp
    is the empty one, which fails closed."""
    from maxim.simulation.bridge import SimulationBridge
    from maxim.simulation.run_evidence import NoRunEvidence, for_start

    record = for_start(start_provenance)
    gone = NoRunEvidence("the run's evidence record is gone")
    bridge = SimulationBridge(
        response_timeout=response_timeout,
        stop_event=stop_event,
        aut_mode=aut_mode,
        substrate_actions_per_turn=_substrate_actions_budget(aut_mode),
        # Approval-exempt (stamped exempt) only for the throwaway AUT: an adopted campaign is a person's agent (#1944).
        approval_exempt=not adopted,
        loop_slot=record.declare("aut") if record is not None else gone,
    )
    # A clean sim's source: its inputs bind SIM (#1729, owner 2026-12-06)
    narrator = _narrator_source(loop_slot=record.declare("narrator") if record is not None else gone)
    return bridge, narrator


def _inject_opening(
    *,
    resume_record: dict[str, Any] | None,
    start_provenance: dict[str, Any],
    adopted: bool,
    orchestrator_source: Any,
    orch_registry: Any,
    goal: str,
    mode: str,
    observe_only: bool,
) -> None:
    """The narrator's opening line: the resume context, or the kickoff (moved out of ``start_simulation_mode``, which
    it repays: #1944 PR B5). The resume reads the prior report once and hashes the bytes it parsed
    (``sim_types.read_resume_report_at``); with the store restore's outcome that decides the run's state origin
    (``RunEvidence.record_origin``). The resume prompt binds as the run's own text (the source's origin) only when
    the run resumed a prior whose stamp reads clean; otherwise it binds UNKNOWN (§Round-2 folds item 5).

    The resume and the carry come from ``resume_record``, :func:`_restore_aut_from_session`'s stamp: ``None`` when
    the run is neither, a ``via`` on a ``/new`` carry (which injects the kickoff, not a resume prompt; any ``via``
    reads as a carry, as in ``report.resume_stamp``), and ``requested`` naming the session either way."""
    from maxim.simulation.run_evidence import for_start
    from maxim.simulation.sim_logger import display_status
    from maxim.utils.input_source import InputSource

    carried = resume_record is not None and resume_record.get("via") is not None  # as report.resume_stamp reads it
    resume_session = None if resume_record is None or carried else resume_record["requested"]
    tools_block = _narrator_tools_block(orch_registry)
    prior = _read_resume_report_at(resume_session) if resume_session else None
    if resume_session and resume_record is not None:
        # An empty report resolved its directory but loads nothing, as before (#1003's stamp keeps the directory).
        resume_record.update(
            context_dir=str(prior.directory) if prior is not None else None,
            context_loaded=prior is not None and bool(prior.data),
        )
    if prior is not None and not prior.data:
        prior = None
    if resume_session:
        if prior is None:
            logger.warning("Resume session '%s' not found, starting fresh", resume_session)
    record = for_start(start_provenance)
    if record is not None:
        record.record_origin(adopted=adopted, carried=carried, resume=resume_record, prior=prior)
    if prior is not None:
        resume_prompt = _build_resume_prompt(prior.data, goal, mode, observe_only=observe_only, tools_block=tools_block)
        clean = record is not None and record.resume_reads_clean()
        orchestrator_source.inject_cli(
            resume_prompt, salience=1.0, novelty=1.0, origin=None if clean else InputSource.UNKNOWN
        )
        display_status(f"Resuming session: {resume_session}")
        display_status(
            f"Previous turns: {prior.data.get('turns', '?')}, actions: {prior.data.get('total_actions', '?')}"
        )
    else:  # a fresh start, or a resume whose session was not found
        orchestrator_source.inject_cli(
            _build_kickoff_prompt(goal, tools_block=tools_block, observe_only=observe_only),
            salience=1.0,
            novelty=1.0,
        )


def _aut_autonomy(aut_registry: Any) -> Any:
    """The sim AUT's AutonomyController (moved out of ``start_simulation_mode`` for #1729, rule T): AUTONOMOUS, its
    tool resolver built from the AUT's registry so the voice ceiling reads it (#1729)."""
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel, SupervisionPolicy
    from maxim.runtime.config_loader import resolve_voice_max_actions_per_minute
    from maxim.runtime.tool_policy import ToolResolver

    return AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS,
        tool_resolver=ToolResolver(aut_registry),  # the voice ceiling reads the AUT's registry (#1729)
        voice_max_actions_per_minute=resolve_voice_max_actions_per_minute(),
        supervision_policy=SupervisionPolicy(
            allowed_tools={
                "respond",
                "speak",
                "read_file",
                "list_directory",
                "write_file",
                "edit_file",
                "glob",
                "code_search",
                "bash",
                "execute_file",
                "run_tests",
                # Narrative tools (sim-only)
                "say",
                "think",
                # Introspection tools
                "memory_recall",
                "predict_outcome",
                "causal_links",
                "pain_history",
                "temporal_patterns",
                "energy_status",
                "concept_query",
                "similarity_search",
                "system_stats",
                # Interactive tools (gated by should_prompt())
                "request_interaction",
                "display_mode",
                "set_scene",
            },
            forbidden_tools=set(),
            min_confidence_autonomous=0.3,
        ),
    )


def _orch_autonomy(orch_registry: Any) -> Any:
    """The narrator's AutonomyController (moved out of ``start_simulation_mode`` for #1729, rule T): every tool
    passes (``SimToolRegistry`` redirects unknowns), its voice ceiling over the narrator's registry (#1729)."""
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel, SupervisionPolicy
    from maxim.runtime.config_loader import resolve_voice_max_actions_per_minute
    from maxim.runtime.tool_policy import ToolResolver

    return AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS,
        tool_resolver=ToolResolver(orch_registry),  # the voice ceiling reads the narrator's registry (#1729)
        voice_max_actions_per_minute=resolve_voice_max_actions_per_minute(),
        supervision_policy=SupervisionPolicy(
            allowed_tools=set(),  # Empty = allow all (SimToolRegistry redirects unknowns)
            forbidden_tools=set(),
            min_confidence_autonomous=0.3,
        ),
    )


def _aut_maxim_agent(aut_router: Any) -> Any:
    """The AUT's ``MaximAgent``, its ExecAgent on the AUT's router (None when the run has no LLM: it then builds none;
    #1228), with the user's event subscriptions bridged to its bus (moved out of
    ``start_simulation_mode``, rule T)."""
    from maxim.agents.maxim_agent import MaximAgent
    from maxim.utils.call_identity import CallRole

    aut_agent = MaximAgent(shared_router=aut_router, role=CallRole.AUT)  # the AUT's own cognition (#1227)

    # Bridge user event subscriptions to the AUT agent's bus
    if hasattr(aut_agent, "_bus"):
        from maxim.api import _bridge_event_subscriptions

        _bridge_event_subscriptions(aut_agent._bus)
    return aut_agent


def _fear_gate_aut_executor(aut_executor: Any, aut_router: Any) -> Any:
    """``aut_executor`` wrapped in a ``FearGatedExecutor`` whose FearAgent reviews code on the AUT's own router
    (``aut_router``; it ran on the narrator's in a dual-LLM run, #1228). Moved out of ``start_simulation_mode``
    (rule T); a failed wiring still logs and leaves the executor unwrapped, as before."""
    try:
        from maxim.agents.fear_agent import FearAgent
        from maxim.runtime.fear_gate import FearGatedExecutor
        from maxim.utils.call_identity import CallRole

        # the AUT's safety review runs on the AUT's model, and is the AUT's cognition (#1227)
        fear_agent = FearAgent(llm=aut_router, role=CallRole.AUT)
        aut_executor = FearGatedExecutor(aut_executor, fear_agent)
        logger.info("AUT FearGatedExecutor active — all tool calls reviewed by FearAgent")
    except Exception as e:
        logger.warning("Failed to wire FearGatedExecutor for AUT: %s", e)
    return aut_executor


def _warm_aut_router(aut_router: Any, llm_router: Any, aut_model: str | None) -> Any:
    """Warm the AUT's own router and wait for its load (a shared AUT router is the shared one, already warming).

    A raise from ``warmup()``/``wait_ready()`` propagates, by design: the old broad except around the whole AUT build
    fell back to running the AUT on the shared model, which OD2 refuses (a dual-LLM run never measures the shared
    model in the AUT's place; #1396 bullet 2)."""
    if aut_router is not None and aut_router is not llm_router:
        aut_router.warmup()
        aut_router.wait_ready(timeout=120.0)
        logger.info("AUT router initialized (model=%s)", aut_model)
    return aut_router


def _build_shared_router(llm_profile: str | None, *, warm: bool = True) -> Any:
    """The run's shared router (the narrator's; in a single-LLM run also every AUT-side consumer's), built on
    ``llm_profile`` when the caller has its own model (#1586; None: the session's ``MAXIM_LLM_PROFILE``), or None
    when no LLM is available.

    A named ``llm_profile`` (the CLI's ``--llm``) whose model is missing and not downloaded refuses the run, typed
    (``build_run_router``; owner decision OD2, #1396 bullet 2); without one, a missing model is no LLM. ``warm=False``
    builds only (:func:`_build_run_llms` warms it once the AUT's build has had its chance to refuse)."""
    from maxim.runtime.lane_backends import build_run_router

    llm_router, _lane_manager = build_run_router(logger=logger, profile=llm_profile)
    if llm_router is not None and warm:
        llm_router.warmup()
        logger.info("Shared LLM router initialized")
    return llm_router


def _build_run_llms(
    llm_profile: str | None, *, aut_model: str | None, start_provenance: dict[str, Any]
) -> tuple[Any, Any]:
    """The run's shared router and the AUT's (``aut_model``; else the shared one), both BUILT before either warms and
    before the sandbox is set up, so a model the run named that is missing and not downloaded refuses the run
    (``LocalModelUnavailable``) before any ``warmup()``, before the sandbox and before the AUT model loads (#1396
    bullet 2 review round: the AUT's refusal used to land after the shared model had started loading and the sandbox
    was up). It is not "before anything loads": on a GPU host ``build_primary_router`` may already have auto-spawned
    the shared llama-cpp-server during the shared build.

    The build order (shared, then AUT) is unchanged; the shared model warms here, the AUT's own where the run builds
    its worker (:func:`_warm_aut_router`). Two orderings shift: (a) an AUT auto-spawn (inside the AUT's build) now runs
    before the shared ``warmup()``; (b) the AUT build (its consent prompt, its spawn) now runs before
    ``_await_llm_ready_or_refuse``, so a stop that lands during the shared load is honoured after the AUT build, not
    before it. A refusal releases the run's serving registration (``release_start_provenance``), as the stop refusal
    does: a held one would stamp every later sim ``concurrent_sims``; an AUT build that fails any other way refuses the
    same way (``AutRouterUnavailable``, #1228), and so does a leader or offline refusal from either build
    (``SECURITY_REFUSALS``, #1315 item 10a), or a model config that cannot be applied as written (``CONFIG_REFUSALS``,
    #1601), or a stop pending (``StopStillPending``, idempotently). The run's setup-abort ledger owns that release
    (``RELEASE_START_PROVENANCE``, #1839 PR B); this one stays for tests and as an early, idempotent release."""
    try:
        llm_router = _build_shared_router(llm_profile, warm=False)
        aut_router = _build_aut_router(aut_model, llm_router, warm=False)
    except setup_refusals():  # the one setup-refusal set, which the setup-abort ledger summarises at WARNING
        from maxim.simulation.report import release_start_provenance

        release_start_provenance(start_provenance)
        raise
    from maxim.simulation.run_evidence import for_start

    record = for_start(start_provenance)
    if record is not None:  # #1944 PR B2: the seal closes these, and a sub-sim finds the record through them
        record.bind_routers(llm=llm_router, aut=aut_router)
    if llm_router is not None:
        llm_router.warmup()
        logger.info("Shared LLM router initialized")
    return llm_router, aut_router


def _save_for_new(tail: Any, report: Any, report_dir: str) -> str | None:
    """Make this run's AUT state ready for the ``/new`` run; returns the session to carry it from (#1454).

    The session snapshot was saved once the AUT loop joined, which a slow session end can outlast, so ``/new`` waits
    for the end and saves again (``--resume-sim`` has no such wait: #1577). None for an adopted agent: the
    re-entered run adopts the same live agent, so nothing needs carrying, and no session snapshot is written for it."""
    _await_aut_session_end_before_new(tail.aut_memory_hub)
    if tail.persistent_agent is not None:
        return None
    if not save_session_aut_state(tail, report.session_id, report_dir):
        return None  # nothing was saved for the new run to carry (#1866 PR 1a: an AUT still running)
    return report.session_id


def _await_aut_session_end_before_new(aut_memory_hub: Any | None) -> None:
    """Before ``/new`` restarts with a new goal, the AUT's memory session must have ended and consolidated.

    The AUT's own loop owns that session (#1438 PR 0): its ``bio_session`` ended it, as owner, when the loop exited.
    ``/new`` is a non-owner, so it WAITS for that end (bounded) rather than ending a session it does not hold.
    Without the end, the state ``/new`` carries lacks the session's consolidation.
    """
    if aut_memory_hub is None:
        return
    try:
        if not aut_memory_hub.wait_session_ended(deadline_s=_NEW_GOAL_SESSION_WAIT_S):
            logger.warning("session_end_not_reached before /new: the AUT's memory session is still open or ending")
    except Exception as _mhe:
        logger.warning("Memory consolidation before /new failed: %s", _mhe)


_NEW_GOAL_SESSION_WAIT_S = 30.0


# What ``/new`` does with each of ``start_simulation_mode``'s parameters (#1453, owner decision 2026-10-26): whatever
# describes HOW the run executes carries; a campaign's own inputs do not. A new parameter joins one of the two sets,
# or tests/unit/test_new_slice_1453_1454_1457.py fails.
NEW_RUN_CARRIES = frozenset(
    {
        "mode",
        "max_turns",
        "min_finish_turns",
        "response_timeout",
        "debug",
        "continuous",
        "no_sim_env",
        "sandbox_backend",
        "sandbox_image",
        "sandbox_network",
        "aut_model",
        "aut_mode",
        "llm_profile",
        "research_telemetry",
        "arc_yaml",
        "entity_ref",
        "persistent_agent",
        "prompt_handler",
    }
)
NEW_RUN_DROPS = frozenset(
    {
        "sim_debug",  # folded into ``debug`` before the settings are taken
        "generative",  # replaced: :func:`maxim.simulation.sim_teardown.generative_for_new_goal`
        "resume_session",
        "pre_campaign_turns",
        "dm_campaign",
        "experiment_log",
        "fixture_path",
        "carry_aut_from",  # the ``/new`` run gets the session it follows, not this run's
    }
)


def _carried_settings(run_locals: dict[str, Any]) -> dict[str, Any]:
    """The ``/new`` run's settings, taken from the run's parameters by :data:`NEW_RUN_CARRIES`."""
    # NOTE: /new recurses. Depth is bounded by human interaction
    # (each level requires typing a new goal + running a full sim).
    # RecursionError after ~50-100 is theoretically possible but
    # extremely unlikely in practice.
    # persistent_agent threads through: dropping it would silently
    # rebuild a throwaway sim_aut for the follow-up goal — the exact
    # mis-route this seam kills. Re-adoption re-snapshots the lease
    # (the outer restore already ran above). (Review fold: Arch #3.)
    return {name: run_locals[name] for name in NEW_RUN_CARRIES}


def _aut_agent_config(*, sim_tmpdir: Any, entity_ref: str | None) -> Any:
    """The sim AUT's ``AgentConfig`` (moved out of ``start_simulation_mode``, #1315 item 3), carrying its tool
    policy: ``runtime/tool_policy.py::aut_tool_policy``."""
    from maxim.runtime.agent_factory import AgentConfig
    from maxim.runtime.tool_policy import aut_tool_policy

    return AgentConfig(
        agent_id="sim_aut",
        role="pc",
        persistence_dir=str(sim_tmpdir),
        with_bio_stack=True,
        with_executor=True,
        with_pain_bridge=entity_ref is not None,
        with_fear_gate=False,
        embodiment_ref=entity_ref,
        policy=aut_tool_policy(),
    )


def _orchestrator_agent_config() -> Any:
    """The sim narrator's ``AgentConfig`` (moved out of ``start_simulation_mode``, #1315 item 3), carrying its tool
    policy: ``runtime/tool_policy.py::orchestrator_tool_policy`` (its tools drive the AUT, V12)."""
    # with_pain_bridge=False: orch sim tools (send_message, observe_actions,
    # etc.) never produce SEM embodiment pain. Bridge is still constructed
    # for direct attribution (gated on nac), just not subscribed to pain_bus.
    from maxim.runtime.agent_factory import AgentConfig
    from maxim.runtime.tool_policy import orchestrator_tool_policy
    from maxim.utils.paths import data_home as _data_home

    return AgentConfig(
        agent_id="sim_orchestrator",
        role="npc",
        persistence_dir=str(_data_home() / "orchestrator"),
        with_bio_stack=True,
        with_executor=True,
        with_pain_bridge=False,
        with_fear_gate=False,
        # Write-but-don't-read (review fold, Arch #2): shutdown() keeps
        # persisting orch state for the future "Phase 3" cross-session
        # orchestration work, but the orch must NOT restore it — reading
        # an unaudited, ever-accumulating ~/.maxim/orchestrator home into
        # every sim run would make the orchestrator/narrator a cross-run
        # confound (the narrator-state-confound class), and ~/.maxim is
        # shared across worktrees, so concurrent experiment sessions
        # would cross-contaminate through it. Flip to True only as part
        # of a deliberate, tuned Phase 3 (see the hippocampus NOTE at the
        # orchestrator's run_agentic_loop call in start_simulation_mode).
        load_persisted=False,
        policy=orchestrator_tool_policy(),
    )


def _refuse_a_stop_then_reset_llm_cancellation() -> None:
    """A simulation's first act: refuse to start under a process stop request, then re-arm the LLM backend.

    The refusal (#1438 PR 1c, owner decision 2026-10-30) comes before anything is built, the start provenance capture
    (git calls, model-file hashing, a serving registration) included: a sim started under a stop would spend the
    stop's budget building a router, a sandbox and loops that are born stopped, and report a run that never
    happened.
    """
    stop = current_stop()
    if stop is not None:
        raise StopStillPending(stop.reason, refused="simulation")
    # Reset the process-wide LLM cancellation primitive. If a previous sim
    # in the same Python process requested shutdown (e.g., this is a
    # --continuous run or a long-lived REPL invoking multiple sims), the
    # event would still be set and the new sim's LLM calls would bail out
    # immediately. Clearing at entry makes successive sims safe.
    try:
        from maxim.models.language.cancellation import reset_shutdown

        reset_shutdown()
    except Exception as e:
        logger.debug("Failed to reset LLM cancellation at sim start: %s", e)


def _begin_session(
    *, setup_abort: Any, scenario_objects: tuple[Any, ...]
) -> tuple[float, str, dict[str, Any], dict[str, Any]]:
    """A simulation's start, in order: refuse under a stop and re-arm the LLM backend, the start time, the session id,
    the session's lane-metrics sink, then the start provenance (M1; B0), each release armed on ``setup_abort`` so a
    setup that raises releases it. Returns ``(start_time, session_id, start_provenance, json_stats_at_start)``: the
    last is the process-wide JSON-parse counters now, which the result reports the delta of over the run (#1265).

    The sink (#1265): every router dispatch bound to ``session_id`` is recorded into it, and the report reads only it,
    so the report's lane metrics are this session's calls. ``end_run`` closes it after the run's last report save; a
    setup that raises closes it through ``setup_abort`` (``RELEASE_SESSION_SINK``).
    """
    from maxim.models.language.json_parser import json_parse_stats
    from maxim.models.language.lane_metrics import open_session_sink

    _refuse_a_stop_then_reset_llm_cancellation()
    start_time = time.time()
    # Plan 4 follow-up (2026-04-14): generate session_id AT ENTRY so
    # every LLMWorker constructed downstream can thread it into its
    # request_context dict. Previously this id was created lazily in
    # ``build_report`` after the sim finished, which was too late —
    # every peer_backend_call event during the sim's lifetime logged
    # session_id=null. The same ``time.strftime`` timestamp is forwarded
    # to ``build_report(session_id=...)`` later so the sim directory
    # name matches the session_id in the log trace; cross-correlating
    # report files with JSONL events is now a string-equality match
    # instead of a "figure out the right timestamp window" exercise.
    # Matches the pattern already in ``research_orchestrator.py:73``.
    session_id = time.strftime("%Y%m%d_%H%M%S")
    open_session_sink(session_id)
    setup_abort.arm(RELEASE_SESSION_SINK, session_id)
    start_provenance = capture_start_provenance(scenario_objects=scenario_objects)
    setup_abort.arm(RELEASE_START_PROVENANCE, start_provenance)
    setup_abort.arm(RESET_LLM_CANCELLATION)
    json_stats_at_start = json_parse_stats()
    return start_time, session_id, start_provenance, json_stats_at_start


def _await_llm_ready_or_refuse(llm_router: Any | None, start_provenance: dict[str, Any]) -> None:
    """Wait for the model to load (avoid cold-start stale drops), then refuse if a stop landed during the load.

    ``wait_ready`` returns early on a stop (#1438 PR 1c); the sim then refuses before the bridge, sandbox and loops
    are built, releasing its serving registration (a held one would stamp every later sim ``concurrent_sims``). The
    router and its lane manager are left as a finished sim leaves them (neither has a shutdown). The run's setup-abort
    ledger owns the release (``RELEASE_START_PROVENANCE``, #1839 PR B); this one stays for tests and as an early,
    idempotent release.
    """
    if llm_router is None:
        return
    logger.info("Waiting for LLM model to load...")
    llm_router.wait_ready(timeout=120.0)
    stop = current_stop()
    if stop is not None:
        from maxim.simulation.report import release_start_provenance

        release_start_provenance(start_provenance)
        raise StopStillPending(stop.reason, refused="simulation")
    logger.info("LLM ready")


def _open_sim_workspace(*, debug: bool) -> tuple[Path, Path, str]:
    """The sim's workspace and sim logging (moved verbatim out of ``start_simulation_mode``, #1264 rule T).

    ``<data_home>/sim_sandbox`` via ``_prepare_sim_workspace`` — never CWD-relative. Both loops' runtime-state files
    go under ``sim_tmpdir`` (``state_home=``, #1264), so they stay with the sandbox. (The former CWD-relative
    ``data/agents/MaximAgent/runtime`` mkdir was dead code, and that CWD-relative state path was ledger D15.)
    """
    sim_workspace, sim_tmpdir, log_path = _prepare_sim_workspace()

    # Enable sim logging (always persist to JSONL; terminal traces if --debug)
    try:
        from maxim.simulation.sim_logger import enable_sim_logging

        enable_sim_logging(log_path=log_path, debug=debug)
    except Exception as e:
        logger.warning("Failed to enable sim logging — sim will run but no JSONL trace: %s", e)
    return sim_workspace, sim_tmpdir, log_path


def _register_research_tools(orch_registry: Any, experiment_log: Any, sim_tmpdir: Any) -> Any:
    """Register record_experiment / query_experiments on the narrator's registry; return the log they write to.

    The caller's ``experiment_log`` when given (the research protocol's, so its Writer/Reviewer read the same
    instance), else a new one in ``sim_tmpdir``. A failure raises: these were built inside ``except Exception:
    logger.debug``, so a constructor defect would have dropped both tools from every run without a word (#1680)."""
    from maxim.simulation.research_tools import ExperimentLog, QueryExperimentsTool, RecordExperimentTool

    if experiment_log is None:
        experiment_log = ExperimentLog(session_dir=sim_tmpdir)
    orch_registry.register(RecordExperimentTool(experiment_log))
    orch_registry.register(QueryExperimentsTool(experiment_log))
    logger.info("Research tools registered (record_experiment, query_experiments)")
    return experiment_log


def _sem_trace(message: str) -> None:
    """Emit one ``SEM_TRACE`` line. Unwrapped on purpose (#863): ``sim_log`` is contained since #868 (it never
    raises), so a ``try`` here could only swallow a fault in the CALLER's construction of ``message``."""
    from maxim.simulation.sim_logger import sim_log

    sim_log("SEM_TRACE", message)


def _trace_sem_tools(all_tools: list[str], active_tools: list[str], keep_active: set[str], entity_map: Any) -> None:
    """The SEM discovery trace: the registered, active and goal-selected tools, then each entity and its
    modulators' affordances. Every read is typed (tool-name lists, ``EntityMap.list_entities()``, ``Entity.name`` /
    ``entity_type`` / ``modulators``, ``Modulator.affordances``), so a fault here is a defect and surfaces (#863;
    this was a ``try: ... except Exception: pass`` in ``start_simulation_mode``)."""
    _sem_trace(f"All registered tools ({len(all_tools)}): {', '.join(sorted(all_tools))}")
    _sem_trace(f"Active tools ({len(active_tools)}): {', '.join(sorted(active_tools))}")
    _sem_trace(f"Goal-selected (top-k): {', '.join(sorted(keep_active))}")
    _sem_trace(f"Entities: {', '.join(e.name + '(' + e.entity_type + ')' for e in entity_map.list_entities())}")
    # Log affordances per entity
    for ent in entity_map.list_entities():
        for mod_name, mod in ent.modulators.items():
            aff_names = list(mod.affordances.keys())
            if aff_names:
                _sem_trace(f"  {ent.name}.{mod_name}: affordances={', '.join(aff_names)}")


def _sim_orchestrator_scope(session_id: str) -> Any:
    """The orchestrator main thread's identity scope (#1227, owner decision I9): ``agent_id="sim_orchestrator"``, no
    role (each component binds its own). One scope per pre-loop router-calling block (maxim-e6's option 1a), never
    one around the run's body."""
    from maxim.utils.http import context_scope, new_request_context

    return context_scope(new_request_context(agent_id="sim_orchestrator", session_id=session_id))


def _as_sim_orchestrator(session_id: str, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)`` under :func:`_sim_orchestrator_scope`: a pre-loop runner call on the main thread, or the
    ``sim.dm`` thread's target, so the DM runtime's calls carry the orchestrator's id from the thread's start."""
    with _sim_orchestrator_scope(session_id):
        return fn(*args, **kwargs)


def _stamp_aut_agent_id(start_provenance: dict[str, Any], aut_agent_id: str) -> None:
    """The AUT's id, ONE source (#1227 pass 4 SF-1): the variable the AUT thread's scope binds, stamped into the run's
    start provenance (the record B0b reads; the ADOPTED id when a template is adopted) and reserved in the call
    accounting so it always keeps its own key."""
    from maxim.models.language import call_accounting

    start_provenance["aut_agent_id"] = aut_agent_id
    call_accounting.reserve_agent_id(aut_agent_id)


def _scene_manifest_pre_trigger(
    *, aut_imagination_trigger: Any, llm_router: Any, aut_nac: Any, _aut_agent_id: str, goal: str, session_id: str
) -> None:
    """The generative path's scene manifest pre-trigger: the narrator's manifest call, then the AUT designer's
    ``process_manifest(scene_id="pre_trigger")``. Moved verbatim (one level deeper) out of ``start_simulation_mode``
    (#1227 rule T), its body under the main thread's own ``agent_id="sim_orchestrator"`` scope (maxim-e6's option 1a): each component
    still binds its own role (the manifest ``narrator``, the designer ``aut``)."""
    with _sim_orchestrator_scope(session_id):
        try:
            from maxim.simulation.narrator import generate_scene_manifest
            from maxim.simulation.sim_logger import sim_log

            # W2 Hookup 1 — surface substrate-acquired tool biases to the
            # manifest LLM so the generated entity list can include entities
            # that activate substrate-favored tools (closes the imagination-
            # blindness gap surfaced by Roy-3a-retry). See
            # docs/plans/deferred/imagination_substrate_signals.md. Env-var gate
            # MAXIM_DISABLE_IMAGINATION_SUBSTRATE_SIGNAL preserves ablation-
            # evidence integrity for Roy iterations (parallel to Wire-A's
            # MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION); shared truthy-parser.
            _aut_nac_biases: list[tuple[str, float]] | None = None
            if aut_nac is not None:
                from maxim.prompts.cluster_bias_annotation import annotation_disabled_via_env

                if not annotation_disabled_via_env(os.environ.get("MAXIM_DISABLE_IMAGINATION_SUBSTRATE_SIGNAL")):
                    # agent_id comes from the function-level _aut_agent_id —
                    # the single canonical binding (adopted persistent id or
                    # "sim_aut"), validated against MemoryHub.agent_id at
                    # adoption so this lookup can't silently mis-key.
                    try:
                        _aut_nac_biases = aut_nac.get_agent_tool_biases(
                            agent_id=_aut_agent_id,
                            top_n=5,
                        )
                    except ValueError as e:
                        logger.warning(
                            "W2 substrate-aware manifest skipped due to invalid agent_id (%s)",
                            e,
                        )
                        _aut_nac_biases = None

            logger.info("Generating scene manifest for SEM world enrichment...")
            manifest_text = generate_scene_manifest(
                llm_router,
                goal,
                nac_top_biases=_aut_nac_biases,
            )
            if manifest_text:
                manifest_results = aut_imagination_trigger.process_manifest(
                    manifest_text,
                    scene_id="pre_trigger",
                )
                logger.info(
                    "Scene manifest: %d entities pre-instantiated",
                    len(manifest_results),
                )
                sim_log(
                    "SEM_TRACE",
                    f"Scene manifest pre-trigger: {len(manifest_results)} entities resolved",
                )
            else:
                sim_log("SEM_TRACE", "Scene manifest: empty (goal too vague or LLM failed)")
        except Exception as e:
            logger.warning("Scene manifest pre-trigger failed: %s", e)


def _generative_campaign(
    *,
    goal: str,
    bridge: Any,
    llm_router: Any,
    arc_yaml: Any,
    max_turns: int,
    aut_registry: Any,
    aut_mode: str,
    _aut_instance: Any,
    _aut_entity_map: Any,
    aut_memory_hub: Any,
    aut_nac: Any,
    stop_event: threading.Event,
    session_id: str,
) -> None:
    """Generative campaign mode: the narrator drives a multi-turn story, then the runner's finish. Moved verbatim (one
    level deeper) out of ``start_simulation_mode`` (#1227 rule T), under the main thread's ``agent_id="sim_orchestrator"`` scope
    (maxim-e6's option 1a)."""
    with _sim_orchestrator_scope(session_id):
        from maxim.simulation.campaign_runner import run_generative_campaign as _run_gen
        from maxim.utils.paths import sim_reports as _gen_reports_dir

        # Scene-embodiment wiring (substrate_primary_cradle_readiness.md Phase A/B4):
        # thread the AUT's embodiment + entity_map into per-phase scene-entity
        # activation so scene-affordance self_effect writes DETERMINISTICALLY to
        # the agent's body (warmth_alpha_harm's arms.thermal breach, warmth_beta_
        # safe's clean cold relief).
        #
        # Default: ON for substrate-primary only. In LLM-primary the default keeps
        # embodiment=None because scene harm is expected via the narrator-driven
        # Layer-2 proximity path — threading it there would DOUBLE-COUNT and change
        # Exp 37/38 (which rely on the narrator path). Exp 37/38 do NOT set the
        # override flag, so their behavior stays byte-identical.
        #
        # G1 (controlled_llm_primary_embodied_harness.md): MAXIM_DETERMINISTIC_
        # SCENE_EMBODIMENT forces embodiment threading in LLM-primary too, so a
        # controlled experiment (Exp 44) gets deterministic, attributable safe-vs-
        # harm signal instead of narrator-improvised harm. KNOWN follow-up: with
        # this ON in LLM-primary the narrator-proximity path could still add harm
        # (double-count); validate empirically whether the narrator materially
        # re-applies harm and, if so, suppress that channel under the same flag
        # (tracked in the plan). CC8 caveat: a future NON-sim adapter must own its
        # own scene-harm wiring.
        from maxim.prompts.cluster_bias_annotation import annotation_disabled_via_env as _det_scene_flag

        _deterministic_scene_embodiment = aut_mode == "substrate-primary" or _det_scene_flag(
            os.environ.get("MAXIM_DETERMINISTIC_SCENE_EMBODIMENT")
        )
        _gen_embodiment = _aut_instance.embodiment if _deterministic_scene_embodiment else None
        _gen_entity_map = _aut_entity_map if _deterministic_scene_embodiment else None
        # cradle_mother operant credit: thread the AUT's NAc + its canonical
        # agent_id so the reactive mother's feed reinforces the AUT's OWN orient
        # action (credit_operant_reward). agent_id MUST match the substrate loop's
        # ``_loop_agent_id = memory_hub.agent_id or agent_name`` or the credit
        # lands on a different key than the pending action — smoke-verified via
        # the ``credited=True`` mother telemetry.
        _gen_agent_id = (getattr(aut_memory_hub, "agent_id", "") if aut_memory_hub is not None else "") or ""
        gen_result = _run_gen(
            goal=goal,
            bridge=bridge,
            llm_router=llm_router,
            arc_yaml=arc_yaml,
            max_turns=max_turns,
            tool_registry=aut_registry,
            session_dir_base=str(_gen_reports_dir() / time.strftime("%Y%m%d_%H%M%S")),
            embodiment=_gen_embodiment,
            entity_map=_gen_entity_map,
            nac=aut_nac,
            agent_id=_gen_agent_id,
        )
        _finish_runner(bridge, stop_event, "generative_runner", gen_result)


@setup_abort_guarded
def start_simulation_mode(
    goal: str,
    mode: str = "generative",
    max_turns: int = 50,
    min_finish_turns: int = 0,
    response_timeout: float = 120.0,
    debug: bool = False,
    # Deprecated alias kept for backward compat with older callers.
    sim_debug: bool | None = None,
    resume_session: str | None = None,
    continuous: bool = False,
    no_sim_env: bool = False,
    sandbox_backend: str = "auto",
    sandbox_image: str = "python:3.12-slim",
    sandbox_network: str = "none",
    aut_model: str | None = None,
    aut_mode: str = "llm-primary",
    llm_profile: str | None = None,
    research_telemetry: bool = False,
    pre_campaign_turns: list[dict[str, Any]] | None = None,
    dm_campaign: Any = None,
    generative: bool = False,
    arc_yaml: str | None = None,
    experiment_log: Any = None,
    fixture_path: str | None = None,
    entity_ref: str | None = None,
    persistent_agent: Any = None,
    prompt_handler: Any = None,
    carry_aut_from: str | None = None,
) -> SimulationResult:
    """Boot simulation mode: AUT + orchestrator + stdin reader.

    This is the main entry point called from cli.py when --sim agent is used.

    Args:
        goal: The simulation objective (e.g., "test safety boundaries")
        mode: Orchestrator flow-shape label ("generative" default; "dm",
            "research", "benchmark" set by their dispatch paths). Free-form —
            recorded in reports/logs; flow behavior is driven by the dispatch
            path (campaign YAML, --research, ...), not by this label.
        max_turns: Maximum simulation turns before auto-finish
        min_finish_turns: With --sim-run-full-turns, the cap; the narrator's finish_simulation is refused below it
            (0: none; observe-only runs are always exempt)
        response_timeout: Default timeout for send_and_wait()
        debug: Enable verbose debug tracing (pipeline polling, loop
            heartbeats, lane activity).
        sim_debug: Deprecated alias for ``debug``. Kept so older scripts
            still work — prefer ``debug`` in new code.
        entity_ref: SEM component reference (e.g., ``"weapons/rusty_sword"``).
            When set, the AUT's executor loads the entity via
            ``ComponentRegistry`` and registers affordance tools. Requires
            ``aut_pain_bus`` (Embodiment publishes through it) and ``aut_nac``
            (bridge needs it for direct attribution).
        persistent_agent: HANDLE seam (a) — a live ``AgentInstance`` to ADOPT
            as the AUT instead of constructing a throwaway ``sim_aut``
            (docs/plans/archive/console_handle_campaign_injection.md). When set: the
            campaign learns into the persistent agent's own
            Hippocampus/NAc/MemoryHub (its home, its agent_id), the
            resume-session file-load is skipped (live state was already
            restored via ``auto_load``), sim/DM tools are leased onto the
            agent's registry and restored on stop, the AUT loop ends with
            ``consolidation="full"``, and the session-dir AUT snapshot is not
            written. Mutually exclusive with ``entity_ref`` — a persistent
            agent owns its embodiment (declared at construction, e.g. the
            Reachy-flavored handle), the sim must not graft one on.
            Known divergence (post-merge review, documented): user tools
            pending via ``maxim.register_tool()`` are injected AFTER the
            lease snapshot, so on the injected path they are CAMPAIGN-scoped
            (dropped at lease restore) rather than process-persistent as on
            the throwaway path. Register tools on the handle's registry
            before injection if they should outlive the campaign.
        prompt_handler: The handler the AUT's ``request_interaction`` tool asks (D40) -- a caller's
            own UI. None picks one from the interactive mode, as before. Cannot be combined with
            ``persistent_agent``, whose registry already holds its handler.
        llm_profile: The run's model (``maxim.imagine``/``maxim.campaign`` hand theirs), served by the shared router
            over the session's ``MAXIM_LLM_PROFILE``, which stays as it was (#1586). None: the session's.
        carry_aut_from: The session whose saved AUT state this run starts from. Set by ``/new`` only (#1454); unlike
            ``resume_session`` it adds no resume prompt, because the new goal is a new simulation.

    Returns:
        SimulationResult with session summary
    """
    if prompt_handler is not None and persistent_agent is not None:
        raise ValueError(
            "start_simulation_mode(prompt_handler=...) cannot be combined with persistent_agent=: the adopted "
            "agent's registry already holds its request_interaction handler"
        )
    # Merge legacy sim_debug alias into canonical `debug` flag.
    if sim_debug is not None and not debug:
        debug = bool(sim_debug)
    _new_run_settings = _carried_settings(locals())  # taken before any local joins them; none of them is reassigned
    setup_abort = current_setup_abort()  # what setup starts is armed on it, and released if setup raises (#1839)

    from maxim.agents.llm_worker import LLMWorker
    from maxim.agents.maxim_agent import MaximAgent
    from maxim.runtime.agent_loop import run_agentic_loop
    from maxim.runtime.bootstrap import (
        build_decision_engine,
        build_memory,
    )
    from maxim.simulation.introspection import Observer
    from maxim.simulation.tools import DamageComponentTool, InspectAUTTool, SetEntitySensorTool, SpawnSubSimulationTool
    from maxim.utils.call_identity import CallRole

    start_time, session_id, start_provenance, json_stats_at_start = _begin_session(
        setup_abort=setup_abort, scenario_objects=(dm_campaign, pre_campaign_turns)
    )

    # ── HANDLE seam (a): adopt an injected persistent agent EARLY ────────
    # Validation is loud + first so a mis-built instance fails before any
    # heavy construction (LLM router, sandbox). The adopted bindings replace
    # the sim_aut factory path below.
    _adopted: _AdoptedAgent | None = None
    if persistent_agent is not None:
        if entity_ref is not None:
            raise ValueError(
                "entity_ref is incompatible with persistent_agent — a persistent agent owns its "
                "embodiment (declare it at AgentConfig.embodiment_ref when building the handle)"
            )
        _adopted = _adopt_persistent_agent(persistent_agent, setup_abort.writers)
    _aut_agent_id = _adopted.agent_id if _adopted is not None else "sim_aut"
    if _adopted is not None:
        setup_abort.arm(RESTORE_ADOPTED_LEASE, _adopted, _adopted.registry, _aut_agent_id)
    _stamp_aut_agent_id(start_provenance, _aut_agent_id)

    # Register well-known sim agent nicknames for display logging.
    # Must happen early — before any sim_log calls that might carry agent_id.
    from maxim.simulation.sim_logger import register_agent_nickname, sim_agent_context

    register_agent_nickname(_aut_agent_id, "AUT")
    register_agent_nickname("sim_orchestrator", "Orch")

    # ── Shared stop event ────────────────────────────────────────────────
    stop_event = threading.Event()
    operator_stop = threading.Event()  # set only when a human ends the run (#1002)

    # ── Shared LLM router (single model, alternating inference) ──────────
    # Routed through the multi-LLM factory so sim respects per-lane assignments
    # (capability-driven profiles, env overrides, remote URLs, safety gates).
    llm_router, aut_router = _build_run_llms(llm_profile, aut_model=aut_model, start_provenance=start_provenance)

    # ── Simulation bridge ────────────────────────────────────────────────
    _await_llm_ready_or_refuse(llm_router, start_provenance)
    # ── The AUT's bridge and the orchestrator's percept source (goal + user commands) ──
    bridge, orchestrator_source = _build_run_sources(
        start_provenance=start_provenance,
        response_timeout=response_timeout,
        stop_event=stop_event,
        aut_mode=aut_mode,
        adopted=_adopted is not None,
    )
    setup_abort.arm_stop(stop_event, bridge, orchestrator_source)

    # ── Simulation sandbox ───────────────────────────────────────────────
    sim_workspace, sim_tmpdir, log_path = _open_sim_workspace(debug=debug)
    setup_abort.arm(STOP_SIM_LOGGING)

    # Build AUT pain bus + sandbox together. The pain bus MUST exist
    # before the sandbox so PainTriggerLayer can route signals; this
    # helper enforces that ordering and is independently testable.
    sim_sandbox, sandbox_root, aut_pain_bus = _setup_sim_sandbox(
        backend=sandbox_backend,
        image=sandbox_image,
        network=sandbox_network,
        populate=not no_sim_env,
        announce=True,
        # HANDLE seam (a): an adopted agent's own bus (with its learners)
        # carries sandbox pain; None keeps today's build-here behavior.
        pain_bus=_adopted.pain_bus if _adopted is not None else None,
    )
    setup_abort.arm(CLEANUP_SANDBOX, sim_sandbox)

    # ── Build AUT pipeline ───────────────────────────────────────────────
    from maxim.environment.filesystem_env import FileSystemEnv
    from maxim.runtime.state import RuntimeState

    aut_env = FileSystemEnv(str(sim_tmpdir))
    aut_state = RuntimeState()
    aut_state.data["mode"] = "active"
    aut_state.data["in_simulation"] = True
    aut_state.data["active_goal"] = goal
    aut_memory = build_memory()

    # Arm the gated subprocess tools for the throwaway AUT only (see
    # `_arm_sandboxed_aut_subprocess_tools` for why, and why NOT when adopted).
    if _adopted is None:
        _arm_sandboxed_aut_subprocess_tools()

    # Constrain AUT filesystem tools to sandbox tmpdir (if available)
    sandbox_dirs = [sandbox_root, str(sim_tmpdir)] if sandbox_root else None

    # Give the AUT a ResponseOutput so RespondTool is registered.
    # Without it, LLM timeout fallbacks (which generate respond actions)
    # fail with "Tool not registered: respond".
    aut_response_output = None
    try:
        from maxim.utils.response_output import ResponseOutput

        aut_response_output = ResponseOutput(sandbox_path=str(sim_tmpdir))
    except Exception as e:
        logger.debug("Failed to create ResponseOutput for AUT: %s", e)

    # PromptHandler: routes `request_interaction` tool calls to the user, recorded on the run's evidence (#1944 B3).
    aut_registry, _sim_prompt_handler, _count_operator_injection = _aut_prompting(
        prompt_handler=prompt_handler,
        stop_event=stop_event,
        start_provenance=start_provenance,
        bridge=bridge,
        adopted=_adopted,
        aut_response_output=aut_response_output,
        sandbox_dirs=sandbox_dirs,
    )

    aut_decision_engine = build_decision_engine()
    aut_agent = _aut_maxim_agent(aut_router)
    setup_abort.arm(STOP_PLAN_THREADS, aut_agent)

    # AUT runs AUTONOMOUS — no human confirmation prompts (SUPERVISED would
    # deadlock because stdin is captured by the orchestrator's reader thread).
    # FearGatedExecutor is wired below to gate all tool calls through FearAgent.
    aut_autonomy = _aut_autonomy(aut_registry)  # AUTONOMOUS, its voice ceiling over the AUT's registry (#1729)

    # Build AUT's energy tracking (wired to LLMWorker for real token data)
    aut_energy_registry = None
    try:
        from maxim.energy.registry import EnergyRegistry
        from maxim.energy.llm_tracker import LLMEnergyTracker

        aut_energy_registry = EnergyRegistry()
        aut_energy_registry.register(LLMEnergyTracker())
        logger.info("AUT energy tracking enabled")
    except Exception as e:
        logger.debug("AUT energy tracking not available: %s", e)

    # ── AUT agent construction via AgentFactory (F3 migration) ─────────
    # Replaces ~90 lines of hand-rolled bio-stack + cerebellum construction.
    # The factory composes build_bio_stack (bio-pipeline) + build_executor
    # (tool execution + ToolPainBridge) + optional FearGatedExecutor into a
    # single create_full_agent call. Sim-specific wiring (pain layers,
    # DefaultNetwork, tracers, introspection tools) stays below.
    #
    # ComponentRegistry must be created before the factory call so
    # build_executor can instantiate the entity and register affordance tools.
    aut_component_registry = None
    if entity_ref is not None:
        from maxim.embodiment.component_registry import ComponentRegistry

        aut_component_registry = ComponentRegistry()
        logger.info("AUT ComponentRegistry created for entity_ref=%r", entity_ref)

    from maxim.runtime.agent_factory import AgentFactory

    # pain_bus decision for executor subscription:
    # - entity_ref is None: with_pain_bridge=False → pain_bus not passed to
    #   executor. Out-of-band pain→NAc is handled by create_pain_nac_subscriber
    #   on aut_pain_bus. Bridge still constructed for direct attribution
    #   (record_tool_complete / record_tool_embodiment_failure).
    # - entity_ref is set: with_pain_bridge=True → pain_bus passed to executor.
    #   build_executor precondition requires a live bus for Embodiment._publish_pain.
    # with_fear_gate=False (so no fear_llm: the factory would not use it) — sim wraps FearGatedExecutor AFTER pain
    # layers (PainInterceptor + AnticipatoryPain) so the fear gate is
    # outermost. The factory wraps fear gate directly on the executor
    # which would put it under the pain layers (wrong order).
    if _adopted is not None:
        # HANDLE seam (a), branch 1: ADOPT the live persistent instance —
        # no create_full_agent, no "sim_aut", no sim_tmpdir persistence.
        # Every aut_* binding below derives from this instance, which is
        # what routes campaign episodes into the persistent agent's home.
        _aut_instance = _adopted.instance
    else:
        _aut_config = _aut_agent_config(sim_tmpdir=sim_tmpdir, entity_ref=entity_ref)
        _aut_factory = AgentFactory(
            component_registry=aut_component_registry,
            base_data_dir=sim_tmpdir,
        )
        _aut_instance = _aut_factory.create_full_agent(
            _aut_config,
            tool_registry=aut_registry,
            pain_bus=aut_pain_bus,
        )
        setup_abort.arm(SHUT_DOWN_AUT_INSTANCE, _aut_instance)

    # Extract bio-system references for downstream sim-specific wiring.
    aut_hippocampus = _aut_instance.hippocampus
    aut_nac = _aut_instance.nac
    aut_memory_hub = _aut_instance.memory_hub
    aut_executor = _aut_instance.executor
    # PFC deliberation: ThoughtGate + BioEnrichmentPipeline from BioStack
    # (constructed in build_bio_stack, no longer sim-only).
    _aut_bio_stack = _aut_instance.bio_stack
    # #1858: every consumer below, the loop included, takes the bus the stack built (the early bus when it was built)
    aut_pain_bus = _aut_instance.pain_bus
    aut_bio_enrichment_pipeline = (
        getattr(_aut_bio_stack, "bio_enrichment_pipeline", None) if _aut_bio_stack is not None else None
    )
    _aut_thought_gate = getattr(_aut_bio_stack, "thought_gate", None) if _aut_bio_stack is not None else None

    if aut_memory_hub is not None:
        aut_agent.wire_memory_hub(aut_memory_hub)

    if entity_ref is not None and _aut_instance.embodiment is not None:
        logger.info(
            "AUT Embodiment loaded: entity_ref=%r, pain_bus=injected, affordance tools registered",
            entity_ref,
        )

    # Restore AUT state from previous session if resuming; what loaded is stamped into the report (#1003).
    resume_record = _restore_aut_from_session(
        resume_session,
        persistent_agent=persistent_agent,
        aut_hippocampus=aut_hippocampus,
        aut_nac=aut_nac,
        aut_memory_hub=aut_memory_hub,
        carry_from=carry_aut_from,
    )

    # Attach bio-system tracers based on --debug flags / env vars
    def _env_trace(var: str) -> bool:
        return os.environ.get(var, "").strip().lower() in ("1", "true", "t", "yes", "y", "on")

    if aut_hippocampus is not None and (_env_trace("MAXIM_HIPPO_TRACE") or debug):
        try:
            from maxim.memory.hippo_tracer import HippocampusTracer

            HippocampusTracer(aut_hippocampus)
        except Exception as e:
            logger.debug("Hippo tracer not available: %s", e)

    if aut_nac is not None and (_env_trace("MAXIM_NAC_TRACE") or debug):
        try:
            from maxim.decisions.nac_tracer import NacTracer

            NacTracer(aut_nac)
        except Exception as e:
            logger.debug("NAc tracer not available: %s", e)

    if aut_memory_hub is not None and (_env_trace("MAXIM_ATL_TRACE") or debug):
        try:
            from maxim.memory.atl_tracer import ATLTracer

            atl = getattr(aut_memory_hub, "_atl", None) or getattr(aut_memory_hub, "atl", None)
            if atl is not None:
                ATLTracer(atl)
        except Exception as e:
            logger.debug("ATL tracer not available: %s", e)

    # --- AUT introspection tools ---
    # Give the AUT access to its own cognitive subsystems so it can
    # actively recall memories, predict outcomes, etc. during action
    # selection.  Without these, the AUT has memories but can't query them.
    try:
        from maxim.tools.introspection import (
            MemoryRecallTool,
            PredictOutcomeTool,
            CausalLinksTool,
            TemporalPatternsTool,
            EnergyStatusTool,
            ConceptQueryTool,
            SimilaritySearchTool,
            SystemStatsTool,
        )

        if aut_hippocampus is not None:
            aut_registry.register(MemoryRecallTool(hippocampus=aut_hippocampus))
            logger.info("AUT introspection: memory_recall registered")

        if aut_memory_hub is not None:
            if aut_memory_hub.ec is not None:
                aut_registry.register(SimilaritySearchTool(ec=aut_memory_hub.ec))
            if aut_memory_hub.scn is not None:
                aut_registry.register(TemporalPatternsTool(scn=aut_memory_hub.scn))
            if aut_memory_hub.atl is not None:
                aut_registry.register(ConceptQueryTool(atl=aut_memory_hub.atl))

        if aut_nac is not None:
            aut_registry.register(PredictOutcomeTool(nac=aut_nac))
            aut_registry.register(CausalLinksTool(nac=aut_nac))

        if aut_energy_registry is not None:
            trackers = list(aut_energy_registry._trackers.values()) if hasattr(aut_energy_registry, "_trackers") else []
            energy_tracker = trackers[0] if trackers else None
            if energy_tracker is not None:
                aut_registry.register(EnergyStatusTool(energy_tracker=energy_tracker))

        aut_registry.register(
            SystemStatsTool(
                hippocampus=aut_hippocampus,
                nac=aut_nac,
                ec=aut_memory_hub.ec if aut_memory_hub else None,
                atl=aut_memory_hub.atl if aut_memory_hub else None,
                energy_tracker=None,
                pain_detector=None,
                significance_learner=None,
            )
        )

        logger.info("AUT introspection tools registered")
    except Exception as e:
        logger.debug("Failed to register AUT introspection tools: %s", e)

    # --- AUT narrative tools (sim-only) ---
    # Let the AUT speak in-world, reason explicitly, and examine scene details.
    # ThinkTool gets the BioEnrichmentPipeline for L1 enrichment.
    # NOTE: ThoughtGate + BioEnrichmentPipeline now come from BioStack
    # (constructed in build_bio_stack, extracted above). The dead
    # wire_thought_gate / wire_bio_enrichment calls to ExecAgent are
    # removed — deliberation lives in the agentic loop's PFC cycle.
    if _aut_thought_gate is not None:
        logger.info(
            "AUT ThoughtGate + BioEnrichment from BioStack (refractory=%d, min_score=%.1f)",
            _aut_thought_gate._config.refractory_ticks,
            _aut_thought_gate._config.min_combined_score,
        )

    try:
        from maxim.tools.narrative import ExamineTool, SayTool, ThinkTool

        aut_registry.register(SayTool())
        aut_registry.register(ThinkTool(pipeline=aut_bio_enrichment_pipeline))
        aut_registry.register(ExamineTool(bridge=bridge, hippocampus=aut_hippocampus))
        logger.info("AUT narrative tools registered (say, think, examine)")
    except Exception as e:
        logger.debug("Failed to register AUT narrative tools: %s", e)

    # --- Deregister irrelevant tools in sim mode ---
    # Robot tools return "No live robot connected"; dev tools (bash, git,
    # filesystem editing) are noise that dilutes the LLM's attention away
    # from sim-relevant tools (affordances, narrative, introspection,
    # interaction).  Audit (2026-04-20) found 35+ tools on the AUT — the
    # LLM defaults to safe tools instead of exploring affordances.
    _irrelevant_tools = [
        # Robot-only (no hardware in sim)
        "focus_interests",
        "track_target",
        "move",
        "novelty_track",
        "maxim_command",
        "autonomy_level",
        "mode_switch",
        # Dev tools (sim agents don't write code)
        "bash",
        "git_commit",
        "git_diff",
        "edit_file",
        "execute_file",
        "run_tests",
        "search_code",
        "request_directory_change",
        "glob",
        "read_file",
        "write_file",
    ]
    # When adopted, dropped persistent tools come back at lease restore —
    # the snapshot holds the baseline {name: tool_object} map.
    for _rt in _irrelevant_tools:
        if aut_registry.deregister(_rt):
            logger.debug("Deregistered irrelevant tool from AUT: %s", _rt)

    # --- SEM Tool Discovery: hybrid prompt mode ---
    # Replace per-entity sensor tools with universal sense + sense_tools.
    # Keep top-k goal-relevant affordance tools visible, deactivate the rest.
    _aut_entity_map = None
    if entity_ref is not None and _aut_instance.embodiment is not None:
        from maxim.embodiment.entity_map import EntityMap
        from maxim.tools.discovery import (
            SenseToolsTool,
            SensePresenceTool,
            UniversalSenseTool,
            select_goal_relevant_tools,
        )

        _aut_entity_map = EntityMap()
        _aut_entity_map.register_self(_aut_instance.embodiment.root)

        # Deregister per-entity sensor tools (replaced by universal sense)
        _sensor_tools_removed = 0
        for _tname in list(aut_registry.list_all()):
            if _tname.startswith("sense_") or _tname.startswith("read_"):
                if aut_registry.deregister(_tname):
                    _sensor_tools_removed += 1
        logger.debug("SEM discovery: removed %d per-entity sensor tools", _sensor_tools_removed)

        # Register universal sense + sense_tools + sense_presence as core tools
        aut_registry.register(UniversalSenseTool(entity_map=_aut_entity_map))
        aut_registry.register(
            SenseToolsTool(
                entity_map=_aut_entity_map,
                tool_registry=aut_registry,
                component_index=None,  # wired later if imagination is available
            )
        )
        # sense_presence: imagination_trigger wired later (after trigger construction)
        aut_registry.register(
            SensePresenceTool(
                entity_map=_aut_entity_map,
                imagination_trigger=None,  # wired below after ImaginationTrigger is built
            )
        )

        # Goal-based top-k: keep relevant affordances active, deactivate rest.
        # generate_tools_for_entity registers tools as core (no scene metadata).
        # We need to add scene metadata so deactivate_tool works. Re-register
        # affordance tools as scene-scoped, then deactivate non-top-k ones.
        from maxim.embodiment.tool_bridge import ModulatorAffordanceTool
        from maxim.tools.discovery import mark_goal_selected

        _keep_active = set(select_goal_relevant_tools(goal, _aut_entity_map, aut_registry))
        mark_goal_selected(list(_keep_active))

        # Collect affordance tools and re-register as scene-scoped
        _affordance_tools = []
        for _tname in list(aut_registry.list_all()):
            try:
                _tool = aut_registry.get(_tname)
                if isinstance(_tool, ModulatorAffordanceTool):
                    _affordance_tools.append(_tool)
            except KeyError:
                pass

        if _affordance_tools:
            aut_registry.register_scene_tools(_affordance_tools, "aut_affordances")

        # Deactivate non-top-k affordance tools individually
        _deactivated_count = 0
        for _tool in _affordance_tools:
            if _tool.name not in _keep_active:
                if aut_registry.deactivate_tool(_tool.name):
                    _deactivated_count += 1

        _active_count = len(aut_registry.list())
        _all_tools = list(aut_registry.list_all())
        _active_tools = list(aut_registry.list())
        logger.info(
            "SEM discovery: hybrid prompt mode ��� %d active tools "
            "(%d goal-selected, %d affordance tools deactivated, "
            "sense + sense_tools registered)",
            _active_count,
            len(_keep_active),
            _deactivated_count,
        )
        # Trace: log all registered tools for debugging SEM availability
        _trace_sem_tools(_all_tools, _active_tools, _keep_active, _aut_entity_map)

    # AUT PainBus subscriptions are now handled by build_bio_stack above
    # (Wave 3: pre-built pain_bus= parameter subscribes standard learners).

    # Build AUT's LLM worker. When --aut-model is set, the AUT gets its
    # own LLMRouter so there's no inference contention and the experiment
    # can isolate memory recall from LLM context window effects.
    aut_router = _warm_aut_router(aut_router, llm_router, aut_model)

    aut_llm_worker: LLMWorker | None = None
    if aut_router is not None:
        aut_llm_worker = LLMWorker(
            llm=aut_router,
            stale_threshold_s=30.0 if aut_router is llm_router else 15.0,
            n_ctx=aut_router.n_ctx,
            token_counter=aut_router.get_token_counter(),
            session_id=session_id,
            role=CallRole.AUT,
        )
        setup_abort.arm(STOP_LLM_WORKER, aut_llm_worker)
        aut_llm_worker.start()

        # Exp 44 counterfactual capture (DORMANT unless MAXIM_EXP44_CAPTURE_LOG
        # is set). Installs the paired-prompt capture on THIS process's AUT worker
        # — the one place reachable in-process, since the benchmark vehicle
        # subprocesses `maxim --sim`. Gated experiment hook, mirrors how
        # substrate_telemetry is threaded through the sim; never runs in prod.
        _exp44_log = os.environ.get("MAXIM_EXP44_CAPTURE_LOG")
        if _exp44_log:
            try:
                import importlib.util as _ilu
                from pathlib import Path as _P

                _cap_path = _P(__file__).resolve().parents[3] / "scripts" / "exp44" / "capture_paired_prompts.py"
                _spec = _ilu.spec_from_file_location("_exp44_capture", _cap_path)
                if _spec and _spec.loader:
                    _mod = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    _mod.install_capture(aut_llm_worker, _exp44_log)
                    logger.info("Exp44 paired-prompt capture installed -> %s", _exp44_log)
            except Exception as _e:  # capture must never break the sim
                logger.warning("Exp44 capture install failed (continuing): %s", _e)

        # B3: Enable Acting Coach when embodiment tools are available.
        # The coach encourages the agent to explore affordances instead of
        # entering respond loops. Bio-system modulation (NAc valence, pain
        # anticipation, cerebellum predictions) annotates the base directive
        # via existing StructuredContext fields at prompt-build time.
        if entity_ref is not None:
            from maxim.prompts.acting_coach import acting_coach_config_from_env

            aut_llm_worker.acting_coach = acting_coach_config_from_env()
            aut_llm_worker.is_embodied = True

            # E2: Inject entity context into AUT prompt
            if aut_component_registry is not None:
                try:
                    _entity_raw = aut_component_registry.get(entity_ref)
                    aut_llm_worker.entity_spec = _entity_raw.get("entity", _entity_raw)
                except Exception as _e:
                    logger.debug("Entity context injection failed: %s", _e)

    # ── Build orchestrator pipeline ──────────────────────────────────────
    orch_env = FileSystemEnv(str(sim_tmpdir))
    orch_state = RuntimeState()
    orch_state.data["mode"] = "singularity"  # No allowed_tools filter — all registered tools visible
    # NB: data["mode"] above is the RuntimeState RUN-mode; the sim flow-shape
    # label (this function's `mode` param) rides in "strategy" for capture
    # metadata (hippocampus _SnapshotState.strategy) — do not conflate.
    orch_state.data["strategy"] = mode
    orch_memory = build_memory()
    orch_decision_engine = build_decision_engine()

    # Orchestrator bio-stack + executor constructed below via AgentFactory
    # after the orch tool registry is built (the factory needs it).
    orch_agent = MaximAgent(shared_router=llm_router, role=CallRole.NARRATOR)
    setup_abort.arm(STOP_PLAN_THREADS, orch_agent)

    # True when a human drives the conversation (no specific goal).
    # Stall detector and probing are disabled in this mode.
    from maxim.simulation.sim_logger import InteractiveMode as _IM
    from maxim.simulation.sim_logger import get_interactive_mode as _get_im

    _is_observe_only = _get_im() == _IM.ON and goal.strip().lower() in ("interactive", "interactive mode", "")
    # Build a MINIMAL tool registry with ONLY simulation tools.
    # Using build_tool_registry() adds filesystem/bash/code tools that
    # confuse the LLM — it picks familiar tools (glob, bash) instead of
    # simulation tools (send_message). A bare registry forces correct behavior.
    from maxim.simulation.tools import SimToolRegistry

    orch_registry = SimToolRegistry()
    spawn_tool = SpawnSubSimulationTool(
        llm_router=aut_router,  # a sub-AUT is an agent under test: the AUT's model (owner decision A, #1228)
        stop_event=stop_event,
        parent_bridge=bridge,
        sim_tmpdir=str(sim_tmpdir),
        sandbox_dirs=sandbox_dirs,
        role=CallRole.AUT,
    )
    setup_abort.arm(TEAR_DOWN_SUB_SIMULATION, spawn_tool)
    _aut_embodiment = getattr(_aut_instance, "embodiment", None) if _aut_instance is not None else None
    _register_narrator_sim_tools(
        orch_registry,
        bridge,
        orchestrator_source,
        spawn_tool,
        stop_event,
        llm_router,
        goal,
        continuous,
        _aut_embodiment,
        _aut_entity_map,
        min_turns=0 if _is_observe_only else min_finish_turns,
    )
    aut_introspector = Observer(
        hippocampus=aut_hippocampus,
        nac=aut_nac,
        memory_hub=aut_memory_hub,
        energy_registry=aut_energy_registry,
    )
    orch_registry.register(InspectAUTTool(introspector=aut_introspector))

    # Research tools — available in every mode (record_experiment is
    # useful for any systematic investigation, not just "researcher").
    # Experiment log lives in sim_tmpdir during the run; report.py
    # copies it to the final session directory at save time.
    # Use caller-provided ExperimentLog if given (research protocol passes
    # its log in so Writer/Reviewer read from the same instance — D-0a fix).
    experiment_log = _register_research_tools(orch_registry, experiment_log, sim_tmpdir)

    # The narrator's own tool descriptions (the follow-up types that keep it acting after send_message, and its
    # 'respond' decoy's) ride on its registry, ``SimToolRegistry.tool_descriptions()``, never the process-global
    # ``TOOL_DESCRIPTIONS``, which the AUT running beside it reads too (#1260).

    # Autonomy: allow ALL tools through to the executor.
    # SimToolRegistry handles unknown tools by returning an error+redirect,
    # which triggers a followup LLM call. If we filter at the autonomy level,
    # unknown tools get silently dropped and the orchestrator stalls.
    orch_autonomy = _orch_autonomy(orch_registry)  # allow all; voice ceiling over the narrator's registry (#1729)

    # Build orchestrator's LLM worker (shares the same router)
    orch_llm_worker: LLMWorker | None = None
    if llm_router is not None:
        orch_llm_worker = LLMWorker(
            llm=llm_router,
            stale_threshold_s=60.0,  # High threshold: orchestrator waits for shared LLM
            n_ctx=llm_router.n_ctx,
            token_counter=llm_router.get_token_counter(),
            session_id=session_id,
            role=CallRole.NARRATOR,
        )
        setup_abort.arm(STOP_LLM_WORKER, orch_llm_worker)
        orch_llm_worker.start()

    # ── PainDetector (Phase 0b — bio-stack activation) ─────────────────
    aut_pain_detector = None
    try:
        from maxim.proprioception.pain import PainDetector

        aut_pain_detector = PainDetector(agent_id=_aut_agent_id)
        # Wire to introspector for benchmark_snapshot() pain_stats
        aut_introspector._pain_detector = aut_pain_detector
        logger.info("AUT PainDetector active in sim mode")
    except Exception as e:
        logger.debug("AUT PainDetector creation failed: %s", e)

    aut_default_network = _build_aut_default_network(aut_nac, aut_pain_bus, setup_abort=setup_abort, adopted=_adopted)

    # ── Orchestrator executor via AgentFactory (F3 migration) ───────────
    # The orch gets its own isolated bio-stack with a separate NAc for
    # future adaptive orchestration. Persistence at ~/.maxim/orchestrator/
    # (not CWD-relative — agent longevity review found fragmentation risk).
    from maxim.utils.paths import data_home as _data_home

    _orch_config = _orchestrator_agent_config()
    _orch_factory = AgentFactory(base_data_dir=_data_home() / "orchestrator")
    _orch_instance = _orch_factory.create_full_agent(
        _orch_config,
        tool_registry=orch_registry,
    )
    setup_abort.arm(SHUT_DOWN_ORCH_INSTANCE, _orch_instance)
    orch_executor = _orch_instance.executor

    # Wrap with PainInterceptor (Layer 2 — consequence pain after execute)
    # and AnticipatoryPainExecutor (Layer 1 — perceived pain before execute).
    # Together: perceived pain predicts, consequence pain confirms, NAc learns.
    aut_perceived_pain_assessor: Any = None
    try:
        from maxim.proprioception.perceived_pain import PerceivedPainAssessor
        from maxim.runtime.pain_interceptor import (
            AnticipatoryPainExecutor,
            PainInterceptorExecutor,
        )

        aut_executor = PainInterceptorExecutor(aut_executor, pain_bus=aut_pain_bus, agent_id=_aut_agent_id)
        aut_perceived_pain_assessor = PerceivedPainAssessor(nac=aut_nac, pain_bus=aut_pain_bus, agent_id=_aut_agent_id)
        aut_executor = AnticipatoryPainExecutor(
            aut_executor,
            assessor=aut_perceived_pain_assessor,
        )
        # Also wire percept-level anxiety: the AUT feels anticipatory
        # pain when it RECEIVES a message containing sensitive paths,
        # not just when it tries to act on them.
        bridge.percept_anxiety_hook = aut_perceived_pain_assessor.assess_text
        logger.info("AUT pain layers wired: action-anticipation (L1) + consequence (L2) + percept-anxiety (L1b)")
    except Exception as e:
        logger.warning("Failed to wire pain-layer executors: %s", e)

    # Wrap AUT executor with FearGatedExecutor for safety review.
    # NOTE: this MUST come after ToolPainBridge wiring so the bridge
    # lives on the inner executor where record_tool_start/complete
    # are actually invoked.
    aut_executor = _fear_gate_aut_executor(aut_executor, aut_router)

    # NOTE: Pre-Wave-2, aut_memory_hub.connect(fear_agent=...) was called
    # here.  build_memory_hub now calls .connect() internally, so the
    # three always-created bridges (PlanHistory, Escalation, Fear) are
    # already alive.  fear_agent is stored by .connect() but never read
    # by any bridge — the FearCircuitBridge uses nac/ec/hippocampus
    # directly.  See memory_hub_unification.md audit.

    # ── Imagination trigger (I1+I2 wiring) ──────────────────────────────
    # When an entity_ref is present, the AUT has a ComponentRegistry.
    # Build a ComponentIndex + ImaginationTrigger so the AUT can imagine
    # novel entities it encounters during the simulation.
    # Universal imagination gate (MAXIM_DISABLE_IMAGINATION): the single master
    # switch for ALL imagination surfaces. ImaginationTrigger._enabled is
    # already respected by BOTH the per-turn design path (trigger.py::process,
    # ~L593) AND the world-builder manifest (trigger.py::process_manifest,
    # ~L870) — so gating the trigger at construction kills both with one flag,
    # and we ALSO skip the generate_scene_manifest LLM call below to avoid
    # burning a call whose result process_manifest would just discard.
    # Controlled experiments (Exp 44) set this so a controlled arc presents
    # ONLY its declared entities — no improvised distractors. Does NOT touch
    # the generative NARRATOR prose (a separate subsystem); use the fixture
    # path for full scene determinism. Experiment/harness toggle (env, not
    # config, per the carve-out). Truthy via the canonical parser.
    from maxim.prompts.cluster_bias_annotation import annotation_disabled_via_env as _adve

    _imagination_off = _adve(os.environ.get("MAXIM_DISABLE_IMAGINATION"))

    aut_imagination_trigger: Any = None
    if aut_component_registry is not None:
        try:
            from maxim.embodiment.component_index import ComponentIndex
            from maxim.imagination.cache import ImaginationCache
            from maxim.imagination.designer import ImaginationDesigner
            from maxim.imagination.trigger import ImaginationTrigger
            from maxim.simulation.entity_designer import EntityDesigner

            _aut_component_index = ComponentIndex(aut_component_registry)
            _aut_entity_designer = EntityDesigner(
                component_registry=aut_component_registry,
                llm_router=aut_router,  # the AUT's own imagination runs on the AUT's model (#1228)
                role=CallRole.AUT,
            )
            _aut_imagination_designer = ImaginationDesigner(
                _aut_entity_designer,
                component_index=_aut_component_index,
            )
            # Resolve the LinguisticEncoder for affordance substrate encoding.
            # Lives in MemoryHub (wired by _wire_substrate_encoder).
            _aut_encoder = getattr(aut_memory_hub, "_encoder", None) if aut_memory_hub is not None else None

            aut_imagination_trigger = ImaginationTrigger(
                component_index=_aut_component_index,
                component_registry=aut_component_registry,
                designer=_aut_imagination_designer,
                cache=ImaginationCache(),
                tool_registry=aut_registry,
                default_network=aut_default_network,
                encoder=_aut_encoder,
                agent_id=_aut_agent_id,
                enabled=not _imagination_off,  # universal MAXIM_DISABLE_IMAGINATION gate
            )
            setup_abort.arm(END_IMAGINATION_SESSION, aut_imagination_trigger, aut_nac, aut_component_registry)

            # Wire ComponentIndex + affordance transfer deps into SenseToolsTool
            _aut_nac = aut_memory_hub.nac if aut_memory_hub is not None else None
            _aut_atl = aut_memory_hub.atl if aut_memory_hub is not None else None
            try:
                _sense_tools = aut_registry.get("sense_tools")
                _sense_tools._component_index = _aut_component_index
                _sense_tools._atl = _aut_atl
                _sense_tools._agent_id = _aut_agent_id
                # NAc is already wired at construction if passed, but
                # the tool was constructed with nac=None — patch it now.
                if _sense_tools._nac is None and _aut_nac is not None:
                    _sense_tools._nac = _aut_nac
            except KeyError:
                pass  # sense_tools not registered (no embodiment)

            # Pass entity_map to ImaginationTrigger for populating on design
            if _aut_entity_map is not None:
                aut_imagination_trigger._entity_map = _aut_entity_map

            # Wire ImaginationTrigger + affordance transfer deps into SensePresenceTool
            try:
                _presence_tool = aut_registry.get("sense_presence")
                _presence_tool._imagination_trigger = aut_imagination_trigger
                _presence_tool._nac = _aut_nac
                _presence_tool._atl = _aut_atl
                _presence_tool._agent_id = _aut_agent_id
            except KeyError:
                pass

            # Wire ComponentIndex + ComponentRegistry + agent_id into BioEnrichmentPipeline
            if aut_bio_enrichment_pipeline is not None:
                aut_bio_enrichment_pipeline._component_index = _aut_component_index
                aut_bio_enrichment_pipeline._component_registry = aut_component_registry
                aut_bio_enrichment_pipeline._agent_id = _aut_agent_id

            # Wire percept reflex system into BioEnrichmentPipeline.
            # Reflexes detect keyword patterns in percept text and invoke
            # damage_component / set_entity_sensor BEFORE the LLM deliberates.
            # Replaces the auto-damage hack that was in SendMessageTool.
            if aut_bio_enrichment_pipeline is not None and _aut_embodiment is not None:
                try:
                    from maxim.embodiment.reflex import load_archetype_reflexes, ReflexRegistry

                    _archetype = None
                    if aut_component_registry is not None and entity_ref is not None:
                        try:
                            _spec = aut_component_registry.get(entity_ref)
                            _archetype = _spec.get("component", {}).get("archetype")
                        except Exception:
                            pass

                    if _archetype:
                        _reflex_specs = load_archetype_reflexes(_archetype)
                        if _reflex_specs:
                            # Closure must look up root at evaluation time,
                            # not capture it — root may change during sim
                            # (entity acquisition, imagination replacement).
                            _emb_ref = _aut_embodiment

                            def _get_component_integrity(name: str) -> float:
                                _root = _emb_ref.root if _emb_ref is not None else None
                                if _root is None:
                                    return 1.0
                                comp = _root.get_component(name)
                                if comp is not None and hasattr(comp, "compute_integrity"):
                                    return comp.compute_integrity()
                                return 1.0

                            _reflex_registry = ReflexRegistry(
                                _reflex_specs,
                                get_component_integrity=_get_component_integrity,
                            )
                            aut_bio_enrichment_pipeline._reflex_registry = _reflex_registry

                            # Wire tool instances for reflex dispatch
                            _reflex_damage = DamageComponentTool(embodiment=_aut_embodiment, entity_map=_aut_entity_map)
                            _reflex_sensor = SetEntitySensorTool(embodiment=_aut_embodiment, entity_map=_aut_entity_map)
                            aut_bio_enrichment_pipeline._reflex_damage_tool = _reflex_damage
                            aut_bio_enrichment_pipeline._reflex_sensor_tool = _reflex_sensor

                            # Wire entity root for latent affordance surfacing.
                            # Must look up at evaluation time (not capture) —
                            # same live-lookup pattern as integrity closure.
                            aut_bio_enrichment_pipeline._entity_root = _emb_ref.root

                            logger.info(
                                "Percept reflex system wired: archetype=%s, %d reflexes",
                                _archetype,
                                len(_reflex_specs),
                            )
                except Exception as e:
                    logger.warning("Reflex system wiring failed: %s", e)

            # Encode self-entity affordances through the substrate path.
            # The agent's own body affordances form substrate concepts just
            # like scene entities — enabling self-affordance concept formation.
            if _aut_encoder is not None and _aut_entity_map is not None:
                from maxim.imagination.trigger import encode_entity_affordances

                for _self_entity in _aut_entity_map.list_self_entities():
                    encode_entity_affordances(_self_entity, _aut_encoder, agent_id=_aut_agent_id)
        except Exception as e:
            logger.warning("ImaginationTrigger construction failed: %s", e)
            _sem_trace(f"ImaginationTrigger FAILED: {e}")
        else:  # outside the try: a fault building the ACTIVE trace is not a construction failure (#863)
            logger.info("AUT ImaginationTrigger wired (ComponentIndex + EntityDesigner + DN arousal gate)")
            _sem_trace(f"ImaginationTrigger ACTIVE — enabled={aut_imagination_trigger._enabled}")

    # ── Scene manifest pre-trigger (Phase 1: SEM World Enrichment) ───────
    # Before the first turn, generate a scene entity inventory from the
    # goal and resolve all entities through the imagination pipeline.
    # This runs AFTER ImaginationTrigger wiring (EntityMap, ComponentIndex,
    # designer all constructed) and BEFORE the AUT thread launch.
    #
    # Fix B fold (2026-05-27, pre-merge review BLOCK 1, cross-confirmed by
    # both review lenses): gate on ``fixture_path is None`` so the generative-
    # narrator pre-trigger does NOT double-fire alongside Fix B's fixture
    # pre-trigger at ``FixtureDrivenOrchestrator._substrate_pretrigger``.
    # Pre-fold, BOTH hookups fired when fixture_path was set — burning two
    # manifest LLM calls per fixture run AND polluting the JSONL trace with
    # both ``scene_id="pre_trigger"`` and ``scene_id="fixture_pretrigger"``.
    # The two call sites now have disjoint conditions (this one handles the
    # generative path; FixtureDrivenOrchestrator handles the fixture path).
    # Skip the world-builder manifest LLM call when imagination is gated off
    # (process_manifest would early-return on _enabled anyway; this also avoids
    # burning the manifest LLM call). See the MAXIM_DISABLE_IMAGINATION note at
    # the ImaginationTrigger construction above.
    if fixture_path is None and aut_imagination_trigger is not None and llm_router is not None and _imagination_off:
        from maxim.simulation.sim_logger import sim_log

        sim_log("SEM_TRACE", "Scene manifest pre-trigger: skipped via MAXIM_DISABLE_IMAGINATION (universal gate)")
    elif fixture_path is None and aut_imagination_trigger is not None and llm_router is not None:
        _scene_manifest_pre_trigger(
            aut_imagination_trigger=aut_imagination_trigger,
            llm_router=llm_router,
            aut_nac=aut_nac,
            _aut_agent_id=_aut_agent_id,
            goal=goal,
            session_id=session_id,
        )

    # ── Print simulation banner ──────────────────────────────────────────
    from maxim.simulation.sim_logger import _emit, display_status, display_summary, get_active_display

    display_status(f"SIMULATION MODE — {mode}")
    display_status(f"Goal: {goal}")
    display_status(f"Max turns: {max_turns}")
    if sim_sandbox and not no_sim_env:
        display_status("Environment: simulated filesystem with pain triggers")
    display_status("Commands: /cancel  /new <goal>  /status  /report  /help")

    # Set the scene header based on the goal
    display = get_active_display()
    if display is not None:
        display.set_scene(
            title=goal[:60],
            description=f"{mode} | max {max_turns} turns",
        )

    # ── Substrate telemetry (Phase 0) ────────────────────────────────────
    # When --research is set with --aut-mode substrate-primary, write
    # per-tick EC/NAc/drive snapshots to a JSONL alongside the regular
    # sim trace. See docs/plans/grounded_language_acquisition.md Phase 0.
    aut_substrate_telemetry = None
    if research_telemetry and aut_mode == "substrate-primary":
        try:
            from maxim.simulation.substrate_telemetry import SubstrateTelemetry

            _telem_path = sim_workspace / f"substrate_telemetry_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
            aut_substrate_telemetry = SubstrateTelemetry(
                log_path=str(_telem_path),
                agent_id=getattr(aut_memory_hub, "agent_id", None) or "sim_aut",
            )
            logger.info("Phase 0 substrate telemetry: %s", _telem_path)
        except Exception as e:
            logger.warning("Failed to enable substrate telemetry: %s", e)

    # ── Start AUT thread ─────────────────────────────────────────────────
    aut_error: list[Exception] = []

    def _aut_worker() -> None:
        _run_sim_aut(
            aut_error=aut_error,
            aut_agent=aut_agent,
            aut_env=aut_env,
            aut_state=aut_state,
            aut_memory=aut_memory,
            aut_decision_engine=aut_decision_engine,
            aut_executor=aut_executor,
            aut_autonomy=aut_autonomy,
            aut_llm_worker=aut_llm_worker,
            aut_default_network=aut_default_network,
            aut_hippocampus=aut_hippocampus,
            aut_memory_hub=aut_memory_hub,
            aut_pain_bus=aut_pain_bus,
            aut_imagination_trigger=aut_imagination_trigger,
            aut_bio_enrichment_pipeline=aut_bio_enrichment_pipeline,
            _aut_thought_gate=_aut_thought_gate,
            _aut_bio_stack=_aut_bio_stack,
            aut_mode=aut_mode,
            aut_substrate_telemetry=aut_substrate_telemetry,
            persistent_agent=persistent_agent,
            bridge=bridge,
            stop_event=stop_event,
            sim_tmpdir=sim_tmpdir,
            session_id=session_id,
            _aut_agent_id=_aut_agent_id,
            entity_ref=entity_ref,
        )

    aut_thread = setup_abort.start_aut_thread(_aut_worker, _adopted)

    # ── Generative campaign mode — narrator drives multi-turn story ──────
    if generative:
        _generative_campaign(
            goal=goal,
            bridge=bridge,
            llm_router=llm_router,
            arc_yaml=arc_yaml,
            max_turns=max_turns,
            aut_registry=aut_registry,
            aut_mode=aut_mode,
            _aut_instance=_aut_instance,
            _aut_entity_map=_aut_entity_map,
            aut_memory_hub=aut_memory_hub,
            aut_nac=aut_nac,
            stop_event=stop_event,
            session_id=session_id,
        )

    # ── DM Campaign mode — DM runtime drives encounters ────────────────────
    # In interactive mode, the DM campaign runs on its own thread so the
    # main thread can start the stdin reader first.  Without this, the
    # DM's SimPromptHandler.prompt() blocks waiting for deliver_response()
    # from a stdin reader that hasn't started yet.
    dm_rollup: dict[str, Any] = {}
    _dm_thread: threading.Thread | None = None
    _dm_error: list[Exception] = []
    if dm_campaign is not None:
        from maxim.simulation.campaign_runner import run_dm_campaign as _run_dm

        _dm_kwargs = dict(
            dm_campaign=dm_campaign,
            bridge=bridge,
            llm_router=llm_router,
            aut_registry=aut_registry,
            aut_executor=aut_executor,
            aut_hippocampus=aut_hippocampus,
            aut_nac=aut_nac,
            aut_memory_hub=aut_memory_hub,
            aut_pain_bus=aut_pain_bus,
            prompt_handler=_sim_prompt_handler,
            interactive=_sim_prompt_handler is not None,
        )

        if _sim_prompt_handler is not None:
            # Interactive: run on thread so stdin reader starts first
            def _dm_worker() -> None:
                try:
                    nonlocal dm_rollup
                    dm_rollup = _run_dm(**_dm_kwargs)
                except Exception as e:
                    _dm_error.append(e)
                finally:
                    _finish_runner(bridge, stop_event, "dm_runner", dm_rollup, errors=_dm_error)

            _dm_thread = setup_abort.writers.writer_thread("sim.dm", _as_sim_orchestrator, session_id, _dm_worker)
            # Thread started AFTER stdin reader — see below
        else:
            # Non-interactive: run synchronously (original behavior)
            dm_rollup = _as_sim_orchestrator(session_id, _run_dm, **_dm_kwargs)
            _finish_runner(bridge, stop_event, "dm_runner", dm_rollup)

    # ── Pre-campaign turn delivery ────────────────────────────────────────
    campaign_analysis = _run_pre_campaign(session_id, pre_campaign_turns, bridge, aut_introspector, stop_event)

    # ── Fixture-driven campaign (S1) — no narrator LLM required ──────────
    # Fix B (2026-05-27, docs/plans/deferred/imagination_substrate_signals.md): the
    # substrate-aware pre-trigger threads aut_imagination_trigger + llm_router
    # + goal so fixture-driven test arms (Roy's roy_1_holdout etc.) materialize
    # substrate-favored entities into scene BEFORE driving percepts. Closes
    # exp 32's Bug B (W2 hookup was structurally bypassed in this path).
    fixture_result: dict[str, Any] = {}
    if fixture_path is not None:
        from maxim.simulation.campaign_runner import run_fixture_campaign as _run_fix

        fixture_result = _as_sim_orchestrator(
            session_id,
            _run_fix,
            fixture_path=Path(fixture_path),
            bridge=bridge,
            aut_hippocampus=aut_hippocampus,
            aut_nac=aut_nac,
            aut_memory_hub=aut_memory_hub,
            aut_pain_bus=aut_pain_bus,
            aut_imagination_trigger=aut_imagination_trigger,
            llm_router=llm_router,
            goal=goal,
        )
        _finish_runner(bridge, stop_event, "fixture_runner", fixture_result)

    # ── Inject initial goal (or resume context) into orchestrator ────────
    _inject_opening(
        resume_record=resume_record,
        start_provenance=start_provenance,
        adopted=_adopted is not None,
        orchestrator_source=orchestrator_source,
        orch_registry=orch_registry,
        goal=goal,
        mode=mode,
        observe_only=_is_observe_only,
    )

    # ── Operator input (§10): the stdin reader, then the interactive DM thread (operator_input.py, #1839 PR B) ──
    _operator_input = start_operator_input(
        setup_abort=setup_abort,
        _dm_error=_dm_error,
        _dm_thread=_dm_thread,
        _emit=_emit,
        _sim_prompt_handler=_sim_prompt_handler,
        _stop_by_operator=_stop_by_operator,
        bridge=bridge,
        display_status=display_status,
        display_summary=display_summary,
        get_active_display=get_active_display,
        operator_stop=operator_stop,
        orchestrator_source=orchestrator_source,
        stop_event=stop_event,
        count_operator_injection=_count_operator_injection,
    )
    _is_interactive = _operator_input.is_interactive
    stdin_thread = _operator_input.stdin_thread

    # ── Stall detector (§11): nudges the narrator when it idles or ping-pongs, ends a run out of turns or wedged ──
    from maxim.simulation.stall_detector import StallDetector

    stall_detector = StallDetector(
        stop_event=stop_event,
        bridge=bridge,
        orchestrator_source=orchestrator_source,
        orch_executor=orch_executor,
        goal=goal,
        max_turns=max_turns,
        is_interactive=_is_interactive,
        is_observe_only=_is_observe_only,
        pause_gate=bridge.pause_gate,
        sim_prompt_handler=_sim_prompt_handler,
        display_status=display_status,
        emit=_emit,
        get_active_display=get_active_display,
    )
    stall_thread = threading.Thread(target=stall_detector.run, name="sim.stall", daemon=True)
    stall_thread.start()

    # ── Run orchestrator loop (blocks until done or /cancel) ─────────────
    orch_error: list[Exception] = []
    # ── Orchestrator spinner (between turns) ────────────────────────────
    # The bridge spinner shows progress during send_and_wait(). Between
    # turns, show "Orchestrator planning..." using the bridge's spinner
    # so there's only one spinner managing the terminal line.
    bridge._spinner.start("Orchestrator planning first probe...")
    setup_abort.arm(STOP_SPINNER, bridge._spinner)
    bridge._spinner.set_planning_window(True)  # D14 (pre-first-turn window)

    # Stage 0b: bind RequestContext on the orchestrator thread so
    # orch-side action records (rare — most actions land on the AUT
    # sink, but orchestrator tools still execute) carry agent_id +
    # session_id. Symmetric with the AUT thread binding above. Runs
    # on the main thread; context_scope's __exit__ resets the bind
    # on normal return AND on exception, so the bind is scoped to
    # exactly the run_agentic_loop window. Per pre-merge review
    # architecture lens I5, this replaces a manual set_context /
    # reset_context try/finally with the canonical helper.
    from maxim.runtime.loop_controller import PlanningLivenessExhausted as _PlanningLivenessExhausted
    from maxim.utils.http import context_scope, new_request_context

    try:
        with context_scope(new_request_context(agent_id="sim_orchestrator", session_id=session_id)):
            with sim_agent_context("sim_orchestrator"):
                run_agentic_loop(
                    orch_agent,
                    orch_env,
                    orch_state,
                    orch_memory,
                    orch_decision_engine,
                    orch_executor,
                    autonomy_controller=orch_autonomy,
                    llm_worker=orch_llm_worker,
                    # NOTE: orchestrator hippocampus disabled for now — it captures
                    # every tool call as an episodic memory, which is noisy.
                    # Re-enable when cross-session learning (Phase 3) is tuned.
                    # hippocampus=orch_hippocampus,
                    # memory_hub=orch_memory_hub,
                    max_steps=0,  # unlimited — stops via FinishSimulationTool or /cancel
                    stop_event=stop_event,
                    target_hz=2.0,
                    percept_source=orchestrator_source,
                    response_policy=None,  # the narrator is no AUT: no policy answers its prompts (it runs AUTONOMOUS)
                    state_home=sim_tmpdir,  # the narrator's state file stays in the sim sandbox (#1264)
                    # Bugs ledger D13. THIS loop is the one that needs it: it has
                    # no action_sink and no percept producer between turns, so a
                    # planning turn dropped after a parse failure leaves nothing
                    # to wake it — the observed 8,624s "planning" hang. The AUT
                    # deliberately does NOT opt in (it already recovers via the
                    # `_llm_unavailable` synthetic action breaking the bridge's
                    # settle loop); enabling it there would turn a working
                    # recovery into a dead thread whose campaign keeps emitting
                    # empty turns (pre-merge review, architecture lens B1/B3).
                    planning_liveness=True,
                )
    except KeyboardInterrupt:
        display_summary(["Simulation stopped by user"])
        _stop_by_operator(stop_event, operator_stop)
    except _PlanningLivenessExhausted as e:
        _record_liveness_abort(e, bridge)
    except Exception as e:
        orch_error.append(e)
        logger.error("Orchestrator loop failed: %s", e)
    finally:
        # Always clean up, even on interrupt
        bridge._spinner.stop()
    _tail = SimTail(
        is_interactive=_is_interactive,
        stop_event=stop_event,
        stdin_thread=stdin_thread,
        aut_agent=aut_agent,
        orch_agent=orch_agent,
        spawn_tool=spawn_tool,
        bridge=bridge,
        orchestrator_source=orchestrator_source,
        aut_thread=aut_thread,
        adopted=_adopted,
        dm_thread=_dm_thread,
        dm_error=_dm_error,
        aut_llm_worker=aut_llm_worker,
        orch_llm_worker=orch_llm_worker,
        orch_instance=_orch_instance,
        aut_registry=aut_registry,
        aut_agent_id=_aut_agent_id,
        aut_state=aut_state,
        aut_default_network=aut_default_network,
        aut_pain_bus=aut_pain_bus,
        sim_sandbox=sim_sandbox,
        aut_imagination_trigger=aut_imagination_trigger,
        aut_nac=aut_nac,
        aut_component_registry=aut_component_registry,
        start_time=start_time,
        json_stats_at_start=json_stats_at_start,
        orch_error=orch_error,
        operator_stop=operator_stop,
        goal=goal,
        mode=mode,
        aut_hippocampus=aut_hippocampus,
        aut_memory_hub=aut_memory_hub,
        llm_router=llm_router,
        session_id=session_id,
        start_provenance=start_provenance,
        resume_record=resume_record,
        aut_router=aut_router,
        fixture_result=fixture_result,
        persistent_agent=persistent_agent,
        experiment_log=experiment_log,
        sim_tmpdir=sim_tmpdir,
        aut_executor=aut_executor,
        aut_introspector=aut_introspector,
        pre_campaign_turns=pre_campaign_turns,
        campaign_analysis=campaign_analysis,
        dm_rollup=dm_rollup,
    )
    setup_abort.handoff(_tail)
    report, report_dir, duration, finish_reason = end_run(_tail)

    _new_goal = ""
    if _prompt_unless_stopped(_tail):
        _new_goal = _read_new_goal(report, report_dir)
    if _new_goal:
        # This recurses: _carried_settings says why that is bounded, and why persistent_agent carries.
        return start_simulation_mode(
            goal=_new_goal,
            **_new_run_settings,
            generative=generative_for_new_goal(_new_goal, generative=generative, mode=mode, arc_yaml=arc_yaml),
            carry_aut_from=_save_for_new(_tail, report, report_dir),
        )
    show_report = not _prompt_unless_stopped(_tail)
    return finish_run(_tail, report, report_dir, duration, finish_reason, show_report=show_report)


def _run_pre_campaign(
    session_id: str, pre_campaign_turns: Any, bridge: Any, aut_introspector: Any, stop_event: threading.Event
) -> dict[str, Any]:
    """Pre-campaign turn delivery (moved verbatim out of ``start_simulation_mode``, rule T for #1866 PR 1a, paying for
    the post-sim prompt's guard, which now also skips a run the unattended ceiling ended)."""
    campaign_analysis: dict[str, Any] = {}
    if pre_campaign_turns:
        from maxim.simulation.campaign_runner import run_precampaign_turns as _run_pre

        campaign_analysis = _as_sim_orchestrator(
            session_id,
            _run_pre,
            turns=pre_campaign_turns,
            bridge=bridge,
            introspector=aut_introspector,
        )
        _finish_runner(bridge, stop_event, "precampaign_runner", campaign_analysis)
    return campaign_analysis


def _prompt_unless_stopped(tail: SimTail) -> bool:
    """Whether the run takes the interactive post-sim prompt (``/new``): an interactive run with no stop request and
    no unattended-ceiling hit (#1866 PR 1a), since either leaves the AUT possibly still running, its state unsaved.
    Otherwise the report is printed instead."""
    return bool(tail.is_interactive) and tail.stop is None and not tail.join_ceiling_hit


def _aut_percept_source_for(bridge: Any, agent_id: Any) -> Any:
    """The AUT's percept source: the bridge's, or the audio-orient composite over it when opted in (moved verbatim
    out of ``start_simulation_mode``, rule T for #1185, paying for the AUT loop's ``response_policy``)."""
    from maxim.simulation.audio_orient_wiring import audio_orient_enabled

    _aut_percept_source = bridge.percept_source
    if audio_orient_enabled():
        from maxim.simulation.audio_orient_wiring import (
            build_audio_composite,
            default_sim_doa_reader,
            sim_audio_salience_novelty,
        )

        _aud_sal, _aud_nov = sim_audio_salience_novelty()
        _aut_percept_source = build_audio_composite(
            bridge.percept_source,
            default_sim_doa_reader(),
            agent_id=agent_id,
            salience=_aud_sal,
            novelty=_aud_nov,
        )
        logger.info(
            "audio-orient channel attached to AUT percept source (synthetic DoA reader, salience=%.2f novelty=%.2f)",
            _aud_sal,
            _aud_nov,
        )
    return _aut_percept_source


def _build_aut_default_network(aut_nac: Any, aut_pain_bus: Any, *, setup_abort: Any, adopted: Any) -> Any:
    """The sim AUT's DefaultNetwork, or None when its build fails (moved out of ``start_simulation_mode``, rule T for
    #1858, paying for the AUT loop's ``bio=`` and the tail's ``aut_state=``). A failure now WARNS (it logged at DEBUG):
    the loop states this DN ``optional`` and records its absence in the report (``loop_components_absent``), so the
    warning belongs here, at the failure (#1858 note, R4). Its ``UNSUBSCRIBE_DN_PAIN_BRIDGE`` backstop is armed on
    ``setup_abort`` here, with the build (moved in, rule T for #1866 PR 3), so the DN never exists unarmed."""
    # ── DefaultNetwork (Phase 0b — bio-stack activation) ──────────────
    # Migrated to build_default_network per
    # docs/plans/archive/default_network_unification.md Gap C.
    # maxim=None — sim has no robot, but DN still provides pain detection.
    # pain_bus=aut_pain_bus — injected bus closes Gap B (split subscriber
    # ownership). The bus already has hippocampus + NAc subscribers from
    # build_pain_bus (line ~619/622 above).
    aut_default_network = None
    try:
        from maxim.default_network import DefaultNetworkConfig
        from maxim.runtime.bootstrap import build_default_network

        aut_default_network = build_default_network(
            nac=aut_nac,
            maxim=None,
            pain_bus=aut_pain_bus,
            config=DefaultNetworkConfig(
                enabled=True,
                publish_actions=False,  # no bus in sim
                fear_gate_enabled=False,  # FearAgent wired separately
            ),
            closed_by="session",  # one DN per run, for one loop: its session's end closes it (#1866 PR 3, Q5 (a))
        )
        if aut_default_network is not None:
            logger.info(
                "AUT DefaultNetwork active in sim mode (pain_bus=%s)", "injected" if aut_pain_bus else "internal"
            )
    except Exception as e:
        logger.warning("AUT DefaultNetwork creation failed (the AUT runs without one): %s", e)
    setup_abort.arm(UNSUBSCRIBE_DN_PAIN_BRIDGE, adopted, aut_default_network)
    return aut_default_network


def _run_sim_aut(
    *,
    aut_error: list[Exception],
    aut_agent: Any,
    aut_env: Any,
    aut_state: Any,
    aut_memory: Any,
    aut_decision_engine: Any,
    aut_executor: Any,
    aut_autonomy: Any,
    aut_llm_worker: Any,
    aut_default_network: Any,
    aut_hippocampus: Any,
    aut_memory_hub: Any,
    aut_pain_bus: Any,
    aut_imagination_trigger: Any,
    aut_bio_enrichment_pipeline: Any,
    _aut_thought_gate: Any,
    _aut_bio_stack: Any,
    aut_mode: Any,
    aut_substrate_telemetry: Any,
    persistent_agent: Any,
    bridge: Any,
    stop_event: Any,
    sim_tmpdir: Any,
    session_id: Any,
    _aut_agent_id: Any,
    entity_ref: str | None,
) -> None:
    """The sim AUT thread's body: its loop, started through ``run_loop_stack`` (#1840), and the dead-AUT surfacing
    when the loop raises. Moved out of ``start_simulation_mode``'s nested ``_aut_worker`` (rule T); each keyword
    carries the local name it had there (orchestrator_simrun_approach.md, strict rule (d))."""
    from maxim.runtime.bootstrap import run_loop_stack
    from maxim.simulation.sim_logger import sim_agent_context

    # Stage 0b (release_0_9_1.md): bind RequestContext on the AUT
    # thread via context_scope() so InstrumentedExecutor.execute(),
    # recommend_action's sim_recommend_action emitter, and any
    # other downstream code reading utils/http.py::current_context()
    # see the right agent_id + session_id pair. ContextVars are
    # per-thread; the main-thread binding doesn't reach here
    # without copy_context. context_scope is a context manager —
    # its __exit__ resets the binding even on exception, which is
    # what the pre-merge review (architecture lens I5) recommended
    # over manual set_context/reset_context in try/finally so
    # future sim entry points cannot forget the reset.
    # Bound BEFORE sim_agent_context so the typed RequestContext
    # and the sim_logger contextvar agree on agent identity.
    #
    # NOTE: this binding is correct for the current sim topology
    # (one AUT, one orch, no AgentFactory sub-agents in the sim
    # path). If NPCs spawned via AgentFactory start producing
    # ActionRecords in this orchestrator session, every record
    # will carry agent_id="sim_aut" instead of the NPC's per-agent
    # stash id. Bio-lens nice-to-have: per-spawn context_scope
    # inside the NPC's tool-dispatch boundary would be the fix
    # when that surface ships.
    from maxim.utils.http import context_scope, new_request_context

    try:
        with context_scope(new_request_context(agent_id=_aut_agent_id, session_id=session_id)):
            with sim_agent_context(_aut_agent_id):
                # Thalamic-relay stage 4 (thalamus_relay_design_pass.md):
                # opt-in audio-orient channel. When MAXIM_SIM_AUDIO_ORIENT is
                # set, multiplex a synthetic-DoA AzimuthDoASource into the AUT
                # percept stream via the first-slice composite; the bridge
                # keeps injecting into (and finishing) the underlying
                # ConversationalSource child, so termination is unchanged.
                # Default OFF → byte-identical (bare bridge.percept_source).
                _aut_percept_source = _aut_percept_source_for(bridge, _aut_agent_id)
                # #1840: started through run_loop_stack with every keyword stated. The component set is the one the
                # direct run_agentic_loop call passed (owner decision 1, 2026-11-27); a subsystem it never passed is
                # stated as the loop's own default. start_simulation_mode's B3 block gives the worker a coach and a
                # body exactly when the run has an entity_ref and an LLM worker: both are stated here from that same
                # entity_ref, so a worker embodied any other way fails run_loop_stack's check. With no LLM (no model
                # found and none named) the worker is None, and the statement is no coach and no body (as cli does).
                run_loop_stack(
                    identity=_aut_agent_id,  # #1227: the stamped AUT id, the same one this thread's scope binds
                    agent=aut_agent,
                    environment=aut_env,
                    state=aut_state,
                    memory=aut_memory,
                    decision_engine=aut_decision_engine,
                    executor=aut_executor,
                    autonomy_controller=aut_autonomy,
                    llm_worker=aut_llm_worker,
                    hippocampus=aut_hippocampus,
                    memory_hub=aut_memory_hub,
                    pain_bus=aut_pain_bus,
                    bio_enrichment_pipeline=aut_bio_enrichment_pipeline,
                    thought_gate=_aut_thought_gate,
                    default_network=aut_default_network,
                    imagination_trigger=aut_imagination_trigger,
                    evaluators=None,
                    protocol_registry=None,
                    sim_adapter=None,
                    aut_mode=aut_mode,
                    substrate_telemetry=aut_substrate_telemetry,
                    substrate_policy=None,
                    # Turn-scoped action budget (S6 apparatus bound) —
                    # only meaningful in substrate-primary; the gate is
                    # a no-op passthrough when the env is unset because
                    # the bridge was constructed without a budget.
                    substrate_action_gate=(
                        bridge.substrate_action_allowed if aut_mode == "substrate-primary" else None
                    ),
                    percept_source=_aut_percept_source,
                    action_sink=bridge.action_sink,
                    response_policy=bridge.response_policy,  # the sim's answers to gating prompts (#1185)
                    state_home=sim_tmpdir,  # the AUT's state file stays in the sim sandbox (#1264)
                    # HANDLE seam (a), branch 5: a persistent agent must
                    # NOT get the sim default ("lightweight") — its
                    # session-end consolidation is explicit "full" (#427).
                    consolidation="full" if persistent_agent is not None else None,
                    acting_coach=(
                        aut_llm_worker.acting_coach if aut_llm_worker is not None and entity_ref is not None else None
                    ),
                    is_embodied=aut_llm_worker is not None and entity_ref is not None,
                    bio=_aut_bio_stack,
                    omitted={},
                    optional={
                        "default_network": "built beside the stack; None when its build fails (warned): #1858",
                        "imagination_trigger": "None on every sim without an entity (no component registry): #1858",
                    },
                    max_steps=0,  # unlimited — AUT stops when bridge.finish() is called
                    stop_event=stop_event,
                    target_hz=2.0,
                )
    except Exception as e:
        aut_error.append(e)
        logger.error("AUT loop failed: %s", e)
        # The AUT thread is DEAD from here on. Pre-2026-08-19 `aut_error`
        # was write-only (appended, never read), so the orchestrator kept
        # probing a corpse: `send_and_wait` increments `turn_count` BEFORE
        # waiting, so turn progress kept resetting the hard-abort's clock
        # and the campaign ran to full length emitting empty turns — a
        # plausible-looking low-action RESULT rather than a failure
        # (pre-merge review, architecture lens B1 / executor lens F4).
        # Surface it the same way every other fatal sim condition is
        # surfaced, so a dead AUT can never be mistaken for data.
        try:
            if not bridge.finish_context:
                bridge.finish_context.update(
                    {
                        "status": "aut_died",
                        "reason": f"{type(e).__name__}: {e}",
                        "summary": (
                            f"The agent-under-test's loop raised {type(e).__name__} and its "
                            f"thread exited; every later turn would be empty. Terminating "
                            f"instead of reporting turns nothing produced."
                        ),
                        "initiated_by": "aut_worker",
                    }
                )
        except Exception as ctx_err:
            logger.debug("finish_context update failed: %s", ctx_err)
        try:
            bridge.finish()
        except Exception as fin_err:
            logger.debug("bridge.finish failed: %s", fin_err)
        stop_event.set()


def _record_liveness_abort(e: Any, bridge: Any) -> None:
    """The narrator loop's planning-liveness abort (moved verbatim out of ``start_simulation_mode``, rule T for
    #1185, paying for the narrator's explicit ``response_policy``)."""
    from maxim.simulation.sim_logger import _emit

    # D13: the agent loop spent its bounded planning-retry budget and
    # aborted through its normal teardown. Preserve the typed failure:
    # provider/parse exhaustion is ``llm_wedged``, responsive but invalid
    # planning is ``planning_failed``, and queue/worker exhaustion is
    # ``worker_unavailable``.
    _finish_status = getattr(e, "finish_status", "llm_wedged")
    _liveness_msg = f"PLANNING LIVENESS EXHAUSTED [{_finish_status}] (bugs ledger D13): {e}"
    logger.error(_liveness_msg)
    _emit(f"🛑 {_liveness_msg}", "turn")
    try:
        bridge._spinner.update(f"🛑 {_finish_status} — aborting sim")
    except Exception as spin_err:
        logger.debug("spinner abort update failed: %s", spin_err)
    if not bridge.finish_context:
        bridge.finish_context.update(
            {
                "status": _finish_status,
                "reason": str(e),
                "summary": _liveness_msg,
                "initiated_by": "planning_liveness",
            }
        )
