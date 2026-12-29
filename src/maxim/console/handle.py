"""MaximHandle — one persistent agent behind the Console (HANDLE seam).

The headless flavor of the HANDLE seam ([reachy_app_maxim_seams.md] § HANDLE,
design in [console_handle_campaign_injection.md]): a small wrapper over ONE
persistent ``AgentInstance`` built via ``AgentFactory.create_full_agent``
with ``auto_load=True`` over a ``~/.maxim`` home. Modes are methods:

* ``play_campaign(path)`` — run a DM campaign **as the persistent agent**
  (the campaign-injection surface: ``start_simulation_mode(dm_campaign=…,
  persistent_agent=self.instance)``). Adventure teaches Talk — the episodes
  land in the persistent agent's own Hippocampus/NAc, not a throwaway.
* ``stop(consolidation="full")`` — clean shutdown: full sleep/replay
  consolidation + hippocampus/NAc/cerebellum saves (#427's explicit flavor).

* ``play_premise(text)`` — the same, from a premise that selects a builtin
  arc the narrator plays (generative flavor) instead of an authored YAML.
* ``talk(text)`` — one conversational turn against a LIVE ``run_agentic_loop``
  over this agent's bio-stack, fed by a ``SimulationBridge``'s
  ``ConversationalSource``. The loop persists between turns; the reply
  reaches the console's ``/ws`` stream as CLEAN-tier ``USER``/``RESPONSE``
  records (the EVENT seam — rides ``sim_log``, not ``api.on()``).

* ``rest()`` — consolidate memory WITHOUT teardown; the agent stays usable,
  so a later ``talk`` sees the consolidated substrate (that is the whole
  distinction from ``stop``).

Talk and an adventure are mutually
exclusive: both drive the same bio-stack, so starting a campaign stops the
talk loop first (the next ``talk()`` rebuilds it lazily).

The constructor is **body-agnostic**: the body-wired (Reachy) flavor is the
same interface with ``body="bodies/reachy_mini"`` — ``RunSurface`` drives a
HANDLE, not "a robot".
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Literal

from maxim.utils.deadline import Deadline, EndBound
from maxim.utils.input_source import InputSource

logger = logging.getLogger(__name__)


def _action_names(turn: dict[str, Any]) -> list[str]:
    return [str(getattr(a, "tool_name", "?")) for a in (turn.get("actions") or [])]


def _failed_actions(turn: dict[str, Any]) -> list[str]:
    """Tool names whose action failed or was blocked in this turn."""
    out: list[str] = []
    for a in turn.get("actions") or []:
        failed = getattr(a, "result_success", None) is False or bool(getattr(a, "blocked", False))
        if failed:
            out.append(str(getattr(a, "tool_name", "?")))
    return out


def nothing_done_text(actions: Any) -> str:
    """Why a turn that settled on the loop's no-op marker did nothing, in the person's words (#1743): the model
    chose not to act, its answer failed (with the error, URLs already reduced), or its answer came too late. The one
    home of this wording; ``server._post_run_talk`` reads it too. Callers pass a turn that settled on the marker
    (``noop_count``); records with no marker read as declined."""
    from maxim.simulation.sinks import nothing_done_kind

    kind, detail = nothing_done_kind(actions) or ("declined", "")
    if kind == "error":
        return f"the model's answer failed ({detail})" if detail else "the model's answer failed"
    if kind == "stale":
        return "the model's answer came too late and was dropped"
    return "the model chose not to act on this one"


# A turn whose LLM calls all failed (#2043). It names no cause: the record carries only a count, the log has the error.
LLM_UNREACHABLE_TEXT = "the language model gave no answer; check the model setup and the server's log"


def llm_was_unavailable(actions: Any) -> bool:
    """Whether the turn carries the loop's ``_llm_unavailable`` stall marker."""
    from maxim.simulation.sinks import LLM_UNAVAILABLE

    return any(getattr(a, "tool_name", None) == LLM_UNAVAILABLE for a in actions or [])


def _describe_silent_turn(turn: dict[str, Any]) -> str:
    """Explain a turn that produced no words, in the user's terms.

    "(no reply)" is useless to the person who asked a question. Naming the
    tools — and especially the FAILED ones — turns silence into an account of
    what happened, which is the difference between a wedge and a degraded
    state that is SHOWN.
    """
    if turn.get("timed_out") and turn.get("noop_count"):  # settled on the loop's no-op marker (#1743)
        return f"(no reply — {nothing_done_text(turn.get('actions'))})"
    if turn.get("timed_out"):
        return "(no reply — the turn timed out before finishing)"
    if llm_was_unavailable(turn.get("actions")):
        return f"(no reply — {LLM_UNREACHABLE_TEXT})"
    refused_records = [
        a
        for a in turn.get("actions") or []
        if getattr(a, "blocked", False) and str(getattr(a, "block_reason", "") or "").startswith("Rejected by autonomy")
    ]
    refused = [str(getattr(a, "tool_name", "?")) for a in refused_records]
    if refused and len(refused) == len(turn.get("actions") or []):  # every action refused by autonomy (#1413): say so
        joined = ", ".join(dict.fromkeys(refused))
        return f"(no reply — {joined} is not allowed here, and the model did not choose another way to answer)"
    # Per action record, not per name: a tool that really failed and was later refused stays in "failed".
    failed = _failed_actions(
        {"actions": [a for a in turn.get("actions") or [] if not any(a is r for r in refused_records)]}
    )
    if refused and failed:  # a mixed turn: never call a refused tool "failed"
        return (
            f"(no reply — {', '.join(dict.fromkeys(failed))} failed and {', '.join(dict.fromkeys(refused))} "
            "is not allowed here, so the turn produced no answer)"
        )
    names = _action_names(turn)
    if failed:
        joined = ", ".join(dict.fromkeys(failed))
        return f"(no reply — {joined} failed, so the turn produced no answer)"
    if names:
        joined = ", ".join(dict.fromkeys(names))
        return f"(no reply — the turn ran {joined} but never said anything)"
    return "(no reply — the turn took no action and said nothing)"


# The non-speech tools a Talk turn may use: read and introspect — never mutate.
# Module-level so the tests that pin the derived forbid set import the SAME
# set the handle uses (a copied literal drifts silently). `list_directory`
# and `recall` used to be listed here; neither is a registered tool name
# (`recall` is only an executor alias for `memory_recall`), so they were dead
# entries — dropped (review finding, sandbox-launch). The speech tools are not
# listed: talk_conversational_tools derives them from the registry (#1288).
TALK_READ_TOOLS: frozenset[str] = frozenset({"read_file", "glob", "sense_tools"})


# The only tool kind whose speech Talk admits: core tools. Body and world affordance tools (``sem-modulator-derived``,
# embodiment/tool_bridge.py) never count, speech or not: Talk is deliberately disembodied (#1841, owner 2026-11-29),
# and an affordance's ``speech_param`` is a YAML declaration on a modulator that may also move or reach the network
# (``Effect.ALL``), so it must not grant Talk permission (#1288 review). An allowlist, so a kind added later is
# refused until someone decides otherwise (fails closed). By the tool's ``kind``, not by name.
_TALK_SPEECH_KINDS: frozenset[str] = frozenset({"core-universal"})


def talk_conversational_tools(registry: Any) -> frozenset[str]:
    """The tools a Talk turn may use: :data:`TALK_READ_TOOLS` plus every non-body tool in *registry* that declares
    speech.

    Speech is read off the tool (``Tool.speech_params``, #1261), never a list of names (#1288, M54; a 1.4.0
    release-gate item, owner decision 2026-10-15): ``respond``, ``speak``, ``say`` are speech, and a core tool added
    later that declares speech is speech too. Declaring speech is a Talk permission grant, so only core tools
    (:data:`_TALK_SPEECH_KINDS`) count: body and world affordance tools never do, even with a YAML ``speech_param``,
    and Talk stays disembodied (#1841). A tool outside the set is forbidden by ``talk_autonomy``. With no registry
    there is nothing to derive, and only the read tools are allowed.
    """
    if registry is None:
        return TALK_READ_TOOLS
    speech = {
        name
        for name in registry.list_all()
        if (tool := registry.find(name)) is not None
        and tool.speech_params
        and getattr(tool, "kind", None) in _TALK_SPEECH_KINDS
    }
    return TALK_READ_TOOLS | frozenset(speech)


def _build_talk_router() -> Any:
    """The talk loop's router: the run seam, never asking to download (#1658, owner decisions OD-B, OD-C, OD-F).

    A talk build runs on a server request thread (``console/server.py::post_run``) or in a script driving the handle;
    neither is the operator's startup, so it never prompts on the server's stdin (``interactive=False``). The models
    the router talk would get could not use (``LaneBackendManager.unusable_models``: the large lane's preflight
    declines and the seam's own refusal, never another lane's) are named with how to fix each: in the error when no
    router is left, in the log when another model serves. Raises ``ConfigurationError`` when there is no router."""
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.lane_backends import build_run_router

    router, manager = build_run_router(interactive=False, logger=logger)
    unusable = dict(manager.unusable_models) if manager is not None else {}
    if router is None:
        if unusable:
            raise ConfigurationError(f"No LLM for talk: {_unusable_models(unusable)}")
        raise ConfigurationError(
            "No LLM backend available for talk — configure one first (maxim doctor, or the console's setup page)."
        )
    if unusable:
        logger.info("Talk's own model is not usable, so another model serves talk: %s", _unusable_models(unusable))
    return router


def _unusable_models(models: dict[str, str]) -> str:
    """Each model talk could not use, with its own fix; never "declined", since talk never asked (#1658).

    The text is static apart from the profile ids, and each cause's fix is ``LocalModelUnavailable``'s static hint."""
    from maxim.models.language.types import LocalModelUnavailable as Unavailable

    parts = []
    for profile in sorted(models):
        # An unknown cause reads as "not downloaded" rather than raise ValueError while the error is being reported.
        cause = models[profile] if models[profile] in Unavailable.CAUSES else Unavailable.NOT_DOWNLOADED
        if cause == Unavailable.NOT_DOWNLOADED:
            parts.append(
                f"{profile} is not downloaded, and talk does not ask to download a model. Allow downloads with "
                f"`maxim config set llm.auto_download true`, or download it: "
                f"`python -m maxim.models.download --llm {profile}`."
            )
        else:
            parts.append(f"{profile} is not usable: {Unavailable(profile, cause=cause).fix_hint}")
    return " ".join(parts)


def talk_autonomy(registry: Any) -> Any:
    """The AutonomyController a Talk turn runs under: AUTONOMOUS, with every tool in ``registry`` that is not
    conversational hard-forbidden (deny-by-default over the CURRENT registry). Since #1412 the loop wires its forbid
    list into the executor, so the model is never shown, nor suggested, a tool Talk refuses."""
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel, SafetyConstraints, SupervisionPolicy

    conversational = set(talk_conversational_tools(registry))
    mutating = {t for t in (registry.list_all() if registry else ()) if t not in conversational}
    from maxim.runtime.config_loader import resolve_voice_max_actions_per_minute
    from maxim.runtime.tool_policy import UNBOUND_TOOL_RESOLVER, ToolResolver

    autonomy = AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS,
        supervision_policy=SupervisionPolicy(allowed_tools=set(conversational)),
        # The voice ceiling reads the Talk registry; with none, every tool is Effect.ALL (fail-closed, #1729)
        tool_resolver=ToolResolver(registry) if registry is not None else UNBOUND_TOOL_RESOLVER,
        voice_max_actions_per_minute=resolve_voice_max_actions_per_minute(),
        safety_constraints=SafetyConstraints(
            # Deny-by-default over the CURRENT registry: anything that
            # is not conversational is forbidden for talk turns. Derived
            # rather than enumerated so a newly-registered tool is
            # denied by construction, not by remembering to list it.
            forbidden_tools=frozenset(mutating | set(SafetyConstraints().forbidden_tools))
        ),
    )
    return autonomy


class MaximHandle:
    """A live handle on one persistent Maxim agent.

    Args:
        agent_id: The persistent identity episodes attribute to. Must NOT be
            ``"sim_aut"`` (that id marks the throwaway sim AUT).
        home: Persistence directory for the agent. Default: the factory's
            ``~/.maxim/agents/<agent_id>`` home.
        body: Optional SEM component ref (e.g. ``"bodies/reachy_mini"``) for
            the body-wired flavor. The handle wires it at CONSTRUCTION
            (``AgentConfig.embodiment_ref``) — never via the sim's
            ``entity_ref``, which is incompatible with injection. It gives the
            executor a body (pain bridge, campaigns); :meth:`talk` stays
            conversational and never embodies its LLM worker (#1841).

    An adventure that ends while its AUT loop is still running (a stop whose join expired, the unattended ceiling)
    leaves the steps that act on the agent's live state, the tool-lease restore first, owed to that loop's exit
    (#1866 PR 3). Until they run, :meth:`adventure_still_ending` is True and a new adventure, :meth:`talk` and
    :meth:`rest` raise :class:`~maxim.exceptions.AdventureStillEnding`; the console answers 409 ("the previous
    adventure is still ending"), and checks before it starts an adventure's thread. Recovery: the gate opens on its own
    when the loop exits. A lease restore that failed, or that the run missed, keeps it shut and the message names the
    step: a new handle (a new registry) is the way out, and :meth:`stop` returns False meanwhile.
    """

    def __init__(
        self,
        agent_id: str = "console_agent",
        *,
        home: str | Path | None = None,
        body: str | None = None,
    ) -> None:
        from maxim.runtime.agent_factory import AgentConfig, AgentFactory
        from maxim.runtime.bootstrap import build_tool_registry

        from maxim.runtime.config_loader import SIM_AUT_AGENT_ID

        if agent_id == SIM_AUT_AGENT_ID:
            raise ValueError(f"agent_id {SIM_AUT_AGENT_ID!r} is reserved for the throwaway sim AUT")

        component_registry: Any | None = None
        if body is not None:
            from maxim.embodiment.component_registry import ComponentRegistry

            component_registry = ComponentRegistry()

        # Hard tool allow/deny list from the operator config (``tools.allow``
        # / ``tools.deny``, env ``MAXIM_TOOLS_ALLOW`` / ``MAXIM_TOOLS_DENY``).
        # Unconfigured → an empty deny list, ceiling ALL: the pre-1.1.3 console (#1315 item 3).
        from maxim.runtime.config_loader import resolve_setting
        from maxim.runtime.tool_policy import policy_from_tools_settings

        tool_allow, _ = resolve_setting("tools.allow")
        tool_deny, _ = resolve_setting("tools.deny")
        config = AgentConfig(
            agent_id=agent_id,
            role="pc",
            persistence_dir=str(home) if home is not None else None,
            with_bio_stack=True,
            with_executor=True,
            # Mirror the sim AUT's pain-bridge decision: subscription only
            # matters when an embodiment can publish SEM pain.
            with_pain_bridge=body is not None,
            with_fear_gate=False,
            embodiment_ref=body,
            policy=policy_from_tools_settings(tool_allow, tool_deny),
        )
        factory = AgentFactory(component_registry=component_registry)
        # A ResponseOutput is what makes RespondTool/SpeakTool exist — without
        # it the agent has literally no way to reply, so talk() would always
        # come back empty. Sandbox lands under the agent's own home.
        self._response_output: Any | None = None
        try:
            from maxim.utils.paths import agent_data
            from maxim.utils.response_output import ResponseOutput

            sandbox = Path(home) / "responses" if home is not None else agent_data(agent_id) / "responses"
            sandbox.mkdir(parents=True, exist_ok=True)
            self._response_output = ResponseOutput(sandbox_path=str(sandbox))
        except Exception:
            logger.warning("Console handle: no ResponseOutput — talk() will not be able to reply", exc_info=True)
        # The agent's filesystem tools are scoped to ITS OWN workspace under
        # the agent home, never the server's CWD: `maxim serve` runs wherever
        # the operator launched it, and "active" mode would otherwise hand the
        # agent `read_file`/`write_file`/`bash` over that directory. The same
        # root is the talk loop's `FileSystemEnv` (see `_ensure_talk_loop`).
        self._workspace = (Path(home) if home is not None else agent_data(agent_id)) / "workspace"
        self._workspace.mkdir(parents=True, exist_ok=True)
        tool_registry = build_tool_registry(
            internet_launch_enabled=False,
            operational_mode="active",
            response_output=self._response_output,
            allowed_dirs_override=[str(self._workspace)],
            # The persistent agent's registry serves talk and adopted campaigns, a person's channels, never a clean
            # sim's: a critical request nobody can answer refuses (#1944 D4b).
            approval_exempt=False,
        )
        self.instance = factory.create_full_agent(
            config,
            tool_registry=tool_registry,
            auto_load=True,
        )
        self.agent_id = agent_id
        self._stopped = False
        self._stop_result: bool | None = None  # the first stop's outcome (None while it runs)
        # One campaign at a time — the persistent substrate is not
        # re-entrant across concurrent sims (shared Hippocampus/NAc).
        self._campaign_lock = threading.Lock()
        # Talk-mode live loop (built lazily on the first talk()).
        self._talk_lock = threading.Lock()
        self._talk_generation: int | None = None  # the config generation the live talk loop was built under (#1411)
        self._talk_bridge: Any = None
        self._talk_thread: threading.Thread | None = None
        self._talk_stop: threading.Event | None = None
        self._talk_worker: Any = None  # LLMWorker owned by the talk loop
        # The bound a per-handle stop hands the live talk loop's session end (#1536), one per launch, and the
        # loops a stop/rest/rebuild already signalled that may still be ending: a later stop(deadline=) bounds them too.
        self._talk_bound: EndBound | None = None
        self._ending_talk_loops: list[tuple[threading.Thread, EndBound]] = []

    # ── modes ───────────────────────────────────────────────────────────

    def play_campaign(self, path: str | Path, *, max_turns: int = 100) -> Any:
        """Run a DM campaign as the persistent agent; blocks until it ends.

        Returns the ``SimulationResult``. The campaign's episodes are
        recallable from ``self.instance.hippocampus`` afterwards — that is
        the seam's whole point.
        """
        if self._stopped:
            raise RuntimeError("MaximHandle is stopped — build a new handle to play again")
        campaign_path = Path(path)
        if not campaign_path.exists():
            raise FileNotFoundError(f"Campaign not found: {campaign_path}")

        from maxim.embodiment.component_registry import ComponentRegistry
        from maxim.simulation.dm_schema import load_campaign, validate_campaign

        registry = ComponentRegistry(campaign_dir=str(campaign_path.parent))
        campaign = load_campaign(campaign_path, registry=registry)
        errors = validate_campaign(campaign)
        if errors:
            raise ValueError(f"Campaign validation failed ({len(errors)} errors): {errors}")

        return self._run_sim(
            goal=f"dm:{campaign.name}",
            mode="dm",
            dm_campaign=campaign,
            max_turns=max_turns,
        )

    def play_premise(self, premise: str, *, max_turns: int = 20) -> Any:
        """Run a GENERATIVE campaign from a premise, as the agent.

        The narrator plays the turns of the builtin arc ``premise`` selects
        (no authored YAML), with the same persistent-agent injection as
        :meth:`play_campaign` — so an imagined adventure teaches Talk exactly
        like an authored one. A premise that selects no builtin arc raises
        :class:`~maxim.exceptions.NoArcForGoal` before the run starts: no
        planner builds an arc from free text, and the runner used to fall back
        to the ``memory_recall`` arc in silence (owner decision).

        ``max_turns`` defaults lower than the campaign path: a generative arc
        has no authored end condition, so it runs until the turn cap.
        """
        if self._stopped:
            raise RuntimeError("MaximHandle is stopped — build a new handle to play again")
        premise = (premise or "").strip()
        if not premise:
            raise ValueError("premise must be non-empty")
        from maxim.simulation.arcs import require_arc_for_goal

        require_arc_for_goal(premise)  # NoArcForGoal before _run_sim stops the live talk loop
        return self._run_sim(goal=premise, mode="generative", generative=True, max_turns=max_turns)

    # ── talk (live loop) ────────────────────────────────────────────────

    def talk(self, text: str, *, timeout: float = 180.0) -> dict[str, Any]:
        """One conversational turn against the LIVE persistent agent.

        The first call starts a real ``run_agentic_loop`` in a background
        thread over THIS agent's bio-stack (hippocampus / NAc / memory hub /
        executor), fed by a :class:`SimulationBridge`'s ``ConversationalSource``.
        The loop stays alive between calls — that is what makes it a live-loop
        mode rather than a one-shot: working memory, deliberation state and the
        bio-pipeline persist across turns the way they do in a sim.

        This deliberately does NOT ride ``AgentPool.run_turn`` — that is the
        lightweight NPC path (personality-only, no bio-pipeline), which would
        make talk look alive while being cognitively hollow.

        Returns the bridge turn dict (``response`` / ``actions`` / ``turn`` /
        ``timed_out`` / ``duration_ms``). The reply ALSO reaches the console's
        ``/ws`` stream as CLEAN-tier records (``USER`` for the utterance,
        ``RESPONSE`` for the reply), which is how the web chat renders it —
        the return value is for programmatic callers.
        """
        if self._stopped:
            raise RuntimeError("MaximHandle is stopped — build a new handle to talk again")
        text = (text or "").strip()
        if not text:
            raise ValueError("talk() requires a non-empty utterance")
        if self._campaign_lock.locked():
            raise RuntimeError("An adventure is running on this handle — talk is unavailable until it ends")
        self.raise_if_adventure_still_ending()

        from maxim.simulation.sim_logger import sim_log

        bridge = self._ensure_talk_loop()
        # The user's own utterance on the wire (CLEAN tier). The web chat
        # echoes locally and dedupes this; a terminal/replay consumer needs it.
        sim_log("USER", text, {"text": text}, agent_id=self.agent_id)
        # A person typed it: OPERATOR, not the clean talk bridge's SIM (#1944)
        result = bridge.send_and_wait(text, timeout=timeout, origin=InputSource.OPERATOR)
        # The bridge's ``response`` is the agent's words (each speech action's ``utterance``, #1261), so the
        # wire and programmatic callers read the same text with no console-side recovery.
        reply = result.get("response")
        # What the turn actually DID. Carried on EVERY turn, not just silent
        # ones: `sim_action` (the MOTOR record) is only emitted from
        # fear_gate.py, and the console handle builds with_fear_gate=False —
        # so the talk path emits NO tool-execution records at all. Without
        # this, neither the bio-activity panel nor any measurement harness can
        # see which tools a turn ran; a reply appears to arrive from nowhere.
        _acted = _action_names(result)
        _failed = _failed_actions(result)
        if reply:
            sim_log(
                "RESPONSE",
                str(reply),
                {"text": str(reply), "actions": _acted, "failed_actions": _failed},
                agent_id=self.agent_id,
            )
        else:
            # A turn must never end silently. Naming WHAT the turn did — and
            # which tools failed — is the difference between the chat showing
            # "(no reply)" and showing "I ran internet_search and it failed".
            # Reported from live console use: a question produced 163s of
            # silence and the only explanation was an ❌ FAIL record buried in
            # the bio panel.
            summary = _describe_silent_turn(result)
            sim_log(
                "RESPONSE",
                summary,
                {
                    "text": None,
                    "no_reply_reason": summary,
                    "timed_out": bool(result.get("timed_out")),
                    "actions": _acted,
                    "failed_actions": _failed,
                },
                agent_id=self.agent_id,
            )
        return result

    def _ensure_talk_loop(self) -> Any:
        """Build + start the talk loop once; return its bridge."""
        from maxim.runtime.config_loader import config_generation

        with self._talk_lock:
            alive = self._talk_thread is not None and self._talk_thread.is_alive()
            reusable = (
                alive
                and self._talk_bridge is not None
                # A straggler re-published by a timed-out stop is alive but already told to stop (#1411): its
                # bridge is finished, so reusing it would hang the turn for the full timeout.
                and not (self._talk_stop is not None and self._talk_stop.is_set())
                and self._talk_generation == config_generation()
            )
            if reusable:
                return self._talk_bridge
        if alive:
            # Stop it like a campaign would; the code below rebuilds. Either config.json was written since this loop
            # was built (#1411: /api/setup/mesh to another leader, its router points at the old config), or it is a
            # straggler that has not exited, and stopping it again refuses loudly rather than run two loops.
            self._stop_talk_loop(required=True)
        with self._talk_lock:
            stale_worker = self._talk_worker
            self._talk_bridge = self._talk_thread = self._talk_stop = self._talk_worker = self._talk_bound = None
        # A previous loop died (its thread raised and was logged). Its
        # LLMWorker owns a live thread pool — stop it BEFORE building a
        # replacement, or every failed turn leaks another pool (review
        # finding). Done outside the lock: stop() can block.
        if stale_worker is not None:
            try:
                stale_worker.stop()
            except Exception:
                logger.debug("stale talk LLMWorker.stop() raised", exc_info=True)

        with self._talk_lock:
            # Re-checked under the lock: stop() sets _stopped before its own _talk_lock section, so a talk() that
            # passed the unlocked check cannot launch a loop that stop() would never see, signal or bound (#1536).
            if self._stopped:
                raise RuntimeError("MaximHandle is stopped — build a new handle to talk again")
            if self._talk_bridge is not None and self._talk_thread is not None and self._talk_thread.is_alive():
                return self._talk_bridge  # another caller won the race

            from maxim.agents.llm_worker import LLMWorker
            from maxim.utils.call_identity import CallRole

            workspace = self._workspace
            workspace.mkdir(parents=True, exist_ok=True)

            generation = config_generation()  # read BEFORE the build: a write during it rebuilds next time
            router = _build_talk_router()
            worker = LLMWorker(
                llm=router, n_ctx=router.n_ctx, token_counter=router.get_token_counter(), role=CallRole.AGENT
            )
            worker.start()
            try:
                bridge = self._launch_talk_loop(worker, workspace)
                self._talk_generation = generation
                return bridge
            except Exception:
                # A raise between start() and the state assignment would strand
                # a running worker pool with no reference (review finding).
                worker.stop()
                raise

    def _launch_talk_loop(self, worker: Any, workspace: Path) -> Any:
        """Build the loop stack around a started worker and launch it.

        Caller MUST hold ``self._talk_lock`` — this publishes the loop handles.
        """
        from maxim.agents.maxim_agent import MaximAgent
        from maxim.environment.filesystem_env import FileSystemEnv
        from maxim.utils.call_identity import CallRole
        from maxim.runtime.bootstrap import build_decision_engine, build_memory, run_loop_stack
        from maxim.runtime.state import RuntimeState
        from maxim.simulation.bridge import SimulationBridge
        from maxim.simulation.run_evidence import NoRunEvidence

        state = RuntimeState()
        state.data["mode"] = "active"
        state.data["active_goal"] = "converse with the user"

        # Conversation-shaped permissions: the agent may speak and read,
        # not mutate the operator's box unprompted. Talk is the DEFAULT
        # surface of a local-first console — a destructive tool firing
        # from small talk is the failure mode to design out.
        #
        # ENFORCEMENT NOTE (cross-confirmed review finding): at
        # AUTONOMOUS, `SupervisionPolicy.allowed_tools` is NEVER consulted
        # — autonomy.py's level branch returns True after safety
        # constraints ("AUTONOMOUS - only safety constraints apply"). An
        # allow-list here would be a silent no-op, and the handle's
        # registry (operational_mode="active") carries bash/write_file/
        # edit_file — scoped since sandbox-launch to the agent's OWN
        # workspace via `allowed_dirs_override`, never the server's CWD.
        # So the restriction is expressed as SafetyConstraints.forbidden_tools,
        # which IS applied at every level (and, since sandbox-launch, is
        # checked BEFORE autonomy's always-allowed shortcut — see
        # tests/unit/test_autonomy_forbid_precedence.py). A hard operator
        # allow-list is the separate `tools.allow` config, armed on the
        # Executor (AgentConfig.policy). Keep the supervision policy
        # too: it becomes live if talk is ever run SUPERVISED, and the two agree.
        autonomy = talk_autonomy(self.instance.tool_registry)

        # spinner_prefix="" keeps the bridge's progress chatter out of a
        # server process's stdout; settle detection still applies.
        # stop_event is SHARED with send_and_wait's poll loop so a turn in
        # flight aborts when the loop dies or a campaign stops it —
        # without it the caller waits the full 180s timeout for a reply
        # that can never come (review finding).
        stop_event = threading.Event()
        # Talk is a person's channel, never a clean sim (#1944, owner decision A): with interactive mode off, a plan is
        # refused at the plan-approval prompt rather than approved by the bridge's response policy.
        bridge = SimulationBridge(
            response_timeout=180.0,
            settle_s=2.0,
            spinner_prefix="",
            stop_event=stop_event,
            approval_exempt=False,
            loop_slot=NoRunEvidence("talk: no run report"),  # #1944 PR B2: talk saves no report to stamp
        )

        # THE memory-read path. `agent_loop` gates its ENTIRE enrichment
        # block (hippocampal recall, ATL concepts, cerebellum predictions)
        # on `bio_enrichment_pipeline is not None or thought_gate is not
        # None`, and multi-cycle deliberation on the pipeline too. Without
        # these, talk has a hippocampus wired and no automatic way to put a
        # recalled memory into the prompt — "Adventure teaches Talk" would
        # be write-only. They already exist on the instance's bio-stack;
        # this just hands them to the loop (review finding).
        bio_stack = getattr(self.instance, "bio_stack", None)
        enrichment = getattr(bio_stack, "bio_enrichment_pipeline", None)
        thought_gate = getattr(bio_stack, "thought_gate", None)

        # talk's own router, never a second, private one (#1228); the persistent agent's own cognition (#1227)
        agent = MaximAgent(shared_router=worker.router, role=CallRole.AGENT)
        if self.instance.memory_hub is not None:
            # Connects MemoryAgent → hippocampus, registers the promotion
            # source + deletion callback. The orchestrator does this for
            # the AUT; talk needs it for the same reason.
            agent.wire_memory_hub(self.instance.memory_hub)

        end_bound = EndBound()  # this loop's own: the worker reads this local, never self._talk_bound

        def _worker() -> None:
            try:
                # The one sanctioned loop caller (docs/plans/loop_stack_builder.md): every stack component is
                # stated, so what talk leaves out is written down here, not silently absent.
                run_loop_stack(
                    identity=self.agent_id,  # #1227: the handle's persistent agent_id, bound on this thread
                    agent=agent,
                    environment=FileSystemEnv(str(workspace)),
                    state=state,
                    memory=build_memory(),
                    decision_engine=build_decision_engine(),
                    executor=self.instance.executor,
                    autonomy_controller=autonomy,
                    llm_worker=worker,
                    hippocampus=self.instance.hippocampus,
                    memory_hub=self.instance.memory_hub,
                    pain_bus=self.instance.pain_bus,
                    bio_enrichment_pipeline=enrichment,
                    thought_gate=thought_gate,
                    default_network=None,  # headless: no reactive behaviours
                    imagination_trigger=None,
                    evaluators=None,
                    protocol_registry=None,
                    sim_adapter=None,
                    aut_mode="llm-primary",
                    substrate_telemetry=None,
                    substrate_policy=None,
                    substrate_action_gate=None,
                    percept_source=bridge.percept_source,
                    action_sink=bridge.action_sink,
                    response_policy=bridge.response_policy,  # the sim's answers to gating prompts (#1185)
                    state_home=None,
                    # Persistent agent: its session-end is the explicit
                    # full consolidation, never the sim default.
                    consolidation="full",
                    # Talk is deliberately disembodied, even with a body (#1841, owner 2026-11-29): is_embodied
                    # selects the body-only-scene prompt ("You do NOT talk", no generic respond), and talk_autonomy
                    # hides every body tool (speech affordances too, #1288), so embodying talk would forbid the one tool that
                    # answers.
                    acting_coach=None,
                    is_embodied=False,
                    bio=bio_stack,
                    omitted={
                        "default_network": "talk is headless: no reactive behaviours are built (#1844)",
                        "imagination_trigger": "talk builds no component registry or imagination designer (#1844)",
                    },
                    optional={},
                    max_steps=0,  # unlimited — ends on bridge.finish()/stop_event
                    stop_event=stop_event,
                    target_hz=2.0,
                    end_bound=end_bound,
                )
            except Exception:
                logger.exception("talk loop failed for agent %r", self.agent_id)
            finally:
                # This loop's MaximAgent is built per loop: its plan writers end with it (#1263), within a stop's
                # bound when one was set on this loop's EndBound.
                try:
                    agent.stop_plan_threads(deadline=end_bound.get())
                except Exception:
                    logger.warning("talk loop's plan writers did not stop for agent %r", self.agent_id, exc_info=True)

        thread = threading.Thread(target=_worker, name=f"console.talk.{self.agent_id}", daemon=True)
        self._talk_bridge, self._talk_thread, self._talk_stop, self._talk_worker, self._talk_bound = (
            bridge,
            thread,
            stop_event,
            worker,
            end_bound,
        )
        thread.start()
        return bridge

    def _stop_talk_loop(self, *, join_s: float = 20.0, required: bool = False, bound: Deadline | None = None) -> bool:
        """End the talk loop if one is running (idempotent). False when it was still alive after ``join_s``.

        ``required=True`` RAISES if the loop has not exited within ``join_s``.
        Callers about to start a second loop on the same bio-stack must pass
        it: proceeding anyway is the exact "two agent loops on one substrate"
        hazard this exists to prevent, and the straggler's session-end would
        stop the SHARED hippocampus capture worker mid-campaign (review
        finding). ``stop()`` keeps the proceed-loudly default — a hung loop
        must not make shutdown unbounded.

        ``bound`` (#1536, ``stop(deadline=)``): set on this loop's ``EndBound`` and on every loop still ending, in the
        SAME locked section that clears the handles and records this loop as ending, before any signal, so neither a
        concurrent rest/rebuild nor a racing ``talk()`` leaves a loop the stop should bound unbounded.
        """
        with self._talk_lock:
            bridge, thread, stop_event, worker, talk_bound = (
                self._talk_bridge,
                self._talk_thread,
                self._talk_stop,
                self._talk_worker,
                self._talk_bound,
            )
            self._talk_bridge = self._talk_thread = self._talk_stop = self._talk_worker = self._talk_bound = None
            self._ending_talk_loops = [(t, b) for t, b in self._ending_talk_loops if t.is_alive()]
            if thread is not None and talk_bound is not None:
                if not any(t is thread for t, _b in self._ending_talk_loops):
                    self._ending_talk_loops.append((thread, talk_bound))
            if talk_bound is not None:
                talk_bound.set(bound)
            for _t, ending_bound in self._ending_talk_loops:
                ending_bound.set(bound)
        if bridge is not None:
            bridge.finish()  # ConversationalSource is_exhausted() → loop exits
        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=join_s)
            if thread.is_alive():
                if required:
                    # Keep the straggler visible (#1411 delta review): cleared handles would let the next talk()
                    # build a second loop beside it and leak its worker. It stays "live" and is stopped again.
                    with self._talk_lock:
                        if self._talk_thread is None:
                            # With its bound, so a later stop(deadline=) bounds the straggler (#1536).
                            (
                                self._talk_bridge,
                                self._talk_thread,
                                self._talk_stop,
                                self._talk_worker,
                                self._talk_bound,
                            ) = (
                                bridge,
                                thread,
                                stop_event,
                                worker,
                                talk_bound,
                            )
                    raise RuntimeError(
                        f"talk loop did not exit within {join_s:.0f}s — refusing to start a second "
                        "loop on the same bio-stack (try again once the turn settles)"
                    )
                logger.warning("talk loop did not exit within %.0fs — proceeding", join_s)
        if worker is not None:
            try:
                worker.stop()
            except Exception:
                logger.debug("talk LLMWorker.stop() raised", exc_info=True)
        return thread is None or not thread.is_alive()

    def _run_sim(self, **kwargs: Any) -> Any:
        """Shared sim-invocation body: one-at-a-time lock, non-interactive
        forcing, and the tool-lease safety net. Both adventure flavors
        (authored campaign / generative premise) route through here so the
        lease + stdin discipline cannot drift between them."""
        if not self._campaign_lock.acquire(blocking=False):
            raise RuntimeError("A campaign is already running on this handle (one at a time)")
        try:
            # A live talk loop and a campaign would be TWO agent loops driving
            # one bio-stack (shared Hippocampus/NAc/executor) — the campaign
            # also leases the tool registry out from under the talk loop. Stop
            # talk first; the next talk() lazily rebuilds it. required=True:
            # if it will not stop, fail the run rather than run both.
            self._stop_talk_loop(required=True)
            # Headless surface: force non-interactive so the sim takes no
            # raw-mode TTY reader or post-sim prompt (the console serves this
            # from a FastAPI worker thread). Its line reader still reads the
            # server's stdin, and stops when the run ends (#1541).
            # Prior mode is restored on exit — a library user embedding the
            # handle next to interactive CLI usage keeps their setting.
            from maxim.simulation.sim_logger import (
                InteractiveMode,
                get_interactive_mode,
                set_interactive_mode,
            )

            _prior_mode = get_interactive_mode()
            set_interactive_mode(InteractiveMode.OFF)

            from maxim.simulation.orchestrator import start_simulation_mode
            from maxim.simulation.sim_teardown import attended_run, run_writers_for

            # The run's own steps restore the lease and release what it held: its tail, its setup-abort ledger, and
            # the walk deferred to its AUT's exit (#1866 PR 3). This only reports what that run owes or missed (X8).
            before = run_writers_for(self.instance.tool_registry)
            try:
                with attended_run():  # a console stop ends this run: no inherited unattended scope (#1866 PR 1a)
                    return start_simulation_mode(persistent_agent=self.instance, **kwargs)
            finally:
                _report_aut_live(self.instance, before)
                set_interactive_mode(_prior_mode)
        finally:
            self._campaign_lock.release()

    def adventure_still_ending(self) -> bool:
        """True while this agent's previous adventure still owes the steps that act on its live state (its AUT loop has
        not exited yet), or one of them failed (#1866 PR 3). While it is True, an adventure, :meth:`talk` and
        :meth:`rest` raise :class:`~maxim.exceptions.AdventureStillEnding` (the console answers 409). It turns False
        when the loop exits and the steps run; a failed lease restore keeps it True until a new handle (a new registry)."""
        from maxim.simulation.sim_teardown import aut_live_failed, aut_live_pending

        registry = self.instance.tool_registry
        return aut_live_pending(registry) or aut_live_failed(registry) is not None

    def raise_if_adventure_still_ending(self) -> None:
        """Raise :class:`~maxim.exceptions.AdventureStillEnding` while :meth:`adventure_still_ending` is True (with the
        failed step named, if one failed). The console's adventure pre-check calls it before it starts a thread."""
        from maxim.simulation.sim_teardown import refuse_while_adventure_ending

        refuse_while_adventure_ending(self.agent_id, self.instance.tool_registry)

    def rest(self, *, cluster: bool = True) -> dict[str, int]:
        """Consolidate memory WITHOUT tearing the agent down (the third mode).

        The distinction from :meth:`stop` is the whole point: ``stop`` ends the
        session and the handle is finished, while ``rest`` is sleep — the agent
        consolidates and remains usable, so a subsequent ``talk`` sees the
        consolidated substrate. That is what makes rest a *mode* rather than an
        alias for shutdown.

        Uses ``sleep_with_clustering`` when the SCN is wired (temporal-cluster
        consolidation — far cheaper on a large store than per-memory
        evaluation), falling back to plain ``sleep``.

        Returns the consolidation counts (compressed / removed / preserved /
        promoted) so a caller can show what rest actually did rather than a
        spinner that claims something happened.
        """
        if self._stopped:
            raise RuntimeError("MaximHandle is stopped — build a new handle to rest")
        if self._campaign_lock.locked():
            raise RuntimeError("An adventure is running on this handle — rest is unavailable until it ends")
        self.raise_if_adventure_still_ending()

        hippocampus = getattr(self.instance, "hippocampus", None)
        if hippocampus is None:
            return {}

        from maxim.simulation.sim_logger import sim_log

        # A live talk loop holds working state over the same substrate;
        # consolidating under it would race the loop's own reads. Stop it —
        # the next talk() rebuilds it lazily against the consolidated store.
        self._stop_talk_loop(required=True)

        sim_log("LEARN", "resting — consolidating memory", {"mode": "rest"}, agent_id=self.agent_id)
        use_clustering = bool(cluster and getattr(hippocampus, "scn", None) is not None)
        results = hippocampus.sleep_with_clustering() if use_clustering else hippocampus.sleep()
        results = dict(results or {})
        sim_log(
            "LEARN",
            "rest complete: " + ", ".join(f"{k}={v}" for k, v in sorted(results.items())) or "rest complete",
            {"mode": "rest", "clustered": use_clustering, **results},
            agent_id=self.agent_id,
        )
        return results

    # ── lifecycle ───────────────────────────────────────────────────────

    def stop(
        self,
        *,
        consolidation: Literal["full", "lightweight"] = "full",
        deadline: Deadline | None = None,
        campaign_wait_s: float = 60.0,
        talk_join_s: float = 20.0,
    ) -> bool:
        """Shut the persistent agent down with an EXPLICIT consolidation flavor; True when everything it waited for
        finished (the campaign lock taken, the talk loop gone, the session end reached), else False.

        ``"full"`` (default): blocking sleep/replay consolidation +
        hippocampus/NAc/cerebellum saves — the right flavor for a persistent
        agent. ``"lightweight"`` skips the replay (still persists state).
        Idempotent: a second stop is a no-op.

        Waits up to ``campaign_wait_s`` for a live campaign to finish (post-
        merge review, Exec #4 / Arch #1: stopping under a live loop raced its
        own session-end). A running loop OWNS the memory session (#1438 PR 0), so
        ``shutdown`` waits for that loop's end rather than ending it, bounded by
        ``talk_join_s``. On expiry, proceeds LOUDLY — a hung campaign must not
        make stop() unbounded. ``talk_join_s``
        bounds the talk-loop join the same way (was a fixed 20 s inside
        ``_stop_talk_loop``); together they let a caller with its own deadline
        — a machine's stop grace, an operator's "end session" — choose short
        waits without changing the lifespan's long defaults.

        ``deadline`` (#1438 PR 1b): each wait becomes ``min(its cap, a share of what is left)`` and the agent's own
        end gets the rest. It makes NO process stop request (owner decision 2026-10-30: only the process owners do —
        the console lifespan and its drain), so an embedder stopping one handle stops nothing else. A second call
        returns the first stop's result once it finished, and False while it still runs. Since a campaign's tail
        joins its AUT until it exits (#1866 PR 1a), a per-handle ``deadline`` does not shorten that join either: it
        bounds only this call's waits, and a campaign still ending past them is left to finish (a process stop
        request is what bounds the join). A talk loop whose own end was abandoned (its bound spent) drops the
        after-steps this stop handed it, so the stop returns False and the caller keeps its process stop request
        (#1866 PR 1b, S2).
        """
        if self._stopped:
            return self._stop_result is True
        campaign_s = deadline.share(0.3).cap(campaign_wait_s) if deadline is not None else campaign_wait_s
        acquired = self._campaign_lock.acquire(timeout=campaign_s)
        if not acquired:
            logger.warning(
                "MaximHandle.stop(): campaign still running after %.0fs wait — "
                "proceeding with shutdown; the campaign loop owns the memory "
                "session, so shutdown waits (bounded) for its end (#1438)",
                campaign_s,
            )
        try:
            if self._stopped:  # settled while we waited
                return self._stop_result is True
            self._stopped = True
            # End the live talk loop BEFORE shutdown so its own session-end
            # settles first: the loop owns the session (#1438 PR 0), and
            # shutdown only ends a session its instance still holds, else it
            # waits for the loop's end, bounded here so stop() stays bounded.
            with self._talk_lock:
                talk_thread = self._talk_thread
            talk_s = deadline.share(0.25).cap(talk_join_s) if deadline is not None else talk_join_s
            self._stop_talk_loop(join_s=talk_s, bound=deadline)
            if deadline is None:
                ended = self.instance.shutdown(consolidation=consolidation, loop_wait=Deadline.after(talk_join_s))
            else:  # the loop's own end is bounded by the same stop (bio_session), so wait for it within the rest
                ended = self.instance.shutdown(consolidation=consolidation, deadline=deadline, loop_wait=deadline)
            # Judged AFTER the shutdown's wait: a talk loop that outlived its join share usually ends inside that wait
            # (its own session end), and a stop that finished in budget must not read as an overrun.
            if talk_thread is not None and talk_thread.is_alive():
                talk_thread.join(timeout=deadline.cap(0.5) if deadline is not None else 0.5)
            talk_done = talk_thread is None or not talk_thread.is_alive()
            walk_done = self._wait_for_adventure_walk(deadline)
            self._stop_result = bool(acquired and talk_done and ended is True and walk_done)
            return self._stop_result
        finally:
            if acquired:
                self._campaign_lock.release()

    def _wait_for_adventure_walk(self, deadline: Deadline | None) -> bool:
        """After the shutdown's wait: give the previous adventure's deferred AUT-live walk up to ``deadline.cap(0.5)``
        (0.5 s with no deadline) to finish. False while it is still owed or its lease restore failed (#1866 PR 3)."""
        from maxim.simulation.sim_teardown import aut_live_failed, aut_live_settle

        registry = self.instance.tool_registry
        if aut_live_settle(registry, deadline.cap(0.5) if deadline is not None else 0.5):
            return True
        failed = aut_live_failed(registry)
        if failed is not None:
            logger.warning("MaximHandle.stop(): %r's previous adventure's %s step failed", self.agent_id, failed)
        else:
            logger.warning(
                "MaximHandle.stop(): %r's previous adventure still owes its AUT-live walk (its loop has not exited)",
                self.agent_id,
            )
        return False


def _report_aut_live(instance: Any, before: Any) -> None:
    """H, reporting only (#1866 PR 3, X8): what the run that just returned owes or missed of its AUT-live walk. The run
    restores the lease itself (its tail, its setup-abort ledger, or the walk deferred to its AUT's exit), so this never
    restores and reads neither the stop request nor the memory session. ``before`` is
    ``sim_teardown.run_writers_for(registry)`` before the call: an unchanged entry means this run never adopted the
    agent, so nothing was leased."""
    from maxim.simulation.sim_teardown import aut_live_outcome, aut_live_record_missed

    outcome = aut_live_outcome(instance.tool_registry, before)
    agent_id = getattr(instance, "agent_id", "?")
    if outcome == "missed":
        # Fail closed: an interrupt or a fault between handoff(tail) and the release skipped the restore. Recorded as failed, so
        # the gate stays shut and names it; the next adoption never snapshots a campaign-shaped registry.
        aut_live_record_missed(instance.tool_registry)
        logger.error(
            "aut_live_lease_missed: the adventure on %r returned without running or deferring its tool-lease restore; "
            "its registry may still be in campaign shape, so the agent is refused until a new handle",
            agent_id,
        )
    elif outcome == "failed":
        logger.error(
            "The adventure on %r failed its tool-lease restore; its registry may still be in campaign shape, so the "
            "agent is refused until a new handle",
            agent_id,
        )
    elif outcome == "owed":
        logger.info("The adventure on %r returned; its tool-lease restore is owed to the AUT loop's exit", agent_id)
