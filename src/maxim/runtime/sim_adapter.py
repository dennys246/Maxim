"""SimulationAdapter: Isolates simulation concerns from the core loop (Phase 4).

Replaces ~20 inline ``if percept_source is not None`` guards with a clean
adapter interface.  Production uses ``NullSimulationAdapter`` which no-ops.

Naming note (CC8, 2026-04-29):
The flag ``is_sim_mode`` is more accurately read as "an external adapter
is driving percepts" — it gates behaviors that fire when ``percept_source``
is non-None, not behaviors specific to the simulation orchestrator.
A future Mineflayer/Minecraft adapter (per ``simulation/sources.py`` adapter
contract) will reuse this same path: it constructs a ``PerceptSource`` +
``ActionSink`` pair, hands them to ``run_agentic_loop``, and the loop
treats it as ``is_sim_mode=True``. The behaviors gated by the flag are:

- NOT the Default Network: the loop starts a passed DN and stops it at teardown whatever the flag
  (the sim AUT's included; the old sim-mode stop skip leaked it, #1263/#1281).
- Use sim-specific structured logging (``sim_log`` calls).
- Skip LLM fallback proposals (wait for the real LLM rather than emit
  a placeholder action).
- **End the session in lightweight mode**:
  ``runtime/bio_integration.py::bio_session`` resolves the session-end flavor
  to ``MemoryHub.on_session_end_lightweight(ticket)`` instead of
  ``on_session_end(ticket)``, skipping the blocking sleep/replay
  consolidation pass. The lightweight path still persists NAc decay,
  semantic embeddings, and subsystem state so learning is not lost,
  but it does not run the full consolidation. This matches sim
  expectations (short-lived AUT runs) but **may surprise long-running
  external adapters** (e.g. a Minecraft session lasting hours expects
  full consolidation). 1.1+ adapter integrations should either set
  ``is_sim_mode=False`` post-construction, or pass
  ``run_agentic_loop(consolidation="full")``, which the session honors first. This trade-off is preserved in 1.0 to avoid changing
  existing sim behavior; revisit when the first non-sim adapter ships.

The field is kept as ``is_sim_mode`` for back-compat with existing
callers; do not rename without a deprecation cycle.

Sim-specific coupling lives in two places intentionally:
- ``resolve_confirmation`` / ``resolve_plan_approval`` /
  ``resolve_timeout_retry`` ask the sim's response policy, which every
  sim states explicitly (``response_policy=``, a REQUIRED keyword here and
  at ``run_agentic_loop`` whenever a ``percept_source`` is given; #1185
  owner decision A, 2026-11-21): the bridge's policy for the orchestrator's
  AUT, the sub-AUT and the console handle; ``None`` for the narrator, the
  CLI ``--sim`` scenario, interactive scenario turns and the minecraft
  harness, which have no bridge. The loop is handed the
  bridge's ``percept_source`` (a ``ConversationalSource``), never the
  ``SimulationBridge``, so the earlier ``isinstance(percept_source,
  SimulationBridge)`` lookup never matched in production and the policy
  never answered a prompt (CC8, pre-existing); the adapter's own default
  "yes" answered instead. An adapter with no policy (``None``) answers
  nothing: its prompts are the loop's to settle (``answer_source()`` is
  ``LOOP``), and a reason that needs a person is refused in OFF mode (a
  person is asked when interactive). A timeout retry is no approval: with
  nobody to answer it, the loop retries itself
  (``tool_dispatch._nobody_answers_a_timeout``).
- ``_tool_registry`` is set by the orchestrator for deregistered-tool
  filtering; non-sim adapters leave it ``None`` and skip the filter.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from typing import TYPE_CHECKING, Any

from maxim.utils.input_source import InputSource
from maxim.utils.structured_logging import log_agentic

if TYPE_CHECKING:
    from maxim.simulation.response_policy import ResponsePolicy

logger = logging.getLogger(__name__)


# The percepts a person TYPED at the interactive chat's terminal (``simulation/operator_input.py``'s reader, the only
# marker, through ``ConversationalSource.inject_typed_line``), by identity: ``id(percept)`` -> the
# percept, held weakly so a collected percept leaves (and its id can never match a new one). Process-local, never an
# observation key or a ``state.data`` key, never persisted: an LLM's, a scenario's or a narrator's line with the same
# words is a different object and is never marked (fail-closed). ``SimulationAdapter.next_observation`` consumes the
# mark of the percept it delivers (``typed_cli_text``); only that typed line may trigger speculative prefetch.
_TYPED_AT_TERMINAL: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
_TYPED_AT_TERMINAL_LOCK = threading.Lock()


def mark_typed_at_terminal(percept: Any) -> None:
    """Mark ``percept`` as a line a person typed at the interactive chat's terminal (its reader thread)."""
    with _TYPED_AT_TERMINAL_LOCK:
        _TYPED_AT_TERMINAL[id(percept)] = percept


def _take_typed_at_terminal(percept: Any) -> bool:
    """Whether ``percept`` was marked by ``mark_typed_at_terminal`` (by identity); consumes the mark."""
    if percept is None:
        return False
    with _TYPED_AT_TERMINAL_LOCK:
        if _TYPED_AT_TERMINAL.get(id(percept)) is not percept:
            return False
        del _TYPED_AT_TERMINAL[id(percept)]
    return True


def _sim_cli_field(percept: Any) -> str:
    """Which percept field ``next_observation`` merged into ``cli_input`` (#1729): ``cli_input``, else
    ``transcript_chunk``, else ``content``, in the merge's own order."""
    if percept.cli_input:
        return "cli_input"
    if percept.transcript_chunk:
        return "transcript_chunk"
    return "content"


# The per-injection origins the binder honours from a percept (#1944): OPERATOR (a person's typed text) and UNKNOWN
# (piped operator text, a DM player's piped answer: owner decision 2026-12-15, #1944 PR B3). Each can only raise the
# binding above the clean sim's SIM or lower it below it by an explicit stamp; nothing else is carried.
_CARRIED_ORIGINS = (InputSource.OPERATOR, InputSource.UNKNOWN)


def _operator_origin(percept: Any) -> dict[str, str]:
    """``{"cli_input_typed_by": <origin>}`` when the percept's ``cli_input`` was stamped OPERATOR or UNKNOWN at
    injection (``ConversationalSource.inject_cli(origin=)``: OPERATOR for the operator's lines typed into a running
    sim and console talk's chat, UNKNOWN for the operator's piped lines and a DM player's piped answer, #1944 PR B3),
    else ``{}`` (#1944). Only those two are carried, and only on the ``cli_input`` field: the binder
    (``loop_perception.bind_observation_input``) reads it, and ``RuntimeState.update`` drops it, so it never waits in
    ``state.data`` or is persisted."""
    origin = getattr(percept, "origin", None)
    if percept.cli_input and origin in _CARRIED_ORIGINS:
        from maxim.runtime.state import CLI_INPUT_TYPED_BY

        return {CLI_INPUT_TYPED_BY: origin.value}
    return {}


class SimulationAdapter:
    """Wraps percept_source, action_sink, sim_logger, and response policy for sim mode."""

    def __init__(
        self,
        percept_source: Any,
        action_sink: Any | None = None,
        pain_bus: Any | None = None,
        *,
        response_policy: ResponsePolicy | None,
        clean_sim: bool = False,
        approval_exempt: bool = False,
    ) -> None:
        # The sim's response policy (the bridge's), or None: answers no gating prompt. Required, so a sim cannot
        # forget it into the old silent default "yes" (#1185).
        self.response_policy = response_policy
        # A CLEAN sim (#1729, D-E a): its source stamped clean (``SimulationBridge``, the narrator) and no hardware
        # behind it (``loop_setup.hardware_attached``), read once at setup
        # (``loop_setup._build_sim_adapter``). Only ``take_user_input`` reads it: its text then binds SIM, else
        # UNKNOWN. False unless the setup says (fail-closed).
        self.clean_sim: bool = clean_sim is True
        # The approval exemption (#1944, owner decisions A and C2): a clean sim whose source is also stamped
        # ``approval_exempt`` (the throwaway AUT, a sub-simulation, the narrator), never an adopted console campaign
        # or console talk. Only ``loop_controller.machine_may_answer`` reads it. Implies ``clean_sim`` (fail-closed).
        self.approval_exempt: bool = approval_exempt is True and self.clean_sim
        self.percept_source = percept_source
        self.action_sink = action_sink
        self.pain_bus = pain_bus
        self._tool_registry: Any | None = None  # set by orchestrator for deregistered-tool filtering
        self._grace_deadline: float | None = None
        self._grace_action_count: int = 0
        # Thalamic-relay side-channel (thalamus_relay_design_pass.md Decision 2):
        # the current tick's raw Percept, carried OFF the observation dict so it
        # never enters state.data (RuntimeState.update absorbs every dict key and
        # state.data is persisted — a Percept on the dict would leak as repr into
        # state.json + episode snapshots). Modality-preserving consumers read this
        # accessor; the observation dict stays scalar-only.
        self._current_percept: Any | None = None
        # The line a person typed at the interactive chat's terminal, when this tick's percept is one (see
        # ``_TYPED_AT_TERMINAL``), else "": set every tick by ``next_observation``, never carried to the next one.
        self._typed_cli_text: str = ""

    @property
    def is_sim_mode(self) -> bool:
        return True

    @property
    def typed_cli_text(self) -> str:
        """The ``cli_input`` of the most recent ``next_observation`` tick when a person typed it at the interactive
        chat's terminal (``mark_typed_at_terminal``), else "". Read by ``loop_perception.take_sim_user_input``."""
        return self._typed_cli_text

    @property
    def current_percept(self) -> Any | None:
        """The raw ``Percept`` from the most recent ``next_observation`` tick.

        ``None`` on the idle path (no percept this tick) and before the first
        tick. Cleared every tick, so it never carries a stale percept. A
        non-``None`` percept may still have ``None`` ``modality``/``sensory``;
        consumers tolerate ``None`` at both levels.
        """
        return self._current_percept

    def next_observation(self, environment: Any, default_network: Any | None = None) -> dict:
        """Get observation from percept source or empty dict."""
        sim_percept = self.percept_source.next_percept()
        # Stash on the side-channel (None on the idle path — clears any stale
        # percept). Kept OFF the returned dict on purpose; see __init__.
        self._current_percept = sim_percept
        typed = _take_typed_at_terminal(sim_percept)  # consumed whatever the percept carries
        self._typed_cli_text = ""
        if sim_percept is not None:
            # Route pain percepts through ReactionBus (Phase 2a: emit
            # Reaction directly instead of the old route_pain_percept detour).
            if sim_percept.source == "proprioception" and sim_percept.content == "pain_signal":
                # Unguarded on purpose (was ``except Exception: pass``). ``Reaction``
                # validates ``intensity`` itself, so a malformed pain percept raises
                # here rather than reaching NAc as a reward; ``publish`` contains
                # subscriber errors itself. LLM-generated scenarios are coerced at
                # their own boundary (``_clean_percepts``) so bad model output
                # does not end a run.
                _pb = self.pain_bus
                if _pb is None:
                    _pb = getattr(default_network, "pain_bus", None) if default_network else None
                if _pb is not None:
                    from maxim.decisions.causal_link import Valence
                    from maxim.reactions.types import WORLD_AGENT_ID, Reaction, ReactionContext

                    meta = sim_percept.metadata or {}
                    reaction = Reaction(
                        kind="pain",
                        intensity=meta.get("intensity", 0.5),
                        valence=Valence.NEGATIVE,
                        timestamp=sim_percept.timestamp,
                        source=f"sim_adapter:{meta.get('pain_type', 'external_signal')}",
                        context=ReactionContext(agent_id=WORLD_AGENT_ID),
                    )
                    bus = getattr(_pb, "reaction_bus", _pb)
                    bus.publish(reaction)

            # Convert percept to observation dict. A non-textual sensor percept
            # (proprioception, or a SOUND/DoA percept whose ``content`` is just
            # a human-readable telemetry string like "sound at azimuth -0.67")
            # must NOT bleed into ``cli_input`` — that would mislabel passive
            # perception as user text (triggering the text path + rendering it
            # as "User input"). Sound percepts reach cognition via the
            # modality-preserving side-channel (``current_percept``) + section
            # 1.16, not the text channel.
            _sensory = getattr(sim_percept, "sensory", None)
            _modality = getattr(_sensory, "modality", None)
            _is_sound = _modality is not None and getattr(_modality, "value", _modality) == "sound"
            _sim_cli = sim_percept.cli_input
            if not _sim_cli and sim_percept.transcript_chunk:
                _sim_cli = sim_percept.transcript_chunk
            if not _sim_cli and sim_percept.content and sim_percept.source != "proprioception" and not _is_sound:
                _sim_cli = sim_percept.content

            observation = {
                "source": sim_percept.source,
                "transcript": sim_percept.transcript_chunk,
                "cli_input": _sim_cli,
                "hard_override": sim_percept.hard_override,
                "raw_transcript_text": sim_percept.raw_transcript_text,
            }
            if (
                _sim_cli
            ):  # which field the text came from (#1729, D-E c): a transcript binds VOICE, computed not guessed
                observation["cli_input_field"] = _sim_cli_field(sim_percept)
                observation.update(_operator_origin(sim_percept))
                if typed and observation["cli_input_field"] == "cli_input":
                    self._typed_cli_text = str(_sim_cli)
        else:
            observation = {}

        if hasattr(self.percept_source, "advance_step"):
            self.percept_source.advance_step()
        return observation

    def check_exhaustion(self, pending_proposal: Any | None) -> bool:
        """Check if percept source is exhausted and grace period expired.

        Returns True if the loop should break.
        """
        if not self.percept_source.is_exhausted():
            return False

        if self._grace_deadline is None:
            self._grace_deadline = time.time() + 180.0
            self._grace_action_count = 0 if self.action_sink is None else len(self.action_sink.actions)
            log_agentic("agent_loop", "percept_source_exhausted", {"grace_seconds": 180})

        # Tighten grace if new actions appeared
        if (
            self.action_sink is not None
            and len(self.action_sink.actions) > self._grace_action_count
            and pending_proposal is None
        ):
            self._grace_action_count = len(self.action_sink.actions)
            self._grace_deadline = min(self._grace_deadline, time.time() + 15.0)
            log_agentic("agent_loop", "grace_tightened", {"actions": len(self.action_sink.actions)})

        if time.time() >= self._grace_deadline:
            log_agentic("agent_loop", "shutdown", {"reason": "percept_source_grace_expired"})
            return True

        return False

    def log(self, category: str, msg: str, data: dict | None = None) -> None:
        """Log a simulation event via sim_logger."""
        from maxim.simulation.sim_logger import sim_log

        sim_log(category, msg, data)

    def should_skip_fallback_proposal(self, proposal: Any) -> bool:
        """In sim mode, skip fallback proposals — wait for real LLM.

        Also skips proposals for deregistered tools (e.g., 'respond' in
        embodied arcs where conversational tools are removed).
        """
        if getattr(proposal, "reasoning", "") == "llm_fallback":
            return True
        # If the proposed tool doesn't exist in the registry, skip it
        action = getattr(proposal, "action", None)
        if isinstance(action, dict):
            tool_name = action.get("tool_name", "")
            if tool_name and self._tool_registry is not None:
                from maxim.simulation.sinks import LLM_UNAVAILABLE

                try:
                    available = self._tool_registry.list_all()
                    if tool_name not in available and tool_name != LLM_UNAVAILABLE:
                        return True
                except Exception:
                    pass
        return False

    def resolve_confirmation(self, confirmation: dict[str, Any]) -> str | None:
        """The sim policy's answer to a confirmation prompt, or ``None`` (no policy). A failing policy raises
        (#1723): it used to fall through to a default "yes", so any error in it approved the action."""
        if self.response_policy is None:
            return None
        return self.response_policy.resolve_confirmation(confirmation)

    def resolve_plan_approval(self, plan_text: str | None) -> str | None:
        """The sim policy's answer to a plan-approval prompt, or ``None`` (no policy). A failing policy raises."""
        if self.response_policy is None:
            return None
        return self.response_policy.resolve_plan_approval(plan_text)

    def resolve_timeout_retry(self, timeout_s: float) -> str | None:
        """The sim policy's answer to a timeout-retry prompt, or ``None`` (no policy). A failing policy raises."""
        if self.response_policy is None:
            return None
        return self.response_policy.resolve_timeout_retry(timeout_s)

    def answer_source(self) -> InputSource:
        """Who a ``resolve_*`` answer comes from, the one place both prompts read it (#1185): the sim's policy is
        ``SIM`` (human-involved, owner decision B); with no policy nothing answers, and a prompt the loop settles
        itself is ``LOOP``."""
        return InputSource.SIM if self.response_policy is not None else InputSource.LOOP

    def report_llm_unavailable(self, detail: str) -> None:
        """Record the LLM-unavailable marker on the sim's action sink (#1185): the loop gave up on a turn whose LLM
        kept timing out, and the bridge's settle loop must see it and end the turn, not wait out its timeout."""
        if self.action_sink is None:
            return
        from maxim.simulation.sinks import LLM_UNAVAILABLE, ActionRecord

        self.action_sink.record(
            ActionRecord(timestamp=time.time(), tool_name=LLM_UNAVAILABLE, result_success=False, result_error=detail)
        )

    def emit_prompt(self, text: str) -> None:
        """Put a gating prompt (a re-ask, a parked plan) on the sim's channel (#1185): the simulated person reads
        the AUT's words from the action sink (``ActionRecord.utterance``), never from the terminal."""
        if self.action_sink is None:
            return
        from maxim.simulation.sinks import GATING_PROMPT, ActionRecord

        self.action_sink.record(
            ActionRecord(timestamp=time.time(), tool_name=GATING_PROMPT, result_success=True, utterance=text)
        )


class NullSimulationAdapter:
    """No-op adapter for production (non-simulation) mode.

    Stage 3 of live_audio_orient_wiring.md taught it to CARRY a
    modality-preserving percept without becoming a sim adapter:
    ``is_sim_mode`` stays ``False`` (flipping it would hit its 12 consumer
    sites — consolidation downgrade, DN shutdown skip, sim logging...),
    but a live producer (the Stage-2 DoA feed's poll thread) may hand a
    percept to :meth:`carry_percept`; the next ``next_observation`` tick
    surfaces it on :attr:`current_percept` exactly like the sim adapter's
    side-channel, and §1.16 (``loop_perception.orient_to_audio``) — re-gated on
    ``current_percept is not None`` rather than the old ``is_sim_mode``
    proxy — consumes it. The percept never lands in the observation dict
    or ``state.data`` (same leak rationale as ``SimulationAdapter``).
    """

    # Never a clean sim (#1729): production binds an observation's text OPERATOR, never SIM.
    clean_sim: bool = False
    approval_exempt: bool = False  # nor approval-exempt (#1944)
    # No interactive chat terminal: the embodied runtime's typed lines are its reader's slot (loop_perception).
    typed_cli_text: str = ""

    def __init__(self) -> None:
        # carry_percept is called from a producer thread (the DoA feed);
        # next_observation runs on the loop thread — hence the lock.
        self._percept_lock = threading.Lock()
        self._carried_percept: Any | None = None
        self._current_percept: Any | None = None

    @property
    def is_sim_mode(self) -> bool:
        return False

    @property
    def current_percept(self) -> Any | None:
        """The carried percept surfaced by the most recent tick, else None.

        Mirrors ``SimulationAdapter.current_percept``: set per tick in
        ``next_observation``, cleared on the next tick when nothing fresh
        was carried — never stale.
        """
        return self._current_percept

    def carry_percept(self, percept: Any) -> None:
        """Hand a modality-preserving percept to the NEXT loop tick.

        Thread-safe single-slot mailbox: an undelivered percept is
        OVERWRITTEN by a fresher one (latest-wins — direction data ages
        badly; a queue would deliver a stale bearing after a burst).
        """
        with self._percept_lock:
            self._carried_percept = percept

    def has_carried_percept(self) -> bool:
        """Non-consuming peek: is a percept waiting for the next tick?

        The agent loop's 0.6 idle gate consults this so a carried percept
        can WAKE the loop (2026-08-01 live-smoke fix): the gate's percept
        check was ``sim.is_sim_mode and percept_source.has_pending()`` —
        the same is_sim_mode proxy the Stage-3 §1.16 re-gate removed, one
        layer up. Without this, a live audio percept sat in the mailbox
        forever on an idle robot: the loop slept before ``next_observation``
        ever surfaced it, so §1.16 never ran and escalation was
        structurally dead unless something ELSE (typed input) woke the
        loop first.
        """
        with self._percept_lock:
            return self._carried_percept is not None

    def next_observation(self, environment: Any, default_network: Any | None = None) -> dict:
        with self._percept_lock:
            self._current_percept = self._carried_percept
            self._carried_percept = None
        return environment.observe()

    def check_exhaustion(self, pending_proposal: Any | None) -> bool:
        return False

    def log(self, category: str, msg: str, data: dict | None = None) -> None:
        pass

    def should_skip_fallback_proposal(self, proposal: Any) -> bool:
        return False

    def resolve_confirmation(self, confirmation: dict[str, Any]) -> str | None:
        return None  # No auto-resolve in production — wait for real user

    def resolve_plan_approval(self, plan_text: str | None) -> str | None:
        return None

    def resolve_timeout_retry(self, timeout_s: float) -> str | None:
        return None

    def answer_source(self) -> InputSource:
        return InputSource.LOOP  # production resolves nothing; were it to, the answer would be the loop's own

    def report_llm_unavailable(self, detail: str) -> None:
        return None  # production: the stop is on the status line and the event stream; there is no bridge

    def emit_prompt(self, text: str) -> None:
        return None  # production: the prompt is on the terminal and the input panel; there is no sim channel
