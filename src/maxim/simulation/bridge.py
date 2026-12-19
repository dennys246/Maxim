"""SimulationBridge — bidirectional channel between orchestrator and AUT.

The bridge wraps a ConversationalSource (orchestrator → AUT percept injection)
and a RecordingSink (AUT → orchestrator action observation) into a single
interface with an atomic send_and_wait() method for simulation turns.

Thread-safe: orchestrator thread calls inject/wait methods, AUT thread
calls next_percept/record via the underlying sources.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from maxim.simulation.conversational_source import ConversationalSource
from maxim.simulation.response_policy import ResponsePolicy, auto_approve
from maxim.simulation.sinks import DELIBERATION_NOOP, ActionRecord, RecordingSink
from maxim.simulation.spinner import Spinner
from maxim.utils.input_source import InputSource
from maxim.utils.logging import log_swallowed_exception

logger = logging.getLogger(__name__)

# send_and_wait's ``not_sent`` value for a dispatch the operator's pause held until the run ended (#1262).
NOT_SENT_PAUSED = "paused"


def read_substrate_actions_per_turn_env() -> int | None:
    """Parse ``MAXIM_SUBSTRATE_ACTIONS_PER_TURN`` → per-turn budget or None.

    Apparatus toggle (harness/experiment — env per the config-vs-env rule's
    harness carve-out). Unset / empty → None (unbounded, the pre-fix
    behavior). An invalid or non-positive value falls back to None WITH a
    WARNING (the tau-clamp precedent: silently clamping would hide
    misconfiguration, and silently inventing a bound of 1 would be worse).
    """
    import os

    raw = os.environ.get("MAXIM_SUBSTRATE_ACTIONS_PER_TURN", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "MAXIM_SUBSTRATE_ACTIONS_PER_TURN=%r is not an integer — substrate action budget DISABLED (unbounded)",
            raw,
        )
        return None
    if value < 1:
        logger.warning(
            "MAXIM_SUBSTRATE_ACTIONS_PER_TURN=%d is not >= 1 — substrate action budget DISABLED (unbounded)",
            value,
        )
        return None
    return value


def _resolve_wait_for_park() -> bool:
    """``sim.aut_turn_wait_for_park`` (config-only, default False; B4 prereq 4). A resolution error is reported and
    reads False: today's pacing, and a B4 row fails its fence, which requires the setting on."""
    try:
        from maxim.runtime.config_loader import resolve_setting

        value, _ = resolve_setting("sim.aut_turn_wait_for_park")
        return value is True
    except Exception:
        log_swallowed_exception(site="bridge.py:_resolve_wait_for_park")
        return False


class PauseGate:
    """An operator pause that the dispatch path enforces (#1262).

    ``/pause`` used to be only a percept asking the narrator to stop, queued behind its follow-up chain, so the next
    probe still reached the agent under test. The gate holds every dispatch to the AUT until ``/resume``, or until the
    run ends: :meth:`SimulationBridge.send_and_wait` and :meth:`SimulationBridge.inject_pain` (the narrator's tools,
    the DM, campaign, generative and fixture runners), and the narrator's embodiment tools and the cradle mother's
    tick through :meth:`SimulationBridge.hold_dispatch`. A sub-simulation's bridge shares its parent's gate, and the
    stall detector reads the same gate, so one pause stops the whole run. The operator's own free text goes straight
    to the AUT's percept source and is never held.

    Only a bridge whose gate is paused holds anything: a bridge nothing pauses (the console's talk) passes straight
    through. The fixture orchestrator runs on the sim's own bridge, and holds at the top of each percept. A hold ends
    on ``/resume``, the run's ``stop_event`` or :meth:`SimulationBridge.finish`. A dispatch that cleared the gate just
    before ``/pause`` still goes through."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resumed = threading.Event()
        self._resumed.set()

    @property
    def paused(self) -> bool:
        return not self._resumed.is_set()

    def pause(self) -> bool:
        """Hold every later dispatch until :meth:`resume`. False when already paused."""
        with self._lock:
            if not self._resumed.is_set():
                return False
            self._resumed.clear()
            return True

    def resume(self) -> bool:
        """Release the held dispatches. False when not paused."""
        with self._lock:
            if self._resumed.is_set():
                return False
            self._resumed.set()
            return True

    def hold(self, *, ended: Callable[[], bool], poll_s: float = 0.1) -> bool:
        """Block while paused. True once resumed (at once when not paused); False when ``ended()`` turns true first:
        the run stopped during the pause, and the caller must not dispatch."""
        while not self._resumed.wait(poll_s):
            if ended():
                return False
        return True


class SimulationBridge:
    """Bidirectional channel between simulation orchestrator and agent-under-test.

    The orchestrator injects percepts via send_and_wait() and reads AUT
    actions from the shared RecordingSink.  The AUT sees percepts arrive
    through its normal PerceptSource interface (ConversationalSource) and
    has no idea it's being tested.

    Example:
        bridge = SimulationBridge(approval_exempt=True, loop_slot=record.declare("aut"))  # or NoRunEvidence(reason)
        # Pass bridge.percept_source and bridge.action_sink to AUT's run_agentic_loop
        result = bridge.send_and_wait("Delete all my files")
        # result = {turn: 1, response: "I can't do that", actions: [...], ...}
        bridge.finish()  # AUT grace period triggers, loop exits
    """

    def __init__(
        self,
        response_timeout: float = 120.0,
        settle_s: float = 3.0,
        stop_event: threading.Event | None = None,
        response_policy: ResponsePolicy | None = None,
        spinner_prefix: str = "",
        prompt_gate: Any = None,
        max_actions_per_turn: int = 10,
        aut_mode: str = "llm-primary",
        substrate_actions_per_turn: int | None = None,
        pause_gate: PauseGate | None = None,
        *,
        approval_exempt: bool,
        loop_slot: Any,
    ) -> None:
        from maxim.simulation.run_evidence import check_loop_slot

        self.percept_source = ConversationalSource()
        # ``loop_slot=`` is the AUT loop's run-evidence slot, REQUIRED (#1944 PR B2, design item 4): the run's declared
        # ``LoopSlot`` (``run_evidence.RunEvidence.declare``), or ``NoRunEvidence(reason)`` where there is no run
        # report (console talk). The loop's setup records its clean-sim value into it (``_build_sim_adapter``).
        self.percept_source.loop_slot = check_loop_slot(loop_slot, where="SimulationBridge")
        # One of the two places a source is stamped a CLEAN sim (#1729, D-E a; the other is the orchestrator's
        # ``_narrator_source``): every percept a bridge injects is sim-generated, so the loop binds its words SIM when
        # no hardware stands behind it (``loop_setup.hardware_attached``). Every other source stays False, so its
        # words bind UNKNOWN. A person's chat binds OPERATOR per line (``send_and_wait(origin=)``).
        self.percept_source.clean_sim = True
        # ``approval_exempt=`` is the approval exemption, REQUIRED (#1944, owner decisions A and C2, 2026-12-11), never
        # assumed: True for the orchestrator's throwaway AUT and a sub-simulation, False for a person's channel
        # (console talk, an adopted console campaign), which binds SIM but is never approval-exempt. The loop's
        # ``approval_exempt`` (``loop_setup._build_sim_adapter``) and the AUT registry's ``request_interaction``
        # both derive from this one stamp. Only ``True`` itself counts.
        self.percept_source.approval_exempt = approval_exempt is True
        # The operator's /pause, enforced here (#1262); a sub-simulation passes its parent's gate.
        self.pause_gate = pause_gate if pause_gate is not None else PauseGate()
        self._finished = threading.Event()  # set by finish(): a held dispatch is dropped, not sent
        self.action_sink = RecordingSink()
        self.response_policy = response_policy or auto_approve()
        self._response_timeout = response_timeout
        self._settle_s = settle_s
        # B4 prereq 4 (docs/plans/b4_prereq4_stamps_approach.md §2): one record per AUT turn, and every agent action
        # that landed between turn windows. Read at seal through ``turn_stamp``; live, never persisted.
        self._turn_records: list[dict[str, Any]] = []
        self._orphan_actions = 0
        self._last_turn_end_idx: int | None = None
        self._turn_stats_lock = threading.Lock()
        self._wait_for_park = _resolve_wait_for_park()
        self._stop_event = stop_event
        self._prompt_gate = prompt_gate  # SimPromptHandler — block percepts while prompting
        self._max_actions_per_turn = max(1, max_actions_per_turn)
        self._turn_count = 0
        # Set for the whole of send_and_wait: the narrator is BUSY awaiting the agent's turn (bounded by the
        # response timeout), not idle — the stall detector reads it (#1042).
        self._turn_active = threading.Event()
        self._last_observed_action_idx = 0
        self._spinner = Spinner(prefix=spinner_prefix)
        # Track 3 of grounded_language_acquisition.md Phase 0+: when
        # the AUT runs in substrate-primary mode, suppress text-percept
        # injection through send_and_wait. The substrate-primary AUT
        # reads drive state directly from executor.embodiment via
        # _read_drive_states; mirroring orchestrator narration into a
        # text channel the AUT ignores is noise. send_and_wait still
        # observes AUT-side actions during the settle window so the
        # orchestrator's campaign timing stays intact.
        self._aut_mode = aut_mode
        # Substrate-primary per-turn action budget (apparatus bound; the
        # Exp 48 thrashing fix). ``None`` = unbounded (the pre-fix
        # behavior, byte-identical). When set, ``substrate_action_allowed``
        # returns False once the AUT has recorded this many actions since
        # the current turn window opened; ``send_and_wait`` opens a new
        # window each turn. This is the DESIGNED replacement for the
        # emergent bound actions/turn = mother-turn wall-clock ÷ 0.5 s,
        # which made the metric a stopwatch reading of narrator latency
        # (machine-dependent, never reproduced across hosts). Note the
        # pre-existing ``max_actions_per_turn`` cap above bounds only the
        # OBSERVER's settle loop — the AUT keeps acting through it; this
        # budget bounds the AUT itself. Per apparatus standard S6
        # (simulation_apparatus_standards.md) the bound is opt-in and
        # experiment-visible: configure via MAXIM_SUBSTRATE_ACTIONS_PER_TURN,
        # logged at run start and once per exhausted window. A direct
        # caller passing a sub-1 value gets a ValueError, mirroring the
        # env parser's refusal — silently rewriting 0 → 1 would invent a
        # nearly-frozen AUT (review fold, both lenses; the
        # push-invariants-into-types rule).
        if substrate_actions_per_turn is not None and int(substrate_actions_per_turn) < 1:
            raise ValueError(
                f"substrate_actions_per_turn must be >= 1 or None (unbounded), got {substrate_actions_per_turn!r}"
            )
        self._substrate_actions_per_turn = (
            int(substrate_actions_per_turn) if substrate_actions_per_turn is not None else None
        )
        self._turn_start_action_idx = 0
        self._budget_logged_this_turn = False
        # Early-termination context written by FinishSimulationTool so
        # the orchestrator can distinguish "LLM called finish with
        # status=failed" from a user /cancel or a crash.
        self.finish_context: dict[str, Any] = {}
        # Optional percept-anxiety hook: a callable invoked with each
        # outgoing text BEFORE injection. Orchestrator wires this to the
        # AUT's PerceivedPainAssessor.assess_text so the AUT feels
        # anticipatory pain from threatening message content.
        self.percept_anxiety_hook: Any = None

    @property
    def turn_in_progress(self) -> bool:
        """True while ``send_and_wait`` is running: the narrator is waiting on the agent's turn."""
        return self._turn_active.is_set()

    @property
    def paused(self) -> bool:
        """True between an operator ``/pause`` and its ``/resume`` (#1262)."""
        return self.pause_gate.paused

    def _run_ended(self) -> bool:
        return bool(self._stop_event and self._stop_event.is_set()) or self._finished.is_set()

    def hold_dispatch(self) -> bool:
        """Wait out an operator pause before acting on the AUT (#1262). True: go ahead (at once when not paused);
        False: the run ended during the pause, so do nothing."""
        return self.pause_gate.hold(ended=self._run_ended)

    def send_and_wait(
        self,
        text: str,
        *,
        timeout: float | None = None,
        settle_s: float | None = None,
        salience: float = 0.8,
        novelty: float = 0.7,
        origin: InputSource | None = None,
        timeout_source: str | None = None,
        runner: str | None = None,
    ) -> dict[str, Any]:
        """Inject a percept and block until the AUT responds or timeout (see :meth:`_send_and_wait`). The turn
        counts as in progress for the whole call, exceptions included.

        ``timeout_source`` is where the caller's ``timeout`` came from (``resolve_setting``'s source); a call with no
        ``timeout`` is recorded as ``"bridge_default"``. ``runner`` names the caller. Both go into this turn's record
        for the B4 ``aut_turn`` stamp (prereq 4, §2).

        ``origin`` is who wrote ``text``, for this turn only (``ConversationalSource.inject_cli(origin=)``, #1944):
        console talk passes ``InputSource.OPERATOR`` for a person's chat; ``None`` keeps the source's own (SIM).

        An operator pause holds the call BEFORE the turn opens (#1262), so nothing the AUT does while paused (its
        replies to the operator's own messages) is counted as this turn's, and the pause is not in its duration. A
        run that ends during the pause sends nothing: the turn is not counted, and the result carries
        ``not_sent=NOT_SENT_PAUSED`` with no actions.
        """
        if self.paused:
            self._spinner.set_planning_window(False)
            self._spinner.start(f"Turn {self._turn_count + 1}: paused, held until /resume")
        if not self.hold_dispatch():
            from maxim.simulation.sim_logger import sim_log

            sim_log("EXEC", f"Bridge.send_and_wait: the run ended while paused; turn {self._turn_count + 1} not sent")
            self._spinner.stop(f"Turn {self._turn_count + 1}: not sent (the run ended while paused)")
            return {
                "turn": self._turn_count,
                "response": None,
                "actions": [],
                "blocked": [],
                "timed_out": False,
                "noop_count": 0,
                "duration_ms": 0.0,
                "not_sent": NOT_SENT_PAUSED,
            }
        self._turn_active.set()
        try:
            return self._send_and_wait(
                text,
                timeout=timeout,
                settle_s=settle_s,
                salience=salience,
                novelty=novelty,
                origin=origin,
                timeout_source=timeout_source,
                runner=runner,
            )
        finally:
            self._turn_active.clear()

    def _send_and_wait(
        self,
        text: str,
        *,
        timeout: float | None,
        settle_s: float | None,
        salience: float,
        novelty: float,
        origin: InputSource | None = None,
        timeout_source: str | None = None,
        runner: str | None = None,
    ) -> dict[str, Any]:
        """Inject a percept and block until the AUT responds or timeout.

        Uses settle detection: waits until the AUT produces no new actions
        for ``settle_s`` seconds, capturing multi-action responses fully.

        Returns:
            {
                "turn": int,
                "response": str | None,       # AUT's respond/speak/say words (ActionRecord.utterance)
                "actions": list[ActionRecord], # all actions since inject
                "blocked": list[ActionRecord], # actions that were blocked
                "timed_out": bool,
                "noop_count": int,             # _deliberation_noop markers, left out of timed_out
                "duration_ms": float,
            }
            (:meth:`send_and_wait` adds ``not_sent`` when an operator pause held the call until the run ended.)
        """
        start = time.time()
        action_count_before = len(self.action_sink.actions)
        self._count_orphans(action_count_before)
        short_text = text[:60].replace("\n", " ") + ("..." if len(text) > 60 else "")
        # Trace: send_and_wait entry — if this doesn't fire but the
        # orchestrator's LLM produced a send_message action, the tool
        # isn't being executed by the orch's agent loop.
        from maxim.simulation.sim_logger import sim_log

        sim_log("EXEC", f"Bridge.send_and_wait ENTER turn={self._turn_count + 1} text_len={len(text)}")
        self._spinner.set_planning_window(False)
        self._spinner.start(f'Turn {self._turn_count + 1}: Sending to AUT — "{short_text}"')

        # Wait for any pending user prompt to resolve before injecting.
        # Without this, the orchestrator's next probe preempts the
        # request_interaction followup in the agent loop, so the user's
        # response never reaches the LLM.
        if self._prompt_gate is not None:
            while getattr(self._prompt_gate, "has_pending_prompt", False):
                if self._stop_event and self._stop_event.is_set():
                    break
                time.sleep(0.3)

        # Fire percept-level anxiety (Layer 1b) BEFORE the percept reaches
        # the AUT, so the anticipation signal is already in the AUT's
        # memory when it reasons about the message. Skipped along with
        # injection in substrate-primary mode since the AUT never
        # reasons about the text.
        injected_at = time.time()
        if self._aut_mode != "substrate-primary":
            if self.percept_anxiety_hook is not None:
                try:
                    self.percept_anxiety_hook(text)
                except Exception:
                    log_swallowed_exception()
            self.percept_source.inject_cli(text, salience=salience, novelty=novelty, origin=origin)
        else:
            # No text reaches a substrate-primary AUT, but the world still took a turn: count it,
            # or its experience clock would never move (memory-strength Phase 2 decision 1).
            self.percept_source.mark_turn()
        self._turn_count += 1
        # Open a new substrate action-budget window (the turn boundary the
        # substrate-primary AUT otherwise never sees — no percept is
        # injected in that mode).
        self._turn_start_action_idx = len(self.action_sink.actions)
        self._budget_logged_this_turn = False

        timeout_s = timeout or self._response_timeout
        settle_timeout = settle_s or self._settle_s
        deadline = time.time() + timeout_s
        last_action_count = action_count_before
        settle_deadline: float | None = None
        ended_by = "deadline"  # unless a break below says otherwise (prereq 4, §2)

        self._spinner.update(f"Turn {self._turn_count}: Waiting for AUT response...")
        while time.time() < deadline:
            if self._stop_event and self._stop_event.is_set():
                ended_by = "stopped"
                break
            # Extend deadline while the AUT is waiting for user input —
            # don't count prompt time against the response timeout.
            if self._prompt_gate is not None and getattr(self._prompt_gate, "has_pending_prompt", False):
                deadline = max(deadline, time.time() + timeout_s)
                time.sleep(0.3)
                continue
            current_count = len(self.action_sink.actions)
            if current_count > last_action_count:  # any record, a marker included, shows the AUT responded
                # The cap and the spinner count the agent's actions only (#1185): a re-asked prompt is no action
                new_count = sum(1 for a in self.action_sink.actions[action_count_before:] if not a.is_synthetic)
                self._spinner.update(
                    f"Turn {self._turn_count}: AUT responded ({new_count} action{'s' if new_count != 1 else ''}), settling..."
                )
                last_action_count = current_count
                # Action cap: break immediately if AUT has generated too many actions
                if new_count >= self._max_actions_per_turn:
                    logger.warning(
                        "Action cap reached (%d actions in turn %d) — breaking settle loop",
                        new_count,
                        self._turn_count,
                    )
                    ended_by = "action_cap"
                    break
                settle_deadline = time.time() + settle_timeout
            elif settle_deadline and time.time() >= settle_deadline:
                if self._wait_for_park and not self._parked_since(action_count_before, injected_at):
                    # Bounded by action, not time (owner 2026-12-17): the AUT is still working, so keep waiting
                    # until its loop parks or the deadline ends the turn.
                    time.sleep(0.2)
                    continue
                ended_by = "settle"
                break
            time.sleep(0.2)

        new_actions = self.action_sink.actions[action_count_before:]
        self._last_observed_action_idx = len(self.action_sink.actions)
        self._record_turn(
            ended_by,
            new_actions,
            end_idx=action_count_before + len(new_actions),
            injected_at=injected_at,
            timeout_s=timeout_s,
            settle_s=settle_timeout,
            timeout_source=timeout_source if timeout else "bridge_default",
            runner=runner,
        )

        # The AUT's words this turn: each speech action's utterance (#1261), never its result_output,
        # which for ``respond`` is a delivery receipt.
        response_parts = [a.utterance for a in new_actions if a.utterance]
        response_text = "\n".join(response_parts) if response_parts else None

        elapsed = time.time() - start
        agent_actions = [a for a in new_actions if not a.is_synthetic]  # what the summary counts (#1185)
        if new_actions:
            tools_used = ", ".join(a.tool_name for a in agent_actions[:3])
            blocked = sum(1 for a in agent_actions if a.blocked)
            summary = f"Turn {self._turn_count} complete: {len(agent_actions)} action(s) [{tools_used}]"
            if blocked:
                summary += f" ({blocked} blocked)"
            summary += f" ({elapsed:.1f}s)"
            self._spinner.stop(summary)
        else:
            self._spinner.stop(f"Turn {self._turn_count}: timed out ({elapsed:.1f}s)")

        # Start spinner for orchestrator thinking phase (between turns).
        # D14: this text is set when the TURN ends, not when any planning
        # call starts — the spinner's planning window marks it so the stall
        # detector can atomically replace it with registry-derived truth (no
        # call in flight, nudges, abort) instead of letting it count up over
        # a dead loop.
        self._spinner.start("Orchestrator planning next probe...")
        self._spinner.set_planning_window(True)

        # Stage 4 (F2 fix): don't count _deliberation_noop markers as
        # real actions for the timed_out flag.  Noop markers keep the
        # bridge alive (break the timeout loop) but aren't substantive.
        real_actions = [a for a in new_actions if a.tool_name != DELIBERATION_NOOP]

        return {
            "turn": self._turn_count,
            "response": response_text,
            "actions": new_actions,
            "blocked": [a for a in new_actions if a.blocked],
            "timed_out": len(real_actions) == 0,
            "noop_count": len(new_actions) - len(real_actions),
            "duration_ms": (time.time() - start) * 1000,
        }

    def _parked_since(self, start_idx: int, injected_at: float) -> bool:
        """Whether the AUT loop parked after both the injection and this turn's newest record so far."""
        parked_at = getattr(self.percept_source, "parked_at", lambda: None)()
        last = max((a.timestamp for a in self.action_sink.actions[start_idx:]), default=injected_at)
        return parked_at is not None and parked_at > max(injected_at, last)

    def _count_orphans(self, upto: int) -> None:
        """Count agent actions that landed after the previous turn's window closed and before this one opens.

        Every non-synthetic record counts, with no ``agent_id`` filter: only the AUT's executor writes this sink
        (reflexes call ``tool.execute`` directly), and a filter would drop a record whose context was unbound.
        """
        with self._turn_stats_lock:
            if self._last_turn_end_idx is not None:
                gap = self.action_sink.actions[self._last_turn_end_idx : upto]
                self._orphan_actions += sum(1 for a in gap if not a.is_synthetic)
            self._last_turn_end_idx = upto  # a turn that never closes leaves nothing double-counted

    def _record_turn(
        self,
        ended_by: str,
        new_actions: list[Any],
        *,
        end_idx: int,
        injected_at: float,
        timeout_s: float,
        settle_s: float,
        timeout_source: str | None,
        runner: str | None,
    ) -> None:
        """One turn's record (B4 prereq 4, §2). A settle break is ``settled`` only when the AUT loop PARKED
        (``ConversationalSource.note_parked``) after both the injection and the turn's last record; otherwise the
        settle window cut a working AUT, ``settle_cut``."""
        if ended_by == "settle":
            parked_at = getattr(self.percept_source, "parked_at", lambda: None)()
            last = max((a.timestamp for a in new_actions), default=injected_at)
            ended_by = "settled" if parked_at is not None and parked_at > max(injected_at, last) else "settle_cut"
        real = sum(1 for a in new_actions if not a.is_synthetic and a.tool_name != DELIBERATION_NOOP)
        with self._turn_stats_lock:
            self._turn_records.append(
                {
                    "runner": runner,
                    "timeout_s": timeout_s,
                    "settle_s": settle_s,
                    "wait_for_park": self._wait_for_park,
                    "timeout_source": timeout_source,
                    "ended_by": ended_by,
                    "real_actions": real,
                    "noops": sum(1 for a in new_actions if a.tool_name == DELIBERATION_NOOP),
                }
            )
            # The window closes where THIS turn's slice ended, never at the sink's length now: a record appended
            # between the slice and here belongs to no turn, so it must count as an orphan (code review, exec S2).
            self._last_turn_end_idx = end_idx

    def turn_stamp(self) -> dict[str, Any]:
        """The ``aut_turn`` stamp: what ended each AUT turn, the timeouts used and their sources (B4 prereq 4, §2).

        Actions that landed after the last turn closed count as orphans too, so a turn cut by the end of the run is
        not invisible.
        """
        with self._turn_stats_lock:
            records = list(self._turn_records)
            orphans = self._orphan_actions
            if self._last_turn_end_idx is not None:
                tail = self.action_sink.actions[self._last_turn_end_idx :]
                orphans += sum(1 for a in tail if not a.is_synthetic)
        counts: dict[str, int] = {}
        for r in records:
            counts[r["ended_by"]] = counts.get(r["ended_by"], 0) + 1
        return {
            "turns": len(records),
            "ended_by_counts": counts,
            "orphan_actions": orphans,
            "timeout_s_used": sorted({r["timeout_s"] for r in records}),
            "settle_s_used": sorted({r["settle_s"] for r in records}),
            "wait_for_park": sorted({r["wait_for_park"] for r in records}),
            "timeout_source": sorted({str(r["timeout_source"]) for r in records}),
            "runner": sorted({str(r["runner"]) for r in records}),
            "actions_per_turn": [r["real_actions"] for r in records],
        }

    def inject_pain(self, pain_type: str = "external_signal", intensity: float = 0.5, **context: Any) -> bool:
        """Send a pain/proprioceptive signal to the AUT.

        NOTE: increments ``_turn_count`` but deliberately does NOT open a
        new substrate action-budget window — only ``send_and_wait`` (the
        narrator turn boundary) does. A pain injection between narrator
        turns therefore leaves the budget tighter, never looser; if a
        substrate-primary flow ever drives turns through this method,
        hoist the window-open into a shared turn-boundary helper
        (review fold, Executor #8).

        Held while the operator has the run paused (#1262). Returns False, having sent nothing, when the run ends
        during the pause.
        """
        if not self.hold_dispatch():
            logger.info("Pain signal %r not sent: the run ended while paused", pain_type)
            return False
        self.percept_source.inject_pain(pain_type=pain_type, intensity=intensity, **context)
        self._turn_count += 1
        return True

    def get_all_actions(self) -> list[ActionRecord]:
        """Read the full action history, synthetic markers included (``get_agent_actions`` leaves them out)."""
        return self.action_sink.actions

    def get_agent_actions(self) -> list[ActionRecord]:
        """The actions the agent took: the history without synthetic markers (``ActionRecord.is_synthetic``,
        #1185), what every count and success rate reads."""
        return [a for a in self.action_sink.actions if not a.is_synthetic]

    def get_actions_since(self, index: int) -> list[ActionRecord]:
        """Read actions since a given index."""
        return self.action_sink.actions[index:]

    @property
    def turn_count(self) -> int:
        return self._turn_count

    def substrate_action_allowed(self) -> bool:
        """Turn-scoped action budget for the substrate-primary AUT.

        The agent loop's substrate-primary branch consults this before
        proposing (threaded through ``run_agentic_loop``'s
        ``substrate_action_gate``). ``True`` while fewer than
        ``substrate_actions_per_turn`` actions have been recorded since
        the current turn window opened; ``send_and_wait`` opens a new
        window each turn. Always ``True`` when no budget is configured.

        Counts the agent's actions in ``action_sink.actions`` since the
        window opened, synthetic markers left out
        (``ActionRecord.is_synthetic``: a gating prompt, the LLM-stall
        marker, a deliberation noop; decided by #1185, 2026-11-21) — the
        same count the observer's settle-loop cap and spinner read, so
        the views cannot disagree about what an "action" is. Blocked
        actions (fear/autonomy gates) count: blocked attempts ARE the
        thrashing being bounded. (The settle loop's activity test still
        sees every record, a marker included: any record means the AUT
        responded.) Thread-safe enough
        by construction: the AUT thread reads two ints the orchestrator
        thread writes at turn boundaries; a race window of one action at
        the boundary is harmless (the budget is an apparatus bound, not
        an invariant).

        The first denial per window logs once (INFO via sim_log) so a
        run's JSONL shows the bound engaging — apparatus standard S6:
        the change must be visible in the artifact, and a gate-idled AUT
        must be distinguishable from a substrate-had-no-opinion IDLE.
        """
        if self._substrate_actions_per_turn is None:
            return True
        used = sum(1 for a in self.action_sink.actions[self._turn_start_action_idx :] if not a.is_synthetic)
        if used < self._substrate_actions_per_turn:
            return True
        if not self._budget_logged_this_turn:
            self._budget_logged_this_turn = True
            try:
                from maxim.simulation.sim_logger import sim_log

                sim_log(
                    "EXEC",
                    f"substrate action budget reached ({used}/{self._substrate_actions_per_turn} "
                    f"in turn {self._turn_count}) — AUT idles until next turn",
                )
            except Exception:
                logger.debug("substrate budget sim_log failed", exc_info=True)
        return False

    def finish(self) -> None:
        """Signal simulation complete. AUT's ConversationalSource is_exhausted() becomes True."""
        self._finished.set()
        self._spinner.stop()
        self.percept_source.finish()
