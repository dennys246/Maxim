"""Bridges tool errors to NAc for causal learning.

Optionally integrates with SCN for temporal indexing of tool events,
enabling discovery of time-correlated failure patterns (e.g. API rate
limits at peak hours, resource exhaustion during batch windows).
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from maxim.decisions.causal_link import Valence
from maxim.decisions.nac import NAc
from maxim.proprioception.pain import PainDetector, PainKind, PainSignal, PainType, failure_pain_kind
from maxim.memory.encoding import EncodingContractError
from maxim.utils.call_identity import CallRole, role_scope
from maxim.utils.command_text import frame_marks
from maxim.utils.logging import log_swallowed_exception
from maxim.utils.prompt_text import frame_external

if TYPE_CHECKING:
    from maxim.decisions.temporal_credit import TemporalCreditDistributor
    from maxim.memory.hippocampus import Hippocampus
    from maxim.time.scn import SCN

logger = logging.getLogger(__name__)


class ToolPainBridge:
    """Connects tool execution outcomes to NAc causal learning.

    Learning flow:
    1. Tool is about to execute -> record_tool_start(tool_name, invocation_id)
    2. Tool completes successfully -> record_tool_complete(..., success=True)
    3. Tool fails -> PainDetector emits pain -> _on_pain() records NEGATIVE outcome
    4. Future calls: should_gate_tool() queries NAc before execution

    When an SCN instance is provided, tool events are also registered as
    persistent temporal signatures so the system can learn time-of-day /
    day-of-week patterns in tool reliability; the coupled oscillator observes
    each outcome once (see ``_register_temporal_outcome``).

    Reflexion integration:
    When a surprising failure occurs (RPE > 0.3), a verbal self-critique is
    generated and stored as an episodic memory in the hippocampus.  The
    AdaptivePlanner recalls these reflections via spreading activation to
    inform future planning decisions.

    Example:
        bridge = ToolPainBridge(nac=nac, pain_detector=detector, scn=scn)

        sig = bridge.record_tool_start("web_search", "inv-1")
        # ... tool executes ...
        bridge.record_tool_complete("web_search", "inv-1", success=True)

        # Before next call
        should_gate, reason = bridge.should_gate_tool("web_search")
    """

    # Rate-limit reflections: max 1 per tool_name per window
    _REFLECTION_COOLDOWN_S = 300.0  # 5 minutes

    def __init__(
        self,
        nac: NAc,
        pain_detector: PainDetector | None = None,
        scn: SCN | None = None,
        hippocampus: Hippocampus | None = None,
        llm: Any = None,
        pain_bus: Any | None = None,
        tool_index: Any = None,
        distributor: TemporalCreditDistributor | None = None,
        agent_id: str = "",
        role: CallRole | None = None,
    ) -> None:
        # ``role``: whose cognition the reflection call is (#1227), required when ``llm`` is given, so a bridge that
        # thinks never does so unattributed by omission.
        if llm is not None and not isinstance(role, CallRole):
            raise TypeError(f"ToolPainBridge: role= must be a CallRole when llm= is given, got {role!r} (#1227)")
        self.role = role if role is not None else CallRole.UNATTRIBUTED
        self._nac = nac
        self._scn = scn
        self._hippocampus = hippocampus
        self._llm = llm
        self._tool_index = tool_index  # LearnedToolIndex for keyword weight updates
        self._distributor = distributor
        self._agent_id = agent_id
        self._lock = threading.Lock()
        self._pending_tools: dict[tuple[str, str], str] = {}
        self._pending_contexts: dict[tuple[str, str], dict[str, Any]] = {}  # (tool, inv_id) → context
        # (tool, inv_id) → the NAc pending event id ``record_event`` returned (#1207): outcomes are
        # attributed to THIS invocation's event, never to every pending event with its signature.
        self._pending_event_ids: dict[tuple[str, str], str] = {}
        # Surprise per INVOCATION (#847): the executor stamps it onto that invocation's ToolOutput,
        # so a capture reads the surprise of the action it is capturing. It replaced a single
        # ``_last_rpe`` slot that nothing ever reset, which let a capture read an EARLIER tool's
        # surprise into its salience. Bounded: entries the executor never collects age out.
        self._rpe_by_invocation: OrderedDict[str, float] = OrderedDict()
        # Pain per INVOCATION (memory-strength Phase 2S-c), collected by the executor like the
        # surprise: ``[caused, felt]`` -- the pain THIS action caused (its own delta-attributed
        # ``embodiment_failures``) and the peak pain the body felt while it ran (any bus signal
        # while it was pending). ``felt`` starts at 0.0 when this bridge observes a pain source
        # (watched, nothing yet) and None when it observes none (not measured).
        self._pain_by_invocation: OrderedDict[str, list[float | None]] = OrderedDict()
        self._observes_pain = pain_bus is not None or pain_detector is not None
        self._last_reflection_time: dict[str, float] = {}
        # Subscribe to pain signals via bus (preferred) or detector (legacy)
        if pain_bus is not None:
            pain_bus.subscribe(self._on_pain)
        elif pain_detector is not None:
            pain_detector.add_pain_callback(self._on_pain)

    _RPE_BY_INVOCATION_MAX = 256

    def _note_invocation_rpe(self, invocation_id: str, rpe: float) -> None:
        """Record the surprise of one invocation's outcome, for the executor to collect."""
        if not invocation_id:
            return
        with self._lock:
            self._rpe_by_invocation[invocation_id] = rpe
            self._rpe_by_invocation.move_to_end(invocation_id)
            while len(self._rpe_by_invocation) > self._RPE_BY_INVOCATION_MAX:
                self._rpe_by_invocation.popitem(last=False)

    def pop_invocation_rpe(self, invocation_id: str) -> float | None:
        """The surprise of THIS invocation's outcome, or None if none was computed (no causal link
        attributed it). Popped: each invocation's surprise is read once, by its own capture."""
        with self._lock:
            return self._rpe_by_invocation.pop(invocation_id, None)

    def pop_invocation_pain(self, invocation_id: str) -> float | None:
        """The pain of THIS invocation, for its capture's encoding (memory-strength Phase 2S-c).

        The pain the action CAUSED (its delta-attributed embodiment failures) when it caused any;
        otherwise the peak pain the body FELT while it ran (every pain signal published while it was
        pending) -- ``0.0`` when a pain source was watched and nothing fired, ``None`` when this
        bridge watches no pain source or never saw the invocation start. Popped, once, like the
        surprise. Continuous distress is NOT here: a latched drive breach publishes on entry and
        re-injury, not every tick -- its standing weight is the drive pressure the executor stamps.
        """
        with self._lock:
            entry = self._pain_by_invocation.pop(invocation_id, None)
        if entry is None:
            return None
        caused, felt = entry
        return caused if caused is not None else felt

    def _note_felt_pain(self, signal: PainSignal) -> None:
        """Raise the FELT pain of every pending invocation to this signal's NOCICEPTIVE intensity.

        Only physical harm is pain (``PainSignal.kind``, the owner's rule): air hunger (a drive),
        fear (anticipatory) and a tool failing (frustration) all reach this bridge on the same bus
        and are NOT recorded as pain -- the first draft recorded them, measured at 0.7 / 0.5 / 0.3.
        ``PainSignal`` validates intensity into ``[0, 1]`` at construction. Executions are serialized
        per bridge (see ``_on_embodiment_pain``), so this is normally the one running action.
        """
        intensity = signal.nociceptive_intensity
        if intensity is None:
            return
        with self._lock:
            for _tool, invocation_id in self._pending_tools:
                entry = self._pain_by_invocation.get(invocation_id)
                if entry is not None and entry[1] is not None:
                    entry[1] = max(entry[1], float(intensity))

    def _note_caused_pain(self, invocation_id: str, failures: list[dict[str, Any]]) -> None:
        """Record the pain THIS action caused: the peak of its delta-attributed NOCICEPTIVE failures.

        A ``drive:<sensor>:<band>`` failure is a homeostatic breach, not pain (``failure_pain_kind``),
        unless the sensor is health -- otherwise a caused drive discomfort would both count as pain
        and, because caused pain takes precedence, mask real harm felt in the same action. A failure
        whose ``pain`` is not a finite number in ``[0, 1]`` is skipped (a malformed body spec must not
        become a capture-contract break downstream).
        """
        values = [
            float(f["pain"])
            for f in failures
            if isinstance(f, dict)
            and failure_pain_kind(str(f.get("name", ""))) is PainKind.NOCICEPTIVE
            and isinstance(f.get("pain"), (int, float))
            and not isinstance(f.get("pain"), bool)
            and math.isfinite(float(f["pain"]))
            and 0.0 <= float(f["pain"]) <= 1.0
        ]
        if not values or not invocation_id:
            return
        with self._lock:
            entry = self._pain_by_invocation.get(invocation_id)
            if entry is not None:
                entry[0] = max(values) if entry[0] is None else max(entry[0], *values)

    def _register_temporal_outcome(
        self,
        event_type: str,
        event_signature: str,
        *,
        significance: float,
        activation: float,
        context: dict[str, Any],
    ) -> None:
        """Register ONE outcome temporally: its persistent SCN signature entry plus the distributor event.

        Two registrations, two jobs. The direct ``scn.register(event_signature, ...)`` is a PERSISTENT,
        signature-keyed bin entry (``BoundedBin.add`` keeps an id already present; nothing removes it
        across sessions) that the bin readers use for time-of-day patterns in tool reliability
        (``query_hour``, ``query_similar_time``, ``query_intersection``, bin-population thresholds). The
        distributor's ``record_event`` lays the eligibility trace and registers a per-event id that
        ``cleanup_session`` unregisters. Both used to feed the coupled oscillator, so every outcome was
        observed twice (A2): with a distributor wired, the direct entry no longer observes the
        oscillator; without one, it is the only registration and still does.
        """
        if self._scn is not None:
            try:
                from maxim.time.temporal_signature import TemporalSignature

                self._scn.register(
                    event_signature,
                    TemporalSignature.now(),
                    significance=significance,
                    observe_oscillator=self._distributor is None,
                )
            except Exception:
                log_swallowed_exception()  # SCN registration is best-effort
        self._emit_temporal_event(event_type, event_signature, activation, context)

    def _emit_temporal_event(
        self,
        event_type: str,
        event_signature: str,
        activation: float,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Emit a TemporalEvent through the distributor (best-effort).

        The distributor routes the event through NAc eligibility traces,
        SCN bin registration and phase anchoring for temporal credit
        attribution; callers go through ``_register_temporal_outcome``.
        """
        if self._distributor is None:
            return
        try:
            from uuid import uuid4

            from maxim.time.temporal_event import TemporalEvent
            from maxim.time.temporal_signature import TemporalSignature

            event = TemporalEvent(
                event_id=uuid4().hex,
                event_type=event_type,
                event_signature=event_signature,
                agent_id=self._agent_id,
                temporal_sig=TemporalSignature.now(),
                activation=activation,
                context=context or {},
            )
            self._distributor.record_event(event)
        except Exception:
            log_swallowed_exception()  # Temporal event emission is best-effort

    def record_tool_start(
        self,
        tool_name: str,
        invocation_id: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        """Record that a tool invocation is starting.

        Args:
            tool_name: Name of the tool being executed.
            invocation_id: Unique ID for this invocation.
            context: Optional context about the invocation.

        Returns:
            Event signature for tracking.
        """
        event_signature = f"tool:{tool_name}"
        event_id = self._nac.record_event(
            event_type="tool",
            event_signature=event_signature,
            context=context,
        )
        with self._lock:
            self._pending_tools[(tool_name, invocation_id)] = event_signature
            self._pending_event_ids[(tool_name, invocation_id)] = event_id
            if context:
                self._pending_contexts[(tool_name, invocation_id)] = context
            if invocation_id:
                self._pain_by_invocation[invocation_id] = [None, 0.0 if self._observes_pain else None]
                self._pain_by_invocation.move_to_end(invocation_id)
                while len(self._pain_by_invocation) > self._RPE_BY_INVOCATION_MAX:
                    self._pain_by_invocation.popitem(last=False)
        return event_signature

    def finish_invocation(self, tool_name: str, invocation_id: str) -> None:
        """Retire an invocation's pending entry however the executor's ``execute()`` exits (#851).

        The completion, embodiment-failure and failure-pain paths each pop the entry when they run,
        but a failure whose pain never reaches this bridge (the PainDetector cooldown, the PainBus
        refractory gate, no detector wired) ran none of them. Its entry stayed pending for the rest
        of the session, and ``_on_embodiment_pain``'s any-pending guard then skipped every
        world-driven body pain. The executor owns the invocation's lifecycle, so it closes it here
        whatever happened to the pain signal. Pain dispatch is synchronous, so every attribution path
        for this invocation has already run; a no-op when one of them popped the entry.
        """
        with self._lock:
            self._pending_tools.pop((tool_name, invocation_id), None)
            self._pending_contexts.pop((tool_name, invocation_id), None)
            event_id = self._pending_event_ids.pop((tool_name, invocation_id), None)
        # The NAc side of the same lifecycle (#1207): an invocation no path booked (a failure, or a
        # call that booked nothing) must not stay pending, or a later success of the same tool would
        # book it too. A no-op when an outcome already consumed it.
        if event_id is not None:
            self._nac.discard_pending_event(event_id)

    def _book_invocation(
        self,
        tool_name: str,
        invocation_id: str,
        event_signature: str,
        valence: Valence,
        context: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Book THIS invocation's outcome on its own pending event (#1207).

        ``NAc.record_outcome(event_id=...)`` attributes by SIGNATURE, which also booked every other pending
        ``tool:X`` in the window (a stale failure credited by a later success). The link is still keyed on
        the event's signature, outcome signature and context, so confidence accrues on one link across
        invocations. The id is read, not popped: ``finish_invocation`` always retires it, a no-op once this
        outcome consumed it (so an NAc error here cannot strand the event). A missing id is a broken
        lifecycle, reported and booked nowhere: it never falls back to signature attribution.
        """
        with self._lock:
            event_id = self._pending_event_ids.get((tool_name, invocation_id))
        if event_id is None:
            logger.warning(
                "tool-pain bridge: no NAc event id for %s/%s; outcome not booked (#1207)", tool_name, invocation_id
            )
            return []
        return self._nac.record_outcome_full(
            outcome_type="result",
            outcome_signature=f"{event_signature}:{valence.value}",
            outcome_valence=valence,
            context=context,
            attributed_event_id=event_id,
        )

    def record_tool_complete(
        self,
        tool_name: str,
        invocation_id: str,
        success: bool,
        *,
        outcome_valence: Valence | None = None,
    ) -> float:
        """Record that a tool invocation completed.

        Args:
            tool_name: Name of the tool.
            invocation_id: Unique ID for this invocation.
            success: Whether the tool succeeded.
            outcome_valence: The learning tier for this completion, when the
                caller knows it. **This is the third state ``success`` cannot
                express** (D53): a tool that ran and accomplished nothing
                attributable — a motion clamped at a joint limit, a turn that
                could not be verified to have reached its target — is neither
                a success nor a harm, and must book ``Valence.NEUTRAL`` so it
                lands in NEITHER ``get_positive_outcomes`` nor
                ``get_negative_outcomes`` and contributes zero to
                ``recommend_action``'s causal component. Defaults to
                ``POSITIVE`` when ``success`` and the caller says nothing,
                preserving the historical contract for existing callers.

        Returns:
            RPE magnitude from NAc Rescorla-Wagner update (0.0 if no links).
            High values indicate surprising outcomes useful for memory salience.
        """
        with self._lock:
            event_signature = self._pending_tools.pop((tool_name, invocation_id), None)
            tool_context = self._pending_contexts.pop((tool_name, invocation_id), None)
        valence = outcome_valence if outcome_valence is not None else Valence.POSITIVE
        # NEUTRAL is recorded, not dropped: "this ran and taught nothing" is a
        # real observation that should move the Rescorla-Wagner predictor
        # toward the 0.5 prior. Only a mechanical failure still short-circuits
        # here (the direct-attribution paths own that).
        if event_signature and success and valence is not Valence.NEGATIVE:
            links = self._book_invocation(tool_name, invocation_id, event_signature, valence)
            rpe = max((lnk.last_rpe or 0.0 for lnk in links), default=0.0) if links else 0.0
            self._note_invocation_rpe(invocation_id, rpe)
            self._create_causal_edges(links)

            # Update learned tool index keyword weights. A NEUTRAL outcome
            # must NOT strengthen the goal→tool keyword association or
            # discover new keywords from it — the tool ran, but nothing
            # attributable happened, so there is no evidence this tool serves
            # this goal. ``record_outcome(success=False)`` is
            # counts-but-does-not-weaken, which is the correct neutral
            # behaviour under the index's existing two-valued API. (The index
            # therefore cannot yet tell "ineffective" from "failed"; both
            # merely fail to reinforce, so nothing is mis-learned.)
            _index_success = valence is Valence.POSITIVE
            if self._tool_index is not None and tool_context:
                goal_text = tool_context.get("goal", "")
                if goal_text:
                    self._tool_index.record_outcome(goal_text, tool_name, success=_index_success)

            # One temporal registration for the outcome (mild positive signal)
            self._register_temporal_outcome(
                "tool",
                event_signature,
                significance=0.3,
                activation=0.3,
                context={
                    "outcome": "success" if valence is Valence.POSITIVE else "ineffective",
                    "tool_name": tool_name,
                },
            )

            return rpe
        return 0.0

    def record_tool_failure(self, tool_name: str, invocation_id: str) -> str | None:
        """Book a failure of an invocation that RAN (#1200 Stage 2; owner decisions TF1-TF9).

        One NEGATIVE on the invocation's own NAc event (Stage 1's by-id attribution) and its surprise noted
        for the executor's ``ToolOutput.rpe``. Returns the event signature it booked under, or ``None`` when
        nothing was booked: no pending entry (a human driving, a speculative call, a call that never
        started) or no link written (the run outlasted NAc's window, or an unattributed match consumed the
        event). ``tool_dispatch.record_outcome`` skips its own NEGATIVE only for that exact signature, so a
        failure is booked once and a ``None`` leaves dispatch booking as before.

        Deliberately narrower than ``_on_pain``'s tool branch: no reflexion (TF4: the memory-strength 2c tag
        does not yet count one event once), no temporal event or SCN registration (TF5), no CAUSES edges, no
        learned-index update, and no ``agent_id`` in the context (a failures-only Welford would read as a
        reliable action). It pops ``_pending_tools`` / ``_pending_contexts`` only: ``_book_invocation`` reads
        the event id and ``finish_invocation`` retires it.
        """
        with self._lock:
            event_signature = self._pending_tools.pop((tool_name, invocation_id), None)
            self._pending_contexts.pop((tool_name, invocation_id), None)
        if not event_signature:
            return None
        links = self._book_invocation(tool_name, invocation_id, event_signature, Valence.NEGATIVE)
        if not links:
            return None  # nothing attributed: no surprise to note (``pop_invocation_rpe`` then reads None)
        # The links are written: from here the failure IS booked, and a raise must not report it as unbooked,
        # or dispatch books it again (#1221 item 2). The surprise is lost, not the booking.
        try:
            self._note_invocation_rpe(invocation_id, max((lnk.last_rpe or 0.0) for lnk in links))
        except Exception:
            log_swallowed_exception(site="tool_pain_bridge.py:record_tool_failure")
        return event_signature

    def record_tool_embodiment_failure(
        self,
        tool_name: str,
        invocation_id: str,
        failures: list[dict[str, Any]],
    ) -> float:
        """Attribute embodiment failures to a pending tool event — directly.

        Called by the executor after ``tool.run()`` returns with
        ``ToolOutput.side_effects["embodiment_failures"]`` populated
        (the tool ran, but the body produced SEM failures). This is the
        production replacement for the pre-fix attribution path that
        relied on ``_on_embodiment_pain``'s context-similarity match —
        which silently failed because the pending tool event's context
        (``{"params": ...}``) shared zero keys with the rich outcome
        context emitted by ``body.py::_publish_pain``. See
        ``docs/plans/archive/sem_execution_hook.md`` Stage 1 for the full
        root-cause writeup.

        This method pops the pending tool event by ``(tool_name,
        invocation_id)`` and books it on that invocation's own NAc event
        id (``_book_invocation`` → ``record_outcome_full(attributed_event_id=...)``,
        #1207) — NO context similarity, NO attribution ambiguity. Mirrors the shape of
        :meth:`record_tool_complete` on the failure side. Specifically,
        this method also:

        - updates ``_tool_index`` with a negative outcome (the learned
          tool index was previously asymmetric — only positive outcomes
          updated the keyword weights, so the index silently biased
          toward tools that happened to succeed first)
        - generates + stores a reflexion memory when ``rpe > 0.3``
          (surprising failures are exactly the signal reflexion is
          designed to learn from — the pre-fix ``_on_pain`` embodiment
          branch already did this, so dropping it would be a
          behavioral regression)

        Args:
            tool_name: Name of the tool whose execution produced the
                embodiment failures.
            invocation_id: Unique invocation ID from the executor.
            failures: Non-empty list of failure event dicts. Shape per
                entry: ``{"name": failure_mode, "entity": entity_path,
                "pain": intensity}``. The first entry's metadata
                populates the outcome context. Callers MUST ensure the
                list is non-empty — the executor's branch
                (``runtime/executor.py``) already guards on this, and
                an empty list here indicates a programming error.

        Returns:
            RPE magnitude from NAc's Rescorla-Wagner update. Zero if no
            pending event matched or no links formed.

        Raises:
            ValueError: If ``failures`` is empty. This is a precondition
                violation; the caller's guard is the load-bearing check.
        """
        if not failures:
            raise ValueError(
                "record_tool_embodiment_failure requires a non-empty failures list; "
                "the caller (runtime/executor.py) is responsible for gating on this."
            )

        self._note_caused_pain(invocation_id, failures)  # memory-strength Phase 2S-c
        with self._lock:
            event_signature = self._pending_tools.pop((tool_name, invocation_id), None)
            tool_context = self._pending_contexts.pop((tool_name, invocation_id), None)
        if not event_signature:
            return 0.0

        primary = failures[0]
        outcome_context: dict[str, Any] = {
            "source": "embodiment",
            "failure_mode": primary.get("name", ""),
            "entity": primary.get("entity", ""),
            "intensity": float(primary.get("pain", 0.0)),
            "failures": failures,
        }

        links = self._book_invocation(tool_name, invocation_id, event_signature, Valence.NEGATIVE, outcome_context)
        rpe = max((lnk.last_rpe or 0.0 for lnk in links), default=0.0) if links else 0.0
        self._note_invocation_rpe(invocation_id, rpe)
        self._create_causal_edges(links)

        # Parity with record_tool_complete's tool-index update, on the
        # negative side. Without this, the learned tool index silently
        # biases toward tools that happened to succeed first — an
        # asymmetric-bias bug the pre-merge review caught.
        if self._tool_index is not None and tool_context:
            goal_text = tool_context.get("goal", "")
            if goal_text:
                self._tool_index.record_outcome(goal_text, tool_name, success=False)

        # Reflexion: generate + store verbal self-critique for surprising
        # failures. Mirrors the `_on_pain` embodiment branch the pre-fix
        # path used — dropping it would be a silent behavioral regression
        # on exactly the signal reflexion exists to capture.
        if rpe > 0.3 and links:
            action_dict = {"tool_name": tool_name, "params": outcome_context}
            error_str = f"embodiment:{outcome_context['failure_mode']}"
            reflection = self._generate_reflection(links, action_dict, error_str, outcome_context)
            if reflection:
                self._store_reflection(reflection, action_dict, surprise=rpe)

        # One temporal registration for the outcome (mirror record_tool_complete path).
        self._register_temporal_outcome(
            "pain",
            event_signature,
            significance=outcome_context["intensity"] or 0.5,
            activation=outcome_context.get("intensity") or 0.5,
            context={
                "outcome": "embodiment_failure",
                "tool_name": tool_name,
                "failure_mode": outcome_context.get("failure_mode", ""),
            },
        )

        return rpe

    def _on_pain(self, signal: PainSignal) -> None:
        """Handle pain signals from tool failures and embodiment failures."""
        # Record-only (2S-c): notes felt NOCICEPTIVE pain for the pending invocations' captures. The
        # reward/pain-NAc paths below are unchanged and still see every signal, whatever its kind --
        # provided every PainType is classified (classify_pain raises otherwise; test-pinned).
        self._note_felt_pain(signal)
        # Embodiment-sourced failures (SEM entities)
        if signal.context.get("source") == "embodiment":
            self._on_embodiment_pain(signal)
            return

        # Dormant since 2026-10-10 for executor-invoked failures (#1200 Stage 2): the executor books a failure that
        # ran through ``record_tool_failure`` BEFORE ``_report_failure`` signals the detector, so the pending entry is
        # gone when that signal arrives here and this branch books nothing (no reflexion, SCN or temporal event,
        # TF4/TF5). It stays wired for a TOOL_* signal from any other source; Stage 3 deletes it.
        if signal.pain_type not in (
            PainType.TOOL_FAILURE,
            PainType.TOOL_TIMEOUT,
            PainType.TOOL_INVALID_INPUT,
        ):
            return
        tool_name = signal.context.get("tool_name", "")
        invocation_id = signal.context.get("invocation_id", "")
        with self._lock:
            event_signature = self._pending_tools.pop((tool_name, invocation_id), None)
            self._pending_contexts.pop((tool_name, invocation_id), None)
        if event_signature:
            links = self._book_invocation(
                tool_name, invocation_id, event_signature, Valence.NEGATIVE, dict(signal.context or {})
            )
            rpe = max((lnk.last_rpe or 0.0 for lnk in links), default=0.0) if links else 0.0
            self._note_invocation_rpe(invocation_id, rpe)
            self._create_causal_edges(links)

            # Reflexion: generate and store verbal self-critique for surprising failures
            if rpe > 0.3:
                action_dict = {"tool_name": tool_name, "params": signal.context}
                error_str = signal.context.get("error", str(signal.pain_type.value))
                reflection = self._generate_reflection(links, action_dict, error_str, signal.context)
                if reflection:
                    self._store_reflection(reflection, action_dict, surprise=rpe)

            # One temporal registration for the outcome
            self._register_temporal_outcome(
                "pain",
                event_signature,
                significance=signal.intensity,
                activation=signal.intensity,
                context={"outcome": "tool_pain", "tool_name": tool_name, "pain_type": signal.pain_type.value},
            )

    def _on_embodiment_pain(self, signal: PainSignal) -> None:
        """Handle pain signals from embodiment failures (SEM entities).

        Two paths:

        1. **Tool-invoked** (ANY pending tool is in flight): SKIP NAc
           attribution here. The executor will call
           :meth:`record_tool_embodiment_failure` after ``tool.run()``
           returns, using direct ``(tool_name, invocation_id)`` lookup.
           This is the production path for tool-invoked SEM affordances.
           The pre-fix context-similarity attribution silently failed
           for this case (``{"params": ...}`` vs the rich outcome
           context shared zero keys).

        2. **Out-of-band** (no pending tool): fall through to
           ``record_outcome_full`` with the rich signal context, letting
           NAc's temporal-window + context-similarity path attribute the
           pain to any other pending events. This is the autonomous-SEM
           tick path — a joint limit trips while no tool is running.

        **Broad-guard semantics** (cross-confirmed in the pre-merge
        review): the guard checks ``bool(self._pending_tools)`` — ANY
        pending tool suppresses attribution here, not just the specific
        tool whose modulator caused this pain. This is safe under the
        current **serialized-executor** contract (one ``Executor`` +
        one ``ToolPainBridge`` per agent instance; executions are
        serialized through ``Executor._lock``; concurrent executions
        happen only across agents and each agent has its own bridge).
        If a future refactor introduces concurrent in-flight tool
        executions sharing a single bridge, this guard becomes
        **over-broad** and will silently drop out-of-band embodiment
        pain for the duration of any pending tool. Narrow the guard
        at that point by iterating ``_pending_contexts`` and matching
        ``signal.context.get("entity")`` against stored per-pending
        entity metadata — which requires the executor to record entity
        at ``record_tool_start`` time.

        **Out-of-band path weakness** (also cross-confirmed): the
        context-similarity fall-through (``record_outcome_full`` below)
        remains subject to the same ``{"params": ...}`` vs rich-context
        mismatch that motivated this fix — it only attributes when a
        pending NON-tool event happens to share keys with the
        embodiment outcome. This is acceptable as Stage 1 scope
        because out-of-band embodiment pain has no direct-lookup key
        available. If this silently-drops-attribution case becomes a
        problem in practice, the remedy is a future stage that enriches
        the pending-event context on the non-tool path, not another
        band-aid here.

        The guard is only as good as the pending map: it relies on the executor retiring every
        invocation it started (``finish_invocation``, from ``Executor.execute``'s ``finally``,
        #851). A new caller of ``record_tool_start`` must retire its invocations the same way, or
        one stale entry switches this path off for the rest of the session.

        The guard reads ``self._pending_tools`` under the existing lock
        — no new threadlocal, no new ContextVar, no re-entrancy hazard
        (explicitly forbidden by ``proprioception/pain_bus.py`` docstring
        after the Substrate P2 Stage 2 incident).
        """
        with self._lock:
            has_pending_tool = bool(self._pending_tools)
        if has_pending_tool:
            # Executor will attribute via record_tool_embodiment_failure
            # after tool.run returns. Skip here to avoid both (a) the
            # broken context-similarity path and (b) double-recording.
            # See the broad-guard-semantics note in the docstring for
            # the serialized-executor assumption.
            return

        entity_path = signal.context.get("entity", "")
        failure_mode = signal.context.get("failure_mode", "")
        composes = signal.context.get("composes", [])
        entity_type = signal.context.get("entity_type", "")

        # Build event signature from entity + failure
        event_signature = f"embodiment:{entity_path}:{failure_mode}"

        # Record in NAc as a causal observation
        links = self._nac.record_outcome_full(
            outcome_type="embodiment_failure",
            outcome_signature=event_signature,
            outcome_valence=Valence.NEGATIVE,
            context={
                "source": "embodiment",
                "entity": entity_path,
                "entity_type": entity_type,
                "failure_mode": failure_mode,
                "composes": composes,
                "intensity": signal.intensity,
                "sensor_readings": signal.context.get("sensor_readings", {}),
            },
        )

        # World-driven embodiment pain belongs to no tool invocation, so its surprise is not
        # stamped on any action's capture (the pain-memory subscriber captures the pain itself).
        self._create_causal_edges(links)

        # One temporal registration for the outcome
        self._register_temporal_outcome(
            "pain",
            event_signature,
            significance=signal.intensity,
            activation=signal.intensity,
            context={"outcome": "embodiment_pain", "entity": entity_path, "failure_mode": failure_mode},
        )

    def _create_causal_edges(self, links: list) -> None:
        """Create CAUSES edges for surprising outcomes (RPE > 0.3).

        Connects older episodes in each link's memory_ids to the newest
        episode, threading a causal chain through the hippocampus graph.
        """
        if self._hippocampus is None or not links:
            return
        from maxim.agents.bus import EdgeType

        for link in links:
            if (link.last_rpe or 0.0) < 0.3:
                continue
            mem_ids = link.memory_ids
            if len(mem_ids) < 2:
                continue
            # Connect older episodes to the newest via CAUSES
            newest = mem_ids[-1]
            for older_id in mem_ids[-5:-1]:
                try:
                    self._hippocampus.graph.add_edge(
                        source=older_id,
                        target=newest,
                        edge_type=EdgeType.CAUSES,
                        weight=link.confidence,
                    )
                except Exception:
                    log_swallowed_exception()

    # ── Reflexion: verbal self-critique on surprising failures ──────────

    def _generate_reflection(
        self,
        links: list,
        action: dict[str, Any],
        error: str,
        context: dict[str, Any],
    ) -> str | None:
        """Generate a verbal reflection on surprising failure.

        Only called when RPE > 0.3 (surprising).  Rate-limited to one
        reflection per tool_name per ``_REFLECTION_COOLDOWN_S`` seconds.
        """
        tool_name = action.get("tool_name", "")

        # Rate-limit: skip if we recently reflected on this tool
        import time as _time

        now = _time.time()
        last = self._last_reflection_time.get(tool_name, 0.0)
        if now - last < self._REFLECTION_COOLDOWN_S:
            return None

        surprising_links = [lnk for lnk in links if (lnk.last_rpe or 0.0) > 0.3]
        if not surprising_links:
            return None

        self._last_reflection_time[tool_name] = now

        if self._llm is None:
            # Template-based fallback (no LLM required)
            link = surprising_links[0]
            ctx_summary = ", ".join(f"{k}={v}" for k, v in list(context.items())[:3])
            return (
                f"Unexpected failure: {tool_name} failed with '{error}'. "
                f"Predicted success with value {link.predicted_value:.2f} "
                f"but actual was negative. "
                f"RPE={link.last_rpe:.2f}. Context: {ctx_summary}. "
                f"Consider: different parameters or alternative tool next time."
            )

        # LLM-generated reflection
        marks = frame_marks(tool_name)
        if any(marks.values()):  # the context repeats the error, so both are framed
            error = frame_external("tool_error", str(error), **marks)
            shown_context = frame_external("tool_error", str(context), **marks)
        else:
            shown_context = str(context)
        prompt = (
            f"A tool execution failed unexpectedly. Briefly explain what "
            f"went wrong and what to try differently next time.\n"
            f"Tool: {tool_name}\n"
            f"Error: {error}\n"
            f"Expected outcome value: {surprising_links[0].predicted_value:.2f}\n"
            f"Actual: failure (RPE={surprising_links[0].last_rpe:.2f})\n"
            f"Context: {shown_context}\n"
            f"Reply in 1-2 sentences."
        )
        try:
            with role_scope(self.role):
                reflection: str | None = self._llm.generate(prompt, max_tokens=100)
            return reflection
        except Exception as e:
            logger.debug("LLM reflection generation failed: %s", e)
            return None

    def _store_reflection(self, reflection: str, action: dict[str, Any], *, surprise: float) -> None:
        """Store reflection as high-salience episodic memory in hippocampus.

        ``surprise`` is the |RPE| of the failure being reflected on -- the same invocation's value
        the executor stamps on its ToolOutput -- and is the one signal this capture MEASURED
        (memory-strength Phase 2b). The loop's capture of the same action records it too: two
        traces from one event, which the Phase 2c strategy must not count twice.
        """
        if self._hippocampus is None or not reflection:
            return
        from maxim.memory.encoding import EncodingSignals

        # Built before the try: a surprise outside [0, 1] is a broken invariant, loud here.
        encoding = EncodingSignals(
            site="reflexion",
            salience=None,
            novelty=None,
            surprise=surprise,
            pain=None,
            drive_pressure=None,
            drive_relief=None,
        )
        try:
            from maxim.memory.types import (
                Action as MemAction,
                Context as MemContext,
                Decision as MemDecision,
                Outcome as MemOutcome,
                Perception as MemPerception,
            )

            self._hippocampus.capture(
                # 0.9 / 0.8 below are constants for every reflection, not measurements.
                encoding=encoding,
                perception=MemPerception(
                    salience=0.9,
                    novelty=0.8,
                    observations={"type": "reflection", "source": "reflexion"},
                ),
                context=MemContext(
                    active_goal=action.get("tool_name", ""),
                ),
                decision=MemDecision(
                    intent={"goal": "learn_from_failure"},
                ),
                action=MemAction(
                    tool_name=action.get("tool_name", ""),
                    tool_params=action.get("params", {}),
                ),
                outcome=MemOutcome(
                    success=False,
                    result={"reflection": reflection},
                ),
            )
        except EncodingContractError:
            raise  # a capture-contract break, not a runtime hiccup
        except Exception as e:
            logger.debug("Failed to store reflection: %s", e)

    def should_gate_tool(
        self,
        tool_name: str,
        context: dict[str, Any] | None = None,
        tool_params: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Check if a tool should be gated due to predicted failure.

        Args:
            tool_name: Name of the tool to check.
            context: Optional context for the prediction.
            tool_params: Tool call parameters (for compound signature).

        Returns:
            Tuple of (should_gate, reason).
        """
        from maxim.runtime.tool_dispatch import build_tool_signature

        event_signature = build_tool_signature(tool_name, tool_params)
        prediction = self._nac.predict(
            event_type="tool",
            event_signature=event_signature,
            context=context,
        )
        if prediction is None:
            return False, ""
        if prediction.predicted_valence == Valence.NEGATIVE and prediction.confidence >= 0.4:
            return True, (
                f"NAc predicts '{tool_name}' will fail "
                f"(value={prediction.predicted_value:.2f}, "
                f"confidence={prediction.confidence:.2f})"
            )
        return False, ""


__all__ = ["ToolPainBridge"]
