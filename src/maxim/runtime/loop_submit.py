"""The agent loop's §6 submit, first half: the tick's context and whether it is worth a submission (1.3.6 loop
phase 2, slice 7a).

``prepare_submission`` is what one pass of ``agent_loop.run_agentic_loop`` does inside §6's submit ``try`` before the
request assembly, moved verbatim from the loop's body in three pieces so each function stays at 200 lines or fewer
(owner decision 2026-11-21):

- ``build_tick_context``: ``memory.build_context()``, or a minimal context for a pending follow-up or an escalating
  audio-only pass; the percept's bio-enrichment and auto-sense text; Wire-A's cluster-bias annotations and their sources
  and W1's grayscale-tool annotations (one kill switch, ``MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION``).
- ``gate_submission``: is anything worth a submission? A fresh CLI percept or an escalating audio pass; then, given a
  context, ``_scan_context_inputs``: a new CLI input (voice needs a wake word, Selfy's commands are skipped), spoken
  "maxim", a keyword or hard-override percept or a requested plan change (``loop_perception.context_addresses_the_llm``,
  #1185), a pending action follow-up (carried typed and cleared, never folded into the inputs, #835; with the inputs
  held for it under planning liveness). Nothing meaningful, or sleep without a wake keyword, drops the context;
  the new input is marked processed.

A raise anywhere here still reaches the loop's ``except`` around the whole submit, as before. By rule (a),
``_take_deferred_inputs`` (called only from this code) moved here too.

**What it returns.** ``SubmitGate``: the values the request assembly reads (the context or None, the new CLI input,
sleep, the inputs held for the follow-up, and a pending follow-up as a typed view with its parent's origin: the one
the request answers, or the one riding a new input's request; #835). Nothing here is carried to a later pass: the
gate's loop variable ``cli_input`` used to rebind the body's local, but the body reassigns that every pass before reading
it.

**Arguments.** Explicit keywords, never the loop's ``LoopRun`` (rule (d)), each the loop's own local named as the body
names it (``_loop_nac``, ``_audio_escalate_this_tick``, ...), so the moved text is byte for byte the inline text,
re-indented. The code LOGS on the ``maxim.runtime.agent_loop`` logger (``logger`` below is that same object).

Characterization: ``tests/unit/test_loop_submit_gate_characterization.py`` (written before the move, through the public
``run_agentic_loop``, and kept green by it); the audio and auto-sense parts are also pinned by
``tests/unit/test_loop_perception_characterization.py``.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from maxim.agents.llm_types import FollowupView

from maxim.runtime.loop_controller import is_unread_input
from maxim.runtime.loop_perception import context_addresses_the_llm, waiting_input_texts
from maxim.runtime.loop_state import operational_mode
from maxim.utils.input_source import InputSource, as_input_source, with_origins

# The SAME logger object as ``agent_loop.logger`` (logging returns one logger per name), so records keep
# the ``maxim.runtime.agent_loop`` name.
logger = logging.getLogger("maxim.runtime.agent_loop")


@dataclass(frozen=True)
class SubmitGate:
    """What §6's first half hands the request assembly (module docstring).

    Runtime-ephemeral: built and consumed inside one pass of ``run_agentic_loop``, never persisted and never sent
    anywhere, so the CC3 forward-compat rule for frozen dataclasses does not apply.
    """

    context: Any  # the StructuredContext to submit, or None (nothing worth a submission)
    new_cli_input: str | None
    is_sleeping: bool
    # Inputs held while a planning job was in flight, each WITH its origin (#1943, point 5): text and origin travel as
    # one pair until the request is built, so they can never come from different reads.
    deferred_inputs: list[tuple[str, InputSource]]
    # The follow-up this submission answers (#1943, P3): set only when the follow-up IS the request (no new input
    # came in the same tick, whose request then wins: R6). None otherwise.
    followup: FollowupView | None = None
    # The origin at the scanned input's own position in ``cli_inputs`` / ``cli_input_origins`` (#1943, point 1);
    # None when ``new_cli_input`` is not a scanned one (it is then the stored input, whose origin the loop recorded).
    new_cli_input_origin: InputSource | None = None
    # The follow-up that rides a request answering a NEW input of the same tick (#835, #1721; owner 2026-12-18): the
    # model sees the result as a typed section of that request, never as an input. Never set with ``followup``.
    accompanying_followup: FollowupView | None = None
    # Who the follow-up's parent turn came from (``ActionFollowup.origin``, the composite), counted in the request's
    # origin whenever a follow-up rides it (#835 design pass, DO-NOT-BUILD 1): it once rode in as the appended line's
    # origin, so without it a voice turn's follow-up would submit as SELF. None when no follow-up rides.
    followup_origin: InputSource | None = None

    def __post_init__(self) -> None:
        if self.followup is not None and self.accompanying_followup is not None:
            raise ValueError("a request answers its follow-up or carries it beside a new input, never both (#835)")


@dataclass(frozen=True)
class _ContextScan:
    """``_scan_context_inputs``' results, the gate locals it may rebind. Runtime-ephemeral, as ``SubmitGate``."""

    new_cli_input: str | None
    has_meaningful_input: bool
    deferred_inputs: list[tuple[str, InputSource]]  # as ``SubmitGate.deferred_inputs``
    followup: FollowupView | None = None  # as ``SubmitGate.followup``
    new_cli_input_origin: InputSource | None = None  # as ``SubmitGate.new_cli_input_origin``
    accompanying_followup: FollowupView | None = None  # as ``SubmitGate.accompanying_followup``
    followup_origin: InputSource | None = None  # as ``SubmitGate.followup_origin``


def _take_deferred_inputs(
    context: Any, processed_cli_inputs: Any, liveness_on: bool, *, waiting: Collection[str]
) -> list[tuple[str, InputSource]]:
    """The inputs held back while a planning job was in flight, taken alongside the follow-up that is now being
    submitted (#1048): without this the follow-up branch would drop them, or they would preempt the follow-up.
    Marks them processed. Empty for a loop without planning liveness. A text still waiting in the deferred slot
    (``waiting``) is not taken: it is submitted when the loop takes it (#1928). Each comes with the origin at its own
    position in ``cli_input_origins`` (#1943, point 5; ``with_origins``: UNKNOWN where none was recorded)."""
    if not liveness_on or context is None:
        return []
    paired = with_origins(context.cli_inputs, getattr(context, "cli_input_origins", None))
    taken = [(c, o) for c, o in paired if is_unread_input(c, processed_cli_inputs, waiting=waiting)]
    for c, _origin in taken:
        processed_cli_inputs.append(c)
    if taken:
        logger.debug("Deferred inputs ride the follow-up: %s", [c[:60] for c, _origin in taken])
    return taken


def _warn_slept_followup(scan: _ContextScan | None) -> None:
    """Say, by shape only (tool, length), a tool result that a sleeping tick drops unshown (#835 review): the scan has
    already taken it from ``ctrl.pending_action_followup``, and a tool's result never wakes the agent (only an input's
    wake word does), so the drop is said here, never silently."""
    for view in (scan.followup, scan.accompanying_followup) if scan is not None else ():
        if view is not None:
            logger.warning(
                "Sleep state: a tool result is dropped unshown (tool=%s, %d chars)", view.tool, len(view.framed_result)
            )


def _framed_followup(followup: Any) -> tuple[str, str]:
    """THE framing step for a follow-up's result (#823, #1549), used only by ``followup_view`` (#1943; #835 deleted the
    synthetic ``[ACTION_FOLLOWUP`` input line), so no producer can bypass the frame: the safe tool name, and the
    result framed as data (external for ``batched_exploration`` and a tool that declares ``untrusted_output``: either
    may carry fetched pages, recalled or stored text). The safe tool name is ``safe_tool_name``'s (#1549 review): a
    refused follow-up names the tool the MODEL chose, which may carry a line break or a header."""
    from maxim.modes.definitions import output_is_external
    from maxim.utils.content_safety import frame_tool_output, safe_tool_name

    tool = followup.tool
    external = output_is_external(tool, untrusted_output=followup.untrusted_output)
    return safe_tool_name(tool), frame_tool_output(tool, followup.result or "", external=external)


def followup_view(followup: Any) -> FollowupView:
    """The follow-up as the prompt renders it (#1943, P3): its framed result and safe tool name (``_framed_followup``)
    with the query it answers and that query's bound origin (``ActionFollowup.query_origin``), carried on the request
    so the prompt never re-finds the follow-up by a text prefix."""
    tool, framed = _framed_followup(followup)
    return FollowupView(
        followup_type=str(followup.followup_type),
        tool=tool,
        mode=str(followup.mode),
        framed_result=framed,
        query=str(followup.original_query or ""),
        query_origin=as_input_source(followup.query_origin),
    )


def prepare_submission(
    *,
    memory: Any,
    ctrl: Any,
    executor: Any,
    state: Any,
    sim: Any,
    cli_input: Any,
    processed_cli_inputs: Any,
    _audio_escalate_this_tick: bool,
    _percept_enrichment_text: str,
    _auto_sense_text: str,
    _loop_nac: Any,
    _loop_agent_id: str,
    _planning_liveness_on: bool,
) -> SubmitGate:
    """§6, before the request assembly: the tick's context, then the gate (module docstring)."""
    context = build_tick_context(
        memory=memory,
        ctrl=ctrl,
        executor=executor,
        state=state,
        _audio_escalate_this_tick=_audio_escalate_this_tick,
        _percept_enrichment_text=_percept_enrichment_text,
        _auto_sense_text=_auto_sense_text,
        _loop_nac=_loop_nac,
        _loop_agent_id=_loop_agent_id,
    )
    return gate_submission(
        context=context,
        cli_input=cli_input,
        state=state,
        ctrl=ctrl,
        sim=sim,
        processed_cli_inputs=processed_cli_inputs,
        _audio_escalate_this_tick=_audio_escalate_this_tick,
        _planning_liveness_on=_planning_liveness_on,
    )


def build_tick_context(
    *,
    memory: Any,
    ctrl: Any,
    executor: Any,
    state: Any,
    _audio_escalate_this_tick: bool,
    _percept_enrichment_text: str,
    _auto_sense_text: str,
    _loop_nac: Any,
    _loop_agent_id: str,
) -> Any:
    """The tick's context with its enrichment and annotations, or None (module docstring)."""
    context = None
    if hasattr(memory, "build_context"):
        context = memory.build_context()

    # CRITICAL: If there's a pending action followup but no context,
    # create a minimal context to ensure the followup gets processed.
    # This fixes the bug where search results were returned but not
    # processed because memory.build_context() returned None.
    if (ctrl.pending_action_followup or state.data.get("pending_modification")) and context is None:
        from maxim.agents.bus import StructuredContext

        context = StructuredContext(
            timestamp=time.time(),
            mode=operational_mode(executor, state),
            autonomy_level=state.data.get("autonomy_level", "supervised"),
            internet_access=state.data.get("internet_access", False),
        )
        logger.info("Created minimal context for pending action followup")

    # §1.16 B1: a salient audio percept escalated this tick but
    # carries no text, so memory may have built no context — mint
    # a minimal one to carry the auto_sense_context (the azimuth
    # line) into the submission.
    if _audio_escalate_this_tick and context is None:
        from maxim.agents.bus import StructuredContext

        context = StructuredContext(
            timestamp=time.time(),
            mode=operational_mode(executor, state),
            autonomy_level=state.data.get("autonomy_level", "supervised"),
            internet_access=state.data.get("internet_access", False),
        )
        logger.debug("Created minimal context for audio-orient escalation")

    # Inject bio-enrichment context if percept passed novelty gate
    if context is not None and _percept_enrichment_text:
        context.bio_enrichment_context = _percept_enrichment_text

    # Auto-sense context (section 1.15) — passive perception
    if context is not None and _auto_sense_text:
        context.auto_sense_context = _auto_sense_text

    # Wire-A (release_0_9_1.md Stage 2): cluster-bias annotation.
    # Surface NAc agent-wide tool-bias to the LLM proposer so it
    # can read substrate-acquired signal across percept regimes
    # the substrate didn't directly drill (Roy-2c finding).
    #
    # The env var MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION=1 disables
    # the read for the Roy-3 ablation; absence → on by default.
    # Truthy-value parsing is shared with the conftest scrub +
    # test suite via ``annotation_disabled_via_env`` so a future
    # divergence here trips the test layer.
    #
    # ValueError narrowing per pre-merge review (architecture
    # lens): a misconfigured per-agent stash (empty agent_id)
    # MUST surface loudly via the WARNING log so the Roy-3
    # measurement arm doesn't silently degrade to
    # annotation-off behavior. Other exceptions propagate —
    # the producer is on the LLM-submission hot path; a real
    # bug here is correctness-critical (Roy-3 evidence
    # integrity), not a recoverable nuisance.
    #
    # NOTE: the deliberation cycle re-submits the same context
    # object without re-running this hook, so biases captured
    # here are the snapshot at first submission. Bias change
    # within a 1-tick deliberation cycle is bounded by
    # ``reward_bias_alpha`` per call (~0.15); the stale-by-one-
    # tick read is acceptable, and avoiding per-cycle re-reads
    # keeps NAc lock contention bounded.
    from maxim.prompts.cluster_bias_annotation import annotation_disabled_via_env

    if (
        context is not None
        and _loop_nac is not None
        and not annotation_disabled_via_env(os.environ.get("MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION"))
    ):
        try:
            context.cluster_bias_annotations = _loop_nac.get_agent_tool_biases(
                agent_id=_loop_agent_id,
                top_n=5,
            )
            # S1 credit-source provenance: same agent-wide
            # aggregation, keyed by RAW tool signature so the
            # composer can join before the prefix strip.
            # Pre-S1 persisted state has no sources — the
            # empty dict renders the pre-S1 format.
            context.cluster_bias_sources = _loop_nac.get_cluster_reward_sources(
                agent_id=_loop_agent_id,
            )
        except ValueError as e:
            logger.warning(
                "Wire-A annotation skipped due to invalid agent_id (%s); Roy-3 measurement integrity may be affected.",
                e,
            )
            context.cluster_bias_annotations = None
            context.cluster_bias_sources = None

    # W1 sense_tool_registry MVP (grayscale visibility).
    # Surfaces SEM-derived tools the substrate has a
    # non-zero reward bias for but that are NOT in the
    # active scene roster — the Roy-3a-retry gap. The
    # full filter (strip ``tool:`` prefix, exclude
    # active, require SEM kind, cap at top-N) lives in
    # ``prompts/grayscale_tools_annotation.py`` so it
    # can be unit-tested against realistic NAc-shaped
    # input — the pre-merge bio-fidelity review caught
    # a silent prefix mismatch the in-line producer
    # would have hidden in production.
    #
    # Reuses ``cluster_bias_annotations`` populated by
    # the Wire-A block above so the producer makes ONE
    # NAc call per submission, not two.
    #
    # Shares Wire-A's env-var kill switch
    # (MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION=1). The two
    # sections are different surfaces of the same
    # substrate signal; disabling one without the other
    # leaks the signal under a different header and
    # pollutes Roy ablation evidence.
    if (
        context is not None
        and _loop_nac is not None
        and executor is not None
        and not annotation_disabled_via_env(os.environ.get("MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION"))
    ):
        try:
            _gs_registry = getattr(executor, "_registry", None) or getattr(executor, "registry", None)
            # Reuse Wire-A's biases when present; the
            # env-var gate above means the only way
            # ``cluster_bias_annotations`` is None here
            # is the Wire-A ValueError branch (invalid
            # agent_id), in which case grayscale would
            # hit the same error — skip rather than
            # double-log.
            _gs_biases = context.cluster_bias_annotations
            if _gs_biases:
                from maxim.prompts.grayscale_tools_annotation import (
                    build_grayscale_annotations,
                )

                _gs_annotations = build_grayscale_annotations(
                    _gs_biases,
                    _gs_registry,
                    top_n=5,
                )
                if _gs_annotations:
                    context.grayscale_tool_annotations = _gs_annotations
        except (AttributeError, ValueError) as e:
            # Narrowed per architecture-lens review:
            # AttributeError catches broken executor /
            # registry shape (out-of-tree subclass
            # without the new helpers); ValueError
            # mirrors Wire-A's discipline. Other
            # exceptions propagate — the producer is on
            # the LLM-submission hot path and a real
            # bug here is correctness-critical, not a
            # recoverable nuisance.
            logger.warning("Grayscale tools annotation skipped: %s", e)
            context.grayscale_tool_annotations = None
    return context


def gate_submission(
    *,
    context: Any,
    cli_input: Any,
    state: Any,
    ctrl: Any,
    sim: Any,
    processed_cli_inputs: Any,
    _audio_escalate_this_tick: bool,
    _planning_liveness_on: bool,
) -> SubmitGate:
    """Whether the tick is worth a submission, and what the request assembly reads (module docstring)."""
    # Check if there's something meaningful to react to
    # Only submit to LLM if we have:
    # 1. New CLI input with "maxim" keyword - not already processed
    # 2. New speech detected (transcription with "maxim" keyword)
    # 3. Direct address via maxim keyword in recent percepts
    # 4. Hard override commands
    # 5. Exploration mode with high novelty detection (periodic checks)
    #
    # SLEEP STATE: Skip LLM processing unless wake keyword detected
    is_sleeping = state.data.get("processing_state", "awake") == "sleep"
    has_meaningful_input = False
    new_cli_input = None
    _deferred_inputs: list[tuple[str, InputSource]] = []

    # If a fresh percept arrived THIS iteration (cli_input from
    # observation), it must be processed even if the same text was
    # seen before.  The context.cli_inputs dedup below catches
    # stale entries from the MemoryAgent deque, but a fresh percept
    # is a new turn — e.g., the orchestrator sending the same probe
    # twice is intentional and each must reach the LLM.
    if cli_input and not is_sleeping:
        new_cli_input = str(cli_input)
        has_meaningful_input = True
    # §1.16 B1: a salient audio percept escalated this tick — it
    # must reach the LLM even with no text input, or the folded
    # azimuth line is discarded at the `context = None` gate below.
    if _audio_escalate_this_tick and not is_sleeping:
        has_meaningful_input = True
    _scan: _ContextScan | None = None
    if context:
        _scan = _scan_context_inputs(
            context=context,
            state=state,
            ctrl=ctrl,
            processed_cli_inputs=processed_cli_inputs,
            _planning_liveness_on=_planning_liveness_on,
            new_cli_input=new_cli_input,
            has_meaningful_input=has_meaningful_input,
            _deferred_inputs=_deferred_inputs,
        )
        new_cli_input, has_meaningful_input = _scan.new_cli_input, _scan.has_meaningful_input
        _deferred_inputs = _scan.deferred_inputs

    # Skip LLM if nothing to react to
    if not has_meaningful_input:
        if sim.is_sim_mode and context and context.cli_inputs:
            _unprocessed = [c for c in context.cli_inputs if c not in processed_cli_inputs]
            if _unprocessed:
                sim.log(
                    "PIPELINE",
                    f"LLM skip: has_meaningful=False but {len(_unprocessed)} unprocessed cli_inputs (all already processed)",
                )
        context = None  # Skip this submission

    # Sleep state: Skip LLM unless wake keyword detected
    # This allows background processing while monitoring for activation
    if is_sleeping and context:
        from maxim.modes.definitions import is_wake_keyword

        has_wake_keyword = False
        if context.cli_inputs:
            for cli in context.cli_inputs:
                if cli and is_wake_keyword(cli):
                    has_wake_keyword = True
                    break
        if not has_wake_keyword and context.detected_speech:
            for speech in context.detected_speech:
                if speech and is_wake_keyword(speech):
                    has_wake_keyword = True
                    break
        if not has_wake_keyword:
            logger.debug("Sleep state: skipping LLM (no wake keyword)")
            _warn_slept_followup(_scan)
            context = None

    # Mark new CLI input as processed to prevent duplicate submissions
    # deque(maxlen=20) auto-evicts oldest on overflow — no manual check needed
    if new_cli_input:
        processed_cli_inputs.append(new_cli_input)
    return SubmitGate(
        context=context,
        new_cli_input=new_cli_input,
        is_sleeping=is_sleeping,
        deferred_inputs=_deferred_inputs,
        followup=_scan.followup if _scan is not None else None,
        new_cli_input_origin=_scan.new_cli_input_origin if _scan is not None else None,
        accompanying_followup=_scan.accompanying_followup if _scan is not None else None,
        followup_origin=_scan.followup_origin if _scan is not None else None,
    )


def _scan_context_inputs(
    *,
    context: Any,
    state: Any,
    ctrl: Any,
    processed_cli_inputs: Any,
    _planning_liveness_on: bool,
    new_cli_input: str | None,
    has_meaningful_input: bool,
    _deferred_inputs: list[tuple[str, InputSource]],
) -> _ContextScan:
    """The gate's ``if context:`` block (module docstring): it reads the context's inputs, speech, percept and the
    pending follow-up, and may rebind the four gate locals it takes and returns."""
    # Known commands that should NOT be sent to LLM
    # These are handled by Selfy's phrase response system
    SKIP_LLM_COMMANDS = frozenset(
        {
            # System commands
            "maxim shutdown",
            "shutdown maxim",
            "maxim stop",
            "stop maxim",
            "maxim pause",
            "pause maxim",
            "maxim resume",
            "resume maxim",
            # Sleep/wake (processing state)
            "maxim sleep",
            "sleep maxim",
            "maxim nap",
            "maxim rest",
            "maxim wake",
            "wake maxim",
            "maxim wake up",
            "wake up maxim",
            # Strategy switching
            "maxim observe",
            "observe maxim",
            "maxim watch",
            "maxim explore",
            "explore maxim",
            "maxim research",
            "research maxim",
            "maxim assist",
            "maxim help",
            "maxim reflect",
            "maxim reflection",
            "maxim learn",
            "maxim train",
            # Mode switching
            "maxim passive",
            "maxim active",
            "maxim singularity",
        }
    )

    # Check for NEW CLI input (not already processed)
    # CLI input always goes to LLM (maxim prefix presumed)
    # Voice input still requires "maxim" wake word
    input_source = state.data.get("pending_user_input_source", "CLI")
    waiting = waiting_input_texts(state)  # held in the deferred slot: submitted when taken, once (#1928)
    new_cli_input_origin: InputSource | None = None
    if context.cli_inputs:
        # Each input with the origin at its own position (#1943): never looked up by its text.
        paired = with_origins(context.cli_inputs, getattr(context, "cli_input_origins", None))
        for cli_input, position_origin in paired:
            if is_unread_input(cli_input, processed_cli_inputs, waiting=waiting):
                cli_lower = cli_input.lower().strip()
                # CLI source: always process (prefix presumed)
                # Voice source: require "maxim" or "reachy" wake word
                should_process = (input_source == "CLI") or ("maxim" in cli_lower) or ("reachy" in cli_lower)
                if should_process:
                    # Skip LLM for known commands (handled by Selfy)
                    if cli_lower in SKIP_LLM_COMMANDS:
                        logger.info("Skipping LLM for command: %s", cli_input)
                        processed_cli_inputs.append(cli_input)
                        continue
                    new_cli_input = cli_input
                    new_cli_input_origin = position_origin
                    has_meaningful_input = True
                    break
                else:
                    # Mark voice inputs without wake word as processed
                    processed_cli_inputs.append(cli_input)

    # Speech or a percept naming the agent, a hard override, or a requested change (#1185)
    if context_addresses_the_llm(context, state):
        has_meaningful_input = True

    # A pending tool follow-up rides the request TYPED (#835): never appended to ``cli_inputs``, which hold only what
    # arrived on an input channel, so no reader of the inputs (the exec percept, the fallback and sleep wake-word
    # scans, the prompt's input window) sees tool output as words a person said.
    followup: FollowupView | None = None
    accompanying: FollowupView | None = None
    followup_origin: InputSource | None = None
    pending = ctrl.pending_action_followup
    if pending:
        has_meaningful_input = True
        _deferred_inputs = _take_deferred_inputs(context, processed_cli_inputs, _planning_liveness_on, waiting=waiting)
        # A fold submits the follow-up as itself; its original query stays the request's triggering input. The held
        # inputs are already marked processed.
        new_cli_input = None if _deferred_inputs else new_cli_input
        view = followup_view(pending)
        # The request answers the follow-up when no new input came this tick; else the new input's request wins (R6)
        # and carries the result as a typed section (#1721, owner 2026-12-18), never dropped.
        followup, accompanying = (view, None) if new_cli_input is None else (None, view)
        followup_origin = as_input_source(pending.origin)  # its parent's composite origin (#1729), counted (#835)
        logger.info(
            "Injected action followup into the request: type=%s, tool=%s, result_len=%d, accompanying=%s",
            pending.followup_type,
            pending.tool,
            len(pending.result or ""),
            accompanying is not None,
        )
        ctrl.pending_action_followup = None
    return _ContextScan(
        new_cli_input=new_cli_input,
        has_meaningful_input=has_meaningful_input,
        deferred_inputs=_deferred_inputs,
        followup=followup,
        new_cli_input_origin=new_cli_input_origin if new_cli_input is not None else None,
        accompanying_followup=accompanying,
        followup_origin=followup_origin,
    )
