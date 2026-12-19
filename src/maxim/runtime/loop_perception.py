"""The agent loop's perception sections, §1.1-§1.16 (1.3.2 decomposition, slice 5).

``perceive`` is what one pass of ``agent_loop.run_agentic_loop`` does between ``state.update(observation)``
and §1.2 bio-enrichment, in the inline order: §1.1 ``imagine`` (novel entities from the percept text),
§1.15 ``auto_sense`` (passive exteroception + interoception) and §1.16 ``orient_to_audio`` (the
exteroceptive sound direction, the thalamic relay's first consumer). Each body is the inline section moved
verbatim. Before it, ``take_observation`` does §1's observe-and-merge (``sim.next_observation`` then
``state.update``) and returns ``observation`` to the call site: it is read by five later sections, and
``next_observation`` is what surfaces ``sim.current_percept``, which §1.16's gate reads.

The loop unpacks the returned ``PerceptionOutcome`` into the locals it always had, so its consumers are
unchanged: ``imagination_results`` -> §1.2's ``EnrichmentContext.resolved_entities``; ``auto_sense_text``
-> §6's ``context.auto_sense_context``; ``audio_escalate`` -> §6's B1 minimal context and
``has_meaningful_input``. §1.16 also writes ``state.data["_last_audio_orient_az"]`` (its change gate, read
only by itself on a later pass) and world-sets the body's ``azimuth`` sensor; it commands no motion.

**Arguments.** Explicit keywords, never the loop's ``LoopRun`` (rule (d) of the roadmap's import-direction
paragraph): exactly the names each section reads, each the loop's own local passed as-is and named as the
body has always named it, so the bodies are byte for byte the inline block's. That is why
``orient_to_audio`` takes ``_auto_sense_text`` with its underscore: §1.16 appends its line to §1.15's text.
The two initialisations the inline block made between §1.1 and §1.15 open the function that owns each
(``_auto_sense_text`` in ``auto_sense``, ``_audio_escalate_this_tick`` in ``orient_to_audio``). The sections
LOG on the ``maxim.runtime.agent_loop`` logger (``logger`` below is that same object), so their records keep
the agent loop's logger name.

**Known divergence, moved unchanged (#1202).** The percept-text extraction is written three times (§1.1
here, §1.15 here, §1.2 inline in the loop) and they disagree for an attribute-style observation: §1.15 reads
only ``transcript``, so an observation carrying ``cli_input`` and no ``transcript`` feeds imagination and
enrichment but is not auto-sensed. Unifying them changes LLM-primary prompt content; it is #1202's own PR.

**Patch seam.** ``agent_loop`` binds ``perceive`` by name at import (``from maxim.runtime.loop_perception import
perceive``), so a test that replaces the whole step patches ``agent_loop.perceive``; ``perceive`` reads
``imagine``, ``auto_sense`` and ``orient_to_audio`` from this module at call time, so a test that replaces one
section patches it here (``loop_perception.imagine``, ...). ``loop_perception.perceive`` itself is not a seam.

Characterization: ``tests/unit/test_loop_perception_characterization.py`` (written before the move, through
the public ``run_agentic_loop``, and kept green by it).
"""

from __future__ import annotations

import inspect
import logging
import threading
from dataclasses import dataclass
from typing import Any, NamedTuple

from maxim.utils.logging import log_swallowed_exception

# The SAME logger object as ``agent_loop.logger`` (logging returns one logger per name), so records keep
# the ``maxim.runtime.agent_loop`` name.
from maxim.utils.input_source import InputSource, as_input_source
from maxim.runtime.state import CLI_INPUT_TYPED_BY

logger = logging.getLogger("maxim.runtime.agent_loop")


@dataclass(frozen=True)
class PerceptionOutcome:
    """What one pass's perception (§1.1-§1.16) hands the rest of the pass.

    Runtime-ephemeral: built and consumed inside one pass of ``run_agentic_loop``, never persisted and never
    sent anywhere, so the CC3 forward-compat rule for frozen dataclasses does not apply.
    """

    imagination_results: list  # §1.1 -> §1.2's EnrichmentContext.resolved_entities
    auto_sense_text: str  # §1.15, plus §1.16's line -> §6's context.auto_sense_context
    audio_escalate: bool  # §1.16 (B1) -> §6's minimal context and has_meaningful_input


def take_observation(*, sim: Any, ctrl: Any) -> Any:
    """§1: this tick's observation, merged into ``state.data``.

    A user input in it is read once, by ``take_user_input`` at the top of §1.2, which publishes what a person said to
    memory and clears the state's copy (#1414: consumed once; it used to wait for §3's ``propose_intent``, which the
    loop skips while an LLM answer is pending). The environment, the Default Network and the state are the loop's
    own, read off ``ctrl`` (the setup built it from them, and the loop never rebinds them).
    """
    observation = sim.next_observation(ctrl.environment, ctrl.default_network)
    ctrl.state.update(observation)
    return observation


def perceive(
    *,
    step_num: int,
    observation: Any,
    state: Any,
    sim: Any,
    executor: Any,
    aut_mode: str,
    imagination_trigger: Any | None,
) -> PerceptionOutcome:
    """§1.1 -> §1.15 -> §1.16 of one pass of ``run_agentic_loop``, in the inline order."""
    _imagination_results = imagine(
        step_num=step_num, observation=observation, state=state, imagination_trigger=imagination_trigger
    )
    _auto_sense_text = auto_sense(step_num=step_num, observation=observation, executor=executor)
    _auto_sense_text, _audio_escalate_this_tick = orient_to_audio(
        step_num=step_num,
        sim=sim,
        aut_mode=aut_mode,
        executor=executor,
        state=state,
        _auto_sense_text=_auto_sense_text,
    )
    return PerceptionOutcome(
        imagination_results=_imagination_results,
        auto_sense_text=_auto_sense_text,
        audio_escalate=_audio_escalate_this_tick,
    )


class UserInput(NamedTuple):
    """One tick's input, read once (``take_user_input``): the fields the loop reads, and ``addressed``, the words
    that ADDRESS the agent ("" when none), which are memorized and always enriched."""

    transcript: Any
    hard_override: Any
    cli_input: Any
    is_agentic_voice_input: bool
    addressed: str
    own_capture_id: str = ""  # the record ``addressed`` became at arrival, "" if none: recall excludes it (#1573)
    source: InputSource = InputSource.UNKNOWN  # who it came from: the approver when it answers a prompt (#1185)
    answers: str = ""  # the prompt the loop's own reply answers (LOOP_REPLY_FOR_SLOT), "" for any other input (#1185)
    loop_reply: bool = False  # the loop's own reply (LOOP_REPLY_SLOT): the sim policy's answer or the loop's (#1845)
    local_cli: bool = False  # typed by a person at the local terminal (``take_user_input``): prefetch may run


# ``LOCAL_CLI_SLOT`` (defined in ``runtime/state.py``): the embodied runtime's local interactive CLI reader's own slot
# (``input_handlers._handle_cli_text``, its only writer), set with ``pending_cli_input``, which ``api.run`` also
# writes: a mailbox arrival is typed at the local terminal only when this slot's text is the text it carries. The reader writes the pair, and ``take_user_input`` pops
# it, under ``LOCAL_CLI_LOCK``, so the loop never takes one without the other. Never restored from disk
# (``state._forget_origins``) and never merged from an observation (``RuntimeState.update``). Speculative prefetch
# reads workspace files into the prompt, so only a person at this machine's keyboard triggers it.
LOCAL_CLI_LOCK = threading.Lock()


# The arrival entries a person typed at the local terminal, by IDENTITY (``id(entry)`` -> the entry, held strongly so
# an id is never reused while it is registered). Process-local and never persisted: the entries themselves stay plain
# data, so an entry restored from disk, merged from an observation or rebuilt by any copy is a NEW object and is never
# local (fail-closed). An entry is registered when it arrives (``take_user_input``) and unregistered when it is taken,
# so a typed line that waits in ``DEFERRED_INPUT_SLOT`` behind another input keeps its prefetch. Bounded: an entry that
# is never taken (a loop that stopped with input waiting) is evicted oldest first, and an evicted entry is not local.
_LOCAL_TYPED_ENTRIES: dict[int, dict[str, Any]] = {}
_LOCAL_TYPED_LOCK = threading.Lock()
_LOCAL_TYPED_CAP = 64


def _mark_local_typed(entry: dict[str, Any]) -> None:
    """Register ``entry`` (this tick's arrival) as typed by a person at the local terminal."""
    with _LOCAL_TYPED_LOCK:
        _LOCAL_TYPED_ENTRIES[id(entry)] = entry
        while len(_LOCAL_TYPED_ENTRIES) > _LOCAL_TYPED_CAP:
            _LOCAL_TYPED_ENTRIES.pop(next(iter(_LOCAL_TYPED_ENTRIES)))


def _take_local_typed(entry: dict[str, Any] | None) -> bool:
    """Whether ``entry`` (the turn being taken) is a registered local arrival, by identity; unregisters it."""
    if entry is None:
        return False
    with _LOCAL_TYPED_LOCK:
        held = _LOCAL_TYPED_ENTRIES.get(id(entry))
        if held is not entry:
            return False
        del _LOCAL_TYPED_ENTRIES[id(entry)]
    return True


def stored_input_origin(state: Any, text: Any) -> InputSource | None:
    """The origin ``LoopController.store_user_input`` recorded for ``text`` when ``text`` is the stored input
    (``pending_user_input``, compared stripped), else None. The one reading of "the stored origin of this text"
    (``loop_request._stored_origin`` and ``LoopController.run_prefetch``), so the copies cannot drift."""
    data = state.data
    if text and str(data.get("pending_user_input", "")).strip() == str(text).strip():
        return as_input_source(data.get("pending_user_input_origin"))
    return None


# Where the loop puts a reply it makes itself (an auto-approved confirmation, a sim-resolved one, a timeout retry):
# processed like typed input, never memorized as something a person said (owner decision 2026-10-25). Its writer
# also sets ``LOOP_REPLY_SOURCE_SLOT`` (an ``InputSource`` value; ``loop`` when absent): a sim policy's answer is the
# sim's, an auto-yes is the loop's own (#1185).
LOOP_REPLY_SLOT = "pending_loop_reply"
LOOP_REPLY_SOURCE_SLOT = "pending_loop_reply_source"
# The prompt the loop's reply answers ("confirmation" / "timeout_retry"), set with it by every writer and taken with it,
# so the reply is routed to its own prompt whoever made it, the sim's policy or the loop (#1185 delta 7).
LOOP_REPLY_FOR_SLOT = "pending_loop_reply_for"
# Where a tick's other inputs wait, oldest first, behind the one it takes (#1185): the loop's own reply answers a
# pending gating prompt first, and an observation, a typed line and a voice turn that arrive together are taken
# one per tick. Each entry keeps its words, ``source``, ``addressed`` and ``own_capture_id``: it was memorized on
# arrival, so it is processed later with its recall cue, never memorized again. (Read by its literal key: the
# mode-read lint, rule A4, refuses a non-constant key on ``state.data``.)
DEFERRED_INPUT_SLOT = "pending_deferred_input"


def is_tool_followup(text: Any) -> bool:
    """A tool's result fed back to the model (``agent_loop._format_followup``), never a person's words or an answer
    to a prompt: the one test for an ``[ACTION_FOLLOWUP`` line (#1185)."""
    return str(text or "").startswith("[ACTION_FOLLOWUP")


def take_user_input(
    observation: Any, state: Any, agent: Any, *, sim_mode: bool, clean_sim: bool = False, typed_cli: str = ""
) -> UserInput:
    """The tick's input, from every channel, read ONCE at the top of the pass (§1.2), and the words that address the
    agent published to memory as they arrive (Session R, owner decisions 2026-10-24/25).

    The channels: the observation's ``cli_input`` (a sim's narrator when ``sim_mode``, else a person), the
    interactive CLI / robot / API mailbox ``pending_cli_input`` (a person; read once, and discarded behind an
    observation as before), and the voice thread's ``pending_voice_input`` (only forwarded once the wake word opened
    an agentic session). Each slot read is popped. ``addressed`` is what a person said: the pending CLI and voice
    channels always, the observation's ``cli_input`` when its source addresses the agent (``_addresses``), never the
    loop's own reply or a tool's ``[ACTION_FOLLOWUP`` result. Every arrival is handed to ``agent.publish_arrival`` as
    it arrives (memory hears every utterance whatever the loop does next; §3 alone used to publish it, which in Talk
    never ran), with ``addressed=``: an observation text that does NOT address the agent (a sim's vision or scenario
    line, game chat) is published too, as observed content under its own source, never as typed input (#1928).

    **No observation text waits in ``state.data`` (#1928).** The tick's arrival entry owns the text, so the
    observation's ``cli_input`` / ``cli_input_field`` / ``cli_input_origin`` set is popped from ``state.data`` here,
    by identity, whenever the observation carried a truthy ``cli_input``: a later merge can no longer overwrite a
    waiting text before memory hears it, and §3 never sees a typed text in the agentic loop.

    One input is taken per tick (#1185): the loop's own reply first (``LOOP_REPLY_SLOT``, the answer to a pending
    prompt; a person's mailbox input then waits in its slot), else the oldest waiting entry in
    ``DEFERRED_INPUT_SLOT``, then this tick's arrivals in channel order. Every arrival not taken waits there (FIFO),
    a voice turn included, so a steady stream cannot overtake older words. One input is still dropped, unchanged:
    a person's ``pending_cli_input`` that arrives in the same tick as an observation's ``cli_input`` is discarded.

    **The voice-turn gate's binding (#1729), by slot, never by wording.** ``pending_voice_input`` is VOICE;
    ``pending_cli_input`` OPERATOR; the observation's ``cli_input`` is OPERATOR outside a sim (the cli-log tail is
    an operator channel, owner decision 4), and in a sim SIM only when the run is a clean sim (``clean_sim``:
    ``sim.clean_sim``, its source stamped clean and no hardware behind it), else UNKNOWN, and VOICE when
    the adapter merged it from a transcript (``cli_input_field == "transcript_chunk"``). The sim exemption is granted
    HERE and nowhere else. The binding lives in the arrival entry only (no state key: #1928).

    **Typed at the local terminal (``UserInput.local_cli``).** Two arrivals can be: the OPERATOR one whose words are
    the embodied reader's ``LOCAL_CLI_SLOT`` text (popped with ``pending_cli_input``), and the observation's
    ``cli_input`` when the sim adapter says a person typed exactly that line at the interactive chat's terminal
    (``typed_cli``: ``SimulationAdapter.typed_cli_text``, from ``conversational_source``'s in-process registry). Each
    is registered by identity as it arrives (``_mark_local_typed``) and is local when it is TAKEN, this tick or later
    from ``DEFERRED_INPUT_SLOT``. ``api.run``'s mailbox goal, voice, a sim's or an LLM's line, console talk, the
    loop's own reply and any entry restored or merged as data are never local.
    """
    transcript, hard_override, obs_cli = _observation_fields(observation)
    loop_reply = state.data.pop("pending_loop_reply", None)  # LOOP_REPLY_SLOT
    loop_source = state.data.pop("pending_loop_reply_source", None) or InputSource.LOOP.value  # LOOP_REPLY_SOURCE_SLOT
    loop_answers = str(state.data.pop("pending_loop_reply_for", None) or "")  # LOOP_REPLY_FOR_SLOT

    arrivals: list[dict[str, Any]] = []
    if obs_cli:
        obs_source = bind_observation_input(observation, obs_cli, sim_mode=sim_mode, clean_sim=clean_sim)
        state.data.pop("cli_input", None)  # the entry owns the text now: popped by identity, at arrival (#1928)
        state.data.pop("cli_input_field", None)
        state.data.pop("cli_input_origin", None)
        arrivals.append(_observation_entry(observation, obs_cli, obs_source))
        if _typed_observation(observation, obs_cli, typed_cli):
            _mark_local_typed(arrivals[-1])
    if not loop_reply:  # behind the loop's reply, a person's mailbox input waits in its own slot for the next tick
        with LOCAL_CLI_LOCK:  # the pair the local reader writes under the same lock, taken as one
            pending_cli = state.data.pop("pending_cli_input", None)  # read once, discarded behind an observation
            local_text = state.data.pop("pending_local_cli_input", None)  # LOCAL_CLI_SLOT, read with its mailbox
        if pending_cli and not obs_cli:
            arrivals.append(_entry(pending_cli, InputSource.OPERATOR, pending_cli))
        local_entry = _local_cli_entry(arrivals, local_text)
        if local_entry is not None:
            _mark_local_typed(local_entry)
    voice_input = state.data.pop("pending_voice_input", None)
    state.data.pop("pending_voice_transcript", None)
    if voice_input:  # never dropped behind another input (#1185): it waits its turn
        arrivals.append(_entry(voice_input, InputSource.VOICE, voice_input, voice=True))  # a voice turn (#1729)
    for entry in arrivals:
        _publish_arrival(entry, state, agent)

    waiting = list(state.data.pop("pending_deferred_input", None) or []) + arrivals  # DEFERRED_INPUT_SLOT, oldest first
    if loop_reply:
        taken: dict[str, Any] | None = _entry(loop_reply, InputSource(loop_source), "")
    else:
        taken = waiting.pop(0) if waiting else None
    if waiting:
        state.data["pending_deferred_input"] = waiting  # DEFERRED_INPUT_SLOT
    local_cli = _take_local_typed(taken)  # the loop's reply is a fresh entry, never registered: never local
    if taken is None:
        return UserInput(transcript, hard_override, None, False, "", "", InputSource.UNKNOWN)
    if taken["voice"]:
        logger.info("Using voice transcript as user input: %s", str(taken["text"])[:50])
    return UserInput(
        transcript,
        hard_override,
        taken["text"],
        taken["voice"],
        taken["addressed"],
        taken["own_capture_id"],
        InputSource(taken["source"]),
        loop_answers if loop_reply else "",
        bool(loop_reply),
        local_cli,
    )


def take_sim_user_input(observation: Any, state: Any, agent: Any, sim: Any) -> UserInput:
    """``take_user_input`` with the loop's simulation adapter's three readings: ``is_sim_mode``, ``clean_sim`` and
    ``typed_cli_text`` (the line a person typed at the interactive chat's terminal this tick, "" when none; an
    adapter without it reads "", fail-closed)."""
    return take_user_input(
        observation,
        state,
        agent,
        sim_mode=sim.is_sim_mode,
        clean_sim=sim.clean_sim,
        typed_cli=getattr(sim, "typed_cli_text", ""),
    )


def _local_cli_entry(arrivals: list[dict[str, Any]], local_text: Any) -> dict[str, Any] | None:
    """This tick's arrival the local CLI reader typed: the OPERATOR one whose words are ``LOCAL_CLI_SLOT``'s text,
    None when the slot is empty or names other words (``api.run`` overwrote the mailbox). When the cli-log tail
    delivers the same line as an observation in the same tick (the mailbox copy is then discarded), the observation's
    entry is that arrival; the tail alone, with no slot, never is."""
    wanted = str(local_text or "").strip()
    if not wanted:
        return None
    for entry in arrivals:
        if entry["source"] == InputSource.OPERATOR.value and str(entry["text"] or "").strip() == wanted:
            return entry
    return None


def _typed_observation(observation: Any, text: Any, typed_cli: Any) -> bool:
    """Whether the observation's ``cli_input`` is the line the sim adapter says a person typed at the interactive
    chat's terminal this tick (``typed_cli``): the adapter's ``cli_input`` field (never a transcript or content), the
    same words, and not shaped like a tool follow-up. Fail-closed: a ``typed_cli`` that is not a non-empty str (a mock
    adapter, an older one) is no typed line."""
    if not isinstance(typed_cli, str) or not typed_cli.strip() or is_tool_followup(text):
        return False
    field = observation.get("cli_input_field") if hasattr(observation, "get") else None
    return field == "cli_input" and str(text or "").strip() == typed_cli.strip()


def bind_observation_input(observation: Any, text: Any, *, sim_mode: bool, clean_sim: bool) -> InputSource:
    """Who an observation's ``cli_input`` came from (#1729, the binding table; module docstring of
    ``take_user_input``): text merged from a transcript (``cli_input_field == "transcript_chunk"``) is VOICE whether
    or not the run is a sim (checked first, review fold Wire 4); otherwise OPERATOR outside a sim, SIM in a clean sim
    and UNKNOWN in any other (the CLI ``--sim`` scenario, game chat). A missing ``cli_input_field`` reads as
    ``"content"`` (not a transcript).

    An observation text starting ``[ACTION_FOLLOWUP`` is UNKNOWN (#1943, O7): the agent's own tool result travels
    structurally (``ctrl.pending_action_followup``), never as observation text, so a line that only LOOKS like one
    came from outside and must not claim SELF.

    A person's text typed into a sim (#1944: the operator's lines in a running sim, console talk's chat) is OPERATOR,
    in a sim too: its percept was stamped OPERATOR at injection, and ``SimulationAdapter.next_observation`` carries
    that as ``cli_input_typed_by == "operator"`` (not ``cli_input_origin``, which names the bound origin in
    ``state.data``). Text stamped UNKNOWN at injection (piped operator text, a DM player's piped answer: owner decision
    2026-12-15, #1944 PR B3) is carried as ``"unknown"`` and binds UNKNOWN, never the clean sim's SIM. No other value
    is honoured."""
    if is_tool_followup(text):
        logger.debug("an observation text shaped like a tool follow-up binds UNKNOWN (#1943, O7)")
        return InputSource.UNKNOWN
    field = observation.get("cli_input_field") if hasattr(observation, "get") else None
    if field == "transcript_chunk":
        return InputSource.VOICE
    typed_by = observation.get(CLI_INPUT_TYPED_BY) if hasattr(observation, "get") else None
    if typed_by == InputSource.OPERATOR.value:
        return InputSource.OPERATOR
    if typed_by == InputSource.UNKNOWN.value:  # only tightens: never above what the stamp says (#1944 PR B3)
        return InputSource.UNKNOWN
    if not sim_mode:
        return InputSource.OPERATOR
    return InputSource.SIM if clean_sim is True else InputSource.UNKNOWN


def accepts_keyword(fn: Any, name: str) -> bool:
    """Whether callable ``fn`` accepts the keyword ``name`` (named, or through ``**kwargs``), cached on the function
    object (``fn.__func__`` for a bound method, so an instance-level override is judged by its own signature, not its
    type's). A signature ``inspect`` cannot read (``ValueError``/``TypeError``) does not accept it, said once in the
    log (#1729: an embedder agent's ``publish_arrival`` written before ``origin=`` existed)."""
    target = getattr(fn, "__func__", fn)
    cache = getattr(target, "__dict__", None)
    key = f"_maxim_accepts_{name}"
    if isinstance(cache, dict) and isinstance(cache.get(key), bool):
        return bool(cache[key])
    try:
        params = inspect.signature(fn).parameters
    except (ValueError, TypeError) as exc:
        logger.warning("Cannot read the signature of %r (%s): it is not passed %s=", fn, exc, name)
        accepted = False
    else:
        accepted = name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if isinstance(cache, dict):
        cache[key] = accepted
    return accepted


def record_command(memory: Any, text: str, origin: InputSource) -> None:
    """``memory.record_command(text)`` with the input's bound origin when the memory takes one (#1729): an embedder's
    memory written as ``record_command(command)`` keeps working, and what it renders then counts as UNKNOWN."""
    record = memory.record_command
    if accepts_keyword(record, "origin"):
        record(text, origin=origin)
    else:
        record(text)


def bind_agent_loop_input(observation: Any, state: Any) -> Any:
    """``run_agent_loop``'s observation ``cli_input``, bound (#1729): the public loop has no sim, so a typed
    ``cli_input`` with no field is OPERATOR (one shaped like a tool follow-up is UNKNOWN, #1943 O7), written to
    ``state.data["cli_input_origin"]`` after the merge and only when the text is truthy, for §3's ``propose_intent``
    to read. Without it every embedder
    on ``run_agent_loop`` would read UNKNOWN. Returns the ``cli_input`` (None when there is none). The ONLY writer of
    ``cli_input_origin``: the agentic loop keeps no waiting text (#1928)."""
    cli_input = _observation_fields(observation)[2]
    if cli_input:
        origin = bind_observation_input(observation, cli_input, sim_mode=False, clean_sim=False)
        state.data["cli_input_origin"] = origin.value
    return cli_input


def bound_origin(state: Any) -> InputSource:
    """The origin a binder stored for the waiting text (``state.data["cli_input_origin"]``), UNKNOWN when none (#1729:
    ``run_agent_loop`` records its input in memory with it, never an assumed OPERATOR)."""
    return as_input_source(state.data.get("cli_input_origin"))


def _observation_fields(observation: Any) -> tuple[Any, Any, Any]:
    """The observation's transcript, hard override and ``cli_input`` (a dict or a percept-like object)."""
    if hasattr(observation, "get"):
        transcript = observation.get("transcript") or observation.get("raw_transcript_text")
        return transcript, observation.get("hard_override"), observation.get("cli_input")
    if hasattr(observation, "transcript"):
        return (
            getattr(observation, "transcript", None),
            getattr(observation, "hard_override", None),
            getattr(observation, "cli_input", None),
        )
    return None, None, None


def _entry(
    text: Any, source: InputSource, addressed: Any, *, voice: bool = False, channel: str = "", published: Any = ""
) -> dict[str, Any]:
    """One input as it is taken or waits: its words, source, the words that address the agent, the words a
    non-addressed arrival publishes (``published``, #1928: never ``addressed``, so D5's always-enrich stays off for
    it), the channel its percept is stamped with, and the record it became (``own_capture_id``, set on publish).
    Plain data, so the waiting slot is JSON."""
    return {
        "text": text,
        "source": source.value,
        "addressed": addressed or "",
        "published": published or "",
        "channel": channel or ("voice" if voice else "cli"),
        "own_capture_id": "",
        "voice": voice,
    }


def _observation_entry(observation: Any, text: Any, source: InputSource) -> dict[str, Any]:
    """The observation's ``cli_input`` as an arrival entry (#1928): addressed text keeps today's ``"cli"`` channel; a
    non-addressed one publishes under the observation's own source, rewritten ``observed:<source>`` when it is spelled
    ``comms:`` (that prefix triggers an urgent proposal, ``ExecAgent._on_percept``)."""
    if _addresses(observation):
        return _entry(text, source, str(text))
    channel = str(observation.get("source") if hasattr(observation, "get") else getattr(observation, "source", ""))
    channel = channel or "observed"  # an empty source is not addressed, and never stamped "cli"
    if channel.startswith("comms:"):
        channel = f"observed:{channel}"
    return _entry(text, source, "", channel=channel, published=str(text))


def _publish_arrival(entry: dict[str, Any], state: Any, agent: Any) -> None:
    """Memorize an arrival's words once, as it arrives (Session R; #1928: non-addressed words too, as observed
    content), and keep the record they became. The observation's slot was already popped by ``take_user_input``."""
    addressed = str(entry["addressed"]).strip() if entry["addressed"] else ""
    if is_tool_followup(addressed):
        addressed = ""
    entry["addressed"] = addressed
    published = str(entry.get("published") or "").strip()
    text = addressed or ("" if is_tool_followup(published) else published)
    if not text:
        return
    # ``maxim.api`` runs duck-typed embedder agents too: one without ``publish_arrival`` (``agents/base.py``'s
    # explicit default does nothing) has no memory pipeline to tell. A capability probe, not a swallow.
    publish = getattr(agent, "publish_arrival", None)
    if not callable(publish):
        return
    kwargs: dict[str, Any] = {"source": entry.get("channel") or ("voice" if entry["voice"] else "cli")}
    # The arrival's bound origin (#1729, D-G): required on Maxim's own agents; an embedder agent written before
    # it existed is not passed one, and what it contributes then counts as UNKNOWN (fail-closed).
    if accepts_keyword(publish, "origin"):
        kwargs["origin"] = InputSource(entry["source"])
    # Whether the words address the agent (#1928). An override written before ``addressed=`` existed would build any
    # text as ``cli_input``, so it is called for addressed arrivals only, never handed world text (fail-closed).
    if accepts_keyword(publish, "addressed"):
        kwargs["addressed"] = bool(addressed)
    elif not addressed:
        return
    try:
        record = publish(state, text, **kwargs)
    except Exception as e:  # the arrival still enters ``arrivals`` and the deferred FIFO, unpublished (#1928)
        log_swallowed_exception(e, site="loop_perception.py:_publish_arrival")
        return
    entry["own_capture_id"] = record if isinstance(record, str) else ""


def waiting_input_texts(state: Any) -> frozenset[str]:
    """The addressing words of every input waiting in ``DEFERRED_INPUT_SLOT`` (stripped, as they were published and
    reach ``context.cli_inputs``), for ``loop_controller.is_unread_input``'s ``waiting=``: such an input is submitted
    once, when it is taken, never by a reader of memory's inputs before that (#1928). Entries with no addressing
    words are skipped. It matches by the stripped WORDS, so an identical text heard again is held too until the
    waiting entry is taken (dedup by text is pre-existing: ``processed_cli_inputs`` matches the same way)."""
    held = state.data.get("pending_deferred_input")  # DEFERRED_INPUT_SLOT
    if not isinstance(held, list):
        return frozenset()
    texts = (str(entry.get("addressed") or "").strip() for entry in held if isinstance(entry, dict))
    return frozenset(text for text in texts if text)


# Environment types already warned about a follow-up carrying a truthy ``cli_input`` (one WARNING per type, #1928).
_FOLLOWUP_INPUT_WARNED: set[str] = set()


def followup_without_input(followup: Any, environment: Any) -> Any:
    """``environment.step``'s follow-up as the agentic loop merges it (#1928): a tool's world result, never an input
    channel, so its ``cli_input`` / ``cli_input_field`` are stripped (a ``[ACTION_FOLLOWUP`` travels through
    ``ctrl.pending_action_followup``). A truthy dropped text is said once per environment type, never silently. A
    falsy follow-up merges as ``{}``; a non-dict one is returned as it is."""
    if not followup:
        return {}
    if not isinstance(followup, dict):
        return followup
    if followup.get("cli_input"):
        kind = type(environment).__qualname__
        if kind not in _FOLLOWUP_INPUT_WARNED:
            _FOLLOWUP_INPUT_WARNED.add(kind)
            logger.warning(
                "%s.step returned a cli_input in its follow-up; dropped (a follow-up is not an input channel, #1928)",
                kind,
            )
    return {k: v for k, v in followup.items() if k not in ("cli_input", "cli_input_field")}


def context_pool_percept(
    observation: Any, cli_input: Any, transcript: Any, is_agentic_voice_input: bool, *, origin: InputSource
) -> Any:
    """§1.5's percept-like object for the context pool, from the tick's observation (moved out of
    ``_run_agentic_loop_body`` for #1729, rule T), stamped with the bound origin of the input it wraps (``origin``,
    the taken input's ``UserInput.source``) when it wraps one, else UNKNOWN. None when the observation is neither a
    dict-like nor a ``Percept``."""
    from maxim.agents.bus import Percept

    percept = None
    if hasattr(observation, "get"):
        # Mark as having maxim keyword if:
        # 1. CLI input (always treated as for LLM - maxim prefix presumed), OR
        # 2. Voice input contains "maxim"/"reachy", OR
        # 3. This is agentic voice input (wake word was already said)
        if cli_input and not is_agentic_voice_input:
            # CLI input - always has keyword (presumed)
            has_keyword = True
        elif is_agentic_voice_input:
            # Voice with wake word already said
            has_keyword = True
        else:
            # Voice input - check for wake word
            has_keyword = bool(cli_input and ("maxim" in str(cli_input).lower() or "reachy" in str(cli_input).lower()))
        from maxim.agents.modality import SensoryModality, SensoryTag
        from maxim.agents.percept_factory import make_text_percept

        _obs_text = cli_input or transcript or ""
        percept = make_text_percept(
            str(_obs_text),
            source=observation.get("source", "observation"),
            sensory=SensoryTag(modality=SensoryModality.ABSTRACT, submodality="observation"),
            origin=origin if cli_input else InputSource.UNKNOWN,
        )
        percept.transcript_chunk = transcript
        percept.cli_input = cli_input
        percept.has_maxim_keyword = has_keyword
    elif isinstance(observation, Percept):
        percept = observation
    return percept


def context_addresses_the_llm(context: Any, state: Any) -> bool:
    """Whether the tick's context gives the LLM something to answer, beyond new CLI input and a follow-up (moved out
    of ``_run_agentic_loop_body``'s §6 meaningful-input checks, rule T for #1185).

    - Check for speech with maxim keyword: any ``detected_speech`` naming "maxim".
    - Check for maxim keyword in current percept (``has_maxim_keyword``).
    - Check for hard override commands (``hard_override``).
    - A change the person asked for at a confirmation or plan prompt (``state.data["pending_modification"]``,
      #1185): it was consumed as the answer, not sent as a turn, so it must trigger the submit that reads it.
    """
    for speech in context.detected_speech or ():
        if speech and "maxim" in speech.lower():
            return True
    percept = context.current_percept
    if percept and (percept.has_maxim_keyword or percept.hard_override):
        return True
    return bool(state.data.get("pending_modification"))


def percept_enrichment_context(state: Any, imagination_results: Any, user_input: UserInput) -> Any:
    """§1.2's ``EnrichmentContext``: the goal, the entity refs ImaginationTrigger resolved this tick, the turn's words
    and the record they became."""
    from maxim.integration.bio_enrichment import EnrichmentContext

    return EnrichmentContext(
        active_goal=state.data.get("active_goal") if hasattr(state, "data") else None,
        resolved_entities=tuple(r.ref for r in imagination_results if r.ref) if imagination_results else (),
        user_input=user_input.addressed,
        own_capture_id=user_input.own_capture_id,
    )


def percept_text(observation: Any) -> str:
    """The text a tick's observation carries: a transcript first, then the raw transcript, then CLI input; "" when none.
    The one reading (§1.1 imagination and §1.2 enrichment each kept a copy)."""
    if hasattr(observation, "get"):
        return str(
            observation.get("transcript")
            or observation.get("raw_transcript_text")
            or observation.get("cli_input")
            or ""
        )
    if hasattr(observation, "transcript"):
        return str(getattr(observation, "transcript", "") or getattr(observation, "cli_input", "") or "")
    return ""


# The percept sources that ADDRESS the agent: typed or spoken words (a sim's narrator and scenario text arrive as
# "cli", which is right there: the narrator plays the user). An observation without a source is the interactive
# CLI / API / robot channel, which also addresses it. World events (minecraft, proprioception, sound) do not.
ADDRESSED_SOURCES: frozenset[str] = frozenset({"cli", "voice", "speech", "transcript"})


def _addresses(observation: Any) -> bool:
    """Whether the observation's SOURCE addresses the agent (``ADDRESSED_SOURCES``, or no source at all): read from
    the source, never from which field carries the text (Session R, owner decision D5 2026-10-24). Being addressed
    is salient (innate prior): what a person says is always enriched for recall; deliberation keeps its gate."""
    source = observation.get("source") if hasattr(observation, "get") else getattr(observation, "source", None)
    return source is None or source in ADDRESSED_SOURCES


def imagine(*, step_num: int, observation: Any, state: Any, imagination_trigger: Any | None) -> list:
    """§1.1 IMAGINATION: extract novel entities from the percept text. Returns the trigger's results
    (``ImaginationResult``s, ``[]`` when it is absent, finds no text or raises)."""
    # Post-state.update hook: scan percept text for novel entity
    # phrases, check ComponentIndex for existing matches, and if truly
    # novel, dispatch to ImaginationDesigner for real-time SEM entity
    # generation. Gates: DN arousal + energy budget (checked inside trigger).
    _imagination_results: list = []  # ImaginationResult list for enrichment context
    if imagination_trigger is not None:
        try:
            text = percept_text(observation)
            if text:
                scene_id = state.data.get("current_scene_id") if hasattr(state, "data") else None
                scene_ctx = state.data.get("scene_context") if hasattr(state, "data") else None
                _imagination_results = imagination_trigger.process_percept(
                    text, scene_context=scene_ctx, scene_id=scene_id
                )
        except Exception:
            log_swallowed_exception(site="loop_perception.py:imagine:section", context={"step": step_num})
        else:
            # Outside the try (#863, owner 2026-11-27: fail loud): sim_log never raises (#868), so a fault here is
            # the caller's own and must not be reported as an imagination failure, or swallowed.
            if not text:
                from maxim.simulation.sim_logger import sim_log

                _obs_keys = list(observation.keys()) if hasattr(observation, "keys") else type(observation).__name__
                sim_log(
                    "SEM_TRACE",
                    f"Imagination skipped: no percept_text (obs keys: {_obs_keys})",
                    _force_debug=True,
                )
    return _imagination_results


def _checked_call(executor: Any, tool: Any) -> Any:
    """Run an auto-fire tool directly only when the executor's gates would dispatch it (V6, #1315 item 3:
    ``Executor.check``, the dispatch seam without dispatch); otherwise its typed refusal, which is not shown."""
    refusal = executor.check(tool)
    return refusal if refusal is not None else tool.execute()


def auto_sense(*, step_num: int, observation: Any, executor: Any) -> str:
    """§1.15 AUTO-SENSE: passive perception (exteroception + interoception). Returns the auto-sense text
    (``""`` when there is no new percept or nothing to report)."""
    _auto_sense_text = ""  # populated by section 1.15, set on context at submission

    # On each new percept (not empty ticks), auto-run sense_presence
    # (what's around me?) and sense on self-entity (how do I feel?).
    # Results are injected into StructuredContext so the LLM sees them
    # alongside the narrative — the agent passively perceives its
    # surroundings and body state without choosing to call tools.
    # Check if there's a new percept this tick (reuse observation parsing)
    _has_new_percept = False
    if hasattr(observation, "get"):
        _has_new_percept = bool(
            observation.get("transcript") or observation.get("raw_transcript_text") or observation.get("cli_input")
        )
    elif hasattr(observation, "transcript"):
        _has_new_percept = bool(getattr(observation, "transcript", ""))
    if _has_new_percept and executor is not None:
        try:
            _tool_reg = getattr(executor, "_registry", None) or getattr(executor, "registry", None)
            if _tool_reg is not None:
                _auto_sense_parts = []

                # Exteroception: dispatch every auto_fire tool with no
                # arguments. Pre-W1 this hardcoded ``sense_presence``;
                # the declarative ``auto_fire=True`` metadata on
                # ``SensePresenceTool`` (and any future auto-discovery
                # tool) drives this loop now. The
                # ``get_auto_fire_tools()`` helper preserves the
                # bypass invariant: results are injected into the
                # next prompt as passive perception, never logged to
                # ``actions.jsonl``. See
                # [docs/plans/deferred/sense_tool_registry.md] § "Phase 2".
                _presence_tool = None  # canonical sense_presence instance, for entity_map handoff
                _auto_fire_tools = []
                try:
                    _auto_fire_tools = _tool_reg.get_auto_fire_tools()
                except AttributeError:
                    # Older registries without the helper — fall back
                    # to the legacy by-name lookup so out-of-tree
                    # ToolRegistry subclasses keep working.
                    try:
                        _auto_fire_tools = [_tool_reg.get("sense_presence")]
                    except KeyError:
                        _auto_fire_tools = []
                for _af_tool in _auto_fire_tools:
                    if _af_tool is None:
                        continue
                    try:
                        # V6: a direct call outside dispatch runs only what dispatch would (#1315 item 3)
                        _af_result = _checked_call(executor, _af_tool)
                        if _af_result.success and _af_result.output:
                            _auto_sense_parts.append(str(_af_result.output))
                    except Exception:
                        log_swallowed_exception(
                            site="loop_perception.py:auto_sense:auto_fire",
                            context={"step": step_num, "tool": _af_tool.name},
                        )
                    # Capture an entity-map source so the
                    # interoception block below can reuse the same
                    # entity tree the auto-fire scan saw. Pre-fold,
                    # this keyed on the literal name "sense_presence"
                    # — re-introducing the implicit-by-name coupling
                    # Phase 2 set out to retire. Capturing by
                    # attribute presence (any auto-fire tool that
                    # exposes ``_entity_map``) keeps the loop name-
                    # agnostic: a future auto-discovery tool that
                    # carries an entity map participates without
                    # needing a hardcoded branch here.
                    if _presence_tool is None and hasattr(_af_tool, "_entity_map"):
                        _presence_tool = _af_tool

                # Interoception: sense self-entity (health, stamina,
                # hunger). This is NOT auto_fire today — it's a
                # special dispatch path that needs to be called
                # once per self-entity with the entity name. The
                # underlying ``sense`` tool stays LLM-callable
                # (``kind="core-universal"``, ``auto_fire=False``)
                # so the agent can also invoke it explicitly.
                # Deferring the metadata-fication of this loop to
                # 1.1+ (multi-arg auto_fire is out of MVP scope).
                _sense = None
                try:
                    _sense = _tool_reg.get("sense")
                except KeyError:
                    pass
                if _sense is not None and _presence_tool is not None and executor.check(_sense) is not None:
                    logger.debug("auto-sense interoception skipped: the executor's gates refuse %r", _sense.name)
                elif _sense is not None and _presence_tool is not None:
                    try:
                        _emap = getattr(_presence_tool, "_entity_map", None)
                        if _emap is not None:
                            _self_ents = _emap.list_self_entities()
                            for _se in _self_ents:
                                _sense_result = _sense.execute(entity_name=_se.name)
                                if _sense_result.success and _sense_result.output:
                                    _auto_sense_parts.append(f"Body state ({_se.name}): {_sense_result.output}")
                    except Exception:
                        log_swallowed_exception(
                            site="loop_perception.py:auto_sense:self_sense", context={"step": step_num}
                        )
                elif _sense is not None and _presence_tool is None and _auto_fire_tools:
                    # Observable signal that interoception was
                    # skipped despite ``sense`` being registered.
                    # Avoids the silent-no-op that the architecture
                    # review flagged if a future auto-fire tool
                    # roster doesn't expose an entity_map.
                    logger.debug(
                        "auto-sense interoception skipped: no auto-fire tool exposes _entity_map "
                        "(sense tool present but cannot be dispatched per-entity)",
                    )

                if _auto_sense_parts:
                    _auto_sense_text = "\n".join(_auto_sense_parts)
        except Exception:
            log_swallowed_exception(site="loop_perception.py:auto_sense:section", context={"step": step_num})
        else:
            # Outside the try (#863, owner 2026-11-27: fail loud): a fault building the trace is the caller's own.
            if _auto_sense_text:
                from maxim.simulation.sim_logger import sim_log

                _n_entities = _auto_sense_text.count("[SCENE]") + _auto_sense_text.count("[YOU]")
                sim_log("PERCEPTION", f"auto-sense: {_n_entities} entities, body state updated")
    return _auto_sense_text


def orient_to_audio(
    *, step_num: int, sim: Any, aut_mode: str, executor: Any, state: Any, _auto_sense_text: str
) -> tuple[str, bool]:
    """§1.16 AUDIO ORIENTATION: exteroceptive sound direction (thalamic relay). Returns the auto-sense text
    with this pass's orientation line appended (if any), and whether the sound escalates (B1)."""
    _audio_escalate_this_tick = False  # §1.16: a salient audio percept forces a submission (B1)

    # First consumer of the modality-preserving side-channel
    # (``sim.current_percept``): when this tick's percept is an audio/DoA
    # percept, fold a passive azimuth observation into the auto-sense
    # channel. A SALIENT audio percept ESCALATES to a submission — the
    # thalamic gate: a sub-threshold sound is perceived-but-ignored, an
    # above-threshold one reaches the LLM. Escalation sets
    # ``_audio_escalate_this_tick`` so the has_meaningful_input gate in the
    # loop's §6 (agent_loop.py) does NOT discard the audio-only tick (B1 fix — without this the line
    # was folded, logged, and thrown away before the model ever saw it).
    # GATE (re-gated in Stage 3 of live_audio_orient_wiring.md): the real
    # condition was always "a modality-preserving percept is present this
    # tick" — the old ``sim.is_sim_mode`` check was its proxy, and kept the
    # live path dark. Both adapters now carry ``current_percept``
    # (SimulationAdapter from its percept_source; NullSimulationAdapter
    # from a producer's ``carry_percept`` — the Stage-2 DoA feed), so the
    # gate reads the side-channel directly. Production ticks with no
    # carried percept cost one property read (None → skip, N1 preserved).
    # substrate-primary stays excluded: the drive/EC path reads the sensor
    # directly and §1.16 would double-write (S1).
    if getattr(sim, "current_percept", None) is not None and aut_mode != "substrate-primary":
        _reflex_turn: tuple[Any, float] | None = None  # (raw azimuth, oriented): the reflex tier's trace, if it fired
        _orient_line: str | None = None  # the deliberative tier's delivered line, if any
        try:
            from maxim.embodiment.audio_localization import (
                audio_attention_profile,
                format_audio_orientation,
                is_audio_escalation,
                is_orienting_reflex,
                reflex_oriented_azimuth,
                resolve_orienting_profile,
                should_emit_orientation,
                world_set_azimuth,
            )

            _ap = getattr(sim, "current_percept", None)
            _az = None
            if _ap is not None:
                _ameta = getattr(_ap, "metadata", None) or {}
                _az = _ameta.get("azimuth")
            if _az is not None:
                _sal = getattr(_ap, "salience", 0.0)
                _nov = getattr(_ap, "novelty", 0.0)
                _emb = getattr(executor, "embodiment", None)
                # Per-entity reactivity + orient limits (data-driven; default
                # profile when the body declares no `orienting:` config).
                _oprofile = resolve_orienting_profile(_emb)
                # World-set the body's azimuth sensor on ANY audio percept
                # (before the tier gate) so `listen` can read the current
                # sound direction — the agent can attend even to a
                # sub-threshold sound it chose to notice. Capability-gated +
                # fail-soft: bodies without an `azimuth` sensor are
                # unaffected. Sim mirror of live DoA → azimuth (Track 2 L2).
                # Skipped when a LIVE measurement stream owns the sensor
                # (#508 review fold): on live, the DoA feed already wrote a
                # fresher value than this percept echo, and the anonymous
                # write would be refused by world_set_axis's ownership
                # guard anyway — skipping here keeps routine live audio
                # from opening every session with the refusal WARNING.
                if _emb is not None and "azimuth" not in (getattr(_emb, "live_world_set_sensors", None) or ()):
                    world_set_azimuth(_emb, _az)

                _trace = audio_attention_profile(_sal, _nov)
                # Reflex tier is SIM-ONLY (pre-merge review fold): its
                # world_set models a turn the body then "has made" — on
                # the live path no motor was dispatched, so the modeled
                # oriented azimuth would be a fabricated measurement (the
                # head-frame lesson's failure class). Live reflex-speed
                # orienting is Stage 5's DN behavior, with real motion.
                _reflex = sim.is_sim_mode and _emb is not None and is_orienting_reflex(_sal, _nov, _oprofile)
                _escalates = is_audio_escalation(_sal, _oprofile)

                if _reflex:
                    # REFLEX tier: loud AND sudden → AUTOMATIC orient toward
                    # the sound (superior-colliculus startle), bypassing LLM
                    # deliberation. Model the turn by moving the azimuth
                    # toward center, clamped to the body's physical reach
                    # (max_orient_azimuth). The agent becomes aware AFTER — a
                    # delivered post-reflex notice.
                    _oriented = reflex_oriented_azimuth(_az, _oprofile)
                    world_set_azimuth(_emb, _oriented)
                    state.data["_last_audio_orient_az"] = _oriented
                    _reflex_line = (
                        f"A loud, sudden sound made you orient toward it (it was at azimuth {float(_az):+.2f})."
                    )
                    _auto_sense_text = f"{_auto_sense_text}\n{_reflex_line}" if _auto_sense_text else _reflex_line
                    _audio_escalate_this_tick = True
                    _trace["reflex"] = True
                    _trace["escalated"] = True
                    _reflex_turn = (_az, _oriented)  # traced after the try (#863)
                elif should_emit_orientation(state.data.get("_last_audio_orient_az"), _az):
                    # DELIBERATIVE tier: the agent CHOOSES to attend. Change-
                    # gate skips an unchanged direction (prompt noise — the
                    # first live run re-announced the same direction ~every 2s).
                    _audio_line = format_audio_orientation(_ap)
                    if _audio_line:
                        _auto_sense_text = f"{_auto_sense_text}\n{_audio_line}" if _auto_sense_text else _audio_line
                        # Advance the change-gate on DELIVERY — the line
                        # was folded into auto_sense, so an unchanged
                        # direction must not re-announce next tick. Store
                        # the CLAMPED value (N2) so an out-of-range
                        # reading can't spoof the delta gate. (Pre-fold
                        # this advance was nested under _escalates, so
                        # sub-threshold percepts — the DEFAULT 0.5/0.3
                        # weights, i.e. every live DoA percept — re-folded
                        # the identical direction every fresh reading:
                        # exactly the prompt noise this gate exists to
                        # prevent.)
                        state.data["_last_audio_orient_az"] = max(-1.0, min(1.0, float(_az)))
                        if _escalates:
                            _audio_escalate_this_tick = True
                        _trace["reflex"] = False
                        _trace["escalated"] = _escalates
                        _orient_line = _audio_line  # traced after the try (#863)
        except Exception:
            log_swallowed_exception(site="loop_perception.py:orient_to_audio:section", context={"step": step_num})
        else:
            # Outside the try (#863, owner 2026-11-27: fail loud): sim_log never raises (#868), so a fault here is
            # the caller's own (float(_az) included) and must not be reported as an orientation failure, or swallowed.
            from maxim.simulation.sim_logger import sim_log

            if _reflex_turn is not None:
                _was, _now = _reflex_turn
                sim_log(
                    "REACTION",
                    f"orienting reflex: turned toward a loud, sudden sound (was {float(_was):+.2f}, now {_now:+.2f})",
                    data=_trace,
                )
            elif _orient_line is not None:
                sim_log("PERCEPTION", f"audio-orient: {_orient_line}", data=_trace)
    return _auto_sense_text, _audio_escalate_this_tick
