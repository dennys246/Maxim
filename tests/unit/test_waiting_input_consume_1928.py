"""#1928: no observation text waits in a slot a later tick can overwrite.

Spec: ``docs/plans/waiting_input_consume_1928_approach.md`` (v5). Every observation text is published when it arrives
(``loop_perception.take_user_input``), a non-addressed one as observed content under its own source, never as
``cli_input``; the observation's ``cli_input`` set leaves ``state.data`` at arrival, by identity; the agentic loop's
follow-up merges strip a ``cli_input``; ``ReachyEnv.step`` leaves the cli-log tail for the next ``observe()``; and a
text waiting in ``DEFERRED_INPUT_SLOT`` is submitted once, when it is taken (``loop_controller.is_unread_input``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.utils.input_source import InputSource

pytestmark = pytest.mark.timeout(60)


@pytest.fixture(autouse=True)
def _fresh_followup_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts with no environment type already warned about a follow-up ``cli_input``."""
    from maxim.runtime import loop_perception

    monkeypatch.setattr(loop_perception, "_FOLLOWUP_INPUT_WARNED", set())


class _Hub:
    """A MemoryHub stand-in: records what the substrate path was handed (``MemoryAgent._on_percept``)."""

    def __init__(self) -> None:
        self.percepts: list[Any] = []

    def on_percept_received(self, percept: Any) -> None:
        self.percepts.append(percept)


def _stack(*, salience_threshold: float = 0.2) -> SimpleNamespace:
    """A real bus with a real PerceptionAgent and a real MemoryAgent (a hub stand-in for the substrate path), and
    every Percept the bus carried."""
    from maxim.agents.bus import AgentBus, Percept
    from maxim.agents.memory_agent import MemoryAgent
    from maxim.agents.perception_agent import PerceptionAgent

    bus = AgentBus()
    hub = _Hub()
    memory = MemoryAgent(bus, memory_hub=hub, salience_threshold=salience_threshold)
    seen: list[Any] = []
    bus.subscribe(Percept, seen.append)
    return SimpleNamespace(bus=bus, perception=PerceptionAgent(bus), memory=memory, hub=hub, seen=seen)


def _tick(observation: dict[str, Any], state: Any, agent: Any, *, sim_mode: bool = True, clean_sim: bool = True) -> Any:
    """One tick's §1 merge and §1.2 read, as the agentic loop does them."""
    from maxim.runtime.loop_perception import take_user_input

    state.update(observation)
    return take_user_input(observation, state, agent, sim_mode=sim_mode, clean_sim=clean_sim)


def _words(percept: Any) -> str:
    return str(percept.cli_input or percept.content or "")


# ── the composed defect ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "second",
    [{"cli_input": None}, {"source": "vision", "cli_input": "a tree"}],
    ids=["a-none-cli-input", "a-truthy-vision-line"],
)
def test_a_world_line_reaches_memory_although_section_3_was_skipped(second: dict[str, Any]) -> None:
    """The issue's composition: a sim's non-addressed line arrives, the tick's input is stored (so §3 is skipped),
    and a second tick merges another ``cli_input`` key. Memory must have heard the first line, under its own source
    and its bound origin, and never as typed input."""
    from maxim.runtime.state import RuntimeState

    s = _stack()
    state = RuntimeState()
    _tick({"source": "minecraft", "cli_input": "zombie spotted"}, state, s.perception)  # §3 skipped: store_user_input
    _tick(second, state, s.perception)
    s.perception.propose_intent(state, None)  # §3 runs on the second tick
    heard = [p for p in s.memory._recent_percepts if _words(p) == "zombie spotted"]
    assert len(heard) == 1, [(p.source, _words(p)) for p in s.memory._recent_percepts]
    assert heard[0].source == "minecraft" and heard[0].origin is InputSource.SIM
    assert heard[0].cli_input is None and "zombie spotted" not in s.memory.recent_cli_inputs()


def test_the_real_loop_publishes_a_world_line_while_an_answer_is_pending(monkeypatch, tmp_path) -> None:
    """The same composition through the REAL ``run_agentic_loop``: the first pass takes and stores the world line (an
    LLM answer is then pending, so §3 is skipped), the second pass merges ``cli_input: None``."""
    from maxim.agents.bus import AgentBus, Percept
    from maxim.agents.perception_agent import PerceptionAgent
    from tests.unit.test_voice_turn_gate_1729 import _run

    bus = AgentBus()
    seen: list[Any] = []
    bus.subscribe(Percept, seen.append)
    _run(
        monkeypatch,
        tmp_path,
        steps=2,
        observations={0: {"source": "minecraft", "cli_input": "zombie spotted"}, 1: {"cli_input": None}},
        agent=PerceptionAgent(bus),
    )
    heard = [p for p in seen if _words(p) == "zombie spotted"]
    assert len(heard) == 1 and heard[0].source == "minecraft", [(p.source, _words(p)) for p in seen]


# ── a non-addressed arrival is observed content, never typed input ──────────


def _urgent_calls(percepts: list[Any]) -> list[bool]:
    from maxim.agents.exec_agent import ExecAgent

    calls: list[bool] = []
    fake = SimpleNamespace(_trigger_proposal=lambda urgent=False: calls.append(urgent))
    for percept in percepts:
        ExecAgent._on_percept(fake, percept)  # type: ignore[arg-type]
    return calls


def test_a_non_addressed_arrival_fires_no_urgent_proposal_and_an_addressed_one_does() -> None:
    from maxim.runtime.state import RuntimeState

    s = _stack()
    _tick({"source": "minecraft", "cli_input": "maxim a creeper"}, RuntimeState(), s.perception)
    assert _urgent_calls(s.seen) == []
    s.seen.clear()
    _tick({"source": "cli", "cli_input": "look around"}, RuntimeState(), s.perception)
    assert _urgent_calls(s.seen) == [True]


@pytest.mark.parametrize(("source", "channel"), [("comms:sms", "observed:comms:sms"), ("", "observed")])
def test_a_comms_spelled_world_source_is_rewritten_and_never_urgent(source: str, channel: str) -> None:
    """A world source spelled ``comms:`` would trigger an urgent proposal, and an empty one would fall back to
    ``"cli"``: both are stamped ``observed``."""
    from maxim.runtime.state import RuntimeState

    s = _stack()
    _tick({"source": source, "cli_input": "hello"}, RuntimeState(), s.perception)
    assert [p.source for p in s.seen] == [channel]
    assert _urgent_calls(s.seen) == []


def test_a_world_line_saying_sleep_is_no_command_but_memory_encodes_it() -> None:
    from maxim.runtime.state import RuntimeState

    s = _stack()
    _tick({"source": "minecraft", "cli_input": "time to sleep"}, RuntimeState(), s.perception)
    (percept,) = s.seen
    assert percept.has_maxim_keyword is False and percept.hard_override is None
    assert percept.content == "time to sleep" and percept.cli_input is None
    assert s.memory.recent_cli_inputs() == []
    assert [p.content for p in s.hub.percepts] == ["time to sleep"]  # the substrate path heard it


def test_world_lines_never_evict_an_addressed_line_from_memorys_inputs() -> None:
    """A non-addressed text is published at arrival as content, so the publish never adds it to memory's typed
    inputs (``_cli_inputs``). Once TAKEN it is the tick's input as before (``store_user_input`` ->
    ``record_command``), unchanged by #1928; this composition takes none of them (no loop runs)."""
    from maxim.runtime.state import RuntimeState

    s = _stack()
    state = RuntimeState()
    state.data["pending_cli_input"] = "write the notes"
    _tick({}, state, s.perception)
    for n in range(20):
        _tick({"source": "minecraft", "cli_input": f"chat line {n}"}, state, s.perception)
    assert s.memory.recent_cli_inputs() == ["write the notes"]


def test_a_stale_transcript_in_the_state_is_never_encoded_for_a_world_line() -> None:
    from maxim.runtime.state import RuntimeState

    s = _stack()
    state = RuntimeState()
    state.data["latest_transcript_record"] = {"text": "maxim stop", "chunk_index": 7}
    _tick({"source": "minecraft", "cli_input": "a pig walks by"}, state, s.perception)
    (percept,) = s.seen
    assert s.perception._last_chunk_index is None  # §3's real voice percept keeps its wake word
    assert percept.has_maxim_keyword is False and percept.transcript_chunk is None
    assert percept.content == "a pig walks by" and percept.raw_transcript_text is None


def test_a_salient_world_line_forms_an_episode_of_its_words_that_is_not_user_input() -> None:
    from maxim.memory.types import CompressedMemory
    from maxim.runtime.state import RuntimeState

    s = _stack(salience_threshold=-1.0)  # every percept is salient enough to form
    _tick({"source": "minecraft", "cli_input": "the bridge collapsed"}, RuntimeState(), s.perception)
    (entry,) = s.memory._forming_pool.values()
    episode = entry.record
    assert episode.input_text == "the bridge collapsed"
    assert episode.perception.cli_input is None and episode.perception.transcript is None
    assert CompressedMemory.from_episodic(episode).had_user_input is False


def test_only_an_arrival_percept_is_marked_observed_and_the_mark_never_crosses_a_wire() -> None:
    from maxim.agents.bus import Percept
    from maxim.runtime.state import RuntimeState

    s = _stack()
    _tick({"source": "minecraft", "cli_input": "a world line"}, RuntimeState(), s.perception)
    _tick({"source": "cli", "cli_input": "typed words"}, RuntimeState(), s.perception)
    assert [(p.source, p.observed_arrival) for p in s.seen] == [("minecraft", True), ("cli", False)]
    assert s.seen[0].sensory.submodality == "observed"
    assert Percept.from_wire_dict({**s.seen[0].to_wire_dict(), "observed_arrival": True}).observed_arrival is False
    assert Percept.from_dict({**s.seen[0].to_dict(), "observed_arrival": True}).observed_arrival is False


def _other_content_percepts() -> list[Any]:
    from maxim.agents.percept_factory import make_audio_percept, make_intero_percept, make_text_percept

    return [
        make_text_percept(
            "call me back", source="comms:sms", channel="sms", salience=0.9, origin=InputSource.UNKNOWN
        ),  # gateway-style
        make_intero_percept("hunger rising", salience=0.9),
        make_audio_percept(0.4, salience=0.9),  # telemetry
    ]


@pytest.mark.parametrize("index", [0, 1, 2], ids=["comms", "intero", "audio"])
def test_other_content_percepts_form_episodes_without_observed_text(index: int) -> None:
    """Only an arrival percept's words become what the episode heard; a comms message, an interoceptive reading and
    a sound direction form episodes as before (no ``observations["text"]``, no input text, no copy key)."""
    s = _stack(salience_threshold=-1.0)
    s.bus.publish(_other_content_percepts()[index])
    (entry,) = s.memory._forming_pool.values()
    episode = entry.record
    assert "text" not in episode.perception.observations
    assert episode.input_text == "" and episode.copy_key() is None


# ── the dispatcher: identity pop, guard, old overrides ───────────────────────


class _Recorder:
    def __init__(self, returns: str | None = None) -> None:
        self.calls: list[tuple[str, str, Any, bool]] = []
        self.returns = returns

    def publish_arrival(self, state: Any, text: str, *, source: str, origin: Any, addressed: bool) -> Any:
        self.calls.append((text, source, origin, addressed))
        return self.returns


def test_the_observation_set_leaves_the_state_at_arrival_for_every_source() -> None:
    from maxim.runtime.state import RuntimeState

    for source in ("cli", "minecraft"):
        state = RuntimeState()
        _tick({"source": source, "cli_input": "words", "cli_input_field": "content"}, state, _Recorder())
        for key in ("cli_input", "cli_input_field", "cli_input_origin"):
            assert key not in state.data, (source, key)


def test_the_same_words_on_two_channels_are_both_published_and_nothing_is_popped_by_content() -> None:
    from maxim.runtime.state import RuntimeState

    agent = _Recorder()
    state = RuntimeState()
    state.data["pending_voice_input"] = "hello"
    _tick({"source": "minecraft", "cli_input": "hello"}, state, agent)
    state.data["pending_cli_input"] = "hello"
    _tick({}, state, agent)
    assert [(t, s, a) for t, s, _o, a in agent.calls] == [
        ("hello", "minecraft", False),
        ("hello", "voice", True),
        ("hello", "cli", True),
    ]


def test_an_override_without_addressed_is_never_handed_a_world_line() -> None:
    from maxim.runtime.state import RuntimeState

    class _Old:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def publish_arrival(self, state: Any, text: str, *, source: str, origin: Any) -> None:
            self.calls.append((text, source))

    agent = _Old()
    _tick({"source": "minecraft", "cli_input": "a world line"}, RuntimeState(), agent)
    assert agent.calls == []
    _tick({"source": "cli", "cli_input": "typed words"}, RuntimeState(), agent)
    assert agent.calls == [("typed words", "cli")]


def test_a_non_addressed_arrival_keeps_the_record_it_became() -> None:
    from maxim.runtime.state import RuntimeState

    user = _tick({"source": "minecraft", "cli_input": "a world line"}, RuntimeState(), _Recorder(returns="rec-1"))
    assert user.own_capture_id == "rec-1" and user.addressed == ""


def test_a_publish_that_raises_loses_no_input(caplog: pytest.LogCaptureFixture) -> None:
    from maxim.runtime.state import RuntimeState

    class _Raises:
        def publish_arrival(self, state: Any, text: str, *, source: str, origin: Any, addressed: bool) -> None:
            raise RuntimeError("poison")

    state = RuntimeState()
    state.data["pending_voice_input"] = "maxim then this"
    user = _tick({"source": "cli", "cli_input": "first this"}, state, _Raises())
    assert user.cli_input == "first this"
    assert [e["text"] for e in state.data["pending_deferred_input"]] == ["maxim then this"]
    assert "pending_voice_input" not in state.data and "cli_input" not in state.data


def test_a_restored_state_holding_a_cli_input_publishes_nothing(tmp_path: Path) -> None:
    from maxim.runtime.state import RuntimeState

    saved = RuntimeState()
    saved.data.update({"cli_input": "old words", "cli_input_field": "content"})
    saved.save_json(str(tmp_path / "state.json"))
    state = RuntimeState.load_json(str(tmp_path / "state.json"))
    assert "cli_input" not in state.data and "cli_input_field" not in state.data
    s = _stack()
    _tick({}, state, s.perception)
    s.perception.propose_intent(state, None)
    assert [_words(p) for p in s.seen if _words(p)] == []


# ── follow-up merges ─────────────────────────────────────────────────────────


def test_a_follow_up_cli_input_is_stripped_with_one_warning_per_environment_type(caplog) -> None:
    from maxim.runtime import loop_perception
    from maxim.runtime.state import RuntimeState

    class _EmbedderEnv:
        pass

    state = RuntimeState()
    with caplog.at_level(logging.WARNING, logger="maxim.runtime.agent_loop"):
        for text in ("first", "second"):
            merged = loop_perception.followup_without_input(
                {"cli_input": text, "cli_input_field": "content", "x": 1}, _EmbedderEnv()
            )
            state.update(merged)
    assert "cli_input" not in state.data and "cli_input_field" not in state.data and state.data["x"] == 1
    warnings = [r for r in caplog.records if "cli_input" in r.getMessage() and "follow-up" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]


def test_a_falsy_follow_up_cli_input_is_stripped_silently(caplog) -> None:
    from maxim.runtime import loop_perception

    class _Quiet:
        pass

    with caplog.at_level(logging.WARNING, logger="maxim.runtime.agent_loop"):
        assert loop_perception.followup_without_input({"cli_input": None, "y": 2}, _Quiet()) == {"y": 2}
        assert loop_perception.followup_without_input(None, _Quiet()) == {}
    assert not [r for r in caplog.records if "follow-up" in r.getMessage()]


def test_the_agentic_follow_up_sites_merge_through_the_strip() -> None:
    """Both agentic-loop follow-up merges (``_run_agentic_loop_body`` and ``tool_dispatch.execute_and_learn``) pass
    ``environment.step``'s result through ``followup_without_input``; ``run_agent_loop``'s does not (unchanged)."""
    import inspect

    from maxim.runtime import agent_loop, tool_dispatch

    assert "followup_without_input(environment.step(result), environment)" in inspect.getsource(
        agent_loop._run_agentic_loop_body
    )
    assert "followup_without_input(environment.step(result), environment)" in inspect.getsource(
        tool_dispatch.execute_and_learn
    )
    assert "followup_without_input" not in inspect.getsource(agent_loop.run_agent_loop)


def test_reachy_env_step_leaves_the_cli_tail_for_the_next_observe(tmp_path: Path) -> None:
    from maxim.environment.reachy_env import ReachyEnv

    (tmp_path / "data" / "cli").mkdir(parents=True)
    (tmp_path / "data" / "cli" / "log.jsonl").write_text('{"input": "typed during the tool"}\n', encoding="utf-8")
    env = ReachyEnv(repo_root=tmp_path)
    followup = env.step(None)
    assert "cli_input" not in followup
    assert env.observe()["cli_input"] == "typed during the tool"
    assert env.observe()["cli_input"] is None  # read once


# ── the deferred slot: submitted once, when taken ────────────────────────────


def test_none_of_the_three_readers_submits_a_text_waiting_in_the_deferred_slot() -> None:
    from maxim.runtime.loop_controller import _unread_inputs, is_unread_input
    from maxim.runtime.loop_perception import waiting_input_texts
    from maxim.runtime.loop_submit import _take_deferred_inputs
    from maxim.runtime.state import RuntimeState

    s = _stack()
    state = RuntimeState()
    state.data["pending_voice_input"] = "maxim then this"
    _tick({"source": "cli", "cli_input": "first this"}, state, s.perception, sim_mode=False)
    heard = s.memory.recent_cli_inputs()
    assert heard == ["first this", "maxim then this"]
    processed = ["first this"]
    waiting = waiting_input_texts(state)
    assert waiting == frozenset({"maxim then this"})
    assert [c for c in heard if is_unread_input(c, processed, waiting=waiting)] == []
    assert _unread_inputs(s.memory, processed, waiting=waiting) == []
    context = SimpleNamespace(cli_inputs=list(heard))
    assert _take_deferred_inputs(context, processed, True, waiting=waiting) == []
    # Taken on the next tick, it is the tick's own input (submitted then, once) and waits no more
    user = _tick({}, state, s.perception, sim_mode=False)
    assert user.cli_input == "maxim then this" and waiting_input_texts(state) == frozenset()


def test_waiting_input_texts_skips_entries_with_no_addressing_words() -> None:
    from maxim.runtime.loop_perception import waiting_input_texts

    state = SimpleNamespace(
        data={"pending_deferred_input": [{"addressed": ""}, {"addressed": "  hi  "}, "junk", {"text": "x"}]}
    )
    assert waiting_input_texts(state) == frozenset({"hi"})
    assert waiting_input_texts(SimpleNamespace(data={})) == frozenset()


def test_is_unread_input_requires_waiting() -> None:
    from maxim.runtime.loop_controller import is_unread_input

    with pytest.raises(TypeError):
        is_unread_input("x", [])  # type: ignore[call-arg]


def test_the_scan_skips_a_waiting_text_until_it_is_taken() -> None:
    """``loop_submit._scan_context_inputs``: a line memory heard that waits in the deferred slot is not this tick's
    new input (it is submitted when taken, as the tick's ``cli_input``)."""
    from maxim.runtime.loop_submit import _scan_context_inputs
    from maxim.runtime.state import RuntimeState

    state = RuntimeState()
    state.data["pending_deferred_input"] = [{"text": "maxim then this", "addressed": "maxim then this"}]
    context = SimpleNamespace(cli_inputs=["first this", "maxim then this"], detected_speech=[], current_percept=None)
    ctrl = SimpleNamespace(pending_action_followup=None)
    scan = _scan_context_inputs(
        context=context,
        state=state,
        ctrl=ctrl,
        processed_cli_inputs=["first this"],
        _planning_liveness_on=False,
        new_cli_input=None,
        has_meaningful_input=False,
        _deferred_inputs=[],
    )
    assert scan.new_cli_input is None


def test_the_scan_reads_a_line_shaped_like_a_tool_follow_up_as_every_reader_does() -> None:
    """The scan moved onto the shared ``is_unread_input`` (#1928), so it reads a line as every reader does. A line
    shaped like a tool follow-up is an ordinary new input there (#835, owner 2026-12-18: the follow-up travels only
    through ``ctrl.pending_action_followup``, typed, so no reader skips a line by its wording)."""
    from maxim.runtime.loop_submit import _scan_context_inputs
    from maxim.runtime.state import RuntimeState

    context = SimpleNamespace(
        cli_inputs=["[ACTION_FOLLOWUP type=process tool=x]: out"], detected_speech=[], current_percept=None
    )
    scan = _scan_context_inputs(
        context=context,
        state=RuntimeState(),
        ctrl=SimpleNamespace(pending_action_followup=None),
        processed_cli_inputs=[],
        _planning_liveness_on=False,
        new_cli_input=None,
        has_meaningful_input=False,
        _deferred_inputs=[],
    )
    assert scan.new_cli_input == "[ACTION_FOLLOWUP type=process tool=x]: out" and scan.has_meaningful_input is True
    assert scan.followup is None and scan.accompanying_followup is None  # a line never becomes a follow-up
