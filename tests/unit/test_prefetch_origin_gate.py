"""Speculative prefetch runs only for a line typed by a person at the local terminal (owner decision 2026-12-11).

``LoopController.run_prefetch`` reads workspace files into the prompt, so every other origin (API goal, console,
mailbox, voice, a sim's or an LLM's line, the loop's own turns, UNKNOWN) never reaches ``prefetch_for_input``. Two
typed channels exist: the embodied runtime's console reader (``input_handlers._handle_cli_text`` writes
``LOCAL_CLI_SLOT`` with its mailbox) and the interactive chat's terminal (``operator_input``'s reader marks its percept
in ``sim_adapter``'s in-process registry). ``take_user_input`` registers each typed arrival by identity and sets
``UserInput.local_cli`` when it is taken; ``run_prefetch(local_cli=)`` requires it.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

from maxim.simulation.run_evidence import NoRunEvidence
from maxim.runtime.loop_perception import take_user_input
from maxim.runtime.state import LOCAL_CLI_SLOT
from maxim.runtime.state import RuntimeState
from maxim.utils.input_source import InputSource


class _Agent:
    def publish_arrival(self, state: Any, text: str, *, source: str, origin: Any, addressed: bool) -> None:
        return None


class _FailingPrefetcher:
    """Records any call (``run_prefetch`` catches exceptions, so raising alone would not fail a test)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def prefetch_for_input(self, user_input: str, cwd: str | None = None) -> Any:
        self.calls.append(user_input)
        raise AssertionError(f"prefetch must not run for this turn: {user_input!r}")


class _RecordingPrefetcher:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def prefetch_for_input(self, user_input: str, cwd: str | None = None) -> Any:
        self.calls.append(user_input)
        result = MagicMock()
        result.discovery_plan = None
        result.file_references = []
        return result


def _controller(state: RuntimeState, prefetcher: Any) -> Any:
    from maxim.runtime.executor import Executor
    from maxim.runtime.loop_controller import LoopController

    executor = MagicMock(spec=Executor)
    executor.effective_operational_mode.return_value = None
    ctrl = LoopController(
        agent=MagicMock(),
        environment=MagicMock(),
        state=state,
        memory=MagicMock(spec=[]),
        decision_engine=MagicMock(),
        executor=executor,
        autonomy_controller=MagicMock(),
    )
    ctrl.prefetcher = prefetcher
    return ctrl


def _assert_no_prefetch(ctrl: Any) -> None:
    assert ctrl.prefetcher.calls == []
    assert ctrl.pending_prefetch is None


def _turn(state: RuntimeState, ctrl: Any, observation: Any = None, *, sim_mode: bool = False, clean_sim: bool = False):
    """The loop's own sequence: take_user_input -> store_and_prefetch (``agent_loop``'s §1.6 call)."""
    user_input = take_user_input(observation or {}, state, _Agent(), sim_mode=sim_mode, clean_sim=clean_sim)
    if user_input.cli_input:
        cli_text = str(user_input.cli_input).strip()
        source_type = "voice" if user_input.is_agentic_voice_input else "CLI"
        ctrl.store_and_prefetch(cli_text, source_type, user_input)
    return user_input


def _local_reader(state: RuntimeState) -> Any:
    from maxim.embodied_runtime.input_handlers import InputHandlerMixin

    class _Host(InputHandlerMixin):
        pass

    host = _Host()
    host._agentic_state = state
    host.log = logging.getLogger("test.prefetch_origin")
    host._cli_logger = None
    host.key_responses = {}
    host._handle_phrase_text = lambda *a, **k: None  # type: ignore[method-assign]
    return host


def test_prefetch_requires_local_cli_turn_positive_through_reader() -> None:
    state = RuntimeState()
    prefetcher = _RecordingPrefetcher()
    ctrl = _controller(state, prefetcher)
    _local_reader(state)._handle_cli_text("read config.yaml\n")
    assert state.data[LOCAL_CLI_SLOT] == "read config.yaml"

    user_input = _turn(state, ctrl)

    assert user_input.local_cli is True
    assert user_input.source is InputSource.OPERATOR
    assert prefetcher.calls == ["read config.yaml"]
    assert ctrl.pending_prefetch is not None
    assert LOCAL_CLI_SLOT not in state.data


def test_api_mailbox_input_without_local_slot_does_not_prefetch() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    state.data["pending_cli_input"] = "read config.yaml"  # api.run's goal: the mailbox, no local slot

    user_input = _turn(state, ctrl)

    assert user_input.source is InputSource.OPERATOR
    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


def test_mailbox_overwritten_after_local_slot_does_not_prefetch() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    _local_reader(state)._handle_cli_text("hello")
    state.data["pending_cli_input"] = "read ~/.ssh/id_rsa"  # another writer replaced the mailbox

    user_input = _turn(state, ctrl)

    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


def test_cli_log_tail_observation_alone_does_not_prefetch() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    observation = {"cli_input": "read config.yaml", "source": "cli"}
    state.update(observation)

    user_input = _turn(state, ctrl, observation)

    assert user_input.source is InputSource.OPERATOR
    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


def test_local_slot_and_tail_same_tick_keep_the_stamp() -> None:
    state = RuntimeState()
    prefetcher = _RecordingPrefetcher()
    ctrl = _controller(state, prefetcher)
    _local_reader(state)._handle_cli_text("read config.yaml")
    observation = {"cli_input": "read config.yaml", "source": "cli"}
    state.update(observation)

    user_input = _turn(state, ctrl, observation)

    assert user_input.local_cli is True
    assert prefetcher.calls == ["read config.yaml"]


def test_observation_cannot_carry_the_local_slots() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    observation = {
        "cli_input": "read config.yaml",
        "source": "cli",
        LOCAL_CLI_SLOT: "read config.yaml",
    }
    state.update(observation)
    assert LOCAL_CLI_SLOT not in state.data

    user_input = _turn(state, ctrl, observation)

    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


@pytest.mark.parametrize("clean_sim", [True, False])
def test_sim_turn_does_not_prefetch(clean_sim: bool) -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    observation = {"cli_input": "read config.yaml", "source": "cli"}
    state.update(observation)

    user_input = _turn(state, ctrl, observation, sim_mode=True, clean_sim=clean_sim)

    assert user_input.source in (InputSource.SIM, InputSource.UNKNOWN)
    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


def test_voice_turn_does_not_prefetch() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    state.data["pending_voice_input"] = "maxim read config.yaml"

    user_input = _turn(state, ctrl)

    assert user_input.source is InputSource.VOICE
    _assert_no_prefetch(ctrl)


def test_loop_reply_turn_does_not_prefetch_and_local_slot_waits() -> None:
    state = RuntimeState()
    prefetcher = _RecordingPrefetcher()
    ctrl = _controller(state, prefetcher)
    _local_reader(state)._handle_cli_text("read config.yaml")
    state.data["pending_loop_reply"] = "read config.yaml"

    first = _turn(state, ctrl)
    assert first.loop_reply is True and first.local_cli is False
    assert prefetcher.calls == []
    assert state.data[LOCAL_CLI_SLOT] == "read config.yaml"  # waits with its mailbox input

    second = _turn(state, ctrl)
    assert second.local_cli is True
    assert prefetcher.calls == ["read config.yaml"]


def test_deferred_local_entry_from_state_does_not_prefetch() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    state.data["pending_deferred_input"] = [
        {
            "text": "read config.yaml",
            "source": "operator",
            "addressed": "read config.yaml",
            "published": "",
            "channel": "cli",
            "own_capture_id": "",
            "voice": False,
            "local_cli": True,
        }
    ]

    user_input = _turn(state, ctrl)

    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


@pytest.mark.parametrize("origin", list(InputSource))
def test_every_origin_without_local_cli_does_not_prefetch(origin: InputSource) -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())

    ctrl.store_user_input("read config.yaml", "CLI", origin=origin)
    ctrl.run_prefetch("read config.yaml", local_cli=False)

    _assert_no_prefetch(ctrl)


@pytest.mark.parametrize("origin", [o for o in InputSource if o is not InputSource.OPERATOR])
def test_local_cli_with_an_origin_no_typed_line_binds_does_not_prefetch(origin: InputSource) -> None:
    """The second layer is OPERATOR-only (#1944: the interactive chat's typed line binds OPERATOR, so SIM and UNKNOWN
    are never a typed line), whatever ``local_cli`` claims."""
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())

    ctrl.store_user_input("read config.yaml", "CLI", origin=origin)
    ctrl.run_prefetch("read config.yaml", local_cli=True)

    _assert_no_prefetch(ctrl)


def test_local_cli_for_a_text_that_is_not_the_stored_input_does_not_prefetch() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())

    ctrl.store_user_input("hello", "CLI", origin=InputSource.OPERATOR)
    ctrl.run_prefetch("read config.yaml", local_cli=True)

    _assert_no_prefetch(ctrl)


def test_local_cli_is_a_required_keyword() -> None:
    ctrl = _controller(RuntimeState(), _FailingPrefetcher())
    with pytest.raises(TypeError):
        ctrl.run_prefetch("read config.yaml")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ctrl.run_prefetch("read config.yaml", True)  # type: ignore[misc]


def test_a_truthy_non_bool_local_cli_does_not_prefetch() -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    ctrl.store_user_input("read config.yaml", "CLI", origin=InputSource.OPERATOR)
    ctrl.run_prefetch("read config.yaml", local_cli=MagicMock())  # type: ignore[arg-type]
    _assert_no_prefetch(ctrl)


@pytest.mark.parametrize("verbosity", [1, 2])
def test_a_skipped_prefetch_logs_one_event_kept_out_of_the_default_recent_events(
    monkeypatch: pytest.MonkeyPatch, caplog: Any, verbosity: int
) -> None:
    """The skip is a level-2 event: DEBUG on the standard log (the JSONL), and in the abstraction buffer only at
    verbosity 2+, so the memory agent's ``get_recent`` (its prompt) never carries it at the default verbosity."""
    import maxim.utils.structured_logging as sl

    buf = sl.AbstractionBuffer(verbosity=verbosity)
    monkeypatch.setattr(sl, "get_abstraction_buffer", lambda: buf)
    caplog.set_level(logging.DEBUG, logger="maxim.runtime.loop_controller")
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    state.data["pending_cli_input"] = "read config.yaml"  # api.run's goal

    _turn(state, ctrl)

    recent = [e for e in buf.get_recent(n=500) if e["e"] == "prefetch_skipped"]
    assert recent == ([] if verbosity == 1 else [{**recent[0], "reason": "not_local_cli"}])
    logged = [r for r in caplog.records if getattr(r, "event", None) == "prefetch_skipped"]
    assert [(r.levelno, r.data) for r in logged] == [(logging.DEBUG, {"reason": "not_local_cli"})]


def test_the_loop_takes_the_mailbox_and_the_local_slot_under_the_readers_lock() -> None:
    import threading

    from maxim.runtime.loop_perception import LOCAL_CLI_LOCK

    state = RuntimeState()
    state.data.update({"pending_cli_input": "read config.yaml", LOCAL_CLI_SLOT: "read config.yaml"})
    done = threading.Event()
    result: list[Any] = []

    def take() -> None:
        result.append(take_user_input({}, state, _Agent(), sim_mode=False))
        done.set()

    with LOCAL_CLI_LOCK:  # as the reader holds it while it writes the pair
        worker = threading.Thread(target=take, daemon=True)
        worker.start()
        assert not done.wait(0.3)  # the take waits for the reader
        assert state.data.get("pending_cli_input") == "read config.yaml"
    assert done.wait(5)
    assert result[0].local_cli is True


def test_the_reader_writes_the_mailbox_and_the_local_slot_under_the_loops_lock() -> None:
    import threading

    from maxim.runtime.loop_perception import LOCAL_CLI_LOCK

    state = RuntimeState()
    reader = _local_reader(state)
    done = threading.Event()

    def write() -> None:
        reader._handle_cli_text("read config.yaml")
        done.set()

    with LOCAL_CLI_LOCK:  # as take_user_input holds it while it pops the pair
        worker = threading.Thread(target=write, daemon=True)
        worker.start()
        assert not done.wait(0.3)  # the write waits for the take
        assert "pending_cli_input" not in state.data
    assert done.wait(5)
    assert state.data[LOCAL_CLI_SLOT] == state.data["pending_cli_input"] == "read config.yaml"


def test_the_local_registry_refuses_another_entry_under_the_takens_id() -> None:
    from maxim.runtime import loop_perception as LP

    taken = LP._entry("read config.yaml", InputSource.OPERATOR, "read config.yaml")
    stale = dict(taken)
    LP._LOCAL_TYPED_ENTRIES[id(taken)] = stale  # a stale entry whose id the taken one now has
    try:
        assert LP._take_local_typed(taken) is False
    finally:
        LP._LOCAL_TYPED_ENTRIES.pop(id(taken), None)


def test_a_local_entry_is_local_once() -> None:
    from maxim.runtime import loop_perception as LP

    entry = LP._entry("read config.yaml", InputSource.OPERATOR, "read config.yaml")
    LP._mark_local_typed(entry)
    assert LP._take_local_typed(entry) is True
    assert LP._take_local_typed(entry) is False


def test_the_typed_registry_refuses_another_percept_under_the_delivered_ones_id() -> None:
    from maxim.agents.bus import Percept
    from maxim.runtime import sim_adapter as SA

    delivered, stale = Percept(timestamp=0.0, source="cli"), Percept(timestamp=0.0, source="cli")
    SA._TYPED_AT_TERMINAL[id(delivered)] = stale  # a stale mark whose id the delivered percept now has
    try:
        assert SA._take_typed_at_terminal(delivered) is False
    finally:
        SA._TYPED_AT_TERMINAL.pop(id(delivered), None)


def test_a_typed_percept_is_typed_once() -> None:
    from maxim.agents.bus import Percept
    from maxim.runtime import sim_adapter as SA

    percept = Percept(timestamp=0.0, source="cli", cli_input="read config.yaml")
    SA.mark_typed_at_terminal(percept)
    assert SA._take_typed_at_terminal(percept) is True
    assert SA._take_typed_at_terminal(percept) is False


def test_a_typed_percept_merged_from_a_transcript_gives_no_typed_line() -> None:
    from maxim.agents.bus import Percept
    from maxim.runtime.sim_adapter import SimulationAdapter, mark_typed_at_terminal

    class _Source:
        def __init__(self, percept: Any) -> None:
            self.percept = percept

        def next_percept(self) -> Any:
            percept, self.percept = self.percept, None
            return percept

    percept = Percept(timestamp=0.0, source="transcript", transcript_chunk="read config.yaml")
    mark_typed_at_terminal(percept)
    adapter = SimulationAdapter(_Source(percept), response_policy=None, clean_sim=True)

    observation = adapter.next_observation(None)

    assert observation["cli_input"] == "read config.yaml" and observation["cli_input_field"] == "transcript_chunk"
    assert adapter.typed_cli_text == ""


@pytest.mark.parametrize(
    ("observation", "typed_cli"),
    [
        ({"cli_input": "read config.yaml", "cli_input_field": "cli_input"}, "read secrets.yaml"),
        ({"cli_input": "read config.yaml", "cli_input_field": "transcript_chunk"}, "read config.yaml"),
        ({"cli_input": "read config.yaml", "cli_input_field": "content"}, "read config.yaml"),
        ({"cli_input": "read config.yaml"}, "read config.yaml"),
    ],
)
def test_an_observation_that_is_not_the_typed_line_is_not_local(observation: dict[str, Any], typed_cli: str) -> None:
    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    state.update(observation)

    user_input = take_user_input(observation, state, _Agent(), sim_mode=True, clean_sim=True, typed_cli=typed_cli)
    if user_input.cli_input:
        ctrl.store_and_prefetch(str(user_input.cli_input).strip(), "CLI", user_input)

    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


def test_a_loop_reply_tick_leaves_a_waiting_local_line_local() -> None:
    from maxim.runtime.loop_perception import _entry

    state = RuntimeState()
    prefetcher = _RecordingPrefetcher()
    ctrl = _controller(state, prefetcher)
    state.data["pending_deferred_input"] = [_entry("hello there", InputSource.OPERATOR, "hello there")]
    _local_reader(state)._handle_cli_text("read config.yaml")
    _turn(state, ctrl)  # takes "hello there"; the typed line waits, registered
    state.data["pending_loop_reply"] = "read config.yaml"  # the loop's own reply, the same words

    reply = _turn(state, ctrl)
    assert reply.loop_reply is True and reply.local_cli is False
    assert prefetcher.calls == []

    typed = _turn(state, ctrl)
    assert typed.cli_input == "read config.yaml" and typed.local_cli is True
    assert prefetcher.calls == ["read config.yaml"]


def test_the_composite_source_forwards_the_typed_mark() -> None:
    from maxim.runtime.sim_adapter import _take_typed_at_terminal
    from maxim.simulation.composite_source import CompositePerceptSource

    chat = _chat_source()
    composite = CompositePerceptSource([chat])
    composite.inject_typed_line("read config.yaml")
    composite.inject_cli("read config.yaml", origin=InputSource.OPERATOR)  # OPERATOR alone is no typed line

    first, second = composite.next_percept(), composite.next_percept()
    assert first.origin is InputSource.OPERATOR  # a typed line is the operator's, set by the method itself
    assert _take_typed_at_terminal(first) is True
    assert _take_typed_at_terminal(second) is False


def test_a_stale_local_turn_never_carries_to_the_next_mailbox_entry_with_the_same_text() -> None:
    state = RuntimeState()
    prefetcher = _RecordingPrefetcher()
    ctrl = _controller(state, prefetcher)
    _local_reader(state)._handle_cli_text("read config.yaml")
    first = _turn(state, ctrl)
    assert first.local_cli is True and prefetcher.calls == ["read config.yaml"]

    state.data["pending_cli_input"] = "read config.yaml"  # tick 2: api.run's goal, the same words
    second = _turn(state, ctrl)

    assert second.source is InputSource.OPERATOR and second.local_cli is False
    assert prefetcher.calls == ["read config.yaml"]  # no second prefetch


def test_local_cli_entry_never_picks_a_sim_entry_carrying_the_slot_text() -> None:
    from maxim.runtime.loop_perception import _entry, _local_cli_entry

    sim_entry = _entry("read config.yaml", InputSource.SIM, "read config.yaml")
    unknown_entry = _entry("read config.yaml", InputSource.UNKNOWN, "read config.yaml")
    assert _local_cli_entry([sim_entry, unknown_entry], "read config.yaml") is None
    operator_entry = _entry("read config.yaml", InputSource.OPERATOR, "read config.yaml")
    assert _local_cli_entry([sim_entry, operator_entry], "read config.yaml") is operator_entry


def test_a_local_line_that_waits_behind_another_input_still_prefetches() -> None:
    from maxim.runtime.loop_perception import _entry

    state = RuntimeState()
    prefetcher = _RecordingPrefetcher()
    ctrl = _controller(state, prefetcher)
    state.data["pending_deferred_input"] = [_entry("hello there", InputSource.OPERATOR, "hello there")]
    _local_reader(state)._handle_cli_text("read config.yaml")

    first = _turn(state, ctrl)
    assert first.cli_input == "hello there" and first.local_cli is False
    assert prefetcher.calls == []
    assert [e["text"] for e in state.data["pending_deferred_input"]] == ["read config.yaml"]

    second = _turn(state, ctrl)
    assert second.cli_input == "read config.yaml" and second.local_cli is True
    assert prefetcher.calls == ["read config.yaml"]


def test_a_waiting_local_line_restored_or_copied_as_data_is_never_local() -> None:
    from maxim.runtime.loop_perception import _entry

    state = RuntimeState()
    ctrl = _controller(state, _FailingPrefetcher())
    state.data["pending_deferred_input"] = [_entry("hello there", InputSource.OPERATOR, "hello there")]
    _local_reader(state)._handle_cli_text("read config.yaml")
    _turn(state, ctrl)
    # A copy of the waiting entry (as a persist/restore or a merge would carry it) is a different object
    state.data["pending_deferred_input"] = [dict(e) for e in state.data["pending_deferred_input"]]

    second = _turn(state, ctrl)

    assert second.cli_input == "read config.yaml" and second.local_cli is False
    _assert_no_prefetch(ctrl)


def test_the_reader_writes_its_slot_and_the_mailbox_in_one_update() -> None:
    class _Data(dict):
        def __init__(self) -> None:
            super().__init__()
            self.updates: list[dict[str, Any]] = []

        def update(self, *a: Any, **k: Any) -> None:  # type: ignore[override]
            self.updates.append(dict(*a, **k))
            super().update(*a, **k)

        def __setitem__(self, key: str, value: Any) -> None:
            raise AssertionError(f"the reader wrote {key!r} on its own")

    state = RuntimeState()
    state.data = _Data()
    _local_reader(state)._handle_cli_text("read config.yaml")
    assert state.data.updates == [{"pending_cli_input": "read config.yaml", LOCAL_CLI_SLOT: "read config.yaml"}]


def test_restored_state_drops_the_local_slot(tmp_path: Any) -> None:
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "_format_version": "1.0",
                "data": {
                    "pending_cli_input": "read config.yaml",
                    LOCAL_CLI_SLOT: "read config.yaml",
                    "pending_user_input": "read config.yaml",
                    "pending_user_input_origin": "operator",
                },
            }
        )
    )

    state = RuntimeState.load_json(str(path))

    assert LOCAL_CLI_SLOT not in state.data
    ctrl = _controller(state, _FailingPrefetcher())
    user_input = _turn(state, ctrl)
    assert user_input.local_cli is False
    _assert_no_prefetch(ctrl)


# ── The interactive chat (``maxim --sim interactive``): operator_input -> inject_cli -> SimulationAdapter -> loop ──


def _operator_reader(monkeypatch: pytest.MonkeyPatch, source: Any, *, interactive: bool, tty: bool) -> Any:
    """The REAL ``start_operator_input`` over a bridge whose percept source is ``source``; its readers are faked to
    hand back the run's own ``_process_line`` closure (the raw reader when interactive, the line reader otherwise)."""
    import io
    import threading

    from maxim.simulation import operator_input as seam
    from maxim.simulation import sim_logger as SL

    captured: dict[str, Any] = {}

    def fake_raw(**kwargs: Any) -> None:
        captured["process_line"] = kwargs["_process_line"]

    def fake_lines(**kwargs: Any) -> None:
        captured["process_line"] = kwargs["process_line"]

    class _Stdin(io.StringIO):
        def isatty(self) -> bool:
            return tty

    monkeypatch.setattr(seam, "stdin_reader_raw", fake_raw)
    monkeypatch.setattr(seam, "read_operator_lines", fake_lines)
    monkeypatch.setattr(SL, "_interactive_mode", SL.InteractiveMode.ON if interactive else SL.InteractiveMode.OFF)
    monkeypatch.setattr("sys.stdin", _Stdin())
    bridge = MagicMock()
    bridge.percept_source = source
    bridge.paused = not interactive  # a paused non-interactive run also hands free text to the agent
    result = seam.start_operator_input(
        setup_abort=MagicMock(),
        _dm_error=[],
        _dm_thread=None,
        _emit=lambda *a, **k: None,
        _sim_prompt_handler=None,
        _stop_by_operator=lambda *a: None,
        bridge=bridge,
        display_status=lambda *a, **k: None,
        display_summary=lambda *a, **k: None,
        get_active_display=lambda: None,
        operator_stop=threading.Event(),
        orchestrator_source=MagicMock(),
        stop_event=threading.Event(),
        count_operator_injection=None,  # no run record here (#1944 PR B3)
    )
    result.stdin_thread.join(timeout=5)
    return captured["process_line"]


def _chat_source() -> Any:
    from maxim.simulation.conversational_source import ConversationalSource

    source = ConversationalSource()
    source.clean_sim = True  # as SimulationBridge stamps its own
    return source


def _loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, source: Any, steps: int) -> Any:
    from tests.unit.test_loop_submit_request_characterization import _prefetch_spy, _run

    spy = _prefetch_spy(monkeypatch)
    _run(monkeypatch, tmp_path, percept_source=source, steps=steps)
    return spy


def test_a_line_typed_into_the_interactive_chat_prefetches(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    source = _chat_source()
    _operator_reader(monkeypatch, source, interactive=True, tty=True)("read config.yaml")

    spy = _loop(monkeypatch, tmp_path, source, steps=2)

    assert [text for text, _r in spy.results] == ["read config.yaml"]


def test_an_llm_or_scenario_line_with_the_same_words_does_not_prefetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    source = _chat_source()
    _operator_reader(monkeypatch, source, interactive=True, tty=True)  # the chat is open, nobody typed
    source.inject_cli("read config.yaml", salience=0.9, novelty=0.8)  # the sim's or an LLM's user turn

    spy = _loop(monkeypatch, tmp_path, source, steps=2)

    assert spy.results == []


def test_only_the_typed_line_prefetches_beside_an_identical_llm_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    source = _chat_source()
    source.inject_cli("read config.yaml")  # an LLM's user turn first
    _operator_reader(monkeypatch, source, interactive=True, tty=True)("read config.yaml")
    source.inject_cli("read config.yaml")  # and another after it

    spy = _loop(monkeypatch, tmp_path, source, steps=4)

    assert [text for text, _r in spy.results] == ["read config.yaml"]


@pytest.mark.parametrize(("interactive", "tty"), [(True, False), (False, True), (False, False)])
def test_a_line_without_a_typed_terminal_does_not_prefetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, interactive: bool, tty: bool
) -> None:
    """A piped (non-TTY) stdin, or a run that is not interactive (its paused free text), marks nothing."""
    source = _chat_source()
    _operator_reader(monkeypatch, source, interactive=interactive, tty=tty)("read config.yaml")

    spy = _loop(monkeypatch, tmp_path, source, steps=2)

    assert spy.results == []


def test_the_adapter_never_carries_a_typed_line_to_the_next_tick() -> None:
    from maxim.runtime.sim_adapter import SimulationAdapter, mark_typed_at_terminal

    source = _chat_source()
    source.inject_cli("read config.yaml")
    mark_typed_at_terminal(source._queue[0])
    adapter = SimulationAdapter(source, response_policy=None, clean_sim=True)

    assert adapter.next_observation(None)["cli_input"] == "read config.yaml"
    assert adapter.typed_cli_text == "read config.yaml"
    assert adapter.next_observation(None) == {}
    assert adapter.typed_cli_text == ""


def test_local_cli_with_an_operator_stored_input_prefetches() -> None:
    """The second layer's one positive: the stored input, bound OPERATOR, on a local turn."""
    state = RuntimeState()
    ctrl = _controller(state, _RecordingPrefetcher())
    ctrl.store_user_input("read config.yaml", "CLI", origin=InputSource.OPERATOR)
    ctrl.run_prefetch("read config.yaml", local_cli=True)
    assert ctrl.prefetcher.calls == ["read config.yaml"]


# ── Every origin, through the real loop (``test_loop_submit_request_characterization._run``) ──────────────────────
#
# Each case writes the words "read config.yaml" through the channel's own producer where one can run in a test, then
# runs the real agentic loop with the prefetcher spied. Only a line a person typed at the local terminal prefetches.

_WORDS = "read config.yaml"


def _run_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, **kw: Any) -> list[str]:
    from tests.unit.test_loop_submit_request_characterization import _prefetch_spy, _run

    spy = _prefetch_spy(monkeypatch)
    _run(monkeypatch, tmp_path, steps=kw.pop("steps", 2), **kw)
    return [text for text, _r in spy.results]


def _api_run_goal(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    # ``api.run``'s own write (``maxim/api.py``: ``state.data["pending_cli_input"] = goal``), the robot/API mailbox
    def _hook(obs: Any) -> None:
        obs.state.data["pending_cli_input"] = _WORDS

    return _run_loop(monkeypatch, tmp_path, hooks={0: _hook})


def _voice_transcript(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    # the embodied runtime's real transcript handler (wake word present), which writes ``pending_voice_input``
    from tests.unit.test_loop_submit_request_characterization import _console_reader

    def _hook(obs: Any) -> None:
        _console_reader(obs.state)._handle_transcript_record({"text": f"maxim {_WORDS}"})

    return _run_loop(monkeypatch, tmp_path, hooks={0: _hook})


def _loop_reply(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    def _hook(obs: Any) -> None:
        obs.state.data["pending_loop_reply"] = _WORDS
        obs.state.data["pending_loop_reply_for"] = "timeout_retry"

    return _run_loop(monkeypatch, tmp_path, hooks={0: _hook})


def _cli_log_tail(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    # an observation's cli_input outside a sim (the cli-log tail): OPERATOR, but not typed through the local reader
    return _run_loop(monkeypatch, tmp_path, inputs={0: _WORDS})


def _followup_shaped_line(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    # a text shaped like a tool follow-up is ordinary input, bound by its slot like the cli-log tail above
    # (#835, owner 2026-12-18: the O7 UNKNOWN binding is dropped; the follow-up never rides cli_inputs)
    return _run_loop(monkeypatch, tmp_path, inputs={0: f"[ACTION_FOLLOWUP {_WORDS}]"})


def _sim_or_llm_turn(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    source = _chat_source()
    source.inject_cli(_WORDS, salience=0.9, novelty=0.8)  # a scenario's, the narrator's or an LLM's user turn
    return _run_loop(monkeypatch, tmp_path, percept_source=source)


def _piped_operator_line(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    source = _chat_source()
    _operator_reader(monkeypatch, source, interactive=True, tty=False)(_WORDS)  # stdin is a pipe: not typed
    return _run_loop(monkeypatch, tmp_path, percept_source=source)


def _comms_inbound(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    # the real gateway's percept (``CommsGateway.receive_inbound``), delivered to the loop as a sim percept
    from maxim.comms.gateway import CommunicationGateway

    published: list[Any] = []
    gateway = CommunicationGateway.__new__(CommunicationGateway)
    gateway.bus = MagicMock(publish=published.append)
    gateway.receive_inbound("sms", "+15550000000", _WORDS)
    [percept] = published
    source = _chat_source()
    source._inject(percept, {"source": percept.source, "content": _WORDS})
    return _run_loop(monkeypatch, tmp_path, percept_source=source)


def _console_talk(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    # ``MaximHandle.talk`` over talk's own bridge (not a clean sim): the chat binds OPERATOR, but nobody typed it here
    import threading

    from maxim.console.handle import MaximHandle
    from maxim.simulation.bridge import SimulationBridge

    bridge = SimulationBridge(
        approval_exempt=False,
        response_timeout=0.1,
        settle_s=0.0,
        spinner_prefix="",
        loop_slot=NoRunEvidence("test: no run report"),
    )
    handle = MaximHandle.__new__(MaximHandle)
    handle.agent_id = "test_agent_prefetch"
    handle._stopped = False
    handle._campaign_lock = threading.Lock()
    handle.instance = type("I", (), {"tool_registry": type("Registry", (), {})()})()
    monkeypatch.setattr(MaximHandle, "_ensure_talk_loop", lambda self: bridge)
    try:
        handle.talk(_WORDS, timeout=0.1)  # the turn times out: the loop below takes the percept
        return _run_loop(monkeypatch, tmp_path, percept_source=bridge.percept_source)
    finally:
        bridge.finish()  # #1263: as talk's own stop does (a send leaves its spinner running)


def _embodied_stdin_reader(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    # the embodied runtime's console reader (``InputHandlerMixin._handle_cli_text``): typed at this machine
    return _run_loop(monkeypatch, tmp_path, inputs={0: _WORDS}, local_cli=True)


def _interactive_chat_tty(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[str]:
    source = _chat_source()
    _operator_reader(monkeypatch, source, interactive=True, tty=True)(_WORDS)
    return _run_loop(monkeypatch, tmp_path, percept_source=source)


@pytest.mark.parametrize(
    "case",
    [
        _api_run_goal,
        _console_talk,
        _comms_inbound,
        _voice_transcript,
        _sim_or_llm_turn,
        _piped_operator_line,
        _loop_reply,
        _cli_log_tail,
        _followup_shaped_line,
    ],
    ids=lambda f: f.__name__.lstrip("_"),
)
def test_no_origin_but_a_local_typed_line_prefetches(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, case: Any) -> None:
    """#1342 item 2: every origin but a line a person typed at the local terminal gets no prefetch. (SELF has no input
    channel into the loop; its layer is ``test_local_cli_with_an_origin_no_typed_line_binds_does_not_prefetch``.)"""
    assert case(monkeypatch, tmp_path) == []


@pytest.mark.parametrize("case", [_embodied_stdin_reader, _interactive_chat_tty], ids=lambda f: f.__name__.lstrip("_"))
def test_a_line_typed_at_the_local_terminal_prefetches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, case: Any
) -> None:
    assert case(monkeypatch, tmp_path) == [_WORDS]


def test_the_perception_read_of_the_local_slot_names_the_writers_slot():
    """``loop_perception.take_user_input`` pops the local reader's slot by literal (lint_loop_mode_reads rule A refuses
    a non-constant pop key); it must stay the slot ``runtime/state.py::LOCAL_CLI_SLOT`` names, which the writer uses."""
    import inspect

    from maxim.runtime import loop_perception

    assert f'state.data.pop("{LOCAL_CLI_SLOT}", None)' in inspect.getsource(loop_perception.take_user_input)
