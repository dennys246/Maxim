"""Guards for the thalamic-relay un-flatten (thalamus_relay_design_pass.md Decision 2).

The design review's Executor lens found the draft's "attach the Percept to the
observation dict" leaks the object into persisted state: ``state.update`` absorbs
every observation key into ``state.data``, which is deep-copied by ``snapshot()``
and serialized to ``state.json`` + episode snapshots (masked by ``default=str``).

The fix carries the Percept on a typed adapter side-channel (``sim.current_percept``)
and keeps the observation dict scalar-only. These tests pin:

1. the five text keys are byte-identical vs the pre-change shape;
2. feeding the observation into ``RuntimeState.update`` adds NO Percept-bearing
   key to ``state.data`` (the anti-leak guard) and survives ``snapshot()`` clean;
3. ``current_percept`` is the emitted object, and ``None`` on the idle path.
"""

from __future__ import annotations

from maxim.agents.bus import Percept
from maxim.runtime.sim_adapter import NullSimulationAdapter, SimulationAdapter
from maxim.runtime.state import RuntimeState


class _OneShotSource:
    """Emits a single Percept, then idles forever."""

    def __init__(self, percept: Percept | None) -> None:
        self._percept = percept

    @property
    def name(self) -> str:
        return "oneshot"

    @property
    def capabilities(self) -> set[str]:
        return {"cli"}

    def next_percept(self) -> Percept | None:
        p, self._percept = self._percept, None
        return p

    def is_exhausted(self) -> bool:
        return False


def _percept() -> Percept:
    return Percept(
        timestamp=1.0,
        source="cli",
        cli_input="hello world",
        transcript_chunk="hello world",
        hard_override=None,
        raw_transcript_text="hello world",
        salience=0.8,
        modality=None,  # non-None percept can still carry None modality
        sensory=None,
    )


def test_observation_dict_has_only_the_five_scalar_text_keys():
    p = _percept()
    adapter = SimulationAdapter(_OneShotSource(p), response_policy=None)
    obs = adapter.next_observation(environment=None)
    assert set(obs.keys()) == {
        "source",
        "transcript",
        "cli_input",
        "hard_override",
        "raw_transcript_text",
        "cli_input_field",  # which field the text came from (#1729): a scalar too
        # The percept's unstamped origin reads UNKNOWN, which the binder honours (#1944 PR B3: only tightens). A
        # scalar str, and ``RuntimeState.update`` drops it, so it never reaches ``state.data``.
        "cli_input_typed_by",
    }
    assert obs["cli_input_typed_by"] == "unknown"
    # No Percept object smuggled onto the dict.
    assert all(not isinstance(v, Percept) for v in obs.values())
    assert obs["cli_input"] == "hello world"


def test_a_sim_stamped_percept_carries_no_typed_by():
    from dataclasses import replace

    from maxim.utils.input_source import InputSource

    adapter = SimulationAdapter(_OneShotSource(replace(_percept(), origin=InputSource.SIM)), response_policy=None)
    obs = adapter.next_observation(environment=None)
    assert "cli_input_typed_by" not in obs  # a clean sim's own words bind SIM from the run, not a carried stamp


def test_current_percept_is_the_emitted_object():
    p = _percept()
    adapter = SimulationAdapter(_OneShotSource(p), response_policy=None)
    adapter.next_observation(environment=None)
    assert adapter.current_percept is p


def test_current_percept_cleared_to_none_on_idle_tick():
    p = _percept()
    adapter = SimulationAdapter(_OneShotSource(p), response_policy=None)
    adapter.next_observation(environment=None)  # emits p
    assert adapter.current_percept is p
    adapter.next_observation(environment=None)  # idle → None, no stale percept
    assert adapter.current_percept is None


def test_no_percept_leaks_into_runtime_state_data():
    """The anti-leak guard: the persisted state surface stays Percept-free."""
    p = _percept()
    adapter = SimulationAdapter(_OneShotSource(p), response_policy=None)
    state = RuntimeState()

    obs = adapter.next_observation(environment=None)
    state.update(obs)

    # No key holds a Percept, and the loaded/persisted snapshot is clean.
    assert "percept" not in state.data
    assert all(not isinstance(v, Percept) for v in state.data.values())
    snap = state.snapshot()
    assert all(not isinstance(v, Percept) for v in snap["data"].values())


def test_audio_percept_does_not_bleed_into_cli_input():
    """A SOUND percept's human-readable content must NOT become cli_input — it
    would mislabel passive perception as user text. It reaches cognition via
    current_percept + the section-1.16 audio hook instead."""
    from maxim.agents.percept_factory import make_audio_percept

    audio = make_audio_percept(-0.67, source="reachy:audio-doa")
    assert audio.content  # the factory sets a human-readable content string
    adapter = SimulationAdapter(_OneShotSource(audio), response_policy=None)
    obs = adapter.next_observation(environment=None)
    assert obs["cli_input"] is None
    assert obs["transcript"] is None
    # But the typed percept IS available on the side-channel.
    assert adapter.current_percept is audio


def test_null_adapter_current_percept_is_none():
    adapter = NullSimulationAdapter()
    assert adapter.current_percept is None


# ── should_skip_fallback_proposal's roster read (B2 #1352 delta round, Exec NIT) ──


def _adapter_with_registry(registry: object | None) -> SimulationAdapter:
    adapter = SimulationAdapter(_OneShotSource(None), response_policy=None)
    adapter._tool_registry = registry
    return adapter


def _proposal(tool_name: str) -> object:
    from types import SimpleNamespace

    return SimpleNamespace(reasoning="chose a tool", action={"tool_name": tool_name, "params": {}})


def test_an_unreadable_registry_is_no_roster_so_the_proposal_is_kept() -> None:
    """``list_all()`` raising is read as no roster: today's result is that nothing is dropped for its name."""

    class _Broken:
        def list_all(self) -> list[str]:
            raise RuntimeError("registry torn down")

    assert _adapter_with_registry(_Broken()).should_skip_fallback_proposal(_proposal("ghost_tool")) is False


def test_no_registry_is_no_roster_so_the_proposal_is_kept() -> None:
    assert _adapter_with_registry(None).should_skip_fallback_proposal(_proposal("ghost_tool")) is False


def test_a_readable_registry_drops_an_unregistered_tool_and_keeps_a_registered_one() -> None:
    """The contrast the two tests above need: with a roster, the same unregistered name IS dropped."""
    from types import SimpleNamespace

    adapter = _adapter_with_registry(SimpleNamespace(list_all=lambda: ["say"]))
    assert adapter.should_skip_fallback_proposal(_proposal("ghost_tool")) is True
    assert adapter.should_skip_fallback_proposal(_proposal("say")) is False
