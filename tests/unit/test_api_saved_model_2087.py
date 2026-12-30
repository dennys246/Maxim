"""``run()``, ``imagine()``, ``campaign()`` and ``research()`` with no ``model`` serve the model or leader the user set up
(#2087, owner decision 2026-12-30: "saved model wins"), never a remembered ``--llm`` or the ``mistral-7b`` default.

Each case checks the large lane of the router the entry point really builds. No request is made."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import maxim
from maxim.runtime.config_writer import apply_cloud_setup, apply_mesh_setup, set_field
from tests.unit.test_api_run_profile_1586 import _campaign_yaml
from tests.unit.test_cloud_setup_over_local_2075 import LEADER, MESH_KEY, _clean  # noqa: F401 -- _clean is autouse

DEFAULT = "mistral-7b-instruct-v0.2"
REMEMBERED = "qwen2.5-14b-instruct"
ENTRY_POINTS = ("run", "imagine", "campaign", "research")


class _Stop(Exception):
    """Ends a run once its router is built."""


@pytest.fixture(autouse=True)
def _own_gpu_box(_clean, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811 -- runs after _clean
    """A box of this test's own: its own data and config folders (a ``peer.yml`` left for the next test would freeze its
    first config write, #2067), a GPU, so a local model gets a large lane, and no server spawn or model download."""
    from maxim.runtime import capabilities, lane_backends

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("MAXIM_AUTO_SPAWN_LLM_SERVER", "0")
    monkeypatch.setattr(capabilities, "detect_compute_resources", lambda *a, **k: (True, "cuda", 24.0, 64.0))
    monkeypatch.setattr(lane_backends, "_ensure_lane_profiles_available", lambda configs, *a, **k: configs)


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """``built(entry, **model)``: the large lane that entry point's router build resolves, primary first."""
    from maxim.runtime import lane_backends

    real = lane_backends.build_primary_router

    def _build(*args: Any, **kwargs: Any) -> Any:
        kwargs["interactive"] = False
        _router, manager = real(*args, **kwargs)
        cfg = manager._configs["large"]
        placed = lane_backends.derive_placement(cfg, peer_owned=manager._peer_owned)
        raise _Stop([(p.origin.value, p.model) for p in placed])

    monkeypatch.setattr(lane_backends, "build_primary_router", _build)

    def _call(entry: str, **model: Any) -> list[tuple[str, str | None]]:
        calls = {
            "run": lambda: maxim.run(goal="g", home_dir=str(tmp_path / "home"), **model),
            "imagine": lambda: maxim.imagine("g", **model),
            "campaign": lambda: maxim.campaign(_campaign_yaml(tmp_path), **model),
            "research": lambda: maxim.research("q", **model),
        }
        with pytest.raises(_Stop) as stop:
            calls[entry]()
        return stop.value.args[0]

    return _call


def _remember(model: str = REMEMBERED) -> None:
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(model)


def _remembered() -> str | None:
    from maxim.runtime.lane_backends import _read_persisted_model

    return _read_persisted_model()


@pytest.mark.parametrize("remembered", [False, True])
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_saved_cloud_model_answers(built, entry: str, remembered: bool) -> None:
    if remembered:
        _remember()
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    assert built(entry)[0] == ("cloud", "claude-sonnet")


@pytest.mark.parametrize("remembered", [False, True])
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_configured_leader_answers(built, entry: str, remembered: bool) -> None:
    if remembered:
        _remember()
    apply_mesh_setup(LEADER, MESH_KEY)
    assert built(entry)[0][0] == "peer"


@pytest.mark.parametrize("model", ["mistral-7b", REMEMBERED])
@pytest.mark.parametrize("setup", ["cloud", "leader"])
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_model_passed_wins_for_that_run_the_default_by_name_too(built, entry: str, setup: str, model: str) -> None:
    if setup == "cloud":
        apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    else:
        apply_mesh_setup(LEADER, MESH_KEY)
    served = {"mistral-7b": DEFAULT}.get(model, model)
    assert built(entry, model=model)[0] == ("local", served)
    assert _remembered() == served  # the choice is kept, and still does not outrank the setup on the next run
    assert built(entry)[0][0] == {"cloud": "cloud", "leader": "peer"}[setup]


@pytest.mark.parametrize("remembered, served", [(None, DEFAULT), (REMEMBERED, REMEMBERED)])
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_with_nothing_saved_todays_choice_still_answers(built, entry: str, remembered, served: str) -> None:
    if remembered:
        _remember(remembered)
    assert built(entry)[0] == ("local", served)


# ── what counts as saved: the sources the build reads ───────────────────────────────────────────────────


def test_a_leader_in_the_environment_counts(built, monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", LEADER)
    assert built("run")[0][0] == "peer"


def test_a_leader_in_the_deprecated_peer_yml_counts(built) -> None:
    from maxim.peer.config import PeerConfig, write_peer_config

    set_field("llm.auto_download", False)  # config.json exists, so peer.yml is read and not migrated
    write_peer_config(PeerConfig(url=LEADER, api_key=MESH_KEY))
    assert built("run")[0][0] == "peer"


def test_a_leader_switched_off_does_not_count(built, monkeypatch) -> None:
    apply_mesh_setup(LEADER, MESH_KEY)
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    assert built("run")[0] == ("local", DEFAULT)


def test_an_exported_leader_counts_with_the_saved_one_switched_off(built, monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", LEADER)
    assert built("run")[0][0] == "peer"


def test_a_cloud_model_counts_with_the_leader_switched_off(built, monkeypatch) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    assert built("run")[0] == ("cloud", "claude-sonnet")


def test_a_remote_small_lane_is_not_a_saved_large_one(built) -> None:
    set_field("lanes.small.remote_url", LEADER)
    assert built("run")[0] == ("local", DEFAULT)


def test_a_build_with_no_backend_names_the_saved_setup(monkeypatch) -> None:
    from maxim import api
    from maxim.exceptions import ConfigurationError

    monkeypatch.setattr("maxim.runtime.lane_backends.build_primary_router", lambda *a, **k: (None, None))
    with pytest.raises(ConfigurationError, match="the saved large lane"):
        api._build_run_router(None)


@pytest.mark.parametrize("model, recorded", [(None, ""), ("mistral-7b", "mistral-7b")])
def test_the_session_names_only_a_model_the_caller_passed(monkeypatch, model, recorded: str) -> None:
    from maxim import api
    from maxim.session import Session

    seen: dict[str, Any] = {}
    monkeypatch.setattr("maxim.simulation.orchestrator.start_simulation_mode", lambda **k: seen.update(k))
    monkeypatch.setattr(Session, "from_result", classmethod(lambda cls, result, model: model))
    monkeypatch.setattr(api, "_validate_model", lambda model: None)
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    assert maxim.imagine("g", model=model) == recorded
    assert seen["llm_profile"] == model


@pytest.mark.parametrize("model, profile", [(None, "mistral-7b"), ("claude-sonnet", "claude-sonnet")])
def test_the_run_agent_always_gets_a_profile_name(monkeypatch, tmp_path: Path, model, profile: str) -> None:
    from maxim import api

    seen: dict[str, Any] = {}
    monkeypatch.setattr("maxim.agents.maxim_agent.MaximAgent", lambda **k: seen.update(k))
    api._build_run_agent(model, str(tmp_path), object())
    assert seen["llm_profile"] == profile
