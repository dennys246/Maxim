"""``run()``, ``imagine()``, ``campaign()`` and ``research()`` with no ``model`` serve the model or leader the user set up
(#2087, owner decision 2026-12-30: "saved model wins"), never a remembered ``--llm`` or the ``mistral-7b`` default.

Each case checks the large lane of the router the entry point really builds. No request is made."""

from __future__ import annotations

from dataclasses import replace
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
    apply_mesh_setup(LEADER, MESH_KEY)
    if remembered:  # after the setup: the file is per role, which the setup changes
        _remember()
        assert _remembered() == REMEMBERED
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


@pytest.mark.parametrize("remembered", [False, True])
def test_an_exported_leader_counts_with_the_saved_one_switched_off(built, monkeypatch, remembered: bool) -> None:
    from maxim.runtime.lane_backends import persisted_model_in_use

    if remembered:
        _remember()
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", LEADER)
    assert persisted_model_in_use() is None  # what doctor names
    assert built("run")[0][0] == "peer"


def test_a_cloud_model_counts_with_the_leader_switched_off(built, monkeypatch) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    assert built("run")[0] == ("cloud", "claude-sonnet")


@pytest.mark.parametrize("peer_yml", [False, True])
def test_a_remote_small_lane_is_not_a_saved_large_one(built, peer_yml: bool) -> None:
    from maxim.peer.config import PeerConfig, write_peer_config

    set_field("lanes.small.remote_url", LEADER)
    if peer_yml:  # read only when no lane names a URL
        write_peer_config(PeerConfig(url=LEADER, api_key=MESH_KEY))
    assert built("run")[0] == ("local", DEFAULT)


def test_a_build_with_no_backend_names_the_saved_setup(monkeypatch) -> None:
    from maxim import api
    from maxim.exceptions import ConfigurationError

    monkeypatch.setattr("maxim.runtime.lane_backends.build_primary_router", lambda *a, **k: (None, None))
    with pytest.raises(ConfigurationError, match="the saved model or leader"):
        api._build_run_router(None)


@pytest.mark.parametrize("model, recorded", [(None, "claude-sonnet-served"), ("mistral-7b", "mistral-7b")])
def test_the_session_names_the_model_that_served(monkeypatch, model, recorded: str) -> None:
    from maxim.simulation.sim_types import SimulationResult

    seen: dict[str, Any] = {}

    def _sim(**kwargs: Any) -> SimulationResult:
        seen.update(kwargs)
        return SimulationResult("g", "m", 0, 0, 0, 0.0, language_model="claude-sonnet-served")

    monkeypatch.setattr("maxim.simulation.orchestrator.start_simulation_mode", _sim)
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    assert maxim.imagine("g", model=model).model == recorded
    assert seen["llm_profile"] == model


@pytest.mark.parametrize("aut_model, recorded", [(None, "served"), ("smollm-1.7b", "")])
def test_a_research_run_names_the_model_that_served(monkeypatch, tmp_path: Path, aut_model, recorded: str) -> None:
    """The sim's result holds the AUT's model, which is the orchestrator's only when the AUT has none of its own."""
    from maxim.simulation import research_orchestrator as ro
    from maxim.simulation.sim_types import SimulationResult

    monkeypatch.setattr(ro, "_build_research_llm", lambda *a: None)
    monkeypatch.setattr("maxim.simulation.sim_types.is_simulation_run_failure", lambda reason: True)
    monkeypatch.setattr(
        ro, "_run_research_sim", lambda **k: SimulationResult("g", "m", 0, 0, 0, 0.0, language_model="served")
    )
    result = ro.start_research_mode(goal="g", aut_model=aut_model)
    assert (result.review_verdict, result.orchestrator_model) == ("aborted", recorded)


# ── a saved setup that cannot answer ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "why, says", [("key", "API key|API_KEY"), ("switch", "switched off"), ("sdk", "not installed")]
)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_saved_cloud_model_that_cannot_be_reached_is_refused_first(
    built, monkeypatch, tmp_path: Path, entry: str, why: str, says: str
) -> None:
    """The router builds either way, and then fails every call of a run that is already going."""
    from maxim.exceptions import ConfigurationError

    key_file, _config = apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    if why == "key":
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        key_file.unlink()
    elif why == "switch":
        set_field("cloud.enabled", False)
    else:
        monkeypatch.setattr("maxim.models.language.config.missing_backend_dependency", lambda b: ("anthropic", "llm"))
    with pytest.raises(ConfigurationError, match=says):
        built(entry)


def test_a_fallback_or_a_local_choice_lifts_the_refusal(monkeypatch) -> None:
    from maxim.runtime.config_loader import LaneTierPlacement
    from maxim.runtime.config_writer import mutate_config
    from maxim.runtime.lane_backends import saved_cloud_model_refusal

    def place(*placed: LaneTierPlacement) -> None:
        def put(cfg: Any) -> Any:
            return replace(cfg, lanes=replace(cfg.lanes, large=replace(cfg.lanes.large, placement=placed)))

        mutate_config(put, assigned=frozenset({"lanes.large.placement"}))

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cloud = LaneTierPlacement(origin="cloud", model="claude-sonnet")
    place(cloud)
    assert saved_cloud_model_refusal()
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "smollm-1.7b")
    assert saved_cloud_model_refusal() is None
    monkeypatch.delenv("MAXIM_LLM_PROFILE")
    place(cloud, LaneTierPlacement(origin="local", model="smollm-1.7b"))
    assert saved_cloud_model_refusal() is None
    place(replace(cloud, url="https://gateway.example/v1"))  # its own endpoint, which may need no key
    assert saved_cloud_model_refusal() is None
    place(cloud)
    monkeypatch.setattr("maxim.models.language.config.missing_backend_dependency", lambda b: None)
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "gpt-4o")  # another cloud model: refused only when it cannot run either
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "ANTHROPIC_API_KEY" in saved_cloud_model_refusal()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert saved_cloud_model_refusal() is None
    monkeypatch.delenv("MAXIM_LLM_PROFILE")
    assert saved_cloud_model_refusal()
    monkeypatch.setenv("MAXIM_CLOUD_FALLBACK_MODEL", "gpt-4o")
    assert saved_cloud_model_refusal() is None
    monkeypatch.delenv("OPENAI_API_KEY")  # a fallback with no key answers nothing
    assert saved_cloud_model_refusal()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    set_field("cloud.enabled", False)
    assert "switched off" in saved_cloud_model_refusal()


@pytest.mark.parametrize("entry", ["imagine", "campaign", "research"])
def test_a_run_whose_build_finds_no_model_refuses(monkeypatch, tmp_path: Path, entry: str) -> None:
    """A leader is set up, and by build time nothing serves. The sim would go on with no LLM."""
    from maxim.models.language.types import LocalModelUnavailable
    from maxim.runtime import lane_backends

    monkeypatch.setattr(lane_backends, "build_primary_router", lambda *a, **k: (None, None))
    monkeypatch.setattr(
        "maxim.models.download.consented_router", lambda *a, **k: (None, LocalModelUnavailable.NOT_DOWNLOADED)
    )
    apply_mesh_setup(LEADER, MESH_KEY)
    calls = {
        "imagine": lambda: maxim.imagine("g"),
        "campaign": lambda: maxim.campaign(_campaign_yaml(tmp_path)),
        "research": lambda: maxim.research("q"),
    }
    with pytest.raises(LocalModelUnavailable):
        calls[entry]()
    assert lane_backends.build_run_router() == (None, None)  # outside the API, an unnamed build keeps its no-LLM path


@pytest.mark.parametrize("setup", ["cloud", "leader"])
def test_offline_a_saved_setup_refuses_and_a_local_model_passes(built, monkeypatch, setup: str) -> None:
    from maxim._offline import OfflineRefusal

    if setup == "cloud":
        apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    else:
        apply_mesh_setup(LEADER, MESH_KEY)
    monkeypatch.setenv("MAXIM_OFFLINE", "1")
    with pytest.raises(OfflineRefusal):
        built("run")
    assert built("run", model=REMEMBERED)[0] == ("local", REMEMBERED)


# ── what goes before the saved setup, as on the command line ────────────────────────────────────────────


@pytest.mark.parametrize("setup", ["cloud", "leader"])
@pytest.mark.parametrize("source", ["env", "config"])
def test_a_local_profile_chosen_after_the_setup_goes_before_it(built, monkeypatch, setup: str, source: str) -> None:
    if setup == "cloud":
        apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    else:
        apply_mesh_setup(LEADER, MESH_KEY)
    if source == "env":
        monkeypatch.setenv("MAXIM_LLM_PROFILE", REMEMBERED)
    else:
        set_field("llm.profile", REMEMBERED)
    assert built("run")[0] == ("local", REMEMBERED)


@pytest.mark.parametrize("peer_yml", [False, True])  # `maxim peer connect` writes both files
def test_a_setup_another_process_wrote_is_not_half_seen(built, peer_yml: bool) -> None:
    """``maxim peer connect`` beside an open notebook: this process's builds read the old config until a restart, so its
    choice must too. Told "a leader is set up", such a build finds none and picks a model for the hardware."""
    from maxim.peer.config import PeerConfig, write_peer_config
    from maxim.runtime.config_loader import config_path, invalidate_config_cache

    set_field("llm.auto_download", False)
    before = config_path().read_bytes()
    apply_mesh_setup(LEADER, MESH_KEY)
    after = config_path().read_bytes()
    config_path().write_bytes(before)
    invalidate_config_cache()
    assert built("run")[0] == ("local", DEFAULT)
    config_path().write_bytes(after)  # behind this process's back
    if peer_yml:
        write_peer_config(PeerConfig(url=LEADER, api_key=MESH_KEY))
    assert built("run")[0] == ("local", DEFAULT)


def test_a_cloud_model_saved_elsewhere_before_the_first_build_is_not_half_seen(built) -> None:
    from maxim.runtime.config_loader import config_path, get_config, invalidate_config_cache

    set_field("llm.auto_download", False)
    before = config_path().read_bytes()
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    after = config_path().read_bytes()
    config_path().write_bytes(before)
    invalidate_config_cache()
    get_config()  # read once, nothing built yet: the first projection reads the file, the placements this cache
    config_path().write_bytes(after)
    assert built("run")[0] == ("local", DEFAULT)


@pytest.mark.parametrize("setup", [False, True])
def test_the_question_changes_nothing(monkeypatch, setup: bool) -> None:
    """A write before ``_enable_llm_for_run`` made ``llm.enabled: false`` switch these runs' model off."""
    import os

    from maxim.runtime.lane_backends import large_lane_is_set_up, saved_cloud_model_refusal

    set_field("llm.enabled", False)
    set_field("llm.profile", REMEMBERED)
    if setup:
        apply_mesh_setup(LEADER, MESH_KEY)
    before = dict(os.environ)
    assert large_lane_is_set_up() is setup
    assert saved_cloud_model_refusal() is None
    assert dict(os.environ) == before


def test_an_older_configs_local_profile_does_not_hide_the_refusal(built) -> None:
    from maxim.exceptions import ConfigurationError
    from maxim.runtime import lane_backends

    set_field("llm.profile", REMEMBERED)
    lane_backends._apply_lane_config_to_env(None)  # a build's projection: the profile is now in the environment
    key_file, _config = apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    key_file.unlink()
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        built("run")


@pytest.mark.parametrize("model, profile", [(None, "mistral-7b"), ("claude-sonnet", "claude-sonnet")])
def test_the_run_agent_always_gets_a_profile_name(monkeypatch, tmp_path: Path, model, profile: str) -> None:
    from maxim import api

    seen: dict[str, Any] = {}
    monkeypatch.setattr("maxim.agents.maxim_agent.MaximAgent", lambda **k: seen.update(k))
    api._build_run_agent(model, str(tmp_path), object())
    assert seen["llm_profile"] == profile
