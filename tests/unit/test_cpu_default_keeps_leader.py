"""A machine with no GPU keeps using its leader or its chosen cloud model: the small model Maxim picks for itself there
is not the operator's ``--llm <local>``, which does mean "run it here" and replaces either.

The lane-built router serves the robot runtime and, after the CLI's fallback, ``--sim interactive``. Plain
``--mode agentic`` builds its model without the lanes (#1737): the last test here pins that it uses no leader."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from maxim import cli_utils
from maxim.embodied_runtime import agentic_runtime
from maxim.runtime import lane_backends, leader_proxy
from maxim.runtime.capabilities import RuntimeCapabilities
from maxim.runtime.config_loader import LaneTierPlacement
from maxim.runtime.config_writer import apply_cloud_setup, apply_mesh_setup, mutate_config, set_field, unset_field

LOG = logging.getLogger("maxim.test")
URL = "http://127.0.0.1:9/v1"
KEY = "fake-key-aaaaaaaaaaaaaaaa"
SMALL = "smollm-1.7b-instruct"
NO_GPU = RuntimeCapabilities(has_gpu=False, gpu_type=None, vram_gb=0.0, ram_gb=16.0)


@pytest.fixture(autouse=True)
def _gpu_less(monkeypatch):
    """No GPU, no llm.json, the leader taken as up, and every local model taken as on disk."""
    for name in ("MAXIM_LLM_PROFILE", "MAXIM_LLM_N_GPU_LAYERS", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "unset-by-test")  # so monkeypatch also undoes what the fallbacks write
        monkeypatch.delenv(name)
    monkeypatch.setenv("MAXIM_LLM_ENABLED", "1")
    monkeypatch.setenv("MAXIM_SKIP_REMOTE_PROBE", "1")
    monkeypatch.setenv("MAXIM_AUTO_SPAWN_LLM_SERVER", "0")
    monkeypatch.setattr("maxim.models.language.config.configured_profile_uses_llama_cpp", lambda: False)
    monkeypatch.setattr("maxim.models.language.config.missing_backend_dependency", lambda backend: None)
    monkeypatch.setattr("maxim.models.download.router_model_problem", lambda *a, **k: None)
    monkeypatch.setattr(lane_backends, "_profile_has_local_file", lambda profile: True)
    monkeypatch.setattr(agentic_runtime, "is_gpu_available", lambda: False)


def _cli() -> None:
    cli_utils.configure_cpu_fallback_model(LOG)


def _robot() -> None:
    agentic_runtime.AgenticRuntimeMixin._apply_llm_backend_fallback(SimpleNamespace(log=LOG))  # type: ignore[arg-type]


both_fallbacks = pytest.mark.parametrize("fallback", [_cli, _robot])


def _providers(profile: str | None = None) -> list[tuple[str, str, str]]:
    router, _ = lane_backends.build_run_router(NO_GPU, profile=profile, interactive=False)
    assert router is not None
    return [(name, cfg["type"], cfg.get("model", "")) for name, cfg in router._providers.items()]


def _settings() -> dict:
    """Every model setting of the built router (name, window, prompt format...), but how a local file is loaded."""
    router, _ = lane_backends.build_run_router(NO_GPU, interactive=False)
    assert router is not None
    return {k: v for k, v in asdict(router.cfg).items() if k != "n_gpu_layers"}


def _place(*origins: str) -> None:
    entries = tuple(
        LaneTierPlacement(origin="peer", url=URL, model="leader-model")
        if origin == "peer"
        else LaneTierPlacement(origin=origin, model="mistral-7b-instruct-v0.2")
        for origin in origins
    )
    mutate_config(
        lambda c: replace(c, lanes=replace(c.lanes, large=replace(c.lanes.large, placement=entries))),
        assigned=frozenset({"lanes.large.placement"}),
    )


def _by_mesh_setup(monkeypatch) -> None:
    apply_mesh_setup(URL, KEY)


def _by_config_set(monkeypatch) -> None:
    set_field("lanes.large.remote_url", URL)


def _by_env(monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", URL)


def _by_placement(monkeypatch) -> None:
    _place("peer")


@both_fallbacks
@pytest.mark.parametrize("leader", [_by_mesh_setup, _by_config_set, _by_env, _by_placement])
def test_the_leader_serves_on_a_gpu_less_machine(monkeypatch, fallback, leader) -> None:
    leader(monkeypatch)
    assert [(name, kind) for name, kind, _ in _providers()] == [("lane-large", "maxim_peer")]
    without_fallback = _settings()
    lane_backends._reset_lane_env_applied()
    fallback()
    # the leader is asked exactly as before: never by the small model's name, nor within its context window
    assert _settings() == without_fallback


def _leader_down(monkeypatch) -> None:
    apply_mesh_setup(URL, KEY)  # nothing listens there
    monkeypatch.delenv("MAXIM_SKIP_REMOTE_PROBE")


@both_fallbacks
def test_the_small_model_serves_when_the_leader_is_down(monkeypatch, fallback) -> None:
    _leader_down(monkeypatch)
    fallback()
    assert _providers() == [("local", "llama_cpp", SMALL)]


@both_fallbacks
@pytest.mark.parametrize("down", [False, True])
def test_a_cloud_fallback_still_follows_whatever_serves(monkeypatch, fallback, down) -> None:
    monkeypatch.setenv("MAXIM_CLOUD_FALLBACK_MODEL", "claude-sonnet-4-6")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    apply_mesh_setup(URL, KEY)
    if down:
        _leader_down(monkeypatch)
    fallback()
    kinds = [kind for _, kind, _ in _providers()]
    assert kinds == ["llama_cpp" if down else "maxim_peer", "anthropic"]


@both_fallbacks
def test_the_small_model_is_fetched_before_a_cloud_fallback_takes_over(monkeypatch, fallback) -> None:
    """Leader down and the small model not on disk: it goes through the download gate, as with no leader; without
    that, the router would go straight to the paid tail."""
    asked: list[str] = []
    monkeypatch.setattr(lane_backends, "_profile_has_local_file", lambda profile: False)
    monkeypatch.setattr("maxim.models.download.ensure_available", lambda p, **k: (asked.append(p), True)[1])
    monkeypatch.setenv("MAXIM_CLOUD_FALLBACK_MODEL", "claude-sonnet-4-6")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    _leader_down(monkeypatch)
    fallback()
    assert [kind for _, kind, _ in _providers()] == ["llama_cpp", "anthropic"]
    assert asked == [SMALL]


def test_a_build_with_its_own_cloud_model_is_not_labelled_with_the_default(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    _leader_down(monkeypatch)
    _robot()
    _, manager = lane_backends.build_run_router(NO_GPU, profile="claude-sonnet-4-6", interactive=False)
    assert manager is not None and manager._configs["large"].model_profile != SMALL
    assert manager.has_cloud_billing_surface()


def test_a_config_that_does_not_load_is_not_a_crash() -> None:
    _robot()
    lane_backends._project_pin_over_cpu_default(None)
    assert lane_backends.cpu_default_exported()


@both_fallbacks
def test_offline_the_small_model_serves_as_before(monkeypatch, fallback) -> None:
    from maxim import _offline

    apply_mesh_setup(URL, KEY)
    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    fallback()
    assert _providers() == [("local", "llama_cpp", SMALL)]


@both_fallbacks
@pytest.mark.parametrize("pin", ["phi-2", SMALL])
def test_a_local_model_saved_later_in_the_same_process_serves(fallback, pin) -> None:
    """The console the robot runs can save one: prompts must not go on to the leader until a restart."""
    apply_mesh_setup(URL, KEY)
    fallback()
    assert _providers()[0][1] == "maxim_peer"
    set_field("llm.profile", pin)
    kind, model = _providers()[0][1:]
    assert kind != "maxim_peer" and model == pin
    unset_field("llm.profile")
    assert _providers()[0][1] == "maxim_peer" and os.environ["MAXIM_LLM_PROFILE"] == SMALL


@both_fallbacks
def test_the_small_model_serves_without_a_leader(fallback) -> None:
    fallback()
    assert _providers() == [("local", "llama_cpp", SMALL)]


@both_fallbacks
def test_a_local_placement_still_runs_the_small_model(fallback) -> None:
    _place("local")
    fallback()
    assert [model for _, _, model in _providers()] == [SMALL]


@both_fallbacks
@pytest.mark.parametrize("how", ["env", "build"])
def test_a_local_model_the_operator_asked_for_still_runs_here(monkeypatch, fallback, how) -> None:
    """Even when it is the very model Maxim would have picked."""
    apply_mesh_setup(URL, KEY)
    if how == "env":
        monkeypatch.setenv("MAXIM_LLM_PROFILE", SMALL)
    fallback()
    providers = _providers(profile=SMALL if how == "build" else None)
    assert [(kind, model) for _, kind, model in providers] == [("llama_cpp", SMALL)]


@both_fallbacks
def test_a_restarted_child_does_not_take_the_default_for_the_operators_choice(monkeypatch, fallback) -> None:
    """A mode switch re-execs with this environment; the child, with no memory of who set the profile, would clear the
    leader. An operator's own export still reaches it."""
    children: list[dict[str, str]] = []
    monkeypatch.setattr("maxim.cli_utils.os.execve", lambda exe, argv, env: children.append(dict(env)))
    fallback()
    cli_utils.reexec_with_mode(argparse.Namespace(), mode="sleep")
    assert os.environ["MAXIM_LLM_PROFILE"] == SMALL  # this process is unchanged
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "phi-2")
    cli_utils.reexec_with_mode(argparse.Namespace(), mode="sleep")
    assert [child.get("MAXIM_LLM_PROFILE") for child in children] == [None, "phi-2"]


def test_an_admin_restart_does_not_pass_the_default_on() -> None:
    _robot()
    assert "MAXIM_LLM_PROFILE" not in lane_backends.restart_environ()
    assert "sys.argv, child_env(restart_environ()))" in inspect.getsource(leader_proxy)


def test_doctor_does_not_call_the_default_a_llm_choice(monkeypatch) -> None:
    from maxim.doctor.checks import check_peer_vs_local_conflict

    # A whole PeerConfig's fields: config.json's first load reads it for the peer.yml migration (and now raises
    # what it raises, D1, instead of falling back to the defaults).
    monkeypatch.setattr(
        "maxim.peer.config.read_peer_config",
        lambda: SimpleNamespace(url=URL, api_key="", model=None, is_cloud=False),
    )
    _robot()
    assert check_peer_vs_local_conflict().status == "ok"
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "phi-2")
    assert "will run LOCALLY" in check_peer_vs_local_conflict().message


def _first_choice() -> tuple[str, str, str]:
    """The large lane's first origin, and the provider and model the router tries first."""
    router, manager = lane_backends.build_run_router(NO_GPU, interactive=False)
    assert router is not None and manager is not None
    first = next(iter(router._providers.values()))
    return manager._configs["large"].placement[0].origin.value, first["type"], first["model"]


CLOUD = ("cloud", "anthropic", "claude-sonnet-4-6")


@both_fallbacks
def test_a_saved_cloud_model_serves(monkeypatch, fallback) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    without_fallback = _settings()
    lane_backends._reset_lane_env_applied()
    fallback()
    assert _first_choice() == CLOUD
    assert _settings() == without_fallback  # model, window, spend cap and redaction are the cloud model's


@both_fallbacks
def test_a_run_says_that_text_goes_to_the_cloud(caplog, fallback) -> None:
    fallback()
    with caplog.at_level(logging.INFO):
        _providers()
        assert "cloud model you set up" not in caplog.text
        apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
        _providers()
    notice = [r for r in caplog.records if "cloud model you set up (claude-sonnet-4-6)" in r.getMessage()]
    assert [r.levelname for r in notice] == ["WARNING"] and "cloud.enabled false" in notice[0].getMessage()
    assert "large   cloud   claude-sonnet" in caplog.text


@both_fallbacks
def test_the_notice_does_not_name_a_model_that_llm_json_replaces(caplog, tmp_path, monkeypatch, fallback) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    listed = {"a": {"type": "anthropic", "model": "claude-opus-4-6"}}
    (tmp_path / "llm.json").write_text(json.dumps({"providers": listed}))
    monkeypatch.setenv("MAXIM_LLM_CONFIG", str(tmp_path / "llm.json"))
    fallback()
    router, _manager = lane_backends.build_run_router(NO_GPU, interactive=False)
    assert router._providers[router._provider_order()[0]]["model"] == "claude-opus-4-6"
    assert "cloud model you set up (claude-opus-4-6)" in caplog.text


@both_fallbacks
def test_the_notice_names_the_placements_model_when_a_fallback_follows_it(caplog, fallback) -> None:
    entries = (LaneTierPlacement(origin="cloud", model="claude-haiku"), LaneTierPlacement(origin="peer", url=URL))
    mutate_config(
        lambda c: replace(c, lanes=replace(c.lanes, large=replace(c.lanes.large, placement=entries))),
        assigned=frozenset({"lanes.large.placement"}),
    )
    fallback()
    router, _manager = lane_backends.build_run_router(NO_GPU, interactive=False)
    assert f"cloud model you set up ({router._providers[router._provider_order()[0]]['model']})" in caplog.text
    assert "claude-haiku" in router._providers[router._provider_order()[0]]["model"]


@both_fallbacks
def test_no_billing_notice_when_llm_json_sends_everything_to_a_self_hosted_server(
    caplog, tmp_path, monkeypatch, fallback
) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    own = {
        "type": "openai_compatible",
        "model": "m",
        "base_url": "http://127.0.0.1:9/v1",
        "allow_local_endpoints": True,
    }
    (tmp_path / "llm.json").write_text(json.dumps({"providers": {"a": own}}))
    monkeypatch.setenv("MAXIM_LLM_CONFIG", str(tmp_path / "llm.json"))
    fallback()
    router, _manager = lane_backends.build_run_router(NO_GPU, interactive=False)
    assert router.enabled() and not any(router._sends_to_cloud(p) for p in router._providers.values())
    assert "text goes to" not in caplog.text


@both_fallbacks
def test_the_notice_says_to_leave_out_a_flag_that_opens_the_cloud(caplog, monkeypatch, fallback) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    monkeypatch.setenv("MAXIM_CLOUD_FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "1")
    monkeypatch.setenv("MAXIM_MAX_CLOUD_LANES", "2")
    fallback()
    lane_backends.build_run_router(NO_GPU, interactive=False)
    assert "leave out --cloud-fallback, then turn cloud models off" in caplog.text


@both_fallbacks
def test_a_cloud_model_saved_later_in_the_same_process_serves(fallback) -> None:
    fallback()
    assert _providers() == [("local", "llama_cpp", SMALL)]
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    assert _first_choice() == CLOUD


@both_fallbacks
def test_a_cloud_lane_flag_over_a_leader_is_obeyed(monkeypatch, caplog, fallback) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("MAXIM_CLOUD_LANE_LARGE_MODEL", "claude-sonnet-4-6")
    monkeypatch.setenv("MAXIM_MAX_CLOUD_LANES", "1")
    apply_mesh_setup(URL, KEY)  # the flag edits a large lane, which a GPU-less machine only has with a leader
    fallback()
    assert _first_choice() == CLOUD
    assert "cloud model you set up" not in caplog.text  # its advice, cloud.enabled false, does not undo a flag


@both_fallbacks
@pytest.mark.parametrize("leader", [_by_config_set, _by_env])
def test_a_cloud_placement_beside_a_leader_may_be_a_leftover_and_sends_nothing(
    monkeypatch, caplog, fallback, leader
) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    leader(monkeypatch)
    fallback()
    assert _providers() == [("local", "llama_cpp", SMALL)]
    assert "cannot tell which you chose last" in caplog.text and "text goes to" not in caplog.text


@both_fallbacks
def test_the_cloud_notice_is_not_given_with_the_llm_off(caplog, fallback) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    set_field("llm.enabled", "false")
    os.environ.pop("MAXIM_LLM_ENABLED")
    fallback()
    lane_backends.build_run_router(NO_GPU, interactive=False)
    assert "text goes to" not in caplog.text


@both_fallbacks
@pytest.mark.parametrize("off", ["cloud.enabled", "llm.enabled"])
def test_no_choice_is_offered_between_a_leader_and_a_model_that_is_off(caplog, fallback, off) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    set_field("lanes.large.remote_url", URL)
    set_field(off, "false")
    os.environ.pop("MAXIM_LLM_ENABLED")
    fallback()
    lane_backends.build_run_router(NO_GPU, interactive=False)
    assert "cannot tell which you chose last" not in caplog.text


def test_a_machine_with_a_gpu_gets_no_no_gpu_notice(caplog) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")  # no fallback ran, so no default was exported
    assert _first_choice() == CLOUD
    assert "This machine has no GPU" not in caplog.text


@both_fallbacks
@pytest.mark.parametrize("model", ["https://user:SECRET@api.example.com/v1", "user:SECRET@api.example.com/v1"])
def test_no_credential_typed_as_a_model_name_is_logged(caplog, fallback, model) -> None:
    entry = LaneTierPlacement(origin="cloud", model=model)
    mutate_config(
        lambda c: replace(c, lanes=replace(c.lanes, large=replace(c.lanes.large, placement=(entry,)))),
        assigned=frozenset({"lanes.large.placement"}),
    )
    fallback()
    with caplog.at_level(logging.INFO):
        lane_backends.build_run_router(NO_GPU, interactive=False, logger=LOG)
    assert "large   cloud   model not named" in caplog.text
    assert "text goes to" not in caplog.text  # no known cloud model, so no cloud provider is called
    assert "SECRET" not in caplog.text


@both_fallbacks
def test_no_credential_from_a_cloud_placements_url_is_logged(caplog, fallback) -> None:
    entry = LaneTierPlacement(origin="cloud", url="https://user:URLSECRET@api.example.com/v1?key=QSECRET")
    mutate_config(
        lambda c: replace(c, lanes=replace(c.lanes, large=replace(c.lanes.large, placement=(entry,)))),
        assigned=frozenset({"lanes.large.placement"}),
    )
    fallback()
    with caplog.at_level(logging.INFO):
        lane_backends.build_run_router(NO_GPU, interactive=False, logger=LOG)
    assert "cloud model you set up (" in caplog.text and "SECRET" not in caplog.text


@both_fallbacks
@pytest.mark.parametrize("off", ["config", "env", "offline"])
def test_nothing_goes_to_a_cloud_that_is_switched_off(monkeypatch, fallback, off) -> None:
    from maxim import _offline

    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    if off == "config":
        set_field("cloud.enabled", "false")
    elif off == "env":
        monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "0")
    else:
        monkeypatch.setattr(_offline, "is_offline", lambda: True)
    fallback()
    assert _providers() == [("local", "llama_cpp", SMALL)]


@both_fallbacks
@pytest.mark.parametrize("how", ["env", "build"])
def test_a_local_model_asked_for_still_beats_a_saved_cloud_one(monkeypatch, fallback, how) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    if how == "env":
        monkeypatch.setenv("MAXIM_LLM_PROFILE", SMALL)
    fallback()
    providers = _providers(profile=SMALL if how == "build" else None)
    assert [(kind, model) for _, kind, model in providers] == [("llama_cpp", SMALL)]


@both_fallbacks
def test_a_cloud_model_asked_for_beats_the_saved_one(monkeypatch, fallback) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "claude-opus-4-6")
    fallback()
    assert _first_choice()[2] == "claude-opus-4-6"


def test_only_the_fallbacks_own_export_counts_as_the_default(monkeypatch) -> None:
    assert not lane_backends.cpu_default_exported()  # nothing set, nothing recorded
    monkeypatch.setenv("MAXIM_LLM_PROFILE", SMALL)
    _cli()
    assert not lane_backends.cpu_default_exported()  # the operator's, though it is the same model
    monkeypatch.delenv("MAXIM_LLM_PROFILE")
    _cli()
    assert lane_backends.cpu_default_exported()
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "phi-2")
    assert not lane_backends.cpu_default_exported()  # changed since


def test_plain_agentic_mode_uses_no_leader_and_does_not_claim_one(monkeypatch, capsys, caplog) -> None:
    from maxim.agents.exec_agent import BUILD_OWN, ExecAgent
    from maxim.models.language.router import LLMRouter
    from maxim.utils.call_identity import CallRole

    built: list[str] = []
    monkeypatch.setattr(
        "maxim.agents.exec_agent.consented_router",
        lambda cfg, **k: (built.append(cfg.profile), (LLMRouter(cfg), None))[1],
    )
    apply_mesh_setup(URL, KEY)
    with caplog.at_level(logging.INFO):
        _cli()
    ExecAgent(MagicMock(), MagicMock(), shared_router=BUILD_OWN, role=CallRole.AGENT)._ensure_router(consent="ask")
    assert built == [SMALL]
    assert "leader" not in capsys.readouterr().err.lower() + caplog.text.lower()
