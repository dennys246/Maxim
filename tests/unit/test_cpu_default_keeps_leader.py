"""A machine with no GPU keeps using its leader: the small model Maxim picks for itself there is not the operator's
``--llm <local>``, which does mean "run it here" and clears the leader."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from maxim import cli_utils
from maxim.embodied_runtime import agentic_runtime
from maxim.runtime import lane_backends
from maxim.runtime.capabilities import RuntimeCapabilities
from maxim.runtime.config_loader import LaneTierPlacement
from maxim.runtime.config_writer import apply_cloud_setup, apply_mesh_setup, mutate_config, set_field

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


@both_fallbacks
def test_the_small_model_serves_when_the_leader_is_down(monkeypatch, fallback) -> None:
    monkeypatch.delenv("MAXIM_SKIP_REMOTE_PROBE")
    monkeypatch.setattr(
        lane_backends,
        "_validate_remote_urls",
        lambda lanes, logger: {
            n: replace(c, remote_url=None, remote_model=None, remote_api_key=None) for n, c in lanes.items()
        },
    )
    apply_mesh_setup(URL, KEY)
    fallback()
    assert _providers() == [("local", "llama_cpp", SMALL)]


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


def test_the_message_does_not_claim_the_small_model_replaces_a_leader(capsys, caplog) -> None:
    with caplog.at_level(logging.INFO):
        _cli()
        os.environ.pop("MAXIM_LLM_PROFILE")
        _robot()
    assert "leader you have set up is still used" in capsys.readouterr().err
    assert caplog.text.count("leader") == 2 and SMALL in caplog.text


@both_fallbacks
def test_a_saved_cloud_model_is_routed_as_before(fallback) -> None:
    """Only a leader is kept: on a GPU-less machine the default still replaces a saved cloud model, on a LOCAL lane."""
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    fallback()
    router, manager = lane_backends.build_run_router(NO_GPU, interactive=False)
    assert router is not None and manager is not None
    assert [(c["type"], c["model"]) for c in router._providers.values()] == [("llama_cpp", SMALL)]
    assert [p.origin.value for p in manager._configs["large"].placement] == ["local"]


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
