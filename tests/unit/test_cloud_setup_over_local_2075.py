"""A cloud model set up after a local one must be the model that answers, and ``placement_resolvable`` must name the
model that really runs (#2075, #2046).

These build the real router from what the setup writers save; no request is made."""

from __future__ import annotations

from pathlib import Path

import pytest

from maxim.runtime.config_writer import apply_cloud_setup, apply_mesh_setup, placement_resolvable, set_field

LEADER = "http://10.0.0.5:8099/v1"
MESH_KEY = "mesh-key-aaaaaaaaaaaaaaaa"
LOCAL = "mistral-7b"
_ENV = (
    "MAXIM_ROLE",
    "MAXIM_LLM_ENABLED",
    "MAXIM_LLM_BACKEND",
    "MAXIM_LLM_PROFILE",
    "MAXIM_LLM_CLOUD_ENABLED",
    "MAXIM_MAX_CLOUD_LANES",
    "MAXIM_CLOUD_FALLBACK_MODEL",
    "MAXIM_LLM_REDACTION_POLICY",
    "MAXIM_LANE_LARGE_REMOTE_URL",
    "MAXIM_LANE_LARGE_REMOTE_MODEL",
    "MAXIM_LANE_LARGE_REMOTE_API_KEY",
    "MAXIM_DISABLE_PEER_CONFIG",
    "ANTHROPIC_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    from maxim.models.language import config
    from maxim.runtime import capabilities

    monkeypatch.setattr(capabilities, "detect_compute_resources", lambda *a, **k: (False, None, 0.0, 16.0))
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAXIM_SKIP_REMOTE_PROBE", "1")
    llm_json = tmp_path / "llm.json"
    llm_json.write_text("{}")
    monkeypatch.setenv("MAXIM_LLM_CONFIG", str(llm_json))
    monkeypatch.setattr(config, "missing_backend_dependency", lambda backend: None)


def _cloud() -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")


def _large(profile: str | None = None) -> list[tuple[str, str | None]]:
    """The large lane the router build resolves, primary first: (origin, model)."""
    from maxim.runtime.lane_backends import build_run_router, derive_placement

    _router, manager = build_run_router(interactive=False, profile=profile)
    cfg = manager._configs["large"]
    return [(p.origin.value, p.model) for p in derive_placement(cfg, peer_owned=manager._peer_owned)]


def test_cloud_set_up_after_a_local_llm_profile_serves_the_large_lane() -> None:
    set_field("llm.profile", LOCAL)
    _cloud()
    assert _large()[0][0] == "cloud"
    assert placement_resolvable()[:2] == (True, "cloud")


def test_cloud_set_up_after_a_remembered_llm_flag_serves_the_large_lane() -> None:
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(LOCAL)
    _cloud()
    assert _large()[0][0] == "cloud"
    assert placement_resolvable()[:2] == (True, "cloud")


def test_an_environment_profile_still_wins_and_is_reported(monkeypatch) -> None:
    _cloud()
    monkeypatch.setenv("MAXIM_LLM_PROFILE", LOCAL)
    assert _large()[0][0] == "local"
    ok, kind, detail = placement_resolvable()
    assert (ok, kind) == (True, "local") and "mistral" in detail


def test_llm_typed_for_one_run_still_wins_for_that_run(monkeypatch) -> None:
    """``--llm`` exports ``MAXIM_LLM_PROFILE`` for the run and saves the choice (``cli_utils``); the next run without
    it goes back to the cloud placement."""
    from maxim.runtime.llm_server import write_persisted_model

    _cloud()
    monkeypatch.setenv("MAXIM_LLM_PROFILE", LOCAL)
    write_persisted_model(LOCAL)
    assert _large()[0][0] == "local"
    monkeypatch.delenv("MAXIM_LLM_PROFILE")
    assert _large()[0][0] == "cloud"


def test_a_local_llm_profile_set_after_the_cloud_setup_wins() -> None:
    _cloud()
    set_field("llm.profile", LOCAL)
    assert _large()[0][0] == "local"
    assert placement_resolvable()[:2] == (True, "local")


@pytest.mark.parametrize("name", ["claude-haiku", "claude-haiku-4-5-20251001"], ids=["short-name", "full-id"])
def test_a_cloud_llm_profile_is_kept_by_the_cloud_setup(name) -> None:
    """A cloud ``llm.profile`` never goes before a placement, its short name included (#2075 review)."""
    from maxim.runtime.config_loader import load_config

    set_field("llm.profile", name)
    _cloud()
    assert load_config().llm.profile == name
    assert _large()[0] == ("cloud", "claude-sonnet")
    assert placement_resolvable()[:2] == (True, "cloud")


@pytest.mark.parametrize("name", ["claude-sonnet", "gpt4o"])
def test_a_short_cloud_name_in_the_environment_is_not_run_as_a_local_model(monkeypatch, name) -> None:
    _cloud()
    monkeypatch.setenv("MAXIM_LLM_PROFILE", name)
    assert _large()[0][0] == "cloud"


def test_a_leader_chosen_after_a_local_llm_profile_serves_the_large_lane() -> None:
    """The same rule from the leader's side (owner decision 2026-12-30)."""
    set_field("llm.profile", LOCAL)
    apply_mesh_setup(LEADER, MESH_KEY)
    assert _large()[0][0] == "peer"
    assert placement_resolvable()[:2] == (True, "mesh")


def test_an_environment_profile_over_a_leader_is_reported(monkeypatch) -> None:
    apply_mesh_setup(LEADER, MESH_KEY)
    monkeypatch.setenv("MAXIM_LLM_PROFILE", LOCAL)
    assert _large()[0][0] == "local"
    assert placement_resolvable()[:2] == (True, "local")


# ── #2046: a cloud llm.profile with the cloud switched off ─────────────────────────────────────────────


def test_a_cloud_profile_with_cloud_off_is_not_reported_ready(monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "claude-sonnet")
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "0")
    assert placement_resolvable()[:2] == (False, "cloud")


def test_a_cloud_profile_with_cloud_on_is_reported_cloud(monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "claude-sonnet")
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "1")
    assert placement_resolvable()[:2] == (True, "cloud")


def test_a_local_profile_with_cloud_on_is_reported_local(monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROFILE", LOCAL)
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "1")
    assert placement_resolvable()[:2] == (True, "local")


# ── review folds: the cloud auto-detect, and what doctor and --list-models report ──────────────────────────────────


def test_the_cloud_auto_detect_does_not_outrank_the_placement_set_up(monkeypatch) -> None:
    """``ANTHROPIC_API_KEY`` in the shell, an OpenAI model set up in the Console: the OpenAI model answers."""
    import logging

    from maxim.cli_utils import configure_cloud_solo_auto_detect

    apply_cloud_setup("openai", "gpt-4o-mini", "sk-test")
    monkeypatch.setenv("MAXIM_ROLE", "solo")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    configure_cloud_solo_auto_detect(logging.getLogger("test"))
    assert not __import__("os").environ.get("MAXIM_LLM_PROFILE")
    assert _large()[0] == ("cloud", "gpt-4o-mini")


def test_an_auto_detected_profile_is_withdrawn_by_a_later_cloud_setup(monkeypatch) -> None:
    """A long-lived process (``maxim serve``): the setup comes after the startup auto-detect."""
    import logging

    from maxim.cli_utils import configure_cloud_solo_auto_detect

    monkeypatch.setenv("MAXIM_ROLE", "solo")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    configure_cloud_solo_auto_detect(logging.getLogger("test"))
    assert __import__("os").environ.get("MAXIM_LLM_PROFILE")
    apply_cloud_setup("openai", "gpt-4o-mini", "sk-test")
    assert _large()[0] == ("cloud", "gpt-4o-mini")


def test_doctor_and_the_model_list_do_not_name_a_remembered_model_the_placement_outranks(capsys) -> None:
    from maxim.cli import _handle_list_models
    from maxim.doctor.checks import check_llm_model_active
    from maxim.runtime.lane_backends import persisted_model_in_use
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(LOCAL)
    assert persisted_model_in_use() == LOCAL
    _cloud()
    assert persisted_model_in_use() is None
    assert LOCAL not in check_llm_model_active().message
    _handle_list_models()
    active = [line for line in capsys.readouterr().out.splitlines() if "Active:" in line]
    assert active and "claude-sonnet" in active[0]


def test_a_malformed_config_stops_the_projection_before_any_restore(tmp_path) -> None:
    """The restore decides on the config the projection read; it reads none of its own (#2075 review). A config.json
    that does not load stops the projection itself, typed, so no remembered model is restored over it (D1: it used
    to log the bad file and carry on with the defaults)."""
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_loader import config_path
    from maxim.runtime.lane_backends import _apply_lane_config_to_env
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(LOCAL)
    Path(config_path()).parent.mkdir(parents=True, exist_ok=True)
    Path(config_path()).write_text("{ not json")
    with pytest.raises(ConfigurationError, match="invalid JSON"):
        _apply_lane_config_to_env(None, restore_persisted=True)


def test_a_remembered_model_does_not_outrank_the_placement_with_peer_config_disabled(monkeypatch) -> None:
    """``MAXIM_DISABLE_PEER_CONFIG`` skips the lane projection's config read, not the saved placements (#2075 delta
    review)."""
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(LOCAL)
    _cloud()
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    assert _large()[0][0] == "cloud"


def test_the_model_list_names_a_saved_cloud_lane_that_is_switched_off(capsys, monkeypatch) -> None:
    from maxim.cli import _handle_list_models

    _cloud()
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "0")
    _handle_list_models()
    (active,) = [line for line in capsys.readouterr().out.splitlines() if "Active:" in line]
    assert "mistral" not in active and "cloud" in active


def test_a_remote_url_on_another_tier_stops_naming_the_remembered_model() -> None:
    """The restore skips the remembered model when any tier has a remote URL; so does what doctor reports (#2075
    delta review)."""
    from maxim.runtime.lane_backends import persisted_model_in_use
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(LOCAL)
    assert persisted_model_in_use() == LOCAL
    set_field("lanes.medium.remote_url", LEADER)
    assert persisted_model_in_use() is None


# ─── the GPU-less default, composed with the setups above (#2075 delta round on the merge with #2088/#2095) ───

DOWN = "http://127.0.0.1:9/v1"  # nothing listens: the leader is down


def _gpu_less_start(monkeypatch, *, key: bool = False) -> None:
    """``cli.main``'s order on a GPU-less box: the cloud auto-detect, then the CPU fallback."""
    import logging

    from maxim import cli_utils
    from maxim.models.language import config
    from maxim.runtime import lane_backends

    monkeypatch.setattr(config, "configured_profile_uses_llama_cpp", lambda: False)
    monkeypatch.setattr(lane_backends, "_profile_has_local_file", lambda profile: True)
    monkeypatch.setattr("maxim.models.download.router_model_problem", lambda *a, **k: None)
    if key:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    log = logging.getLogger("test")
    cli_utils.configure_cloud_solo_auto_detect(log)
    cli_utils.configure_cpu_fallback_model(log)


def _served_with_the_leader_down(monkeypatch) -> list[str]:
    from maxim.runtime.lane_backends import build_run_router

    monkeypatch.delenv("MAXIM_SKIP_REMOTE_PROBE")
    router, _manager = build_run_router(interactive=False)
    assert router is not None, "no model at all while the leader is down"
    return [str(p.get("model")) for p in router._providers.values()]


def test_a_saved_leader_and_a_key_at_a_gpu_less_start_leave_a_model_when_the_leader_is_down(monkeypatch) -> None:
    """The auto-detect exported a cloud profile, which kept the CPU default out; the first build withdrew it for the
    saved leader. Before, nothing was left to serve while the leader was down (fails on main before this fix)."""
    from maxim.runtime.lane_backends import CPU_DEFAULT_PROFILE

    apply_mesh_setup(DOWN, MESH_KEY)
    _gpu_less_start(monkeypatch, key=True)
    assert CPU_DEFAULT_PROFILE in _served_with_the_leader_down(monkeypatch)


def test_a_leader_set_up_in_process_after_a_local_pin_leaves_a_model_when_it_is_down(monkeypatch) -> None:
    """A saved local ``llm.profile`` kept the CPU default out at the start; a leader set up later clears it (#2075).
    The default comes back, as a restart would pick it."""
    from maxim.runtime.lane_backends import CPU_DEFAULT_PROFILE, build_run_router, cpu_default_exported

    set_field("llm.profile", LOCAL)
    _gpu_less_start(monkeypatch)
    assert not cpu_default_exported()
    build_run_router(interactive=False)  # a first build with the pin
    apply_mesh_setup(DOWN, MESH_KEY)
    assert CPU_DEFAULT_PROFILE in _served_with_the_leader_down(monkeypatch)
    assert cpu_default_exported()


def test_a_cloud_placement_set_up_with_a_key_serves_on_a_gpu_less_box(monkeypatch) -> None:
    """Placement + key: the auto-detect exports no profile, so the CPU default is exported, and leaves the
    placement in place (``_outranks_cpu_default``)."""
    from maxim.runtime.lane_backends import cpu_default_exported

    _cloud()
    _gpu_less_start(monkeypatch, key=True)
    assert cpu_default_exported()
    assert _large()[0][0] == "cloud"


def test_a_remembered_model_and_a_cloud_placement_on_a_gpu_less_box_serve_the_placement(monkeypatch) -> None:
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(LOCAL)
    _cloud()
    _gpu_less_start(monkeypatch)
    assert _large()[0][0] == "cloud"


def _gpu_large(monkeypatch) -> str:
    """The large lane's first origin, built with an explicit CUDA GPU (the pre-upgrade pin needs one)."""
    from maxim.runtime import lane_backends
    from maxim.runtime.capabilities import RuntimeCapabilities
    from maxim.runtime.lane_backends import build_run_router, derive_placement

    monkeypatch.setattr(lane_backends, "_profile_has_local_file", lambda profile: True)
    monkeypatch.setattr("maxim.models.download.router_model_problem", lambda *a, **k: None)
    gpu = RuntimeCapabilities(has_gpu=True, gpu_type="cuda", vram_gb=16.0, ram_gb=32.0)
    _router, manager = build_run_router(gpu, interactive=False)
    return derive_placement(manager._configs["large"], peer_owned=manager._peer_owned)[0].origin.value


def test_a_second_build_on_a_gpu_keeps_the_cloud_placement(monkeypatch, tmp_path) -> None:
    """The first build fills util/, so the one-time pre-upgrade pin took the second build for a machine's first run
    after an upgrade and exported a local profile over the cloud placement just set up (#2075 delta round)."""
    _own_data_home(monkeypatch, tmp_path)
    _cloud()
    assert _gpu_large(monkeypatch) == "cloud"
    assert _gpu_large(monkeypatch) == "cloud"


def test_a_saved_llm_profile_survives_the_re_export_with_peer_config_disabled(monkeypatch) -> None:
    """That projection undoes the GPU-less fallback's pin without projecting ``llm.profile`` again; the re-export
    re-runs the fallback's own choice, so the saved model, not the CPU default, is exported."""
    import os

    from maxim.runtime.lane_backends import build_run_router, cpu_default_exported

    set_field("llm.profile", LOCAL)
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    _gpu_less_start(monkeypatch)
    build_run_router(interactive=False)
    assert os.environ.get("MAXIM_LLM_PROFILE") == LOCAL
    assert not cpu_default_exported()


def test_an_empty_profile_export_is_no_pin_at_a_gpu_less_start(monkeypatch) -> None:
    """The fallback and the re-export read ``MAXIM_LLM_PROFILE=""`` the same way: unset, so the default is chosen at
    the start, with its announcement, not silently at the first build."""
    from maxim.runtime.lane_backends import choose_cpu_default, cpu_default_exported

    monkeypatch.setattr("maxim.models.language.config.configured_profile_uses_llama_cpp", lambda: False)
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "")
    assert choose_cpu_default()
    assert cpu_default_exported()


def _own_data_home(monkeypatch, tmp_path) -> Path:
    """A data home of this test's own: HOME is redirected once per process, so util/ and the pre-upgrade pin's marker
    would carry over from earlier tests' builds (conftest resets the path cache after each test)."""
    from maxim.utils import paths

    home = tmp_path / "data-home"
    monkeypatch.setenv("MAXIM_DATA_HOME", str(home))
    paths._reset_caches()
    return home


def _pin_state() -> tuple[str | None, str | None, bool]:
    """(MAXIM_LLM_PROFILE, the persisted model, whether the pre-upgrade pin's marker is written)."""
    import os

    from maxim.runtime.llm_server import read_persisted_model
    from maxim.utils.paths import data_home

    marker = data_home() / "util" / "tier_pinned_at_upgrade"
    return os.environ.get("MAXIM_LLM_PROFILE"), read_persisted_model(), marker.exists()


# The pre-upgrade pin is dormant since 2026-12-30 (owner decision): it guessed an earlier version's run from util/
# having files, which this version writes too, and pinned new GPU installs to the frozen pre-upgrade model for good.


def test_a_fresh_gpu_install_is_not_pinned_by_its_own_first_build(monkeypatch, tmp_path) -> None:
    """The first build fills util/, so the second build (or run) took the machine for an upgraded one (#2075)."""
    from maxim.runtime.lane_backends import _reset_lane_env_applied

    assert not (_own_data_home(monkeypatch, tmp_path) / "util").exists()  # a fresh install
    assert _gpu_large(monkeypatch) == "local"
    _reset_lane_env_applied()  # a second process run: the projection runs again
    assert _gpu_large(monkeypatch) == "local"
    assert _pin_state() == (None, None, True)


def test_a_gpu_install_that_ran_doctor_first_is_not_pinned(monkeypatch, tmp_path) -> None:
    """``maxim doctor`` writes util/advisory_cache.json and builds no router; the first build then took the machine
    for an upgraded one (#2075 delta round 4)."""
    util = _own_data_home(monkeypatch, tmp_path) / "util"
    util.mkdir(parents=True)
    (util / "advisory_cache.json").write_text("{}")
    assert _gpu_large(monkeypatch) == "local"
    assert _pin_state() == (None, None, True)


def test_an_upgraded_machine_with_a_saved_cloud_placement_is_not_pinned(monkeypatch, tmp_path) -> None:
    """A machine that ran Maxim before, with a cloud placement set up: the pin exported a local model over it."""
    util = _own_data_home(monkeypatch, tmp_path) / "util"
    util.mkdir(parents=True)
    (util / "earlier_run.json").write_text("{}")
    _cloud()
    assert _gpu_large(monkeypatch) == "cloud"
    assert _gpu_large(monkeypatch) == "cloud"
    assert _pin_state() == (None, None, True)


def test_a_peer_yml_leader_stops_naming_the_remembered_model(monkeypatch, tmp_path) -> None:
    """The restore's projection counts the deprecated peer.yml fallback as a remote URL; so does what doctor and
    ``--list-models`` report (#2075 delta round: one test, ``_setup_outranks_local``). A cloudflared config keeps the
    peer.yml from migrating into config.json, the stale-peer.yml leader the fallback is for."""
    from maxim.runtime import role
    from maxim.peer.config import PeerConfig, write_peer_config
    from maxim.runtime.lane_backends import persisted_model_in_use
    from maxim.runtime.llm_server import write_persisted_model

    monkeypatch.setattr(role, "_cloudflared_config_exists", lambda: tmp_path / "cloudflared.yml")
    write_persisted_model(LOCAL)
    assert persisted_model_in_use() == LOCAL
    write_peer_config(PeerConfig(url=LEADER, api_key="sk-test"))  # conftest removes it after the test
    assert persisted_model_in_use() is None


def test_peer_config_disabled_names_the_remembered_model_the_build_restores(monkeypatch) -> None:
    """Under ``MAXIM_DISABLE_PEER_CONFIG`` the projection routes no lane remote, so the build restores the remembered
    model over a leader URL; doctor names it too (#2075 delta round 4: ``_resolves_remote_routing``)."""
    from maxim.runtime.lane_backends import persisted_model_in_use
    from maxim.runtime.llm_server import write_persisted_model

    write_persisted_model(LOCAL)
    set_field("lanes.large.remote_url", LEADER)
    assert persisted_model_in_use() is None
    monkeypatch.setenv("MAXIM_DISABLE_PEER_CONFIG", "1")
    assert persisted_model_in_use() == LOCAL
