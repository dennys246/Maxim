"""A cloud model set up after a local one must be the model that answers, and ``placement_resolvable`` must name the
model that really runs (#2075, #2046).

These build the real router from what the setup writers save; no request is made."""

from __future__ import annotations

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


def test_a_cloud_llm_profile_is_kept_by_the_cloud_setup() -> None:
    from maxim.runtime.config_loader import load_config

    set_field("llm.profile", "claude-haiku")
    _cloud()
    assert load_config().llm.profile == "claude-haiku"


def test_a_local_llm_profile_kept_by_a_leader_setup_is_reported() -> None:
    """A leader setup keeps a local ``llm.profile`` (``test_mesh_setup_over_cloud``), which then goes first: the answer
    names it rather than the leader."""
    set_field("llm.profile", LOCAL)
    apply_mesh_setup(LEADER, MESH_KEY)
    assert _large()[0][0] == "local"
    assert placement_resolvable()[:2] == (True, "local")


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
