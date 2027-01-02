"""Choosing a mesh leader after a cloud setup must stop sending text to the cloud provider.

The leader writers (the console's "Private & free", ``maxim peer connect``) wrote ``remote_url`` and left what outranks
it: the cloud ``placement``, a cloud ``llm.profile``, or the cloud auto-detect of the running process. These build the real router from what the setup writers save; no request
is made.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from maxim.runtime.config_writer import apply_cloud_setup, apply_mesh_setup, placement_resolvable

LEADER = "http://10.0.0.5:8099/v1"
TUNNEL = "https://leader.example.com/v1"
MESH_KEY = "mesh-key-aaaaaaaaaaaaaaaa"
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


def _saved() -> dict:
    from maxim.runtime.config_loader import config_path

    return json.loads(Path(config_path()).read_text())


def _large_origins() -> list[str]:
    """The origins the large lane would call, primary first, as the router build resolves them."""
    from maxim.runtime.lane_backends import build_run_router, derive_placement

    _router, manager = build_run_router(interactive=False)
    return [p.origin.value for p in derive_placement(manager._configs["large"], peer_owned=manager._peer_owned)]


def _cloud_providers() -> list[str]:
    from maxim.runtime.lane_backends import build_run_router

    router, _manager = build_run_router(interactive=False)
    assert router is not None
    return [
        key
        for key, cfg in router._providers.items()
        if router._provider_is_cloud(cfg) and not cfg.get("allow_local_endpoints")
    ]


@pytest.mark.parametrize("url", [LEADER, TUNNEL], ids=["lan", "tunnel"])
def test_a_leader_chosen_after_cloud_is_the_one_the_router_calls(url) -> None:
    _cloud()
    assert _large_origins() == ["cloud"]  # the state the user is leaving
    apply_mesh_setup(url, MESH_KEY)
    assert placement_resolvable()[:2] == (True, "mesh")
    assert _large_origins() == ["peer"]
    assert "claude" not in json.dumps(_saved()["lanes"])


def test_no_cloud_provider_is_left_in_the_router_after_the_switch() -> None:
    _cloud()
    apply_mesh_setup(LEADER, MESH_KEY)
    assert _cloud_providers() == []


def test_the_switch_unsets_the_cloud_switch_the_cloud_setup_turned_on(tmp_path) -> None:
    """Unset, not an explicit false: that would be the operator's off-switch."""
    first = tmp_path / "first" / "config.json"
    apply_mesh_setup(LEADER, MESH_KEY, path=first)
    fresh = json.loads(first.read_text())
    _cloud()
    apply_mesh_setup(LEADER, MESH_KEY)
    saved = _saved()
    assert set(saved["lanes"]["large"]) == set(fresh["lanes"]["large"])
    assert "enabled" not in saved.get("cloud", {})


def test_a_new_leader_replaces_a_hand_written_peer_placement() -> None:
    from dataclasses import replace

    from maxim.runtime.config_loader import LaneTierPlacement
    from maxim.runtime.config_writer import mutate_config

    old = LaneTierPlacement(origin="peer", url="http://10.0.0.9:8099/v1", model="old-leader")

    def pin(cfg):
        return replace(cfg, lanes=replace(cfg.lanes, large=replace(cfg.lanes.large, placement=(old,))))

    mutate_config(pin, assigned=frozenset({"lanes.large.placement"}))
    apply_mesh_setup(LEADER, MESH_KEY)
    assert "placement" not in _saved()["lanes"]["large"]
    assert placement_resolvable()[2].endswith(LEADER)


def test_a_cloud_switch_the_setup_did_not_turn_on_is_kept() -> None:
    from maxim.runtime.config_writer import set_field

    set_field("cloud.enabled", "true")
    apply_mesh_setup(LEADER, MESH_KEY)
    assert _saved()["cloud"]["enabled"] is True


def test_cloud_chosen_after_a_leader_is_the_one_the_router_calls() -> None:
    apply_mesh_setup(LEADER, MESH_KEY)
    _cloud()
    assert placement_resolvable()[:2] == (True, "cloud")
    assert _large_origins() == ["cloud"]


def test_a_cloud_model_saved_by_an_earlier_llm_flag_does_not_outrank_the_leader() -> None:
    """``--llm claude-sonnet`` saves the model per role; a leader set up again must still be the one called."""
    from maxim.runtime.llm_server import read_persisted_model, write_persisted_model

    apply_mesh_setup(LEADER, MESH_KEY)
    write_persisted_model("claude-sonnet")
    apply_mesh_setup(LEADER, MESH_KEY)
    assert read_persisted_model() == "claude-sonnet"  # still saved, so the leader wins over it
    assert _large_origins() == ["peer"]
    assert _cloud_providers() == []


def test_switching_back_and_forth_follows_the_last_choice() -> None:
    for _ in range(2):
        _cloud()
        assert _large_origins() == ["cloud"]
        apply_mesh_setup(LEADER, MESH_KEY)
        assert _large_origins() == ["peer"]


# ── a config an older release already left in this state ────────────────────────────────────────────────


def _already_affected() -> None:
    """What cloud then leader left before the fix; leader then cloud writes the same file."""
    apply_mesh_setup(LEADER, MESH_KEY)
    _cloud()


def test_the_router_build_says_the_cloud_model_overrides_the_leader(caplog) -> None:
    _already_affected()
    with caplog.at_level(logging.WARNING):
        _large_origins()
    (line,) = {r.getMessage() for r in caplog.records if "configured leader" in r.getMessage()}
    assert "claude-sonnet" in line and "cloud provider" in line
    assert "sk-ant-test" not in line and MESH_KEY not in line and "10.0.0.5" not in line


def test_no_warning_once_the_leader_is_set_up_again(caplog) -> None:
    _already_affected()
    apply_mesh_setup(LEADER, MESH_KEY)
    with caplog.at_level(logging.WARNING):
        assert _large_origins() == ["peer"]
    assert not [r for r in caplog.records if "configured leader" in r.getMessage()]


def test_doctor_says_text_goes_to_the_cloud_provider() -> None:
    from maxim.doctor.checks import _lane_placement_rows
    from maxim.runtime.config_loader import load_config

    _already_affected()
    (row,) = [r for r in _lane_placement_rows(load_config()) if r.status == "warn"]
    assert "cloud provider" in row.message and "claude-sonnet" in row.message
    assert "again" in row.fix


def _peer_connect() -> None:
    from maxim.peer.cli import _write_lane_to_config_json

    _write_lane_to_config_json(LEADER, MESH_KEY, None, False)


@pytest.mark.parametrize("choose", [lambda: apply_mesh_setup(LEADER, MESH_KEY), _peer_connect], ids=["console", "cli"])
class TestBothLeaderWriters:
    def test_a_leader_replaces_the_cloud_setup(self, choose) -> None:
        _cloud()
        choose()
        assert _large_origins() == ["peer"]
        assert _cloud_providers() == []

    def test_an_explicit_cloud_off_switch_is_kept(self, choose) -> None:
        from maxim.runtime.config_writer import set_field

        _cloud()
        set_field("cloud.enabled", "false")
        choose()
        assert _saved()["cloud"]["enabled"] is False

    @pytest.mark.parametrize("profile", ["claude-sonnet", "claude-sonnet-4-6"])
    def test_a_cloud_model_set_by_hand_is_replaced(self, choose, profile) -> None:
        from maxim.runtime.config_writer import set_field

        for name, value in (("cloud.enabled", "true"), ("llm.enabled", "true"), ("llm.profile", profile)):
            set_field(name, value)
        choose()
        saved = _saved()
        assert "profile" not in saved["llm"] and "enabled" not in saved.get("cloud", {})
        assert _large_origins() == ["peer"]
        assert _cloud_providers() == []

    def test_a_local_model_is_replaced_too(self, choose) -> None:
        """A local ``llm.profile`` goes before the leader's URL, so the leader chosen last never answered (#2075,
        owner decision 2026-12-30: the latest choice wins, as a cloud setup clears it)."""
        from maxim.runtime.config_writer import set_field

        set_field("llm.profile", "mistral-7b-instruct-v0.2")
        choose()
        assert "profile" not in _saved().get("llm", {})
        assert _large_origins() == ["peer"]

    def test_a_cloud_entry_behind_another_one_is_cleared_with_its_switch(self, choose) -> None:
        _place("peer", "cloud")
        choose()
        assert "placement" not in _saved()["lanes"]["large"] and "enabled" not in _saved().get("cloud", {})

    @pytest.mark.parametrize("key", ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"])
    def test_a_running_process_drops_its_cloud_auto_detect(self, choose, key, monkeypatch) -> None:
        import os

        from maxim.cli_utils import configure_cloud_solo_auto_detect

        monkeypatch.setenv("MAXIM_ROLE", "solo")
        monkeypatch.setenv(key, "sk-test")
        exported = ("MAXIM_LLM_PROFILE", "MAXIM_LLM_CLOUD_ENABLED", "MAXIM_LLM_ENABLED")
        configure_cloud_solo_auto_detect(logging.getLogger("test"))
        assert all(os.environ.get(name) for name in exported)
        _cloud()
        assert _large_origins() != ["peer"]
        assert not os.environ.get(
            "MAXIM_LLM_PROFILE"
        )  # the placement withdraws its profile, which outranked it (#2075)
        choose()
        assert _large_origins() == ["peer"]
        assert _cloud_providers() == []
        assert _saved()["role"] == "peer"
        assert os.environ["MAXIM_MAX_CLOUD_LANES"] == "1"  # the leader's own, projected after the withdrawal
        assert os.environ["MAXIM_LLM_REDACTION_POLICY"] == "standard"  # a limit stays
        assert not os.environ.get("MAXIM_LLM_PROFILE") and not os.environ.get("MAXIM_LLM_CLOUD_ENABLED")


def test_peer_connect_saves_the_model_it_was_given() -> None:
    from maxim.peer.cli import _write_lane_to_config_json

    _write_lane_to_config_json(LEADER, MESH_KEY, "leader-model", False)
    assert _saved()["lanes"]["large"]["remote_model"] == "leader-model"


def test_a_model_the_operator_exported_is_not_withdrawn(monkeypatch) -> None:
    import os

    from maxim.cli_utils import configure_cloud_solo_auto_detect

    monkeypatch.setenv("MAXIM_ROLE", "solo")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    configure_cloud_solo_auto_detect(logging.getLogger("test"))
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "gpt-4o")
    apply_mesh_setup(LEADER, MESH_KEY)
    _large_origins()
    assert os.environ["MAXIM_LLM_PROFILE"] == "gpt-4o"


# ── when the warning is right, and when it is not ───────────────────────────────────────────────────────


def _place(*origins: str, tier: str = "large") -> None:
    from dataclasses import replace

    from maxim.runtime.config_loader import LaneTierPlacement
    from maxim.runtime.config_writer import mutate_config

    entries = {
        "peer": LaneTierPlacement(origin="peer", url="http://10.0.0.9:8099/v1", model="old-leader"),
        "cloud": LaneTierPlacement(origin="cloud", model="claude-sonnet"),
    }

    def pin(cfg):
        lane = replace(getattr(cfg.lanes, tier), placement=tuple(entries[o] for o in origins))
        return replace(cfg, lanes=replace(cfg.lanes, **{tier: lane}), cloud=replace(cfg.cloud, enabled=True))

    mutate_config(pin, assigned=frozenset({f"lanes.{tier}.placement", "cloud.enabled"}))


def _reports(caplog) -> tuple[bool, bool]:
    """Whether the router build and the doctor each say the cloud model is used instead of the leader."""
    from maxim.doctor.checks import _lane_placement_rows
    from maxim.runtime.config_loader import load_config

    from maxim.runtime.lane_backends import build_run_router

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        build_run_router(interactive=False)
    logged = any("configured leader" in r.getMessage() for r in caplog.records)
    return logged, any("configured leader" in row.message for row in _lane_placement_rows(load_config()))


def test_a_leader_from_the_environment_is_reported_too(caplog, monkeypatch) -> None:
    _cloud()
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", LEADER)
    assert _reports(caplog) == (True, True)


@pytest.mark.parametrize("profile", ["claude-sonnet", "claude-sonnet-4-6"])
def test_a_cloud_model_set_by_hand_beside_a_leader_is_reported(caplog, capsys, profile) -> None:
    """What an older release left when a leader was chosen over ``cloud.enabled`` and a cloud ``llm.profile``."""
    from maxim.peer.cli import _cmd_show
    from maxim.runtime.config_writer import set_field

    apply_mesh_setup(LEADER, MESH_KEY)
    set_field("llm.enabled", "true")  # a cloud setup leaves this on; with the LLM off nothing is sent
    set_field("llm.profile", profile)
    assert _reports(caplog) == (False, False)  # the cloud is not open
    set_field("cloud.enabled", "true")
    assert _reports(caplog) == (True, True)
    _cmd_show()
    assert f"cloud provider ({profile})" in capsys.readouterr().out
    apply_mesh_setup(LEADER, MESH_KEY)
    assert _reports(caplog) == (False, False)


def test_the_report_is_there_when_the_leader_is_down(caplog, monkeypatch) -> None:
    from maxim.runtime.config_writer import set_field

    apply_mesh_setup("http://127.0.0.1:9/v1", MESH_KEY)  # nothing listens there
    set_field("llm.enabled", "true")
    set_field("llm.profile", "claude-sonnet-4-6")
    set_field("cloud.enabled", "true")
    monkeypatch.delenv("MAXIM_SKIP_REMOTE_PROBE")
    assert _reports(caplog) == (True, True)


def test_no_report_without_a_leader(caplog) -> None:
    _cloud()
    assert _reports(caplog) == (False, False)


def test_no_report_with_the_cloud_switched_off(caplog) -> None:
    from maxim.runtime.config_writer import set_field

    _already_affected()
    set_field("cloud.enabled", "false")
    assert _reports(caplog) == (False, False)


def test_no_report_for_a_leader_with_a_cloud_fallback(caplog) -> None:
    apply_mesh_setup(LEADER, MESH_KEY)
    _place("peer", "cloud")
    assert _reports(caplog) == (False, False)


def test_no_report_for_a_lane_no_call_uses(caplog) -> None:
    from maxim.runtime.config_writer import set_field

    _place("cloud", tier="medium")
    set_field("lanes.medium.remote_url", LEADER)
    assert _reports(caplog) == (False, False)


def test_no_log_line_when_a_local_model_was_asked_for(caplog, monkeypatch) -> None:
    _already_affected()
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "mistral-7b-instruct-v0.2")
    assert _reports(caplog)[0] is False


def test_doctor_prints_no_credential_from_a_placement_url() -> None:
    from dataclasses import replace

    from maxim.doctor.checks import _lane_placement_rows
    from maxim.runtime.config_loader import LaneTierPlacement, load_config

    _already_affected()
    entry = LaneTierPlacement(origin="cloud", url="https://user:tok3n@api.example.com/v1?key=SECRET")
    cfg = load_config()
    cfg = replace(cfg, lanes=replace(cfg.lanes, large=replace(cfg.lanes.large, placement=(entry,))))
    text = " ".join(f"{r.message} {r.fix}" for r in _lane_placement_rows(cfg))
    assert "tok3n" not in text and "SECRET" not in text


def test_peer_show_says_the_leader_is_not_used(capsys) -> None:
    from maxim.peer.cli import _cmd_show

    _already_affected()
    _cmd_show()
    assert "cloud provider (claude-sonnet)" in capsys.readouterr().out
    apply_mesh_setup(LEADER, MESH_KEY)
    _cmd_show()
    assert "cloud provider" not in capsys.readouterr().out
