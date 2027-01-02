"""The report that a cloud model can be used although a leader is configured, compared with the router really built.

Each case saves settings beside a leader where nothing listens, builds the run's router, and asks whether a cloud
provider is in it. The router's warning, ``maxim doctor`` and ``maxim peer show`` must say so in exactly those cases.
No request is made.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from maxim.runtime.config_writer import apply_mesh_setup, set_field
from tests.unit.test_mesh_setup_over_cloud import _ENV, MESH_KEY

DOWN = "http://127.0.0.1:9/v1"  # nothing listens there
CLOUD, LOCAL = "claude-sonnet", "mistral-7b-instruct-v0.2"
OPEN = {"enabled": True, "cloud_enabled": True}
CUSTOM = {"mine": {"cloud": True, "provider": "anthropic", "model": "claude-sonnet-4-6"}}
PROVIDERS = {"a": {"type": "anthropic", "model": "claude-sonnet-4-6"}}
SELF_HOSTED = {
    "a": {"type": "openai_compatible", "model": "m", "base_url": "http://127.0.0.1:9/v1", "allow_local_endpoints": True}
}
HARDWARE = {
    "none": (False, None, 0.0, 16.0),
    "cuda": (True, "cuda", 16.0, 32.0),
    "mps": (True, "mps", 16.0, 32.0),
}


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    from maxim.models.language import config
    from maxim.runtime import capabilities, lane_backends

    for name in (*_ENV, "MAXIM_SKIP_REMOTE_PROBE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAXIM_LLM_CONFIG", str(tmp_path / "llm.json"))
    monkeypatch.setenv("MAXIM_AUTO_SPAWN_LLM_SERVER", "0")
    monkeypatch.setattr(capabilities, "detect_compute_resources", lambda *a, **k: HARDWARE["none"])
    monkeypatch.setattr(config, "missing_backend_dependency", lambda backend: None)
    # A local model counts as downloaded, so a GPU machine builds its router instead of asking for one.
    monkeypatch.setattr(lane_backends, "_profile_has_local_file", lambda profile: True)
    monkeypatch.setattr("maxim.models.download.router_model_problem", lambda *a, **k: None)


def _hardware(monkeypatch, name: str) -> None:
    from maxim.runtime import capabilities

    monkeypatch.setattr(capabilities, "detect_compute_resources", lambda *a, **k: HARDWARE[name])


def _llm_json(**fields) -> None:
    Path(os.environ["MAXIM_LLM_CONFIG"]).write_text(json.dumps(fields))


def _reaches_cloud() -> bool:
    """Whether the router really built for this run can call a cloud provider."""
    from maxim.runtime.lane_backends import build_run_router

    router, _manager = build_run_router(interactive=False)
    if router is None or not router.enabled() or not router.cfg.cloud_enabled:
        return False
    return any(router._sends_to_cloud(router._providers[key]) for key in router._provider_order())


def _doctor_rows() -> list:
    from maxim.doctor.checks import _lane_placement_rows
    from maxim.runtime.config_loader import load_config

    return [row for row in _lane_placement_rows(load_config()) if "configured leader" in row.message]


def _shown(capsys) -> str:
    from maxim.peer.cli import _cmd_show

    capsys.readouterr()
    _cmd_show()
    return capsys.readouterr().out


def _said(caplog, capsys) -> tuple[bool, bool, bool]:
    """Whether doctor, ``peer show`` and the router build say so. Doctor and ``peer show`` run first, as a fresh process
    does: a router build exports config.json to the environment."""
    doctor = bool(_doctor_rows())
    show = "cloud provider" in _shown(capsys)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _reaches_cloud()
    return doctor, show, any("configured leader" in r.getMessage() for r in caplog.records)


def _place(*origins: str) -> None:
    from dataclasses import replace

    from maxim.runtime.config_loader import LaneTierPlacement
    from maxim.runtime.config_writer import mutate_config

    entries = {
        "peer": LaneTierPlacement(origin="peer", url=DOWN, model="old-leader"),
        "cloud": LaneTierPlacement(origin="cloud", model="claude-haiku"),
    }

    def pin(cfg):
        large = replace(cfg.lanes.large, placement=tuple(entries[o] for o in origins))
        return replace(cfg, lanes=replace(cfg.lanes, large=large))

    mutate_config(pin, assigned=frozenset({"lanes.large.placement"}))


# config.json fields ("placement" is a saved cloud placement), llm.json, and whether a cloud provider is reached without a GPU
CASES = {
    "llm.json names the model": ({}, {**OPEN, "profile": CLOUD}, True),
    "llm.json names it as model": ({}, {**OPEN, "model": CLOUD}, True),
    "profile wins over model": ({}, {**OPEN, "profile": LOCAL, "model": CLOUD}, False),
    "llm.json profile of its own": ({}, {**OPEN, "profile": "mine", "profiles": CUSTOM}, True),
    "llm.json tiers": ({}, {**OPEN, "tiers": {"large": {"model_profile": "claude-sonnet-4-6"}}}, True),
    "llm.json providers": ({}, {**OPEN, "providers": PROVIDERS}, True),
    "a self-hosted provider": ({}, {**OPEN, "providers": SELF_HOSTED}, False),
    "a cloud provider after a local one": ({}, {**OPEN, "providers": {**SELF_HOSTED, "b": PROVIDERS["a"]}}, True),
    "a provider named by backend": ({}, {**OPEN, "providers": {"a": {"backend": "anthropic", "model": "m"}}}, True),
    "a cloud provider left out of the priority": (
        {},
        {
            **OPEN,
            "providers": {**SELF_HOSTED, "b": PROVIDERS["a"]},
            "routing": {"provider_priority": ["a"]},
        },
        False,
    ),
    "a cloud provider in the priority": (
        {},
        {**OPEN, "providers": {**SELF_HOSTED, "b": PROVIDERS["a"]}, "routing": {"provider_priority": ["b"]}},
        True,
    ),
    "providers beside a local model": ({"llm.profile": LOCAL}, {**OPEN, "providers": PROVIDERS}, True),
    "a cloud provider for every model": ({}, {**OPEN, "provider": "anthropic"}, True),
    "a local backend in config.json": ({"llm.backend": "llama_cpp"}, {**OPEN, "provider": "anthropic"}, False),
    "config.json opens the cloud": ({"cloud.enabled": "true"}, {"enabled": True, "profile": CLOUD}, True),
    "config.json names the model": ({"llm.profile": CLOUD}, OPEN, True),
    "config.json names it in full": ({"llm.profile": "claude-sonnet-4-6"}, OPEN, True),
    "config.json names llm.json's own": ({"llm.profile": "mine"}, {**OPEN, "profiles": CUSTOM}, True),
    "both files name one": ({"llm.profile": CLOUD}, {**OPEN, "profile": "claude-opus"}, True),
    "a local model in config.json": ({"llm.profile": LOCAL}, {**OPEN, "profile": CLOUD}, False),
    "a local model in llm.json": ({}, {**OPEN, "profile": LOCAL}, False),
    "no model anywhere": ({}, OPEN, False),
    "cloud not opened": ({}, {"enabled": True, "profile": CLOUD}, False),
    "cloud_enabled as text": ({}, {"enabled": True, "profile": CLOUD, "cloud_enabled": "false"}, False),
    "cloud switched off": ({"cloud.enabled": "false"}, {**OPEN, "profile": CLOUD}, False),
    "llm.json switches the LLM off": ({}, {**OPEN, "enabled": False, "profile": CLOUD}, None),
    "llm.json does not say enabled": ({}, {"cloud_enabled": True, "profile": CLOUD}, None),
    "a placement": ({"placement": "cloud", "cloud.enabled": "true"}, {"enabled": True}, True),
    "a placement, no switch": ({"placement": "cloud"}, {}, True),
    "a placement, cloud off": ({"placement": "cloud", "cloud.enabled": "false"}, OPEN, False),
    "a placement, LLM off": ({"placement": "cloud", "llm.enabled": "false"}, OPEN, False),
    "a placement, LLM off in llm.json": ({"placement": "cloud"}, {**OPEN, "enabled": False}, False),
    "a placement and a local model": ({"placement": "cloud", "llm.profile": LOCAL}, OPEN, False),
    "a placement and a cloud model": ({"placement": "cloud", "llm.profile": CLOUD}, OPEN, True),
    "a placement and its full name": ({"placement": "cloud", "llm.profile": "claude-sonnet-4-6"}, OPEN, True),
    # the short name with no switch: the router keeps the placement (``profile_cloud_flag`` since #2075), so must this
    "a placement and its short name, no switch": (
        {"placement": "cloud", "llm.profile": CLOUD},
        {"enabled": True},
        True,
    ),
    "config.json switches the LLM off": ({"llm.enabled": "false"}, {**OPEN, "profile": CLOUD}, False),
}


@pytest.mark.parametrize("hardware", list(HARDWARE))
@pytest.mark.parametrize("case", list(CASES))
def test_it_is_said_exactly_when_the_router_reaches_a_cloud(case, hardware, monkeypatch, caplog, capsys) -> None:
    settings, llm_json, expected = CASES[case]
    apply_mesh_setup(DOWN, MESH_KEY)
    for name, value in settings.items():
        if name == "placement":
            _place(value)
        else:
            set_field(name, value)
    _llm_json(**llm_json)
    _hardware(monkeypatch, hardware)
    said = _said(caplog, capsys)
    reached = _reaches_cloud()
    if hardware == "none" and expected is not None:
        assert reached is expected  # the case is what its name says
    assert said == (reached, reached, reached)


@pytest.mark.parametrize("case", [c for c in CASES if c != "llm.json tiers"])  # that build refuses beside the default
def test_the_no_gpu_default_does_not_silence_the_report(case, caplog) -> None:
    """The robot runtime exports a small model on a machine with no GPU. Nobody chose it, so the build says that a
    cloud provider can be used in exactly the cases where one is."""
    from maxim.runtime.lane_backends import apply_llm_profile_pin, cpu_default_exported, export_cpu_default_profile

    settings, llm_json, _expected = CASES[case]
    apply_mesh_setup(DOWN, MESH_KEY)
    for name, value in settings.items():
        if name == "placement":
            _place(value)
        else:
            set_field(name, value)
    _llm_json(**llm_json)
    if not apply_llm_profile_pin():
        export_cpu_default_profile()
    assert cpu_default_exported() is ("llm.profile" not in settings)
    with caplog.at_level(logging.WARNING):
        reached = _reaches_cloud()
    said = [r.getMessage() for r in caplog.records if "configured leader" in r.getMessage()]
    assert bool(said) is reached, said


def _on_a_no_gpu_robot(caplog) -> tuple[list[str], list[str]]:
    """The provider types the router uses, in order, and the warnings of a build beside the default model of a machine with no GPU."""
    from maxim.runtime.lane_backends import build_run_router, export_cpu_default_profile

    export_cpu_default_profile()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        router, _manager = build_run_router(interactive=False)
    assert router is not None
    return [router._providers[key]["type"] for key in router._provider_order()], [
        r.getMessage() for r in caplog.records
    ]


@pytest.mark.parametrize("origins", [("peer",), ("peer", "cloud")], ids=["leader", "leader, then a cloud fallback"])
def test_no_alarm_when_the_no_gpu_default_leaves_the_leader_first(origins, caplog) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    _place(*origins)
    _llm_json(**OPEN, providers=PROVIDERS)
    types, said = _on_a_no_gpu_robot(caplog)
    assert len(types) == len(origins) and types[0] == "maxim_peer"
    assert not [m for m in said if "configured leader" in m]


def test_a_leftover_cloud_placement_and_an_llm_json_provider_tell_one_story(caplog) -> None:
    """Beside the no-GPU default llm.json's provider answers. Neither message may say that a model runs here, and the
    advice must end with the leader first, not with no model at all."""
    apply_mesh_setup(DOWN, MESH_KEY)
    _place("cloud")
    _llm_json(**OPEN, providers=PROVIDERS)
    types, said = _on_a_no_gpu_robot(caplog)
    assert types == ["anthropic"]
    (both,) = [m for m in said if "cannot tell which you chose last" in m]
    (cloud,) = [m for m in said if "instead of the configured leader" in m]
    assert "neither comes first" in both and "on this machine" not in both
    assert "set the leader up again" in cloud
    apply_mesh_setup(DOWN, MESH_KEY)
    types, said = _on_a_no_gpu_robot(caplog)
    assert not [m for m in said if "cannot tell which you chose last" in m]
    assert [m for m in said if "turn cloud models off" in m]  # the leader is down here, so llm.json's still answers


@pytest.mark.parametrize("exported", [None, "1"])
@pytest.mark.parametrize("saved", [None, CLOUD], ids=["llm.json", "both files"])
def test_following_the_advice_ends_the_cloud_use(saved, exported, monkeypatch, caplog, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    if saved:
        set_field("llm.profile", saved)
    _llm_json(**OPEN, profile="claude-opus")
    if exported:
        monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", exported)
    if saved:
        (row,) = _doctor_rows()
        assert "config.json names" in row.message and "maxim peer connect" in row.fix
        assert "run maxim doctor again" in row.fix  # one step is not enough here, and it says so
        assert "maxim peer connect" in _shown(capsys)
        apply_mesh_setup(DOWN, MESH_KEY)
    (row,) = _doctor_rows()
    assert "llm.json names" in row.message and "claude-opus" in row.message
    assert "maxim config set cloud.enabled false" in row.fix and "peer connect" not in row.fix
    assert ("unset MAXIM_LLM_CLOUD_ENABLED" in row.fix) is bool(exported)
    assert row.fix.split("leader, ", 1)[1] in _shown(capsys)
    monkeypatch.delenv("MAXIM_LLM_CLOUD_ENABLED", raising=False)
    set_field("cloud.enabled", "false")
    assert not _reaches_cloud()
    assert _said(caplog, capsys) == (False, False, False)


def test_one_step_is_advised_when_one_step_is_enough() -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    set_field("llm.profile", CLOUD)
    set_field("cloud.enabled", "true")
    set_field("llm.enabled", "true")
    (row,) = _doctor_rows()
    assert "doctor again" not in row.fix


@pytest.mark.parametrize("exported", [CLOUD, LOCAL])
def test_a_model_exported_for_this_run_is_not_reported(exported, monkeypatch, caplog, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN, profile="claude-opus")
    monkeypatch.setenv("MAXIM_LLM_PROFILE", exported)
    assert _said(caplog, capsys) == (False, False, False)


def test_a_saved_fallback_behind_the_leader_is_not_reported(caplog, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    _place("peer", "cloud")
    set_field("cloud.enabled", "true")
    _llm_json(enabled=True)
    assert _said(caplog, capsys) == (False, False, False)


def test_a_cloud_key_in_the_environment_does_not_silence_the_report(monkeypatch, caplog, capsys) -> None:
    """The CLI's auto-detect exports a cloud model although config.json names a leader; it is not the operator's."""
    from maxim.cli_utils import configure_cloud_solo_auto_detect

    set_field("lanes.large.remote_url", DOWN)  # by hand: the role stays solo
    _llm_json(**OPEN, profile="claude-opus")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    configure_cloud_solo_auto_detect(logging.getLogger("test"))
    assert os.environ["MAXIM_LLM_PROFILE"] and os.environ["MAXIM_LLM_CLOUD_ENABLED"] == "1"
    (row,) = _doctor_rows()
    assert "claude-opus" in row.message and "unset" not in row.fix
    assert _said(caplog, capsys) == (True, True, True)


def test_a_config_change_is_seen_before_the_next_build(capsys) -> None:
    """A build exports config.json; ``/api/diagnose`` in the same process must not take that for the operator's."""
    apply_mesh_setup(DOWN, MESH_KEY)
    set_field("llm.profile", CLOUD)
    _llm_json(**OPEN)
    assert _reaches_cloud() and os.environ["MAXIM_LLM_PROFILE"] == CLOUD
    set_field("llm.profile", "claude-opus")
    (row,) = _doctor_rows()
    assert "claude-opus" in row.message
    _llm_json(**OPEN, profile="claude-haiku")
    apply_mesh_setup(DOWN, MESH_KEY)
    (row,) = _doctor_rows()
    assert "claude-haiku" in row.message
    set_field("llm.enabled", "false")
    assert _doctor_rows() == []


def _flags(monkeypatch, *argv: str) -> None:
    """Export what the CLI exports for ``--cloud-lane`` / ``--cloud-fallback`` (cli_utils)."""
    name = {"--cloud-lane": "MAXIM_CLOUD_LANE_LARGE_MODEL", "--cloud-fallback": "MAXIM_CLOUD_FALLBACK_MODEL"}[argv[0]]
    monkeypatch.setenv(name, "claude-haiku-4-5-20251001")
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "1")
    monkeypatch.setenv("MAXIM_MAX_CLOUD_LANES", "1")


def test_a_cloud_lane_for_this_run_is_not_reported(monkeypatch, caplog, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(enabled=True, cloud_enabled=False, profile="claude-opus")
    _flags(monkeypatch, "--cloud-lane")
    assert _said(caplog, capsys) == (False, False, False)


def test_a_cloud_fallback_flag_is_named_as_what_opened_the_cloud(monkeypatch, caplog, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(enabled=True, cloud_enabled=False, profile="claude-opus")
    _flags(monkeypatch, "--cloud-fallback")
    assert _said(caplog, capsys)[2] is True
    assert "leave out --cloud-fallback" in caplog.text and "unset" not in caplog.text


@pytest.mark.parametrize("spelled", ["y", "t", "maybe", " "])
def test_an_unusual_spelling_of_the_llm_switch_does_not_silence_it(spelled, monkeypatch, caplog, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN, profile=CLOUD)
    monkeypatch.setenv("MAXIM_LLM_ENABLED", spelled)
    assert _reaches_cloud()
    assert _said(caplog, capsys) == (True, True, True)


def test_an_exported_cloud_backend_does_not_silence_it(monkeypatch, caplog, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN)
    monkeypatch.setenv("MAXIM_LLM_BACKEND", "anthropic")
    assert _reaches_cloud()
    assert _said(caplog, capsys) == (True, True, True)


def test_a_backend_removed_from_config_json_is_not_read_from_the_last_build() -> None:
    from maxim.runtime.config_writer import unset_field

    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN, provider="anthropic")
    set_field("llm.backend", "llama_cpp")
    assert not _reaches_cloud() and os.environ["MAXIM_LLM_BACKEND"] == "llama_cpp"
    unset_field("llm.backend")
    assert len(_doctor_rows()) == 1
    assert _reaches_cloud()


@pytest.mark.parametrize("hardware", ["cuda", "mps"])
def test_a_cleared_model_is_not_read_from_the_last_build(hardware, monkeypatch, caplog, capsys) -> None:
    from maxim.runtime.config_writer import unset_field

    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN)
    set_field("llm.profile", CLOUD)
    _hardware(monkeypatch, hardware)
    assert _reaches_cloud() and os.environ["MAXIM_LLM_PROFILE"] == CLOUD
    assert len(_doctor_rows()) == 1
    unset_field("llm.profile")
    assert _said(caplog, capsys) == (False, False, False)
    assert not _reaches_cloud()


def test_an_exported_switch_is_mentioned_when_setting_up_again_is_not_enough(monkeypatch) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    set_field("llm.profile", CLOUD)
    _llm_json(enabled=True)
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "1")
    (row,) = _doctor_rows()
    assert "maxim peer connect" in row.fix and "doctor again" in row.fix


def test_a_failure_in_the_check_does_not_stop_the_build(monkeypatch) -> None:
    from maxim.runtime import lane_models
    from maxim.runtime.lane_backends import build_run_router

    def fails(*a, **k):
        raise RuntimeError("detection failed")

    apply_mesh_setup("http://127.0.0.1:9/v1", MESH_KEY)
    _llm_json(**OPEN, profile=CLOUD)
    monkeypatch.setattr(lane_models, "detect_tiers", fails)
    build_run_router(interactive=False)
    assert _doctor_rows() == []


@pytest.mark.parametrize("saved", [None, CLOUD], ids=["llm.json", "config.json"])
def test_a_broken_profiles_file_does_not_stop_doctor_or_peer_show(saved, monkeypatch, capsys) -> None:
    from maxim.exceptions import UserProfilesInvalid
    from maxim.models.language import config
    from maxim.runtime.config_loader import load_config
    from maxim.runtime.leader_report import cloud_model_over_leader

    def broken(*a, **k):
        raise UserProfilesInvalid("profiles.yml cannot be loaded")

    apply_mesh_setup(DOWN, MESH_KEY)
    if saved:
        set_field("llm.profile", saved)
    _llm_json(**OPEN, profile=CLOUD)
    monkeypatch.setattr(config, "_ensure_user_profiles", broken)
    with pytest.raises(UserProfilesInvalid):  # the file really is read on this path
        cloud_model_over_leader(load_config())
    assert _doctor_rows() == []
    assert DOWN in _shown(capsys)


@pytest.mark.parametrize("content", ["[]", "{", json.dumps({**OPEN, "profile": {"a": 1}}), json.dumps({"profile": 7})])
def test_an_odd_llm_json_neither_raises_nor_reports(content, capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    Path(os.environ["MAXIM_LLM_CONFIG"]).write_text(content)
    assert _doctor_rows() == []
    assert "cloud provider" not in _shown(capsys)


def test_an_unknown_prompt_style_does_not_silence_it(monkeypatch) -> None:
    """Its own check refuses the run (#2097); this report must still name the cloud model."""
    from maxim.runtime.config_loader import load_config
    from maxim.runtime.leader_report import cloud_report

    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN, profile=CLOUD)
    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "llama3")
    assert cloud_report(load_config()) is not None


def test_the_machine_the_build_was_given_decides(caplog) -> None:
    from maxim.runtime.capabilities import RuntimeCapabilities
    from maxim.runtime.config_loader import load_config
    from maxim.runtime.leader_report import cloud_model_over_leader

    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN, profile=CLOUD)
    has_gpu, gpu_type, vram_gb, ram_gb = HARDWARE["cuda"]
    given = RuntimeCapabilities(has_gpu=has_gpu, gpu_type=gpu_type, vram_gb=vram_gb, ram_gb=ram_gb)
    assert cloud_model_over_leader(load_config()) is not None
    assert cloud_model_over_leader(load_config(), given) is None


def test_no_address_from_a_placement_is_printed(capsys) -> None:
    from dataclasses import replace

    from maxim.runtime.config_loader import LaneTierPlacement, load_config
    from maxim.runtime.leader_report import cloud_report

    apply_mesh_setup(DOWN, MESH_KEY)
    _llm_json(**OPEN)
    config = load_config()
    for model in ("https://user:tok3n@api.example.com/v1", None):
        entry = LaneTierPlacement(origin="cloud", model=model, url="https://user:tok3n@api.example.com/v1")
        large = replace(config.lanes.large, placement=(entry,))
        found = cloud_report(replace(config, lanes=replace(config.lanes, large=large)))
        assert found is not None and found.model == "model not named"


@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-sonnet-4@20250514", "qwen2.5:14b"])
def test_a_model_name_is_printed(model) -> None:
    from maxim.runtime.leader_report import printable_model

    assert printable_model(model) == model


@pytest.mark.parametrize("address", ["https://user:SECRET@host/v1", "user:SECRET@host/v1", "", None])
def test_an_address_in_place_of_a_model_name_is_not_printed(address) -> None:
    from maxim.runtime.leader_report import printable_model

    assert printable_model(address) == "model not named"


def test_no_address_or_key_from_a_provider_is_printed(capsys) -> None:
    apply_mesh_setup(DOWN, MESH_KEY)
    provider = {
        "type": "openai",
        "model": "https://user:tok3n@api.example.com/v1",
        "base_url": "https://user:tok3n@api.example.com/v1",
        "api_key": "SECRET",
    }
    _llm_json(**OPEN, providers={"a": provider})
    (row,) = _doctor_rows()
    text = f"{row.message} {row.fix} {_shown(capsys)}"
    assert "model not named" in text and "tok3n" not in text and "SECRET" not in text
