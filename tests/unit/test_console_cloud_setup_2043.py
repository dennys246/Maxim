"""#2043: a cloud model saved by the console's setup, or named with ``--llm``, is a router that can dispatch.

The setup wrote a cloud placement and reported success, but every turn made no provider call: the LLM stayed disabled,
cloud dispatch had no redaction policy, the default ``llm.backend=llama_cpp`` was exported over the cloud profile's own
backend, and the spend cap never left config.json. These build the real router from what the wizard's writer saves; no
request is made.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from maxim.runtime.config_writer import apply_cloud_setup, placement_resolvable

_ENV = (
    "MAXIM_LLM_ENABLED",
    "MAXIM_LLM_BACKEND",
    "MAXIM_LLM_PROFILE",
    "MAXIM_LLM_CLOUD_ENABLED",
    "MAXIM_MAX_CLOUD_LANES",
    "MAXIM_CLOUD_FALLBACK_MODEL",
    "MAXIM_LLM_REDACTION_POLICY",
    "MAXIM_LLM_MAX_SESSION_COST",
    "MAXIM_CLOUD_SESSION_BUDGET",
    "ANTHROPIC_API_KEY",
)


@pytest.fixture(autouse=True, params=[(True, "cuda", 24.0, 64.0), (False, None, 0.0, 16.0)], ids=["gpu", "no-gpu"])
def _clean(request, monkeypatch, tmp_path):
    """No cloud setting of the host's, on a machine that has a large tier and on one that has none: without one,
    ``build_primary_router`` gives no router for a bare profile and the run builds its own."""
    from maxim.models.language import config
    from maxim.runtime import capabilities

    monkeypatch.setattr(capabilities, "detect_compute_resources", lambda *a, **k: request.param)

    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAXIM_SKIP_REMOTE_PROBE", "1")
    # An installed wheel has no llm.json; without this, discovery finds the checkout's data/util one (enabled: true).
    _llm_json(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "missing_backend_dependency", lambda backend: None)


def _llm_json(monkeypatch, tmp_path: Path, **content) -> None:
    path = tmp_path / "llm.json"
    path.write_text(json.dumps(content))
    monkeypatch.setenv("MAXIM_LLM_CONFIG", str(path))


def _config_set(field: str, value: str) -> None:
    """``maxim config set``, the operator's own way to change config.json."""
    from maxim.runtime.config_cli import run_config_subcommand

    assert run_config_subcommand(["set", field, value]) == 0


def _router():
    """The router a run uses (the console's, a sim's)."""
    from maxim.runtime.lane_backends import build_run_router

    router, _manager = build_run_router(interactive=False)
    assert router is not None
    return router


def test_the_wizards_cloud_setup_builds_a_router_that_can_dispatch() -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test", session_budget_usd=2.0)
    router = _router()
    assert router.cfg.enabled is True
    assert router.cfg.backend == "anthropic"
    assert router._cloud_allowed is True
    assert router.cfg.redaction["policy"] == "standard"
    assert router._routing_policy.max_session_cost == 2.0
    assert "MAXIM_LLM_BACKEND" not in os.environ


def test_an_explicitly_disabled_llm_stays_disabled() -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    _config_set("llm.enabled", "false")
    from maxim.runtime.lane_backends import build_primary_router

    router, _manager = build_primary_router()
    assert router is None or router.cfg.enabled is False


def _cloud_profile_env(monkeypatch) -> None:
    """What ``--llm claude-sonnet`` leaves in the environment: a cloud profile and no placement."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("MAXIM_LLM_ENABLED", "1")
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "1")
    monkeypatch.setenv("MAXIM_MAX_CLOUD_LANES", "1")
    monkeypatch.setenv("MAXIM_LLM_REDACTION_POLICY", "standard")
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "claude-sonnet")


def test_the_budget_caps_a_cloud_model_that_has_no_placement(monkeypatch) -> None:
    _cloud_profile_env(monkeypatch)
    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", "2")
    router = _router()
    assert router.cfg.backend == "anthropic" and router._cloud_allowed is True
    assert router._routing_policy.max_session_cost == 2.0


def test_the_budget_and_policy_reach_a_remote_lane_with_a_cloud_fallback(monkeypatch) -> None:
    from maxim.runtime.lane_backends import LaneBackendManager, LaneConfig, Origin, ProviderPlacement

    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", "2")
    peer = ProviderPlacement(origin=Origin.PEER, url="http://10.0.0.9:8100/v1", model="leader")

    def build(*placement):
        cfg = LaneConfig(name="large", max_workers=1, placement=placement)
        return LaneBackendManager({"large": cfg})._build_remote_backend(cfg)

    router = build(peer, ProviderPlacement(origin=Origin.CLOUD, model="claude-sonnet", api_key="sk-ant-test"))
    assert router._routing_policy.max_session_cost == 2.0
    assert router.cfg.redaction["policy"] == "standard"
    assert "max_session_cost" not in build(peer).cfg.routing  # no cloud, nothing to cap


def test_a_cloud_primary_with_a_url_can_dispatch(monkeypatch) -> None:
    from maxim.runtime.lane_backends import LaneBackendManager, LaneConfig, Origin, ProviderPlacement

    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", "2")
    cloud = ProviderPlacement(origin=Origin.CLOUD, url="https://api.openai.com/v1", model="gpt-4o", api_key="sk-test")
    cfg = LaneConfig(name="large", max_workers=1, placement=(cloud,))
    router = LaneBackendManager({"large": cfg})._build_remote_backend(cfg, cloud, "cloud")
    assert router._cloud_allowed is True
    assert router._routing_policy.max_session_cost == 2.0


def test_the_fallback_router_of_a_box_with_no_large_lane_is_capped_too(monkeypatch) -> None:
    from types import SimpleNamespace

    from maxim.runtime import lane_backends

    _cloud_profile_env(monkeypatch)
    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", "2")
    no_lane = (None, SimpleNamespace(declined_profiles=frozenset(), unusable_models={}))
    monkeypatch.setattr(lane_backends, "build_primary_router", lambda **kw: no_lane)
    router, _manager = lane_backends.build_run_router()
    assert router.cfg.backend == "anthropic" and router._cloud_allowed is True
    assert router._routing_policy.max_session_cost == 2.0


def test_a_cloud_profile_in_config_json_needs_no_cli(monkeypatch) -> None:
    """``maxim serve`` runs no auto-detect: config.json alone must open the cloud gate."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    for field, value in (("llm.enabled", "true"), ("cloud.enabled", "true"), ("cloud.max_lanes", "1")):
        _config_set(field, value)
    _config_set("llm.profile", "claude-sonnet")
    _config_set("cloud.redaction_policy", "strict")
    router = _router()
    assert router._cloud_allowed is True
    assert router.cfg.redaction["policy"] == "strict"


def test_cloud_budget_works_without_a_fallback_or_lane_flag(monkeypatch) -> None:
    from maxim.cli_parser import _build_parser
    from maxim.cli_utils import normalize_args

    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", "")
    normalize_args(_build_parser().parse_args(["--cloud-budget", "2"]))
    assert os.environ["MAXIM_CLOUD_SESSION_BUDGET"] == "2.0"


@pytest.mark.parametrize("budget", [0.0, -1.0, float("nan"), float("inf")])
def test_a_budget_that_caps_nothing_is_refused_and_saves_nothing(tmp_path, budget) -> None:
    from maxim.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="above 0"):
        apply_cloud_setup(
            "anthropic", "claude-sonnet", "sk-ant-test", session_budget_usd=budget, path=tmp_path / "c" / "config.json"
        )
    assert not (tmp_path / "c").exists()


def test_the_auto_detect_does_not_raise_a_cap_set_in_llm_json(monkeypatch, tmp_path) -> None:
    import logging

    from maxim.cli_utils import configure_cloud_solo_auto_detect

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.delenv("MAXIM_ROLE", raising=False)
    _llm_json(monkeypatch, tmp_path, routing={"max_session_cost": 1.5})
    configure_cloud_solo_auto_detect(logging.getLogger("test"))
    router = _router()
    assert router.cfg.backend == "anthropic"
    assert router._routing_policy.max_session_cost == 1.5


def test_cloud_switched_off_after_the_setup_stops_dispatch(monkeypatch) -> None:
    """A saved placement must not keep spending once the operator turns cloud off."""
    from maxim.runtime.lane_backends import LaneBackendManager, LaneConfig, Origin, ProviderPlacement

    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    _config_set("cloud.enabled", "false")
    from maxim.runtime.lane_backends import build_primary_router

    router, _manager = build_primary_router()
    assert router is None or router._cloud_allowed is False
    assert placement_resolvable()[:2] == (False, "cloud")  # the setup read-side agrees with the router

    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "0")
    cloud = ProviderPlacement(origin=Origin.CLOUD, model="claude-sonnet", api_key="sk-ant-test")
    url = ProviderPlacement(origin=Origin.CLOUD, url="https://api.openai.com/v1", model="gpt-4o", api_key="sk-test")
    peer = ProviderPlacement(origin=Origin.PEER, url="http://10.0.0.9:8100/v1", model="leader")
    for placement, kind in (((peer, cloud), "self-hosted"), ((url,), "cloud")):
        cfg = LaneConfig(name="large", max_workers=1, placement=placement)
        assert LaneBackendManager({"large": cfg})._build_remote_backend(cfg, placement[0], kind)._cloud_allowed is False


@pytest.mark.parametrize("off", ["false", "unreadable"])
def test_the_cloud_switch_reaches_a_router_built_outside_a_lane(monkeypatch, tmp_path, off) -> None:
    """ExecAgent, foundry and the paper writer build on ``load_llm_config`` with no lane projection before them."""
    from maxim.models.download import consented_router
    from maxim.models.language.config import load_llm_config

    _llm_json(monkeypatch, tmp_path, enabled=True, cloud_enabled=True)
    router, _cause = consented_router(load_llm_config("claude-sonnet"))
    assert router._cloud_allowed is True
    if off == "false":
        _config_set("cloud.enabled", "false")
    else:
        monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "maybe")
    router, _cause = consented_router(load_llm_config("claude-sonnet"))
    assert router._cloud_allowed is False


@pytest.mark.parametrize("raw, on", [("y", True), ("n", False)])
def test_the_short_spellings_of_the_cloud_switch_still_work(monkeypatch, raw, on) -> None:
    from maxim.models.language.config import load_llm_config

    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", raw)
    assert load_llm_config("claude-sonnet").cloud_enabled is on


def test_a_config_json_that_does_not_load_opens_no_cloud_and_loses_no_cap(monkeypatch, tmp_path) -> None:
    """A config.json that does not load refuses the build, typed, whatever the env says: no cloud opens and no cap
    is lost (D1: it used to read the switch as off, and with both set by env, build without the file)."""
    from maxim.exceptions import ConfigJsonInvalid
    from maxim.models.download import consented_router
    from maxim.models.language.config import load_llm_config
    from maxim.runtime.config_loader import config_path

    _config_set("cloud.session_budget_usd", "2")
    config_path().write_text('{"cloud": {"enabled": "flase", "session_budget_usd": 2.0}}')
    _llm_json(monkeypatch, tmp_path, enabled=True, cloud_enabled=True)
    with pytest.raises(ConfigJsonInvalid, match="cloud.enabled"):
        consented_router(load_llm_config("claude-sonnet"))
    monkeypatch.setenv("MAXIM_LLM_CLOUD_ENABLED", "1")  # on by env, but the file still does not load
    with pytest.raises(ConfigJsonInvalid, match="cloud.enabled"):
        consented_router(load_llm_config("claude-sonnet"))
    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", "2")  # both by env: still refused, never a build on defaults
    with pytest.raises(ConfigJsonInvalid, match="cloud.enabled"):
        consented_router(load_llm_config("claude-sonnet"))


def test_an_agent_that_builds_its_own_router_keeps_the_budget_refusal_typed(owned, monkeypatch, tmp_path) -> None:
    """A lazy build runs inside the turn: its refusal must not become a "language model error" and no goal."""
    from maxim.agents.exec_agent import BUILD_OWN
    from maxim.agents.maxim_agent import MaximAgent
    from maxim.exceptions import CloudBudgetInvalid
    from maxim.utils.call_identity import CallRole

    _llm_json(monkeypatch, tmp_path, enabled=True, cloud_enabled=True, profile="claude-sonnet")
    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", "lots")
    agent = owned(MaximAgent(shared_router=BUILD_OWN, role=CallRole.AGENT)).exec_agent
    try:
        with pytest.raises(CloudBudgetInvalid):
            agent._propose_goal(agent._memory.build_context())
    finally:
        agent.on_stop()


def test_a_nan_cap_in_the_environment_does_not_lift_the_cap(monkeypatch) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test", session_budget_usd=2.0)
    monkeypatch.setenv("MAXIM_LLM_MAX_SESSION_COST", "nan")
    assert _router()._routing_policy.max_session_cost == 2.0


def test_a_cloud_fallback_behind_a_local_model_enables_the_llm() -> None:
    from maxim.models.language.config import load_llm_config
    from maxim.runtime.lane_backends import Origin, ProviderPlacement, _inject_placement_tail

    base = load_llm_config("mistral-7b")
    assert base.enabled is False
    tail = (ProviderPlacement(origin=Origin.CLOUD, model="claude-sonnet", api_key="sk-ant-test"),)
    compiled = _inject_placement_tail(base, tail, lane_name="large", logger=None)
    assert compiled.enabled is True and compiled.cloud_enabled is True


def test_the_setup_enables_an_llm_the_llm_json_template_left_off(monkeypatch, tmp_path) -> None:
    _llm_json(monkeypatch, tmp_path, enabled=False, cloud_enabled=False)
    _config_set("llm.enabled", "false")  # and an earlier off in config.json: the setup is the later choice
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    router = _router()
    assert router.cfg.enabled is True and router._cloud_allowed is True


def test_a_hand_written_placement_enables_the_llm() -> None:
    """No setup ran, so config.json says nothing about ``llm.enabled`` or ``cloud.enabled``."""
    from maxim.runtime.lane_backends import LaneBackendManager, LaneConfig, Origin, ProviderPlacement

    cloud = ProviderPlacement(origin=Origin.CLOUD, model="claude-sonnet", api_key="sk-ant-test")
    cfg = LaneConfig(name="large", max_workers=1, placement=(cloud,))
    router = LaneBackendManager({"large": cfg})._build_local_backend(cfg, cloud)
    assert router.cfg.enabled is True and router._cloud_allowed is True


def test_a_disabled_llm_stops_a_cloud_lane_with_a_url(monkeypatch) -> None:
    from maxim.runtime.lane_backends import LaneBackendManager, LaneConfig, Origin, ProviderPlacement

    monkeypatch.setenv("MAXIM_LLM_ENABLED", "0")
    cloud = ProviderPlacement(origin=Origin.CLOUD, url="https://api.openai.com/v1", model="gpt-4o", api_key="sk-test")
    cfg = LaneConfig(name="large", max_workers=1, placement=(cloud,))
    assert LaneBackendManager({"large": cfg})._build_remote_backend(cfg, cloud, "cloud").cfg.enabled is False


def test_every_router_build_applies_the_cloud_settings() -> None:
    """A new ``LLMRouter(...)`` site that skips ``with_cloud_settings`` would ignore the operator's spend cap."""
    import ast

    import maxim

    def calls(node, name):
        return any(
            isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == name
            for n in ast.walk(node)
        )

    sites, skipping = [], []
    for path in Path(maxim.__file__).parent.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "LLMRouter(" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and calls(node, "LLMRouter"):
                sites.append(node.name)
                if not calls(node, "with_cloud_settings"):
                    skipping.append(f"{path.name}::{node.name}")
    assert {"_build_local_backend", "_build_remote_backend", "consented_router"} <= set(sites)
    assert not skipping


def test_a_providers_own_redaction_policy_stands() -> None:
    from maxim.models.language.config import LLMConfig, with_cloud_settings

    own = LLMConfig(cloud_enabled=True, providers={"p": {"type": "anthropic", "redaction_policy": "strict"}})
    assert not (with_cloud_settings(own).redaction or {}).get("policy")


def test_a_policy_and_cap_in_llm_json_stand(monkeypatch, tmp_path) -> None:
    apply_cloud_setup("anthropic", "claude-sonnet", "sk-ant-test")
    _llm_json(monkeypatch, tmp_path, redaction={"policy": "strict"}, routing={"max_session_cost": 1.5})
    router = _router()
    assert router.cfg.redaction["policy"] == "strict"
    assert router._routing_policy.max_session_cost == 1.5


@pytest.mark.parametrize("budget", ["two dollars", "nan", "inf"])
def test_a_malformed_cap_is_refused_not_replaced(monkeypatch, budget) -> None:
    from maxim.exceptions import RUN_REFUSALS, CloudBudgetInvalid

    assert CloudBudgetInvalid in RUN_REFUSALS  # so no broad handler runs on without the LLM
    _cloud_profile_env(monkeypatch)
    monkeypatch.setenv("MAXIM_CLOUD_SESSION_BUDGET", budget)
    with pytest.raises(CloudBudgetInvalid):
        _router()


@pytest.mark.parametrize("engine", ["llama_cpp", "llama-cpp", "pytorch", ""])
def test_a_local_engine_never_replaces_a_cloud_profiles_backend(monkeypatch, tmp_path, engine) -> None:
    from maxim.models.language.config import load_llm_config

    monkeypatch.setenv("MAXIM_LLM_BACKEND", engine)
    assert load_llm_config("claude-sonnet").backend == "anthropic"
    monkeypatch.delenv("MAXIM_LLM_BACKEND")
    _llm_json(monkeypatch, tmp_path, backend=engine)
    assert load_llm_config("claude-sonnet").backend == "anthropic"


def test_a_local_profile_still_takes_the_engine_choice(monkeypatch) -> None:
    from maxim.models.language.config import load_llm_config

    monkeypatch.setenv("MAXIM_LLM_BACKEND", "pytorch")
    assert load_llm_config("mistral-7b").backend == "pytorch"


def test_a_chosen_backend_is_still_projected() -> None:
    from maxim.runtime.lane_backends import _apply_lane_config_to_env

    _config_set("llm.backend", "pytorch")
    _apply_lane_config_to_env(None)
    assert os.environ["MAXIM_LLM_BACKEND"] == "pytorch"


def test_the_probe_fails_when_the_providers_sdk_is_missing(monkeypatch) -> None:
    pytest.importorskip("fastapi")
    from starlette.testclient import TestClient

    from maxim.console.server import build_app
    from maxim.models.language import config

    monkeypatch.setattr(config, "missing_backend_dependency", lambda backend: ("anthropic", "llm-anthropic"))
    token = "mxc_" + "t" * 43
    with TestClient(build_app(None, auth_token=token), headers={"Authorization": f"Bearer {token}"}) as client:
        body = client.post("/api/probe", json={"provider": "anthropic", "api_key": "sk-x"}).json()
    assert (body["status"], body["outcome"]) == ("fail", "missing_sdk")
    assert "pymaxim[llm-anthropic]" in body["fix_hint"]


def test_a_turn_whose_model_calls_all_failed_says_so(monkeypatch) -> None:
    pytest.importorskip("fastapi")
    from starlette.testclient import TestClient

    from maxim.console import server as srv
    from maxim.console.handle import _describe_silent_turn
    from maxim.turn.stall import llm_unavailable_record

    turn = {"turn": 1, "response": None, "actions": [llm_unavailable_record(3)], "timed_out": False}
    assert "language model gave no answer" in _describe_silent_turn(turn)

    class Handle:
        agent_id = "console_agent"

        def talk(self, text, **kw):
            return turn

    monkeypatch.setattr(srv, "_get_handle", lambda: Handle())
    token = "mxc_" + "t" * 43
    with TestClient(srv.build_app(None, auth_token=token), headers={"Authorization": f"Bearer {token}"}) as client:
        body = client.post("/api/run", json={"mode": "talk", "input": "hello"}).json()
    assert body["reply"] is None
    assert "language model gave no answer" in body["detail"]
