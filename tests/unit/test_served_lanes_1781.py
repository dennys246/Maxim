"""#1781: only a lane a consumer resolves is prepared; ``--cloud-lane`` takes only that lane.

``build_primary_router`` returns ``manager.get_backend("large")`` and nothing calls ``get_backend_for_function`` /
``submit_function`` / ``set_function_router``, so the medium and small lanes serve no model call. Before this, the
build's preflight still ran ``ensure_available`` for them (on an interactive start: a download prompt, or a download,
for a GGUF nothing loads), probed their remote URLs, and ``--cloud-lane medium|small`` was accepted and did nothing.
Owner decisions 2026-11-23 and 2026-12-01: prepare only the served lanes; refuse the flag for any other; keep the
medium and small config entries.
"""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.exceptions import CONFIG_REFUSALS, CloudLaneUnserved
from maxim.runtime.worker_pool import LaneConfig

LARGE, MEDIUM, SMALL = "mistral-7b-instruct-v0.2", "phi-2", "smollm-1.7b-instruct"  # all in the download registry


def _three_lanes(**remote: str) -> dict[str, LaneConfig]:
    return {
        name: LaneConfig(name=name, max_workers=1, model_profile=profile, remote_url=remote.get(name))
        for name, profile in (("large", LARGE), ("medium", MEDIUM), ("small", SMALL))
    }


@pytest.fixture
def build(monkeypatch):
    """The real ``build_primary_router`` over three local lanes, none on disk, with the real preflight, the real
    remote-URL probe and the real ``ensure_available``; the steps around them that read config, spawn or build are
    stubbed. ``rec.lanes`` is what the build hands the manager step."""
    from maxim.runtime import lane_backends as LB

    rec = SimpleNamespace(lanes=None, tiers=_three_lanes())
    for name in ("MAXIM_LLM_PROFILE", "MAXIM_AUTO_DOWNLOAD_MODELS", "MAXIM_SKIP_REMOTE_PROBE", "MAXIM_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(LB, "_router_build_preflight", lambda logger: None)
    monkeypatch.setattr(LB, "_project_lane_env_for_build", lambda logger, **kw: (False, None))
    monkeypatch.setattr(LB, "_maybe_pin_pre_upgrade_profile", lambda *a, **kw: None)
    monkeypatch.setattr(
        "maxim.runtime.lane_models.detect_tiers", lambda caps, *, profile_available=None, profile=None: dict(rec.tiers)
    )
    monkeypatch.setattr(LB, "_apply_llm_json_tiers", lambda lanes, caps, *, profile: (lanes, {}))
    monkeypatch.setattr("maxim.runtime.lane_models.apply_lane_env_overrides", lambda lanes: lanes)
    monkeypatch.setattr(LB, "_apply_config_placements", lambda lanes, logger, **kw: lanes)
    monkeypatch.setattr(LB, "_profile_is_pinned", lambda profile, lane: False)
    monkeypatch.setattr(LB, "_maybe_auto_spawn_server", lambda caps, lanes, logger, **kw: lanes)

    def manager_step(caps, lanes, logger, **kw):
        rec.lanes = lanes
        return None, None

    monkeypatch.setattr(LB, "_primary_router_and_manager", manager_step)
    # Nothing is on disk: the lane check and ensure_available's own check both say so.
    monkeypatch.setattr(LB, "_profile_has_local_file", lambda p: False)
    monkeypatch.setattr("maxim.runtime.llm_server.profile_has_local_file", lambda p: False)
    monkeypatch.setattr("maxim.utils.storage.can_download", lambda *a, **kw: (True, "ok"))
    rec.LB = LB
    return rec


def _caps() -> Any:
    from maxim.runtime.capabilities import RuntimeCapabilities

    return RuntimeCapabilities(has_gpu=True, gpu_type="cuda", vram_gb=16.0, ram_gb=64.0)


# ── the preflight: ensure_available and its prompt are reached for the large lane only ──────────────────────────────


def test_the_build_runs_ensure_available_for_the_large_lane_only(build, monkeypatch) -> None:
    asked: list[str] = []

    def ensure_available(profile, *, auto=None, interactive=None, logger=None):
        asked.append(profile)
        return True

    monkeypatch.setattr("maxim.models.download.ensure_available", ensure_available)
    build.LB.build_primary_router(_caps())
    assert asked == [LARGE]
    # The medium and small entries stay as configured (#1781: the config entries stay).
    assert build.lanes["medium"].model_profile == MEDIUM and build.lanes["small"].model_profile == SMALL


def test_the_interactive_download_prompt_is_never_reached_for_medium_or_small(build, monkeypatch) -> None:
    """The real gate on the main thread asks; it asks about the large lane's model and nothing else."""
    import maxim.models.download as dl

    questions: list[str] = []

    def prompt(question, timeout_s=30.0):
        questions.append(question)
        return False  # declined: the build re-walks the large lane, still never asking about the others

    def no_download(*a, **kw):
        raise AssertionError("nothing may be downloaded here")

    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))  # the operator's terminal
    monkeypatch.setattr(dl, "_prompt_yes_no_with_timeout", prompt)
    monkeypatch.setattr(dl, "download_llm", no_download)
    build.LB.build_primary_router(_caps())
    assert questions, "the large lane's missing model must still be asked about"
    for question in questions:
        assert MEDIUM not in question and SMALL not in question, question


def test_a_peer_with_a_remote_large_lane_prepares_no_local_lane(build, monkeypatch) -> None:
    """``peer connect`` points the large lane at the leader; medium and small stay local and are never readied."""
    build.tiers = _three_lanes(large="http://127.0.0.1:9/v1")
    monkeypatch.setenv("MAXIM_SKIP_REMOTE_PROBE", "1")
    called: list[str] = []
    monkeypatch.setattr("maxim.models.download.ensure_available", lambda profile, **kw: called.append(profile) or True)
    build.LB.build_primary_router(_caps())
    assert called == []


# ── the remote-URL probe dials the large lane only ───────────────────────────────────────────────────────────────


def test_the_build_probes_only_the_large_lanes_remote_url(build, monkeypatch) -> None:
    from maxim.runtime.llm_server import ProbeResult

    build.tiers = _three_lanes(
        large="http://large.test/v1", medium="http://medium.test/v1", small="http://small.test/v1"
    )
    dialled: list[str] = []

    class _Probe:
        def __init__(self, url: str) -> None:
            self.url = url

        def health_check(self, **kw):
            dialled.append(self.url)
            return ProbeResult(url=self.url, outcome="ok", detail="", latency_ms=1.0)

    monkeypatch.setattr(
        "maxim.models.language.maxim_peer_backend._MaximPeerBackend.for_url",
        classmethod(lambda cls, url, **kw: _Probe(url)),
    )
    monkeypatch.setattr("maxim.runtime.probe_cache.load_cache", lambda: {})
    monkeypatch.setattr("maxim.runtime.probe_cache.save_cache", lambda cache: None)
    monkeypatch.setattr("maxim.models.download.ensure_available", lambda profile, **kw: True)
    build.LB.build_primary_router(_caps())
    assert dialled == ["http://large.test/v1"]
    assert build.lanes["medium"].remote_url == "http://medium.test/v1"  # left as configured, not dropped


# ── --cloud-lane: refused for medium and small, still applied for large ─────────────────────────────────────────────


def _args(cloud_lane: list[str] | None) -> Namespace:
    return Namespace(
        audio="false",
        interactive=None,
        mode="exploration",
        epochs=0,
        language_model=None,
        llm_n_ctx=None,
        auto_download=False,
        cloud_fallback=None,
        cloud_lane=cloud_lane,
        cloud_budget=None,
    )


@pytest.fixture
def cloud_env(monkeypatch):
    """Every env var ``normalize_args``' cloud branch writes, restored after the test."""
    names = [f"MAXIM_CLOUD_LANE_{t}_MODEL" for t in ("LARGE", "MEDIUM", "SMALL", "REVIEW")]
    names += ["MAXIM_LLM_CLOUD_ENABLED", "MAXIM_LLM_REDACTION_POLICY", "MAXIM_MAX_CLOUD_LANES"]
    for name in names:
        monkeypatch.setenv(name, "x")  # records the original value for restore
        monkeypatch.delenv(name)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("maxim.models.language.config.missing_backend_dependency", lambda backend: None)


@pytest.mark.parametrize("tier", ["medium", "small", "SMALL", "review"])
def test_cloud_lane_for_a_tier_no_call_uses_is_refused(cloud_env, tier) -> None:
    import os

    from maxim.cli_utils import normalize_args

    with pytest.raises(CloudLaneUnserved) as err:
        normalize_args(_args([tier, "claude-haiku"]))
    assert "--cloud-lane" in str(err.value) and "large" in err.value.fix_hint
    assert not any(k.startswith("MAXIM_CLOUD_LANE_") for k in os.environ)  # refused before anything is written
    assert os.environ.get("MAXIM_LLM_CLOUD_ENABLED") is None


def test_cloud_lane_large_is_still_applied(cloud_env) -> None:
    import os

    from maxim.cli_utils import normalize_args
    from maxim.models.language.config import normalize_llm_profile

    normalize_args(_args(["large", "claude-haiku"]))
    assert os.environ["MAXIM_CLOUD_LANE_LARGE_MODEL"] == normalize_llm_profile("claude-haiku")


def test_the_refusal_is_a_config_refusal_the_cli_exits_2_on(monkeypatch) -> None:
    """``cli._main_guarded`` exits 2 on ``CONFIG_REFUSALS`` under the class's own event; build-wrapping handlers
    re-raise them (RUN_REFUSALS)."""
    from maxim import cli

    assert CloudLaneUnserved in CONFIG_REFUSALS
    assert all(isinstance(getattr(c, "event", None), str) for c in CONFIG_REFUSALS)
    seen: dict[str, Any] = {}

    def _raise(_argv: Any) -> int:
        raise CloudLaneUnserved("medium", source="--cloud-lane")

    monkeypatch.setattr(cli, "_main_impl", _raise)
    monkeypatch.setattr("maxim.utils.logging.user_warn", lambda message, **kw: seen.update(message=message, **kw))
    assert cli.main(["--cloud-lane", "medium", "claude-haiku"]) == 2
    assert seen["event"] == "cloud_lane_unserved" and "--cloud-lane large" in seen["message"]
    import pickle

    err = pickle.loads(pickle.dumps(CloudLaneUnserved("medium", source="--cloud-lane")))
    assert err.tier == "medium" and err.source == "--cloud-lane"


@pytest.mark.parametrize("tier", ["MEDIUM", "SMALL"])
def test_the_env_alias_for_an_unserved_tier_refuses_the_build_first(build, monkeypatch, tier) -> None:
    """The refusal is the build's first statement: no process services, pin marker, env projection or download."""
    import os

    monkeypatch.setenv(f"MAXIM_CLOUD_LANE_{tier}_MODEL", "claude-haiku")
    reached: list[str] = []
    LB = build.LB
    monkeypatch.setattr(LB, "_router_build_preflight", lambda logger: reached.append("preflight"))
    monkeypatch.setattr(LB, "_project_lane_env_for_build", lambda logger, **kw: reached.append("env") or (False, None))
    monkeypatch.setattr(LB, "_maybe_pin_pre_upgrade_profile", lambda *a, **kw: reached.append("pin"))
    monkeypatch.setattr(
        "maxim.models.download.ensure_available",
        lambda *a, **kw: pytest.fail("the refusal comes before any download check"),
    )
    before = dict(os.environ)
    with pytest.raises(CloudLaneUnserved) as err:
        LB.build_primary_router(_caps())
    assert err.value.source == f"MAXIM_CLOUD_LANE_{tier}_MODEL"
    assert reached == [] and dict(os.environ) == before


def test_the_env_alias_for_the_large_tier_still_applies(monkeypatch) -> None:
    from maxim.runtime import lane_backends as LB
    from maxim.runtime.worker_pool import Origin

    monkeypatch.setenv("MAXIM_CLOUD_LANE_LARGE_MODEL", "claude-haiku")
    monkeypatch.setattr("maxim.models.language.config.get_profile", lambda p: {"cloud": True})
    out = LB._apply_cloud_cli_overrides(_three_lanes(), None)
    assert out["large"].placement[0].origin == Origin.CLOUD


# ── one place: the served set is the primary tier, and the build returns that tier's router ──────────────────────


def test_the_served_set_is_the_primary_tier_the_build_returns() -> None:
    import inspect

    from maxim.runtime import lane_backends as LB
    from maxim.runtime.config_loader import LANE_TIER_NAMES, PRIMARY_LANE_TIER, SERVED_LANE_TIERS

    assert SERVED_LANE_TIERS == frozenset({PRIMARY_LANE_TIER}) and PRIMARY_LANE_TIER in LANE_TIER_NAMES
    assert "manager.get_backend(PRIMARY_LANE_TIER)" in inspect.getsource(LB._primary_router_and_manager)


# ── what the operator is told: doctor and the startup banner ─────────────────────────────────────────────────────


@pytest.fixture
def no_lane_env(monkeypatch):
    for tier in ("LARGE", "MEDIUM", "SMALL"):
        monkeypatch.delenv(f"MAXIM_LANE_{tier}_REMOTE_URL", raising=False)
        monkeypatch.delenv(f"MAXIM_LANE_{tier}_REMOTE_API_KEY", raising=False)


def test_doctor_counts_only_the_large_lanes_remote_url_as_a_route_to_inference(no_lane_env, monkeypatch) -> None:
    from maxim.doctor import checks

    monkeypatch.setenv("MAXIM_LANE_MEDIUM_REMOTE_URL", "https://leader.test/v1")
    monkeypatch.setenv("MAXIM_LANE_SMALL_REMOTE_URL", "https://leader.test/v1")
    assert checks._configured_remote_lane() is None
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", "https://leader.test/v1")
    assert checks._configured_remote_lane() == "lanes.large.remote_url (env)"


def test_doctor_does_not_check_a_medium_or_small_loopback_lanes_key(no_lane_env, monkeypatch) -> None:
    from maxim.doctor import checks

    monkeypatch.setenv("MAXIM_LANE_MEDIUM_REMOTE_URL", "http://127.0.0.1:8100/v1")
    monkeypatch.setenv("MAXIM_LANE_SMALL_REMOTE_URL", "http://127.0.0.1:8100/v1")
    monkeypatch.setattr("maxim.utils.http.fetch_url", lambda *a, **kw: pytest.fail("an unused lane was dialled"))
    assert checks.check_loopback_lane_auth().status == "info"


def test_the_startup_banner_marks_the_lanes_no_call_uses(caplog) -> None:
    import logging

    from maxim.runtime import lane_backends as LB

    with caplog.at_level(logging.INFO, logger=LB.logger.name):
        LB._print_lane_banner(LB.LaneBackendManager(_three_lanes()))
    lines = {line.split()[0]: line for line in caplog.text.splitlines() if line.strip().startswith(LANE_PREFIXES)}
    assert "[unused" not in lines["large"]
    assert "[unused" in lines["medium"] and "[unused" in lines["small"]


LANE_PREFIXES = ("large", "medium", "small")


# ── the single source holds: no consumer resolves any lane but the primary one ───────────────────────────────────

_FUNCTION_ROUTER_ENTRIES = {"get_backend_for_function", "submit_function", "set_function_router"}
_ADD_THE_TIER = "add the tier to SERVED_LANE_TIERS (runtime/config_loader.py) so the build prepares it (#1781)"


def _scanned_calls():
    """Every call in ``src/`` and ``scripts/``, with its file and the def that encloses it."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for base in (root / "src", root / "scripts"):
        for path in sorted(base.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            stack: list[tuple[ast.AST, str]] = [(tree, "")]
            while stack:
                node, owner = stack.pop()
                for child in ast.iter_child_nodes(node):
                    name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else owner
                    if isinstance(child, ast.Call):
                        yield path.relative_to(root), name, child
                    stack.append((child, name))


def _called_name(call) -> str:
    import ast

    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def test_nothing_calls_the_function_router_entry_points() -> None:
    """A caller of these would resolve medium or small, which the build never prepares."""
    callers = [f"{p}:{c.lineno}" for p, _o, c in _scanned_calls() if _called_name(c) in _FUNCTION_ROUTER_ENTRIES]
    assert not callers, f"{callers}: a consumer now resolves a lane by function; {_ADD_THE_TIER}"


def test_every_get_backend_call_names_the_primary_tier() -> None:
    import ast

    stray = []
    for path, owner, call in _scanned_calls():
        if _called_name(call) != "get_backend" or owner == "get_backend_for_function":  # that method has no callers
            continue
        arg = call.args[0] if call.args else None
        if not (isinstance(arg, ast.Name) and arg.id == "PRIMARY_LANE_TIER"):
            stray.append(f"{path}:{call.lineno}")
    assert not stray, f"{stray}: get_backend() for a lane other than PRIMARY_LANE_TIER; {_ADD_THE_TIER}"


# ── fold round: doctor's tier rows, billing, the cloud-lane cap, the GPU-less banner ─────────────────────────────


@pytest.fixture
def fallback_model(monkeypatch):
    monkeypatch.setattr(
        "maxim.models.language.config.load_llm_config",
        lambda profile_override=None: SimpleNamespace(
            enabled=True, profile="fb-model", model_base="", cloud_enabled=False
        ),
    )
    return "fb-model"


def _gpu_less_tiers():
    return {"medium": LaneConfig(name="medium", max_workers=1, model_profile=MEDIUM), "small": _three_lanes()["small"]}


def test_doctor_tiers_on_a_gpu_less_box_name_the_fallback_not_the_medium_lane(fallback_model, monkeypatch) -> None:
    from maxim.doctor import checks
    from maxim.runtime.capabilities import RuntimeCapabilities

    monkeypatch.setattr("maxim.runtime.lane_models.detect_tiers", lambda caps, **kw: _gpu_less_tiers())
    result = checks.check_tier_detection(RuntimeCapabilities(has_gpu=False, gpu_type=None, vram_gb=0.0, ram_gb=16.0))
    assert result.status == "ok"
    assert "fallback router's model (fb-model)" in result.message and "unused" in result.message


def test_doctor_headroom_never_offers_a_medium_model_nothing_loads(fallback_model, monkeypatch) -> None:
    from maxim.doctor import checks
    from maxim.runtime.capabilities import RuntimeCapabilities

    walks = iter([_gpu_less_tiers(), {"medium": LaneConfig(name="medium", max_workers=1, model_profile="ideal-med")}])
    monkeypatch.setattr("maxim.runtime.lane_models.detect_tiers", lambda caps, **kw: next(walks))
    result = checks.check_tier_effectiveness(RuntimeCapabilities(has_gpu=False, gpu_type=None, vram_gb=0, ram_gb=16))
    assert result.status == "info" and not result.fix
    assert "fb-model" in result.message and "ideal-med" not in result.message


def test_an_unserved_cloud_placement_bills_nothing_and_a_served_one_does(fallback_model) -> None:
    from maxim.runtime import lane_backends as LB
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    cloud = (ProviderPlacement(origin=Origin.CLOUD, model="some-cloud-model"),)
    lanes = _three_lanes()
    lanes["large"] = LaneConfig(name="large", max_workers=1, model_profile=None)  # local, nothing billable
    lanes["medium"] = LaneConfig(name="medium", max_workers=1, placement=cloud)
    assert LB.LaneBackendManager(lanes).has_cloud_billing_surface() is False
    lanes["large"] = LaneConfig(name="large", max_workers=1, placement=cloud)
    assert LB.LaneBackendManager(lanes).has_cloud_billing_surface() is True


def test_an_unserved_cloud_placement_takes_no_cloud_lane_slot(monkeypatch) -> None:
    import os

    from maxim.runtime import lane_backends as LB

    monkeypatch.setenv("MAXIM_MAX_CLOUD_LANES", "0")
    placement = [SimpleNamespace(origin="cloud", model="m", url=None, api_key_ref=None, timeout_s=None, extra={})]
    lanes = SimpleNamespace(large=None, medium=SimpleNamespace(placement=placement), small=None)
    monkeypatch.setattr("maxim.runtime.config_loader.get_config", lambda: SimpleNamespace(lanes=lanes))
    out = LB._apply_config_placements(_three_lanes(), None)
    assert out["medium"].placement  # still applied: the config entry stays valid
    assert os.environ["MAXIM_MAX_CLOUD_LANES"] == "0"


def test_doctor_warns_on_any_placement_or_url_configured_on_an_unserved_lane(monkeypatch) -> None:
    from maxim.doctor import checks

    monkeypatch.delenv("MAXIM_LANE_MEDIUM_REMOTE_URL", raising=False)
    monkeypatch.delenv("MAXIM_LANE_SMALL_REMOTE_URL", raising=False)
    lanes = SimpleNamespace(
        large=SimpleNamespace(placement=[SimpleNamespace(origin="cloud")], remote_url=None),
        medium=SimpleNamespace(placement=[SimpleNamespace(origin="peer")], remote_url=None),
        small=SimpleNamespace(placement=(), remote_url="https://api.example.com/v1"),
    )
    rows = checks._unserved_lane_rows(SimpleNamespace(lanes=lanes))
    assert [r.name for r in rows] == ["lanes.medium", "lanes.small"]
    assert all(r.status == "warn" and "no consumer" in r.message for r in rows)
    assert "peer" in rows[0].message
    # An env-only URL, with nothing in config.json, is the same configured-but-unused lane.
    monkeypatch.setenv("MAXIM_LANE_MEDIUM_REMOTE_URL", "http://10.0.0.5:8100/v1")
    rows = checks._unserved_lane_rows(SimpleNamespace(lanes=None))
    assert [r.name for r in rows] == ["lanes.medium"] and "MAXIM_LANE_MEDIUM_REMOTE_URL" in rows[0].message


def test_the_banner_on_a_gpu_less_box_names_the_fallback(fallback_model, caplog) -> None:
    import logging

    from maxim.runtime import lane_backends as LB

    with caplog.at_level(logging.INFO, logger=LB.logger.name):
        LB._print_lane_banner(LB.LaneBackendManager(_gpu_less_tiers()))
    assert "fallback router (fb-model)" in caplog.text


# ── delta round: one fallback answer, read by doctor, the banner and the billing check ──────────────────────────


def _llm_config(monkeypatch, *, enabled: bool, profile: str) -> None:
    monkeypatch.setattr(
        "maxim.models.language.config.load_llm_config",
        lambda profile_override=None: SimpleNamespace(
            enabled=enabled, profile=profile_override or profile, model_base="", cloud_enabled=False
        ),
    )


def test_a_gpu_less_box_on_a_cloud_profile_keeps_cost_tracking(monkeypatch, caplog) -> None:
    """--llm claude-sonnet on a GPU-less box: the tier table puts it on the unserved medium lane and the fallback
    router serves a metered cloud call, so the billing surface is True and the banner never says tracking is off."""
    import logging

    from maxim.models.language.config import normalize_llm_profile
    from maxim.runtime import lane_backends as LB

    sonnet = normalize_llm_profile("claude-sonnet")
    _llm_config(monkeypatch, enabled=True, profile="unused")
    tiers = {"medium": LaneConfig(name="medium", max_workers=1, model_profile=sonnet), "small": _three_lanes()["small"]}
    manager = LB.LaneBackendManager(tiers, profile_override=sonnet)
    assert manager.has_cloud_billing_surface() is True
    with caplog.at_level(logging.INFO, logger=LB.logger.name):
        LB._print_lane_banner(manager)
    assert "Cost tracking disabled" not in caplog.text and f"fallback router ({sonnet})" in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
def test_doctor_banner_and_billing_agree_on_the_fallback(monkeypatch, enabled) -> None:
    from maxim.doctor import checks
    from maxim.runtime import lane_backends as LB

    _llm_config(monkeypatch, enabled=enabled, profile="fb-model")
    manager = LB.LaneBackendManager(_gpu_less_tiers())
    assert checks._fallback_router_profile() == LB.fallback_router_profile() == ("fb-model" if enabled else None)
    line = LB._fallback_banner_line(manager)
    assert ("fb-model" in line) is enabled and ("disabled" in line) is not enabled
    assert manager.has_cloud_billing_surface() is False  # a local fallback model bills nothing, enabled or not


def test_doctor_tiers_with_the_llm_disabled_on_a_gpu_less_box_do_not_claim_only_small(monkeypatch) -> None:
    from maxim.doctor import checks
    from maxim.runtime.capabilities import RuntimeCapabilities

    _llm_config(monkeypatch, enabled=False, profile="fb-model")
    monkeypatch.setattr("maxim.runtime.lane_models.detect_tiers", lambda caps, **kw: _gpu_less_tiers())
    result = checks.check_tier_detection(RuntimeCapabilities(has_gpu=False, gpu_type=None, vram_gb=0.0, ram_gb=16.0))
    assert result.status == "info" and "only a 'small'" not in result.message and "disabled" in result.message


def test_a_large_lane_whose_build_returns_none_is_billed_through_the_fallback(monkeypatch, caplog) -> None:
    """``build_run_router`` builds the fallback router when the large lane's backend build returns None too, so a
    cloud profile there (llm.json) is a billing surface; once the large backend is built, the fallback is not read."""
    import logging

    from maxim.models.language.config import normalize_llm_profile
    from maxim.runtime import lane_backends as LB

    sonnet = normalize_llm_profile("claude-sonnet")
    _llm_config(monkeypatch, enabled=True, profile=sonnet)
    lanes = {"large": LaneConfig(name="large", max_workers=1, model_profile=LARGE)}
    built: list[Any] = [None]
    monkeypatch.setattr(LB.LaneBackendManager, "_build_backend", lambda self, cfg, placement=None: built[0])

    manager = LB.LaneBackendManager(lanes)
    assert manager.get_backend("large") is None and manager.serves_through_fallback()
    assert manager.has_cloud_billing_surface() is True
    with caplog.at_level(logging.INFO, logger=LB.logger.name):
        LB._print_lane_banner(manager)
    assert "Cost tracking disabled" not in caplog.text and f"fallback router ({sonnet})" in caplog.text

    built[0] = object()  # the large backend builds: its local model serves, the fallback's cloud profile does not
    manager = LB.LaneBackendManager(lanes)
    assert manager.get_backend("large") is not None and not manager.serves_through_fallback()
    assert manager.has_cloud_billing_surface() is False


def test_the_build_prints_the_banner_after_the_large_backend_is_built(monkeypatch, caplog) -> None:
    """The banner reads ``serves_through_fallback``, so the manager step builds the large backend first: a working
    large lane never gets the fallback line."""
    import logging

    from maxim.runtime import lane_backends as LB

    _llm_config(monkeypatch, enabled=True, profile="fb-model")
    monkeypatch.setattr(LB.LaneBackendManager, "_build_backend", lambda self, cfg, placement=None: object())
    monkeypatch.setattr(LB, "_append_decision_record", lambda *a, **kw: None)
    with caplog.at_level(logging.INFO, logger=LB.logger.name):
        router, _manager = LB._primary_router_and_manager(
            _caps(),
            {"large": LaneConfig(name="large", max_workers=1, model_profile=LARGE)},
            None,
            profile=None,
            _has_peer_config=False,
            _auto_spawn_sources={},
            _llm_json_func_config={},
            declined=set(),
            large_declined=set(),
        )
    assert router is not None and "Maxim LLM lanes" in caplog.text and "fallback router" not in caplog.text


def _manager_step(lanes: dict) -> Any:
    from maxim.runtime import lane_backends as LB

    return LB._primary_router_and_manager(
        _caps(),
        lanes,
        None,
        profile=None,
        _has_peer_config=False,
        _auto_spawn_sources={},
        _llm_json_func_config={},
        declined=set(),
        large_declined=set(),
    )


@pytest.fixture
def records(monkeypatch):
    """Every decision record the build appends (the real ``build_record``; only the file write is captured)."""
    seen: list[Any] = []
    monkeypatch.setattr("maxim.runtime.decision_log.append_record", seen.append)
    return seen


def test_a_gated_build_still_appends_its_decision_record(records, monkeypatch) -> None:
    """``--cloud-lane large`` with ``MAXIM_MAX_CLOUD_LANES=0``: the large backend is refused (BackendGateError) after
    the record is written, so ``maxim doctor --last-decision`` shows this run, not the previous one."""
    from maxim.models.language.config import normalize_llm_profile
    from maxim.runtime import lane_backends as LB

    monkeypatch.setenv("MAXIM_CLOUD_LANE_LARGE_MODEL", normalize_llm_profile("claude-haiku"))
    monkeypatch.setenv("MAXIM_MAX_CLOUD_LANES", "0")
    lanes = LB._apply_cloud_cli_overrides({"large": LaneConfig(name="large", max_workers=1, model_profile=LARGE)}, None)
    with pytest.raises(LB.BackendGateError):
        _manager_step(lanes)
    assert len(records) == 1


def test_an_offline_refused_build_still_appends_its_decision_record(records, monkeypatch) -> None:
    """Offline with a remote large lane (``MAXIM_LANE_LARGE_REMOTE_URL``): the router build refuses it by name
    (OfflineRefusal) after the record, which carries the offline fields (V27), is written."""
    from maxim import _offline

    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", "http://10.0.0.5:8100/v1")
    _offline.engage("test")
    lanes = {"large": LaneConfig(name="large", max_workers=1, remote_url="http://10.0.0.5:8100/v1")}
    with pytest.raises(_offline.OfflineRefusal):
        _manager_step(lanes)
    assert len(records) == 1
