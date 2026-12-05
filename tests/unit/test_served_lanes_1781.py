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
    monkeypatch.setattr("maxim.cli_utils._missing_backend_dependency", lambda backend: None)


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


def test_the_refusal_is_a_config_refusal_the_cli_exits_2_on() -> None:
    """``cli._main_guarded`` exits 2 on ``CONFIG_REFUSALS``; build-wrapping handlers re-raise them (RUN_REFUSALS)."""
    assert CloudLaneUnserved in CONFIG_REFUSALS
    import pickle

    err = pickle.loads(pickle.dumps(CloudLaneUnserved("medium", source="--cloud-lane")))
    assert err.tier == "medium" and err.source == "--cloud-lane"


@pytest.mark.parametrize("tier", ["MEDIUM", "SMALL"])
def test_the_env_alias_for_an_unserved_tier_refuses_the_build(build, monkeypatch, tier) -> None:
    monkeypatch.setenv(f"MAXIM_CLOUD_LANE_{tier}_MODEL", "claude-haiku")
    monkeypatch.setattr(
        "maxim.models.download.ensure_available",
        lambda *a, **kw: pytest.fail("the refusal comes before any download check"),
    )
    with pytest.raises(CloudLaneUnserved) as err:
        build.LB.build_primary_router(_caps())
    assert err.value.source == f"MAXIM_CLOUD_LANE_{tier}_MODEL"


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
