"""D9 (B2 #1352): "nan" parses as a float and passes every bound check, so a clamp built from comparisons either
returns it or turns it into a bound. Each bounded float env reader below treats it as invalid input, like a typo."""

from __future__ import annotations

import pytest


def test_the_inference_lock_timeout_treats_nan_as_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.models.language.router import _inference_lock_timeout_s

    monkeypatch.setenv("MAXIM_INFERENCE_LOCK_TIMEOUT_S", "nan")
    assert _inference_lock_timeout_s() == 600.0  # the default, not the 3600 ceiling
    monkeypatch.setenv("MAXIM_INFERENCE_LOCK_TIMEOUT_S", "inf")
    assert _inference_lock_timeout_s() == 3600.0


def test_the_probe_env_reader_treats_nan_as_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime.lane_backends import _safe_float_env

    monkeypatch.setenv("MAXIM_REMOTE_PROBE_FIRST_TIMEOUT_S", "nan")
    assert _safe_float_env("MAXIM_REMOTE_PROBE_FIRST_TIMEOUT_S", 0.8, min_value=0.2, max_value=5.0) == 0.8


def test_the_keepalive_interval_treats_nan_as_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime.leader_proxy import _PROXY_KEEPALIVE_DEFAULT_INTERVAL_S, _resolve_keepalive_interval_s

    monkeypatch.setenv("MAXIM_PROXY_KEEPALIVE_INTERVAL_S", "nan")
    assert _resolve_keepalive_interval_s() == _PROXY_KEEPALIVE_DEFAULT_INTERVAL_S


def test_the_cloud_cost_cap_override_treats_nan_as_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.models.language.cloud_dispatch import _routing_cost_cap

    monkeypatch.setenv("MAXIM_TEST_COST_CAP", "nan")
    assert _routing_cost_cap("MAXIM_TEST_COST_CAP", 5.0) == 5.0  # the config value, not a 0 that disables cloud


def test_the_sim_audio_salience_treats_nan_as_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.simulation import audio_orient_wiring

    baseline = audio_orient_wiring.sim_audio_salience_novelty()
    for var in ("MAXIM_SIM_AUDIO_SALIENCE", "MAXIM_SIM_AUDIO_NOVELTY"):
        monkeypatch.setenv(var, "nan")
    assert audio_orient_wiring.sim_audio_salience_novelty() == baseline  # the defaults, not 1.0


def test_the_nac_temporal_credit_weight_treats_nan_as_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.decisions.nac import NACConfig, _with_temporal_credit_weight_env

    monkeypatch.setenv("MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT", "nan")
    assert _with_temporal_credit_weight_env(NACConfig()).temporal_credit_weight == 0.3  # unchanged, not 1.0
    monkeypatch.setenv("MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT", "0.5")
    assert _with_temporal_credit_weight_env(NACConfig()).temporal_credit_weight == 0.5
