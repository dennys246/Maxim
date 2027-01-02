"""Tests for the two-stage probe (Plan 2 R2c).

Stage 1 = liveness (GET /v1/models). Stage 2 = readiness (tiny POST
/v1/chat/completions). Stage 2 only runs when enable_stage2=True and
stage 1 returned ok. Non-HTTP exceptions in stage 2 fall back to
stage-1 ok + WARN log.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from maxim.models.language.maxim_peer_backend import _MaximPeerBackend
from maxim.models.language.types import INFERENCE_BROKEN_BACKOFF_S
from maxim.models.language.maxim_peer_backend import _probe_stage2_readiness
from maxim.runtime.probe_cache import load_cache, ttl_for_outcome
from maxim.utils import http as _http


def _probe(url: str, *, enable_stage2: bool = False, model_name: str = "default"):
    """Run :meth:`_MaximPeerBackend.health_check` via the ``for_url``
    factory. Plan 3 R2.6 deleted the standalone ``probe_llm_server`` —
    all probe paths now funnel through the backend."""
    return _MaximPeerBackend.for_url(url, model=model_name).health_check(
        enable_stage2=enable_stage2,
    )


@pytest.fixture
def _fresh_home(tmp_path, monkeypatch):
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    from maxim.utils.paths import _reset_caches

    _reset_caches()
    yield tmp_path
    _reset_caches()


# ── TTL table ─────────────────────────────────────────────────────────────


def test_ttl_inference_broken_matches_backoff_constant():
    assert ttl_for_outcome("inference_broken") == INFERENCE_BROKEN_BACKOFF_S
    assert ttl_for_outcome("inference_broken") == 15.0


def test_ttl_ok_default_60():
    assert ttl_for_outcome("ok") == 60.0


def test_ttl_auth_rejected_60():
    assert ttl_for_outcome("auth_rejected") == 60.0


def test_ttl_unknown_outcome_default_60():
    assert ttl_for_outcome("martian-weather") == 60.0


# ── Stage-2 probe outcomes ────────────────────────────────────────────────


class _FakeResp:
    def __init__(self, status: int):
        self.status = status


def test_stage2_ok_returns_ok():
    with patch.object(_http, "fetch_url", return_value=_FakeResp(200)):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome == "ok"


def test_stage2_names_the_leaders_config_refusal_in_its_detail():
    """D1: a leader whose config.json does not load answers stage 2 with a typed 503; the probe's detail names the
    leader-side fix, so doctor's node row and `maxim peer test` show it instead of only "chat endpoint broken"."""
    import json

    from maxim.runtime.llm_server import CONFIG_JSON_UNLOADABLE_TYPE
    from maxim.utils.http import Response

    err = _http.HTTPServerError("peer", status=503, fix_hint="upstream may be restarting")
    body = json.dumps({"error": "config.json on this leader does not load", "type": CONFIG_JSON_UNLOADABLE_TYPE})
    err.response = Response(status=503, headers={}, content=body.encode(), elapsed_ms=1.0, endpoint="p", request_id="r")
    with patch.object(_http, "fetch_url", side_effect=err):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome == "inference_broken"
    assert "config.json does not load" in r.detail and "maxim doctor` on the leader" in r.detail
    assert "HTTPServerError" not in r.detail


@pytest.mark.parametrize(
    ("status", "body_type"),
    [(503, "some_other_type"), (500, "config_json_unloadable"), (502, "config_json_unloadable")],
    ids=["other-typed-503", "config-type-on-500", "config-type-on-502"],
)
def test_stage2_reads_the_config_refusal_only_from_a_503_with_its_type(status, body_type):
    """D1: the refusal is the 503 AND the type together; anything else keeps the generic stage-2 detail."""
    import json

    from maxim.utils.http import Response

    err = _http.HTTPServerError("peer", status=status, fix_hint="upstream crashed")
    body = json.dumps({"error": "x", "type": body_type})
    err.response = Response(
        status=status, headers={}, content=body.encode(), elapsed_ms=1.0, endpoint="p", request_id="r"
    )
    with patch.object(_http, "fetch_url", side_effect=err):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome == "inference_broken"
    assert "config.json does not load" not in r.detail
    assert "HTTPServerError" in r.detail


def test_stage2_http_500_returns_inference_broken():
    err = _http.HTTPServerError("peer", status=500, fix_hint="upstream crashed")
    with patch.object(_http, "fetch_url", side_effect=err):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome == "inference_broken"
    assert "stage2" in r.detail


def test_stage2_timeout_returns_inference_broken():
    err = _http.HTTPTimeout("peer", fix_hint="timed out")
    with patch.object(_http, "fetch_url", side_effect=err):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome == "inference_broken"


def test_stage2_non_http_exception_falls_back_to_ok():
    # Library bug or JSON parse error — must not make system look dead.
    with patch.object(_http, "fetch_url", side_effect=ValueError("parse bomb")):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome == "ok"
    assert "fallback" in r.detail


def test_fix1_stage2_auth_rejected_not_inference_broken():
    """Fix #1: HTTPAuthError on stage 2 must classify as auth_rejected,
    not inference_broken. The auth-gated chat endpoint is alive and the
    operator needs to rotate the key — not wait for 'model to load'."""
    err = _http.HTTPAuthError("peer", status=401, fix_hint="bad key")
    with patch.object(_http, "fetch_url", side_effect=err):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome == "auth_rejected"
    assert r.outcome != "inference_broken"


def test_fix1_stage2_rate_limited_not_inference_broken():
    """Fix #1: HTTPRateLimited on stage 2 must not classify as
    inference_broken. Throttled peer is alive, just busy."""
    err = _http.HTTPRateLimited("peer", status=429, retry_after_s=2.0)
    with patch.object(_http, "fetch_url", side_effect=err):
        r = _probe_stage2_readiness("http://127.0.0.1:8080/v1", None, "mistral-7b")
    assert r.outcome != "inference_broken"
    assert r.outcome == "other"  # alongside other throttle signals


def test_fix10_probe_correlation_id_in_events():
    """Fix #10: probe_started + probe_completed carry a shared probe_id
    so concurrent probes can be matched in structured log output. R2.6
    moved the emission into ``_MaximPeerBackend.health_check`` but the
    event shape stays identical."""
    from maxim.utils.structured_logging import get_abstraction_buffer

    buf = get_abstraction_buffer()
    buf.clear()
    with patch.object(_http, "fetch_url", return_value=_FakeResp(200)):
        _probe("http://127.0.0.1:8080/v1", enable_stage2=False)
    started = buf.get_by_event("probe_started", n=5)
    completed = buf.get_by_event("probe_completed", n=5)
    assert started and completed
    # Compact shape is flat-ish — look for probe_id on each record.
    start_ids = {r.get("probe_id") for r in started} | {
        r.get("data", {}).get("probe_id") for r in started if isinstance(r.get("data"), dict)
    }
    completed_ids = {r.get("probe_id") for r in completed} | {
        r.get("data", {}).get("probe_id") for r in completed if isinstance(r.get("data"), dict)
    }
    # At least one matching id in both sets.
    matching = (start_ids & completed_ids) - {None}
    assert matching, f"no matching probe_id between start {start_ids} and completed {completed_ids}"


# ── End-to-end health_check with enable_stage2 (Plan 3 R2.6) ──────────────


def test_health_check_stage2_disabled_preserves_stage1_ok():
    with patch.object(_http, "fetch_url", return_value=_FakeResp(200)):
        r = _probe("http://127.0.0.1:8080/v1", enable_stage2=False)
    assert r.outcome == "ok"


def test_health_check_stage2_inference_broken():
    # Stage 1 = 200, stage 2 = 500
    call_count = [0]

    def _responses(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            return _FakeResp(200)
        raise _http.HTTPServerError("peer", status=500, fix_hint="broken")

    with patch.object(_http, "fetch_url", side_effect=_responses):
        r = _probe("http://127.0.0.1:8080/v1", enable_stage2=True, model_name="mistral-7b")
    assert r.outcome == "inference_broken"


def test_health_check_stage2_ok_when_both_succeed():
    with patch.object(_http, "fetch_url", return_value=_FakeResp(200)):
        r = _probe("http://127.0.0.1:8080/v1", enable_stage2=True, model_name="mistral-7b")
    assert r.outcome == "ok"


# ── Corrupted cache handling ──────────────────────────────────────────────


def test_load_cache_corrupt_returns_empty_and_warns(_fresh_home, caplog):
    import logging

    cache_path = _fresh_home / "util" / "last_probe_status.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("{not valid json")

    with caplog.at_level(logging.WARNING, logger="maxim.runtime.probe_cache"):
        result = load_cache()
    assert result == {}
    assert any("probe_cache load failed" in rec.message for rec in caplog.records)


def test_load_cache_missing_file_returns_empty_no_warn(_fresh_home, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="maxim.runtime.probe_cache"):
        result = load_cache()
    assert result == {}
    assert not any("failed" in rec.message for rec in caplog.records)
