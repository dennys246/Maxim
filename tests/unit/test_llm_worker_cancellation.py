"""Reproducer + regression guards for the LLMWorker cancellation leak.

**The bug (Plan 3.5 R1):** when ``LLMWorker._call_llm_with_timeout``
abandons a future via ``future.cancel()``, the orphaned background
thread is still executing inside ``LLMRouter._inference_lock``.
``future.cancel()`` only sets a flag on a running future — it does not
stop the thread. The running thread holds ``_inference_lock`` until the
underlying backend call returns (observed in prod: Cloudflare 524 at
~125s), blocking every subsequent LLM call.

**What this file tests:**

1. When a slow backend holds ``_inference_lock`` and the agent-level
   timeout fires, the worker returns a ``{"_timeout": True}`` fallback.
   (This already works.)

2. **After the timeout fires, ``_inference_lock`` is released.** This
   currently FAILS — the orphan thread is still inside the ``with``
   block. Passes after R4 wires cancellation through the backend.

3. **After the timeout fires, ``_provider_states`` is not polluted**
   with a phantom failure from the eventual orphan-thread error. This
   currently FAILS. Passes after R4.

4. **A second call made after a cancellation does not block for the
   full duration of the first (orphaned) call.** This is the real-world
   symptom that the stress test exposed. Currently FAILS.

These tests use a real ``LLMRouter`` with a mocked ``_invoke_backend``
that blocks on a controllable :class:`threading.Event`. That gives us
full control over timing without depending on a real HTTP path.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any
from unittest.mock import patch

import pytest

from maxim.agents.llm_worker import (
    DEFAULT_LLM_CALL_TIMEOUT_S,
    LLMWorker,
    _read_llm_call_timeout_env,
)
from maxim.models.language.config import LLMConfig
from maxim.models.language.router import LLMRouter
from maxim.models.language.types import ProviderState
from maxim.utils.call_identity import CallRole


def _make_router() -> LLMRouter:
    """Real LLMRouter with one fake provider, no real backend init."""
    cfg = dataclasses.replace(
        LLMConfig(),
        enabled=True,
        providers={
            "fake-peer": {
                "type": "maxim_peer",
                "base_url": "http://127.0.0.1:9999/v1",
                "api_key_env": "FAKE_KEY",
                "model": "fake-model",
                "allow_local_endpoints": True,
                "pricing_required": False,
            }
        },
    )
    router = LLMRouter(cfg)
    router._provider_states.setdefault("fake-peer", ProviderState())
    return router


def _make_worker(router: LLMRouter, timeout_s: float) -> LLMWorker:
    """LLMWorker wired to the real router, with a tight agent-level timeout."""
    worker = LLMWorker(llm=router, llm_timeout_s=timeout_s, role=CallRole.AUT)
    worker.start()
    return worker


@pytest.fixture
def blocking_backend():
    """A mock for ``router._invoke_backend`` that blocks on a released Event.

    Yields ``(release_event, call_started_event, call_count, fake, diag)``:
    - ``release_event``: set by the test to unblock the mock.
    - ``call_started_event``: set by the mock when it begins blocking.
    - ``call_count``: list whose length tracks how many times the mock
      was entered (use ``len(call_count)`` to count).
    - ``fake``: the side_effect callable to patch onto _invoke_backend.
    - ``diag``: a dict the mock populates with diagnostic state (the
      Event reference it observed via current_cancel_event, plus poll
      counts) so failing tests can prove whether ContextVar propagation
      worked or not.
    """
    release_event = threading.Event()
    call_started = threading.Event()
    call_count: list[int] = []
    diag: dict[str, Any] = {
        "observed_event": None,  # the Event the mock saw via current_cancel_event
        "polls": 0,  # how many times we checked is_cancelled
        "saw_cancelled": False,
    }

    def fake_invoke_backend(**kwargs):
        call_count.append(1)
        call_started.set()
        # Capture diagnostic state so tests can assert on what the
        # orphan thread actually saw via the ContextVar.
        from maxim.utils.cancellation import current_cancel_event
        from maxim.models.language.types import BackendDown

        diag["observed_event"] = current_cancel_event()

        while not release_event.is_set():
            diag["polls"] += 1
            ev = current_cancel_event()
            if ev is not None and ev.is_set():
                diag["saw_cancelled"] = True
                raise BackendDown(
                    "fake-peer",
                    fix_hint="cancelled by test",
                )
            time.sleep(0.01)
        return "fake response", {"prompt_tokens": 1, "completion_tokens": 1}

    yield release_event, call_started, call_count, fake_invoke_backend, diag


def test_timeout_returns_fallback(blocking_backend):
    """Baseline: the agent-level timeout fires and returns ``_timeout: True``.

    This already works in the pre-fix code and serves as a sanity check.
    """
    release, started, count, fake, diag = blocking_backend
    router = _make_router()
    worker = _make_worker(router, timeout_s=1.0)

    try:
        with patch.object(router, "_invoke_backend", side_effect=fake):
            result = worker._call_llm_with_timeout(
                prompt="test",
                temperature=0.0,
                max_tokens=10,
            )
        assert result is not None
        assert result.get("_timeout") is True
        assert started.is_set(), "mock backend was never called"
    finally:
        release.set()
        worker.stop()


def test_a_timed_out_retry_reports_the_timeout_it_ran_under(blocking_backend):
    """D9 (B2 #1352): the timeout marker reports the timeout the call ran under. Before, a retry with an override
    reported the worker's base timeout, so the next retry offered to double the base again and never passed 2x."""
    release, started, count, fake, diag = blocking_backend
    router = _make_router()
    worker = _make_worker(router, timeout_s=0.5)

    try:
        with patch.object(router, "_invoke_backend", side_effect=fake):
            result = worker._call_llm_with_timeout(prompt="test", temperature=0.0, max_tokens=10, timeout_override=1.0)
        assert result == {"_timeout": True, "_timeout_s": 1.0}
    finally:
        release.set()
        worker.stop()


def test_inference_lock_released_after_timeout(blocking_backend):
    """**Load-bearing regression guard for Plan 3.5.**

    When the agent-level timeout fires, ``_inference_lock`` must be
    released within a reasonable window. Pre-fix: the orphan thread
    holds the lock indefinitely until the backend call returns.
    Post-fix (R4): the orphan thread sees the cancellation event on
    its next check and raises, unwinding the ``with`` block cleanly.
    """
    release, started, count, fake, diag = blocking_backend
    router = _make_router()
    worker = _make_worker(router, timeout_s=1.0)

    try:
        with patch.object(router, "_invoke_backend", side_effect=fake):
            result = worker._call_llm_with_timeout(
                prompt="test",
                temperature=0.0,
                max_tokens=10,
            )
            assert result.get("_timeout") is True
            # Give the fix up to 5s to cascade through cancellation →
            # BackendDown → router unwinds _inference_lock. A correct
            # fix should release the lock within ~100ms of the timeout;
            # 5s is generous tolerance for slow CI hardware.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if not router._inference_lock.locked():
                    break
                time.sleep(0.05)
            # Diagnostic snapshot used by the assertion message so a
            # CI failure tells us EXACTLY which step of the propagation
            # broke instead of just "lock still held".
            observed = diag["observed_event"]
            polls = diag["polls"]
            saw = diag["saw_cancelled"]
            assert not router._inference_lock.locked(), (
                "_inference_lock is still held after agent-level timeout. "
                f"diag: orphan_observed_cancel_event_in_context={observed is not None}, "
                f"orphan_polled_is_cancelled_n_times={polls}, "
                f"orphan_saw_cancelled_True={saw}. "
                "If observed=False → contextvars.copy_context().run is not "
                "propagating the binding. If polls>0 but saw=False → cancel_event.set() "
                "in the parent did not flip the orphan's view of the Event "
                "(reference identity issue). See Plan 3.5 R4."
            )
    finally:
        release.set()
        worker.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Plan 3.5 R4 — end-to-end cancellation propagation
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def stuck_backend():
    """Backend mock that can ONLY be unblocked via the cancellation event,
    not via an external release signal. Exposes the worst case: an
    orphan thread that has no other exit path.
    """
    call_started = threading.Event()

    def fake_invoke_backend(**kwargs):
        call_started.set()
        from maxim.utils.cancellation import is_cancelled
        from maxim.models.language.types import BackendDown

        deadline = time.monotonic() + 10.0  # safety cap
        while time.monotonic() < deadline:
            if is_cancelled():
                raise BackendDown("fake-peer", fix_hint="cancelled by test")
            time.sleep(0.01)
        raise TimeoutError("stuck_backend hit 10s safety cap — cancellation never fired")

    return call_started, fake_invoke_backend


def test_cancellation_propagates_to_stuck_backend_under_500ms(stuck_backend):
    """**The R4 end-to-end proof.** With cancellation wiring in place,
    a stuck backend must observe the cancel event and unwind
    ``_inference_lock`` within ~500ms of the agent-level timeout firing.
    """
    started, fake = stuck_backend
    router = _make_router()
    worker = _make_worker(router, timeout_s=1.0)

    try:
        with patch.object(router, "_invoke_backend", side_effect=fake):
            t0 = time.monotonic()
            result = worker._call_llm_with_timeout(prompt="test", temperature=0.0, max_tokens=10)
            total_elapsed = time.monotonic() - t0
            assert result.get("_timeout") is True
            # Lock should release within 500ms of the timeout
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                if not router._inference_lock.locked():
                    break
                time.sleep(0.01)
            assert not router._inference_lock.locked(), (
                "Orphan did not observe cancellation Event within 500ms — "
                "check contextvars.copy_context().run wrapping in _call_llm_with_timeout"
            )
            assert total_elapsed < 3.0, (
                f"Total elapsed {total_elapsed:.2f}s — orphan was not cancelled (10s safety cap hit?)"
            )
    finally:
        worker.stop()


def test_second_call_not_blocked_by_cancelled_orphan(stuck_backend):
    """**Regression guard for the stacked-60s-timeout cascade from trace2.**

    After the first call's cancellation, the second call must acquire
    ``_inference_lock`` without waiting for the orphan's 10s safety cap.
    It may hit its own 1s timeout, but must NOT stack behind the first.
    """
    started, fake = stuck_backend
    router = _make_router()
    worker = _make_worker(router, timeout_s=1.0)

    try:
        with patch.object(router, "_invoke_backend", side_effect=fake):
            r1 = worker._call_llm_with_timeout(prompt="first", temperature=0.0, max_tokens=10)
            assert r1.get("_timeout") is True

            # Give the orphan a moment to observe cancellation and unwind
            time.sleep(0.2)
            assert not router._inference_lock.locked()

            # Second call should complete within ~1.5s (its own 1s timeout + overhead)
            t1 = time.monotonic()
            r2 = worker._call_llm_with_timeout(prompt="second", temperature=0.0, max_tokens=10)
            second_elapsed = time.monotonic() - t1
            assert second_elapsed < 2.0, f"second call took {second_elapsed:.2f}s — blocked behind orphan"
            assert r2.get("_timeout") is True
    finally:
        worker.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Plan 3.5 R2 — timeout alignment
# ─────────────────────────────────────────────────────────────────────────────


def test_default_llm_call_timeout_is_300s():
    """The default agent-level LLM call timeout is 300s (Plan 3.5 R2).

    Regression guard: if this is ever changed back to 60s or another
    value below the HTTP layer's _INFERENCE_PROXY_TIMEOUT_S, the
    stacked-timeout cascade from Plan 3.5's evidence section returns.
    """
    assert DEFAULT_LLM_CALL_TIMEOUT_S == 300.0


def test_env_var_unset_returns_default(monkeypatch):
    """Unset env var → fallback to the default, clamped like any value (D9, B2 #1352: a fallback below the floor
    used to come back as is)."""
    monkeypatch.delenv("MAXIM_LLM_CALL_TIMEOUT_S", raising=False)
    assert _read_llm_call_timeout_env() == DEFAULT_LLM_CALL_TIMEOUT_S
    assert _read_llm_call_timeout_env(fallback=420.0) == 420.0
    assert _read_llm_call_timeout_env(fallback=42.0) == 300.0


def test_env_var_parseable_value_wins(monkeypatch):
    """Valid numeric env var (within the allowed range) overrides the fallback."""
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "600")
    assert _read_llm_call_timeout_env() == 600.0
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "450.5")
    assert _read_llm_call_timeout_env() == 450.5


def test_env_var_clamped_to_min(monkeypatch, caplog):
    """Plan 3.5 R6 review: values below 300s are clamped up to 300s
    (the HTTP layer's _INFERENCE_PROXY_TIMEOUT_S). The agent-level
    timeout MUST be strictly above the HTTP layer or the 'HTTP fires
    first' contract from Plan 3.5 is violated.
    """
    import logging

    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "60")
    with caplog.at_level(logging.WARNING):
        assert _read_llm_call_timeout_env() == 300.0
    # The clamp-up should come with a loud, specific warning that mentions
    # the contract by name so operators understand why their override was
    # ignored.
    assert any("HTTP fires first" in rec.message for rec in caplog.records), (
        "Clamp-up below HTTP floor must emit a contract-violation warning"
    )


def test_env_var_clamped_to_max(monkeypatch):
    """Values above 1800.0 are clamped down to 1800.0 (30 minutes absolute max)."""
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "3600")
    assert _read_llm_call_timeout_env() == 1800.0


def test_env_var_at_floor_passes_through(monkeypatch):
    """The exact floor value (300s, matching _INFERENCE_PROXY_TIMEOUT_S)
    is the minimum allowed override. Any value at or above the floor
    passes through unchanged."""
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "300")
    assert _read_llm_call_timeout_env() == 300.0
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "301")
    assert _read_llm_call_timeout_env() == 301.0


def test_env_var_unparseable_returns_fallback(monkeypatch):
    """Garbage in env var → fallback, not a crash."""
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "not-a-number")
    assert _read_llm_call_timeout_env() == DEFAULT_LLM_CALL_TIMEOUT_S


def test_llm_worker_uses_env_override(monkeypatch):
    """Constructing an LLMWorker with no explicit timeout reads the env var.

    Uses 600s (above the 300s floor) — operators who genuinely want a
    LARGER agent-level safety net (e.g., for a slow CPU-only model) set
    the env var to extend the timeout, not shorten it.
    """
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "600")
    router = _make_router()
    worker = LLMWorker(llm=router, role=CallRole.AUT)  # no explicit llm_timeout_s
    try:
        assert worker._llm_timeout == 600.0
    finally:
        worker.stop()


def test_llm_worker_explicit_arg_wins_over_env(monkeypatch):
    """An explicit ``llm_timeout_s`` parameter overrides the env var.

    Internal callers (test fixtures, sim helpers) bypass the env-var
    clamp because they need to drive timing-sensitive tests with values
    far below the operator-facing floor. The clamp is enforced ONLY for
    operator-supplied configuration via env var.
    """
    monkeypatch.setenv("MAXIM_LLM_CALL_TIMEOUT_S", "600")
    router = _make_router()
    worker = LLMWorker(llm=router, llm_timeout_s=45.0, role=CallRole.AUT)
    try:
        # Explicit arg bypasses the env clamp by design — internal API.
        assert worker._llm_timeout == 45.0
    finally:
        worker.stop()


def test_llm_worker_defaults_to_300s_when_neither_set(monkeypatch):
    """With no env var and no explicit arg, default is 300s."""
    monkeypatch.delenv("MAXIM_LLM_CALL_TIMEOUT_S", raising=False)
    router = _make_router()
    worker = LLMWorker(llm=router, role=CallRole.AUT)
    try:
        assert worker._llm_timeout == DEFAULT_LLM_CALL_TIMEOUT_S
        assert worker._llm_timeout == 300.0
    finally:
        worker.stop()


# ─── Plan 4 A.2, re-pointed by #1227: the BOUND identity propagates ───────


def test_set_context_binding_propagates_into_worker_thread():
    """**Load-bearing regression guard for Plan 4 A.2, re-pointed by #1227.**

    The caller's boundary-bound RequestContext (``context_scope``) must
    reach the dispatch thread: ``_call_llm_with_timeout`` runs the call in
    a ``contextvars.copy_context()`` copy, so the worker thread's
    ``current_context()`` is the BOUND identity. Before #1227 the worker
    re-bound the contextvar from the request dict, so the dict's agent
    label (``llm_worker`` on every AUT planning call) replaced the bound
    agent_id; that dict-wins re-bind was the defect (owner decision I1).
    Now the dict only layers its routing fields and names the
    ``component``, and the worker's own role is claimed by the dispatch.

    Pre-Plan-4 (Phase D): nothing propagated, so ``peer_backend_call``
    logged agent_id=null. This test fails on both of those shapes.
    """
    import threading

    from maxim.agents.llm_worker import _normalize_request_context
    from maxim.utils.http import context_scope, new_request_context

    router = _make_router()
    worker = _make_worker(router, timeout_s=5.0)

    observed: dict[str, Any] = {"contextvar_ctx": None, "normalized": None, "called": threading.Event()}

    def fake_invoke_backend(**kwargs):
        # Read INSIDE the dispatch thread: the critical boundary check.
        from maxim.utils.http import current_context

        observed["contextvar_ctx"] = current_context()
        observed["normalized"] = _normalize_request_context(kwargs.get("request_context"))
        observed["called"].set()
        return "fake response", {"prompt_tokens": 1, "completion_tokens": 1}

    try:
        with patch.object(router, "_invoke_backend", side_effect=fake_invoke_backend):
            with context_scope(new_request_context(agent_id="npc-mother", session_id="sim-42")):
                result = worker._call_llm_with_timeout(
                    prompt="hi",
                    temperature=0.0,
                    max_tokens=1,
                    request_context={
                        "request_id": "r-plan4-a2",
                        "agent": "llm_worker",
                        "lane": "large",
                    },
                )
            assert observed["called"].wait(timeout=3.0), "mock _invoke_backend was not called"
            ctx = observed["contextvar_ctx"]
            assert ctx is not None, "current_context() returned None inside the dispatch thread: the copy lost it"
            assert ctx.agent_id == "npc-mother"
            assert ctx.session_id == "sim-42"
            norm = observed["normalized"]
            assert norm.agent_id == "npc-mother"  # the bound id, never the dict's label
            assert norm.component == "llm_worker"
            assert norm.role == "aut"  # the worker's own role, claimed by the router's dispatch
            assert norm.request_id == "r-plan4-a2"
            assert norm.lane == "large"
            # Note: we do not assert on `result` because the fake
            # _invoke_backend returns plain text that the router's JSON
            # extraction can't parse — this test's concern is the
            # contextvar propagation, not the response shape.
            _ = result
    finally:
        worker.stop()


def test_set_context_binding_is_reset_between_sequential_calls():
    """Regression guard: sequential calls must not leak identity state (#1227 re-point).

    Each call carries the scope bound around IT, and a dict's ``agent_id`` key never becomes the identity: a call
    with no bound scope is ``unattributed`` even right after a bound one. Leaking the first call's agent_id into
    later calls would be worse than a blank (stale data attributed to the wrong agent). The caller's own binding
    is untouched after the calls: the worker no longer writes the contextvar at all.
    """
    import threading

    from maxim.agents.llm_worker import _normalize_request_context
    from maxim.utils.http import context_scope, current_context, new_request_context
    from maxim.utils.call_identity import UNATTRIBUTED_AGENT_ID

    router = _make_router()
    worker = _make_worker(router, timeout_s=5.0)

    observed_agents: list[str | None] = []
    called = threading.Event()

    def fake_invoke_backend(**kwargs):
        observed_agents.append(_normalize_request_context(kwargs.get("request_context")).agent_id)
        called.set()
        return "fake", {"prompt_tokens": 1, "completion_tokens": 1}

    def _call(prompt: str, dict_agent: str, request_id: str) -> None:
        called.clear()
        worker._call_llm_with_timeout(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1,
            request_context={"agent_id": dict_agent, "request_id": request_id},
        )
        assert called.wait(timeout=3.0)

    try:
        with patch.object(router, "_invoke_backend", side_effect=fake_invoke_backend):
            with context_scope(new_request_context(agent_id="agent-A")):
                _call("first", "dict-label-1", "r1")
            with context_scope(new_request_context(agent_id="agent-B")):
                _call("second", "dict-label-2", "r2")
            _call("third", "dict-label-3", "r3")  # nothing bound

            assert observed_agents == ["agent-A", "agent-B", UNATTRIBUTED_AGENT_ID], (
                f"identity leaked between sequential calls, or a dict key became it: {observed_agents}"
            )
            assert current_context() is None, "the worker left a binding on the caller's thread"
    finally:
        worker.stop()


def test_outbound_headers_populate_from_bound_context():
    """Integration-ish check: when set_context has bound a RequestContext,
    ``utils/http._build_headers`` populates X-Maxim-Agent-Id on internal
    endpoints. This is the operator-visible effect — peer trace correlation
    across nodes.
    """
    from maxim.utils.http import (
        HTTPEndpoint,
        RequestContext,
        _build_headers,
        reset_context,
        set_context,
    )

    internal_ep = HTTPEndpoint(
        name="test-internal",
        base_url="http://127.0.0.1:9999",
        default_headers={},
        internal=True,
    )
    external_ep = HTTPEndpoint(
        name="test-external",
        base_url="https://example.com",
        default_headers={},
        internal=False,
    )

    bound = RequestContext(
        request_id="r-hdrs",
        agent_id="npc-outbound",
        session_id="sim-outbound",
        lane="large",
    )
    token = set_context(bound)
    try:
        internal_headers = _build_headers(internal_ep, None, None)
        external_headers = _build_headers(external_ep, None, None)
    finally:
        reset_context(token)

    # Internal endpoint gets the agent_id + session_id
    assert internal_headers.get("X-Maxim-Agent-Id") == "npc-outbound"
    assert internal_headers.get("X-Maxim-Session-Id") == "sim-outbound"
    assert internal_headers.get("X-Maxim-Request-Id") == "r-hdrs"
    # External endpoint never sees X-Maxim-* (SSRF-style isolation)
    assert "X-Maxim-Agent-Id" not in external_headers
    assert "X-Maxim-Session-Id" not in external_headers
