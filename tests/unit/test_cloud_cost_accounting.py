"""Two cost-accounting defects in the cloud path (#2052, #2053).

1. ``LLMRouter._invoke_backend``: a backend that takes the structured call (``complete_with_usage``) and returns an
   empty reply fell through to Path C, ``backend.complete(redacted_user)``. That was a second full call, retries and
   all, with no system prompt, no tier model, no tools or thinking, and an answer from it was never billed or
   audited. Every cloud failure (the SDK backends return an empty reply on failure) triggered it.
2. ``_AnthropicBackend``: Anthropic's ``input_tokens`` is the uncached part only. The parser read it as the total, so
   it subtracted the cache reads a second time and never billed the cache writes: every cached Claude call was
   under-charged, and the router's cost ceilings were enforced against the low number.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.models.language.anthropic_backend import _AnthropicBackend
from maxim.models.language.cloud_dispatch import DEFAULT_PRICING, load_pricing_table
from maxim.models.language.config import LLMConfig
from maxim.models.language.cost_tracker import CostTracker, ModelPricing
from maxim.models.language.router import LLMRouter
from maxim.models.language.types import LLMResponse

# ─── 1. no second call after an empty structured reply ─────────────────────


class _StructuredBackend:
    """A backend that takes the structured call; ``complete`` must never run after it."""

    requires_prompt_formatting = False  # as the cloud backends declare: structured system/user, not Path A
    supports_model_override = True

    def __init__(self, reply: LLMResponse) -> None:
        self.reply = reply
        self.structured_calls = 0
        self.plain_calls: list[str] = []

    def complete_with_usage(self, **_: Any) -> LLMResponse:
        self.structured_calls += 1
        return self.reply

    def complete(self, prompt: str, **_: Any) -> str:
        self.plain_calls.append(prompt)
        return "an answer made without the system prompt"


def _router() -> LLMRouter:
    cfg = dataclasses.replace(
        LLMConfig(),
        enabled=True,
        providers={
            "cloudy": {
                "type": "anthropic",
                "api_key_env": "UNUSED_KEY",
                "model": "claude-sonnet-4-6",
            }
        },
    )
    return LLMRouter(cfg)


def _invoke(router: LLMRouter, backend: Any, *, treat_as_cloud: bool = True) -> tuple[str, dict[str, Any] | None]:
    return router._invoke_backend(
        backend=backend,
        provider_key="cloudy",
        redacted_system="SYSTEM PROMPT",
        redacted_user="user turn",
        model="claude-sonnet-4-6",
        model_override=None,
        temperature=0.2,
        max_tokens=64,
        tools=None,
        thinking=None,
        stream=False,
        redaction_result=None,
        request_context=None,
        now=0.0,
        treat_as_cloud=treat_as_cloud,
    )


def test_an_empty_structured_reply_is_the_attempt_outcome_not_a_second_call():
    router = _router()
    backend = _StructuredBackend(LLMResponse(content=""))

    text, usage = _invoke(router, backend)

    assert (text, usage) == ("", None)
    assert backend.structured_calls == 1
    assert backend.plain_calls == [], "Path C re-sent the user turn alone after an empty structured reply"
    assert router.session_cost == 0.0


def test_an_empty_reply_that_used_tokens_is_billed_but_not_a_success():
    router = _router()
    state = router._provider_states["cloudy"]
    state.consecutive_errors = 3
    reply = LLMResponse(
        content="",
        input_tokens=1000,
        output_tokens=500,
        model="claude-sonnet-4-6",
        provider="cloudy",
        uncached_input_tokens=1000,
        stop_reason="max_tokens",
    )
    backend = _StructuredBackend(reply)

    text, usage = _invoke(router, backend)

    assert (text, usage) == ("", None)
    assert backend.plain_calls == []
    assert router.session_cost == pytest.approx((1000 * 3.00 + 500 * 15.00) / 1_000_000)
    assert state.consecutive_errors == 3, "an empty reply must not reset the provider's failure ramp"


def test_a_backend_without_the_structured_call_still_takes_path_c():
    class _PlainBackend:
        requires_prompt_formatting = False

        def __init__(self) -> None:
            self.prompts: list[str] = []

        def complete(self, prompt: str, **_: Any) -> str:
            self.prompts.append(prompt)
            return "plain answer"

    router = _router()
    backend = _PlainBackend()

    text, usage = _invoke(router, backend, treat_as_cloud=False)

    assert (text, usage) == ("plain answer", None)
    assert backend.prompts == ["user turn"]


def test_a_structured_answer_bills_its_cache_writes():
    router = _router()
    reply = LLMResponse(
        content="ok",
        input_tokens=6200,
        output_tokens=10,
        model="claude-sonnet-4-6",
        provider="cloudy",
        cached_input_tokens=5000,
        uncached_input_tokens=200,
        cache_write_input_tokens=1000,
    )

    text, usage = _invoke(router, _StructuredBackend(reply))

    assert text == "ok"
    assert usage is not None
    assert usage["cache_write_input_tokens"] == 1000
    # 200 uncached x $3 + 5000 read x $0.30 + 1000 written x $3.75 + 10 out x $15, per 1M tokens
    expected = (200 * 3.00 + 5000 * 0.30 + 1000 * 3.75 + 10 * 15.00) / 1_000_000
    assert usage["cost_usd"] == pytest.approx(expected)
    assert router.session_cost == pytest.approx(expected)


# ─── 2. Anthropic's usage counts ───────────────────────────────────────────


def _anthropic() -> _AnthropicBackend:
    return _AnthropicBackend(LLMConfig(), provider_key="anthropic")


def _usage(uncached: int, read: int, write: int, out: int = 7) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=uncached,
        output_tokens=out,
        cache_read_input_tokens=read,
        cache_creation_input_tokens=write,
    )


def test_parse_reports_anthropics_three_disjoint_input_counts():
    resp = SimpleNamespace(
        usage=_usage(200, 5000, 1000),
        content=[SimpleNamespace(type="text", text="hello")],
        stop_reason="end_turn",
        id="msg_1",
    )

    r = _anthropic()._parse_response(resp, "claude-sonnet-4-6", 0.0)

    assert r.input_tokens == 6200, "input_tokens must be the total: uncached + cache reads + cache writes"
    assert r.uncached_input_tokens == 200
    assert r.cached_input_tokens == 5000
    assert r.cache_write_input_tokens == 1000


def test_parse_tolerates_absent_cache_counts():
    resp = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=120, output_tokens=3, cache_read_input_tokens=None),
        content=[SimpleNamespace(type="text", text="hi")],
        stop_reason="end_turn",
        id="msg_2",
    )

    r = _anthropic()._parse_response(resp, "claude-sonnet-4-6", 0.0)

    assert (r.input_tokens, r.uncached_input_tokens, r.cached_input_tokens, r.cache_write_input_tokens) == (
        120,
        120,
        0,
        0,
    )


def test_parse_without_a_usage_block_counts_nothing():
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="hi")],
        stop_reason="end_turn",
        id="msg_3",
    )

    r = _anthropic()._parse_response(resp, "claude-sonnet-4-6", 0.0)

    assert (r.input_tokens, r.uncached_input_tokens, r.cached_input_tokens, r.cache_write_input_tokens) == (0, 0, 0, 0)


def test_the_streamed_path_counts_the_same_way():
    class _Stream:
        def __init__(self, events: list[Any]) -> None:
            self.events = events

        def __enter__(self) -> _Stream:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def __iter__(self):
            return iter(self.events)

    events = [
        SimpleNamespace(type="message_start", message=SimpleNamespace(id="msg_3", usage=_usage(200, 5000, 1000))),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="streamed")),
        SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="end_turn"), usage=_usage(0, 0, 0)),
    ]
    backend = _anthropic()
    backend._client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **_: _Stream(events)))

    r = backend._stream_response({"model": "claude-sonnet-4-6"}, 0.0)

    assert r.content == "streamed"
    assert (r.input_tokens, r.uncached_input_tokens, r.cached_input_tokens, r.cache_write_input_tokens) == (
        6200,
        200,
        5000,
        1000,
    )


# ─── the cost ledger prices each part ──────────────────────────────────────


def _tracker() -> CostTracker:
    return CostTracker(dict(DEFAULT_PRICING))


def test_cache_writes_bill_at_the_write_price():
    cost = _tracker().estimate_cost(
        "claude-sonnet-4-6",
        input_tokens=6200,
        output_tokens=0,
        cached_input_tokens=5000,
        uncached_input_tokens=200,
        cache_write_input_tokens=1000,
    )

    assert cost == pytest.approx((200 * 3.00 + 5000 * 0.30 + 1000 * 3.75) / 1_000_000)


def test_an_entry_without_a_write_price_bills_writes_at_the_input_price():
    tracker = CostTracker({"m": ModelPricing(2.0, 8.0, 0.2)})

    cost = tracker.estimate_cost(
        "m", 1000, 0, cached_input_tokens=0, uncached_input_tokens=0, cache_write_input_tokens=1000
    )

    assert cost == pytest.approx(1000 * 2.0 / 1_000_000)


def test_writes_alone_are_not_billed_twice_through_the_total_fallback():
    # The "no split given" fallback bills input_tokens as uncached; it must not fire when only writes are given.
    cost = _tracker().estimate_cost(
        "claude-sonnet-4-6", 1000, 0, cached_input_tokens=0, uncached_input_tokens=0, cache_write_input_tokens=1000
    )

    assert cost == pytest.approx(1000 * 3.75 / 1_000_000)


def test_the_default_claude_prices_are_anthropics_list_prices():
    # (input, output, cache read, cache write) per 1M tokens
    assert DEFAULT_PRICING["claude-sonnet-4-6"] == ModelPricing(3.00, 15.00, 0.30, 3.75)
    assert DEFAULT_PRICING["claude-haiku-4-5-20251001"] == ModelPricing(1.00, 5.00, 0.10, 1.25)
    assert DEFAULT_PRICING["claude-opus-4-6"] == ModelPricing(5.00, 25.00, 0.50, 6.25)


def test_every_default_claude_entry_prices_its_cache_writes():
    for model, pricing in DEFAULT_PRICING.items():
        if model.startswith("claude-"):
            assert pricing.cache_write_price == pytest.approx(pricing.input_price * 1.25), model


def test_a_configured_write_price_is_read():
    cfg = SimpleNamespace(pricing={"custom": {"input_price": 1.0, "output_price": 2.0, "cache_write_price": 1.5}})

    assert load_pricing_table(cfg)["custom"].cache_write_price == 1.5
