"""#1750: a model that answered with nothing usable still saw the held messages, so the turn counts toward eviction.

A held inbound message is evicted after ``RENDER_LIMIT`` turns that showed it without acting on it. Before #1750 the
worker counted a turn only when the router returned a dict; a reply the router could not use (JSON it could not
salvage) returned ``None`` and read as "no call", so the message was shown again uncounted. Now every backend call
that answered is recorded (``cloud_redaction.record_dispatches``), and an unusable reply counts. An empty answer is a
failed attempt to the router (owner decision 2026-11-28: non-empty replies only), so it stays uncounted, the safe
direction.
"""

from __future__ import annotations

from maxim.utils.input_source import InputSource

from typing import Any

import pytest

from tests.unit.test_cloud_redaction_sections import _request, _router
from maxim.utils.call_identity import CallRole


def _run_one_turn(router: Any) -> tuple[Any, Any]:
    from maxim.agents.llm_worker import LLMWorker
    from maxim.agents.percept_factory import make_text_percept
    from maxim.runtime.loop_external import ExternalInbox

    inbox = ExternalInbox()
    inbox.on_percept(
        make_text_percept("meet at noon", source="comms:api", sender="api_user", origin=InputSource.UNKNOWN)
    )
    worker = LLMWorker(llm=router, n_ctx=8192, role=CallRole.AUT)
    worker.start()
    try:
        proposal = worker._process_request(_request(feed=inbox))
    finally:
        worker.stop()
    return inbox, proposal


def _relaxed_cloud_router() -> tuple[Any, Any]:
    """A cloud router whose ``relaxed`` policy sends the PRIVATE inbound section (strict withholds it), so the
    redaction result it records is a real one that withholds nothing."""
    import dataclasses

    from maxim.models.language.config import LLMConfig
    from maxim.models.language.router import LLMRouter
    from tests.unit.test_cloud_redaction_sections import _RecordingBackend

    provider = {"type": "anthropic", "base_url": "https://example.invalid/v1", "model": "m", "pricing_required": False}
    cfg = dataclasses.replace(
        LLMConfig(), enabled=True, cloud_enabled=True, providers={"p": provider}, redaction={"policy": "relaxed"}
    )
    router = LLMRouter(cfg)
    router._cloud_allowed = True
    backend = _RecordingBackend()
    router._backends["p"] = backend
    router._audit_logger.write = lambda _entry: None
    router._cost_tracker.record = lambda **_k: 0.0
    return router, backend


def _answering(router_backend: Any, content: str) -> None:
    from maxim.models.language.types import LLMResponse

    def complete_with_usage(*, system: str, user: str, **_k: Any) -> Any:
        router_backend.calls.append((system, user))
        return LLMResponse(content=content, input_tokens=1, output_tokens=1, model="m", provider="p")

    router_backend.complete_with_usage = complete_with_usage


@pytest.mark.parametrize("cloud", [False, True], ids=["local", "cloud"])
def test_an_unusable_reply_counts_the_turn_that_showed_the_messages(cloud: bool) -> None:
    """``[local]`` guards the producer change (``note_dispatch`` records an unredacted call); ``[cloud]`` guards only
    the worker's reading, since a cloud call was always recorded."""
    router, backend = _relaxed_cloud_router() if cloud else _router(cloud=False)
    _answering(backend, "{this is not json")
    inbox, _proposal = _run_one_turn(router)
    assert backend.calls, "the backend was called"
    held = inbox.held(evict=False)
    assert len(held) == 1 and held[0].renders == 1  # shown, not acted on: one turn toward eviction


def test_an_empty_answer_counts_nothing() -> None:
    router, backend = _router(cloud=False)
    _answering(backend, "")
    inbox, _proposal = _run_one_turn(router)
    assert backend.calls
    assert inbox.held(evict=False)[0].renders == 0


def test_a_withheld_section_still_counts_nothing_on_an_unusable_reply() -> None:
    """Strict cloud redaction removes the inbound section, so the model never saw the messages: unchanged by #1750."""
    router, backend = _router(cloud=True)
    _answering(backend, "{this is not json")
    inbox, _proposal = _run_one_turn(router)
    assert backend.calls
    assert inbox.held(evict=False)[0].renders == 0


def test_every_answered_call_is_recorded_redacted_or_not() -> None:
    from maxim.utils.cloud_redaction import note_dispatch, record_dispatches

    with record_dispatches() as sent:
        note_dispatch(None)  # a local call that answered
    assert sent == [None]
