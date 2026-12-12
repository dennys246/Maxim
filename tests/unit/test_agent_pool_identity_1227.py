"""#1227: an NPC turn carries the NPC's own identity (owner decision I9) and role (``npc``), through a real router.

``AgentPool.run_turn`` binds ``context_scope(agent_id=<npc id>)`` around the turn and ``role_scope(CallRole.NPC)`` at
its one router call, so ``call_accounting``'s per-identity key is ``("npc", <npc id>)`` on any thread, and the request
dict's legacy ``"agent_id"`` key cannot set the identity.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

from maxim.models.language import call_accounting
from maxim.runtime.agent_pool import AgentPool
from maxim.utils import http

from tests.unit.test_router_generate_1338 import _router, _StubBackend


def _npc(agent_id: str) -> Any:
    inst = SimpleNamespace(agent_id=agent_id, role="npc", personality="gruff", hippocampus=None, nac=None)
    inst.shutdown = lambda: None
    return inst


def _identities(router: Any) -> dict[tuple[str, str], dict[Any, int]]:
    return call_accounting.snapshot()[router.call_serial]["identities"]


def test_an_npc_turn_is_counted_under_the_npcs_role_and_id() -> None:
    router = _router(_StubBackend("Halt."))
    pool = AgentPool(llm_router=router)
    pool.add(_npc("npc_guard"))
    try:
        result = pool.run_turn("npc_guard", "A stranger approaches.")
    finally:
        pool.shutdown()
    assert result.error is None, result.error
    ids = _identities(router)
    assert set(ids) == {("npc", "npc_guard")}
    assert ids[("npc", "npc_guard")]["success"] == 1


def test_the_npc_scope_replaces_an_outer_id_keeps_its_session_and_is_restored() -> None:
    router = _router(_StubBackend("Halt."))
    pool = AgentPool(llm_router=router)
    pool.add(_npc("npc_merchant"))
    seen: list[Any] = []
    real_generate = router.generate

    def spy(*a: Any, **k: Any) -> Any:
        seen.append(http.current_context())
        return real_generate(*a, **k)

    router.generate = spy  # type: ignore[method-assign]
    try:
        with http.context_scope(http.new_request_context(agent_id="sim_orchestrator", session_id="sess-9")):
            pool.run_turn("npc_merchant", "A customer approaches.")
            assert http.current_context().agent_id == "sim_orchestrator"
    finally:
        pool.shutdown()
    [ctx] = seen
    assert (ctx.agent_id, ctx.session_id) == ("npc_merchant", "sess-9")
    assert set(_identities(router)) == {("npc", "npc_merchant")}


def test_a_turn_on_an_unbound_pool_thread_still_carries_the_npcs_id() -> None:
    """A fresh thread copies no contextvars: the turn's own scope is what names it (run_round's concurrent path)."""
    router = _router(_StubBackend("Halt."))
    pool = AgentPool(llm_router=router)
    pool.add(_npc("npc_a"))
    try:
        t = threading.Thread(target=pool.run_turn, args=("npc_a", "hello"))
        t.start()
        t.join(10)
    finally:
        pool.shutdown()
    assert set(_identities(router)) == {("npc", "npc_a")}


def test_run_round_carries_the_callers_session_into_the_pools_threads(monkeypatch: Any) -> None:
    """The pool's threads copy no context, so ``run_round`` reads the session on the CALLER's thread and passes it
    to each turn's scope; before, the concurrent path bound the NPC id with no session."""
    router = _router(_StubBackend("Halt."))
    pool = AgentPool(llm_router=router)
    pool.add(_npc("npc_a"))
    pool.add(_npc("npc_b"))
    seen: dict[str, tuple[str | None, str | None]] = {}

    def _record(agent_id: str, percept: str, **_k: Any) -> Any:
        ctx = http.current_context()
        seen[agent_id] = (ctx.agent_id if ctx else None, ctx.session_id if ctx else None)
        return SimpleNamespace(agent_id=agent_id, error=None, response="ok")

    monkeypatch.setattr(pool, "_run_turn_in_scope", _record)
    try:
        with http.context_scope(http.new_request_context(agent_id="sim_orchestrator", session_id="s-9")):
            pool.run_round({"npc_a": "hi", "npc_b": "hi"})
    finally:
        pool.shutdown()
    assert seen == {"npc_a": ("npc_a", "s-9"), "npc_b": ("npc_b", "s-9")}
