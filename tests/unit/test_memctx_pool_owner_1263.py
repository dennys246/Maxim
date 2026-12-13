"""#1263's memctx part: no ``memctx_*`` thread a ``MemoryAgent`` started outlives the call that started it.

Before the fix the pool was a CLASS-level ``ThreadPoolExecutor``, created by the first ``MemoryAgent`` in the process
and never shut down, so its four workers outlived every run's teardown. Its owner is now the call that fans the
queries out (``MemoryAgent._run_parallel_memory_queries``): it makes the pool and shuts it down before it returns.
"""

from __future__ import annotations

import threading

import pytest

from maxim.agents.bus import AgentBus
from maxim.agents.memory_agent import MemoryAgent


def _memctx_threads(before: list[threading.Thread]) -> list[threading.Thread]:
    return [
        t
        for t in threading.enumerate()
        if t.is_alive() and t.name.startswith("memctx") and not any(t is b for b in before)
    ]


@pytest.fixture
def agent(monkeypatch):
    # A pool an earlier test left (the old class-level one) would make this call start no thread at all, so the
    # red gate would pass by test order. raising=False: the fixed class has no such attribute.
    monkeypatch.setattr(MemoryAgent, "_context_pool", None, raising=False)
    return MemoryAgent(AgentBus(), agent_id="memctx_1263")


@pytest.mark.xfail(strict=True, reason="#1263: the memctx pool is class-level and never shut down")
def test_no_memctx_thread_outlives_the_queries_that_started_it(agent):
    before = list(threading.enumerate())
    out = agent._run_parallel_memory_queries(None, [], [])
    assert set(out) == {
        "relevant_memories",
        "knowledge_context",
        "concept_context",
        "causal_context",
        "valence_context",
    }
    assert _memctx_threads(before) == []
