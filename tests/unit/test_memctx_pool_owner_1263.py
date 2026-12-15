"""#1263's memctx part: no ``memctx_*`` thread a ``MemoryAgent`` started outlives the call that started it.

Before the fix the pool was a CLASS-level ``ThreadPoolExecutor``, created by the first ``MemoryAgent`` in the process
and never shut down, so its four workers outlived every run's teardown. Its owner is now the call that fans the
queries out (``MemoryAgent._run_parallel_memory_queries``): it makes the pool and shuts it down before it returns.
"""

from __future__ import annotations

import concurrent.futures
import threading
import time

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


def _join_memctx(before: list[threading.Thread], timeout: float = 5.0) -> list[threading.Thread]:
    for t in _memctx_threads(before):
        t.join(timeout)
    return _memctx_threads(before)


def test_a_query_that_times_out_is_not_waited_for_and_its_thread_still_ends(agent, monkeypatch):
    """The timeout path: the call raises at its own timeout without joining the hung query (the tick is not
    blocked), drops what had not started, and the hung query's thread ends once the query does."""
    monkeypatch.setattr(MemoryAgent, "CONTEXT_QUERY_TIMEOUT_S", 0.2)
    release = threading.Event()
    monkeypatch.setattr(agent, "_get_relevant_memories", lambda _current: release.wait(10.0))
    before = list(threading.enumerate())
    t0 = time.monotonic()
    with pytest.raises(concurrent.futures.TimeoutError):
        agent._run_parallel_memory_queries(None, [], [])
    assert time.monotonic() - t0 < 2.0
    release.set()
    assert _join_memctx(before) == []


def test_a_query_that_raises_still_shuts_the_pool_down(agent, monkeypatch):
    def boom() -> None:
        raise RuntimeError("valence store unavailable")

    # The first query raises at once while the last is still running, so the exception surfaces before it ends.
    monkeypatch.setattr(agent, "_get_relevant_memories", lambda _current: boom())
    monkeypatch.setattr(agent, "_build_valence_context", lambda: (time.sleep(0.3), {})[1])
    before = list(threading.enumerate())
    with pytest.raises(RuntimeError, match="valence store unavailable"):
        agent._run_parallel_memory_queries(None, [], [])
    # Checked at once, no grace join: a query that raised is not a hang, so the call waits for the others (each within
    # its own timeout) and joins the pool before the exception leaves it.
    assert _memctx_threads(before) == []


def test_the_queries_still_run_on_the_memctx_pool(agent, monkeypatch):
    """The five queries still fan out on the pool, not on the caller's thread."""
    names: list[str] = []
    real = agent._build_causal_context

    def record():
        names.append(threading.current_thread().name)
        return real()

    monkeypatch.setattr(agent, "_build_causal_context", record)
    agent._run_parallel_memory_queries(None, [], [])
    assert len(names) == 1 and names[0].startswith("memctx")


def _hang_all_but_valence(agent, monkeypatch, release: threading.Event) -> list[str]:
    ran: list[str] = []

    def hang(*_a):
        release.wait(10.0)
        return []

    for name in (
        "_get_relevant_memories",
        "_build_knowledge_context",
        "_build_concept_context",
        "_build_causal_context",
    ):
        monkeypatch.setattr(agent, name, hang)
    monkeypatch.setattr(agent, "_build_valence_context", lambda: ran.append("valence"))
    monkeypatch.setattr(MemoryAgent, "CONTEXT_QUERY_TIMEOUT_S", 0.2)
    return ran


def test_a_timed_out_call_drops_the_query_that_had_not_started(agent, monkeypatch):
    """Four hung queries fill the four workers, so the fifth is still queued when the call times out: cancel_futures
    drops it rather than running it later on a pool nobody reads."""
    release = threading.Event()
    ran = _hang_all_but_valence(agent, monkeypatch, release)
    before = list(threading.enumerate())
    with pytest.raises(concurrent.futures.TimeoutError):
        agent._run_parallel_memory_queries(None, [], [])
    release.set()
    assert _join_memctx(before) == []
    assert ran == []


def test_while_a_timed_out_calls_queries_run_no_new_pool_starts(agent, monkeypatch):
    """A deadlocked query keeps its thread. The next calls raise at once and start no thread, so the threads stay
    bounded at the one pool's four instead of growing by up to four a tick; once the queries end, calls run again."""
    release = threading.Event()
    _hang_all_but_valence(agent, monkeypatch, release)
    before = list(threading.enumerate())
    with pytest.raises(concurrent.futures.TimeoutError):
        agent._run_parallel_memory_queries(None, [], [])
    hung = len(_memctx_threads(before))
    assert 1 <= hung <= 4
    for _ in range(3):
        t0 = time.monotonic()
        with pytest.raises(concurrent.futures.TimeoutError, match="from an earlier call are still running"):
            agent._run_parallel_memory_queries(None, [], [])
        assert time.monotonic() - t0 < 0.1
    assert len(_memctx_threads(before)) == hung
    release.set()
    assert _join_memctx(before) == []
    monkeypatch.undo()
    assert set(agent._run_parallel_memory_queries(None, [], [])) >= {"valence_context"}


def test_a_submit_that_raises_does_not_join_without_a_bound(agent, monkeypatch):
    """No thread left to start: the third submit raises while the first query is still running. The call must not
    join anything without a bound: the call is abandoned at once and the running query is recorded as hung."""
    monkeypatch.setattr(MemoryAgent, "CONTEXT_QUERY_TIMEOUT_S", 0.2)
    release = threading.Event()
    monkeypatch.setattr(agent, "_get_relevant_memories", lambda _current: release.wait(10.0))
    real_submit = concurrent.futures.ThreadPoolExecutor.submit
    calls = {"n": 0}

    def submit(self, fn, *args, **kwargs):
        calls["n"] += 1
        fut = real_submit(self, fn, *args, **kwargs)  # CPython queues the work item before starting a thread
        if calls["n"] == 3:
            raise RuntimeError("can't start new thread")
        return fut

    monkeypatch.setattr(concurrent.futures.ThreadPoolExecutor, "submit", submit)
    before = list(threading.enumerate())
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="can't start new thread"):
        agent._run_parallel_memory_queries(None, [], [])
    assert time.monotonic() - t0 < 0.15  # not even the 0.2 s wait
    assert agent._hung_context_queries  # the blocked first query, at least
    release.set()
    assert _join_memctx(before) == []


def test_an_interrupt_is_not_waited_out(agent, monkeypatch):
    """A KeyboardInterrupt in a query reaches the caller at once, not after the others' wait."""
    monkeypatch.setattr(MemoryAgent, "CONTEXT_QUERY_TIMEOUT_S", 1.5)
    release = threading.Event()

    def interrupt(_current):
        raise KeyboardInterrupt

    monkeypatch.setattr(agent, "_get_relevant_memories", interrupt)
    monkeypatch.setattr(agent, "_build_valence_context", lambda: release.wait(10.0))
    before = list(threading.enumerate())
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        agent._run_parallel_memory_queries(None, [], [])
    assert time.monotonic() - t0 < 1.0
    release.set()
    assert _join_memctx(before) == []


def test_a_submit_that_raises_never_joins_the_orphan_it_queued(agent, monkeypatch):
    """The failed third submit had already queued its query, and an idle worker takes it. Every tracked query is
    fast, so nothing is recorded as running; the call must still not join the pool, or it waits on the orphan."""
    release = threading.Event()
    monkeypatch.setattr(agent, "_build_concept_context", lambda *_a: release.wait(10.0))
    real_submit = concurrent.futures.ThreadPoolExecutor.submit
    calls = {"n": 0}

    def submit(self, fn, *args, **kwargs):
        calls["n"] += 1
        fut = real_submit(self, fn, *args, **kwargs)
        if calls["n"] == 3:
            time.sleep(0.05)  # let a worker take the orphan before the call's finally cancels what is queued
            raise RuntimeError("can't start new thread")
        return fut

    monkeypatch.setattr(concurrent.futures.ThreadPoolExecutor, "submit", submit)
    before = list(threading.enumerate())
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="can't start new thread"):
        agent._run_parallel_memory_queries(None, [], [])
    assert time.monotonic() - t0 < 1.0
    release.set()
    assert _join_memctx(before) == []
