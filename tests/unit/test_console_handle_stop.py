"""``MaximHandle.stop()`` wait bounds — both waits are caller-chosen.

A machine's stop grace or an operator's "end session" has its own deadline;
``stop()`` must let such a caller shorten BOTH bounded waits (the campaign
lock and the talk-loop join) without changing the lifespan's long defaults.
Before this, the talk-loop join was a fixed 20 s inside ``_stop_talk_loop``,
so a hung talk loop cost every caller 20 s regardless of its own deadline.
No LLM, no bio-stack: the handle is built bare and the instance is a fake.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from maxim.console.handle import MaximHandle
from maxim.utils.deadline import Deadline


class _FakeInstance:
    def __init__(self):
        self.shutdowns: list[str] = []
        self.deadlines: list[Any] = []
        self.tool_registry = type("Registry", (), {})()  # the key stop() reads the owed AUT-live walk by (#1866 PR 3)

    def shutdown(self, *, consolidation: str, deadline: Any = None, loop_wait: Any = None) -> None:
        self.shutdowns.append(consolidation)
        assert deadline is None  # the agent's own end stays unbounded until 1b's console stop budget
        self.deadlines.append(loop_wait)  # #1438: stop() bounds the wait for a loop that owns the session


def _bare_handle(*, talk_thread: threading.Thread | None = None) -> MaximHandle:
    h = MaximHandle.__new__(MaximHandle)
    h.agent_id = "test_agent"
    h._stopped = False
    h._campaign_lock = threading.Lock()
    h._talk_lock = threading.Lock()
    h._talk_bridge = None
    h._talk_thread = talk_thread
    h._talk_stop = None
    h._talk_worker = None
    h._talk_bound = None  # #1536: set in __init__, so a __new__ handle sets it too
    h._ending_talk_loops = []
    h.instance = _FakeInstance()
    return h


def _hung_thread(release: threading.Event) -> threading.Thread:
    t = threading.Thread(target=release.wait, name="hung-talk-loop", daemon=True)
    t.start()
    return t


class TestStopWaits:
    def test_talk_join_is_bounded_by_the_caller(self):
        release = threading.Event()
        h = _bare_handle(talk_thread=_hung_thread(release))
        try:
            t0 = time.monotonic()
            h.stop(talk_join_s=0.05)
            elapsed = time.monotonic() - t0
        finally:
            release.set()
        assert elapsed < 2.0, f"stop() waited {elapsed:.2f}s for a hung talk loop despite talk_join_s=0.05"
        assert h.instance.shutdowns == ["full"]  # proceeded LOUDLY, still consolidated
        (deadline,) = h.instance.deadlines  # #1438: shutdown's wait for the loop is bounded by the same budget
        assert deadline is not None and deadline.remaining() <= 0.05
        assert h._stopped

    def test_campaign_wait_is_bounded_by_the_caller(self):
        h = _bare_handle()
        h._campaign_lock.acquire()  # a "live campaign" that never ends
        t0 = time.monotonic()
        h.stop(campaign_wait_s=0.05, talk_join_s=0.05)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0
        assert h.instance.shutdowns == ["full"]

    def test_defaults_are_forwarded_to_the_talk_loop_join(self, monkeypatch):
        seen: dict[str, float] = {}
        h = _bare_handle()

        def _spy(self, *, join_s: float = 20.0, required: bool = False, bound: Deadline | None = None) -> None:
            seen["join_s"] = join_s

        monkeypatch.setattr(MaximHandle, "_stop_talk_loop", _spy)
        h.stop()
        assert seen == {"join_s": 20.0}
        h2 = _bare_handle()
        h2.stop(talk_join_s=3.0)
        assert seen == {"join_s": 3.0}

    def test_second_stop_is_a_noop(self):
        h = _bare_handle()
        h.stop(talk_join_s=0.05)
        h.stop(talk_join_s=0.05)
        assert h.instance.shutdowns == ["full"]
