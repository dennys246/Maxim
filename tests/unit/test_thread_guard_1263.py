"""#1263 thread guard (gate item 1263.thread-guard): the guard itself, driven through inner pytest runs.

Each case writes a small test project and runs it in a child pytest process with ``-p tests.thread_guard``, so
the inner run's threads never meet this process's own guard. Design: docs/plans/thread_guard_1263_approach.md.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

_WORKER = """
import threading

class Worker:
    def __init__(self):
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def _worker_loop(self):
        self._stop.wait(30)

    def stop(self):
        self._stop.set()
        self.thread.join(5)
"""


@pytest.fixture(autouse=True)
def _inner_run_imports_this_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The child pytest imports ``tests.thread_guard`` and ``maxim`` from this checkout."""
    env_path = os.pathsep.join([str(REPO), str(REPO / "src"), os.environ.get("PYTHONPATH", "")])
    monkeypatch.setenv("PYTHONPATH", env_path)


def _run(pytester: pytest.Pytester, body: str) -> pytest.RunResult:
    pytester.makepyfile(worker=_WORKER, test_inner=body)
    return pytester.runpytest_subprocess("-p", "tests.thread_guard", "-p", "no:cacheprovider", "-q")


def _guard_error(result: pytest.RunResult) -> str:
    return "\n".join(line for line in result.outlines if "thread guard" in line or "still running" in line)


@pytest.mark.xfail(strict=True, reason="#1263 red gate: no thread guard yet")
def test_a_test_that_leaves_a_loop_thread_running_fails(pytester: pytest.Pytester) -> None:
    result = _run(
        pytester,
        """
from worker import Worker

def test_leaks():
    Worker()
""",
    )
    assert result.ret != 0
    assert "Worker._worker_loop" in _guard_error(result)
    assert "test test_inner.py::test_leaks" in _guard_error(result)
