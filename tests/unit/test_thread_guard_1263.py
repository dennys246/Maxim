"""#1263 thread guard (gate item 1263.thread-guard): the guard itself, driven through inner pytest runs.

Each case writes a small test project and runs it in a child pytest process with ``-p tests.thread_guard``, so
the inner run's threads never meet this process's own guard. Design: docs/plans/thread_guard_1263_approach.md.
"""

from __future__ import annotations

import ast
import os
import threading
from collections.abc import Iterator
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


def test_a_module_fixture_that_stops_its_thread_passes(pytester: pytest.Pytester) -> None:
    """The scope rule: a module fixture's thread is judged at the module's end, not at its first test's."""
    result = _run(
        pytester,
        """
import pytest
from worker import Worker

@pytest.fixture(scope="module")
def worker():
    w = Worker()
    yield w
    w.stop()

def test_one(worker):
    assert worker.thread.is_alive()

def test_two(worker):
    assert worker.thread.is_alive()
""",
    )
    result.assert_outcomes(passed=2)


def test_a_fixture_whose_thread_a_dependency_stops_passes(pytester: pytest.Pytester) -> None:
    """The ``owned`` shape: a fixture's thread is stopped by a finalizer of a fixture it depends on, which pytest
    tears down AFTER the dependant. Judging at the dependant's own finalization would be a false alarm."""
    result = _run(
        pytester,
        """
import pytest
from worker import Worker

@pytest.fixture
def owner(request):
    def _own(w):
        request.addfinalizer(w.stop)
        return w
    return _own

@pytest.fixture
def worker(owner):
    return owner(Worker())

def test_one(worker):
    assert worker.thread.is_alive()
""",
    )
    assert _guard_error(result) == ""
    result.assert_outcomes(passed=1)


def test_a_session_fixture_that_leaks_fails(pytester: pytest.Pytester) -> None:
    """Review finding 1: conftest hooks below the rootdir never see session fixtures; the plugin does."""
    result = _run(
        pytester,
        """
import pytest
from worker import Worker

@pytest.fixture(scope="session")
def worker():
    return Worker()

def test_one(worker):
    pass
""",
    )
    assert result.ret != 0
    assert "fixture 'worker' (scope session)" in _guard_error(result)


def test_a_leaking_parametrized_module_fixture_is_named(pytester: pytest.Pytester) -> None:
    result = _run(
        pytester,
        """
import pytest
from worker import Worker

@pytest.fixture(scope="module", params=[1, 2])
def worker(request):
    return Worker()

def test_one(worker):
    pass
""",
    )
    assert result.ret != 0
    assert "fixture 'worker' (scope module)" in _guard_error(result)


def test_a_thread_started_by_a_finalizer_is_charged_to_the_test(pytester: pytest.Pytester) -> None:
    """Review finding 2: a thread born outside any fixture's setup still belongs to the test that ran."""
    result = _run(
        pytester,
        """
from worker import Worker

def test_restarts_on_teardown(request):
    request.addfinalizer(Worker)
""",
    )
    assert result.ret != 0
    assert "Worker._worker_loop" in _guard_error(result)


def test_a_thread_whose_loop_is_an_argument_is_seen(pytester: pytest.Pytester) -> None:
    """Review finding 3: a ``Context.run`` target or a wrapper hides the loop in its arguments."""
    result = _run(
        pytester,
        """
import contextvars, threading

stop = threading.Event()

def _poll_loop():
    stop.wait(30)

def test_leaks_via_context_run():
    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(_poll_loop,), daemon=True).start()
""",
    )
    assert result.ret != 0
    assert "_poll_loop" in _guard_error(result)


def test_a_stopped_thread_passes_and_a_stdlib_thread_is_ignored(pytester: pytest.Pytester) -> None:
    result = _run(
        pytester,
        """
import threading
from worker import Worker

def test_stops():
    Worker().stop()

def test_a_stdlib_thread_is_not_policed():
    threading.Thread(target=threading.Event().wait, args=(3,), daemon=True).start()
""",
    )
    result.assert_outcomes(passed=2)


def test_a_maxim_thread_of_any_name_is_policed(pytester: pytest.Pytester) -> None:
    """The owner's widening (2026-12-15): not only ``*_loop``. ``Spinner._spin`` leaked from 30 tests unseen."""
    result = _run(
        pytester,
        """
from maxim.simulation.spinner import Spinner

def test_leaks():
    Spinner().start("working")

def test_stops():
    spinner = Spinner()
    spinner.start("working")
    spinner.stop()
""",
    )
    assert result.ret != 0
    error = _guard_error(result)
    assert "Spinner._spin" in error and "test test_inner.py::test_leaks" in error
    assert "test_stops" not in error


def _alive(thread: threading.Thread, stop: threading.Event) -> Iterator[threading.Thread]:
    thread.start()
    try:
        yield thread
    finally:
        stop.set()
        thread.join(5)


def test_a_stdlib_method_bound_to_a_maxim_object_is_policed() -> None:
    """As ``ThreadingMixIn.process_request_thread`` on leader_proxy's own server class: the code is stdlib's, the
    object is maxim's."""
    from tests.thread_guard import classify

    class MaximEvent(threading.Event):
        pass

    MaximEvent.__module__ = "maxim.fake"
    event = MaximEvent()
    for t in _alive(threading.Thread(target=event.wait, args=(5,), daemon=True), event):
        assert classify(t) == "MaximEvent.wait"


def test_a_maxim_thread_subclass_that_overrides_run_is_policed() -> None:
    from tests.thread_guard import classify

    stop = threading.Event()

    class Pump(threading.Thread):
        def run(self) -> None:
            stop.wait(5)

    Pump.__module__ = "maxim.fake"
    for t in _alive(Pump(daemon=True), stop):
        assert classify(t) == "Pump.run"


def test_every_src_executor_names_its_threads() -> None:
    """An executor's workers run stdlib's ``_worker``: the guard sees them only by their pool's
    ``thread_name_prefix``, read from the source. A pool without one would be invisible to it."""
    from tests.thread_guard import executor_prefixes, executor_sites

    sites = executor_sites()
    assert sites, "the scan found no ThreadPoolExecutor in src/maxim"
    assert [site for site, prefix in sites if not prefix] == []
    assert "AgentPool_" in executor_prefixes()  # a whole prefix is matched with its "_"


def test_memctx_workers_are_found_by_the_memory_agent_prefix() -> None:
    from maxim.agents.memory_agent import CONTEXT_POOL_THREAD_PREFIX
    from tests.thread_guard import classify, executor_prefixes

    assert f"{CONTEXT_POOL_THREAD_PREFIX}_" in executor_prefixes()  # resolved from the module constant
    stop = threading.Event()
    for t in _alive(
        threading.Thread(target=stop.wait, args=(5,), name=f"{CONTEXT_POOL_THREAD_PREFIX}_0", daemon=True), stop
    ):
        assert classify(t) == f"executor {CONTEXT_POOL_THREAD_PREFIX}_"


def _thread_subclasses_in_src() -> set[str]:
    found: set[str] = set()
    for path in (REPO / "src" / "maxim").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    text = ast.unparse(base)
                    if text in {"threading.Thread", "Thread", "threading.Timer", "Timer"}:
                        found.add(f"{path.relative_to(REPO)}::{node.name}")
    return found


def test_the_thread_subclass_roster_is_what_the_classifier_handles() -> None:
    """A Thread subclass can run a loop without a ``_target``; the classifier knows ``_WriterThread``'s attributes.
    A new subclass fails here until ``tests/thread_guard.py::_callables`` learns where it keeps its callable."""
    assert _thread_subclasses_in_src() == {"src/maxim/simulation/sim_teardown.py::_WriterThread"}


def test_a_thread_whose_fixture_failed_its_setup_is_still_judged(pytester: pytest.Pytester) -> None:
    """A fixture that starts a thread and then raises is never finalized normally: the thread is still judged (at
    the test's teardown, or at session end), never forgotten."""
    result = _run(
        pytester,
        """
import pytest
from worker import Worker

@pytest.fixture
def broken():
    Worker()
    raise RuntimeError("setup failed after starting a thread")

def test_one(broken):
    pass
""",
    )
    assert result.ret != 0
    assert "Worker._worker_loop" in _guard_error(result)
    assert "started by fixture 'broken'" in _guard_error(result)


def test_a_name_that_only_starts_like_a_pool_prefix_is_not_a_pool_worker() -> None:
    from tests.thread_guard import classify

    stop = threading.Event()
    for t in _alive(threading.Thread(target=stop.wait, args=(5,), name="AgentPoolish-unrelated", daemon=True), stop):
        assert classify(t) is None


def test_a_thread_whose_target_hides_a_maxim_loop_is_seen_on_its_stack(pytester: pytest.Pytester) -> None:
    """A lambda target is the test's own code; what it runs is ``maxim``'s, and the live stack shows it."""
    result = _run(
        pytester,
        """
import threading
from maxim.simulation.spinner import Spinner

def test_leaks():
    spinner = Spinner()
    threading.Thread(target=lambda: spinner._spin(), daemon=True).start()
""",
    )
    assert result.ret != 0
    error = _guard_error(result)
    assert "Spinner._spin (on its stack)" in error and "test test_inner.py::test_leaks" in error


def test_maxim_code_imported_through_a_symlink_is_still_maxims(tmp_path: Path) -> None:
    """``co_filename`` keeps the path a module was imported by; a symlinked checkout (or macOS's ``/var``) must
    still count as ``maxim``'s."""
    import maxim
    from tests.thread_guard import _is_maxim_file

    link = tmp_path / "linked_maxim"
    link.symlink_to(Path(maxim.__file__).resolve().parent, target_is_directory=True)
    assert _is_maxim_file(str(link / "simulation" / "spinner.py"))
    assert not _is_maxim_file(str(Path(__file__)))


def test_a_timers_callable_and_its_arguments_are_classified() -> None:
    from maxim.simulation.spinner import Spinner
    from tests.thread_guard import classify

    spinner = Spinner()
    timer = threading.Timer(60.0, lambda *_: None, args=(spinner.update,))
    assert classify(timer) == "Spinner.update"  # the Timer's callable is a lambda; its argument is maxim's


def test_a_callable_instance_is_reported_by_its_class() -> None:
    from tests.thread_guard import _describe

    class Pump:
        def __call__(self) -> None:
            pass

    assert _describe(Pump()).endswith("Pump")
