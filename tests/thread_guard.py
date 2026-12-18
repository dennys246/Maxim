"""#1263 thread guard (release gate item 1263.thread-guard): no test leaves a thread of ``maxim``'s running.

A policed thread is one ``classify`` names: its target, or a callable it was handed, is defined in ``maxim`` or
bound to an object of a ``maxim`` class; it is a ``maxim`` ``Thread`` subclass that overrides ``run``; it is a
worker of a ``src/maxim`` executor (by the pool's ``thread_name_prefix``, read from the source); its callable's
name ends in ``_loop``, wherever that is defined; or, whatever its target, its live stack holds ``maxim``'s code
when it is claimed and again when it is judged (a lambda target, a test's own wrapper or pool running ``maxim``). The gate item names ``*_run_loop``/``*_writer_loop``/
``*_worker_loop`` and ``memctx`` workers; the owner widened the guard to every ``*_loop`` and slow tests
(2026-12-14), then to every thread whose code is ``maxim``'s (2026-12-15), which still meets the item. Design and
its adversarial review: docs/plans/thread_guard_1263_approach.md.

A thread already alive when a test's protocol begins is never charged to it: a thread started before the first
test (at import, during collection, in ``pytest_configure``) is the process's, not a test's. The one such
``maxim`` thread is the CLI's per-process stop thread, which ``tests/conftest.py::pytest_configure`` starts as a
process's first ``cli.main`` would. That, and wholly stdlib or third-party threads, are what the guard does not see.

Who started a thread decides when it must be gone:

* a fixture's setup started it -> judged once THAT fixture is finalized (a module fixture at module end), at the
  end of the teardown that finalized it, so a finalizer of a fixture it depends on (``owned``, torn down after
  its dependants) has run first;
* anything else while a test ran (its call, a finalizer, a lazy start) -> judged at that test's teardown.

A thread still alive after a short join is an error on the teardown report of the test being torn down; the
message names the thread, its target and the fixture that started it. There is no allowlist, marker or env switch.

Registered as a plugin object from ``tests/conftest.py::pytest_configure`` (not as conftest hooks): conftest hooks
below the rootdir never fire for session- or package-scoped fixtures.
"""

from __future__ import annotations

import contextvars
import functools
import os
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from typing import Any

import pytest

#: Total time, per check, a still-alive thread is given to finish exiting (a stop that signals but does not join).
GRACE_S = 1.0


def _unwrap(fn: Any) -> Any:
    for _ in range(8):
        if isinstance(fn, functools.partial):
            fn = fn.func
        else:
            break
    return fn


def _callables(thread: threading.Thread) -> Iterator[Any]:
    """The thread's target and every callable among its arguments, unwrapped. ``threading.Timer`` keeps its
    callable in ``function``; ``sim_teardown._WriterThread`` in ``_writer_target``/``_writer_args``; a
    ``contextvars.Context.run`` target carries the real callable as its first argument."""
    target = getattr(thread, "_target", None)
    if target is None:
        target = getattr(thread, "_writer_target", None) or getattr(thread, "function", None)
    args = getattr(thread, "_args", None) or getattr(thread, "_writer_args", None) or ()
    if isinstance(thread, threading.Timer):
        args = thread.args  # a Timer's arguments are its callable's
    yield _unwrap(target)
    for arg in args:
        if callable(arg):
            yield _unwrap(arg)


def _describe(fn: Any) -> str:
    name = getattr(fn, "__name__", "") or getattr(type(fn), "__qualname__", "")
    owner = getattr(fn, "__self__", None)
    if owner is not None and not isinstance(owner, contextvars.Context):
        return f"{type(owner).__name__}.{name}"
    return getattr(fn, "__qualname__", "") or name


def _in_maxim(obj: Any) -> bool:
    module = getattr(obj, "__module__", None) or ""
    return module == "maxim" or module.startswith("maxim.")


def _owner(fn: Any) -> Any:
    owner = getattr(fn, "__self__", None)
    return None if owner is None or isinstance(owner, contextvars.Context) else owner


@functools.lru_cache(maxsize=1)
def executor_prefixes() -> tuple[str, ...]:
    """The ``thread_name_prefix`` of every ``ThreadPoolExecutor(...)`` call in ``src/maxim`` (read from the source,
    so a new pool is covered without a list to update). A prefix given as a module-level string constant is
    resolved; an f-string contributes its leading literal. ``tests/unit/test_thread_guard_1263.py`` fails a pool
    that names none (its workers would run stdlib's ``_worker`` under a generic name, which nothing here sees).
    The workers are named ``<prefix>_<n>``, so a whole prefix is matched with its ``_`` (``AgentPool_``, never
    ``AgentPoolish``); an f-string's leading literal is matched as it stands."""
    return tuple(sorted({p for _, p in executor_sites() if p}))


@functools.lru_cache(maxsize=1)
def executor_sites() -> tuple[tuple[str, str | None], ...]:
    """``(path:line, prefix or None)`` for every ``ThreadPoolExecutor(...)`` call in ``src/maxim``."""
    import ast
    from pathlib import Path

    import maxim

    root = Path(maxim.__file__).resolve().parent
    sites: list[tuple[str, str | None]] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {
            node.targets[0].id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != "ThreadPoolExecutor":
                continue
            prefix: str | None = None
            for kw in node.keywords:
                if kw.arg != "thread_name_prefix":
                    continue
                value = kw.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    prefix = value.value + "_" if value.value else None
                elif isinstance(value, ast.Name):
                    whole = constants.get(value.id)
                    prefix = whole + "_" if whole else None
                elif isinstance(value, ast.JoinedStr) and value.values and isinstance(value.values[0], ast.Constant):
                    prefix = str(value.values[0].value)
            sites.append((f"{path.relative_to(root.parent)}:{node.lineno}", prefix or None))
    return tuple(sites)


def classify(thread: threading.Thread, frame: Any = None) -> str | None:
    """What a live thread is, for the report (``Class.method``, ``Class.run`` or ``executor <prefix>``), or None
    for a thread the guard ignores. Policed: a thread whose target or a callable it was handed is defined in
    ``maxim`` or bound to an object of a ``maxim`` class; a ``maxim`` ``Thread`` subclass that overrides ``run``;
    a worker of a ``src/maxim`` executor (by its pool's ``thread_name_prefix``); and, wherever it is defined, a
    callable whose name ends in ``_loop`` (the gate item's own rule, so a test's own loop thread is seen too); and,
    given ``frame`` (the thread's live stack), a thread running ``maxim``'s code or a ``*_loop`` function when it is
    checked (a target that hides what it runs: a lambda, a test's own wrapper).
    Blind: a thread wholly stdlib or third-party that ``maxim`` code started and that is not in ``maxim``'s code
    when checked (an unnamed executor is refused by the test above; a library's own threads are its library's),
    except that the ``*_loop`` name rule applies to any callable, a library's included."""
    for fn in _callables(thread):
        owner = _owner(fn)
        if _in_maxim(fn) or (owner is not None and _in_maxim(type(owner))):
            return _describe(fn)
        if (getattr(fn, "__name__", "") or "").endswith("_loop"):
            return _describe(fn)
    kind = type(thread)
    if kind.run is not threading.Thread.run and _in_maxim(kind):
        return f"{kind.__name__}.run"
    name = thread.name
    for prefix in executor_prefixes():
        if name.startswith(prefix):
            return f"executor {prefix}"
    return _running_maxim_code(frame)


@functools.lru_cache(maxsize=1)
def _maxim_root() -> str:
    import maxim

    return os.path.realpath(os.path.dirname(maxim.__file__)) + os.sep


@functools.lru_cache(maxsize=4096)
def _is_maxim_file(filename: str) -> bool:
    """``co_filename`` keeps the path a module was imported by (a symlinked worktree, macOS's ``/var`` for
    ``/private/var``), so both sides are compared resolved."""
    return os.path.realpath(filename).startswith(_maxim_root())


def _running_maxim_code(frame: Any) -> str | None:
    """The outermost ``maxim`` (or ``*_loop``) function on a thread's live stack, or None: a thread whose target
    hides what it runs (a lambda, a test's own wrapper) is still seen while it runs ``maxim``'s code."""
    found = None
    while frame is not None:
        code = frame.f_code
        if code.co_name.endswith("_loop") or _is_maxim_file(code.co_filename):
            found = getattr(code, "co_qualname", code.co_name)
        frame = frame.f_back
    return f"{found}{_ON_ITS_STACK}" if found is not None else None


_ON_ITS_STACK = " (on its stack)"


def _loop_threads() -> dict[threading.Thread, str]:
    out: dict[threading.Thread, str] = {}
    frames = sys._current_frames()
    for t in threading.enumerate():
        if t is threading.current_thread() or not t.is_alive():
            continue
        kind = classify(t, frames.get(t.ident) if t.ident is not None else None)
        if kind is not None:
            out[t] = kind
    return out


class _Tag:
    __slots__ = ("kind", "origin")

    def __init__(self, kind: str, origin: str) -> None:
        self.kind = kind
        self.origin = origin


class ThreadGuard:
    """The plugin object. Tags each new loop thread with who started it, judges it when that owner ends."""

    def __init__(self) -> None:
        # thread -> its tag; a thread is claimed once (the first, innermost, claimant keeps it)
        self._tags: dict[threading.Thread, _Tag] = {}
        # id(FixtureDef) -> the threads its current setup started
        self._by_fixture: dict[int, list[threading.Thread]] = {}
        self._pending: list[str] = []
        # threads of fixtures finalized during the current teardown, judged when that teardown ends
        self._finalized: list[threading.Thread] = []
        # threads already judged (and reported if alive): never claimed again by a later window
        self._judged: weakref.WeakSet[threading.Thread] = weakref.WeakSet()

    # -- tagging -----------------------------------------------------------------------------------------------
    def _claim(self, before: set[threading.Thread], origin: str) -> list[threading.Thread]:
        claimed = []
        for t, kind in _loop_threads().items():
            if t in before or t in self._tags or t in self._judged:
                continue
            self._tags[t] = _Tag(kind, origin)
            claimed.append(t)
        return claimed

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef: Any, request: Any) -> Any:
        before = set(threading.enumerate())
        try:
            yield
        finally:
            origin = f"fixture {fixturedef.argname!r} (scope {fixturedef.scope})"
            claimed = self._claim(before, origin)
            if claimed:
                self._by_fixture.setdefault(id(fixturedef), []).extend(claimed)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None) -> Any:
        before = set(threading.enumerate())
        item.stash[_BEFORE_KEY] = before
        yield

    # -- judging -----------------------------------------------------------------------------------------------
    def _judge(self, threads: list[threading.Thread]) -> None:
        deadline = time.monotonic() + GRACE_S
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        frames = sys._current_frames()
        for t in threads:
            self._judged.add(t)
            tag = self._tags.pop(t, None)
            if tag is not None and tag.kind.endswith(_ON_ITS_STACK) and t.ident is not None:
                if _running_maxim_code(frames.get(t.ident)) is None:
                    continue  # seen only on its stack, and no longer in maxim's code: not maxim's thread to judge
            if tag is not None and t.is_alive():
                self._pending.append(f"{tag.kind} (thread {t.name!r}) started by {tag.origin} is still running")

    @pytest.hookimpl(trylast=True)
    def pytest_fixture_post_finalizer(self, fixturedef: Any, request: Any) -> None:
        # It can fire twice for one finalization: the pop makes the second call a no-op. Judged at the end of
        # this teardown, not here: a fixture's own dependencies (``owned``) are finalized after it.
        threads = self._by_fixture.pop(id(fixturedef), None)
        if threads:
            self._finalized.extend(threads)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_teardown(self, item: pytest.Item, nextitem: pytest.Item | None) -> Any:
        yield
        # After the function-scoped (and any wider, now-ending) fixtures were finalized: what is left untagged
        # since this test's protocol began was started by the test itself (its call, a finalizer, a lazy start).
        before = item.stash.get(_BEFORE_KEY, set())
        if _BEFORE_KEY in item.stash:
            del item.stash[_BEFORE_KEY]  # the snapshot holds every thread alive then; drop it with the test
        finalized, self._finalized = self._finalized, []
        self._judge(finalized + self._claim(before, f"test {item.nodeid}"))

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo[None]) -> Any:
        outcome = yield
        if call.when != "teardown" or not self._pending:
            return
        report = outcome.get_result()
        message = "#1263 thread guard: thread(s) left running:\n  " + "\n  ".join(self._pending)
        self._pending.clear()
        report.outcome = "failed"
        prior = str(report.longrepr) + "\n" if report.longrepr else ""
        report.longrepr = prior + message

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        """Defence in depth: whatever no teardown judged is judged here, and a leak found here fails the session
        (there is no test report left to carry it). No known path reaches it today: a failed fixture setup, a
        session fixture and ``-x`` are all judged at a teardown."""
        finalized, self._finalized = self._finalized, []
        self._judge(finalized + list(self._tags))
        if not self._pending:
            return
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        message = "#1263 thread guard: thread(s) left running at session end:\n  " + "\n  ".join(self._pending)
        self._pending.clear()
        if reporter is not None:
            reporter.write_line(message, red=True)
        if session.exitstatus == pytest.ExitCode.OK:  # never mask an interrupt or an internal error
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


_BEFORE_KEY = pytest.StashKey[set]()


def register(config: pytest.Config) -> None:
    """Called from tests/conftest.py::pytest_configure (and by ``-p tests.thread_guard`` via pytest_configure)."""
    if not config.pluginmanager.has_plugin("maxim-thread-guard"):
        config.pluginmanager.register(ThreadGuard(), "maxim-thread-guard")


def pytest_configure(config: pytest.Config) -> None:
    register(config)


__all__: list[str] = ["GRACE_S", "ThreadGuard", "classify", "executor_prefixes", "executor_sites", "register"]
