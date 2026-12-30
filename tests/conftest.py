"""Shared pytest fixtures for Maxim tests.

This module provides reusable fixtures for testing core components.
"""

from __future__ import annotations

import os

# Before ANY maxim import (#1315 §1A.1 "Tests"): a developer shell's MAXIM_OFFLINE must not latch the pytest process
# through maxim/__init__'s self-engage. The autouse latch-reset fixture below would be too late for that.
os.environ.pop("MAXIM_OFFLINE", None)

import atexit
import functools
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Mapping
from unittest.mock import Mock

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Establish one process-scoped test root before any Maxim import. Redirecting
# HOME isolates both canonical default data paths and legacy direct
# ``Path.home()`` paths, including subprocesses and atexit persistence. We do
# not export MAXIM_DATA_HOME here: config-precedence tests must still see that
# operator override as absent unless they set it themselves.
_TEST_ISOLATION_ROOT = Path(tempfile.mkdtemp(prefix="maxim-tests-"))
_TEST_HOME = _TEST_ISOLATION_ROOT / "home"
_TEST_HOME.mkdir(parents=True)

os.environ["HOME"] = str(_TEST_HOME)
# ...and an INHERITED MAXIM_DATA_HOME is dropped for the same reason: the per-test fixtures below unlink files under
# the data home (cost_state.json, device_state.json), so an operator who ran pytest with it exported to a real home
# lost their real ledger and device cache; tests that need the override set it themselves (#1806 PR 1d-i review W4).
os.environ.pop("MAXIM_DATA_HOME", None)
os.environ["XDG_CONFIG_HOME"] = str(_TEST_ISOLATION_ROOT / "xdg-config")
os.environ["XDG_CACHE_HOME"] = str(_TEST_ISOLATION_ROOT / "xdg-cache")
# /etc is not under HOME: a leader dev box's real /etc/cloudflared/config.yml made every role-dependent test resolve
# "leader" (2026-11-05). utils/paths.py::cloudflared_system_dir is the one reader; exported, so subprocesses inherit it,
# and its in-process default is pointed here too (below, after the first maxim import), so a test that strips every
# MAXIM_* (in any spelling) still never reads /etc (guard: tests/unit/test_cloudflared_system_dir_isolation.py).
_TEST_CLOUDFLARED_SYSTEM_DIR = _TEST_ISOLATION_ROOT / "etc-cloudflared"
os.environ["MAXIM_CLOUDFLARED_SYSTEM_DIR"] = str(_TEST_CLOUDFLARED_SYSTEM_DIR)
# The LLM spawn records follow the PASSWD home, not HOME (a port is box-wide, #1344 PR 3b), so redirecting HOME does
# not isolate them: export the override the same way, and rebind the reader's default below (guard:
# tests/unit/test_llm_spawn_record_dir_isolation.py).
_TEST_LLM_SPAWN_RECORD_DIR = _TEST_ISOLATION_ROOT / "llm-spawn-records"
os.environ["MAXIM_LLM_SPAWN_RECORD_DIR"] = str(_TEST_LLM_SPAWN_RECORD_DIR)

_MODEL_TESTS_ENABLED = os.environ.get("MAXIM_RUN_MODEL_TESTS", "").strip().lower() in {"1", "true", "yes", "on"}
if _MODEL_TESTS_ENABLED:
    # Explicit opt-in may point at a preloaded external cache. Offline remains
    # the default; callers must separately and deliberately enable downloads.
    os.environ.setdefault("HF_HOME", str(_TEST_ISOLATION_ROOT / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(_TEST_ISOLATION_ROOT / "torch"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
else:
    os.environ["HF_HOME"] = str(_TEST_ISOLATION_ROOT / "huggingface")
    os.environ["TORCH_HOME"] = str(_TEST_ISOLATION_ROOT / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

# The first maxim import, deliberately AFTER the HOME/XDG redirect above: maxim reads
# ~/.config/maxim/profiles.yml, which must be the isolated one, never the developer's (guard:
# tests/unit/test_conftest_isolation_order.py).
from maxim.memory.encoding import EncodingSignals  # noqa: E402
import maxim.utils.paths as _maxim_paths  # noqa: E402

# The in-process half of the cloudflared isolation (above): with MAXIM_CLOUDFLARED_SYSTEM_DIR stripped, the reader
# falls back to this default, so it must be the isolation dir in the test process, never /etc (delta review S1).
_maxim_paths._DEFAULT_CLOUDFLARED_SYSTEM_DIR = _TEST_CLOUDFLARED_SYSTEM_DIR
_maxim_paths._DEFAULT_LLM_SPAWN_RECORD_DIR = _TEST_LLM_SPAWN_RECORD_DIR

# profiles.yml merges on the first profile lookup, not at import (#1315 step 0a). Merge the ISOLATED (empty) one here,
# once, so the suite's profile tables never depend on which test looks a profile up first, or under whose
# XDG_CONFIG_HOME it does. Tests that need a user profile run it in a fresh process (test_profile_readers_v9.py).
from maxim.models.language.config import _ensure_user_profiles  # noqa: E402

_ensure_user_profiles()

# No test reaches the network (roadmap 1.3.1): outbound TCP and non-loopback DNS raise; loopback,
# IP-literal lookups and UDP connect stay allowed. `@pytest.mark.allow_network` lifts this in-process guard only;
# CI also runs the suite in a loopback-only network namespace the marker cannot lift (scripts/ci_netns.sh, #940).
from tests import network_guard as _network_guard  # noqa: E402

_network_guard.install()

# The fast suite never touches the real Docker daemon (#1103; owner decision 2026-10-08): spawning the docker CLI
# raises DockerBlocked, at collection too. `@pytest.mark.slow` lifts it for one test -- real-Docker tests live in the
# nightly slow lane (scripts/lane_rosters/slow.json). See tests/docker_guard.py.
from tests import docker_guard as _docker_guard  # noqa: E402

_docker_guard.install()

# No test may leave a scripts/ module replaced or removed under the name `import` resolves it to ("_provenance",
# "scripts._lint_git", ...): a script's lazy `from _provenance import ...` then sees another object than the one a
# later test patched, so a test's outcome depends on which files ran before it on its worker (#1339). The check runs
# around every test, every test module and every collected module; see tests/script_module_guard.py.
from tests import package_attribute_guard as _package_attribute_guard  # noqa: E402
from tests import script_module_guard as _script_module_guard  # noqa: E402


def pytest_terminal_summary(terminalreporter, exitstatus, config):  # noqa: ANN001, ANN201
    """How many calls the network guard blocked this session (each would have left the machine)."""
    if _network_guard.attempts:
        kinds = sorted({kind for kind, _ in _network_guard.attempts})
        terminalreporter.write_line(
            f"network guard: blocked {len(_network_guard.attempts)} outbound call(s) ({', '.join(kinds)})"
        )


# Registered before runtime routers register their CostTracker flushes. Python
# executes atexit callbacks LIFO, so late persistence lands first and this root
# is removed last.
atexit.register(shutil.rmtree, _TEST_ISOLATION_ROOT, ignore_errors=True)

# Multi-agent isolation fixture (P4 rule, CLAUDE.md L43). Importing
# the module is enough to register the `multi_agent_modes` fixture for
# all tests via the `pytest_plugins` mechanism below.
pytest_plugins = ["tests.multi_agent_fixtures", "pytester"]  # pytester: the thread guard's own tests (#1263)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the evidence-write opt-in.

    MUST live in the ROOT conftest: pytest only honours ``pytest_addoption`` from
    the rootdir conftest or a plugin, so defining it in ``tests/substrate/``
    made ``pytest tests/ --write-experiment-results`` fail with "unrecognized
    arguments" — i.e. the documented invocation could not reach the flag
    (pre-merge review, architecture lens). Consumed by
    ``tests/substrate/conftest.py::publish_sweep_results`` (bugs ledger D25).
    """
    parser.addoption(
        "--require-extras",
        default="",
        help=(
            "Comma-separated optional extras (console, sign, tts, reachy) this lane installs: a test that SKIPS "
            "for one of them fails instead, so the lane cannot go quietly vacuous."
        ),
    )
    parser.addoption(
        "--write-experiment-results",
        action="store_true",
        default=False,
        help=(
            "Let substrate sweeps overwrite the COMMITTED records in "
            "docs/experiments/results/. Off by default: those files are S4 raw "
            "evidence, and an ordinary test run must not rewrite them."
        ),
    )


# The skip reasons each optional extra's tests use (the reasons ARE the contract this lane reads).
_EXTRA_SKIP_REASONS: dict[str, tuple[str, ...]] = {
    "console": ("`console` extra", "console extra"),
    "sign": ("[sign] extra",),
    # The tts lane provisions the voice too, so a skip for a missing voice is the lane going vacuous (R2, #1335).
    "tts": ("`tts` extra", "tts voice not provisioned"),
    # test_reachy_sdk_contract_1499.py's skipif (#1980). Not the bare "reachy extra": shipped error hints say that.
    "reachy": ("reachy extra is absent",),
}

# Extras installed by NO lane but their own R2 cells (#1980): a test that skips for one of them runs in those cells or
# nowhere, so it must carry the cell's marker (``extras_<extra>``). Checked at run time, from the skip itself, in every
# lane where the extra is absent (``unit-tests`` on every PR), so a helper or fixture that skips counts too. A module
# that skips at COLLECTION for one fails outright: its tests could not be marked, and the nightly lanes fail any module
# skipped at collection. Held equal to "the matrix's extras minus those a non-matrix workflow job requires" by
# tests/unit/test_extras_matrix.py::test_the_cell_only_extras_are_the_matrix_minus_the_other_lanes_extras.
_MARKER_REQUIRED_WHEN_SKIPPED: tuple[str, ...] = ("reachy", "tts")

# A requirement whose distribution name is not its import name (``extra_import_names``, ``core_import_names``).
_DIST_IMPORT_NAMES: dict[str, str] = {"opentelemetry_api": "opentelemetry", "piper_tts": "piper", "pyyaml": "yaml"}


@functools.cache
def _pyproject_project() -> "dict[str, Any]":
    import tomllib

    return tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]


def _optional_dependencies() -> "dict[str, list[str]]":
    return _pyproject_project()["optional-dependencies"]


def _import_names(requirements: "list[str] | tuple[str, ...]") -> tuple[str, ...]:
    """The top-level import names of PEP 508 ``requirements``: the normalised distribution name, mapped through
    ``_DIST_IMPORT_NAMES`` where the import name differs. The one parser both helpers below share."""
    import re

    names = []
    for requirement in requirements:
        match = re.match(r"[A-Za-z0-9._-]+", requirement)
        if match:
            dist = re.sub(r"[-.]", "_", match.group(0).lower())
            names.append(_DIST_IMPORT_NAMES.get(dist, dist))
    return tuple(names)


def extra_import_names(extra: str) -> tuple[str, ...]:
    """The top-level import names of ``extra``'s requirements, read from ``pyproject.toml``.

    A reason-less ``pytest.importorskip("cryptography")`` skips with pytest's own message
    ("could not import 'cryptography': ..."), which names no extra, so it used to evade
    ``--require-extras`` (#940 item 4). Reading the names from the extras themselves keeps the
    contract from drifting when an extra gains a package. A distribution whose import name differs
    (``piper-tts`` imports as ``piper``) is mapped in ``_DIST_IMPORT_NAMES``; ``test_require_extras_lane``
    pins the known answers and checks installed distributions against their real top-level modules."""
    return _import_names(_optional_dependencies().get(extra, ()))


def core_import_names() -> tuple[str, ...]:
    """The top-level import names of ``[project.dependencies]`` (``pyyaml`` imports as ``yaml``), the same way."""
    return _import_names(_pyproject_project()["dependencies"])


def required_extra_skip(reason: str, required: "set[str]") -> str | None:
    """The required extra a skip reason names, or ``None``. Pure, so the lane's contract is unit-testable.

    String inference from the reason, so a skip that names neither the extra nor one of its modules
    (``except ImportError: pytest.skip("<anything>")``, an unrelated ``skipif`` reason, an importorskip of a
    transitive module such as ``starlette``, or ``minversion=``'s message) still reads as an ordinary skip.
    ``_require_extras_importable`` closes that class from the other side: the lane cannot start without them."""
    for extra in sorted(required):
        if any(marker in reason for marker in _EXTRA_SKIP_REASONS.get(extra, ())):
            return extra
        for name in extra_import_names(extra):
            if f"could not import '{name}'" in reason or f"could not import '{name}." in reason:
                return extra
    return None


def _fail_required_extra_skip(config: pytest.Config, report: "pytest.TestReport | pytest.CollectReport") -> None:
    """``--require-extras``: a skip for a missing REQUIRED extra is a failure, not a skip.

    The positive control for the extras lane (roadmap 1.3.x "Test/CI truthfulness"): without it the
    console and signed-bundle tests skipped on every lane, and a lane that installs the extras but
    silently skips them again looks exactly like one that ran them."""
    required = {e.strip() for e in (config.getoption("--require-extras") or "").split(",") if e.strip()}
    if not required or not report.skipped:
        return
    longrepr = report.longrepr
    reason = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)
    extra = required_extra_skip(str(reason), required)
    if extra is not None:
        report.outcome = "failed"
        report.longrepr = (
            f"--require-extras: the '{extra}' extra is required on this lane, but a test skipped for it: {reason}"
        )


def unmarked_extra_skip(reason: str, markers: "set[str]") -> str | None:
    """The cell-only extra a skip reason names whose marker the test lacks, or ``None``. Pure, so unit-testable."""
    for extra in _MARKER_REQUIRED_WHEN_SKIPPED:
        if f"extras_{extra}" not in markers and required_extra_skip(reason, {extra}) is not None:
            return extra
    return None


def _fail_unmarked_extra_skip(item: pytest.Item, report: "pytest.TestReport") -> None:
    """A test that skips for a cell-only extra without that cell's marker fails: it would run nowhere (#1980)."""
    if not report.skipped or hasattr(report, "wasxfail"):  # an xfail reports as skipped; it is not a skip
        return
    longrepr = report.longrepr
    reason = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)
    extra = unmarked_extra_skip(str(reason), {m.name for m in item.iter_markers()})
    if extra is not None:
        report.outcome = "failed"
        report.longrepr = (
            f"{item.nodeid} skipped for the '{extra}' extra but has no extras_{extra} marker, so no lane runs it; "
            f"mark it @pytest.mark.extras_{extra} and add it to scripts/lane_rosters/extras-{extra}.json: {reason}"
        )


def _fail_cell_only_extra_collection_skip(report: "pytest.CollectReport") -> None:
    """A module that skips at collection for a cell-only extra fails: no marker can reach its tests (#1980)."""
    if not report.skipped:
        return
    longrepr = report.longrepr
    reason = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)
    extra = unmarked_extra_skip(str(reason), set())
    if extra is not None:
        report.outcome = "failed"
        report.longrepr = (
            f"{report.nodeid} skipped at collection for the '{extra}' extra, so no lane runs its tests; skip the "
            f"tests instead (imports inside them) and mark them @pytest.mark.extras_{extra}: {reason}"
        )


def _require_extras_importable(config: pytest.Config) -> None:
    """``--require-extras``: every module of every named extra imports, or the run refuses to start.

    The positive half of the lane's contract (#940 item 4): a skip matcher can only see the skips it
    recognises, but a lane where the extra imports cannot skip for its absence at all. An extra that
    ``pyproject.toml`` does not declare is a typo, and refused too."""
    import importlib

    from maxim.utils.optional_deps import import_refused

    required = sorted({e.strip() for e in (config.getoption("--require-extras") or "").split(",") if e.strip()})
    for extra in required:
        if extra not in _optional_dependencies():
            raise pytest.UsageError(f"--require-extras: pyproject.toml declares no '{extra}' extra")
        for name in extra_import_names(extra):
            try:
                importlib.import_module(name)
            except Exception as exc:  # a package that refuses to load here (#1437) refuses the lane too
                if not import_refused(exc, name):
                    raise
                raise pytest.UsageError(
                    f"--require-extras: the '{extra}' extra is required on this lane, but '{name}' does not import: {exc}"
                ) from exc


def pytest_configure(config: pytest.Config) -> None:
    _require_extras_importable(config)
    # #1263: no test leaves a loop thread running (tests/thread_guard.py; a plugin object, not conftest hooks,
    # so session- and package-scoped fixtures are judged too).
    from tests import thread_guard

    thread_guard.register(config)
    # The CLI's stop thread is per PROCESS by design (cli_signals: "never closed"; a later in-process ``cli.main``
    # reuses it), so no test can own it: the session starts it, as a process's first ``cli.main`` would, and the
    # guard never charges it to whichever test happened to install the handlers first.
    if sys.platform != "win32":  # as ``cli_signals.installed``: Windows has no stop thread
        from maxim import cli_signals

        cli_signals._ensure_stop_thread()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: "pytest.CallInfo[None]"):  # noqa: ANN201
    outcome = yield
    report = outcome.get_result()
    _fail_required_extra_skip(item.config, report)
    _fail_unmarked_extra_skip(item, report)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector):  # noqa: ANN201
    before = _script_module_guard.snapshot()
    before_pkg = _package_attribute_guard.snapshot()
    outcome = yield
    report = outcome.get_result()
    _fail_required_extra_skip(collector.config, report)
    _fail_cell_only_extra_collection_skip(report)
    for leak in (
        _script_module_guard.check_and_restore(before),
        _package_attribute_guard.check_and_restore(before_pkg),
    ):
        if leak is None:
            continue
        if report.outcome == "failed":
            report.longrepr = f"{report.longrepr}\n\n{leak}"
        else:
            report.outcome = "failed"
            report.longrepr = leak


@pytest.fixture(autouse=True)
def _scripts_modules_not_replaced():
    """Fail the test that left a ``scripts/`` module replaced or removed (tests/script_module_guard.py)."""
    before = _script_module_guard.snapshot()
    yield
    leak = _script_module_guard.check_and_restore(before)
    if leak is not None:
        pytest.fail(leak, pytrace=False)


@pytest.fixture(autouse=True, scope="module")
def _scripts_modules_not_replaced_by_module():
    """The same check over a whole test module: sees module- and class-scoped fixtures, which set up before and
    tear down after the per-test check. A leak errors the module's last test at teardown."""
    before = _script_module_guard.snapshot()
    yield
    leak = _script_module_guard.check_and_restore(before)
    if leak is not None:
        pytest.fail(f"in this module's fixtures: {leak}", pytrace=False)


@pytest.fixture(autouse=True)
def _maxim_package_attributes_intact():
    """Fail the test that left the ``maxim`` package replaced or missing a submodule attribute (#1755;
    tests/package_attribute_guard.py). Requests no ``monkeypatch``, so it tears down after the test's own undo."""
    before = _package_attribute_guard.snapshot()
    yield
    leak = _package_attribute_guard.check_and_restore(before)
    if leak is not None:
        pytest.fail(leak, pytrace=False)


@pytest.fixture(autouse=True, scope="module")
def _maxim_package_attributes_intact_by_module():
    """The same check over a whole test module, which sees module- and class-scoped fixtures."""
    before = _package_attribute_guard.snapshot()
    yield
    leak = _package_attribute_guard.check_and_restore(before)
    if leak is not None:
        pytest.fail(f"in this module's fixtures: {leak}", pytrace=False)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep pretrained-model and dataset-cache tests opt-in.

    Having an optional ML package installed is not evidence that its weights are
    available locally. Without this collection gate, developer caches can make
    the required fast suite attempt a live model download.
    """
    del config
    if _MODEL_TESTS_ENABLED:
        return

    skip = pytest.mark.skip(
        reason="requires pretrained model/dataset assets; set MAXIM_RUN_MODEL_TESTS=1 with a local cache"
    )
    for item in items:
        if "requires_model_cache" in item.keywords:
            item.add_marker(skip)


# What ``maxim._offline.engage()`` writes to ``os.environ`` (#1315 notes v6.4 §1A.1).
_OFFLINE_ENV_KEYS = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
    "YOLO_OFFLINE",
    "MAXIM_OFFLINE",
)


# What this pytest process started with: a background job inherits SIGINT ignored, not Python's default.
_SESSION_SIGINT_HANDLER = signal.getsignal(signal.SIGINT)


@pytest.fixture(autouse=True)
def _restore_log_record_factory():
    """#1801 R6: ``configure_logging`` installs the URL-redacting record factory, and 14+ test files call it (or
    ``cli.main``) without restoring it, so one test's factory would shape every later test's records. Save and
    restore the process factory and the module's chain state around every test."""
    import logging

    from maxim.utils import logging as maxim_logging

    saved = (
        logging.getLogRecordFactory(),
        maxim_logging._chained_factory,
        maxim_logging._factory_installed_once,
    )
    yield
    logging.setLogRecordFactory(saved[0])
    maxim_logging._chained_factory = saved[1]
    maxim_logging._factory_installed_once = saved[2]


@pytest.fixture(autouse=True)
def _clear_stop_request():
    """A process stop request is sticky (#1438): one test's `request_stop` must not make every later loop yield.

    Also the CLI's signal state (#1344): the noted-signal and ever-claimed flags reset, the spawned-child registry is
    emptied and reopened, a signal-armed watchdog is forgotten (`cli_signals._reset_for_tests`), and a test that left a
    SIGINT handler installed fails here instead of making a later Ctrl+C yield."""
    from maxim.integration import session_ownership
    from maxim.utils import cancellation

    def _reset() -> None:
        cancellation.clear_stop_request()
        cancellation._signal_noted = False
        cancellation._reset_children()  # the spawned-child registry and its closed flag (#1344 PR 3a)
        session_ownership._ever_claimed = False
        cli_signals = sys.modules.get("maxim.cli_signals")
        if cli_signals is not None:
            cli_signals._reset_for_tests()

    _reset()
    yield
    _reset()
    if signal.getsignal(signal.SIGINT) is not _SESSION_SIGINT_HANDLER:
        signal.signal(signal.SIGINT, _SESSION_SIGINT_HANDLER)  # one leak must not error every later test
        raise AssertionError("a test left a SIGINT handler installed")


@pytest.fixture(autouse=True)
def _isolate_maxim_supervisor_kill_env():
    """Scrub ``MAXIM_SUPERVISOR_KILL_S`` around every test (#1344): a leaked value moves the CLI's kill deadline.

    Saved and restored by hand, as the other scrubs here are: an autouse fixture sorting before
    ``_scripts_modules_not_replaced`` that requested ``monkeypatch`` would undo every ``monkeypatch.setitem`` AFTER
    that guard's check, so the guard would report each one as a leak."""
    saved = os.environ.pop("MAXIM_SUPERVISOR_KILL_S", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SUPERVISOR_KILL_S", None)
        if saved is not None:
            os.environ["MAXIM_SUPERVISOR_KILL_S"] = saved


@pytest.fixture(autouse=True)
def _reset_offline_latch():
    """Reset the offline latch after every test (#1315 §1A.1): restore the five env keys ``engage()`` writes, so a
    stray ``MAXIM_OFFLINE`` cannot re-engage the latch in a later test, and call ``maxim._offline._reset_for_tests()``
    when the module is loaded. A loaded module without that reset fails the test. Until step 0b ships the module
    this only restores keys nothing changed."""
    saved = {key: os.environ.get(key) for key in _OFFLINE_ENV_KEYS}
    yield
    try:
        offline = sys.modules.get("maxim._offline")
        if offline is not None:
            reset = getattr(offline, "_reset_for_tests", None)
            if not callable(reset):
                pytest.fail("maxim._offline is loaded but has no _reset_for_tests(): the latch cannot be reset")
            reset()
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.fixture(autouse=True)
def _network_guard_for_marked_tests(request: pytest.FixtureRequest):
    """``@pytest.mark.allow_network`` lifts the in-process network guard for that one test (not CI's namespace)."""
    if request.node.get_closest_marker("allow_network") is None:
        yield
        return
    _network_guard.enabled = False
    try:
        yield
    finally:
        _network_guard.enabled = True


@pytest.fixture(autouse=True)
def _docker_guard_for_fast_tests(request: pytest.FixtureRequest):
    """The fast suite is hermetic about Docker (#1103): a non-slow test that spawned the docker CLI FAILS here, even
    when the code under test swallowed the ``DockerBlocked`` it raised. ``@pytest.mark.slow`` lifts the guard."""
    if request.node.get_closest_marker("slow") is not None:
        _docker_guard.enabled = False
        try:
            yield
        finally:
            _docker_guard.enabled = True
        return
    # A cached probe result left by an earlier test (a mocked True/False) would make a later test's Docker path
    # depend on ORDER; starting every fast test from "never probed" makes an unfaked probe hit the guard every time.
    runner_module = sys.modules.get("maxim.simulation.container_runner")
    if runner_module is not None:
        runner_module._DOCKER_AVAILABLE_CACHE = None  # type: ignore[attr-defined]
    before = len(_docker_guard.attempts)
    yield
    touched = _docker_guard.attempts[before:]
    if touched:
        pytest.fail(
            f"fast-suite test spawned the real docker CLI {touched!r} (#1103): force backend='tmpdir', monkeypatch "
            "check_docker_available and fake the runner, or mark it slow and add it to scripts/lane_rosters/slow.json",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _reset_maxim_path_caches() -> None:
    """Prevent one test's MAXIM_DATA_HOME override from surviving in caches."""
    from maxim.utils.paths import _reset_caches

    _reset_caches()
    try:
        yield
    finally:
        _reset_caches()


@pytest.fixture(autouse=True)
def _fresh_cost_ledger_per_test() -> Iterator[None]:
    """Give every test an empty default cost ledger.

    HOME is redirected once per PROCESS, so the default ``CostTrackerConfig().state_path`` is one file the whole
    session shares, and a tracker persists on its first ``record()`` (``_last_persist_time`` starts at 0). A test that
    recorded $3 through a default-config tracker left it on disk, and every later ``LLMRouter`` loaded it, judged the
    budget ``blocked`` and dispatched to no provider: 18 order-dependent failures in a serial full suite, invisible to
    CI's sharded run. The path is resolved at setup, before the test can override ``MAXIM_DATA_HOME``.
    """
    ledger = Path(os.environ.get("MAXIM_DATA_HOME") or (Path.home() / ".maxim")) / "util" / "cost_state.json"
    ledger.unlink(missing_ok=True)
    try:
        yield
    finally:
        ledger.unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def _fresh_device_state_per_test() -> Iterator[None]:
    """Give every test an empty default ``util/device_state.json`` (#1806 PR 1d).

    Every pinned-connect test that verifies a session records the address as that identity's second candidate
    (``hardware/device_state.py``). HOME is redirected once per PROCESS, so without this a cached address left by one
    test would become a later test's fallback candidate: the cost-ledger fixture's order-dependent class above.
    """
    state = Path(os.environ.get("MAXIM_DATA_HOME") or (Path.home() / ".maxim")) / "util" / "device_state.json"
    state.unlink(missing_ok=True)
    try:
        yield
    finally:
        state.unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def _no_saved_model_per_test() -> Iterator[None]:
    """Give every test an empty saved-model choice (``util/active_llm_model[.<role>].txt``).

    ``maxim.run(model=...)``, ``research(model=...)`` and ``--llm`` save the model for the next session, and a router
    build restores it. HOME is redirected once per PROCESS, so a model one test named was restored in every later
    test's build: ``test_api_verbs``'s ``test-model`` outranked the cloud setup in ``test_mesh_setup_over_cloud``, in
    the shard that runs both (the cost-ledger fixture's order-dependent class above).
    """
    util = Path(os.environ.get("MAXIM_DATA_HOME") or (Path.home() / ".maxim")) / "util"

    def clear() -> None:
        for state in util.glob("active_llm_model*.txt"):
            state.unlink(missing_ok=True)

    clear()
    try:
        yield
    finally:
        clear()


@pytest.fixture(autouse=True)
def _advisory_check_stubbed() -> Iterator[None]:
    """The advisory check (#1295) in tests: no run-start read, no fetch, and a fresh cache in the test HOME.

    ``cli.main`` reads ``util/advisory_cache.json`` at a run's start and logs a WARNING (D3); every test that calls
    ``cli.main`` would otherwise log it, and the once-per-process flag would make the second such test silent. Doctor
    tests would otherwise try api.github.com (the network guard blocks it, but counts it). So the read is a no-op, its
    flag is reset, and ``fetch_feed`` refuses; tests/unit/test_doctor_advisories.py takes the real ones (captured at
    its import). Saved and restored by hand, as the env scrubs here are (no ``monkeypatch``: see
    ``_isolate_maxim_supervisor_kill_env``)."""
    from maxim.doctor import advisories

    cache = Path(os.environ.get("MAXIM_DATA_HOME") or (Path.home() / ".maxim")) / "util" / advisories.CACHE_FILE
    cache.unlink(missing_ok=True)
    saved = (advisories.warn_at_run_start, advisories.fetch_feed)

    def _no_fetch(now: float) -> list:
        raise advisories.FeedUnavailable("tests never fetch")

    advisories.warn_at_run_start = lambda log=None: None
    advisories.fetch_feed = _no_fetch
    advisories._reset_run_start_for_tests()
    try:
        yield
    finally:
        advisories.warn_at_run_start, advisories.fetch_feed = saved
        advisories._reset_run_start_for_tests()
        cache.unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def _isolate_maxim_llm_profile_env():
    """Save and restore ``MAXIM_LLM_PROFILE`` across every test.

    Several paths in ``build_primary_router`` (the persisted-model
    restore at lane_backends.py:~741, the ``_maybe_pin_pre_upgrade_profile``
    migration, and ``_apply_local_llm_override``) read, set, or clear
    this env var as intentional side effects on the running process.
    Without isolation, a test that calls ``build_primary_router`` on a
    developer machine with a real ``~/.maxim/util/active_llm_model.txt``
    leaks the persisted profile into every subsequent test's env,
    breaking assertions that expect ``MAXIM_LLM_PROFILE`` to be absent
    or to match a specific value.

    This fixture runs for every test (not just tests/unit/) so CI
    machines with pre-existing Maxim state or test runs with --last
    behavior stay clean.
    """
    saved = os.environ.pop("MAXIM_LLM_PROFILE", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_LLM_PROFILE", None)
        if saved is not None:
            os.environ["MAXIM_LLM_PROFILE"] = saved


_INTERNAL_KEY_ENV = re.compile(r"^MAXIM_(LANE|PLACEMENT)_[A-Z0-9_]+_API_KEY$")


def _internal_key_env_names() -> list[str]:
    return [n for n in os.environ if _INTERNAL_KEY_ENV.match(n) and not n.endswith("_REMOTE_API_KEY")]


@pytest.fixture(autouse=True)
def _isolate_internal_lane_key_env():
    """Scrub the internal key variables ``build_primary_router`` reads for its #1371 warning
    (``MAXIM_LANE_<TIER>_API_KEY``, ``MAXIM_PLACEMENT_<KEY>_API_KEY``; never ``..._REMOTE_API_KEY``, which
    ``_isolate_config_json_env`` owns), and forget which were warned about, so one test's export cannot change a
    later test's warnings.

    Saves and restores ``os.environ`` itself, NOT through ``monkeypatch``: an autouse fixture requesting
    ``monkeypatch`` would set it up before ``tests/script_module_guard.py``'s check and so tear it down after,
    which reads a test's ``monkeypatch.setitem(sys.modules, ...)`` as a leak."""
    from maxim.runtime.lane_backends import _reset_ignored_key_env_warnings

    saved = {n: os.environ.pop(n) for n in _internal_key_env_names()}
    _reset_ignored_key_env_warnings()
    try:
        yield
    finally:
        for n in _internal_key_env_names():
            os.environ.pop(n, None)
        os.environ.update(saved)
        _reset_ignored_key_env_warnings()


def _cloud_lane_env_names() -> list[str]:
    return [n for n in os.environ if n.startswith("MAXIM_CLOUD_LANE_") and n.endswith("_MODEL")]


@pytest.fixture(autouse=True)
def _isolate_cloud_lane_env():
    """Scrub the ``MAXIM_CLOUD_LANE_<TIER>_MODEL`` family (``--cloud-lane``'s env alias): ``build_primary_router``
    refuses any tier but large first thing (#1781), so one test's leaked export would refuse every later build.
    Saves and restores ``os.environ`` itself, not through ``monkeypatch`` (see ``_isolate_internal_lane_key_env``)."""
    saved = {n: os.environ.pop(n) for n in _cloud_lane_env_names()}
    try:
        yield
    finally:
        for n in _cloud_lane_env_names():
            os.environ.pop(n, None)
        os.environ.update(saved)


@pytest.fixture(autouse=True)
def _isolate_prompt_style_env():
    """Scrub ``MAXIM_LLM_PROMPT_STYLE``: an unknown one refuses every router build (#2097), and a known one changes every
    profile's. Saves and restores ``os.environ`` itself, not through ``monkeypatch``."""
    saved = os.environ.pop("MAXIM_LLM_PROMPT_STYLE", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_LLM_PROMPT_STYLE", None)
        if saved is not None:
            os.environ["MAXIM_LLM_PROMPT_STYLE"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_role_env():
    """Scrub ``MAXIM_ROLE`` across every test (Plan 2 R2a).

    ``runtime/role.py::detect_and_apply_role`` exports the detected role
    to env so downstream code (``runtime/llm_server.py::_model_state_file``)
    can read it. Tests that exercise role detection or persisted-model
    paths would leak the value into every later test that constructs the
    runtime. Follow the auto-download scrub pattern: always unset on entry,
    restore any pre-existing user value on exit.
    """
    from maxim.runtime import role as _role

    saved = os.environ.pop("MAXIM_ROLE", None)
    _role._APPLIED = None  # apply_role's record of the source; it must not outlive the env it describes
    try:
        yield
    finally:
        os.environ.pop("MAXIM_ROLE", None)
        _role._APPLIED = None
        if saved is not None:
            os.environ["MAXIM_ROLE"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_allow_remote_update_env():
    """Scrub the remote-admin opt-in env vars across every test (2026-10-14).

    ``MAXIM_PROXY_ALLOW_REMOTE_UPDATE`` opens the leader's
    /v1/admin/{update,install,restart,llm-swap}; the legacy
    ``MAXIM_ALLOW_REMOTE_UPDATE`` (which older leaders ``setdefault``-ed to
    "1") is ignored with a warning. A value leaked from one test or the
    developer's shell would change every later proxy test, so both are
    unset on entry and restored after.
    """
    names = ("MAXIM_PROXY_ALLOW_REMOTE_UPDATE", "MAXIM_ALLOW_REMOTE_UPDATE")
    saved = {n: os.environ.pop(n, None) for n in names}
    try:
        yield
    finally:
        for n in names:
            os.environ.pop(n, None)
            if saved[n] is not None:
                os.environ[n] = saved[n]


@pytest.fixture(autouse=True)
def _isolate_maxim_tts_env():
    """Scrub the ``MAXIM_TTS_*`` vars across every test (#1437).

    ``MAXIM_TTS_ENABLED`` turns speech on for every later entry point, and with it a voice load and a
    local-speaker probe at start; ``MAXIM_TTS_MODEL`` and ``MAXIM_TTS_LOCAL`` change which voice and which
    speaker a later test's runtime would use.
    """
    names = ("MAXIM_TTS_ENABLED", "MAXIM_TTS_MODEL", "MAXIM_TTS_LOCAL")
    saved = {name: os.environ.pop(name, None) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _isolate_maxim_memory_strategy_env():
    """Scrub the ``MAXIM_MEMORY_*`` vars across every test (memory-strength Phase 2c).

    ``MAXIM_MEMORY_STRATEGY`` selects the RETENTION MODEL, so a leaked value would silently put
    every later test's Hippocampus and ATL on a different model from the one under test — and the
    plan's whole guarantee is that today's default is byte-identical until Phase 5 flips it.
    ``MAXIM_MEMORY_S_BASE`` / ``MAXIM_MEMORY_K`` (2c-3) tune that model's encoding equation, and a
    leaked one changes every later capture's stamped ``S`` without changing anything visible.
    """
    names = (
        "MAXIM_MEMORY_STRATEGY",
        "MAXIM_MEMORY_S_BASE",
        "MAXIM_MEMORY_K",
        "MAXIM_MEMORY_RETRO_TAU_US",
        "MAXIM_MEMORY_RETRO_CUTOFF_US",
    )
    saved = {name: os.environ.pop(name, None) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _scrub_ci_event_env(monkeypatch):
    """A test never inherits the runner's GitHub event (#1089).

    On a push to main the diff-scoped lints read ``GITHUB_EVENT_PATH`` and ask the Actions API for their base; a
    lint test running in that job would otherwise judge its fixture repo against the REAL push. Tests that want an
    event set it themselves (``tests/unit/_push_event_helpers.py::fake_push``)."""
    for name in ("GITHUB_EVENT_NAME", "GITHUB_EVENT_PATH", "GITHUB_BASE_REF", "PR_TITLE", "PR_BODY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _scrub_sdk_base_url_env(monkeypatch):
    """A test never inherits the developer's ``OPENAI_BASE_URL`` / ``ANTHROPIC_BASE_URL`` (#1913): the backends warn
    once when one is set, and doctor's cloud-endpoint rows report it. Tests that want one set it themselves."""
    for name in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _forget_built_client_proxies():
    """``utils/http.py::env_proxy_carries`` remembers the proxy settings every SDK client of the process was built with:
    a test that builds one behind a proxy must not change what a later test reads.

    Restores by hand, never through ``monkeypatch``: asking for it here sets it up before the leak guards, so a test's
    own patches would be undone only after the guards had already read them as leaks."""
    http = sys.modules.get("maxim.utils.http")
    if http is None:
        yield
        return
    before = http._sdk_client_proxy_maps
    http._sdk_client_proxy_maps = set()
    yield
    http._sdk_client_proxy_maps = before


@pytest.fixture(autouse=True)
def _scrub_robot_selection_env(monkeypatch):
    """A test never inherits the operator's robot-selection env (#1806 PR 0, PR 1c).

    ``MAXIM_ROBOT_NAME`` picks the daemon name on every legacy robot run, ``MAXIM_DEVICE`` names the robots.yaml
    entry exactly (``hardware/config.py::robot_request``), ``MAXIM_REACHY_HOST`` is ``maxim-diagnostics``' default host and ``MAXIM_ROBOT_TIMEOUT`` overrides the connect
    timeout. A leaked value from the developer's shell would make CLI-gate, selfy and diagnostics tests resolve a
    real robot name or host. Tests that want one set it themselves."""
    for name in ("MAXIM_ROBOT_NAME", "MAXIM_DEVICE", "MAXIM_REACHY_HOST", "MAXIM_ROBOT_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _isolate_maxim_internet_lowered_env():
    """Scrub ``MAXIM_INTERNET_LOWERED`` across every test (#1345).

    The agent's ``internet_access_toggle`` sets it in-process to lower internet for the rest of the session, and
    nothing unsets it, by design. Without this scrub, one test that lowers would turn internet off for every later
    test that reads the live policy. Restored on the way out so an operator-set value survives the session.
    """
    saved = os.environ.pop("MAXIM_INTERNET_LOWERED", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_INTERNET_LOWERED", None)
        if saved is not None:
            os.environ["MAXIM_INTERNET_LOWERED"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_auto_download_env():
    """Scrub ``MAXIM_AUTO_DOWNLOAD_MODELS`` across every test.

    P5's ``ensure_available`` reads this env var to decide whether to
    skip the download prompt. ``cli_utils.normalize_args`` sets it when
    ``--auto-download`` is passed. Without isolation, the
    ``test_normalize_args_sets_env_when_flag_set`` test would leak the
    env var into every later test that calls ``build_primary_router``,
    causing a real GGUF download against the developer's home directory.

    Always start each test with the var unset; restore it on the way out
    so any user-set value survives the test session.
    """
    saved = os.environ.pop("MAXIM_AUTO_DOWNLOAD_MODELS", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_AUTO_DOWNLOAD_MODELS", None)
        if saved is not None:
            os.environ["MAXIM_AUTO_DOWNLOAD_MODELS"] = saved


@pytest.fixture(autouse=True)
def _reset_download_decline_memory():
    """Reset the download gate's decline memory (#1396) around every test.

    ``models/download.py`` keeps a module-level "no" memory that ``cli.py::_main_guarded`` scopes; a test that leaves
    a scope open (or arms one) would make a later test's gate skip its question. Touches the module only when it is
    already imported (never imports maxim from here), and requests no ``monkeypatch``: an autouse fixture that does
    reorders teardown after the scripts-module guard (the #1371 lesson).
    """
    mod = sys.modules.get("maxim.models.download")
    if mod is not None:
        mod._reset_decline_memory_for_tests()
    yield
    mod = sys.modules.get("maxim.models.download")
    if mod is not None:
        mod._reset_decline_memory_for_tests()


@pytest.fixture(autouse=True)
def _isolate_maxim_harness_run_id_env():
    """Scrub ``MAXIM_HARNESS_RUN_ID`` across every test (M1b, #1003).

    A harness sets it on each sub-sim; every sim's ``capture_start_provenance`` then stamps it as
    ``provenance.harness_run_id``, the key a harness uses to find its own report. A leaked value would
    stamp a foreign run id into every later test's report, and a leaked ``scripts/_provenance`` cache
    would hand one test's id to the next, so both are reset.
    """
    saved = os.environ.pop("MAXIM_HARNESS_RUN_ID", None)
    cached = sys.modules.get("_provenance")
    if cached is not None:
        cached._RUN_ID.clear()
    try:
        yield
    finally:
        os.environ.pop("MAXIM_HARNESS_RUN_ID", None)
        if saved is not None:
            os.environ["MAXIM_HARNESS_RUN_ID"] = saved
        cached = sys.modules.get("_provenance")
        if cached is not None:
            cached._RUN_ID.clear()


@pytest.fixture(autouse=True)
def _isolate_maxim_log_display_env():
    """Scrub log/display env vars introduced by feat/log-display-improvements.

    ``MAXIM_REPORT_JSON`` is set by ``cli.py`` when ``--report-json`` is
    passed and read by the orchestrator at sim-end to emit the report.
    ``MAXIM_LOG_FILE_MAX_BYTES`` and ``MAXIM_LOG_FILE_BACKUP_COUNT``
    are read by ``configure_logging`` when attaching the JSONL handler
    for ``MAXIM_LOG_FILE``.  Per the lessons-learned rule that opt-in
    env vars in hot startup paths need autouse scrubs (CLAUDE.md),
    pair every new ``MAXIM_*`` with isolation here so a CLI test that
    sets one of them does not leak into every later test that calls
    ``build_primary_router`` or ``configure_logging``.

    Always start each test with the vars unset; restore on the way out
    so any user-set values survive the test session.
    """
    keys = ("MAXIM_REPORT_JSON", "MAXIM_LOG_FILE_MAX_BYTES", "MAXIM_LOG_FILE_BACKUP_COUNT")
    saved = {k: os.environ.pop(k, None) for k in keys}
    try:
        yield
    finally:
        for k in keys:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]


@pytest.fixture(autouse=True)
def _reset_optional_dep_fallback_warnings():
    """Clear the process-scoped warn-once dedup set in optional_deps.

    ``warn_optional_fallback`` emits exactly one log per (import, feature) per
    process. Without resetting between tests, a test that triggers a fallback
    notice would suppress the same notice in every later test that asserts on
    it. Mirrors the autouse env-scrub pattern above.
    """
    from maxim.utils.optional_deps import _reset_optional_dep_warnings_for_test

    _reset_optional_dep_warnings_for_test()
    try:
        yield
    finally:
        _reset_optional_dep_warnings_for_test()


@pytest.fixture(autouse=True)
def _isolate_maxim_sim_aut_turn_timeout_env():
    """Scrub MAXIM_SIM_AUT_TURN_TIMEOUT_S (sim-runner AUT turn timeout).

    Read in the generative-runner hot path via
    ``generative_runner._aut_turn_timeout`` → ``resolve_setting``. Per
    the CLAUDE.md rule that opt-in env vars in hot startup/sim paths need
    autouse scrubs, isolate it so a test that sets it does not leak into
    every later sim test. Restores any user value on exit.
    """
    saved = os.environ.pop("MAXIM_SIM_AUT_TURN_TIMEOUT_S", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SIM_AUT_TURN_TIMEOUT_S", None)
        if saved is not None:
            os.environ["MAXIM_SIM_AUT_TURN_TIMEOUT_S"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_sim_substrate_explore_env():
    """Scrub MAXIM_SIM_SUBSTRATE_EXPLORE_BONUS_WEIGHT (exploration policy).

    Read in the bio-stack construction hot path via
    ``build_bio_stack`` → ``resolve_setting("sim.substrate_explore_bonus_weight")``.
    Per the CLAUDE.md rule that opt-in env vars in hot startup paths need
    autouse scrubs, isolate it so a test that sets it does not leak into
    every later test that builds a bio-stack (which would silently turn
    substrate exploration on). Restores any user value on exit.
    """
    saved = os.environ.pop("MAXIM_SIM_SUBSTRATE_EXPLORE_BONUS_WEIGHT", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SIM_SUBSTRATE_EXPLORE_BONUS_WEIGHT", None)
        if saved is not None:
            os.environ["MAXIM_SIM_SUBSTRATE_EXPLORE_BONUS_WEIGHT"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_sim_drive_gate_env():
    """Scrub MAXIM_SIM_DRIVE_GATE_ENABLED (drive-gating opt-in, Exp 42).

    Read in the bio-stack construction hot path via
    ``build_bio_stack`` → ``resolve_setting("sim.drive_gate_enabled")``.
    Per the CLAUDE.md rule that opt-in env vars in hot startup paths need
    autouse scrubs, isolate it so a test that sets it does not leak into
    every later test that builds a bio-stack (which would silently turn
    drive-gating on and invert recommend_action selection). Restores any
    user value on exit.
    """
    saved = os.environ.pop("MAXIM_SIM_DRIVE_GATE_ENABLED", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SIM_DRIVE_GATE_ENABLED", None)
        if saved is not None:
            os.environ["MAXIM_SIM_DRIVE_GATE_ENABLED"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_nac_min_confidence():
    """Scrub ``MAXIM_NAC_MIN_CONFIDENCE`` across every test.

    Added in 0.9.1 (release_0_9_1.md Stage 0a). Overrides the
    ``min_confidence`` threshold in ``propose_via_substrate`` for
    Roy-2c (H1 vs H2 disambiguator). Per CLAUDE.md "opt-in env vars
    in hot startup paths need autouse scrubs", pair the env-var
    reader at substrate_proposal._resolve_min_confidence with this scrub so
    a CLI/Roy test that sets the var does not leak into every later
    test that constructs the agent loop.
    """
    saved = os.environ.pop("MAXIM_NAC_MIN_CONFIDENCE", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_NAC_MIN_CONFIDENCE", None)
        if saved is not None:
            os.environ["MAXIM_NAC_MIN_CONFIDENCE"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_sim_planning_liveness_env():
    """Scrub ``MAXIM_SIM_PLANNING_LIVENESS`` across every test.

    Operator opt-OUT for the D13 planning-liveness abort (default ON). Per
    CLAUDE.md "opt-in env vars in hot startup paths need autouse scrubs": a
    test that disables the abort to reproduce the pre-fix livelock must not
    leak that into later tests, which would silently restore the very bug the
    guards exist to detect.
    """
    saved = os.environ.pop("MAXIM_SIM_PLANNING_LIVENESS", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SIM_PLANNING_LIVENESS", None)
        if saved is not None:
            os.environ["MAXIM_SIM_PLANNING_LIVENESS"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_deterministic_scene_embodiment_env():
    """Scrub ``MAXIM_DETERMINISTIC_SCENE_EMBODIMENT`` across every test.

    G1 (controlled_llm_primary_embodied_harness.md): forces scene-affordance
    self_effect to write to the AUT body in LLM-primary too (deterministic
    safe-vs-harm signal), which otherwise defaults ON only for
    substrate-primary. Per CLAUDE.md "opt-in env vars in hot startup paths
    need autouse scrubs" — a test that sets it must not leak into Exp 37/38-
    shaped runs that rely on the narrator-mediated default.
    """
    saved = os.environ.pop("MAXIM_DETERMINISTIC_SCENE_EMBODIMENT", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_DETERMINISTIC_SCENE_EMBODIMENT", None)
        if saved is not None:
            os.environ["MAXIM_DETERMINISTIC_SCENE_EMBODIMENT"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_motor_credit_trace_env():
    """Scrub ``MAXIM_MOTOR_CREDIT_TRACE`` across every test.

    Exp 49 seam: gates the ``motor_credit.measured`` structured JSONL
    event in embodiment/tool_bridge.py. Logging-only (no side effects),
    but a leaked enable would spray extra log records into unrelated
    tests' caplog assertions — same scrub discipline as the other
    harness toggles.
    """
    saved = os.environ.pop("MAXIM_MOTOR_CREDIT_TRACE", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_MOTOR_CREDIT_TRACE", None)
        if saved is not None:
            os.environ["MAXIM_MOTOR_CREDIT_TRACE"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_exp44_capture_log_env():
    """Scrub ``MAXIM_EXP44_CAPTURE_LOG`` across every test.

    Exp 44 counterfactual capture (scripts/exp44): when set, the sim
    orchestrator wraps the AUT's PromptBuilder and appends paired
    (full/ablated) prompts to the named JSONL. Per CLAUDE.md "opt-in env
    vars in hot startup paths need autouse scrubs" — a test that sets it
    must not leak capture-file writes into later orchestrator-touching
    tests. (Post-merge review round 2026-07-26.)
    """
    saved = os.environ.pop("MAXIM_EXP44_CAPTURE_LOG", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_EXP44_CAPTURE_LOG", None)
        if saved is not None:
            os.environ["MAXIM_EXP44_CAPTURE_LOG"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_cradle_mother_disable_care_env():
    """Scrub ``MAXIM_CRADLE_MOTHER_DISABLE_CARE`` across every test.

    cradle_mother (dormant demo) no_feed arm — zeroes the mother's feed/guide.
    Read in the generative-runner per-turn loop; per CLAUDE.md "opt-in env vars in
    hot paths need autouse scrubs" (its two siblings MAXIM_OPERANT_ONLY_CREDIT /
    MAXIM_SUBSTRATE_TOOL_WHITELIST each got one) — a test that sets it must not
    leak into other generative-campaign tests.
    """
    saved = os.environ.pop("MAXIM_CRADLE_MOTHER_DISABLE_CARE", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_CRADLE_MOTHER_DISABLE_CARE", None)
        if saved is not None:
            os.environ["MAXIM_CRADLE_MOTHER_DISABLE_CARE"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_substrate_actions_per_turn_env():
    """Scrub ``MAXIM_SUBSTRATE_ACTIONS_PER_TURN`` across every test.

    The Exp 48 thrashing fix: turn-scoped action budget for the
    substrate-primary AUT, read at sim-orchestrator bridge construction.
    Per CLAUDE.md "opt-in env vars in hot paths need autouse scrubs" — a
    test that sets it must not leak a bound into other sim-constructing
    tests (a leaked bound silently caps every later substrate run).
    """
    saved = os.environ.pop("MAXIM_SUBSTRATE_ACTIONS_PER_TURN", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SUBSTRATE_ACTIONS_PER_TURN", None)
        if saved is not None:
            os.environ["MAXIM_SUBSTRATE_ACTIONS_PER_TURN"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_substrate_tool_whitelist_env():
    """Scrub ``MAXIM_SUBSTRATE_TOOL_WHITELIST`` across every test.

    cradle_mother: restricts substrate-primary action selection to a minimal
    affordance repertoire so generic always-succeed tools (sense_presence, …)
    don't out-compete the orient turns. Read in propose_via_substrate — per
    CLAUDE.md "opt-in env vars in hot paths need autouse scrubs" — a test that
    sets it must not leak into other substrate-primary runs.
    """
    saved = os.environ.pop("MAXIM_SUBSTRATE_TOOL_WHITELIST", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SUBSTRATE_TOOL_WHITELIST", None)
        if saved is not None:
            os.environ["MAXIM_SUBSTRATE_TOOL_WHITELIST"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_operant_only_credit_env():
    """Scrub ``MAXIM_OPERANT_ONLY_CREDIT`` across every test.

    cradle_mother: suppresses the tool-success cluster-reward floor so a
    caregiver's operant feed is the sole teacher (``NAc.credit_operant_reward``).
    Read in the ``record_outcome`` hot path — per CLAUDE.md "opt-in env vars in
    hot startup paths need autouse scrubs" — a test that sets it must not leak
    into other substrate-primary runs that rely on the tool-success floor.
    """
    saved = os.environ.pop("MAXIM_OPERANT_ONLY_CREDIT", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_OPERANT_ONLY_CREDIT", None)
        if saved is not None:
            os.environ["MAXIM_OPERANT_ONLY_CREDIT"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_sim_audio_orient_env():
    """Scrub ``MAXIM_SIM_AUDIO_ORIENT`` across every test.

    Thalamic-relay stage 4 (thalamus_relay_design_pass.md): opts a synthetic
    audio-orient channel into the AUT percept stream at orchestrator wiring
    time. Per CLAUDE.md "opt-in env vars in hot startup paths need autouse
    scrubs" — a test that sets it must not leak into other sim-shaped runs.
    """
    _keys = ("MAXIM_SIM_AUDIO_ORIENT", "MAXIM_SIM_AUDIO_SALIENCE", "MAXIM_SIM_AUDIO_NOVELTY")
    saved = {k: os.environ.pop(k, None) for k in _keys}
    try:
        yield
    finally:
        for k in _keys:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]


@pytest.fixture(autouse=True)
def _isolate_maxim_imagination_env():
    """Scrub ``MAXIM_DISABLE_IMAGINATION`` across every test.

    Universal imagination gate (Exp 44, 2026-07-15): when set, the AUT
    ImaginationTrigger is constructed disabled — killing BOTH the per-turn
    design path and the world-builder manifest — so a controlled arc presents
    only its declared entities. Per CLAUDE.md "opt-in env vars in hot startup
    paths need autouse scrubs".
    """
    saved = os.environ.pop("MAXIM_DISABLE_IMAGINATION", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_DISABLE_IMAGINATION", None)
        if saved is not None:
            os.environ["MAXIM_DISABLE_IMAGINATION"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_body_state_prompt_env():
    """Scrub ``MAXIM_ENABLE_BODY_STATE_PROMPT`` across every test.

    Exp 44 opt-in (docs/plans/deferred/acting_coach_body_state_ablation.md): when
    set, AgentFactory wires the executor's Embodiment into
    MemoryHub.embodiment, activating the body_state prompt section. Per
    CLAUDE.md "opt-in env vars in hot startup paths need autouse scrubs",
    a wiring test must not leak arm-B/C state into later tests that
    construct agents.
    """
    saved = os.environ.pop("MAXIM_ENABLE_BODY_STATE_PROMPT", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_ENABLE_BODY_STATE_PROMPT", None)
        if saved is not None:
            os.environ["MAXIM_ENABLE_BODY_STATE_PROMPT"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_coach_body_layers_env():
    """Scrub ``MAXIM_DISABLE_COACH_BODY_LAYERS`` across every test.

    Exp 44 arm-B toggle: disables Acting Coach Layers 2+4 while keeping
    Layers 1+3 (read once per construction via
    acting_coach_config_from_env at the cli/orchestrator producer sites).
    """
    saved = os.environ.pop("MAXIM_DISABLE_COACH_BODY_LAYERS", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_DISABLE_COACH_BODY_LAYERS", None)
        if saved is not None:
            os.environ["MAXIM_DISABLE_COACH_BODY_LAYERS"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_nac_reward_bias_disabled():
    """Scrub ``MAXIM_NAC_REWARD_BIAS_DISABLED`` across every test.

    Added for Exp 37 cross-session graduation ablation arm 3
    (docs/experiments/37_cross_session_graduation.md). When set,
    NAc's ``distribute_reward``, ``decay_reward_biases``, and
    ``get_agent_tool_biases`` early-exit as no-ops to test whether
    bio-learning is load-bearing for the cross-session behavioral
    delta. Per CLAUDE.md "opt-in env vars in hot startup paths need
    autouse scrubs", pair the env-var reader at NAc.__init__ with
    this scrub so an ablation test does not leak the disabled state
    into every later test that constructs an NAc.
    """
    saved = os.environ.pop("MAXIM_NAC_REWARD_BIAS_DISABLED", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_NAC_REWARD_BIAS_DISABLED", None)
        if saved is not None:
            os.environ["MAXIM_NAC_REWARD_BIAS_DISABLED"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_ec_trace_env():
    """Scrub ``MAXIM_EC_TRACE_ACTIVATIONS`` across every test.

    Added in 0.9.1 (release_0_9_1.md Stage 0d). Gates per-tick
    ``sim_ec_activation`` JSONL emission from
    ``EntorhinalCortex.pattern_complete_or_separate``. The Roy-4
    iteration sets this in the runner environment to capture the
    co-activation matrix for the proposed cross-modal Hebbian binding
    rule validation. Per CLAUDE.md "opt-in env vars in hot startup
    paths need autouse scrubs", pair the env-var reader at
    ``similarity/ec.py::_ec_trace_enabled`` with this scrub so a test
    that sets the var does not leak emission events into every later
    test that constructs an EC.
    """
    saved = os.environ.pop("MAXIM_EC_TRACE_ACTIVATIONS", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_EC_TRACE_ACTIVATIONS", None)
        if saved is not None:
            os.environ["MAXIM_EC_TRACE_ACTIVATIONS"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_disable_cluster_bias_annotation():
    """Scrub ``MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION`` across every test.

    Added in 0.9.1 (release_0_9_1.md Stage 2). Gates Wire-A's
    cluster-bias annotation read at the agent-loop LLM-submission site.
    Default OFF (annotation ON) per the release plan; the Roy-3
    ablation iteration sets this to ``1`` to compare annotation-on
    vs annotation-off arms. Per CLAUDE.md "opt-in env vars in hot
    startup paths need autouse scrubs", pair the env-var reader at
    ``runtime/agent_loop.py`` with this scrub so a Roy-3 ablation test
    does not leak annotation-disabled state into every later test
    that constructs the agent loop.
    """
    saved = os.environ.pop("MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION", None)
        if saved is not None:
            os.environ["MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_disable_variance_annotation():
    """Scrub ``MAXIM_DISABLE_VARIANCE_ANNOTATION`` across every test.

    Added in 0.9.1 (release_0_9_1.md Stage 4 — Wire 1). Gates the
    risk-sensitive variance annotation read at the agent-loop
    LLM-submission site (mirrors Wire-A's ablation gate above).
    Default OFF (annotation ON) per the release plan; Roy-3 may
    set this to ``1`` to compare variance-annotation-on vs -off
    arms. Per CLAUDE.md "opt-in env vars in hot startup paths
    need autouse scrubs", pair the env-var reader at
    ``runtime/agent_loop.py`` with this scrub so a Roy-3 ablation
    test does not leak annotation-disabled state into every later
    test that constructs the agent loop.
    """
    saved = os.environ.pop("MAXIM_DISABLE_VARIANCE_ANNOTATION", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_DISABLE_VARIANCE_ANNOTATION", None)
        if saved is not None:
            os.environ["MAXIM_DISABLE_VARIANCE_ANNOTATION"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_disable_imagination_substrate_signal():
    """Scrub ``MAXIM_DISABLE_IMAGINATION_SUBSTRATE_SIGNAL`` across every test.

    Added in W2 MVP (imagination_substrate_signals.md Hookup 1). Gates
    the substrate-aware manifest read at the sim orchestrator scene-load
    site (parallel to Wire-A's ablation gate above). Default OFF
    (substrate-aware manifest ON); Roy iterations set this to ``1`` to
    measure W2's contribution by comparing on-vs-off arms. Per
    CLAUDE.md "opt-in env vars in hot startup paths need autouse
    scrubs", pair the env-var reader at ``simulation/orchestrator.py``
    with this scrub so a Roy ablation test does not leak the disabled
    state into every later test that constructs the AUT orchestrator.
    """
    saved = os.environ.pop("MAXIM_DISABLE_IMAGINATION_SUBSTRATE_SIGNAL", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_DISABLE_IMAGINATION_SUBSTRATE_SIGNAL", None)
        if saved is not None:
            os.environ["MAXIM_DISABLE_IMAGINATION_SUBSTRATE_SIGNAL"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_deep_embodiment():
    """Reset ``resolution._resolved_depth`` + scrub ``MAXIM_DEEP_EMBODIMENT``.

    The module-level cache in ``embodiment/resolution.py`` persists across
    tests in the same process. Without isolation, any test that calls
    ``get_embodiment_depth()`` caches the value and leaks to later tests.
    """
    saved = os.environ.pop("MAXIM_DEEP_EMBODIMENT", None)
    try:
        from maxim.embodiment.resolution import reset_depth

        reset_depth()
    except ImportError:
        pass
    try:
        yield
    finally:
        try:
            from maxim.embodiment.resolution import reset_depth

            reset_depth()
        except ImportError:
            pass
        os.environ.pop("MAXIM_DEEP_EMBODIMENT", None)
        if saved is not None:
            os.environ["MAXIM_DEEP_EMBODIMENT"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_substrate_path_env():
    """Scrub ``MAXIM_SUBSTRATE_PATH`` across every test.

    P1's ``MemoryHub._wire_substrate_encoder`` reads this env var to
    decide whether to activate the substrate encoding path. Without
    isolation, tests that set this var leak the encoder into every
    later test that constructs a MemoryHub.
    """
    saved = os.environ.pop("MAXIM_SUBSTRATE_PATH", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_SUBSTRATE_PATH", None)
        if saved is not None:
            os.environ["MAXIM_SUBSTRATE_PATH"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_concept_decomposition_env():
    """Scrub ``MAXIM_CONCEPT_DECOMPOSITION`` across every test.

    ``MemoryHub._wire_substrate_encoder`` reads this env var to decide
    whether to construct a ConceptDecomposer. Without isolation, tests
    that set this var leak spaCy model loading into every later test
    that constructs a MemoryHub with MAXIM_SUBSTRATE_PATH=1.
    """
    saved = os.environ.pop("MAXIM_CONCEPT_DECOMPOSITION", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_CONCEPT_DECOMPOSITION", None)
        if saved is not None:
            os.environ["MAXIM_CONCEPT_DECOMPOSITION"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_llm_call_timeout_env():
    """Scrub ``MAXIM_LLM_CALL_TIMEOUT_S`` across every test (Plan 3.5 R2).

    ``LLMWorker.__init__`` reads this env var to override the agent-level
    LLM call timeout. Tests that set it to simulate fast timeouts or slow
    timeouts would leak the value into every later test that constructs
    an LLMWorker, breaking assertions about default behavior and causing
    flaky timing tests. Follow the Plan 2 R2a pattern: always unset on
    entry, restore any pre-existing user value on exit.
    """
    saved = os.environ.pop("MAXIM_LLM_CALL_TIMEOUT_S", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_LLM_CALL_TIMEOUT_S", None)
        if saved is not None:
            os.environ["MAXIM_LLM_CALL_TIMEOUT_S"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_auto_undrain_probe_interval_env():
    """Scrub ``MAXIM_AUTO_UNDRAIN_PROBE_INTERVAL_S`` across every test (Plan 4 C4.6).

    ``AutoUndrainProber`` reads this env var at construction. A test that
    sets a fast interval for unit testing would leak into later tests that
    construct the runtime, spawning real background threads with unexpected
    intervals. Same pattern as ``_isolate_maxim_auto_download_env``.
    """
    saved = os.environ.pop("MAXIM_AUTO_UNDRAIN_PROBE_INTERVAL_S", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_AUTO_UNDRAIN_PROBE_INTERVAL_S", None)
        if saved is not None:
            os.environ["MAXIM_AUTO_UNDRAIN_PROBE_INTERVAL_S"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_cancellation_contextvar():
    """Scrub the cancellation ``ContextVar`` between tests (Plan 3.5 R4).

    ``maxim.utils.cancellation._cancel_event_var`` is module-level state
    that persists across tests in the same pytest process. If a test (or
    a sim helper invoked from a test) calls ``set_cancel_event`` and
    leaks the binding without ``reset_cancel_event``, every later test
    that exercises ``LLMWorker._call_llm_with_timeout`` inherits the
    stale Event — which can cause confusing failures where the orphan
    thread sees a wrong Event reference and either fires cancellation
    spuriously or fails to fire it at all.

    Pattern: force the binding to None on test entry, restore the prior
    binding on exit. Same shape as the env-var scrubs above but applied
    to a ContextVar instead of os.environ.
    """
    from maxim.utils.cancellation import (
        reset_cancel_event,
        set_cancel_event,
    )

    scrub_token = set_cancel_event(None)
    try:
        yield
    finally:
        reset_cancel_event(scrub_token)


@pytest.fixture(autouse=True)
def _isolate_maxim_request_context_contextvar():
    """Scrub the ``RequestContext`` ``ContextVar`` between tests (Plan 4 A.2).

    Plan 4 A.2 added a boundary ``set_context(normalized_ctx)`` call in
    ``LLMWorker._call_llm_with_timeout`` so that
    ``maxim.utils.http._current_context`` populates X-Maxim-* outbound
    headers and acts as a fallback for
    ``_normalize_request_context(None)``. If a test leaks a binding
    without calling ``reset_context``, every later test that asserts on
    ``_normalize_request_context(None) is empty`` or that reads
    ``current_context()`` inherits the stale ``RequestContext``.

    This is the exact same bug class the pre-merge review flagged as
    latent in ``tests/unit/test_backend_error_taxonomy.py::
    test_normalize_request_context_handles_none``. The fixture forces
    the binding to None on test entry and restores the prior binding on
    exit — matching the cancellation-contextvar pattern above.
    """
    from maxim.utils.http import reset_context, set_context

    scrub_token = set_context(None)
    try:
        yield
    finally:
        reset_context(scrub_token)


@pytest.fixture(autouse=True)
def _isolate_discovery_state():
    """Reset SEM Tool Discovery module-level state between tests.

    ``tools/discovery.py`` has module-level mutable dicts (``_tool_last_used``
    and ``_goal_selected``) that persist across tests in the same process.
    A test that calls ``mark_tool_used("slash", 5)`` would leak the entry
    into every later test that calls ``evict_stale_discoveries``.

    Pattern: reset on entry so every test starts with a clean slate.
    """
    from maxim.tools.discovery import reset_discovery_state

    reset_discovery_state()
    yield
    reset_discovery_state()


@pytest.fixture(autouse=True)
def _isolate_maxim_nac_temporal_credit_weight_env():
    """Scrub ``MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT`` across every test.

    NAc.__init__ reads this env var to override the temporal credit weight
    for SCN-coupled eligibility. A test that sets a custom weight would
    leak into every later test that constructs a NAc instance.
    """
    saved = os.environ.pop("MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT", None)
        if saved is not None:
            os.environ["MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT"] = saved


@pytest.fixture(autouse=True)
def _isolate_maxim_nac_cluster_reward_bias_decay_tau_env():
    """Scrub ``MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU`` across every test.

    NAc.__init__ reads this env var to override the Wire-A cluster-keyed
    reward-bias decay timescale. A test that sets a custom tau would leak
    into every later test that constructs a NAc instance and silently
    change cluster bias decay rates project-wide.
    """
    saved = os.environ.pop("MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU", None)
        if saved is not None:
            os.environ["MAXIM_NAC_CLUSTER_REWARD_BIAS_DECAY_TAU"] = saved


def _reset_auto_detected_llm_profile() -> None:
    """Forget the C7a auto-detect's process-scoped record of the profile it exported (``cli_utils``), which a plan's
    LLM label reads: a test that ran the auto-detect would otherwise label a later test's pin (#1806 PR 2b-ii)."""
    import sys

    module = sys.modules.get("maxim.cli_utils")
    if module is not None:
        module._auto_detected_profile = None


@pytest.fixture(autouse=True)
def _isolate_config_json_env():
    """Scrub every env var absorbed by ``runtime/config_loader`` AND clear
    the loader's lazy singleton + once-per-startup deprecation set
    AND clean any ``config.json`` / ``api_key`` files left on disk by
    a previous test's ``set_field`` / ``peer connect`` call.

    Pairs with the C1 + C4 work in config_unification.md. Without this
    scrub:

    - Env-var leak: a test that exports any of the ~28 absorbed env
      vars (e.g. ``MAXIM_LANE_LARGE_REMOTE_URL`` set by a peer test)
      would silently flip its later ``resolve_setting`` source from
      ``"default"`` to ``"env"``.
    - File-state leak: the ``XDG_CONFIG_HOME`` override at the top
      of this conftest points every test at a shared tmp directory.
      A test that writes ``config.json`` (via ``maxim config set``
      or the C4 dual-write in ``peer connect``) would leak that file
      into every later test's ``load_config()`` view.

    Mirrors the existing ``_isolate_maxim_*`` pattern. Lazy-cleanup
    of the loader's singleton state + on-disk files guarantees test
    ordering doesn't matter — every test starts with a fresh
    ``MaximConfig()``-default view.
    """
    from maxim.runtime.config_loader import (
        _ABSORBED_ENV_VARS,
        _reset_warned_envs,
        config_path,
        reset_config_cache,
    )
    from maxim.runtime.lane_backends import _reset_lane_env_applied
    from maxim.runtime.leader_proxy import _reset_proxy_context_window_cache_for_test

    def _clean_disk_state() -> None:
        try:
            cp = config_path()
            # api_key = the mesh key; llm_server_key (+ its creation lock) = a non-leader's spawned-server key
            # (#1314), which any solo test that spawns writes here and a later doctor test would then read. peer.yml =
            # a leader URL the projection's fallback dials: one left by a test routed every later build to it (#2075).
            for p in (
                cp,
                cp.parent / "api_key",
                cp.parent / "llm_server_key",
                cp.parent / "llm_server_key.lock",
                cp.parent / "peer.yml",
            ):
                try:
                    if p.is_file():
                        p.unlink()
                except OSError:
                    pass
        except Exception:
            pass

    saved = {name: os.environ.pop(name, None) for name in _ABSORBED_ENV_VARS}
    _reset_warned_envs()
    reset_config_cache()
    _reset_lane_env_applied()
    _reset_auto_detected_llm_profile()
    _reset_proxy_context_window_cache_for_test()
    _clean_disk_state()
    try:
        yield
    finally:
        for name in _ABSORBED_ENV_VARS:
            os.environ.pop(name, None)
            if saved[name] is not None:
                os.environ[name] = saved[name]
        _reset_warned_envs()
        reset_config_cache()
        _reset_lane_env_applied()
        _reset_auto_detected_llm_profile()
        _reset_proxy_context_window_cache_for_test()
        _clean_disk_state()


# ─────────────────────────────────────────────────────────────────────────────
# Memory Types Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_perception():
    """Standard test perception."""
    from maxim.memory.types import Perception

    return Perception(
        observations={"x": 320, "y": 240},
        detected_objects=["mug", "table"],
        detected_people=["person_1"],
        salience=0.6,
        novelty=0.5,
        cli_input=None,
        transcript=None,
    )


@pytest.fixture
def high_salience_perception():
    """High-salience perception for immediate promotion tests."""
    from maxim.memory.types import Perception

    return Perception(
        observations={"x": 320, "y": 240},
        detected_objects=["fire", "emergency"],
        detected_people=[],
        salience=0.98,
        novelty=0.95,
        cli_input="urgent situation",
        transcript=None,
    )


@pytest.fixture
def sample_context():
    """Standard test context."""
    from maxim.memory.types import Context

    return Context(
        active_goal="find mug",
        active_mode="exploration",
    )


@pytest.fixture
def sample_decision():
    """Standard test decision."""
    from maxim.memory.types import Decision

    return Decision(
        intent={"goal": "find mug", "action": "look_around"},
        reasoning="Looking for mug in workspace",
        confidence=0.8,
    )


@pytest.fixture
def sample_action():
    """Standard test action."""
    from maxim.memory.types import Action

    return Action(
        tool_name="look_around",
        tool_params={"direction": "left"},
    )


@pytest.fixture
def sample_outcome():
    """Standard successful outcome."""
    from maxim.memory.types import Outcome

    return Outcome(
        success=True,
        result={"found": True, "object": "mug"},
        error=None,
        evaluations=[],
    )


@pytest.fixture
def failed_outcome():
    """Standard failed outcome."""
    from maxim.memory.types import Outcome

    return Outcome(
        success=False,
        result=None,
        error="Target not found",
        evaluations=[],
    )


@pytest.fixture
def complete_memory_args(sample_perception, sample_context, sample_decision, sample_action, sample_outcome):
    """All arguments needed for Hippocampus.capture()."""
    return {
        "perception": sample_perception,
        "context": sample_context,
        "decision": sample_decision,
        "action": sample_action,
        "outcome": sample_outcome,
        "encoding": EncodingSignals.unmeasured("api"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Core System Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def hippocampus():
    """Fresh Hippocampus instance with no persistence."""
    from maxim.memory.hippocampus import Hippocampus, HippocampusConfig

    config = HippocampusConfig(
        persistence_path=None,  # No disk persistence
        enable_sleep_consolidation=True,
        auto_save_after_sleep=False,
    )
    return Hippocampus(config)


@pytest.fixture
def scn():
    """Fresh SCN instance."""
    from maxim.time.scn import SCN

    return SCN()


@pytest.fixture
def nac():
    """Fresh NAc instance."""
    from maxim.decisions.nac import NAc, NACConfig

    config = NACConfig(
        max_links=1000,
        min_confidence_threshold=0.3,
        base_learning_rate=0.2,
    )
    return NAc(config)


@pytest.fixture
def focus_learner(tmp_path):
    """Fresh FocusLearner with temp persistence."""
    from maxim.proprioception.focus_learner import FocusLearner, FocusLearnerConfig

    config = FocusLearnerConfig(
        initial_gain=0.7,
        learning_rate=0.2,
        persist_path=str(tmp_path / "focus_learner.json"),
        auto_save_interval=0,  # Disable auto-save for tests
        min_result_delay=0.0,  # No delay for testing
    )
    return FocusLearner(config=config)


@pytest.fixture
def escalation_bridge(hippocampus, scn, nac, tmp_path):
    """Fresh EscalationLearningBridge with temp persistence."""
    from maxim.bridges.escalation_bridge import EscalationLearningBridge

    return EscalationLearningBridge(
        hippocampus=hippocampus,
        scn=scn,
        nac=nac,
        persist_path=str(tmp_path / "escalation.json"),
        auto_save_interval=0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Temporal Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def temporal_signature_morning():
    """Morning temporal signature (9am Monday)."""
    from maxim.time.temporal_signature import TemporalSignature

    return TemporalSignature(
        timestamp=1704103200.0,  # Example timestamp
        circadian_phase=9 / 24,  # 9am
        weekly_phase=0 / 7,  # Monday
        monthly_phase=0.25,  # Week 1
        annual_phase=0.0,  # January
    )


@pytest.fixture
def temporal_signature_evening():
    """Evening temporal signature (8pm Friday)."""
    from maxim.time.temporal_signature import TemporalSignature

    return TemporalSignature(
        timestamp=1704499200.0,  # Example timestamp
        circadian_phase=20 / 24,  # 8pm
        weekly_phase=4 / 7,  # Friday
        monthly_phase=0.75,  # Week 3
        annual_phase=0.5,  # June
    )


# ─────────────────────────────────────────────────────────────────────────────
# Causal Link Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def valence_positive():
    """Positive valence enum."""
    from maxim.decisions.causal_link import Valence

    return Valence.POSITIVE


@pytest.fixture
def valence_negative():
    """Negative valence enum."""
    from maxim.decisions.causal_link import Valence

    return Valence.NEGATIVE


@pytest.fixture
def valence_neutral():
    """Neutral valence enum."""
    from maxim.decisions.causal_link import Valence

    return Valence.NEUTRAL


# ─────────────────────────────────────────────────────────────────────────────
# Mock Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_planner():
    """Mock planner that returns configurable plans."""
    planner = Mock()
    planner.propose_plans = Mock(return_value=[])
    return planner


@pytest.fixture
def mock_policy():
    """Mock policy that accepts all and scores uniformly."""
    policy = Mock()
    policy.allow = Mock(return_value=True)
    policy.score = Mock(return_value=1.0)
    return policy


# ─────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────────────────────


def create_memory_batch(hippocampus, count: int, **overrides) -> list[str]:
    """Create multiple memories with default values.

    Args:
        hippocampus: Hippocampus instance
        count: Number of memories to create
        **overrides: Override any memory component

    Returns:
        List of memory IDs
    """
    from maxim.memory.types import Action, Context, Decision, Outcome, Perception

    ids = []
    for i in range(count):
        perception = overrides.get(
            "perception",
            Perception(
                observations={"i": i},
                detected_objects=[f"obj_{i}"],
                detected_people=[],
                salience=0.5,
                novelty=0.5,
            ),
        )
        context = overrides.get(
            "context",
            Context(active_goal=f"goal_{i}", active_mode="exploration"),
        )
        decision = overrides.get(
            "decision",
            Decision(intent={"goal": f"goal_{i}"}, reasoning="test", confidence=0.8),
        )
        action = overrides.get(
            "action",
            Action(tool_name=f"tool_{i}", tool_params={}),
        )
        outcome = overrides.get(
            "outcome",
            Outcome(success=True, result={"i": i}),
        )

        memory_id = hippocampus.capture(
            perception=perception,
            context=context,
            decision=decision,
            action=action,
            outcome=outcome,
            encoding=EncodingSignals.unmeasured("api"),
        )
        ids.append(memory_id)

    return ids


# ─────────────────────────────────────────────────────────────────────────────
# Planning Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_bus():
    """Fresh AgentBus instance for plan tests."""
    from maxim.agents.bus import AgentBus

    return AgentBus()


@pytest.fixture
def long_horizon_config():
    """Default LongHorizonConfig for tests."""
    from maxim.planning.plan_document import LongHorizonConfig

    return LongHorizonConfig()


def make_phase(
    plan_id: str = "plan-1",
    index: int = 0,
    description: str = "Test phase",
    status: str = "PENDING",
    sub_goals: list | None = None,
    expected_inputs: dict | None = None,
    expected_outputs: dict | None = None,
    phase_id: str | None = None,
) -> Any:
    """Factory for creating test Phase instances."""
    from maxim.planning.plan_document import Phase, PhaseStatus

    return Phase(
        id=phase_id or f"phase-{plan_id}-{index}",
        description=description,
        status=PhaseStatus[status],
        plan_id=plan_id,
        index=index,
        sub_goals=sub_goals or [],
        expected_inputs=expected_inputs or {},
        expected_outputs=expected_outputs or {},
    )


def make_plan_document(
    num_phases: int = 3,
    objective: str = "Test objective",
    status: str = "ACTIVE",
    plan_id: str = "plan-1",
    with_sub_goals: bool = False,
) -> Any:
    """Factory for creating test PlanDocument instances.

    Creates phases with proper linking. If with_sub_goals is True,
    each phase gets 2 sub-goals with the second depending on the first.
    """
    from maxim.agents.bus import FailureStrategy, SubGoal, SubGoalStatus
    from maxim.planning.plan_document import Phase, PhaseStatus, PlanDocument, PlanStatus

    phases = []
    for i in range(num_phases):
        phase_status = PhaseStatus.ACTIVE if i == 0 else PhaseStatus.PENDING
        sgs = []
        if with_sub_goals:
            sg1 = SubGoal(
                id=f"sg-{plan_id}-{i}-0",
                description=f"Sub-goal {i}.0",
                tool_name=f"tool_{i}_0",
                tool_params={"phase": i, "step": 0},
                status=SubGoalStatus.PENDING,
                on_failure=FailureStrategy.REPLAN,
            )
            sg2 = SubGoal(
                id=f"sg-{plan_id}-{i}-1",
                description=f"Sub-goal {i}.1",
                tool_name=f"tool_{i}_1",
                tool_params={"phase": i, "step": 1},
                status=SubGoalStatus.PENDING,
                depends_on=[sg1.id],
                on_failure=FailureStrategy.RETRY,
            )
            sgs = [sg1, sg2]

        phase = Phase(
            id=f"phase-{plan_id}-{i}",
            description=f"Phase {i}: step {i}",
            status=phase_status,
            plan_id=plan_id,
            index=i,
            sub_goals=sgs,
            expected_outputs={f"output_{i}": f"result from phase {i}"},
        )
        if i == 0:
            phase.started_at = time.time()
        phases.append(phase)

    now = time.time()
    return PlanDocument(
        id=plan_id,
        objective=objective,
        created_at=now,
        updated_at=now,
        status=PlanStatus[status],
        phases=phases,
        current_phase_index=0,
    )


def make_plan_manager(
    tmp_path: Path,
    bus: Any = None,
    config: Any = None,
    services: Any = None,
) -> Any:
    """Factory for creating test PlanManager instances."""
    from maxim.agents.bus import AgentBus
    from maxim.planning.plan_document import LongHorizonConfig
    from maxim.planning.plan_manager import PlanManager, PlanServices

    plans_dir = str(tmp_path / "plans")
    return PlanManager(
        plans_dir=plans_dir,
        bus=bus or AgentBus(),
        config=config or LongHorizonConfig(),
        services=services or PlanServices(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Mock LLM Fixture
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_llm(monkeypatch):
    """Mock LLM router that returns canned responses.

    Patches build_primary_router() to return a fake router so tests
    don't need a real LLM backend.

    Usage::

        def test_something(mock_llm):
            router, manager = mock_llm
            result = router.generate("hello")
            assert result == '{"response": "mock"}'
    """

    class FakeRouter:
        def generate(self, prompt, **kw):
            return '{"response": "mock"}'

        def generate_json(self, prompt, **kw):
            return {"response": "mock"}

        def stop(self):
            pass

    class FakeLaneManager:
        def stop(self):
            pass

    router = FakeRouter()
    manager = FakeLaneManager()

    monkeypatch.setattr(
        "maxim.runtime.lane_backends.build_primary_router",
        lambda **kw: (router, manager),
    )
    return router, manager


# ─── HTTP response factory (Plan 1 R1 loose ends) ────────────────────────
#
# Tests can be migrated to this helper incrementally — Plan 2 R2b will use
# it for BackendError test fixtures. Existing hand-rolled Response stubs
# in tests/unit/test_http_client.py and elsewhere stay as-is until then.


def make_http_response(
    *,
    status: int = 200,
    headers: Mapping[str, str] | None = None,
    body: Any = None,
    elapsed_ms: float = 1.0,
    endpoint: str | None = None,
    request_id: str = "test-req-id",
):
    """Factory for ``maxim.utils.http.Response`` test stubs.

    Use this instead of hand-rolling ``Response(...)`` in every test. Saves
    duplication and keeps the stub shape consistent as the Response
    dataclass evolves.

    ``body`` accepts:
      - ``None`` → empty bytes
      - ``bytes`` → passed through verbatim
      - ``str`` → encoded as UTF-8
      - any other JSON-serializable object → ``json.dumps`` then UTF-8 encoded

    Usage as a fixture::

        def test_something(http_response_factory):
            resp = http_response_factory(status=429, body={"error": "rate limited"})

    Direct import also works::

        from tests.conftest import make_http_response
        resp = make_http_response(status=200)
    """
    import json as _json

    from maxim.utils import http as _http

    if body is None:
        content = b""
    elif isinstance(body, bytes):
        content = body
    elif isinstance(body, str):
        content = body.encode("utf-8")
    else:
        content = _json.dumps(body).encode("utf-8")

    return _http.Response(
        status=status,
        headers=dict(headers or {}),
        content=content,
        elapsed_ms=elapsed_ms,
        endpoint=endpoint or _http._EXTERNAL_ENDPOINT,
        request_id=request_id,
    )


@pytest.fixture
def http_response_factory():
    """Pytest fixture wrapper around :func:`make_http_response`."""
    return make_http_response


@pytest.fixture(autouse=True)
def _reset_swallowed_exception_dedup():
    """Reset log_swallowed_exception's per-process site dedup between tests.

    The Stage-1 zero-arg form (measurement_path_fail_loud.md) escalates a
    site's FIRST fire to WARNING and demotes later fires to DEBUG via a
    process-global seen-set. Without this reset, any test that trips an
    instrumented production site consumes that site's one WARNING for the
    whole pytest process, making later first-fire assertions order-dependent
    (PR #487 review finding #10).
    """
    from maxim.utils.logging import _reset_swallow_seen_for_test

    _reset_swallow_seen_for_test()
    yield
    _reset_swallow_seen_for_test()


@pytest.fixture(autouse=True)
def _isolate_maxim_place_code_env():
    """Scrub MAXIM_PLACE_CODE_EXTEROCEPTION between tests.

    Opt-in env var on a hot substrate-encoding path — per the CLAUDE.md rule,
    any such branch ships with an autouse scrub in the same commit, or one
    test's arm leaks into every later test that builds the runtime.
    """
    import os as _os

    saved = _os.environ.pop("MAXIM_PLACE_CODE_EXTEROCEPTION", None)
    yield
    if saved is not None:
        _os.environ["MAXIM_PLACE_CODE_EXTEROCEPTION"] = saved
    else:
        _os.environ.pop("MAXIM_PLACE_CODE_EXTEROCEPTION", None)


@pytest.fixture(autouse=True)
def _reset_world_set_ownership_warn_dedup():
    """Clear world_set_axis's per-sensor refusal-warning dedup between tests.

    The set is module-level (matching the _warned_envs / _warned_fallbacks
    precedent), so a refusal triggered by any test would otherwise mask the
    WARNING assertion in every later test (#508 review fold).
    """
    from maxim.embodiment.audio_localization import _OWNERSHIP_REFUSAL_WARNED

    _OWNERSHIP_REFUSAL_WARNED.clear()
    yield
    _OWNERSHIP_REFUSAL_WARNED.clear()


@pytest.fixture(autouse=True)
def _reset_shadowed_key_warn_dedup():
    """Clear evaluate_failures' warn-once set for dotted vital_metrics keys a sub-sensor overrides (#1124)."""
    from maxim.embodiment.body import _reset_shadowed_key_warnings

    _reset_shadowed_key_warnings()
    yield
    _reset_shadowed_key_warnings()


@pytest.fixture(autouse=True)
def _isolate_cradle_mother_stimulus_order_env():
    """Scrub MAXIM_CRADLE_MOTHER_STIMULUS_ORDER between tests (CLAUDE.md
    env-var rule): a leaked 'shuffled' would silently flip any test that
    exercises the generative runner's mother tick onto the v3 apparatus."""
    import os as _os

    saved = _os.environ.pop("MAXIM_CRADLE_MOTHER_STIMULUS_ORDER", None)
    yield
    if saved is not None:
        _os.environ["MAXIM_CRADLE_MOTHER_STIMULUS_ORDER"] = saved
    else:
        _os.environ.pop("MAXIM_CRADLE_MOTHER_STIMULUS_ORDER", None)


@pytest.fixture(autouse=True)
def _isolate_cradle_mother_credit_env():
    """Scrub MAXIM_CRADLE_MOTHER_CREDIT between tests (CLAUDE.md env-var rule):
    a leaked 'constant' would silently put any generative-runner mother-tick
    test back on the pre-Exp-52 by-fiat credit."""
    import os as _os

    saved = _os.environ.pop("MAXIM_CRADLE_MOTHER_CREDIT", None)
    yield
    if saved is not None:
        _os.environ["MAXIM_CRADLE_MOTHER_CREDIT"] = saved
    else:
        _os.environ.pop("MAXIM_CRADLE_MOTHER_CREDIT", None)


@pytest.fixture(autouse=True)
def _isolate_maxim_inference_lock_timeout_env():
    """Scrub MAXIM_INFERENCE_LOCK_TIMEOUT_S between tests (CLAUDE.md env-var
    rule): a leaked override would silently change every router call's
    lock-wait ceiling (D12 bounded-acquire fix)."""
    import os as _os

    saved = _os.environ.pop("MAXIM_INFERENCE_LOCK_TIMEOUT_S", None)
    yield
    if saved is not None:
        _os.environ["MAXIM_INFERENCE_LOCK_TIMEOUT_S"] = saved
    else:
        _os.environ.pop("MAXIM_INFERENCE_LOCK_TIMEOUT_S", None)


@pytest.fixture(autouse=True)
def _isolate_registered_tools():
    """Drop process-wide custom-tool registrations between tests (D18).

    ``register_tool`` became PERSISTENT — the pending list is no longer
    cleared on injection — so without this scrub a tool registered by one test
    would be injected into every ToolRegistry built by every later test. Same
    hazard shape as the env-var scrubs above: a leaked global that silently
    changes behaviour far from where it was set.
    """
    yield
    try:
        from maxim.api import _registered_tools, _registered_tools_lock

        with _registered_tools_lock:
            _registered_tools.clear()
    except ImportError:  # pragma: no cover - api unimportable is its own failure
        pass


@pytest.fixture(autouse=True)
def _isolate_maxim_tool_gate_env():
    """Scrub the opt-in tool gates ``MAXIM_ALLOW_GIT_DIFF``, ``MAXIM_ALLOW_GIT_COMMIT``
    (#949) and ``MAXIM_ALLOW_RUN_TESTS`` across every test.

    ``GitDiffTool`` / ``RunTestsTool`` read these at ``execute()`` time
    (same mechanism as ``MAXIM_ALLOW_BASH`` in ``tools/filesystem.py``).
    A test that arms one would otherwise leak the arm into every later
    test that dispatches the tool, running a real ``git`` / test-runner
    subprocess. Same pattern as ``_isolate_maxim_auto_download_env``.
    """
    names = ("MAXIM_ALLOW_GIT_DIFF", "MAXIM_ALLOW_GIT_COMMIT", "MAXIM_ALLOW_RUN_TESTS")
    saved = {name: os.environ.pop(name, None) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _isolate_maxim_tools_allow_deny_env():
    """Scrub ``MAXIM_TOOLS_ALLOW`` / ``MAXIM_TOOLS_DENY`` across every test.

    The console's hard tool allowlist (``config_loader.ToolsConfigSection``),
    read at ``MaximHandle`` construction and armed on the Executor via
    ``AgentConfig.permissions``. Both are also in ``_ABSORBED_ENV_VARS``
    (so ``_isolate_config_json_env`` scrubs them too); this explicit scrub
    is the CLAUDE.md "opt-in env vars need autouse scrubs" pairing for the
    new branch — a leaked allow-list would silently refuse tools in every
    later executor-building test.
    """
    saved = {name: os.environ.pop(name, None) for name in ("MAXIM_TOOLS_ALLOW", "MAXIM_TOOLS_DENY")}
    try:
        yield
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _isolate_maxim_console_sandbox_env():
    """Scrub the console sandbox-mode switch and its knobs across every test.

    ``MAXIM_CONSOLE_SANDBOX`` / ``MAXIM_CONSOLE_ALLOWED_ORIGINS`` /
    ``MAXIM_CONSOLE_MAX_INPUT_CHARS`` are read ONCE by
    ``console/server.py::build_app``; ``MAXIM_CONSOLE_AGENT_ID`` is resolved
    lazily by ``_get_handle``. A leaked switch would 403 the probe/setup/
    diagnose tests and refuse every ``/ws`` upgrade in later console tests —
    the CLAUDE.md "opt-in env vars need autouse scrubs" pairing.
    ``MAXIM_CONSOLE_STOP_BUDGET_S`` (#1438 PR 1b) sets every later lifespan's stop budget.
    """
    names = (
        "MAXIM_CONSOLE_SANDBOX",
        "MAXIM_CONSOLE_ALLOWED_ORIGINS",
        "MAXIM_CONSOLE_MAX_INPUT_CHARS",
        "MAXIM_CONSOLE_AGENT_ID",
        "MAXIM_CONSOLE_STOP_BUDGET_S",
    )
    saved = {name: os.environ.pop(name, None) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _isolate_maxim_voice_rate_cap_env():
    """Scrub the voice-turn gate's rate cap across every test (#1729).

    ``MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE`` (env form of ``voice.max_actions_per_minute``) is resolved by every
    production ``AutonomyController`` builder (``config_loader.resolve_voice_max_actions_per_minute``); a leaked
    value would change how many voice-origin actions every later test's controller dispatches before refusing.
    """
    saved = os.environ.pop("MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE", None)
        if saved is not None:
            os.environ["MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE"] = saved


@pytest.fixture(autouse=True)
def _reset_robot_registry_singleton():
    """Drop the process-wide ``RobotRegistry`` singleton after every test.

    A test that connected a robot left it in the singleton, so a later test asking the registry to connect the same
    id took the "already connected" reuse branch instead of its own path (2026-11-27:
    ``test_robots_yaml_connect_config`` left ``r1``/``r2`` behind, and ``test_motion_path_1499``'s
    ``automatic_body_yaw`` refusal and broadcast tests then failed in that order). Only reset when the module was
    imported, so tests that never touch hardware pay nothing.
    """
    yield
    registry = sys.modules.get("maxim.hardware.registry")
    if registry is not None:
        registry.RobotRegistry.reset_instance()


@pytest.fixture(autouse=True)
def _release_leftover_run_evidence_records():
    """Release the run-evidence records a test left live (#1944 PR B2).

    ``capture_start_provenance`` opens a process-wide record that the run's last save or its abort path releases. A
    test that calls it directly (the M1 stamp tests, the harness-identity tests, B0's floor tests) has no such path,
    and a record left live marks every later run in the process overlapped, so it can never seal (2026-12-14: the
    M1 tests left eleven, and the B2 composed seal test then failed in that order). Only records opened during the
    test are released. A leftover record with routers bound is NOT a direct capture: only the run's own
    ``_build_run_llms`` binds routers, so that is a leak in the shipped run path and fails the test, in every
    orchestrator test, not only the composed ones.
    """
    module = sys.modules.get("maxim.simulation.run_evidence")
    before = set(module._RECORDS) if module is not None else set()
    yield
    module = sys.modules.get("maxim.simulation.run_evidence")
    if module is None:
        return
    leaked_runs = []
    for token in set(module._RECORDS) - before:
        record = module._RECORDS.get(token)
        if record is not None and record._routers:
            leaked_runs.append(token)
        module.release(token)
    if leaked_runs:
        pytest.fail(f"a run left its run-evidence record live with its routers bound (tokens {leaked_runs})")


@pytest.fixture
def owned(request: pytest.FixtureRequest):
    """#1263: the test owns the background workers of what it builds, and stops them at its own teardown.

    ``owned(obj)`` returns ``obj`` and registers a finalizer that stops the workers ``obj``'s builder started: a
    ``MemoryHub`` or anything holding one as ``.memory_hub`` (a ``BioStack``, an agent instance, a Minecraft AUT's
    ``.bio``) runs the hub's ``shutdown()``, a bare ``ConceptExtractor`` its ``shutdown()``, and a ``MaximAgent`` also
    its ``stop_plan_threads()`` (its plan writers; the thread guard, tests/thread_guard.py, fails a test that leaks
    them); a ``SimulationBridge`` runs its ``finish()`` (a ``send`` leaves its "planning next probe" spinner running
    until the run ends, as the orchestrator's finally ends it; ``finish`` is the run's end, so it also exhausts the
    bridge's percept source, which no teardown reads). The hub is resolved
    NOW, so a test that later swaps ``.memory_hub`` for a spy still stops the real one. An object whose
    ``memory_hub`` is None has no workers; anything else is a ``TypeError``, never a silent no-op. No sweep by thread
    name: each test stops what it started. It stops workers only: a stack's full ``on_session_end()`` would also save
    the cerebellum at every test's teardown (the shipped stop has its own seam test), and a stack-built DefaultNetwork
    is closed by the test that asked for it.
    """
    from maxim.agents.maxim_agent import MaximAgent
    from maxim.integration.memory_hub import MemoryHub
    from maxim.memory.concept_extractor import ConceptExtractor
    from maxim.simulation.bridge import SimulationBridge

    def _own(obj):
        if isinstance(obj, (MemoryHub, ConceptExtractor)):
            request.addfinalizer(obj.shutdown)
            return obj
        if isinstance(obj, SimulationBridge):
            request.addfinalizer(obj.finish)
            return obj
        if isinstance(obj, MaximAgent):
            request.addfinalizer(obj.stop_plan_threads)  # its plan logger + dashboard writers
        elif not hasattr(obj, "memory_hub"):
            raise TypeError(f"owned(): {type(obj).__name__} holds no MemoryHub (pass the stack, agent or hub)")
        hub = getattr(obj, "memory_hub", None)
        if hub is not None:
            request.addfinalizer(hub.shutdown)
        return obj

    return _own
