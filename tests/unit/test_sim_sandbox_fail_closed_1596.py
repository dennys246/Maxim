"""A simulation whose sandbox cannot be built refuses to start (#1596).

Before the fix, ``orchestrator._setup_sim_sandbox`` caught every error from ``create_sandbox``, logged one WARNING and
returned ``(None, None, bus)``. ``start_simulation_mode`` then gave the AUT ``sandbox_dirs = None``, so an operator who
asked for ``--sandbox docker`` got a run whose file tools were rooted in the working directory instead. These pin:

- an explicit ``docker`` request with the daemon unreachable raises ``SandboxUnavailable`` (with its cause);
- a sandbox with no workspace folder raises too;
- a sandbox built before the refusal is cleaned up, whether its start failed inside ``create_sandbox`` (a launched
  container is stopped, its workspace removed) or after it returned, and a failing cleanup does not hide the refusal;
- ``auto`` still falls back to a tmpdir sandbox when no daemon answers (no refusal), and refuses when one answers
  but the container cannot start;
- the security refusals already re-raised there (``--sandbox docker`` offline) pass through unchanged;
- the REAL ``start_simulation_mode`` stops before it arms the AUT's tools.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import pytest

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@pytest.fixture
def docker_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """``create_sandbox`` sees no daemon (the seam ``test_orchestrator_sandbox.py::docker_probe`` patches)."""
    import maxim.simulation.container_runner as cr

    monkeypatch.setattr(cr, "check_docker_available", lambda refresh=False: False)


class _HalfBuilt:
    """A sandbox ``create_sandbox`` returned; ``workspace_root`` and ``_sandbox`` say how the rest of setup fails."""

    def __init__(self, root: str = "/some/root", *, inner_raises: bool = False, cleanup_raises: bool = False) -> None:
        self.workspace_root = root
        self.cleaned = 0
        self._inner_raises = inner_raises
        self._cleanup_raises = cleanup_raises
        self.pain_events: list[Any] = []

    @property
    def _sandbox(self) -> Any:
        if self._inner_raises:
            raise RuntimeError("the backend report failed")
        return self

    def cleanup(self) -> None:
        self.cleaned += 1
        if self._cleanup_raises:
            raise OSError("container already gone")


def _returning(box: _HalfBuilt) -> Any:
    def create_sandbox(**_k: Any) -> _HalfBuilt:
        return box

    return create_sandbox


def test_an_explicit_docker_request_with_no_daemon_refuses(docker_unreachable: None) -> None:
    from maxim.exceptions import SandboxUnavailable
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    with pytest.raises(SandboxUnavailable) as info:
        _setup_sim_sandbox(backend="docker", populate=False)
    assert isinstance(info.value.__cause__, RuntimeError)
    assert "docker" in str(info.value)
    assert info.value.fix_hint


def test_auto_still_falls_back_to_a_tmpdir_sandbox(docker_unreachable: None) -> None:
    from maxim.simulation.orchestrator import _setup_sim_sandbox
    from maxim.simulation.sandbox import TmpdirSandbox

    box, root, _bus = _setup_sim_sandbox(backend="auto", populate=False)
    try:
        assert isinstance(getattr(box, "_sandbox", box), TmpdirSandbox)
        assert root
    finally:
        box.cleanup()


def test_a_sandbox_with_no_workspace_folder_refuses_and_is_cleaned_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.exceptions import SandboxUnavailable
    from maxim.simulation import sandbox
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    box = _HalfBuilt(root="")
    monkeypatch.setattr(sandbox, "create_sandbox", _returning(box))
    with pytest.raises(SandboxUnavailable):
        _setup_sim_sandbox(backend="tmpdir", populate=False)
    assert box.cleaned == 1


def test_a_failure_after_the_sandbox_started_cleans_it_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CLEANUP_SANDBOX`` is armed only after the helper returns, so the helper releases a started sandbox itself."""
    from maxim.exceptions import SandboxUnavailable
    from maxim.simulation import sandbox
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    box = _HalfBuilt(inner_raises=True)
    monkeypatch.setattr(sandbox, "create_sandbox", _returning(box))
    with pytest.raises(SandboxUnavailable) as info:
        _setup_sim_sandbox(backend="docker", populate=False)
    assert box.cleaned == 1
    assert str(info.value.__cause__) == "the backend report failed"


def test_a_failing_cleanup_is_logged_and_does_not_hide_the_refusal(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from maxim.exceptions import SandboxUnavailable
    from maxim.simulation import sandbox
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    box = _HalfBuilt(inner_raises=True, cleanup_raises=True)
    monkeypatch.setattr(sandbox, "create_sandbox", _returning(box))
    with caplog.at_level(logging.WARNING), pytest.raises(SandboxUnavailable):
        _setup_sim_sandbox(backend="docker", populate=False)
    assert box.cleaned == 1
    assert any("Cleanup of the refused simulation sandbox failed" in r.getMessage() for r in caplog.records)


@pytest.fixture
def made_dirs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every workspace folder the sandbox module creates, so a test can check none outlives a failed start."""
    import tempfile

    from maxim.simulation import sandbox

    made: list[str] = []
    real = tempfile.mkdtemp

    def recording(*a: Any, **k: Any) -> str:
        path = real(*a, **k)
        made.append(path)
        return path

    monkeypatch.setattr(sandbox.tempfile, "mkdtemp", recording)
    return made


def test_a_tmpdir_sandbox_whose_populate_fails_is_removed(
    monkeypatch: pytest.MonkeyPatch, made_dirs: list[str]
) -> None:
    """The start fails inside ``create_sandbox``, so the caller never holds the sandbox: ``create_sandbox`` releases it."""
    import os

    from maxim.exceptions import SandboxUnavailable
    from maxim.simulation import sandbox
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    def boom(self: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(sandbox.PainTriggerLayer, "_populate_environment", boom)
    with pytest.raises(SandboxUnavailable):
        _setup_sim_sandbox(backend="tmpdir", populate=True)
    assert made_dirs and not any(os.path.exists(d) for d in made_dirs), "the failed sandbox's workspace leaked"


def test_a_container_that_fails_after_launch_is_stopped(monkeypatch: pytest.MonkeyPatch, made_dirs: list[str]) -> None:
    """``--sandbox auto`` with a daemon that answers: a container that launched and then failed is stopped and its host
    workspace removed. The failure is injected at the provisioning exec (the real runner's exec reports a failed
    command as a result, so what raises there in practice is the CLI going missing or an offline refusal). ``auto`` refuses here; it falls back to tmpdir only
    when no daemon answers."""
    import os

    import maxim.simulation.container_runner as cr
    from maxim.exceptions import SandboxUnavailable
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    calls: list[str] = []

    class _Runner:
        def ensure_image(self, image: str) -> None:
            calls.append("ensure_image")

        def launch(self, spec: Any) -> Any:
            calls.append("launch")
            return cr.ContainerHandle("cid", "name", spec)

        def exec(self, handle: Any, command: Any, **_k: Any) -> Any:
            calls.append("exec")
            raise RuntimeError("useradd failed")

        def stop(self, handle: Any) -> None:
            calls.append("stop")

    runner = _Runner()
    monkeypatch.setattr(cr, "check_docker_available", lambda refresh=False: True)
    monkeypatch.setattr(cr, "get_container_runner", lambda backend="local-docker": runner)
    with pytest.raises(SandboxUnavailable) as info:
        _setup_sim_sandbox(backend="auto", populate=False)
    assert "useradd failed" in str(info.value)
    assert calls[:2] == ["ensure_image", "launch"] and calls[-1] == "stop", calls
    assert made_dirs and not any(os.path.exists(d) for d in made_dirs), "the container's host workspace leaked"


def test_an_interrupt_after_the_sandbox_started_still_cleans_it_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.simulation import sandbox
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    class _Interrupting(_HalfBuilt):
        @property
        def _sandbox(self) -> Any:
            raise KeyboardInterrupt

    box = _Interrupting()
    monkeypatch.setattr(sandbox, "create_sandbox", _returning(box))
    with pytest.raises(KeyboardInterrupt):
        _setup_sim_sandbox(backend="tmpdir", populate=False)
    assert box.cleaned == 1


def test_an_offline_refusal_passes_through_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim import _offline
    from maxim.simulation import sandbox
    from maxim.simulation.orchestrator import _setup_sim_sandbox

    def refuse(**_k: Any) -> Any:
        raise _offline.OfflineRefusal("docker refused")

    monkeypatch.setattr(sandbox, "create_sandbox", refuse)
    with pytest.raises(_offline.OfflineRefusal):
        _setup_sim_sandbox(backend="docker", populate=False)


def test_the_refusal_is_a_security_refusal() -> None:
    """So ``warn_unless_refusal`` and the setup-abort path re-raise it instead of degrading."""
    from maxim.exceptions import EXPECTED_RUN_STOPS, SECURITY_REFUSALS, SandboxUnavailable
    from maxim.simulation import sim_abort
    from maxim.utils.logging import warn_unless_refusal

    assert SandboxUnavailable in SECURITY_REFUSALS
    assert SandboxUnavailable in EXPECTED_RUN_STOPS
    assert SandboxUnavailable in sim_abort.setup_refusals()
    with pytest.raises(SandboxUnavailable):
        warn_unless_refusal("x %s", SandboxUnavailable("no sandbox"))


@pytest.mark.timeout(300)
def test_the_real_sim_stops_before_it_arms_the_aut_tools(tmp_path: Path) -> None:
    """The shipped path: the REAL ``start_simulation_mode``, whose sandbox build raises what ``create_sandbox`` raises
    for ``--sandbox docker`` with no daemon, stops with the refusal and never reaches
    ``_arm_sandboxed_aut_subprocess_tools`` (the throwaway AUT's first step after the sandbox). The harness pins
    ``sandbox_backend="tmpdir"``, so the failure is injected at ``create_sandbox``."""
    from maxim.exceptions import SandboxUnavailable
    from maxim.simulation import sandbox
    from maxim.simulation import sim_aut_build as aut_build  # build_aut (S2) calls the helper from its new home
    from tests.unit._orch_harness import run_arm

    def no_daemon(**_k: Any) -> Any:
        raise RuntimeError("backend=docker requested but Docker daemon is not reachable")

    armed: list[bool] = []
    with pytest.raises(SandboxUnavailable) as info:
        run_arm(
            "narrator",
            tmp_path,
            extra_patches=(
                (sandbox, "create_sandbox", no_daemon),
                (aut_build, "_arm_sandboxed_aut_subprocess_tools", lambda *a, **k: armed.append(True)),
            ),
        )
    assert "not reachable" in str(info.value.__cause__)
    assert armed == [], "the AUT's tools were armed after its sandbox failed"


@pytest.mark.timeout(300)
def test_the_real_sim_arms_the_aut_tools_when_its_sandbox_starts(tmp_path: Path) -> None:
    """The positive control for the test above: with the sandbox up, the same run DOES reach the patched
    ``_arm_sandboxed_aut_subprocess_tools``, so ``armed == []`` there means "stopped first", not "patched the wrong
    module" or "the call is gone". The recorder calls through, so the run is unchanged."""
    from maxim.simulation import sim_aut_build as aut_build
    from tests.unit._orch_harness import run_arm

    real = aut_build._arm_sandboxed_aut_subprocess_tools
    armed: list[bool] = []

    def recording() -> None:
        armed.append(True)
        real()

    run_arm("narrator", tmp_path, extra_patches=((aut_build, "_arm_sandboxed_aut_subprocess_tools", recording),))
    assert armed == [True], "the throwaway AUT's tools were never armed: the patch target or the call has moved"


def _docker_answers(failure: str) -> Any:
    """A ``_run_docker`` stand-in: ``docker run`` fails as ``failure`` says; every other call (the ``rm -f``) succeeds."""
    import subprocess

    from maxim import _offline

    calls: list[list[str]] = []

    def run_docker(argv: Any, **_k: Any) -> Any:
        argv = list(argv)
        calls.append(argv)
        if argv[1] == "run":
            if failure == "timeout":  # what _run_docker returns for a timed-out CLI
                return subprocess.CompletedProcess(argv, 124, "", "timeout")
            if failure == "interrupt":
                raise KeyboardInterrupt
            raise _offline.OfflineRefusal("docker refused")
        return subprocess.CompletedProcess(argv, 0, "", "")

    run_docker.calls = calls  # type: ignore[attr-defined]
    return run_docker


@pytest.mark.parametrize(
    ("failure", "raised"), [("timeout", "ContainerRunnerError"), ("interrupt", "KeyboardInterrupt")]
)
def test_a_failed_docker_run_removes_the_container_by_name(failure: str, raised: str) -> None:
    """``docker run`` that times out or is interrupted may still have created the container, and no handle tracks it
    (nor the at-exit hook): ``launch`` removes it by the name it chose before the error propagates."""
    from unittest.mock import patch

    from maxim.simulation.container_runner import ContainerSpec, LocalDockerRunner

    runner = LocalDockerRunner()
    fake = _docker_answers(failure)
    with patch.object(runner, "_run_docker", fake), pytest.raises(BaseException) as info:
        runner.launch(ContainerSpec())
    assert type(info.value).__name__ == raised
    run_argv = fake.calls[0]
    name = run_argv[run_argv.index("--name") + 1]
    assert fake.calls[1:] == [["docker", "rm", "-f", name]], fake.calls


def test_an_offline_refused_docker_run_leaves_nothing_to_remove() -> None:
    """Refused before the spawn: no container exists, so ``launch`` issues no ``rm`` and the refusal passes through."""
    from unittest.mock import patch

    from maxim import _offline
    from maxim.simulation.container_runner import ContainerSpec, LocalDockerRunner

    runner = LocalDockerRunner()
    fake = _docker_answers("offline")
    with patch.object(runner, "_run_docker", fake), pytest.raises(_offline.OfflineRefusal):
        runner.launch(ContainerSpec())
    assert len(fake.calls) == 1
