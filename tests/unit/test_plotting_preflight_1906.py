"""#1906: the Matplotlib font preflight must not stop a run on a host without matplotlib.

Nothing in maxim plots; the default rtm segmenter needs only the ``vision`` extra. The robot exploration run on a
host with that extra and no matplotlib stopped at "Matplotlib font preflight failed (exit=1)" and named no cause.
"""

from __future__ import annotations

import importlib.util
import logging
import subprocess

import pytest

from maxim.utils import plotting


@pytest.fixture
def no_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    real_find_spec = importlib.util.find_spec

    def find_spec(name: str, *args: object, **kwargs: object):
        if name == "matplotlib" or name.startswith("matplotlib."):
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.delenv("MAXIM_SKIP_MPL_PREFLIGHT", raising=False)
    monkeypatch.delenv("MAXIM_SKIP_MPL_PRELOAD", raising=False)


def _no_child(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
    raise AssertionError("the preflight spawned a child for a matplotlib that is not installed")


def test_preflight_passes_without_matplotlib(
    no_matplotlib: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(plotting.subprocess, "run", _no_child)
    logger = logging.getLogger("maxim.test_1906")
    with caplog.at_level(logging.DEBUG, logger="maxim.test_1906"):
        assert plotting.preflight_matplotlib_fonts(logger=logger) is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_preload_passes_without_matplotlib(no_matplotlib: None, caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("maxim.test_1906")
    with caplog.at_level(logging.DEBUG, logger="maxim.test_1906"):
        assert plotting.preload_matplotlib_fonts(logger=logger) is True
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_real_preflight_failure_names_its_cause(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("MAXIM_SKIP_MPL_PREFLIGHT", raising=False)
    monkeypatch.setattr(plotting, "_matplotlib_installed", lambda: True)
    stderr = (
        "Traceback (most recent call last):\n"
        '  File "<string>", line 1, in <module>\n'
        "RuntimeError: Could not parse font cache /tmp/fontlist-v390.json\n"
    )
    monkeypatch.setattr(
        plotting.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(args=a, returncode=1, stdout="", stderr=stderr),
    )
    logger = logging.getLogger("maxim.test_1906")
    with caplog.at_level(logging.WARNING, logger="maxim.test_1906"):
        assert plotting.preflight_matplotlib_fonts(logger=logger) is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Could not parse font cache" in m and "exit=1" in m for m in warnings), warnings


def test_last_line_picks_the_exception_line() -> None:
    assert plotting._last_line("a\n\nValueError: boom\n\n") == "ValueError: boom"
    assert plotting._last_line("") == ""
    assert plotting._last_line(None) == ""
