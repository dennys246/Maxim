"""The extras lane's positive control (roadmap 1.3.x "Test/CI truthfulness"; public_oasis Phase 0 item 1).

``--require-extras=console,sign`` turns a skip for a missing REQUIRED extra into a failure, so the lane
that installs them cannot go quietly vacuous -- a lane that installs the extras and still skips the
tests looks exactly like one that ran them.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.conftest import core_import_names, extra_import_names, required_extra_skip, unmarked_extra_skip

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("reason", "required", "expected"),
    [
        ("requires the `console` extra (fastapi/uvicorn)", {"console", "sign"}, "console"),
        ("requires the `console` extra", {"console"}, "console"),
        ("signed bundles need the [sign] extra (cryptography)", {"console", "sign"}, "sign"),
        ("signed bundles need the [sign] extra (cryptography)", {"console"}, None),  # not required here
        ("requires pretrained model/dataset assets", {"console", "sign"}, None),  # a different skip
        # pytest's own importorskip message, for a call with no reason= (#940 item 4)
        ("could not import 'cryptography': No module named 'cryptography'", {"sign"}, "sign"),
        ("could not import 'cryptography.hazmat': No module named 'cryptography'", {"sign"}, "sign"),
        ("could not import 'fastapi': No module named 'fastapi'", {"console", "sign"}, "console"),
        ("could not import 'cryptography': No module named 'cryptography'", {"console"}, None),
        ("could not import 'cryptographyx': No module named 'cryptographyx'", {"sign"}, None),
    ],
)
def test_the_reasons_the_lane_reads(reason, required, expected):
    assert required_extra_skip(reason, required) == expected


def _extras_importable(tmp_path: Path) -> dict[str, str]:
    """An env where every console/sign module imports, whatever this box has installed.

    ``--require-extras`` refuses to start when an extra's modules do not import, so the skip-matcher tests
    below would otherwise test the box (exit 4 without the extras) instead of the matcher."""
    import os

    stubs = tmp_path / "extra_stubs"
    stubs.mkdir(exist_ok=True)
    for name in extra_import_names("console") + extra_import_names("sign"):
        (stubs / f"{name}.py").write_text("")
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(stubs), os.environ.get("PYTHONPATH", "")])}


def _run(tmp_path: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    test = tmp_path / "test_needs_sign.py"
    test.write_text(
        textwrap.dedent(
            """
            import pytest
            pytest.importorskip("maxim_no_such_module_xyz", reason="signed bundles need the [sign] extra (cryptography)")

            def test_signed():
                pass
            """
        )
    )
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "tests.conftest", "-p", "no:cacheprovider", str(test), *flags],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        env=_extras_importable(tmp_path),
    )


def test_a_required_extra_skip_fails_the_lane(tmp_path):
    required = _run(tmp_path, "--require-extras=console,sign")
    assert required.returncode != 0, required.stdout
    assert "the 'sign' extra is required on this lane" in required.stdout
    # the control: without the flag the same module is just skipped
    optional = _run(tmp_path)
    # a module-level skip collects nothing: pytest exits 5 ("no tests collected"), never 1 ("failed")
    assert optional.returncode in (0, 5), optional.stdout
    assert "1 skipped" in optional.stdout and "required on this lane" not in optional.stdout


def test_a_skipif_marker_for_a_required_extra_fails_the_lane_too(tmp_path):
    """The other skip path: ``skipif`` markers (test_hive_cli, test_oasis_store) skip at SETUP, not collection."""
    test = tmp_path / "test_marker_sign.py"
    test.write_text(
        textwrap.dedent(
            """
            import pytest

            @pytest.mark.skipif(True, reason="signed bundles need the [sign] extra (cryptography)")
            def test_signed():
                pass
            """
        )
    )
    args = [sys.executable, "-m", "pytest", "-q", "-p", "tests.conftest", "-p", "no:cacheprovider", str(test)]
    env = _extras_importable(tmp_path)
    required = subprocess.run(
        [*args, "--require-extras=sign"], cwd=REPO, capture_output=True, text=True, check=False, env=env
    )
    assert required.returncode == 1 and "the 'sign' extra is required on this lane" in required.stdout, required.stdout
    optional = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False, env=env)
    assert optional.returncode == 0 and "1 skipped" in optional.stdout, optional.stdout


def test_an_unmarked_skip_for_a_cell_only_extra_is_named():
    """#1980: a skip for the reachy SDK without ``extras_reachy`` runs nowhere, so it is named; marked, it is not."""
    importorskip = "could not import 'reachy_mini.io.protocol': No module named 'reachy_mini'"
    assert unmarked_extra_skip(importorskip, set()) == "reachy"
    assert unmarked_extra_skip("the reachy extra is absent (reachy_mini does not import)", {"skipif"}) == "reachy"
    assert unmarked_extra_skip(importorskip, {"extras_reachy"}) is None
    # an extra other lanes install, and an unrelated skip, are not this check's
    assert unmarked_extra_skip("could not import 'fastapi': No module named 'fastapi'", set()) is None
    assert unmarked_extra_skip("Linux only", set()) is None


def test_an_unmarked_reachy_skip_fails_in_any_lane(tmp_path):
    """The guard runs without ``--require-extras``: in ``unit-tests`` (no SDK) an unmarked SDK skip fails (#1980)."""
    test = tmp_path / "test_sdk_pin.py"
    body = """
        import pytest

        {mark}
        @pytest.mark.skipif(True, reason="the reachy extra is absent (reachy_mini does not import)")
        def test_pin():
            pass
        """
    args = [sys.executable, "-m", "pytest", "-q", "-p", "tests.conftest", "-p", "no:cacheprovider", str(test)]
    env = _extras_importable(tmp_path)
    test.write_text(textwrap.dedent(body.format(mark="")))
    unmarked = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False, env=env)
    assert unmarked.returncode == 1 and "has no extras_reachy marker" in unmarked.stdout, unmarked.stdout
    # Split, so marked_files (a substring scan) does not count this file as an extras_reachy test file.
    test.write_text(textwrap.dedent(body.format(mark="@pytest.mark." + "extras_reachy")))
    marked = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False, env=env)
    assert marked.returncode == 0 and "1 skipped" in marked.stdout, marked.stdout


def test_a_module_skipped_at_collection_for_a_cell_only_extra_fails(tmp_path):
    """No marker reaches a module that skips while importing, so a collection skip for the reachy SDK fails (#1980)."""
    test = tmp_path / "test_sdk_module.py"
    test.write_text(
        "import pytest\n\npytest.importorskip('reachy_mini_absent_probe', reason='the reachy extra is absent')\n"
    )
    args = [sys.executable, "-m", "pytest", "-q", "-p", "tests.conftest", "-p", "no:cacheprovider", str(test)]
    run = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False, env=_extras_importable(tmp_path))
    assert run.returncode != 0 and "skipped at collection for the 'reachy' extra" in run.stdout, run.stdout


def test_the_extras_import_names_come_from_pyproject():
    """Known answer: today's console/sign requirements. A distribution whose import name differs from its
    requirement name would need a mapping, and installed ones are checked against their real top-level modules."""
    from importlib.metadata import packages_distributions

    from tests.conftest import _DIST_IMPORT_NAMES

    assert extra_import_names("console") == ("fastapi", "uvicorn", "websockets", "pydantic", "opentelemetry")
    assert extra_import_names("sign") == ("cryptography", "rfc8785")
    assert extra_import_names("tts") == ("piper", "sounddevice")  # piper-tts, mapped; sounddevice (#1437)
    assert "yaml" in core_import_names() and "pyyaml" not in core_import_names()  # pyyaml, mapped (#1647)
    modules_of: dict[str, set[str]] = {}
    for module, dists in packages_distributions().items():
        for dist in dists:
            modules_of.setdefault(dist.lower().replace("-", "_"), set()).add(module)
    # A distribution mapped to a different import name here must map to the same extra on the canonical surface
    # (utils/optional_deps.py). Only the mapped names: a shared package (fastapi: comms and console) has one entry there.
    from maxim.utils.optional_deps import EXTRA_FOR_IMPORT

    # ``yaml`` is core (pyyaml), so it has no extra. ``opentelemetry`` is only a version exclusion on FastAPI's own
    # dependency (pyproject's console extra, 2026-12-04): Maxim never imports it, so it has no extra either.
    assert {imp: EXTRA_FOR_IMPORT.get(imp) for imp in _DIST_IMPORT_NAMES.values()} == {
        "opentelemetry": None,
        "piper": "tts",
        "yaml": None,
    }
    import_to_dist = {imp: dist for dist, imp in _DIST_IMPORT_NAMES.items()}
    for name in (
        extra_import_names("console") + extra_import_names("sign") + extra_import_names("tts") + core_import_names()
    ):
        dist = import_to_dist.get(name, name)
        if dist in modules_of:  # installed: the requirement's own distribution provides the derived module
            assert name in modules_of[dist], (name, modules_of[dist])


def test_a_reasonless_importorskip_of_a_required_extra_fails_the_lane(tmp_path):
    """The escape #940 item 4 named: ``pytest.importorskip("cryptography")`` with no reason= skipped with
    pytest's own message and slipped past ``--require-extras``. ``sys.modules[...] = None`` makes the import
    fail here whether or not the extra is installed."""
    test = tmp_path / "test_reasonless.py"
    test.write_text(
        textwrap.dedent(
            """
            import sys
            import pytest

            sys.modules["rfc8785"] = None

            def test_signed():
                pytest.importorskip("rfc8785")
            """
        )
    )
    args = [sys.executable, "-m", "pytest", "-q", "-p", "tests.conftest", "-p", "no:cacheprovider", str(test)]
    env = _extras_importable(tmp_path)
    required = subprocess.run(
        [*args, "--require-extras=sign"], cwd=REPO, capture_output=True, text=True, check=False, env=env
    )
    assert required.returncode == 1 and "the 'sign' extra is required on this lane" in required.stdout, required.stdout
    optional = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False, env=env)
    assert optional.returncode == 0 and "1 skipped" in optional.stdout, optional.stdout


def _configure_only(tmp_path: Path, *flags: str, block: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run pytest on a trivial test; ``block`` makes that module unimportable before conftest configures."""
    (tmp_path / "test_trivial.py").write_text("def test_ok():\n    pass\n")
    import os

    plugins: list[str] = []
    env = _extras_importable(tmp_path)  # every other extra module imports, so only ``block`` can be the miss
    if block is not None:
        (tmp_path / "block_extra_module.py").write_text(f"import sys\nsys.modules[{block!r}] = None\n")
        plugins = ["-p", "block_extra_module"]
        env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), env["PYTHONPATH"]])
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *plugins, "-p", "tests.conftest", "-p", "no:cacheprovider"]
        + [str(tmp_path / "test_trivial.py"), *flags],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_a_lane_whose_required_extra_does_not_import_refuses_to_start(tmp_path):
    """The positive half: whatever shape a test's skip takes, the lane cannot run without the extra."""
    refused = _configure_only(tmp_path, "--require-extras=sign", block="rfc8785")
    assert refused.returncode == 4, refused.stdout + refused.stderr  # pytest's UsageError exit
    assert "the 'sign' extra is required on this lane, but 'rfc8785' does not import" in refused.stderr
    # the control: the same blocked module without the flag is not the lane's business
    assert _configure_only(tmp_path, block="rfc8785").returncode == 0


def test_an_undeclared_extra_is_refused(tmp_path):
    refused = _configure_only(tmp_path, "--require-extras=sing")
    assert refused.returncode == 4 and "pyproject.toml declares no 'sing' extra" in refused.stderr, refused.stderr
