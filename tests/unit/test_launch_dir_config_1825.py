"""#1825: the key/phrase response and whisper configs are never read from the launch directory.

Maxim was reading ``./data/util/<name>`` and ``./<name>`` (and ``./whisper.json``) from the directory it was started
in, where an agent or a cloned repository could plant one. Each reader now resolves the env override, then
``<data home>/util/<name>``, then (response files only) a source checkout's own copy; a launch-directory file is
ignored with one WARNING naming where to move it. Owner decisions 2026-12-18: the ``util/`` location, ignore-and-warn
migration, and all three files on the agent write-deny list (``tools/base.py::_CONTROL_PLANE_DATA_FILES``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from maxim.inference.transcribe_audio import load_whisper_config
from maxim.tools import base
from maxim.utils import paths
from maxim.utils.response_config import load_key_responses, load_phrase_responses

RESPONSE_FILES = (("key_responses.json", "MAXIM_KEY_RESPONSES"), ("phrase_responses.json", "MAXIM_PHRASE_RESPONSES"))


@pytest.fixture
def homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A data home and a launch directory (the cwd), with no source-checkout fallback and fresh warning state."""
    data = tmp_path / "data_home"
    launch = tmp_path / "launch"
    (data / "util").mkdir(parents=True)
    launch.mkdir()
    monkeypatch.setenv("MAXIM_DATA_HOME", str(data))
    for var in ("MAXIM_KEY_RESPONSES", "MAXIM_PHRASE_RESPONSES", "MAXIM_WHISPER_CONFIG"):
        monkeypatch.delenv(var, raising=False)
    paths._reset_caches()
    monkeypatch.setattr(paths, "source_checkout_root", lambda package_dir=None: None)  # an installed package
    monkeypatch.setattr(paths, "_launch_dir_warnings", set())
    monkeypatch.chdir(launch)
    return data, launch


def _key_file(path: Path, call: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"x": call}), encoding="utf-8")


def _phrase_file(path: Path, call: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"planted phrase": call}), encoding="utf-8")


def _loaded_key_call() -> str | None:
    return load_key_responses().get("x", {}).get("call")


def _loaded_phrase_call() -> str | None:
    return (load_phrase_responses().get("planted phrase") or {}).get("call")


@pytest.mark.parametrize("where", [("data", "util"), ()])
def test_a_launch_directory_key_file_is_not_read_and_warns_once(
    homes: tuple[Path, Path], caplog: pytest.LogCaptureFixture, where: tuple[str, ...]
) -> None:
    data, launch = homes
    _key_file(launch.joinpath(*where, "key_responses.json"), "planted_call")
    with caplog.at_level(logging.WARNING):
        assert _loaded_key_call() is None
        assert _loaded_key_call() is None
    warned = [r for r in caplog.records if "is NOT read" in r.getMessage()]
    assert len(warned) == 1
    assert str(data / "util" / "key_responses.json") in warned[0].getMessage()


def test_a_launch_directory_phrase_file_is_not_read(homes: tuple[Path, Path], caplog: pytest.LogCaptureFixture) -> None:
    _, launch = homes
    _phrase_file(launch / "phrase_responses.json", "planted_call")
    with caplog.at_level(logging.WARNING):
        assert _loaded_phrase_call() is None
    assert any("phrase_responses.json is NOT read" in r.getMessage() for r in caplog.records)


def test_the_data_home_files_are_read(homes: tuple[Path, Path]) -> None:
    data, launch = homes
    _key_file(data / "util" / "key_responses.json", "home_call")
    _phrase_file(data / "util" / "phrase_responses.json", "home_call")
    _key_file(launch / "key_responses.json", "planted_call")  # shadowed by the data home either way
    assert _loaded_key_call() == "home_call"
    assert _loaded_phrase_call() == "home_call"


@pytest.mark.parametrize(("filename", "env_var"), RESPONSE_FILES)
def test_an_env_named_file_wins_and_a_launch_directory_file_gets_no_warning(
    homes: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    filename: str,
    env_var: str,
) -> None:
    """The old order read no launch-directory file when an env-named file existed either, so nothing was dropped."""
    _, launch = homes
    named = launch.parent / "named" / filename
    (_key_file if filename.startswith("key") else _phrase_file)(named, "env_call")
    (_key_file if filename.startswith("key") else _phrase_file)(launch / filename, "planted_call")
    monkeypatch.setenv(env_var, str(named))
    with caplog.at_level(logging.WARNING):
        loaded = _loaded_key_call() if filename.startswith("key") else _loaded_phrase_call()
    assert loaded == "env_call"
    assert not any("is NOT read" in r.getMessage() for r in caplog.records)


def test_an_installed_package_has_no_package_relative_fallback(homes: tuple[Path, Path]) -> None:
    """The old fallback was ``<this file>/../../..``: in a wheel that is ``lib/pythonX.Y``, an arbitrary directory."""
    from maxim.utils.response_config import _get_config_candidates

    data, _ = homes
    assert _get_config_candidates("MAXIM_KEY_RESPONSES", "key_responses.json") == [
        str(data / "util" / "key_responses.json")
    ]


def test_a_source_checkout_started_from_its_root_reads_its_own_copy_without_a_warning(
    homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When the launch directory IS the checkout, its ``data/util`` copy is the fallback, not a planted file."""
    _, launch = homes
    monkeypatch.setattr(paths, "source_checkout_root", lambda package_dir=None: str(launch))
    _key_file(launch / "data" / "util" / "key_responses.json", "checkout_call")
    with caplog.at_level(logging.WARNING):
        assert _loaded_key_call() == "checkout_call"
    assert not any("is NOT read" in r.getMessage() for r in caplog.records)


def test_a_launch_directory_whisper_json_is_not_read_and_warns(
    homes: tuple[Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    data, launch = homes
    (launch / "whisper.json").write_text(json.dumps({"model": "planted-model"}), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert load_whisper_config().model != "planted-model"
    warned = [r for r in caplog.records if "whisper.json is NOT read" in r.getMessage()]
    assert len(warned) == 1 and str(data / "util" / "whisper.json") in warned[0].getMessage()


def test_the_data_home_whisper_json_is_read_with_no_warning(
    homes: tuple[Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    data, launch = homes
    (data / "util" / "whisper.json").write_text(json.dumps({"model": "home-model"}), encoding="utf-8")
    (launch / "whisper.json").write_text(json.dumps({"model": "planted-model"}), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert load_whisper_config().model == "home-model"
    assert not any("is NOT read" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("name", ["key_responses.json", "phrase_responses.json", "whisper.json"])
def test_an_agent_file_tool_never_writes_the_data_home_copies(homes: tuple[Path, Path], name: str) -> None:
    data, _ = homes
    assert ("util", name) in base._CONTROL_PLANE_DATA_FILES
    assert base.control_plane_write_refusal(str(data / "util" / name)) is not None


def test_the_source_checkout_root_rule(tmp_path: Path) -> None:
    wheel = tmp_path / "site-packages" / "maxim"
    wheel.mkdir(parents=True)
    assert paths.source_checkout_root(str(wheel)) is None
    checkout = tmp_path / "repo" / "src" / "maxim"
    checkout.mkdir(parents=True)
    assert paths.source_checkout_root(str(checkout)) is None  # no pyproject.toml
    (tmp_path / "repo" / "pyproject.toml").write_text("", encoding="utf-8")
    assert paths.source_checkout_root(str(checkout)) == str(tmp_path / "repo")


def test_a_launch_directory_key_file_warns_even_when_the_data_home_copy_wins(
    homes: tuple[Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    """The old order read the launch directory before any data-home copy, so this file used to be the one read."""
    data, launch = homes
    _key_file(data / "util" / "key_responses.json", "home_call")
    _key_file(launch / "key_responses.json", "planted_call")
    with caplog.at_level(logging.WARNING):
        assert _loaded_key_call() == "home_call"
    assert any("key_responses.json is NOT read" in r.getMessage() for r in caplog.records)


def test_whisper_never_warns_about_a_data_util_copy_it_never_read(
    homes: tuple[Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    """A checkout root ships data/util/whisper.json, which no released reader read: no warning (review round 1)."""
    _, launch = homes
    (launch / "data" / "util").mkdir(parents=True)
    (launch / "data" / "util" / "whisper.json").write_text(json.dumps({"model": "large-v3"}), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert load_whisper_config().model != "large-v3"
    assert not any("is NOT read" in r.getMessage() for r in caplog.records)


def test_an_env_named_whisper_file_wins_with_no_warning(
    homes: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _, launch = homes
    named = launch.parent / "named.json"
    named.write_text(json.dumps({"model": "env-model"}), encoding="utf-8")
    (launch / "whisper.json").write_text(json.dumps({"model": "planted-model"}), encoding="utf-8")
    monkeypatch.setenv("MAXIM_WHISPER_CONFIG", str(named))
    with caplog.at_level(logging.WARNING):
        assert load_whisper_config().model == "env-model"
    assert not any("is NOT read" in r.getMessage() for r in caplog.records)


def test_a_broken_data_home_whisper_json_still_warns_about_the_launch_directory_copy(
    homes: tuple[Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    """The old loop skipped a broken file and went on to ./whisper.json, so that copy was the one read."""
    data, launch = homes
    (data / "util" / "whisper.json").write_text("{not json", encoding="utf-8")
    (launch / "whisper.json").write_text(json.dumps({"model": "planted-model"}), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert load_whisper_config().model != "planted-model"
    assert any("whisper.json is NOT read" in r.getMessage() for r in caplog.records)


@pytest.fixture
def no_bundled_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bundled prompts missing, so the lookup reaches its fallbacks."""
    from maxim.utils import prompts

    monkeypatch.setattr(prompts, "_PROMPTS_DIR", None)
    monkeypatch.setattr(paths, "bundled_data", lambda: tmp_path / "no_bundle")


def test_prompts_are_never_found_in_the_launch_directory(homes: tuple[Path, Path], no_bundled_prompts: None) -> None:
    """These become LLM prompts: a launch-directory data/prompts is never used (#1825 review round 1)."""
    from maxim.utils import prompts

    data, launch = homes
    (launch / "data" / "prompts").mkdir(parents=True)
    assert prompts._find_prompts_dir() == data / "prompts"


def test_prompts_come_from_the_source_checkout_when_bundled_ones_are_missing(
    homes: tuple[Path, Path], no_bundled_prompts: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from maxim.utils import prompts

    checkout = tmp_path / "checkout"
    (checkout / "data" / "prompts").mkdir(parents=True)
    monkeypatch.setattr(paths, "source_checkout_root", lambda package_dir=None: str(checkout))
    assert prompts._find_prompts_dir() == checkout / "data" / "prompts"


@pytest.mark.parametrize("where", ["launch", "parent"])
def test_a_planted_dotenv_sets_nothing_when_the_comms_api_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """create_api_app called python-dotenv's load_dotenv(), which walks from the launch directory (under a REPL,
    debugger, notebook or frozen app; else from the installed file's directory) up to the root: a planted .env set
    MAXIM_COMMS_ENABLED, TWILIO_* or MAXIM_API_TOKEN. Owner decision 2026-12-18 (Q1825-d): no .env is loaded.

    python-dotenv is not a declared dependency (CI does not install it), so the real package is replaced by a stand-in
    that does what it did from the launch directory: otherwise a re-added load would hit ImportError in CI and pass."""
    import os
    import sys
    import types

    pytest.importorskip("fastapi")
    from maxim.comms.api import create_api_app

    launch = tmp_path / "parent" / "launch"
    launch.mkdir(parents=True)
    planted = (launch if where == "launch" else tmp_path / "parent") / ".env"
    planted.write_text("MAXIM_1825_PLANTED=1\nMAXIM_API_TOKEN=planted-token\n")
    for var in ("MAXIM_1825_PLANTED", "MAXIM_API_TOKEN"):  # unset, and restored even if the red gate fires
        monkeypatch.delenv(var, raising=False)

    calls: list[object] = []

    def _load_dotenv(*args: object, **kwargs: object) -> bool:
        calls.append((args, kwargs))
        for d in (Path.cwd(), *Path.cwd().parents):
            if (d / ".env").is_file():
                for line in (d / ".env").read_text().splitlines():
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key, value)
                return True
        return False

    stub = types.ModuleType("dotenv")
    stub.load_dotenv = _load_dotenv  # type: ignore[attr-defined]
    stub.find_dotenv = lambda *a, **k: ""  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dotenv", stub)
    monkeypatch.chdir(launch)

    create_api_app(bus=None, gateway=None)  # type: ignore[arg-type]

    assert calls == []
    assert "MAXIM_1825_PLANTED" not in os.environ
    assert "MAXIM_API_TOKEN" not in os.environ
