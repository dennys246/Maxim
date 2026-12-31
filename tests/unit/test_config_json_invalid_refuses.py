"""A config.json that parses but fails validation refuses every run, never running on the defaults (D1).

Before this change a run that read config through a fallback (``resolve_setting`` without a config, the lane
projection, several warn-and-skip readers) silently replaced such a file with the built-in defaults: a run started on
settings the operator never chose. Now the load types the failure at its source (``ConfigJsonInvalid``, or
``ConfigJsonTooNew`` for a newer major format; both in ``CONFIG_REFUSALS``), every reader sees it, and every command but
the repair ones (``maxim doctor``, ``maxim config``) refuses with exit 2 and the fix (owner decisions 2026-12-30).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from maxim.exceptions import CONFIG_REFUSALS, ConfigJsonInvalid, ConfigJsonTooNew, ConfigurationError
from maxim.runtime.config_loader import config_path, load_config, reset_config_cache, resolve_setting

# Parses as JSON, fails validation: a value of the wrong type.
_INVALID = {"_format_version": "1.2", "llm": {"n_ctx": "lots"}}


def _write(payload: object | str) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    reset_config_cache()
    return path


@pytest.fixture(autouse=True)
def _isolated_cli_process_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """``cli.main`` exports env vars at startup (``MAXIM_ROLE``) and writes under the data home: each test gets its
    own HOME and data home, and ``os.environ`` is put back exactly as it was."""
    from maxim.utils.paths import _reset_caches

    saved_env = dict(os.environ)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path / "data"))
    _reset_caches()
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        _reset_caches()


# ─── the load types every failure at its source ─────────────────────────────


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_INVALID, id="wrong type"),
        pytest.param({"_format_version": "1.2", "lanes": {"large": {"timeout_s": -5}}}, id="out of range"),
        pytest.param({"_format_version": "1.2", "llm": {"n_ctxx": 4096}}, id="unknown key in a section"),
        pytest.param({"_format_version": "1.2", "lmm": {}}, id="unknown top-level key"),
        pytest.param({"_format_version": "one"}, id="bad format string"),
        pytest.param([1, 2], id="root not an object"),
    ],
)
def test_a_config_json_that_fails_validation_raises_the_typed_refusal(payload: object) -> None:
    _write(payload)
    with pytest.raises(ConfigJsonInvalid) as info:
        load_config()
    assert isinstance(info.value, CONFIG_REFUSALS)
    assert "maxim config edit" in info.value.fix_hint


def test_a_newer_major_format_keeps_its_own_refusal_and_fix() -> None:
    _write({"_format_version": "9.0"})
    with pytest.raises(ConfigJsonTooNew) as info:
        load_config()
    assert not isinstance(info.value, ConfigJsonInvalid)  # its fix is an upgrade or a downgrade, not an edit
    assert "maxim config downgrade" in info.value.fix_hint
    assert isinstance(info.value, CONFIG_REFUSALS)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("{not json", id="bad JSON"),
        pytest.param("null", id="null root"),
        pytest.param('{"llm": {"n_ctx": ' + "9" * 5000 + "}}", id="integer past the digit limit"),
    ],
)
def test_a_config_json_that_cannot_be_parsed_is_a_typed_parse_error_never_the_defaults(text: str) -> None:
    """The read and parse step keeps its own error (``cli.main`` refuses it first, V20): never ``ConfigJsonInvalid``,
    whose fix (``config edit``) assumes a file that parses, and never a bare ``ValueError`` or the defaults."""
    _write(text)
    with pytest.raises(ConfigurationError) as info:
        load_config()
    assert not isinstance(info.value, ConfigJsonInvalid)
    assert "config.json" in str(info.value)


def test_resolve_setting_without_a_config_refuses_instead_of_using_the_defaults() -> None:
    _write(_INVALID)
    with pytest.raises(ConfigJsonInvalid):
        resolve_setting("llm.n_ctx")


def test_a_valid_config_json_passes_the_gate() -> None:
    from maxim.runtime.config_loader import require_loadable_config

    _write({"_format_version": "1.2", "llm": {"n_ctx": 4096}})
    assert require_loadable_config().llm.n_ctx == 4096


# ─── every command but the repair ones refuses, before it dispatches ────────


def _forbid_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every dispatch after the gate fail the test loudly, so nothing real (a server, a tunnel, a dial) starts
    if the gate is missing: the command would then exit 1 with a traceback instead of 2 with the fix."""
    from maxim import cli

    def _dispatched(*args: object, **kwargs: object) -> None:
        raise AssertionError("dispatched past an invalid config.json")

    monkeypatch.setattr(cli, "_dispatch_tool_cli", _dispatched)
    monkeypatch.setattr(cli, "_dispatch_hivemind_cli", _dispatched)
    monkeypatch.setattr(cli, "_parsed_launch", _dispatched)
    import maxim.doctor as doctor
    import maxim.peer as peer

    monkeypatch.setattr(peer, "run_peer_connect_subcommand", _dispatched)
    monkeypatch.setattr(doctor, "run_peer_subcommand", _dispatched)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--mode", "agentic", "--interactive", "false"], id="agentic"),
        pytest.param(["--sim", "interactive", "--interactive", "false"], id="sim interactive"),
        pytest.param(["--sim", "a narrow goal", "--interactive", "false"], id="goal sim"),
        pytest.param(["--server"], id="server"),
        pytest.param(["serve"], id="serve"),
        pytest.param(["roy", "run", "iteration.yaml"], id="roy run"),
        pytest.param(["tunnel", "status"], id="tunnel"),
        pytest.param(["peer", "show"], id="peer"),
        pytest.param(["peer", "test"], id="peer test"),
        pytest.param(["device", "list"], id="device"),
        pytest.param(["connect"], id="connect"),
        pytest.param(["model", "list"], id="model"),
        pytest.param(["hive", "status"], id="hive"),
        pytest.param([], id="bare menu"),
    ],
)
def test_every_command_but_the_repair_ones_refuses_with_exit_2_and_the_fix(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    from maxim import cli
    from maxim.utils import logging as maxim_logging

    _write(_INVALID)
    warned: list[dict[str, object]] = []
    monkeypatch.setattr(maxim_logging, "user_warn", lambda message, **kw: warned.append({"message": message, **kw}))
    _forbid_dispatch(monkeypatch)

    assert cli.main(argv) == 2
    assert [w["event"] for w in warned] == ["config_json_invalid"], warned
    assert "llm.n_ctx" in str(warned[0]["message"])
    assert "maxim config edit" in str(warned[0]["message"])


@pytest.mark.parametrize("argv", [["doctor", "--json"], ["config", "path"], ["--help"]])
def test_the_repair_commands_and_help_pass_the_gate(argv: list[str]) -> None:
    from maxim import cli

    _write(_INVALID)
    cli._require_loadable_config_json(argv)  # no raise


# ─── the repair commands work against the file ──────────────────────────────


@pytest.mark.parametrize(
    "argv",
    [["get"], ["get", "llm.n_ctx"], ["list"], ["list", "--json"], ["set", "llm.n_ctx", "4096"], ["unset", "llm.n_ctx"]],
)
def test_config_verbs_print_the_error_and_the_fix_without_a_traceback(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from maxim.runtime.config_cli import run_config_subcommand

    path = _write(_INVALID)
    before = path.read_text(encoding="utf-8")
    assert run_config_subcommand(argv) == 2
    err = capsys.readouterr().err
    assert "llm.n_ctx" in err
    assert "maxim config edit" in err
    assert "Traceback" not in err
    assert path.read_text(encoding="utf-8") == before  # a refused write leaves the file as it was


def test_config_edit_still_runs_and_names_itself_as_the_fix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from maxim.runtime.config_cli import run_config_subcommand

    _write(_INVALID)
    monkeypatch.setenv("EDITOR", "true")  # an editor that saves the file unchanged
    monkeypatch.delenv("VISUAL", raising=False)
    assert run_config_subcommand(["edit"]) == 2
    err = capsys.readouterr().err
    assert "maxim config edit" in err
    assert "maxim config set" not in err  # it refuses on this file, so the message must not recommend it


def test_config_edit_that_fixes_the_file_lets_runs_start_again(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime.config_cli import run_config_subcommand
    from maxim.runtime.config_loader import require_loadable_config

    path = _write(_INVALID)
    fixer = path.parent / "fix.sh"
    fixer.write_text(f"#!/bin/sh\nprintf '%s' '{json.dumps({'_format_version': '1.2'})}' > \"$1\"\n", encoding="utf-8")
    fixer.chmod(0o755)
    monkeypatch.setenv("EDITOR", str(fixer))
    monkeypatch.delenv("VISUAL", raising=False)
    assert run_config_subcommand(["edit"]) == 0
    reset_config_cache()
    require_loadable_config()  # no raise


def test_doctor_reports_the_file_as_a_failed_row() -> None:
    from maxim.doctor.checks import check_resolved_config

    _write(_INVALID)
    rows = check_resolved_config()
    failed = [r for r in rows if r.status == "fail"]
    assert any("llm.n_ctx" in f"{r.message} {r.fix or ''}" for r in failed), rows


# ─── library entries refuse too ─────────────────────────────────────────────


def test_a_router_build_refuses_before_any_process_service_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime import lane_backends

    def _started(*args: object, **kwargs: object) -> None:
        raise AssertionError("a process service started past an invalid config.json")

    monkeypatch.setattr(lane_backends, "_start_process_services", _started)
    _write(_INVALID)
    with pytest.raises(ConfigJsonInvalid):
        lane_backends._router_build_preflight(None)


def test_an_api_verb_refuses_at_its_first_step() -> None:
    from maxim import api

    _write(_INVALID)
    with pytest.raises(ConfigJsonInvalid):
        api._engage_offline()


def test_the_lane_projection_refuses_on_every_build_not_only_the_first() -> None:
    """A failed load must not leave the projection marked as applied: every later build in the same process refuses
    too."""
    from maxim.runtime.lane_backends import _apply_lane_config_to_env

    _write(_INVALID)
    for _ in range(2):
        with pytest.raises(ConfigJsonInvalid):
            _apply_lane_config_to_env(None)


def test_the_early_leader_boot_passes_a_config_refusal_through(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim import cli
    from maxim.runtime import leader_mode

    def _refuses() -> None:
        raise ConfigJsonInvalid("config.json: llm.n_ctx must be an integer")

    monkeypatch.setattr(leader_mode, "detect_role", _refuses)
    with pytest.raises(ConfigJsonInvalid):
        cli._early_leader_boot()
