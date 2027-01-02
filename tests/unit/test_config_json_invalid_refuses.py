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

from maxim.exceptions import (
    CONFIG_REFUSALS,
    ConfigJsonInvalid,
    ConfigJsonTooNew,
    ConfigJsonUnreadable,
    ConfigurationError,
)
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
    assert "Upgrade Maxim" in info.value.fix_hint
    assert "config downgrade" not in info.value.fix_hint  # it refuses a newer major: never the advice
    assert isinstance(info.value, CONFIG_REFUSALS)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("{not json", id="bad JSON"),
        pytest.param("null", id="null root"),
        pytest.param("[1, 2]", id="root not an object"),
        pytest.param('{"llm": {"n_ctx": ' + "9" * 5000 + "}}", id="integer past the digit limit"),
        pytest.param("[" * 200_000 + "]" * 200_000, id="nesting past the recursion limit"),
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


@pytest.mark.parametrize("warm", [False, True], ids=["cold-cache", "warm-cache"])
def test_resolve_setting_under_the_config_lock_raises_the_lock_refusal_never_a_default(warm: bool) -> None:
    """D1 on the config-write lock: resolve_setting has no fall-through, so a read under the lock raises
    ConfigLockHeld (a code defect), whether or not the config is already cached."""
    from maxim.exceptions import ConfigLockHeld
    from maxim.runtime.config_writer import _config_file_lock

    path = _write({"_format_version": "1.2", "llm": {"n_ctx": 4096}})
    if warm:
        assert resolve_setting("llm.n_ctx")[0] == 4096
    with _config_file_lock(path):
        with pytest.raises(ConfigLockHeld):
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


@pytest.mark.parametrize("argv", [["doctor", "--json"], ["config", "path"], ["--help"], ["-h"]])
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


@pytest.mark.parametrize("version", ["banana", 1])
@pytest.mark.parametrize("argv", [["set", "llm.n_ctx", "4096"], ["unset", "llm.n_ctx"], ["get"]])
def test_a_malformed_format_version_prints_the_fix_on_every_config_verb(
    version: object, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from maxim.runtime.config_cli import run_config_subcommand

    _write({"_format_version": version})
    with pytest.raises(ConfigJsonInvalid):
        load_config()
    assert run_config_subcommand(argv) == 2
    err = capsys.readouterr().err
    assert "_format_version" in err
    assert "maxim config edit" in err


def test_config_set_reads_the_invalid_file_under_the_lock_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D1 with the config-write lock: `maxim config set`'s own read, under the file lock, raises the typed refusal
    (never the defaults), so nothing is written: not config.json, not a key file, not a temp file."""
    from maxim.runtime import config_loader, config_writer
    from maxim.runtime.config_cli import run_config_subcommand

    path = _write(_INVALID)
    before = path.read_bytes()
    lock_name = path.name + ".lock"  # the writer's own lock file, there or not from an earlier write
    listing = sorted(p.name for p in path.parent.iterdir() if p.name != lock_name)
    locked_reads: list[tuple[bool, str]] = []
    real_read = config_writer._read_config_without_migration

    def read_noting_the_lock(target: Path) -> object:
        held = config_loader._config_lock_held(target)
        try:
            return real_read(target)
        except ConfigurationError as e:
            locked_reads.append((held, type(e).__name__))
            raise

    monkeypatch.setattr(config_writer, "_read_config_without_migration", read_noting_the_lock)
    assert run_config_subcommand(["set", "llm.n_ctx", "4096"]) == 2
    assert locked_reads == [(True, "ConfigJsonInvalid")]  # the refusal came from the read under the lock
    assert "maxim config edit" in capsys.readouterr().err
    assert path.read_bytes() == before
    # Nothing but the lock file may appear: no key file, no temp file, no migration marker.
    assert sorted(p.name for p in path.parent.iterdir() if p.name != lock_name) == listing


@pytest.mark.parametrize(
    "content",
    [b"{not json", b"[" * 100_000, b'{"llm": {"n_ctx": ' + b"9" * 5000 + b"}}", b'{"x": "\xff\xfe"}'],
    ids=["bad-json", "deep-nesting", "huge-integer", "not-utf8"],
)
@pytest.mark.parametrize("argv", [["set", "llm.n_ctx", "4096"], ["unset", "llm.n_ctx"]])
def test_a_config_write_on_a_file_that_cannot_be_parsed_prints_the_fix(
    content: bytes, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    from maxim.runtime.config_cli import run_config_subcommand

    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    assert run_config_subcommand(argv) == 2
    err = capsys.readouterr().err
    assert "Fix or remove the file" in err
    assert path.read_bytes() == content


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


def test_a_lane_timeout_of_zero_in_config_json_stops_a_run_naming_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real value an operator could save by hand: a zero lane timeout. Before, the run started on the default
    timeout and every other default; now it stops with exit 2 and names the setting and the fix."""
    from maxim import cli
    from maxim.utils import logging as maxim_logging

    _write({"_format_version": "1.2", "lanes": {"large": {"timeout_s": 0}}})
    warned: list[dict[str, object]] = []
    monkeypatch.setattr(maxim_logging, "user_warn", lambda message, **kw: warned.append({"message": message, **kw}))
    _forbid_dispatch(monkeypatch)

    assert cli.main(["--mode", "agentic", "--interactive", "false"]) == 2
    assert [w["event"] for w in warned] == ["config_json_invalid"], warned
    assert "lanes.large.timeout_s" in str(warned[0]["message"])
    assert "maxim config edit" in str(warned[0]["message"])


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["peer", "forget", "-h"], id="peer forget -h"),
        pytest.param(["peer", "update", "--version", "9.9.9", "http://127.0.0.1:1"], id="peer update --version"),
        pytest.param(["tunnel", "status", "-h"], id="tunnel status -h"),
        pytest.param(["serve", "--help"], id="serve --help"),
    ],
)
def test_a_subcommands_own_help_or_version_flag_refuses_like_the_command(argv: list[str]) -> None:
    """Only a top-level ``maxim -h``/``--help`` skips the gate: some subcommands parse by hand and would run (owner)."""
    from maxim import cli

    _write(_INVALID)
    with pytest.raises(ConfigJsonInvalid):
        cli._require_loadable_config_json(argv)


def test_nothing_on_disk_changes_before_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Role detection renames or deletes the legacy model file; a command that refuses does so before it runs."""
    from maxim import cli
    from maxim.utils import logging as maxim_logging
    from maxim.utils.paths import resolve_user_state

    path = _write({"_format_version": "1.2", "role": "leader", "llm": {"n_ctx": "lots"}})
    legacy = resolve_user_state("util/active_llm_model.txt")
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("some-model\n", encoding="utf-8")
    before = {p: p.read_bytes() for p in (path, legacy)}
    monkeypatch.setattr(maxim_logging, "user_warn", lambda message, **kw: None)
    _forbid_dispatch(monkeypatch)
    from maxim.runtime import role

    detected: list[object] = []
    real_detect = role.detect_and_apply_role
    monkeypatch.setattr(role, "detect_and_apply_role", lambda argv=None: detected.append(argv) or real_detect(argv))

    assert cli.main(["--list-models"]) == 2
    assert detected == []  # the gate runs before role detection, which acts on disk
    assert {p: p.read_bytes() for p in before} == before
    assert sorted(x.name for x in legacy.parent.iterdir()) == ["active_llm_model.txt"]


def test_role_detection_for_a_repair_command_migrates_nothing() -> None:
    from maxim.runtime.role import detect_and_apply_role
    from maxim.utils.paths import resolve_user_state

    _write({"_format_version": "1.2", "role": "leader", "llm": {"n_ctx": "lots"}})
    legacy = resolve_user_state("util/active_llm_model.txt")
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("some-model\n", encoding="utf-8")
    detect_and_apply_role(["doctor"])
    assert legacy.read_text(encoding="utf-8") == "some-model\n"
    assert sorted(x.name for x in legacy.parent.iterdir()) == ["active_llm_model.txt"]


def test_no_path_migrates_the_model_file_while_config_json_does_not_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doctor's model rows read the remembered model through ``llm_server``'s lazy first read, which migrates too:
    the rule lives in the migration itself, so that path renames nothing either (owner decision Q5)."""
    from maxim.runtime import llm_server
    from maxim.runtime.lane_backends import persisted_model_in_use
    from maxim.runtime.role import detect_and_apply_role
    from maxim.utils.paths import resolve_user_state

    _write({"_format_version": "1.2", "role": "leader", "llm": {"n_ctx": "lots"}})
    legacy = resolve_user_state("util/active_llm_model.txt")
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("some-model\n", encoding="utf-8")
    monkeypatch.setattr(llm_server, "_LAZY_MIGRATION_DONE", False)
    detect_and_apply_role(["doctor"])
    persisted_model_in_use()
    assert sorted(x.name for x in legacy.parent.iterdir()) == ["active_llm_model.txt"]


# ─── doctor reports, never refuses ──────────────────────────────────────────


def test_doctor_runs_every_check_and_reports_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.doctor import checks
    from maxim.doctor.platform_detect import detect_platform

    _write(_INVALID)
    sections = checks.run_all_checks(detect_platform(), allow_fetch=False)
    rows = [r for _name, results in sections for r in results]
    text = " ".join(f"{r.name} {r.message} {r.fix or ''}" for r in rows)
    assert "llm.n_ctx" in text
    assert any(r.name == "Cloud endpoints" and "config.json does not load" in r.message for r in rows), text


def test_diagnose_reports_the_file_instead_of_refusing(monkeypatch: pytest.MonkeyPatch) -> None:
    import maxim

    _write(_INVALID)
    report = maxim.diagnose()
    assert "llm.n_ctx" in str(report)


# ─── a long-running leader proxy ────────────────────────────────────────────


def test_proxy_admission_fails_closed_when_config_json_stops_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hand edit after start that leaves config.json invalid: the next proxied inference request is refused (503)
    with no cache reset, the window's own cache is untouched, doctor says the file does not load, and once the file
    is fixed requests are admitted again."""
    from maxim.doctor.checks import _check_proxy_context_admission
    from maxim.runtime import leader_proxy as lp
    from maxim.runtime.config_loader import get_config

    monkeypatch.delenv("MAXIM_PROXY_CONTEXT_ADMISSION", raising=False)
    good = {"_format_version": "1.2", "llm": {"n_ctx": 8192}}
    path = _write(good)
    get_config()  # the startup gate's load
    sent: list[tuple[int, object]] = []

    class _Handler:
        def _send_json(self, status: int, payload: object) -> None:
            sent.append((status, payload))

        _send_config_refusal = lp._ProxyHandler._send_config_refusal

    def request() -> bool:
        handler, target = _Handler(), lp._RequestTarget("/v1/completions", "")
        body = b'{"prompt": "x"}'
        return lp._ProxyHandler._refused_config(handler, target, "req-1", "127.0.0.1") or (
            lp._ProxyHandler._refused_oversize(handler, body, target, "req-1", "127.0.0.1", 0.0)
        )

    assert request() is False  # a valid file: admitted
    assert lp._proxy_context_window_state == (True, 8192)

    path.write_text(json.dumps(_INVALID), encoding="utf-8")  # the hand edit; nothing resets any cache
    for _ in range(2):
        assert request() is True
    assert [status for status, _ in sent] == [503, 503]
    assert lp._proxy_context_window_state == (True, 8192)  # the failure cached nothing
    reset_config_cache()  # `maxim doctor` is its own process: it has no cached config, it reads the file
    rows = _check_proxy_context_admission()
    assert rows and rows[0].status == "fail" and "config.json does not load" in rows[0].message

    path.write_text(json.dumps(good) + "\n", encoding="utf-8")  # fixed (a different size, so the check re-reads)
    assert request() is False


@pytest.mark.parametrize("body", [b'{"prompt": "x"}', b""], ids=["with-body", "bodyless"])
def test_a_proxied_inference_request_fails_closed_with_context_admission_off(
    body: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal is about the file, not the context window: the operator's admission opt-out does not skip it."""
    import io

    from maxim.runtime import leader_proxy as lp

    monkeypatch.setenv("MAXIM_PROXY_CONTEXT_ADMISSION", "0")
    _write(_INVALID)
    sent: list[int] = []

    class _Handler:
        _request_target = lp._RequestTarget("/v1/chat/completions", "")
        headers = {"Content-Length": str(len(body))}
        rfile = io.BytesIO(body)
        upstream_url = "http://127.0.0.1:9"

        def _send_json(self, status: int, payload: object) -> None:
            sent.append(status)

        _refused_config = lp._ProxyHandler._refused_config
        _send_config_refusal = lp._ProxyHandler._send_config_refusal
        _refused_oversize = lp._ProxyHandler._refused_oversize

    assert lp._ProxyHandler._prepare_forward(_Handler(), "req-1", "127.0.0.1", 0.0) is None
    assert sent == [503]


def test_the_proxy_check_sees_a_same_size_edit_whose_mtime_was_put_back() -> None:
    """mtime, size and inode can all match an earlier check (an in-place writer, a coarse-mtime filesystem): ctime
    still moves on any write, so the check validates again, and each refusal is its own object."""
    from maxim.exceptions import CONFIG_JSON_UNLOADABLE
    from maxim.runtime import leader_proxy as lp

    good = json.dumps({"_format_version": "1.2", "llm": {"n_ctx": 8192}})
    bad = json.dumps({"_format_version": "1.2", "llm": {"n_ctx": "8192"}})
    assert len(good) == len(bad) - 2
    good = good.replace("8192", "819200")  # the same size as the invalid edit
    assert len(good) == len(bad)
    path = _write(json.loads(good))
    path.write_text(good, encoding="utf-8")
    lp._require_config_json_loads()  # loads: recorded
    st = path.stat()
    with path.open("r+", encoding="utf-8") as f:  # in place: same inode, same size
        f.write(bad)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))  # the mtime put back
    raised = []
    for _ in range(2):
        with pytest.raises(CONFIG_JSON_UNLOADABLE) as info:
            lp._require_config_json_loads()
        raised.append(info.value)
    assert raised[0] is not raised[1]  # no object shared between requests
    recorded = lp._config_json_check[1]
    assert recorded is not None and recorded.__cause__ is None and recorded.__context__ is None  # no frames kept


def test_the_proxy_check_validates_every_time_while_the_file_cannot_be_statted() -> None:
    """An absent file is recorded as loading (the defaults); if its directory then cannot be read, that verdict is
    never reused: every request validates again and refuses."""
    from maxim.exceptions import CONFIG_JSON_UNLOADABLE
    from maxim.runtime import leader_proxy as lp

    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    lp._require_config_json_loads()  # absent: loads
    mode = path.parent.stat().st_mode
    os.chmod(path.parent, 0)
    try:
        if os.access(path.parent, os.R_OK):  # pragma: no cover - a superuser reads through the mode bits
            pytest.skip("permission bits are not enforced for this user")
        with pytest.raises(CONFIG_JSON_UNLOADABLE):
            lp._require_config_json_loads()
    finally:
        os.chmod(path.parent, mode)


def test_an_admin_request_gets_the_config_refusal_not_the_opt_in_advice(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime import leader_proxy as lp
    from maxim.runtime.llm_server import CONFIG_JSON_UNLOADABLE_TYPE

    monkeypatch.setenv("MAXIM_PROXY_ALLOW_REMOTE_UPDATE", "1")
    _write(_INVALID)
    sent: list[tuple[int, dict]] = []

    class _Auth:
        is_bearer = True

    class _Handler:
        auth = _Auth()
        client_address = ("127.0.0.1", 0)

        def _send_json(self, status: int, payload: dict) -> None:
            sent.append((status, payload))

        _send_config_refusal = lp._ProxyHandler._send_config_refusal

    assert lp._ProxyHandler._admin_refused(_Handler(), "update") is True
    assert [status for status, _ in sent] == [503]
    assert sent[0][1]["type"] == CONFIG_JSON_UNLOADABLE_TYPE
    assert "allow_remote_update" not in sent[0][1]["error"]


def test_remote_admin_is_refused_once_config_json_stops_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.runtime import leader_proxy as lp
    from maxim.runtime.config_loader import get_config

    monkeypatch.delenv("MAXIM_PROXY_ALLOW_REMOTE_UPDATE", raising=False)
    path = _write({"_format_version": "1.2", "proxy": {"allow_remote_update": True}})
    get_config()  # the startup gate's load: the cached config says yes
    assert lp._remote_update_allowed() is True
    path.write_text(json.dumps(_INVALID), encoding="utf-8")  # the hand edit; nothing resets any cache
    assert lp._remote_update_allowed() is False


@pytest.mark.parametrize("root", ["[]", "42", '"x"'])
def test_a_root_that_is_not_an_object_is_one_unreadable_file_at_every_entry(root: str) -> None:
    from maxim.runtime.config_loader import engage_offline_and_require_loadable_config

    _write(root)
    for step in (load_config, engage_offline_and_require_loadable_config):
        with pytest.raises(ConfigJsonUnreadable) as raised:  # V20 refuses it first: its fix is not `config edit`
            step()
        assert isinstance(raised.value, CONFIG_REFUSALS)
        assert "maxim config edit" not in (raised.value.fix_hint or "")


# ─── module entry points ────────────────────────────────────────────────────


def test_the_download_module_refuses_before_it_parses_its_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    import sys

    from maxim.models import download

    _write(_INVALID)
    saved = sys.argv
    sys.argv = ["maxim.models.download", "--status"]
    try:
        assert download.main() == 2
    finally:
        sys.argv = saved
    err = capsys.readouterr().err
    assert "llm.n_ctx" in err and "maxim config edit" in err


def test_the_robot_module_entry_runs_the_shared_startup_step() -> None:
    """``selfy``'s ``__main__`` dials a robot, so it is checked by reading it: its first step is the shared helper."""
    import inspect

    from maxim.embodied_runtime import selfy

    source = inspect.getsource(selfy)
    main_block = source[source.index('if __name__ == "__main__":') :]
    first_call = main_block.index("module_main_config_refusal()")  # prints the error and fix, returns 2
    assert first_call < main_block.index("sys.exit(refused)") < main_block.index("Maxim()")


def test_the_shared_module_main_step_prints_the_fix_and_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    from maxim.runtime.config_loader import module_main_config_refusal

    _write(_INVALID)
    assert module_main_config_refusal() == 2
    err = capsys.readouterr().err
    assert "llm.n_ctx" in err and "maxim config edit" in err and "Traceback" not in err
    _write({"_format_version": "1.2"})
    reset_config_cache()
    assert module_main_config_refusal() is None


# ─── readers that used to fall back on a file that does not load ─────────────


def test_a_failed_projection_is_not_recorded_as_applied() -> None:
    """The projection undoes its env writes before it loads; a load that raises must leave its record saying so
    (the generation stamp alone already re-projects next time, so this pins the record, not a second refusal)."""
    from maxim.runtime import lane_backends

    _write({"_format_version": "1.2"})
    lane_backends._apply_lane_config_to_env(None)
    assert lane_backends._lane_env_applied is True
    from maxim.runtime.config_loader import invalidate_config_cache

    _write(_INVALID)
    invalidate_config_cache()  # what a config.json write does: it moves the generation the projection is stamped with
    with pytest.raises(ConfigJsonInvalid):
        lane_backends._apply_lane_config_to_env(None)
    assert lane_backends._lane_env_applied is False


@pytest.mark.parametrize("reader", ["_warn_cloud_over_leader", "_config_placements_read"])
def test_the_router_builds_config_readers_refuse_instead_of_reading_nothing(reader: str) -> None:
    from maxim.runtime import lane_backends

    _write(_INVALID)
    with pytest.raises(ConfigJsonInvalid):
        if reader == "_warn_cloud_over_leader":
            lane_backends._warn_cloud_over_leader(None, profile=None)
        else:
            lane_backends._config_placements_read(None)


def test_the_cloud_budget_reader_keeps_the_files_own_refusal_not_a_bad_cap() -> None:
    from maxim.exceptions import CloudBudgetInvalid
    from maxim.models.language.config import LLMConfig, with_cloud_settings

    _write(_INVALID)
    own = LLMConfig(cloud_enabled=True, providers={"p": {"type": "anthropic", "redaction_policy": "strict"}})
    with pytest.raises(ConfigJsonInvalid) as raised:
        with_cloud_settings(own)
    assert not isinstance(raised.value, CloudBudgetInvalid)


def test_remote_update_is_refused_naming_the_file_not_the_setting(caplog: pytest.LogCaptureFixture) -> None:
    from maxim.runtime import leader_proxy

    _write(_INVALID)
    with caplog.at_level("WARNING", logger=leader_proxy.logger.name):
        assert leader_proxy._remote_update_allowed() is False
    assert "config.json does not load" in caplog.text
    assert "is malformed" not in caplog.text


def test_doctors_remote_admin_row_names_the_file_not_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.doctor import checks
    from maxim.runtime import role

    monkeypatch.setattr(role, "resolved_role", lambda *a, **k: ("leader", "test"))
    _write(_INVALID)
    row = checks.check_remote_admin()
    assert row.status == "fail"  # the whole file, as the other rows report it
    assert "config.json does not load" in row.message
    assert "is malformed" not in row.message


def test_the_roy_preflight_refuses_instead_of_probing_the_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.simulation import roy_runner

    for name in ("ANTHROPIC_API_KEY", "MAXIM_LLM_URL"):
        monkeypatch.delenv(name, raising=False)
    _write(_INVALID)
    with pytest.raises(ConfigJsonInvalid):
        roy_runner._preflight_llm()


# ─── a refusal that quotes config.json prints it escaped and bounded (#974) ──

# An unknown key the validation message quotes in full: a terminal control sequence, a bidi override and 5,000 chars.
_HOSTILE_KEY = "x\x1b[2J\u202e" + "A" * 5000
_HOSTILE = {"_format_version": "1.2", _HOSTILE_KEY: 1}


def _assert_escaped_and_bounded(text: str) -> None:
    assert "\x1b" not in text and "\u202e" not in text
    assert "\\x1b" in text  # escaped, not dropped
    assert "A" * 500 not in text  # bounded at the #974 refusal limit, not the 5,000-char key


def test_the_config_verbs_print_a_quoted_key_escaped_and_bounded(capsys: pytest.CaptureFixture[str]) -> None:
    from maxim.runtime.config_cli import run_config_subcommand

    _write(_HOSTILE)
    assert run_config_subcommand(["get"]) == 2
    err = capsys.readouterr().err
    _assert_escaped_and_bounded(err)
    assert "maxim config edit" in err


def test_the_module_main_step_prints_a_quoted_key_escaped_and_bounded(capsys: pytest.CaptureFixture[str]) -> None:
    from maxim.runtime.config_loader import module_main_config_refusal

    _write(_HOSTILE)
    assert module_main_config_refusal() == 2
    err = capsys.readouterr().err
    _assert_escaped_and_bounded(err)
    assert "maxim config edit" in err


def test_the_cli_gate_prints_a_quoted_key_escaped_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim import cli
    from maxim.utils import logging as maxim_logging

    _write(_HOSTILE)
    warned: list[str] = []
    monkeypatch.setattr(maxim_logging, "user_warn", lambda message, **kw: warned.append(message))
    _forbid_dispatch(monkeypatch)
    assert cli.main(["model", "list"]) == 2
    assert len(warned) == 1
    _assert_escaped_and_bounded(warned[0])
    assert "maxim config edit" in warned[0]


def test_the_refusal_display_escapes_raw_control_text_in_the_message_and_the_fix() -> None:
    """Every validation message today quotes file text through repr; the display escapes on its own, so a message
    that quotes a value as it is cannot reach a terminal raw either."""
    from maxim.runtime.config_loader import config_refusal_display

    refusal = ConfigurationError("bad \x1b[2J value")
    refusal.fix_hint = "fix \u202e it"  # type: ignore[attr-defined]
    message, fix = config_refusal_display(refusal)
    assert message == "bad \\x1b[2J value"
    assert fix == "fix \\u202e it"
    assert config_refusal_display(ConfigurationError("no fix"))[1] is None


def test_config_edit_prints_a_quoted_key_escaped_and_bounded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from maxim.runtime.config_cli import run_config_subcommand

    _write(_HOSTILE)
    monkeypatch.setenv("EDITOR", "true")  # an editor that saves the file unchanged
    monkeypatch.delenv("VISUAL", raising=False)
    assert run_config_subcommand(["edit"]) == 2
    _assert_escaped_and_bounded(capsys.readouterr().err)


def test_the_doctor_rows_show_a_quoted_key_escaped_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.doctor import checks
    from maxim.runtime import role

    _write(_HOSTILE)
    failed = [r for r in checks.check_resolved_config() if r.status == "fail" and r.name == "config.json"]
    assert len(failed) == 1
    _assert_escaped_and_bounded(failed[0].message)
    monkeypatch.setattr(role, "resolved_role", lambda *a, **k: ("leader", "test"))
    reset_config_cache()
    row = checks.check_remote_admin()
    assert row.status == "fail"
    _assert_escaped_and_bounded(row.message)


def _assert_logs_bounded(caplog: pytest.LogCaptureFixture, logger_name: str) -> None:
    records = [r for r in caplog.records if r.name == logger_name]
    assert records, caplog.records
    for record in records:
        text = record.getMessage() + " " + str(getattr(record, "__dict__", {}).get("data", ""))
        assert "\x1b" not in text
        assert "A" * 500 not in text  # bounded, not the 5,000-char key


def test_the_leader_logs_a_refused_request_bounded(caplog: pytest.LogCaptureFixture) -> None:
    """Logged once per refused proxied request: a huge key in config.json must not grow the log by its size each time."""
    import logging as stdlib_logging

    from maxim.runtime import leader_proxy as lp

    _write(_HOSTILE)
    lp._reset_proxy_context_window_cache_for_test()

    class _Handler:
        def _send_json(self, status: int, payload: object) -> None:
            pass

    with caplog.at_level(stdlib_logging.WARNING, logger=lp.logger.name):
        try:
            lp._require_config_json_loads()
        except ConfigJsonInvalid as exc:
            lp._ProxyHandler._send_config_refusal(_Handler(), "req-1", "127.0.0.1", exc)  # type: ignore[arg-type]
        else:
            raise AssertionError("the hostile file loaded")
        assert lp._remote_update_allowed() is False
    _assert_logs_bounded(caplog, lp.logger.name)
    assert len([r for r in caplog.records if r.name == lp.logger.name]) == 2


def test_role_detection_logs_a_file_that_does_not_load_bounded(caplog: pytest.LogCaptureFixture) -> None:
    import logging as stdlib_logging

    from maxim.runtime import role

    _write(_HOSTILE)
    with caplog.at_level(stdlib_logging.WARNING, logger=role.logger.name):
        assert role._config_json_role() is None
    _assert_logs_bounded(caplog, role.logger.name)


def test_a_malformed_remote_update_setting_is_logged_bounded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging as stdlib_logging

    from maxim.runtime import leader_proxy as lp

    _write({"_format_version": "1.2"})
    lp._reset_proxy_context_window_cache_for_test()
    monkeypatch.setenv("MAXIM_PROXY_ALLOW_REMOTE_UPDATE", _HOSTILE_KEY)  # the setting, not the file: malformed
    with caplog.at_level(stdlib_logging.WARNING, logger=lp.logger.name):
        assert lp._remote_update_allowed() is False
    assert any("is malformed" in r.getMessage() for r in caplog.records)
    _assert_logs_bounded(caplog, lp.logger.name)
