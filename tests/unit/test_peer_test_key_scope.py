"""`maxim peer test <url>` and `maxim doctor --as peer <url> --retry` send a configured key only to its own URL.

The default key (no ``--key``) is the one configured FOR the typed URL -- the env pair
(MAXIM_LANE_LARGE_REMOTE_URL/_API_KEY), config.json's ``lanes.large`` (what ``maxim peer connect`` and the console's
mesh setup write), or peer.yml, resolved as the runtime resolves the large lane -- matched as
``doctor/checks.py::_configured_peer_key_for`` matches it (scheme/host case, a trailing slash and ``/v1`` name the
same leader; another scheme, host or port does not). An explicit ``--key`` wins, and ``maxim peer connect`` (whose URL is not configured yet) passes its key with it.
"""

from __future__ import annotations

import pytest

CONFIGURED = "http://leader.test:8100/v1"
OTHERS = ("http://leader.test:8101/v1", "http://other.test:8100/v1", "https://leader.test:8100/v1")
SAME = (
    "http://leader.test:8100/v1",
    "http://leader.test:8100/v1/",
    "HTTP://Leader.Test:8100",
    "http://leader.test:8100/",
)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MAXIM_LANE_LARGE_REMOTE_URL", raising=False)
    monkeypatch.delenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", raising=False)


@pytest.fixture
def env_configured(isolated, monkeypatch):
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", CONFIGURED)
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", "sk-env")
    return "sk-env"


@pytest.fixture
def yml_configured(isolated):
    from maxim.peer.config import PeerConfig, write_peer_config

    write_peer_config(PeerConfig(url=CONFIGURED, api_key="sk-yml"))
    return "sk-yml"


def _write_config_json(lanes: dict, key: str | None = None) -> None:
    """Write config.json as `maxim peer connect` and the console leave it (a 0600 key file, its PATH as the ref).

    Written by hand: config_writer's setup verbs are reserved for their allow-listed callers (CI single-writer grep).
    """
    import json
    import os

    from maxim.runtime.config_loader import config_path, invalidate_config_cache

    target = config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if key is not None:
        secret = target.parent / "mesh_leader_api_key"
        secret.write_text(key)
        os.chmod(secret, 0o600)
        lanes = {**lanes, "large": {**lanes.get("large", {}), "remote_api_key_ref": str(secret)}}
    target.write_text(json.dumps({"_format_version": "1.0", "role": "peer", "lanes": lanes}))
    invalidate_config_cache()


@pytest.fixture
def cfg_configured(isolated):
    """A console/`peer connect`-set-up peer: config.json's lanes.large (key as a 0600 file ref), no peer.yml."""
    from maxim.peer.config import read_peer_config

    _write_config_json({"large": {"remote_url": CONFIGURED}}, "sk-cfg")
    assert read_peer_config() is None
    return "sk-cfg"


SOURCES = ["env_configured", "cfg_configured", "yml_configured"]


@pytest.fixture
def sent(monkeypatch):
    """The key `maxim peer test` would send, captured at _peer_test (no network)."""
    from maxim.doctor import cli as doctor_cli

    seen: list[tuple[str, str | None]] = []
    monkeypatch.setattr(doctor_cli, "_peer_test", lambda url, *, key, model: seen.append((url, key)) or 0)
    return seen


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("url", OTHERS)
def test_peer_test_sends_no_configured_key_to_another_url(source, url, request, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    request.getfixturevalue(source)
    assert run_peer_subcommand(["test", url]) == 0
    assert sent == [(url, None)]


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("url", SAME)
def test_peer_test_sends_the_configured_key_to_its_own_url(source, url, request, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    key = request.getfixturevalue(source)
    run_peer_subcommand(["test", url])
    assert sent == [(url, key)]


def test_an_env_key_without_its_url_goes_nowhere(isolated, monkeypatch, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", "sk-env")
    run_peer_subcommand(["test", CONFIGURED])
    assert sent == [(CONFIGURED, None)]


def test_an_explicit_key_wins(env_configured, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    run_peer_subcommand(["test", OTHERS[1], "--key", "sk-flag"])
    run_peer_subcommand(["test", CONFIGURED, "--key", "sk-flag"])
    assert sent == [(OTHERS[1], "sk-flag"), (CONFIGURED, "sk-flag")]


def test_connect_passes_the_key_it_connects_with(isolated, monkeypatch) -> None:
    """`maxim peer connect`'s test run sends the key being paired, as an argument of its own, and leaves the
    environment alone. The key never shares an argument list with the URL."""
    import os

    from maxim.doctor import cli as doctor_cli
    from maxim.peer import cli as peer_cli

    seen = []
    monkeypatch.setattr(doctor_cli, "_peer_test", lambda url, *, key, model: seen.append((url, key)) or 0)
    monkeypatch.setattr(doctor_cli, "run_peer_subcommand", lambda argv: pytest.fail("the key went into an argv list"))
    assert peer_cli._run_peer_test("https://new-leader.test", "sk-new") == 0
    assert seen == [("https://new-leader.test", "sk-new")]
    assert "MAXIM_LANE_LARGE_REMOTE_API_KEY" not in os.environ


@pytest.mark.parametrize(
    "arg",
    [
        "--key=sk-typed",
        "--key sk-typed",
        "--key\u00a0sk-typed",
        "--key:sk-typed",
        "--keysk-typed",
        "--kye=sk-typed",
        "--sk-typed",
        "-ksk-typed",
        "sk-typed",
        "--cloud=sk-typed",
    ],
)
def test_connect_never_repeats_a_mistyped_key(isolated, capsys, arg) -> None:
    from maxim.peer import cli as peer_cli

    assert peer_cli._cmd_connect(["https://new-leader.test", arg]) == 2
    out = capsys.readouterr()
    assert "sk-typed" not in out.out + out.err
    assert out.err.strip()


@pytest.mark.parametrize("argv", [["--key=sk-typed"], ["--key", "sk-typed", "https://new-leader.test"], ["-ksk-typed"]])
def test_connect_refuses_an_option_in_place_of_the_url(isolated, monkeypatch, capsys, argv) -> None:
    from maxim.peer import cli as peer_cli

    monkeypatch.setattr(peer_cli.getpass, "getpass", lambda *a: pytest.fail("asked for a key without a URL"))
    assert peer_cli._cmd_connect(argv) == 2
    out = capsys.readouterr()
    assert "sk-typed" not in out.out + out.err
    assert "URL comes first" in out.err


@pytest.mark.parametrize(
    ("arg", "message"),
    [
        ("--key", "--key needs a value after a space"),
        ("--model=m", "--model needs a value after a space"),
        ("--skip-test=1", "--skip-test takes no value"),
        ("--bogus", "Unknown option"),
    ],
)
def test_connect_says_what_is_wrong_with_an_argument(isolated, capsys, arg, message) -> None:
    from maxim.peer import cli as peer_cli

    assert peer_cli._cmd_connect(["https://new-leader.test", arg]) == 2
    assert message in capsys.readouterr().err


def _retry_peer_auth(monkeypatch, peer_url: str) -> list:
    from maxim.doctor import checks
    from maxim.doctor import cli as doctor_cli

    seen = []
    ok = checks.CheckResult(name="Peer auth", status="ok", message="ok")
    monkeypatch.setattr(checks, "check_peer_auth", lambda url, key: seen.append((url, key)) or ok)
    monkeypatch.setattr("builtins.input", lambda *a: "")
    row = checks.CheckResult(name="Peer auth", status="fail", message="x", retry_id="peer-auth")
    assert doctor_cli._retry_loop([("Peer Connectivity", [row])], None, role="peer", peer_url=peer_url) == 0  # type: ignore[arg-type]
    return seen


@pytest.mark.parametrize("source", SOURCES)
def test_the_retry_loop_sends_no_configured_key_to_another_url(source, request, monkeypatch, capsys) -> None:
    request.getfixturevalue(source)
    assert _retry_peer_auth(monkeypatch, OTHERS[0]) == [(OTHERS[0], None)]


@pytest.mark.parametrize("source", SOURCES)
def test_the_retry_loop_sends_the_configured_key_to_its_own_url(source, request, monkeypatch, capsys) -> None:
    key = request.getfixturevalue(source)
    assert _retry_peer_auth(monkeypatch, SAME[2]) == [(SAME[2], key)]


@pytest.fixture
def auth_rejected(monkeypatch):
    """Every request `maxim peer test` makes is rejected with 401 (DNS stubbed; no network)."""
    import socket

    from maxim.utils import http as _http

    monkeypatch.setattr(socket, "gethostbyname", lambda host: "127.0.0.1")
    sent_headers = []

    def _reject(url, **kw):
        sent_headers.append(kw.get("headers") or {})
        raise _http.HTTPAuthError("_external", status=401, fix_hint="auth")

    monkeypatch.setattr(_http, "fetch_url", _reject)
    return sent_headers


def test_a_401_with_no_key_sent_says_how_to_send_one(env_configured, auth_rejected, capsys) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    assert run_peer_subcommand(["test", OTHERS[1]]) == 1
    out = capsys.readouterr().out
    assert all("Authorization" not in h for h in auth_rejected)
    assert "no API key was sent" in out and "--key" in out
    assert "exactly as configured" in out and "MAXIM_LANE_LARGE_REMOTE_URL" in out
    assert "may be stale" not in out


def test_a_401_with_a_key_sent_says_the_key_sent_was_rejected(env_configured, auth_rejected, capsys) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    assert run_peer_subcommand(["test", CONFIGURED]) == 1
    out = capsys.readouterr().out
    assert any(h.get("Authorization") == "Bearer sk-env" for h in auth_rejected)
    assert "the key sent was rejected" in out and "no API key was sent" not in out
    assert "maxim tunnel key show" in out and "maxim peer connect http://leader.test:8100\n" in out


def test_a_401_with_an_explicit_key_does_not_blame_a_stored_key(isolated, auth_rejected, capsys) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    assert run_peer_subcommand(["test", OTHERS[0], "--key", "sk-flag"]) == 1
    out = capsys.readouterr().out
    assert "the key sent was rejected" in out and "stored" not in out


# ── which source wins, when two name different leaders (the runtime's precedence) ──


def test_the_env_url_shadows_config_json(cfg_configured, monkeypatch, sent) -> None:
    """MAXIM_LANE_LARGE_REMOTE_URL wins over config.json's lane, as resolve_setting resolves it at runtime: the
    leader is the env URL, so config.json's URL is no longer the configured leader."""
    from maxim.doctor.cli import run_peer_subcommand

    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", OTHERS[1])
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", "sk-env")
    run_peer_subcommand(["test", CONFIGURED])
    run_peer_subcommand(["test", OTHERS[1]])
    assert sent == [(CONFIGURED, None), (OTHERS[1], "sk-env")]


def test_config_json_shadows_peer_yml(isolated, sent) -> None:
    """peer.yml is a fallback the runtime reads only when no lane resolved a URL."""
    from maxim.doctor.cli import run_peer_subcommand
    from maxim.peer.config import PeerConfig, write_peer_config
    from maxim.runtime.config_loader import invalidate_config_cache

    _write_config_json({"large": {"remote_url": OTHERS[1]}}, "sk-cfg")
    write_peer_config(PeerConfig(url=CONFIGURED, api_key="sk-yml"))
    invalidate_config_cache()
    run_peer_subcommand(["test", CONFIGURED])
    run_peer_subcommand(["test", OTHERS[1]])
    assert sent == [(CONFIGURED, None), (OTHERS[1], "sk-cfg")]


def test_an_unresolvable_key_ref_sends_no_key(cfg_configured, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand
    from maxim.runtime.config_loader import config_path, invalidate_config_cache

    (config_path().parent / "mesh_leader_api_key").unlink()
    invalidate_config_cache()
    run_peer_subcommand(["test", CONFIGURED])
    assert sent == [(CONFIGURED, None)]


# ── the URL match itself ──


@pytest.mark.parametrize(
    "url", ["http:leader.test:8100/v1", "http:/leader.test:8100", "leader.test:8100", "http://[::1"]
)
def test_a_url_with_no_host_names_no_leader(url) -> None:
    """``http:good.test`` parses with the host as its PATH: it must not match ``http://good.test``."""
    from maxim.doctor.checks import _same_leader

    assert not _same_leader(url, CONFIGURED) and not _same_leader(CONFIGURED, url)
    assert not _same_leader(url, url)


def test_the_hostless_form_of_a_configured_url_gets_no_key(env_configured, monkeypatch, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", "http://good.test")
    run_peer_subcommand(["test", "http:good.test"])
    run_peer_subcommand(["test", "http://good.test/v1"])
    assert sent == [("http:good.test", None), ("http://good.test/v1", "sk-env")]


@pytest.mark.parametrize(
    ("url", "base"),
    [
        ("http://x.test:8101/v1", "http://x.test:8101"),
        ("http://x.test:8101/v1/", "http://x.test:8101"),
        ("http://x.test:8101", "http://x.test:8101"),
        ("http://x.test:1/v1", "http://x.test:1"),
        ("http://hostv1", "http://hostv1"),
        ("http://host1/", "http://host1"),
        ("https://dev.test/v1v1", "https://dev.test/v1v1"),
        ("https://dev.test/api/v1", "https://dev.test/api"),
    ],
)
def test_the_reconnect_hint_strips_only_a_v1_suffix(url, base) -> None:
    from maxim.doctor.cli import _leader_base

    assert _leader_base(url) == base


@pytest.fixture
def yml_not_utf8(isolated):
    """A peer.yml that is not valid UTF-8 (``read_peer_config`` raises UnicodeDecodeError on it)."""
    from maxim.peer.config import peer_config_path

    path = peer_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"url: " + CONFIGURED.encode() + b"\napi_key: sk-\xff\xfe\n")


def test_a_peer_yml_that_is_not_utf8_sends_no_key_and_does_not_crash(yml_not_utf8, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    assert run_peer_subcommand(["test", CONFIGURED]) == 0
    assert sent == [(CONFIGURED, None)]


def test_the_retry_loop_survives_a_peer_yml_that_is_not_utf8(yml_not_utf8, monkeypatch, capsys) -> None:
    assert _retry_peer_auth(monkeypatch, CONFIGURED) == [(CONFIGURED, None)]


def test_a_peer_yml_that_is_not_utf8_leaves_the_config_json_key_alone(cfg_configured, monkeypatch, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand
    from maxim.peer.config import peer_config_path
    from maxim.runtime.config_loader import reset_config_cache

    peer_config_path().write_bytes(b"url: http://x.test\napi_key: sk-\xff\xfe\n")
    reset_config_cache()  # the next load runs the peer.yml migration check again
    run_peer_subcommand(["test", CONFIGURED])
    assert sent == [(CONFIGURED, "sk-cfg")]


# ── delta-round gaps: the env key is literal, another lane hides peer.yml, an empty --key is given ──


def test_an_env_key_that_looks_like_a_ref_is_sent_as_written(isolated, monkeypatch, sent) -> None:
    """The runtime sends an env key as written; it never reads a file or keyring entry it seems to name."""
    from maxim.doctor.cli import run_peer_subcommand

    import os
    from pathlib import Path

    (Path(os.environ["HOME"]) / "x").write_text("sk-from-file")
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", CONFIGURED)
    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_API_KEY", "~/x")
    run_peer_subcommand(["test", CONFIGURED])
    assert sent == [(CONFIGURED, "~/x")]


def test_another_lane_leader_hides_peer_yml(isolated, monkeypatch, sent) -> None:
    """peer.yml is a fallback only when no lane names a leader; a medium-lane leader means the runtime ignores it."""
    from maxim.doctor.cli import run_peer_subcommand
    from maxim.peer.config import PeerConfig, write_peer_config
    from maxim.runtime.config_loader import invalidate_config_cache

    _write_config_json({"medium": {"remote_url": OTHERS[1]}})  # config.json exists first, so no migration runs
    write_peer_config(PeerConfig(url=CONFIGURED, api_key="sk-yml"))
    invalidate_config_cache()
    run_peer_subcommand(["test", CONFIGURED])
    monkeypatch.setenv("MAXIM_LANE_MEDIUM_REMOTE_URL", OTHERS[1])
    run_peer_subcommand(["test", CONFIGURED])
    assert sent == [(CONFIGURED, None), (CONFIGURED, None)]


def test_an_empty_explicit_key_is_given_and_sends_no_key(env_configured, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand

    run_peer_subcommand(["test", CONFIGURED, "--key", ""])
    assert sent == [(CONFIGURED, "")]


def test_a_key_file_that_is_not_utf8_sends_no_key_and_does_not_crash(cfg_configured, sent) -> None:
    """A key file saved as UTF-16 (PowerShell's default) leaves the doctor running, with no key sent."""
    from maxim.doctor.checks import _configured_peer_key_for
    from maxim.doctor.cli import run_peer_subcommand
    from maxim.runtime.config_loader import config_path, invalidate_config_cache

    (config_path().parent / "mesh_leader_api_key").write_bytes("sk-cfg".encode("utf-16"))
    invalidate_config_cache()
    assert _configured_peer_key_for(CONFIGURED) is None  # the helper run_all_checks and the retry loop share
    run_peer_subcommand(["test", CONFIGURED])
    assert sent == [(CONFIGURED, None)]


def test_a_small_lane_leader_hides_peer_yml_too(isolated, monkeypatch, sent) -> None:
    from maxim.doctor.cli import run_peer_subcommand
    from maxim.peer.config import PeerConfig, write_peer_config
    from maxim.runtime.config_loader import invalidate_config_cache

    _write_config_json({"small": {"remote_url": OTHERS[1]}})
    write_peer_config(PeerConfig(url=CONFIGURED, api_key="sk-yml"))
    invalidate_config_cache()
    run_peer_subcommand(["test", CONFIGURED])
    assert sent == [(CONFIGURED, None)]


# ── a key file that is not UTF-8 is unreadable, as resolve_api_key_ref's docstring says ──


def test_the_resolver_reads_a_utf16_key_file_as_no_key_and_says_so(isolated, caplog) -> None:
    import logging
    import os
    from pathlib import Path

    from maxim.runtime.config_loader import resolve_api_key_ref

    key_file = Path(os.environ["HOME"]) / "k"
    key_file.write_bytes("sk-utf16".encode("utf-16"))
    with caplog.at_level(logging.WARNING, logger="maxim.runtime.config_loader"):
        assert resolve_api_key_ref(str(key_file)) is None
    assert any("not UTF-8" in r.getMessage() for r in caplog.records)
    assert not any("sk-" in r.getMessage() or str(key_file) in r.getMessage() for r in caplog.records)


def test_runtime_lane_setup_survives_a_utf16_key_file(cfg_configured, monkeypatch) -> None:
    from maxim.runtime.config_loader import config_path, invalidate_config_cache
    from maxim.runtime.lane_backends import _apply_lane_config_to_env

    for var in ("MAXIM_LANE_LARGE_REMOTE_URL", "MAXIM_LANE_LARGE_REMOTE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    (config_path().parent / "mesh_leader_api_key").write_bytes("sk-cfg".encode("utf-16"))
    invalidate_config_cache()
    _apply_lane_config_to_env(None)  # raised UnicodeDecodeError before the fix
    import os

    assert not os.environ.get("MAXIM_LANE_LARGE_REMOTE_API_KEY")


def test_the_doctor_names_a_key_file_that_is_not_utf8(cfg_configured) -> None:
    from maxim.doctor.checks import _check_lane_api_key_refs_health
    from maxim.runtime.config_loader import config_path, invalidate_config_cache, load_config

    (config_path().parent / "mesh_leader_api_key").write_bytes("sk-cfg".encode("utf-16"))
    invalidate_config_cache()
    rows = _check_lane_api_key_refs_health(load_config())
    assert [r.status for r in rows if "not UTF-8" in r.message] == ["warn"]


def test_the_doctor_says_nothing_about_a_utf8_key_file(cfg_configured) -> None:
    from maxim.doctor.checks import _check_lane_api_key_refs_health
    from maxim.runtime.config_loader import load_config

    assert not [r for r in _check_lane_api_key_refs_health(load_config()) if "not UTF-8" in r.message]


def test_a_utf8_key_file_with_a_bom_resolves_to_the_key(isolated) -> None:
    """Windows PowerShell 5.1's `Set-Content -Encoding utf8` writes a BOM; the key is what follows it."""
    import os
    from pathlib import Path

    from maxim.runtime.config_loader import resolve_api_key_ref

    key_file = Path(os.environ["HOME"]) / "k"
    key_file.write_bytes(b"\xef\xbb\xbfsk-abc\r\n")
    assert resolve_api_key_ref(str(key_file)) == "sk-abc"


def test_the_doctor_does_not_call_an_unreadable_key_file_not_utf8(cfg_configured, monkeypatch) -> None:
    from pathlib import Path

    from maxim.doctor import checks

    def _unreadable(self):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_bytes", _unreadable)
    assert checks._key_file_is_utf8(Path("/nonexistent/k")) is True
