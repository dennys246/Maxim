"""#1899: a cloudflared serving ANOTHER tunnel is not the leader's tunnel daemon.

Before the fix, any ``cloudflared ... tunnel run`` process counted, so a leader on a box that serves other tunnels
skipped its auto-spawn and reported ready while its own tunnel answered HTTP 530. ``our_tunnel_running`` now counts
only a process that provably serves the tunnel our config names; anything it cannot identify (a token run, a run by
tunnel name, a bare run, which reads ITS user's config or a TUNNEL_TOKEN env var) is not ours, and the leader spawns
(owner decision 2026-12-03).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from maxim.tunnel import daemon_spawner
from maxim.tunnel.cli import run_tunnel_subcommand

OURS = "11111111-2222-4333-8444-555555555555"
OTHER = "99999999-8888-4777-8666-555555555555"


def _config(path: Path, tunnel: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"tunnel: {tunnel}\ncredentials-file: /x/{tunnel}.json\ningress:\n  - service: http_status:404\n")
    return path


@pytest.fixture
def ps(monkeypatch: pytest.MonkeyPatch):
    """Fake ``ps -eo pid=,args=``: set ``ps.lines`` to the process table."""
    table = MagicMock(lines=[])

    def fake_run(cmd, **kw):
        assert cmd[:3] == ["ps", "-ww", "-eo"], cmd
        return MagicMock(returncode=0, stdout="".join(f"{line}\n" for line in table.lines))

    monkeypatch.setattr(daemon_spawner.subprocess, "run", fake_run)
    return table


@pytest.fixture
def ours(tmp_path: Path) -> Path:
    return _config(tmp_path / "ours" / "config.yml", OURS)


# ─── the predicate ────────────────────────────────────────────────────────────────────────────────


def test_another_tunnels_cloudflared_is_not_ours(ps, ours, tmp_path) -> None:
    other_cfg = _config(tmp_path / "other" / "config.yml", OTHER)
    ps.lines = [
        f"101 /opt/homebrew/bin/cloudflared tunnel run {OTHER}",
        "102 cloudflared tunnel run other-tunnel",
        f"103 /usr/bin/cloudflared --no-autoupdate --config {other_cfg} tunnel run",
        "104 cloudflared tunnel run --token eyJhIjoic2VjcmV0In0",
    ]
    assert daemon_spawner.our_tunnel_running(config_path=ours) is False
    assert daemon_spawner.other_tunnel_pids(config_path=ours) == ["101", "102", "103", "104"]


@pytest.mark.parametrize(
    "line",
    [
        "201 /opt/homebrew/bin/cloudflared --no-autoupdate --config {ours} tunnel run",  # maxim's own spawner
        "202 cloudflared --config={ours} tunnel run",
        "203 cloudflared tunnel run " + OURS,  # `maxim tunnel start`
        "204 cloudflared tunnel --loglevel info run " + OURS,
        "205 cloudflared tunnel run --loglevel debug --protocol http2 " + OURS,  # `tunnel start` with extra args
        "206 cloudflared tunnel run --cred-file /x/c.json -F foo " + OURS,  # option values are not the tunnel
        "207 cloudflared --config {ours} tunnel run --cred-file /x/c.json",
        "208 cloudflared tunnel run --no-autoupdate " + OURS,  # a boolean option before the tunnel
    ],
)
def test_a_cloudflared_serving_our_tunnel_is_ours(ps, ours, line) -> None:
    ps.lines = ["101 cloudflared tunnel run other-tunnel", line.format(ours=ours)]
    assert daemon_spawner.our_tunnel_running(config_path=ours) is True
    assert daemon_spawner.other_tunnel_pids(config_path=ours) == ["101"]


def test_a_service_running_a_copy_of_our_config_is_ours(ps, ours, tmp_path) -> None:
    # `maxim tunnel setup` installs the service with a COPY in the system dir: same tunnel, different file.
    system_copy = _config(tmp_path / "etc" / "cloudflared" / "config.yml", OURS)
    ps.lines = [f"301 /usr/bin/cloudflared --no-autoupdate --config {system_copy} tunnel run"]
    assert daemon_spawner.our_tunnel_running(config_path=ours) is True


def test_a_bare_run_is_not_ours_even_when_our_home_config_names_our_tunnel(ps, tmp_path, monkeypatch) -> None:
    # The official Docker image runs exactly this with TUNNEL_TOKEN in ITS environment, and another user's bare run
    # reads ITS home: neither is visible here, so a bare run cannot be told and the leader spawns (#1899 review).
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    home_cfg = _config(home / ".cloudflared" / "config.yml", OURS)
    ps.lines = ["401 cloudflared --no-autoupdate tunnel run", "402 cloudflared tunnel run"]
    assert daemon_spawner.our_tunnel_running(config_path=home_cfg) is False
    assert daemon_spawner.other_tunnel_pids(config_path=home_cfg) == ["401", "402"]


def test_a_relative_or_home_relative_config_is_not_resolved_against_our_cwd(ps, ours, monkeypatch) -> None:
    monkeypatch.chdir(ours.parent.parent)
    ps.lines = ["403 cloudflared --config ours/config.yml tunnel run", "404 cloudflared --config ~/x.yml tunnel run"]
    assert daemon_spawner.our_tunnel_running(config_path=ours) is False


def test_the_tunnel_line_reader_handles_quotes_comments_and_nesting(tmp_path) -> None:
    from maxim.tunnel.config import config_tunnel_id

    cfg = tmp_path / "config.yml"
    cfg.write_text(f'ingress:\n  tunnel: nested-not-this\ntunnel: "{OURS}"  # the leader\n')
    assert config_tunnel_id(cfg) == OURS
    cfg.write_text(f"tunnel: '{OURS}'\n")
    assert config_tunnel_id(cfg) == OURS
    assert config_tunnel_id(tmp_path / "missing.yml") is None


def test_unidentifiable_runs_are_not_ours(ps, ours) -> None:
    ps.lines = [
        "501 cloudflared tunnel run --token-file /x/token",
        f"502 cloudflared tunnel run --token abc {OURS}",  # a token decides the tunnel, whatever follows
        "503 cloudflared tunnel run my-leader",  # our tunnel by NAME: not resolvable offline, so we spawn
        "504 cloudflared tunnel run --config /nonexistent/config.yml",
    ]
    assert daemon_spawner.our_tunnel_running(config_path=ours) is False


def test_non_run_cloudflared_commands_and_other_programs_are_ignored(ps, ours) -> None:
    ps.lines = [
        "601 cloudflared tunnel list",
        "602 cloudflared tunnel info " + OURS,
        f"603 /usr/bin/python3 -c print('cloudflared tunnel run {OURS}')",
        "604 cloudflared access tcp --hostname x",
    ]
    assert daemon_spawner.our_tunnel_running(config_path=ours) is False
    assert daemon_spawner.other_tunnel_pids(config_path=ours) == []


def test_a_config_without_a_tunnel_line_matches_nothing(ps, tmp_path) -> None:
    bad = tmp_path / "config.yml"
    bad.write_text("ingress:\n  - service: http_status:404\n")
    ps.lines = [f"701 cloudflared --config {bad} tunnel run"]
    assert daemon_spawner.our_tunnel_running(config_path=bad) is False


def test_ps_failing_reads_as_nothing_running(ours, monkeypatch) -> None:
    def boom(cmd, **kw):
        raise OSError("no ps")

    monkeypatch.setattr(daemon_spawner.subprocess, "run", boom)
    assert daemon_spawner.our_tunnel_running(config_path=ours) is False


def test_config_path_is_required() -> None:
    with pytest.raises(TypeError):
        daemon_spawner.our_tunnel_running()  # type: ignore[call-arg]


# ─── the leader's auto-spawn (the shipped caller) ────────────────────────────────────────────────


def test_the_leader_spawns_its_tunnel_when_only_another_tunnel_runs(ps, ours, monkeypatch) -> None:
    monkeypatch.delenv("MAXIM_AUTO_SPAWN_TUNNEL", raising=False)
    monkeypatch.setattr(daemon_spawner, "resolve_config_path", lambda: ours)
    started: list[Path] = []

    class FakeSpawner:
        def __init__(self, *, config_path: Path) -> None:
            started.append(config_path)

        def start(self) -> bool:
            return True

    monkeypatch.setattr(daemon_spawner, "TunnelDaemonSpawner", FakeSpawner)
    ps.lines = [f"101 cloudflared tunnel run {OTHER}", "102 cloudflared tunnel run --token sekrit-token-value"]
    logger = MagicMock()
    daemon_spawner.auto_spawn_tunnel_daemon(logger)
    assert started == [ours]
    logged = " ".join(str(a) for c in logger.info.call_args_list for a in c.args)
    assert "101, 102" in logged
    assert "sekrit" not in logged  # a process's argv can carry a token: only pids are logged


def test_the_leader_skips_when_its_own_tunnel_already_runs(ps, ours, monkeypatch) -> None:
    monkeypatch.delenv("MAXIM_AUTO_SPAWN_TUNNEL", raising=False)
    monkeypatch.setattr(daemon_spawner, "resolve_config_path", lambda: ours)
    monkeypatch.setattr(daemon_spawner, "TunnelDaemonSpawner", MagicMock(side_effect=AssertionError("spawned")))
    ps.lines = [f"201 cloudflared --config {ours} tunnel run"]
    logger = MagicMock()
    daemon_spawner.auto_spawn_tunnel_daemon(logger)
    assert OURS in str(logger.info.call_args)


# ─── `maxim tunnel start` / `status` (the other two sites of the pattern) ────────────────────────


def test_tunnel_start_proceeds_when_only_another_tunnel_runs(ps, ours, monkeypatch) -> None:
    from unittest.mock import patch

    monkeypatch.setattr("maxim.tunnel.config.CONFIG_PATH", ours)
    ps.lines = [f"101 cloudflared tunnel run {OTHER}"]
    with (
        patch("maxim.tunnel.cli.require_cloudflared", return_value="/bin/cloudflared"),
        patch("maxim.tunnel.cli._cloudflared_service_active", return_value=True),  # another tunnel's service
        patch("maxim.tunnel.cli.subprocess.call", return_value=0) as call,
    ):
        code = run_tunnel_subcommand(["start"])
    assert code == 0
    call.assert_called_once()


def test_tunnel_status_reports_not_running_when_only_another_tunnel_runs(ps, ours, monkeypatch, capsys) -> None:
    from unittest.mock import patch

    monkeypatch.setattr("maxim.tunnel.config.CONFIG_PATH", ours)
    ps.lines = [f"101 cloudflared tunnel run {OTHER}"]
    with (
        patch("maxim.tunnel.cli.find_cloudflared", return_value="/usr/bin/cloudflared"),
        patch("maxim.tunnel.cli.cloudflared_version", return_value="cloudflared 2026.5.2"),
    ):
        run_tunnel_subcommand(["status"])
    assert "✗ not running" in capsys.readouterr().out


def test_another_tunnels_service_gets_a_note_not_a_second_install_hint(ps, ours, monkeypatch, capsys) -> None:
    from unittest.mock import patch

    monkeypatch.setattr("maxim.tunnel.config.CONFIG_PATH", ours)
    ps.lines = [f"101 cloudflared tunnel run {OTHER}"]
    with (
        patch("maxim.tunnel.cli.require_cloudflared", return_value="/bin/cloudflared"),
        patch("maxim.tunnel.cli._cloudflared_service_active", return_value=True),  # another tunnel's service
        patch("maxim.tunnel.cli.subprocess.call", return_value=0) as call,
    ):
        assert run_tunnel_subcommand(["start", "--loglevel", "debug"]) == 0
    out = capsys.readouterr().out.lower()
    # one `cloudflared` unit name: suggesting the install again would fail or replace the other tunnel's service
    assert "service install" not in out
    assert "could not be confirmed as serving this tunnel" in out
    # run's options go before the tunnel, so this process stays recognisable as ours
    assert call.call_args.args[0][-3:] == ["--loglevel", "debug", OURS]
