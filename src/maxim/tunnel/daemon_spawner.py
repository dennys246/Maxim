"""Auto-spawn the cloudflared tunnel daemon (multi-LLM Phase 6b).

Mirrors LocalServerSpawner: when Maxim starts in leader mode + a tunnel
config is present + no cloudflared daemon serves that tunnel, spawn one
as a managed subprocess. Same SIGINT isolation (start_new_session=True)
and atexit cleanup, so the daemon survives Ctrl+C until Maxim's own
shutdown actually runs.

Respects an existing daemon for OUR tunnel: if the systemd service (or
another foreground invocation) already serves the tunnel our config names,
we skip the spawn to avoid duplicate connections to Cloudflare's edge. A
cloudflared serving any other tunnel, or one we cannot identify, does not
count (#1899, :func:`our_tunnel_running`).
"""

from __future__ import annotations

import atexit
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from maxim.tunnel.cloudflared import find_cloudflared
from maxim.utils.cancellation import spawn_registered, stop_child_group, unregister_child
from maxim.tunnel.config import CONFIG_PATH as USER_CONFIG_PATH
from maxim.tunnel.config import config_tunnel_id
from maxim.utils.paths import cloudflared_system_dir

logger = logging.getLogger(__name__)


READINESS_WAIT_S = 3.0  # give cloudflared time to fail if the config is bad


# ``cloudflared tunnel run``'s options that take a value (``cloudflared tunnel run --help``, 2026.11.0), so a value
# is never read as the tunnel. An option missing here is read as a boolean: its value would then be taken for a
# tunnel name, which never matches a UUID, so the mistake is a spawn (the owner's direction), never a skip.
_RUN_VALUE_FLAGS = frozenset(
    {
        "origincert", "autoupdate-freq", "metrics", "pidfile", "loglevel", "transport-loglevel", "proto-loglevel",
        "logfile", "log-directory", "trace-output", "output", "credentials-file", "cred-file",
        "credentials-contents", "features", "F", "token", "token-file", "icmpv4-src", "icmpv6-src",
        "max-active-flows", "dns-resolver-addrs", "url", "proxy-connect-timeout", "proxy-tls-timeout",
        "proxy-tcp-keepalive", "proxy-keepalive-connections", "proxy-keepalive-timeout", "proxy-connection-timeout",
        "proxy-expect-continue-timeout", "http-host-header", "origin-server-name", "unix-socket", "origin-ca-pool",
        "proxy-address", "proxy-port", "protocol", "edge-ip-version", "edge-bind-address", "region", "tag",
        "retries", "grace-period", "ha-connections", "label", "config",
    }
)  # fmt: skip


def _run_positional(after_run: list[str]) -> str | None:
    """The first positional argument of ``run`` (urfave/cli stops parsing options there), skipping option values."""
    i = 0
    while i < len(after_run):
        tok = after_run[i]
        if tok.startswith("-"):
            name = tok.lstrip("-")
            i += 2 if ("=" not in name and name in _RUN_VALUE_FLAGS) else 1
            continue
        return tok
    return None


def _flag_value(argv: list[str], flag: str) -> str | None:
    """The value of ``--flag value`` or ``--flag=value`` (also the single-dash spelling cloudflared accepts)."""
    for i, tok in enumerate(argv):
        for spelling in (flag, flag[1:]):
            if tok == spelling and i + 1 < len(argv):
                return argv[i + 1]
            if tok.startswith(spelling + "="):
                return tok.split("=", 1)[1]
    return None


def _process_tunnel_id(argv: list[str]) -> str | None:
    """The tunnel a ``cloudflared ... tunnel ... run ...`` command serves, or None when it cannot be told.

    - A token run (``--token``/``--token-file``) cannot be told.
    - ``run``'s positional argument is the tunnel: our UUID is recognised; a tunnel NAME cannot be resolved without
      Cloudflare's API, so it comes back as the name and never matches a UUID.
    - Otherwise an ABSOLUTE ``--config`` path gives the tunnel, by its ``tunnel:`` line (a relative or ``~`` path
      resolves against the process's own cwd and home, which are not ours).
    - A bare ``tunnel run`` cannot be told: cloudflared then reads ITS user's default config, or a ``TUNNEL_TOKEN``
      from ITS environment (the official Docker image does exactly that), neither visible here (#1899 review).
    """
    if _flag_value(argv, "--token") is not None or _flag_value(argv, "--token-file") is not None:
        return None
    positional = _run_positional(argv[argv.index("run", argv.index("tunnel")) + 1 :])
    if positional is not None:
        return positional
    config = _flag_value(argv, "--config")
    if config is not None and Path(config).is_absolute():
        return config_tunnel_id(Path(config))
    return None


def _tunnel_run_processes() -> list[tuple[str, list[str]]]:
    """``(pid, argv)`` of every running ``cloudflared ... tunnel ... run`` process; empty when ``ps`` fails."""
    try:
        result = subprocess.run(["ps", "-ww", "-eo", "pid=,args="], capture_output=True, text=True, timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    found: list[tuple[str, list[str]]] = []
    for line in result.stdout.splitlines():
        pid, _, args = line.strip().partition(" ")
        argv = args.split()
        if not argv or not Path(argv[0]).name.startswith("cloudflared") or "tunnel" not in argv:
            continue
        if "run" in argv[argv.index("tunnel") :]:
            found.append((pid, argv))
    return found


def our_tunnel_running(*, config_path: Path) -> bool:
    """True only when a running cloudflared provably serves the tunnel ``config_path`` names (#1899).

    Any other cloudflared on the machine (another tunnel, or one this cannot identify: a token run, a run by tunnel
    name) is NOT ours, so a leader still starts its own (owner decision 2026-12-03: when unsure, spawn; at worst
    Cloudflare runs a second connector for the same tunnel). Before #1899 any ``cloudflared tunnel run`` counted,
    and a leader on a box serving other tunnels reported ready while its own tunnel answered HTTP 530.
    ``config_path`` is required so a caller cannot ask "is any cloudflared running" by accident.
    """
    ours = config_tunnel_id(config_path)
    if ours is None:
        return False
    return any(_process_tunnel_id(argv) == ours for _, argv in _tunnel_run_processes())


def other_tunnel_pids(*, config_path: Path) -> list[str]:
    """PIDs of running cloudflared tunnel processes that are not provably ours (for a log line: never their argv,
    which can carry a ``--token`` secret)."""
    ours = config_tunnel_id(config_path)
    return [pid for pid, argv in _tunnel_run_processes() if ours is None or _process_tunnel_id(argv) != ours]


def resolve_config_path() -> Path | None:
    """Return the cloudflared config path to pass to --config.

    Prefers /etc/cloudflared/config.yml (system-wide, used by the
    systemd service) over ~/.cloudflared/config.yml (user-space).
    The systemd service is the authoritative tunnel process — its
    config must match what we expect. The system path comes from
    ``utils/paths.py::cloudflared_system_dir`` on every call (role detection
    and the doctor read the same one).
    """
    system_config = cloudflared_system_dir() / "config.yml"
    if system_config.is_file():
        return system_config
    if USER_CONFIG_PATH.is_file():
        return USER_CONFIG_PATH
    return None


class TunnelDaemonSpawner:
    """Manage a cloudflared tunnel daemon subprocess."""

    def __init__(self, *, config_path: Path | None = None) -> None:
        self._config_path = config_path or resolve_config_path()
        self._process: subprocess.Popen | None = None
        self._atexit_registered = False
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> bool:
        """Spawn the daemon. Returns True if started, False on any failure.

        No-op if a daemon is already running (outside our control, e.g.,
        systemd service). Briefly waits (~3s) to catch immediate failures
        like bad config or missing credentials.
        """
        with self._lock:
            if self.is_running:
                return True

            binary = find_cloudflared()
            if binary is None:
                logger.warning("TunnelDaemonSpawner: cloudflared not found on PATH")
                return False

            if self._config_path is None or not self._config_path.is_file():
                logger.warning(
                    "TunnelDaemonSpawner: no config.yml found (checked %s and %s)",
                    USER_CONFIG_PATH,
                    cloudflared_system_dir() / "config.yml",
                )
                return False

            cmd = [
                binary,
                "--no-autoupdate",
                "--config",
                str(self._config_path),
                "tunnel",
                "run",
            ]
            try:
                # Registered with the launch (#1344 PR 3a): a forced stop of maxim kills the daemon it started.
                self._process = spawn_registered(
                    lambda: subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        env=os.environ.copy(),
                        start_new_session=True,
                    ),
                    kind="tunnel",
                    stop=self.stop,
                )
            except (OSError, ValueError) as e:
                logger.warning("TunnelDaemonSpawner: failed to spawn: %s", e)
                self._process = None
                return False
            if self._process is None:
                logger.warning("TunnelDaemonSpawner: registry closed: a restart is in progress, no daemon started")
                return False

            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True

        # Short readiness wait — catches bad-config failures without blocking
        # startup if cloudflared is still registering edge connections.
        time.sleep(READINESS_WAIT_S)
        if not self.is_running:
            # Process died — likely config error; read stderr would be useful
            # but we DEVNULL'd it. Caller should surface this via logs.
            return False
        return True

    def stop(self) -> None:
        """Terminate the cloudflared subprocess. Idempotent, swallows errors."""
        with self._lock:
            proc = self._process
            self._process = None
        if proc is None:
            return
        try:
            stop_child_group(proc)  # its whole group, as a forced stop's kill (#1344 PR 3a)
        except Exception:
            pass
        finally:
            unregister_child(proc)


def auto_spawn_tunnel_daemon(logger: Any | None) -> None:
    """Spawn the cloudflared tunnel daemon if a tunnel config exists and no daemon serves its tunnel (#1899). Called only by
    ``runtime/leader_mode.py::start_claimed_leader_services``, for the process that owns a leader's services (#1610;
    moved here from ``lane_backends``).

    Opt out with MAXIM_AUTO_SPAWN_TUNNEL=0.
    """
    if os.environ.get("MAXIM_AUTO_SPAWN_TUNNEL", "").strip().lower() in (
        "0",
        "false",
        "f",
        "no",
        "n",
        "off",
    ):
        return
    config_path = resolve_config_path()
    if config_path is None:
        if logger is not None:
            system_config = cloudflared_system_dir() / "config.yml"
            logger.debug(f"Tunnel auto-spawn skipped: no ~/.cloudflared/config.yml or {system_config} found.")
        return
    if our_tunnel_running(config_path=config_path):
        if logger is not None:
            logger.info(
                "Cloudflared already serving tunnel %s — skipping auto-spawn (managed elsewhere, e.g. a service)",
                config_tunnel_id(config_path),
            )
        return
    others = other_tunnel_pids(config_path=config_path)
    if others and logger is not None:
        logger.info(
            "Ignoring cloudflared process(es) %s: not provably serving tunnel %s (#1899)",
            ", ".join(others),
            config_tunnel_id(config_path),
        )
    spawner = TunnelDaemonSpawner(config_path=config_path)
    if logger is not None:
        logger.info("Auto-spawning cloudflared tunnel daemon (config=%s)", config_path)
    if not spawner.start():
        if logger is not None:
            logger.warning(
                "Cloudflared daemon auto-spawn failed — tunnel will not be active "
                "until you start it manually: cloudflared --config %s tunnel run",
                config_path,
            )


__all__ = [
    "auto_spawn_tunnel_daemon",
    "TunnelDaemonSpawner",
    "other_tunnel_pids",
    "our_tunnel_running",
    "resolve_config_path",
]
