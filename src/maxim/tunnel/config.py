"""Generate and inspect ~/.cloudflared/config.yml for Maxim's leader-mode tunnel.

The system-side copy the systemd service reads (``/etc/cloudflared/config.yml`` by default) has its own one reader,
``utils/paths.py::cloudflared_system_dir``, shared by role detection, the spawner and the doctor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


CONFIG_PATH = Path.home() / ".cloudflared" / "config.yml"


@dataclass(frozen=True)
class TunnelConfig:
    tunnel_id: str
    credentials_file: str
    hostname: str
    local_service: str  # e.g., "http://localhost:8099" (LeaderProxy)


def config_exists() -> bool:
    return CONFIG_PATH.is_file()


def render_config_yml(cfg: TunnelConfig) -> str:
    """Serialize a TunnelConfig to the cloudflared YAML format.

    We emit valid YAML by hand rather than pulling in PyYAML — the format is
    simple and stable, and Maxim already has many optional dependencies.
    """
    return (
        f"tunnel: {cfg.tunnel_id}\n"
        f"credentials-file: {cfg.credentials_file}\n"
        f"ingress:\n"
        f"  - hostname: {cfg.hostname}\n"
        f"    service: {cfg.local_service}\n"
        f"  - service: http_status:404\n"
    )


def write_config_yml(cfg: TunnelConfig, *, overwrite: bool = False) -> Path:
    """Write config.yml to ~/.cloudflared/. Returns the written path.

    If the file exists and overwrite=False, raises FileExistsError.
    The parent directory is created if missing.
    """
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CONFIG_PATH.exists() and not overwrite:
        raise FileExistsError(
            f"{CONFIG_PATH} already exists. Pass overwrite=True to replace it, or back it up manually first."
        )
    CONFIG_PATH.write_text(render_config_yml(cfg))
    return CONFIG_PATH


def _yaml_scalar(raw: str) -> str:
    """A one-line YAML scalar: an inline ``# comment`` and surrounding quotes removed."""
    value = raw.split(" #", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return value


def config_tunnel_id(config_path: Path) -> str | None:
    """The top-level ``tunnel:`` value of a cloudflared config file, or None (missing, unreadable, or no such line).

    The one reader of that key: ``read_config_summary`` (``maxim tunnel status``/``start``) and the running-check
    (``daemon_spawner.our_tunnel_running``, #1899) both use it, so they agree on quoting and comments.
    """
    try:
        text = config_path.read_text()
    except (OSError, UnicodeDecodeError):
        return None
    for line in text.splitlines():
        if line.startswith("tunnel:"):
            return _yaml_scalar(line.split(":", 1)[1]) or None
    return None


def read_config_summary() -> dict[str, str] | None:
    """Return a lightweight dict of the existing config, or None if not present.

    Not a full YAML parser — pulls the fields we care about via line parsing.
    Used by `maxim tunnel status` to show the user what's configured.
    """
    if not config_exists():
        return None
    summary: dict[str, str] = {}
    tunnel_id = config_tunnel_id(CONFIG_PATH)
    if tunnel_id is not None:
        summary["tunnel"] = tunnel_id
    try:
        for line in CONFIG_PATH.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("credentials-file:"):
                summary["credentials_file"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("- hostname:"):
                summary.setdefault("hostname", stripped.split(":", 1)[1].strip())
            elif stripped.startswith("service:") and "http" in stripped:
                summary.setdefault("service", stripped.split(":", 1)[1].strip())
    except OSError:
        return None
    return summary or None


__all__ = [
    "CONFIG_PATH",
    "TunnelConfig",
    "config_exists",
    "config_tunnel_id",
    "render_config_yml",
    "write_config_yml",
    "read_config_summary",
]
