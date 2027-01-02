"""Peer-side config: where to find the leader + credentials.

Stored at ~/.config/maxim/peer.yml on POSIX, %APPDATA%\\maxim\\peer.yml on
Windows. Mirrors the layout of the leader's ~/.config/maxim/api_key file.

Fields:
  url          — leader's OpenAI-compatible endpoint (e.g., tunnel URL or LAN IP)
  api_key      — Bearer token shared by the leader
  model        — optional; model name to send (defaults to whatever /v1/models returns)
  is_cloud     — optional; records that the URL is public-facing. Nothing
                 routes on it: MAXIM_MAX_CLOUD_LANES=1 is set for every
                 peer URL, whatever this says (#1780)

`build_primary_router` consults this file at startup and uses its values
as defaults for the large-lane remote config. Env vars (MAXIM_LANE_LARGE_*)
still override these — so users can do per-session tweaks without touching
the file.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path

from maxim.utils.paths import maxim_config_dir


def peer_config_path() -> Path:
    """Return the platform-appropriate peer config path (in :func:`maxim.utils.paths.maxim_config_dir`)."""
    return maxim_config_dir() / "peer.yml"


@dataclass(frozen=True)
class PeerConfig:
    url: str
    api_key: str = field(repr=False)  # a credential: never in a repr (logs, tracebacks)
    model: str | None = None
    is_cloud: bool = False

    def to_yaml(self) -> str:
        """Minimal YAML serialization (stable field order, no PyYAML dep)."""
        lines = [
            f"url: {self.url}",
            f"api_key: {self.api_key}",
        ]
        if self.model:
            lines.append(f"model: {self.model}")
        if self.is_cloud:
            lines.append("is_cloud: true")
        return "\n".join(lines) + "\n"


def read_peer_config() -> PeerConfig | None:
    """Load the peer config, or None if missing / malformed / unreadable (``OSError``). A peer.yml that cannot be
    stat'd (an unreadable config directory, #1403, or peer.yml itself: a symlink to itself) still raises
    ``ConfigDirUnreadable``, and a peer.yml that is not UTF-8 raises ``UnicodeDecodeError``."""
    try:
        return read_peer_config_or_raise()
    except OSError:
        return None


def read_peer_config_or_raise() -> PeerConfig | None:
    """Load the peer config, or None if missing / malformed (or removed since its presence check); a peer.yml that
    exists but cannot be read raises its ``OSError`` (or ``UnicodeDecodeError`` when it is not UTF-8), and one that
    cannot be stat'd raises ``ConfigDirUnreadable`` (an unreadable config directory, #1403, or peer.yml itself: a
    symlink to itself): the peer.yml → config.json migration must not read it as absent."""
    from maxim.utils.paths import config_file_present

    path = peer_config_path()
    if not config_file_present(path):  # an unreadable config dir raises, never reads as "no peer.yml" (#1403)
        return None
    try:
        content = path.read_text(encoding="utf-8")  # what write_peer_config writes, whatever the locale
    except FileNotFoundError:  # removed since the check above: absent, like a missing one
        return None
    fields: dict[str, str] = {}
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, _, value = stripped.partition(":")
        fields[key.strip()] = value.strip()
    url = fields.get("url", "")
    api_key = fields.get("api_key", "")
    if not url or not api_key:
        return None
    is_cloud = fields.get("is_cloud", "").lower() in ("true", "1", "yes")
    model = fields.get("model") or None
    return PeerConfig(url=url, api_key=api_key, model=model, is_cloud=is_cloud)


def write_peer_config(cfg: PeerConfig) -> Path:
    """Persist a peer config with 0600 perms on POSIX.

    **Plan 4 C3.1 fold (architecture review A4):** routes through
    :func:`maxim.utils.atomic_io.atomic_write_secret` for the same
    reason :func:`maxim.peer.mesh_config.write_mesh_config` does —
    ``peer.yml::api_key`` is a secret, and the C2 invariant
    ("credential-bearing files use ``atomic_write_secret``") applies.
    Pre-C3.1 this used plain ``path.write_text`` + explicit
    ``os.chmod`` which was a latent inconsistency from before the
    C2 invariant landed. The architecture lens reviewer flagged
    leaving it inconsistent as a footgun for the next C3 reviewer
    (two credential-bearing writers with two different patterns).

    On first write, ``atomic_write_secret`` no-ops the mode preserve
    (no existing file). The explicit ``os.chmod(0o600)`` runs
    afterwards. On rewrites, ``atomic_write_secret`` preserves the
    existing mode bits and the explicit chmod is a no-op assuming
    the file is already at 0o600 (operator may have widened it
    intentionally for a shared-group setup, in which case
    ``preserve_mode=True`` keeps their choice and the chmod here
    re-tightens — minor disagreement with operator intent that
    matches the pre-fold behavior, so no behavior regression).
    """
    from maxim.utils.atomic_io import atomic_write_secret

    path = peer_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.is_file()
    atomic_write_secret(str(path), cfg.to_yaml())
    if is_new and platform.system() != "Windows":
        try:
            os.chmod(path, 0o600)
        except OSError:
            # Same best-effort + soft-failure mode as
            # mesh_config.write_mesh_config. The fold there added a
            # logger.warning; we mirror that here for consistency.
            import logging

            logging.getLogger(__name__).warning(
                "write_peer_config: chmod 0o600 on first write failed for %s. "
                "API key may be readable to other users on this system.",
                path,
            )
    return path


def delete_peer_config() -> bool:
    """Remove the peer config file. Returns True if a file was deleted."""
    path = peer_config_path()
    if not path.is_file():
        return False
    try:
        path.unlink()
        return True
    except OSError:
        return False


def _setdefault_nonempty(key: str, value: str) -> None:
    """Like ``os.environ.setdefault`` but treats an existing *empty* value as
    absent.  An empty URL or API key is never intentional — it usually means a
    previous session or shell snippet exported the var without a value, which
    would silently shadow the peer config.
    """
    if not os.environ.get(key, "").strip():
        os.environ[key] = value


def apply_peer_config_to_env(cfg: PeerConfig) -> None:
    """Set MAXIM_LANE_LARGE_* env vars from a peer config, without overwriting
    any that are already set (env wins over file for per-session overrides).

    Note: the variable name family is keyed off the canonical lane tier name
    (``large``). Earlier code wrote ``MAXIM_LANE_INFER_*`` as a legacy alias;
    that fallback was removed in v1.0.0 along with the matching read code.

    Also registers the ``leader`` HTTP endpoint in ``maxim.utils.http`` so
    downstream callers (probes, doctor, proxy, peer CLI) reference it by
    name instead of building urllib requests from scratch. The registration
    is idempotent and keys auth off the current ``MAXIM_LANE_LARGE_REMOTE_API_KEY``
    env var via a late-bound ``auth_provider`` — cluster-key rotation doesn't
    need to touch call sites.
    """
    _setdefault_nonempty("MAXIM_LANE_LARGE_REMOTE_URL", cfg.url)
    _setdefault_nonempty("MAXIM_LANE_LARGE_REMOTE_API_KEY", cfg.api_key)
    if cfg.model:
        _setdefault_nonempty("MAXIM_LANE_LARGE_REMOTE_MODEL", cfg.model)
    # Peer connections are to your own infrastructure — even if the URL
    # resolves to a public IP (Cloudflare tunnel), it's not a cloud
    # provider. Mark it as peer-owned so lane_backends treats it as
    # "self-hosted" (no cloud gate, no redaction policy required).
    os.environ.setdefault("MAXIM_MAX_CLOUD_LANES", "1")

    register_leader_endpoint(cfg.url)


def register_leader_endpoint(base_url: str) -> None:
    """Register the ``leader`` HTTP endpoint so callers can use
    ``http.get("leader", "/v1/models")`` instead of hand-rolled urllib.

    Idempotent — later calls overwrite the registration, which is correct
    if the peer config is reloaded with a new URL.
    """
    if not base_url:
        return
    from maxim.utils import http as _http

    def _leader_auth() -> str | None:
        return os.environ.get("MAXIM_LANE_LARGE_REMOTE_API_KEY") or None

    _http.register_endpoint(
        _http.HTTPEndpoint(
            name="leader",
            base_url=base_url.rstrip("/"),
            default_headers={"User-Agent": _http.DEFAULT_USER_AGENT},
            auth_provider=_leader_auth,
            timeouts=_http.TimeoutPolicy(connect_s=3.0, read_s=60.0, pool_s=120.0),
            max_pool_connections=_http.DEFAULT_POOL_PER_ENDPOINT,
            internal=True,
        )
    )


_MIN_KEY_LEN_FOR_TAIL = 12


def _leader_identity(url: str | None) -> tuple[str, str, str] | None:
    """``url`` as the leader it names: (scheme, host[:port], path), with scheme and host case-folded and a trailing
    slash and ``/v1`` dropped. None for a URL with no host (``http:good.test`` parses with the host as its path)."""
    from urllib.parse import urlsplit

    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:  # e.g. an unclosed IPv6 bracket: names no leader, so it matches none
        return None
    if not parts.netloc:
        return None
    path = parts.path.rstrip("/")
    path = path[: -len("/v1")] if path.endswith("/v1") else path
    return parts.scheme.lower(), parts.netloc.lower(), path


def same_leader_url(a: str | None, b: str | None) -> bool:
    ident = _leader_identity(a)
    return ident is not None and ident == _leader_identity(b)


def truncate_key(key: str, *, keep: int = 4) -> str:
    """The key as an operator may see it: ``…`` and its last ``keep`` characters, enough to tell two keys apart.

    Never its head, and never the whole key: it printed the first and last 6 characters, and a key of 13 characters or
    fewer in full. A key needs at least ``max(12, 3 * keep)`` characters to show a tail, so the tail is at most a
    third of it: at the default ``keep=4``, a key of 11 characters or fewer shows only ``…``, and a key of exactly 12
    shows its last 4.
    """
    if len(key) < max(_MIN_KEY_LEN_FOR_TAIL, keep * 3):
        return "…"
    return f"…{key[-keep:]}"


__all__ = [
    "PeerConfig",
    "peer_config_path",
    "read_peer_config",
    "read_peer_config_or_raise",
    "write_peer_config",
    "delete_peer_config",
    "apply_peer_config_to_env",
    "register_leader_endpoint",
    "truncate_key",
]
