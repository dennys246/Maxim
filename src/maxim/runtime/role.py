"""Explicit role detection for Maxim processes (C3 of config_unification.md).

One Maxim process has exactly one role: ``leader``, ``peer``, or ``solo``.
The role is detected once at startup, exported to ``MAXIM_ROLE``, and
downstream code reads the env var — never re-detects. A reader that also
needs the SOURCE (the doctor) calls ``resolved_role()``, which keeps the
source ``apply_role`` recorded and resolves afresh in a process nothing
applied a role in (a Python session: ``maxim.diagnose()``).

**C3 fold (CR2 + C-3 from the pre-implementation two-lens review):**
the original two-detector architecture (this module + ``leader_mode.py``)
was split because they grew from different motivating cases. Both ran
at startup and could silently disagree. The 2026-06-01 Mac Mini
regression hit divergence on day one — a stale ``peer.yml`` made this
module return ``peer`` while ``leader_mode``'s cloudflared check
returned ``leader``.

After C3, this module is the single source of truth.
``runtime/leader_mode.py::detect_role`` is a thin wrapper that
translates this module's :class:`Role` into ``RoleDecision``
(role + bind_host + reason). All consumers route through the wrapper
or through this module's :func:`detect_role` directly.

Decision order (first match wins) — pinned in
``config_unification.md`` C3 section:

1. ``MAXIM_ROLE`` env var explicitly set to ``leader`` | ``peer`` | ``solo``
2. ``config.json::role`` ∈ ``{leader, peer, solo}`` (NEW per C3)
3. ``mesh.yml`` exists → ``peer``
4. ``~/.cloudflared/config.{yml,yaml}`` OR ``/etc/cloudflared/config.{yml,yaml}``
   (``utils/paths.py::cloudflared_system_dir``) exists → ``leader`` (MOVED UP from ``leader_mode.py`` + extension
   widened to fix Mac Mini Trigger #2)
5. ``peer.yml`` exists → ``peer`` (DEMOTED below cloudflared — fixes
   Mac Mini Trigger #3, the stale-peer.yml-on-now-leader case)
6. ``--llm <local>`` CLI flag + no peer/mesh/cloudflared signal → ``solo``
   (since rank 7 is solo too, it now differs from the default only in its
   recorded ``source``)
7. Default → ``solo`` (2026-10-14; was ``leader``). A leader binds every
   interface and serves remote admin, so it is never a default: a machine
   becomes one only through ranks 1, 2 or 4.

``detect_role()`` is called from ``cli.py::main()`` BEFORE subcommand
dispatch. If you add a new logging-dependent feature, do not move the
call site downstream — subcommands short-circuit before reaching the
sim loop (see commit ``c8a07e9`` for the matching ``configure_logging``
early-call fix).

Persisted state is split per role.
``~/.maxim/util/active_llm_model.txt`` migrates to
``active_llm_model.{role}.txt`` on first startup after upgrade.
The four pre-existing states are covered in
:func:`migrate_persisted_model_file`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal

from maxim.utils.paths import maxim_config_dir
from maxim.utils.structured_logging import log_structured

logger = logging.getLogger(__name__)

Role = Literal["leader", "peer", "solo"]
RoleSource = Literal[
    "env_var",
    "config_json",
    "mesh_yml",
    "cloudflared",
    "peer_yml",
    "cli_flag",
    "default",
]

_VALID_ROLES: tuple[str, ...] = ("leader", "peer", "solo")

# Fix #2 (R2 review): subcommands have their own semantics and do NOT
# drive role selection via ``--llm``. If ``argv[0]`` is one of these,
# ``_has_local_llm_flag`` short-circuits to False so e.g.
# ``maxim tunnel --llm foo`` on a leader machine doesn't falsely flip
# the role to solo.
_SUBCOMMAND_NAMES = frozenset({"doctor", "peer", "tunnel"})


# ─────────────────────────────────────────────────────────────────────────────
# Signal probes
# ─────────────────────────────────────────────────────────────────────────────


def _mesh_yml_path() -> str:
    """Path to the future mesh.yml config (Plan 4). Accepted here for
    forward-compat so Plan 4's rollout doesn't require touching R2a."""
    return str(maxim_config_dir() / "mesh.yml")


def _peer_yml_exists() -> bool:
    """Raises :class:`ConfigurationError` for an unreadable config dir: a peer must not detect as solo (#1403)."""
    from maxim.peer.config import peer_config_path
    from maxim.utils.paths import config_file_present

    return config_file_present(peer_config_path())


def _mesh_yml_exists() -> bool:
    """Raises :class:`ConfigurationError` for an unreadable config dir, as :func:`_peer_yml_exists` does."""
    from maxim.utils.paths import config_file_present

    return config_file_present(Path(_mesh_yml_path()))


def _cloudflared_config_exists() -> Path | None:
    """Return the path to cloudflared's config file if present.

    Searches both the system cloudflared dir (systemd service, production;
    ``/etc/cloudflared/`` by default) and ``~/.cloudflared/`` (user-space,
    development), checking BOTH
    ``config.yml`` AND ``config.yaml`` extensions.

    Fold from pre-implementation CR2 review: the original
    ``leader_mode.py`` only checked ``.yml``, which was Mac Mini
    Trigger #2 — cloudflared sometimes auto-writes ``.yaml`` and the
    leader role failed to detect. C3 widens to accept either extension
    AND promotes this signal above ``peer.yml`` so a stale ``peer.yml``
    on a now-leader machine doesn't override a real provisioning
    signal (Mac Mini Trigger #3).

    The system directory comes from ``utils/paths.py::cloudflared_system_dir`` (``/etc/cloudflared`` unless
    ``MAXIM_CLOUDFLARED_SYSTEM_DIR`` overrides it), the one reader the tunnel spawner and the doctor share.
    """
    from maxim.utils.paths import cloudflared_system_dir

    system_dir = cloudflared_system_dir()
    candidates = [
        system_dir / "config.yml",
        system_dir / "config.yaml",
        Path.home() / ".cloudflared" / "config.yml",
        Path.home() / ".cloudflared" / "config.yaml",
    ]
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def _config_json_role() -> Role | None:
    """Read ``config.json::role`` if present and valid; return None otherwise.

    Reads via :func:`maxim.runtime.config_loader.load_config`. The
    loader returns a defaults-only ``MaximConfig`` when the file is
    missing, so ``cfg.role is None`` (the default) means
    "config.json doesn't pin a role" and we fall through to lower
    ranks.

    Post-implementation Executor I3 fold: ``ConfigurationError`` from
    a malformed config.json (bad enum, typo'd top-level key, future
    major version) is surfaced as a structured WARNING event before
    falling through. Pre-fold this was a silent debug log, which
    meant a typo in config.json would silently route role detection
    to a wrong rank with no operator-visible signal until C5's doctor
    section ran later. The seven-rank order's correctness depends on
    knowing whether the config.json layer is healthy or broken.

    Other exceptions (import failures, etc.) continue to fall through
    at debug level — those don't represent operator-visible config
    errors.
    """
    try:
        from maxim.exceptions import ConfigurationError
        from maxim.runtime.config_loader import config_refusal_display, load_config
    except Exception as e:
        logger.debug("role: config_loader import failed (%s); falling through", e)
        return None
    from maxim.exceptions import ConfigDirUnreadable, ConfigLockHeld

    try:
        cfg = load_config()
    except ConfigDirUnreadable:
        raise  # not a malformed file to fall past: no rank below can be read either (#1403)
    except ConfigLockHeld:
        raise  # a config read under the config lock is a code defect, never a lower rank
    except ConfigurationError as e:
        # Surface the parse failure loudly — operator-visible config
        # errors must not silently corrupt role detection. It can quote the file: escaped and bounded (#974).
        shown = config_refusal_display(e)[0]
        logger.warning(
            "role: config.json does not load (%s); its role is not read. Run `maxim doctor` to see the full error.",
            shown,
        )
        try:
            log_structured(
                logger,
                logging.WARNING,
                event="config_parse_error_during_role_detect",
                data={"error": f"{type(e).__name__}: {shown}"},
            )
        except Exception:
            pass
        return None
    except Exception as e:
        logger.debug("role: config.json read failed (%s); falling through", e)
        return None
    if cfg.role in _VALID_ROLES:
        return cfg.role  # type: ignore[return-value]
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main detection entry point — the seven-rank order
# ─────────────────────────────────────────────────────────────────────────────


def detect_role(argv: list[str] | None = None) -> tuple[Role, RoleSource]:
    """Resolve this process's role. Pure function — no env mutation, no logging.

    Callers (``cli.py::main``) should call :func:`apply_role` to export
    ``MAXIM_ROLE`` and emit the structured log event.

    Implements the seven-rank C3 decision order (see module docstring).
    """
    # Rank 1: explicit MAXIM_ROLE env var
    raw = os.environ.get("MAXIM_ROLE", "").strip().lower()
    if raw in _VALID_ROLES:
        return raw, "env_var"  # type: ignore[return-value]
    if raw == "client":
        # Legacy term from the pre-C3 leader_mode.py vocabulary; coerce
        # silently here (env-var path) — the config.json loader's
        # _coerce_role logs the WARNING when the same value appears in
        # the JSON file.
        return "peer", "env_var"

    # Rank 2: config.json::role
    cfg_role = _config_json_role()
    if cfg_role is not None:
        return cfg_role, "config_json"

    # Rank 3: mesh.yml exists → peer
    if _mesh_yml_exists():
        return "peer", "mesh_yml"

    # Rank 4: cloudflared config exists → leader
    # (PROMOTED above peer.yml per CR2 fold; widened to .yaml per
    # Mac Mini Trigger #2)
    if _cloudflared_config_exists() is not None:
        return "leader", "cloudflared"

    # Rank 5: peer.yml exists → peer (DEMOTED below cloudflared)
    if _peer_yml_exists():
        return "peer", "peer_yml"

    # Rank 6: --llm <local> flag → solo
    if argv is not None and _has_local_llm_flag(argv):
        return "solo", "cli_flag"

    # Rank 7: default → solo. Leader serves on every interface, so it needs an
    # explicit signal (ranks 1, 2, 4); apply_role warns when a box that holds
    # a mesh key lands here (a leader that relied on the old default).
    return "solo", "default"


def _has_local_llm_flag(argv: list[str]) -> bool:
    """Return True iff argv contains ``--llm <profile>`` or ``--language-model``.

    Fix #2 (R2 review): skips the scan entirely when ``argv[0]`` is a known
    subcommand (``doctor``, ``peer``, ``tunnel``). Without this guard,
    ``maxim tunnel --llm foo`` on a leader would falsely trigger solo
    detection because the tunnel subcommand carries a ``--llm`` flag with
    unrelated semantics. Subcommands do not drive role selection.
    """
    if argv and argv[0] in _SUBCOMMAND_NAMES:
        return False
    flags = {"--llm", "--language-model", "--model"}
    for i, tok in enumerate(argv):
        if tok in flags and i + 1 < len(argv):
            return True
        for f in flags:
            if tok.startswith(f + "="):
                return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Apply role + emit telemetry
# ─────────────────────────────────────────────────────────────────────────────


_APPLIED: "tuple[Role, RoleSource] | None" = None


def resolved_role() -> "tuple[Role, RoleSource]":
    """This process's role and the rank that decided it -- the SAME answer whether or not the CLI ran.

    After ``apply_role`` exports ``MAXIM_ROLE``, ``detect_role`` would attribute the role to "env_var" (its
    own export). This returns the source ``apply_role`` recorded while that export is still in place, and
    ``detect_role()`` otherwise (a Python session: nothing exported). The doctor reads it, so
    ``maxim.diagnose()`` and ``maxim doctor`` report the same role row (1.3.1)."""
    if _APPLIED is not None and os.environ.get("MAXIM_ROLE", "").strip().lower() == _APPLIED[0]:
        return _APPLIED
    return detect_role()


def apply_role(role: Role, source: RoleSource) -> None:
    """Export ``MAXIM_ROLE`` and log ``role_detected``. Idempotent.

    Fix #11 (R2 review): emits the decision-rule field as ``role_source``
    (not ``source``) so it does not collide with the StructuredFormatter
    top-level ``s`` short-key for the logger module name.

    C3 fold: adds ``config_json_present`` boolean for telemetry on
    config.json adoption rate.
    """
    global _APPLIED
    os.environ["MAXIM_ROLE"] = role
    _APPLIED = (role, source)

    # Telemetry hint: did config.json contribute to the decision?
    config_json_present = False
    try:
        from maxim.runtime.config_loader import config_path

        config_json_present = config_path().is_file()
    except Exception:
        pass

    log_structured(
        logger,
        logging.INFO,
        event="role_detected",
        data={
            "role": role,
            "role_source": source,
            "config_json_present": config_json_present,
        },
    )
    if source == "default" and _mesh_key_present():
        # Until 2026-10-14 the default was leader. A box with a mesh key that
        # lands on the default was probably a leader by default: say so, or
        # its peers just see connection refused.
        log_structured(
            logger,
            logging.WARNING,
            event="role_default_with_mesh_key",
            msg=(
                "role resolved to solo by default, but this machine has a mesh key. "
                "If it is a leader, run `maxim config set role leader` (the default is no longer leader); "
                "as solo, a cloud API key in the env may auto-select a cloud model."
            ),
            data={"role": role},
        )


def _mesh_key_present() -> bool:
    """Whether the mesh key file exists (a leader-side artifact). Never raises."""
    try:
        from maxim.tunnel.keys import key_exists

        return key_exists()
    except (ImportError, OSError):
        return False


def detect_and_apply_role(argv: list[str] | None = None) -> Role:
    """Combined detect + export + log. Call once from ``cli.py::main``."""
    role, source = detect_role(argv)
    apply_role(role, source)
    migrate_persisted_model_file(role)
    _emit_role_divergence_compat_event()
    return role


def _config_json_loads() -> bool:
    """Whether config.json loads (absent counts as loading: it means the defaults). The CLI refused before any other
    command reached role detection with one that does not (D1); the cached config its gate loaded answers."""
    from maxim.exceptions import CONFIG_JSON_UNLOADABLE, ConfigDirUnreadable
    from maxim.runtime.config_loader import get_config

    try:
        get_config()
    except ConfigDirUnreadable:
        raise  # its own refusal, rendered by cli.main (#1403)
    except CONFIG_JSON_UNLOADABLE:
        return False
    return True


def _emit_role_divergence_compat_event() -> None:
    """Emit the ``role_divergence`` event as a back-compat shim.

    Pre-C3 this event fired at WARNING when ``leader_mode.detect_role``
    disagreed with this module. After C3 the two functions cannot
    disagree (leader_mode is now a wrapper around this module), so
    divergence is structurally impossible.

    N-2 fold from the pre-implementation review: keep emitting the
    event for one minor with ``deprecated: true`` data and at DEBUG
    level so external dashboards subscribing to the event continue to
    see it (avoiding a silent column-drop in 1.0). Drops in 1.2.
    """
    try:
        log_structured(
            logger,
            logging.DEBUG,
            event="role_divergence",
            data={
                "deprecated": True,
                "reason": "single detector (C3 of config_unification.md)",
            },
        )
    except Exception:
        pass


def migrate_persisted_model_file(role: Role) -> None:
    """Rename legacy ``active_llm_model.txt`` to role-suffixed form.

    Four pre-existing user states (per plan spec):
    - peer role → delete old file (peer doesn't own local model state)
    - solo role → rename to ``.solo.txt``
    - leader role → rename to ``.leader.txt``
    - default → ``detect_role``'s answer, ``solo`` since 2026-10-14 (the
      role is passed in; there is no separate "unclear" case)

    Fix #4 (R2 review): failures log at WARNING, not DEBUG. A real
    filesystem error during migration is operationally significant.
    Fix #5 (R2 review): checks ``new_path.exists()`` before rename so
    an existing role-specific file is never silently clobbered.

    Renames or deletes nothing while config.json does not load (D1, owner decision Q5): the role was then reached by
    falling past the file's own, so filing the model memory under it could be wrong. Checked here, not at a caller,
    so every path that migrates (role detection, ``llm_server``'s lazy first read) keeps the rule.
    """
    if not _config_json_loads():
        logger.info("role: legacy model-file migration skipped: config.json does not load")
        return
    try:
        from maxim.utils.paths import resolve_user_state

        old_path = resolve_user_state("util/active_llm_model.txt")
        if not old_path.is_file():
            return
        new_path = resolve_user_state(f"util/active_llm_model.{role}.txt")
        if role == "peer":
            old_path.unlink()
            logger.warning(
                "removed legacy active_llm_model.txt (peer role does not own model state): %s",
                old_path,
            )
            log_structured(
                logger,
                logging.WARNING,
                event="persisted_model_migrated",
                data={"old_path": str(old_path), "new_path": None, "role": role},
            )
            return
        # Fix #5: destination collision — preserve the newer role-specific
        # file, delete the legacy one, warn the operator.
        if new_path.exists():
            old_path.unlink()
            logger.warning(
                "legacy active_llm_model.txt coexisted with %s; removed legacy, preserved role-specific file",
                new_path,
            )
            log_structured(
                logger,
                logging.WARNING,
                event="persisted_model_migrated",
                data={
                    "old_path": str(old_path),
                    "new_path": str(new_path),
                    "role": role,
                    "collision": True,
                },
            )
            return
        old_path.replace(new_path)
        log_structured(
            logger,
            logging.INFO,
            event="persisted_model_migrated",
            data={
                "old_path": str(old_path),
                "new_path": str(new_path),
                "role": role,
            },
        )
    except Exception as e:
        # Fix #4: promote from debug → warning.
        logger.warning("persisted model migration failed: %s", e)
        try:
            log_structured(
                logger,
                logging.WARNING,
                event="persisted_model_migration_failed",
                data={"role": role, "error": f"{type(e).__name__}: {e}"},
            )
        except Exception:
            pass


__all__ = [
    "Role",
    "RoleSource",
    "apply_role",
    "detect_and_apply_role",
    "detect_role",
    "migrate_persisted_model_file",
]
