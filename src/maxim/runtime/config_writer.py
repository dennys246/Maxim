"""Canonical writer for ``~/.config/maxim/config.json`` (C2 IM2 fold).

This module is the ONLY sanctioned writer surface for ``config.json``,
mirroring the ``mesh_setup.py`` discipline that ``write_mesh_config`` is
the only sanctioned writer for ``mesh.yml``. No check pins
``atomic_write_json`` against the config path itself; what CI enforces is
the caller gate below.

The IM2 caller gate in ``.github/workflows/test.yml`` enumerates the
sanctioned callers of ``write_config`` / ``write_migration_seed`` /
``_commit_locked`` / ``mutate_config`` / ``set_field`` / ``unset_field`` /
``save_leader`` / ``save_leader_key`` / ``downgrade_config`` / ``restore_preserved``: the operator-explicit config verbs
(``config_cli``, ``peer/cli``), the loader's peer.yml migration
(``write_migration_seed`` only), plus, test-side, each suite that exercises a real
``config set`` → ``load_config`` round trip. Test files are listed
individually rather than by a ``tests/`` wildcard so a new test-side
writer stays visible in review; a section whose round trip is only
simulated by hand-writing JSON would not catch the failure these
tests exist for (a value the writer emits and the loader drops). The
setup verbs (``apply_mesh_setup`` / ``apply_cloud_setup``) have their own
gate, listed the same way: the console's setup endpoints, ``maxim peer connect``
(``peer/cli``), plus each test that drives the real verb (#1411: a Console setup write must reach the
next router build in the same process).

Concurrency safety (I-5 fold from the pre-implementation two-lens
review):

- ``filelock.FileLock`` acquired BEFORE any disk read
- Re-read inside the lock (no caching across the lock boundary)
- Atomic write via :func:`maxim.utils.atomic_io.atomic_write_json`
- Lock released after the write completes
- Taken only through :func:`_config_file_lock`, which refuses a nested take in the same thread
  (``ConfigLockHeld``) instead of hanging; nothing under it reads through ``load_config`` (which
  refuses there) or writes a second time. The peer.yml migration is part of the locked write
  (``mutate_config`` starts from its seed; ``write_migration_seed`` writes it create-only).

The lock-acquire-after-read pattern would let a stale in-memory
dataclass from process A clobber process B's just-written field when
two ``maxim config set`` invocations race from two tmux panes. The
regression-guard pattern is the same as
``tests/integration/test_drain_state_concurrent.py``.
"""

from __future__ import annotations

import logging
import os
import json
import secrets
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from maxim.exceptions import ConfigLockHeld, ConfigurationError
from maxim.runtime.config_loader import (
    CONFIG_FORMAT_VERSION,
    _check_format_version,
    LaneTierConfig,
    LaneTierPlacement,
    MaximConfig,
    _walk_dot_path,
    config_field_paths,
    config_path,
    explicit_paths,
    explicit_paths_of,
    load_config,
)
from maxim.runtime.config_loader import (
    _config_lock_held,
    _config_lock_key,
    _config_locks_held,
    _refuse_under_config_lock,
    _mark_peer_yml_migrated,
    _peer_yml_migration_seed,
    _peer_yml_owed,
    _read_config_without_migration,
    _with_explicit,
)
from maxim.utils.atomic_io import atomic_write_json, atomic_write_secret
from maxim.utils.format_version import with_format_version

logger = logging.getLogger(__name__)


def _lock_path_for(target: Path) -> str:
    """Return the FileLock path for the config file: beside the name a write replaces (its directory's real path plus
    its own name, ``config_loader._config_lock_key``), so spellings through a symlinked directory share one lock file
    and one held-lock key, and a symlinked ``config.json``'s lock never lands in its target's directory."""
    return _config_lock_key(target) + ".lock"


@contextmanager
def _config_file_lock(target: Path) -> Iterator[None]:
    """Hold ``target``'s config file lock: the one way this module takes it.

    A nested take in the same thread raises :class:`ConfigLockHeld` instead of waiting: a second ``FileLock`` on the
    same path is a new descriptor, and on Unix its ``flock`` waits on the first forever (the peer.yml migration's
    write under ``mutate_config``'s lock hung that way). While held, ``load_config`` on ``target`` refuses too
    (``config_loader._config_lock_held``): its migration may write. Another thread or process waits as usual.
    """
    if _config_lock_held(target):
        _refuse_under_config_lock(
            target,
            f"config_writer: this thread already holds the lock on {target}; a second lock on it would wait on "
            "the first forever (a config write reached inside another config write)",
        )
    try:
        from filelock import FileLock
    except ImportError as e:
        raise ConfigurationError(
            "config_writer: filelock package is required for safe "
            "concurrent writes. Install via `pip install filelock`."
        ) from e
    held: set[str] = getattr(_config_locks_held, "paths", None) or set()
    _config_locks_held.paths = held
    key = _config_lock_key(target)
    with FileLock(_lock_path_for(target)):
        try:
            held.add(key)
            yield
        finally:
            held.discard(key)
            getattr(_config_locks_held, "refused", set()).discard(key)


def _commit_locked(
    target: Path,
    payload: dict[str, Any],
    *,
    carries_migration: bool,
    before_write: Callable[[], Path | None] | None = None,
    after_write: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """The one write of ``config.json`` under its held lock (every writer here goes through it).

    Refuses (:class:`ConfigLockHeld`) when a config read or write was refused under this lock: a broad handler may
    have swallowed that refusal and built this payload on a defaulted read. Refuses to CREATE the file while the
    peer.yml migration is owed unless the payload carries it (``carries_migration``): a write without the migrated
    leader would end the migration for good.

    ``before_write`` (a setup verb's key file) runs after every refusal, immediately before the config write, so a
    refused write writes nothing at all (validate before mutate). The file it returns is removed again when the config
    write itself fails, so a failed write changes nothing either. ``after_write`` runs once the write succeeded, still
    under the lock, with the payload written (the superseded key files, :func:`_staged_key_file`).
    """
    if _config_lock_key(target) in getattr(_config_locks_held, "refused", ()):
        raise ConfigLockHeld(
            f"config_writer: a config read or write was refused under the lock on {target} during this write; "
            "not writing a config that may have been built on its defaulted result"
        )
    if not carries_migration:
        _refuse_create_while_migration_owed(target)
    staged = before_write() if before_write is not None else None
    try:
        atomic_write_json(str(target), payload)
    except Exception:  # not BaseException: an interrupt may land after the rename, with the config naming the file
        if staged is not None:
            _discard_staged_key_file(staged)
        raise
    if after_write is not None:
        after_write(payload)


def _discard_staged_key_file(staged: Path) -> None:
    """Remove a key file staged for a config write that then failed: nothing names it."""
    try:
        staged.unlink(missing_ok=True)
    except OSError as e:
        logger.warning("config_writer: could not remove the unused key file %s (%s); remove it by hand", staged, e)


def _staged_key_file(
    directory: Path, stem: str, content: str
) -> tuple[Path, Callable[[], Path], Callable[[dict[str, Any]], None]]:
    """A NEW key file for a setup: ``(path, write, remove_superseded)``, for ``before_write`` / ``after_write``.

    Each setup writes its key to a name no earlier setup used (``<stem>.<random>``) and the config write points at it,
    so a refused or failed config write leaves the stored key, and the config that names it, as they were. After a
    successful write the same-stem files the new config no longer names are removed: never another stem, never a file
    any field of the new config still names (another lane may share it).
    """
    path = directory / f"{stem}.{secrets.token_hex(_TOKEN_HEX_DIGITS // 2)}"

    def write() -> Path:
        _write_secret_ref(path, content)
        return path

    def remove_superseded(payload: dict[str, Any]) -> None:
        named = _key_refs_named(payload)
        try:
            superseded = [
                old
                for old in directory.iterdir()
                if _is_setup_key_file(old.name, stem) and old != path and os.path.realpath(old) not in named
            ]
        except OSError as e:
            logger.warning("config_writer: could not list %s for superseded key files (%s)", directory, e)
            return
        for old in superseded:
            try:
                old.unlink()
            except OSError as e:
                logger.warning(
                    "config_writer: could not remove the superseded key file %s (%s); remove it by hand", old, e
                )

    return path, write, remove_superseded


LEADER_KEY_STEM = "mesh_leader_api_key"  # the leader key: Console mesh setup, `peer connect`, `peer key set`
_TOKEN_HEX_DIGITS = 16  # secrets.token_hex(8)


def _is_setup_key_file(name: str, stem: str) -> bool:
    """A key file a setup wrote: the bare ``stem`` (before staged names) or ``<stem>.<16 hex digits>``; never a user's
    ``<stem>.bak``."""
    if name == stem:
        return True
    suffix = name[len(stem) + 1 :] if name.startswith(stem + ".") else ""
    return len(suffix) == _TOKEN_HEX_DIGITS and all(c in "0123456789abcdef" for c in suffix)


def _key_refs_named(payload: Any) -> set[str]:
    """The real paths of every key file a config payload names (any ``*_ref`` string field, at any depth)."""
    named: set[str] = set()
    if isinstance(payload, dict):
        for k, v in payload.items():
            if k.endswith("_ref") and isinstance(v, str):
                named.add(os.path.realpath(os.path.expanduser(v)))
            else:
                named |= _key_refs_named(v)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            named |= _key_refs_named(item)
    return named


def _refuse_create_while_migration_owed(target: Path) -> None:
    """Raise when ``target`` does not exist yet and the peer.yml migration is owed into it: creating the file without
    the migrated leader would end the migration for good."""
    if _peer_yml_owed(target) is not None:
        raise ConfigurationError(
            f"config_writer: {target} does not exist yet and peer.yml is still to be migrated into it; "
            "write through mutate_config (`maxim config set`), which carries the migration"
        )


def _serialize_for_json(config: MaximConfig) -> dict[str, Any]:
    """Convert :class:`MaximConfig` to the JSON-serializable shape.

    ``dataclasses.asdict`` produces almost what we want, but
    :class:`LaneTierConfig`'s ``extra`` dict must remain a top-level
    sibling of the declared fields when round-tripped (otherwise a
    future-grown field would be lost). We inline ``extra`` here.

    **Post-implementation Architecture #4 fold:** the collision check
    moved into :class:`LaneTierConfig.__post_init__`. A malformed
    LaneTierConfig now cannot reach this writer at all — the
    constructor rejects it with ``ConfigurationError``. The defensive
    assertion below guards against the impossible case where the
    invariant is bypassed (e.g., via a hypothetical caller that
    constructs the dataclass without ``__post_init__`` running — not
    possible with frozen dataclasses, but cheap to document).
    """
    payload = asdict(config)
    # Inline lanes.<tier>.extra back into the tier dict
    lanes = payload.get("lanes", {})
    for tier_name in ("large", "medium", "small"):
        tier = lanes.get(tier_name, {})
        extras = tier.pop("extra", {}) or {}
        for k, v in extras.items():
            assert k not in tier, (
                f"config_writer: LaneTierConfig.__post_init__ should have "
                f"caught the collision on lanes.{tier_name}.extra[{k!r}] "
                f"at construction. Reached the writer — invariant bypassed."
            )
            tier[k] = v
        # lane_capability_placement_split.md 3b: inline each placement entry's
        # ``extra`` the same way, so a forward-grown placement field survives a
        # write/read round-trip instead of double-nesting under an "extra" key.
        for entry in tier.get("placement", []) or []:
            if not isinstance(entry, dict):
                continue
            entry_extras = entry.pop("extra", {}) or {}
            for k, v in entry_extras.items():
                assert k not in entry, (
                    f"config_writer: LaneTierPlacement.__post_init__ should have "
                    f"caught the collision on lanes.{tier_name}.placement extra[{k!r}]."
                )
                entry[k] = v
    return payload


def _serialize_sparse(config: MaximConfig, explicit: frozenset[str]) -> dict[str, Any]:
    """The JSON payload of exactly the ``explicit`` paths (format 1.2: a key present is the operator's choice).
    A lane tier's ``extra`` is inlined into its tier, as :func:`_serialize_for_json` does."""
    full = _serialize_for_json(config)
    out: dict[str, Any] = {}
    for field_path in sorted(explicit):
        parts = field_path.split(".")
        if parts[0] == "lanes" and len(parts) == 3 and parts[2] == "extra":
            extra = dict(getattr(getattr(config.lanes, parts[1]), "extra", {}) or {})
            if extra:
                out.setdefault("lanes", {}).setdefault(parts[1], {}).update(extra)
            continue
        value: Any = full
        for part in parts:
            value = value[part]
        if value is None:
            continue
        _set_path(out, field_path, value)
    return out


def write_config(
    config: MaximConfig,
    path: Path | None = None,
    *,
    explicit: frozenset[str],
) -> Path:
    """Atomically persist a :class:`MaximConfig` to ``config.json``.

    Holds ``filelock.FileLock`` for the duration of the write. The
    caller is responsible for having computed the *full* config they
    want persisted — use :func:`mutate_config` for the safe RMW path
    that re-reads under the lock. ``explicit`` (required: forgetting it must
    not silently fall back to "every field") names the paths the operator set;
    only those are written (format 1.2).

    Returns the path written.
    """
    target = path if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _write_payload(config, explicit)
    with _config_file_lock(target):
        _commit_locked(target, payload, carries_migration=False)

    # Long-lived processes (maxim serve) re-read config after setup writes —
    # without this the get_config singleton serves stale config to the next
    # in-process lane build (post-merge review Exec B2).
    from maxim.runtime.config_loader import invalidate_config_cache

    invalidate_config_cache()
    logger.info("config_writer: wrote %s", target)
    return target


def _write_payload(config: MaximConfig, explicit: frozenset[str]) -> dict[str, Any]:
    """The JSON :func:`write_config` writes for ``config``: its ``explicit`` paths, stamped with this build's
    ``_format_version``. Refuses an unknown path and a config loaded from a NEWER file (#974)."""
    unknown = set(explicit) - config_field_paths()
    if unknown:
        raise ConfigurationError(f"config_writer: explicit paths {sorted(unknown)} are not config leaf fields")
    payload = {"_format_version": config._format_version, **_serialize_sparse(config, frozenset(explicit))}
    # A config parsed from an OLDER (or same-version) file is this build's schema, so it is written at
    # this build's version: passing the old version through made the canonical stamp refuse once
    # CONFIG_FORMAT_VERSION moved (#856). A config parsed from a NEWER file lost the keys this build
    # tolerated; writing it would drop them silently and stamp the file down (#974), so that stays a
    # loud refusal.
    loaded_version = payload.pop("_format_version", None)
    if isinstance(loaded_version, str) and loaded_version:
        if _check_format_version({"_format_version": loaded_version})[1]:
            raise ConfigurationError(
                f"config_writer: this config was loaded from a newer config.json (_format_version "
                f"{loaded_version!r}; this build writes {CONFIG_FORMAT_VERSION}). Writing it would drop the "
                "settings this build does not know. Upgrade Maxim, or edit the file by hand (#974)."
            )
    # Post-implementation Architecture #1 fold: route _format_version
    # stamping through the canonical with_format_version helper.
    return with_format_version(payload, CONFIG_FORMAT_VERSION)


def write_migration_seed(target: Path) -> Path | None:
    """Write the peer.yml migration into ``target`` if it is still owed: the config READ's half of the migration
    (``config_loader._maybe_migrate_from_peer_yml``).

    Create-only: under the config file lock it checks again that ``target`` is absent and writes nothing otherwise,
    so a config another writer committed after the caller's check is never overwritten. Returns the path written,
    or None. Raises ``PeerYmlMigrationUnavailable`` when the migration cannot be prepared, and ``OSError`` when the
    write fails; either way nothing is written and the next read or write tries again.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with _config_file_lock(target):
        peer = _peer_yml_owed(target)
        if peer is None:
            return None
        config, explicit = _peer_yml_migration_seed(peer)
        _commit_locked(target, _write_payload(config, explicit), carries_migration=True)
    from maxim.runtime.config_loader import invalidate_config_cache

    invalidate_config_cache()
    _mark_peer_yml_migrated(target)
    return target


def _current_or_migration_seed(target: Path) -> tuple[MaximConfig, bool]:
    """The config a write under the held lock starts from, and whether it is the peer.yml migration's seed.

    When ``target`` is absent and the peer.yml migration is owed, the write starts from the migrated config, so the
    migrated leader and the write land in ONE file under this lock (writing the migration first and then this write
    took a second lock and hung; writing this write alone would end the migration for good). A migration that cannot
    be prepared refuses the write (``PeerYmlMigrationUnavailable``, owner decision 2026-12-30): nothing is written.
    """
    peer = _peer_yml_owed(target)
    if peer is None:
        return _read_config_without_migration(target), False
    config, explicit = _peer_yml_migration_seed(peer)
    return _with_explicit(config, explicit), True


def mutate_config(
    mutator: Callable[[MaximConfig], MaximConfig],
    path: Path | None = None,
    *,
    assigned: frozenset[str],
    removed: frozenset[str] | Callable[[MaximConfig], frozenset[str]] = frozenset(),
    before_write: Callable[[], Path | None] | None = None,
    after_write: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[MaximConfig, Path]:
    """Safely apply a mutation to ``config.json`` under the file lock.

    The mutator receives the freshly-read :class:`MaximConfig` (read
    INSIDE the lock — no in-memory cache across the lock boundary) and
    must return the new config to persist. This is the canonical
    read-modify-write pattern for the ``maxim config set`` verb and
    any future caller that needs to apply a delta atomically.

    Returns ``(new_config, path_written)``.

    Per I-5 fold from the pre-implementation review: lock-acquire
    happens BEFORE the read so a concurrent writer in another process
    can't slip a write between our read and our write.

    Format 1.2: the file keeps exactly the operator's choices. ``assigned`` (required) names the paths the
    mutator sets — each becomes explicit even when its value equals the current or default one (``maxim
    config set llm.n_ctx 8192`` pins 8192); ``removed`` the paths it returns to their default. The written
    set is the file's own explicit set (read by its version) plus ``assigned`` minus ``removed``. A mutator
    that changes a field it did not declare is refused: the change would be silently left out of the file.
    ``removed`` may be a function of the config read under the lock, for a caller whose removals depend on it.
    ``before_write`` runs once every refusal has passed, right before the write; ``after_write`` once it
    succeeded (:func:`_commit_locked`).
    """
    target = path if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    with _config_file_lock(target):
        # A NEWER file: this build would drop the settings it does not know and stamp the file down
        # (#974). Refuse, and name the explicit way out.
        _refuse_if_newer(_read_raw_config(target))
        current, migrated = _current_or_migration_seed(target)
        before = explicit_paths(current) or frozenset()
        dropped = removed(current) if callable(removed) else removed
        new = mutator(current)
        changed = {p for p in config_field_paths() if _walk_dot_path(new, p) != _walk_dot_path(current, p)}
        undeclared = changed - before - assigned - dropped
        if undeclared:
            raise ConfigurationError(
                f"config_writer: the mutation changed {sorted(undeclared)}, which it did not declare as assigned; "
                "the change would be left out of config.json"
            )
        explicit = frozenset(p for p in (before | assigned) - dropped if _walk_dot_path(new, p) is not None)
        payload = with_format_version(_serialize_sparse(new, explicit), CONFIG_FORMAT_VERSION)
        _commit_locked(target, payload, carries_migration=True, before_write=before_write, after_write=after_write)
        # The returned config resolves exactly as the file just written (replace() inside the mutator dropped it).
        new = _with_explicit(new, explicit)
    if migrated:
        _mark_peer_yml_migrated(target)

    # Same invalidation as write_config — mutate_config writes directly and
    # does NOT route through write_config (post-merge review Exec B2).
    from maxim.runtime.config_loader import invalidate_config_cache

    invalidate_config_cache()
    logger.info("config_writer: mutated %s", target)
    return new, target


# ─────────────────────────────────────────────────────────────────────────────
# A newer config.json after a downgrade (#974): refuse, then an explicit transition
# ─────────────────────────────────────────────────────────────────────────────

PRESERVED_FILENAME = "config.preserved.json"
_PRESERVED_FORMAT_VERSION = "1.0"
_PRESERVED_MAX_BYTES = 1_000_000  # the sidecar is read before anything is shown; bound it

# The settings whose restore cannot widen what an agent may do, where Maxim reads from or writes to,
# what it contacts, or what it may discard: tuning knobs only. EVERYTHING else -- every other field, any
# field a later build adds -- is security-relevant and flagged in the restore diff (fail safe, #974
# review). Deliberately OFF the list: `llm.backend` (pytorch is a different model-loading and code path),
# `memory.strategy` (changes what is forgotten), `data.budget_gb` (None lifts the disk cap).
# `llm.max_response_tokens` / `llm.deliberation_max_cycles` stay ON it: they scale per-turn cloud spend,
# but `cloud.session_budget_usd`, which bounds that spend, is flagged.
_NON_SECURITY_FIELDS = frozenset(
    {
        "llm.n_ctx",
        "llm.max_response_tokens",
        "llm.deliberation_max_cycles",
        "lanes.large.timeout_s",
        "lanes.medium.timeout_s",
        "lanes.small.timeout_s",
        "auto_spawn.timeout_s",
        "memory.k",
        "memory.retro_cutoff_us",
        "memory.retro_tau_us",
        "memory.s_base",
        "sim.aut_turn_timeout_s",
        "sim.drive_gate_enabled",
        "sim.aut_turn_wait_for_park",
        "sim.substrate_explore_bonus_weight",
    }
)


def safe_display(text: object, limit: int = 120) -> str:
    """``text`` made safe to print: control characters shown escaped (a crafted key or value cannot
    move the cursor, clear a line or add one) and the result truncated. For every name or value the
    #974 flow prints, in messages and logs alike."""
    raw = text if isinstance(text, str) else json.dumps(text, ensure_ascii=True, default=str)
    escaped = "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in raw)
    return escaped if len(escaped) <= limit else escaped[: limit - 3] + "..."


def is_security_relevant(field_path: str) -> bool:
    """Whether restoring ``field_path`` needs the operator's particular attention: everything except the
    explicit tuning knobs in ``_NON_SECURITY_FIELDS`` (fail safe: a field added later is flagged)."""
    return field_path not in _NON_SECURITY_FIELDS


def preserved_path(target: Path | None = None) -> Path:
    """The sidecar beside ``config.json`` that holds settings set aside by ``downgrade_config``."""
    return (target if target is not None else config_path()).with_name(PRESERVED_FILENAME)


def _read_raw_config(target: Path) -> dict[str, Any] | None:
    """The config file as raw JSON (None when absent or empty); the loader's own read would drop what
    this build does not know, which is exactly what #974 must see."""
    if not target.is_file():
        return None
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigurationError(f"config.json: invalid JSON at {target}: {e.msg}") from e
    return data if isinstance(data, dict) else None


def _is_newer(raw: dict[str, Any] | None) -> bool:
    return raw is not None and bool(_check_format_version(raw)[1])


def _refuse_if_newer(raw: dict[str, Any] | None) -> None:
    if not _is_newer(raw):
        return
    assert raw is not None
    from maxim.runtime.config_loader import unknown_config_entries

    names = sorted(unknown_config_entries(raw))
    shown = ", ".join(safe_display(n, 60) for n in names[:8]) + (" ..." if len(names) > 8 else "")
    raise ConfigurationError(
        f"config.json was written by a newer Maxim (_format_version {safe_display(raw.get('_format_version'), 20)}; "
        f"this build writes {CONFIG_FORMAT_VERSION}). Writing it would drop {len(names)} setting(s) this build does "
        f"not know ({shown}). Run `maxim config downgrade` to keep the settings this build knows and set the rest "
        "aside in config.preserved.json, or upgrade Maxim (#974)."
    )


def _read_preserved(sidecar: Path) -> dict[str, Any]:
    """The sidecar's content, size-capped (one bounded read) and shape-checked; an empty record when
    there is none."""
    empty: dict[str, Any] = {"_format_version": _PRESERVED_FORMAT_VERSION, "entries": {}}
    if not sidecar.exists():
        return empty
    if not sidecar.is_file():
        raise ConfigurationError(f"{sidecar.name} is not a regular file; move it aside")
    with open(sidecar, "rb") as fh:
        blob = fh.read(_PRESERVED_MAX_BYTES + 1)
    if len(blob) > _PRESERVED_MAX_BYTES:
        raise ConfigurationError(
            f"{sidecar.name} is too large (over {_PRESERVED_MAX_BYTES} bytes); refusing to read it"
        )
    try:
        data = json.loads(blob.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ConfigurationError(f"{sidecar.name}: not valid JSON ({type(e).__name__})") from e
    from maxim.utils.format_version import check_format_version

    if not isinstance(data, dict) or not isinstance(data.get("entries", {}), dict):
        raise ConfigurationError(f"{sidecar.name}: not a preserved-settings record")
    check_format_version(data, "config_preserved", log=logger)
    entries = {}
    for name, entry in data.get("entries", {}).items():
        if not isinstance(entry, dict) or "value" not in entry:
            raise ConfigurationError(f"{sidecar.name}: entry {safe_display(name, 60)} is malformed")
        entries[name] = entry
    return {**data, "entries": entries}


def _write_preserved(sidecar: Path, record: dict[str, Any]) -> None:
    from maxim.utils.atomic_io import atomic_write_text

    record = {**record, "_format_version": _PRESERVED_FORMAT_VERSION}
    # 0600 from creation: API-key REFERENCES and paths can be among the preserved settings.
    atomic_write_text(str(sidecar), json.dumps(record, indent=2, sort_keys=True), initial_mode=0o600)


@dataclass(frozen=True)
class DowngradeResult:
    """What ``downgrade_config`` did. Runtime-only (never persisted), so outside CC3."""

    config: Path
    sidecar: Path
    preserved: tuple[str, ...]


def downgrade_config(path: Path | None = None) -> DowngradeResult:
    """Rewrite a NEWER config.json for this build, setting aside what this build does not know (#974).

    Operator-explicit (``maxim config downgrade``). The settings this build knows are kept and written
    at this build's version; the others move to ``config.preserved.json`` (0600), which nothing reads
    for configuration. The sidecar is written BEFORE the config, so a failure never loses a setting.
    Refuses a file that is not newer: there is nothing to set aside.
    """
    import time

    from maxim.runtime.config_loader import unknown_config_entries

    target = path if path is not None else config_path()
    sidecar = preserved_path(target)
    with _config_file_lock(target):
        raw = _read_raw_config(target)
        if not _is_newer(raw):  # a future MAJOR raises inside: it cannot be downgraded, only upgraded to
            raise ConfigurationError(
                f"config.json is not from a newer Maxim (it matches this build's {CONFIG_FORMAT_VERSION} or is "
                "older): nothing to set aside"
            )
        assert raw is not None
        entries = unknown_config_entries(raw)
        record = _read_preserved(sidecar)
        source = str(raw.get("_format_version"))
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # Per-entry provenance, shown at restore: an entry from an older downgrade keeps ITS version and
        # time, so a stale value is visible as stale; a key preserved again takes the newer value.
        record["entries"] = {
            **record["entries"],
            **{p: {"value": v, "source_format_version": source, "preserved_at": stamp} for p, v in entries.items()},
        }
        _write_preserved(sidecar, record)

        # The newer file parses with its unknown keys tolerated and dropped (load_config refuses under the lock).
        kept = _read_config_without_migration(target)
        # A newer file is >= 1.2 (it is newer than this build), so its keys are the operator's choices.
        payload = with_format_version(_serialize_sparse(kept, explicit_paths_of(raw, kept)), CONFIG_FORMAT_VERSION)
        _commit_locked(target, payload, carries_migration=False)

    from maxim.runtime.config_loader import invalidate_config_cache

    invalidate_config_cache()
    logger.warning(
        "config_writer: downgraded %s; set aside %d setting(s) in %s: %s",
        target,
        len(entries),
        sidecar,
        ", ".join(safe_display(n, 60) for n in sorted(entries)),
    )
    if entries.get("llm.offline") is True:
        # The stated fail-open of #1315 §1A.6: a build that does not know llm.offline never engages the latch.
        logger.warning(
            "config_writer: llm.offline: true was set aside — this build does not know it and runs ONLINE; "
            "an offline deployment pins its Maxim version (restore with `maxim config restore` after upgrading)"
        )
    return DowngradeResult(config=target, sidecar=sidecar, preserved=tuple(sorted(entries)))


@dataclass(frozen=True)
class RestoreRow:
    """One preserved setting as the operator is shown it before a restore. Runtime-only, outside CC3."""

    path: str
    current: Any
    preserved: Any
    security_relevant: bool
    source_format_version: str
    preserved_at: str
    superseded: int = 0  # older set-aside values of this same field that this newer one replaces


def _preserved_sort_key(entry: dict[str, Any]) -> str:
    """Oldest-first ordering by the entry's ``preserved_at``; anything that is not an ISO-8601 UTC
    timestamp (missing, null, a planted string) sorts OLDEST, so it can never win a collision."""
    import re

    stamp = entry.get("preserved_at")
    return stamp if isinstance(stamp, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", stamp) else ""


def _without_fields(entry_path: str, value: Any, fields_to_drop: set[str]) -> Any:
    """``value`` (the value preserved at ``entry_path``) with the given dotted fields removed, and any
    section left empty by that removed too."""
    pruned = json.loads(json.dumps(value))
    prefix = entry_path + "."
    for field_path in fields_to_drop:
        if not field_path.startswith(prefix) or not isinstance(pruned, dict):
            continue
        parts = field_path[len(prefix) :].split(".")
        trail = [pruned]
        for part in parts[:-1]:
            nxt = trail[-1].get(part)
            if not isinstance(nxt, dict):
                break
            trail.append(nxt)
        else:
            trail[-1].pop(parts[-1], None)
            for depth in range(len(trail) - 1, 0, -1):  # drop sections the removal emptied
                if not trail[depth]:
                    trail[depth - 1].pop(parts[depth - 1], None)
    return pruned


def _set_path(data: dict[str, Any], field_path: str, value: Any) -> None:
    node = data
    parts = field_path.split(".")
    for part in parts[:-1]:
        child = node.get(part)
        node[part] = child = dict(child) if isinstance(child, dict) else {}
        node = child
    node[parts[-1]] = value


def _get_path(data: dict[str, Any], field_path: str) -> Any:
    node: Any = data
    for part in field_path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _flatten_to_fields(path: str, value: Any, leaves: frozenset[str], out: dict[str, Any]) -> None:
    """Split a preserved value into one entry per schema field: a whole section (``tools``,
    ``console``, ``lanes.large``) is never restored wholesale, so every field is merged and SHOWN on its
    own (#974 review: a wholesale section silently reset the fields it lacked). A key the schema does not
    know stays under its own path. Paths are dot-joined, so a key containing a dot is ambiguous with a
    nested one; either way the result is validated and flagged like any other field."""
    prefix = path + "."
    if isinstance(value, dict) and path not in leaves and any(leaf.startswith(prefix) for leaf in leaves):
        for key, sub in value.items():
            _flatten_to_fields(prefix + str(key), sub, leaves, out)
    else:
        out[path] = value


def restore_preserved(path: Path | None = None, *, confirm: Callable[[list[RestoreRow]], bool]) -> list[str]:
    """Bring back settings ``downgrade_config`` set aside, once THIS build knows them (#974).

    Preserved values are split into one entry per schema field and merged field by field, never a
    whole section at a time. Only fields the current schema knows are candidates; the merged config is
    re-validated by the same strict parser as any config.json (a bad value refuses the whole restore).
    ``confirm`` is shown every candidate: current value, preserved value, whether it is security-relevant
    (fail safe), and the version and time it was set aside. Nothing is written unless it returns True.
    Fields this build still does not know stay in the sidecar. Returns the paths restored.

    This is an API, like editing config.json directly; the CLI is what asks a person (it needs an
    interactive terminal and has no flag to skip the question).
    """
    from maxim.runtime.config_loader import _parse_config_dict, config_field_paths

    target = path if path is not None else config_path()
    sidecar = preserved_path(target)
    # A lane tier's `extra` is stored INLINE in the tier on disk, so it is not a restorable leaf; a
    # preserved unknown lane field stays set aside (#974 review).
    leaves = frozenset(p for p in config_field_paths() if not (p.startswith("lanes.") and p.endswith(".extra")))
    with _config_file_lock(target):
        record = _read_preserved(sidecar)
        fields: dict[str, dict[str, Any]] = {}
        superseded: dict[str, int] = {}
        entry_fields: dict[str, set[str]] = {}  # each ORIGINAL sidecar entry -> the fields it holds
        # Oldest first, so when two set-aside values land on one field (a section from one downgrade, a
        # field from a later one) the NEWEST wins, and the row says how many it replaced (#974 review).
        for entry_path, entry in sorted(record["entries"].items(), key=lambda kv: _preserved_sort_key(kv[1])):
            flat: dict[str, Any] = {}
            _flatten_to_fields(entry_path, entry["value"], leaves, flat)
            entry_fields[entry_path] = set(flat)
            for field_path, value in flat.items():
                if field_path in fields:
                    superseded[field_path] = superseded.get(field_path, 0) + 1
                fields[field_path] = {**entry, "value": value}
        raw = _read_raw_config(target) or {}
        _refuse_if_newer(raw)
        # What is IN EFFECT now (defaults included), not just what the file spells out: an absent
        # `console.sandbox` is `false`, and the diff must say so.
        # JSON-normalized, so a tuple-typed field compares equal to the list the sidecar holds.
        current_cfg = _parse_config_dict({**raw, "_format_version": CONFIG_FORMAT_VERSION})
        in_effect = json.loads(json.dumps(_serialize_for_json(current_cfg), default=str))
        # The current file's own choices (read by its version). A preserved value is "in effect" only when the
        # operator has chosen that same value: one equal to the default but not chosen is restorable, so the
        # restore pins it (format 1.2).
        current_explicit = explicit_paths_of(raw, current_cfg) if raw else frozenset()
        candidates = {p: e for p, e in fields.items() if p in leaves}
        restorable = {
            p: e for p, e in candidates.items() if p not in current_explicit or _get_path(in_effect, p) != e["value"]
        }
        # Already in effect: nothing to ask about. They are dropped from the sidecar only as part of a
        # CONFIRMED restore; with nothing to restore, the sidecar is left exactly as it is (the operator
        # never saw its contents, so nothing in it may be discarded).
        unchanged = set(candidates) - set(restorable)
        if not restorable:
            return []
        merged = json.loads(json.dumps(raw))  # a deep copy; the current file is never mutated
        for field_path, entry in restorable.items():
            _set_path(merged, field_path, entry["value"])
        merged["_format_version"] = CONFIG_FORMAT_VERSION
        parsed = _parse_config_dict(merged)  # the same validation as any config.json; raises on a bad value

        rows = [
            RestoreRow(
                path=p,
                current=_get_path(in_effect, p),
                preserved=e["value"],
                security_relevant=is_security_relevant(p),
                source_format_version=str(e.get("source_format_version", "?")),
                preserved_at=str(e.get("preserved_at", "?")),
                superseded=superseded.get(p, 0),
            )
            for p, e in sorted(restorable.items())
        ]
        _refuse_create_while_migration_owed(target)  # before the question, so a yes is never refused after it
        if not confirm(rows):
            return []
        payload = with_format_version(
            _serialize_sparse(parsed, current_explicit | frozenset(restorable)), CONFIG_FORMAT_VERSION
        )
        _commit_locked(target, payload, carries_migration=False)
        # An original entry leaves the sidecar only when EVERY field it holds was restored or is already
        # in effect; otherwise it stays in its original form, so no value is discarded unseen (an older
        # value of a field this build does not know included). Fields it holds that are now in effect
        # are simply not asked about next time.
        settled = set(restorable) | unchanged
        remaining = {}
        for key, entry in record["entries"].items():
            held = entry_fields.get(key, set())
            if held <= settled:
                continue
            # Kept for its still-unknown keys, with every SETTLED field pruned out of it: a value already
            # restored (or superseded by one that was, and counted in that row) must never be offered
            # again over a later operator choice (#974 review).
            remaining[key] = {**entry, "value": _without_fields(key, entry["value"], held & settled)}
        if remaining:
            _write_preserved(sidecar, {**record, "entries": remaining})
        else:
            sidecar.unlink()

    from maxim.runtime.config_loader import invalidate_config_cache

    invalidate_config_cache()
    logger.warning(
        "config_writer: restored %d preserved setting(s) into %s: %s",
        len(rows),
        target,
        ", ".join(safe_display(r.path, 60) for r in rows),
    )
    return [r.path for r in rows]


def set_field(
    field_path: str,
    value: Any,
    path: Path | None = None,
) -> tuple[MaximConfig, Path]:
    """Set a single field by dot-path and persist.

    Coerces string values to the schema-correct type per the same
    dispatch the env-var path uses (`_coerce_for_field`). Validates
    the resulting dataclass shape.

    Raises :class:`ConfigurationError` on unknown field path, type
    mismatch, range violation, enum miss, or invalid api_key_ref.
    """
    from maxim.runtime.config_loader import SETTABLE_FIELDS, _coerce_for_field

    if field_path not in SETTABLE_FIELDS:
        raise ConfigurationError(
            f"config_writer: unknown field path {field_path!r}. Valid paths: {sorted(SETTABLE_FIELDS)}"
        )

    # Coerce string-input values via the same dispatch the env-var
    # path uses, so CLI input ("4") gets converted to int 4. Non-string
    # callers (Python API) can pass typed values directly; we skip
    # coercion for those.
    if value is None:  # null = unset: the field goes back to its default and out of the file
        return unset_field(field_path, path=path)
    if isinstance(value, str):
        coerced = _coerce_for_field(value, field_path)
    else:
        coerced = value

    def mutator(current: MaximConfig) -> MaximConfig:
        return _apply_field_to_config(current, field_path, coerced)

    return mutate_config(mutator, path=path, assigned=frozenset({field_path}))


def unset_field(field_path: str, path: Path | None = None) -> tuple[MaximConfig, Path]:
    """Return a field to its schema default and drop it from config.json (``maxim config unset``)."""
    from maxim.runtime.config_loader import SETTABLE_FIELDS

    if field_path not in SETTABLE_FIELDS:
        raise ConfigurationError(
            f"config_writer: unknown field path {field_path!r}. Valid paths: {sorted(SETTABLE_FIELDS)}"
        )
    default = _walk_dot_path(MaximConfig(), field_path)

    def mutator(current: MaximConfig) -> MaximConfig:
        return _apply_field_to_config(current, field_path, default)

    return mutate_config(mutator, path=path, assigned=frozenset(), removed=frozenset({field_path}))


def apply_mesh_setup(
    leader_url: str,
    api_key: str,
    *,
    remote_model: str | None = None,
    path: Path | None = None,
) -> tuple[Path, Path]:
    """Console SETUP seam helper — connect this box to a leader as a peer.

    Writes a resolvable large-tier PEER placement (``role=peer`` +
    ``lanes.large.{remote_url, remote_api_key_ref[, remote_model]}``) so
    ``resolve_setting`` / ``derive_placement`` read it back as a remote large
    lane. The API key lands as a **ref**: it is written to a mode-0600 file via
    :func:`atomic_write_secret` and only that file PATH is stored in config —
    never the inline key (which ``_validate_api_key_ref`` rejects at load time).

    This is a thin convenience over the sanctioned single-writer path: the config
    fields are applied atomically through :func:`mutate_config` (one RMW under the
    file lock). The app must NOT hand-assemble the nested lane dict or know the
    ``remote_api_key_ref`` rules — that is what this helper is for.

    The write is :func:`save_leader`'s, which also clears an earlier cloud choice.

    Args:
        leader_url: the leader's inference URL (e.g. ``https://maxim.example.com``).
        api_key: the raw key to store as a ref (written to a 0600 file, not config).
        remote_model: optional served-model name to request from the leader.
        path: config.json path override (tests). Secrets land next to it.

    Returns ``(secret_path, config_path_written)``.
    """
    if not leader_url:
        raise ConfigurationError("apply_mesh_setup: leader_url is required")
    if not api_key:
        raise ConfigurationError("apply_mesh_setup: api_key is required")

    target = path if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    secret_path, write, remove_superseded = _staged_key_file(target.parent, LEADER_KEY_STEM, api_key)
    written = save_leader(
        leader_url, str(secret_path), remote_model, path=path, before_write=write, after_write=remove_superseded
    )
    return secret_path, written


def _choices_a_leader_replaces(current: MaximConfig) -> frozenset[str]:
    """The saved settings that would keep text away from a leader chosen now: the large lane's placement, any
    ``llm.profile`` (a cloud one outranks ``remote_url``, and ``lane_backends._apply_local_llm_override`` puts a local
    one first, #2075, owner decision 2026-12-30), and with a cloud model the ``cloud.enabled=true`` that opened it. An
    explicit ``cloud.enabled=false`` is the operator's off-switch and stays."""
    from maxim.models.language.config import profile_cloud_flag

    paths = {"lanes.large.placement"}
    profile = current.llm.profile
    cloud_profile = profile is not None and profile != "" and profile_cloud_flag(profile) is True
    if profile:
        paths.add("llm.profile")
    if current.cloud.enabled and (cloud_profile or any(p.origin == "cloud" for p in current.lanes.large.placement)):
        paths.add("cloud.enabled")
    return frozenset(paths)


def save_leader(
    leader_url: str,
    key_ref: str,
    remote_model: str | None = None,
    *,
    path: Path | None = None,
    before_write: Callable[[], Path | None] | None = None,
    after_write: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Point the large lane at a leader, in one atomic write; returns the config path.

    The one writer behind the console's mesh setup and ``maxim peer connect``. A saved placement outranks
    ``remote_url``, so a leader chosen after a cloud setup was ignored and text kept going to the cloud provider: the
    same write clears what outranks it (:func:`_choices_a_leader_replaces`). With no ``remote_model``, a model saved
    for another leader is cleared too: calls to the new one asked for the old one's model (#2078). The same leader
    chosen again, to paste a new key, keeps its model. ``before_write`` / ``after_write`` stage the key file
    (:func:`_staged_key_file`)."""

    def replaced(current: MaximConfig) -> frozenset[str]:
        from maxim.peer.config import same_leader_url

        paths = set(_choices_a_leader_replaces(current))
        # The leader, not the spelling: ``peer connect`` saves ``<url>/v1``, the Console the URL as typed (review).
        if not remote_model and not same_leader_url(current.lanes.large.remote_url, leader_url):
            paths.add("lanes.large.remote_model")
        return frozenset(paths)

    def mutator(current: MaximConfig) -> MaximConfig:
        new = _apply_field_to_config(current, "role", "peer")
        for field_path in replaced(current):
            new = _apply_field_to_config(new, field_path, _walk_dot_path(MaximConfig(), field_path))
        new = _apply_field_to_config(new, "lanes.large.remote_url", leader_url)
        new = _apply_field_to_config(new, "lanes.large.remote_api_key_ref", key_ref)
        if remote_model:
            new = _apply_field_to_config(new, "lanes.large.remote_model", remote_model)
        return new

    assigned = {"role", "lanes.large.remote_url", "lanes.large.remote_api_key_ref"}
    if remote_model:
        assigned.add("lanes.large.remote_model")
    return mutate_config(
        mutator,
        path=path,
        assigned=frozenset(assigned),
        removed=replaced,
        before_write=before_write,
        after_write=after_write,
    )[1]


def save_leader_key(key: str, *, ref: str, leader_url: str, path: Path | None = None) -> Path:
    """Point the config field ``ref`` (a dot path) at a NEW key file holding ``key`` (``maxim peer key set``), in one
    atomic write; returns the key file. Staged like the setup verbs (:func:`_staged_key_file`), so a refused or failed
    write changes nothing. Refuses with :class:`~maxim.exceptions.PeerConfigMismatch` unless the config read under
    the lock routes the large lane to ``leader_url``.
    """
    from maxim.exceptions import PeerConfigMismatch
    from maxim.peer.config import same_leader_url

    target = path if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    secret_path, write, remove_superseded = _staged_key_file(target.parent, LEADER_KEY_STEM, key.strip())

    def mutator(current: MaximConfig) -> MaximConfig:
        configured = current.lanes.large.remote_url
        if not same_leader_url(configured, leader_url):
            raise PeerConfigMismatch(
                f"config.json's large lane names {configured or 'no leader'}, peer.yml names {leader_url}; "
                "nothing was changed."
            )
        return _apply_field_to_config(current, ref, str(secret_path))

    mutate_config(
        mutator,
        path=path,
        assigned=frozenset({ref}),
        before_write=write,
        after_write=remove_superseded,
    )
    return secret_path


def _write_secret_ref(secret_path: Path, key: str) -> Path:
    """Write ``key`` to ``secret_path`` as a mode-0600 file and return the path.

    Since the 2026-09-04 console-auth review fold, ``atomic_write_secret``
    itself guarantees 0600 from fd creation on fresh files (``initial_mode``) —
    the umask-tighten + chmod here predate that fix and stay as harmless
    belt-and-suspenders (the peer.yml→config migration's pattern,
    config_unification C4); do NOT copy this shape into new callers, the
    writer alone now suffices. The stored ref is always the file PATH; the
    inline key never touches config.json.
    """
    _prev_umask = os.umask(0o077)
    try:
        atomic_write_secret(str(secret_path), key)
        os.chmod(str(secret_path), 0o600)
    finally:
        os.umask(_prev_umask)
    return secret_path


def apply_cloud_setup(
    provider: str,
    profile: str,
    api_key: str,
    *,
    session_budget_usd: float | None = None,
    path: Path | None = None,
) -> tuple[Path, Path]:
    """Console SETUP seam helper — configure a cloud provider as the large lane.

    Writes a resolvable large-tier **CLOUD placement** (``lanes.large.placement``
    = one ``cloud`` entry carrying ``model=<profile>`` + ``api_key_ref``) plus
    ``cloud.enabled=true``, a non-zero ``cloud.max_lanes`` (so the cloud gate
    admits the lane), ``llm.enabled=true``, and the session budget. The key lands as a **ref** (0600
    file), never inline — the placement's ``api_key_ref`` is resolved into the
    provider env var at lane-build time (the two-site injection fix in
    ``lane_backends`` makes a cloud-profile placement actually reach the backend).

    Mirrors :func:`apply_mesh_setup`: one atomic RMW through :func:`mutate_config`,
    the app never hand-assembles the placement dict or knows the ref rules.

    Args:
        provider: provider label (e.g. ``anthropic``) — used only to name the
            secret file so multiple providers don't collide.
        profile: the cloud model profile to run (e.g. ``claude-sonnet``).
        api_key: the raw provider key to store as a ref.
        session_budget_usd: optional cap per session (not per month), above 0 → ``cloud.session_budget_usd``.
        path: config.json path override (tests). Secrets land next to it.

    Returns ``(secret_path, config_path_written)``.
    """
    from dataclasses import replace

    if not provider:
        raise ConfigurationError("apply_cloud_setup: provider is required")
    if not profile:
        raise ConfigurationError("apply_cloud_setup: profile is required")
    if not api_key:
        raise ConfigurationError("apply_cloud_setup: api_key is required")
    if session_budget_usd is not None and not 0 < session_budget_usd < float("inf"):
        # A cap of 0 means "no cap" to the router; a cleared or zero form field must not remove it (#2043).
        raise ConfigurationError("The cloud budget must be above 0 USD (5 is the default); 0 would mean no cap")

    target = path if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Sanitize the provider label for the filename (never trust it as a path).
    safe_provider = "".join(c for c in provider if c.isalnum() or c in ("-", "_")) or "cloud"
    secret_path, write, remove_superseded = _staged_key_file(target.parent, f"cloud_{safe_provider}_api_key", api_key)

    def mutator(current: MaximConfig) -> MaximConfig:
        placement = LaneTierPlacement(origin="cloud", model=profile, api_key_ref=str(secret_path))
        large = replace(current.lanes.large, placement=(placement,))
        lanes = replace(current.lanes, large=large)
        cloud_kwargs: dict[str, Any] = {"enabled": True, "max_lanes": max(1, current.cloud.max_lanes)}
        if session_budget_usd is not None:
            cloud_kwargs["session_budget_usd"] = float(session_budget_usd)
        cloud = replace(current.cloud, **cloud_kwargs)
        # Setting up a model is the choice to run one: the llm.json template's ``enabled: false`` must not undo it.
        new = replace(current, lanes=lanes, cloud=cloud, llm=replace(current.llm, enabled=True))
        for field_path in _choices_a_cloud_setup_replaces(current):
            new = _apply_field_to_config(new, field_path, _walk_dot_path(MaximConfig(), field_path))
        return new

    assigned = {"lanes.large.placement", "cloud.enabled", "cloud.max_lanes", "llm.enabled"}
    if session_budget_usd is not None:
        assigned.add("cloud.session_budget_usd")
    _, written = mutate_config(
        mutator,
        path=path,
        assigned=frozenset(assigned),
        removed=_choices_a_cloud_setup_replaces,
        before_write=write,
        after_write=remove_superseded,
    )
    return secret_path, written


def _choices_a_cloud_setup_replaces(current: MaximConfig) -> frozenset[str]:
    """A local ``llm.profile``: ``lane_backends._apply_local_llm_override`` puts it in front of the cloud placement, so
    the model set up last did not answer (#2075). A cloud one stays: it never replaces a placement. A remembered
    ``--llm`` model is not cleared: like a leader's, a saved placement outranks it
    (``lane_backends._restore_persisted_profile``)."""
    from maxim.models.language.config import profile_cloud_flag

    profile = current.llm.profile
    return frozenset({"llm.profile"}) if profile and profile_cloud_flag(profile) is not True else frozenset()


def placement_resolvable(tier: str = "large") -> tuple[bool, str, str]:
    """Is ``tier``'s LLM placement resolvable right now? The SETUP read-side.

    The counterpart to :func:`apply_mesh_setup` / :func:`apply_cloud_setup`:
    those WRITE a placement, this asks whether one is in place — so a caller
    (the Reachy bootstrap, the console's setup wizard, a first-run check) can
    branch on "is this box configured to think yet?" **without knowing config
    vocabulary**. Before this helper, callers had to reach for
    ``resolve_setting('lanes.large.remote_url')`` and friends and re-implement
    the local/mesh/cloud precedence by hand — leaking exactly the schema
    knowledge the SETUP seam exists to hide.

    Resolution mirrors the runtime's own order: an explicit ``placement`` wins;
    otherwise the legacy ``remote_url`` (mesh) / cloud-profile fields are
    classified the way ``derive_placement`` does; otherwise a local profile.

    Returns ``(resolvable, kind, detail)`` where ``kind`` is one of
    ``"mesh"`` / ``"cloud"`` / ``"local"`` / ``"none"`` and ``detail`` is a
    human-readable, UI-safe summary (never contains a key — only refs/URLs).
    Never raises: an unreadable config answers ``(False, "none", <why>)``.
    """
    if tier not in ("large", "medium", "small"):
        return False, "none", f"unknown tier {tier!r} (expected large/medium/small)"
    try:
        cfg = load_config()
    except Exception as e:  # malformed config.json — answer, don't explode
        return False, "none", f"config could not be loaded: {type(e).__name__}: {e}"

    lane = getattr(cfg.lanes, tier, None)
    if lane is None:
        return False, "none", f"unknown tier {tier!r} (expected large/medium/small)"

    from maxim.models.language.config import cloud_switch, profile_cloud_flag

    # Fields resolved through `resolve_setting` so the ENV layer of the canonical CLI > env > config.json > default
    # chain counts. Reading config.json alone would answer "none" on a box configured via
    # MAXIM_LANE_LARGE_REMOTE_URL / MAXIM_LLM_PROFILE (the peer-migration and every documented env setup), pushing a
    # working operator back through the setup wizard (review finding).
    def _resolved(field_path: str, fallback: Any = None) -> Any:
        try:
            from maxim.runtime.config_loader import resolve_setting

            result = resolve_setting(field_path)
            return result[0] if isinstance(result, tuple) else result
        except Exception:
            return fallback

    placement = getattr(lane, "placement", ()) or ()
    remote_url = _resolved(f"lanes.{tier}.remote_url", getattr(lane, "remote_url", None))
    profile = _resolved("llm.profile", getattr(cfg.llm, "profile", None))
    cloud_profile = bool(profile) and profile_cloud_flag(profile) is True

    # 0. A local profile (--llm, MAXIM_LLM_PROFILE, llm.profile) goes before the large lane's saved placement or
    # leader: `lane_backends._apply_local_llm_override`. Answering from the saved lane named a model that does not run
    # (#2075).
    if tier == "large" and profile and not cloud_profile and (placement or remote_url):
        return True, "local", f"local profile {profile}, chosen over the saved large lane"

    # 1. Explicit placement wins (the authoritative carrier).
    if placement:
        primary = placement[0]
        origin = str(getattr(primary, "origin", "") or "")
        model = getattr(primary, "model", None)
        url = getattr(primary, "remote_url", None) or getattr(primary, "url", None)
        if origin == "peer":
            return (bool(url), "mesh", f"peer placement → {url}" if url else "peer placement missing a url")
        if origin == "cloud":
            if cloud_switch() is False:
                return False, "cloud", "cloud placement saved, but cloud.enabled is off"
            ok = bool(model or url)
            return ok, "cloud", f"cloud placement → {model or url}" if ok else "cloud placement missing model/url"
        if origin == "local":
            return (bool(model), "local", f"local placement → {model}" if model else "local placement missing a model")
        return False, "none", f"placement has an unrecognized origin {origin!r}"

    # 2. Legacy fields. A cloud profile is classed by its backend, not by the switch: with the switch off it cannot
    # run, as the placement branch answers (#2046).
    if remote_url:
        return True, "mesh", f"remote lane → {remote_url}"
    if cloud_profile:
        if cloud_switch() is False:
            return False, "cloud", f"cloud profile {profile} saved, but cloud.enabled is off"
        return True, "cloud", f"cloud profile {profile}"
    if profile:
        return True, "local", f"local profile {profile}"
    return False, "none", "no placement, remote_url, or llm.profile configured"


def _apply_field_to_config(
    config: MaximConfig,
    field_path: str,
    value: Any,
) -> MaximConfig:
    """Return a new :class:`MaximConfig` with ``field_path`` set to ``value``.

    Walks the dot path via dataclasses.replace, rebuilding the
    intermediate frozen dataclasses as needed.
    """
    from dataclasses import replace

    parts = field_path.split(".")
    if len(parts) == 1:
        return replace(config, **{parts[0]: value})

    # Walk down to the leaf parent
    section_name = parts[0]
    section = getattr(config, section_name)
    new_section = _apply_field_to_section(section, parts[1:], value, section_name)
    return replace(config, **{section_name: new_section})


def _apply_field_to_section(
    section: Any,
    remaining_parts: list[str],
    value: Any,
    section_path: str,
) -> Any:
    """Recursively apply a field assignment to a nested section."""
    from dataclasses import replace

    if len(remaining_parts) == 1:
        # Special-case LaneTierConfig: a string passed for
        # remote_api_key_ref must pass the load-time validation that
        # rejects inline strings (cross-confirmed I-3/IM3 fold).
        if (
            isinstance(section, LaneTierConfig)
            and remaining_parts[0] == "remote_api_key_ref"
            and isinstance(value, str)
        ):
            from maxim.runtime.config_loader import _validate_api_key_ref

            value = _validate_api_key_ref(value, f"{section_path}.remote_api_key_ref")
        return replace(section, **{remaining_parts[0]: value})

    next_section_name = remaining_parts[0]
    next_section = getattr(section, next_section_name)
    new_next = _apply_field_to_section(
        next_section,
        remaining_parts[1:],
        value,
        f"{section_path}.{next_section_name}",
    )
    return replace(section, **{next_section_name: new_next})


__all__ = [
    "mutate_config",
    "set_field",
    "write_config",
]
