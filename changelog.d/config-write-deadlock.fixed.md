- **A config write no longer hangs on a machine with an unmigrated `peer.yml`, and the migration no longer
  overwrites a config written in the meantime.** A Python caller whose first config access was a write
  (`config_writer.mutate_config`, `set_field`, `save_leader`, `apply_cloud_setup` or `apply_mesh_setup`), on a
  machine with `peer.yml` and no `config.json`, waited forever. The writer took the config file lock, then read the
  config through `load_config`, whose one-time `peer.yml` migration took a second lock on the same file and waited
  for the first. `maxim config set` hung the same way when `MAXIM_ROLE` was exported (otherwise role detection read
  the config, and so migrated, before the write). Separately, the migration checked for `config.json` outside the lock and then overwrote it, so two first
  accesses at once (two processes, or `maxim serve`'s first read beside a setup request) could lose a setting.
  - A config write now starts from the migration under its own lock: the migrated leader and the write land in one
    file. A config read writes the migration only if `config.json` is still absent once it holds the lock.
  - A nested take of the config lock (a config write, `load_config`, `get_config` or `resolve_setting` reached during
    a config write, through a symlinked config directory too) now raises `ConfigLockHeld` instead of hanging. It
    is not a `ConfigurationError`, so no handler that falls past a malformed config turns it into a default, and a
    write whose code swallowed it refuses to commit.
  - `maxim config edit` on a machine with an unmigrated `peer.yml` creates `config.json` with the migration instead of
    an empty skeleton that ended it for good, and `config_writer.write_config` refuses to create the file while the
    migration is owed (so does `restore_preserved`).
  - When the migration is owed but cannot be prepared (`peer.yml` exists but cannot be read, or its API key cannot be
    written to the key file), every config write refuses with `PeerYmlMigrationUnavailable` (the CLI prints its fix)
    and writes nothing, the Console's mesh and cloud setup included, so it can no longer end the migration for good;
    a config read warns, writes nothing, and the next read or write tries again.
  - The Console's mesh and cloud setup and `maxim peer connect` now run every refusal check before they write any
    file, so a refused setup writes nothing (`peer connect` also writes peer.yml after config.json), and
    `peer connect` prints a refusal instead of a traceback.
  - A refused or failed setup no longer changes the stored key. The Console's mesh and cloud setup, `maxim peer
    connect` and `maxim peer key set` write each key to a new key file and point config at it in the same write; the
    file it replaces is removed only once that write succeeded. `maxim peer connect` and `peer key set` exit 2 on a
    refused config write (or, for `key set`, an unreadable peer.yml) and 1, with the fix, when the config write failed
    or the mesh-key file could not be updated. A peer.yml is read as UTF-8 on every platform.
