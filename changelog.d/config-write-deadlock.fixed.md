- **A config write no longer hangs on a machine with an unmigrated `peer.yml`, and the migration no longer
  overwrites a config written in the meantime.** A Python caller whose first config access was a write
  (`config_writer.mutate_config`, `set_field`, `save_leader`, `apply_cloud_setup` or `apply_mesh_setup`), on a
  machine with `peer.yml` and no `config.json`, waited forever. The writer took the config file lock, then read the
  config through `load_config`, whose one-time `peer.yml` migration took a second lock on the same file and waited
  for the first. The CLI was not affected: `maxim config set` and `maxim peer connect` read the config before they
  write. Separately, the migration checked for `config.json` outside the lock and then overwrote it, so two first
  accesses at once (two processes, or `maxim serve`'s first read beside a setup request) could lose a setting.
  - A config write now starts from the migration under its own lock: the migrated leader and the write land in one
    file. A config read writes the migration only if `config.json` is still absent once it holds the lock.
  - A nested take of the config lock (a config write or `load_config` reached during a config write) now raises
    `ConfigLockHeld` instead of hanging.
  - When the migration is owed but cannot be prepared (its API key cannot be written to the key file), a config write
    refuses with `PeerYmlMigrationUnavailable` and writes nothing, so it can no longer end the migration for good; a
    config read warns, writes nothing, and the next read or write tries again.
