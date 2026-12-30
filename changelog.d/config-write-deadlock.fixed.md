- **A config write no longer hangs on a machine with an unmigrated `peer.yml`.** A Python caller whose first config
  access was a write (`config_writer.mutate_config`, `set_field`, `save_leader`, `apply_cloud_setup` or
  `apply_mesh_setup`), on a machine with `peer.yml` and no `config.json`, waited forever. The writer took the config
  file lock, then read the config through `load_config`, whose one-time `peer.yml` migration took a second lock on
  the same file and waited for the first. The migration now runs before the writer takes its lock, and the reads
  under the lock (`mutate_config`, `downgrade_config`) never migrate. The CLI was not affected: `maxim config set` and
  `maxim peer connect` read the config before they write, so their migration already ran outside the lock.
