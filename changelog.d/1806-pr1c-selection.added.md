- **`maxim --device <name>` connects exactly one robots.yaml entry, or refuses** (#1806 PR 1c, experimental). The
  name must match an entry exactly (no fallback to the primary). `$MAXIM_DEVICE` does the same when no robot flag is
  typed; typed flags always beat it, and the startup log says which source chose the robot.
  - `--device` together with `--robot`/`--robot-name` is refused, whatever the values.
  - An entry without `hardware_id:` needs `--unpinned` with `--device`/`$MAXIM_DEVICE`, in any robots.yaml. An
    unpinned entry with no `host:`, `hostname:` or `config.robot_name` is refused even then: it would be dialled at a
    guessed `<name>.local` that could be a different robot.
  - A mode switch that re-launches Maxim keeps `--device` and a typed `--unpinned`; a robot named only by
    `$MAXIM_DEVICE` is re-resolved by the new process from the same environment.
  - Each refusal exits 2 (`DeviceSelectionRefused`) with a fix hint, before anything is dialled.
- **A pinned reconnect that comes back without its camera or microphone ends the run** (#1806 PR 1c, owner decision
  D19): when the reconnect connects but the robot's media comes back without a stream the run had, the run stops its
  motion and exits 2 (`DeviceMediaUnavailable`) rather than continue blind or deaf. The message names the stream that
  was lost, so a microphone-only run is no longer told it lost "the camera".
