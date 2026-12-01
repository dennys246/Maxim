- **A robots.yaml that pins any robot now refuses to run an unpinned one by accident** (#1806 PR 1c). Once an entry
  has `hardware_id:`, a run selected the old way (`--robot`/`--robot-name`, `$MAXIM_ROBOT_NAME`, or no name) that does
  not land on a pinned entry is refused (exit 2): no matching entry, an unpinned entry, or a name that matches nothing
  (which used to dial `<name>.local`). Add `--unpinned` to run it anyway. A robots.yaml with no pinned entry behaves
  exactly as before.
- **A pinned entry is looked for only at its `host:` or `hostname:`** (#1806 PR 1c). `hostname:` is now used (it
  was accepted but ignored); a pinned entry with neither is refused rather than dialled at its daemon name's
  `.local`. `maxim doctor` reports it as a failure.
- **`maxim doctor` no longer probes a guessed address** (#1806 PR 1c): an unpinned Reachy entry with no `host:`,
  `hostname:` or `config.robot_name` reports `warn: no address`. A legacy run may still connect it through
  `$MAXIM_ROBOT_NAME` or `reachy_mini.local`, so doctor under-reports in that case, never over-reports.
- **The robot runtime registers a robot under its robots.yaml entry name**, not the daemon name it was found by
  (#1806 PR 1c), so the two can differ. An explicit `Maxim(robot_id=...)` still wins.
- **`maxim.connect()` and `maxim.run(robot=...)` say in the log that they are unpinned** (#1806 PR 1c): they read
  neither robots.yaml nor its pins, as documented; use `maxim --device <name>` for a pinned robot.
