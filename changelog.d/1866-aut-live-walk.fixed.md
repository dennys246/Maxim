- **A persistent agent's tools are restored after an adventure even when its loop outlives the run** (#1866, #1867):
  when an adventure ended while the agent's loop was still running (a stop whose join expired, or the unattended
  ceiling), the tool-lease restore, the default network's pain-bridge close and imagination's link decay were
  skipped for good, leaving the agent's tool registry in campaign shape. They now run once, in order, when that loop
  exits.
  - Until they run, a new adventure, `talk()` and `rest()` raise `AdventureStillEnding`, and the console answers 409
    ("the previous adventure is still ending"). `MaximHandle.adventure_still_ending()` reports it, and
    `MaximHandle.stop()` returns False while it is owed. A lease restore that failed keeps the agent refused, naming
    the step; restart the console (or build a new handle) to recover.
  - The unattended 300 s join ceiling now applies to a persistent agent's run too.
  - A simulation's session snapshot (what `--resume-sim` and `/new` read) is never taken while the AUT still runs:
    it is taken when the AUT exits, after imagination's decay, so resumed runs no longer carry imagined links at full
    strength (#1867). A session whose snapshot is still owed (the process exited before the AUT did, or a store failed
    to save) names the owed stores, and `--resume-sim` and `/new` start without those, saying so, instead of reading
    a missing store as "never written".
  - An abandoned memory session now stops the concept extractor without a flush while it is still ending, so a new
    session's extractor is never stopped by an old session's abandon. `SessionOwnership.abandon` is removed; the one
    abandon is `MemoryHub.abandon_session`.
  - The default network's pain bridge is closed when its owner is done with it (`DefaultNetwork.close()`): a
    simulation's at its loop's end, the robot's at runtime teardown, and a robot wake no longer leaves the previous
    wake's dead pain subscriber behind.
