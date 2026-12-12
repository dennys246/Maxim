- **A simulation's end waits for its agent to finish before it releases anything** (#1866): with no stop request, the
  tail joins the AUT and DM threads until they exit. Before, it waited 5 s (300 s for an adopted agent), then restored
  the persistent agent's tool lease and decayed imagination beside a loop that was still running. A stop request that
  arrives during the waits or the release now bounds everything after it and skips the roundup and the `/new`
  prompt, and no tail snapshots the AUT's state while its thread still runs (a stopped run's late save included).
  - Unattended runs get a 300 s ceiling (`sim_teardown.unattended_run()`): `maxim.imagine`, `maxim.campaign`,
    `maxim.research`, `run_campaign`, curricula, Roy arms, and a CLI sim with interactive mode OFF (a harness's
    `maxim --sim --interactive false`; owner decision 2026-11-30: such a run has no human to stop it). A console
    run stays attended. A join still running at the ceiling ends the run as the new typed abort
    `aut_join_ceiling` (exit 4), with no roundup; a CLI curriculum that hits it stops at that stage (`aborted_at`) and
    exits 1.
  - A Ctrl+C that lands while the tail is joining the AUT (a notebook's `maxim.imagine`) ends that run as `cancel`
    after its report is saved, and makes no process stop request, so the next run in the process starts unstopped.
    The interrupt is still re-raised, so it still ends a curriculum or Roy batch that called the run.
  - The CLI's campaign menu re-raises a pending stop (`EXPECTED_RUN_STOPS`) instead of printing "Failed to load
    campaign".
