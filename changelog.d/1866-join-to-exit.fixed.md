- **A simulation's end waits for its agent to finish before it releases anything** (#1866): with no stop request, the
  tail joins the AUT and DM threads until they exit, instead of 5 s (300 s for an adopted agent) followed by a
  restore of the persistent agent's tool lease and an imagination decay beside a loop that was still running. A stop
  request that arrives during the waits now bounds every wait after it and skips the roundup and the `/new` prompt.
  Library and batch entry points (`maxim.imagine`, `maxim.campaign`, `maxim.research`, `run_campaign`, curricula and
  Roy arms) run under a 300 s ceiling (`sim_teardown.unattended_run()`) that ends a join on an agent that never exits
  as the new typed abort `aut_join_ceiling` (exit 4). A Ctrl+C during that join (a notebook) ends that run alone as
  `cancel`, after its report is saved, without stopping later runs in the process. The CLI's campaign menu now
  re-raises a pending stop (`EXPECTED_RUN_STOPS`) instead of printing "Failed to load campaign".
