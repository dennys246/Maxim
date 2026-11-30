- **Runs no longer leave their plan writers running** (#1263): every `MaximAgent` starts a `plan-logger` and a
  `plan-dashboard` thread, and nothing stopped them. Each run in a long-lived process added threads that stayed until
  exit: a simulation (two agents, plus one per sub-simulation), each console talk loop (rebuilt around every
  campaign), each `maxim.run()` call and each Minecraft harness run. `PlanLogger` and `PlanDashboard` gain an
  idempotent `stop()` that unsubscribes from the bus, writes what is still pending and ends the thread, and each of
  those owners calls it through `MaximAgent.stop_plan_threads()` at the run's end, within a stop's deadline when there
  is one. A simulation's end now also ends the narrator's last sub-simulation, which before was torn down only by the
  next spawn or by `finish_simulation`. #1263's `memctx_*` pool part stays open.
