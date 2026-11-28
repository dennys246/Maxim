- **The embodied (Reachy) runtime now starts the loop through `bootstrap.run_loop_stack`** (#1840): it states every
  stack component, and the loop receives the same values as before
  (the defaults are now stated at the call). The loop call moved out of
  `AgenticRuntimeMixin._start_agentic_runtime` into `_run_embodied_agentic_loop`, and the robots.yaml `aut_mode`
  resolution into `_robot_aut_mode`. The robot's bio stack still hands the loop no pain bus, enrichment pipeline or
  thought gate (#1851); that is now stated at the call, pending an owner decision.
