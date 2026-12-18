- **The simulation's AUT build moved out of `start_simulation_mode`** (the orchestrator decomposition's `build_aut`
  slice, `docs/plans/orchestrator_simrun_approach.md`): the 443-line phase that builds the agent under test now lives
  in `simulation/sim_aut_build.py` as `build_aut` and three sub-builders of 200 lines or fewer, moved verbatim with
  the nine helpers only it called and the two it shares with the rest of the orchestrator. `start_simulation_mode`
  falls from 1,340 to 947 lines. No behaviour changes; the run reads the AUT from a frozen `SimAut` bundle unpacked
  into its original local names. With it, the 1.4.0 release gate's 1,000-line function bound
  (`1323.functions-1000`) is met.
