- **`maxim.run()` and the CLI agent now start the loop through `bootstrap.run_loop_stack`** (#1840): both state
  every stack component, and the loop receives exactly what it did before. The CLI's loop call and its `--sim`
  verdict moved out of `cli.py::_main_impl` into `_run_cli_agentic_loop`. `maxim.run()` still passes no enrichment
  pipeline or thought gate (#1844) and no acting coach for a robot run (#1841); both are now stated at the call,
  pending owner decisions.
