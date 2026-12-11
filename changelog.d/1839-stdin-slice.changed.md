- **The simulation's operator input moves to its own module** (#1839): the stdin phase of `start_simulation_mode`
  (the operator command parser, the stdin reader thread, the interactive DM thread's start and the interactive hint)
  moved verbatim to `maxim.simulation.operator_input.start_operator_input`. No behaviour change; a test that fakes
  the run's stdin reader now patches `operator_input.read_operator_lines` / `operator_input.stdin_reader_raw`.
