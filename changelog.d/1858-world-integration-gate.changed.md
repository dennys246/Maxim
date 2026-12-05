- **Every agent-loop entry point states each world component it leaves out** (#1858, the world-integration gate):
  `run_loop_stack` takes `bio=` (the stack the site built), `omitted=` (components never wired) and `optional=`
  (components that can be `None` at run time), each absence with a reason citing an issue. It refuses a component
  that is not the stack's own object (a second pain bus, a look-alike thought gate, a default network on a
  learner-less bus) and any unstated drop, and records the components a run lacked in its state
  (`maxim_runtime.loop_components_absent`), which the sim report's provenance and the Minecraft harness's
  `smoke_verdict` now carry (`null` when unknown). `scripts/lint_loop_stack.py` checks the same statements at each
  call. The sim AUT's DefaultNetwork build failure now logs a WARNING (it was DEBUG).
