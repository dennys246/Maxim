- **The sub-simulation AUT starts its loop through `bootstrap.run_loop_stack`** (#1840, build_loop_stack PR 6): every
  stack component is stated at the call (it has no bio stack, so each is `None`), with no behaviour change.
