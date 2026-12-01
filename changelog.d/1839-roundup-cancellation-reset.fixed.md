- **A simulation's end clears the LLM cancellation on every path** (#1839): before, only a run with an LLM router
  under its cost ceiling cleared it, so a run that hit the cost ceiling, had no router, or failed to save its report
  left it set, and the next LLM call in the same process (the console's talk loop) failed with `BackendDown`. A
  pending process stop still keeps it set.
- **A simulation's end runs every release even when one fails** (#1839): a release that raises (the sandbox cleanup,
  say) is logged and the releases after it still run, where before it skipped the rest, which left sim logging on
  and the cancellation set.
