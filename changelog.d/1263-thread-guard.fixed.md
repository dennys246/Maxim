- **Every run stops the agent's plan writers** (#1263): the CLI's agentic loop and `--sim interactive`, and the
  robot runtime's stop, now call `MaximAgent.stop_plan_threads()`; before, the writer threads a `MaximAgent` starts
  in its constructor outlived the run. The `AgentPool` and the concurrent tool batch name their executor threads
  (`AgentPool_*`, `ToolBatch_*`), and the memory agent's context-pool prefix is the constant
  `CONTEXT_POOL_THREAD_PREFIX`. The test suite now fails any test that leaves a thread of `maxim`'s running.
