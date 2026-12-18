- **Every run stops the agent's plan writers** (#1263): the CLI's agentic loop and `--sim interactive`, and the
  robot runtime's stop, now call `MaximAgent.stop_plan_threads()`; before, the writer threads a `MaximAgent` starts
  in its constructor outlived the run. The `AgentPool` and the concurrent tool batch name their executor threads
  (`AgentPool_*`, `ToolBatch_*`), and the memory agent's context-pool prefix is the constant
  `CONTEXT_POOL_THREAD_PREFIX`. The test suite now fails any test that leaves a thread of `maxim`'s running.
- **Closing the Minecraft bridge client ends its reader thread on Linux** (#1263): `MinecraftClient.close()` shuts
  the socket down before closing it and waits (bounded) for the reader; on Linux a bare `close()` left the reader
  blocked in `recv` until the bridge hung up. The scripted bridges' `close()` likewise wakes their `accept` loop
  (`minecraft_harness.shutdown_listener`).
