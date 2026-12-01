- **LLM-calling components need a `role=`, and `run_loop_stack` needs `identity=`** (#1227). These are required
  keywords:
  - `role=` (a `maxim.utils.call_identity.CallRole`) on `maxim.agents.MaximAgent`, `ExecAgent` and `LLMWorker`,
    `simulation.narrator.Narrator`, `simulation.dm_runtime.DMRuntime` and `SpawnSubSimulationTool`;
  - `role=` on `FearAgent`, `EntityDesigner` and `ToolPainBridge` when an LLM is given, and `fear_role=` on
    `AgentFactory.create_full_agent` with `fear_llm=`;
  - `identity=` (the agent id to bind) on `runtime.bootstrap.run_loop_stack`.

  Calling without them raises `TypeError` (`ValueError` for a blank `identity`). **Migration:** a standalone
  agent passes `role=CallRole.AGENT`; a simulation's agent under test passes `CallRole.AUT`, and its world
  `CallRole.NARRATOR`.
