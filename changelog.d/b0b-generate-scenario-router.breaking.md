- **`simulation_generator.generate_scenario` and `GenerateScenarioTool` take the router to use and a required
  `role=`** (baseline floors B0b G7): they used to build a private `LLMAgent` whose calls bypassed the router and its
  call accounting. Migrate a direct caller by building a router and passing it:
  `router, _manager = build_primary_router(profile=...)` (`maxim.runtime.lane_backends`), then
  `generate_scenario(description, llm=router, role=CallRole.AGENT)`; `GenerateScenarioTool(llm=router,
  role=CallRole.AGENT)`. The old `llm_profile=` argument is gone. `maxim --generate-simulation` now builds its model
  through the lane config (`build_primary_router`), like every other command, instead of the old private agent.
