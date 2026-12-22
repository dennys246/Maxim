- **A goal's acute staging reads its own surprise** (#850): `ExecAgent._evaluate_staging` scores a completed goal by
  `GoalCompleted.surprise`, the peak |RPE| over that goal's own tool calls (the executor's per-call `ToolOutput.rpe`,
  handed to `close_tool_call(rpe=)`, kept per goal id and reset when a goal is accepted); 0.0 when no call of the goal
  was attributed a NAc update. It read `NAc.last_rpe`, which on the shipped path was the goal's own new contemplation
  link's first surprise, a constant 0.5 (the D60 heuristic was inert again), and otherwise whatever NAc updated last.
  - This changes which acute-staging sidecars are written to `short_term_memory/` and the significance learner's RPE
    statistics; no code reads the sidecars yet, and no ledger row reads staging significance. RPE statistics saved
    under the old meaning are discarded on load (`significance_weights.json` now records `rpe_source`).
  - `bus.ToolResult` carries `rpe` too, and `report_tool_result` / `publish_tool_result` take `rpe=`, for embedders and
    the bus producer still to come (#1727); an embedder whose
    `close_tool_call` takes no `rpe=` is warned once per type. `NAc.last_rpe` has no reader left and is dormant.
