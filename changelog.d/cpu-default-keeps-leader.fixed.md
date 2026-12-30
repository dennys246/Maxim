- **A robot whose computer has no GPU keeps using its leader**: with no GPU, the robot runtime picks the small
  `smollm-1.7b-instruct` as its local model. That pick was read as a `--llm` choice of yours, so it replaced the
  configured leader. The small model now serves only when a leader is not the first choice, when a leader set with a
  URL is unreachable as the run starts, or in offline mode (`MAXIM_OFFLINE`, `llm.offline`). A leader set as a lane
  placement is not checked at start, so the small model does not replace it when it is down. A local model you choose
  with `--llm`, `MAXIM_LLM_PROFILE` or `maxim config set llm.profile` still runs on the robot.
  `maxim --sim interactive` changes the same way; plain `--mode agentic` does not, as it runs its own model and uses no
  leader.
