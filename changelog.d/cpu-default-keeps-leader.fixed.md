- **A machine with no GPU keeps using its leader**: at start, the CLI's agentic mode and the robot runtime pick the
  small `smollm-1.7b-instruct` model when they find no GPU. That pick was read as a local model you had asked for, so
  it replaced a leader set up with the wizard, `maxim config set` or the environment, with no message saying so. The
  small model now serves only when there is no leader, or when the router build finds the leader set in
  `lanes.large.remote_url` unreachable. A local model you choose yourself with `--llm`, `MAXIM_LLM_PROFILE` or
  `maxim config set llm.profile` still runs on this machine.
