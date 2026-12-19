- **A GPU-less run now serves the model set with `maxim config set llm.profile`** (#1806 PR 2b-ii review). On a host
  with no GPU, the CPU fallback (in the CLI and the agentic runtime) checked only `MAXIM_LLM_PROFILE`, so a profile
  pinned through `maxim config` was replaced by `smollm-1.7b-instruct` before the config was read. The fallback now
  keeps it, as it always kept an exported `MAXIM_LLM_PROFILE`.
