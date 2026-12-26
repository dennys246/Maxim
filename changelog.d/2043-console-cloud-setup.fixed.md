- **Claude and other cloud models run again, from the console's cloud setup and from `--llm`** (#2043):
  - `llm.backend` (`MAXIM_LLM_BACKEND`) chooses between the engines that run a local model, and no longer replaces a
    cloud profile's own backend. Its default `llama_cpp` was exported at every router build, so `maxim --llm
    claude-sonnet` was refused as a model missing from the download registry. A `backend` in llm.json now applies to
    local models too, where that default hid it.
  - a cloud entry in `lanes.<tier>.placement` turns the LLM on unless `llm.enabled` (or llm.json) says off, and `cloud.enabled`
    and `cloud.redaction_policy` in config.json reach every cloud model. Without them, cloud dispatch stayed blocked
    after a successful setup. `cloud.enabled false` stops a saved cloud model from being called.
  - `cloud.session_budget_usd` and `--cloud-budget` cap every router that may use a cloud, and the flag works on its
    own. A cloud primary ignored them and ran under the default $5. A malformed `MAXIM_CLOUD_SESSION_BUDGET` refuses
    the run, the console's cloud setup refuses a budget of 0 (which means no cap), and the API-key auto-detect no
    longer exports its own $5, which could raise a lower cap set in llm.json.
    `MAXIM_LLM_MAX_SESSION_COST=nan` no longer lifts the cap.
  - the console's cloud connection test fails, with the install command, when the provider's SDK is missing, and a
    Talk turn whose model calls all failed says so instead of reporting only that it completed.
  - known limit: a cloud model still runs with the default `llm.n_ctx` of 8192 tokens (#2045); raise it with `--llm-n-ctx`.
