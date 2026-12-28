- **Choosing a leader now replaces an earlier cloud setup**: the console's mesh setup and `maxim peer connect` left the
  saved cloud model in `config.json`, where it outranks the leader, so conversation text could keep going to the cloud
  provider. Both now clear the large lane's `placement`, a cloud `llm.profile`, and the `cloud.enabled=true` that came
  with them; an explicit `cloud.enabled=false` stays. A leader chosen in the console also makes that running
  `maxim serve` drop the cloud model it picked from an API key at startup; after `maxim peer connect`, restart a Maxim
  that is already running. A cloud fallback you configured in `llm.json` or with `--cloud-fallback` still applies.
  **Updating does not repair a config already in this state**, because choosing cloud after a leader writes the same
  file. In most cases `maxim doctor`, `maxim peer show` and the log now say when a saved cloud model can be used instead
  of a configured leader. To use the leader, set it up again in the console or with `maxim peer connect <url>`.
