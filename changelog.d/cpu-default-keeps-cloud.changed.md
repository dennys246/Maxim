- **On a robot with no GPU, the cloud model you set up now runs, so its text goes to that provider and is billed.**
  Before, the robot runtime and `maxim --sim interactive` replaced a cloud model saved with the setup wizard, or placed
  first on the large lane in `config.json`, with the small local `smollm-1.7b-instruct`. The startup log now names the
  cloud model and says so.
  - To keep text on the machine, run `maxim config set cloud.enabled false` and restart.
  - Speech containing "maxim" (even inside "maximum") or "reachy" is sent as your request under every redaction policy.
    The default policy withholds other speech it overheard; `relaxed` sends that too. Your budget settings apply.
  - No local model takes over when the provider cannot be reached, or its key or package is missing. In offline mode
    (`MAXIM_OFFLINE`, `llm.offline`) the small model still runs.
  - If the wizard saved a cloud model and a leader is configured too, neither comes first: the small model still
    replaces them, and the log says why. To use the leader, set it up again. To use the cloud model, run
    `maxim peer forget` (or unset `MAXIM_LANE_LARGE_REMOTE_URL`) and restart.
  - A cloud model known only from an earlier `--llm`, or only from `llm.json`, is still replaced.
  - With a leader configured, the startup log now also warns when `llm.json` lists a cloud provider that would answer in
    the leader's place on such a machine. Before, the small model's automatic selection hid that warning.
