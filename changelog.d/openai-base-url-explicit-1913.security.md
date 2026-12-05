- An OpenAI provider with no `base_url` now always dials `https://api.openai.com/v1`, passed explicitly, so the OpenAI
  SDK no longer reads `OPENAI_BASE_URL` (#1913). A value left in the environment by another tool used to receive the
  prompt and the API key with no validation. To use another endpoint, set `base_url` on the provider entry in
  llm.json, where it is validated like any other.
  - **New warning:** `OPENAI_BASE_URL is set but not read: an OpenAI provider with no base_url dials
    https://api.openai.com/v1 ...`, logged once per process while the variable is set. A strict
    warnings-as-errors setup does not see it: it is a log line (printed when logging is not configured), not a Python
    `warnings` warning.
  - `maxim doctor` gains one "OpenAI endpoint (<provider>)" row per OpenAI-type provider, naming the endpoint it will
    dial (its origin only) and where that came from, and warning when `OPENAI_BASE_URL` is set and ignored.
