- An OpenAI or Anthropic provider with no `base_url` now always dials the SDK's default endpoint
  (`https://api.openai.com/v1`, `https://api.anthropic.com`), passed explicitly, so the SDKs no longer read
  `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` (#1913). A value left in the environment by another tool (a gateway, a
  proxy) used to receive the prompt and the API key with no validation. To use another endpoint, set `base_url` on
  the provider entry in llm.json, where it is validated like any other; an Anthropic provider now accepts one (and
  `allow_local_endpoints`), held to the same address check as an OpenAI provider's.
  - **New warning:** `OPENAI_BASE_URL is set but not read: a provider with no base_url dials
    https://api.openai.com/v1 ...` (and the same for `ANTHROPIC_BASE_URL`), logged once per process per variable,
    the first time such a provider builds its client while the variable is set. A strict warnings-as-errors setup
    does not see it: it is a log line (printed when logging is not configured), not a Python `warnings` warning.
  - `maxim doctor` gains one "OpenAI endpoint (<provider>)" or "Anthropic endpoint (<provider>)" row per such
    provider in llm.json, naming the endpoint it will dial (its origin only) and where that came from, and warning
    when the variable is set and ignored.
  - A provider of type `gpt` now counts as a cloud provider, so the cloud opt-in gate and its
    `max_concurrent_requests` limit apply to it, as they already did to type `openai`.
