- **One check for a cloud model's API key and SDK** (#1806 PR 2b-ii review). `--llm`, `--cloud-fallback`,
  `--cloud-lane`, `maxim.run(model=...)` and `maxim embody` now ask the same check before anything starts.
  `maxim.run(model=...)` now also refuses an openai-compatible cloud model (Gemini, Groq, Together, Fireworks,
  Mistral, DeepSeek) whose `openai` package is missing, as the CLI already did, and the CLI's key message for
  `--cloud-fallback`/`--cloud-lane` gains the `Fix:` prefix the others carry.
