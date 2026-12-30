- **`maxim.run()`, `imagine()`, `campaign()` and `research()` with no `model` now use the model or leader you set up**
  (#2087, owner decision 2026-12-30). They handed the model remembered from an earlier run, or their `mistral-7b`
  default, to the run, so it answered instead of a saved cloud model or leader, with no warning. **With a cloud model
  set up, a call with no `model` now sends its text to that provider and can cost money**, where it stayed local
  before. With nothing set up, the remembered model still answers, else `mistral-7b`.
  - A `model` you pass still wins for that run. The parameter's default is now `None`, so `model="mistral-7b"` counts
    as passed: it no longer gives way to the remembered model, and it is remembered in its place.
  - A local model in `MAXIM_LLM_PROFILE` or `llm.profile` goes before the saved setup, as on the command line. With
    nothing set up, these calls still do not read either one.
  - A saved cloud model that is switched off, or has no API key or SDK, raises `ConfigurationError` before the run,
    unless something else can answer (a second placement, a cloud fallback model, another cloud model in
    `llm.profile`) or it has its own URL.
  - With a leader set up that is down and no local model on disk, `imagine()`, `campaign()` and `research()` raise
    `LocalModelUnavailable` (a `ConfigurationError`), as before, and do not go on without a model.
  - Offline (`MAXIM_OFFLINE`, `llm.offline`), a call with no `model` is refused when a cloud model or leader is set
    up, as on the command line. Pass a local `model`.
  - With a leader that is down on a machine with a GPU, `run()` answers from the model Maxim picks for the hardware, as
    the command line does, not from the remembered one.
  - A leader address exported in `MAXIM_LANE_LARGE_REMOTE_URL` goes before the remembered model with
    `MAXIM_DISABLE_PEER_CONFIG` set too, on the command line as well. That switch is for the saved leader.
  - With no `model` passed, `Session.model` names the model that served the run. So does the orchestrator model in a
    research result, unless `aut_model` was passed (it is then empty).
  - After saving a setup from another process (`maxim peer connect` beside an open notebook), restart the notebook.
