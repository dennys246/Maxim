- **`maxim.run()`, `imagine()`, `campaign()` and `research()` with no `model` now use the model or leader you set up**
  (#2087, owner decision 2026-12-30). They handed the model remembered from an earlier run, or their `mistral-7b`
  default, to the run, so it answered instead of a saved cloud model or leader, with no warning. With nothing set up,
  the remembered model still answers, else `mistral-7b`.
  - A `model` you pass still wins for that run, and `model="mistral-7b"` now counts as passed: it used to read as "no
    model" and give way to the remembered one. The parameter's default is now `None`.
  - `Session.model` is empty for a run served by the saved setup.
