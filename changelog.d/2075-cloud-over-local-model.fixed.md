- **A cloud model set up after a local one now answers** (#2075): the Console's cloud setup reported success, but a
  local model saved earlier, in `llm.profile` or remembered from an earlier `--llm`, kept answering. The cloud setup
  now clears a local `llm.profile`. A remembered `--llm` model no longer outranks a saved placement, as it already
  did not outrank a leader. `--llm` typed for a run still wins for that run.
- **`placement_resolvable()` names the model that will run** (#2075, #2046): a local model from `--llm`,
  `MAXIM_LLM_PROFILE` or `llm.profile`, which goes before a saved cloud placement or leader, is reported as local.
  A cloud `llm.profile` with the cloud switched off is reported as not ready, and a local profile is reported as
  local whatever the cloud switch says.
