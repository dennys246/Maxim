- **A cloud model set up after a local one now answers** (#2075): the Console's cloud setup reported success, but
  a local model chosen earlier kept answering. The cloud setup now clears a local `llm.profile`. A large-lane
  placement saved in `config.json` now outranks the model remembered from an earlier `--llm`, as a leader already
  did, and the profile the solo cloud auto-detect picks from a provider key in the shell. `--llm` or
  `MAXIM_LLM_PROFILE` for a run still wins for that run.
  - A short cloud model name (`claude-sonnet`, `gpt4o`) in `MAXIM_LLM_PROFILE` or `llm.profile` was run as a local
    model in front of the saved cloud placement. It is now read as the cloud model it names.
  - A leader chosen after a local model is now the one that answers: the leader setup (`maxim peer connect`, the
    Console) clears a local `llm.profile` too, as it already cleared a cloud one.
  - With a placement saved, local medium and small lanes no longer take the remembered model either, and a saved
    local placement's own model is served. A cleared `llm.profile` no longer picks their model.
  - `maxim doctor` and `maxim --list-models` no longer name a remembered model that a saved placement or leader
    outranks.
  - With a leader configured, a saved cloud placement beside a short cloud name in `llm.profile` (`claude-sonnet`)
    sends text to the cloud. The build's warning, `maxim doctor` and `maxim peer show` now say so; before, they
    stayed silent.
  - On a machine with no GPU, a model always answers while the leader is down. Before, no model at all was left when
    the profile that had kept out the small CPU default (`smollm-1.7b-instruct`) went away later: a leader saved in
    `config.json` with a cloud provider key in the shell at startup, or, in a running process, a setup or
    `maxim config unset llm.profile` that cleared a saved `llm.profile`. A restart picked the default again; now
    the running process does too.
  - Still open: `maxim.run()` and the other Python entry points pass the remembered model, or their default, as
    the run's model, so it still goes before a saved placement there.
- **`placement_resolvable()` names the model that will run** (#2075, #2046): a local model that goes before a saved
  cloud placement or leader is reported as local, a cloud `llm.profile` with the cloud switched off as not ready,
  and a local profile as local whatever the cloud switch says. The Console app's setup seam reads it; nothing in
  this repository calls it.
