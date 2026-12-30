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
  - In agentic and robot runs on a machine with no GPU, the small CPU default (`smollm-1.7b-instruct`) now
    serves while the leader is down, once the profile that had kept it out is gone. Before, no model answered at
    all: at startup with a leader saved in `config.json` and a cloud provider key in the shell, and in a running
    process after a setup or `maxim config unset llm.profile` cleared a saved `llm.profile` (where a restart
    already picked the default). A saved `llm.profile` still goes first.
  - The one-time pre-upgrade pin is retired (owner decision, 2026-12-30). It fixed the model of a machine that ran
    Maxim before the larger tier table (April 2026) and guessed that from files in `~/.maxim/util/`, which this
    version writes too. So a new install with a GPU was given the old default (`llama-2-13b-chat`) for good, without
    a warning, over the tier table and over a cloud placement or leader set up: at the second router build in one
    process (the Console, `maxim serve`), at the second run, or at the first run after `maxim doctor`. The pin now
    only records itself as done; a machine upgrading from before April picks from the current tier table, as a new
    install does.
  - A leader still read from the deprecated `peer.yml` (kept when a cloudflared config is present) now also stops
    `maxim doctor` and `maxim --list-models` naming the remembered model, as it already stopped the build using it.
    With `MAXIM_DISABLE_PEER_CONFIG` set they name it again, as the build then restores it.
  - Still open: `maxim.run()` and the other Python entry points pass the remembered model, or their default, as
    the run's model, so it still goes before a saved placement there.
- **`placement_resolvable()` names the model that will run** (#2075, #2046): a local model that goes before a saved
  cloud placement or leader is reported as local, a cloud `llm.profile` with the cloud switched off as not ready,
  and a local profile as local whatever the cloud switch says. The Console app's setup seam reads it; nothing in
  this repository calls it.
