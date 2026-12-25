- `--resume-sim` (and the `resume_session=` argument of the Python API's simulation entry points) now finds its
  session with `utils/paths.py::resolve_sim_session`, the same lookup `maxim.load.session` uses: an exact session ID,
  a path, or a prefix of exactly one session under `<data home>/sim_reports/` (#932).
  - An unknown session is now an error. The CLI prints it and exits 1 before the run starts, and the run's entry
    raises `RunDirNotFound` before any model is built, for every caller (curriculum stages and Roy's `from_priming`
    arm included). It used to log a warning and start a fresh run. Migration: pass a session that exists, or drop
    the argument to start fresh.
  - `--resume-sim` on a `--sim` that never resumes (a scenario, campaign or curriculum YAML, `benchmark`,
    `interactive`) is now an error, exit 1. The flag used to be dropped and the sim started fresh. Only a goal string
    (`--sim "<goal>"`) and `--sim agent` resume a session. Migration: drop `--resume-sim` from those commands.
  - The CLI's sim-only flags (`--resume-sim`, `--goal`, `--sim-mode`) are now
    checked before every dispatch. Without `--sim`, `--benchmark`, `--foundry`, `--generate-simulation` and the
    management commands (`--list-models`, `--delete-model`, `--clear-memory`) used to run and drop them in silence;
    they now exit 1.
    Migration: drop the sim-only flags from those commands.
  - A prefix that matches several sessions now raises `RunDirAmbiguous`, listing them. The newest used to win
    silently. Migration: pass the full session ID.
  - The AUT's memory restore and the narrator's resume prompt now read the same directory. A prefix used to load the
    prompt but none of the stores, and the report recorded the resume as not loaded.
  - A directory that holds no session (no `report.json` and no `aut_*.json` store), such as a same-named folder
    in the working directory, is refused the same way instead of being resumed as an empty session.
    `maxim.load.session` follows the same rule, so it no longer loads a directory with neither (a research run's
    `research_<id>/`, or a sim that stopped before writing either). Migration: load a run that wrote its report or
    its stores; `maxim.list_sessions()` already lists only those.
  - Looking a session up no longer creates `<data home>/sim_reports/`, or the data home itself. That covers every
    lookup through `resolve_run_dir`.
