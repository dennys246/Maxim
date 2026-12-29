- **`--dm` runs only where a DM campaign runs, and `--sim` with a command that runs instead of it is refused**:
  - The goal-string path ran first and ignored `--dm`, so `maxim --sim "<goal>" --dm` ran a plain sim. With a goal
    that selects a builtin arc it now runs the generative narrative campaign runner on that arc, labelled `dm`
    (`mode="dm"`), with the goal sim's other options (`--resume-sim`, the turn caps, the sandbox flags). A goal that
    selects no arc is refused (exit 1, naming the arcs) instead of falling back to the `memory_recall` arc.
  - **A generative run refuses a goal that selects no builtin arc** (`maxim.exceptions.NoArcForGoal`, from
    `simulation.arcs.require_arc_for_goal`) instead of running the `memory_recall` arc in silence. The check is at
    `start_simulation_mode`'s entry, before any model is built, so the Python API's `generative=True` raises up
    front, a typed setup refusal logged at WARNING (it used to build the agent and run `memory_recall`); a goal
    typed at `/new` after a `--dm` run ends
    the run with a printed message naming the arcs; `MaximHandle.play_premise` raises before the run starts.
    No planner builds an arc from free text: a goal selects an arc by its name as the whole goal (`cradle_mother`)
    or by a keyword (`memory`, `causal`, `safety`, `skill`, `cradle`, ...).
  - **The console's adventure premise must select an arc**: `POST /api/run` with `mode="adventure"` and an `input`
    premise that selects none (`"a heist on a moon base"`) now answers 422 naming the arcs and keywords, before the
    still-ending check, instead of starting a `memory_recall` adventure. Clients that sent free-text premises must
    send one with an arc name or keyword. The console contract stays 0.6.0 (owner decision): the wire shapes are
    unchanged and the current UI bundle shows the 422's reason.
  - **A curriculum `arc:` stage must name a builtin arc exactly** (case-insensitive), checked when the spec loads: a
    misspelled name used to run `memory_recall` or keyword-match another arc (`cradle_prelingustic` ran `cradle`).
  - `--dm` was ignored with `--sim agent`, `interactive`, `benchmark`, a YAML that is not a DM campaign, and with no
    `--sim`: each now exits 1. `--dm` with `--research` under llm-primary is refused (exit 2) with the research
    protocol's other dropped options. A DM-campaign YAML still accepts it (redundant).
  - `--sim` given with `--list-models`, `--delete-model`, `--clear-memory`, `--foundry`, `--generate-simulation`,
    `--benchmark`, `--audit-architecture`, `--show-last`, `--clear-last` or `--last` used to run the command, drop the
    sim and exit 0; it now exits 1 before either runs, an empty value included. Migrate by running the command and
    the sim as two invocations.
  - `--operational-mode` and `--require-media` are refused with an empty `--sim ""`, `--benchmark ""` or
    `--generate-simulation ""` as with a non-empty one; before, the grant was dropped without a word when the
    command's value was empty.
