- **`maxim embody <name>`: check a registered robot, show the plan, then launch it** (#1806 PR 2b-ii, experimental).
  - It verifies the robot over REST, as `maxim connect` does. Before anything connects, it refuses a daemon that
    is unreachable, on another SDK version, or not running, and an LLM the run could not load.
  - It prints the plan: the address, the identity, the run mode, the operational mode, whether the head moves, the
    LLM, and the media backend. The LLM is named when one is pinned (`--llm`, the entry's `launch.llm`,
    `MAXIM_LLM_PROFILE` or `maxim config set llm.profile`), with whether it is a cloud model; otherwise the plan
    says the run chooses it at start.
  - It launches the robot runtime with the address and pin it checked. The run is refused if the entry is edited in
    between.
  - Unless `--no-media` is given, the camera must be live at connect in `exploration` and `live`. A run started in
    `sleep`, `train` or `reflection` requires it once it switches to one of those.
  - `--dry-run` stops after the plan. `--save-defaults` saves the typed `--mode`/`--llm`/`--interactive` as the
    entry's `launch:` defaults.
- **`maxim.devices.plan_launch`**, **`maxim.devices.save_launch_defaults`** and **`LaunchPlan`** are the library
  side.
