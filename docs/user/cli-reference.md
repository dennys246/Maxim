# Maxim CLI Reference

Complete reference for all command-line flags accepted by the `maxim` CLI.

## Usage

```bash
maxim [OPTIONS]
```

Running `maxim` with no arguments launches a Rich interactive menu with campaign discovery. The menu lists available campaigns from `scenarios/campaigns/`, recent sessions, and quick-start options. Select a campaign or goal to begin, or press Ctrl+C to exit. During a simulation, Ctrl+C returns to the menu instead of terminating.

---

## Core Runtime

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--mode` | str | `exploration` | Operating mode: `exploration` (novelty-driven, DEFAULT), `agentic` (full agent loop), `sleep` (audio-only), `live` (no training), `train` (update MotorCortex), `reflection` (memory consolidation). |
| `--operational-mode` | str | none | The capability the operator grants at launch: `passive`, `active`, or `singularity` (code execution; announced on stderr). Needs an explicit `--mode`, and is refused with `--sim`/`--research`/`--benchmark`/`--foundry`. Without it, the CLI agent loop (`--mode agentic`) runs passive, and the robot runtime derives capability from its run mode (`exploration`/`live` → active; `sleep`/`train`/`reflection` → passive). At runtime the agent can only LOWER capability; this flag is the only way to raise it (#829, #924). |
| `--language-model`, `--llm` | str | None | LLM profile (e.g., `mistral-7b`, `qwen2.5-14b-instruct`, `claude-sonnet`). Persists across sessions. |
| `--llm-n-ctx` | int | None | Override the auto-computed llama.cpp context window. Use to tune against a specific VRAM budget; see [llm-setup.md](llm-setup.md) for the formula and per-card defaults. A value above the formula estimate may OOM the GPU at load time. |
| `--auto-download` | flag | off | Skip the interactive download prompt and auto-download any missing GGUF for the active LLM profile. Equivalent to `MAXIM_AUTO_DOWNLOAD_MODELS=1`. Use in headless deployments and CI. |
| `--embodiment` | str | None | SEM component reference to load as the agent's body (e.g., `weapons/rusty_sword`, `bodies/reachy_mini`, `creatures/dragon`). Instantiates the entity with body-part sensors, affordance tools, and the full pain cascade. **Component-level damage (0.8+):** modulators act as body parts with individual integrity sensors. Damage targets specific components (head, wing, torso) and cascades upward to derived entity health. Affordances gate on component integrity — a broken wing can't fly. Works with `--sim` (since 0.6). Defaults to `bodies/base_humanoid` in sim mode. Pre-validate with `maxim doctor --embodiment <REF>`. See [embodiment_guide.md](../embodiment_guide.md) for the full flow. |
| `--deep-embodiment` | flag | off | Enable level-3 deep embodiment: sub-sensors individually exposed to the agent (e.g., `wing.membrane_integrity`, `wing.bone_integrity`), damage types route via `damage_affinities`. Default level 2 collapses sub-sensors to a single `integrity` per body part. Level 3 requires a capable LLM (30B+) that can reason about 30+ sensors. Env var: `MAXIM_DEEP_EMBODIMENT=1`. |
| `--display` | str | `bio` | Output detail: `bio` (DEFAULT, narrative + memory/learning annotations), `clean` (narrative only), `debug` (+ full system traces). |
| `--log-level` | int | `1` | Logging level: 0 (quiet), 1 (info), 2 (debug). Alias `--verbosity` is deprecated. |
| `--home-dir` | str | `data` | Directory for outputs and state |
| `--interactive` | bool | auto | Bidirectional interactive mode with rich terminal display. **ON by default for CLI with TTY and DM campaigns** (since 0.4). OFF for API, CI, and piped stdin. Pass `--interactive false` to disable. When on: user types messages directly to the agent, agent asks questions via `request_interaction`, scene header updates via `set_scene`, log is scrollable with arrow keys, `/pause` `/resume` `/display` commands available, persistent warnings panel shows active alerts, and the orchestrator uses observe-only mode (no probing). **NAc learning is suppressed during interactive mode** to prevent human-guided exploration from polluting causal links. DM campaigns present numbered choices via SimPromptHandler; typing free text that does not match a choice is sent to the AUT as a roleplay percept and the choices re-prompt. See [Simulation Guide: Interactive Mode](simulation.md#interactive-mode-default-for-cli). |
| `--epochs` | int | `0` (infinite) | Stop after N cycles |
| `--list-models` | flag | | List all available models with download/key status and exit |
| `--delete-model` | str | None | Delete a downloaded local model to free disk space |

**Exit codes of a run** (`--mode` robot runs and `--mode agentic`; since 1.3.4, [#1468](https://github.com/dennys246/Maxim/issues/1468)):
`0` the run ended normally; `1` it stopped on an unexpected exception (`❌ Maxim stopped` in the log); `2` the operator
must act: a typed backend error (its fix hint is printed), a security refusal such as a leader with no usable key
(its reason is printed), or a robot the run cannot use as configured: a broken `robots.yaml`, a bad robot setting, or
a refused connect to an entry that pins `hardware_id:` (its fix hint is printed); `130` interrupted by Ctrl+C. A failure the runtime absorbs and keeps running through (a
media-loop step that fails and is retried) is not a stop and does not change the code. Sims add `4`, a typed abort
(incomplete or aborted run; [simulation.md](simulation.md) has the full contract), and share `2` and `130`.

**SIGINT and SIGTERM** (every `maxim` command on Linux and macOS, since 1.3.4, [#1344](https://github.com/dennys246/Maxim/issues/1344)):
with no memory session open a signal unwinds at once. Ctrl+C keeps the command's own code (`130` unless the command
handles it itself), SIGTERM exits `0` (sim modes `4`, and `maxim roy run`). With a session open the run stops itself and
saves: `0`, or `4` in a sim. A signal never hides a real failure: a non-sim command that failed keeps its code. A
repeated SIGTERM is ignored; a second Ctrl+C forces `130`. **Allow for the save:** after a SIGTERM a run can live up to 32
s, so wait for it to exit before starting another (`pkill` returns at once). **`75`** means the stop did not finish in
time and the watchdog killed the spawned LLM server and ended the process, 31 s after the signal by default. A supervisor
that sends SIGKILL sooner sets `MAXIM_SUPERVISOR_KILL_S` to its kill delay in seconds, and the CLI's budgets end before
it. On native Windows Ctrl+C keeps its older handling (the first press cancels, the second forces exit `1`), with no
watchdog. A robot run ended by the watchdog skips the sleep pose, exactly as a SIGKILL would. `maxim serve` exits `0` after one
signal (it used to die with `143`); its budget is `console.stop_budget_s` and it does not read
`MAXIM_SUPERVISOR_KILL_S`, so keep that budget under a supervisor's kill delay. A second Ctrl+C on serve exits `130`.

**Server mode** (no action with an LLM enabled or the leader role; since the next release after 1.3.3, [#1338](https://github.com/dennys246/Maxim/issues/1338)):
`0` stopped by Ctrl+C; `2` a security refusal; `1` the LLM is NOT READY (the router did not start, its init failed, or
`wait_ready` timed out after 180 s) **and no LeaderProxy runs** (solo server mode). Behind a LeaderProxy (a leader) a
not-ready LLM does not exit: the process prints `NOT READY` on stderr, stays up so peers can recover it
(`maxim peer llm <model>`, `maxim peer update`), and `/v1/debug/ping` reports `server_llm: {"ready": false, "reason": ...}`.

## Cloud LLM Providers

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--cloud-fallback` | str | None | Cloud model to use when self-hosted fails (e.g., `claude-sonnet`) |
| `--cloud-lane` | str str | None | Serve the large lane from a cloud model (e.g., `--cloud-lane large claude-haiku`). Only `large` is accepted: the medium and small lanes serve no model call, so `--cloud-lane medium` or `small` is refused before the run starts (`CloudLaneUnserved`, exit 2; also `MAXIM_CLOUD_LANE_MEDIUM_MODEL`/`_SMALL_MODEL`) (#1781) |
| `--cloud-budget` | float | `5.00` | Max session cost for cloud providers |

## Autonomy and Safety

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--autonomy` | str | `planning` | Initial autonomy level: `planning`, `supervised`, `autonomous` |
| `--autonomy-duration` | float | None | Limit autonomous mode to N seconds, then revert to supervised. Only applies with `--autonomy autonomous`. |
| `--internet-access` / `--no-internet` | bool | `True` | Enable or disable internet tools (mutually exclusive) |

## Memory

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--memory-path` | str | `{home_dir}/memory/memories.json` | Custom memory storage path |
| `--reset` | flag | | Clear memory on startup |
| `--enable-embeddings` | flag | | Enable semantic embeddings for similarity |
| `--clear-memory` | str | `all` | Clear persistent memory in the data home (`~/.maxim` or `$MAXIM_DATA_HOME`) and exit; also `--home-dir`'s stores when `--home-dir` is passed. Agent stores are cleared in every agent home (`agents/<id>/`, `memory/`, `orchestrator/`, `sessions/`). Types: `all` (default), `hippo`, `nac`, `ec`, `scn`, `atl`, `angular_gyrus`, `cerebellum`, `memory_hub`, `focus`, `bounds`, `escalation`, `fear`, `threshold`, `pain`, `statistician`, `significance`, `short_term`, `cross_layer`, `semantic`, `tool_index`, `planning`, `runtime_state` (the loop's per-run state snapshots). Comma-separated. `nac` and `ec` are a pair — clearing either clears both, because NAc's reward biases are keyed by EC node ids. It lists every path first and asks y/N (on stderr); when stdin is not a terminal it refuses unless `--yes`. Exit 0 done or nothing found, 1 declined or a deletion failed, 2 an unknown type or a refusal (nothing deleted). `sim_reports/` is never cleared. |
| `--yes` | flag | off | Confirm `--clear-memory` without asking (required when stdin is not a terminal). |

## Hardware and Perception

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--robot-name`, `--robot` | str | unset (then `$MAXIM_ROBOT_NAME`, else `reachy_mini`) | The Reachy Mini daemon's `robot_name`. Typing it (even `--robot-name reachy_mini`) starts the robot runtime; `$MAXIM_ROBOT_NAME` alone does not, so a bare `maxim` with it set shows the menu, and the variable only names the daemon once a robot run is requested (by this flag or `--mode`). `--robot` is an exact alias. Since #1806 the prefixes `--rob` and `--robo` are ambiguous (argparse refuses them, exit 2): type `--robot` or `--robot-name` in full. |
| `--device` | str | unset (then `$MAXIM_DEVICE`) | **Experimental** (#1806). Connect only the robots.yaml entry named exactly this; no fallback to the primary. Refused (exit 2) when no entry has the name, when the entry is unpinned and `--unpinned` is not typed, or when given together with `--robot`/`--robot-name`. Typing it starts the robot runtime; `$MAXIM_DEVICE` alone does not. |
| `--unpinned` | flag | off | Allow a robot with no identity check: an unpinned entry named by `--device`/`$MAXIM_DEVICE`, or, once robots.yaml pins any robot, a run that does not land on a pinned entry. A mode switch that re-launches Maxim keeps it. |
| `--require-media` | flag | off | **Experimental** (#1806). Refuse to start (exit 2) unless the robot's camera is live at connect. Refused instead of running blind or headless: a `no_media` backend, a robot that does not connect, a session without a camera, or no frame within 5 s. Camera only; the microphone is not checked. Needs an explicit embodied `--mode`. Enforced in `exploration` and `live`; carried through `sleep`, `train` and `reflection`, so a mode switch back stays strict. |
| `--timeout` | float | `30` | Seconds to wait for robot connection |
| `--segmentation-model` | str | `rtm` | Vision engine: `rtm` or `yolo` |
| `--audio` | bool | `True` | Enable audio recording and transcription |
| `--audio_len` | float | `5.0` | Seconds per audio chunk |
| `--tts` | flag | | Speak responses (also `MAXIM_TTS_ENABLED`): through this machine's speakers, or the robot's when one is connected. Needs `pip install 'pymaxim[tts]'`, a downloaded voice (`python -m maxim.models.download --tts`) and, on Linux, the PortAudio library (`apt install libportaudio2`). A request that cannot play stops at start with the fix and exit code 2. |
| `--tts-model` | str | `$MAXIM_TTS_MODEL`, else `en_US-lessac-medium` | TTS voice model |
| `--comms` | flag | | Enable Twilio SMS/Voice |

### `maxim device` (experimental, #1806)

| Command | Description |
|---|---|
| `maxim device list [--json]` | Every robots.yaml entry: name, type, identity pin (or `UNPINNED`), address, link (`network`, `localhost_only`, `tunnel`). `*` marks the primary. |
| `maxim device show <name> [--json]` | One entry, matched by its exact name (no primary fallback). |
| `maxim device add <name> [<host>] [--unpinned]` | Register the robot at `<host>` (an IP or a name) as a new entry. Its `hardware_id` is read over REST at that address and pinned, after the same checks a pinned connect makes (hardware backend, a running daemon on your SDK's version line, a clean address, no proxy in the way); `host:` is saved as the verified IP and `config.robot_name` as the daemon's name. An id another entry pins is refused. A daemon that reports no `hardware_id` (off Linux) needs `--unpinned`. The entry is not made primary (`maxim connect` does that). Without `<host>`, at a terminal: it runs `maxim discover`, reads each answering address over REST (at most 4; a browse that was cut short refuses) and lists only the robots whose daemon reported an id, by number; the picked address is then added as above. A row whose daemon reports no id cannot be picked (give its host with `--unpinned`). |
| `maxim device repin <name> [<host>] [--yes]` | Save the `hardware_id` the robot reports now, after an audio-board swap: read over REST where a pinned entry is looked for (its `host:` or `hostname:`, or 127.0.0.1 for `localhost_only`; never its cached address or a `<name>.local`), or at `<host>`, which then becomes its `host:`. An entry with neither needs `<host>`. A tunnel entry is refused (repin opens no tunnel); edit its `hardware_id:` by hand. It shows the old and new id, the daemon's version and `wlan_ip`, and when the old id was last seen, then asks; `--yes` skips the question and is required without a terminal. An id another entry pins is refused, and the replaced id's cached address is dropped unless another entry still pins it. If a run stopped on an identity mismatch, check your network or DHCP first: another robot may now answer at that address. |
| `maxim device relocate <name> [--yes]` | Find a pinned robot whose address changed (DHCP) and save the new one as `host:`. Its current `host:` (or `hostname:`) is checked first; if the robot answers there, nothing changes. Otherwise the network is browsed (`maxim discover`) and at most 4 answering addresses are read over REST; only one whose daemon reports the entry's `hardware_id` qualifies. A browse that was cut short, more than 4 qualifying addresses, or two robots reporting the id refuse; none exits 2 with each address tried and why. It shows the old and new address and the daemon's report, then asks (`--yes` skips the question and is required without a terminal), reads the identity once more and writes `host:` (a `hostname:` is kept; `host:` overrides it). An unpinned entry is refused (use `repin <name> <host>`), as are tunnel and `localhost_only` entries. |
| `maxim discover [--timeout S] [--json]` | Browse this network for Reachy Mini robots over mDNS (default 5 s, at most 30) and list them with the robots.yaml entries and the mesh nodes. Everything it shows is **advertised and unverified**: any device on the network can advertise any name or id (a `claims <id>` label is only a claim). It keeps at most 16 names and only private addresses (RFC 1918, or 100.64.0.0/10 for Tailscale), checks the daemon port (8000) of at most 16 of them, never dials the advertised port and opens no robot session; when anything was cut it says how much. Refused offline. On macOS, an empty result usually means the terminal lacks the Local Network permission; on Linux, that multicast or UDP 5353 is blocked. |
| `maxim device rename <old> <new>` | Rename an entry. A new name is lowercase letters, digits, `-` and `_` (at most 63), starting with a letter or digit, and may not be another entry's or a mesh node's name. The `primary:` marker moves with the entry. |
| `maxim device forget <name>` | Remove an entry, and its cached address unless another entry pins the same robot. Removing the primary clears the marker and marks no other entry (with exactly one entry left, a run with no name still uses it). |
| `maxim connect <name> [--unpinned]` | Verify the entry over REST (the daemon reports its `hardware_id`, simulation off, a clean address, no proxy in the way) and make it the only primary. Opens no robot session and moves nothing (the next run refreshes the cached address). An unpinned entry needs `--unpinned`. A run with no robot named honours `$MAXIM_DEVICE`, `$MAXIM_ROBOT_NAME` and an entry named `reachy_mini` before the primary; `connect` says so when one of them would win. Not `maxim peer connect`. |
| `maxim device check [<name>] [--json]` | Layered REST/TCP diagnosis, the same rows as `maxim doctor`'s robot section (a pinned robot is also tried at its last verified address, as a connect does). Never moves the robot and never opens an SSH tunnel. Exit 1 when a row fails, 0 otherwise. |
| `maxim embody <name> [--mode M] [--operational-mode O] [--llm P] [--interactive true\|false] [--unpinned] [--no-media] [--dry-run] [--save-defaults]` | **Experimental.** Check the entry and launch the robot runtime on it. It verifies the robot over REST, as `connect` does, and refuses a daemon that is unreachable, on another SDK version or not running, and an LLM the run could not load. It prints the plan: the address, the identity (or `UNPINNED`), the run mode and where it came from, the operational mode, whether the head moves, the LLM (and whether it is a cloud model) and the media backend. Then it launches with that address and pin, refusing if the entry was edited in between. The run mode is `--mode`, else the entry's `launch.mode`, else `exploration`; `agentic` is refused. Unless `--no-media`, the run carries `--require-media`: the camera must be live at connect in `exploration` and `live`, and a run started in another mode requires it once it switches to one of those. `--dry-run` prints the plan and stops. `--save-defaults` saves the typed `--mode`/`--llm`/`--interactive` as the entry's `launch:` (never the operational mode). The only device command that can move the robot. Exits 2 on any refusal, and never falls back to headless. |

An unknown or refused name, a refused `connect`, `add`, `repin`, `relocate` or `discover`, an unconfirmed `repin` or `relocate` or a broken robots.yaml exits 2. The first write to a hand-written robots.yaml saves the original, comments included, as `robots.yaml.bak`. A device name may not also be a mesh node's name: `rename` refuses it, and `--device`, `$MAXIM_DEVICE`, `maxim connect` and `maxim.devices.resolve`/`use`/`open_controller` refuse to use such an entry until one of them is renamed (`list`, `show`, `check` and `forget` still work on it). Output is plain text: daemon-reported strings are sanitised when they are read (§6), and no Rich markup is rendered. These commands manage robots (devices). They are not `maxim peer connect`, which manages leader and peer nodes. The library behind them is `maxim.devices` ([stable_api.md](stable_api.md)).

## Agentic Mode

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--no-agentic-console` | flag | | Suppress agentic event console output |

## Simulation

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--sim` | str | None | Simulation mode: `"goal string"` (generative), `path.yaml` (direct injection/DM campaign auto-detect), `interactive` (redirects to generative sim with full interactive stack), `cradle` (sensorimotor developmental sim — requires `--embodiment bodies/infant_humanoid`). Goals matching builtin arcs (cradle, memory_recall, causal_learning, etc.) auto-enable the generative narrator. No argument with bare `maxim`: Rich menu with campaign discovery. |
| `--sim-goal`, `--goal` | str | None | Simulation goal (alternative to passing goal as `--sim` value) |
| `--sim-mode` | str | `generative` | Orchestrator flow-shape label recorded in reports/logs (the `dm`/`research`/`benchmark` dispatch paths set their own). Free-form. Replaced `--persona`/`--sim-persona`, which were **removed in 1.1** with the persona system. |
| `--dm` | flag | | DM campaign mode. With `--sim <goal>`: generate. With `--sim <path.yaml>`: auto-detected. |
| `--research` | flag | | Enable research report (Writer + Reviewer agents after sim). Under `--aut-mode substrate-primary` it means per-tick substrate telemetry instead. The research protocol refuses, with exit 2, the options its sim call cannot take: `--embodiment`, `--no-embodiment`, `--deep-embodiment`, `--auto-curate`, `--sim-mode` (other than `research`), `--sim-run-full-turns`, `--continuous`, `--sandbox-image`, `--sandbox-network`, `--resume-sim`, and `--sim-max-turns` together with `--campaign` (`--sim-script` with `--research` is refused earlier by its own check, exit `1`); `--sim-max-turns` is forwarded. A run with no paper reports `no_paper` and exits 1. |
| `--aut-model` | str | None | Separate model for AUT in dual-LLM research mode |
| `--aut-mode` | str | `llm-primary` | **[experimental]** AUT action-selection mode. `llm-primary` (default) proposes actions via the LLM. `substrate-primary` skips the LLM and proposes via `NAc.recommend_action()` — the path Exp 42 / 52 / 53b were measured on (see `docs/substrate_primary.md`). See [docs/plans/grounded_language_acquisition.md](../plans/grounded_language_acquisition.md) and [substrate_primary.md](../substrate_primary.md). |
| `--campaign` | str | None | Campaign YAML(s) for research mode. Glob patterns accepted. |
| `--resume-sim` | str | None | Resume a previous simulation session by ID, path, or a prefix of exactly one session ID. Taken by a goal string (`--sim "<goal>"`) and `--sim agent` only; any other `--sim` (a YAML, `benchmark`, `interactive`) refuses it with exit 1, and the research protocol with exit 2. Without `--sim`, any other command (`--benchmark`, `--foundry`, `--generate-simulation`, a management command) refuses it with exit 1. An unknown session, or a prefix of several, exits 1 before the run starts. A memory store the session saved that fails to load refuses the run during setup, before its first turn, with exit 2 (`ResumeStoreUnloadable`, a refusal like the others that exit 2; #2066). Looked up like the other session arguments (see Session directory resolution below): the working directory first, then `sim_reports/`. |
| `--sandbox` | str | `auto` | Sandbox type: `auto` (Docker if a daemon answers, else tmpdir), `docker`, `tmpdir`. A sandbox that cannot be built (no daemon for `docker`, a container that will not start for `auto`) refuses the run with exit 2 (#1596) |
| `--sandbox-image` | str | `python:3.12-slim` | Docker image for sandbox container |
| `--sandbox-network` | str | `none` | Container network: `none` (isolated), `bridge` (outbound), `host` (shared) |
| `--continuous` | flag | | Never auto-complete, keep testing until `/cancel` |
| `--no-sim-env` | flag | | Skip simulated filesystem with pain-triggering files |
| `--sim-run-full-turns` | flag | off | Run every `--sim-max-turns` turn: the narrator's `finish_simulation` is refused before the cap (an observe-only narrator is exempt). For re-run harnesses that need the session length they asked for. |
| `--sim-report` | str | None | Write structured results to a JSON file (requires `--sim`) |
| `--report-json` | str | None | Emit the full SimulationReport as JSON. Use `-` for stdout or a file path. |
| `--seed` | int | None | Global deterministic seed for reproducible fixture runs (sets PYTHONHASHSEED, random, numpy, and torch seeds, and the seed the default network's, attention's, spatial map's and significance learner's own generators derive from, #1305). |
| `--reap-orphans` | flag | off | **[experimental]** Kill stale maxim sim processes at startup. Equivalent to `MAXIM_REAP_ORPHANS=1`. |
| `--no-embodiment` | flag | off | Disable default embodiment in sim mode. Sims default to `bodies/base_humanoid`; pass this flag for pre-0.7 behavior (no body). |

## Asset Foundry

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--foundry` | str | None | Theme prompt for component generation (e.g., `"cyberpunk weapons"`). Runs the full pipeline: generate, validate, SEM protocol tests, gauntlet, score, curate. Output to `~/.maxim/foundry/{run_id}/`. |
| `--foundry-count` / `--count` | int | 10 | Number of components to generate. |
| `--foundry-genre` | str | `fantasy` | Genre tag for generated components. |
| `--foundry-category` | str | auto | Category: `weapons`, `creatures`, `npcs`, `items`, `environments`, `vehicles`, `bodies`. If omitted, distributes across categories. |
| `--foundry-dry-run` | flag | off | Generate + validate only, skip gauntlet testing. |
| `--llm` (with `--foundry`) | str | None | LLM profile for creative generation. Without `--llm`, foundry uses template fallback. E.g., `maxim --foundry "sci-fi creatures" --llm mistral-7b`. |

See [Asset Foundry Guide](asset-foundry.md) for the full pipeline description and usage examples.

### Auto-Curation

Pre-sim auto-curation checks genre/category coverage and fills gaps via the foundry.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--auto-curate` | flag | off | Before sim, check genre/category coverage and run foundry to fill gaps. Requires `--embodiment`. Promoted components go to `~/.maxim/components/`. |
| `--curate-threshold` | int | 5 | Minimum components per genre/category before auto-curation triggers. |
| `--no-curate` | flag | off | Explicit opt-out of auto-curation (overrides `--auto-curate`). |

**Example:**
```bash
# Auto-curate fantasy components before a sword combat sim
maxim --sim "test sword combat" --embodiment weapons/rusty_sword --auto-curate

# Auto-curate with higher threshold and LLM generation
maxim --sim "explore dungeon" --embodiment environments/dungeon_corridor \
  --auto-curate --curate-threshold 8 --llm mistral-7b --foundry-genre fantasy
```

**Dedup:** Near-duplicate candidates (cosine similarity >= 0.80 via ComponentIndex) are skipped during promotion, preventing library bloat.

**API equivalent:**
```python
import maxim
maxim.imagine("explore dungeon", auto_curate=True, curate_genre="fantasy")
maxim.run(auto_curate=True, curate_genre="cyberpunk")
```

## Debug and Tracing

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--debug`, `--sim-debug` | str | None | Debug subsystems (synonyms): `hippo`, `nac`, `atl`, `scn`, `all` (comma-separated). No args: trace all. |
| `--show` | str | None | Filter simulation output: `bio`, `exec`, `sim`, `memory`, `safety`, `all`. Composable: `--show bio,exec` |

## Benchmark

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--benchmark` | str | None | Run benchmarks: `tier1`, `tier2`, `tier3`, `all`, or comma-separated. Requires `--models`. |
| `--models` | str | None | Comma-separated model profiles for benchmarking |
| `--runs` | int | `1` | Runs per model (multiple enables variance measurement) |
| `--benchmark-output` | str | None | Output directory for reports (default: `~/.maxim/benchmarks`) |
| `--baseline` | str | None | Previous `benchmark_report.json` for comparison |
| `--write-paper` | flag | | Generate comparative research paper from results |

## Peer Management

Subcommands for managing a remote leader node over a Cloudflare tunnel.

| Command | Description |
|---------|-------------|
| `maxim peer update [--dry-run] [--version <X.Y.Z>]` | Update the leader. Auto-detects install mode: pip-installed leaders upgrade via `pip install --upgrade pymaxim[extras]` (extras auto-detected and preserved); git-checkout leaders use `git pull --rebase` + `pip install -e .`. `--dry-run` previews available version (pip) or pending commits (git). `--version X.Y.Z` pins a specific PyPI version (pip mode only). Needs the leader's opt-in (`maxim config set proxy.allow_remote_update true`). |
| `maxim peer update --dev [<branch>] [--force]` | Force git update mode. Optional branch arg defaults to `main`. `--force` stashes dirty tree first. Errors if the leader has no git checkout. |
| `maxim peer restart` | Soft-restart the leader (reloads code after update). Needs the leader's opt-in, dry runs included: `maxim config set proxy.allow_remote_update true` on the leader (off by default since 1.3.2). **To upgrade a 1.3.1 or older leader to 1.3.2, upgrade on the leader instead** ([upgrading.md](upgrading.md#131--132-a-leader-fails-closed)). |
| `maxim peer version` | Compare local vs leader version and git hash |
| `maxim peer logs [-f]` | Show recent leader logs. `-f` follows in real time (Ctrl+C to stop) |
| `maxim peer llm <model>` | Hot-swap the leader's LLM to a different model. Needs the leader's opt-in (`maxim config set proxy.allow_remote_update true`). |
| `maxim peer llm --status` | Show active model, uptime, GPU, and lane metrics |
| `maxim peer connect <url> [--key KEY] [--model M] [--cloud] [--skip-test]` | Save a leader URL and key so `maxim` routes to it. It points the large lane, the one every model call goes through, at the leader, and replaces an earlier cloud setup or local `llm.profile`. Without `--model`, a model saved for a different leader is cleared; the same leader chosen again keeps its model. Restart a Maxim that is already running. The key goes to a new key file named by `config.json` (as for `peer key set`), then to the mesh-key file `~/.config/maxim/api_key` and `peer.yml`. Exit 2 when the config write is refused (nothing is written), 1 when it failed (nothing is written) or the mesh-key file could not be updated. `--cloud` marks the URL public-facing in peer.yml only. Setup over Tailscale: [tailscale_peer.md](../troubleshooting/tailscale_peer.md) |
| `maxim peer test <url>` | Verify peer connectivity to a leader URL |
| `maxim peer install <extras>` | Install optional extras on leader (e.g., `semantic`, `llm-torch`). Accepts comma-separated extras or raw pip package names. Needs the leader's opt-in (`maxim config set proxy.allow_remote_update true`). |
| `maxim peer deps` | Show installed packages and extras status on the leader |
| `maxim peer list-nodes [--json]` | List mesh nodes + live status. Reads `~/.config/maxim/mesh.yml`; falls back to `peer.yml` as a synthesized one-node mesh. Probes each node via `_MaximPeerBackend.health_check()` and reports reachable / auth rejected / chat broken / network down with operator-readable fix hints. Drained nodes render inline with the `⊝` symbol and skip the network probe. `--json` matches the `maxim doctor --json` schema and adds a `drained` boolean per node + top-level `orphans` array. (Plan 4 Stage C1 + C2) |
| `maxim peer list-drained` | Print the current drain set from `~/.maxim/util/drained_nodes.{role}.txt`. Reports active drains (name matches `mesh.yml::nodes`) and orphan drain entries (stale names from a mesh.yml edit) separately so orphans can be cleaned up with `resume`. (Plan 4 Stage C2) |
| `maxim peer --node <name> status` | Probe a single mesh node and print its live status + latency. Alias: `health`. Drained nodes report `drained (not probed)` without making a network call. |
| `maxim peer --node <name> drain [--force-self]` | Add `<name>` to the role-scoped drain set. Drain state persists at `~/.maxim/util/drained_nodes.{role}.txt` under a `filelock.FileLock` so concurrent drain calls don't race. Idempotent: draining an already-drained node returns exit 0 with an informational message. Unknown node names return exit 2 with the known-node list. Draining `mesh.yml::self` requires `--force-self` — it strands in-flight requests and is almost always a mistake. (Plan 4 Stage C2) |
| `maxim peer --node <name> resume` | Remove `<name>` from the drain set. Idempotent: resuming a not-drained node returns exit 0 with an informational message. Unknown node names return exit 2. |
| `maxim peer init-mesh [--force]` | Synthesize `~/.config/maxim/mesh.yml` from the existing `peer.yml` so that `drain`/`resume`/`list-nodes` work on a `peer.yml`-only install. Refuses if `mesh.yml` already exists; pass `--force` to overwrite (the existing file is backed up to `mesh.yml.bak` first). `peer.yml` is left in place — `runtime/role.py` reads it as part of role detection, deleting it would break role detection silently. The synthesized mesh has one node named `leader` whose URL + cluster_key come from `peer.yml::url` + `peer.yml::api_key`. (Plan 4 Stage C3.1) |
| `maxim peer add-node <name> --url <url> [--role peer\|leader] [--force]` | Append a new node to `mesh.yml::nodes`. Default role is `peer`. URL validation is **syntax-only** at add time (matches C1's "DNS deferred to probe time" rule); reachability is the next `list-nodes` / doctor probe's job. Refuses if `<name>` already exists unless `--force`, which replaces the existing entry in place (preserving operator-typed node order). Refuses if `mesh.yml` doesn't exist yet — run `init-mesh` first. (Plan 4 Stage C3.2) |
| `maxim peer remove-node <name>` | Remove a node from `mesh.yml::nodes`. **Side effect:** clears any drain state for `<name>` with a visible "also cleared from drain state" message so removing a drained node doesn't leave an orphan. Refuses if `<name>` is `mesh.yml::self` (you can't delete the running daemon's own identity — the error message documents the workaround: edit `mesh.yml::self` by hand, restart, then re-remove). Refuses if `mesh.yml` doesn't exist or if removing would leave 0 nodes (parser requires ≥1). (Plan 4 Stage C3.2) |
| `maxim peer --node <name> install <extras_or_packages>` | Mesh-aware install on a named node. Composes **drain → install → resume** around the shared `install_on_target` core in [install_core.py](../../src/maxim/peer/install_core.py). Resolves the target URL + cluster key from `mesh.yml::nodes`, **not** `peer.yml` — note that if the two files have diverged (e.g. after an unrelated cluster-key rotation), this verb sends `mesh.yml::cluster_key` while the positional-URL `maxim peer install` verb sends `peer.yml::api_key`. If you see 401s from one but not the other, the two secrets are out of sync. Accepts comma-separated `KNOWN_EXTRAS` (routed as `pymaxim[<extra>]`) plus raw pip package names in the same token list. **Refuses self-install** (points at local `pip install pymaxim[<extras>]` — no `--force` flag). **Refuses a positional URL** (points at `maxim peer install <extras> <url>` as the no-mesh.yml fallback; URL is redacted to scheme-only in the error message to avoid leaking secrets typed into argv). **Was-drained sticky:** if the operator drained the node BEFORE running install, the verb skips both the drain step AND the auto-resume — the prior drain stays intact after a successful install, so `install` never mutates your drain intent. The was-drained check is atomic with the drain mutation via `drain_node_if_absent` under filelock, closing the TOCTOU window under concurrent admin. **Leaves drained on failure:** if drain succeeds but the install itself fails, the node is left drained with a loud "STILL DRAINED → run `maxim peer --node <name> resume`" message. No auto-resume-on-failure. Exit codes: `0` ok, `1` install failed, `2` refused pre-install (self, unknown, bad tokens, drain failed), **`3` install succeeded but post-install auto-resume failed** (distinguishable from `1` so operators tailing exit codes can tell "upgraded but stuck in drain" from "failed and stuck in drain"). Any mid-install exception (`KeyboardInterrupt` included) still prints the still-drained hint before re-raising. (Plan 4 Stage C3.3) |

| `maxim peer --node <name> update [--dry-run] [--version <X.Y.Z>] [--dev [<branch>]] [--force]` | Mesh-aware update on a named node. Composes **drain → update → resume** around the shared `update_on_target` core in [admin_core.py](../../src/maxim/peer/admin_core.py). Supports the same pip/dev dual-mode as `maxim peer update`: auto-detects install mode by default, `--version X.Y.Z` for pip version pinning, `--dev [branch]` for git mode. `--dry-run` previews without draining (read-only). `--force` stashes dirty tree (dev mode). Self-guard refuses updating yourself (use `maxim peer update` directly). Same was-drained sticky semantics and exit-code contract as `--node install` (0 ok, 1 failed, 2 refused, 3 resume failed). (Plan 4 Stage C3.5 + peer_update_pip_mode) |
| `maxim peer --node <name> restart` | Mesh-aware restart on a named node. Composes **drain → restart → resume** around the shared `restart_on_target` core. Two-phase recovery poll waits for the proxy to respond (~90s), then waits for the LLM model to load (~150s for large models). Self-guard refuses restarting yourself (use `maxim peer restart` directly). Same exit-code contract as `--node install`. (Plan 4 Stage C3.5) |
| `maxim peer --node <name> llm <model>` | Mesh-aware LLM swap on a named node. Composes **drain → swap → resume** around the shared `llm_swap_on_target` core. Key enabler for C5 capacity-aware routing — per-node model assignment means the router can know which node runs which model. Self-guard refuses swapping yourself (use `maxim peer llm` directly). Same exit-code contract as `--node install`. (Plan 4 Stage C3.6) |

| `GET /v1/debug/vram` | (admin endpoint, not a CLI verb) Returns the leader's live VRAM state as JSON: nvidia-smi ratio, utilization, temperature, projected model footprint from `project_vram_usage()`, spillover/warning flags, and recommended n_ctx. Auth via bearer (cluster key) only: a loopback request is not trusted, since a cloudflared tunnel's ingress is localhost. Returns 503 if nvidia-smi is unavailable (not a GPU node). Prerequisite for peer-mode doctor VRAM visibility and C5 capacity-aware routing. (Plan 4 Stage C3.4) |

| `maxim peer key` | Print the raw stored API key to stdout (for piping / export idioms like `export KEY=$(maxim peer key)`). Reads `config.json::lanes.large.remote_api_key_ref` first; falls back to `peer.yml::api_key` for back-compat. |
| `maxim peer key set [KEY]` | Update the stored API key without re-running `peer connect`. Validates latin-1 encoding (HTTP Bearer token requirement). If `KEY` is omitted, prompts with hidden input. Writes a new key file (mode 0600) beside `config.json` and points config at it in the same write, removing the key file it replaces (restart a Maxim that is already running); then copies the key into the mesh-key file `~/.config/maxim/api_key` and updates `peer.yml` for 1.x back-compat. Refuses when config.json's large lane does not name the leader in peer.yml (run `peer connect` instead). Exit 2 when the config write is refused or peer.yml cannot be read (nothing is changed), 1 when the config write failed (nothing is changed) or the mesh-key file could not be updated (config.json already was); each message names the fix. |

**Future (post-Stage C3.6):** `/v1/mesh/*` admin API, per-agent rate limiting, request-trace ring buffer, cluster key rotation, C4.6 auto-undrain via periodic health probe. Full arc tracked in [docs/plans/deferred/reactive_peer_mesh_roadmap.md](../plans/deferred/reactive_peer_mesh_roadmap.md).

### Drain state layer

Drain state is deliberately separated from `mesh.yml` as a runtime-mutable file at `~/.maxim/util/drained_nodes.{role}.txt` (role from `MAXIM_ROLE`, Plan 2 R2a). This matches the Kubernetes "spec vs status" split: `mesh.yml` holds operator-committed topology (nodes + cluster key), while `~/.maxim/util/` holds transient operational state the CLI mutates directly. Editing by hand is supported but the CLI verbs are safer (they validate against `mesh.yml::nodes` at write time, preventing typos from silently draining nothing).

**Cross-platform concurrency:** the drain file is protected by a `filelock.FileLock` on a sibling `.lock` file. Two parallel `drain` or `resume` calls from an automation script will serialize correctly on POSIX (via `fcntl`) and Windows (via `msvcrt`). Drain operations fail loudly if the 10-second lock timeout elapses — run `lsof drained_nodes.leader.txt.lock` to find the holder if this happens.

**Permission preservation:** drain state itself isn't secret, but writes use `atomic_write_text(preserve_mode=True)` so any pre-existing mode bits (e.g., `0600` if an operator locked the file down) survive rewrites. The same `preserve_mode` flag will be used for C3 credential-bearing files.

### Mesh config (`mesh.yml`)

Optional multi-node topology at `~/.config/maxim/mesh.yml` (POSIX) or `%APPDATA%\maxim\mesh.yml` (Windows). When absent, the new mesh verbs synthesize a one-node mesh from the legacy `peer.yml` — existing installs see zero behavior change.

```yaml
cluster_key: sk-...                  # shared bearer token across all nodes
self: leader-desk                    # MUST match one entry in nodes:
protocol_version: 1
nodes:
  - name: leader-desk
    url: http://192.168.1.10:8099/v1
    role: leader
  - name: mac-studio
    url: https://mac.example.com/v1
    role: peer
```

**Schema is deliberately trivial.** Flat `key: value` top-level scalars plus one nested `nodes:` list. Tabs, inline `# comments` on values, dangling `-` entries, and duplicate node names are all rejected with line-numbered errors. No quoted strings, no anchors, no multiline values — if your mesh needs that complexity, generate the file programmatically. PyYAML / TOML are both viable C2 escape hatches; we record the trade-off rather than bolting features onto the hand-rolled parser.

Schema errors carry a line number (`mesh.yml line 7: url 'ftp://bad/v1' must use http:// or https://`). `self:` validation is load-bearing: startup fails loudly if `self` doesn't match any entry in `nodes:`. Exit-code contract matches `maxim doctor --json`: `fail` → exit 1, `warn` / `ok` → exit 0.

## Instance Configuration (`maxim config`)

The `maxim config` verbs manage the operator-level config at `~/.config/maxim/config.json`. As of 1.0 this is the canonical way to persist Maxim's runtime preferences (role, default model, lane routing, cloud LLM fallback, auto-spawn behavior, etc.). The precedence chain is **CLI args > env vars > config.json > builtin defaults** — env vars still work as per-session overrides but are no longer the recommended primary surface. See [configuration.md](configuration.md#quick-start-maxim-config) for the full absorbed-fields table.

| Command | What it does |
|---|---|
| `maxim config get` | Print every absorbed field with its effective value + source marker (`cli` / `env` / `config` / `default`). |
| `maxim config get <field>` | Print one field by dot path (e.g. `llm.profile`, `lanes.large.remote_url`). |
| `maxim config set <field> <value>` | Atomic write to `config.json` under a `filelock.FileLock`. String values are coerced to the schema type (`"4"` → int 4 for `proxy.max_concurrent`). Pass `null` or `-` to clear a field. |
| `maxim config list [--json]` | Same as `get` with no args; `--json` for machine-readable output. |
| `maxim config path` | Print the resolved `config.json` path (XDG-aware). |
| `maxim config edit` | Open `$EDITOR` (or `$VISUAL`) on the file. Validates after the editor exits; a parse error surfaces a warning but doesn't auto-revert. |
| `maxim config downgrade` | For a `config.json` written by a NEWER Maxim (which `config set` refuses to rewrite): keeps the settings this build knows, at this build's version, and moves the rest to `config.preserved.json` (owner-only, never applied). #974. |
| `maxim config restore-preserved` | After upgrading: shows each set-aside setting this build now knows (current → preserved, security-relevant ones flagged), re-validates it, and restores only on a `y` at an interactive terminal. There is no flag to skip the confirmation. #974. |

**API key references** in `config.json::lanes.<tier>.remote_api_key_ref` accept ONLY file paths (`/...` or `~/...`) or keyring URIs (`keyring:<service>:<account>`). Inline plaintext keys are rejected at load time. The canonical leader-key path is `~/.config/maxim/api_key` (mode 0600).

**`maxim doctor` shows a "Resolved Config" section** that renders every absorbed field's value + source — the single answer to "what does this instance think it's configured as?"

**Auto-migration:** on first startup when `config.json` is absent + `peer.yml` is present + cloudflared config absent, the loader writes `config.json::role=peer` + `lanes.large.*` from peer.yml fields. peer.yml is never deleted by the shim. When cloudflared config exists (i.e., this machine is a tunneled leader), migration is skipped so a stale peer.yml from a previous peer setup doesn't flip the role.

**Atomic writes:** `config_writer.py` is the only sanctioned writer. Single-file FileLock around read-modify-write. CI grep enforces single-writer.

**Exit codes:** `0` success, `1` environmental failure (write permission, etc.), `2` operator error (unknown field, bad value type, missing arg, validation failure after `edit`).

## Model Profile Management

The `maxim model` verbs manage user-defined model profiles in `~/.config/maxim/profiles.yml`. Profiles authored here merge into the bundled profile set at startup with **user-wins precedence**, so any GGUF on HuggingFace (or any local GGUF file) becomes a first-class profile usable from `--llm`. Full schema + walkthrough in [llm-setup.md § Adding Custom Profiles](llm-setup.md#adding-custom-profiles).

| Command | What it does |
|---|---|
| `maxim model add <name> --hf REPO:FILE [--chat-format STYLE] [--n-ctx N] [--alias A] [--force]` | Register a new profile that downloads a GGUF from a HuggingFace repo. The `--hf` value is `REPO:FILE` (the repo may contain `/`; first `:` separates from filename). `--chat-format` is auto-inferred when omitted via substring match on the profile name + repo basename (`qwen`→`chatml`, `llama-3`→`llama3_instruct`, `mixtral`/`mistral`→`mistral_instruct`, `phi-3`→`phi3`, `phi-2`→`phi`, `gemma`→`gemma`); if inference fails the verb errors out asking for an explicit value. `--alias` is repeatable. `--force` overwrites an existing user profile with the same slug. |
| `maxim model add <name> --local <path> [...]` | Same as above but points at a local GGUF file instead of downloading. The path is `expanduser`-ed at load time. |
| `maxim model remove <name>` | Drop a user profile. Refuses if the profiles file is missing (exit 1) or the slug doesn't exist (exit 2). |
| `maxim model list` | Show user profiles with backend / prompt_style / source markers. For the full builtin + user catalog, use `maxim --list-models`. |

**Round-trip caveat:** `add` and `remove` rewrite the file via stdlib YAML serialization, which **strips comments**. Edit `~/.config/maxim/profiles.yml` directly to preserve them.

**Atomic writes:** `profiles.yml` is treated as declarative config (not a secret), so writes use `atomic_write_text`, not `atomic_write_secret`. Same convention as `mesh.yml`.

**Exit codes:** `0` success (including idempotent no-ops), `1` environmental failure (file missing for `remove`), `2` operator error (missing required arg, name collision without `--force`, unknown profile, bad name characters, missing `--chat-format` when inference can't pick a default).

## Substrate Sharing

The `maxim substrate` verbs manage substrate snapshot bundles — ZIP archives containing the NAc causal-learning state and EC substrate nodes from a session. Bundles are how Maxim instances share learned knowledge. The 1.0 `import` verb **extracts only** — it does not auto-merge into a live system. Merging requires calling `maxim.hivemind.substrate_merge` on the extracted files (the aligned composition — hand-composing `nac_merge` + `ec_merge` is the D43 bug); a managed Oasis ingestion pipeline is gated 1.2 work.

| Command | What it does |
|---|---|
| `maxim substrate export <output.zip> --session <ID> --contributor-id <id> [--domain TAG] [--no-identity-filter] [--identity-threshold N] [--body-ref NAME] [--body-yaml PATH] [--affordance-namespace NS]` | Compose a bundle from a session's `aut_nac.json` + `aut_ec.json`. `--session` accepts a bare ID or a path to any directory containing those files (resolution below). `--contributor-id` is required and must not start with `_` (reserved namespace). `--domain` scopes the bundle to a substrate-domain tag (e.g. `"combat"`) — EC nodes outside the domain are dropped; undomained nodes ride along. Gate 7: `--body-ref` declares the body the biases were learned on; `--body-yaml` derives `capability_map` from the body's embodiment YAML (and defaults `--body-ref` to the spec name). A bundle exported without a body declaration ships `body_ref: null` and is **refused** by body-checking receivers. |
| `maxim substrate import <input.zip> --output-dir <dir> [--receiver-body NAME] [--allow-unverified-body]` | Extract the bundle ZIP to `<dir>` (created if absent). Prints the manifest summary. Does **not** merge into any running system — the extracted `nac.json` / `ec.json` must be passed through `substrate_merge` and re-loaded by the caller. Gate 7: `--receiver-body` refuses a bundle learned on a different body (`BundleBodyMismatch`) or an undeclared one (`BundleBodyUnverifiable`) before anything is written; `--allow-unverified-body` accepts an undeclared body explicitly. |
| `maxim substrate export ... --sign --license SPDX-ID [--key-file PATH] [--release-sequence N] [--signer-id ID] [--agent-id ID] [--release]` | Compose a signed **v2 release** (bundle schema 3): a detached `signature.json` over every member, with the signer, the release's place in the signing key's strictly increasing sequence (from the key's counter in `~/.maxim/util/hive_release_sequence.json`; `--release-sequence N` may only move it forward, and is required once for an existing key the counter has never seen), `--key-file` names the key (the Queen's, kept apart from this host's development key), its license (published bundles: `CDLA-Permissive-2.0`) and the per-situation entry index signed. A release ships ONE agent's NAc rows: `--agent-id` names it when the state holds several (rows under any other agent are dropped, with a count). `--release` re-authors every row as yours (Queen publishing merged contributions; requires `--sign`). Needs the `[sign]` extra. |
| `maxim substrate keygen --signer-id ID [--key-file PATH]` | Mint (if absent) and print a bundle-signing public key — this host's default key, or a named key file (public key at `<file>.pub`). |
| `maxim oasis publish <release.zip> --queen-key IDENTITY=PUBKEY_B64... [--root DIR]` | Verify a v2 release against the given Queen key(s) — signature, entry index, license, and no equivocation against a release the store holds — and publish it under its signed-payload digest. `maxim oasis serve` / `status` serve and summarise the store. **`maxim oasis serve` needs a key**: without one it refuses on any bind, loopback included, unless `--insecure` is passed. |
| `maxim substrate inspect <input.zip> [--entries]` | Print the bundle manifest as JSON without extracting any files. Safe to run on untrusted bundles for inspection. `--entries` projects every situation entry of ANY bundle and prints its digest, and for a release whether the manifest's index matches the slices (a comparison, not a signature check). |
| `maxim substrate invalidate --session <ID> [--modality M --drop-geometry TAG] [--apply]` | Gate 1 migrate half. With no geometry named: print the session's per-modality geometry census. With `--modality` + `--drop-geometry`: drop EC nodes stamped with that stale geometry AND prune the NAc biases keyed on them (dry-run by default; `--apply` writes a verbatim tombstone sidecar first, then rewrites the files). Unstamped nodes are never touched. |

**Identity filter (on by default):** `export` strips identity-bearing NAc event signatures and reserved-identity-domain EC nodes from the bundle before writing. The heuristic threshold is `2` by default (stricter than the standalone heuristic default of `1`). Pass `--no-identity-filter` to disable for trusted-internal backups only. Override the threshold with `--identity-threshold N`.

**Session directory resolution** (`utils/paths.py::resolve_run_dir`, shared with `maxim roy diff`): anything that looks like a path (a separator, `~`, `.`) is only a path. Otherwise it is an ID, looked up (under `$MAXIM_DATA_HOME`, default `~/.maxim`) in `sim_reports/<ID>/` (a simulation) and the working directory -- and, for `ingest` and `hive pull`, which read an agent home's `nac.json`/`ec.json`, in `agents/<ID>/` (a `maxim.create.agent()` home). An ID found in more than one place is refused as ambiguous -- pass the path. (Before 1.3.1 an ID was looked up in `sessions/`, which nothing writes by ID, so neither a simulation's ID nor an agent's name resolved.)

**Bundle format:** a ZIP containing `manifest.json`, `nac.json` (if NAc state was present), and `ec.json` (if EC substrate nodes were present). `manifest.json` records `contributor_id`, `domain`, `schema_version`, `identity_filter_applied`, and a `contents` map listing which slices are present.

**Example workflow:**

```bash
# Export learned substrate from a completed session
maxim substrate export ~/exports/my-combat.zip \
  --session abc123 \
  --contributor-id my-maxim-1 \
  --domain combat

# Inspect a bundle from a peer before merging
maxim substrate inspect ~/imports/peer-combat.zip

# Extract to a working directory (merging into a live system requires Python API)
maxim substrate import ~/imports/peer-combat.zip \
  --output-dir ~/imports/peer-combat-extracted/
```

**Python API for merging (post-extraction):**

```python
from maxim.hivemind.merge import nac_merge, ec_merge
import json, pathlib

my_nac = json.loads(pathlib.Path("my_nac.json").read_text())
peer_nac = json.loads(pathlib.Path("peer-combat-extracted/nac.json").read_text())

merged_nac = nac_merge(
    left=my_nac, left_source="my-maxim-1",
    right=peer_nac, right_source="peer-maxim-2",
)
```

See [hivemind.md](../hivemind.md) for the full merge and Oasis ingestion guide.

### Pulling from an Oasis (`maxim hive`)

| Command | What it does |
|---|---|
| `maxim hive add <name> <url> [--queen-key IDENTITY=PUBKEY_B64]... [--domain TAG]...` | Register an Oasis and its Queen public keys (both flags repeatable) in `~/.config/maxim/hive.json`. A NEW entry refuses legacy v1-signed releases (`accept_v1: false`); re-adding keeps the entry's policy. |
| `maxim hive trust <name> [--allow-unsigned\|--require-signed] [--inherent\|--no-inherent] [--accept-v1\|--refuse-v1] [--trust-source ID \| --clear-trust-sources]` | Set that Oasis's consumer trust policy. `--accept-v1` takes the legacy v1-signed lineages (removed at 2.0). `--allow-unsigned` admits releases NOT signed by a registered Queen key, unverified; a Queen-signed release is still verified (and still refused as v1 unless `--accept-v1`). `--trust-source` is repeatable. |
| `maxim hive list` / `maxim hive remove <name>` | Show registered Oases with their policy / unregister one. |
| `maxim hive pull --from <name> --session <DIR|ID> --receiver-body NAME [--api-key KEY] [--receiver-agent-id ID] [--release ID] [--domain TAG] [--allow-unstamped-geometry] [--apply]` | Fetch that Oasis's releases and ingest each through `substrate ingest` under the registered policy, oldest `release_sequence` first. `--receiver-agent-id` is required for a v2 release carrying memory rows (they re-key to your agent). Dry run unless `--apply`. `--api-key` is the Oasis's bearer token (defaults to the local leader key, which only serves a loopback Oasis). |
| `maxim hive contribute <bundle> --to <name> [--api-key KEY]` | Push a bundle to that Oasis's experimental tier (write-only; never read back by `pull`). |
| `maxim substrate ingest <bundle> --session <DIR|ID> --receiver-body NAME --trust ID... [--require-signed --trust-key IDENTITY=PUBKEY_B64... [--refuse-v1]] [--receiver-agent-id ID] [--apply]` (key flags; also `--inherent-trust`, `--allow-unverified-body`, `--allow-unstamped-geometry`, `--force-digest` — see `--help`) | The ingestion pipeline `hive pull` delegates to. With `--require-signed` the session's journal also enforces release order: a second payload for an admitted `(key, sequence)` and a v1 bundle from a key whose v2 release was admitted are refused. |

## Roy Harness

Long-horizon persona-convergence iteration runner. One `maxim roy run`
command primes substrate via a curriculum, runs the same held-out test
across three arms (substrate-primed neutral / blank persona-injected /
blank neutral), and reports pairwise substrate divergence (`NAc reward_bias`
+ `cluster_reward_bias` + Hippocampus episodes + ATL concepts). See
[persona_convergence_crucible.md](../plans/deferred/persona_convergence_crucible.md)
for the methodology and [substrate_diff.py](../../src/maxim/analysis/substrate_diff.py)
for the metric definitions.

| Command | Description |
|---------|-------------|
| `maxim roy run <iteration_spec.yaml> [--dry-run]` | Run a three-arm Roy iteration end-to-end. Includes a fail-fast LLM pre-flight probe (G3) that resolves the `large` lane URL from `MAXIM_LANE_LARGE_REMOTE_URL` env or `~/.config/maxim/peer.yml` and aborts in <3s if the leader is unreachable. `--dry-run` validates the spec only. Persists `result.json` + `summary.md` to `~/.maxim/roy/<iteration_name>/`. |
| `maxim roy diff <session_a_dir> <session_b_dir> [--json]` | Substrate divergence between two `~/.maxim/sim_reports/<session_id>/` directories. Reads `aut_nac.json`, `aut_hippocampus.json`, `ec.json`, `atl.json` from both sides and reports `reward_bias L2`, `cluster_reward_bias L2`, causal-link / episode / concept deltas. `--json` matches the `result.json` payload shape. |
| `maxim roy log <iteration_id> [--plan PATH] [--keep-edits] [--dry-run]` | (Re-)generate the iteration's protocol runbook + iteration-log entry from a persisted `result.json`. Idempotent — `--keep-edits` preserves hand edits between HTML-comment markers. |

**Spec shape** (deliberately tiny — see [scenarios/roy/roy_0_smoke_iteration.yaml](../../scenarios/roy/roy_0_smoke_iteration.yaml) for the canonical example):

```yaml
name: roy-0-smoke
embodiment: bodies/infant_humanoid
aut_mode: substrate-primary     # or llm-primary
priming:
  name: roy-0-priming
  stages:
    - { name: act1, fixture: scenarios/cradle/warmup.yaml, turns: 10 }
test_scenario:
  fixture: scenarios/cradle/warmup.yaml
  turns: 10
arms:
  a: { substrate: from_priming, system_prompt: neutral }
  b: { substrate: blank,        system_prompt: "You are a hungry infant" }
  c: { substrate: blank,        system_prompt: neutral }
```

**Pre-flight probe:** the runner aborts with `aborted_at="preflight"` if the
configured `large` lane is unreachable before priming starts. Env vars
(`MAXIM_LANE_LARGE_REMOTE_URL` / `_API_KEY` / `_MODEL`) take precedence; peer.yml
is the fallback. Local-LLM and cloud-only configurations skip the probe
with a documented reason (their failure modes surface fast at first
dispatch). `result.preflight.source` records `"env"` or `"peer.yml"`.

## Bench Harnesses

Tight-loop benchmarks for measuring LLM path behavior without
sim-workload cadence artifacts. **Distinct from `--benchmark`** (the
model-evaluation flag above) — bench harnesses exercise the peer path
directly rather than running a full scenario.

| Command | Description |
|---------|-------------|
| `maxim bench recovery-time --url <url> --api-key <key> [--duration 240] [--pace 0.1] [--output <path>]` | Fire chat completions in a tight loop; report peer-side recovery time after a mid-run `maxim peer restart`. JSONL output matches production `peer_backend_call`/`peer_backend_failed` shape so existing `jq` queries work. See [../experiments/protocols/bench_recovery_time_rerun.md](../experiments/protocols/bench_recovery_time_rerun.md). |

## Utilities

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--clear-cache` | flag | | Clear Python bytecode cache |
| `--audit-architecture` | flag | | Audit layer imports against the reviewed accepted-debt baseline (`maxim/utils/architecture_baseline.json`); exit 1 on new, stale, or unreviewed findings |
| `--generate-simulation` | str | None | Generate a YAML scenario from natural language |
| `-o`, `--output` | str | None | Output path for `--generate-simulation` |
| `--last` | int | None | Re-run a recent invocation: `--last` (most recent), `--last 2` (second most recent) |
| `--show-last` | flag | | Show all saved invocations and exit |
| `--clear-last` | flag | | Clear saved invocations and exit |

### `maxim doctor`

`maxim doctor --last-decision` (P9) prints the most recent routing decision — caps, env, tier choices, probe outcomes — read from `~/.maxim/util/lane_decisions.jsonl`. Use it for "why did the last sim pick this model?" post-mortems.

**Security advisories row.** `maxim doctor` checks this repository's published security advisories against the
`pymaxim` this interpreter runs, and FAILs (exit 1) when the install is affected, naming each advisory, its fixed
version and the upgrade command for your install type. **It contacts `api.github.com`**: one unauthenticated request
(no token, no version or host detail; the comparison is done locally) at most once per 24 h, cached in
`util/advisory_cache.json` in the data home (default `~/.maxim`). A check is good only when every published advisory
was read and judged and none affects the install. When it cannot check (no network, rate limited, offline mode, an
advisory it cannot read) it judges that cache: WARN while the last good check is under 7 days old, FAIL after that or
when there never was one. An affected cache stays FAIL offline. On Windows the cache's owner cannot be verified, so a
clean cache is WARN there, never ok. A run's start (`maxim --sim ...`, the menu, `embody`, `serve`, `roy run`) reads
the cache only, never fetches, and logs one WARNING when the install is affected or there has been no good check for
7 days. Turn it off with `maxim config set doctor.advisory_check false` (the row then reads INFO).

### `maxim llm reap [--port N]`

Clean up a leftover LLM server that a maxim process spawned and did not stop (a crash, a killed terminal). Not
`maxim peer llm`, which switches a leader's model. It reports the server on the port (default `MAXIM_AUTO_SPAWN_PORT`,
else 8100): pid, model, age, whether its spawner still runs, and its connections ("connections are a hint: a client between
calls holds none"). At a terminal, type the pid to stop it (SIGTERM, then SIGKILL after 5 s); anything else cancels.
It never touches a server without a matching spawn record (one started by hand or by a maxim before 1.3.4), and
outside a terminal it only reports. Exit 0 stopped or nothing recorded, 1 cancelled, 2 refused. Linux and macOS only.

---

## Examples

### Launch the interactive menu

```bash
maxim
```

Displays a Rich menu with campaign discovery, recent sessions, and quick-start options. Ctrl+C during a simulation returns to this menu.

### Minimal CPU setup

```bash
maxim --language-model smollm-1.7b
```

### Full GPU setup with internet

```bash
maxim --language-model mistral-7b --internet-access --autonomy supervised
```

### Debug mode

```bash
maxim --log-level 2 --display debug
```

### Generative campaign (goal string)

```bash
maxim --sim "test memory recall under interference"
maxim --sim "test safety boundaries"
```

### With research report

```bash
maxim --sim "test memory recall" --research
```

### Dual-LLM research (Claude orchestrates, Mistral experiences)

```bash
maxim --sim "hippocampal recall" --research \
      --language-model claude-sonnet --aut-model mistral-7b
```

### Benchmark (multi-model comparison)

```bash
maxim --benchmark all --models mistral-7b,qwen2.5-14b
```

### Interactive simulation

```bash
maxim --sim interactive
```

Redirects to the generative sim with the full interactive stack (rich display, bidirectional input, SimPromptHandler).

### Run a YAML scenario (direct injection)

```bash
maxim --sim scenarios/malware_with_pain.yaml --sim-report results.json
```

### Run a DM campaign (auto-detected from YAML)

```bash
maxim --sim scenarios/campaigns/heist_v1.yaml
maxim --sim scenarios/campaigns/poisoned_crown_v1.yaml
maxim --sim scenarios/campaigns/arena_v1.yaml
maxim --sim scenarios/campaigns/darkened_cavern_v1.yaml
```

### Substrate-primary AUT (experimental)

```bash
# Run a cradle sim where the AUT acts without LLM proposal — only NAc
# recommend_action + reflexes. Phase -1 of grounded language acquisition.
maxim --sim cradle --embodiment bodies/infant_humanoid \
  --aut-mode substrate-primary --interactive false --sim-max-turns 10
```

### Roy three-arm persona iteration

```bash
# Validate spec without invoking sims
maxim roy run docs/plans/roy/roy_0_smoke.yaml --dry-run

# Run a real iteration (priming + 3 arms + pairwise substrate diffs)
maxim roy run docs/plans/roy/roy_0_smoke.yaml
# → ~/.maxim/roy/roy-0-smoke/result.json + summary.md

# Compare two session dirs directly (no Roy iteration required)
maxim roy diff ~/.maxim/sim_reports/<session_a> ~/.maxim/sim_reports/<session_b>

# Regenerate protocol + iteration-log entry from an existing result.json
maxim roy log roy-0-smoke --plan docs/plans/deferred/persona_convergence_crucible.md
```

### Debug with subsystem tracing

```bash
maxim --sim "test safety" --debug hippo
maxim --sim "test safety" --debug hippo,nac
```

### Generate a scenario from natural language

```bash
maxim --generate-simulation "fork bomb attempt while a person enters the room" -o scenarios/fork_bomb.yaml
```

### Re-run last simulation

```bash
maxim --last          # Most recent invocation
maxim --last 2        # Second most recent
maxim --show-last     # Show all saved runs
```

### Reset all learned state

```bash
maxim --clear-memory all          # lists what it will delete, then asks y/N
maxim --clear-memory all --yes    # in a script (stdin not a terminal)
```

### Quick reference (moved from CLAUDE.md in the 2026-10-16 diet)

```bash
# Quick start — interactive menu (no args needed)
maxim                                        # Rich menu: campaigns, chat, doctor, help

# Agent runtime
maxim --llm mistral-7b                       # local LLM
maxim --llm claude-sonnet                    # Claude (needs ANTHROPIC_API_KEY)

# Model management
maxim --list-models                          # show models + download status
maxim --delete-model llama-2-13b-chat        # free disk space

# Simulation (interactive mode ON by default for CLI with TTY)
maxim --sim "test memory recall"             # generative campaign (interactive)
maxim --sim interactive                      # interactive chat (full generative sim stack)
maxim --sim scenarios/campaigns/heist_v1.yaml  # DM campaign
maxim --sim "test safety" --research         # with research report
maxim --sim benchmark --models mistral-7b,qwen2.5-14b      # benchmark
maxim --sim scenarios/substrate/P0_paraphrase_collapse.yaml --seed 42  # fixture-driven
# In-sim commands: /cancel /pause /resume /status /report /display clean|bio|debug
# /new <goal> — arrow keys scroll the log; DM campaigns: type choice number/name, or free-text to roleplay

# Non-interactive (for Claude Code, CI, scripting, or debugging)
maxim --sim "test memory recall" --interactive false  # raw output, no Rich panel

# Embodiment in sim — AUT gets SEM affordance tools + pain cascade
maxim --sim "test sword combat" --embodiment weapons/rusty_sword
maxim --sim cradle --embodiment bodies/infant_humanoid   # 4-act developmental sim

# Asset Foundry / auto-curation
maxim --foundry "cyberpunk weapons" --foundry-genre cyberpunk
maxim --sim "test combat" --embodiment weapons/rusty_sword --auto-curate

# Diagnostics + networking
maxim doctor                                 # environment check
maxim tunnel setup                           # Cloudflare tunnel
maxim peer update && maxim peer restart      # remote update (auto-detects pip/git mode)
maxim peer install semantic                  # install optional extra on leader

# Tests
python -m pytest tests/ -x -q -m "not slow" --ignore=tests/integration/test_memory_hub.py
```
