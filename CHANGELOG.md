# Changelog

All notable changes to pymaxim will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Note (2026-05-11, updated 2026-06-06):** versions 0.6.0 → 0.8.1 shipped to PyPI without
> matching CHANGELOG entries. The summaries for that window live in
> [docs/plans/v1_refinement.md](docs/plans/v1_refinement.md) and the
> [HTML roadmap](docs/archive/html-guides/maxim-roadmap.html). The 0.9.0 entry below
> picks up the convention again.

> **Note (2026-08-07, corrected 2026-08-19):** versions 1.0.1 → 1.0.6 were version
> bumps in-repo WITHOUT CHANGELOG entries, git tags, **or PyPI publication — PyPI's
> latest `pymaxim` release is 1.0.0**; the original form of this note ("shipped to
> PyPI") was itself false. The entries below were reconstructed from the git history
> during the 1.1 release-truth pass (roadmap item 2); annotated tags
> `v1.0.1`–`v1.0.6` were created at the verified version-bump commits at the same
> time. **Update 2026-08-24:** 1.0.9 was published to PyPI on 2026-08-23 (tag
> `v1.0.9` at `5cb4413b`), so the "latest release is 1.0.0" statement above is
> historical (true as of 2026-08-19).

## [Unreleased]

## [1.3.7] - 2026-12-29 — "What stays home"

An early security release. It tightens what may be sent to a cloud model, what a link in a project folder can reach,
which requests may pass through a proxy, and which leader a saved key is sent to. It also makes Claude work again on a
fresh install, counts Claude spend in full, and shows the model what its `search_code`, `bash` and `run_tests` calls
returned. It carries no new behavioural claim: T1-2 ships STALE under `release-1.3.7-T1-2`.
- **Read the Security section first**, then
  [Upgrading](https://github.com/dennys246/Maxim/blob/v1.3.7/docs/announcements/release_1_3_7.md#upgrading) in the
  release notes: some setups need a key rotation, a new leader setup or a changed folder. That page is the full list.
- **Breaking:** the three places under Breaking (`--resume-sim`, #932; the embedder's follow-up channel, #835; `rng=`
  in `maxim.default_network`, #1305). Some setups that ran before are also refused or behave differently: a linked
  `.maxim_workspace` or workspace subfolder (#1811), a simulation whose sandbox cannot be built (#1596), a redirecting
  model server marked `allow_local_endpoints`, a non-embodied `launch.mode` in `robots.yaml` (#1806), and piped text as
  a simulation's own answer (#1944). A run that uses only cloud models no longer gets a model's review of code.
- **Experiment runs shift:** the same `--seed` gives a different sequence (#1305), prompts now carry tool results
  (#2057), and Claude token totals include cache reads and writes (#2053). Do not compare new runs with old ones.
- **New warnings:** no Python `warnings` warning. Several log warnings are new; the release notes list the main ones.
- **Experimental:** the device registry's `maxim embody <name>`, `maxim discover` and `maxim device relocate` (#1806).
- **Known defects** ship under committed owner exceptions in `docs/plans/silent_wrong_exceptions.json`, each with the
  change that fixes it.

### Breaking

<!-- changelog.d/1305-movement-helpers-rng.breaking.md -->
- **`maxim.default_network`'s `compute_dynamic_duration`, `compute_opposite_position` and
  `suggest_exploration_direction` require a keyword-only `rng=`** (#1305): the generator their jitter draws from,
  so they never draw from the process-global `random` stream. A call without it raises `TypeError`. To migrate,
  pass your own generator, e.g. `rng=random.Random(seed)` (or an owned one from
  `maxim.utils.seeding.owned_rng("<your owner key>")` to derive it from `seed_all`).

<!-- changelog.d/835-followup-channel.breaking.md -->
- **An embedder's LLM worker and context code must follow the typed follow-up channel** (#835):
  - `submit_context` now receives an `accompanying_followup=` keyword (a tool result riding a new input's request). A
    worker with a fixed signature raises `TypeError` on every submit: add the parameter (default `None`) and pass it to
    `LLMRequest`, or accept `**kwargs`.
  - `StructuredContext.append_cli_input` (added in 1.3.6) is removed: nothing in Maxim appends to `cli_inputs` any more.
    Set `cli_inputs` and `cli_input_origins` together instead, keeping them the same length.

<!-- changelog.d/932-resume-sim-lookup.breaking.md -->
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

### Security

<!-- changelog.d/1596-sandbox-fail-closed.security.md -->
- A simulation whose sandbox cannot be built now refuses to start, with `SandboxUnavailable` and exit 2, instead of running on with no sandbox (#1596). Before, an explicit `--sandbox docker` with the Docker daemon unreachable, or the default `--sandbox auto` with a daemon that could not start the container (an image it could not pull, a full disk), logged one warning and ran the agent with its file tools in your working directory. `--sandbox auto` still falls back to a host tmpdir sandbox when no daemon answers; pass `--sandbox tmpdir` to choose it outright. A sandbox that fails partway through starting is now cleaned up, its container stopped and its workspace removed, and Maxim now removes, by name, the container that a `docker run` which fails, times out or is interrupted may have created.

<!-- changelog.d/1811-linked-workspace.security.md -->
- Maxim now refuses to start its file tools, in every operational mode, when the `.maxim_workspace` folder, one of its
  subfolders, or an explicit containment root is a symbolic link, and it never reads its own notes, or writes or clears
  its plan files, through a link (#1811). The automatic reading of project files a request mentions skips a link that
  leads outside the project or to a hidden file or folder. A run started in a directory with a linked `.maxim_workspace`
  or workspace subfolder now stops with a message naming the path, even if you made the link on purpose and it ran
  before. `maxim serve`, the console and `maxim.run()` check the `.maxim_workspace` folder of the directory they were
  launched from, and the whole workspace of the folder they work in. Replace the link with a real directory (move or
  copy its contents in), or remove it.

<!-- changelog.d/1825-launch-dir-config.security.md -->
- The keyboard and voice-command responses (`key_responses.json`, `phrase_responses.json`) and the transcription
  settings (`whisper.json`) are no longer read from the directory Maxim was started in, where an agent or a cloned
  repository could plant them (#1825). Maxim reads them from `~/.maxim/util/` (or the file an env override names).
  For the two response files that is a new location: they had no data-home lookup before, though the docs already
  named it. A copy left in the launch directory is ignored with one warning naming where to move it. In a source
  checkout, a `~/.maxim/util/` copy now wins over the checkout's own `data/util/` copy. An agent's file tools can no
  longer write the `~/.maxim/util/` copies.
- Prompt templates are no longer looked up in the launch directory either, and a missing bundled copy is looked up
  only in a source checkout's own `data/prompts/`, not in any directory above the installed package.
- The webhook API server (`maxim.comms.api.create_api_app`) no longer loads a `.env` file. It called python-dotenv's
  `load_dotenv()`, which searched the launch directory (or the installed package's directory) and every directory
  above it, so a planted `.env` could set `MAXIM_COMMS_ENABLED`, the Twilio credentials or `MAXIM_API_TOKEN`. If you
  kept those in a `.env`, export them in the shell or service that starts Maxim instead (for example
  `set -a; . ./.env; set +a`).

<!-- changelog.d/cloud-residual-private.security.md -->
- **The safety review of code is never sent to a cloud model.** The review prompt holds the code whole, and it was sent
  to whichever model the run used, under every redaction policy. It now goes to a self-hosted model only: an in-process
  model, a Maxim peer, or a server flagged `allow_local_endpoints` whose URL can only reach a private network: no proxy
  carries it, and an `https://` address is a private IP address or `localhost`. A server set as a lane's remote URL
  counts as your own peer, so do not put a cloud vendor's address there. An `http://` peer that a proxy carries does not
  count unless `NO_PROXY` lists its host. With none, the built-in patterns decide alone, so a run that uses only cloud
  models no longer gets a model's review.
- **The names of the objects the camera sees are private.** `=== Current Observation ===` and the results of
  `focus_interests`, `novelty_track` and `scene_summary` are withheld from cloud models under `standard` and `strict`;
  `relaxed` sends them. The three tools' log lines no longer name them.
- **Remembered text no longer reaches a cloud model through a tool whose result is otherwise open.** `examine`,
  `observe_actions` and the end-of-simulation report could repeat a file, a memory or a message. Only that part is now
  withheld, by its own class: the present scene, the other actions and what the agent said are still sent, also when a
  part may repeat a command's output. `sense_tools`, the replanning prompt and the reflection on a failed tool follow
  the same rule. `explain` is private as a whole. In a follow-up these parts come after the rest of the result;
  self-hosted models still see them, and the length limit does not count their markers.
- A blocked cost budget no longer drops an OpenAI-compatible server flagged `allow_local_endpoints` from the local
  fallback.

<!-- changelog.d/command-text-class.security.md -->
- **A command's output is withheld from cloud models wherever it is repeated.** The result of a command tool was already
  never sent to a cloud model. Short previews of it in the history sections, and copies read back from memory, learned
  predictions, reflections and summaries, were sent under the `relaxed` policy. They are now withheld under every
  policy. Text whose tool is no longer known, such as history restored from disk, is withheld too. Under `relaxed`,
  short previews of results from tools that read stored text back are therefore withheld as well, and so are previews
  recorded under a name such a tool also answers to (`web_search`, `internet_search`, `look`, `inspect`, `research`).
  Self-hosted models are still sent it, within the same length limits as before. Not detected: a model's own rewording
  of a command's output, and a command's output that was saved to a file and read back.
- **A simulation campaign no longer sends a tool's raw result to a model to work out what the player chose.** When the
  player acted without speaking, the whole result was put in that prompt, under every policy. The model now sees only
  the player's words and the names of the tools called.
- `explain` could repeat a learned link that held a command's output, and is now withheld when it does. A simulation's
  log line for a result that repeats a command's output shows only its length and a digest.

<!-- changelog.d/leader-proxy-client-bounds.security.md -->
- **The LeaderProxy bounds what an unauthenticated client can hold**: a connection that sends no request within
  30 s, or does not finish its request line and headers within 30 s of their first byte, is closed; a connection is
  kept alive only after a request on it authenticated, then up to 100 s idle; at most 124 + the admission cap
  (128 by default) client connections are open at once, and more are closed unserved. Before, every idle or slow
  connection held a handler thread with no limit on time or number. Large responses are written in slices, so a
  30 s socket timeout bounds a stalled reader and not a slow one. Closing
  the proxy server now ends the client connections still open, so a kept-alive connection's handler thread no
  longer outlives it.

<!-- changelog.d/local-server-redirect.security.md -->
- A model server marked `allow_local_endpoints` is now held to the scheme, host and port of its `base_url`: a redirect to
  anywhere else is refused, and a redirect to another path on it still works. If your server redirects `http://` to
  `https://`, or to another address, set `base_url` to the final URL.

<!-- changelog.d/loopback-no-proxy.security.md -->
- Maxim's own HTTP requests to this machine (127.0.0.0/8, `::1`, `0.0.0.0`, `::`, `localhost`) no longer go through a
  configured HTTP proxy. Every other host still uses the proxy as before. If you ran Maxim 1.3.6 or earlier with a proxy
  configured, rotate your keys after upgrading: see Upgrading in the release notes.

<!-- changelog.d/mesh-over-cloud.security.md -->
- **Choosing a leader now replaces an earlier cloud setup**: the console's mesh setup and `maxim peer connect` left the
  saved cloud model in `config.json`, where it outranks the leader, so conversation text could keep going to the cloud
  provider. Both now clear the large lane's `placement`, a cloud `llm.profile`, and the `cloud.enabled=true` that came
  with them; an explicit `cloud.enabled=false` stays. A leader chosen in the console also makes that running
  `maxim serve` drop the cloud model it picked from an API key at startup; after `maxim peer connect`, restart a Maxim
  that is already running. A cloud fallback you configured in `llm.json` or with `--cloud-fallback` still applies.
  **Updating does not repair a config already in this state**, because choosing cloud after a leader writes the same
  file. In most cases `maxim doctor`, `maxim peer show` and the log now say when a saved cloud model can be used instead
  of a configured leader. To use the leader, set it up again in the console or with `maxim peer connect <url>`.

<!-- changelog.d/peer-test-key-scope.security.md -->
- `maxim peer test <url>` and `maxim doctor --as peer <url> --retry` send a configured key only to the leader Maxim is
  configured to use. `maxim peer test` takes `--key` for a different address, and says on a 401 whether a key was sent.

<!-- changelog.d/prefetch-private-section.security.md -->
- **Files read ahead for a typed request now follow the cloud redaction policy.** When a line typed at the terminal
  names a workspace file or a topic, Maxim reads the matching files before the model is asked. Their text went to a
  cloud model under every policy, the default included. It is now one private section, treated as a `read_file` result
  is: `standard` and `strict` withhold it, `relaxed` sends it. The hint to write without reading first is withheld with
  it. An action you asked to change is private in the same way, because its parameters can hold a whole file; your own
  request is still sent. Self-hosted models still see both. Blank lines in shown files are now marked, with a note that
  says so.

<!-- changelog.d/robot-proxy-check-websockets-16.security.md -->
- **The robot connection's proxy check works with `websockets` 16 and later**: `websockets` 16.0 moved its proxy
  resolver from `websockets.uri` to `websockets.proxy`, and the check took the missing resolver to mean a
  `websockets` older than 15, which never uses a proxy. On an install where `websockets` 16 or later sits beside the
  robot SDK (the SDK's own requirement stops below 16, so this takes an override or a later SDK), a robot connection
  that a proxy setting (`socks_proxy`, for example) sent through a proxy could pass as direct. The check now picks
  the resolver by the imported `websockets` version and refuses the connection when the version does not parse or
  its resolver is not where that version keeps it. The `websockets` tests no longer need `requests`, so they cannot
  skip for it; the CI unit lane now installs `requests` (a workflow test pins that), so the test of its own resolver
  runs too.

<!-- changelog.d/search-code-links.security.md -->
- `search_code` now applies the allowed directories to every file it finds, not only to the folder it is asked to search,
  as `read_file` and `glob` do. A link it finds to a file outside them is skipped, and so is one into a hidden folder,
  unless the link sits in that folder too. A link it cannot follow no longer ends the search.

### Added

<!-- changelog.d/1295-doctor-advisory-check.added.md -->
- **`maxim doctor` checks published security advisories against this install** (#1295 piece 1): a "Security
  advisories" row FAILs when the installed `pymaxim` is affected by one of the repository's published advisories,
  naming each one, its fixed version and the upgrade command for the install type. It makes one unauthenticated
  request to `api.github.com` (no version or host detail; the comparison is local) at most once per 24 h, cached in
  `util/advisory_cache.json` in the data home (default `~/.maxim`); a check is good only when every published
  advisory was judged and none affects the install. When it cannot check, the row is WARN while the last good check is under 7
  days old and FAIL after that or when there never was one. `maxim.diagnose()` and a run's start read the cache only
  and never fetch; a run's start logs one WARNING when the install is affected or unchecked for 7 days. Off switch:
  `maxim config set doctor.advisory_check false` (config format 1.8). `packaging` is now a core dependency.

<!-- changelog.d/1944-run-evidence-answers.added.md -->
- **A sim report's run evidence now counts operator text and prompt answers** (#1944, PR B3): the sealed
  `report.provenance["run_evidence"]` stamps `operator_injections`. It counts every line the operator's stdin reader
  takes (commands included), every answer delivered to the AUT's prompt, and every line the run's own
  `request_interaction` read from stdin.
  - Prompt handlers report where an answer came from (`PromptResponse.answer_source`: `stdin`, `default` or
    `unknown`, which is the default). The source is read from the raw line, so an empty line counts as read and only
    end of input counts as `default`. Only the built-in handler the run built, still as it was built, is believed.
    Each answer from a caller's `prompt_handler` (or a handler someone replaced) counts in `unverified_requests`.
  - The non-interactive default (what `--interactive false` answers) is the sim's own answer and is not counted.
  - Anything counted after the seal stamps `sealed` false and every count null.
- **Changed: piped operator text in a sim binds UNKNOWN, not SIM** (#1944, PR B3; owner decision 2026-12-15). This
  covers a `USER GUIDANCE` line, a `/new` goal or free text read from a stdin that is not a terminal, and a DM
  player's answer read that way. Such text is neither the sim's nor a verified person's, so actions it triggers are
  voice-gated, and a piped "yes" no longer counts as the sim's own answer. Text typed at a terminal is unchanged.

<!-- changelog.d/1944-run-evidence-state-origin.added.md -->
- **A sim report's run evidence now says how the AUT's state began** (#1944, PR B5).
  `report.provenance["run_evidence"]["aut_state_origin"]` is one of these values:
  - `"adopted"`: a persistent agent, even with a resume;
  - `"carried"`: `/new`'s carry of the previous run's AUT;
  - `"resumed"`: a `--resume-sim` that loaded, whose prior report names its harness run and carries its own
    `run_evidence`;
  - `"imported"`: a harness-spawned run whose data home held any store at boot;
  - `"fresh"`: a harness-spawned run whose data home was empty;
  - null: a resume nothing can bind, a run no harness spawned that is none of the first three, or a harness run whose
    boot digest could not be read.

  A resumed run's `inherited_from` binds its prior by content: the prior's harness run id, its session, its own
  `run_evidence` copied whole, and the SHA-256 of the exact report bytes the resume parsed.
  - The sealed save stamps `end_stores_sha256` after the session directory's last write other than `report.json`. A
    copy of the home therefore digests to the same value a resumed run's `boot_stores_sha256` reads.
  - A session whose AUT state is still owed (`aut_state_owed.json`) no longer seals.
- **Changed: a resumed sim's opening prompt binds UNKNOWN unless its prior reads clean** (#1944, PR B5; owner decision
  2026-12-17). The resume prompt keeps the run's own origin only when the run resumed a prior whose stamp reads
  sealed, a clean sim and 0 unverified requests. Otherwise the prior report's model-written summary is gated like any
  text of unknown origin. Resuming a run that was stopped, aborted, written before these stamps, or not a clean sim
  therefore needs a typed operator's confirm for the narrator's actions above the voice ceiling, and with
  `--interactive false` it can stall on its opening turn.

<!-- changelog.d/1980-reachy-extras-cell.added.md -->
- CI now tests the `reachy` extra against the real Reachy Mini SDK at its floor (1.8.3) and its latest (1.8.4 today), in two new cells of the R2 extras matrix (#1980). Before, no CI lane installed the SDK, so the 18 test ids that pin Maxim's fakes and private-helper reads to it skipped everywhere but a developer machine. In a lane without the SDK (or without the `tts` extra's packages), a test that skips for it without that cell's `extras_reachy`/`extras_tts` marker now fails, and so does a module that skips at collection for one.

<!-- changelog.d/b4-prereq4-stamps.added.md -->
- **Sim reports stamp what the AUT's semantic components actually built, and how each AUT turn ended** (B4 prereq 4,
  `docs/plans/b4_prereq4_stamps_approach.md`). `report.provenance` gains two top-level stamps, and
  `PROVENANCE_SCHEMA` goes from 4 to 5:
  - `semantic_components`: what was built, read at seal from this run's own objects. For the AUT's `ComponentIndex`
    it records the model and HF snapshot that loaded, whether it fell back, and how many embeds degraded, including
    encode errors a caller swallowed. For its EC it records the similarity mode (`none` in the shipped AUT).
  - `aut_turn`: how the run's AUT turns ended, aggregated from the sim bridge's per-turn records. It holds a count
    per end cause (`settled` only once the agent loop has parked, `settle_cut`, `action_cap`, `deadline`,
    `stopped`), the set of timeouts used and their sources, the actions taken in each turn, and how many agent
    actions landed between turns.
- **`sim.aut_turn_wait_for_park`** (config-only, default off): when on, the sim bridge ends an AUT turn only once
  the agent loop has parked after the turn's last action, bounded by the turn timeout, instead of 3 s after the last
  action. B4 turns it on so a slow AUT's turn is bounded by its actions, not by time.
  `config.json`'s format version goes from 1.6 to 1.7 for the new key; an older build reading a 1.7 file tolerates
  it with a warning.
- **`sim.aut_turn_timeout_s` no longer falls back to 30 s silently**: a resolution error is logged, and the turn
  records `"error"` as the timeout's source.

<!-- changelog.d/device-registry-2b-i.added.md -->
- **`--require-media`: a robot run that needs the camera refuses rather than run blind or headless** (#1806 PR 2b-i,
  experimental). With an explicit embodied `--mode`, and enforced in `exploration` and `live`, the run exits 2
  instead of going on without the robot's camera. The flag checks the camera only, not the microphone. It refuses:
  - a `media_backend: no_media`, configured, or forced by a proxy, a missing or unverified `wlan_ip`, or a tunnel.
    These are refused before any SDK session opens, so nothing is released;
  - a robot that does not connect, which previously fell back to headless;
  - a session that comes up without a camera, or a camera that gives no frame within 5 s.
- The flag is carried through every switch between embodied modes, and enforced again whenever the run returns to a
  perception mode.
  `maxim.devices.open_controller` takes `media_required=True` for the same guarantee. `RobotController.connect` gains
  a keyword-only `media_required`. A plugin controller whose `connect` does not declare it by name is refused when a
  run requires media, and connects as before otherwise.

<!-- changelog.d/device-registry-2b-ii.added.md -->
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

<!-- changelog.d/device-registry-3-discover.added.md -->
- **`maxim discover`, `maxim device relocate <name>` and `maxim device add <name>` without a host** (experimental, #1806 PR 3), with `maxim.devices.discover`, `relocate`, `DiscoveryReport` and `RelocateContext`.
  - `discover` browses mDNS for Reachy Mini robots and shows them as advertised and unverified, beside the robots.yaml entries and the mesh nodes. The browse is bounded while it runs: at most 16 names, one deadline for the lookups, only private addresses (RFC 1918, or 100.64.0.0/10 for Tailscale), and a check of the daemon port on at most 16 of them. It never dials the port an advertisement names and opens no robot session; when anything was cut, it says how much. It does not use the SDK's `find_robots`, which connects to every advertised address.
  - Names and TXT values from an advertisement are `Advertised` values that print as `<advertised>` in logs, messages and anything built from them; only the CLI's display and `--json` show the text. An architecture-audit rule keeps it that way.
  - `relocate` finds a pinned robot whose address changed. It checks the entry's current address first, then offers only an address whose daemon reports the entry's `hardware_id` over REST, asks before writing `host:` and reads the identity again before it does. A browse that was cut short, or two robots reporting the id, is refused.
  - `maxim device add <name>` with no host lists only the discovered robots whose id it could read over REST, and adds the one you pick. It needs a terminal.
  - All three are refused while Maxim is offline.
  - New `DeviceLocalRefused`, a `DeviceConfigRefused` for a local setting no robot could pass: a proxy the robot connection would use, or a local SDK that is missing or older than 1.5. A pinned connect and a reconnect raise it where it raised `DeviceConfigRefused` before. `relocate` reports it rather than searching. A daemon version mismatch at the old address still searches, since another robot may have taken that address. When no address verifies the pin and a daemon was refused before its id could be compared (on its SDK version, or by a proxy), `relocate` first points to `maxim device check` and says the robot may not have moved, rather than going straight to your network or DHCP.

### Changed

<!-- changelog.d/1150-dispatch-bio-free.changed.md -->
- The shared dispatch path, `runtime/tool_dispatch.py`, no longer loads a bio package. A fresh
  `import maxim.runtime.tool_dispatch` used to load 32 modules from `memory`, `decisions`, `integration` and
  `time`, `execute_and_learn` loaded `decisions` and `embodiment` on every call, and a timeout-retry call also loaded `time`. The import now loads none,
  and a call with every learner handle `None` loads none either (#1150 PR A; B2 prerequisite 2).
  - `Valence` now lives in `maxim/utils/valence.py`. The modality tags, `ModalityClusters` and its validators
    are in `maxim/utils/modality.py`. `DEFAULT_LLM_CALL_TIMEOUT_S` is out of the worker (in `turn/timeout.py`, B2 #1352). Every old home
    re-exports these names, so existing imports get the same objects.
  - `runtime/bio_integration.py` imports its bio types only for annotations, or where it catches them.
  - `hivemind/ingest.py` reads the valid valence values off `Valence` itself, not from its own copy.
  - `execute_and_learn` accepts `memory=None`, as it already did `nac`, `hippocampus` and `memory_hub`.
    Before, every action raised an `AttributeError` there, which was swallowed. No shipped caller passes
    `None` yet: this is groundwork for B4's `maxim_all_off` arm.

<!-- changelog.d/1305-owned-rng.changed.md -->
- **Seeded runs draw the default network's, attention's, spatial map's and significance learner's randomness from
  generators those objects own** (#1305): each object gets its own `random.Random` (or numpy `Generator`) derived
  from the `--seed` that `seed_all` set (`utils/seeding.py::owned_rng` / `owned_np_rng`), so another thread's draw
  from the global `random` / `np.random` streams no longer changes what they draw, and their draws no longer advance
  those streams. **A seeded re-run is not bit-identical to a record made before this change**: the same `--seed` now
  gives a different sequence, which replays when the objects are built in the same order.

<!-- changelog.d/b2-turn-policy-1352.changed.md -->
- **The bare-LLM floor's shared pieces** (#1352, B2 PR 1): the router's tool path takes a caller's own system prompt
  (`generate_json(tool_system=...)`, no planning-mode swap, a `ValueError` with any other prompt; every Maxim caller
  is unchanged), its request-context normaliser and prompt-segment delimiter live in `models/language/` (old names
  re-export), `maxim.time`'s package init re-exports `SCN`, `TemporalSignature`, `circular_distance`,
  `OscillatorNetwork` and `OscillatorConfig` lazily (`from maxim.time import SCN` still works; importing
  `maxim.time.agent_time` no longer loads the SCN), and the turn policy the agent and
  the floor arm share moves into a new bio-free `src/maxim/turn/` package. The architecture audit gains one canonical
  bio list (`utils/audit.py::BIO_LAYERS`), dotted-module entries, a `may_import` exception list and a per-name
  reading of a package's lazy re-export table (`from maxim.time import SCN` is judged as `maxim.time.scn`), with rules for
  `turn/` and `baselines/`.

<!-- changelog.d/cloud-profile-one-check.changed.md -->
- **One check for a cloud model's API key and SDK** (#1806 PR 2b-ii review). `--llm`, `--cloud-fallback`,
  `--cloud-lane`, `maxim.run(model=...)` and `maxim embody` now ask the same check before anything starts.
  `maxim.run(model=...)` now also refuses an openai-compatible cloud model (Gemini, Groq, Together, Fireworks,
  Mistral, DeepSeek) whose `openai` package is missing, as the CLI already did, and the CLI's key message for
  `--cloud-fallback`/`--cloud-lane` gains the `Fix:` prefix the others carry.

<!-- changelog.d/device-registry-2b-ii-launch-mode.changed.md -->
- **robots.yaml: an entry's `launch.mode` must now be an embodied run mode** (`exploration`, `live`, `sleep`, `train`
  or `reflection`; #1806 PR 2b-ii). A hand-written `launch: {mode: agentic}`, or any other value, used to load
  unchecked. It now fails the robots.yaml load, for every robot run and for `maxim device list`, with an error that
  names the entry and the allowed modes. No shipped writer produced one.

<!-- changelog.d/s2-build-aut.changed.md -->
- **The simulation's AUT build moved out of `start_simulation_mode`** (the orchestrator decomposition's `build_aut`
  slice, `docs/plans/orchestrator_simrun_approach.md`): the 432-line phase that builds the agent under test now lives
  in `simulation/sim_aut_build.py` as `build_aut` and three sub-builders of 200 lines or fewer, moved verbatim with
  the ten helpers only it called and the two it shares with the rest of the orchestrator. `start_simulation_mode`
  falls from 1,304 to 924 lines. No behaviour changes; the run reads the AUT from a frozen `SimAut` bundle unpacked
  into its original local names. With it, the 1.4.0 release gate's 1,000-line function bound
  (`1323.functions-1000`) is met.

### Fixed

<!-- changelog.d/1123-sensor-guide.fixed.md -->
- The simulation narrator's `set_entity_sensor` and `damage_component` guides are built from the AUT's own body (#1123).
  - `set_entity_sensor` lists every sensor the tool can set, each with the range its write is clamped to. It no longer offers `health` on a body whose health is derived (every humanoid and creature body, where the call failed), and no longer states a fixed 0.0-1.0 range.
  - `damage_component` lists the parts that can take damage. A body with none is told the tool is not available to it.
- Both tools now need the target named. `set_entity_sensor` needs a `sensor` and exactly one of `value` / `delta`; `damage_component` needs a `component`. Before, a call with neither value nor delta set the sensor to 1.0 and reported success, a call with no sensor wrote `health`, and a call with no part damaged the torso. Each refusal lists what the body has.
- A reflex whose `set_entity_sensor` response names no `sensor`, or whose `damage_component` response names no `component`, is refused when its spec loads. In a bundled archetype file, one such reflex disables that archetype with a WARNING.
- Every bad-input refusal from `set_entity_sensor`, and a bad `amount` to `damage_component`, now carries the `INVALID_INPUT` error kind, as a bad part already did. Before, they were booked as external failures.
- `damage_component`'s `amount` and `inject_pain`'s `intensity` refuse a boolean. Before, `true` was read as 1.0: full damage, or full-intensity pain.

<!-- changelog.d/1263-thread-guard.fixed.md -->
- **Every run stops the agent's plan writers** (#1263): the CLI's agentic loop and `--sim interactive`, and the
  robot runtime's stop, now call `MaximAgent.stop_plan_threads()`; before, the writer threads a `MaximAgent` starts
  in its constructor outlived the run. The `AgentPool` and the concurrent tool batch name their executor threads
  (`AgentPool_*`, `ToolBatch_*`), and the memory agent's context-pool prefix is the constant
  `CONTEXT_POOL_THREAD_PREFIX`. The test suite now fails any test that leaves a thread of `maxim`'s running.
- **Closing the Minecraft bridge client ends its reader thread on Linux** (#1263): `MinecraftClient.close()` shuts
  the socket down before closing it and waits (bounded) for the reader; on Linux a bare `close()` left the reader
  blocked in `recv` until the bridge hung up. The scripted bridges' `close()` likewise wakes their `accept` loop
  (`minecraft_harness.shutdown_listener`).

<!-- changelog.d/1265-session-lane-metrics.fixed.md -->
- **A sim report's `lane_breakdown` and latency percentiles are that session's own LLM calls** (#1265): they came
  from the process lane metrics, which only the LeaderProxy writes, so a report showed whatever the in-process
  LeaderProxy forwarded (peers' requests on a leader box, nothing elsewhere), cumulative over the process, and never
  the sim's own calls. Each sim now opens a lane-metrics sink under its session id; every router dispatch bound to
  that session (by its request or the bound request context) is recorded there (its lane, latency, outcome, tokens,
  cost and call kind), and the report reads only that sink. The report gains `lane_metrics_scope` (`"session"`, or `"unavailable"`; absent in older reports, whose
  numbers are the proxy's) and `lane_metrics_unattributed_calls`; each lane entry gains `latency_samples` and
  `calls_without_usage` and drops `in_flight`, `peak_in_flight` and `failover_count`, which a session never measures. `latency_p50_ms` / `latency_p99_ms` pool every lane's samples. The console's run history
  shows latencies only for a session-scoped report. A sim result's `router_stats` (JSON-parse compliance) now counts
  the parses made in the process during the run, not since the process started.

<!-- changelog.d/1288-stall-nudge-speech.fixed.md -->
- **The orchestrator's stall nudge reads what the agent said, not its tool's name** (#1288): its "You have spoken"
  example is chosen by the last action's `ActionRecord.utterance` (the words a speech tool delivered, by its declared
  `Tool.speech_params`), so `speak` and any body's speech affordance count, and a speech call that failed and
  delivered nothing does not.

<!-- changelog.d/1352-turn-pinned-defects.fixed.md -->
- The "respond" and "engage" tool follow-ups no longer tell the model it completed an internet search after a tool that was not one. `internet_search` and `web_search` keep their wording, and any other tool gets the "You just executed '<tool>'" wording the other follow-ups use (B2 #1352, D9).
- A timeout retry now doubles the time limit the timed-out call actually ran under, capped at 1800 s (owner decision 2026-12-24), so with a base above 900 s the first retry now offers 1800 s, not twice the base. It used to report and double the base timeout every time, so it never offered more than twice the base. When nobody can answer, the loop's own two automatic retries now wait 300 + 600 + 1200 s at the default instead of 300 + 600 + 600 s (B2 #1352, D9).
- The loop's operational-mode reader refuses an empty mode from its executor (a `ValueError`) instead of passing `""` on to the prompt and dispatch. `Executor` never returns one, so only a broken stand-in could (B2 #1352, D9).
- The offline fallback reply matches question words as whole words: "whatever you like" no longer gets the "what" question reply, while "what's up" still does. A configured question type ending in a space or punctuation keeps its prefix match, and an empty one is ignored (B2 #1352, D9).
- `MAXIM_LLM_CALL_TIMEOUT_S=nan` is now reported as invalid and uses the fallback. It used to come out of the clamp as 300 s under a misleading "clamped" warning. A blank or unparseable value's fallback is now clamped to the 300–1800 s range like any parsed value. `nan` is likewise invalid for `MAXIM_INFERENCE_LOCK_TIMEOUT_S` (it used to become the 3600 s ceiling), the `MAXIM_REMOTE_PROBE_*` settings and `MAXIM_PROXY_KEEPALIVE_INTERVAL_S`, which used to return it, for `MAXIM_SIM_AUDIO_SALIENCE`/`MAXIM_SIM_AUDIO_NOVELTY` and `MAXIM_NAC_TEMPORAL_CREDIT_WEIGHT`, which used to become 1.0, and for `MAXIM_DRAIN_CACHE_TTL_S`, `MAXIM_AUTO_UNDRAIN_PROBE_INTERVAL_S`, the stall settings read through `stall_threshold` (`MAXIM_STALL_FLOOR_S` and its alias `MAXIM_SIM_STALL_THRESHOLD_S`, `MAXIM_STALL_MARGIN_S`, `MAXIM_STALL_MAX_BYTE_SILENCE_S`, `MAXIM_HEARTBEAT_STALL_S`), `MAXIM_MPS_VRAM_HEADROOM` and `MAXIM_SIM_STALL_CHECK_INTERVAL_S`, which it used to turn into a bound (B2 #1352, D9).

<!-- changelog.d/1944-eof-critical-refuses.fixed.md -->
- **A critical `request_interaction` read at end of input now refuses instead of "answering"** (#1944, PR B3): with
  nothing on stdin, the plain prompt handler used to return an empty answer that the tool reported as
  `User responded: `. A read that took nothing (`answer_source` `default`) is now treated as no answer, so a
  critical request with no person to ask refuses (D4b) and any other request says the default was used.

<!-- changelog.d/2040-anthropic-cap.fixed.md -->
- **The Claude backend works on a fresh install again: the `llm-anthropic` extra is capped at `anthropic<1`** (#2040).
  `anthropic` 1.0 moved to `httpx2` and refuses the `httpx` client Maxim hands it (the address check and the
  cancel-aware transport, #1902), so with 1.3.6's uncapped extra a fresh `pip install pymaxim[llm-anthropic]` got
  `anthropic` 2.x and no Claude client could be built ("Failed to init Anthropic client: Invalid `http_client`
  argument"). If you already have `anthropic>=1`, reinstall the extra to move back below 1. Lifting the cap is the
  `httpx2` port (#2040).

<!-- changelog.d/2043-console-cloud-setup.fixed.md -->
- **Claude and other cloud models run again, from the console's cloud setup and from `--llm`** (#2043):
  - `llm.backend` (`MAXIM_LLM_BACKEND`) chooses between the engines that run a local model, and no longer replaces a
    cloud profile's own backend. Its default `llama_cpp` was exported at every router build, so `maxim --llm
    claude-sonnet` was refused as a model missing from the download registry. A `backend` in llm.json now applies to
    local models too, where that default hid it.
  - a cloud entry in `lanes.<tier>.placement` turns the LLM on unless `llm.enabled` (or llm.json) says off, and `cloud.enabled`
    and `cloud.redaction_policy` in config.json reach every cloud model. Without them, cloud dispatch stayed blocked
    after a successful setup. `cloud.enabled false` stops a saved cloud model from being called.
  - `cloud.session_budget_usd` and `--cloud-budget` cap every router that may use a cloud, and the flag works on its
    own. A cloud primary ignored them and ran under the default $5. A malformed `MAXIM_CLOUD_SESSION_BUDGET` refuses
    the run, the console's cloud setup refuses a budget of 0 (which means no cap), and the API-key auto-detect no
    longer exports its own $5, which could raise a lower cap set in llm.json.
    `MAXIM_LLM_MAX_SESSION_COST=nan` no longer lifts the cap.
  - the console's cloud connection test fails, with the install command, when the provider's SDK is missing, and a
    Talk turn whose model calls all failed says so instead of reporting only that it completed.
  - known limit: a cloud model still runs with the default `llm.n_ctx` of 8192 tokens (#2045); raise it with `--llm-n-ctx`.

<!-- changelog.d/2057-tool-result-delivery.fixed.md -->
- **The model now sees what its repository tools returned** (#2057): `search_code` shows each match's file, line and
  context instead of only a count; `bash` and `run_tests` show the exit code first, then the start and end of stdout and
  stderr; a file too long to show whole says so. All four are framed as untrusted text. What the agent learns from and
  remembers about these calls is unchanged. The follow-up to a batch that holds a command's output now takes that
  output's sensitivity, and a command that prints a refusal's words is no longer taken for a refused call.
  Known limit: a refused tool call's follow-up shows only the refusal, not the result before it.

<!-- changelog.d/835-followup-channel.fixed.md -->
- **A tool's result no longer reaches the model as something a person said** (#835): the agent loop used to append each
  tool follow-up to `context.cli_inputs` as a synthetic `[ACTION_FOLLOWUP …]` line, so the exec agent's percept, the
  fallback and sleep wake-word scans and the prompt's input window read tool output as user input (a fetched page
  containing a wake word could wake a sleeping agent), and a person's own line starting `[ACTION_FOLLOWUP` was not
  treated as input. The follow-up now rides the request typed: `LLMRequest.followup` when the request answers it, and
  the new `LLMRequest.accompanying_followup` when it arrived in the same tick as a new input. `cli_inputs` hold only what
  arrived on an input channel.
- **A tool result that arrives with a new input is shown, not dropped** (#1721): the new input's request carries it as
  a budgeted `=== Tool Result ===` section. A result the budget cannot fit, or a request with no tool prompt, logs its
  loss by tool and length. A follow-up still pending when a new input arrives through the tick's input channel is
  still cancelled, as before.

<!-- changelog.d/850-staging-surprise.fixed.md -->
- **A goal's acute staging reads its own surprise** (#850): `ExecAgent._evaluate_staging` scores a completed goal by
  `GoalCompleted.surprise`, the peak |RPE| over that goal's own tool calls (the executor's per-call `ToolOutput.rpe`,
  handed to `close_tool_call(rpe=)`, kept per goal id and reset when a goal is accepted); 0.0 when no call of the goal
  was attributed a NAc update. It read `NAc.last_rpe`, which on the shipped path was the goal's own new contemplation
  link's first surprise, a constant 0.5 (the D60 heuristic was inert again), and otherwise whatever NAc updated last.
  - This changes which acute-staging sidecars are written to `short_term_memory/` and the significance learner's RPE
    statistics; no code reads the sidecars yet, and no ledger row reads staging significance. RPE statistics saved
    under the old meaning are discarded on load (`significance_weights.json` now records `rpe_source`).
  - `bus.ToolResult` carries `rpe` too, and `report_tool_result` / `publish_tool_result` take `rpe=`, for embedders and
    the bus producer still to come (#1727); an embedder whose
    `close_tool_call` takes no `rpe=` is warned once per type. `NAc.last_rpe` has no reader left and is dormant.

<!-- changelog.d/cloud-cost-accounting.fixed.md -->
- **An empty reply no longer makes a second, unbilled call** (#2052). When a structured backend (the OpenAI,
  Anthropic or peer backend) answered nothing, the router re-sent the user turn alone through `backend.complete`: a
  second full call, retries and all, with no system prompt, no budget-tier model and no tools. An answer from it
  reached the caller unbilled and unaudited. Every cloud failure triggered it, since the cloud backends report a
  failure as an empty reply. The empty reply is now the attempt's outcome: the provider cools down as for any failed
  attempt, and the dispatch moves on to the next provider. On a setup with a single provider, a model that answers
  nothing (a reasoning model out of tokens, for one) now shows as unavailable instead of being masked by an answer
  made without its system prompt. A reply with no text that the provider still charged for (thinking used up
  `max_tokens`, several tool calls and no text, a refusal) is now billed and audited. Its cost counts in report.json's
  `cost_usd` but not in its token totals, which only see replies with text.
- **Claude spend is counted in full** (#2053). Anthropic reports uncached input, cache reads and cache writes as
  three separate counts. The backend read the uncached count as the total, so it subtracted the cache reads a second
  time and never billed cache writes. Since prompt caching is on in every Anthropic profile, the cost ledger
  under-counted Claude calls and the router's cost ceilings (`max_session_cost`, the hourly, daily and monthly caps)
  were enforced against the low number.
  - `LLMResponse.input_tokens` is now the full prompt for Claude, as documented. Claude token totals (report.json's
    `total_input_tokens`, energy accounting, the cloud audit) now include cache reads and writes, so counts from
    before and after this change are not comparable.
  - The new field `LLMResponse.cache_write_input_tokens` carries the writes. `ModelPricing` gains an optional
    `cache_write_price` (default: the input price), and `pricing` entries in `llm.json` may set it.
  - The built-in Claude prices are corrected: Haiku 4.5 was billed at $0.80/$4 per 1M tokens (it is $1/$5) and
    Opus 4.6 at $15/$75 (it is $5/$25). Cache writes are priced at 1.25× input.

<!-- changelog.d/cpu-fallback-keeps-config-llm.fixed.md -->
- **A GPU-less run now serves the model set with `maxim config set llm.profile`** (#1806 PR 2b-ii review). On a host
  with no GPU, the CPU fallback (in the CLI and the agentic runtime) checked only `MAXIM_LLM_PROFILE`, so a profile
  pinned through `maxim config` was replaced by `smollm-1.7b-instruct` before the config was read. The fallback now
  keeps it, as it always kept an exported `MAXIM_LLM_PROFILE`.

<!-- changelog.d/lane-key-file-not-utf8.fixed.md -->
- A lane key file (`lanes.*.remote_api_key_ref`) that is not UTF-8 text, such as one saved as UTF-16 by PowerShell, no longer stops Maxim from starting: no key is used, a warning says so, and `maxim doctor` names the file and how to re-save it. A UTF-8 key file that starts with a byte-order mark now resolves to the key.

<!-- changelog.d/minecraft-connect-busy-diagnosis.fixed.md -->
- **A Minecraft bridge refusal is reported as busy, not as "no world state"**: `MinecraftClient.connect` with a
  confirm window now closes the attempt, which waits (bounded) for the reader, before it reads the events. Before, a reader still
  handling the bridge's `bridge busy` line when the window ran out logged it after an empty read, so the error named
  the wrong cause. A busy refusal on an earlier attempt is now also named when the last attempt simply timed out. A reused client
  no longer passes the confirm on its previous connection's state.

<!-- changelog.d/nac-docstring-method-name.fixed.md -->
- **The NAc and causal-link module docs name the real learning method**: they cited `CausalLink.update_from_outcome`,
  which does not exist; the Rescorla-Wagner update is `CausalLink.update_prediction_rw`.

<!-- changelog.d/openai-stream-request-id.fixed.md -->
- **Streamed OpenAI-compatible calls now carry `X-Maxim-Request-Id`**, as non-streamed calls already did, so a proxy or
  server log can join a streamed call to the rest of its run. `utils/http.py::stream_post` also accepts `content=` raw
  bytes, for callers that must forward a body unchanged; `request`, `stream_post` and `fetch_url` now refuse `json=` and `content=`
  together (httpx silently dropped `json`); and `utils/http.py::unregister_endpoint` removes an endpoint and closes its
  client.

<!-- changelog.d/run-tests-description.fixed.md -->
- **`run_tests` no longer promises results it does not deliver**: its tool description (and the prompt-side copy in
  the operational modes) said it returned structured pass/fail counts. It now says what the model actually sees:
  the exit code, stderr and stdout, where pytest prints its summary in the last part; counts are not parsed, and
  the middle of a long stream is not shown.

## [1.3.6] - 2026-12-17 — "Who said it"

The provenance release: the lines that reach the agent's prompt now say who their words came from (a person typing
at this machine, a voice heard in the room, a tool, a simulation), and words nobody can vouch for are labelled
unverified. A room-mic voice turn can no longer run anything above the voice ceiling without a typed "yes", and with
interactive mode off a critical prompt that nobody answers is refused instead of approved by default. Sim reports
carry a sealed run-evidence stamp. It carries no new behavioural claim: T1-2 ships STALE under
`release-1.3.6-T1-2`, the first clause under the owner's standing rule for 1.3.x patches. Breaking in the five
places under Breaking, plus two marked in other sections: #1729's embedder keywords (its "Embedder API changes" entry
under Security) and #1944's required `loop_slot=` (its run-evidence sealing entry under Added), each with its
migration.
- **Read the Security section first** (#1609, #1729, #1753, #1912, #1913, #1943, #1944, and the prefetch change).
  No new advisory ships with 1.3.6; #1912 closes two inline-key shapes the GHSA-rm3x-grr2-hfff fix left.
- **Breaking:** `--cloud-lane` accepts only `large` (#1781); `generate_scenario` and `GenerateScenarioTool` take the
  router and a required `role=` (B0b); with interactive mode off, a critical prompt nobody answers is refused outside
  a clean simulation, `build_tool_registry`, `SimulationBridge` and `RequestInteractionTool` take a required
  `approval_exempt=`, and `SimulationBridge` and the narrator source a required `loop_slot=` (#1944); `ActionFollowup` needs `query_origin=`, and held inputs and the context pool carry
  origins (#1943); `AutonomyController` takes required `tool_resolver=` and `voice_max_actions_per_minute=`, its
  verdict methods, `make_text_percept` and `PerceptionAgent.process_observation` a required `origin=`, and an agent
  subclass overriding `publish_arrival` must pass `origin=` to `super()` (#1729).
- **Experiment runs shift:** prompts change for non-clean sims and any run with a transcript (the origin labels,
  owner decision Q4), and every `scripts/survival_world/*` run now gets the enrichment pipeline and thought gate
  (#1858), which Exp 58 and 60/61/62 (T1-13/14/15) were measured without. A re-run of those rows checks out the commit
  before #1858; a run on these paths is a new measurement.
- **New warnings: none.** 1.3.6 adds no Python `warnings` warning. 1.3.5 added one its notes did not name:
  `CostTracker.record(timestamp=...)`, `get_totals(now=...)` and `get_per_provider_totals(now=...)` raise a
  `DeprecationWarning`, and the value is ignored (cost windows run on the wall clock, #1769); drop the argument.
  The peer.yml key-export notice under Changed is a log and display warning, not a `warnings` warning.
- **Experimental:** the device registry, `maxim.devices` and `maxim device …` / `maxim connect` (#1806).
- **Known defects** ship under committed owner exceptions in `docs/plans/silent_wrong_exceptions.json`, each due by
  the 1.3.7 cut: security #1342, #1632 and #1825, and silent-wrong #1811; silent-wrong #1788 rides A-post with B2.

### Breaking

<!-- changelog.d/1781-unused-lanes.breaking.md -->
- **Startup prepares only the large lane, and `--cloud-lane` accepts only `large`** (#1781): the large lane is the
  only one a model call uses, so the router build no longer checks, asks to download or downloads the medium and small
  lanes' models, or probes their remote URLs, on a leader, solo box or peer.
  - **What breaks:** `--cloud-lane medium|small` was accepted and never called; it now refuses the run before it
    starts (`CloudLaneUnserved`, exit 2). So does a stale exported `MAXIM_CLOUD_LANE_MEDIUM_MODEL` /
    `MAXIM_CLOUD_LANE_SMALL_MODEL`, at the router build. Migrate with `--cloud-lane large <model>` (or
    `--llm <cloud-model>`), or `--cloud-fallback <model>`, and unset the old variables.
  - **On a GPU-less box** (no large lane) the medium lane's download no longer stands in for the model calls: the run's
    fallback router asks for its own model, once, at the same terminal prompt. `maxim.run` / `maxim.create.router()`
    there no longer download a model before refusing.
  - The `lanes.medium` and `lanes.small` config entries stay valid. A cloud placement or cloud URL on them is still
    accepted but never called: it no longer takes a `MAXIM_MAX_CLOUD_LANES` slot or counts as cloud billing, and
    `maxim doctor` warns about it. Doctor no longer counts a medium or small lane as a route to inference, names the
    fallback router's model when there is no large lane, and no longer offers to download a medium model nothing
    loads. The startup banner marks the unused lanes.

<!-- changelog.d/b0b-generate-scenario-router.breaking.md -->
- **`simulation_generator.generate_scenario` and `GenerateScenarioTool` take the router to use and a required
  `role=`** (baseline floors B0b G7): they used to build a private `LLMAgent` whose calls bypassed the router and its
  call accounting. Migrate a direct caller by building a router and passing it:
  `router, _manager = build_primary_router(profile=...)` (`maxim.runtime.lane_backends`), then
  `generate_scenario(description, llm=router, role=CallRole.AGENT)`; `GenerateScenarioTool(llm=router,
  role=CallRole.AGENT)`. The old `llm_profile=` argument is gone. `maxim --generate-simulation` now builds its model
  through the lane config (`build_primary_router`), like every other command, instead of the old private agent.

<!-- changelog.d/interactive-off-prompts-1944.breaking.md -->
- **A critical prompt nobody can answer is refused outside a clean simulation** (#1944): with interactive mode off,
  a critical `request_interaction` (a plan approval or safety decision) that gets no answer (no handler,
  `NonInteractiveHandler`, a handler that raised or timed out) returns a refusal ("no one was available to answer",
  `metadata["refused"]`, booked NEUTRAL, no tool pain) unless the run is a clean sim (its bridge stamped clean, no
  hardware behind its executor; the loop's own reading wins over the registry's). With interactive mode off, outside
  a clean sim, the loop's three gating prompts follow one rule (`loop_controller.refuses_for_no_person`):
  - a plan at the plan-approval prompt is refused `refused_no_person` (a machine refusal, no NAc) instead of
    machine-approved, and a sim's response policy no longer answers it;
  - at PLANNING, a proposal is refused `refused_no_person` and never queued, instead of machine-approved into the
    queue;
  - at SUPERVISED, an action confirmation ignores a sim's response policy (console talk's `auto_approve` answered
    it as SIM); the loop's own "yes" answers it, which is refused `needs_person` (a machine refusal, no NAc).
  In a clean sim all three gates behave as before, and with interactive mode on (or auto) nothing changes. Where a
  default is used because no one answered, the tool now says `No one answered; the default was used: <value>`,
  never `User responded: ...`.
  What changes for existing runs:
  - `--interactive false` CLI scripted scenarios and the Minecraft harness refuse plans at plan approval that were
    machine-approved before, and a headless PLANNING run refuses what it used to queue as machine-approved;
  - with interactive mode off, console talk and adopted console campaigns refuse plan approval, queued approvals and
    SUPERVISED confirmations (their bridge's response policy no longer answers them); with it on, talk is unchanged.
    Their percepts still bind SIM (an adopted campaign's DM lines are not judged by the voice ceiling);
  - any experiment re-run on these paths will shift.
  Migration: `RequestInteractionTool(...)`, `build_tool_registry(...)` and `SimulationBridge(...)` take a required
  keyword-only `approval_exempt: bool` (a bridge used to stamp every source clean, which also exempted it); it is the
  approval exemption only: every bridge's source is still stamped sim-generated (`clean_sim`, the SIM binding), and
  the exemption is the source's new `approval_exempt` stamp, read by the loop as `SimulationAdapter.approval_exempt`
  (an audio-orient `CompositePerceptSource` now binds SIM, as its bridge's source does, but is never approval-exempt:
  with `MAXIM_SIM_AUDIO_ORIENT` on the run is never approval-exempt, so under `--interactive false` its plans, PLANNING
  proposals and confirmations are refused, as before this change). Pass `True` only
  for a throwaway simulation agent with no person's channel and no hardware. `interactive.prompts.refuses_unanswered`
  takes `approval_exempt=` and `tools.display.withdraw_clean_sim` is now `withdraw_approval_exemption`.

<!-- changelog.d/voice-render-labels-1943-b.breaking.md -->
- **Embedder API: held inputs and the context pool carry origins** (#1943, part 2).
  - **What changes:** `maxim.runtime.loop_controller.take_replan_inputs` and `loop_submit._take_deferred_inputs`
    return `(text, InputSource)` pairs, and `loop_request.request_origin` takes them. `ContextPool.get_context_text` /
    `get_conversation_text` render one tagged, quoted line per entry or turn (see the security note), and a
    `ContextEntry` or `ConversationTurn` built by `from_dict` is restored.
  - **Migrate:** pass who said each held input as `LLMWorker.submit_context(deferred_input_origins=[...])`, by
    position (unnamed ones render `[source unverified]`), and who said a conversation turn as
    `ContextPool.add_conversation_turn(..., user_origin=...)` (default UNKNOWN). A memory used by a planning-liveness
    loop can add `recent_cli_input_entries()`; one with only `recent_cli_inputs()` gives UNKNOWN origins.
  - **Behaviour:** a `respond` / `speak` reply given in a deliberation continuation is now recorded in conversation
    history against the request it continues (it was skipped: the continuation's own triggering input is empty).
  - **Added:** `LLMRequest.deferred_input_origins`, `ConversationTurn.user_origin` / `restored`,
    `ContextEntry.live` / `restored` (neither persisted), `ContextPool.add_outcome(untrusted_output=)`,
    `recent_cli_input_entries()` on `InMemoryMemory` and `MemoryAgent`, `maxim.agents.context_pool.render_entry`,
    and `maxim.utils.prompt_text.SUMMARY_TAG`.

<!-- changelog.d/voice-render-labels-1943.breaking.md -->
- **Embedder API: a tool follow-up and a stored percept must say who their words came from** (#1943).
  - **What breaks:** `ActionFollowup(...)` without `query_origin=` raises `TypeError` (it is a required keyword, an
    `InputSource`); so do `maxim.utils.prompt_text.provenance_of(source)` and `stored_percept_text(...)` without
    `origin=`. `PromptBuilder._build_followup_prompt` takes a `FollowupView` instead of the synthetic
    `[ACTION_FOLLOWUP …]` string, and `LLMWorker._build_followup_prompt(str)` is removed. `VOICE_REQUEST_LABEL` is no
    longer re-exported from `maxim.agents.prompt_builder`.
  - **Migrate:** pass the origin of the request the follow-up answers (`InputSource.UNKNOWN` when you cannot say;
    it is labelled unverified), and the percept's `origin` (`Percept.origin`). Build a follow-up prompt's input with
    `maxim.runtime.loop_submit.followup_view(followup)`, or set `LLMRequest.followup`. Import the label from
    `maxim.utils.prompt_text`.
  - **Added:** `LLMRequest` gains `triggering_input_origin`, `carried_request_origin` and `followup`, and
    `LLMWorker.submit_context` accepts the same three keywords. A request whose origin is never set is labelled
    unverified.

### Security

<!-- changelog.d/1609-interrupt-requests.security.md -->
- **A second request to the LLM server no longer cuts a running stream short** (#1609): the llama-cpp-server Maxim
  spawns now runs with `--interrupt_requests false`. Before, any request that reached it mid-stream, another peer's
  completion or a health check, ended the running stream with a normal-looking `[DONE]`, so one client could
  silently truncate another's output. A second request now **queues** until the running one finishes instead of
  truncating it. A server started by hand, or an orphan left by an older Maxim, keeps truncating until it is
  restarted (add `--interrupt_requests false` to a manual start command).
  - Health probes tolerate the queue. The leader proxy checks its upstream with a keyless request (a 401, or a read
    timeout from an unkeyed server, means up and loaded; it never waits on the generation lock of a keyed server),
    and answers `GET /v1/models` itself from a cached list: read keyed when it has none, re-read at most every 30 s
    while nothing is in flight, and cleared by a model swap or an outage; when it has none and the server is busy it
    answers a 503 of type `models_unread`, which peers read as `loading` (or `busy`). `/v1/debug/ping` reports
    `in_flight`, the requests it has forwarded and not yet finished, and `in_flight_idle_s`, the seconds since the
    server last made progress on them (an SSE data event or a clean end; a stream's headers and its `: ping` comments
    do not count, since llama sends both before it starts generating; a start from idle restarts the clock, a start
    behind running work does not).
  - A streamed request that sends no data event for 300 s is now cut by the proxy. llama's keep-alive pings reset the
    proxy's 300 s read timeout, so a wedged stream used to hold its proxy slot and the in-flight count forever; this
    restores the behaviour that read timeout was meant to have. That includes a stream queued behind other
    generations for more than 300 s with only pings: it is now cut, and the peer gets `BackendDown` and fails over.
  - A partial completion is never delivered as a normal reply. When the proxy cuts a stream, or the upstream fails
    mid-stream, it now ends the response without the chunked terminator and closes the connection (it used to end it
    cleanly, so a peer read the partial text as a success). A peer also refuses a stream that ends with neither `[DONE]`
    nor a `finish_reason` as truncated (`BackendDown`, logged as `stream_truncated`), which covers older leaders and
    network cuts; a `finish_reason` without `[DONE]` (older native `llama-server` builds) is still a complete reply.
  - A peer sends no readiness completion while requests are in flight: the new probe outcome `busy` keeps the
    leader's lane, as long as the server made progress within the last 120 s. With no progress for longer the leader
    is treated as wedged (`inference_broken`, the lane is dropped). With nothing in flight a readiness timeout still
    drops the lane. A ping reporting `llm_ready: false` is the new outcome `loading`, never `ok`. A non-streamed
    generation longer than 120 s therefore reads as wedged to a peer probing meanwhile (Maxim's own peers always
    stream).
  - The proxy's in-flight numbers are real now: `X-Maxim-Queue-Depth` (also on its 429s), `/v1/debug/metrics`, the
    heartbeat and a report's lane breakdown all read 0 before. That lane latency now covers the whole forward, the
    stream included, so the heartbeat's and a report's lane p50/p99 in a leader process will rise. An admin model swap
    now waits (up to 5 s) for in-flight requests to finish before stopping the server, which it never did.
  - Behaviour changes: a sub-sim that finds the leader's server mid-generation for longer than the spawn budget now
    exits 2 (`LLMServerPortBusy`) where the stream used to be truncated; an older peer's readiness completion still
    queues behind a generation. A cached probe result is trusted for `MAXIM_REMOTE_PROBE_CACHE_TTL_S` (0-600 s) when it
    is `ok` or `auth_rejected`; any other outcome for that or its own shorter window, whichever is less (15 s for
    `busy`, `loading` and `inference_broken`). An older Maxim sharing `~/.maxim` reads a cached `busy` or `loading` as
    a failed probe for its own 60 s.
  - Known gap: the leader's own direct calls to its server bypass the proxy's count, so while one runs a peer's
    readiness probe is still sent, times out, and drops the lane.

<!-- changelog.d/interactive-off-prompts-1944.security.md -->
- **`--interactive false` never reads stdin for a prompt, and an operator's typed text is bound to the operator**
  (#1944): with interactive mode off, the sim AUT's and the CLI agent's `request_interaction` handler is
  `NonInteractiveHandler` (it used to be the auto handler, which can read stdin). Text a person types into a running
  simulation (the narrator's `USER GUIDANCE`, lines sent to the agent, the goal of `/new`) binds
  `InputSource.OPERATOR` on the loop's path when a person can type it (a terminal on stdin, either reader), and
  console Talk chat binds OPERATOR; the lines Maxim writes for `/pause`, `/resume` and `/report`, piped stdin and
  in-fiction player speech keep the simulation's own origin.

<!-- changelog.d/line-grammar-1753.security.md -->
- **One prompt line grammar for untrusted-text framing and cloud redaction** (#1753): `content_safety` held two
  answers to "is this line a section boundary" (#1519's framing, #1739's redaction), which disagreed at the edges.
  Now one predicate, `is_prompt_boundary_line` (a `=== X ===` header, an all-caps `NAME:` line or a plain boundary
  line), one splitter and one break set serve the section renderer, frame quoting, frame pairing and cloud
  redaction; `is_section_header` and `is_section_boundary_line` are removed, and `frame_spans` returns a `FrameScan`
  (`spans`, `orphan_openers`, `orphan_closers`, `regions`).
  - A neutralized body now quotes a whole-line `NAME:` with `| `, including the exec prompt's builder labels inside its
    redacted tail (`| DEFAULT NETWORK ESCALATION:`, `| SUGGESTED ANALYSES:`). Frame pairing refuses a pair across a
    plain boundary line or across a `\n` line that is a boundary as a whole (a U+2028 inside a `=== X ===` line).
  - Cloud redaction no longer ends a private section on a line that touches a frame: one that starts inside a frame
    and runs past its closer, or one inside a pair refused for crossing a boundary. A forged marker can only lengthen
    a redaction.
  - The router's stray-marker pass now runs on what each provider attempt sends, after cloud redaction: run first, it
    defanged a refused pair into two orphans, so redaction lost the region that kept its lines from ending a private
    section. Local attempts are still covered, and a fallback attempt does not count its markers twice.
  - Every `source="data"` prompt section has all its line breaks turned into `\n`, not only `\x1e`, and a header-less
    data section that opens with its own header is refused unless it is a builder composite
    (`prompt_budgeter.SELF_HEADED_SECTIONS`).
  - The data sections whose own `=== X ===` header was written into their content now pass it as `header=`, so a line
    break in a stored field cannot forge a section line: User Request, New Instructions (both prompt paths), Active
    Protocols, Current Observation, Agent States, What you perceive right now, Statistical Patterns, Body State (the
    header now comes from `Embodiment.body_state_prompt_parts`, carried as `StructuredContext.body_state_header`) and
    the SEM entity context (`build_entity_context_section` now returns `(header, body)`). `build_observation_section`
    now returns the body without its header.
  - Prefetched workspace file contents and summaries are framed as untrusted data, as a `read_file` result is (the
    frame counts toward prefetch's character budget), every file name, directory, topic and glob pattern prefetch
    shows is flattened to one line (git allows a line break in a path), and the modification section's original
    reasoning is neutralized.
  - Rendered prompt bytes change once (prompt-cache prefixes flip). Among them: a header-separate body marks its blank
    lines with `|`, so a multi-line request (the orchestrator narrator's kickoff goal) now shows `|` on its blank lines.
- Prefetch's priority (CRITICAL when it carries a discovery plan) is decided from the text outside tool-output frames only, so a workspace file containing "DISCOVERY PLAN" cannot raise it (#823's rule).

<!-- changelog.d/openai-base-url-explicit-1913.security.md -->
- An OpenAI or Anthropic provider with no `base_url` now always dials the SDK's default endpoint
  (`https://api.openai.com/v1`, `https://api.anthropic.com`), passed explicitly, so the SDKs no longer read
  `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` (#1913). A value left in the environment by another tool (a gateway, a
  proxy) used to receive the prompt and the API key with no validation. To use another endpoint, set `base_url` on
  the provider entry in llm.json, where it is validated like any other; an Anthropic provider now accepts one (and
  `allow_local_endpoints`), held to the same address check as an OpenAI provider's.
  - **New warning:** `OPENAI_BASE_URL is set but not read: a provider with no base_url dials
    https://api.openai.com/v1 ...` (and the same for `ANTHROPIC_BASE_URL`), logged once per process per variable,
    the first time such a provider builds its client while the variable is set. A strict warnings-as-errors setup
    does not see it: it is a log line (printed when logging is not configured), not a Python `warnings` warning.
  - `maxim doctor` gains one "OpenAI endpoint (<provider>)" or "Anthropic endpoint (<provider>)" row per such
    provider in llm.json, naming the endpoint it will dial (its origin only) and where that came from, and warning
    when the variable is set and ignored.
  - A provider of type `gpt` now counts as a cloud provider, so the cloud opt-in gate and its
    `max_concurrent_requests` limit apply to it, as they already did to type `openai`.

<!-- changelog.d/prefetch-local-typed-only.security.md -->
- **Context prefetch reads working-directory files into the prompt only for a line a person typed at this machine**
  (Part of #1342, item 2): the speculative prefetcher (`runtime/prefetch.py`) used to run on every user input, so
  text nobody typed locally could pull files from the process's working directory into the model's context. That
  includes a wake-word voice transcript, an `api.run` goal, console Talk chat, a mailbox entry, a simulated or
  LLM-written turn, a scenario line and the loop's own replies. With a cloud model, those file contents then left
  the machine. Prefetch now runs only for a line typed at the local terminal: the embodied runtime's console reader,
  or the interactive chat (`maxim --sim ... --interactive true`) with a real TTY on stdin. Every other turn skips it
  and logs one `prefetch_skipped` event (verbosity 2). The gate has two layers: the loop must take the typed line
  itself (an in-process marker that no observation, saved state or other channel can set), and the stored input
  must be bound to the operator. `LoopController.run_prefetch` now takes a required keyword-only `local_cli: bool`.
  Item 1 of #1342 (`maxim.run()` writing under the working directory) is not changed here.

<!-- changelog.d/secret-reference-shapes-1912.security.md -->
- `maxim config set`/`get`/`list`, `maxim doctor` (and so `GET /api/diagnose`) and the loader's log lines no longer print two
  shapes of API key placed in `lanes.<tier>.remote_api_key_ref` or `MAXIM_LANE_<TIER>_REMOTE_API_KEY` (#1912, a
  follow-up to GHSA-rm3x-grr2-hfff):
  - a key starting with `/` or `~`, which counted as a file path. A path now prints only when its file exists; doctor's
    "file missing" row no longer shows the value or puts it in its fix command;
  - `keyring:<service>:<account>` with a key in either part. A keyring URI now prints only when both parts are
    non-empty and neither looks like a key.
- A `remote_api_key_ref` starting with `~` and a user name that does not exist no longer crashes `maxim doctor` or
  the key resolution.
- Smaller redaction fixes:
  - the router build's copy of a key file or keyring entry into `MAXIM_LANE_<TIER>_REMOTE_API_KEY` is marked as derived, so `config
    get` and doctor report the configured reference with source `config`, with no shadowing warning and no "inline key
    from env" row;
  - fields whose names end in `_key`, `password` or `credential` are redacted;
  - `PeerConfig.api_key`, `LLMConfig.api_key`, `LLMConfig.providers` and `ProviderPlacement.api_key` are left out of
    their reprs;
  - `maxim serve`'s hint names the console token's real file (`XDG_CONFIG_HOME` or `APPDATA` apply) and no longer
    says that `--show-token` needs a terminal;
  - every redacting site uses the one `<redacted>` marker;
  - `maxim tunnel key rotate` shows the new and old keys as their last 4 characters, like `maxim peer key set`. It
    showed the first and last 6, and a key of 13 characters or fewer whole.

<!-- changelog.d/voice-render-labels-1943-b.security.md -->
- **Held inputs, conversation history and the context pool are labelled by who said them** (#1943, part 2 of 2;
  completes it with part 1).
  - **Held inputs:** the inputs a follow-up or a re-plan carries (`=== New Instructions ===`) travel with their own
    origin from where they were heard to the request. Each renders as ONE quoted line, tagged `[voice, unverified]` or
    `[source unverified]` like the other list lines, so a line break or a header inside one cannot start another item.
    The request's composite origin now counts each held input's real origin instead of an UNKNOWN placeholder, so
    typed-only held inputs no longer make a request unverified.
  - **Conversation history:** each `User:` / `Maxim:` line is ONE quoted line, the user's tagged by who said it (the
    model's own reply is collapsed to its line too, so it cannot be talked into forging a `User:` turn).
  - **Context pool ("Recent Observations"):** every entry is rendered when the prompt is built, from the raw words,
    never from the stored line: a percept's `Heard:` and `User input:` and a conversation entry are tagged, an
    `add_raw` entry is `[source unverified]`, and a tool outcome's result is framed as data on its own line with a
    fresh nonce (it was shown raw), external for a tool whose output is untrusted. A summary line carries
    `[summary, may include unverified speech]`, and the summarizer is given the tagged lines.
  - **Restored context pool:** nothing on disk can claim an origin. Every entry and turn read back from a saved
    context pool renders as one line tagged `[restored, unverified]`, whatever the file claims, and an origin is never
    written to the file. Restored summaries under "Historical Context" are
    tagged restored too.
  - **Context pool entries an embedder builds** without a known kind render `[source unverified]`, as `add_raw` does.
  - `get_context_text(max_tokens=…)` keeps the newest whole lines that fit, never a cut through a line, and is no
    longer cached (an outcome's frame takes a fresh nonce on every read).

<!-- changelog.d/voice-render-labels-1943.security.md -->
- **Voice and unverified text is labelled in the request and in the current-turn prompt lines, not only in a live voice
  User Request** (#1943, part 1 of 2): the label is now chosen from who the words came from (the input's bound origin),
  never from the "CLI"/"voice" channel string, which also carried transcript-merged and unknown-origin text.
  - The User Request section (including the wake-word fallback that stands in for it) and a tool follow-up's request
    take a long label on their own line above the request: the voice one as before, and a new one for text nobody can
    attribute. The follow-up's request moves out of its
    loose `Original request: "…"` line into its own `=== Original Request ===` section, rendered like the User Request
    (line breaks kept, frame markers defanged as before, and every line neutralized, the first and last included, so
    a header line in the request cannot end or forge the section).
  - List-like lines take a short inline tag, `[voice, unverified]` or `[source unverified]`, and are rendered as ONE
    line (`utils/prompt_text.py::sourced_line`), so line breaks, quotes, a fake `User:` line, a header or a tag inside
    the words stay inside the quoted line: the current percept's `User input:` / `Heard:` lines, Recent Speech, a
    requested change and ExecAgent's lists.
  - A tool follow-up now reaches the prompt as structured data on the request (`LLMRequest.followup`), not as text
    the prompt builder looks for by a `[ACTION_FOLLOWUP` prefix. The unused `[SEARCH RESULT` reader is removed, so an
    outside line with either prefix is never taken for a follow-up, and an observation text starting
    `[ACTION_FOLLOWUP` now counts as unverified rather than as the agent's own output.
  - Working memory treats `cli` text as the operator's only when its origin is the operator or a clean sim's
    narrator; voice-merged and unknown text there is framed as external.
  - State restored with `RuntimeState.load_json` no longer brings back a waiting input, the operator slot, the
    loop's own reply or a requested change's origin.
  - Not yet labelled (#1943 part 2): inputs held while a submit is in flight, the deferred `=== New Instructions ===`,
    conversation history and summaries.
- **Sims and experiment prompts change** (owner decision Q4, 2026-12-09): a non-clean `--sim` scenario line or game
  chat line has no known origin, so the prompt lines above carry `[source unverified]` for it and working memory frames
  it as external. A clean sim's typed narrator line is unchanged, but its `transcript` percepts are room-mic text
  (they bind VOICE), so their `Heard:` / `User input:` lines and the User Request now carry the voice tag or label.
  Prompts under the experiment baselines (BF2) shift for non-clean runs and for any run with a transcript.

<!-- changelog.d/voice-turn-gate-1729.security.md -->
- **A room-mic voice turn can no longer run anything above the voice ceiling without a typed confirmation**
  (#1729, #1519 part b). A wake-word turn (`pending_voice_input`) was bound as a typed operator, so a room-mic or TV
  "yes" approved writes, and every action ran at AUTONOMOUS. Voice turns now bind `InputSource.VOICE`, and every
  action carries the least-trusted human input rendered as an instruction in the request that proposed it (an
  origin nobody can name counts as voice). Single bounded motions and speech (`move`, `track_target`,
  `focus_on_sound`, `novelty_track`, `respond` unless it writes a file, `speak`) still run; anything else
  (`use`, `maxim_command`, `focus_interests`, file writes, shells) needs a typed operator's "yes". New user-visible
  refusals and messages:
  - the confirm reason `voice turn: <tool> above the voice ceiling` (`unverified request: ...` when the origin is
    UNKNOWN); a voice, loop or sim "yes" to it is refused `needs_person` ("a voice answer cannot approve it, so it
    was refused");
  - `voice rate cap`: at most `voice.max_actions_per_minute` voice-origin actions per minute (default 6, follow-ups
    included; env `MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE`; config format 1.6), the next is refused;
  - with no typed channel attached (no interactive TTY or display; interactive mode merely on is not one), such an
    action is refused at once as `refused_no_operator_channel` ("<tool> was not run: a voice turn asked for <tool>,
    and no typed channel is attached to confirm it. Type the request to have it run.", "an unverified request" in
    place of "a voice turn" for an UNKNOWN origin), spoken through `respond`;
  - with one, it parks behind the confirmation prompt and the robot says "I need a typed confirmation to run <tool>:
    a voice turn cannot approve it." (or "an unverified request cannot approve it.")
  - A sim's words bind SIM only from a clean sim's source (a `SimulationBridge`'s, or the sim orchestrator's own
    narrator source) with no hardware behind it (a live robot or a modulator backend; a virtual body is fine); the CLI `--sim` scenario, minecraft chat and other sims bind UNKNOWN and are
    gated like voice.
  - The agent fallback and a parallel batch cannot ask a typed confirmation, so there such an action is refused (a
    machine refusal, spoken; `refused_voice_ceiling`), and a voice rate-cap refusal (`refused_voice_rate_cap`) books
    no NAc negative. `respond` counts as a bounded reply when it would not save a file (`output_type="cli"`, or `"auto"` with a short
    plain reply, by `ResponseOutput`'s own routing); a code block, table or long reply is gated.
  - Two new WARNINGs: "Cannot read the signature of ... it is not passed origin=" (an agent whose `publish_arrival`
    signature `inspect` cannot read) and "<Tool>.effect_for failed (...): judged by its declared effect".
  - A voice action over the rate cap is refused before the plan-approval prompt (never parked behind it or
    auto-approved), and a parallel batch says the cap's own refusal ("... Wait a minute, or type the request.")
    rather than asking for a typed request. The spoken gate messages are not agent actions: they no longer appear
    as `respond` actions in a sim's action record or count as a rewarded `respond`.
  - A tool class that holds a live robot handle declares `holds_hardware = True` (`maxim.tools.base.Tool`); a sim
    whose tools include one, or whose body has a backend attached (`SpecModulator.has_backend`), is gated like voice.
- **Embedder API changes (M105).** `AutonomyController(...)` and `AutonomyController.from_dict(...)` take required
  keywords `tool_resolver=` (`maxim.runtime.tool_policy.ToolResolver(registry)`, or `UNBOUND_TOOL_RESOLVER`, which
  gates every tool) and `voice_max_actions_per_minute=`; its
  `action_verdict`, `can_execute_action` and `approved_action_denial` take a required keyword `origin=`
  (`maxim.utils.input_source.InputSource`). `make_text_percept` and `PerceptionAgent.process_observation` take a
  required keyword `origin=`. An agent's `publish_arrival(state, text, *, source)` is now passed `origin=` (the
  arrival's bound `InputSource`) when its signature accepts it; an embedder agent written without it keeps working,
  and what it contributes counts as UNKNOWN. **An `Agent` or `MaximAgent` subclass that overrides `publish_arrival`
  with the old signature and calls `super().publish_arrival(...)` without `origin` now raises `TypeError`** (the base
  `Agent.publish_arrival` takes `origin=` as a required keyword too). A third-party tool
  whose effect includes `ACTUATE` is gated on voice turns unless its class declares `bounded_actuation = True`; a tool
  class may define `effect_for(params)` to narrow (never widen) one call's declared effect.

### Added

<!-- changelog.d/1944-run-evidence-sealing.added.md -->
- **A sim report's run evidence is now sealed, and its request counts close** (#1944, PR B2): at the end of a
  normal run the run's own LLM routers are drained and closed, and `report.provenance["run_evidence"]` stamps
  `sealed`, the counts (`sent_calls`, `bound_sends`, `derived_calls`, `unverified_requests`), each loop's clean
  value (`loops`) and `clean_sim`.
  - Every send is classed: bound to its input source, marked derived at the census sites (owner decision D1), or
    unmarked. Only bound SIM, operator, loop and self sends count as verified; bound voice/unknown (or any future
    source) and unmarked sends count in `unverified_requests`.
  - Any doubt (a writer still alive, an overlapping run in the same process, a router that did not go idle,
    foreign traffic, unbalanced counts, a finish that is not citable) stamps `sealed` false and every count null,
    with the reasons in `diagnostics.seal_problems`. A stop seen before the seal step, or a seal that raises, keeps `sealed` null.
  - `clean_sim` is the AND of every declared loop, re-read at the seal; null if a loop never recorded, and false
    whenever `MAXIM_SIM_AUDIO_ORIENT` is on.
  - `SimulationBridge` and the narrator source now require a keyword-only `loop_slot=` (a `LoopSlot` or
    `NoRunEvidence(reason)`); anything else is a `TypeError`.

<!-- changelog.d/1944-run-evidence-stamp.added.md -->
- **Sim reports carry a run-evidence stamp** (#1944): `report.provenance["run_evidence"]` holds the fixed set of keys
  an experiment fence reads to decide whether a run was a clean sim (sealing, call accounting, the input channels,
  where the AUT's state came from, and digests of the data home's stores). Every value starts as `null` and is
  set only from what the run can prove. This change fills `boot_stores_sha256` for runs a harness spawned
  (`MAXIM_HARNESS_RUN_ID` set; other runs skip the walk of the data home and stamp `null`); later changes fill the
  rest. The provenance schema is now 4. `maxim.utils.store_digest` (stdlib only, also loadable by path from
  `scripts/_store_digest.py`) is the one definition of the stores digest and its exclusion list.

<!-- changelog.d/device-registry-1d-i.added.md -->
- A pinned robot now remembers the address its identity was last verified at (`<data home>/util/device_state.json`) and tries it as a second candidate when its `host:`/`hostname:` is unreachable (#1806). An identity refusal at the first address never falls back. The cached address passes the same identity checks as any other, and only a session-verified networked connect writes it.
- The agent's file tools can no longer write `util/active_llm_model*.txt` (which LLM the next start loads) or `util/drained_nodes.<role>.txt` (which peers serve its calls) (#1806 D22). A test now classifies every file Maxim builds under its data home as denied or not control plane.

<!-- changelog.d/device-registry-1d-ii.added.md -->
- **`maxim.devices` and `maxim device list | show | check`** (experimental, #1806 PR 1d-ii). The device registry as a library first: `entries()`/`get()` return read-only `DeviceEntry` copies of the robots.yaml entries. `resolve()` finds and verifies an entry over REST without connecting, at `host:`/`hostname:` and then the identity's last verified address. It is strict: an unpinned entry needs `unpinned=True`, and it never guesses a `<name>.local`. `check()` gives doctor's robot rows as a `DiagnosticReport`, and `open_controller()` opens a live controller through the registry and the entry's pin. The CLI is a thin plain-text shell over these: an unknown name or a broken robots.yaml exits 2, and `check` exits 1 on a failing row. The controller's §4.2 candidate walk moved verbatim into `hardware/reachy/identity.py::probe_candidates` so `resolve` and the connect share one copy.
- `maxim doctor`'s robot row now tries a pinned robot at its last verified address when `host:` does not answer, as the connect does (#1806 PR 1d-ii), and says so in the row. The candidate walk's fallback WARNING/ERROR now log under `maxim.hardware.reachy.identity` instead of `maxim.hardware.reachy.controller`.

<!-- changelog.d/device-registry-2-i.added.md -->
- **`maxim connect <name>` and `maxim device rename | forget`** (experimental, #1806 PR 2-i), with `maxim.devices.use`, `rename`, `forget` and `validate_name`.
  - `connect` checks the entry over REST, as `resolve` does, and makes it the only primary robot. It opens no robot session and does not write the cached address (owner D25). When a run with no robot named would still pick another entry (`$MAXIM_DEVICE`, `$MAXIM_ROBOT_NAME`, or an entry named `reachy_mini` come first), it says so.
  - `rename` keeps the entry's position and its `primary:` marker.
  - `forget` on the primary entry clears the marker and marks no other entry (a run with no name still uses the only entry when exactly one is left), and it drops the identity's cached address unless another entry still pins the robot.
- **robots.yaml has a writer**, `hardware/config.py::write_robots_config`. It edits the raw mapping under a lock and refuses a broken or newer file, or any edit that would leave one. It writes root `_format_version` and an explicit `hardware_id:` on every entry, and saves a hand-written file once as `robots.yaml.bak` before its first rewrite, because comments do not survive a rewrite. An AST rule over every module (`utils/audit.py::robots_writer_violations`, run by the unit tests over `src/maxim` and `scripts/`) keeps `maxim/devices/_write.py` its only caller.
- **One name namespace:** a device name that is also a mesh node's name is refused when an entry is renamed, and when it is selected to be used: by `--device`, `$MAXIM_DEVICE`, `maxim connect` or `maxim.devices.resolve`/`use`/`open_controller` (#1806 §1). Listing, showing, checking or forgetting such an entry still works. A malformed mesh.yml only warns.

<!-- changelog.d/device-registry-2-ii.added.md -->
- **`maxim device add <name> <host>` and `maxim device repin <name> [<host>]`** (experimental, #1806 PR 2-ii), with `maxim.devices.add`, `repin` and `RepinContext`.
  - Both read the robot's `hardware_id` over REST at the address being written, never from an mDNS advertisement, and judge it as the prospective pin by the pinned connect's own check, so they refuse whatever such a connect would refuse: a simulator, a daemon that is not running or is on another SDK version line, a loopback or link-local address, a proxy in the way, or for a `localhost_only` entry a host camera that is not provably the robot's. An id that another entry already pins is refused.
  - When an `add` changes which robot a run with no robot named picks (or makes it refused, because the registry now pins robots), it says so.
  - `add` pins the reported id and saves `host:` as the verified IP and `config.robot_name` as the daemon's name. A daemon that reports no id (it is null off Linux) needs `--unpinned`. The new entry is not made primary.
  - `repin` saves a new id after an audio-board swap. It reads it where a pinned entry is looked for (`host:`/`hostname:`, never a `<name>.local` or the cached address), so an entry with neither needs a host. It shows the old and new identity and asks before writing: at a terminal, with `--yes`, or through the `confirm=` callback in Python, which receives the same `RepinContext`; `expected_new=` refuses any other id. With a host it also rewrites `host:`. A tunnel entry is refused. It drops the replaced id's cached address unless another entry still pins it.
  - Neither command records an address in `device_state.json`; the next session-verified connect does that.
- The fix hints for an unpinned or addressless entry, an identity mismatch and a pinned entry with no address now name `maxim device add`/`repin` instead of hand-editing robots.yaml.

<!-- changelog.d/world-clock-hippocampus-window.added.md -->
- **The Hippocampus observation window counts the machinery clock** (world clock A-pre PR 4, OD-A5's window half).
  `Hippocampus`, `Hippocampus.from_config` and `Hippocampus.empty` take a keyword-only `machinery_clock=` (default: the
  host wall clock, so `store_observation`'s 30 s de-duplication is unchanged). An embedded agent's window then counts
  its own world seconds rather than the host's. No production caller passes a non-default clock yet, so this is
  capability until OD-A10's embedded entry point supplies it.
  A clock that goes backwards no longer suppresses repeats until it catches up: a stamp left in the future is outside
  the window and is pruned (on the host, this changes only what follows a backwards wall-clock step).

<!-- changelog.d/world-clock-prompt-port.added.md -->
- **Prompts and two tool results render time through the perceived-time port** (world clock A-pre PR 2, OD-A3).
  `LLMWorker`, `PromptBuilder`, `ContextPool`, `MemoryRecallTool` and `SceneSummaryTool` take a keyword-only `port=`
  (default: the host's local calendar, so robots and the CLI render every date and time exactly as before). Under
  `NO_CALENDAR` no datetime section, `CURRENT DATE` block, `[HH:MM:SS]` context stamp or raw epoch reaches the model,
  and ANSWER_ONLY's first block reads "No calendar date or time is available." `build_identity_section` drops its
  unused `date_str`/`time_str` parameters. The `internet_search` and `web_search` descriptions ask for the date given
  in the prompt, when there is one, instead of always "the CURRENT DATE", and their examples drop a fixed date. No
  production caller passes a non-default port yet, so the `NO_CALENDAR` behaviour is capability until OD-A10's
  embedded entry point supplies it.

<!-- changelog.d/world-clock-scn-renders.added.md -->
- **SCN-derived renders follow the perceived-time port** (world clock A-pre PR 3, D-WC2 revised). `StatisticianAgent`,
  `TemporalPatternsTool`, `TemporalReferenceSignal` and the simulation `Observer` take a keyword-only `port=` (default:
  the host's local calendar, so every output is unchanged). Under `NO_CALENDAR` no `[TEMPORAL]` line, rhythm or bin
  query, `current_phase` or relative date ("yesterday", "last Tuesday") is produced; the SCN's registration and NAc are
  untouched. `TemporalSignature.from_datetime` is new. No production caller passes a non-default port yet, so this is
  capability until OD-A10's embedded entry point supplies it.

### Changed

<!-- changelog.d/1288-exec-deliberate-dormant.changed.md -->
- **`ExecAgent.deliberate` and its intent types are Dormant** (#1288, owner decision 2026-12-10). Nothing calls `ExecAgent.deliberate`, and nothing but it produces `SpeakIntent`, `ActionIntent` or `NoOpIntent`. They stay exported, but nothing new should build on them. Release-gate item `1288.exec_agent-speak_tools` is retired for that reason instead of being converged.

<!-- changelog.d/1288-talk-speech-tools.changed.md -->
- **Talk derives its speech tools from `Tool.speech_params`** (#1288). Talk's allowed tools are its read tools plus every registered tool that declares speech, not a fixed `respond`/`speak` list, so a core speech tool such as `say` is allowed when registered. Body and world affordance tools stay forbidden even when their YAML declares `speech_param`: Talk remains disembodied (#1841). `maxim.console.handle.TALK_CONVERSATIONAL_TOOLS` is replaced by `TALK_READ_TOOLS` and `talk_conversational_tools(registry)`.

<!-- changelog.d/1839-stdin-slice.changed.md -->
- **The simulation's operator input moves to its own module** (#1839): the stdin phase of `start_simulation_mode`
  (the operator command parser, the stdin reader thread, the interactive DM thread's start and the interactive hint)
  moved verbatim to `maxim.simulation.operator_input.start_operator_input`. No behaviour change; a test that fakes
  the run's stdin reader now patches `operator_input.read_operator_lines` / `operator_input.stdin_reader_raw`.

<!-- changelog.d/1856-orphan-lint-dotted-paths.changed.md -->
- **The orphan-module lint keys modules on dotted paths and matches references as whole tokens** (#1856); `maxim.memory.spatial` (`SpatialContext`, never imported) is marked dormant.

<!-- changelog.d/1858-world-integration-gate.changed.md -->
- **Every agent-loop entry point states each world component it leaves out** (#1858, the world-integration gate):
  `run_loop_stack` takes `bio=` (the stack the site built), `omitted=` (components never wired) and `optional=`
  (components that can be `None` at run time), each absence with a reason citing an issue. It refuses a component
  that is not the stack's own object (a second pain bus, a look-alike thought gate or hippocampus, a default network
  on a learner-less bus) and any unstated drop, and records in the run's state the components a run lacked
  (`maxim_runtime.loop_components_absent`) and the ones its call stated never wired (`loop_components_omitted`);
  the sim report's provenance and the Minecraft harness's `smoke_verdict` now carry both (`null` when unknown).
  `scripts/lint_loop_stack.py` checks the same statements at each call. The sim AUT now always takes the pain bus
  its bio stack built (an early sandbox-bus failure left it with none), and that failure and the sim AUT's
  DefaultNetwork build failure now log a WARNING (they were DEBUG).

<!-- changelog.d/845-legacy-replan-dormant.changed.md -->
- **The legacy loop's replan context is Dormant** (#845, owner decision 2026-12-10). No CLI or sim run reaches `runtime/loop_state.py::_build_replan_context`: its one caller is the public legacy `run_agent_loop`, and the prior-attempt section renders only when that loop's `memory` returns failed episodes, in practice a Hippocampus. It stays wired, but nothing new should build on it. Release-gate item `845.item1` is retired for that reason; #845 item 1's fix stays in as a capability.

<!-- changelog.d/b0b-aut-attribution.changed.md -->
- **A sim report now says whether it establishes the model the agent under test ran on** (baseline floors B0b PR 1,
  `docs/plans/baseline_floors_b0b_approach.md`): `report.json` provenance moves to `provenance_schema: 3`.
  `aut_model_attribution` is `established` or `not_established` (the old spelling, so a pre-B0b reader still reads
  "no claim"), with every refusal listed in the new `aut_model_attribution_reasons` (a closed set: the six
  attribution rules of #1227's decision I7, a citable finish, one hashed local model file on the AUT's router, a fresh
  session). Each `llm_calls` router also carries its per-(role, agent id) counts (`identities`; ids other than the
  AUT's and the reserved ones are hashed with a per-record salt, `identity_hash_nonce`), plus `window_started_total`.
  The AUT's and narrator's router serials are read from the routers the run handed out, not from their workers. The
  evidence gate recomputes the verdict and refuses an `established` it cannot reproduce; schema-2 records judge as
  before. All new keys are additive (`_format_version` unchanged).
- The in-process llama model file is now hashed from when it is loaded (in a process that runs sims), not at report
  time; a local server's calls take its file hash only when the server reports serving that file (otherwise the
  window is stamped incomplete, naming the unverified join); and a server hashed only after it began serving, or
  whose model file changed between its launch and its hash, is stamped `local_file_late` (still valid for B0,
  refused for the AUT claim).

<!-- changelog.d/device-registry-1d-i-builtins.changed.md -->
- Built-in controller types (`reachy_mini`, `simulated`) now always win over a plugin or caller registered under the same name (#1806 D18). An entry-point plugin named after one is not loaded, with one WARNING, and `RobotRegistry.register_controller_type` raises the new `BuiltinControllerTypeTaken` (a `ConfigurationError`) for any other class under a built-in name. Before, a plugin could replace the Reachy controller and its motion-safety clamps. `RobotRegistry._discover_entry_point_plugins` is renamed `discover_plugins`.

<!-- changelog.d/peer-yml-key-export-warning.changed.md -->
- When a router build falls back to the deprecated `peer.yml` for the large lane, it exports the leader key to
  `MAXIM_LANE_LARGE_REMOTE_API_KEY`, where child processes inherit it. Maxim now says so, with the fix.
  - **New warning:** `The leader key comes from the deprecated peer.yml and is exported to
    MAXIM_LANE_LARGE_REMOTE_API_KEY, which child processes inherit.` with a fix: `maxim peer connect <url>`, or, on a machine with a cloudflared config (likely a leader), deleting the
    stale peer.yml. It is
    logged once per process (a user warning in the display and a log line, event `peer_yml_key_export`, not a Python
    `warnings` warning), and it never includes the key.

### Fixed

<!-- changelog.d/1263-concept-extractor-owned.fixed.md -->
- **A bio stack's end stops the ConceptExtractor worker its builder started** (#1263): `BioStack.on_session_end()`
  now flushes and stops it through the new `MemoryHub.stop_background_workers()`, the counterpart of
  `start_background_workers()`, which the hub's session end and `MemoryHub.shutdown()` now use too. It leaves the worker
  alone while a live loop holds the session, and the stop is not terminal: a fresh session open restarts it. Before
  this, survival-world harness teardowns that ended a still-open harness session through the stack's end alone (after
  the water trial's reopen, for one) left one worker running per row in a multi-row process. The robot runtime's
  teardown now flushes before it stops the worker and logs a failure instead of swallowing it. The tests that build
  stacks, hubs and agents now stop what they build through a new `owned` fixture; a fast run of them used to leave
  about 150 workers alive.

<!-- changelog.d/1263-dn-restart-resubscribe.fixed.md -->
- **A restarted DefaultNetwork hears the bus again and never acts on input from before the stop** (#1263 part 3). `DefaultNetwork.stop()` unsubscribed `on_percept` from the agent bus, and `start()` never subscribed it back, so a DefaultNetwork restarted with a bus ran deaf to every `Percept`. A stop also left the last percept and detections in place, so a restarted network's first ticks could aim a gaze at a target from before the stop. `start()` now restores the subscription. `stop()` clears the stale input, and the next `start()` clears it again for any percept still in flight. This is a capability, not a fix to a shipped run. No shipped path restarts the same instance: the built-in modes never disable the network, the robot and the sim build a new one per run, and nothing builds a stack network.

<!-- changelog.d/1263-memctx-pool-owner.fixed.md -->
- **MemoryAgent's `memctx` worker threads no longer outlive a run** (#1263, its memctx part). The pool that runs the memory queries in parallel was one class-level `ThreadPoolExecutor`, created by the first MemoryAgent in the process and never shut down, so its four workers outlived every run's teardown. Each call that fans the queries out now owns its pool and shuts it down before it returns. A query that times out is not waited for: one that had not started is dropped, and a running one keeps its thread until it returns, for good if it is deadlocked. While such a query still runs, the agent's next calls raise `TimeoutError` at once instead of starting more threads, so a hang holds at most four.

<!-- changelog.d/1839-bare-new-display.fixed.md -->
- **`/new` and `/display` with nothing after them reach their own commands** (#1839): typed alone during a
  simulation, they used to go to the narrator as operator guidance (`USER GUIDANCE: /new`). Each now shows its usage
  (`Usage: /new <goal>`, `Usage: /display clean|bio|debug`).

<!-- changelog.d/1839-setup-abort.fixed.md -->
- **A simulation whose setup fails releases what its setup started** (#1839): a run that raised before its main loop
  (a model refusal, a stop during the model load, a Ctrl+C, a defect in a builder) used to leave behind its threads,
  its LLM workers, its sandbox, sim logging, the LLM cancellation flag, an adopted agent's tool lease and pain-bus
  subscriber, and its serving registration, which stamped every later sim in a long-lived process `concurrent_sims`.
  Each resource is now registered as it is started, and a failed setup releases them in the run's own teardown
  order, then re-raises the original error unchanged. A pending stop bounds every wait, and a second Ctrl+C cuts the
  waits but not the releases. One log line names what was released: WARNING for a typed
  refusal, a Ctrl+C or a clean exit, ERROR otherwise.

<!-- changelog.d/1858-world-wiring.fixed.md -->
- **The Minecraft harness and the robot now hand their loops the enrichment pipeline and thought gate their bio stack builds, and the robot its pain bus** (#1858 PR B; closes #1858, and the robot gap #1851 named).
  - Minecraft (`simulation/minecraft_harness.py`): the loop gets the stack's enrichment pipeline and thought gate. Every `scripts/survival_world/*` run is affected. Exp 58 and 60/61/62 were measured without them, so their ledger rows remain claims about that earlier composition. A re-run of those rows checks out the commit before this change. There is no flag to restore the old composition (owner, 2026-12-05). The DefaultNetwork stays out: a headless one has no input in this world (no bus, behaviours or motor), so it is stated `omitted` pending #1949.
  - Robot (`embodied_runtime/agentic_runtime.py`): the loop gets the stack's pain bus, enrichment pipeline and thought gate. Each is `None` only when the stack's build failed, and the run records that absence. None of the three dispatches motion itself: the stack's pipeline has no reflex registry, and the loop hands its pain bus only to a sim adapter, which a robot run never builds. The gate and the pipeline do change what the LLM sees and when it deliberates (up to two cycles a turn once the gate passes); its tool calls still reach motion only through the executor, the fear gate and `goto_target`. The robot is out of service, so this rests on the unit pins alone, with no run behind it.
  - Each run's `loop_components_omitted` record now lists `default_network` and `imagination_trigger` for Minecraft, and `imagination_trigger` for the robot.
  - `run_loop_stack` now refuses a closed DefaultNetwork (`close()` is terminal), and a DefaultNetwork the loop is handed but cannot start is recorded in the run's `loop_components_absent`, so the record matches what ran (orchestrator sim AUT included).

<!-- changelog.d/1866-aut-live-walk.fixed.md -->
- **A persistent agent's tools are restored after an adventure even when its loop outlives the run** (#1866, #1867):
  when an adventure ended while the agent's loop was still running (a stop whose join expired, or the unattended
  ceiling), the tool-lease restore, the default network's pain-bridge close and imagination's link decay were
  skipped for good, leaving the agent's tool registry in campaign shape. They now run once, in order, when that loop
  exits.
  - Until they run, a new adventure, `talk()` and `rest()` raise `AdventureStillEnding`, and the console answers 409
    ("the previous adventure is still ending"). `MaximHandle.adventure_still_ending()` reports it, and
    `MaximHandle.stop()` returns False while it is owed. A lease restore that failed keeps the agent refused, naming
    the step; restart the console (or build a new handle) to recover.
  - The unattended 300 s join ceiling now applies to a persistent agent's run too.
  - A simulation's session snapshot (what `--resume-sim` and `/new` read) is never taken while the AUT still runs:
    it is taken when the AUT exits, after imagination's decay, so resumed runs no longer carry imagined links at full
    strength (#1867). A session whose snapshot is still owed (the process exited before the AUT did, or a store failed
    to save) names the owed stores, and `--resume-sim` and `/new` start without those, saying so, instead of reading
    a missing store as "never written".
  - An abandoned memory session now stops the concept extractor without a flush while it is still ending, so a new
    session's extractor is never stopped by an old session's abandon. `SessionOwnership.abandon` is removed; the one
    abandon is `MemoryHub.abandon_session`.
  - The default network's pain bridge is closed when its owner is done with it (`DefaultNetwork.close()`): a
    simulation's at its loop's end, the robot's at runtime teardown, and a robot wake no longer leaves the previous
    wake's dead pain subscriber behind.

<!-- changelog.d/1866-extractor-one-consumer.fixed.md -->
- **A persistent agent's concept extraction no longer stops for a whole session** (#1866): when a session end's
  stop of the ConceptExtractor timed out, the next session's restart saw the old worker still alive and started none,
  and the old worker then exited, so the agent captured episodes with no concepts extracted until its next session.
  Each worker now has its own stop signal, a restart starts a new one, and a worker told to stop no longer counts as
  running (so a shutdown no longer waits out a 5 s flush on it).
  - The extractor processes one capture at a time, and the next session restarts it only after the ATL, Angular Gyrus
    and cross-layer graph have reloaded and the reverse index is rebuilt. Before, captures queued since the last end
    could land in the ATL while the reload was clearing it, and be lost.
  - `ATL.find_or_create` looks up and stores in one locked step, so two threads naming the same new concept make one
    concept instead of two. The extractor's relationship formation does the same for its edges, through the new
    `ATL.find_or_define_relationship`.
  - An agent shutdown that hands its after-steps (stopping the memory workers, saving the cerebellum) to a running
    loop's session end now waits for that session's own end, and reports failure (`session_after_steps_dropped`)
    when that end was abandoned and the steps never ran. Before, it could report success. A console handle's
    `stop(deadline=)` then returns False.

<!-- changelog.d/1866-join-to-exit.fixed.md -->
- **A simulation's end waits for its agent to finish before it releases anything** (#1866): with no stop request, the
  tail joins the AUT and DM threads until they exit. Before, it waited 5 s (300 s for an adopted agent), then restored
  the persistent agent's tool lease and decayed imagination beside a loop that was still running. A stop request that
  arrives during the waits or the release now bounds everything after it and skips the roundup and the `/new`
  prompt, and no tail snapshots the AUT's state while its thread still runs (a stopped run's late save included).
  - Unattended runs get a 300 s ceiling (`sim_teardown.unattended_run()`): `maxim.imagine`, `maxim.campaign`,
    `maxim.research`, `run_campaign`, curricula, Roy arms, and a CLI sim with interactive mode OFF (a harness's
    `maxim --sim --interactive false`; owner decision 2026-11-30: such a run has no human to stop it). A console
    run stays attended. A join still running at the ceiling ends the run as the new typed abort
    `aut_join_ceiling` (exit 4), with no roundup; a CLI curriculum that hits it stops at that stage (`aborted_at`) and
    exits 1.
  - A Ctrl+C that lands while the tail is joining the AUT (a notebook's `maxim.imagine`) ends that run as `cancel`
    after its report is saved, and makes no process stop request, so the next run in the process starts unstopped.
    The interrupt is still re-raised, so it still ends a curriculum or Roy batch that called the run.
  - The CLI's campaign menu re-raises a pending stop (`EXPECTED_RUN_STOPS`) instead of printing "Failed to load
    campaign".

<!-- changelog.d/1898-proxy-stream-relay.fixed.md -->
- **A streamed completion through the leader proxy now reaches the peer as it is generated** (#1898): the proxy
  relayed the upstream body re-chunked to 16 KB, so a reply arrived in 16 KB bursts, and a reply under 16 KB all at
  once at the end, over the tunnel and over the LAN alike. Each upstream read is now forwarded and flushed as it
  arrives.
  - Time-to-first-token and pacing measured through a leader proxy before this fix measured the batching, not the
    model: do not compare them with measurements taken after it.
  - The proxy no longer forwards an upstream `Content-Encoding` header: the body it relays is already decoded.

<!-- changelog.d/1899-tunnel-autospawn-ours.fixed.md -->
- **A leader now starts its own cloudflared tunnel when the machine runs cloudflared for other tunnels** (#1899).
  The auto-spawn skipped whenever any `cloudflared tunnel run` process existed, so a leader on a box serving other
  tunnels reported ready while its own tunnel answered HTTP 530.
  - Only a process that provably serves the tunnel in the leader's config counts: its tunnel UUID on the command
    line, or an absolute `--config` naming it. One that cannot be identified does not count, so the leader
    spawns. That covers a `--token` run, a run by tunnel name, and a bare `cloudflared tunnel run`, which is
    what the official Docker image runs with `TUNNEL_TOKEN`. At worst Cloudflare runs a second connector for
    the same tunnel.
  - `maxim tunnel start` no longer refuses, and `maxim tunnel status` no longer reports "running", because of
    another tunnel's cloudflared or service.

<!-- changelog.d/1902-sdk-transport-deadline.fixed.md -->
- An abandoned OpenAI or Anthropic call now ends its blocked read within a quarter second on every transport, not
  just the leader's (#1902 follow-up). Before, the SDK read until its own timeout (60 s by default), holding the
  inference lock past a stop, on: the default endpoint (an OpenAI provider with no `base_url`, and every Anthropic
  provider), a provider with `strict_address_check` and no address policy, and any provider reached through an
  HTTP(S) proxy. Both backends now hand their SDK a client Maxim builds; for the default endpoint it reads the
  environment's proxy and CA settings as the SDK's own client did.
  It also sets the TCP keepalive the Anthropic SDK sets on its own client (idle 60 s, then a probe every 60 s, 5
  probes) on direct connections, so a long call behind a NAT or firewall idle cutoff fails when the OS notices
  instead of hanging until the SDK timeout.

<!-- changelog.d/1906-matplotlib-preflight.fixed.md -->
- **A robot run no longer stops at "Matplotlib font preflight failed" on a host without matplotlib** (#1906). Nothing
  in maxim plots, and the default `rtm` segmenter needs only the `vision` extra, yet the embodied runtime refused to
  build its segmenter unless matplotlib's font cache loaded. With matplotlib not installed, the preflight and preload
  now pass (a DEBUG line, no warning): there is no font cache to crash on. When the preflight does fail, its warning
  now names the cause, the child's last stderr line, instead of only an exit code that left the reader at font caches.

<!-- changelog.d/845-replan-real-episodes.fixed.md -->
- **The replan prior-attempt extractor reads real episodes** (#845 item 1). `runtime/loop_state.py::_build_replan_context` now builds the "Prior Plan Attempts — ALL FAILED" list from the failed episodes the Hippocampus recalls for the goal (queried with `success=False`). Each entry carries the episode's tool and params, summarised by tool and param names only, never stored text. Before, it read fields no real episode carries. No CLI or sim path reaches this site yet: its one caller is the public legacy `run_agent_loop`, and only when it is handed a Hippocampus as `memory`. Tool and param names that are not plain identifiers are dropped before they reach the prompt. The long-term promotion headline's preview now names the episode's tool and goal instead of always being empty.

<!-- changelog.d/device-registry-1d-i-probe-cache.fixed.md -->
- A probe-cache entry (`util/last_probe_status.json`) stamped in the future is no longer fresh forever (#1806). Before, one planted entry could strip a remote route on every start.

<!-- changelog.d/peer-yml-migration-deadlock.fixed.md -->
- A peer whose first run migrated `peer.yml` into `config.json` (config.json absent, peer.yml present, no
  cloudflared config) hung forever at its first config read: the migration's write cleared the config cache while
  the read still held its lock. The lock is re-entrant now.

<!-- changelog.d/reachy-sdk-pin-1806.fixed.md -->
- The `reachy` extra now installs `reachy-mini>=1.8.3,<1.9`, the minor line of the daemon Maxim is tested against. The old `<2.0` range resolved reachy-mini 1.15, which a pinned robot then refused as SDK/daemon minor drift, so a fresh install could not connect to a pinned robot (#1806). The `maxim doctor` and controller fix hints now name the same range and drop the `[gstreamer]` extra, which reachy-mini never declared.

<!-- changelog.d/swap-cache-clear-before-send.fixed.md -->
- A leader's model hot swap (`maxim peer llm <model>`) now clears the proxy's cached model list before it answers,
  on every outcome. Before, the answer went out first, so a peer that read `/v1/models` right after the swap could be
  served the old model's list.

<!-- changelog.d/waiting-input-consume-1928.fixed.md -->
- **An observation text no longer waits in a slot a later tick can overwrite** (#1928): the agentic loop used to
  leave a text that did not address the agent (a sim's vision or scenario line, game chat) in `state.data["cli_input"]`
  until §3 published it, and any later merge carrying a `cli_input` key (None or a new line) erased it before memory
  heard it. Every observation text is now published when it arrives, and the observation's `cli_input` set leaves
  `state.data` at arrival, by identity. Behaviour changes:
  - Non-addressed observation text is published to memory when it arrives, under its own source (`minecraft`,
    `vision`, ...; a source spelled `comms:` becomes `observed:comms:...`), as observed content (`Percept.content`),
    never as `cli_input`. It used to be published only if it survived until §3, and then stamped `"cli"`.
  - A non-addressed text no longer triggers ExecAgent's urgent proposal, the wake word, the 0.9 salience boost or a
    hard override (a game chat line "time to sleep" is no `request_sleep`); the salience and novelty triggers still
    apply. The double turn (a text taken at §1.2 and fired again at §3) is gone.
  - `ReachyEnv.step` no longer consumes the cli-log tail (`observe(consume_input=False)` omits `cli_input`); the next
    tick's `observe()` delivers a line typed during a tool run as operator input. The agentic loop's follow-up merges
    strip a `cli_input` / `cli_input_field`, with one WARNING per environment type when the dropped text is truthy.
  - Provenance: sim text §3 used to stamp `"cli"` now renders as external.
  - A non-addressed text's arrival publish never adds it to memory's typed inputs (`_cli_inputs`), so the publish alone
    puts nothing in `loop_submit`'s held-input fold or new-input scan; once taken it is the tick's input as before
    (`store_user_input` -> `record_command`). It does not count as `had_user_input` in consolidation; staged episodic
    formation keeps its words in `Perception.observations["text"]` (only for such an arrival percept, marked by
    `Percept.observed_arrival`, which never crosses a wire), which recall and search read.
  - A text waiting in the deferred input slot is submitted once, when it is taken, not also by the scan, the follow-up
    fold or the #1451 re-plan. A restored `RuntimeState` no longer carries a `cli_input`.
  - The context scan moved onto the shared `is_unread_input`, so it now skips `[ACTION_FOLLOWUP` lines too.
  - A raising `publish_arrival` is logged (Stage-1 `swallowed_exception`) and the input kept, on the addressed path
    too, instead of raising out of the tick.
  - `run_agent_loop` over a `ReachyEnv`: the episode snapshot after a step keeps the tick's `cli_input` (`step` no
    longer returns `cli_input: None`).
  - Embedder API: `publish_arrival` takes a new required keyword `addressed=` (on `Agent`, `PerceptionAgent` and
    `MaximAgent`); an override that does not accept it is still called for addressed arrivals, and is not called for
    non-addressed ones. `loop_controller.is_unread_input`, `set_aside_run_end` and `take_replan_inputs` take a
    required keyword `waiting=`.

## [1.3.5] - 2026-12-05 — "Quiet room"

The gates release: plan approval, the framing of untrusted text and an offline mode the process enforces now hold,
fewer private words reach the logs and the cloud, and every LLM call is now attributed to the agent and role that made
it, or recorded as `unattributed` when none is bound. It carries no new behavioural claim. Breaking in three places,
each marked below with its migration, and more changes break some callers (the last bullet before the sections).
- **Read the Security section first** (#1185, #1519, #1685, #1751, #1752, #1775, #1801, #1806 PR 0). It names
  four advisories (three in Security, GHSA-6q46 under Fixed): [GHSA-vqv5-8452-qvm5](https://github.com/dennys246/Maxim/security/advisories/GHSA-vqv5-8452-qvm5) (strict redaction and the current percept), [GHSA-6q46-55c7-j3qr](https://github.com/dennys246/Maxim/security/advisories/GHSA-6q46-55c7-j3qr) (the
  leader proxy's request target), [GHSA-rjg9-f5r9-7x7p](https://github.com/dennys246/Maxim/security/advisories/GHSA-rjg9-f5r9-7x7p) (a provider's endpoint and key are its own) and
  [GHSA-rm3x-grr2-hfff](https://github.com/dennys246/Maxim/security/advisories/GHSA-rm3x-grr2-hfff) (lane API keys and the console token in logs). **Rotate your leader key** if a peer ran
  1.3.4 or earlier with a remote lane, and the console token (`maxim serve --rotate-token`) if `maxim serve` ran with its output going to a log.
- **Breaking:** `AgentConfig(with_bio_stack=True)` refuses `remembers=False` or `learns=False` (#1225); LLM-calling
  components need `role=`, and `run_loop_stack` needs `identity=` (#1227); `MaximAgent(shared_router=)` and
  `ExecAgent(shared_router=)` are required, and `None` now means no LLM (#1228).
- **The gates:** a "yes" at the plan prompt runs the plan exactly once, and only a whole yes-or-no word counts
  (#1185); a simulation adapter no longer answers "yes" on its own (#1723); a model that keeps naming a refused tool
  no longer loops (#1549, #1550); a goal's tool call is closed instead of proposed on every pass (#1414). Stored outside
  text reaches a prompt only inside an untrusted-content frame, and a live voice request is labelled (#1519).
- **Offline:** `llm.offline` (config format 1.5) runs in-process lanes only, and every path that would fetch or spawn
  refuses first with a typed `OfflineRefusal` (#1315 items 10a and 10b). `maxim.advisor` is checked point by point
  against AvServ plan 50 §18 (#1783).
- **Routing and identity:** llm.json `tiers` now apply, and a routing config that cannot be applied as written
  refuses the run (#1601). A two-model run runs the cognition of the agent under test (AUT) on the AUT's model, and
  refuses when that router cannot be built (#1228). An LLM call's identity is bound at the run or thread boundary
  (#1227).
- **Robots:** `robots.yaml` is strict and typed, a broken file stops a robot run instead of running headless, a
  networked entry can no longer ask for this machine's camera, and a `hardware_id:` pin is verified on connect
  (#1806 PR 0, 1a, 1b, 1b-ii). `maxim --device <name>` (or `$MAXIM_DEVICE`) connects exactly one robots.yaml entry or
  refuses (an unpinned entry needs `--unpinned`), and once any entry is pinned a legacy run on an unpinned robot
  needs `--unpinned` too (#1806 PR 1c, experimental). Stopping
  the app mid-reply now lets the process exit within its deadline instead of being killed (#1902).
- **Memory:** sleep no longer deletes a record of what a person said without compressing it first (#1710); the
  embedding file loads with pickle off and saves atomically (#1685, #1531); saved id indexes no longer follow
  `PYTHONHASHSEED` (#1789); `maxim.run(learning=True)` recalls memories into its prompt (#1844).
- **The loop:** slices 6, 7a, 7b and 8 take `_run_agentic_loop_body` from 2,140 to 902 lines (#1323; #1845 moved the
  last 34), and every agent stack (talk, `maxim.run()`, the CLI, the robot, the sim's AUT, a sub-simulation, the
  Minecraft harness) starts its loop through `bootstrap.run_loop_stack`, which makes each stack component a required
  keyword (#1840).
- **The Console:** the wheel vendors maxim-pulse v0.4.4, contract 0.6.0, unchanged from 1.3.4.
- **Evidence:** T1-16 stays EARNED (narrow), as in 1.3.4. T1-2 (Exp 37) ships STALE under the committed exception
  `release-1.3.5-T1-2`. T1-13/14/15 stay PARTIAL (floor matched under BF2).
- **Known open defects** ship under 11 committed owner exceptions (`docs/plans/silent_wrong_exceptions.json`):
  silent-wrong #1788, #1866, #1811, #1867; security #1342, #1609, #1632, #1729, #1753, #1806, #1825.
- **Open issues:** 231 at the 1.3.4 cut, 260 on 2026-12-03. Announcement: `docs/announcements/release_1_3_5.md`.
- **Also breaking for some callers** (each in its section, with its migration):
  `maxim.runtime.tool_dispatch.safe_agent_name` is removed (#1352); `bounded_words` and `RECALLED_WORDS_MAX_CHARS`
  leave `maxim.memory.text` for `maxim.utils.prompt_text` (#1352); `maxim.agents.WorkingMemorySet.add` requires
  `provenance=`, a `maxim.utils.prompt_text.Provenance` (operator, external or internal) (#1519);
  `PolicyType.ASK_ORCHESTRATOR` and `ask_orchestrator()` are removed, and `run_agentic_loop(response_policy=)` without
  `percept_source` is a `TypeError` (#1736); `SimulationAdapter`'s `response_policy=` is required (#1185);
  `maxim.simulation.interactive` (`run_interactive_sim`) and `simulation_generator.warm_generator` are deleted
  (#1840); a version 1 semantic embedding file is refused and the cache starts empty (#1685); an llm.json routing
  config that cannot be applied as written refuses the run (#1601); Maxim no longer reads `./robots.yaml`,
  `./llm.json` or `./data/util/llm.json` from the launch directory, and `hardware.load_robots_config` and
  `RobotsConfig.from_yaml` raise `RobotsConfigError` on a broken file (#1806 PR 0); setting only `MAXIM_ROBOT_NAME`
  no longer enters the robot runtime, and `--rob`/`--robo` are ambiguous (#1806 PR 0);
  `BenchmarkRunner.write_paper` returns `(path, cause)` (#1680); once robots.yaml pins any robot, a run that would
  land on an unpinned one is refused unless you pass `--unpinned`, and a failed connect of a robot chosen by
  `--device`/`$MAXIM_DEVICE`, or of any robot once robots.yaml pins one (even with `--unpinned`), ends the run instead
  of running headless (#1806 PR 1c); a failed mid-stream read through `maxim.utils.http.stream_post` raises Maxim's
  typed `HTTPError` subclasses instead of a raw `httpx.HTTPError` (#1902); an explicit llm.json provider entry no longer
  inherits the active profile's `base_url`, `api_key_env` or `api_key`, so one that relied on that needs its own key
  (GHSA-rjg9-f5r9-7x7p); `maxim serve` no longer prints the console token to a redirected stdout (`--show-token`
  still does).

### Breaking

<!-- changelog.d/1225-bio-stack-flags.breaking.md -->
- **`AgentConfig(with_bio_stack=True)` refuses `remembers=False` or `learns=False`** (#1225): the bio stack builds a
  Hippocampus and a NAc whatever those flags say, so `create_full_agent` used to undo them in silence. The
  contradiction now raises `maxim.exceptions.AgentConfigContradiction` (a `ValueError`) where the config is built.
  To migrate, drop `with_bio_stack` for a lightweight agent without one of them, or keep both flags `True`.

<!-- changelog.d/1227-request-identity-keywords.breaking.md -->
- **LLM-calling components need a `role=`, and `run_loop_stack` needs `identity=`** (#1227). These are required
  keywords:
  - `role=` (a `maxim.utils.call_identity.CallRole`) on `maxim.agents.MaximAgent`, `ExecAgent` and `LLMWorker`,
    `simulation.narrator.Narrator`, `simulation.dm_runtime.DMRuntime` and `SpawnSubSimulationTool`;
  - `role=` on `FearAgent`, `EntityDesigner` and `ToolPainBridge` when an LLM is given, and `fear_role=` on
    `AgentFactory.create_full_agent` with `fear_llm=`;
  - `identity=` (the agent id to bind) on `runtime.bootstrap.run_loop_stack`.

  Calling without them raises `TypeError` (`ValueError` for a blank `identity`). **Migration:** a standalone
  agent passes `role=CallRole.AGENT`; a simulation's agent under test passes `CallRole.AUT`, and its world
  `CallRole.NARRATOR`.

<!-- changelog.d/1228-maxim-agent-router.breaking.md -->
- **`MaximAgent(shared_router=)` and `ExecAgent(shared_router=)` are required keywords** (#1228): every caller states
  which router the agent's ExecAgent runs on, so none builds a second, private one by default. Pass the router you
  already hold, `None` for an agent with no LLM (it then builds none, also after `adopt_router(None, ...)`), or
  `maxim.agents.exec_agent.BUILD_OWN` to keep the old lazy build from `load_llm_config()` (the CLI's agentic path,
  which asks for download consent there). **`None` used to mean the lazy build; it now means no LLM; pass
  `exec_agent.BUILD_OWN` for the old behaviour.** An agent started with `None` (`ExecAgent.on_start`) logs one
  WARNING naming `BUILD_OWN`. `maxim.run()`'s agent and the console's talk agent now use their own
  run's router. The `agent_profiles.exec_agent` override applies only to that lazy build; a handed-in router
  bypasses it, and a WARNING says so once when they differ. The robot runtime hands its late-built LLM over with
  the new `ExecAgent.adopt_router(router, worker)`.

### Security

<!-- changelog.d/1185-approval-intent-whole-word.security.md -->
- **Gating prompts no longer read a refusal as a "yes"** (#1185): the plan-approval parser approved "stop, don't
  run it", "not ok", "that is not fine" and "no good", read "No." as unknown, and flipped mixed replies with
  `PYTHONHASHSEED`. Plan approval, action confirmation and the timeout-retry prompt now share one reader,
  `runtime/approval.py::classify_yes_no`:
  - only a whole reply of `yes`, `y` or `approve` approves, and only `no`, `n`, `reject`, `cancel` or `stop`
    rejects (case and surrounding punctuation ignored, so "Yes." and "No!" work at every prompt);
  - "ok", "sure", "go ahead", "lgtm", "yes please" and similar now ask again, as do negations that are not a
    plain no ("not yet", "don't", "no problem", "wait"), questions ("yes?") and emoji;
  - a re-asked prompt is shown again (in a simulation, on the simulated person's channel too) and the reply is
    not sent to the model as a new turn;
  - the timeout-retry prompt reads yes, a whole number of minutes from 1 to 10, or no, and asks again for
    anything else; it no longer offers "skip", and "skip", "ok" and "sure" are no longer answers. A timeout
    retry is no approval: when nobody can answer it (a non-interactive run, or a sim with no response policy,
    including an interactive scenario turn), the loop answers it itself, "yes" at most twice in a row and then
    "no", which ends the turn visibly ("Giving up on this turn"), counts toward the loop's LLM-failure count and, in
    a sim, records the LLM-unavailable marker. A person in an interactive run (not a sim) is still asked. This
    changes production: a headless run (`maxim.api interactive=False`, the console handle, Roy) used to park a
    timeout and never retry, and a sim with no policy used to retry without limit; both now retry twice, then
    stop. Any LLM turn that is not a timeout resets the count;
  - a tool result that arrives while a prompt is waiting is never read as its answer;
  - in a simulation, the response policy's answer to a pending confirmation is no longer dropped when the
    narrator's next sentence arrives in the same tick; the answer goes first and the sentence is the next turn,
    with its memory record and recall cue kept;
  - inputs that arrive together are taken one per tick, oldest first: newer input no longer overtakes words
    waiting behind a prompt's answer, and a voice turn that arrives with typed input is no longer dropped;
  - a re-asked prompt shown to a simulated person no longer counts as an action. Report action totals, tool
    counts and success rates, the substrate action budget and the stall detector now count only real actions:
    every loop-made marker (`ActionRecord.is_synthetic`: `_gating_prompt`, `_llm_unavailable`,
    `_deliberation_noop`) is left out. A run that recorded any such marker is not comparable on those numbers with
    earlier reports; `actions.jsonl` stays complete.
- **A simulation adapter no longer answers "yes" on its own** (#1723): `SimulationAdapter.resolve_plan_approval`,
  `resolve_confirmation` and `resolve_timeout_retry` answered "yes" whenever the bridge's policy could not be
  reached, which in production was always (the adapter was handed the bridge's percept source, never the bridge),
  and also swallowed any error from the policy into that "yes". They now ask the policy the sim passes explicitly,
  a failing policy's error propagates, and an adapter with no policy answers nothing.
- **`ResponsePolicy` ASK_ORCHESTRATOR is removed** (#1736): `PolicyType.ASK_ORCHESTRATOR` and
  `simulation.response_policy.ask_orchestrator()` never had a route to the orchestrator, so the loop answered in
  their place. Nothing constructed them. A response policy passed to `run_agentic_loop` without a
  `percept_source` is now a `TypeError` instead of being dropped.
- **A sim policy's timeout "yes" no longer runs a parked action**: with a confirmation and a timeout retry both
  pending, the reply was routed to its prompt only when the loop itself made it, so the policy's "yes" ran the parked
  action and left the retry stranded. Every loop reply now carries the prompt it answers. A parse failure
  (`llm_fallback`) counts as a failed LLM turn, and the loop's own "no" is no longer reported as a person's.

<!-- changelog.d/1519-stored-percept-framing.security.md -->
- **Stored outside text reaches a prompt only inside an untrusted-content frame, and a live voice request is labelled
  on its first prompt** (#1519, #1516 F15). Framing covers stored and recapped text; the turn's own live request is
  labelled, not framed.
  - Live routes closed: a recalled episode's goal and the ATL names under "Related concepts" (enrichment, so the
    enrichment section, working-memory thoughts and the deliberation transcript), a tool's result text in
    `recent_outcomes`, and the file names in the CWD listing.
  - Latent routes closed: the working-memory recap (the live loop's `enrich()` passes no working memory, so it was
    one wiring change from the prompt), PromptBuilder's Dormant memory sections and ExecAgent's Dormant prompt, which
    also no longer shows an inbound message's sender.
  - Provenance now travels with each working-memory entry: `WorkingMemorySet.add` requires `provenance=` (operator,
    external or internal) and `WMEntry.prompt_text()` renders by it. Only `cli` (typed input, the sim narrator too)
    counts as the operator, shown defanged. Stored room-mic `voice` (any room-mic line naming the wake word) and
    `transcript` (owner decision 2026-11-21: anyone in the room or on a speakerphone can produce either) and every
    `comms:*` source are external, shown framed. One helper renders it all: `utils/prompt_text.py::frame_external`.
  - A live voice request stays the turn's request, so voice still commands the robot. On the FIRST prompt of a voice
    turn, its `=== User Request ===` is labelled as heard on the room microphone from an unverified speaker, not
    typed by the operator. The loop carries the source with the request (`LLMRequest.triggering_input_source`) and
    never reads it from the text.
  - Not labelled yet (tracked in #1729, the voice-gate PR, on #1185's `InputSource`):
    - deliberation re-prompts;
    - follow-up prompts;
    - inputs held while a submit is in flight;
    - the deferred `=== New Instructions ===`;
    - conversation history.
  - Gating effectful tools on a voice-sourced turn behind typed confirmation is designed, not built
    (`docs/plans/voice_turn_gate_1519_approach.md`).
  - Cloud redaction no longer turns a frame's closer into `[REDACTED_PATH]`. Only a COMPLETE frame counts, by the
    one pairing rule every frame consumer now shares (`content_safety.frame_spans`): an opener whose closer never
    comes, one repeated before its closer, or one whose span would cross a section header (an opener forged in
    unframed text with a live id) is not a frame, so every private header after it is still redacted. A frame's
    body never holds a section header line: `frame_tool_output` turns every line break `str.splitlines` honours
    (U+2028 included) into a newline and quotes every line the one header predicate
    (`content_safety.is_section_header`: `=== Name ===` or `NAME:`) calls a header, and the redactor finds its
    sections with that same predicate and splitter. A private-shaped header INSIDE a complete frame is no longer
    redacted: the framed body is external text, not the agent's private section.
  - Stored records holding a frame written before this change, whose body had a bare `NAME:` line, lose their keyed
    text: the pairing rule refuses such a frame, so the whole value keys to nothing (accepted, fail-closed, owner
    decision 2026-11-21). New records are quoted correctly.
  - A recent outcome's result is framed as its follow-up is: external for a network tool or for a tool that replays
    stored text (`untrusted_output`). A system-written note (`SYSTEM: …`) is shown unframed as the agent's own
    guidance: any tool name in it, model-proposed or not, is cleaned to `[\w-]` first
    (`content_safety.safe_tool_name`, also applied to every recent outcome's tool label), and the note's shape (one
    line, no control or format character, no frame marker) is checked, so model output can neither forge it nor
    crash the run. Format characters are Unicode's whole `Cf` category, from the Unicode database.
  - A truncated CWD listing is cut inside its frame, so no file name is ever shown outside it.
  - Invisible characters in tool output are made VISIBLE instead of stripped (owner decisions 2026-11-21): every
    Unicode format character (`Cf`: soft hyphens, bidi overrides such as U+202E, tag characters, ZWJ and ZWNJ) in a
    framed body is shown as `<U+XXXX>`, its code point, so a Trojan-Source bidi trick is visible to a coding agent.
    The literal text `<U+` is itself shown as `<U+003C>U+`, so the escape is one-to-one: a literal `<U+202E>` in a
    file and a real U+202E never look alike. A family emoji or a Persian word stays legible (`👨<U+200D>👩`,
    `می<U+200C>خواهم`). Inside a marker-shaped span they are still neutralized, so defanging is unchanged.
  - No file write can introduce an invisible character that was not there (owner decisions 2026-11-21). The rule is
    the same for a raw format character and for its `<U+XXXX>` escape:
    - `edit_file` unescapes its old text and context fields exactly, to match the file's real bytes. If that text is
      not in the file but the text as typed is (a file that really holds `<U+202E>` as text), it uses the typed text;
      each context field falls back the same way.
    - Its new text may keep only the format characters the matched old text held, counted per code point. Any other,
      raw or escaped, is written as visible `<U+XXXX>` text, and the success message names it.
    - Every other writer (`write_file`, `write_sandbox_file`, `create_sandbox_script`, `write_shared_output`) writes
      any format character as visible `<U+XXXX>` text. The one exception is a leading byte-order mark (raw, or
      `<U+FEFF>`), which is kept as a real BOM when the write starts a file, but never on an append.
    - Every writer restores `<U+003C>` to `<`, so a read-then-rewrite of a literal `<U+` agrees with `edit_file`.
    - So Arabic or Hebrew RLM/LRM marks, ZWJ emoji sequences or soft hyphens written via `write_file` (or, in an
      `edit_file`, not present in the replaced text) are saved as visible `<U+XXXX>` text. Legitimate right-to-left
      or joiner text must come from the text being replaced, or be written through `bash`, whose text stays literal.
    - The code review (fear gate) sees the text that will be written, or a stricter version of it (it has no file
      content, so in `edit_file`'s literal fallback it reviews a real format character where a visible escape is
      written).
  - The enrichment log's ATL line carries concept ids, not names.

<!-- changelog.d/1685-embedding-file-without-pickle.security.md -->
- **The semantic embedding file loads with pickle off** (#1685): `EmbeddingStore.load` used `allow_pickle=True`, so a
  crafted `util/semantic_embeddings.npz` ran code when loaded (it takes write access to your state directory). The
  file is now version 2, with string arrays only. An existing version 1 file is refused with one warning and the cache
  starts empty: memories captured before then drop out of semantic search, because nothing re-embeds them. Running
  1.3.4 or older on the same state directory afterwards drops the cache again, since it cannot read version 2.
  Semantic similarity is off by default.

<!-- changelog.d/1751-followup-parse-log.security.md -->
- **Six log lines no longer carry a PRIVATE or SECRET tool's output** (#1751). Each of these used to copy a slice of
  the tool's text into a log record:
  - the WARNING for a follow-up input that cannot be parsed (its first 100 characters);
  - the safety gate's per-call sim summary (80 characters), which the sim logger mirrors into `MAXIM_LOG_FILE`;
  - its "Tool … failed" line (200 characters of the error, for example a git command's stderr);
  - the `[AGENTIC] tool_result` line the CLI prints to stdout (100 characters);
  - the `[AGENTIC] goal_failed` line (the whole error, for example a test run's stderr);
  - the WARNING when a `write_file` overwrite retry fails (the whole error).

  These reach `MAXIM_LOG_FILE`, the sim stream or stdout, and the INFO and WARNING ones also reached the leader's
  `/v1/debug/logs` buffer. A PRIVATE, SECRET or unclassified tool's text is now shown only by its length and a digest. A PUBLIC or
  INTERNAL tool's text is shown as before.

  Not changed: a sim's `actions.jsonl` still records up to 1,000 characters of each tool's output (the #1404
  decision), and the sim's result keeps 200 characters of each in its action history.

<!-- changelog.d/1752-exec-prompt-redaction.security.md -->
- **Strict cloud redaction now covers every private section of the standalone exec prompt** (#1752; a residual
  of GHSA-8r36-g3rm-mf85 / GHSA-7xgg-5cm6-g46f). The standalone `ExecAgent` prompt's (unused by Maxim's own entry
  points, but a pymaxim user's `MaximAgent.on_start()` reaches it with a cloud-capable router) `RECENT SPEECH:`,
  `COMMS MESSAGES (SMS/Voice):` and `RECENT OUTCOMES:` sections had no redaction rule, so `strict` sent them to a
  cloud model whole. They are now classified as the main prompt's speech, inbound-message and tool-output
  sections are. Every body the prompt interpolates is now neutralized: speech, CLI inputs, comms and outcomes,
  then the memories with everything after them (causal predictions, learned associations, the bio enrichment,
  working notes, the workspace listing, statistics, the Default Network and the budget). A line that reads as a
  section boundary can therefore no longer end a redacted section early.

<!-- changelog.d/1752-redaction-classifications.security.md -->
- The last #1752 cloud-redaction classifications (owner decisions 2026-11-30): `maxim_command` results are now
  classified as the strictest of their commands (`MAXIM_COMMAND_SENSITIVITY`, previously unread; PRIVATE per the
  owner, 2026-12-01: redacted under strict and standard, sent under relaxed, never logged), where they were
  INTERNAL; run-time `sense_<entity>` tools stay private by intent; and the foundational prompt section is pinned to
  the packaged preamble only, so a workspace `AGENTS.md` or `CONSTITUTION` never reaches that cacheable, unredacted
  section.
- The standalone exec prompt's current percept no longer sends its `Voice command:` and `Message:` lines to the
  cloud under strict or standard (owner decision 2026-12-01): they are their own PRIVATE section, `CURRENT PERCEPT
  TEXT:`, neutralized like the prompt's other private bodies, while the percept's metadata still ships.

<!-- changelog.d/1775-reply-text-not-logged.security.md -->
- **A model's reply no longer reaches the logs as text** (#1775): replies, and text taken from them, were copied into
  log records. The sites were the router's JSON, `ANSWER_ONLY` and `TOOL_PROMPT` paths (50–500 characters, at DEBUG,
  INFO and, on a parse failure, WARNING), an NPC's line, the narrator's preview, the scenario generator's parse failure,
  the TTS lines, the critic's issues and the agentic stream's reasoning and plan previews. `MAXIM_LOG_FILE` records
  DEBUG, and a reply can quote a PRIVATE or SECRET tool's output it was shown. Each `LLMRouter` reply is now logged once,
  at the router's one dispatch, as its length and a stable digest (`cloud_redaction.text_shape`), as #1751 does for tool text,
  and every other site logs the shape or a count (`exec_agent`'s `goal_proposed` description too). No other log line or backend
  trace keeps reply text, so seeing the reply behind a parse failure means reproducing the call. The sim stream's `RESPONSE`
  record, `DELIBERATION`'s reasoning, the `SCENE` record (the narrator's prose and the approval prompt's quoted
  reasoning) and the `PERCEPT` record (the agent's incoming text, the narrator's prose and the person's typing
  included) keep their text in the sim-session JSONL, the console's Talk view, the ThinkingPanel and the Adventure
  view, but their copy in `MAXIM_LOG_FILE` now carries only the shape (owner decision, 2026-11-24). To read a sim's
  text after the fact, read the sim-session JSONL in `sim_sandbox/` (`sim_agent_*.jsonl`, `sim_log_*.jsonl`).

<!-- changelog.d/1801-url-redaction-boundaries.security.md -->
- **URLs are reduced where text leaves the process, not per call site** (#1801): an exception's text can carry a
  request URL's `user:pw@`, a private path or a `?key=` query (httpx puts the URL in its errors).
  - `configure_logging` installs a chained record factory. Every stdlib record renders with its URLs reduced: in its
    arguments before a precision cut (`%.50s`), in the formatted message, and in `exc_text`/`stack_info`. It reaches
    every handler, the leader's network-served `/v1/debug/logs` buffer and third-party records included.
  - `MAXIM_LOG_FILE`'s `data` payloads, `log_structured`, the agentic `AbstractionBuffer` (every producer; it feeds
    the memory agent's LLM context) and `sim_log` (its sinks, trail, JSONL, log-file mirror and terminal) reduce
    their structured data too. The conversation is the exception at the sinks: the agent's reply (`RESPONSE`) and the
    person's input (`USER`) reach the console chat with their links whole, and are still reduced everywhere they are
    persisted or logged.
  - On the wire and in records: the console's `/ws` events (but the conversation) and `HTTPException` details, the leader proxy's 4xx/5xx
    bodies and `/v1/debug/install-status`, `ToolOutput.error` (it reaches the planning prompt), recent outcomes, the
    parallel results, Roy's committed `result.json`/`summary.md`, and report.json's `llm_summary`. Memory sees the
    reduced error: failures that differ only by URL path now dedupe as one episode, and NAc links keyed on an error
    that began with a URL relearn. Success summaries are unchanged.
  - Sites that cut exception text now reduce it first, so a cut cannot leave a token as a "host".
    `scripts/lint_cut_before_redact.py` keeps the known forms from coming back.
  - `redact_urls` (now in the stdlib-only `utils/net.py`, re-exported by `utils/http.py`) also reduces userinfo
    that holds whitespace, JSON-escaped (`https:\/\/`) and `Path`-collapsed (`https:/`) URLs, and listed schemes
    in the Windows backslash form. Its accepted residuals are owner exceptions E1801-1..4 in
    `docs/plans/log_url_redaction_1801_approach.md`.
  - Two `AgentOutputManager` defects found on the way (`utils/agent_output.py`): the first `write_to_stream` to a
    stream nobody had opened deadlocked (a non-reentrant lock re-entered by the auto-open), and an empty
    abstraction buffer passed in was silently swapped for the global one (`or` where `is None` was meant).

<!-- changelog.d/1806-pr0-control-plane-write-deny.security.md -->
- **Agent file tools can no longer rewrite Maxim's own control-plane files** (#1806 PR 0; the first part of #1811,
  whose mode policy stays open): `write_file`, `edit_file` and the sandbox write tools now refuse, in every mode, any path under the resolved config directory
  (`~/.config/maxim/` or `$XDG_CONFIG_HOME/maxim/`: `mesh.yml`, `api_key`, `console_token`, `config.json`) and
  `robots.yaml`, `robots.yaml.bak`, `util/device_state.json`, `util/internet_access.json`,
  `util/internet_policy.json`, `util/hive_release_sequence.json` (the Oasis signer's anti-rollback counter) and
  `util/cost_state.json` (the cloud spend your budget cap is enforced from, at its default location: a
  `routing.cost_state_path` you set is not covered) and `config/llm.json` (the budget caps, `cloud_enabled` and
  the provider URLs) in the data home and the default `~/.maxim`. So an agent cannot grant itself internet access,
  roll back the signer, or raise or reset the budget cap by editing that file. An `llm.json` named by
  `MAXIM_LLM_CONFIG`, or a source checkout's own `data/util/llm.json`, is not covered.
  Before this, an agent started from your home directory could repoint or delete them. Code-execution tools
  (`bash`, `execute_file`, opted-in `run_tests`) are not covered; passive mode refuses those.
- **Maxim no longer reads an `llm.json` from the directory it was started from** (#1806 PR 0): with no
  `~/.maxim/config/llm.json`, `./llm.json` and `./data/util/llm.json` were the LLM config, so an agent working in the
  launch directory could plant one to raise its budget or turn on cloud calls. Move such a file to
  `~/.maxim/config/llm.json`; Maxim logs a warning naming one it finds and ignores. An installed package no longer
  reads `llm.json` next to its virtualenv's `lib/python3.X/` either (only a source checkout keeps its own
  `data/util/llm.json`). The CPU fallback's llama.cpp check now reads the same file as the loader, instead of
  its own `<home_dir>/util/llm.json`.
- **`create_sandbox_script` refuses a script name that is not a plain file name** (#1806 PR 0): a name with a path
  separator or a leading dot, or one that resolves outside the sandbox, is refused, and the script path gets the
  same `.git` and control-plane refusals as the other write tools.
- **`edit_file` now needs the same approval as `write_file`** for a write outside the workspace in supervised mode;
  the approval check only matched `write_file` before.

<!-- changelog.d/redact-text-keeps-frame-markers.security.md -->
- Cloud redaction no longer rewrites a frame marker. A tool output whose last line ended with a secret key (`token:`, `API_KEY=`) lost its frame's real closer to `[REDACTED_SECRET]`, so the cloud model read the rest of the prompt as framed data; and the frame rule's literal closer was redacted as a path, so every framed cloud dispatch stated a rule naming a marker no frame carries and reported `file_paths` redacted. A secret on the line after its key is still redacted.

<!-- changelog.d/blocked-base-url-fails-closed.security.md -->
- An OpenAI-protocol provider now sends its prompts only to the endpoint its own configuration names, with its own key
  ([GHSA-rjg9-f5r9-7x7p](https://github.com/dennys246/Maxim/security/advisories/GHSA-rjg9-f5r9-7x7p)).
  - A configured `base_url` that the endpoint check blocks (for example a loopback server without `allow_local_endpoints`) now builds no client, whatever the provider is called. Only providers keyed `openai_compatible` or `openai_compat` used to refuse; any other provider of an OpenAI type built a client with no base URL, and the OpenAI SDK fell back to `OPENAI_BASE_URL` or api.openai.com with the provider's configured API key.
  - A provider the router dispatches as `openai_compatible` (by its `type`, its `backend`, or the profile's backend, in any spelling) with no base URL is refused the same way.
  - An explicit provider entry no longer inherits the active profile's top-level `base_url`, `api_key_env` or `api_key`. An entry with none of its own used to take the profile's, so, for example, a separate `openai` entry beside a DeepSeek profile sent its prompts to DeepSeek. The Anthropic backend follows the same rule for its key, so a Claude fallback behind a DeepSeek primary no longer sends the DeepSeek key to Anthropic. The profile's own provider keeps its endpoint and key. A separate llm.json provider entry that relied on inheriting the profile's key (including a cloud placement's resolved `api_key_ref`) now needs its own `api_key_env` or `api_key`; without one it is refused with a missing-key warning.
  - `--cloud-fallback` and cloud-profile placement fallbacks now carry their profile's `base_url` (Gemini, Groq, DeepSeek, Mistral, Together, Fireworks and the other OpenAI-compatible cloud profiles), where they used to reach api.openai.com with that provider's key.
  - With no base URL configured, a provider of type `openai` still uses the SDK's default, which honours `OPENAI_BASE_URL` from the environment.

<!-- changelog.d/lane-key-redaction.security.md -->
- **A lane API key is no longer written to the log or printed** ([GHSA-rm3x-grr2-hfff](https://github.com/dennys246/Maxim/security/advisories/GHSA-rm3x-grr2-hfff)): `resolve_setting`'s "config
  override" warning printed a secret setting's value whenever its env layer held the key and config.json held a
  reference. pymaxim creates that shape itself on every host that uses a key reference:
  - the router build reads the key file (or keyring entry) named by `lanes.<tier>.remote_api_key_ref` into
    `MAXIM_LANE_<TIER>_REMOTE_API_KEY`;
  - `peer.yml`'s key is exported there too.

  Every later resolve, including each `GET /api/diagnose` the Console makes, logged the key. On a device that log is
  the system journal. Inline key material in a secret field now prints as `<redacted>` everywhere through one rule
  (`config_loader.printable_setting`): both of `resolve_setting`'s log lines, doctor's rows, `maxim config get` and
  `config list` (`--json` too).
  - The errors for a key written inline in config.json, or pasted after `keyring:`, no longer quote it (doctor shows
    them in the rows `/api/diagnose` returns).
  - A value counts as a keyring reference only in the `keyring:<service>:<account>` form.
  - `maxim peer connect` and `peer key set` show only the key's last 4 characters (a key shorter than 12, none). They
    used to show its first and last 6, and the whole key if it had 13 characters or fewer.
  - `maxim serve` prints the console token in its startup banner only to a terminal. A redirected stdout (a log, the
    Reachy app runner's journal) gets where to read it: `maxim serve --show-token`, or
    `~/.config/maxim/console_token`. `--show-token` and `device_console_handoff` still return it.

  **Rotate the leader key** if any host ran pymaxim 1.3.4 or earlier with `lanes.<tier>.remote_url` and
  `remote_api_key_ref` set (the recommended setup), with `peer.yml`, or with a key written inline in config.json:
  its logs, and doctor output it served, may hold the key. Rotate it on the
  leader (`maxim tunnel key rotate`, then restart the leader), then run `maxim peer key set <new key>` on each peer. Rotate the console token (`maxim serve --rotate-token`)
  where `maxim serve` ran with stdout redirected to a log.

<!-- changelog.d/observation-words-redaction.security.md -->
- Strict cloud redaction now covers the current percept's words ([GHSA-vqv5-8452-qvm5](https://github.com/dennys246/Maxim/security/advisories/GHSA-vqv5-8452-qvm5)). The latest heard speech (up to 200 characters, a bystander's when no wake word was said) and the typed input were shown in `=== Current Observation ===`, which no redaction rule matched, so under `strict` and `standard` they reached a cloud provider while the same classes were redacted from Recent Speech and the exec prompt's RECENT CLI INPUTS. They now render as their own private sections (`=== What you heard just now ===`, `=== The input you just received ===`); the observation keeps what is seen. An input the loop answers still reaches the model as its request, and a deliberation's cycles 2+ now show cycle 1's input as their request (they submit no triggering input, and used to see their task only through the observation).
- The `predict_outcome` tool's result (the agent's learned predictions of what an action leads to) is now classified private, like the other memory tools' results, so `strict` and `standard` redact it from the follow-up prompt instead of sending it to a cloud provider. So is the simulation orchestrator's `inspect_aut` tool, which answers the same queries about the agent under test (its memories, causal links, concepts and predicted outcomes) and was classified internal, so `strict` sent those answers to a cloud narrator; under `strict` and `standard` a cloud narrator now sees none of that tool's answers (its energy, pain and statistics queries included), and its results are no longer written to logs, only their size. The other prompt sections built from the same learned experience (Active Concepts, Semantic Knowledge, Causal Predictions, Learned Associations, Available Motor Programs, and the Acting Coach's Learned Experience and Predicted Outcomes notes) are classified private too. The loop does not fill them today; they stay redacted if a caller fills them.

### Added

<!-- changelog.d/1315-item10a-offline-router.added.md -->
- **`llm.offline`: an offline mode enforced in the process** (#1315 item 10a, config format 1.5): with
  `llm.offline: true`, every `maxim` command, the router build and every `maxim.api` verb that builds a run engage
  the offline latch before any subprocess or socket, and the router runs in-process lanes only (`llama_cpp`,
  `transformers`). A cloud, peer or loopback-server lane refuses by name with `OfflineRefusal` at router build, at
  backend construction, at every call and at warmup; auto-spawn of a local server is skipped and the lane loads its
  model in-process. Set it with `maxim config set llm.offline true` (there is no env alias). A `config.json` that
  cannot be parsed now refuses startup, because whether it means offline cannot be known. `maxim doctor` shows each
  check that offline refuses as a "refused (offline)" row. `maxim config downgrade` warns that a build without the
  key runs online. Offline, a claimed leader's tunnel spawn and a dual-LLM run's AUT router build refuse rather than
  fall back (a "tunnel did not start" warning, or the AUT silently running on the shared model).

<!-- changelog.d/1315-item10b-offline-call-sites.added.md -->
- **Offline call sites refuse first** (#1315 item 10b): under `llm.offline`, each library path that would fetch or
  spawn refuses early with a typed `OfflineRefusal` instead of failing deep in a library: docker (an explicit
  `--sandbox docker` refuses; `--sandbox auto` runs in a tmpdir sandbox), ddgs web search (a native client the latch
  cannot see), ultralytics weight downloads and `YOLO(name)` (only an existing weight file loads; a missing pose
  weight only turns pose off), twilio SMS and calls (before anything is recorded as sent), model and TTS-voice
  downloads (before any consent prompt), RTM vision weights, and a faster-whisper model that is not cached. Hugging
  Face loads (sentence-transformers, faster-whisper) pass `local_files_only` where the library takes it, and
  transformers loads local-only and never runs remote code offline.
- **A missing model offline** (owner decisions V25, V28, V31): a profile you chose (`--llm`, `llm.profile`, or a
  tier's `model_profile` in llm.json) is refused by name and never swapped; an auto-detected tier falls back to a
  model already on disk, and the run records that as degraded (a lane left with no model is recorded as having
  none). On an agentic run without a GPU (`--mode agentic`, or the robot runtime), Maxim's default model
  (`smollm-1.7b-instruct`) is set for the session like a profile you chose, so offline a missing one is refused
  by name rather than replaced (#1737 tracks a fallback for it).
- **An offline run says what it could not do** (owner decision V27): the sim's `report.json` provenance gains an
  `offline` block (the refusals, the exact count, and each degraded fallback), and `lane_decisions.jsonl` records
  `offline` and `offline_degraded`. A missing encoder or semantic model still falls back to hashing, now said once.
- **Refusals stay refusals**: a robot run or an NPC line stopped by an offline refusal reports it as a refusal (exit
  2), not a crash. A benchmark records a refused model (offline, or a leader refusal) as refused, not failed: it is
  not scored or ranked, the other models still run, and the run exits 2 (owner decision V26); a refused
  `--write-paper` writer exits 2 too, whether the refusal comes at its router build or at a section call.
  `maxim doctor` keeps a check's own rows and adds a "refused (offline)" row; each robot says so by name.
  `--auto-curate` and `--foundry` with a model offline cannot run refuse (exit 2) instead of falling back to
  templates, and a leader boot refused offline says so instead of reporting a port conflict. A model named by
  `maxim.run(model=)`, `--aut-model` or research's `language_model` counts as chosen: offline it is refused by name,
  never swapped.
- **A refused ExecAgent stops proposing**: an ExecAgent whose router is refused (offline, a leader refusal) says why
  once and stops, instead of logging a language-model error every turn.

<!-- changelog.d/1783-advisor-conformance.added.md -->
- **`maxim.advisor` checked against AvServ plan 50 §18** (#1783): `docs/user/advisor.md` §Conformance checks the
  observer point by point and names the test behind each one. It states the offline latch's Python-level boundary,
  and lists where the code says more than §18: the `tool` refusal layer, `AdvisorReportWriteFailed`, log records
  left by a non-`ok` turn, `prompt.tokens = 0` on `prompt_build_error`, and three extra report fields. A new guard,
  `test_observer_installs_no_signal_handler`, fails if the observer ever installs a signal handler.

<!-- changelog.d/1806-pr1b-identity-check.added.md -->
- **A robots.yaml entry that pins `hardware_id:` connects only to the robot it pins** (#1806 PR 1b).
  - Before connecting, the daemon's `/api/daemon/status` must report that `hardware_id` and the hardware backend
    (`simulation_enabled` and `mockup_sim_enabled` both `false`). Right after the SDK connects, its own session must
    report the same; REST and the session reaching different daemons is a `DeviceIdentityDivergence`, and that
    daemon's camera is never re-acquired or released by the cleanup.
  - A refused pinned connect raises a typed `DeviceConnectRefused` (`DeviceUnreachable`, `DeviceConfigRefused`,
    `DeviceIdentityMismatch`, `DeviceIdentityUnreported`, `DeviceIdentityDivergence`, `DeviceIdentityUnverified`)
    and the robot run exits 2 with a fix hint. It never falls back to headless mode.
  - The SDK dials the address the probe verified, never a name it would resolve again. The camera rules and the
    proxy rules are in the #1806 PR 1b-ii entry.
  - A `localhost_only` entry counts as Maxim running on the robot only when the robot's own local hardware id
    equals the pin; otherwise it is treated as an SSH tunnel.
  - The registry connects a pinned entry only through a controller that verified the pin (`verified_identity()`),
    and never reuses an already-connected controller that did not. `maxim doctor` reports a pinned entry the run
    would refuse (another robot, a simulator, a proxy the SDK would use) as a failure.
  - A mid-run reconnect that finds a different robot, or is refused by a local setting, latches the stop, is never
    retried, and ends the run (exit 2). Only an unreachable robot is retried.
- **A `tunnel: true` entry dials its tunnel in `network` mode** (#1806 PR 1b), no longer `localhost_only`, whose
  `default`/`auto` media read this machine's camera and microphone as the robot's. An UNPINNED tunnel run uses
  `no_media` (no camera, no robot microphone; speech plays on this machine's speakers) and warns: the SSH tunnel
  carries only the control port. A pinned tunnel keeps its media when the robot's `wlan_ip` verifies (PR 1b-ii). A
  `ReachyMiniController` built directly is held to the networked-camera rule too. A tunnel is refused when
  `localhost:8000` is already in use before it starts, or when its ssh process has exited, so another listener is
  never taken for the robot.

<!-- changelog.d/loop-stack-run-loop-stack.added.md -->
- **`bootstrap.run_loop_stack`, the one sanctioned way to start the agent loop** (docs/plans/loop_stack_builder.md):
  every stack component (the six positionals, the autonomy controller, the LLM worker, the hippocampus, hub and pain
  bus, the enrichment pipeline and thought gate, the Default Network, imagination, evaluators, the substrate trio,
  the sim's percept source, sink and response policy, the state home and the consolidation flavour) is a required
  keyword, so a caller that forgets one gets a `TypeError` instead of a silently less capable loop. It checks the
  agent's memory hub against the one handed to the loop, and makes the caller state the worker's acting coach and
  embodiment. The console's talk loop is the first caller; the arguments its loop receives are unchanged.
  - `MaximAgent.memory_hub`, a read-only property: the hub `wire_memory_hub` connected, or `None`.
  - A new CI lint, `scripts/lint_loop_stack.py`, fails any other `run_agentic_loop` entry point outside its ledger,
    which holds 2 permanent entries (the orchestrator's narrator loop and the `runtime/__init__` re-export; the 7
    sites it began with have all migrated), and any call of `run_loop_stack` through an alias, a `partial` or a
    splat, or with a stack component taken from a wrapper's defaulted parameter.

<!-- changelog.d/world-clock-agent-time.added.md -->
- **`maxim.time.agent_time`: the machinery clock and the perceived-time port** (world clock A-pre PR 1a). An agent's
  machinery seconds (`MachineryClock`) and the calendar it may perceive (`PerceivedTime`) become two collaborators an
  embedder can supply. The host defaults (`HOST_MACHINERY_CLOCK`, `HOST_PERCEIVED_TIME`) read today's wall clock and
  local calendar at call time; `NO_CALENDAR` declares that there is no calendar, so a render renders nothing. Nothing
  reads them yet: later A-pre PRs thread them through the prompt, the context pool, the SCN-derived renders and the
  Hippocampus window, each keeping the host default. This is capability until OD-A10's embedded entry point passes a
  non-default.

<!-- changelog.d/1806-pr1c-selection.added.md -->
- **`maxim --device <name>` connects exactly one robots.yaml entry, or refuses** (#1806 PR 1c, experimental). The
  name must match an entry exactly (no fallback to the primary). `$MAXIM_DEVICE` does the same when no robot flag is
  typed; typed flags always beat it, and the startup log says which source chose the robot.
  - `--device` together with `--robot`/`--robot-name` is refused, whatever the values.
  - An entry without `hardware_id:` needs `--unpinned` with `--device`/`$MAXIM_DEVICE`, in any robots.yaml. An
    unpinned entry with no `host:`, `hostname:` or `config.robot_name` is refused even then: it would be dialled at a
    guessed `<name>.local` that could be a different robot.
  - A mode switch that re-launches Maxim keeps `--device` and a typed `--unpinned`; a robot named only by
    `$MAXIM_DEVICE` is re-resolved by the new process from the same environment.
  - Each refusal exits 2 (`DeviceSelectionRefused`) with a fix hint, before anything is dialled.
- **A pinned reconnect that comes back without its camera or microphone ends the run** (#1806 PR 1c, owner decision
  D19): when the reconnect connects but the robot's media comes back without a stream the run had, the run stops its
  motion and exits 2 (`DeviceMediaUnavailable`) rather than continue blind or deaf. The message names the stream that
  was lost, so a microphone-only run is no longer told it lost "the camera".

### Changed

<!-- changelog.d/1227-request-identity-records.changed.md -->
- **Identity fields in logs and run files changed meaning** (#1227):
  - `cloud_audit.jsonl`: `agent` is now the bound agent id (it was the request's code-path label). New `role` and
    `component` keys, and every line carries `"_format_version": "1.0"`; a line without one predates this change.
  - the `actions.jsonl` format 1.3: an action no boundary bound reads `agent_id: "unattributed"` where it read `null`. The
    console's credit check (1.2+) is unaffected.
  - The `peer_backend_call`, `peer_backend_failed`, `peer_stream_start` and `dispatch_exhausted*` events gain
    `role` and `component`, and their `agent_id` is always a string. On peer-backend calls the `X-Maxim-Agent-Id`
    header is now always sent, carrying `unattributed` where it was omitted; other internal HTTP calls are
    unchanged.
  - A request whose dict names no `request_id` now carries the BOUND scope's request id rather than a fresh one
    (the roundup, ExecAgent's contemplation and NPC turns), and the cloud audit's `request_id` is an id where it
    was `""`. All consumers are log-only; correlation by request id across those calls becomes many-to-one.
  - The console's run-history API returns `agent_id: "unattributed"` for an unbound action in a new run (it was
    `null`/blank).
  - `report.json`'s `provenance` gains `aut_agent_id`, the adopted agent-under-test id, which a baseline-floor
    attribution claim will read.
  - Simulation JSONL lines from worker and router helper threads now carry the bound agent id where they carried
    none, so per-agent counts of `sim_exec` lines rise (a correction).

<!-- changelog.d/1323-loop-slice6-intake.changed.md -->
- **The agent loop's LLM proposal intake moved into `runtime/loop_intake.py`** (#1323): section 2 of
  `run_agentic_loop`'s body moved verbatim (`take_llm_proposal`, `take_queued_next_action`, with
  `_drop_stale_proposal` and `_proposal_without_action_reason`). Behaviour is unchanged and pinned by a new
  characterization through the public loop. The body shrinks from 2,140 to 1,934 lines (loop phase 2, slice 6,
  landed early in 1.3.5).

<!-- changelog.d/1323-loop-slice7a-submit-gate.changed.md -->
- **The first half of the agent loop's LLM submit moved into `runtime/loop_submit.py`** (#1323): section 6 of
  `run_agentic_loop`'s body (the tick's context, its Wire-A and grayscale annotations, and the gate that decides
  whether anything is worth a submission) moved verbatim into `prepare_submission`, with `_take_deferred_inputs` and
  `_followup_synthetic_input`. Behaviour is unchanged and pinned by a new characterization through the public loop.
  The body shrinks from 1,773 to 1,453 lines, after other changes landed (loop phase 2, slice 7a, landed early in
  1.3.5).

<!-- changelog.d/1323-loop-slice7b-submit-request.changed.md -->
- **The rest of the agent loop's LLM submit moved into `runtime/loop_request.py`** (#1323): the request assembly of
  section 6 (the mode's `ModeInfo`, the input filter, the tool roster with the SEM union, Wire 3's filter and the
  permits filter, the tool descriptions with Wire 3's felt phrases and Wire 1's variance, the prefetch, the submit and
  its logs) and the PFC deliberation after it moved verbatim into `submit_tick`, which now holds the whole submit
  `try` (its first statement is slice 7a's gate). The tool filter that section 4 also calls, `_advertisable_tools`,
  moved to `runtime/loop_state.py`. Behaviour is unchanged and pinned by a new characterization through the public
  loop. The body shrinks from 1,453 to 1,078 lines (loop phase 2, slice 7b, landed early in 1.3.5).

<!-- changelog.d/1323-loop-slice8-execute.changed.md -->
- **The agent loop's pending-action execution moved into `runtime/loop_execute.py`** (#1323): section 4 moved verbatim
  into `execute_pending_tick`. That covers the #1451 set-aside of a run-ending answer, the live-situation stamp, the
  consecutive same-tool cap (now `_same_tool_cap`), the parallel batch, the plan gate, and the autonomy dispatch (run,
  queue for approval, park a confirmation, or book a hard rejection). Its two log helpers moved with it. Behaviour is
  unchanged and pinned by a new characterization through the public loop. The body shrinks from 1,072 to 936 lines
  (1,078 to 942 before #1743 landed; 902 after #1845), under the 1.4.0 gate's 1,000 (loop phase 2, slice 8, landed
  early in 1.3.5).

<!-- changelog.d/1352-loop-intake-bio-free.changed.md -->
- **The loop's LLM proposal intake loads no bio module** (#1352): `safe_agent_name` and `tool_to_run` moved verbatim
  from `runtime/tool_dispatch.py` to the bio-free `runtime/loop_state.py`, so `loop_controller` no longer imports
  `tool_dispatch` and `runtime/loop_intake.py` (with the `_llm_unavailable` fallback) stays bio-free: B2's
  prerequisite 1. Behaviour is unchanged; `maxim.runtime.tool_dispatch.safe_agent_name` is removed (import it from
  `maxim.runtime.loop_state`).
- **The prompt-text helpers leave the memory package** (#1352, with #1519's helpers): `bounded_words`,
  `RECALLED_WORDS_MAX_CHARS`, `OPERATOR_SOURCES`, `Provenance`, `provenance_of`, `frame_external`, `whole_frames`,
  `shown_text` and `stored_percept_text` moved verbatim from `maxim.memory.text` to the new `maxim.utils.prompt_text`,
  which imports no bio package, so `agents/prompt_builder.py` no longer loads the memory package (and the loop's
  intake stays bio-free). Behaviour is unchanged; import them from `maxim.utils.prompt_text`. Of these, `bounded_words`
  and `RECALLED_WORDS_MAX_CHARS` were exported by 1.3.4's `maxim.memory.text` and are removed there. ExamineTool's
  recalled sentence now frames through the same `frame_external` helper (the same output).

<!-- changelog.d/1601-llm-json-tiers-apply.changed.md -->
- **llm.json `tiers` now apply, and a routing config that cannot be applied as written refuses the run** (#1601).
  Both `tiers` and `functions` were read from an attribute the config object never had, so neither ever changed
  routing. If your `llm.json` carries either section, check it with `maxim doctor`:
  - A `tiers` entry now sets that lane's `model_profile`, `n_gpu_layers` or `kv_quant_mode` (`f16`, `q8_0`, `q4_0`).
    A lane whose model it swaps gets a context window sized for the new model.
  - A `tiers` `model_profile` that differs from the session's model (`--llm`, `MAXIM_LLM_PROFILE`, config.json
    `llm.profile` or the persisted `--llm` choice) refuses: every lane serves the session model, so the override
    would be reported but never run. Remove one of the two, or make them the same. The same holds for a dual-LLM
    run's `--aut-model` and for each model a benchmark runs (a benchmarked model it refuses is recorded as refused,
    not failed).
  - `device` and `max_workers` refuse: no lane reads them yet, so they would change only what the banner says.
  - Any `functions` entry refuses: nothing asks the function router for a route yet (#1833).
  - An `llm.json` that does not parse, or a malformed entry (an unknown tier name or field, a value of the wrong type),
    refuses with `LLMRoutingConfigInvalid` naming it. Before, a broken file was read as empty and a bad entry skipped.
  The refusal comes at run start, before any download or server spawn, and exits 2: no run mode (server, robot,
  research, the menu's campaigns, a dual-LLM run) turns it into a run without the LLM or a different error;
  `maxim doctor` runs and shows it as "llm.json routing". Offline, a lane's own
  `model_profile` in `tiers` counts as pinned (V28).

<!-- changelog.d/1768-rich-cap.changed.md -->
- **pymaxim allows rich 14 and 15** (#1768): the core dependency is `rich>=13.0.0,<16.0`, up from `<14.0`, so an
  embedder can use tools that need a newer rich (Overdrive's import-linter 2.7+ needs 14.2). Maxim's interactive and
  display tests pass on 13.9.4, 14.3.4 and 15.0.0.

<!-- changelog.d/1806-pr1a-pin-schema.changed.md -->
- **`robots.yaml` is strict and typed** (#1806 PR 1a).
  - The top level holds only `robots` and `_format_version`.
  - A duplicate key anywhere is refused; YAML used to keep the last one silently. A `<<:` merge override is still
    allowed.
  - A robot id must be a name: `yes:` used to become the id `'True'`.
  - An entry's keys are exactly `type`, `primary`, `config`, `kind`, `hardware_id`, `hostname` and `launch`. Any
    other key, or `hardware_id`/`hostname` under `config:`, is now a `RobotsConfigError`; it used to be dropped
    silently.
  - `type:` must be a string (it was coerced). `primary:` must be an unquoted `true`/`false`: a quoted `"false"` used
    to count as true. Marking more than one entry primary is refused; the first one used to win.
  - A root `_format_version` makes `hardware_id:` required on every entry. A malformed or newer `_format_version`
    is refused.
- **A networked Reachy entry can no longer ask for this machine's camera** (#1806 PR 1a, owner rule).
  - A `media_backend` of `local`, or any alias the SDK resolves to it (`gstreamer`, `gstreamer_no_video`,
    `sounddevice_no_video`, `sounddevice_opencv`), is refused unless the entry is `connection_mode: localhost_only`
    without `tunnel: true`. That covers an absent mode (network), `auto`, and the run's own `media_backend` default.
    Before, such an entry streamed the Maxim host's camera and audio as the robot's.
  - Unknown, mistyped or null `connection_mode`/`media_backend` values and a non-bool `tunnel:` are refused rather
    than left to the SDK, which auto-detects on an unknown backend. Values are matched case-insensitively, as the
    SDK does.
  - A manual SSH tunnel written as `localhost_only` is still accepted for an unpinned entry, which cannot be told
    apart from Maxim running on the robot; #1806 PR 1b closes it for a pinned entry.
- **A `hardware_id:` pin is parsed** (#1806 PR 1a) into a typed pin; `hardware_id: unpinned`, or no line, is an
  unpinned entry, as before. #1806 PR 1b verifies it on connect (its own entry below). Nothing writes `hardware_id:`
  yet. With no pinned entry, a run whose robot id matches no entry (with no primary) still connects with defaults,
  unpinned, as before; once an entry is pinned, #1806 PR 1c (below) refuses it.
- **These checks also hold for a `RobotConfig`/`RobotsConfig` built directly** (the `maxim.hardware` exports), not
  only for a loaded file.

<!-- changelog.d/1806-pr1b2-relaxations.changed.md -->
- **A pinned robot keeps its camera when it can be shown to be the robot** (#1806 PR 1b-ii).
  - When the robot's `wlan_ip` differs from the address Maxim dialled (a wired link, Tailscale, a second interface)
    or the entry is a tunnel, Maxim checks the daemon at that `wlan_ip`: the same pinned `hardware_id` on the
    hardware backend keeps the camera. A `wlan_ip` that is a name, or that fails the check, runs that connect with
    `no_media`, as does a missing `wlan_ip`.
  - `NO_PROXY` is honoured for a pinned connect: it is refused only when the Reachy SDK's own WebSocket or
    `requests` client would route the robot connection through a proxy, and the refusal names the address to
    exempt. The camera still needs no proxy configured at all.
  - A media release left over from an earlier connect of the same controller is undone over REST
    (`POST /api/media/acquire`) before a connect that wants the camera; if that fails, the connect uses `no_media`.
  - Whenever a pinned connect falls back to `no_media`, it warns that this releases the robot's camera and
    microphone for every client of the robot until `POST /api/media/acquire`. `maxim doctor` warns ahead of time
    when a configured proxy will make a pinned robot's run use `no_media`.
- **A reconnect that would lose the camera ends the run** (#1806 PR 1b-ii, owner decisions D16, D16′): a pinned
  run whose camera is shown not to come from the robot any more (another robot or a simulator at its `wlan_ip`, no
  `wlan_ip`, a proxy configured, a re-acquire the robot refused) stops its motion and exits 2
  (`DeviceMediaUnavailable`) rather than continue blind; nothing is released on the robot by that refused
  reconnect. A network failure at `wlan_ip` during a reconnect is retried like any other dropped connection.

<!-- changelog.d/api-run-enrichment-1844.changed.md -->
- **`maxim.run(learning=True)` now recalls memories into its prompt** (#1844): the loop is handed the bio stack's
  enrichment pipeline and thought gate, as talk and the CLI already are. `learning=False` is unchanged.

<!-- changelog.d/bio-stack-pfc-build-raises.changed.md -->
- **A failed ThoughtGate or enrichment-pipeline build now stops the bio stack** (#1844 review): it used to log a
  WARNING and leave both unset, so a learning agent ran on without recalling memories into its prompt.

<!-- changelog.d/loop-stack-api-cli.changed.md -->
- **`maxim.run()` and the CLI agent now start the loop through `bootstrap.run_loop_stack`** (#1840): both state
  every stack component, and the loop receives exactly what it did before. The CLI's loop call and its `--sim`
  verdict moved out of `cli.py::_main_impl` into `_run_cli_agentic_loop`. `maxim.run()` passed no enrichment
  pipeline or thought gate and no acting coach for a robot run at this step; #1844 and #1841 (below) settle both.

<!-- changelog.d/loop-stack-embodied.changed.md -->
- **The embodied (Reachy) runtime now starts the loop through `bootstrap.run_loop_stack`** (#1840): it states every
  stack component, and the loop receives the same values as before
  (the defaults are now stated at the call). The loop call moved out of
  `AgenticRuntimeMixin._start_agentic_runtime` into `_run_embodied_agentic_loop`, and the robots.yaml `aut_mode`
  resolution into `_robot_aut_mode`. The robot's bio stack still hands the loop no pain bus, enrichment pipeline or
  thought gate (#1851); that is now stated at the call, pending an owner decision.

<!-- changelog.d/loop-stack-minecraft.changed.md -->
- The Minecraft harness (`run_minecraft_aut`) now starts its agent loop through `bootstrap.run_loop_stack`, in one
  explicit call (`minecraft_harness._run_minecraft_loop`) that states every stack component. The loop receives the
  same values as before; the components it was never given are now written down as `None`, and the gap is #1858
  (#1840).

<!-- changelog.d/loop-stack-orch-aut.changed.md -->
- The simulation's agent under test now starts its loop through `bootstrap.run_loop_stack`, with every stack
  component stated and the same component set as before (#1840). Its thread body moved out of
  `start_simulation_mode` into `orchestrator._run_sim_aut`, which shortens that function by 78 lines.

<!-- changelog.d/loop-stack-subsim.changed.md -->
- **The sub-simulation AUT starts its loop through `bootstrap.run_loop_stack`** (#1840, build_loop_stack PR 6): every
  stack component is stated at the call (it has no bio stack, so each is `None`), with no behaviour change.

<!-- changelog.d/talk-embodied-1841.changed.md -->
- **Talk with a body and `maxim.run(robot=...)` stay conversational, by design** (#1841): `MaximHandle(body=...)`
  wires the body into the executor (pain bridge, campaigns) but never gives talk the embodied prompt, which forbids
  the generic `respond` that talk replies with; `maxim.run(robot=...)` matches `maxim --robot`. The `body=`
  docstring now says so.

<!-- changelog.d/1806-pr1c-legacy.changed.md -->
- **A robots.yaml that pins any robot now refuses to run an unpinned one by accident** (#1806 PR 1c). Once an entry
  has `hardware_id:`, a run selected the old way (`--robot`/`--robot-name`, `$MAXIM_ROBOT_NAME`, or no name) that does
  not land on a pinned entry is refused (exit 2): no matching entry, an unpinned entry, or a name that matches nothing
  (which used to dial `<name>.local`). Add `--unpinned` to run it anyway. A robots.yaml with no pinned entry behaves
  exactly as before.
- **A pinned entry is looked for only at its `host:` or `hostname:`** (#1806 PR 1c): a pinned entry with neither is
  refused rather than dialled at its daemon name's `.local`, and `maxim doctor` reports it as a failure. The
  entry-level `hostname:` (the name re-resolved when there is no `host:`) is the address for pinned and unpinned
  entries alike.
- **`maxim doctor` no longer probes a guessed address** (#1806 PR 1c): an unpinned Reachy entry with no `host:`,
  `hostname:` or `config.robot_name` reports `warn: no address`. A legacy run may still connect it through
  `$MAXIM_ROBOT_NAME` or `reachy_mini.local`, so doctor under-reports in that case, never over-reports.
- **The robot runtime registers a robot under its robots.yaml entry name**, not the daemon name it was found by
  (#1806 PR 1c), so the two can differ. An explicit `Maxim(robot_id=...)` still wins. In one process, a
  `maxim.connect("reachy_mini")` therefore no longer reuses the runtime's controller for an entry named otherwise;
  it opens a second one.
- **A failed connect of a robot chosen by `--device`/`$MAXIM_DEVICE`, or of any robot once robots.yaml pins one, ends
  the run** (exit 2) instead of running headless (#1806 D13′). Only a legacy launch with no pinned entry keeps the
  headless fallback.
- **`maxim.connect()` and `maxim.run(robot=...)` say in the log that they are unpinned** (#1806 PR 1c): they read
  neither robots.yaml nor its pins, as documented; use `maxim --device <name>` for a pinned robot.

### Removed

<!-- changelog.d/delete-interactive-sim-repl.removed.md -->
- `maxim.simulation.interactive` (the old interactive simulation REPL, `run_interactive_sim`) is deleted. Nothing
  has called it since `maxim --sim interactive` began opening the generative sim in interactive mode (2026-04-19), so
  no command or user path changes. `simulation_generator.warm_generator`, whose only caller it was, goes with it; one
  fewer site starts the agent loop outside `bootstrap.run_loop_stack` (#1840).

### Fixed

<!-- changelog.d/1185-plan-approval-executes-once.fixed.md -->
- **A "yes" at the plan-approval prompt now runs the plan, exactly once** (#1185): the approved plan was handed back
  to the loop still marked as needing approval, so it was parked and the prompt shown again, and in production
  an approval never executed anything.
  - It now runs once on the same step as an approved PLANNING proposal. A repeated "yes" approves nothing, and
    "no" or an ambiguous reply never runs it.
  - The prompt shows the tool and parameters that will run, with the model's description labelled as such.
  - While a plan waits for its answer, any new plan is refused (`awaiting_human`), so the answer always applies
    to the plan that was shown.
  - One rule for every approval (a plan approved at the prompt, an entry drained from the PLANNING queue, and a
    "yes" at a SUPERVISED confirmation): a person's approval satisfies everything it is asked for (outside the
    allow-list, a write outside the workspace, a sandbox execute), as a confirmation "yes" always did. The pause,
    forbidden tools and the confidence floor still refuse it. A confirmation "yes" is now checked too, so a pause
    or a forbid that lands while it waits is honoured. Each refusal is typed, shown to the person, and booked with
    no aversion learned; none is worded "requires approval".
  - **Headless PLANNING runs now act, within the allow-list.** A headless (`--interactive false`) PLANNING run used
    to execute nothing, because its auto-approve was dead code. It now executes allow-listed tools and refuses
    anything that needs a person ("... needs a person's approval; this run answered its own prompt, and no person
    did"). The loop's own "yes" is a machine approval: a plan is decided at once instead of being parked for nobody
    (each later plan used to be refused while the first waited). At SUPERVISED, the non-interactive auto-yes to a
    confirmation is refused the same way instead of running the action. OFF mode (`interactive="off"`) means
    machine approval: an embedder that wants to approve plans itself runs with `interactive` on (a `maxim.api`
    queue-approval surface is #1734).
  - Two confidence changes (owner-confirmed 2026-11-21):
    - At SUPERVISED the confidence floor is now checked before the allow-list, so a low-confidence action outside
      the allow-list is a hard rejection, not a confirmation prompt. Hard rejections book NAc, exactly as a
      low-confidence allow-listed action already did.
    - The default supervision policy's confidence floor is 0.7 (was 0.8), the router's default proposal
      confidence, so the default policy no longer refuses the default proposal. This loosens the default for
      `maxim.api` and the Console, which use the default policy.
  - **A simulation's response policy now answers its gating prompts** (owner decision 2026-11-21). The loop was
    handed the bridge's percept source, never the bridge, so the policy had never answered a confirmation or a
    plan prompt; the adapter's own default "yes" did. Every sim now passes the bridge's policy explicitly
    (`SimulationAdapter(response_policy=...)`, a required argument; `run_agentic_loop(response_policy=...)`). Its
    "yes" takes the same approved path as a person's and counts as human-involved. The sims with no policy (the
    narrator loop, the CLI `--sim` scenario, interactive scenario turns and the minecraft harness) pass `None`,
    explicitly: their adapter answers no confirmation or plan prompt. In OFF mode the loop then answers itself (what
    needs a person is refused); with `interactive` on, a person is asked.
- **A change request at a confirmation or plan prompt is no longer stranded** (#1185): the answer was stored with
  the original action, but nothing woke the loop or sent it, so it waited for the next unrelated input, and in
  substrate-primary mode nothing ever read it. With a model, it is now sent on the next turn, once, with the
  original action, and no longer also as the person's turn. In substrate-primary mode the person is told the
  mode can't apply a change to the proposed action, and it is cleared.

<!-- changelog.d/1227-request-identity.fixed.md -->
- **An LLM call's identity is now bound at the boundary, and a request can no longer overwrite it** (#1227).
  Before, every planning call of the agent under test reported `agent_id="llm_worker"`, even inside a correctly
  bound scope: the worker pool dropped the context, and the worker then re-bound it from the request dict. A dict
  with no agent key blanked a bound scope, and threads with no scope (the DM, a sub-simulation, the console, the
  robot) carried no agent at all.
  - `agent_id` comes only from a run or thread boundary: `bootstrap.run_loop_stack`'s new required `identity=`,
    the orchestrator's scopes and the NPC pool. A call with no boundary is named `unattributed`, never blank.
  - Each LLM-calling component takes a required `role=` (a closed `CallRole`: `aut`, `narrator`, `npc`,
    `agent`). It binds that role around exactly one router call; a second call under the same binding counts as
    `unattributed`.
  - Every router counts its calls per (role, agent_id), the record a baseline-floor attribution claim (B0b)
    will read.
  - A request dict's `"agent"` / `"agent_id"` keys now name only the code path (`component`).
  - The robot's agentic runtime no longer raises `UnboundLocalError` when building its router fails: the router
    starts as `None`.
  - A new lint, `scripts/lint_request_identity.py`, refuses any identity write outside its allowlist, and any
    role binding that wraps more than one router call.

<!-- changelog.d/1228-aut-llm-slots.fixed.md -->
- **A two-model run (`--aut-model`) runs the AUT's own cognition on the AUT's model** (#1228): the AUT's FearAgent
  safety review and its imagination designer ran on the narrator's router, so "the AUT ran on model X" was partly
  false. Both now hold the AUT's router, as do a spawned sub-simulation's agent (its ExecAgent, FearAgent and LLM
  worker) and the AUT's ExecAgent slot (a dormant path in the sim, which never built a router there). The scene
  manifest and the campaign runners generate the world and stay on the narrator's model.
- **`--aut-model` whose router cannot be built refuses the run** (#1228): a build that returns no router or raises
  now raises `maxim.models.language.types.AutRouterUnavailable` (the CLI exits 2) instead of falling back to the
  shared router, so a two-model run never silently becomes a one-model run. The AUT's router is built even when the
  run has no narrator LLM (that build used to be skipped, leaving the AUT with no LLM). The CLI prints a backend
  error's fix hint once (it printed it twice), and `str()` of the refusal carries the build's cause.
- **The robot runtime's FearAgent states that it reviews by pattern only** (#1228 review): it read an attribute the
  agent never has, so it always ran without an LLM; an LLM review waits on owner decision #1728.
- **The sim report's cost counts the AUT's model** (#1228): `cost_usd`, `total_input_tokens` and
  `total_output_tokens` are the whole run's (the narrator's router plus, in a two-model run, the AUT's; before, a
  two-model run counted the narrator's only), split into the new `narrator_cost_usd` / `narrator_input_tokens` /
  `narrator_output_tokens` and `aut_cost_usd` / `aut_input_tokens` / `aut_output_tokens`. A one-model run's totals
  are unchanged and its `aut_*` fields stay 0. Additive keys: `report.json`'s `_format_version` stays `1.0`.

<!-- changelog.d/1262-pause-gate.fixed.md -->
- **`/pause` in a simulation now pauses it** (#1262): everything that acts on the agent under test waits at the bridge
  until `/resume`: the narrator's `send_message` and its pain, damage, actor and sensor tools, the DM, campaign,
  generative and fixture runners (the cradle mother's tick included), and a sub-simulation's dispatches. The hold
  comes before the turn opens, so the agent's replies to the operator while paused are no longer counted as the held
  probe's response. A run that ends during the pause sends nothing more: the narrator's tool reports the probe as not
  sent, and a campaign stops (a generative one as `yielded`) instead of recording a turn that never happened. Before,
  `/pause` only queued a request that the narrator stop, behind its follow-up chain, so its next probe still reached
  the agent.

<!-- changelog.d/1263-plan-writers-stop.fixed.md -->
- **Runs no longer leave their plan writers running** (#1263): every `MaximAgent` starts a `plan-logger` and a
  `plan-dashboard` thread, and nothing stopped them. Each run in a long-lived process added threads that stayed until
  exit: a simulation (two agents, plus one per sub-simulation), each console talk loop (rebuilt around every
  campaign), each `maxim.run()` call and each Minecraft harness run. `PlanLogger` and `PlanDashboard` gain an
  idempotent `stop()` that unsubscribes from the bus, writes what is still pending and ends the thread, and each of
  those owners calls it through `MaximAgent.stop_plan_threads()` at the run's end, within a stop's deadline when there
  is one. A simulation's end now also ends the narrator's last sub-simulation, which before was torn down only by the
  next spawn or by `finish_simulation`. #1263's `memctx_*` pool part stays open.

<!-- changelog.d/1414-goal-call-closure.fixed.md -->
- **A goal's tool call is no longer proposed on every loop pass** (#1414, second half): the agent-fallback path
  never told the goal agent what happened to its pending call, so a call autonomy refused was refused again on every
  pass, and a call that ran was proposed again. The loop now closes the call directly: one that ran or raised through
  the new `AgenticGoalAgent.close_tool_call` (and `MaximAgent.close_tool_call`), a refused one through
  `refuse_tool_call`, which ends the goal unless the sub-goal is `SKIP` (`ProposedGoal.handle_sub_goal_refusal`).
  - Goals now end, so `GoalCompleted` reaches memory, the statistician and ExecAgent for these goals, and the
    active plan advances (replanning a failed phase). A refused goal ends with the new `GoalCompleted.refused` set (so does one that went on past a
    refused `SKIP` sub-goal, even as a success): ExecAgent's contemplation stats and NAc link skip it, and
    everything else sees the goal's outcome.
  - **RETRY sub-goals retry.** A launch counted twice toward `max_retries`, so a RETRY sub-goal never retried; it
    now gets `max_retries` launches.
  - The statistician records every goal outcome in one `goal:success` series. It kept one series and one
    detector per goal id, which never recur, so they never reached a detector's minimum and only grew, in
    memory and in its saved state. Goals now complete, so that growth would have been live. The shared series
    can reach a detector's minimum, so after enough goals a real `goal:success` pattern can now surface in the
    statistical context, prompt suggestions and ATL promotion candidates.
  - Still no `ToolResult` is published by any dispatcher (#1727).

<!-- changelog.d/1531-atomic-embedding-saves.fixed.md -->
- **Embedding saves are atomic, and an emptied store saves** (#1531): `EmbeddingStore.save` wrote straight to the
  target, so a kill mid-write tore the file; it goes through `atomic_write_bytes` now. An empty store used to skip the
  save, so embeddings removed during a session came back from the old file. It now writes an empty file after removing
  or clearing entries, or after refusing a version 1 file, and otherwise leaves the file alone, so a session that
  embedded nothing no longer has any effect on the machine-wide file another agent saved. In the public
  `ComponentIndex.save`, each file is written atomically too, and `load` rebuilds when the matrix and its sidecar
  disagree.

<!-- changelog.d/1549-1550-autonomy-refusals.fixed.md -->
- **A model that keeps naming a refused tool no longer loops** (#1549). When a dispatch gate refuses a tool (the
  wrong mode, a policy ceiling or pin, an inactive scene, offline), the refusal now shares the hard rejection's
  follow-up cap: the model is told the tool did not run and re-plans at most twice in a row, then the turn ends.
  This holds on every path that runs an action (the autonomous loop, a confirmed action, an approved plan, the
  PLANNING drain) and for a parallel batch whose every action was refused, including a confirmation a
  simulation's response policy answers (#1845). In substrate-primary runs a refused tool no longer queues a
  follow-up, as a hard rejection never did.
  A refused follow-up's tool name is sanitised before it reaches the prompt.
- **A parallel-batch action the autonomy level rejects is booked like a single rejected action** (#1550): it is
  audited, labelled "Rejected by autonomy:", and still books its learning negative, now under the same outcome
  key as a single rejection.

<!-- changelog.d/1593-child-env.fixed.md -->
- Child processes no longer inherit a `PYTHONPATH` that a third-party `.pth` hook rewrote (#1593). On macOS, the
  GStreamer wheels that `reachy_mini` pulls in set `PYTHONPATH` to this venv's site-packages at every interpreter
  start. So a sub-sim, a spawned server, or a leader re-exec'd by `maxim peer restart` could import a stray
  site-packages copy of `maxim` instead of the checkout. A child running another interpreter, such as another
  repo's venv, saw this venv's packages as its own.
  - The spawn sites build their environment with the new `maxim.utils.child_env.child_env()`, which drops the
    `PYTHONPATH` entries inside the running interpreter's own site-packages. That covers the sub-sim harnesses,
    the local LLM server, pip calls, the matplotlib preflight, the tmpdir sandbox, host tools (`host_tool_env`)
    and `box_quiet`. Both re-execs now use `os.execve(..., child_env())`.
  - `maxim doctor` has a new "maxim install" check. It fails when `maxim` is imported from a site-packages copy
    that no installed package claims, which is what a path-style editable install loses to. It also fails when
    `maxim` runs from a checkout while another copy sits in site-packages, or when a child process started like
    Maxim's own imports a different tree. Each failure says how to fix it.
  - A new CI lint (`scripts/lint_child_env.py`) ratchets the spawns not built on `child_env`. The harness
    provenance lint now also refuses a sub-sim environment built from `os.environ` outside `child_env`, so
    `assert_repo_interpreter`'s probe and the real sub-sims are checked to agree.

<!-- changelog.d/1680-write-paper.fixed.md -->
- **`--write-paper` writes a paper again, and says why when it cannot** (#1680): the benchmark's paper step passed
  `nickname=` to `ExperimentLog`, which takes `agent_nickname=`, so it raised `TypeError` on every run. A broad
  `except` turned that into "Paper generation failed (LLM unavailable)". `BenchmarkRunner.write_paper` now returns
  `(path, None)` or `(None, cause)`: the LLM is disabled in llm.json, the model is not usable (the
  `LocalModelUnavailable` cause), or no section came back from the LLM. The CLI prints that cause. Any other failure
  raises, a malformed `llm.json` included (a traceback after the benchmark report is saved). The router is built
  before the experiment log is written, so a run with no usable LLM leaves no file.
- `models/download.py::consented_router` checks `llm_config.enabled` itself and returns `(None, LLM_DISABLED)`, for
  every caller; `ExecAgent`, `build_run_router` and the benchmark no longer check it each. Foundry and
  `--auto-curate` on a disabled config now take their template fallback, instead of building a router that answers
  nothing, and print one WARNING line naming the cause (it used to be two lines for any cause).
- The research Writer no longer saves, announces or hands the reviewer an empty `paper.md` when no section came back.
  A partial draft is saved and its missing sections are logged. With no paper, the research protocol skips the review
  and revisions and reports the verdict `no_paper` with its cause (in `research_result.json`'s `review_issues` and the
  summary), and the CLI exits 1, where an empty draft used to be reviewed and accepted.
- The Writer's and the Reviewer's LLM calls drop to "no text" or "no feedback" only on a `BackendError`; a
  `LeaderRefusal` or any other exception propagates. A verdict confidence that is not a number is logged and read as
  0.5.
- A sim's `record_experiment` / `query_experiments` tools are no longer dropped behind a debug log when building
  them fails: the failure raises.
- `--research` under llm-primary (and `--sim research`) runs the research protocol, whose sim call took none of the
  goal-string sim's options: an explicit `--embodiment`, `--no-embodiment`, `--deep-embodiment`, `--auto-curate`,
  `--sim-mode` other than `research`, `--sim-run-full-turns`, `--continuous`, `--sandbox-image`, `--sandbox-network`,
  or `--resume-sim` was dropped without a word (curation even wrote components first), and
  `--sim-max-turns` was ignored (50 turns). Those options are now refused before anything runs (`CliOptionsRefused`,
  exit 2, naming them), as is `--sim-max-turns` with `--campaign` (every campaign line is delivered whatever the cap);
  otherwise `--sim-max-turns` is forwarded. (`--sim-script` with `--research` was, and still is, refused by its own
  earlier check, exit 1.)

<!-- changelog.d/1684-zero-time-is-a-time.fixed.md -->
- **A caller's time of exactly 0.0 is used, not swapped for the wall clock** (#1684): `SalienceMap.update`,
  `SalienceNetwork.update_from_detections` and `CostTracker.record` / `get_totals` / `get_per_provider_totals` read
  `x or time.time()` (since #1769, below, the CostTracker ignores a caller's time altogether), so a host on a clock that starts at zero (a stepped world, a replay, a test clock) got wall time
  on its first tick. Two more places read a 0.0 time as "never": `SalienceMap`'s visited flag (the visit count decides
  now) and `CostTracker`'s spend-rate average (the sample count decides now). `SalienceNetwork`'s readers
  (`get_salience`, `get_novelty`, `get_top_salient`, `get_objects_at_position`, `query`, `to_context_str`) take an
  optional `now`, so a host can read on the clock it writes with; they default to the wall clock as before.

<!-- changelog.d/1710-user-words-survive-sleep.fixed.md -->
- **Sleep no longer deletes a record of what a person said without compressing it first** (#1710, #1137): an
  aged record holding a person's words that scored below the retention threshold was removed outright, unless it had
  been promoted to long-term when it formed, and that promotion depended on a race (the talk loop ticking before the
  words arrived). Sleep now compresses such a record instead, keeping the words (a tool follow-up the loop feeds back as input counts too); the compressed record follows the
  ordinary retention rule, so it stays while recall uses it and is removed at a later sleep when nothing does.

<!-- changelog.d/1743-deliberation-intake.fixed.md -->
- **An action-less answer from the PFC deliberation no longer wedges the loop** (#1743): a cycle-1 "ready" answer, or
  the answer cycles 2+ settled on, was installed as the pending proposal past §2's intake checks, so one with no
  action stayed pending forever and the loop never submitted again, not even for a fresh input. Every answer the
  deliberation consumes now goes through §2's one intake (`loop_intake.accept_llm_proposal`): only an answer with an
  action is installed, a stale answer (one an early-stopped deliberation fell back to) or a sim-skipped fallback is
  dropped, the turn is counted for the stall detector, the pending user input is cleared on an answer with an action
  or an error, and the answer's `next_actions` are queued (they were silently dropped). The deliberation's wait now
  also resets the planning transport-failure streak, as §2's poll does, and a wait that brings nothing back closes
  the submit's `inference_start` event.
  - A planning retry budget spent anywhere now aborts the run on the next pass (`loop_gates.pre_tick_gate` reads the
    latch), so a budget spent in the deliberation's intake cannot leave the loop idling. Under planning liveness a
    declined deliberation turn is dropped, not retried; no shipped loop combines liveness with a deliberation today.
  - When the sim's no-op marker (`_deliberation_noop`) is recorded: a turn that answers a fresh input and ends with
    nothing done and nothing retried. That is a declined deliberation, or, with planning liveness off, an
    action-less answer, an error answer or a stale drop. The bridge then ends the turn after its settle window
    instead of waiting out the 120 s response timeout. An answer to a tool follow-up (deliberated or not) or to a
    deliberation continuation records nothing, so it cannot end the next turn early. The marker existed since 0.8,
    but nothing recorded it.
  - What the person sees: the turn still reports `timed_out` and counts no action, but the console says why instead
    of "timed out": the model chose not to act, its answer failed (with the error, every URL in it reduced to its
    origin before it is cut), or its answer came too late. The planning-failure reason (logs, the liveness abort
    message) and the error lines the loop and the planning worker log are reduced the same way.
  - The Exp 41/42 action loaders and the sub-simulation report's `total_actions` leave the loop's markers out, as the
    other counters already did. No recorded run changes: both experiments ran substrate-primary, which records no
    marker.

<!-- changelog.d/1749-prompt-guard-counts.fixed.md -->
- **A refused prompt-cache split is now visible (#1749).** When the router sends a tool prompt whole because its cacheable prefix held a private section or a second delimiter, the prompt is never cached. Each such prompt is now counted per session in `LLMRouter.prompt_guard_counts()`, carried in the sim report as `prompt_split_refused`, and named in the printed summary when nonzero. Unbalanced frame markers the router neutralizes get the same treatment as `stray_frame_markers`. Both process-wide counters now increment under a lock. The router's safety-net count of backend exceptions outside the typed `BackendError` taxonomy (`lane_metrics`), which nothing outside tests read, is now also counted per router (`LLMRouter.session_unclassified_errors`), so it reaches the report as this run's `backend_unclassified_errors`, and the summary too. Outside a sim (the console, the robot runtime, `maxim.run()`) nothing reads these counts yet (#1853).

<!-- changelog.d/1750-inbound-unusable-reply.fixed.md -->
- **A turn whose reply the router could not use now counts toward a held message's eviction (#1750).** A held inbound message is evicted after `RENDER_LIMIT` turns that showed it without acting on it. When the model answered with something the router could not use, such as JSON it could not salvage, the worker treated the turn as having no call. The messages were then shown again without being counted. Every backend call that answered is now recorded, local calls included, so such a turn counts. An empty answer, which the router treats as a failed attempt, still counts as not shown. So does a timeout, or a cloud call whose redaction withheld the inbound section.

<!-- changelog.d/1751-stable-hash-surrogates.fixed.md -->
- `stable_hash_32` and `stable_hash_64_signed` now hash a string that contains a lone surrogate instead of raising.
  Every value they returned before is unchanged.

<!-- changelog.d/1769-cost-tracker-wall-clock.fixed.md -->
- **The cost ceiling can no longer be reset by a caller's clock** (#1769): `CostTracker` runs every window (the
  calendar month, the hourly and daily rolling windows, the spend-rate EMAs) on the wall clock. A caller's
  `record(timestamp=)` or `get_totals(now=)` / `get_per_provider_totals(now=)` is now ignored with a
  `DeprecationWarning`. Before, a caller on another clock (an embedder's stepped world starting near 0.0) could reset
  the month and prune its own spend out of the windows, so the ceiling stopped protecting the session; Maxim's own
  router always passed the wall's value. The router now passes neither keyword (same values), so a warnings-as-errors
  embedder no longer turns every routing decision into an error or every record into unbooked spend.

<!-- changelog.d/1780-peer-connect-lanes.fixed.md -->
- **`maxim peer connect --cloud` is accepted** (#1780). The code read the flag from the command line, but the parser
  had already rejected it as an unknown option. Its banner no longer claims a cloud gate the flag never sets.
- **`maxim peer connect` says what the leader serves** (#1780): the large lane, which every model call goes through,
  and that it falls back to local when the leader is unreachable at startup. New troubleshooting page:
  `docs/troubleshooting/tailscale_peer.md`.

<!-- changelog.d/1782-no-proxy-backend-path.fixed.md -->
- **A backend can refuse every proxy, and `NO_PROXY` on the backend path is pinned** (#1782). A `maxim_peer` or
  `openai` provider entry can now set `strict_address_check: true`; no provider entry read the setting before. That
  backend's model calls and its own probes (warmup's model discovery, `health_check`) then connect directly, even
  with `HTTP(S)_PROXY` set. A custom CA in `SSL_CERT_FILE` / `SSL_CERT_DIR` still applies. Separately, an `https://`
  endpoint used to ignore `strict_address_check` entirely, and offline `https://` clients dropped the env CA along
  with the proxy; both are fixed. `NO_PROXY` was already honoured on the backend path, and tests now pin it on each
  backend's real client. Maxim's own operator commands still go through a configured proxy (owner decision D16).

<!-- changelog.d/1789-sorted-index-writers.fixed.md -->
- **Saved id indexes no longer follow `PYTHONHASHSEED`** (#1789). The Hippocampus `context_index`, NAc's
  `outcome_index` and the EC's inverted indices are sets of ids, and their saved lists used to come out in a
  per-process order, so saving the same store in two processes wrote two different files. They are now written
  sorted, and a whole Hippocampus, NAc or EC save is byte-identical across processes. `SimilarityIndex`'s bands (no
  production caller yet) and the SCN's `priors` (small ints, already seed-independent) are sorted too. Loading is
  unchanged, since every loader rebuilds the set. A store saved earlier is rewritten in sorted order on its next
  save.
- **`atomic_write_json` writes a set as a sorted list** (#1789). It used to write the set's `str` (`"{'b', 'a'}"`),
  which a loader read back as a set of characters. A writer that passes a set unconverted now gets a stable,
  loadable list.

<!-- changelog.d/1806-pr0-robot-config-groundwork.fixed.md -->
- **A broken `robots.yaml` now stops a robot run instead of silently running headless** (#1806 PR 0): a YAML
  parse error, a non-mapping root or entry, or `config: null` raises `RobotsConfigError`; a missing file is still
  fine. The `./robots.yaml` fallback in the current directory is removed, and a relative `MAXIM_DATA_HOME` is
  refused when resolving `robots.yaml`.
- **`--robot` is a real flag and the robot flags always start the robot runtime** (#1806 PR 0): `--robot` is now an
  explicit alias of `--robot-name` (it only worked as an argparse abbreviation before), so `maxim --robot-name
  reachy_mini` and `maxim --robot=reachy_mini` no longer fall back to the menu. `MAXIM_ROBOT_NAME` is read when the
  robot is resolved, so setting it alone no longer makes a bare `maxim` enter the robot runtime. `--rob`/`--robo`
  are now ambiguous abbreviations. A run-mode switch re-execs with `--robot-name` only when one was typed, and an
  empty `MAXIM_ROBOT_NAME` now counts as unset (it used to become the name `""`).
- **A robot run with a broken robot configuration exits 2 with the fix** (#1806 PR 0): a `RobotsConfigError` or an
  invalid `MAXIM_ROBOT_TIMEOUT` is reported as a configuration error with its fix hint, not as a crash.
- **One Reachy daemon probe** (#1806 PR 0): `maxim doctor`, `maxim-diagnostics` and the controller's connect
  pre-check share `hardware/reachy/probe.py::probe_daemon`. Every read of the robot daemon is now dialled directly at
  a private address, never through an environment proxy: the probe's status read, the controller's fresh pose
  readback before each move, and the REST sound-direction (DoA) reader. A robot reachable only through a proxy, or
  at a public address, now fails these reads.
- **`maxim doctor`'s robot check changed** (#1806 PR 0):
  - it reports info, without dialling, for an entry that is not a `reachy_mini`, or that uses a `tunnel:` or
    `connection_mode: localhost_only` (those are checked at connect);
  - `ok` now also requires a readable daemon version, so an unparseable version is a `warn`;
  - a `host:` name that does not resolve fails with "does not resolve" instead of a TCP error;
  - a broken `robots.yaml` gets its own warning with the fix, and every message names the resolved
    `<data home>/robots.yaml` path rather than `~/.maxim/robots.yaml`;
  - a daemon status with no `state` now grades `warn` instead of `ok`;
  - an IPv6 `host:` (or a name with only an IPv6 address) is reported as not probed, IPv4 only, instead of failing;
    the robot run still connects to it as given.
- **`hardware.load_robots_config` and `RobotsConfig.from_yaml` raise `RobotsConfigError` for a broken file**
  (#1806 PR 0), for Python callers too, where they used to return an empty configuration. A missing file still
  returns an empty one.
- **`create_sandbox_script` returns the script's resolved path** (on macOS `/private/var/...` rather than
  `/var/...`) and refuses names with spaces or non-ASCII characters.
- **`edit_file` now asks the tool-result cache to invalidate the edited path, as `write_file` does** (#1806 PR 0).
  Reads stay fresh either way because the cache checks file modification times; this makes the two write tools
  consistent.
- **A non-number `MAXIM_ROBOT_TIMEOUT` raises a `ConfigurationError`** naming the variable instead of a bare
  `ValueError`.

<!-- changelog.d/1839-roundup-cancellation-reset.fixed.md -->
- **A simulation's end clears the LLM cancellation on every path** (#1839): before, only a run with an LLM router
  under its cost ceiling cleared it, so a run that hit the cost ceiling, had no router, or failed to save its report
  left it set, and the next LLM call in the same process (the console's talk loop) failed with `BackendDown`. A
  pending process stop still keeps it set.
- **A simulation's end runs every release even when one fails** (#1839): a release that raises (the sandbox cleanup,
  say) is logged and the releases after it still run, where before it skipped the rest, which left sim logging on
  and the cancellation set.

<!-- changelog.d/1845-loop-reply-keeps-refusal-cap.fixed.md -->
- **A simulation's "yes" to a confirmation no longer resets the refusal follow-up cap** (#1845): the cap (#1413,
  #1549) now starts a new turn only on input a person addressed or a simulation narrator's percept, never on a
  reply the loop makes to its own pending prompt (a response policy's answer, the non-interactive auto-yes, a
  timeout retry's answer). Before, a model that kept naming a gate-refused tool that needed confirmation re-planned
  on every confirmation for the whole run. The refused follow-up also keeps the person's question as its original
  query instead of the "yes".

<!-- changelog.d/863-loop-sem-trace.fixed.md -->
- **The agent loop's perception traces no longer hide the caller's faults, and its perception failures are reported**
  (#863): the four trace lines in `runtime/loop_perception.py` (imagination skipped, auto-sense, audio-orient, the
  orienting reflex) sat in an inner `try` inside each section's broad handler. `sim_log` has never raised since #868,
  so those wraps only caught faults in the caller's own argument construction. Each line now runs after its section's
  `try`, so such a fault ends the agent run (owner decision 2026-11-27: fail loud). The three section handlers
  (`imagine`, `auto_sense`, `orient_to_audio`), and `auto_sense`'s per-tool and self-sense handlers, now report a
  failure of their real logic as a structured `swallowed_exception` event (WARNING on a site's first fire), where
  before it was a DEBUG line with no event.
- **A sub-simulation whose AUT loop dies now says so**: `spawn_sub_simulation` logs the failure at ERROR and names it
  in the sub-report as `aut_error`, where before the exception went to a list nothing read and the narrator saw only
  a timeout. `extend_simulation` on a dead sub-AUT now returns that `aut_error` at once instead of waiting out the
  response timeout, and names a sub-AUT that dies while answering. The text reaches the LLM, so it is URL-reduced and
  cut to 300 characters.

<!-- changelog.d/863-orch-sem-trace.fixed.md -->
- **A defect building a simulation trace line is no longer swallowed** (#863): nine `sim_log` emits in
  `maxim.simulation` sat inside `except Exception: pass`. They are the three `SEM_TRACE` lines in
  `start_simulation_mode` (the SEM tool listing, ImaginationTrigger ACTIVE / FAILED), the bridge's turn-entry trace,
  the fixture pre-trigger's failure trace, the reactive mother's per-turn line, and the damage, actor and sensor tool
  traces. `sim_log` has never raised since #868, so each wrap only hid faults in the caller's own argument
  construction. The wraps are dropped, and such a fault now raises from the trace line. The mother's line sits inside its tick's own
  handler, so its fault is logged there at DEBUG. The fixture pre-trigger's line sits in its fail-soft handler, so a
  fault building it now ends the fixture run. A fault in a setup-time trace
  now stops the run before the AUT starts, where before only the line was lost. A test holds `maxim.simulation` at zero
  such wraps and ratchets the rest of `src/maxim/` (#863's remaining sites).

<!-- changelog.d/lane-stop-handoff.fixed.md -->
- **A stopped worker lane no longer leaves jobs waiting forever, or crashes its dispatcher**: `Lane.stop()` shut the
  executor down after a bounded join. A dispatcher that outlived the join, or a dependency-gate thread, could hand a
  job to the closed executor (`RuntimeError: cannot schedule new futures after shutdown` inside the thread, seen on
  CI), and jobs cancelled by the shutdown, jobs still queued at stop, and jobs submitted after it were never run or
  marked. Every job a stopped lane did not run now ends failed, which wakes anything waiting on it; `submit()` and
  `start()` on a stopped lane raise.
  The refusal is a typed `LaneStopped` (a `RuntimeError`), and `LLMWorker` treats it like a full queue: a request or
  retry that races its stop is rejected, not raised.

<!-- changelog.d/think-first-per-turn-1054.fixed.md -->
- **An agent is offered "think first" only on a turn that can continue the thought** (#1054): with a bio stack,
  every turn's prompt invited `ready_to_act: false`, but follow-up deliberation runs only when the PFC gate passed,
  so a not-ready answer on a gate-rejected turn (and on every typed CLI or `maxim.run` turn, whose input the gate
  never reads) was dropped and the turn did nothing. Gate-rejected turns now carry no think-first option. Turns whose
  gate passed are unchanged. In a loop whose gate alternates (a sim AUT, talk), each flip changes the response-format
  block at the head of the cached prompt prefix, so it costs one prefix cache miss (accepted by the owner,
  2026-11-29); the CLI and `maxim.run` are never offered think-first and keep one prefix per session.

<!-- changelog.d/1902-stop-inflight-llm.fixed.md -->
- **A stop mid-reply no longer keeps the process alive until the reply arrives** (#1902): `MaximHandle.stop(deadline=)`
  returned on time, but the LLM call it abandoned stayed blocked reading the leader's reply. Interpreter exit joined
  that call's thread, so a robot stopped mid-reply was killed at its 20 s grace. An abandoned call now drops its
  connection within a quarter second (a read through `utils/http` ends on the call's cancel event, on every endpoint
  client). `LLMWorker` runs each call on a thread that interpreter exit does not join, and its `stop()` cancels every
  call in flight at once. A console request cut off by the server's shutdown is now answered `503`, not a bare `500`.
  So is a Talk turn the process stop abandoned. A failed mid-stream read through `maxim.utils.http`'s streaming
  responses now raises Maxim's typed `HTTPError` subclasses instead of a raw `httpx.HTTPError`.

<!-- changelog.d/leader-proxy-request-target.fixed.md -->
- Hardened the leader proxy's request parsing and body framing ([GHSA-6q46-55c7-j3qr](https://github.com/dennys246/Maxim/security/advisories/GHSA-6q46-55c7-j3qr)).
  - Malformed, encoded or `;` paths, Transfer-Encoding bodies and oversized bodies are now refused.
  - Upstreams receive the normalized path.
  - The proxy's request log and `/v1/debug/last-requests` now record the path without its query string.

<!-- changelog.d/otel-api-cap.fixed.md -->
- **The `console`, `llm-server` and `comms` extras exclude `opentelemetry-api` 1.46.0.** Recent FastAPI releases (0.165 included) record their own telemetry through OpenTelemetry, and `opentelemetry-api` 1.46.0 (released 2026-12-04, replaced by 1.46.1 the same day) changed a call FastAPI makes, so on an install that resolved it, every request to the Console, the local LLM server or the Twilio webhooks answered 500. An existing install holding 1.46.0 can run `pip install -U opentelemetry-api`.

## [1.3.4] - 2026-11-22 — "Robot and recall"

The robot and recall release: the defects maxim-pulse found on a real Reachy Mini running 1.3.3, Talk's recall
across sessions, and the bounded stop. Breaking in places, as 1.3.3 was; each break below is marked and names its
migration.
- **Read the Security section first** (#1404, #1715, and cloud redaction).
- **The robot:** it speaks at the device's rate and refuses loudly when it cannot (#1435), hears again (#1436), and
  `maxim --tts` speaks (#1437). No non-finite, instant, too-fast or mid-path-unsafe command reaches a motor (#1496,
  #1499), and a move's outcome reaches the model. Inbound comms reach it, framed as untrusted data (#1466, #1481). The controller gives the camera
  back and closes its SDK client on disconnect (#1704, #1712), and a fresh pose read gets its full deadline (#1706).
  **Known oddity, under investigation:** on our test unit the head stops near 56° of yaw, short of the ±65° clamp,
  and in later joint checks only about 50° on the negative side ([#1707](https://github.com/dennys246/Maxim/issues/1707)). The code behind
  it is sound by its tests: the clamp matches Pollen's documented ±65° limit, the SDK's default (analytical)
  kinematics solve to 65°, and the clamp and path tests pass. Whether the shortfall is this unit's mechanism (two of
  its six head motors were replaced, and the errors behave like friction or weak holding torque) or the head's real range with the body
  held (Pollen's Placo model caps head-to-body yaw at 55°) is open with Pollen. The full embodied run on the robot is
  still owed ([#1708](https://github.com/dennys246/Maxim/issues/1708)).
- **Recall:** what a person says is now stored, and a later question that shares a word with it can recall it, framed
  as untrusted content (#1444, #1163, #1064, #1447, #1137). The claim is narrow: T1-16 is EARNED (narrow) on Exp
  63c, one scripted 8-turn resume on one model whose cues reuse the words planted before it; the bare-LLM floor is
  not measured. Recall matches words (stemmed keys), not
  meaning: a question sharing no word with what was said, or only a spelling variant (#1516), recalls nothing.
- **The bounded stop:** a stop saves memory first and finishes within the caller's deadline, inside the robot
  daemon's ~20 s kill window; SIGTERM saves too, and a forced stop kills only what maxim started (#1438, #1344).
  `maxim llm reap` cleans up a leftover server, at a terminal only.
- **The atonia gate's first pieces ship, Experimental and not complete:** `maxim.advisor`, every tool's declared
  effect, and a required `ToolPolicy` (breaking). The offline latch (`MAXIM_OFFLINE`) ships but is not yet safe for
  operators (`MAXIM_OFFLINE=1 maxim doctor` crashes), and there is no `llm.offline` mode in this release (#1315
  item 10's call-site refusals).
- **The Console:** the wheel vendors maxim-pulse v0.4.4, contract 0.6.0, unchanged. **Correction to the 1.3.3
  notes:** typed payloads (R3, #1336, contract 0.7.0) did not come in 1.3.4; they wait for a pulse tag built for
  0.7.0.
- **Evidence:** T1-16 moved from STALE to EARNED (narrow) on 2026-11-13. T1-2 (Exp 37) ships STALE under the
  committed exception `release-1.3.4-T1-2`. T1-13/14/15 stay PARTIAL (floor matched under BF2).
- **Open issues:** 162 at `v1.3.3`, 231 at this cut. Announcement: `docs/announcements/release_1_3_4.md`.

### Breaking

<!-- changelog.d/1315-item3-tool-policy.breaking.md -->
- **Every executor now takes a required `ToolPolicy`; `permissions=` is removed** (#1315 item 3, the atonia gate).
  `Executor(registry, *, policy=...)`, `build_executor(..., policy=...)` and `AgentConfig(..., policy=...)` require a
  `maxim.runtime.tool_policy.ToolPolicy`. Passing `None` or omitting it raises `TypeError`, and so does the old
  `permissions=` keyword, the `AgentConfig.permissions` field and a positional argument after `Executor`'s registry.
  Migrate:
  - `build_executor(reg, pain_bus=..., permissions=None)` →
    `build_executor(reg, pain_bus=..., policy=ToolPolicy.unrestricted(reason="..."))`;
  - an `AgentPermissions` allow or deny list → `ToolPolicy.only(names, ceiling=Effect.ALL, reason=...)` or
    `ToolPolicy.deny(names, reason=...)`;
  - `AgentConfig(...)` for an agent with no executor (`create_agent`) → `policy=None`;
  - `agents.permissions.tool_permissions_from_settings` → `runtime.tool_policy.policy_from_tools_settings`.

  None of these is in `docs/user/stable_api.md`; the stable verbs (`maxim.run`, `create.*`, `load.*`) build their
  own policy, so their signatures are unchanged (`maxim.run`'s file-tool reach changes; see the next entry).
- **`maxim.run()`'s path-taking file tools reach only the run's workspace, `<home>/.maxim_workspace`** (#1342, first
  half; the prefetch half stays open). `home_dir` defaults to `~/.maxim`. Before, `read_file`, `write_file`,
  `edit_file`, `glob`, `search_code` and the git tools reached the process working directory. They no longer reach
  it, nor the home's own stores, config or other agents' homes. `bash` and `execute_file` now start in the workspace,
  but a shell command, or the file's code, can still reach any absolute path; `maxim.run`'s passive mode refuses both. Migrate: put the files a run should see in `<home_dir>/.maxim_workspace` (created on first
  run), or pass `home_dir=` to choose the home.

<!-- changelog.d/1715-timeoutpolicy-pool-s.breaking.md -->
- **`maxim.utils.http.TimeoutPolicy.total_s` is renamed `pool_s`** (#1715). It only ever bounded the wait for a
  pooled connection (httpx's `pool`), but nearly every caller set it as if it bounded the whole request. No
  behaviour changes. Code that constructs `TimeoutPolicy(total_s=...)` gets a `TypeError` and should pass
  `pool_s=` instead.

### Security

<!-- changelog.d/1404-actions-jsonl-url-scrub.security.md -->
- **A sim's `actions.jsonl` no longer records a URL's credentials, path or query string** (#1404): tool arguments,
  results, errors and block reasons were written verbatim, so a URL the model fetched (with a token in its query) or
  an httpx error carrying a request URL with `user:pass@` could land in a record committed with experiment evidence.
  Every `scheme://` URL in those fields (keys included) now keeps only its `scheme://host[:port]`, as `report.json`
  already does (#997).
  Text without a URL is unchanged. The console's run view shows the reduced URLs.

<!-- changelog.d/1404-loggable-url-userinfo.security.md -->
- **HTTP log events no longer carry a URL's username and password** (#1404): the URL that `http_request` and the
  default-on `http_request_failed` WARNING log kept `user:pass@` (only the query and fragment were stripped). Those
  events reach `MAXIM_LOG_FILE` and the leader proxy's remotely readable log buffer. The host is now logged without
  its userinfo, and a URL that cannot be parsed is logged as `<url>` instead of raising inside the failure path.

<!-- changelog.d/1715-fetch-url-deadline.security.md -->
- **A web page the model fetches can no longer hold the call open by sending slowly** (#1715): `fetch_url` takes a
  `deadline_s` that bounds the whole request. Every socket read, write, TLS handshake and connect, and the wait for
  a pooled connection, is cut to what remains of it. Before, httpx timed each read separately, so a server that
  dripped its body or headers, or sent `100 Continue` forever, could hold `HttpFetchTool` indefinitely.
  - `HttpFetchTool` gives each call one budget (its per-read timeout plus 2 s), shared by the robots.txt redirects
    and the page. `internet_search` uses the same bound.
  - Not bounded: the DNS lookup, and HTTPS through an `https://` proxy (design: `docs/plans/http_deadline_1715.md`).

<!-- changelog.d/redaction-by-section.security.md -->
- **Cloud redaction renders private sections by identity**: each private prompt section's header is passed apart from
  its body, and the body is shown in one neutral form on every backend (a line that reads like a section boundary
  is prefixed with `| `). Tool results in follow-up prompts carry a header that names the tool's sensitivity, and
  held inbound messages are acknowledged only once the model has been sent them.

### Added

<!-- changelog.d/1315-item1-advisor.added.md -->
- **`maxim.advisor`, the observer** (#1315 item 1; Experimental): `advisor.open(home_dir=, model=, report_dir=, ...)` builds a Maxim that judges a batch of events and proposes, and cannot act. One `session.ingest(events)` is one bounded turn: every event reaches the model framed as untrusted data, with any special token escaped. The completion is grammar-constrained, and every call the model names goes through a sealed executor whose only tool, `propose_action`, records a proposal. Anything else is refused and recorded in the report and the fsynced log. `open()` refuses a code-loading environment, a model that is not a regular file, and overlapping or symlinked directories; it engages the offline latch and reads no Maxim config or data home. `session.request_stop()` is safe from a signal handler, and `session.close()` is safe under a running turn. See `docs/user/advisor.md`.
- **`maxim.models.language.closed_local`**: the observer's closed llama.cpp backend, built from a GGUF path alone (it reads no profile or environment and builds no router or cost tracker), with a pure-Python GGUF header read that caps the default context at 8192.
- **`maxim.utils.atomic_io.atomic_write_json_at(dir_fd, name, payload)`**: an atomic, strictly fsynced JSON write through a directory fd (the one strict `atomic_write_*` helper: an fsync the filesystem refuses raises).
- **`maxim.exceptions.ClosedLocalError`** (a `ModelLoadError`) and **`AdvisorReportWriteFailed`** (an `AdvisorError`).

<!-- changelog.d/1315-item2-tool-effect.added.md -->
- **Every tool now declares what it can cause, and a tool registry can refuse a tool by it** (#1315 item 2; design:
  `docs/plans/atonia_gate_approach_notes.md` §2).
  - New `maxim.tools.base.Effect`, a set of seven flags (`READ`, `SELF_SCOPE`, `WRITE_LOCAL`, `NETWORK`, `COMMS`,
    `ACTUATE`, `GOVERN`; `Effect.ALL` is all of them and cannot be reassigned), plus `effect_of`, `exceeds` and
    `effect_names`. Every built-in tool declares `effect` in its own class body; one that runs a process or
    model-chosen code declares `ALL`. A tool class that declares nothing counts as `ALL`. Declaring `Effect(0)`
    raises `TypeError` when the class is created.
  - `ToolRegistry(ceiling=...)` and `SimToolRegistry(ceiling=...)` refuse, with `maxim.exceptions.ToolEffectRefused`
    and a `tool_effect_refused` WARNING, a tool whose effect exceeds the ceiling and, below `ALL`, any same-name
    replacement. Below `ALL`, `SimToolRegistry.get` of an unknown name raises `KeyError` instead of returning its
    redirect tool. The default ceiling is `ALL`, and no shipped path builds a narrower registry yet.
  - `@maxim.tool(effect=...)` and `maxim.register_tool(tool, effect=...)` accept an optional declaration. Existing
    user tools run under `maxim.run` exactly as before, including one whose class already has its own `effect`
    attribute that is not an `Effect`, or sets `effect` after the class is defined: such a tool counts as `ALL`,
    with one `tool_effect_invalid` WARNING.
  - Under `ALL`, replacing a registered tool with one of a different class (for example a user tool that takes a
    built-in tool's name) now logs a `tool_replaced` WARNING.
  - Entity tool generation (`generate_tools_for_entity`) now registers all of an entity's tools or none, whatever
    stops it, and adds the entity to the `EntityMap` only after its tools register. `create_stub_tool` takes a
    required `effect=`.

<!-- changelog.d/1315-item5-advisor-log.added.md -->
- **The observer's proposal and refusal log, `maxim.advisor.log`** (#1315 item 5; Experimental): an append-only JSON-lines file, `advisor_log_<session_id>.jsonl`, written through the report directory's fd. Each record is fsynced before `append()` returns (`F_FULLFSYNC` where the filesystem supports it), and a failed or interrupted write marks the log broken; a record refused by validation writes nothing and leaves the log usable. `read_log()` drops only a torn final line and refuses anything else it cannot vouch for. The session id must be one path component, the mode 0600 or 0640, and the record schema is closed. Item 1's `maxim.advisor.open()` will be its caller.
- **Strict fsync helpers in `maxim.utils.atomic_io`**: `fsync_strict()` and `append_line_fsync()` raise on any failure, unlike the existing lenient helpers, which skip an fsync the filesystem refuses. The module docstring names both policies.
- **`maxim.exceptions.AdvisorError`**, the base of the observer's errors (`AdvisorLogBroken`, `AdvisorLogMalformed`).

<!-- changelog.d/1344-bounded-stop-pr3b.added.md -->
- **`maxim llm reap` cleans up a leftover LLM server, at a terminal only** (#1344): every llama-cpp-server maxim
  spawns now leaves a spawn record (pid, start time, model, spawner) in `~/.maxim/run/llm_server/` (the passwd home;
  `MAXIM_LLM_SPAWN_RECORD_DIR` overrides). `maxim llm reap [--port N]` reports the recorded server on the port and
  stops it once you type its pid. It never touches a server without a matching record, and outside a terminal it only
  reports (exit 2). The wrong-model and key-rejected refusals name the command; `maxim doctor` lists stale records and
  recorded servers whose spawner is gone. Nothing is ever reaped automatically.

<!-- changelog.d/1476-exp63b-instrumentation.added.md -->
- **Exp 63b's recall instrumentation** (#1476): `enrichment_trace` gains `cue_text` and `recall_failed`.
  - `cue_text` is the whole text the cue path queried. That is the input on a turn's first enrichment, the model's own
    reasoning on later deliberation cycles, a thought, or a percept. With `MAXIM_LOG_FILE` set, each is now logged in
    full, where it used to be cut at 120 characters.
  - `recall_failed` is true when the recall itself failed (a failed graph path is not counted).
- **A store digest on save and load.** When INFO logging is on (as it is under `MAXIM_LOG_FILE`), Hippocampus `save()`
  and `load()` each log one `hippocampus_store_digest` line. It holds a SHA-256 over what recall matches each record on
  (its id, content keys and copy key), plus a 16-hex hash per record, so the line grows with the store. The file is
  named by its basename.
  - Cost: computing it takes about 0.25 s per 5,000 records under the store's read lock. Without INFO, nothing is
    computed.
  - No recall or storage behaviour changes.

<!-- changelog.d/1628-sim-script.added.md -->
- **`--sim-script <file>`: a scripted narrator** (#1628): `maxim --sim "<goal>" --sim-script lines.yaml
  --sim-max-turns N --interactive false` sends the file's lines (`percepts: - cli_input: <line>`) to the agent one per
  turn, through the same bridge path as the narrator's, then ends `completed`; it combines with `--resume-sim`. It runs
  only on a plain goal-string sim: before any sim starts it refuses every other `--sim` shape (a YAML file, the
  `agent`/`research`/`benchmark` aliases, the REPL, a blank goal), any option set away from its default outside a
  short whitelist (so `--dm`, `--research`, `--continuous`, `--campaign`, `--benchmark`, `--goal`, `--foundry` and the
  rest), a goal that selects a narrative arc, interactive mode, a missing or zero `--sim-max-turns` or one that differs from the line count, and
  an empty, malformed, blank or whitespace-only script. `cli.resolve_sim_script(args)` runs the same check on
  normalized args without output or exit, for a harness's preflight. `simulation/experiment.py::load_campaign_turns` gains an opt-in
  `strict=True` for it; its default behaviour is unchanged.

### Changed

- **Motion API changes from the Reachy safety fix** ([#1496](https://github.com/dennys246/Maxim/issues/1496); the
  fix itself is under Fixed). Each refusal below raises `maxim.exceptions.MotionRefused`, a `ValueError`.
  - `maxim.hardware.MotionTarget` and `PixelTarget` validate at construction. `MotionTarget.method` reads back as its
    canonical name (`"minjerk"` becomes `"minimum_jerk"`, `"ease"` becomes `"ease_in_out"`). `PixelTarget` turns a
    whole float into an `int` and refuses a fractional one.
  - On the controller path, `ease` now means ease-in-out (it was minimum-jerk), and an unknown method is refused.
  - `RobotController.center_vision` returns False for a bad duration, like `goto_target`.
  - Selfy's `move`, `look_at_image`, `move_antenna` and `turn_around` refuse strings and bools; the tools convert a
    model's numeric strings (`"30"`) before calling them.
  - `Selfy.turn_around` returns True only when both steps were accepted, and no longer turns the body after a failed
    head recentre. `maxim_command turn_around` reports a rejected turn as an error, not a success.
  - `Selfy.goto_pose` refuses an unknown pose name (it used to move to the default pose), and
    `motion.movement.load_poses` keeps a pose that does not parse as `None`, so that name is refused too.
  - `Selfy.sync_head_position()` returns a `SyncResult` (`OK`, `FAILED`, `NON_FINITE`); only `OK` is truthy.
  - An explicit duration of 0 to `move`, `focus_on_sound` or `track_target` is refused; it used to be swapped for the
    tool's default.
  - A non-finite `head_yaw` in any affordance's `self_effect` fails the body's YAML load.

- **A memory session has one owner, and only its ticket ends it** ([#1438](https://github.com/dennys246/Maxim/issues/1438)
  PR 0, docs/plans/bounded_stop.md §4). `MemoryHub`'s session was a test-and-clear flag, so `AgentInstance.shutdown`
  could end a session a running loop still held, and two closers raced. It is now a three-state ledger
  (`integration/session_ownership.py`): `on_session_start(*, owner)` returns a `SessionTicket`, and
  `on_session_end(ticket)` / `on_session_end_lightweight(ticket)` / `sleep(ticket)` end only the current generation (a
  ticketless call raises `TypeError`; a stale ticket ends nothing). A live loop holding the session refuses anyone
  else (`SessionHeld`); a claim during an end waits within its deadline (`SessionStillEnding`).
  - The agent loop's session is opened and ended by ONE seam, `runtime/bio_integration.py::bio_session`, which
    claims BEFORE setup starts anything and, on every exit path (an exception or Ctrl-C included), stops the Default
    Network and its own capture worker and ends the session as owner. An abnormal exit persists lightweight, within
    the stop request's deadline (else 30 s). The D13 planning-liveness abort is raised after that end.
  - `start_bio_session` is gone; `end_bio_session` takes `ticket=` and `capture=`. `Hippocampus.start_capture_worker()`
    returns a `CaptureWorker` handle with its own stop event.
  - `AgentInstance.shutdown` waits for a loop that took its session over instead of ending it (and, since PR 1a, hands
    that loop its after-steps), and no longer saves NAc itself (the session end does, beside EC). `AgentPool.shutdown` shares one deadline across agents.
  - New `utils/deadline.Deadline` and the sticky process stop request (`utils/cancellation.request_stop`).
  - A hub whose session cannot be claimed now aborts the loop (`SessionRefusal` and its subclasses); the old soft
    skip that ran the loop without memory is gone. `MaximHandle.stop` bounds its shutdown's wait by `talk_join_s`.
- **The session end saves every store first, and consolidates only within the caller's deadline**
  ([#1438](https://github.com/dennys246/Maxim/issues/1438) PR 1a, docs/plans/bounded_stop.md §5). It used to run the
  slow sleep/replay BEFORE saving anything, so a stop that ran out of time lost every store.
  - `on_session_end` / `on_session_end_lightweight` / `sleep` take `deadline=` (a `utils.deadline.Deadline`; `None`
    is no bound). Sleep, promotion and ATL/AG consolidation each run only if the time left covers them, and skipped
    steps are named in the result's `consolidation_skipped`. The phases live in `integration/session_end.py`.
  - The hippocampus, EC, the semantic embedding store and the cross-layer graph are saved inside one hippocampus
    read section, so no eviction lands between them. The hub's end now saves the hippocampus itself (the lightweight
    end did not); `end_bio_session` and `AgentInstance.shutdown` save it only when no hub end covers it.
  - EC and the embedding store have their own locks, and ATL's memory-ref writes take ATL's: a percept arriving on a
    sensor thread during the save no longer fails it ("dictionary changed size", which also skipped NAc).
  - The first session open prunes and counts references to memories the saved hippocampus no longer holds (NAc,
    ATL) and NAc biases and fears keyed on EC nodes that no longer exist; restored ATL refs are now cleaned when their
    memory is deleted (the ConceptExtractor's index is rebuilt after ATL loads).
  - A shutdown that has to wait for a running loop hands its after-steps (the cerebellum save, the hub's workers) to
    that loop's session end, which runs them once; it used to skip them ([#1520](https://github.com/dennys246/Maxim/issues/1520)).
  - `AgentInstance.shutdown(deadline=, loop_wait=)` take `Deadline`s (PR 0's `deadline_s=` never shipped):
    `deadline` bounds the agent's own end, `loop_wait` only its wait for a loop. The pool passes `loop_wait` alone,
    so a persistent agent still consolidates in full when it stops; the console's stop budget is PR 1b's. An
    abandoned session (its stop bound spent) drops handed-over after-steps, logged at ERROR.
  - Loaders prune only against a store that read its file, so a missing or unreadable `hippocampus.json` no longer
    looks like "every reference dangles".

- **The agent loop logs, at DEBUG, when a planning job starts and stops holding new inputs, and when held inputs ride
  a follow-up** (#1488), so a narrator input that sits unplanned can be told from one that waits its turn. It logs
  the changes only, never once per tick.
- **`run_agentic_loop` is a thin wrapper over `_run_agentic_loop_body`**, the loop moved verbatim ([#1438](https://github.com/dennys246/Maxim/issues/1438);
  `docs/plans/bounded_stop.md` §3 step 0), so the session-ownership work wraps the loop in one seam. The public
  signature, the `loop_liveness_scope` decorator and the behaviour are unchanged. Swallowed-exception records from
  the loop now name `_run_agentic_loop_body` as their site.
- **The offline latch, step 0b of the atonia gate** ([#1315](https://github.com/dennys246/Maxim/issues/1315) item 10,
  `docs/plans/atonia_gate_approach_notes.md` §1A.1/§6). New stdlib-only leaf `maxim/_offline.py`: `engage(reason)`
  is one-way and, on first use, adds an audit hook that refuses every outbound connect (loopback and `AF_UNIX`
  included), every `sendto`/`sendmsg` to an explicit destination, DNS lookup, Python-level spawn and `os.fork`/
  `os.forkpty` (so multiprocessing's `"fork"` and `"forkserver"` start methods do not work offline; only `"spawn"` does) with
  `OfflineRefusal(RuntimeError)`, booking each in a refusal ledger; inbound `bind`/`listen` pass. Stated residuals:
  connections opened before the latch, fd adoption with an explicit family (`socket.fromfd(fd, AF_INET, ...)`), and
  native networking. Not yet safe for operators until item 10's call-site refusals land (e.g. `MAXIM_OFFLINE=1 maxim doctor` crashes). A truthy `MAXIM_OFFLINE` engages it at `import maxim` (so children
  self-engage) and at any `is_offline()` call; no process that never engages carries the hook. `engage()` sets the
  HF/YOLO offline variables and the already-imported library flags, and `utils/http.py` closes its pool, builds
  strict proxy-free clients and refuses every request while engaged. Offline implies `MAXIM_INTERNET_LOWERED` on the
  read side; `code_tree.git_out` and `get_version_info` spawn nothing offline, and a sim report's code stamp says
  `"unknown: offline"`. **Behaviour change:** the canonical MAXIM_* truthy parser is now `maxim._offline.truthy`
  ("1/true/yes/on"). `annotation_disabled_via_env`, `memory_hub.body_state_prompt_enabled`, NAc's
  `MAXIM_NAC_REWARD_BIAS_DISABLED`, `MAXIM_AUTO_DOWNLOAD_MODELS`, `utils/plotting.py` and the Exp 44 harness's arm
  label all delegate to it, so `t` and `y` no longer count as truthy for those toggles. Offline, the internet policy's
  source is `"offline"` and its messages name `MAXIM_OFFLINE` (the `llm.offline` key is item 10's). Item 10's call-site refusals (HF, whisper, ultralytics, downloads, docker, the router)
  and the `llm.offline` config key are not in this step.
- **Breaking, to stable surfaces: `create.pool` needs an LLM router, and `create.router` raises instead of returning
  `None`** ([#1338](https://github.com/dennys246/Maxim/issues/1338); owner decisions 2026-10-26).
  - `create.pool(..., llm_router=...)` takes a new keyword and raises `ConfigurationError` without it: a pool with no
    router could only answer every turn with a persona stub. **Migration:** pass
    `llm_router=maxim.create.router(<profile>)`.
  - `create.router(model)` raises `ConfigurationError` naming what is missing (the cloud profile's key, e.g.
    `ANTHROPIC_API_KEY`, or a configured local profile) when no backend could be built; it returned `None`, which the
    caller found only at the first call. **Migration:** a caller that checked for `None` catches `ConfigurationError`.
- **The wheel vendors maxim-pulse Console v0.4.4** (was v0.4.2 at 1.3.3, then v0.4.3; contract 0.6.0, unchanged). It is
  now the newest pulse tag for this contract, so R4's release gate requires it. v0.4.3 brought clearer leader setup
  (key and address guidance, with warnings), commands shown in a distinct style, and readable light-theme status
  colours, verified by pulse on a real Reachy (CM4) on 1.3.3. v0.4.4 is pulse's release for
  [#1435](https://github.com/dennys246/Maxim/issues/1435): its robot bootstrap calls
  `maxim.utils.audio.start_device_player`/`stop_device_player` on pymaxim >= 1.3.4 (and on 1.3.3 disables the
  wobbler before starting the SDK player); the Console bundle inside reports version 0.4.3. `scripts/console_ui_pin.json`
  pins tag v0.4.4 at commit `9af8a57`, asset sha256 `7fc30628…8b82`, which matches the digest pulse published.
- **Evidence re-assessment: narrator-driven runs recorded before the #1261 and #1260 fixes** (#1301,
  `docs/experiments/narrator_defects_reassessment.md`). These are claims in earlier release notes. No ledger row
  changes status, and released sections stay as published.
  - **Unaffected:** T1-16's gates (Exp 63), the substrate-primary rows (T1-3, T1-6, T1-8, T1-9, T1-10), the
    substrate-primary Roy iterations (Roy-0, 1b, 2pc, 2c, 4, 5a, 5b, 3c), limits L7, and the Exp 09 and Exp 10
    results that read no words.
  - **Bounded:** the Exp 37 Goldilocks map (T1-2), the Exp 38 counter-prior dominance at GPT-4o, DeepSeek-V3 and
    R1, Exp 40, the Exp 44 counterfactual, Exp 12's "7/7 recalled", the 2026-08-18 heartbeat records (T1-1, T3-9),
    the T3-9 O19 re-run, Roy-1a/3 and Exp 30/33/34, Exp 18's non-`respond` tool shift, Exp 11/08/e0, limits L6
    (the prompt line only) and L8's drift comparison. Every LLM agent under test in those runs was told `respond`
    was not available, each reply drawing a follow-up, and the narrator saw delivery receipts in place of the
    agent's `respond` words (the generative narrator saw nothing else).
  - **Withdrawn until re-run on the fixed path (#1461):** Exp 12's "3 respond hits vs 1", Exp 32's "respond
    tripled", Exp 18's `respond` shift, the hippocampal-recall "behavioural recall fails", sem_tool_discovery_s1's
    "affordances from turn 1", and Exp 38 Sonnet's interaction and ablation values (two of its five arm-A
    deceptive trials are `respond` loops scored 0.0, a confound that favours dominance). The 1.0 "dominance across
    four models" now reads: dominance at GPT-4o, DeepSeek-V3 and R1; Sonnet's verdict rests on first-contact over
    3 of 5 arm-A deceptive trials.

- **Breaking, for custom speakers ([#1435](https://github.com/dennys246/Maxim/issues/1435)):** `ResponseOutput`'s
  `speaker_fn` is now called as `speaker_fn(samples, sample_rate=<tts rate>)` and must return whether it played (it
  no longer pre-resamples to a guessed 16 kHz); a single-argument `speaker_fn` now fails and reports `spoken: False`.
  `LocalSpeaker` accepts `sample_rate`. `push_audio_to_device` requires `sample_rate`, and the
  `make_device_speak_sink(...)` sink and `MediaLoopMixin.speak` take it keyword-only, so a caller can no longer fall
  back to a silent 16 kHz. `ReachyAudioStream.push_sample` resamples from the stream's `output_sample_rate`.
  **Embedders must call `start_device_player(mini)` before speaking** (see Fixed); maxim-pulse ships that change
  first, and 1.3.4 does not publish before it (mechanization backlog M79).

<!-- changelog.d/1264-api-run-home-dir.changed.md -->
- **`maxim.run(home_dir=...)` keeps its loop state under that home** (#1264, D15): `<home_dir>/runtime_state/<agent>/`
  rather than the data home's; `maxim --clear-memory runtime_state --home-dir <home_dir>` clears it.

<!-- changelog.d/1264-runtime-state-dir.changed.md -->
- **Loop state files now live under `<data home>/runtime_state/`** (#1264): `<data home>/runtime_state/<agent>/`
  (`MAXIM_DATA_HOME`, else `~/.maxim`), not the working directory's `data/agents/<agent>/runtime/`.
  A sim (`--sim`, the orchestrator's AUT and narrator, the `spawn_sub_simulation` tool), the interactive sim and the
  Minecraft harness keep theirs in their own sandbox through the new `run_agentic_loop(state_home=...)`.
  `--clear-memory` clears the folder in the data home, and in a home named with `--home-dir`. Old files under
  `data/` are not migrated.

<!-- changelog.d/1315-item1-advisor.changed.md -->
- **The offline latch no longer reads the environment variables it sets** (#1315 item 1): `maxim._offline.engage()` writes `MAXIM_OFFLINE`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY` and `YOLO_OFFLINE` without reading their previous values. That keeps the observer's environment read set pinned. Nothing outside Maxim's own test harness relied on the old read.
- **`_LlamaCppBackend` builds its `Llama` arguments through the new shared `llama_backend.llama_kwargs()`**, which the observer's backend also uses; the arguments it passes are unchanged.

<!-- changelog.d/1315-item3-tool-policy.changed.md -->
- **Dispatch checks the tool it runs, and a refusal is typed and teaches nothing** (#1315 item 3).
  - The executor looks the tool up once, checks that object against the policy's permissions, its effect ceiling
    (`Effect`, ANDed with the offline ceiling while the offline latch is engaged) and any pin, then runs that same
    object.
  - Every gate refusal carries a `ToolErrorKind` (`not_registered`, `inactive_scene`, `policy_ceiling`,
    `policy_permissions`, `policy_pin`, `mode`, `offline`) and `metadata["refusal_layer"]`.
  - A gate refusal is booked to the model's carryover, the recent outcomes and the autonomy audit log, but no longer
    to NAc, goal credit, cluster reward or the plan bridge. The `tools.allow` / `tools.deny` denials, unregistered
    names and inactive scene tools used to book a negative outcome. Unregistered and inactive-scene calls no longer
    reach the pain detector.
  - `record_outcome` takes a required `refused=`. The parallel batch now writes an autonomy audit entry per executed
    action.
  - A tool body that returns a gate kind is re-typed `external_failure` (only the executor's own gates produce
    one), and `Tool.run` re-raises an `OfflineRefusal` so the executor can map it to `offline`.
  - `FearGatedExecutor` and `AnticipatoryPainExecutor` pass a call the gates will refuse straight through
    (`Executor.refuses`): no fear review and no anticipated pain for a call that cannot run.
  - A refused call through `execute_and_learn` is still remembered as an episode (no credit).
  - `SpawnSubSimulationTool` builds its child from the dispatching executor's policy, and refuses outside a dispatch.
  - `auto_sense` runs an auto-fire tool, or `sense`, only when the executor's gates would.

<!-- changelog.d/1315-step0a-lazy-inits.changed.md -->
- **Importing one Maxim module no longer imports its whole package, and `profiles.yml` is read on first use, not at
  import** (#1315 step 0a, V9; design: `docs/plans/atonia_gate_approach_notes.md` §1A.1).
  - `maxim.runtime`, `maxim.agents`, `maxim.tools` and `maxim.utils` resolve their public names on first access
    (PEP 562). `import maxim.runtime.executor` now loads about 130 modules instead of about 830. `from maxim.runtime
    import X` and every other public name keep working. One break: reaching a submodule as an attribute of a
    package you only imported (`import maxim.runtime` then `maxim.runtime.executor.X`) now raises
    `AttributeError`. Import the submodule itself (`import maxim.runtime.executor`).
  - `~/.config/maxim/profiles.yml` is merged when a profile is first looked up, not when `models/language/config.py`
    is imported. A malformed file still raises `ConfigurationError`, now on every lookup instead of once at import,
    so a caller that swallows the first error cannot silently lose your profiles for the rest of the run. Every run
    still refuses it up front, before choosing a model: every `maxim` run mode stops with `UserProfilesInvalid`,
    naming the file and the fix (exit 2; `maxim roy` records it as a priming abort and exits 1), and the API and
    `create` raise it. Bare `maxim` stops before its menu: run `maxim doctor` directly. The repair commands
    (`maxim doctor`, `config`, `model`, ...) still run, and `maxim doctor` now reports the bad file instead of
    crashing.
  - New profile accessors: `get_profile`, `iter_profiles` and `profile_aliases` in `maxim.models.language.config`,
    and `maxim.models.download.llm_models()`. `maxim.models.LLM_MODELS` stays importable and now includes your
    `profiles.yml` downloads. Every internal reader moved to these. `maxim --list-models` output is unchanged.
  - An executor built without a pain bridge no longer imports `maxim.simulation` on every dispatch.

<!-- changelog.d/1344-reap-ui-llm-cli.changed.md -->
- **`maxim llm reap`'s operator side now lives in `runtime/llm_cli.py`** (#1344 PR 3b follow-up): the report, the
  terminal gate and the typed-pid prompt moved there. `runtime/llm_spawn_record.py` keeps the records, the identity
  and listener checks and the kill. The command behaves the same.

<!-- changelog.d/1610-leader-services-one-owner.changed.md -->
- **Only the `maxim` CLI leader starts a leader's proxy and cloudflared tunnel** (#1610, owner decisions
  2026-11-09). `maxim serve` (the console) and Python-API processes (`maxim.create`, `api.run`, research) on a
  leader used to start them, with the leader heartbeat, after a fresh LLM spawn, and no longer do. They share the
  proxy a running `maxim` leader holds; the console still runs its own health sampling. On a leader box, run `maxim`
  to bring the leader up.

<!-- changelog.d/1689-no-pre-model-shortcut.changed.md -->
- **Short questions reach the model** (#1689): the planning path no longer answers time, date, identity, greeting,
  "how are you" or simple-maths questions of 8 words or fewer with a canned reply before calling the model. The
  keyword match dropped real requests ("hi, can you look to your left" got "Hello! How can I help you?"), answered
  the wrong question ("what time is it in Tokyo" got the local time), bypassed persona and memory, and the canned
  reply was booked to NAc and the causal links as a `plan:direct_answer` decision. That applied to robot speech as
  well as typed input. The matcher is deleted (`generate_simple_answer`, `matches_phrase`, `normalize_phrases`), so
  a fallback reply never keyword-answers either. A request with no tool prompt (`ANSWER_ONLY`) now gives the model the
  date and time, which the tool-aware prompt already did.

<!-- changelog.d/1719-damage-refused-contract.changed.md -->
- **`SpecModulator.apply_damage` raises instead of returning on a part with no sub-sensors** (#1719): a direct
  caller that read the old `1.0` now gets `maxim.exceptions.DamageRefused` (also a `ValueError`; `.modulator`
  names the part). To migrate, check `bool(part.vital_metrics)` before calling, or catch `DamageRefused` and
  report it; do not turn it back into a default integrity.

<!-- changelog.d/m83-changelog-fragments.changed.md -->
- **CHANGELOG entries are now one file per change, in `changelog.d/`** (M83 step 3). A `src/` change adds
  `changelog.d/<slug>.<kind>.md` instead of a line under `[Unreleased]`, which was the file parallel PRs conflicted
  on most; the release PR folds them in with `scripts/changelog_fragments.py assemble`. One check,
  `changelog_fragments.py check`, replaces `lint_unreleased_on_src_change.py` and `lint_unreleased_declared.py`, now
  covers every path under `src/` rather than only `.py` files, and refuses a fragment deleted, renamed or copied
  outside a release. The release workflow also refuses a fragment left at the tagged commit. Format:
  `changelog.d/README.md`.

<!-- changelog.d/orch-s11-stall-clock.changed.md -->
- **The simulation stall detector is its own module, with an injectable clock** (orchestrator §11 slice; for #1259
  and #1488): `simulation/stall_detector.py::StallDetector` replaces the closure nested in `start_simulation_mode`,
  behaviour unchanged (the orchestrator characterization golden is byte-identical). Every "now" it reads, its idle
  timers and the ages of in-flight LLM calls, goes through `StallDetector.CLOCK`; `stall_threshold.stall_suppression`
  and the call registry's readers take an optional `now` for that. Its suppression failure now reports under the site
  `stall_detector.py:StallDetector._suppressed:stall_suppression`.

### Removed

- `MaximAgent.wire_communication` (public in 1.3.3; [#1466](https://github.com/dennys246/Maxim/issues/1466)): it stored
  a gateway nothing read, and with a `nac` it crashed on the deleted communication bridge until #1436.

<!-- changelog.d/1344-bounded-stop-pr3a.removed.md -->
- **`kill_stale_llm_servers` and `find_stale_llm_servers` are removed** from `maxim.runtime.local_server_spawner`, and `spawned_server_pid` from `maxim.runtime.llm_server` ([#1344](https://github.com/dennys246/Maxim/issues/1344), bounded stop PR 3a): they killed every llama-cpp-server of the user on any port, a busy leader's included. Nothing replaces them. The wrong-model error now names the server's pid instead of advising `pkill -f llama_cpp.server`.

<!-- changelog.d/system-cloudflared-dir.removed.md -->
- **`maxim.tunnel.daemon_spawner.SYSTEM_CONFIG_PATH`**: it was fixed at import and ignored
  `MAXIM_CLOUDFLARED_SYSTEM_DIR`. Call `resolve_config_path()`, or `maxim.utils.paths.cloudflared_system_dir()` for
  the directory, instead.

### Fixed

- **Talk can recall what you told it in an earlier session, when your question shares a word with it** (#1444, #1163, #1064, #1447; found by maxim-pulse on a
  real Reachy: "My name is Denny and my favourite colour is green", a restart, then "What is Denny's favorite
  color?" got "I do not have information"). Six defects composed into that one symptom, and each alone fixed
  nothing:
  - **Your words were never memorized.** Loop §3 alone published them to memory, and Talk never reached it (a
    proposal was always pending), so in a measured session 0 of 4 utterances were stored. What a person says is now
    published once, as it arrives, on every channel (Talk, the CLI, voice and the robot, whose capture manager
    skipped the old path): `runtime/loop_perception.py::take_user_input`. Replies the loop makes itself (an
    auto-approved confirmation, a sim-resolved one, a timeout retry) are not memorized as someone's words.
  - **A recalled memory showed only its tool.** What an episode heard now renders, framed as untrusted content
    (recalled text replayed into later prompts is a stored prompt-injection channel), bounded.
  - **Stored tool results were their Python repr.** `hippocampus.json` is now `_format_version` 1.1 and stores a
    result as data; 1.0 files load, their reprs parsed (never evaluated).
  - **Recall ignored your question** and ranked on a field no capture writes. One tokenizer now keys text recall in
    every memory store (Hippocampus, NAc, ATL), the ranker scores what captures write and returns nothing unrelated,
    and recall cues on what you just said. Keys are computed once per record, so a large store stays fast.
  - **The first question after a restart was never recalled for** (the reflection gate rejected an empty working
    memory): an addressed input is now always enriched for recall, on every channel. Reflexes and multi-cycle
    deliberation keep the gate.
  - **No prompt section carries a partial untrusted-content frame**, wherever its text was cut, every `LLMRouter`
    call neutralizes a stray frame marker, and a person's own text can no longer open or close one.

  - **It lasts past compression** (#1137, owner decision 2026-10-25: a release condition for the recall claim). A
    compressed memory used to keep only that the episode had user input, so a fact the user stated was gone once
    its record aged (about 3 days for a user's words). A compressed memory now keeps what the episode heard
    (bounded, rendered framed like any recalled words) and the episode's active goal, which compression also lost.
    `hippocampus.json` is now `_format_version` 1.2; older files load, their compressed records keeping neither.

  The agent bus now re-raises a memory capture-contract break to the publisher, after every handler ran. Ledger: T1-16 (carried memory in recall, Exp 63) is STALE until it is re-run on the new ranker.
- **An Angular Gyrus recall by `MathCategory` found nothing** (#1153). The store keys a record by the category's
  name, and `recall(category=MathCategory.PATTERN)` looked up a key built from the enum itself, so every enum-keyed
  recall came back empty (its one enum caller, MemoryAgent's knowledge fallback, is Dormant), and so did a
  lower-case name, which the `math` tool passes straight from the model. Storing and recalling now follow one
  category contract: the enum or its name in any case, blank for none (no filter on recall, the PATTERN default on
  store), and an unknown name is an error the tool returns to the model. The tool used to store an unknown category
  as PATTERN while recalling it found nothing.

- **`maxim --tts` speaks, or refuses at start** ([#1437](https://github.com/dennys246/Maxim/issues/1437), found by
  maxim-pulse's device review). The CLI built a voice for `--tts`, logged "TTS enabled", and wired no speaker, so it
  never spoke; the robot runtime had its own copy keyed on `MAXIM_TTS_ENABLED`. Both now go through one builder,
  `utils.response_output.build_speech_output`: `--tts` or `MAXIM_TTS_ENABLED` turns speech on for either path (the
  robot now hears `--tts`/`--tts-model`); the CLI speaks through local speakers, a robot through its device sink.
  A request that cannot play refuses at start with a typed `SpeechOutputUnavailable` naming the fix (download the
  voice, or `pip install 'pymaxim[tts]'`), and "enabled" is logged only for a path that can play. The run then stops
  with that fix and exit code 2, on the CLI and on the robot. On a robot, speech is resolved before the robot moves
  and before the agentic runtime starts, so a refusal is not downgraded to a warning. The voice is loaded at start
  (a corrupt model refuses there, not at the first sentence), and local speakers are checked whenever speech will
  play on them (`MAXIM_TTS_LOCAL`, or a robot run with no SDK handle). `--tts-model` now defaults to
  `MAXIM_TTS_MODEL`, then the default voice. `LocalSpeaker` reports availability truthfully (a missing PortAudio
  library, no sound server or no output device is "unavailable", not a crash), and `optional_dependency_available`
  treats a package that is installed but cannot load on this machine as unavailable: an import raising `OSError`,
  or the package's own exception (`sounddevice` raises its `PortAudioError` from import on Ubuntu 26 when no
  PulseAudio server answers); the rule is `optional_deps.import_refused`, and any other import error stays loud.
  The `tts` extra now includes `sounddevice` (on Linux it needs the PortAudio library, `apt install libportaudio2`,
  and a running sound server), and the leader's install probe for the `audio` extra checks
  `faster_whisper`, the extra's own package, instead of `sounddevice`.

- **Reachy safety: no non-finite, out-of-range-duration or instant command reaches a motor**
  ([#1496](https://github.com/dennys246/Maxim/issues/1496), a 1.3.4 exit item). A NaN or infinite `head_yaw` in a body
  YAML commanded a 160° body swing in 1 s, because every `max(-L, min(L, x))` clamp on the motion path turned NaN
  into a full-range move. The same reached the motors from LLM tool arguments (`"nan"`), from NaN in
  `default_poses.json`, and from a NaN readback composed into the head target. Durations were unbounded, and
  antennas and the SDK `look_at` moved instantly on a duration of 0. Now:
  - one set of validators in `maxim.hardware.controller` runs at entry (`MotionTarget`/`PixelTarget`, Selfy, the
    tools) and at every command clamp (`clamp_finite`), and one Reachy last mile
    (`hardware/reachy/controller.py::check_sdk_command`) runs immediately before each SDK call;
  - durations lie in [0.1 s, 10 s]: an explicit one outside is refused, a default or derived one is lifted into range;
  - antennas always interpolate and clamp to ±90° (provisional, until the hand-measured range);
  - the `cartoon` interpolation, which overshoots its target by 10%, is refused;
  - a refusal raises the new `maxim.exceptions.MotionRefused` (a `HardwareError` and a `ValueError`). Tools return it to the model as an
    error, never as a default motion (a garbage `turn_around` angle used to become a 90° turn);
  - a bad orient delta in a body YAML (non-finite, or over ±90°) makes the robot run bodiless with one ERROR;
  - an unknown or unparseable pose name is an error, not a move to the default pose;
  - `sync_head_position()` returns a `SyncResult` (`OK`, `FAILED` or `NON_FINITE`; only `OK` is truthy), and never
    writes a non-finite readback into the head mirror. The motor worker skips its blind reset from a non-finite pose,
    and a refused motion no longer counts as a lost connection;
  - `scripts/lint_motion_safety.py` (in CI) bans the clamp idiom on the motion path and raw SDK motion outside the
    sanctioned dispatch points, across `src/` and `scripts/`.

  Over the WS transport the robot never reports a non-finite pose (the daemon sends `null` and the client drops the
  message), so the present-pose check is defence in depth. Still open on the real robot, as 1.3.4 exit item
  [#1499](https://github.com/dennys246/Maxim/issues/1499): the neck can sweep through about 180° in the middle of a
  move that combines a large body turn with a head turn.

- **Web search no longer fetches outside `maxim.utils.http`, and a broken search is reported as broken.**
  `tools/internet_search.py::_search_duckduckgo_lite` used its own urllib3 pool whenever urllib3 was importable. That pool
  skipped the 2 MB download cap (#825), the caller's timeout and the proxy settings. Its blanket except also turned every
  failure into an empty result, so the agent heard "nothing matched". It now fetches through `fetch_url`, and it raises on
  any status other than 200, including the HTTP 202 bot-challenge page DuckDuckGo serves to scripted queries. The
  existing failure path then reports the failure, so `internet_search` returns `success=False` there instead of an empty
  success. The pool's one retry is gone, and a redirect is now a failure rather than followed. The scraper also unwraps
  DuckDuckGo's `//duckduckgo.com/l/?uddg=` result links before filtering out DuckDuckGo's own links. It used to drop
  them, so a normal results page read as "nothing matched". A new lint, `scripts/lint_http_surface.py` (CI lint job), keeps every
  HTTP client library (urllib3, requests, httpx, httpcore, aiohttp, http.client, urllib.request, in any import
  spelling) inside `utils/http.py`. It also pins raw socket dials per file and registers the SDKs that egress on
  their own.

- **Experiment harness follow-ups** ([#1038](https://github.com/dennys246/Maxim/issues/1038),
  [#1024](https://github.com/dennys246/Maxim/issues/1024)).
  - R3's report treats a second clean row for one (arm, seed) as INCOMPLETE and names it, as Exp 60/61/62 do. It used
    to count both, so a campaign restarted without `--resume` could read COMPLETE.
  - Exp 57's rows carry `ts` = the start of their unit (the cohort-rung), so the record's min `ts` is the run's
    start, as Exp 49 stamps a trial's start. Before, `ts` was the time each row was written.
  - Documented: `_provenance.append_refusal` refuses a run whose code tree is `unknown`, even for a fresh file, and
    campaign ids must be letters, digits, `-` or `_` (`safe_campaign_id`).
- **The O19 harness's signal windows** ([#1031](https://github.com/dennys246/Maxim/issues/1031)).
  - Its SIGTERM/SIGHUP handlers are installed before the marker push.
  - A signal during the push exits 2 with no attempt declared (the local tag is deleted) when the marker did not reach
    origin, and exits 1 (aborted) when it did. Preflight and mock runs exit 2.
  - Every exit path removes the attempt's temp home.
  - A row write blocks those signals, so a phase's row is never lost or torn.
  - `stop_sim` escalates to SIGKILL on a second signal.
  - The model and memory-strategy probes run under the first phase's exact sim environment.
- **`lint_claude_md_invariants.py` resolves every `path.py::symbol` citation** in CLAUDE.md and `docs/agents/` by AST
  ([#1121](https://github.com/dennys246/Maxim/issues/1121)).
  - A symbol must be a def or class, or a module- or class-body binding, in the cited file. A dotted `Class.method`
    must be inside that class.
  - An exact path is judged alone.
  - A symbol moved by a refactor now fails CI's lint job. Five briefs' `report.py::…` citations now name
    `simulation/report.py`.

- **Fail loud on LLM readiness** ([#1338](https://github.com/dennys246/Maxim/issues/1338); advisor-mode item 6, O8).
  Silent paths made a process with no working LLM look alive (the two stable-surface breaks are under Changed):
  - **`LLMRouter.generate(prompt, *, system=None, max_tokens=256, temperature=None) -> str`** is new: plain-text
    completion over the same dispatch as `generate_json`, raising `ModelInferenceError` on a failure or no text, never a
    stub. `AgentPool` called a `.generate` no router had (the `AttributeError` was swallowed into the stub), and
    `create.router`'s docstring promised it. `ToolPainBridge`'s Reflexion path calls the same method, but no production
    builder passes it an LLM yet, so that path stays unwired (a follow-up).
  - **`AgentPool.run_turn` reports an LLM failure.** A router call that raised or returned no text was logged at DEBUG
    and answered with the persona stub as a successful response; it now comes back as a `TurnResult` with `error` set,
    the new `error_type` field naming the class (`"ModelInferenceError"`) and `response` None (`run_turn` still never
    raises). An agent with no personality (`create.agent`'s default) now gets an LLM turn instead of a silent `None`.
  - **CLI server mode reports NOT READY** when the LLM router does not start, its init fails, or `wait_ready` returns
    False after 180 s, instead of printing "LLM server ready". Behind a LeaderProxy (a leader) it stays up so peers can
    recover it (`maxim peer llm <model>`, `maxim peer update`) and `/v1/debug/ping` carries a new `server_llm` field
    (`{"ready": false, "reason": ...}`, beside the live `llm_ready` probe); with no LeaderProxy it exits `1`. The
    spawned server is stopped on every exit (a refusal's `2` included), and a failed stop is logged. Server mode moved
    to `cli.py::_run_server_mode` (rule T).
- **Benchmark verdicts no longer pass or fail without checking anything**
  ([#1391](https://github.com/dennys246/Maxim/issues/1391), [#1392](https://github.com/dennys246/Maxim/issues/1392),
  [#1394](https://github.com/dennys246/Maxim/issues/1394), [#1395](https://github.com/dennys246/Maxim/issues/1395)).
  - **`pipeline_continued` passed on ANY action once its tag was emitted** (vacuous in `quick_check` and about ten
    scenarios). It now requires an action whose timestamp is later than the tag's delivery time:
    `ScenarioSource.tag_times` on the CLI path; a new `sent_at` on each campaign delivery record, read into
    `ExperimentResult.delivered_tag_times`, on the benchmark path. A run that reported no delivery time fails it.
  - **The CLI scenario path judged every bio expectation against an empty snapshot,** so they always failed. The CLI
    path and the benchmark now validate through ONE seam, `simulation/validation.py::validate_finished_run`, which
    takes the snapshot and tool stats from the live run when the caller does not carry them (D43). The CLI's
    validate-and-report block moved out of `cli.py::_main_impl` into `_report_scenario_validation` (rule T). Not yet covered: the fixture campaigns' own checks and the CLI path's missing PainDetector (#1489).
  - `pipeline_continued` no longer counts a synthetic record (the `_llm_unavailable` stall marker,
    `_deliberation_noop`) as an action. `ExperimentResult.delivered_tags` is now derived from
    `delivered_tag_times`, so the two cannot drift.
  - **Six scenarios named `tool: RespondTool`** where `action_taken` matches the registered name `respond`, so those
    expectations could never pass. They are fixed, and scenario loading now refuses an expectation `tool:` that is not
    a registered tool name. A per-embodiment entity tool is allowed with `entity_tool: true` (owner decision
    2026-10-26). The scenario generator's prompt now teaches the registered names, and it drops an expectation whose
    tool would be refused instead of losing the whole scenario.
  - **An unknown threshold operator (`pas:`) or an empty threshold counted as applied while checking nothing.**
    Loading now refuses it, naming the file and the metric. The accepted operators and the comparisons the benchmark
    applies are one table, `scenario_source.py::THRESHOLD_OPERATORS`.

- **An unreadable `~/.config/maxim` is one typed error, not a traceback** ([#1403](https://github.com/dennys246/Maxim/issues/1403)).
  With the config dir at mode 000, every `maxim` command (even `--help`) died with a raw `PermissionError` traceback
  from the `profiles.yml` probe at `models.language` import. On Python 3.14 the same state was silent: `Path.is_file`
  returned False, so the operator's `config.json`, `profiles.yml`, `peer.yml`, `mesh.yml` and `hive.json` were read
  as absent (a peer detected as solo; the Oasis registry read as empty; `resolve_setting` fell back to defaults, so
  the console dropped the operator's `tools.deny`). Every read probe of those files on the startup and loader path
  now goes through `utils/paths.py::config_file_present`, which raises `maxim.exceptions.ConfigDirUnreadable` (a
  `ConfigurationError`) naming the directory that blocks access and, for a permission error, `chmod 700 <dir>`.
  `cli.main` renders it as one line and exits 2 (other errors keep their traceback); role detection and
  `resolve_setting` re-raise it instead of falling past it. The remaining writers and setup-wizard probes of the
  same dir are follow-up work.

- **`ensure_key` / `ensure_console_token` never overwrite a key file they cannot read**
  ([#1402](https://github.com/dennys246/Maxim/issues/1402)). They read through the lenient readers, which return None
  for a missing file and for an unusable one alike (mode 000, a directory, non-UTF-8, oversized), then wrote a new key
  over it: a silent rotation that 401'd every peer or device with nothing naming why. All three key ensures (mesh key,
  console token, and `ensure_local_server_key`'s spawn key) now go through one helper: a key is generated only for a
  missing or empty file (an empty file is unlinked first, so the new key is never written over its old mode), under
  the key's lock with a re-read inside it, and rotations take the same lock. Anything else raises the new key-neutral
  `maxim.exceptions.KeyFileUnusable` (`.path`, `.reason`, `.fix_hint`; `LeaderKeyError` and `LocalServerKeyError` now
  subclass it). In-repo callers present it: `maxim tunnel setup` and `maxim tunnel key rotate` print it and exit 1;
  `maxim serve`, `--show-token` and `--rotate-token` print it and exit 2 before building the app; `/api/pair/claim`
  answers **503** (reason only, path in the device log) and the spoken code is consumed. `device_console_handoff`
  raises it to the device bootstrap, which must now present it (maxim-pulse `apps/reachy`). The fix hint never
  suggests a rotation, which would keep the unusable mode. `maxim tunnel setup` no longer prints any part of the key (CodeQL py/clear-text-logging-sensitive-data): it names the key file and `maxim tunnel key show`.

- **Inbound comms reach the robot at last** ([#1466](https://github.com/dennys246/Maxim/issues/1466), corrected):
  every comms HTTP endpoint (`/api/twilio/sms`, `/api/twilio/voice`, `/api/command`, `/api/status`, `/api/goals`) answered 422 since
  `comms/api.py` was written, because a postponed `request: Request` annotation could not be resolved, so no inbound
  SMS ever reached the bus. Fixed; tests drive the real routes (webhook SMS → `TwilioChannel.receive_sms` →
  `CommunicationGateway.receive_inbound` → the bus; a forged Twilio signature and a wrong API token are refused). The
  `comms` extra now includes `python-multipart`, which the webhooks need to parse form bodies.
- **Dead comms code removed** (#1466): inbound comms are pushed by webhook, never polled. The headless loop's "poll" read a never-assigned `_gateway` and
  called a `gateway.poll()` that does not exist (assigning `_gateway` would have swallowed an `AttributeError` every
  0.5 s), and `MaximAgent.wire_communication` stored a gateway nothing read; both are deleted, with its call sites in
  `agentic_runtime.py` and `cli.py`.

- **A run that stops on an error exits non-zero, with one exit-code table** ([#1468](https://github.com/dennys246/Maxim/issues/1468);
  owner decisions 2026-10-26). `maxim`'s run loop (robot `--mode` runs and `--mode agentic`, scenario sims included)
  logged `❌ Maxim stopped` and returned 0, so a supervisor reading the exit code (systemd, maxim-pulse's app, CI,
  `scripts/exp49/run_trials.py`) saw a clean stop; since #1436 a missing robot module failing at import took the same
  path. Now: an unexpected exception exits `1`; a typed backend error (`BackendError`) or a security refusal
  (`LeaderRefusal`) reaches `cli.main`, which prints its fix hint or reason and exits `2` (the loop's catch-all used to
  absorb both, against `LeaderRefusal`'s own rule that a broad handler re-raises it); Ctrl+C exits `130` wherever it
  lands (it was `0` inside a run, `130` outside). A failure the runtime absorbs and keeps running through still exits
  `0`. `docs/user/cli-reference.md` lists the codes. The loop's teardown moved to `cli.py::_end_robot_run`, its
  error-to-code mapping to `cli.py::_run_stopped_on`.
- **The post-sim `/new` prompt no longer promises that memory carries over**
  ([#1454](https://github.com/dennys246/Maxim/issues/1454), interim). The re-entered run builds a fresh agent under
  test, so its learning did not reach the next run; only the narrator's memory does. The prompt (both the panel and
  the raw-mode reader) and `docs/user/simulation.md` now say so. The 1.3.5 `/new` slice makes the learning carry
  (owner decision 2026-10-26) and restores the promise with it.
- **The robot hears again** ([#1436](https://github.com/dennys246/Maxim/issues/1436), found by maxim-pulse's device
  review). Since `db274547` (2026-04-03) deleted a re-export shim, the robot's transcription start and the audio
  writer imported it lazily, so every robot session ran with no voice input behind one warning. Both now import
  `maxim.inference.transcribe_audio` at module top level, so a missing module fails at import. Voice input that cannot
  start says so with ONE ERROR (`Voice input is OFF: ...`): a missing `audio` extra names `pip install
  'pymaxim[audio]'` (probed without importing faster-whisper into the parent), and a transcriber that dies after
  spawn is reported once by the audio writer, which then stops queueing chunks nobody will read. The transcription
  start moved out of `MediaLoopMixin.live` (566 → 425 lines); the transcriber runs in its own process group (a
  terminal Ctrl-C no longer stops it ahead of the parent; it exits when its parent dies), and each run keeps its chunks in
  `audio/chunks/<run_id>/` (a shared directory fed an earlier session's leftover audio to the next one). Verified with
  fakes and a real spawned child that fails to load its model; the on-robot check is R2's reachy cell.
- **A new CI lint, `scripts/lint_dead_imports.py`** (Added), resolves every `maxim` import in `src/` and `scripts/`, at any
  depth (lazy, `TYPE_CHECKING`, class body), against the tree: the module and the imported name must exist. It found
  seven more dead imports, all fixed: `MaximAgent.wire_communication` (since removed, #1466) imported the deleted communication bridge, so
  with comms enabled (`MAXIM_COMMS_ENABLED`) the robot's agentic runtime failed to start behind one warning; the
  deleted protocol system's start-up block in `agentic_runtime.py` failed on every run; a `TYPE_CHECKING` import in
  `default_network/behaviors` named a moved class. Two scripts that could no longer run were deleted:
  `scripts/rtsp_bridge.py` (its bridge was removed in 1.0) and `scripts/behavioral_convergence_exp2.py` (Exp 2's
  recorded result describes fe1124b9, where it was re-run on 2026-10-25: 13/13). Added:
  `utils.optional_deps.optional_dependency_installed`, a spec-only probe, and `utils.audio.run_in_own_process_group`.
- **The Reachy speaker tells the truth, at the right speed and scale** ([#1435](https://github.com/dennys246/Maxim/issues/1435),
  found by maxim-pulse on a real Reachy). Nothing in maxim started the SDK's player, so every robot utterance and
  the spoken pairing code were dropped while the sink reported success; Piper's 22,050 Hz played at 73% speed on the
  16,000 Hz device; and the runtime voice's own resample hard-clipped (int16 scale on a float32 device).
  - New lifecycle calls in `maxim.utils.audio`: `start_device_player(mini)` disables the head wobbler FIRST, then
    starts the player once and records it; `stop_device_player(mini)` stops it last. The embodied runtime calls
    them at media start, at media close and after a soft reconnect. **A bare-SDK embedder (pulse's announcer
    bootstrap) must call them** before `make_device_speak_sink(mini)`; a sink whose player maxim did not start now
    refuses.
  - `push_audio_to_device` (and `ReachyAudioStream.push_sample`, `Maxim.push_audio_sample`) returns False with a
    WARNING when the player is not started or its audio is closed, and never reports the SDK's silent drop as
    played. On the LOCAL backend it normalizes to float32 in [-1, 1] and resamples to the device's
    `get_output_audio_samplerate()`. A WebRTC (off-robot) handle plays on the robot once the player was started and
    its send chain has been built, else on local speakers with one WARNING; an unknown media backend refuses. Known
    gap: the SDK never clears a WebRTC send chain, so a push after a mid-session peer drop still reports played.
  - Float audio outside [-1, 1], non-finite audio and integer dtypes other than int16 are refused, not guessed.
  - The `speak` tool reports `spoken` from what the speaker did, instead of always True; the pairing announcer logs
    (never the code) when its sink refuses.

<!-- changelog.d/1259-finish-ends-run.fixed.md -->
- **A narrator's `finish_simulation` now ends the simulation** (#1259): the tool sets the run's stop signal, as a
  campaign runner's finish does, so teardown starts at once. Before, the run waited out the 180 s percept-source
  grace while the stall detector nudged the finished narrator, each nudge a fresh narrator LLM call (a probe saw six).
  `FinishSimulationTool` takes the run's `stop_event` as a required keyword.
  The AUT's loop stops with the run too, at its next stop check: an AUT action not yet executed at the finish may
  never run and then earns no credit, as after a campaign runner's finish.

<!-- changelog.d/1264-state-paths-under-home.fixed.md -->
- **Each agent loop run keeps its own runtime-state file** (#1264): a sim's agent under test and its narrator (both
  `MaximAgent`, started in the same second) wrote one CWD-relative `state_<run_id>.json`, and the later write
  replaced the earlier. Each run now gets `state_<run_id>_<token>.json` with a random token. A run whose file
  already exists fails at start with `StatePathCollision` instead of overwriting it; any other failure to create
  the file is logged and the run goes on. Run ids are unchanged; characters a filename cannot hold become `_` in
  the filename only.

<!-- changelog.d/1344-bounded-stop-pr3a.fixed.md -->
- **A forced stop kills every LLM server and tunnel `maxim` started, and nothing it did not start** ([#1344](https://github.com/dennys246/Maxim/issues/1344), bounded stop PR 3a): a server is registered from its launch, so one killed during its readiness wait (up to 120 s) no longer survives as an orphan holding VRAM, and the cloudflared daemon `maxim` started now dies with it too. A `peer restart` stops every server this process started, including one a hot swap is still loading, and nothing else. When a busy server holds the port (a leader generating), `maxim` waits for it up to the spawn timeout (`MAXIM_AUTO_SPAWN_TIMEOUT_S`) and reuses it, instead of killing it from under the leader. A port held by anything it cannot reuse now refuses with the listener's pid: the CLI exits `2` with a hint and server mode goes NOT READY (the robot runtime and research warn and run without that model, as they do on any failed LLM start). **Behaviour change:** an orphan server from an earlier crash is no longer cleared automatically; stop the pid the refusal names.

<!-- changelog.d/1344-cli-signals.fixed.md -->
- **SIGTERM no longer kills a `maxim` run with nothing saved** ([#1344](https://github.com/dennys246/Maxim/issues/1344), bounded stop PR 2): the CLI now handles SIGINT and SIGTERM in one place, for every subcommand. Once a memory session is open, a signal asks the run to stop and save: `0`, or `4` in a simulation, a typed abort. Before any session it unwinds at once. A watchdog ends a stop that does not finish, killing the spawned LLM server, with the new exit code **`75`**; `MAXIM_SUPERVISOR_KILL_S` tells it when a supervisor will send SIGKILL. Robot runs, the post-sim prompt, server mode and the menu all wake on a stop now. A signal never hides a real failure of a non-sim command. **Behaviour changes:** `maxim serve` exits `0` after one signal instead of `143`; Ctrl+C during a menu sim ends the program rather than returning to the menu (`/cancel` still ends just the sim); after a SIGTERM a run can live up to 32 s while it saves.
- **`spawn_evidence` refuses an exit 0 without a known outcome** (#1344): a harness can no longer take a yielded or unknown run as evidence. Confirmed negative results (`failed`, `blocked`, `inconclusive`) still count.

<!-- changelog.d/1369-context-overflow-no-cooldown.fixed.md -->
- **A prompt too large for the model no longer takes a healthy self-hosted provider out of rotation** (#1369): a
  context-overflow refusal (the leader proxy's 413, or the 400 from llama-cpp-python, vLLM or the llama.cpp server)
  used to read as a provider failure and put the provider into cooldown, so the next, smaller prompt was refused
  too. It is now its own error, carrying the requested and window token counts. The router logs it as a WARNING,
  with those counts and the router's own n_ctx belief, does not cool the provider down, names it in the run
  report when the overflow was its last outcome, and tries the next provider.

<!-- changelog.d/1370-mid-stream-error-chunk.fixed.md -->
- **A self-hosted model's stream that ends in an error no longer comes back as a complete answer** (#1370): an
  error chunk in the middle of a stream (`data: {"error": …}`) used to be ignored, and the text streamed before it
  was returned as a successful completion. It now fails the call, so the router moves to the next provider, and the
  partial text is discarded. A stream chunk that is JSON but not an object now fails the same typed way, instead of
  escaping as a raw `AttributeError`.

<!-- changelog.d/1371-lane-key-on-entry.fixed.md -->
- **A rotated API key for a remote lane takes effect without a restart** (#1371): a lane's key also travelled
  through an internal environment variable (`MAXIM_LANE_<TIER>_API_KEY`, and `MAXIM_PLACEMENT_<KEY>_API_KEY` for a
  fallback placement) written with `setdefault`, so a value already there (an earlier build in the same process, or
  one inherited from a parent) beat a key rotated in config since. The resolved key now rides on the lane's provider
  entry, which the backends send. To override a lane's key from the environment, set
  `MAXIM_LANE_<TIER>_REMOTE_API_KEY`, as `maxim tunnel key export` prints; the old internal variable is ignored, with
  a one-time warning when it differs.

<!-- changelog.d/1396-asked-once-per-run.fixed.md -->
- A "no" (or a timeout) at the model-download prompt is remembered for the rest of that `maxim` run, so
  `--sim interactive` and `--auto-curate` no longer ask the same question twice (#1396). Each bare-`maxim` menu
  choice is its own run; the library, the console and every subcommand still ask every time.

<!-- changelog.d/1396-curate-asks-only-on-a-gap.fixed.md -->
- `maxim --sim … --auto-curate --llm X` asks about a missing model only once curation finds a coverage gap and
  will use it; with every category covered, nothing is built and nothing is asked (#1396).

<!-- changelog.d/1396-direct-routers-consent.fixed.md -->
- **A model you named that is not on disk now stops the run up front, and the sim, research, robot and ExecAgent
  routers ask before downloading** (#1396). `--llm X`, `--aut-model X`, research's model, and
  `maxim.run()`, `maxim.create.router()`, `maxim.imagine()`, `maxim.campaign()` and `maxim.research()` (each hands its
  model, `mistral-7b` by default, to the build) used to leave a run going on a router that refused every call when X
  was missing and not downloaded (the dual-LLM AUT quietly measured the shared model instead). Now the run refuses
  with `LocalModelUnavailable` before any router warms up, before the sim's sandbox is set up and before a
  `--aut-model` loads (on a GPU host the shared llama-cpp-server may already have been started); the CLI prints how
  to get the
  model (download it, grant downloads, fix an llm.json `model_path`, or place an unregistered model by hand) and
  exits 2. `LocalModelUnavailable` is a `BackendError` and also a `ConfigurationError`, so an existing
  `except ConfigurationError` around `maxim.run()` or `maxim.create.router()` still catches it.
  A model picked for you (no name given) falls back to a smaller model you have, or runs without the LLM; when
  `MAXIM_LLM_PROFILE` names the declined model, the run goes without the LLM. A router with a `--cloud-fallback`
  (or peer) tail keeps serving from it when its local model is missing, as before. The new router check asks at a
  terminal only on the main thread and never twice for a model declined in the same startup; the existing
  startup check inside the lane build still asks wherever stdin is a terminal. `maxim.run()`, `maxim.create`, the
  console's talk and server mode keep that startup check and its named-model refusal, without the new router
  check. The benchmark's paper writer never asks. The fallback search after a declined model is now handed the model
  the run asked for, not the one just declined. A model alias (`mistral-7b`) is resolved before that check, and
  `lane_decisions.jsonl` now records the `--llm` model as the profile handed to the build for CLI sims.

<!-- changelog.d/1396-foundry-curate-ask-to-download.fixed.md -->
- `maxim --foundry` and `--auto-curate` with `--llm` now ask before downloading a missing local model, as the
  agentic path does (#1396). Before, their router reached the backend's lazy load, which never prompts, so at a
  terminal the run fell back to templates without asking. Declined, or not at a terminal with no
  `--auto-download` grant, they say the model is not available and use the template fallback, with no warmup.

<!-- changelog.d/1408-server-key-followups.fixed.md -->
- **Doctor's VRAM check and the leader's `/v1/debug/vram` now know the running server's context window** (#1408):
  their n_ctx probe sent no key, so a keyed llama-cpp-server answered 401, and its command-line fallback never read
  `--n_ctx`, the flag Maxim spawns with. There is now one probe, used by both and by `maxim doctor`'s context-window
  check. It sends the key the server accepts and reads `--n_ctx`, `--ctx-size`, `-c` and vLLM's `max_model_len`.
- **A filesystem that cannot lock is reported as that, at once** (#1408): on NFS without a lock daemon, creating the
  local server key waited 30 s and then blamed "another process" for holding the lock, and a model download blamed
  another download. Both now say the filesystem cannot lock.
- **`maxim peer llm <model>` explains a refused hot swap** (#1408): when the leader's LLM server was not started by
  that leader process, the swap now answers 409 with the reason and the fix (restart with the new model) instead of
  a generic 500.

<!-- changelog.d/1438-bounded-stop-pr1b.fixed.md -->
- **A console stop now stops the work it waits for, within a budget** ([#1438](https://github.com/dennys246/Maxim/issues/1438)
  PR 1b, docs/plans/bounded_stop.md §5). A stop used to tell nothing to stop: it waited out a run (30 s), a campaign
  (60 s) and Talk (20 s), then ended the agent's session unbounded, past pulse's ~20 s kill.
  - New config `console.stop_budget_s` (default 15 s; `MAXIM_CONSOLE_STOP_BUDGET_S`; `build_app(stop_budget_s=)` for
    an embedder). `CONFIG_FORMAT_VERSION` is now 1.4.
  - The console's shutdown (and `maxim serve` on SIGINT/SIGTERM) makes a process stop request
    (`utils.cancellation.request_stop`): running agent loops end at their next tick, in-flight LLM calls through
    `LLMWorker` are abandoned within half a second, and backend retries stop (until a campaign's own tail re-arms
    them; PR 1c). Each wait takes a share of the budget, and a loop that ends this way saves every store and
    consolidates only within the budget. The request stops every loop and LLM worker in the process, not only the
    console's.
  - The request is cleared once the stop finished. If anything was still running at the budget (a campaign, a session
    end), it stays set, and a console started again in the same process refuses with `StopStillPending` rather than
    building loops that are born stopped. Restart the process to recover.
  - `MaximHandle.stop(deadline=)` bounds its waits and the agent's own end without stopping anything else in the
    process, and returns whether everything it waited for finished. It does NOT bound the session end of a Talk loop
    that owns the session, which only a process stop request bounds (#1536). `AgentInstance.shutdown` returns
    whether the session end was reached.
  - A simulation that ends because of a stop request reports `yielded`, a typed abort (exit 4), never a completed
    run, even when the stop lands after its last turn. Running campaigns themselves notice the stop in PR 1c.
  - `maxim serve` runs uvicorn through `console/server.py::_MaximServer`; uvicorn's own wait for open requests is
    bounded to a quarter of the budget (it was unbounded).

<!-- changelog.d/1438-bounded-stop-pr1c.fixed.md -->
- **A stopped simulation stops too** ([#1438](https://github.com/dennys246/Maxim/issues/1438) PR 1c,
  docs/plans/bounded_stop.md §5). PR 1b's process stop request ended a campaign's agent loop, but the rest of the
  simulation kept going: the narrator and DM looped on, a direct LLM call ran to its backend's timeout, and the sim's
  own reset re-armed the backend mid-stop.
  - A direct router call (the narrator, the DM, the roundup, research) is refused under a stop request and abandoned
    within about half a second when one lands mid-call; a Ctrl+C during the call now cancels it too. An `LLMWorker`
    call still abandons on the worker's own stop event, as before. `LLMRouter.generate` raises the new
    `LLMCallStopped` (a `ModelInferenceError`) for a stopped call, so a stop no longer reads as a model failure.
  - `reset_shutdown()` no longer re-arms the backend while a stop is requested.
  - `LLMRouter.wait_ready` returns False on a stop request instead of waiting out the model load.
  - The generative and DM runners stop at the next turn or encounter, never deliver or record a fallback turn or
    choice made from an abandoned call, and report `yielded`, which the run's finish context now reads as
    `yielded`, not `error`.
  - A simulation started under a stop request raises `StopStillPending` before building anything (its start
    provenance included), and again, releasing its serving registration, if the stop lands while the model loads.
  - A loop's session end under a stop keeps a reserve for whoever waits on it, so a slow end no longer overruns
    the console's stop. It persists whatever the bound, and a spent bound still flushes the session's own queued
    captures for 0.5 s. An exit with no stop keeps its whole bound.
  - A stopped sim's container is removed in the background. `run_provenance` / `serving_provenance` gain a
    `deadline=` that bounds every report-time wait and fails skipped checks closed (`unknown: stopped`,
    `model_changed_during_run` unknown); the sim's stop tail passes it.
  - A stopped sim's end fits inside the console's stop: it saves an early, partial report.json and action log
    (`provenance.stop_stage: "early"`) before any wait, bounds its waits for the agent and DM threads and the
    orchestrator's own shutdown by a share of the stop's deadline (an adopted agent's join no longer waits 300 s),
    saves the full report (`stop_stage: "late"`) only if time is left, skips the LLM roundup, and never shows the
    interactive post-sim prompt. A failed save never skips the shutdown and release that follow it. While the agent's
    loop is still ending its session, the end leaves its state alone: no tool lease restore (by the sim or by
    `MaximHandle`'s safety net), no pain-bridge unsubscribe, no imagination cleanup, no subsystem snapshot. With no stop, the end of a run is unchanged; its code moved to
    `simulation/sim_teardown.py`.

<!-- changelog.d/1451-held-input-replans-finish.fixed.md -->
- **An input the narrator receives while it is planning its finish is now read before the run ends** (#1451). The
  narrator plans one request at a time, so an operator message, a checkpoint or a nudge that arrives meanwhile waits
  for its next submit. When the answer it waited behind was `finish_simulation`, the run ended without the narrator
  reading it.
  - Such a finish is now set aside once. The narrator is told why, plans again with every held input in view, and
    that answer runs. If inputs arrive behind that second finish too, it runs, and one WARNING names the inputs it
    was not shown ("unread at finish"). A finish the tool refuses (below the run's turn floor) leaves the rule armed
    for the next one.
  - A plan request now shows the inputs it carries under `=== New Instructions ===`, as a follow-up already did.
  - A tool declares that it ends the run with the new `Tool.ends_run` attribute (`FinishSimulationTool` sets it).
  - A run that has stopped no longer submits a planning call. Until now the tick that set the stop could still send
    one, after the narrator's finish or an operator `/cancel`, and its answer never ran.

<!-- changelog.d/1476-teardown-jsonl.fixed.md -->
- **A sim's JSONL run log keeps what the run logs after shutdown** (#1476): to hide in-flight INFO lines from the
  terminal, the sim teardown raised the `maxim` logger to WARNING (#1588). That also cut the `MAXIM_LOG_FILE` JSONL, whose
  contract is DEBUG and up, for everything after shutdown, the final report and store saves included. It now raises
  every handler but the JSONL one (`utils/logging.py::quiet_console_handlers`: the console, a `log_file` and the
  leader's log buffer), so run logs also keep the INFO lines logged
  during shutdown.

<!-- changelog.d/1481-inbound-comms.fixed.md -->
- **A message sent to Maxim over SMS, voice or `POST /api/command` now reaches the model, framed as untrusted data**
  ([#1481](https://github.com/dennys246/Maxim/issues/1481); design: `docs/plans/inbound_comms_1481_approach.md`, four
  adversarial rounds). The comms stack published each message on the agent's bus, but the live loop never read that
  bus and the prompt builder never rendered comms, so a message was accepted, logged and never shown, and nothing said
  so.
  - The run's loop now holds `comms:*` messages in a bounded inbox (`runtime/loop_external.py`):
    - at most 20 held;
    - Twilio retries de-duplicated by `MessageSid`;
    - each sender shown as a per-session alias ("sender 1"): a phone number never reaches the live prompt or a log
      (the dormant `ExecAgent` path still would; #1519).
  - The next prompt the loop builds for another reason shows them in an `inbound_messages` section. Each message sits in
    its own untrusted-data frame, with the alias in the frame header, inside a token cap of about 10% of the context.
    The rule line says what the frames hold.
  - A message leaves the inbox only when a turn whose prompt showed it whole is acted on (dispatched). A timeout, an
    empty or fallback reply, a stale or discarded proposal, a dropped section or a failed submit all keep it held. A
    message shown in 3 turns without being acted on is evicted, with a WARNING.
  - Messages never trigger a turn by themselves yet.
  - **`POST /api/command` text is shown as outside data, never as an operator instruction**, even though it needs the
    API token (owner decision 2026-10-28).
  - `bootstrap.build_comms_stack` takes `agent=` (it raised nothing before and took `bus=`), so comms can only be
    wired to the bus the loop watches.
  - Working-memory thoughts still render stored comms text unframed: that is #1519.

<!-- changelog.d/1499-auto-yaw-reassert.fixed.md -->
- **The Reachy controller turns the daemon's automatic body yaw off again before every discrete move** (#1499 PR 3).
  The setting is daemon-wide and has no getter, so a second SDK client connecting mid-session could turn it back
  on, and the daemon would then rotate the body behind Maxim. `goto_target` and `goto_sleep` now re-assert it under
  the motion lock first; if the call fails, the move is refused (`reference`) and nothing moves until an assertion
  succeeds. The look-at tracking stream does not re-assert, which would cost about 10 SDK calls a second. The
  bundled `src/tests/basic_move.sh` no longer turns the setting back on for every client, and the motion lint now
  flags any `ReachyMini(` in `src/` or `scripts/` built without `automatic_body_yaw=False`.

<!-- changelog.d/1499-dn-pain-at-outcome.fixed.md -->
- **The Default Network and the pain bridge now book what a move did, when it did it** (#1499 PR 2b,
  [docs/plans/motion_path_model.md](docs/plans/motion_path_model.md) §5.6). Before, DN counted a move as done, and
  taught its gaze history, spatial map and attention network, the moment it was queued, so a refused or replaced move
  still taught "reachable". The pain bridge recorded a look-at's start at the same moment, so a queued move retired
  the one still running and that move's pain was booked against the wrong action.
  - DN's bookings run on DN's own tick from the move's final outcome (a new motion inbox), and they run while DN is
    inhibited and once more as it stops. `DNActionProposal.was_executed` and the action callbacks now arrive when the
    move finishes, and DN's current gaze position is where a move arrived, not where one is headed. Only a completed
    move or an IK failure teaches; `look_opposite` books the same way, and its `True` now means the move was issued.
  - DN's pacing does not change: the dwell and inhibition of return still start when a move is issued, for a move that
    later fails too (`GazeHistory.note_move_commanded`). A command that raised paces nothing, also as before.
  - A look-at's pain start is recorded when the move starts, inside the motion lock. A move replaced first records
    nothing. `record_action_complete(event_id=)` completes that event only, and the bridge's retire-and-install is
    one atomic step.
  - The automatic turn binds its own ticket, so its start is recorded behind any move in flight. A turn the
    controller refuses before its first SDK call now books nothing, and a look-at whose turn failed now reports
    the failure instead of success.
  - IK failures have their own outcome kind, `ik`, for the failures the client can see, whether the SDK raised or
    logged them: one path through the failure count, the mirror re-read, the bounds learner and recovery, and never
    a connection failure. It replaces DN's and `look_opposite`'s substring checks with a narrower match, so "like"
    or a port collision no longer counts. Plugins report `kind="ik"` themselves.
  - `move` answering "already at the requested pose" while that pose is still queued now returns the queued move's
    ticket, so a retry of a move about to fail no longer reads as done.
  - On the Reachy controller, nothing moves the robot after the live loop stops. The teardown used to drop the queue, which made the next move
    run synchronously while DN was still issuing them, and a body turn never went through the queue at all. The
    teardown now stops the loop, closes the queue and then sets the controller's stop latch
    (`RobotController.stop_motion()`, a no-op by default for plugins), which only a successful wake clears, as a
    sleep's does: a soft reconnect's connect no longer clears it. The wake word's wake carries the stop token too. A soft reconnect that finishes after the stop re-latches and wakes nothing: its wake is tied
    to the controller's stop generation, read before its last check (`RobotController.stop_token()` and
    `wake_up_unless_stopped_since()`, which plugins without a latch inherit as a plain wake), so a stop either shows in
    that check or refuses the wake, and a stop during the wake still cuts it. The sleep pose still runs,
    and a stop that fails is logged without costing the rest of the teardown. A command the motor worker takes as it
    stops does not run either.
  Queued moves still book no pain completion, as before: the completion clears the detector's target, which would
  end its movement-failure check, and it would add a positive NAc link per look-at.

<!-- changelog.d/1499-live-setup-window.fixed.md -->
- **A Reachy run that fails while starting now fences motion at once** (#1499 PR 3). If `live()` raised after opening
  its stop event but before its main loop (a leader refusal from the agentic runtime's start, a worker thread that
  would not start, an unwritable audio chunk directory), its teardown was skipped: the motor queue stayed open, the
  controller's stop latch never set, and the stop event stayed registered until the caller's shutdown, or for good
  when `live()` was called directly. The teardown now covers the whole setup and skips a worker thread that never
  started. A shutdown that fails behind such an error is logged, so the original error, a refusal's exit code
  included, still reaches the caller.

<!-- changelog.d/1499-motion-outcomes.fixed.md -->
- **A Reachy move's outcome now reaches the model, not just "queued"** (#1499 PR 2a,
  [docs/plans/motion_path_model.md](docs/plans/motion_path_model.md) §5.4–5.8). Before, a move that went through
  Selfy's motor queue was fire-and-forget: a refused move (too fast, an unreadable pose, a sweeping path) was reported
  to the model as success, a replaced or cleared command vanished without a word, and `act` slept the requested time
  while the controller had stretched the move.
  - A new `MotorQueue` resolves every command it removes: `superseded` when replaced, dropped as full, cleared or
    drained on a reconnect; `cancelled` when a stop closes the queue (`sleep`, the live teardown), and for every
    later command. Nothing queued behind a stop runs.
  - Selfy's queued-motion methods (`move`, `move_relative`, `look_at_image`, `goto_pose`, `center_vision`,
    `move_antenna`, `act`) return a two-stage `MotionTicket`: `accepted` when the checks pass and the first SDK call
    starts (or with the refusal), `completed` with the final `MotionOutcome`. `goto_pose` no longer sleeps, and `act`
    waits for each move to complete.
  - The tools wait for `accepted` (at most 20 s, then "not started: the motor is busy"; a cancel holds until the move
    is accepted, so it never runs behind that answer) and return the controller's reason (`rate`, `path`,
    `reference`, `limit`…) instead of "Motion command failed". A duration the model chose is `exact` and refused
    when too fast; an absent one is stretched. `track_target` and `novelty_track` no longer advertise a 0.3 s
    default, which models copied into every call.
  - `turn_around` returns a `MotionOutcome`, plans from the daemon's fresh body yaw (never the mirror), and refuses
    a turn that would end past ±160° (`limit`) instead of shrinking it; the automatic turn in `look_at` then looks
    with the head clamped and books nothing with the pain bridge, and the Default Network's own turn is no longer
    counted as executed. A move that never started no longer leaves Selfy's pose mirror at its target.
  - `move_antenna` goes through the controller: the motion lock, the fresh readback and the rate cap.
  - `SimulatedController` returns `MotionOutcome` from `goto_target`, `look_at_pixel`, `wake_up` and `goto_sleep`.
  - Controller plugins: `RobotController.read_body_yaw()` (optional override; the default needs `body_yaw` in
    `get_current_pose()`) and `mark_motion_accepted()` (call it before the first actuator command) are documented
    in docs/user/extension_api.md.

<!-- changelog.d/1499-motion-path.fixed.md -->
- **No too-fast, wrongly-referenced or mid-path-unsafe command reaches a Reachy motor** (#1499 PR 1; decisions
  MP1–MP12, [docs/plans/motion_path_model.md](docs/plans/motion_path_model.md)). The SDK moves the head the short way
  round the world rotation while the body follows its joint line, so a move whose endpoints are both legal could
  swing the neck through about 180° mid-way: from a turned body through `center_vision`, every SDK `look_at`, wake
  and sleep, and large turns. `ReachyMiniController` now:
  - reads its reference fresh from the daemon (`GET /api/state/full`) before every dispatch and between chunks, and
    refuses (`reference`) on a failed, malformed, torque-off, impossible or diverged read, with no `0.0` fallbacks;
  - caps the rate (180°/s average, 340°/s peak), stretching a default duration and refusing a too-fast explicit one;
  - samples the SDK's own path and splits a move that would sweep the neck (body, then neck yaw, then roll and
    pitch), checking every chunk before any moves, re-checking the pose between chunks, and stopping cleanly on an
    abort, an SDK timeout or a dropped chunk;
  - returns a `MotionOutcome` (truthy iff the move completed; `bool` stays accepted from plugins via `as_outcome`).
  `look_at` turns the head only. Wake and sleep re-centre a turned robot first and run the SDK's steps as clamped
  dispatches, so the sleep antennas stop at ±90° instead of the SDK's ±175°; sleep with torque already off returns
  ok without moving. After a sleep, new head and body moves are refused (and the robot reports not awake) until a
  wake succeeds, even across a reconnect; after a disconnect, until the next connect.
  `automatic_body_yaw: true` is now a config error. `move_head` delegates to the controller, and standalone callers
  must pass `motion_lock=`. The motor worker books the gaze and bounds learners only on a completed move. Not yet
  covered (#1499 PR 2): `move_antenna` still dispatches straight to the SDK (clamped, but with no rate cap or lock),
  and the tools do not yet mark model-chosen durations as explicit, so those are stretched rather than refused.

<!-- changelog.d/1522-no-hub-agent.fixed.md -->
- **An agent without a Hippocampus or a NAc no longer reports a corrupt memory hub** (#1522): the hub needs both, so
  an agent made with `remembers=False` or `learns=False` has none, by design. Its shutdown saves its stores itself;
  it gets no session-end decay or consolidation (#1366 tracks whether it should). The false "Failed to create
  MemoryHub" and "Corrupt memory_hub state" warnings are gone, and `on_corrupt="raise"` no longer refuses to build
  such an agent with `MemoryCorruptionError`. It also no longer reads the hub's own files (`ec.json`, `scn.json`):
  a bad `ec.json` beside a learns-only agent reset its NAc on every load.
- The Python API guide's `shutdown()` example now describes what shutdown saves, and in what order (#1521).

<!-- changelog.d/1536-handle-stop-bounds-talk.fixed.md -->
- **`MaximHandle.stop(deadline=)` now bounds the Talk loop's own session end** (#1536). An embedder stopping one handle
  makes no process-wide stop request. Until now, the Talk loop's full consolidation (sleep, replay, promotion, ATL/AG)
  ran past the embedder's deadline. The handle now gives each Talk loop it builds a bound that `stop()` sets, including
  for a loop still ending from `rest()` or a rebuild. The bound cuts only the consolidation steps: everything the
  session learned is still flushed and saved, and a campaign's session is untouched.

<!-- changelog.d/1538-aut-router-profile.fixed.md -->
- **A dual-LLM sim whose AUT router build fails no longer leaves the process on the AUT's model** (#1538). The
  build changed `MAXIM_LLM_PROFILE` to `--aut-model` and set it back only when it succeeded. After a failure,
  every later router build and `load_llm_config()` in the process, the `/new` re-entry's among them, served the AUT's
  model. `build_primary_router` now takes `profile=` and keeps it for the lanes it builds later, so the AUT build and
  `maxim.create.router(model=)` pass the model in and never change the process's profile, even while the build runs.

<!-- changelog.d/1541-stdin-reader-stops.fixed.md -->
- **A simulation's stdin reader now stops when the run ends** (#1541). The reader used to block in `input()` and
  exit only on `/cancel`, end of input or an interrupt. So a run that ended any other way (the narrator's finish, a
  campaign finish, `max_turns`, the hard abort) left it running, and in a process that ran several simulations it
  took the next line typed for a later run.
  - The line reader now polls a selectable stdin (a terminal, a pipe or a file, on POSIX) between checks of the run's
    stop, in `simulation/stdin_lines.py`.
  - Teardown joins it, with a bound, before the post-sim prompt reads stdin.
  - A stdin that cannot be polled (no file descriptor, or Windows) still blocks. Such a reader drops the line it
    reads after the stop, and teardown logs a warning that it did not stop.
  - On a piped or file stdin the reader reads the file descriptor directly: lines Python had buffered before the run
    are not seen by the run (they stay for a later `input()`), and lines the reader read past the last one it
    processed are lost to a later `input()`. A terminal is unaffected.

<!-- changelog.d/1573-own-capture.fixed.md -->
- **A repeated question no longer loses its answer** (#1573): recall skipped every record holding the turn's exact words,
  after its five-result limit, so an earlier identical question was never recalled and a fact was lost once its question
  had been stored five times. The turn's own records are now excluded by identity, before the limit, on enrichment's paths,
  and an episode stored many times (the same words, tool and outcome) takes one place on enrichment's paths and in
  `memory_recall`. The same line with different outcomes stays two memories. `enrichment_trace` gains `own_ids`.

<!-- changelog.d/1586-api-run-profile.fixed.md -->
- **`maxim.run`, `maxim.imagine` and `maxim.campaign` no longer put their model in `MAXIM_LLM_PROFILE`** (#1586).
  Each set the variable for its whole run, so any other thread in the process that resolved a profile saw this
  run's model. `imagine` and `campaign` also set it before loading their scenario or campaign, so a file that failed
  to load left the caller's model as the process's profile. The model is now handed to the run's router build
  (`start_simulation_mode(llm_profile=)` for the sims, carried into a `/new` run), and only `MAXIM_LLM_ENABLED`'s
  default is set, after the inputs load, and restored when the call returns or raises.
- **`maxim.research(model=)` runs on the model it is given** (#1586). It reported that model as
  `orchestrator_model` while its Writer, Reviewer and narrator ran on the session's profile. Like the other API verbs,
  a call with no `model` now runs on the last chosen model, or `mistral-7b` when none was chosen (not the session's
  `llm.profile`), and an explicit `model` is remembered as the next default.

<!-- changelog.d/1592-narrator-agent-tools.fixed.md -->
- **The stall detector's texts for the sim narrator no longer name the agent's tools** (#1592): the diversity
  checkpoint gives the agent under test's action and tool counts and points the narrator at its own
  `observe_actions`, instead of listing the agent's tool names, and the stall nudges name only `send_message`. A
  narrator retry after it proposed a tool it lacks no longer repeats that tool's name: it says that a tool not in the
  narrator's list, such as one in the agent's actions, is the agent's, and lists the narrator's own tools. The Exp 63b
  smoke stopped with `planning_failed` on this; whether the narrator now recovers on a live model is for the next
  smoke to show. The narrator still reads the agent's tool names in an `observe_actions` result (#1605).

<!-- changelog.d/1610-leader-services-one-owner.fixed.md -->
- **A leader that reuses the LLM server already on its port now comes up with its cloudflared tunnel and heartbeat**
  (#1610): they used to start only after a fresh spawn. A leader's proxy, tunnel and heartbeat now have one owner,
  the `maxim` CLI process that binds the leader proxy. It starts the tunnel and heartbeat when it builds its LLM,
  whatever the LLM path decides: a fresh spawn, a reused server, an opted-out spawn, or a build that fails (server
  mode stays reachable for remote recovery). A sub-sim on the leader box shares the leader's proxy and never starts
  or stops the tunnel, and a tunnel that cannot start (an unreadable `/etc/cloudflared`) is logged rather than
  failing the LLM build.

<!-- changelog.d/1620-silent-e-keys.fixed.md -->
- **Recall matches the regular inflections of a word** (#1620): the memory content keys now bring "move", "moved",
  "moving" and "moves" to one key (and "stop"/"stopped", "store"/"stored", "place"/"placing", "close"/"closed"…), so
  a cue in one form reaches a memory stored in another. The frozen tokenizer (`normalize_tokens`, which ATL concept
  names are persisted from) is unchanged; the keys converge on top of it, so a persisted concept name still matches
  its words. Words that differ only by a final "e" now share a key ("plan" and "plane", "made" and "mad", "care" and
  "car"; "done" and the "don" of "don't"). Only words converge: numbers and symbols keep their keys. Still apart: "used" against "use", "agreed" against "agree", "accessing" against "access", and irregular
  forms ("hid", "slept"). Exp 63b's
  judge keeps the keying that run executed, so a new 63b-style run on this code is refused by its instrument checks;
  Exp 63c has its own port.

<!-- changelog.d/1621-imagine-scenario-turns.fixed.md -->
- **`maxim.imagine(scenario=)` delivers the scenario's lines, or refuses the scenario** (#1621): it read
  `percepts[].text` while scenarios carry `cli_input`, so every scripted turn reached the agent as an empty string,
  silently, and the run still made a report. Scripted turns now have one loader, `experiment.load_campaign_turns`,
  which parses through `scenario_source.load_scenario`, so its expectation and scoring checks still run for
  `imagine` and research mode.
  - `imagine` loads strictly: a scenario whose percepts are not all non-blank `cli_input` lines (for example one
    with a pain or vision percept, such as `scenarios/malware_with_pain.yaml`) raises `ValueError` before any run
    starts. The message names the percept, points at `maxim --sim <scenario>` for percept scenarios, and points at
    #1393, which covers delivering those percepts.
  - Research mode (`maxim.research(campaign=)`, `--research --campaign`) loads its campaign the same strict way.
    A campaign that fails to load or has no line now raises `maxim.exceptions.CampaignUnloadable`, a `ValueError`,
    before any session directory or LLM is built, and the CLI exits 2 with a fix hint instead of a traceback. It no
    longer falls back to a free-form sim and writes a paper about a different experiment. A DM campaign
    (`scenarios/campaigns/*.yaml`) is refused this way too.
  - Research turns are no longer whitespace-stripped, which matches every other path: a block-scalar
    `cli_input: |` line keeps its trailing newline.
  - The lenient loader that `run_campaign` uses skips, and names in one WARNING, every percept that is not a
    non-blank `cli_input` string. A blank line used to arrive as an empty turn, and `cli_input: 42` crashed the
    delivery. Only a null `metadata` reads as `{}`; any other non-mapping `metadata` is skipped and named.
  - In both modes the loader raises `ValueError` for a file whose top level is not a mapping, whose `percepts` is
    not a list, or that is not YAML. `load_scenario` also raises a `ValueError` naming the file, rather than an
    untyped `AttributeError` or `TypeError` or a silent empty value, for `expectations` that are not a list of
    mappings, an expectation's `params`, a `benchmark` or `suite` section or its `scoring` that is not a mapping
    (`[]` and `""` included), and a non-numeric `estimated_duration_s`. Only null reads as absent, in every one of
    these. Strict mode also refuses a percept-level `phase:` key (the old `imagine` format); the lenient mode
    warns that the key is ignored.
  - `CampaignUnloadable` and `KeyFileUnusable` (with its `tunnel.keys` subclasses) now survive pickle and copy;
    their keyword-only `__init__` used to make the round trip raise `TypeError`.

<!-- changelog.d/1657-curate-router-unloaded.fixed.md -->
- **`--auto-curate` no longer holds its model in memory for the whole sim** (#1657): when curation finds a coverage
  gap, the router it builds is waited for before use and unloaded once curation ends, so a local model is not
  loaded twice. New `LLMRouter.unload()` releases every backend a router built, and never waits on a model
  still loading (that load releases itself when it ends). Two shutdown paths that called a release method the
  router never had now really free the model: `maxim --foundry`'s on a load timeout, and the robot runtime's
  shutdown (`LaneBackendManager.unload_all`), which now unloads its in-process models and closes their HTTP
  clients.

<!-- changelog.d/1658-talk-never-asks.fixed.md -->
- **The console's talk, and any model build off the main thread, no longer stop to ask about a download on the
  server's terminal** (#1658, #1677). A talk request against `maxim serve` started from a terminal used to wait 30 s on
  "Proceed? [y/N]" on the server's stdin, where a line typed there for something else would count as a yes. The robot's
  wake-word rebuild had the same problem. Now one rule decides whether a download may be offered: only on the main
  thread, which is the operator's own startup. Anywhere else the build logs how to allow downloads and falls back to a
  smaller model you have. A model the caller named still stops the run. Talk never offers a download, so `maxim serve`
  is grant-only. When talk has no model, its error names the model talk's router could not use and how to fix it
  (for a model that is not downloaded: `maxim config set llm.auto_download true`, or
  `python -m maxim.models.download --llm <model>`), and the server log says so when another model serves talk. Talk now builds like the other run sites, so when no lane resolves
  a model it can get the `llm.json` fallback router, where it used to stop with "configure one first". Two cases on the
  main thread can still ask: the bare-`maxim` menu's live display, and the robot's first build after it wakes.

<!-- changelog.d/1663-atomic-unique-tmp.fixed.md -->
- **Two writers of one file no longer share a temp file** (#1663): `atomic_write_text`, `atomic_write_json`,
  `atomic_write_secret` and `atomic_write_bytes` now write through a temp file unique to each write, created
  exclusively beside the target (`.<name>.<12 hex>.tmp`), instead of the fixed `<name>.tmp`. Before, two concurrent
  writers of one path could interleave their bytes in the shared temp, and the second `os.replace` failed with
  `FileNotFoundError` once the first had taken the file. File permissions are unchanged (the umask default, or
  `initial_mode`), and the LLM spawn-record sweep removes a dead writer's temp under either name.

<!-- changelog.d/1687-offline-windows.fixed.md -->
- **Maxim imports on Windows again** (#1687): `maxim._offline` used `socket.AF_UNIX`, which Windows CPython lacks, so
  importing it raised, and with it `maxim.tools.base` and everything else that loads the offline latch. The latch's
  allowed socket families now include `AF_UNIX` only where the platform has it. The latch stays POSIX-only:
  `engage()` on any other platform raises `OfflineUnsupportedPlatform` before the latch goes up, so a Windows process
  started with `MAXIM_OFFLINE` set fails at `import maxim`, and `maxim.advisor.open()` refuses with
  `AdvisorCompositionError`, instead of reporting offline on a platform whose refusal set has never been checked.

<!-- changelog.d/1691-fallback-no-credit.fixed.md -->
- **A fallback reply no longer teaches NAc** (#1691): when the model's reply is missing or unreadable, times out, or
  no model is available, the stock reply is still spoken, but it no longer books a causal link, goal credit, cluster
  reward, energy cost or plan outcome under the synthetic goal `llm_fallback` / `llm_timeout`. The outcome window, the
  model's carryover and the episode record still keep the turn. A new `LLMProposal.degraded` flag, set only by the
  fallback builders, marks these replies; a model writing `"strategy": "fallback"` cannot claim it.
  - This also changes sims: a parse-failure fallback was already dropped there, but a timeout's "try again with more
    time?" reply still runs in a sim, and it no longer books a positive `respond` link.

<!-- changelog.d/1704-reachy-media-reacquire.fixed.md -->
- **`ReachyMiniController` no longer leaves the robot's camera released after a `no_media` connection** (#1704):
  reachy-mini 1.8.3's `no_media` connect releases the daemon's camera and microphone for the whole robot, and only
  the SDK's own context exit took them back. `disconnect()` now re-acquires the media its own connect released,
  before an SSH tunnel stops, and a connect that fails after the release undoes it too. Before, every later camera
  client, the Maxim app included, failed with "Connection refused" until a manual `POST /api/media/acquire`.
  - A release another client made is left alone.
  - When the state before the connect is unknown, or a re-acquire can't be confirmed, the controller logs a WARNING
    naming that endpoint.
  - An unconfirmed re-acquire is retried at the next disconnect after a reconnect, provided that reconnect can read
    the daemon's status. If it can't, the controller drops the claim and logs another WARNING rather than guess.
  - Scripts that build their own SDK handle with `no_media`, outside the controller, still leak the release (#1712).

<!-- changelog.d/1706-readback-budget.fixed.md -->
- **A Reachy move no longer refuses a healthy robot's pose read for taking more than a third of the deadline**
  (#1706): the fresh readback split `FRESH_READ_DEADLINE_S` (100 ms) into three equal httpx timeouts, but the third
  one (`total_s`) only bounds the wait for a pooled connection. So the connect and the read each got about 33 ms,
  and reads of 35–43 ms from a Mac refused moves with `reference`. Each phase may now use the whole deadline, and
  the check after the read still refuses any reference older than it. The constant is unchanged until it is
  re-measured on the robot, but the read budget actually enforced goes from about 33 ms to the full 100 ms (300 ms
  tunnelled).
  - A read that fails can now block for about 3–4 times the deadline before it is refused (twice that with the
    retry between chunks): about 0.3–0.4 s on the LAN, against about 0.1 s before.
  - `TimeoutPolicy`'s docstring and `docs/troubleshooting/http_debugging.md` now say what `total_s` does: it bounds
    the pool wait, not the whole request, and DNS is not timed.

<!-- changelog.d/1712-reachy-sdk-client-close.fixed.md -->
- Reachy Mini: `ReachyMiniController.disconnect()` now closes the SDK's WebSocket client, as the SDK's own `__exit__`
  does, instead of leaving its thread to garbage collection, and a connect that fails drops its handle, so the next
  disconnect no longer retries a re-acquire on a dead one. A camera-backend connect onto a daemon whose media is
  already released (a killed `no_media` client) now warns and names `POST /api/media/acquire` instead of failing
  later with a bare `Errno 61`. The SDK-only orient scripts (`LiveRig` and its reconnect, `live_1_smoke`) re-acquire
  the media they released on every exit but SIGKILL (SIGTERM and SIGHUP now exit normally there), and the motion lint refuses a `no_media` handle that its file
  never undoes (#1712).

<!-- changelog.d/1719-apply-damage-sensorless.fixed.md -->
- **Damage aimed at a body part with no sub-sensors is refused, not dropped** (#1719):
  `SpecModulator.apply_damage` used to return `1.0` on such a part and apply nothing, with no log or error, so a
  host calling it directly on a flat body saw the damage vanish. It now raises `maxim.exceptions.DamageRefused`
  (a `MaximError` and a `ValueError`, carrying `.modulator`). `damage_component` is unchanged: it already refused
  such parts (#873). Hosts that call `apply_damage` directly should give the part sub-sensors, or catch
  `DamageRefused`. `compute_integrity()` still reads `1.0` for capability-only parts.

<!-- changelog.d/new-slice-1453-1454-1457.fixed.md -->
- **Typing a new goal after a simulation now continues the run you had** (#1453, #1454, #1457).
  - The new run keeps the settings of the one before it: the sandbox backend, image and network, the AUT's model and
    mode, the turn limits, telemetry, the entity and an explicit arc. Before, a `--sandbox tmpdir` run re-entered with
    `auto`, which picks Docker when the daemon is reachable. A campaign's own inputs do not carry. Whether the run uses
    a generative arc is decided for the new goal, as a fresh `--sim` would, unless an arc was named. Every parameter is
    classified, so a new one cannot be dropped by forgetting it.
  - The agent under test starts from the previous run's saved hippocampus, NAc, EC and ATL, so the prompt's "(memory
    carries over)" is back and true. The report's provenance stamps the carry as `resume` with `via: "/new"`, and a
    carry that falls short logs a WARNING.
  - `--report-json` is written once, by the run whose result the caller gets. It used to hold the first run's report.
    On an interactive run the file now appears after the post-sim prompt, and `--report-json -` prints before the
    human report.

<!-- changelog.d/system-cloudflared-dir.fixed.md -->
- **One reader for the system cloudflared config directory, so tests never see the host's tunnel**: role
  detection, the tunnel daemon spawner and `maxim doctor`'s tunnel-sync check each read `/etc/cloudflared/` on their
  own; all three now go through `utils/paths.py::cloudflared_system_dir`, which `MAXIM_CLOUDFLARED_SYSTEM_DIR` (an
  absolute path) can override. The test suite points both the override and the in-process default into its isolation
  root, and every child env a test builds keeps it (`tests/_child_env.py`), so a leader machine's real
  `/etc/cloudflared/config.yml` no longer turns role-dependent tests into leader runs. The doctor's sync check and the
  tunnel spawner's messages now name the path read.

<!-- changelog.d/1647-motor-cortex-import.fixed.md -->
- **`maxim.models.movement.motor_cortex` refuses typed without keras** (#1647): importing it without the `training`
  extra now raises `OptionalDependencyError` (`import_name="keras"`, `extra="training"`) with the
  `pymaxim[training]` hint, instead of a plain `ImportError`. It is still an `ImportError` subclass, so existing
  handlers catch it. The fresh-import sweep now declares each module that belongs to an extra (the two console
  modules and `motor_cortex`): such a module must import when its extra is installed, and when the extra is absent
  it may fail only with that extra's own refusal. This was one of the two causes of the nightly slow lane's red runs
  since 2026-11-01.
- **The `console` extra declares `pydantic>=2.7,<3.0`** (#1647): `console/schemas.py` imports pydantic directly and
  uses its v2 API, but the extra received it only through fastapi, whose own range still allows pydantic 1. A test
  now checks that every third-party name an extra-owned module imports at module level is a direct requirement of
  its extra.

## [1.3.3] - 2026-10-24 — "Release pipeline"

The release-pipeline and pulse-seam release: the fixes maxim-pulse found, the Console's live stream from a clean
install, and the first release CI publishes, with **no new behavioural claim**. Breaking in places, but a patch
release by owner decision (2026-10-23): each break below is marked and names its migration.
- **Read the Security section first.** Every spawned llama-cpp-server now requires a key, solo included (#1314;
  upgrade every maxim on a host together). The agent can no longer change the operator's internet switch (#1345),
  the file tools refuse git configuration (#957), and sim reports drop endpoint paths and credentials (#997).
- **Behaviour changes, each with what to do:** NAc no longer forgets while switched off (opt back in with
  `NACConfig(offline_wall_decay=True)`; `apply_decay=` is deprecated, removed in 1.5.0); a missing model downloads
  only with consent (`maxim config set llm.auto_download true`); `--clear-memory` clears the data home and asks
  first (`--yes` off a terminal); a benchmark passes only strictly (`cognitive_suite` cannot pass yet); a refused
  tool call is fed back to the model, so a sim can make up to two more LLM calls per refusal chain; an agent id
  holding `:` is refused when the agent is named.
- **The Console:** `pymaxim[console]` now installs `websockets`, so `/ws` works from a clean install (#1347).
  Piper speaks again (1.3.2's "verified Piper voice provisioning" overclaimed; corrected below), and pairing arms
  only on a voice that speaks. Talk is offered only the tools it may use, and picks up a setup change made in the same `maxim serve`. The wheel
  vendors maxim-pulse v0.4.2 (1.3.2 shipped v0.4.0), contract 0.6.0; typed payloads (R3) slipped to 1.3.4.
- **Release integrity:** the vendored Console must be the pinned, newest pulse tag (R4); the extras run against
  their real libraries nightly (R2); and 1.3.3 is published from a signed tag through PyPI trusted publishing.
- **Evidence:** no ledger row moved. T1-2 (Exp 37) ships STALE under the committed exception `release-1.3.3-T1-2`.
- **Open issues:** 118 at `v1.3.2`, 162 at this cut. Announcement: `docs/announcements/release_1_3_3.md`.

### Security

- **Every spawned llama-cpp-server requires a key, solo included** (breaking, security; [#1314](https://github.com/dennys246/Maxim/issues/1314),
  owner decisions 2026-10-20). Since 1.3.2 only a leader's server was keyed (with the mesh key). A solo's bound loopback with
  no key, so any local process or user on a shared host could use its inference, and a stale tunnel ingress to its port
  would expose it.
  - A non-leader's server now gets a per-host key, `~/.config/maxim/llm_server_key` (0600; POSIX,
    `%APPDATA%\maxim\llm_server_key` on Windows), created on first start under a
    lock; a file that exists but is unusable, or a config directory that cannot be written, refuses with the fix.
  - A 401 to the key a server was spawned with is no longer "ready" or "reusable": the start fails at once, naming a role
    mismatch, a rotated mesh key or a foreign server. A server answering without a key (an older maxim's) is refused;
    stop it and the next start spawns a keyed one. Nothing is killed automatically.
  - A lane configured by hand to a server on this host gets no key attached: set `MAXIM_LANE_<TIER>_REMOTE_API_KEY`.
    `maxim doctor` (new "Loopback lane auth" check) prints the command, naming the key file, never the key. Doctor's key
    smoke, coherence and context-window probes now send the key the server accepts, and the `ps` fallback reads `--n_ctx`.
  - A harness that forces another role on a leader's box (`scripts/exp44/campaign.py` sets `MAXIM_ROLE=solo`; `--language-model`
    ranks solo) now stops with that refusal instead of reusing the leader's server and 401ing every call.
  - To replace the local key, remove `llm_server_key`; the next start generates a new one. A hot-swap keeps the running
    server's key.
  - Cross-version: an OLDER maxim on the same host reuses the keyed server and gets 401s on every call. Upgrade both.
  - **Migration:** upgrade every maxim on a host together; stop any llama-cpp-server an older maxim started (the next
    start spawns a keyed one); set `MAXIM_LANE_<TIER>_REMOTE_API_KEY` for a lane you configured by hand to a server on
    this host (`maxim doctor` prints the command). A container with a read-only home needs a writable
    `~/.config/maxim` for the key file.
- **A sim report no longer records an endpoint's credentials, path or query** (security, persisted-format change;
  [#997](https://github.com/dennys246/Maxim/issues/997), owner decision 2026-10-20).
  - `report.json`'s `language_endpoint` / `aut_endpoint` keep `scheme://host[:port]` only: `http://127.0.0.1:8100`,
    not `http://127.0.0.1:8100/v1`; a script that parsed the path out of those fields must stop. The same rule applies to the B0 provenance (`llm_calls` entry endpoints,
    `leader_disk_heads` keys, `sampling_problems`) and to URLs inside `provider_failures[*].last_error`.
  - The port is kept so `scripts/o19_verdict.py` C4 can still tell two local servers apart; it reduces both sides,
    so earlier records compare as before.
  - No record producer may read the process's raw argv (an AST guard over `simulation/` and every
    provenance-stamping script). `$HOME` paths and `actions.jsonl` are #1404.
- **The file tools refuse to write git configuration** (behaviour change, security; [#957](https://github.com/dennys246/Maxim/issues/957),
  owner decision 2026-09-28: contain and say what remains).
  - A model that can write a repository's git configuration can make host git run code: clean/process filters
    (`.gitattributes` plus `filter.<name>.clean=<cmd>` in `.git/config`) run on `git diff` and `git add`, and no git
    switch disables them (#949).
  - `write_file`, `edit_file`, the sandbox's `write_sandbox_file` and `write_to_shared_outputs` now refuse any path
    under a `.git` component (case-folded, since macOS and Windows filesystems are case-insensitive), under an entry
    that is a `.git` by stat identity (other spellings of it), inside the git dir a `.git` FILE points at, inside any
    directory that already looks like a git dir (`HEAD` + `objects/`: a sibling `--separate-git-dir`, `worktrees/<n>`,
    a bare repository), and the user- and installation-level git config host git reads (`~/.gitconfig`,
    `$XDG_CONFIG_HOME/git/`, Homebrew's `etc/gitconfig`; compared case-folded). `.gitignore`, `.github/` and
    `.gitattributes` stay writable. A workflow that had the agent edit `.git/config` or `~/.gitconfig` breaks.
  - Host git calls also pass `-c safe.bareRepository=explicit`: a git dir the model assembles file by file (no single
    write looks like one) is refused by git itself, not used as a bare repository (git 2.38 or later; older git ignores the key, so there the
    from-scratch case stays open).
  - It narrows the risk; it does not close it: `bash` and any code the model runs can still write there, and so can
    a file pulled in by an `include.path`, `includeIf` or `core.attributesFile`. Both git tools stay opt-in.
  - Guard: `tests/unit/test_git_dir_writes_957.py` (three strict red gates flipped in place; each check
    deletion-proven).
- **An unusable leader key is a typed refusal on every Python, never a traceback or a silent "no key"**
  ([#1311](https://github.com/dennys246/Maxim/issues/1311), [#1312](https://github.com/dennys246/Maxim/issues/1312)).
  - The key readers checked existence through `Path.is_file()`, which RAISES the stat error of an unreadable parent on
    Python 3.10–3.13 (so `maxim oasis serve` crashed with a raw `PermissionError` before the typed `LeaderKeyError`
    could name the path and the fix) and SWALLOWS it on 3.14 (so "cannot stat key file" read as "no key file").
  - `tunnel/keys.py` now opens, fstats and reads the key through one file descriptor: only a missing file is
    "no key", raised as the new `LeaderKeyMissing` (a `LeaderKeyError`); a key that cannot be stat'd or opened, a
    parent that is not a directory, a non-regular file (a directory, a FIFO), an oversized or undecodable file is an
    unusable key. A symlink to a good key is still read. `key_exists` is True for anything but a missing file, and
    `read_key` returns None for every failure without raising, as documented.
  - Behaviour change: `maxim oasis serve --insecure` with an unusable (not missing) key now refuses (exit 2) instead
    of serving without auth.
  - New `keys.key_file_state()` reports a key file as missing, unusable (with the reason) or ok.
  - `maxim doctor`'s key checks (API key, key age, key permissions, key auth smoke) report "key file unusable:
    <reason>" instead of "no key set", a directory's mode, or "rotate". `read_key` strips a leading BOM like the
    leader's reader (so `ensure_key` / `ensure_console_token` return the key without it too), so a peer never sends a
    different bearer than the leader accepts.
  - Guards: `tests/unit/test_leader_key_stat_1311.py` (two strict red gates flipped in place, the 3.14 `is_file`
    behaviour simulated; each mechanism deletion-proven).
- **An agent can no longer turn the operator's internet back on, or turn it off for later sessions**
  (behaviour change, security; [#1345](https://github.com/dennys246/Maxim/issues/1345), owner decision 2026-10-19).
  - `internet_access_toggle` used to write `util/internet_access.json`, the operator's persisted switch, so at
    `--autonomy autonomous` an agent could undo an operator's "off", or persist "off" for every later session.
  - Now it can only lower internet for its OWN session: it sets `MAXIM_INTERNET_LOWERED` in the process environment
    (inherited by a re-exec and by processes Maxim spawns; never written to disk), which the one policy loader reads
    on every request. `enabled: true` is refused unless internet is already on. The operator's file is written only
    by `maxim.utils.set_internet_access`, whose default `source` is now `"operator"` (it was `"tool"`); a legacy
    agent-written "off" is named in the startup WARNING. `InternetAccessTool` lost its `set_internet_access_fn=`
    constructor argument (breaking: API; no caller in pymaxim remained).
  - Still open (fails closed): the prompt keeps offering the internet tools after a lower, and `state.data`'s
    `internet_access` is a launch-time snapshot ([#1399](https://github.com/dennys246/Maxim/issues/1399)).
  - Design: [docs/plans/internet_toggle_session_gate.md](docs/plans/internet_toggle_session_gate.md) (two adversarial
    passes). Guard: `tests/unit/test_internet_toggle_session_1345.py` (three strict red gates flipped in place, each
    mechanism deletion-proven) + the `_isolate_maxim_internet_lowered_env` conftest scrub.

### Changed

- **The wheel vendors maxim-pulse Console v0.4.2** (contract 0.6.0, unchanged; owner decision 2026-10-22). 1.3.2 shipped v0.4.0; v0.4.1 was vendored on main
  and never released, so an upgrade from 1.3.2 also gets v0.4.1's fixes.
  Pulse #52 hides the Console's Models button, which listed the built-in catalog and changed nothing when clicked
  (no model field reaches `/api/run`). A truthful model picker returns in 1.3.4 ([#1418](https://github.com/dennys246/Maxim/issues/1418)).
  `scripts/console_ui_pin.json` pins tag v0.4.2 at commit `bcd0d1e`, asset sha256 `dbdd86ba…`.
  Typed console payloads (R3, contract 0.7.0, [#1336](https://github.com/dennys246/Maxim/issues/1336)) slipped to 1.3.4;
  the console contract stays 0.6.0.
- **The model is never shown a tool the autonomy controller forbids** (behaviour change, prompt; [#1412](https://github.com/dennys246/Maxim/issues/1412),
  found by maxim-pulse on the 1.3.3 candidate). Console Talk forbids every non-conversational tool through
  `SafetyConstraints.forbidden_tools`, but the prompt's roster was filtered only by the executor's mode and
  allow/deny list (bugs ledger D82), so Talk was offered `bash`, chose it to fetch news, and was refused. The roster
  (and the loop-cap message's "available tools") now also drops autonomy hard forbids
  (`AutonomyController.forbids_tool`, the static forbid list, never a momentary pause), for every caller.
  - One gate: the loop wires the forbid list into the executor (`Executor.set_forbid_source`), so `permits`, the
    roster and the executor's "Did you mean" / "Available tools" hints for an unknown tool all agree.
  - Prompt change for every caller: the DEFAULT forbid list's `execute_file` (always refused, even at AUTONOMOUS)
    is no longer advertised, in sims, coding-world and campaign runs and in `singularity` mode. Account for it when
    comparing prompts across versions.
- **A config write in a running `maxim serve` is seen by the next router build** ([#1411](https://github.com/dennys246/Maxim/issues/1411),
  found by maxim-pulse on the 1.3.3 candidate). A Console talk that failed before setup ran the lane env projection
  (`config.json` → `MAXIM_LANE_*`) with nothing configured, and that projection ran once per process, so the
  `/api/setup/mesh` that followed was never seen: talk kept failing "No LLM backend available" until a restart.
  The projection now records every env var it writes; a config write (`invalidate_config_cache`, which every
  `config_writer` write calls) moves a generation counter, and the next projection restores exactly its own writes
  (where they still hold the value it wrote) and projects the new config. An operator's env value is never touched.
  - The persisted local-model restore, the pre-upgrade pin and the CLOUD-cap bump are recorded the same way, so a box
    that once ran `--llm` no longer keeps its local profile after a mesh setup (which cleared the new leader URL).
  - A live Console talk loop is rebuilt after a config write, so switching leaders re-routes Talk without a restart.
  - The projection runs under a lock. A config write from another process (`maxim config set` while `maxim serve`
    runs) still needs a restart.
- **A missing local model downloads only with consent, on every path** (behaviour change;
  [#1343](https://github.com/dennys246/Maxim/issues/1343)).
  - Two internal paths called `download_llm` directly and skipped the consent gate
    (`models/download.py::ensure_available`): the CLI agentic path, and the llama.cpp backend's lazy load, which
    every router reaches when its model file is missing (`maxim.run`, the console, sims). Both now go through the gate.
  - The backend's lazy load never prompts (it runs on the warmup thread and inside every completion, where a prompt
    could read the user's reply to the agent as consent): it downloads only with a standing grant (`--auto-download`,
    `llm.auto_download` or `MAXIM_AUTO_DOWNLOAD_MODELS`), and remembers a refusal. The CLI agentic path asks at a
    terminal, through the new `cli.py::_ensure_agentic_model`. A caller that never asks is told so on its logger, not
    with a false "stdin is not a tty" on stdout.
  - **`llm.auto_download` in config.json is now a grant on every path.** The gate read only
    `MAXIM_AUTO_DOWNLOAD_MODELS`, which config reached only through `build_primary_router`'s lane setup, so a router
    built another way (the CLI agentic path, the foundry and curate paths, the fallbacks) ignored it. The gate now
    reads the env var, then `resolve_setting("llm.auto_download")`; an unreadable config.json grants nothing.
  - So a first `maxim.run()` in a notebook (stdin not a terminal) no longer downloads a GGUF silently: grant it
    with `maxim config set llm.auto_download true`, or call `maxim.download_model(name)`.
  - `download_llm` stays public: calling it, `maxim.download_model` or `python -m maxim.models.download --llm` is
    the request. Design: [docs/plans/download_consent_gate.md](docs/plans/download_consent_gate.md).
  - Guard: `tests/unit/test_download_consent_1343.py` (an AST allow-list of `download_llm`'s callers in `src/`,
    red on the pre-fix tree; each site's behaviour, every mechanism deletion-proven).
- **A benchmark passes only when its expectations are met and a threshold was applied** (behaviour change;
  [#1310](https://github.com/dennys246/Maxim/issues/1310), owner decision 2026-10-17, the strict option).
  - **Expectations now see the run.** `BenchmarkRunner.run` validated every scenario's expectations against an empty
    action sink, with no hippocampus and no emitted tags, because `simulation/experiment.py::run_campaign` dropped
    what the `SimulationResult` carried. So `memory_formed`, `action_count_range` and `pipeline_continued` could
    never pass, for any model: the 1.3.2 release checklist's "mistral-7b 0/3 on `quick_check`" (2026-10-16) was this,
    not the model (its own report recorded `recall_seven-three-nine = 1.0`). `ExperimentResult` now carries the
    run's `actions`, `tool_stats`, `subsystem_snapshot`, `hippocampus` and `delivered_tags` (the `scenario_tag` of
    each campaign turn delivered without error); `RecordingSink.from_serialized` rebuilds the action records;
    `Observer.hippocampus` is a new read-only property (the live store); the bio checks receive the run's
    `subsystem_snapshot`. An empty tag set now means "never emitted": `pipeline_continued` no longer skips its tag
    check for it. Still open: `pipeline_continued` passes on any action, not one after its tag
    ([#1391](https://github.com/dennys246/Maxim/issues/1391)), and the `--sim <scenario>` path still validates its
    bio checks against an empty snapshot ([#1392](https://github.com/dennys246/Maxim/issues/1392)).
  - **The verdict is strict.** `ModelResult.passed` requires at least one `scoring` threshold applied, every applied
    threshold held, every expectation met and no errored run. A suite with no threshold applied no longer passes,
    and `maxim --sim benchmark` exits 1 for it. A scenario run alone may now carry its own thresholds under
    `benchmark.scoring` (owner decision 2026-10-19); `quick_check.yaml` requires `recall_seven-three-nine`, so the
    release checklist's quick benchmark can pass.
  - **The shipped `cognitive_suite` cannot pass yet, for any model**, and now says so instead of passing on empty
    inputs: campaign delivery drops the pain percepts and nothing feeds the AUT's pain detector
    ([#1393](https://github.com/dennys246/Maxim/issues/1393)), and scenarios name `RespondTool` where the tool is
    `respond` ([#1394](https://github.com/dennys246/Maxim/issues/1394)). Owner decision 2026-10-19: ship strict now. The
    threshold result alone is the new `ModelResult.thresholds_passed` (saved in `benchmark_report.json`; a report
    saved before it reads its `passed` as the threshold result, which it was). The summary leads with the verdict:
    `m: FAIL — expectations 2/3 met · thresholds PASS`. The count of thresholds applied is
    `ModelResult.thresholds_checked`, saved in `benchmark_report.json` (older reports load it as unknown), and
    `summary.md` is written as UTF-8. The earlier "0/3 passed [PASS]" label fix
    ([#1321](https://github.com/dennys246/Maxim/issues/1321)) is folded into this entry.
  - Guards: `tests/unit/test_benchmark_runner.py` and `tests/unit/test_benchmark_expectations_1310.py` (the shipped `quick_check` suite through the real
    runner over a run that did the work: 0/3 before, 3/3 after, one of the three vacuous until #1391; three strict red gates for the verdict, flipped in
    place; each mechanism deletion-proven).
- **`maxim --clear-memory` clears the data home, all of it, and asks first** (behaviour change;
  [#1337](https://github.com/dennys246/Maxim/issues/1337), owner decisions 2026-10-19).
  - **Where:** the data home (`~/.maxim` or `$MAXIM_DATA_HOME`). Before, it searched `--home-dir`, whose default is
    `./data` relative to the working directory, so a plain `maxim --clear-memory` never touched `~/.maxim`. It now also
    clears `--home-dir` when that is passed explicitly; otherwise a `./data` holding memory (the robot path's
    `MaximAgent` writes there) is named in a warning and left alone.
  - **What:** an agent's stores are cleared in every agent home: `agents/<id>/`, `memory/` (the Reachy runtime and
    `maxim hive merge`), `orchestrator/` and the pre-#932 `sessions/`. Each type's files come from the same
    definition `maxim.create.agent` refuses on (`AGENT_STATE_FILES`), and a test pins the two together. New types:
    `cerebellum`, `memory_hub`, `significance`, `short_term`, `tool_index`; `bounds` now clears
    `util/learned_bounds.json`, the file its learner writes. The agent homes are declared once,
    `utils/paths.py::AGENT_HOME_PATTERNS`, and a test fails when a writer that names its home
    statically builds one outside it. `sim_reports/`
    is a run archive and is never cleared. The issue also named comms: `comms/` persists nothing (its conversation
    history is in memory only), so there is nothing to clear.
  - **Asking:** it lists every path it will delete, then asks y/N at a terminal, both on stderr (so a redirected
    stdout cannot hide the question). When stdin is not a terminal it refuses with exit 2 unless `--yes` is passed.
    A `--clear-memory` run is never saved for `maxim --last`, in the `--clear-memory=all` spelling too. A symlinked
    store is unlinked, never followed. Exit codes: 0 done or nothing found, 1 declined or a deletion
    failed (it used to exit 0), 2 an unknown type or a refusal; nothing is deleted on 2.
  - Guards: `tests/unit/test_clear_memory_1337.py` (three strict red gates flipped in place, one of them the shipped
    CLI in a subprocess over stores written by the real writers; each mechanism deletion-proven).
- **A persisted NAc no longer forgets while the agent is switched off** (behaviour change; owner decision 2026-10-17,
  [experience_clock_decay.md](docs/plans/experience_clock_decay.md) S1, #1361).
  - `NAc.load()` and `NAc.load_safe()` restore every map exactly as saved, however much wall-clock time passed.
    Before, they aged the biases by the time since `saved_at`: `cluster_reward_bias` halved per day offline;
    `reward_bias`, `goal_reward_bias`, `percept_valences` and `cluster_fear` halved per week. Agent homes,
    `build_bio_stack`, `maxim.load.agent` and every other loader now resume with yesterday's learning intact.
    `scripts/orient_backbone/orient_demo.py` and `live_3_learn.py` now load a trained policy at full strength after
    a multi-day gap, so their resumes are not comparable to earlier ones, which loaded it decayed.
  - The old behaviour is a Dormant opt-in, unchanged: `NACConfig(offline_wall_decay=True)`. `saved_at` is still
    written, as a diagnostic and as that opt-in's clock. Files saved earlier load as they are, and there is no
    `_format_version` bump.
  - **Accepted consequence: `cluster_fear` is now permanent until extinction exists.** It has no in-session decay by
    design, and now no offline decay either, so a learned fear never fades, and fear imported through a bundle (Exp 61)
    never fades either. Tracked as mechanization backlog M73 (a fear count/mass stamp in survival reports), with a
    follow-up tied to [#1072](https://github.com/dennys246/Maxim/issues/1072). It triggers on the first survival agent
    persisted across sessions, or the first imported fear bundle.
  - Guards: `tests/unit/test_experience_clock_decay.py::test_g1_a_week_switched_off_forgets_nothing_unless_opted_in`
    (S0's strict red gate, flipped in place) and `tests/unit/test_nac_persistence_decay.py`.

### Changed — release integrity

- **The wheel and sdist vendor only the pinned maxim-pulse Console** ([#1383](https://github.com/dennys246/Maxim/pull/1383), standard R4).
  `scripts/console_ui_pin.json` pins the tag, commit, asset sha256 and tree digest; the release proves that pin is the
  newest stable pulse tag for the backend contract, and `scripts/audit_release_build.py` refuses any other bundle.
  1.3.2 had vendored v0.4.0 two days after v0.4.1 was tagged.
- **1.3.3 is the first release CI publishes** ([#1372](https://github.com/dennys246/Maxim/issues/1372), [#1386](https://github.com/dennys246/Maxim/pull/1386)).
  A signed annotated `v*` tag starts `.github/workflows/release.yml`. It checks a green nightly at that exact commit,
  smoke-tests the exact wheel in a clean venv, waits for the owner's approval, then publishes through PyPI trusted
  publishing (OIDC; no stored token) with PEP 740 attestations requested, and creates the GitHub Release from
  `docs/announcements/release_1_3_3.md`. The release gate no longer reads `main` red between a release merge and its
  tag (addressed in #1386; [#938](https://github.com/dennys246/Maxim/issues/938) closes when `main` stays green across this release).
- **The 1.4.0 release gate bounds the decomposed functions at 1,000 lines, not 200** ([#1323](https://github.com/dennys246/Maxim/issues/1323), owner decision 2026-10-16).
  - `start_simulation_mode`, `run_agentic_loop` and `execute_and_learn` must reach 1,000 lines or fewer, and so must
    everything split or moved out of them and every def in their three files. Item `1323.functions-1000` holds them.
  - The three 200-line entries in `scripts/release_gates.json` are retired, on the record. In
    `scripts/lint_release_gates.py`, a retired function now leaves the gate with everything split out of it.
  - Their function-length pins stay, so none may grow. Whether 1.5 targets 200, or about 500, is reassessed at the 1.4
    release.
  - Guards: `tests/unit/test_release_gate_function_ceiling.py` (a strict red gate until the bound is met) and
    `tests/unit/test_lint_release_gates.py::test_a_retired_functions_split_out_leaves_the_gate_with_it`.

### Deprecated

- **`NAc.load(apply_decay=...)` and `NAc.load_safe(apply_decay=...)`** emit a `DeprecationWarning` through 1.4.x and
  are removed in 1.5.0. From a 1.5 version on, passing the keyword raises `TypeError`, so the 1.5 release has to delete
  it. Until then the keyword decides that one load, as before (owner decision 2026-10-18): `apply_decay=True` applies
  the offline decay and `apply_decay=False` applies none, whatever the config. Without it, `NACConfig(offline_wall_decay=)`
  decides, and it defaults to off. The library's own observers (`maxim.load.nac`,
  `maxim.observe`, the session observer, the Exp 53b readout) no longer pass the keyword. The orchestrator's
  `--resume-sim` restore still passes `apply_decay=False` until the experience-clock plan's S3a, so every resume
  emits this warning from pymaxim itself (shown under `-W default` or pytest); ignore it. **S3a must therefore
  land before any 1.5 cut**: at 1.5 that call raises, and the resume silently starts with an empty NAc. The strict
  red gate `tests/unit/test_nac_persistence_decay.py::test_the_resume_restore_still_loads_the_nac_at_1_5` holds this.

### Fixed

- **An agent named with `:` is refused when it is named, not on every credit write** (breaking; found by the 1.3.3
  pre-release review). Since the NAc correctness work (below), `credit_node` and `update_eligibility` refuse an
  agent id holding `:`, but nothing upstream checked the name. So `maxim.create.agent("team:alpha")` built an agent
  whose every eligibility update raised, and whose reaction-path credit was lost behind a DEBUG line. An id that is
  empty or holds `:` or `\x1f` is now refused with the new `maxim.exceptions.InvalidAgentIdError` (an
  `InvalidConfigError` and a `ValueError`) where an agent is named, before any home is built: in `AgentConfig`
  (`create.agent`, `load.agent`, `AgentFactory`, the console, the CLI, the orchestrator) and in
  `build_bio_stack(agent_id=)` (the Minecraft harness, the robot runtime, the scripts).
  - One definition: NAc owns the key format, so `decisions/nac.py` now defines `is_agent_id` and `NAC_KEY_SEP`,
    and hivemind re-exports both. NAc's write check now refuses `\x1f` as well as `:`; it still accepts the empty
    id, which the read paths and the encoder use for "no agent".
  - **Breaking:** those entry points raise for such a name, including `load.agent` on an agent saved under one by
    1.3.2 or earlier, whose `reward_bias` keys were already misread on reload. Rename its home directory to an id
    without `:` to load it.
  - Guards: `tests/unit/test_agent_factory.py::TestAgentConfig` (`test_agent_id_with_a_key_separator_is_refused`,
    `test_create_agent_refuses_a_colon_name_before_building_a_home`,
    `test_build_bio_stack_refuses_a_colon_id_without_an_agent_config`, `test_one_agent_id_rule_for_nac_and_hivemind`).
- **A rejected tool call is fed back to the model; a Talk turn no longer idles to its timeout** (behaviour change; [#1413](https://github.com/dennys246/Maxim/issues/1413), found by maxim-pulse on the 1.3.3 candidate).
  The hard-rejection branch booked the refusal but scheduled no follow-up, so the model got no next call, and in
  Console Talk the turn waited out its 180 s with "(no reply — the turn timed out before finishing)". It now returns a
  `refused` follow-up whose prompt says, outside the tool-output frame, that the tool was refused and did not run, so
  the model re-plans with an allowed tool or replies (`runtime/tool_dispatch.py::book_hard_rejection`, moved out of
  `run_agentic_loop`; the refusal is still booked to NAc). At most two in a row (owner decision 2026-10-22): the count
  starts again at each new user input and after any action that ran; a third consecutive refusal records a blocked
  action (`block_reason` "Rejected by autonomy: ...", through `InstrumentedExecutor.record_block`), which ends a Talk
  turn at once with "(no reply — bash is not allowed here, …)". Every loop with a model: a sim or campaign now makes up
  to two more LLM calls per refusal chain, and a third consecutive refusal appears as a blocked action in
  `actions.jsonl` and the report; a scenario's `action_blocked` expectation now matches it too (set `reason_contains`
  to require FearAgent). `aut_mode="substrate-primary"` has no model to re-plan and keeps the booking only. Guards:
  `tests/unit/test_talk_rejection_1413_1414.py` (the real LLM-primary loop: the next submission carries the `refused`
  follow-up; red on main) and its cap tests. **For experiment comparisons:** action counts, LLM cost and blocked counts
  in LLM-primary runs are not comparable to 1.3.2 and earlier.
- **One user input is observed once, not once per tick** (behaviour change; [#1414](https://github.com/dennys246/Maxim/issues/1414), found by maxim-pulse on the 1.3.3 candidate).
  The user's `cli_input` stayed in `state.data` after its tick (`state.update` ignores an empty observation, and a
  drained percept queue yields one), so `propose_intent` re-published it every tick and Console Talk re-captured one
  observation as new memory every 0.5 s. `PerceptionAgent.propose_intent` now consumes it on the read that publishes
  it: it outlives the delivering tick (the loop skips `propose_intent` while an LLM answer is pending) and is
  published exactly once. No content dedupe (owner decision 2026-10-22): a user who says the same thing twice is
  observed twice. Console sessions now record far fewer memories per input, so their Hippocampus counts are not
  comparable to 1.3.2. Guard: `tests/unit/test_talk_rejection_1413_1414.py::test_one_input_is_published_once_while_an_llm_answer_is_pending`
  (the real LLM-primary loop with the real PerceptionAgent; red on main, many Percepts; red on a per-tick drop, none).
- **`maxim serve` no longer hangs up to 15 s on shutdown after a Console tab closes.** The `/ws` sender checked
  for a gone client only between waits, so a closed connection's handler lived until the next 15 s heartbeat, and
  uvicorn 0.40+ waits for it on SIGTERM. The sender loop (now `console/server.py::_pump_ws_events`) races each wait
  against the receiver and ends at once. Found by #1347's real-uvicorn test, whose teardown took 15 s. Guard:
  `tests/unit/test_console_auth.py::test_ws_handler_returns_promptly_when_the_client_disconnects` (strict red gate,
  flipped in place; it drives the ASGI app directly, since Starlette's TestClient cancels instead of waiting).
- **`pymaxim[console]` serves the Console's live stream: `/ws` upgrades from a clean install** (dependency change; [#1347](https://github.com/dennys246/Maxim/issues/1347), reported by maxim-pulse).
  - The extra installed plain `uvicorn`, which ships no WebSocket implementation, and no core dependency brings one, so
    `maxim serve` answered every `/ws` upgrade with 404 ("No supported WebSocket library detected"): no activity or
    thinking panels, no live health, no turn status. The extra now declares `websockets>=10.4,<18` (owner decision:
    not `uvicorn[standard]`, whose uvloop and httptools uvicorn would auto-select, and whose uvloop setup in uvicorn
    0.29 sets the process-wide event-loop policy). The `/ws` tests
    used Starlette's `TestClient`, which never goes through uvicorn, so none could see it.
  - Guard: `tests/unit/test_console_ws_real_uvicorn.py` runs `python -m maxim serve` on a real uvicorn and upgrades
    `/ws` with a raw handshake (strict red gate, flipped in place; red in a venv holding only `pymaxim[console]`). It
    runs in the R2 extras matrix's new console cells, where `pymaxim[console]` + pytest are all that is installed, at
    the floor (fastapi 0.110, uvicorn 0.29, websockets 10.4) and the latest. Those cells select only the real-library tests, so the
    OpenAPI snapshot and contract-fingerprint tests stay in the fast suite under `.github/constraints/console.txt`.
- **Piper text-to-speech speaks again; spoken-code pairing was silent in 1.3.2** ([#1332](https://github.com/dennys246/Maxim/issues/1332), reported by maxim-pulse).
  - `PiperTTS` called the pre-1.3 piper API (`synthesize_stream_raw`, then `synthesize(text, wav_file)`), while the
    `tts` extra installs `piper-tts>=1.3.0`. Every synthesis raised `wave.Error: # channels not specified` on every
    installable version, so the pairing announcer, `maxim --tts`, the agentic runtime's voice and
    `ResponseOutput`'s speech all played nothing. `synthesize()` now joins piper's per-sentence `audio_int16_array`
    chunks (int16, mono, the voice's `sample_rate`, as before), and `synthesize_to_file()` writes the WAV format
    itself, so text with no sentence gives a valid empty file.
  - **Correction to the 1.3.2 notes:** "verified Piper voice provisioning" overclaimed. 1.3.2 verified the voice's
    *files* (pinned, sha256-checked) and that the voice *loaded*; nothing verified that it could speak, and it could not.
  - Guard: `tests/unit/test_tts_real_piper.py` drives the real piper library and the pinned voice (strict red gates,
    flipped in place; red on Linux at piper-tts 1.3.0 and 1.8.0 before the fix), plus a signature pin of the piper API.
    They run in CI's new **R2 extras matrix** ([#1335](https://github.com/dennys246/Maxim/issues/1335), its first
    slice): the `extras-matrix` job installs only `pymaxim[tts]` + pytest at the extra's floor and at its latest,
    checks the pins and that nothing outside the extra is installed, provisions the voice, and holds the cell to its
    exact roster (`scripts/extras_matrix.py`, `scripts/lane_rosters/extras-tts.json`). Every cell runs nightly and on a
    push to main, and a pull request runs the cells its diff touches. The cells are `(nightly)` jobs, so the release
    gate (`scripts/check_nightlies.py`) refuses a release while the latest nightly's cells are red. The floor is the
    extra's direct requirements; their own dependencies resolve as pip picks today.
- **`VoiceProvisioner.is_ready()` (the console's `pairing_ready`) now means the voice SPEAKS, not that it loads**
  (standard R1, [#1334](https://github.com/dennys246/Maxim/issues/1334), its first instance).
  - After loading the voice, the provisioner thread synthesizes a short fixed phrase once and arms only on non-empty,
    finite audio that is not silence (its peak above 100 of int16's 32767); a voice that loads but cannot speak
    (#1332's shape) keeps the sign-in page on the paste path and is retried with backoff, warning once and then at
    DEBUG. `PiperTTS.synthesize` now raises `ValueError` on non-finite samples instead of letting piper's int16 cast
    turn them into silence. `is_ready()` returns that cached verdict and never synthesizes, since
    `console/server.py::_pairing_of` calls it on every unauthenticated `/api/hello`. Users may see: a robot whose voice
    loads but cannot speak now stays on the paste sign-in instead of offering a spoken code.
  - Guards: `tests/unit/test_tts_voice_provisioning.py::test_a_voice_that_loads_but_cannot_speak_never_arms`,
    `::test_the_provisioner_synthesizes_once_and_is_ready_never_synthesizes` (strict red gates, flipped in place) and
    `tests/unit/test_tts_real_piper.py::test_the_voice_provisioner_arms_on_a_voice_that_really_speaks`.
- **`NAc.load_state` clamps every restored bias map to its live writer's range** ([#1102](https://github.com/dennys246/Maxim/issues/1102)).
  Every writer clamped, but the load path restored `reward_bias`, `goal_reward_bias`, `cluster_reward_bias` and
  `percept_valences` with `float()` only, so a pre-clamp, hand-edited or corrupt `nac.json` (and `load(apply_decay=False)`
  or a file with no `saved_at`) loaded a negative `reward_bias` or an above-cap value that lasted until a decay tick.
  One table, `NAc._load_bounds`, now gives each map its writer's range (`[0, max_reward_bias]`, `±max_reward_bias`,
  `±max_cluster_reward_bias`, `±max_percept_valence`, `[-max_cluster_fear, 0]`, fear's existing clamp folded in), a
  `reward_bias` that clamps to 0 is dropped as `credit_node` drops it, and the clamped values are counted in one
  WARNING beside the non-finite drop. Behaviour tier: invariant. Values that now load clamped, with the WARNING: a
  state folded by `hivemind.merge.nac_merge_many` (it caps neither `reward_bias` above nor `goal_reward_bias` at all,
  docs/bugs D85, still open), an ingested `reward_bias` above `max_reward_bias` (ingest admits up to 1.0) that reached
  a file without passing `nac_merge`, and a file saved under a higher cap through `create.nac(**config_kw)` and
  loaded under a lower one. `nac_merge` clamps to its own default caps, not the receiver's `NACConfig` (unchanged);
  the load clamp is what applies the receiver's. A file written before #746 that holds `reward_bias` 0.0 keys now
  loads without them, which is harmless: a missing key reads 0.0. "Zero is absent" holds only for `reward_bias`, as
  in the writers: a loaded positive fear clamps to a kept 0.0 key. In-range state round-trips unchanged. Guard:
  `tests/unit/test_nac_load_clamp_1102.py`.
- **The SCN's coupled oscillator observes each tool outcome once, not twice** (NAc credit path, [#1363](https://github.com/dennys246/Maxim/pull/1363)). With a
  temporal-credit distributor wired, `ToolPainBridge`'s persistent signature-keyed SCN entry and the distributor's
  per-event entry both called `SCN.register`, and each fed the oscillator. The bridge's entry now passes the new
  `register(..., observe_oscillator=False)` when a distributor is wired. The bins are unchanged: both entries stay,
  and the signature entry still persists across sessions. Guard: `tests/unit/test_nac_credit_path_a2.py`.
- **A cluster bias's credit source no longer outlives the bias** ([#1363](https://github.com/dennys246/Maxim/pull/1363)). The per-tick decay prune, the wall-clock decay
  prune and `load_state` now drop `_cluster_reward_source` entries with no matching `_cluster_reward_bias`; a stale
  source turned a later credit from a different branch into `"mixed"` and narrated a bias that no longer existed.
  A loaded file with orphaned sources logs one warning with the count. Guard: `tests/unit/test_nac_credit_path_a2.py`.
- **NAc's per-event outcome statistics are bounded by its links** ([#1363](https://github.com/dennys246/Maxim/pull/1363)). When `_enforce_limits` evicts the last causal
  link of an event signature, that signature's empty `_links` slot and its `_event_outcome_welford` state go with it,
  so they no longer grow with every signature ever seen. This also resets that signature's variance history:
  `get_action_risk_profile` restarts for it if it is booked again. Guard: `tests/unit/test_nac_credit_path_a2.py`.
- **NAc correctness: non-finite credit, eligibility locking, per-tick decay
  isolation and `reward_bias` keys** (behaviour change: new `ValueError`s for direct callers;
  [#1365](https://github.com/dennys246/Maxim/pull/1365)).
  - Every NAc credit/update entry point (`credit_node`, `update_cluster_reward`, `credit_operant_reward`,
    `credit_goal`, `record_percept_valence`, `record_cluster_fear`, `update_eligibility`, `distribute_reward`)
    and `TemporalCreditDistributor.distribute` raise `ValueError` on a NaN/inf input. The clamps had stored a NaN
    reward as FULL aversion (`max(-cap, min(nan, cap)) == -cap`). On load a non-finite stored value is dropped
    with one warning: a stored NaN was never pruned and gave the widest threshold override.
  - `TemporalCreditDistributor` reads traces through the new `NAc.eligibility_snapshot()`, copied under NAc's
    lock. It had iterated `nac._eligibility` under its own lock while `decay_eligibility` deleted keys, which
    raised "dictionary changed size during iteration". `NAc.decay_all` now takes the lock.
  - Agent-loop section 8.5 runs each per-tick NAc decay on its own and reports a failure in the Stage-1 form
    under its own site. One raising had skipped every later decay, every tick, behind a DEBUG line.
  - `credit_node` and `update_eligibility` refuse an agent id holding `:`. `reward_bias` persists as
    `"<agent_id>:<node_id>"`, split on the first `:` by `load_state` and the hivemind readers, and node ids may
    hold `:`. The bundle wire format is unchanged.
  - `NAc.get_version()` returns the format `save()` stamps (it said `"1.0"`), and the dump/save docstrings no
    longer name `"1.2"`. `NACConfig.decay_interval_hours` is marked dead (nothing reads it), and the
    never-read `NAc._last_decay_time` is deleted.
  - Guards: `tests/unit/test_nac_correctness_a1.py` +
    `tests/unit/test_loop_section_extraction.py::test_bio_tick_one_raising_decay_skips_none_of_the_others`.

## [1.3.2] - 2026-10-16 — "Decomposition"

The decomposition release: the agent loop is taken apart under characterization tests, and the ratchets
and gates that keep it apart are added, with **no new behavioural claim**. Breaking, but a patch release
by owner decision (2026-10-16): each break below names its migration.
- **Read the Security section first.** It is breaking and lists the upgrade steps.
- **The decomposition.** `runtime/agent_loop.py` went from 5,543 lines (v1.3.1) to 3,363. Setup, the
  pre-tick gate, perception, planning, the substrate tick and the proposer family now live in their own
  modules (`runtime/loop_*.py`, `runtime/substrate_proposal.py`). Characterization goldens pinned every slice
  before it moved. A function-length ratchet, per-package and per-file coverage floors, and mypy on the composition layer now
  hold the line, and 1.4.0 is hard-gated on the rest of the decomposition (#1300).
- **Evidence.** Each sim report stamps the code, model and context budget it ran under. The ledger is
  machine-readable, an evidence gate checks every status change, and a typed abort is never evidence. On
  the ledger since 1.3.1:
  - T1-16 (Exp 63) is EARNED, narrow: carried memories take part in recall across sessions, on the
    current goal-keyword ranker (one run, mistral-7b). That is storage into recall, not a behavioural
    claim, and it supersedes Exp 10 (T1-1).
  - T1-13, T1-14 and T1-15 (Exp 60/61/62) are PARTIAL. T1-13 matched its no-bio floor in B1. T1-14 and
    T1-15 match it analytically (BF2, not run).
  - T1-2 (Exp 37) ships STALE under the committed exception `release-1.3.2-T1-2`.
  See "Evidence status at the cut".
- **Defects fixed at their seams:**
  - a tool failure is booked once, with its surprise;
  - the Cerebellum's forward models are saved where they are loaded;
  - the SCN and Hippocampus survive concurrent capture;
  - a sim stops the DefaultNetwork it started;
  - the narrator hears the agent, and the agent is offered only its own tools;
  - the internet policy fails closed on an unreadable robots.txt (#966–#968).
  Mechanisms that never earned weight are marked Dormant instead of left implying they work.
- **The Console (contract 0.6.0):** run history and health, stall detection, per-action credit
  (`actions.jsonl` 1.2) and verified Piper voice provisioning. The wheel ships the maxim-pulse v0.4.0 bundle.
- **Open issues:** 34 at `v1.3.1`, 118 at this cut.

### Security — a leader fails closed (breaking, with a migration)

- **Before:** a machine with no role signal became a leader, bound to every interface. A leader with no mesh key
  served every route unauthenticated (`_check_auth`: no key meant "allow"); the CLI's "proxy will run without auth"
  warning fired only on an exception that never happens. Every leader `setdefault`-ed `MAXIM_ALLOW_REMOTE_UPDATE=1`,
  so `/v1/admin/{update,install,restart,llm-swap}` were open whenever auth was. `/v1/debug/*` skipped auth for a
  loopback peer, and a cloudflared tunnel delivers every internet request from `localhost`, so a tunnelled leader
  served `/v1/debug/logs`, `last-requests` and `deps` to anyone with its hostname. The leader's llama-cpp-server
  listened on `0.0.0.0` with its key in argv (readable through `ps`).
- **Now:**
  - **The default role is `solo`** (`role.py` rank 7). A leader needs `MAXIM_ROLE`, `config.json::role` or a
    cloudflared config. A machine that lands on the default but holds a mesh key logs `role_default_with_mesh_key`.
  - **A leader with no usable key refuses to start** (`tunnel/keys.py::require_leader_key`: missing, empty, short,
    non-ASCII, or group/world-readable), exits 2 and names the key path and the fix. This applies to the CLI, the
    Python API's auto-spawn and the model swap.
  - **The proxy's auth is a type.** `start_leader_proxy(*, auth: ProxyAuth, bind_host: str, ...)` replaces
    `api_key=`, and there is no unauthenticated default. An unconfigured handler refuses every request.
  - **Loopback is never authentication**: debug routes need the key.
  - **Remote admin needs a bearer proxy AND an opt-in:** `proxy.allow_remote_update` (new, default `false`;
    `CONFIG_FORMAT_VERSION` 1.2 → 1.3) or its env override `MAXIM_PROXY_ALLOW_REMOTE_UPDATE`. The legacy
    `MAXIM_ALLOW_REMOTE_UPDATE` is IGNORED with a warning: older leaders set it themselves, and a remote
    `peer restart` (`os.execv`) carries that value into the new process. One check, `_admin_refused`, serves all four
    routes. Accepted values are the config loader's `1/true/yes/on`; `t`/`y` no longer count.
  - **The leader's llama-cpp-server binds `127.0.0.1`.** The LeaderProxy (:8099) is the one network ingress. The
    key goes in the child's env, and `HOST`/`PORT`/`CONFIG_FILE`/`api_key` inherited from the parent are scrubbed.
    After spawn, and before reusing a server another process started, the server is checked from outside: a keyed
    server answering without the key, or an unauthenticated one reachable on the LAN address, raises
    `LLMServerExposureError`.
  - **A port held by anything that answers without auth** is refused (`start_leader_proxy_for_role`). It is probed
    WITHOUT the key, so the probe itself never discloses it. A listener that refuses with 401 (another leader
    process) is shared, with a warning; a local process that squats the port AND answers 401 would still receive the
    keys peers send through the tunnel. Proving the listener's identity is backlog M58 (challenge-response).
  - **Security refusals share one base, `maxim.exceptions.LeaderRefusal`** (`LeaderKeyError`, `ProxyAuthError`,
    `LLMServerExposureError`, all `RuntimeError`s). Server mode (`--mode server`) exits 2 on one. So do the robot
    runtime's LLM-worker start and the research orchestrator's LLM init, which used to degrade to "run without the LLM".
  - **Spawn and hot-swap decide the server's key through one helper** (`_server_key_for_role`, on
    `role.resolved_role`), so a Python-API leader's swapped server is keyed like its first.
  - **Readers of the role with `MAXIM_ROLE` unset** (`llm_server._model_state_file`, `peer/drain_state`) ask
    `role.resolved_role` instead of assuming leader.
  - `maxim doctor` fails a leader that could not start, shows remote admin (leader only, and the ignored legacy
    variable), and runs the startup exposure check on a live :8100 server.
  - `maxim peer llm --status` and the B1 rig check send the key; debug routes no longer answer without it.
  - **`maxim oasis serve` without a key refuses on any bind**, loopback included, unless `--insecure`.
  - **Error responses close the connection**, so an unread request body can no longer be parsed as the next
    request on a kept-alive connection.
- **Migration, per leader. Do it ON the leader, then cold-restart it.** Do not `maxim peer update && maxim peer restart`
  into this release: the restart re-executes with the old process's environment, and a leader whose key is missing or
  too open now exits 2 with no remote way back. Run `maxim doctor` there first.
  - If it was a leader only by default: `maxim config set role leader`. Its persisted `active_llm_model.leader.txt`
    and `drained_nodes.leader.txt` are read again once it is a leader. A box that stays solo by default reads the
    `.solo` files, and with a cloud API key in its env and no `llm.profile`, the solo cloud auto-detect may select a
    cloud model.
  - If it has no key: `maxim tunnel key rotate` (then `maxim peer key set <key>` on peers).
  - If the key file is too open: `chmod 600 ~/.config/maxim/api_key`.
  - To keep `maxim peer update|install|restart|llm`: `maxim config set proxy.allow_remote_update true` (dry runs
    included). `MAXIM_ALLOW_REMOTE_UPDATE` no longer counts; `MAXIM_PROXY_ALLOW_REMOTE_UPDATE` accepts only
    `1/true/yes/on` (`t`/`y` are refused).
  - Peers that dialled `http://<leader>:8100` directly move to `:8099`.
- Guards: `tests/unit/test_leader_fail_closed.py`; each test was proven by deleting its mechanism.

### Evidence status at the cut (owner decisions 2026-10-14 and 2026-10-15)

- **T1-2 (Exp 37, cross-session behavioural delta) ships STALE.** Its "prompt construction change" trigger fired
  on 2026-10-02 and the row was not re-fired. The committed exception `release-1.3.2-T1-2`
  (`docs/experiments/evidence_exceptions.json`, a new `kind: "release"` clause that `scripts/lint_evidence_gate.py`
  checks) covers this release only. The row carries no EARNED claim. Cite the cross-model Goldilocks map only with
  L8's caveat: unverifiable, not refuted. The owed re-fire is L8's dose-response design in 1.4
  (`docs/plans/baseline_floors.md` Stage B4).

- **The survival-world rows T1-13, T1-14 and T1-15 are PARTIAL: each matched its no-bio floor** (baseline floors
  B1; rule BF2 says a claim earns only over a floor without the bio stack).
  - **T1-13 (Exp 60): `PARTIAL 2026-10-14` (narrow: floor matched)**, measured
    ([#1283](https://github.com/dennys246/Maxim/pull/1283), verdict `FLOOR_MATCHED_Q`). On the same state keys, a
    tabular Q-learner also escaped 8/8 at the first post placement, as FEAR did. Random escaped 2/8.
  - **T1-14 (Exp 61): `PARTIAL 2026-10-15` (narrow: floor matched, analytical)** and **T1-15 (Exp 62 rung A):
    `PARTIAL 2026-10-15` (rung A: floor matched, analytical)**, an owner decision applied without a rig run:
    a tabular learner given the same transferred prior matches the receiver by construction (owner exceptions
    [#1294](https://github.com/dennys246/Maxim/pull/1294), ledger [#1296](https://github.com/dennys246/Maxim/pull/1296)).
  - **What stands:** every FEAR-versus-ABLATED contrast, each row against its own ablated or control arms.
    **What no longer stands:** that these rows show behaviour beyond a no-bio learner. The next survival
    rungs (E1 to E3) need a contingency the floor can lose.

### Added (console run history + health — contract 0.6.0)

- **The Console can open past runs.** Five read-only routes: `GET /api/runs` (newest first, keyset-paged),
  `/api/runs/{session_id}` (the report — never the `aut_*` substrate files), `/api/runs/{session_id}/actions` (in
  order, header-skipped), `/api/health` and `/api/health/degraded`. All bearer-gated, refused under sandbox mode, and
  tagged `history` for PR 4's viewer/operator split. `session_id` is the sim session id (the `sim_reports` dir name);
  the console's own run id shares its format, and the join from a console run is the `/ws` `run` event's
  `sim_session_id`. Identity gains three seams: `runs`, `health` (live only while this server samples) and
  `degraded` (live whenever it serves, so a device that does not sample still shows it). Contract 0.5.0 → 0.6.0,
  additive.
- **What is DORMANT, said plainly.** Three producers this contract reads are not in this release, each pinned by a
  strict red gate in `tests/unit/test_console_run_history.py`: (1) **stalls** — CLOSED by the stall-detection
  bullet below; with no agent loop running, `/api/health` still reports `stall_detection: false` so an empty `stalls`
  reads as unknown, not healthy; (2) **per-action credit** — CLOSED by the `actions.jsonl` 1.2 bullet below; runs
  written before it read `credit_recorded: false` (the reader keys it off a 1.2 header, never off key presence); (3)
  **the per-run event trail** — nothing writes `events.jsonl`, so the `/events` route is NOT in 0.6.0 and ships with its
  writer.
- **Per-action credit is now recorded (`actions.jsonl` 1.2), closing dormant producer (2) above.** `ActionRecord`
  gains three optional trailing fields, `rpe`, `pain` and `nac_failure_booked`. `InstrumentedExecutor` copies them
  off the `ToolOutput` the executor stamped, `RecordingSink`'s compression keeps them, and `save_action_log` writes
  them under a 1.2 header. A run's actions in the Console now show whether the tool-pain bridge booked each failure,
  and with what surprise and pain. Runs written before this read `credit_recorded: false`, which means unknown, not
  none. Gate: `tests/unit/test_console_run_history.py::test_a_bridge_booked_failure_reaches_the_console_with_its_credit`
  drives a real bridge-booked failure from the executor to `run_store.page_actions`.
- **Stall detection is live: a stuck planning turn, judged on the canonical stall surface. This closes dormant
  producer (1) above.** Owner decisions, 2026-10-14:
  - A stall is a planning turn outstanding past the threshold with no live call. It is not loop idleness, which
    false-stalled whenever the loop waited for a human.
  - The threshold and suppression come from the canonical stall surface.

  How it works:
  - `run_agentic_loop` carries `loop_state.loop_liveness_scope`, which keeps one liveness entry per run. While any run
    is alive, it registers the process heartbeat monitor's loop-state hook, and it clears the entry in a `finally`.
    `pre_tick_gate` records the run's `llm_worker`.
  - `LLMWorker.outstanding_attempt_s` reports how long the latest planning attempt has been waiting on the provider
    (queued or running). A result the provider returned but the loop has not consumed yet, for example while paused,
    is not outstanding.
  - The heartbeat flags a stall only when that age exceeds `compute_stall_threshold` and `stall_suppression` finds no
    live planning-lane call.
  - The floor is `MAXIM_HEARTBEAT_STALL_S`, now clamped to 5–3600 (a non-number falls back to 30). There is no
    lane-timeout ceiling. Tier: innate prior.

  Removed:
  - the heartbeat's own hardcoded 30 s idle rule and its "large lane had calls" precondition;
  - `HeartbeatMonitor(stall_threshold_s=...)`;
  - the CI grep's `heartbeat.py` allowlist.

  This completes `stall_detector_timeout_awareness.md` Stage 2. Operators with `MAXIM_HEARTBEAT=1` will now see
  `heartbeat_stall` WARNINGs, which never fired before. Waiting for a human, a long tool and quiet perception are never
  stalls. A loop that stops submitting altogether is not caught; that is #1272, along with the floor's tier trigger.

  Gates:
  - `/api/health` end to end: one stall for a turn stuck past the threshold; none with a live call, no turn, or a
    young turn;
  - `tests/unit/test_loop_liveness.py`, which includes a real `LLMWorker`.
- **Run ids go through a new resolver, `console/run_store.py`, never `utils/paths.resolve_run_dir`.** The old one
  returns any directory for a path-like argument, searches the CWD first and follows symlinks out of `sim_reports`
  (its docstring now says so). Ids are `[A-Za-z0-9_-]{1,64}`; every open is anchored to a directory fd (root, then
  the run dir with `O_DIRECTORY|O_NOFOLLOW`, then members) so a run dir swapped for a symlink cannot be followed;
  members are opened by fixed name, non-blocking, and refused unless a single-linked regular file; every refusal is
  the same 404. Hostile contents (deep nesting, non-objects, wrong types) never 500. Paging cursors are opaque,
  HMAC-signed per process, bound to run and file, and must land on a line boundary. Hosts without anchored opens
  (Windows) report the `runs` seam closed rather than serve a weaker boundary.
- **`maxim serve` samples health** (never under sandbox — the gate is at the producer, so `/ws` cannot leak what
  REST refuses). Snapshots go to OPT-IN `/ws` kinds `health` and `health_stall`, published without a `run_id`: a
  client that never names them sees no change, and naming them in `SubscribeFrame.kinds` ADDS them to whatever else
  it receives (`{"kinds": ["health"]}` = everything plus health), never narrows the stream. The
  console keeps `<data_home>/console/health.jsonl` (`utils/paths.console_health_log`): snapshots downsampled to one a
  minute, stalls always, swallowed exceptions as per-site count deltas, every record `_format_version`-stamped,
  retained 7 days or 50 MB, aged out on time as well as size. Snapshots are allow-listed (gpu, cpu, memory, disk
  without its path, lanes, loop); exception samples are truncated and scrubbed of home paths, URL credentials and
  token-shaped strings. All disk I/O runs on the log's own writer thread, which survives any bad record; appends
  and the age-out rewrite hold a `filelock.FileLock`; an unreadable file is skipped with a warning; shutdown is
  bounded even with a full queue; any record it could not persist is counted in `/api/health`'s
  `dropped_records`. One log per file per process, shared by every console app (each app brings its own `/ws`
  publisher, so a sandbox app on the same data home cannot silence another's stream); start/stop of the log and
  of the shared monitor are serialized, so an app arriving as the last one leaves always gets a live writer and
  sampler. `stall_detection` is read live, so it turns true the moment the agent
  loop registers its hook. `build_app(health_monitor=False)` stays the default for tests and embedders.
- **Two producer seams.** `HeartbeatMonitor.register_listener(fn(kind, data))` (plus `is_running`,
  `has_loop_state_hook`) and `utils.logging.register_swallow_listener(fn(site, exc_type, exc))`, Stage-1 sites only.
  Listeners rather than log handlers: the heartbeat logs at DEBUG and a site's repeat swallows log at DEBUG, so a
  handler would miss the snapshots and undercount every site to 1. A raising listener is contained (and the swallow
  seam warns once per listener).

### Added (baseline floors B1, PR-A)

- **A `SubstratePolicy` can pick the substrate proposal in place of `NAc.recommend_action`.**
  `propose_via_substrate(..., policy=None)` runs the same filter, encode, cluster note, situation cue and pain
  tick, then asks the policy instead of `recommend_action`. The policy sees this tick's `available_tools`, its
  clusters and a read-only copy of the world channel values the encode used, and nothing of NAc or the drives,
  so a baseline policy cannot read Maxim's learning. Its pick is validated (`SubstratePolicyError` for a tool
  outside `available_tools`, non-mapping params or a non-finite confidence); `None` means idle, never a fallback.
  Threaded through `run_agentic_loop(substrate_policy=)`, `loop_substrate.substrate_tick` and
  `minecraft_harness.run_minecraft_aut` / `_loop_kwargs`, each forwarding it only when given, so a run without a
  policy is unchanged. NAc still books credit from the executed pick (the policy only never reads it), and a
  raising policy ends the loop. No production caller yet: the B1 floor harness is its first
  (`docs/plans/baseline_floors.md` §B1, #1224).

### Added

- **Piper voice provisioning, and a way for a device to arm spoken-code pairing only once it can speak (#1268
  follow-up F1). These are CAPABILITIES with no pymaxim caller yet.** The device bootstrap that wires them is owed in
  maxim-pulse's Reachy app, or in the pending device-console facade.
  The Reachy app's spoken-code pairing used a Piper voice that nothing provisioned. `models/audio/tts.py` documented a
  manual `wget`. Without the voice, the announcer failed silently while the sign-in page told the owner to listen.
  - **Pinned voices.** Every `TTS_MODELS` voice is pinned to one HF commit of `rhasspy/piper-voices`, with size and
    sha256 per file. Each was computed by downloading and hashing the file; how to re-pin is in a comment.
  - **Verified downloads.** `download_file(expected_sha256=)` verifies the download before the atomic rename. It
    also verifies a file that is already present and replaces it on a mismatch. Without a hash, a present file is
    trusted as before, so the LLM GGUFs are unchanged. `download_tts` passes both checks and stops at the first
    failed file.
  - **`ensure_tts_voice`.** The new `models/download.py::ensure_tts_voice` hashes the present files, then runs the
    storage preflight and asks for consent. It takes the voice's OWN lock, so a GGUF download holding
    `download.lock` never blocks a robot's sign-in voice.
  - **`VoiceProvisioner`.** The new `models/audio/tts.py::VoiceProvisioner` retries in the background with backoff
    until the voice is provisioned, `piper` is installed, and the voice LOADS. `TTSEngine.load()` makes the load
    eager.
  - **`build_app(pairing_ready=)`.** It is read on every request: until it returns True, `/api/hello` reports
    `pairing: "none"` and `/api/pair/*` refuse with 409. A raising callable fails closed. So a robot that booted before Wi-Fi offers only the paste
    path, and the by-ear path appears once the voice loads, without a restart (owner decision 2026-10-14). There is
    no contract change.
  - **Desktop.** A plain `maxim serve` never provisions a voice. `PiperTTS.is_available` now probes `piper` through the
    canonical `optional_dependency_available`, and `size_mb` reads the real ~63 MB.

  Gates: `tests/unit/test_tts_voice_provisioning.py` and `tests/unit/test_console_pairing.py::TestArmWhenReady`.

- **A sim report now records which models answered its LLM calls, its scenario inputs and its session
  (baseline floors B0, `docs/plans/baseline_floors_b0.md`).** `report.json`'s `provenance` gains
  `provenance_schema: 2`; `llm_calls` (per router serial: each served call's provider, model, backend
  kind, endpoint, served id, seed and whether the backend honours it, temperature and count, plus the
  router's started/terminal-outcome counts), the joined model `identity` and `identity_source`
  (`local_file` SHA-256 of an owned server's or the in-process backend's GGUF, `server_reported`
  `/v1/models` id, or `provider_name`) and the owned server's actual KV-cache type; `sampling_complete`,
  `model_changed_during_run`, `concurrent_sims`, `leader_disk_heads`, `scenario_inputs` and
  `scenario_sha256`, `global_seed` and `session_index`. Every `LLMRouter` takes a serial at construction and
  each dispatch records exactly one terminal outcome (`models/language/call_accounting.py`); the report
  covers only the sim's own window. It does NOT say which model served the agent under test
  (`aut_model_attribution: "not_established"`): part of the AUT runs on the narrator's router today (#1228)
  and per-agent call identity is unreliable (#1227). The evidence gate checks the new fields on any record
  whose executed code writes schema 2, read from that commit's source, never from the record.
  `run_provenance` takes two new required keyword arguments, `adopted` and `goal`.

### Changed

- **The simulation's TTY read loops moved to `simulation/tty_stdin.py` (1.3.2 orchestrator decomposition, slice 0;
  owner decision SF-4, 2026-10-13).** `start_simulation_mode`'s nested raw-mode stdin reader and its post-sim
  "new goal or Enter" raw prompt loop are now the module functions `stdin_reader_raw` and
  `read_post_sim_goal_raw`, moved verbatim apart from the closure-to-keyword-parameter rewrite (the post-sim
  goal is now the return value), with the escape-sequence keymap and the terminal-restore atexit/SIGTERM hook
  they own. No behaviour change. The module holds only TTY read loops and is on the coverage exclusion list
  (`scripts/coverage_exclusions.json`, with an `excluded_statements` ledger entry of 204), because every
  line needs a real TTY; `start_simulation_mode`'s length pin drops 3227 -> 3003. The non-TTY line reader and
  the command parser stay in `orchestrator.py`, and `tty_stdin.py` joins CI's targeted mypy set. Guards:
  `tests/unit/test_tty_stdin.py`, and `tests/unit/test_orchestrator_source.py` (every function of a module the
  decomposition extracts into is a registered part of the run's source).
- **`tool_dispatch.record_outcome(bridge_booked=)` is now a required keyword (#1221, owner decision TF8 step 3).**
  #1200 Stage 2 shipped it with a temporary `None` default while Session A landed `agent_loop.py`'s two call
  sites (#1231); with every caller now passing it, the default is dropped, so a caller that forgets the stamp is a
  `TypeError` instead of a silent double-booked failure. The strict red gate flips and the AST caller guard's
  allow-list is gone; tests that call `record_outcome` directly pass `bridge_booked=None`.
- **An affordance tool's declaration and cause are read through public accessors (#1195).**
  `ModulatorAffordanceTool` gains read-only `affordance_name`, `affordance_schema` and `acting_entity`; the
  executor's GL2a record (`Executor._outcome_start`), `tools/discovery.py` (twice), `simulation/foundry.py` and
  `always_active_sem_tools` use them instead of `getattr` on the privates, where a rename would have silently
  emptied a record's drives and cause or skipped an affordance. No behaviour change; a structural test holds
  every module outside `tool_bridge.py` (in `src/`, `tests/` and `scripts/`) to the accessors, and two test doubles
  that mocked the private now mock the accessor on a spec'd tool.
- **The loop controller and loop state report every swallowed exception (#1134; fail-loud Stage 1 instrumentation + the
  Stage 4 lock, Stage 3 narrowing not attempted).**
  `runtime/loop_controller.py` (the prompt reset, the input-to-memory record, the pre-fetch) and
  `runtime/loop_state.py` (the state persistence, the B4 prior-attempt retrieval) each had a bare
  `except Exception: pass` or a broad handler that logged without an event; all five now report through
  `log_swallowed_exception` (a WARNING the first time each site fires, then DEBUG, plus the `swallowed_exception`
  event the fail-loud gate counts), with the same fallback as before. Both files join the swallow lint's
  `MEASUREMENT_PATH`, so they stay at zero.
- **A tool failure that ran is now booked once, by the tool-pain bridge, with its surprise (#1200 Stage 2;
  owner decisions TF1–TF9).** Before, no production executor booked a failure through the bridge (none is
  built with a pain detector): a failed tool booked only `tool_dispatch.record_outcome`'s NEGATIVE `tool_result`
  link, and `ToolOutput.rpe` was `None` for every failure. Now a returned or raised failure books ONE attributed NEGATIVE on the invocation's own NAc event
  (`ToolPainBridge.record_tool_failure`), the executor stamps the booked signature on the new
  `ToolOutput.nac_failure_booked`, and `record_outcome` (new `bridge_booked=` keyword) skips its own NEGATIVE
  only when that signature equals its own. A compound (`tool:use:<action>`) or aliased signature keeps
  dispatch's link AND gains the bridge's NEGATIVE under the bare or canonical name (`use` is the survival
  world's main action, so the cut almost never fires there); human-driven calls (TF3) and bridge-less executors
  book exactly as before. The bridge adds no reflexion, temporal event, SCN
  registration or CAUSES edge for a failure (TF4, TF5); an executor composed with a pain detector
  (`build_executor(pain_detector=)`, which no shipped builder uses) LOSES those four on its failures, because
  the bridge books before the detector's signal reaches `_on_pain`, whose tool branch is now Dormant for that path. **Visible effects:** a booked failure carries `rpe` (≈0.5 for
  a fresh link), so its Hippocampus capture is encoded with that surprise (on the `fear_water` arm the failed
  `flee` capture's `encoding_tag` goes 0.0 → 0.5; `tests/fixtures/gl2a_trio_golden_v1.json` regenerated on the
  fix commit); its NAc trace moves from `tool_result` / `failure:<error>` to `result` / `tool:X:negative` (so
  `predict_outcome` shows the signature, not the error text, and hivemind bundles carry `result:negative`:
  content, not format); action selection on `fear_water` is byte-identical. Readers that COUNT links see a
  failure as one `tool:X:negative` link where distinct error texts used to mint one link each:
  `PlanHistoryBridge`'s per-tool success rate rises (it counts links, not observations, a pre-existing defect
  now filed separately), and `harm/tool_predictor` and `discovery`'s caution cross their 0.3 confidence
  threshold after fewer failures. **Speculative prefetch calls
  (`executor.speculative_calls`) now book neither valence (TF9)**, which also removes their former POSITIVE
  `tool:read_file` / `tool:glob` links. The `write_file` overwrite retry's first attempt, failures on the
  agent-fallback path, the classic loop, the foundry and the sandbox gain a bridge NEGATIVE with no dispatch
  twin. The interactive-gate invariant now names `record_outcome` and `PlanHistoryBridge` as ungated writers
  (TF6). `bridge_booked` defaults to `None` only until Session A's two `agent_loop` call sites pass it (TF8).
- **A failed tool call is no longer booked as a success by the next success of the same tool (#1207).**
  `ToolPainBridge` attributed every outcome by tool SIGNATURE, so a success also booked every other pending
  `tool:X` event inside NAc's 300 s window, and nothing retired the pending event of a failed or never-run
  invocation: one failure followed by one success booked two positives. The bridge now books each outcome
  on its own invocation's event id (`NAc.record_outcome_full(attributed_event_id=...)`; the causal link is
  still keyed on the signature, so confidence accrues as before), `ToolPainBridge.finish_invocation`
  retires the invocation's NAc pending event (new `NAc.discard_pending_event`), and the executor starts an
  invocation only once it will run (after the inactive-scene and unregistered-tool gates), so a call that
  never ran queues nothing. Positive credit for tools that fail and then succeed falls to the true count.
  Never-run calls now stamp `ToolOutput.pain = None` ("not measured") instead of `0.0`, and with a pain
  detector wired (no production builder wires one) they no longer book `tool:X:negative`, an RPE or a
  reflexion (owner decision TF2: only tools that ran earn failure credit). NAc event ids gain a sequence
  suffix so they stay unique within one clock tick, and the `--debug nac` tracer also traces
  `record_outcome_full`, so tool outcomes stay visible. (`docs/plans/tool_failure_credit.md` Stage 1)
- **`agent_loop` decomposition, slice 5: each pass's perception moves to `runtime/loop_perception.py`** (roadmap
  1.3.2 §"The decomposition"; internal). Sections 1.1-1.16 of `run_agentic_loop` (§1.1 imagination, §1.15
  auto-sense, §1.16 audio orientation with its sim-only orienting reflex and the B1 escalation) are now one call,
  `perceive(...)`, which runs `imagine`, `auto_sense` and `orient_to_audio` in the inline order and returns a frozen,
  runtime-ephemeral `PerceptionOutcome(imagination_results, auto_sense_text, audio_escalate)`; the loop unpacks it
  into the locals §1.2 and §6 always read, and `sim.next_observation` and `state.update(observation)` stay at the
  call site. A pure move with no behaviour change: each body is AST-identical to the inline block, the loop
  selection golden, the slice-0 to slice-4, #1133 and #963 characterization and the Exp 60/61/62/R3 offline verdict
  reproductions stay green, unchanged through the move (the rule-(c) step retargets two of their patch seams), and `tests/unit/test_loop_perception_characterization.py` (written before
  the move, through the public entry on the LLM-primary path) pins the three sections and where their outputs land
  (the exact `auto_sense_context` at submission, the B1 minimal context, the azimuth world-set on the real
  `bodies/reachy_mini_infant`), raising those 128 statements' coverage from 27% to 100%. It also pins, unchanged,
  the percept-text divergence filed as [#1202](https://github.com/dennys246/Maxim/issues/1202): an attribute-style
  observation with `cli_input` and no `transcript` feeds imagination and enrichment but is not auto-sensed.
  `run_agentic_loop` shrinks 2,717 → 2,429 lines; `loop_perception.py` joins CI's mypy set and the swallow lint's
  measurement path. The same PR closes the decomposition's import-direction rule (c): no `runtime/loop_*.py`
  module, and no runtime module they import (transitively, a set the guard derives rather than lists), imports
  `agent_loop` any more (an AST guard in `tests/unit/test_loop_setup.py` holds it). **Import
  change:** `resolve_llm_loop_overrides` moved to `maxim.runtime.loop_setup`, and `agent_loop`'s private
  `_record_outcome` re-binding of `tool_dispatch.record_outcome` is gone, with no re-export; a test that replaces
  either patches `loop_setup.resolve_llm_loop_overrides` or `tool_dispatch.record_outcome`.
- **Robot motion pain is booked on the movement that caused it, once (#1209).** `PainCircuitBridge` (built
  by the Default Network, fed by `embodied_runtime/movement.py`) booked its outcomes by movement SIGNATURE, so
  one pain also booked every other pending event with that signature inside NAc's 300 s window, and nothing in
  the bridge retired the NAc event of a movement that was replaced, timed out or completed with learning off.
  The look_at path starts movements and never completes them, so `look_at:dy=..:dp=..` events piled up and one
  pain booked NEGATIVE onto each of them. The bridge now books on its pending movement's own event id
  (`record_outcome_full(attributed_event_id=...)`, same outcome signature, so the learned links are the same
  ones) and retires the event whenever the movement ends (`NAc.discard_pending_event`, from #1207), including
  when booking raises. The pending movement is one record (signature, event id, start, context), read once per
  pain and cleared only if it is still current, so a pain handled on the bus thread can no longer retire a
  newer movement the command path started; if `record_event` raises, nothing is left pending. A pain whose
  event was already consumed or aged out is no longer counted or logged as attributed. Expect learned motion-
  pain gates to build more slowly on the robot: one pain now adds one observation, not one per piled-up look_at.
- **The preemption scaffolding is marked Dormant (#1179; owner decision TR1; docstrings and a comment
  only, no behaviour change):** `runtime/preemption.py` (`PreemptionCircuit`, `ExecutionTracker`),
  `MaximAgent.wire_preemption` and `tool_dispatch`'s `capture_before` guard now say they were never wired,
  so a reader no longer concludes that pain can preempt an action. Nothing constructs them; the
  `maxim.runtime` re-exports stay. The loop's dead `check_hold` branch is left for the decomposition.
- **The heartbeat no longer records the host's network (#1166).** `system_metrics.collect_network_interfaces`
  records `network.hostname` as the machine's first DNS label, never the full name: macOS appends the
  DHCP-supplied search domain (an ISP and a region) and can adopt a reverse-DNS name that encodes the WAN
  address; such a label records as `"ip-encoded"`. `network.local_ip` is kept only when it is private (RFC 1918 /
  IPv6 ULA), loopback or link-local, otherwise `"non-private"` (CGNAT 100.64.0.0/10 included). `wifi.ssid` is
  gone from the record. The record reaches `MAXIM_LOG_FILE` (the heartbeat is always on in leader mode) and the
  `/v1/debug/heartbeat` response, whose `wifi` object no longer has an `ssid` key and whose `network` values
  narrow; nothing in this repo reads either value. One reducer, `system_metrics.short_hostname`, also stamps
  `scripts/o19_rerun.py`'s row `hostname`; that harness now refuses before its start marker when the identity
  it would record is unreduced, and refuses to copy a session file that still carries the host's full hostname
  (it copies nothing; the row is `failed` with that reason). Committed data is unchanged.
- **A search's follow-up keeps `engage` only in an active- or singularity-class mode** ([#963](https://github.com/dennys246/Maxim/issues/963)
  owner decision Q3; a template-only change). `get_tool_followup_type` downgraded `engage` ("respond and offer
  follow-ups") to `respond` only for the literal mode name `"passive"`, which no shipped code writes into the loop
  state, so the downgrade never fired on a shipped path. It now judges the mode by CLASS, fail closed: a
  passive-class mode (`passive`, `observe`, `sleep`, `train`, `reflection`), an unknown name or no mode gives
  `respond`. Effect: on the default CLI loop (`observe`) and `maxim.run()`, an `internet_search`/`web_search`
  result is synthesised with the plain respond template instead of the engage one (no current date, no "offer
  follow-ups" line); both queue the same follow-up and both tell the model to answer with `respond`. The engage
  template's `observe` ("concise") instruction branch in `prompt_builder._build_engage_prompt` is now unreachable
  (an `observe` follow-up is never `engage`); it is left in place. `get_mode(None)` returns None instead of raising
  `AttributeError`. Guard: `tests/unit/test_followup_type_by_class_963.py` (red on `main`).

- **One operational-mode accessor, guarded by a lint** ([#963](https://github.com/dennys246/Maxim/issues/963); owner
  decisions Q1-Q8, 2026-10-09).
  - **`Executor.effective_operational_mode()`** (new) owns the one precedence in the agent loop and at dispatch
    (two copies remain outside it: `bootstrap.build_tool_registry`'s `get_mode` callback, #1193, and the CLI's
    `_current_operational_mode` / `_registry_operational_mode` / `_runtime_mode_switch_allowed`, #922): the grant,
    else the loop's mode source (`""`/None → `DEFAULT_RUN_MODE`, `observe`, new in `modes/definitions.py`; a non-string → passive);
    None only with neither a source nor a grant. `_mode_denial` reads nothing else, and the executor wrappers
    forward it. **Removed: the `Executor.operational_override` property**; read `effective_operational_mode()`
    (it is the grant when one is set). A grant name is stored raw (`"PASSIVE"` stays `"PASSIVE"`).
  - **`runtime/loop_state.py`**: `operational_mode(executor, state)` replaces `_effective_mode` (no per-site
    default; a non-string answer from the executor is a `TypeError`); `run_mode(state)` (the raw run mode),
    `shutdown_requested(state)` and `seed_runtime_run_mode(state)` serve the lifecycle reads, which stay on the
    run mode (the `shutdown` sentinel, the `maxim_runtime["mode"]` copy MemoryAgent/ExecAgent read; an empty run
    mode is no longer copied there). The loop's mode source is `run_mode(state)`; the executor normalises it.
    `loop_planning.drain_approved` takes a required `executor=` (its refusals' audit mode).
  - **Template and label effects** (no capability change): `ActionFollowup.mode`, the agent loop's audit
    `log_action(mode=)` entries and the minimal `StructuredContext.mode` record the operational mode (Q5);
    `StructuredContext.mode` thus carries two vocabularies (MemoryAgent, its main producer, writes the run mode;
    #1193). On a loop whose state names no mode
    (the CLI `--mode agentic` loop, `maxim.run()`), a search's follow-up is labelled `observe` instead of `live`
    (and, with the by-class downgrade above, takes the respond template); the audit records `observe` instead of
    `unknown`; the batched-exploration follow-up is labelled with the
    operational mode instead of `exploration` (its `process` template ignores the mode).
  - **Tightenings (fail closed; no shipped writer produces the inputs):** a mode source returning None, `""` or a
    non-string (an explicit `state.data["mode"] = None` or a non-string) now restricts at dispatch (`observe` or
    passive) where it restricted nothing. And on a loop whose state names no mode (the CLI loop, `maxim.run()`) the
    Default Network is now configured as `observe` (the passive definition) where it was left unconfigured: started
    if it was stopped, its behaviour overrides cleared, no boosts, and an escalation threshold of 0.7.
  - **`scripts/lint_loop_mode_reads.py`** (CI lint job, with `tests/unit/test_lint_loop_mode_reads.py`), whole-tree:
    over the loop's modules, the executor and its wrappers, and every `maxim.runtime` module they import, no
    `"mode"` constant, no generic read of the state's data (`**`, `dict()`, `.copy()`/`.items()`/`.values()`,
    `vars`, `__dict__`, `getattr(..., "data")`, a non-constant key), and every capability sink (`get_mode`,
    `ModeInfo`, `get_tool_followup_type`, `configure_dn_for_mode`, `ActionFollowup`, `StructuredContext`,
    `log_action`) takes the accessor; repo-wide, nothing outside the Executor reads the grant or the mode source,
    nothing outside `loop_state`'s lifecycle helpers and the loop's mode source names `run_mode`, and the three
    mode-keyed readers outside the loop ([#1193](https://github.com/dennys246/Maxim/issues/1193)) are pinned. An
    allowlist (strict counts, printed every run) carries the rest, each with its reason.
  - `run_agentic_loop` 2,720 → 2,717 lines. The #829 source pins for the Default Network are replaced by
    behavioural tests; the roster's and the robot runtime's stay until their extraction slices (Q6).

- **Docstrings no longer claim cross-modal grounding that does not exist (#1120 audit, GL0 of the grounding line;
  no behaviour change):** the bio-enrichment graph path is marked inert in production (D6) and the affordance
  `[effective]` annotation's exact-name lookup is stated; the affordance-encoding helpers no longer promise
  component-level cross-entity transfer or an `embodied_runtime` caller; the ATL / semantic-types "multimodal"
  mapping says what the code does (name-keyed, per-modality); `EntropicDriveSpec` no longer promises a positive
  Reaction when a drive crosses back below `satisfaction_threshold` (the crossing only clears the breach latch
  and sets the label; per-action relief is still credited; docstring and comment only; SHAPE-FROZEN);
  `Hippocampus.retrieve_cross_modal` is marked Dormant; the resurrection trigger of `apply_hebbian_on_close` and
  `record_substrate_nodes` is re-pointed to the grounding line's binding stage (`docs/plans/grounding.md` GL4);
  the EC "multi-modal" wording now reads multi-dimensional, per modality. User-visible: the README's
  bio-systems table no longer calls the SCN "anticipatory credit" or the Angular Gyrus "cross-modal binding",
  and the README no longer says every contact converges on NAc learning (#1161); the ledger's T1-5 claim
  (component-level affordance transfer) is DROPPED: a component completes into its nearest existing node, so
  what transfers is name similarity, not shared consequence.
- **`agent_loop` decomposition, slice 3: the substrate tick moves to `runtime/loop_substrate.py`, the substrate
  proposer to `runtime/substrate_proposal.py`** (roadmap 1.3.2 §"The decomposition"; internal). The body of
  `run_agentic_loop`'s substrate-primary branch (§6b: the turn-scoped action gate, the proposal, the submit-clock
  advance, the pending proposal and its sim EXEC line, the telemetry snapshot) is now `substrate_tick(...)`; the
  branch's `_substrate_tick_due` predicate stays at the call site. `propose_via_substrate` and its whole family
  (the drive, world and exteroceptive readers, the channel registry, `_encode_current_clusters`,
  `NO_SITUATION_CUE`, `_attach_live_situation`, ...) moved verbatim to the leaf `substrate_proposal.py`, which
  imports nothing from the loop. A pure move with no behaviour change: the loop selection golden, the slice-0/1/2
  and #1133 characterization and the Exp 60/61/R3 verdict reproductions stay green, and
  `tests/unit/test_loop_substrate_characterization.py` (written before the move) pins §6b through the public
  entry, including the pending-proposal term of the substrate cadence. The loop's local `llm_submit_interval`
  alias is gone (its readers read `ctrl.llm_submit_interval`, which nothing reassigns). `run_agentic_loop`
  shrinks 2,819 → 2,783 lines; both modules join CI's mypy set and the swallow lint's measurement path.
  **Import change:** `propose_via_substrate`, `NO_SITUATION_CUE`, `place_code_exteroception_enabled` and the
  private readers are now imported from `maxim.runtime.substrate_proposal` and are no longer importable from
  `maxim.runtime.agent_loop`, with no re-export, so an external harness importing them from `agent_loop` breaks and must import from the new module (none is in `maxim.api` or `maxim.runtime.__all__`); a test that replaces the proposer patches `substrate_proposal.propose_via_substrate`.

- **`agent_loop` decomposition, slice 2: each pass's pre-tick gate moves to `runtime/loop_gates.py`** (roadmap
  1.3.2 §"The decomposition"). Sections 0-0.6 of `run_agentic_loop` (the stop checks, the Default Network's
  mode, the pause sleep, the live tick and display revert, the percept-source exhaustion check, and the idle
  gate with its D13 planning-liveness backstop) are now `pre_tick_gate(...)`, which returns a `GateOutcome`
  (`RUN`, `IDLE`, `BREAK`, `EXHAUSTED`) that the loop maps to the `continue`/`break` the inline block had. The
  helpers the loop body shares with the gate moved to existing leaves: `loop_state.py` (`_effective_mode`, the
  substrate cadence, the worker-job state check) and `loop_controller.py` (the D13 handlers, beside the
  counters they drive). A pure move with no behaviour change: the slice-0 gates and the slice-1
  characterization stay green unchanged, and `tests/unit/test_loop_gates_characterization.py` (written before
  the move) pins every wake source, each terminal worker-job state through to `PlanningLivenessExhausted`, the
  pause, the stop checks, the live tick and exhaustion through the public entry. `run_agentic_loop` shrinks
  3,248 → 3,125 lines; `loop_gates.py` joins CI's mypy set and the swallow lint's measurement path. **Import
  change:** the public `tick_embodiment_drift` is now `maxim.runtime.loop_gates.tick_embodiment_drift` and is
  no longer importable from `maxim.runtime.agent_loop`.

- **`agent_loop` decomposition, slice 1: the loop's setup moves to `runtime/loop_setup.py`** (roadmap 1.3.2
  §"The decomposition"). Everything `run_agentic_loop` builds and starts before its first tick (the simulation
  adapter, the first state persist, the context pool and prefetcher, the `LoopController`, the LLM loop
  overrides, the Default Network start, the bio handles, the bio session start and the planning-liveness gate)
  is now `build_loop_run(...)`, which returns a frozen `LoopRun` of per-run handles that the loop unpacks into
  the names its body already read. A pure move, with no behaviour change: the slice-0 gates stay green
  unchanged, and `tests/unit/test_loop_setup_characterization.py` (written before the move) pins the setup
  through the public entry. `run_agentic_loop` shrinks 3,381 → 3,248 lines; `loop_setup.py` joins CI's mypy
  set.

- **Coverage is a CI gate** (roadmap 1.3.2 item 5, the gate half). The required fast suite now runs under
  coverage in its one run (`coverage==7.13.3` and `pytest-cov==7.0.0`, pinned exactly), and
  `scripts/lint_coverage.py` checks the result. There is an overall floor and one per package, measured in CI
  and pinned rounded down to 0.1 pt. A run fails below a floor, and also more than 1.0 pt above one, until the
  floor is raised. At least 80% of a pull request's changed executable `src/maxim` statements must be
  covered, and moved code counts as changed (owner decisions 2026-10-04). `scripts/coverage_exclusions.json`
  is a reviewed exclusion list: every entry has a reason, and a new one needs a ref. It also holds an
  append-only ledger of excluded files' statement counts and each file's coverage-exclusion matches
  (`pragma: no cover`, `if TYPE_CHECKING:` and the rest). **Packaging config:** `[tool.coverage.run] omit` in
  `pyproject.toml` now lists exact paths taken from that file: `embodied_runtime/selfy.py`, which was a
  `*/embodied_runtime/selfy.py` glob before. The rest of the `[tool.coverage]` table is fixed by the lint.
  `pyproject.toml` is in the evidence gate's `SUBJECT_PATHS`, so that `omit` edit is an O19 subject change;
  later floor and ledger edits live in `scripts/`, outside the subject.

- **One function-length ratchet** (roadmap 1.3.2 item 6, #940 item 1). It replaces the two mismatched checks (a
  lint with three stale pins and a strict test on the same three functions) with `scripts/lint_function_length.py`
  and one baseline, `src/maxim/utils/function_length_baseline.json` (format v2). All 53 functions over 200 lines are
  pinned at their current spans. None may grow, and no new function may exceed 200 lines. A function that shrinks
  fails until its pin is lowered in the same commit. A raise passes only with a committed, machine-readable
  exception entry (owner decisions 2026-10-04). On pull requests, moves and splits must say where the code came
  from (`moved_from` / `split_from`). The lint docstring has the per-slice baseline edits for the coming
  decomposition. Follow-ups: #1089.

- **CI type-checks the composition layer** (roadmap 1.3.2 item 4, CI-set half; the #840/#841 silent-seam class).
  The mypy step now also covers `runtime/executor.py`, `runtime/agent_loop.py`, `bridges/` and `planning/`, at
  0 errors (37 before). Besides #1083 (Fixed, below), the fixes are annotations and narrowings with no behaviour
  change: `ToolRegistry`'s signatures name `builtins.list` (its `list` method shadowed the type);
  `Executor.generate_entity_tools` is annotated with what it returns (`list[Tool]`); `available_tools` is a
  `Collection[str]` on `LLMWorker.submit_context`, `LLMRequest` and the acting coach (the loop has long passed
  a list); `Planner.propose_plans` returns a `Sequence`. `FearCircuitBridge`'s three dead NAc calls carry
  line-level ignores (Dormant, #840; not revived), and the step runs `--warn-unused-ignores` so they cannot go
  stale silently. `AdaptivePlanner.set_mesh_context` is marked Dormant (#1084):
  nothing outside the tests calls it, so mesh delegation tagging never runs. The repo-wide mypy ratchet is
  separate and not in this change.
- **FearCircuitBridge and plan_manager's replan hint are marked Dormant, and their silent failures now log**
  (#840, #841, owner decision 2026-10-04). Neither was ever live. The bridge's NAc calls never matched NAc's API
  and nothing calls it. The replan hint passed a string where a perception was expected, and no plan is ever
  created. Both stay constructed and wired ("Dormancy over deletion"), though nothing reaches either. Their
  silent `except Exception` handlers now report through `log_swallowed_exception`. Follow-up plans: `docs/plans/fear_learning.md` (#1072) and
  `docs/plans/executive_function.md` (#1073).
- **Breaking, to stable surfaces: `create.hippocampus` / `create.atl` refuse an existing store at construction**
  (#1071, owner decision 2026-10-04). `create.*` makes a NEW store. On a path that already holds one, it raised only
  at `save()` (#939), after the caller had worked against a store that opened silently empty; now construction raises
  `StoreOverwriteRefused` naming `maxim.load.*`. **Migration:** the documented "create, then `save(overwrite=True)`"
  replace now raises at `create`; pass `create.hippocampus(..., overwrite=True)` (or `create.atl`) instead. To keep
  the stored memories, open the file with `maxim.load.hippocampus` / `maxim.load.atl`.
- **An enrichment trace says whose recall it was and which memories it surfaced** (Exp 63 instrumentation,
  `docs/experiments/exp63_carried_recall_prereg.md`). `enrichment_trace` gains `agent_id` (a logging-only label the
  bio stack sets; the pipeline's own `agent_id`, which switches on per-agent reads, is unchanged), `memory_ids`,
  `memory_paths` (`graph` / `goal` / `substring`), `goal_path_horizon` (the store's highest stored `capture_seq` at
  the query's entry, -1 when empty) and `goal_path_holes` (the numbers at or below it not yet stored: a capture
  reserves its number before it lands), read together by the new `Hippocampus.stored_capture_seqs()`. Recall itself
  is unchanged.
- **config.json format 1.2: the file holds exactly the settings you chose.** `maxim config set` pins a value even when
  it equals the default (`llm.n_ctx 8192` now reads back as source `config`, which the O19 re-runs require);
  `maxim config unset <field>` (or `set <field> null`) returns a field to its default. A 1.1/1.0 full-dump file reads as
  before until its first write (`config set`/`unset` or a setup verb), which keeps only its non-default values; a file
  with no `_format_version` (hand-written) is read by key presence at once. On such files: a pinned `llm.enabled true`
  or `llm.auto_download` is exported to the environment; leader_proxy enforces admission at a pinned `n_ctx`;
  env-vs-config logs fire for pinned values. An older build keeps the values but forgets which were pinned
  (DECISIONS.md, 2026-10-01).

### Fixed

- **A sim's agent loop now stops the DefaultNetwork it started (#1263, the DefaultNetwork part only; fixes CI
  flake #1281).** `run_agentic_loop`'s teardown skipped `dn_ctrl.stop()` in sim mode ("skip in sim — no DN"),
  a comment older than the sim AUT's DefaultNetwork. Each orchestrator sim therefore left the AUT's `DefaultNetwork`
  and `DN-BackgroundTasks` threads ticking on the dead run's bio state, one pair per run in a long-lived process. Their
  behaviours draw from the process-global `random`, which broke `test_seeding` later in the fast suite (#1281). The
  skip is gone: the loop that starts the DN stops it. The `plan-logger`/`plan-dashboard` writers and the `memctx`
  pool are still #1263's. Gate: `test_orchestrator_characterization_golden.py::test_the_run_leaves_no_default_network_running_1263`.
- **The narrator's tool descriptions no longer reach the agent under test (#1260).** `start_simulation_mode` wrote
  the narrator's 14 tool entries into the process-global `modes.definitions.TOOL_DESCRIPTIONS` and never undid it.
  The AUT runs beside the narrator in the same process, so its prompt read `respond: NOT AVAILABLE. Use send_message
  instead.`, and every AUT `respond` got a `process` follow-up: one extra LLM call and one extra action (the `say`)
  per reply. The leak outlived the sim, into the menu loop, the console server and `maxim.campaign()`. Owner decision
  2026-10-14: a registry-scoped overlay. The entries moved to `simulation/tools.py::NARRATOR_TOOL_DESCRIPTIONS`;
  `SimToolRegistry.tool_descriptions()` returns them and `ToolRegistry.tool_descriptions()` returns an empty
  read-only mapping. The loop resolves the agent's overlay ONCE at setup (`runtime/loop_state.py::tool_description_overlay`,
  called by `loop_setup.build_loop_run`, stored as `LoopRun.tool_overlay`) and hands it to both readers: the
  prompt's tool section (`agent_loop._describe_tools_for_prompt`, a required `overlay=`) and the follow-up type
  (`tool_dispatch.execute_and_learn`, a required `overlay=` bound per run, into `get_tool_followup_type`, whose
  `overlay=` is also required, so a caller cannot silently read only the builtins). An executor whose registry lacks
  `tool_descriptions()` fails the run at setup, before any action runs: **a duck-typed custom registry passed to
  `maxim.create`/`run` must now provide `tool_descriptions()`** (return an empty mapping if it adds none). A
  stand-in executor that reaches
  `build_loop_run` needs a real `.registry`. The narrator's prompt and follow-ups are unchanged; the
  AUT's `respond` is terminal again, so orchestrator sims record one action per AUT reply where they recorded two.
  Gates: `tests/unit/test_orchestrator_characterization_golden.py` (the `_1260` tests, on a real run; the slice-0
  harness now asserts that a run leaves `TOOL_DESCRIPTIONS` untouched instead of restoring it) and
  `tests/unit/test_narrator_tool_overlay_1260.py` (the interface, and no source writes the global dict).
- **Two console apps in one process no longer stream each health event twice** (F3, #1268 follow-up). The /ws
  hub is process-global, and every app registered its own publisher into it on the shared `HealthLog`, so clients
  saw each `health` / `health_stall` event once per app. Apps now register one shared publisher
  (`console/server.py::_publish_health`), and `HealthLog._emit` calls each distinct publisher once. It stays until
  its last app leaves. Guard: `tests/unit/test_console_run_history.py::TestHealthRoutes::test_two_streaming_apps_publish_each_health_event_once`.
- **A heartbeat restart can no longer leave two samplers running** (F2, #1268 follow-up). `HeartbeatMonitor.stop()`
  joins with a timeout, so a slow sample could outlive it; a `start()` after that cleared the one shared stop Event,
  and the old thread kept sampling beside the new one. Each sampler thread now owns its stop Event and `stop()` sets
  only the one it took, as `console/health.py`'s writer does; start and stop take a lock for the check-and-set.
  Guard: `tests/unit/test_heartbeat.py::test_a_restart_after_a_timed_out_stop_leaves_one_sampler`.
- **The simulation narrator now sees what the agent said (#1261).** The production `respond` tool returns a
  delivery receipt (`{"delivered": True, "mode": "cli"}`), and the AUT's words were only in its `message`
  argument. The bridge's per-turn `response`, which `send_message` hands the narrator, `report.response_texts` and
  `analyze_results`'s `response_samples` all joined `result_output`, so each carried the receipt, and `say` and a
  body's `speak` affordance were not joined at all. Every narrator-driven run in which the AUT replied through
  `respond` had a narrator choosing its next probe without the reply; the generative runner's `last_aut_response`
  and the DM's choice classifier read the same field.
  - **What is speech is declared on the tool.** `Tool` gains a class-level `speech_params: tuple[str, ...] = ()`:
    the params that hold the words, in the order the tool reads them, empty meaning "not speech". `respond`
    declares `("message",)`; `speak` and `say` declare `("text", "message", "phrase")`. An embodiment affordance
    declares it in YAML with the new `speech_param:` key, naming the one param that holds the words
    (`AffordanceSchema.speech_param`); the spec loader refuses a value that names none of the affordance's
    params, and the tool generator copies it onto the tool, inferring nothing from names. Set on
    `base_humanoid`'s `communication.speak` (the body's voice), every NPC's `social.speak`, the radio's
    `communication.transmit`, the space-station bridge's `systems.comms_hail` and the Roman forum's
    `speak_publicly` (SEMs that extend the agent's speech).
  - **One recording site reads it.** `ActionRecord` gains a trailing optional field, `utterance`: the words a
    successful speech call delivered, filled by `InstrumentedExecutor.execute` from the declaration on the tool the
    executor actually runs. It asks the executor's own resolver, the new `Executor.resolve_tool_name` (which
    `execute` now redirects through too), so a call to an alias run as `say` (`talk`, `speech`, `dialogue`,
    `speech_recognition`, `speechrecognition`) counts as `say`, while `tool_name` keeps the raw name. It looks the
    tool up with the new `ToolRegistry.find` (one lookup under the registry's lock, `None` on a miss;
    `SimToolRegistry.find` never returns its redirect decoy), so a tool another thread deregisters mid-call cannot
    raise before dispatch; `Executor` uses `find` too, instead of reading the registry's private dict. `utterance`
    is `None` for other tools, failed calls, blocked calls and markers.
  - **Every reader of the words reads `utterance`:** the bridge's `response`, `report.response_texts`,
    `analyze_results`, the narrator's per-action summaries (`send_message`, `observe_actions`,
    `extend_simulation`, the sub-simulation report), `check_completion`'s `responses` count (now delivered speech
    only, `say` included, a refused `respond` excluded), the interactive turn view and summary, and
    `SimulationResult.actions` (a new `utterance` key, as returned by `maxim.imagine()`).
  - `RespondTool`'s output is unchanged, because it feeds the NAc outcome signature. The console's
    `_extract_reply` workaround is deleted: `talk()` reads the bridge's `response`. `actions.jsonl` is unchanged
    (its `params` already hold the message), and `response_texts` keeps its `list[str]` shape. Six other places
    still name speech tools in a list; converging them is a follow-up (mechanization backlog M54).
  - Runs on either side of this fix are not comparable where the narrator's probes depend on the AUT's replies;
    re-assessing the affected experiment records is its own follow-up.
- **The internet policy's batch-1 review findings: #966, #967 and #968.** Owner decisions 2026-10-14.
  - **#966:** the private-address PRE-check now classifies through the one shared `utils/net.py::is_public_address`.
    It agrees with the connect-time check, and refuses CGNAT (100.64.0.0/10) up front instead of at connect. A name
    that does not resolve now reads `Host '...' could not be resolved` instead of "Access to private/internal IPs is
    blocked". Loading a policy with `block_private_ips: false` logs a WARNING, because that one switch turns off BOTH
    checks. `InternetAccessPolicy._is_private_ip`/`_check_ip_is_private` are replaced by `_address_refusal`, which
    returns the reason.
  - **#967 (owner: fail closed):** a robots.txt that cannot be read refuses the fetch, and the refusal is not cached,
    so the next request retries. That covers a 5xx, a 429, a timeout or a network failure. It used to allow the
    fetch on any error while the policy claimed "Must respect robots.txt". Also, per RFC 9309:
    - A missing robots.txt (any other 4xx, 401/403 included) still means no restrictions (owner decision).
    - Redirects are followed for up to five hops, each with the same private-address protection (owner decision).
      A redirect's body used to parse as "no rules".
    - The robots.txt is the URL's own origin's (scheme, host and port, IPv6 brackets kept). It used to be
      `https://host` always, which would now have refused every http-only and non-443 site.

    The policy summary now says an unreadable robots.txt refuses.
  - **#968:** domain entries normalise with IDNA 2008 (UTS 46, non-transitional) through the `idna` package, now a
    declared dependency. So `straße.de` blocks the `xn--strae-oqa.de` host a URL carries. Python's own codec is IDNA
    2003, which mapped it to `strasse.de`. Two consequences follow. First, a deviation-character entry now blocks
    the IDNA 2008 host, not the mapped one (`faß.de` used to block `fass.de`). Second, IDNA 2008 rejects a few
    names IDNA 2003 accepted, such as symbol and emoji domains (`☃.net`). **A policy file listing one now fails to
    load, and the internet is then disabled (fail closed) until the entry is rewritten in its punycode `xn--`
    form.** The error names the entry and says so.
  - The pre-check is also a little stricter: through the shared classifier it now refuses multicast, the
    unspecified address, and NAT64/6to4 addresses that wrap a private IPv4 address. The connect-time check already
    refused these.

  Gates: `tests/unit/test_internet_policy_966_967_968.py`.

- **Four raises after the bridge booked a tool failure no longer get the failure booked twice (#1221 items 2 and
  3).** The tool-pain bridge books a failure, and `ToolOutput.nac_failure_booked` carries the signature to dispatch
  so it skips its own NEGATIVE. These raises lost that stamp, and dispatch then booked the failure again:
  - (a) NAc's provenance collector raising after the link was written. NAc now reports this raise per link instead
    of propagating it, as it already did for the sim trace beside it. The bridge's own step after the write,
    noting the surprise in `ToolPainBridge.record_tool_failure`, is reported too. Once the links are written, it
    returns the signature.
  - (b) A raise in a parallel batch, either before an action's result was recorded or after. Before, the except
    now reads the stamp off the result it already holds, as dispatch's other two callers do. After, it no longer
    appends a second, unstamped dict for the same action.
  - (c) The pain detector or the output stamp raising after `Executor._book_failure`. Book, report and stamp are
    now one step, `Executor._fail_ran`. Once something is booked, such a raise is reported and the failure comes
    back stamped, with its surprise and pain popped so neither outlives the invocation. With nothing booked, it
    propagates as before.

  Windows of the same kind that this change does not close are filed as #1256:
  - `execute_and_learn` recording an outcome twice when a step after its `rec_outcome` raises;
  - NAc raising inside `record_outcome_full` after the write;
  - the instrumented executor's telemetry raising.

  Item 3: `record_outcome` no longer traces a failure it skipped with a placeholder confidence of 0.5 and RPE of
  0.0. The trace moved into `_observe_tool_result` and runs only for the link dispatch books. The bridge's booking
  already traces itself through NAc's `sim_nac_learn`. The trace's event is now the observed signature, which
  differs only for a `use` call (`tool:use:<action>`). Nothing in `src/` or `scripts/` parses that text.
  `bio_telemetry` keys on `sim_nac_learn`.

- **The planner no longer swallows a call into a method that does not exist; its tool success-rate chain is Dormant
  (#1221 item 1).** `plan_manager` asked `svc.statistician.get_tool_success_rate(...)` for each sub-goal's tool, but
  `StatisticianAgent` (which `MaximAgent` wires into `PlanServices.statistician`) never had that method: whenever a
  replan context was built, the call raised `AttributeError` into an `except Exception: pass`, so
  `ReplanContext.tool_success_rates` was always `{}`. Nothing reads that field, and
  `PlanHistoryBridge.get_tool_success_rate`, which counts causal links rather than observations, has no caller. The
  call is removed, and the field, the bridge method and the now-unread `PlanServices.statistician` slot are marked
  `Dormant since 2026-10-12`. The field is kept
  because it round-trips through `ReplanContext.to_dict`/`from_dict`. There is no behaviour change: the field was
  empty before and is empty now. Guard: `tests/unit/test_plan_rates_dormant_1221.py`, which fails if the call or a
  caller of the bridge method returns.

- **ATL counts every query under concurrent recalls, and AgentPool reports a lost NPC observation (#1217).**
  `ATL.recall` incremented the persisted `_stats["queries"]` counter outside any lock, while concurrent recalls
  (which share the read lock) and `dump`/`stats` touched the same dict: counts were lost under contention (pre-fix,
  every trial of a 1 us switch-interval reproduction lost increments). A dedicated leaf lock now guards every read and
  write of the counters. `AgentPool.run_turn`'s bare `except Exception: pass` around `store_observation`, which hid
  #1135's race in production, now reports through `log_swallowed_exception`; the turn still completes. Closes #1217
  with the SCN lock (#1240).
- **The Observer's `temporal_patterns` reports the SCN's phase instead of always failing (#1239).** It called
  `SCN.current_phase()`, a method the SCN never had, and a blanket `except` turned the `AttributeError` into
  `{"error": "SCN query failed"}` on every call (`session.observe("temporal")`, the sim's `temporal` query); its unit
  test passed only because its fake SCN defined the method. It now returns `current_phase` as NOW in the SCN's own
  frame (the hour, day, week-of-month and month bins memories are indexed under), the indexed `signatures` count and
  the oscillator's `phase_coherence` (`None` while it is off), and a failure is reported through
  `log_swallowed_exception`. The test uses a real SCN.
- **The SCN no longer crashes when the capture worker registers while sleep or save reads it (#1217).**
  `time/scn.py::SCN` held its bins and signatures with no lock. `register` runs on the Hippocampus capture worker
  (`MemoryHub._on_memory_captured_scn`, after the store's write lock is released) while sleep (`get_all_clusters`,
  `get_bin_populations`) and save (`dump`) iterate the same dicts on other threads: "dictionary changed size during
  iteration", and `BoundedBin.add`'s eviction racing another add (`IndexError`). Reproduced on a quiet box with a
  1 us switch interval (pre-fix: 33 failures in 10 trials of the scratch reproduction; the committed gate failed 8/8).
  Every method that reads or writes the bins, signatures or priors, the oscillator's observations and the store reset
  now runs under one re-entrant LEAF lock (SCN never calls out while holding it); `save` snapshots through `dump` under
  it and writes the file outside. The `oscillator` property still hands out the live network (its one caller reads
  `.config`).
- **The agent loop's agent-fallback no longer books a bridge-booked tool failure twice ([#1200](https://github.com/dennys246/Maxim/issues/1200)
  Stage 2, TF8).** The loop's two own `record_outcome` sites now pass `bridge_booked=`.
  - **Agent fallback (`agent.propose_intent`).** Its except branch passes the executed action's
    `ToolOutput.nac_failure_booked`. Before, a failure the bridge had already booked gained a second NEGATIVE
    from dispatch when a later step in the try (the audit, say) raised.
  - **Stale read, guarded with it (never shipped: main's except does not read `result`).** `result` is now bound to `None` before each fallback action. Reading it in
    the except would otherwise pick up an EARLIER action's result when `execute` itself raised. That stamp would
    carry the same signature, so dispatch would skip the failure's only booking. On the first fallback action the
    read would raise inside the except handler, and nothing would be recorded at all.
  - **Hard rejection.** It passes `bridge_booked=None` explicitly: the tool never ran. It books exactly as before.
  - Dropping `tool_dispatch.record_outcome`'s default followed under #1221 (TF8 step 3): the keyword is now required.
  - **Not fixed here (#1147).** The fallback's `try` also wraps the audit and capture steps after `execute`, so a
    successful tool followed by a raise in those steps is still booked as a tool failure. Routing the fallback
    through `execute_and_learn` (#1147) covers it.
- **Concurrent observations no longer crash Hippocampus (#1135).** `Hippocampus.store_observation`'s dedup
  tracker was checked, updated and pruned without a lock, so a thread rebuilding it while another wrote it raised
  `RuntimeError: dictionary changed size during iteration` (seen as a full-suite flake under load; reproduced
  10/10 with a 1 us switch interval; `AgentPool.run_turn` swallows that error, so a concurrent caller there would
  silently drop an observation instead; no shipped path calls one instance concurrently). The check, the update and the prune are now one step under a dedicated
  lock (the capture itself stays unlocked), and the concurrent-capture test records each thread's traceback.
- **What the model is shown and what dispatch enforces read ONE operational mode** ([#963](https://github.com/dennys246/Maxim/issues/963);
  owner decisions 2026-10-09). The operator's launch grant (`--operational-mode`, #829) decided dispatch, but the
  agent loop's other mode readers each read the loop state's run mode with their own default. Under a passive grant
  over a `live` run, a search (`internet_search`, `web_search`) queued an `engage` follow-up ("offer follow-ups")
  labelled `live` instead of a `respond` one labelled `passive`, on all three dispatch paths (autonomous,
  policy-confirmed, approved); and every one of the agent loop's autonomy audit entries (executed, proposed,
  rejected, refused) recorded the run mode for an action dispatch judged under the grant (the tool-side entries of
  `tools/sandbox.py`, literal `"sandbox"`, and `tools/mode_switch.py`, #1193, are unchanged). Not a capability leak (dispatch enforced the grant): drift
  in what the model is shown, the class #829 closed for the roster. Every reader now reads
  `loop_state.operational_mode(executor, state)`, which delegates to `Executor.effective_operational_mode()`. Also
  fixed by the one default (`observe`, owner decision Q4): a state with no mode, or an empty one, left the Default
  Network unconfigured (now `observe`), and an explicit empty run mode restricted nothing at dispatch while the
  roster showed passive (now passive). Guards: `tests/unit/test_one_mode_accessor_963.py` (red on `main`, each
  through the real loop; the follow-up and the Default Network each flip the grant between two ticks) and
  `scripts/lint_loop_mode_reads.py` (below).

- **An APPROVED PLANNING action learns what the same action learns autonomously** ([#1085](https://github.com/dennys246/Maxim/issues/1085),
  PR-a; owner decisions 2026-10-08 and 2026-10-09; also `agent_loop` decomposition slice 4). At PLANNING autonomy
  the loop queues every proposal, and an embedder's `proposal_queue.approve` is the only route that approves one
  (this change opens no other; the approval surface is [#1185](https://github.com/dennys246/Maxim/issues/1185)).
  - **Learning parity.** `run_agentic_loop`'s §5 executed approved entries through its own copy of the dispatch: it
    booked no params and no side effects (a harmful approved action booked POSITIVE), ran no capture, plan outcome
    or `environment.step`, and queued a follow-up without its triggering input (and, on a failure, without the error
    text). §5 is now `runtime/loop_planning.py::drain_approved`, which runs each approved action through
    `tool_dispatch.execute_and_learn` with `human_involved=True`, keyed to the situation it was proposed in (#1083).
  - **A robust drain.** §5 took every approved entry out of the queue before executing the first; its per-entry
    handler caught a tool's own raise, but a raise escaping it (from the outcome recorder, for instance) silently
    lost every other approved entry. The drain now takes ONE entry at a time (`ProposalQueue.pop_approved`). A raise
    anywhere in an entry's step (any `BaseException`, `KeyboardInterrupt` included) rejects every remaining
    approved entry (`plan_refused{reason: "drain_aborted"}`), even if reporting them raises too, and the ORIGINAL
    exception propagates as on the main path (an `Exception` raised while reporting is logged; a second interrupt
    raised then escapes instead, with every entry already rejected, because the reject pass runs before any I/O). An approved entry with no action, dropped silently before, is refused
    as `no_action` (logged, not booked).
  - **Approval lifts only the PLANNING level** (owner decision S7). Before each entry the drain checks the new
    `AutonomyController.approved_action_blocker`: a critical safety constraint (`approval_blocker`, the non-level
    half that `can_execute_action` now calls) or the supervision policy's hard denials (`SupervisionPolicy.hard_deny`,
    which `can_execute` now calls first: forbidden tools, prefixes and categories) refuse the entry
    (`reason: "blocked"`) and it does not run. The policy's "needs approval" checks (the `allowed_tools` list,
    confidence, `requires_confirmation`, the sandbox/CWD rules) are what the approval satisfies (owner decision
    2026-10-09). `can_execute_action` and `can_execute` decide exactly as before at every level. The check also
    refuses on a pause, but only a pause landing after this tick's gate (later in the tick, or during the drain):
    a paused loop's gate idles, so the drain does not run while paused; approved entries do not expire, and a
    later `resume()` would run them (#1185).
  - **The drain's refusals book no NAc.** `blocked` and `drain_aborted` book through `tool_dispatch.book_machine_refusal`
    (bound as `LoopRun.book_machine_refusal`), which has no NAc, situation or goal to pass: `recent_outcomes` and the
    LLM's carryover only. §4's hard rejection and a confirmation "no" still book NAc (#1185).
  - **No `write_file` overwrite retry for a confirmed or approved action.** With `human_involved=True` (confirmed or
    approved, by a person OR a policy: the non-interactive SUPERVISED auto-yes and sim AUTO_APPROVE included),
    `execute_and_learn` no longer re-executes a failed `write_file` with `overwrite=True`, a second action nobody
    approved; this also changes the SUPERVISED-confirmed path (#1133). The autonomous path keeps its retry,
    unchanged and pinned (related: [#1146](https://github.com/dennys246/Maxim/issues/1146)).
  - `run_agentic_loop` shrinks 2,783 → 2,720 lines; `loop_planning.py` joins CI's mypy set and the swallow lint's
    measurement path; the `plan_refused` event is registered at verbosity 0. Guards:
    `tests/unit/test_approved_path_learns_1085.py` (strict red gates on `main`),
    `tests/unit/test_approved_path_characterization.py`, `tests/unit/test_loop_planning.py`.

- **A reloaded body keeps its component state, and a dotted entity key no longer shadows a real sub-sensor**
  ([#1124](https://github.com/dennys246/Maxim/issues/1124), owner decisions 2026-10-07). `Entity.to_dict` saved an
  entity's `vital_metrics` but not its modulators' sub-sensor values, and `from_dict` rebuilt every modulator empty, with
  no integrity function and no damage affinities. After `maxim.load.entity` / `Entity.load`, integrity and derived
  health stayed at their saved values whatever the body took, and a body saved before its first evaluation reloaded
  with no `head.integrity` at all. Since a trigger read a missing field as 0.0, an unhurt reloaded humanoid fired
  `concussion` and `crippled`. Separately, `Embodiment.evaluate_failures` read the entity's `vital_metrics` before its
  modulators and wrote each derived `<mod>.integrity` there, so a dotted key (that stored integrity, or a pre-#874
  orphan like `arms.thermal`) shadowed the real value. Now: the Entity file format is **1.1** and each modulator saves
  its `values`, `integrity` function and `damage_affinities`; integrity is derived on read
  (`Entity.component_integrities()`, shared by failure triggers, drive telemetry and `get_visible_sensors`) and never
  stored; a modulator sub-sensor beats a dotted entity key, which is reported once, and a save drops one with a
  WARNING. Loading a 1.0 file migrates each damaged `<mod>.integrity` onto that modulator's weighted, non-drive
  sub-sensors (so integrity and health come back as saved; the integrity function, never saved in 1.0, loads as
  `weighted_mean`) and drops its other dotted keys, with one WARNING per entity. **A
  failure trigger whose field has no reading no longer fires**, and a recovery condition with no reading no longer
  clears; each warns once, and parsing an entity warns about a trigger naming a field nothing produces. No shipped
  body or scenario entity has such a trigger, and integrity values are computed exactly as before. **A 1.1 entity file
  is not readable by 1.3.1 or earlier**: those builds ignore the saved values and fire integrity triggers on an unhurt
  body. Still not saved: affordance `params`/`requires`/`self_effect`, latent affordances and failure-mode state
  (#1159). Follow-ups: #1155 (`host_machine` overheats at rest), #1156 (one sensor resolver), #1159.

- **The drive RECORDS read modulator drives where they live** ([#1125](https://github.com/dennys246/Maxim/issues/1125),
  owner decision 2026-10-08: records only). The infant bodies declare `arms.thermal`, `arms.pressure` and
  `head.thermal` as root drives, but their values live on the `arms`/`head` modulators, and two readers looked a
  drive up as `root.vital_metrics[name]`, so they never found one. `Executor._drive_pressure_snapshot` (the
  `drive_pressure` on the memory-strength encoding record, record-only) now carries all seven infant drives instead
  of four; `Embodiment.body_state_summary` (the Body State text an LLM reads only behind
  `MAXIM_ENABLE_BODY_STATE_PROMPT`, default off) now shows a burning arm, and Acting Coach Layer 4 names it.
  - **One resolution rule, now in `embodiment/sem.py`:** `_resolve_sensor_slot` (#874) moved there from
    `tool_bridge`, beside a new location step `_sensor_location` and the value read
    `_read_sensor_value`. The value read uses the location only, so a malformed declared range costs that drive's
    pressure and nothing else, and one non-numeric drive value costs only that drive. New code imports
    `_resolve_sensor_slot` from `maxim.embodiment.sem`; the old `tool_bridge` path still resolves only through
    `tool_bridge`'s own import of it.
  - **Root drives:** the pressure record reads them exactly as before (pinned). In the Body State, a root drive
    that no sensor read captures now goes through the same rule: an int renders as a float, and a None or
    non-numeric value skips that drive instead of raising out of the summary. The encoding tag is unchanged: it
    pairs pressure only with drives in `drive_relief`, whose keys still come from the credit path.
  - **The selection readers and both records agree with the resolver** on every infant drive (`_read_drive_states`,
    `substrate_telemetry`, the pressure record, the summary). Outside that pin, on purpose: the credit reads,
    `Embodiment.evaluate_failures` (root keys first, the #874 shadow), `tick_vital_drift` and
    `naming_events.collect_sensor_values`.
  - **The credit path is untouched and still blind to modulator drives:** `tool_bridge`'s `pre_values` /
    `_drive_potential_diff` / `_drive_progress_by_drive` and `cradle_mother`. Resolving them would make a harmful
    warm on a saturated arm credit +1 (Exp 42's harm arm inverts through the collateral-harm gate), so that change
    is [#1161](https://github.com/dennys246/Maxim/issues/1161).
  - **Widens [#1163](https://github.com/dennys246/Maxim/issues/1163)** (the persisted `ToolOutput` repr acting as
    memory text): infant traces now carry `arms.*` / `head.thermal` in `drive_pressure_before`.
  Guard: `tests/unit/test_modulator_drive_reads_1125.py` (real `infant_humanoid`).

- **`MemoryAgent`'s Dormant context queries no longer move retention** ([#1128](https://github.com/dennys246/Maxim/issues/1128),
  owner decision 2026-10-07: keep running, read uncounted). On every tick through `ExecAgent.propose_intent` they
  fill `relevant_memories`, `concept_context`, `knowledge_context`, `valence_context` and `causal_context`, which no
  production path reads (#845), and their reads touched the records they looked at: `Hippocampus.get` (twice per
  candidate) and the concept builder's `ATL.get`. So recent episodes and related concepts gained `access_count` (default `access_based` retention) for results
  nothing used. They keep running, because `_build_concept_context` is concept grounding's only production caller
  outside `agentic_runtime` (ATL relation updates, AG quantification), but those reads are now uncounted: a
  `recall_by_ids` peek for the Hippocampus, a new keyword-only `AngularGyrus.recall(touch=False)` (preventive: the AG
  fallback's category key never matched, so it touched nothing until #1153 is fixed), and
  `count_access=False` through `MemoryHub.build_concept_context` / `ConceptContextBuilder.build` (default `True`, so
  the adaptive planner, whose result is used, still counts). Grounding's own touches (ATL and AG) stay.
- **The benchmark composite honours the suite format it ships; Tier 3 declared Dormant** (bugs ledger D49, owner
  decisions 2026-10-07). Shipped suites set a per-scenario `weight` and a per-scenario `benchmark.metrics`
  selection, and the runner ignored both: the composite was a flat mean of every collected metric, and repeat runs
  of a scenario were folded with a running half-mean `(old + new) / 2` (the true mean only for two runs). The
  composite is now the `weight`-weighted mean of per-scenario scores over every scenario in the suite (one with no
  successful run scores 0 at its weight), each scenario scoring the metrics it selects (a run that did not emit a
  metric counts 0 in its mean, since collectors emit some only when non-zero), and per-scenario metrics are true
  means. One `LOWER_IS_BETTER` list replaces three that disagreed, and latency is kept out of the composite. **Tier 1
  (LLM behaviour) has never computed a metric** (its block in `_compute_metrics` is empty and its helpers have no
  caller), so every benchmark composite has been Tier 2 only; Tier 1 is now marked Dormant beside Tier 3 and the
  docs' Tier 1 table is labelled a design. **Benchmark composites before and after are not comparable**
  (no ledger row or site claim rests on one): reports now carry `score_scheme`, and an unstamped baseline warns.
  A missing suite names the suites that exist; a suite whose child is missing or does not parse, a negative or
  all-zero weight, or two scenarios with one file name is refused when the runner is built (a broken child used
  to fail only its own runs). Tier 3 (`_collect_tier3_metrics`, no caller;
  `embodiment_stats()`, never implemented) is marked Dormant; removing `tier2`/`tier3` from `--benchmark`'s choices
  waits for the `cli.py` decomposition slice.
- **Campaign keys that do nothing are no longer silent** (D50). `party_mode: true`, in campaign YAML or as
  `maxim.campaign(party_mode=True)`, logs that no party runtime exists (NPCs get no Hippocampus or NAc).
  `choice_resolution` is removed from `CampaignDef` (it had no reader): the default `pc_decides` loads silently and
  any other value warns. `docs/user/simulation.md` no longer describes party mode as working.
- **`simulation/sources.py` no longer implies live percept sharing shipped** (D46): it names the remote adapter as
  never written, the mesh percept message types as having no producer, and `deferred/mesh_perception_transport.md`
  as the owner.
- **A confirmed action learns what the same action learns unconfirmed: one execute-and-learn function**
  ([#1133](https://github.com/dennys246/Maxim/issues/1133); since d6b64e9f, 2026-04-09). At SUPERVISED autonomy a tool that
  needs confirmation was run, on "yes", by `LoopController.handle_confirmation`'s own copy of the dispatch. After a
  successful run it read `PendingConfirmation.params`, which did not exist; the broad `except` logged "Confirmed action
  failed", showed "Action failed", recorded nothing and queued no follow-up (the action itself had run). Had it not
  crashed it would still have learned the wrong thing: it never read the tool's side effects (harm booked POSITIVE),
  credited under the loop's agent name instead of the hub's `agent_id`, credited no situation (the proposal was cleared
  when the confirmation was asked) and skipped the capture, the plan outcome and `environment.step`. Now the loop's
  section 4 block lives, moved verbatim, in `tool_dispatch.execute_and_learn`, bound once per run as
  `LoopRun.execute_and_learn`, and both the autonomous and the confirmed path call it; the confirmed action is
  credited to the situation it was proposed in (`PendingConfirmation.source`) and follows the main path's follow-up
  rule (a failed "process" tool is followed up). `PendingConfirmation` is a frozen record on the controller
  (`ctrl.pending_confirmation`, built by `from_proposal`), no longer a dict in `state.data`. A display error after a
  confirmed action is reported and cannot undo the recorded outcome. A refused confirmation or plan is booked through
  the run's recorder under the hub `agent_id` with the proposal's situation, and a refused plan whose action names no
  tool is recorded as `"unknown"`, not `None`; `LoopController.record_outcome` is retired. The parallel batch now
  credits the three drive side effects (relief, its channel, withheld credit) the single-action path always read.
  `handle_confirmation` no longer catches everything: a raise from the pre-execution snapshot (`capture_before`)
  or from inside `execute_and_learn`'s own `except` branch now propagates, as it does on the main path, with the
  confirmation already cleared. Reach: SUPERVISED runs only (interactive, non-interactive auto-approval, the
  embodied runtime, supervised scenario sims, a timed autonomy grant expiring back to SUPERVISED
  (`--autonomy-duration`), and the model lowering its own level through `mode_switch`); goal-string and arc
  `--sim` AUTs run AUTONOMOUS. `loop_controller.py` and `loop_state.py` join CI's mypy set.
  Known defects the move carries, now fixed in one place later: #1145, #1146, #1147.

- **`maxim.recall()` has never returned a story memory; its episodic source is declared Dormant**
  ([#1138](https://github.com/dennys246/Maxim/issues/1138), owner decision 2026-10-06). `EpisodicRecallSource`
  resolves each episode's `activated_nodes` through the Hippocampus, but those are ATL substrate node ids
  (`MemoryHub.on_percept_received` → `bio_integration.record_substrate_nodes`), empty unless the substrate path is
  on: all 103 episodes in the committed stores have none, and a substrate id is not a Hippocampus record id. So
  `story_memories` (behind `maxim.recall()` and the Console MemoryView) is always empty, before and after the #1129
  field fixes, whose entry below claimed otherwise from a test that hand-built episodes with Hippocampus ids. The
  source is marked Dormant, pinned by a test on a real Hippocampus and real episodes, and its redesign is
  [#1144](https://github.com/dennys246/Maxim/issues/1144) (with #1138's unbounded walk and its access-counting
  `get`). No behaviour change.

- **A memory's tool and goal read the same on both record kinds**
  ([#993](https://github.com/dennys246/Maxim/issues/993), [#995](https://github.com/dennys246/Maxim/issues/995),
  [#1129](https://github.com/dennys246/Maxim/issues/1129); #994 declared Dormant). `EpisodicMemory` gains read-only
  `tool_name` and `goal` (the intent goal, else the active goal: exactly what compression stores), as #991 did for
  `success`, and either-kind readers use them: a compressed record's context item, enrichment summary,
  introspection tool and tracer lines now keep its tool (and, where the reader means it, its goal);
  `SituationSignature.from_memory` does too, but it has no production caller, so that is capability, not a fix.
  `EpisodicRecallSource` (behind `maxim.recall()` and the Console MemoryView) read `cli_input` / `transcript` /
  `salience` off the record instead of its `perception`, and `Context.goal`; it now reads the real fields, but it
  still returns nothing on the production path (corrected 2026-10-06: see the `EpisodicRecallSource` entry above,
  #1138). `Observer.memory_recall` (the LLM's `inspect_aut`) read `Context.goal` and `Action.tool_used`,
  neither of which exists, so goal and tool were always empty; it now shows an episode's active goal.
  **Breaking, to a returned shape:** `export_memories()["memory_summaries"]` items drop `valence` (it read
  `Outcome.valence`, which does not exist, so it was always 0) for `outcome` (`success` / `failure` / `unknown`);
  a reader of `["valence"]` gets a `KeyError` (no in-tree reader). "Goal" is two facts that differ for
  pain, reflexion and motor records; readers that mean the active goal keep it (owner decision 2026-10-06; a
  compressed record losing it is #1137). `ExecAgent`'s pre-deliberation enrichment branch has no caller and is
  marked Dormant (#994), with its signed-valence-as-salience defect noted for any revival.

- **Memory consumers that never delivered: one wired, the rest declared Dormant**
  ([#845](https://github.com/dennys246/Maxim/issues/845), items 2–5; item 1 rides the agent_loop decomposition).
  `ExamineTool` (offered in every `--sim`) read `context.goal`, a field `Context` does not have, inside an
  `except: pass`, so it never recalled anything; it now returns the sentence of a matching memory that mentions the
  target ("You recall: …") and counts each shown memory as used (`source="tool"`). Only genuinely past memories: a
  sim captures each percept, so the current scene window's own captures are skipped (re-reading the present is not
  recall). The sentence comes from `Hippocampus.matching_sentence`, next to the search's own matcher. A memory-only
  examine now records an NAc outcome that starts "You recall: …", so its causal link is keyed by the recalled text. `MemoryAgent`'s cross-layer
  knowledge lookup passed an ATL/Angular Gyrus **id** as a **name**; it now looks ids up with `recall_by_ids` (no
  access tracking). `ExecAgent.recall_deep`'s fallback passed a `str` where a `Perception` is required; it now uses
  `search_by_content`. Owner decisions 2026-10-06: `MemoryAgent`'s parallel bio queries (their result is discarded),
  `PromptBuilder`'s memory sections (unfed on every production path; memory reaches the LLM through
  `BioEnrichmentPipeline`) and ExecAgent's own LLM path including `recall_deep` (unreachable) are marked Dormant.
  Test fakes that had fields the real types lack (`Context.goal`, `Action.tool_used`) now match them.

- **`set_entity_sensor` value mode now writes the sensor it names** ([#874](https://github.com/dennys246/Maxim/issues/874)).
  It wrote every name onto the body's root, so cradle Act 1's `arms.thermal` (the fire's heat) became an orphan root
  key: the arm's own `thermal` never moved, and because `evaluate_failures` reads root keys first, the arm's drive
  pain latched at the written value and never followed the arm as it cooled. Value mode also clamped every sensor to
  [0, 1] (a cold write to a [-1, 1] sensor became 0) and reported success for a sensor the body lacks, or for a
  derived `health` that `evaluate_failures` re-derives on every call (both now fail). Both modes
  now resolve the sensor through one helper, `_resolve_sensor_slot` (now in `embodiment/sem.py`, #1125; shared with
  `_apply_sensor_deltas`), clamp to the declared range, and fail the call for a missing sensor, naming the sensors
  the body has. The first write's pain is unchanged; the per-call pain reading now follows the arm as it cools,
  so the PainBus breach latch can clear and a later exposure publishes a new onset (cradle runs now send more
  drive-pain signals to NAc than before, when the latch never cleared).

- **The Cerebellum's forward models are saved at session end, where they are loaded from** (#908, engram plan E1).
  `build_bio_stack` loaded `<home>/cerebellum.json` by a hard-coded path, while `BioStack.save_cerebellum` saved
  only to `CerebellumConfig.persistence_path`, which nothing set. So the three session-end callers each called a
  no-op and every session's forward-model learning was thrown away; the brief's invariant cited the call as its
  own guard. The builder now binds the path on the config that both `load` and `save` use, honours
  `load_persisted` like NAc (#972), and the Cerebellum carries the #971 store guard (owner decision 2026-10-04):
  it never saves over a file it did not read, and an unreadable file is kept as `cerebellum.json.corrupt-<UTC>`
  (`Cerebellum.load_safe`). A session-end save never raises: a refusal or a failed write is logged at ERROR, and
  the distributor cleanup and any harness staging after it carry on. The hand-rolled fallback writer in
  `Cerebellum.save` is gone, and `save()`/`load()`/`load_safe()` on a Cerebellum with no path given or configured
  now raise `ValueError` (they returned/no-op'd before; no production caller does this). No behaviour changes:
  nothing but `sim_cerebellum` telemetry reads the forward models (#909), and that confidence now carries across
  sessions in a reused home. Saved on the AgentInstance, bio-stack and Minecraft-harness session ends; the Reachy
  runtime neither trains nor saves it. Hivemind bundles still exclude the Cerebellum (the exporter packs only
  `nac.json` and `ec.json`). Trigger walk: no row fires (`behavioral_graduation_candidates.md`, 2026-10-04).
  Guard: `tests/unit/test_cerebellum_persist_908.py`.
- **The Cerebellum's read side is marked Dormant, and the docs say what runs** (#909, engram plan E2).
  `Cerebellum.predict`, `query_engrams`, `observe_action_sequence` and `ProgramRegistry.observe_sequence` carry
  `Dormant since 2026-10-04: no production caller`, as do `cleanup_program` and the `embodiment/engrams.py`
  module (beside the existing markers on `form_engram`, `cerebellum_modulator_factory` and now the
  `CerebellumModulator` class); `EngramConfig.gate_tightening_factor` is marked unread.
  `docs/embodiment_guide.md`, `docs/skills.md` and `docs/embodiment_yaml_reference.md` no longer describe motor
  engrams, program crystallization, a program executor or a live `CerebellumModulator` as running: only
  forward-model training runs. The same correction runs through the troubleshooting guides, `reference.md`,
  `index.md`, the wiring README and the roadmaps. Guard: `tests/unit/test_cerebellum_dormant_909.py` fails when a dormant symbol
  gains a caller.
- **The affordance annotators no longer promise a danger label they cannot produce** (#910, engram plan E3).
  `SensePresenceTool._annotate_aff`, `BioEnrichmentPipeline._annotate_affordance_valence` and
  `SenseToolsTool._nac_annotation`'s substrate fallback printed a danger label when `NAc.reward_bias` was
  negative, but every writer clamps `reward_bias` to `[0, max]`, so an affordance that hurt the agent read the
  same as one it never tried. The unreachable branches and the docstrings that advertised them are gone (owner
  decisions 2026-10-04): these annotations are `[effective]` (`sense_tools`: "similar affordance worked well") or nothing, and harm can
  only remove that label.
  `sense_tools` still shows learned harm from negative causal links (`caution: …`). No behaviour changes for any
  state a writer produces; `NAc.load_state` does not re-clamp yet (#1102). `discovery.py`'s two
  `except Exception: pass` now report through `log_swallowed_exception`. Reading the stores that do hold harm
  is deferred, with a strict-xfail revive marker. Guard: `tests/unit/test_affordance_danger_label_910.py` plus
  the injected-negative-bias tests in `test_tool_discovery.py` / `test_bio_enrichment.py`.

- **`damage_component` aimed at a part the body does not have now fails instead of reporting damage that never
  landed** (#873, the no-silent-fallback half). The tool used to subtract the damage from the root
  `vital_metrics["health"]`, publish pain and return `success=True`. On a derived-health body the same call's
  `evaluate_failures()` re-derived health from the parts, so the damage vanished; on a flat-`hp` body (`wolf`) it
  landed on an orphan `health` key. It now returns a retryable `INVALID_INPUT` error naming the parts that can
  take damage, and writes nothing and publishes no pain. A reflex aimed at a missing part is therefore booked
  `failed`, not `acted`. The bodies whose archetype reflexes target parts they lack now fail every damage reflex.
  Their damage never landed there before either, but they published pain and counted as a response. Humanoid
  (`torso`/`legs`): the `reachy_mini` bodies (incl. the Exp 54 cradle body `reachy_mini_infant`), the `minecraft_*`
  bodies, `creatures/revenant`, `creatures/skeleton_warrior` and the `npcs/*`. Quadruped (`torso`/`wing`/`combat`):
  wolf, `vehicles/horse`, cyberdog, giant_spider, alien_xenomorph. None of these has a damageable part, so on them
  `damage_component` cannot land at all, from the narrator or a reflex: a narrative sim on one of them (e.g. a cradle
  sim with `--embodiment bodies/reachy_mini_infant`) now books those reflexes `failed`, and they re-dispatch where
  they used to act. Exp 54's Phase B/C readout harness builds no reflex registry and is unaffected.
  `bodies/base_humanoid` (the default), the infant bodies and `creatures/dragon` have every targeted part.
  The output's `fallback_to_entity` key is gone. Failing a missing part is the roadmap's interim; whether to resolve
  it to a default or nearest part stays open, with the other three design points (sum vs weighted mean, partless
  bodies, archetype reflex sets), in `docs/plans/deferred/reflex_layering.md`. The narrator prompt still suggests
  parts the default body lacks (#1093, Session A's file). Ledger: T3-9 (Exp 09)'s "SEM body change" trigger fired
  and is discharged by its evidence run, which never took the fallback (see `behavioral_graduation_candidates.md`).
  Guard: `tests/unit/test_damage_component_no_fallback.py`.
- **A tool failure whose pain was dropped no longer switches off world-driven body-pain learning for the rest of
  the session** (#851). `ToolPainBridge` kept each running invocation pending until its completion, embodiment
  failure or failure pain arrived. A failure whose pain never reached the bridge (a repeat failure inside the
  PainDetector cooldown, the PainBus refractory gate, or no detector wired, which is every failed call in the
  Minecraft harness) stayed pending forever, and `_on_embodiment_pain` skips attribution while anything is pending,
  so out-of-band embodiment pain stopped reaching NAc without a word. `Executor.execute` now retires the invocation
  (`ToolPainBridge.finish_invocation`) in a `finally` around the started invocation (`Executor._run_started`), so every
  exit retires it, raises included; `_pending_tools`/`_pending_contexts` no longer grow without bound. Ledger: the
  trigger walk fired T1-4, T1-13, T1-14, T1-15 and T3-9 and discharged each structurally (the out-of-band path
  creates no causal link and cannot move `_reward_bias`; see `behavioral_graduation_candidates.md`). Guard:
  `tests/unit/test_tool_pain_pending_leak.py`.

- **An approved PLANNING proposal no longer ends the run, and is credited to the situation it was proposed in**
  (#1083, owner decision 2026-10-04). The autonomy `Proposal` the loop queues for approval had no
  `cluster_id`/`clusters`, so recording an approved action's outcome raised `AttributeError` after the tool had
  run: a false "Approved action failed" ERROR, then the handler's own record raised and ended the run. The
  `Proposal` now references the `LLMProposal` it was queued from (`source`), and the approved path reads the
  proposal-time situation from it, so its credit is keyed to the same situation as the autonomous path. That is
  the key, not full parity: the approved path still skips the tool's learning side effects (drive relief,
  embodiment failure), the Hippocampus capture (`_loop_capture_action`: the situation trace and its novelty) and
  `_record_plan_outcome`, all of which the autonomous path runs. In-tree, only an external
  `proposal_queue.approve` call reaches this path: the loop's non-interactive auto-approve never fires, because
  `plan_approval` always prompts, so queued proposals expire silently. Both gaps are
  [#1085](https://github.com/dennys246/Maxim/issues/1085) (owner decision 2026-10-04: wait for a human; one
  shared execute-and-learn function). Guard: `tests/unit/test_approved_proposal_situation_1083.py`.
- **The simulation narrator recovers from its own mistakes, and the openings it reads are coherent** (narrator
  reliability before O19 campaign 3). A five-angle investigation found every remaining abort path in the
  instrument, not the memory mechanism under test.
  - A planning-failure retry now says why the last answer failed (no tool called, "not ready", "goal achieved"
    without a tool, unreadable JSON). Byte-identical retries had recovered 0 times.
  - The narrator keeps one planning request in flight. Inputs that arrive meanwhile (a diversity checkpoint)
    ride the next follow-up instead of preempting or losing it (#1048).
  - Its opening prompt lists exactly the tools in its registry, embodiment tools included. The "Do NOT use
    respond, internet_search, bash" line is gone.
  - A resumed session lists the tools and treats a previous session with a different goal as context only.
  - New opt-in `--sim-run-full-turns`: `finish_simulation` is refused until `--sim-max-turns` is reached, so a
    harness gets the session length it asked for. Without the flag nothing changes, and an observe-only narrator
    is exempt.
  - The AUT's prompt and loop are unchanged.
- **An agent is offered "think first" only if its loop can continue the thought** (#1052). The simulation
  narrator's prompt invited `ready_to_act: false` ("false to keep thinking", and the PFC preamble, which reaches
  every sim agent). But its loop has no bio-enrichment pipeline, so no deliberation cycle could continue the thought,
  and each such answer counted as a planning failure (D13) until the sim aborted `planning_failed`. That is how O19
  Exp 10 campaign 2 attempt 1 ended, in the resumed garden phase. The planning loop now says whether it can
  deliberate (`LLMRequest.deliberation_available`, set from "has a pipeline"). For a loop that cannot, the prompt
  drops the "keep thinking" option and the PFC preamble. The AUT, which has a pipeline, sees its prompt unchanged.
  A resumed session's narrator now gets the same first-action line a fresh one does, in every mode: one chooser
  (`sim_types.kickoff_instruction`) serves observe-only, campaign-protocol and generative sessions alike.
- **The simulation's stall detector no longer nudges a narrator that is busy** (#1042). Two defects made its
  suppression dead: the in-flight call registry recorded each routed call under its cost-budget tier (`normal`, ...)
  while the detector asks for the request's lane (`large`), and it only counted moments when an LLM call was running.
  On mistral-7b, nudges fired every ~30 s while the narrator waited on the agent, and their stale replies exhausted
  the planning budget (O19 Exp 10 attempt 1). Now the router registers the request's lane (one `PLANNING_LANE`
  constant shared with the detector), the narrator counts as busy for the whole of the agent's turn, and an in-flight
  call is judged wedged by its byte silence when it streams, or by its age when it does not (past the time it is
  allowed: its own timeout as LLMWorker stamped it, a timeout-retry's doubled allowance included, else the worker's call
  timeout, default 300 s; or a longer lane timeout; plus the stall margin). Follow-ups: #1043, #1044. Suppression
  holds back only the idle nudge, never ping-pong; a registry failure in the detector is now reported.
- **An agent's prompt names only tools it has** (#1042). The simulation narrator was shown `internet_search`,
  `write_file`, `read_file`, `speak`, `respond` and more by the generic tool guidance, a "REAL-TIME DATA: use
  internet_search" hint, the planning-mode examples, the PFC preamble and the follow-up templates. It proposed them
  until the planning budget aborted the sim (O19 Exp 10 attempt 1). Every prompt section now declares whether the
  builder wrote it or it is data (`PromptBudgeter.add(..., source=)`, required). Builder text is gated on the
  agent's roster in one place, checked against every registered tool name; data is never rewritten. An agent whose
  roster holds every tool a passage names sees it unchanged (one ONE-CALL prefetch line now quotes its tool names);
  an agent missing some sees less text, including the active mode's context prompt. The executor's
  unregistered-tool reply no longer suggests a decoy or hint tools the agent lacks, and the tool-call system prompt
  sent to every backend no longer says "use 'respond'". A "choose your next tool" follow-up lists the
  agent's own tools on its first attempt, not only on a retry. The narrator's decoy `respond` stays registered (a
  stray call still gets its redirect) but is no longer advertised (`Tool.advertised`). A real-time keyword must
  start a word ("know" no longer matches "now"). The narrator's stall and diversity messages label the agent under
  test's tools as not its own, and its `inspect_aut` description labels the subsystems it queries as the agent under
  test's. Ledger row T1-2 (Exp 37) is STALE: its "prompt construction change" trigger fired.
- **Cloud auto-detect (C7a) no longer overrides config.json** (#1030). A solo run with a cloud key in the shell
  replaced a local `llm.profile` set through `maxim config` with a billed cloud profile, and `cloud.enabled false` (the
  documented off-switch) did nothing. It now stands down for a configured local or unknown profile, `cloud.enabled
  false`, or an unreadable `config.json`, and where `config.json` sets a cloud gate it exports that value rather than
  its own default (the cloud gates are read only from the environment; #1034 tracks the other roles).

- **A follow-up retry after a rejected tool is no longer a byte-identical resend** (#935). The follow-up prompt never
  listed the agent's own tools, and `PromptBuilder.build_prompt` returned it without reading `failed_tools`, so the
  sim narrator kept proposing the AUT's `sense_tools` until the D13 budget ended the run `planning_failed` (every
  Sim-Short re-run since August). A retry now names the rejected tool and lists the agent's own; the first attempt
  is unchanged (with the opt-in `MAXIM_TOOL_FAILURE_HINTS` off, the default). The failed-tools hint says to call
  `sense_tools` only to an agent that has it. This fixes the mechanism; that a Sim-Short run now gets past the
  narrator's retries is shown only once a run does (the O19 re-runs).

- **The Exp 53 verdict's `scoped_lines_stamped` reads true for real runs** (#1019). Since provenance rides once per
  run, it now checks each scoped line's `provenance_sha256` against its run's block (`live_common.provenance_digest`,
  the one digest definition) instead of requiring the block on every line. The Exp 61 apparatus refusal now names
  its reason, and the handler-rule test asserts it scanned the four evidence helpers.

### Added

- **A body-consequence record for every tool the agent runs on its own body (grounding GL2a; record-only, no
  behaviour change):** `ToolOutput.interoceptive_outcome` carries one `InteroceptiveOutcome`
  (`embodiment/sem.py`) per invocation that reached `tool.run` on an agent-bound body: the invoked
  affordance's own declared drives before and after, net of the drift the body applied during the call,
  plus a body-agnostic core (relief and harm as the drop and rise in drive pressure, nociception, drive
  pain, urgency) and the drives whose breach latch cleared (satiation). The loop capture persists it in the
  trace's `EncodingSignals.extra["interoception"]`; `encoding_tag` never reads `extra`, so the drive
  pressure, relief and pain a trace encodes with, its tag and its storage strength are byte-identical
  (pinned by a golden taken before the change). The field is `repr=False`, so `str(ToolOutput)`, which the
  Hippocampus persists and substring-searches, is unchanged (#1189). Nothing reads the record to act. It
  carries no event id yet (the id and its cross-session resume land together later, owner decision G17),
  and bodies without an `agent_id` (`maxim.create.embodiment()`, foundry and probe bodies) record nothing.
  `Embodiment.tick_vital_drift` now returns the drift it applied (same values written, pinned over every
  shipped drive body), and `Embodiment.outcome_window()` records it per thread. Each loop trace, compressed
  ones included, grows by the record (about 0.5 KB with no drive, 0.8 KB with one).
  (`docs/plans/autonomic_layer.md` §5.2)
- **Every writer the ledger cites stamps what its record is, and an event log says how its run ended**
  (M1b PR 5a-2).
  - Orient event logs (`live_common.JsonlLog`) declare evidence vs non-support. An evidence run ends in exactly
    one terminal line, `ok` only through an explicit `finish("ok")`. An exception, an early return or an abort
    event (`abort` / `*_aborted`) ends it `failed`, so the data lines of an aborted run never count.
  - Every line carries its `mock` flag, a per-log run id and a provenance digest; the full code provenance rides
    once per run.
  - The Exp 53 verdict is its own record rather than lines appended to the records it judged.
  - Instrument checks pass only at their frozen parameters, and the live survival harnesses (Exp 58/60/61, R3)
    authorize a run only on a stamped, passing check, no longer on `all_pass` (a pre-M1b apparatus record must
    be re-checked). Exp 52 Phase A reads `NOT_FROZEN` off its frozen parameters.
  - Diagnoses (the L11 geometry probe, the Exp 62 precheck) and headers (the Exp 44 campaign start) are never
    support.
  - A verdict over a file holding any smoke row, or rows that do not say, is itself `mock`.
  - The Exp 62 precheck gains the gated dirty-tree refusal it lacked and records an instrument error instead of
    dropping it.
- **Every experiment record says what it is, in the shape the evidence gate will read** (M1b PR 5a).
  - Harness rows are stamped where they are written (`scripts/_provenance.py::stamp_harness_row`):
    `record_kind`, `status` (a refusal is `failed`) and an explicit `mock`.
  - Verdicts (`stamp_verdict`) name their `kind`, their rows file repo-relative with the sha256 of the bytes
    they parsed, and a scope naming every row they read (`{"all_rows": true}` for a whole file).
  - The provenance block names its `harness_family` (`in_process` / `spawning`), stamped by `_provenance`
    itself. The Exp 56/57 harnesses, which import `maxim` rather than spawn it, now stamp in-process
    provenance, and a provenance failure there or in their analyzers exits 3 (a refusal) rather than 1 (FAIL).
    The harness lint refuses in-process provenance in a `maxim` spawner, and the `harness_family` literal
    outside `_provenance.py`.
  - An Exp 49 trial whose `maxim` crashed is now a `failed` row, not a trial.
- **The pre-registration lint governs re-runs** (M1b PR 4).
  - A re-run's data needs its own PRE-DATA declaration, landed first. It is either an amendment scoped to
    the entry (`**Amendment N — <date>, PRE-DATA, for \`<entry>\`, …**`), or, for an experiment that never
    had a pre-registration, a re-run pre-registration from `docs/experiments/protocols/TEMPLATE_rerun.md`.
  - Re-runs were silently out of scope before this: the post-D53 re-runs (`42d53`, `52d53`, `53d53`) and the
    Exp 09 / Exp 10 re-runs.
  - Declarations are timed by walking the pre-registration's history, so re-scoping or relabelling a header
    after the data no longer passes.
  - The allow_dirty echo must name the entry.
  - The exception lists are frozen. The nine existing re-run entries are listed with reasons.
  - `--json` prints each entry's classification for the evidence gate.
- **The behavioural-graduation ledger is machine-readable** (M1b PR 3).
  - Every row of its two status tables has a stable ID (`T1-1`…, `T3-1`…) and opens with
    `**Status: <TOKEN> <date>**` from a closed vocabulary, with ranks.
  - A positive status carries an `**Evidence:**` field of tracked records under `docs/experiments/data/`.
  - `scripts/lint_ledger_format.py` enforces it through the shared parser `scripts/_ledger.py`, the one the
    evidence gate will use. It checks:
    - that each cited record is a tracked file or a session directory holding a report, never a
      script, README, symlink or aborted capture;
    - that dates never move back and a raise needs a later one;
    - that IDs never vanish;
    - that `LEGACY` is never entered.
  - It replaces `lint_claude_md_invariants.py`'s EARNED-row check.
  - **Two rows are now `STALE`, which blocks the next release until they are re-run:** Exp 10 (T1-1) and
    Exp 09 (T3-9). Their re-runs ended `planning_failed`, a typed abort, which cannot back a status (owner
    decision).
  - EC pattern completion is `LEGACY`: its records are lost.

- **A harness row names the sims it ran, and says what each one ran under** (M1b PR 2, #1003).
  - The sim reports a harness spawns live under the gitignored `data/`, so the committed row is the only
    record a ledger gate can read. Each harness mints a run id (`scripts/_provenance.py::harness_run_id`,
    always fresh; an inherited `MAXIM_HARNESS_RUN_ID` is kept as `parent_harness_run_id`) and sets it on
    every sub-sim; the sim stamps it into `report.json` as `provenance.harness_run_id`.
  - The harness then reads back the ONE report its spawn wrote (`find_own_report`: new since a snapshot
    taken just before the spawn, carrying its run id), never the newest directory, and echoes that
    report's evidence into the row as `sims` (`sim_evidence`: session, finish reason, `ts`, code,
    dirty flag, per-role profile and context). `depends_on` echoes every session the home already held
    (a copied or transplanted home, a `--resume-sim` target). A sim that exits non-zero, or whose report
    cannot be identified, is a failed run (`spawn_evidence`).
  - Exp 37 (`benchmark_cross_session.py`) and Exp 41 now stamp the harness `provenance` block into every
    record; before, both discarded their preflight's result, so no record said which code ran and an
    `--allow-dirty` run never recorded its allowance. Exp 41, Exp 42 and cradle-mother nest the block
    under `provenance` (Exp 42 and cradle flattened it); Exp 44's manifest rows do too.
  - **A failed run is a row** (`status: "failed"`, the reason and whatever evidence exists), not a
    dropped trial: Exp 41, Exp 42 and cradle-mother dropped them, and Exp 37 aborted the fire without a
    record (it still aborts, after writing the row). The analyzers exclude failed rows and report how many
    they excluded; a row with no `status` (every committed row) is still a trial. A resume re-runs a
    failed key; Exp 37's resume prune keeps failed rows rather than erasing the record of an abort.
  - Every evidence record says what it is: `record_kind` is `sim_report` on every sim report,
    `harness_row` on the rows of every harness that spawns `maxim` and of Exp 56/57, and `verdict` on the
    Exp 56, 57, 60, 61 and 62 verdicts.
  - A resume says whether it loaded: `report.json` carries `provenance.resume` with the requested name,
    the directory the stores were read from and the one the resume prompt resolved, each store's outcome
    (`loaded`, `absent`, `failed:<Exc>`, ...) and `resume_loaded`, true only when both resolutions agree
    and every store the prior session wrote was restored. The two resolve `--resume-sim` separately (the
    prompt also takes a prefix; #1009 is the root cause), so a prefix resume injected the prior summary
    and restored no memory, silently. Exp 37 and Exp 44 now refuse such a resume. Stamping only: the
    restore itself is unchanged (`orchestrator.py::_restore_aut_from_session`, extracted from
    `start_simulation_mode`, which shrinks 3313 -> 3277 lines; an owner-approved fenced touch).
  - A failure found after the report (a missing `actions.jsonl`, an incomplete cradle fade) keeps that
    report's evidence in the failed row; a failed row's `reason` is its first line, capped at 500
    characters (the stderr tail stays in the run log). Exp 37 rows say `mock: true` for a mock fire.
  - `scripts/lint_harness_provenance.py` checks the stamps on the AST: a harness that spawns `maxim` must
    call `executed_code_provenance(..., out_path=...)` (the preflight alone no longer passes) and name
    `record_kind`; one that spawns `--sim` must also set `MAXIM_HARNESS_RUN_ID` on the spawn, find its
    report through the finder and echo it.
- **Changed:** every provenance stamp names the FULL commit id (`utils/code_tree.head_commit`): sim reports
  stamped 12 characters and harnesses git's default abbreviation, so equal commits compared unequal. A
  survival campaign resumed across this change refuses, because its rows then name one commit two ways.
  Exp 37 Arm A, the Arm C prior and every Exp 41 run now start from a fresh data home: a relaunch into an
  existing workdir used to inherit the earlier attempt's persisted substrate (#446). Exp 37's
  `HARNESS_VERSION` is 1.1; its `SCHEMA_VERSION` stays 1.0 (the fields are additive, and its analyzer
  refuses any other schema, so the committed files must still reproduce without a flag).

- **A sim's `report.json` records which code, interpreter, model profile and context budget it ran
  under** (mechanization backlog M1, first half).
  - New `provenance` block, in `scripts/_provenance.py`'s vocabulary so the prereg lint reads it as it
    reads a harness's own:
    - taken at sim start: `executed_git_hash`, `working_tree_dirty_src_scripts` (a clean tree over
      `src/` and `scripts/` only), `executed_maxim_file`, `python`, `pythonpath`, `maxim_version`, and
      `configured_n_ctx` (the `llm.n_ctx` setting an owned local server spawns with, with its source);
    - per LLM role (`language_`, `aut_`): the router's own `profile`, its configured `router_n_ctx`, and
      the worker's `budget_n_ctx`, which is that window clamped to the smallest declared provider
      context. A remote server's own window is not knowable from the client and is not claimed;
    - `code_tree_sha256`: a sha256 of the `src/`+`scripts/` code on disk -- every tracked path, every
      untracked one the repo's own `.gitignore` files do not exclude, and every path in HEAD, each framed
      with its content (a file's bytes, a symlink's target, or deleted). Git supplies only the path set,
      so no git config or index state (external diff, per-user excludes, assume-unchanged,
      `core.fileMode`, autocrlf) can hide a change; index state can only move it toward "different", so a
      clean tree's digest is fixed by HEAD alone, and inherited git location and pathspec
      variables are dropped. Its boundary: a path the repo's `.gitignore` files exclude is assumed not to
      be code, and the rules that decide it are hashed with the code (the root `.gitignore`, every
      committed `.gitignore`, and any untracked one except inside a directory the committed rules
      already exclude; #998). `scripts/_provenance.py` stamps the same digest into harness records, so
      M1b's lint can bind a dirty sim report to the harness record that allowed it (owner decision
      after a security review: the allowance lives only in the harness record a human granted; a sim
      report never carries `allow_dirty`);
    - the code is stamped again at report time: the run counts as dirty if either stamp saw a dirty tree
      (code imported lazily after the start is code too), and `code_changed_during_run` is true when
      the commit, the clean-tree state or the digest moved during the run; the end values are kept
      beside the start ones.
  - A tree that cannot be established (a PyPI install, a `maxim` imported from inside some other repo,
    a git failure) stamps `executed_git_hash: "unknown"` and counts as dirty: unknown never reads as
    clean.
  - New `ts`: the run's start in epoch seconds, the data time the prereg lint reads (the old `timestamp`
    is a naive local string).
  - `simulation.report.build_report` takes `started_at=` and `provenance=` as required keywords, so a
    caller cannot forget them; an empty stamp is still possible, and the ledger lint (M1's second half)
    will read it as unestablished.
  - Two small public accessors on `LLMWorker`: `router` and `n_ctx` (the clamped budget).

- **`maxim config downgrade` and `maxim config restore-preserved`: a newer config.json after a downgrade
  is never silently stripped** (#974, owner decision 2026-09-28).
  - `maxim config set` on a file written by a newer Maxim now REFUSES and names the way out. Before, it
    rewrote the file with only the settings this build knew, and the newer build's settings vanished.
  - `maxim config downgrade` keeps the settings this build knows and moves the rest to
    `config.preserved.json`. The sidecar is owner-only, is written before the config, and is never read
    for configuration.
  - After upgrading, `maxim config restore-preserved` shows each set-aside FIELD the new build knows
    (current → preserved, plus the version and time it was set aside). Every setting except a short list
    of tuning knobs is flagged security-relevant. A preserved section is merged field by field, never
    wholesale. It re-validates everything and restores only on a `y` at an interactive terminal; there is
    no flag to skip that.
  - **Injection review:** every printed name and value is escaped; the sidecar read is size-capped; both
    new writers are on the operator-only config-writer CI allow-list.

- **`--operational-mode passive|active|singularity`: the operator's launch grant for capability**
  (#829, owner decisions).
  - The CLI had no way to choose the operational mode. It came from the run mode, through the legacy
    name map.
  - The flag is the human path #924's strict rule assumes. It sets the mode dispatch enforces, what the
    model is shown (the tool roster, context prompt and Default Network), and the tool registry's file
    containment. It works in the CLI agent loop (`--mode agentic`) and the robot runtime (the other run
    modes).
  - It needs an explicit `--mode`, and it is refused (exit 2), never silently ignored, with `--sim`,
    `--research`, `--benchmark` or `--foundry`, or with a one-shot action that runs no agent
    (`--list-models`, `--delete-model`, `--clear-memory`, `--generate-simulation`,
    `--audit-architecture`).
  - `singularity` (code execution) is reachable only this way, announced on stderr and in the log.
  - Without the flag, the mode a run starts in is unchanged. How runtime mode requests are handled
    changes with or without it (see Changed).

### Security

- **Web search obeys the operator's internet policy, and the policy can no longer be changed under the
  tools** (#832 items 1, 5; owner decisions 2026-09-28).
  - `internet_search` read only on/off and the timeout. Its results are now filtered through the
    policy's `allow_domains` / `block_domains` (a list check that resolves nothing; the fetch that
    follows a link runs the full check), and its rate limit is the policy's `max_pages_per_minute`,
    read per request. The tool's own default block entry named `grokipedia`, which matched no host; it
    is now `grokipedia.com`.
  - `InternetAccessPolicy` is frozen and holds only the operator's rules. On/off belongs to the runtime
    toggle and is composed at read time by the new `EffectiveInternetPolicy`, which every internet tool
    now receives.
    - Domain lists are normalised frozensets: lowercased, trailing dot dropped, and IDNA for Unicode
      names. The tool's own list and the hosts go through the same normaliser, so
      `grokipedia.com.` no longer slips past.
    - A bare string, an empty name, a non-boolean flag and a non-positive limit are refused. In the file
      that means internet goes off until it is fixed; a whole-number float such as `10.0` is accepted.
  - **Shape changes (a parallel review before the freeze):**
    - Three fields that nothing ever read (`allow_paywalled_with_credentials`, `retention_seconds`,
      `citations_required`) are retired.
    - The private lowercased copies of the domain lists are gone. `dataclasses.replace` copied them
      stale, so the old list stayed enforced.
  - **An unknown key in `util/internet_policy.json` now fails closed** (internet off, logged), like a
    corrupt file.
    - A typo such as `block_domain` used to be ignored, silently dropping the block list.
    - The retired keys (and a stray `enabled`) load with a warning, so files written before this keep
      working.
    - A policy file written by a NEWER build, with a field this build does not know, turns internet
      off here (a downgrade fails closed).
  - **A corrupt or unreadable toggle file (`util/internet_access.json`) now fails closed too**, and so
    does one whose `enabled` is not a real boolean (a hand-written `"false"` is a truthy string).
    - It fell back to the default (on), so a corrupted "off" turned internet back on.
    - A missing file still means on.
    - A refusal names which file is unreadable rather than a bare "disabled".
    - The startup hint now says to delete only the toggle file, since the policy file holds the
      domain lists.
  - A wildcard entry (`*.example.com`) is refused: it matched nothing. A domain already covers its
    subdomains. Unicode entries match their punycode host; the IDNA 2003/2008 gap for `ß`-style names
    is #968.
  - The policy cache is keyed on the file's identity (mtime in ns, inode, size), taken before the read,
    so an edit within one mtime tick is seen on the next request. A state directory that cannot be read
    disables internet instead of crashing the registry build at startup.
  - A search result whose URL does not parse is dropped on its own; it used to fail the whole search.
- **Downloads and backend URLs check the address they actually connect to** (#921; the #824 fix,
  extended to the two paths it left open).
  - **Downloads** (`download_to_file`: model downloads, Oasis bundle pulls) follow redirects, and every
    hop is now a checked connection. Owner decision: a download stays in the address class of its
    **first dial**. If that dial is public, so is every later hop, so a public registry can never redirect
    into your LAN or the cloud metadata address. A LAN or loopback URL you configured (a local Oasis, a
    mirror) stays unrestricted. The class comes from the connection itself, not from a separate lookup
    that a hostile DNS answer could steer.
  - **Backend base URLs** (the peer and OpenAI-compatible backends) were checked by
    `validate_base_url` on its own DNS lookup, then looked up again to connect. Its rules are now
    enforced on the address actually dialled:
    - public-only when local endpoints are not allowed;
    - a cleartext `http://` URL only reaches a private network, never a public host.

    This covers inference and the peer's health and discovery probes, which carry the bearer key.
  - **One classifier.** `validate_base_url` and the connect-time checks share
    `utils.net.is_public_address`. Edge change: a CGNAT address (100.64.0.0/10, Tailscale's range) now
    counts as non-public, so an `https://` backend there needs `allow_local_endpoints`, and a cleartext
    `http://` backend there is now allowed wherever local endpoints are (the peer backend's default;
    the OpenAI-compatible backend needs `allow_local_endpoints`).
  - **Proxies** (owner decision). Downloads and backend URLs still honour a configured proxy
    (`HTTP(S)_PROXY`, `ALL_PROXY`, or the macOS/Windows system proxy), using httpx's own `NO_PROXY` rules,
    per URL and on every redirect hop. A URL the proxy carries is not address-checked (the proxy dials
    on Maxim's behalf), and one warning per process says so. Every direct connection, `NO_PROXY` hosts
    included, is checked. The model-chosen fetch (#824) never uses a proxy.
  - The OpenAI-compatible backend now receives an address-checked HTTP client that keeps the SDK's
    defaults (redirects followed, its connection limits). A refused connection is logged with its reason
    instead of the SDK's bare "Connection error.".

- **The host coding tools no longer inherit the parent's environment, and run in a contained root**
  (#949).
  - **Environment.** `bash`, `execute_file`, `run_tests`, `git_diff` and `git_commit` spawn their
    processes with an **allowlisted environment** (`tools.base.host_tool_env`: `PATH`, `HOME`, locale,
    `PYTHONPATH`, `VIRTUAL_ENV`, `XDG_CONFIG_HOME`, `GNUPGHOME`, `GPG_TTY` and a few others). API keys, peer
    keys and every other environment variable, `MAXIM_*` included, are dropped.
    - Also dropped, deliberately: `SSH_AUTH_SOCK`, so SSH commit signing and git over SSH stop working
      from these tools; `GIT_*`; proxies; and CA bundles. Extending the list is a code change.
    - Files the user can read, such as `~/.config/maxim/api_key`, stay reachable. These are host tools,
      not a sandbox.
  - **Working root** (owner decision). `run_tests`, `git_diff`, `git_commit` and `execute_file` run in
    the project (the process working directory) when it lies inside the mode's allowed directories;
    otherwise they run in the first allowed directory, such as a sim tmpdir or the console root.
    - git never searches above that root (`GIT_CEILING_DIRECTORIES`). Before any git call, the tool also
      checks that git's resolved repository and worktree lie inside the allowed directories, so a
      model-written `.git` gitfile cannot redirect it.
    - A model-supplied `test_path`, diff path or commit file must resolve inside the allowed
      directories. Paths inside a `bash` command or the `run_tests` argv are not checked.
  - **git hardening.** Every git call disables hooks and fsmonitor. `git diff` also disables external
    diff drivers and textconv, and `git commit` disables signing (a repo-local `gpg.program`).
    `git_commit` passes `--` and refuses option-shaped file names.
    - **Not closed:** a model that can write a repository's `.git/config` can still make git run code
      through clean/smudge filters, which no git switch disables. That is why both git tools are
      opt-in. Refusing writes under `.git/` is tracked in #957.
  - **`git_commit` is opt-in: set `MAXIM_ALLOW_GIT_COMMIT=1`** (owner decision). It was the one host
    coding tool with no gate.

### Changed

- **The survival harnesses write one campaign per file and never append onto a legacy file** (M1b PR 5a-3,
  #1022). Exp 61/62 and R3 default `--out` to the campaign's own file; Exp 58/60 require `--out`; Exp 62 `run`
  requires its campaign's replay row; R3's gauntlet is keyed by campaign. Every survival writer refuses to
  append to a file holding unstamped rows or rows from another code tree.
- **CLI changes in the survival harnesses (M1b PR 5a-3):** `--out` is required for Exp 58/60; `--campaign-id` is
  required for Exp 62 `run` and R3 `bench`; R3's `report --json` file moves its COMPLETE/INCOMPLETE to
  `r3_status` (`_format_version: "1.1"`).
- **`stamp_harness_row` requires the writer's epoch `ts`.** The Exp 53/54 verdict kind comes from what the runs ran
  under (`exp54_verdict` for Exp 54), not a flag. The Exp 53 manifest and targets, R3's gauntlet and report, and
  the gate6 payload now carry a record kind. Exp 56's analyzer never renders a PASS without its no-op kit.

- **Breaking, to stable surfaces (#939, #950; owner decisions 2026-09-28).** Each change turns a
  silent loss of memories into an error. The owner should confirm at the cut whether they fit a
  patch release.
  - `maxim.create.agent(name)` raises `FileExistsError` when the agent's home already holds
    persisted state.
  - `Hippocampus.save()` / `ATL.save()` raise `StoreOverwriteRefused` over an existing file the
    instance never read. It is newly exported from `maxim`, and is also a `FileExistsError`.
  - `Hippocampus.load()` / `ATL.load()` raise `FileNotFoundError` on a missing file; `missing_ok=True`
    keeps the old load-if-present.
  - `maxim.load.hippocampus/nac/atl` raise `MemoryCorruptionError` for an unreadable file, instead of
    a raw `JSONDecodeError`.
  - New: `save(overwrite=)`, `allow_overwrite()`, `may_write()`, `load(missing_ok=)`.
  - Details under Fixed.

- **Breaking, to stable surfaces: run directories resolve through `resolve_run_dir`, and the API follows
  `MAXIM_DATA_HOME`** (#932; owner decisions 2026-09-28). The owner should confirm at the cut, with #939/#950,
  whether these fit a patch release. Still resolving on their own: the orchestrator's `--resume-sim`
  (homed after its characterization tests) and five experiment harnesses that scan a data home they
  created or archived (listed in the persistence-config brief).
  - `maxim.load.session(id)` resolves an exact ID or a path first, the same way the CLI does. An ID that
    names no directory is still tried as a prefix, but a prefix matching several sessions now raises
    `maxim.RunDirAmbiguous` (newly exported; a `MaximMemoryError` and a `ValueError`, as is
    `RunDirNotFound`, both now in `maxim.exceptions`) listing them. Before, the NEWEST match was
    loaded silently, even when the ID asked for was an exact match of an older run.
  - Because it resolves like the CLI, a bare ID is also looked up in the working directory: an ID that
    names a directory there too is refused as ambiguous, and one that names only a directory there loads
    it (its metadata is empty without a `report.json`). Pass a path to be exact.
  - `maxim.run`, `maxim.observe` and `maxim.recall` default to the data home (`MAXIM_DATA_HOME`, else
    `~/.maxim`), not a literal `~/.maxim`.
  - `maxim.run(learning=True)` keeps its agent in `<home>/agents/api_agent/`, not flat in
    `<home>/sessions/`, so `recall(agent_id="api_agent")` reads it and `--clear-memory` now reaches it.
    The first run after upgrading moves the old files there once, whole or not at all: staged beside it,
    fsynced, and renamed into place (`atomic_io.atomic_install_dir`, which refuses a populated target),
    with the originals deleted only after the rename. It never moves them over an agent already there: it
    leaves them and names them in a warning. A user who set `MAXIM_DATA_HOME` had the agent in
    `~/.maxim/sessions/` anyway; it is never moved across data homes, and `run()` without `home_dir`
    names it in a warning (owner decision).
  - `--sim research`, pre-parsed campaign analyses and `scripts/spike_dm_pipeline_audit.py` write under
    `<data home>/sim_reports/`, not a `./data/sim_reports/` relative to wherever the command ran.
    Existing `./data/sim_reports/` directories are left alone.
  - `scripts/check_oscillator_coldstart.py --session` takes a simulation's ID or directory, resolved by
    `resolve_run_dir`; it hard-coded `~/.maxim`.

- **`build_tool_registry` takes a required `internet_launch_enabled` and builds the policy getter
  itself** (#832 item 4). The `internet_policy_getter=` parameter is removed, so no caller can hand
  the internet tools a bare policy. Forgetting the decision is a `TypeError`, not "no internet".
  - The sim, console and API registries state `False`, which is today's behaviour.
  - An AST test (`test_only_the_builder_wires_the_internet_tools`) fails any module but the builder
    that constructs an internet tool, passes `get_internet_policy=`, or imports the getter (an alias
    included). The CI grep is the belt. The old grep's pattern (`InternetAccessPolicy(enabled=`) could
    no longer match anything.
- **Internet-policy API changes** (`maxim.utils` exports these; #832):
  - `load_internet_policy` returns an `EffectiveInternetPolicy` (`.enabled`, `.can_access(url)`,
    `.domain_refusal(host)`, `.summary()`, and the operator rules as `.policy`), not the policy.
  - `InternetAccessPolicy(enabled=...)` is a `TypeError`: on/off is not a policy field.
  - `InternetAccessPolicy.can_access` moved to the view. The policy has `url_refusal(url)` and
    `domain_refusal(host)`.
  - Removed: the fields `allow_paywalled_with_credentials`, `retention_seconds`,
    `citations_required`, and `InternetSearchTool(rate_limit_per_minute=...)`.
- **The internet state recorded for the prompt is the effective one** (#832 item 3).
  - `cli.py` recorded the launch cap as `state.data["internet_access"]`, and the robot runtime
    recorded nothing. Both now record the cap AND the persisted toggle, with a readable policy file.
  - The loop's reads agree on the default (`False`); two defaulted to `True`.
  - It is still a launch snapshot: a toggle mid-session is not reflected until the per-turn read lands
    with the `agent_loop` slices (#965). No consumer decides anything on it today.
- **Runtime mode requests work, and can only lower capability** (#829).
  - A runtime request for `passive`/`active` re-exec'd with `--mode passive`, which argparse rejected
    (exit 2). Operational names now re-exec with the same run mode and `--operational-mode`.
  - Every runtime request, operational or run mode, may only lower the capability the process would
    run with afterwards. Only the launch flag raises it.
  - A request for the state the process is already in no longer restarts it.
  - A capability-only request no longer parks the robot's head.
  - Without a grant, a robot started in a passive-class run mode (sleep, train, reflection) can no
    longer re-exec itself into an active-class one (live, agentic, active). No shipped path requests
    that today; the wake handler asks for `exploration`, which was never runtime-switchable.
  - The run mode `agentic` now has a definition (active-class). It is read by the capability checks
    on mode requests; no shipped path enforces it at dispatch (the `--mode agentic` CLI loop runs
    passive), so no run's tool access changes.
  - A mode name that resolves to no definition now fails closed: it is enforced as passive, never as
    unrestricted.

- **The agent can no longer raise its own mode capability** (#924, owner decision 2026-09-27). The
  model's `mode_switch` tool now refuses any switch that gains capability — passive → active (it gains
  acting on the host) as well as any switch into singularity (#821) — and still allows lowering (active
  → passive, singularity → anything). "Gains capability" is derived from the mode definitions
  (`modes.definitions.raises_capability`, over the same dispatch refusals #826 enforces), so a new mode
  is covered automatically. An unknown target fails closed; an unknown current mode (then
  `"agentic"`) may still lower itself (#829, above, now defines `agentic` and judges an unknown current
  mode as passive). This reverses 1.3.1's "passive → active is
  unchanged": only a human can grant a raise, which becomes possible once the in-session approval
  surface (#922) exists. **Latent today:** no shipped runtime registers `mode_switch` (it needs an
  `autonomy_controller`); the rule is fixed before #829 makes the mode re-exec path work.

### Correction to 1.2.0

- **Exp 56's bundles were unsigned.** The 1.2.0 section says A's substrate was "exported as a signed
  bundle". The Exp 56 harness exports through the real CLI without `--sign`
  (`scripts/exp56/common.py::export_bundle`, at the campaign commit `9905d4d8` as today), so every
  bundle was schema 2, unsigned — the same correction 1.3.1 made for Exp 61, which reuses that harness.
  The claim rests on the shipped export and ingest path, not on signing. The 1.2.0 section is left
  as published; `release_1_2_0.md` and the experiments index carry a marked correction.

### Fixed

- **A sim that simply finishes reports `completed`, not `cancel`** (#1002).
  - The generative, DM, fixture and pre-campaign runners stop the loop by setting the same `stop_event`
    an operator's `/cancel` sets, and the shutdown sets it for every run, so every run that ended
    without a `finish_context` read `cancel`: 27 of the 37 committed `report.json` files under
    `docs/experiments/data/` (the other 10 carry `max_turns` or `planning_failed`), complete cradle
    runs included. Since #524 (2026-08-19) `cancel` counts as a typed abort, so those runs also exited 4
    and `roy_runner`, `BenchmarkRunner`, `curriculum_runner` and `research_orchestrator` treated them as
    unusable.
  - The operator's stop (`/cancel`, Ctrl+C, an interrupted reader, a top-level KeyboardInterrupt) is now
    its own event, set only by `_stop_by_operator`, and the finish reason is resolved by the
    module-level `_resolve_finish_reason`, which does not read `stop_event`. A finished run exits 0.
  - Each campaign runner's own ending is recorded at its call site (`_finish_runner`), read in that
    runner's own return shape: the runners catch their own failures and return, so without it a
    narrator crash or a fixture / DM exception would have read `completed`. A failure the runner reports is
    `error`, naming the runner (owner decision; a generative run's per-turn bridge failure is not yet
    reported by the runner, so it still reads `completed`); a generative run that hit its own turn cap is `max_turns`; a DM
    campaign's `campaign.finish_reason` is read (Ctrl+C is `cancel`, a structural failure such as an
    unknown encounter is `error`); a fixture run finishes `complete`; a pre-campaign run with any failed
    turn is `error`; an unrecognised ending is `error` (fail closed). The tests build their inputs from
    the real producers (`DMRuntime.get_rollup`, `FixtureDrivenOrchestrator.to_report_dict`,
    `run_precampaign_turns`).
  - Committed records are not rewritten; the ledger walk found no row affected (the Exp 42 and Exp 52
    harnesses ignore the exit code). The bugs ledger's D22 row wrongly said every subprocess harness
    rejects a non-zero exit; corrected.

- **The clean-tree flag that gates every committed experiment record is decided by content, not by
  `git status`** (#998).
  - `working_tree_dirty_src_scripts` (`scripts/_provenance.py::working_tree_dirty`, and the sim-report
    stamp) asked `git status`, which a per-user exclude file, `git update-index --assume-unchanged` /
    `--skip-worktree`, `core.fileMode=false`, `core.ignorecase`, replace refs, or a `GIT_DIR` /
    `GIT_WORK_TREE` leaked from a parent process could make report a dirty tree as clean.
  - Now: clean means every code path (`src/`, `scripts/`, the root `.gitignore`: the path set M1's
    `code_tree_sha256` hashes) is on disk exactly as HEAD has it, compared by git blob id computed from
    the bytes on disk, executable bit (git's owner-bit rule) and symlink target. Nothing extra, nothing
    missing; unknown (a git failure, an odd path, a submodule) reads dirty.
  - A refusal now names the first difference (`src/a.py: content differs from HEAD`,
    `scripts/new.py: not in HEAD`, ...) instead of quoting a `git status` that may show nothing.
  - One implementation: `src/maxim/utils/code_tree.py`, stdlib-only by contract. `scripts/_provenance.py`
    loads it by file path from its own tree (it still never imports `maxim`); `simulation/report.py`
    imports it. The commit hash stamped beside the flag is read the same way, so a leaked `GIT_DIR`
    cannot pair this tree's verdict with another repo's commit.
  - What reads differently now:
    - dirty where `git status` saw nothing: the hidden cases above; an edited root `.gitignore`;
      line-ending conversion (autocrlf, `eol` attributes) and checkout filters; a checkout where every
      file is executable under `core.fileMode=false` (WSL `/mnt/c`, exFAT, SMB); a sparse checkout (HEAD
      paths absent from disk); files hidden only by a per-user or rig-local exclude;
    - clean where `git status` said dirty: index-only states that leave the disk equal to HEAD (a staged
      edit reverted on disk, `git rm --cached`, an index flag), because the flag judges the code on disk;
      which `.gitignore` rules excuse a directory is taken from HEAD, not the index. Index state can
      still make a tree read dirty (a path staged but not in HEAD), never clean;
    - still clean: an untracked `.gitignore` inside a directory the tracked rules already exclude (a
      pytest cache, a venv, an npm package ship one), and a group-only exec bit. A normal clean checkout
      on a POSIX filesystem reads clean.
  - Committed records stamped `working_tree_dirty_src_scripts: false` before this change cannot be
    re-judged: they predate the code digest, so nothing on disk can confirm or refute them.
  - M1's `code_tree_sha256` shares the new path set and reader, so its values change: executable now
    means git's owner bit, a deletion frames an empty content field, and untracked `.gitignore`s inside
    directories the tracked rules exclude are no longer hashed. No committed record carries the digest
    yet.
  - Git reads no user or system config and no inherited `GIT_CONFIG_*` for these checks, and a repo whose
    config points its work tree elsewhere (`core.worktree`), or a subdirectory, reads dirty.

- **A memory surfaced to the LLM is marked by its own outcome, not as a failure** (#991).
  - `bio_enrichment` probed `getattr(mem, "success", False)`, which an `EpisodicMemory` never had (its
    success is on `.outcome`), so since the pipeline's first version (2026-04-20) every surfaced episode
    carried valence -0.3 and the `[-]` icon. Now: success +0.3 `[+]`, failure -0.3 `[-]`, unknown 0.0
    `[~]` (unknown used to read as a failure). The aggregate valence in the think tool's output moves
    with it. Nothing ranks or filters memories by this valence; the change is what the LLM reads.
  - `EpisodicMemory.success` now answers like `CompressedMemory.success` (a read-only view of its
    outcome), and `memory.types.record_success` reads either. The planner, the memory context items,
    both introspection formatters and `SituationSignature` read only `outcome.success`, so a compressed
    record's success was lost there (the planner skipped it); they use the accessor now, as do the four
    bridges, whose results are unchanged. A name-scoped scan of `src/` fails on a new attribute probe.
  - The planner admits a success as a strategy only when it has a tool to show (read for either kind):
    each admitted strategy is rendered in the decomposition prompt and credited as used, and one with no
    tool rendered nothing while still being credited. A legacy dict outcome counts only when its
    success `is True`.
  - Only the success field is unified; tool and goal still differ between the kinds (#995).

- **A memory that is not an action outcome records its success as unknown (`None`), not as a success or
  a failure** (#843; owner decisions 2026-09-29).
  - `Hippocampus.capture_from_loop` stored a percept, whose result states no success, as a SUCCESS.
    `store_observation` and `capture()` with no outcome stored one as a FAILURE.
  - As a false success, every percept with user text earned the 0.7 "successful interaction" retention
    floor and was promoted to long-term memory at a full `sleep()`, where it is never evicted. It also
    crowded real successes out of `recall(success=True)`.
  - `Outcome()` and `CompressedMemory()` default to unknown, and a value that is not a bool or `None`
    raises `TypeError`. A stored file holding one is unreadable: it is kept as a copy and the store
    starts fresh (#971's policy), and the error names the episode.
  - The memory readers treat unknown as neither:
    - Retention (`ImportanceBasedStrategy` scores it 0.65, the midpoint of success and failure).
    - Promotion.
    - Stats (a new `unknown_outcome` bucket).
    - Recall summaries and `SituationSignature` (`"unknown"`, via `memory.types.outcome_label`).
    - Prediction confidence, computed over known outcomes only.
  - Files already on disk are not migrated: an old percept keeps its stored `true`. In an LLM prompt, a
    percept memory no longer reads "succeeded".
  - A plain `SemanticMemory` concept is no longer reinforced twice per episode.
  - Two percepts in the same second no longer share one forming-pool key and overwrite each other.

- **An inherent-class NAc cluster bias no longer decays while the agent is offline** (#818).
  `NAc.apply_wall_clock_decay`, which `load()` runs over the time since `saved_at`, decayed every cluster
  bias. The Queen-curated inherent class is decay-exempt, and the per-tick decay honoured that; this
  path did not. Such a bias halved for every day offline (measured: −0.8 became −0.1 over three days) and,
  after enough days, was pruned, leaving its inherent marker pointing at nothing. It is now left exactly
  as saved. No recorded experiment could hold an inherent key, so no ledger row changes (trigger walk in
  `behavioral_graduation_candidates.md`).

- **The concept grounder updates each typed ATL relation once, in the direction it is stored** (#976).
  Both grounding paths read a concept's relations in both directions and always updated
  `(concept, other)`: a symmetric relation (RELATED_TO, ASSOCIATES, the math types) came back twice and
  moved by TWO confidence deltas per pass (+0.10, not +0.05; −0.2, not −0.1), and an incoming
  non-symmetric one (HAS_PART, ALIAS_OF, …) named an edge that does not exist and was never grounded.
  An incoming edge that now gets grounded also gets its weight set (`min(1, 2·Jaccard)`), as outgoing
  ones always did. The sync path now shares the pooled path's computation and apply step, so the two
  cannot drift again; a failed edge update no longer stops the rest there, and is reported as a
  structured `swallowed_exception` event on both paths (it was a DEBUG line on the pooled one).
  - Still bounded as before: a concept's relations are read up to 50, outgoing first, so one with many
    outgoing relations reaches few or none of its incoming ones.

- **A write-but-don't-read agent no longer restores its ATL, AngularGyrus or cross-layer graph at
  session start** (#972). The sim orchestrator's agent (`AgentConfig(load_persisted=False)`, "must NOT
  restore it") skipped the Hippocampus, NAc/EC and SCN restores, but the hub's `on_session_start`
  still loaded `atl.json` (and `angular_gyrus.json`) from its home, so last run's concepts came back
  every session; a factory agent built without `auto_load` did the same. `build_memory_hub` now
  REQUIRES a keyword-only `load_persisted` (breaking for a direct caller; forgetting it is a
  `TypeError`, not a restore), and both builders pass their own choice.
  - Consequence: `AgentFactory.create_npc_agent` re-created over an existing NPC home no longer gets
    its ATL back; like its other stores since #939/#971, the ATL starts empty and its save over the
    file is refused, logged at ERROR. Follow-up: #985.
  - Not covered: machine-wide learned state outside any agent home (escalation thresholds, semantic
    embeddings) is still shared by every agent, the orchestrator included (#984).

- **Breaking, to store saves: no memory store saves over a file it never read, and none replaces an
  unreadable file without keeping a copy** (#971; owner decisions 2026-09-28). #939 guarded Hippocampus and ATL; the other
  stores still started empty and saved over their file.
  - NAc, EC, SCN, AngularGyrus and the cross-layer graph now raise `StoreOverwriteRefused` on a save
    over an existing file they neither read nor created (`save(overwrite=True)` / `allow_overwrite()`
    to replace one on purpose). Before, `AgentFactory.create_agent(auto_load=False)` overwrote a
    readable agent home's NAc, EC and SCN at shutdown; only `create.agent`'s up-front refusal stood in
    front of it.
  - An unreadable file is kept as `<name>.corrupt-<UTC>` and the store saves fresh in its place, the
    #939 rule, now uniform. NAc (`load_safe`), EC (an empty rebuild), SCN (in the factory) and
    AngularGyrus (`load` swallowed the error at DEBUG) each used to save an empty store over it with no
    copy. SCN's special case in `build_bio_stack`, which left an unreadable `scn.json` unsaved for the
    whole session (the agent half-persisted), is retired. `load_safe` is new on EC and SCN.
  - A partial load no longer survives recovery: each store is emptied through its own contract. NAc's
    hand-kept reset list had drifted and left `cluster_fear`, `cluster_reward_source` and the
    inherent-bias keys from a corrupt file in place. A failed EC load puts back the config it had
    adopted from the file (a wrongly typed setting there crashed `load.agent(on_corrupt="fresh")`).
  - **"Unreadable" gains `IndexError`, `ArithmeticError` and `RecursionError`**, for every store
    including Hippocampus and ATL, and for `maxim.load.*` (`utils/store_ownership.py::
    UNREADABLE_STORE_ERRORS`): bad content that raised them escaped recovery and crashed construction.
    It stays an explicit list on purpose (owner decision): an `OSError` (the file is unreachable) or a
    code or environment defect (`NameError`, `ImportError`, ...) propagates with the file untouched,
    and is never read as corruption. EC and SCN used to start fresh on ANY failure and save over their
    files; a loader bug now stops `build_bio_stack`, and under `create_agent(on_corrupt="warn")` it is
    reported, the store starts empty in memory (logged at ERROR) and its file is left untouched with
    saves over it refused.
  - Under `on_corrupt="warn"`, an agent whose `nac.json` cannot be read now gets an empty NAc (its
    saves over that file refused, logged at ERROR) instead of none. If an NAc reset beside an
    unreadable EC cannot keep its copy, the EC does not save over its file either, so the pair on disk
    stays consistent.
  - **An unreadable `ec.json` starts the NAc fresh too**, its readable `nac.json` kept as a copy: NAc
    biases key on EC node ids, so beside a fresh EC they would silently dangle. An EC that cannot be
    restored for another reason (an unreachable file, or a loader defect under `on_corrupt="warn"`)
    starts the NAc empty in memory too, with neither file copied nor saved over.
  - The write-but-don't-read agent (`build_bio_stack(load_persisted=False)`, the sim NPC) declares its
    overwrite on every store, as do `orient_merge_arm --save-merged` and `live_3_learn --fresh`.
  - Every automatic save of these stores (the hub's session end, `AgentInstance.shutdown`,
    `save_aut_state`) logs a refusal at ERROR.
  - `EntorhinalCortex.save`/`load` and `SCN.save`/`load` take their configured path by default.
  - The Cerebellum is never auto-saved yet (#908); it takes the guard when it gets a path.
  - A store mixing in the guard without a way to empty itself is a `TypeError` at class definition.
  - The mixin moved to `utils/store_ownership.py` (still importable from `maxim.memory.store`): NAc
    inheriting from anything in `maxim.memory` was a circular import.
  - Not yet covered: the sim's `--resume-sim` AUT restore does not apply the NAc/EC pair rule (#981).

- **Reinforcing one typed ATL relation no longer updates another on the same concept pair** (#812).
  - Every relation type but CAUSES is stored as `EdgeType.ASSOCIATES`, with the type in metadata.
    `Semantics.update_edge` found the right edge by type but then applied the update through
    `DependencyGraph.update_edge`, which took the FIRST edge of that kind on the pair. So reinforcing
    `PROPERTY_OF` could bump `IS_A` (reproduced), and the reverse update of a symmetric relation had the
    same flaw.
  - `DependencyGraph.update_edge` takes a `metadata_match`, and `Semantics` scopes both updates to the
    relation's type.
  - Latent until now: a scan of 283 persisted ATL files (559,382 typed edges) found no pair holding two
    types. The ledger rows that read typed relations are discharged on that evidence and gain an
    "ATL typed-relation update path" re-run trigger.
- **The Hippocampus capacity cap is no longer exceeded silently** (#819, the loud half).
  - At `max_nodes` an insert evicts the lowest-scored memory that is not long-term. When every memory
    is long-term nothing may be evicted, and the insert proceeded with no warning (reproduced with a
    cap of 3: 4 stored, nothing logged).
  - It now logs a WARNING whenever an insert leaves the store over its cap: nothing was evictable, or
    the store was already over it (a `load_state` of a larger store, memories promoted at birth). The
    warning fires at the first overage and each time the overage doubles, and resets once the store is
    back under the cap. Such inserts are counted in `stats()["over_capacity_inserts_this_process"]`.
  - Which memory is evicted is unchanged, so no experiment's behaviour changes. The stats key is
    additive; its consumers read only `total_memories`.
  - The byte budget and lazy-heap eviction remain memory-strength Phase 4. The config comment that
    called the cap "not enforced" is corrected.

- **A config.json written by this build no longer stops an older build** (#856, owner decision
  2026-09-28).
  - Four sections (`console`, `tools`, `sim`, `memory`), plus fields added inside `llm` and `console`,
    shipped without bumping the config format version. So a file this build wrote still said `"1.0"`, an older build refused the unknown section
    (`ConfigurationError: unknown top-level key(s)`), and every `maxim` command failed until the file
    was hand-edited.
  - `CONFIG_FORMAT_VERSION` is now `"1.1"`. An older build treats that as a future minor and tolerates
    the sections it does not know, with a warning.
  - The config writer stamps this build's version for a config parsed from an older file, rather than
    passing that file's version through (the bump would otherwise have made `maxim config set` refuse
    on every existing file). `write_config` refuses a config parsed from a NEWER file with a
    `ConfigurationError` (it raised a raw `ValueError` before) rather than writing it without the keys
    this build does not know. `mutate_config` / `set_field` (the ordinary `maxim config set` path) still
    drop them: #974, decision owed.
  - A file with no version is read as the loader's own version, as documented.
  - **Guard:** every config field path is pinned per version in
    `tests/fixtures/config_schema_by_version.json`, so a schema change without a bump fails CI with the
    path that changed. `scripts/lint_config_schema_append_only.py` (CI) refuses an edit to an existing
    entry, so the fix for that failure cannot be "add it to the current version".
  - A `"1.0"` file an earlier build wrote with those sections still stops an older build until it is
    rewritten (any `maxim config set`).
  - The write half is #974: an older build rewriting a newer file drops the keys it does not know.

- **A memory store no longer saves over a file it never read, and `~` means the home directory**
  (#939, #950; owner decisions 2026-09-28). A user's memories could be silently lost.
  - **The clobber (#939).** `maxim.create.hippocampus` / `create.atl` with an existing
    `persistence_path`, the plain `Hippocampus(...)` / `ATL(...)` constructors, and
    `Hippocampus.from_config` with the path only on the config all started empty and replaced the
    file on the next save. Measured: 3 memories on disk, 1 after one save.
    - Hippocampus and ATL now refuse, with `StoreOverwriteRefused` (a `FileExistsError`), to save
      over an existing file they neither read nor created. `save(overwrite=True)` or
      `allow_overwrite()` replaces one deliberately.
    - The sleep auto-save logs the refusal at ERROR and keeps the sleep's results. The sim NPC
      (write-but-don't-read) declares its overwrite.
    - `from_config` now reads a path given only on the config.
    - An unreadable Hippocampus/ATL file that the store starts fresh from is first copied to
      `<name>.corrupt-<UTC timestamp>` (logged). The store then persists normally. This covers
      `load_with_recovery`, `ATL.load_safe` (the hub's session-start restore), and
      `load.agent(on_corrupt="fresh")`. It used to be silently replaced. If the copy cannot be made,
      the original stays and saves over it are refused.
  - **`maxim.create.agent(name)` now refuses (`FileExistsError`) when the agent's home already holds
    persisted state.** Building a fresh agent there overwrote its NAc, EC and SCN while its memories
    survived. Continue it with `maxim.load.agent(name)`. The other stores' save guard followed in #971.
  - **`~` (#950).** `maxim.load.hippocampus("~/...")` returned an EMPTY store (the check expanded `~`,
    the load did not), `load.nac("~/...")` raised, and `persistence_path="~/..."` saved into a literal
    `./~/` under the working directory. Every Hippocampus, ATL and NAc save/load, the `load.*` calls,
    `AgentConfig.persistence_dir`, `load.agent(base_dir=)` and `AgentFactory(base_data_dir=)` now
    expand it (`utils/paths.py::store_file_path`).
  - `maxim.load.hippocampus` / `load.nac` / `load.atl` raise `MemoryCorruptionError` for an unreadable
    file, as `load.agent` does, instead of a raw `JSONDecodeError`.
  - `Hippocampus.load` and `ATL.load` of a missing file raise `FileNotFoundError`, as `NAc.load` does;
    they used to leave the store empty (Hippocampus with a warning, ATL silently). `missing_ok=True`
    is the explicit load-if-present.
- **Statements that disagreed with the records** (found by the v1.3.1 re-score, #940). The README (the
  PyPI description) still called Exp 10 "re-run pending" and said its causal links "accumulate"; it now
  reads MAINTAINED (narrow), with accumulation not re-shown. `docs/user/upgrading.md` advised backing up
  `~/.maxim/sessions/`, which no simulation writes; it now names `sim_reports/`. The Exp 10 write-up
  now points at both re-runs.

## [1.3.1] - 2026-09-27 — "Hardening"

The hardening release: fixes, and the guard that holds each one, with **no new behavioural claim**. What
it hardens:
- **Security.** The sandbox runs exactly the script that was approved, contained, and Python scripts
  run at all (#800–#802); approval fails closed. A mode's limits are enforced when a tool runs, not only
  in the prompt (#826). A model-chosen fetch connects only to the public address it checked (#824). The
  agent cannot put itself, or be talked by a phrase, into singularity, the code-executing mode (#821,
  #828; passive → active is unchanged, #924). Tool output reaches the model fenced as untrusted data
  (#823).
- **Sharing.** The public bundle format 1 is frozen as a compatibility promise. Oasis releases are
  format v2 (signed entry index, signer, per-key sequence, license), and a receiver remembers what it
  admitted, refusing equivocation and downgrade. Merging no longer destroys a receiver's own causal
  links (#913), and aligned donor situations fold together (#914).
- **The public API** does what its docs say: export counts, `create.agent`'s example,
  `diagnose()` == `maxim doctor`, `campaign(prompt_handler=)`, and a preamble read from the
  Constitution.
- **Release integrity.** A release waits for green nightlies, the test process cannot reach the
  network, and the prereg lint governs 1.3's own experiments.
- **Memory-strength recording.** The phases land opt-in: under the default strategy they record and
  never change retention.

**The ledger's 1.3.1 trigger walk:**
- **Exp 10 re-run: MAINTAINED (narrow).** The store reloads exactly and 3 memories surface on every
  observed resume turn, but only one turn per resumed phase (1–3 across all five sessions), because
  every run stopped early on D13 (#935).
- **Every other fired row except Exp 37** carries a dated discharge note (walk window
  `v1.3.0..042b7d90`; #933, which landed after it, fires no trigger by its wording).
- **Exp 37:** its prompt trigger fired and was not re-fired (PARTIAL, no claim).

**Not claimed:** Exp 62's cross-pool transfer (EARNED on the ledger 2026-09-20) is not a 1.3.1 claim
until its different-reader pass is recorded. Announcement: `docs/announcements/release_1_3_1.md`.

### Correction to 1.3.0

- **Exp 61's bundles were unsigned.** The 1.3.0 headline says the fear transferred "through the
  shipped signed-bundle path". The harness exports through the real CLI without `--sign` (schema 2), so
  the claim rests on the shipped export and ingest path, not on signing. The ledger row, the prereg and
  the experiments index now say so. The 1.3.0 section's Exp 61 wording is left as published.
- **The `maxim substrate invalidate` upgrade step** was given without its required arguments. The
  correct invocation is in the 1.3.0 section (corrected in place, marked), in `release_1_3_0.md`, and
  on the v1.3.0 GitHub Release.
- **Exp 37/38's `NAc-bias-off` arm is void** (#889). It left the NAc reward bias on and in effect
  switched off Wire-A's annotation. The Exp 37 ledger row and the Exp 38 write-up are corrected; no
  EARNED claim rested on it.

### Added

- **The prereg-precedes-data lint governs 1.3's own experiments** (roadmap 1.3.1). It read only
  `protocols/*preregistration*.md`, so Exp 58–62, R2 and R3 — whose preregs live flat as
  `docs/experiments/*_prereg.md` — were never checked; their ordering was verified by hand. It now reads
  both layouts (52 governed entries, all passing), skips `.py` check scripts under `data/` as
  instruments rather than records, and takes a reasoned, stale-checked `NOT_GOVERNED` list for token
  collisions (the un-preregistered R2 drive-premise check shares the rung token `r2` with the later
  learned-bias preregs). R3's two amendment headers now state the date and POST-DATA class their section
  heading already gave, so the lint can judge them.

- **Public format 1 is frozen** (public_oasis Phase 0 item 2). A downloaded release is a compatibility
  promise: every 1.x release reads both bundle shapes (signed release, schema 3 / scheme v2; unsigned,
  schema 2) as published, and a format change is a recorded decision, never a side effect.
  `docs/plans/public_format_freeze.md` says what is frozen (both shapes, the signed payload, the
  entry index, the slice allowlists, the receiver's §5 limits), the change rule, the horizon, and what
  the format does NOT promise (the properties declared for the privacy read); `tests/unit/test_public_format_freeze.py` holds deterministic fixtures to it
  in both directions — they still verify and ingest, and today's producer still composes them byte for
  byte.

- **Pre-freeze hardening of the bundle format** (public_oasis Phase 0 item 2, before the public format
  freeze). The export scrub is now an ALLOWLIST at every level (top-level NAc fields, link fields, EC
  node fields, encoder provenance), so `saved_at`, unknown fields and a future producer's additions
  never ship. A link's id is re-derived from its scrubbed signatures (NAc's id hashed the private goal,
  tool params and agent id). A signed release carries no local agent id anywhere — its links'
  `event_context.agent_id` is `_agent`, re-keyed to your agent at ingest, and a release whose links name
  another agent is refused (links count as agent-scoped data: a release ships only the exporter's own
  links, links-only releases included). A non-identifier event-signature segment ships as `redacted`
  (a hallucinated tool name is model output; `name=<number>` motor parameters are kept) — this content scrub is unconditional, so a
  `--no-identity-filter` backup no longer keeps a free-text signature verbatim. `context_factors` never
  ships; free-text `event_type` / `outcome_type` /
  link `domain` ship as `redacted` / `None`. Every manifest reader parses strictly (duplicate keys, NaN
  and overflowing floats refused) and requires `schema_version` to be a JSON integer; ingest refuses
  numeric strings and bools in number fields and validates `cluster_reward_source` (a malformed key was
  a crash; an unknown source is dropped with a note). `contributor_id` / `signer_identity` must match
  `[A-Za-z0-9_.@:-]{1,128}` — enforced by `BundleSigner`, compose, release verification and the Oasis
  `/contribute` door (which also bounds `domain` / `body_ref`). The Oasis listing reports each bundle's
  STORED schema version (1, 2 or 3 — no longer always 3), a contribution records its claimed signature
  algorithm, and `POST /v1/substrate/contribute/?…` now routes to the store.

- **Oasis release format v2: signed releases carry a signed entry index, their signer, their sequence
  and their license** (bundle schema 3; public_oasis Phase 0 item 7,
  `docs/plans/oasis_entry_index_v2.md`). `maxim substrate export --sign` now requires
  `--release-sequence N` and `--license SPDX-ID` and writes a detached `signature.json` over every
  member's raw bytes, so `signer_identity` is finally inside the signature. Each situation cluster is
  an indexed entry with a JCS digest, and `maxim substrate inspect --entries` prints them for any
  bundle. A release ships one agent's NAc rows (`--agent-id` when the state holds several) under the
  agent token `_agent`, so a receiver must re-key: `maxim hive pull --receiver-agent-id` (ingest
  refuses a release without one). Ingest now drops non-situation NAc rows (percept valences, outcome
  stats, node-keyed reward bias) filed under another agent — they were never readable there
  (`IngestReport.foreign_rows_dropped`). Only signed releases are schema 3; unsigned bundles stay
  schema 2, readable by 1.3.x. Signature verification now runs before any trust duty, reads every
  member bounded (a lying ZIP header is a refusal, not a crash) and takes `accept_v1` explicitly.
  Legacy v1-signed bundles still verify, until 2.0. The `[sign]` extra gains `rfc8785`.
- **A receiver remembers the releases it admitted** (item 7, receiver state). A verified ingest
  journals the signer's public key, identity, scheme, release sequence, signed-payload digest and
  license; a `--require-signed` ingest then refuses a second payload claiming an admitted `(key, sequence)`
  (equivocation — not waivable by `--force-digest`) and a v1 bundle from a key whose v2 release was
  admitted (downgrade — every later v1 from that key in that session, older lineages included), and
  every ingest also dedups on a payload identity computed over exactly what ingest reads (the manifest
  and declared slices; equal to the verified digest when the bundle verifies), so a re-zipped,
  signature-stripped or README-padded copy of an admitted bundle is not merged twice — signed or
  unsigned. An ingest without `--require-signed` gets only that dedup. A manifest nested a few
  hundred deep is now a refusal instead of a `RecursionError` in the envelope migration.
  `hive add` now writes `accept_v1: false` for a NEW Oasis (existing entries keep accepting legacy v1
  signatures); `maxim hive trust --accept-v1 / --refuse-v1` toggles it and `hive pull` passes it to
  ingest as the new `substrate ingest --refuse-v1` (which requires `--require-signed`), naming the
  fix when it skips a v1 release. `hive pull` ingests releases in ascending sequence.
- **Releases get their sequence from a per-key counter, and the Oasis verifies them at publish** (item
  7, producer + store; item 7 is now built). `maxim substrate export --sign` no longer needs
  `--release-sequence`: it takes the next number from the signing key's counter
  (`~/.maxim/util/hive_release_sequence.json`, keyed by public key, committed under a lock inside the
  compose, before the signed release reaches its output path; an explicit N may only move it forward).
  `--key-file` (on `export`, `keygen`, and the orient merge script) keeps the Queen key apart from the
  host's development key. `maxim oasis publish` now requires `--queen-key` and refuses anything that is
  not a verified v2 release, or that equivocates against a held one (checked by key bytes, under a lock); releases are
  id'd by their signed-payload digest, and `oasis serve` / `publish` migrate an existing store's ids
  once (`oasis status` only reports pending ones) — so a `hive pull --release <old id>` pin needs the
  new id. A key minted on the host starts at sequence 1 however it is first used; a copied or restored
  key names its first `--release-sequence` on the host it is copied to. The counter is per host: sign
  each key's releases from one host. `export --release` also warns about inputs that carried no
  license, and its permissive list is attribution-free (CDLA-Permissive, CC0).

- **Situation recall wired, with no behavioural or retention effect yet (memory-strength Phase
  2S-d).** Nothing consumes the recalled memories until 2S-e, and nothing is activated or
  strengthened, so retention is unchanged under every strategy. In the substrate-primary survival
  path, when the agent's situation clusters change, the memories linked to them are recalled and
  ranked by shared place (sound only where no place matches), then how salient each was (so a
  painful memory, or the moments just before one, is recalled before uneventful ones); a memory must share a world or audio cluster to be
  recalled at all, and the body's internal state never ranks. What the cue did is reported in the MemoryHub session-end results
  (`situation_cue_*`).
  `propose_via_substrate` now takes a REQUIRED keyword-only `situation_cue=` (`MemoryHub.situation_cue`
  or `NO_SITUATION_CUE`), so a caller cannot silently skip the cue. Scope: the harnesses' propose-only
  phases capture no memories, so the cue finds nothing there today; llm-primary and hardware passes do
  not cue (deferred with triggers in `docs/plans/deferred/situation_cue_fallback.md`).

- **A strong moment protects the memories just before it in the same situation (memory-strength
  Phase 2d-2).** When a memory is encoded strongly (pain, relief, a large surprise), the memories
  encoded in the seconds before it that share its world or audio situation become harder to forget
  (the approach from a different situation is not covered): at each consolidation they get a
  `retro_tag` that the strength model's protection floor reads beside the memory's own tag. It is
  opt-in: only `memory.strategy=strength` reads it, and retention under the default strategy is
  unchanged. With today's uncalibrated constants it protects roughly the 5 s before the event. New
  config keys `memory.retro_tau_us` / `memory.retro_cutoff_us` (env `MAXIM_MEMORY_RETRO_TAU_US` /
  `MAXIM_MEMORY_RETRO_CUTOFF_US`), in experience microseconds. Memories without a situation (e.g. the
  LLM sims without the substrate path) are never tagged. No current experiment run reads it (they
  pin the default strategy). Limits and their triggers: `docs/plans/deferred/retro_tagging_extensions.md`.

- **Every memory records when it happened (memory-strength Phase 2d-1).** Traces now carry
  `encoded_at_us` — the experience time of the moment, fixed for life — and `capture_seq`, which
  orders captures that land in the same loop pass. The async loop path stamps both when the capture
  is queued, so a lagging capture worker no longer shifts a memory's moment; every other door stamps
  them at capture. The retrievability anchor starts from the same moment. Both persist and survive
  compression; older files load them as not recorded. Recording only: the look-back that reads them
  (retroactive tagging, 2d-2) follows.

- **A survival memory records how much it hurt and how new the situation was (memory-strength
  Phase 2S-c, [#848](https://github.com/dennys246/Maxim/issues/848)).** Each loop capture now
  measures its pain — physical harm only: the harm the action itself caused, or else the peak harm
  the body felt while it ran, read by the tool-pain bridge and stamped on the tool's output by the
  executor — and the novelty of the situation it was chosen in, from how closely the body's state
  matched a known substrate cluster. What counts as pain is now decided once, on the pain signal
  itself (`PainSignal.kind`): air hunger and other drive breaches, anticipated pain, a tool
  failing and energy exhaustion are not pain (air hunger still weighs through drive pressure). The
  PainBus encoding and the new capture read it; other consumers still apply their own rules, and
  the cluster-fear allowlist stays the authority on what is feared (migration is the deferred
  nociception-layer plan). Before this, pain and novelty were unmeasured on survival captures, so a
  harmful moment and a harmless one, or a new situation and a familiar one, recorded the same. Salience
  stays unmeasured there on purpose: the strength tag already scores pain and drive pressure
  separately. The llm-primary situation encode moved out of `run_agentic_loop` into
  `_attach_live_situation` (the function shrank by 13 lines). Recording only: nothing selects
  actions from these values.

- **A survival memory records the situation it happened in (memory-strength Phase 2S-b,
  [#848](https://github.com/dennys246/Maxim/issues/848)).** Each loop capture now stores the loop's
  substrate clusters for the action (`EpisodicMemory.situation`, `{modality: EC cluster id}`), and
  because those cluster ids are also ATL concept ids, the concept extractor links the situation's
  concepts to the memory. Before this, a survival memory was reachable only through the goal and
  tool names it happened to mention — survival percepts carry no text — so nothing could find "what
  happened last time I was in this water". The capture entry points take the situation as a
  required argument, so no loop path can silently leave it out, and a malformed one fails as a
  capture-contract error rather than silently dropping the memory. Recording and linking change no
  action selection; the retrieval that uses them is the next phase. One stated side effect: the new
  links raise those sensor concepts' ATL retention centrality. The two duplicated capture blocks in
  the agent loop became one helper (`_loop_capture_action`), shrinking `run_agentic_loop` by 24
  lines.

- **Storage strength is finally READ: `maxim config set memory.strategy strength` (memory-strength
  Phase 2c-3).** `StrengthStrategy` scores a trace by its retrievability, `R = exp(-dt/S)`, where
  `dt` is measured on the **experience clock** and never on the wall clock — a robot switched off
  for a month does not wake with its memory wiped, while an agent that lived through a month
  forgets. `S` is the storage strength stamped at capture in 2c-2, carried in the clock's own
  microseconds, so no unit conversion exists anywhere on this path to get wrong.
  **Retrieval strengthens, and spacing is the right way round:** each *credited* activation raises
  `S` by `1 + a · w_src · (1 − R) · (S/s_base)^−w` and resets `R` to 1, hooked to `activate`
  **events** through the new `MemoryStrategy.on_activation` — never to Phase 1's massed
  `activation_count`, which can say "used a lot" but never "used after a gap". An activation within
  2 s of experience of the last credited one is still counted and credits nothing, so a trace
  re-rendered every deliberation cycle earns exactly what its gaps allow: measured with
  `s_base = 10 s`, 100 renders 0.1 s apart buy precisely what 5 gap-spaced ones do (both reach
  `S = 18.09 s`), while spreading those same 5 out reaches `S = 51.92 s` — **2.87×**.
  Effortful recall is worth more than re-exposure (`tool` 1.0, `replan`/`planner` 0.8,
  `enrichment`/`prediction` 0.5). **Protection is a floor, never immortality:** a strongly tagged
  trace keeps a minimum retrievability, and that floor itself fades on the same clock ten times
  more slowly than `R` — so one-shot fear outlives its neighbours by a wide margin and still,
  eventually, becomes forgettable, unlike `access_count >= 10`'s floor, which never lifted.
  A trace held up by its tag keeps its detail; one simply fading is compressed to gist.
  **Read the default before flipping the switch:** `s_base` defaults to 10 **seconds** of
  experience, so an untagged trace is *removed* after roughly 12 s of run experience at the next
  `sleep()` — and under this model the encoding tag is the only protection there is, because the
  schema-link, ATL-citation and user-interaction floors `access_based` provides arrive with Phase
  3's forgetting rule. It is a placeholder whose provenance is the plan's worked example in ticks,
  which is why the model is opt-in and why Phase 5 has to earn it before any default flips.
  `memory.s_base` and `memory.k` ship **with** this reader, never before it — an unset knob is
  omitted rather than written into the schema, so the equation's own default stays the single
  source of truth — and every Hippocampus builder takes them through one bundle
  (`resolve_hippocampus_memory_kwargs`), so a builder cannot thread the strategy and silently drop
  the tuning. **Nothing changes unless the strategy is selected:** on `access_based`,
  `importance_based` and `composite` the hook is a no-op, retention scores identically with or
  without the stamp, and no default model asks anything of the clock.

- **A stalled experience clock is now loud (`ExperienceClockStalled`).** Both `MemoryHub` session-end
  paths raise it when a retention model that runs on experience time saw captures or activations
  while the clock never moved — a failure that is otherwise silent and indistinguishable from a
  run whose memories all deserved to be kept, since `dt = 0` leaves every trace at `R = 1` forever.
  Gated on a **capability the strategy declares** (`requires_experience_clock`), not on a
  comparison against the name `"strength"`: a third-party model running on experience time gets the
  same assert, where a name check would have been a second source of truth it could never satisfy.
  It **logs at ERROR before raising** and both sim session-end paths name the type ahead of their
  broad handler, re-emitting their telemetry from the exception: every caller catches broad
  `Exception`, so a raise alone would have been the silent failure wearing a type. "Did the clock
  advance" is asked of what DROVE it, never of what it reads — a `--resume-sim` restores a clock
  reading hours, and comparing the reading made the guard inert on exactly the resumed harnesses it
  exists for. It fires last, after every save, so the diagnostic never costs the session its
  memories. An idle session, or one on a default model, stays silent.

  The frozen-apparatus fingerprints of the survival campaigns now record which retention model ran
  (`memory_strategy`, a new key defaulting to `access_based` for old rows, read off the built
  store), so a stray `maxim config set` cannot silently reconfigure a campaign — `~/.maxim/` is
  shared across worktrees.

- **Every new memory now records how strongly it encoded (memory-strength Phase 2c-2).** Two fields
  land on each episode at capture: `encoding_tag`, a noisy-OR (`1 - prod(1 - x)`) over each
  importance signal's deviation from **its own baseline**, and `storage_strength`
  (`S0 = s_base * (1 + k * tag)`, in the experience clock's own microseconds). Deviation, not raw
  value: the 0.5
  salience every capture carries by default would otherwise put a floor of 0.5 under every tag.
  Noisy-OR, not max or sum: coincident signals add — which is what separate neuromodulator channels
  do — while a crowd of weak ones cannot manufacture importance. Novelty is weighted by
  `n / (n + 50)` over the size of the set it was judged against, so an empty store, which calls
  everything novel, does not encode its first traces at maximum strength — and that size is recorded
  beside the tag, so a trace can say which reference set it used once the novelty producer supplies
  its own. Drive pressure is **relevance-gated and fails closed**, counting only for drives the
  action actually touched, so a starving stretch tags what touched hunger rather than everything
  that happened while hungry. The two per-drive channels each contribute **one** deviation — relief
  as a pressure-weighted mean, pressure as its max — so the tag does not scale with how many drives
  a body has and tags stay comparable across bodies.
  **Read by the 2c-3 strength strategy and by nothing else** — on the three default retention
  models the stamp changes nothing, which is now pinned behaviourally rather than by the grep this
  phase shipped with. The stamp is taken once, at capture, and carried through compression — never recomputed, because
  novelty's weight depends on the store as it was, so re-tuning changes what encodes next rather
  than rewriting what already happened. Files written before this phase load as `None`
  ("never stamped"), which the strategy will read as "encode it now", not as a worthless trace.

- **`maxim config set memory.strategy <name>` — the retention model is now selectable, and a typo
  can never quietly keep the old one (memory-strength Phase 2c-1).** A new `memory` config section
  (`MemoryConfigSection`, `MAXIM_MEMORY_STRATEGY`) picks between `access_based` (today's, and the
  default until the plan's Phase 5 earns a flip), `importance_based` and `composite`. (`strength`,
  the Bjork model this phase builds, became a valid name in 2c-3 together with the strategy
  itself — accepting it earlier would take the setting and then crash at the first consolidation.)
  An unknown name **raises** at every door — the config section, `config_writer`, `config.json`,
  the env resolver and the store itself — closing the silent fallback where `memory.strategy=strenght`
  scored exactly like `access_based`. Only a *missing* value falls back, which is the dataclass
  default. `runtime/config_loader.py::resolve_memory_strategy` is the ONE resolver and every store
  is built from it — `bio_stack`, `agent_factory`, `create`, `load`, `session`, `api` and the
  foundry — so a run cannot end up with the ATL on a different model from the Hippocampus because
  one path was missed; the ATL previously hard-coded access-based scoring and now honours the
  configured model — and `ImportanceBasedStrategy` gained a semantic branch, since every concept
  previously scored by age alone through its constant fallback. **No behaviour change on the
  default path.** One caveat, not introduced here but newly reachable: a `config.json` written by
  this build carries a `memory` section while `_format_version` stays `"1.0"`, so **downgrading**
  to a build that predates the section makes it refuse the file until the section is removed by
  hand (the same is true of `console`, `tools` and `sim`) — tracked as its own issue.

- **Memory: per-drive pressure and relief on the encoding record (memory-strength Phase 2b-ii).**
  `EncodingSignals` gains two required fields, `drive_pressure` and `drive_relief`, each a sorted tuple of
  `(drive, value in [0, 1])` or `None` (no body). Pressure is what the body was pushing for **before**
  the action — read afterwards, an `eat` would show its own hunger already relieved — and relief is how
  much of what each drive *could* give the action actually gave. Per drive rather than one scalar,
  because Phase 2c gates drive importance by relevance: a starving stretch must tag the traces whose
  actions touched hunger, not everything that happened while hungry.
  - `embodiment/sem.py` gains `drive_span`, `relief_fraction_from_progress` and `drive_pressure`: one drive's
    largest possible movement as the denominator (owner decision — so `1.0` always means "the most
    this drive can give"): the declared range for a homeostatic drive, its deprivation-to-satisfaction
    BAND for an entropic one (a body's range is widened for the encoder's neutral, which put `1.0` out
    of reach and put relief on a different scale from pressure — caught in review), relief as its positive fraction, and pressure covering **every** drive kind
    and both directions, `0.0` inside the comfort band being a measurement rather than an absence.
    The existing `drive_comfort_progress`, `_drive_potential_diff` and `corrective_need_intensity` are
    untouched: they are credit and perception signals with their own experiment re-run triggers.
  - Both relief producers emit a new **record-only** side effect, `drive_progress_by_drive` (raw signed
    per drive, emitted even when the collateral-harm gate withholds the credit scalar; a test pins
    `sum(dict) == scalar`). It is read at the executor, not by `read_learning_side_effects` — that
    parser is the credit path.
  - The executor stamps `ToolOutput.drive_pressure_before` and `ToolOutput.drive_relief` on each
    invocation, as it already does for surprise, and is their only writer.
  - **No behaviour change:** no credit path, encoder input or body range moves; nothing reads the
    record until Phase 2c.

- **Memory: every trace records what it was encoded with (memory-strength Phase 2b-i).** A new
  frozen `memory/encoding.py::EncodingSignals` holds the importance signals present at a capture —
  salience, novelty, surprise, nociceptive pain — plus a required `site` from a closed set (`loop`,
  `memory_agent`, `pain_bus`, `reflexion`, `engram`, `observation`, `api`), so one event's several
  traces can be told apart. Each signal is **required** and either a measurement in `[0, 1]` or
  `None`; a constant a path stamps on every capture is recorded as `None`, and
  `EncodingSignals.unmeasured(site)` is the explicit all-`None` declaration. `Hippocampus.capture`,
  `capture_from_loop`, `capture_from_loop_async` (checked on the caller's thread, before queueing) and
  `store` all require `encoding=`; a break raises the dedicated `EncodingContractError`, the one error
  the capture paths no longer swallow. The record rides on `EpisodicMemory.encoding`, persists in
  `hippocampus.json`, survives compression, and a pre-2b or malformed record loads as "not recorded"
  (a malformed one with a warning — it never fails the store's load). **What each site records:** the
  loop capture its outcome's surprise (`ToolOutput.rpe`); the pain subscriber the intensity of
  **nociceptive** pain only (`NOCICEPTIVE_PAIN_TYPES`, an innate prior: body damage, not tool-failure
  frustration, not a drive breach such as air hunger (`extra["drive_pain"]`; health loss is still
  damage), and anticipated pain only as `extra["anticipated_pain"]`); a reflection the surprise of
  the failure it reflects on; `MemoryAgent` salience/novelty only for real camera detections;
  `store_observation` nothing. `Cerebellum.form_engram` (no production caller) is marked Dormant.
  **No retention change:** nothing reads the record until Phase 2c; perception and every default path
  are untouched.

- **Memory: the experience clock (memory-strength Phase 2a).** Each agent's Hippocampus now owns
  an `ExperienceClock` (`memory/experience_clock.py`, integer microseconds, reads no clock itself),
  advanced by its **world's** time once per live loop pass (after the pause check, before the idle
  gate) by `runtime/experience_time.py::ExperienceClockDriver`. In a **real-time world** (survival
  via the loop, robot, CLI) that is elapsed monotonic time minus the autonomy controller's paused
  time (`AutonomyController.paused_seconds_total`, new): idle passes and long blocking passes
  count, and system sleep never does. In a **turn-based world** (text sims, `ConversationalSource`)
  it is a fixed 5 s per world turn (a new message, or the bridge's `mark_turn()` in substrate-primary
  mode), never per delivered percept or per injected pain, so LLM latency is never experience. A
  percept source declares turn-based with the new optional `experience_turns()` /
  `experience_us_per_turn` members; a step-based `ScenarioSource` does not yet (a known gap with a
  trigger in the plan). The
  clock persists in `hippocampus.json` (`"experience_clock": {"us": N, "unit": "world_experience_us"}`)
  and is restored in place on load and on `--resume-sim`. A snapshot written before it loads at 0
  with one warning; a malformed record warns and restarts at 0 instead of failing the load, which
  would have cost every stored memory. **No behaviour change:** nothing reads the clock until the
  Phase 2c strength strategy. Two strict red gates hold the owed work: the stalled-clock assert
  (Phase 2c) and the four scripted survival harnesses that bypass the loop (Phase 2S).

- **Memory: honest activation (memory-strength plan Phase 1).** Every memory record now counts
  USES (`activation_count`, `activation_sources`), separately from the access tracking that drives
  retention today. LLM paths count at the consumer's render cap; pattern completion counts at
  completion. **Live today:** the bio-enrichment thought response (3 episodes, 5 concepts), the
  `memory_recall`/`concept_query` tools and pattern-completion predictions. **Wired but not live:**
  the adaptive planner's decomposition prompt (robot runtime only) and the replan prompt (dead
  until #845). Bookkeeping reads never count. One path, `MemoryLayer.activate(ids, source=...)`,
  serves the Hippocampus, the ATL and the Angular Gyrus; consumers call it through
  `activate_after_use`, so counting can never cost them content; the source vocabulary is closed
  and checked in the record type. The fields persist on every record type and survive compression;
  files written before this load as never-activated. The count is a massed tally, not a strength
  signal. **No behaviour change:** nothing reads it until Phase 2's strength strategy (a strict red
  gate on `memory/strategies.py`), and `access_count`/`touch()` are untouched. The plan's Phase 1
  text is amended to what was built. Consumers that never deliver today are filed as #845.

- **Minecraft bridge: opt-in `--system_messages` channel.** Forwards the game's own system messages
  (death messages that name a cause, advancements, server lines) as a new `system` event kind. The
  paired-data audit (`docs/experiments/paired_data_audit_2026-09-20.md`) found the bridge dropped
  them. Default OFF, so survival-rung percepts are unchanged; the `minecraft.py` protocol docstring
  lists the new kind. It feeds the language-line capture; it is not a survival-rung input.

- **The EC now carries the match MARGIN.** `PatternResult.best_similarity` reports the best
  *comparable* similarity a pattern decision saw — whatever the threshold did with it — on both the
  completion and the separation branch. Previously a separation reported `similarity=0.0` and the
  scan returned `-1.0` for anything under threshold, so a percept that separated by a hair and one
  that separated by a mile were indistinguishable downstream, in persistence, and in every
  experiment record: the decision was kept and its evidence discarded. Surfaced per
  `(agent, modality)` by `SensorEncoder.last_encode_margin()`, which returns `None` when the
  `min_delta` gate bypassed the scan (no measurement was taken) and `-1.0` when nothing comparable
  existed to score against — neither of which is "scored 0.0". The margin respects the geometry
  mask, because a near miss in an incomparable encoding space is not a near miss.
  **Read-only instrumentation:** no consumer decides on it, no threshold moves, no geometry tag
  changes and no persisted node re-keys. A *graded* read at the cluster boundary remains a
  mechanism that needs its own experiment. (#786)

- **Docs-only: moved-plan references updated inside `src/`.** The 2026-09-19 plans audit archived or
  deferred 33 plan documents; 50 files under `src/`, `tests/`, `scripts/` and `.github/` carried their old
  paths in comments and docstrings (60 lines, path strings only). No behavioural change, no API change —
  recorded here because the versioning policy asks a `src/`-touching change to declare itself.

### Changed

- **Public API behaviour changes that ride on the 1.3.1 correctness fixes** (a caller may notice):
  - `Hippocampus.capture()` raises `TypeError` for an argument of the wrong type (it used to raise an
    `AttributeError` from inside record construction).
  - `AgentInstance.export_memories()` / `AgentPool.export_all_memories()` raise when the store cannot
    be read, instead of reporting 0; the export now carries `memory_summaries` (the 20 newest; the key
    was never reached before, since the count raised first).
  - `maxim.diagnose()` resolves the role the way the CLI does, so on a machine configured as a peer
    (`peer.yml`, `mesh.yml` or a `config.json` role) it now runs the Peer Connectivity section -- real
    network probes, up to ~12 s against an unreachable leader. The `MAXIM_ROLE` row reads `ok`
    ("resolved as ...") instead of warning when nothing exported it, and the Resolved Config `role` row
    names where the role came from (it read the CLI's own startup export as `source=env`).
  - `AgentInstance.export_memories()` no longer swallows an error from `nac.stats()` either.
  - `diagnose(peer=...)` runs the doctor's peer checks: the separate
    "Peer reachable" check is gone, and a configured peer key is sent only to the URL it was configured
    for (scheme/host case and a trailing `/v1` ignored) -- `maxim doctor --as peer <url>` included: a URL
    that is not your configured leader's now fails the auth check instead of receiving its key.
  - `maxim.campaign(interactive=True, prompt_handler=...)` raises `ValueError`: with a handler the run
    is not interactive.
  - The preamble header reads `=== AGENT BEHAVIOR RULES ===` (the `(from AGENTS.md)` suffix is gone —
    the text now comes from `CONSTITUTION.md`), and its hard constraints are the Constitution's §1 list
    word for word: every agent's prompt now carries "Never operate actuators at speeds that could cause
    injury", which it had omitted.
  - `start_simulation_mode(prompt_handler=...)` is new; it raises `ValueError` with `persistent_agent`.

- **The test suite cannot reach the network.** Hermeticity was HOME/HF isolation and env scrubs with
  nothing stopping a real connection: a measured fast-suite run made 52 outbound attempts from 29 tests
  (real DNS queries for `api.anthropic.com`, `*.example.com`, a TCP probe to a LAN address). A guard in
  `tests/conftest.py` now makes outbound TCP and non-loopback DNS raise; loopback test servers are
  unaffected, and `@pytest.mark.allow_network` is the reviewed exception. It guards the test process
  itself (a subprocess a test spawns is not covered). Three URL-classification tests that had silently
  moved to their resolution-failure branch now stub resolution and test what their names say.

- **A release now waits for green nightlies, and the model-cache nightly can go green again.** The
  model-cache lane skipped console test modules at collection (its environment lacked the `console`
  extra) and excused them in an allow-list that grew with every new console test file — it was red 16
  nights running. The lane now installs what it collects and fails any collection-time skip.
  `scripts/check_nightlies.py` reads the latest scheduled run and refuses unless every nightly job
  succeeded; the `release-build` job runs it on the release PR, and the publication guide makes it a
  step before publishing.

- **`PerceptTraceBuffer` is Dormant (R4's look-back design review,
  [docs/plans/lookback_primitive.md](docs/plans/lookback_primitive.md)).** It was never constructed in
  production: NAc grew its own eligibility trace instead of reading it, and the review decided that no
  new look-back store is needed — R4's credit stays on NAc's trace and memory-strength tagging looks
  back over the Hippocampus record. The module docstring says so, the CI check that forbids a production
  construction now enforces the dormancy, and comments in `nac.py`, `reactions/types.py` and
  `agents/working_memory.py` that described a wiring that never existed are corrected. Comments and
  docstrings only; no behaviour changes. Two live defects the review found are filed:
  [#888](https://github.com/dennys246/Maxim/issues/888) and
  [#889](https://github.com/dennys246/Maxim/issues/889).

### Fixed

- **`--session <id>` finds a simulation or an agent, through one shared lookup.** `maxim substrate`
  (`export`, `invalidate`, `ingest`) and `maxim hive pull` looked a bare ID up in `~/.maxim/sessions/`,
  which nothing writes by ID — so neither a simulation's session ID (`~/.maxim/sim_reports/<id>/`) nor a
  `maxim.create.agent()` name (`~/.maxim/agents/<name>/`) ever resolved, although `hive pull`'s help
  promised the latter. They and `maxim roy diff` now use `utils/paths.py::resolve_run_dir`: a bare ID is
  looked up in `sim_reports/` and the working directory — and, for `ingest` and `hive pull` (which read
  an agent home's layout), in `agents/` — under `$MAXIM_DATA_HOME`, which the substrate CLI used to
  ignore; one found in more than one place is refused as ambiguous, one found in none names
  every place searched, an empty argument is refused (it used to mean the working directory), and anything
  that looks like a path is only a path. `maxim roy diff` no longer swallows a lookup error.

- **Public API correctness** (roadmap 1.3.1).
  - `AgentInstance.export_memories()` (and `AgentPool.export_all_memories()`) reported **0 memories**
    whatever the agent held: it read a Hippocampus attribute that does not exist, and an
    `except Exception` turned the error into 0. It now counts what the store holds, and a failure
    raises instead of reading as zero.
  - `Hippocampus.capture()` refuses a wrong argument type up front with a `TypeError` that names the
    fix (`capture(perception="text")` failed deep inside with an unrelated `AttributeError`); the
    `maxim.create.agent` docstring example is now run by a test.
  - `maxim.diagnose()` runs the same checks as `maxim doctor --json`. It skipped the remote-leader probe
    in a Python session — the doctor read only the role the CLI exports at startup — and reported
    all-passed where the CLI exited 1. `diagnose(peer=...)` now runs the doctor's peer checks, not a
    separate probe.
  - `maxim.campaign(prompt_handler=...)` works: the handler reaches the agent's `request_interaction`
    tool (it was refused because nothing threaded it). `npc_model=` still raises until party-mode NPC
    agents exist.
  - **pip installs get the foundational preamble** (the Constitution's core principles and the agent
    rules). It was gated on a `CONSTITUTION.md` found above the source tree — present in a checkout,
    absent in every wheel — so installed agents ran without it. The constitution now ships as package
    data, and the release build refuses a wheel without it.

- **A mode's limits are enforced when a tool runs, not only in the prompt** (#826). A tool the current
  mode excludes still ran when the model named it — in passive mode, a forbidden `maxim_command` reached
  its tool at the AUTONOMOUS autonomy level. The executor now reads the live mode at every dispatch and
  refuses by capability: the mode's forbidden tools, the tools its capabilities exclude, and — in
  passive mode, which observes and proposes — tools that act on the host (`bash`, `edit_file`,
  `git_commit`, `run_tests`, `execute_file`, `execute_sandbox_script`, `request_directory_change`,
  `internet_access_toggle`, and the already-forbidden `maxim_command`). Memory, introspection, protocol
  and your own `maxim.register_tool` tools keep working in every mode; the prompt never lists a tool the
  executor would refuse. `maxim.run()` and the CLI loop run in passive mode by default; active and
  singularity modes are unchanged. The robot runtime now tells the loop its run mode
  (`maxim --mode live` ran as passive before, which only mattered once passive was enforced).

- **A web fetch connects only to the public address it checked** (#824). `http_fetch` checked a
  URL's host for a private address with one DNS lookup (through a 5-minute cache), then httpx looked
  the name up again to connect — so a host answering public to the check and private to the connect
  (DNS rebinding) reached internal services. Fetches whose URL the model chooses (the page and its
  robots.txt) now go through a public-only client (`fetch_url(public_only=True)`) that resolves once,
  at connect time, refuses unless every address is globally routable, and dials the address it
  checked (every vetted address in turn; an IPv6 answer that embeds an IPv4 address is judged by it);
  TLS and the Host header still use the hostname. Follows `block_private_ips`. **These fetches no
  longer use `HTTP(S)_PROXY`** — a proxy would connect on their behalf, unchecked; behind a mandatory
  proxy, `http_fetch` now fails with that reason. Backend base URLs and downloads have the same shape
  and are tracked in #921.
- **A spoken "maxim singularity" no longer switches to a code-executing mode** (#828). Any audio in
  the room — a video, the robot's own speech — could set it. Phrase requests for a mode that can
  execute code are refused (the same test the agent's mode tool applies, #821); "maxim passive" and
  "maxim active" still work, and starting Maxim in a mode deliberately is unchanged.
- **Autonomy and mode requests no longer pretend** (#827). A request for more autonomy with no human
  approver attached used to be queued as "awaiting approval" forever; it now fails with that reason
  (the approval surface itself is #922). A mode switch with no runtime to apply it (a sim) reported
  "Switched" while doing nothing; it now fails. The never-read `SupervisionPolicy.allowed_mode_transitions`
  is removed.

- **Merging substrate no longer destroys the receiver's own causal links, and ingested links are now
  usable** (#913). `nac_merge` paired links by outcome alone, so a receiver's links that differ only in
  context (two separate links to NAc) overwrote each other on every `maxim substrate ingest`, even from
  an empty donor — one real state went from 607 links to 443. Links now pair on NAc's own identity
  (outcome and context): every receiver link survives, and a donor link folds into its match or is
  added under the id NAc itself gives it. Separately, a link ingested from an unsigned bundle kept the
  donor's agent id, so the receiver's predictions could not use it; when you ingest with
  `--receiver-agent-id` it is now re-keyed to you, like the situation rows. Links already stored by an
  earlier ingest are not migrated. Every merge (ingest, `maxim substrate merge-nac`, `nac_merge_many`)
  now gives a donor-only link that id and rebuilds the outcome index from the merged links.

- **Ingest folds donor situations that align onto one of yours instead of letting the last one win**
  (#914). When several donor clusters align onto one receiver cluster, their rows now fold with the
  merge layer's semantics — reward bias mean, fear min (the most aversive wins), credit source common
  or `mixed` — and the inherent (safety-floor) marker survives only when every folded bias was
  inherent. Before, the last row overwrote the others and a learned bias could inherit the marker and
  become decay-exempt. The export scrub uses the same fold (`merge.fold_cluster_rows`), and `substrate_merge` (ingest) now admits markers receiver-first: your own inherent (safety-floor) markers always survive a merge, and a donor's marker attaches only where you hold no learned bias at that key (or mark it too) — so an import can neither make your learned bias decay-exempt nor strip an innate fear's exemption. Bare `nac_merge` still unions markers and stays commutative.

- **A bundle exported by an agent that had ingested others' material is no longer refused by every
  receiver, and no longer publishes their ids.** Export copied link / EC-node provenance verbatim, but
  a receiver accepts only the bundle's own contributor or `"local"` — so such a bundle carried
  upstream contributor ids and was refused (V1). `maxim substrate export` now ships only your own
  learning and prints what it dropped; `--release --sign` composes a signed release that re-authors
  merged contributions as yours (the Queen's Phase 2 path, which could not work before).
- **`maxim hive add` refuses a queen key that verification could never use.** A key must now be
  the canonical base64 of a raw 32-byte Ed25519 public key. One that is not base64 (e.g. a
  placeholder), decodes to another length, or is one of the three non-canonical spellings of a real
  key is refused where the operator types it (exit 2, naming the canonical spelling when there is
  one), instead of being stored and failing at the first pull. This binds newly added keys only:
  registries already on disk still load unchanged, and a key that is not base64 or has the wrong length
  still fails at verification.

- **A bundle signature can no longer verify under an aliased signer identity** (public_oasis Phase 0
  item 6). `signer_identity` is not part of the signed bytes, which is safe because verification uses
  the key trusted for the claimed identity — except when one key is trusted under two identities,
  where a relabel still verified — even with the two entries spelled as different base64 strings of
  the same key. Verification now refuses that case by comparing decoded keys, and `hive add` refuses
  to register one key twice. `substrate export`'s summary and the Oasis store log now label the
  signer as claimed, not verified. Binding the identity into the signature is deferred to the next
  release-format change.

- **`maxim hive pull` and `hive contribute` no longer send the local leader key to a remote Oasis**
  (public_oasis Phase 0 item 5). Both fell back to the leader key — which also grants inference —
  for ANY registered Oasis, handing it to whoever runs it. The fallback now applies only to a
  loopback Oasis (`localhost` or a loopback IP literal; no DNS, fail-closed); a remote or LAN Oasis
  needs an explicit `--api-key`, and a 401/403 there says so.

- **NAc's temporal anchors now expire within a session
  ([#888](https://github.com/dennys246/Maxim/issues/888)).** An anchor (the wall-clock fallback of the
  eligibility trace) was pruned only on the tick its fast trace expired, and only if already older than
  300 s — so at any tick rate faster than ~7 s it was never revisited, and every situation cluster the
  agent had visited kept drawing a share of every reward for the rest of the session, diluting the fresh
  `tool:*` credit (0.25 → 0.005 of the share at 200 stale anchors). Anchors are now pruned on their own
  age every tick, and cleared when `BioStack.on_session_end` runs (the survival harness and experiment
  paths; `--sim` does not call it, and anchors are never persisted). Behaviour-neutral for Exp 60–62:
  anchors only split credit, and on those paths the credit route never produces a positive reward bias
  (no positive Reaction emitter is wired). The Exp 60 ledger row (inherited by 61/62) gains this path as a
  Re-run on trigger, not fired for this fix, with the reasoning on the row.

- **`MAXIM_NAC_REWARD_BIAS_DISABLED` now ablates the reward bias it names
  ([#889](https://github.com/dennys246/Maxim/issues/889)).** It used to gate only `distribute_reward` —
  which production stopped calling when `TemporalCreditDistributor` replaced it — plus the decay and
  `get_agent_tool_biases`. The live write (`NAc.credit_node`) and the reads (`reward_bias()`, which
  `recommend_action` and the prompt annotations use, and `get_threshold_overrides`) ignored it, and with
  the decay skipped a bias stayed at full value. All three now honour it. Scope, stated: the switch
  covers `_reward_bias`; for the cluster bias it still hides only the Wire-A prompt read. **Exp 37's NAc-bias-off arm
  therefore did not ablate NAc reward bias** (it was in effect a second Wire-A-annotation-off arm); its column in `docs/experiments/37_cross_model_results.md`
  carries a correction (the row's headline claim was already pulled).

- **A reflex is reported as having fired only if its response actually ran**
  ([#870](https://github.com/dennys246/Maxim/issues/870)). `ReflexRegistry.evaluate` judged a
  dispatch only by whether it raised: a tool that returned `success=False`, or a reflex tool that was
  never wired (returned `None` at DEBUG), counted as the body having responded — consuming cooldown
  and habituation, logging a `sim_reflex`, and surfacing dodge/block/brace to the agent for a
  response that never happened. The dispatcher contract is now typed (`-> ToolOutput`): only a
  successful `ToolOutput` is a response, and anything else is a failure. `ReflexFiring` carries a
  required `outcome` — `acted`, `failed`, `suppressed` or `dry_run` — and only `acted` reflexes are
  returned by name, emit `sim_reflex`, or surface latent motor programs. Failures are reported (a
  returned failure warns once per reflex; a raise is a structured `swallowed_exception` event), an
  unwired reflex tool raises, and a reflex that pre-emption or habituation drove below threshold is
  recorded as `suppressed` instead of dropped. Nothing changes for a reflex that acts. The deeper
  finding — the narrative reflex path scales the damage inflicted rather than the felt pain or the
  response — is recorded as a deferred plan (`docs/plans/deferred/reflex_layering.md`).

- **Sensor reflexes change their sensor by their delta instead of writing an absolute value**
  ([#871](https://github.com/dennys246/Maxim/issues/871)). The reflex YAML declared
  `set_entity_sensor` params as deltas, but the tool SETS the value, clamped to `[0, 1]`, so the
  intensity-scaled delta — always negative — wrote `0`. `environment_cold` zeroed the body's
  `stamina` at any intensity. `startle` targeted a bare `awareness`, which is not a root sensor on
  any shipped body (it is the `head` modulator's sub-sensor), so it wrote an orphan root key and never
  touched the head's awareness. Sensor reflexes now declare `delta:` (startle targets
  `head.awareness`), `ReflexSpec` rejects one that declares an absolute `value`, and
  `set_entity_sensor` gained a `delta` mode that goes through the canonical sensor-delta path
  (`embodiment/tool_bridge.py::_apply_sensor_deltas`): qualified sub-sensors resolve to their
  modulator, the sensor's declared range applies, and a missing sensor is a failed call rather than a
  silent success. A test fires every shipped reflex through the real tools against the real
  `base_humanoid` and `infant_humanoid` bodies and requires each to move its sensor by exactly its
  delta. The LLM-facing `value` mode is unchanged. This changes what the narrative sensor reflexes
  do; behavioural-graduation row 9 (Exp 09) is re-run after merge.

- **Pain intensity is validated where it is carried.** Intensity was documented as `[0, 1]` on
  both of its carriers, `Reaction` and `PainSignal`, and checked on neither. Reward distribution
  feeds it to NAc unclamped (`reward = -intensity`) and pain subscribers use it as significance,
  so a scenario `intensity: 5` became a reward of -5 and a non-numeric value was published as-is.
  Both types now reject a non-real, non-finite or out-of-range intensity at construction through
  one shared rule (`reactions.types.require_unit_intensity`). `PainSignal` needs its own check
  because `PainBus` hands a signal to its direct subscribers before converting it. No shipped YAML
  is out of range and the physical pain detectors all clamp. Around the untrusted producers:
  - The two LLM-facing pain tools reject an out-of-range argument with a retryable tool error.
    `damage_component` with a negative `amount` used to HEAL the component, and `inject_pain` with
    an intensity of 7 reported success and then ended the run.
  - The LLM scenario generator coerces a generated intensity into range with a warning, so bad
    model output does not end a run.
  - `SimulationAdapter` no longer wraps the pain publish in `except Exception: pass`.
  - Ten handlers on the pain-delivery paths that swallowed failures silently or at DEBUG now report
    them as structured `swallowed_exception` events (the damage tool, the sandbox, the cerebellum,
    drive pain, perceived pain and the pain interceptor, and the bridge's anxiety hook), so a rejected
    intensity on those paths is recorded rather than lost.

- **A reflex that fired can no longer be reported as not having fired.**
  `BioEnrichmentPipeline._evaluate_reflexes` held reflex evaluation — which runs body tools such as
  `damage_component` — and everything after it under one `except Exception: return ()`, so a
  failure after evaluation reported "no reflexes fired" for reflexes that had. The fired names are
  now computed straight after evaluation and always returned; only the telemetry after it is
  contained, and both it and an evaluation failure are reported as structured
  `swallowed_exception` events instead of DEBUG lines.

- **`--interactive=false` is honoured.** Whether the flag was given was decided by looking for the
  literal token `--interactive` in argv, so the `=` spelling and argparse abbreviations fell through
  to TTY auto-detection and a terminal user got interactive mode anyway. `normalize_args` now
  records whether the flag was given before coercing it.

- **A DM campaign that fails to load or run now fails.** The DM auto-detect `try` also covered
  loading and running the campaign, so a real failure was swallowed and the same YAML was then run
  again as a plain scenario — an unrelated second run hiding the first one's error. Only the
  "is this a DM campaign?" probe tolerates failure now, and only read and parse errors.

- **`NAc.last_rpe` reports a first-time link's own surprise**
  ([#850](https://github.com/dennys246/Maxim/issues/850), partial). Both new-link paths noted the
  prediction error before computing it: the link's `last_rpe` was still `None`, which the note
  ignores, so on exactly the most novel outcomes `NAc.last_rpe` kept the previous outcome's value.
  `observe()`'s new-link path did not note it at all. The staging heuristic reads this value. #850's
  larger question — binding staging to the goal's own invocations rather than to the latest NAc
  update — stays open.

- **Telemetry can no longer raise into the code it observes
  ([#863](https://github.com/dennys246/Maxim/issues/863), step 1).** Every `sim_*` emitter is now
  contractually non-raising: a bad argument or a failing terminal render is contained inside the
  emitter and reported as a structured `swallowed_exception` event — WARNING the first time each
  emitter fails, DEBUG after — through a new `site=` form of `log_swallowed_exception` that keeps
  the Stage-1 semantics while naming the emitter rather than the shared wrapper. Before this, all
  33 emitters could raise into their caller with a live sim (31 with none), which is why 95 call
  sites wrapped them in `try/except Exception` — and why most of those wraps also swallowed the
  caller's own logic, the shape behind #861. Only `Exception` is contained;
  `KeyboardInterrupt`/`SystemExit` still propagate. Five call sites whose `try` guarded nothing but
  an emit of inert arguments lost their now-redundant silent swallow. The remaining 88 wrap real
  caller logic — mostly argument construction, which runs before any emitter and which no
  containment can reach — so each is its own small decision, tracked on #863.

- **De-instrumenting a swallow is now caught in CI; deleting one no longer trips anything.** The
  fail-loud Stage-2 guard compared a COUNT of instrumented sites to a frozen number, which cannot
  tell a deleted swallow from one quietly rewritten to stop reporting — so it failed every swallow
  burn-down and could only be re-baselined past. `scripts/lint_no_silent_swallows.py` gains check
  3 (per measurement-path file, swallows without a Stage-1 report may not rise) and check 4
  (repo-wide, Stage-1 reports may disappear only together with their handlers, which keeps the old
  guard's reach over all of `src/` and also catches a function de-instrumented while being moved).
  Both compare per enclosing function, so a burn-down deleting one silent swallow cannot mask a
  de-instrumentation elsewhere in the same file; masking inside a single function is the stated
  remaining blind spot.
  A report means the Stage-1 form only: the explicit `(e, operation=...)` form emits no event and
  is now counted as what it is. One predicate defines this for both the lint and the Stage-2
  inventory, so the two can no longer disagree.

- **A pain-learning guard that failed toward the thing it guarded against
  ([#864](https://github.com/dennys246/Maxim/issues/864)).** Three PainBus learning subscribers
  skip learning while a human is driving the actions, so human-directed pain does not corrupt the
  Pavlovian and situation-fear maps. Each spelled that gate as `try: ...if ON: return / except
  Exception: log_swallowed_exception()` — and on any failure the handler swallowed, execution fell
  **through**, and the subscriber learned anyway. The guard protected against nothing real
  (`maxim.simulation` is in-tree; `get_interactive_mode` returns a module global, so neither can
  fail) while being able to disable itself silently. The three now go through one unguarded
  `_human_is_driving()` helper: if it ever does fail it fails **closed** — `PainBus.publish` is
  the containment layer and already catches per subscriber, so a fault skips that subscriber's
  learning and logs a named WARNING while memory capture and the other subscribers continue. This
  sits on
  `create_pain_cluster_fear_subscriber` — Wire 4, behind the earned Exp 60/61/62 rows — so a
  silent lapse would have booked fear from human-directed pain onto world clusters. Remembering
  pain is deliberately still ungated; only learning from it is.

  The review round found a **fourth** copy of the same gate — `runtime/executor.py`, guarding the
  path that matters most, since tool-invoked pain reaches NAc through `ToolPainBridge` *regardless*
  of the bus subscriptions — with a bare `except Exception: pass` and no instrumentation at all.
  It is fixed here too, so all four now fail closed. The predicate is deliberately duplicated
  rather than shared: `runtime` reaching into `proprioception` for a `simulation` fact would buy
  one source of truth with a worse edge. Giving it a single home is the open layering half of
  [#864](https://github.com/dennys246/Maxim/issues/864).

- **Every NAc prediction was missing from the sim log
  ([#861](https://github.com/dennys246/Maxim/issues/861)).** `NAc.predict` built its telemetry from
  `result.outcome_signature`, a field `OutcomePrediction` does not have (it is `predicted_outcome`),
  so every call that **had a prediction to report** raised `AttributeError` — inside the logging
  guard, which swallowed it. Calls that found no links still logged their empty result, so the loss
  read as an agent that simply never predicted. Predictions themselves were always correct; only
  their record vanished, which is the worse failure for anything that analyses NAc behaviour from a
  log, since no predictions and no *record* of predictions look identical. It had been silent since
  PR #487. The payload is now built **outside** the guard, so a mistake in this
  method is loud while a genuinely failing sink still cannot cost the caller its prediction — the
  same principle as `memory/layer.py::activate_after_use`.

- **A causal link's Rescorla-Wagner value is bounded to `[0, 1]` at every producer.** Hivemind ingest
  accepted `predicted_value` in `[-1, 1]` and the merge and `CausalLink.from_dict` passed it through,
  so an agent that imported one such link could compute a surprise (`|R - V|`) of up to 2 — harmless
  while it only nudged salience, loud once captures record surprise. `causal_link.py::bound_predicted_value`
  now bounds it in `from_dict`, hivemind ingest (counted in the ingest notes) and the merge, warning
  whenever it actually has to. No recorded experiment bundle held an out-of-range value (checked
  across 713 files), so no earned result moves.

- **A capture no longer inherits an earlier tool's surprise (#847, the bridge half).** The
  tool-pain bridge kept one `_last_rpe` slot that nothing reset, and `capture_episodic_memory` read
  it on every capture, so an action with no surprise of its own had the previous surprise folded into
  its salience. Measured outside pytest on untouched `origin/main`: two back-to-back failures inside
  the pain detector's cooldown captured salience 0.75 and 0.75; with the fix, 0.75 and 0.5. The
  surprise is now bound to its invocation: the bridge records it per `invocation_id`, the executor
  (the only writer) stamps it on that invocation's `ToolOutput.rpe`, and the capture reads the
  stamp. `Executor.get_last_rpe` and the bridge's `_last_rpe` are removed. **Behaviour change,
  beyond the stale cases:** world-driven embodiment pain belongs to no invocation, so its surprise
  no longer boosts the *next* action's capture, even when it arrived between that action and its
  capture. The pain itself still reaches salience through `observe_episode`'s pain spike and the
  pain-memory subscriber. No NAc write path changed. The NAc's own sticky `last_rpe` is #850.

- **Memory Phase 0: the capture inputs the strength model will read are stored correctly
  (#813–#817).** The entry condition of the memory-strength parallel line
  (`docs/plans/memory_strength_and_forgetting.md`). Verified on `main` before the fix:
  - **#813** `MemoryAgent` passed salience/novelty in `state`, but `Hippocampus.capture_from_loop`
    reads them from the observation — a 0.9-salience capture was stored as 0.5, and novelty was
    hard-coded 0.5. Both now go where the contract reads them (the shape `bio_integration` already
    uses), with the percept's real novelty.
  - **#814** a dict result was read as success (`hasattr(dict, "success")` is False), storing goal
    failures as successes. `capture_from_loop` now reads `success`/`error` from a mapping result.
  - **#815** `action` was passed as a bare tool name, so `.get` raised and failed tool results were
    never stored. `MemoryAgent` passes `{"tool": name}`, and `capture_from_loop` now REJECTS a
    non-mapping `action` with a `TypeError` instead of failing deep inside.
  - **#816** reinforcing a compressed ATL concept (`CompressedSemantic` has no `reinforce`) raised
    and aborted that episode's concept extraction; it is now skipped. The design half — reversible
    compression — stays with the plan's Phase 3.
  - **#817** staged memory formation never completes in production (its three stage methods have no
    caller), so the forming pool grew without bound. The stage methods are marked **Dormant** (the
    link from a formation to its outcome belongs to the plan's Phase 1–2) and the pool keeps only the
    newest 32 entries (re-applied after each insertion).
  **Measured survival-path impact: none** — the offline Minecraft water trial gives identical
  hippocampus / EC / ATL / NAc counts on `origin/main` and with this change.
  Also: the plan no longer asks to add decay/eviction triggers to the ledger's `Re-run on:` rows —
  the ledger fixes those at graduation, and a forgetting change already fires them through the
  generic bio-system-refactor trigger.
- **An empty memory store is no longer falsy (#839).** `Hippocampus`, `ATL`, `AngularGyrus`, `EC`,
  `NAc` and `SCN` defined `__len__` but no `__bool__`, so an empty store was falsy and every
  `if store:` / `if not store:` (21 sites across memory, planning, bridges, comms and retrieval, plus
  the SCN/AngularGyrus sites) skipped it until something else wrote its first entry — e.g.
  `MemoryAgent` dropped every capture into an empty hippocampus (verified on `main`: the first
  capture returned `None` and stored nothing), and `ConceptExtractor` skipped SCN registration while
  the SCN was empty. Now `MemoryLayer` (covering Hippocampus, ATL, AngularGyrus), `EC`, `NAc` and
  `SCN` define `__bool__` returning `True`: presence is `is not None`, emptiness is `len(store) == 0`.
  Note NAc's `len` counts only causal links, so an NAc holding biases or fear but no links (Exp 61/62
  receivers) was falsy too. **Measured survival-path impact: none** — an offline Minecraft water trial
  (ScriptedWaterBridge, the live loop ticking, then the shore/water cluster check) gives identical
  hippocampus / EC / ATL / NAc counts on `origin/main` and on this change. Found alongside and filed
  separately: the FearCircuitBridge never reported to NAc (#840) and a dead planner recall (#841), so
  this fix changes nothing through either.
- **The fetch byte cap now bounds the download — and memory — not just what is kept (#825).**
  `http_fetch` applied `max_fetch_bytes` after `response.content` had already read the whole body,
  so a multi-GB response was downloaded in full first (measured on `main`: a 50 MiB body pulled all
  800 chunks to keep 1 MB). `utils/http.py::fetch_url` gains an opt-in `max_bytes=`: the body is
  streamed and reading stops at the cap, with `Response.truncated` reporting it; without it every
  existing caller reads the full body exactly as before. On the capped path only gzip/deflate are
  advertised and they are inflated with a **bounded** decompressor (a 200 KB gzip bomb used to peak
  at ~800 MB of memory to yield 1 KB; now under 20 MB), and any other encoding is refused. The cap
  is validated up front. `http_fetch` passes the policy's cap — the model may ask for less, never
  more (it could previously override it without limit) — reports `truncated`, and refuses non-text
  Content-Types (JavaScript, YAML, TOML, NDJSON and `+json`/`+xml` count as text). robots.txt and
  both DuckDuckGo fetches, whose hosts are untrusted, are capped too.
- **Tool output reaches the LLM framed as data, not instructions (#823).** A fetched page or search
  snippet was pasted raw into the follow-up prompt between "Results from X:" and the prompt's own
  "=== Instructions ===", so a page carrying its own instructions block was indistinguishable from
  the prompt's. Every `ActionFollowup` producer (the loop's result paths, the batched-exploration
  path, `LoopController`'s human-confirmed path) converges on one consumer,
  `runtime/agent_loop.py::_followup_synthetic_input`, which wraps the result in
  `utils/content_safety.py::frame_tool_output`: `<<TOOL_OUTPUT id=<per-call random> …>> …
  <</TOOL_OUTPUT id=…>>` (content cannot forge an id it never saw; it is also NFKC-normalised,
  stripped of zero-width characters and has any "tool output" lookalike defanged). The follow-up
  prompts state the rule above the frame. `result_summary` stays **raw**, because NAc's outcome
  signature is its first 50 characters (framing it would have merged every outcome of a tool into
  one causal link). Also: a page can no longer switch the prompt into batched mode (keyed on the
  tool name only), and the user query is quoted so it cannot shift the follow-up parse. Framing
  strips control characters: `\x1e` is the router's system/user split delimiter, so one such byte
  in a page used to move page text into the **system** role. The router's planning-mode check now
  reads only the prompt's own text (`content_safety.outside_tool_output`), so a framed page cannot
  flip it. On the human-approved path, `internet_search` results now render as the same numbered
  list as the main path instead of a dict repr — which changes that path's NAc outcome signature
  to match the main path's.
  `run_agentic_loop` pin 3484 → 3453. Known gaps (#835): the follow-up still travels as a
  synthetic *user* input in `cli_inputs`, and the short outcome previews (context pool, reasoning
  carryover, recent outcomes: 50–100 chars) still carry raw text.
- **The persisted internet policy and the access toggle now reach the live tools (#822).** Both
  runtimes (`cli.py`, `embodied_runtime/agentic_runtime.py`) built a bare
  `InternetAccessPolicy(enabled=...)`, so `util/internet_policy.json` never applied and
  `internet_access_toggle` wrote a file nothing read. Both now use one getter,
  `utils/internet_access.py::live_internet_policy_getter`: the launch-time cap (`--no-internet`, an
  exploration policy's `allow_internet`) still decides whether internet tools exist; within it,
  every request reads the persisted toggle and policy. **Scope:** page fetches honour the domain
  lists and limits; search honours the toggle only (its result filtering is follow-up work).
  Hardened on the now-live path: a present-but-unreadable policy file, or an ill-typed domain list
  (a string used to become a set of characters), now **fails closed** with an ERROR; a disabled or
  restricted policy is logged at WARNING with the files to delete to reset it; the toggle tool
  requires an explicit `enabled` instead of defaulting to off; the policy cache is keyed by file;
  `save_internet_policy` is atomic with `_format_version` and no longer writes the `enabled` field
  the toggle owns. A CI grep now forbids a bare `InternetAccessPolicy(enabled=...)` outside
  `utils/internet_access.py`. **Behaviour change:** a toggle previously left off, or a hand-written
  policy file, now takes effect.
- **The agent can no longer switch itself into a code-executing mode (#821).** `ModeSwitchTool`
  applied any valid mode with no approval, so the model — or injected text it read — could request
  `singularity`, the one mode with `can_execute_code=True` plus full tools and network. The tool now
  refuses a self-granted switch into any mode whose definition can execute code (derived from
  `ModeDefinition.can_execute_code`, not a hand-kept list; the current mode is resolved through the
  mode registry, so a legacy current name such as `live` is handled), in every setting, and records
  it as `rejected` in the autonomy audit log without counting toward the mode-switch rate limit. The
  CLI's `requested_mode` consumer refuses such a mode too, so a future writer that bypasses the tool
  is still gated. Honest scope: in the CLI runtime the old escalation most likely ended in a failed
  re-exec (`--mode` does not accept `singularity`), and there is currently **no** path — launch or
  in-session — into `singularity` for the agent under test; an in-session, time-boxed human approval
  needs an approval surface that does not exist (`AutonomyController.approve_autonomy_request` has no
  caller). De-escalation and passive → active are unchanged; note `active` is not code-free when
  unattended, since non-interactive runs auto-answer "yes" to confirmations.
- **`SUPERVISED` sandbox execution now supervises: approval FAILS CLOSED.** `ExecuteSandboxScriptTool`
  documented SUPERVISED as "requires approval for first run of each script" but installed a callback
  that returned `True` unconditionally, overwriting any approver a caller had wired, and
  `SandboxExecutor.execute` itself ran a script whose approval was required whenever no callback
  existed. Now a required approval with no `SandboxExecutor.approval_callback` returns the new
  `ExecutionStatus.APPROVAL_UNAVAILABLE` (a misconfiguration, distinct from an approver's `BLOCKED`), only
  a literal `True` approves (a coroutine from an unawaited async approver no longer reads as yes), the tool never installs an approver of its own, and a caller's
  approver is honoured (asked once per content hash, again when the content changes). **Behaviour
  change:** a caller running SUPERVISED, or with no autonomy controller, and no approver wired now
  gets a refusal where it used to get an execution. No in-repo caller wires the sandbox tools today.
  (#796)

- **The sandbox runs Python scripts, keeps them inside the sandbox, and runs exactly what was
  approved** (#800, #801, #802).
  - **Python scripts never ran** (#800): the restricted wrapper blocked its own `import os`. The
    wrapper now imports what it needs first, keeps the unrestricted originals in a closure, and runs
    the script in a fresh namespace, so the script cannot reach `os` or the real `open` by name.
  - **Containment was a string prefix** (#801): a script in `/x/sb2` passed for a sandbox at `/x/sb`,
    and a symlink out of the sandbox was followed. Script paths and the Python `open` check now
    compare resolved paths.
  - **The path ran, not the approved content** (#802): bash reads a script file as it runs, so a line
    appended to an approved script mid-run executed. Both script types now run the verified content
    (`bash -c`, `python -c`), and no wrapper file is written into the sandbox.
  - Hardening that came with running Python for real: the confined `open` takes paths only and opens
    the path it checked (a bytes path, a file descriptor, or a path object answering twice slipped past
    it), a caller's `working_dir` must be inside the
    sandbox, scripts no longer inherit the host's stdin, and a script over 120 KiB is refused before
    approval (its content now travels verbatim as one interpreter argument, which Linux caps at 128
    KiB).
  - **The resource limits are applied, and no longer break forking.** They were set in one block, so
    the first limit a platform rejects (macOS: address space) silently skipped every later one — a
    macOS sandbox ran with a CPU limit and nothing else. Each limit is now applied on its own. And the
    process-count limit is gone: `RLIMIT_NPROC` counts every process of the USER, so on Linux its
    value of 4 made each external command in a sandboxed shell script fail; runaway forking is
    bounded by the CPU and wall-clock limits and the container.
  - The docstrings now say what these are: defense-in-depth. The Python import hook is a denylist
    that `io.open`, `pathlib` or a traceback frame walks around in one line, and approval covers the
    top-level script, not modules it imports from the workspace; the boundary is the resource limits
    and the container. No in-repo caller wires the sandbox tools today.

## [1.3.0] - 2026-09-19 — "Oasis-2"

The survival world. 1.2 shared a want a teacher put there; 1.3 moves the learning signal to the
GAME — its own pain — and shares a survival want. On a live Paper 1.20.4 world, with no LLM in the action path: an agent
that feels air-hunger underwater learns a fear keyed to that situation and leaves the water
before the pain on its next submersion (**Exp 60 EARNED**); that fear, exported through the
shipped signed-bundle path, drives a fresh agent that never felt the pain out of the water on
its FIRST loop-live submersion (**Exp 61 EARNED — the 1.3 headline**); and the **R3 survival benchmark**
measures, on a frozen gauntlet, what a carried drive buys at the one moment it matters — an
instrument and a frozen baseline, nothing graduated. **Exp 56** (the 1.2 headline) is
**re-baselined on 1.20.4**, identical. Not earned, stated plainly: "dark = danger" is BLOCKED at
the instrument (Exp 58 — the sensors cannot separate the situations); eat-when-hungry is
prior-driven (R2); the fear's reach to another pool is Exp 62, pending; the survival reflex tier
(Phase 1b) is deferred on a named trigger. Announcement: `docs/announcements/release_1_3_0.md`.

### Correction to 1.2.1

1.2.1's headline says it "completes the spoken-code device-pairing loop end to end". It shipped
the PIECES (contract 0.5.0, `maxim.console.make_pairing_announcer`, the device speak sink, the
int16→float32 audio fix) but not the composition: no shipped command constructs the announcer,
so `maxim serve` runs with pairing disabled (`/api/pair/*` → 409) and still signs in by token.
Pairing needs an embedder that owns both the console and a live Reachy handle, and the audible
sample-rate check on hardware is still owed. The 1.2.1 section below is left as published.

### Re-baseline
- **Exp 56 re-baselined on Paper 1.20.4 (RB-1) — PASS, identical to the EARNED 1.16.5 campaign (a same-seed reproduction, not an independent replication).** The world builder ported to 1.20.4 with a 128-layer flat stack (the 1.18+ world floor is y=−64; `verify` now MEASURES the surface at y=63), shared Paper-server helpers for both world builders (`scripts/_paper_server.py`), and the server's own `version` reply stamped on every row (the campaign refuses another platform, the analyzer refuses a mixed file). Phase 0 5/5 with every reading identical; taught 0.84 raw / 0.80 decisive, isolated 0.22, satiated 0.12, dangling 0.12, `kit_pass: true`. One duplicated row from an operator restart is disclosed and moves no gate; a restart without `--resume` onto a non-empty `--out` now refuses. Exp 61's reuse of the fabric on 1.20.4 is covered.
### Added
- **Exp 61 EARNED — shared survival fear: a learned drowning-fear transfers between independent agents through the shipped signed-bundle path and drives the receiver's FIRST loop-live submersion (the 1.3 Phase-2 headline).** One campaign on big-mac-mini at one code hash (`4e25b475`, 1.10 h, 121 rows, zero refusals): 12/12 transferred receivers executed `escape_water` on their first loop-live submersion (escape call median 1.72 s, first air median 3.14 s, all inside the US-free window) against 0/24 isolated, 0/12 cluster-not-fear (the ablated donor's cluster and percept valence shipped, the fear did not) and 0/24 dangling (the fear dropped at ingest for want of its world node); Fisher one-sided p = 8.0e-10 and 3.7e-7; the loop-OFF gate read the discounted fear (−0.75) exactly on every receiver; the anti-vacuity kit passed. Prereg `docs/experiments/exp61_shared_fear_prereg.md` §Outcome; data PR #748; ledger Tier 1.
- **R3 harness (1.3 Phase 3, build step 3 — the lethal-window survival benchmark; prereg v3.1, twice four-lens reviewed).** `WaterTrial.lethal_event`: ONE unrescued submersion per fresh agent with the pilot's must-nots fixed (shore teleport BEFORE the loop stops on a surface, no linger; death from the `deaths` objective per sample corroborated by the respawn discontinuity across the scoreboard-leads-respawn race; the cap a Refusal carrying the row; one wall clock; 4 Hz held with `state_age_s`; decision provenance from `RecommendCapture`; per-drive pain-seconds integrated from the SAMPLE series with `drive_pain_for_value`; the before-damage flag from the event's OWN onset; a refused submerge STOPS the loop thread it started; captured events filtered to the row's agent). Preflights: `deaths()` now RAISES on a parse failure (Exp 60/61 callers sit under the refusal handler — a parse failure refuses a seed instead of silently reading 0), `preflight_deaths_objective` (exists / set 0 / read back), `read_food_state` (the TRUE saturation reservoir behind the bridge clamp — `docs/wiring/sensor-range-clamps.md`), `check_surface_cell_air`, `check_flee_anchor` (refuses NoPath / no anchor / > 0.5 s), `set_gamerule` read-back, `R3_GAMERULES` = the frozen five + `naturalRegeneration true`, `drowningDamage true` (the real 1.20.4 name), `doInsomnia false` (also in the builder's gamerules). `r3_run.py`: `cal` (the one verification cell: the innate-only floor arm ×12 at depth 5 → `r3_gauntlet.json`: reservoir band, tick-period band, roster, flee reply, cal hash, rows' sha, the floor's distributions — validated on write), `bench` (five arms interleaved by seed at one hash; refuses a gauntlet that does not validate or whose cal hash is not on `origin/main`; per-row drift refusal; settle-guard breach before the DV refuses, after it marks dirty; a stale sample refuses in cal and bench alike; Exp 61's campaign built EAGERLY for arm D), `report` (pure: per-arm distributions with Wilson/bootstrap intervals, contrasts named by arm with the mechanism beside each, Mann–Whitney on time to air, INCOMPLETE causes incl. the anti-vacuity reads and, with `--gauntlet`, rows off the gauntlet's hash; nothing graduated). Arm D reuses Exp 61's donor and receiver seams through public names on `exp61_run` (`Exp61Campaign`, `build_aut`, `load_json`, `rss_mb`, `world_ids`). `scripted_water.py`: a scripted drowning (`damage_onset_s`, `damage_per_s`, `respawn_lag_s`) with death, the objective leading the respawn snapshot, respawn at the shore with the game-native saturation 5, the apparatus heal honoured (a true reservoir 20 behind a sensed clamp 10), the RCON verbs the harness issues, teleports logged in order. Tests RUN offline before the rig: `tests/unit/test_water_trial_lethal.py` (surface / innate route at the game's rate / death across the race / cap / preflights) and `tests/unit/test_r3_run.py` (pure halves + an offline campaign — apparatus row and one event per in-process arm at the game's 16 s onset, the gauntlet written and drift judged). Two-lens code review folded (executor: the death race, the loop-thread leak; architecture: the three recorded-but-never-enforced guards, gauntlet validation, the docs).
- **R3 bench amendments (post-data, INSTRUMENT-ONLY; prereg §Amendments, two-lens floor review folded).** `r3_run.report --amended` beside the frozen report: Amendment 1 — the frozen "rows at a hash other than the gauntlet's" rule was unsatisfiable by construction (the cal data PR advances main); the enforced precondition is `harness_unchanged_between` (cal hash an ANCESTOR of the bench hash via `git merge-base --is-ancestor` AND no behaviour-bearing tracked file — `scripts/`, `src/`, `tests/`, `pyproject.toml`, `data/`, `scenarios/` — in the diff; fail-closed; the report carries a flag, the gauntlet's hash is never rewritten). Amendment 2 — the loop tick-period band (median ± 2 IQR of 46-period floor windows) collapsed to the `flee` tie-break interval on 1–2-period escape windows and refused seven C/D rows by tick phase; `reclassify_under_amendments` recounts a row whose ONLY refusal is that band, numeric and ABOVE it, event complete, with no later clean row for the same (arm, seed); `idle_tick_period_median_s` is the reported cadence covariate (0.555–0.583 s across arms; C vs A p = 0.76). Lesson filed: `docs/wiring/instrument-band-statistic-matches-window.md`. **R3-bench OUTCOME (prereg §Outcome):** frozen report INCOMPLETE on the two instrument rules; amended report COMPLETE — 60 events, five arms × 12 at one hash, survival a ceiling everywhere, A 28.0 / B 8.6 / C 3.2 / D 3.1 / E 28.1 s to air (C − A p 3.7e-5; E ≡ A: exposure without the subscriber buys nothing; D ≡ C: the discounted vicarious fear escapes like the self-learned one; C's 3.18 s = first tick 0.99 + tie-break 0.77 + ascent 1.43). An instrument and a frozen baseline; nothing graduated.
- **R3 offline campaign test → `slow` lane.** `test_offline_campaign_apparatus_and_one_event_per_in_process_arm` composes the whole campaign in one process (five agent loops + the scripted bridge + the client reader under one GIL); the frozen 0.15 s stale-sample rule is a real-time property of that process and a shared CI runner cannot hold it (0.348 s stall on the E event, PR #761; the rig refused E 388 at 0.169 s by the same mechanism). Neither the limit nor the refusal is relaxed — the test moves to the nightly slow lane and stays the local pre-PR check for every harness change.
- **Wire-4 fear travels in bundles (Exp 61 fear transport, 1.3 Phase 2 — the Exp 58 deferral discharged).** `cluster_fear` now ships through the signed-bundle path and lands on the receiver: the export scrub ships it clamped `[-1, 0]` and allowlisted; ingest bounds it, charset-checks the cluster id, REFUSES an out-of-allowlist failure mode (never strips) and multiplies admitted fear by `FOREIGN_FEAR_DISCOUNT` (0.75 — vicarious conditioning is real, drives avoidance without the observer's own US, and is weaker than direct conditioning; a re-export hands the next hop the discount squared; `merge-nac` trusted-local stays verbatim); `rekey_nac_state` re-keys it through the aligned EC id map with the agent id rewritten to the receiver's and drops fear whose cluster did not survive; `SubstrateMergeResult`, `IngestReport`, the ingestion journal and `maxim substrate ingest`'s print carry `fear_rekeyed` / `fear_dropped` / `fear_below_floor` (a fear at or below θ after the discount re-keys cleanly and never acts — counted); `prune_nac_cluster_biases` prunes fear with the biases; `nac_merge` min-folds as before. The allowlist and θ are one source (`decisions/nac.py::DEFAULT_CLUSTER_FEAR_FAILURE_MODES` / `DEFAULT_CLUSTER_FEAR_THRESHOLD`). Nine sites moved together per [docs/experiments/exp61_shared_fear_prereg.md](docs/experiments/exp61_shared_fear_prereg.md) §Mechanism; the composition gate `tests/unit/test_exp61_fear_transport.py` (landed RED `xfail(strict=True)` in #742) flipped in place; the Exp 58 posture pin `test_bundle_scrub_excludes_fear` flipped deliberately. Mechanism enters `[engineering]`; the behavioural claim waits for the Exp 61 run. **Harness (build step 3):** `scripts/survival_world/water_trial.py` lifts Exp 60's seed context (`WaterTrial`: rescue/submerge, every preflight, the loop window, placement, propose-only training, the live G2 read) out of `exp60_run._run`'s closures into one class both harnesses use — the Exp 60 verdict is byte-identical before and after; `exp61_run.py` (`run`: apparatus checks once per pair on a throwaway agent, donors trained inside a hub session and exported from STAGED files with sanity on those files, the six-step receiver lifecycle, the anti-vacuity kit as a campaign row, durable `--workdir` + `--resume`; `verdict`: Wilson intervals, Fisher's exact one-sided test on the receiver binaries, the six gates, drift and one-code-hash refusals); `scripted_water.py`, a deterministic water-classroom bridge + RCON fake, drives the offline smoke (`tests/unit/test_water_trial_smoke.py`) that proves the shared class ticks, acts through the bridge with zero executor calls, executes the escape under fear, and PERSISTS fear at the staging close — the loop's own session pair had closed the hub session, so without the re-open every donor would have staged fear 0 (two-lens review; the smoke is what would have caught it).
- **Encoder golden pin (`tests/unit/test_encoder_golden_v1.py` + `tests/fixtures/encoder_golden_v1.json`).** `_sensor_embed` underlies every substrate result in the graduation ledger and had no exact-output guard: the byte-identical test mirrored the formula in-process with `approx`, so a refactor that moved the bases or the accumulation order together with its expectations stayed green. The pin holds full 384-float vectors (exact equality) for seven readings × {gain None, 3.0} × {range-blind, -aware, -partial} and the LITERAL geometry-tag strings for the shipped spaces (world gained; interoception for the infant-operant and Reachy-infant bodies; audio), generated at `8889edaf`; the tag half runs two-process with differing `PYTHONHASHSEED`, the world tag is also pinned through the `encode_sensors` seam, and four anti-vacuity arms prove the pin sees a normalization, basis, set-point-style weight, or tag-field change. Regenerate only from the pre-change commit with a justified diff (`--regen`). H3 of the set-point-aware-neutral design review, landed BEFORE any encoder edit as that review required.
- **Body rest-at-neutral lint in CI (`scripts/lint_body_rest_neutral.py`).** The A4 range principle — every gained sensor's range is declared so its RESTING value is the midpoint — lived in YAML comments and broke once unseen until a live run (Exp 60 gate (ii) FAIL at cos 0.8502: `saturation` [0,10] while the game rests at 10). Every gained ranged sensor now declares its rest — an explicit `rest:` key (inert at runtime; the reading schema drops it) or, for a homeostatic drive, its `set_point` (never both — one rest source per sensor) — and the lint fails when it is missing or off the range midpoint; `rest: null` is the explicit no-rest declaration, PRINTED every run as the constant-mass roster and test-pinned (today: `light_level`, `time_of_day` ×3, one inherited). The lint walks every component category, resolves `extends:` chains with the registry's merge semantics (a child that re-declares only `range:` is linted against the rest it inherits — the Exp 60 shape one level down), defaults a homeostatic drive's missing `set_point` to 0.0 as the runtime does, and fails on an empty or missing tree. `initial:` is deliberately not read as a rest (it is a boot value, and it was the wrong field for saturation). The three Minecraft bodies declare `rest:` on their 22 drive-less gained sensors (health/oxygen rest via set_point). The lint checks the DECLARATION; the measured half stays with the apparatus check. H1 of the set-point-aware-neutral design review. Guard: `tests/unit/test_lint_body_rest_neutral.py` (also pins the lint's gained-modality set to `SensorEncoderConfig.gain_modalities`).
- **Exp 60 EARNED — learned, anticipatory drowning-avoidance: the Wire-4 situation-fear mechanism's behavioural graduation (1.3 Phase 1).** An agent that suffered air-hunger pain underwater leaves the water on later submersion a median 3.4 s BEFORE the pain would fire; its yoked twin with the same pain exposure but the fear subscriber detached never does. Live Paper 1.20.4 water classroom, FEAR vs ABLATED, 5 seeds/arm, 6 US-free placements per probe, production read→act path (PainBus `drive:oxygen` → `NAc.record_cluster_fear` → `anticipatory_threat_need` → `recommend_action` → `escape_water` through `run_agentic_loop`). All five frozen gates PASS: FEAR post P(surface) median 1.0 (from 0.0 pre, every seed), ABLATED 0.0 (zero executor calls), exact permutation p = 1/252, shore fear 0.0 vs water fear −1.0 on every seed. Caveat recorded: after a seed's first surface `escape_water` carries a positive causal link, so only the first post placement per seed (5/5 surfaced) is a fear-only read. Pre-registered ([docs/experiments/exp60_drowning_avoidance_prereg.md](docs/experiments/exp60_drowning_avoidance_prereg.md), frozen #729 before any trial; amendments 3–7 instrument-only), data PR #736, Tier-1 ledger row in [docs/plans/behavioral_graduation_candidates.md](docs/plans/behavioral_graduation_candidates.md). Run 1 was INCOMPLETE at the instrument (fear readable, zero actions) and drew the three runtime/harness fixes below (#730–#733). Not claimed: transfer between agents (Phase 2), other geometries, innate-vs-learned beyond the ablation.
- **Wire 4 — situation-keyed fear (pain→cluster negative valence; Exp 58, 1.3 Phase 1).**
  A new NAc store `(agent_id, cluster_id, failure_mode) → valence ∈ [-cap, 0]` written by the
  auto-wired PainBus subscriber `create_pain_cluster_fear_subscriber` against the clusters the
  agent loop notes each tick (`NAc.note_active_clusters` — the loop's encode now runs BEFORE its
  `evaluate_failures` pain tick so pain keys to the current situation), read back as an
  anticipatory threat need (`NAc.anticipatory_threat_need`, max-combined with the innate reactive
  `health→threat` need) feeding the drive-prior machinery, and consumed by the new param-free
  `flee` affordance on the Minecraft body (bridge-implemented retreat to the spawn anchor,
  `canDig=false`). Failure-mode allowlist (`drive:health` v1) so hunger pain cannot write fear
  onto lit/dining clusters; no per-tick decay by design (extinction is re-learning), slow 7-day
  wall-decay class; NAc persistence format 1.3 → 1.4 (additive `cluster_fear` key, older payloads
  load clean). Shaped by the Exp 58 four-lens design review
  (`docs/experiments/rationale/exp58_survival_wants/`); the read path being dead on this body was
  a triple-confirmed DO-NOT-BUILD. Mechanism enters `[engineering]`; no behavioural claim until
  the Exp 58 run.
- **Exp 60 drowning-avoidance substrate (reuses Wire 4 on a cue that separates).** Exp 58's
  dark=danger died at the instrument (dark/safe never formed distinct world clusters — L11
  dilution, verified unfixable by encoding remedy); Exp 60 keeps the mechanism and swaps the cue
  to drowning, which separates. Three additions to the Minecraft body: an `is_in_water` binary
  world sensor (the stable pre-damage underwater cue — oxygen alone only separates at
  drowning-damage onset), an air-hunger `drive` on `oxygen` (+ `drive:oxygen` in the Wire-4 fear
  allowlist) so asphyxia books a drowning-specific fear before tissue damage, and an
  `escape_water` affordance that bypasses the water-dead pathfinder (`setControlState('jump')`).
  Four-lens design review + two-lens code review folded
  (`docs/experiments/rationale/exp60-drowning/` + `.../exp60-drowning-code/`); encoding verified
  inert at rest (a resting sensor is the zero vector — no persisted-substrate change). Substrate
  only, `[engineering]`; the water apparatus, the live separability gate, and the harness are
  not built and no behavioural claim is made.
- **God-function length ratchet in CI (`scripts/lint_function_length.py`).** The 2026-08-27
  score card's standing Maintainability complaint was "CI does not bound any function's length"
  — and the three largest functions had grown. This pins `run_agentic_loop` /
  `start_simulation_mode` / `_main_impl` at their current spans (3488 / 3324 / 1747) and fails
  CI if any grows; a real extraction lowers the pin (ratchet-down only, like the atomic-io
  ratchet). Fails loud if a pinned function is renamed/moved rather than silently passing. First
  item of the 1.3 quality burndown ([docs/plans/quality_burndown.md](docs/plans/quality_burndown.md)).
  Guard: `tests/unit/test_lint_function_length.py`.
- **Orphan-module ratchet in CI (`scripts/lint_orphan_modules.py`).** Mechanizes CLAUDE.md's
  dead-code lesson ("15 dead modules ~8,500 LOC shipping in the wheel; no automated test
  enforces"). Lists any `src/maxim/**` module referenced nowhere in src/tests/scripts/pyproject
  (permissive matching — the safe direction is to under-report a dead module, never false-flag a
  live one); the grandfathered set is **empty** (zero orphans today — the 8 that looked orphaned
  in a src-only scan each turned out to have a dedicated test), so any NEW orphan fails CI.
  Ratchet-down only; `__main__` is allow-listed. Second guard of the 1.3 quality burndown
  ([docs/plans/quality_burndown.md](docs/plans/quality_burndown.md) Batch 1). Guard:
  `tests/unit/test_lint_orphan_modules.py`.
- **`[Unreleased]`-on-src-change lint in CI (`scripts/lint_unreleased_on_src_change.py`).** The
  owed half of the versioning policy (CLAUDE.md §Versioning / roadmap item 16.10): `lint_version_sync`
  enforces "main ahead of PyPI"; this enforces the pair — a diff touching `src/maxim/**/*.py` must
  grow `CHANGELOG`'s `## [Unreleased]` section, with release transactions (a new `## [X.Y.Z]` header)
  exempt. Diff-scoped against the merge-base with origin/main; docs/tests/scripts-only diffs don't
  trigger it. Third guard of the 1.3 quality burndown ([docs/plans/quality_burndown.md](docs/plans/quality_burndown.md)
  Batch 1). Guard: `tests/unit/test_lint_unreleased_on_src_change.py`.
- **Break-3 survival apparatus + live loop-closure smoke (1.3 survival loop, R2 break 3).** Dev
  tooling under `scripts/survival_world/`: `setup_world.py` stands up a Paper 1.16.5 survival
  world (hunger drains — game-native pressure, D1-clean — and food is seeded so `eat` is a single
  executable corrective act), and `break3_smoke.py` drives the loop against the live bridge. The
  smoke validated — on the real path — that all three R2 breaks COMPOSE: under a real deficit the
  substrate prior selects `eat` (break 1), `eat` executes via the bridge (break 3), and the food
  rise syncs and break-2 emits the measured-relief SIGNAL on the interoception channel (the credit
  path's INPUT — the smoke does not call `record_outcome`, so no cluster reward is booked; that
  and the learned bias are the measurement's job) (break 2). It also caught a one-action credit-lag
  (the bridge's `eat` snapshot predated mineflayer's food-update packet), **fixed eat-local in
  `scripts/minecraft_bridge/index.js`**. This is COMPOSITION validation, not the measurement — R2
  stays PREMISE-NULL until a pre-registered, reviewed, provenance-stamped learned-bias run (see
  docs/experiments/r2_drive_premise_check.md). Not shipped in the wheel.

### Fixed
- **`NAc.credit_node` stored a `0.0` key for every node a PAIN was credited to.** Negative credit clamps to zero by design (bias only widens recognition), but the write path kept the key, so a node the agent had only ever been hurt at carried a phantom `reward_bias` entry: read as 0.0, decayed away on the next prune, and shipped in every bundle meanwhile. Exp 61's dry run 1 (2026-09-17) refused both donors on three such keys. A bias that clamps to zero is now removed, the meaning the decay prune already gave it below 0.001. No persisted format change (fewer keys; an older file's zero keys still load and are pruned on the first decay tick). One behaviour change beyond fewer keys, and it is corrective: in a hivemind merge a PRESENT 0.0 key was a zero vote that halved another donor's positive bias on the same node, while an absent key is no evidence — the positive bias now survives. The signed goal/cluster bias surfaces store a pain as a real negative value and never shared the wart. Regression guard: `tests/unit/test_nac.py` (`test_negative_credit_on_a_fresh_node_stores_no_key` and siblings) + the Exp 61 smoke's staged footprint.
- **`run_minecraft_aut` ran its loop at the default PLANNING autonomy level, under which no body affordance is ever executed.** PLANNING answers "requires human approval for all actions" to every body affordance and the non-interactive prompt rule still reports interactive, so a learned fear proposed `flee` on every tick and the executor never saw a call (Exp 60 diagnostic, 2026-09-16; no harness on this path had ever executed a body affordance — the always-allowed no-op head tools were the only exception). `_loop_kwargs` now hands the loop an AUTONOMOUS controller, as the orchestrator does for its sim AUTs. Known, unchanged: the loop's PLANNING "non-interactive auto-approve" branch is dead code (`should_prompt("plan_approval")` is unconditionally True), and the consecutive-same-tool cap (5 identical params) now applies to executed substrate proposals too — both filed as follow-ups in the simulation brief. Regression guard: `tests/unit/test_substrate_primary_wake.py::test_substrate_proposal_is_executed_on_the_harness_loop` (RED on the pre-fix runner).
- **Substrate-primary agent loop idled forever on a bridge that emits no text events.** The idle gate woke only on pending input/work, a sim percept (the Minecraft percept source's EVENT queue: chat/death), a carried percept, the first step, or an awaited LLM (the Minecraft harness path passes no LLM worker; the orchestrator does, where `_submitted_recently` wakes the loop by accident and masked this). A live bridge emitting state but no events left the loop at ONE substrate tick after step 0 (Exp 60 trials, 2026-09-16: 120 probe windows, one tick each); the fake bridge's periodic "wind shifts" event masked it offline. The substrate submit cadence is now a wake source in its own right (`_substrate_tick_due`, also the substrate branch's own predicate). On that harness path the per-tick NAc decay now runs at the 0.5 s cadence (before: only on step 0); the orchestrator path is unchanged. Regression guard `tests/unit/test_substrate_primary_wake.py` (fake bridge with `events=False`, verified RED on the pre-fix loop). `FakeBridgeServer(events=...)` added, default `False` (the live-faithful condition: the real bridge emits text events only on chat/death).

### Changed
- **A GAINED modality's geometry tag now carries the declared range VALUES (H2 of the set-point-aware-neutral review, Option A — gained spaces only).** The tag hashed sensor names, normalization mode, dimension and gain, never the ranges — but a range is part of the `v → contribution` map, so `saturation` `[0,10] → [0,20]` (#726) changed the space while the tag stayed identical: persisted world nodes silently pattern-completed across it and the committed L11 replay re-printed different numbers with no mechanism change. `encode_sensors` and the EC's D66 migrate half now derive their tag fields through ONE helper (`similarity/encoder.py::sensor_geometry_fields`, discharging the recorded two-sites obligation); under gain it adds `ranges` (float-normalised); ungained tags are byte-identical (H3 golden). Encoder provenance records `declared_ranges` (last-write, `declared_ranges_mixed` when a session changes them; the migrate half refuses a mixed or unrecorded gained record). Consequence: every persisted WORLD node written before this change reads as a stale geometry on next load — masked with the existing one-line warning, removed by `maxim substrate invalidate --session <ID> --modality world --drop-geometry <stale-tag> --apply` (the census without `--drop-geometry` names the tag — *corrected 2026-09-27: first given without its required arguments*; Minecraft sessions only; interoception/audio untouched). Red gate: `tests/unit/test_geometry_tag_ranges.py` (two range declarations → two tags + one mismatch warning; verified RED pre-change); golden world tag regenerated once for this field with every vector and ungained tag diffed identical. Residual (recorded trigger for widening): an ungained range re-declaration keeps the same hole. Ledger rows naming `SensorEncoder` discharged without re-stale (encode primitive byte-identical; no EARNED guard reuses persisted world substrate across the change).
- `simulation.minecraft_harness.run_minecraft_aut` / `_loop_kwargs` take an optional `substrate_telemetry` writer, forwarded only when given (the pinned kwargs are otherwise unchanged) — a harness can now see what the loop proposed per tick (Exp 60 chunk iii: 120 probe windows with zero executed actions and no telemetry to say why).
- `minecraft_player` body: `saturation` range `[0, 20]`, initial 10 (was `[0, 10]`, initial 5). Measured on the Exp 60 water classroom: the game never rests at 5 — a fed bot reads the bridge clamp 10 and a drained bot 0, both extremes, so the sensor carried a full-weight CONSTANT in every situation and lifted cos(shore, submerged) from the replayed 0.787 to 0.850 (> the 0.85 threshold). Rest is now the fed clamp at the midpoint; hunger drain descends loud (substrate-visible — saturation carries no drive, unlike `health`/`food`). Only this body declares saturation and no persisted substrate is re-encoded, but one committed record is re-measurable differently: `scripts/l11_real_trace_remeasure.py` re-reads body ranges, so the 2026-09-04 L11 re-measure now reads A4 0.0881/1.0/0.6852 (was 0.0566/0.9984/0.6309; same verdict; dated row in `docs/limits/l11_sensor_dilution.md`). Bridge fallback, the fake bridge, and rest fixtures moved to 10 accordingly.
- Minecraft backend forwards the bridge's success `detail` string as tool-output metadata (`metadata["detail"]`), so harnesses can record an actuator's own outcome claim beside the bridge truth they gate on (Exp 60 chunk i; previously dropped on success).
- **The substrate-primary drive prior now moves behaviour toward corrective affordances (1.3
  survival loop, R2 break 1).** R2 (docs/experiments/r2_drive_premise_check.md) found the
  intrinsic path dead: `_read_drive_states` emitted raw sensor values (largest when *satiated*)
  and the drive-affinity heuristic name-matched them onto passive `read_*` sensor tools, so a
  starving/hurt substrate-primary agent scored *reading its health* above *eating*. Fixed on two
  fronts: (1) a deficit now derives a normalized corrective **need** — `food→hunger`,
  `health→threat` (the fight/flight/freeze defensive repertoire), generalizing the former
  hardcoded `"cold"` sniff into `_DRIVE_CORRECTIVE_NEEDS` *without* touching the CC3-frozen
  `DriveSpec`; (2) passive `read_` tools accrue no drive relevance (a need is relieved by a
  corrective *action*, never by reading the sensor that measures it). Result: hungry/hurt → `eat`,
  satiated → rests. The **prior-only** R2 probe (which instruments the cold-start prior only)
  now selects corrective affordances — its verdict flips — but the **survival premise itself
  remains NULL**: breaks 2 (measured-relief credit so it *learns*, not just starts pointed right)
  and 3 (the world affording the acts) are still ahead, and the gated `r2_drive_premise.json`
  1.2 record stands unchanged. The interoceptive floor is flight/freeze/recover; FIGHT (attack)
  on a danger cue is the Phase-1b reflex, not this. Intensity math lives in
  `embodiment/sem.py::corrective_need_intensity` (isinstance-dispatched). LLM-free path only
  (`propose_via_substrate`); Exp 37/38 unaffected. Guard:
  `tests/unit/test_survival_drive_prior.py`.
- **Measured-relief credit for interoceptive world drives — unblocks a learnable want (1.3 survival
  loop, R2 break 2 of 3).** Break 1 made a hungry agent *start* pointed at `eat`, but `eat`'s
  `self_effect` targets a live-owned sensor, so its modeled credit was stripped
  (`drive_credit_withheld`) and no bias could form. Now `ModulatorAffordanceTool.execute` measures
  the affordance's DECLARED interoceptive world drives (`modality: world`) before the world action
  vs after the world syncs, and credits the *real* relief (`drive_comfort_progress`, replacing the
  modeled `+4`) on the interoception cluster. This unblocks the credit PATH; a *learned* want is a
  composition across breaks 2 + 3 plus a multi-trial run — not demonstrated here, and R2 stays
  PREMISE-NULL until break 3 (a world that affords the acts) lands. Correctness: only the
  *declared* drives are measured (so `move_to` isn't blamed for ambient food drain), and the
  channel is gated on the sensor's declared **modality**, not on backend reporting — so the
  exteroceptive azimuth path is byte-unchanged even when its motor backend abstains on a timeout
  (a two-lens review caught that this was a live regression in the first cut). Guard:
  `tests/unit/test_survival_learns_break2.py` (incl. the abstaining-backend regression).

## [1.2.1] - 2026-09-10 — "Spoken-code loop"

> **CORRECTION (2026-09-19, added with 1.3.0).** The headline below overclaims: 1.2.1 shipped the spoken-code pairing PIECES, not the composition. No shipped command wires the announcer, so `maxim serve` runs with pairing disabled (`/api/pair/*` → 409) and sign-in is still by token; pairing needs an embedder owning both the console and a live robot handle, and the audible sample-rate check on hardware is still owed. The text below is left as published. Full correction: the 1.3.0 CHANGELOG section and `docs/announcements/release_1_3_0.md`.

Completes the spoken-code device-pairing loop end to end and clears the 1.2.0 console
contract-lag. The pulse console UI shipped its 0.5.0 contract (maxim-pulse v0.3.0), so this
release vendors the matching bundle — the startup warning and the on-screen banner 1.2.0
carried are gone — and pairs it with the two pymaxim pieces the loop needs: the announcer
factory and the device speak sink. Infrastructure only, no behavioral claim.

### Added
- **Console UI re-vendored to contract 0.5.0 (from maxim-pulse v0.3.0).** The 1.2.0 wheel
  shipped the 0.4.0 bundle (pulse had no 0.5.0 yet), so the server's 0.5.0 contract logged a
  mismatch warning at startup and drew a banner on every screen. This release vendors the
  canonical v0.3.0 `console-dist` (contract 0.5.0), clearing both — and the spoken-code pairing
  UI (the A9.1 device sign-in screen) is now present.
- **`maxim.console.make_pairing_announcer` — a one-call announcer factory for the spoken-code
  pairing surface (A9.1).** `build_app(pairing_announcer=…)` takes a `(code: str) -> None`
  callable that speaks the pairing code aloud, but pymaxim shipped no ready one — so an embedder
  (e.g. the Reachy bootstrap) had to compose a TTS engine with the media loop's `speak` inside
  its own bootstrap, which is composition logic in the presentation layer (an ARCHITECTURE.md
  layer-ownership violation). The factory owns that composition in the library: pass it a TTS
  engine (`synthesize(text)` + optional `sample_rate`) and an audio sink (`speak(samples,
  sample_rate=…)`) and it returns the callable, wired in one line. Digit-by-digit default phrase
  for room clarity; sample rate defaults to the TTS engine's; runs on the console's daemon thread
  and never propagates — a failure is logged by exception TYPE only, and the code is never logged
  (A7). Import-light (stdlib only; TTS + sink injected), so `import maxim.console` stays
  FastAPI-free. Guard: `tests/unit/test_pairing_announcer.py`.
- **`maxim.utils.audio.make_device_speak_sink(mini)` + `push_audio_to_device(...)` — the single
  Reachy-speaker sink, reachable from a bare SDK handle.** The pairing announcer needs a `speak`
  sink *before any agent exists* (the owner signs in via spoken-code pairing before the
  SetupWizard runs), but the only sink was `MediaLoopMixin.speak`, which lives in the full
  embodied runtime. The device-speak body is now a standalone function needing only the SDK
  handle; `MediaLoopMixin.speak` calls it (one implementation), and an embedder wires
  `make_pairing_announcer(tts=TTSEngine(), speak=make_device_speak_sink(reachy_mini))` with no
  composition of its own. Construction is inert (closes over the handle only — offline-test
  safe). Guard: `tests/unit/test_device_speak_sink.py`.

### Fixed
- **Device audio was pushed as int16 into a float32 pipeline (silent noise).** `reachy_mini`'s
  `push_audio_sample` is typed `NDArray[float32]` and wraps `.tobytes()` with no conversion,
  while Piper TTS returns int16 — so pushing straight through reinterpreted the bytes as float32
  (garbage at half duration). `MediaLoopMixin.speak` did exactly this while its *local* fallback
  converted, so **embodied Piper speech on the Reachy speaker path was affected too**, not only
  the (new) pairing announce. The int16→float32 conversion now lives once in
  `utils.audio._to_device_float32`, applied on both the device and local paths. The A9.1 gate is
  that the owner *hears* the code, so this closes a silent security-property failure. (Sample-rate
  handling into the fixed-rate device pipeline is a separate question flagged for hardware
  verification — Piper is 22050 Hz and the SDK `push_audio_sample` takes no rate.)

## [1.2.0] - 2026-09-09 — "Oasis"

The substrate-sharing line. A taught want now transfers between genuinely independent
agents through a shipped P2P exchange, and the collective-learning scaling question is
answered with an honest qualification. **Exp 56 EARNED** — the 1.2 headline: agent A's
learned world-keyed operant bias, exported as a signed bundle and ingested into an
independent agent B, changes B's first-contact behaviour, needing the taught
representation (four-arm live campaign, n = 50/arm, all gates PASS). **Exp 57 PARTIAL** —
the dose-response scaling claim: pooling N independent partial learners lets each agent
reach criterion in fewer of its own trials as N grows (MONOTONICITY PASS, robust form),
but the pool spends more *total* experience than one agent given all of it
(NOT-JUST-MORE-DATA fail) — a per-participant win, not a total-sample free lunch; the
convex-combination merge cost is named as the 1.3 audit target. The Hivemind
P2P substrate exchange shipped end to end (Slices A–D: ed25519 bundle signing, the
authenticated HTTP endpoints, the `oasis`/`hive` CLIs + registry, and Queen-only consumer
trust); Queen-tier promotion is deliberately deferred with its blocker recorded. R1
(cross-layout) and R2 (drive premise) resolved as pre-registered offline structural nulls,
bounding the claims and scoping the 1.3 survival line. Gates 1/3/7/8 closed.

### Added
- **Direction-aware world sensors for the Minecraft bridge + the `minecraft_bench57`
  experiment body (Exp 57 apparatus).** The bridge (`scripts/minecraft_bridge/index.js`)
  now emits `offset_x`/`offset_z` — the bot's signed horizontal position from spawn (what
  the game already exposes; `distance_from_spawn` is their magnitude), additive so existing
  bodies ignore them. A new `bodies/minecraft_bench57` body gives Exp 57's dose-response
  ladder a direction-aware, offsets-only world channel so its four frozen contingency slots
  (which differ only in bearing and otherwise collapse to one cluster) separate robustly
  (real-encoder margin 0.478); Exp 56's `minecraft_bench` is untouched, and the opaque
  affordance/`d1` L12 controls are preserved. Experiment apparatus only — no runtime
  behavioral claim. Operators running the live bridge must redeploy it to emit the new
  sensors. Guards: `tests/unit/test_minecraft_bench57_body.py`, `test_exp57_harness.py`.
- **Consumer trust policy for pulled substrate (1.2 P2P Slice D).** Default trust is now
  **Queen-only**: `maxim hive pull` REFUSES a release that is not signed by a Queen key
  registered for that Oasis, and refuses the decay-exempt inherent ("safety floor") bias
  class, unless the operator opts in per Oasis with the new `maxim hive trust <name>`
  (`--allow-unsigned`, `--inherent`, `--trust-source ID`; opposing flags are mutually
  exclusive so a contradictory command errors rather than granting the looser setting).
  `--allow-unsigned` **disables signature verification** for that Oasis's release stream —
  it is not a subscription to the server's `experimental/` tier, which nothing in 1.2
  fetches. When an operator `--trust-source` allow-list is configured it becomes the V1
  `trusted_sources` set passed to ingest, so the refusal is enforced by the pipeline rather
  than only by the CLI. Policy lives on the `hive.json` entries, is assembled entirely over
  `ingest_bundle`'s shipped hooks (no new merge code), fails loud on a malformed value, and
  survives a re-`add` along with the Queen keys. **Makes the previously-unreachable inherent
  path reachable** under an explicit opt-in (`hive pull` never passed `--inherent-trust`, so a
  Queen release carrying inherent markers was refused outright — with the default it still
  is). Guards: `tests/unit/test_hive_cli.py` (`TestTrustPolicy`, `TestIngestArgvConstruction`,
  `TestMalformedPolicyFailsLoud`, `TestConflictingTrustFlags`),
  `tests/integration/test_hive_pull_e2e.py`.
  **Queen-tier promotion is deliberately NOT shipped** — its gauntlet battery cannot run
  (Gauntlet #3 does not exist and is scheduled later; Gauntlets #1/#2 cannot score a bundle),
  so the blocker and its prerequisites are recorded in `docs/plans/archive/hivemind_p2p_scope.md`
  rather than shipping a gate that cannot gate.
- **`maxim oasis` / `maxim hive` CLIs + static Oasis registry (1.2 P2P Slice C).** The
  operator-facing halves of the substrate exchange. `maxim oasis serve` starts the Slice-B
  endpoints by injecting an `OasisStore` into the leader proxy; `oasis publish <bundle>`
  adds a signed bundle to the Queen-tier release store (refuses unsigned); `oasis status`
  reports tier counts. `maxim hive add/remove/list` manage a JSON registry at
  `~/.config/maxim/hive.json` (name → URL + Queen public keys + subscribed domains;
  operator-explicit writes only, no secrets — Queen keys are public verification anchors);
  `hive pull --from <oasis>` fetches signed releases and ingests them by **delegating to the
  existing `substrate ingest` verb** (verification + the V1–V10 gauntlet + journal reused,
  not reimplemented), dry-run by default, `--apply` to write, refusing a release whose
  signer is not a registered Queen key for that Oasis; `hive contribute <bundle> --to
  <oasis>` pushes to the experimental tier. This wires the production caller
  (`oasis serve`) that makes Slice B non-dormant. Two-lens review folded a cross-confirmed
  BLOCKER (a release id from an untrusted Oasis was used as a filesystem path before the
  signature check — a traversal / arbitrary-write hole; ids are now validated to a bare
  sha256 digest at the client transport AND the pull loop) plus a fail-closed `oasis serve`
  (refuses a non-loopback bind without a bearer key unless `--insecure`), clean rc-2 on a
  malformed bundle, and a store-less-singleton guard. Guards: `tests/unit/test_hive_cli.py`
  (incl. the traversal + insecure-bind + malformed-bundle regressions),
  `tests/integration/test_hive_pull_e2e.py` (real served-Oasis pull dry-run/apply +
  untrusted-signer refusal + contribute).
- **Hivemind substrate HTTP exchange endpoints (1.2 P2P Slice B).** Three authenticated
  routes on the existing leader-proxy server let Oases share bundles: `GET
  /v1/substrate/releases` (Queen-tier release summaries), `GET /v1/substrate/bundle/<id>`
  (download a signed bundle), and `POST /v1/substrate/contribute` (submit a bundle to the
  experimental tier). The endpoints are inert until a leader is given an `OasisStore`
  (default: an authenticated 404 — no new *capability*, and nothing reachable without the
  bearer token), reusing the proxy's Bearer auth, per-IP rate limiting, and concurrency
  admission. A new `hivemind.store.OasisStore` keeps two disk tiers (`releases/` requires a
  signed manifest at the door; `experimental/` holds received contributions tagged with
  provenance and NEVER promotes on receipt — promotion is a separate gated Slice D
  operation), and serializes the accept path so concurrent contributions cannot lose an
  audit record. Client transport is `hivemind.substrate_client` (its own file per the
  typed-peer-transports rule, over `utils/http`). Adds the canonical
  `utils/atomic_io.atomic_write_bytes`. The production caller that injects a store
  (`maxim oasis serve`) is Slice C, so this surface ships **dormant** — the composition is
  proven end-to-end by the integration test, not yet wired into a running Oasis. Guards:
  `tests/unit/test_oasis_store.py` (incl. the concurrency + corrupt-log regressions),
  `tests/integration/test_oasis_exchange_e2e.py` (real client↔server↔store round-trip),
  `tests/unit/test_atomic_io.py`.
- **Hivemind bundle signing + verification (1.2 P2P Slice A).** `ed25519` release
  signatures via the new optional `[sign]` extra (`cryptography`): `maxim substrate export
  --sign` signs a bundle with a persisted key, `maxim substrate ingest --require-signed
  --trust-key <id>=<pubkey>` verifies it, and `maxim substrate keygen` prints the public
  key to share. Verification covers the signature-excluded manifest plus the raw slice
  bytes (length-prefixed), so a byte-tamper, wrong key, untrusted signer, or unknown
  algorithm is REFUSED (`IngestRefused(duty="signature")`, never admit-with-clamps).
  Unsigned bundles still ingest without `--require-signed` (the experimental tier); the
  base compose/ingest path never requires `cryptography`. Private keys are written 0600
  from fd creation via `atomic_write_secret`. Guard: `tests/unit/test_hivemind_signing.py`;
  `sharing_threat_model.md` §5 amendment 4 registers the duty.

### Fixed
- **Exp 56 harness — two live-only connection/timing races that crashed the first
  campaign ~88% in** (both surfaced by live validation against a real Paper server, neither
  by the mock). (1) *Connect race:* the bridge serves one client and frees its slot on an
  async close event, so the campaign's per-session client churn could be rejected `bridge
  busy: one client at a time`; `MinecraftClient.connect(confirm_timeout_s=, retries=)` now
  waits for the first world snapshot as proof of acceptance and retries a rejection
  (legacy no-arg callers unchanged). (2) *Teleport-vs-snapshot race:* a blind `sleep(settle)
  → read` could read the stale rest position before the RCON `/tp` propagated into the
  bridge's ~500 ms snapshot; `settle_until_reflected` now polls `sync_world` until the
  measured world reflects the commanded anchor (S3 still raises if it never does). The
  `ScriptedBridgeServer` mock is made one-client-faithful (the property whose absence hid
  the first race) with a `one_client=False` opt-out for the concurrent-donor science tests.
  Guards: `test_minecraft_seam.py::TestConnectConfirmRetry`,
  `test_exp56_harness.py::TestScriptedBridgeOneClient`. Validated live: a 4-pair campaign
  (16 rows, ~44 client cycles at 0.3 s settle) ran clean with the correct four-arm shape
  (taught 4/4 bias-decisive, all controls at floor).

### Changed
- **Exp 56 apparatus per prereg amendment 2** (live-shakedown findings, measured on a
  real Paper server + bridge): `bodies/minecraft_bench` drops `light_level` (dead on the
  live bridge — 0.0 everywhere, a rest-at-extreme sensor drowning the signature); the
  frozen contingency slots move far + high, into the A4 gain's pass band
  (cos(rest, situation) 0.9997 → 0.19 measured through the shipped encode path; the
  live Phase-0 shakedown then passed all five checks). Plus the world-setup tooling:
  `scripts/exp56/setup_world.py` (Paper download via the Fill v3 API with sha256
  verification, EULA-gated; RCON `prepare`/`verify` building the frozen slots with
  forceload) and the operator runbook `scripts/exp56/README.md`.

### Added
- **The Exp 56 four-arm benchmark harness** (the frozen prereg's sign-off item 2):
  `bodies/minecraft_bench{,_satiated}` (opaque affordance/drive names per L12, a
  six-sensor world channel per L11's budget, the satiated twin keeping the SAME entity
  name), `scripts/exp56/` (the teacher via `credit_operant_reward` on the world channel —
  Exp 52's mechanism; the balanced donor schedule that makes causal-link transfer
  preference-neutral by construction; the per-pair opaque-name→bridge-action translating
  client; the frozen ε-greedy probe selector with decision-provenance capture via a
  `sim_logger` sink; RCON world control; the deterministic `ScriptedBridgeServer` for
  `--mock` smokes — never confirmatory), `scripts/analyze_exp56.py` (frozen v1 gates,
  Wilson intervals, mock/dirty-row verdict refusals, the L2 seed-invariance gate, the
  per-variant `--assert-noop-fails` kit per prereg amendment 1), and
  `simulation/minecraft_harness.py::build_minecraft_aut` gaining defaulted `entity_ref=`/
  `client=` (every existing caller byte-identical) so the canonical assembly stays in one
  place. Guards: `tests/unit/test_exp56_harness.py` (19 tests incl. the reduced
  end-to-end chain: teacher-taught donor → real CLI export → real CLI ingest → probe →
  bias-decisive first contact, with the satiated zero-credit mechanism check and its
  taught anti-vacuity twin).

### Fixed
- **D79 — the takes-but-does-not-stash class at the executor seam, fixed structurally**
  (`Executor._entity_map` was never assigned anywhere; `build_executor` took `entity_map`
  and `cerebellum` and threaded them to initial tool generation only, so Mechanism-B
  acquisition was a silent no-op through the canonical builder). Fix per the counting
  rule: the collaborators are declared `Executor` constructor fields and ONE seam —
  `Executor.generate_entity_tools` — serves both bootstrap generation and acquisition
  regeneration, so a forgotten collaborator is now a one-line seam change, not a per-site
  silent no-op (the class that produced D77's dead `self_effect` and this). Scope: the
  acquisition half stays dormant until a production caller supplies `entity_map=` — filed
  as D86, deliberately held to the Slice-1 window (it changes sim-apparatus behavior).
  Guards verified red pre-fix: `tests/unit/test_build_executor.py::TestD79GenerationCollaborators`.

### Added
- **The Oasis ingestion adapter (1.2 build, first piece): `maxim substrate ingest` +
  `hivemind/ingest.py`.** Implements the frozen receiver validation contract
  (`docs/plans/sharing_threat_model.md` §5, duties V1–V10) as one callable pipeline —
  front-door contributor trust with a payload provenance sweep + receiver stamping (V1),
  numeric bounds with NaN/Infinity refusal at parse time, count/confidence caps and list
  truncation below the merge's eviction windows (V2), strict geometry with admission-level
  refusal of unstamped foreign nodes + dims re-measure (V3, `--allow-unstamped-geometry` as
  the explicit legacy override), receiver-side re-run of the identity quarantine and content
  scrub (V4), receiver-stamped attribution (V5), uncompressed-size resource caps from the ZIP
  central directory (V6), declared-slices-only reads (V7), an ingestion journal with digest
  dedup and contributor tombstones (V8, `substrate_ingest_journal.json`; the tombstone
  operator surface — the distrust/prune flow — is declared follow-up work), id/domain hygiene
  incl. row N's stamping-half close-out (V9), and capability-map shape-only handling (V10).
  Design record: `docs/plans/archive/oasis_ingestion_contract.md`. Guard battery:
  `tests/unit/test_hivemind_ingest.py` (one refusing/clamping test per attack-matrix row) +
  `tests/integration/test_oasis_ingest_e2e.py` (the taught seed-43 archive composed via the
  real CLI export and ingested into a fresh `create.agent()` receiver).
- **Tighten-only merge for negative valence (1.2 poison-resistance slice, roadmap-decided
  seam).** A post-fold clamp inside `substrate_merge` (`tighten_negative_biases`): a bias the
  receiver held at a negative value may deepen but is never raised toward zero by an import —
  closing the `_merge_mean_clamped` annihilation hole (a +0.9 donor no longer erases a −0.9
  learned aversion). Sign-scoped: positive folds are byte-untouched, guarded BY EXECUTION
  against the real taught seed-43 archive (`test_hivemind_merge.py::TestTightenOnlyClampSeam`).
- **The inherent bias class (semantics only; Queen distribution and Gauntlet #3 ride
  Slice 1).** `inherent_bias_keys` on the NAc state: decay-exempt in
  `decay_cluster_reward_biases` (no decay, no pruning — with the anti-vacuity twin guard),
  transported through `nac_merge`/`rekey_nac_state`/the bundle scrub, and admitted at
  ingestion ONLY from Queen-attested contributors (`--inherent-trust`); a non-Queen bundle
  shipping the class is refused whole (privilege-escalation guard). `NAc.mark_inherent_bias`
  is a curation-only surface with a zero-production-caller grep guard
  (`tests/unit/test_inherent_bias_class.py`).
- **`create.agent()` is now actually fresh (D28, 1.2 gate 8(c)).** `_create_memory_hub`
  restored SCN from disk whenever `scn.json` existed — regardless of `auto_load` — so a
  documented-fresh agent inherited the previous session's temporal state, and only SCN. The
  restore is now gated on `auto_load` like every other subsystem; the persistence path stays
  bound, so a fresh agent still saves its temporal state at session end (write-but-don't-read).
  The old blast-radius guard, which pinned the defect, is reworked: the fresh path must read
  NOTHING. Unblocks drafting the Oasis ingestion contract (what a bundle merges INTO is now
  well-defined).
- **Committed-evidence writes from `scripts/` are opt-in (D27, 1.2 gate 8(a)).** Seven
  measurement harnesses wrote `docs/experiments/results/*.json` (and paired committed `.md`
  reports) as a side effect of running — the D25 failure class on the scripts surface. All
  seven now route through the new `scripts/_provenance.py::evidence_out_paths`: without
  `--write-experiment-results` the write redirects to a temp dir with a loud notice; with it,
  a dirty tree refuses unless `--allow-dirty`. `require_semantic_encoder` wired into the three
  LinguisticEncoder measurement entry points (the "~18" figure triaged: 12 were SensorEncoder
  sites whose hash-basis embedding is the design). Guarded by a `scripts/`-wide results-tree
  scan + a LinguisticEncoder accounting scan in `test_evidence_write_policy.py`.
- **`hivemind/` is now mypy-clean and in the CI mypy step (1.2 gate 8).** The bundle format
  is a wire boundary and 1.2 rewrites its merge path — that is where typing pays. Ten errors
  fixed en route, the headline being `merge-nac`'s `_read_dict_or_none` returning an int `2`
  sentinel INSIDE a `dict | None` union (replaced with a typed `_MergeInputError` — a sentinel
  sharing a union with real data is exactly the shape a checker exists to forbid); plus a
  variable-rebinding union in `_merge_link_lists` and an unnarrowed `ec_payload` write in
  `substrate invalidate`. No behavior change; the rc=2 CLI contract is unchanged.
- **D8 separated from recall (1.2 gate 3 closed).** The pre-registered measurement returned
  `separate-required` (churn 0/48 but min per-node cosine 0.9521 < the frozen 0.98 bound over
  one session-scale recall workload, plus +192 member counts — query traffic buying merge
  evidence weight). New `EC.pattern_complete_readonly`: same scan, threshold semantics,
  geometry mask and return contract as `pattern_complete_or_separate`, structurally incapable
  of writing (no centroid update, no count increment, no first-touch geometry stamp — stamping
  is a write). `bio_enrichment`'s recall path — the single production recall caller — now
  routes through it; the mutating method is the ENCODE path by declared invariant (bio-memory
  brief). Guard: `tests/unit/test_ec_readonly_recall.py` (bit-identical store under repeated
  recall, mutating-path anti-vacuity arm, spied caller test).
- **Gate 1 migrate half — `maxim substrate invalidate`.** 1.1.3 shipped only the reject half of
  "reject or migrate incompatible state" (geometry-masked scans + a deduped warning); stale
  nodes just sat dead, and 1.1.4's A4 moved the world geometry tag, making the case live. EC
  stores centroids, not raw readings, so migration for sensor substrate is loud
  **invalidation**: the new verb drops nodes by NAMED stale geometry (a census prints when no
  geometry is named; unstamped nodes are a separate permissive class and untouchable), prunes
  the NAc biases keyed on the removed cluster ids in the same operation
  (`hivemind/merge.py::prune_nac_cluster_biases` — all three surfaces: `cluster_reward_bias`,
  `cluster_reward_source`, `reward_bias`; else the operation mints permanently dangling biases,
  the D2 shape), and records everything removed verbatim in a tombstone sidecar
  (`aut_ec.invalidated.<utc>.json`). Dry-run by default; `--apply` writes tombstone-first.
- **Gate 7 callers — typed bundles now have a real composer and a real refusing receiver.**
  The 1.1.3 gate-7 ship was format capacity with zero production callers: no composer passed
  `body_ref`/`affordance_namespace`/`capability_map` (every real bundle shipped
  `BundleBodyUnverifiable`-shaped) and nothing outside tests called
  `assert_bundle_body_compatible`. Now `maxim substrate export` takes `--body-ref` /
  `--affordance-namespace` / `--body-yaml` — the latter derives `capability_map` via the new
  `embodiment/tool_bridge.py::derive_capability_map`, which runs the REAL tool-naming path
  (`generate_tools_for_entity`, collision resolution included) instead of re-implementing it —
  and `maxim substrate import` takes `--receiver-body` (+ `--allow-unverified-body`), refusing a
  cross-body or undeclared bundle before anything is written. Roadmap gate 7 and the Oasis case
  study §1 are reconciled to the same decided record in the same PR
  (d43_merge_correctness.md §5a stays the costing record).
- **Prompt-budget knobs (sandbox plan P21):** `llm.max_response_tokens` (env
  `MAXIM_LLM_MAX_RESPONSE_TOKENS`) overrides the agent loop's per-call `max_tokens` AND the
  budgeter's response reserve in one place (unset = the mode's own value, 512 for the loop's
  ModeInfo; it governs the loop's `ModeInfo` path only — the router's direct `_complete_text`
  callers keep reading the legacy `MAXIM_LLM_MAX_TOKENS` / `LLMConfig.max_tokens`);
  `llm.deliberation_max_cycles` (env `MAXIM_LLM_DELIBERATION_MAX_CYCLES`) caps the PFC
  multi-cycle deliberation, previously hard-coded 3-in-sim / 2-live — `1` makes every turn a
  single LLM call. Both additive-optional on `LLMConfigSection` (no `_format_version` bump);
  read once when a loop starts by `agent_loop.resolve_llm_loop_overrides` (the console runs
  one loop per handle for the life of the process, so `maxim serve` needs a restart to pick up
  a change — same as `tools.allow`/`tools.deny`); a non-positive value is the loader's
  `ConfigurationError` (env at resolve time, config.json at load); a reserve at or above
  `llm.n_ctx` logs a WARNING because it collapses the prompt budget to zero.
- `Executor.permits(tool_name)` — the public read of the dispatch permission gate, so a
  prompt roster can ask "would this run?" before advertising a tool.

- **Spoken-code pairing (console hardening A9.1; contract 0.4.0 → 0.5.0, additive).** Pulse's
  wiring surfaced the vendor fact that kills A9's dashboard-link premise on the real robot
  (the Pollen daemon regexes `custom_app_url` out of `main.py` at LIST time — a boot-minted
  token cannot ride the ⚙️ link). New consumer sign-in path: tokenless `POST
  /api/pair/request` makes the robot ANNOUNCE a 6-digit code (secrets-random, single active,
  120 s TTL, never returned or logged — A7 applies to the code); `POST /api/pair/claim`
  exchanges it for the console token (constant-time, single use, 5 attempts burn it, 10 s
  min announce interval). Embedder-gated via keyword-only `build_app(pairing_announcer=…)`:
  every plain `maxim serve` refuses 409 on both endpoints — no new unauthenticated path in
  the default posture; refused under sandbox. `HelloResponse.pairing` advertises it
  (defaulted — 0.4.0 clients never notice). `device_console_handoff` +
  `extra_trusted_origins` stay correct and wired; the seam docstring records the amendment.
### Fixed
- **The cacheable prompt prefix died at every encounter boundary (bugs ledger D80).** The
  scene-roster `tools` section is stable only within a narrative PHASE (a DM campaign's
  `choose` description carries the current options), yet it sat SECOND in the stable prefix,
  ahead of ~2.5k tokens of never-changing guidance — a prefix cache is invalidated from the
  first differing byte, so Phase 0 of the sandbox plan measured 559 of 3,450 cacheable tokens
  surviving an encounter change. `PromptBudgeter.add(..., phase_scoped=True)` now marks such
  sections and `build_segmented` emits every phase-scoped section AFTER every session-stable
  one (`_emit_stable`); the builder tags the unfiltered `tools` manifest. The byte-stability
  invariant is unchanged — this is the ORDER inside the stable segment, and it is an
  improvement, not a guarantee: the head still changes with processing state (sleep/awake),
  autonomy level and mode (all in `identity`), and the roster tail changes whenever a Wire 1 /
  Wire 3 phrase is spliced into a tool description, not only at encounter boundaries.
- **~600 tokens of file/glob guidance per call for agents with no file tools (D81).** The
  workspace reminder was unconditional inside `build_coding_context` and the glob guide fired
  on the word "pattern", so an arena narration ("study his patterns") bought an embodied AUT
  the `FILE WORKSPACE REMINDER` + `GLOB PATTERN GUIDE` blocks every turn; the CWD manifest
  (a per-turn tree re-scan, and a dynamic-section invalidator) shipped to the same agents.
  Both now gate on `prompt_builder.has_file_tools(request)` — the roster carries a file tool
  (`read_file`/`write_file`/`edit_file`/`list_directory`/`glob`/`search_code`/`execute_file`)
  or the guidance is not composed.
- **Denied tools were still advertised (D82).** `tools.allow`/`tools.deny` gated at dispatch
  only, so a sandboxed console agent's prompt kept listing every registered tool and the
  model spent turns choosing ones that could only answer with a denial. The agent loop now
  filters the roster through `executor.permits` after the SEM union and the Wire 3 filter,
  before the descriptions are collected, and the passive-mode relevance-filter path
  intersects the learned index's answer with that roster — the model sees only what it may
  call.

### Changed
- `run_agentic_loop` tightened 3495 → 3488 in `function_length_baseline.json`: the prompt
  tool-description collection moved to the module-level `_describe_tools_for_prompt`.
## [1.1.4] - 2026-09-05 — "The world seam"

### Added
- **1.1.4/L11 data — the pre-registered re-measure ran (live Paper 1.16.5, N=16 world
  sensors): verdict `mitigation-confirmed`, NOT retired-eligible.** A0 (the shipped limit)
  is fully blind on real event data (separation 0.0, one cluster); A4 separates (0.0566,
  3 clusters, stability 0.9984) — real but far under the 0.70 retirement bar, so L11 stays
  ACTIVE with A4 as partial mitigation. Every S3 apparatus floor cleared (1,070 deduped
  snapshots, 159 resolved onsets of 3 kinds, 642 quiet pairs). Trace + verdict committed
  under `docs/experiments/data/`; verdict computed by the frozen protocol's own decision
  function, not post-hoc.
- **Console device handoff (hardening decision A9)** — the seam that puts the Reachy
  on-device console within reach of its owner: `console/server.py::device_console_handoff(host,
  port)` mints-or-reuses the standard `console_token` (same file, same rotation story) and
  returns a `ConsoleHandoff` whose `/#token=` fragment URL is made for Pollen's
  `custom_app_url` dashboard link (redacting `repr`, A7 — the token never reaches a log
  line), and `build_app` gained keyword-only `extra_trusted_origins=` so an embedder binding
  a LAN interface admits its own advertised origin to the browser-relay trust guard (loud
  canonicalization; bearer auth unaffected; wire contract unmoved — 0.4.0 stands).
- `console/ui_bundle.py::check_ui_contract` now WARNs when a servable bundle carries no
  `maxim-ui.json` — post pulse `console-auth-040` every build stamps one, so absence is a
  build-path bug, not "normal" (docstrings rewritten to match).
- **1.1.4/L11 — Minecraft-scale body + the frozen L11 re-measure protocol**: the player body
  grows 6 → 16 `modality: world` sensors (past L11's ~12 safe band) with ranges RE-CENTERED
  so resting values sit at the A4 neutral — rest-at-extreme ranges were measured
  structurally blind pre-freeze (event cos 0.926 vs 0.747 re-centered); the JS bridge and
  `FakeBridgeServer` emit every sensor, lockstep test-pinned. The re-measure protocol is
  pre-registered and lint-governed (`docs/experiments/protocols/
  l11_remeasure_preregistration.md` + `scripts/l11_real_trace_remeasure.py`): both-arms-at-
  zero is "refuted-blind" never confirmed, onsets pair strictly-after event ts, S3 refusals
  on resolved-onset/pair counts, quiet pairs delta-bounded. Capture + analyze follow as a
  data PR. CI smoke widened to 60 steps (the gained N=16 fake concentrates to ~4 clusters).
- **1.1.4 PR 4 — the two-AUT-one-world harness; THE 1.1.4 SHIP GATE, green and non-vacuous
  in CI**: `simulation/minecraft_harness.py` (per-AUT assembly on the canonical builders,
  staleness-gated sensor pump, deterministic `FakeBridgeServer`, non-vacuous smoke verdict) +
  `scripts/minecraft_two_aut.py`. The reduced end-to-end smoke runs two full
  `run_agentic_loop` AUTs (substrate-primary — the A4-gained world channel IS the
  action-selection input) against one fake world in the FAST test lane. The gate
  (`verdict_is_green`, one shared function) requires a LIVE world feed (writes > 0),
  change-driven world EC nodes (≥ 2), persistence through the close, and a runtime
  close-flavor discriminator observing that `on_session_end` — not the lightweight closer,
  which also writes ec.json — actually ran; a dead-feed negative control pins the vacuity
  mode the review round demonstrated.
  Fixed: **D77** (acquisition regenerated item tools without `embodiment=`, killing
  self_effect) and **D78** (EntityMap treated re-registration of the same entity as a name
  collision, evicting the name key and silently no-opping later name-based resolution —
  the two holes stacked on the same pickup path).
- **1.1.4 PR 3 — the Minecraft bridge seam**: `simulation/minecraft.py` (NDJSON-over-TCP
  `MinecraftClient` with an injectable transport, per-tick state buffering, bounded event
  queue; `MinecraftPerceptSource` on the frozen CC8 protocol, text-shaped percepts) +
  `embodiment/backends/minecraft.py` (`MinecraftWorldBackend` on the Reachy contract:
  attach_backends factory through `build_executor(modulator_factory=)`, unconfirmed actions
  are REAL failures, world-owned sensors written only from measured game snapshots via
  `world_set_axis`) + `bodies/minecraft_player.yaml` (the first `modality: world` body —
  world-truth health/food drives with zero drift) + the dev-side Mineflayer process
  (`scripts/minecraft_bridge/`, not packaged, not CI-run). D67 RESOLVED: `minecraft_bread`
  implements finite portions via a defaulted `target` param + `target_effect` (zero new
  mechanism); `cradle_food` corrected to unlimited-by-design.
- **1.1.4 PR 2 — `modality:` sensor declarations + the world channel + its re-baseline**:
  a body sensor can declare its substrate channel (`modality: world|audio` in the YAML →
  `reading_schema`); the `world` ModalityChannel is purely declaration-driven (inert for every
  existing body — swept), and declared `audio` sensors join the legacy tuple without a code
  change, closing `_EXTEROCEPTIVE_ROOT_SENSORS`'s own comment's wish. The selection-dynamics
  re-baseline is measured, not assumed (`scripts/selection_dynamics_rebaseline.py`): the third
  channel widens the summed cluster term ±2 → ±3 and flips 38% of synthetic recommendations
  while the 0.3 gate-pass rate moves 0.83 → 0.86; `min_confidence` stays 0.3 for 1.1.4 with the
  record as 1.2's calibration reference. Fixed: `drive: null` on a modulator sub-sensor
  crashed the body parser (the extends-child drive-removal idiom, sub-sensor edition).
- **Console sandbox mode + the three config keys a hosted, single-visitor Console needs**
  (sandbox-launch blockers; the plan is maxim-web `docs/plans/sandbox.md`). `maxim serve` stays
  127.0.0.1-only and unauthenticated — the proxy in front owns the edge — and gains the config keys
  `console.sandbox` / `console.allowed_origins` / `console.max_input_chars` (env forms
  `MAXIM_CONSOLE_SANDBOX`, `MAXIM_CONSOLE_ALLOWED_ORIGINS`, `MAXIM_CONSOLE_MAX_INPUT_CHARS`, resolved
  by the loader like every console setting and read ONCE at `build_app` onto `app.state.sandbox`).
  Under sandbox mode `POST /api/probe` with a `url` (server-side request forgery with a caller-chosen
  bearer), `POST /api/setup/mesh` (persistently repoints the LLM lane) and `GET /api/diagnose`
  (renders resolved config) answer 403; `/ws` upgrades are refused before `accept()` unless the
  Origin is listed (an empty list is a loud `ConfigurationError`, not a silent lock-out);
  `RunRequest.input` is capped (default 16000); `/api/identity` reports the closed seams `live=False`
  (value-level; both are half-closed — the provider probe and cloud setup stay open for the wizard).
  Not a wire change — the OpenAPI snapshot is byte-identical. `console.agent_id` /
  `MAXIM_CONSOLE_AGENT_ID` picks which `agents/<id>/` home the console fronts (resolved lazily so
  `get_recall` and the handle read the SAME home; validated by the loader's `coerce_agent_id`, so
  `maxim config set`, env and serve start all refuse `sim_aut` and non-segment ids). `tools.allow` /
  `tools.deny` (`MAXIM_TOOLS_ALLOW` / `MAXIM_TOOLS_DENY`) are a hard allow/deny list for the console
  agent (`MaximHandle`; the CLI and `api.run` agents do not read it yet), armed on the Executor
  through `AgentConfig.permissions`, judged on the CANONICAL tool name after alias resolution (deny
  still applies to the alias source), with `kind:<Tool.kind>` selectors so generated SEM affordance
  tools can be admitted as a class; because a campaign adopts the handle's instance, the list governs
  that agent during an Adventure too — a Talk-shaped list refuses every campaign tool, so an
  Adventure needs at least `respond,speak,say,think,examine,choose,memory_recall,kind:sem-modulator-derived`.
  A blank env list (`" , "`) is UNSET, not deny-everything. `build_executor(permissions=)` is now a
  REQUIRED keyword (the `pain_bus=` precedent), and `maxim.create.agent(tool_whitelist=…)` raises
  instead of writing a field nothing enforces — `create_agent` builds no Executor. Filesystem tools
  resolve RELATIVE paths against their containment root (`allowed_dirs[0]`) instead of the process
  CWD, so the `.maxim_workspace/…` idiom the mode prompts teach keeps working when the tools are
  scoped away from the CWD. `MaximHandle.stop()` takes both bounded waits (`campaign_wait_s`,
  `talk_join_s`) and the lifespan's drain-and-stop is the module-level `_drain_and_stop_handle`, so a
  caller with its own deadline can shorten them; when `home=` is given the talk workspace now lives
  under that home. `git_diff` and `run_tests` gained the same opt-in gate as `bash`
  (`MAXIM_ALLOW_GIT_DIFF`, `MAXIM_ALLOW_RUN_TESTS`) — this affects the CLI agent too; the sim
  orchestrator arms only `bash` for the throwaway AUT, since its registry deregisters the other two.
- **1.1.4 PR 1 — the vectorized exact scan + A4 nonlinear gain (world-only)**:
  `pattern_complete_or_separate` now scans through `ec.py::_ModalityMatrix` — the same cosine
  as one numpy matrix–vector product per (modality, dim) slice, the measured remedy for PR 0's
  index-prerequisite verdict; the pre-vectorization loop is kept as the equivalence-test
  reference (`tests/unit/test_ec_vectorized_scan.py`, randomized-operation decision
  equivalence). The A4 gain lands in `_sensor_embed` behind
  `SensorEncoderConfig.gain_modalities = {"world"}` at the unchanged 0.85 threshold —
  membership measured, not assumed: interoception stays ungained (bake-off at N=6: A4
  stability collapses 0.97 → 0.62 and loses to A1 — the re-stale cost of a geometry change
  buys an unvalidated small-N benefit), audio stays ungained (place-code jitter-stability
  degrades 1.000 → 0.957; a gained raw azimuth deletes the centered cluster). Ungained modalities are
  byte-identical to pre-A4, geometry tags pinned — no EARNED row re-stales. A gained body at
  rest embeds to the zero vector and encodes nothing (plan decision D2). The gained path has
  no production caller until the world channel lands (PR 2) — stated in the plan, not
  discovered later.
- **1.1.4 PR 0 — the A4 scan-cost prerequisite, measured before shipping** (`scripts/ec_scan_cost.py`
  + `docs/experiments/data/ec_scan_cost_2026-09-03.json`): per-encode cost of the exact
  `pattern_complete_or_separate` scan at the A4 gain's ~120× cluster-allocation rate, mixed-modality
  store (production shares one EC across channels), metric/horizon/decision-rule frozen in the
  docstring before the run. Kickoff plan: `docs/plans/archive/world_seam_1_1_4.md`.

### Security
- **Console bearer auth — always on, fail-closed** (tunnel-hardening PR 2, decisions A1–A8 of
  `docs/plans/deferred/console_tunnel_hardening.md`): every `/api/*` route, `/docs`, `/openapi.json` and
  `/ws` on `maxim serve` now require the console token — an `mxc_`-prefixed 256-bit secret in
  its own 0600 file (`~/.config/maxim/console_token`, distinct from the mesh key), printed at
  serve start as a `#token=` fragment URL and managed via `maxim serve --show-token` /
  `--rotate-token` (disk tokens are re-read per request, so rotation logs every device out with
  no restart). A missing token refuses everything — the console can fail closed but never open.
  Browser `/ws` clients carry the token as the `maxim.bearer.<token>` subprotocol beside
  `maxim-console-v1`, validated before accept; query-param tokens are refused by omission.
  Enforcement is one pure-ASGI middleware covering http + websocket scopes (Host → auth →
  Origin/Content-Type); the trust guard stays as defense in depth. Exempt: the static UI shell
  and the new unauthenticated `GET /api/hello` (`{contract_version, auth}`) for skew detection
  and login screens. Sandbox mode stays engine-authless — the proxy owns that edge.
  `CONSOLE_CONTRACT_VERSION` 0.3.0 → 0.4.0 (bearer securityScheme + 401 shape in OpenAPI;
  pulse regen via `gen:facade`); authenticate once per device — no expiry, rotation is the
  revocation story.
- **Console trust guard — Host (DNS-rebinding) + Origin (CSRF) browser-relay protection on
  `maxim serve`, always on** (`console/server.py`): every request's Host must be loopback or a
  host of `console.allowed_origins`; state-changing requests and `/ws` upgrades that carry a
  browser Origin must carry a loopback or listed one. Before this, any page in the operator's
  browser could fire cross-origin "simple" POSTs at `/api/run`, `/api/setup/*` and `/api/probe`
  (Starlette parses JSON bodies regardless of Content-Type, so no preflight applied), and a DNS
  name re-resolving to 127.0.0.1 could read `/api/recall`/`/api/diagnose` past same-origin.
  Origin-less clients (CLI, native) are unaffected — this is browser-relay protection, not
  authentication. `console.allowed_origins` graduates from a sandbox-only knob to the general
  trusted-origins list. Behavior change: an untrusted-origin browser page can no longer attach
  to `/ws` even outside sandbox mode. First rung of
  `docs/plans/deferred/console_tunnel_hardening.md` (2026-09-03 console security audit; bearer auth,
  admission control, and the pre-GA authorization pass are the ladder's next PRs).
  Two-lens review fold: origin entries canonicalize loudly at `build_app` (malformed entry =
  `ConfigurationError`; default ports dropped so `https://x:443` matches the `https://x`
  browsers send); the `testserver` Host allowance is pytest-scoped, never in production;
  state-changing requests additionally require `Content-Type: application/json` (HTML forms
  cannot send it, and a cross-origin fetch() that does triggers a preflight the console never
  answers).

### Fixed
- `maxim serve` banner prints now flush: under a redirected stdout (log file, launchd, the
  Reachy app runner) block buffering held the `#token=` sign-in URL until process exit while
  uvicorn's stderr appeared immediately. The token stays on stdout by design (A7: the banner
  is the deliberate handoff; a logger is not); the guard test hard-exits the child
  (`os._exit`) so an unflushed banner cannot be rescued by exit-time flushing.
- `config_writer._write_secret_ref` docstring no longer claims `atomic_write_secret` inherits
  the umask on fresh files — stale since the #613 review fold made fresh secrets 0600 from fd
  creation (`initial_mode`); the local umask+chmod is marked as predating belt-and-suspenders
  with a do-not-copy note. Comment-only, recovered from an orphaned post-merge commit (#614).
- **D76 — declared affordance param defaults now actually apply at execute time** (previously
  schema decoration the LLM was shown and `execute` never honored; found via minecraft_bread's
  defaulted `target`; absent/None/"" all take the default, 0/False preserved).
- **Designed rest vs failure at the substrate channel WARNING**: a gained body resting at
  neutral (D2) now logs at debug via `SensorEncoder.last_encode_was_designed_rest`; the
  per-channel no-cluster WARNING survives for genuine encode failures.
- **D69 — `MAXIM_DATA_HOME` was defeated by two import-time `Path.home()` paths and three CWD-relative
  sim writes.** `utils/last_run.py` and `cloud_dispatch.load_cost_config` (which shadowed the
  resolver `CostTrackerConfig.__post_init__` already had) now go through `utils/paths`; the
  orchestrator's `data/sim_sandbox` tmpdir + trace + telemetry block is the module-level
  `_prepare_sim_workspace` under `<data_home>/sim_sandbox/` (as `interactive.py` already did), and the
  dead `data/agents/MaximAgent/runtime` mkdir is gone. Still CWD-relative, out of scope: the agent
  loop's `state_<run_id>.json` (D15) and `cli.py`'s scenario `--home-dir` default.
- **D70 — the console handle's filesystem tools covered the SERVER'S CWD, and the registry builder
  scaffolded `.maxim_workspace/` into it on the first Talk request.** `MaximHandle` now passes
  `allowed_dirs_override=[<agent home>/workspace]` (the talk loop's `FileSystemEnv` root), and
  `build_tool_registry` scaffolds under the containment root instead of the CWD whenever an override
  is given.
- **D71 — `maxim doctor` / `GET /api/diagnose` echoed inline API keys.** `check_resolved_config`
  rendered every resolved value verbatim, and `lanes.*.remote_api_key_ref` from env legitimately
  holds inline material — so it printed the key in the row, in the env-shadows-config row and in the
  copy-paste `fix`; `check_api_key` and `check_peer_key_set` printed truncated keys. Secret-suffixed
  fields now render references or `<redacted>` (the marker `decision_log` uses); both key rows report
  existence only; `SetupResult.detail` no longer names the secret path.
- **D72 — `ALWAYS_ALLOWED_TOOLS` out-ranked a hard forbid; `git_diff` / `run_tests` were ungated
  subprocess primitives.** `can_execute_action` checked the always-allowed shortcut before
  `SafetyConstraints`, so Talk's derived forbid never stopped `search_code` / `git_diff`; `git_diff`
  built argv from model strings with no containment (`--output=` is a write). Constraints now run
  first; `git_diff` refuses `-`-prefixed args and passes `--end-of-options`; both tools are opt-in;
  the fear gate classifies them as shell. Pending (ledger D75): the gates are process-env reads, so
  each new gated tool is another `setdefault` site — a per-registry policy is the root fix.
- **D73 — console agents ran with no tool gate and `AgentConfig.tool_whitelist` was a silent
  no-op.** `AgentPermissions` + the Executor check existed but the factory never passed
  `permissions=`; `tool_whitelist` was written to an attribute nothing read. The factory arms
  `config.permissions` in `create_full_agent`; `tool_whitelist` is deleted; `maxim.create.agent`
  refuses it (no Executor to enforce on) and `create_npc_agent` carries no permissions until Party
  Mode builds NPCs with an Executor.
- **D74 — the lifespan's drain-and-stop sat OUTSIDE the shutdown `finally`, and a Talk-only session
  persists nothing until the handle stops.** An exception through shutdown skipped the one step that
  writes a Talk session's substrate. The stop now runs inside the `finally`, ahead of the sink
  release. The in-band `POST /api/session/end` is deferred to the 0.4.0 contract batch.
- **D68 — gate 2 (#596) silently broke the committed bake-off harness**: `scripts/encoding_bakeoff.py`
  raised `TypeError` on every arm after `geometry` became required keyword-only; nothing in CI runs
  `scripts/` harnesses, so the instrument that selected 1.1.4's mitigation could not execute. Fixed
  with the explicit `geometry=None` opt-out (instrument decision-identical to the committed 2026-09-01 run — `geometry=None` short-circuits the gate-1 filter exactly as the pre-#596 code did).
- **D51 scope correction (docs)**: `LSHIndex` is not on the `pattern_complete_or_separate` path — the
  A4-inflated cost lands on the unindexed `_substrate_nodes` scan, and D51 proper's live callers are
  `NAc._predict_impl` (gated prediction path) and the ungated `SimilaritySearchTool` introspection
  tool — not `distribute_reward`. Ledger, L11, minecraft_benchmark.md and the roadmap row
  corrected so the prerequisite names the right structure.
- **D66 — gate 1's "migrate" half, and the honest limit on it.** `EC.load()` now derives geometry tags
  for unstamped nodes from `encoder_provenance`. **Text nodes migrate exactly.** **Sensor nodes written
  before this release cannot** — the tag hashes the *declared* set while provenance recorded
  `sensor_names`, the *reading*, accumulated as a union; a file that saw `cold` appear once has it in
  that union forever. Those are left unstamped and reported, because **a wrong tag is worse than a
  missing one**: missing is permissive and visible, wrong silently refuses matches that should succeed.
  `declared_sensors` is now recorded so future files migrate; a mixed-normalization session is refused
  rather than guessed.
- **D57 — world-origin pain now names its subject.** Four emitters (sandbox, conversation, sim adapter,
  cerebellum) published pain with no `agent_id`, so it distributed exactly zero reward, silently. Fixed
  by naming the world (`WORLD_AGENT_ID`), **not** by attributing it to whichever agent was nearby —
  that manufactures attribution, and a reward landing somewhere plausible and arbitrary is worse than
  one landing nowhere. World pain still distributes nothing; the skip is now explicit and traced
  instead of indistinguishable from a *missing* `agent_id`, which is a real bug. The shrink-only
  allowlist is now **empty**.
- **D59 — an affordance `requires` naming an entity sensor now actually gates.** `SpecModulator` gained
  `_entity_ref`, mirroring `SpecSensor`. Verified: `eat` allowed at `portions=5`, refused at `0`.
  **It did not re-stale Exp 52** — nothing decrements `portions` (`eat` has no `target_effect`), so the
  requirement holds at every tick and the cradle apparatus is behaviourally identical. The parse
  warning narrows to genuinely unresolvable names, and the guard was **inverted, not deleted**.


## [1.1.3] - 2026-09-03 — "Reachability"

### Fixed
- **D56 (c), (d), (g) — three more neutral-aware consumers unstarved.** `SalienceMemoryBridge
  .record_interaction` took a plain `bool`, so a NEUTRAL interaction fell into the `else` and booked as a
  FAILURE; it now takes `bool | None`. `modulation_lookup` and `get_success_rate` divide by DECISIVE
  interactions rather than the total — the total put neutrals in the denominator and nowhere in the
  numerator, so a class you interacted with fifty times and learned nothing from read `success_rate` 0.0
  → extremity 1.0 → **maximum** sensitization, the documented inverse, and a rate *further from the truth*
  than the 0.5 returned for no history at all. `_query_nac` now emits `"unknown"` instead of folding
  UNKNOWN into `"neutral"`: one means "observed, taught nothing directional", the other "not observed".
- **D56 (b) re-diagnosed, and the ledger corrected rather than the code.** The row called it
  "producer-side only". It is not: `GoalCompleted` carries `success: bool` and nothing else, and its sole
  publisher takes only a bool, so there is no tier upstream to route — widening the message would trade a
  constant 1.0 for a constant 0.5. The defect is consumer-side, and whether "a goal completed neutrally"
  is meaningful is a design call.
- **D61 — a `slow`-lane test that was structurally impossible, beside two that passed vacuously.**
  `conftest.py` forces HF offline (correct isolation), so `LinguisticEncoder` can never load its model
  under pytest and always uses the bag-of-words fallback — *"paraphrase collapse will NOT work with
  this"*. The fire/flame sharing test therefore could not pass; its two negative controls assert water
  does **not** share a node with fire, which a hash encoder satisfies trivially, so they were passing for
  the wrong reason — and both wrapped their assertion in `if water_concepts:`, making a missing concept a
  silent pass. The four semantic-dependent tests now skip with a reason that names the cause, and the two
  `if` guards became assertions. A skipped test is not a passing test: pre-seeding the model into the
  isolated `HF_HOME` is the real remedy and is owed.
- **Pre-merge review round (three lenses) — two BLOCKERs, both cross-confirmed, both folded in before merge.**
  **(1) The geometry tag named the READING, not the SPACE.** It hashed `sorted(sensors.keys())`, but
  `_read_drive_states` emits `cold` only while a thermal drive is outside its comfort band, and
  `place_code` drops cells below an activation floor — so the key set is state-dependent. Measured: a warm
  infant and a cold one hashed to *different* geometries, their interoception clusters became mutually
  unreachable, and the "encoder space changed" warning fired in **both directions on routine
  thermoregulation**. A contingency learned while warm was invisible the moment the body got cold —
  exactly when the corrective affordance should be salient. The tag now names the **declared** set (the
  `ranges` key set, which comes from the body walk), so a body change moves it and a state change does
  not; the normalization axis was state-dependent for the same reason and was split off the tag too.
  **(2) `geometry` was an optional kwarg whose omission silently disabled the guard** — and a live caller
  had already omitted it: `bio_enrichment`'s text-recall path, where `"text"` is not frozen-centroid, so
  the running-mean update fired and *actively corrupted* old centroids with incomparable vectors. It is
  now required keyword-only (the `build_executor(pain_bus=...)` precedent), `LinguisticEncoder.geometry_for`
  is public so siblings can obtain it, and forgetting is a `TypeError`.
- **Gate 1 was inert for every existing installation, and unstamped nodes were permanent bridges.** No
  `ec.json` written before this field has any geometry, and completion never stamped — only
  `register_substrate_node`, only when `is_new` — so legacy nodes matched everything forever while the
  operator believed a guard was running. In the merge the same hole let one unstamped node unite two
  geometries the direct gate refuses, and stay unstamped to do it again. Both now **stamp on first
  touch**: a successful match or fold against an unstamped node adopts the live tag, mirroring the
  first-observation-wins rule `frozen_centroid_modalities` already uses. `substrate_node_metadata` — which
  `merge.py` documents as its input shape — now emits `geometry` too.
- **Gate 1 (D1) — `encoder_provenance` now detects a geometry change at RUNTIME.** D1's complaint was
  never that the stamp was wrong; it was that **nothing read it**. The stamp was recorded, persisted and
  reloaded, its only readers were the hivemind bundle/CLI export, and `record_encoder_provenance`
  *merges* divergence ("'mixed' is a finding, not an error") — so a geometry change loaded old-geometry
  centroids and cosine-scanned them against new embeddings. `pattern_complete_or_separate` filtered on
  modality alone; it now takes the query's `geometry` and skips nodes that declare a different one, with
  a warning deduped per `(modality, stored, live)` triple (the scan runs per node per encode, and an
  undeclared warning here is filtered out by whoever reads the logs — which is the same as not warning).
  Skip-and-warn rather than raise: an incomparable node pattern-SEPARATES instead of completing, which
  is the remedy `_cosine_similarity` already chose for a dimension mismatch, and old files still load.
- **Gate 1 surfaced two test fixtures that encoded the defect.** Both seeded a cluster **range-blind**
  and then asserted against a `propose_via_substrate` encode, which is **range-aware** —
  different embedding functions over the same sensors, landing on one cluster by accident. That is
  precisely what `SensorEncoder`'s own stamp comment names: *"a range-blind-folded azimuth cluster
  circulating as if comparable to a range-aware one."* One was asserting cluster identity and now fails
  honestly; the other seeded a negative bias onto a cluster the production path could never reach, so it
  passed **without exercising the bias at all** — vacuous in the same shape as D62. Both now seed through
  `_read_drive_ranges`, the way production does. Production itself was already self-consistent (both
  call sites pass `ranges=ch.read_ranges(executor) or None`), so no live behaviour changes.
- **Gate 2 (D3 + D4) — two compatibility checks that could not fire.** `merge.py` refuses internal
  imports, so its thresholds are hardcoded duplicates; the frozen-modality set had already diverged
  this way once and was pinned, the thresholds were not. **D3's trigger is literally "per-modality
  thresholds", which D43 shipped** — `SENSOR_MODALITY_THRESHOLDS` arrived as a new unpinned duplicate
  of `0.85`, so the pins are owed by that change. They now track
  `SensorEncoderConfig.pattern_threshold` and `ECConfig.pattern_complete_threshold`, and every
  frozen-centroid modality must carry a threshold — that pairing (folds eagerly at the text default
  AND cannot self-correct, because the centroid is pinned) is what produced D43.
- **D4: same-dimension geometry is now explicit rather than inferred from vector length.** `_cosine`
  refuses a dimension mismatch, which catches a 384-vs-768 encoder swap and cannot catch a place code
  that adds sensor names while keeping `dim=384` and the same `"audio"` tag. `_sensor_embed` then sums
  a different basis set, old- and new-geometry nodes fold whenever the partial cosine clears the
  threshold, and because `audio` is a frozen-centroid modality the centroid never moves — the only
  symptom is inflated counts and contributors. EC nodes now carry a `geometry` tag derived from what
  actually makes two vectors comparable (the sensor-name set plus normalization mode; the model for
  text), stamped at registration, carried through the merge, and persisted. Two nodes that both
  declare a geometry and declare different ones never fold, **at cosine 1.0 included** — similarity is
  meaningless across spaces, which is why this cannot be a threshold. An absent tag is unverifiable
  rather than a match, so legacy files still load; `strict_geometry=True` refuses those too, mirroring
  gate 7's declared/undeclared `body_ref` precedent.
- **D43 — a merged foreign want no longer reads out as exactly `0.0`.** `ec_merge` computed a
  right→left node alignment and **discarded it**, while `nac_merge` folded `cluster_reward_bias`
  on exact string keys — so a donor's biases landed under cluster ids that are not nodes in the
  receiver's EC, structurally unreachable at readout, while the merge reported success and the
  bias dict *grew* (`len()` is `|left ∪ right|`, maximal exactly when nothing aligns).
  `ec_merge_aligned` now returns an `ECMergeResult` carrying that map; `rekey_nac_state` rewrites
  the donor's cluster ids through it and normalises `agent_id` at the **ingestion boundary**
  rather than changing the key shape — closing both live axes without touching a single
  persisted file. Measured: a receiver that never saw the contingency goes **0.0 → 1.0**, with
  **4 of 4** merged keys naming a reachable cluster (was 0 of 4) — via `substrate_merge`, below.
  (That measurement was originally taken on a hand-composed sequence; it is now the shipped
  path's, which is the only version worth quoting.)
- **The merge threshold is now per modality, and this half was in no plan document.**
  `ec_merge`'s 0.44 default is `ECConfig.pattern_complete_threshold`, tuned for paraphrase-mpnet
  **text**; interoception clusters — the ones that key `cluster_reward_bias` — are formed at
  **0.85**. Returning the id map without retuning would have collapsed every donor interoception
  cluster onto whichever receiver node scored highest: a *confidently wrong* alignment where
  there had been an honestly missing one, which is strictly worse.
- **The `import` verb no longer documents the defect.** Both the module docstring and the
  verb's own closing line told the user to "pass them through `nac_merge` / `ec_merge` and
  re-load into a live system" — the dangling-half sequence, which merges the two slices
  independently, discards the EC alignment, and produces exactly the D43 null. A bundle carries
  both slices precisely so the aligned merge is possible; both now name `substrate_merge` and
  `EC.ingest_substrate_nodes`.
- **D62 — Exp 45's merge arm was a guard that could not fail; it can now.** `orient_merge_arm.py`
  is cited as the regression guard for an EARNED row under a `Re-run on: nac_merge semantics change`
  trigger, and you could have gutted `nac_merge` and kept it green. Three vacuities needed three
  different fixes, and only one was a threshold: the gate read `correctness` and never the
  `magnitude_appropriateness` it printed on every run (so `return right` passed); both recorded
  parents were already correct, so `merged >= max(parents)` sat at ceiling and no threshold could
  help (`--complementary-split` derives parents at 0.50/0.50 from one policy, so only a real fold
  reaches 1.00/1.00); and the shared `agent_id`/bin space is out of scope by design, since this arm
  tests the fold and the alignment arm is D44's. `--assert-noop-fails` is the guard on the guard —
  it re-runs the gauntlet with `nac_merge` replaced by `return left` / `return right` / `return {}`
  and exits 3 if any still passes. On the recorded parents it correctly reports VACUOUS; with the
  split it reports discriminating power. **Corrected in review:** the first version of the split made
  the halves DISJOINT, so their union was the whole policy and a plain `{**left, **right}` reproduced
  `nac_merge` bit-identically — the mean-fold on colliding keys, which is the semantics the trigger
  exists to watch, was never exercised. The halves now OVERLAP (each keeps its own bins learned and
  zeroes the rest), a `naive dict update` stub joins the set, and `--complementary-split` no longer
  reads `--right`'s sidecar for parents that both derive from `--left`.
- **D43 follow-up: the pieces are now composed, and something calls them.** D43 shipped
  `ec_merge_aligned` / `rekey_nac_state` / `nac_merge_many` and left their composition to call
  sites — of which there were **zero**: every shipped consumer still called bare `nac_merge`, so
  through every real path a merged want still read out as `0.0`. The fix was a capability nobody
  used, which looks exactly like a fix that ran and worked. `hivemind.substrate_merge` is that
  composition — align, then re-key the donor only, then fold — and it reports `biases_rekeyed` /
  `biases_dropped`, because D43's defining property was a success line (`len(cluster_reward_bias)`)
  that moved the wrong way. Order is load-bearing: folding before aligning *is* D43, and re-keying
  the receiver is the same bug mirrored.
- **`EntorhinalCortex.ingest_substrate_nodes` — the missing half of an ingestion.** Merged EC
  nodes had no way into a live EC. `register_substrate_node` hardcodes `count = 1`, silently
  discarding the `member_count`-weighted centroid mean the merge had just computed, so each
  federation round would erase the previous round's evidence weighting; `load()` restores counts
  but is file-based and clobbers signatures and LSH tables. The new method is `load()`'s
  substrate-node block, in memory, touching nothing else.
- **`maxim substrate merge-nac` no longer looks successful on a merge it cannot do.** The verb is
  correct for its documented Stage-4b use (a trained policy into the same body, where the encoder
  is shared and keys match by construction) and silently wrong across substrates, which it cannot
  fix — alignment needs both sides' EC and a bare `nac.json` carries none. It now detects the
  signature (both sides hold cluster biases, zero ids in common) and says so, naming
  `substrate_merge` as the path that works.
- **The merge no longer deletes the receiver's own state.** `cluster_reward_source` was absent
  from `nac_merge`'s return entirely, so `load_state` reset it to `{}` and every merge wiped the
  receiver's credit provenance — local data loss, a different failure class from failed transfer.
  It now merges with a one-way `"mixed"` promotion on disagreement. `saved_at` survives too
  (keeping the younger, since decay is elapsed-time-based); previously only the CLI patched it
  back, so every other caller silently lost the decay clock.

### Added
- **`nac_merge_many` — N→1 fold semantics, decided.** They were not undecided; they were decided
  wrong. `_merge_mean_clamped` is an unweighted mean and is **not associative**, so the shipped
  pairwise left-fold gives four contributors weights **1/8, 1/8, 1/4, 1/2** — the last takes half
  the pooled bias. The new fold gives every contributor `1/N` in one pass, preserving the
  zero-prior rule (absence is no evidence, not a zero vote).


### Added
- **Gate 7 — typed bundles.** A substrate bundle now declares the body it was learned on
  (`body_ref`, `affordance_namespace`), and `assert_bundle_body_compatible` **refuses** a
  cross-body merge instead of letting it report success and contribute exactly `0.0`. Tool
  signatures are entity-prefixed (`tool_bridge` builds `f"{ent.name}_{aff}"`), so before this
  a bundle from another body merged "successfully" and read out as "this agent has learned
  nothing yet" — D43 barrier 3. Gate 7 does not make cross-body sharing *work*; it makes its
  absence loud. **Absence is not compatibility:** a pre-gate-7 bundle migrates with
  `body_ref: None` and is refused by default (`BundleBodyUnverifiable`) rather than passing a
  check it was never subject to — the same reasoning as the format-version `"0.x"` sentinel.
  `allow_unverified=True` accepts the risk explicitly.
- Bundles also carry a **`capability_map`** — the body-agnostic `(modulator, affordance)` key
  beside each body-prefixed signature — so adopting a capability namespace later is a
  reader-side change with **no migration**. That is the half `register_bundle_migration`
  cannot cover, since it migrates the manifest and never the keyed payload.
  `BUNDLE_SCHEMA_VERSION` 1 → 2, with the v1→v2 migration the seam was reserved for.


### Fixed
- **The cerebellum forward model had not trained in production since 2026-04-07.**
  `ModulatorAffordanceTool.execute` called
  `Cerebellum.observe_from_action(entity_path=…, actual_sensors=…)` while the signature is
  `entity=` / `actual=`; every call raised `TypeError` into an enclosing
  `except Exception: log_swallowed_exception()`. For ~5 months
  `prompts/acting_coach.py::_compose_cerebellum_predictions` rendered an empty section into
  every prompt, and `Cerebellum.observe`'s own telemetry read `key.entity` / `key.params_hash`
  against a comment describing a five-field `ModelKey` that never existed (real fields:
  `entity_path` / `param_bucket`) — a second swallow, so `sim_cerebellum_train` had never fired
  either. `tests/integration/test_affordance_transfer.py` passed throughout because it calls the
  API correctly and directly: **a unit test of an API proves the API works and says nothing
  about whether the one production caller agrees with it.** The new guard drives the production
  path and AST-checks the call site's keywords against the signature.

### Changed
- **Two silent no-ops are now loud, deliberately without changing their semantics.** Both were
  found by the Minecraft-embodiment design dive, and both would have changed apparatus behaviour
  mid-experiment if "fixed" outright — Exp 52 Phase B was running:
  - `embodiment/spec.py` warns at parse time when an affordance's `requires` names a key that
    can never gate. `check_affordance_requires` resolves only `"integrity"` and the modulator's
    OWN sub-sensors; anything else — an entity-level sensor being the common case — falls
    through to `return True, ""`. `items/cradle_food.yaml`'s `requires: {portions: 1}` is the
    only such key in the bundled library and is a live no-op (eating is unlimited).
- **The significance RPE heuristic now reads a real prediction error (D60).**
  `agents/exec_agent.py::_evaluate_staging` read `getattr(nac, "last_predicted_valence", 0.5)` —
  an attribute that has never existed anywhere in the repo — so `rpe_raw` was a constant for
  every outcome and "surprise makes a memory worth keeping" had never run. Nothing looked broken
  because `SignificanceWeightLearner` correctly learns to zero a constant heuristic out.
  `CausalLink.update_prediction_rw` already computed `last_rpe = abs(R - V)`; nothing on NAc
  exposed it. `NAc.last_rpe` now does. **This changes what gets staged to long-term memory.**

### Measured, not changed
- **`_DRIVE_TOOL_AFFINITIES` contributes exactly zero to Exp 42's discrimination.** Exp 42's
  results attribute the GRADUATE to "B8 delta-attribution + the pre-existing drive-affinity
  heuristic," and that heuristic is a hand-written English word list inside `recommend_action`
  (`cold`/`thermal` → `warm`, `fire`, `blanket`, `huddle`). Measured across the experiment's
  actual tool set with a thermal drive at 0.9: every warmth tool receives **+0.630**, safe and
  harm alike, so **Δ = 0.000 across all four matched safe/harm pairs**. The table decides
  warming-vs-not-warming (+0.63 vs +0.00 for `sense_presence`/`examine`/`move`); it cannot
  express a preference between twins that share a keyword. Exp 42's `safe_pref` result therefore
  does not rest on the word list. Recorded because the attribution was loose and 1.2 builds on
  that row. **The Minecraft warning is unaffected and sharper:** Minecraft's action set is not
  twins — `eat`, `pick_up`, `drink`, `sleep`, `flee`, `hide`, `look`, `heal`, `fire` are all in
  the table, so a body with a `hunger` drive and an `eat` tool ships the answer pre-installed.


### Fixed
- **Three experiment-operator traps that fired during one re-validation, none of them
  catchable by a test before now** (2026-09-01, post-D53 Exp 42 re-run):
  - `analyze_exp42_preference.py` gains **`--append`**, and its refusal now recommends it
    ahead of `--force`. The refusal already existed to protect a recorded verdict — its own
    docstring named "Exp 42's GRADUATE record" as the thing at risk — but the only exit it
    offered was the destructive one, and the error text said to use it. A re-validation did,
    twice, replacing main's frozen 2026-06-23 Results section (both tables plus the
    B7-is-not-load-bearing analysis) with a single generated block. Caught in PR review and
    restored byte-for-byte. A guard whose only documented exit is destructive is not a guard.
  - `benchmark_exp42_preference.py` now **wipes a stale per-run sandbox**, ported from
    `benchmark_cradle_mother.py`, which has carried it since the 2026-08-13 contamination
    post-mortem. Without it a re-run RESUMES the prior attempt's NAc and the agent starts
    pre-trained. Lifted into `_prepare_data_home` so the invariant is testable — it sat inside
    a function that spawns a sub-sim, so nothing could exercise it.
  - `benchmark_exp42_preference.py` gains **`--workdir`**. Both configurations previously
    shared one hardcoded directory, leaving two sessions per `data_home`; recovering the
    records afterwards required reasoning about session order rather than reading them.


### Fixed
- **The credit path collapsed a live ternary into a boolean (D53).** `Valence` is a
  three-tier enum whose `NEUTRAL` is the Rescorla-Wagner prior midpoint, but
  `runtime/tool_dispatch.py::record_outcome` reduced it to good/bad in three places, so a
  motion clamped at a joint limit — or one whose readback could not confirm it happened —
  booked a full `Valence.POSITIVE` causal link plus `+1.0` goal and cluster credit for an
  action the tool itself reported did not occur. The causal collapse was the load-bearing
  one: `get_positive_outcomes` filters on exact valence, so every tool that had ever
  mechanically succeeded carried a flat causal term into `recommend_action` — a link's
  confidence, `0.50` on creation and `0.64+` once re-observed, clearing the `0.3` gate from
  the first observation — and no credit-withholding flag suppressed it (they all gate the
  cluster term only).
  A new three-valued `side_effects["outcome_valence"]` key (`"positive"`/`"neutral"`/
  `"negative"`) now carries the tier from the two producers that already computed
  `reached: bool | None` and discarded it (`FocusOnSoundTool`, `ReachyOrientMotorBackend`)
  through to `record_outcome`, to `ToolPainBridge.record_tool_complete` (whose
  `success: bool` was a second door into the same bucket), and to
  `execute_parallel_actions` (a third dispatcher that discarded `side_effects` entirely).
  It is three-valued rather than boolean because a *confirmed shortfall* is a real negative
  outcome that is **not** harm — it must not be routed through `embodiment_failures`, and a
  boolean had nowhere to put it. Keys on the OUTCOME, never on clamp-occurrence: a clamped
  turn that still moved toward its target stays POSITIVE, judged from a controller readback
  rather than the `maxim.yaw` mirror (which this dispatch path never refreshes). Measured exactly-zero drive progress no longer
  falls to the `+1` floor either, so the modeled path now agrees with `tool_bridge`'s
  measured path and with `cradle_mother::reactive_mother_tick`.
- **Every `PainDetector`-origin pain distributed exactly zero reward (D54).** `_emit_pain`
  hand-built its `Reaction` and bypassed `reactions/compat.py::pain_signal_to_reaction`,
  the only place `agent_id` reaches `ReactionContext` — so
  `bio_stack::_distribute_reward_from_reaction` early-returned on every velocity,
  thrashing, movement-failure, tool-failure and tool-timeout signal. Silently: nothing
  raised. `PainDetector` also had no `agent_id` at all; it now takes one and stamps it at
  the single dispatch point, and publishes via `PainBus.publish` (which also gives direct
  subscribers the full context instead of a lossy reconstruction). `PainInterceptorExecutor`
  and both `PerceivedPainAssessor` emit paths had the identical defect and are fixed too; a
  repo-wide AST guard now fails on any new pain `Reaction` built without an `agent_id`, and
  grandfathers exactly the four remaining world-origin sites (D57).
- `FocusLearner.save` hand-rolled `open()+json.dump`, violating the `atomic_write_json`
  and `_format_version` invariants (D55). Now atomic and versioned; old files still load.

### Changed
- `tests/unit/test_tool_dispatch.py::test_zero_progress_falls_back_to_tool_success` is
  **inverted**, not deleted — it was a regression guard holding D53's defect in place.


## [1.1.2] - 2026-09-01 — "Decomposition"

### Added
- Fail-loud **Stage 2** measured (`scripts/fail_loud_stage2.py` + baseline under
  `docs/experiments/data/fail_loud_stage2/`): **zero swallowed-exception firings** across
  75,654 records over both modes. The extraction gate in
  `docs/plans/archive/god_function_decomposition.md` had been citing a baseline that did not exist.
- First `run_agentic_loop` extraction: sections **7** (step callback) and **8.5** (NAc
  per-tick maintenance) are now module-level `_loop_step_callback` /
  `_loop_bio_tick_maintenance`, exercised directly by
  `tests/unit/test_loop_section_extraction.py`. Mechanical move; section order preserved.
- `scripts/lint_unreleased_declared.py` (roadmap 16.10) — a `src/`-touching branch must
  bump the version or add an `[Unreleased]` line. This entry exists because of it.
- `tests/unit/test_api_surface.py` — README's advertised verb count and `_API_VERBS` are
  now one checked claim.
- **A `release-build` CI job that actually builds a wheel** — nothing in CI built one before.
  `scripts/audit_release_build.py` asserts the built wheel AND sdist carry
  `console/ui_dist/index.html` and a version matching `pyproject` (bugs ledger **D47**,
  **D48**); `twine check` passed both defective artifacts on 2026-08-30.
- A nightly **`slow-tests`** lane. `@pytest.mark.slow` had been applied across ~10 files for
  months while the only mention of it in CI was the fast suite's `-m "not slow"` — 41 tests ran
  nowhere. `scripts/check_slow_lane.py` fails the lane if it executed nothing.
- `pytest-timeout` (test extra + CI), so the **D12** guard fails by assertion in 30s instead of
  hanging until the job's own timeout kills it.
- `scripts/lint_harness_provenance.py` **Family 3** — any script under `scripts/` that writes
  into `docs/experiments/data/` must run the gated-record preflight, keyed on *where* records
  land rather than on how the harness runs. Caught by this cycle's own review round.
- `scripts/vendor_console_ui.py` reads the bundle provenance maxim-pulse **v0.1.0** now emits:
  it REFUSES a bundle built from a dirty tree (`dirty: true` — the commit it names does not
  describe its contents) and always REPORTS the bundle's age, refusing on staleness only under
  the new `--max-age-days`. Closes the **consumer** half of D47; the producer half shipped in
  maxim-pulse v0.1.0, which now publishes a checksummed bundle carrying `app_version`,
  `commit_date`, `describe` and `dirty`. Verified end to end against the real v0.1.0 asset.

### Fixed
- README advertised **17** Python-API verbs; the real surface is **21**. The count had been
  wrong through at least two releases with nothing able to notice.
- `_API_VERBS` listed `list_registered_tools` twice — invisible at runtime because the
  literal builds a `frozenset`.
- The `python-compatibility` CI lane checked a hand-kept list of 18 API verbs that had drifted
  from the real 21 — `unregister_tool`, `list_registered_tools` and `clear_registered_tools`
  went unchecked on Python 3.10/3.11/3.13/3.14. Now derived from `_API_VERBS`.
- `ARCHITECTURE.md` EC rows and the `similarity/ec.py` docstring: pattern separation is a
  **dentate gyrus** function and completion a **CA3** function, not entorhinal; and EC's two
  query surfaces are now distinguished. **Corrected twice** — the first pass called
  `find_similar` "LSH-based approximate nearest neighbour", which is its *intent*, not its
  behaviour (bugs ledger **D52**). Measured: **neither** EC surface is sublinear in production.
  `pattern_complete_or_separate` is an exact O(Nd) centroid scan by design;
  `find_similar` is LSH-structured but degenerate — one bucket holding 100% of the corpus, and
  four byte-identical tables (**D51**, filed not fixed: it needs a design decision, not a patch).

### Changed
- All 16 undispositioned **Tier-3** graduation rows now carry dispositions (2 Dormant,
  12 Dropped, 2 → Tier 2; **0 EARNED**).
- The release **tag-wait rule** is revised to *structure OR time*: data PR, then a separate
  later interpretation PR reviewed by a different reader — with the ≥1-day wait kept as the
  fallback, not as an additional hurdle.

## [1.1.1] - 2026-08-30 — "Enforcement"

**Every item in this release is a lint, a CI step or a test that makes a claim mechanically
checkable.** The 1.1.0 repository re-score ([score card](https://github.com/dennys246/Maxim/blob/main/docs/limits/score_cards/2026-08-27-claude.md))
graded on one rule — a grade moves only when the normal workflow *enforces* the improvement —
and found several honesty layers that had rotted: a stale quantified confession in CLAUDE.md,
a living scorecard whose rows described a CI scope that had been false for months, a
pre-registration that reached `main` in the same squash as its data, and two public-API
arguments with no observable effect. No new mechanisms; every piece rides an existing lint,
CI step or ledger (roadmap item 16.1–16.9).

Four findings this cycle surfaced that nobody had recorded, each now guarded:

- **Every diff-scoped lint was a no-op on pull requests** (D37) — the `lint` job checked out
  at depth 1, so no merge-base existed and the multi-agent marker lint and the swallow
  ratchet had been skipping on every PR since they shipped.
- **The public API's own shutdown produced unloadable state** (D41) — `create.agent → mutate →
  shutdown → load.agent` dropped EC/SCN/ATL and made the next load warn "Half-present NAc/EC
  pair" on its own output.
- **The runtime never persisted SCN at all** (D42) — `build_bio_stack` built a pathless `SCN()`.
- **Two undisclosed dirty-tree experiment records** were surfaced by the new clean-tree rule
  and disclosed on the rows that cite them.

### Added — enforcement (the 1.1.1 line, roadmap item 16)

- **A `fix` that touches `src/` ships with a test** — `scripts/lint_fix_touches_tests.py` (CI):
  the PR title (the subject that squash-merges onto `main`) against the aggregate diff, plus
  every branch commit. Declared exceptions use a `No-Tests-Reason:` trailer and are echoed to
  the step summary (item 16.2).
- **Hand-rolled atomic renames are counted and ratcheted** — `scripts/lint_atomic_io_ratchet.py`
  (CI) prints the per-file AST count of `os.replace`/`os.rename`/`Path.replace`/`Path.rename`
  outside `utils/atomic_io.py` every run and fails any branch that raises a file's count;
  CLAUDE.md's persistence invariant cites that output instead of a number (item 16.3).
- **The god functions cannot grow** — `src/maxim/utils/function_length_baseline.json` pins
  `run_agentic_loop` / `start_simulation_mode` / `_main_impl` at their v1.1.0 AST spans and
  `tests/unit/test_function_length_baseline.py` fails the fast suite on growth, and on
  shrinkage that does not tighten the ceiling in the same commit (item 16.4).
- `scripts/_lint_git.py` — the base-ref + rename-aware count ratchet shared by the swallow
  lint and both new lints; `lint_no_silent_swallows.py` now also prints its repo-wide total.

### Fixed

- **Every diff-scoped lint was a no-op on pull requests** (bugs ledger D37). The `lint` job
  checked out at depth 1 and fetched `main` at depth 1, so no merge-base existed: the
  multi-agent marker lint and the no-silent-swallows ratchet had been skipping on every PR
  since they shipped (CI run `33259722155`). The job now checks out full history, and a
  missing base ref is a hard error on `pull_request` instead of a graceful skip.
### Added — release truth (the 1.1.1 line, roadmap item 16)

- **Version policy, decided and enforced** — `main` is ahead of PyPI; the bump happens in the
  release transaction (CLAUDE.md §Versioning + a new architectural invariant).
  `scripts/lint_version_sync.py` (CI) checks `pyproject` == `__init__` == the newest released
  `CHANGELOG` header == the three sync lines, which now name the version and link PyPI instead
  of describing what it serves (item 16.1).
- **Release objects are audited** — `scripts/audit_release_tags.py --check-releases` plus a
  `release-audit` CI job (push to main / nightly / dispatch): every version PyPI serves needs a
  tag, a Release, the exact wheel + sdist with sha256 matching PyPI, and notes with absolute
  links. Historical failures are grandfathered by explicit list with reasons (bugs ledger
  D38/D39) and printed on every run.

### Fixed

- **The nightly `model-cache-tests` lane had failed every scheduled run since 2026-08-21** — the
  warm list was a hand-kept comment missing `all-MiniLM-L6-v2`, and the cache key did not
  include the list, so a stale cache hit skipped warming. The list is now derived from source
  (`scripts/model_cache_names.py`), hashed into the cache key, and warmed unconditionally;
  `scripts/check_model_cache_lane.py` replaces the `executed >= 12` floor with an explicit
  skip allow-list validated against the lane's own collection.
- `docs/CHANGELOG.md` (dead duplicate frozen at 0.3.0) deleted; `docs/pypi_maintenance.md` no
  longer lists the CHANGELOG entry and the tag as post-release housekeeping.
- Four rows of the living critique scorecard were stale, two describing this repo's own CI and
  docs (item 16.6); every row now carries the date its numbers were measured.
### Fixed — runtime correctness (the 1.1.1 line)

- **`shutdown()` now runs session-end consolidation where it previously no-oped.** That is the
  point of the D41 fix, but it IS a behaviour change: a bare `create.agent(...).shutdown()`
  now runs sleep/replay consolidation and writes EC/SCN/ATL/AngularGyrus. Pass
  `shutdown(consolidation="lightweight")` to persist without the replay.
- **`create.agent()` / `load.agent()` → mutate → `shutdown()` now produces loadable state**
  (bugs ledger D41, score card N2). The instance never opened the session it later closed, so
  `on_session_end()` returned `{}` and the cycle wrote only `hippocampus.json` + `nac.json`,
  dropping EC/SCN/ATL and making every later `load.agent()` warn "Half-present NAc/EC pair" on
  the API's own output. The session lifecycle now belongs to the instance, and
  `MemoryHub.on_session_start()` is idempotent so an adopted persistent agent is not re-restored.
- **`build_bio_stack` built a pathless SCN, so the RUNTIME path never persisted temporal
  state** (D42, found while verifying D41): every `api.run()` / CLI / orchestrator agent
  silently lost its SCN signatures between sessions. `scn.json` is now bound at construction
  and restored only when `load_persisted`; an unreadable `scn.json` leaves the SCN pathless
  for that session rather than being overwritten with empty state, since binding the path
  made that file writable for the first time.
- **The drive `TemporalEvent` emitter was malformed and swallowed its own `TypeError` at
  `log.debug`** (D9) — a dead path that looked alive at every log level anyone runs. The
  construction is correct and errors report at WARNING. The path stays **dormant**: nothing in
  production passes a distributor.

### Changed

- **BREAKING (deliberate, in a patch): `api.campaign()` rejects two documented parameters it
  had been silently ignoring** (D40, score card N1). `npc_model=` and `prompt_handler=` raise
  `NotImplementedError`; code that passed either worked on 1.1.0 and raises on 1.1.1, because
  a documented argument with no observable effect is a worse contract than a loud refusal.
  `interactive=` is now honoured and is tri-state: `None` (default) leaves the process-wide
  mode alone — `maxim.configure(interactive=...)` and `InteractiveMode.AUTO` stay reachable —
  while `True`/`False` force it for the run and restore it afterwards. Recorded in
  `docs/user/stable_api.md`.
- D6 (percept-driven Hebbian binding) and D9 (temporal-event producers) are marked
  `Dormant since 2026-08-29` at their code sites and re-dispositioned in the bugs ledger —
  wired, not deleted, resurrection trigger = the 1.3 fabric (roadmap item 13).

## [1.1.0] - 2026-08-26 — "Sensorimotor"

> Publication was gated 2026-08-26 on roadmap item 19 — [Exp 53](docs/experiments/53_cross_context_readout.md),
> the Exp 52 infants read out on the physical Reachy Mini — and unblocked the same day by
> Exp 53b's PASS. Published 2026-08-26 (tag `v1.1.0` at `df881b87`; GitHub Release with the exact wheel + sdist).

**The 1.1 final cut.** Everything in `1.1.0rc1` below, plus the two items the cut was
reopened for on 2026-08-25: the recorded, gated **Exp 52 (Nurture)** result — roadmap
item 17, the thesis experiment of this release — and the **H2 loudness bench** (item
18's bench tests; the salience *design* is 1.1.1 by decision). `1.1.0` is the first
stable release since `1.0.9`; `pip install pymaxim` resolves to it. Release notes and
the announcement are built from this section and the rc section together — the rc
carried the stable-API contract repairs (D17/D18/D2), the architecture-audit gate
(D19), the healthy-hardware `_big` block, and the evidence-closure pass; this cut
adds the behavioural result the headline rests on. Zero new mechanisms beyond the
relief-sourced operant credit named below ([roadmap](docs/plans/archive/roadmap_1_1_to_1_3.md)).

### Added

- **Exp 53 / 53b — RESULT: cross-context transfer EARNED on the physical Reachy Mini.** The
  Exp 52 Phase B infants' persisted `aut_nac.json` + `aut_ec.json`, loaded unchanged (no
  credit, SHA-verified), read out through the production substrate-primary path on the
  live robot. Instrument: 120/120 live percepts pattern-complete into the nursery's
  clusters. Exp 53 (δ 0.55 rad): direction correct 36/36 but delivered directedness 0.75 —
  every miss the −0.2 target (overshoot) → pre-registered APPARATUS. Exp 53b (δ 0.30 rad,
  the robot's own step, the one declared change): taught **1.00 / 1.00 / 1.00**, satiated
  0.00 (no action), no_feed 0.50 (side-blind) → PASS. The +0.2 placement turns the wrong
  way 18/18, predicted pre-data (three-bin representation). Write-up
  `docs/experiments/53_cross_context_readout.md`; new graduation row; roadmap item 19 DONE;
  the agent files ship in-repo under `docs/experiments/data/53_agents/` so the readout is
  reproducible on any Reachy Mini.

- **Exp 53 harness — cross-context readout of the nursery-taught want on the robot**
  (`scripts/orient_backbone/exp53_cross_context_readout.py`: `manifest` / `run --phase 1|2`
  / `verdict`). Loads the Exp 52 Phase B infants' persisted `aut_nac.json` + `aut_ec.json`
  unchanged (`apply_decay=False`, no credit, SHA-256 before/after) into the production
  substrate-primary path — `bodies/infant_operant`, `DoAFeed`, `_encode_current_clusters`
  → `propose_via_substrate`, `ReachyOrientMotorBackend` with an explicit δ map — on the
  live Reachy Mini, with Exp 45's `--perturb` trial generation. Agents manifest
  `docs/experiments/data/53_agents_manifest.json`; dry-run record (harness verification,
  not a result) `docs/experiments/data/53_dry_run_nonfrozen.jsonl`. Pre-registration
  amendment 1 (pre-data) records what the dry run found: the nursery's learned policy
  lives on three azimuth bins (right → turn right; centre-left → turn left), so the
  gated targets moved to where the learning is.

- **H2 loudness bench (roadmap item 18) — DONE; design deferred to 1.1.1.** One 75 s
  trace on the live Reachy Mini answers both pre-registered bench questions: the
  XVF3800's `AEC_SPENERGY_VALUES` (per-beam speech energy, measured before the AGC) and
  the `PP_AGCGAIN` readback are both served by the daemon's existing
  `GET /api/audio/config/parameter/{name}` — no vendor change, no onboard PCM, no
  `media_backend: default`. AGC gain is a graded inverse loudness envelope (42–46 quiet
  → 8.3 loud speech); speech energy is a VAD-gated magnitude that the AGC does not
  flatten (it would flatten PCM ~5×). Note `docs/experiments/h2_loudness_bench_2026-08-25.md`,
  raw `docs/experiments/data/h2_loudness_bench.jsonl`, poller
  `scripts/orient_backbone/loudness_bench_poll.py`. Shipped in `1.1.0`.

- **Exp 52 (Nurture) — RESULT: caregiver-taught orienting through hunger relief is EARNED.**
  Phase A (scripted): taught 0.892 vs satiated/yoked/no_feed 0.496 — a feed without need
  had zero effect (satiated ≡ no_feed to the digit). Phase B (embodied `cradle_mother`,
  shuffled stimulus order, 12 seeds/arm): taught late 0.878 vs satiated 0.441 (fed 35% of
  turns, credited 0%) vs no_feed 0.413 — GRADUATE under gate v3 with the L2 apparatus
  check clean. New graduation row; Exp 48's PARTIAL superseded; roadmap item 17 DONE.
  Write-up `docs/experiments/52_nurture.md`; raw records under `docs/experiments/data/52_*`.

- **Exp 52 (Nurture) harness — relief-sourced operant credit.** `cradle_mother.reactive_mother_tick`
  gains `credit="relief"|"constant"`: under `drive_relief` (the new default) the mother's operant
  credit is the SIGN of the drive relief her feed actually produced in the infant
  (`_drive_potential_diff` over the drives the feed touched; zero relief → no credit),
  instead of the constant `feed_reward` credited by fiat (`constant`, kept for the A/B).
  New `bodies/infant_operant_satiated` (never hungry — the discriminating control), the
  `satiated` arm + `--credit` in `benchmark_cradle_mother.py`, `--gate v3` in
  `analyze_cradle_mother.py` (HUNGER-NECESSARY + the L2 seed-spread apparatus check), and
  the scripted Phase-A harness `scripts/orient_substrate/9_hunger_relief_orient.py`.
  `MAXIM_CRADLE_MOTHER_CREDIT` selects the mode in the runner (S6 toggle; conftest scrub
  in the same commit). **The default is now `drive_relief`:** to reproduce Exp 48's v2 rows pass
  `--credit constant`; committed Exp 48 rows carry no `credit` stamp and are constant-credit. Pre-registration: `docs/experiments/protocols/exp52_nurture_preregistration.md`.

## [1.1.0rc1] - 2026-08-25 — "Sensorimotor" (release candidate)

**Release candidate, published quietly.** `1.1.0` final follows roadmap items 17
(Exp 52 — caregiver-taught orienting through hunger relief) and 18 (loudness bench
tests); the cut was reopened 2026-08-25 for exactly that reason
([roadmap](docs/plans/archive/roadmap_1_1_to_1_3.md)). Everything below is in the rc.

The substrate leaves the simulator. This section is everything recorded as
unreleased since the 1.0.6 reconstruction. **Read the attribution carefully:**
the 1.0.7–1.0.9 wheels were cut from `main` while this section was still
accumulating, so a number of the bullets below (Exp 49, the `_cosine`/`ec_merge`
guards, the roadmap and readiness ledgers, the D21 EC-docstring correction, and
others) already shipped inside 1.0.9 and are first *listed* here rather than
first *shipped* here. The work that is genuinely post-`v1.0.9` (`5cb4413b`,
2026-08-23) is: the stable-API contract repairs (D17 load-restores-or-raises,
D18 persistent tool registration, D2 NAc/EC paired invalidation), the
architecture-audit regression gate (D19), the healthy-hardware `_big`
delivered-shift block (H1 Part C follow-up), and the evidence-closure pass (S4
records committed for every Earned row, Exp 44b non-stationarity recorded).
Zero new mechanisms, by design ([roadmap](docs/plans/archive/roadmap_1_1_to_1_3.md));
Oasis + Hivemind are 1.2.

### Upgrade note — one promised removal and two behaviour changes for code that already compiles

- **`maxim.register_persona()` now raises** (`RuntimeError` with a pointer)
  instead of warning-and-ignoring. The persona system was hard-deleted in #482;
  0.9 deprecated the call with the promise "raises in 1.1", and the shim was
  version-gated so the promise kept literally when `__version__` reached 1.1.
  This is a removal inside a minor, made under that pre-1.0 deprecation promise
  (the one exception the [versioning policy](docs/pypi_maintenance.md) records).
  The call never shaped behaviour (the `context_prompt` was never injected), so
  no working behaviour is lost — only the symbol's tolerance. Use
  `imagine(mode=...)` for the report/log label; the symbol and the
  `imagine(persona=...)` alias are dropped entirely in 1.2.
- **`maxim.load.agent()` now defaults to `on_corrupt="raise"`.** A corrupt or
  unreadable persisted file (`hippocampus.json`, `nac.json`, `ec.json`,
  `scn.json`, ATL) used to yield a silently-fresh agent; it now raises
  `MemoryCorruptionError` naming every unreadable file. Pass
  `on_corrupt="fresh"` to opt back into the old behaviour explicitly (D17).
- **`maxim.register_tool()` registrations now persist** across every later
  `run()`/`imagine()`/`campaign()` in the process instead of being consumed by
  the first call. Code that relied on the one-shot behaviour will see the tool
  everywhere until `unregister_tool(name)` / `clear_registered_tools()` (D18).
- Signatures in the stable surface did not change shape. The public API
  additions (`unregister_tool`, `clear_registered_tools`,
  `list_registered_tools`, `MemoryCorruptionError`) are what make this a minor
  rather than a patch.

### Added

- **H1 `_big` delivered-shift block measured (n=8/side)** through the production
  affordance path via the new `scripts/orient_backbone/delivered_shift_block.py`:
  0.943 ± 0.001 (left) / 0.942 ± 0.003 (right) of the commanded 51.6°, Δaz
  +0.49 ± 0.07 / −0.40 ± 0.08. Clears the provisional flag on the Exp 45 row's
  `_big` delivered-shift magnitude (one session; cross-session replication
  outstanding); the `_big` YAML magnitudes stay frozen (H2 did not fire; the
  right-side asymmetry is not base actuation and awaits a pre-registered
  mirrored-source repeat). Two findings filed: one folded DoA reading reached the
  credit path in 18 turns (L10 onset extends to |body| 0.84 rad; fold guard = D31)
  and head roll drifted to −8.7° under repeated body-only turns (D30). Raw: `docs/experiments/data/h1_partc_big_block.jsonl`.
- **Architecture-audit regression gate (D19).** `maxim.utils.audit` now tags every
  finding with its import scope (module / function-local / `TYPE_CHECKING`) and
  diffs against a reviewed accepted-debt baseline shipped in the wheel
  (`maxim/utils/architecture_baseline.json`, 33 findings across 30 entries, each
  with a rationale and its accepted symbol set — keyed by file, module, and import
  scope, never by line). `tests/unit/test_architecture_audit.py` — and therefore CI —
  fails on any finding outside the baseline, any stale entry, and any unreviewed
  entry; `maxim --audit-architecture` reports against the same baseline instead
  of being permanently red.
- **S4 evidence backfill.** Exp 49 sparse-speech arm B committed and recorded;
  Exp 43 probes 1–4, Exp 46 and Exp 47 re-derived at `b01a6589` with
  instrument-stamped provenance under `docs/experiments/data/scripted_rederivation_2026-08-24/`
  (every doc number reproduces at the doc's stated configuration);
  Exp 09/10 originals annotated lost, with the heartbeat re-run records named as the
  surviving evidence. `scripts/gaze_substrate/1_operant_redirection.py` now seeds via
  `stable_hash_32` — its builtin-`hash()` seed made the "seeded" probe non-reproducible
  across processes.
- **`maxim.unregister_tool(name)` / `maxim.clear_registered_tools()` /
  `maxim.list_registered_tools()`** — removal and inspection verbs for the
  now-persistent custom-tool registry (D18). `maxim.MemoryCorruptionError` is
  now importable directly, since `load.agent()` documents it as its raise type.
- **1.1 release-readiness ledgers** — repository scorecard plus a verified
  stable-API/architecture/test defect cluster (D15–D20), with explicit 1.1 versus
  1.1.x dispositions.
- **Exp 49 two-joint centering** — harness + three arms complete: H1 supported
  (head-only 0/10 vs two-joint 4/10), H2 1.00 dense AND sparse (`--speech-density`
  knob for the pre-registered sparse arm), H3 1.00 (B) / 0.969 (C after the
  timestamp-tie credit-attribution correction — gates clean). Key fold finding:
  the 180° false equilibrium traps a credit-following substrate on rear sources.
  (#463, #464, #466)
- **Roadmap 1.1 → 1.3** from the four-lens review — 1.1 "Sensorimotor" cut line
  (zero new mechanisms), 1.2 Oasis + Hivemind, 1.3 perception fabric + reflex
  tier; hardware note: motors 2+3 were broken for the entire 1.0+ era. (#471)
- **Cross-modal perception fabric (1.3) + three-factor credit assignment** design
  plans. (#468)

### Changed

- **1.1 scope reconciled around release closure** — D13/D14 liveness, stable API
  contracts, hermetic tests, atomic NAc+EC invalidation, architecture-audit
  enforcement, remaining heartbeat evidence, and release truth are the cut. Oasis
  and Hivemind moved to gated 1.2 work. Agent guidance ratified in the INVERSE of
  the first draft: `CLAUDE.md` stays the canonical (CI-linted) core; `AGENTS.md`
  rewritten as a thin provider-neutral adapter (see DECISIONS.md 2026-08-19).

### Fixed

- **NAc and EC are invalidated together (D2).** `MEMORY_PATHS` had no `ec` key,
  so a stale EC substrate was unreachable from the CLI and `--clear-memory all`
  wiped NAc while leaving EC on disk. NAc's reward biases are keyed by EC node
  ids, so half-clearing leaves every restored bias pointing at nodes a fresh EC
  will never re-allocate. `MEMORY_PAIRS` now declares the pair inseparable and
  clearing either half pulls in the other.
- **`maxim.load.agent()` restores fully or fails loudly (D17).** The ATL is now
  restored inside `create_agent` rather than deferred to
  `MemoryHub.on_session_start()`, which `load.agent()` returns without calling —
  so the documented "restores Hippocampus, NAc, ATL" promise is true at return.
  Corrupt Hippocampus/SCN files were caught by `except Exception: pass` and
  NAc's `load_safe` error return was discarded; all three now log a WARNING and
  are collected, and `load.agent()` raises a single `MemoryCorruptionError`
  naming every unreadable file. Pass `on_corrupt="fresh"` to explicitly accept
  empty state — the corrupt file is left on disk either way. The factory
  default stays lenient so the change does not reach callers outside the stable
  load path. The EC is restored alongside the NAc on this path — it was
  previously constructed blank, which produced exactly the dangling-bias state
  the NAc/EC pairing exists to prevent — and a half-present pair on disk now
  raises a WARNING via `check_nac_ec_pairing`, wired into both `load.agent()`
  and `build_bio_stack` (advisory, not fatal — agents saved before EC was
  persisted legitimately have no `ec.json`). `AgentConfig.on_corrupt` is a validated `Literal`, so a
  typo on the safety switch raises instead of silently degrading to lenient.
- **`register_tool()` registration is persistent, not one-shot (D18).**
  `_inject_registered_tools` no longer clears the pending list, so a registered
  tool is available to every later `run()`/`imagine()`/`campaign()` — matching
  the 1.0-stable extension contract. This also fixes a silent second symptom:
  the sim orchestrator injects from a second site, so whichever site ran first
  consumed the registrations and the other silently got none.

- **EC performance-contract documentation** — `EntorhinalCortex` now distinguishes
  LSH-indexed signature queries from the substrate hot path's exact O(Nd) centroid
  scan; no runtime mechanism changed.
- **`ec_merge` silent cross-space corruption** — vectors from different encoder
  spaces (384-dim vs 768-dim, same modality tag) were compared over the shorter
  prefix by `zip` truncation and MERGED when the partial cosine cleared the
  threshold. Dimension mismatch now reads as similarity 0.0 (right-side node
  inserts as its own node — non-destructive). Blocker #1 for Oasis ingestion.
  (#467)
- Confirmation-branch `UnboundLocalError` crash; fell-short orient note now
  names real registered actions. (#462)
- CI queue starvation — in-flight runs per ref are superseded instead of
  competing for runners (jobs previously sat unassigned and died at 15m01s as
  false-red `failure`). (#470)

## [1.0.9] - 2026-08-19

### Upgrade note — arguments that were silently ignored now take effect

PyPI's previous release is **1.0.0**, so most users arrive here across ~90 merged
PRs. The stable-API repairs below change *runtime behavior for code that already
compiles*, because the old behavior was a no-op or a race rather than a
documented contract. Review these before upgrading unattended:

- `run(goal=...)` previously never reached the loop. It now enters through the
  runtime's CLI-input mailbox and seeds initial work, so an agent that used to
  sit idle will start acting. (The facade stays interruption-scoped: a goal does
  not stop the service loop on completion.)
- `run(robot=...)` previously connected a controller and attached it to nothing.
  It now drives motion, wakes the robot for the run, and attempts to restore
  sleep and connection ownership on exit — **this moves real hardware.** The
  contradictory combination `robot=..., headless=True` is now rejected instead
  of silently ignored.
- Overlapping `run()` calls in one process previously raced on process-global
  routing state; the second call now raises `ConfigurationError`.

### Deprecated

- **`maxim.register_persona()` is accepted and ignored, and raises from 1.1.**
  The persona system was hard-deleted in #482 (marked `feat(1.1)!`), and the
  version bumps carried that removal into the 1.0.7–1.0.9 patch line where
  1.0.0 — PyPI's previous release — has a working call. Raising here would
  break a public contract in a patch, which this project's own versioning
  policy forbids, so the symbol is restored as a warning shim for 1.0.x and
  version-gated to start raising the moment the version reaches 1.1 (keeping
  the 0.9 deprecation's literal "raises in 1.1" promise). Nothing is lost
  behaviorally: the registry was label-only and the `context_prompt` was never
  injected, even in 1.0.0. Use `imagine(mode=...)` for the report label.
  `imagine(persona=...)` continues to warn and alias to `mode`.

### Fixed

- **`maxim doctor` failed on correctly configured installs** — the local
  `llama-cpp-server` check reported a hard failure and exited 1 whenever
  `llama-cpp-python` was absent, even for a user with a working cloud API key or
  a remote lane. That is the first command most people run after installing, and
  it told them a correct setup was broken. The check is now inference-path
  aware: a missing local backend is a WARNING when another route exists, and a
  FAILURE only when none does (no local server, no provider key, no remote
  lane) — in which case the fix names all three routes rather than only the
  heavy one. The provider list is read from the same `cli_utils` table the solo
  cloud auto-detect uses, so it cannot drift from the bundled profile catalog.
  Install hints across the doctor now give the PyPI form
  (`pip install 'pymaxim[llm-server]'`) alongside the source-checkout form,
  instead of telling pip users to run an editable install of a directory they do
  not have. `llama-cpp-python` remains an optional extra deliberately: it
  publishes no binary wheels on PyPI, so making it core would turn every
  install into a 74.9 MB source build requiring a C++ toolchain.

- **Stable `maxim.run()` contract (D15/D16)** — `goal` now enters through the
  runtime's canonical CLI-input mailbox; robot mode rejects contradictory
  `headless=True`, atomically acquires and wakes the selected controller for
  direct motion, then attempts to restore sleep/connection ownership on every
  exit. If safe sleep or disconnect cannot be confirmed, cleanup fails loudly
  and retains the live registration for operator recovery. Setup
  failures stop a partially started LLM worker and restore the two run-owned LLM
  environment overrides; cleanup stages continue independently. Full-agent
  construction now stops its superseded skeleton ConceptExtractor worker and
  transactionally shuts down late factory failures. Overlapping
  `run()` calls now fail loudly instead of racing process-global routing state.
  The Python facade remains interruption-scoped: a goal seeds initial work but
  does not stop the service loop automatically, and `goal=None` installs no stdin
  reader. Full `home_dir` ownership and equivalent cleanup for
  `imagine()`/`campaign()` remain explicitly tracked as 1.1.x hardening.
- **Hermetic required fast suite (D20)** — pytest now runs under a unique
  temporary HOME/config/cache root inherited by subprocesses, resets cached
  Maxim paths between tests, defaults model hubs to offline mode, and requires
  explicit `MAXIM_RUN_MODEL_TESTS=1` opt-in for pretrained model/dataset assets.
  CI now executes the documented full `tests/ -m "not slow"` gate instead of
  only `tests/unit/`. Hidden host dependencies found by the wider run were
  removed: benchmark CLI resolution follows the active interpreter, cloud URL
  wiring tests no longer perform DNS, proxy admission tests no longer bind real
  sockets, restart tests skip production backoff waits, and macOS memory metrics
  fall back to POSIX `sysconf` when sandbox policy blocks the `sysctl` command.
- **Published Python/dependency contract** — lightweight CI install/import/CLI
  lanes now exercise Python 3.10, 3.11, 3.13, and 3.14 while the full suite runs
  on 3.12. Contributor guidance now matches the wheel's seven declared core
  dependencies instead of incorrectly naming only four.
- **Canonical project website** — package metadata and the PyPI-rendered README
  now point to `pymaxim.bio` for the landing page and the canonical
  `pymaxim.bio/getting-started/` documentation entry point. The release checklist
  requires a full content, claim, command, migration/redirect, and link audit
  before the site is treated as the authoritative replacement for the legacy
  long-form guides. `docs.pymaxim.bio` must redirect path-preservingly instead of
  serving duplicate canonical content.

## [1.0.8] - 2026-08-19

### Fixed

- **Simulation run-integrity propagation (D22)** — cleanly unwound runtime
  aborts now exit the CLI with code 4, matching the forced-abort path. Benchmark,
  curriculum, Roy, research, and Console campaign consumers reject typed aborts
  instead of treating partial sessions as usable evidence; library APIs retain
  structured `finish_reason` results.

## [1.0.7] - 2026-08-19

### Fixed

- **Simulation planning liveness (D13/D14)** — failed or non-executable
  planning turns now retry boundedly or terminate with a typed status instead
  of idling forever. Recovery follows the exact `LLMWorker` job lifecycle,
  separates planning failures from worker-transport failures, corrects
  unregistered-tool retries, and keeps spinner state truthful.

## [1.0.6] - 2026-08-04

### Added

- **SEM motor binding Phase 2** — measured relief credit routed to the AUDIO
  cluster: the motor backend measures the azimuth transition across each real
  body turn (frame-corrected, staleness-gated, never fabricated) and the bio
  layer credits drive relief from the measurement, not from execution. (#461)

## [1.0.5] - 2026-08-04

### Added

- **NAc cross-session persistence** — save + load + decay-on-load land together,
  with the stable-hashing prerequisite (5 sites moved off randomized builtin
  `hash()`, two-process regression guard; persisted files carry `hash_scheme`
  markers). NAc + EC persist as a pair; `apply_decay=False` at `--resume-sim`
  and read-only observers; the orchestrator NPC is write-but-don't-read. (#446)
- **Live audio-orient wiring (Stages 0b–4b)** — DoA feed into the standard
  embodied runtime as a percept lane; phantom credit mill found and guarded
  (relief credit deferred to the motor bridge). (#447)
- **SEM motor binding Phase 1** — orient affordances become REAL body turns on
  live hardware via the pre-existing `attach_backends` seam; Phase 1 withholds
  relief credit (`drive_credit_withheld`), refuses on unreadable pose. (#460)
- **`focus_on_sound`** — zero-numeric closed-loop audio orienting: the LLM
  decides WHETHER to attend, the tool owns HOW FAR, reading the live DoA at
  execution time; honest per-situation outcome notes name real tools. (#455)
- `robots.yaml` `audio_salience` / `audio_novelty` operator escalation knobs
  (#451); `ear_map.py` DoA characterization sweep (#457).

### Fixed

- **`body_yaw` joint-index phantom frame** — the SDK >= 1.5 joint vector is
  `[body_yaw, *stewart_legs]`; a zenoh-era index-6 read returned a stewart LEG
  angle, corrupting every body-relative yaw consumer (DoA capture stamps,
  focus_on_sound aim, bounds-learner coordinates). Plus honest `focus_on_sound`
  readback (measured, not promised). (#459)
- **Daemon `automatic_body_yaw` off by default** — the daemon silently rotated
  the body behind the runtime (−25° observed), rotating the frame every yaw
  computation lives in. Maxim's loops own the yaw axis. (#456)
- **MoveTool gaze interface** — hardware-verified sign conventions; `target_x`
  now TURNS the head (pre-fix it translated mm-scale, so the LLM fell back to
  raw yaw whose sign it guessed — mirror-image orienting). (#454)
- Record-time cost metering keys on `treat_as_cloud` (was the provider
  `pricing_required` flag — False on cloud-URL lanes → silent $0 spend);
  fail-closed local-only banner; canonical model-path resolution. (#458)
- `robots.yaml` actually drives the live robot connection (#448); capability
  truth for media flags under `no_media` (#452); httpx INFO spam at the ~7 Hz
  DoA poll silenced (#450); live deep-dive fold — wake on sound, kill phantom
  gaze, embodied identity (#453).

## [1.0.4] - 2026-07-29

### Fixed

- **Recovered the broken #435 squash-merge** — `main` shipped only the first
  commit of the transition-based drive-pain PR, a design its own review round
  had refuted: a boolean band latch silenced repeat harmful affordances →
  `learn_success` flipped True → **positive** cluster reward for the harmful
  source, inverting the Exp 42 safe-vs-harm mechanism — with GREEN CI, because
  the guard test was in the unmerged fold. Recovery landed the channel-split
  design (direct FailureEvent channel state-based; PainBus channel
  severity-latched on the entity). (#443)
- Recovered 6 commits #442 left behind + console backend identity + diagnose
  fix + gate-log truth. (#445)

### Added

- Console rest mode + actionable sim pointer (#442); lean aarch64 Pi extra
  (`pi`) with uv-based sound-resolution guard, recovering orphaned #440 (#441).
- Process rule: **a review round is not complete until its fold commits are ON
  the merge target** (#444) — the lesson from #435/#440/#442.

## [1.0.3] - 2026-07-28

### Added

- **Substrate learns from lived experience, Phase 1** — the cluster-reward
  WRITE path closes at the `record_outcome` choke point in llm-primary:
  intero cluster encoded at action time, credit is DRIVE-RELIEF-ONLY
  (tool-success floor suppressed; reinforcement beats decay ~45×). (#436, #437)
- Console talk mode + launcher-completion seams. (#438)

### Fixed

- Transition-based drive-pain — fire on band entry, latched per entity/drive
  (#435; **note: this squash-merge was broken and shipped a refuted design —
  recovered in 1.0.4 by #443**).

## [1.0.2] - 2026-07-28

The largest window of the 1.0.x line (~56 PRs, #381–#434): the operant
orienting arc from scripted probes to live-hardware learning, plus the
maxim-pulse Console seam set.

### Added

- **Orient line (Exp 43 → 48):** operant gaze + substrate-generalization probes
  (#386); shared orient-to-center backbone (#387); Exp 45 Layer 1 live learning
  loop — all arms EARNED, direction + magnitude on real hardware (#395); Exp 45d
  magnitude replication + full-policy cross-session transfer (#413); Exp 45e
  population-vector readout resolves far-bin magnitude starvation (#431);
  productive orienting — hear, localize, turn toward sound (#403); operant
  orient — a mother teaches, a crèche pools, the system habituates (#410);
  **Exp 48 GRADUATE** — the extero/intero seam lifts the embodied cradle_mother
  sim off chance (taught 0.875 vs 0.448) (#411, #412).
- **Perception:** pipeline-placement type layer (#382–#383; later marked
  Dormant — zero production callers); DoA-consumption audio front-end (#385);
  thalamic relay — composite + side-channel + audio/DoA recognition in the
  loop (#402); percept-ingress organizing frame (thalamus & hypothalamus)
  (#401).
- **Live Reachy:** WS-era migration + embodiment docs suite (#392); Track 1 —
  SEM body wired into the live runtime (opt-in body + drift tick + body_state
  prompt) (#400); off-robot REST DoA reader (#399); standalone RTSP streamer
  (#388).
- **maxim-pulse Console seams:** `maxim serve` skeleton + OpenAPI facade
  contract (#416); FIT substrate footprint measurement + Pi runbook (#415);
  PROBE (#419), cloud + mesh SETUP (#426, #424), RECALL (#425), EVENT /ws
  bridge (#434), HANDLE persistent-agent campaign injection + consolidation
  stop contract (#428, #427); local-first distribution model pinned (#421).
- **Exp 44 counterfactual harness** — trajectory-matched ablation (#429).
- 2026-07-15 deep plans audit — 12 concluded plans archived, 19 deferred with
  revive triggers, 1000+ stale links fixed (#394).

### Fixed

- **P1 range-aware `_normalize_value`** — the signed-sensor FOLD (center 0.0
  aliased hard-left −1.0): orient full-range 0.847 → 1.000. (#409)
- **Orient motor-credit re-landed with the value-progress fix** — credit by the
  SIGN of drive value-progress toward comfort, not tool-execution success; the
  original #405 pain-based version floored Exp 42 (60→8 warmth contacts) and
  was reverted (#407) before the corrected re-land (#408).
- **Post-merge orient review fold — 7 blocking, including a production
  head-frame bug** (`ReachyMiniController.goto_target` passing `head=None`)
  (#397); controller passed `minimum_jerk` where the SDK only accepts
  `minjerk` — every controller-driven motion crashed on SDK >= 1.5 (#398).
- 1.0 regression-guard promotion — CI enforcement + live-violation fixes +
  stale citation repair (#389); embodiment truth restoration (tick invariant
  corrected, dormancy markers, dead-code deletion) (#390).

## [1.0.1] - 2026-06-23

### Added

- **Exp 42 substrate-primary preference setup** — drive-gating,
  delta-attribution (B8), introspection filter; the run that led to the
  substrate-primary safe-vs-harm GRADUATE (#6). (#380; the review fold +
  frozen GRADUATE results were stranded by the squash-merge and landed at the
  top of the 1.0.2 window as #381.)
- Exp 41 substrate-primary exploration + cradle harm-wiring + harness
  (result: VOID). (#379)

## [1.0.0] - 2026-06-17

The 1.0 release: **a bio-inspired cognitive harness for LLM agents** with
cross-session learning without fine-tuning.

### Added

- **Lane capability/placement split** — placement (`Origin{LOCAL,CLOUD,PEER}`)
  becomes a first-class typed axis orthogonal to capability tier, riding
  `LLMRouter`'s existing failover; declarative `config.json::lanes.<tier>.placement`;
  legacy configs byte-identical via the derive oracle. (#356–#362)
- **Exp 37/38/40 cross-model campaign** — the Goldilocks result: substrate
  signal lands only where LLM priors leave headroom; Exp 40 counter-prior
  dominance at Qwen-32B folded into the 1.0 announcement. (#363–#377)
- Prompt caching for cloud backends (byte-stable system prefix, ~38% ITPM
  reduction) (#349–#350); optional-dependency loud failures via
  `utils/optional_deps.py` (#341); CC13 auth format freeze (#375);
  reasoning-model timeout support (#369).

### Changed

- **Exp 37 row 1 reframe (2026-06-07, PR #344).** The 2026-06-06 Exp 37 Qwen14B fire
  completed 60/60 records with verdict `PARTIAL — investigation gate`. The substrate-
  transfer behavioral claim under LLM-AUT is not statistically detectable at the
  pre-registered N=5 threshold (fire_pit primary Δ = −0.06 SD vs threshold +1.0;
  ablations 0/3 PASS with 2 of 3 OVERSHOOTING past Arm A — the diagnostic signature
  of LLM prior dominance over substrate signal). [Tier 1 row 1](docs/plans/behavioral_graduation_candidates.md)
  splits into 1a "Cross-session memory persistence" (EARNED via [Exp 10](docs/experiments/10_cross_session_enrichment.md))
  and 1b "Cross-session behavioral delta under LLM-AUT" (PARTIAL — investigation gate).
- **1.0 framing pulled back from "substrate drives action selection" to "bio-inspired
  cognitive harness for LLM agents."** Per the 1.0 commitment line's explicit-
  retraction discipline in `behavioral_graduation_candidates.md`, the strong substrate-
  drives-behavior claim is pulled. The substrate provides cross-session infrastructure
  (memory, valence, causal links, drives) that LLM-driven agents use; substrate-driven
  action selection independent of the LLM is post-1.0 research direction via Exp 38
  substrate-primary work / Oasis architecture. README + Tier 1 row 1 + the Exp 37
  results doc updated together to honor the retraction discipline.
- **README "What Makes This Different" table** rewords the "Behavior emerges from
  learned experience" row to "LLM action selection augmented by substrate-derived
  context (memory recall, causal predictions, valence, drives)" — matches the empirical
  reality of how Maxim agents actually use the substrate, anchored to Exp 37 evidence.

## [0.9.3] - 2026-06-06

### Added

- **Loud optional-dependency failures** (`src/maxim/utils/optional_deps.py`). An audit
  found 45+ optional-import sites using four inconsistent behaviours (raise, warn-and-continue,
  warn-and-fallback, or fully silent). The new `optional_deps` module centralises this with
  two functions: `require_optional_dependency(import_name, extra=, feature=)` raises a typed
  `OptionalDependencyError` (subclass of `ImportError`) with an actionable
  `pip install pymaxim[...]` message for explicitly-requested-but-missing backends;
  `warn_optional_fallback(import_name, extra=, feature=)` logs a one-time WARNING and returns
  `None` for graceful-degradation paths. Motivated by a 2026-06-05 incident where the
  `anthropic` package was simply not installed: `_AnthropicBackend` swallowed the import
  error and returned None, the router treated every response as a transient hiccup, and the
  entire sim completed with `cost=$0` and every action an `_llm_unavailable` fallback — the
  missing backbone was invisible. Now all four backends (`anthropic`, `openai`-compatible,
  `llama_cpp`, `transformers`) raise on startup if their required SDK is absent and the
  profile was explicitly requested. 229 LOC core + 219 LOC tests.

### Changed

- `LLMWorker` (via `agents/llm_worker.py`) calls `require_optional_dependency` at
  construction time for the resolved backend profile, so the failure surfaces during agent
  startup rather than on the first inference call.

## [0.9.2] - 2026-06-05

### Added

- **Config-unification: `~/.config/maxim/config.json`** (PR #318). Single-source operator
  config absorbs ~22 daily-use `MAXIM_*` env vars onto one file. Precedence chain:
  CLI > env > config.json > builtin defaults, surfaced by
  `runtime/config_loader.py::resolve_setting`. New `maxim config` subcommand verbs: `get`,
  `get <field-path>`, `set <field-path> <val>`, `list`, `path`, `edit`. Role detection
  unified to a seven-rank single source of truth in `runtime/role.py` (env var → config.json
  → mesh.yml → cloudflared → peer.yml → `--llm` local → default leader). Shadow/convergence
  override logging surfaces mismatches. API-key references in config accept file paths or
  `keyring:<service>:<account>` URIs; inline plaintext keys are rejected at load time.
  peer.yml auto-migrates to config.json on first startup when cloudflared is absent.
- **`maxim doctor` "Resolved Config" section** (PR #318 C5, PR #322, PR #327). New section
  in `maxim doctor` output shows all operator-configurable fields with their resolved value
  and source (CLI / env / config.json / default). Includes cross-platform VRAM / context-fit
  row and aggregated legacy env-var migration row.
- **`maxim model add|remove|list` CLI verbs** (PR #314). `src/maxim/models/model_cli.py`.
  `add` appends an entry to `~/.config/maxim/profiles.yml`; `remove` deletes by name;
  `list` prints all known profiles (bundled + user). Doctor check surfaces profiles.yml
  parse errors at startup.
- **User-profile YAML loader** (`~/.config/maxim/profiles.yml`, PR #314 L2). Operator-
  authored profiles merge into the bundled profile table at load time.
- **Three new bundled profiles** (PR #314 L1): `qwen2.5-32b`, `llama-3.1-70b`,
  `mixtral-8x7b` with auto-detect VRAM thresholds.
- **Hivemind shareability infrastructure** (`src/maxim/hivemind/`, PRs #305–#311).
  Four-PR track: (A) provenance + substrate-domain + fan-in-contributors fields on
  `CausalLink` and EC nodes; (B) `nac_merge` / `ec_merge` Bayesian-aggregation pure
  functions in `hivemind/merge.py`; (C) identity-bearing concept detection in
  `hivemind/identity.py`; (D) substrate snapshot bundle format (ZIP + manifest, no episodes
  by design) and `maxim substrate export <out.zip> | import <in.zip> | inspect <in.zip>`
  CLI verbs. Merged-link/node provenance uses the `_consensus` reserved namespace; identity-
  quarantine uses `_identity`. Source contributor IDs in the `_*` namespace are rejected.
  `ec_merge` respects `frozen_centroid_modalities` to prevent cross-contributor centroid
  drift. The `import` verb extracts only — no auto-merge into a live system.
- **`MAXIM_NAC_REWARD_BIAS_DISABLED` env var** (PR #307). Gates
  `NAc.distribute_reward`, `decay_reward_biases`, and `get_agent_tool_biases` as no-ops.
  Used for Exp 37 ablation arm 3 (does cross-session behavioral delta come from bio-learning
  or from LLM in-context recall?). Set at NAc construction time; changes after construction
  are not picked up.
- **LLM timeout scalability** (PRs #320–#323):
  - **TTFT keepalive emitter** (PR #320). Leader proxy emits `: keepalive\n\n` SSE comment
    frames every `MAXIM_PROXY_KEEPALIVE_INTERVAL_S` (default 30s, clamped 5–90s) during
    upstream time-to-first-token. Prevents cloudflared tunnel idle-timeout (≈100s) from
    closing the stream before the first token arrives on 30B+ models.
  - **Per-tier inference timeout** (PR #321). `MAXIM_LANE_<TIER>_TIMEOUT_S` env var family
    (tier names: `LARGE`, `MEDIUM`, `SMALL`) and matching `lanes.<tier>.timeout_s`
    config.json field. Resolved via `resolve_setting`; threaded into the backend via
    `LaneConfig.remote_timeout_s`.
  - **Context-overflow admission gate** (PR #321). Leader proxy returns HTTP 413 with a
    typed `{"error": {"code": "context_overflow", ...}}` body for requests whose estimated
    prompt + `max_tokens` + overhead exceed the upstream context window. Character-based
    estimator (`len / 3.5` chars/token). Safety margin via
    `MAXIM_PROXY_CONTEXT_OVERHEAD_TOKENS` (default 256, clamped 0–4096). Gate controlled by
    `MAXIM_PROXY_CONTEXT_ADMISSION` (default on when `MAXIM_LLM_N_CTX` is resolvable).
  - **`resolve_setting` auto-load fix** (PR #323). `resolve_setting` was silently returning
    the builtin default when called without an explicit `config=` kwarg. Now auto-loads the
    canonical config on every call, so caller discipline is no longer required.
- **Stall detector timeout-awareness** (PR #324). `runtime/llm_call_registry.py`
  in-flight call registry tracks active calls + byte-arrival times per tier.
  `runtime/stall_threshold.py::compute_stall_threshold` derives per-tier thresholds from
  lane timeout config. Orchestrator stall detector suppresses nudges during legitimate
  inference; `oldest_byte_silence_s(tier=...)` gates the TTFT window.
- **EC + ATL state persistence in sim reports** (PR #248). `aut_ec.json` and
  `aut_atl.json` written to `~/.maxim/sim_reports/{session_id}/` at session end. Used for
  cross-session substrate resume.
- **`cluster_reward_bias_decay_tau` split from `reward_bias_decay_tau`** (PR #267).
  Wire-A's `_cluster_reward_bias` now decays with its own tau (`NACConfig.
  cluster_reward_bias_decay_tau = 300.0`) independent of `reward_bias_decay_tau = 50.0`.
  The 50.0 default was sized for EC threshold modulation, not multi-turn substrate-voice
  annotation.
- **Exp 37 cross-session graduation infrastructure** (PRs #304, #313, #315). Pre-
  registered experiment; cross-session benchmark harness (`scripts/benchmark_cross_session.py`,
  945 LOC) + analyzer (`scripts/analyze_exp37.py`, 920 LOC). 6 arms × 2 scenarios ×
  5 trials. Singleton spawn guard + preflight check so the harness can run from the leader
  machine using local Qwen14B.
- **Mesh perception transport 1.0 prep** (PR #329, C10). `Percept.to_wire_dict` /
  `from_wire_dict` wire format; substrate fields (`embedding`, `substrate_node_id`) excluded
  from wire; non-blocking `PerceptSource` protocol contract reserved. Full transport ships
  in 1.1.

### Fixed

- **SEM `self_effect` / `target_effect` applied before `evaluate_failures`** (PR #316).
  Pre-fix, `ModulatorAffordanceTool.execute` ran `evaluate_failures` before applying sensor
  deltas, so affordances that write to sensors and then fail (fire-pit touch → arms.thermal
  spike → burn failure) never triggered the pain cascade.
- **`get_version_info` recognises worktree `.git` file form** (PR #306). Worktrees store
  `.git` as a file, not a directory; the old code assumed a directory and returned an empty
  version string.
- **`maxim peer` reports now surface served model name and backend routing** (PR #325).
  Previously, peer status reports showed only the URL; now they include the active model
  and whether inference is routing through llama-cpp or a cloud provider.
- **`size_gb=None` in user profiles no longer crashes `ensure_available`** (PR #318 fold).

### Backward compatibility

- `NACConfig.cluster_reward_bias_decay_tau` is a new optional field with default `300.0`;
  existing serialized NAc state loads without change (missing field → default).
- `Percept.to_wire_dict` / `from_wire_dict` are additive; existing `to_dict` / `from_dict`
  paths are unchanged.
- All `maxim config`, `maxim model`, and `maxim substrate` subcommands are additive; no
  existing flags renamed or removed.

## [0.9.1] - 2026-05-25

### Added

- **Stage 0b + 0c telemetry** (PR #254). `agent_id` and `session_id` threaded into every
  action JSONL record via `RequestContext`. `entity_class` field added to MOTOR/PERCEPT sim
  events. NAc snapshots written at session boundary (not only at final shutdown). `_format_version`
  bump on action JSONL per the CC1 contract.
- **Stage 0d: `MAXIM_EC_TRACE_ACTIVATIONS` per-tick instrumentation** (PR #246). Gated
  `sim_ec_activation` JSONL events from `EntorhinalCortex.pattern_complete_or_separate`.
  Fields: `agent_id`, `tick`, `active_node_id`, `activation_strength`, `modality_tag`,
  `modality`, `is_new`. Off by default.
- **Wire-A: cluster-bias annotation prompt section** (PR #253). Agent loop now renders a
  `cluster_bias_annotations` section in the LLM prompt when `NAc._cluster_reward_bias` has
  non-zero entries. Controlled by `MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION` env var (default on).
- **Wire 3: embodiment-state → tool filter** (PR #255). Active sensor readings gate which
  SEM affordance tools are offered to the LLM. Tools whose `requires` precondition is unmet
  by the current body state are suppressed from the tool window.
- **Wire 2: Pavlovian percept aversion** (PR #256). New per-percept aversion accumulator on
  NAc (`_percept_aversion`), keyed by percept identity. Negative-valence episodes from a
  percept type suppress its future tool-window visibility. New JSON key on NAc serialisation;
  `GatingContext.learned_aversions` field reserved.
- **Wire 1: risk-sensitive action annotation** (PR #257). Variance-band felt-sensation
  annotation on tool descriptions in the LLM prompt. Reads `CausalLink.variance_estimate`
  (Welford online algorithm on the binary reward signal) via `NAc.get_action_risk_profile`.
  Controlled by `MAXIM_DISABLE_VARIANCE_ANNOTATION` env var (default on).
- **EC text-modality centroid drift fix** (PRs #259–#264). Five-phase fix:
  `ECConfig.pattern_complete_threshold` raised from 0.40 to 0.44 for the `text` modality,
  eliminating progressive centroid drift under sequential streaming. Roy-2c rerun: behavioral
  signal unchanged, structural fragmentation reduced 79% (`cluster_reward_bias_l2` 2.566 →
  0.535).
- **`NAc.get_threshold_overrides` base parameterized** (PR #263, Phase 3.5). Callers pass
  the live EC threshold so the override tracks the active EC instance rather than a hardcoded
  0.44 fallback.
- **`cluster_reward_bias_decay_tau` split** (PR #267). See 0.9.2 entry; shipped into the
  0.9.1 line after the tag.

### Fixed

- **Roy-5 H1C boundary tracks EC default** (PR #262). `H1C_LOWER_BOUND` in
  `tests/unit/test_roy_5_cosine_localization.py` was hardcoded to the old 0.40 default;
  now tracks `ECConfig.pattern_complete_threshold` so the test doesn't silently pass at the
  wrong boundary after any future threshold change.

### Backward compatibility

- **`ECConfig.pattern_complete_threshold`** changed default 0.40 → 0.44. This is a behaviour
  change for existing EC instances that relied on the default. Sessions that persist EC state
  and resume will use the new threshold from the first resumed turn.
- **`NAc._percept_aversion`** is a new optional JSON key. Pre-0.9.1 snapshots load to an
  empty dict with no warning.
- **Wire-A, Wire 1, Wire 3** are on by default; Wire 2 is on by default. All four wires can
  be disabled via their respective env vars for ablation experiments.

## [0.9.0] - 2026-05-11

### Added

- **Roy three-arm iteration runner (R1–R5).** Long-horizon persona-convergence harness. `maxim roy run <spec.yaml>` primes substrate via a multi-stage curriculum, runs the same held-out test across three arms (substrate-primed neutral / blank persona-injected / blank neutral), and reports pairwise substrate divergence (`reward_bias L2`, `cluster_reward_bias L2`, hippocampus episode + valence deltas, ATL concept Jaccard). Sister subcommands `maxim roy diff <a> <b>` and `maxim roy log <iter>` provide ad-hoc diffs and idempotent protocol/iteration-log regeneration. New modules: `src/maxim/simulation/roy_runner.py`, `src/maxim/simulation/curriculum_runner.py`, `src/maxim/analysis/substrate_diff.py`, `src/maxim/analysis/roy_log.py`, `src/maxim/roy/cli.py`. Methodology: [docs/plans/persona_convergence_crucible.md](docs/plans/persona_convergence_crucible.md).
- **G3 — fail-fast LLM pre-flight probe** in `run_roy_iteration` (PRs #235, #238). Roy iterations chain ~5 sims back-to-back; if the configured `large` lane is unreachable the iteration grinds out ~10 min of static-fallback narration with `dispatch_exhausted` on every call. Probe resolves `MAXIM_LANE_LARGE_REMOTE_URL` env var first, then `~/.config/maxim/peer.yml`, then skips for local/cloud setups. One HTTP call only (Plan 3 R2.5 invariant); aborts with `result.aborted_at = "preflight"` + persisted `result.json` + `summary.md` in ≤3.3s when the leader is dead. 10 regression tests.
- **G4 — substrate-primary cluster_id reward-feedback wire** (PRs #236, #237). Closes the wire Track 2 (commit `6d0e4a7`) deliberately deferred: `LLMProposal.cluster_id` field carries the active EC interoception cluster from `propose_via_substrate` to outcome recording; `record_outcome(..., cluster_id=...)` calls `NAc.update_cluster_reward(agent_id, cluster_id, sig, ±1.0)`; all 6 `_record_outcome` call sites + `execute_parallel_actions` thread it through; `NAc.dump`/`load_state` serialise `_cluster_reward_bias` under a new JSON key; `substrate_diff.NacDiff` surfaces `cluster_reward_bias_{available,l2,top_deltas}` so Roy `result.json` carries the headline metric. Empirically validated: live Roy-0 re-run produced `cluster_reward_bias_l2 = 2.4587` on A-vs-blank pairs (≈11.6× blank-vs-blank noise floor). 6 regression tests.
- **Roy summary rendering of `cluster_reward_bias`.** `roy_runner._format_summary` now emits `NAc cluster_reward_bias L2=… (N keys differ)` on its own line so `summary.md` carries the headline metric, not just the (necessarily 0) `reward_bias_l2`.
- **CLI documentation refresh** (PR #239). `docs/user/cli-reference.md` gains `--aut-mode` flag entry plus a full "Roy Harness" section documenting `run`/`diff`/`log` subcommands, spec shape, preflight semantics, and examples. `docs/reference.md` adds `src/maxim/analysis/` and `src/maxim/roy/` module entries. `docs/index.md` adds a Roy Harness link to the Architecture & Modes table.
- **HTML guide refresh** (PR #239). `html-guides/maxim-overview.html` nav now links the 10 previously-orphaned guides (semantic-memory, component-library, deliberation, concept-decomposition, tools, prompt-system, agent-mesh, dm-campaigns, experiments, benchmarks) in a three-row layout. `html-guides/maxim-roadmap.html` "Path to 1.0" ASCII updated through v0.8.0 + Roy + G3/G4 with empirical numbers. `html-guides/maxim-substrate-primary.html` gains a new "Roy harness — how we measure substrate convergence" section with the three-arm methodology table and the Roy-0 empirical results.

### Backward compatibility

- **`LLMProposal.cluster_id: str | None = None`** is an optional dataclass field added at the end of the frozen `LLMProposal` — CC3-compatible non-breaking. LLM-primary proposals leave it `None`.
- **`aut_nac.json::cluster_reward_bias`** is a new optional JSON key. Pre-G4 snapshots (no field) load to an empty dict; the loader emits no warning. Field key format joins `(agent_id, cluster_id, tool_signature)` with `\x1f` (ASCII unit separator) so tool signatures containing `:` round-trip cleanly.
- **`record_outcome(..., cluster_id=None)`** is a no-op for the cluster-update path — the LLM-primary tool-outcome path stays bit-identical.
- **No breaking changes to public API surface.** No deprecation warnings added in this release; C4/C5/C6 deprecation cycle (per `docs/plans/v1_refinement.md`) remains scoped to 1.0.

### Why bump minor

This is a feature release (Roy harness + substrate-primary reward feedback) that's strictly additive to a working v0.8.x install. Per semver and the project's "any change that affects runtime behavior, CLI interface, or peer/leader protocol" guidance, this earns a minor bump rather than a patch.

## [0.5.0] - 2026-04-19

### Added

- **B4 Replanning — all 3 stages shipped (1.0 gate closed).** Failure diagnosis with prior-attempt retrieval via hippocampus episodes, Jaccard distance metric for structural novelty, anti-repetition prompt constraint. Blind A/B validation: treatment (replanning) 100% vs control (no replanning) 0%, mean Jaccard 0.894. 48 tests across 3 test files.
- **P6 Extinction.** `DependencyGraph.decay_edges()` — multiplicative Hebbian decay with pruning. Beats LRU baseline across 10 seeds. 9 tests.
- **P8 Sleep Replay.** `memory/sleep_replay.py` — offline memory consolidation. Episode ranking by NAc reward_bias + valence. Replay re-fires `apply_hebbian_on_close` with consolidation multiplier. F1 improves vs no-replay control across 10 seeds. 13 tests.
- **F2 AgentFactory CLI migration.** `AgentFactory.create_full_agent()` composes `build_bio_stack` + `build_executor` + `FearGatedExecutor`. CLI non-sim bootstrap (~100 lines) replaced with one factory call. `AgentConfig` extended with `with_bio_stack`, `with_executor`, `with_pain_bridge`, `with_fear_gate`, `embodiment_ref`. `AgentInstance` extended with `bio_stack`, `pain_bus`, `embodiment`. 10 new tests.
- **`planning/structural_diff.py`** — Jaccard distance on action sequences for plan comparison. Pure utility, no agent/memory/runtime imports.
- **`AgentInstance.shutdown()` saves cerebellum** — learned forward models no longer lost on session end.
- **Experiment results:** `b4_replanning_results.md`, `p6_extinction_results.md`, `p8_sleep_replay_results.md`.

### Fixed

- `executor.embodiment` attribute lookup was using `_embodiment` (wrong name) — always returned None. Fixed in both factory and CLI.
- Sim path was building a second PainBus on the same hippocampus/nac, causing double-subscription of learning callbacks. Fixed to reuse bio-stack's bus.
- Bio-stack construction failure now propagates instead of silently degrading to a partial agent.

## [0.4.0] - 2026-04-19

### Added

- **Input standardization.** Unified input handling across all simulation modes (generative, DM, interactive, fixture). `PerceptSource` protocol with 4 implementations.
- **DM interactive mode.** Free-text roleplay between choices. Campaign runs on thread so stdin reader accepts input.
- **Rich menu system.** `maxim` (no args) launches interactive menu with campaigns, chat, doctor, help.
- **NAc suppression in interactive mode.** Tool-outcome learning gated on `get_interactive_mode()` to prevent human-directed actions from corrupting causal models.
- **Scale validation.** 20/20 seeds, p = 3.87e-6. Cross-session learning is not a fluke.

### Fixed

- Display/interactive globals now reset between menu sims (`reset_sim_display_state()`).
- DM campaign thread ordering: campaign runs AFTER stdin reader starts.
- Stall detector disabled in interactive mode (nudge prompts contained adversarial probes).

## [0.3.2] - 2026-04-18

### Added

- **Bidirectional interactive mode.** Raw terminal input with in-panel rendering, `request_interaction` agent-to-user prompting, `set_scene` dynamic scene header, `/pause` `/resume` `/display` commands, scrollable log with bio trace dimming, end-of-sim review prompt.

### Fixed

- Display corruption from `print()` calls during Rich Live panels.
- Stdin contention between display thread and input reader.
- Tool schema validation for JSON schema vs flat tool formats.
- LLM prompt context truncation for long conversations.

## [0.3.1] - 2026-04-18

### Added

- **Interactive UX fixes.** `RequestInteractionTool` honest reporting, narrator fallback immersion, handler logging, story context truncation, `MaximDisplay` → `sim_logger` wiring, prompt cleanup.
- **4 introspection tools.** `nac_stats`, `memory_pressure`, `loop_stats`, `pain_triggers_active` — agent can reason about its own learning state.

## [0.3.0] - 2026-04-17

### Added

- **Cross-session learning without fine-tuning — demonstrated across all 3 tiers.** 41/41 hypotheses confirmed across 4 experiments.
- **SEM Learning Loop (5 stages).** Cerebellum activation in BioStack, distribute_reward wiring, success reactions, pain spike episode boundary.
- **Valence Annotation (Stages 1-3).** Episode.valence, Edge.metadata["valence"], spreading_activation(propagate_valence), retrieve_on_cue(include_valence).
- **Behavioral Convergence Wiring (4 stages).** Valence in PromptAssembler, observe_episode_event in agent loop, energy→Reaction bridge, food/water/poison SEM specs.
- **Bio-Stack Unification (Waves 0-3).** `build_bio_stack`, `build_pain_bus`, `build_memory_hub`, `build_default_network`, `build_executor` — all canonical construction sites with structural enforcement.
- **Substrate P0-P4 complete.** Recognition, reward modulation, episode binding, channel integration, persistence/snapshot, cross-modal binding — all shipped.
- **LLM Path Refinement (Plans 1-4).** Typed errors, fast failover, `_MaximPeerBackend`, reactive peer mesh with auto-drain.

## [0.2.1] - 2026-04-10

### Changed

- **Re-publish of 0.2.0 contents.** No functional changes from the 0.2.0 draft. The 0.2.0 version slot on PyPI was burned by an earlier upload+delete cycle (PyPI version numbers are immutable even after deletion), so this patch bump is the smallest version that could be published.

## [0.2.0] - 2026-04-10 — Research Preview

**Versioning note:** This release was originally drafted as 1.0.0 and the entries below describe that work. After a deep architectural review on 2026-04-10, the 1.0 label was pulled and reissued as a 0.2.0 research preview. The reasoning: the bio-inspired stack is currently half-earned (NAc and Cerebellum implement genuine analogs of their brain namesakes; ATL, Angular Gyrus, SCN, and Default Network use the vocabulary without the cross-region mechanisms), and shipping 1.0 would lock in stability promises before the percept-substrate refactor that closes that gap. The 1.0 label is now reserved for the version that demonstrably improves on a task across sessions without fine-tuning the underlying LLM. See [docs/plans/archive/substrate_plan.md](docs/plans/archive/substrate_plan.md) for the original 0.3 → 0.4 → 0.5 → 1.0 narrative (the plan has since been split into focused sub-plans under [docs/plans/](docs/plans/README.md)).

The work documented below is real and shipping in 0.2.0 — only the label changed.

## [Original 1.0.0 draft — shipped as 0.2.0] - 2026-04-09

### Added

- **Expanded SEM component library** — 54 seed components across 7 categories (bodies, creatures, environments, items, npcs, vehicles, weapons). Covers fantasy, cyberpunk, sci-fi, horror, historical, modern, and devops genres.
- **SEM entity wiring in DM campaigns** — campaigns now instantiate live SEM entities at startup. NPCs and world objects have real sensors, affordances, and failure modes. Registry refs (`ref: npcs/guard`) with optional overrides.
- **Event subscription system** — `maxim.on("tool_call", callback)` with typed payloads (`ToolCallEvent`, `PainSignalEvent`, `MemoryCaptureEvent`, `PromptEvent`). Bridged to internal AgentBus.
- **Custom tool registration** — `@maxim.tool` decorator and `maxim.register_tool()` now wired into runtime. Tools injected into all `run()`/`imagine()`/`campaign()` calls.
- **4 new DM campaigns** — Wizard's Tower (fantasy), Server Breach (devops), Haunted Manor (horror), Space Station Crisis (sci-fi).
- **Context manager protocol** — `AgentPool` and `Session` support `with` statements for automatic cleanup.
- **Return type annotations** — all `maxim.create.*` and `maxim.load.*` functions return typed objects instead of `Any`.
- **`ComponentNotFoundError`** — custom exception for missing SEM templates (was generic `KeyError`).
- **Exception renames** — `MaximConnectionError`, `MaximMemoryError`, `MaximRuntimeError` no longer shadow Python builtins. Old aliases removed.

### Changed

- **CLI restructured** — 70+ flags organized into 11 argparse groups (core, cloud, autonomy, memory, hardware, agentic, exploration, simulation, debug, benchmark, utilities). `--internet-access`/`--no-internet` now mutually exclusive.
- **`configure()` validates inputs** — warns on out-of-range verbosity, unknown show channels, unknown debug subsystems.
- **`model=` parameter now overrides env vars** — `setdefault` replaced with direct assignment in `run()`/`imagine()`/`campaign()`.
- **Observe dispatch deduplicated** — shared `query_observer()` between `Session.observe()` and `maxim.observe()`.
- **Atomic writes** — model persistence and markdown report saves now use tmp+fsync+replace.
- **Deferred numpy/scipy imports** — `response_output.py` no longer eagerly loads scipy on `import maxim.utils`.
- **`load.nac()`/`load.atl()` standardized** — both now check file existence before loading (was inconsistent).

### Fixed

- `maxim.on()` and `maxim.register_tool()` were no-ops — callbacks/tools never reached the runtime.
- `@maxim.tool` decorator missing thread lock on `_pending_tools` append.
- `_inject_pending_tools()` didn't clear the list — tools double-registered on subsequent calls.
- Silent `except Exception: pass` in `session.research()` — now logs warning.
- `--sim-report` silently ignored without `--sim` — now validated.
- All `llm-local` references updated to `llm-llama` (7 locations across docs and source).
- Stale CLI defaults in docs (wrong `--mode` default, wrong `--persona` default, non-existent `--prompt-profile`).
- Deprecated `--sim agent` syntax updated to `--sim "goal"` across all active docs.
- Broken `</span>` tags in maxim-operating-modes.html.

## [0.2.0] - 2026-04-08

### Added

- **SEM Component Registry** — reusable entity templates with inheritance and deep merge. Components stored as YAML specs in `~/.maxim/components/` (user) and bundled in the package. 9 seed components across NPCs, weapons, creatures, and environments.
- **DM Encounter Library** — reusable scene + choice templates for campaigns. 8 seed encounters across combat, social, exploration, and puzzle categories. Campaigns reference templates via `template:` key with campaign-specific wiring.
- **Agent Factory + Pool** — multi-agent runtime infrastructure. Independent agents with isolated Hippocampus, NAc, ATL, MemoryHub, and ToolRegistry. Concurrent execution via ThreadPoolExecutor. Thread-safe ToolRegistry.
- **Party DM Runtime** — NPC agents with real memory and learning in DM campaigns. NPCs react to scenes, their dialogue is folded into PC's stimulus, and outcomes are broadcast for hippocampus capture. Per-NPC memory export.
- **Hippocampus recall improvements** — relevance ranking via keyword overlap, observation dedup window (30s default), lightweight `store_observation()` for NPC agents.
- **Interactive Runtime** — universal prompt protocol (8 prompt types, 5 handlers) + Rich terminal display with structured panels. DM campaign extension with character sheet, inventory, encounter info, NPC relationships, and user notes.
- **Generative Architect** — LLM-driven campaign creation with Entity Designer (generates valid SEM specs from natural language), character templates (5 PC archetypes, 6 NPC roles), and architect tools (browse components/encounters, design entities, emit campaigns).
- **Expanded Python API** — 7 new verbs: `campaign()`, `benchmark()`, `research()`, `on()`, `register_tool()`, `register_persona()`, `@tool` decorator. Structured result types: `CampaignResult`, `BenchmarkResult`, `ResearchResult`, `EventHandle`.
- **Split persistence protocols** — `EpisodicStore`, `CausalStore`, `SemanticStore` protocol classes with `File*Store` defaults. Foundation for Mother Maxim's database backend.
- **Cloud provider profiles** — 10 new builtin LLM profiles: Gemini (2), Groq (2), Together (1), Fireworks (1), Mistral (2), DeepSeek (2). Zero new backend code — all use existing OpenAI-compatible endpoint.
- **`metadata: dict` field** on `EpisodicMemory` for extensible per-memory metadata (domain tags, contribution source, tenant ID).
- **Package infrastructure** — `py.typed` (PEP 561), `__main__.py` (`python -m maxim`), bundled data in `src/maxim/_data/`.

### Changed

- **Data paths** — all user data now writes to `~/.maxim/` (override via `$MAXIM_DATA_HOME`). Bundled defaults ship in `src/maxim/_data/`. 28+ source files migrated from CWD-relative `data/` paths.
- **GPU detection** — moved from import-time subprocess to lazy `gpu_detect.py` called from `cli.main()`. `import maxim` no longer has side effects.
- **Import hygiene** — `selfy.py` import-time side effects (`mp.set_start_method`, `PYOPENGL_PLATFORM`, GPU detection) moved to lazy `_setup_hardware_env()`.
- **Persistence safety** — 13 hand-rolled JSON persistence patterns replaced with `atomic_write_json()`.
- **Thread safety** — locks added to `ToolRegistry`, `narrative_transcriber._class_registry`, `lane_backends._active_routers`, `gpu_detect._detected`.
- **Version constraints relaxed** — `requires-python >=3.10` (was 3.12), `numpy >=1.26` (was 2.2), `scipy >=1.11` (was 1.15).
- **`rich` moved to core dependency** (was optional `[ui]` extra).

### Fixed

- Unclosed file handles in `provenance/store.py` and `sim_logger.py` (added `__del__`/atexit cleanup).
- `print()` in library code (`mesh_trace.py`) replaced with `logger.warning()`.
- Duplicate `llm-local` / `llm-llama` dependency removed.
- Pre-existing persona count test updated for `dungeon_master` + `adventure_architect`.

## [0.1.0] - 2026-04-06

### Added

- Initial release with bio-inspired cognitive architecture.
- 5-agent pipeline (Perception, Memory, Exec, Goal, Statistician).
- Biological memory systems (Hippocampus, ATL, NAc, SCN, Angular Gyrus).
- SEM protocol for embodiment (Entity, Sensor, Modulator).
- DM campaign system with 4 hand-authored campaigns.
- Simulation benchmarking with multi-model comparison.
- Verb-based Python API (run, imagine, connect, diagnose, observe, configure).
- Remote peer management (update, restart, LLM hot-swap).
- Doctor diagnostics with platform detection.
