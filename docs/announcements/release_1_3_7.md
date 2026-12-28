# pymaxim 1.3.7 — "What stays home"

**Released 2026-12-29 (UTC).** `pip install --upgrade pymaxim`

1.3.7 is an early security release. It tightens what may be sent to a cloud model, what a link in a project folder can
reach, and which requests may pass through a proxy. It also makes Claude work again on a fresh install, counts Claude
spend in full, and shows the model what its `search_code`, `bash` and `run_tests` calls returned. It carries no new
behavioural claim. Some setups need a change: read [Upgrading](#upgrading) first if you run Maxim behind a proxy, use
only cloud models, or link your workspace folder.

## Security

The full text is in the Security section of the
[CHANGELOG](https://github.com/dennys246/Maxim/blob/v1.3.7/CHANGELOG.md). In short:

**What a cloud model is sent**

- **The safety review of code uses self-hosted models only.** With none, the built-in patterns decide alone, so a run
  that uses only cloud models no longer gets a model's review.
- **A command's output is withheld from cloud models wherever it is repeated**, under every redaction policy: in
  history previews, and in copies read back from memory, reflections and summaries.
- **Files Maxim reads ahead for a typed request follow the redaction policy.** `standard` and `strict` withhold them;
  `relaxed` sends them.
- **Setting up your own leader after a cloud model now takes effect.** The saved cloud model stayed in charge, so text
  could still go to the provider. If you switched with an earlier version, see [Upgrading](#upgrading).
- **The names of the objects the camera sees are private** under `standard` and `strict`.
- **Remembered text inside an otherwise open tool result is withheld on its own**, so the rest of the result is still
  sent.
- **A simulation campaign no longer sends a tool's raw result** to a model to work out what the player chose.

**Local servers and proxies**

- **Maxim's own requests to this machine never go through an HTTP proxy.** If you ran an earlier version behind a
  proxy, rotate your keys: see [Upgrading](#upgrading).
- **A model server marked `allow_local_endpoints` is held to its `base_url`**: a redirect to another scheme, host or
  port is refused.
- **A Maxim peer reached over `http://` through a proxy no longer counts as self-hosted**
  for the safety review. Add the host to `NO_PROXY` to restore it.
- **The robot connection's proxy check works with `websockets` 16 and later.**
- **The leader proxy bounds what an unauthenticated client can hold**: idle and slow connections are closed after 30
  seconds, and the number of open connections is capped.
- **`maxim peer test <url>` and `maxim doctor --as peer <url> --retry` send your saved key only to the leader Maxim is
  configured to use.** `maxim peer test` takes `--key` for a different address, and says on a 401 whether a key was
  sent.

**Files**

- **A linked `.maxim_workspace`, workspace subfolder or containment root is refused**, in every operational mode, and
  Maxim's own notes and plan files are never read or written through a link
  ([#1811](https://github.com/dennys246/Maxim/issues/1811)).
- **`search_code` applies the allowed directories to every file it finds**, as `read_file` and `glob` do.
- **Response, transcription and prompt files are no longer read from the launch directory**, and the webhook API
  server no longer loads a `.env` file ([#1825](https://github.com/dennys246/Maxim/issues/1825)).
- **A simulation whose sandbox cannot be built refuses to start** instead of running without one
  ([#1596](https://github.com/dennys246/Maxim/issues/1596)).

**`maxim doctor` now checks this install against Maxim's published security advisories**
([#1295](https://github.com/dennys246/Maxim/issues/1295)) and names the fixed version and the upgrade command. It makes
one unauthenticated request to `api.github.com`, at most once in 24 hours, and sends no version or host detail. To turn
it off: `maxim config set doctor.advisory_check false`. Published advisories are listed on the
[security page](https://github.com/dennys246/Maxim/security/advisories).

### Limits to know about

- A server set as a lane's remote URL counts as your own. Do not put a cloud vendor's address there.
- A self-hosted `https://` server addressed by host name is not recognised as self-hosted for the safety review, so the
  built-in patterns decide. A private IP address or `localhost` is recognised.
- A model's own rewording of private text is not detected, and neither is a command's output that was saved to a file
  and read back.
- `track_target` still shows a cloud model whether its target is a person.
- The local log can hold remembered text when a search alias ran `memory_recall`.

## Claude and other cloud models

- **The Claude backend works on a fresh install again** ([#2040](https://github.com/dennys246/Maxim/issues/2040)). With
  1.3.6, a fresh install of the `llm-anthropic` extra got an `anthropic` version Maxim cannot use. The extra is now
  capped at `anthropic<1`.
- **Cloud models run again from `--llm` and from the console's cloud setup**
  ([#2043](https://github.com/dennys246/Maxim/issues/2043)), and `--cloud-budget` and `cloud.session_budget_usd` cap
  every router that may use a cloud.
- **Claude spend is counted in full** ([#2053](https://github.com/dennys246/Maxim/issues/2053)). Cache writes were never
  billed and cache reads were subtracted twice, so spending caps were enforced against a number that was too low. The
  built-in prices for Haiku 4.5 and Opus 4.6 are corrected.
- **An empty reply no longer triggers a second, unbilled call**
  ([#2052](https://github.com/dennys246/Maxim/issues/2052)). With a single provider, a model that answers nothing now
  shows as unavailable.
- Known limit: a cloud model still runs with the default `llm.n_ctx` of 8192 tokens
  ([#2045](https://github.com/dennys246/Maxim/issues/2045)). Raise it with `--llm-n-ctx`.

## What the agent sees

- **The model sees what its repository tools returned** ([#2057](https://github.com/dennys246/Maxim/issues/2057)).
  `search_code` shows each match with its file, line and context; `bash` and `run_tests` show the exit code and the
  start and end of the output; a file too long to show whole says so.
- **A tool's result no longer reaches the model as something a person said**
  ([#835](https://github.com/dennys246/Maxim/issues/835)), and a result that arrives together with a new input is shown
  instead of dropped ([#1721](https://github.com/dennys246/Maxim/issues/1721)).
- **A timed-out model call is retried with twice the limit it really had**, up to 30 minutes
  ([#1352](https://github.com/dennys246/Maxim/issues/1352)).
- **On a machine with no GPU, the model set with `maxim config set llm.profile` is kept**
  ([#1806](https://github.com/dennys246/Maxim/issues/1806)).

## Simulation reports

- **Latency and lane figures are that session's own calls** ([#1265](https://github.com/dennys246/Maxim/issues/1265)).
- **The run-evidence stamp says how the agent's state began and counts operator text and prompt answers**
  ([#1944](https://github.com/dennys246/Maxim/issues/1944)).
- **Reports stamp which semantic components were built and how each agent turn ended.**

## Devices (experimental)

New in the device registry ([#1806](https://github.com/dennys246/Maxim/issues/1806)):

- `maxim embody <name>` checks a registered robot, shows the plan, then launches it.
- `maxim discover` finds robots on the local network, and `maxim device relocate <name>` finds a pinned robot whose
  address changed.
- `--require-media` refuses a robot run that would have no camera.

## The Console

- **The wheel bundles the maxim-pulse Console v0.4.4** (commit `9af8a57`), unchanged from 1.3.6.

## Evidence

Behavioural claims live in the
[ledger](https://github.com/dennys246/Maxim/blob/v1.3.7/docs/plans/behavioral_graduation_candidates.md); none changed
status.

- **No new behavioural claim.**
- **T1-2** (Exp 37) is out of date (STALE). It ships under `release-1.3.7-T1-2` in
  [evidence_exceptions.json](https://github.com/dennys246/Maxim/blob/v1.3.7/docs/experiments/evidence_exceptions.json)
  and carries no EARNED claim. Its re-test is owed before 1.4.0.
- **T1-13, T1-14 and T1-15** stay PARTIAL: their gain over a no-memory baseline is not shown.
- **The Exp 38 and Exp 40 "dominance" result is being withdrawn**
  ([#2056](https://github.com/dennys246/Maxim/pull/2056)): the harm in those runs never reached the agent, so they do
  not test the question. Do not cite them.
- **New runs are not comparable with old ones in three ways.** The same `--seed` gives a different sequence
  ([#1305](https://github.com/dennys246/Maxim/issues/1305)); prompts now carry tool results
  ([#2057](https://github.com/dennys246/Maxim/issues/2057)); Claude token totals now include cache reads and writes
  ([#2053](https://github.com/dennys246/Maxim/issues/2053)).

## New warnings

**1.3.7 adds no Python `warnings` warning.** Several log warnings are new. These are the ones you are most
likely to see:

- at a run's start, when this install is affected by a published advisory, has not been checked for 7 days, or has never
  been checked. Run `maxim doctor` once after upgrading to clear the last case;
- when the safety review finds no self-hosted model, so the built-in patterns decide alone. A run that uses only cloud
  models logs it once;
- when the leader proxy has reached its limit of open client connections;
- when a response or transcription file is found in the launch directory and ignored;
- when a saved cloud model is used instead of a configured leader;
- when a lane's key file is not UTF-8 text, so no key is used. Such a file used to stop Maxim from starting.

## Known open defects

These ship under committed owner exceptions
([silent_wrong_exceptions.json](https://github.com/dennys246/Maxim/blob/v1.3.7/docs/plans/silent_wrong_exceptions.json)),
each with the change that fixes it.

Silent-wrong:
- [#1788](https://github.com/dennys246/Maxim/issues/1788): a tool's duration never reaches NAc, so no energy cost is booked.
- [#1811](https://github.com/dennys246/Maxim/issues/1811): the per-mode write limits are not enforced by the file tools.
- [#1969](https://github.com/dennys246/Maxim/issues/1969): an agent acquires an entity's tools only on one code path,
  and releasing the entity leaves its tools behind.
- [#2055](https://github.com/dennys246/Maxim/issues/2055): in an LLM-driven simulation, using a scene object does not
  affect the agent's body, yet the run records a success.
- [#2058](https://github.com/dennys246/Maxim/issues/2058): a tool called by some of its alternative names runs, but the
  agent is not prompted with its result.

Security:
- [#1342](https://github.com/dennys246/Maxim/issues/1342): `maxim.run()` can write and read anywhere under the working
  directory.
- [#1632](https://github.com/dennys246/Maxim/issues/1632): a leader's llama-cpp-server holds its own local key, not the
  mesh key.

## Upgrading

**Check these first**

- **You ran Maxim 1.3.6 or earlier with a proxy configured** (`HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY` set, or a
  system proxy) and without `localhost` and `127.0.0.1` in `NO_PROXY`: the proxy may have received prompts, replies and
  Maxim's keys. After upgrading, rotate them. If you had no proxy configured, you have nothing to do.
  - The mesh key, if you run a leader: on the leader, run `maxim tunnel key rotate`, restart `maxim`, and show the new
    key with `maxim tunnel key show`. Then run `maxim peer key set` on each peer and paste it.
  - The local server key (1.3.3 to 1.3.6), on every host that ran a local model: stop any running local LLM server,
    delete `~/.config/maxim/llm_server_key` (under `$XDG_CONFIG_HOME/maxim/` if you set it,
    `%APPDATA%\maxim\llm_server_key` on Windows) and restart `maxim`, which creates a new one.
  - Any key you set yourself for a model server on this machine.
- **If you ever ran `maxim peer test` or `maxim doctor --as peer --retry` against an address you do not control**, rotate
  the mesh key (see the step just above), or ask whoever runs your leader to.
- **You set up a cloud model and later switched to your own leader** (1.0.2 to 1.3.6): upgrading does not change your
  saved settings. Set up the leader again, in the Console or with `maxim peer connect <url>`, then restart `maxim`.
  In most cases `maxim doctor` and `maxim peer show` warn while the cloud model can still be used, but do not rely on it.
- **You linked `.maxim_workspace` or one of its subfolders on purpose:** the run now stops with a message naming the
  path. Replace the link with a real folder and move or copy its contents in.
- **You test a leader by a different name or address than the one you connected with:** `maxim peer test` sends no key
  unless you pass `--key`.
- **You use only cloud models and want a model's safety review:** add a self-hosted model.
- **Your local model server redirects**, for example from `http://` to `https://`: set `base_url` to the final URL.
- **You have `anthropic>=1` installed:** reinstall the extra, `pip install --upgrade "pymaxim[llm-anthropic]"`.
- **You set a cloud budget, redaction policy or off switch in your settings:** `cloud.session_budget_usd`,
  `cloud.redaction_policy` and `cloud.enabled false` now reach every cloud model, and spend is counted in full, so a cap
  is reached sooner. A malformed `MAXIM_CLOUD_SESSION_BUDGET` refuses the run.
- **You set `backend` in `llm.json`:** it now applies to local models too.
- **You kept response or transcription files in the launch directory:** move them to `~/.maxim/util/`. If the webhook
  API server read a `.env` file, export those variables in the shell or service that starts Maxim.
- **Your Docker sandbox cannot start** (`--sandbox docker` without a working Docker, or `--sandbox auto` when Docker
  answers but the container fails to start): the simulation now exits with code 2.
  Pass `--sandbox tmpdir` to choose the host sandbox.

**Breaking changes**, each with its migration in the CHANGELOG:

- `--resume-sim` with an unknown or ambiguous session is an error, not a fresh run; so is `--resume-sim` on a scenario,
  campaign, curriculum, `benchmark` or `interactive` simulation. `--resume-sim`, `--goal` and `--sim-mode` are errors
  without a simulation ([#932](https://github.com/dennys246/Maxim/issues/932)).
- An embedder's `submit_context` receives an `accompanying_followup=` keyword, and `StructuredContext.append_cli_input`
  is removed ([#835](https://github.com/dennys246/Maxim/issues/835)).
- `compute_dynamic_duration`, `compute_opposite_position` and `suggest_exploration_direction` in
  `maxim.default_network` need a keyword-only `rng=` ([#1305](https://github.com/dennys246/Maxim/issues/1305)).

**Also changed**

- A `launch.mode` in `robots.yaml` must be an embodied run mode; any other value fails the load
  ([#1806](https://github.com/dennys246/Maxim/issues/1806)).
- Text piped into a simulation no longer counts as the simulation's own answer, so a piped "yes" cannot approve an
  action above the voice ceiling. Resuming a run that was stopped, or that an older version wrote, can also need a typed
  confirmation, and with `--interactive false` it can stall on its opening turn
  ([#1944](https://github.com/dennys246/Maxim/issues/1944)).
- `maxim.load.session` refuses a folder that holds no session report or saved state
  ([#932](https://github.com/dennys246/Maxim/issues/932)).
- The narrator tools `set_entity_sensor` and `damage_component` need their target named. A custom body whose
  reflex calls one of them without a `sensor` or `component` no longer loads
  ([#1123](https://github.com/dennys246/Maxim/issues/1123)).
- `maxim.run(model=...)` refuses an OpenAI-compatible cloud model when the `openai` package is missing.
- `config.json` moves to format 1.8. An older Maxim reads it with a warning.

Full list: [CHANGELOG.md](https://github.com/dennys246/Maxim/blob/v1.3.7/CHANGELOG.md).
