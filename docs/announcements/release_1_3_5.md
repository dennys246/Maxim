# pymaxim 1.3.5 — "Quiet room"

**Released 2026-12-05 (UTC).** `pip install --upgrade pymaxim`

1.3.5 makes the agent's gates hold: plan approval, the framing of untrusted text, and an offline mode the process
enforces. Fewer private words reach the logs and the cloud. Every LLM call is now attributed to the agent and role
that made it, or recorded as `unattributed` when none is bound. It carries no new behavioural claim. Three changes
break on purpose; each is marked in the [CHANGELOG](https://github.com/dennys246/Maxim/blob/v1.3.5/CHANGELOG.md) with what to do.

## Security

**Four security advisories are fixed in 1.3.5.** Upgrade, then read each advisory for what to do:

- [GHSA-vqv5-8452-qvm5](https://github.com/dennys246/Maxim/security/advisories/GHSA-vqv5-8452-qvm5): under `strict` (the default) and `standard` redaction, the current percept's heard speech and typed
  input, and some learned-experience tool results, still reached a cloud provider.
- [GHSA-6q46-55c7-j3qr](https://github.com/dennys246/Maxim/security/advisories/GHSA-6q46-55c7-j3qr): the leader proxy's handling of the request target and body framing let a client steer the upstream
  request.
- [GHSA-rjg9-f5r9-7x7p](https://github.com/dennys246/Maxim/security/advisories/GHSA-rjg9-f5r9-7x7p): a provider whose configured `base_url` was blocked fell back to `OPENAI_BASE_URL` or api.openai.com
  with its own key, `--cloud-fallback` sent other cloud providers' keys to api.openai.com, and an explicit provider
  entry could inherit another provider's endpoint or key.
- [GHSA-rm3x-grr2-hfff](https://github.com/dennys246/Maxim/security/advisories/GHSA-rm3x-grr2-hfff): a lane's remote API key (the leader key, in a peer setup) could be written to logs, a doctor row and `maxim config`
  output, and the console
  token to a log through the `maxim serve` startup banner.

**Rotate the key your remote lane uses** if a host ran 1.3.4 or earlier with a remote lane. For the leader key:
`maxim tunnel key rotate` on the leader and restart it, then `maxim peer key set <new key>` on each peer. **Rotate the console token** (`maxim serve --rotate-token`) if `maxim serve` ran with its output going to a log file or a system
journal. On a Reachy Mini, also clear the robot's journal after upgrading (the GHSA-rm3x advisory gives the steps).

Read the Security section of the
[CHANGELOG](https://github.com/dennys246/Maxim/blob/v1.3.5/CHANGELOG.md) first. In short:

- **A refusal is no longer read as a "yes".** The plan-approval parser approved "stop, don't run it" and "not ok".
  Plan approval, action confirmation and the timeout-retry prompt now share one reader: only a whole `yes`, `y` or
  `approve` approves ([#1185](https://github.com/dennys246/Maxim/issues/1185)). A simulation adapter no longer
  answers "yes" on its own ([#1723](https://github.com/dennys246/Maxim/issues/1723)).
- **Stored outside text reaches a prompt only inside an untrusted-content frame**, and a live voice request is
  labelled on its first prompt as heard from an unverified speaker
  ([#1519](https://github.com/dennys246/Maxim/issues/1519)). Invisible format characters in tool output are shown
  as `<U+XXXX>`, and no file write can add one that was not there.
- **The semantic embedding file loads with pickle off** ([#1685](https://github.com/dennys246/Maxim/issues/1685)).
- **Private tool output and model replies no longer reach `MAXIM_LOG_FILE`, stdout or the leader's
  `/v1/debug/logs` as text** ([#1751](https://github.com/dennys246/Maxim/issues/1751),
  [#1775](https://github.com/dennys246/Maxim/issues/1775)). A simulation's own records still keep them.
- **URLs in logs, errors and network replies have their credentials, private paths and query keys removed**
  ([#1801](https://github.com/dennys246/Maxim/issues/1801)). The console chat keeps links whole; see the CHANGELOG.
- **Strict cloud redaction covers every private section of the standalone exec prompt**
  ([#1752](https://github.com/dennys246/Maxim/issues/1752)).
- **Agent file tools can no longer rewrite Maxim's own control-plane files**, and Maxim no longer reads an
  `llm.json` from the directory it was started from ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 0).
  `edit_file` now needs the same approval as `write_file`. The per-mode write limits are still not enforced by the
  file tools ([#1811](https://github.com/dennys246/Maxim/issues/1811), open).
- **No file write can add an invisible character that was not there.** `write_file` saves right-to-left marks,
  zero-width joiners and soft hyphens as visible `<U+XXXX>` text. Real right-to-left or joiner text must come from
  the text an `edit_file` replaces, or be written through `bash`.

## The gates

- **A "yes" at the plan prompt runs the plan, exactly once.** Before, an approval never executed anything in
  production. The prompt shows the tool and parameters that will run
  ([#1185](https://github.com/dennys246/Maxim/issues/1185)).
- **A simulation's response policy now answers its gating prompts**, where the adapter's own default "yes" used to
  ([#1185](https://github.com/dennys246/Maxim/issues/1185)).
- **A run nobody can answer retries an LLM timeout twice, then ends the turn.** This covers headless runs
  (`interactive=False`) and the console. Before, they parked a timeout and never retried. The timeout prompt no
  longer accepts "skip" ([#1185](https://github.com/dennys246/Maxim/issues/1185)).
- **A model that keeps naming a refused tool no longer loops**: it re-plans at most twice in a row, then the turn ends
  ([#1549](https://github.com/dennys246/Maxim/issues/1549), [#1550](https://github.com/dennys246/Maxim/issues/1550),
  [#1845](https://github.com/dennys246/Maxim/issues/1845)).
- **The loop now tells a goal what happened to its tool call.** The call is no longer proposed again on every pass.
  Goals end, and a sub-goal marked RETRY now retries ([#1414](https://github.com/dennys246/Maxim/issues/1414)).
- **The loop no longer stops for good when the agent's think-first step answers with no action.** Such an answer
  used to stay pending forever, so the loop never asked the model again
  ([#1743](https://github.com/dennys246/Maxim/issues/1743)).

## Offline

- **`llm.offline`: an offline mode enforced in the process** (config format 1.5). Set it with
  `maxim config set llm.offline true`. The router runs in-process lanes only, and a cloud, peer or loopback-server
  lane refuses by name with `OfflineRefusal`. Each path that would fetch or spawn (docker, web search, weight and
  voice downloads, SMS) refuses first ([#1315](https://github.com/dennys246/Maxim/issues/1315) items 10a and 10b).
- **A profile you chose is never swapped offline**: a missing one is refused by name. An offline run's `report.json`
  says what it could not do.
- **`llm.offline` works on macOS and Linux only.** On Windows it refuses to start. Native-code network clients are
  refused at their call sites, not by the latch.
- **`maxim.advisor` is checked against what AvServ needs from it.** AvServ's plan 50 sets out a contract in its §18.
  [docs/user/advisor.md](https://github.com/dennys246/Maxim/blob/v1.3.5/docs/user/advisor.md) §Conformance checks
  `maxim.advisor` against it point by point and names the test behind each point
  ([#1783](https://github.com/dennys246/Maxim/issues/1783)).

## Routing and identity

- **llm.json `tiers` now apply**, and a routing config that cannot be applied as written refuses the run at start
  (exit 2). Check yours with `maxim doctor` ([#1601](https://github.com/dennys246/Maxim/issues/1601)).
- **A two-model run (`--aut-model`) runs the agent under test (AUT) on the AUT's own model**, and refuses when that
  router cannot be built. The sim report's cost now counts both models
  ([#1228](https://github.com/dennys246/Maxim/issues/1228)).
- **Every LLM call is attributed to the agent and role that made it**, or recorded as `unattributed` when none is
  bound. The agent id is bound at the run or thread boundary, and each component states its role
  ([#1227](https://github.com/dennys246/Maxim/issues/1227)).
- **`maxim peer connect --cloud` no longer fails as an unknown option.** It records that the URL is public-facing;
  nothing routes on it. And `peer connect` says what the leader serves
  ([#1780](https://github.com/dennys246/Maxim/issues/1780)). A backend can refuse every proxy with
  `strict_address_check: true` ([#1782](https://github.com/dennys246/Maxim/issues/1782)).

## Robots

- **`robots.yaml` is strict and typed.** A broken file stops a robot run instead of running headless, and a
  networked entry can no longer ask for this machine's camera
  ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 0 and PR 1a).
- **A `hardware_id:` pin is verified on connect**: an entry that pins one connects only to that robot, and a refused
  connect exits 2 with a fix hint ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 1b and PR 1b-ii).
  Nothing writes `hardware_id:` yet.
- **Choose a robot by name, experimental.** `maxim --device <name>`, or `$MAXIM_DEVICE`, connects exactly one
  robots.yaml entry or refuses before dialling anything; an unpinned entry needs `--unpinned` with it (and since
  nothing writes `hardware_id:` yet, that is every entry today). Once any entry is pinned, a run selected the old way
  that would land on an unpinned robot is refused unless you pass `--unpinned`. A pinned reconnect that comes back without its camera or microphone
  ends the run rather than continuing blind or deaf ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 1c).
- **Stopping mid-reply no longer gets the app killed.** When the app is stopped while Maxim is waiting on a reply,
  a call to the leader or a peer drops its connection within about a quarter of a second, and no abandoned call holds
  the process past its deadline any more, instead of the app being killed at the robot app host's 20-second grace. A
  Console request cut off at shutdown now gets a 503 instead of a bare 500 ([#1902](https://github.com/dennys246/Maxim/issues/1902)).

## Memory

- **Sleep no longer deletes a record of what a person said without compressing it first**
  ([#1710](https://github.com/dennys246/Maxim/issues/1710)).
- **Embedding saves are atomic** ([#1531](https://github.com/dennys246/Maxim/issues/1531)), and saved id indexes no
  longer follow `PYTHONHASHSEED` ([#1789](https://github.com/dennys246/Maxim/issues/1789)).
- **`maxim.run(learning=True)` recalls memories into its prompt**
  ([#1844](https://github.com/dennys246/Maxim/issues/1844)).

## The agent loop

- **Loop slices 6, 7a, 7b and 8** move sections of `_run_agentic_loop_body` into their own modules, verbatim and
  pinned by characterization tests. The body goes from 2,140 to 902 lines
  ([#1323](https://github.com/dennys246/Maxim/issues/1323); [#1845](https://github.com/dennys246/Maxim/issues/1845)
  moved the last 34).
- **`bootstrap.run_loop_stack` is the one sanctioned way to start the agent loop.** Every stack component is a
  required keyword, so a forgotten one is a `TypeError`. Talk, `maxim.run()`, the CLI, the robot, the sim's agent
  under test, a sub-simulation and the Minecraft harness all start through it
  ([#1840](https://github.com/dennys246/Maxim/issues/1840)).

## The Console

- **The wheel bundles the maxim-pulse Console v0.4.4** (commit `9af8a57`; contract 0.6.0), unchanged from 1.3.4.

## Evidence

Behavioural claims live in the
[ledger](https://github.com/dennys246/Maxim/blob/v1.3.5/docs/plans/behavioral_graduation_candidates.md); none changed
status.

- **No new behavioural claim.**
- **T1-16** stays EARNED (narrow), as in 1.3.4.
- **T1-2** (Exp 37) is out of date (STALE). It ships under the committed exception `release-1.3.5-T1-2` in
  [evidence_exceptions.json](https://github.com/dennys246/Maxim/blob/v1.3.5/docs/experiments/evidence_exceptions.json),
  and carries no EARNED claim.
- **T1-13, T1-14 and T1-15** stay PARTIAL: they match their floor, but their gain over a no-memory baseline is not
  shown.

## Known open defects

These ship under committed owner exceptions
([silent_wrong_exceptions.json](https://github.com/dennys246/Maxim/blob/v1.3.5/docs/plans/silent_wrong_exceptions.json)),
each with the change that fixes it. All but #1788 are due by the 1.3.6 cut.

Silent-wrong:
- [#1788](https://github.com/dennys246/Maxim/issues/1788): a tool's duration never reaches NAc, so no energy cost is booked.
- [#1866](https://github.com/dennys246/Maxim/issues/1866): an adopted agent's tool lease is left unrestored when a run stops, or restored under a live loop.
- [#1811](https://github.com/dennys246/Maxim/issues/1811): the per-mode write limits are not enforced by the file tools.
- [#1867](https://github.com/dennys246/Maxim/issues/1867): a sim's imagined links reach disk at full strength on the persistent-agent path.

Security:
- [#1342](https://github.com/dennys246/Maxim/issues/1342): `maxim.run()` can write anywhere under the working directory, and prefetch reads it outside the tool
  registry.
- [#1609](https://github.com/dennys246/Maxim/issues/1609): a local llama-cpp-server lets any keyed request cut short another client's stream.
- [#1632](https://github.com/dennys246/Maxim/issues/1632): a leader's llama-cpp-server holds its own local key, not the mesh key.
- [#1729](https://github.com/dennys246/Maxim/issues/1729): a room-mic wake-word turn can run effects without typed confirmation.
- [#1753](https://github.com/dennys246/Maxim/issues/1753): framing and cloud redaction use two different rules for where a prompt section starts.
- [#1806](https://github.com/dennys246/Maxim/issues/1806): the device registry, from PR 1d on (PR 1c, robot selection, ships here).
- [#1825](https://github.com/dennys246/Maxim/issues/1825): response and whisper config are still read from the launch directory.

## Upgrading

- **Breaking changes**, each with its migration in the CHANGELOG:
  - `AgentConfig(with_bio_stack=True)` with `remembers=False` or `learns=False` raises
    `maxim.exceptions.AgentConfigContradiction`. Drop `with_bio_stack`, or keep both flags `True`
    ([#1225](https://github.com/dennys246/Maxim/issues/1225)).
  - LLM-calling components need `role=`, and `maxim.runtime.bootstrap.run_loop_stack` needs `identity=` (the agent
    id). A standalone agent uses `from maxim.utils.call_identity import CallRole` and passes `role=CallRole.AGENT`
    ([#1227](https://github.com/dennys246/Maxim/issues/1227)).
  - `MaximAgent(shared_router=)` and `ExecAgent(shared_router=)` are required. **`None` now means no LLM**; pass
    `maxim.agents.exec_agent.BUILD_OWN` for the old lazy build
    ([#1228](https://github.com/dennys246/Maxim/issues/1228)).
- **Also breaking for some callers:**
  - `maxim.agents.WorkingMemorySet.add` requires `provenance=`, a `maxim.utils.prompt_text.Provenance` (operator,
    external or internal) ([#1519](https://github.com/dennys246/Maxim/issues/1519)).
  - Maxim no longer reads `./robots.yaml`, `./llm.json` or `./data/util/llm.json` from the launch directory. Move
    them to `~/.maxim/robots.yaml` and `~/.maxim/config/llm.json`. Maxim logs a warning naming an `llm.json` it
    ignores ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 0).
  - `PolicyType.ASK_ORCHESTRATOR` and `ask_orchestrator()` are removed, and `run_agentic_loop(response_policy=)`
    without `percept_source` is a `TypeError` ([#1736](https://github.com/dennys246/Maxim/issues/1736)).
    `SimulationAdapter(response_policy=)` is required ([#1185](https://github.com/dennys246/Maxim/issues/1185)).
  - `maxim.simulation.interactive` (`run_interactive_sim`) and `simulation_generator.warm_generator` are deleted
    ([#1840](https://github.com/dennys246/Maxim/issues/1840)).
  - `hardware.load_robots_config` and `RobotsConfig.from_yaml` raise `RobotsConfigError` on a broken file, where
    they returned an empty config ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 0).
  - `BenchmarkRunner.write_paper` returns `(path, cause)` ([#1680](https://github.com/dennys246/Maxim/issues/1680)).
  - Setting only `MAXIM_ROBOT_NAME` no longer enters the robot runtime, and `--rob`/`--robo` are ambiguous
    abbreviations ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 0).
  - Once robots.yaml pins any robot, a run that would land on an unpinned one (`--robot`, `$MAXIM_ROBOT_NAME`, or
    no name) is refused with exit 2; add `--unpinned` to run it anyway. A failed connect of a robot chosen by
    `--device`/`$MAXIM_DEVICE`, or of any robot once robots.yaml pins one (even with `--unpinned`), ends the run instead
    of running headless ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 1c).
  - A failed mid-stream read through `maxim.utils.http.stream_post` raises Maxim's typed `HTTPError` subclasses
    instead of a raw `httpx.HTTPError` ([#1902](https://github.com/dennys246/Maxim/issues/1902)).
  - `safe_agent_name` moved to `maxim.runtime.loop_state`, and `bounded_words` and `RECALLED_WORDS_MAX_CHARS` to
    `maxim.utils.prompt_text` ([#1352](https://github.com/dennys246/Maxim/issues/1352)).
- **An explicit llm.json provider entry no longer inherits the active profile's `base_url`, `api_key_env` or
  `api_key`**: one that relied on that needs its own key ([GHSA-rjg9-f5r9-7x7p](https://github.com/dennys246/Maxim/security/advisories/GHSA-rjg9-f5r9-7x7p)).
- **`maxim serve` no longer prints the console token when its output is redirected**; use `maxim serve --show-token`.
- **If FastAPI requests answer 500 after a fresh install:** `opentelemetry-api` 1.46.0 breaks FastAPI 0.165's
  telemetry; 1.3.5's extras exclude it. An existing install holding it can run `pip install -U opentelemetry-api`.
- **Other changes you may notice:**
  - Plan and confirmation prompts take only a whole yes-or-no word (`yes`, `y`, `approve`; `no`, `n`, `reject`,
    `cancel`, `stop`). "ok", "sure" and "go ahead" ask again.
  - A headless run at the PLANNING autonomy level now executes allow-listed tools and refuses anything that needs a
    person. The default supervision policy's confidence floor is 0.7 (was 0.8). This loosens the default for
    `maxim.api` and the Console.
  - A sim report's action totals leave out the markers the loop makes for itself, so they are not comparable with
    earlier reports. `actions.jsonl` stays complete.
  - If you parse logs: `cloud_audit.jsonl`'s `agent` field is now the agent id, and an unbound action's `agent_id`
    is `"unattributed"` instead of `null` ([#1227](https://github.com/dennys246/Maxim/issues/1227)).
  - An `llm.json` with `tiers` or `functions` may now refuse the run; check it with `maxim doctor`. A `config.json`
    that cannot be parsed refuses startup.
  - An existing version 1 semantic embedding file is refused once and the cache starts empty. Running 1.3.4 or
    older on the same state directory afterwards empties the cache again. Semantic similarity is off by default.
  - A `robots.yaml` key Maxim does not know, a duplicate key, or a quoted `primary:` is now an error.
  - pymaxim allows rich 14 and 15 ([#1768](https://github.com/dennys246/Maxim/issues/1768)).

Full list: [CHANGELOG.md](https://github.com/dennys246/Maxim/blob/v1.3.5/CHANGELOG.md).
