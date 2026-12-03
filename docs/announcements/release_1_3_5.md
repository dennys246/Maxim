# pymaxim 1.3.5 — "Quiet room"

**Released 2026-12-05 (UTC).** `pip install --upgrade pymaxim`

1.3.5 makes the agent's gates hold: plan approval, the framing of untrusted text, and an offline mode the process
enforces. Fewer private words reach the logs and the cloud, and every LLM call now says who made it. It carries no
new behavioural claim. Three changes break on purpose; each is marked in the
[CHANGELOG](https://github.com/dennys246/Maxim/blob/v1.3.5/CHANGELOG.md) with what to do.

## Security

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
- **Private tool output and model replies no longer reach the logs as text**
  ([#1751](https://github.com/dennys246/Maxim/issues/1751),
  [#1775](https://github.com/dennys246/Maxim/issues/1775)), and URLs are reduced wherever text leaves the process
  ([#1801](https://github.com/dennys246/Maxim/issues/1801)).
- **Strict cloud redaction covers every private section of the standalone exec prompt**
  ([#1752](https://github.com/dennys246/Maxim/issues/1752)).
- **Agent file tools can no longer rewrite Maxim's own control-plane files**, and Maxim no longer reads an
  `llm.json` from the directory it was started from ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 0).

## The gates

- **A "yes" at the plan prompt runs the plan, exactly once.** Before, an approval never executed anything in
  production. The prompt shows the tool and parameters that will run
  ([#1185](https://github.com/dennys246/Maxim/issues/1185)).
- **A simulation's response policy now answers its gating prompts**, where the adapter's own default "yes" used to.
- **A model that keeps naming a refused tool no longer loops**: it re-plans at most twice in a row, then the turn ends
  ([#1549](https://github.com/dennys246/Maxim/issues/1549), [#1550](https://github.com/dennys246/Maxim/issues/1550),
  [#1845](https://github.com/dennys246/Maxim/issues/1845)).
- **A goal's tool call is closed**, not proposed on every loop pass, so goals end and RETRY sub-goals retry
  ([#1414](https://github.com/dennys246/Maxim/issues/1414)).
- **An action-less answer from the PFC deliberation no longer wedges the loop**
  ([#1743](https://github.com/dennys246/Maxim/issues/1743)).

## Offline

- **`llm.offline`: an offline mode enforced in the process** (config format 1.5). Set it with
  `maxim config set llm.offline true`. The router runs in-process lanes only, and a cloud, peer or loopback-server
  lane refuses by name with `OfflineRefusal`. Each path that would fetch or spawn (docker, web search, weight and
  voice downloads, SMS) refuses first ([#1315](https://github.com/dennys246/Maxim/issues/1315) items 10a and 10b).
- **A profile you chose is never swapped offline**: a missing one is refused by name. An offline run's `report.json`
  says what it could not do.
- **`maxim.advisor` is checked against AvServ plan 50 §18**, point by point, in
  [docs/user/advisor.md](https://github.com/dennys246/Maxim/blob/v1.3.5/docs/user/advisor.md) §Conformance
  ([#1783](https://github.com/dennys246/Maxim/issues/1783)).

## Routing and identity

- **llm.json `tiers` now apply**, and a routing config that cannot be applied as written refuses the run at start
  (exit 2). Check yours with `maxim doctor` ([#1601](https://github.com/dennys246/Maxim/issues/1601)).
- **A two-model run (`--aut-model`) runs the AUT's own cognition on the AUT's model**, and refuses when that router
  cannot be built. The sim report's cost now counts both models
  ([#1228](https://github.com/dennys246/Maxim/issues/1228)).
- **Every LLM call carries who made it**: the agent id is bound at the run or thread boundary, and each component
  states its role ([#1227](https://github.com/dennys246/Maxim/issues/1227)).
- **`maxim peer connect --cloud` is accepted**, and `peer connect` says what the leader serves
  ([#1780](https://github.com/dennys246/Maxim/issues/1780)). A backend can refuse every proxy with
  `strict_address_check: true` ([#1782](https://github.com/dennys246/Maxim/issues/1782)).

## Robots

- **`robots.yaml` is strict and typed.** A broken file stops a robot run instead of running headless, and a
  networked entry can no longer ask for this machine's camera
  ([#1806](https://github.com/dennys246/Maxim/issues/1806) PR 0 and PR 1a).
- **A `hardware_id:` pin is verified on connect**: an entry that pins one connects only to that robot, and a refused
  connect exits 2 with a fix hint (#1806 PR 1b and PR 1b-ii). Nothing writes `hardware_id:` yet.

## Memory

- **Sleep no longer deletes a record of what a person said without compressing it first**
  ([#1710](https://github.com/dennys246/Maxim/issues/1710)).
- **Embedding saves are atomic** ([#1531](https://github.com/dennys246/Maxim/issues/1531)), and saved id indexes no
  longer follow `PYTHONHASHSEED` ([#1789](https://github.com/dennys246/Maxim/issues/1789)).
- **`maxim.run(learning=True)` recalls memories into its prompt**
  ([#1844](https://github.com/dennys246/Maxim/issues/1844)).

## The agent loop

- **Loop slices 6, 7a, 7b and 8** move sections of `_run_agentic_loop_body` into their own modules, verbatim and
  pinned by characterization tests. The body goes from 2,140 to 936 lines
  ([#1323](https://github.com/dennys246/Maxim/issues/1323)).
- **`bootstrap.run_loop_stack` is the one sanctioned way to start the agent loop.** Every stack component is a
  required keyword, so a forgotten one is a `TypeError`. Talk, `maxim.run()`, the CLI, the robot, the sim's agent
  under test, a sub-simulation and the Minecraft harness all start through it
  ([#1840](https://github.com/dennys246/Maxim/issues/1840)).

## The Console

- **The wheel bundles the maxim-pulse Console v0.4.4** (commit `9af8a57`; contract 0.6.0), unchanged from 1.3.4.

## Evidence

- **No new behavioural claim.**
- **T1-16** stays EARNED (narrow), as in 1.3.4.
- **T1-2** (Exp 37) ships STALE under the committed exception `release-1.3.5-T1-2`; it carries no EARNED claim.
- **T1-13, T1-14 and T1-15** stay PARTIAL (floor matched under BF2).

## Known open defects

These ship under committed owner exceptions
([silent_wrong_exceptions.json](https://github.com/dennys246/Maxim/blob/v1.3.5/docs/plans/silent_wrong_exceptions.json)),
each with the change that fixes it:

- silent-wrong: [#1788](https://github.com/dennys246/Maxim/issues/1788),
  [#1866](https://github.com/dennys246/Maxim/issues/1866), [#1811](https://github.com/dennys246/Maxim/issues/1811),
  [#1867](https://github.com/dennys246/Maxim/issues/1867);
- security: [#1342](https://github.com/dennys246/Maxim/issues/1342),
  [#1609](https://github.com/dennys246/Maxim/issues/1609), [#1632](https://github.com/dennys246/Maxim/issues/1632),
  [#1729](https://github.com/dennys246/Maxim/issues/1729), [#1753](https://github.com/dennys246/Maxim/issues/1753),
  [#1806](https://github.com/dennys246/Maxim/issues/1806), [#1825](https://github.com/dennys246/Maxim/issues/1825).

## Upgrading

- **Breaking changes**, each with its migration in the CHANGELOG:
  - `AgentConfig(with_bio_stack=True)` with `remembers=False` or `learns=False` raises
    `AgentConfigContradiction`. Drop `with_bio_stack`, or keep both flags `True`
    ([#1225](https://github.com/dennys246/Maxim/issues/1225)).
  - LLM-calling components need `role=` (a `CallRole`), and `run_loop_stack` needs `identity=`. A standalone agent
    passes `role=CallRole.AGENT` ([#1227](https://github.com/dennys246/Maxim/issues/1227)).
  - `MaximAgent(shared_router=)` and `ExecAgent(shared_router=)` are required. **`None` now means no LLM**; pass
    `exec_agent.BUILD_OWN` for the old lazy build ([#1228](https://github.com/dennys246/Maxim/issues/1228)).
- **Other changes you may notice:**
  - Plan and confirmation prompts take only a whole yes or no; "ok", "sure" and "go ahead" ask again.
  - A headless PLANNING run now executes allow-listed tools and refuses anything that needs a person. The default
    supervision policy's confidence floor is 0.7 (was 0.8).
  - An `llm.json` with `tiers` or `functions` may now refuse the run; check it with `maxim doctor`. A `config.json`
    that cannot be parsed refuses startup.
  - An existing version 1 semantic embedding file is refused once and the cache starts empty. Semantic similarity is
    off by default.
  - A `robots.yaml` key Maxim does not know, a duplicate key, or a quoted `primary:` is now an error.
  - `safe_agent_name` moved to `maxim.runtime.loop_state`, and `bounded_words` and `RECALLED_WORDS_MAX_CHARS` to
    `maxim.utils.prompt_text`.
  - pymaxim allows rich 14 and 15 ([#1768](https://github.com/dennys246/Maxim/issues/1768)).

Full list: [CHANGELOG.md](https://github.com/dennys246/Maxim/blob/v1.3.5/CHANGELOG.md).
