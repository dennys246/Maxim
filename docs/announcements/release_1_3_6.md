# pymaxim 1.3.6 — "Who said it"

**Released 2026-12-17 (UTC).** `pip install --upgrade pymaxim`

1.3.6 makes the agent's prompt say who each line's words came from: a person typing at this machine, a voice heard
in the room, a tool, or a simulation. Words nobody can vouch for are labelled unverified. A voice turn can no longer
run anything above the voice ceiling without a typed "yes", and with interactive mode off a critical prompt that
nobody answers is refused instead of approved by default. Sim reports carry a sealed run-evidence stamp. It carries
no new behavioural claim. Seven changes break on purpose; each is marked in the
[CHANGELOG](https://github.com/dennys246/Maxim/blob/v1.3.6/CHANGELOG.md) with what to do.

## Security

**No new security advisory ships with 1.3.6.** Read the Security section of the
[CHANGELOG](https://github.com/dennys246/Maxim/blob/v1.3.6/CHANGELOG.md) first. In short:

- **A voice turn can no longer run anything above the voice ceiling without a typed confirmation**
  ([#1729](https://github.com/dennys246/Maxim/issues/1729)). A wake-word turn was treated as typed by the operator,
  so a "yes" from a room mic or a TV approved writes. Voice turns are now bound as voice. Single bounded motions and
  speech still run; anything else needs a typed "yes".
- **Prompt lines say who their words came from** ([#1943](https://github.com/dennys246/Maxim/issues/1943)). The
  request, the current-turn lines, held inputs, conversation history and the context pool are labelled by origin;
  voice is tagged `[voice, unverified]` and text nobody can attribute `[source unverified]`.
- **With `--interactive false`, Maxim never reads stdin for a prompt, and text a person types into a running sim is
  bound to that person** ([#1944](https://github.com/dennys246/Maxim/issues/1944)).
- **A second request to the local LLM server queues instead of cutting a running stream short**
  ([#1609](https://github.com/dennys246/Maxim/issues/1609)). A server started by hand, or one left over from an older
  Maxim, still truncates until it is restarted.
- **One rule decides where a prompt section starts**, for both untrusted-text framing and cloud redaction
  ([#1753](https://github.com/dennys246/Maxim/issues/1753)).
- **An OpenAI or Anthropic provider with no `base_url` always dials the SDK's default endpoint**, so a stray
  `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL` in the environment no longer receives the prompt and the API key
  ([#1913](https://github.com/dennys246/Maxim/issues/1913)). To use another endpoint, set `base_url` on the provider
  entry in `llm.json`.
- **Context prefetch reads working-directory files only for a line a person typed at this machine**
  ([#1342](https://github.com/dennys246/Maxim/issues/1342), item 2). A voice transcript, an `api.run` goal, console
  chat or a simulated turn no longer pulls local files into the model's context.
- **Two more API-key shapes are kept out of `maxim config`, `maxim doctor` and the logs**
  ([#1912](https://github.com/dennys246/Maxim/issues/1912)), edges the
  [GHSA-rm3x-grr2-hfff](https://github.com/dennys246/Maxim/security/advisories/GHSA-rm3x-grr2-hfff) fix left.

## A prompt nobody can answer

With interactive mode off, a critical prompt (a plan approval or a safety decision) that gets no answer is
**refused** outside a clean simulation, instead of approved by machine
([#1944](https://github.com/dennys246/Maxim/issues/1944)). The plan-approval prompt, a PLANNING proposal and a
SUPERVISED confirmation all follow that rule. Where a default is used because no one answered, the tool now says so.
In a clean simulation, and with interactive mode on, nothing changes. `--interactive false` scripted scenarios, the
Minecraft harness and headless PLANNING runs now refuse plans they used to approve.

## Run evidence

- **Sim reports carry a run-evidence stamp** (`report.provenance["run_evidence"]`), **sealed at the end of the run,
  with request counts that close** ([#1944](https://github.com/dennys246/Maxim/issues/1944)).
- **A sim report says whether it establishes the model the agent under test ran on** (baseline floors B0b).
- `generate_scenario` builds its model through the router and its call accounting, not a private agent.

## Devices (experimental)

The device registry ([#1806](https://github.com/dennys246/Maxim/issues/1806)): `maxim.devices`, and
`maxim device list | show | check | add | repin | rename | forget` and `maxim connect <name>`. `robots.yaml` has a
locked writer that refuses a broken or newer file. A pinned robot remembers the address its identity was last
verified at and tries it when its configured host does not answer. The `reachy` extra installs
`reachy-mini>=1.8.3,<1.9`, the line the daemon is tested against.

## The loop and its teardown

- A bio stack's end stops the workers it started; a restarted DefaultNetwork hears the bus again; MemoryAgent's
  query threads no longer outlive a run ([#1263](https://github.com/dennys246/Maxim/issues/1263)).
- A simulation's end waits for its agent before it releases anything, and a persistent agent's tools are restored
  after an adventure ([#1866](https://github.com/dennys246/Maxim/issues/1866),
  [#1867](https://github.com/dennys246/Maxim/issues/1867)).
- A simulation whose setup fails releases what it started, and `/new` and `/display` typed alone reach their
  commands ([#1839](https://github.com/dennys246/Maxim/issues/1839)).
- An observation no longer waits in a slot a later tick can overwrite
  ([#1928](https://github.com/dennys246/Maxim/issues/1928)).
- The Minecraft harness and the robot get the enrichment pipeline and thought gate their bio stack builds, and
  every loop entry point states what it leaves out ([#1858](https://github.com/dennys246/Maxim/issues/1858)).

## Peers and the leader

- **Startup prepares only the large lane**, the only one a model call uses
  ([#1781](https://github.com/dennys246/Maxim/issues/1781)).
- A streamed completion through the leader proxy reaches the peer as it is generated
  ([#1898](https://github.com/dennys246/Maxim/issues/1898)).
- A leader starts its own cloudflared tunnel even when the machine runs cloudflared for other tunnels
  ([#1899](https://github.com/dennys246/Maxim/issues/1899)).
- An abandoned OpenAI or Anthropic call ends its blocked read within a quarter second
  ([#1902](https://github.com/dennys246/Maxim/issues/1902)).
- A model hot swap clears the proxy's cached model list before it answers.
- A router build that falls back to the deprecated `peer.yml` now says that it exports the leader key to child
  processes, with the fix.

## World clock

Prompts, two tool results and the SCN-derived renders show time through the perceived-time port, and the
Hippocampus observation window counts the machinery clock (world clock A-pre PRs 2–4).

## The Console

- **The wheel bundles the maxim-pulse Console v0.4.4** (commit `9af8a57`; contract 0.6.0), unchanged from 1.3.5.

## Evidence

Behavioural claims live in the
[ledger](https://github.com/dennys246/Maxim/blob/v1.3.6/docs/plans/behavioral_graduation_candidates.md); none changed
status.

- **No new behavioural claim.**
- **T1-16** stays EARNED (narrow).
- **T1-2** (Exp 37) is out of date (STALE). It ships under
  `release-1.3.6-T1-2` in
  [evidence_exceptions.json](https://github.com/dennys246/Maxim/blob/v1.3.6/docs/experiments/evidence_exceptions.json),
  the first clause under the owner's standing rule for 1.3.x patches, and carries no EARNED claim. Its re-test is
  [baseline floors](https://github.com/dennys246/Maxim/blob/v1.3.6/docs/plans/baseline_floors.md) Stage B4, owed
  before 1.4.0.
- **T1-13, T1-14 and T1-15** stay PARTIAL: they match their floor, but their gain over a no-memory baseline is not
  shown.
- **Experiment runs shift.** Prompts change for non-clean sims and any run with a transcript (the origin labels), and
  every `scripts/survival_world/*` run now gets the enrichment pipeline and thought gate
  ([#1858](https://github.com/dennys246/Maxim/issues/1858)), which the T1-13/14/15 runs (Exp 60/61/62) were measured
  without. A re-run of those rows checks out the commit before #1858; a run on these paths is a new measurement.

## New warnings

**1.3.6 adds no Python `warnings` warning**, so a downstream that runs with warnings as errors sees none new.

1.3.5 added one its notes did not name: `CostTracker.record(timestamp=...)`, `CostTracker.get_totals(now=...)` and
`CostTracker.get_per_provider_totals(now=...)` raise a `DeprecationWarning`, and the value is ignored, because cost
windows run on the wall clock ([#1769](https://github.com/dennys246/Maxim/issues/1769)). Drop the argument.

The `peer.yml` key-export notice above is a log and display warning, not a `warnings` warning.

## Known open defects

These ship under committed owner exceptions
([silent_wrong_exceptions.json](https://github.com/dennys246/Maxim/blob/v1.3.6/docs/plans/silent_wrong_exceptions.json)),
each with the change that fixes it. All but #1788 are due by the 1.3.7 cut.

Silent-wrong:
- [#1788](https://github.com/dennys246/Maxim/issues/1788): a tool's duration never reaches NAc, so no energy cost is booked.
- [#1811](https://github.com/dennys246/Maxim/issues/1811): the per-mode write limits are not enforced by the file tools.

Security:
- [#1342](https://github.com/dennys246/Maxim/issues/1342): `maxim.run()` can write and read anywhere under the
  working directory (its prefetch half is fixed in 1.3.6).
- [#1632](https://github.com/dennys246/Maxim/issues/1632): a leader's llama-cpp-server holds its own local key, not the mesh key.
- [#1825](https://github.com/dennys246/Maxim/issues/1825): response and whisper config are still read from the launch directory.

## Upgrading

- **Breaking changes**, each with its migration in the CHANGELOG:
  - `--cloud-lane` accepts only `large`; `medium` or `small`, or a stale exported
    `MAXIM_CLOUD_LANE_MEDIUM_MODEL` / `MAXIM_CLOUD_LANE_SMALL_MODEL`, refuses the run (exit 2). Use
    `--cloud-lane large <model>`, `--llm <cloud-model>` or `--cloud-fallback <model>`
    ([#1781](https://github.com/dennys246/Maxim/issues/1781)).
  - `simulation_generator.generate_scenario` and `GenerateScenarioTool` take the router to use and a required
    `role=`; the old `llm_profile=` argument is gone.
  - With interactive mode off, a critical prompt nobody answers is refused outside a clean simulation.
    `RequestInteractionTool(...)`, `build_tool_registry(...)` and `SimulationBridge(...)` take a required
    keyword-only `approval_exempt: bool`; pass `True` only for a throwaway simulation agent with no person's
    channel and no hardware ([#1944](https://github.com/dennys246/Maxim/issues/1944)).
  - `SimulationBridge(...)` and the narrator source also take a required keyword-only `loop_slot=`, a `LoopSlot` or
    `NoRunEvidence(reason)`; anything else is a `TypeError`
    ([#1944](https://github.com/dennys246/Maxim/issues/1944)).
  - `ActionFollowup(...)` needs `query_origin=`, and `provenance_of(source)` and `stored_percept_text(...)` need
    `origin=`; held inputs and the context pool carry origins
    ([#1943](https://github.com/dennys246/Maxim/issues/1943)).
  - `AutonomyController(...)` and `AutonomyController.from_dict(...)` take required `tool_resolver=` and
    `voice_max_actions_per_minute=`, and its verdict methods a required `origin=`. `make_text_percept` and
    `PerceptionAgent.process_observation` take a required `origin=`, and an `Agent` or `MaximAgent` subclass that
    overrides `publish_arrival` and calls `super().publish_arrival(...)` must pass `origin=`, or it raises
    `TypeError` ([#1729](https://github.com/dennys246/Maxim/issues/1729)).
- **If you set `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL` on purpose**, move the endpoint to `base_url` on the
  provider entry in `llm.json` ([#1913](https://github.com/dennys246/Maxim/issues/1913)).
- **Restart a leader's LLM server** that was started by hand or by an older Maxim, so a second request queues
  instead of truncating a stream ([#1609](https://github.com/dennys246/Maxim/issues/1609)).

Full list: [CHANGELOG.md](https://github.com/dennys246/Maxim/blob/v1.3.6/CHANGELOG.md).
