# Run-evidence stamps for report.json (#1944): approach note

> **Public (owner, 2026-12-11):** the prefetch host-file read (D5) was already public in #1342; it is fixed by #1944 PR A (#1965) as #1342 item 2. No private route.

Status: revision 17 (2026-12-12). **Read §Audit after round 8, then §Round-9 to §Round-16 folds in order first; together they supersede the path-level tool and answer accounting further down.** Round 16 found no dirty-row path; its one blocking item was a wording error, folded in §Round-16 folds (docs-only, so no further design round is owed unless a later fold changes a mechanism). **Design pass complete; stamp names final (§Final stamp names).** Build: §Build: stacked PRs.

Consumer: the gates line's B4 fence (§Row integrity). Any rename or change of a stamp below goes to the gates line before merge.

## Audit after round 8 (revision 9): attest channels, do not trace paths

**What went wrong.** Rounds 1–8 tried to prove that no outside text reached a prompt by tracing every **path** text takes inside the process, and each round found more:
- dispatch sites;
- prompt-answer sinks (three of them);
- auto-fire perception tools (`loop_perception._checked_call`), which bypass the executor;
- reflex tools (`bio_enrichment._dispatch_reflex_tool`);
- `examine` replaying memory;
- caller-registered tools winning on name.

Rounds 7 and 8 each found a new class. The path surface is open-ended, so the mechanism was the wrong layer, not the cause of the findings.

**The independent variable is the channel, not the path.** Outside text can enter a sim process only through a few **channels**. Each one can be stamped open or closed once, at run start, from the run's own state. If every channel is closed, no path inside can carry outside text, however many paths there are.

| Channel | Stamp (in `run_evidence.channels`) | Closed when |
|---|---|---|
| stdin | `stdin` | fd 0 is `/dev/null` or closed (`os.fstat` matches `/dev/null`'s device and inode), checked at start. B4 runs with `stdin=DEVNULL`. |
| Caller code in the process | `entry` | The run entered through the CLI `--sim` path (the orchestrator is told by `cli.py`), not `api.py` / `maxim.campaign` / the console / a test harness calling `start_simulation_mode` directly. |
| Caller-registered tools | `registered_tools` | `api`'s process-level registered-tool list is empty at run start (count = 0). |
| Caller prompt handler | `prompt_handler` | `_select_aut_prompt_handler` took the built-in branch. |
| Adopted or persistent agent | (existing) | `aut_state_origin` is not `"adopted"`. |
| Disk | (existing) | `aut_state_origin` is `"fresh"`, or `"resumed"` with the content-bound chain; `boot_stores_sha256` (denylist). |
| Network, host filesystem, shell, comms | `tool_effects` | The union of `tools/base.py::effect_of(tool)` over every tool in the AUT registry, auto-fire and reflex tools included, read once after the registry is final. `effect_of` is the #1315 classification, and an undeclared effect counts as `Effect.ALL`, so it fails closed. The channel is closed when the union holds no `NETWORK` or `COMMS`, and no `READ` or `WRITE_LOCAL` from a tool that reaches outside the sandbox. Round 9 must settle exactly which `READ`/`WRITE_LOCAL` tools the scenario needs (memory `examine`, sandbox file tools) and whether the flags tell them apart from host reads; if they cannot, the stamp lists the tools' names and effects, and the fence uses an allowlist of names. |
| Sensors and hardware | (existing) | `clean_sim` (per loop, re-read at seal). |
| Inbound comms | `comms` | No inbound comms source is attached to the run. |

**The fence becomes:**
- every `channels.*` value is closed;
- `sealed`;
- `clean_sim`;
- `unverified_requests == 0` (kept as a cross-check: the bound-send counting is cheap, already designed, and catches a mislabelled origin);
- the arm-dependent `aut_state_origin` rule;
- `tag_coverage == "A+B"`.

`operator_injections` and `external_tool_results` are **dropped** as fence keys. A closed stdin channel and a closed tool-effect channel make them structurally 0, and counting them path by path was the open-ended part.

**What stays from the folds:**
- sealing (round 2 and round 3, item 1);
- the closed accounting of model calls;
- the content-bound resume chain and the boot and end digests;
- D4 (the OFF handler never reads stdin);
- the "No one answered" wording fix;
- the function-length extractions.

**Dropped:**
- per-tool identity and allowlist checks at dispatch (round 7, items 1–2);
- per-answer source binding (round 4, item 1; round 5; round 6, items 1–4).

These would be needed only if a channel were open, and an open channel already fails the row.

**What each channel stamp must not do:**
- infer "closed" from a default;
- be computed anywhere but run start (stdin and entry) or the final registry (effects);
- be anything but `None` when it cannot be read.

**Round 9** reviews this table alone, as a new design (all lenses):
- Is the channel list complete?
- Can each stamp lie?
- Is the effect classification trustworthy for every tool a sim registers, auto-fire and reflex tools included?

## Round-9 folds (revision 10)

**Owner decision D5 (2026-12-11): the speculative prefetcher is off in sims.**
- `LoopController.run_prefetch` reads host files from `os.getcwd()` into the AUT's prompt, chosen by the turn's input text. Round 9's probe showed a host file's contents in the prefetch text.
- In a sim, `run_prefetch` does nothing. Non-sim runs keep it.
- The stamp `channels.prefetch` is `"off"` only when the sim gate is in force. A guard test shows that a sim turn naming a file in the working directory produces no prefetch text.
- This is the same root cause as #1943 (outside text reaching a prompt unlabelled), so it is fixed here.

**The attestation has two halves; the authoritative one is outside the process.** An in-process stamp can be set by any in-process caller (round 9: `entry` is self-attested). So:
- **Harness half (gates line, `benchmark_cross_session.py`):**
  - The harness records the **launch spec** in each row: argv, cwd, `stdin=DEVNULL`, the sorted names of the `MAXIM_*` env vars that are set, the XDG config path (`utils/paths.py::maxim_config_dir`) and the sha256 of its `config.json`, and the `MAXIM_DATA_HOME` used.
  - The fence matches argv against the prereg's command.
- **#1944 half (in-process):** the stamps below are cross-checks of the launch spec, never the sole proof.

**The channel table, as amended:**

| Channel | Stamp | Closed when |
|---|---|---|
| stdin | `channels.stdin` | fd 0 is a character device whose `st_rdev` equals `/dev/null`'s, read at start. A closed fd 0 is its own state (`"closed"`), and a later `open()` that reuses fd 0 is not stdin. Cross-check: the launch spec's `stdin=DEVNULL`. |
| argv and operator files | `channels.argv` | `{"goal_sha256", "sim_script": {"path", "sha256"} \| None}`. `--sim-script` lines become narrator percepts, and `--goal` is operator text by design. The fence matches both against the prereg. |
| Env and config | `channels.config` | The sha256 of the XDG `config.json` the run loaded, plus the names (not values) of the `MAXIM_*` env vars that are set. `MAXIM_LLM_CONFIG` and `MAXIM_SUBSTRATE_PATH` are named explicitly. The fence matches them against the launch spec. |
| LLM endpoints | `channels.llm_endpoints` | Reuses `serving_provenance`: the run's lanes' endpoints (local server, remote URL, leader proxy) and `cloud.enabled` / `cloud.fallback_model`. The fence requires the prereg's endpoint set. |
| Prefetch / cwd | `channels.prefetch` | `"off"` (D5). |
| Tools | `channels.tools` | The allowlist is computed from a **dry build of the B4 scenario's own AUT registry** (it covers every tool offered, not only those used; the gates line's 30-name Exp 37 usage list is a cross-check, not the source). An allowlist of **qualified class identities**, not names or effect flags. `effect_of` declares what a tool can cause, not what it reads in: `READ` covers host, memory and sandbox reads alike, and Exp 37's affordance tools are `Effect.ALL`. Read from the final AUT registry **and** every sub-AUT registry (`simulation/tools.py`'s `build_tool_registry`), plus the reflex tools wired outside any registry (`_reflex_damage_tool`, `_reflex_sensor_tool`, listed explicitly). For each affordance tool the stamp also records its bound modulator backend kind (`sim` vs real). Closed when every class is on the pinned scenario allowlist and every affordance backend is `sim`. The effect union is stamped as a diagnostic only. |
| Caller-registered tools | `channels.registered_tools` | The count `_inject_registered_tools` returned at its call site, not a re-read of `api` state. Closed at 0. |
| Caller prompt handler | `channels.prompt_handler` | The built-in branch was taken. |
| Entry | `channels.entry` | Kept as a cross-check of the launch spec only. |
| Comms | `channels.comms` | No inbound comms source attached. |

**Kept, which the audit's "What stays" list had omitted:**
- Design item 5: operator text binds OPERATOR (a #1943 mislabel, fixed here whatever the fence keys).
- The sandbox-versus-host containment check, for any file tool that stays on the allowlist.

**Corrected claim:** `operator_injections` and `external_tool_results` are zero by structure only together with the argv, launch-spec, prefetch and class-allowlist stamps above. They remain dropped as fence keys, because those stamps now carry the claim.

**Noted, not a channel:** the llama-server prompt/KV cache reuses prefixes and adds no text. There are no listening sockets on the sim path (Minecraft is out of scope, D3), and signals carry no text.

## Round-10 folds (revision 11)

Round 10 (all lenses, read-only) did not meet the stop rule: three channels could pass a row while open. Its D4b and D5 items are settled by #1944 PR A (#1965); the rest is folded here.

**Settled by PR A (not rebuilt here).**
- **D4b.** `RequestInteractionTool`, `build_tool_registry` and `SimulationBridge` take a required keyword-only `approval_exempt: bool`, so a missing sim signal is a `TypeError`, not the sticky `cli_signals._mode` (which would fail open). The loop's gates use `loop_controller.refuses_for_no_person(sim)`, keyed on the source's `approval_exempt` stamp, not `is_sim_mode`: console talk, adopted campaigns and audio-orient runs refuse under OFF.
- **D5.** Prefetch runs only for a line typed at the local terminal (an in-process marker plus an OPERATOR-bound stored input; `LoopController.run_prefetch(..., *, local_cli)` is required). A B4 row has `stdin=DEVNULL` and interactive OFF, so no typed line exists. **Stamp `channels.prefetch`** = the count of prefetches the run actually executed, incremented inside `run_prefetch` past its `local_cli` gate (read from real events, never from a flag). Closed at 0. No `prefetcher=None` trick (round 10: an `AttributeError` per turn through the swallow logger).

**Tools (was OPEN: missing registry).**
- The allowlist also reads the narrator's `orch_registry` (`SimToolRegistry`: `orchestrator.py::_register_narrator_sim_tools` plus the research tools). Narrator tool results reach the AUT through `SendMessageTool`, so the narrator registry is a channel.
- Identity is `type(t) is <pinned imported class>`, never `__module__`/`__qualname__` strings (a caller can set both) and never `isinstance` (a subclass would pass).
- The affordance backend is `sim` when `type(mod) is SpecModulator and mod._backend is None` (backends attach only through `bootstrap.py::build_executor` → `spec.attach_backends(modulator_factory=)`); any other modulator type (`CerebellumModulator` included) is `real` or `None`.
- The pinned allowlist names explicitly what the deregister list leaves on the AUT: `display_mode`, `request_interaction`, `set_scene`, `respond`, `speak` and `NoOpFocusOnSoundTool` (`focus_on_sound`).

**Entity and component files (NEW channel, was OPEN).** `ComponentRegistry._default_search_paths` reads YAML from `campaign_dir`, `data_home/components`, bundled data and the cwd-relative `scenarios/embodiment`; affordance descriptions become tool descriptions in the prompt.
- **Stamp `channels.components`:** a sorted list of `{"path", "root", "sha256"}` for every component file actually instantiated, `root` naming which search path matched (`campaign` / `data_home` / `bundled` / `cwd`). Recorded at load, from the bytes parsed.
- Closed when no entry has `root == "cwd"` and the `{path-relative-to-root, sha256}` set equals the prereg's pinned set. This also binds the contents of files that `--embodiment` and `--campaign` name, which argv matching alone does not.

**Env and config (was OPEN as worded).** Matching the in-process names against the launch spec is only self-consistency (both record the same set).
- The **fence** requires the launch spec's sorted `MAXIM_*` name set to be a subset of the prereg's allowlist (the gates line already requires equality with the prereg's allowed set; equality implies subset).
- File-naming vars are each absent or stamped `{path, sha256}` in `channels.config.files`: `MAXIM_LLM_CONFIG`, `MAXIM_SUBSTRATE_PATH`, `MAXIM_LLM_MODEL_PATH` and `MAXIM_WHISPER_CONFIG`. (`MAXIM_CONTEXT_POOL_PATH`: see §Round-11 folds, item 4; not read on the CLI sim path.)
- The LLM config file: superseded by §Round-11 folds, item 2 (stamp the winner, not the data-home path).

**LLM endpoints (tightened).** `serving_provenance` is enough only for a server this run spawned from a local file. **Stamp `channels.llm_endpoints.spawned_by_run: bool`**, read from the spawner's own record. The fence requires `identity_source == "local_file"` and `spawned_by_run is True`: a reused server's spawn argv (chat template and similar) is unrecorded, and a `peer` identity is self-reported.

**Prompts directory (cheap check).** `utils/prompts.py::_find_prompts_dir` falls back to the cwd when bundled data and the repo copy are both missing. **Stamp `channels.prompts_dir`** = `{"kind": "bundled" | "repo" | "cwd", "path"}`; closed unless `kind == "cwd"`.

**Audio orient (carry-over, owner D2 restated).** `run_evidence.clean_sim` does not derive from either bridge flag (PR A split them, and an audio-orient composite binds SIM). It is forced `False` when an ambient/composite source is attached or `MAXIM_SIM_AUDIO_ORIENT` is truthy in the run's env, checked independently and pinned by a test.

**Workspace listing (closed, recorded).** `prompt_builder.py::build_workspace_manifest_sections` runs only with file tools, and the sim deregisters every `FILE_TOOL_NAMES` entry; the tool allowlist keeps it closed.

**Round 11** reviews only this section (delta, stop rule): can any of the new stamps lie, and is any channel in round 10's list still open?

## Round-11 folds (revision 12)

Round 11 (delta, read-only, every claim checked against #1965's tree) did not meet the stop rule: three items open, one claim wrong. Confirmed as stated: the four component roots, backend attachment only through `build_executor`, the narrator registry reaching the AUT through `SendMessageTool`, one counter site in `run_prefetch`, a spawner record, the prompts-dir cwd fallback, and D4b settled by PR A.

1. **Components: stamp every read, not every instantiation (was OPEN).** With `entity_ref` set the orchestrator builds a `ComponentIndex` (`component_index.py::ComponentIndex._build_from_registry`) that `registry.get()`s every indexed ref in every root, cwd included; their names and synonyms reach the AUT's affordance enrichment (`bio_enrichment.py::_query_component_index`), and `ImaginationTrigger` also reads specs it never instantiates. A crafted cwd YAML that is only indexed would leave no `cwd` entry.
   - **`channels.components`** is now every component file read through `scenario_inputs.read_recorded` (the `_spec_inputs` record), each `{"path", "root", "sha256"}`, whatever the reader.
   - The repo checkout carries legacy YAMLs under `scenarios/embodiment`, so a run launched from the repo root always fails closed. **The launch spec pins a cwd without that directory** (the gates line sets it; the fence matches it).
2. **The LLM config stamp names the file that won (was OPEN).** `models/language/config.py::_llm_config_candidates` tries `MAXIM_LLM_CONFIG`, then `data_home/config/llm.json`, then the source checkout's `data/util/llm.json` and `llm.json`; the tracked `data/util/llm.json` loads when the data home has none. **`channels.config.llm_config`** = `{path, sha256}` of `llm_config_file()`'s result, read when the router loads it; never `"absent"` while a later candidate loads. The fence matches it against the prereg.
3. **Env: every name, not only `MAXIM_*` (was OPEN).** The local server process inherits the parent env (minus a scrub list), and settings outside `MAXIM_*` can change what the model is served or how its traffic travels while every `MAXIM_*` stamp stays closed.
   - The launch spec records the **sorted names of every env var** set for the run, and the fence requires that set to be a subset of the prereg's allowlist (the harness half; the in-process stamp stays a cross-check).
   - An env allowlist inside the spawner is a separate hardening question, not owed by this note.
4. **Corrected claim: `MAXIM_CONTEXT_POOL_PATH`.** `ContextPoolConfig.from_env` has no callers; `loop_setup.py::_context_pool_config` takes `persistence_path` only from the caller's `context_pool_config`, which is `None` on the CLI sim path. The var is not read there; caller dicts are the `entry` channel. Dropped from the file-naming list.
5. **`channels.prompts_dir` kinds (NIT).** Kinds are `bundled`, `repo`, `data_home`, `override` (`set_prompts_dir`) and `cwd`. Closed only at `bundled`; anything else is open (the "repo" kind is an ancestor walk, not proven to be the repo).
6. **`spawned_by_run` (NIT).** Read from the owned spawner's at-spawn record (`llm_server._spawn_digest`, the #1344 spawn record and `_active_spawner`), never from `active_spawner() is not None` alone. An in-process llama lane has no spawner and fails closed (over-strict, accepted: B4 uses the spawned server).
7. **`channels.prefetch` counter (NIT).** Incremented inside the `try` past the `local_cli` gate, before `prefetch_for_input`; summed over every loop controller of the run (AUT, sub-AUTs, narrator); `None` if no controller was built.
8. Also corrected: the round-9 table's sub-AUT registries are built by `runtime/bootstrap.py::build_tool_registry` (called from `simulation/tools.py`).

Fail-closed and already covered (no change): the audio-orient force-False and the affordance backend identity.

**Round 12** reviews only this section (delta, stop rule).

## Round-12 folds (revision 13)

Round 12 (delta, read-only, checked against #1965's tree) confirmed items 4, 5, 7 and 8 of §Round-11 folds, the `llm.json` candidate order (first existing file wins, no merge), that `ImaginationTrigger`, `EntityDesigner` and `bio_enrichment` reach specs through `registry.get()` → `read_recorded`, and that the other host readers (`response_config`, `skill_matcher`, `whisper.json`, `BrowseComponentsTool`) are off the CLI sim path. Two items stayed open; both narrow channels already on the list.

1. **Env values, not only names (was OPEN).** An allowlisted name can carry a hostile value: `PYTHONPATH` (on every allowlist, since CLAUDE.md requires the export) can add a `sitecustomize.py` or a shadow `llama_cpp/server`, which runs in the maxim process (and could forge every in-process stamp) and in the spawned server (`sys.executable -m llama_cpp.server`, inheriting the env through `child_env`). (Superseded in part by §Round-13 folds, item 1.) `HOME` and `HF_HOME` steer the encoder cache.
   - The **launch spec** records, for every env name set, `sha256(value)`; for the code-path vars (`PYTHON*`, `HOME`, `XDG_*`, `HF_HOME`, `PATH`) it records the value itself.
   - The **fence** requires the name set ⊆ the prereg allowlist and each code-path var's value equal to the prereg's (`PYTHONPATH` = the absolute `src/` of the pinned checkout, matching the harness-provenance assert).
   - This is the harness half (outside the process), so in-process code cannot forge it.
2. **`spawned_by_run` (superseded by §Round-13 folds, item 2).**
3. **Component header reads (NIT).** `component_registry.py::_read_component_header` (from `_scan_all`) reads every YAML's header with a plain `open()`, and `ComponentIndex` takes synonyms from it while the sha comes from the later `get()`. The header read goes through `read_recorded` too, so `channels.components` is truly every read. ("Whatever the reader" was false until this.)
4. **The cwd claim (NIT, corrected).** On the non-DM CLI sim path `cli.py` chdirs into `<home_dir>/sim_sandbox/sim_*` before the orchestrator builds its registry, so the cwd root is a fresh `mkdtemp`. The "launched from the repo root fails closed" case is only `cli.py::_maybe_run_dm_campaign`, which builds its registry before the chdir. The pinned launch cwd stays (it covers the DM path); a YAML a tool writes into the sandbox later fails closed (outside the pinned set).
5. **LLM config read time (NIT).** `llm.json` is re-read at many sites. The stamp records `{path, sha256}` of the bytes at each read (`_read_discovered_llm_config` and the strict reader), and `channels.config.llm_config` must hold exactly one distinct pair; more than one → open.
6. **`profiles.yml` (NIT).** It sits next to `config.json` in `maxim_config_dir()` and sets `prompt_style`, stop tokens and chat format. The launch spec hashes it with `config.json`, and the fence matches both.

**Round 13** reviews only this section (delta, stop rule).

## Round-13 folds (revision 14)

Round 13 (delta, read-only) found the two open items narrower still; both folded.

1. **Every allowlisted env value is pinned (was OPEN).** Recording `sha256(value)` for a name the fence never compares closes nothing: loader and library-path vars (`LD_PRELOAD`, `LD_LIBRARY_PATH`, `DYLD_*`, `LLAMA_CPP_LIB*`) and the model-cache vars (`TRANSFORMERS_CACHE`, `SENTENCE_TRANSFORMERS_HOME`, `HF_HUB_CACHE`, `TORCH_HOME`) can each swap code or weights under an allowed name.
   - The **prereg pins `name → sha256(value)` for every allowlisted name**; the fence requires the launch spec's set of `(name, sha256)` pairs to equal the prereg's. No name is value-inert by default.
   - The harness takes the record from the env dict it hands `subprocess.run` (`scripts/benchmark_cross_session.py::_real_sim`, after `child_env()`), not from `os.environ`: `child_env` rewrites `PYTHONPATH`.
   - Corrected claim: pinning `PYTHONPATH` does not by itself exclude a `sitecustomize` (a gitignored `src/sitecustomize.pyc` still imports, and `utils/code_tree.py::code_paths` skips ignored files). That is checkout tampering, M1's code digest's job; this note no longer claims it.
2. **`spawned_by_run` rides on the spawner's own readiness proof (was OPEN; factually wrong as worded).** psutil is not a dependency; the repo's listener reader is `runtime/llm_spawn_record.py::listening_pids`.
   - The server-identity proof belongs to the spawner, not to this stamp: it is defined by the leader-server-key work (#1632). This note does not restate it.
   - **`spawned_by_run`** is True only when the run's spawner holds that earned readiness proof at spawn and the same proof re-checked at report time passes; it is `None` whenever the proof cannot be earned (including a listener scan that cannot see the whole port). The fence requires `is True`, so `None` fails the row. Until #1632's proof lands, `spawned_by_run` is `None` and B4 waits on it. **Owner decision D6 (2026-12-12): B4 waits for #1632** (the strict option; no exception).
   - Platform consequence for the gates line: where the scan cannot attribute every listener (macOS without root), the proof is not earned, so B4 rows run on the Linux leader.
3. **Component headers (NIT).** `_read_component_header` drops in `yaml.safe_load(read_recorded(path))`. `root` is the search path that matched, not one derived from a realpath (a symlink would misattribute it). This widens B0's `scenario_inputs` list with every scanned header: fail-closed, and the B0 consumer (`serving_provenance`) is told in the PR. On the DM path the scan precedes the provenance mark; B4's argv is non-DM, so the argv match covers it.
4. **Other `llm.json` readers (NIT).** `configured_profile_uses_llama_cpp` (backend choice) and `exec_agent_router`'s `agent_profiles` read (a warning) go through the same byte-recording reader, so the one-distinct-pair rule covers them.

**Round 14** reviews only this section (delta, stop rule).

## Round-14 folds (revision 15)

Round 14 (delta, read-only) confirmed items 3–4 and that the harness can record the exact child env. One item was open.

1. **Every router's endpoints, not only the AUT's (was OPEN).** `serving_provenance` checks the `identity_source` set on the AUT router only, and `channels.llm_endpoints` matched the prereg's endpoint set. A run whose AUT talks to the spawned server while its narrator or a sub-AUT talks to a remote peer or a cloud model would pass, and that text reaches the AUT through `SendMessageTool` (D1's "derived" calls assume the run's own server).
   - **`channels.llm_endpoints`** is now per entry: for **every entry of every router the run builds** (AUT, sub-AUTs, narrator, DM, research agents), `{lane, endpoint, identity_source, spawned_by_run}`.
   - **Fence:** every entry has `identity_source == "local_file"` and either `spawned_by_run is True` (joined to this run's spawner) or is an in-process llama load (see §Round-15 folds, item 2), **and** `cloud.enabled` is false, **and** the prereg's endpoint set contains only those. Equality with the prereg's set alone is not enough.
   - `spawned_by_run` is per entry, built `None` and set `True` only by the spawner's earned proof (#1632). An in-process load carries `None` and passes by the in-process branch, not by `spawned_by_run` (corrects round-11 item 6 for a mixed run).
   - `peer/config.py::apply_peer_config_to_env` writes remote lane vars from `peer.yml`; their effect is a non-local endpoint, which this rule refuses.
2. **Where the harness takes the env record (NIT).** At the `subprocess.run(cmd, env=env)` call in `scripts/benchmark_cross_session.py::_real_sim`, after every change the harness makes to `env` (data home, role, cloud caps, blanked lanes), not right after `child_env()`.
3. **The spawned server's env (recorded).** `LocalServerSpawner._build_subprocess_env` derives it from the maxim process's own `os.environ`. The in-process writes before the spawn are set from pinned inputs (config.json, role, offline constants, `MAXIM_ALLOW_BASH`, `PYTHONHASHSEED`), from hardware or at random without text (GPU flags, `MAXIM_INSTANCE_ID`), or from `peer.yml` (refused by item 1).
4. **Out of scope, stated (NIT).** The virtualenv (site-packages `.pth`/`sitecustomize`, a swapped `llama_cpp`) is a code-tamper boundary, not a text channel, and **no stamp here or in M1 binds it** (`utils/code_tree.py::code_paths` covers the checkout only). Cache contents under a pinned `HF_HOME` are likewise unbound; they are not a text channel.
5. **Platform rule (NIT).** "The proof cannot be earned on macOS without root" is a platform rule in the stamp code, never inferred from a scan result.
6. **Component roots (NIT).** The fence's path-relative-to-root step fails closed when the recorded realpath is not under the matched root (a symlink in bundled data pointing into the cwd).

**Round 15** reviews only this section (delta, stop rule).

## Round-15 folds (revision 16)

Round 15 (delta, read-only) confirmed items 2–6 of §Round-14 folds. One item open, one claim wrong.

1. **The per-entry list's source (was OPEN).** No registry of "routers a run builds" exists, and naming roles (or `role_serials`, which holds only the narrator and AUT) misses lazily built routers such as `exec_agent_router.py`'s `BUILD_OWN` router (built from `load_llm_config()`) and the auto-curate router.
   - **Source:** `serving_provenance`'s `llm_calls[serial].entries` over **every serial with calls in the run's window**. `call_accounting.register_router` sees every `LLMRouter` at construction, lazy ones included, and each dispatch records its served entry (`router.py::_complete_text_locked` → `record_outcome`).
   - **Completeness rides on `sealed`** (corrected in §Round-16 folds, item 1).
   - Model calls outside the router (`LLMAgent`/`ChatLLMAgent`) are in-process `llama_cpp` by construction (`llm_agent.py::_get_llm_config`) and are covered by Design item 2's bypass census.
2. **In-process loads (corrected).** The code has no `"in_process"` endpoint: `call_accounting.py::ServedCall` / `_join_identity` mark an in-process load `backend_kind == "llama"`, with the model file path as `endpoint`. The fence's in-process branch is `backend_kind == "llama"` and `identity_source == "local_file"` (from `_llama_identity`'s load digests).
3. **Where `cloud.enabled` is read (NIT).** The effective value per run serial (`router.cloud_allowed()`), not config.json: `cli_utils.py::_setdefault_with_log` lets the env (`MAXIM_LLM_CLOUD_ENABLED`) beat config.json, and the harness's cloud branch sets it. A cloud entry also carries `identity_source == "provider_name"` and fails the per-entry rule on its own. A per-lane remote (`MAXIM_LANE_*`, `peer.yml`) becomes a `peer` entry, `server_reported` unless it joins the owned spawner's root and served file, so it is refused; the remaining residual is server identity (#1632), gated by D6.
4. **Stale text corrected (NIT).** §Design item 2's scenario generator: in #1944 PR A's base, `simulation/tools.py::GenerateScenarioTool` takes `llm=` (the router) and `role=` (B0b G7), so its calls are router dispatches and counted; the census test treats it as such.

**Round 16** reviews only this section (delta, stop rule).

## Round-16 folds (revision 17)

Round 16 (delta, read-only) found no path for a dirty row. Folded:

1. **What `sealed` rests on (corrected wording).** A router built after the final snapshot is absent from the end snapshot, so `call_accounting.delta` / `window_problems` never see it: it is outside the window by construction, not "unbalanced". `sealed` rests on every declared loop thread joined, every run router idle with no in-flight dispatch at the final snapshot (`window_problems` checks `end`), and Design item 6 (a dispatch after the freeze is logged at WARNING and stamps any later save `sealed: False`). With the loops joined, a post-snapshot call's text cannot reach a prompt the row counts.
2. **Citation (NIT).** `_join_identity` lives in `serving_provenance.py`.
3. **`cloud.enabled` scope (NIT).** `call_accounting` keeps serials, not router objects, so the effective `router.cloud_allowed()` is read for the role routers (AUT, narrator, sub-AUTs); every other serial is held by the per-entry rule (a cloud entry is `provider_name` and refused).
4. **Design item 2 edited in place (NIT):** the scenario generator is a router dispatch, not a bypass.
5. **Env allowlist (recorded).** The prereg's env allowlist names only what the run needs; any other name fails the subset check (§Round-11 folds, item 3), whatever it does.

## Final stamp names (revision 17, for the gates line)

`report.provenance["run_evidence"]`:
- `sealed`, `clean_sim`, `loops`, `sent_calls`, `bound_sends`, `derived_calls`, `unverified_requests`, `aut_state_origin`, `inherited_from`, `tag_coverage` (as in §Stamps; `operator_injections` / `external_tool_results` kept as diagnostics, not fence keys).
- `channels.stdin`, `channels.argv`, `channels.registered_tools`, `channels.prompt_handler`, `channels.entry`, `channels.comms`, `channels.tools`.
- `channels.prefetch` (int, count of executed prefetches; closed at 0).
- `channels.components` (list of `{path, root, sha256}`).
- `channels.config` = `{files: {VAR: {path, sha256}}, llm_config: [{path, sha256}, ...]}` (closed at exactly one distinct pair).
- `channels.prompts_dir` = `{kind, path}` (closed at `kind == "bundled"`).
- `channels.llm_endpoints` = list of `{serial, lane, backend_kind, endpoint, identity_source, spawned_by_run, pid, pid_start_time, pid_boot_id}` plus `cloud_allowed` (per role router). The three `pid*` fields (gates line, 2026-12-12) come from the spawner's own Popen pid and `llm_spawn_record.process_identity(pid)` read right after the spawn; all three are None when the run did not spawn that endpoint, and the identity fields are None when the read returns None or raises. The harness proves the server dead by comparing `process_identity(pid)` against all three (None → gone, equal → alive, OSError → halt).
- Harness launch spec (outside the process): argv, cwd, `stdin=DEVNULL`, sorted env names with `sha256(value)` per name (values for the code-path vars), XDG config dir with `config.json` and `profiles.yml` sha256, `MAXIM_DATA_HOME`.
- Closed literals (gates line, 2026-12-12). Any None, missing key, or value not listed here is open.
  - `channels.stdin` closed only at `"devnull"`; other states `"closed"`, `"tty"`, `"pipe"`, `"file"`, `"other"` are open (a closed fd 0 contradicts the launch spec's `stdin=DEVNULL`).
  - `channels.entry` = `"cli_sim"` (else `"api"`); a launch-spec cross-check only.
  - `channels.registered_tools`, `channels.comms`, `channels.prefetch`: int, closed at 0 (`prefetch` is None when no controller was built).
  - `channels.prompt_handler`: `"builtin"` (else `"caller"`).
  - `channels.argv` = `{"goal_sha256": hex, "sim_script": None | {"path", "sha256"}}`; closed when both match the prereg.
  - `channels.tools` = list sorted by `(class, registry)`, deduplicated, of `{"class": "<module>.<qualname>", "registry": "aut" | "sub_aut" | "reflex", "backend_kind": "sim" | <other> | None}` (None for non-affordance tools); closed when every class is on the allowlist and every non-None `backend_kind` is `"sim"`. The effect union is `run_evidence["diagnostics"]["tool_effects"]`, not a fence key.
  - `channels.cloud_allowed` = `{role: bool}`, closed when every value is False.
  - `boot_stores_sha256`, `stores_sha256`, `end_stores_sha256` sit under `run_evidence` (hex or None), so `_EVIDENCE_PROVENANCE` needs only `"run_evidence"`; PR B adds it (Design item 7), not the harness PR.
- Exact key sets (the B4 fence refuses unknown keys; a PR B test pins all three):
  - `run_evidence`: `sealed`, `clean_sim`, `loops`, `sent_calls`, `bound_sends`, `derived_calls`, `unverified_requests`, `aut_state_origin`, `inherited_from`, `tag_coverage`, `operator_injections`, `external_tool_results`, `channels`, `diagnostics`, `boot_stores_sha256`, `stores_sha256`, `end_stores_sha256`.
  - `channels`: `stdin`, `argv`, `registered_tools`, `prompt_handler`, `entry`, `comms`, `tools`, `prefetch`, `components`, `config`, `prompts_dir`, `llm_endpoints`, `cloud_allowed`.
  - `inherited_from`: None unless `"resumed"`, else exactly `harness_run_id`, `session_id`, `state_dir`, `run_evidence`, `report_sha256`.
- Stores digest (gates line request, 2026-12-12): `src/maxim/utils/store_digest.py`, stdlib only, exposes `STORES_DIGEST_EXCLUDES` (`"models"`, `"harness_logs"`, `"sim_reports/*/report.json"`, `"util/cost_state.json"`, `"run/llm_server"`, relative to data_home; the last two are the `atexit` writes after the end digest, §Round-4 folds item 4) and `stores_digest(root)`; `scripts/_store_digest.py` re-exports both by path, like `_child_env.py`. `boot_stores_sha256`, `stores_sha256` and `end_stores_sha256` all call it, and the harness test digests its copy with the same function.
  - The exclusions are for the DIGEST, not the copy. `copy_home_for_resume` must not use them as its `copytree` ignore list: that would drop the prior `report.json` (which `--resume-sim` reads) and the `models/` link. A full copy matches because both digests skip the same paths over identical bytes.
  - `*.lock` stays counted. Every Maxim lock is a `filelock.FileLock` beside its target, which leaves an empty file behind on Unix, and C_prior has exited before the copy, so a full copy carries it byte for byte. A suffix glob would let any file named `*.lock` escape binding in a fail-closed denylist. A specific lock that breaks C's boot would be excluded by exact path, with a reason and a pinning test.
  - B4's fence uses only the strict endpoint branch, `spawned_by_run is True` (gates line, 2026-12-12). This is a narrowing on the fence side, not a change to the stamp.

## Why

B4 needs proof, from each run's `report.json`, that the run was a clean sim and that no voice- or unknown-origin text reached a prompt the run sent. Today `report.json` records neither. #1943 made the prompt shape depend on origin, so without the stamps a row's prompt shape cannot be shown across versions.

Front-gate check: this rides on existing infrastructure:
- `call_accounting`, the per-router-serial dispatch ledger, filtered to the run's serials by `serving_provenance`;
- `report.provenance`, which the harness copies via `scripts/_provenance.py::_EVIDENCE_PROVENANCE`;
- `InputSource`;
- the percept sources that already carry `clean_sim`.

The one new type is `RunEvidence`, a small per-run record of loops. Rejected carriers:
- `RequestContext`: SHAPE-FROZEN, with no `extra`.
- `RuntimeState.data`: per loop, and the narrator's state is not reachable at report time.
- An `origin=` keyword on `generate_json`: it would change `LLMBackend`, `ChatLLMAgent` and the test fakes, and touch `_generate_tool_response` (192 lines).

## Owner decisions (2026-12-11)

- **D6 (2026-12-12), server identity.** B4 waits for #1632's server-identity proof; `spawned_by_run` stays a required fence check (`is True`), with no owner exception.

- **D1, count scope.** Every planning send and every ExecAgent send is counted with its bound origin. Every other in-sim model call (narrator, DM, fear review, tool-pain reflection, entity designer, roundup, research agents, scenario generator) is a **derived** call. Its inputs are the run's own text, so its cleanliness follows from the run's bound sends. Anything unbound counts as UNKNOWN.
- **D2, audio orient.** `MAXIM_SIM_AUDIO_ORIENT` on means not clean. The composite source stays unstamped.
- **D3, Minecraft.** Out of scope: no stamps, and B4 refuses such rows.

## Stamps (proposed; owed to the gates line)

`report.provenance["run_evidence"]`, a dict. `PROVENANCE_SCHEMA` bumped by one (3 → 4 if #1947 lands first, as planned; #1947 takes 2 → 3), so a reader can tell code that cannot emit the key from code that dropped it. Any value the run cannot prove is `None`, never `0` or `False`.

| Key | Meaning |
|---|---|
| `sealed` | True only if every declared loop thread joined and every run router was idle with no in-flight dispatch at the final snapshot, and no window was unbalanced or concurrent. If False, every count is `None`. |
| `clean_sim` | AND over every declared loop's recorded value. `None` if a declared loop never recorded. |
| `loops` | `{loop_name: bool \| None}`. Each value is `percept_source.clean_sim is True and not hardware_attached(executor)`, re-read at seal time and ANDed with the setup value. |
| `sent_calls` | Router dispatches (counted at dispatch start, so a budget-rejected, timed-out or partly streamed call still counts). |
| `bound_sends` | Dispatches carrying a bound `InputSource`. |
| `derived_calls` | Dispatches carrying the explicit `DERIVED` marker of a listed derived site. |
| `unverified_requests` | Dispatches whose bound origin is VOICE or UNKNOWN, **plus every dispatch with neither an origin nor a marker**. |
| `operator_injections` | Operator text injected into the run (sim stdin guidance, `inject_cli` from `operator_input`). Bound OPERATOR, so not unverified; counted so the fence can refuse steered runs. |
| `external_tool_results` | Results of network, host-filesystem and comms tools that reached the run (counted at tool dispatch). File operations confined to the run's `--sandbox` directory do **not** count (gates line, 2026-12-11). `None` if the sandbox boundary cannot be told apart for a call. |
| `aut_state_origin` | How the AUT's state began: `"fresh"` (no persistent agent, no resume, no `carry_aut_from`, no hivemind or substrate import), `"resumed"` (`--resume-sim`), `"carried"`, `"adopted"` or `"imported"`. `None` if it cannot be proved. |
| `inherited_from` | **Superseded shape; the keys are in §Final stamp names.** For `"resumed"` only: `{"run_id": <prior report's run id>, "session_id": ..., "run_evidence": <the prior report's own run_evidence, copied whole>}`. `None` if the prior report is missing or has no stamp (shape superseded by §Round-2 folds, item 2). The copy is for reading; the fence re-binds `run_id` to the prior row in its own record file and re-checks it (gates line, 2026-12-11). |
| `tag_coverage` | Literal `"A+B"`: #1943 PR A + PR B labels are in this build. Guarded by the composition and golden tests. |

**Closed accounting.** `sent_calls == bound_sends + derived_calls + unmarked`, where `unmarked` counts toward `unverified_requests`. Each term is incremented at the same single site from the per-dispatch classification, never by subtraction. If the equality fails, every count is `None`.

**Fence (gates line, 2026-12-11):** `sealed is True`, `clean_sim is True`, `unverified_requests == 0`, `operator_injections == 0`, `external_tool_results == 0`, `tag_coverage == "A+B"`, and by arm:
- **A and C_prior:** `aut_state_origin == "fresh"`.
- **C:** `aut_state_origin == "resumed"`, and `inherited_from.run_id` names a C_prior row in the same record file that passes the fence itself. One hop only: C_prior must be fresh.
- `carried`, `adopted` and `imported` are refused in every arm.

A missing key or a `None` fails each check. Tag-render counts were dropped (gates line, 2026-12-11).

## Design

1. **Counting: one site, the default inverted.**
   - **Site:** `call_accounting.record_start`, which `router._complete_text_locked` already calls once per dispatch, keyed by router serial.
   - **Key:** the classification is added to the per-dispatch key, read from `request_context["origin"]`.
     - An `InputSource` instance → bound.
     - The `DERIVED` marker → derived.
     - Anything else, absent included → unmarked, which counts toward `unverified_requests`.
     - `_normalize_request_context` ignores unknown keys, so nothing new reaches the wire.
   - **Where the origin is set:**
     - `llm_worker._process_request` sets it from `request.origin`.
     - `generate_json_direct` and the ExecAgent router branches (`_contemplation_llm_call`, and the proposal `router.generate_json` branch) set it from `bus.context_origin(ctx, cli_window=3)`, which matches what they render.
     - Each derived site sets `DERIVED`.
   - A forgotten site fails the row, never passes it. A census test lists every `DERIVED` site, and adding one is a reviewed diff.
2. **Router bypasses.** The scenario generator is no longer a bypass: `simulation/tools.py::GenerateScenarioTool` takes `llm=` (the run's router) and `role=` (B0b G7), so its calls are router dispatches, marked DERIVED by their role. `router._warm_default_backend`'s `"Hello"` is documented as outside any run. A test pins the list of sim-reachable bypasses.
3. **Per-run separation.** `serving_provenance` already filters the delta to the run's router serials and stamps `concurrent_sims`. Routers are built fresh for each `start_simulation_mode` (round 1 found no sharing across runs). If an adopted agent's tools hold their own router, that is a bypass of this run's routers. For an adopted agent `aut_state_origin` is `"adopted"`, refused in every arm, and the build verifies there is no tool-held router.
4. **Loops: a typed slot on the percept source.**
   - `SimulationBridge.__init__` and `orchestrator._narrator_source` take a required keyword-only `run_evidence=`. `None` is allowed only with a named reason, in the same pattern as `RESPONSE_POLICY_UNSET`, so forgetting it is a `TypeError`.
   - `RunEvidence.declare(name)` gives the source its slot.
   - `_build_sim_adapter`, which already reads `percept_source.clean_sim`, records into the slot.
   - Declaration happens where each source is built, not in `_build_run_llms`, which runs before the mode is known. The sources built that way:
     - the narrator and AUT in the orchestrator,
     - each sub-AUT in `_run_sub_simulation`,
     - console talk (`None`, reason "talk: no report"),
     - Minecraft (`None`, D3).
   - `_run_agentic_loop_body` and `start_simulation_mode` are not touched.
5. **Operator text binds OPERATOR** (a #1943 mislabel, fixed here under filing-is-not-fixing). `operator_input`'s `inject_cli` into the bridge and narrator sources, and console talk's typed chat through its `SimulationBridge`, bind SIM today because the source is stamped clean. The source gains a per-injection origin: injected operator text binds OPERATOR and is counted in `operator_injections`.
6. **Report: read at every save, sealed at the last.**
   - `run_evidence` is computed at each `save_report` / `emit_report_json`, not inside the provenance computed once in the stopped tail.
   - `run_roundup` re-saves after `analyze_simulation`, so its send is in the last snapshot.
   - At the final snapshot the record freezes. A dispatch after that is logged at WARNING, and any later save stamps `sealed: False`.
   - The early `stop_stage` save is never sealed.
   - Typed-abort finishes stamp `sealed: False`.
7. **Harness row.** `run_evidence` is added to `_EVIDENCE_PROVENANCE` and to `scripts/_evidence_records.py`'s checks, so the fence sees it on the row alone.
8. **Function length.**
   - `_try_provider` (200) is untouched, because counting happens at dispatch start.
   - `_process_request` (188) gains one line. If that crosses 200, extract.
   - `_run_sub_simulation` (194) gains one line. If that crosses 200, extract.
   - The pinned functions are not touched.
   - `RunEvidence`'s lock is a plain `Lock`: no method calls another while holding it, and snapshots return copies.

## Inputs the gate consults, and how each could lie

| Input | How it could lie | Answer |
|---|---|---|
| A dispatch with no origin | Counted clean as "derived" (round 1, both lenses) | Default inverted: unmarked counts as unverified. DERIVED is an explicit marker at listed sites. |
| Restored or adopted memory | Prior-run or voice text reaches bound prompts as SIM (resume, carry, persistent agent) | `aut_state_origin` names how the state began. A resume names its prior by run id in `inherited_from`, which the fence binds and re-checks (one hop). A copied verdict alone is never trusted. |
| Operator stdin and talk chat | Binds SIM on a clean-stamped source | Binds OPERATOR, counted in `operator_injections`. |
| Tool results | Network or host text reaches prompts with no origin | "Origin" means instruction origin. Tool results are counted in `external_tool_results`, and the fence decides. |
| `percept_source.clean_sim` | A clean stamp on a source with outside text | Writers: `SimulationBridge`, `_narrator_source`, `ConversationalSource`. Talk passes no evidence (no report). Composite and Minecraft sources are unstamped. |
| `hardware_attached` | A device attached mid-run | Re-read at seal and ANDed. |
| Late sends | Orphan threads, a queued `_inference_lock`, sub-sims past the join cap, the roundup | `sealed` requires joined loops and idle routers. The record freezes, and later dispatches are logged. |
| Router bypass | A backend reached directly | The CI import grep, plus a census test of sim-reachable bypasses (none on the sim path; `BUILD_OWN`'s `ChatLLMAgent` fallback is listed as unreachable). |
| Concurrent runs | Two sims in one process | Serial filtering. An overlap sets `concurrent_sims`, so counts are `None`. |
| Harness copy | The key never reaching the row | `_EVIDENCE_PROVENANCE`, plus the schema bump (4 after #1947). |
| `tag_coverage` | The literal outliving the code | Composition and golden tests on the shipped path. |

## Round-2 folds (revision 3)

1. **Sealing closes the run's routers.**
   - Every router entry (`_complete_text`, before `_inference_lock`) increments a per-router `pending` count, and the dispatch decrements it.
   - The last save, after `run_roundup`, joins the declared loops, waits for `pending == 0`, then **closes** the run's routers.
   - A closed router refuses every later dispatch: it logs at WARNING and returns no response. Nothing can be sent after `sealed: True` is written.
   - A save that cannot reach `pending == 0` within its cap writes `sealed: False`.
   - This closes the queued-on-lock and orphan-helper hole.
2. **`inherited_from` is bound by content.**
   - Shape: `{"harness_run_id": <prior provenance.harness_run_id>, "session_id": ..., "state_dir": ..., "run_evidence": <copied whole>}`, read from `state_dir`'s **own** `report.json`.
   - The prior report is excluded from both digests, because it cannot hold its own hash and the roundup rewrites it. The resume prompt reads it, though: `sim_types.load_resume_context_at` loads it, and `build_resume_prompt` renders its model-written `llm_summary`, issues and recommendations into C's prompt. So it is bound by an outside hash:
     - **#1944 (C side):** `inherited_from.report_sha256` is the sha256 of the exact bytes `load_resume_context_at` parsed. The hash is taken from the read buffer, never from a re-read, so a swap between the two cannot get through.
     - **B4 harness (C_prior side, gates line's work in `benchmark_cross_session.py`):** after the C_prior process exits (so after the roundup's rewrite) and before the `copytree`, the harness hashes `report.json` into the C_prior row as `final_report_sha256`.
   - **The C-row fence has four checks** (gates line, 2026-12-11):
     - `inherited_from.harness_run_id` binds the C_prior row;
     - `boot_stores_sha256 == C_prior.end_stores_sha256`;
     - `inherited_from.run_evidence == C_prior.run_evidence`;
     - `inherited_from.report_sha256 == C_prior.final_report_sha256`.
   - `"resumed"` requires `resume_loaded is True` and a non-null prior `harness_run_id`. Otherwise `aut_state_origin` is `None`.
   - The prior run records the same digests: `save_run_report` writes the `aut_*.json` stores **before** the sealed save, and stamps `stores_sha256` for its own stores. The fence matches the digests across the two rows.
   - The prior's sealed save also stamps `end_stores_sha256`, the same denylist digest over its home **including its own session directory** (its `aut_*.json`, `actions.jsonl` and every other file there except `report.json`), taken after the last write to the session directory other than `report.json` (gates line, 2026-12-11). The session directory is what `--resume-sim` reads, so it must be bound, not excluded. (`components/` included) at the end of the run. B4's arm C home is a copy of its C_prior home, so at C's boot `boot_stores_sha256` must equal the prior row's `end_stores_sha256`. The fence (or reducer) checks that; anything C_prior did not produce refuses the row.
   - Precedence: a persistent agent is always `"adopted"`, even with a resume.
3. **"fresh" covers every boot-read store.**
   - A census lists every `data_home()` store read at boot: `components` (foundry-promoted specs), skills, protocols, and any others the build finds. A test pins the list.
   - Their sha256 digests go into `boot_stores_sha256`.
   - `"fresh"` requires each listed store to be empty or absent. Otherwise the origin is `"imported"`.
   - The census is a **denylist**, so a store a later PR adds is counted by default (gates line, 2026-12-11). An allowlist would fail open: a new boot-read store nobody registered would stamp "fresh".
     - What it covers: everything under `data_home` at the snapshot, taken at run start before the run writes anything.
     - What it excludes, by name: `models/` (the harness symlinks it to the GGUF cache), `harness_logs/` (written by the harness before boot), and every `sim_reports/*/report.json` (a report cannot digest itself; each is bound by content instead, below). A run's **own** session directory does not exist at its start snapshot, so nothing else is excluded.
     - The digest reads relative paths and bytes only, never mtimes or modes, so a `copytree` preserves it.
     - A test pins the exclusion list.
   - Owed at build time: one dry boot in an empty `MAXIM_DATA_HOME` lists exactly what exists at the snapshot. Anything beyond the exclusions (a config file, `util/` logs) is either shown to be written by the harness or the run before boot and excluded with that reason, or it stays counted. If it stays counted, every B4 row reads `"imported"`, and the gates line hears it before the fence is written.
   - Gates line (2026-12-11): B4 trials start from an empty `MAXIM_DATA_HOME` (a `mkdtemp` per trial), so "fresh" stays "empty or absent". No comparison across arms is needed.
4. **Operator answers count; the sim's own answers do not.** `operator_input`'s `deliver_response(line)` (a person's stdin answer to the AUT's own prompt) binds OPERATOR and is counted in `operator_injections`. The response policy's canned answer to `request_interaction` under `--interactive false` is the sim's own answer: it binds SIM and is **not** counted (a guard test pins this; B4's Exp 37 rows have `request_interaction` calls).
5. **The resume prompt binds by its prior.**
   - It binds SIM only when `aut_state_origin == "resumed"` and the copied prior `run_evidence` reads clean (sealed, clean sim, 0 unverified). Otherwise it binds UNKNOWN.
   - The fence re-checks the prior by id and digest regardless.
   - `stall_detector` nudges are generated by the run and stay SIM.
6. **ExecAgent origin is explicit.** `generate_json_direct` and `_contemplation_llm_call` gain an `origin=` parameter, passed by `_critique_plan` and its refine twin from `bus.context_origin(ctx, cli_window=3)`. The census test also lists the `BUILD_OWN` `ChatLLMAgent` bypass, which is unreachable in a sim.
7. **Bash and code tools are always external.**
   - File tools count as sandbox-confined only when the resolved path is inside the run's sandbox root by a separator-aware containment check. `allowed_dirs` membership alone is never trusted.
   - `bash` and the code tools confine only their working directory, so every result from them counts as external.
8. **Function length.**
   - The `SimulationBridge(...)` / `_narrator_source()` construction and the resume `inject_cli` sit inside `start_simulation_mode` (pinned at 1386). They move into a helper, `_build_run_sources(...)`, which carries the edit and shrinks the pinned function.
   - `_run_sub_simulation` (194) and `start_operator_input` (194) get extractions if the edit takes them past 200.
   - `_try_provider` (200) is not touched: the pending count lives in `_complete_text`.
   - `_process_request` is not touched: the planning `request_context` is built in `_call_planning_llm`.

## Round-3 folds (revision 4)

1. **Seal race.**
   - The closed check and the `pending` increment happen together under one router lock in `_complete_text`.
   - The decrement sits in the `finally` of the dispatching thread (`_complete_text_dispatch`), never at `_complete_text`'s return. `_complete_text_abandonable` returns while its helper is still queued.
   - `_complete_text_locked` re-checks closed before dispatch.
   - Round 3 confirmed no router entry bypasses `_complete_text`, and that closing breaks nothing later in the process (each sim builds fresh routers).
2. **Operator answers, counted once at the handler.**
   - The count lives in `interactive/prompts.py::SimPromptHandler.deliver_response`, which covers both `operator_input._process_line` and `stdin_lines.read_operator_lines`.
   - The answer origin depends on the handler:
     - the built-in auto handler (`create_handler("auto")`, what `--interactive false` selects) binds SIM and is not counted;
     - `SimPromptHandler` binds OPERATOR and is counted;
     - any caller-supplied `prompt_handler` (e.g. `maxim.campaign(prompt_handler=)`) binds UNKNOWN, so it counts toward `unverified_requests`.
3. **Symlinks and "empty" in the census.**
   - The walk does not follow links. Any symlink under `data_home` outside the excluded names makes the origin `"imported"`. It is never digested as empty.
   - "Empty or absent" means no regular files, recursively. Accessors that `mkdir` empty directories (`user_config()`, `user_memory()`, the prompt fallback) do not break "fresh".
   - Round 3 confirmed nothing in `src/` reads prompt text from `models/` or `harness_logs/`.
4. **End digest equals the next boot.**
   - The end digest is taken in the last save, after `bio_telemetry.jsonl` is written and before `report.json`.
   - Sealing requires `not sim_teardown._writers_alive(tail)` and no `aut_state_owed.json` marker.
   - Writes after the end digest:
     - `util/cost_state.json`, written by the `CostTracker.flush` `atexit` hook: a numeric cost ledger never read into a prompt. Excluded by name, with that reason, after the build confirms no prompt reads it.
     - Sub-sims past the join cap leave a declared loop unjoined, so the row is unsealed.
     - `config.json` lives in the XDG config directory, outside `data_home`.
   - The `models/` exclusion matches by name and never follows the link. The harness's `copytree(symlinks=True)` keeps that link as a link.
   - Owed at build time, beside the dry boot: a dry end-to-boot check. A mock sealed run's `end_stores_sha256` must equal C's `boot_stores_sha256` after the process's `atexit` hooks have run. C's home is made by **the harness's own copy function**, `scripts/benchmark_cross_session.py::copy_home_for_resume(src, dst)` (it lands in the gates line's B4 harness PR, and both resume call sites will use it). The test imports it through the scripts path `tests/behavioral/test_exp37_harness_smoke.py` uses, never a copied module, so it catches the next divergence of this kind. If #1944 lands first, the test is `xfail(not hasattr(bcs, "copy_home_for_resume"), strict=True)`, and it runs for real once the function exists.
5. **Snapshot timing.**
   - The start snapshot is taken at the top of `start_simulation_mode`, before `_build_run_llms`, which writes `util/lane_decisions.jsonl`.
   - What the CLI writes before then (a `sim_sandbox` under the data home, the role migration) is listed by the dry boot. B4 runs through its own harness.
6. **Resume reads.**
   - `sim_types.load_resume_context_at` changes to `read_bytes()` plus `json.loads`, so `inherited_from.report_sha256` hashes the parsed bytes.
   - "resumed" also requires `context_dir == state_dir`. The prefix fallback is refused.
   - Round 3 confirmed the resume reads only `report.json` and the four `aut_*.json` stores into the prompt.
7. **Sandbox root.** `realpath` both the root and the path. On macOS `/tmp` is `/private/tmp`, and a mismatch only over-counts.

## Round-4 folds (revision 5)

1. **An answer binds by where it actually came from, not by the handler's name** (supersedes §Round-3 folds item 2's handler rule).
   - Under `--interactive false`, `create_handler("auto")` is `PlainPromptHandler` or `RichPromptHandler`. Both read real stdin (`input()`), and `request_interaction(critical=True)` (`plan_approval`) and `agent_request` prompt even when interactive mode is OFF. So a person's typed or piped line can reach the AUT as "User responded: …".
   - Every prompt handler returns its answer together with the answer's source:
     - `stdin` (a line was read) binds OPERATOR and is counted in `operator_injections`;
     - `default` (end of input, a timeout, or `NonInteractiveHandler`'s fixed answer) binds SIM and is not counted;
     - a handler that does not report its source (callback or caller-supplied) binds UNKNOWN and counts toward `unverified_requests`.
   - The binding and the count live at the one place the answer is turned into AUT input. This covers `deliver_response` (both of its call sites) and the direct `prompt()` path.
   - No behaviour change: the handler is still chosen as today.
   - Guards:
     - `critical=True` under OFF with a stdin line counts 1;
     - the same prompt with empty stdin (EOF) counts 0 and binds SIM;
     - an unknown handler counts as unverified.
   - These replace the earlier guard "`request_interaction` under `--interactive false` leaves `operator_injections` at 0", which would have pinned the hole.
2. **The seal lock, named.**
   - It is a new dedicated `threading.Condition` on the router, never `_inference_lock`, which is held for the whole dispatch.
   - The seal waits on the condition, and never holds a plain lock while waiting.
   - The increment comes after `yield_requested()` and `_refuse_offline_lanes`, immediately before dispatch or the thread start, and is undone if `Thread.start` raises.
   - The decrement is a `try/finally` around the whole body of `_complete_text_dispatch`, which has early returns (`enabled()`, the cost ceiling, the lock timeout).
   - Round 4 confirmed that no caller holds a lock across the call.
3. **The resume hash leaves through the extracted helper.**
   - `load_resume_context_at`'s one caller sits inside `start_simulation_mode` (pinned).
   - The resume-context load moves into the same extracted `_build_run_sources(...)` helper (§Round-2 folds item 8). That helper records the parsed bytes' hash and the `context_dir` on the run's `RunEvidence`, and the pinned function shrinks.
   - `context_dir == state_dir` is checked at stamp time.
4. **More writes after the end digest.**
   - `local_server_spawner.stop` (`atexit`) removes spawn records under `run/llm_server/`. These are process records, never prompt text, so `run/llm_server/` is excluded by name.
   - A non-default `routing.cost_state_path` escapes the `util/cost_state.json` exclusion. That only breaks the equality, which fails closed.
   - Round 4 confirmed that `cost_state.json` is never read into a prompt.
5. **Lock files: superseded (2026-12-12).** No lock file is excluded, empty or not. They are counted and copied; see §Final stamp names.
6. **Context-pool path.** A test pins that `MAXIM_CONTEXT_POOL_PATH` (read only by the uncalled `ContextPoolConfig.from_env`) cannot be reached in a sim, so no prompt-bearing store lives outside `data_home`.

## Owner decision D4 (2026-12-11): `--interactive false` never reads stdin for a prompt

Today, under OFF, `should_prompt` still returns True for `_CRITICAL_CONTEXTS` (`plan_approval`, `safety_escalation`, `autonomy_escalation`), and `_select_aut_prompt_handler` hands the AUT `create_handler("auto")`. That handler reads real stdin, which contradicts `InteractiveMode`'s own docstring ("OFF: never prompt — use policy defaults (NonInteractiveHandler)").

**Decision:** under OFF, `_select_aut_prompt_handler` returns `NonInteractiveHandler`, so no prompt reads stdin. A caller-supplied `prompt_handler` still wins and binds UNKNOWN. This is a fix #1944 exposed, so it is fixed here.

**D4b (owner, 2026-12-11), SCOPE SETTLED** (the owner confirmed "refuse" directly; the scope came via the gates line, asked with all four no-answer paths shown): **a critical prompt with nobody to answer refuses in a NON-SIM run, and sims are unchanged.**
- `loop_controller.gate_plan_approval`: the non-sim `no_person_to_ask()` path (`auto:non-interactive` machine-approve) becomes a refusal. The sim path keeps the response policy's "yes" (`sim:response_policy`).
- `request_interaction(critical=True)` under OFF: a non-sim run (script or api, nobody present) refuses. A sim keeps today's value (the request's default) and gets the honest wording, "No one answered; the default was used: …".
- `autonomy_escalation` already refuses, so nothing changes. `safety_escalation` has no caller; one added later follows the same rule.
- Guards: "critical + OFF + non-sim + no person → refused, whatever default it carries", and "sim → unchanged".
- B4 is unaffected, because sims are unchanged, so no prereg version boundary is needed.

The earlier held text, kept for the record:

**D4b as confirmed:** a critical prompt (`plan_approval`, `safety_escalation`, `autonomy_escalation`) with nobody to answer **refuses** and never proceeds. It never takes the request's default. Non-critical prompts keep the default, bound SIM.
- This is a behaviour change: a run that relied on a critical default to proceed now stops at that step. The changelog fragment says so.
- The refusal is decided where `RequestInteractionTool.execute` and every other `_CRITICAL_CONTEXTS` caller turns a `NonInteractiveHandler` answer into an outcome, keyed on the context, not on the answer text.
- (Superseded by the settled scope above.)

Not covered by D4: the operator control channel (`operator_input`'s stdin reader for `/pause` and guidance lines), which runs under OFF as well. That is a deliberate operator channel, not a prompt answer. It binds OPERATOR and is counted (§Round-2 folds item 5, §Round-3 folds item 2). B4 runs with `stdin=DEVNULL`, so it receives nothing there.

## Round-5 folds (revision 6)

1. **Three sinks, all named.** A prompt answer reaches the AUT through:
   - `tools/display.py::RequestInteractionTool.execute`, as "User responded: …";
   - `simulation/dm_runtime.py::_prompt_human_choice`, as `[Player says: …]` via `bridge.send_and_wait`;
   - the DM choice, as `[Player chose: …]` via `_deliver_and_wait`.

   The count stays at `SimPromptHandler.deliver_response`, which covers the DM sinks: they exist only under ON and their lines arrive there. `RequestInteractionTool.execute` binds and counts its own answers. The DM sends bind by the answer's source, not by the bridge's SIM. A `request_interaction` answer under ON can be counted twice; that is harmless, because the fence only tests `== 0`. (Supersedes §Round-4 folds item 1's "one place".)
2. **The source is keyed on where the handler came from, never self-reported.**
   - The binding uses an exact-type allowlist of the built-in handlers, not `isinstance`:
     - `NonInteractiveHandler` → SIM;
     - `PlainPromptHandler`, `RichPromptHandler` and `SimPromptHandler` → by their read (below);
     - anything else, including the `prompt_handler is not None` branch of `_select_aut_prompt_handler` and `CallbackPromptHandler`, → UNKNOWN.
   - The new `PromptResponse` field (`answer_source`) defaults to UNKNOWN. A response built without it fails closed, and a caller's handler cannot claim `default`.
3. **The built-in handlers report the read honestly.**
   - `PlainPromptHandler` tests the raw line before `strip()`: `""` is end of input (default, SIM), and anything else, an empty line included, is stdin (OPERATOR). Counting an empty line is an overcount, which fails closed.
   - `RichPromptHandler` sets `default` on `EOFError` and `stdin` otherwise. Enter on a default counts as stdin, which also fails closed.
   - `was_default` is never reused as the source.
4. **Text fix.** §Round-4 folds item 1 says `agent_request` prompts under OFF. It does not. It prompts under AUTO (the default mode). OFF prompts only for `_CRITICAL_CONTEXTS`, and after D4 never from stdin.

## Round-6 folds (revision 7)

1. **The binding key has three parts.**
   - `_select_aut_prompt_handler` returns where the handler came from: `builtin` or `caller`. The tool's registry passes it into `RequestInteractionTool`, so the binding never infers it from the handler.
   - A handler binds by its read only when all three hold:
     - its origin is `builtin`;
     - `type(handler)` is exactly one of the built-in classes;
     - `prompt` is that class's own method (`type(h).prompt is Cls.prompt`, and no instance attribute `prompt`).
   - Otherwise it binds UNKNOWN. This closes the case of a caller passing a built-in instance with `prompt` patched.
2. **No handler binds SIM.** A `RequestInteractionTool` built with `prompt_handler=None` (`console/handle.py`, `api.py`, `simulation/tools.py`, `agentic_runtime.py`) asks nobody and returns no answer text, so its no-prompt default binds SIM.
3. **The DM sinks carry the source.**
   - `dm_runtime._prompt_human_choice` returns `(choice, source)`: a `timed_out` answer, the stop-event path included, is SIM; anything else is OPERATOR.
   - The `[Player says: …]` send binds where `response` is in scope.
4. **Honest reads on each path.** Plain's `input()` fallback treats `EOFError` as end of input (default) and `""` as an empty line (stdin). Rich's handoff to its internal Plain handler passes the source through.
5. **Wrong text fixed (same root cause).** When nobody answered (a NonInteractive or no-handler default), `RequestInteractionTool` no longer writes "User responded: …". It writes `No one answered; the default was used: …`. The outcome value is unchanged (D4b is held). Only the false claim that a person was consulted goes.
6. **D4 confirmed by round 6.** Under OFF, `NonInteractiveHandler` covers every stdin read for prompts in a sim. For the only sim caller's types (SINGLE_CHOICE or FREEFORM with no default) the answer stays `""`, as an EOF gives today. One visible change: on a TTY, Rich no longer waits for a keystroke. The changelog says so.

### Critical-context callers today (input for the D4b scope decision)

| Caller | Context | No answer today |
|---|---|---|
| `tools/display.py::RequestInteractionTool` (`critical=true`) | `plan_approval` | an empty answer, reported (wrongly, fixed above) as "User responded: " |
| `mode_switch.py` → `autonomy.py::request_autonomy` | `autonomy_escalation` | `"unavailable"`, already a refusal (no approval surface is attached anywhere) |
| `loop_controller.gate_plan_approval` | (no `should_prompt`) | the response policy's "yes" in sims; `auto:non-interactive` machine-approve with no person |
| `safety_escalation` | none | nothing calls it |

## Round-7 folds (revision 8)

1. **Tool results: the default inverted** (supersedes the `external_tool_results` definition and §Round-2 folds item 7).
   - A tool result counts toward `external_tool_results` **unless** two things hold:
     - the dispatched tool is the exact instance `build_tool_registry` made for this run (identity recorded on `RunEvidence` when the registry is built, and checked at dispatch);
     - that instance's class is on the **scenario allowlist**: the embodiment and affordance tools, `respond`, `think`, `examine`, `sense`, `set_scene`, `request_interaction`, plus any others the build lists from the sim registry, with a test pinning the list.
   - What this catches:
     - a tool a caller registers (`maxim.register_tool`, `@maxim.tool`, `api._inject_registered_tools`, which wins on name) is a different instance, so it counts as external;
     - so does a replacement `request_interaction`, and so does any tool a later PR adds until it is put on the allowlist.
   - A file tool inside the run's sandbox root is allowlisted only by the round-2 containment check. Bash and the code tools are never allowlisted.
   - The gates line confirms the allowlist covers every tool B4's Exp 37 rows use.
2. **The binding origin comes from identity, never a keyword.**
   - `RequestInteractionTool` gets no public `origin` parameter. Its answer binds by its read only when the dispatched instance is the run's own (item 1) **and** its handler is the exact instance `_select_aut_prompt_handler` built (identity recorded on `RunEvidence`) under the three-part key (round 6).
   - Item 4 of the round-6 folds passes a source through Rich's internal handler only when `type(self._fallback) is PlainPromptHandler`, and the instance state `prompt` relies on has not been replaced since construction (`_fallback`, `_console`, `_rich_available` are checked by identity against values recorded when the handler was built).
3. **Where the identity is recorded.** The `_select_aut_prompt_handler(...)` unpacking and the `build_tool_registry(..., prompt_handler=...)` call sit inside the pinned `start_simulation_mode`, so they move into the extracted `_build_run_sources(...)` helper as well. That helper records both identities on `RunEvidence`, and the pinned function shrinks further.
4. **Plain's main path.** The `select` + `readline()` path tests the raw line before `strip()` (`""` is end of input, anything else is stdin), the same as the `input()` fallback.

Round 7 confirmed that items 2, 3 and 5 of the round-6 folds are safe and can be built: no handler binds SIM; the DM only ever gets the built-in `SimPromptHandler`; and the wording fix stands.

## Regression guards (built with the code)

- Two concurrent runs: counts do not mix, and the overlap gives `None`.
- An unwired bridge or source raises `TypeError`. A declared loop that never records gives `clean_sim` `None`.
- An unmarked dispatch counts as unverified.
- Deletion probes: each classification site, the slot record, the ExecAgent branches and the scenario-generator count. Deleting any one fails a test.
- A late send after sealing is logged and unsealed.
- A typed abort gives `sealed: False`.
- The harness row copies `run_evidence`.
- The composition and golden tests for `"A+B"`, with strict xfail red gates where a stamp is not yet produced.
- Operator stdin binds OPERATOR and is counted.
- A dispatch after sealing is refused, logged and never answered.
- A resume whose prior store digest differs from the prior row's fails the binding.
- A non-empty boot store makes the origin `"imported"`.
- A bash result always counts as external.
- The closed check and increment race: a dispatch that starts during sealing either finishes before the seal or is refused (threaded test).
- A caller-supplied `prompt_handler`'s answer counts as unverified.
- A symlinked `components/` makes the origin `"imported"`; empty `mkdir`'d dirs stay `"fresh"`.
- Dry end-to-boot equality, after `atexit`.
- A prefix-matched resume context gives `aut_state_origin` `None`.
- Under OFF, a critical `request_interaction` with a line waiting on stdin does not read it, and returns the policy default (D4).
- A caller-supplied handler that reports `default` still binds UNKNOWN; so does a built-in instance whose `prompt` is patched, or one passed through the caller branch.
- A default with nobody answering never writes "User responded".
- A caller-registered tool (any name, including a replacement `request_interaction`) counts as external.
- A built-in `RichPromptHandler` whose `_fallback` is replaced binds UNKNOWN.
- The scenario allowlist is pinned, and a new tool class is external until it is listed.
- A DM `[Player says: …]` from a stdin answer binds OPERATOR. (Superseded by the B3 build audit item 7: PR A's rule
  keeps in-fiction speech off OPERATOR, so it binds the bridge's own at a terminal and UNKNOWN when piped.)
- A prompt answer read from stdin counts as operator; an EOF default stays SIM (replaces the old "`request_interaction` under `--interactive false` leaves `operator_injections` at 0" guard).
- A C home whose boot stores differ from its prior's `end_stores_sha256` fails the binding.
- Two-run test (gates line): a mock C_prior seals, its home is `copytree`'d, and the mock C's `boot_stores_sha256` equals the prior's `end_stores_sha256`. A one-byte change to any file in the copied session directory except `report.json` breaks the equality. A one-byte change to the copied `report.json`'s `llm_summary` changes `inherited_from.report_sha256`, and the test asserts it differs from the prior's outside hash.

## Build: stacked PRs (2026-12-12)

The build is too large for one reviewable diff, so it lands as a stack. Every PR emits the full key set; a value
not yet computed is `None`, which every fence check refuses, so no PR in the stack can let a dirty row pass, and
each later PR only turns a refusal into a proven value. The names are final in B1, which is what the gates line
binds to.

- **B1 (skeleton):** `simulation/run_evidence.py` (the key sets, the per-run record, `empty_stamp`), `utils/store_digest.py`
  and `scripts/_store_digest.py`, `boot_stores_sha256`, `PROVENANCE_SCHEMA` 3 → 4, `run_evidence` in
  `_EVIDENCE_PROVENANCE`, and the shape check in `_evidence_records.py`.
- **B2 (accounting and sealing):** Design items 1, 2, 4, 6; §Round-2 folds item 1; §Round-3 folds item 1; §Round-4
  folds item 2: the dispatch classification, the origin plumbing, the loop slots, `sealed`, and the router seal.
- **B3 (prompt answers):** D4, D4b, the answer source (§Round-4 to §Round-7 folds), the "No one answered" wording,
  and `operator_injections`.
- **B4-stamps (channels):** every `channels.*` value and `external_tool_results`.
- **B5 (state origin):** `aut_state_origin`, `inherited_from`, `stores_sha256`, `end_stores_sha256`, the resume
  hash, and the `_build_run_sources` extraction (which can move the per-run record from B1's token registry onto the
  run's tail). B5 also owns the dry boot (§Round-2 folds item 3, §Round-3 folds items 4–5): one boot in an empty
  `MAXIM_DATA_HOME` listing what exists at the snapshot, and the end-to-boot equality after `atexit`.

B1 review folds (2026-12-12): the boot digest is taken only for a harness-spawned run (`MAXIM_HARNESS_RUN_ID` set);
it walks the whole data home, and its only reader is a harness fence that boots each trial in a fresh home. A store
symlink that resolves outside the data home refuses the digest (`OSError`, so `None`): a copy keeps the link's text,
so it would read bytes outside the copied home that no digest binds. The stamp is re-read before every save of the
report (`sim_teardown.refresh_report_stamp`), not only when the provenance is built.

## B2 build audit (2026-12-15)

A read-only map of the code at `941f190b5` (B1 merged) found seven places where the note and the code differ. Each is
resolved here; none needs an owner decision, because every resolution fails closed.

1. **The ExecAgent sends are dormant.** `generate_json_direct`, `_contemplation_llm_call` (with a third caller,
   `_contemplate_fast`) and `_invoke_llm_for_goal` have no sim-reachable caller: nothing calls `MaximAgent.on_start`,
   and `_invoke_llm_for_goal` is marked dormant since 2026-10-06. Under the dormancy rule no origin is plumbed into
   them (§Design item 1's ExecAgent bullet and §Round-2 folds item 6 are withdrawn). Revived, their dispatches carry
   no origin, so they count as unmarked, which is unverified: they fail the row, never pass it.
2. **Three D1 derived sites are unreachable in a sim:**
   - `GenerateScenarioTool` is never constructed in `src/`;
   - `ToolPainBridge` is built without `llm=`;
   - the research agents run after `start_simulation_mode` returns, on their own router.

   They get no marker; revived, they count as unmarked. The derived census pins only the reachable sites:
   - the narrator's three calls (`decide`, `generate`, `generate_single`);
   - the scene manifest;
   - the arc bridge;
   - the DM's choice classifier;
   - the fear review;
   - the entity designer;
   - the roundup.
3. **The derived marker is a scope, not a request key.** The derived sites call `generate_json` on objects that tests
   fake with narrow signatures. So the marker is a context-local scope (`input_source.derived_scope()`, read where the
   dispatch is counted), not a new `request_context` key. Bound sends keep the request key (`origin`, set by
   `_call_planning_llm` from `LLMRequest.origin`), because `LLMWorker` dispatches on its own thread. A bound origin
   wins over the scope.
4. **`UNKNOWN` is bound and unverified.** `LLMRequest.origin` defaults to `InputSource.UNKNOWN`. A bound UNKNOWN or
   VOICE counts in `bound_sends` and also in `unverified_requests`, as §Stamps says; only SIM, OPERATOR, LOOP and SELF
   are bound and verified (OPERATOR is counted separately by B3). The verified set is an allow-list
   (`run_evidence._VERIFIED_BOUND`, member by member), so a future `InputSource` member counts as unverified until it
   is added there; a test walks every member (review round 1).
5. **The warm-up `"Hello"` is inside the run's window.** `_warm_default_backend` calls `backend.complete` directly,
   not through the counted dispatch, during `_build_run_llms`. Its prompt is a constant literal that carries no
   run text, so it is no instruction channel. The bypass census pins the literal, and any other direct backend call on
   the sim path fails that census.
6. **The source construction moves out of `start_simulation_mode` now.** The slot argument is an edit inside the
   pinned function, so the `SimulationBridge(...)` and `_narrator_source()` construction moves into
   `_build_run_sources(...)` in B2, not B5. B5 extends the same helper with the resume load and the handler
   selection. The slot keyword is `loop_slot=`, which takes a `LoopSlot` or `NoRunEvidence(reason)`. `None` and a
   missing keyword are both a `TypeError`.
7. **Sealing is one explicit step on the normal end path.** Which save is "last" depends on the path. The roundup
   may run or be skipped, and when it is skipped the last `report.json` write comes before the `aut_*.json` writes.
   So the seal is its own step, `sim_teardown.seal_run`, after the roundup (run or skipped) on `_end_run`'s
   normal path. In order, it:
   - seals each of the run's routers: it waits on the router's `Condition` for `pending == 0`, within
     `ROUTER_IDLE_TIMEOUT_S`, then closes the router;
   - takes the accounting window over the run's own router serials;
   - re-reads every declared loop;
   - stamps the record;
   - re-saves `report.json`.

   A run that never reaches the step (any stop path, an early or late stopped save) keeps `sealed: None`, and so does a
   run whose stop lands after its report save: `seal_run` re-reads the stop and skips the seal (strict option; review
   round 1). A seal that raises is logged (`site=`) and also leaves `None`; the run still returns. When a check already
   fails before the idle wait (a writer alive, a typed abort), the routers are closed with no wait: a dispatch still in
   flight was sent before the seal and keeps running, and nothing new can be sent. A typed abort
   reaches it and stamps `sealed: False` (`serving_provenance.finish_ok`). `sealed` is True only if every part holds:
   - the finish is citable;
   - `sim_teardown._writers_alive(tail)` is False;
   - every run router sealed in time;
   - no other run overlapped this one;
   - no router outside the run's own serials dispatched in the window;
   - the run's window balances;
   - the closed accounting equality holds.

   When `sealed` is not True, every count is None. Reasons go to `diagnostics["seal_problems"]`.
   - `emit_report_json` writes the report object as last saved, so it carries the sealed stamp unchanged.
   - `/new`'s `_save_for_new` writes AUT state after the end; that is B5's (the end digest), not B2's.
8. **Lengths moved:**
   - `start_simulation_mode` is pinned at 1340, not 1386 (moving `_substrate_actions_budget` into `_build_run_sources` repays the touch);
   - `_run_sub_simulation` is 198, with room for its one added line;
   - `start_operator_input` is untouched in B2.
9. **The run's routers are found by serial.** `_build_run_llms` (which already receives the start provenance) binds the
   run's routers to its record. The sub-sim tool finds its run's record through its router (`run_evidence.for_router`).
   A router no run bound gives `NoRunEvidence`, so a sub-sim outside a stamped run declares nothing.
10. **Audio orient forces `clean_sim` False at the seal** (owner D2; §Carry-over from PR A). `RunEvidence` reads
    `MAXIM_SIM_AUDIO_ORIENT` through `audio_orient_wiring.audio_orient_enabled` when the record begins and again at
    the seal; either one on stamps `clean_sim: False`, whatever the loops recorded. (Without it the composite's
    loop records nothing, so `clean_sim` would be `None`: also not clean, but the rule says False.) `sealed` is
    unaffected: it is about the accounting. The bound-SIM sends of an audio-orient run therefore still count as
    verified; the fence's `clean_sim is True` is what refuses the row.
11. **Seal problems name a router by its role** (`bind_routers(llm=..., aut=...)`; a shared router is `llm/aut`).
    A serial counts every router the process has built, so it differs by test order and would make the golden
    differ across processes. A router outside the run is still named by serial: it has no role in this run.
12. **Two idle reads and two overlap detectors, on purpose.** `serving_provenance` waits on `_inference_lock`
    (`wait_idle`) at the report save and has its own `concurrent_sims` overlap registry, released at that save; the
    seal waits on its pending counter at teardown and uses `run_evidence`'s overlap mark. They measure at different
    times, the counter is strictly stronger (it also sees a dispatch queued on the lock), and each fails closed on
    its own stamp. Merging them would change the M1/B0 serving path, outside this PR (review delta round 1).
13. **B0b's G8 site table covers B2's router hand-offs.** `_sub_loop_slot` (defined in `tools.py`, so the scan covers
    its body) is allowlisted. `RunEvidence.bind_routers` lives outside the two scanned files, so it goes in a new
    `EXTERNAL_ALLOWLIST`: its entry is pinned by a test that parses the callee's own body and refuses any call of an
    `LLMRouter` method that reaches `_complete_text` (computed to a fixed point), so the hand-off provably never
    dispatches (review delta round 1, Wire integrity).
14. **The derived marker wraps the role scope.** `lint_request_identity` (#1227) requires a `role_scope` to be the
    sole item of its `with` and its body to be one router call, so each derived site reads
    `with derived_scope():` around the unchanged `with role_scope(...):` and its one call. The marked region is the
    same single call (caught by prepr after the first commit; delta round 2).

## B3 build audit (2026-12-15)

What B3 built, and where it departs from the folds above.

1. **Already shipped in PR A.** D4 (`handler_for_interactive_mode`: under OFF the AUT's handler is
   `NonInteractiveHandler`), D4b (`refuses_unanswered`, `loop_controller.gate_plan_approval`) and the "No one
   answered; the default was used" wording all landed with #1965. B3 builds only the answer source, its binding and
   the counts.
2. **The answer source.** `PromptResponse.answer_source` (`AnswerSource`: `stdin`, `default`, `unknown`, defaulting to
   `unknown`). Plain tests the raw `readline()` before `strip()` (`""` is end of input), and its `input()` fallback
   treats `EOFError` as end of input. Rich reports a returned ask as `stdin` and `EOFError` or `KeyboardInterrupt` as
   `default`. The non-interactive handler reports `default`. The SimPromptHandler reports `stdin` for a delivered line
   and `default` for a timeout or a stop. A callback reports nothing (`unknown`).
3. **The three-part key** (`prompts.reports_its_source`):
   - the exact type is one of the four built-ins;
   - the class's `prompt` is the one captured at import;
   - no instance attribute shadows a class method;
   - the construction state, captured when the run records the handler (`construction_state`: Rich's
     `_fallback`, `_console` and `_rich_available`), is unchanged by identity, and Rich's fallback is exactly a Plain
     handler.

   Round-1 review folds: every function and property of each class is captured at import, not only `prompt` (Rich
   answers through its `_prompt_*` helpers); Rich's fallback must itself pass the key; and a SimPromptHandler's
   construction state is its `_on_answer` and `_response_queue`, since its delivery count and its answers depend on
   them (Executor 2, 3).

   "The handler the run built" is identity on the record: `orchestrator._aut_prompting` calls
   `RunEvidence.record_prompting(tool=, handler=, builtin=prompt_handler is None)` once the AUT's registry is built.
4. **Where answers count.**
   - `RequestInteractionTool.execute` calls `_count_answer` for each answer a handler returns, and counts only when
     the tool is the run's own (`run_evidence.for_interaction_tool`, by identity).
   - A believed `stdin` answer counts in `operator_injections`. A believed `default` is the sim's own and is not
     counted.
   - Anything else counts in `unverified_requests`, added to the window count at the seal.
   - The SimPromptHandler counts each delivery through its `on_answer` hook (`RunEvidence.count_operator_injection`),
     so the tool does not count its `stdin` answers again. `operator_input._process_line` counts every line it takes
     and delivers with `count=False`, so one line counts once.
   - A `default` read is no answer to the tool either (round-1 review, Executor 4): a Plain read at end of input
     used to answer a critical request with "User responded: ", where D4b refuses. Same root as D4b, fixed here.
5. **Operator lines** (Design item 5). The reader counts every non-empty line it takes, including commands that inject
   nothing (`/status`, `/help`). That is an overcount, which fails closed against the gates line's fence
   (`operator_injections == 0`, §Stamps "Fence"); B4 runs with `stdin=DEVNULL`, so its reader takes no line. The
   counter is passed in: `start_operator_input(count_operator_injection=)` is required (the record's counter, or None
   for a run without one), and `_aut_prompting` returns it from the same `for_start` lookup as the handler's hook
   (round-1 review, Architecture S1: no silent lookup through the bridge's slot).
6. **Owner decision (2026-12-15): piped operator text binds UNKNOWN.**
   - This replaces Design item 5's "binds OPERATOR". A line read from a stdin that is not a terminal is neither the
     sim's nor a verified person's.
   - `operator_input._typed_by` is OPERATOR at a TTY and UNKNOWN otherwise. It was `None`, which bound the source's
     own SIM on a clean sim.
   - Text typed at a terminal keeps PR A's rule: OPERATOR for the operator's lines, and the bridge's own for the DM's
     in-fiction speech, which never binds OPERATOR.
   - Consequence: actions that piped text triggers are voice-gated, and a piped "yes" is no longer the sim's
     approval.
7. **The DM sinks** (§Round-6 folds item 3, departing from its guard "binds OPERATOR": PR A's rule keeps in-fiction
   speech off OPERATOR). `dm_runtime._prompt_human_choice` returns `(choice, origin)`, and `[Player says: …]` and
   `[Player chose: …]` bind `_player_origin(response, handler)`:
   - `None` (the bridge's own) for a default or a line typed at a terminal, from the run's own SimPromptHandler only
     (round-1 review, Architecture N1);
   - UNKNOWN otherwise (item 6). `prompts.stdin_origin` is the one rule both readers apply (Wire W3).

   They are counted at delivery (item 4).
8. **After the seal.** A count after the seal reads the counts (`_counts_taken`, set in the same critical section:
   round-1 review, Executor 1) stamps `sealed` false and every count null, with a seal problem. `operator_injections`
   joins the counted keys, so it is null whenever the run is not sealed. Accepted residual (Architecture N3): a line
   counted after the run's last save (a stdin reader that outlived its join) only logs; the report on disk is not
   re-saved.
9. **Function length.**
   - `start_simulation_mode` goes from 1340 to 1330 lines: the prompt-handler choice, the bridge's prompt gate, the
     registry build and the user-registered tools' injection (still after the recording) moved to
     `orchestrator._aut_prompting`, paying for the operator counter's keyword.
   - `start_operator_input` (at the 200-line threshold, unpinned) stays under it: the interactive hint moved
     verbatim to `_show_interactive_hint`.
10. **Not in B3.** A tool that a caller registered in place of the run's `request_interaction` counts nothing here.
    Its results are `external_tool_results`, which B4-stamps owns (§Round-7 folds item 1).
11. **The UNKNOWN stamp reaches the binder** (round-1 review, Wire W1, DO-NOT-MERGE before the fold). The sim
    adapter carried only OPERATOR from a percept (`_operator_origin`), so the binder fell through to the clean sim's
    SIM and a piped line was still SIM at every gate. `_operator_origin` now carries OPERATOR and UNKNOWN, and
    `bind_observation_input` honours `"unknown"` (it only tightens). A composed test drives inject → adapter → binder.
    A percept nobody stamped reads UNKNOWN (`Percept.origin`'s default), so it is carried too. In a clean sim,
    every text source stamps its own origin (`ConversationalSource._origin` stamps SIM, and the scenario source,
    never clean, stamps UNKNOWN), so no clean sim's own text changes binding. A future source that forgets to stamp
    binds UNKNOWN, the fail-closed side (`test_sim_adapter_unflatten.py` pins both).

## B5 build audit (2026-12-16)

A read-only map of the code at `45769f264` (B3) and a dry boot. Today `RunEvidence.stamp` fills only
`boot_stores_sha256`; `aut_state_origin`, `inherited_from`, `stores_sha256` and `end_stores_sha256` are always None.

1. **The dry boot (§Round-2 folds item 3, owed).** The real CLI with the B4 row's argv (`--sim <goal> --embodiment
   bodies/infant_humanoid --interactive false --sim-max-turns N --language-model <m>`, and `--resume-sim`), in an
   empty `MAXIM_DATA_HOME`, with `MAXIM_ROLE=solo`, `HF_HUB_OFFLINE=1`, a hermetic `HOME`/`XDG_CONFIG_HOME` and
   `stdin` at `/dev/null`, stopped at `RunEvidence.capture_boot`. At the snapshot the home holds exactly two files,
   both written by the CLI from the launch's own argv:
   - `last_runs.json` (`cli.py` → `utils/last_run.save_last_run`): the argv and a timestamp. Only `maxim --last N`
     reads it (an argv replay), never into a prompt.
   - `util/active_llm_model.solo.txt`: the `--language-model` name, rewritten on every launch before the run reads
     it.

   Counted, they make every A and C_prior row `"imported"`, and C rewrites `last_runs.json` (its own argv and time)
   before its boot digest, so C's boot never equals the prior's end. Resolution (gates line ack, 2026-12-16, which
   owns the list): both excluded by exact path, never a glob, each with its reason in `utils/store_digest.py` and a
   pinning test. The gates line's three conditions:
   - `util/active_llm_model.solo.txt` is read by the run, so its reason names what binds it instead: the launch
     spec's pinned `--language-model` slot and the served model's identity (server identity, #1632). The dry-boot
     test shows the file's content equals the argv's `--language-model`.
   - `last_runs.json` is excluded only because no AUT file tool reaches the data home's root
     (`tools/base.py::contained_path` over the sandbox and the run's `sim_sandbox/<run>` directory, or the cwd
     without a sandbox; a test pins it). The code-execution tools (`bash`, `execute_file`, `run_tests`) reach any
     path; that is the tool channel, closed only while the fence's `tools_by_arm` pins keep them off every arm.
   - The solo suffix only: another role's file stays counted and fails the row (B4 pins `MAXIM_ROLE=solo`).
2. **The end digest goes inside the report save.** `save_report` writes `bio_telemetry.jsonl` and then
   `report.json`, so a digest taken before the call misses the telemetry rewrite. The seal's save takes it between
   the two writes.
3. **The seal checks the owed marker** (§Round-3 folds item 4). A session with `aut_state_owed.json` is a seal
   problem, and `end_stores_sha256` is stamped only when sealed.
4. **`stores_sha256` has no reader.** `_b4_fence` binds the end digest, which covers the session directory. Kept
   None (fail-closed; the gates line agreed 2026-12-16: a later analyzer that wants it defines it).
5. **The resume prompt binds by its prior** (§Round-2 folds item 5, not built). `orchestrator_source.inject_cli`
   keeps the source's own origin (`origin=None`) only when the origin is `"resumed"` and the copied prior
   `run_evidence` reads sealed, clean and 0 unverified; otherwise UNKNOWN. A departure from "binds SIM": the source's
   own is SIM only in a clean sim and UNKNOWN otherwise, so `None` gives the lower of the run's cleanliness and the
   prior's and never raises a binding (review round 1, Architecture).
   - **Owner decision (2026-12-17): UNKNOWN as designed**, with its consequence (review round 1, Wire integrity):
     UNKNOWN is voice-gated, and the narrator's `send_message` is above the voice ceiling, so a resume of a prior that
     does not read clean (stopped, aborted, written before #1944's stamps, or not a clean sim) needs a typed
     operator's confirm for the narrator's above-ceiling actions, and with `--interactive false` it can stall on its
     opening turn. Resuming a normally completed clean prior is unaffected. Documented in the simulation brief §5 and
     pinned by a test.
6. **The resume hash leaves through `_build_run_sources`** (§Round-4 folds item 3), partly.
   The read reads `read_bytes()` and then `json.loads`: `sim_types.read_resume_report_at` replaces
   `load_resume_context_at` (review round 1: the old name kept no caller), and the bytes' sha256 and the
   `context_dir` go on the run's record. None of it can move into `_build_run_sources`, which runs before the restore
   and the narrator's tools: the read, the hash, the origin record, the prompt build and the inject move together to
   `orchestrator._inject_opening`, which repays the edit. An empty report (`{}`) still stamps its resolved
   `context_dir`, with `context_loaded` False, as before. The exact
   `context_dir == state_dir` rule is already enforced (`report.resume_stamp`'s `resume_loaded`).
7. **The origin is decided from recorded inputs.** `RunEvidence.record_origin(adopted=, carried=, resume=)` after
   `_restore_aut_from_session`. Precedence: adopted, carried, resumed (needs `resume_loaded is True` and a prior
   `harness_run_id`), imported (any boot entry outside the exclusions, a symlink included), fresh. A boot digest
   that was not taken gives None, so a non-harness run never proves `"fresh"` or `"imported"` (consistent with the B1
   fold). `"adopted"`, `"carried"` and `"resumed"` do not need the boot digest, so a run no harness spawned can stamp
   them. `"carried"` does not require the carry to have loaded (unlike `"resumed"`): the fence refuses it in every
   arm, so it never needs proving (review round 1, Executor).
8. **Consumers outside `src/`.** `_b4_fence::_check_origin` wants the literals `"fresh"` and `"resumed"` and
   `set(inherited_from) == INHERITED_FROM_KEYS`; `copy_home_for_resume(src, dst, *, digest)` already exists, so the
   end-to-boot test calls it directly (the `xfail(not hasattr)` in §Round-3 folds item 4 is stale).
9. **Where the end-to-boot chain was measured** (review round 1). The two-run test runs the golden harness's
   composition (the narrator and generative arms on real routers over a scripted backend) in a subprocess, so its
   `atexit` hooks run; the real CLI's own `atexit` hooks (`Config.save_config`, the cost flush, the spawner's stop)
   were traced to write nothing unexcluded under the data home, not run. The dry-boot test covers the CLI before the
   boot digest. A write the trace missed would fail every B4 resumed row closed at the fence, never silently.
10. **The opening reads the resume and the carry from the restore's stamp** (2026-12-18, at the merge of main
   `a4c69274b`). Once #1981 landed B3 alone, the function-length touch rule measured B5 by itself: it edited 12
   lines of `start_simulation_mode` and shrank it by 10. The owner chose a code change over an exemption. The
   `_inject_opening` call now drops `resume_session=` and `carried=`; the helper takes both from `resume_record`,
   `_restore_aut_from_session`'s stamp: `None` for neither, a `via` for a carry (the kickoff, with no prior read;
   any `via` reads as a carry, as `report.resume_stamp` reads it), and `requested` for the session name.
   `start_simulation_mode` ends at 1318. Tests:
   `test_a_resume_reads_the_session_its_record_requested` and
   `test_a_carry_gets_the_kickoff_reads_no_prior_and_records_carried`; the golden's `new_goal` arm still stamps
   `"carried"`.

## Plan

1. Design round 2 on this revision (delta-scoped, with the stop rule). Send the final names to the gates line (its fence answers are folded above).
2. Build, then the three-lens review and delta rounds.
3. M64: prepr PASS, then a draft PR. CI is the suite of record.

## Carry-over from #1944 PR A (2026-12-11)
- PR A split the bridge stamp: `clean_sim` now decides only SIM-vs-UNKNOWN binding; `approval_exempt` decides the approval exemption. Audio-orient composites bind SIM but are never approval-exempt.
- `run_evidence.clean_sim` MUST NOT derive from either bridge flag. Owner rule (12-11): a run with audio orient on (composite/ambient source, or `MAXIM_SIM_AUDIO_ORIENT` in the launch env) is not clean. Force False independently and pin it with a test. maxim-84's fence also requires the sorted MAXIM_* launch names to equal the prereg's allowed set (second layer).
- D5 (prefetch) is subsumed by PR A's local-typed-only prefetch rule (#1342 item 2, public); this note's D5 text no longer needs to stay private.
