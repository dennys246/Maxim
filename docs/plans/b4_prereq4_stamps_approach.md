# B4 prerequisite 4: the realized semantic stamps and the action-bounded AUT turn (approach note)

Status: rev 4, cleared to build. Folded: round 1 (one DO-NOT-BUILD, nine SHOULD-FIX, four NITs), the delta round (one
DO-NOT-BUILD, one SHOULD-FIX, four NITs) and a narrow round 3 on §2 (one shared-cause DO-NOT-BUILD plus a NIT; its
verdict: BUILD once folded, no further round, provided its two guard tests land). Tags like [D1], [Δ-DNB1] or [R3]
name the finding. Parent contracts:
[b4_harness_fence_approach.md](b4_harness_fence_approach.md) §"Semantic encoder" (rounds 4–7), and env DNB-2/DNB-3 in
[rationale/b4-exp37-floors/environment.md](../experiments/rationale/b4-exp37-floors/environment.md). Prereg item 4 is
in [b4_exp37_floors_prereg.md](../experiments/b4_exp37_floors_prereg.md) §Build prerequisites.

## 0. The shipped AUT builds neither component the fence requires (owner decision, 2026-12-17)

The fence requires an encoder stamp and a semantic-similarity stamp on every row
(`scripts/_b4_fence.py::REQUIRED_SEMANTIC = ("encoder", "similarity")`). On `main` at the v1.3.6 tag (dbbb75fdc), the
AUT that B4 launches builds neither one:

- **The encoder.** `MemoryHub._wire_substrate_encoder` returns early unless `MAXIM_SUBSTRATE_PATH` is set. Neither B4's
  `_b4_launch.PINNED_OVERRIDES` nor June's fires set it. When it is set, the encoder does feed behaviour through
  `bio_enrichment`'s recall path 1 [N2].
- **Semantic similarity.** `ECConfig.enable_semantic` defaults to False, and nothing in `src/` or `scripts/` sets it to
  True. With it False, `EntorhinalCortex.__init__` builds no similarity object of any kind: `_semantic_hasher`,
  `_neural_embedder` and `_embedding_store` all stay None. `find_by_semantic` then returns `[]`, and signatures carry a
  null semantic hash [S1]. A word-based `SemanticLSH` is built only as the fallback when a neural build was requested
  and failed.
- **The only sentence model a B4 AUT loads** is `embodiment/component_index.py::ComponentIndex`. It loads
  `all-mpnet-base-v2` through `similarity/encoder.py::_get_encoder`. It is built in `start_simulation_mode` whenever an
  entity registry exists, which is true of every B4 scenario, whether or not imagination is on. `sense_tools` and
  bio-enrichment read it. No other model is loaded: CLIP has no `src/` importer, and `SkillMatcher` belongs to the
  embodied runtime [N1].

As the fence stands, every row would fail. **Owner decision (2026-12-17, in cb's session): the stamps certify the
SHIPPED AUT, pinned.**
- The pins name which semantic components must be built, and what each must be.
- A row fails if a pinned component is missing, if a component the pins don't name appears, or if any call degraded.
- No B4 arm turns on a neural path.

## 1. Semantic stamps: read from the run's own objects when the report is sealed

**Where the stamps come from** [S2, answers the front-gate question]. No new registry module is needed.
`sim_teardown.SimTail` already holds this run's own objects:
- `aut_memory_hub`, whose `.ec` is the AUT's EC;
- `aut_imagination_trigger`, whose `._index` is the AUT's `ComponentIndex`.

`sim_teardown.refresh_report_stamp` already re-stamps `run_evidence` before every save. It now also writes
`report.provenance["semantic_components"]`, read from live, never-persisted fields of those objects.

That binds each stamp by object identity, which is stronger than an ambient `session_id`. It is also why the
alternative fails:
- `session_id` is unique only to the second, so two sessions in one process could share one.
- A process holds many ECs: `_reset_store_state` builds a throwaway EC on every load reset, the narrator builds its own
  hub, and sub-AUTs build theirs. A stamp taken at build time would have recorded whichever EC was built last.

The stamp still carries `session_id`, taken from the tail's own session. The fence's session check therefore only
confirms the stamp sits in its own report; the real binding is object identity [Δ-N4].

**This revises parent round 7** ("captured when the component is built or embeds … never filled in at seal"). Round
7's concern was persisted or carried stamps. A live object field is neither:
- `EC._encoder_provenance` is never read;
- the stamp object is never persisted;
- a resumed run's EC and index are this process's own objects, built in this run.

The parent note gets the same revision. Because an adopted agent's hub predates the run, the fence requires
`adopted is False`. The report's provenance carries `adopted` only into `serving_provenance`'s reasons, not as a
field, so each semantic stamp carries `adopted` (`tail.adopted is not None`) and the fence requires it False [Δ-N1;
build note: the field the reviewer named is not on the row].

This design also means no edit to `start_simulation_mode` and no wrapping of the AUT factory [S3]. maxim-fc's S2
`build_aut` extraction is told anyway, since it may reshape `SimTail`.

**The components:**
- **`component_index`** (`ComponentIndex`):
  - `ComponentIndex.__init__` calls `_ensure_encoder()` when it is given a registry, so the model loads at build, never
    during teardown, and an empty registry still has a health reading [N3, Δ-N3].
  - `using_fallback` is `_using_fallback` after that call.
  - `model_name` is the name `_ensure_encoder` actually loaded. It is recorded on the instance at that call, not read
    later from the shared slot, which another caller can overwrite [S5].
  - `model_revision` is the HF snapshot commit that loaded, read off the loaded object
    (`model[0].auto_model.config._commit_hash`; probed 2026-12-17: it equals the cache's `snapshots/<commit>` name). It is pinned, so the weights are bound and not just the name (DNB-2's "the
    encoder model identity joins the one-fire stamp") [S5]. An object without that attribute stamps
    `model_revision=None`, and the row fails closed [Δ-N3]. `model_name` is read off the same object
    (`config._name_or_path`, e.g. `sentence-transformers/all-mpnet-base-v2`), never from the shared slot.
  - `fallback_calls` counts every `_embed` that returned degraded. That covers `_fallback_embed`, and also an
    exception from `self._encoder.encode`: the call counts, then re-raises. The second case is the real per-call
    degradation, because `bio_enrichment`'s `find_similar` swallows it at DEBUG [S4]. Both counters are per instance.
- **`ec_similarity`** (the AUT hub's `.ec`): `mode ∈ {"none", "word_lsh", "neural"}`, derived from the built object:
  - `_neural_embedder` is not None → `neural`, with `using_fallback = not _healthy`;
  - otherwise `_semantic_hasher` is not None → `word_lsh`, with `using_fallback=True` (only a failed neural request
    builds it);
  - otherwise → `none`, with `using_fallback=False`.

  The pin is `{"mode": "none"}`. The neural path's per-call counters stay out of scope, because the pins refuse
  `neural`.
- **`linguistic_encoder`**: stamped if the hub's `_encoder` is set (that needs `MAXIM_SUBSTRATE_PATH`). The pins never
  name it, so the fence refuses it as unpinned.

**Pins.** `semantic_components_by_arm: {arm: {component: spec}}`. It is per arm because prereq 1's `maxim_all_off`
may build a different set. The Maxim arms today:
`{"component_index": {"model_name": "sentence-transformers/all-mpnet-base-v2", "model_revision": "<40-hex>"},
"ec_similarity": {"mode": "none"}}`. The name is the LOADED object's qualified form, which is what the stamp carries
and what the preflight checks (code review, wire SHOULD-FIX).
The loader refuses:
- an arm with no entry;
- an unknown component name;
- a spec key outside that component's closed set;
- `mode` other than `"none"`.

**The fence's `_check_semantic`.**
- The row's component set must EQUAL the pinned set.
- For each stamp: `session_id` equals the row's; `using_fallback is False`; `type(fallback_calls) is int and == 0`;
  and every pinned spec field is equal.

**Schema** [S9]. `PROVENANCE_SCHEMA` goes from 4 to 5, so a reader can tell code that cannot emit the key from code
that dropped it (the precedent is #1944 PR B's bump to 4). The fence requires `provenance_schema >= 5`.
`scripts/o19_rerun.py`'s hard-coded 4 is checked. bc and ea confirmed (2026-12-17) that none of their stacks bumps it, so 5 is this PR's (§5).

**Preflight probe fix** (filing is not fixing; reviewed sound [N4]). Today `_b4_launch._ENCODER_PROBE` loads each
pinned similarity model through `semantic._get_or_load_model`. That loader is a singleton that ignores the name after
the first load, so every model probed after the first passes against whatever loaded first. The fix:
- the probe loads exactly the pinned `component_index` model, through `require_semantic_encoder`, which is the same
  loader `ComponentIndex` uses;
- it never calls the semantic singleton;
- it reports the snapshot that loaded, and the harness equates it to the pinned `model_revision`.

## 2. The action-bounded AUT turn

**Today.**
- `generative_runner._aut_turn_timeout_s` throws away the setting's source. On ANY exception it silently returns 30.0:
  a swallowed fallback on the measurement path.
- The bridge's `timed_out` means "no real actions", not "the deadline hit".
- `settle_s` defaults to 3.0. The loop breaks 3 s after the AUT's last action, even if the AUT is still working on its
  next one. At about 30 s per action, a second action lands between turns and is counted in neither turn. That is
  DNB-3's latency confound under another name [D1].
- `action_cap` cuts a turn the same way [S6].
- `generative_runner` is only one of five `send_and_wait` callers. The others pass no timeout and get the bridge's
  120 s [S6].

**Change: recorded in the bridge, the one layer every caller passes through [S6].** `SimulationBridge._send_and_wait`
records each turn as `{runner, timeout_s, ended_by, real_actions, noops}`.
- `ended_by` is one of:
  - `settled`: the settle window passed AND the AUT loop has PARKED since both the turn's injection and its last
    action [Δ-DNB1]. "Parked" is a predicate computed in `runtime/loop_gates.py` on every pass, apart from the gate's
    sleep decision [R3]: no wake source (no pending input, proposal, follow-up, next-actions or plan, no queued sim
    percept), not the first step, no substrate tick due, AND `llm_worker.latest_attempt_state()` is `NONE` or
    `CONSUMED`. That is the exact WorkerPool job state: a `COMPLETED` result not yet consumed counts as working, and
    `FAILED` or `MISSING` never count as parked, so such a turn reads `settle_cut` and fails closed. The AUT loop does
    not opt into planning liveness, so its sleep gate's own `_awaiting_llm` is the legacy 120 s `_submitted_recently`
    heuristic. Used for the stamp, it would park during a call longer than 120 s (fail-open) and refuse to park for
    120 s after every consumed call (a fail-closed flood). The predicate reads the attempt state whether or not
    liveness is on; reading it changes no lifecycle policy, and the legacy window still governs sleeping. When the
    predicate holds, the loop calls `percept_source.note_parked()` (a new method on `ConversationalSource`; sources
    without it are skipped), which records a monotonic park sequence and time. The model-call registry is NOT used:
    its in-flight records carry only a tier, with no agent, so it cannot tell the AUT's call from the narrator's, and
    it misses the AUT's tool or post-action work between calls.
  - `settle_cut`: any other settle break, i.e. the window passed while the loop had not parked since the last action.
  - `action_cap`
  - `deadline`
  - `stopped`

  Because a turn ends `settled` only once the loop has parked after its last action, no action from that turn's work
  can land in the next turn's window. That closes the "queued behind the narrator, lands after the next injection"
  case without tagging every action with the percept it answers.
- The bridge also counts `orphan_actions`: every non-synthetic action (`not ActionRecord.is_synthetic`) recorded
  between turn windows [Δ-SF1, R3 NIT]. No `agent_id` filter: only the AUT's executor writes to this sink (reflexes
  call `tool.execute` directly in `bio_enrichment._dispatch_reflex_tool`, and no Default Network module dispatches
  through the executor), and a filter would silently drop a record whose context was unbound (`agent_id=None`).
- Each turn records the timeout's source too: `send_and_wait(..., timeout_source=)`, with `"bridge_default"` when a
  caller passes no timeout. The stamp carries the set [Δ-N2].
- The existing `timed_out` keeps its meaning for current readers.
- The runner passes its name, and the bridge stamps the timeout it actually used.

The sealed stamp goes into top-level `provenance["aut_turn"]`:
`{turns, ended_by_counts, orphan_actions, timeout_s_used (the set), timeout_source (the set), runner (the set),
actions_per_turn}`. It is read
from `SimTail.bridge`, the run's one `SimulationBridge` (fc, 2026-12-17: the AUT's bridge the narrator talks through;
S2 changes no `SimTail` field, and the later `wire_aut_late` slice keeps `aut_imagination_trigger._index` reachable).

`_aut_turn_timeout_s` returns `(value, source)`. An exception goes through `log_swallowed_exception` and returns
`source="error"`. The default value is still used, so a sim outside B4 behaves as it does today.

**Pins and source** [S7].
- The timeout comes from the pinned, hashed `config.json` that B4 already copies into the hermetic XDG dir, through
  `maxim config`. That is what CLAUDE.md and DNB-3's fix prefer. The fence requires `source == "config"`.
  `MAXIM_SIM_AUT_TURN_TIMEOUT_S` is already scrubbed in `tests/conftest.py`.
- The pins loader refuses an `aut_turn_timeout_s` outside `resolve_setting`'s clamp of [5, 1800].
- `settle_s` and `runner` (`generative`) are pinned too.
- The pin is raised above the dry run's p99 for the slowest arm before the freeze, never after data.

**Wait for park (owner decision, 2026-12-17, after the code review's executor S3).** Detecting a cut turn is not
enough: at ~30 s per AUT call most turns would read `settle_cut` and B4 would produce few rows. So a new config-only
setting, `sim.aut_turn_wait_for_park` (default False; no env alias, so a run takes it only from its pinned config), makes
the bridge keep waiting past the settle window until the loop has parked after the turn's last record, bounded by the
turn timeout. Every other sim keeps today's 3 s pacing. B4's pinned `config.json` sets it True; the stamp records it
per turn (`wait_for_park`, the set), the fence requires `[True]`, and the block-start turn preflight
(`_b4_launch.turn_preflight`) asks a child with a row's env to resolve it, and the timeout and settle window, refusing
the block if any differs from the pins (code review, wire SHOULD-FIX).

**Fence.** The row fails if:
- `timeout_s_used != {pin}`;
- the source isn't `"config"`;
- the runner isn't `{pin}`;
- `turns < 1`;
- `ended_by_counts` holds anything but `settled`;
- `orphan_actions != 0`;
- `wait_for_park != [True]`.

So `deadline`, `settle_cut`, `action_cap` and `stopped` each fail the row explicitly. A turn needs at least one record to
settle: with no record the settle window never opens and the turn ends at `deadline`, even when the loop parks (delta
NIT). A noop-only turn passes only because the loop records a deliberation-noop marker; a turn with no marker at all
fails closed. A noop-only turn that settles
with nothing in flight is behaviour, and passes. A failed row is re-run under the same stamp, as the prereg says.

## 3. What the fence trusts, and how each input could lie

| Input | Lie | Answer |
|---|---|---|
| A component's health flag | set before init finishes | read from the BUILT object at seal |
| Requested model name | the shared slot holds another model | record the loaded name on the instance, plus the snapshot revision |
| Which EC or index | a throwaway, the narrator's or a sub-AUT's object | read only SimTail's AUT hub and trigger (object identity) |
| Persisted EC state | a resumed row inherits a healthy stamp | the stamp is never persisted; live fields of this run's objects |
| Adopted agent | hub predates the run | the fence requires `adopted is False` |
| Per-call degradation | swallowed downstream (DEBUG) | count in `_embed` before the exception propagates |
| Timeout value and source | clamped, from the wrong source, silently defaulted | stamp what was used, plus its source; the pins loader refuses values outside the clamp |
| Turn end | `timed_out` ≠ deadline; settle and cap cut a busy AUT | `ended_by`: settled only after the loop parks; AUT-only `orphan_actions` |
| Which runner | another caller's 120 s default | the bridge stamps the runner and the timeout used |
| Pins file | omits a component, or names neural | the loader refuses |

## 4. Guard tests (each deletion-probed)

1. A resumed run's stamp comes from its own objects.
2. Neither the throwaway reset EC nor the narrator's EC is ever read.
3. A thrashed slot still stamps the model that was loaded.
4. An `encode` exception increments the counter and still propagates.
5. An empty registry stamps after `_ensure_encoder`.
6. EC stamps `none`, `word_lsh` and `neural` correctly.
7. The probe never calls the semantic singleton.
8. `settle_cut` is reported when the loop has not parked since the last action (tool work between LLM calls
   included), and `settled` only after it has; narrator, DM and imagination calls do not affect it. [R3] A fake
   worker whose job stays RUNNING past 120 s never parks; a CONSUMED job within 120 s of its submit parks.
9. A non-synthetic action landing between turns counts as an orphan, including one with `agent_id=None`; synthetic
   records do not.
10. A cap, a deadline and a stop each fail the row.
11. An error in `_aut_turn_timeout_s` yields `source="error"` and a log line.
12. The fence refuses a missing, extra, unbound, degraded or unsettled row, and a schema below 5.
13. The pins loader refuses neural mode and an out-of-clamp timeout.

## 5. The pins refuse tools that can reach the data home (from #1944 B5) [S8]

#1944 B5 leaves `last_runs.json` and `util/active_llm_model.solo.txt` out of the stores digest. That is sound only while
no AUT tool can READ the data home.

`start_simulation_mode`'s `_irrelevant_tools` already deregisters the subprocess and file tools from the AUT. The fence
still refuses them, as a second barrier over the pins, through the existing structural marker:
- **Effects.** The row's tool channel records `effect_names(effect_of(cls))` for each tool (`tools/base.py::Effect`).
  The pins loader and the fence refuse:
  - any tool declaring `Effect.ALL`, which is the rule for spawning a process or running code, enforced by
    `tests/unit/test_atonia_red_gates_effect_policy.py`;
  - any class in `tests/fixtures/effect_exemptions.json` (the fixed-argv git tools, `GitCommitTool` included).
- **Readers that don't go through `contained_path`.** The pins loader and the fence refuse a closed list of them:
  `ReadDataFileTool`, `ReadOtherInstanceOutputTool` and `ListOtherInstanceOutputsTool`. The list is stated as
  incomplete-by-construction, and the build greps every `Tool` subclass that takes a path for others.
- bc agreed (2026-12-17) to keep `GitDiffTool` and `ExecuteSandboxScriptTool` refused. Both are covered by the effect
  rule.

Pins name tools as `[module::Class, registry]` pairs (ea, B4c): the sub-AUT admits tools the AUT may not, so a
`sub_aut` allowance must not clear the class in `aut`. The refusal applies in every registry, `sub_aut` included: a
sub-AUT's bash can read the data home and its result flows back to the AUT. Class names must match
`module::Class` exactly (code review, wire SHOULD-FIX: `src/` elsewhere writes `module.Class`, which would never
match the denylist); ea's B4c writes that form.

**Build note (2026-12-17): the refusal is the ANALYSED sink set, not `Effect.ALL`.** `Effect.ALL` is declared for
what a tool causes through collaborators. The narrator's `SpawnSubSimulationTool`, `SendMessageTool`, `InjectPainTool`
and `OrchestratorActorTool` carry it on every run, and so does the AUT's own `ModulatorAffordanceTool` (ea). Refusing
`ALL` refused every row, in any registry scoping. The property B5 needs is "can reach a process or read outside
`contained_path`", and the effect policy already computes the first half: its call-graph analysis
(`test_atonia_red_gates_effect_policy.py::_Reach`) finds exactly `RunTestsTool`, `BashTool`, `ExecuteFileTool`,
`GitCommitTool`, `GitDiffTool` and `FocusInterestsTool`. Those are committed as `tests/fixtures/sink_reaching_tools.json`,
kept equal to the analysis by a test (deletion-probed). The fence refuses them and the uncontained readers in EVERY
registry, `sub_aut` included: a run whose narrator spawns a sub-AUT stamps bash under `sub_aut` and fails, closed by
the run's own behaviour (ea). Everything else is governed by the pinned `[class, registry]` allowlist, which names
ea's B4c pairs at freeze (`_FallbackRedirectTool`, `SpawnSubSimulationTool`, `OrchestratorActorTool` and
`maxim.embodiment.tool_bridge::ModulatorAffordanceTool` under `narrator`; that class again under `aut`;
`DamageComponentTool` and `SetEntitySensorTool` under `reflex`; the listed-but-removed `tool_bridge` sense/read pairs
under `aut`). A B4-specific sub-AUT policy would be an owner decision, taken only if the dry runs show spawning costs
rows.

**Delta review B2 (2026-12-17): the sink list is a lower bound, so `Effect.ALL` is back as the sound side.** The
call graph follows only bare names, module attributes and one-part `self.` calls, so it misses
`ExecuteSandboxScriptTool` (it runs through `self._executor`) and anything dispatching through a backend table. The
effect invariant makes every process or code runner declare `ALL` however it reaches the sink. So a ROW tool recording
`ALL` is refused unless its `(class, registry)` pair is in the fence's reviewed `ALL_EFFECT_REVIEWED` map, each with
the reason it cannot reach the data home in B4: the five narrator tools on every run (spawn, send, pain, extend,
actor) and `ModulatorAffordanceTool` under `narrator` and `aut` (its `ALL` covers real backends; the fence admits only
`backend_kind` `"sim"` or a pinned backend-less class). A test pins that each reviewed pair still names a real tool
recording `ALL`, so a rename or a narrowed effect reopens the review. The sink list and the reader list stay as the
second barrier, refused in every registry, pins included. Residual, stated: whether a sim-backed modulator could read
the data home rests on its spec code; no B4 entity spec has a backend today.

**Fixtures read at run time** (delta NIT). The fence reads `sink_reaching_tools.json` relative to its own file, so the
answer is the one at the commit the fence runs from. That is `pins.commit` only because the analyzer runs the fence
from the detached worktree at that commit (fence note, code check); a fence run from another checkout could read
another commit's list. Prereq 7's analyzer must keep that, and it is recorded here so the coupling is visible.

**Agreed with ea (2026-12-17).** ea's B4c, which builds `channels.tools`, adds the field: each record becomes
`{class, registry, backend_kind, effects}`. `effects` is the sorted `effect_names(effect_of(tool))`, read off the
instance the run dispatches or admits, the same call `EffectAdmission._admit` makes. The fence requires the list to
be present (until B4c lands, the key is absent and the fence refuses), but no longer refuses on its contents (build
note above). The fence:
- keys the allowlist and the reader denylist by the fully qualified class, never by the tool's name (the fallback
  redirect tool's `.name` is `"respond"`);
- refuses a `channels.tools` that is None or `[]`;
- must name or refuse the redirect tool, the actor's `ModulatorAffordanceTool`, and the reflex `DamageComponentTool`
  and `SetEntitySensorTool` (ea sends the exact qualnames when B4c's design closes).

`PROVENANCE_SCHEMA` 5 is prereq 4's: bc (B3 #1981, B5) and ea (B4a/B4b) confirm that none of their stacks bumps it.

## 6. Out of scope

- Naming the runner at the bridge's other callers (`dm_runtime`, `campaign_runner`, `fixture_orchestrator`,
  `simulation/tools.py`; code review NIT 9): their turns record `runner: "None"`, which the B4 fence refuses (it pins
  `generative`), so it fails closed; eight call sites across four modules for a readability gain outside B4.

- The neural similarity path's per-call counters (the pins exclude it).
- `LinguisticEncoder`'s persisted `record_encoder_provenance` (unchanged).
- Per-turn latency, which the dry run reports from `duration_ms`.
