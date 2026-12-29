# Design Decisions (Maxim)

This file tracks decisions that affect public behavior, repo structure, and long-term maintenance.

## 2026-12-19 — A coding-agent line that may fine-tune a model, with the frozen-LLM thesis kept

### Decision (owner, 2026-12-19; docs/plans/coding_agent_learning.md CA1–CA8)

*(Amended 2026-12-21 by the owner: CA9 confirmed, Apache-2.0 bases only. Attribution: one recording proxy per role
it can separate, agent + world; only `aut` and `agent` records train, and a trainable proxy must be reachable from
exactly one place in the effective routing config, the agent's own, asserted by the harness and recorded in one
sidecar per proxy run (coding_agent_learning.md §Owner decisions, §Rules (a) and (f)). Until `--aut-model` can name
an address of its own (#2021), P0–P3 record and train standalone `agent` runs only. The sweep, machine roles and
task-repo process are plan-level, recorded in the plan.)*

- **The thesis is kept.** Maxim's claims stay about a non-parametric substrate steering a frozen LLM. A fine-tuned
  model is an optional profile, labelled as tuned in every run record, and never the system under test in a ledger
  experiment unless that experiment's prereg names it as an arm.
- **One line, three questions.** The coding-agent brief and the fine-tuning idea merge into one parallel line:
  Q1 (RL with the NAc as critic, against a group-mean baseline and a matched critic twin), Q2 (memory across
  sessions), Q3 (coding_world's Exp K, which stays owned there and never uses a tuned model).
- **Training data** comes from local models and owner-written or owner-corrected turns only; narrated, imagined, apparatus,
  held-out and harm-labelled records never train.
- **coding_world's fence holds:** the coding mode (`src/`) waits for the 1.4.0 cut; until then the line runs
  through a `scripts/` harness that is its own world.

### Reason

Tests give a clean reward, and the owner wants the NAc's reward learning to reach the language model. Keeping
the thesis means no earned result is reread, and a Q1 win can later be argued as a new claim on its own evidence.

### Tradeoffs

- The NAc as built is not a usable critic (links keyed on exact tool parameters, an unsigned prediction error, no
  completion-to-outcome join), so Q1 waits for a critic-readiness design (P4a) that may show it has nothing to add.
- RL on consumer hardware limits Q1 to 4–8B models; a 27B model is out of reach for RL locally.

## 2026-12-28 — The safety review of code goes to a self-hosted model only

### Decision

1. **No cloud model is ever sent the review prompt**, under any redaction policy. `FearAgent` calls the router inside
   `utils/cloud_redaction.py::self_hosted_only`, and the router drops every provider that does not qualify.
2. **What qualifies:** an in-process model, a Maxim peer, or an OpenAI-compatible server flagged
   `allow_local_endpoints` whose URL can only reach a private network and that no proxy carries. An `http://` Maxim
   peer that a proxy carries does not qualify (owner, 2026-12-28): the proxy would read the prompt. `NO_PROXY`
   restores it. Its other calls still take the proxy (#921).
3. **With none, the built-in patterns decide alone**, and the log says so once per agent. The review is not
   refused.
4. **A server marked local is held to its own origin.** The SDK clients refuse a redirect to another scheme, host or
   port, so it cannot pass on what it was sent (`utils/http.py::_keep_to_origin`).

### Reason

The prompt holds the code whole and has no section a redaction policy could withhold, so it went to whichever model
the run used.

### Tradeoffs

- A run with cloud models only loses the model's review and keeps the patterns.
- A peer's address is the operator's word: a vendor's URL configured as a lane's remote URL passes, and so does a
  leader that itself forwards to a cloud model.
- A local server that redirects `http://` to `https://` must be configured with its final URL.

## 2026-12-07 — A request to this machine never goes through a proxy (overrides #921 for loopback only)

### Decision (owner, 2026-12-07)

1. **No client `utils/http.py` builds sends a loopback destination through a proxy**, whatever the env or system
   proxy settings and whatever `NO_PROXY` says. One seam: `utils/http.py::_Client`, the only `httpx.Client` the
   module builds, sends a loopback host to the client's own default transport (direct, address-checked when the
   client is). There are no per-site strict flags.
2. **Loopback means literals plus localhost names, with no DNS** (`utils/net.py::is_loopback_host`): 127.0.0.0/8
   (shorthand forms included), `::1`, IPv4-mapped `::ffff:127.x`, the unspecified `0.0.0.0` / `::` (which reach
   this machine when dialled), and `localhost` / `*.localhost`. A name that
   merely resolves to loopback, and this box's own LAN or Tailscale address, still use a configured proxy: that is
   #921 as intended.
3. **Every other host keeps #921 unchanged**: httpx's own per-URL proxy mounts and `NO_PROXY` rules, decided per
   redirect hop.

### Reason

Maxim clients send keys to loopback servers: the leader proxy forwards each peer's `Authorization` to its
llama-cpp-server, and the lanes, the spawner's readiness check and doctor send the server key. httpx adds no
loopback exclusion and honours `NO_PROXY` but not the macOS bypass list, so with a proxy configured and loopback
not excluded, the proxy received those requests, keys and prompts included. A proxy has no business carrying a
request whose destination is the same machine.

### Tradeoffs

- An operator who deliberately routed loopback traffic through a proxy (a debugging MITM) no longer can through
  Maxim's clients.
- The override rests on httpx's private `Client._transport_for_url`, which httpx calls for every request it sends;
  `tests/unit/test_http_loopback_no_proxy.py` fails if that stops being true.
- `websockets` and `requests` connections (the Reachy SDK path) have their own resolvers and are out of scope: they
  carry no Maxim key, though their content can still reach a proxy. A pinned Reachy connect refuses when either
  would proxy (`hardware/reachy/identity.py::proxy_refusal`), so the robot path stays fail-closed.

## 2026-12-06 — A voice-origin action above the voice ceiling needs a typed operator (#1729 PR 1, #1519 part b)

### Decision (owner, 2026-11-21 O1-O5 and 2026-12-06; docs/plans/voice_turn_gate_1519_approach.md)

- **Origin is the least-trusted human input rendered as an instruction**, and UNKNOWN counts as VOICE: an origin
  nobody can name is gated like a room microphone (fail-closed). It is copied request → proposal → follow-up →
  confirmation → PLANNING proposal, never recomputed.
- **Only a typed operator confirms** an action above the voice ceiling: `VOICE_CEILING_APPROVERS = {OPERATOR}`, listed
  member by member, never derived from `HUMAN_APPROVERS` (a sim's, the loop's or a voice "yes" is refused). With no
  typed channel attached the action is refused at once and the refusal spoken; it is never left waiting.
- **An origin is never persisted**: not on the percept wire, not restored from a session file or a saved runtime
  state, so a stored or peer-sent record cannot claim an operator.
- **The sim exemption is a hardware one**: a sim's words bind SIM only from a source stamped clean
  (`SimulationBridge`'s, and the sim orchestrator's own narrator since the 2026-12-06 decision) with no hardware behind
  it (no live robot handle in the tools, no modulator backend on the body). A virtual SEM body is no robot; a live mic
  binds VOICE by its slot whatever the source says.

### Reason

A room-mic "yes" (or a TV saying "maxim") satisfied every gate a typed one did, and every action ran at AUTONOMOUS.

### Tradeoffs

- The narrator reads the AUT's output, so AUT-injected text can reach SIM trust (recorded residual).
- Sourceless deferred inputs read UNKNOWN until #1729 PR 2 carries their source; a non-clean sim (the CLI `--sim`
  scenario, minecraft) gates its effectful actions like voice.

## 2026-11-16 — The loop's runtime-state file is one per run, in its own root (#1264, D15's CWD-relative half)

### Decision (owner, 2026-11-16: option A on #1264, then the three-lens review's decisions the same day)

- **Its own root.** `utils/paths.py::loop_state_dir(agent_name, *, root=None)` is
  `<root or data_home()>/runtime_state/<agent_name>/` (`paths.RUNTIME_STATE_DIR`), outside `agents/`: a loop run
  creates no `agents/<name>/` directory, so `maxim.load.agent` and `resolve_run_dir` never see it as a created agent.
  The data home is `data_home()` (`MAXIM_DATA_HOME`, else `~/.maxim`), the root the D15/D16 decision below names as
  `home_dir`'s default ("Root for API-owned memory, data, and agent persistence", `api.py::_api_home`). Never the
  working directory (a relative `home_dir` resolves against it, as every store under that home does).
  `--clear-memory` clears it in the data home, and in a home named with `--home-dir`
  (`cli_utils._GLOBAL_PATHS["runtime_state"]`).
- **One builder.** `runtime/loop_state.py::loop_state_path` names every run's file,
  `state_<run id segment>_<token>.json`: the run's own identity (the directory is `loop_state.safe_agent_name`, in `tool_dispatch` until B2 prerequisite 1 moved it)
  plus a 48-bit random token, so two loops never share a file by sharing a class name and a wall-clock second (a
  sim's AUT and narrator are both `MaximAgent`).
- **Sanitised, never refused.** Only the filename segment of the run id is sanitised, as `safe_agent_name` does:
  a character outside `[A-Za-z0-9._-]` becomes `_`, and a run of dots or a leading dot becomes underscores. The raw
  run id stays in the file's meta and everywhere else; run ids are unchanged (the timestamp default stays), because
  the hippocampus and the bio-integration records persist them.
- **Only a collision aborts.** `loop_state.claim_state_path` reserves the file by exclusive create before the first
  write. A file already there raises `StatePathCollision` (a `FileExistsError`, `errno` EEXIST, `filename` the path)
  out of the run's setup, so a run never overwrites another's state. That path is a BACKSTOP: with a random token it
  is not expected. Any other `OSError` while claiming (permissions, a full or read-only disk, a directory that cannot
  be made) is reported in the Stage-1 form (`log_swallowed_exception(site=...)`) and the run goes on, as before
  #1264; its persists then fail and are reported by `_persist_state_json`. A placeholder still empty after a failed
  first persist is removed (and logged). The claim sits outside `_persist_state_json`'s best-effort handler.
- **Back in the sandbox.** `run_agentic_loop(state_home=...)` is a data-home-shaped root for the state file, threaded
  as an explicit parameter (wrapper -> `_run_agentic_loop_body` -> `build_loop_run` -> `start_run_state(root=)` ->
  `loop_state_path(root=)`); nothing else moves with it. The callers with a sandbox pass it, so the file goes with
  the sandbox as before: the CLI `--sim` loop (`args._sim_tmpdir`), the orchestrator's AUT and narrator
  (`sim_tmpdir`), the `spawn_sub_simulation` tool's sub-AUT (its parent sim's `sim_tmpdir`), the interactive sim
  (each turn's sandbox) and the Minecraft harness (each AUT's `persistence_dir`, `minecraft_harness._run_minecraft_loop`, `_loop_kwargs` until #1840 PR 5). The console
  handle, `maxim.run()` and the Reachy runtime keep the data home. Not `MAXIM_DATA_HOME`, which would move every
  other store too.
- The pinned functions this touched paid under rule T by extraction (`_run_agentic_loop_body`, `cli._main_impl`,
  `orchestrator.start_simulation_mode`, `api.run`); no touch exemption. `LoopController` takes the run's claimed path
  (`state_path=`) and, built on its own, has none.

### Reason

- Two loops in one process wrote one CWD-relative `state_<second>.json`; one write was lost, and a run's state
  scattered `data/` trees wherever the process was started (#1264; the D15 row of `docs/bugs/README.md`).

### Rejected

- B, an agent-id filename that stays CWD-relative: the Minecraft harness's two AUTs could still collide.
- C, a unique default run id: it changes persisted ids.
- `<data home>/agents/<name>/runtime/` (this change's first draft): a loop run then minted a created-agent-shaped
  directory that `resolve_run_dir` finds.
- Refusing a run id that is not one path segment (`InvalidRunId`, the first fold): a valid caller-chosen id such as
  `demo 1` or an ISO timestamp would stop a run over a diagnostics file.
- A context variable carrying `state_home` past the pinned loop body (the second fold): hidden state; rule T is paid
  by extraction instead.

### Tradeoffs

- `maxim.run(home_dir=...)` with a home other than the data home still writes this file under the data home: the
  loop is not told `home_dir`. (Superseded by the owner decision of 2026-11-18: `api.run` passes
  `state_home=<home_dir or data home>`, so a `home_dir` run's state file is `<home_dir>/runtime_state/<name>/`,
  cleared by `--clear-memory --home-dir <home_dir>`. D15's complete `home_dir` ownership stays open for the
  process-wide stores that remain in the data home.)
- Old CWD `data/agents/*/runtime/` files are not migrated; nothing in Maxim reads them.

## 2026-11-16 — BF2 read for a STALE pre-BF2 row restored by a frozen-prereg re-run whose gate is new (BF2-R1, T1-16 only)

### Decision (owner, 2026-11-16 UTC: "agreed as long as we're completely transparent")

1. **BF2-R1. T1-16 goes to `EARNED 2026-11-13` (narrow) on Exp 63c, with `floor: not measured`.** This is the owner's
   reading of BF2, not its letter. It replaces the strict reading taken on 2026-11-13.
2. **What BF2 says** ([baseline_floors.md](docs/plans/baseline_floors.md) §Owner decisions; the 2026-10-10 record
   below). A NEW `[behavioral]` claim on the LLM path cannot be EARNED unless the full arm beats `bare_llm`, and also
   `llm_notes` for a cross-session claim. "Existing EARNED/MAINTAINED rows keep their status": each owes its floor at
   its next trigger re-run once its harness has the floor arm, and a loss then moves it to `PARTIAL (narrow: floor
   matched)`, not `BROKEN`.
3. **Why its letter does not cover T1-16.**
   - T1-16 was EARNED on 2026-10-04, before BF2, but it was STALE from 2026-10-25 to 2026-11-13, after 1.3.4's
     recall fix replaced the ranker it measured. When Exp 63c ran, the row was STALE, not EARNED, so "keep their
     status" had no EARNED status to keep.
   - The criterion that separated PASS from NOT SHOWN is new in 63b and 63c: R3d, a carried memory displacing a new
     one on the cue's non-goal content keys, on the cue path. Exp 63 never tested it. Exp 63b met the old row's other
     gates (P0–P3, R2′, R3′, R3a) and still read NOT SHOWN. Read by its letter, 63c's claim is a new LLM-path claim.
4. **The strict reading (2026-11-13), and why it was replaced (2026-11-16).** The strict reading held 63c's
   displacement claim to be a new LLM-path claim, which cannot be EARNED before B2/B3. It was replaced because 63c's
   prereg, frozen with the owner's approval on 2026-11-10 before any data existed, pre-committed the consequence:
   "PASS → T1-16 EARNED (narrow, the wording above)" ([prereg](docs/experiments/exp63c_scripted_recall_prereg.md)
   §Attempts).
5. **Scope: this one row only.** BF2-R1 is NOT a precedent for any other STALE row, and NOT a route for a new claim to
   earn before its floor. Another case needs its own owner decision.
6. **The owed floor.** T1-16 owes its floor at B3 (`bare_llm` and `llm_notes`). A loss there moves the row to
   `PARTIAL (narrow: floor matched)`. Until then the row carries `floor: not measured` in its status prose.
7. **The evidence.** Exp 63c is the sole evidence. Its code-under-test (9176025a, clean tree), n_ctx (8192 on all four
   fields) and served GGUF (SHA-256 `3e0039fd…ccf9`, basename match, on every accounted call) are machine-stamped, not
   operator-attested. Only the AUT's own slot is not established (`aut_model_attribution: not_established`, B0b). The
   claim needs only that every accounted call was that file (prereg OD-c4/OD-c5), because the ranker is model-free.
8. **Transparency.** Every surface that shows the row's status states points 3, 4, 6 and 7, and the design caveats under Tradeoffs: the ledger row
   ([behavioral_graduation_candidates.md](docs/plans/behavioral_graduation_candidates.md), T1-16), the README results
   table, the experiments index and the 63c prereg's outcome header.
9. **No evidence exception.** No evidence exception was recorded in `docs/experiments/evidence_exceptions.json`: the evidence gate's pass table already lets an `exp63c_verdict` PASS support EARNED (narrow), so the move needs none, and an exception there would act as a waiver for those verdict bytes rather than a record. The override is recorded here and in the ledger row; a record-only
   exception kind is a mechanization follow-up: backlog M91 ([outstanding.md](docs/plans/outstanding.md) §Mechanization backlog).

### Rationale

The weak-evidence rule recommends the strict option by default, and it was taken first. The owner replaced it on the
ground that the frozen prereg had already stated, before any data, what a PASS would mean for the row. The evidence
itself is not weak in the rule's sense: the code, model file and context size are machine-stamped, and the run is not
a typed abort.

### Tradeoffs

The row is EARNED before any floor comparison, on one run with one model and a scripted narrator. Its 4 of 4 was close
to guaranteed by design, because each cue reuses its plant's words; what was at risk was the live AUT's echo, measured
at 0 on every cue's non-goal keys. AUT restatements of the facts also won on 3 cues (on turn 5 one tied the planted fact
at 4 v 0); fact B surfaced on turns 1–2 through a phase-1 AUT restatement, not its planted record, and fact D's
planted record on control turn 6, before its cue; completion uses designer-chosen answer keys and is not a selection
claim. B3 can still narrow the row. The narrow qualifier, the floor line and the stated
caveats carry that cost on every surface.

## 2026-11-11 — Hybrid arbitration is a 1.5 candidate line: the substrate acts by default, the LLM is called when the substrate is unsure, and a default mode network works at idle

### Decision (owner, 2026-11-11, direction only; design in [docs/plans/hybrid_arbitration.md](docs/plans/hybrid_arbitration.md))

1. **A parallel paper line, not a 1.4 rung.**
   - No `src/` change for this line before the 1.4.0 cut (mechanization backlog M89). This also keeps `NAc.recommend_action`'s selection path untouched while E1's mechanism lives there.
   - Before 1.4.0 the line is paper, plus Step 0: a calibration analysis of the `NAc_RECOMMEND` provenance logs that
     already exist. If those are too thin, a substrate-only logging re-run.
   - It is never active in an E1–E3 arm. Until mechanization backlog M88 closes, that rule is policy, not a check.
   - Its claims are candidate 1.5 headlines.
2. **Arbitration is per decision, at the cognition layer.** This does not reverse the 2026-07-17 HYBRID decision or its
   deferred plan ([deferred/hybrid_substrate_reflex_runtime.md](docs/plans/deferred/hybrid_substrate_reflex_runtime.md)).
   That plan rejected `aut_mode="hybrid"` for a motor reflex running UNDER the LLM, which needs no mode switch. This
   line needs a per-decision choice between two controllers; how it is switched on is HA-O1. The two compose.
   - **SF-1 (one-way inhibition) carries over unchanged.**
   - **BL-4 (NAc separation) does NOT carry over.** This line shares one NAc between the controllers on purpose, so
     that LLM-chosen actions can become habits. The resulting Wire-A content is owner decision HA-O9.
   - The new mode value is not the July-rejected literal `"hybrid"`.
3. **The default mode network is the idle-time half, not the substrate path.** It is bio_faithful_roadmap Stage B,
   now its own plan, [idle_dmn_coordinator.md](docs/plans/idle_dmn_coordinator.md).
   `default_network/` stays a salience/reactive layer under a historical name. Two docs that called it a DMN are
   corrected in the same change.
4. **The claim is efficiency first, and two-sided.**
   - The hybrid must beat substrate-primary and the floors on outcome.
   - It must also be non-inferior to llm-primary, at a fraction of the LLM calls.
   - BF2 binds every claim of the line, so none EARNs before B2.
   - The hybrid becomes the default only by a later owner decision.

5. **The design decisions (owner, 2026-11-12; HA-O1–HA-O16 in the plan).**
   - **The mode value** is named for the arbiter and enters through exhaustive dispatch.
   - **The substrate acts by default**, after a per-world hold that is scaled by conflict.
   - **Pre-emption is asymmetric:**
     - the LLM pre-empts on authority;
     - the substrate pre-empts only on danger or staleness, with self-caused changes excluded;
     - the habit the LLM overrode is suppressed, capped, and cleared by any danger event.
   - **A safety floor (HA-O16).** The LLM can never override, withdraw, cancel, delay or suppress a danger-selected
     or protective action.
   - **Coupling is a two-way 2×2 with the both-on cell primary.** The LLM → substrate direction goes through the
     shared [foreign_advice_layer.md](docs/plans/foreign_advice_layer.md): credit-isolated, never persisted or
     promoted. Advice-flipped actions are stamped `substrate_advised` and credited as LLM choices.
   - **Credit is per chooser.**
   - **The claim** is per-decision efficiency across a portfolio, under the project's effect-size pass rule. Each
     member has its own comparator role, and a safety DEGRADE vetoes the claim.
   - **The first evidence slice** is a one-cell, boundary-only Exp 49 re-run, reported as exploratory.
   - **The arbiter is ExecutiveFunction Stage 3, revived for this line.**
   - **Split out into four plans of their own:** the advice layer (above), mid-action cancel
     ([sem_interruptibility.md](docs/plans/sem_interruptibility.md), owned by embodiment, MP13 for the robot),
     the learned hold ([learned_hold_window.md](docs/plans/learned_hold_window.md)), and the idle DMN coordinator.
     The chooser stamp joins M1.
   - **`default_network/` keeps its name.**

### Reason

Exp 49 split the two controllers cleanly. The substrate was about 20× faster where its policy applied, and the LLM
crossed a trap the substrate could not. Exp 37/38/40 found that when the substrate only annotates the LLM's prompt,
the coupling follows the LLM's prior: the prior dominates it, or the substrate amplifies the prior. Letting the
substrate act, and escalating only when it is unsure, replaces that coupling without a new bus or bio-system. The
arbiter is proposed as the deferred ExecutiveFunction Stage 3.

*Correction 2026-12-26:* Exp 38 and 40 are withdrawn, because the harm never reached the agent
([account](docs/experiments/38_counter_prior_substrate.md#correction-2026-12-26-the-harm-never-reached-the-agent)), so
they support neither "the prior dominates it" nor "the substrate amplifies the prior". Exp 37 is not withdrawn, but had
the same missing scene effects. The decision stands on Exp 49.

### Tradeoffs

- A per-tick arbiter adds a third control path to a loop still being decomposed. That is why no `src/` lands
  before the 1.4.0 cut, why the mode enters through exhaustive dispatch, and why it is composed once in the
  loop-stack builder.
- The full design depends on about ten unbuilt plans or stages owned by other lines, among them GL3.B7's stale-LLM
  pre-emption (not GL3.B4). So a 1.5 EARNED claim is unrealistic. The first slice is a one-cell Exp 49 run that
  needs neither GL3.B7 nor the advice layer.
- Confidence is not calibrated today, so the line can stop at Step 0 (no rising calibration curve).

## 2026-11-02 — The bounded stop: the library never exits, sessions have one owner, and the CLI owns signals (#1438, #1344)

### Decision (owner, 2026-10-25/26, 2026-10-30 and 2026-11-02; design in [docs/plans/bounded_stop.md](docs/plans/bounded_stop.md))

1. **The library never exits the process.** It saves within the deadline it is given and RETURNS. Only a process Maxim
   owns handles signals and exits.
2. **Session ownership is its own layer.** A hub session is `CLOSED → OPEN(gen, owner) → ENDING(gen) → CLOSED`, and `owner=`
   is required: the object that opens a session is the object that closes it.
3. **The CLI's handling (2026-11-02).** One handler covers every `maxim` command. Once a memory session opened, a signal is
   cooperative. A sim exits 4 on a stop (a typed abort, never evidence), also before a session, and a mode not yet known
   counts as a sim. A non-sim mode exits 0 unless it really failed. A robot run's yield exits 0, `maxim serve` after one
   signal exits 0 instead of 143, and the menu exits after a stop. A watchdog ends a stop that does not finish, exit 75.

### Reason

Thirteen design passes kept finding new failure classes from two sources: the library owning process exit, and keeping
consolidation alive under a budget. Narrowing the library to "save and return" ended them. The CLI's handler takes no
lock because it runs on a main thread that may already hold the stop module's locks.

### Tradeoffs

- Ctrl+C during a menu sim ends the program; `/cancel` is how to end a sim and stay.
- After a SIGTERM a run can live up to 32 s, so `pkill` followed at once by another run can collide with it.
- A hang in module teardown, after daemon threads freeze, is not bounded by the watchdog.

## 2026-10-29 — Reachy motion path: no too-fast, wrongly-referenced or mid-path-unsafe command reaches a motor (MP1–MP12, #1499)

### Decision (owner, 2026-10-26 and 2026-10-29; design in [docs/plans/motion_path_model.md](docs/plans/motion_path_model.md))

1. **MP1 (O1). The neck-path rule.** A move whose SDK-sampled path twists the neck past its endpoints by more than
   10° (or past 90°) is split into chunks when its duration is a default or derived one, and refused (`path`) when
   the caller chose it. Every chunk is sampled before any moves.
2. **MP2 (O2). Rate.** Average speed ≤ 180°/s, and each method's peak ≤ 340°/s. A default or derived duration is
   stretched; an explicit one that is too fast is refused (`rate`).
3. **MP3 (O3). The reference is the daemon's public `GET /api/state/full`,** read fresh before every dispatch and
   between chunks. A failed, malformed, non-finite, torque-off or impossible read refuses (`reference`). The WS pose
   cache stays for observation only.
4. **MP4 (O4). No refusal kind feeds the gaze or workspace-bounds learners.** The motor worker books a success only
   on an ok `MotionOutcome`, and re-syncs Selfy's pose mirror after any other outcome. PR 2 adds the enqueue ticket that
   tells the tools the real outcome (a tool failure still reaches the tool-outcome path, as before), and DN books a
   move on its own tick from that outcome. Only a completed move or an `ik` failure teaches the spatial learners.
5. **MP5 (O5). Lifecycle motion goes through the controller**, and the lint extension to the SDK's lifecycle calls
   lands in PR 3. The no-motion facade for `Selfy.mini` is a follow-up.
6. **MP6 (O6). `automatic_body_yaw: true` is a typed config error** (`InvalidConfigError`) at construction. The
   controller asserts `set_automatic_body_yaw(False)` at connect and before every wake, and refuses motion until
   an assertion succeeds; every `ReachyMini(` passes the argument explicitly.
7. **MP7 (O7). The `RobotController` ABC's motion and lifecycle methods return `bool | MotionOutcome`**, read through
   `as_outcome`. The return type was widened, not replaced, so 1.x plugins that return `bool` keep working; the
   registry broadcasts keep `dict[str, bool]`.
8. **MP8 (O8). Maxim replaces the SDK's `wake_up` and `goto_sleep`** with the same steps, each one a clamped
   controller dispatch. The SDK's ±3.05 rad sleep antennas never reach a motor; they clamp to ±`ANTENNA_LIMIT_RAD`
   (90°, until the hand-measured range). Torque is unchanged: the SDK's sleep never disables the motors.
9. **MP9 (owner, 2026-10-29, from the stop-fence review and its delta round). A stop latch.** `goto_sleep` and
   `disconnect` set it; while it is set `goto_target` and `look_at_pixel` refuse (`cancelled`) without waiting for
   the lock, and the controller reports `is_awake=False`. So no head or body command that starts after a stop moves
   the robot, tool threads included (PR 2's queue close covers only queued commands; `move_antenna` is not gated
   until its PR 2 delegation). Only a wake that SUCCEEDS clears it. `connect` clears a latch that `disconnect` set,
   never one a sleep set, so a reconnect while asleep stays stopped. When a wake and a sleep race for the lock, the
   robot ends asleep and latched (fail closed; the racing wake is lost and can be repeated). A sleep with no SDK
   handle (mid-reconnect) latches and then refuses, since nothing was made safe. Every latch transition runs under
   one lock with the stop generation, so no two can interleave. One visible consequence: if a run's controller was
   disconnected mid-run, `api.py`'s release now finds the sleep refused and keeps the connection (raising
   `HardwareError` as a cleanup error that never hides the run's own), where it used to release cleanly. Selfy's Blackwell path never calls `wake_up`, so
   after a sleep in that process head and body moves stay refused (fail closed) until a wake.
10. **MP10 (owner, 2026-10-29). After an SDK timeout, wake refuses until the robot has settled; sleep waits up to
    2 s for it to settle, then refuses.** One stop generation is taken per wake or sleep and checked before every
    step and chunk, so a stop ends the whole sequence.
11. **MP11 (owner, 2026-10-29). Sleep with torque off is already safe:** `goto_sleep` returns ok and moves nothing
    when the daemon reports `control_mode: disabled`, so a failed wake (which disables torque) releases cleanly.
12. **MP12 (owner, 2026-10-29). The fresh read keeps its 100 ms deadline (300 ms with an auto-tunnel or any
    `localhost_only` connection: a manual tunnel, or a daemon on the same machine)
    with one retry for the reads between chunks and after the last chunk, never for a move's first read;** each read's
    time is logged at DEBUG, and the p99 is measured on the rig before release.

### Rationale

The SDK moves the head along the world SO(3) geodesic, the short way round, while the body follows its joint line,
so whenever body and neck together ask for more than about 180° of world yaw, the neck passes about 180° mid-move
with both endpoints legal. It was live through `center_vision` from a turned body, every SDK `look_at` (which also
sends the body to 0), wake and sleep from a turned body, and large turns: the 2026-08-07 "head snapped to the
opposite extreme" failure (docs/agents/embodiment.md §1). A σ threshold alone misses it: with roll and pitch
moving, a σ = 149.6° move sweeps to 179.7° (verified with the SDK's own interpolation), so the rule samples the
SDK's path. A stale or guessed reference is the same failure one step earlier, hence the fresh REST read and no
`0.0` fallbacks.

### Consequences

- A turned robot re-centres before it wakes or sleeps (split, ≥ 2 s), and `look_at` no longer moves the body.
- While asleep the antennas rest at ±90°, not folded at ±175°, until the measured range replaces the limit.
- Unit tests serve the controller's REST read from a fake daemon (`tests/unit/_reachy_fakes.py`). The copies of the
  SDK's interpolation, lifecycle poses and REST shape are pinned to the installed SDK by
  `tests/unit/test_reachy_sdk_contract_1499.py`, which skips where the SDK is absent: every CI lane today, until R2's
  reachy cell exists.
- In PR 1 nothing sets `duration_policy="exact"`, so the `rate` and explicit-`path` refusals are reached only once
  the tools adopt it (PR 2); a model-chosen duration is stretched meanwhile. `move_antenna` stays a raw SDK
  primitive (clamped, last-mile-checked, no rate cap or lock) until its delegation in PR 2.

## 2026-10-26 — Reachy motion safety: no non-finite, bad-duration or instant command reaches a motor (MF1–MF10, #1496)

### Decision (owner, 2026-10-26/27; design in [docs/plans/motion_finite_1496.md](docs/plans/motion_finite_1496.md))

1. **MF1. #1496 is a 1.3.4 exit item, split from #1499.** #1496 closes the non-finite / duration / clamp /
   instant-path class. The frame, rate, `look_at`-body and mid-move neck-sweep class is #1499, also an exit item.
2. **MF2. Durations lie in [0.1 s, 10 s] inclusive; a non-finite duration is always refused.**
3. **MF3. A non-finite value is refused, never clamped; a finite out-of-range value is clamped, as before.**
4. **MF4. An explicit duration outside the range is refused; a default or derived one is lifted into it.**
5. **MF5. `cartoon` interpolation is refused** (it overshoots its target by 10%), and an unknown method is refused
   instead of silently becoming minimum-jerk.
6. **MF6. The orient body-yaw delta is capped at ±90°; antennas at ±90°** (provisional, until the hand-measured
   range), always interpolated (the instant `set_target` path is gone).
7. **MF7. A refusal is a typed `MotionRefused`** (a `HardwareError` and a `ValueError`, with a `kind`), and validation
   never sits inside a handler that substitutes a default motion or a success.
8. **MF8. A bad orient delta in a body YAML makes the robot run bodiless with one ERROR**, following the existing
   unusable-body rule in `_resolve_body_wiring`.
9. **MF9. A non-finite present pose is refused at the last mile as defence in depth.** Over the WS transport it cannot
   fire (the daemon sends `null` and the client drops the message); the hardware signal, a stale cache, is #1499's.
10. **MF10. `scripts/` is in scope for the raw-SDK lint**, with the live harnesses allow-listed by name and reason.

### Rationale

A NaN `head_yaw` in a body YAML commanded a 160° body swing in 1 s, because every `max(-L, min(L, x))` clamp on the
motion path turns NaN into a full-range move, and motors 2+3 had already been destroyed by an unclamped pose
(docs/agents/embodiment.md §1). Five adversarial design rounds kept finding a deeper, pre-existing class (frames and
the mid-move sweep); splitting let the bounded class ship while #1499 is designed. Refusing explicit-but-bad input
while lifting derived durations keeps the robot moving under its own defaults and never guesses what a caller meant.

## 2026-10-24 — Grounding T8 (b) design-review decisions (G21–G30)

### Decision

The T8 (b) four-lens design reviews of `docs/plans/thalamic_relay.md` (GL3) and
`docs/plans/latent_forward_model.md` (GL4–GL5) read both plans at `d9dffe6e` (reports:
`docs/plans/reviews/grounding_gl3/` and `docs/plans/reviews/grounding_gl4/`, one file per lens). They returned
12 and 10 DO-NOT-BUILDs. The owner took the strict option on every one on 2026-10-24. Each plan's "The T8 (b)
four-lens design review" section lists each DO-NOT-BUILD with the place it is folded. G1–G20 stand.

1. **G21. GL5's acquired-equivalence test gets a mediating path, and its credit is split.** Both the
   confounding and bio-faithful lenses showed that the shipped kernel-ridge predictor and the α blend predict
   C ≥ B, the sensed baseline's ordering, so as drafted S5 could only confirm the baseline. S4 now forms
   consequence nodes from each item's experienced Stage-1 outcomes and freezes their membership at the end of
   Stage 1. A fast learner keyed on the node carries Stage-2 value, and B is read through its node membership.
   The acquired-equivalence gate (Δ_B − Δ_C > a pre-registered margin) credits only that consequence
   representation, and it must beat `tabular_q` and `random` (BF2). The sensed-similarity baseline is reported,
   not gated, because beating a baseline that predicts the wrong sign is cheap. A separate untried-item arm
   credits the `ConsequencePredictor`, which must beat the per-item outcome twin there. A floor match on
   either arm is `PARTIAL (narrow: floor matched)`. A composed-loop toy must predict B > C, and show every floor
   does not, before S5's prereg. G13's design stands; this decision supplies the path G13 assumed.
   *Why split:* on items the agent has tried, the per-item outcome twin is the mediating mechanism itself, so
   "beat the twin" could not pass there.
   *Pre-merge review notes (2026-10-24):*
   - `ECConfig.frozen_centroid_modalities` freezes a node's prototype only. The path therefore names two new pieces:
     a per-item → node membership map, and a freeze trigger that only the S5 harness calls, tiered as an experimenter
     control.
   - `NAc._reward_bias` cannot carry the value. It is one scalar, clamped to [0, 0.20], and it widens the EC
     recognition radius.
   - On a learner-state readout, `tabular_q` and `random` are zero by construction. The AE gate must also beat
     matched-class floors: the same learner keyed on identity-similarity nodes and on sensed-reading nodes. This is
     G21's strict reading, folded by the review and reported to the owner.
2. **G22. The Cerebellum learns signed body reafference.** Its S1 target is the per-sensor change of the
   invoked affordance's declared body sensors, net of declared drift, on caused entries only. The existing
   object-readings model stays beside it, and alliesthesia is applied when the prediction is read. Level terms
   (valence, `drive_pain`, urgency, `deviation_after`) leave the target. The observe call moves from
   `tool_bridge.py` into the executor, where the consequence record exists. Q6 ("no situation in the key") is
   safe under this target and is decided.
3. **G23. S0b captures on shipped bodies only.** The capture is many short fresh-body sessions with scene and
   name order permuted. The prereg computes the expected number of records away from the range edges from the
   YAML before capture, and restates its floors if they cannot be met. There is no capture-only body, and
   apparatus resets are never training pre-states.
4. **G24. GL3 takes the strict fold on all seven DO-NOT-BUILD clusters** (plan rows TR18–TR24):
   - Every PainBus publish stays at its transduction pass (the W-4 order), and `affective_slow` adds deliveries
     only to sinks that are not PainBus subscribers.
   - Per-pass body transduction is a named GL3.B4 prerequisite, settled with #1176, with sham and negative
     controls.
   - GL3.B1's provenance is always recorded and acted on only behind the OFF credit flag.
   - The registry is bound to the Embodiment.
   - Provenance reaches the writers that credit, `apparatus` gets a producer, and the GL3.B1 PR lands the M39
     lint plus a route counter.
   - The last writer of each sensor is stamped at write time.
   - GL3.B3 has a named cradle harness and a drain hook on the tool path.
5. **G25. GL4's remaining DO-NOT-BUILDs fold as the lenses proposed:**
   - S2 is re-scoped as a capability check.
   - S3 names the `--sim` AUT's real session-end seam, which is fenced (#1449).
   - S1 records raw inputs, and S2/S3 embed them offline.
   - The `object` block is what a receptor delivers to the AUT, marked absent when nothing was sensed.
   - Consequence ranges are centred on [−1, 1], so "nothing happens" is the zero vector.
6. **G26. G23 applies to the S0b capture; S5's per-trial reset is a control.** S5 resets the body to a frozen
   pre-state band before every trial, as G21's artifact-route fold requires. The reset is stamped `apparatus` and never
   trains the predictor. The S5 prereg says how this squares with G23. *Narrowed by the pre-merge review:* the reset
   forms no training pair.
7. **G27. The acquired-equivalence readout is learner state, and T9 is reworded to match.** There is no selection
   seam on tried items (Q12: none). The AE gate reads the node-keyed learner's value through node membership, so T9
   claims that the consequence representation carries learned value from A to B, measured as learner state. It makes
   no claim about choice. The "blocks it where names collide" half is carried by an acquired-distinctiveness arm.
   *Pre-merge review notes (2026-10-24):* the arm has its own gate. Which ledger row an EARNED result writes is asked at S5 start. The strict default is a
   narrow learner-state row, with no `[behavioral]` graduation and no T1-5 supersession on its own.

8. **G28. #1176's per-pass body transduction lands unflagged.** It is the root-cause fix for L1, so it ships in
   #1176's own PR, not behind a GL3 flag, with its own trigger walk and the T1-13/14/15 re-runs. The latency record
   is re-frozen as v2 after it lands. GL3.B4 then gates action latency given a publish, comparing the preemption flag
   on and off on that tree, and reports publish latency. (Plan row TR28; ratifies a fold of the pre-merge review.)
9. **G29. An unwritten writer-kind slot reads as `legacy`.** It is not a new provenance kind. A missing slot means the
   sensor has not yet been written, the reader maps it to `legacy` (credited as today), and nothing defaults to
   `experienced`. The share of experienced drift that reads `legacy` is reported. (Plan row TR29.)
10. **G30. The matched-class floors are binding.** The AE gate must beat the same node-keyed learner keyed on
    identity-similarity nodes and on sensed-reading nodes, as well as `tabular_q` and `random` (BF2). Only the margins
    are set at S5 start.

### Rationale

Every finding was folded with its strict option, the default recommendation for a gate (CLAUDE.md "Weak evidence
never gates"). G21's split was asked separately, because the first form of the T9 option ("T9 must beat the twin")
contradicted the mediating path it was paired with. G26 and G27 were asked after the fold, when it surfaced a
conflict between G21's reset and G23, and showed that the mediating path's AE readout is learner state. G28–G30 were
asked after the three-lens pre-merge round, whose folds had taken those three choices on the owner's behalf; the
owner took the strict option on each, and stopped the rounds there because the findings had converged. Follow-ups that touch built tests or `src/` are filed:
#1449 (the AUT session end) and #1450 (the GL3.B0 red-gate positive controls and one protective-pick world).

## 2026-10-14 — A leader fails closed, shipped as a patch (L1–L5)

### Decision (owner, 2026-10-14)

1. **L1. The default role is `solo`.** A leader binds every interface and serves remote admin, so a machine becomes
   one only through `MAXIM_ROLE`, `config.json::role` or a cloudflared config.
2. **L2. A leader without a usable mesh key refuses to start**, naming the key path and the fix. There is no escape
   flag for a leader. `maxim oasis serve --insecure` stays the one explicit, operator-typed auth-off server, and it
   never serves remote admin.
3. **L3. Remote admin is opt-in** (`proxy.allow_remote_update`, env `MAXIM_PROXY_ALLOW_REMOTE_UPDATE`). The legacy
   `MAXIM_ALLOW_REMOTE_UPDATE` is ignored with a warning, because older leaders set it themselves and a remote restart
   (`os.execv`) inherits it.
4. **L4. The leader's llama-cpp-server binds loopback**, and peers reach it only through the LeaderProxy.
5. **L5. It ships in the next 1.3.x patch as a security break**, under a private GitHub security advisory first
   (SECURITY.md), with the migration in the CHANGELOG.

### Rationale

An audit from the AvServ side (a safety-of-life server sharing a host with a Maxim install) found that a machine with
no configuration became an unauthenticated, LAN-reachable leader with remote restart/update/model-swap enabled. The
pre-code design pass then found that the `/v1/debug/*` localhost bypass served logs to the internet through any
cloudflared tunnel. Each of these was fail-open, so the strict option was taken. The semver cost (a patch that
changes the default role, a function signature, an env var name and remote-admin availability) was accepted over
leaving a known-open default in place until 1.4; 1.1.1 is the precedent for a behaviour change in a patch release.

## 2026-10-11 — B1 evidence: the BF2 obligation lint and lost attempts (D1–D2)

### Decision

1. **D1. The BF2 obligation is enforced for T1-13 now** (`scripts/lint_bf2_obligation.py`, in the CI lint job): if the
   newest counted `b1_verdict` (floor-matched at any status, or an ESTABLISHED `FLOORS_BEATEN`) is floor-matched, T1-13 sits below PARTIAL or at `PARTIAL (narrow: …)` re-dated on or
   after the verdict's data; B1 verdicts are append-only by (data_sha256, value); only an ESTABLISHED `FLOORS_BEATEN`
   clears it. The obligation is pass-table data (`obliges` on the `b1_verdict` entry), read from the merge-base so a PR
   cannot loosen its own. A partial mechanization of backlog M46.
2. **D2. A lost attempt is consumed, never rerun:** the harness writes an `attempt_start` header before each attempt,
   and `--resume` closes every orphan start with an `unrecorded` refusal row; the `b1_campaign` rule requires each start
   to have exactly one row.

### Rationale

The adversarial design pass on the approach note (docs/plans/archive/baseline_floors_b1_evidence.md, five rounds) found that a
FEAR-only Exp 60 re-run could re-earn EARNED over a floor-matched B1 verdict (the gate gates moves, not missing moves),
and that a crash mid-attempt let `--resume` restart the key after its outcome was seen. Both were taken as the strict
option. The cost of D2 is that an accidental crash on a gated arm makes the campaign INCOMPLETE; a harness bug fix
already forces a fresh campaign file (one code tree per file).

## 2026-10-11 — B1, the Exp 60 floor: design decisions (OD1–OD5)

### Decision

1. **OD1. The binding BF2 tabular floor for Exp 60 is Q_EXPLORE** (a model-free learner given 10 executed
   training episodes), not Q_YOKED (same experience, no executed actions), which cannot lose because the pain is
   independent of the proposed action. RANDOM is the random floor.
2. **OD2. Eight seeds per arm (11–18); the raw-sensor arm Q_EXPLORE_RAW is run** to separate the EC's split from
   Wire-4.
3. **OD3. The Q-learners' per-tick cost is game-native:** −(20 − oxygen)/20 while in water, plus any pain publish.
4. **OD4. T1-13 is annotated now** (prose, no status change) with the run-2 finding that only the first post
   placement is a fear-only read, and that the escape comes from a designer-specified defensive prior.
5. **OD5 (after the harness build). The tabular learner runs with γ = 1 and Q₀ = −2** (the pain components of a pain
   episode; any Q₀ from −1 to −10 works once γ = 1), not v3's γ = 0.9, Q₀ = 0.

### Rationale

OD5: an offline toy model driving the real learner with live timings
(docs/experiments/rationale/b1-exp60-floor/learner_sim.py) put v3's Q_EXPLORE at ≈ 0.10 on the first post
placement (RANDOM ≈ 0.15): every untried action outranked a tried escape, which pays for its ≈ 2.6 s of blocking,
so the floor explored instead of learning and would have lost by construction. With γ = 1 and Q₀ = −2 all three Q
arms reach ≈ 1.0 at K = 10, so the expected H2 tie stands against a competent floor. The rejected options were
keeping v3 and amending H2 (a strawman floor) and raising K to 30 (≈ 0.33). The same build found two credit defects
(a surfacing credited to a pick made after the head cleared; a shore pick before the teleport executing in the
window), fixed as prereg rules 16–17.

The four-lens design review (docs/experiments/rationale/b1-exp60-floor/) found v1's floors either unable to lose
(Q_YOKED) or unable to win (a sparse pain-only reward), the primary DV contaminated by a positive-link habit, and
the claim crediting Wire-4 with the prior's choice of act. The strict option was taken on every decision. The
expected outcome, stated before data: FEAR beats RANDOM; Q_EXPLORE ties; the Exp 60 row then takes
`PARTIAL (narrow: floor matched)` with the sample-efficiency gap (zero executed training actions) recorded.

## 2026-10-10 — Baseline floors B0: split, and the gate reads the schema from the code that ran

### Decision

1. **Split (owner decision).** B0 records which models served a sim's calls, per router object, plus its
   scenario inputs, global seed and session index; it makes NO claim about which model served the agent
   under test (`aut_model_attribution: "not_established"`). AUT attribution is B0b, after #1227 (a call-site
   identity the request dict cannot override) and #1228 (the AUT's FearAgent and ExecAgent use the AUT's
   router).
2. **The evidence gate reads `PROVENANCE_SCHEMA` from the executed commit's `src/maxim/simulation/report.py`**
   (a plain top-level int assignment), anchored at the first first-parent commit on main that defines it;
   a descendant may not carry a lower value, and no anchor in a shallow clone fails the gate.

### Rationale

Fifteen adversarial passes on the design (docs/plans/baseline_floors_b0.md) showed every scheme attributing
calls to agents failed on request-context identity, and router-object attribution cannot see AUT calls made
on the narrator's router. A schema the record declares about itself would let a record opt out of the checks.

## 2026-10-10 — Tool-failure credit Stage 2 (#1200): TF4–TF9

### Decision

1. **TF4. No reflexion for tool failures** until the memory-strength Phase 2c tag counts one event once
   (`site` is recorded but read by nothing): the Hippocampus trace count and recall stay unchanged.
2. **TF5. No temporal event and no SCN registration** for a tool failure: eligibility and the SCN stay exactly
   as today (#1180 is parked).
3. **TF6. Interactive writers documented, not gated:** `tool_dispatch.record_outcome` and `PlanHistoryBridge` are
   named as ungated NAc writers in the interactive-gate invariant; gating them is a separate change.
4. **TF7. The cut is exact-signature only:** dispatch skips its NEGATIVE `tool_result` link only when its
   signature equals the one the bridge booked (the executor stamps it); compound and aliased signatures book
   as today.
5. **TF8. Session A's fenced `agent_loop.py` is coordinated, not edited** (sequence agreed with Session A and the
   owner, 2026-10-10): this PR adds `record_outcome`'s keyword with a TEMPORARY `None` default plus a guard test
   holding every other caller to it (agent_loop's two sites allowed by exact count); Session A then lands the
   loop's two call-site lines (hard rejection, agent-fallback except); a follow-up drops the default, which a
   strict red gate in this PR pins (`#1221`). **Done 2026-10-11:** Session A's sites landed in #1231 and the
   default was dropped under #1221; the keyword is required.
6. **TF9. Speculative calls book nothing:** prefetch runs its calls inside the executor's `speculative_calls()`
   context (never a model-writable action key) and the bridge books neither
   valence for them (the agent did not choose them), which also removes today's speculative POSITIVE links.

### Rationale

Each option chosen keeps Stage 2 to what TF1 asked for (one attributed NEGATIVE with a real RPE per failure
that ran) and leaves every other learning surface measurable as unchanged by the stage's fingerprints
(`docs/plans/tool_failure_credit.md`, Stage 2 design).
## 2026-10-10 — Baseline floors (BF1, BF2)

### Decision

1. **BF1. Baseline floors are a parallel line, not a 1.4 Phase 0 item.** The bare-LLM, generic-memory
   and non-LLM arms live in [docs/plans/baseline_floors.md](docs/plans/baseline_floors.md). They touch a
   survival rung only as declared arms in its prereg, and the bare loop's `src/` work waits for the
   `start_simulation_mode` decomposition.
2. **BF2. A new claim earns only over its floor, strict by default.** LLM path: the full arm beats
   `bare_llm`, and `llm_notes` for a cross-session claim. Substrate path: it beats `tabular_q` and
   `random`. A row that does not takes `PARTIAL (narrow: floor matched)` with its boundary result in the
   prose. Rows earned before 2026-10-10 keep their status and owe the floor at their next trigger re-run
   once their harness has the arm; losing then moves them to `PARTIAL`, not `BROKEN`. Consequence: no new
   LLM-path claim can be EARNED until the bare loop exists (and `llm_notes`, for a cross-session claim), which waits for the
   `start_simulation_mode` decomposition. Enforcement is mechanization backlog M46 until the evidence-gate
   check lands.

### Rationale

No ledger row had ever been compared with an agent lacking the bio layers: earning meant beating Maxim's
own ablations (Exp 60's FEAR vs ABLATED; Exp 37's arm A is the full stack). A four-angle code dive on the
owner's draft found that 1.4 Phase 0 item 2 forbids new public names and that §What is NOT in 1.4 excludes
a benchmark framework, so the line cannot live there (BF1). The strict option was recommended and taken
(BF2), following the weak-evidence rule's default.

### Tradeoffs

E1–E3's preregs grow two declared arms each, and B1 (the Exp 60 floor) may show a tabular learner matching
the earned fear, which would narrow that claim to what a tabular learner on the same keys does not do
(transfer between agents; cross-pool transfer is credited to the EC's keying, which both arms share). Both costs are the point of the rule.

## 2026-10-10 — Tool-failure credit (#1200): TF1–TF3

### Decision

1. **TF1. Staged design B.** A failed tool teaches through the tool-pain bridge's direct, attributed
   path (a new `ToolPainBridge.record_tool_failure`), not through the PainBus; `tool_dispatch` skips its
   duplicate NEGATIVE `tool:X` booking only for a failure the bridge booked (a failure-only cut, declared by
   an executor stamp; success links unchanged; clarified at the plan review). A stale-success defect is fixed first, on
   its own issue. A felt-only FRUSTRATION PainBus signal comes later, once `Reaction` carries its kind.
2. **TF2. Only tools that ran** earn failure credit (the invocation reached `tool.run`, returned or raised); a hallucinated or
   inactive tool name is a cognitive error, not a tool failure.
3. **TF3. Suppressed while a human drives** (the existing interactive learning gate).

### Rationale

A five-angle dive (`docs/plans/tool_failure_credit.md`) showed tool failure was never wired on `main` (PR
#114 wired and un-wired it the same day), and that putting it on the PainBus as it stands makes learning
worse: the context-similarity NAc subscriber steals the bridge's pending event, the shared cooldown
misattributes failures across tools, and downstream consumers treat frustration as harm. The bridge's
direct path gives each failure one attributed booking and a real RPE, which the memory-strength design
asked for.
## 2026-10-10 — #1180 parked; the SCN-coupling stub demoted

### Decision

1. **#1180 (the temporal-credit validation) is parked until GL2c.** No pre-registration or harness is
   built now; the issue re-opens when GL2c's satiation producer gives
   `TemporalCreditDistributor.distribute` a real positive reward, and the four-lens design review runs
   then.
2. **The bio-memory SCN temporal-coupling stub is demoted from `[behavioral]` to `[engineering]`**
   (superseding the 2026-10-08 call to keep the tag pending the run). It re-graduates only through a new
   ledger row earned by that later run.

### Rationale

A code map taken before drafting the pre-registration (2026-10-10) showed the behavioural test cannot
succeed by construction: every live reward reaching `distribute` is negative (the only positive `Reaction`
constructor, `CerebellumModulator`, is Dormant); `NAc.credit_node` clamps `reward_bias` at ≥ 0, so a
negative share is a no-op; the cluster paths substrate-primary selection reads never pass through
`distribute`. A `[behavioral]` tag no experiment can currently earn is a claim the code cannot back; the
strict options were taken (`docs/experiments/temporal_credit_validation.md`, PARKED block).

## 2026-10-09 — Thalamic relay GL3.B0 decisions (TR1, TR2)

### Decision

Asked at GL3.B0's start (`docs/plans/thalamic_relay.md` §6, §11), both on the strict recommendation:

1. **TR1. The dead preemption scaffolding goes Dormant, not deleted** (L7, #1179):
   `runtime/preemption.py::PreemptionCircuit`, `ExecutionTracker`, `MaximAgent.wire_preemption`, the
   `check_hold` branch and the `capture_before` guard will be marked `Dormant since 2026-10-07: never
   wired; superseded in vocabulary by AfferentTrackSpec` by #1179. Callers and the `maxim.runtime`
   re-exports stay.
2. **TR2. The substrate turn budget may delay only action, never nociception** (L2, #1177): a denied
   tick still transduces (the encode, `note_active_clusters` and `evaluate_failures`) and skips only the
   proposal. GL3.B0's red gate (e) encodes it and flips with #1177's fix.

### Rationale

TR1 is dormancy over deletion: the code is wired by re-export, and its vocabulary is close to what a
track needs. TR2: a slow signal (the narrator's turn) must not gate the fastest one; delaying a
drift-driven breach also stamps it late and misaligns NAc's temporal window (§3.4).

## 2026-10-09 — Grounding GL1 design-review decisions (G9–G20)

### Decision

The GL1 four-lens design review of `docs/plans/grounding.md` and `docs/plans/autonomic_layer.md`
(reports: `docs/plans/reviews/grounding_gl1/{confounding,bio-faithful,wiring,environment}.md`) returned
nine DO-NOT-BUILDs. The owner took G9–G16 on 2026-10-09, and the plans fold every DO-NOT-BUILD
(`grounding.md` §GL1 lists each with its resolving sentence). The GL1 code review (three lenses, no
blockers) followed the same day, and the owner took G17–G20 with it. G1–G8 stand, except where an
"amended 2026-10-09" clause in the 2026-10-07 entry below says otherwise.

1. **G9. GL2a ships the tool-path record only.** The out-of-band producer (the per-entity snapshot,
   `Embodiment.drain_outcomes()`, its queue and bound, and the lock over `evaluate_failures`' latch) lands
   after the decomposition fence, together with the narrated scope.
2. **G10. The queue bound,** once the out-of-band producer exists: measured from a scripted session's
   peak; overflow drops the oldest record, and every drop is counted and logged.
3. **G11. Valence is unweighted:** `valence = relief − harm − nociception`, an innate prior. Health counts
   once: a `drive:health` loss enters `nociception` as this event's injury and is excluded from `harm`.
   That is a definition of the inputs, not a weighting.
4. **G12. Urgency v1 is pressure only** (max pressure after the event); the slope waits for GL3's timing.
5. **G13. GL5 is an acquired-equivalence design** (Honey & Hall 1989): authored items whose sensed
   readings and consequences DISAGREE, experience of each item required, and the model gated against a
   no-learning sensed-similarity baseline. The jet triad becomes a control for generalisation from sensed
   features, not the test. T9 keeps its claim under this design.
6. **G14. GL2a's exempt set is widened inside `runtime/executor.py`** to `Executor._run_started` (the raw
   before-snapshot) and `Executor._stamp_invocation`. The tool-path record is scoped to the invoked
   affordance's own declared drives, read through `embodiment/sem.py::_resolve_sensor_slot` /
   `_read_sensor_value` (the #1125 resolver, merged in #1164), and reported net of the declared drift over
   the window (a pure helper factored from `Embodiment.tick_vital_drift`'s arithmetic; the gate has a
   `_StepClock` case that advances 20 s between the loop tick and the tool call). The existing trio
   (`drive_pressure_before`, `drive_relief`, `pain`) and `encoding_tag` / `storage_strength` stay
   byte-identical, pinned by a golden taken from the pre-change commit on the scripted cradle sequence and
   the Minecraft arm.
7. **G15. `PhysicalEventId` is session-unique at GL2a.** GL2a mints pids unique within a session (agent,
   session id, seq) and persists no sequencer state. The cross-session resume (the sequencer's own
   high-water mark, wired at both load seams, `runtime/bio_stack.py::build_bio_stack` and
   `simulation/orchestrator.py::_restore_aut_from_session`, and tested through the real load paths) lands
   after the fence and before GL4 S1, the first stage that persists pids where they are joined across
   sessions. *(Its GL2a half is superseded by G17: GL2a mints no pid at all.)*
8. **G16. A harness-scoped provenance kind, `apparatus`.** Harness writes to a drive (the water trial's
   rescue teleport and `/effect` heal, R3's respawn, Exp 56's teacher feed, Exp 52's mother feed) are
   recorded as `apparatus`: never a forward-model training target, never credit. The double-credit rule
   extends to `NAc.credit_operant_reward`. GL2c's batched re-run reports satiation counts per arm and per
   cause. Provenance kinds are now `experienced` / `narrated` (discounted, G6) / `imagined` / `apparatus`
   (excluded).
9. **G17. GL2a ships no event id (supersedes G15's GL2a half).** GL2a's `InteroceptiveOutcome` carries no
   pid. The `PhysicalEventId` type (agent_id, session_id, seq), the per-agent sequencer, its session-id
   source and the cross-session resume all land together at the post-fence resume stage, before GL4 S1
   (the first joiner). Records written before that stage carry no pid and are never forward-model
   training data. `CauseRef.cause_pid` lands at that stage too, and GL2a's exempt file set drops
   `embodiment/event_id.py`. The "one live sequencer per agent; a rebuild fails loudly" rule moves to the
   resume stage, which must define release (bio session end and executor shutdown), name the two
   harnesses that rebuild one agent in one process (`scripts/survival_world/r3_run.py`,
   `scripts/survival_world/exp61_run.py`) and add a conftest autouse reset. The session-id source
   (deterministic; who mints it; its scope; `--resume-sim` behaviour; a new required keyword on
   `build_executor` and its callers) is asked at the resume stage's start.
10. **G18. GL4 S0a is the audit roadmap 1.4 Phase 5 requires:** one audit, one verdict.
11. **G19. T1-5's successor (the GL5 claim) lives in the cradle.** The GL1 census found every harm-class
    collision in a cradle `touch` / `warm_self` variant. Minecraft stays a consequence-prediction arm.
12. **G20. The L0 gate is a measurement only.** PASS or FAIL is recorded as the word prior's quality and
    moves nothing; `grounded_word_binding` stays SUBSUMED (G5).

Filed with the review: [#1189](https://github.com/dennys246/Maxim/issues/1189). `ToolOutput`'s repr is
persisted and substring-searched, so the existing executor stamps already leak into memory retrieval.
GL2a's new field and GL4's `ActionContext` are declared `repr=False`, with a guard that `str(ToolOutput)`
is byte-identical, and GL2a's T1-16 discharge covers the substring path.

### Reason

- **The tool-path window was undefined** (wiring D1, confounding DNB-1, environment DNB-1). As drafted it
  either refilled the trio (a memory-strength change under a "record-only" label) or failed its own pin. A
  body-wide window took in narrator writes and wall-clock drift as the action's consequence. G14 makes the
  record action-scoped, netted of drift, and leaves the trio untouched.
- **Relief must depend on need** (bio-faithful DNB-1, alliesthesia). The plan now computes relief and harm
  from the change in `drive_pressure`, and persists the per-drive block so a later schema can be
  recomputed.
- **The resume could not be wired inside the exempt set, and its source loses traces** (wiring D2): G15.
- **The record would have entered recall through the `ToolOutput` repr** (wiring D3): `repr=False`,
  #1189.
- **Sensed properties and consequences moved together in every GL5 arm** (confounding DNB-2): G13. **S0b's
  stop gate could hardly fail** (confounding DNB-3): null consequences are excluded, and collisions and
  convergences are counted separately.
- **The apparatus caused the survival rows' satiation crossings** (environment DNB-2): G16, and G7's
  description is corrected.
- **No deterministic session id exists to mint a G15 pid with** (GL1 code review): G17. Every session id
  today is wall-clock `time.strftime` (`simulation/orchestrator.py`, `simulation/research_orchestrator.py`,
  `simulation/report.py`, `runtime/loop_setup.py`, `runtime/agent_loop.py`); the minting sites have none
  in scope (`build_executor` takes no session parameter); and R3 and Exp 61 rebuild the same `agent_id` in
  one process, which the one-live-sequencer rule would refuse. Choosing the source is a decision of its
  own, so the type waits for the stage that needs it.
- **G18–G20 close the three questions `grounding.md` left open for GL1's start** (the Phase 5 audit, T1-5's
  successor, the L0 gate's role).

### Tradeoffs

- GL2a no longer records out-of-band change. Minecraft's post-return oxygen refill and every narrator
  consequence wait for the post-fence producer, so GL2c and S0b's Minecraft floor depend on it.
- Pids do not join across sessions until the resume stage lands, so GL4 S1 waits for it. Since G17 GL2a
  records carry no pid at all, so none of them is ever forward-model training data.
- The acquired-equivalence arm needs authored items (Risk 9, circular authored physics, stays open). The
  Minecraft arm tests consequence prediction, not transfer, unless a transfer contrast is designed.

## 2026-10-07 — Entity format 1.1: component state lives on its modulator; a trigger with no reading does not fire (#1124)

### Decision

Owner decisions (2026-10-07, at the issue's start and after its review round):
- `<mod>.integrity` is derived on read (`Entity.component_integrities()`), never stored on an entity's `vital_metrics`. When failures are evaluated, a modulator's real sub-sensor beats a dotted `vital_metrics` key, and the collision is reported once.
- The Entity JSON format is **1.1** (`sem.ENTITY_FORMAT_VERSION`). Each modulator saves its sub-sensor `values`, its `integrity` function and its `damage_affinities`, and a reload rebuilds the modulator's back-reference to its entity. The writer saves no dotted `vital_metrics` key; it warns about any it drops.
- **Loading a 1.0 file:**
  - A damaged `<mod>.integrity` is migrated onto that modulator's weighted, non-drive sub-sensors, so integrity and derived health come back as saved.
  - Every other dotted key is dropped.
  - One WARNING per entity says which keys were migrated and which were dropped.
- **A ≤1.3.1 build reading a 1.1 file:** it ignores `values`, finds no stored integrity and fires integrity triggers on a healthy body. This is documented, not worked around: a compatibility copy would put derived keys back in the file.
- **A failure trigger whose field has no reading does not fire**, and a recovery condition with no reading does not clear. Each warns once. `_parse_entity` warns when a trigger names a field nothing on the entity produces. Behaviour tier: invariant (fail-closed: unknown is not a breach).

### Reason

A missing field read as 0.0, so a `<` trigger fired on any key nothing wrote. A reload emptied every modulator, so integrity froze at its saved value. A body saved before its first evaluation therefore reloaded concussed and crippled while unhurt, and a stored integrity or a pre-#874 orphan key shadowed the real sub-sensor.

### Tradeoffs

- A 1.0 file's integrity is migrated, not its true sub-sensor values, and its integrity function falls back to `weighted_mean`. Neither was ever saved. So a `min`/`max` component (the dragon's torso) comes back with its saved integrity but averages later damage. Where the saved integrity cannot be reproduced (a weighted drive sub-sensor), the WARNING says so.
- Affordance specs (`params`, `requires`, `self_effect`), latent affordances and failure-mode runtime state still do not round-trip (#1159).
- One shared sensor resolver is not part of this decision (#1156).

## 2026-10-07 — The grounding line: body first, a latent forward model, receptors and afferent tracks (#1120 audit)

### Decision

These are owner decisions G1–G4, taken after the #1120 five-angle audit, and G5–G8, taken in the review
round the same day. The audit found that the EC is two disconnected worlds:
- a BODY world: the `SensorEncoder` channels at 0.85 with frozen centroids. It is live by default and it
  is the only path that acts without the LLM. No EARNED ledger row depends on the other world (T1-16 is
  Hippocampus recall into the prompt; T1-4 rides PainBus / `ToolPainBridge`);
- a WORD world: EC `text` at 0.44 on a running mean, only with `MAXIM_SUBSTRATE_PATH=1`. Percepts encode
  there on any runtime with that flag; affordance NAMES encode there only from the `--sim` orchestrator.

No edge joins them, and no positive consequence producer exists, so concepts are similar by name and
never by what they do to the body. The 1.4 grounding line answers this in stages GL0–GL6
(`docs/plans/grounding.md`):

1. **Owner decision G1. Placement.**
   - The line fills roadmap 1.4 Phase 5's existing slots (the relief store's producer side; the graded
     predictor, as `latent_forward_model.md`). It does not open a new ladder or a parallel line.
   - A new release threshold **T8** (engineering only, like T7) gates 1.4.0.
   - **T9**, the first grounding claim, is conditional and never co-headlined with E3.
   - **Body world first** (Minecraft and the cradle, substrate-primary). The word world comes later, as
     the innate-prior tier.
   - GL0, GL1, GL3.B0 (census + red gates, tests only), GL4 S0a (audit) and the paper run now, beside
     1.3.2. GL4 S0b needs a fresh capture (a sim run). GL4 S1 waits only for GL2a (exempt set below);
     GL4 S3 and S4 are `src/` and wait for the fence; GL4 S2 is offline (`scripts/`).
   - `src/` waits for the `agent_loop`/orchestrator decomposition fence. The exception is record-only
     GL2a, plus GL4 S1. The exempt file set, exactly: GL2a edits `embodiment/body.py`,
     `embodiment/sem.py`, the new leaf `embodiment/event_id.py`, `runtime/executor.py`
     (`Executor._stamp_invocation` only), `tools/base.py::ToolOutput` and `runtime/bio_integration.py`;
     GL4 S1 edits `embodiment/tool_bridge.py` (the `ActionContext` assembly and the observe call),
     `embodiment/cerebellum.py` (payload `"1.2"`, the new payload key, `import_state` refusing newer
     versions), `runtime/executor.py` (`Executor._stamp_invocation` only), `runtime/bio_integration.py`
     (`EncodingSignals.extra["context"]` at the loop capture) and the new leaf
     `embodiment/action_context.py` (the `ActionContext` type). Anything else waits for the fence.
     *(Amended 2026-10-09 by G14: GL2a's `runtime/executor.py` scope is `Executor._run_started` plus
     `Executor._stamp_invocation`. Amended 2026-10-09 by G17: GL2a's set drops `embodiment/event_id.py`,
     which lands at the post-fence resume stage; GL4 S1 waits for that stage, so its exemption is moot.)*
2. **Owner decision G2. The 2026-09-18 decision 3 is reversed.**
   - "JEPA re-pointed, not revived" (recorded here 2026-09-19) no longer holds. The predictor enters as
     `docs/plans/latent_forward_model.md`, the name Phase 5 already reserved, so that pointer becomes true.
   - It inherits the four rules of `docs/plans/deferred/jepa_cross_modal_alignment.md`: no pretrained
     cross-modal weights; the contamination guard is a CI test; opt-in; existing encoders untouched.
   - It is **not called JEPA** until its target is a learned embedding of a rich percept. While its
     target is the fixed autonomic code, it is supervised regression in a JEPA shape.
   - The projection plan is subsumed, not revived.
3. **Owner decision G3. Names.**
   - A percept source is a `Receptor` in code; prose may say "engine". The pathway it emits onto is an
     `AfferentTrack`. The handoff record is an `AfferentEvent`, carrying a deterministic `PhysicalEventId`
     of (agent, seq): no uuid, no wall time. *(Amended 2026-10-09 by G15 and G17: the id is (agent,
     session id, seq), and the type lands at the post-fence resume stage, not GL2a.)*
   - **An engine is not a track.** One receptor emits onto one or more tracks, and one physical event
     fans out under one shared id. A burn, for example, goes to a fast nociceptive track and a slow
     affective track.
   - Tracks are **logical channels scheduled on the loop/tick clock**: deterministic, lockstep-testable,
     never OS threads. Real concurrency exists only at hardware edges, which post into an inbox the loop
     drains.
   - Stage IDs are GL0–GL6 (`GL` was unused). No existing bio class is renamed.
4. **Owner decision G4. The second-body gate is split.**
   - Minecraft satisfies the PERCEPTION abstraction. Five live sources (drives, the Minecraft world,
     Reachy DoA, narrator text, DN vision) already differ in receptor class, embedding space and clock.
   - So three plans re-key to a capability trigger, the relay's registry+provenance stage (GL3.B1):
     `deferred/cross_modal_perception_fabric.md`, `deferred/perception_pipeline_placement.md` and
     `deferred/modality_resolution_and_alignment.md`.
   - The robot hardware factory (`deferred/second_body_staging.md` Stage B, the orient line, the
     microduck) keeps its physical-robot trigger, because Minecraft is not a `maxim.robots` controller.
   - The re-keyed triggers, worded once: the fabric revives when GL3's registry+provenance stage ships
     AND a 1.4 rung needs cross-modal binding; placement revives when that stage ships AND a stage is
     placed across a wire; modality resolution revives when that stage ships.
5. **Owner decision G5. Dispositions.** Taken now:
   - `deferred/jepa_cross_modal_alignment.md` is **SUBSUMED** by `latent_forward_model.md` (its four
     rules carried over);
   - `grounded_language_acquisition.md` is **SUBSUMED** for grounding by `grounding.md` (its own scope
     note kept);
   - `deferred/grounded_word_binding.md`'s L0 gate is kept as GL1's innate-prior measurement, and its old
     "PASS → candidate 1.5 headline" consequence is **RETIRED**;
   - `deferred/nociception_layer.md` is **REVIVED** into `autonomic_layer.md`.
6. **Owner decision G6. Narrated provenance, discounted.**
   - Consequences written by the narrator's tools (`simulation/tools.py::SetEntitySensorTool`,
     `DamageComponentTool`, `OrchestratorActorTool`, and the reflex dispatch that goes through them) are
     stamped `narrated`, never `experienced`.
   - They are usable for forward-model training and for credit at a **declared discount**. Its value is
     an owner decision at GL4's start; the strict default for that decision is a small discount, and
     GL5 reports its results with AND without narrated data.
   - Reason (owner): excluding them would mute the world the LLM's language priors simulate.
   - Provenance kinds are `experienced` / `narrated` / `imagined`; `declared` and `reported` stay open at
     GL3.B1, the registry+provenance stage. No type defaults provenance to `experienced`. *(Amended
     2026-10-09 by G16: a fourth kind, `apparatus`, for harness writes; recorded, never trained on,
     never credited.)*
   - The contamination guard checks that a narrated record can never be relabelled `experienced` and
     that the discount is applied.
7. **Owner decision G7. Satiation fires the survival rows whatever the routing.**
   - On `minecraft_player` the homeostatic `oxygen` and `health` breach latches clear on every surfacing
     or regeneration (`embodiment/body.py::Embodiment.evaluate_failures`, `elif cleared:
     breach_latch.pop`) after a latched breach, which is Exp 60's own `escape_water` contingency; its
     `food` is entropic with `satisfaction_threshold: 16`, and the `d1` of `minecraft_bench` (T1-11) and
     of `minecraft_bench57` (T1-12, the same spec) is entropic with 0.3.
   - So GL2c fires T1-11, T1-12, T1-13, T1-14 and T1-15 under any routing (T1-12 added by the owner
     2026-10-08; its `Re-run on:` matches T1-11's). It ships off by default and lands only with a
     batched live re-run of Exp 60/61/62 (plus the T1-11 and T1-12 arguments or re-runs).
   - The staged-donor refusals are restated, not deleted:
     `scripts/survival_world/exp61_run.py::donor_sanity_staged` (non-empty `reward_bias`,
     `cluster_reward_bias`, `links`, `event_outcome_welford`) and
     `scripts/survival_world/r3_run.py::_R3._boundary` (`reward_bias`, `links`).
   - Routing (relief store, distributor, or both) stays an open GL2c decision.
   - *Amended 2026-10-09 (G16; GL1 environment review, DNB-2):* the decision stands, but the description
     above of where the crossing happens is wrong. On the earned rows the crossings land where the
     apparatus acts. Exp 60/61 training is propose-only, and every episode ends in
     `scripts/survival_world/water_trial.py::WaterTrial.rescue` (an RCON teleport to shore, a settle until
     oxygen ≥ `RECOVER_OXYGEN_MIN`, then `heal()`), so the `oxygen` latch clears during the rescue, not at
     `escape_water`. Exp 60's probes are capped before the breach and never latch. R3's respawns reset
     health and oxygen. Exp 56's teacher and Exp 52's mother write the drive directly. Those writes are
     `apparatus` (G16), and the rows still fire whatever the routing. `food` is not reachable natively in
     the earned campaigns.
8. **Owner decision G8. The registry enters with its consumer.**
   - GL3's `Receptor` registry lands together with provenance on the write path, in one stage (GL3.B1),
     whose consumers are GL5's experiment and the forward model's contamination guard. GL3's census and
     red gates (GL3.B0) stay first; they are tests only and run now, inside the fence.
   - GL3's stage IDs are always prefixed (`GL3.B0`–`GL3.B8`; a bare `B8` is the delta-attribution
     invariant), and `thalamic_relay.md` §6 is the canonical map. The first track slice (GL3.B3) is the
     thermal dual-track fan-out, with no preemption, built on GL2b's `NociceptorSpec`; it carries the
     seq-authority handover as its stage gate.
   - Nociceptive-fast preemption (GL3.B4) becomes a declared 1.4 rung arm, or waits for one; the owner
     names the rung later.
   - The timing defects L1, L2, L5 and the dead preemption scaffolding L7 are filed as defect issues
     (#1176 L1, #1177 L2, #1178 L5, #1179 L7), each fixable without the registry.

**The event-identity contract** (one statement; `grounding.md` carries it, `autonomic_layer.md` defines
the type):
- One type, `PhysicalEventId(agent_id: str, seq: int)`: frozen, SHAPE-FROZEN at 1.0 (CC3 path b);
  `__post_init__` rejects an empty `agent_id` and a negative `seq`; `__str__` is `"{agent_id}:{seq}"`. It
  lives in the leaf module `maxim/embodiment/event_id.py`, built at GL2a; GL3 imports it. *(Amended
  2026-10-09 by G15: the id is (agent, session id, seq), so the type carries a non-empty `session_id`
  between the two and `__str__` is `"{agent_id}:{session_id}:{seq}"`. Like the seq, the session id
  carries no uuid and no wall time, and `__post_init__` rejects an empty one. Amended again 2026-10-09 by
  G17: the type, its leaf module and the sequencer are built at the post-fence resume stage, not GL2a.)*
- One seq authority per agent: an `EventSequencer` held by the agent's primary `Embodiment`. Ephemeral,
  scene and foundry wrappers mint no records and no ids. `seq` persists per agent and resumes past the
  saved maximum (the `Hippocampus._resume_capture_seq` rule). At GL3.B3 the scheduler's drain point
  takes over, with the GL2a counter as its backing store; the handover is GL3.B3's stage gate.
  *(Amended 2026-10-09 by G15: GL2a's pids are unique within a session (agent, session id, seq), and
  GL2a persists no sequencer state. The persisted resume, with its own high-water mark and both load
  seams (`bio_stack.build_bio_stack`, `orchestrator._restore_aut_from_session`) tested through the real
  load paths, lands after the fence and before GL4 S1. Superseded in part by G17: GL2a builds no
  sequencer and mints no pid; the sequencer, its session-id source and the resume land together at
  that stage.)*
- A consequence names its cause by `CauseRef.cause_pid` (`PhysicalEventId | None`), the same type.
  *(Amended 2026-10-09 by G17: `cause_pid` lands with the type at the post-fence resume stage.)*
- `Embodiment.drain_outcomes()` has named production drainers (the loop capture; in `--sim`, the AUT
  loop's `capture_loop_action` on `sim.aut`), a drop-oldest bound with every drop counted and logged,
  and ephemeral wrappers never queue. *(Amended 2026-10-09 by G9/G10: it lands with the out-of-band
  producer, after the fence; GL2a builds none of it.)*
- The `--sim` orchestrator thread (the `start_simulation_mode` caller running the orchestrator agent's
  loop, where the narrator's tools, registered on `orch_registry`, call `evaluate_failures` while the AUT
  loop runs on `sim.aut`; not `sim.dm`, which only interactive DM campaigns use) is a declared edge: a
  lock from GL2a, an inbox drained once per pass from GL3.B3. The reflex dispatch's instances of the
  same classes run on the loop thread. *(Amended 2026-10-09 by G9: GL2a's sequencer takes its own
  private lock; the lock over `evaluate_failures`' latch and snapshot lands with the out-of-band
  producer. Amended again by G17: the sequencer, with its private lock, lands at the post-fence resume
  stage.)*
- Forward-model pairs join on the `pid`, never on the executor's `uuid4` invocation id; the tool path
  stamps the pid on `ToolOutput` beside it.

The plans:
- `docs/plans/grounding.md`, the umbrella;
- `docs/plans/autonomic_layer.md` (GL2): the signed body-consequence code and the regulatory defects.
  `deferred/nociception_layer.md` is REVIVED into it;
- `docs/plans/thalamic_relay.md` (GL3): receptors and afferent tracks;
- `docs/plans/latent_forward_model.md` (GL4).

The state page is `docs/wiring/body-and-word-worlds.md`. Every other choice the drafts raised stays open,
listed in `grounding.md` as "Owner decision at <stage> start". That includes T1-5's status and #1120's
retired-threshold red gate (both at GL0), #1161's order, and the joint review of GL2c with the relief
store.

### Reason

- **Nothing links a word to a consequence.**
  - Hebbian episode binding is Dormant (D6);
  - `Hippocampus.retrieve_cross_modal` has no `src/` caller;
  - `archive/cross_modal_substrate_binding.md` is cancelled.

  On shipped components, names and consequences disagree: a safe `touch` and a burning one share one
  node, as do a safe and a harmful `warm_self`. Name similarity cannot tell them apart, and the
  compound-name match is what #1120 actually measured under T1-5.
- **Body first is the only order whose results are readable.** No earned row depends on the word path,
  and the word path is fenced (the orchestrator) and LLM-coupled.
- **The predictor needs a target the body already has**, a signed consequence code. That is why the
  autonomic layer is built first. It is also why the projection plan (384 ↔ 768 alignment) is solving a
  different problem.
- **Phase 5's slots keep the rules.** Placing the line there keeps "no second store, no second predictor",
  the relief store's own review rule. It also lets T8 gate the release on engineering truth without
  gating it on a may-fail result.
- **The physical trigger conflated two arguments:** a robot-factory argument (designing
  `hardware/controller.py::RobotController` from one robot) and a perception argument that is already
  satisfied.

### Tradeoffs

- **GL2c's positive producer lapses a written discharge, under any routing (G7).** T1-13 (Exp 60) says
  "if a positive Reaction emitter is ever wired, this reasoning lapses", and the Minecraft breach latches
  clear at Exp 60's own contingency, so T1-11, T1-12, T1-13, T1-14 and T1-15 all fire whichever surface
  the producer writes. No routing avoids it. The producer is off by default and lands only with a
  batched live re-run of Exp 60/61/62 (+ T1-11 and T1-12) in its own rig slot after the 1.3.2 live Exp 60 re-run, never
  stacked on it.
- **Narrated data is used, not excluded (G6).** The cost is a contamination risk the guard must close
  (no relabelling, the discount applied), and every GL5 result is reported with and without it.
- **Two may-fail lines in one release make a null in either unreadable.** Hence T9 is conditional and
  never co-headlined, and no grounding flag is set in an E1–E3 arm unless declared (mechanization backlog
  M10, amended).
- **A relay contract is close to the percept-channel manifest that `archive/percept_testbed_audit.md`
  rejected "as conceived".** `thalamic_relay.md` must answer that in its front-gate. Per G8 the registry
  enters only with provenance and that stage's consumers, wrapping the existing receptors
  byte-identically; the first track slice (GL3.B3) is a flag-off fan-out with no preemption, and
  preemption (GL3.B4) enters only as a declared rung arm.
- **The rules followed by attention become backlog rows.**
  - Rows in `docs/plans/outstanding.md`: M39 (every percept enters the EC through the relay), M40
    (afferent tracks are never threads) and M41 (below).
  - The shared event identity is to be enforced by its type (structural guard: `PhysicalEventId` and
    frozen records with required keyword-only fields); no row.
  - The predictor's contamination guard is to be enforced by its CI test. Until `latent_forward_model.md`
    S3 lands it is backlog row M41; then it is structural.
- **Banners, not moves.** `grounded_language_acquisition.md` and `deferred/jepa_cross_modal_alignment.md`
  are cited by `src/` and the CLI, so they stay at their paths with dated banners.

## 2026-10-01 — config.json 1.2: the file holds exactly the operator's choices

### Decision

Owner decision (the root fix, over a narrow O19 prereg amendment):
- `config.json` format **1.2** changes what a key MEANS, not the schema: a key present is a value the operator set (`maxim config set`, a setup verb, a hand edit). The writer persists exactly those keys; every write path states what it assigns (`mutate_config(assigned=)`, `write_config(explicit=)`, both required).
- `maxim config set` pins even a value equal to the default (`llm.n_ctx 8192`). `maxim config unset` and `set <field> null` return a field to its default and drop it from the file.
- A file stamped below 1.2 is a full dump whose intent is unknowable, so it is read as before (a value equal to the default is not set) until the first write on a 1.2 build, which keeps only its non-default values plus the field being set. A file with NO version was written by hand (the writer has always stamped one) and is read by presence.
- C7a's cloud auto-detect reads the resolved config: a configured local or unknown `llm.profile`, `cloud.enabled false`, or an unreadable `config.json` stops it, and it never sets an env var whose field `config.json` sets (#1030).
- How each format version resolves is pinned in `tests/fixtures/config_resolution_by_version.json`, append-only under the #856 lint: a change of meaning is a new version.

### Reason

The writer dumped every field (`asdict`), defaults included, so no reader could tell a choice from a default and the loader guessed "value != default". An operator's `maxim config set llm.n_ctx 8192` therefore read as `default`. The O19 re-runs require `configured_n_ctx_source == "config"` and could never pass, and the documented off-switch `cloud.enabled false` (also the default) did nothing. Two design passes rejected the narrower fixes: reading key presence on full-dump files would have made every field read as set, and an O19 prereg amendment would have left the loader blind everywhere else.

### Tradeoffs

- An older build reading a 1.2 file still parses it, but reads a pinned default-equal value as `default`. The current 1.1 build refuses to write it (#974), and its `downgrade` writes a full 1.1 dump. PyPI 1.3.1 (format 1.0) rewrites it as a full 1.0 dump on `config set`. Values survive either way; only the "the operator set this" source is lost. A PyPI leader and a dev checkout that share `~/.config/maxim` will demote each other's pins.
- Behaviour that changes on a 1.2 file: a pinned `llm.enabled true` exports `MAXIM_LLM_ENABLED=1`; leader_proxy enforces admission at a pinned `n_ctx`; the env-vs-config convergence and divergence logs fire for pinned values (no longer for dumped defaults); doctor shows pinned values as `config.json`.

## 2026-09-28 — A newer config.json is refused, then transitioned explicitly (#974)

### Decision

Owner decision (the refuse-only option, plus a transition the owner asked for):
- `maxim config set` refuses a config.json from a newer format version.
- `maxim config downgrade` keeps the known settings and moves the unknown ones to a `config.preserved.json` sidecar that is never applied.
- `maxim config restore-preserved` restores them after an upgrade: re-validated, shown as a diff with security-relevant settings flagged, and confirmed at an interactive terminal.

### Reason

After a downgrade, an ordinary `config set` silently deleted every setting the newer build had added. Preserving them automatically would have let a stale security-relevant setting come back without the operator seeing it. Refusing alone would have left no path through a rollback short of hand-editing.

### Tradeoffs

- The owner's injection review, and a security review lens, set the requirements:
  - escaped output, including validation errors;
  - no `--yes`: the CLI never restores unattended;
  - EVERY setting flagged except an explicit list of tuning knobs, so a field added later is flagged by default;
  - preserved sections restored and shown field by field, never wholesale (a wholesale section once silently reset the fields it lacked);
  - each entry's source version and time shown;
  - the same validation as `config set`;
  - one bounded read.
- The terminal requirement makes a restore no EASIER than editing `config.json` directly. It is not a barrier against a same-user process, which could allocate a terminal, call the Python API, or edit the file itself.
- No new privilege boundary is crossed: the sidecar and `config.json` are both files owned by the same user, so a planted sidecar can do nothing a direct edit could not.
- A build without this change, which is every release before it, still drops a newer file's keys on write.


## 2026-09-28 — config.json format 1.1, and the schema is pinned to the version (#856)

### Decision

Owner decision: bump `CONFIG_FORMAT_VERSION` to `"1.1"` once, covering what shipped under `"1.0"` without one: the `console`, `tools`, `sim` and `memory` sections, and the fields added inside `llm` and `console`. Guard it so the next schema change cannot ship without a bump: every field path is pinned per version in `tests/fixtures/config_schema_by_version.json` (append-only; minors only add).

### Reason

The format-version contract was built for this case and never used. An older build tolerates the unknown keys of a FUTURE minor, but refuses them in a same-version file, and that stopped every `maxim` command after a downgrade. Documenting the incompatibility instead would have left the next section to repeat it.

### Tradeoffs

- A `"1.0"` file an earlier build wrote with those sections still stops an older build until it is rewritten. No change can reach files already on disk.
- The write side stays open: an older build that rewrites a newer file drops the keys it does not know (#974, decision owed there).
- The writer now stamps its own version rather than a loaded file's. A config loaded from an older file is this build's schema once parsed.


## 2026-09-28 — A memory store never saves over a file it did not read; `~` is the home directory (#939, #950)

### Decision

Owner decisions, four at the design step:

1. **The clobber is fixed at SAVE, not in the constructors.** A store may write a file it read, a file it created, or a file it was told to replace (`save(overwrite=True)`, `allow_overwrite()`). Any other existing file raises `StoreOverwriteRefused`. Enforced in `memory/store.py::StoreFileOwnership` for Hippocampus and ATL, so every construction path is covered, including future ones. The constructors keep the package contract that `create.*` is always empty.
2. **`create.agent(name)` refuses up front** when the agent's home already holds persisted state. With a guard on only some stores, a fresh agent there would have kept the old memories but replaced NAc/EC/SCN: a mixed agent. The guard for the remaining stores is #971.
3. **`~` is expanded** through one resolver (`utils/paths.py::store_file_path`): in every Hippocampus, ATL and NAc save/load, the `load.*` calls, and the agent-home paths (`persistence_dir`, `load.agent(base_dir=)`, `AgentFactory(base_data_dir=)`). SCN, EC, AngularGyrus and the cross-layer index get it with their guard (#971).
4. **`load()` of a missing file raises `FileNotFoundError`** in Hippocampus and ATL, as in NAc. `missing_ok=True` is the explicit load-if-present form (the hub's session-start ATL restore uses `load_safe`, which checks the file exists first).

### Reason

A user's memories were lost silently: the documented examples did it when run twice. The failure lived in the composition "construct empty, then save", which no single constructor sees, so the guard sits at the one place every path passes through, the write.

### Tradeoffs

- A corrupt Hippocampus/ATL file that a store starts fresh from is copied to `<name>.corrupt-<UTC timestamp>`, and then the store saves in its place (owner decision at review). Preserving it untouched instead would have left the agent half-persisted: its memories session-only while NAc/EC kept saving, the mixed state #939 prevents. The evidence is kept either way; if the copy fails, the original stays and saves over it are refused.
- The write-but-don't-read orchestrator still restores its ATL at session start (#972, pre-existing): its overwrite declaration only matters when that read fails.
- Running a script that calls `create.agent("scout")` twice now fails the second time, with a message naming `load.agent`. The same holds for `create.hippocampus(persistence_path=P)` followed by `save()`. (Superseded in part by #1071, 2026-10-04: `create.hippocampus` / `create.atl` now refuse an existing `P` at construction, not at `save()`.)
- NAc, EC, SCN, AngularGyrus and the cross-layer index are not guarded yet (#971). `create.agent`'s up-front refusal covers the public entry point meanwhile.


## 2026-09-28 — The internet policy is the operator's, frozen; on/off is composed at read time (#832)

### Decision

Owner decisions on #832 items 1, 3, 4 and 5 (item 2 waits for #922/#834). The freeze followed a parallel three-lens review of the type's shape: enforcement, planned work, and freeze mechanics.

1. **Search obeys the policy.** Results pass the policy's allow/block lists (`domain_refusal`, no DNS); the page limit is `max_pages_per_minute`, read per request.
2. **`build_tool_registry(internet_launch_enabled=...)` is required and builds the getter.** No caller can hand the tools a policy, and forgetting is a `TypeError`.
3. **The recorded internet state is the effective value at launch** in both runtimes. The live per-turn read waits for the `agent_loop` slices (#965).
4. **`InternetAccessPolicy` is frozen and operator-only:**
   - `enabled` moved out to a composed, never-persisted `EffectiveInternetPolicy(policy, enabled, source)`;
   - the three fields nothing read are retired;
   - the stale private domain copies are removed;
   - values are validated on construction.
5. **Forward compat is loader-owned** (not `extra`, not SHAPE-FROZEN): unknown keys fail closed, and retired keys warn. So any field added later turns internet off on an older build: a downgrade fails closed.
6. **A corrupt toggle file fails closed too.** Proposed during the review folds, beyond the owner's four answers, and approved by the owner on 2026-09-28 after #969 was up. It applies #822's stance (and item 5's) to the toggle: a corrupt or non-boolean `util/internet_access.json` used to fall back to ON.

### Reason

The operator's lists and limits reached `http_fetch` but not search. The shared cached instance was mutable, and its loader mutated it. Three fields claimed behaviour nothing enforced. `dataclasses.replace` kept a stale block list enforced. And an ignored unknown key meant a typo silently dropped a block list. Freezing without the review would have locked the dead fields and the `enabled` ownership split into the persisted shape.

### Tradeoffs

- A policy file with an unknown key now turns internet off until it is fixed. That is the #822 fail-closed stance, applied to typos, and it makes a downgrade across an added field turn internet off (the #856 class, chosen deliberately here).
- The recorded on/off can go stale mid-session until #965. No consumer decides on it today.
- The review's other findings are separate issues: the summary never reaches the model (#965), the pre-check's classifier and DNS-failure reason (#966), robots.txt failing open (#967), and IDNA 2003 vs 2008 for `ß`-style entries (#968).


## 2026-09-28 — The operational mode is a launch grant, separate from the run mode (#829)

### Decision

Owner decisions, three at the design step and one at review:

1. **Two axes, two flags.** `--mode` stays the run mode (exploration, agentic, sleep, live, train,
   reflection). `--operational-mode passive|active|singularity` is the operator's launch grant for
   capability.
   - It sets the mode dispatch enforces (`Executor.set_operational_override`), what the model is shown
     (`loop_state._effective_mode`: roster, context prompt, Default Network) and the registry's file
     containment. (Superseded by #963: `Executor.effective_operational_mode` + `loop_state.operational_mode`.)
   - It is honoured by the CLI agent loop (`--mode agentic`) and the robot runtime.
   - It needs an explicit `--mode`. It is refused (exit 2) with `--sim`/`--research`/`--benchmark`/
     `--foundry`, whose AUTs run active by design, and with the one-shot actions that run no agent.
   - Every runtime request may only LOWER the capability the process would run with afterwards: an
     operational name is that capability, and a run mode keeps the grant, else implies its own.
   - A request for the current state is a no-op, not a restart.
2. **Singularity is reachable only by the explicit launch flag**, announced on stderr and in the log. The
   tool, the heard phrase and the runtime re-exec all refuse it. The grant persists across run-mode
   re-execs (a sleep/wake cycle; without a grant, waking from a passive-class run mode into an
   active-class one is a raise and is refused). #922's time-boxed, in-session grant will supersede that persistence.
3. **`--mode agentic` is defined (active-class), and an unknown mode name fails closed**: it is enforced
   as passive, never as unrestricted. `raises_capability` judges an unknown current mode as passive too,
   so the predicate and dispatch agree. On shipped paths `agentic` reaches the predicate (the
   `ModeSwitchTool` reads the run mode) and the in-process re-exec fallback. No shipped writer puts it in
   the loop state, so no dispatch changes.
4. **A small, explicit exception to the 1.3.2 `agent_loop` fence** (owner, at review). Three read sites
   now resolve the mode through `_effective_mode`, so a raising grant is not a silent no-op at the
   prompt. (Superseded by #963: `Executor.effective_operational_mode` + `loop_state.operational_mode`, and every
   other mode read in the loop moved to them.)
5. **#963 (2026-10-09), Q1: one precedence.** In the agent loop and at dispatch, the grant-over-run-mode rule
   lives once, in `Executor.effective_operational_mode()`; `_mode_denial` and `loop_state.operational_mode` both
   read it, with one default (`observe`). Two copies remain outside it: `bootstrap.build_tool_registry`'s
   `get_mode` callback (#1193) and the CLI's `_current_operational_mode` / `_registry_operational_mode` /
   `_runtime_mode_switch_allowed` (#922).

### Reason

Operational names reached `--mode`, which rejected them (exit 2). There was no launch path to a chosen
capability, although #924's strict rule depends on one. Review found the grant reaching dispatch but not
the prompt, and silently ignored on sim paths. Both are the silent-no-op shape the rules forbid.

### Tradeoffs

- Without the flag, file containment and dispatch can still disagree: the robot runtime and the CLI sim
  fall-through, #960. That predates #829, and changing either side changes capability.
- It lands ahead of #834's typed `GrantAuthority`. The grant is a bare string for now, and #834 will
  retrofit it.
- The wake handler's `exploration` request is still not runtime-switchable (pre-existing). Without a
  grant, a passive-class run mode (sleep, train, reflection) cannot re-exec into an active-class one
  (live, agentic, active): the lower-only rule applies to run modes too. A robot meant to wake into an
  active run mode must be launched with `--operational-mode active`.


## 2026-09-28 — Downloads stay in the class of their first dial; operator paths let a proxy win (#921)

> Amended 2026-12-07: a loopback destination never goes through a proxy (the 2026-12-07 entry above).

### Decision

Two owner decisions:

1. **`download_to_file` stays in the address class of its first dial.** Each download gets its own
   connection backend (`utils/http.py::_StartClassBackend`). The first connection's own resolution fixes
   the class. If every address is public, every later hop (each redirect is a new connection) must be
   public too. Anything else, meaning a LAN or loopback URL the operator configured such as a local Oasis
   or a model mirror, stays unrestricted.
2. **A configured proxy still carries operator-configured URLs** (downloads, backend base URLs, peer
   probes). The proxy can come from env vars or the macOS/Windows system proxy. The proxy dials, so the
   connect-time check cannot apply to what it carries, and one WARNING per process says so. Every checked
   client gets httpx's OWN per-URL proxy mounts (`_proxy_mounts`) over an address-checked default
   transport, so httpx's `NO_PROXY` semantics decide per hop, and every DIRECT dial is checked. The
   model-chosen fetch (#824) never uses a proxy.

The backend base-URL paths enforce `validate_base_url`'s rules at connect time, and the peer's probes are
included. One classifier, `utils/net.py::is_public_address`, serves both the validation and the connect.

### Reason

#824 made the model-chosen fetch safe and scoped these operator-configured paths out.
- A redirect from a public registry into the LAN or `169.254.169.254` is the SSRF a download can suffer.
- Refusing every private address would break LAN-hosted Oasis and mirror setups.
- Classifying the start with a separate lookup was the first draft. Two reviewers showed a hostile DNS
  owner could answer private to it and public to the connect, taking the whole download off the checked
  path. Classifying on the dial itself removes that lookup.
- Proxies: a custom transport silently drops proxies. Strict checks would have cut model downloads and
  every OpenAI-compatible cloud backend for anyone behind a corporate proxy. A first attempt re-derived
  httpx's proxy rules by hand and misread ports and schemes in `NO_PROXY`, ignored system proxies, and
  left a proxy-bypassing redirect hop unchecked. Reusing httpx's own rules fixed all three.

### Tradeoffs

- **What a proxy carries is not address-checked.** It is logged, not silent. `NO_PROXY` hosts and
  direct hops are checked.
- It relies on httpx's private `httpx._utils.get_environment_proxies`, pinned by a test that fails if
  httpx moves it.
- A URL whose own first dial is private is trusted as the operator's choice.
- CGNAT (100.64.0.0/10) moved from "public" to "non-public" in `validate_base_url` when the classifiers
  were unified. An `https://` backend on Tailscale now needs `allow_local_endpoints`.

**Amended 2026-11-22 (D16 in `docs/plans/release_1_3_5.md`; #1782).** `NO_PROXY` is honoured on the backend call path,
where an embedder makes the call, and the proxy still wins for Maxim's own operator commands. Both are pinned by
tests. A provider entry's `strict_address_check` refuses every env proxy for that backend's calls and probes, the env
CA still honoured, so "what a proxy carries is not address-checked" now has a per-backend opt-out.

## 2026-09-28 — Host coding tools: the working root, and git_commit is opt-in (#949)

### Decision

Two owner decisions, taken when #949's review found that `allowed_dirs[0]` is the scratch
`.maxim_workspace` in every mode's filesystem policy:

1. **The working root** of `run_tests`, `git_diff`, `git_commit` and `execute_file` is the project
   (the process working directory) when it lies inside the mode's `allowed_dirs`, and otherwise
   `allowed_dirs[0]` (a sim tmpdir or the console's override root). It is computed by one function,
   `tools/base.py::tool_workdir`. git is capped at that root with `GIT_CEILING_DIRECTORIES`. `bash`
   keeps its existing `allowed_dirs[0]` default.
2. **`git_commit` is opt-in** via `MAXIM_ALLOW_GIT_COMMIT`, off by default, the same shape as
   `MAXIM_ALLOW_BASH`, `MAXIM_ALLOW_RUN_TESTS` and `MAXIM_ALLOW_GIT_DIFF`.

### Reason

With `allowed_dirs[0]` as the root, `run_tests` collected nothing, a repo-relative `git_diff` path
returned success with an empty diff (a silent no-op), singularity crashed on a workspace that is never
created, and git searched upward from the workspace into the host repository, so `git_commit` could
commit whatever the user had staged. The project is inside `allowed_dirs` by the policy's own design, so
running there is contained. `git_commit` was the one host coding tool with no gate.

### Tradeoffs

- A user who relied on the agent committing must set the flag.
- A project started from a subdirectory of a repository cannot reach the repository root from these
  tools, because of the ceiling: contained, not convenient.
- The environment allowlist drops `SSH_AUTH_SOCK`, so SSH signing is unavailable to these tools.

## 2026-09-27 — The agent may never raise its own mode capability (#924, strict)

### Decision

The model's `mode_switch` tool refuses every switch that gains capability, and allows every switch that
does not. This covers passive → active, which gains acting on the host (#826's dispatch refusal), not only
switches into the code-executing singularity (#821). Lowering stays free. "Gains capability" is one
predicate, `maxim.modes.definitions.raises_capability`, derived from the enforcement itself. It
iterates the same `DISPATCH_CAPABILITIES` table the dispatch gate reads, so the two cannot drift. A
switch raises capability when:
- the target would run a tool the current mode refuses at dispatch;
- or the target gains code execution;
- or the target drops the confirmation requirement.

An unknown target counts as a raise. An unknown current mode (the agentic runtime's `"agentic"`) counts
as unrestricted, as dispatch treats it, but still may not enter a code-executing mode. (Superseded by #829: `agentic` is defined, and an unknown current mode is judged as passive.) The rule is latent
today: no shipped runtime registers `mode_switch`.

This holds until the in-session human approval surface (#922, 1.4) exists. A capability-raising request is
then that surface's decision.

### Reason

After #826, passive mode is enforced by capability at dispatch, so a passive agent that could switch itself
to active could step out of that refusal. Owner decision 2026-09-27: strict, the recommended default under
"weak evidence never gates". It reverses the 2026-09-26 decision to keep #821's narrower rule for 1.3.1,
which is recorded in #924's body, not in this file.

### Tradeoffs

- An agent that genuinely needs active mode now has to ask a human. Until #922 exists, that means a
  restart in active mode by the operator.
- The rule is enforced in the tool, not at dispatch, because the executor gates by tool name. A second
  mode-changing tool would have to call the predicate too. #834's typed authority is what makes that
  structural.
- Other channels use `executes_code` only:
  - the CLI `requested_mode` consumer (#829);
  - the heard-phrase path (#828). It changes `StateManager`'s mode, not the `state.data["mode"]` that
    dispatch reads, so it does not raise dispatch capability today;
  - the wake handler's sleep → exploration request (`agentic_runtime.py`), which the CLI's switchable-mode
    list rejects today.

  #834 unifies them.

## 2026-09-27 — The coding world revives coding_habits_oasis; Exp 55 leaves the Shared-perception deferral

### Decision

`docs/plans/deferred/coding_habits_oasis.md` is revived **by owner request** as a 1.4 parallel line,
`docs/plans/coding_world.md`. Its written trigger ("a rung names the gap") has not fired. The old file
stays as the record. The revival comes with five rules:

1. **Exp 55 re-points** from the Shared-perception deferral to this line. It was bundled with the
   physical trigger (a second body) but never needed one, because it is agent-to-agent transfer on one
   body type.
2. **Oracle harm labels** (for example "a failing test was deleted" or "a CWE pattern was introduced")
   ride the 2026-09-12 harness-injected lane under all four of its rules. The oracle lives under
   `scripts/`. It injects a pain valence into an interoceptive drive that is never on the world roster,
   and each prereg names it as the independent variable. Measured world state (test outcomes, exit codes,
   honeypot touches) stays D1.
3. **No second credit store.** The act-bound aversive write is a PainBus *producer* for the existing
   `NAc.credit_operant_reward` path.
   - Roadmap 1.4 Phase 5's relief-store review only *reserves* the opposite sign on that seam.
   - The producer is designed in its own review after the relief store's T5 decision.
   - It is off by default and never set in an E-rung arm.
4. **Default: no coding-world `src/` before the 1.4.0 cut**, so the line cannot gate 1.4.0 through T4.
5. **Stack Overflow is not grounded text.** It has no sensor side. No Stack Overflow content is committed
   and no LLM is trained on it. Its uses (held-out test phrasings, later advice) are owner decisions
   listed in the plan, with "no use before social referencing's trigger" as the default.

### Reason

The survival-world paired-data audit ruled "redesign the data source". The aversive-conscience hand-off
asks a question Maxim can answer honestly only where a harmful act is measurable. The deferred plan had
already designed that world. Two-lens review found that the act-bound write mostly exists already
(`credit_operant_reward`, Exp 56's teacher path). So the new piece is a producer, not a store.

### Tradeoffs

- This adds a parallel line with its own may-fail experiments. Mechanization backlog M12 allows at most
  one claim-bearing experiment per line at a time.
- Rule 4 delays any coding-world result to after 1.4.0.
- The by-attention rules are mechanization backlog rows M10–M14 in `docs/plans/outstanding.md`.

## 2026-09-27 — The agent preamble is read from the Constitution (bugs ledger D32)

### Decision

The foundational preamble every agent's prompt carries now lives in `CONSTITUTION.md` itself, in a marked
"Runtime Preamble" section, and the runtime reads that block verbatim from the copy shipped as package
data (`maxim/_data/CONSTITUTION.md`, drift-tested against the repo root). Owner decision, 1.3.1.

### Reason

The preamble was a hard-coded paraphrase in `agents/llm_context.py`, gated only on a repo-root
`CONSTITUTION.md` existing: the document and the prompt could drift silently, and every pip install (no
repo root) ran with an empty preamble. Reading the text from the document makes them one thing.

### Tradeoffs

Editing the principles agents are told now means editing the Constitution -- intended. The block is a
condensation, but its hard constraints are §1's bullets VERBATIM and a test requires every one of them
(`test_every_hard_constraint_reaches_the_prompt_verbatim`): the old prompt had dropped "Never operate
actuators at speeds that could cause injury", and 1.3.1 restores it (owner decision, 2026-09-27). The
rest of the block (core values, the agent behavior rules) stays a review duty, not a mechanical check.

## 2026-09-25 — Oasis release format v2: detached signature, entry index, ordering, license

Decision (design: [docs/plans/oasis_entry_index_v2.md](docs/plans/oasis_entry_index_v2.md); public_oasis
Phase 0 item 7, landing before the item-2 format freeze):

- **Signing scheme v2 is a DETACHED signature over raw member bytes.** A `signature.json` ZIP member
  signs every other member's uncompressed bytes under the domain tag `maxim-bundle-v2` — no canonical
  JSON in what is signed. The manifest (bundle schema **3**) carries `signer_identity`,
  `release_sequence`, `license` and `entry_index`, so all of them are inside the signature.
- **Only a signed release is schema 3.** An unsigned bundle stays schema 2: it needs nothing schema 3
  added, so 1.3.x peers and Oasis servers keep reading contributions, and they refuse only what they
  cannot verify. The schema number says what a reader must understand.
- **v1 is legacy.** A schema ≤ 2 bundle signed under v1 still verifies — the manifest is verified AS
  STORED, before the envelope migration (which rewrites a field v1 signs). A v1 signature on a schema-3
  manifest is refused as a downgrade; an unknown scheme is refused, never read as v1. The verifier
  takes `accept_v1` as a REQUIRED keyword, and the per-Oasis registry flag decides it for `hive pull`:
  a NEW registration writes `accept_v1: false` (a first-contact client has no v1 history, so it cannot
  be downgraded), an existing entry without the field keeps accepting v1 (item 7 PR B). v1 is removed
  at 2.0.
- **An entry is one situation cluster**, and its digest is sha256 of the RFC 8785 (JCS) serialization of
  its projection. The verifier refuses any situation state the signed index does not cover.
- **Releases are additive, so the sequence ORDERS them; it does not gate them.** A `(signing key,
  sequence)` pair binds to one signed payload (a second payload claiming it is equivocation); dedup
  keys on the signed-payload digest. There is no "refuse below the highest seen" rule. The payload
  covers `created_at`, so re-composing the same sequence is a NEW payload: the producer's counter
  advances on every compose, not every publish (item 7 PR C). The counter is keyed by the signing
  key's PUBLIC KEY (the Queen key and a development key never share one), and is committed with the
  release; the Oasis store verifies each release at publish (`oasis publish --queen-key`), ids it by
  its signed-payload digest and refuses equivocation with the same predicate receivers apply.
- **Downgrade: once a key's v2 release is admitted, a v1 bundle from that key is refused** in that
  receiver session (owner, kept on the PR B review). v1 has no sequence, so this also refuses an OLDER
  v1 lineage that arrives later; recovery is a journal hand-edit. A `created_at` narrowing was rejected:
  the key holder the rule guards against signs that timestamp. It needs one key that signed both
  formats — the Queen's own key never signed v1, and a new registry entry refuses v1 outright — so an
  explicit waiver is added only if it ever bites.
- **Every signed release carries a license** (SPDX); published bundles use `CDLA-Permissive-2.0`.
- **A release ships one agent's learning, and a receiver keeps only rows it can read** (owner, on the
  PR A review). NAc reads filter on the reader's agent id. The exporter keeps its own agent's rows
  (`--agent-id` when several), drops the rest with a count, and ships them under a fixed token
  (`_agent`), so local agent ids never ship and two agents' rows can never collapse onto one key. A
  receiver MUST re-key the situation rows to its own agent id (ingest refuses a token-keyed bundle
  without one) and drops the non-situation rows (percept valences, outcome stats, node-keyed bias)
  filed under another agent, which the receiving agent could never read. Making those transfer is a behaviour change,
  deferred on a trigger: [docs/plans/deferred/transfer_non_situation_nac_rows.md](docs/plans/deferred/transfer_non_situation_nac_rows.md).

Why: the index is what lets social_referencing select and admit Queen material per entry without a
server-cut slice. The detached raw-bytes signature ends the v1 canonicalization hazards and lets a
non-Python verifier check a release. The two-lens design review and its re-read are in
[docs/plans/reviews/oasis_entry_index_v2/](docs/plans/reviews/oasis_entry_index_v2/). The per-entry
journal and supersession (reserved in the format) are social_referencing S1's, with its own amendment
to the ingest contract §1.

## 2026-09-19 — Decision point 4 re-opened for PUBLICATION only: a project-hosted Oasis that publishes and never accepts

Decision:

- **The project runs a public Oasis** at `oasis.pymaxim.bio`, on the owner's own hardware behind a
  Cloudflare Tunnel, serving the Queen release tier **read-only**. This re-opens decision point 4
  ([docs/plans/archive/hivemind_p2p_scope.md](docs/plans/archive/hivemind_p2p_scope.md)
  §Decision points: *"no project-hosted Oasis in 1.2 … the project runs none"*), which was an
  operational-burden decision. Publication's burden is static signed blobs, no inbound trust and no
  curation labor.
- **The deferral stands for SUBMISSIONS.** `POST /v1/substrate/contribute` is not opened to the
  public — not into trusted state, and not into the quarantine tier — until the six conditions in
  [docs/plans/public_oasis.md](docs/plans/public_oasis.md) §Phase 2 all hold. `hive contribute`
  remains write-only, unchanged from 1.2 and from 1.4's stated posture.
- **The discovery-only website stance is PRESERVED, not reversed.** `pymaxim.bio` keeps linking to
  Oases rather than routing to them; the Oasis is a peer served from the rig on its own subdomain,
  which [docs/plans/maxim_hivemind.md](docs/plans/maxim_hivemind.md) already anticipates
  (*"Public Oasis — eventual reference instances … that anyone can connect to"*) under a topology
  that stays flat (*"No hierarchy … The Hivemind mesh has no root"*). Adopting the Queen role is a
  per-Oasis role, never a canonical root. The hosted-Console non-goal is untouched.
- **Entry condition:** the Phase 0 prerequisites — a CI lane that installs `cryptography` (1.3.1
  scope), the public format-freeze pass, a human privacy read of the exemplar's key material, and a
  licensing posture for published bundles.

Reason:

- The receiver's trust boundary is an operator-typed allowlist: `hivemind/ingest.py::ingest_bundle`
  refuses any `contributor_id` absent from `trusted_sources`, and `substrate ingest --trust` is
  `required=True`. The frozen threat model designates everything behind that door defense-in-depth
  rather than the boundary, and says the clamps *"bound magnitude, not INTENT."* Accepting strangers
  would delete the only trust decision and substitute nothing: the Queen promotion gauntlet was
  deferred 2026-09-06 with four prerequisites and none has landed.
- Publication, by contrast, adds **no new trust decision at all**. Consumers verify the Queen
  signature, never the host that served the bytes, so a mirror is untrusted by construction — the
  same property that made the Hugging Face plan's Phase 1 cheap.
- It makes the domain real, exercises the pull path against real strangers, and hardens the bundle
  wire boundary in public, without spending 1.4's ladder.

Tradeoffs:

- An uptime promise on hardware that also runs experiments; §Open questions Q2 owes an availability
  posture and a what-the-site-says-when-it-is-down answer.
- The "give back" half of the story stays aspirational and must be described that way — never
  rounded up.
- Publishing freezes the bundle shape in public: future format changes now break strangers, not two
  coordinated repos.
- Re-opening a deferred decision point for one half invites pressure to open the other. The six
  Phase 2 conditions exist so that pressure meets a list rather than a mood.

## 2026-09-19 — 1.4 re-pointed to the survival line; "Shared perception" deferred on a physical trigger

Decision:

- **1.4 continues the survival world** — generalization, multi-step credit and a trajectory
  instrument (`docs/plans/roadmap_1_4.md`, five-lens reviewed 2026-09-18) — instead of the
  "Shared perception" release (perception fabric + microduck + Exp 55 + breeding).
- **"Shared perception" is DEFERRED on a PHYSICAL trigger, not a date:** it revives the day a
  second robot body exists (a real backend registered through `maxim.robots`, or the operator
  records its arrival). Its plan stays intact (`docs/plans/deferred/second_body_staging.md`) and Stage A (the
  baseline measurement of the new body) runs unchanged on revival.
- **The deferred JEPA plan is re-pointed, not revived.** It is a PROJECTION layer (384-dim sensor ↔
  768-dim language); the survival line may need a PREDICTOR (a latent forward model), which is a
  different mechanism. A predictor enters only through its own plan, after the shipped Cerebellum
  forward model and `anticipatory_pre_activate` are audited.

Reason:

- The microduck is backordered for an unknown time; planning a release around hardware that does
  not exist turns a may-fail experiment into an indefinite wait.
- The survival line has momentum, an instrument (R3) and a working rig, and the three gaps it names
  (R1 exact-key substrate, R4 call-window credit, a reactive-only fear) are the next honest questions.

Tradeoffs:

- 1.4 has no new modality; the perception claims move out at least one release.
- A deferral with a physical trigger has no calendar check — the plans audit reads the README
  §Deferred entry, which names the trigger.

## 2026-09-19 — Variant bodies for new classrooms; what they shield and what they do not

Decision:

- A classroom that needs new affordances or sensors uses a **variant body**
  (`extends: bodies/minecraft_player`), never an edit to the shipped body, so the shipped body's
  EARNED rows (Exp 60, Exp 61) keep their apparatus.
- The variant shields ONLY body-change triggers. It does NOT shield a bridge protocol change, a
  `recommend_action` change, a credit-path change, a harness change against R3's §Outcome clause,
  a substrate/EC rule, or the minor-version heartbeat. Each of those fires by its letter and is
  re-run or discharged with a dated annotation on the ledger row.
- A variant renames every tool signature (`{body}_{affordance}`): cluster-keyed fear carries across
  bodies, biases do not, and bundle ingest across bodies refuses at gate 7. A rung on a variant
  re-runs its R3 baseline arms on the variant before it measures against them.

Reason: the 1.4 review (scope + wiring lenses) showed "a variant body" read as a general shield
while most 1.4 changes fire triggers the body never touches.

Tradeoffs: every new classroom pays a small baseline re-run; in exchange no EARNED row changes
apparatus silently.

## 2026-09-19 — A release is named at the transaction from its highest EARNED result

Decision:

- A release's working title is not its name. The name is fixed in the release transaction from
  the highest rung with a recorded EARNED; the CHANGELOG headline claims exactly that rung, names
  the highest rung attempted, and never describes a mechanism that did not enter. A release with
  no earned claim ships under an instrument name (as 1.1.4 "The world seam" did).
- A "recorded outcome" means a prereg frozen on main before the first data timestamp, a
  merge-committed data PR at one hash, a COMPLETE report (or amendments folded and floor-reviewed),
  and a §Outcome that leads with the frozen status verbatim.

Reason: 1.4's working title "Anticipation" names the mechanism its last rung (E3) tests, and E3 may
not run or may record a null before 1.4.0 ships. 1.2.1's headline ("end to end") is the recorded
example of a name outrunning what shipped.

Tradeoffs: a less evocative name when a hard rung misses; the name stays true.

## 2026-09-12 — Harness-injected interoceptive signals: a labelled second lane beside D1

Decision:

- **D1 (game-native pressure only — no synthetic sensor, no bespoke reward) continues to govern
  ENVIRONMENT-DRIVEN claims** — any claim of the form "the environment's / game's own drives moved
  behaviour" (e.g. the R2 survival-loop flip). These use ONLY game-exposed state and game-native
  reward; no injection, ever.
- **A separate, explicitly-labelled lane** permits harness-injected interoceptive signals (e.g. a
  homeostatic PAIN valence for an out-of-bounds state the environment under-models) as the
  **INDEPENDENT VARIABLE** of a **substrate-mechanism** claim: "given signal X, the substrate
  integrates it into its policy." Four rules make the lane safe:
  1. **World-state stays game-truthful** — inject a pain SIGNAL / body valence only; never fabricate
     damage or a state the environment cannot itself produce.
  2. **Harness-only** (never `src/`, never shipped), **deterministic**, and declared in the
     experiment's pre-registration.
  3. **The claim is scoped to the substrate's integration of the injected signal — NEVER "the
     environment taught it."** The injected signal is named as the manipulated variable in the
     prereg. (This is the load-bearing rule.)
  4. **Game-native-premise rungs never use injection** — the R2 flip (rung 1) and any
     environment-driven claim stay strictly game-native.

Reason:

- The bio-inspired substrate's value includes integrating interoceptive pain/valence the way a body
  does, but a test world (Minecraft) under-models many embodiable costs (over-fullness caps at 20
  with no penalty; the game never punishes it). Studying whether the substrate correctly integrates
  such a signal is legitimate — and is a DIFFERENT claim from "the environment afforded the lesson."
  D1 as written would forbid the study; a blanket exception would erode into outcome-engineering
  (the Exp 42b-retraction family: measuring a possibility, presenting it as proof it happened). The
  labelled-lane + claim-boundary keeps both honest without weakening D1.

Tradeoffs:

- The boundary between the two lanes is a CLAIM-discipline line, not a mechanical one — enforced by
  prereg review (rule #3 stated in every injected-signal prereg), not a lint. The risk is a future
  reader relaxing it into "we can inject when convenient"; rule #3 up front is the guard.
- Scope: injection is for mechanism rungs only. The first consumer is the planned R2 homeostasis
  rung (rung 2), NOT the R2 flip (rung 1, game-native). See `docs/experiments/r2_learned_bias_prereg.md`.

## 2026-08-19 — `maxim.run()` uses canonical ingress and owns its resources (D15/D16)

Decision:

- A non-`None` `goal` is seeded into `RuntimeState.pending_cli_input`, the same
  ingress consumed by interactive CLI input, so prefetch, memory capture, and LLM
  submission keep one path.
- `robot` requires `headless=False`; contradictory arguments raise
  `ConfigurationError` instead of silently ignoring hardware intent.
- Robot connection happens before tool-registry/executor construction. The
  selected controller is wired into the agent context and direct-motion path;
  controller-bound tools neither advertise nor accept `robot_id`, so a model
  cannot redirect a command to unrelated process-global hardware.
- `run()` wakes a controller that was asleep and attempts to restore that prior
  state on exit. It disconnects only registrations it atomically created; live
  pre-existing connections remain caller-owned. If safe sleep or disconnect
  cannot be confirmed, cleanup raises `HardwareError` and retains the
  registration for recovery.
- Controller-only runs do not advertise legacy capture, vision, command, or DoA
  tools whose required full-runtime state is absent.
- `run()`'s cleanup boundary begins before its LLM environment overrides and
  runtime-resource acquisition. Worker stop, bio shutdown, robot lifecycle, and
  restoration of those two overrides are independently guarded.
- Only one `run()` may be active per process because model routing uses process
  environment state. A second call fails with `ConfigurationError`.
- `goal` is initial input, not a lifecycle bound: goal completion does not stop
  the service loop. `goal=None` starts idle and the Python facade installs no
  terminal-input reader.

Reason:

- `goal` and `robot` were stable headline arguments with no effective runtime
  behavior, while setup exceptions could leak threads, connections, and process
  environment changes.

Tradeoffs:

- A caller must now say `headless=False` explicitly when requesting hardware.
  This preserves the meaning of both stable arguments instead of letting one
  silently override the other.
- CWD-relative loop-state persistence is still outside complete `home_dir`
  ownership, and equivalent early-cleanup work for `imagine()`/`campaign()` stays
  in the 1.1.x hardening line.

## 2026-08-19 — Simulation process status represents run integrity (D22)

Decision:

- Simulation libraries continue to return structured results and never terminate
  the embedding process.
- Process-level CLI entry points map generic `error` to exit 1 and incomplete or
  runtime-aborted outcomes to exit 4, matching the existing D12 hard-abort code.
- Benchmark, curriculum, Roy, research, and Console consumers apply the same
  centralized run-integrity classification before accepting metrics or artifacts.
- Semantic experiment verdicts (`failed`, `blocked`, `inconclusive`) remain valid
  data and therefore do not imply process failure.

Reason:

- D13/D14 made planning failures unwind cleanly with typed statuses, but the CLI
  still returned 0 and multi-run harnesses only recognized literal `error`. A
  partial campaign could therefore be counted as evidence precisely because its
  teardown worked.

Tradeoffs:

- Exit 4 covers both forced and clean aborts, so callers use `finish_reason` and
  the saved report when they need the precise cause.
- LLM-selected `failed` remains exit 0 because it describes the system under test,
  not a failure of the experimental apparatus.

## 2026-08-19 — 1.1 release closure and provider-neutral agent guidance

Decision:

- 1.1 remains under a mechanism freeze. Its remaining scope is correctness,
  stable-contract repair, verification, release truth, and completion of the
  already-started heartbeat—not Oasis, Hivemind, or another cognitive mechanism.
- `docs/plans/archive/roadmap_1_1_to_1_3.md` is the sole 1.1 scope authority. The July
  checklist is archived as a historical snapshot.
- **Single agent-guidance source, ratified 2026-08-19 in the INVERSE direction of
  this entry's first draft:** `CLAUDE.md` stays the canonical core (CI-linted,
  operator-reviewed, auto-loaded by the primary tooling); `AGENTS.md` was rewritten
  as a pointer-only provider-neutral ADAPTER with no copied checks, routing table, or
  hard rules. Its exact contents are enforced by the documentation lint. Subsystem
  knowledge remains in tracked `docs/agents/` briefs and incident history in
  `docs/lessons/`. The first draft (AGENTS.md canonical, CLAUDE.md demoted to an
  adapter) was reversed in review: it would have made the invariant lint pass
  vacuously, taxed every Claude session with indirection, and obsoleted a
  freshly operator-reviewed artifact — rationale recorded in the roadmap's
  single-source section. Any future canonical-filename migration uses content
  identity (generated copy + CI byte-check), never indirection.
- Oasis and Hivemind move to gated 1.2 work. Encoder provenance/compatibility,
  read-side EC safety, and a sharing threat model must close before implementation.

Reason:

- The 2026-08-19 review confirmed public API no-ops, planning liveness defects,
  non-hermetic required tests, a permanently red architecture audit, and release
  policy drift. Distributing state or adding mechanisms before closing those gaps
  would amplify failure modes the current runtime cannot diagnose reliably.
- Two large root instruction files had already diverged on Python support,
  dependencies, and API count. A single canonical source avoids provider-specific
  truth forks while a measured compatibility adapter avoids breaking Claude-based
  workflows by assumption.

Tradeoffs:

- 1.1 takes longer and carries less novelty, but becomes a defensible release rather
  than a bundle of already-merged features with unresolved contracts.
- The `AGENTS.md` adapter leaves two filenames in the repository, but its frozen,
  pointer-only shape prevents a second substantive instruction corpus from forming.
- The 33 current architecture findings may remain as reviewed debt in 1.1; CI must
  reject additions, and 1.1.x owns the burn-down.

## 2026-03-31 — Claw-Code Upgrade: Cognitive Pain, Coding Tools, Session Persistence

Adopted patterns from the claw-code Python port of Claude Code to improve Maxim's
coding assistant capabilities and architectural robustness:

- **Cognitive pain system** (#15): Tool errors routed through PainDetector → NAc → FearAgent.
  NAc learns which tools fail in which contexts via Rescorla-Wagner. ToolPainBridge,
  ToolHarmPredictor, MonitorRegistry created. [MonitorRegistry superseded — not in current codebase]
- **Coding tools** (#11a-d): EditFileTool (text-anchor edits), CodeSearchTool (regex search),
  RunTestsTool (structured test results), GitDiffTool, GitCommitTool.
- **Structured error vocabulary** (#9): StopReason (10 loop termination reasons),
  ToolErrorKind (7 error classifications) on ToolOutput.
- **Frozen value dataclasses** (#2): ToolOutput, LLMProposal, SkillResult [superseded — not in current codebase], LongHorizonConfig.
- **Session persistence** (#8): AgentSession [superseded — not in current codebase] with save/load, Percept serialization.
- **Context compaction** (#10): Sliding window with first-turn pinning for long-horizon plans.
- **Test-driven replan** (#12): CodingReplanContext with structured test/build failures.
- **Streaming events** (#5): StreamEvent + on_event callback for fine-grained loop events.
- **Permission extensions** (#3): SupervisionPolicy gains forbidden_prefixes, forbidden_categories.
- **Architecture audit** (#1): AST-based import validator, --audit-architecture CLI flag.
- **RuntimeCapabilities** (adaptive): Headless mode without robot, graceful degradation.
- **Bugfixes**: wave_scores crash, worker_pool prune, hippocampus atomic load, LLM timeout
  mutation, bare except:pass, recall_similar lock split, tool execution timeout.

## 2026-03-13: Conscience mixin decomposition and agents/ module extraction

> **Note:** The package was renamed `conscience/` → `embodied_runtime/` (commit ed59cc2, 2026-04-10, during v0.2.x development) to better describe its contents (robot mixin stack, not safety enforcement). All file references below use the new path.

Decision:
- `src/maxim/embodied_runtime/selfy.py` `Maxim` class decomposed into six mixins: `ConnectionMixin` (connection.py), `VisionStreamMixin` (vision_stream.py), `AgenticRuntimeMixin` (agentic_runtime.py), `MovementMixin` (movement.py), `InputHandlerMixin` (input_handlers.py), `MediaLoopMixin` (media_loop.py). Module-level worker functions live in `workers.py`.
- `src/maxim/agents/llm_worker.py` split into focused modules: `llm_types.py` (request/response dataclasses), `llm_context.py` (context building), `prompt_budgeter.py` (token budget management), `llm_fallback.py` (fallback behaviors), `prompt_builder.py` (prompt construction). All are re-exported from `llm_worker.py` for backward compatibility.

Reason:
- `selfy.py` had grown too large; decomposition improves readability and allows independent testing of each concern.
- `llm_worker.py` mixed data types, context logic, and worker thread code; extraction clarifies responsibilities.

Tradeoffs:
- More files to navigate, but each is focused and independently testable.
- Re-exports preserve all existing import paths.

## 2026-03-08: Contemplation loop for local chain-of-thought in ExecAgent

Decision:
- ExecAgent uses a multi-pass contemplation loop (draft → critique → refine) to improve plan quality when native extended thinking is unavailable.
- Contemplation triggers only for complex plans (2+ sub_goals or HIGH/CRITICAL priority) and is mutually exclusive with Anthropic extended thinking.
- Two modes: `standard` (separate critique and refine calls, 3 passes max) and `fast` (combined in one call, 2 passes max).
- Smart preemption: only urgent percepts (CLI, voice, comms, high-urgency escalations) interrupt contemplation. Normal vision percepts queue.
- Quality metrics: outcomes tracked via `GoalCompleted` bus subscription, fed to NAc for causal learning.
- Adaptive thresholds: NAc-learned outcomes auto-tune `confidence_threshold` and `min_sub_goals_to_trigger` within configurable bounds.
- Config stored in `LLMConfig.contemplation` as `tuple[tuple[str, Any], ...]` (frozen dataclass compatible), configured via `llm.json` `contemplation` key.

Reason:
- Local LLMs (1.7B–8B) produce lower-quality plans in a single pass. A structured self-critique loop improves output quality without changing the underlying model.
- Extended thinking is Anthropic-only. This provides equivalent capability for any provider.

Tradeoffs:
- Adds 2–3x latency for complex plans (~15–25s on local 1.7B vs ~10s without).
- Extra LLM calls consume additional energy (tracked via existing energy system).
- Contemplation can only improve plans, never destroy them — any failure returns the original draft unchanged.

## 2026-02-25: Optional cloud LLM backends with routing + cost tracking
Decision:
- Cloud LLM providers (Anthropic/OpenAI) integrate through `LLMRouter` (no parallel gateway).
- Cloud usage is explicit opt-in (`cloud_enabled: true`) and requires a redaction policy.
- Cost tracking persists to `data/util/cost_state.json` (migrated to `~/.maxim/util/cost_state.json` in later releases via `resolve_user_state`); audit logs append to `data/logs/cloud_audit.jsonl`.
- Budget enforcement uses routing policy thresholds with graceful fallback to local models.

Reason:
- Preserve the existing local LLM path while enabling cloud quality when explicitly requested.
- Prevent accidental data egress and unbounded spend.

Tradeoffs:
- Requires additional config for cloud usage (keys, redaction policy, pricing).
- Adds routing logic and state to LLMRouter.

## 2026-01-18: Agentic MaximAgent naming + GPU-gated runtime
Decision:
- The composite agentic implementation is now `MaximAgent` (alias `AgenticMaximAgent` preserved for compatibility).
- Removed `ReachyMiniAgent`; agentic control now relies on tools for Reachy SDK access.
- `--mode agentic` requires GPU availability before starting.
- Vision events are streamed to `data/vision/vision_events_<run_id>.jsonl` and surfaced as `latest_vision_event`.
- `execute_file` tool execution is opt-in via `MAXIM_ALLOW_EXECUTE_FILE=1`.

Reason:
- Align the primary agent name with the agentic implementation.
- Keep agents action-free and centralize SDK control in tools.
- Avoid running the agentic loop without accelerator support.
- Feed vision detections into the agentic perception loop without blocking control.
- Reduce the risk of transcript-triggered arbitrary file execution.

Tradeoffs:
- Existing imports referencing the old class names should update (aliases remain).
- Agentic runs now exit/skip on GPU-less machines.

## 2026-01-07: Add interactive terminal input for keyword actions
Decision:
- `maxim` starts a line-based terminal prompt (`maxim>`) when `--interactive true` (default).
- Prompted input is matched against `phrase_responses.json` (same as voice triggers).
- Single-key shortcut mode is disabled while interactive prompt input is enabled to avoid stdin conflicts.
- Interactive CLI input is recorded under `data/cli/cli_input_<run_id>.jsonl`.
- CLI and vision-overlay inputs bypass phrase cooldowns and `requires_agentic` gating.
- When the OpenCV display is active, the vision overlay includes a text input box with a Send button that routes input through the same phrase responses.

Reason:
- Provide a reliable non-audio control path for keyword actions without adding new dependencies.

Tradeoffs:
- Keypress-only shortcuts require `--interactive false` or Enter in the prompt.
- The overlay input requires a direct OpenCV display backend; process-based display modes cannot capture input.

## 2026-01-02: Queue-based capture + writer pipeline
Reason:
- Avoid blocking perception/motor control on disk I/O.
- Enable “record everything” semantics by applying backpressure (blocking queues) instead of dropping samples.

Tradeoffs:
- More moving parts (threads/process + shutdown signaling).
- When disk/CPU can’t keep up, capture blocks and effective FPS may decrease.

## 2026-01-02: Single-run artifacts (MP4 + WAV + JSONL transcript)
Reason:
- A single `videos/*.mp4` is more efficient and simpler than thousands of PNGs.
- A single `audio/*.wav` preserves a continuous audio stream; JSONL allows streaming transcript append.

Tradeoffs:
- Requires codecs/backends for MP4 writing (environment dependent).
- Large files require log/cleanup discipline.

## 2026-01-04: Store transcripts under `data/transcript/`
Decision:
- JSONL transcripts are written under `data/transcript/` (previously `data/text/`).

Reason:
- Avoid confusion with generic “text” outputs and make transcripts easier to locate.

## 2026-01-02: Whisper transcription runs in a separate process
Reason:
- Whisper inference is heavy and should not stall the control loop.
- Process isolation avoids GIL contention and keeps the rest of the system responsive.

Tradeoffs:
- Whisper dependency/model availability may be missing; transcription must degrade gracefully.
- Requires chunking audio and coordinating handoff via a queue.

## 2026-01-02: Optional audio pipeline via CLI flags
Decision:
- `--audio True/False` controls audio capture/transcription.
- `--audio_len <seconds>` controls chunk size for efficient streaming transcription.

Reason:
- Some runs are vision-only; audio should be skippable.
- Chunking balances latency (short chunks) vs throughput (long chunks).

## 2026-01-02: `--mode sleep` skips `wake_up()`
Decision:
- `--mode sleep` records/transcribes audio without running the camera/ML loop and does not call `ReachyMini.wake_up()`.

Reason:
- Support “leave motors asleep” debugging and audio-only dataset capture.

Tradeoffs:
- The run won’t auto-stop based on frame epochs; it runs until interrupted.

## 2026-01-02: Default mode is `exploration`
Decision:
- Default `--mode` is `exploration`.
- `Maxim(mode=...)` defaults to `exploration`.

Reason:
- Exploration mode actively discovers and learns about the environment.
- Maxim is immediately curious and engaged on startup.
- Aligns with the goal of building understanding through active observation.

Tradeoffs:
- Higher resource usage than passive modes like `sleep` or `reflection`.
- Users who want minimal activity can pass `--mode sleep` or `--mode reflection`.

## 2026-01-02: Per-run logs saved under `data/logs/`
Decision:
- Each CLI run writes logs to `data/logs/reachy_log_<run_id>.log`.

Reason:
- Makes runs debuggable after the fact without copying terminal output.
- Keeps artifacts grouped per session alongside video/audio/transcripts.

Tradeoffs:
- Produces additional files; users may need periodic cleanup.

## 2026-01-02: Inference code lives under `src/maxim/inference/`
Reason:
- Keep "runtime inference/control" separate from "robot orchestration" (`src/maxim/embodied_runtime/`, formerly `conscience/`) and "model definitions" (`src/maxim/models/`).

Tradeoffs:
- Requires stable re-export modules to preserve import paths during refactors.

## 2026-01-02: Vision via pluggable engine (RTMDet-m default, YOLOv8 optional)
Reason:
- Fast, general-purpose perception for “person/object of interest” detection.
- Pose keypoints enable eye/face target refinement when available.
- RTMDet-m + RTMPose-m (ONNX Runtime, Apache 2.0) is the default engine; YOLOv8 is available via `pip install “maxim[yolo]”` (AGPL-3.0).
- Vision engine registry in `src/maxim/models/vision/registry.py` maps names (“rtm”, “yolo”) to engine implementations.

Tradeoffs:
- Heavier runtime dependency; performance depends on hardware.
- Model weights and backends vary by environment.

## 2026-01-02: MotorCortex uses ConvNeXt-Tiny backbone
Decision:
- MotorCortex predicts head movement deltas: `[x, y, z, roll, pitch, yaw, duration]`.

Reason:
- Strong image feature extractor that trains well for regression with minimal custom code.

Tradeoffs:
- Requires TensorFlow/Keras for training/inference in this repo’s implementation.

## 2026-01-02: Add `maxim` CLI entrypoint
Decision:
- `pip install -e .` installs a `maxim` console script (entrypoint: `maxim.cli:main`).
- The importable package is `maxim` (code lives under `src/maxim/`); `src.*` imports are removed.
- `python scripts/main.py` remains supported as a compatibility entrypoint.

Reason:
- Reduce friction for new users (no need to remember the module/file path).
- Avoid confusion from a top-level package named `src`.

## 2026-01-02: JSON-configured key responses
Decision:
- Maxim loads `data/util/key_responses.json` on startup and listens for terminal key presses while running (override via `$MAXIM_KEY_RESPONSES`).

Reason:
- Allow quick, extensible runtime actions (e.g., recenter vision) without impacting the control loop.

## 2026-01-04: Training sample log under `data/training/`
Decision:
- When vision-driven movement is initiated, Maxim appends a JSONL record to `data/training/motor_training_set.jsonl` via a background writer.
- The `u` key writes a marked record (`user_marked=true`) for the most recent sample.

Reason:
- Keep an always-on stream of “trainable moments” for MotorCortex without blocking the control loop.
- Make it easy to curate a subset of samples for training by marking moments during a run.

Tradeoffs:
- Samples reference run artifacts (video/audio/transcript paths + timestamps); extracting frames is a post-processing step.

## 2026-01-04: Phrase-triggered actions from transcripts + event labels
Decision:
- Maxim can trigger actions from transcribed speech using `data/util/phrase_responses.json` (override via `$MAXIM_PHRASE_RESPONSES`).
- The default wake words are `Maxim` and `Reachy`, which call `wake_up()`, start the agentic runtime loop, and enable voice-triggered actions.
- Voice commands `Maxim shutdown`, `Maxim sleep`/`sleep maxim`, and `Maxim observe`/`observe maxim` request clean shutdown / mode switches (the CLI restarts Maxim into the requested mode).
- When a non-wake command phrase matches, wake-word triggers are suppressed for that transcript line to avoid double actions.
- Transcript text is normalized before matching (punctuation/possessives stripped; common alias `maximum` → `maxim`).
- When `maxim` is present in a transcript line, Maxim also attempts to infer the best matching non-wake command from the remaining words before falling back to the wake action (and does not re-fire the wake action once enabled).
- Runtime events (voice/key actions + user outcome labels) are appended to `data/training/action_events.jsonl` via the same background writer used for training samples.
- Keys `0`–`9` are reserved for simple outcome labels (`0` = no errors; `1`–`9` = generic error/odd behavior codes).

Reason:
- Tie transcripts, actions, and “trainable moments” together via time-aligned JSONL logs.
- Support lightweight human-in-the-loop labeling during runs without blocking the control loop.

## 2026-01-05: Optional local LLM routing for wake-word transcripts
Decision:
- When the agentic runtime is running, transcript lines that contain the wake word (`maxim` + common variants like `maximum`) may be routed through an optional local LLM to produce a single agentic action (`{"tool_name": ..., "params": ...}`).
- Hard keyword commands for mode switching (`sleep/observe/shutdown` with `maxim`) always override LLM routing.
- LLM configuration is stored in `data/util/llm.json` (override via `$MAXIM_LLM_CONFIG`) and is disabled by default.
- Initial reference backend uses `llama-cpp-python` (local GGUF) with built-in profiles for Mistral 7B and SmolLM 1.7B.
- LLM backends live under `src/maxim/models/language/` to keep them swappable.

Reason:
- Keep voice control deterministic for critical mode switches while enabling richer, optional transcript-driven behaviors when compute is available.

## 2026-01-06: Configure Whisper compute type via env var
Decision:
- `MAXIM_WHISPER_COMPUTE_TYPE` controls the `faster-whisper` compute type for transcription (default: `int8`).

Reason:
- Provide a safe fallback for Linux/WSL segfaults in CTranslate2/Whisper without code edits.

Tradeoffs:
- `float32` is slower and may increase CPU usage; `int8` is faster but less stable on some systems.

## 2026-01-06: Disable OpenCV display in headless/non-main thread runs
Decision:
- `MAXIM_DISABLE_IMSHOW=1` or `MAXIM_HEADLESS=1` skips `cv2.imshow` calls to avoid Qt/GTK thread crashes on WSL/headless setups.
- `MAXIM_IMSHOW_MODE=process` runs `cv2.imshow` in a dedicated process to keep GUI calls on that process's main thread.
- On Linux/WSL, default to the display process; set `MAXIM_IMSHOW_MODE=direct` to force main-thread imshow.

Reason:
- OpenCV GUI backends often crash when invoked from non-main threads or without a display server.

Tradeoffs:
- No on-screen visualization during runs; rely on saved videos/logs instead.
- Display process adds IPC overhead and may drop frames under load.

## 2026-01-05: CLI model selection flags
Decision:
- `--language-model <profile>` overrides the LLM profile for the run (prints available profiles on unknown).
- `--segmentation-model <name>` selects the vision engine (default: `rtm`; options: `rtm`, `yolo`; prints available models on unknown).

Reason:
- Make per-run experimentation easier without editing JSON/env vars.

## 2026-01-04: Agentic decision flow + single point of decision
Decision:
- Action selection happens in exactly one place: `src/maxim/planning/decision_engine.py`.
- Canonical flow (no skipping): Observe state → Agents propose intents → Planners propose candidate plans → Policies constrain plans → Decision engine selects one next action → Runtime executes.
- Planners generate plans but do not select final actions or mutate state.
- Policies are deterministic/auditable guardrails and do not plan or execute.
- “Hidden decisions” are forbidden: if a component chooses between alternatives, prioritizes options, or suppresses actions, that logic belongs in the decision engine.

Reason:
- Keep behavior predictable, testable, and debuggable as the codebase grows.
- Prevent side effects and control-flow decisions from leaking into the wrong layers.

Tradeoffs:
- Requires discipline and occasional refactors to keep boundaries intact.
- Some features may need more explicit state representation and dependency injection to remain testable.

## 2026-01-04: Standardize agentic plan/action schema
Decision:
- Canonical action schema: `{"tool_name": <str>, "params": <dict>}`.
- Canonical plan schema: `list[action]`.
- `DecisionEngine.decide()` returns a dict containing the selected `action` and its `plan` context.
- Agentic orchestration lives under `src/maxim/runtime/` and executes actions via `Executor` + `ToolRegistry`.

Reason:
- Keep planner outputs, policy checks, evaluators, and runtime execution interoperable.
- Reduce “stringly-typed” ambiguity and make plans serializable/debuggable.

## 2026-01-04: Persist agentic runtime state under `data/agents/`
Decision:
- Agentic runtime state snapshots are persisted to `data/agents/<STATE_NAME>/runtime/state_<run_id>.json`.
- `STATE_NAME` defaults to `Agent.agent_name`, but agents may override it via `state_name`.

Reason:
- Support resuming/debugging agent runs with a durable, per-agent state artifact outside the installed package.

## 2026-01-04: Add `--mode agentic` to the CLI
Decision:
- `maxim --mode agentic` runs the agentic runtime loop (`src/maxim/runtime/`) instead of the Reachy orchestration loop.

Reason:
- Provide a first-class entrypoint for agentic development/testing without requiring robot connectivity.

## 2026-01-04: Agentic runtime defaults
Decision:
- `--mode agentic` runs the composite `MaximAgent` (agentic architecture).
- Alternate agent selection is not exposed via the CLI at the moment.

Reason:
- Keep the agentic entrypoint focused on the primary architecture.

Tradeoffs:
- Switching agents requires code changes rather than a CLI flag.

## 2026-01-04: Keep agents in independent files
Decision:
- Each agent implementation should live in its own file under `src/maxim/agents/` (e.g., `maxim_agent.py`, `goal_agent.py`).
- `src/maxim/agents/base.py` should only contain shared interfaces/helpers (`Agent`, `AgentList`, utilities).
- Exception: agents that share nearly all logic via inheritance (or are tightly coupled variants) may be co-located.

Reason:
- Improves discoverability and reduces unrelated coupling as the agent set grows.

## 2026-01-03: Store motion presets under `data/`
Decision:
- Default motion actions load from `data/motion/default_actions.json`.

Reason:
- Keep editable JSON configs separate from code and easy to find.

## 2026-01-05: Preflight Matplotlib font cache before loading vision models
Decision:
- Before loading vision models, Maxim runs a Matplotlib font-cache preflight in a subprocess.
- The preflight uses `MPLCONFIGDIR` under the run's home directory when not already set and forces `MPLBACKEND=Agg`.
- `MAXIM_SKIP_MPL_PREFLIGHT=1` bypasses the preflight when needed.
- Maxim also preloads Matplotlib in-process early (before Reachy/GStreamer/Ultralytics init) to stabilize native font libs.
- `MAXIM_SKIP_MPL_PRELOAD=1` bypasses the early preload when needed.

Reason:
- On Linux/WSL, Matplotlib + FreeType can abort while scanning fonts; preflighting isolates failures and surfaces actionable errors.

Tradeoffs:
- Adds a small startup cost to vision initialization.
- Users may need to clean or repair system fonts if preflight fails.

## 2026-01-06: Allow disabling VAD filter for faster-whisper transcription
Decision:
- `MAXIM_VAD_FILTER=0` disables the faster-whisper VAD filter when running the transcription worker.

Reason:
- VAD uses onnxruntime (Silero ONNX) and can segfault on some Linux builds; the toggle lets users isolate or bypass that path.

Tradeoffs:
- Without VAD, transcription may be slower and include more silence.

## 2026-01-06: Default epochs to unlimited
Decision:
- CLI `--epochs` defaults to `0` (unlimited).
- `Maxim` treats epochs `<= 0` as unlimited; `Maxim.live(epochs=...)` overrides.
- Agentic `max_steps <= 0` runs without a step cap.

Reason:
- Prevent unexpected stops in long-running sessions unless the user explicitly sets a limit.

Tradeoffs:
- Users must pass `--epochs` to cap runtime by default.

## 2026-01-04: Store head poses under `data/motion/default_poses.json`
Decision:
- Default head poses (including the `centered` pose used by the `c` key) load from `data/motion/default_poses.json`.

Reason:
- Allow robot-specific calibration of “centered” without changing code.

## 2026-01-05: Clamp head movement step size
Decision:
- Head movement commands are clamped per call using `data/motion/movement_thresholds.json` to avoid large, sudden jumps.

Reason:
- Improve stability/safety and make movement behavior tunable without changing code.

## 2026-01-03: Store trained models under `data/models/`
Decision:
- Default model artifacts (MotorCortex checkpoints/history, vision engine weights) live under `data/models/`.

Reason:
- Keep model artifacts separate from run outputs under `data/`.

## 2026-01-03: Extract reusable helpers from nested defs
Decision:
- Avoid defining reusable helper functions inside other functions/methods.
- Put cross-cutting helpers under `src/maxim/utils/` (or at module scope) and import them where needed.

Reason:
- Improve reuse and reduce duplicated logic while keeping runtime loops readable.

## 2026-01-04: Keep Python code under the `maxim` namespace
Decision:
- Importable code lives under `src/maxim/` (packaged as `maxim*`).
- Avoid creating new top-level packages under `src/` (e.g., `src/agents/`) unless `pyproject.toml` explicitly includes them.

Reason:
- Ensures `pip install -e .` installs everything needed for imports and avoids collisions with overly-generic package names.

## 2026-01-19: Architecture migration - `live()` as hardware I/O layer

### Current State

The system has two parallel control paths:

1. **`live()` loop** (`src/maxim/embodied_runtime/selfy.py`, decomposed into mixins):
   - Hardware I/O: frame capture, audio capture, video/audio writing (`MediaLoopMixin`, `workers.py`)
   - Connection lifecycle (`ConnectionMixin`)
   - Vision capture and segmentation (`VisionStreamMixin`)
   - Agentic runtime bootstrap (`AgenticRuntimeMixin`)
   - Motor command helpers (`MovementMixin`)
   - CLI/keyboard/voice input routing (`InputHandlerMixin`)
   - Transcription pipeline: spawns Whisper process for speech-to-text
   - Observation functions: `passive_observation()` / `motor_cortex_control()`
   - Display: shows annotated frames via OpenCV

2. **Agentic runtime** (`src/maxim/runtime/`, `src/maxim/agents/`):
   - PerceptionAgent: processes frames/audio into Percepts
   - MemoryAgent: builds StructuredContext from percepts
   - AgenticGoalAgent: proposes goals based on context
   - ExecAgent: executes goals via tool calls
   - AutonomyController: gates tool execution by autonomy level
   - LLMWorker: non-blocking LLM inference

### Intended Migration Path

**Phase 1 (Current):** Keep both paths, document boundaries.
- `live()` remains the hardware interface layer
- `passive_observation()` / `motor_cortex_control()` are fallbacks when agentic runtime is inactive
- Agentic runtime consumes data from `live()` via shared state (`_last_frame`, transcripts)

**Phase 2:** Make agentic runtime the primary decision-maker.
- `live()` becomes a pure capture/recording layer (no observation logic)
- All perception → decision → action flows through the agentic system
- `passive_observation()` becomes a simple "display frame + detections" helper
- Remove `motor_cortex_control()` training logic (training moves to offline pipeline)

**Phase 3:** Merge capture threads into agentic runtime.
- Move frame/audio capture workers into `_start_agentic_runtime()`
- `live()` becomes a thin wrapper that starts the agentic runtime
- Single entry point for all modes (sleep/observe/agentic)

### Key Boundaries (Current)

| Component | Responsibility | Does NOT do |
|-----------|---------------|-------------|
| `live()` | Hardware I/O, recording, display | Decision-making, goal selection |
| `passive_observation()` | Legacy fallback: segment + display + simple tracking | Goal proposal, LLM reasoning |
| PerceptionAgent | Convert raw data → Percepts | Movement commands, tool calls |
| MemoryAgent | Build context, manage memories | Propose goals, execute actions |
| AgenticGoalAgent | Propose goals from context | Execute tools directly |
| ExecAgent | Execute approved actions via tools | Propose goals, bypass autonomy |
| AutonomyController | Gate tool execution | Make decisions, propose goals |

### Migration Checklist

**Phase 2 (Completed 2026-01-19):**
- [x] Display logic extracted from `passive_observation()` into `display_detections()` standalone helper
- [x] `passive_observation()` simplified to display-only (returns target info, no movement)
- [x] `motor_cortex_control()` removed from `live()` observation loop
- [x] `live()` now auto-starts agentic runtime when not in sleep mode
- [x] Target info stored in `_last_detection_target` for agentic system access

**Phase 3 (Completed 2026-01-19):**
- [x] Created `CaptureManager` class (`src/maxim/runtime/capture.py`) for unified frame/audio capture
- [x] PerceptionAgent directly receives frames via CaptureManager callbacks (bypasses JSONL polling)
- [x] MaximAgent accepts `capture_manager` parameter and passes to PerceptionAgent
- [x] `live()` observation loop uses CaptureManager's pre-segmented frames when available
- [x] `display_detections()` updated to handle both tuple and dict detection formats
- [x] Single entry point: `live()` is the unified entry (sleep/observe/agentic modes)
- [x] `sleep()` calls `live(vision=False, motor=False, wake_up=False)`

### Current Data Flow (Phase 3)

```
CaptureManager (agentic runtime)
    ↓ direct frame capture + vision engine segmentation (RTMEngine default)
    ↓ callback notification
PerceptionAgent._on_captured_frame()
    ↓
Percept published to AgentBus
    ↓
MemoryAgent → StructuredContext
    ↓
AgenticGoalAgent → Goals
    ↓
ExecAgent → Tool calls (via AutonomyController)

live() display loop (parallel)
    ↓ polls CaptureManager.get_latest_frame()
    ↓ display_detections() for visualization
```

### Key Changes in Phase 3

1. **CaptureManager** (`src/maxim/runtime/capture.py`):
   - Unified capture for frame and audio data
   - Direct vision engine segmentation in capture thread (RTMEngine by default)
   - Callback-based notification to PerceptionAgent
   - Bypasses JSONL intermediary for lower latency

2. **PerceptionAgent updates**:
   - Accepts optional `capture_manager` in constructor
   - Registers `_on_captured_frame()` callback for direct frame processing
   - `process_captured_frame()` public API for manual frame processing

3. **Detection format normalization**:
   - `_normalize_detection()` helper handles both tuple and dict formats
   - `display_detections()` works with CaptureManager's dict output

### Tradeoffs

- **Keeping `live()` for recording:** Still needed for video/audio file writing; CaptureManager focuses on agentic perception
- **Dual capture paths:** CaptureManager captures for agentic system; live()'s threads still write to disk
- **Fallback observation:** `passive_observation()` still available when CaptureManager unavailable
- **Direct callbacks:** Lower latency but tighter coupling between CaptureManager and PerceptionAgent

## 2026-01-19: Active visual tracking via TrackTargetTool

### Decision

Added `TrackTargetTool` to enable the agentic system to actively move the head to center detected objects of interest.

### Implementation

**New Tool:** `track_target` (`src/maxim/tools/reachy.py`)
- Reads detection targets from CaptureManager (Phase 3) or `_last_detection_target` (fallback)
- Computes if target is outside configurable deadzone from frame center
- Calls `look_at_image()` to move head and center the target
- Parameters:
  - `deadzone_px`: Minimum offset from center to trigger movement (default: 40)
  - `duration_s`: Movement duration in seconds (default: 0.3)
  - `prefer_people`: Prioritize people over other objects (default: true)

**ExecAgent Changes:**
- Added `track_target` to available tools in system prompt
- Updated default behavior: when detections present, propose `track_target` instead of just `focus_interests`
- Added guidelines encouraging tracking behavior for people/objects

**Flow:**
```
CaptureManager → vision detections (RTMEngine default)
    ↓
ExecAgent sees detected_objects/detected_people in StructuredContext
    ↓
Proposes track_target goal (MEDIUM priority)
    ↓
TrackTargetTool reads latest detections
    ↓
If target outside deadzone: look_at_image(u, v, duration)
    ↓
Head centers on target
```

### Reason

- Enables proactive visual engagement without explicit voice commands
- Makes Maxim appear more attentive and aware of surroundings
- Leverages existing detection pipeline for active tracking
- Respects deadzone to avoid jitter from small movements

### Tradeoffs

- **Continuous movement:** May be distracting; deadzone helps mitigate
- **Rate limiting:** 10 Hz cap prevents excessive motor commands
- **LLM-optional:** Default tracking works without LLM; LLM can propose higher-priority goals to override
- **People preference:** May miss interesting non-person objects when people are present

## 2026-01-19: Enhanced Verbosity System for Agentic Information Flow

### Decision

Updated the verbosity system to provide granular control over agentic logging, making it easier to debug and observe the perception-memory-goal-action pipeline.

### Implementation

**New Verbosity Levels** (`src/maxim/utils/structured_logging.py`):
- **Level 0 (QUIET):** Errors and critical warnings only
- **Level 1 (NORMAL):** Key events - goal proposals, tool executions, mode changes
- **Level 2 (VERBOSE):** + Perception events, memory updates, autonomy decisions
- **Level 3 (DEBUG):** + Loop iterations, rate limiting, internal state changes

**Event Categories:**
Events are categorized with minimum verbosity levels:
```python
EVENT_VERBOSITY = {
    # Level 0: Always shown
    "error": 0, "critical": 0, "hard_stop": 0,

    # Level 1: Key events
    "goal_proposed": 1, "tool_called": 1, "tool_result": 1,
    "mode_change": 1, "action_executed": 1, "action_rejected": 1,

    # Level 2: Detailed events
    "percept": 2, "detection": 2, "memory_store": 2,
    "autonomy_check": 2, "intent_proposed": 2,

    # Level 3: Debug events
    "loop_iteration": 3, "rate_limited": 3, "idle": 3,
}
```

**CLI Arguments:**
- `--agentic-verbosity {0,1,2,3}`: Set agentic logging verbosity (default: 1)
- `--no-agentic-console`: Disable agentic event output to console (enabled by default)

**Environment Variables:**
- `MAXIM_AGENTIC_VERBOSITY`: Default verbosity level (0-3)
- `MAXIM_AGENTIC_CONSOLE`: Enable console output ("1", "true", "yes")

**New API Functions:**
```python
# Configure globally
configure_agentic_verbosity(verbosity=2, console_output=True)

# Log directly to abstraction stream
log_agentic("track_target", "detection", {"target_u": 500, "is_person": True})

# Get buffer for inspection
buf = get_abstraction_buffer()
print(buf.get_recent_human(10))  # Human-readable output
print(buf.get_summary())  # Event/source counts
```

**LogRecord Formats:**
- `to_compact()`: Minimal JSON for LLM context (`{"t":1234.5,"s":"exec_agent","e":"goal_proposed"}`)
- `to_verbose()`: Full field names for debugging
- `to_human()`: Human-readable console format (`12:34:56.789 [exec_agent] goal_proposed | tool=track_target`)

**Agent Loop Integration:**
The `run_agentic_loop()` now logs throughout the pipeline:
- Loop iterations (level 3)
- Intent proposals from agent fallback (level 2)
- Autonomy checks (level 2)
- Tool calls and results (level 1)
- Errors and hard stops (level 0)

### Reason

- **Debugging:** Easier to trace why actions happen or don't happen
- **Observability:** Clear visibility into the perception→goal→action pipeline
- **Flexibility:** Different verbosity for development vs production
- **Non-intrusive:** Default level 1 shows key events without flooding logs

### Tradeoffs

- **Performance:** Level 3 logging adds overhead; use level 1-2 in production
- **Storage:** AbstractionBuffer is limited to 500 entries by default
- **Complexity:** Multiple output formats (compact/verbose/human) to maintain
