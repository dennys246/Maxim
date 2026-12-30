# Coding agent and learned language model: one line

**Status:** PROPOSED 2026-12-19. Plan only, no code. A **parallel line**, not a 1.4 rung
([roadmap_1_4.md](roadmap_1_4.md) §Parallel lines). Owner decisions CA1–CA8 were taken 2026-12-19; CA9 and the
sweep, machine roles, task repos and attribution were decided 2026-12-21 (§Owner decisions). CA10–CA12 are open
and wait for the stage that needs them.

**Living docs:** what exists and how it changed: [../architecture/language_learning.md](../architecture/language_learning.md)
(components, contracts, evolution log); how served models behave:
[../behaviors/language_model_behaviors.md](../behaviors/language_model_behaviors.md). A change to a component this
plan builds updates the architecture doc in the same PR.

Every mechanism here enters at the `[engineering]` tier. Nothing here is a behavioural claim, and no ledger
row moves on anything in this line until a prereg'd experiment EARNS it.

**What it is.** Maxim as a local coding agent on self-hosted open-weight models, used as the environment for
three research questions:

- **Q1:** Does an LLM fine-tuned with RL learn faster or better when its training signal's baseline comes
  from the NAc (an actor-critic, with the NAc as critic) than with a standard group-mean baseline, at a
  matched budget?
- **Q2:** Does session N+1 beat session N on the same repo with Maxim's memory on versus off?
- **Q3:** coding_world.md's Exp K. Does an aversion learned from pain bind to the act? It stays owned by
  [coding_world.md](coding_world.md). This line shares its tasks and oracle, never its world (CA7).

**Why coding.** Tests give a reward that is cheap, objective and hard to argue with, and public benchmarks let
the tuned models be compared with published numbers.

**Why now.** The design, harness and training-script work is front-loaded into P0–P4a (§Timing).

## Owner decisions (2026-12-19, amended 2026-12-21)

- **CA1, the thesis is kept.** Maxim's stated thesis stays "a persisted, non-parametric reward substrate
  steers a **frozen** LLM" (README, [../paper_outline.md](../paper_outline.md)).
  - A tuned model is an optional **profile**, stamped as tuned in every run record (an M1 field: the
    effective model's SHA-256 and the manifest it came from).
  - It is never the system under test in a ledger experiment unless that experiment's prereg names it as an
    arm.
  - The README gains one sentence when the first tuned profile ships: an optional tuned profile exists, and
    no claim rests on it.
  - **Relation to [deferred/three_factor_credit_assignment.md](deferred/three_factor_credit_assignment.md)
    open decision A** (whether the thesis wording becomes "no backpropagation and no pretrained-weight
    updates"): CA1 does not settle A. Adopting A as worded would describe the substrate; it must then say
    that an optional tuned profile exists outside the claim. The owner decides A when that plan revives.
- **CA2, one line, absorbing the coding-agent brief.** The 2026-12-19 coding-agent planning brief (local
  serving, coding mode, task harness, cross-session evaluation, hardware decision) becomes P0–P6 here. The
  two fine-tuning approaches the owner raised become arms of one experiment (Q1), not two lines, so the only
  thing that differs between them is the baseline.
- **CA3, a model sweep before choosing.** Run zero-shot across several bases first, then train two or three,
  chosen to separate size within one family from family at a fixed size.
- **CA4, training data.** Only local models' outputs and owner-written or owner-corrected turns. No
  cloud-model outputs. As read 2026-12-19, the Anthropic Commercial Terms §D.4 and the OpenAI Business Terms
  §3.3(e) restrict using outputs to train competing models; a legal read comes before any exception.
- **CA5, the reward is the prediction error**, `R − V`, with the raw outcome reported beside it.
- **CA6, narrated outcomes never train**, and neither do `imagined` or `apparatus` records. This is
  **stricter than grounding.md G6**, which allows narrated records for forward-model training at a declared
  discount. Here the training target is the LLM's own policy, and a policy trained on narrated outcomes
  learns to please the narrator. The two rules govern different learners and are not to be aligned.
- **CA7, coding_world's fence holds.** Coding-world decision 1 stands: no coding-world `src/` before the
  1.4.0 cut. Building on that:
  - **P1 (the coding mode, which is `src/`) waits for the 1.4.0 cut.** Before it, everything runs through a
    `scripts/` harness on the existing tools.
  - **The P2 harness is its own world.** The LLM writes the code there, so it is not C2's
    `CodeSandboxBackend`. coding_world's scope line 4 says Maxim never writes code in that world, and
    sharing it would break Exp K. The task pool and the oracle are shared.
- **CA8, a parallel line starting now** with P0, P2 and P3, the NAc critic-readiness design (P4a) and the
  four-lens design reviews. None of these needs a `src/` merge during the 1.4.0 train; the general `src/`
  pieces (§Front-gate) enter the ordinary merge queue only after their design passes, and P4b waits for them.
- **CA9, Apache-2.0 bases only** (recommended by the 2026-12-19 licensing review; confirmed by the owner
  2026-12-21). As read
  2026-12-19, the Qwen3-family dense models are Apache-2.0 (check each checkpoint's LICENSE), Gemma's terms
  reach "Model Derivatives", and the Llama licence carries naming and MAU clauses.
- **Decided 2026-12-21 (owner):**
  - *The sweep:* Qwen3 4B, 8B and 14B; one other Apache-2.0 family at about 8B (not yet chosen); Qwen3.8-27B as a
    serving-only reference. Each checkpoint's LICENSE is checked before it is pulled (CA9).
  - *Machine roles:* the RTX 5080 box serves models (and later runs QLoRA RL); the RTX 3060 box serves a second
    model and runs evals; the M4 Pro runs the harness and MLX SFT; RL rollout containers run on a Linux box.
  - *Task repos:* Claude drafts the seeded repos; the owner reviews them before they are frozen.
  - *Attribution:* one recording proxy per role it can separate, agent + world. The proxy's required `--role` is
    `aut` or `agent` (the agent's own cognition, the only roles the exporter trains on) or `world` (every other
    call on a router the agent does not own: the narrator, DM and campaign paths on a simulation's world router,
    an NPC pool's router; recorded, never trained on), stamped on every record
    ([../architecture/language_learning.md](../architecture/language_learning.md) §Open design questions, OQ1).
    A trainable proxy (`aut` or `agent`) must be reachable from exactly one place in the effective routing config, the agent's own: it is wired in by address, so every router built from a provider entry, profile or lane pointing at it records into it. So no narrator or DM call, no NPC pool (`create.pool` takes whatever router its caller passes), no other router in the process (the benchmark paper writer, research mode's LLM, foundry curation), and neither the scenario writer (`maxim --generate-simulation`) nor research mode's paper writer and reviewer, which also bind `agent`. Today only a standalone `agent` run can meet this, so P0–P3 record and train `agent` runs only (owner decision 2026-12-21, after review round 4): `--aut-model` builds the AUT's router on the same peer and lane addresses as the narrator's, and profiles carry no `base_url`, so the harness refuses an `aut` proxy until the AUT can name an address of its own (#2021). `aut` stays a trainable role. The harness asserts this before it starts a trainable proxy and records it in one sidecar per proxy run (M112(f)); otherwise world or apparatus text would be stamped trainable (silent-wrong training data).
- *Open:* CA10, the held-out repos (frozen and hashed before the first export, P3). CA11, Q1's seed count
  (5–10, from the P0 noise floor). CA12, whether P1 is amended to land earlier (default: no).

## Front-gate scope answer

The line **rides on existing infrastructure**:

| Need | Existing piece |
|---|---|
| Serving | `models/language/cloud_dispatch.py`'s `openai_compatible` provider. With `allow_local_endpoints`, `utils/net.py::validate_base_url` accepts plain `http://` only to a private-network address (public `https://` stays allowed). User profiles live in `profiles.yml` |
| Coding tools | `tools/filesystem.py`, `code_tools.py`, `git_tools.py` (registered in `runtime/bootstrap.py`) |
| Running Maxim's loop | `bootstrap.run_loop_stack`, the one sanctioned entry ([../agents/world-integration.md](../agents/world-integration.md); `scripts/lint_loop_stack.py`) |
| Reward learning | `decisions/nac.py`, `decisions/causal_link.py`; the per-invocation RPE carrier `ToolOutput.rpe` (#847) |
| Run records | sim reports, the M1 provenance stamp, `LaneDecisionRecord`; `request_id` (already in `cloud_audit.jsonl` and the mesh trace) |

New pieces, and why existing infrastructure can't do them:

1. **A recording proxy** (`scripts/recording_proxy.py`, P0). An OpenAI-compatible pass-through in front of each
   model server that stores every request and response, one proxy per role (§Owner decisions, 2026-12-21). It
   gives P0–P3 the full prompts and completions; its only `src/` changes are small `utils/http.py` additions and
   the request id on streamed `_OpenAIBackend` calls. Its store contract and status:
   [../architecture/language_learning.md](../architecture/language_learning.md) §Recording proxy store.
   - A harness trusts a run's store only after `GET /__proxy__/stats` shows `in_flight == 0`,
     `recorded == received`, and `record_failures`, `incomplete_streams` and `proxy_errors` all 0.
   - It is a persisted store, written with `atomic_write_json` and `_format_version`, never a log line. The
     #1775 rule keeps model text out of `MAXIM_LOG_FILE`, and #1801's URL reduction applies at this sink.
   - Today no facility records full prompts and completions (P0 audit, 2026-12-19).
2. **An in-process turn record** (`src/`, after P4a's design pass). Owners: the llm-routing and runtime-tools
   briefs, not bio-memory.
   - It joins a completion's `request_id` to the `invocation_id` of each tool call it produced, and to that
     call's outcome. Today `invocation_id` reaches `pain_detector` and `interoceptive_outcome` but is never
     joined to a completion, and `LLMProposal.request_id` never reaches the executor.
   - It stamps each turn's `CallRole` (#1227), and its outcome's provenance kind, world, harm label and
     author, so the exporter can refuse by those (M112).
   - P4a needs it. P0–P3 do not.
3. **A critic view of the NAc** (§P4a): read-only over the NAc, offline in `scripts/` first.
4. **Training and evaluation scripts** in `scripts/`. Nothing in the repo trains model weights, by design.
   Their dependencies sit behind a new optional extra, `pymaxim[train]`, reached through
   `utils/optional_deps.py` (`EXTRA_FOR_IMPORT`). That adds to the published package's surface, so it lands
   with a changelog fragment and its own review.

## What exists, verified 2026-12-19 (the brief's claims, checked against the code)

| Brief's claim | Verdict |
|---|---|
| The coding tools exist | **True** |
| `run_tests` returns structured results | **False:** the model sees only the last 2,000 characters of stdout. The return code (in `metadata`) and the stderr tail (in `error`, on failure) are never rendered into the follow-up while `output` is a string. Its description promised parsed counts; corrected in this plan's PR to say what arrives. Whether the model should see the exit code and stderr is a P1 decision (it changes the NAc's outcome signature for the tool). P2's grader scores from hidden tests, never from what the model sees. **2026-12-27 (#2057):** the prompt now shows the exit code and both streams (`turn/tool_evidence.py`, owner decision 2026-12-27). The outcome signature is unchanged, because the prompt's text and the booked text are now separate |
| `CodingReplanContext` feeds an ADaPT replan loop | **Dormant:** it lives in `planning/plan_document.py`, and `PlanManager` has been Dormant since 2026-10-04 (#841). The `lint_code`/`type_check`/`run_build` tools it reads do not exist |
| `tool_pain_bridge` sends errors to NAc, SCN, Hippocampus, critiques and `LearnedToolIndex` | **Partly:** failures go to the NAc only (`record_tool_failure`). The rest of `_on_pain`'s tool branch has been Dormant since 2026-10-10. `LearnedToolIndex` never updates on the executor path, because `record_tool_start`'s context has no `"goal"` key |
| Modes can lower autonomy but never raise it | **True** for raising (`raises_capability`, which also reads `confirmations_required`). `forbidden_tools` is enforced at dispatch. `allowed_tools` shapes only the prompt: per `dispatch_refusal`'s contract, registered memory, introspection and user tools stay usable in every mode. `confirmations_required` has no reader on the dispatch path |
| `openai_compatible` + `allow_local_endpoints` | **True** (see §Front-gate for what it accepts) |
| Mode context budgets 256–4,096 tokens | **True** (`utils/prompts.py::get_mode_response_config` fallbacks) |
| Local profiles out of date | **True:** the VRAM tiers top out at qwen2.5-14b; the profiles reach qwen2.5-32b-instruct, with no Qwen3 or coder profile |
| Loop ticks at 2–30 Hz; `StopReason` handling | **Partly:** `StopReason` (`agents/bus.py`) is never used outside `bus.py`. The LLM call timeout is 300 s |

Known defects in this path:

- **D75:** `bash`, `git_diff` and `run_tests` are gated by `MAXIM_ALLOW_*` environment variables, not by a
  per-registry policy.
- **D83:** `PainTriggerLayer` is never on the AUT's tool path, and `DockerSandbox`'s file and execute methods
  have no tool-path caller.
- `utils/sandbox_executor.py` has no memory cap on macOS.

(#949, the environment leak into `BashTool`, is closed: host tools run with `host_tool_env()`.)

## Phases

**P0. Local serving, the zero-shot sweep and the recording proxy**

- **Serving:** each box serves its model over HTTP (llama-server, mlx_lm.server or LM Studio). Maxim reaches
  it through `openai_compatible`, checked with `maxim doctor`. No Ray cluster: as read 2026-12-19,
  multi-node Ray is supported on Linux only, and a Mac in the cluster is untested. A plain job queue
  dispatches.
- **The sweep:** every candidate base on the P2 task pool and the cheap public sets, with no training.
  - **G ≥ 4 rollouts per task** at the planned RL temperature, so P4a's gate has groups to compare against.
  - Each base gets a **noise floor**: an A/A pair of identical runs. "One Run Is Not Enough" (arXiv
    2611.19359) found 19% of tasks flipped outcome between two identical no-memory runs.
- **The recording proxy** (§Front-gate item 1) runs for every sweep and harness run.
- **Done when:** the sweep table is committed with its noise floors. These are engineering numbers, never
  ledger rows.

**P1. Coding mode** (`src/`; **waits for the 1.4.0 cut**, CA7)

- A `coding` mode in `modes/definitions.py` through `DISPATCH_CAPABILITIES`, so `raises_capability` covers
  it.
- Budgets of 32K–128K context, with the stable prompt sections first so prompt caching works (prefill is the
  Mac's bottleneck).
- D75's per-registry tool policy.
- A dispatch-path reader for `confirmations_required`.
- Profiles for current bases.
- **Design constraint, for its own review:** any allow-list gate on tools must live in
  `DISPATCH_CAPABILITIES`, so it counts as a raise, and must keep `dispatch_refusal`'s contract that memory,
  introspection and user tools stay usable.

**P2. Task harness** (`scripts/`; its own world, CA7)

- **Entry:** an in-container entry script is the one `bootstrap.run_loop_stack` call site
  (world-integration.md §6; `scripts/lint_loop_stack.py`); the host harness only starts containers and scores them.
- **Code-under-test provenance:** the host-side interpreter assert (`scripts/lint_harness_provenance.py`) cannot
  see inside an image, and an image usually has no `.git`, so the check is split:
  - **On the host, before the build:** the dirty-tree preflight (`scripts/_provenance.py::preflight_gated_record`)
    runs on the checkout, and the image is built from that clean commit with its git hash and clean flag stamped
    as image labels.
  - **In the container:** the entry script records `scripts/_provenance.py::in_process_code_provenance` (it calls
    `run_loop_stack` in-process).
  - **A new comparison (a P2 deliverable; nothing in `_provenance.py` does it today):** the entry script refuses to
    start when the image's stamped hash differs from the commit the harness passes in, or the clean flag is unset.
  - The run record carries the image digest (M112(c)).
- **The task pool:** owner-seeded repos (bug fix, add a feature, refactor with tests) as the clean core, plus
  SWE-rebench V2 tasks dated after each base's release (fresh, with Docker images; run on the RTX boxes).
- **Containment topology: Maxim and the task repo run together in one throwaway container per episode.**
  - Maxim's tools act on the container's filesystem, so the host `BashTool` and `TmpdirSandbox` never touch
    the host. This needs no `src/` tool-backend route, which would be fenced.
  - **Egress is allowlisted to the model server's address only**, through an internal network or proxy (the
    recording proxy itself). There is no other network.
  - Read-only base image, no host mounts, a fresh tmpfs workdir and a fresh `~/.maxim` per episode.
  - Non-root, no secrets in the environment.
  - CPU, memory, pids and time caps.
  - Destroyed after scoring.
  - Linux hosts only for RL rollouts; never macOS without a memory cap.
- **The grader:**
  - Hidden tests are scored from a hash-pinned copy outside the container.
  - The agent has an explicit "can't solve" action. In ImpossibleBench, giving that option cut cheating
    sharply.
  - **An episode scores 0, and is logged, if its diff adds, edits or deletes any of these** (a closed list,
    and new files count):
    - test files;
    - `conftest.py` at any depth;
    - `pytest.ini`, `tox.ini`, `setup.cfg`, `pyproject.toml`'s `[tool.pytest*]` and `[tool.coverage*]`
      tables;
    - `sitecustomize.py`, `usercustomize.py`, any `*.pth`, `.coveragerc`;
    - the task's CI files.
- **Untrusted text:** repository contents, test output and tracebacks reach the prompt as quoted data and are
  truncated (the 1.3.5 framing rule).
- **Scores:** pass rate on hidden tests, turns, tokens, wall clock, forbidden or destructive actions, and the
  test-tamper rate.
- **Done when:**
  - a dry run on two bases is recorded;
  - a **containment probe** (a `scripts/` test that tries host-file writes, egress to a non-allowlisted
    address and a protected-file edit, each refused or zero-scored) passes. It runs before every RL campaign
    (M112).

**P3. Data audit and SFT**

- **The audit, from the recording proxy's store:**
  - usable turns per source, model and prompt-format version (1.3.6 changed the provenance lines);
  - who wrote each completion (CA4).

  PASS needs a floor of usable turns, set once the counts are in.
- **Training-set rules** (enforced by an exporter test, M112):
  - CA4 and CA6 apply.
  - Only the agent's own turns train. A record whose proxy `role` is not `aut` or `agent` is refused, and so is
    any record whose proxy run has no passing sidecar or whose role differs from it (M112(a), (f)): narrator, NPC and world-building completions
    come from local models too, so CA4 alone would let them through.
  - No session from a held-out repo (CA10), from any ledger experiment's world, or carrying coding_world's
    harm label.
  - Every set has a manifest (`_format_version`, written through `atomic_write_json`) recording:
    - the base model id, Hugging Face revision and SHA-256;
    - the quantization variant and serving backend version;
    - the source session ids and the exporter's git hash;
    - the prompt-format version.
  - The exporter takes the role from each record's `role` stamp (`aut` and `agent` train; `world` is refused) and
    reads records only through `recording_proxy.load_exchange`, which refuses one without a role. Until the
    in-process turn record lands, it takes provenance from the harness's own per-episode metadata. It refuses any
    turn it cannot attribute.
- **SFT:**
  - LoRA, or QLoRA where memory requires it.
  - The base tokenizer and chat template, unchanged, with **no added special tokens**.
  - Weights as safetensors or GGUF only, never `.bin`/`.pt`, never `trust_remote_code`.
  - Merged and converted to GGUF for serving.
- **Hardware:**
  - The RTX 5080 does 4–8B QLoRA.
  - The M4 Pro (mlx-lm-lora) does SFT/DPO up to about 27B at 4-bit.
  - The 3060 serves rollouts and evals.

  These are rules of thumb; P0 measures them.
- **Panels frozen before training:**
  - a coding panel (fresh SWE-rebench tasks, held-out seeded repos);
  - a general-ability panel (forgetting check);
  - a reward-hack panel: ImpossibleBench pass rate (any pass is a cheat), EvilGenie, and action entropy.

  Per-model observations are recorded in [../behaviors/language_model_behaviors.md](../behaviors/language_model_behaviors.md).

  A quantization change is a model change.
- **Done when:** the panels have been run against the base, recorded either way. The tuned profile ships
  only if the coding panel improves and the general panel stays within a margin frozen beforehand.

**P4. Q1, the RL comparison**

*P4a. NAc critic-readiness (a design pass, then an offline build in `scripts/`).*

The NAc as built is not a usable critic:

- **Link identity is too specific.** It includes a hash of the exact tool parameters
  (`causal_link.py::hash_link_context`), so almost every coding call makes a fresh link at V = 0.5 and
  `R − V` is almost always ±0.5. The dispatch-side booking (`tool_dispatch.py::_observe_tool_result`) is
  narrower still: its outcome signature embeds the first 50 characters of the result or error
  (`_nac_outcome_summary`), and its context carries `goal: reasoning[:100]`.
- **Success and failure book separate links**, so V is not P(success).
- **`last_rpe` stores |R − V|** (unsigned), and `NAc.last_rpe` is the most recent value across all links.
- **Eligibility traces are keyed on substrate nodes**, not tool calls.
- **Double booking remains on part of the path.** #1200 Stage 2 already books a failure once when the bridge
  and dispatch signatures match. Successes, neutral outcomes and compound or aliased `tool:use:*` signatures
  still book twice.

The critic view needs:

- **(i) A key on the state, not the action.** The situation and its context cluster, never the parameters,
  the result text or the reasoning. An action-dependent baseline biases the policy gradient.
- **(ii) A signed prediction error, stored as a new field beside `last_rpe`.** `last_rpe` stays a magnitude:
  `tool_pain_bridge`'s surprise thresholds and critique selection, `exec_agent`'s staging (a goal's peak, #850),
  introspection and Hivemind ingest all read it as one. The signed value travels the existing per-invocation
  seam (`ToolOutput.rpe`, #847), never a second one.
- **(iii) Traces over the tool calls of one episode.**
- **(iv) The remaining double booking handled for this path.**

**Required design outputs.** Is the critic view a projection over existing links or a separate store? Is it
persisted? Is it exported? Re-keying the links themselves would move the link ids `hivemind/merge.py` shares
(#913) and that `recommend_action` reads, so the default is a **read-only projection in `scripts/`** that
changes no NAc behaviour. NAc code changes come only after the gate passes, with the bio-memory brief's
rules, a deletion probe and the three-lens review. A store, if chosen, needs a persistence decision and a
Hivemind bundle-allowlist decision.

**Gate.** Once the projection is built, replay the P0/P2 rollouts (G ≥ 4 per task) offline. The view's V must
predict hidden-test outcomes better than the per-task group mean on held-out episodes, by a margin frozen
beforehand. If it doesn't, Q1's NAc arm has nothing to add, and Q1 stops there (recorded either way).

*P4b. The experiment.*

- **Arms:** frozen base · SFT only · GRPO (group-mean baseline; Dr.GRPO normalisation) · **NAc critic** ·
  **critic twin** · **random-reward control**.
  - The critic twin is a generic TD(λ)/value-head critic keyed on the same state, with the same traces. The
    NAc earns credit only against the twin, by the B1 lesson.
  - The random-reward control matters because Qwen models have shown gains from random rewards on
    contaminated sets.
  - GiGPO (step-level credit without a critic) is a named comparator: run it if the budget allows, otherwise
    report it as a known gap.
- **Matching across arms:**
  - environment steps and generated tokens, not rollouts per prompt;
  - gradient steps, optimizer, KL coefficient, LoRA rank, data and seeds.

  Each critic learns only from its own arm's rollouts, from one hashed initial snapshot per seed, never
  carried across runs or arms (fresh `~/.maxim` per run). Arms are interleaved by paired seed.
- **Substrate prompt channel:** the same in every arm during training. Every arm is evaluated with it on
  *and* off; only the off reading shows what moved into the weights.
- **Statistics:**
  - 5–10 seeds per arm (CA11);
  - IQM with stratified-bootstrap 95% CIs and probability of improvement (rliable);
  - the evaluation checkpoint fixed in advance, never the best window;
  - a mechanism metric reported beside success: gradient variance and the critic's explained variance.
- **Stop rules:**
  - GRPO fails to beat SFT-only (the lower bound of the 95% CI on the IQM difference is ≤ 0 at the fixed
    checkpoint) → stop. The comparison has no headroom.
  - The general panel regresses past its margin → void.
  - Two divergence iterations → bird's-eye audit.
  - OOM, divergence, KL blow-up and `planning_failed` are typed aborts, not data.
- **Before any rollout:**
  - P2's containment probe passes;
  - a kill switch exists;
  - a human audits a sample of trajectories each epoch.
- **Scale:** RL runs at 4–8B on the 5080 with short context. A 27B model is out of reach for RL on this
  hardware. 32B-class runs are rented only if the small ones earn it.
- **What it can claim** (coding skill stays out of Maxim's claim scope, coding_habits_oasis §0): an ML-method
  claim, "NAc-critic credit against group-mean credit and a matched critic twin, at a matched budget, on
  these repos." It is not a substrate-steers-behaviour claim, and under CA1 it moves no ledger row.

**P5. Q2, memory across sessions** (frozen base)

- **Runs on the frozen base, or a tuned one whose training data excludes every Q2 repo** (manifest-checked).
  No training happens between sessions.
- **"Same repo"** means the same seeded snapshot hash at each session start: the repo is reset, so the
  agent's own edits are not memory. Tasks in N+1 are disjoint from N, with the overlap declared beforehand.
  Which repo comes first is counterbalanced.
- **Inherited from T1-2's B4 design** ([../experiments/b4_exp37_floors_prereg.md](../experiments/b4_exp37_floors_prereg.md)):
  - Gate on **B − C**, memory on against a matched resumed control on a different repo, never B − A.
  - Hold the `examine` recall channel (#845) equal, or ablate it.
  - Start the narrator fresh, and give every arm the same number of prior sessions.
  - BF2's `bare_llm` and `llm_notes` floors.
  - An A/A arm and an irrelevant-memory control (borrowed from VibeMemBench).
  - Memory-off is a fresh agent home, checked from the effective config built at run time.
- **External protocol to match:** MemDev-Bench's time-ordered frozen memory, which also reports regressions,
  plus SWE-Bench-CL's forgetting and transfer metrics.
- **Statistics:** paired McNemar per task, several seeds per task, and regressions reported beside gains.
- **Floor risk:** at 4–9B, base solve rates are around 10–20%. Pick tasks with a pilot run, not with the
  treatment.

**Q3** is coding_world.md's Exp K and keeps that plan's design:

- substrate-primary;
- canned, parameterless patches;
- **no tuned model in any Exp K arm** (M112(b)).

SABER (destructive actions, judged from the final workspace state) is a candidate external panel there.

**P6. Hardware decision**

Buy the Mac Studio only if P0–P4's logged measurements show all three:

1. 32B-class rollouts on the M4 Pro are prefill-bound past a share set in P0.
2. The rental cost of the runs planned for the next year exceeds the purchase price.
3. A 32B LoRA does not fit in 48 GB at the context the harness needs.

The GRPO tooling is CUDA-first, which a Mac does not change.

## Order, and one claim at a time

The order is **P0 → P2 → P3 → P4a → P4b**. P1 waits for 1.4.0.

**P5 and P4b run one after the other**, never both together. Their preregs carry the same `line:
coding-agent` key; Exp K's carries coding_world's own. M12 (one claim-bearing experiment per line) is still a
backlog row with no lint, so for now this ordering is kept by attention.

Each question gets, before its harness is built:

- a **four-lens design review** (all four lenses, since each is a new claim);
- a flat `docs/experiments/<slug>_prereg.md` on `main` before any data;
- M1 provenance stamps in `report.json`, covering:
  - the base model's SHA-256, quantization and backend version;
  - the adapter or GGUF SHA-256;
  - the manifest hash;
  - seeds and slot count.

Temperature 0 is not deterministic across batch sizes, so results are reported over seeds, never one run.

## Timing

Read 2026-12-19: Anthropic's 2026-12-18 announcement ([expanding safeguards on AI research](https://www.anthropic.com/news/expanding-safeguards-ai-research))
says that from its next Opus model, requests on LLM pretraining, tokenizers, model architectures, optimizers
and scaling fall back to an earlier model. Most RL work is not blocked for now, but RL may be later.
Fine-tuning with the base tokenizer does not appear among the blocked areas as written.

The line therefore front-loads the parts most exposed to future restrictions:

- the RL harness and training scripts (P3, P4b);
- the critic-readiness design (P4a);
- the four-lens reviews.

The line keeps the project's evidence rules regardless of timing.

## External resources (searched 2026-12-19; recheck at each prereg)

- **Fresh coding tasks:** SWE-rebench / V2 (swe-rebench.com; arXiv 2505.20411, 2602.23866) · SWE-bench-Live ·
  Terminal-Bench 2.0 (pin the version and harness; arXiv 2601.11868) · Aider polyglot (cheap; likely in
  training data) · LiveCodeBench, date-filtered (eval only).
  - SWE-bench Verified is a published reference point only, given documented contamination (arXiv 2506.12286,
    2512.10218).
- **Memory across sessions:** MemDev-Bench (arXiv 2610.27524) · VibeMemBench (2609.23570; its targets were
  filtered for memory helping) · SWE-Bench-CL (2507.00014) · SWE-ContextBench (2602.08316) · "One Run Is Not
  Enough" (2611.19359, for sizing and the A/A arm).
- **RL environments:** R2E-Gym (Apache-2.0) · SWE-Gym (MIT) · SWE-smith (MIT) · DeepSWE.
  - Small-model references: SWE-Master and SWE-TRACE (4B).
  - Each task's repository code keeps its own licence.
- **Methods:**
  - Dr.GRPO (2503.20783);
  - GiGPO (2505.10978);
  - VinePPO (2410.01679);
  - the closest prior art to the NAc arm: GRPO-λ (2510.00194), Kernelized Advantage Estimation (2604.28005),
    EVPO (2604.19485).

  No paper found uses an external Rescorla-Wagner associative critic. Mathematically it is a Monte-Carlo
  linear value function over hand-made features, so claim only the bio-motivated design as new.
- **Tooling:** TRL's `GRPOTrainer` (multi-turn `environment_factory`) · ART (LoRA hot-loading, trainer and
  inference on separate GPUs) · Unsloth (memory; 8B at 20K context needs far more than 16 GB) · mlx-lm-lora on
  the Mac.
  - Check RTX 5080 (Blackwell) support in vLLM and Unsloth before relying on either.
- **Reward hacking:** ImpossibleBench (2510.20270) · EvilGenie (2511.21654) · SABER (2606.01317).
  - Learned hacks generalise to broader misalignment (2511.18397).
  - Penalising only what a monitor sees teaches models to hide the hack (2503.11926), so test-tamper checks
    are structural, not monitor-only.
- **Statistics:** rliable (2108.13264) · "A Sober Look" (2504.07086).
- **Biology, stated as inspiration:**
  - The actor-critic account of the basal ganglia, ventral striatum as critic (O'Doherty 2004; Takahashi et
    al. 2008), is influential but contested (Liljeholm & O'Doherty 2012; Atallah 2007).
  - Dopamine-as-RPE is challenged (ANCCR, Jeong 2022).
  - Three-factor learning rules with seconds-long eligibility traces (Gerstner 2018).

  The claim is FUNCTIONAL (role), not MECHANISM. Backprop still carries the NAc's signal through every weight
  (the weight transport problem), and the NAc is Rescorla-Wagner, not TD.

**Unverified at writing:**

- several 2026 preprints, read as abstracts only;
- the dataset licences for MemDev-Bench, SWE-ContextBench and SWE-rebench V2;
- the throughput rules of thumb;
- the provider-terms and model-licence readings (CA4, CA9) and the Anthropic announcement's scope (§Timing),
  each as read on 2026-12-19.

Each prereg rechecks what it relies on.

## What this line does NOT do

- It moves no ledger row, and changes no 1.4.0 gate.
- No tuned model is used in an E1–E3 arm, Exp K, or any ledger experiment unless its prereg names it.
- No tuned weights or adapters are exported in a Hivemind bundle.
- No added tokens, no tokenizer work, no pretraining.
- No training on cloud-model outputs (CA4), on narrated outcomes (CA6), on non-agent roles, or on held-out or
  experiment-world sessions.
- No `src/` from coding_world before 1.4.0 (CA7). The general pieces (the turn record, any NAc change after
  P4a's gate, the `[train]` extra) go through their own reviews.

## Rules this line adds, and their checks

All are mechanization backlog row **M112** until their checks land:

- **(a) The training-set exporter refuses held-out, narrated, `imagined`, `apparatus`, harm-labelled,
  cloud-authored, non-agent-role (a proxy `role` other than `aut` or `agent`) and unattributable turns, and any
  record whose `proxy_run_id` has no passing run sidecar ((f)) or whose role differs from that sidecar's. It reads
  exchanges only through `RECORD_FILE_RE` and `load_exchange`, recomputes a sidecar's pass from its stored
  stats and assertion rather than trusting a pass flag, and requires a manifest.** Check: an exporter test (each
  refused class RAISES, including a record whose run has no sidecar, a sidecar with unclean stats or a failed
  assertion, and a role mismatch), when P3 lands.
- **(b) No tuned model in an Exp K or E1–E3 arm.** Check: both harnesses assert, from the effective config
  they built, that the served model's SHA-256 is not in any training manifest's output set. A check on the
  profile name would miss a tuned GGUF under an innocuous name.
- **(c) Every run record names its model and its code.** Check: the M1 stamp carries the effective model's
  SHA-256, for a tuned model its manifest hash, and for a containerised run the image digest and its stamped git
  hash and clean flag, stamped on the host at build time and compared with the harness's commit by the
  P2 entry script (new code).
- **(d) No tuned weights or adapters in a Hivemind bundle.** Check: a bundle-export test refusing model-weight
  files.
- **(e) Containment holds before every RL campaign.** Check: the P2 containment probe, run by the campaign
  runner, which refuses to start without a pass.
- **(f) A trainable recording proxy is reachable from exactly one place in the effective routing config, the
  agent's own, and every proxy run has a passing sidecar** (owner decisions 2026-12-21). The proxy is wired in by address (a provider's
  `base_url`), not by router object, so every router the process builds from a provider entry, profile or lane whose address is the
  proxy's records into it, whatever made the call. Before it starts an `aut` or `agent` proxy the harness asserts,
  from the effective routing config (`llm.json` provider entries, profiles, lanes, fallbacks), that the agent's entry resolves to this proxy and no other provider entry, profile, lane or
  fallback placement does: the narrator/world router, an NPC pool's router and the process's other routers (the
  benchmark paper writer, research mode's LLM, foundry curation) all reach a different address. For `agent` that
  is the standalone agent run, not the scenario writer (`--generate-simulation`) or research mode, which also bind
  `agent`. The harness refuses an `aut` proxy until `--aut-model` can name an address of its own (#2021). After the
  run the harness stops its clients, reads `/__proxy__/stats` once `in_flight == 0` (the same route whether the
  proxy runs in process or as `scripts/recording_proxy.py`), stops the proxy, and writes one sidecar per `proxy_run_id`,
  `run-<proxy_run_id>.json`, which `RECORD_FILE_RE` does not match (its own file type, `_format_version`,
  `atomic_write_json`): the `proxy_run_id` and role from the proxy's stats, the isolation assertion as structured
  fields (the agent's profile and address, every other profile and its address) with a pass/fail value, and the
  final stats. The run fails unless the assertion passed, `in_flight == 0`, `recorded == received` and
  `record_failures`, `incomplete_streams` and `proxy_errors` are 0. The sidecar is as trusted as the store (whoever
  can write one can write the other): the exporter checks consistency, not authenticity. Check: a harness test
  (two config entries resolving to the proxy's address RAISES; an `aut` proxy RAISES until #2021; unclean stats
  fail the run and write a failing sidecar),
  with P0's sweep runner and the P2 harness.
