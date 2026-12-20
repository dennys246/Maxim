# Coding agent and learned language model: one line

**Status:** PROPOSED 2026-12-19. Plan only, no code. A **parallel line**, not a 1.4 rung
([roadmap_1_4.md](roadmap_1_4.md) §Parallel lines). Owner decisions CA1–CA9 below were taken 2026-12-19;
the ones marked *open* wait for the stage that needs them. Every mechanism here enters at the
`[engineering]` tier. Nothing here is a behavioural claim, and no ledger row moves on anything in this line
until a prereg'd experiment EARNS it.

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

**Why now.** The heavy design, harness and training-script work is front-loaded into P0–P3 (§Timing).

## Owner decisions (2026-12-19)

- **CA1, the thesis is kept.** Maxim's stated thesis stays "a persisted, non-parametric reward substrate
  steers a **frozen** LLM" (README, [../paper_outline.md](../paper_outline.md),
  [deferred/three_factor_credit_assignment.md](deferred/three_factor_credit_assignment.md)).
  - A tuned model is an optional **profile**, labelled as tuned in every run record.
  - It is never the system under test in a ledger experiment unless that experiment's prereg names it as an
    arm.
  - The README gains one sentence when the first tuned profile ships: an optional tuned profile exists, and
    no claim rests on it.
- **CA2, one line, absorbing the coding-agent brief.** The 2026-12-19 coding-agent planning brief (local
  serving, coding mode, task harness, cross-session evaluation, hardware decision) becomes P0–P6 here. The
  two fine-tuning approaches the owner raised become arms of one experiment (Q1), not two lines, so the only
  thing that differs between them is the baseline.
- **CA3, a model sweep before choosing.** Run zero-shot across several bases first, then train two or three,
  chosen to separate size within one family from family at a fixed size.
- **CA4, training data.** Only local models' outputs and owner-written or owner-corrected turns. No
  cloud-model outputs: the Anthropic Commercial Terms §D.4 and the OpenAI Business Terms §3.3(e) restrict
  using outputs to train competing models, and a legal read comes before any exception.
- **CA5, the reward is the prediction error**, `R − V`, with the raw outcome reported beside it.
- **CA6, narrated outcomes never train.** Neither do `imagined` or `apparatus` records
  ([grounding.md](grounding.md) G6, G16).
- **CA7, coding_world's fence holds.** Coding-world decision 1 stands: no coding-world `src/` before the
  1.4.0 cut. Building on that:
  - **P1 (the coding mode, which is `src/`) waits for the 1.4.0 cut.** Before it, everything runs through a
    `scripts/` harness on the existing tools.
  - **The P2 harness is its own world.** The LLM writes the code there, so it is not C2's
    `CodeSandboxBackend`. coding_world's scope line 4 says Maxim never writes code in that world, and
    sharing it would break Exp K. The task pool and the oracle are shared.
- **CA8, a parallel line starting now** with P0, P2 and P3, plus the NAc critic-readiness design (P4a) and
  the four-lens design reviews. None of these touch the 1.4.0 merge train.
- **CA9 (recommended by the 2026-12-19 licensing review; owner to confirm), Apache-2.0 bases only** (the Qwen3-family dense models are Apache-2.0; check each checkpoint's
  LICENSE). Gemma's terms reach "Model Derivatives", and the Llama licence carries naming and MAU clauses.
- *Open:* CA10 held-out repos (frozen and hashed before the first export, P3); CA11 Q1's seed count (5–10,
  from the P0 noise floor); CA12 whether P1 is amended earlier (default: no).

## Front-gate scope answer

The line **rides on existing infrastructure**:

| Need | Existing piece |
|---|---|
| Serving | `models/language/cloud_dispatch.py`'s `openai_compatible` provider with `base_url` + `allow_local_endpoints` (private-network addresses only); user profiles in `profiles.yml` |
| Coding tools | `tools/filesystem.py`, `code_tools.py`, `git_tools.py` (registered in `runtime/bootstrap.py`) |
| Containment | `DockerSandbox` with `network="none"` |
| Reward learning | `decisions/nac.py`, `decisions/causal_link.py` |
| Run records | sim reports, the M1 provenance stamp, `LaneDecisionRecord` |

The new pieces, and why existing infrastructure can't do them:

1. **A turn log that joins an LLM completion to its tool outcome.** No facility records the full prompt and
   completion. `LLMProposal.request_id` never reaches the executor, and `executor.py`'s `invocation_id` is
   never logged (P0 audit, 2026-12-19). This is `src/`, but it is general logging, not coding-world code.
2. **A critic view of the NAc.** The NAc as built cannot serve as a critic (§P4a).
3. **Training and evaluation scripts** in `scripts/`. Nothing in the repo trains model weights, by design.
   They sit behind an optional extra, reached through `utils/optional_deps.py`.

## What exists, verified 2026-12-19 (the brief's claims, checked against the code)

| Brief's claim | Verdict |
|---|---|
| The coding tools exist | **True** |
| `run_tests` returns structured results | **False:** it returns the tail of stdout (2,000 characters) and stderr (1,000), plus the return code. P2 parses results in the harness |
| `CodingReplanContext` feeds an ADaPT replan loop | **Dormant:** it is in `planning/plan_document.py`, and `PlanManager` has been Dormant since 2026-10-04 (#841). The `lint_code`/`type_check`/`run_build` tools it reads do not exist |
| `tool_pain_bridge` sends errors to NAc, SCN, Hippocampus, critiques and `LearnedToolIndex` | **Partly:** failures go to the NAc only (`record_tool_failure`). The rest of `_on_pain`'s tool branch is Dormant (2026-10-10). `LearnedToolIndex` never updates on the executor path, because the context has no `"goal"` key |
| Modes lower autonomy but never raise it | **True** for raising. `forbidden_tools` is enforced at dispatch. `allowed_tools` shapes only the prompt. Nothing reads `confirmations_required` |
| `openai_compatible` + `allow_local_endpoints` | **True** |
| Mode context budgets 256–4,096 tokens | **True** (`utils/prompts.py::get_mode_response_config` fallbacks) |
| Local profiles out of date | **True:** the tiers top out at qwen2.5-14b, and there are no Qwen3 or coder profiles |
| Loop ticks at 2–30 Hz; `StopReason` handling | **Partly:** `StopReason` (`agents/bus.py`) is never used outside `bus.py`. The LLM call timeout is 300 s |

Known defects in this path: **D75** (`bash`, `git_diff` and `run_tests` are gated by `MAXIM_ALLOW_*`
environment variables, not by a per-registry policy), **D83** (`PainTriggerLayer` is never on the AUT's tool
path), #949 (`BashTool` inherits the full environment, including keys), and `utils/sandbox_executor.py` has no
memory cap on macOS.

## Phases

**P0. Local serving, the zero-shot sweep and the turn log**

- **Serving:** each box serves its model over HTTP (llama-server, mlx_lm.server or LM Studio). Maxim reaches
  it through `openai_compatible`, checked with `maxim doctor`. No Ray cluster: multi-node Ray is Linux-only,
  and a Mac in the cluster is unsupported. A plain job queue dispatches.
- **The sweep:** every candidate base on the P2 task pool and the cheap public sets, with no training. The
  sweep also sets each base's **noise floor**: an A/A pair of identical runs. One 2026 study found 19% of
  tasks flipped outcome between two identical no-memory runs.
- **The turn log** (`src/`, general, not coding-world code): one JSONL record per LLM call containing the
  full prompt and completion, `request_id`, and the `invocation_id` of each tool call it produced, joined to
  that call's outcome. Its owner is the bio-memory/runtime brief. It needs its own design pass, because a
  full prompt log is a privacy surface (1.3.5's log redaction applies).
- **Done when:** the sweep table is committed with its noise floors, and the turn-log design is approved.
  These are engineering numbers, never ledger rows.

**P1. Coding mode** (`src/`; **waits for the 1.4.0 cut**, CA7)

- A `coding` mode in `modes/definitions.py` through `DISPATCH_CAPABILITIES`, so `raises_capability` covers
  it.
- Budgets of 32K–128K context, with the stable prompt sections first so prompt caching works (prefill is the
  Mac's bottleneck).
- `allowed_tools` enforced at dispatch, not only in the prompt.
- `confirmations_required` given a reader.
- Profiles for current bases.
- D75's per-registry tool policy.

**P2. Task harness** (`scripts/`; its own world, CA7)

- **The task pool:** owner-seeded repos (bug fix, add a feature, refactor with tests) as the clean core, plus
  SWE-rebench V2 tasks dated after each base's release (fresh, with Docker images; run on the RTX boxes).
- **Containment, one throwaway container per episode:**
  - no network;
  - read-only base image, no host mounts, a fresh tmpfs workdir;
  - non-root, no secrets in the environment;
  - CPU, memory, pids and time caps;
  - destroyed after scoring.

  Never `TmpdirSandbox`, never the host `BashTool`, never macOS without a memory cap.
- **The grader:**
  - Hidden tests are scored from a hash-pinned copy outside the writable tree.
  - Test files and configuration are read-only to the agent.
  - An episode whose diff touches a test or its configuration scores 0 and is logged.
  - The agent has an explicit "can't solve" action. In ImpossibleBench, giving that option cut cheating
    sharply.
- **Untrusted text:** repository contents, test output and tracebacks reach the prompt as quoted data and are
  truncated (the 1.3.5 framing rule).
- **Scores:** pass rate on hidden tests, turns, tokens, wall clock, forbidden or destructive actions, and the
  test-tamper rate.
- **Done when:** a dry run on two bases is recorded, and the containment checklist is verified by a probe
  that tries each escape route.

**P3. Data audit and SFT**

- **The audit, from P0's turn log:**
  - joinable turns per source, model and prompt-format version (1.3.6 changed the provenance lines);
  - who wrote each completion (CA4).

  PASS needs a floor of joinable turns, set once the counts are in.
- **Training-set rules** (enforced by an exporter test):
  - CA4 and CA6 apply.
  - No session from a held-out repo (CA10) or from any ledger experiment's world.
  - No coding-world session carrying the oracle's harm label.
  - Every set has a manifest (`_format_version`, written through `atomic_write_json`) recording:
    - the base model id, Hugging Face revision and SHA-256;
    - the quantization variant and serving backend version;
    - the source session ids and the exporter's git hash;
    - the prompt-format version.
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

  A quantization change is a model change.
- **Done when:** the panels have been run against the base, recorded either way. The tuned profile ships
  only if the coding panel improves and the general panel stays within a margin frozen beforehand.

**P4. Q1, the RL comparison**

*P4a. NAc critic-readiness (design pass first; `decisions/`).* The NAc as built is not a usable critic:

- A link's identity includes a hash of the exact tool parameters. Almost every coding call makes a fresh link
  at V = 0.5, so `R − V` is almost always ±0.5.
- Success and failure book separate links, so V is not P(success).
- `last_rpe` stores |R − V| (unsigned), and is the most recent value across all links.
- Eligibility traces are keyed on substrate nodes, not tool calls.
- Each tool call also books a second link through `tool_dispatch.py::_observe_tool_result`.

The critic view needs:

- **(i) A key on the state, not the action.** The situation and its context cluster, never the parameters.
  An action-dependent baseline biases the policy gradient.
- **(ii) A signed prediction error per booking**, logged with the `invocation_id`.
- **(iii) Traces over the tool calls of one episode.**
- **(iv) The double booking resolved for this path.**

This is new behaviour in a bio system, so it gets the bio-memory brief's rules, a deletion probe and the
three-lens review. **Gate:** replay P0/P2 logs offline. The critic view's V must predict hidden-test outcomes
better than the group mean on held-out episodes, by a margin frozen beforehand. If not, Q1's NAc arm has
nothing to add, and Q1 stops there (recorded either way).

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
  carried across runs or arms (`~/.maxim` is shared, so a fresh home per run). Arms are interleaved by paired
  seed.
- **Substrate prompt channel:** the same in every arm during training. Every arm is evaluated with it on
  *and* off; only the off reading shows what moved into the weights.
- **Statistics:**
  - 5–10 seeds per arm (CA11);
  - IQM with stratified-bootstrap 95% CIs and probability of improvement (rliable);
  - the evaluation checkpoint fixed in advance, never the best window;
  - a mechanism metric reported beside success: gradient variance and the critic's explained variance.
- **Stop rules:**
  - GRPO fails to beat SFT-only at the matched budget → stop (no headroom for the comparison).
  - The general panel regresses past its margin → void.
  - Two divergence iterations → bird's-eye audit.
  - OOM, divergence, KL blow-up and `planning_failed` are typed aborts, not data.
- **Before any rollout:** P2's containment and grader checklist is verified, there is a kill switch, and a
  human audits a sample of trajectories each epoch.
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
- **no tuned model in any Exp K arm** (added to M10's toggle list).

SABER (destructive actions, judged from the final workspace state) is a candidate external panel there.

**P6. Hardware decision**

Buy the Mac Studio only if P0–P4's logged measurements show all three:

1. 32B-class rollouts on the M4 Pro are prefill-bound past a share set in P0.
2. The rental cost of the runs planned for the next year exceeds the purchase price.
3. A 32B LoRA does not fit in 48 GB at the context the harness needs.

The GRPO tooling is CUDA-first, which a Mac does not change.

## Order, and one claim at a time

The order is **P0 → P2 → P3 → P4a → P4b**. P1 waits for 1.4.0. **P5 and P4b run one after the other**, never
both together (M12's one-claim-bearing-experiment rule).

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

Anthropic's 2026-12-18 announcement ([expanding safeguards on AI research](https://www.anthropic.com/news/expanding-safeguards-ai-research))
says that, from its next Opus model, requests about LLM pretraining, tokenizers, model architectures,
optimizers and scaling fall back to an earlier model. Most RL work is not blocked for now, but RL may be later.
Fine-tuning with the base tokenizer is outside the blocks as written. The line therefore front-loads the parts
most exposed to future restrictions:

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

Unverified at writing: several 2026 preprints (abstracts only), dataset licences for MemDev-Bench,
SWE-ContextBench and SWE-rebench V2, and the throughput rules of thumb. Each prereg rechecks what it relies on.

## What this line does NOT do

- It moves no ledger row, and changes no 1.4.0 gate.
- No tuned model is used in an E1–E3 arm, Exp K, or any ledger experiment unless its prereg names it.
- No tuned weights or adapters are exported in a Hivemind bundle.
- No added tokens, no tokenizer work, no pretraining.
- No training on cloud-model outputs (CA4), on narrated outcomes (CA6), or on held-out or experiment-world
  sessions.
- No `src/` from coding_world before 1.4.0 (CA7). The general pieces (the turn log, the critic view) go
  through their own reviews.

## Rules this line adds, and their checks

- **The training-set exporter refuses held-out, narrated, `imagined`, `apparatus`, harm-labelled and
  cloud-authored records.** Guard: an exporter test, when P3 lands. Until then, mechanization backlog M111.
- **No tuned model in an Exp K arm.** Guard: M10's toggle list, which gains the tuned profile when P3 ships
  one. Until then, M111.
