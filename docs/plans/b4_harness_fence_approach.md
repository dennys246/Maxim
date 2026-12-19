# B4 harness half and row fence: approach note (gate; design pass before code)

Status: revision 3 (2026-12-12). Folded so far:
- design round 1: 2 DO-NOT-BUILD, 10 SHOULD-FIX and 1 NIT;
- delta round 2: 4 SHOULD-FIX and 4 NIT, one of them fail-open;
- delta round 3: 1 SHOULD-FIX (fail-closed) and 4 NIT;
- delta round 4: 3 SHOULD-FIX (one fail-open, F4) and 1 NIT;
- delta round 5: 3 SHOULD-FIX (two fail-open) and 2 NIT;
- delta round 6: 2 SHOULD-FIX (one fail-open) and 4 NIT;
- delta round 7: **STOP**. The reviewer classed every finding as fail-closed or covered by prereq 4's own pass. Its
  wording folds are below, and no further round is owed on this note.

**Design pass complete.** Any later fold that changes a mechanism gets a delta round.

Revision 4 (2026-12-14, §Revision 4) adds the attempt, commit and pins keys. Design round 1 is folded; OB14–OB16 taken
2026-12-14 (strict); delta rounds 2 (A–F) and 3 (block_close) folded; delta round 4 (2026-12-14) returned STOP, so no further design round is owed and code may start. OB17 (ledger protection) and OB18 (crashes stay strict) taken 2026-12-15.

Consumers:
- the B4 prereg's §Row integrity ([../experiments/b4_exp37_floors_prereg.md](../experiments/b4_exp37_floors_prereg.md));
- its version boundary, #1965's merge commit `c56fb0e03ad25107baff95c2d740bf5c699b2f7f`.

In-process stamps: #1944 PR B, `run_evidence_stamps_approach.md` §Final stamp names, revision 17. Owner D6
(2026-12-12) means no row passes until #1632's server-identity proof lands, and rows run on the Linux leader.

## Hermetic launch (round 1, items 1, 3, 10)

The harness does not inherit the operator's environment. Per ROW (round 2, item 2), it creates `<row>/`, holding:
- `home/`, which is `HOME`;
- `xdg/maxim/`, which is the config dir, with `XDG_CONFIG_HOME=<row>/xdg`;
- the pinned `config.json` and `profiles.yml`, freshly copied from the pins directory and hashed just before launch.
  They are the only files there: no `peer.yml`, no `mesh.yml`, no key files;
- `cwd/` (empty) and `data_home/`.

Nothing a child writes into its HOME or config dir can reach a later row. Examples: `llm_server_key`, which
`ensure_local_server_key` writes, and a torch cache under HOME. Two shared surfaces stay outside that guarantee
(round 3, NIT 3):
- the operator's `HF_HOME`: read-only in practice under `HF_HUB_OFFLINE=1`;
- the spawn-record dir, which `paths.llm_spawn_record_dir` places in the passwd home.

The child's env comes from an explicit allowlist, `child_env(environ={k: os.environ[k] for k in PASSTHROUGH})`, plus
the harness's overrides:
- `PASSTHROUGH` is matched by pattern, not looked up by name (round 2, item 8): `PATH`, `LANG`, `LC_*`, `PYTHON*`
  and `HF_HOME`. The pinned-pairs equality catches any drift. `HF_HOME` is REQUIRED: the harness refuses to start
  without it, and the fence fails a row whose env lacks it.
- the overrides are `HOME`, `XDG_CONFIG_HOME`, `MAXIM_DATA_HOME`, `MAXIM_HARNESS_RUN_ID`, `MAXIM_ROLE=solo` and
  `HF_HUB_OFFLINE=1`, `MAXIM_DISABLE_IMAGINATION=1` (prereq 6a), plus the B4 arm variables. NOT `MAXIM_DISABLE_PEER_CONFIG` (code review, wire lens,
  BLOCKING): under it `_apply_lane_config_to_env` returns before copying `llm.n_ctx`/`llm.profile` from the pinned
  `config.json`, so the server would spawn at the tier's n_ctx. The hermetic XDG dir holds no `peer.yml`, and
  `MAXIM_ROLE=solo` outranks every role signal.

> **Superseded in part by prereq 4 (2026-12-17; [b4_prereq4_stamps_approach.md](b4_prereq4_stamps_approach.md)).** The
> shipped AUT builds neither the encoder nor neural semantic similarity (owner decision: the stamps certify the
> SHIPPED AUT, pinned). `semantic_models` and `REQUIRED_SEMANTIC` gave way to `semantic_components_by_arm`: the exact
> built set per arm (`component_index` with its model and snapshot revision, `ec_similarity` with mode `none`), and the
> set must match exactly. Round 7's "captured at build, never filled in at seal" is revised: the stamps are read AT
> SEAL from live, never-persisted fields of this run's own objects (`SimTail`'s AUT hub and trigger), because a
> process builds several ECs and a build-time stamp could record the wrong one. That binds by object identity. The
> preflight now probes only the pinned `component_index` model, through `ComponentIndex`'s own loader. Text below
> this note is the history it replaced.

**Semantic encoder** (round 2, item 1, fail-open). A hermetic HOME would otherwise move the HF cache. On a cache
miss, the encoder and semantic similarity fall back silently, to hash embeddings and to lexical matching, and a recall
row passes. `MAXIM_OFFLINE` cannot be used, because it rules out auto-spawn. So:
- the cache is the operator's pinned `HF_HOME`, with `HF_HUB_OFFLINE=1`, so the run never downloads;
- the pins name BOTH semantic models (round 4, F4):
  - the encoder's model, loaded by `similarity/encoder.py::_get_encoder`;
  - semantic similarity's model, loaded by `similarity/semantic.py::_get_or_load_model` (default `all-MiniLM-L6-v2`).
    This is a different loader, and its fallback to lexical matching is only logged.
- a per-block preflight loads each pinned model through ITS OWN loader: `require_semantic_encoder` for the encoder,
  and semantic.py's loader for similarity. It runs in a SUBPROCESS launched with the frozen kwargs, never as an
  in-harness import (round 3, NITs 1–2).
- every semantic component emits its stamp when it is BUILT. The fence REQUIRES the encoder and semantic-similarity
  stamps (a missing one fails the row) and requires EVERY stamp present, `component_index` included, to be healthy
  (round 7). Neither exists today
  (round 4, F3), so prereq 4's PR adds both, to this contract (round 5, F1 and F2):
  - **Per process, never persisted, bound to THIS session** (round 6, A). Each stamp is held by the running process
    and written into the report at seal. It carries the running sim's own `session_id`, captured when the component
    is built or embeds, from the request context, never filled in at seal (round 7), and the fence requires that
    to equal the report's session id. `MAXIM_HARNESS_RUN_ID` cannot bind it, because it is one per harness process
    and the prior and the resumed row share it.
  - The stamp must NOT live in `EC._encoder_provenance`, which `save()` persists and `load()` restores wholesale.
  - A guard test shows that a resumed row which never embeds carries no stamp, and fails.
  - **Every semantic component that is constructed stamps** (round 6, C). That means the encoder, semantic
    similarity, and `embodiment/component_index.py`'s `_embed`, which has its own `_fallback_embed`.
  - **Realized, counted per call.** `{model_name, using_fallback, fallback_calls}`:
    - `using_fallback` is the component's health AFTER initialization. For semantic similarity that is
      `NeuralSemanticLSH._healthy`, set after the `require_gpu` branch, not at `_get_or_load_model`, whose singleton
      ignores `model_name`.
    - `fallback_calls` counts every degraded return: a hash or word-hash embedding, a zero vector when encode
      raises, and every memory item left unembedded by a `session_end` drain timeout or a dropped queue item
      (round 6, D).
    - EC's word-based branches, when `NeuralSemanticLSH(...)` raises in EC init or `_NEURAL_SEMANTIC_AVAILABLE` is
      False, stamp `using_fallback=True`. They never emit a stamp without a health reading behind it (round 6, B).
    - `model_name` is read from the built object (`embedder.config.model_name`), not `config.semantic_model` after
      `EC.load()` (round 6, F).
    - The fence requires `using_fallback is False` and `fallback_calls == 0`.
  - `model_name` is the configured name, so equating it to the pin is a consistency check only. The semantic pin is
    EC's `config.semantic_model`, the value `ec.py` passes, not the dataclass default (round 5, NIT F5).
  - A row whose process never loads a model carries no stamp, and it fails. This is the strict reading, accepted.

**Launch mode** (round 1, item 4). The June peer and cloud modes cannot pass: their endpoints are `peer` or cloud.
B4 adds a third mode:
- `--language-model <pinned profile>`, with a local spawn and `MAXIM_LLM_CLOUD_ENABLED` unset;
- the WHOLE leader stopped for the block (server, proxy and watchdog), so the run spawns its own server
  (`spawned_by_run`). This is an operator action, and the owner confirms it before the first block.
- `assert_subsim_routed_not_local` is replaced, for this mode only, by its inverse: every endpoint is a run-spawned
  local server.

**One rule, in both places** (round 2, item 6). The strict option: B4's pins allow ONLY `spawned_by_run is True`. The
fence does not take the in-process `backend_kind == "llama"` branch for B4, so a silent fallback to in-process
inference fails the row.

**Per-row preflight** (round 2, item 5). Before EVERY row, nothing may listen on the server port.

**Timeout without an orphan** (rounds 3 and 4). The spawned server runs in its own session
(`start_new_session=True`). `subprocess.run(timeout=)` SIGKILLs the CLI, so the server survives. The harness instead
uses `Popen` plus `communicate(timeout=)`, and:
1. It pins `MAXIM_SUPERVISOR_KILL_S=<K>` as a child-env override: `cli_signals`' supervisor contract (round 4, F1).
2. On timeout it sends SIGINT. `cli_signals._handler` starts a cooperative `request_stop`, budgeted at `K - 3` s.
   `stop()` then reaps the server through teardown or `atexit`. If that does not finish, the watchdog `_die()`
   SIGKILLs every registered child group, the server's included, and calls `os._exit(75)`.
3. The harness's grace is `K + 10` s. Only after it does the harness SIGKILL the CLI.
4. The BLOCK HALTS with a typed error, and the operator decides on `maxim llm reap`, if any of these holds
   (round 5, F3):
   - the port is still bound;
   - `alive, mismatched, _ = llm_spawn_record.classify_records(read_records(port), port)`, and either `alive` or
     `mismatched` is non-empty. This covers a server that was still loading and the stall detector's `os._exit(4)`
     (round 4, F2; signature per round 6, F);
   - the read raises `RecordsNotTrusted`;
   - the server that the row's report names is not provably gone. Its `llm_endpoints[]` entry carries `pid`,
     `pid_start_time` and `pid_boot_id`, added to rev 17 by #1944 PR B. The probe compares
     `llm_spawn_record.process_identity(pid)` against all three, as `_provably_dead` does:
     - `None` means gone;
     - an equal identity means alive, so halt;
     - `OSError` means unknown, so halt.

     A pid whose identity fields are `None` also halts. An empty record list is not proof of death, because
     `write_spawn_record` returns None on several paths (round 6, E);
   - the pid is UNKNOWN: the run wrote no report, because it was killed before it sealed, or the report has no pid
     (round 7). This is bc's option A: every timed-out row with no readable report halts the block. With the
     timeout set above p99 that should be rare. If the halts prove costly, writing the identity early at spawn time
     (bc's option B) is the recorded fallback, and it gets its own delta round.

   The harness refuses to START when `llm_spawn_record_dir()` is None. It pins `MAXIM_LLM_SPAWN_RECORD_DIR` unset in
   both its own env and the child's, so the two read and write the same dir.
5. The harness asserts `K > 3`. Below that, `cli_signals` ignores K, so the grace would not cover the watchdog
   (round 5, NIT F4).

The harness never calls `llm_spawn_record.kill_recorded`. Its only sanctioned caller is the TTY-gated CLI, and agents
never reap. A missed orphan cannot pass a row anyway: the next row would attach to it and fail
`spawned_by_run is True`.

## What this PR builds (in `scripts/benchmark_cross_session.py` plus `scripts/_b4_fence.py`)

1. **The launch spec.** One kwargs dict, `{"env", "cwd", "stdin": subprocess.DEVNULL}`, is built and frozen. The spec
   is derived from that dict, and the call is `subprocess.run(cmd, **kwargs)` (round 1, item 8). The spec holds:
   - `argv`, with `{slot}` placeholders for `goal` and `resume_session`, plus the slot values;
   - `binary_realpath_rel` and its shebang interpreter;
   - `cwd_rel`;
   - `stdin`, taken from the kwargs object, never written as a literal;
   - `env` as `{name: sha256(value)}` for every name in the dict;
   - `env_values` for `PATH`, `PYTHON*` and `HF_HOME`. These go to the uncommitted local file; the row carries only
     their hashes (round 2, item 7);
   - every path, recorded relative to `$WORKDIR` (round 1, item 10). The absolute `$WORKDIR` is written only to an
     uncommitted `local_root.txt`.
2. **`copy_home_for_resume(src, dst, *, digest: bool) -> str | None`.** It replaces both `copytree` sites with a FULL
   copy: `symlinks=True` and no ignore list (revision 3, after bc's reply on #1944 PR B).
   - `digest` is required, and both sites pass `b4 is not None`: a plain Exp 37 run never walks the copy and gets None.
   - #1944 PR B's digest raises `OSError` for a link that resolves outside the home (the excluded `models` link is
     never examined), because neither digest would bind the bytes it reads. In a B4 run that, or a failed copy, HALTS
     the block (exit 6) with the reason, before the row spends a sim; a plain run raises as before. The exit-6
     message names a reap only when the halt was a server check.
   - The June copy ignored `*.lock`/`*.lock.tmp`. Every Maxim lock is a `filelock.FileLock` that leaves an empty
     file behind, and the prior has exited before the copy, so copying them byte-identical is what makes the
     digests agree.
   - #1944's `STORES_DIGEST_EXCLUDES` is a DIGEST exclusion list, never a copy list. It would drop the prior's
     `report.json`, which `--resume-sim` reads, and the `models` symlink.
   - It returns `stores_digest(dst)` from #1944's `src/maxim/utils/store_digest.py`, loaded by path through
     `scripts/_store_digest.py` (one definition; round 1, item 6).
   - A test asserts `stores_digest(src) == stores_digest(dst)` across a copy that holds a released lock file.
   - Effect on the June loop: lock files are now carried. They are empty and released, so state is unchanged; the
     June `SCHEMA_VERSION` stays 1.0.
3. **`final_report_sha256`** on every row: the harness's hash of the child's `report.json`, taken after exit and
   before any copy.
4. **A fire-free C prior per `(scenario, trial)`.** Placed by prereq 6a: B4 mode runs each scenario's own prior in
   that scenario's chain (the June loop keeps its shared prior). The fence already fails every C row whose prior
   lacks `fire_free_probe == "clean"`, so nothing passes before that PR lands.
5. **`b4_row_fence(row, rows, pins) -> list[str]`**, pure. It is wired now into `analyze_exp37.py`: every row's
   reason list is recorded there, without gating (round 1, item 11). The B4 analyzer (prereq 7) then gates on it.

## Pins (round 1, items 7 and 8)

`docs/experiments/b4_pins.json` is committed with the prereg, next to a `config/` dir holding the pinned
`config.json` and `profiles.yml`. The prereg text states the JSON's sha256, and both the harness
(`--b4-pins-sha256`) and the fence refuse any other hash. Every key below is required; a missing one fails every
row (as built; code review delta round):

| Key | Read by | Holds |
|---|---|---|
| `language_model` | harness | the profile passed as `--language-model`; `--model` must equal it |
| `server_port` | harness, fence | the port the run's server listens on; every endpoint must be on it |
| `supervisor_kill_s` | harness | `MAXIM_SUPERVISOR_KILL_S` (> 3); must equal `--supervisor-kill-s` |
| `argv_template_by_arm` | fence | `{arm: argv with "{goal}" / "{resume_session}" slots}`; each Maxim arm's carries exactly one `--seed {seed}` (prereq 6a) |
| `goal_sha256_by_scenario` | fence | `{scenario: sha256(goal)}`; its keys are the fire's scenarios |
| `prior_goal_sha256_by_arm` | fence | `{C_prior / bare_C_prior: sha256(the fire-free arc's goal)}`, required when such a prior is pinned (prereq 6a) |
| `seed_base` | harness, fence | an int in [1, 2**32); a trial's seed is `seed_base + trial` for every arm and attempt (OB19). Fixed at pins freeze, never chosen by inspecting the orders it gives (prereq 6a) |
| `passthrough_env` | fence | `{name: sha256(value)}` for the PASSTHROUGH names |
| `fixed_env_sha256` | fence | `{name: sha256(value)}` for the fixed overrides (`MAXIM_DISABLE_IMAGINATION=1` required) and `MAXIM_SUPERVISOR_KILL_S` |
| `arm_env_sha256` | fence | `{arm: {name: sha256(value)}}` |
| `per_row_vars` | fence | `HOME`, `XDG_CONFIG_HOME`, `MAXIM_DATA_HOME`, `MAXIM_HARNESS_RUN_ID` |
| `config_files` | fence | `{"config.json": sha256, "profiles.yml": sha256}` |
| `config_env_files` | fence | the `channels.config.files` map expected (normally `{}`); REQUIRED, each value a closed `{path, sha256}` (prereq 6a) |
| `llm_config` | fence | `{path, sha256}`: the ABSOLUTE realpath the producer stamps (of the tracked `data/util/llm.json`), so it binds one checkout on one box, like `binary_sha256` |
| `components_allowed_by_scenario` | fence | `{scenario: [{path, root, sha256}]}`: every file a row reads must be in its scenario's set (prereq 6a; replaces the single `components` set, since on-demand loads depend on what the AUT does) |
| `components_allowed_fire_free` | fence | the same, for a fire-free prior's arc; required when one is pinned |
| `components_required_always` | fence | the core every row must read (the reflex archetype file) |
| `components_required_by_scenario` | fence | `{scenario: [...]}`, the scenario's entity file, required of every arm but a fire-free prior |
| `tools_by_arm` | fence | `{arm: [qualified class]}` |
| `tools_without_backend` | fence | the classes allowed a `None` backend_kind |
| `semantic_components_by_arm` | harness, fence | per Maxim arm, the exact built set: `component_index: {model_name, model_revision (40-hex)}`, `ec_similarity: {mode: "none"}` (prereq 4) |
| `aut_turn` | fence | `{timeout_s (in [5, 1800]), settle_s, runner: "generative"}`; every turn must end `settled` and the timeout's source is `config` (prereq 4) |
| `served_identity` | fence | the served-file identity (file sha256, quant, n_ctx); never a path or URL |
| `binary_sha256` | fence | the `maxim` console script's sha256 |
| `interpreter_sha256` | fence | its shebang interpreter's sha256 |
| `commit` | harness, fence | the fire's one commit, full 40-hex (OB10) |
| `fire_id` | harness, fence | `b4_` + `[A-Za-z0-9._-]{1,60}`; names the fire's one file (OB15) |
| `arms` | harness, fence | the fire's distinct arm set, with the priors its resumed arms bind to, and no fire-free prior without an arm resumed from it (S2; prereq 6a) |
| `ledger_root` | harness, analyzer | the root commit of `b4-fire-ledger`, full 40-hex (OB17) |
| `phase` | harness, analyzer, gate | `pilot` or `confirmatory`: separate fires (prereq 7, owner decision 2); the evidence gate requires it to equal the verdict kind's frozen phase |

`binary_sha256` hashes the console script, whose shebang holds the absolute venv path, so that pin binds ONE venv
on ONE box (the Linux leader, per D6). A venv rebuild means new pins and a new prereg hash.

## The fence (a missing value or `None` fails every check)

**Per-row variables** (`MAXIM_DATA_HOME`, `MAXIM_HARNESS_RUN_ID`, `HOME`, `XDG_CONFIG_HOME`) are checked
structurally: each value is the row's own path or run id. Their hashes are never pinned (round 1, item 1).

**Spec checks.** The env name set must equal the allowlist plus the overrides exactly. `PASSTHROUGH` pairs must
equal the pins. The argv must equal the template, with:
- `goal` = the scenario's goal, and `channels.argv.goal_sha256` agreeing with it;
- `resume_session` = the prior's `session_id`.

The spec's `stdin` must be `DEVNULL`, and `cwd` must be the row's empty `cwd/`.

**In-process checks** (each rule as rev 17 states it; round 1, item 12):
- `sealed is True`, `clean_sim is True`, `unverified_requests == 0` and `tag_coverage == "A+B"`;
- `channels.stdin`: the character device whose `st_rdev` is `/dev/null`'s;
- `registered_tools == 0`;
- `prompt_handler` is the built-in branch;
- `entry` is the CLI `--sim` path;
- `comms` has no source attached;
- `prefetch == 0`;
- `prompts_dir.kind == "bundled"`. This is verified to hold in a checkout: `src/maxim/_data/prompts` exists.

**Each channel's closing rule:**
- tools: every entry's qualified class is in the pinned allowlist (exact class, not a subclass), and every affordance
  backend is `sim`;
- components (prereq 6a): every entry is closed (root in `bundled`, `data_home`, `campaign`; a relative path with no
  `..` segment, backslash or drive letter; a hex64 sha256), every entry is in the scenario's allowed set (or the
  fire-free arc's for a fire-free prior), and the required core is present;
- `config.llm_config`: every entry is a closed `{path, sha256}`; exactly one distinct pair, and it equals the pin;
- `config.files`: every value is a closed `{path, sha256}` (a null is refused), and each equals the pin for its
  variable;
- llm_endpoints: every entry has `identity_source == "local_file"` and `spawned_by_run is True` (B4 pins exclude the
  in-process branch), `backend_kind == "peer"`, and an endpoint that is `http` on host `127.0.0.1` at the pinned port
  (#1944 B4d; no `localhost` normalization, owner D11). B4d's other sources (`unanswered`, `model_changed`, ...) fail
  with the rest. Its served-file identity equals the pin, and `cloud_allowed is False` on every role router.

**Unknown channel or `run_evidence` keys fail.**

**Code check.** The row's code commit descends from `c56fb0e03` AND is on `origin/main`
(`_provenance.is_ancestor` and `is_ancestor_of_main`, both in the analyzer). The tree was clean
(`working_tree_dirty_src_scripts is False`, not `--allow-dirty`), and the code did not change during the run
(`code_changed_during_run is False`, end hash equal to start hash). The fence is ADDITIVE to the evidence gate
(`_evidence_records.judge_sim_fields` / `judge_b0_fields`); the prereq-7 analyzer runs both.

**Where the fence reads each stamp** (code review): `row["sims"][0][<key>]`, the projection of
`report.provenance[<key>]` through `_provenance._EVIDENCE_PROVENANCE`. Each producer adds its key there:
`run_evidence` (#1944 PR B), `semantic_components` (prereq 4, top level, never under `run_evidence`) and
`served_model_identity` (OB4 / #1632). A strict-xfail composition test turns green when `run_evidence` is
projected.

**Harness refusals** (code review): `--model` must equal the pinned `language_model`, `--resume` is refused in the
B4 mode (resume cleanliness keys on cloud tokens), and a block preflight re-resolves `maxim.__file__` under a row's
own env.

**Resume chain** (round 1, items 5 and 6). For B the prior is A; for C it is C_prior. The prior is THE unique row
with the same `(scenario, trial)` and the required arm. Zero candidates or more than one fails the row. The checks:
- the row's `aut_state_origin == "resumed"` (round 2, item 4);
- the provenance `resume.resume_loaded is True`;
- `inherited_from.harness_run_id` and its session name the prior's (rev 17's binding);
- `inherited_from.report_sha256 == prior.final_report_sha256` (the harness's hash);
- `inherited_from.run_evidence == prior.run_evidence`, compared whole;
- the harness's copy digest `== prior.end_stores_sha256 == row.boot_stores_sha256`;
- the prior passes the fence, one hop only;
- for C, the prior's fire-free probe verdict is clean.

A and C_prior rows must be `"fresh"`.

**Per-arm table** (round 1, item 9):
- the Maxim arms (A, B, C_prior, C, `maxim_all_off`) take every check above, and `maxim_all_off` has its own tools
  allowlist;
- the bare arms (`bare_llm`, `llm_notes`, `bare_C_prior`, `llm_notes_C`) take the spec, endpoint and code checks,
  plus whatever stamps the bare loop emits.

Until prereq 1 pins the bare loop's stamp set in this table, every bare row fails closed, so no bare arm is exempt by
omission.

## Revision 4: attempt, commit and pins keys (prereg build prerequisite 9; design pass owed before code)

Owner decisions OB9–OB11 (2026-12-14, strict) and the confounding review's S1 add three bindings. Each ties a row to
ONE attempt of ONE trial of ONE fire. A fire is one data file, appended block by block. Each block is a fresh
harness run (`--resume` stays refused), and the analyzer reads one file.

**1. Attempt key.** The unit is `(scenario, trial_pair_id)`. A trial has at most two attempts, and its result is its
LAST attempt.
- **The harness derives the number and never takes it from the operator.** Before a block runs `(scenario, trial)`,
  the harness reads the fire's file and runs this fence on that pair's rows, with the pins and git ancestry it
  already holds. Then:
  - no rows → attempt 1;
  - attempt 1 present and every one of its rows passes the fence → the trial is DECIDED, and the harness refuses to
    run it again;
  - attempt 1 present and failing → attempt 2;
  - attempt 2 present → EXHAUSTED, refused. It counts as a failed trial (OB9).

  An attempt with a missing arm, for example one cut off by a block halt, is failing.
- **Choosing trials.** A new B4-only flag, `--b4-trials <ids>`, selects which trial ids a block runs. Without it,
  the block runs `1..--trials`. Every selected id goes through the rule above, so a block can only re-run a trial
  that failed.
- **Stamp.** Every row carries `b4.attempt` (1 or 2). The duplicate-key guard keys on it as well.
- **Fence.**
  - `find_prior` matches `(scenario, trial_pair_id, attempt)`.
  - A row's `attempt` must be 1 or 2.
  - Every row of one attempt carries the same `harness_run_id`, so an attempt runs within one block (N2).
  - An attempt-2 row fails unless the same pair's attempt 1 exists and fails. This blocks running attempt 2 over
    a passing attempt 1 and keeping the better one.
  - Two attempt-1 groups for one pair (two files merged, or two concurrent harnesses) fail through the uniqueness
    rule.

**2. Commit key (OB10).**
- The pins gain `commit`, a full 40-hex sha.
- The harness refuses to start unless its own repo's `HEAD` equals that sha, the version boundary is an ancestor,
  and the sha is on `origin/main`.
- The fence's code check adds `executed_git_hash == pins["commit"]`. The row's own stamp is the authority; the
  harness check only refuses early.
- A code change therefore means new pins, which ends the fire (OB11).

**3. Pins stamp (OB11).**
- Every B4 row carries `b4.pins_sha256`, the hash of the `b4_pins.json` the harness verified.
- `b4_row_fence` takes the hash of the pins it was given (new keyword `pins_sha256`) and fails a row whose stamp
  differs.
- The rows of one fire must therefore share one pins file. A fire with rows under two pins fails every row from the
  other pins: the fire ends `INCOMPLETE`, as OB11 requires.

**Design round 1 on Revision 4** (2026-12-14: 2 DO-NOT-BUILD, 5 SHOULD-FIX, 3 NIT). Folded below. Three findings
need owner decisions, recorded as OB14–OB16 and not presumed.

- **Fire identity is checked at the start, not per row** (D1). Otherwise a pins or commit change turns into re-runs.
  Under new pins every old row fails, the attempt rule would read that as "attempt 1 failing", and the fire would
  continue under the new pins: OB11's rejected option. So:
  - the harness refuses to START if any record in the fire's file carries a `pins_sha256` or `executed_git_hash`
    other than its own, or lacks one;
  - the analyzer returns a FIRE-level `INCOMPLETE` when records under two pins or two commits coexist. That is never
    a per-row failure, so it can never feed the attempt rule.
- **Attempts are opened before they run** (D2). A failed row written by a block halt carries no `b4` block today
  (`failed_row`, `build_failed_record`), and a SIGKILL or Ctrl-C during a trial's first sim writes nothing. Either
  way, "no rows → attempt 1" could repeat without limit. So:
  - before an attempt's first sim, the harness appends an `attempt_open` record and flushes and fsyncs it. The
    record holds the pair, the attempt, `harness_run_id`, `pins_sha256`, the commit and the pinned arm list;
  - attempts are counted from these markers, never from ok rows;
  - failed rows carry the same `b4` keys;
  - an attempt whose arm set is incomplete fails.
- **One verdict function** (S1). The harness's eligibility check and the analyzer use the same callable,
  `attempt_verdict(pair_rows, …)`. It covers Layer 1, Layer 2 and the evidence gate (`judge_sim_fields`), so a trial
  that fails Layer 1 is re-run, not DECIDED. Which fence version judges a fire is **OB14**.
- **The ledger's root is pinned** (OB17). The pins name `ledger_root`, the 40-hex root commit of `b4-fire-ledger`, set
  when the branch is created and before the pins hash is frozen.
- **The arm set is pinned** (S2). The pins name `arms`. The harness refuses any `--arms` other than that set, and
  "complete" is measured against the pins, never against `--arms`.
- **No attempt is spent on an unbuilt check** (S5; delta round 2, B, replacing round 1's synthetic-row test, which
  passed by construction). Before it pushes the block-open record, the harness runs an EMISSION check at
  `pins.commit`:
  - every key the fence reads is projected in `_provenance._EVIDENCE_PROVENANCE`;
  - one recorded-response smoke row per pinned arm goes through the REAL harness loop and the real verdict, and
    passes.

  The smoke lane is prereq 6's. Until it exists, B4 refuses to start, so no attempt can be spent on stamps that
  nothing emits yet (`semantic_components`, `served_model_identity`, the unfilled `run_evidence` fields, `C_prior`
  rows).
- **Re-run order is mechanical** (S4). Eligible pairs run in ascending `(trial, scenario)` order, and `--b4-trials`
  can only narrow that set, never reorder it. The analyzer returns `INCOMPLETE` while any failed attempt 1 lacks its
  attempt 2. Every attempt ends with an `attempt_close` record that carries a typed cause. How an untyped stop
  counts is **OB16**.
- **One file per fire** (S3). Nothing in the code enforces this yet: the analyzer reads one `--in`, and the harness
  reads only its own `--out`, so a scratch file could preview a trial. How to close that is **OB15**.
- NITs:
  - `load_pins` returns a frozen `(pins, sha256)` parsed from the bytes it hashed, so no caller can pair pins with
    an unverified hash (N1).
  - "On main" means FIRST-PARENT ancestry of `origin/main`. A rebased main fails the fire closed. The run happens in
    a detached worktree at `pins.commit`, so the data commits elsewhere (N2).
  - The duplicate-key guard keys on `attempt` and stops with a typed exit (N3).

**Owner decisions, taken 2026-12-14: the strict option (a) on OB14, OB15 and OB16** (the options are kept for the record):
- **OB14: which fence judges a fire? TAKEN (a), implemented as (delta round 2, A): the verdict, both layers plus the
  evidence gate, runs from a temporary detached worktree at `pins.commit` and loads nothing from the current tree.
  The commit binds every file the verdict reads, so `fence_sha256` is not needed. As offered:** (a) Only the fence at `pins.commit`. The pins carry `fence_sha256` of
  `_b4_fence.py`, and the analyzer refuses to judge with any other. (b) The analyzer runs both the pinned fence and
  the current one, and returns `INCOMPLETE` on any disagreement.
- **OB15: enforcing one file per fire. TAKEN (a).** (a) The pins name a `fire_id` and its one file. Each block, before its
  first sim, pushes a block-open record to a tracked branch, and the analyzer requires the file to account for
  every pushed record. (b) Declare a second file out of scope, like row tampering, and say so in the prereg.
- **OB16: an untyped stop** (operator signal or kill), possibly after visible rows. **TAKEN (a).** (a) The trial is EXHAUSTED, with
  no re-run. (b) It counts as the trial's one re-run and is reported.

**OB15 and OB16 mechanics** (delta round 2, C–F):
- **Order at block start:**
  1. Every preflight runs: the fire-identity check, the emission check, the server and port checks, and the
     semantic and import-root checks.
  2. Then the harness pushes the block-open record, and the push must SUCCEED.
  3. Only then does it write the first `attempt_open`.

  A failed push, or no network, refuses the block with a typed exit before any `attempt_open`. Nothing is pushed
  and then run unconditionally.
- **The ledger.** A dedicated branch, `b4-fire-ledger`. The harness pushes it from its own separate checkout,
  because the run worktree is detached at `pins.commit`. The commits are GPG-signed at block start, when the owner
  is present anyway to stop the leader. The branch refuses force pushes, deletion and unsigned commits (OB17, below).
- **The block-open record** holds only: `fire_id`, the block's `harness_run_id`, `pins_sha256`, the commit, the
  planned `(scenario, trial, attempt)` list and the UTC time. No host name, path or user name. The private-name
  scan gates the push (`scan && push`).
- **Attempt counting** reads the pushed records as well as the file. A preflight halt cannot leave a planned
  attempt behind, because every preflight runs before the push.
- **`block_close`** (delta round 3). Every typed stop's handler (exits 6, 3 and 5, including the cost cap's
  projected "trial NOT started" abort) writes a `block_close` record, flushed and fsynced before the exit. It carries
  the cause and lists every planned attempt that was never opened as `not_started`. A block that finishes normally
  writes one too.
  - A `not_started` attempt is not consumed: the next block opens it with the same attempt number.
  - A planned attempt with no `attempt_open` counts as an untyped stop, EXHAUSTED (OB16), only when its block has no
    `block_close`, so the stop really was untyped.
  - This stays strict against a scratch-file preview. Deleting the file deletes its `block_close`, so every planned
    attempt is consumed.
  - Analyzer consistency checks for the code review (round 4, optional hardening). A block has at most one
    `block_close`, it carries that block's `harness_run_id`, and it comes after the block's last `attempt_close`.
    `not_started` lists no attempt that has an `attempt_open`. Any violation makes the fire INCOMPLETE.
- **The analyzer's fetch** of `b4-fire-ledger` must succeed; a failed fetch gives no verdict. The verdict records
  the ledger tip it read.
- **Typed stops write `attempt_close` before exiting.** A halt (6), the cost cap (3) or a systemic LLM failure (5)
  writes `attempt_close` with its cause in the handler, flushed and fsynced, before the exit. A close that is lost
  anyway, through an OOM kill, power loss or a failed write, reads as untyped: EXHAUSTED. That is strict and
  accepted.

**Build notes (2026-12-15; the code is `scripts/_b4_attempts.py`, `scripts/_b4_block.py`, and the B4 path of
`scripts/benchmark_cross_session.py`).** Where the code had to choose, it chose:
- **No text scan of the ledger record.** A scan would have to list the private names it looks for, in a public file.
  Instead, every value in the record must match a closed pattern: the fire id pattern, 64- and 40-hex, a 32-hex run
  id, a known scenario, an attempt in (1, 2) and a UTC stamp (`ledger_value_problems`). A host, path or user name
  cannot match any of them.
- **The fire's file is `<fire_id>.jsonl`.** The harness refuses any other `--out` name, so one file is bound to one
  fire.
- **The emission check's smoke lane is prereq 6's.** The only call site passes `smoke_lane=False`, so B4 refuses to
  start until prereq 6b lands, as S5 requires. Pins naming any arm other than A and B are refused at start too, now
  because those arms' builds wait on prereq 2 (the fire-free arc) and prereq 1 (`--aut-stack`, baseline floors
  B2/B3).
- **The evidence gate's context.** If its own build reports failures (the prereg lint, for example), the harness
  refuses to start and the analyzer gives no verdict. Otherwise a repo problem would read as a failed attempt 1 and
  buy an attempt 2.
- **A duplicate record key exits 7.** That is typed for the process, but it writes no close, so the stop is
  untyped for the attempt.
- **A sub-sim that crashes** (any exception other than the three typed stops) writes no close either. Under OB16 the
  trial is EXHAUSTED. This is the strict reading, which the owner took on 2026-12-15 (OB18, below).

**Code review round 1 (2026-12-15, three lenses; 2 BLOCKER, 8 SHOULD-FIX, 11 NIT): folded.**
- **The pinned checkout.** The harness refuses to start, and the analyzer gives no verdict, unless HEAD is
  `pins.commit`, the src/scripts tree is clean by content, and the commit is a first-parent commit of main after the
  boundary (`pinned_checkout_problems`). `--allow-dirty` is refused in B4 mode. This closes the analyzer's half of
  OB14 as well as the harness's.
- **A refused block leaves nothing in the ledger.** A failed add, commit or push resets the ledger checkout to the
  tip it read before writing. A checkout that is not exactly at the remote tip is refused, so a stranded commit
  cannot ride out with the next block's push.
- **The ledger is append-only, as read** (OB17 design pass and delta round 5, 2026-12-15, folded). An earlier draft
  claimed the unforced fetch stopped a rewrite on any box that had read the ledger before. That was false: the
  fetch landed in `refs/remotes/origin/`, which any plain `git fetch origin` force-updates, so the next read took
  the rewrite. It also read only the tip, so a plain fast-forward commit deleting a record erased it for every
  reader, with no force push at all. `read_ledger` now:
  - fetches, unforced, into its own ref `refs/b4/ledger/<ledger_root>`, which a plain fetch never touches, so a box
    that read a later tip refuses a rewound ledger;
  - refuses a root other than the pins' `ledger_root` (a deleted and recreated ledger);
  - refuses any merge, since a merge hides its diff;
  - refuses any commit, anywhere in the history, that deletes, modifies or renames a record under `fires/`;
  - ignores replace refs (`--no-replace-objects`) and refuses a shallow or grafted checkout, since either can hide a
    deleting commit.
- **The protection is checked where it is used.** Before a block-open record is written, `push_block_open` reads
  the live rules on `b4-fire-ledger` of the repository the ledger checkout's `origin` names: its fetch URL and every
  push URL must be github.com URLs naming one repository. gh's own `{owner}/{repo}` would prefer `GH_REPO`, a set
  default or `upstream`, and a `pushurl` would send the record elsewhere than the reader fetches. The harness also
  refuses a ledger checkout whose `origin` differs from the run checkout's. GitHub returns only rules from active
  rulesets there. The block is refused unless `deletion`, `non_fast_forward` and `required_signatures` are all
  present (`_b4_block.LEDGER_PROTECTION_RULES`). A failed read, a non-list or a missing rule is a refusal, never a
  pass. The read is pinned to github.com (`gh api --hostname`), whatever `GH_HOST` says.
- **Residuals (accepted, stated).**
  - **A rewind read from a fresh box.** A force push that rewinds the ledger, or rewrites its tail with additions
    only, keeps the root, so a reader that never saw the later tip accepts it. An analyzer on a fresh clone is such
    a reader. Only the branch rule (OB17) prevents it.
  - **Check, then push.** The rules are read, then the record is pushed. Changing the rule in between takes an
    admin, and the nightly drift check (`scripts/check_repo_settings.py`) catches it afterwards.
  - **Bypass is not seen at the point of use.** The rules endpoint does not report bypass actors, so "no bypass,
    admins included" rests on the nightly pin alone.
  - **Forged appended records.** The reader does not verify signatures, so anyone with write access could append a
    block-open record. That can only consume attempts (more EXHAUSTED trials), never un-consume one, so it fails
    closed. Since 2026-12-15 the branch also requires signed commits (owner decision, below), so GitHub refuses
    an unsigned one; a record signed by another key GitHub verifies is still accepted, and still fails closed.
  - ~~`GH_HOST`~~ closed 2026-12-15 (owner decision, below): the point-of-use read passes `--hostname github.com`.
- **Git failures never read as "not on main".** Ancestry that cannot be established refuses the block. It never
  reads as False, which would fail a passing attempt 1 and buy an attempt 2.
- **Envelope.** The markers and the ledger record carry `_format_version`. The markers also carry `mock: False` and
  an epoch `ts`, like the rows beside them.
- **`block_close` checked both ways.** `not_started` must equal exactly that run's planned-but-unopened attempts.
- **The fire file is guarded.** Outside B4 mode the harness refuses to write to, or `--resume`-prune, a B4 fire's
  file.
- **Fire ids** start `b4_`, matching the data-file name prereq 7 requires.

**Owed elsewhere, not folded** (Deferred because):
- **The evidence gate does not yet accept a fire file.** `_evidence_records.judge_row_file` and the verdict-data
  kind sets refuse the three marker kinds, and prereq 7's `COMPLETE_RULES` key (arm, scenario, trial) is not unique
  across two attempts. Until both change, no evidence entry can cite a fire file. This fails closed. Deferred
  because: `design-pass:`[prereq 7](../experiments/b4_exp37_floors_prereg.md#build-prerequisites-136-after-b2b3-each-src-item-through-its-own-three-lens-review)'s evidence-entry spec, which must name the marker kinds and key on
  (arm, scenario, trial, attempt). It is a gate change, so it gets its own design round.
- ~~**Protection for `b4-fire-ledger`**~~ done 2026-12-16 UTC: the owner created the branch (root
  `17d1bc2ff2a1ef7cc8ea02ce03575439f9ad801f`); the merge-train Claude session created the ruleset (id 29647176) on
  the owner's explicit instruction to it, under the owner's gh login. The nightly settings check pins it (design:
  [b4_ledger_protection_approach.md](b4_ledger_protection_approach.md), §As built).

**Owner decisions 2026-12-15, 18:52Z (the strict option on each; re-confirmed the same day):**
- **OB17: protect the ledger. TAKEN: option 1.** A ruleset on `b4-fire-ledger` blocks deletion and non-fast-forward
  pushes, for everyone, admins included, with no bypass actors. It is pinned in `scripts/repo_settings_expected.json`
  and drift-checked nightly, and the harness checks it live before each block's push (above). Without it, a force
  push could rewind the ledger and erase block-open records. The reader refuses a recreated branch, a merge and any
  in-place deletion or edit, and a box that read a later tip refuses a rewind. A fresh reader, though, accepts a
  rewind that keeps the root, so only the rule prevents that (§Residuals). Signatures show only who wrote a
  record. (The option text put to the owner also claimed the unforced fetch protected a box that had read the
  ledger before; the design pass showed it did not, and the reader was fixed as above. The choice of option 1 is
  unaffected.) The rejected options were the same rule with admin bypass, and no protection (which would leave
  "every opened attempt is counted" operator-attested).
- **OB17 follow-ups (owner, 2026-12-15, relayed by the merge-train session): the strict option on each.** (1) The
  ruleset also requires signed commits, and the harness's point-of-use check requires that rule too. (2) The
  harness's GitHub read is pinned to github.com (`_lint_git.gh_api(hostname=...)`).
- **OB18: a crashing sub-sim. TAKEN: strict.** It writes no close, so it is an untyped stop and its trial is EXHAUSTED
  (OB16). The rejected option was a typed `sim_failed` cause allowing the one re-run.

**Design statements (not deferrals).**
- **One block pushes at a time.** The push refuses if the ledger moved since the block's plan read it
  (`planned_tip`), and a push racing the other way is a non-fast-forward that git rejects and the unwind undoes. Two
  operators can therefore never both open the same attempt; the second is refused and re-plans.
- **Signatures.** The ledger's GPG signatures are provenance for a human reader; `read_ledger` does not verify
  them.

## Out of scope (stated in the prereg)

- **Venv contents.** No stamp binds them; the only binding is `assert_repo_interpreter`.
- **HF cache contents and revision drift between rows** (round 3, NIT 3). Only the loaded encoder's name and the
  absence of fallback are stamped.
- **Tampering with the row file after the harness writes it.** That would be editing committed data, which git and
  review catch, not this fence.
- **#1632 itself.**
- **The `--aut-stack` arms, the experiment id and arm list (prereq 6), and the evidence entry (prereq 7).**

## Privacy

Every recorded path is relative to `$WORKDIR` or to the repo root, and `HOME`/`XDG` are hermetic, so no username
or machine path is in a row or the pins. `PASSTHROUGH` values (`PATH`, `PYTHONPATH`, `HF_HOME`) go only to the
uncommitted local file; the row and the pins carry their hashes. No API-key name is
in `PASSTHROUGH`. The private-name scan still gates every commit of B4 data.
