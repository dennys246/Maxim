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
  `HF_HUB_OFFLINE=1`, plus the B4 arm variables. NOT `MAXIM_DISABLE_PEER_CONFIG` (code review, wire lens,
  BLOCKING): under it `_apply_lane_config_to_env` returns before copying `llm.n_ctx`/`llm.profile` from the pinned
  `config.json`, so the server would spawn at the tier's n_ctx. The hermetic XDG dir holds no `peer.yml`, and
  `MAXIM_ROLE=solo` outranks every role signal.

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
4. **A fire-free C prior per `(scenario, trial)`.** DEFERRED to the arm-list PR (prereq 6). The June loop still
   shares one prior across scenarios, so this PR cannot place it. The fence already fails every C row whose prior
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
| `argv_template_by_arm` | fence | `{arm: argv with "{goal}" / "{resume_session}" slots}` |
| `goal_sha256_by_scenario` | fence | `{scenario: sha256(goal)}` |
| `passthrough_env` | fence | `{name: sha256(value)}` for the PASSTHROUGH names |
| `fixed_env_sha256` | fence | `{name: sha256(value)}` for the fixed overrides and `MAXIM_SUPERVISOR_KILL_S` |
| `arm_env_sha256` | fence | `{arm: {name: sha256(value)}}` |
| `per_row_vars` | fence | `HOME`, `XDG_CONFIG_HOME`, `MAXIM_DATA_HOME`, `MAXIM_HARNESS_RUN_ID` |
| `config_files` | fence | `{"config.json": sha256, "profiles.yml": sha256}` |
| `config_env_files` | fence | the `channels.config.files` map expected (normally `{}`) |
| `llm_config` | fence | `{path, sha256}`, path repo-relative (the tracked `data/util/llm.json`) |
| `components` | fence | the `[{path, root, sha256}]` set |
| `tools_by_arm` | fence | `{arm: [qualified class]}` |
| `tools_without_backend` | fence | the classes allowed a `None` backend_kind |
| `semantic_models` | harness, fence | `{"encoder": name, "similarity": name}` (EC's `config.semantic_model`) |
| `served_identity` | fence | the served-file identity (file sha256, quant, n_ctx); never a path or URL |
| `binary_sha256` | fence | the `maxim` console script's sha256 |
| `interpreter_sha256` | fence | its shebang interpreter's sha256 |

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
- components: no root is `"cwd"`, each realpath lies under its root, and the set equals the pins;
- `config.llm_config`: exactly one distinct pair, and it equals the pin;
- `config.files`: each entry equals the pin for its variable;
- llm_endpoints: every entry has `identity_source == "local_file"` and `spawned_by_run is True` (B4 pins exclude the
  in-process branch). Its served-file identity equals the pin, and `cloud_allowed is False` on every role router.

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
