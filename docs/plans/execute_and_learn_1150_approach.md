# #1150 approach note: split `execute_and_learn`, and make it bio-free at import and callable without learners

**Status:** DRAFT 2026-12-17 (orchestrator line, fc); owner decisions Q1–Q4 taken 2026-12-18 (§6). The approach comes
before any code. Ownership: owner decision
2026-12-17 (the 1.3.7 plan's Q6): after S2 (#1990), #1150, then B2 (#1352). Target: B2 merged or in review at the
1.3.7 cut (2027-01-15).

## 1. What #1150 must deliver

The vehicle is #1150's split. The acceptance bar is B2's prerequisite 2 (#1352; baseline_floors.md §B2 "Dispatch").

1. **Split.** `runtime/tool_dispatch.py::execute_and_learn` (302 lines on `fb34a4b0d`; pinned under a `split_from`
   exception, and gated at 200 by `scripts/release_gates.json`'s 1.4.0 function ceiling) becomes three steps:
   - **dispatch** (`-> ExecResult`): execute; the write_file overwrite retry; the timeout-retry stash; cache
     invalidation.
   - **learn** (`learn(exec_result, ...)`): the one place credit is booked. It reads the side effects, calls
     `rec_outcome`, records the plan outcome and captures to the Hippocampus.
   - **after-effects:** events, the autonomy audit, the deliberation reset, the follow-up, the conversation turn
     (`_record_turn_after_effects`), `environment.step`, `store_raw` and `mark_failure`. They return data for the
     caller.

   The public seam stays ONE callable (`execute_and_learn`), so the three dispatchers still share it. The
   25-keyword signature and the length exception go.
2. **Import isolation.** In a fresh interpreter, `import maxim.runtime.tool_dispatch` loads no module from the
   packages that `LAYER_RULES["baselines"]` denies (baseline_floors.md §Guards): `memory`, `decisions`,
   `embodiment`, `harm`, `default_network`, `salience`, `imagination`, `integration`, `reactions` and
   `proprioception`. It also loads none from `time`.
3. **Callable without learners.** `execute_and_learn` runs with `nac`, `hippocampus`, `memory_hub` and `memory` set to
   `None`, as `maxim_all_off` passes them. Each stays a REQUIRED keyword with no default (`Any | None`), so forgetting
   one is still a `TypeError` (runtime-tools.md). `environment` is required non-`None`: every arm has a world. A `None`
   there today is swallowed as `environment.step_followup`, so the split makes it a loud `TypeError`. It raises nothing, swallows nothing, and still loads no bio module.
4. **Same behaviour on the full stack.** A side-effect digest from a characterization run is identical before and
   after the split.
5. **Folds:**
   - #1145: a raise after the credit books a second, negative outcome.
   - #1146: the write_file retry's learning side effects are never read.
   - Release-gate item `1288.tool_dispatch-conversation`: the conversation turn is chosen by `Tool.speech_params`,
     not by a list of names.

## 2. Measured state (`fb34a4b0d`, fresh interpreter, scratch HOME)

Importing `maxim.runtime.tool_dispatch` loads 71 `maxim` modules (counted without `maxim` itself, here and below, as baseline_floors.md counts them), and **32 of them come from bio packages**. They
arrive through exactly two edges:

| Edge | What it pulls | Why |
|---|---|---|
| E1. `tool_dispatch` → `maxim.decisions.causal_link` (`Valence as _V`, top level) | `decisions`, `decisions.nac` (the package `__init__` is eager), `decisions.causal_link` | `Valence` is used at run time: `_OUTCOME_TOKEN`, `_VALENCE_BY_NAME`, `_learn_valence` and the `is` comparisons in `record_outcome` |
| E2. `tool_dispatch` → `runtime.bio_integration` (`capture_loop_action`, `record_plan_outcome`) | 20 `memory` modules, 4 `integration`, 5 `time` (packages included) | Only `bio_integration`'s top-level `SessionTicket` (an annotation; the module has `from __future__ import annotations`) and `ExperienceClockStalled` (one `except`, in `_end_hub_session`) |

**Two more edges fire on the first CALL, even with `nac=None`** (E3 and E4). An import-only check misses them:

- E3. `record_outcome` runs `from maxim.decisions.nac import INTEROCEPTION_MODALITY, fold_legacy_cluster_id` on
  every call. That is by design: it validates the cluster keys before the fail-soft NAc block.
- E4. `record_outcome` runs `from maxim.embodiment.sensory_streams import AUDIO_TAG` on every call. That loads 3
  `embodiment` modules (the package `__init__` pulls `embodiment.sem`).
- E5. `_stash_timeout_retry` (a `_timeout_retry` action only) imports `maxim.agents.llm_worker` for
  `DEFAULT_LLM_CALL_TIMEOUT_S`, which loads 5 `time` modules. (Design pass, 2026-12-18.)

**None-tolerance today:**
- `nac` is checked against `None` (`record_outcome`'s NAc block and the energy cost).
- `hippocampus` is too (`capture_loop_action` returns early).
- `memory_hub` is too (`execute_and_learn` skips the plan outcome).
- **`memory` is NOT.** With `memory=None`, `memory.store_raw` raises `AttributeError`, which
  `log_swallowed_exception(operation="memory.store_raw")` swallows on every action. That is a swallow on each
  null-handle call, so criterion 3 fails today for `memory`.

## 3. Approach

**E1, `Valence`.** Move the enum to a leaf module outside the bio packages. `causal_link` re-exports it, so all 27
importing sites and every `is` comparison keep the same object. Check before moving:
- whether a persisted pickle names `maxim.decisions.causal_link.Valence`;
- if one does, the re-export keeps that name resolvable.

JSON persists `.value`. The new home is a leaf module under `maxim/utils/` (Q1, decided).

**E2, `bio_integration`.**
- Put `SessionTicket` under `TYPE_CHECKING`.
- Import `ExperienceClockStalled` inside `_end_hub_session`.

`bio_integration` then loads no bio module at import, and loads one only when a learner it was handed is used. This
also clears the same edge for `loop_setup` (→ `BioSession`), which baseline_floors.md §AST import guard names as the
second seam.

**E3, E4 and E5: constants and pure helpers to leaf modules.**
- One modality leaf (proposed `maxim/utils/modality.py`) takes `INTEROCEPTION_MODALITY` (whose duplicate,
  `embodiment.sensory_streams::INTEROCEPTION_TAG`, `test_modality_seam.py` pins equal; the duplicate goes),
  `AUDIO_TAG`, `fold_legacy_cluster_id`, `require_valid_modality_clusters` and `ModalityClusters`. The current homes
  re-export them.
- `DEFAULT_LLM_CALL_TIMEOUT_S` moves to a leaf, and `agents.llm_worker` re-exports it.
- `Valence` goes to `maxim/utils/valence.py`. Validation still runs on every call, so the review's "raise loudly before the sinks" ordering
  stays.
- `record_outcome` (363 lines, pinned) is touched, so touch-it-shrink-it applies. The import lines move to module
  level, and the extraction carries the edit.

**The split.** Characterization first:
- a side-effect digest of each of the three callers on a mocked executor, on a full stack and on null handles;
- the digest list comes from overdrive_refactor_candidates.md §B2: `llm_worker.record_outcome`,
  `context_pool.add_outcome` and the recent outcomes, NAc credit and cluster reward, the energy cost, the plan
  outcome, the autonomy audit, the conversation turn and `memory.store_raw`.

Then the move:
- **The capture keeps its place.** Today `environment.step` → `state.update` runs before `memory.store_raw` and
  `capture_loop_action`, and the capture snapshots `state` and consumes the pain intensity. So `learn` books credit
  (`rec_outcome` and the plan outcome). The Hippocampus capture stays after `environment.step`, in the order it has
  today. G3's digest also records the capture's `state_snapshot` and `salience_spike`, so any reorder shows up.
- `dispatch` returns a frozen `ExecResult`. It is in-process only and never persisted, so it gets the CC3 marker
  with its reason.
- `learn` takes it. The tool duration A3 reads stays inside `ExecResult`.
- after-effects return the follow-up and the turn.

Each piece is 200 lines or fewer, and **all of them stay in `tool_dispatch.py`**. Then the test patches of
`tool_dispatch.<name>` keep intercepting: `record_outcome`, `capture_loop_action`, `read_learning_side_effects`,
`_retry_write_file_overwrite`, `log_agentic` and `cap_gate_refusal`. `loop_setup.py::_bind_execute_and_learn` (the
`functools.partial`) changes with the signature. The tests that call `execute_and_learn(...)` directly are retargeted
in the same commit. The seam lets a host call `learn` later (Overdrive's "settle") without changing it.

**Null handles, the one real change.** `memory` becomes Optional, with an explicit `is not None` skip like
`memory_hub` (Q2).

What `nac=None` still books, which matters for B2's fallback clause ("the shared path books learning with null
handles"): the recent-outcomes list, the `context_pool` outcome and `llm_worker.record_outcome`. These are
prompt-visible history, which is scaffolding, not bio learning. The `maxim_all_off` arm measures scaffolding on
purpose (all-off − bare), so they stay. The owner confirmed this classification (Q3).

**Folds:**
- #1145, a single booking: `learn` runs once, and a raise in after-effects is logged as an after-effect failure,
  not booked as a second negative outcome. The `ExecutionOutcome` contract, which
  `loop_controller.handle_confirmation::_display_confirmed_outcome` and `loop_planning` read:
  - **dispatch raises:** `raised=True, success=False`, one negative booking (as today).
  - **`learn` raises after `rec_outcome`** (e.g. in `record_plan_outcome`): `raised=True` and `success` as
    dispatched; no second booking.
  - **an after-effect raises:** `raised=False` and `success` as dispatched; the failure is logged.
  - The after-effect handler is a new handler site. It uses the Stage-1 `log_swallowed_exception()` form, and the
    edited move gets a `scripts/swallow_moves.json` record.
- #1146: dispatch's retry returns the retry result, and `learn` reads that.
- Both change main-path credit, so each needs a ledger walk (T1-4, T1-6, T1-8, Exp 60/61/62) in its PR body, and
  the T1-4 re-run trigger is checked.
- `1288.tool_dispatch-conversation` rides on `_record_turn_after_effects`, so the release gate's `red_gate` (a strict
  xfail committed first) and its evidence land in the same PR.

## 4. Guards

- **G1.** A subprocess test (`sys.modules` after `import maxim.runtime.tool_dispatch`): no module from the §1.2
  package list. It is committed first as `xfail(strict=True)`, and it flips in the E1/E2 commit.
- **G2.** A subprocess test of `execute_and_learn` with `nac=hippocampus=memory_hub=memory=None` on a mocked
  executor, with `rec_outcome` bound to the real `record_outcome` exactly as `loop_setup` binds it (a mock skips E3 and
  E4). Two cases: an ordinary action, and a `_timeout_retry` action (E5). Both must leave no bio module in
  `sys.modules` and zero calls to a spied `tool_dispatch.log_swallowed_exception`. Strict red first; it flips with
  E3, E4 and Q2.
- **G3.** The digest characterization (criterion 4): green before the split, and identical after it. It builds on the
  existing drivers (`tests/unit/_execute_learn_driver.py`, `test_loop_setup_characterization.py`,
  `test_approved_path_characterization.py`), which already cover all three callers.
- **G4.** The length lint: `execute_and_learn`'s `split_from` exception is deleted; the release-gate ceiling entry
  for it is met; `record_outcome` shrinks.
- **G5.** Deletion probes, run in a scratch copy: re-adding the top-level `Valence` import must turn G1 red; dropping
  the `memory is not None` skip must turn G2 red; and removing #1145's single-booking guard must turn its test red.

## 5. Out of scope (named so the review can check the line)

- From overdrive_refactor_candidates.md §B2: the host-delayed settle; A6 (generate-vs-apply memory writes); OD-A16;
  and the A3 measured-duration port. They depend on #1361 S3a/S3b, and that list says "each item enters through its
  own issue".
- #1147: the agent-fallback path routed through the seam.
- `execute_parallel_actions`: the tracked side door.

## 6. Owner decisions (2026-12-18, relayed by the merge train; Q1–Q5 as recommended)

- **Q1. Where `Valence` lives:** a leaf module under `maxim/utils/`. `causal_link` re-exports it, so identity is kept.
- **Q2. `memory=None`:** Optional, with an explicit skip like `memory_hub`. The null-handle contract names every
  learner.
- **Q3. What null handles still write:** with `nac=None` the shared path keeps writing `recent_outcomes`, the
  `context_pool` outcome and `llm_worker.record_outcome`. They are classed as scaffolding, which all-off − bare
  measures on purpose. There is no fallback dispatcher, and runtime-tools.md is not amended.
- **Q4. B2's entry condition:** S2 (#1990) satisfies "the `start_simulation_mode` decomposition has landed", with
  one condition, because the entry condition exists to avoid collisions:
  - A B2 PR (this one included) must not touch `orchestrator.py` code that a later slice (S3–S5, wire_aut_late)
    still moves.
  - If one ever needs to, it waits behind that slice.
  - #1150 as scoped touches no `orchestrator.py` code: its files are `runtime/tool_dispatch.py`,
    `runtime/loop_setup.py`, `runtime/bio_integration.py`, `agents/llm_worker.py`, `decisions/causal_link.py`,
    `decisions/nac.py`, `embodiment/sensory_streams.py` and the new leaf modules. The design pass (2026-12-18)
    confirmed that `simulation/orchestrator.py` references none of the moved names.

- **Q5 (DECIDED 2026-12-18 by the owner, directly in the orchestrator session: option (a), the narrow exception for
  `runtime.tool_dispatch` and `runtime.executor` only; design-pass BLOCKER). How does the bare loop reach the seam?** B2's own plan contradicts
  itself:
  - baseline_floors.md §B2 and #1352 say "B2 takes no `runtime.*` or `agents.*` import", and
    `LAYER_RULES["baselines"]` denies `runtime` and `agents`.
  - The same §B2 "Dispatch" makes `runtime.tool_dispatch.execute_and_learn` the bare loop's preferred path.
  - After E1–E5, `tool_dispatch` loads 37 `maxim` modules and 0 bio ones. But it is still `runtime.*`, and it pulls in
    `runtime.executor`, `loop_state`, `loop_perception` and `loop_types`.
  - `maxim_all_off` goes through `bootstrap`, which loads `maxim.memory` anyway. So bio-free import matters only to
    `bare_llm`, and `bare_llm` is the one arm the layer rule bars from importing it.

  The options:
  - **(a) A named, narrow exception.** `LAYER_RULES["baselines"]` allows exactly `runtime.tool_dispatch` and
    `runtime.executor`. The real bio guard stays the subprocess `sys.modules` check (G1, G2, and B2's own one-turn
    check), which no exception can weaken. §Guards' "Not an allowlist entry" is written about the router's reach into
    `runtime`, so this amends it by name. RECOMMENDED: it keeps ONE dispatch path for every arm (the
    runtime-tools.md invariant), so dispatch is not a hidden difference between `bare_llm` and `maxim_all_off`.
  - **(b) Move the seam** (dispatch, learn and after-effects, plus the executor) out of `runtime/`. This is the
    strictest layering, but it is a large move. Every caller, `runtime-tools.md` and CLAUDE.md cite
    `runtime/executor.py` as the canonical dispatch site, and the 01-15 date does not hold.
  - **(c) A dispatcher that lacks the learners by signature** (the `book_machine_refusal` precedent), in `baselines/`.
    It re-opens Q3: two dispatch paths, and an arm parity test must show they execute identically.

  PR A's import isolation is worth doing under every option: `loop_setup` drops from 72 modules to 38, with 0 bio.
  Q5 decides only what B2 may import. **Where the decision lands:** B2's PR adds the exception to
  `LAYER_RULES["baselines"]`, amends baseline_floors.md §Guards ("Not an allowlist entry") by name, and adds the row
  to ARCHITECTURE.md §Layer Ownership. The subprocess `sys.modules` check stays the bio guard. #1150 does not edit
  `LAYER_RULES`.

Scope as proposed (§5, §7): PR A covers import isolation and null handles. PR B covers the split, #1145, #1146 and
`1288.tool_dispatch-conversation`. The Overdrive extras stay out. Both follow S2 in the merge train.

## 7. Review and order

- **Design pass done 2026-12-18** (Architecture + Wire integrity, a different reader): 1 BLOCKER (Q5), 6 SHOULD-FIX
  and 4 NIT. The SHOULD-FIX items and NITs 8–10 are folded above. NIT 11 (`hivemind/ingest.py::_VALID_VALENCES` and
  `executor.py`'s local `Valence` import point at the leaf) goes into PR A, since it is the same move.

- This note gets a design pass from a different reader before code: Architecture plus Wire integrity, with the
  producers and consumers of `Valence`, `bio_integration` and the three callers.
- Then the PRs:
  - PR A: E1–E4 + G1/G2 + Q2.
  - PR B: the split + G3/G4 + #1145/#1146 + 1288.
- Each PR gets a three-lens round, prepr, and a DRAFT.
- Neither enters the merge train before S2.
