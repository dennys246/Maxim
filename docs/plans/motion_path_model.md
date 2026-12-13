# #1499 motion-path model (approach note v8): no too-fast, wrongly-referenced or mid-path-unsafe command reaches a motor

Session S, 1.3.4 exit item (HIGH, hardware safety).

**Status: v8, final for the design phase.** It went through the v6 three-lens design review, the v7 delta round, and the v8 scoped rounds, all on 2026-10-29.
- All three scoped rounds returned BUILD AFTER FOLDS, with **no further design round owed**. Their folds are local and fail-closed: the abort token, `mark_accepted`, the `hardware` layer rule, `turn_around`'s ticket and the atomic bridge retire.
- The build starts with the red gates, and the code review gets a different reader on the abort fence.

The v7 delta round returned BUILD AFTER FOLDS on all three lenses. Its findings are folded in place (§11, second table). The owner decided the ABC question (O7).

The v6 review also returned BUILD AFTER FOLDS on all three lenses:
- **Executor:** one DO-NOT-BUILD (D1: the σ rule misses roll and pitch), plus S1 to S7.
- **Architecture:** one DO-NOT-BUILD (D1: refusals poison the learners in PR 1), plus S1 to S9.
- **Wire integrity:** findings 1 to 12.

Every finding is folded below. §11 maps each one to its home. The owner re-decided O3, O4 and O6 in light of the review (§1.2). v8 gets the scoped rounds the v7 delta asked for, each on the exact delta from v7:
- Executor, on the per-chunk re-check;
- Architecture, on the ticket and ABC seams;
- Wire, on D1 to D5. §12 lists the choices made in the folds themselves, for that round to check.

## 0. What #1496 already shipped (merged 2026-10-29, PR #1512; do not redesign)

- **Validators** in `hardware/controller.py`: `require_finite`, `require_duration` (range [0.1, 10] s), `floor_duration`, `clamp_finite` and `normalize_method`. `MotionTarget.__post_init__` and `PixelTarget.__post_init__` run them.
- **The Reachy last mile:** `hardware/reachy/controller.py::check_sdk_command`, run before every SDK motion call.
- **`maxim.exceptions.MotionRefused(kind)`**, kinds `non_finite | duration | method | range | invalid`.
- **Antennas** clamp to ±`ANTENNA_LIMIT_RAD` (90°, provisional) and always interpolate. `cartoon` is refused.
- **`scripts/lint_motion_safety.py`** bans the clamp idiom and raw SDK motion on any `…mini` handle chain.
- **`SyncResult`**, plus the motor worker's handling of `NON_FINITE` and of refusals.

## 1. Owner decisions

### 1.1 Carried (2026-10-26)

1. **Rate cap: 180°/s average** (amended by O2).
2. **A default or derived duration stretches; an explicit one that is too fast is refused.** The validator only refuses.
3. **Stash divergence is refused**, and the stash for that axis is forgotten.
4. **At the body limit, no turn:** the head does the rest. An explicit `turn_around` that cannot fit is refused with `kind="limit"`.
5. **`scripts/` is in the raw-SDK lint's scope**, with the live harnesses allow-listed by name.

### 1.2 New and re-decided (2026-10-29)

- **O1. Path rule.** A dispatch whose sampled path exceeds the neck-path limit (R5) is handled by its duration policy:
  - Default or derived duration: it is split into chunks, each run after the last completes.
  - Explicit duration: it is refused with `kind="path"`.
- **O2. Rate.** The average speed is at most 180°/s, and each method's peak, by its peak factor, is at most 340°/s.
- **O3 (re-decided).** The fresh readback is the daemon's public `GET /api/state/full`, a synchronous call answered with the daemon's own timestamp. The SDK's private events are not used.
- **O4 (re-decided).**
  - The motor enqueue returns a ticket. Tools learn the real outcome and the reason, and DN records on completion.
  - **No refusal kind feeds the gaze or bounds learners.** They see only completed moves and the existing IK-failure detection.
- **O5.** Extend the lint to `wake_up`, `goto_sleep`, `enable_wobbling`, `set_automatic_body_yaw`, `cancel_move` and `ReachyMini(`. Lifecycle motion goes through the controller.
  - The no-motion facade for `Selfy.mini` is a follow-up issue. Its reason is pymaxim-internal: media, audio and DoA reach the SDK through that handle. Pulse does NOT read `maxim.mini`.
- **O6 (re-decided).**
  - A configured `automatic_body_yaw: true` is a typed config error at connect, and nothing is constructed.
  - The controller asserts `set_automatic_body_yaw(False)` at connect, after `wake_up`, and on adopting a handle it did not build (pulse's app framework builds with the SDK default, `True`).
  - Every `ReachyMini(` passes the argument explicitly, enforced by the lint.
  - The single-client caveat is stated in §8.
- **O7 (2026-10-29). The ABC stays 1.x-compatible.**
  - `RobotController.goto_target` is annotated `-> bool | MotionOutcome`.
  - One normalizer, `as_outcome(result) -> MotionOutcome` in `hardware/controller.py`, turns a `bool` into an outcome with no reason (`kind=None`). Every consumer that reads a field goes through it.
  - Plugins, and the test fakes that return `bool`, keep working (docs/user/extension_api.md: "will not break in 1.x").
  - Recorded as an MP decision.
- **O8 (2026-10-29, owner; raised by pulse's antenna-range request). Maxim replaces the SDK's `wake_up` and `goto_sleep`.**
  - Each becomes the same sequence of steps the SDK runs (F11), and every step is one dispatch through the controller's clamped `goto_target`. So the antennas clamp to ±`ANTENNA_LIMIT_RAD`, and the head passes R1 to R5 like any other command.
  - The SDK sleep pose's ±3.05 rad antennas (F9) no longer reach a motor. They clamp to ±90° for now, then to the hand-measured range minus a margin. The margin and the clamp live in the controller, and pulse only shows what the controller allows.
  - Torque is unchanged: the SDK's sleep never disables the motors, and neither does ours. The sounds stay.
  - So no `src/` caller of the SDK's `wake_up`/`goto_sleep` remains, and the O5 lint allows none, the controller included.

## 2. SDK and daemon facts (reachy-mini 1.8.3; verified 2026-10-26 and 2026-10-29)

- **F1.** `look_at_image` → `look_at_world` → `goto_target(head, …)`, and the `body_yaw` default is `0.0`, so the body is sent to 0. This is live in `ReachyMiniController.look_at_pixel` and in Selfy's SDK look-at path.
- **F2.** With `body_yaw=None`, `GotoMove` holds the body at the daemon's present body.
- **F3.** `play_move` drops a move while another is running, and the client's task still reports completed.
- **F4.** The client's `goto_target` blocks for `duration + 1` s (`wait_for_task_completion`). If it times out (`TimeoutError`), the daemon may still be moving.
- **F5.** Body yaw and antennas interpolate in joint space.
- **F6.** The head interpolates on the world SO(3) geodesic: `linear_pose_interpolation`, via `as_rotvec`, the short way round. The method only re-times `s`; the path in s ∈ [0, 1] is the same for every allowed method.
  - **Verified with the SDK's own function (2026-10-29):**
    - center_vision from body 160°, relative 30°, to 0/0: the neck yaw passes 179.8°.
    - body −55.7° → 73.9°, relative 10.2° → 30° (σ = 149.6°), with roll −25.6° → 35.9° and pitch −34.5° → −29.3°: the neck yaw passes **179.7°**.
    - The same move with roll and pitch held: 30.0°.
  - So a σ threshold alone cannot be the rule.
- **F7.** `create_head_pose` is extrinsic "xyz" (Rz·Ry·Rx), so world = Rz(body)·R_rel.
- **F8. Peak factors:** `minimum_jerk` 1.875×, `ease_in_out` 2.0×, `linear` 1.0×.
- **F9.** The SDK sleep pose puts the antennas at ±3.05 rad and the head at pitch about 24°, z −44 mm, x −21 mm (`SLEEP_HEAD_POSE`). Neither the SDK nor the daemon declares antenna limits.
- **F10.** `ReachyMini(...)` defaults `automatic_body_yaw=True` and pushes it to the daemon in `__init__`.
  - The setting is daemon-global.
  - With it on, `AnalyticalKinematics.ik` uses `inverse_kinematics_safe`, which moves the body itself.
  - There is no client getter.
- **F11.** `wake_up` and `goto_sleep` call `goto_target` with the body default of 0. Their steps (`reachy_mini.py`, read 2026-10-29):
  - **`wake_up`:** `INIT_HEAD_POSE` with the antennas at `INIT_ANTENNAS_JOINT_POSITIONS` [−0.1745, 0.1745] over 2 s; `wake_up.wav`; a 20° roll over 0.2 s; back to `INIT_HEAD_POSE` over 0.2 s.
  - **`goto_sleep`:** if the WS joints are more than 0.2 (joint-space norm) from the initial joints, first `INIT_HEAD_POSE` with the INIT antennas over 1 s; `go_sleep.wav`; `SLEEP_HEAD_POSE` with `SLEEP_ANTENNAS_JOINT_POSITIONS` [−3.05, 3.05] over 2 s; a 2 s sleep. Torque stays on.
- **F12. Freshness.**
  - The WS client's pose and joint messages carry no timestamp, and a non-finite pose is dropped silently (the cache keeps the last good one).
  - `GET /api/state/full` returns `head_pose`, `body_yaw`, `antennas`, `control_mode` and `timestamp` (UTC).
    - The pose is the backend's last control-tick FK (`current_head_pose`), so it is at most one tick old. It is not computed when the request arrives.
    - With `use_pose_matrix=true` it returns the 4×4 matrix; the default is an `XYZRPYPose` built by an Euler round trip.
    - It needs no auth, and it is served on the same host and port as the WS. The REST DoA reader already uses it in tunnel mode.
    - `control_mode` is one of `enabled`, `disabled` or `gravity_compensation`. The mujoco backend always reports `enabled`.
    - **The shape varies by version**: `delivered_shift_block.py::daemon_body_yaw` searches nested dicts for `body_yaw`.
  - The WS `GetStateCmd` also carries `is_move_running`, but `send_command` has no response routing in the client.
  - `GET /api/move/running` lists only REST-started moves, so it is not usable to see a WS goto.
- **F13. Maxim's motor queue drops commands silently in four places:**
  - `_enqueue_motor` drops the oldest pending command (get-then-put);
  - its `queue.Full` branch drops the **new** one;
  - `connection.py`'s soft reconnect drains the queue with raw `get_nowait()`;
  - `MediaLoopMixin.live` teardown sets `_motor_queue = None` without draining.
- **F14. Raw lifecycle motion in `src/`:**
  - `agentic_runtime.py` enqueues the SDK's `mini.wake_up`;
  - `connection.py`'s soft reconnect calls `self._robot.wake_up()`;
  - the controller's `wake_up`/`goto_sleep` call the SDK's methods without re-centring.

## 3. The reference model

**R1. The reference for every check is a fresh daemon readback (O3); the stash fills unspecified head axes only.**
- **The read** (Wire D5; Architecture N2; Executor N2, N3).
  - `_fresh_readback()` calls `GET /api/state/full?use_pose_matrix=true&with_head_pose=true&with_body_yaw=true&with_antenna_positions=true&with_control_mode=true`. It goes to the host and port the controller connected to, through `maxim_http.fetch_url`: the existing pattern of `hardware/reachy/probe.py::probe_daemon` (which replaced `ReachyMiniController._daemon_status` in #1806 PR 0) and the REST DoA reader, so this adds no new endpoint registration.
    - It passes `address_policy="private"` and an explicit short `TimeoutPolicy` in which the pool, connect and read phases may each use the whole deadline (#1706). They first split it into thirds, which left the read about 33 ms under a 100 ms deadline, because `total_s` maps to httpx's pool wait, not the whole request.
    - The default goes through the shared `_external` endpoint (a pool of 10, `TimeoutPolicy.long()`), which the DoA polling and the web tools also use. Pool waits there would show up as spurious `reference` refusals (Wire scoped NIT).
  - **The parser is tolerant of the version** (the shape varies, F12). It accepts the 4×4 matrix at `head_pose` (or `head_pose.m`), and `body_yaw` at the top level or one level down. Anything else is a missing field.
  - **A contract test at the SDK floor and latest**, in the R2 reachy cell, runs against the real daemon app, so the parser is pinned to a real response.
  - **An explicit overall deadline.** `TimeoutPolicy` is per phase and httpx has no whole-request timeout, so the elapsed-time check after the read bounds the reference's age at a total deadline: 100 ms on the LAN, 300 ms in tunnel mode, both measured on the rig before release. There are no retries inside it.
  - A transport error, a non-200 status, a missing field, a non-finite value, or a `control_mode` other than `enabled` raises `MotionRefused(kind="reference")`.
  - At connect, one probe read validates the shape. On a mismatch the controller logs one ERROR naming the SDK version, and `maxim doctor` reports it.
- **What the readback supplies:** the body used to compose a head-only move (F2), the start of every rate delta (R4), and the start of every path check (R5).
- **What the stash keeps:** `_last_commanded` fills only the head axes the caller did not specify (roll, pitch, relative yaw). This is the H1 F1 ratchet rule, unchanged. The body stash is no longer used to compose a move; it is used only for the divergence check.
- **Divergence (decision 3).**
  - Compare on the retained axes only, plus the body when a body stash exists. Relative yaw is compared through R_rel.
  - Above `_STASH_DIVERGENCE_REFUSE_RAD` (5°, provisional; measured on the rig as end-of-move lag plus a margin), raise `reference` and forget that axis.
  - The observational `_DIVERGENCE_WARN_RAD` warning stays.
- **What the read proves.** It is a fresh daemon-side reading at the time of the request. It is not a guarantee that nothing moved in the milliseconds after it. The rate cap bounds how far the robot can move in that window.

**R2. An axis with no readable reference is refused.**
- The `current.get(…, 0.0)` fallbacks go, including `target_body = …get("body_yaw", 0.0)`.
- An impossible body or neck-relative value (beyond the limit plus 5°) is refused. World yaw is never dropped, since it legitimately reaches 225°.
- Antennas are checked for finiteness only (F9).
- `get_current_pose()`, the WS cache, stays for observation (sync, the divergence warning, DN) and no longer feeds a dispatch.

**R3. Frames.**
- Body and antenna deltas are raw joint differences (F5).
- Head comparisons use R_rel = Rz(−body)·R_world (a left multiply) and the geodesic angle between rotations.
- No Euler subtraction remains on any path. That covers the seed `current["yaw"] - current["body_yaw"]`, `_warn_commanded_vs_achieved`, and FocusOnSound's diagnostic subtraction.
- x, y and z are not rate-checked (§8). Lifecycle re-centres hold the readback's translation (5.3).

**R4. The rate check (O2).**
- `required = max(Δ) · max(1 / 180°/s, peak(method) / 340°/s)`, computed per chunk.
- The Δ terms are the body, the head geodesic in R_rel, and each antenna, all measured from the fresh readback.
- `"exact"` means a duration below `required` is refused (`rate`). `"at_least"` means duration = max(requested, required).
- **Under a split** (Executor N1; delta S2), the requested duration is divided across the chunks in proportion to each chunk's Δ. Each share is a derived value, so it is floored with `floor_duration` (0.1 s) before the chunk is resolved on its own.
  - Example: `turn_around`'s 5 s over a 300° body chunk and a 5° yaw chunk gives a yaw share of 0.08 s, which floors to 0.1 s and is not refused.
  - The lifecycle 2 s floor (5.3) applies to the whole re-centre and is shared the same way.
- Each chunk passes `require_duration`. Over 10 s is refused, never clamped.

**R5. The path rule (O1; Executor D1, S1).**
- **The measure is the neck twist about the body's z axis.** Take R_rel(s) = Rz(−body(s))·R_world(s), decompose it into swing and twist about z, and use the twist angle. Euler yaw is not used: Executor S1 showed it overshoots mid-path whenever roll and pitch both change, even with the twist held.
- **The check.** `neck_path_ok(start, target)` samples s ∈ [0, 1] at 32 points. It uses the SDK's own `linear_pose_interpolation` for the head and the joint-space line for the body: the same function the daemon runs, imported, not re-implemented.
  - It passes when the maximum |twist| along the path is at most max(|twist| at the start, |twist| at the target) + 10°, and never more than 90°.
  - 90° is far above the 65° neck plus the measured overshoot, and far below the 180° sweep.
  - The 10° and the 90° are fold-made choices (§12); the build records the overshoot the property sweep measures.
  - Cost: 32 slerps, well under a millisecond.
- **σ stays as a cheap pre-filter only.** σ = |Δbody + Δrel_yaw| > 150° always fails. σ ≤ 150° still runs the sampler, because of F6's 179.7° case.
- **The split order** (Executor-measured worst neck twist of about 65° for each stage):
  1. **Body chunks:** ⌈|Δbody| / 150°⌉ chunks, with roll, pitch **and** relative yaw all held at the start value;
  2. one **relative-yaw chunk**, with roll and pitch held;
  3. one **roll-and-pitch chunk**.

  Stages with zero change are skipped. **Every chunk is run through the sampler before anything is dispatched.** If any chunk fails, the whole move is refused with `path` before chunk 1 moves (fail-closed). A split is never started that cannot finish.
- **Re-check at every chunk (delta S1, fail-open closed).** Before chunk k > 1 is dispatched:
  1. take a fresh readback;
  2. require it to be within `_STASH_DIVERGENCE_REFUSE_RAD` (the rig-measured end-of-move lag plus a margin; provisionally 5°) of chunk k − 1's target on every moved axis;
  3. re-run `neck_path_ok` from that readback to chunk k's target.

  Either failure stops the move with `partial`. This catches a chunk the daemon dropped silently (F3) while the client reported it complete: without the check, the next chunk would run as a 300° body move.
- **`"exact"`.** A move that fails the sampler as one dispatch is refused with `path`, naming the measured twist.

## 4. Types and placement (Architecture N3, S4)

- **In `hardware/controller.py` (robot-agnostic):**
  - `MotionRefusalKind` gains `rate | reference | path | limit`.
  - `MotionTarget` and `PixelTarget` gain `duration_policy: Literal["exact", "at_least"] = "at_least"` (trailing, with a default; no positional constructor exists anywhere, per the Wire check).
  - **`MotionOutcome`**, a frozen dataclass that is never persisted or sent over a wire (CC3, stated in its docstring):
    - `ok: bool`
    - `kind: MotionRefusalKind | Literal["superseded", "cancelled", "partial", "error"] | None`
    - `reason: str`
    - `duration_s: float | None`
    - `chunks_planned: int`
    - `chunks_done: int`
    - `__bool__` returns `ok`.
  - **`as_outcome(result: bool | MotionOutcome) -> MotionOutcome`** (O7). A `bool` becomes `MotionOutcome(ok=result, kind=None if result else "error", reason="" if result else "the controller returned False", …)`. Every consumer that reads a field calls it: the tools, the motor worker, `motor_backend.execute`, Selfy and DN.
  - **`MotionTicket`** (Architecture delta S2) lives here, beside `MotionOutcome`, so `hardware/` never imports from `embodied_runtime/`. It is two `concurrent.futures.Future`s, `accepted` and `completed`, plus the pain event id (5.6).
  - **`current_motion_ticket`**, a `contextvars.ContextVar[MotionTicket | None]` (default `None`). The motor worker binds it around each callable with `token = var.set(t)` and calls `var.reset(token)` in `finally`, so a raising callable never leaves its ticket bound. The controller calls `mark_accepted()` through it when 5.1 steps 1 to 4 pass. With nothing bound (a synchronous caller or a plugin) that call does nothing, and the worker resolves `accepted` itself when the callable returns. So a plugin still resolves both stages.
  - **`MotionTicket.mark_accepted()` is the only way `accepted` resolves** (Architecture scoped S2). It does three things in order:
    1. runs the ticket's `on_accept` callable (Selfy stores the pain start there), and stores the event id it returns;
    2. resolves `accepted`;
    3. is idempotent: a second call does nothing.

    A raising `on_accept` is logged in the Stage-1 form (`log_swallowed_exception`) and `accepted` still resolves. No `Future.add_done_callback` carries logic, because those swallow exceptions. The worker's plugin fallback calls the same `mark_accepted()`. Since `on_accept` is a callable carried on the ticket, `hardware/` never imports `bridges/`.
  - **The layering is enforced, not assumed** (Architecture scoped S1). `utils/audit.py::LAYER_RULES` has no `"hardware"` key today. PR 1 adds `"hardware": {"must_not_import": ["embodied_runtime", "tools", "runtime", "agents", "planning"]}` (`hardware/` is clean against it today). The stale `conscience` → `embodied_runtime` naming in the other rules is a follow-up issue.
  - Any `-> bool` function that returns a controller result goes through `bool(...)` or `as_outcome(...)`. The mypy per-file ratchet flags an unwrapped one.
  - `ConfigurationError`'s subclass `InvalidConfigError` (it already exists in `maxim.exceptions`) is the O6 error.
- **One API, 1.x-compatible (Architecture S4; delta S1; Wire D1; O7).**
  - The ABC's `goto_target` is annotated `-> bool | MotionOutcome`. The Reachy and simulated controllers return `MotionOutcome`; plugins may keep returning `bool`. There is no second `dispatch()` API.
  - The ABC's `look_at_pixel`, `center_vision`, `wake_up` and `goto_sleep` get the same `bool | MotionOutcome` annotation, and their consumers go through `as_outcome` too (this resolves the §4 vs 5.3 disagreement).
  - The `hardware/registry.py` broadcasts keep their public `dict[str, bool]`, as `bool(as_outcome(r))`, so the registry's own contract does not move.
  - The docstrings in docs/user/extension_api.md and robot-setup.md say that a `MotionOutcome` is preferred and a `bool` is still accepted.
- **In `hardware/reachy/controller.py` (SDK-specific):**
  - the constants `MAX_RATE_AVG_DEG_S = 180`, `MAX_RATE_PEAK_DEG_S = 340`, `_PEAK_FACTOR`, `PATH_SIGMA_PREFILTER_DEG = 150`, `NECK_PATH_SLACK_DEG = 10` and `NECK_PATH_CEILING_DEG = 90`;
  - `_STASH_DIVERGENCE_REFUSE_RAD` and the fresh-read timeouts;
  - `resolve_duration(...)` and `neck_path_ok(...)`, which describe the SDK's interpolation.

## 5. Boundaries

**5.1 The controller dispatch** (`ReachyMiniController`). `_goto_target_locked` becomes phase helpers (Rule T, Architecture S8). It is 177 lines today, and these phases would put it over 200.

The phases run in this order:
1. `_fresh_readback`
2. `_check_divergence`
3. `_compose` (against the readback body and the stash-filled head axes)
4. `_plan_chunks` (R5 split plus sampler, all chunks checked before any moves)
5. for each chunk:
   - `_resolve_rate` (R4)
   - the last mile
   - the SDK `goto_target`
   - the stash write for that chunk
   - checking the abort event
6. return the `MotionOutcome`

Rules around the loop:
- **The abort token (Architecture S5; Executor scoped round).** A plain event cleared "at the start of each dispatch" is lost: `goto_sleep` sets it mid-split, the split stops and releases the lock, and the worker's next queued command (the `RLock` is not fair) takes the lock, clears the event and moves. `goto_sleep` then waits behind it and can time out, so motion continues after a stop and the robot never sleeps. Instead:
  - **A generation counter.** `request_abort()` increments `_abort_gen`. Each dispatch records the generation at its start and checks it between chunks: a change stops the move with `cancelled`, carrying `chunks_done`. Nothing but the stop/sleep path ever resets it, so a later dispatch cannot consume someone else's abort.
  - **A stop fence.** `goto_sleep`, `disconnect` and the runtime's stop path bump the generation **before** they try to take the lock (as built: `_stop`, which also sets the stop latch in the same locked step, MP9). The stop path also calls `MotorQueue.close()` first, so no queued command can be dispatched behind a stop.
  - **No timeout for the stop path.** The lifecycle and stop path wait for the lock without the 25 s timeout. The fence makes that wait bounded: at most the current chunk, ≤ 11 s.
- **Mid-split failure (Executor S4).** A chunk k > 1 can fail on a fresh read, a last mile or an SDK `TimeoutError`. Then:
  - The outcome is `partial`, with `chunks_done = k − 1`; the learners ignore it.
  - The stash describes the last completed chunk, because each chunk's stash write follows its own dispatch.
  - After an SDK `TimeoutError`, the controller refuses further dispatches with `reference` until the move is **settled** (delta N4; `is_move_running` cannot be read over REST, F12).
    - Settled means a fresh readback within 2° of the timed-out chunk's target on every moved axis, **or** readbacks stable within 0.5° over a full second, meaning the move ended somewhere else.
    - Two reads 100 ms apart are not enough: a slow minimum-jerk move near its ends moves less than 5°/s.
- **Gate 15, reworded:** a refusal before chunk 1 leaves the stash identical.

**5.2 `look_at`, both paths (F1; Executor N2).**
- The helper takes the fresh readback, then calls `self._mini.look_at_image(u, v, perform_movement=False)`. That call reads the WS cache's head pose for the camera ray itself (one more read, at most 20 ms older; stated, and the rate cap bounds the skew).
- R_rel is then taken against the fresh readback's body, and the result is dispatched as `MotionTarget(roll, pitch, head_yaw=rel_yaw, body_yaw=None, duration, duration_policy)` through 5.1, under the same lock hold.
- The body never moves. `ReachyMiniController.look_at_pixel` and Selfy's SDK look-at (`_enqueue_sdk_look_at`/`_checked_look_at`) both use this helper, and the raw `look_at_image` call leaves the allow-list.
- **Stated behaviour change:** look_at no longer recentres the body. `_maybe_turn_around` is covered by 5.8.

**5.3 Lifecycle motion (F11, F14; Executor S5, S6; Architecture N1).**
- **`wake_up` and `goto_sleep`, under `_motion_lock`:**
  - If |body| > 2° or |neck twist| > 2° on the fresh read, re-centre first through 5.1:
    - body to 0 and relative yaw to 0;
    - **holding the readback's roll, pitch and x/y/z translation**, so the head is never lifted out of the sleep pose. (The SDK moves translation along a straight world chord, so over a 150° body chunk a held x/y offset passes inside its arc mid-path: about 16 mm on a 21 mm offset, with z unaffected. Stated, mm-scale.) Today the controller always composes zero translation, and `MotionTarget` has no x/y/z (delta N1). So a controller-internal `_hold_translation` argument to the compose phase carries the readback's translation **in the body frame**: rotated with the body, as `move_head` does, so a world-held x/y does not slide sideways during a body re-centre. It is not a public `MotionTarget` field;
    - `"at_least"`, with a floor of 2 s;
    - split by R5 as needed.
  - Then run the composed lifecycle steps (O8): F11's steps, each one a controller dispatch with `body_yaw=0` and the antennas clamped. The body starts at 0, so they cannot sweep.
    - Sleep goes through `INIT_HEAD_POSE` first when the fresh read's head is more than 0.2 rad (rotation angle) from it. This is a pose-space stand-in for the SDK's joint-space test, because the REST read carries no head joints.
    - The sounds play through `self._mini.media.play_sound`, best-effort and logged; a failed sound fails no step.
    - The SDK's trailing 2 s sleep is dropped. The final-target check (§12 item 17) is the settle.
    - Any step's failed outcome stops the sequence and is the call's outcome.
  - With no fresh readback, or a refused re-centre, there are no lifecycle steps, and the call returns a failed outcome.
- **Torque off.** The daemon's `enable_motors` pins its targets to the present pose, and the pose is the forward kinematics of the present joints, so the read is valid (Executor-checked).
- **Torque-on race (delta S3).** The SDK's `enable_motors()` is a fire-and-forget WS `SetTorqueCmd`, so the next REST read can still say `control_mode: "disabled"`. `wake_up` therefore polls the REST `control_mode` until it reads `enabled`, bounded at 1 s, before the re-centre and the canned move. On timeout it reports the failure, with no motion. Without this, a cold boot (the daemon starts with `--no-wake-up-on-start`) would never wake.
- **The `enable_motors()` failure branch commands no motion** (Executor S6). It reports the failure and calls `disable_motors()`, best-effort and logged. The old safety `goto_sleep` there goes away.
- **Lifecycle antennas (O8; replaces v8's "canned antennas are exempt").** The sleep step's antennas are the SDK's ±3.05 rad clamped to ±`ANTENNA_LIMIT_RAD`. **Stated behaviour change:** asleep, the antennas rest at ±90°, not folded at ±175°, until the measured range replaces the provisional limit.
- **Raw callers move to the controller.** These are `agentic_runtime.py`'s `mini.wake_up` and `connection.py`'s soft-reconnect `wake_up`.
  - **Stated behaviour change:** a reconnect while the body is turned re-centres it (split, at most 4 chunks), and the abort event can interrupt that.
  - Selfy's sleep and wake paths go through the controller too.
- The torque-off "not enabled" message in Exp 53 is reworded to distinguish "refused" from "torque".

**5.4 `motion/movement.py` (Architecture S3; Executor S7).**
- When a controller is present, `move_head` and `move_antenna` **delegate** to the controller's dispatch. No second copy of R1 to R5 exists.
- The standalone path (scripts with no controller) calls the same phase helpers through one module function, `check_standalone_motion(mini, …)`. It still takes `motion_lock=` as a required keyword argument, so forgetting it is a `TypeError`.
- The IK-recovery `move_head` inside `motor_worker` goes through the controller.
- The ~18 `move_head(` callers in `src/`, `scripts/` and `tests/` are updated in the same PR; the review maps each one.
- `move_antenna`'s first move after sleep stretches under `"at_least"`, from the clamped target.

**5.5 Tools and Selfy (round-5 S4, S5; Wire 9).**
- **The explicit-duration key per tool:**

  | Tool | Key that means "explicit" |
  |---|---|
  | MoveTool, FocusOnSoundTool | `duration` in kwargs |
  | MaximCommandTool | `duration` in `kwargs["params"]` (what `_motion_number(params, …)` reads) |
  | TrackTool, NoveltyTrackTool | `duration_s` |

  When the key is present the policy is `"exact"`; otherwise it is `"at_least"`.
- **Other policies:**
  - `turn_around`'s hard-coded 5.0 is `"at_least"`.
  - **`goto_pose`'s pose-table duration is authored, not chosen by the model, so it is `"at_least"`.** Treating it as explicit would refuse authored poses.
- Selfy's `move`, `move_relative`, `turn_around`, `look_at_image`, `move_antenna`, `goto_pose` and `center_vision` gain `duration_policy=`.
- Derived durations are floored with `floor_duration` before a target is built (S5).
- The schemas drop their advertised duration defaults.
- **`media_loop.py::act`** waits for the ticket's `completed` (5.6) instead of sleeping the requested time. Today a stretched move overlaps the next one, which the latest-wins queue then drops.

**5.6 Outcomes (O4; Architecture S1, S2, S9; Executor S2, S3; Wire 1 to 5).**
- **A `MotorQueue` type owns the queue** (in `embodied_runtime/workers.py`). It is the CLAUDE.md "push silent no-ops into types" rule.
  - **Operations:** `put` (latest-wins), `clear`, `drain` and `close`. It resolves every ticket it removes:
    - a replaced command → `superseded`;
    - the `Full` case → `superseded`;
    - a command removed by `clear` or by the reconnect drain → `superseded`;
    - one still queued at `close` → `cancelled`.
  - **Raw queue access leaves** `connection.py`, `media_loop.py` and the tests. The `live()` teardown calls `close()`, which also takes the edits out of `MediaLoopMixin.live` (pinned at 425).
  - With no queue (the synchronous path), the call runs inline and returns an already-resolved ticket.
- **`MotionTicket` has two stages** (Architecture S2; Executor S3):
  - `accepted` resolves when the checks of 5.1 steps 1 to 4 pass and the first SDK call starts, or with the refusal.
  - `completed` resolves with the final `MotionOutcome`.
  - The worker calls `set_running_or_notify_cancel()` before it runs a callable, so a cancelled ticket never moves.
- **Tools wait on `accepted` only.** That is when the reason is known. The wait is at most 20 s (25 s before the PR 2a review: under the 25 s lock wait, so a cancel lands first), under `Tool.timeout` and `per_tool_timeout` (30 s).
  - A timeout cancels the ticket and returns "not started: the motor is busy", never success.
  - MoveTool and FocusOnSound call the controller synchronously on the tool thread. They get the outcome directly (through `as_outcome`), and no ticket is involved.
  - **Their lock wait is bounded (delta N5).** The controller acquires `_motion_lock` with `acquire(timeout=25)` on a dispatch that does not come from the motor thread. A timeout returns `MotionOutcome(ok=False, kind="cancelled", reason="motor busy")`, so the tool never runs past `per_tool_timeout`.
- **The motor worker** reads the callable's `MotionOutcome`:
  - **The success branch** (`record_gaze(success=True)` and `record_movement_outcome`) **runs only when `outcome.ok` and the move completed** (Wire 1; Architecture D1).
  - The generic-exception branch no longer feeds the learners.
  - Only the existing IK-failure detection reaches `record_gaze(success=False)` and the bounds learner, as today.
- **No refusal kind feeds a learner (O4).** That covers `rate`, `reference`, `path`, `limit`, `non_finite`, `duration`, `method`, `superseded`, `cancelled`, `partial` and `error`. It also covers DN's `spatial_map.record_movement` in `_record_movement_result` (Wire 5) and `gaze_manager.py::look_opposite`'s success-at-enqueue (Wire, table).
- **DN (Architecture S9; Wire 5).** DN never runs a callback on the motor thread. The ticket's `completed` posts the outcome to a DN-owned inbox, a `queue.SimpleQueue` drained on DN's own tick. That tick then updates:
  - `executed` and the stats;
  - `novelty_tracker.focus`;
  - `gaze_history.record_gaze`;
  - `_record_movement_result`;
  - `_publish_action`.

  No `concurrent.futures` callback carries logic that could raise, because exceptions in those callbacks are swallowed.
- **The pain bridge (Wire 2; delta D2).**
  - **The start is recorded when the move starts, not when it is queued.** Today Selfy calls `_record_pain_action_start` on DN's thread before the enqueue. So when A is moving and B is queued, B's start retires A, A's pain is booked against B, and the detector judges A's motion against B's target.
  - Now the ticket carries the start's arguments, and the motor thread records the start when `accepted` resolves. That records the start, sets the detector's target, and stores the returned event id on the ticket.
  - `record_action_complete(..., event_id=None)` keeps its keyword default (18 call sites in `test_pain_circuit_booking_1209.py`). Given an id, it completes that event only, so a superseded or stale completion can never book the move that replaced it. **Amended (owner, 2026-11-02, §16):** only the automatic turn completes; a queued move books no completion, as on `main`.
  - A ticket resolved `superseded` or `cancelled` before `accepted` never recorded a start, so it completes nothing.
  - **`_maybe_turn_around` (synchronous, on DN's or a tool's thread) binds a ticket around the turn** (Wire scoped S1). It sets `current_motion_ticket` around `turn_around`, with `on_accept` carrying its pain start. So the controller records the start inside `_motion_lock`, at the first chunk's `accepted`, after any in-flight motor-thread move has released the lock. Recording before the dispatch would bring D2 back: the turn waits behind move A and books A's pain against the turn. **Amended (2026-11-02, §16):** an explicit `turn_around` records no pain start, so it binds nothing.
  - **The bridge has two producer threads now, so retire-then-install is atomic** (Wire scoped S2). `bridges/pain_bridge.py::record_action_start` reads `_pending` for `_retire` outside `_pending_lock` today, so two concurrent starts can both retire the same old event, and the other new one is overwritten unretired (NAc's `discard_pending_event` never runs). The retire and the install move under one `_pending_lock` hold. The other `_pending` readers are unchanged.
- **The public Selfy methods that queue motion return the ticket.** These are `look_at_image`, `move`, `move_relative`, `goto_pose`, `center_vision`, `move_antenna` and `media_loop.act` (Wire NIT).
  - Their early returns return a resolved ticket: `ok` with zero chunks for a no-op (`move`'s no-change return), or `limit` for "unreachable" (`look_at_image`'s reachability return).
  - This is a public contract change, listed in §6.
- **`turn_around` is synchronous, so it returns a `MotionOutcome`, not a ticket** (delta D3). A ticket is never `False`, so the two identity checks would go silent on one. Both move to truthiness:
  - `tools/reachy.py` MaximCommandTool's `if turned is False:` becomes `if not turned:`;
  - `embodied_runtime/movement.py::_maybe_turn_around`'s `success=turned is not False` becomes `success=bool(turned)`.

  The refused or `limit` turn then reports failure to the model. **Amended (owner, 2026-11-02, §16):** it books failure only if it started; a turn that never started books nothing.

**5.7 `automatic_body_yaw` (O6).**
- The controller's `__init__` **keeps the `automatic_body_yaw` parameter** and raises `InvalidConfigError` when it is `True` (delta D4).
  - The parameter has to stay: `hardware/registry.py::connect_robot` filters config keys to the constructor's signature and drops the rest at DEBUG. Removing it would make a `robots.yaml` `automatic_body_yaw: true` silently ignored, not refused.
  - Its docstring says `True` is refused, and why.
  - No shipped YAML or doctor check sets it (Wire-checked).
- At connect, after `wake_up`, and in `adopt(sdk)` (embodied_device.md §2), the controller asserts `set_automatic_body_yaw(False)`. If that assertion raises, the controller refuses motion (`reference`) until an assertion succeeds.
- `scripts/reachy_streamer.py`, `audio_localization.py` (the `mini=None` branch), `live_common.py` (both constructions) and `live_1_smoke.py` (both) pass `False`. `live_1b_controller_smoke.py`'s raw `set_automatic_body_yaw` joins the allow-list with its reason.
- The note to pulse (M70) asks that the app framework's handle be built with `automatic_body_yaw=False`, or that pulse accept pymaxim's assertion on adopt.

**5.8 Turning at the body limit (decision 4; Wire 4).**
- `_maybe_turn_around` reads the body from the fresh readback. It returns None when the turn cannot fit, and look_at proceeds with the head clamped.
- An explicit `turn_around` that cannot fit raises `limit`, and the tool returns that reason. **`limit` feeds no learner** (O4): a body limit is not a head-yaw bound.

**5.9 Named callers.**
- `RobotController.center_vision` sends body 0 and head 0 under `"at_least"`, through R5.
- DN tracking passes its 0.15 s base as `requested` under `"at_least"`.
- `hardware/reachy/motor_backend.py::execute` (the orient affordance, Wire) reads the `MotionOutcome` and returns its reason instead of "rejected by controller" (Wire 11).
- **Provenance notes** go in the same PR (Wire 10):
  - `scripts/exp49/run_trials.py`: 0.3 s steps, checks the outcome; recorded in Exp 49's provenance.
  - `delivered_shift_block.py::recenter`: now splits from ±160°.
  - Exp 53's `goto_body_yaw`: now splits from ±160°.
  - `live_1b_controller_smoke.py`: checks its outcome.

## 6. Contracts this changes (for the delta round's Wire lens)

| Contract | Change | Producers and consumers |
|---|---|---|
| `RobotController.goto_target`, `look_at_pixel`, `center_vision`, `wake_up`, `goto_sleep` (ABC) | `bool` → `bool \| MotionOutcome`, read through `as_outcome` (O7); the registry broadcasts keep `dict[str, bool]` | plugins (`maxim.robots` entry points) and bool fakes stay valid; Reachy and simulated controllers, the registry broadcast, the tools, `motor_backend.execute`, Selfy, DN, scripts |
| the motor queue | raw `queue.Queue` → `MotorQueue` with tickets | `media_loop._enqueue_motor`/`_clear_motor_queue`/`live` teardown, `connection.py` reconnect, `workers.motor_worker`, `tests/unit/test_media_loop.py` |
| Selfy public queued-motion methods (+ `move_antenna`, `media_loop.act`) | `None`/`bool` → `MotionTicket`; `turn_around` → `MotionOutcome` (sync), with both identity checks moved to truthiness | the tools, DN `_dispatch_action_to_motor`, `gaze_manager.look_opposite`, `media_loop.act` |
| `MotionRefusalKind` | + `rate reference path limit` | DN's `network.py` handler, the tools, the worker. Nothing reads `.kind` today (Wire check) |
| `MotionTarget`/`PixelTarget` | + `duration_policy` | 18 constructors in src and scripts, 8 test files, all keyword-only |
| `move_head`/`move_antenna` | delegate to the controller; standalone needs `motion_lock=` | ~18 callers |
| `look_at` | the body no longer recentres | `_maybe_turn_around`, the experiments that read the body after look_at |
| `PainCircuitBridge` | start recorded on the motor thread at `accepted`; complete keyed by `event_id=None` keyword | Selfy, DN, `test_pain_circuit_booking_1209.py` (18 sites, default kept) |
| the `automatic_body_yaw` config | `True` is a config error | robots.yaml, the controller, the scripts, pulse's handle (note to pulse) |
| the retained-axes semantics | the body stash no longer composes | §7, embodiment.md §1, the CLAUDE.md Reachy invariant |

## 7. Tests and invariant text this design inverts (Executor S7; Wire 7)

**Shared fake.** One shared fake SDK and daemon fixture (`tests/unit/_reachy_fakes.py`, extending the one #1496 added) serves `GET /api/state/full` from its modelled state and models F1 to F3 and F11. Every Reachy test file moves to it. About 100 controller motion calls in `test_reachy_retained_axes.py`, `test_reachy_workspace_safety.py`, `test_reachy_head_frame.py`, `test_motion_finite_1496.py` and `test_reachy_connection_options.py` would otherwise refuse with `reference`.

**Inverted, each rewritten as a strict xfail in the red-gate commit, never deleted:**
- `test_reachy_retained_axes.py`:
  - `test_head_only_commands_use_last_commanded_body_for_composition` → the readback body composes;
  - `test_body_stash_unblocks_unreadable_pose` → refuses;
  - `test_stash_survives_unreadable_pose_after_first_command` → refuses, and the stash survives;
  - `test_look_at_pixel_keeps_body_stash` → rewritten per 5.2;
  - `test_look_at_pixel_clears_head_axes`;
  - `TestAutomaticBodyYawMode::test_body_is_never_stashed` and `::test_head_only_composes_against_readback_body` → a config error (O6);
  - `TestLifecycleClearWiring` wake/sleep → re-centre per 5.3.
- `test_reachy_workspace_safety.py::test_body_read_failure_falls_back_to_zero` → refuses.
- `test_motion_finite_1496.py::test_a_failed_pose_read_counts_as_missing_not_refused` → refuses.
- `test_move_head_without_controller_still_dispatches`, and `test_workers_recovery_recenter_is_body_relative` → standalone with `motion_lock=`, and recovery through the controller.
- `test_agentic_runtime.py` (wake through the controller), and the `test_media_loop.py` enqueue tests (`MotorQueue`).
- **The 43 `... is True` assertions on controller motion calls** in the Reachy tests (delta D3). Each becomes a truthiness assert, or reads `.ok`.
- `test_reachy_connection_options.py`: constructing with `True` now raises `InvalidConfigError`, and the old-SDK `AttributeError` case is rewritten (delta D4).
- **The test stubs where `_enqueue_motor` returns `None`** (test_movement.py, test_agentic_runtime.py, test_motion_finite_1496.py, test_reachy_workspace_safety.py), and test_sem_motor_binding.py's assert that `_clear_motor_queue` is called (Wire NIT), move to `MotorQueue`.
- **The bool-returning fakes stay as they are** (test_sem_motor_binding.py, test_focus_on_sound.py, test_multi_robot_extensibility.py::_Minimal, test_robots_yaml_connect_config.py::_RecordingController, test_move_tool_gaze.py). Through `as_outcome` they are O7's compatibility proof.

**Text.** The `docs/agents/embodiment.md` §1 and CLAUDE.md wording "composed onto the last COMMANDED body" is rewritten to R1, in the red-gate commit. So are two more embodiment.md §1 stubs (Architecture delta N3):
- `reachy-motion-dispatch-safety`: "the only other sanctioned SDK primitives", "readback seeds an axis exactly once" and `note_external_head_motion`;
- the #1496 stub's "a stale pose cache is #1499's". The CLAUDE.md Reachy invariant keeps its two hard rules, gains the reference and path rules, and cites its regression guards.

## 8. Stated out of scope and assumptions

- **Single client.** Moves, the drop rule (F3) and `automatic_body_yaw` are daemon-global. Another client can bypass or undo everything here: a LAN script on `0.0.0.0:8000`, a second Maxim, or pulse's app handle before pymaxim's assertion on adopt. That belongs to the embodied-device plan (one owner per device).
- **x, y and z translation rates** are not checked, except that lifecycle re-centres hold the readback's translation.
- **Raw harness motion stays allow-listed and bypasses rate and path** (stated, Wire 10): `scripts/orient_backbone/live_common.py::goto_body_yaw`, used by `doa_sweep`, `doa_settle`, `live_2_reactive` and `yaw_verify` at 0.5 to 0.6 s for any angle.
- **The `Selfy.mini` facade** is a follow-up issue (O5), filed with PR 3 as #1591.
- **The daemon's IK NaN behaviour** is not counted.

## 9. Red gates (strict xfail, written first; each drives the real path against the shared fake)

1. **Path sampler (R5).** A table plus a seeded property sweep over legal starts and targets with roll and pitch moving. It includes:
   - F6's 179.7° case;
   - center_vision from 160°/30°;
   - wake from body 150°;
   - `turn_around(170)`.

   Every dispatched chunk keeps the sampled twist within the R5 bound (the sampler uses the SDK's `linear_pose_interpolation`). The same moves under `"exact"` are refused with `path`, and no chunk is dispatched when any planned chunk fails.
2. **Rate.**
   - 160° in 0.5 s, `"exact"` → `rate`;
   - `"at_least"` → at least 0.889 s for minimum_jerk;
   - `ease_in_out` → at least 0.941 s;
   - 30° in 0.3 s passes;
   - DN 40° from 0.15 s → at least 0.222 s;
   - `turn_around` 5 s over a split is shared out, not multiplied.
3. **Fresh read (O3).** The fake REST answers 500, times out, omits `body_yaw`, returns NaN, or reports torque off → each is `reference` with no SDK motion call.
4. **Divergence.**
   - Stash body 150°, readback 0° → `reference`; the stash is forgotten and the next move succeeds.
   - A diverged roll stash refuses only when roll is retained.
5. **No reference.** A missing `body_yaw` → refused. A world yaw of 200° is not dropped.
6. **Wrap.** World 170°, body 160°, target world 175° → passes, with a relative command near 15°.
7. **look_at.** Body 1.0 rad → no body command, on both paths.
8. **Lifecycle.**
   - Body 150° → re-centre chunks hold the readback's translation and last at least 2 s; the lifecycle steps see body 0.
   - Neither `wake_up` nor `goto_sleep` calls the SDK's `wake_up`/`goto_sleep` (O8). Every antenna value they dispatch lies within ±`ANTENNA_LIMIT_RAD`, and sleep's last step is `SLEEP_HEAD_POSE` with the antennas at ±`ANTENNA_LIMIT_RAD`.
   - Sleep from a head already at `INIT_HEAD_POSE` skips the INIT step; from the sleep pose, wake runs all three head steps.
   - Asleep at body 0 → no re-centre.
   - `enable_motors` raising → no motion.
   - Reconnect and the agentic wake go through the controller.
9. **Auto yaw.** `automatic_body_yaw=True` → `InvalidConfigError` at construction, including through `registry.connect_robot` from a `robots.yaml` (not silently filtered). `set_automatic_body_yaw(False)` is asserted at connect, after wake and on adopt. A planted `ReachyMini()` without the argument fails the lint.
10. **Queue.** Each of the following resolves its ticket and never leaves one pending:
    - replaced → `superseded`;
    - `Full` → `superseded`;
    - `clear` → `superseded`;
    - the reconnect drain → `superseded`;
    - close → `cancelled`.
11. **Two-stage ticket.**
    - A refused move's reason reaches MaximCommandTool within the tool's wait (20 s since the PR 2a review).
    - A busy motor beyond the tool's wait → "not started"; the ticket is cancelled and never moves.
    - MoveTool and FocusOnSound get the outcome synchronously.
12. **Learners.**
    - **PR 1:** a refused or partial move, and any non-ok outcome, never reaches the motor worker's `record_gaze(success=True)`, `record_movement_outcome` or `_contract_bound`. The bounds file is unchanged after a burst of refusals.
    - **PR 2** (Architecture delta S3): DN's `spatial_map.record_movement` and `executed` follow the outcome. Until PR 2, DN's success-at-enqueue stays as it is on `main`. That inflates reachability but never contracts a bound.
13. **DN.** The outcome is applied on DN's tick, not on the motor thread (a thread-identity assert). A raising DN handler is logged, not swallowed.
14. **Pain bridge.** While A moves, B is queued, and B's start is not recorded until B is accepted, so A's pain is booked against A. A's completion does not complete B. A ticket superseded before `accepted` completes nothing.
    - **Turn variant:** a `turn_around` issued while A moves records its start only after A releases the lock.
    - **A raising `on_accept`** is logged, and `accepted` still resolves.
    - **Two threads** starting concurrently retire each old event exactly once, with no leaked pending event.
15. **Stash.** A refusal before chunk 1 leaves `_last_commanded` identical. A `partial` stash equals the last completed chunk.
16. **Abort.** `goto_sleep` during a split → `cancelled`, with `chunks_done < chunks_planned`, and no chunk after the abort. **A queued command behind a stop is never dispatched**, and `goto_sleep` runs after the split stops, never "motor busy" (an unfair-lock race, forced in the test).
17. **Timeout.** An SDK `TimeoutError` at chunk 2 → `partial`, and further dispatches are refused until settled.
18. **Delegation.** `move_head` with a controller calls the controller's dispatch. The standalone `move_head` without `motion_lock=` raises `TypeError`.
19. **Lint (O5).** Planted `mini.wake_up()`, `m = self._mini; m.goto_sleep()`, `getattr(mini, "enable_wobbling")`, `set_automatic_body_yaw`, `cancel_move`, `mini.client.send_command` and `send_task_request` outside the allow-list are each caught (Executor N6).
20. **Plugin compatibility (O7).** A bool-only plugin controller driven through the tools, the motor worker and `motor_backend.execute`: no `AttributeError`, and False reads as `kind="error"`.
21. **The ticket seam.** With `current_motion_ticket` bound, the controller resolves `accepted` before the SDK call. With it unbound (a plugin), the worker resolves both stages. `hardware/` imports nothing from `embodied_runtime/` (pinned by the architecture audit).
22. **Per-chunk re-check (delta S1).** The fake daemon drops chunk 1 silently and reports it completed. Chunk 2 is never dispatched, and the outcome is `partial` with `chunks_done=1`.
23. **Torque-on race (delta S3).** The fake reports `disabled` for 300 ms after `enable_motors()`: `wake_up` waits and wakes. For 1.5 s: `wake_up` fails with no motion.
24. **REST read.** A contract test against the real daemon app at the SDK floor and latest (R2 reachy cell) pins the parser. Shape variants (a nested `body_yaw`, the `head_pose.m` matrix) parse. An unknown shape → `reference`, plus one ERROR at connect naming the SDK version.
25. **Synchronous lock bound (delta N5).** A tool-thread dispatch behind a 30 s in-flight move returns "motor busy" within 25 s.
26. **Turn identity (delta D3).** A refused `turn_around` reaches the model as an error. A turn that started and failed books failure; one that never started books nothing (§16).

**Deletion probes after the build.** Remove each of: R1 to R5, the REST read, the sampler, the split pre-check, the auto-yaw error, the `MotorQueue` resolutions, the learner gate, the inbox and the event-id pairing. Each must turn its gate red.

## 10. Rule T and function lengths (Architecture S8)

| Function | Lines today | Plan |
|---|---|---|
| `ReachyMiniController._goto_target_locked` | 177 | phase helpers (5.1); it shrinks |
| `workers.motor_worker` | 188 | outcome handling and the learner gate move to `_apply_outcome(...)` |
| `FocusOnSoundTool.execute` | 199 | the outcome read goes into `_aim` |
| `Selfy.turn_around` | 189 | the ticket and policy plumbing go into a helper |
| `Selfy.move` | 173 | the ticket and policy plumbing go into a helper |
| `MediaLoopMixin.live` | pinned 425 | teardown becomes `MotorQueue.close()`; it shrinks |
| `_stop_agentic_runtime` | pinned 207 | the abort-event set is extracted |
| `Maxim.__init__` | pinned 312 | untouched, or the touch is extracted |
| `ReachyMiniController.connect` | 162 | gains the O6 assertion and the shape probe; it has headroom, and is listed so it stays under 200 |

Every pinned function the build edits must shrink by at least the lines touched. The lint's numbers are checked at the red-gate commit and at the end.

## 11. Cross-reference: the v6 review → where each finding lives

| Finding | Home |
|---|---|
| Executor D1 (σ misses roll and pitch) | R5 sampler + split order, F6, gate 1 |
| Executor S1 (Euler measure) | R5 twist measure, §12 |
| Executor S2 / Architecture S1 / Wire 3 (orphaned futures) | 5.6 `MotorQueue`, gate 10 |
| Executor S3 / Architecture S2 (wait too long, timeout is not cancel) | 5.6 two-stage ticket, gate 11 |
| Executor S4 (mid-split failure) | 5.1, gates 15 and 17 |
| Executor S5 (re-centre from the sleep pose) | 5.3, gate 8 |
| Executor S6 (no motion when `enable_motors` fails) | 5.3, gate 8 |
| Executor S7 / Wire 7 (inverted tests) | §7 |
| Executor N1 (requested under a split) | R4 |
| Executor N2 (two reads in look_at) | 5.2 |
| Executor N3 (liveness, not recency) | O3 re-decided (REST), R1 |
| Executor N4 | no finding |
| Executor N5 / Architecture S9 / Wire 5 (DN off its thread) | 5.6 DN inbox, gate 13 |
| Executor N6 (`send_command`) | gate 19 |
| Architecture D1 / Wire 1 (learner poisoning in PR 1) | 5.6, gate 12, §13 (PR 1 carries it) |
| Architecture S3 (two copies of the gate) | 5.4 delegation, gate 18 |
| Architecture S4 / Wire 8 (two APIs; ABC) | §4 one API |
| Architecture S5 (lock held 41 s, no abort) | 5.1 abort event, gate 16 |
| Architecture S6 (private SDK state) | O3 re-decided (REST) |
| Architecture S7 (the option name lies) | O6 re-decided, 5.7, gate 9 |
| Architecture S8 (Rule T) | §10 |
| Architecture N1 (reconnect re-centre) | 5.3 |
| Architecture N2 (decisions) | §13: DECISIONS.md MP1 onward |
| Architecture N3 (placement) | §4 |
| Wire 2 (pain bridge) | 5.6, gate 14 |
| Wire 4 (`limit` has no route) | O4 re-decided, 5.8 |
| Wire 6 (pulse) | O5 reason corrected, O6, 5.7, the note to pulse |
| Wire 9 (`params`, `goto_pose`, `act`) | 5.5 |
| Wire 10 (harnesses) | §8, 5.9 |
| Wire 11 (motor_backend's reason) | 5.9 |
| Wire 12 (lock during reconnect) | 5.1 abort event, 5.3 |
| Wire table (missed sites) | 5.3, 5.5, 5.6, §6 |

**The v7 delta round → where each finding lives**

| Finding | Home |
|---|---|
| Executor delta S1 (re-check per chunk; fail-open) | R5 re-check, gate 22 |
| Executor delta S2 (the share falls below 0.1 s) | R4 split shares |
| Executor delta S3 (torque-on race) | 5.3, gate 23 |
| Executor delta N1 (no translation hold) | 5.3 `_hold_translation` (body frame) |
| Executor delta N2 (pose matrix; FK tick) | R1 read, F12 |
| Executor delta N3 (REST details; overall deadline) | R1 read, F12 |
| Executor delta N4 (settled) | 5.1 |
| Executor delta N5 (sync lock unbounded) | 5.6, gate 25 |
| Architecture delta S1 / Wire D1 (the ABC is a 1.x surface) | O7, §4, gate 20 |
| Architecture delta S2 (the `accepted` seam) | §4 `MotionTicket` + `current_motion_ticket`, gate 21 |
| Architecture delta S3 (gate 12 vs PR shape) | gate 12 split, §13 |
| Architecture delta N1 (`InvalidConfigError`) | §4, 5.7 |
| Architecture delta N2 (REST endpoint) | R1 read (existing `fetch_url` pattern) |
| Architecture delta N3 (embodiment.md stubs) | §7 Text |
| Architecture delta N4 (`connect` length) | §10 |
| Wire D2 (the pain start is recorded at enqueue) | 5.6 pain bridge |
| Wire D3 (identity checks on `turn_around`) | 5.6, §7, gate 26 |
| Wire D4 (the registry drops unknown keys) | 5.7, §7 |
| Wire D5 (the REST shape varies) | R1 read, gate 24 |
| Wire NITs (`move_antenna`/`act`; test stubs) | 5.6, §7 |

## 12. Choices made in these folds (for the delta round to check)

These were not put to the owner as separate questions. Each is the fail-closed or established-precedent option:
1. **The R5 measure and bounds:** twist about body z; endpoint maximum + 10°, never over 90°; 32 samples.
   - **Measured 2026-10-29** with the SDK's `linear_pose_interpolation`, 4,000 random moves per stage, legal starts and targets:
     - each split stage (body / relative yaw / roll and pitch) shows **0.00°** of excess over its endpoints (path maximum 59° to 60°);
     - F6's 179.7° case shows **135°** of excess (path twist 174.7°), so it is caught with a wide margin.
   - **The twist is a sweep detector, not the neck joint limit.** With roll and pitch non-zero it reads below the commanded relative yaw. The ±65° neck limit stays enforced at the endpoints by the existing clamp.
2. **The split order**: body, then relative yaw, then roll and pitch, as the Executor measured. The whole move is refused if any planned chunk fails.
3. **The fresh-read timeouts:** 100 ms LAN, 300 ms tunnel, measured on the rig before release. `control_mode` must be enabled.
4. **"Settled" after an SDK timeout:** two reads 100 ms apart within 0.5°.
5. **The tool wait:** at most 20 s (PR 2a review; was 25 s), on `accepted`. A timeout cancels the ticket, which holds until `accepted`.
6. **One API** (`goto_target -> MotionOutcome`, truthy iff ok), following the `SyncResult` precedent.
7. **The lifecycle re-centre:** 2° deadband, 2 s floor, translation held. (O8 replaced "canned sleep antennas are exempt": the lifecycle steps are composed and clamped. The 0.2 rad pose-space INIT test and dropping the SDK's trailing 2 s sleep are choices for the delta round.)
8. **The `enable_motors` failure:** no motion, `disable_motors()` best-effort.
9. **Selfy's early returns:** `ok`/0 chunks for a no-op; `limit` for "unreachable".
10. **The per-chunk re-check tolerance:** `_STASH_DIVERGENCE_REFUSE_RAD` (one rig-measured constant, provisionally 5°).
17. **The final-target check:** one fresh read after the last chunk (and after every single dispatch). It is within the same tolerance, or the outcome is `partial`, not ok.
18. **Settled is cleared by a reconnect.**
11. **Settled:** within 2° of the timed-out target, or stable within 0.5° for 1 s.
12. **The torque-on poll:** bounded at 1 s.
13. **The synchronous lock wait:** 25 s, then "motor busy".
14. **The registry broadcasts keep `dict[str, bool]`.**
15. **The REST parser accepts the two known shape variants**; anything else refuses.
16. **A bool `False` from a plugin maps to `kind="error"`.**

## 13. PR shape (revised, Architecture D1)

1. **PR 1, the controller and safety:**
   - R1 to R5, the REST read, look_at and lifecycle;
   - the auto-yaw config error;
   - the one-API `MotionOutcome`;
   - **the motor worker's learner gate** (the success branch only on ok), which makes PR 1 safe to land alone;
   - the §7 rewrites;
   - DECISIONS.md MP1 onward for O1 to O7 (O7 records that the ABC's return type was widened, not replaced).

   PR 1 alone removes the live sweep and cannot poison the learners.
2. **PR 2, outcomes:** `MotorQueue`, the two-stage ticket, the tools, the DN inbox, the pain-bridge event ids and `media_loop.act`. Until it lands, a queued refusal is logged and ignored by the learners, but the model still hears "queued" as success, which is the state on `main` today.
3. **PR 3, the lint extension**, plus the facade follow-up issue (#1591). Pulse's robot report (2026-11-01) adds to it:
   `src/tests/basic_move.sh` builds `ReachyMini(...)` without `automatic_body_yaw=False`, and since the setting is
   daemon-wide, running it turns auto-yaw back on for every client. It gets `False`, and the lint checks that
   every `ReachyMini(` in `src/` and `scripts/` passes `automatic_body_yaw=False`. **Owner, 2026-11-01 (pulse's
   rule, replacing an earlier per-dispatch answer):** the controller re-asserts `set_automatic_body_yaw(False)` on
   adopt, after every SDK reconnect, and under the motion lock before each discrete (goto-style) move, but not on the
   10 Hz look-at tracking stream; a failed call refuses `reference`. The setting has no getter and only a second SDK
   client connecting mid-session can turn it back on (Pollen's daemon runs one app at a time, and dashboard moves go
   through the daemon's HTTP routes, which do not send it); per-dispatch would cost about 10 SDK calls/s on the CM4.
   Auto-yaw acts past 65° of head-to-body yaw and our clamp is exactly ±65°, so tracking can reach that threshold:
   the hardware body-yaw test covers it. This amends O6 and lands in PR 3.

   **#1563: moved out of 1.3.4 as an upstream residual (owner, 2026-11-03).** The daemon's IK composes the head
   against its body *target*, while the controller's clamp is checked against the *present* body. The SDK 1.8.3
   source (the robot's version) narrows the issue. A head-only goto with `body_yaw=None` does not keep the old
   target: `GotoMove` replaces `None` with the daemon's present body and sets the target to it on every tick (F2).
   What remains is inside the daemon. Each 100 Hz move tick, and each `set_target` frame, stores the head target
   and then the body target in two separate, unlocked assignments on the daemon's asyncio thread. The IK runs on
   its own 50 Hz control thread (`robot/backend.py::_update`), so a thread switch that lands between the two
   stores solves the IK once for the new head against the previous body target. The motors hold that solution
   until the next control tick, at most 20 ms.

   During any body move this already pairs the head with a body target up to about 3.4° stale (the 340°/s peak
   rate cap ÷ 100 Hz). A goto's first tick is the same window, offset by the previous move's arrival error: at
   most 5° (the final readback's tolerance), and typically about 1°. Three client-side mechanisms were built and
   reviewed on 2026-11-03, and each failed one layer down:
   1. Refusing when the served `target_body_yaw` disagreed with the body. 1.8.3's `FullState` response model drops
      that field, so the check refused every move.
   2. Tracking the target Maxim's own gotos left and refusing a head past the clamp from it. It locked the robot
      out, sleep included, or failed open.
   3. Re-pinning both targets to the present pose with `set_target`. The daemon applies that frame with the same
      two stores, so it moved the window instead of closing it.

   No client write can close a window inside the daemon's own assignment order, so the controller carries no
   #1563 code. `tests/unit/test_reachy_sdk_contract_1499.py` pins the route's real keys and checks the fakes
   against them; it goes red when an SDK starts serving `target_body_yaw`. The upstream ask goes to Pollen via
   pulse: store the head and body targets atomically (one assignment, or a lock the control loop also takes), and
   serve `target_body_yaw` in `FullState`. #1563 stays open, labelled upstream, out of the 1.3.4 cut.

#1499 closes on PR 3. 1.3.4 does not publish until all three have merged (exit item; met: all three merged, #1499 closed).

**The hardware check names its first head-motion run as the body-yaw test** (pulse, 2026-11-01). Pulse's robot
install (app 0.4.6, pymaxim 1.3.3) verified that the SDK opens with `automatic_body_yaw=False`. But nothing has moved
the head through pymaxim on the robot yet: `MaximHandle` gets the body only, and the robot reaches pymaxim only
through the speaker sink. So the first head-motion run after the controller and robot handoff ship is where a body
that turns on its own (auto-yaw re-enabled by another client) would show. Pulse's watcher reads
`GET :8000/api/state/full` (it is not an SDK client, so it cannot flip the setting), samples at 5 Hz and reports the
largest head-to-body yaw reached. The watcher asks for `target_body_yaw`, but 1.8.3 never serves it (#1563 above).
So its "told" column reads 0, and its gap is the body's yaw itself. In a head-only run that starts at body 0, that
is exactly the auto-yaw symptom. **Pass:** the hold gap is ≤ ~2° in a run that reached ≥ 55° relative. A run that
never reached 55° is INCONCLUSIVE. In the app run, a body turn the app makes on purpose during a hold would read as
a gap too, so a FAIL there needs the trace read before it counts.

**The sweep that reaches the clamp (PR 3).** A conversational "look far left" may stop short of 65°, and no rig
script drives the tracking path today (none calls `look_at_pixel`). PR 3 adds one, reviewed like any `scripts/`
change and dry-run offline against the shared fake first. It drives `ReachyMiniController.look_at_pixel` at the
image's left edge at the tracking cadence (0.3 s, `at_least`), so the head walks to the ±65° clamp the way DN
tracking does. It holds there for about 5 s of edge look-ats, then sweeps right and back to centre. It prints the
relative yaw it reached and refuses to start unless torque is on and the body is near 0. The owner runs it with
pulse's watcher. It is `scripts/orient_backbone/body_yaw_sweep.py` (`--hold-s`, default 5; `--dry-run` runs it
against the shared fake), tested in `tests/unit/test_body_yaw_sweep.py`.

**The watcher's control is a turn check** (owner, 2026-11-01, revised twice on 2026-11-03). The flip variant, which
turns auto-yaw on past 65° through the raw SDK, is ruled out for the robot: if the flip did not take, it fails into
the motors-2-and-3 hazard. It survives only in the path tests on the fake. The lag check that replaced it, which
read the target-to-present gap, cannot run on 1.8.3, which serves no target. The control now proves that the
watcher sees a body that moves. `--turn-check` turns the body 30° over 3 s through the controller and back, and
prints its own body-yaw trace at 10 Hz. **The control PASSES** when the watcher's whole-run gap (the body's yaw, on
1.8.3) peaks at the script's peak within ~2° and returns to ~0. A watcher that stays flat while the body turned is
blind, and the control FAILS. The watcher's own verdict line reads INCONCLUSIVE in this run by design: the head
rides along with the body, far below 55° relative. The script exits 1 when the body does not end within 2° of where
it was sent; it then makes no return move.

**The three runs, in order (owner).** Pulse's watcher runs in every one. Run them from a checkout at or after
PR 3's merge, with the Maxim app stopped for runs 1 and 2 (no other SDK client):

```bash
# Terminal 1, all three runs: the watcher (REST only; Ctrl-C prints its verdict)
python3 ~/maxim-robot-test/watch_body_yaw.py --host <robot-ip>

# Run 1, the control: the turn check. The watcher's whole-run gap must peak at ~30° and return to ~0.
~/Scripts/Maxim/.venv/bin/python scripts/orient_backbone/body_yaw_sweep.py --host <robot-ip> --turn-check --media-backend no_media

# Run 2, (b) the sweep through the controller's tracking path. Pass: the watcher says PASS (hold gap ≤ 2°) in
# a run that reached ≥ 55° relative; the script's summary prints the yaw reached and whether the body moved.
~/Scripts/Maxim/.venv/bin/python scripts/orient_backbone/body_yaw_sweep.py --host <robot-ip> --hold-s 5
```

Run 3, (a) the app run: start the Maxim app from the dashboard, run no script, and let the app's own tracking go
to the limit with the watcher on. The pass rule is the same as run 2's.

The sweep needs the SDK's media backend with the camera (`look_at_image` needs its intrinsics), but the turn check
does not. On the Mac, GStreamer failed for `measure_antennas.py` (2026-11-01). If the sweep's connect fails or
reports no camera there, run it from a box where the SDK's media works. The controller's fresh read has a 100 ms
deadline, and the watcher's 5 Hz reads (plus the turn check's 10 Hz) compete for the daemon. A refusal that names
the deadline is contention, not a motion fault: re-run it. (Before #1706, most such refusals came from the read's
~33 ms share of that deadline, not from contention.)

**Results (2026-11-19, owner at the robot).** Wireless Reachy Mini, daemon and SDK both 1.8.3. Run 1 used the Mac
main checkout; run 2 used big-mac-mini at `9176025a` (no diff to `scripts/orient_backbone/` or
`src/maxim/hardware/` against main `f0b1cea4`). Both checkouts imported their own `src/` maxim 1.3.3, which the
operator checked by hand: this record is operator-attested, not stamped.

- **Run 1, the control: PASS.** Script: body peak 28.2°, return to +0.7°, exit 0. Watcher: whole-run gap 28.1°,
  then back to ~0. One mid-turn read missed (the ~33 ms budget, #1706).
- **Run 2, the sweep: PASS by the rule, for holds up to ~56° only.** Watcher: PASS, hold gap 0.8°, 52 samples at
  ≥ 55°, largest head-to-body yaw 57.7°. Script: reached left +56.0°, right −56.1°, largest |body yaw| 0.8°,
  outcomes `{'partial': 39, 'reference': 1}`, exit 0. Every hold step and the return to centre came back
  `partial` (the head stops at ~56° against the ±65° clamp; it ended at −6.9° yaw). So 56–65° is untested until the
  owner answers whether ~56° is a mechanical limit or a gap between clamp and calibration (#1707). It ran
  from big-mac-mini because the Mac venv's GStreamer wheels do not load (`gstreamer_bundle` 1.28.3 against the other
  `gstreamer_*` 1.28.5 is the first suspect). It ran only after a manual `POST /api/media/acquire`, because run 1's
  `no_media` connect left the daemon's media released (#1704). The could-not-start exits on the way read 1, not 2 (#1705).
- **Run 3, the app run: BLOCKED on the embodied run, not a FAIL, and an LLM backend would not unblock it.**
  `maxim_reachy_app` 0.4.6 does not track at idle. `run()` builds a `MaximHandle` and waits; `MaximHandle.__init__`
  starts only the memory workers; MotionTracking lives in the Default Network, which starts only inside a loop run
  (`runtime/loop_setup.py::_start_default_network`). Talk cannot drive the test either: its tools are
  `TALK_CONVERSATIONAL_TOOLS` (since #1288 `talk_conversational_tools()`) and `talk_autonomy()` forbids the rest, its `action_sink` is a `SimulationBridge`, and
  it passes no `default_network`. Run 3 waits for a loop run on the robot with the Default Network active, the
  `embody()` lifecycle that pulse's `app.py` stands in for today (#1708). The Talk 500 seen on the way ("No LLM backend
  available for talk") is separate: `lanes.large.remote_url` points at the rig leader on 8099/8100, and nothing was
  listening there.

## 14. PR 1 build notes (2026-10-29, for the code review)

**Choices the build made that v8 did not fix** (each fail-closed or behaviour-preserving):
1. **Placement.** The SDK-describing math (R4 rate, R5 sampler and split, the R1 parser) lives in a new
   `hardware/reachy/motion_path.py`, imported by the controller, instead of inside the 1,200-line `controller.py`
   (§4). The constants split the same way, which departs from §4: the controller's own bounds (lock wait, read
   deadlines, divergence, settle, lifecycle) stay in `controller.py`; the rate and path constants (`MAX_RATE_*`,
   `_PEAK_FACTOR`, `PATH_SIGMA_PREFILTER_DEG`, `NECK_PATH_*`) moved to `motion_path.py`, beside the math.
2. **`"exact"` checks rate before path.** An explicit move is never split, so both refusals are decided on the move
   as one dispatch; rate first, so a 160° body move in 0.5 s reads `rate`, not `path` (gate 2's case).
3. **The REST shape.** The daemon's `Matrix4x4Pose` serialises as `{"m": [16 floats]}` (row-major, flattened), not
   a nested 4×4. The parser accepts that, a nested 4×4 under `m`, a bare 4×4 and the `XYZRPYPose` dict; the fake's
   default now serves the real shape. Pinned to the installed SDK's `FullState` in
   `tests/unit/test_reachy_sdk_contract_1499.py`.
4. **`move_head` translation.** Delegation carries `move_head`'s mm nudges as `MotionTarget.extras`
   `head_x`/`head_y`/`head_z` (body frame, metres), which the controller rotates with the body. Without them the head
   composes at zero translation, as before.
5. **Auto-yaw is asserted before every wake** (and at connect), not after: maxim no longer calls the SDK's wake, so
   nothing can reset it in between, and asserting first means a failed assertion moves nothing. `adopt()` does not
   exist yet (embodied-device plan); it inherits the same call.
6. **A command that asks for nothing** (no head axis, no body) returns `ok` with zero chunks and no SDK call
   (previously a no-op dispatch).
7. **The final-target check** compares the body, the world head geodesic and, when commanded, the antennas.
8. **Settled** follows 5.1 (within 2° of the timed-out chunk, or stable within 0.5° for 1 s), not §12 item 4's
   stale "two reads 100 ms apart"; it never blocks: each refused dispatch advances the stability anchor.
9. **Selfy's compute-only look-at** (`perform_movement=False`) no longer enqueues anything: nothing read the motor
   queue's result, and the raw `look_at_image` allow-list line is gone.
10. **Standalone `move_head`** (no controller) refuses an unreadable body or head, stretches to the rate cap and
    refuses a sweeping path (it cannot split).
11. **The motor worker** treats a callable that returns `None` (an antenna nudge) as "nothing to book", at DEBUG.

**Moved to PR 2** (PR 1 stays safe to land alone: the learners are gated and every controller path is checked):
`MotorQueue`, the two-stage ticket and `current_motion_ticket` (gates 10, 11, 21, gate 16's queue half), the
tools' explicit-duration policies (5.5), the DN inbox (gate 13), the pain-bridge event ids (gate 14), `media_loop.act`,
`turn_around`'s `MotionOutcome` and fresh-read body (5.6 D3, 5.8, gate 26), and `move_antenna` delegation (5.4).

**One red gate's locator was corrected before it flipped** (disclosed per the red-gate rule):
`test_wake_up_from_a_turned_body_recentres_before_the_lifecycle_steps` found "the first goto at INIT's rotation",
but the re-centre's own last chunk is at INIT's rotation too. It now finds the first goto that commands the
antennas (only a lifecycle step does) and still asserts the ≥ 2 s re-centre. Three gates were strengthened after
the deletion probes showed them green with their mechanism removed (settle, the standalone lock, the translation
hold), and two were added (R2's impossible readback, the split pre-check).

**The simulated controller still returns `bool`** (§4 said it would return `MotionOutcome`). O7 keeps `bool` valid,
and every consumer reads it through `as_outcome`, so this moved to PR 2 with the tools.

### Pre-merge review round (2026-10-29): what it found and where each fold went

Four readers on the staged build: Executor, Architecture, Wire integrity, and a separate reader on the stop fence.
All returned SHIP AFTER FOLDS; reports in Session S's scratchpad (`review_*.md`).

| Finding | Fold |
|---|---|
| Architecture B1 / Wire F1: the audit test pins the layer set | `"hardware"` added to `EXPECTED_LAYERS`; ARCHITECTURE.md gains the `hardware/` ownership line |
| Architecture B2 / Wire F4: three registry broadcasts stored a raw outcome | `move_all`, `look_at_all`, `center_all` wrap `bool(as_outcome(...))` |
| Executor S1 / Architecture S1 / fence 3: an SDK error escaped `wake_up`/`goto_sleep` | `_run_lifecycle` returns `refused("error")` for any exception |
| Fence 1 (owner MP9): a move that starts after a stop still ran | the stop latch |
| Fence 2 / Architecture S2: the wake ignored a stop between steps | one stop generation per lifecycle call, checked before every step; `_run_move` checks it before every chunk, chunk 1 included (fence NIT 2) |
| Fence 4 / Executor S2 (owner MP10): wake and sleep skipped the settle rule | wake refuses, sleep waits ≤ 2 s (`_await_settled`) |
| Architecture S3 / Wire F3 (owner MP11): sleep refused on torque-off, so a failed wake kept the run's connection | `_torque_is_off`: sleep returns ok, moves nothing |
| Executor S4 (owner MP12): the 100 ms deadline is unmeasured | one retry for the reads between chunks and after the last; DEBUG timing; a manual tunnel (`localhost_only`) gets the tunnel deadline. The rig p99 is a release-gate measurement |
| Fence 5: the lock-wait comment overclaimed | corrected: the bound covers the wait only, and applies to every caller, the motor thread included (so §5.6's "not from the motor thread" is superseded) |
| Wire F2: a returned refusal no longer re-synced Selfy's mirror | the worker re-syncs after every non-ok outcome |
| Wire F2b: a partial body turn skipped the orient backend's measurement | a partial (or any move with chunks done) takes the measurement path, with `success=False` and the reason |
| Executor S3 / Architecture S7: mechanisms that survived deletion | tests for the deadline, the tunnel deadline, the private policy, the re-check, both settle clears, the learner gate (ok books; non-ok and `None` do not), the translation, the registry and the backend partial; each probed red, but the delta round's mutation runner then found five fold mechanisms still green (below) |
| Architecture S4–S6, Wire F5, N2–N4: docs said more than PR 1 ships | the contract tests skip in every CI lane until R2's reachy cell; "learner" means the gaze and bounds learners; the CHANGELOG, DECISIONS and embodiment.md name `move_antenna` and the unused `"exact"` as PR 2; CLAUDE.md says "every controller dispatch"; the user docs show `bool | MotionOutcome`; getting_started.md stops showing the SDK's wake as maxim's |
| NITs | `HEAD_TRANSLATION_EXTRAS` shared by producer and consumer; `Pose` has no value equality; `as_outcome(None)` names itself; the connect probe's message covers an unreadable read |

**Not folded, with reasons:** the latch is not a substitute for PR 2's queue close (a command already queued still
runs once the robot wakes); `_find_body_yaw` and the tolerant head-matrix parser stay permissive (the shape is
pinned by the contract test where the SDK is installed); `last_clamped_axes` read after the lock is released
(predates PR 1); a tool whose move starts late can still outlive its tool timeout (the comment now says so; the
refusal-by-budget option is PR 2's, with the tools).

### Delta round on the folds (2026-10-29)

Two delta-scoped readers (Executor with the stop-fence reader; Architecture with Wire). Architecture + Wire: SHIP,
one SHOULD-FIX and docs NITs, no further round owed for those. Executor + fence: one finding NOT fail-closed, so one
more delta round is owed on this second fold batch.

| Finding | Fold |
|---|---|
| Fence delta S1 (not fail-closed): a wake that won the lock from a waiting sleep left the sleeping robot unlatched; and a stop between `wake_up`'s three generation statements was absorbed | `goto_sleep` re-latches once it holds the lock; `wake_up` reads the generation once (`requested_gen`). Owner: the robot ends asleep and latched, the racing wake is lost (fail closed) |
| Arch/Wire delta S1 (owner): a latched controller still reported awake, so the next run skipped its wake and every move was refused | latched means `is_awake=False` (set when the sleep latches, even if the sleep then fails) |
| Arch/Wire delta N2 (owner): any connect cleared a sleep's latch | `_stop_by_sleep`: connect clears only a disconnect's latch |
| Fence delta NIT 3 (owner): a failed wake cleared the latch | the latch clears only when a wake succeeds with no stop since it was requested |
| Fence delta S2: five fold mechanisms survived deletion (M1 final-read retry, M2 wake behind a stop, M5 the chunk-1 stop check, M7 a partial that reads as reached, M8 a cancel after a chunk) | a guard test for each; plus the race (ordered-lock), latched-not-awake, failed-wake-keeps-latch, the latch across a real reconnect, the settle wait honouring a stop, and the lifecycle duration sum |
| Fence delta NIT 1: the settle wait ignored a stop | `_await_settled` checks the generation every poll |
| Arch/Wire delta N3: two REST reads per sleep, and a failed first read lost MP11's ok | one shared read answers both torque-off and the start pose (`_checked_pose`) |
| Docs NITs (N1, N4–N8; fence NIT 2) | "head and body" scope; MP1–MP12 headers; MP12's `localhost_only` wording; the backend's message when a partial turn did arrive; `as_outcome`'s `None` annotation; "the maxim package" in getting_started.md; the retry docstring |

### Second delta round (2026-10-29)

Executor + fence on the second fold batch: the race is fixed, `is_awake` follows the latch at every exit; three more
findings, folded:

| Finding | Fold |
|---|---|
| SF1 (not fail-closed; owner: refuse): a sleep with no SDK handle (mid-reconnect) returned ok before latching, and the following connect cleared the disconnect's latch | `goto_sleep` latches and stops first (`_stop(by_sleep=True)`), then refuses "not connected" when there is no handle |
| SF3 (not fail-closed; owner: fold now): latch read-then-writes could interleave | `_stop`, `_latch_for_sleep`, `_clear_latch_after_connect`, `_clear_latch_after_wake` all run under `_abort_lock`, the stop's latch and generation bump as one step |
| SF2: the wake's after-the-steps check, the sleep's first latch, the wake's flag clear and its pre-torque stop check survived deletion | a guard test for each, plus one per atomic transition and the sleep's own auto-yaw check |
| NITs | the race test polls for the latch instead of sleeping 0.2 s; the Blackwell path (no `wake_up`) is documented; a wake behind a stop never enables torque (pinned) |

### Third delta round (2026-10-29): SOUND, no further round owed

Executor + fence on the atomic latch: every latch write is under `_abort_lock`, `_abort_lock` is only taken inside
`_motion_lock` (no deadlock path), and the no-handle refusal is safe for every caller (`api.py`'s release now keeps
a connection that was lost mid-run, recorded under MP9). Folded, test- and docs-only: guards for disconnect's stop
during a split, and for the sleep re-latch's `is_awake=False` and `_stop_by_sleep` (each deletion-probed red); the
`request_abort` docstring and the stop-fence bullet now say `goto_sleep` and `disconnect` use `_stop`. Not folded:
the abort-lock test counts acquisitions rather than snapshotting the writes (NIT, fail-closed).

## 15. PR 2a build notes (2026-11-01, for the code review)

**PR 2 is split** (owner, before the build): **2a** is the queue, the ticket, the tools, `media_loop.act`,
`turn_around`'s outcome, `move_antenna` delegation and the simulated controller's outcomes (gates 10, 11, 21, gate
16's queue half, 26; 5.4, 5.5, 5.8). **2b** is the DN inbox (gate 13), `gaze_manager.look_opposite`, the pain
bridge's start-at-accept and event ids (gate 14), the atomic retire, and `turn_around` binding its own ticket. Each
part gets its own red gates and review round. Until 2b lands, DN still books its gaze moves at enqueue and the pain
bridge records a start when a move is queued, as on `main` today.

**Choices the build made that v8 did not fix:**
1. **The ticket's state is its own, not `Future.cancel`.** `MotionTicket` tracks its own claim and cancel under a
   lock instead of `set_running_or_notify_cancel()`, so `completed` is never in the `CANCELLED` state and
   `completed.result()` always returns a `MotionOutcome` (`cancelled` included). **`accepted` is the point of no
   return** (review fold, Architecture S1): `cancel()` and `withdraw()` work until then, even while the worker holds
   the command and waits for the motion lock, and the controller's `mark_motion_accepted()` returns False so it
   refuses `cancelled` before its first SDK call.
2. **`MotorQueue.get` takes and claims a command in one step under the queue's lock** (a `Condition`), skipping one
   already resolved. `clear`, `drain` and `close` also withdraw the command the worker holds if it is not yet
   accepted (review fold, Executor 3: a command popped just before a clear or a stop used to run after it).
3. **One execution path.** `workers.run_motion` runs a claimed command with its ticket bound, books the learners,
   re-reads the mirror after a non-ok outcome and resolves the ticket. The worker and Selfy's synchronous path (no
   queue) both call it, so the synchronous path no longer raises a refusal to its caller: the ticket carries it.
   An IK failure the daemon logs resolves the ticket `error`.
4. **The tool's wait.** After `MOTION_ACCEPT_WAIT_S` (20 s, under the 30 s tool timeouts, which also cover the
   tool's work before it enqueues) the tool cancels the ticket; a cancel that lost the race finds `accepted` already
   resolved, so there is no second wait. A Selfy method that returns something other than a ticket is an error ("the
   runtime returned no motion ticket"), never success.
5. **`turn_around` reads the body through a new `RobotController.read_body_yaw()`** (non-abstract: the default reads
   `get_current_pose` and refuses `reference` without a finite `body_yaw`; the Reachy controller overrides it with
   the fresh daemon readback). A turn that would end past ±160° is refused `limit` before the queue is cleared or DN
   inhibited, instead of being shrunk to fit. The steps are not slept on when the controller reports the completed
   duration (the Reachy controller's ok follows its final readback); a `bool`-returning controller keeps the old
   wait. The trailing 0.5 s settle is gone for the same reason.
6. **`goto_pose` no longer sleeps** the requested time: the ticket's `completed` says when the move is done.
7. **`look_at_image`'s early returns** are resolved tickets: `limit` for an unreachable pixel, ok for
   `perform_movement=False` (nothing moves), and the turn's outcome when an automatic turn handled it.
8. **Antennas through the controller.** `MotionTarget.extras` `antenna_right`/`antenna_left` (radians, the SDK's
   right-then-left order) compose into the target pose, so the rate cap and the final-target check cover them. An
   antennas-only move holds the head at the readback pose (composing it would reset the head translation) and writes
   the stash only with the axes it already had, or the readback's where it had none. A readback with no antenna
   positions refuses `reference`. A split that commands antennas holds them at their start on the intermediate
   chunks, so the final chunk's antenna delta is rate-capped (review fold, Executor 6). The standalone `move_antenna` (no
   controller; only tests call it) is unchanged.
9. **`act` waits at most 60 s** for each move (the lock wait plus a long split), then cancels it if it has not
   started; a move that does not complete ends the action.
10. **The Selfy docstring `-> None`s become `-> MotionTicket`**; `move`'s no-op returns an ok ticket with zero chunks.

**Two red gates' harnesses were corrected before they flipped** (disclosed per the red-gate rule; neither assertion
changed): `test_maxim_command_reports_success_only_once_the_move_started` polls up to 2 s for the goto, since
`accepted` resolves just before the worker's SDK call (§4), so asserting the goto in the same instant raced the
worker thread; `_bind_controller` also binds `_get_robot_from_registry`, since the recording double is not a
`RobotController` and the registry lookup missed it.

**Found, not fixed here:** `ReachyMiniController.get_current_pose` labels antenna joint 0 `antenna_left`, but the
SDK's order is right then left (`reachy_mini.py`'s joint list), as `move_antenna` and the readback parser assume.
Nothing in 2a reads those keys; #1561 owns it.

**Tests migrated to the new contracts** (§7's list, plus one it missed): the `test_media_loop.py` enqueue and clear
tests (`MotorQueue`, tickets); the worker drivers in `test_motion_path_1499.py` and `test_motion_finite_1496.py`
(`MotorQueue`, stopping on the ticket rather than a timed drain); `turn_around ... is False` and the "rejected"
wording in `test_motion_finite_1496.py` (truthiness and the controller's reason, D3); `_RecordingRobot` gains
`read_body_yaw` (the ABC's default, which the duck-typed double did not inherit). **Not in §7:**
`test_reachy_workspace_safety.py::test_turn_beyond_body_limit_is_clamped` pinned the old shrink-to-160°; decision 4
inverts it, so it is rewritten in place as `test_turn_beyond_body_limit_is_refused_not_shrunk` (refused `limit`,
nothing moves). Gate 26's own test is `test_turn_around_reads_the_body_from_the_fresh_readback_not_the_mirror`.

### Pre-merge review round (2026-11-01): what it found and where each fold went

Three lenses on `origin/main..HEAD` at b0894a2b. Wire found one DO-NOT-MERGE; the rest were SHOULD-FIX or NIT.

| Finding | Fold |
|---|---|
| Wire DNM: `tests/unit/test_workers.py::TestMotorWorker` still drove a raw queue (5 failures) | migrated to `MotorQueue`; the ordering test queues the second command once the first ran (latest-wins) |
| Architecture S1: the claim at `get` was the point of no return, so a move waiting on the lock could run after the tool reported "not started" | `accepted` is the point of no return (choice 1 above); the 5 s grace wait is gone |
| Executor 3: `get` popped outside the queue's lock, so a `close`/`clear` could miss a command in flight | choice 2 above |
| Executor 1 / Wire 2: MoveTool's Selfy fallback reported `moved` for a refused move and never passed the policy | it waits on the ticket and passes `duration_policy` |
| Executor 2 (**owner: stale flag + re-read**): a move that never started left the mirror at its target, so an identical retry was a no-op reported as success | Selfy keeps its last ticket; `move` and `move_relative` re-read the pose when it `never_started` |
| §5.6 vs §5.8 (**owner: book nothing**) | `_maybe_turn_around` plans the turn first and records no pain start for one refused before it moves; `limit` returns None so look_at proceeds clamped |
| Architecture S4 (**owner: fold into 2a**): DN's own turn booked a refused turn as executed | `executed = as_outcome(turn_around(...)).ok` |
| Wire 4 (**owner: follow-up**): the SEM orient turn clamps and reads the mirror | comment fixed; #1560 |
| Architecture S2: the exact/at_least duration rule was written four times | `hardware/controller.py::policy_duration`, used by the tools, `move_head`, `move_antenna` and look_at (the last in the delta round); the standalone path takes a typed `DurationPolicy` |
| Architecture S3: plugin docs | extension_api.md §1 and robot-setup.md document `read_body_yaw` and `mark_motion_accepted` |
| Wire 3: headless Selfy opened a queue no worker drained (25 s stalls) | `_open_motor_queue` keeps the synchronous path without a robot |
| NITs folded | `MOTION_ACCEPT_WAIT_S` 20 s; `ANTENNA_EXTRAS`; `MotionTicket`'s docstring says `on_accept` must not block or dispatch; `move_antenna` with no side raises before the queue; split antenna hold; stale comments (exceptions.py, motor_backend.py, motion_finite_1496.md) |
| Not folded, recorded for 2b | the synchronous path (no queue) captures controller exceptions in the ticket, so DN's and gaze_manager's IK substring classifiers no longer see them there (Wire 7, Executor 7); tools report success at `accepted`, so a first SDK call that raises, a partial split or an IK failure reaches the model as success (Executor 8, by design: the tool waits on `accepted` only); `MotorQueue.submit`, `MotionTicket.on_accept` and `event_id` are 2b's plumbing with no 2a producer; the ±160° limit is planned outside the controller's lock, so a body moved between plan and dispatch is clamped by the controller, not refused |

Each fold's guard is in `tests/unit/test_motion_outcomes_1499.py` ("Review round folds"), deletion-probed.

### Delta round on the folds (2026-11-01)

Executor + Wire: **SOUND, no further round owed** (four NITs, fail-closed or cosmetic). Architecture: one SHOULD-FIX,
not fail-closed, so a further delta round is owed after it:

| Finding | Fold |
|---|---|
| Architecture SF1: the stale-mirror re-read keyed on the last command enqueued, so an antenna or look-at queued after the failed move hid it (probe-verified: the retry was again a no-op reported as success) | `move` keeps the ticket of the move that wrote the mirror (`_mirror_ticket`); `_enqueue_motor` no longer records one |
| Both lenses: `_controller_look_at` still wrote the duration rule inline | it calls `policy_duration`, now typed `DurationPolicy` |
| Both lenses: `_maybe_turn_around`'s docstring still said a refused turn books a failure | rewritten: refused at planning books nothing, dispatched then refused books a failure, and a planning refusal still uses up the cooldown |
| Architecture NIT 4: a withdrawn no-op logged a false "controller does not call mark_motion_accepted" | the Reachy controller's "nothing to move" accepts (and honours a cancel) like any dispatch |
| Architecture NIT 5/6: `MOTION_ACCEPT_WAIT_S`'s comment; the design body's 25 s tool wait; a long changelog line | reworded; 20 s in §5.6, §9 and §12 |
| Not folded | the automatic turn plans twice (two readbacks; a body moved between them books a failure for a turn that did not move): same plan/dispatch race as the row recorded for 2b; the mirror re-read can catch a mid-motion pose while an earlier accepted move runs (strictly better than the unreached target it replaces) |

### Second delta round (2026-11-01): SOUND, no further round owed

Executor + Architecture on `3de4a944..45991bab` (the mirror-ticket fold, the no-op accept). Every path that writes
the mirror is covered (`move`, and `move_relative`, `goto_pose`, `center_vision` and `act` through it; `turn_around`
only on success, after its sync). Two NITs, both fail-closed, not folded: a successful turn leaves a stale
`_mirror_ticket`, costing one extra re-read; and `move`'s "already at the requested pose" can answer ok against a
pose a still-queued earlier move targets (the queue-window class, pre-existing; 2b's scope note).

## 16. PR 2b build notes (2026-11-02, for the code review)

Gates 13, 14 and 12's PR 2 half, in tests/unit/test_motion_outcomes_1499.py (the last sections).

**Owner decisions (2026-11-02, all the recommended option), asked after the review round:**
1. **Pacing stays at dispatch.** `GazeHistory.record_gaze` did three jobs: the dwell, inhibition of return (IOR) and
   the current position. Pacing is not a learner under O4. `note_move_commanded(target)` stamps the dwell and IOR when
   a move is issued, for a move that later fails too, as on `main`; `note_arrival` sets the position on an ok outcome.
   A command that returned a refusal paces; one that raised, or had nothing to do, does not, also as on `main`. (The first build moved IOR to completion and claimed the
   cadence was unchanged. It was not: a re-issue at 0.51 s instead of 0.72 s, measured by the review.)
2. **`ik` has one meaning.** A controller that reports `kind="ik"` and an SDK log line go through the same branch of
   `run_motion`: the failure count, the mirror re-read, the bounds and attention learners, recovery. Never a
   connection failure.
3. **A turn that never started books nothing**, including one the controller refuses before its first SDK call. With
   the start at accept no event exists. This extends the 2026-11-01 rule, and amends §5.6 and gate 26.
4. **Queued moves book no pain completion, as on `main`.** This amends §5.6: only the automatic turn completes by
   id. A completion would clear the detector's target (`_check_movement_failure` reads it after its timeout, so the
   movement-failure pain would stop firing), cut the 5 s attribution window to the move's length, and add a positive
   NAc link per look-at. A look-at's event ends when the next one replaces it. Its `event_id` is stored by the generic
   seam and has no reader. A retire-only close is a later issue if one is wanted.

**Choices the build made that v8 did not fix:**
1. **The IK wording lives in `hardware/reachy/motion_path.py::names_ik_failure`**, used by the controller's two
   handlers and the worker's log handler. It is Reachy's text, so it stays out of the robot-agnostic layer, and it is
   narrower than DN's old substring check: a port collision is not an IK failure. A plugin reports `kind="ik"` itself.
2. **What `ik` does not reach.** In reachy-mini 1.8.3 the IK text comes from the daemon side, so a WS client may see
   neither the exception nor the log line (read from the SDK source; not verified on hardware). Then an unreachable
   pose reads `partial` from the final readback and teaches nothing, where `main` taught success. That is the
   conservative failure.
3. **`attention.record_gaze` is booked twice for a DN look-at**: the worker books the outcome and so does
   `_book_spatial`. Success already was on `main`; now an IK failure is too, so the ratio holds and the counts double.
   One owner per learner is a follow-up.
4. **`look_opposite` keeps its `bool`.** A ticket is never false, so `if dn.look_opposite():` would have gone silent
   on a change of return type (the D3 class). `True` now means issued. It has no caller in `src/`.
5. **A host result that is not a ticket** reads through `as_outcome`: a plugin host's `True` is ok, `None` is not.
6. **The queue-window no-op (the second delta round's NIT) is fixed here**: `move` answering "already there" against
   a pose still queued returns that move's ticket. The ticket is shared, so a caller's cancel reaches that move, which
   had not started.
7. **Only `_maybe_turn_around` binds a ticket.** An explicit `turn_around` records no pain start, as on `main`, so
   there is nothing to carry. No public keyword was added. `look_at_image` returns that ticket, so a turn that started
   and failed does not read as never started, and an `ik` from a body step reads `error` to the look-at's booking:
   it says nothing about the look-at's pixel, and it would teach that pixel past `run_motion`'s one path. The tools
   wait on `accepted`, so `_await_motion_start` also reads a `completed` that has already failed: the look-at reports
   the failure, where `main` said success.
8. **The inbox is drained every loop, inhibited or not, and once after the loop ends**, on DN's thread. A move already
   issued still publishes while DN is inhibited; `inhibit`'s docstring says so.

**Deferred:** the plan/dispatch race (a body moved between `_plan_turn` and the controller's dispatch) stays as
recorded in §15; the controller clamps it.

**Found by H's review of #1583 (2026-11-03): a move after a stop ran.** `_close_motor_queue` set `_motor_queue` to
None, which `_enqueue_motor` reads as the synchronous path, so `close`'s "every later put" was never reached and DN's
next look-at executed, before the controller's latch at disconnect. A `parallel=False` loop had the same exposure.
Now None means only that no queue was ever opened (or this loop has none): a stop always leaves a closed queue, until
the next `live` opens one. `sleep` is unaffected, since its `live(motor=False)` opens no queue and the wake runs
synchronously. The worker also withdraws a command it took as the stop landed. A reader of that fold found body turns
(`turn_around`, from DN's look-at at the yaw bound, DN's turn proposals and the tool) dispatch directly and still ran.
**Owner (2026-11-03): latch at teardown, in 2b.** The teardown's first step, `_begin_live_teardown`, closes the queue
and calls `RobotController.stop_motion()`, the Reachy controller's existing disconnect-style latch (cleared by a
successful wake or a new connect at first, a successful wake only since the reader below; `goto_sleep` still runs),
so one fence covers every path. Its reader found the one
way round it: a soft reconnect in flight at the stop connects (clearing the latch) and then wakes. It now re-checks the
stop after the connect, re-latches and wakes nothing. A raising `stop_motion` (a plugin) is logged and the teardown
goes on; the latch reports `is_awake=False`, as a disconnect does. The next reader found the re-check was
check-then-act: a stop between it and the wake still woke the robot, because a wake requested after a stop clears it
by design. A Selfy lock around both closed it but made a stop wait behind a running wake for seconds (the next
reader's DO-NOT-MERGE), the third fold in a row to open a new race, so the line stopped for an audit: the question
"has a stop come since?" belongs to the controller, which owns the generation. **Owner (2026-11-03): a controller stop
token.** `RobotController.stop_token()` and `wake_up_unless_stopped_since(token)` (defaults: no token, a plain wake);
the Reachy controller returns its abort generation and wakes as if requested at it, so its existing checks refuse the
wake when a stop came after the token and cut it when one comes during it. The reconnect reads the token, checks
`_live_stopped` and the stop event, then wakes; the teardown sets the flag and the event before it latches, so every
interleaving either fails the check or moves the generation on. No lock: a stop never waits for a wake.
`_live_stopped` is cleared when the next loop opens its stop event (`_open_live_stop_event`), before it wakes. The
whole-fence reader then found two more: the connect itself cleared the latch, so a move could start before the
reconnect re-latched (a single-chunk body turn runs whole); and the wake word's wake read the generation when it ran,
not when it was asked for. Now `stop_motion` latches as a sleep does (only a successful wake clears it), the reconnect
does not even start after the stop flag, and `wake_up_agentic` enqueues `wake_up_unless_stopped_since` with the token
taken at the call. The teardown's order (flag and event, then the queue's close, then the latch) is pinned by a test: a token taken
after the latch must meet a closed queue, or the wake word's synchronous wake would run. A token that is not the
controller's refuses the wake.

### Pre-merge review round and its deltas (2026-11-02)

| Round, on | Result | Folded |
|---|---|---|
| Three lenses, `9dcd417d..dbfb995e` | Wire: one DO-NOT-MERGE; four owner decisions | a raised IK never reached `ik` on the real controller (the controller caught it first); IOR had moved with `record_gaze` while the note claimed no change; completion by id made atomic and clearing a target pain had orphaned; `ticket=` keyword dropped; the classifier out of the robot-agnostic layer; a final drain; the DN action types under test; stale invariant text |
| Executor + Wire, Architecture, `dbfb995e..99a4139b` | both SHOULD-FIX, the same defect | a started-then-failed turn read `never_started` and paced nothing, and its `ik` taught the look-at's pixel; pacing did not match `main` for a returned refusal, so it moved into `_issue_motion` |
| One reader, `99a4139b..96bee51e` | SHOULD-FIX, introduced by that fold | a look-at whose turn failed reported success; a plan refusal had no test |
| One reader, `96bee51e..22f1c631` | STOP: no further round owed | wording only |

Every deletion probe ended red: 27 on the build, then 29, 8 and 4 on the folds (the green ones first got guards).

