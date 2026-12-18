# 1263.thread-guard: approach note

Gate item `1263.thread-guard` in `scripts/release_gates.json`; the owner hard-gated it for 1.4.0 on 2026-10-15. The item reads:

> a tests/conftest.py guard fails any fast-suite test for which a loop thread that appeared while the test or its fixtures ran (a thread whose target is a `*_run_loop`, `*_writer_loop` or `*_worker_loop` method, or a `memctx_*` pool worker) is still alive once the fixtures that started it have been torn down; its allowlist is empty.

This guard is a gate, so an adversarial design pass is owed before any code. This note is that pass: what the guard consults, how each input could lie, and how the guard handles it. Revision 2 folds the first design review (8 findings, 4 of them fail-open). Its hook claims were checked against pytest 9.0.2 in a scratch project laid out like this repo.

## Measured state (2026-12-12, origin/main ccc57918a)

A probe plugin ran over the whole fast suite. For each test it compared the running threads before and after the test's full protocol (setup, call and teardown), waited 0.2 s, and listed the loop threads still alive. 300 tests leaked; no `DefaultNetwork`, `ExecAgent` or drain-routing loop thread leaked.

| Thread | Tests leaking | Files | Covered by |
|---|---|---|---|
| `ConceptExtractor._worker_loop` | 177 | 28 | #1963 owns 24 of the files, among them `test_bio_stack_persistence_paths.py`, whose module-scoped `stack` fixture never stops its worker. The 4 files written since #1963 branched are covered here: `test_clear_memory_1337`, `test_afferent_red_gates_units`, `test_bounded_stop_persist_1438`, `test_bounded_stop_side_1438`. |
| `PlanLogger._writer_loop` + `PlanDashboard._writer_loop` | 158 each | 21 | Not covered yet. `1263.plan-writers` fixed the sim teardown, but these tests build a `MaximAgent` directly, mostly through `tests/unit/_execute_learn_driver.py::run_once`, and never call `stop_plan_threads`. Covered here. |
| `memctx` pool worker | 4 | 1 (`test_afferent_latency_characterization`) | The 1263.memctx fix: one pool per call, joined before the call returns. On main, the pool is a lazy class-level pool, so which tests spawn its workers depends on test order. |

These counts are the probe's view, not the guard's. The probe diffed each whole protocol, so it charged a module fixture's thread to that module's first test. The guard's numbers are taken again under the guard itself before pushing.

Every leak is in test code: the test built something and never called its stop (`MemoryHub.shutdown`, `MaximAgent.stop_plan_threads`). None needs a `src/` change.

## Mechanism

1. **Registration.** The guard is a plugin object that `pytest_configure` in `tests/conftest.py` registers with `config.pluginmanager.register(...)`, so its hooks are global. Hooks written directly in `tests/conftest.py` never fire for session- or package-scoped fixtures: `Session.gethookproxy` leaves out conftests below the rootdir (review finding 1).
2. **Tagging: who started a thread.**
   - A `pytest_fixture_setup` hookwrapper snapshots threads before each fixture's setup, then again in a `finally`, so a fixture whose setup raises is still diffed. Each new loop thread is tagged with that fixture *instance*. If a fixture calls `getfixturevalue` inside its own setup, the inner fixture's setup nests inside the outer one; the first claim wins, so the inner fixture keeps the thread.
   - A `pytest_runtest_protocol` hookwrapper diffs the whole protocol. It tags to the item any loop thread that no fixture claimed: threads started in the call, in a finalizer, or at import or collection time.
3. **Judging: when a thread must be gone.**
   - `pytest_fixture_post_finalizer` checks the threads tagged with that fixture instance. It never raises and never reads `cached_result`. It can fire twice for one finalization, so it is idempotent: each tag is judged once, then removed.
   - A thread that is still alive after a short join, about 1 s in total, is recorded as a pending failure.
   - The item's own threads are checked after its last function-scoped finalizer.
4. **Failure.** A `pytest_runtest_makereport` wrapper turns the pending failures into an error on the teardown report of the item being run. Each message names the thread, its target (`Class.method`), and the fixture and scope that started it. The error therefore lands on the test whose teardown finalized the fixture, which for a module fixture is the module's last test, and the message names the fixture so it can't be mistaken for that test's own leak. Raising inside the finalizer hook instead would blame the wrong test, skip `FixtureDef.finish`'s cleanup and drop the fixture's own teardown errors (review finding 5). There is no allowlist, marker or environment switch, since any of those would be an allowlist.

## Inputs, and how each could lie

| Input | How it could lie | Handling |
|---|---|---|
| Hook visibility | Conftest hooks skip session- and package-scoped fixtures. | The guard is a registered plugin (Mechanism 1). A red-gate case uses a session fixture. |
| `threading.enumerate()` | It lists only Python threads. | Out of scope: the item names Python loop methods. |
| `Thread._target` | It is `None` on a subclass that overrides `run()`. The builtin `Context.run` (`models/language/router.py`) has no `__func__`. A `functools.partial` hides its function. | The classifier unwraps `partial`, `Context.run`'s first argument, and `_WriterThread._writer_target`, including `_as_sim_orchestrator`'s first argument. It accepts a bound method or a plain function whose name matches; the owner class is reported when there is one. |
| Thread subclasses | `sim_teardown.py::_WriterThread` runs any callable passed in. `threading.Timer` has no `_target`. | Both are unwrapped or classified as above. An AST scan test pins the roster of `Thread` and `Timer` subclasses in `src/`, so a new one fails the test until the classifier knows where it keeps its callable. (Since Q4 below, a `maxim` subclass that overrides `run` is policed as `Class.run` in any case; the roster keeps its callable's owner in the report.) |
| `_target` after exit | CPython deletes `_target` when `run()` returns. | A thread is classified when it is tagged, while it is alive, and never re-read. |
| Thread name (`memctx`) | A pool worker's target is the module-level `_worker`, so its name is the only signal. | `MemoryAgent` gets a named constant for its `thread_name_prefix` (today it is the inline literal `"memctx"`), and the guard imports it. |
| Thread identity | `ident` values are reused. | The guard keys on `Thread` objects. |
| Hook multiplicity | `post_finalizer` fired twice for one finalization, the second time with `cached_result=None`. | Idempotent and keyed by fixture instance (Mechanism 3). |
| Parametrized module fixtures | The old param is finalized inside the next param's setup, as in `test_compressed_recall_1137.py`. | Failures are recorded, then reported on the item's teardown, never raised from that setup (Mechanism 4). |
| Lazy start | An object a module fixture built can start its worker during a later test's call. | The thread is tagged to that test and fails at its teardown. This fails closed: the test must stop what its call started. |
| Leaked non-loop parent | A leaked non-loop thread can spawn a loop thread during a later test, which is then blamed. | Residual, and stated. The measurement found none. |
| Names outside the item's patterns | `console/health.py::_write_loop`, `runtime/worker_pool.py::_dispatch_loop` and `_gc_loop`, and `runtime/capture.py`'s `*_loop` methods fall outside the item's patterns. | Owner decision Q2. |

## Red gate

One `pytester` test, committed first as `xfail(strict=True)`. Each inner run needs the guard registered, so the gate fails until the guard exists. Its inner tests:

- (a) a test starts a `*_worker_loop` thread and never stops it: the run must fail with the guard's error;
- (b) a module fixture starts one and its finalizer stops it: the run must pass;
- (c) a session fixture starts one and never stops it: the run must fail, which pins finding 1;
- (d) a parametrized module fixture leaks on its first param: the error must name that fixture.

## Sequencing

The guard can land only once the suite is clean under it. That means after #1963 (ConceptExtractor; it also adds `owned()` to `tests/conftest.py`) and after the 1263.memctx PR. This PR then carries:

- the plan-writer stops;
- the 4 newer ConceptExtractor files;
- the `memctx` prefix constant (a one-line `src/` change, so it needs a changelog fragment);
- the guard.

Its evidence is a full local fast-suite run under the guard, plus CI's run.

## Second measurement (2026-12-13, origin/main c5c0beb65, after #1963)

A second probe run covered the whole suite, slow tests included: 24,706 passed. The 3 failures were advisor fixtures not fetched on this machine (`scripts/fetch_advisor_fixtures.py`), which is local setup, not code. This run also flagged any thread running a method whose name ends in `_loop`, not just the item's three names.

| Thread | Tests | Files |
|---|---|---|
| `PlanLogger` / `PlanDashboard._writer_loop` | 158 | 21 (unchanged) |
| `ConceptExtractor._worker_loop` | 3 | `test_bounded_stop_persist_1438`, `test_bounded_stop_side_1438`, `test_session_end_phases_1438` |
| `memctx` | 4 | `test_afferent_latency_characterization` |
| outside the item's names: `ScriptedBridgeServer._accept_loop` | 2 | `test_exp56_harness` |
| outside the item's names: `Lane._dispatch_loop`, `WorkerPool._gc_loop` | 1 each | `test_offline_call_sites_10b` |

No slow test leaked a loop thread.

## Owner decisions (2026-12-14)

**Q1. Which tests does the guard police? Every test, slow ones included.** The second measurement found no slow test leaking a loop thread. A slow test that did leak would leave its thread running into every later test in the same process.

**Q2. Which thread names count? Every `*_loop` method, plus `memctx` pool workers.** This is stricter than the gate item's wording, so it still meets it, and the item's text is not edited. This PR fixes the 3 tests that leak names outside the item's three (`test_exp56_harness`, `test_offline_call_sites_10b`).

## Third measurement and owner decisions (2026-12-14/15)

**Q3 (1A).** The CLI (`cli.py`: `_run_cli_agentic_loop`, the new `_run_cli_interactive_sim`) and the robot runtime (`agentic_runtime.py::_stop_agentic_runtime`, Phase 3b) stop the agent's plan writers in this PR; a separate PR makes `MaximAgent` own the writers' lifetime (#1983).

**Q4 (2A, then widen).** A full-suite run (slow included; 24,731 passed) with the guard policing EVERY thread found 91 teardown errors that no `*_loop` name catches: `Spinner._spin` (30 tests: sim tests that `send` and never `finish()` their bridge), test-owned stdlib HTTP servers (47), the LeaderProxy's own request threads (23), `MinecraftSyncPump._run` (4), an unnamed `AgentPool` executor (3), `LLMWorker`'s abandoned call thread, the audio orphan watchdog, the CLI's per-process stop thread. Owner (2026-12-15): police every thread whose code is `maxim`'s, and fix what it exposes in this PR. The rule (tests/thread_guard.py::classify): a target or handed callable defined in `maxim` or bound to a `maxim` object; a `maxim` `Thread` subclass overriding `run`; a `src/maxim` executor's workers by their pool's `thread_name_prefix` (read from the source; a test fails a pool that names none; `AgentPool` and `ToolBatch` were named); and `*_loop` wherever defined. The pre-commit review rounds added a live-stack rule: whatever its target, a thread whose stack holds `maxim`'s code (resolved paths, so a symlinked checkout counts) when it is claimed and again when it is judged is policed, so a lambda target that runs a `maxim` loop is seen. Blind: wholly stdlib or third-party threads not in `maxim`'s code at those checks (the test servers' request threads are the tests' own).

The LeaderProxy request threads are a product defect handled on a separate, private track; this PR waits for it.
