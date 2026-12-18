# #1980 code review, round 1 (2026-12-17)

Three lenses on the build (temp commit 035ba867b, then rebased). No DO-NOT-MERGE in any lens.

---

## #1980 reachy extras cell — ARCHITECTURE lens, code round 1 (2026-12-17)

Reviewed: uncommitted diff in .worktrees/ci-1980-reachy-extras + untracked roster, fragment, design_round1.md.
Probes: reachy-mini 1.8.3 and 1.8.4 wheels unpacked in scratchpad/r1980-arch/wheels (source read only); nothing run in the worktree.

**No DO-NOT-MERGE.** 4 SHOULD-FIX, 5 NIT.

## Verdicts on the asked questions
- **Guard home (conftest vs check_lane_roster/lint): conftest is right.** check_lane_roster runs only in roster lanes (nightlies and cells), reads junit and never sees unit-tests. A static lint can't see through `_sdk()`/`darwin` (design S3). The runtime hook sits next to `_fail_required_extra_skip` and fires in unit-tests on every PR. Agree. It has one hole, collection-time skips (SF2).
- **WebRTC pin: honest, and it hides no behaviour change Maxim depends on.** In 1.8.4 the `_appsrc` lifecycle is identical: `= None` at webrtc_client_gstreamer.py:146, `= appsrc` at :502, and nothing in audio_base.py clears it. `push_audio_sample` still returns None. The only change is the warning on an unset `_appsrc`. Maxim's `play_on_device` WebRTC branch pushes only when `started and _webrtc_send_chain_ready(media)`, so Maxim never takes the new warning path. The "built, not connected" known gap is unchanged in both versions. The pin's `count("self._appsrc = None") == 1 and not in base_src` still guards the gap's premise.
- **`_MARKER_REQUIRED_WHEN_SKIPPED` should be derived, and today it is incomplete:** see SF1.

## SHOULD-FIX

**SF1. tts is a cell-only extra too, so the guard has the same gap for it (filing-is-not-fixing: another site of the pattern).**
No lane but its own cells installs `piper`/`sounddevice`. unit-tests, slow and model-cache require only console,sign, and the backend list has no piper. A future `importorskip("piper", reason="requires the `tts` extra…")` without `extras_tts` therefore runs nowhere, which is exactly #1980's gap. Adding "tts" is green today: the only tts skips are in test_tts_real_piper.py, whose module pytestmark is extras_tts.
Fold: make the set `("reachy", "tts")` and pin it with a derivation test: `set(_MARKER_REQUIRED_WHEN_SKIPPED) == set(extras_matrix.EXTRAS) - <the extras named by every non-matrix lane's --require-extras in test.yml>` (test_ci_workflow_shape already parses the yaml). audio then joins automatically when its cell lands. console must stay out: unit-tests installs it, and many console tests skip unmarked on dev boxes.

**SF2. The guard does not see collection-time skips, the form the contract module used until 2026-11-21.**
`_fail_unmarked_extra_skip` runs only in `pytest_runtest_makereport`. `pytest_make_collect_report` calls only `_fail_required_extra_skip`. Scenario: a new test module opens with a module-level `pytest.importorskip("reachy_mini")`. In unit-tests it skips at collection: no item, no marker check, PR green. It is not in the extras-reachy roster (new ids), so test_lane_rosters doesn't notice either. Only the slow/model-cache nightlies go red ("module-level collection skipped"), and those are the release gate. That is fail-closed but late, and it is the exact 10-31→11-21 incident.
Fold: in `pytest_make_collect_report`, a skipped CollectReport whose reason matches a `_MARKER_REQUIRED_WHEN_SKIPPED` extra (via `required_extra_skip`) fails, with a message to move the skip into the tests and mark them. Add one subprocess test beside `test_an_unmarked_reachy_skip_fails_in_any_lane`. The changelog fragment's "now fails in every lane" is only true after this fold.

**SF3. Claims this PR makes false are left stale (honest docs).**
- `tests/unit/test_ci_workflow_shape.py::_UNCACHEABLE["extras-matrix"]` justifies the cache exemption with "…and it builds nothing from an sdist". The reachy cells now build PyGObject and pycairo from sdist, twice in `latest` (design N4). The same sentence is in docs/agents/ci-testing.md §1, the #1318 pip-cache invariant ("R2's extras-matrix … builds nothing from an sdist"). Either restate the reason (uncached by choice, so that a cached wheel never masks a broken sdist build at floor or latest) or add a cache. Don't leave a false justification in a guard.
- docs/agents/ci-testing.md, the M64 paragraph: "(reachy_mini runs in no CI lane; …)" is now false.
- docs/agents/embodiment.md: the #1499 invariant's guard line says the contract tests skip "so every CI lane today until R2's reachy cell". The #1435 speaker invariant says the pin "skips in CI until the R2 reachy cell exists, mechanization backlog M69".
- tests/unit/_reachy_fakes.py module docstring (line 14): "no CI lane has it yet: R2's reachy cell will".
- src/maxim/utils/audio.py, the block comment above the players: "an unconnected WebRTC send chain drops silently". That is 1.8.3 only; 1.8.4 warns. The docstring was fixed, the comment wasn't.

**SF4. The new rule has no brief entry or Regression guard line (enforced-or-on-the-backlog, regression-guard citation).**
ci-testing.md carries the sibling `[engineering] A skip for a missing REQUIRED extra is a failure … Regression guard: tests/conftest.py::_fail_required_extra_skip`. The new rule ("a test that skips for a cell-only extra carries that cell's marker, or fails") is a new invariant, with nothing in the brief.
Fold: add the stub to ci-testing.md, with `Regression guard: tests/conftest.py::_fail_unmarked_extra_skip + tests/unit/test_require_extras_lane.py::test_an_unmarked_reachy_skip_fails_in_any_lane`. Also update the brief's Test-harness row (line 32), which lists conftest's `--require-extras`.

## NIT

N1. The WebRTC pin's 1.8.4 branch is loose. `'appsrc = getattr(self, "_appsrc", None)'` also occurs in `AudioBase.set_max_output_buffers`, so the test doesn't tie the drop to the push. `"if appsrc is None:"` currently does appear only in `_push_appsrc_buffer`, so it holds today. Tighter: slice `base_src` from `def _push_appsrc_buffer` to the next `def`, and assert both strings there plus `self._push_appsrc_buffer(` inside `push_audio_sample`.

N2. M69's row in docs/plans/outstanding.md says "Owed: the not-yet list, emptied per R2's order", with no progress note. Add "reachy in since #1980; audio next". The R2 "Order" item 2 could also say "reachy (#1980)". The R2 "Today" bullets are the original problem statement and were already stale after 1.3.3. Leave them, or mark them "(at the standard's writing)".

N3. The changelog fragment says "fails in every lane". Precisely, that is every lane where the SDK is absent, at run time; collection too only after SF2. It also says "the 18 tests": those are 18 test ids, from 13 functions plus parametrizations. "18 test ids" is checkable against the roster.

N4. These fakes of third-party SDK functions are still not checked against the real one, now that a cell exists to check them: `_reachy_fakes.py`'s `create_head_pose` stub (fake module at about line 273), and the copies in test_reachy_head_frame.py::_stub_reachy_sdk and test_motion_finite_1496.py. R2's standard says "a fake of a third-party class is checked against the real signature". A cheap numeric pin (stub vs `reachy_mini.utils.create_head_pose` over a few rpy triples, marked extras_reachy) fits this PR. Otherwise file it with `Deferred because:`.

N5. `test_the_shared_paths_hold_every_repo_module_the_lane_loads` derives only `tests/*.py` and `scripts/*.py` one level deep. The conftest also imports many `src/maxim` modules, which are excluded by design: EXTRAS says a miss is a later red, not a hole. Say so in the docstring so nobody reads the test as covering src.

## Checked, no finding
- Hook order: `_fail_required_extra_skip` runs first. Once it flips the outcome, `report.skipped` is False and the new check no-ops, so a skip is never double-reported. xfail is excluded.
- Inside the reachy cell the SDK is present, so the new guard is inert there and `--require-extras=reachy` covers skips.
- Approach note facts I could check hold: timeout-minutes 20, matrix sorted, 17→16, ALLOWED_SKIP_PINS 0, 18 roster ids, `<1.9` cap; 1.8.3 also has audio_base.py, so the pin's `base_src` check is live at the floor too.

---

## #1980 code review: Executor lens

No DO-NOT-MERGE findings. One SHOULD-FIX and five NITs.

## SHOULD-FIX

**S1. The run-time guard does not see a skip at collection time, which is the most natural way to write an unmarked SDK pin.**
- `_fail_unmarked_extra_skip` is called only from `pytest_runtest_makereport`. `pytest_make_collect_report` calls `_fail_required_extra_skip` but not the new check.
- Scenario: a new `test_reachy_foo.py` opens with `pytest.importorskip("reachy_mini")` at module level and has no marker. That is exactly how `test_reachy_sdk_contract_1499.py` was written until 11-21.
  - In `unit-tests` the module is SKIPPED and nothing fails.
  - The roster's PR-time twin collects only marked files.
  - The cell selects only `-m extras_reachy`.
  - So the file runs nowhere. That is the gap #1980 exists to close, and the conftest comment ("a helper or fixture that skips counts too") suggests it is covered.
- Probe: `guardprobe/test_c_collect.py` came back SKIPPED. The call-phase twin FAILED, and the fixture-phase twin ERRORED.
- Fix: in `pytest_make_collect_report`, fail a skipped `CollectReport` whose reason `required_extra_skip(reason, set(_MARKER_REQUIRED_WHEN_SKIPPED))` matches.
  - Do this whatever the marker: a marked module that skips at collection also breaks the nightly `-m <marker>` lanes, per the test_lane_rosters history.
  - Add a module-level-importorskip case to `test_an_unmarked_reachy_skip_fails_in_any_lane`.
  - About 8 lines. No module in the repo skips for reachy at collection today, so nothing else goes red.

## NIT

**N1. The design note's input table is stale.** The "module-level stubs" row says the pin deletes entries "(monkeypatched, so restored)". The code now uses the `_real_reachy_sdk_modules` snapshot fixture (N6 fold), not monkeypatch. Update the row.

**N2. `test_require_extras_lane.py` became an extras_reachy "marked file" by accident.**
- Its template string contains `@pytest.mark.extras_reachy`, and `marked_files` matches the substring `mark.extras_reachy`. `extras_matrix.py tests --extra reachy` lists it.
- So the reachy cell now collects it (all of its tests are deselected), but it is not in `EXTRAS["reachy"]`.
- A PR that breaks its import in a minimal cell does not run the cell. It goes red on the push or the nightly instead.
- Fix: write the template as `"@pytest.mark." + "extras_reachy"`.

**N3. Branches that no test executes:**
- In `_fail_unmarked_extra_skip`:
  - The `wasxfail` early return. My manual probe found it correct: `xfail(run=False)`, an imperative `pytest.xfail("the reachy extra is absent")`, and an xfail whose import fails all stay XFAIL.
  - The non-tuple `str(longrepr)` path.
  - A call-phase skip in a subprocess (the subprocess test only uses `skipif`).
- In `_real_reachy_sdk_modules`: no test checks its teardown (dropping the freshly imported real `reachy_mini.*`, restoring the snapshot). Restoring the stub keys duplicates monkeypatch's undo anyway.
- In `_repo_local_imports`: the branch where `pytest_plugins` is not a list.
- Optional: one tiny test that asserts `sys.modules` after the WS pin.

**N4. The derived SHARED_PATHS resolver has false negatives.**
- It accepts only files exactly one level under ROOT (`resolve().parent.parent == ROOT`). A guard moved to `tests/guards/x.py`, or a package `__init__` (`tests/__init__.py`: "tests" resolves to `tests.py`), is dropped without a warning.
- It ignores relative imports.
- It cannot derive the files that are not Python imports. Deleting `scripts/ci_netns.sh` or `scripts/ci_netns_probe.py` from SHARED_PATHS still passes; measured.
- Every Python entry is enforced: deleting thread_guard, _child_env, _lint_git, multi_agent_fixtures, network_guard or conftest fails the test.
- Fix: accept any depth under `tests/` and `scripts/`, and map a package to its `__init__.py`.

**N5. A free-text skip evades the guard.** For example `pytest.skip("reachy_mini SDK not installed")` stays SKIPPED (probed). This is the same string-inference limit `required_extra_skip`'s docstring documents. Adding a bare `reachy_mini` substring would risk false positives (body names such as `reachy_mini_infant`), so document it rather than widen the match.

## Verified OK

- **WebRTC pin, both branches:**
  - SDK 1.8.3 (the local venv): the client defines `push_audio_sample`, so the first branch runs. 18 of 18 pass.
  - SDK 1.8.4 (the wheel ahead on PYTHONPATH): the push lives in `AudioBase._push_appsrc_buffer`, so the else branch runs. 18 of 18 pass.
- **A minimal cell** (fresh venv, only `pip install -e .[reachy] pytest`, macOS, the cell's exact pytest command): 18 passed, and `check_lane_roster --lane extras-reachy` is OK.
  - `verify` FAILs there on pygobject and pycairo. They are vendored by gstreamer_python through `gstreamer-bundle`, which installs only off Linux, so this is not a runner concern.
- **The SDK blocked** (`-p block_reachy`) across all 101 test files that mention reachy: 3361 passed, and exactly the 18 marked tests skip. The guard raised no false positive. The CI-shape, extras-matrix, lane-roster, require-extras and sdk-pin tests also pass with the SDK blocked (117 passed, 1 skipped).
- **Guard deletion probe:** with the `_fail_unmarked_extra_skip` call removed, `test_an_unmarked_reachy_skip_fails_in_any_lane` fails.
- **Guard behaviour by phase:**
  - An unmarked skip in setup (a fixture or `skipif`) turns the test red: ERROR for a fixture skip, FAILED for `skipif`.
  - With `--require-extras`, the first guard flips the outcome and the second returns because `skipped` is now False, so neither overwrites the other's message.
- **Fixture order** (`--setup-plan`): the autouse `_stub_reachy_sdk` sets up first, then `_real_reachy_sdk_modules`; teardown runs in reverse, then monkeypatch. Running contract → motion → media → speaker → discovery → motion_path → head_frame in one session passes 277 of 277, so no second SDK copy leaks.
  - Without the fixture's delete step, the stub (no `__path__`) would make the import skip. The cell would then fail that skip through `--require-extras`, so it is loud.
- **Workflow:** the apt step's `if:` copies the tts pattern (extra plus scope gate) and sits before `pins`, which the latest resolution's dry-run needs. The workflow-shape test's site count (two in extras-matrix) matches.

---

## #1980 code review: wire integrity lens

Reviewed: worktree .worktrees/ci-1980-reachy-extras at its uncommitted diff. The worktree gained a commit `035ba867b TEMP #1980 dry run` during the review; the copied tree matched it on the files checked.

## DO-NOT-MERGE
None.

## SHOULD-FIX
S1. **A stale claim in a brief invariant and in a test exemption.** Two places still say the extras-matrix "builds nothing from an sdist":
- `docs/agents/ci-testing.md:46`, the pip-cache invariant: "R2's `extras-matrix` resolves one extra cleanly ... and builds nothing from an sdist".
- `tests/unit/test_ci_workflow_shape.py::_UNCACHEABLE["extras-matrix"]`: "... and it builds nothing from an sdist".

The reachy cells now build PyGObject and pycairo from sdists, in both the `pins` dry-run and the install, on every run, with no wheel cache. The justification for having no cache is now false for one of three extras.

Fold: rewrite both, for example: "a clean resolution by design; the reachy cells build PyGObject and pycairo from sdists every run, accepted uncached because a cached wheel would let a floor/latest cell skip the build the Pi needs (#1980)". Alternatively, decide to cache, but that is a design change. Either way, the brief and the exemption must state the same reason.

## NIT
N1. **The apt package list is copied by hand five times:**
- test.yml extras-matrix (this diff)
- test.yml aarch64-resolve "Sdist metadata build deps"
- test.yml aarch64-install container step
- `scripts/check_aarch64_install.py::_SOURCE_OK["pygobject"/"pycairo"]` (the user hint)
- `docs/embodiment/reachy_mini/pi_install.md:9`

They already differ (aarch64-resolve omits `gcc`). If Ubuntu moves to girepository-2.0, each copy has to be edited separately. Fold: a shape test that asserts the extras-matrix reachy step's packages ⊇ `_SOURCE_OK["pygobject"]` minus `python3-dev`, or a single constant that both read.

N2. **The guard's string `"reachy extra"` also appears in shipped user messages:**
- `exceptions.py:302` (DiscoveryUnavailable fix hint)
- `hardware/reachy/identity.py:118`
- `devices/_write.py:546`
- `cli_device.py:326`
- `doctor/checks.py:4014`

`unmarked_extra_skip` does not check whether the SDK is installed. So a future test that does `pytest.skip(str(exc))` on one of those errors would fail as an "unmarked reachy skip" on every box, SDK or not, and the fix the guard suggests (mark it and roster it) would put a non-SDK test into the cell. No such test exists today. It fails loudly, so the risk is low. Optional: narrow the reason marker to `"reachy extra is absent"`, which is the contract module's wording.

N3. **Module-level skips are not covered by the new guard.** It hooks `pytest_runtest_makereport`, which sees item reports only; a `pytest.skip(..., allow_module_level=True)` naming the reachy extra reaches neither it nor `_fail_required_extra_skip`. A module-level `importorskip("reachy_mini")` is already refused by `test_lane_rosters::test_no_module_skips_at_collection_for_a_package_the_nightly_lanes_do_not_install`, so the gap is only the explicit form. Worth one line in the approach note's table.

N4. **Two docs go stale after merge:**
- `docs/announcements/pymaxim_bio_update_suggestions.md:439` ("only `tts` and `console` have extras-matrix rosters")
- `docs/plans/outstanding.md` M69 row, which still reads as if only tts and console are in. It could record reachy.

## Mapped, no finding
- **LANES and rosters.** Consumers: test.yml roster steps (`--lane extras-${{matrix.extra}}`), `extras_matrix.py::marked_test_files` → `check_lane_roster.marked_files`, `test_lane_rosters` (parametrized over LANES; ALLOWED_SKIP_PINS updated; orphan-roster test satisfied; console-only file assertion unaffected). No other script reads LANES (`test_offline_latch.LANES` is unrelated).
- **Required checks.** `scripts/repo_settings_expected.json` contexts are `unit-tests`, `lint` and "Release build ...". The new "Extras matrix, reachy at {floor,latest} (nightly)" jobs are not required. `pr_merge_readiness.py` is unaffected.
- **Release gate.** `check_nightlies.py` selects jobs by the "(nightly)" substring, so both reachy cells gate releases automatically. The first main nightly is the first Ubuntu measurement of the apt step and the gi stack (the doc says so).
- **Markers.** `extras_reachy` is registered in pyproject. Only `check_lane_roster` and `extras_matrix` read marker→lane. No "every marker has a lane" test exists beyond LANES itself.
- **Other lanes.** unit-tests, run_fast_suite and lint_coverage use `--require-extras=console,sign`; slow and model-cache run `-m slow` / `-m requires_model_cache` and install `.[semantic,test,console,sign]`, with no reachy. The new guard sees only unmarked reachy skips. Probe on a copy with the SDK blocked (`-p block_reachy`), all 103 test files mentioning "reachy", `-m "not slow"`: 3441 passed and 19 skipped. 18 of the skips are exactly the 18 roster ids, all marked, and no guard failure fired. The 19th skip is an unrelated "no runtime dir" skip in `test_ci_workflow_shape.py`. The 8 failures were all artifacts of the copy having no `.git` (test_offline_latch provenance, m1b stamps, git ls-files).
- **Other hooks.** `tests/thread_guard.py` has its own independent `pytest_runtest_makereport` hookwrapper. `tests/substrate/conftest.py` does not touch skips. Nothing else imports `_EXTRA_SKIP_REASONS`, `required_extra_skip` or `unmarked_extra_skip` besides `test_require_extras_lane`.
- **SHARED_PATHS.** The new derivation test covers the imports of the conftest, the helper and the roster script. The cell's test-side imports (`_reachy_fakes`, `test_reachy_connection_options`) are in EXTRAS["reachy"].

---

## Folds (ea, 2026-12-17)

| Finding | Fold |
|---|---|
| Arch SF1 (tts has the same gap) | `_MARKER_REQUIRED_WHEN_SKIPPED = ("reachy", "tts")`, held equal to matrix extras minus every non-matrix lane's `--require-extras` by `test_the_cell_only_extras_are_the_matrix_minus_the_other_lanes_extras` |
| Arch SF2 = Exec S1 (collection skips evade) | `_fail_cell_only_extra_collection_skip` in `pytest_make_collect_report`, marker-independent; subprocess test; deletion-proved |
| Arch SF3 = Wire S1 (false "builds nothing from an sdist", stale "skips in CI" lines) | `_UNCACHEABLE` reason and ci-testing.md #1318 restated (uncached so a cached wheel never masks a broken source build); ci-testing.md M64, embodiment.md #1499 + #1435 lines, `_reachy_fakes.py`, `audio.py` player comment updated |
| Arch SF4 (no brief stub) | `[engineering]` stub in ci-testing.md with its Regression guard; harness row updated |
| Arch N1 (loose 1.8.4 branch) | the pin slices `push_audio_sample` and `_push_appsrc_buffer`; passes on 1.8.3 and 1.8.4 |
| Arch N2 / Wire N4 (progress notes) | M69 row and R2 "Order" cite #1980; the 1.3.3 announcement suggestions doc is a dated record, left as written |
| Arch N3 (fragment wording) | "18 test ids"; tts named; "in every lane without the SDK"; collection skips named |
| Arch N4 (`create_head_pose` fakes unchecked) | not folded: five copies nested in fixtures (two drop translation) need collapsing into one shared fake before a pin; filed as #2000 (`Deferred because: too-large:~120`, test-only) |
| Arch N5 / Exec N4 (resolver scope) | any depth under tests/ and scripts/, packages map to `__init__.py` (found `tests/__init__.py`, added to SHARED_PATHS); docstring names what cannot be derived (`ci_netns.sh`, its probe, relative imports) |
| Wire N1 (apt list copied by hand) | `test_the_reachy_cell_installs_what_the_aarch64_check_says_pygobject_and_pycairo_build_with` holds the cell ⊇ `_SOURCE_OK` minus python3-dev, and the step before `pins` |
| Wire N2 (match string in shipped hints) | reachy reason narrowed to "reachy extra is absent" |
| Wire N3 (module-level skips) | covered by the collection guard (Arch SF2) |
| Exec N1 (note row stale) | row rewritten for the snapshot fixture |
| Exec N2 (accidental marked file) | template split as `"@pytest.mark." + "extras_reachy"`; the reachy cell lists the five SDK files again |
| Exec N3 (untested branches) | accepted: the wasxfail return and the fixture teardown were probed by the Executor; not pinned |
| Exec N5 (free-text skips) | documented as the matcher's limit in the note |

---

## #1980 delta review (round 2, fold delta only) — Executor / Architecture / Wire

Scope: `git diff HEAD` in .worktrees/ci-1980-reachy-extras (= r1980_fold_delta.patch, identical). Probed in copies
(scratchpad/r1980-delta, r1980-del), PYTHONPATH absolute, no edits to the worktree.

## Verdict
No DO-NOT-MERGE. No SHOULD-FIX. Four NITs, all fail-closed or doc-only, all in already-covered classes
(stop rule: no further round owed for them).

## Fold verification (each fold closes its finding)
- Arch SF1 (tts gap): `("reachy","tts")`; derived test reads the workflows' `--require-extras=` lists. Deletion probe
  (drop "tts") -> `test_the_cell_only_extras_are_the_matrix_minus_the_other_lanes_extras` FAILS. Closed.
- Arch SF2 / Exec S1 / Wire N3 (collection skips): `_fail_cell_only_extra_collection_skip` in
  `pytest_make_collect_report`. Deletion probe (call -> `pass`) -> `test_a_module_skipped_at_collection_for_a_cell_only_extra_fails`
  FAILS. Closed.
- Arch SF3 / Wire S1 (doc truth): `_UNCACHEABLE` reason and ci-testing #1318 line now state the sdist builds; M64,
  embodiment #1499 / #1435 lines, `_reachy_fakes.py` docstring updated. Checked true (see Doc claims). Closed.
- Arch SF4 (brief stub): new `[engineering]` stub with Regression guard; `lint_claude_md_invariants.py` PASS. Closed.
- Arch N1 (WebRTC pin): slicing helper passes on 1.8.3 (venv) and on the 1.8.4 extract; mutating 1.8.4's
  `_push_appsrc_buffer` None-check (`is None` -> `is False`) makes the pin FAIL, so it is no longer loose. Closed.
- Wire N1 (apt list): new test holds the cell's step ⊇ `_SOURCE_OK` minus python3-dev and orders it before
  "Pin the extra's requirements". Passes today (gcc pkg-config libgirepository1.0-dev libcairo2-dev). Closed.
- Wire N2: reason narrowed to "reachy extra is absent"; no `src/` message contains it (grep). Closed.
- Exec N2: split marker string; roster/matrix tests pass. Closed.
- Arch N5 / Exec N4: resolver widened; finds tests/__init__.py (now in SHARED_PATHS, correctly: the conftest does
  `from tests import thread_guard`); SHARED_PATHS test passes. Closed.
- Arch N4 (deferred) / Exec N3 (accepted) / Exec N5 (documented): dispositions are as the table says.

## No new defect found (the risks asked about)
- Collection guard vs existing modules, every lane: no module in tests/ skips at collection for piper,
  sounddevice or reachy_mini (grep of every col-0 `importorskip` / `allow_module_level`: only fastapi/console,
  orient_merge_arm, none cell-only). No `src/` string contains "`tts` extra", "tts voice not provisioned" or
  "could not import" for these names, so a `pytest.skip(str(exc))` of an OptionalDependencyError ("Fix: pip install
  'pymaxim[tts]'") does not match.
- Interaction with `_fail_required_extra_skip`: it runs first; when it flips the report to failed, `report.skipped`
  is False and the new guard returns, so no double rewrite (tts cell with `--require-extras=tts`). Script/package
  guards run after on the restored snapshot; unaffected.
- `tts` in the run-time set: the only tts skips are test_tts_real_piper.py, which carries module-level
  `pytestmark = extras_tts`; its 6 skips pass the guard locally (piper absent here). Note `extra_import_names("tts")`
  = piper + sounddevice, so a future reasonless `importorskip("sounddevice")` (e.g. an audio-cell test) fails unless
  marked extras_tts — see N1.
- Probe: piper + sounddevice + reachy_mini blocked (meta_path plugin), every test file mentioning

## Doc claims checked
- "18 test ids": extras-reachy.json `expected` has 18. True.
- SDK 1.8.4 drops "with a warning" (audio.py): 1.8.4 `AudioBase.push_audio_sample` logs "AppSrc is not
  initialized..." on None. True; 1.8.3 webrtc client `return`s silently. True.
- "a PR runs [the reachy cells] when it touches their paths": steps gated on `steps.scope.outputs.run` on PRs. True.
- `_real_reachy_sdk_modules` restores the snapshot and drops what the pin imported: matches the fixture. True.
- "reachy_mini_infant" body name exists (src/maxim/_data/components/bodies). True.
- "held equal to ... every non-matrix lane's --require-extras": the test reads only .github/workflows; see N2.

## NITs
- N1 (fail-closed, covered class): `tts`'s import names include `sounddevice`, which the `audio` extra's future cell
  (named "audio next") and any non-tts audio test would import. A reasonless `importorskip("sounddevice")` in an
  audio test would be told to mark itself `extras_tts` and join the tts roster — the wrong cell. Loud, not silent;
  revisit when the audio cell lands (it also removes the ambiguity, since then sounddevice belongs to two extras).
- N2 (fail-closed? no — drift-only, doc): the derived test scans `.github/workflows/*.yml` only;
  `scripts/run_fast_suite.py` and `scripts/lint_coverage.py` also pass `--require-extras=console,sign`. Same value
  today, so no wrong result; the docstring/stub say "every non-matrix lane". Either scan them too or say "workflow".
- N3 (doc): changelog fragment "In every lane without the SDK, a test that skips for it (or for the `tts` extra)" —
  the tts half applies in lanes without piper/sounddevice, not "without the SDK". Wording only.
- N4 (doc): the new ci-testing.md stub's Regression guard cites the run-time test and the set test, not the
  collection-skip test (`test_require_extras_lane.py::test_a_module_skipped_at_collection_for_a_cell_only_extra_fails`)
  although the stub states that rule. Add it.

Lint: ruff check + format --check clean on touched files; lint_claude_md_invariants PASS. Narrow suite on the copy
(test_extras_matrix, test_require_extras_lane, test_reachy_speaker_sink, test_ci_workflow_shape, test_lane_rosters,
test_tts_real_piper, test_reachy_sdk_contract_1499): 156 passed, 7 skipped (6 tts marked, 1 no-runtime-dir).

Broad probe (from the reviewer's final report): reachy_mini, piper and sounddevice blocked, the 163 test files that mention them, tts or audio, `-m "not slow"`: 5008 passed, 25 skipped (the 18 reachy roster ids, the 6 marked tts tests, one unrelated no-runtime-dir), 4 xfailed, 0 failed; no guard fired.

### Delta-2 folds (ea, 2026-12-17; doc-only, stop rule: no further round)
- N2: "non-matrix lane" reads "non-matrix workflow job" in the conftest comment and the brief stub (the test scans `.github/workflows/`; `run_fast_suite.py` and `lint_coverage.py` pass the same `console,sign` today).
- N3: the changelog fragment names the tts half's own condition.
- N4: the brief stub's Regression guard adds the collection-skip test.
- N1: not folded; revisit when the audio cell lands (sounddevice then belongs to two extras).
