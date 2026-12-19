# #1980 reachy cell: adversarial design pass, round 1 (2026-12-17)

Reviewed: the "R2's reachy cell (#1980)" note against test.yml extras-matrix, scripts/extras_matrix.py,
check_lane_roster.py, conftest.py, test_extras_matrix.py, test_lane_rosters.py, test_ci_workflow_shape.py and the five
test files. Probes ran in a scratch copy with the local .venv (macOS, reachy_mini 1.8.3), a meta_path blocker for
"SDK absent", and the reachy-mini 1.8.4 wheel (pure Python) on PYTHONPATH for "latest".

No DO-NOT-BUILD. Six SHOULD-FIX (two fail-open), six NITs.

## SHOULD-FIX

S1. The `latest` cell is red from day one; the note measured only the floor. (fail-closed)
`reachy-mini>=1.8.3,<1.9` resolves `latest` to 1.8.4 (on PyPI; 1.9.0 and 1.16.0 are excluded by the cap). The note's
"174 passed" is 1.8.3, which is the floor. Against 1.8.4:
`test_reachy_speaker_sink.py::test_the_fake_and_the_webrtc_probe_match_the_installed_sdk` FAILS with
`'if self._appsrc is None:' in webrtc_src`. In 1.8.4 `push_audio_sample`/`_push_buffer` moved out of
`webrtc_client_gstreamer.py` into `audio_base.py`, and an unconnected push now WARNS ("AppSrc is not initialized")
instead of returning silently. The other 173 pass on 1.8.4. Files that differ between 1.8.3 and 1.8.4 include
`io/protocol.py`, `utils/interpolation.py` and `webrtc_client_gstreamer.py`, all pinned surfaces. Users installing
`pymaxim[reachy]` get 1.8.4 today, so this is real drift in production, not a CI quirk.
Fold: measure BOTH resolutions. Fix the drift in this PR (Filing is not fixing: the PR exposes it). That means
re-reading `utils/audio.py::_webrtc_send_chain_ready` against 1.8.4 (the `_appsrc` set/None lifecycle still holds in
webrtc_client_gstreamer.py lines 146 and 502) and moving the pin's source-string asserts so they read both layouts.
The other route is an owner decision to cap below 1.8.4, which must move `probe.SDK_REQUIREMENT` in step, because
test_reachy_sdk_pin holds the two equal. Until one of these lands, the PR's own latest cell is red (test.yml is a
SHARED path, so it runs).

S2. The note misses five SDK-dependent test ids, so they still run nowhere. (fail-open: the exact gap #1980 exists for)
With reachy_mini blocked, 18 test ids skip, not 13: media 1, speaker 1, motion 1, contract 7 (6 functions,
`use_matrix` parametrized ×2), and 1806 8. In test_1806_pr3_discovery.py `_sdk()` is called by 3 tests AND by the
fixture `darwin`. Four more functions (5 ids) skip through that fixture:
`test_dnssd_unresolved_and_resolve_errors_are_counted[×2]`,
`test_dnssd_offline_refusal_from_a_resolve_propagates`, `test_dnssd_a_renamed_sdk_helper_is_discovery_unavailable`
and `test_dnssd_offline_after_the_browse_resolves_nothing`. Marking only the "four _sdk() tests" leaves them skipping
in unit-tests and deselected by `-m extras_reachy` in the cell.
Fold: mark them too, which makes the roster 18 ids. A better option for the fixture-only users and
`test_darwin_deadline_counts_the_unresolved`: decouple them from the real SDK (a fake `reachy_mini.utils.discovery`
module) so they run in unit-tests on every PR. Keep the real-SDK ones (signature pin, darwin_browse) in the cell.

S3. The proposed marker guard is unsound as specified (a static "the function containing the importorskip carries the
mark" check). (fail-open, or fail-closed on day one)
The importorskip lives in the helper `_sdk()` and is reached through the fixture `darwin`. Neither is a test, and a
mark on either does nothing. So the static rule either flags `_sdk`/`darwin` (red on day one) or exempts helpers and
misses every test that reaches them, which is S2's 5 ids today and any future `_sdk()` caller. It also misses other
skip forms: `try: import reachy_mini except ImportError: pytest.skip(...)`, `find_spec`-based skipifs, a skip inside a
conftest fixture in another directory, and a name built in a variable.
Fold: make it a runtime check where the SDK is guaranteed absent. unit-tests never installs reachy, so add a conftest
`pytest_runtest_makereport` hook (beside `_fail_required_extra_skip`). When `reachy_mini` is not importable, a test
whose skip reason matches `required_extra_skip(reason, {"reachy"})` (the import-name match plus the new
`_EXTRA_SKIP_REASONS["reachy"]`) and that lacks `extras_reachy` FAILS. This works however the skip is written (helper,
fixture, module skipif) and runs on every PR. The only residual is a skip reason that names neither "reachy extra" nor
`could not import 'reachy_mini…'`, which a NIT-level lint on the reason text covers. Prove it by deletion: un-mark one
darwin test and watch unit-tests go red.

S4. The scope table misses files the marked tests depend on. (fail-open on PRs only; push to main and the nightly
still catch them)
- `tests/unit/test_reachy_connection_options.py`: the contract test `test_the_fakes_serve_only_what_the_real_route_serves`
  imports `conn._state_from_the_mock` from it.
- `src/maxim/utils/audio.py`: `_webrtc_send_chain_ready`, the very code the WebRTC pin protects (S1); the speaker
  file also imports it at module level.
- `src/maxim/_offline.py`, `src/maxim/exceptions.py`: the 1806 dnssd tests (S2) drive the offline latch and
  DiscoveryUnavailable.
- `src/maxim/devices/` if any 1806 test that ends up marked reaches it (check after S2).
Fold: add these to `EXTRAS["reachy"]`. The note's own rule is that the table names what the marked tests import.

S5. Pre-existing gap in SHARED_PATHS, another site of the same pattern. (fail-open on PRs for every cell)
`tests/conftest.py` loads `tests/thread_guard.py` (#1263, merged at this HEAD) and `tests/package_attribute_guard.py`,
and `extras_matrix.py`/`check_lane_roster.py` import `scripts/_child_env.py`. None of the three is in
`SHARED_PATHS`, so a PR changing the thread guard runs no extras cell, even though it judges every cell's tests.
Fold: add all three in this PR (a few lines). Better, a fast-suite test that derives the conftest's `from tests import X`
and the helper's `scripts` imports, and asserts each is in SHARED_PATHS.

S6. The measured environment is not the runner's. (fail-closed)
The measurement ran on `python:3.12-slim`, which is Debian, under emulation. `ci_apt_install.sh` refuses non-Ubuntu
(exit 2), so neither the step as written nor the Ubuntu 26.04 glib/girepository stack (gi 1.86, glib ≥2.82) that
PyGObject 3.46 builds and runs against was measured. The u26 check only listed packages. `media_manager` imports
`motion.head_wobbler`, which does `from gi.repository import GLib` at import, so the WebRTC pin needs a working
gi + GLib typelib at runtime. packages.ubuntu.com/resolute shows `libgirepository1.0-dev` Depends on `gir1.2-glib-2.0`,
`libgirepository-1.0-1` and `gobject-introspection`, so `--no-install-recommends` keeps them. That is likely fine but
unmeasured.
Fold: run the full cell (`ci_apt_install.sh` step, pins for both resolutions, install, verify, the 18 tests inside
`ci_netns.sh`) in `maxim-u26` (amd64) before opening the PR, or let the draft PR's cells be the measurement and say so
in the note.

## NITs (all fail-closed: test_extras_matrix / test_lane_rosters would go red)

N1. The matrix must be sorted: `extra: [console, reachy, tts]`, not `[console, tts, reachy]`
(`test_the_matrix_the_table_the_lanes_and_the_markers_agree` asserts `== sorted(M.EXTRAS)`).
N2. The apt step's `if:` must be `matrix.extra == 'reachy' && (github.event_name != 'pull_request' || steps.scope.outputs.run == 'true')`
(`test_only_a_pull_request_consults_scope_and_every_later_step_is_gated_in_the_yaml`). Without the gate, a scoped-out PR
cell would also run apt and could go red for nothing.
N3. `tests/unit/test_lane_rosters.py::ALLOWED_SKIP_PINS` needs `"extras-reachy": 0`, or it raises KeyError. The note
does not list it.
N4. The `latest` cell builds PyGObject and pycairo twice. Both are `mesonpy` sdists, and with no metadata-only path
pip's `--dry-run --report` in `pins` builds the wheels, then the install builds them again. 20 min is probably fine
natively (11 min emulated was one build pass). Record the first run's step timings; do not raise the timeout preemptively.
N5. pip as both baseline and a dependency is handled correctly. reachy-mini's `pip>=26.1` is a transitive requirement,
not a direct one, so `pins` never pins it and `check_pins` never checks it. `closure()` reaches pip through
reachy-mini, and `_BASELINE` already allows it, so no stray. The "Pin" step's `pip install --upgrade pip` (26.3.1 today)
satisfies it before the install. Nothing to fold. A pip <26.1 at install would self-upgrade, which is still fine.
`uvicorn[standard]`'s extras and the Linux markers (PyGObject, pulsectl in; gstreamer-bundle, pycaw out) are evaluated
correctly by `closure()` (extras via `req.extras`, markers on the runner).
N6. Smaller items:
- `test_motion_finite_1496.py::test_the_ws_transport_drops_non_finite_poses` re-imports a second copy of `reachy_mini`.
  Monkeypatch restores only the entries it deleted, so new submodules from the second copy stay in `sys.modules` for
  the later cell tests (contract, speaker). That passed in the cell's order (sorted files, `-k` subset, 21 passed), but
  it is fragile. Snapshot and restore every `reachy_mini*` entry, including ones added during the test.
- The `--require-extras` help text in conftest ("console, sign, tts") and the docstrings of `check_lane_roster.LANES`
  and test_reachy_sdk_contract_1499 ("the extras matrix has no reachy cell yet") go stale.
- ci_netns: nothing the 18 tests need is blocked. Each test fakes or mocks its network (socket_spy, fake Popen,
  MagicMock client), no test reaches D-Bus, and GLib import does not need the session bus, which the namespace masks
  under /run/user.

## Folds (ea, 2026-12-17)

| Finding | Fold |
|---|---|
| S1 latest red on 1.8.4 | the WebRTC pin follows `push_audio_sample` to `AudioBase` when the client no longer defines it; `_appsrc`'s lifecycle checked unchanged in both versions (one `= None`, one `= appsrc`, nothing in `audio_base.py` clears it); `_webrtc_send_chain_ready`'s docstring names 1.8.3 and 1.8.4. 174/174 on the 1.8.4 wheel. No cap, no owner decision. |
| S2 five more SDK ids | all 18 marked; roster generated (18). Decoupling the darwin tests not taken: they patch helpers on the real SDK module, and a fake would duplicate the signature pin. |
| S3 unsound static guard | replaced by the run-time `unmarked_extra_skip` in `tests/conftest.py` (`pytest_runtest_makereport`, xfail excluded); pure tests + a subprocess test; deletion-proved by un-marking one darwin test (the run errors). |
| S4 scope misses | `utils/audio.py`, `_offline.py`, `exceptions.py`, `test_reachy_connection_options.py`, `test_reachy_sdk_pin.py` added. |
| S5 SHARED_PATHS gap | `tests/thread_guard.py`, `tests/package_attribute_guard.py`, `scripts/_child_env.py` added; `test_the_shared_paths_hold_every_repo_module_the_lane_loads` derives the set transitively from the conftest's, helper's and roster script's imports (deletion-proved: dropping thread_guard turns it red). |
| S6 measured on Debian | stated in the note; the draft PR's reachy cells are the Ubuntu measurement. |
| N1 / N2 / N3 | matrix sorted; apt step carries the scope gate; `ALLOWED_SKIP_PINS["extras-reachy"] = 0`. |
| N4 | timeout kept at 20 min; read from the first run. |
| N5 | nothing to fold. |
| N6 | the WS pin uses a snapshot/restore fixture; stale docstrings (contract module, WebRTC pin, `--require-extras` help) refreshed. |
| (fallout) | `test_ci_workflow_shape.py`'s apt-site pin lists extras-matrix twice. |
