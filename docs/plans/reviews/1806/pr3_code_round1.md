# #1806 PR 3: code review round 1 (Executor, Architecture, Wire integrity) on the build (2026-12-14)

**Scope:** the build commit 6a98cdd63 (discovery, `relocate`, host-less `add`, `maxim discover`) on top of the §3d
design (f3f16a955). Three parallel readers, each probing in a scratch copy, with no network and no robot. **No
DO-NOT-MERGE.** 7 SHOULD-FIX, 17 NIT. Every finding is folded on this branch. One residual (WI-4's CI half) is filed,
not folded, for the reason given in its row.

Mutation and deletion probes for the folds ran in scratch copies. Each guard named below goes red with its mechanism
removed: WI-2's `except DeviceConfigRefused: raise`, EX-5's add cap moved to `> VERIFY_MAX + 1`, the `read_candidates`
handler with `logger.info(str(e))` added, and the offline-latch census drivers.

## Executor

| Id | Severity | Finding | Fold |
|---|---|---|---|
| EX-1 | SHOULD-FIX | On Linux, one spoofed PTR alias outside the service type made `get_service_info` raise `BadTypeInNameException` and killed the whole discovery | `_NameRecorder(suffix=...)` drops names outside the type (counted dropped). A `BadTypeInNameException` on one name is one unresolved, logged. Tests: `test_zeroconf_a_spoofed_alias_is_dropped_and_a_bad_name_is_unresolved` |
| EX-2 | SHOULD-FIX | On macOS, an over-long escaped label made the SDK's `_dnssd_resolve` raise `UnicodeError` (a `ValueError`), uncaught | `(ValueError, OSError)` on one name is one unresolved, logged; `OfflineRefusal` still propagates. Tests: `test_dnssd_unresolved_and_unicode_errors_are_counted`, `test_dnssd_offline_refusal_from_a_resolve_propagates` |
| EX-3 | SHOULD-FIX | Deleting either browse's offline recheck (D3d2-6) left every test green | Tests drive the real browse functions with the latch flipped mid-browse: `test_zeroconf_offline_after_the_browse_resolves_nothing`, `test_dnssd_offline_after_the_browse_resolves_nothing` |
| EX-4 | SHOULD-FIX | Unresolved counting (D3d2-1) was untested: dns-sd `None`, the zeroconf deadline, the line cap | `test_dnssd_unresolved_and_unicode_errors_are_counted`, `test_zeroconf_deadline_counts_every_name_unresolved`, `test_an_add_line_past_the_line_cap_is_counted` |
| EX-5 | NIT | Two mutations survived: the add cap moved to `> cap + 1`, and `confirm(...) is not True` loosened to `not confirm(...)` | The add test gives all `VERIFY_MAX + 1` addresses verifying answers and asserts none is read. `test_only_true_confirms` covers a `"yes"` answer |
| EX-6 | NIT | The dns-sd browse child's stdout pipe was never closed | Closed after the reader joins. `test_the_dns_sd_pipe_is_closed`. The SDK's own `-L` children are a residual, named in the brief (WI-7) |
| EX-7 | NIT | Addresses past the raw per-record slice were cut silently | `_Raw.over_cap` is counted into `dropped_addresses`. `test_addresses_past_the_raw_cap_are_counted` |
| EX-8 | NIT | `"²".isdigit()` is true, so `int()` raised at the pick prompt | `isdecimal()`. `test_add_without_a_host_a_non_pick_adds_nothing` (parametrized) |
| EX-9 | NIT | `discover_timeout` was validated only after the current-address REST read | Same fold as AR-7 |

## Architecture

| Id | Severity | Finding | Fold |
|---|---|---|---|
| AR-1 | SHOULD-FIX | The host-less `add` did its own identity reads, cap and grouping, a second copy of `relocate`'s | One reader in `devices/_read.py`: `read_candidates`, `robots_by_id`, `robot_literal`, `VERIFY_MAX`. `relocate` and `cli_device._verified_rows` both call it, and the AST handler guard now pins `read_candidates` |
| AR-2 | SHOULD-FIX | ARCHITECTURE.md named neither discovery nor the two new audit rules (one widens who may reference `maxim.devices`) | Both bullets updated |
| AR-3 | SHOULD-FIX | The CC3 path (a) roster missed `DiscoveredDevice`, `DiscoveryReport`, `RelocateContext` | Roster updated |
| AR-4 | NIT | `truncated` is a property, so `asdict()` omits it, and `extra={"truncated": ...}` was not refused | `__post_init__` refuses the key; the docstring says serialisers must call the property. `test_truncated_is_refused_as_an_extra_key` |
| AR-5 | NIT | First cross-module import of `devices_types`' private `_check_extra`/`_ReadOnlyDict` | Note at their definition naming the discovery importer |
| AR-6 | NIT | `Advertised`/`DiscoveredDevice` reached through public types but were neither exported nor documented | Exported from `maxim.devices`; stable_api.md names them and `reveal_advertised_text` |
| AR-7 | NIT | `relocate(..., discover_timeout=nan)` dialled the robot before raising | Both timeouts go through `discovery.validate_timeout` before any dial. `test_bad_timeouts_refuse_before_any_probe` |
| AR-8 | NIT | `_stop`'s post-kill wait could raise a raw `TimeoutExpired` out of `discover` | Wrapped into `DiscoveryUnavailable` |
| AR-9 | NIT | §3d's "no `ReachyMini` session" lint had no test | `test_no_robot_session_is_opened_by_discovery_code` (AST, four modules) |

## Wire integrity

| Id | Severity | Finding | Fold |
|---|---|---|---|
| WI-1 | SHOULD-FIX | On a base install, `discover`, `relocate` and host-less `add` ended in an `ImportError` traceback (exit 1) | `_require` turns `OptionalDependencyError` into `DiscoveryUnavailable` carrying the extra's install hint (exit 2). `test_a_missing_extra_is_discovery_unavailable`, `test_discover_without_the_extra_exits_2_with_the_install_hint` |
| WI-2 | SHOULD-FIX | A proxy refusal (`DeviceConfigRefused`) at the correct current address was read as "moved" and led to a browse; refusals at every candidate became `DeviceUnreachable` | Step 2 re-raises `DeviceConfigRefused`. When every candidate refused that way, `relocate` raises `DeviceConfigRefused` with the NO_PROXY hint. `test_a_proxy_at_the_current_address_propagates_without_browsing`, `test_every_candidate_refused_by_a_local_setting_is_a_config_refusal` (deletion probe: red) |
| WI-3 | NIT | `DeviceUnreachable`/`DeviceIdentityError` hints did not name the new recovery verb, and the offline refusal had no hint | Both hints name `maxim device relocate <name>`; the offline refusal carries its own |
| WI-4 | NIT | The SDK `_dnssd_resolve` pin skips in CI (no `reachy` extras cell), so a rename would surface as a macOS traceback | Code: the helper is fetched with `getattr`, and a missing one is `DiscoveryUnavailable` (`test_dnssd_a_renamed_sdk_helper_is_discovery_unavailable`). **CI half filed, not folded.** A `reachy` extras cell needs PyGObject built from source plus apt build inputs. It is CI infrastructure that predates this PR and covers every existing SDK pin. Deferred because: too-large (CI cell, apt prerequisites, scope script) |
| WI-5 | NIT | Duplicated logic: the mesh.yml read and its error tuple, the one-robot grouping, two caps of 4 | Grouping and cap: AR-1's fold. Mesh read: `hardware.config.mesh_node_names(why=...)` is the one reader; `mesh_name_claim` and `maxim discover` call it |
| WI-6 | NIT | `_discovery_reach` matches a `.devices` attribute load on any receiver | Kept deliberately (fail-closed, over-reports); documented in the rule's docstring |
| WI-7 | NIT | The brief did not name discovery.py or the SDK's unwaited `dns-sd -L` children | embodiment.md residual line |

A delta-scoped round on the fold diff follows (CLAUDE.md: any `src/` fold after a round gets one).

# Delta round 1 on the folds above (2026-12-14)

**Scope:** the staged fold diff over 6509192b4 (17 files, +593/−148), the same three lenses, each probing in a
scratch copy. **Stop rule NOT met.** Executor and Wire integrity found the same new SHOULD-FIX independently
(DX-1 = DW-1), so it is cross-confirmed. Architecture found 4 NITs. Every finding below is folded, so a second
delta round on these folds is owed.

| Id | Severity | Finding | Fold |
|---|---|---|---|
| DX-1 = DW-1 | SHOULD-FIX | The WI-2 fold re-raised every `DeviceConfigRefused` at step 2. That class also covers an SDK version mismatch (era, minor drift), which depends on whichever daemon now answers at the old address. If DHCP gives rosie's old address to a robot on another daemon minor, relocate stops without searching and advises `pip install "reachy_mini==<that robot's version>"`, a message that carries daemon text. The step-4 "local setting" verdict had the same blind spot | New `DeviceLocalRefused(DeviceConfigRefused)` for a refusal no robot at any address could pass: `identity.proxy_refusal` (both branches) and `transport_error`'s `sdk_missing`. Step 2 re-raises only that class, so a version mismatch searches. The step-4 verdict is `_read.refused_locally`, which matches that class only. Tests: `test_another_robot_on_another_sdk_at_the_old_address_still_browses`, `test_no_local_sdk_at_the_current_address_refuses_without_browsing`, `test_version_mismatches_everywhere_are_not_a_local_setting` |
| DX-2 | NIT | The aggregate's `all`/`not others` conditions were untested | Two mixed-case tests (one proxied candidate plus another robot, or plus an unreachable address) expect `DeviceUnreachable` |
| DX-3 | NIT | The bare-type clause in `_NameRecorder` was dead: a bare type already fails `endswith` | Replaced by the real gap, a name equal to the suffix (an empty instance label). The test covers both |
| DX-4 | NIT | Only the `UnicodeError` half of EX-2 was tested | Test parametrized with an `OSError` |
| DX-5 | NIT | The AR-8 wrap was untested and, when it raised, skipped the reader join and the pipe close | `_stop` in try/finally, so the join and the close always run. `test_a_dns_sd_that_will_not_die_is_refused_and_its_pipe_closed` |
| DX-6 | NIT | The WI-3 hints were untested | `test_the_offline_refusal_says_what_to_do`, `test_relocate_hints_are_scoped_to_network_entries` |
| DX-7 | NIT | The host-less add never tested that it prefers a verified `wlan_ip` | `test_add_without_a_host_saves_the_verified_wlan_ip` |
| DX-8 | NIT | The `mesh_node_names` warning was untested | `test_an_unreadable_mesh_file_is_a_warning_for_discover` |
| DW-2 | NIT | Same root cause as WI-2, at the second caller of the shared reader: behind a proxy, the host-less add gave the mDNS/Local-Network hint | `_verified_rows` returns `refused_locally(...)`, and the add prints the proxy/SDK fix. `test_add_without_a_host_behind_a_proxy_names_the_proxy` |
| DW-3 | NIT | The relocate sentence in the `DeviceUnreachable`/`DeviceIdentityError` hints also showed for tunnel and onboard entries, which relocate refuses | Scoped to "a network entry (not a tunnel or onboard one)". A failed re-read after confirming still points at relocate, which is right after a race |
| DA-1 | NIT | `cli_device` imports the private `devices._read` | Kept: the host-less add is CLI-only (owner D34). ARCHITECTURE.md now names `cli_device` as the one importer outside `devices/` |
| DA-2 | NIT | The AR-4 fold special-cased `truncated`; `ProbeOutcome(extra={"reachable": …})` was accepted | `_check_extra` refuses any property name (fields plus properties along the MRO), and `ProbeOutcome` now uses it. The special case is gone. `test_a_property_name_is_refused_as_an_extra_key_everywhere` |
| DA-3 | NIT | ARCHITECTURE.md said `discover` shares the REST reader, and still called `mesh_name_claim` the mesh.yml reader | Reworded |
| DA-4 | NIT | The CC3 roster said the discovery types are "NOT picklable"; only a value holding an `Advertised` refuses | Reworded |

Probes: each delta fold's mechanism was removed in a scratch copy, and a test went red each time. The eight
removals were: the wide re-raise restored; the aggregate widened to `DeviceConfigRefused`; `all` turned into `any`;
`sdk_missing` set back to the plain class; the CLI's local flag ignored; the empty-label clause removed; the stop's
try/finally removed; and properties dropped from `_check_extra`.

# Delta round 2 on the delta-1 folds (2026-12-14)

**Scope:** the unstaged diff over the delta-1 state (15 files, +267/−52), plus the parent branch's one-test fix
(below). The same three lenses ran. **Stop rule NOT met:** each lens found one new SHOULD-FIX. All findings are
folded, so a third delta round is owed.

| Id | Severity | Finding | Fold |
|---|---|---|---|
| EX2-1 | SHOULD-FIX | The DX-1 narrowing gave the false DHCP verdict to the commonest version case. Example: rosie has not moved, but her daemon minor does not match the local SDK. `read_identity` refuses on the version before it compares the id, so every refusal is a plain `DeviceConfigRefused`, and relocate said "no address reports its id, check DHCP / repin". The new DX-1 test pinned that wrong verdict (its candidate WAS rosie) | Three-way verdict in `_read.refusal_kind`: `"local"` → `DeviceLocalRefused` (NO_PROXY/install); `"config"` → plain `DeviceConfigRefused`, version-neutral, "run `maxim device check <name>`; the robot may not have moved"; otherwise `DeviceUnreachable`. Test retargeted, and the not-moved-but-drifted and local-plus-version cases added |
| EX2-2 | NIT | The host-less add with only a drifted robot gave the mDNS hint | `_verified_rows` returns the kind; the add prints the local or the SDK-version cause |
| EX2-3 = DW2-1 | SHOULD-FIX (Wire) | No test pinned the real `proxy_refusal`'s class: every relocate/CLI test stubbed it, and pr1b only matched text. Reverting both branches left all 1426 tests green | pr1b's proxied connect raises `DeviceLocalRefused`; the unanswered branch asserts `type(...) is DeviceLocalRefused`. The reversion probe goes red |
| EX2-4 = DA2-1 = DW2-3 | SHOULD-FIX (Architecture) | `DeviceLocalRefused` claimed "no local SDK", but the pinned connect (missing SDK), its pre-1.5 era gate and the reconnect (SDK gone mid-run) still raised the plain class. `transport_error` kept a pre-1.5 local SDK plain, though every daemon refuses it | All three sites raise `DeviceLocalRefused`. `transport_error` classes `sdk_missing` or a local SDK < 1.5 as local. pr1b tests are tightened (the tunnel case stays plain as the control). The changelog and `cli.py` docstring now match |
| EX2-5 = DA2-3, DA2-5 | NIT | The `_check_extra` comment named `sem.py` (it has its own check), and the message said "declared fields" for a property clash | Comment and roster fixed; message is "fields or properties" |
| DA2-2 | NIT | The parent and `transport_error`/`pinned_refusal` docstrings did not describe the split | Reworded |
| DA2-4 | NIT | `DevicePin(extra={"is_pinned": …})` was accepted | `_check_extra` moved above `DevicePin` and used there; test extended |
| DA2-6 | NIT | The verdict compared exact class names, so a later subclass would silently stop counting | `_class_names` walks the subclasses; `test_refusal_kind_counts_a_later_subclass` |
| DW2-2 | NIT | Two stubs returned the old class | They return `DeviceLocalRefused` |

**Parent branch (#1962, 2b-ii):** its CI `unit-tests` failed on
`test_media_start_runs_before_the_agentic_runtime_can_speak`. 2b-ii's touch-rule extraction moved the agent-loop
start into `_start_agentic_unless_head_still`. The guard now asserts the media start precedes that helper and that
only the helper starts the runtime. The Executor confirmed it is still a real guard: a reorder turns it red.

Probes: each fold's mechanism was reverted in a scratch copy, and a test went red each time. The ten reversions
were: the proxy class (both branches); the connect's, era gate's and reconnect's subclass; the subclass walk;
`DevicePin`'s check; the `"config"` verdict; the pre-1.5 rule; the CLI's kind branch; the config-subset rule.

# Delta rounds 3 and 4 (2026-12-14/15)

**The same family, narrowing (convergence, not divergence).** Every SHOULD-FIX in rounds 2–4 asks one question:
how to read a refusal that `read_identity` raises after the status read but before the id compare. Each round
found a site the previous fold left out, so round 4's fold puts the whole rule in one function
(`_read.refusal_kind(failures, *, answered, current=None)`).

**Round 3:** Executor found 2 SHOULD-FIX and 3 NIT; Architecture 1 SHOULD-FIX and 5 NIT; Wire met the stop rule
(3 NIT). All are folded.

| Id | Severity | Finding | Fold |
|---|---|---|---|
| EX3-1 = DA3-1 | SHOULD-FIX | Step 2's version refusal never reached the verdict: rosie drifted, not advertised → "check DHCP". The verdict also needed every failure to be config and no other robot, so a version refusal beside an unreachable address or another robot still got DHCP | Step 2 returns its refusal; the verdict reads it (`current=`); a version refusal ANYWHERE gives the config verdict. Tests for each case |
| EX3-2 | SHOULD-FIX | A pre-1.5 (and a missing) local SDK at the current address was re-raised as is, and its message carries the daemon's version (`==<version>`) | Step 2 raises a fresh `DeviceLocalRefused` from literals (address, class name), with no context. Planted-marker tests for both causes, CLI stderr included |
| EX3-3 | NIT | The `< (1, 5)` boundary was untested | (1,5)/(1,6) row |
| EX3-4 | NIT | "May not have moved" misleads when the drifted daemon is another robot | Hint: "That daemon may be <name> itself…; if it is another robot, check your network or DHCP" |
| EX3-5 = DA3-4 = DW3-3 | NIT | Docstrings omitted pre-1.5; lines over 120 columns | Reworded and rewrapped |
| DA3-2 | NIT | Approach note §3d steps 2 and 5 still described the old verdict | Amended |
| DA3-3 | NIT | ARCHITECTURE.md named `refused_locally` | Renamed |
| DA3-5 | NIT | The 1.5 pivot rule had a third copy | `probe.sdk_pre_pivot`, used by `_era`, `_sdk_era_refusal`, `transport_error` |
| DA3-6 = DW3-1 | NIT | Changelog missed the config verdict; the SDK sites inherited a NO_PROXY-first hint | Changelog clause; `DeviceLocalRefused.fix_hint` is cause-neutral |
| DW3-2 | NIT | `relocate`'s docstring missed the config verdict | Added |

**Round 4:** Executor found 2 SHOULD-FIX (both fail-closed, EX4-1 in an already-covered class) and 4 NIT;
Architecture and Wire met the stop rule (6 and 3 NITs, all fail-closed and already covered). All are folded.

| Id | Severity | Finding | Fold |
|---|---|---|---|
| EX4-1 | SHOULD-FIX | The proxy rule (`DeviceLocalRefused`) also runs before the id compare, so a proxied address can hide the pin like a version refusal. Proxied plus an unreachable address or another robot still got "check DHCP"; two DX-2 tests pinned that | `refusal_kind`: version-like config anywhere → config; else every candidate local and nothing answered → local; else any local → config; else none. The two DX-2 tests are repointed (still "not local", now also "not DHCP") |
| EX4-2 = DA4-1 = DW4-1 | NIT | The add's config message said "refused every address" for a mix | "refused an address listed above before its id could be read" |
| EX4-3 | SHOULD-FIX (test gap) | The CLI's suppression branches survived mutation | The rule moved into `refusal_kind(answered=...)`; CLI tests for proxy- and drift-beside-unreported; the `answered` reversion probe goes red |
| EX4-4 | NIT | `sdk_pre_pivot` returned `bool`, so mypy (off the public list) flagged `controller.py`; `None` was untested | `TypeGuard[tuple[int, int]]`; `test_sdk_pre_pivot_is_false_for_no_sdk` |
| EX4-5 = DA4-5 | NIT | The old address was dialled and listed twice | Dropped from the candidates when step 2 already read it; test asserts one probe |
| EX4-6 | NIT | Step 2's local re-raise hint was untested | Asserted |
| DA4-2 | NIT | Each caller added its own "nobody else answered" guard | Moved into `refusal_kind(answered=...)`; each caller is one line |
| DA4-3 | NIT | The changelog said "not to your network or DHCP" | "first … rather than going straight to your network or DHCP" |
| DA4-4 | NIT | `_local_names` re-derived the local rule | Deleted; step 2 uses `refusal_kind` |
| DA4-6 = DW4-3 | NIT | `pinned_refusal` docstring line at 159 columns | Rewrapped |
| DW4-2 | NIT | Step 2's handler is not under the AST shape guard | Stated in §3d step 2: behaviour tests (planted marker, no `__context__`) guard it |

Probes for rounds 3 and 4: each mechanism was reverted in a scratch copy and a test went red. Round 3 reverted the
`"config"` branch, the pre-1.5 rule, the CLI kind branch and the config-subset rule. Round 4 reverted the
local-hides-the-pin branch, the candidate dedupe, the CLI's `answered`, the `current` input and the `not answered`
guard.

# Delta round 5 on the round-4 folds (2026-12-15)

One reviewer covered the Executor and Wire integrity lenses on the ~330-line delta. It enumerated every step-2 ×
candidate combination, planted daemon text, and ran mypy on the three `sdk_pre_pivot` callers and 14 mutations.
**Stop rule not met:** two SHOULD-FIX findings, both caused by EX4-5's dedupe (a NIT fold). Both are folded by
**removing that dedupe**.

| Id | Severity | Finding | Fold |
|---|---|---|---|
| R5-1 | SHOULD-FIX (fail-closed, already-covered class) | The dedupe took the old address out of the "local" rule's view. An old address refused for a non-version cause, beside proxied candidates, flipped to "a local setting refused every discovered address", and its own `tried` list contradicted "every" | Dedupe removed. `test_a_non_version_refusal_at_the_old_address_beside_local_candidates_is_not_every_address` |
| R5-2 | SHOULD-FIX (fail-closed, new class) | A robot that never moved but missed step 2's read while booting was no longer read again, so it got "check DHCP" instead of "nothing to relocate" | Dedupe removed: the discovered old address gets a second read. `test_a_robot_that_missed_step_2_while_booting_is_found_at_its_old_address` |
| R5-3 | NIT | The approach note's "not read again" held only for a `host:` literal | Sentence replaced (the address IS read again, and why) |
| R5-4 | NIT | Two equivalent mutants (the current address can never be local; `kind` is read only without rows) | None needed |

**EX4-5/DA4-5 declined:** listing the old address twice in a refusal is cosmetic, and the re-read is a real retry.
Both R5 tests go red with the dedupe restored. No further round is owed: apart from comments, `_write.py` is now
the round-5-reviewed tree minus the dedupe line, and the reviewer probed that no-dedupe variant (p1/p2 → config
verdict, p4 → "nothing to relocate").
