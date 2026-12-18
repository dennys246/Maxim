# #1806 PR 3: adversarial delta round on §3d v2 (2026-12-14)

This was a read-only review of §3d v2, D35, and the edits to §4.2, §6 and §7 (reachy_mini 1.8.3, zeroconf 0.150.0). **The stop rule was not met:** D3d2-1 to D3d2-4 are fail-open findings in classes already covered. There is no DO-NOT-BUILD. The reviewer confirmed that the folds for D3d-2, -6, -7, -8, -9, -10 and -12 hold, and that D35's record-only listener closes the `cancel()` stall. Every finding below is folded into §3d v3. A narrow round on D3d2-1 to D3d2-4 is owed.

| Id | Severity | Class | Finding | Fold (§3d v3) |
|---|---|---|---|---|
| D3d2-1 | SHOULD-FIX | fail-open, covered (D3d-3) | Names that are browsed but cut by the deadline (or that resolve to nothing) are not counted. A stall flood that answers first pushes the robot's name past the deadline, which leaves an echoing impostor as the single match | `unresolved_records`; `truncated` covers four counts; darwin's worst case per resolve is stated |
| D3d2-2 | SHOULD-FIX | fail-open, covered (stated echo residual) | Instance-name shadowing: zeroconf's cache-flush, or the SDK's last-wins `dns-sd` parse, hides the real robot | `relocate` reads the current `host:` first; the shadowing residual is stated, with the operator context as the last control |
| D3d2-3 | SHOULD-FIX | fail-open, covered (D3d-5) | `maxim.devices` is still on a layer denylist; the `__init__.py` and `cli*` allowlist entries are globs | `maxim.devices*` goes under the allowlist; exact paths; a planted re-export in the proof |
| D3d2-4 | SHOULD-FIX | fail-open, covered (D3d-5) | The per-address "typed reasons" are `read_identity` messages that embed REST text | Class name plus the typed failure literal only |
| D3d2-5 | SHOULD-FIX | fail-closed, covered (D3d-1) | darwin `_dnssd_browse` buffers without bound and dedupes in O(n²); the deadline is checked only between resolves | Maxim owns the `dns-sd -B` child and its capped reader; the deadline is checked before each resolve, with the overrun stated; a flood case in the guard |
| D3d2-6 | NIT | fail-closed | A mid-call latch on Linux gives an empty report (zeroconf swallows the refused `sendto`); on darwin `OfflineRefusal` escapes raw | Re-check after the browse and the resolves; `DiscoveryUnavailable` chained |
| D3d2-7 | NIT | fail-open (bounded), covered (D3d-2) | "Same policy as private" was wrong (RFC 1918 + CGNAT is stricter); a CGNAT dial residual | Wording fixed; the residual is stated |
| D3d2-8 | NIT | fail-closed | The `wlan_ip` that is kept may be an unverified literal | Kept only if verified; the re-read is at that literal |
| D3d2-9 | NIT | fail-closed | `add` with no host lists unreported rows that `add` refuses | Shown and labelled, not pickable; never an implicit `unpinned` |
