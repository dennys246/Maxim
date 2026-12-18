# #1806 PR 3: adversarial design pass on §3d v1 (2026-12-14)

The reviewer worked read-only on §3d v1 and D31–D34, against reachy_mini 1.8.3 and zeroconf 0.150.0 as installed. Folded into §3d v2; D3d-1 became owner decision D35.

| Id | Severity | Class | Finding | Fold |
|---|---|---|---|---|
| D3d-1 | DO-NOT-BUILD | fail-open, new | Caps applied after an unbounded SDK call. darwin: one `dns-sd -L` child (0.5–1.5 s) per browsed name, plus an untimed `getaddrinfo` on the attacker-chosen SRV host when TXT has no `address`. Linux: `get_service_info` (3 s) on the browser thread, and `cancel()` joins with no timeout, so a PTR-only flood costs ≈ 3·N s | D35: own zeroconf listener on Linux; darwin bounded by Maxim's own loop over `_dnssd_browse`/`_dnssd_resolve`; the getaddrinfo residual stated |
| D3d-2 | SHOULD-FIX | fail-open, new | `dial_address_refusal(local_link=False)` admits public addresses, so a TXT `address` or A record steers a TCP dial to any host; looser than the REST read's private policy | Private/CGNAT-only filter in step 3 |
| D3d-3 | SHOULD-FIX | fail-open, partly covered | 16+ pin-claiming records push the real robot past the caps; one impostor echoing the public id over REST becomes "one match", silently disabling D32's divergence refusal | A truncated report, or more qualifying than verified, refuses |
| D3d-4 | SHOULD-FIX | fail-open, new | `add` with no host lists advertised rows that an impostor can clone | REST-verified rows only, capped; same id at two robots refuses; duplicate names flagged |
| D3d-5 | SHOULD-FIX | fail-open, new | M106 as a layer denylist misses `maxim.devices` lazy access, unlisted layers, the field-read half, and exception text | Allowlist; `.devices` rule extended; new exception text carries no advertised strings; residual row |
| D3d-6 | SHOULD-FIX | fail-open, new | A names-exist guard does not prove the private helpers never dial | Behavioural guard with stubs and a socket spy |
| D3d-7 | SHOULD-FIX | fail-open, new | `timeout` unvalidated; the latch residual is as long as `timeout` | Finite, in (0, 30] |
| D3d-8 | SHOULD-FIX | fail-closed, covered | §4.2, §6 and D32 contradict §3d (operator picks; re-verify before write; types' module; "before find_robots") | Text amended; re-read after confirm |
| D3d-9 | NIT | fail-closed, covered | `relocate`'s offline refusal must chain `OfflineRefusal`; census sites; per-candidate handler narrow | Folded |
| D3d-10 | NIT | covered | TXT key allowlist; Rich escape where rendered; duplicate names | Folded |
| D3d-11 | NIT | fail-closed, new | One robot on two interfaces always reads as divergent | Fold by REST `wlan_ip` |
| D3d-12 | NIT | — | Copy the live list; non-`OSError` zeroconf errors; `hostname:`-only entries | Own listener (no live list); `zeroconf.Error` mapped; `hostname:` kept, `host:` overrides, said in context |

Verdict (reviewer): not buildable before the folds; D3d-1 needs an owner decision (taken: D35); a delta round on §3d is owed.
