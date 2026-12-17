# #1806 PR 3: narrow adversarial round on §3d v3, D3d2-1 to D3d2-4 (2026-12-14)

**The stop rule was not met.** The reviewer confirmed that D3d2-1 and D3d2-2 are closed and that D3d2-3 is buildable. Everything below is folded into §3d v4. One more narrow round is owed, on D3d3-1 and D3d3-2.

| Id | Severity | Class | Finding | Fold (§3d v4) |
|---|---|---|---|---|
| D3d3-1 | SHOULD-FIX | fail-open as specified, covered (D3d-5) | The "typed failure literal" does not exist on `read_identity`'s exceptions. An implementer would derive it from `str(e)`, or chain the final error `from` the last one, and REST text would reach the message or a traceback | Simpler than the reviewer's `refusal_kind` proposal: record `type(e).__name__` only, never the message or args; raise `from None`; log by class name; an AST guard on the handler |
| D3d3-2 | SHOULD-FIX | fail-open, new with the fold (D3d-5) | The `hardware/` allowlist admits its package `__init__.py` files, so a re-export there is reachable from unlisted modules (`tools/reachy.py` etc.), and `r.discovery` escapes the `.devices` rule | The package `__init__.py` files are excluded from the allowlist (except `devices/__init__.py`); the attribute rule covers `.discovery`; planted proofs for both; first-run additions listed with reasons |
| D3d3-3 | NIT | fail-closed | Records claiming another id are skipped silently (TXT `unit_id` ≠ REST id is unverified); step 2's catch scope is unstated | Counted as `skipped_other_claim`; step 2 catches only `DeviceConnectRefused` |
