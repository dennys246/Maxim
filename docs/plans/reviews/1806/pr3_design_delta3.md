# #1806 PR 3: second narrow adversarial round, on §3d v4's D3d3-1 and D3d3-2 folds (2026-12-14)

**The stop rule was not met.** Both folds build: no `hardware/` `__init__.py` imports a guarded module, and the `.discovery` attribute rule flags no existing code. Each fold left a fail-open path of its own class.

| Id | Severity | Class | Finding | Fold (§3d v5) |
|---|---|---|---|---|
| D3d4-1 | SHOULD-FIX | fail-open (D3d3-2's class) | Ordinary allowlisted modules re-bind guarded modules and names (`hardware/reachy/controller.py` binds `reachy_identity`/`reachy_probe`; `hardware/config.py` binds `devices_types` names). So `from maxim.hardware.reachy.controller import reachy_identity`, or `import maxim.hardware.reachy as r; r.identity`, escapes the rule | **The bird's-eye stop:** this is the third round in a row that found a new path around M106. Owner decision D36 rescopes PR 3's M106 to the discovery half, which gets an exact allowlist, bound-name tracking for its names, and planted proofs. The REST-text half, which predates PR 3, moves to its own backlog row, starting from this finding's approach |
| D3d4-2 | SHOULD-FIX | fail-open (D3d3-1's class, the log path) | `logger.exception`, `exc_info`, `traceback.*`, `sys.exc_info`/`sys.exception`, and a bare `raise` all reach the exception without naming it; a raise inside the handler keeps `__context__` | The AST guard covers each of these, and the refusals are raised after the loop |
| D3d4-3 | NIT | fail-closed | The `__init__` exclusion named only two files | "Every `__init__.py` under `hardware/`" |
