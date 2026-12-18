# #1806 PR 3: fourth narrow adversarial round, on §3d v6 (2026-12-14)

**The stop rule was not met.** All three v6 folds build: `cli_device`'s outside imports are exactly the three pinned names, and an AST scan finds zero flagged strings or attribute loads outside the allowlist. Each fold still stopped one step short of the positive form.

| Id | Severity | Class | Finding | Fold (§3d v7) |
|---|---|---|---|---|
| D3d6-1 | SHOULD-FIX | fail-open | The pinned surface checks only `from X import name`. It misses a module-object binding (`import maxim.cli_device as cd; cd._peek()`), a star import, and a future lazy entry in `maxim/__init__.py` naming a guarded module | **Bird's-eye stop:** the sixth round to find a new import spelling. Owner decision D37 moves enforcement into the `Advertised` type (placeholder formatting; `.reveal` allowed only in `cli_device.py`/`discovery.py`). The import allowlist stays as a second layer, and this spelling is a stated residual the type covers |
| D3d6-2 | SHOULD-FIX | fail-open | The bare-`"discovery"` call-context clause misses `vars(...)["discovery"]`, `__dict__`, `fromlist`, `attrgetter` and a relative `".discovery"` | As D3d6-1: a residual the type covers |
| D3d6-3 | SHOULD-FIX | fail-open | The handler's positive shape does not pin the enclosing `try` (a second `except` could log) or what `failures` is (a recorder whose `.append` reads `sys.exc_info()`) | The `try` is pinned (one `DeviceConnectRefused` handler, no `else`/`finally`); `failures` is a literal `[]`, bound once |
| D3d6-4 | NIT | fail-closed | `from maxim import <submodule>` must be checked as the submodule | Superseded: no `__init__` surface pin under D37 |

Out of scope, checked at build time: if `read_identity` turned an offline latch into `DeviceUnreachable` chained from `OfflineRefusal`, the per-address handler would swallow it. The build must confirm the latch raises `OfflineRefusal` itself, which is not a `DeviceConnectRefused`, and a test pins it.
