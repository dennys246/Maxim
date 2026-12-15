# #1806 PR 3: third narrow adversarial round, on §3d v5 (M106 discovery half, D3d4-2) (2026-12-14)

**The stop rule was not met.** The allowlist builds: outside `devices/`, the only code imports of `maxim.devices` are `cli_device.py` and the lazy entry in `src/maxim/__init__.py`, and `utils/audit.py` names it as strings. D36's scope is not reopened. Every fold below replaces a deny-list with a positive form.

| Id | Severity | Class | Finding | Fold (§3d v6) |
|---|---|---|---|---|
| D3d5-1 | SHOULD-FIX | fail-open | A function defined in an allowlisted, non-guarded module (e.g. a `cli_device` helper returning `discover().devices`) is importable from anywhere | A pinned export surface per allowlisted, non-guarded module, plus a planted proof. Passing a value onward at run time is stated as a data-flow residual |
| D3d5-2 | SHOULD-FIX | fail-open if read narrowly | `getattr(maxim, "devices")`: the lazy dict entry is not an import binding | The string clause names the §3b (d) set; a bare `"discovery"` is flagged only as a `getattr`/`import_module`/`__import__` argument; exact dotted-name matching; a planted proof |
| D3d5-3 | SHOULD-FIX | fail-open (the third growing deny-list) | A helper called from the handler can log the live exception (`sys.exc_info`, `logger.exception`, `traceback`); so can `locals()`/`vars()` | A positive shape: the handler body is exactly `failures.append((addr, type(e).__name__))` [+ `continue`] |
