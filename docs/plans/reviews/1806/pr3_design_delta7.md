# #1806 PR 3: sixth narrow adversarial round, on §3d v8 (2026-12-14)

The reviewer prototyped the v8 class. D3d7-1 to D3d7-5 and the `try` pin are closed: `pickle` raises; `copy`, `deepcopy`, `asdict`, `astuple`, `replace` and the `extra` deepcopy pattern keep the placeholder; there is no `__dict__`; and there are zero current false positives for the names. **The stop rule was not met**, on one finding.

| Id | Severity | Class | Finding | Fold (§3d v9) |
|---|---|---|---|---|
| D3d8-1 | SHOULD-FIX | fail-open, not deliberate | `dir()` lists the mangled slot descriptor, so `inspect.getmembers`, a `dir`+`getattr` dumper, and `rich.inspect(private=True)` return the text | The descriptor is captured module-private (`_Advertised__TEXT`, which the rule flags) and deleted from the class; two red-gate probes. The reviewer verified this in a prototype |
| D3d8-2 | NIT | fail-closed | "No guessing oracle" overclaims (`Advertised(guess) == adv`, `hash`) | Stated and accepted: a guess is confirmed, the text is never emitted |
| D3d8-3 | NIT | fail-closed | Not immutable in fact; `@final` does not stop a run-time subclass | `__setattr__`/`__delattr__` raise; `__init_subclass__` raises |
| D3d8-4 | NIT | text | Computed attribute names | Added to the stated residual |

A delta-scoped round is owed on the D3d8-1 fold only.
