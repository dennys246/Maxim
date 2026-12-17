# #1806 PR 3: seventh narrow adversarial round, on the D3d8-1/D3d8-3 folds (§3d v9) (2026-12-14)

**STOP RULE MET.** The reviewer prototyped the exact fold on Python 3.12.12. None of these reach the text:
- **Introspection:** `dir`, `inspect.getmembers`, `inspect.getmembers_static`, `inspect.getattr_static`, `vars(type(a))`, `vars(a)` (raises), an `__mro__`+`getattr` walk, a `dir`+`getattr` dumper, `pprint`, `rich.inspect(private=True, dunder=True, all=True)`, `rich.pretty`, `asdict`, `json.dumps`.
- **Pickling:** `object.__reduce_ex__(a, 2|4)`, `object.__reduce__`, `copyreg._reduce_ex` and `pickle` at protocols 0–5 all raise. `object.__getstate__(a)` returns `None`.
- **References:** there is no `__weakref__`.
- **Writes:** `object.__setattr__`/`__getattribute__` on the slot name raise, because the descriptor is gone.

`__init__` still sets the value through the captured `__set__`, and copy/deepcopy return `self`. What remains is the stated residual (`gc.get_referents`; `object.__setattr__(a, "__class__", Y)`, a class swap; the captured descriptor, whose name the rule flags).

| Id | Severity | Class | Finding | Fold (§3d v10) |
|---|---|---|---|---|
| D3d9-1 | NIT | fail-closed (nothing emitted) | A second `a.__init__("Z")` overwrites the slot and breaks hash stability | `__init__` raises if the slot is already set; red gate |
| (text) | — | residual | A `__class__` swap through `object.__setattr__` | Named in the residual line |

**The design gate on §3d is closed.**
