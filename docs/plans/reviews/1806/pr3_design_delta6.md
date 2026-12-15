# #1806 PR 3: fifth narrow adversarial round, on §3d v7 (D37's `Advertised` type) (2026-12-14)

**The stop rule was not met, but the round converges.** The reviewer prototyped the class as specified. The planted text did not appear through `str`, `repr`, f-strings, `%`, `format`, `json.dumps(default=str)`, `asdict`, `pprint`, Rich `pretty_repr`, `logging` (args, mapping, or the object as the message), `vars`/`dir`, `bytes`, `iter` or `os.fspath`. `join` and `+` raise. The D3d6-3 fold is closed.

| Id | Severity | Class | Finding | Fold (§3d v8) |
|---|---|---|---|---|
| D3d7-1 | SHOULD-FIX | fail-closed (CI red) | `.reveal` already matches `simulation/dm_runtime.py` (`entity.reveal(item_name)`) | A unique name, `reveal_advertised_text`; the build greps it |
| D3d7-2 | SHOULD-FIX | fail-open | `getattr(x, "reveal")()`, `methodcaller`, `attrgetter` | String constants equal to the name, or starting with `_Advertised__`, are flagged; a planted proof |
| D3d7-3 | NIT | fail-open (deliberate code) | Another `class Advertised` can write `o.__text`, which mangles into the slot | Any `ClassDef` named `Advertised` outside `discovery.py` is flagged |
| D3d7-4 | SHOULD-FIX | fail-open (low) | `pickle`, `__getstate__` and `__reduce_ex__` expose the slot | Both raise; `__copy__`/`__deepcopy__` return `self`; `@final`, no `str` subclass; red-gate additions |
| D3d7-5 | NIT | fail-closed | `a == "guess"` is an oracle | `__eq__` only against `Advertised`; no ordering |
| (NIT) | — | fail-closed | The `try` pin should refuse `except*` | `ast.Try`, never `ast.TryStar` |
