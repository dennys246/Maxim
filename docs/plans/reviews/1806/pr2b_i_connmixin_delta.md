# #1806 PR 2b-i (#1958): delta round on the ConnectionMixin move (2026-12-15)

**Why.** CI's coverage ratchet failed on #1958 because `embodied_runtime/selfy.py` is excluded from coverage. Its statement count rose from 531 (the merge-base) to 541, which is over the ledger allowance of 534. This is a `src/` fold made after 2b-i's last round, so it owed a delta-scoped round.

**The fold.** These moved from `selfy.Maxim` to `embodied_runtime/connection.py::ConnectionMixin`, where coverage measures them:
- `_camera_required`;
- the D13′ strict-selection refusal and the §3a required-camera refusal, merged into `_refuse_headless_fallback()`;
- the `_robot_request` and `_robot_selection` class defaults.

selfy keeps one call, with the same rule order and the same messages. selfy.py now has 524 statements. The mixin's methods are tested directly in `tests/unit/test_1806_pr2b_media_required.py`. Deleting either rule in a scratch copy turns tests red: 4 failures for the strict rule, 3 for the camera rule.

**Round** (Executor, Architecture, Wire integrity; the diff only, with probes in scratch copies). No lens found a DO-NOT-MERGE or a SHOULD-FIX.

| ID | Lens | Finding | Disposition |
|---|---|---|---|
| AR-1 / EX-1 / WI-1 | all | The 534 ledger entry's reason still names `_refuse_headless_for_a_strict_selection`, and the allowance leaves 10 statements of slack | Folded. A new append-only `excluded_statements` entry sets selfy.py to 524 and records the move. The ledger is append-only, so the old reason cannot be reworded. `exclusion_head_rules` reports no problems, and `append_only_problem` reports none. |
| AR-2 | Architecture | The docstring carried move history | Folded: it now reads "It lives on the mixin so it is measured." |
| AR-3 | Architecture | The `_Bare` test helper's `__new__` returned another type | Folded: replaced with a plain factory, `_bare_host(mode=None)`. |
| EX-2 | Executor | `getattr(self, 'mode', None)` in the camera message could be `self.mode` | Kept: it matches the mixin's existing `getattr` pattern, and the branch only runs when `mode` is set. |

Other confirmations from the round:
- There is no import cycle; `hardware.config` is already loaded through `hardware.controller`.
- The layer rules allow `embodied_runtime` to import `hardware`.
- The class defaults resolve unchanged through `Maxim`'s MRO, and no other mixin defines these names.
- The reconnect path never reads `_camera_required`, so D16/D19 hold.
- The 13 test hosts of `ConnectionMixin` gain only inert defaults.
- The changelog fragment needs no change.

The folds after this round touch a docstring, a test helper and the ledger JSON, with no behaviour change, so no further round is owed.
