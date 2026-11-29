# Coverage rise approach, round 2: adversarial delta on v2 (2026-11-28)

**Verdict: BUILD-WITH-FIXES.** The probe ran in a scratch copy with both comparisons changed:
`test_lint_coverage.py` gave 7 failed and 344 passed.

**What checked out:**
- **Q1, the bound holds.** The head rule compares the measurement with the committed percent, so the slack is a
  property of the current state, not a sum of PR deltas.
  - `changed_floor_problems` keeps LOWERING exact.
  - A raised pin must be at least `round_down(m − k)`.
  - The M60a `K_MIN` slack applies only to `missing`, which the head rule never reads.
  - So the slack is band + 2k per scope, and it does not accumulate.
- **Q2, the band sites.** Only two places compute "rose": `floor_head_rules` and the `--pins-from-run` "rose"
  line. The nightly, `--merge-floors`, prepr and `_reuse_wiring_rules` compute none.
- **Q3, the evidence table recomputes.** simulation and overall pass; hardware still fails.
- **Q5, M60's findings.** D1, D2 and S1–S7 are not reached.

**Findings:**
1. **SHOULD-FIX. k in points explodes on small scopes.** At the `K_MIN` floor, `stall_detector.py` (about 253
   statements) would get 1.97 pt, and a 50-statement file floor 10 pt or more. That widens what per-file floors
   exist to prevent. **Folded in v3:** the upper allowance is `min(k in points, TICK)`.
2. **SHOULD-FIX. No channel for the NOTE.** `floor_head_rules` returns failures only. **Folded:** the build adds a
   separate return value, printed by the caller.
3. **SHOULD-FIX. Seven existing tests flip** (fixture scopes of 10 to 100 statements). **Folded:** they are listed,
   and the rule is to enlarge the fixtures and never loosen an assertion.
4. **SHOULD-FIX. The tolerance would suppress M22/#1645's S9 revert-trigger signal.** **Folded:** a precondition
   that S9's window has closed.
5. **NIT.** `pins_from_run_main`'s "no scope more than {BAND} pt above" message needs rewording. **Folded.**
6. **NIT.** No test pins "fails at exactly band + epsilon", and §6 already discloses the owner-decision amendment.

Findings 1 and 3 are fail-closed. 1 is in an already-covered class; 3 is not. The folds are docs-only changes to
the note, so no further round is owed for the note. The build PR gets its own three-lens review.
