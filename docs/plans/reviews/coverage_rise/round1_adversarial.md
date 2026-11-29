# Coverage rise approach, round 1: adversarial design pass on v1 (2026-11-28)

**Verdict: DO-NOT-BUILD as written.** Option (d), the attributable band plus the relative-fall rule, is withdrawn
in v2.

1. **DO-NOT-BUILD. B, main's measurement at the base, is almost never available.**
   - A PR runs on `refs/pull/N/merge`, so `_lint_git.py::base_ref` is main's tip, and that tip's push run is
     usually still running.
   - #1830's ratchet ran at 03:15:35, but main's run for 38aa59f4 finished at 03:20:12.
   - Main runs that queue behind a newer push are cancelled by the workflow's concurrency block.
   - So the fallback was the normal path.
2. **SHOULD-FIX. The diagnosis was wrong: it was noise at the band's edge, not drift.**
   - Main measured `maxim/simulation` at 80.30% (2,177 missing) and its ratchet was clean. #1830 measured 80.31%
     (2,175).
   - The upper side has no k. §4.3's NOTE branch could not be reached, because `base_measurements` drops any
     attempt whose ratchet failed.
3. **SHOULD-FIX. The band side used the loosest sample.** `_min_missing` gives the highest percent, so the band
   needed the highest-missing sample instead.
4. **DO-NOT-BUILD. The relative-fall rule blocks normal work.** Diff coverage lets 20% of new lines go uncovered, so
   a 100-statement feature adds about 20 missing statements, against k = 5. The rule needs "base-present statements
   that went uncovered".
5. **SHOULD-FIX. v1 ignored the M60 review.** Its D1/D2 findings are in `docs/plans/reviews/m60/adversarial.md`,
   and the M60b backlog row still stands.
6. **SHOULD-FIX. The safety claims were overstated.** The relative rule resets at every merge, so a loss of k per
   PR can repeat. And a red main removes B for every PR.
7. **NIT.** `BaseMeasured` becomes an API call and an artifact download on every PR, against the 300 s budget.
8. **NIT, covered.** A PR controls its own copy of the lint. Exclusions and newly crossed packages are handled by
   existing rules.

**What could change the verdict:** among the options, k tolerance on the band side. That is v2.
