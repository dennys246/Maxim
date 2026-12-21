- **Sim reports stamp what the AUT's semantic components actually built, and how each AUT turn ended** (B4 prereq 4,
  `docs/plans/b4_prereq4_stamps_approach.md`). `report.provenance` gains two top-level stamps, and
  `PROVENANCE_SCHEMA` goes from 4 to 5:
  - `semantic_components`: what was built, read at seal from this run's own objects. For the AUT's `ComponentIndex`
    it records the model and HF snapshot that loaded, whether it fell back, and how many embeds degraded, including
    encode errors a caller swallowed. For its EC it records the similarity mode (`none` in the shipped AUT).
  - `aut_turn`: how the run's AUT turns ended, aggregated from the sim bridge's per-turn records. It holds a count
    per end cause (`settled` only once the agent loop has parked, `settle_cut`, `action_cap`, `deadline`,
    `stopped`), the set of timeouts used and their sources, the actions taken in each turn, and how many agent
    actions landed between turns.
- **`sim.aut_turn_wait_for_park`** (config-only, default off): when on, the sim bridge ends an AUT turn only once
  the agent loop has parked after the turn's last action, bounded by the turn timeout, instead of 3 s after the last
  action. B4 turns it on so a slow AUT's turn is bounded by its actions, not by time.
  `config.json`'s format version goes from 1.6 to 1.7 for the new key; an older build reading a 1.7 file tolerates
  it with a warning.
- **`sim.aut_turn_timeout_s` no longer falls back to 30 s silently**: a resolution error is logged, and the turn
  records `"error"` as the timeout's source.
