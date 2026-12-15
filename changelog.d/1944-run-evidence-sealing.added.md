- **A sim report's run evidence is now sealed, and its request counts close** (#1944, PR B2): at the end of a
  normal run the run's own LLM routers are drained and closed, and `report.provenance["run_evidence"]` stamps
  `sealed`, the counts (`sent_calls`, `bound_sends`, `derived_calls`, `unverified_requests`), each loop's clean
  value (`loops`) and `clean_sim`.
  - Every send is classed: bound to its input source, marked derived at the census sites (owner decision D1), or
    unmarked. Only bound SIM, operator, loop and self sends count as verified; bound voice/unknown (or any future
    source) and unmarked sends count in `unverified_requests`.
  - Any doubt (a writer still alive, an overlapping run in the same process, a router that did not go idle,
    foreign traffic, unbalanced counts, a finish that is not citable) stamps `sealed` false and every count null,
    with the reasons in `diagnostics.seal_problems`. A stop seen before the seal step, or a seal that raises, keeps `sealed` null.
  - `clean_sim` is the AND of every declared loop, re-read at the seal; null if a loop never recorded, and false
    whenever `MAXIM_SIM_AUDIO_ORIENT` is on.
  - `SimulationBridge` and the narrator source now require a keyword-only `loop_slot=` (a `LoopSlot` or
    `NoRunEvidence(reason)`); anything else is a `TypeError`.
