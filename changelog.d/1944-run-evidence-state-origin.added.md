- **A sim report's run evidence now says how the AUT's state began** (#1944, PR B5).
  `report.provenance["run_evidence"]["aut_state_origin"]` is one of these values:
  - `"adopted"`: a persistent agent, even with a resume;
  - `"carried"`: `/new`'s carry of the previous run's AUT;
  - `"resumed"`: a `--resume-sim` that loaded, whose prior report names its harness run and carries its own
    `run_evidence`;
  - `"imported"`: a harness-spawned run whose data home held any store at boot;
  - `"fresh"`: a harness-spawned run whose data home was empty;
  - null: a resume nothing can bind, a run no harness spawned that is none of the first three, or a harness run whose
    boot digest could not be read.

  A resumed run's `inherited_from` binds its prior by content: the prior's harness run id, its session, its own
  `run_evidence` copied whole, and the SHA-256 of the exact report bytes the resume parsed.
  - The sealed save stamps `end_stores_sha256` after the session directory's last write other than `report.json`. A
    copy of the home therefore digests to the same value a resumed run's `boot_stores_sha256` reads.
  - A session whose AUT state is still owed (`aut_state_owed.json`) no longer seals.
- **Changed: a resumed sim's opening prompt binds UNKNOWN unless its prior reads clean** (#1944, PR B5; owner decision
  2026-12-17). The resume prompt keeps the run's own origin only when the run resumed a prior whose stamp reads
  sealed, a clean sim and 0 unverified requests. Otherwise the prior report's model-written summary is gated like any
  text of unknown origin. Resuming a run that was stopped, aborted, written before these stamps, or not a clean sim
  therefore needs a typed operator's confirm for the narrator's actions above the voice ceiling, and with
  `--interactive false` it can stall on its opening turn.
