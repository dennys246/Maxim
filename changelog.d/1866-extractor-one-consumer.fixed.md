- **A persistent agent's concept extraction no longer stops for a whole session** (#1866): when a session end's
  stop of the ConceptExtractor timed out, the next session's restart saw the old worker still alive and started none,
  and the old worker then exited, so the agent captured episodes with no concepts extracted until its next session.
  Each worker now has its own stop signal, a restart starts a new one, and a worker told to stop no longer counts as
  running (so a shutdown no longer waits out a 5 s flush on it).
  - The extractor processes one capture at a time, and the next session restarts it only after the ATL, Angular Gyrus
    and cross-layer graph have reloaded and the reverse index is rebuilt. Before, captures queued since the last end
    could land in the ATL while the reload was clearing it, and be lost.
  - `ATL.find_or_create` looks up and stores in one locked step, so two threads naming the same new concept make one
    concept instead of two. The extractor's relationship formation does the same for its edges, through the new
    `ATL.find_or_define_relationship`.
  - An agent shutdown that hands its after-steps (stopping the memory workers, saving the cerebellum) to a running
    loop's session end now waits for that session's own end, and reports failure (`session_after_steps_dropped`)
    when that end was abandoned and the steps never ran. Before, it could report success. A console handle's
    `stop(deadline=)` then returns False.
