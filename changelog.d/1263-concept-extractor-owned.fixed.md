- **A bio stack's end stops the ConceptExtractor worker its builder started** (#1263): `BioStack.on_session_end()`
  now flushes and stops it through the new `MemoryHub.stop_background_workers()`, the counterpart of
  `start_background_workers()`, which the hub's session end and `MemoryHub.shutdown()` now use too. It leaves the worker
  alone while a live loop holds the session, and the stop is not terminal: a fresh session open restarts it. Before
  this, survival-world harness teardowns that ended a still-open harness session through the stack's end alone (after
  the water trial's reopen, for one) left one worker running per row in a multi-row process. The robot runtime's
  teardown now flushes before it stops the worker and logs a failure instead of swallowing it. The tests that build
  stacks, hubs and agents now stop what they build through a new `owned` fixture; a fast run of them used to leave
  about 150 workers alive.
