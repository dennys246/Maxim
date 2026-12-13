- **The Hippocampus observation window counts the machinery clock** (world clock A-pre PR 4, OD-A5's window half).
  `Hippocampus`, `Hippocampus.from_config` and `Hippocampus.empty` take a keyword-only `machinery_clock=` (default: the
  host wall clock, so `store_observation`'s 30 s de-duplication is unchanged). An embedded agent's window then counts
  its own world seconds rather than the host's. No production caller passes a non-default clock yet, so this is
  capability until OD-A10's embedded entry point supplies it.
  A clock that goes backwards no longer suppresses repeats until it catches up: a stamp left in the future is outside
  the window and is pruned (on the host, this changes only what follows a backwards wall-clock step).
