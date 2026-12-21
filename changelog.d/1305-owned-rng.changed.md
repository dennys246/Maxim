- **Seeded runs draw the default network's, attention's, spatial map's and significance learner's randomness from
  generators those objects own** (#1305): each object gets its own `random.Random` (or numpy `Generator`) derived
  from the `--seed` that `seed_all` set (`utils/seeding.py::owned_rng` / `owned_np_rng`), so another thread's draw
  from the global `random` / `np.random` streams no longer changes what they draw, and their draws no longer advance
  those streams. **A seeded re-run is not bit-identical to a record made before this change**: the same `--seed` now
  gives a different sequence, which replays when the objects are built in the same order.
