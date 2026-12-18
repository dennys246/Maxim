- **`maxim.default_network`'s `compute_dynamic_duration`, `compute_opposite_position` and
  `suggest_exploration_direction` require a keyword-only `rng=`** (#1305): the generator their jitter draws from,
  so they never draw from the process-global `random` stream. A call without it raises `TypeError`. To migrate,
  pass your own generator, e.g. `rng=random.Random(seed)` (or an owned one from
  `maxim.utils.seeding.owned_rng("<your owner key>")` to derive it from `seed_all`).
