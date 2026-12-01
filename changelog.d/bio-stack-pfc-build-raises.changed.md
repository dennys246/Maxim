- **A failed ThoughtGate or enrichment-pipeline build now stops the bio stack** (#1844 review): it used to log a
  WARNING and leave both unset, so a learning agent ran on without recalling memories into its prompt.
