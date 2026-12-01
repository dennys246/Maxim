- **A simulation whose setup fails releases what its setup started** (#1839): a run that raised before its main loop
  (a model refusal, a stop during the model load, a Ctrl+C, a defect in a builder) used to leave behind its threads,
  its LLM workers, its sandbox, sim logging, the LLM cancellation flag, an adopted agent's tool lease and pain-bus
  subscriber, and its serving registration, which stamped every later sim in a long-lived process `concurrent_sims`.
  Each resource is now registered as it is started, and a failed setup releases them in the run's own teardown
  order, then re-raises the original error unchanged. A pending stop bounds every wait, and a second Ctrl+C cuts the
  waits but not the releases. One log line names what was released: WARNING for a typed
  refusal, a Ctrl+C or a clean exit, ERROR otherwise.
