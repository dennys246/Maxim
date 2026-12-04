- **A stop mid-reply no longer keeps the process alive until the reply arrives** (#1902): `MaximHandle.stop(deadline=)`
  returned on time, but the LLM call it abandoned stayed blocked reading the leader's reply. Interpreter exit joined
  that call's thread, so a robot stopped mid-reply was killed at its 20 s grace. An abandoned call now drops its
  connection within a quarter second (a read through `utils/http` ends on the call's cancel event, on every endpoint
  client). `LLMWorker` runs each call on a thread that interpreter exit does not join, and its `stop()` cancels every
  call in flight at once. A console request cut off by the server's shutdown is now answered `503`, not a bare `500`.
  So is a Talk turn the process stop abandoned.
