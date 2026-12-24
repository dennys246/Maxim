- **A cancelled call to the OpenAI or Anthropic backend now ends within a quarter second** (#2016). The transport
  already dropped the read on the cancel (#1902), but each SDK took the cancel for a timeout and retried it after its
  own backoff, and the Anthropic backend's own loop neither checked the cancel nor woke on it. A call took 1.2–1.6 s
  (OpenAI) or 5.5–5.7 s (Anthropic) to return after its caller abandoned it; it now returns within one read slice,
  sends the request once, and logs the abandon at INFO instead of as a failed call wherever the cancel lands (before
  an attempt, during one, or in a backoff after a real error). A real provider error is now logged at WARNING when
  it happens, with the provider, the error and the planned wait, so an abandon in the backoff after it does not hide
  it.
- **Behaviour change: the backends own the retry policy, and the SDKs retry nothing** (#2016). Both SDK clients are
  built with `max_retries=0`, so each error gets the backend's own budget without the SDK's two extra attempts per
  try:
  - A generic error (a 5xx, a read timeout, a refused or reset connection) gets 3 attempts with 0.5 s and 1 s
    backoffs, not up to 9 over several seconds. A read timeout now costs up to 3 times the provider's `timeout`,
    not 9.
  - Anthropic capacity errors (429, 529) get their `capacity_max_retries` budget (default 6, so 7 attempts), not up
    to 21.
  - OpenAI-compatible 429s now honour the server's `retry-after-ms` / `retry-after` (capped at 60 s) in the backend's
    own backoff, as the SDK did; gateway errors (502/503/504) keep their own budget.
  - The SDK-level budget is fixed at 0. Configurable retry budgets are the typed-failures design (#2017, Overdrive's
    OD-I9).
