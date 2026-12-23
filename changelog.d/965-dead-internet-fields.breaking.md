- **The internet fields that never reached the model are removed** (#965): `LLMRequest.internet_access` and
  `LLMRequest.internet_policy_summary`, `StructuredContext.internet_access` and `StructuredContext.internet_policy_summary`,
  `LLMWorker.submit_context`'s `internet_access` and `internet_policy_summary` parameters, and
  `FallbackBehavior.get_fallback_action` / `get_fallback_proposal`'s `internet_access` parameter. No prompt or
  decision ever read them, and the on/off they carried was a launch snapshot that went stale when the agent lowered
  its session. Passing any of them now raises `TypeError`. To migrate, drop the argument: the internet tools read the
  effective on/off and the operator's policy live, per request (an embedder that wants the on/off reads
  `maxim.utils.load_internet_policy().enabled`: the persisted toggle with offline mode, an unreadable policy file and
  the session's own lower applied, but not a launch cap such as `--no-internet`). The fields after `autonomy_level` in `LLMRequest` and in
  `StructuredContext` are now keyword-only, so an old positional call fails loudly instead of shifting its values
  into the fields that follow. `maxim.utils.internet_access.effective_internet_enabled` is removed with them; its only callers wrote
  the snapshot.
- **The startup log's internet policy line says only what is enforced** (#965): unsafe-content checks are scoped
  to fetched pages (search snippets are not checked), and the enforced limits are named (bytes per page fetch, requests
  per minute per tool, timeout, private addresses).
