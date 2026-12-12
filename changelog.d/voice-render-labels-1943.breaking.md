- **Embedder API: a tool follow-up and a stored percept must say who their words came from** (#1943).
  - **What breaks:** `ActionFollowup(...)` without `query_origin=` raises `TypeError` (it is a required keyword, an
    `InputSource`); so do `maxim.utils.prompt_text.provenance_of(source)` and `stored_percept_text(...)` without
    `origin=`. `PromptBuilder._build_followup_prompt` takes a `FollowupView` instead of the synthetic
    `[ACTION_FOLLOWUP …]` string, and `LLMWorker._build_followup_prompt(str)` is removed. `VOICE_REQUEST_LABEL` is no
    longer re-exported from `maxim.agents.prompt_builder`.
  - **Migrate:** pass the origin of the request the follow-up answers (`InputSource.UNKNOWN` when you cannot say;
    it is labelled unverified), and the percept's `origin` (`Percept.origin`). Build a follow-up prompt's input with
    `maxim.runtime.loop_submit.followup_view(followup)`, or set `LLMRequest.followup`. Import the label from
    `maxim.utils.prompt_text`.
  - **Added:** `LLMRequest` gains `triggering_input_origin`, `carried_request_origin` and `followup`, and
    `LLMWorker.submit_context` accepts the same three keywords. A request whose origin is never set is labelled
    unverified.
