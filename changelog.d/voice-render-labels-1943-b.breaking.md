- **Embedder API: held inputs and the context pool carry origins** (#1943, part 2).
  - **What changes:** `maxim.runtime.loop_controller.take_replan_inputs` and `loop_submit._take_deferred_inputs`
    return `(text, InputSource)` pairs, and `loop_request.request_origin` takes them. `ContextPool.get_context_text` /
    `get_conversation_text` render one tagged, quoted line per entry or turn (see the security note), and a
    `ContextEntry` or `ConversationTurn` built by `from_dict` is restored.
  - **Migrate:** pass who said each held input as `LLMWorker.submit_context(deferred_input_origins=[...])`, by
    position (unnamed ones render `[source unverified]`), and who said a conversation turn as
    `ContextPool.add_conversation_turn(..., user_origin=...)` (default UNKNOWN). A memory used by a planning-liveness
    loop can add `recent_cli_input_entries()`; one with only `recent_cli_inputs()` gives UNKNOWN origins.
  - **Behaviour:** a `respond` / `speak` reply given in a deliberation continuation is now recorded in conversation
    history against the request it continues (it was skipped: the continuation's own triggering input is empty).
  - **Added:** `LLMRequest.deferred_input_origins`, `ConversationTurn.user_origin` / `restored`,
    `ContextEntry.live` / `restored` (neither persisted), `ContextPool.add_outcome(untrusted_output=)`,
    `recent_cli_input_entries()` on `InMemoryMemory` and `MemoryAgent`, `maxim.agents.context_pool.render_entry`,
    and `maxim.utils.prompt_text.SUMMARY_TAG`.
