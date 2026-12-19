- **An embedder's LLM worker and context code must follow the typed follow-up channel** (#835):
  - `submit_context` now receives an `accompanying_followup=` keyword (a tool result riding a new input's request). A
    worker with a fixed signature raises `TypeError` on every submit: add the parameter (default `None`) and pass it to
    `LLMRequest`, or accept `**kwargs`.
  - `StructuredContext.append_cli_input` (added in 1.3.6) is removed: nothing in Maxim appends to `cli_inputs` any more.
    Set `cli_inputs` and `cli_input_origins` together instead, keeping them the same length.
